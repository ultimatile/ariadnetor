//! Test-only helpers. Two compute backends delegate the actual work to a
//! `NativeBackend`: `RecordingBackend` records the descriptor `ExecPolicy`
//! values and the svd / qr / lq / eigh / eig / solve `par_for_*` queries,
//! and `RowMajorBackend` forces the row-major branch. The module also
//! holds builders for test tensors and parameters, assertions on dense and
//! block-sparse values and layouts, and reference computations.
//!
//! The recording backend verifies policy forwarding: BSp default wrappers
//! hardcode `Sequential` and BSp `_with_policy` wrappers forward the caller's
//! policy into every per-sector dense or gemm call.

use std::fmt::Debug;
use std::sync::Mutex;

use ariadnetor_core::backend::{
    BackendError, ComputeBackend, DeviceType, EigDescriptor, EighDescriptor, ExecPolicy,
    GemmDescriptor, LqDescriptor, MemoryOrder, QrDescriptor, SolveDescriptor, SvdDescriptor,
    TransposeDescriptor, TridiagEighDescriptor,
};
use ariadnetor_core::{Complex, Scalar};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::densify_bsp;
use ariadnetor_tensor::{
    BlockCoord, BlockSparseStorage, BlockSparseTensor, BlockSparseTensorData,
    ComputeBackendTensorExt, DenseStorage, DenseTensor, DenseTensorData, Direction, Host, OpsFor,
    QNIndex, Sector, flat_index,
};
use num_traits::{Float, NumCast, One, Zero};

use crate::TruncSvdParams;
use crate::block_sparse_decomp::BlockScalars;
use crate::error::LinalgError;

/// Assert that `result` is an `InvalidArgument` whose message contains `substr`.
pub(crate) fn assert_invalid_argument<T>(result: Result<T, LinalgError>, substr: &str) {
    if !matches!(&result, Err(LinalgError::InvalidArgument(msg)) if msg.contains(substr)) {
        let got = result.err().map_or("Ok".to_string(), |e| format!("{e:?}"));
        panic!("expected InvalidArgument containing {substr:?}, got {got}");
    }
}

/// Truncated-SVD parameters that cap the kept singular values at `chi`,
/// with no error target.
pub(crate) fn chi_only(chi: usize) -> TruncSvdParams {
    TruncSvdParams {
        chi_max: Some(chi),
        target_trunc_err: None,
    }
}

/// `a - b` for scalars without a `Sub` bound (`Scalar` carries none).
fn sub<T: Scalar>(a: T, b: T) -> T {
    a + b.scale_real(-T::Real::one())
}

/// A hundred machine epsilons of `T`'s real type.
pub(crate) fn tol<T: Scalar>() -> T::Real {
    let hundred = <T::Real as NumCast>::from(100.0).expect("100 fits the real type");
    T::Real::epsilon() * hundred
}

/// Assert that `a` and `b` have the same length and that each pair of
/// entries lies less than `atol` apart in absolute value.
///
/// The distance is the modulus of the difference, which for complex entries
/// is a `hypot` of its parts: squaring the parts first would round
/// differences below about `1e-162` to zero and overflow those above about
/// `1e154`, misjudging tolerances in either range.
pub(crate) fn assert_close<T: Scalar<Real = f64>>(a: &[T], b: &[T], atol: f64) {
    assert_close_labeled(None, a, b, atol);
}

/// [`assert_close`] whose failure message starts with `what`, naming the
/// compared pair (a block, a sector, a case).
pub(crate) fn assert_close_in<T: Scalar<Real = f64>>(what: &str, a: &[T], b: &[T], atol: f64) {
    assert_close_labeled(Some(what), a, b, atol);
}

fn assert_close_labeled<T: Scalar<Real = f64>>(what: Option<&str>, a: &[T], b: &[T], atol: f64) {
    let at = what.map_or_else(String::new, |what| format!("{what}: "));
    assert!(
        a.len() == b.len(),
        "{at}length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let d = sub(x, y).abs();
        assert!(
            d < atol,
            "{at}index {i}: ({},{}) vs ({},{}) d={d}",
            x.re(),
            x.im(),
            y.re(),
            y.im()
        );
    }
}

/// Assert that `a` and `b` have the same shape and memory order, so that
/// equal flat indices of their buffers denote the same entry.
fn assert_same_dense_layout<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) {
    assert_eq!(a.shape(), b.shape(), "tensor shape mismatch");
    assert_eq!(a.order(), b.order(), "memory order mismatch");
}

/// Assert that `a` and `b` have the same shape and memory order and that
/// their buffers pass [`assert_close`] with `atol`.
pub(crate) fn assert_dense_close<T: Scalar<Real = f64>>(
    a: &DenseTensor<T>,
    b: &DenseTensor<T>,
    atol: f64,
) {
    assert_same_dense_layout(a, b);
    assert_close(a.data().data(), b.data().data(), atol);
}

/// Assert that `a` and `b` have the same shape and memory order and equal
/// buffers.
pub(crate) fn assert_dense_eq<T: Scalar + PartialEq + Debug>(
    a: &DenseTensor<T>,
    b: &DenseTensor<T>,
) {
    assert_same_dense_layout(a, b);
    assert_eq!(a.data().data(), b.data().data(), "entry mismatch");
}

/// Assert that `a` and `b` have the same shape, memory order, flux and legs
/// (each leg's direction, and its sectors with their extents). Tensors
/// equal on all of these store the same blocks, each of the same shape.
pub(crate) fn assert_same_block_layout<T: Scalar, S: Sector>(
    a: &BlockSparseTensorData<T, S>,
    b: &BlockSparseTensorData<T, S>,
) {
    assert_eq!(a.shape(), b.shape(), "tensor shape mismatch");
    assert_eq!(a.order(), b.order(), "memory order mismatch");
    assert_eq!(a.flux(), b.flux(), "flux mismatch");
    for (k, (la, lb)) in a.indices().iter().zip(b.indices()).enumerate() {
        assert_eq!(la.direction(), lb.direction(), "leg {k} direction mismatch");
        assert_eq!(la.blocks(), lb.blocks(), "leg {k} sector mismatch");
    }
}

/// Assert that `a` and `b` pass [`assert_same_block_layout`] and that each
/// pair of blocks passes [`assert_close`] with `atol`, a failure naming
/// the block's coordinate.
pub(crate) fn assert_block_sparse_close<T: Scalar<Real = f64>, S: Sector>(
    a: &BlockSparseTensorData<T, S>,
    b: &BlockSparseTensorData<T, S>,
    atol: f64,
) {
    assert_same_block_layout(a, b);
    for meta in a.block_metas() {
        let xa = a
            .block_data(&meta.coord)
            .expect("a tensor stores its own blocks");
        let xb = b
            .block_data(&meta.coord)
            .expect("equal legs and flux store the same blocks");
        assert_close_in(&format!("block {:?}", meta.coord.0), xa, xb, atol);
    }
}

/// Assert that `a` and `b` pass [`assert_same_block_layout`] and that each
/// pair of blocks is equal, a failure naming the block's coordinate.
pub(crate) fn assert_block_sparse_eq<T: Scalar + PartialEq + Debug, S: Sector>(
    a: &BlockSparseTensorData<T, S>,
    b: &BlockSparseTensorData<T, S>,
) {
    assert_same_block_layout(a, b);
    for meta in a.block_metas() {
        let xa = a
            .block_data(&meta.coord)
            .expect("a tensor stores its own blocks");
        let xb = b
            .block_data(&meta.coord)
            .expect("equal legs and flux store the same blocks");
        assert_eq!(xa, xb, "block {:?} mismatch", meta.coord.0);
    }
}

/// Assert that `a` and `b` list the same sectors in the same order and
/// that each sector's values pass [`assert_close`] with `atol`, a failure
/// naming the sector.
pub(crate) fn assert_block_scalars_close<T: Scalar<Real = f64>, S: Sector>(
    a: &BlockScalars<T, S>,
    b: &BlockScalars<T, S>,
    atol: f64,
) {
    assert_eq!(a.values.len(), b.values.len(), "sector count mismatch");
    for ((sa, va), (sb, vb)) in a.values.iter().zip(&b.values) {
        assert_eq!(sa, sb, "sector mismatch");
        assert_close_in(&format!("sector {sa:?}"), va, vb, atol);
    }
}

/// Assert that `a` and `b` hold the same eigenvalues in any order: some
/// one-to-one pairing of `a` with `b` puts every pair less than `atol`
/// apart. The pairing is searched by augmenting paths, so clustered or
/// repeated eigenvalues pair correctly whatever order either list holds
/// them in.
pub(crate) fn assert_eigvals_close(a: &[Complex<f64>], b: &[Complex<f64>], atol: f64) {
    assert_eigvals_close_labeled(None, a, b, atol);
}

/// [`assert_eigvals_close`] whose failure message starts with `what`,
/// naming the compared pair (a sector, a case).
pub(crate) fn assert_eigvals_close_in(
    what: &str,
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    atol: f64,
) {
    assert_eigvals_close_labeled(Some(what), a, b, atol);
}

fn assert_eigvals_close_labeled(
    what: Option<&str>,
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    atol: f64,
) {
    let at = what.map_or_else(String::new, |what| format!("{what}: "));
    assert!(
        a.len() == b.len(),
        "{at}length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    // A NaN distance compares false, so a NaN eigenvalue pairs with nothing.
    let near = |i: usize, j: usize| (a[i] - b[j]).norm() < atol;
    let mut partner_of_b: Vec<Option<usize>> = vec![None; b.len()];
    for (i, x) in a.iter().enumerate() {
        let mut visited = vec![false; b.len()];
        assert!(
            pair_by_augmenting_path(i, &near, &mut visited, &mut partner_of_b),
            "{at}eigenvalue {i} ({x}) of the first list has no partner within {atol} \
             in {b:?} under any pairing of the eigenvalues before it",
        );
    }
}

/// Assert that `a` and `b` list the same sectors in the same order and
/// that each sector's eigenvalues pass [`assert_eigvals_close`] with
/// `atol`, in any order within the sector, a failure naming the sector.
pub(crate) fn assert_block_eigvals_close<S: Sector>(
    a: &BlockScalars<Complex<f64>, S>,
    b: &BlockScalars<Complex<f64>, S>,
    atol: f64,
) {
    assert_eq!(a.values.len(), b.values.len(), "sector count mismatch");
    for ((sa, va), (sb, vb)) in a.values.iter().zip(&b.values) {
        assert_eq!(sa, sb, "sector mismatch");
        assert_eigvals_close_in(&format!("sector {sa:?}"), va, vb, atol);
    }
}

/// Pair `i` of the first list with a free entry of the second, or free one
/// by re-pairing its partner along an augmenting path; `false` when no path
/// exists, which leaves no complete pairing.
fn pair_by_augmenting_path(
    i: usize,
    near: &impl Fn(usize, usize) -> bool,
    visited: &mut [bool],
    partner_of_b: &mut [Option<usize>],
) -> bool {
    for j in 0..partner_of_b.len() {
        if visited[j] || !near(i, j) {
            continue;
        }
        visited[j] = true;
        let freed = match partner_of_b[j] {
            None => true,
            Some(k) => pair_by_augmenting_path(k, near, visited, partner_of_b),
        };
        if freed {
            partner_of_b[j] = Some(i);
            return true;
        }
    }
    false
}

/// Assert that `m`, the flat buffer of an `n × n` matrix in either memory
/// order, passes [`assert_close_in`] with `what` and `atol` against the
/// identity.
pub(crate) fn assert_identity<T: Scalar<Real = f64>>(what: &str, m: &[T], n: usize, atol: f64) {
    // Built here rather than by `eye_in_order`, which the inverse kernels
    // use themselves, so the expected identity stays independent of them.
    // Diagonal entry `(i, i)` sits at flat index `i (n + 1)` in either order.
    let eye: Vec<T> = (0..n * n)
        .map(|f| {
            if f % (n + 1) == 0 {
                T::one()
            } else {
                T::zero()
            }
        })
        .collect();
    assert_close_in(what, m, &eye, atol);
}

/// Assert that the columns of the `m × n` matrix `q`, a flat buffer in
/// `order`, are orthonormal: `Qᴴ Q` passes [`assert_identity`] with `what`
/// and `atol`. A matrix without columns would pass vacuously, so `n` must
/// be positive.
pub(crate) fn assert_columns_orthonormal<T: Scalar<Real = f64>>(
    what: &str,
    q: &[T],
    (m, n): (usize, usize),
    order: MemoryOrder,
    atol: f64,
) {
    assert!(
        q.len() == m * n,
        "{what}: {} entries do not form a {m} x {n} matrix",
        q.len()
    );
    assert!(n > 0, "{what}: a {m} x 0 matrix has no columns to check");
    let at = |i: usize, j: usize| q[flat_index(&[i, j], &[m, n], order)];
    let mut gram = vec![T::zero(); n * n];
    for k in 0..n {
        for l in 0..n {
            gram[flat_index(&[k, l], &[n, n], order)] =
                (0..m).fold(T::zero(), |acc, i| acc + at(i, k).conj() * at(i, l));
        }
    }
    assert_identity(what, &gram, n, atol);
}

/// Assert that the rows of the `m × n` matrix `q`, a flat buffer in
/// `order`, are orthonormal: `Q Qᴴ` is the identity within `atol`.
///
/// The buffer read in the other memory order is `Qᵀ`, whose columns are
/// orthonormal exactly when the rows of `Q` are, since `(Qᵀ)ᴴ Qᵀ` is the
/// conjugate of `Q Qᴴ`.
pub(crate) fn assert_rows_orthonormal<T: Scalar<Real = f64>>(
    what: &str,
    q: &[T],
    (m, n): (usize, usize),
    order: MemoryOrder,
    atol: f64,
) {
    assert!(
        q.len() == m * n,
        "{what}: {} entries do not form a {m} x {n} matrix",
        q.len()
    );
    assert!(m > 0, "{what}: a 0 x {n} matrix has no rows to check");
    let transposed = match order {
        MemoryOrder::RowMajor => MemoryOrder::ColumnMajor,
        MemoryOrder::ColumnMajor => MemoryOrder::RowMajor,
    };
    assert_columns_orthonormal(what, q, (n, m), transposed, atol);
}

/// Assert that each column `v[:, j]` is a nonzero eigenvector of the square
/// matrix `a` for the eigenvalue `w[j]`, where `a` and `v` are flat
/// `n × n` buffers in `order`: the entries of `A v_j` and `w_j v_j` pass
/// [`assert_close_in`] with `atol`. A zero column would pass that residual
/// check vacuously, so each column's norm must exceed `1e-6`, a fixed
/// cutoff that suits columns of order-one norm such as normalized
/// eigenvectors. Failures start with `what`.
///
/// `atol` bounds the residual absolutely, while the rounding error the
/// residual can carry scales with the norms of `a` and `v_j`, so a
/// tolerance set for norms of order one can fail correct eigenpairs of a
/// matrix scaled up by orders of magnitude.
pub(crate) fn assert_eigenpairs_in<T>(
    what: &str,
    a: &[T],
    w: &[T::Complex],
    v: &[T::Complex],
    n: usize,
    order: MemoryOrder,
    atol: f64,
) where
    T: Scalar<Real = f64>,
    T::Complex: Scalar<Real = f64>,
{
    assert!(
        a.len() == n * n,
        "{what}: a holds {} entries, not {n} x {n}",
        a.len()
    );
    assert!(
        v.len() == n * n,
        "{what}: v holds {} entries, not {n} x {n}",
        v.len()
    );
    assert!(
        w.len() == n,
        "{what}: w holds {} eigenvalues, not {n}",
        w.len()
    );
    let at = |i: usize, j: usize| flat_index(&[i, j], &[n, n], order);
    for j in 0..n {
        let col: Vec<T::Complex> = (0..n).map(|i| v[at(i, j)]).collect();
        let norm = col.iter().map(|z| z.abs().powi(2)).sum::<f64>().sqrt();
        assert!(norm > 1e-6, "{what}: eigenvector {j} is zero, norm {norm}");
        let av: Vec<T::Complex> = (0..n)
            .map(|i| {
                (0..n).fold(T::Complex::zero(), |acc, k| {
                    acc + a[at(i, k)].into_complex() * col[k]
                })
            })
            .collect();
        let wv: Vec<T::Complex> = col.iter().map(|&x| w[j] * x).collect();
        assert_close_in(&format!("{what}: eigenpair {j}"), &av, &wv, atol);
    }
}

/// [`assert_eigenpairs_in`] on the dense matrix `a`, its eigenvalue vector
/// `w` and its eigenvector matrix `v`, after checking that their shapes
/// agree. Failures of the eigenpair checks start with `matrix`.
pub(crate) fn assert_eigenpairs(
    a: &DenseTensor<f64>,
    w: &DenseTensor<Complex<f64>>,
    v: &DenseTensor<Complex<f64>>,
    atol: f64,
) {
    assert_eq!(a.shape().len(), 2, "a is not a matrix");
    let n = a.shape()[0];
    assert_eq!(a.shape(), [n, n], "a is not square");
    assert_eq!(v.shape(), [n, n], "v does not match a's shape");
    assert_eq!(w.shape(), [n], "w does not hold one eigenvalue per column");
    // Read through the order-aware accessor, so the two matrices may be
    // stored in different orders.
    let a_rm: Vec<f64> = (0..n * n).map(|k| a.get([k / n, k % n])).collect();
    let v_rm: Vec<Complex<f64>> = (0..n * n).map(|k| v.get([k / n, k % n])).collect();
    let w: Vec<Complex<f64>> = (0..n).map(|j| w.get([j])).collect();
    assert_eigenpairs_in("matrix", &a_rm, &w, &v_rm, n, MemoryOrder::RowMajor, atol);
}

/// The sectors of a list of `(sector, payload)` pairs, in order.
fn sector_keys<S, X>(pairs: &[(S, X)]) -> Vec<&S> {
    pairs.iter().map(|(s, _)| s).collect()
}

/// [`assert_eigenpairs_in`] on each sector of the block-sparse matrix `a`,
/// with the eigenvalues `w` and eigenvector tensor `v` an eig of `a`
/// returns, failures naming the sector.
///
/// `a` must be a rank-2 tensor at identity flux whose legs are `Out` then
/// `In` over the same sectors with the same extents, so each sector's
/// stored block is a square diagonal block and its eigenvalue key is the
/// sector itself. `w` must list exactly those sectors, in the same order,
/// and `v` must share `a`'s memory order and first-leg sectors and extents
/// and list those sectors on its bond leg, so a result that drops a sector
/// fails here rather than escaping the per-sector check.
///
/// The blocks are read as stored, not through `assemble_sector_matrix`,
/// which the eig kernel itself uses to build the matrices it decomposes.
pub(crate) fn assert_block_sparse_eigenpairs<S: Sector>(
    a: &BlockSparseTensorData<f64, S>,
    w: &BlockScalars<Complex<f64>, S>,
    v: &BlockSparseTensorData<Complex<f64>, S>,
    atol: f64,
) {
    assert_eq!(a.rank(), 2, "a is not a matrix");
    assert_eq!(a.flux(), &S::identity(), "a is not at identity flux");
    let (row, col) = (&a.indices()[0], &a.indices()[1]);
    assert_eq!(
        (row.direction(), col.direction()),
        (Direction::Out, Direction::In),
        "a's legs are not Out then In"
    );
    assert_eq!(
        row.blocks(),
        col.blocks(),
        "a's legs differ in their sectors or extents"
    );
    let sectors = sector_keys(row.blocks());
    assert_eq!(
        sector_keys(&w.values),
        sectors,
        "eigenvalue sectors differ from a's"
    );
    assert_eq!(v.rank(), 2, "v is not a matrix");
    assert_eq!(v.order(), a.order(), "v's memory order differs from a's");
    assert_eq!(
        v.indices()[0].blocks(),
        row.blocks(),
        "v's first leg differs from a's"
    );
    assert_eq!(
        sector_keys(v.indices()[1].blocks()),
        sectors,
        "v's bond sectors differ from a's"
    );
    for (i, ((q, wq), &(_, n))) in w.values.iter().zip(row.blocks()).enumerate() {
        let coord = BlockCoord(vec![i, i]);
        let a_block = a
            .block_data(&coord)
            .expect("identity flux stores the diagonal block");
        let v_block = v
            .block_data(&coord)
            .unwrap_or_else(|| panic!("sector {q:?}: v stores no block {:?}", coord.0));
        assert_eigenpairs_in(
            &format!("sector {q:?}"),
            a_block,
            wq,
            v_block,
            n,
            a.order(),
            atol,
        );
    }
}

/// Expand `t` to a dense matrix in `t`'s memory order: its first `nrow` legs
/// fuse into the row and the others into the column, each in that order.
///
/// The entries are placed by [`densify_bsp`], which does not group blocks by
/// fused sector, so a check on the expansion shares no assembly code with
/// the block-sparse kernels.
pub(crate) fn expand_matrix<T: Scalar, S: Sector>(
    t: &BlockSparseTensorData<T, S>,
    nrow: usize,
) -> DenseTensor<T> {
    let dense = densify_bsp(&BlockSparseTensor::from_data(t.clone()));
    let (rows, cols) = dense.shape().split_at(nrow);
    let dims = vec![rows.iter().product(), cols.iter().product()];
    dense.reshape(dims)
}

/// Assert that `a`'s legs are `nrow` row legs followed by as many column
/// legs, with the same sectors and extents in the same order and opposite
/// directions. A row and a column of `a`'s expansion by [`expand_matrix`]
/// then number the same basis.
pub(crate) fn assert_mirrored_legs<T, S: Sector>(a: &BlockSparseTensorData<T, S>, nrow: usize) {
    let (rows, cols) = a.indices().split_at(nrow);
    let mirrors = |(row, col): (&QNIndex<S>, &QNIndex<S>)| {
        row.blocks() == col.blocks() && row.direction() != col.direction()
    };
    assert!(
        rows.len() == cols.len() && rows.iter().zip(cols).all(mirrors),
        "a's column legs do not mirror its row legs"
    );
}

/// An eigenproblem expanded to dense `n × n` matrices, flat buffers in
/// `order`: eigenvalue `w[j]` belongs to column `j` of `v`.
pub(crate) struct DenseEigen<T, W, V> {
    pub a: Vec<T>,
    pub w: Vec<W>,
    pub v: Vec<V>,
    pub n: usize,
    pub order: MemoryOrder,
}

/// Expand the block-sparse operator `a`, the eigenvalues `w` and the
/// eigenvector tensor `v` that its eig or eigh returns to dense matrices,
/// after checking the layout of `v` and the sectors of `w`.
///
/// `bond` is the caller's expectation, derived by hand: the fused sectors of
/// `a`'s row legs in ascending order, each with its total dimension. Only the
/// sum of its dimensions is checked against `a`. `v` must have `a`'s memory order and row legs,
/// then one `In` leg over `bond`, at identity flux, and `w` must list the
/// sectors of `bond` in order, one eigenvalue per unit of dimension.
///
/// `a` must be at identity flux and pass [`assert_mirrored_legs`], so
/// `A V = V diag(w)` holds for the expansion exactly when it holds in every
/// fused sector. The matrices are those of [`expand_matrix`].
pub(crate) fn expand_block_sparse_eigen<T, W, V, S>(
    a: &BlockSparseTensorData<T, S>,
    w: &BlockScalars<W, S>,
    v: &BlockSparseTensorData<V, S>,
    bond: &[(S, usize)],
) -> DenseEigen<T, W, V>
where
    T: Scalar,
    W: Clone,
    V: Scalar,
    S: Sector,
{
    assert_eq!(a.flux(), &S::identity(), "a is not at identity flux");
    let nrow = a.rank() / 2;
    assert_mirrored_legs(a, nrow);
    let rows = &a.indices()[..nrow];

    let mut v_legs = rows.to_vec();
    v_legs.push(QNIndex::new(bond.to_vec(), Direction::In));
    assert_same_block_layout(
        v,
        &BlockSparseTensorData::zeros(v_legs, S::identity(), a.order()),
    );
    let w_dims: Vec<(S, usize)> = w
        .values
        .iter()
        .map(|(q, wq)| (q.clone(), wq.len()))
        .collect();
    assert_eq!(
        w_dims, bond,
        "eigenvalue sectors or counts differ from bond"
    );

    let n = rows.iter().map(QNIndex::total_dim).product();
    let bond_dim: usize = bond.iter().map(|(_, d)| d).sum();
    assert_eq!(bond_dim, n, "bond's extents do not add up to a's rows");

    DenseEigen {
        a: expand_matrix(a, nrow).data_slice().to_vec(),
        w: w.values.iter().flat_map(|(_, wq)| wq.clone()).collect(),
        v: expand_matrix(v, nrow).data_slice().to_vec(),
        n,
        order: a.order(),
    }
}

/// Write the block at `coord` from `logical_rowmajor`, a `rows × cols`
/// matrix in row-major order, into the tensor's storage order.
///
/// The block's leading half of axes fuses into the matrix row and its
/// trailing half into the column, each in the storage order, so `rows` and
/// `cols` are the products of the two halves' extents.
///
/// # Panics
///
/// If `coord` is out of the tensor's range, the block has an odd number of
/// axes or extents whose halves do not multiply to `rows` and `cols`,
/// `logical_rowmajor` does not hold `rows * cols` entries, or the block is
/// not stored.
pub(crate) fn fill_block<T: Scalar, S: Sector>(
    bs: &mut BlockSparseTensorData<T, S>,
    coord: &[usize],
    logical_rowmajor: &[T],
    rows: usize,
    cols: usize,
) {
    let order = bs.order();
    let block_coord = BlockCoord(coord.to_vec());
    let shape = bs
        .layout()
        .block_shape(&block_coord)
        .unwrap_or_else(|| panic!("fill_block: coordinate {coord:?} is out of range"));
    let (row_axes, col_axes) = shape.split_at(shape.len() / 2);
    assert!(
        shape.len().is_multiple_of(2)
            && row_axes.iter().product::<usize>() == rows
            && col_axes.iter().product::<usize>() == cols,
        "fill_block: block {coord:?} of shape {shape:?} is not a {rows} x {cols} matrix"
    );
    assert_eq!(
        logical_rowmajor.len(),
        rows * cols,
        "fill_block: logical buffer length differs from {rows} x {cols}"
    );
    let data = bs
        .block_data_mut(&block_coord)
        .unwrap_or_else(|| panic!("fill_block: block {coord:?} is not stored"));
    for r in 0..rows {
        for c in 0..cols {
            data[flat_index(&[r, c], &[rows, cols], order)] = logical_rowmajor[r * cols + c];
        }
    }
}

/// Frobenius distance between two equal-shape matrices, via the
/// order-aware accessor so mixed memory orders compare correctly.
pub(crate) fn frob_dist<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> T::Real {
    assert_eq!(a.shape().len(), 2, "frob_dist compares matrices");
    assert_eq!(a.shape(), b.shape());
    let mut acc = T::Real::zero();
    for i in 0..a.shape()[0] {
        for j in 0..a.shape()[1] {
            let d = sub(a.get([i, j]), b.get([i, j])).abs();
            acc = acc + d * d;
        }
    }
    acc.sqrt()
}

/// The matrix product `a b` in the memory order of `a`, summed entry by entry
/// rather than by a kernel. The two matrices may be in different orders.
pub(crate) fn naive_matmul<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> DenseTensor<T> {
    assert_eq!(a.shape()[1], b.shape()[0], "inner extents differ");
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let product =
        DenseTensorData::<T>::zeros_in_order(vec![m, n], a.order()).map_with_index(|ij, _| {
            (0..k).fold(T::zero(), |acc, l| {
                acc + a.get([ij[0], l]) * b.get([l, ij[1]])
            })
        });
    DenseTensor::from_data(product)
}

/// `U diag(S) Vᴴ` of a full or truncated SVD, read through the order-aware
/// accessor.
pub(crate) fn svd_product<T: Scalar>(
    u: &DenseTensorData<T>,
    s: &DenseTensorData<T::Real>,
    vt: &DenseTensorData<T>,
) -> DenseTensor<T> {
    assert_eq!(u.shape()[1], s.len(), "U's columns do not match S");
    assert_eq!(vt.shape()[0], s.len(), "Vᴴ's rows do not match S");
    let (m, n) = (u.shape()[0], vt.shape()[1]);
    let mut product = DenseTensor::<T>::zeros(vec![m, n]);
    for i in 0..m {
        for j in 0..n {
            let mut acc = T::zero();
            for (l, &sigma) in s.data().iter().enumerate() {
                acc = acc + u.get(&[i, l]).scale_real(sigma) * vt.get(&[l, j]);
            }
            product.set([i, j], acc);
        }
    }
    product
}

/// Assert that the columns of the matrix `q` are orthonormal: `q` passes
/// [`assert_columns_orthonormal`] with `msg` and [`tol`], so `Qᴴ Q` lies
/// less than [`tol`] from the identity in every entry.
pub(crate) fn assert_orthonormal<T: Scalar<Real = f64>>(q: &DenseTensor<T>, msg: &str) {
    assert_eq!(q.shape().len(), 2, "assert_orthonormal checks a matrix");
    let dims = (q.shape()[0], q.shape()[1]);
    assert_columns_orthonormal(msg, q.data().data(), dims, q.order(), tol::<T>());
}

/// A dense tensor of `shape` holding `data` in the shared Host's memory
/// order.
pub(crate) fn host_dense(data: Vec<f64>, shape: Vec<usize>) -> DenseTensor<f64> {
    Host::shared().dense(data, shape)
}

/// The symmetric matrix `[[2, 1], [1, 2]]`, whose spectrum is real, as the
/// Hermitian decompositions and exponential require.
pub(crate) fn sym2() -> DenseTensor<f64> {
    host_dense(vec![2.0, 1.0, 1.0, 2.0], vec![2, 2])
}

/// The `2 × 3` matrix holding `1, …, 6` in the shared Host's memory order.
pub(crate) fn mat23() -> DenseTensor<f64> {
    host_dense(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3])
}

/// The non-symmetric matrix `[[4, 2], [1, 3]]` on the shared Host, whose
/// eigenvalues [`mat22_spectrum`] lists.
pub(crate) fn mat22() -> DenseTensor<f64> {
    let mut m = DenseTensor::<f64>::zeros(vec![2, 2]);
    for (i, j, x) in [(0, 0, 4.0), (0, 1, 2.0), (1, 0, 1.0), (1, 1, 3.0)] {
        m.set([i, j], x);
    }
    m
}

/// The eigenvalues of [`mat22`]: 2, with eigenvector `(1, -1)`, and 5, with
/// eigenvector `(2, 1)`.
pub(crate) fn mat22_spectrum() -> [Complex<f64>; 2] {
    [2.0, 5.0].map(Into::into)
}

/// Dense tensor of the given shape with distinct, non-degenerate entries
/// (`1, 2, 3, …` over the flat buffer), so a contraction result depends on
/// every element.
pub(crate) fn ramp(shape: Vec<usize>) -> DenseTensor<f64> {
    let mut t = DenseTensor::<f64>::zeros(shape);
    for (i, v) in t.data_slice_mut().iter_mut().enumerate() {
        *v = (i + 1) as f64;
    }
    t
}

/// Compute backend that records the `policy` field of every descriptor it
/// receives, then delegates to an inner `NativeBackend`.
///
/// One `Mutex<Vec<ExecPolicy>>` per op — tests poll whichever list matches
/// the op under inspection. Other ops' lists stay empty.
///
/// It also records the problem-size key of the svd, qr, lq, eigh, eig and
/// solve `par_for_*` queries ([`PolicyQuery`]), answering each with
/// `Sequential` like the trait default.
pub(crate) struct RecordingBackend {
    inner: NativeBackend,
    pub gemm_policies: Mutex<Vec<ExecPolicy>>,
    pub svd_policies: Mutex<Vec<ExecPolicy>>,
    pub qr_policies: Mutex<Vec<ExecPolicy>>,
    pub lq_policies: Mutex<Vec<ExecPolicy>>,
    pub eigh_policies: Mutex<Vec<ExecPolicy>>,
    pub tridiag_eigh_policies: Mutex<Vec<ExecPolicy>>,
    pub eig_policies: Mutex<Vec<ExecPolicy>>,
    pub solve_policies: Mutex<Vec<ExecPolicy>>,
    pub transpose_policies: Mutex<Vec<ExecPolicy>>,
    policy_queries: Mutex<Vec<PolicyQuery>>,
}

impl RecordingBackend {
    pub(crate) fn new() -> Self {
        Self {
            inner: NativeBackend::new(),
            gemm_policies: Mutex::new(Vec::new()),
            svd_policies: Mutex::new(Vec::new()),
            qr_policies: Mutex::new(Vec::new()),
            lq_policies: Mutex::new(Vec::new()),
            eigh_policies: Mutex::new(Vec::new()),
            tridiag_eigh_policies: Mutex::new(Vec::new()),
            eig_policies: Mutex::new(Vec::new()),
            solve_policies: Mutex::new(Vec::new()),
            transpose_policies: Mutex::new(Vec::new()),
            policy_queries: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn svd_recorded(&self) -> Vec<ExecPolicy> {
        self.svd_policies.lock().unwrap().clone()
    }

    pub(crate) fn qr_recorded(&self) -> Vec<ExecPolicy> {
        self.qr_policies.lock().unwrap().clone()
    }

    pub(crate) fn lq_recorded(&self) -> Vec<ExecPolicy> {
        self.lq_policies.lock().unwrap().clone()
    }

    pub(crate) fn gemm_recorded(&self) -> Vec<ExecPolicy> {
        self.gemm_policies.lock().unwrap().clone()
    }

    pub(crate) fn queries_recorded(&self) -> Vec<PolicyQuery> {
        self.policy_queries.lock().unwrap().clone()
    }

    fn record_query(&self, query: PolicyQuery) -> ExecPolicy {
        self.policy_queries.lock().unwrap().push(query);
        ExecPolicy::Sequential
    }
}

/// A `par_for_*` policy query observed by [`RecordingBackend`]: which op
/// asked, and the problem-size key it asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PolicyQuery {
    Svd { m: usize, n: usize },
    Qr { m: usize, n: usize },
    Lq { m: usize, n: usize },
    Eigh { n: usize },
    Eig { n: usize },
    Solve { n: usize, nrhs: usize },
}

impl ComputeBackend for RecordingBackend {
    fn name(&self) -> &'static str {
        "recording"
    }

    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }

    fn preferred_order(&self) -> MemoryOrder {
        self.inner.preferred_order()
    }

    fn gemm<T: Scalar>(&self, desc: GemmDescriptor<'_, T>) -> Result<(), BackendError> {
        self.gemm_policies.lock().unwrap().push(desc.policy);
        self.inner.gemm(desc)
    }

    fn transpose<T: Scalar>(&self, desc: TransposeDescriptor<'_, T>) -> Result<(), BackendError> {
        self.transpose_policies.lock().unwrap().push(desc.policy);
        self.inner.transpose(desc)
    }

    fn svd<T: Scalar>(&self, desc: SvdDescriptor<'_, T>) -> Result<(), BackendError> {
        self.svd_policies.lock().unwrap().push(desc.policy);
        self.inner.svd(desc)
    }

    fn qr<T: Scalar>(&self, desc: QrDescriptor<'_, T>) -> Result<(), BackendError> {
        self.qr_policies.lock().unwrap().push(desc.policy);
        self.inner.qr(desc)
    }

    fn lq<T: Scalar>(&self, desc: LqDescriptor<'_, T>) -> Result<(), BackendError> {
        self.lq_policies.lock().unwrap().push(desc.policy);
        self.inner.lq(desc)
    }

    fn eigh<T: Scalar>(&self, desc: EighDescriptor<'_, T>) -> Result<(), BackendError> {
        self.eigh_policies.lock().unwrap().push(desc.policy);
        self.inner.eigh(desc)
    }

    fn tridiag_eigh<T: Scalar>(
        &self,
        desc: TridiagEighDescriptor<'_, T>,
    ) -> Result<(), BackendError> {
        self.tridiag_eigh_policies.lock().unwrap().push(desc.policy);
        self.inner.tridiag_eigh(desc)
    }

    fn eig<T: Scalar>(&self, desc: EigDescriptor<'_, T>) -> Result<(), BackendError> {
        self.eig_policies.lock().unwrap().push(desc.policy);
        self.inner.eig(desc)
    }

    fn solve<T: Scalar>(&self, desc: SolveDescriptor<'_, T>) -> Result<(), BackendError> {
        self.solve_policies.lock().unwrap().push(desc.policy);
        self.inner.solve(desc)
    }

    // The par_for_* overrides answer Sequential, as the trait defaults do.
    // The tests that exercise `svd_block_sparse(..)` etc. call the BSp
    // default wrapper, which hardcodes Sequential without consulting
    // par_for_*, so Sequential matches the BSp wrapper's intent. Tests for the
    // expert wrapper pass policy explicitly.

    fn par_for_svd(&self, m: usize, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Svd { m, n })
    }

    fn par_for_qr(&self, m: usize, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Qr { m, n })
    }

    fn par_for_lq(&self, m: usize, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Lq { m, n })
    }

    fn par_for_eigh(&self, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Eigh { n })
    }

    fn par_for_eig(&self, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Eig { n })
    }

    fn par_for_solve(&self, n: usize, nrhs: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Solve { n, nrhs })
    }
}

/// Test-only backend that returns `MemoryOrder::RowMajor` from
/// `preferred_order()` so RM-only branches in layout-aware ops can be
/// exercised. The production `NativeBackend` is column-major, leaving the
/// RM branch otherwise unreachable from tests.
///
/// All kernels delegate to the inner `NativeBackend`. GEMM and transpose
/// honor the descriptor's `order` field for both `RowMajor` and
/// `ColumnMajor`. SVD serves a `RowMajor` descriptor by running the inner
/// column-major SVD on the transpose, as its `svd` impl below explains.
/// The rest of the decomposition family (QR, LQ, eigh, tridiag_eigh, eig,
/// solve) is column-major only, so a descriptor constructed with
/// `order: MemoryOrder::RowMajor` and dispatched through this wrapper returns
/// `BackendError::InvalidArgument`. Callers must pass descriptors and
/// buffers consistent with the memory order they expect.
pub(crate) struct RowMajorBackend {
    inner: NativeBackend,
}

impl RowMajorBackend {
    pub(crate) fn new() -> Self {
        Self {
            inner: NativeBackend::new(),
        }
    }
}

impl ComputeBackend for RowMajorBackend {
    fn name(&self) -> &'static str {
        "row-major-test"
    }

    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }

    fn preferred_order(&self) -> MemoryOrder {
        MemoryOrder::RowMajor
    }

    fn gemm<T: Scalar>(&self, desc: GemmDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.gemm(desc)
    }

    fn transpose<T: Scalar>(&self, desc: TransposeDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.transpose(desc)
    }

    /// A row-major `m × n` buffer of `A` is the column-major `n × m` buffer
    /// of `Aᵀ`. The inner SVD of `Aᵀ = U' S V'ᴴ` gives `A = (V'ᴴ)ᵀ S U'ᵀ`,
    /// so the row-major `U` of `A` is the column-major `V'ᴴ` and the
    /// row-major `Vᴴ` of `A` is the column-major `U'`: the call swaps `m`
    /// and `n` and the `u` and `vt` buffers, with no conjugation.
    fn svd<T: Scalar>(&self, desc: SvdDescriptor<'_, T>) -> Result<(), BackendError> {
        match desc.order {
            MemoryOrder::ColumnMajor => self.inner.svd(desc),
            MemoryOrder::RowMajor => self.inner.svd(SvdDescriptor {
                m: desc.n,
                n: desc.m,
                a: desc.a,
                u: desc.vt,
                s: desc.s,
                vt: desc.u,
                order: MemoryOrder::ColumnMajor,
                policy: desc.policy,
            }),
        }
    }

    fn qr<T: Scalar>(&self, desc: QrDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.qr(desc)
    }

    fn lq<T: Scalar>(&self, desc: LqDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.lq(desc)
    }

    fn eigh<T: Scalar>(&self, desc: EighDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.eigh(desc)
    }

    fn tridiag_eigh<T: Scalar>(
        &self,
        desc: TridiagEighDescriptor<'_, T>,
    ) -> Result<(), BackendError> {
        self.inner.tridiag_eigh(desc)
    }

    fn eig<T: Scalar>(&self, desc: EigDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.eig(desc)
    }

    fn solve<T: Scalar>(&self, desc: SolveDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.solve(desc)
    }
}

// `RecordingBackend` delegates every kernel to a full `NativeBackend`, so it
// genuinely supports both storage flavors and declares the capability exactly
// as an out-of-tree backend would (`OpsFor` is deliberately unsealed). This
// lets it be passed to the `OpsFor`-gated twins it exercises.
//
// `RowMajorBackend` deliberately does NOT declare `OpsFor`: it is a partial
// backend (its row-major decomposition paths other than SVD fail at runtime
// with `InvalidArgument` from the column-major-only inner backend), used only to force
// the row-major branch of the `pub(crate)` `*_dense` kernels, which take a plain
// `ComputeBackend`. It is never handed to a gated public twin, so claiming the
// capability would advertise support it does not have.
impl<T: Scalar> OpsFor<DenseStorage<T>> for RecordingBackend {}
impl<T: Scalar> OpsFor<BlockSparseStorage<T>> for RecordingBackend {}

mod tests {
    use ariadnetor_core::backend::MemoryOrder;
    use ariadnetor_core::{Complex, Scalar};
    use ariadnetor_tensor::test_fixtures::{legs, out_in_legs, square_legs};
    use ariadnetor_tensor::{
        BlockCoord, BlockSparseTensorData, ComputeBackendTensorExt, DenseTensor, Direction, Host,
        U1Sector, flat_index,
    };

    use ariadnetor_tensor::{DenseTensorData, Tensor};

    use crate::DenseHostOps;

    use super::{
        BlockScalars, assert_block_eigvals_close, assert_block_scalars_close,
        assert_block_sparse_close, assert_block_sparse_eigenpairs, assert_block_sparse_eq,
        assert_close, assert_columns_orthonormal, assert_dense_close, assert_dense_eq,
        assert_eigenpairs, assert_eigenpairs_in, assert_eigvals_close, assert_eigvals_close_in,
        assert_identity, assert_orthonormal, assert_rows_orthonormal, expand_block_sparse_eigen,
        fill_block, frob_dist, host_dense, mat22, mat22_spectrum, mat23, naive_matmul, svd_product,
    };

    /// Tensor of one charge-0 sector per leg, `extents[i]` wide on leg `i`;
    /// the first `n_out` legs point out and the rest in, so the single
    /// block at the all-zero coordinate has shape `extents`.
    fn one_block(
        extents: &[usize],
        n_out: usize,
        order: MemoryOrder,
    ) -> BlockSparseTensorData<f64, U1Sector> {
        let specs = extents.iter().enumerate().map(|(i, &d)| {
            let dir = if i < n_out {
                Direction::Out
            } else {
                Direction::In
            };
            (vec![(U1Sector(0), d)], dir)
        });
        BlockSparseTensorData::zeros(legs(specs), U1Sector(0), order)
    }

    #[test]
    #[should_panic(expected = "coordinate [1, 0] is out of range")]
    fn fill_block_rejects_an_out_of_range_coordinate() {
        let mut bs = one_block(&[2, 3], 1, MemoryOrder::ColumnMajor);
        fill_block(&mut bs, &[1, 0], &[0.0; 6], 2, 3);
    }

    /// The block `[1, 0]` pairs an outgoing charge 1 with an incoming
    /// charge 0, which flux 0 forbids, so the tensor stores no data for it.
    #[test]
    #[should_panic(expected = "block [1, 0] is not stored")]
    fn fill_block_rejects_a_block_the_flux_forbids() {
        let mut bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
            out_in_legs(
                vec![(U1Sector(0), 2), (U1Sector(1), 1)],
                vec![(U1Sector(0), 3)],
            ),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        fill_block(&mut bs, &[1, 0], &[0.0; 3], 1, 3);
    }

    /// A `[2, 2, 3, 1]` block filled as `4 × 3` from the values `1..=12`.
    /// Row-major storage index `(2 i0 + i1) · 3 + i2` fuses the row as
    /// `2 i0 + i1`, which matches the logical row-major order, so the
    /// buffer is stored as given. Column-major storage index
    /// `i0 + 2 i1 + 4 i2` fuses the row as `i0 + 2 i1`, so storage slot
    /// `k` holds logical entry `(k mod 4, k div 4)`.
    #[test]
    fn fill_block_writes_rank4_block_in_storage_order() {
        let logical: Vec<f64> = (1..=12).map(f64::from).collect();
        for (order, expected) in [
            (MemoryOrder::RowMajor, logical.clone()),
            (
                MemoryOrder::ColumnMajor,
                vec![
                    1.0, 4.0, 7.0, 10.0, 2.0, 5.0, 8.0, 11.0, 3.0, 6.0, 9.0, 12.0,
                ],
            ),
        ] {
            let mut bs = one_block(&[2, 2, 3, 1], 2, order);
            fill_block(&mut bs, &[0, 0, 0, 0], &logical, 4, 3);
            let data = bs.block_data(&BlockCoord(vec![0, 0, 0, 0])).unwrap();
            assert_eq!(data, expected, "{order:?}");
        }
    }

    #[test]
    #[should_panic(expected = "block [0, 0] of shape [2, 3] is not a 3 x 2 matrix")]
    fn fill_block_rejects_transposed_extents() {
        let mut bs = one_block(&[2, 3], 1, MemoryOrder::ColumnMajor);
        fill_block(&mut bs, &[0, 0], &[0.0; 6], 3, 2);
    }

    #[test]
    #[should_panic(expected = "block [0, 0, 0, 0] of shape [2, 1, 3, 1] is not a 1 x 6 matrix")]
    fn fill_block_rejects_an_off_middle_axis_split() {
        let mut bs = one_block(&[2, 1, 3, 1], 2, MemoryOrder::ColumnMajor);
        fill_block(&mut bs, &[0, 0, 0, 0], &[0.0; 6], 1, 6);
    }

    #[test]
    #[should_panic(expected = "block [0, 0, 0] of shape [2, 3, 1] is not a 2 x 3 matrix")]
    fn fill_block_rejects_an_odd_rank_block() {
        let mut bs = one_block(&[2, 3, 1], 1, MemoryOrder::ColumnMajor);
        fill_block(&mut bs, &[0, 0, 0], &[0.0; 6], 2, 3);
    }

    #[test]
    #[should_panic(expected = "logical buffer length differs from 2 x 3")]
    fn fill_block_rejects_a_long_logical_buffer() {
        let mut bs = one_block(&[2, 3], 1, MemoryOrder::ColumnMajor);
        fill_block(&mut bs, &[0, 0], &[0.0; 7], 2, 3);
    }

    /// One leg's sector list: charges 0 and 1, each of width 1.
    fn two_unit_sectors() -> Vec<(U1Sector, usize)> {
        vec![(U1Sector(0), 1), (U1Sector(1), 1)]
    }

    /// `square_legs([(0,2),(1,3)])` at flux 0 in `order`, entries `1, 2, …`
    /// block by block.
    fn ramp_square(order: MemoryOrder) -> BlockSparseTensorData<f64, U1Sector> {
        let mut bs = BlockSparseTensorData::zeros(
            square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 3)]),
            U1Sector(0),
            order,
        );
        let coords: Vec<BlockCoord> = bs.block_metas().iter().map(|m| m.coord.clone()).collect();
        let mut next = 0.0;
        for coord in &coords {
            for v in bs.block_data_mut(coord).unwrap() {
                next += 1.0;
                *v = next;
            }
        }
        bs
    }

    #[test]
    fn block_sparse_close_accepts_a_difference_below_atol() {
        for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
            let a = ramp_square(order);
            let mut b = a.clone();
            b.block_data_mut(&BlockCoord(vec![0, 0])).unwrap()[0] += 1e-12;
            assert_block_sparse_close(&a, &b, 1e-10);
        }
    }

    #[test]
    fn block_sparse_close_accepts_complex_entries() {
        let mut a = BlockSparseTensorData::<Complex<f64>, U1Sector>::zeros(
            square_legs(two_unit_sectors()),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        a.block_data_mut(&BlockCoord(vec![1, 1])).unwrap()[0] = Complex::new(1.0, -2.0);
        assert_block_sparse_close(&a, &a.clone(), 1e-10);
    }

    #[test]
    #[should_panic(expected = "tensor shape mismatch")]
    fn block_sparse_close_rejects_a_shape_mismatch() {
        let a = one_block(&[2, 3], 1, MemoryOrder::ColumnMajor);
        let b = one_block(&[3, 2], 1, MemoryOrder::ColumnMajor);
        assert_block_sparse_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "memory order mismatch")]
    fn block_sparse_close_rejects_an_order_mismatch() {
        let a = one_block(&[2, 3], 1, MemoryOrder::ColumnMajor);
        let b = one_block(&[2, 3], 1, MemoryOrder::RowMajor);
        assert_block_sparse_close(&a, &b, 1e-10);
    }

    /// The same Out/In legs at flux 0 and at flux 1.
    #[test]
    #[should_panic(expected = "flux mismatch")]
    fn block_sparse_close_rejects_a_flux_mismatch() {
        let legs = square_legs(two_unit_sectors());
        let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
            legs.clone(),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        let b = BlockSparseTensorData::<f64, U1Sector>::zeros(
            legs,
            U1Sector(1),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_close(&a, &b, 1e-10);
    }

    /// Out/In and In/Out legs over charges `{0, 1}` both store `(0,0)` and
    /// `(1,1)` at flux 0, as `1 x 1` blocks: only the directions differ.
    #[test]
    #[should_panic(expected = "leg 0 direction mismatch")]
    fn block_sparse_close_rejects_flipped_directions() {
        let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
            square_legs(two_unit_sectors()),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        let b = BlockSparseTensorData::<f64, U1Sector>::zeros(
            legs([
                (two_unit_sectors(), Direction::In),
                (two_unit_sectors(), Direction::Out),
            ]),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_close(&a, &b, 1e-10);
    }

    /// Swapping the sector widths of both legs keeps shape `[5, 5]`, the
    /// coordinates `(0,0), (1,1)` and six entries per block, but turns each
    /// `2 x 3` block into `3 x 2` and back.
    #[test]
    #[should_panic(expected = "leg 0 sector mismatch")]
    fn block_sparse_close_rejects_swapped_sector_widths() {
        let (narrow, wide) = (
            vec![(U1Sector(0), 2), (U1Sector(1), 3)],
            vec![(U1Sector(0), 3), (U1Sector(1), 2)],
        );
        let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
            out_in_legs(narrow.clone(), wide.clone()),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        let b = BlockSparseTensorData::<f64, U1Sector>::zeros(
            out_in_legs(wide, narrow),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "block [1, 1]: index 4:")]
    fn block_sparse_close_rejects_a_differing_entry() {
        let a = ramp_square(MemoryOrder::ColumnMajor);
        let mut b = a.clone();
        b.block_data_mut(&BlockCoord(vec![1, 1])).unwrap()[4] += 1.0;
        assert_block_sparse_close(&a, &b, 1e-10);
    }

    fn scalars(values: Vec<(i32, Vec<f64>)>) -> BlockScalars<f64, U1Sector> {
        BlockScalars {
            values: values.into_iter().map(|(q, v)| (U1Sector(q), v)).collect(),
        }
    }

    #[test]
    fn block_scalars_close_accepts_a_difference_below_atol() {
        let a = scalars(vec![(0, vec![1.0, 2.0]), (1, vec![3.0])]);
        let b = scalars(vec![(0, vec![1.0, 2.0 + 1e-12]), (1, vec![3.0])]);
        assert_block_scalars_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "sector count mismatch")]
    fn block_scalars_close_rejects_a_sector_count_mismatch() {
        let a = scalars(vec![(0, vec![1.0]), (1, vec![3.0])]);
        let b = scalars(vec![(0, vec![1.0])]);
        assert_block_scalars_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "sector mismatch")]
    fn block_scalars_close_rejects_a_sector_mismatch() {
        let a = scalars(vec![(0, vec![1.0])]);
        let b = scalars(vec![(1, vec![1.0])]);
        assert_block_scalars_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn block_scalars_close_rejects_a_value_count_mismatch() {
        let a = scalars(vec![(0, vec![1.0, 2.0])]);
        let b = scalars(vec![(0, vec![1.0])]);
        assert_block_scalars_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "sector U1Sector(1): index 1:")]
    fn block_scalars_close_rejects_a_differing_value() {
        let a = scalars(vec![(0, vec![1.0, 2.0]), (1, vec![3.0, 4.0])]);
        let b = scalars(vec![(0, vec![1.0, 2.0]), (1, vec![3.0, 4.5])]);
        assert_block_scalars_close(&a, &b, 1e-10);
    }

    /// A pair `1 ± i` whose real parts differ by rounding noise sorts by
    /// that noise, so sorting both lists by real part would pair `1 - i`
    /// with `1 + i`; a pairing by distance does not.
    #[test]
    fn eigvals_close_pairs_a_noisy_conjugate_pair() {
        let noisy = 1.0 + f64::EPSILON;
        let a = [Complex::new(noisy, 1.0), Complex::new(1.0, -1.0)];
        let b = [Complex::new(1.0, 1.0), Complex::new(noisy, -1.0)];
        assert_eigvals_close(&a, &b, 1e-10);
    }

    /// Within `atol = 1e-10`, `0` lies near both `±0.5e-10`, and `0.9e-10`
    /// near `0.5e-10` alone. Pairing `0` with `0.5e-10`, a nearest entry,
    /// would leave `0.9e-10` with `-0.5e-10`; pairing `0` with `-0.5e-10`
    /// and `0.9e-10` with `0.5e-10` keeps both pairs within `atol`.
    #[test]
    fn eigvals_close_pairs_a_cluster() {
        let r = Complex::<f64>::from;
        let a = [r(0.0), r(0.9e-10)];
        let b = [r(0.5e-10), r(-0.5e-10)];
        assert_eigvals_close(&a, &b, 1e-10);
    }

    #[test]
    fn eigvals_close_ignores_order() {
        let a = [
            Complex::new(2.0, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(1.0, -1.0),
        ];
        let b = [a[2], a[0], a[1]];
        assert_eigvals_close(&a, &b, 1e-10);
    }

    /// The matching eigenvectors as the columns of a row-major `2 x 2`.
    const TRUE_V: [f64; 4] = [1.0, 2.0, -1.0, 1.0];

    /// [`mat22`] with eigenvalues `w` and eigenvector columns `v_rowmajor`.
    fn eigen_fixture(
        w: [Complex<f64>; 2],
        v_rowmajor: [f64; 4],
    ) -> (
        DenseTensor<f64>,
        DenseTensor<Complex<f64>>,
        DenseTensor<Complex<f64>>,
    ) {
        let host = Host::shared();
        let a = mat22();
        let w = host.dense(w.to_vec(), vec![2]);
        let mut v = host.dense(vec![Complex::new(0.0, 0.0); 4], vec![2, 2]);
        for (k, &x) in v_rowmajor.iter().enumerate() {
            v.set([k / 2, k % 2], Complex::from(x));
        }
        (a, w, v)
    }

    #[test]
    fn eigenpairs_accepts_true_eigenpairs() {
        let (a, w, v) = eigen_fixture(mat22_spectrum(), TRUE_V);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    /// [`mat22`] stored row-major and its eigenvector matrix stored
    /// column-major, the buffers of [`mat22_buffers`] in each order.
    #[test]
    fn eigenpairs_accepts_matrices_in_different_orders() {
        let (a, _) = mat22_buffers(MemoryOrder::RowMajor);
        let (_, v) = mat22_buffers(MemoryOrder::ColumnMajor);
        let a = dense_in(a.to_vec(), vec![2, 2], MemoryOrder::RowMajor);
        let v = dense_in(v.to_vec(), vec![2, 2], MemoryOrder::ColumnMajor);
        let w = Host::shared().dense(mat22_spectrum().to_vec(), vec![2]);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "eigenvector 0 is zero")]
    fn eigenpairs_rejects_a_zero_column() {
        let (a, w, v) = eigen_fixture(mat22_spectrum(), [0.0, 2.0, 0.0, 1.0]);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    /// The rotation `[[0, -1], [1, 0]]` has eigenvalue `i` with eigenvector
    /// `(1, -i)` and eigenvalue `-i` with eigenvector `(1, i)`, so the
    /// residual check runs on nonzero imaginary parts.
    fn rotation_fixture(
        w: [Complex<f64>; 2],
    ) -> (
        DenseTensor<f64>,
        DenseTensor<Complex<f64>>,
        DenseTensor<Complex<f64>>,
    ) {
        let i = Complex::new(0.0, 1.0);
        let mut a = DenseTensor::<f64>::zeros(vec![2, 2]);
        a.set([0, 1], -1.0);
        a.set([1, 0], 1.0);
        let mut v = DenseTensor::<Complex<f64>>::zeros(vec![2, 2]);
        for (r, c, x) in [
            (0, 0, 1.0.into()),
            (1, 0, -i),
            (0, 1, 1.0.into()),
            (1, 1, i),
        ] {
            v.set([r, c], x);
        }
        (a, Host::shared().dense(w.to_vec(), vec![2]), v)
    }

    #[test]
    fn eigenpairs_accepts_complex_eigenpairs() {
        let i = Complex::new(0.0, 1.0);
        let (a, w, v) = rotation_fixture([i, -i]);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    /// Conjugating the eigenvalues leaves `A v_0 = (i, 1)` against
    /// `-i (1, -i) = (-i, -1)`, off at index 0. With
    /// `eigenpairs_accepts_complex_eigenpairs`, which fails if the imaginary
    /// part of `w` is dropped, this pins the residual to the full eigenvalue.
    #[test]
    #[should_panic(expected = "eigenpair 0: index 0:")]
    fn eigenpairs_rejects_conjugated_complex_eigenvalues() {
        let i = Complex::new(0.0, 1.0);
        let (a, w, v) = rotation_fixture([-i, i]);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "eigenpair 0: index 0:")]
    fn eigenpairs_rejects_a_wrong_eigenvalue() {
        let (a, w, v) = eigen_fixture([3.0, 5.0].map(Complex::from), TRUE_V);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "a is not a matrix")]
    fn eigenpairs_rejects_a_vector() {
        let (_, w, v) = eigen_fixture(mat22_spectrum(), TRUE_V);
        let a = Host::shared().dense(vec![1.0, 2.0], vec![2]);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "a is not square")]
    fn eigenpairs_rejects_a_non_square_matrix() {
        let (_, w, v) = eigen_fixture(mat22_spectrum(), TRUE_V);
        let a = Host::shared().dense(vec![0.0; 6], vec![2, 3]);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "v does not match a's shape")]
    fn eigenpairs_rejects_a_mismatched_v() {
        let (a, w, _) = eigen_fixture(mat22_spectrum(), TRUE_V);
        let v = Host::shared().dense(vec![Complex::new(1.0, 0.0); 3], vec![3, 1]);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "w does not hold one eigenvalue per column")]
    fn eigenpairs_rejects_a_short_w() {
        let (a, _, v) = eigen_fixture(mat22_spectrum(), TRUE_V);
        let w = Host::shared().dense(vec![Complex::new(2.0, 0.0)], vec![1]);
        assert_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "eigenvalue 0 (NaN+0i) of the first list has no partner")]
    fn eigvals_close_rejects_a_nan() {
        let a = [Complex::new(f64::NAN, 0.0), Complex::new(1.0, 0.0)];
        assert_eigvals_close(&a, &a, 1e-10);
    }

    #[test]
    fn identity_accepts_a_near_identity() {
        assert_identity("case", &[1.0, 1e-12, 0.0, 1.0], 2, 1e-10);
        let c = Complex::<f64>::from;
        assert_identity("case", &[c(1.0), c(0.0), c(1e-12), c(1.0)], 2, 1e-10);
    }

    #[test]
    #[should_panic(expected = "case: length mismatch: 3 vs 4")]
    fn identity_rejects_a_wrong_size() {
        assert_identity("case", &[1.0, 0.0, 1.0], 2, 1e-10);
    }

    #[test]
    #[should_panic(expected = "case: index 2:")]
    fn identity_rejects_an_off_diagonal_entry() {
        assert_identity("case", &[1.0, 0.0, 0.5, 1.0], 2, 1e-10);
    }

    /// Both eigenvalues of `a` lie within `atol` of `b[0]` alone, so only a
    /// many-to-one pairing would cover them.
    #[test]
    #[should_panic(expected = "eigenvalue 1 (1+0i) of the first list has no partner")]
    fn eigvals_close_rejects_a_repeated_eigenvalue_against_distinct_ones() {
        let r = Complex::<f64>::from;
        assert_eigvals_close(&[r(1.0), r(1.0)], &[r(1.0), r(2.0)], 1e-10);
    }

    /// `[1, 0, 0, 0, 1, 0]` is, column-major, the `3 x 2` matrix with
    /// columns `e1` and `e2`, and, row-major, the `2 x 3` matrix with rows
    /// `e1` and `e2`. `[1, 0, 0, 1, 0, 0]` is the same pair of matrices in
    /// the other order.
    #[test]
    fn orthonormal_accepts_unit_vectors_in_both_orders() {
        let first = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let second = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        for (q, cols_order, rows_order) in [
            (first, MemoryOrder::ColumnMajor, MemoryOrder::RowMajor),
            (second, MemoryOrder::RowMajor, MemoryOrder::ColumnMajor),
        ] {
            assert_columns_orthonormal("case", &q, (3, 2), cols_order, 1e-12);
            assert_rows_orthonormal("case", &q, (2, 3), rows_order, 1e-12);
        }
    }

    /// Column-major `[1, 1, 0, 1, 0, 0]` is the `2 x 3` matrix with rows
    /// `e1` and `e1 + e2`, whose Gram matrix `[[1, 1], [1, 2]]` is off the
    /// identity first at index 1.
    #[test]
    #[should_panic(expected = "case: index 1:")]
    fn rows_orthonormal_rejects_non_orthogonal_column_major_rows() {
        let q = [1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        assert_rows_orthonormal("case", &q, (2, 3), MemoryOrder::ColumnMajor, 1e-12);
    }

    #[test]
    #[should_panic(expected = "case: a 0 x 3 matrix has no rows to check")]
    fn rows_orthonormal_rejects_a_matrix_without_rows() {
        assert_rows_orthonormal::<f64>("case", &[], (0, 3), MemoryOrder::RowMajor, 1e-12);
    }

    /// `(1, i) / √2` has unit norm only under the conjugate inner product:
    /// without conjugation its square would sum to `(1 + i²) / 2 = 0`.
    #[test]
    fn orthonormal_conjugates_complex_columns() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let q = [Complex::new(s, 0.0), Complex::new(0.0, s)];
        assert_columns_orthonormal("case", &q, (2, 1), MemoryOrder::ColumnMajor, 1e-12);
    }

    /// Columns `e1` and `e1 + e2` have Gram matrix `[[1, 1], [1, 2]]`, off
    /// the identity first at column-major index 1.
    #[test]
    #[should_panic(expected = "case: index 1:")]
    fn orthonormal_rejects_non_orthogonal_columns() {
        let q = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        assert_columns_orthonormal("case", &q, (3, 2), MemoryOrder::ColumnMajor, 1e-12);
    }

    #[test]
    #[should_panic(expected = "case: 5 entries do not form a 3 x 2 matrix")]
    fn orthonormal_rejects_a_wrong_size() {
        let q = [1.0, 0.0, 0.0, 0.0, 1.0];
        assert_columns_orthonormal("case", &q, (3, 2), MemoryOrder::ColumnMajor, 1e-12);
    }

    #[test]
    #[should_panic(expected = "case: a 3 x 0 matrix has no columns to check")]
    fn orthonormal_rejects_a_matrix_without_columns() {
        assert_columns_orthonormal::<f64>("case", &[], (3, 0), MemoryOrder::ColumnMajor, 1e-12);
    }

    /// The buffers of `orthonormal_accepts_unit_vectors_in_both_orders` as
    /// `3 x 2` tensors whose columns are `e1` and `e2` in either order.
    #[test]
    fn orthonormal_tensor_accepts_unit_columns_in_both_orders() {
        for (q, order) in [
            ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], MemoryOrder::ColumnMajor),
            ([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], MemoryOrder::RowMajor),
        ] {
            let q = dense_in(q.to_vec(), vec![3, 2], order);
            assert_orthonormal(&q, "case");
        }
    }

    /// The column-major buffer of `orthonormal_rejects_non_orthogonal_columns`
    /// as a tensor: columns `e1` and `e1 + e2`.
    #[test]
    #[should_panic(expected = "case: index 1:")]
    fn orthonormal_tensor_rejects_non_orthogonal_columns() {
        let q = vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let q = dense_in(q, vec![3, 2], MemoryOrder::ColumnMajor);
        assert_orthonormal(&q, "case");
    }

    /// Row-major `[1, 0, 0, 1, 1, 0]` has rows `e1` and `e1 + e2`, whose
    /// Gram matrix `[[1, 1], [1, 2]]` is off the identity first at index 1.
    #[test]
    #[should_panic(expected = "case: index 1:")]
    fn rows_orthonormal_rejects_non_orthogonal_rows() {
        let q = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        assert_rows_orthonormal("case", &q, (2, 3), MemoryOrder::RowMajor, 1e-12);
    }

    #[test]
    #[should_panic(expected = "case: 5 entries do not form a 2 x 3 matrix")]
    fn rows_orthonormal_rejects_a_wrong_size() {
        let q = [1.0, 0.0, 0.0, 0.0, 1.0];
        assert_rows_orthonormal("case", &q, (2, 3), MemoryOrder::RowMajor, 1e-12);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn eigvals_close_rejects_a_count_mismatch() {
        let a = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
        assert_eigvals_close(&a, &a[..1], 1e-10);
    }

    #[test]
    #[should_panic(expected = "eigenvalue 1 (2+0i) of the first list has no partner")]
    fn eigvals_close_rejects_a_differing_value() {
        let a = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
        let b = [Complex::new(2.5, 0.0), Complex::new(1.0, 0.0)];
        assert_eigvals_close(&a, &b, 1e-10);
    }

    // ---- assert_close distance ----------------------------------------

    /// A difference of `1e-170` squares to `1e-340`, which rounds to zero,
    /// so only a distance formed without squaring rejects it at `1e-180`.
    #[test]
    #[should_panic(expected = "index 0:")]
    fn close_rejects_a_difference_whose_square_underflows() {
        assert_close(&[1e-170], &[0.0], 1e-180);
    }

    /// A difference of `1e200` squares to infinity, so only a distance
    /// formed without squaring accepts it at `1e201`.
    #[test]
    fn close_accepts_a_difference_whose_square_overflows() {
        assert_close(&[1e200], &[0.0], 1e201);
    }

    /// The modulus of `1e200 (1 + i)` is about `1.41e200`, below `1e201`,
    /// while the sum of its squared parts overflows.
    #[test]
    fn close_accepts_a_complex_difference_whose_squares_overflow() {
        let z = |re: f64, im: f64| Complex::new(re, im);
        assert_close(&[z(1e200, 1e200)], &[z(0.0, 0.0)], 1e201);
    }

    /// Each part of `0.8 atol (1 + i)` lies below `atol`, but its modulus,
    /// about `1.13 atol`, does not.
    #[test]
    #[should_panic(expected = "index 0:")]
    fn close_rejects_a_complex_difference_by_its_modulus() {
        let atol = 1e-10;
        let d = Complex::new(0.8 * atol, 0.8 * atol);
        assert_close(&[d], &[Complex::new(0.0, 0.0)], atol);
    }

    // ---- dense comparisons ----------------------------------------------

    /// A dense tensor of `shape` holding the buffer `data` in `order`.
    fn dense_in<T: Scalar>(data: Vec<T>, shape: Vec<usize>, order: MemoryOrder) -> DenseTensor<T> {
        Tensor::from_data(DenseTensorData::from_raw_parts(data, shape, order))
    }

    /// A `2 x 2` tensor holding the buffer `[1, 2, 3, 4]` in `order`.
    fn square_in(order: MemoryOrder) -> DenseTensor<f64> {
        dense_in(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], order)
    }

    #[test]
    fn dense_close_accepts_a_difference_below_atol() {
        let a = mat23();
        let mut b = a.clone();
        b.data_slice_mut()[1] += 1e-12;
        assert_dense_close(&a, &b, 1e-10);
        let c = Complex::<f64>::from;
        let z = Host::shared().dense(vec![c(1.0), c(-2.0)], vec![2]);
        assert_dense_close(&z, &z.clone(), 1e-10);
    }

    /// The same six values as `[2, 3]` and as `[3, 2]`.
    #[test]
    #[should_panic(expected = "tensor shape mismatch")]
    fn dense_close_rejects_a_transposed_shape() {
        let b = host_dense(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        assert_dense_close(&mat23(), &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "memory order mismatch")]
    fn dense_close_rejects_an_order_mismatch() {
        let a = square_in(MemoryOrder::RowMajor);
        let b = square_in(MemoryOrder::ColumnMajor);
        assert_dense_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "index 1:")]
    fn dense_close_rejects_a_differing_entry() {
        let a = square_in(MemoryOrder::ColumnMajor);
        let mut b = a.clone();
        b.data_slice_mut()[1] += 1.0;
        assert_dense_close(&a, &b, 1e-10);
    }

    #[test]
    fn dense_eq_accepts_equal_tensors() {
        assert_dense_eq(&mat23(), &mat23());
    }

    #[test]
    #[should_panic(expected = "tensor shape mismatch")]
    fn dense_eq_rejects_a_transposed_shape() {
        let b = host_dense(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        assert_dense_eq(&mat23(), &b);
    }

    #[test]
    #[should_panic(expected = "memory order mismatch")]
    fn dense_eq_rejects_an_order_mismatch() {
        let a = square_in(MemoryOrder::RowMajor);
        let b = square_in(MemoryOrder::ColumnMajor);
        assert_dense_eq(&a, &b);
    }

    /// `1.0` and `1.0 + 2⁻⁵²` differ by one unit in the last place, which a
    /// tolerance would accept and exact equality does not.
    #[test]
    #[should_panic(expected = "entry mismatch")]
    fn dense_eq_rejects_a_one_ulp_difference() {
        let a = square_in(MemoryOrder::ColumnMajor);
        let mut b = a.clone();
        b.data_slice_mut()[0] += f64::EPSILON;
        assert_dense_eq(&a, &b);
    }

    // ---- exact block-sparse comparison ----------------------------------

    #[test]
    fn block_sparse_eq_accepts_a_copy() {
        for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
            let a = ramp_square(order);
            assert_block_sparse_eq(&a, &a.clone());
        }
    }

    #[test]
    #[should_panic(expected = "memory order mismatch")]
    fn block_sparse_eq_rejects_an_order_mismatch() {
        let a = ramp_square(MemoryOrder::RowMajor);
        let b = ramp_square(MemoryOrder::ColumnMajor);
        assert_block_sparse_eq(&a, &b);
    }

    #[test]
    #[should_panic(expected = "block [1, 1] mismatch")]
    fn block_sparse_eq_rejects_a_one_ulp_difference() {
        let a = ramp_square(MemoryOrder::ColumnMajor);
        let mut b = a.clone();
        let x = &mut b.block_data_mut(&BlockCoord(vec![1, 1])).unwrap()[4];
        *x = f64::from_bits(x.to_bits() + 1);
        assert_block_sparse_eq(&a, &b);
    }

    // ---- per-sector eigenvalues -----------------------------------------

    fn eigvals(values: Vec<(i32, Vec<f64>)>) -> BlockScalars<Complex<f64>, U1Sector> {
        BlockScalars {
            values: values
                .into_iter()
                .map(|(q, v)| (U1Sector(q), v.into_iter().map(Complex::from).collect()))
                .collect(),
        }
    }

    #[test]
    #[should_panic(expected = "case: length mismatch")]
    fn eigvals_close_in_names_a_count_mismatch() {
        let a = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
        assert_eigvals_close_in("case", &a, &a[..1], 1e-10);
    }

    #[test]
    #[should_panic(expected = "case: eigenvalue 1 (2+0i) of the first list has no partner")]
    fn eigvals_close_in_names_a_differing_value() {
        let a = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
        let b = [Complex::new(1.0, 0.0), Complex::new(2.5, 0.0)];
        assert_eigvals_close_in("case", &a, &b, 1e-10);
    }

    #[test]
    fn block_eigvals_close_ignores_order_within_a_sector() {
        let a = eigvals(vec![(0, vec![1.0, 2.0]), (1, vec![3.0, 4.0, 5.0])]);
        let b = eigvals(vec![(0, vec![2.0, 1.0]), (1, vec![5.0, 3.0, 4.0])]);
        assert_block_eigvals_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "sector count mismatch")]
    fn block_eigvals_close_rejects_a_sector_count_mismatch() {
        let a = eigvals(vec![(0, vec![1.0]), (1, vec![3.0])]);
        let b = eigvals(vec![(0, vec![1.0])]);
        assert_block_eigvals_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "sector mismatch")]
    fn block_eigvals_close_rejects_a_sector_mismatch() {
        let a = eigvals(vec![(0, vec![1.0])]);
        let b = eigvals(vec![(1, vec![1.0])]);
        assert_block_eigvals_close(&a, &b, 1e-10);
    }

    #[test]
    #[should_panic(expected = "sector U1Sector(1): eigenvalue")]
    fn block_eigvals_close_names_the_sector_of_a_differing_value() {
        let a = eigvals(vec![(0, vec![1.0, 2.0]), (1, vec![3.0, 4.0])]);
        let b = eigvals(vec![(0, vec![2.0, 1.0]), (1, vec![4.0, 3.5])]);
        assert_block_eigvals_close(&a, &b, 1e-10);
    }

    // ---- flat eigenpairs ------------------------------------------------

    /// [`mat22`] and its eigenvector matrix, columns `(1, -1)` and `(2, 1)`,
    /// as flat buffers in `order`.
    fn mat22_buffers(order: MemoryOrder) -> ([f64; 4], [Complex<f64>; 4]) {
        let c = Complex::<f64>::from;
        match order {
            MemoryOrder::RowMajor => ([4.0, 2.0, 1.0, 3.0], TRUE_V.map(c)),
            MemoryOrder::ColumnMajor => ([4.0, 1.0, 2.0, 3.0], [1.0, -1.0, 2.0, 1.0].map(c)),
        }
    }

    /// [`mat22`] is not symmetric, so reading either buffer in the other
    /// order would see `Aᵀ`, whose eigenvectors differ: the accepting case
    /// in each order pins the order the helper reads in.
    #[test]
    fn eigenpairs_in_accepts_mat22_in_both_orders() {
        for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
            let (a, v) = mat22_buffers(order);
            assert_eigenpairs_in("case", &a, &mat22_spectrum(), &v, 2, order, 1e-12);
        }
    }

    /// The rotation `[[0, -1], [1, 0]]` as a complex operand, with
    /// eigenvalue `i` for `(1, -i)` and `-i` for `(1, i)`.
    #[test]
    fn eigenpairs_in_accepts_a_complex_operand() {
        let (zero, one, i) = (
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 1.0),
        );
        let a = [zero, -one, one, zero];
        let v = [one, one, -i, i];
        assert_eigenpairs_in("case", &a, &[i, -i], &v, 2, MemoryOrder::RowMajor, 1e-12);
    }

    #[test]
    #[should_panic(expected = "case: eigenvector 0 is zero")]
    fn eigenpairs_in_rejects_a_zero_column() {
        let (a, _) = mat22_buffers(MemoryOrder::RowMajor);
        let c = Complex::<f64>::from;
        let v = [0.0, 2.0, 0.0, 1.0].map(c);
        let order = MemoryOrder::RowMajor;
        assert_eigenpairs_in("case", &a, &mat22_spectrum(), &v, 2, order, 1e-12);
    }

    #[test]
    #[should_panic(expected = "case: a holds 3 entries, not 2 x 2")]
    fn eigenpairs_in_rejects_a_short_a() {
        let (a, v) = mat22_buffers(MemoryOrder::RowMajor);
        let order = MemoryOrder::RowMajor;
        assert_eigenpairs_in("case", &a[..3], &mat22_spectrum(), &v, 2, order, 1e-12);
    }

    #[test]
    #[should_panic(expected = "case: v holds 3 entries, not 2 x 2")]
    fn eigenpairs_in_rejects_a_short_v() {
        let (a, v) = mat22_buffers(MemoryOrder::RowMajor);
        let order = MemoryOrder::RowMajor;
        assert_eigenpairs_in("case", &a, &mat22_spectrum(), &v[..3], 2, order, 1e-12);
    }

    #[test]
    #[should_panic(expected = "case: w holds 1 eigenvalues, not 2")]
    fn eigenpairs_in_rejects_a_short_w() {
        let (a, v) = mat22_buffers(MemoryOrder::RowMajor);
        let order = MemoryOrder::RowMajor;
        assert_eigenpairs_in("case", &a, &mat22_spectrum()[..1], &v, 2, order, 1e-12);
    }

    // ---- matrix product -------------------------------------------------

    /// The product does not depend on the orders its factors are stored in.
    #[test]
    fn naive_matmul_matches_contract_in_every_order_pair() {
        let (a, b) = (mat22(), mat23());
        let expected = a.contract(&b, "ab,bc->ac").unwrap();
        let orders = [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor];
        for (oa, ob) in orders.iter().flat_map(|&oa| orders.map(|ob| (oa, ob))) {
            let product = naive_matmul(&a.reordered(oa), &b.reordered(ob));
            assert_eq!(product.order(), oa);
            let dist = frob_dist(&product, &expected);
            assert!(dist < 1e-12, "{oa:?} {ob:?}: {dist}");
        }
    }

    #[test]
    #[should_panic(expected = "inner extents differ")]
    fn naive_matmul_rejects_differing_inner_extents() {
        naive_matmul(&mat23(), &mat23());
    }

    #[test]
    #[should_panic(expected = "U's columns do not match S")]
    fn svd_product_rejects_a_wider_u() {
        let s = host_dense(vec![1.0; 2], vec![2]);
        svd_product(mat23().data(), s.data(), mat23().data());
    }

    #[test]
    #[should_panic(expected = "Vᴴ's rows do not match S")]
    fn svd_product_rejects_a_taller_vt() {
        let s = host_dense(vec![1.0; 2], vec![2]);
        let vt = host_dense(vec![1.0; 3], vec![3, 1]);
        svd_product(mat22().data(), s.data(), vt.data());
    }

    // ---- dense expansion of a block-sparse eigenproblem -----------------

    #[test]
    fn expanded_eigen_lists_eigenvalues_along_the_bond() {
        let c = Complex::<f64>::from;
        for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
            let (a, w, v) = bs_eigen_fixture(order);
            let dense = expand_block_sparse_eigen(&a, &w, &v, &two_sectors());
            assert_eq!(dense.n, 3, "{order:?}");
            assert_eq!(dense.order, order);
            let row_major = [4.0, 2.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 3.0];
            let vectors = [1.0, 2.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0].map(c);
            for (i, j) in (0..9).map(|k| (k / 3, k % 3)) {
                let at = flat_index(&[i, j], &[3, 3], order);
                assert_eq!(dense.a[at], row_major[3 * i + j], "{order:?} a[{i}, {j}]");
                assert_eq!(dense.v[at], vectors[3 * i + j], "{order:?} v[{i}, {j}]");
            }
            assert_eq!(dense.w, [2.0, 5.0, 3.0].map(c), "{order:?}");
        }
    }

    /// An `Out` bond in place of the `In` one, over the same sectors.
    #[test]
    #[should_panic(expected = "leg 1 direction mismatch")]
    fn expanded_eigen_rejects_an_outgoing_bond() {
        let (a, w, _) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let v = BlockSparseTensorData::<Complex<f64>, U1Sector>::zeros(
            legs([
                (two_sectors(), Direction::Out),
                (two_sectors(), Direction::Out),
            ]),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        expand_block_sparse_eigen(&a, &w, &v, &two_sectors());
    }

    #[test]
    #[should_panic(expected = "eigenvalue sectors or counts differ from bond")]
    fn expanded_eigen_rejects_a_missing_eigenvalue_sector() {
        let (a, mut w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        w.values.pop();
        expand_block_sparse_eigen(&a, &w, &v, &two_sectors());
    }

    #[test]
    #[should_panic(expected = "eigenvalue sectors or counts differ from bond")]
    fn expanded_eigen_rejects_a_missing_eigenvalue() {
        let (a, mut w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        w.values[0].1.pop();
        expand_block_sparse_eigen(&a, &w, &v, &two_sectors());
    }

    /// `w`, `v` and `bond` agree on charge 2, which `a`'s row leg lacks.
    #[test]
    #[should_panic(expected = "bond's extents do not add up to a's rows")]
    fn expanded_eigen_rejects_a_bond_with_an_extra_sector() {
        let (a, mut w, _) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        w.values.push((U1Sector(2), vec![Complex::new(0.0, 0.0)]));
        let mut bond = two_sectors();
        bond.push((U1Sector(2), 1));
        let v = BlockSparseTensorData::<Complex<f64>, U1Sector>::zeros(
            out_in_legs(two_sectors(), bond.clone()),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        expand_block_sparse_eigen(&a, &w, &v, &bond);
    }

    /// Expand the fixture's `w` and `v` with a zero operator at `flux` that has
    /// one leg over [`two_sectors`] per entry of `directions`.
    fn expand_with_operator(directions: &[Direction], flux: i32) {
        let (_, w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
            legs(directions.iter().map(|&dir| (two_sectors(), dir))),
            U1Sector(flux),
            MemoryOrder::ColumnMajor,
        );
        expand_block_sparse_eigen(&a, &w, &v, &two_sectors());
    }

    #[test]
    #[should_panic(expected = "a is not at identity flux")]
    fn expanded_eigen_rejects_a_nonidentity_flux() {
        expand_with_operator(&[Direction::Out, Direction::In], 1);
    }

    #[test]
    #[should_panic(expected = "a's column legs do not mirror its row legs")]
    fn expanded_eigen_rejects_legs_of_one_direction() {
        expand_with_operator(&[Direction::Out, Direction::Out], 0);
    }

    /// The first two legs mirror each other; the third has no partner.
    #[test]
    #[should_panic(expected = "a's column legs do not mirror its row legs")]
    fn expanded_eigen_rejects_an_odd_number_of_legs() {
        expand_with_operator(&[Direction::Out, Direction::In, Direction::In], 0);
    }

    /// Row legs of widths 1 and 2 against column legs of widths 2 and 1. The
    /// operator is zero, so its eigenpair equation holds under any numbering
    /// of the basis and only the leg check can reject it.
    #[test]
    #[should_panic(expected = "a's column legs do not mirror its row legs")]
    fn expanded_eigen_rejects_swapped_column_legs() {
        let a = one_block(&[1, 2, 2, 1], 2, MemoryOrder::ColumnMajor);
        let leg = |width, dir| (vec![(U1Sector(0), width)], dir);
        let mut v = BlockSparseTensorData::<Complex<f64>, U1Sector>::zeros(
            legs([
                leg(1, Direction::Out),
                leg(2, Direction::Out),
                leg(2, Direction::In),
            ]),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        let one = Complex::new(1.0, 0.0);
        let zero = Complex::new(0.0, 0.0);
        v.block_data_mut(&BlockCoord(vec![0, 0, 0]))
            .unwrap()
            .copy_from_slice(&[one, zero, zero, one]);
        let w = BlockScalars {
            values: vec![(U1Sector(0), vec![zero; 2])],
        };
        let e = expand_block_sparse_eigen(&a, &w, &v, &[(U1Sector(0), 2)]);
        assert_eigenpairs_in("case", &e.a, &e.w, &e.v, e.n, e.order, 1e-12);
    }

    // ---- block-sparse eigenpairs ----------------------------------------

    type BsEigen = (
        BlockSparseTensorData<f64, U1Sector>,
        BlockScalars<Complex<f64>, U1Sector>,
        BlockSparseTensorData<Complex<f64>, U1Sector>,
    );

    /// One leg's sectors for the block-sparse eigen fixture: charge 0 of
    /// width 2 and charge 1 of width 1.
    fn two_sectors() -> Vec<(U1Sector, usize)> {
        vec![(U1Sector(0), 2), (U1Sector(1), 1)]
    }

    /// `a` over `square_legs(two_sectors())` at flux 0 in `order`, with
    /// [`mat22`] in block `(0, 0)` and `[3]` in block `(1, 1)`; `w` holding
    /// `[2, 5]` for sector 0 and `[3]` for sector 1; and `v` over the same
    /// legs with the eigenvector matrix of [`mat22`] in `(0, 0)` and `[1]`
    /// in `(1, 1)`.
    fn bs_eigen_fixture(order: MemoryOrder) -> BsEigen {
        let c = Complex::<f64>::from;
        // `fill_block` takes the logical matrix row-major.
        let (mat, vecs) = mat22_buffers(MemoryOrder::RowMajor);
        let mut a = BlockSparseTensorData::zeros(square_legs(two_sectors()), U1Sector(0), order);
        fill_block(&mut a, &[0, 0], &mat, 2, 2);
        fill_block(&mut a, &[1, 1], &[3.0], 1, 1);
        let w = BlockScalars {
            values: vec![
                (U1Sector(0), mat22_spectrum().to_vec()),
                (U1Sector(1), vec![c(3.0)]),
            ],
        };
        let mut v = BlockSparseTensorData::zeros(square_legs(two_sectors()), U1Sector(0), order);
        fill_block(&mut v, &[0, 0], &vecs, 2, 2);
        fill_block(&mut v, &[1, 1], &[c(1.0)], 1, 1);
        (a, w, v)
    }

    #[test]
    fn block_sparse_eigenpairs_accepts_true_eigenpairs_in_both_orders() {
        for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
            let (a, w, v) = bs_eigen_fixture(order);
            assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
        }
    }

    #[test]
    #[should_panic(expected = "sector U1Sector(1): eigenpair 0: index 0:")]
    fn block_sparse_eigenpairs_names_the_sector_of_a_wrong_eigenvalue() {
        let (a, mut w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        w.values[1].1[0] = Complex::new(4.0, 0.0);
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "sector U1Sector(1): eigenvector 0 is zero")]
    fn block_sparse_eigenpairs_rejects_a_zero_eigenvector() {
        let (a, w, mut v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        v.block_data_mut(&BlockCoord(vec![1, 1])).unwrap()[0] = Complex::new(0.0, 0.0);
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "eigenvalue sectors differ from a's")]
    fn block_sparse_eigenpairs_rejects_a_missing_sector() {
        let (a, mut w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        w.values.pop();
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "eigenvalue sectors differ from a's")]
    fn block_sparse_eigenpairs_rejects_an_extra_sector() {
        let (a, mut w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        w.values.push((U1Sector(2), vec![Complex::new(0.0, 0.0)]));
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    /// `v` over an `In` leg without charge 1 stores only `(0, 0)`.
    #[test]
    #[should_panic(expected = "v's bond sectors differ from a's")]
    fn block_sparse_eigenpairs_rejects_a_bond_missing_a_sector() {
        let (a, w, full) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let mut v = BlockSparseTensorData::zeros(
            out_in_legs(two_sectors(), vec![(U1Sector(0), 2)]),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        let coord = BlockCoord(vec![0, 0]);
        v.block_data_mut(&coord)
            .unwrap()
            .copy_from_slice(full.block_data(&coord).unwrap());
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    /// `In` then `Out` legs over the same sectors store the same two
    /// diagonal blocks at flux 0.
    #[test]
    #[should_panic(expected = "a's legs are not Out then In")]
    fn block_sparse_eigenpairs_rejects_in_out_legs() {
        let (_, w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
            legs([
                (two_sectors(), Direction::In),
                (two_sectors(), Direction::Out),
            ]),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "a's legs differ in their sectors or extents")]
    fn block_sparse_eigenpairs_rejects_legs_with_different_extents() {
        let (_, w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
            out_in_legs(two_sectors(), vec![(U1Sector(0), 2), (U1Sector(1), 2)]),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "a is not at identity flux")]
    fn block_sparse_eigenpairs_rejects_a_nonidentity_flux() {
        let (_, w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
            square_legs(two_unit_sectors()),
            U1Sector(1),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "v is not a matrix")]
    fn block_sparse_eigenpairs_rejects_a_rank3_v() {
        let (a, w, _) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let unit = || vec![(U1Sector(0), 1)];
        let v = BlockSparseTensorData::<Complex<f64>, U1Sector>::zeros(
            legs([
                (unit(), Direction::Out),
                (unit(), Direction::In),
                (unit(), Direction::In),
            ]),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "v's memory order differs from a's")]
    fn block_sparse_eigenpairs_rejects_v_in_another_order() {
        let (a, w, _) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let (_, _, v) = bs_eigen_fixture(MemoryOrder::RowMajor);
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    /// `v`'s first leg gives charge 0 width 1 where `a`'s gives 2.
    #[test]
    #[should_panic(expected = "v's first leg differs from a's")]
    fn block_sparse_eigenpairs_rejects_v_with_another_first_leg() {
        let (a, w, _) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let v = BlockSparseTensorData::<Complex<f64>, U1Sector>::zeros(
            out_in_legs(two_unit_sectors(), two_sectors()),
            U1Sector(0),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    /// At flux 1 the legs `square_legs(two_sectors())` store `(1, 0)` alone,
    /// so sector 0 finds no diagonal block.
    #[test]
    #[should_panic(expected = "sector U1Sector(0): v stores no block [0, 0]")]
    fn block_sparse_eigenpairs_rejects_v_missing_a_diagonal_block() {
        let (a, w, _) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let v = BlockSparseTensorData::<Complex<f64>, U1Sector>::zeros(
            square_legs(two_sectors()),
            U1Sector(1),
            MemoryOrder::ColumnMajor,
        );
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }

    #[test]
    #[should_panic(expected = "a is not a matrix")]
    fn block_sparse_eigenpairs_rejects_a_rank3_tensor() {
        let (_, w, v) = bs_eigen_fixture(MemoryOrder::ColumnMajor);
        let a = one_block(&[1, 1, 1], 1, MemoryOrder::ColumnMajor);
        assert_block_sparse_eigenpairs(&a, &w, &v, 1e-12);
    }
}
