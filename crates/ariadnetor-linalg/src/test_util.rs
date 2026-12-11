//! Test-only helpers. Two compute backends delegate the actual work to a
//! `NativeBackend`: `RecordingBackend` records the descriptor `ExecPolicy`
//! values and the svd / qr / lq / eigh / eig / solve `par_for_*` queries,
//! and `RowMajorBackend` forces the row-major branch. The module also
//! holds an error-message assertion, test-tensor builders (a ramp, and a
//! 2 x 2 matrix with its known spectrum), a truncated-SVD parameter
//! builder, scalar and matrix comparison helpers, comparisons of
//! block-sparse tensors, per-sector scalars and unordered eigenvalue
//! lists, orthonormality and eigenpair residual checks, and a
//! block-sparse block filler.
//!
//! The recording backend verifies policy forwarding: BSp default wrappers
//! hardcode `Sequential` and BSp `_with_policy` wrappers forward the caller's
//! policy into every per-sector dense or gemm call.

use std::sync::Mutex;

use ariadnetor_core::backend::{
    BackendError, ComputeBackend, DeviceType, EigDescriptor, EighDescriptor, ExecPolicy,
    GemmDescriptor, LqDescriptor, MemoryOrder, QrDescriptor, SolveDescriptor, SvdDescriptor,
    TransposeDescriptor, TridiagEighDescriptor,
};
use ariadnetor_core::{Complex, Scalar};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{
    BlockCoord, BlockSparseStorage, BlockSparseTensorData, DenseStorage, DenseTensor, Host, OpsFor,
    Sector, flat_index,
};
use num_traits::{Float, NumCast, One, Zero};

use crate::block_sparse_decomp::BlockScalars;
use crate::error::LinalgError;
use crate::{TruncSvdParams, tensordot};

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
        let d = ((x.re() - y.re()).powi(2) + (x.im() - y.im()).powi(2)).sqrt();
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
    assert!(
        a.len() == b.len(),
        "length mismatch: {} vs {}",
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
            "eigenvalue {i} ({x}) of the first list has no partner within {atol} \
             in {b:?} under any pairing of the eigenvalues before it",
        );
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
/// matrix `a` for the eigenvalue `w[j]`: the entries of `A v_j` and
/// `w_j v_j` pass [`assert_close`] with `atol`. A zero column would pass
/// that residual check vacuously, so each column's norm must exceed `1e-6`,
/// a fixed cutoff that suits columns of order-one norm such as normalized
/// eigenvectors.
///
/// `atol` bounds the residual absolutely, while its rounding error grows
/// with the norms of `a` and `v_j`, so `atol` must grow with them: a
/// tolerance set for norms of order one fails correct eigenpairs of a
/// matrix scaled up by orders of magnitude.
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
    for j in 0..n {
        let col: Vec<Complex<f64>> = (0..n).map(|i| v.get([i, j])).collect();
        let norm = col.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        assert!(norm > 1e-6, "eigenvector {j} is zero, norm {norm}");
        let av: Vec<Complex<f64>> = (0..n)
            .map(|i| (0..n).map(|k| col[k] * a.get([i, k])).sum())
            .collect();
        let wv: Vec<Complex<f64>> = col.iter().map(|&x| w.get([j]) * x).collect();
        assert_close_in(&format!("eigenpair {j}"), &av, &wv, atol);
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

/// Assert that the columns of the matrix `q` are orthonormal:
/// `Qᴴ Q` deviates from the identity by at most [`tol`] in every entry.
pub(crate) fn assert_orthonormal<T: Scalar>(q: &DenseTensor<T>, msg: &str) {
    let backend = Host::shared();
    let backend = backend.as_ref();
    assert_eq!(q.shape().len(), 2, "assert_orthonormal checks a matrix");
    let gram = tensordot(backend, &q.conj(), q, &[0], &[0]).expect("gram contraction");
    let k = q.shape()[1];
    for i in 0..k {
        for j in 0..k {
            let expected = if i == j { T::one() } else { T::zero() };
            assert!(
                sub(gram.get([i, j]), expected).abs() <= tol::<T>(),
                "{msg}: gram deviates from identity at [{i},{j}]"
            );
        }
    }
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
    [2.0, 5.0].map(|x| Complex::new(x, 0.0))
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
    use ariadnetor_core::Complex;
    use ariadnetor_core::backend::MemoryOrder;
    use ariadnetor_tensor::test_fixtures::{legs, out_in_legs, square_legs};
    use ariadnetor_tensor::{
        BlockCoord, BlockSparseTensorData, ComputeBackendTensorExt, DenseTensor, Direction, Host,
        U1Sector,
    };

    use super::{
        BlockScalars, assert_block_scalars_close, assert_block_sparse_close,
        assert_columns_orthonormal, assert_eigenpairs, assert_eigvals_close, assert_identity,
        assert_rows_orthonormal, fill_block, mat22, mat22_spectrum,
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
        let r = |re: f64| Complex::new(re, 0.0);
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
            v.set([k / 2, k % 2], Complex::new(x, 0.0));
        }
        (a, w, v)
    }

    #[test]
    fn eigenpairs_accepts_true_eigenpairs() {
        let (a, w, v) = eigen_fixture(mat22_spectrum(), TRUE_V);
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
        let (a, w, v) = eigen_fixture([3.0, 5.0].map(|x| Complex::new(x, 0.0)), TRUE_V);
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
        let c = |re: f64| Complex::new(re, 0.0);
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
        let r = |re: f64| Complex::new(re, 0.0);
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
}
