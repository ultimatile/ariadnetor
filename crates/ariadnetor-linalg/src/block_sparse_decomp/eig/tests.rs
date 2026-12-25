use ariadnetor_core::Complex;
use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{ComputeBackend, ExecPolicy, MemoryOrder};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::{legs, out_in_legs, square_legs};
use ariadnetor_tensor::{BlockCoord, BlockSparseTensorData, Direction, Sector, U1Sector};

use super::eig_block_sparse_with_policy_dense;
use crate::block_sparse_decomp::BlockScalars;
use crate::test_util::{
    DenseEigen, assert_eigenpairs_in, assert_invalid_argument, expand_block_sparse_eigen,
    fill_block,
};

fn backend() -> NativeBackend {
    NativeBackend::new()
}

fn order() -> MemoryOrder {
    backend().preferred_order()
}

/// Output shape keyed on the complex element type `C` the decomposition
/// produces. Keying on `C` (not the input scalar `T`) keeps the type inferable
/// from a result value: the eigenvalues and eigenvectors mention only `C`, so a
/// `T::Complex`-keyed alias would leave `T` ambiguous at a call site.
type EigOut<C, S> =
    Result<(BlockScalars<C, S>, BlockSparseTensorData<C, S>), crate::error::LinalgError>;

fn run<T: Scalar, S: Sector>(
    tensor: &BlockSparseTensorData<T, S>,
    nrow: usize,
) -> EigOut<T::Complex, S> {
    eig_block_sparse_with_policy_dense(&backend(), tensor, nrow, ExecPolicy::Sequential)
}

/// Eigenpair check: each column of `V` is a nonzero right eigenvector,
/// `A V ≈ V diag(w)`, by [`assert_eigenpairs_in`] on the operator expanded to
/// one dense matrix. This holds for the raw eigenpairs regardless of
/// diagonalizability (no `V⁻¹`), so it covers defective and
/// repeated-spectrum blocks too. The expansion also pins the layout of `V`
/// and the sectors of `w` to `bond`.
fn verify_reconstruction<T, S: Sector>(
    tensor: &BlockSparseTensorData<T, S>,
    w: &BlockScalars<T::Complex, S>,
    v: &BlockSparseTensorData<T::Complex, S>,
    bond: &[(S, usize)],
) where
    T: Scalar<Real = f64>,
    T::Complex: Scalar<Real = f64>,
{
    let DenseEigen { a, w, v, n, order } = expand_block_sparse_eigen(tensor, w, v, bond);
    assert_eigenpairs_in("operator", &a, &w, &v, n, order, 1e-10);
}

// -- Fixtures ----------------------------------------------------------------

/// The fused sectors of the rank-2 `f64` fixture's row leg.
const BOND_RANK2_F64: [(U1Sector, usize); 2] = [(U1Sector(0), 2), (U1Sector(1), 3)];

/// The fused sectors of the rank-2 complex fixture's row leg.
const BOND_RANK2_C64: [(U1Sector, usize); 2] = [(U1Sector(0), 2), (U1Sector(1), 1)];

/// The fused sectors of the rank-4 fixture's two row legs: charge 1 arises
/// from the tuples `(0, 1)` and `(1, 0)`, charges 0 and 2 from one tuple each.
const BOND_RANK4: [(U1Sector, usize); 3] = [(U1Sector(0), 1), (U1Sector(1), 2), (U1Sector(2), 1)];

/// Rank-2 U1, identity flux, non-symmetric real blocks: sector 0 is a 2×2
/// rotation-like block `[[1, -2], [2, 1]]` with eigenvalues `1 ± 2i` (derived:
/// char. poly `λ² − 2λ + 5`, discriminant `−16 < 0`), so the real operand has a
/// genuinely complex spectrum; sector 1 is a 3×3 general block.
fn general_rank2_f64() -> BlockSparseTensorData<f64, U1Sector> {
    let mut bs = BlockSparseTensorData::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 3)]),
        U1Sector(0),
        order(),
    );
    fill_block(&mut bs, &[0, 0], &[1.0, -2.0, 2.0, 1.0], 2, 2);
    fill_block(
        &mut bs,
        &[1, 1],
        &[5.0, 1.0, 2.0, 0.0, 6.0, 1.0, 1.0, 0.0, 7.0],
        3,
        3,
    );
    bs
}

/// Rank-2 U1, identity flux, complex non-Hermitian blocks: sector 0 is a 2×2
/// block that is not equal to its conjugate transpose; sector 1 is a 1×1
/// scalar.
fn general_rank2_c64() -> BlockSparseTensorData<Complex<f64>, U1Sector> {
    let c = |re: f64, im: f64| Complex::new(re, im);
    let mut bs = BlockSparseTensorData::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        order(),
    );
    fill_block(
        &mut bs,
        &[0, 0],
        &[c(1.0, 1.0), c(2.0, 0.0), c(0.0, 0.0), c(3.0, -1.0)],
        2,
        2,
    );
    fill_block(&mut bs, &[1, 1], &[c(4.0, 2.0)], 1, 1);
    bs
}

/// Rank-4 U1, identity flux, `nrow = 2`. Fused sector 1 merges left/right
/// tuples [(0,1),(1,0)] into a non-symmetric 2×2 block; sectors 0 and 2 are
/// dim-1.
fn general_rank4_f64() -> BlockSparseTensorData<f64, U1Sector> {
    let mut bs = BlockSparseTensorData::zeros(
        legs([
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::In),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::In),
        ]),
        U1Sector(0),
        order(),
    );
    bs.block_data_mut(&BlockCoord(vec![0, 0, 0, 0])).unwrap()[0] = 2.0;
    bs.block_data_mut(&BlockCoord(vec![1, 1, 1, 1])).unwrap()[0] = 7.0;
    // Fused sector 1, 2×2 over tuples [(0,1),(1,0)] — non-symmetric.
    bs.block_data_mut(&BlockCoord(vec![0, 1, 0, 1])).unwrap()[0] = 3.0;
    bs.block_data_mut(&BlockCoord(vec![0, 1, 1, 0])).unwrap()[0] = 1.0;
    bs.block_data_mut(&BlockCoord(vec![1, 0, 0, 1])).unwrap()[0] = 4.0;
    bs.block_data_mut(&BlockCoord(vec![1, 0, 1, 0])).unwrap()[0] = 5.0;
    bs
}

// -- Reconstruction ----------------------------------------------------------

#[test]
fn reconstruct_rank2_f64() {
    let a = general_rank2_f64();
    let (w, v) = run(&a, 1).unwrap();
    verify_reconstruction(&a, &w, &v, &BOND_RANK2_F64);
}

#[test]
fn reconstruct_rank2_complex() {
    let a = general_rank2_c64();
    let (w, v) = run(&a, 1).unwrap();
    verify_reconstruction(&a, &w, &v, &BOND_RANK2_C64);
}

#[test]
fn reconstruct_rank4_multi_tuple_nrow2() {
    let a = general_rank4_f64();
    let (w, v) = run(&a, 2).unwrap();
    verify_reconstruction(&a, &w, &v, &BOND_RANK4);
}

// -- Complex spectrum --------------------------------------------------------

#[test]
fn eigenvalues_complex_for_real_operand() {
    // Sector 0 block [[1, -2], [2, 1]] has eigenvalues 1 ± 2i, so a real
    // operand must yield non-real eigenvalues — the defining reason `eig`
    // returns `T::Complex` rather than `T`.
    let a = general_rank2_f64();
    let (w, _v) = run(&a, 1).unwrap();
    let s0 = w
        .values
        .iter()
        .find(|(s, _)| *s == U1Sector(0))
        .map(|(_, vs)| vs.as_slice())
        .unwrap();
    assert!(
        s0.iter().any(|z| z.im().abs() > 1e-9),
        "expected a non-real eigenvalue from a non-symmetric real block, got {s0:?}"
    );
}

// -- Validation --------------------------------------------------------------

#[test]
fn nonidentity_flux_rejected() {
    let bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(
            vec![(U1Sector(0), 2), (U1Sector(1), 3)],
            vec![(U1Sector(0), 4)],
        ),
        U1Sector(1),
        order(),
    );
    assert_invalid_argument(run(&bs, 1), "flux");
}

#[test]
fn missing_partner_sector_rejected() {
    // Left has fused sectors {0, 1}; right has only {0}, so sector 1 has no
    // matching right partner.
    let bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(
            vec![(U1Sector(0), 2), (U1Sector(1), 3)],
            vec![(U1Sector(0), 2)],
        ),
        U1Sector(0),
        order(),
    );
    assert_invalid_argument(run(&bs, 1), "square");
}

#[test]
fn dimension_mismatch_rejected() {
    // Both sides have fused sector 0, but with mismatched total dimension.
    let bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(vec![(U1Sector(0), 2)], vec![(U1Sector(0), 3)]),
        U1Sector(0),
        order(),
    );
    assert_invalid_argument(run(&bs, 1), "square");
}

#[test]
fn nrow_out_of_range_rejected() {
    let a = general_rank2_f64();
    assert_invalid_argument(run(&a, 0), "nrow");
    assert_invalid_argument(run(&a, 2), "nrow");
}
