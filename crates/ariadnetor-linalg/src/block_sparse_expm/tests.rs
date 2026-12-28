use ariadnetor_core::Complex;
use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{ComputeBackend, MemoryOrder};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::{legs, out_in_legs, square_legs};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseTensorData, DenseTensor, DenseTensorData, Direction, Sector, U1Sector,
};

use super::{
    expm_antihermitian_block_sparse_dense, expm_block_sparse_dense,
    expm_hermitian_block_sparse_dense,
};
use crate::expm::{expm_antihermitian_dense, expm_dense, expm_hermitian_dense};
use crate::test_util::{
    assert_dense_close, assert_invalid_argument, assert_mirrored_legs, assert_same_block_layout,
    expand_matrix, fill_block,
};

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

fn backend() -> NativeBackend {
    NativeBackend::new()
}

fn order() -> MemoryOrder {
    backend().preferred_order()
}

/// Assert that `result` has the layout of the operator `tensor` and that its
/// expansion to a dense matrix equals `dense_expm` of the operator's up to
/// rounding.
///
/// The kernels accept identity flux only. With column legs that mirror the
/// row legs, which this function requires, the expansion of the sectors'
/// exponentials is then the exponential of the expansion. This tests how the
/// block-sparse kernel maps blocks to matrices and back, not the dense
/// exponential, which it calls itself.
fn verify_expm<T, S, FD>(
    tensor: &BlockSparseTensorData<T, S>,
    result: &BlockSparseTensorData<T, S>,
    nrow: usize,
    dense_expm: FD,
) where
    T: Scalar<Real = f64>,
    S: Sector,
    FD: Fn(&DenseTensorData<T>) -> DenseTensorData<T>,
{
    assert_mirrored_legs(tensor, nrow);
    assert_same_block_layout(result, tensor);
    let expected = dense_expm(expand_matrix(tensor, nrow).data());
    assert_dense_close(
        &DenseTensor::from_data(expected),
        &expand_matrix(result, nrow),
        1e-10,
    );
}

/// Assert that the operator `tensor`, expanded to a dense matrix, equals up to
/// rounding its conjugate transpose (Hermitian, `sign = 1`) or the negation of
/// that (anti-Hermitian, `sign = -1`), so a fixture's claimed structural
/// property is checked rather than assumed.
fn assert_adjoint_structure<T, S>(tensor: &BlockSparseTensorData<T, S>, nrow: usize, sign: f64)
where
    T: Scalar<Real = f64>,
    S: Sector,
{
    assert_mirrored_legs(tensor, nrow);
    let a = expand_matrix(tensor, nrow);
    let signed_adjoint = a.data().map_with_index(|ij, _| {
        let aji = a.get([ij[1], ij[0]]);
        T::from_real_imag(sign * aji.re(), -sign * aji.im())
    });
    assert_dense_close(&a, &DenseTensor::from_data(signed_adjoint), 1e-12);
}

// -- Fixtures ----------------------------------------------------------------

/// Rank-2 U1, identity flux, non-symmetric real blocks. Sector 0 is the 2×2
/// rotation-like block `[[1, -2], [2, 1]]` (complex spectrum `1 ± 2i`); sector 1
/// is a 3×3 general block. Reused from the `eig` fixtures: identity flux and
/// QN-square, so it exercises the general exponential path.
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

/// Rank-2 U1, identity flux, complex non-Hermitian blocks. Sector 0 is a 2×2
/// block not equal to its conjugate transpose; sector 1 is a 1×1 scalar.
fn general_rank2_c64() -> BlockSparseTensorData<Complex<f64>, U1Sector> {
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

/// Rank-4 U1, identity flux, `nrow = 2`. Fused sector 1 merges left/right tuples
/// `[(0,1),(1,0)]` into a non-symmetric 2×2 block; sectors 0 and 2 are dim-1.
/// Exercises the multi-tuple fused-sector path of the scatter helper.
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
    bs.block_data_mut(&BlockCoord(vec![0, 1, 0, 1])).unwrap()[0] = 3.0;
    bs.block_data_mut(&BlockCoord(vec![0, 1, 1, 0])).unwrap()[0] = 1.0;
    bs.block_data_mut(&BlockCoord(vec![1, 0, 0, 1])).unwrap()[0] = 4.0;
    bs.block_data_mut(&BlockCoord(vec![1, 0, 1, 0])).unwrap()[0] = 5.0;
    bs
}

/// Rank-2 U1, identity flux, real symmetric blocks (Hermitian for a real type).
/// Sector 0 is `[[2, 1], [1, 3]]` (`A == Aᵀ`); sector 1 is the scalar `[5]`.
fn hermitian_rank2_f64() -> BlockSparseTensorData<f64, U1Sector> {
    let mut bs = BlockSparseTensorData::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        order(),
    );
    fill_block(&mut bs, &[0, 0], &[2.0, 1.0, 1.0, 3.0], 2, 2);
    fill_block(&mut bs, &[1, 1], &[5.0], 1, 1);
    bs
}

/// Rank-2 U1, identity flux, complex Hermitian blocks. Sector 0 is
/// `[[2, 1+i], [1-i, 3]]` (real diagonal, conjugate off-diagonals, so
/// `A == A†`); sector 1 is the real scalar `[4]`.
fn hermitian_rank2_c64() -> BlockSparseTensorData<Complex<f64>, U1Sector> {
    let mut bs = BlockSparseTensorData::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        order(),
    );
    fill_block(
        &mut bs,
        &[0, 0],
        &[c(2.0, 0.0), c(1.0, 1.0), c(1.0, -1.0), c(3.0, 0.0)],
        2,
        2,
    );
    fill_block(&mut bs, &[1, 1], &[c(4.0, 0.0)], 1, 1);
    bs
}

/// Rank-2 U1, identity flux, complex anti-Hermitian blocks. Sector 0 is
/// `[[i, 1+i], [-1+i, 2i]]` (purely imaginary diagonal, `A[j,i] = -conj(A[i,j])`,
/// so `A† == -A`); sector 1 is the purely imaginary scalar `[3i]`.
fn antihermitian_rank2_c64() -> BlockSparseTensorData<Complex<f64>, U1Sector> {
    let mut bs = BlockSparseTensorData::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        order(),
    );
    fill_block(
        &mut bs,
        &[0, 0],
        &[c(0.0, 1.0), c(1.0, 1.0), c(-1.0, 1.0), c(0.0, 2.0)],
        2,
        2,
    );
    fill_block(&mut bs, &[1, 1], &[c(0.0, 3.0)], 1, 1);
    bs
}

// -- Reconstruction (general expm) -------------------------------------------

#[test]
fn expm_rank2_f64() {
    let a = general_rank2_f64();
    let result = expm_block_sparse_dense(&backend(), &a, 1).unwrap();
    verify_expm(&a, &result, 1, |d| expm_dense(&backend(), d, 1).unwrap());
}

#[test]
fn expm_rank2_complex() {
    let a = general_rank2_c64();
    let result = expm_block_sparse_dense(&backend(), &a, 1).unwrap();
    verify_expm(&a, &result, 1, |d| expm_dense(&backend(), d, 1).unwrap());
}

#[test]
fn expm_rank4_multi_tuple_nrow2() {
    let a = general_rank4_f64();
    let result = expm_block_sparse_dense(&backend(), &a, 2).unwrap();
    verify_expm(&a, &result, 2, |d| expm_dense(&backend(), d, 1).unwrap());
}

// -- Reconstruction (Hermitian / anti-Hermitian) -----------------------------

#[test]
fn expm_hermitian_rank2_f64() {
    let a = hermitian_rank2_f64();
    assert_adjoint_structure(&a, 1, 1.0);
    let result = expm_hermitian_block_sparse_dense(&backend(), &a, 1).unwrap();
    verify_expm(&a, &result, 1, |d| {
        expm_hermitian_dense(&backend(), d, 1).unwrap()
    });
}

#[test]
fn expm_hermitian_rank2_c64() {
    let a = hermitian_rank2_c64();
    assert_adjoint_structure(&a, 1, 1.0);
    let result = expm_hermitian_block_sparse_dense(&backend(), &a, 1).unwrap();
    verify_expm(&a, &result, 1, |d| {
        expm_hermitian_dense(&backend(), d, 1).unwrap()
    });
}

#[test]
fn expm_antihermitian_rank2_c64() {
    let a = antihermitian_rank2_c64();
    assert_adjoint_structure(&a, 1, -1.0);
    let result = expm_antihermitian_block_sparse_dense(&backend(), &a, 1).unwrap();
    verify_expm(&a, &result, 1, |d| {
        expm_antihermitian_dense(&backend(), d, 1).unwrap()
    });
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
    assert_invalid_argument(expm_block_sparse_dense(&backend(), &bs, 1), "flux");
}

#[test]
fn missing_partner_sector_rejected() {
    let bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(
            vec![(U1Sector(0), 2), (U1Sector(1), 3)],
            vec![(U1Sector(0), 2)],
        ),
        U1Sector(0),
        order(),
    );
    assert_invalid_argument(expm_block_sparse_dense(&backend(), &bs, 1), "square");
}

#[test]
fn dimension_mismatch_rejected() {
    let bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(vec![(U1Sector(0), 2)], vec![(U1Sector(0), 3)]),
        U1Sector(0),
        order(),
    );
    assert_invalid_argument(expm_block_sparse_dense(&backend(), &bs, 1), "square");
}

#[test]
fn nrow_out_of_range_rejected() {
    let a = general_rank2_f64();
    assert_invalid_argument(expm_block_sparse_dense(&backend(), &a, 0), "nrow");
    assert_invalid_argument(expm_block_sparse_dense(&backend(), &a, 2), "nrow");
}

/// `bs` with its `1 x 1` sector 1 set to `v`.
fn with_sector_1(
    mut bs: BlockSparseTensorData<Complex<f64>, U1Sector>,
    v: Complex<f64>,
) -> BlockSparseTensorData<Complex<f64>, U1Sector> {
    fill_block(&mut bs, &[1, 1], &[v], 1, 1);
    bs
}

/// Each sector block is judged against its own norm. Sector 1 is the `1 x 1`
/// block `1e-17 (1 + i)`, whose deviation `2e-17` is small next to the other
/// sector but not next to its own norm, so it is rejected; each sector's
/// exponential depends on that block alone.
#[test]
fn tiny_sector_is_judged_against_its_own_norm() {
    let herm = with_sector_1(hermitian_rank2_c64(), c(1e-17, 1e-17));
    assert_invalid_argument(
        expm_hermitian_block_sparse_dense(&backend(), &herm, 1),
        "requires a Hermitian matrix",
    );

    let anti = with_sector_1(antihermitian_rank2_c64(), c(1e-17, 1e-17));
    assert_invalid_argument(
        expm_antihermitian_block_sparse_dense(&backend(), &anti, 1),
        "requires an anti-Hermitian matrix",
    );
}

/// Rank-4 operator, `nrow = 2`, whose charge-1 fused sector is `5 x 5`, built
/// from the tuples `(0, 1)` and `(1, 0)` with sub-blocks `2 x 2`, `2 x 3`,
/// `3 x 2` and `3 x 3`. Entry `(i, j)` of that sector is `scale * s(i, j)` with
/// `s` symmetric, plus `offset` at `(0, 3)`, inside the `2 x 3` sub-block; the
/// `2 x 2` and `3 x 3` sectors of charge 0 and 2 stay zero.
fn rank4_nonsquare_subblocks(
    scale: Complex<f64>,
    offset: f64,
) -> BlockSparseTensorData<Complex<f64>, U1Sector> {
    let mut bs = BlockSparseTensorData::zeros(
        legs([
            (vec![(U1Sector(0), 2), (U1Sector(1), 3)], Direction::Out),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 2), (U1Sector(1), 3)], Direction::In),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::In),
        ]),
        U1Sector(0),
        order(),
    );
    let s = |i: usize, j: usize| 0.3 * (i.min(j) + 1) as f64 + 0.7 * i.max(j) as f64;
    // (coord, row offset, column offset, rows, columns) of each sub-block.
    let sub_blocks = [
        (vec![0, 1, 0, 1], 0, 0, 2, 2),
        (vec![0, 1, 1, 0], 0, 2, 2, 3),
        (vec![1, 0, 0, 1], 2, 0, 3, 2),
        (vec![1, 0, 1, 0], 2, 2, 3, 3),
    ];
    for (coord, ro, co, m, n) in sub_blocks {
        let logical: Vec<Complex<f64>> = (0..m * n)
            .map(|k| {
                let (i, j) = (ro + k / n, co + k % n);
                let extra = if (i, j) == (0, 3) { offset } else { 0.0 };
                scale * s(i, j) + c(extra, 0.0)
            })
            .collect();
        fill_block(&mut bs, &coord, &logical, m, n);
    }
    bs
}

/// The check reads non-square sub-blocks of a multi-tuple sector in their
/// stored order: a Hermitian and an anti-Hermitian operator pass, and the same
/// operators with one entry of the `2 x 3` sub-block shifted fail.
#[test]
fn multi_tuple_sector_with_nonsquare_subblocks() {
    let (one, i) = (c(1.0, 0.0), c(0.0, 1.0));
    let herm = rank4_nonsquare_subblocks(one, 0.0);
    assert_adjoint_structure(&herm, 2, 1.0);
    assert!(expm_hermitian_block_sparse_dense(&backend(), &herm, 2).is_ok());
    let anti = rank4_nonsquare_subblocks(i, 0.0);
    assert_adjoint_structure(&anti, 2, -1.0);
    assert!(expm_antihermitian_block_sparse_dense(&backend(), &anti, 2).is_ok());

    assert_invalid_argument(
        expm_hermitian_block_sparse_dense(&backend(), &rank4_nonsquare_subblocks(one, 0.5), 2),
        "requires a Hermitian matrix",
    );
    assert_invalid_argument(
        expm_antihermitian_block_sparse_dense(&backend(), &rank4_nonsquare_subblocks(i, 0.5), 2),
        "requires an anti-Hermitian matrix",
    );
}

/// A NaN in a later sector makes that block's norm non-finite.
#[test]
fn non_finite_sector_norm_rejected() {
    const NOT_FINITE: &str = "requires an operand with a finite Frobenius norm";

    let nan = with_sector_1(hermitian_rank2_c64(), c(f64::NAN, 0.0));
    assert_invalid_argument(
        expm_hermitian_block_sparse_dense(&backend(), &nan, 1),
        NOT_FINITE,
    );

    let anti = with_sector_1(antihermitian_rank2_c64(), c(0.0, f64::NAN));
    assert_invalid_argument(
        expm_antihermitian_block_sparse_dense(&backend(), &anti, 1),
        NOT_FINITE,
    );
}

/// Sector 0 keeps its (anti-)Hermitian block and the `1 x 1` sector 1 gains a
/// component that breaks it, so only a check that reaches every sector rejects.
#[test]
fn non_hermitian_later_sector_rejected() {
    let herm = with_sector_1(hermitian_rank2_c64(), c(4.0, 0.5));
    assert_invalid_argument(
        expm_hermitian_block_sparse_dense(&backend(), &herm, 1),
        "requires a Hermitian matrix",
    );
    assert!(expm_block_sparse_dense(&backend(), &herm, 1).is_ok());

    let anti = with_sector_1(antihermitian_rank2_c64(), c(0.5, 3.0));
    assert_invalid_argument(
        expm_antihermitian_block_sparse_dense(&backend(), &anti, 1),
        "requires an anti-Hermitian matrix",
    );
    assert!(expm_block_sparse_dense(&backend(), &anti, 1).is_ok());
}

/// The middle fused sector of `general_rank4_f64` merges two tuples into a
/// non-symmetric `2 x 2` block; sectors 0 and 2 are `1 x 1` and symmetric.
#[test]
fn non_hermitian_multi_tuple_sector_rejected() {
    let a = general_rank4_f64();
    assert_invalid_argument(
        expm_hermitian_block_sparse_dense(&backend(), &a, 2),
        "requires a Hermitian matrix",
    );
    assert!(expm_block_sparse_dense(&backend(), &a, 2).is_ok());
}

#[test]
fn antihermitian_real_type_rejected() {
    let a = hermitian_rank2_f64();
    assert_invalid_argument(
        expm_antihermitian_block_sparse_dense(&backend(), &a, 1),
        "complex",
    );
}

/// The real-type rejection precedes the sector loop, so an empty real operand
/// (no sectors to iterate) still errors rather than vacuously succeeding.
#[test]
fn antihermitian_real_type_rejected_when_empty() {
    let bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(Vec::<(U1Sector, usize)>::new(), Vec::new()),
        U1Sector(0),
        order(),
    );
    assert_invalid_argument(
        expm_antihermitian_block_sparse_dense(&backend(), &bs, 1),
        "complex",
    );
}
