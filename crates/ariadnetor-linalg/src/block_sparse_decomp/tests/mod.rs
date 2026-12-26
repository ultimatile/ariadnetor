use ariadnetor_core::backend::{ComputeBackend, MemoryOrder};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::{legs, out_in_legs, square_legs};
use ariadnetor_tensor::{BlockCoord, BlockSparseTensorData, Direction, QNIndex};
use ariadnetor_tensor::{U1Sector, Z2Sector};

use super::*;
use crate::decomposition::TruncErrTarget;
use crate::test_util::{
    assert_close, assert_columns_orthonormal, assert_dense_close, assert_rows_orthonormal,
    assert_same_block_layout, chi_only, expand_matrix, frob_dist, naive_matmul, svd_product,
};

fn backend() -> NativeBackend {
    NativeBackend::new()
}

fn order() -> MemoryOrder {
    backend().preferred_order()
}

/// Truncation by the error target `target` alone, with no `chi_max`.
fn target_only(target: TruncErrTarget) -> TruncSvdParams {
    TruncSvdParams {
        chi_max: None,
        target_trunc_err: Some(target),
    }
}
// -- Test tensor constructors ------------------------------------------------

/// Rank-2 U1, identity flux, blocks (0,0): 2×2 and (1,1): 3×3.
fn sample_u1_rank2() -> BlockSparseTensorData<f64, U1Sector> {
    let mut bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 3)]),
        U1Sector(0),
        order(),
    );
    let d = bs.block_data_mut(&BlockCoord(vec![0, 0])).unwrap();
    d.copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    let d = bs.block_data_mut(&BlockCoord(vec![1, 1])).unwrap();
    d.copy_from_slice(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]);
    bs
}

/// Rank-3 U1, identity flux. Fused left sector 1 merges tuples (0,1) and (1,0).
fn sample_u1_rank3() -> BlockSparseTensorData<f64, U1Sector> {
    let mut bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 3), (U1Sector(1), 2)], Direction::Out),
            (vec![(U1Sector(0), 2), (U1Sector(1), 3)], Direction::In),
        ]),
        U1Sector(0),
        order(),
    );
    for (i, v) in bs
        .block_data_mut(&BlockCoord(vec![0, 0, 0]))
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = (i + 1) as f64;
    }
    for (i, v) in bs
        .block_data_mut(&BlockCoord(vec![0, 1, 1]))
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = (i + 13) as f64;
    }
    for (i, v) in bs
        .block_data_mut(&BlockCoord(vec![1, 0, 1]))
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = (i + 25) as f64;
    }
    bs
}

/// Rank-2 U1, flux=1. Single allowed block (1,0): 3×4.
fn sample_u1_nonzero_flux() -> BlockSparseTensorData<f64, U1Sector> {
    let mut bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(
            vec![(U1Sector(0), 2), (U1Sector(1), 3)],
            vec![(U1Sector(0), 4)],
        ),
        U1Sector(1),
        order(),
    );
    for (i, v) in bs
        .block_data_mut(&BlockCoord(vec![1, 0]))
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = (i + 1) as f64;
    }
    bs
}
// -- Dense helpers for verification ------------------------------------------

/// Assert the layouts of the factors of `tensor` split after its first `nrow`
/// legs: `left` has the row legs and an `In` bond at identity flux, `right` an
/// `Out` bond and the column legs at `tensor`'s flux, both in `tensor`'s
/// memory order. `bond` is the caller's expectation, derived by hand: the
/// fused sectors the bond keeps in ascending order, each with its dimension.
fn assert_factor_layouts<S: Sector>(
    tensor: &BlockSparseTensorData<f64, S>,
    left: &BlockSparseTensorData<f64, S>,
    right: &BlockSparseTensorData<f64, S>,
    nrow: usize,
    bond: &[(S, usize)],
) {
    let (rows, cols) = tensor.indices().split_at(nrow);
    let bond_leg = |direction| [QNIndex::new(bond.to_vec(), direction)];
    let left_legs = [rows, &bond_leg(Direction::In)].concat();
    let right_legs = [&bond_leg(Direction::Out), cols].concat();
    let order = tensor.order();
    assert_same_block_layout(
        left,
        &BlockSparseTensorData::zeros(left_legs, S::identity(), order),
    );
    assert_same_block_layout(
        right,
        &BlockSparseTensorData::zeros(right_legs, tensor.flux().clone(), order),
    );
}

/// `‖U diag(S) Vᴴ − A‖_F` of an SVD of `tensor`, full or truncated, on the
/// expansions to dense matrices, after checking the layouts of `u` and `vt`
/// and the sectors and counts of `sv` against `bond`.
fn svd_residual_norm<S: Sector>(
    tensor: &BlockSparseTensorData<f64, S>,
    u: &BlockSparseTensorData<f64, S>,
    sv: &BlockScalars<f64, S>,
    vt: &BlockSparseTensorData<f64, S>,
    nrow: usize,
    bond: &[(S, usize)],
) -> f64 {
    assert_factor_layouts(tensor, u, vt, nrow, bond);
    let counts: Vec<(S, usize)> = sv
        .values
        .iter()
        .map(|(q, s)| (q.clone(), s.len()))
        .collect();
    assert_eq!(
        counts, bond,
        "singular value sectors or counts differ from bond"
    );
    let s: Vec<f64> = sv.values.iter().flat_map(|(_, s)| s.clone()).collect();
    let dims = vec![s.len()];
    let s = DenseTensorData::from_raw_parts(s, dims, tensor.order());
    let product = svd_product(
        expand_matrix(u, nrow).data(),
        &s,
        expand_matrix(vt, 1).data(),
    );
    frob_dist(&product, &expand_matrix(tensor, nrow))
}

/// Assert that the QR or LQ factors of `tensor` multiply to it, on the
/// expansions to dense matrices, and that their layouts match `bond`.
fn verify_two_factor_reconstruction<S: Sector>(
    tensor: &BlockSparseTensorData<f64, S>,
    left: &BlockSparseTensorData<f64, S>,
    right: &BlockSparseTensorData<f64, S>,
    nrow: usize,
    bond: &[(S, usize)],
) {
    assert_factor_layouts(tensor, left, right, nrow, bond);
    let product = naive_matmul(&expand_matrix(left, nrow), &expand_matrix(right, 1));
    assert_dense_close(&product, &expand_matrix(tensor, nrow), 1e-10);
}

/// Rank-2 with known SVs: sector 0 → identity [1,1], sector 1 → diag(3,2).
/// Global SVs sorted: [3, 2, 1, 1].
fn sample_known_svs() -> BlockSparseTensorData<f64, U1Sector> {
    let mut bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 2)]),
        U1Sector(0),
        order(),
    );
    bs.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    bs.block_data_mut(&BlockCoord(vec![1, 1]))
        .unwrap()
        .copy_from_slice(&[3.0, 0.0, 0.0, 2.0]);
    bs
}

/// The bond of an untruncated factorization of [`sample_rank4_multi_tuple`],
/// whose fused blocks are 1×1, 2×2 and 1×1.
const BOND_RANK4: [(U1Sector, usize); 3] = [(U1Sector(0), 1), (U1Sector(1), 2), (U1Sector(2), 1)];

/// Rank-4 tensor with nrow=2 producing multi-tuple fused sectors.
///
/// Fused sector U1(1) has left tuples [(0,1),(1,0)] and right tuples [(0,1),(1,0)],
/// giving non-trivial cumulative offsets [0, 1] on both sides.
fn sample_rank4_multi_tuple() -> BlockSparseTensorData<f64, U1Sector> {
    let mut bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::In),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::In),
        ]),
        U1Sector(0),
        order(),
    );
    // Distinct values so offset errors are detectable
    bs.block_data_mut(&BlockCoord(vec![0, 0, 0, 0])).unwrap()[0] = 5.0;
    bs.block_data_mut(&BlockCoord(vec![0, 1, 0, 1])).unwrap()[0] = 1.0;
    bs.block_data_mut(&BlockCoord(vec![0, 1, 1, 0])).unwrap()[0] = 2.0;
    bs.block_data_mut(&BlockCoord(vec![1, 0, 0, 1])).unwrap()[0] = 3.0;
    bs.block_data_mut(&BlockCoord(vec![1, 0, 1, 0])).unwrap()[0] = 4.0;
    bs.block_data_mut(&BlockCoord(vec![1, 1, 1, 1])).unwrap()[0] = 6.0;
    bs
}

// -- Validation tests --------------------------------------------------------
#[test]
fn nrow_zero_rejected() {
    let bs = sample_u1_rank2();
    let err = svd_block_sparse_with_policy_dense(&backend(), &bs, 0, ExecPolicy::Sequential)
        .err()
        .expect("expected error");
    assert!(err.to_string().contains("nrow"));
}

#[test]
fn nrow_ge_rank_rejected() {
    let err = svd_block_sparse_with_policy_dense(
        &backend(),
        &sample_u1_rank2(),
        2,
        ExecPolicy::Sequential,
    )
    .err()
    .expect("expected error");
    assert!(err.to_string().contains("nrow"));
}

#[test]
fn trunc_svd_chi_max_zero_rejected() {
    let params = chi_only(0);
    let err = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &sample_u1_rank2(),
        1,
        &params,
        ExecPolicy::Sequential,
    )
    .err()
    .expect("expected error");
    assert!(err.to_string().contains("chi_max"));
}

// -- SVD tests ---------------------------------------------------------------
#[test]
fn svd_rank2_reconstruction() {
    let bs = sample_u1_rank2();
    let (u, sv, vt) =
        svd_block_sparse_with_policy_dense(&backend(), &bs, 1, ExecPolicy::Sequential).unwrap();
    for (_, vals) in &sv.values {
        for w in vals.windows(2) {
            assert!(w[0] >= w[1]);
        }
    }
    // Blocks 2×2 and 3×3.
    let norm = svd_residual_norm(&bs, &u, &sv, &vt, 1, &[(U1Sector(0), 2), (U1Sector(1), 3)]);
    assert_close(&[norm], &[0.0], 1e-10);
}

#[test]
fn svd_rank3_fused_sectors() {
    let bs = sample_u1_rank3();
    let (u, sv, vt) =
        svd_block_sparse_with_policy_dense(&backend(), &bs, 2, ExecPolicy::Sequential).unwrap();
    // Fused blocks 6×2 and 7×3.
    let norm = svd_residual_norm(&bs, &u, &sv, &vt, 2, &[(U1Sector(0), 2), (U1Sector(1), 3)]);
    assert_close(&[norm], &[0.0], 1e-10);
}

#[test]
fn svd_nonzero_flux() {
    let bs = sample_u1_nonzero_flux();
    let (u, sv, vt) =
        svd_block_sparse_with_policy_dense(&backend(), &bs, 1, ExecPolicy::Sequential).unwrap();
    // One block, 3×4.
    let norm = svd_residual_norm(&bs, &u, &sv, &vt, 1, &[(U1Sector(1), 3)]);
    assert_close(&[norm], &[0.0], 1e-10);
}

// -- Truncated SVD tests -----------------------------------------------------
#[test]
fn trunc_svd_chi_max() {
    let bs = sample_u1_rank2();
    let params = chi_only(3);
    let (u, sv, vt, trunc_err) = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &bs,
        1,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();
    let total_kept: usize = sv.values.iter().map(|(_, v)| v.len()).sum();
    assert_eq!(total_kept, 3);
    assert!(trunc_err > 0.0);
    assert_eq!(*u.flux(), U1Sector(0));
    assert_eq!(*vt.flux(), U1Sector(0));
}

#[test]
fn trunc_svd_no_truncation() {
    let params = chi_only(100);
    let (_, sv, _, trunc_err) = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &sample_u1_rank2(),
        1,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();
    let total_kept: usize = sv.values.iter().map(|(_, v)| v.len()).sum();
    assert_eq!(total_kept, 5);
    assert!(trunc_err.abs() < 1e-15);
}

/// Assert that the columns of the QR factor `q`, expanded to a dense matrix
/// over the whole bond, are orthonormal.
fn assert_orthonormal_columns<S: Sector>(q: &BlockSparseTensorData<f64, S>) {
    let m = expand_matrix(q, q.rank() - 1);
    let dims = (m.shape()[0], m.shape()[1]);
    assert_columns_orthonormal("Q", m.data_slice(), dims, m.order(), 1e-10);
}

/// Assert that the rows of the LQ factor `q`, expanded to a dense matrix over
/// the whole bond, are orthonormal.
fn assert_orthonormal_rows<S: Sector>(q: &BlockSparseTensorData<f64, S>) {
    let m = expand_matrix(q, 1);
    let dims = (m.shape()[0], m.shape()[1]);
    assert_rows_orthonormal("Q", m.data_slice(), dims, m.order(), 1e-10);
}

// -- QR tests ----------------------------------------------------------------
#[test]
fn qr_rank2_reconstruction() {
    let bs = sample_u1_rank2();
    let (q, r) =
        qr_block_sparse_with_policy_dense(&backend(), &bs, 1, ExecPolicy::Sequential).unwrap();
    let bond = [(U1Sector(0), 2), (U1Sector(1), 3)];
    verify_two_factor_reconstruction(&bs, &q, &r, 1, &bond);
}

#[test]
fn qr_orthogonality() {
    let (q, _) = qr_block_sparse_with_policy_dense(
        &backend(),
        &sample_u1_rank2(),
        1,
        ExecPolicy::Sequential,
    )
    .unwrap();
    assert_orthonormal_columns(&q);
}

/// Block-sparse QR isometry is a per-sector orthogonality condition,
/// independent of the tensor's overall flux label: the flux only gates which
/// blocks are allowed, while each allowed block is an ordinary dense QR whose
/// Q has orthonormal columns. Uses a non-identity flux (U1Sector(1)) fixture to
/// pin this invariant, guarding against re-conflating the overall flux label
/// with the per-sector isometry property.
#[test]
fn qr_orthogonality_holds_for_nonzero_flux() {
    let (q, _) = qr_block_sparse_with_policy_dense(
        &backend(),
        &sample_u1_nonzero_flux(),
        1,
        ExecPolicy::Sequential,
    )
    .unwrap();
    assert_orthonormal_columns(&q);
}

// -- LQ tests ----------------------------------------------------------------
#[test]
fn lq_rank2_reconstruction() {
    let bs = sample_u1_rank2();
    let (l, q) =
        lq_block_sparse_with_policy_dense(&backend(), &bs, 1, ExecPolicy::Sequential).unwrap();
    let bond = [(U1Sector(0), 2), (U1Sector(1), 3)];
    verify_two_factor_reconstruction(&bs, &l, &q, 1, &bond);
}

#[test]
fn lq_orthogonality() {
    let (_, q) = lq_block_sparse_with_policy_dense(
        &backend(),
        &sample_u1_rank2(),
        1,
        ExecPolicy::Sequential,
    )
    .unwrap();
    assert_orthonormal_rows(&q);
}

/// Block-sparse LQ isometry is a per-sector orthogonality condition,
/// independent of the tensor's overall flux label: the flux only gates which
/// blocks are allowed, while each allowed block is an ordinary dense LQ whose
/// Q has orthonormal rows. Uses a non-identity flux (U1Sector(1)) fixture to
/// pin this invariant, guarding against re-conflating the overall flux label
/// with the per-sector isometry property.
#[test]
fn lq_orthogonality_holds_for_nonzero_flux() {
    let (_, q) = lq_block_sparse_with_policy_dense(
        &backend(),
        &sample_u1_nonzero_flux(),
        1,
        ExecPolicy::Sequential,
    )
    .unwrap();
    assert_orthonormal_rows(&q);
}

// -- Exact truncation error tests --------------------------------------------
#[test]
fn trunc_svd_exact_truncation_error() {
    let bs = sample_known_svs();
    // Verify SVs are exactly [3, 2, 1, 1]
    let (_, sv_full, _) =
        svd_block_sparse_with_policy_dense(&backend(), &bs, 1, ExecPolicy::Sequential).unwrap();
    let mut all_sv: Vec<f64> = sv_full
        .values
        .iter()
        .flat_map(|(_, v)| v.iter().copied())
        .collect();
    all_sv.sort_by(|a, b| b.partial_cmp(a).unwrap());
    assert_eq!(all_sv.len(), 4);
    assert!((all_sv[0] - 3.0).abs() < 1e-10);
    assert!((all_sv[3] - 1.0).abs() < 1e-10);

    // chi_max=2: keep [3,2], discard [1,1]
    let params = chi_only(2);
    let (_, _, _, trunc_err) = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &bs,
        1,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();
    // trunc_err = sqrt(1² + 1²) = sqrt(2)
    let expected_err = 2.0_f64.sqrt();
    assert!(
        (trunc_err - expected_err).abs() < 1e-12,
        "trunc_err={trunc_err}, expected={expected_err}"
    );
}

#[test]
fn trunc_svd_target_err_exact_count() {
    // SVs = [3, 2, 1, 1]. With target_err=1.1:
    // Can discard one SV (norm 1 ≤ 1.1), not two (norm sqrt(2) ≈ 1.414 > 1.1).
    let bs = sample_known_svs();
    let params = target_only(TruncErrTarget::Absolute(1.1));
    let (_, sv, _, trunc_err) = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &bs,
        1,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();
    let total_kept: usize = sv.values.iter().map(|(_, v)| v.len()).sum();
    assert_eq!(total_kept, 3, "should discard exactly 1 SV");
    assert!(
        (trunc_err - 1.0).abs() < 1e-12,
        "trunc_err={trunc_err}, expected=1.0"
    );
}

#[test]
fn trunc_svd_target_err_boundary() {
    // SVs = [3, 2, 1, 1]. With target_err=1.0, discarding the smallest SV
    // gives a norm of exactly 1.0, which is NOT > 1.0 (strict >), so it IS
    // discarded.
    let bs = sample_known_svs();
    let params = target_only(TruncErrTarget::Absolute(1.0));
    let (_, sv, _, _) = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &bs,
        1,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();
    let total_kept: usize = sv.values.iter().map(|(_, v)| v.len()).sum();
    assert_eq!(
        total_kept, 3,
        "boundary: discarded norm == target should still discard"
    );
}

#[test]
fn trunc_svd_zero_sector_bond_structure() {
    // SVs = [3, 2, 1, 1]. chi_max=1 keeps only SV=3 (sector 1).
    // Sector 0 gets k=0, should be excluded from bond.
    let bs = sample_known_svs();
    let params = chi_only(1);
    let (u, sv, vt, _) = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &bs,
        1,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();

    // Only sector 1 survives in SVD output
    assert_eq!(sv.values.len(), 1);
    assert_eq!(sv.values[0].0, U1Sector(1));
    assert_eq!(sv.values[0].1.len(), 1);

    // Bond indices should not contain zero-dimension blocks
    let u_bond = u.indices().last().unwrap();
    for bi in 0..u_bond.num_blocks() {
        assert!(
            u_bond.block_dim(bi) > 0,
            "bond block {bi} has zero dimension"
        );
    }
    let vt_bond = &vt.indices()[0];
    for bi in 0..vt_bond.num_blocks() {
        assert!(
            vt_bond.block_dim(bi) > 0,
            "bond block {bi} has zero dimension"
        );
    }
}

// -- Multi-tuple fused sector tests ------------------------------------------
#[test]
fn svd_rank4_multi_tuple_reconstruction() {
    let bs = sample_rank4_multi_tuple();
    let (u, sv, vt) =
        svd_block_sparse_with_policy_dense(&backend(), &bs, 2, ExecPolicy::Sequential).unwrap();
    let norm = svd_residual_norm(&bs, &u, &sv, &vt, 2, &BOND_RANK4);
    assert_close(&[norm], &[0.0], 1e-10);
}

#[test]
fn qr_rank4_multi_tuple_reconstruction() {
    let bs = sample_rank4_multi_tuple();
    let (q, r) =
        qr_block_sparse_with_policy_dense(&backend(), &bs, 2, ExecPolicy::Sequential).unwrap();
    verify_two_factor_reconstruction(&bs, &q, &r, 2, &BOND_RANK4);
}

#[test]
fn lq_rank4_multi_tuple_reconstruction() {
    let bs = sample_rank4_multi_tuple();
    let (l, q) =
        lq_block_sparse_with_policy_dense(&backend(), &bs, 2, ExecPolicy::Sequential).unwrap();
    verify_two_factor_reconstruction(&bs, &l, &q, 2, &BOND_RANK4);
}

#[test]
fn trunc_svd_rank4_multi_tuple_reconstruction() {
    let bs = sample_rank4_multi_tuple();
    let params = chi_only(2);
    let (u, sv, vt, trunc_err) = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &bs,
        2,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();
    // The singular values are 5 in sector 0, about 5.465 and 0.366 in
    // sector 1, and 6 in sector 2.
    let bond = [(U1Sector(1), 1), (U1Sector(2), 1)];
    let norm = svd_residual_norm(&bs, &u, &sv, &vt, 2, &bond);
    assert_close(&[norm], &[trunc_err], 1e-12);
}
// -- Z2 symmetry test --------------------------------------------------------

#[test]
fn svd_z2_reconstruction() {
    let mut bs = BlockSparseTensorData::<f64, Z2Sector>::zeros(
        out_in_legs(
            vec![(Z2Sector::new(0), 2), (Z2Sector::new(1), 3)],
            vec![(Z2Sector::new(0), 4), (Z2Sector::new(1), 5)],
        ),
        Z2Sector::new(0),
        order(),
    );
    for (i, v) in bs
        .block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = (i + 1) as f64;
    }
    for (i, v) in bs
        .block_data_mut(&BlockCoord(vec![1, 1]))
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = (i + 9) as f64;
    }
    let (u, sv, vt) =
        svd_block_sparse_with_policy_dense(&backend(), &bs, 1, ExecPolicy::Sequential).unwrap();
    // Blocks 2×4 and 3×5.
    let bond = [(Z2Sector::new(0), 2), (Z2Sector::new(1), 3)];
    let norm = svd_residual_norm(&bs, &u, &sv, &vt, 1, &bond);
    assert_close(&[norm], &[0.0], 1e-10);
}
// -- Empty tensor test -------------------------------------------------------

#[test]
fn svd_empty_tensor() {
    let bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2)], Direction::Out),
            (vec![(U1Sector(0), 3)], Direction::Out),
        ]),
        U1Sector(1),
        order(),
    );
    let (u, sv, vt) =
        svd_block_sparse_with_policy_dense(&backend(), &bs, 1, ExecPolicy::Sequential).unwrap();
    assert_eq!(sv.values.len(), 0);
    assert_eq!(u.num_blocks(), 0);
    assert_eq!(vt.num_blocks(), 0);
}

#[test]
fn trunc_svd_empty_tensor_with_target_err() {
    let bs = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2)], Direction::Out),
            (vec![(U1Sector(0), 3)], Direction::Out),
        ]),
        U1Sector(1),
        order(),
    );
    let params = target_only(TruncErrTarget::Absolute(0.1));
    let (u, sv, vt, trunc_err) = trunc_svd_block_sparse_with_policy_dense(
        &backend(),
        &bs,
        1,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();
    assert_eq!(sv.values.len(), 0);
    assert_eq!(u.num_blocks(), 0);
    assert_eq!(vt.num_blocks(), 0);
    assert!(trunc_err.abs() < 1e-15);
}

mod mutant;
mod policy_forwarding;
mod row_major;
mod trunc_target;
