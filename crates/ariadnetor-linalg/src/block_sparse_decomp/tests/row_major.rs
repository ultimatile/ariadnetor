//! Block-sparse truncated SVD on a row-major backend, checked against the
//! column-major `NativeBackend` on the same logical tensor.

use super::*;
use crate::test_util::{RowMajorBackend, assert_block_scalars_close, assert_close};

/// Rank-3 U1 tensor stored in `order`, whose entry at in-block index
/// `(a, b, c)` of the block at `coord` is `1 / (1 + a + 2b + 3c + 5 Σcoord)`.
/// Both orders hold the same logical tensor. With `nrow = 2` its fused
/// sector 0 is `6 × 2` and its fused sector 1 merges two left tuples into
/// `7 × 3`.
fn rank3_in(order: MemoryOrder) -> BlockSparseTensorData<f64, U1Sector> {
    BlockSparseTensorData::from_block_fn(
        legs([
            (vec![(U1Sector(0), 2), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 3), (U1Sector(1), 2)], Direction::Out),
            (vec![(U1Sector(0), 2), (U1Sector(1), 3)], Direction::In),
        ]),
        U1Sector(0),
        order,
        |coord, shape| {
            let base: usize = coord.0.iter().sum();
            DenseTensorData::<f64>::zeros_in_order(shape.to_vec(), order)
                .map_with_index(|i, _| 1.0 / (1 + i[0] + 2 * i[1] + 3 * i[2] + 5 * base) as f64)
                .data()
                .to_vec()
        },
    )
}

/// Truncating to `chi_max = 3` keeps both singular values of fused sector 0
/// and one of the three of fused sector 1, so the row-major `truncate_cols`
/// / `truncate_rows` branches run. A fused sector merges its legs' indices
/// in storage order, so the row-major and column-major sector matrices are
/// the same matrix with rows and columns permuted, and their factors cannot
/// be compared entry by entry. Each run is instead checked against its own
/// input: a correct truncation leaves exactly the discarded singular values,
/// so the residual equals `trunc_err`.
#[test]
fn trunc_svd_row_major_spectrum_and_residual_match_native() {
    let rm = RowMajorBackend::new();
    let native = backend();
    let t_rm = rank3_in(MemoryOrder::RowMajor);
    let t_cm = rank3_in(MemoryOrder::ColumnMajor);
    let params = chi_only(3);

    let (u, sv, vt, err) =
        trunc_svd_block_sparse_with_policy_dense(&rm, &t_rm, 2, &params, ExecPolicy::Sequential)
            .unwrap();
    let (u_ref, sv_ref, vt_ref, err_ref) = trunc_svd_block_sparse_with_policy_dense(
        &native,
        &t_cm,
        2,
        &params,
        ExecPolicy::Sequential,
    )
    .unwrap();

    assert_block_scalars_close(&sv, &sv_ref, 1e-12);
    assert!(err > 0.0, "trunc_err must be nonzero");
    assert_close(&[err], &[err_ref], 1e-12);

    let bond = [(U1Sector(0), 2), (U1Sector(1), 1)];
    let norm = svd_residual_norm(&t_rm, &u, &sv, &vt, 2, &bond);
    assert_close(&[norm], &[err], 1e-12);
    let norm_ref = svd_residual_norm(&t_cm, &u_ref, &sv_ref, &vt_ref, 2, &bond);
    assert_close(&[norm_ref], &[err_ref], 1e-12);
}
