//! Block-sparse truncated SVD on a row-major backend, checked against the
//! column-major `NativeBackend` on the same logical tensor.

use ariadnetor_tensor::flat_index;

use super::*;
use crate::test_util::{RowMajorBackend, assert_close};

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
            let mut block = vec![0.0; shape.iter().product()];
            for a in 0..shape[0] {
                for b in 0..shape[1] {
                    for c in 0..shape[2] {
                        block[flat_index(&[a, b, c], shape, order)] =
                            1.0 / (1 + a + 2 * b + 3 * c + 5 * base) as f64;
                    }
                }
            }
            block
        },
    )
}

/// Frobenius norm of the residual of the truncated SVD over all fused
/// sectors of `tensor` split after its first `nrow` legs,
/// `sqrt(Σ_q ‖A_q − U_q diag(S_q) V_qᴴ‖²)`, where a sector that keeps no
/// singular value contributes its whole matrix `A_q`.
fn truncation_residual(
    tensor: &BlockSparseTensorData<f64, U1Sector>,
    u: &BlockSparseTensorData<f64, U1Sector>,
    sv: &BlockScalars<f64, U1Sector>,
    vt: &BlockSparseTensorData<f64, U1Sector>,
    nrow: usize,
    order: MemoryOrder,
) -> f64 {
    let mut sum_sq = 0.0;
    for group in compute_fused_sector_groups(tensor, nrow) {
        let original = assemble_sector_matrix(tensor, &group, order);
        let s = sv
            .values
            .iter()
            .find(|(sector, _)| *sector == group.sector)
            .map_or(&[][..], |(_, s)| s.as_slice());
        let product = if s.is_empty() {
            vec![0.0; original.len()]
        } else {
            svd_sector_product(u, s, vt, &group.sector, nrow, order)
        };
        sum_sq += original
            .iter()
            .zip(&product)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>();
    }
    sum_sq.sqrt()
}

/// Truncating to `chi_max = 3` keeps a strict subset of one fused sector's
/// singular values, so the row-major `truncate_cols` / `truncate_rows`
/// branches run. A fused sector merges its legs' indices in storage order,
/// so the row-major and column-major sector matrices are the same matrix
/// with rows and columns permuted, and their factors cannot be compared
/// entry by entry. Each run is instead checked against its own input: a
/// correct truncation leaves exactly the discarded singular values, so the
/// residual equals `trunc_err`.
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

    let groups = compute_fused_sector_groups(&t_rm, 2);
    assert!(
        sv.values.iter().any(|(sector, s)| {
            let g = groups.iter().find(|g| g.sector == *sector).unwrap();
            !s.is_empty() && s.len() < g.m.min(g.n)
        }),
        "no sector is partially truncated: {:?}",
        sv.values
    );
    assert_eq!(u.order(), MemoryOrder::RowMajor);
    assert_eq!(vt.order(), MemoryOrder::RowMajor);

    assert_eq!(sv.values.len(), sv_ref.values.len());
    for ((sector, s), (sector_ref, s_ref)) in sv.values.iter().zip(&sv_ref.values) {
        assert_eq!(sector, sector_ref);
        assert_close(s, s_ref, 1e-12);
    }
    assert!(err > 0.0, "trunc_err must be nonzero");
    assert!(
        (err - err_ref).abs() < 1e-12,
        "trunc_err {err} vs {err_ref}"
    );

    let residual = truncation_residual(&t_rm, &u, &sv, &vt, 2, MemoryOrder::RowMajor);
    assert!(
        (residual - err).abs() < 1e-12,
        "row-major residual {residual} vs trunc_err {err}"
    );
    let residual_ref = truncation_residual(&t_cm, &u_ref, &sv_ref, &vt_ref, 2, order());
    assert!(
        (residual_ref - err_ref).abs() < 1e-12,
        "native residual {residual_ref} vs trunc_err {err_ref}"
    );
}
