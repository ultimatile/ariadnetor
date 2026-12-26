use super::*;
use ariadnetor_core::backend::{ComputeBackend, MemoryOrder};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::{legs, out_in_legs, square_legs};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseTensorData, DenseTensorData, Direction, QNIndex, Sector,
};

use crate::block_sparse_decomp::to_vec_in_order;
use crate::test_util::assert_block_sparse_eq;
use ariadnetor_tensor::{U1Sector, Z2Sector};

mod predicates;
mod transpose_flag;

fn b() -> NativeBackend {
    NativeBackend::new()
}

fn order() -> MemoryOrder {
    b().preferred_order()
}

/// Convert data from conceptual RowMajor layout to the backend's preferred order.
/// This preserves the mathematical meaning of the data regardless of backend convention.
fn to_order(data: &[f64], shape: &[usize]) -> Vec<f64> {
    let row_major =
        DenseTensorData::from_raw_parts(data.to_vec(), shape.to_vec(), MemoryOrder::RowMajor);
    to_vec_in_order(&row_major, order())
}

/// Assert that the contraction output `out` has the legs `indices` and flux
/// `flux`, holds each `(coordinate, entries)` of `blocks`, the entries in
/// row-major order, and is zero in every other block.
///
/// The comparison is exact: the tests here contract small integers, whose
/// products and sums `f64` represents without rounding in any order.
fn assert_output<S: Sector>(
    out: &BlockSparseTensorData<f64, S>,
    indices: Vec<QNIndex<S>>,
    flux: S,
    blocks: &[(&[usize], &[f64])],
) {
    let mut expected = BlockSparseTensorData::zeros(indices, flux, order());
    for &(coord, entries) in blocks {
        let coord = BlockCoord(coord.to_vec());
        let shape = expected
            .layout()
            .block_shape(&coord)
            .expect("an expected block lies within the output's legs");
        expected
            .block_data_mut(&coord)
            .expect("the flux allows an expected block")
            .copy_from_slice(&to_order(entries, &shape));
    }
    assert_block_sparse_eq(out, &expected);
}

// ---------------------------------------------------------------------------
// Validation errors
// ---------------------------------------------------------------------------

#[test]
fn error_on_length_mismatch() {
    let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2)], Direction::Out),
            (vec![(U1Sector(0), 2)], Direction::Out),
        ]),
        U1Sector(0),
        order(),
    );
    assert!(
        contract_block_sparse_with_policy_dense(
            &b(),
            &a,
            &a,
            &[0],
            &[0, 1],
            ExecPolicy::Sequential
        )
        .is_err()
    );
}

#[test]
fn error_on_out_of_range() {
    let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    assert!(
        contract_block_sparse_with_policy_dense(&b(), &a, &a, &[5], &[0], ExecPolicy::Sequential)
            .is_err()
    );
}

#[test]
fn error_on_duplicate_axis() {
    let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2)], Direction::Out),
            (vec![(U1Sector(0), 2)], Direction::Out),
            (vec![(U1Sector(0), 2)], Direction::In),
            (vec![(U1Sector(0), 2)], Direction::In),
        ]),
        U1Sector(0),
        order(),
    );
    assert!(
        contract_block_sparse_with_policy_dense(
            &b(),
            &a,
            &a,
            &[0, 0],
            &[2, 3],
            ExecPolicy::Sequential
        )
        .is_err()
    );
}

#[test]
fn error_on_same_direction() {
    let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    let c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    // axis 0 (Out) vs axis 0 (Out) → same direction
    assert!(
        contract_block_sparse_with_policy_dense(&b(), &a, &c, &[0], &[0], ExecPolicy::Sequential)
            .is_err()
    );
}

#[test]
fn error_on_sector_mismatch() {
    let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    let c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(1), 2)]),
        U1Sector(0),
        order(),
    );
    assert!(
        contract_block_sparse_with_policy_dense(&b(), &a, &c, &[1], &[0], ExecPolicy::Sequential)
            .is_err()
    );
}

#[test]
fn error_on_dim_mismatch() {
    let a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    let c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 3)]),
        U1Sector(0),
        order(),
    );
    assert!(
        contract_block_sparse_with_policy_dense(&b(), &a, &c, &[1], &[0], ExecPolicy::Sequential)
            .is_err()
    );
}

// ---------------------------------------------------------------------------
// Partial contraction
// ---------------------------------------------------------------------------

#[test]
fn rank2_single_block_matmul() {
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));

    let mut c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    c.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[5.0, 6.0, 7.0, 8.0], &[2, 2]));

    let out =
        contract_block_sparse_with_policy_dense(&b(), &a, &c, &[1], &[0], ExecPolicy::Sequential)
            .unwrap();
    // [[1,2],[3,4]] × [[5,6],[7,8]] = [[19,22],[43,50]]
    assert_output(
        &out,
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        &[(&[0, 0], &[19.0, 22.0, 43.0, 50.0])],
    );
}

#[test]
fn rank2_multi_block_matmul() {
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
    a.block_data_mut(&BlockCoord(vec![1, 1]))
        .unwrap()
        .copy_from_slice(&[5.0]);

    let mut c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        order(),
    );
    c.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[6.0, 7.0, 8.0, 9.0], &[2, 2]));
    c.block_data_mut(&BlockCoord(vec![1, 1]))
        .unwrap()
        .copy_from_slice(&[10.0]);

    let out =
        contract_block_sparse_with_policy_dense(&b(), &a, &c, &[1], &[0], ExecPolicy::Sequential)
            .unwrap();
    // Block (0,0): [[1,2],[3,4]]×[[6,7],[8,9]] = [[22,25],[50,57]]
    // Block (1,1): [5]×[10] = [50]
    assert_output(
        &out,
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        &[(&[0, 0], &[22.0, 25.0, 50.0, 57.0]), (&[1, 1], &[50.0])],
    );
}

#[test]
fn rank2_nonzero_flux() {
    // A: flux=1, block (1,0) shape 3×4
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(
            vec![(U1Sector(0), 2), (U1Sector(1), 3)],
            vec![(U1Sector(0), 4)],
        ),
        U1Sector(1),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![1, 0]))
        .unwrap()
        .iter_mut()
        .for_each(|v| *v = 1.0);

    // B: flux=-1, block (0,1) shape 4×3
    let mut c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(
            vec![(U1Sector(0), 4)],
            vec![(U1Sector(0), 2), (U1Sector(1), 3)],
        ),
        U1Sector(-1),
        order(),
    );
    c.block_data_mut(&BlockCoord(vec![0, 1]))
        .unwrap()
        .iter_mut()
        .for_each(|v| *v = 1.0);

    // Contract A axis 1 (In) with B axis 0 (Out)
    let out =
        contract_block_sparse_with_policy_dense(&b(), &a, &c, &[1], &[0], ExecPolicy::Sequential)
            .unwrap();
    // Flux 1 + (-1) = 0. Block (1,1) is 3×3, each entry an inner product of
    // 4 ones; block (0,0) has no contributing pairs and stays zero.
    assert_output(
        &out,
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 3)]),
        U1Sector(0),
        &[(&[1, 1], &[4.0; 9])],
    );
}

// ---------------------------------------------------------------------------
// Full contraction → scalar
// ---------------------------------------------------------------------------

#[test]
fn full_contraction_scalar() {
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));

    let mut c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    c.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[5.0, 6.0, 7.0, 8.0], &[2, 2]));

    // axes_lhs=[0,1], axes_rhs=[1,0] so Out↔In pairing is correct
    // Σ_{i,j} A[i,j] * B[j,i] = 1*5+2*7+3*6+4*8 = 5+14+18+32 = 69
    let out = contract_block_sparse_with_policy_dense(
        &b(),
        &a,
        &c,
        &[0, 1],
        &[1, 0],
        ExecPolicy::Sequential,
    )
    .unwrap();
    let s = out
        .block_data(&BlockCoord(Vec::new()))
        .map_or(0.0, |d| d[0]);
    assert!((s - 69.0).abs() < 1e-10);
}

#[test]
fn full_contraction_nonidentity_flux_gives_zero() {
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 3)]),
        U1Sector(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0, 0])).unwrap().fill(1.0);

    let c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 3)]),
        U1Sector(1),
        order(),
    );
    // flux_A=0 fuse flux_B=1 = 1 ≠ identity → zero
    let out = contract_block_sparse_with_policy_dense(
        &b(),
        &a,
        &c,
        &[0, 1],
        &[1, 0],
        ExecPolicy::Sequential,
    )
    .unwrap();
    let s = out
        .block_data(&BlockCoord(Vec::new()))
        .map_or(0.0, |d| d[0]);
    assert_eq!(s, 0.0);
}

// ---------------------------------------------------------------------------
// Accumulation: multiple block pairs → same output block
// ---------------------------------------------------------------------------

#[test]
fn accumulation_multiple_pairs_to_same_block() {
    // A: rank 3, flux=0
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2)], Direction::Out),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::In),
        ]),
        U1Sector(0),
        order(),
    );
    // A blocks: (0,0,0) shape [2,1,1], (0,1,1) shape [2,1,1]
    a.block_data_mut(&BlockCoord(vec![0, 0, 0]))
        .unwrap()
        .copy_from_slice(&[1.0, 2.0]);
    a.block_data_mut(&BlockCoord(vec![0, 1, 1]))
        .unwrap()
        .copy_from_slice(&[5.0, 6.0]);

    // B: rank 3, flux=0
    let mut c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::In),
            (vec![(U1Sector(0), 1), (U1Sector(1), 1)], Direction::Out),
            (vec![(U1Sector(0), 2)], Direction::In),
        ]),
        U1Sector(0),
        order(),
    );
    // B blocks: (0,0,0) shape [1,1,2], (1,1,0) shape [1,1,2]
    c.block_data_mut(&BlockCoord(vec![0, 0, 0]))
        .unwrap()
        .copy_from_slice(&[3.0, 4.0]);
    c.block_data_mut(&BlockCoord(vec![1, 1, 0]))
        .unwrap()
        .copy_from_slice(&[7.0, 8.0]);

    // Contract A[1,2] with B[0,1]: both pairs go to output (0,0)
    let out = contract_block_sparse_with_policy_dense(
        &b(),
        &a,
        &c,
        &[1, 2],
        &[0, 1],
        ExecPolicy::Sequential,
    )
    .unwrap();
    // C = [[1],[2]]×[[3,4]] + [[5],[6]]×[[7,8]]
    //   = [[3,4],[6,8]] + [[35,40],[42,48]] = [[38,44],[48,56]]
    assert_output(
        &out,
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        &[(&[0, 0], &[38.0, 44.0, 48.0, 56.0])],
    );
}

// ---------------------------------------------------------------------------
// Contraction requiring intra-block transpose
// ---------------------------------------------------------------------------

#[test]
fn contraction_with_axis_transpose() {
    // A: rank 3 (i,j,k), contract axis 0 → lhs_perm = [1,2,0] (non-trivial)
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2)], Direction::Out),
            (vec![(U1Sector(0), 3)], Direction::Out),
            (vec![(U1Sector(0), 2)], Direction::In),
        ]),
        U1Sector(0),
        order(),
    );
    // Block (0,0,0) shape [2,3,2] = 12 elements
    // Conceptually RowMajor: A[i,j,k] = i*6+j*2+k+1
    let a_rm: Vec<f64> = (1..=12).map(|x| x as f64).collect();
    a.block_data_mut(&BlockCoord(vec![0, 0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&a_rm, &[2, 3, 2]));

    // B: rank 2, contract axis 1 → rhs_perm = [1,0] (non-trivial)
    let mut c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(vec![(U1Sector(0), 3)], vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    let b_rm: Vec<f64> = (1..=6).map(|x| x as f64).collect();
    c.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&b_rm, &[3, 2]));

    // Contract A axis 0 (Out) with B axis 1 (In)
    let out =
        contract_block_sparse_with_policy_dense(&b(), &a, &c, &[0], &[1], ExecPolicy::Sequential)
            .unwrap();
    // C[j,k,l] = Σ_i A[i,j,k] * B[l,i], e.g.
    // C[0,0,0] = 1*1 + 7*2 = 15 and C[2,1,2] = 6*5 + 12*6 = 102
    let mut expected = Vec::with_capacity(18);
    for j in 0..3 {
        for k in 0..2 {
            for l in 0..3 {
                expected.push(
                    (0..2)
                        .map(|i| a_rm[i * 6 + j * 2 + k] * b_rm[l * 2 + i])
                        .sum(),
                );
            }
        }
    }
    assert_output(
        &out,
        legs([
            (vec![(U1Sector(0), 3)], Direction::Out),
            (vec![(U1Sector(0), 2)], Direction::In),
            (vec![(U1Sector(0), 3)], Direction::Out),
        ]),
        U1Sector(0),
        &[(&[0, 0, 0], &expected)],
    );
}

// ---------------------------------------------------------------------------
// Full contraction — no-transpose path
// ---------------------------------------------------------------------------

#[test]
fn full_contraction_identity_perm() {
    // [Out, In] × [In, Out] with axes=[0,1],[0,1] → rhs_perm is identity.
    // Exercises the no-transpose path in contract_to_scalar.
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2)]),
        U1Sector(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));

    let mut c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2)], Direction::In),
            (vec![(U1Sector(0), 2)], Direction::Out),
        ]),
        U1Sector(0),
        order(),
    );
    c.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[5.0, 6.0, 7.0, 8.0], &[2, 2]));

    // Σ A[i,j]*B[i,j] = 1*5 + 2*6 + 3*7 + 4*8 = 70
    let out = contract_block_sparse_with_policy_dense(
        &b(),
        &a,
        &c,
        &[0, 1],
        &[0, 1],
        ExecPolicy::Sequential,
    )
    .unwrap();
    let s = out
        .block_data(&BlockCoord(Vec::new()))
        .map_or(0.0, |d| d[0]);
    assert!((s - 70.0).abs() < 1e-10, "expected 70, got {s}");
}

#[test]
fn full_contraction_identity_perm_multi_block() {
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
    a.block_data_mut(&BlockCoord(vec![1, 1]))
        .unwrap()
        .copy_from_slice(&[5.0]);

    let mut c = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([
            (vec![(U1Sector(0), 2), (U1Sector(1), 1)], Direction::In),
            (vec![(U1Sector(0), 2), (U1Sector(1), 1)], Direction::Out),
        ]),
        U1Sector(0),
        order(),
    );
    c.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[2.0, 0.0, 0.0, 3.0], &[2, 2]));
    c.block_data_mut(&BlockCoord(vec![1, 1]))
        .unwrap()
        .copy_from_slice(&[4.0]);

    // Block (0,0): 1*2+2*0+3*0+4*3 = 14. Block (1,1): 5*4 = 20. Total = 34.
    let out = contract_block_sparse_with_policy_dense(
        &b(),
        &a,
        &c,
        &[0, 1],
        &[0, 1],
        ExecPolicy::Sequential,
    )
    .unwrap();
    let s = out
        .block_data(&BlockCoord(Vec::new()))
        .map_or(0.0, |d| d[0]);
    assert!((s - 34.0).abs() < 1e-10, "expected 34, got {s}");
}

// ---------------------------------------------------------------------------
// Rank mismatch contraction (output rank)
// ---------------------------------------------------------------------------

#[test]
fn contraction_rank2_with_rank1() {
    // Matrix-vector: one free axis survives, so the result is a rank-1
    // tensor, not a scalar.
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        out_in_legs(vec![(U1Sector(0), 2)], vec![(U1Sector(0), 3)]),
        U1Sector(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]));

    let mut v = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([(vec![(U1Sector(0), 3)], Direction::Out)]),
        U1Sector(0),
        order(),
    );
    v.block_data_mut(&BlockCoord(vec![0]))
        .unwrap()
        .copy_from_slice(&[1.0, 0.0, 1.0]); // rank-1: order doesn't matter

    let out =
        contract_block_sparse_with_policy_dense(&b(), &a, &v, &[1], &[0], ExecPolicy::Sequential)
            .unwrap();
    // [[1,2,3],[4,5,6]] × [1,0,1] = [1+0+3, 4+0+6] = [4, 10]
    assert_output(
        &out,
        legs([(vec![(U1Sector(0), 2)], Direction::Out)]),
        U1Sector(0),
        &[(&[0], &[4.0, 10.0])],
    );
}

#[test]
fn outer_product_of_two_vectors() {
    // No contracted axes: both axes stay free, so the result is the rank-2
    // outer product.
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([(vec![(U1Sector(0), 2)], Direction::Out)]),
        U1Sector(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0]))
        .unwrap()
        .copy_from_slice(&[1.0, 2.0]);

    let mut v = BlockSparseTensorData::<f64, U1Sector>::zeros(
        legs([(vec![(U1Sector(0), 3)], Direction::In)]),
        U1Sector(0),
        order(),
    );
    v.block_data_mut(&BlockCoord(vec![0]))
        .unwrap()
        .copy_from_slice(&[3.0, 4.0, 5.0]);

    let out =
        contract_block_sparse_with_policy_dense(&b(), &a, &v, &[], &[], ExecPolicy::Sequential)
            .unwrap();
    // [1,2] ⊗ [3,4,5] = [[3,4,5],[6,8,10]]
    assert_output(
        &out,
        out_in_legs(vec![(U1Sector(0), 2)], vec![(U1Sector(0), 3)]),
        U1Sector(0),
        &[(&[0, 0], &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0])],
    );
}

// ---------------------------------------------------------------------------
// Z2 symmetry
// ---------------------------------------------------------------------------

#[test]
fn z2_rank2_matmul() {
    let mut a = BlockSparseTensorData::<f64, Z2Sector>::zeros(
        square_legs(vec![(Z2Sector::new(0), 2), (Z2Sector::new(1), 1)]),
        Z2Sector::new(0),
        order(),
    );
    a.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
    a.block_data_mut(&BlockCoord(vec![1, 1]))
        .unwrap()
        .copy_from_slice(&[5.0]);

    let mut c = BlockSparseTensorData::<f64, Z2Sector>::zeros(
        square_legs(vec![(Z2Sector::new(0), 2), (Z2Sector::new(1), 1)]),
        Z2Sector::new(0),
        order(),
    );
    c.block_data_mut(&BlockCoord(vec![0, 0]))
        .unwrap()
        .copy_from_slice(&to_order(&[2.0, 0.0, 0.0, 2.0], &[2, 2])); // 2*I
    c.block_data_mut(&BlockCoord(vec![1, 1]))
        .unwrap()
        .copy_from_slice(&[3.0]);

    let out =
        contract_block_sparse_with_policy_dense(&b(), &a, &c, &[1], &[0], ExecPolicy::Sequential)
            .unwrap();
    // (0,0): [[1,2],[3,4]]×2I = [[2,4],[6,8]]
    // (1,1): [5]×[3] = [15]
    assert_output(
        &out,
        square_legs(vec![(Z2Sector::new(0), 2), (Z2Sector::new(1), 1)]),
        Z2Sector::new(0),
        &[(&[0, 0], &[2.0, 4.0, 6.0, 8.0]), (&[1, 1], &[15.0])],
    );
}

// ---------------------------------------------------------------------------
// Permuted axis contraction (exercises trans_a/trans_b path)
// ---------------------------------------------------------------------------

/// Contract lhs axis 0 (Out) with rhs axis 1 (In): a_{ij} b_{ki} -> c_{jk}.
/// This triggers the GEMM trans_a path for rank-2 tensors with ascending prefix.
#[test]
fn contract_permuted_axes_rank2() {
    // A: 2×2 block (sector 0) + 1×1 block (sector 1), flux=0
    // A block (0,0) = [[1,2],[3,4]], block (1,1) = [[5]]
    let mut a = BlockSparseTensorData::<f64, U1Sector>::zeros(
        square_legs(vec![(U1Sector(0), 2), (U1Sector(1), 1)]),
        U1Sector(0),
        order(),
    );
    let d = a.block_data_mut(&BlockCoord(vec![0, 0])).unwrap();
    d.copy_from_slice(&to_order(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
    let d = a.block_data_mut(&BlockCoord(vec![1, 1])).unwrap();
    d[0] = 5.0;

    // B = A (same tensor)
    let a2 = a.clone();

    // Standard: contract [1],[0] → A × A (matmul)
    let standard =
        contract_block_sparse_with_policy_dense(&b(), &a, &a2, &[1], &[0], ExecPolicy::Sequential)
            .unwrap();

    // Permuted: contract [0],[1] → A^T × A^T
    // a_{ij} b_{ki} -> c_{jk}: sum over i.
    // c_{jk} = sum_i a_{ij} b_{ki} = (A^T A^T)_{jk}
    let permuted =
        contract_block_sparse_with_policy_dense(&b(), &a, &a2, &[0], &[1], ExecPolicy::Sequential)
            .unwrap();

    // Verify: (A^T B^T)_{jk} = (B A)^T_{jk} = (A A)^T_{jk}
    // Standard block (0,0) = A×A block (0,0) = [[1,2],[3,4]]×[[1,2],[3,4]] = [[7,10],[15,22]]
    // Permuted block (0,0) = (A×A)^T block (0,0) = [[7,15],[10,22]]
    // Block (1,1): scalar 5*5=25 for both
    let sectors = vec![(U1Sector(0), 2), (U1Sector(1), 1)];
    assert_output(
        &standard,
        square_legs(sectors.clone()),
        U1Sector(0),
        &[(&[0, 0], &[7.0, 10.0, 15.0, 22.0]), (&[1, 1], &[25.0])],
    );
    // The free legs of the permuted contraction are A's In leg, then B's Out leg.
    assert_output(
        &permuted,
        legs([(sectors.clone(), Direction::In), (sectors, Direction::Out)]),
        U1Sector(0),
        &[(&[0, 0], &[7.0, 15.0, 10.0, 22.0]), (&[1, 1], &[25.0])],
    );
}

mod policy_forwarding;
