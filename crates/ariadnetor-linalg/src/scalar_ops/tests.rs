use super::*;
use ariadnetor_tensor::{MemoryOrder, reorder_data};

/// RM/CM invariance: the same logical tensor, laid out in RM and CM,
/// should produce logically identical results.
#[test]
fn rm_cm_invariance_axis0() {
    let rm_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let cm_data = vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let t_rm = DenseTensorData::from_raw_parts(rm_data, vec![2, 3], MemoryOrder::RowMajor);
    let t_cm = DenseTensorData::from_raw_parts(cm_data, vec![2, 3], MemoryOrder::ColumnMajor);
    let weights = [10.0, 20.0];

    let r_rm = diagonal_scale_inner(&t_rm, &weights, 0, MemoryOrder::RowMajor).unwrap();
    let r_cm = diagonal_scale_inner(&t_cm, &weights, 0, MemoryOrder::ColumnMajor).unwrap();

    let r_cm_as_rm = reorder_data(&r_cm, MemoryOrder::RowMajor);
    assert_eq!(r_rm.data(), r_cm_as_rm.data(), "axis0 RM/CM mismatch");
}

#[test]
fn rm_cm_invariance_axis1() {
    let rm_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let cm_data = vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let t_rm = DenseTensorData::from_raw_parts(rm_data, vec![2, 3], MemoryOrder::RowMajor);
    let t_cm = DenseTensorData::from_raw_parts(cm_data, vec![2, 3], MemoryOrder::ColumnMajor);
    let weights = [10.0, 20.0, 30.0];

    let r_rm = diagonal_scale_inner(&t_rm, &weights, 1, MemoryOrder::RowMajor).unwrap();
    let r_cm = diagonal_scale_inner(&t_cm, &weights, 1, MemoryOrder::ColumnMajor).unwrap();

    let r_cm_as_rm = reorder_data(&r_cm, MemoryOrder::RowMajor);
    assert_eq!(r_rm.data(), r_cm_as_rm.data(), "axis1 RM/CM mismatch");
}

#[test]
fn rm_cm_invariance_rank3() {
    let rm_data: Vec<f64> = (1..=8).map(|x| x as f64).collect();
    let t_rm = DenseTensorData::from_raw_parts(rm_data, vec![2, 2, 2], MemoryOrder::RowMajor);

    let cm_data = vec![1.0, 5.0, 3.0, 7.0, 2.0, 6.0, 4.0, 8.0];
    let t_cm = DenseTensorData::from_raw_parts(cm_data, vec![2, 2, 2], MemoryOrder::ColumnMajor);

    let weights = [3.0, 7.0];

    let r_rm = diagonal_scale_inner(&t_rm, &weights, 1, MemoryOrder::RowMajor).unwrap();
    let r_cm = diagonal_scale_inner(&t_cm, &weights, 1, MemoryOrder::ColumnMajor).unwrap();

    let r_cm_as_rm = reorder_data(&r_cm, MemoryOrder::RowMajor);

    for (a, b) in r_rm.data().iter().zip(r_cm_as_rm.data()) {
        assert!(
            (a - b).abs() < 1e-10,
            "rank3 axis1 RM/CM mismatch: {a} vs {b}"
        );
    }
}
