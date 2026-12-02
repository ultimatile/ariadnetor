use super::*;
use ariadnetor_core::Complex;
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::reorder_data;

/// The routed reorder must be byte-identical to the naive `reorder_data`
/// for every rank, order pair, and scalar. Distinct per-slot values make a
/// wrong permutation (rather than a mere layout re-tag) observable.
fn check<T>(mk: impl Fn(usize) -> T)
where
    T: Scalar + PartialEq + std::fmt::Debug,
{
    let backend = NativeBackend::new();
    // Ranks 1–4 with non-symmetric extents so an axis-mismapping perm is
    // not masked by equal dimensions. `[2, 0, 3]` is rank>1 with zero
    // total, exercising the empty-tensor branch (which the rank≤1 fast
    // path would otherwise mask for a `[0]` shape).
    let shapes: &[&[usize]] = &[&[5], &[3, 4], &[2, 3, 4], &[2, 3, 2, 4], &[2, 0, 3]];
    let orders = [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor];
    for &shape in shapes {
        let total: usize = shape.iter().product();
        for &src in &orders {
            for &dst in &orders {
                let data: Vec<T> = (0..total).map(&mk).collect();
                let t = DenseTensorData::from_raw_parts(data, shape.to_vec(), src);
                let expected = reorder_data(&t, dst);
                let got = reorder_via_backend(&backend, &t, dst).unwrap();
                assert_eq!(
                    got.data(),
                    expected.data(),
                    "data mismatch: shape={shape:?} {src:?}->{dst:?}"
                );
                assert_eq!(got.shape(), expected.shape(), "shape tag {shape:?}");
                assert_eq!(got.order(), expected.order(), "order tag {shape:?}");
            }
        }
    }
}

#[test]
fn byte_identity_f64() {
    check(|i| i as f64);
}

#[test]
fn byte_identity_f32() {
    check(|i| i as f32);
}

#[test]
fn byte_identity_c64() {
    check(|i| Complex::new(i as f64, (2 * i + 1) as f64));
}

#[test]
fn byte_identity_c32() {
    check(|i| Complex::new(i as f32, (2 * i + 1) as f32));
}
