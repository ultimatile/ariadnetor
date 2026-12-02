use super::*;

/// `OpsFor` is a marker, so the meaningful assertion is a compile-time
/// bound check: this fails to compile if an impl is missing or if
/// `Host` stops resolving to a backend that satisfies it.
#[test]
fn native_and_host_declare_ops_for_both_storage_flavors() {
    fn assert_ops_for<St, B: OpsFor<St>>() {}

    assert_ops_for::<DenseStorage<f64>, NativeBackend>();
    assert_ops_for::<BlockSparseStorage<f64>, NativeBackend>();
    assert_ops_for::<DenseStorage<f64>, Host>();
    assert_ops_for::<BlockSparseStorage<f64>, Host>();
}
