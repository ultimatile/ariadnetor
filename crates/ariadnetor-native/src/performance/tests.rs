use super::*;

#[test]
fn laptop_constants_pinned() {
    let t = ThresholdTable::laptop();
    assert_eq!(t.svd, 384);
    assert_eq!(t.qr, 384);
    assert_eq!(t.lq, 512);
    assert_eq!(t.eigh, 256);
    assert_eq!(t.eig, 256);
    assert_eq!(t.gemm, 192);
    assert_eq!(t.solve, 768);
    assert_eq!(t.transpose, 65_536);
}

#[test]
fn workstation_constants_pinned() {
    let t = ThresholdTable::workstation();
    assert_eq!(t.svd, usize::MAX);
    assert_eq!(t.qr, usize::MAX);
    assert_eq!(t.lq, usize::MAX);
    assert_eq!(t.eigh, usize::MAX);
    assert_eq!(t.eig, usize::MAX);
    assert_eq!(t.gemm, 768);
    assert_eq!(t.solve, usize::MAX);
    assert_eq!(t.transpose, 131_072);
}

#[test]
fn policy_by_n_below_threshold_is_sequential() {
    assert_eq!(
        PerformanceManager::policy_by_n(256, 255),
        ExecPolicy::Sequential
    );
}

#[test]
fn policy_by_n_at_threshold_is_parallel() {
    assert_eq!(
        PerformanceManager::policy_by_n(256, 256),
        ExecPolicy::Parallel(0)
    );
}

#[test]
fn policy_by_n_above_threshold_is_parallel() {
    assert_eq!(
        PerformanceManager::policy_by_n(256, 1024),
        ExecPolicy::Parallel(0)
    );
}

#[test]
fn profile_for_parallelism_pins_core_count_boundary() {
    // The boundary is `n > 16`: 16 stays on `laptop`, 17 crosses to
    // `workstation`. `gemm` differs between the two profiles, so it
    // witnesses which branch was taken without needing PartialEq;
    // comparing against the named profiles keeps the test on the boundary
    // rather than duplicating the calibration constants.
    assert_eq!(
        ThresholdTable::profile_for_parallelism(16).gemm,
        ThresholdTable::laptop().gemm
    );
    assert_eq!(
        ThresholdTable::profile_for_parallelism(17).gemm,
        ThresholdTable::workstation().gemm
    );
}

#[test]
fn policy_by_n_sentinel_is_always_sequential() {
    assert_eq!(
        PerformanceManager::policy_by_n(usize::MAX, 0),
        ExecPolicy::Sequential
    );
    assert_eq!(
        PerformanceManager::policy_by_n(usize::MAX, usize::MAX),
        ExecPolicy::Sequential
    );
}
