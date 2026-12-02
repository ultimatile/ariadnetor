use super::converged;

/// The change is measured relative to `current`: a change of 100 from
/// 100 to 200 is 0.5 relative to `current` (inside 0.6) but 1.0
/// relative to `prev` (outside it), and outside 0.4 either way.
#[test]
fn converged_measures_change_relative_to_current() {
    assert!(converged(100.0_f64, 200.0, 0.6));
    assert!(!converged(100.0_f64, 200.0, 0.4));
}

/// Equal successive overlaps have zero change, so they converge however
/// tight the tolerance.
#[test]
fn converged_accepts_an_unchanged_overlap() {
    assert!(converged(100.0_f64, 100.0, 1e-12));
    assert!(converged(100.0_f64, 100.0, 0.0));
}

/// A zero current overlap falls back to the absolute change instead of
/// dividing by zero: a zero-to-zero step converges, and a step down to
/// zero converges exactly when its size is within `tol`.
#[test]
fn converged_falls_back_to_absolute_change_at_zero_overlap() {
    assert!(converged(0.0_f64, 0.0, 1e-12));
    assert!(converged(0.5_f64, 0.0, 1.0));
    assert!(!converged(0.5_f64, 0.0, 0.25));
}
