//! Contract: `try_real_from_f64::<T>` returns `Some(x)` only if `x` is
//! finite in `T::Real`. Out-of-range f64 inputs (which `NumCast::from` for
//! f32 maps to `Some(±inf)` rather than `None`) and non-finite inputs
//! (NaN, ±inf) must surface as `None` so fallible callers can return
//! `InvalidParams` instead of silently using a non-finite tolerance.
use super::try_real_from_f64;
use num_complex::Complex;

#[test]
fn f64_identity_within_range() {
    assert_eq!(try_real_from_f64::<f64>(0.0), Some(0.0));
    assert_eq!(try_real_from_f64::<f64>(1e-10), Some(1e-10));
    assert_eq!(try_real_from_f64::<f64>(1e300), Some(1e300));
    assert_eq!(try_real_from_f64::<f64>(-1e300), Some(-1e300));
}

#[test]
fn f64_rejects_non_finite() {
    assert_eq!(try_real_from_f64::<f64>(f64::INFINITY), None);
    assert_eq!(try_real_from_f64::<f64>(f64::NEG_INFINITY), None);
    assert_eq!(try_real_from_f64::<f64>(f64::NAN), None);
}

#[test]
fn f32_within_range_round_trips() {
    assert_eq!(try_real_from_f64::<f32>(0.0), Some(0.0_f32));
    assert_eq!(try_real_from_f64::<f32>(1e-10), Some(1e-10_f32));
}

#[test]
fn f32_rejects_overflow_to_inf() {
    // The whole reason this helper post-checks `is_finite()`:
    // `NumCast::from(1e300_f64)` returns `Some(f32::INFINITY)`, not `None`.
    // Without the post-check, the downstream comparison
    // `abs_delta <= tol_real` would always be `true` and report spurious
    // convergence.
    assert_eq!(try_real_from_f64::<f32>(1e300_f64), None);
    assert_eq!(try_real_from_f64::<f32>(-1e300_f64), None);
    assert_eq!(try_real_from_f64::<f32>((f32::MAX as f64) * 2.0), None);
}

#[test]
fn f32_rejects_non_finite() {
    assert_eq!(try_real_from_f64::<f32>(f64::INFINITY), None);
    assert_eq!(try_real_from_f64::<f32>(f64::NEG_INFINITY), None);
    assert_eq!(try_real_from_f64::<f32>(f64::NAN), None);
}

#[test]
fn complex_real_part_inherits_constraints() {
    // T::Real for Complex<f32> is f32, so the same overflow / non-finite
    // gates apply.
    assert_eq!(try_real_from_f64::<Complex<f32>>(1e300_f64), None);
    assert_eq!(try_real_from_f64::<Complex<f32>>(f64::NAN), None);
    assert_eq!(try_real_from_f64::<Complex<f32>>(1e-10), Some(1e-10_f32));
    // T::Real for Complex<f64> is f64.
    assert_eq!(try_real_from_f64::<Complex<f64>>(1e300_f64), Some(1e300));
    assert_eq!(try_real_from_f64::<Complex<f64>>(f64::INFINITY), None);
}
