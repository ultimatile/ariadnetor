use super::*;
use approx::assert_relative_eq;

#[test]
fn matches_naive_for_moderate_input() {
    // sqrt(3² + 4²) = 5, exactly representable.
    assert_eq!(scale_safe_norm([3.0_f64, 4.0]), 5.0);
    assert_eq!(scale_safe_norm([3.0_f32, 4.0]), 5.0);
}

#[test]
fn sign_is_ignored() {
    assert_eq!(scale_safe_norm([-3.0_f64, 4.0]), 5.0);
}

#[test]
fn leading_and_interior_zeros_are_skipped() {
    assert_eq!(scale_safe_norm([0.0_f64, 0.0, 3.0, 4.0]), 5.0);
    assert_eq!(scale_safe_norm([3.0_f64, 0.0, 4.0]), 5.0);
}

#[test]
fn empty_and_zero_accumulations_finish_at_zero() {
    assert_eq!(scale_safe_norm(std::iter::empty::<f64>()), 0.0);
    assert_eq!(scale_safe_norm([0.0_f64, 0.0]), 0.0);
}

#[test]
fn f32_extreme_magnitude_stays_finite() {
    // The naive `sqrt(Σ |x|²)` overflows here: 1e20² = 1e40 exceeds
    // f32::MAX (~3.4e38) and saturates to inf. The scaled algorithm
    // stays finite.
    let n = scale_safe_norm([1e20_f32, 2e20]);
    // sqrt(1e40 + 4e40) = sqrt(5) * 1e20 ≈ 2.2360680e20.
    assert_relative_eq!(n, 5.0_f32.sqrt() * 1e20, max_relative = 1e-6);
}

#[test]
fn f64_extreme_magnitude_stays_finite() {
    // Mirror of the f32 case one exponent-range up: 1e200² = 1e400
    // exceeds f64::MAX (~1.8e308) and saturates to inf under the naive
    // sum.
    let n = scale_safe_norm([1e200_f64, 2e200]);
    assert_relative_eq!(n, 5.0_f64.sqrt() * 1e200, max_relative = 1e-12);
}

#[test]
fn reciprocal_scale_accumulation_stays_finite() {
    // Reciprocals of tiny norms land near the top of the exponent
    // range; the scaled accumulation must survive where squaring
    // (1e300² = 1e600) cannot.
    let n = scale_safe_norm([1e-300_f64, 2e-300].map(f64::recip));
    assert_relative_eq!(n, 1.25_f64.sqrt() * 1e300, max_relative = 1e-12);
}

#[test]
fn nan_propagates() {
    assert!(scale_safe_norm([1.0_f64, f64::NAN, 2.0]).is_nan());
    // Both interleavings with infinity: chained `hypot` would return
    // inf for at least one of them; the unified contract keeps NaN.
    assert!(scale_safe_norm([f64::NAN, f64::INFINITY]).is_nan());
    assert!(scale_safe_norm([f64::INFINITY, f64::NAN]).is_nan());
}

#[test]
fn infinity_yields_infinite_norm() {
    // Single and repeated infinities both give inf (the true norm of
    // an unbounded vector is inf).
    assert!(scale_safe_norm([f64::INFINITY]).is_infinite());
    assert!(scale_safe_norm([f64::INFINITY, f64::INFINITY]).is_infinite());
    assert!(scale_safe_norm([1.0, f64::INFINITY, 2.0]).is_infinite());
    assert!(scale_safe_norm([f64::NEG_INFINITY, 3.0]).is_infinite());
}

#[test]
fn accumulator_representation_matches_finish_on_moderate_input() {
    // (scale, sumsq) = (4, 1 + 9/16) after pushing 3 and 4, so the
    // represented norm scale * sqrt(sumsq) is exactly finish() = 5.
    let mut acc = NormAccumulator::new();
    acc.push(3.0_f64);
    acc.push(4.0);
    assert_eq!(acc.scale(), 4.0);
    assert_relative_eq!(acc.sumsq(), 25.0 / 16.0, max_relative = 1e-15);
    assert_eq!(acc.finish(), 5.0);
    assert_eq!(acc.scale() * acc.sumsq().sqrt(), acc.finish());
}

#[test]
fn accumulator_pair_stays_finite_past_the_saturation_point() {
    // Four values whose true combined norm 2e308 exceeds f64::MAX
    // (~1.8e308): finish() saturates to inf, but the (scale, sumsq)
    // representation stays exact and bounded (sumsq <= pushes + 1).
    let mut acc = NormAccumulator::new();
    for _ in 0..4 {
        acc.push(1.0e308_f64);
    }
    assert!(acc.finish().is_infinite());
    assert_eq!(acc.scale(), 1.0e308);
    assert_relative_eq!(acc.sumsq(), 4.0, max_relative = 1e-15);
}

#[test]
fn component_pushes_survive_modulus_overflow() {
    // A complex element with finite components can have an
    // unrepresentable modulus; the component-wise scalar push keeps
    // the accumulator's scale finite where pushing hypot(re, im)
    // would poison it with inf.
    let z = num_complex::Complex::new(1.5e308_f64, 1.5e308);
    assert!(z.re.hypot(z.im).is_infinite());
    let mut acc = NormAccumulator::new();
    acc.push_scalar(z);
    assert!(acc.scale().is_finite());
    assert_relative_eq!(acc.sumsq(), 2.0, max_relative = 1e-15);
}

#[test]
fn accumulator_zero_state_reports_zero_scale() {
    // scale() == 0 is the saturation-free zero test: nothing nonzero
    // pushed keeps both the scale and the finished norm at zero.
    let mut acc = NormAccumulator::<f64>::new();
    assert_eq!(acc.scale(), 0.0);
    assert_eq!(acc.finish(), 0.0);
    acc.push(0.0);
    assert_eq!(acc.scale(), 0.0);
    assert_eq!(acc.finish(), 0.0);
}

#[test]
fn combine_norms_matches_pythagorean_identity() {
    assert_eq!(combine_norms(3.0_f64, 4.0), 5.0);
    assert_eq!(combine_norms(0.0_f64, 7.0), 7.0);
    // Extreme scales survive combination as well.
    assert_relative_eq!(
        combine_norms(1e200_f64, 2e200),
        5.0_f64.sqrt() * 1e200,
        max_relative = 1e-12
    );
    // NaN propagates through combination even against infinity.
    assert!(combine_norms(f64::NAN, f64::INFINITY).is_nan());
    assert!(combine_norms(f64::INFINITY, f64::NAN).is_nan());
}
