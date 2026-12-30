use super::*;

/// Verify Scalar trait algebraic laws for any implementing type.
/// Uses fully-qualified `Scalar::method(x)` calls to test trait impls,
/// not inherent methods (e.g., f64::abs shadows Scalar::abs).
fn assert_scalar_laws<S>(x: S, factor: S::Real)
where
    S: Scalar + PartialEq + std::fmt::Debug,
    S::Real: PartialEq + std::fmt::Debug,
{
    // abs is positive for non-zero input
    assert!(Scalar::abs(x) > S::Real::zero());
    // conj is involution
    assert_eq!(Scalar::conj(Scalar::conj(x)), x);
    // conj preserves re, negates im (real: 0 == -0, complex: real test)
    assert_eq!(Scalar::re(Scalar::conj(x)), Scalar::re(x));
    assert_eq!(Scalar::im(Scalar::conj(x)), S::Real::zero() - Scalar::im(x),);
    // scale_real identity
    assert_eq!(Scalar::scale_real(x, S::Real::one()), x);
    // scale_real with non-trivial factor
    let scaled = Scalar::scale_real(x, factor);
    assert_eq!(Scalar::re(scaled), Scalar::re(x) * factor);
    assert_eq!(Scalar::im(scaled), Scalar::im(x) * factor);
    // div_real divides each component by the real divisor
    let divided = Scalar::div_real(x, factor);
    assert_eq!(Scalar::re(divided), Scalar::re(x) / factor);
    assert_eq!(Scalar::im(divided), Scalar::im(x) / factor);
    // re/im round-trip
    assert_eq!(S::from_real_imag(Scalar::re(x), Scalar::im(x)), x);
}

#[test]
fn test_scalar_laws() {
    assert_scalar_laws(2.5f32, 3.0);
    assert_scalar_laws(2.5f64, 3.0);
    assert_scalar_laws(Complex::new(3.0f32, 4.0), 2.0);
    assert_scalar_laws(Complex::new(3.0f64, 4.0), 2.0);
}

/// `div_real` divides directly rather than scaling by a precomputed
/// reciprocal, so a subnormal-magnitude divisor does not overflow.
/// The reciprocal `1 / f32::from_bits(1)` is `+inf`; dividing the
/// element by the divisor yields a finite `1.0`.
#[test]
fn div_real_avoids_reciprocal_overflow() {
    let x = f32::from_bits(1); // smallest positive subnormal
    assert!(
        !(1.0f32 / x).is_finite(),
        "reciprocal is expected to overflow"
    );
    assert_eq!(Scalar::div_real(x, x), 1.0f32);
    let z = Complex::new(x, 0.0f32);
    assert_eq!(Scalar::div_real(z, x), Complex::new(1.0f32, 0.0));
    let y = f64::from_bits(1);
    assert!(!(1.0f64 / y).is_finite());
    assert_eq!(Scalar::div_real(y, y), 1.0f64);
    let w = Complex::new(y, 0.0f64);
    assert_eq!(Scalar::div_real(w, y), Complex::new(1.0f64, 0.0));
}

#[test]
fn test_into_complex_f32() {
    let x = 2.5f32;
    let z = x.into_complex();
    assert_eq!(z, Complex::new(2.5f32, 0.0));
}

#[test]
fn test_into_complex_f64() {
    let x = 3.0f64;
    let z = x.into_complex();
    assert_eq!(z, Complex::new(3.0f64, 0.0));
}

#[test]
fn test_into_complex_already_complex() {
    let z = Complex::new(1.0f64, 2.0);
    assert_eq!(z.into_complex(), z);

    let z32 = Complex::new(1.0f32, 2.0);
    assert_eq!(z32.into_complex(), z32);
}

#[test]
fn test_re_im_f64() {
    let x = 3.5f64;
    assert_eq!(x.re(), 3.5);
    assert_eq!(x.im(), 0.0);
}

#[test]
fn test_re_im_f32() {
    let x = 2.5f32;
    assert_eq!(x.re(), 2.5);
    assert_eq!(x.im(), 0.0);
}

#[test]
fn test_re_im_complex_f64() {
    let z = Complex::new(3.0f64, 4.0);
    assert_eq!(z.re(), 3.0);
    assert_eq!(z.im(), 4.0);
}

#[test]
fn test_re_im_complex_f32() {
    let z = Complex::new(1.0f32, -2.0);
    assert_eq!(z.re(), 1.0);
    assert_eq!(z.im(), -2.0);
}

#[test]
fn test_from_real_imag_complex_f64() {
    let z = Complex::<f64>::from_real_imag(3.0, 4.0);
    assert_eq!(z, Complex::new(3.0, 4.0));
}

#[test]
fn test_from_real_imag_complex_f32() {
    let z = Complex::<f32>::from_real_imag(1.0, -2.0);
    assert_eq!(z, Complex::new(1.0, -2.0));
}

#[test]
fn test_from_real_imag_f64() {
    let x = f64::from_real_imag(3.0, 999.0);
    assert_eq!(x, 3.0);
}

#[test]
fn test_from_real_imag_f32() {
    let x = f32::from_real_imag(2.5, 999.0);
    assert_eq!(x, 2.5);
}

#[test]
fn all_finite_checks_both_parts_of_every_value() {
    fn check<R>()
    where
        R: Scalar<Real = R> + Float,
        Complex<R>: Scalar<Real = R>,
    {
        let (one, max) = (R::one(), R::max_value());
        let z = Complex::new(one, one);
        assert!(all_finite::<R>(&[]));
        assert!(all_finite(&[one, max, -max]));
        assert!(all_finite(&[z, Complex::new(max, -max)]));
        for bad in [R::nan(), R::infinity(), R::neg_infinity()] {
            assert!(!all_finite(&[one, bad]));
            assert!(!all_finite(&[bad, one]));
            assert!(!all_finite(&[z, Complex::new(bad, one)]));
            assert!(!all_finite(&[z, Complex::new(one, bad)]));
        }
    }
    check::<f32>();
    check::<f64>();
}
