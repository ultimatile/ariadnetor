use num_traits::Float;

use super::power_of_two_factors;

/// Every factor is a normal power of two, and the exponents add up.
fn check<R: Float>(exponent: i32) {
    let mut sum = 0;
    for factor in power_of_two_factors::<R>(exponent) {
        assert!(factor.is_normal(), "a factor of 2^{exponent} is not normal");
        let log = factor.log2().to_i32().expect("fits i32");
        assert!(factor == (R::one() + R::one()).powi(log));
        sum += log;
    }
    assert_eq!(sum, exponent);
}

/// A power whose inverse is a normal number too is a single factor.
#[test]
fn representable_power_is_one_factor() {
    for exponent in [-125, 0, 125] {
        assert_eq!(power_of_two_factors::<f32>(exponent).count(), 1);
    }
    for exponent in [-1021, 0, 1021] {
        assert_eq!(power_of_two_factors::<f64>(exponent).count(), 1);
    }
}

#[test]
fn factors_stay_in_the_range() {
    for size in [0, 1, 125, 126, 127, 252, 1021, 1022, 1023, 2045, 100_003] {
        for exponent in [-size, size] {
            check::<f32>(exponent);
            check::<f64>(exponent);
        }
    }
}
