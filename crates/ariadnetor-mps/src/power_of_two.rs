//! Powers of two that take the scale out of a tensor and give it back.

use num_traits::Float;

/// The exponent of a power of two near `norm`, and zero for a norm of zero.
///
/// The norm of a tensor can overflow although its elements are finite. It
/// then counts as the largest finite number.
pub(crate) fn exponent_near<R: Float>(norm: R) -> i32 {
    if norm.is_zero() {
        return 0;
    }
    let exponent = norm.min(R::max_value()).log2().floor().to_i32();
    exponent.expect("the exponent of a finite float fits i32")
}

/// Two factors whose product is two to the power of `exponent`.
///
/// The power itself can leave the range of `R` where its product with a
/// tensor does not. If `2^e` is the largest power of two that `R` can hold,
/// the factors stay in the range for an `exponent` from `-2e` to `2e`.
pub(crate) fn power_of_two_factors<R: Float>(exponent: i32) -> [R; 2] {
    let two = R::one() + R::one();
    let half = exponent / 2;
    [two.powi(half), two.powi(exponent - half)]
}
