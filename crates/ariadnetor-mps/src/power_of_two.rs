//! Powers of two that take the scale out of a tensor and give it back.

use num_traits::Float;

#[cfg(test)]
mod tests;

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

/// Factors whose product is two to the power of `exponent`.
///
/// The power itself can leave the range of `R` where its product with a
/// tensor does not. The factors are normal numbers, and they are all at least
/// one or all at most one, so multiplying them in one by one leaves the range
/// only if the product with the tensor does.
pub(crate) fn power_of_two_factors<R: Float>(exponent: i32) -> impl Iterator<Item = R> {
    let two = R::one() + R::one();
    // Two to the power of `limit` and its inverse are both normal.
    let limit = -exponent_near(R::min_positive_value());
    let steps = exponent.abs() / limit + 1;
    let (step, rest) = (exponent / steps, exponent % steps);
    (0..steps).map(move |i| {
        let extra = if i < rest.abs() { rest.signum() } else { 0 };
        two.powi(step + extra)
    })
}
