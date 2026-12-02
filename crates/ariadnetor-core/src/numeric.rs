//! Scale-safe numeric conversions shared across the workspace.
//!
//! Houses `try_real_from_f64`, the single primitive for converting a
//! plain-`f64` tolerance / scalar into a `Scalar`'s real type. It lives here,
//! at the layer where `Scalar` is defined, so every crate that needs the cast
//! (algorithm tolerances, apply cutoffs) shares one hardened implementation
//! rather than re-deriving the overflow guard.

use crate::Scalar;
use num_traits::{Float, NumCast};

/// Attempt to cast `x: f64` into the `T::Real` real type.
///
/// Returns `None` when `x` is not representable in `T::Real` as a finite
/// value. Two distinct overflow modes are guarded:
///
/// - `NumCast::from` itself may return `None` for unsupported conversions
///   (rare in practice for the `f32`/`f64` real types).
/// - For `T::Real == f32`, `NumCast::from` does NOT return `None` on
///   out-of-range inputs — it returns `Some(±inf)`. We post-check
///   `is_finite()` so an `f64` value like `1e300` surfaces as `None` instead
///   of silently becoming infinity. Without this check a downstream comparison
///   like `abs_delta <= tol_real` would always be `true` and report spurious
///   convergence.
///
/// Callers should:
/// - Drive a fallible public API with `?` (e.g. surface `Err(InvalidParams)`
///   on `None`).
/// - Use `.expect(...)` after upstream validation guarantees the value is
///   representable, so an unrepresentable input is a bug, not silent zero.
#[inline]
pub fn try_real_from_f64<T: Scalar>(x: f64) -> Option<T::Real> {
    let cast = <T::Real as NumCast>::from(x)?;
    if cast.is_finite() { Some(cast) } else { None }
}

#[cfg(test)]
mod tests;
