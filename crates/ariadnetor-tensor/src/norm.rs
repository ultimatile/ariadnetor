//! Shared Frobenius-norm kernel.
//!
//! Both the dense and block-sparse storage halves compute the Frobenius
//! norm over their flat element buffer. The overflow-safe numerics live in
//! [`ariadnetor_core::scale_safe_norm`]; this helper only maps elements to
//! their magnitudes so both storage halves route through one call site.

use ariadnetor_core::{Scalar, scale_safe_norm};

/// Frobenius norm `sqrt(Σ |xᵢ|²)` over a flat buffer, computed with the
/// scaled (overflow-avoiding) accumulation.
///
/// The non-finite contract is [`scale_safe_norm`]'s: any `NaN` element
/// yields `NaN`, and an infinite element yields `inf` (the true norm of
/// an unbounded vector).
pub(crate) fn frobenius_norm<T: Scalar>(data: &[T]) -> T::Real {
    scale_safe_norm(data.iter().map(|x| x.abs()))
}

#[cfg(test)]
mod tests;
