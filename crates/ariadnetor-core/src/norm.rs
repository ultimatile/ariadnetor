//! Scale-safe sum-of-squares accumulation.
//!
//! Several functionals across the workspace reduce to `sqrt(Σ |xᵢ|²)` over
//! runtime-scale data: Frobenius norms over element buffers, row norms of
//! triangular inverses, and reciprocal-based error estimates. A naive
//! `sqrt(Σ |x|²)` overflows once any `|x|` nears `sqrt(R::MAX)` (~`1.8e19`
//! in `f32`), because the squared term saturates to `inf` before the sum.
//! This module hosts the shared overflow-safe kernel for that functional:
//! the standard scaled sum-of-squares algorithm (the approach of the BLAS
//! `dnrm2` / LAPACK `dlassq` reference routines). It tracks a running
//! maximum `scale` and accumulates `(|x| / scale)²`, so no intermediate
//! overflows until the result itself would.
//!
//! NaN contract: any NaN entering the accumulation yields a NaN result.
//! This is deliberately stricter than chained `hypot`, whose IEEE contract
//! lets an infinity dominate a NaN (`hypot(inf, NaN) = inf`), so an
//! undefined element cannot be masked by an unbounded one.

use num_traits::Float;

use crate::scalar::Scalar;

/// Scale-safe accumulator state for `sqrt(Σ |xᵢ|²)` over pushed values.
///
/// `(scale, sumsq)` represents the norm of everything pushed so far as
/// `scale * sqrt(sumsq)`, where `scale` is the running maximum magnitude
/// and `sumsq`, once anything nonzero has been pushed, the sum of squared
/// ratios `(|x| / scale)²` (while `scale` is zero it idles at one, keeping
/// the represented norm zero). Each ratio is at most 1, so `sumsq` is then
/// bounded by the push count and the accumulation overflows only when the
/// result itself is unrepresentable.
///
/// The pair itself is exposed (see [`Self::scale`] / [`Self::sumsq`])
/// because it stays representable past the point where the finished norm
/// saturates: with every pushed value finite, `scale` is their running
/// maximum (finite by construction) and `sumsq` is at most the push count
/// plus one, so a consumer comparing against the represented value can
/// keep working on the `(scale, sumsq)` form when
/// `scale * sqrt(sumsq)` itself would overflow to infinity. This is the
/// same representation the LAPACK `dlassq` routine hands back to its
/// callers.
#[derive(Debug, Clone)]
pub struct NormAccumulator<R: Float> {
    /// Running maximum magnitude; NaN once a NaN has been pushed.
    scale: R,
    /// Sum of squared ratios against `scale`.
    sumsq: R,
}

impl<R: Float> Default for NormAccumulator<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: Float> NormAccumulator<R> {
    /// Empty accumulation; its finished norm is zero.
    #[inline]
    pub fn new() -> Self {
        // The initial `sumsq` is unobservable: the first nonzero push
        // rescales it away (its ratio against the zero scale vanishes),
        // and until then `finish` multiplies it by the zero `scale`. One
        // is the `dlassq` convention.
        Self {
            scale: R::zero(),
            sumsq: R::one(),
        }
    }

    /// Accumulates `|value|` into the represented sum of squares.
    ///
    /// A NaN is sticky: it overwrites `scale`, after which neither
    /// accumulation branch can fire — the max-update comparison is false
    /// against a NaN `scale`, and the finite-scale test rejects it — so
    /// the finished norm is NaN regardless of later pushes, including
    /// infinite ones.
    #[inline]
    pub fn push(&mut self, value: R) {
        let a = value.abs();
        if a.is_nan() {
            self.scale = a;
        } else if self.scale < a {
            // New running maximum. `scale < a` implies `a > 0`; if `a` is
            // `+inf` with a finite `scale`, `scale / a` underflows to 0
            // rather than producing a NaN.
            let r = self.scale / a;
            self.sumsq = R::one() + self.sumsq * r * r;
            self.scale = a;
        } else if a > R::zero() && self.scale.is_finite() {
            // `0 < a <= scale` with a finite `scale`, so `a / scale` is
            // finite.
            let r = a / self.scale;
            self.sumsq = self.sumsq + r * r;
        }
        // Otherwise `a == 0` (contributes nothing), `a > 0` with an
        // infinite `scale` (the infinity already dominates the result), or
        // `scale` is NaN (sticky) — skip either way.
    }

    /// Accumulates a scalar element by its real and imaginary components
    /// (`|z|² = re² + im²`), so the represented value is the Frobenius
    /// norm of the elements pushed this way. Component-wise entry is
    /// load-bearing, not a convenience: a complex modulus (`hypot`) can
    /// overflow to `inf` even when both components are finite, which
    /// would poison the scale exactly where the components themselves
    /// are still representable. Real scalars contribute a vanishing
    /// imaginary part, which the accumulation skips.
    #[inline]
    pub fn push_scalar<T: Scalar<Real = R>>(&mut self, value: T) {
        self.push(value.re());
        self.push(value.im());
    }

    /// The accumulated norm `sqrt(Σ |xᵢ|²)`.
    ///
    /// This finishes the `(scale, sumsq)` representation into one scalar,
    /// which saturates to infinity when the true norm exceeds the real
    /// type's range even though the representation itself is still exact;
    /// consumers that must stay meaningful there compare against
    /// [`Self::scale`] and [`Self::sumsq`] instead.
    #[inline]
    fn finish(&self) -> R {
        self.scale * self.sumsq.sqrt()
    }

    /// The running maximum pushed magnitude — the `scale` half of the
    /// represented norm `scale * sqrt(sumsq)`.
    ///
    /// Finite whenever every pushed value was finite; zero exactly when
    /// nothing nonzero (and no NaN) has been pushed, which makes it the
    /// saturation-free zero test for the accumulation. Infinite after an
    /// infinite push, NaN (sticky) after a NaN push.
    #[inline]
    pub fn scale(&self) -> R {
        self.scale
    }

    /// The sum of squared ratios against [`Self::scale`] — the `sumsq`
    /// half of the represented norm `scale * sqrt(sumsq)`.
    ///
    /// With every pushed value finite this is bounded by the push count
    /// plus one (each ratio is at most 1, and the initial value is one),
    /// so it never saturates on its own. It is meaningful only alongside
    /// its `scale`: while `scale` is zero the initial one is unobservable
    /// by construction, and after an infinite or NaN push the pair no
    /// longer carries the represented norm (the degenerate `scale` alone
    /// does).
    #[inline]
    pub fn sumsq(&self) -> R {
        self.sumsq
    }
}

/// Norm `sqrt(Σ |xᵢ|²)` of the yielded values, computed with the scaled
/// (overflow-avoiding) accumulation.
///
/// Values enter by magnitude, so signs are ignored; callers with complex
/// elements map them to their modulus first. Any NaN yields NaN — even
/// alongside infinities — and an infinite value yields `inf` (the true
/// norm of an unbounded vector). An empty iterator yields zero.
pub fn scale_safe_norm<R: Float>(values: impl IntoIterator<Item = R>) -> R {
    let mut acc = NormAccumulator::new();
    for v in values {
        acc.push(v);
    }
    acc.finish()
}

/// Combines two already-finished norms into `sqrt(a² + b²)`.
///
/// Concatenating two vectors combines their norms by the Pythagorean
/// identity, and feeding a finished norm back in as a single element is
/// the same operation, so this routes through the same accumulation to
/// keep the overflow and NaN contracts identical to [`scale_safe_norm`].
pub fn combine_norms<R: Float>(a: R, b: R) -> R {
    scale_safe_norm([a, b])
}

#[cfg(test)]
mod tests;
