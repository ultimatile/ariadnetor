//! Conjugate gradient for a Hermitian positive-definite linear system.
//!
//! It is meant for the local problem of dynamical DMRG in Jeckelmann's real
//! form. The correction vector `(z + iη − H)⁻¹ b`, with `z = E₀ + ω`, has the
//! complex coefficient matrix `z + iη − H` even for a real Hamiltonian.
//! Multiplying numerator and denominator by `z − iη − H` turns it into
//! `(z − iη − H) X` with `X` solving `((H − z)² + η²) X = b`, whose
//! coefficient matrix is Hermitian positive definite for every `η ≠ 0`.
//! CG solves that system without complex shifts, at the price of a
//! condition number that is the square of that of `z + iη − H`.

use ariadnetor_core::Scalar;
use ariadnetor_tensor::DenseTensor;
use num_traits::{Float, One, Zero};

use super::LinearOp;
use super::kernels::{apply_checked, inner, sub_real_axpy, to_f64_or_nan};

/// Parameters controlling the conjugate-gradient iteration.
#[derive(Debug, Clone)]
pub struct CgParams {
    /// Maximum number of CG iterations. Each applies the operator once, and
    /// so does every true residual: that of the starting guess, if one is
    /// given, and that of the solution.
    ///
    /// Not capped at the length of the vectors: in exact arithmetic CG
    /// terminates within that many iterations, but rounding can delay
    /// convergence past it.
    pub max_iter: usize,
    /// Tolerance on the relative residual `‖b − A x‖ / ‖b‖`, interpreted
    /// as the corresponding `T::Real`.
    ///
    /// The iteration exits once the recursively updated residual meets it
    /// or falls to `T::Real::epsilon()`, below which that residual can keep
    /// shrinking while the solution no longer improves.
    /// [`CgResult::converged`] is then set from the *true* residual against
    /// this tolerance alone.
    pub tol: f64,
}

impl Default for CgParams {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tol: 1e-10,
        }
    }
}

/// Output of [`conjugate_gradient`].
#[derive(Debug, Clone)]
pub struct CgResult<T: Scalar> {
    /// Approximate solution `x` of `A x = b`, in `b`'s memory order.
    pub solution: DenseTensor<T>,
    /// Number of CG iterations actually run.
    pub iters: usize,
    /// True relative residual `‖b − A x‖ / ‖b‖` of the returned solution,
    /// zero for a zero `b`.
    pub relative_residual: T::Real,
    /// `true` if [`Self::relative_residual`] is at most [`CgParams::tol`].
    ///
    /// It can be `false` with iterations to spare, for two reasons. The
    /// iteration stops on the recursively updated residual, which rounding
    /// can take below the true one; another call with [`Self::solution`] as
    /// the starting guess then continues from the true residual. And the
    /// iteration stops at `T::Real::epsilon()` even if the tolerance is
    /// smaller; another call does not help there.
    pub converged: bool,
}

/// Errors from [`conjugate_gradient`]: the failures it finds in the values
/// it is given or computes.
///
/// A broken caller contract panics instead, and a finite solution that misses
/// the tolerance is returned with [`CgResult::converged`] set to `false`.
/// Values are carried as `f64` so the type stays non-generic.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CgError {
    /// The curvature `p^H A p` along a search direction `p` is zero or
    /// negative. The operator is not positive definite to working precision,
    /// or the curvature underflowed to zero (see the numerical preconditions
    /// of [`conjugate_gradient`]).
    #[error(
        "conjugate gradient met non-positive curvature p^H A p = {curvature} \
         at iteration {iter}: the operator is not positive definite to working \
         precision, or the curvature underflowed"
    )]
    NotPositiveDefinite {
        /// Iteration that measured the curvature, counted from 1.
        iter: usize,
        /// The measured `Re(p^H A p)`.
        curvature: f64,
    },
    /// The curvature `p^H A p` along a search direction `p` is not finite.
    /// The operator returned a non-finite vector, or an inner product
    /// overflowed or underflowed.
    #[error(
        "conjugate gradient met non-finite curvature p^H A p = {curvature} \
         at iteration {iter}: the operator returned a non-finite vector, or \
         an inner product overflowed or underflowed"
    )]
    NonFiniteCurvature {
        /// Iteration that measured the curvature, counted from 1.
        iter: usize,
        /// The measured `Re(p^H A p)`.
        curvature: f64,
    },
    /// The solution has a non-finite entry, or its true relative residual is
    /// not finite, for example because the starting guess was not finite.
    #[error(
        "conjugate gradient produced a non-finite solution or relative residual \
         after {iters} iterations: relative residual = {relative_residual}"
    )]
    NonFiniteResult {
        /// CG iterations completed.
        iters: usize,
        /// True relative residual; finite when only the solution is not.
        relative_residual: f64,
    },
    /// The norm of the right-hand side is not finite, so the relative
    /// residual is undefined.
    #[error("conjugate gradient needs a right-hand side of finite norm, got norm {norm}")]
    NonFiniteRhs {
        /// The norm of the right-hand side.
        norm: f64,
    },
}

/// Solve `A x = b` for a Hermitian positive-definite operator `A` by the
/// conjugate-gradient method, with `b` given as `rhs`.
///
/// `initial` is the starting guess; `None` starts from zero. A sweep that
/// solves a sequence of nearby systems can pass the previous solution here.
/// Its memory order may differ from `rhs`'s. A zero `rhs` returns the zero
/// solution without applying the operator.
///
/// # Errors
///
/// - [`CgError::NotPositiveDefinite`] when the curvature along a search
///   direction is not positive.
/// - [`CgError::NonFiniteCurvature`] when that curvature is not finite.
/// - [`CgError::NonFiniteResult`] when the solution or its true relative
///   residual is not finite.
/// - [`CgError::NonFiniteRhs`] when the norm of `rhs` is not finite.
///
/// # Panics
///
/// Panics if `rhs` is empty or not of rank 1, if `initial` has another shape
/// than `rhs`, if `params.max_iter == 0`, or if `params.tol` is negative, not
/// finite, or too large for `T::Real`. Panics if [`LinearOp::apply`] returns
/// a tensor whose shape is not `rhs`'s.
///
/// # Numerical preconditions
///
/// - From a starting guess no larger than the solution, the true relative
///   residual reaches roughly `T::Real::epsilon()` times the condition number
///   of `A`; a larger guess leaves its rounding error behind. A `params.tol`
///   below what is reachable generally leaves [`CgResult::converged`]
///   `false`.
/// - Norms are accumulated scale-safely, but the inner products behind the
///   step lengths are not. Vectors with norms near `sqrt(T::Real::MAX)` can
///   overflow them, and vectors with norms near
///   `sqrt(T::Real::MIN_POSITIVE)` can underflow them. The residual is one of
///   these vectors: it shrinks to a small fraction of the norm of `rhs`, so a
///   small `rhs` can underflow them before the solve converges.
///   A curvature that underflows to zero is reported as
///   [`CgError::NotPositiveDefinite`]. Scaling `rhs` and `initial` by one
///   factor scales the solution by the same factor, which a caller can use to
///   stay clear of both limits.
pub fn conjugate_gradient<T, Op>(
    op: &Op,
    rhs: &DenseTensor<T>,
    initial: Option<&DenseTensor<T>>,
    params: &CgParams,
) -> Result<CgResult<T>, CgError>
where
    T: Scalar,
    Op: LinearOp<T>,
{
    assert_eq!(rhs.rank(), 1, "conjugate_gradient: rhs must be rank 1");
    assert!(!rhs.is_empty(), "conjugate_gradient: rhs must be non-empty");
    if let Some(x0) = initial {
        assert_eq!(
            x0.shape(),
            rhs.shape(),
            "conjugate_gradient: initial must have the shape of rhs",
        );
    }
    assert!(
        params.max_iter >= 1,
        "conjugate_gradient: max_iter must be >= 1"
    );
    assert!(
        params.tol.is_finite() && params.tol >= 0.0,
        "conjugate_gradient: tol must be a finite non-negative f64, got {}",
        params.tol,
    );
    let tol: T::Real = ariadnetor_core::try_real_from_f64::<T>(params.tol).unwrap_or_else(|| {
        panic!(
            "conjugate_gradient: tol = {:e} is too large for the real scalar type",
            params.tol
        )
    });

    let zero_vector = || DenseTensor::zeros(rhs.shape().to_vec()).reordered(rhs.order());
    let rhs_norm = rhs.norm();
    if rhs_norm == T::Real::zero() {
        return Ok(CgResult {
            solution: zero_vector(),
            iters: 0,
            relative_residual: T::Real::zero(),
            converged: true,
        });
    }
    if !rhs_norm.is_finite() {
        return Err(CgError::NonFiniteRhs {
            norm: to_f64_or_nan(rhs_norm),
        });
    }

    let (mut x, mut r) = match initial {
        Some(x0) => {
            let x0 = x0.reordered(rhs.order());
            let r0 = residual(op, rhs, &x0);
            (x0, r0)
        }
        None => (zero_vector(), rhs.clone()),
    };
    let mut p = r.clone();
    let mut rho = inner(&r, &r).re();

    // Without the epsilon floor, a tolerance below working precision would
    // let the recursive residual shrink until `rho` underflows, which turns
    // an accurate solution into an error.
    let stop = tol.max(T::Real::epsilon());
    // A non-finite relative residual ends the loop too; the check on the final result
    // reports it.
    let needs_step = |r: &DenseTensor<T>| {
        let relative = r.norm() / rhs_norm;
        relative.is_finite() && relative > stop
    };
    let mut iters = 0usize;
    while iters < params.max_iter && needs_step(&r) {
        iters += 1;
        let ap = apply_checked(op, &p);
        let curvature = inner(&p, &ap).re();
        if !curvature.is_finite() {
            return Err(CgError::NonFiniteCurvature {
                iter: iters,
                curvature: to_f64_or_nan(curvature),
            });
        }
        if curvature <= T::Real::zero() {
            return Err(CgError::NotPositiveDefinite {
                iter: iters,
                curvature: to_f64_or_nan(curvature),
            });
        }
        let alpha = rho / curvature;
        sub_real_axpy(&mut x, -alpha, &p);
        sub_real_axpy(&mut r, alpha, &ap);
        let rho_next = inner(&r, &r).re();
        // p <- r + beta p.
        p.scale(rho_next / rho);
        sub_real_axpy(&mut p, -T::Real::one(), &r);
        rho = rho_next;
    }

    let relative_residual = residual(op, rhs, &x).norm() / rhs_norm;
    let solution_is_finite = x
        .data_slice()
        .iter()
        .all(|v| v.re().is_finite() && v.im().is_finite());
    if !solution_is_finite || !relative_residual.is_finite() {
        return Err(CgError::NonFiniteResult {
            iters,
            relative_residual: to_f64_or_nan(relative_residual),
        });
    }
    Ok(CgResult {
        solution: x,
        iters,
        relative_residual,
        converged: relative_residual <= tol,
    })
}

/// `b − A x`.
fn residual<T: Scalar, Op: LinearOp<T>>(
    op: &Op,
    b: &DenseTensor<T>,
    x: &DenseTensor<T>,
) -> DenseTensor<T> {
    let mut r = b.clone();
    sub_real_axpy(&mut r, T::Real::one(), &apply_checked(op, x));
    r
}
