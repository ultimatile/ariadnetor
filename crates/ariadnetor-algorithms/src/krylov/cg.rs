//! Conjugate gradient for a Hermitian positive-definite linear system.
//!
//! This is the local solver of dynamical DMRG in Jeckelmann's real form.
//! The correction vector `(z + iη − H)⁻¹ b`, with `z = E₀ + ω`, has the
//! complex coefficient matrix `z + iη − H` even for a real Hamiltonian.
//! Multiplying numerator and denominator by `z − iη − H` turns it into
//! `(z − iη − H) X` with `X` solving `((H − z)² + η²) X = b`, whose
//! coefficient matrix is Hermitian positive definite for every `η ≠ 0`.
//! CG solves that system without complex shifts, at the price of squaring
//! the condition number of `H − z`.

use ariadnetor_core::Scalar;
use ariadnetor_tensor::{DenseTensor, linear_combine};
use num_traits::{Float, One, ToPrimitive, Zero};

use super::LinearOp;
use super::kernels::{apply_checked, inner, sub_real_axpy};

/// Parameters controlling the conjugate-gradient iteration.
#[derive(Debug, Clone)]
pub struct CgParams {
    /// Maximum number of CG iterations, one operator application each.
    ///
    /// Not capped at `dim`: in exact arithmetic CG terminates within `dim`
    /// iterations, but rounding can delay convergence past it.
    pub max_iter: usize,
    /// Tolerance on the relative residual `‖b − A x‖ / ‖b‖`, interpreted
    /// as the corresponding `T::Real`.
    ///
    /// The iteration exits once the recursively updated residual meets it;
    /// [`CgResult::converged`] is then set from the *true* residual against
    /// the same tolerance, so the flag is consistent with the residual the
    /// caller sees.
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
    /// Approximate solution `x` of `A x = b`.
    pub solution: DenseTensor<T>,
    /// Number of CG iterations actually run.
    pub iters: usize,
    /// True relative residual `‖b − A x‖ / ‖b‖` of the returned solution.
    pub relative_residual: T::Real,
    /// `true` if [`Self::relative_residual`] is at most [`CgParams::tol`].
    pub converged: bool,
}

/// Errors from [`conjugate_gradient`].
///
/// As with [`super::LanczosError`], caller-side invariant violations stay
/// panics, and failing to reach the requested tolerance is reported as
/// [`CgResult::converged`] being `false`, not as an error.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CgError {
    /// The operator produced a curvature `p^H A p ≤ 0` along a nonzero
    /// search direction `p`, so it is not positive definite and CG does
    /// not apply.
    #[error(
        "conjugate gradient met non-positive curvature p^H A p = {curvature} \
         at iteration {iters}; the operator is not positive definite"
    )]
    NotPositiveDefinite {
        /// Iteration at which the curvature was measured.
        iters: usize,
        /// The measured `Re(p^H A p)` (lossily cast to `f64`).
        curvature: f64,
    },
    /// The curvature or the final residual is not finite (NaN/Inf),
    /// typically because the operator emitted a non-finite vector. A
    /// non-finite solution must not flow on as a normal `CgResult`.
    #[error(
        "conjugate gradient produced a non-finite result after {iters} iterations: \
         relative residual = {relative_residual}"
    )]
    NonFinite {
        /// CG iterations run before the non-finite value was detected.
        iters: usize,
        /// The relative residual, or the non-finite curvature when that was
        /// detected first (lossily cast to `f64`).
        relative_residual: f64,
    },
}

/// Solve `A x = b` for a Hermitian positive-definite operator `A` by the
/// conjugate-gradient method.
///
/// `initial` is the starting guess; `None` starts from zero. A sweep that
/// solves a sequence of nearby systems passes the previous solution here.
/// A zero `rhs` returns the zero solution without applying the operator.
///
/// # Errors
///
/// - [`CgError::NotPositiveDefinite`] when a search direction meets
///   non-positive curvature.
/// - [`CgError::NonFinite`] when the curvature or the final residual is
///   not finite.
///
/// # Panics
///
/// Panics on caller-side invariant violations: `rhs` not of rank 1 or
/// empty, `initial` of a shape other than `rhs`'s, `params.max_iter == 0`,
/// or a non-finite / negative `params.tol`. Panics if [`LinearOp::apply`]
/// returns a tensor whose shape is not `rhs`'s.
///
/// # Numerical preconditions
///
/// - `params.tol` is honored down to roughly `T::Real::epsilon()` times the
///   condition number of `A`; below that `converged` reports the achievable
///   precision rather than the requested one.
/// - Norms are accumulated scale-safely, but the inner products behind the
///   step lengths are formed element by element, so vectors near
///   `sqrt(T::Real::MAX)` can overflow them.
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
    assert_eq!(
        rhs.shape().len(),
        1,
        "conjugate_gradient: rhs must be rank 1"
    );
    assert!(!rhs.is_empty(), "conjugate_gradient: rhs must be non-empty");
    assert!(
        params.max_iter >= 1,
        "conjugate_gradient: max_iter must be >= 1"
    );
    assert!(
        params.tol.is_finite() && params.tol >= 0.0,
        "conjugate_gradient: tol must be a finite non-negative f64, got {}",
        params.tol,
    );
    let tol_real: T::Real =
        ariadnetor_core::try_real_from_f64::<T>(params.tol).unwrap_or_else(|| {
            panic!(
                "try_real_from_f64: tol = {} is not representable in T::Real",
                params.tol
            )
        });

    if let Some(x0) = initial {
        assert_eq!(
            x0.shape(),
            rhs.shape(),
            "conjugate_gradient: initial must have the shape of rhs",
        );
    }

    let zero_vector = || in_order_of(DenseTensor::zeros(rhs.shape().to_vec()), rhs);
    let rhs_norm = rhs.norm();
    if rhs_norm == T::Real::zero() {
        return Ok(CgResult {
            solution: zero_vector(),
            iters: 0,
            relative_residual: T::Real::zero(),
            converged: true,
        });
    }
    let mut x = match initial {
        Some(x0) => in_order_of(x0.clone(), rhs),
        None => zero_vector(),
    };
    let threshold = tol_real * rhs_norm;

    let mut r = match initial {
        Some(_) => residual(op, rhs, &x),
        None => rhs.clone(),
    };
    let mut p = r.clone();
    let mut rho = inner(&r, &r).re();

    let mut iters = 0usize;
    while iters < params.max_iter && r.norm() > threshold {
        iters += 1;
        let q = apply_checked(op, &p);
        let curvature = inner(&p, &q).re();
        if !curvature.is_finite() {
            return Err(CgError::NonFinite {
                iters,
                relative_residual: curvature.to_f64().unwrap_or(f64::NAN),
            });
        }
        if curvature <= T::Real::zero() {
            return Err(CgError::NotPositiveDefinite {
                iters,
                curvature: curvature.to_f64().unwrap_or(f64::NAN),
            });
        }
        let alpha = rho / curvature;
        sub_real_axpy(&mut x, -alpha, &p);
        sub_real_axpy(&mut r, alpha, &q);
        let rho_next = inner(&r, &r).re();
        let beta = rho_next / rho;
        rho = rho_next;
        p.scale(beta);
        sub_real_axpy(&mut p, -T::Real::one(), &r);
    }

    let relative_residual = residual(op, rhs, &x).norm() / rhs_norm;
    if !relative_residual.is_finite() {
        return Err(CgError::NonFinite {
            iters,
            relative_residual: relative_residual.to_f64().unwrap_or(f64::NAN),
        });
    }
    Ok(CgResult {
        solution: x,
        iters,
        relative_residual,
        converged: relative_residual <= tol_real,
    })
}

/// `b − A x`, in `b`'s memory order.
fn residual<T: Scalar, Op: LinearOp<T>>(
    op: &Op,
    b: &DenseTensor<T>,
    x: &DenseTensor<T>,
) -> DenseTensor<T> {
    let ax = apply_checked(op, x);
    linear_combine(&[b, &ax], &[T::one(), T::one().scale_real(-T::Real::one())])
        .expect("residual linear_combine")
}

/// `v` in `reference`'s memory order, so `linear_combine` accepts the pair.
fn in_order_of<T: Scalar>(v: DenseTensor<T>, reference: &DenseTensor<T>) -> DenseTensor<T> {
    if v.order() == reference.order() {
        v
    } else {
        v.reordered(reference.order())
    }
}
