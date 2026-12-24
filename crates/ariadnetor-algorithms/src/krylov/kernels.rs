//! Internal helpers for the Krylov solvers: the checked operator
//! application that all of them share, the inner product, real `axpy` and
//! error-payload conversion that [`super::lanczos::lanczos_smallest`] and
//! [`super::cg::conjugate_gradient`] share, and the remaining arithmetic /
//! RNG / tridiagonal helpers of the native Lanczos iteration.
//!
//! The three `sub_*_axpy` helpers all subtract a linear combination from
//! their accumulator `w` in place. Two shared properties make this sound:
//! each output element depends only on its own index, so reading `w_i`
//! before overwriting it is exact — bit-identical to materializing the
//! result into a fresh buffer; and `data_slice_mut()` detaches a shared
//! buffer via copy-on-write before the first write, so an operator that
//! returns a `w` aliasing one of the input vectors cannot have that read
//! corrupted by the in-place write.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::tridiag_eigh_with_backend;
use ariadnetor_tensor::{ComputeBackendTensorExt, DenseTensor, Host};
use num_traits::{One, ToPrimitive, Zero};
use rand::RngExt;
use rand::rngs::StdRng;

use super::LinearOp;

/// Apply `op` to the rank-1 vector `v` and return the result in `v`'s
/// memory order.
///
/// Operators are not required to declare an output `order()` matching
/// their input, but the eigensolvers combine operator outputs with their own
/// vectors through `linear_combine`, which rejects mixed-order inputs.
/// For rank-1 data the element sequence is the same in either order, so
/// only the declared order changes.
///
/// # Panics
///
/// Panics if `op` returns a tensor whose shape is not `v`'s shape
/// `[dim]`: that breaks the [`LinearOp`] contract, a programmer error.
/// In debug builds, also panics if `v` is not rank-1, a bug in the
/// calling solver.
pub(super) fn apply_checked<T: Scalar, Op: LinearOp<T>>(
    op: &Op,
    v: &DenseTensor<T>,
) -> DenseTensor<T> {
    debug_assert_eq!(v.rank(), 1, "apply_checked: v must be rank-1");
    let w = op.apply(v);
    assert_eq!(
        w.shape(),
        v.shape(),
        "LinearOp::apply must return a rank-1 tensor of shape [dim]",
    );
    if w.order() == v.order() {
        w
    } else {
        w.reordered(v.order())
    }
}

/// Hermitian inner product `<a, b> = sum_i conj(a_i) * b_i`.
pub(super) fn inner<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> T {
    a.data_slice()
        .iter()
        .zip(b.data_slice().iter())
        .fold(T::zero(), |acc, (&x, &y)| acc + x.conj() * y)
}

/// The real scalar `x` as the `f64` a solver error carries, NaN if it has no
/// `f64` value.
pub(super) fn to_f64_or_nan(x: impl ToPrimitive) -> f64 {
    x.to_f64().unwrap_or(f64::NAN)
}

/// Subtract `alpha * v` from `w` in place, where alpha is real.
pub(super) fn sub_real_axpy<T: Scalar>(w: &mut DenseTensor<T>, alpha: T::Real, v: &DenseTensor<T>) {
    // The zip below truncates to the shorter slice; a length mismatch is a
    // solver bug (all vectors of one solve have the same length), so fail
    // fast in debug instead of silently updating only a prefix of `w`.
    debug_assert_eq!(
        w.data_slice().len(),
        v.data_slice().len(),
        "sub_real_axpy: w and v length mismatch",
    );
    let neg_alpha = -alpha;
    for (wi, &vi) in w.data_slice_mut().iter_mut().zip(v.data_slice().iter()) {
        *wi = *wi + vi.scale_real(neg_alpha);
    }
}

/// Subtract `alpha * v + beta * u` from `w` in place, where alpha, beta
/// are real.
pub(super) fn sub_two_real_axpy<T: Scalar>(
    w: &mut DenseTensor<T>,
    alpha: T::Real,
    v: &DenseTensor<T>,
    beta: T::Real,
    u: &DenseTensor<T>,
) {
    debug_assert_eq!(
        w.data_slice().len(),
        v.data_slice().len(),
        "sub_two_real_axpy: w and v length mismatch",
    );
    debug_assert_eq!(
        w.data_slice().len(),
        u.data_slice().len(),
        "sub_two_real_axpy: w and u length mismatch",
    );
    let neg_alpha = -alpha;
    let neg_beta = -beta;
    for ((wi, &vi), &ui) in w
        .data_slice_mut()
        .iter_mut()
        .zip(v.data_slice().iter())
        .zip(u.data_slice().iter())
    {
        *wi = *wi + vi.scale_real(neg_alpha) + ui.scale_real(neg_beta);
    }
}

/// Subtract `gamma * v` from `w` in place, where gamma is the (possibly
/// complex) scalar T.
pub(super) fn sub_complex_axpy<T: Scalar>(w: &mut DenseTensor<T>, gamma: T, v: &DenseTensor<T>) {
    debug_assert_eq!(
        w.data_slice().len(),
        v.data_slice().len(),
        "sub_complex_axpy: w and v length mismatch",
    );
    let neg_gamma = gamma.scale_real(-T::Real::one());
    for (wi, &vi) in w.data_slice_mut().iter_mut().zip(v.data_slice().iter()) {
        *wi = *wi + neg_gamma * vi;
    }
}

/// Draw a unit-norm random vector by sampling each component
/// independently from the uniform distribution on (−0.5, 0.5) and
/// normalizing.
pub(super) fn random_unit_vector<T: Scalar>(dim: usize, rng: &mut StdRng) -> DenseTensor<T> {
    let mut data: Vec<T> = (0..dim)
        .map(|_| {
            let re_f64: f64 = rng.random_range(-0.5..0.5);
            let im_f64: f64 = rng.random_range(-0.5..0.5);
            let re = ariadnetor_core::try_real_from_f64::<T>(re_f64)
                .expect("uniform [-0.5, 0.5) sample fits in Scalar::Real");
            let im = ariadnetor_core::try_real_from_f64::<T>(im_f64)
                .expect("uniform [-0.5, 0.5) sample fits in Scalar::Real");
            T::from_real_imag(re, im)
        })
        .collect();
    // Probability of all components sampling to exactly zero is on
    // the order of `2^(-53*dim)` for f64 — astronomical for any
    // reasonable `dim`, but not strictly impossible. Substitute a
    // deterministic non-zero vector so the subsequent `normalize`
    // cannot panic.
    if data.iter().all(|x| x.abs() == T::Real::zero()) {
        data[0] = T::one();
    }
    let mut v = Host::shared().dense(data, vec![dim]);
    v.normalize();
    v
}

/// Smallest eigenpair of the symmetric tridiagonal matrix of
/// dimension `m` formed from `alphas[0..m]` (diagonal) and
/// `betas[0..m-1]` (off-diagonal).
///
/// The eigenvector is returned as a length-`m` vector in the Lanczos
/// basis.
pub(super) fn solve_tridiagonal_smallest<T>(
    alphas: &[T::Real],
    betas: &[T::Real],
    m: usize,
) -> (T::Real, DenseTensor<T::Real>)
where
    T: Scalar,
    T::Real: Scalar<Real = T::Real>,
{
    // The specialized tridiagonal path takes the diagonal / subdiagonal
    // directly — no m×m dense build, no O(m^3) tridiagonalization.
    // Eigenvalues come back ascending, so index 0 is the smallest pair.
    // Column 0 is extracted through the order-aware `get` so the code
    // does not assume which memory order the backend produced `V` in.
    let (eigvals, eigvecs) =
        tridiag_eigh_with_backend(Host::shared().as_ref(), &alphas[..m], &betas[..m - 1])
            .expect("tridiagonal eigh");
    let lambda = eigvals.data_slice()[0];
    let z_data: Vec<T::Real> = (0..m).map(|i| eigvecs.get([i, 0])).collect();
    (lambda, Host::shared().dense(z_data, vec![m]))
}

#[cfg(test)]
mod tests;
