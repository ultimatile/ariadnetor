//! Bounds on the exact response, from the solution of one two-site block.

use ariadnetor_core::Scalar;
use ariadnetor_mps::{Mpo, Mps, MpsOps, TensorChain, braket, inner};
use ariadnetor_tensor::{Host, OpsFor, Storage, StorageFor, TensorLayout};
use num_traits::Zero;

use super::{BlockSolution, CorrectionVectorOps, quadratic_form};

/// Bounds on the exact response `F = ⟨b|((H − z)² + η²)⁻¹|b⟩`.
///
/// Any two states `X` and `Y` satisfy
///
/// ```text
/// (Re⟨b|X⟩)² / q(X)  ≤  F  ≤  (‖b‖² − (Re⟨b|H − z|Y⟩)² / q(Y)) / η²,
/// q(v) = ‖(H − z) v‖² + η² ‖v‖².
/// ```
///
/// The quotient of a zero state counts as 0. A nonzero real factor on `X` or
/// `Y` does not change the bounds.
///
/// Here `X` is the solution of the two-site block in the middle of the chain,
/// taken in the last right-to-left pass before the truncation, and
/// `Y = (H_eff − z) X`. Since any states will do, a small bond dimension, a
/// local solve that misses its tolerance, or convergence to a wrong solution
/// makes the bounds wider, but not wrong. They are often much further apart
/// than the actual error.
///
/// The bounds do not cover
///
/// - errors of `b` and `z` themselves, for example those of an approximate
///   ground state,
/// - an MPO that is not Hermitian,
/// - overflow and underflow in their evaluation,
/// - rounding errors, which matter unless `ε max(z², ‖H‖²) / η²` is small, with
///   the machine epsilon `ε`. If they exceed the distance between the bounds,
///   `F` can lie outside, and `lower` can exceed `upper`.
#[derive(Debug, Clone, Copy)]
pub struct ResponseBounds<R> {
    /// Lower bound.
    pub lower: R,
    /// Upper bound.
    pub upper: R,
    /// Real part of `⟨b|X⟩` for the `X` of the bounds. If the local solve is
    /// exact, it lies between them, with the exceptions listed above.
    pub block_overlap: R,
    /// How the bounds were evaluated.
    pub route: BoundsRoute,
}

/// Whether and how [`correction_vector_2site`](super::correction_vector_2site)
/// evaluates the [`ResponseBounds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoundsEvaluation {
    /// Do not evaluate them.
    Off,
    /// Take the route that stores fewer tensor elements. This is
    /// [`BoundsRoute::SquareMpo`] if the bond dimension of the MPO is small
    /// enough compared with that of the MPS. For block-sparse chains, it is
    /// always [`BoundsRoute::ApplyMpo`].
    #[default]
    Auto,
    /// Take the given route, an error if the chains do not support it.
    Fixed(BoundsRoute),
}

/// How `‖(H − z) v‖²` is evaluated for the two states `v` of the
/// [`ResponseBounds`]. Both routes give the same value up to rounding errors.
///
/// The sizes below are the elements stored per site, for bond dimensions `D`
/// of the MPO of `H − z`, which is one more than that of `H`, and `χ` of the
/// MPS, and the physical dimension `d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundsRoute {
    /// Contract the MPO of `(H − z)²` with the state: `d² D⁴`. Dense chains
    /// only.
    SquareMpo,
    /// Apply the MPO of `H − z` to the state: `d D² χ²`, as for
    /// [`CorrectionVectorResult::rel_imbalance`](super::CorrectionVectorResult::rel_imbalance).
    /// The rounding errors are usually smaller than with
    /// [`Self::SquareMpo`].
    ApplyMpo,
}

/// The `X` and `Y` of [`ResponseBounds`], with blocks normalized unless zero:
/// the bounds do not depend on the scale, but the square of a very small or
/// large norm would underflow or overflow.
pub(super) struct BlockStates<T, St, L>
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    pub(super) x: Mps<St, L>,
    pub(super) y: Mps<St, L>,
    /// Norm of the block of `X` before the normalization.
    x_norm: T::Real,
}

impl<T, St, L> BlockStates<T, St, L>
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: CorrectionVectorOps<T> + MpsOps<T, Storage = St, Layout = L>,
    Host: OpsFor<St>,
{
    /// The states of `solution` in the place of the sites `(site, site + 1)`
    /// of `chain`.
    pub(super) fn new(chain: &Mps<St, L>, site: usize, solution: &BlockSolution<St, L>) -> Self {
        let (x, x_norm) = chain.with_block_k(site, &solution.x);
        let (y, _) = chain.with_block_k(site, &solution.shifted_x);
        Self { x, y, x_norm }
    }

    /// The route with fewer elements, or [`BoundsRoute::ApplyMpo`] if the
    /// storage has no square of an MPO. Per site, the two store
    /// `w² / d²` and `w x / d²` elements for an MPO site of `w` and an MPS
    /// site of `x` elements.
    pub(super) fn smaller_route(&self, shifted_h: &Mpo<St, L>) -> BoundsRoute {
        if <Mps<St, L> as CorrectionVectorOps<T>>::SQUARE_MPO.is_none() {
            return BoundsRoute::ApplyMpo;
        }
        let (mut square, mut apply) = (0, 0);
        for (w, x) in shifted_h.sites().iter().zip(self.x.sites()) {
            let d = x.shape()[1];
            // A route that does not fit into memory can overflow `usize`.
            let [w, x] = [w.len() / d, x.len() / d].map(|len| len as u128);
            square += w * w;
            apply += w * x;
        }
        if square <= apply {
            BoundsRoute::SquareMpo
        } else {
            BoundsRoute::ApplyMpo
        }
    }

    /// `shifted_h` is `H − z`.
    ///
    /// # Panics
    ///
    /// Panics if `route` needs the square of an MPO and the storage has none.
    pub(super) fn bounds(
        &self,
        shifted_h: &Mpo<St, L>,
        b: &Mps<St, L>,
        eta: T::Real,
        route: BoundsRoute,
    ) -> ResponseBounds<T::Real> {
        let backend = Host::shared();
        let backend = backend.as_ref();
        let eta_sq = eta * eta;
        let overlap = |bra, ket| inner::<T, _, _, _>(backend, bra, ket).re();
        // `‖(H − z) v‖² + η² ‖v‖²` for both states
        let [form_x, form_y] = match route {
            BoundsRoute::SquareMpo => {
                let square = <Mps<St, L> as CorrectionVectorOps<T>>::SQUARE_MPO
                    .expect("the storage has a product of MPOs");
                let shifted_h_sq = square(shifted_h);
                [&self.x, &self.y].map(|v| {
                    braket::<T, _, _, _>(backend, v, &shifted_h_sq, v).re() + eta_sq * overlap(v, v)
                })
            }
            BoundsRoute::ApplyMpo => {
                [&self.x, &self.y].map(|v| quadratic_form::<T, _, _>(shifted_h, v, eta))
            }
        };
        // `value² / form`, divided first because the square can overflow. The
        // form is 0 for a zero state, and rounding errors can make that of
        // another state negative.
        let quotient = |value: T::Real, form: T::Real| {
            if form > T::Real::zero() {
                value * (value / form)
            } else {
                T::Real::zero()
            }
        };
        let overlap_x = overlap(b, &self.x);
        let cross = braket::<T, _, _, _>(backend, b, shifted_h, &self.y).re();
        ResponseBounds {
            lower: quotient(overlap_x, form_x),
            upper: (overlap(b, b) - quotient(cross, form_y)) / eta_sq,
            block_overlap: overlap_x * self.x_norm,
            route,
        }
    }
}
