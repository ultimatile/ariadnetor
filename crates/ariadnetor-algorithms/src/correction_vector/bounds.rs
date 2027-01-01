//! Bounds on the exact response, from the solution of one two-site block.

use ariadnetor_core::Scalar;
use ariadnetor_mps::{Mpo, Mps, TensorChain, braket, inner};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, Host};
use num_traits::One;

use super::quadratic_form;

/// Bounds on the exact response `F = ⟨b|((H − z)² + η²)⁻¹|b⟩`.
///
/// Any two states `X` and `Y` satisfy
///
/// ```text
/// 2 Re⟨b|X⟩ − ‖(H − z) X‖² − η² ‖X‖²  ≤  F  ≤  (‖b − (H − z) Y‖² + η² ‖Y‖²) / η².
/// ```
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
/// - rounding errors, which matter unless `ε max(z², ‖H‖²) / η²` is small, with
///   the machine epsilon `ε`. If they exceed the distance between the bounds,
///   `F` can lie outside, and `lower` can exceed `upper`.
#[derive(Debug, Clone, Copy)]
pub struct ResponseBounds<R> {
    /// Lower bound. It can be negative, although `F` is not.
    pub lower: R,
    /// Upper bound.
    pub upper: R,
    /// Real part of `⟨b|X⟩` for the `X` of the bounds. It lies between them,
    /// up to rounding errors, if the local solve is exact.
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
    /// enough compared with that of the MPS.
    #[default]
    Auto,
    /// Take the given route.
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
    /// Contract the MPO of `(H − z)²` with the state: `d² D⁴`.
    SquareMpo,
    /// Apply the MPO of `H − z` to the state: `d D² χ²`, as for
    /// [`CorrectionVectorResult::rel_imbalance`](super::CorrectionVectorResult::rel_imbalance).
    /// The rounding errors are usually smaller than with
    /// [`Self::SquareMpo`].
    ApplyMpo,
}

type DenseMps<T> = Mps<DenseStorage<T>, DenseLayout>;

/// The `X` and `Y` of [`ResponseBounds`].
pub(super) struct BlockStates<T: Scalar> {
    pub(super) x: DenseMps<T>,
    pub(super) y: DenseMps<T>,
}

impl<T: Scalar> BlockStates<T> {
    /// Put the block tensors `x` and `y`, of shape
    /// `[chi_l, d_i, d_{i+1}, chi_r]`, in the place of the sites
    /// `(site, site + 1)` of `chain`.
    pub(super) fn new(
        chain: &DenseMps<T>,
        site: usize,
        x: &DenseTensor<T>,
        y: &DenseTensor<T>,
    ) -> Self {
        let with_block = |block: &DenseTensor<T>| {
            let row_legs = &block.shape()[..2];
            let mut chain = chain.clone();
            *chain.site_mut(site) =
                DenseTensor::eye(row_legs.iter().product()).split_leg(0, row_legs);
            *chain.site_mut(site + 1) = block.fuse_legs(0..2);
            chain
        };
        Self {
            x: with_block(x),
            y: with_block(y),
        }
    }

    /// The route with fewer elements. Per site, the two store
    /// `w² / d²` and `w x / d²` elements for an MPO site of `w` and an MPS
    /// site of `x` elements.
    pub(super) fn smaller_route(
        &self,
        shifted_h: &Mpo<DenseStorage<T>, DenseLayout>,
    ) -> BoundsRoute {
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
    pub(super) fn bounds(
        &self,
        shifted_h: &Mpo<DenseStorage<T>, DenseLayout>,
        b: &DenseMps<T>,
        eta: T::Real,
        route: BoundsRoute,
    ) -> ResponseBounds<T::Real> {
        let backend = Host::shared();
        let backend = backend.as_ref();
        let eta_sq = eta * eta;
        let two = T::Real::one() + T::Real::one();
        let overlap = |bra, ket| inner::<T, _, _, _>(backend, bra, ket).re();
        // `‖(H − z) v‖² + η² ‖v‖²` for both states
        let [form_x, form_y] = match route {
            BoundsRoute::SquareMpo => {
                let shifted_h_sq = shifted_h.product(backend, shifted_h);
                [&self.x, &self.y].map(|v| {
                    braket::<T, _, _, _>(backend, v, &shifted_h_sq, v).re() + eta_sq * overlap(v, v)
                })
            }
            BoundsRoute::ApplyMpo => [&self.x, &self.y].map(|v| quadratic_form(shifted_h, v, eta)),
        };
        let block_overlap = overlap(b, &self.x);
        let cross = braket::<T, _, _, _>(backend, b, shifted_h, &self.y).re();
        ResponseBounds {
            lower: two * block_overlap - form_x,
            upper: (overlap(b, b) - two * cross + form_y) / eta_sq,
            block_overlap,
            route,
        }
    }
}
