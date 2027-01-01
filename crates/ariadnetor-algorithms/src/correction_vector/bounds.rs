//! Bounds on the exact response, from the solution of one two-site block.

use ariadnetor_core::Scalar;
use ariadnetor_mps::{Mpo, Mps, TensorChain, braket, inner};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, Host};
use num_traits::One;

/// Bounds on the exact response `R = ⟨b|((H − z)² + η²)⁻¹|b⟩`.
///
/// Any two states `X` and `Y` satisfy
///
/// ```text
/// 2 Re⟨b|X⟩ − ‖(H − z) X‖² − η² ‖X‖²  ≤  R  ≤  (‖b − (H − z) Y‖² + η² ‖Y‖²) / η².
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
/// - rounding errors. Relative to `R`, these are of the order of
///   `ε max(z², ‖H‖²) / η²`, with the machine epsilon `ε`. If they exceed the
///   distance between the bounds, `R` can lie outside, and `lower` can exceed
///   `upper`.
#[derive(Debug, Clone, Copy)]
pub struct ResponseBounds<R> {
    /// Lower bound. It can be negative, although `R` is not.
    pub lower: R,
    /// Upper bound.
    pub upper: R,
    /// Real part of `⟨b|X⟩` for the `X` of the bounds. It lies between them,
    /// up to rounding errors, if the local solve is exact.
    ///
    /// [`CorrectionVectorResult::overlap`](super::CorrectionVectorResult::overlap)
    /// belongs to the truncated state instead and can lie outside the bounds.
    pub block_overlap: R,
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

    /// `shifted_h` is `H − z`.
    pub(super) fn bounds(
        &self,
        shifted_h: &Mpo<DenseStorage<T>, DenseLayout>,
        b: &DenseMps<T>,
        eta: T::Real,
    ) -> ResponseBounds<T::Real> {
        let backend = Host::shared();
        let backend = backend.as_ref();
        let eta_sq = eta * eta;
        let two = T::Real::one() + T::Real::one();
        let overlap = |bra, ket| inner::<T, _, _, _>(backend, bra, ket).re();
        // Squaring the MPO once is cheaper than applying it to both states.
        let shifted_h_sq = shifted_h.product(backend, shifted_h);
        // `‖(H − z) v‖² + η² ‖v‖²`
        let quadratic_form =
            |v| braket::<T, _, _, _>(backend, v, &shifted_h_sq, v).re() + eta_sq * overlap(v, v);
        let block_overlap = overlap(b, &self.x);
        let cross = braket::<T, _, _, _>(backend, b, shifted_h, &self.y).re();
        ResponseBounds {
            lower: two * block_overlap - quadratic_form(&self.x),
            upper: (overlap(b, b) - two * cross + quadratic_form(&self.y)) / eta_sq,
            block_overlap,
        }
    }
}
