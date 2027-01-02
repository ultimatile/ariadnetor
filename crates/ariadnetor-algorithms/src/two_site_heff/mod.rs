//! The effective Hamiltonian of a two-site block, `H_eff`, built from
//! `(left(i), W[i], W[i+1], right(i+2))` and applied to flat vectors
//! through [`LinearOp`], so that a Krylov
//! solver can drive it without materializing it as a dense matrix.
//!
//! The constructors check that the contracted tensors' shapes and
//! sectors fit each other and the block's legs, so an operator that
//! exists can be applied. They look at no tensor values, which leaves two
//! requirements to the caller:
//!
//! - The environments belong to the chain: `left(i)` is the contraction
//!   of the current sites `0..i` and `right(i + 2)` that of the current
//!   sites `i + 2..n`, with the given MPS as both bra and ket.
//! - The MPO is Hermitian, which makes `H_eff` Hermitian as `LinearOp`
//!   requires.
//!
//! Axis convention (consistent with [`BraketEnvs`] and the
//! `ariadnetor_mps::inner` braket family):
//!
//! - Env tensor `(top-bra-bond, W-bond, bot-ket-bond)` with bra = ket.
//! - MPO site tensor `[W_l, d_ket, d_bra, W_r]`. Axis 1 is the ket
//!   physical leg (pairs with the input MPS); axis 2 is the bra
//!   physical leg (pairs with the conjugated MPS).
//! - 2-site block `psi[chi_l, d_i, d_{i+1}, chi_r]` with the two
//!   physical legs occupying the inner axes.

use ariadnetor_core::Scalar;
use ariadnetor_mps::{BraketEnvs, Mpo, Mps, TensorChain};
use ariadnetor_tensor::{DenseTensor, Storage, StorageFor, Tensor, TensorLayout};

use crate::krylov::LinearOp;

mod block_sparse;
mod dense;
mod error;

pub(crate) use block_sparse::EffectiveHamiltonian2SiteBlockSparse;
pub(crate) use dense::EffectiveHamiltonian2Site;
pub(crate) use error::TwoSiteHeffError;

/// The effective Hamiltonian of a two-site block, with the conversion between
/// the flat vectors it acts on and the two-site tensors
/// `[chi_l, d_i, d_{i+1}, chi_r]` of the block.
pub(crate) trait TwoSiteHeff<T: Scalar>: LinearOp<T> {
    /// Layout of the two-site tensors.
    type Layout: TensorLayout;
    /// Storage of the two-site tensors.
    type Storage: Storage + StorageFor<Self::Layout>;

    /// Read a flat vector as a two-site tensor.
    ///
    /// # Panics
    ///
    /// Panics if `v` does not have the length the operator acts on.
    fn two_site_tensor(&self, v: &DenseTensor<T>) -> Tensor<Self::Storage, Self::Layout>;

    /// The inverse of [`Self::two_site_tensor`].
    ///
    /// # Panics
    ///
    /// Panics if the legs or the flux of `psi` are not those of the block.
    fn flat_vector(&self, psi: &Tensor<Self::Storage, Self::Layout>) -> DenseTensor<T>;
}

/// The tensors a two-site block is built from: the operator contracts
/// the environments and MPO sites, and reads the block's legs off the
/// MPS sites.
struct TwoSiteOperands<'op, 'mps, St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    left: &'op Tensor<St, L>,
    w_i: &'op Tensor<St, L>,
    w_ip1: &'op Tensor<St, L>,
    right: &'op Tensor<St, L>,
    mps_i: &'mps Tensor<St, L>,
    mps_ip1: &'mps Tensor<St, L>,
}

impl<'op, 'mps, St, L> TwoSiteOperands<'op, 'mps, St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    fn locate(
        envs: &'op BraketEnvs<St, L>,
        mps: &'mps Mps<St, L>,
        mpo: &'op Mpo<St, L>,
        site: usize,
    ) -> Result<Self, TwoSiteHeffError> {
        let n_sites = envs.n_sites();
        if mps.len() != n_sites || mpo.len() != n_sites {
            return Err(TwoSiteHeffError::LengthMismatch {
                mps: mps.len(),
                mpo: mpo.len(),
                envs: n_sites,
            });
        }
        if site >= n_sites.saturating_sub(1) {
            return Err(TwoSiteHeffError::InvalidSite { site, n_sites });
        }

        let left = envs.left(site).ok_or(TwoSiteHeffError::StaleEnv {
            side: "left",
            index: site,
        })?;
        let right = envs.right(site + 2).ok_or(TwoSiteHeffError::StaleEnv {
            side: "right",
            index: site + 2,
        })?;
        let operands = Self {
            left,
            w_i: mpo.site(site),
            w_ip1: mpo.site(site + 1),
            right,
            mps_i: mps.site(site),
            mps_ip1: mps.site(site + 1),
        };

        check_eq(site, 3, operands.left.rank(), "left.rank")?;
        check_eq(site, 3, operands.right.rank(), "right.rank")?;
        check_eq(site, 4, operands.w_i.rank(), "W[i].rank")?;
        check_eq(site, 4, operands.w_ip1.rank(), "W[i+1].rank")?;
        check_eq(site, 3, operands.mps_i.rank(), "MPS[i].rank")?;
        check_eq(site, 3, operands.mps_ip1.rank(), "MPS[i+1].rank")?;
        Ok(operands)
    }
}

fn check_eq(
    site: usize,
    expected: usize,
    actual: usize,
    field: &'static str,
) -> Result<(), TwoSiteHeffError> {
    if actual == expected {
        Ok(())
    } else {
        Err(TwoSiteHeffError::ShapeMismatch {
            site,
            field,
            expected,
            actual,
        })
    }
}

fn check_nonempty(site: usize, actual: usize, field: &'static str) -> Result<(), TwoSiteHeffError> {
    if actual >= 1 {
        Ok(())
    } else {
        Err(TwoSiteHeffError::ShapeMismatch {
            site,
            field,
            expected: 1,
            actual,
        })
    }
}

#[cfg(test)]
mod tests;
