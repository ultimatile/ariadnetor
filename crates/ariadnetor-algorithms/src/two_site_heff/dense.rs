//! The Dense 2-site effective Hamiltonian.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::contract;
use ariadnetor_mps::{BraketEnvs, Mpo, Mps};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, Host};

use super::{TwoSiteHeffError, TwoSiteOperands, check_eq, check_nonempty};
use crate::krylov::LinearOp;

/// Effective Hamiltonian of the Dense two-site block at `(i, i+1)`.
///
/// The matvec's contractions run on the [`Host`] substrate, so the
/// operator carries no backend and obtains one from [`Host::shared`] per
/// `apply`.
#[derive(Debug, Clone)]
pub(crate) struct EffectiveHamiltonian2Site<'a, T: Scalar> {
    left: &'a DenseTensor<T>,
    w_i: &'a DenseTensor<T>,
    w_ip1: &'a DenseTensor<T>,
    right: &'a DenseTensor<T>,
    /// Shape of the two-site tensor, `[chi_l, d_i, d_{i+1}, chi_r]`.
    shape: [usize; 4],
}

impl<'a, T: Scalar> EffectiveHamiltonian2Site<'a, T> {
    /// Build the operator of the block at `(site, site + 1)`.
    ///
    /// The MPS only supplies the block's bond and physical dimensions;
    /// see the [module docs](super) for what the environments must hold.
    ///
    /// # Errors
    ///
    /// Every [`TwoSiteHeffError`] variant but `QnMismatch` and
    /// `OrderMismatch`, which are BlockSparse-specific.
    pub(crate) fn new(
        envs: &'a BraketEnvs<DenseStorage<T>, DenseLayout>,
        mps: &Mps<DenseStorage<T>, DenseLayout>,
        mpo: &'a Mpo<DenseStorage<T>, DenseLayout>,
        site: usize,
    ) -> Result<Self, TwoSiteHeffError> {
        let TwoSiteOperands {
            left,
            w_i,
            w_ip1,
            right,
            mps_i,
            mps_ip1,
        } = TwoSiteOperands::locate(envs, mps, mpo, site)?;

        let chi_l = left.shape()[0];
        let chi_r = right.shape()[0];
        let d_i = mps_i.shape()[1];
        let d_ip1 = mps_ip1.shape()[1];

        check_nonempty(site, chi_l, "chi_l (left bond)")?;
        check_nonempty(site, chi_r, "chi_r (right bond)")?;
        check_nonempty(site, d_i, "d_i (MPS[i] physical)")?;
        check_nonempty(site, d_ip1, "d_ip1 (MPS[i+1] physical)")?;
        check_nonempty(site, w_i.shape()[0], "W[i].W_l")?;
        check_nonempty(site, w_i.shape()[3], "W[i].W_r (= W_mid)")?;
        check_nonempty(site, w_ip1.shape()[3], "W[i+1].W_r")?;

        check_eq(
            site,
            left.shape()[2],
            mps_i.shape()[0],
            "left.bot_ket vs MPS[i].left_bond",
        )?;
        check_eq(
            site,
            left.shape()[2],
            chi_l,
            "left.bot_ket vs left.top_bra (bra=ket)",
        )?;
        check_eq(
            site,
            right.shape()[2],
            mps_ip1.shape()[2],
            "right.bot_ket vs MPS[i+1].right_bond",
        )?;
        check_eq(
            site,
            right.shape()[2],
            chi_r,
            "right.bot_ket vs right.top_bra (bra=ket)",
        )?;
        check_eq(
            site,
            left.shape()[1],
            w_i.shape()[0],
            "left.W_bond vs W[i].W_l",
        )?;
        check_eq(
            site,
            right.shape()[1],
            w_ip1.shape()[3],
            "right.W_bond vs W[i+1].W_r",
        )?;
        check_eq(
            site,
            w_i.shape()[3],
            w_ip1.shape()[0],
            "W[i].W_r vs W[i+1].W_l (W_mid)",
        )?;
        check_eq(site, w_i.shape()[1], d_i, "W[i].d_ket vs MPS[i].physical")?;
        check_eq(site, w_i.shape()[2], d_i, "W[i].d_bra vs MPS[i].physical")?;
        check_eq(
            site,
            w_ip1.shape()[1],
            d_ip1,
            "W[i+1].d_ket vs MPS[i+1].physical",
        )?;
        check_eq(
            site,
            w_ip1.shape()[2],
            d_ip1,
            "W[i+1].d_bra vs MPS[i+1].physical",
        )?;

        Ok(Self {
            left,
            w_i,
            w_ip1,
            right,
            shape: [chi_l, d_i, d_ip1, chi_r],
        })
    }

    /// Length of the flat vector the matvec consumes / produces.
    pub(crate) fn dim(&self) -> usize {
        self.shape.iter().product()
    }

    /// Read a flat vector of length [`Self::dim`] as the two-site tensor
    /// `[chi_l, d_i, d_{i+1}, chi_r]`.
    ///
    /// # Panics
    ///
    /// Panics if `v` does not have shape `[dim]`.
    pub(crate) fn two_site_tensor(&self, v: &DenseTensor<T>) -> DenseTensor<T> {
        assert_eq!(
            v.shape(),
            &[self.dim()],
            "Dense heff input must have shape [dim]"
        );
        v.reshape(self.shape.to_vec())
    }
}

impl<T: Scalar> LinearOp<T> for EffectiveHamiltonian2Site<'_, T> {
    fn apply(&self, v: &DenseTensor<T>) -> DenseTensor<T> {
        // The matvec runs on the host substrate; both the Krylov-side
        // input and the returned output are host-resident dense vectors,
        // so no backend relabel is needed — the contractions dispatch
        // directly through `Host`.
        let backend = Host::shared();
        let psi = self.two_site_tensor(v);

        let tmp1 = contract(backend.as_ref(), self.left, &psi, "abc,cijf->abijf")
            .expect("heff matvec step 1: shape pre-validated");
        let tmp2 = contract(backend.as_ref(), &tmp1, self.w_i, "abijf,bism->asmjf")
            .expect("heff matvec step 2: shape pre-validated");
        let tmp3 = contract(backend.as_ref(), &tmp2, self.w_ip1, "asmjf,mjtg->astgf")
            .expect("heff matvec step 3: shape pre-validated");
        let out = contract(backend.as_ref(), &tmp3, self.right, "astgf,hgf->asth")
            .expect("heff matvec step 4: shape pre-validated");

        out.reshape(vec![self.dim()])
    }
}
