//! 2-site DMRG local update: build the effective Hamiltonian operator of
//! the two-site block ([`crate::two_site_heff`], which also states the
//! axis convention), drive the selected local eigensolver (Lanczos by
//! default, ARPACK behind the `arpack` feature) to the smallest
//! eigenpair, and split the optimized two-site block back into a
//! left-canonical / right-canonical pair via truncated SVD.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{TruncSvdParams, trunc_svd};
use ariadnetor_mps::{BraketEnvs, Mpo, Mps};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, Host};

#[cfg(feature = "arpack")]
use crate::krylov::arpack_smallest;
use crate::krylov::lanczos_smallest;
use crate::two_site_heff::EffectiveHamiltonian2Site;

use super::heff_error::DmrgHeffError;
use super::solver::{DmrgScalar, LocalEigensolverParams, check_step_eigensolver_params};

/// Result of a single 2-site DMRG step.
#[derive(Debug, Clone)]
pub struct TwoSiteStepResult<T: Scalar> {
    /// Local-block variational minimum (smallest `H_eff` eigenvalue).
    pub eigenvalue: T::Real,
    /// Local-eigensolver true residual `‖H v − λ v‖₂`.
    pub residual: T::Real,
    /// Number of local-eigensolver iterations.
    pub iters: usize,
    /// Whether the local eigensolver reported convergence (Lanczos by
    /// its absolute true-residual test, ARPACK by its relative-tol
    /// stopping criterion).
    pub converged: bool,
    /// Left singular vectors, shape `[chi_l, d_i, chi_new]`.
    pub u: DenseTensor<T>,
    /// Singular values, shape `[chi_new]`, descending.
    pub s: DenseTensor<T::Real>,
    /// Right singular vectors, shape `[chi_new, d_{i+1}, chi_r]`.
    pub vt: DenseTensor<T>,
    /// Frobenius norm of the discarded singular values.
    pub trunc_err: T::Real,
}

/// Run a single 2-site DMRG step at sites `(site, site+1)`.
pub(crate) fn dmrg_2site_step<T>(
    envs: &BraketEnvs<DenseStorage<T>, DenseLayout>,
    mps: &Mps<DenseStorage<T>, DenseLayout>,
    mpo: &Mpo<DenseStorage<T>, DenseLayout>,
    site: usize,
    eigensolver: &LocalEigensolverParams,
    trunc: &TruncSvdParams,
) -> Result<TwoSiteStepResult<T>, DmrgHeffError>
where
    T: DmrgScalar,
    T::Real: Scalar<Real = T::Real>,
{
    check_step_eigensolver_params::<T>(eigensolver)?;
    let heff = EffectiveHamiltonian2Site::new(envs, mps, mpo, site)?;

    let dim = heff.dim();
    // Lanczos/ARPACK return a host-resident `DenseTensor<T>`; it feeds
    // straight into the truncated SVD with no backend relabel.
    let (eigenvalue, eigenvector, iters, converged, residual) = match eigensolver {
        LocalEigensolverParams::Lanczos(p) => {
            let lan = lanczos_smallest::<T, _>(&heff, dim, p)?;
            (
                lan.eigenvalue,
                lan.eigenvector,
                lan.iters,
                lan.converged,
                lan.residual,
            )
        }
        #[cfg(feature = "arpack")]
        LocalEigensolverParams::Arpack(p) => {
            let res = arpack_smallest::<T, _>(&heff, dim, p)?;
            (
                res.eigenvalue,
                res.eigenvector,
                res.iters,
                true,
                res.residual,
            )
        }
    };

    let psi_4d = heff.two_site_tensor(&eigenvector);
    let (u_2d, s, vt_2d, trunc_err) =
        trunc_svd(Host::shared().as_ref(), &psi_4d, 2, trunc).map_err(DmrgHeffError::TruncSvd)?;

    let chi_new = u_2d.shape()[1];
    debug_assert_eq!(vt_2d.shape()[0], chi_new, "U/Vt new bond dim agreement");

    // Split the SVD factors' fused legs back into site shape:
    // U (chi_l*d_i, chi_new) -> (chi_l, d_i, chi_new),
    // Vt (chi_new, d_ip1*chi_r) -> (chi_new, d_ip1, chi_r).
    let block_shape = psi_4d.shape();
    let u = u_2d.split_leg(0, &block_shape[..2]);
    let vt = vt_2d.split_leg(1, &block_shape[2..]);

    Ok(TwoSiteStepResult {
        eigenvalue,
        residual,
        iters,
        converged,
        u,
        s,
        vt,
        trunc_err,
    })
}

#[cfg(test)]
mod tests;
