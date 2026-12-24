//! Shared error type for the 2-site DMRG step entry points.
//!
//! Lives in its own module rather than alongside `dmrg_2site_step`
//! because the same error type is also produced by
//! `dmrg_2site_step_block_sparse` (BlockSparse path).

use ariadnetor_linalg::LinalgError;

#[cfg(feature = "arpack")]
use crate::krylov::ArpackError;
use crate::two_site_heff::TwoSiteHeffError;

/// Errors raised by the 2-site DMRG step entry points
/// (`dmrg_2site_step` for the Dense path, and
/// `dmrg_2site_step_block_sparse` for the
/// BlockSparse / U(1) path; both crate-internal). Most variants are
/// produced by both; [`DmrgHeffError::QnMismatch`] and
/// [`DmrgHeffError::OrderMismatch`] are BlockSparse-specific and only
/// surface from the BlockSparse entry point.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DmrgHeffError {
    /// `site + 1` was not a valid two-site index for the chain.
    #[error("two-site index {site} (with {site}+1) out of range for chain of length {n_sites}")]
    InvalidSite {
        /// The requested left site of the two-site block.
        site: usize,
        /// Chain length the index was checked against.
        n_sites: usize,
    },
    /// The env slot required for the two-site step (`left(site)` for
    /// the left side, `right(site + 2)` for the right side) was
    /// `None`. Indicates the caller has not built / advanced the
    /// envs into a state where this `site` can be optimized.
    #[error(
        "{side} env at index {index} is stale (None); build / advance envs into the right \
         state before stepping"
    )]
    StaleEnv {
        /// Which side's env is stale (`"left"` / `"right"`).
        side: &'static str,
        /// Index of the stale (`None`) env slot.
        index: usize,
    },
    /// MPS and MPO chain lengths disagree, or disagree with the
    /// envs the function was given.
    #[error("chain length mismatch: mps = {mps}, mpo = {mpo}, envs = {envs}")]
    LengthMismatch {
        /// Site count reported by the MPS.
        mps: usize,
        /// Site count reported by the MPO.
        mpo: usize,
        /// Site count reported by the environments.
        envs: usize,
    },
    /// The selected eigensolver's params (Lanczos or, behind the
    /// `arpack` feature, ARPACK) violated their preconditions.
    /// Surfaced here so callers see a fallible `Result` instead of
    /// the underlying solver panic / upstream error.
    #[error("invalid local-eigensolver params: {detail}")]
    InvalidEigensolverParams {
        /// Human-readable description of the violated precondition.
        detail: &'static str,
    },
    /// One of the inputs to the 2-site step has the wrong rank, or a
    /// bond / physical dimension that is zero or does not match the
    /// surrounding tensors. Surfaced *before* the matvec runs so
    /// the operator's `.expect` calls can stay infallible. `field`
    /// names the constraint that failed (e.g.,
    /// `"left.bot_ket vs MPS[i].left_bond"`).
    #[error("shape mismatch at site {site}, {field}: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// Left site of the two-site block being stepped.
        site: usize,
        /// Names the constraint that failed.
        field: &'static str,
        /// Rank or extent the constraint asks for; for a dimension that
        /// must not be zero, 1.
        expected: usize,
        /// Rank or extent actually found.
        actual: usize,
    },
    /// A QNIndex / Direction / sector / flux compatibility check on a
    /// BlockSparse 2-site step's inputs failed, or no sector tuple of
    /// the two-site legs reaches the combined flux of the two MPS
    /// sites, so the psi template has no block
    /// (`field = "psi_template"`). Returned by
    /// `dmrg_2site_step_block_sparse` before the local eigensolver
    /// runs.
    #[error("QN mismatch at site {site}, {field}: {detail}")]
    QnMismatch {
        /// Left site of the two-site block being stepped.
        site: usize,
        /// Names the failed check, such as a leg pair or
        /// `"psi_template"`.
        field: &'static str,
        /// Human-readable summary of the QN data behind the mismatch.
        detail: String,
    },
    /// The layout `MemoryOrder` of one of the BlockSparse 2-site
    /// step's four contracted operands diverged from the host
    /// substrate's `preferred_order()`. Surfaced by the constructor of
    /// the effective Hamiltonian, before any contraction runs, so the
    /// matvec's `.expect` calls cannot fire on a mixed-order operand
    /// set. `operand` names which of the four contracted operands
    /// (`"left_env"`, `"w_i"`, `"w_ip1"`, `"right_env"`) carried a
    /// non-matching layout order, and `detail` carries a human-readable
    /// summary of the offending vs expected layout order. The MPS sites
    /// only supply the legs and flux of the two-site tensor, which is
    /// built in host order, so their own order is not checked. `detail`
    /// holds a rendered `MemoryOrder` to keep that layout type off the
    /// public error surface (it is workspace-internal).
    #[error("BlockSparse heff operand `{operand}` has layout order mismatch: {detail}")]
    OrderMismatch {
        /// Which of the four contracted operands (`"left_env"`, `"w_i"`,
        /// `"w_ip1"`, `"right_env"`) carried a non-matching layout order.
        operand: &'static str,
        /// Human-readable summary of the offending vs expected layout order.
        detail: String,
    },
    /// The truncated SVD that splits the optimized two-site block
    /// failed. Carries that `trunc_svd` error unchanged.
    #[error("truncated SVD failure during two-site DMRG step")]
    TruncSvd(#[source] LinalgError),
    /// The native Lanczos local eigensolver produced a non-finite
    /// result (NaN/Inf eigenpair). Forwarded without information loss
    /// from [`crate::krylov::LanczosError`]. Always present, since
    /// Lanczos is the default eigensolver and is not feature-gated.
    #[error("Lanczos failure during two-site DMRG step")]
    Lanczos(#[from] crate::krylov::LanczosError),
    /// The ARPACK-backed local eigensolver returned an upstream
    /// error (parameter validation, ARPACK info codes, max-iter
    /// without convergence, …). Forwarded without information loss
    /// from [`crate::krylov::ArpackError`]. Only present when the
    /// `arpack` feature is enabled.
    #[cfg(feature = "arpack")]
    #[error("ARPACK failure during two-site DMRG step")]
    Arpack(#[from] ArpackError),
}

impl From<TwoSiteHeffError> for DmrgHeffError {
    fn from(err: TwoSiteHeffError) -> Self {
        match err {
            TwoSiteHeffError::LengthMismatch { mps, mpo, envs } => {
                Self::LengthMismatch { mps, mpo, envs }
            }
            TwoSiteHeffError::InvalidSite { site, n_sites } => Self::InvalidSite { site, n_sites },
            TwoSiteHeffError::StaleEnv { side, index } => Self::StaleEnv { side, index },
            TwoSiteHeffError::ShapeMismatch {
                site,
                field,
                expected,
                actual,
            } => Self::ShapeMismatch {
                site,
                field,
                expected,
                actual,
            },
            TwoSiteHeffError::QnMismatch {
                site,
                field,
                detail,
            } => Self::QnMismatch {
                site,
                field,
                detail,
            },
            TwoSiteHeffError::OrderMismatch { operand, detail } => {
                Self::OrderMismatch { operand, detail }
            }
        }
    }
}

#[cfg(test)]
mod tests;
