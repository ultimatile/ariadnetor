use ariadnetor_linalg::LinalgError;
use ariadnetor_mps::BraketEnvError;

use crate::dmrg::SweepDirection;
use crate::krylov::CgError;
use crate::two_site_heff::TwoSiteHeffError;

/// Errors returned by [`correction_vector_2site`](super::correction_vector_2site).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CorrectionVectorError {
    /// The starting state has fewer than 2 sites.
    #[error("the correction-vector sweep requires at least 2 sites, got {n_sites}")]
    TooFewSites {
        /// The site count supplied.
        n_sites: usize,
    },
    /// The MPO, `b` and the starting state differ in length.
    #[error("chain length mismatch: mpo = {mpo}, b = {b}, x0 = {x0}")]
    LengthMismatch {
        /// Site count of the MPO.
        mpo: usize,
        /// Site count of `b`.
        b: usize,
        /// Site count of the starting state.
        x0: usize,
    },
    /// `z`, `eta` or a field of
    /// [`CorrectionVectorParams`](super::CorrectionVectorParams) failed
    /// validation.
    #[error("invalid correction-vector parameters: {detail}")]
    InvalidParams {
        /// Names the validation constraint that failed.
        detail: &'static str,
    },
    /// Contracting the environments failed, for example because the physical
    /// dimensions of the MPO and the starting state differ.
    #[error("contracting the environments failed")]
    Env(#[from] BraketEnvError),
    /// A site of the MPO or of `b` does not fit the starting state, or an MPO
    /// site its neighbors.
    #[error("shape mismatch at site {site}, {field}: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// Site of `b`, or left site of the two-site block.
        site: usize,
        /// Names the constraint that failed.
        field: &'static str,
        /// Rank or extent the constraint asks for.
        expected: usize,
        /// Rank or extent found.
        actual: usize,
    },
    /// `b` and the starting state of a block-sparse chain lie in different
    /// charge sectors, or hold the same charge in different places: one on an
    /// outer bond, the other in the flux of its sites.
    #[error("b and x0 differ in their outer bonds or total flux: b has {b}, x0 has {x0}")]
    ChargeMismatch {
        /// Outer bonds and total flux of `b`.
        b: String,
        /// Outer bonds and total flux of the starting state.
        x0: String,
    },
    /// A leg or a flux of a block-sparse chain does not fit: those of an MPO
    /// site or of an environment the block, or the physical leg of `b` that of
    /// the starting state.
    #[error("QN mismatch at site {site}, {field}: {detail}")]
    QnMismatch {
        /// Site of `b`, or left site of the two-site block.
        site: usize,
        /// Names the constraint that failed.
        field: &'static str,
        /// The legs, charges or fluxes found.
        detail: String,
    },
    /// An operand of a block-sparse two-site block is stored in another
    /// memory order than that of the host backend.
    #[error("the operand `{operand}` of a two-site block has the wrong memory order: {detail}")]
    OrderMismatch {
        /// Names the environment or MPO site.
        operand: &'static str,
        /// The memory order found and the one expected.
        detail: String,
    },
    /// Projecting `b` onto a two-site block failed.
    #[error("projecting b onto a two-site block failed")]
    Projection(#[source] LinalgError),
    /// The projection of `b` onto a two-site block is exactly zero, so the
    /// local solution is zero and the sweep cannot go on. Either `b` is
    /// zero, or the current state is orthogonal to it on the sites outside
    /// the block.
    #[error("the projection of b is zero at sweep {sweep}, {direction:?}, site {site}")]
    ZeroProjection {
        /// Index of the sweep.
        sweep: usize,
        /// Direction of the half-sweep.
        direction: SweepDirection,
        /// Left site of the two-site block.
        site: usize,
    },
    /// The conjugate-gradient solve of a two-site block failed.
    #[error("the local solve failed at sweep {sweep}, {direction:?}, site {site}")]
    LocalSolve {
        /// Index of the sweep.
        sweep: usize,
        /// Direction of the half-sweep.
        direction: SweepDirection,
        /// Left site of the two-site block.
        site: usize,
        /// The solver's error.
        #[source]
        source: CgError,
    },
    /// The truncated SVD that selects the new bond basis failed.
    #[error("the truncated SVD failed at sweep {sweep}, {direction:?}, site {site}")]
    TruncSvd {
        /// Index of the sweep.
        sweep: usize,
        /// Direction of the half-sweep.
        direction: SweepDirection,
        /// Left site of the two-site block.
        site: usize,
        /// The underlying decomposition error.
        #[source]
        source: LinalgError,
    },
}

impl From<TwoSiteHeffError> for CorrectionVectorError {
    fn from(err: TwoSiteHeffError) -> Self {
        match err {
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
            // The sweep checks the lengths, visits only blocks of the chain
            // and advances the environments ahead of each.
            TwoSiteHeffError::LengthMismatch { .. }
            | TwoSiteHeffError::InvalidSite { .. }
            | TwoSiteHeffError::StaleEnv { .. } => {
                unreachable!("the correction-vector sweep cannot cause {err:?}")
            }
        }
    }
}
