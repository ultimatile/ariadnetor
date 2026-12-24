//! Error type of the 2-site effective Hamiltonian constructors.

/// Why a 2-site effective Hamiltonian could not be built from the given
/// environments, MPS, MPO and site.
///
/// `QnMismatch` and `OrderMismatch` come from the BlockSparse operator
/// only. The type implements neither `Display` nor `Error`: each
/// algorithm that builds an operator converts it into a variant of its
/// own public error, which holds the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TwoSiteHeffError {
    /// The MPS and MPO lengths disagree with each other or with the
    /// environments.
    LengthMismatch { mps: usize, mpo: usize, envs: usize },
    /// `site` is not the left site of a two-site block of the chain.
    InvalidSite { site: usize, n_sites: usize },
    /// The environment slot the block needs is `None`.
    StaleEnv { side: &'static str, index: usize },
    /// A tensor has the wrong rank, or an extent is zero or disagrees
    /// with the surrounding tensors. `field` names the failed constraint.
    ShapeMismatch {
        site: usize,
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Directions, sectors or fluxes disagree, or no sector tuple of the
    /// two-site legs reaches the combined flux of the two MPS sites
    /// (`field = "psi_template"`).
    QnMismatch {
        site: usize,
        field: &'static str,
        detail: String,
    },
    /// A contracted operand's layout order is not the host substrate's
    /// preferred order.
    OrderMismatch {
        operand: &'static str,
        detail: String,
    },
}
