/// Why a 2-site effective Hamiltonian could not be built from the given
/// environments, MPS, MPO and site.
///
/// The type implements neither `Display` nor `Error`: each algorithm that
/// builds an operator converts it into a variant of its own public error,
/// which holds the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TwoSiteHeffError {
    LengthMismatch {
        mps: usize,
        mpo: usize,
        envs: usize,
    },
    InvalidSite {
        site: usize,
        n_sites: usize,
    },
    StaleEnv {
        side: &'static str,
        index: usize,
    },
    ShapeMismatch {
        site: usize,
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    QnMismatch {
        site: usize,
        field: &'static str,
        detail: String,
    },
    OrderMismatch {
        operand: &'static str,
        detail: String,
    },
}
