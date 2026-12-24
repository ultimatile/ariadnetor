use super::TwoSiteHeffError;
use crate::test_fixtures::envs_at;
use ariadnetor_core::Scalar;
use ariadnetor_mps::{BraketEnvOps, BraketEnvs, Mpo, Mps, TensorChain};
use ariadnetor_tensor::{Storage, StorageFor, TensorLayout};

mod block_sparse;
mod dense;

/// Left site of the block under test, inside the chain so that both
/// environments are contractions rather than boundaries.
const SITE: usize = 1;

fn shape(field: &'static str, expected: usize, actual: usize) -> TwoSiteHeffError {
    TwoSiteHeffError::ShapeMismatch {
        site: SITE,
        field,
        expected,
        actual,
    }
}

/// `mps` and `mpo` must be a valid four-site chain.
fn assert_rejects_bad_lengths_sites_and_stale_envs<T, St, L>(
    mps: &Mps<St, L>,
    mpo: &Mpo<St, L>,
    error_at: impl Fn(&BraketEnvs<St, L>, &Mps<St, L>, &Mpo<St, L>, usize) -> TwoSiteHeffError,
) where
    T: Scalar,
    St: Storage + StorageFor<L> + Clone,
    L: TensorLayout + Clone,
    BraketEnvs<St, L>: BraketEnvOps<T, Storage = St, Layout = L>,
{
    let envs = envs_at(mps, mpo, mps, SITE);
    let short_mps = Mps::from_sites(mps.sites()[..3].to_vec());
    let short_mpo = Mpo::from_sites(mpo.sites()[..2].to_vec());
    assert_eq!(
        error_at(&envs, &short_mps, mpo, SITE),
        TwoSiteHeffError::LengthMismatch {
            mps: 3,
            mpo: 4,
            envs: 4
        }
    );
    assert_eq!(
        error_at(&envs, mps, &short_mpo, SITE),
        TwoSiteHeffError::LengthMismatch {
            mps: 4,
            mpo: 2,
            envs: 4
        }
    );
    for site in [3, usize::MAX] {
        assert_eq!(
            error_at(&envs, mps, mpo, site),
            TwoSiteHeffError::InvalidSite { site, n_sites: 4 }
        );
    }
    assert_eq!(
        error_at(&envs, mps, mpo, 2),
        TwoSiteHeffError::StaleEnv {
            side: "left",
            index: 2
        }
    );
    assert_eq!(
        error_at(&envs_at(mps, mpo, mps, 3), mps, mpo, SITE),
        TwoSiteHeffError::StaleEnv {
            side: "right",
            index: 3
        }
    );
}
