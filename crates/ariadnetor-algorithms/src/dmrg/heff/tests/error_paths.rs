//! Error-path coverage for the crate-internal `dmrg_2site_step`. Kept
//! in its own module from `step.rs` to stay under the per-test-file
//! line cap.

use crate::dmrg::heff::dmrg_2site_step;
use crate::dmrg::{DmrgHeffError, LocalEigensolverParams};
use crate::krylov::LanczosParams;
use crate::test_fixtures::dense_fixtures::{NO_TRUNC, product_state_mps};
use crate::test_fixtures::envs_at;
use ariadnetor_linalg::{LinalgError, TruncSvdParams};
use ariadnetor_mps::{BraketEnvs, Mpo};

#[test]
fn heff_error_paths() {
    let n = 4;
    let d = 2;
    let mps = product_state_mps(n, d);
    let mpo = Mpo::identity(&vec![d; n]);
    let envs = BraketEnvs::build(&mps, &mpo, &mps).expect("build");
    let eigensolver = LocalEigensolverParams::Lanczos(LanczosParams::default());
    let trunc = NO_TRUNC;

    // site + 1 == n → boundary, invalid for two-site.
    let bad = dmrg_2site_step(&envs, &mps, &mpo, n - 1, &eigensolver, &trunc);
    assert!(
        matches!(bad, Err(DmrgHeffError::InvalidSite { site, n_sites })
        if site == n - 1 && n_sites == n)
    );

    // Stale right env: advancing to site 2 invalidates right[2].
    let envs = envs_at(&mps, &mpo, &mps, 2);
    let stale = dmrg_2site_step(&envs, &mps, &mpo, 0, &eigensolver, &trunc);
    assert!(
        matches!(
            stale,
            Err(DmrgHeffError::StaleEnv {
                side: "right",
                index: 2
            })
        ),
        "got {:?}",
        stale
    );

    // LengthMismatch.
    let mps_4 = product_state_mps(n, d);
    let envs_4 = BraketEnvs::build(&mps_4, &Mpo::identity(&vec![d; n]), &mps_4).expect("build");
    let mps_3 = product_state_mps(3, d);
    let mpo_3 = Mpo::identity(&[d; 3]);
    let mismatch = dmrg_2site_step(&envs_4, &mps_3, &mpo_3, 0, &eigensolver, &trunc);
    assert!(
        matches!(
            mismatch,
            Err(DmrgHeffError::LengthMismatch {
                mps: 3,
                mpo: 3,
                envs: 4
            })
        ),
        "got {:?}",
        mismatch
    );

    // ShapeMismatch: feed in an MPO whose physical dim differs from
    // the MPS the envs were built against.
    let mps_d2 = product_state_mps(n, 2);
    let mpo_d2 = Mpo::identity(&vec![2; n]);
    let envs_d2 = BraketEnvs::build(&mps_d2, &mpo_d2, &mps_d2).expect("build envs(d=2)");
    let mpo_d3 = Mpo::identity(&vec![3; n]);
    let bad_shape = dmrg_2site_step(&envs_d2, &mps_d2, &mpo_d3, 0, &eigensolver, &trunc);
    assert!(
        matches!(bad_shape, Err(DmrgHeffError::ShapeMismatch { site: 0, .. })),
        "got {:?}",
        bad_shape
    );

    // InvalidSite: site = usize::MAX must not overflow the +1 check.
    let overflow = dmrg_2site_step(&envs, &mps, &mpo, usize::MAX, &eigensolver, &trunc);
    assert!(
        matches!(
            overflow,
            Err(DmrgHeffError::InvalidSite { site, n_sites })
                if site == usize::MAX && n_sites == n
        ),
        "got {:?}",
        overflow
    );

    // InvalidEigensolverParams: max_iter = 0 / NaN / negative tol all
    // assert inside lanczos_smallest. The standard path must catch
    // them at entry instead of panicking, and before it looks at the
    // operator's inputs: site n - 1 has no right neighbor.
    for (max_iter, tol, site) in [
        (0, 1e-10, 0),
        (200, f64::NAN, 0),
        (200, -1.0, 0),
        (0, 1e-10, n - 1),
    ] {
        let params = LocalEigensolverParams::Lanczos(LanczosParams {
            max_iter,
            tol,
            seed: None,
        });
        let bad_params = dmrg_2site_step(&envs, &mps, &mpo, site, &params, &trunc);
        assert!(
            matches!(
                bad_params,
                Err(DmrgHeffError::InvalidEigensolverParams { .. })
            ),
            "max_iter {max_iter}, tol {tol}, site {site}: got {bad_params:?}"
        );
    }

    // TruncSvd: trunc_svd rejects `chi_max = Some(0)`, and the step
    // forwards its error unchanged.
    let envs_fresh = BraketEnvs::build(&mps, &mpo, &mps).expect("fresh build");
    let bad_trunc = TruncSvdParams {
        chi_max: Some(0),
        ..NO_TRUNC
    };
    let bad_svd = dmrg_2site_step(&envs_fresh, &mps, &mpo, 0, &eigensolver, &bad_trunc);
    assert!(
        matches!(
            &bad_svd,
            Err(DmrgHeffError::TruncSvd(LinalgError::InvalidArgument(msg)))
                if msg.contains("chi_max")
        ),
        "got {:?}",
        bad_svd
    );
}
