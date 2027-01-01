use ariadnetor_tensor::DenseTensor;

use super::*;
use crate::test_fixtures::dense_fixtures::{
    NO_TRUNC, heisenberg_mpo_f64, product_state_mps, random_mps_unknown_f64,
};
use crate::test_fixtures::envs_at;

type DenseMps = Mps<DenseStorage<f64>, DenseLayout>;

fn params() -> CorrectionVectorParams {
    CorrectionVectorParams {
        max_sweeps: 1,
        overlap_tol: 0.0,
        h_target_weight: 0.25,
        cg: CgParams::default(),
        trunc: NO_TRUNC,
    }
}

/// A sweeper on a chain of spins at `z = 0` and `η = 1`, with the left
/// environments advanced to `site`.
fn sweeper_at<'a>(
    site: usize,
    x: DenseMps,
    mpo: &'a Mpo<DenseStorage<f64>, DenseLayout>,
    b: &'a DenseMps,
    params: &'a CorrectionVectorParams,
) -> Sweeper<'a, f64> {
    let identity = Mpo::identity(&vec![2; x.len()]);
    Sweeper {
        h_envs: envs_at::<f64, _, _>(&x, mpo, &x, site),
        b_envs: envs_at::<f64, _, _>(&x, &identity, b, site),
        identity,
        middle_block: None,
        x,
        mpo,
        b,
        constants: Constants::new(0.0, 1.0, params).expect("valid"),
        params,
    }
}

#[test]
fn the_target_weight_enters_as_its_square_root() {
    let constants = Constants::<f64>::new(0.0, 1.0, &params()).expect("valid");
    assert_eq!(constants.h_amplitude, 0.5);
}

/// The states differ at site 0, outside the block at site 1.
#[test]
fn a_failing_step_reports_its_position() {
    let x = product_state_mps(3, 2);
    let mut b = x.clone();
    let mut down = DenseTensor::zeros(vec![1, 2, 1]);
    down.set([0, 1, 0], 1.0);
    *b.site_mut(0) = down;
    let mpo = heisenberg_mpo_f64(3, 0.25);
    let params = params();
    let err = sweeper_at(1, x, &mpo, &b, &params)
        .step(5, SweepDirection::RightToLeft, 1)
        .expect_err("b projects to zero");
    assert!(
        matches!(
            err,
            CorrectionVectorError::ZeroProjection {
                sweep: 5,
                direction: SweepDirection::RightToLeft,
                site: 1
            }
        ),
        "{err:?}"
    );
}

/// The right-to-left pass has already replaced the sites to the right of the
/// middle block when it gets there, and does not touch them again.
#[test]
fn every_sweep_stores_the_middle_block_of_its_way_back() {
    let (n, middle) = (6, 2);
    let mpo = heisenberg_mpo_f64(n, 0.25);
    let b = random_mps_unknown_f64(n, 2, 3, 80);
    let mut x = random_mps_unknown_f64(n, 2, 3, 81);
    x.canonicalize(Host::shared().as_ref(), 0);
    let params = CorrectionVectorParams {
        trunc: TruncSvdParams {
            chi_max: Some(3),
            ..NO_TRUNC
        },
        ..params()
    };
    let mut sweeper = sweeper_at(0, x, &mpo, &b, &params);
    for sweep in 0..3 {
        let before = sweeper.x.clone();
        sweeper.sweep(sweep).expect("sweep");
        let block = sweeper.middle_block.as_ref().expect("stored");
        // Only the bond inside the block exceeds the cap of 3.
        for state in [&block.x, &block.y] {
            assert_eq!(state.bond_dim(middle), 6);
        }
        for site in middle + 2..n {
            let after = sweeper.x.site(site).data_slice();
            assert_ne!(before.site(site).data_slice(), after);
            for state in [&block.x, &block.y] {
                assert_eq!(state.site(site).data_slice(), after);
            }
        }
    }
}
