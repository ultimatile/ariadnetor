use ariadnetor_tensor::DenseTensor;

use super::*;
use crate::test_fixtures::dense_fixtures::{NO_TRUNC, heisenberg_mpo_f64, product_state_mps};
use crate::test_fixtures::envs_at;

fn params() -> CorrectionVectorParams {
    CorrectionVectorParams {
        max_sweeps: 1,
        overlap_tol: 0.0,
        h_target_weight: 0.25,
        cg: CgParams::default(),
        trunc: NO_TRUNC,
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
    let identity = Mpo::identity(&[2; 3]);
    let params = params();
    let mut sweeper = Sweeper {
        h_envs: envs_at::<f64, _, _>(&x, &mpo, &x, 1),
        b_envs: envs_at::<f64, _, _>(&x, &identity, &b, 1),
        identity,
        x,
        mpo: &mpo,
        b: &b,
        constants: Constants::new(0.0, 1.0, &params).expect("valid"),
        params: &params,
    };
    let err = sweeper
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
