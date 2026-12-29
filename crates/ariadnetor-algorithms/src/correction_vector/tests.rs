use ariadnetor_mps::braket;

use super::*;
use crate::test_fixtures::dense_fixtures::{
    NO_TRUNC, heisenberg_mpo_f64, product_state_mps, random_mps_unknown_f64,
};
use crate::test_fixtures::{envs_at, other_order};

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

/// Matrix elements of `a − z b` between random states, with the sites of `b`
/// in the other memory order.
#[test]
fn subtract_scaled_is_linear_in_the_operators() {
    let backend = Host::shared();
    for n in [2, 3, 5] {
        let (a, b) = (heisenberg_mpo_f64(n, 0.25), heisenberg_mpo_f64(n, -0.7));
        let flipped = b
            .sites()
            .iter()
            .map(|s| s.reordered(other_order(s.order())));
        let difference = subtract_scaled(&a, &Mpo::from_sites(flipped.collect()), 1.7);
        let (bra, ket) = (
            random_mps_unknown_f64(n, 2, 3, 80),
            random_mps_unknown_f64(n, 2, 3, 81),
        );
        let element = |op: &Mpo<_, _>| -> f64 { braket(backend.as_ref(), &bra, op, &ket) };
        let expected = element(&a) - 1.7 * element(&b);
        assert!(expected.abs() > 1e-6, "n = {n}: {expected}");
        assert!((element(&difference) - expected).abs() < 1e-12, "n = {n}");
    }
}
