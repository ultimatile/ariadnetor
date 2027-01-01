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
        bounds: BoundsEvaluation::Auto,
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

/// `H b = 3/4 b`, so for `X` and `Y` along `b` both bounds equal the exact
/// response `1 / (9/16 + 1)`, whatever the factors. The squares of the extreme
/// factors leave the range of `f64`.
#[test]
fn the_scale_of_the_states_does_not_change_the_bounds() {
    let mpo = heisenberg_mpo_f64(4, 0.25);
    let b = product_state_mps(4, 2);
    for (scale, lower, upper) in [
        (1.0, 0.64, 0.64),
        (-3.0, 0.64, 0.64),
        (1e-200, 0.64, 0.64),
        (1e200, 0.64, 0.64),
        (0.0, 0.0, 1.0),
    ] {
        let [x, y] = [scale, 2.0 * scale].map(|factor| {
            let mut block = DenseTensor::zeros(vec![1, 2, 2, 1]);
            block.set([0, 0, 0, 0], factor);
            block
        });
        let states = BlockStates::new(&b, 1, &x, &y);
        for route in [BoundsRoute::SquareMpo, BoundsRoute::ApplyMpo] {
            let bounds = states.bounds(&mpo, &b, 1.0, route);
            assert!(
                (bounds.lower - lower).abs() < 1e-14 && (bounds.upper - upper).abs() < 1e-14,
                "scale = {scale:e}: {bounds:?}"
            );
            assert_eq!(bounds.block_overlap, scale);
        }
    }
}

/// Away from the ends and the block, the squared MPO of bond dimension 5 has `2² · 5⁴ = 2500`
/// elements per site, and the applied one `2 · 5² χ² = 50 χ²`.
#[test]
fn the_automatic_route_stores_fewer_elements() {
    let (n, middle) = (12, 5);
    let mpo = heisenberg_mpo_f64(n, 0.25);
    for (chi, route) in [(4, BoundsRoute::ApplyMpo), (12, BoundsRoute::SquareMpo)] {
        let x = random_mps_unknown_f64(n, 2, chi, 82);
        let block = DenseTensor::zeros(vec![chi, 2, 2, chi]);
        let states = BlockStates::new(&x, middle, &block, &block);
        assert_eq!(states.smaller_route(&mpo), route, "chi = {chi}");
    }
}
