use ariadnetor_tensor::test_fixtures::{densify_bsp, random_mps_sites, u1_sectors as u1};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, Tensor, U1Sector};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use super::local::block_sparse;
use super::*;
use crate::test_fixtures::dense_fixtures::{
    NO_TRUNC, build_mpo_site_f64, distance, heisenberg_mpo_f64, op_sm, op_sp, product_state_mps,
    random_mps_unknown_f64,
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
) -> Sweeper<'a, f64, DenseStorage<f64>, DenseLayout> {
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

/// `factor` times the product state of two spins, between bonds of dimension 1.
fn block_of([left, right]: [usize; 2], factor: f64) -> DenseTensor<f64> {
    let mut block = DenseTensor::zeros(vec![1, 2, 2, 1]);
    block.set([0, left, right, 0], factor);
    block
}

fn solution<St, L>(x: Tensor<St, L>, shifted_x: Tensor<St, L>) -> BlockSolution<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    BlockSolution {
        x,
        shifted_x,
        converged: true,
    }
}

/// `|↑↑↑↑⟩` is an eigenvector of `H` at 3/4, so for `X` and `Y` along it both
/// bounds equal the exact response `1 / (9/16 + 1)`, whatever their factors
/// unless zero. A common factor of `b`, `H` and `η` does not change it either.
/// The squares of the extreme factors of `X` and `Y` leave the range of `f64`,
/// and so does the square of `⟨b|H|Y⟩` for the large common factor.
#[test]
fn the_scale_of_the_states_does_not_change_the_bounds() {
    let up = product_state_mps(4, 2);
    for unit in [1.0, 1e100] {
        let mut mpo = heisenberg_mpo_f64(4, 0.25);
        mpo.site_mut(0).scale(unit);
        let mut b = up.clone();
        b.site_mut(0).scale(unit);
        for (scale, lower, upper) in [
            (1.0, 0.64, 0.64),
            (-3.0, 0.64, 0.64),
            (1e-200, 0.64, 0.64),
            (1e200, 0.64, 0.64),
            (0.0, 0.0, 1.0),
        ] {
            let [x, y] = [scale, 2.0 * scale].map(|factor| block_of([0, 0], factor));
            let states = BlockStates::<f64, _, _>::new(&up, 1, &solution(x, y));
            for route in [BoundsRoute::SquareMpo, BoundsRoute::ApplyMpo] {
                let bounds = states.bounds(&mpo, &b, unit, route);
                assert!(
                    (bounds.lower - lower).abs() < 1e-14 && (bounds.upper - upper).abs() < 1e-14,
                    "unit = {unit:e}, scale = {scale:e}: {bounds:?}"
                );
                let overlap = unit * scale;
                assert!((bounds.block_overlap - overlap).abs() <= 1e-14 * overlap.abs());
            }
        }
    }
}

/// An antisymmetric `H` with `H² = −4` stands in for the rounding errors that
/// make `⟨v|H²|v⟩ + η²` negative. `⟨b|X⟩` and `⟨b|H|Y⟩` are not zero.
#[test]
fn a_negative_form_gives_the_bounds_of_a_zero_state() {
    let site = |sp, sm| build_mpo_site_f64(1, 1, &[(0, 0, op_sp, sp), (0, 0, op_sm, sm)]);
    let mpo = Mpo::from_sites(vec![site(2.0, -2.0), site(1.0, 1.0)]);
    let b = product_state_mps(2, 2);
    let [x, y] = [[0, 0], [1, 1]].map(|spins| block_of(spins, 1.0));
    let states = BlockStates::<f64, _, _>::new(&b, 0, &solution(x, y));
    let bounds = states.bounds(&mpo, &b, 1.0, BoundsRoute::SquareMpo);
    assert_eq!((bounds.lower, bounds.upper), (0.0, 1.0));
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
        let states = BlockStates::<f64, _, _>::new(&x, middle, &solution(block.clone(), block));
        assert_eq!(states.smaller_route(&mpo), route, "chi = {chi}");
    }
}

/// The block at site 1 carries the flux of the chain.
#[test]
fn a_block_sparse_state_holds_the_normalized_block() {
    let mut rng = StdRng::seed_from_u64(83);
    let bond = u1(&[(-1, 2), (0, 1), (1, 2)]);
    let outer = u1(&[(0, 1)]);
    let chain = Mps::from_sites(random_mps_sites(
        &vec![u1(&[(0, 1), (1, 2)]); 4],
        &[outer.clone(), bond.clone(), bond.clone(), bond, outer],
        |j| U1Sector(if j == 2 { 1 } else { 0 }),
        || rng.random::<f64>(),
    ));
    let block = block_sparse::current_block(&chain, 1);
    for (scale, kept) in [(1.0, 1.0), (1e-200, 1.0), (0.0, 0.0)] {
        let (state, norm): (_, f64) = chain.with_block_k(1, &block.scaled(scale));
        let expected = scale * block.norm();
        assert!((norm - expected).abs() <= 1e-14 * expected);
        let found = densify_bsp(&block_sparse::current_block(&state, 1));
        let expected = densify_bsp(&block).scaled(kept / block.norm());
        assert!(distance(&found.fuse_legs(0..4), &expected.fuse_legs(0..4)) < 1e-14);
        for site in [0, 3] {
            let [a, b] = [&state, &chain].map(|x| densify_bsp(x.site(site)));
            assert_eq!(a.data_slice(), b.data_slice());
        }
    }
}
