//! The block-sparse kernels.

use ariadnetor_tensor::test_fixtures::{
    densify_bsp, legs, random_bsp, random_mps_sites, u1_sectors as u1,
};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, Direction, U1Sector,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::*;
use crate::correction_vector::CorrectionVectorOps;
use crate::correction_vector::local::block_sparse;
use crate::test_fixtures::dense_fixtures::random_c64;

type U1Tensor = BlockSparseTensor<C64, U1Sector>;
type U1Mps = Mps<BlockSparseStorage<C64>, BlockSparseLayout<U1Sector>>;

use Direction::{In, Out};

/// A two-site tensor of charge 1 whose legs all differ.
fn random_u1_block(seed: u64) -> U1Tensor {
    let mut rng = StdRng::seed_from_u64(seed);
    let legs = legs([
        (u1(&[(-1, 1), (0, 2), (1, 1)]), Out),
        (u1(&[(0, 1), (1, 1)]), Out),
        (u1(&[(0, 1), (1, 2)]), Out),
        (u1(&[(0, 2), (1, 1), (2, 1)]), In),
    ]);
    random_bsp(legs, U1Sector(1), || random_c64(&mut rng))
}

fn densify_split(
    split: &Split<BlockSparseStorage<C64>, BlockSparseLayout<U1Sector>, f64>,
) -> DenseSplit {
    Split {
        site_i: densify_bsp(&split.site_i),
        site_ip1: densify_bsp(&split.site_ip1),
        rel_trunc_err: split.rel_trunc_err,
    }
}

#[test]
fn a_split_matches_the_dense_one() {
    let (x, hx) = (random_u1_block(1), random_u1_block(2));
    let (x_dense, hx_dense) = (densify_bsp(&x), densify_bsp(&hx));
    let absolute = TruncSvdParams {
        target_trunc_err: Some(TruncErrTarget::Absolute(0.4)),
        ..NO_TRUNC
    };
    for (trunc, truncates) in [(NO_TRUNC, false), (KEEP_3, true), (absolute, true)] {
        for direction in DIRECTIONS {
            let split =
                block_sparse::split_block(&x, &hx, 0.7, 0.6, direction, &trunc).expect("split");
            assert_eq!(
                split.site_i.flux().0 + split.site_ip1.flux().0,
                x.flux().0,
                "the sites carry the flux of the block"
            );
            let split = densify_split(&split);
            assert!(isometry_error(&split, direction) < 1e-12);

            let dense =
                split_block(&x_dense, &hx_dense, 0.7, 0.6, direction, &trunc).expect("split");
            assert!(matrix_distance(&product(&split), &product(&dense)) < 1e-12);
            assert!((split.rel_trunc_err - dense.rel_trunc_err).abs() < 1e-12);
            assert_eq!(
                split.rel_trunc_err > 0.1,
                truncates,
                "{}",
                split.rel_trunc_err
            );
            if truncates {
                assert_eq!(split.site_i.shape(), dense.site_i.shape());
            }
        }
    }
}

/// A random state of charge 2 that holds its flux on `site`.
fn random_u1_mps(site: usize, seed: u64) -> U1Mps {
    let mut rng = StdRng::seed_from_u64(seed);
    let phys = [
        u1(&[(0, 1), (1, 1)]),
        u1(&[(0, 1), (1, 2)]),
        u1(&[(0, 1), (1, 1)]),
        u1(&[(0, 2), (1, 1)]),
    ];
    let inner = u1(&[(-2, 1), (-1, 2), (0, 2), (1, 1), (2, 1)]);
    let outer = u1(&[(0, 1)]);
    let bonds = [outer.clone(), inner.clone(), inner.clone(), inner, outer];
    Mps::from_sites(random_mps_sites(
        &phys,
        &bonds,
        |j| U1Sector(if j == site { 2 } else { 0 }),
        || random_c64(&mut rng),
    ))
}

/// Every element of the projection is the overlap of `b` with the chain that
/// holds the element's basis vector in the place of the block. The current
/// block leaves the chain as it is.
#[test]
fn the_operands_of_a_block_match_the_full_overlaps() {
    let (x, b) = (random_u1_mps(0, 3), random_u1_mps(3, 4));
    let overlap_with = |site, block: &U1Tensor| {
        let (bra, norm): (U1Mps, f64) = x.with_block_k(site, block);
        let overlap: C64 = ariadnetor_mps::inner(Host::shared().as_ref(), &bra, &b);
        overlap * norm
    };
    let expected: C64 = ariadnetor_mps::inner(Host::shared().as_ref(), &x, &b);
    let identity = x.identity_k();
    for site in 0..3 {
        let envs = envs_at::<C64, _, _>(&x, &identity, &b, site);
        let projected = block_sparse::project(&envs, &b, site).expect("project");
        assert!(projected.norm() > 1e-3, "{}", projected.norm());
        let block = block_sparse::current_block(&x, site);
        assert_eq!(projected.indices(), block.indices());
        assert_eq!(projected.flux(), block.flux());
        assert!((overlap_with(site, &block) - expected).norm() < 1e-13);

        let zero = BlockSparseTensor::zeros(block.indices().to_vec(), *block.flux());
        for meta in projected.block_metas() {
            let elements = projected.block_data(&meta.coord).expect("a stored block");
            for (k, element) in elements.iter().enumerate() {
                let mut basis: U1Tensor = zero.clone();
                basis.block_data_mut(&meta.coord).expect("the same blocks")[k] =
                    Complex::new(1.0, 0.0);
                assert!((overlap_with(site, &basis) - element).norm() < 1e-13);
            }
        }
    }
}
