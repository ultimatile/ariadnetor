use ariadnetor_core::MemoryOrder;
use ariadnetor_linalg::{DenseHostOps, eigh_with_backend};
use ariadnetor_mps::{Mpo, TruncErrTarget};
use ariadnetor_tensor::linear_combine;
use num_complex::Complex;
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::*;
use crate::test_fixtures::dense_fixtures::{
    NO_TRUNC, distance, matmul, random_c64, random_mps_c64,
};
use crate::test_fixtures::{envs_at, other_order};

type C64 = Complex<f64>;

const DIRECTIONS: [SweepDirection; 2] = [SweepDirection::LeftToRight, SweepDirection::RightToLeft];

fn random_block(shape: [usize; 4], seed: u64) -> DenseTensor<C64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut block = DenseTensor::zeros(shape.to_vec());
    block
        .data_slice_mut()
        .iter_mut()
        .for_each(|v| *v = random_c64(&mut rng));
    block
}

fn as_matrix(block: &DenseTensor<C64>) -> DenseTensor<C64> {
    let s = block.shape();
    block.reshape_logical(vec![s[0] * s[1], s[2] * s[3]])
}

fn adjoint(a: &DenseTensor<C64>) -> DenseTensor<C64> {
    a.conj().permute(&[1, 0]).expect("a matrix")
}

/// `‖a − b‖` of two matrices, whatever their memory orders.
fn matrix_distance(a: &DenseTensor<C64>, b: &DenseTensor<C64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    distance(&a.fuse_legs(0..2), &b.fuse_legs(0..2))
}

/// The isometric factor of a split, as a matrix with orthonormal columns
/// over the legs it owns.
fn isometry(split: &Split<C64>, direction: SweepDirection) -> DenseTensor<C64> {
    match direction {
        SweepDirection::LeftToRight => split.site_i.fuse_legs(0..2),
        SweepDirection::RightToLeft => adjoint(&split.site_ip1.fuse_legs(1..3)),
    }
}

fn product(split: &Split<C64>) -> DenseTensor<C64> {
    matmul(
        &split.site_i.fuse_legs(0..2),
        &split.site_ip1.fuse_legs(1..3),
    )
}

#[test]
fn the_kept_basis_is_that_of_the_density_matrix() {
    let (x, hx) = (random_block([2, 3, 2, 4], 1), random_block([2, 3, 2, 4], 2));
    let (eta, amplitude) = (0.7, 0.6);
    let kept = 3;
    let x_weight = 1.0 / x.norm().powi(2);
    let hx_weight = amplitude * amplitude / (hx.norm().powi(2) + eta * eta * x.norm().powi(2));
    for direction in DIRECTIONS {
        // Both reduced density matrices as `Σ_k w_k m_k m_k†`.
        let side = |t: &DenseTensor<C64>| match direction {
            SweepDirection::LeftToRight => as_matrix(t),
            SweepDirection::RightToLeft => adjoint(&as_matrix(t)),
        };
        let (a, b) = (side(&x), side(&hx));
        let rho = linear_combine(
            &[&matmul(&a, &adjoint(&a)), &matmul(&b, &adjoint(&b))],
            &[Complex::new(x_weight, 0.0), Complex::new(hx_weight, 0.0)],
        )
        .expect("density matrix");
        let (_, vectors) = eigh_with_backend(Host::shared().as_ref(), &rho, 1).expect("eigh");
        let dim = rho.shape()[0];
        let mut dominant = DenseTensor::<C64>::zeros(vec![dim, kept]);
        for i in 0..dim {
            for k in 0..kept {
                dominant.set([i, k], vectors.get([i, dim - 1 - k]));
            }
        }
        let expected = matmul(&dominant, &adjoint(&dominant));

        let split = split_block(
            &x,
            &hx,
            eta,
            amplitude,
            direction,
            &TruncSvdParams {
                chi_max: Some(kept),
                ..NO_TRUNC
            },
        )
        .expect("split");
        let q = isometry(&split, direction);
        assert_eq!(q.shape(), [dim, kept], "{direction:?}");
        let projector = matmul(&q, &adjoint(&q));
        assert!(
            matrix_distance(&projector, &expected) < 1e-12,
            "{direction:?}"
        );

        // The other site carries the projection of x, and the reported error
        // is the distance to it.
        let projected = match direction {
            SweepDirection::LeftToRight => matmul(&expected, &as_matrix(&x)),
            SweepDirection::RightToLeft => matmul(&as_matrix(&x), &expected),
        };
        assert!(matrix_distance(&product(&split), &projected) < 1e-12);
        let error = matrix_distance(&as_matrix(&x), &projected) / x.norm();
        assert!(error > 0.1, "the fixture must truncate, got {error}");
        assert!((split.trunc_err - error).abs() < 1e-12, "{direction:?}");
    }
}

#[test]
fn a_split_without_truncation_keeps_the_block() {
    for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
        for shape in [[2, 3, 2, 4], [4, 2, 3, 1]] {
            let x = random_block(shape, 3).reordered(order);
            let hx = random_block(shape, 4).reordered(order);
            for direction in DIRECTIONS {
                let split = split_block(&x, &hx, 0.3, 1.0, direction, &NO_TRUNC).expect("split");
                assert!(matrix_distance(&product(&split), &as_matrix(&x)) < 1e-12);
                assert!(split.trunc_err < 1e-13);
                let q = isometry(&split, direction);
                let gram = matmul(&adjoint(&q), &q);
                assert!(matrix_distance(&gram, &DenseTensor::eye(q.shape()[1])) < 1e-12);
            }
        }
    }
}

#[test]
fn an_absolute_target_bounds_the_relative_error_of_x() {
    let x = random_block([3, 3, 3, 3], 5).scaled(Complex::new(40.0, 0.0));
    let hx = random_block([3, 3, 3, 3], 6);
    let target = 0.4;
    let trunc = TruncSvdParams {
        target_trunc_err: Some(TruncErrTarget::Absolute(target)),
        ..NO_TRUNC
    };
    for direction in DIRECTIONS {
        let split = split_block(&x, &hx, 0.3, 1.0, direction, &trunc).expect("split");
        assert!(
            0.0 < split.trunc_err && split.trunc_err <= target,
            "{direction:?}: {}",
            split.trunc_err
        );
    }
}

/// With `x` an eigenvector at `z`, `hx` is rounding error and must not take
/// part in the choice of the basis.
#[test]
fn a_negligible_hx_leaves_the_basis_of_x() {
    let x = random_block([2, 3, 2, 3], 7);
    let noise = random_block([2, 3, 2, 3], 8).scaled(Complex::new(1e-15, 0.0));
    let nothing = DenseTensor::zeros(x.shape().to_vec());
    for direction in DIRECTIONS {
        let with_noise = split_block(
            &x,
            &noise,
            0.2,
            1.0,
            direction,
            &TruncSvdParams {
                chi_max: Some(3),
                ..NO_TRUNC
            },
        )
        .expect("split");
        let without = split_block(
            &x,
            &nothing,
            0.2,
            1.0,
            direction,
            &TruncSvdParams {
                chi_max: Some(3),
                ..NO_TRUNC
            },
        )
        .expect("split");
        assert!(matrix_distance(&product(&with_noise), &product(&without)) < 1e-12);
        assert!((with_noise.trunc_err - without.trunc_err).abs() < 1e-12);
    }
}

/// `⟨block| b⟩` with the block's basis vector `(a, p, q, c)` put into the
/// chain, by contracting both chains in full.
#[test]
fn project_matches_the_full_overlap() {
    let phys = [2, 3, 2, 2];
    let x = random_mps_c64(&phys, &[1, 2, 4, 2, 1], 9);
    let b = random_mps_c64(&phys, &[1, 3, 2, 3, 1], 10);
    let flipped = Mps::from_sites(
        b.sites()
            .iter()
            .map(|s| s.reordered(other_order(s.order())))
            .collect(),
    );
    let identity = Mpo::identity(&phys);
    let one = Complex::new(1.0, 0.0);
    for site in 0..3 {
        let envs = envs_at::<C64, _, _>(&x, &identity, &b, site);
        let projected = project(&envs, &b, site).expect("project");
        assert_eq!(
            projected.data_slice(),
            project(&envs, &flipped, site)
                .expect("project")
                .data_slice()
        );
        let guess = block_vector(&x, site);
        assert_eq!(guess.shape(), projected.shape());
        assert_eq!(guess.order(), projected.order());

        let [l, d0] = [x.site(site).shape()[0], phys[site]];
        let [d1, r] = [phys[site + 1], x.site(site + 1).shape()[2]];
        let block = projected.reshape(vec![l, d0, d1, r]);
        for (a, p, q, c) in
            (0..l * d0 * d1 * r).map(|k| (k / (d0 * d1 * r), k / (d1 * r) % d0, k / r % d1, k % r))
        {
            let mut basis = x.clone();
            let mut left = DenseTensor::zeros(vec![l, d0, 1]);
            left.set([a, p, 0], one);
            let mut right = DenseTensor::zeros(vec![1, d1, r]);
            right.set([0, q, c], one);
            *basis.site_mut(site) = left;
            *basis.site_mut(site + 1) = right;
            let expected: C64 = ariadnetor_mps::inner(Host::shared().as_ref(), &basis, &b);
            assert!((block.get([a, p, q, c]) - expected).norm() < 1e-13);
        }
    }
}
