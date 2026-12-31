use ariadnetor_core::{Complex, ComputeBackend};
use ariadnetor_tensor::test_fixtures::{densify_bsp, legs};
use ariadnetor_tensor::{Host, U1Sector};

use super::*;

const COLS: usize = 3;

type Site = BlockSparseTensor<f64, U1Sector>;

fn random_site(
    indices: Vec<(Vec<(U1Sector, usize)>, Direction)>,
    flux: U1Sector,
    order: MemoryOrder,
    seed: u64,
) -> Site {
    let mut rng = StdRng::seed_from_u64(seed);
    Site::from_data(BlockSparseTensorData::random(
        legs(indices),
        flux,
        order,
        &mut rng,
    ))
}

/// Legs (sketch, MPS bond, output, MPO bond) with several sectors each, an
/// output sector of dimension 2, and a flux.
fn unmerged(order: MemoryOrder) -> Site {
    let q = U1Sector;
    random_site(
        vec![
            (vec![(q(0), COLS), (q(1), COLS)], Direction::Out),
            (vec![(q(0), 2), (q(1), 1), (q(2), 3)], Direction::In),
            (vec![(q(-1), 1), (q(0), 2), (q(1), 1)], Direction::Out),
            (vec![(q(-1), 2), (q(0), 1)], Direction::In),
        ],
        q(1),
        order,
        3,
    )
}

/// Sum over the output leg of the densified tensors, column by column.
///
/// The densified sketch leg counts the columns of its first charge, then those
/// of the second. Each element (x, w) belongs to one charge only, so the sum
/// over the charges is the dense sketch.
fn check_merge(t: &Site, omega: &DenseTensor<f64>) {
    let merged = merge_output_leg(t, omega);
    assert_eq!(merged.flux(), &U1Sector(0));
    let (dense, sketch) = (densify_bsp(t), densify_bsp(&merged));
    let s = dense.shape().to_vec();
    let charges = |shape: &[usize]| shape[0] / COLS;
    let mut largest: f64 = 0.0;
    for c in 0..COLS {
        for x in 0..s[1] {
            for w in 0..s[3] {
                let mut expected = 0.0;
                for q in 0..charges(&s) {
                    for b in 0..s[2] {
                        expected += omega.get([c, b]) * dense.get([c + COLS * q, x, b, w]);
                    }
                }
                let parts: Vec<f64> = (0..charges(sketch.shape()))
                    .map(|q| sketch.get([c + COLS * q, x, w]))
                    .collect();
                assert!(parts.iter().filter(|p| **p != 0.0).count() <= 1);
                assert!((parts.iter().sum::<f64>() - expected).abs() < 1e-14);
                largest = largest.max(expected.abs());
            }
        }
    }
    assert!(largest > 0.0);
}

/// Following the recursion over a chain, the sketch equals the dense one of
/// the same Gaussians.
#[test]
fn sketch_recursion_equals_the_dense_one() {
    let backend = Host::shared();
    let order = backend.preferred_order();
    let q = U1Sector;
    let bond = || vec![(q(0), 2), (q(1), 2), (q(2), 1)];
    let op_bond = || vec![(q(-1), 1), (q(0), 2), (q(1), 1)];
    let phys = || vec![(q(0), 1), (q(1), 2)];
    let one = || vec![(q(0), 1)];
    let mut rng = StdRng::seed_from_u64(9);

    let edge = |order| {
        let leg = QNIndex::new(one(), Direction::In);
        boundary::<f64, U1Sector>(order, (Direction::Out, COLS), leg.clone(), leg)
    };
    let mut env = edge(order);
    let mut dense = DenseTensor::<f64>::ones(vec![COLS, 1, 1]);
    for j in 0..4 {
        let (left, op_left) = if j == 0 {
            (one(), one())
        } else {
            (bond(), op_bond())
        };
        let a = random_site(
            vec![
                (left, Direction::Out),
                (phys(), Direction::Out),
                (bond(), Direction::In),
            ],
            q(i32::from(j == 1)),
            order,
            10 + j,
        );
        let w = random_site(
            vec![
                (op_left, Direction::Out),
                (phys(), Direction::In),
                (phys(), Direction::Out),
                (op_bond(), Direction::In),
            ],
            q(0),
            order,
            20 + j,
        );
        let omega: DenseTensor<f64> = gaussian_block(COLS, 3, &mut rng);

        let t = tensordot(backend.as_ref(), &env, &a, &[1], &[0]).expect("legs fit");
        let t = tensordot(backend.as_ref(), &t, &w, &[1, 2], &[0, 1]).expect("legs fit");
        env = merge_output_leg(&t, &omega);

        let (a, w) = (densify_bsp(&a), densify_bsp(&w));
        let t = tensordot(backend.as_ref(), &dense, &a, &[1], &[0]).expect("legs fit");
        let t = tensordot(backend.as_ref(), &t, &w, &[1, 2], &[0, 1]).expect("legs fit");
        let s = t.shape().to_vec();
        dense = DenseTensor::zeros(vec![COLS, s[1], s[3]]);
        let sketch = densify_bsp(&env);
        for c in 0..COLS {
            for x in 0..s[1] {
                for w in 0..s[3] {
                    let expected = (0..s[2]).map(|b| omega.get([c, b]) * t.get([c, x, b, w]));
                    dense.set([c, x, w], expected.sum());
                    let sum: f64 = (0..sketch.shape()[0] / COLS)
                        .map(|q| sketch.get([c + COLS * q, x, w]))
                        .sum();
                    assert!((sum - dense.get([c, x, w])).abs() < 1e-12);
                }
            }
        }
        assert!(dense.norm() > 0.0);
    }
}

#[test]
fn merge_sums_over_the_output_leg_in_both_orders() {
    let omega = gaussian_block(COLS, 4, &mut StdRng::seed_from_u64(1));
    check_merge(&unmerged(MemoryOrder::ColumnMajor), &omega);
    check_merge(&unmerged(MemoryOrder::RowMajor), &omega);
}

/// A phase common to all elements does not change the norms.
#[test]
fn normalization_counts_both_components() {
    let mut real = unmerged(Host::shared().preferred_order());
    let phase = Complex::new(0.6, 0.8);
    let mut complex =
        BlockSparseTensor::from_block_fn(real.indices().to_vec(), *real.flux(), |coord, _| {
            let block = real.block_data(coord).expect("same legs");
            block.iter().map(|x| phase * *x).collect()
        });
    normalize_columns(&mut real, COLS);
    normalize_columns(&mut complex, COLS);
    let real = real.data().storage().data();
    for (x, z) in real.iter().zip(complex.data().storage().data()) {
        assert!((phase * *x - *z).norm() < 1e-14);
    }
}

/// Column 0 is ordinary, column 1 is zero, and the norm of column 2
/// overflows although its elements are finite.
#[test]
fn columns_get_unit_norm_over_all_sectors_in_both_orders() {
    let factors = [1.0, 0.0, f64::MAX];
    for order in [MemoryOrder::ColumnMajor, MemoryOrder::RowMajor] {
        let original = unmerged(order);
        let mut t = original.clone();
        for_each_with_column(&mut t, &mut factors.clone(), |x, factor| *x *= *factor);
        normalize_columns(&mut t, COLS);

        let (dense, reference) = (densify_bsp(&t), densify_bsp(&original));
        let s = dense.shape().to_vec();
        let rows = |c: usize| {
            let mut rows = Vec::new();
            for q in 0..s[0] / COLS {
                for x in 0..s[1] {
                    for b in 0..s[2] {
                        for w in 0..s[3] {
                            let i = [c + COLS * q, x, b, w];
                            rows.push((dense.get(i), reference.get(i)));
                        }
                    }
                }
            }
            rows
        };
        assert!(rows(1).iter().all(|(x, _)| *x == 0.0));
        for c in [0, 2] {
            let norm = rows(c).iter().map(|(_, y)| y * y).sum::<f64>().sqrt();
            // Times the factor of column 2, the norm overflows.
            assert!(norm > 1.0, "norm {norm} of column {c}");
            for (x, y) in rows(c) {
                assert!((x - y / norm).abs() < 1e-14, "{order:?}, column {c}");
            }
        }
    }
}
