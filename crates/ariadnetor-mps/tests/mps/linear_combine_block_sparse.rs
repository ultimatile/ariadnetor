//! Tests for `Mpo::linear_combine` on block-sparse chains.

use ariadnetor_core::MemoryOrder;
use ariadnetor_mps::{BraketEnvs, Mpo, Mps, TensorChain, apply, braket, inner};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::{legs, random_mpo_sites, random_mps_sites, u1_sectors};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, BlockSparseTensorData, DenseTensor,
    Direction, QNIndex, U1Sector,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use super::helpers::{dense_mpo, densify, frobenius_distance, random_scalar, relative_frobenius};
use super::linear_combine::C64;

use Direction::{In, Out};
use MemoryOrder::{ColumnMajor, RowMajor};

type Operator = Mpo<BlockSparseStorage<C64>, BlockSparseLayout<U1Sector>>;
/// The `(charge, dimension)` pairs of a leg.
type Charges<'a> = &'a [(i32, usize)];

const ZERO: Charges = &[(0, 1)];
const KET: Charges = &[(0, 1), (1, 2)];
const BRA: Charges = &[(0, 2), (1, 1)];
/// The inner bonds of three operands. They share the charge 0, and each of the
/// charges -1 and 1 belongs to a single operand.
const INNER: [Charges; 3] = [&[(-1, 1), (0, 2)], &[(0, 1), (1, 2)], &[(0, 2)]];
const MERGED: Charges = &[(-1, 1), (0, 5), (1, 2)];
/// Nonzero, so that every operand contributes.
const COEFS: [C64; 3] = [
    C64::new(0.7, -1.2),
    C64::new(-0.3, 0.9),
    C64::new(-2.0, 0.4),
];

/// `bonds[j]` is the bond to the left of site `j`, and `fluxes[j]` its flux.
fn random_operator(
    ket: Charges,
    bra: Charges,
    bonds: &[Charges],
    fluxes: &[i32],
    seed: u64,
) -> Operator {
    let n = bonds.len() - 1;
    let mut rng = StdRng::seed_from_u64(seed);
    let bonds: Vec<_> = bonds.iter().map(|b| u1_sectors(b)).collect();
    Mpo::from_sites(random_mpo_sites(
        &vec![u1_sectors(ket); n],
        &vec![u1_sectors(bra); n],
        &bonds,
        |j| U1Sector(fluxes[j]),
        || random_scalar(&mut rng),
    ))
}

/// `n + 1` bonds, with `inner` between the sites and the charge 0 outside.
fn bonds(n: usize, inner: Charges<'_>) -> Vec<Charges<'_>> {
    let mut bonds = vec![inner; n + 1];
    bonds[0] = ZERO;
    bonds[n] = ZERO;
    bonds
}

/// An operator of the same legs and fluxes, whose stored elements are those of
/// `operator` read in the memory order `order`.
fn read_in(operator: &Operator, order: MemoryOrder) -> Operator {
    let site = |site: &BlockSparseTensor<C64, U1Sector>| {
        let layout = BlockSparseLayout::new(site.indices().to_vec(), *site.flux(), order);
        let storage = site.data().storage().clone();
        BlockSparseTensor::from_data(BlockSparseTensorData::new(storage, layout))
    };
    Mpo::from_sites(operator.sites().iter().map(site).collect())
}

/// The operator as one dense tensor.
fn full(operator: &Operator) -> DenseTensor<C64> {
    densify(&NativeBackend::new(), &dense_mpo(operator)).reordered(RowMajor)
}

/// The sum computed by the dense function.
fn expected(operators: &[Operator], coefs: &[C64]) -> DenseTensor<C64> {
    let dense: Vec<_> = operators.iter().map(dense_mpo).collect();
    let sum = Mpo::linear_combine(&dense.iter().collect::<Vec<_>>(), coefs);
    densify(&NativeBackend::new(), &sum).reordered(RowMajor)
}

#[test]
fn matches_the_dense_function() {
    for fluxes in [[0; 4], [1, 0, -1, 1]] {
        for n in 1..=4 {
            for (first, other) in [(RowMajor, ColumnMajor), (ColumnMajor, RowMajor)] {
                let operators: [Operator; 3] = std::array::from_fn(|t| {
                    let bonds = bonds(n, INNER[t]);
                    let operator = random_operator(KET, BRA, &bonds, &fluxes, t as u64);
                    read_in(&operator, if t == 0 { first } else { other })
                });
                let sum = Mpo::linear_combine(&operators.each_ref(), &COEFS);

                let case = format!("fluxes {fluxes:?}, n = {n}, first {first:?}");
                for (j, site) in sum.sites().iter().enumerate() {
                    let left = if j == 0 { ZERO } else { MERGED };
                    let right = if j + 1 == n { ZERO } else { MERGED };
                    let expected = [(left, Out), (KET, In), (BRA, Out), (right, In)];
                    let expected = legs(expected.map(|(charges, d)| (u1_sectors(charges), d)));
                    assert_eq!(site.indices(), expected, "{case}, site {j}");
                    assert_eq!(*site.flux(), U1Sector(fluxes[j]), "{case}, site {j}");
                    assert_eq!(site.order(), first, "{case}, site {j}");
                }
                let error = relative_frobenius(&full(&sum), &expected(&operators, &COEFS));
                assert!(error < 1e-14, "{case}: {error}");
            }
        }
    }
}

/// The bonds differ from site to site, unlike in
/// [`matches_the_dense_function`].
#[test]
fn matches_the_dense_function_on_random_bonds() {
    for seed in 0..40 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut random_bond = || -> Vec<(i32, usize)> {
            let dims = (-1..=1).map(|q| (q, rng.random_range(0..3)));
            dims.filter(|&(_, dim)| dim > 0).collect()
        };
        let operators: Vec<Operator> = (0..3)
            .map(|t| {
                let inner = [random_bond(), random_bond()];
                let bonds = [ZERO, &inner[0], &inner[1], ZERO];
                random_operator(KET, BRA, &bonds, &[0, 1, -1], 3 * seed + t)
            })
            .collect();
        let sum = Mpo::linear_combine(&operators.iter().collect::<Vec<_>>(), &COEFS);
        let error = frobenius_distance(&full(&sum), &expected(&operators, &COEFS));
        assert!(error < 1e-13, "seed {seed}: {error}");
    }
}

#[test]
fn shifts_an_operator_by_a_multiple_of_the_identity() {
    let backend = NativeBackend::new();
    let h = random_operator(KET, KET, &bonds(3, INNER[0]), &[0; 3], 1);
    let state = |seed| {
        let mut rng = StdRng::seed_from_u64(seed);
        let bonds = [ZERO, KET, BRA, &[(1, 1)]].map(u1_sectors);
        let phys = vec![u1_sectors(KET); 3];
        let draw = || random_scalar::<C64>(&mut rng);
        Mps::from_sites(random_mps_sites(&phys, &bonds, |_| U1Sector(0), draw))
    };
    let (bra, ket) = (state(2), state(3));
    let identity = Mpo::identity(&vec![QNIndex::new(u1_sectors(KET), Out); 3]);
    let minus_z = C64::new(-1.7, 0.0);

    let shifted = Mpo::linear_combine(&[&h, &identity], &[C64::new(1.0, 0.0), minus_z]);

    let from_h: C64 = braket(&backend, &bra, &h, &ket);
    let from_z = minus_z * inner(&backend, &bra, &ket);
    let scale = from_h.norm() + from_z.norm();
    let element: C64 = braket(&backend, &bra, &shifted, &ket);
    assert!((element - (from_h + from_z)).norm() < 1e-13 * scale);
    let applied: C64 = inner(&backend, &bra, &apply(&backend, &shifted, &ket, None));
    assert!((applied - (from_h + from_z)).norm() < 1e-13 * scale);
    BraketEnvs::build::<C64>(&bra, &shifted, &ket).expect("the environments fit the sum");
}

fn add(a: &Operator, b: &Operator) {
    Mpo::linear_combine(&[a, b], &COEFS[..2]);
}

/// An MPO of two sites with flux 0.
fn two_site(bra: Charges, bonds: [Charges; 3]) -> Operator {
    random_operator(KET, bra, &bonds, &[0; 2], 1)
}

#[test]
#[should_panic(expected = "equal fluxes on site 1")]
fn rejects_different_fluxes() {
    let charged = random_operator(KET, BRA, &[ZERO; 3], &[0, 1], 1);
    add(&two_site(BRA, [ZERO; 3]), &charged);
}

#[test]
#[should_panic(expected = "equal legs 2 on site 0")]
fn rejects_physical_legs_of_equal_dimension_and_different_charges() {
    add(
        &two_site(BRA, [ZERO; 3]),
        &two_site(&[(0, 1), (1, 2)], [ZERO; 3]),
    );
}

#[test]
#[should_panic(expected = "equal legs 0 on site 0")]
fn rejects_different_left_outer_bonds() {
    add(
        &two_site(BRA, [ZERO; 3]),
        &two_site(BRA, [&[(1, 1)], ZERO, ZERO]),
    );
}

#[test]
#[should_panic(expected = "equal legs 3 on site 1")]
fn rejects_different_right_outer_bonds() {
    add(
        &two_site(BRA, [ZERO; 3]),
        &two_site(BRA, [ZERO, ZERO, &[(1, 1)]]),
    );
}

#[test]
#[should_panic(expected = "equal directions of leg 3 on site 0")]
fn rejects_bonds_of_opposite_directions() {
    let site = |left, right| {
        let specs = [(ZERO, left), (KET, In), (BRA, Out), (ZERO, right)];
        let legs = legs(specs.map(|(charges, direction)| (u1_sectors(charges), direction)));
        BlockSparseTensor::zeros(legs, U1Sector(0))
    };
    let reversed = Mpo::from_sites(vec![site(Out, Out), site(In, In)]);
    add(&two_site(BRA, [ZERO; 3]), &reversed);
}

/// The two legs of the bond have dimension 3 in both MPOs, and the legs of the
/// sum would be equal.
#[test]
#[should_panic(expected = "the sites next to bond 0 disagree on its leg")]
fn rejects_an_mpo_whose_neighboring_sites_do_not_fit() {
    let [narrow, wide]: [Operator; 2] =
        [KET, BRA].map(|charges| two_site(BRA, [ZERO, charges, ZERO]));
    let mix = |left: &Operator, right: &Operator| {
        Mpo::from_sites(vec![left.site(0).clone(), right.site(1).clone()])
    };
    add(&mix(&narrow, &wide), &mix(&wide, &narrow));
}

#[test]
#[should_panic(expected = "site 0 must have four legs")]
fn rejects_a_site_with_a_fifth_leg() {
    let specs = [(ZERO, Out), (KET, In), (BRA, Out), (ZERO, In), (ZERO, In)];
    let legs = legs(specs.map(|(charges, direction)| (u1_sectors(charges), direction)));
    let operator = Mpo::from_sites(vec![BlockSparseTensor::zeros(legs, U1Sector(0))]);
    add(&operator, &operator);
}

#[test]
#[should_panic(expected = "pass one coefficient per MPO")]
fn rejects_a_missing_coefficient() {
    let operator = two_site(BRA, [ZERO; 3]);
    Mpo::linear_combine(&[&operator, &operator], &COEFS[..1]);
}

#[test]
#[should_panic(expected = "coefficients must be finite")]
fn rejects_a_coefficient_that_is_not_finite() {
    Mpo::linear_combine(&[&two_site(BRA, [ZERO; 3])], &[C64::new(0.0, f64::NAN)]);
}

#[test]
#[should_panic(expected = "equal lengths")]
fn rejects_chains_of_different_lengths() {
    let longer = random_operator(KET, BRA, &[ZERO; 4], &[0; 3], 1);
    add(&two_site(BRA, [ZERO; 3]), &longer);
}
