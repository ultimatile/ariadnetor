//! Tests for `Mpo::linear_combine` on dense chains.

use ariadnetor_core::{Complex, MemoryOrder};
use ariadnetor_mps::{Mpo, TensorChain, braket};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, linear_combine};

use super::helpers::{densify, random_mpo, random_mps, relative_frobenius};

pub(super) type C64 = Complex<f64>;
pub(super) type DenseMpo<T> = Mpo<DenseStorage<T>, DenseLayout>;

/// `(d_ket, d_bra)` per site.
const PHYS: [(usize, usize); 5] = [(2, 3), (3, 2), (2, 2), (1, 2), (3, 3)];

/// Bond dimensions of `n` sites with every inner bond `inner`.
fn bonds(n: usize, inner: usize) -> Vec<usize> {
    let mut bonds = vec![inner; n + 1];
    bonds[0] = 1;
    bonds[n] = 1;
    bonds
}

pub(super) fn reordered(mpo: &DenseMpo<C64>, order: MemoryOrder) -> DenseMpo<C64> {
    Mpo::from_sites(mpo.sites().iter().map(|s| s.reordered(order)).collect())
}

#[test]
fn matches_the_combination_of_the_dense_operators() {
    let backend = NativeBackend::new();
    let coefs = [C64::new(0.7, -1.2), C64::new(0.0, 0.0), C64::new(-2.0, 0.4)];
    let (row, col) = (MemoryOrder::RowMajor, MemoryOrder::ColumnMajor);
    for n in [1, 2, 3, 5] {
        for (first_order, other_order) in [(row, col), (col, row)] {
            let mpos = [
                reordered(&random_mpo(&PHYS[..n], &bonds(n, 2), 1), first_order),
                reordered(&random_mpo(&PHYS[..n], &bonds(n, 1), 2), other_order),
                reordered(&random_mpo(&PHYS[..n], &bonds(n, 3), 3), other_order),
            ];
            let sum = Mpo::linear_combine(&mpos.each_ref(), &coefs);

            assert_eq!(sum.bond_dims(), vec![6; n - 1]);
            for (site, &(ket, bra)) in sum.sites().iter().zip(&PHYS) {
                assert_eq!(site.shape()[1..3], [ket, bra]);
                assert_eq!(site.order(), first_order);
            }
            let dense = |mpo: &DenseMpo<C64>| densify(&backend, mpo).reordered(row);
            let terms = mpos.each_ref().map(dense);
            let expected = linear_combine(&terms.each_ref(), &coefs).expect("equal shapes");
            let error = relative_frobenius(&dense(&sum), &expected);
            assert!(error < 1e-14, "n = {n}, first {first_order:?}: {error}");
        }
    }
}

#[test]
fn keeps_outer_bonds_of_a_dimension_above_one() {
    let backend = NativeBackend::new();
    let operators = [2, 1].map(|inner| random_mpo::<C64>(&PHYS[..2], &[2, inner, 3], inner as u64));
    let coefs = [C64::new(0.7, -1.2), C64::new(-2.0, 0.4)];
    let sum = Mpo::linear_combine(&operators.each_ref(), &coefs);

    let terms = operators.each_ref().map(|mpo| densify(&backend, mpo));
    let expected = linear_combine(&terms.each_ref(), &coefs).expect("equal shapes");
    assert!(relative_frobenius(&densify(&backend, &sum), &expected) < 1e-14);
}

#[test]
#[should_panic(expected = "size 3 on axis 0 but expected 2")]
fn rejects_different_outer_bonds() {
    let [a, b] = [2, 3].map(|outer| random_mpo::<f64>(&PHYS[..2], &[outer, 1, 1], 1));
    Mpo::linear_combine(&[&a, &b], &[1.0, 1.0]);
}

#[test]
fn matrix_elements_are_linear_in_the_operators() {
    let backend = NativeBackend::new();
    for n in [1, 3] {
        let a = random_mpo::<f64>(&PHYS[..n], &bonds(n, 2), 4);
        let b = random_mpo::<f64>(&PHYS[..n], &bonds(n, 3), 5);
        let (kets, bras): (Vec<_>, Vec<_>) = PHYS[..n].iter().copied().unzip();
        let ket = random_mps::<f64>(&kets, &bonds(n, 2), 6);
        let bra = random_mps::<f64>(&bras, &bonds(n, 2), 7);
        let element = |op: &DenseMpo<f64>| -> f64 { braket(&backend, &bra, op, &ket) };

        let sum = Mpo::linear_combine(&[&a, &b], &[1.0, -1.7]);
        let (from_a, from_b) = (element(&a), -1.7 * element(&b));
        let error = (element(&sum) - (from_a + from_b)).abs();
        assert!(error < 1e-13 * (from_a.abs() + from_b.abs()), "n = {n}");
    }
}

fn two_site(phys: usize, bond: usize) -> DenseMpo<f64> {
    random_mpo(&[(phys, phys); 2], &bonds(2, bond), 8)
}

#[test]
#[should_panic(expected = "pass at least one MPO")]
fn rejects_an_empty_list() {
    DenseMpo::<f64>::linear_combine(&[], &[]);
}

#[test]
#[should_panic(expected = "pass at least one site")]
fn rejects_chains_without_sites() {
    DenseMpo::<f64>::linear_combine(&[&Mpo::empty()], &[1.0]);
}

#[test]
#[should_panic(expected = "pass one coefficient per MPO")]
fn rejects_a_missing_coefficient() {
    Mpo::linear_combine(&[&two_site(2, 1), &two_site(2, 1)], &[1.0]);
}

#[test]
#[should_panic(expected = "coefficients must be finite")]
fn rejects_a_coefficient_with_an_infinite_real_part() {
    let coefs = [C64::new(f64::NEG_INFINITY, 0.0)];
    Mpo::linear_combine(&[&Mpo::identity(&[2, 2])], &coefs);
}

#[test]
#[should_panic(expected = "coefficients must be finite")]
fn rejects_a_coefficient_with_a_nan_imaginary_part() {
    let coefs = [C64::new(1.0, f64::NAN)];
    Mpo::linear_combine(&[&Mpo::identity(&[2, 2])], &coefs);
}

/// The longer chain fits the shorter one at every site they share.
#[test]
#[should_panic(expected = "equal lengths")]
fn rejects_chains_of_different_lengths() {
    Mpo::linear_combine(&[&two_site(2, 1), &Mpo::identity(&[2; 3])], &[1.0, 1.0]);
}

#[test]
#[should_panic(expected = "size 3 on axis 1 but expected 2")]
fn rejects_different_physical_dimensions() {
    Mpo::linear_combine(&[&two_site(2, 1), &two_site(3, 1)], &[1.0, 1.0]);
}

#[test]
#[should_panic(expected = "must have equal shapes")]
fn rejects_different_physical_dimensions_on_one_site() {
    let (a, b) = (Mpo::identity(&[2]), Mpo::identity(&[3]));
    Mpo::linear_combine(&[&a, &b], &[1.0, 1.0]);
}

#[test]
#[should_panic(expected = "site 0 must have four legs")]
fn rejects_a_site_with_a_fifth_leg() {
    let site = DenseTensor::<f64>::zeros(vec![1, 2, 2, 1, 1]);
    Mpo::linear_combine(&[&Mpo::from_sites(vec![site; 2])], &[1.0]);
}

/// Each MPO is malformed at its second bond, but the summed dimensions agree.
#[test]
#[should_panic(
    expected = "Mpo::linear_combine: the sites next to bond 1 disagree on its dimension"
)]
fn rejects_an_mpo_whose_neighboring_sites_do_not_fit() {
    let three_site = |bond| random_mpo::<f64>(&[(2, 2); 3], &bonds(3, bond), 8);
    let (narrow, wide) = (three_site(2), three_site(3));
    let mix = |left: &DenseMpo<f64>, right: &DenseMpo<f64>| {
        let mut sites = left.sites()[..2].to_vec();
        sites.push(right.site(2).clone());
        Mpo::from_sites(sites)
    };
    Mpo::linear_combine(&[&mix(&narrow, &wide), &mix(&wide, &narrow)], &[1.0, 1.0]);
}
