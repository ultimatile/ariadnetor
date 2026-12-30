//! Tests for `Mpo::product`.

use ariadnetor_core::MemoryOrder;
use ariadnetor_linalg::{contract, permute_with_backend};
use ariadnetor_mps::{Mpo, TensorChain, apply};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::DenseTensor;

use super::helpers::{densify, random_mpo, random_mps, relative_frobenius};
use super::linear_combine::{C64, DenseMpo, reordered};

/// Per site, the ket dimension of the right factor, the dimension the factors
/// share, and the bra dimension of the left factor.
const PHYS: [(usize, usize, usize); 5] = [(2, 3, 1), (3, 2, 2), (2, 1, 3), (1, 2, 2), (3, 2, 2)];

/// Bond dimensions of the left and the right factor.
const BONDS: [(&[usize], &[usize]); 4] = [
    (&[1, 1], &[1, 1]),
    (&[1, 2, 1], &[1, 3, 1]),
    (&[1, 2, 3, 1], &[1, 3, 2, 1]),
    (&[1, 2, 3, 2, 2, 1], &[1, 3, 2, 1, 4, 1]),
];

fn random_factors(left_bonds: &[usize], right_bonds: &[usize]) -> (DenseMpo<C64>, DenseMpo<C64>) {
    let phys = &PHYS[..left_bonds.len() - 1];
    let left: Vec<_> = phys.iter().map(|&(_, mid, bra)| (mid, bra)).collect();
    let right: Vec<_> = phys.iter().map(|&(ket, mid, _)| (ket, mid)).collect();
    (
        random_mpo(&left, left_bonds, 1),
        random_mpo(&right, right_bonds, 2),
    )
}

/// The operator as a matrix with the bra index first.
fn matrix(backend: &NativeBackend, mpo: &DenseMpo<C64>) -> DenseTensor<C64> {
    let n = mpo.len();
    let dense = densify(backend, mpo);
    let bras = (0..n).map(|j| 2 * j + 2);
    let kets = (0..n).map(|j| 2 * j + 1);
    let axes: Vec<_> = [0].into_iter().chain(bras).chain(kets).collect();
    let axes = [axes, vec![2 * n + 1]].concat();
    let dim = |leg: usize| mpo.sites().iter().map(|s| s.shape()[leg]).product();
    permute_with_backend(backend, &dense, &axes)
        .expect("a permutation of the axes")
        .reshape_logical(vec![dim(2), dim(1)])
}

#[test]
fn matches_the_product_of_the_dense_operators() {
    let backend = NativeBackend::new();
    let row = MemoryOrder::RowMajor;
    for (left_bonds, right_bonds) in BONDS {
        let (left, right) = random_factors(left_bonds, right_bonds);
        let n = left.len();
        let expected = contract(
            &backend,
            &matrix(&backend, &left),
            &matrix(&backend, &right),
            "ab,bc->ac",
        )
        .expect("matching dimensions")
        .reordered(row);
        for order in [row, MemoryOrder::ColumnMajor] {
            let product = reordered(&left, order).product(&backend, &right);

            let bonds: Vec<_> = left_bonds
                .iter()
                .zip(right_bonds)
                .map(|(l, r)| l * r)
                .collect();
            for (j, site) in product.sites().iter().enumerate() {
                let (ket, _, bra) = PHYS[j];
                assert_eq!(site.shape(), [bonds[j], ket, bra, bonds[j + 1]]);
            }
            let error = relative_frobenius(&matrix(&backend, &product).reordered(row), &expected);
            assert!(error < 1e-14, "n = {n}, left {order:?}: {error}");
        }
    }
}

#[test]
fn acts_on_a_state_like_the_factors_in_turn() {
    let backend = NativeBackend::new();
    let (left, right) = random_factors(&[1, 2, 3, 1], &[1, 3, 2, 1]);
    let kets: Vec<_> = PHYS[..3].iter().map(|&(ket, _, _)| ket).collect();
    let psi = random_mps::<C64>(&kets, &[1, 2, 2, 1], 3);

    let at_once = apply(&backend, &left.product(&backend, &right), &psi, None);
    let in_turn = apply(&backend, &left, &apply(&backend, &right, &psi, None), None);
    let error = relative_frobenius(&densify(&backend, &at_once), &densify(&backend, &in_turn));
    assert!(error < 1e-13, "{error}");
}

/// The longer chain fits the shorter one at every site they share.
#[test]
#[should_panic(expected = "Mpo::product: the MPOs must have equal lengths")]
fn rejects_chains_of_different_lengths() {
    let short = DenseMpo::<f64>::identity(&[2; 2]);
    short.product(&NativeBackend::new(), &Mpo::identity(&[2; 3]));
}

#[test]
#[should_panic(expected = "pass at least one site")]
fn rejects_chains_without_sites() {
    DenseMpo::<f64>::empty().product(&NativeBackend::new(), &Mpo::empty());
}

#[test]
#[should_panic(expected = "Mpo::product: the ket dimensions of the left MPO")]
fn rejects_factors_whose_physical_dimensions_do_not_fit() {
    let left = random_mpo::<f64>(&[(3, 2)], &[1, 1], 1);
    let right = random_mpo::<f64>(&[(3, 2)], &[1, 1], 2);
    left.product(&NativeBackend::new(), &right);
}

/// An MPO whose last two sites disagree on their bond.
pub(super) fn malformed() -> DenseMpo<f64> {
    let mut mpo = random_mpo(&[(2, 2); 3], &[1, 2, 2, 1], 4);
    *mpo.site_mut(2) = DenseTensor::zeros(vec![3, 2, 2, 1]);
    mpo
}

#[test]
#[should_panic(expected = "Mpo::product: the sites next to bond 1 disagree on its dimension")]
fn rejects_a_malformed_left_factor() {
    malformed().product(&NativeBackend::new(), &Mpo::identity(&[2; 3]));
}

#[test]
#[should_panic(expected = "Mpo::product: the sites next to bond 1 disagree on its dimension")]
fn rejects_a_malformed_right_factor() {
    Mpo::identity(&[2; 3]).product(&NativeBackend::new(), &malformed());
}
