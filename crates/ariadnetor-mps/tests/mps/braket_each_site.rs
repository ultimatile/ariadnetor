//! Tests for `braket_each_site`.

use ariadnetor_core::{Complex, Scalar};
use ariadnetor_mps::{Mpo, Mps, SpinHalf, TensorChain, braket, braket_each_site};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::helpers::{cm_dense_tensor, random_mps, random_tensor};

type C64 = Complex<f64>;
type DenseMps<T> = Mps<DenseStorage<T>, DenseLayout>;

/// `op`, with legs `(out, in)`, at site `x` of a chain of `n` sites and the
/// identity elsewhere. An MPO site has legs `(left, in, out, right)`.
fn one_site_mpo<T: Scalar>(
    n: usize,
    x: usize,
    op: &DenseTensor<T>,
) -> Mpo<DenseStorage<T>, DenseLayout> {
    let d = op.shape()[0];
    let mut w = Mpo::identity(&vec![d; n]);
    for s_out in 0..d {
        for s_in in 0..d {
            w.site_mut(x)
                .set([0, s_in, s_out, 0], op.get([s_out, s_in]));
        }
    }
    w
}

/// Every site's value matches `braket` through the operator's one-site MPO.
/// The two states and the operator are independent random draws, so the
/// states differ and the operator is generically neither Hermitian nor
/// symmetric.
fn check_against_braket<T: Scalar<Real = f64> + std::fmt::Debug>(
    d: usize,
    psi_bonds: &[usize],
    phi_bonds: &[usize],
) {
    let backend = NativeBackend::new();
    let n = psi_bonds.len() - 1;
    let phys = vec![d; n];
    let psi = random_mps::<T>(&phys, psi_bonds, 1);
    let phi = random_mps::<T>(&phys, phi_bonds, 2);
    let op = random_tensor::<T>(vec![d, d], &mut StdRng::seed_from_u64(3));

    let values = braket_each_site(&backend, &psi, &op, &phi);

    assert_eq!(values.len(), n);
    for (x, &value) in values.iter().enumerate() {
        let expected = braket::<T, _, _, _>(&backend, &psi, &one_site_mpo(n, x, &op), &phi);
        // Scalar carries Add but not Sub; subtract by adding the negation.
        let err = (value + expected.scale_real(-1.0)).abs();
        assert!(
            err <= 1e-12 * expected.abs(),
            "d = {d}, n = {n}, site {x}: {value:?}, expected {expected:?}"
        );
    }
}

#[test]
fn matches_one_braket_per_site() {
    for d in [2, 3] {
        check_against_braket::<C64>(d, &[1, 1], &[1, 1]);
        check_against_braket::<C64>(d, &[1, 2, 1], &[1, 1, 1]);
        check_against_braket::<C64>(d, &[1, 2, 4, 3, 2, 1], &[1, 2, 3, 5, 2, 1]);
    }
}

#[test]
fn matches_one_braket_per_site_for_a_real_scalar() {
    check_against_braket::<f64>(2, &[1, 2, 4, 3, 2, 1], &[1, 2, 3, 5, 2, 1]);
}

/// Product state with amplitudes `amps[x]` on site `x`.
fn product_state(amps: &[[C64; 2]]) -> DenseMps<C64> {
    let sites = amps
        .iter()
        .map(|a| cm_dense_tensor(a.to_vec(), vec![1, 2, 1]))
        .collect();
    Mps::from_sites(sites)
}

/// `S^+` maps `|1⟩` to `|0⟩` and annihilates `|0⟩`. With ψ carrying `i|0⟩`
/// on site 0 and `|0⟩` on site 1, and φ carrying `2|1⟩ + 3|0⟩` on site 0
/// and `|0⟩` on site 1, only site 0 contributes: `conj(i) · 2 · 1 = -2i`.
/// The transposed operator would give 0 there, exchanged states would give
/// 0, and a missing conjugation would give `+2i`.
#[test]
fn orientation_matches_a_hand_computed_value() {
    let (zero, one) = (C64::new(0.0, 0.0), C64::new(1.0, 0.0));
    let psi = product_state(&[[C64::new(0.0, 1.0), zero], [one, zero]]);
    let phi = product_state(&[[C64::new(3.0, 0.0), C64::new(2.0, 0.0)], [one, zero]]);
    let values = braket_each_site(&NativeBackend::new(), &psi, &SpinHalf.sp(), &phi);
    assert_eq!(values, [C64::new(0.0, -2.0), zero]);
}

#[test]
fn an_empty_chain_has_no_values() {
    let empty = DenseMps::<f64>::empty();
    let values = braket_each_site(&NativeBackend::new(), &empty, &SpinHalf.sz(), &empty);
    assert!(values.is_empty());
}

/// Every bond has dimension 1, so without the length check the contractions
/// would fit and a longer φ would lose its last site silently.
fn unequal_lengths(n_psi: usize, n_phi: usize) {
    let chain = |n: usize| random_mps::<f64>(&vec![2; n], &vec![1; n + 1], 1);
    braket_each_site(
        &NativeBackend::new(),
        &chain(n_psi),
        &SpinHalf.sz(),
        &chain(n_phi),
    );
}

#[test]
#[should_panic(expected = "braket_each_site: MPS lengths must match")]
fn panics_on_a_longer_ket() {
    unequal_lengths(2, 3);
}

#[test]
#[should_panic(expected = "braket_each_site: MPS lengths must match")]
fn panics_on_a_longer_bra() {
    unequal_lengths(3, 2);
}

/// The operator fits site 0 but not site 1.
#[test]
#[should_panic(expected = "physical dimension d of psi site 1")]
fn panics_on_an_operator_that_does_not_fit_every_site() {
    let psi = random_mps::<f64>(&[2, 3], &[1, 2, 1], 1);
    braket_each_site(&NativeBackend::new(), &psi, &SpinHalf.sz(), &psi);
}

/// ψ has physical dimension 2 and φ has 3. A `2 × 3` operator matches the
/// legs it would be contracted with, but it is not square.
#[test]
#[should_panic(expected = "operator shape must be [d, d]")]
fn panics_on_states_of_different_physical_dimension() {
    let psi = random_mps::<f64>(&[2, 2], &[1, 2, 1], 1);
    let phi = random_mps::<f64>(&[3, 3], &[1, 2, 1], 2);
    let op = DenseTensor::<f64>::ones(vec![2, 3]);
    braket_each_site(&NativeBackend::new(), &psi, &op, &phi);
}

/// The square operator fits ψ, but not φ.
#[test]
#[should_panic(expected = "physical dimension d of phi site 0")]
fn panics_on_an_operator_that_fits_only_the_bra() {
    let psi = random_mps::<f64>(&[2, 2], &[1, 2, 1], 1);
    let phi = random_mps::<f64>(&[3, 3], &[1, 2, 1], 2);
    braket_each_site(&NativeBackend::new(), &psi, &SpinHalf.sz(), &phi);
}

#[test]
#[should_panic(expected = "braket_each_site contraction failed")]
fn panics_on_an_open_left_edge_bond() {
    let psi = random_mps::<f64>(&[2, 2], &[2, 2, 1], 1);
    braket_each_site(&NativeBackend::new(), &psi, &SpinHalf.sz(), &psi);
}

#[test]
#[should_panic(expected = "braket_each_site contraction failed")]
fn panics_on_an_open_right_edge_bond() {
    let psi = random_mps::<f64>(&[2, 2], &[1, 2, 2], 1);
    braket_each_site(&NativeBackend::new(), &psi, &SpinHalf.sz(), &psi);
}

#[test]
#[should_panic(expected = "braket_each_site contraction failed")]
fn panics_on_adjacent_bonds_that_disagree() {
    let mut rng = StdRng::seed_from_u64(1);
    let psi = Mps::from_sites(vec![
        random_tensor::<f64>(vec![1, 2, 2], &mut rng),
        random_tensor::<f64>(vec![3, 2, 1], &mut rng),
    ]);
    braket_each_site(&NativeBackend::new(), &psi, &SpinHalf.sz(), &psi);
}

#[test]
#[should_panic(expected = "braket_each_site contraction failed")]
fn panics_on_a_site_that_is_not_rank_3() {
    let psi = Mps::from_sites(vec![DenseTensor::<f64>::ones(vec![1, 2, 1, 1])]);
    braket_each_site(&NativeBackend::new(), &psi, &SpinHalf.sz(), &psi);
}
