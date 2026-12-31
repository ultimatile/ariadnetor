//! Tests for `Mps::apply_two_site_gate` on block-sparse chains.
//!
//! The reference is the gate applied to the full state tensor of the chain,
//! as in the dense tests. The chains, and the gates whose result is compared,
//! are random draws; neighboring sites differ in dimension, and some sectors
//! are wider than 1.

use ariadnetor_core::{Complex, Scalar};
use ariadnetor_mps::{
    CanonicalForm, GateCenter, Mps, TensorChain, TruncErrTarget, TruncSvdParams, TruncateParams,
    inner,
};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::{
    densify_bsp, legs, random_bsp, random_mps_sites, u1_sectors as u1,
};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseLayout, DenseStorage,
    DenseTensor, Direction, Sector, U1Sector, Z2Sector,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::gate::{NO_TRUNC, apply_gate_dense, dense_state};
use super::helpers::{
    cap, frobenius_distance, is_isometric, random_scalar, relative_frobenius, target_only,
};

use Direction::{In, Out};

type C64 = Complex<f64>;
type State<T, S> = Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>;
type Gate<T, S> = BlockSparseTensor<T, S>;
type Sectors<S> = Vec<(S, usize)>;

const N: usize = 5;

/// Sectors of a 5-site chain, and the flux of its last site. The other sites
/// have identity flux.
struct Spec<S> {
    phys: Vec<Sectors<S>>,
    bonds: Vec<Sectors<S>>,
    last_flux: S,
}

/// A U(1) chain of total charge 3, stored on the right outer bond or in the
/// flux of the last site.
fn u1_spec(charge_on_bond: bool) -> Spec<U1Sector> {
    let (end, flux) = if charge_on_bond { (3, 0) } else { (0, 3) };
    let (narrow, wide) = (u1(&[(0, 1), (1, 1)]), u1(&[(0, 1), (1, 2)]));
    Spec {
        phys: vec![narrow.clone(), wide.clone(), narrow.clone(), wide, narrow],
        bonds: vec![
            u1(&[(0, 1)]),
            u1(&[(0, 1), (1, 1)]),
            u1(&[(0, 1), (1, 2), (2, 2)]),
            u1(&[(0, 1), (1, 2), (2, 2), (3, 1)]),
            u1(&[(2, 2), (3, 1)]),
            u1(&[(end, 1)]),
        ],
        last_flux: U1Sector(flux),
    }
}

/// A Z2 chain of odd parity.
fn z2_spec() -> Spec<Z2Sector> {
    let z2 = |even, odd| vec![(Z2Sector::new(0), even), (Z2Sector::new(1), odd)];
    let end = || vec![(Z2Sector::new(0), 1)];
    Spec {
        phys: vec![z2(1, 1), z2(1, 2), z2(1, 1), z2(1, 2), z2(1, 1)],
        bonds: vec![end(), z2(1, 1), z2(2, 2), z2(2, 1), z2(1, 1), end()],
        last_flux: Z2Sector::new(1),
    }
}

/// Random state of unit norm.
fn state<T: Scalar<Real = f64>, S: Sector>(spec: &Spec<S>, seed: u64) -> State<T, S> {
    let mut rng = StdRng::seed_from_u64(seed);
    let flux = |j| {
        if j == N - 1 {
            spec.last_flux.clone()
        } else {
            S::identity()
        }
    };
    let mut psi = Mps::from_sites(random_mps_sites(&spec.phys, &spec.bonds, flux, || {
        random_scalar(&mut rng)
    }));
    let scale = 1.0 / full_state(&psi).norm();
    psi.site_mut(0).scale(T::from_real_imag(scale, 0.0));
    psi
}

/// Random gate of flux `flux` for sites `site` and `site + 1`.
fn gate<T: Scalar<Real = f64>, S: Sector>(
    spec: &Spec<S>,
    site: usize,
    flux: S,
    seed: u64,
) -> Gate<T, S> {
    let mut rng = StdRng::seed_from_u64(seed);
    let (l, r) = (&spec.phys[site], &spec.phys[site + 1]);
    let indices = legs([
        (l.clone(), Out),
        (r.clone(), Out),
        (l.clone(), In),
        (r.clone(), In),
    ]);
    random_bsp(indices, flux, || random_scalar(&mut rng))
}

/// The dense chain with the same elements and the same form.
fn expanded<T: Scalar, S: Sector>(psi: &State<T, S>) -> Mps<DenseStorage<T>, DenseLayout> {
    let mut dense = Mps::from_sites(psi.sites().iter().map(densify_bsp).collect());
    dense.set_canonical_form(psi.canonical_form().clone());
    dense
}

fn full_state<T: Scalar, S: Sector>(psi: &State<T, S>) -> DenseTensor<T> {
    dense_state(&expanded(psi))
}

/// The fluxes of the sites fused with the charge of the right outer bond.
/// The left outer bond of every chain here has charge zero.
fn total_charge<T, S: Sector>(psi: &State<T, S>) -> S
where
    T: Clone,
{
    let end = psi.site(N - 1).indices()[2].sector(0).clone();
    psi.sites().iter().fold(end, |q, site| q.fuse(site.flux()))
}

fn centered<T: Scalar, S: Sector>(psi: &State<T, S>, center: usize) -> State<T, S> {
    let mut psi = psi.clone();
    psi.canonicalize(&NativeBackend::new(), center);
    psi
}

/// `psi` centered at `center` with unit norm, tagged `form`, which must be
/// true of the result.
fn tagged<T: Scalar<Real = f64>, S: Sector>(
    psi: &State<T, S>,
    center: usize,
    form: CanonicalForm,
) -> State<T, S> {
    let mut psi = centered(psi, center);
    let scale = 1.0 / psi.site(center).norm();
    psi.site_mut(center).scale(T::from_real_imag(scale, 0.0));
    psi.set_canonical_form(form);
    psi
}

/// `psi` in every canonical form, up to its norm.
fn in_every_form<T: Scalar<Real = f64>, S: Sector>(psi: &State<T, S>) -> Vec<State<T, S>> {
    let partial = CanonicalForm::Partial {
        left_end: 1,
        right_start: 4,
    };
    let mut forms = vec![
        psi.clone(),
        tagged(psi, N - 1, CanonicalForm::Left),
        tagged(psi, 0, CanonicalForm::Right),
        tagged(psi, 2, partial),
    ];
    forms.extend((0..N).map(|center| centered(psi, center)));
    forms
}

/// Apply `gate` with either center and check the result: the state is the
/// one the dense reference gives, up to the returned error; the dense method
/// returns the same error; the form, the isometric site, the physical and outer
/// legs and the total charge are as documented.
///
/// Returns the smaller of the two errors.
fn check<T: Scalar<Real = f64>, S: Sector>(
    psi: &State<T, S>,
    site: usize,
    gate: &Gate<T, S>,
    svd: &TruncSvdParams,
) -> f64 {
    let backend = NativeBackend::new();
    let label = format!("{:?}, site {site}, {svd:?}", psi.canonical_form());
    let dense_gate = densify_bsp(gate);
    let expected = apply_gate_dense(&full_state(psi), &dense_gate, site);
    assert!(expected.norm() > 1e-2, "{label}: the gated state vanishes");
    let mut errors = [0.0; 2];
    for (k, center) in [GateCenter::Left, GateCenter::Right]
        .into_iter()
        .enumerate()
    {
        let mut out = psi.clone();
        let error = out
            .apply_two_site_gate(&backend, site, gate, svd, center)
            .error;
        let actual = frobenius_distance(&full_state(&out), &expected);
        assert!(
            (error - actual).abs() < 1e-12,
            "{label} {center:?}: returned {error}, state error {actual}"
        );
        let mut dense = expanded(psi);
        let dense_error = dense
            .apply_two_site_gate(&backend, site, &dense_gate, svd, center)
            .error;
        assert!(
            (error - dense_error).abs() < 1e-12,
            "{label} {center:?}: returned {error}, dense {dense_error}"
        );

        let (form_center, bare, left) = match center {
            GateCenter::Left => (site, site + 1, false),
            GateCenter::Right => (site + 1, site, true),
        };
        let form = CanonicalForm::Mixed {
            center: form_center,
        };
        assert_eq!(*out.canonical_form(), form, "{label} {center:?}");
        assert!(
            is_isometric(&densify_bsp(out.site(bare)), left, 1e-12),
            "{label} {center:?}: site {bare}"
        );
        for j in 0..N {
            let (new, old) = (out.site(j).indices(), psi.site(j).indices());
            assert_eq!(new[1], old[1], "{label} {center:?}: physical leg {j}");
        }
        assert_eq!(out.site(0).indices()[0], psi.site(0).indices()[0]);
        assert_eq!(out.site(N - 1).indices()[2], psi.site(N - 1).indices()[2]);
        assert_eq!(
            total_charge(&out),
            total_charge(psi).fuse(gate.flux()),
            "{label} {center:?}: total charge"
        );
        errors[k] = error;
    }
    errors[0].min(errors[1])
}

fn check_untruncated<T: Scalar<Real = f64>, S: Sector>(spec: &Spec<S>) {
    let psi = state::<T, S>(spec, 7);
    for site in 0..N - 1 {
        let gate = gate(spec, site, S::identity(), 100 + site as u64);
        for psi in in_every_form(&psi) {
            assert_eq!(check(&psi, site, &gate, &NO_TRUNC), 0.0);
        }
    }
}

#[test]
fn untruncated_application_matches_the_dense_reference() {
    for charge_on_bond in [false, true] {
        check_untruncated::<f64, _>(&u1_spec(charge_on_bond));
        check_untruncated::<C64, _>(&u1_spec(charge_on_bond));
    }
    check_untruncated::<C64, _>(&z2_spec());
}

fn check_truncated<S: Sector>(spec: &Spec<S>) {
    let psi = state::<C64, S>(spec, 11);
    for site in 1..N - 2 {
        let gate = gate(spec, site, S::identity(), 200 + site as u64);
        for psi in in_every_form(&psi) {
            for svd in [cap(2), target_only(TruncErrTarget::Relative(0.3))] {
                let error = check(&psi, site, &gate, &svd);
                assert!(error > 1e-3, "{svd:?} must truncate, got {error}");
            }
        }
    }
}

#[test]
fn truncation_error_is_the_state_error_and_the_dense_one() {
    check_truncated(&u1_spec(false));
    check_truncated(&u1_spec(true));
    check_truncated(&z2_spec());
}

/// A raising or lowering gate gives the exact state in the shifted charge
/// sector.
#[test]
fn gate_of_nonzero_flux_shifts_the_total_charge() {
    for charge_on_bond in [false, true] {
        let spec = u1_spec(charge_on_bond);
        let psi = state::<f64, _>(&spec, 13);
        for site in 0..N - 1 {
            for flux in [-1, 1] {
                let gate = gate(&spec, site, U1Sector(flux), 300 + site as u64);
                for psi in [centered(&psi, site), psi.clone()] {
                    check(&psi, site, &gate, &NO_TRUNC);
                }
            }
        }
    }
}

/// Only the sites between the isometric ones and the pair are rewritten.
#[test]
fn moves_the_gauge_only_where_the_form_requires() {
    let spec = u1_spec(false);
    let base = state::<f64, _>(&spec, 17);
    let partial = CanonicalForm::Partial {
        left_end: 1,
        right_start: 4,
    };
    // (input, pair site, sites the gauge move must rewrite)
    type Case<'a> = (State<f64, U1Sector>, usize, &'a [usize]);
    let cases: [Case; 7] = [
        (base.clone(), 2, &[0, 1, 4]),
        (centered(&base, 2), 2, &[]),
        (centered(&base, 3), 2, &[]),
        (centered(&base, 0), 2, &[0, 1]),
        (centered(&base, 4), 1, &[3, 4]),
        (tagged(&base, 2, partial.clone()), 2, &[1]),
        (tagged(&base, 2, partial), 1, &[3]),
    ];
    for (psi, site, moved) in &cases {
        let gate = gate(&spec, *site, U1Sector(0), 19);
        let mut out = psi.clone();
        out.apply_two_site_gate(
            &NativeBackend::new(),
            *site,
            &gate,
            &NO_TRUNC,
            GateCenter::Left,
        );
        for j in (0..N).filter(|&j| j != *site && j != site + 1) {
            let (new, old) = (out.site(j), psi.site(j));
            let same = new.indices() == old.indices()
                && new.flux() == old.flux()
                && new.data().storage().data() == old.data().storage().data();
            let label = format!("{:?}, pair site {site}, site {j}", psi.canonical_form());
            assert_eq!(!same, moved.contains(&j), "{label}");
        }
    }
}

/// `norm` and `truncate` rely on the form the gate leaves, and
/// `canonicalize` moves the center away from it.
#[test]
fn result_works_with_the_other_mps_operations() {
    let backend = NativeBackend::new();
    let spec = u1_spec(false);
    let mut psi = state::<C64, _>(&spec, 23);
    let gate = gate(&spec, 2, U1Sector(0), 29);
    psi.apply_two_site_gate(&backend, 2, &gate, &cap(4), GateCenter::Right);
    let before = full_state(&psi);

    let norm = psi.norm::<C64, _>(&backend);
    assert!((norm - before.norm()).abs() < 1e-12, "norm {norm}");
    let overlap: C64 = inner(&backend, &psi, &psi);
    assert!((overlap - C64::new(norm * norm, 0.0)).norm() < 1e-12);

    let moved = full_state(&centered(&psi, 0));
    assert!(relative_frobenius(&moved, &before) < 1e-12);

    let error = psi.truncate(&backend, &TruncateParams::from(cap(2))).error;
    let actual = frobenius_distance(&full_state(&psi), &before);
    assert!(error > 1e-3, "fixture must actually truncate");
    assert!((error - actual).abs() < 1e-12, "{error} vs {actual}");
}

/// The method is one inherent method for both storages, so a path call
/// without type arguments is unambiguous.
#[test]
fn path_call_resolves_for_both_storages() {
    let backend = NativeBackend::new();
    let spec = u1_spec(false);
    let mut psi = state::<f64, _>(&spec, 31);
    let gate = gate(&spec, 1, U1Sector(0), 37);
    let mut dense = expanded(&psi);
    let dense_gate = densify_bsp(&gate);
    let center = GateCenter::Left;
    Mps::apply_two_site_gate(&mut psi, &backend, 1, &gate, &NO_TRUNC, center);
    Mps::apply_two_site_gate(&mut dense, &backend, 1, &dense_gate, &NO_TRUNC, center);
    let rel = relative_frobenius(&full_state(&psi), &dense_state(&dense));
    assert!(rel < 1e-12, "{rel}");
}

// ===========================================================================
// Rejected arguments
// ===========================================================================

/// Apply a gate at `site` of a U(1) chain tagged `form`. The gate fits sites
/// 0 and 1, except that `change` edits its `(sectors, direction)` legs.
fn apply_changed(
    site: usize,
    svd: &TruncSvdParams,
    form: CanonicalForm,
    change: impl FnOnce(&mut Vec<(Sectors<U1Sector>, Direction)>),
) {
    let spec = u1_spec(false);
    let mut psi = state::<f64, _>(&spec, 1);
    psi.set_canonical_form(form);
    let (l, r) = (&spec.phys[0], &spec.phys[1]);
    let mut specs = vec![
        (l.clone(), Out),
        (r.clone(), Out),
        (l.clone(), In),
        (r.clone(), In),
    ];
    change(&mut specs);
    let gate = random_bsp(legs(specs), U1Sector(0), || 1.0);
    psi.apply_two_site_gate(&NativeBackend::new(), site, &gate, svd, GateCenter::Left);
}

fn apply_changed_legs(change: impl FnOnce(&mut Vec<(Sectors<U1Sector>, Direction)>)) {
    apply_changed(0, &NO_TRUNC, CanonicalForm::Unknown, change);
}

/// The bond between the pair has the same dimension on both sites, but other
/// sectors.
#[test]
#[should_panic(expected = "pair contraction")]
fn panics_on_a_pair_that_does_not_share_its_bond() {
    let spec = u1_spec(false);
    let mut psi = state::<f64, _>(&spec, 1);
    let mut indices = psi.site(1).indices().to_vec();
    indices[0] = legs([(u1(&[(0, 1), (2, 1)]), Out)]).remove(0);
    *psi.site_mut(1) = BlockSparseTensor::zeros(indices, U1Sector(0));
    psi.set_canonical_form(CanonicalForm::Mixed { center: 0 });
    let gate = gate(&spec, 0, U1Sector(0), 1);
    psi.apply_two_site_gate(&NativeBackend::new(), 0, &gate, &NO_TRUNC, GateCenter::Left);
}

#[test]
fn the_gate_of_the_rejection_tests_is_accepted_unchanged() {
    apply_changed_legs(|_| ());
}

#[test]
#[should_panic(expected = "apply_two_site_gate: gate legs must be")]
fn panics_on_an_output_leg_with_foreign_sectors() {
    apply_changed_legs(|legs| legs[0].0 = u1(&[(0, 1), (2, 1)]));
}

#[test]
#[should_panic(expected = "apply_two_site_gate: gate legs must be")]
fn panics_on_an_output_leg_of_the_wrong_direction() {
    apply_changed_legs(|legs| legs[1].1 = In);
}

#[test]
#[should_panic(expected = "apply_two_site_gate: gate legs must be")]
fn panics_on_an_input_leg_with_foreign_sectors() {
    apply_changed_legs(|legs| legs[3].0 = u1(&[(0, 2), (1, 1)]));
}

#[test]
#[should_panic(expected = "apply_two_site_gate: gate shape must be")]
fn panics_on_swapped_gate_dimensions() {
    apply_changed_legs(|legs| {
        legs.swap(0, 1);
        legs.swap(2, 3);
    });
}

#[test]
#[should_panic(expected = "apply_two_site_gate: gate shape must be")]
fn panics_on_a_gate_of_the_wrong_rank() {
    apply_changed_legs(|legs| legs.truncate(3));
}

#[test]
#[should_panic(expected = "apply_two_site_gate: site 4 has no right neighbor")]
fn panics_on_the_last_site() {
    apply_changed(N - 1, &NO_TRUNC, CanonicalForm::Unknown, |_| ());
}

#[test]
#[should_panic(
    expected = "apply_two_site_gate: invalid truncation parameters: Invalid argument: chi_max"
)]
fn panics_on_zero_chi_max() {
    apply_changed(0, &cap(0), CanonicalForm::Unknown, |_| ());
}

#[test]
#[should_panic(
    expected = "apply_two_site_gate: invalid truncation parameters: Invalid argument: target_trunc_err"
)]
fn panics_on_a_nan_target() {
    let svd = target_only(TruncErrTarget::Relative(f64::NAN));
    apply_changed(0, &svd, CanonicalForm::Unknown, |_| ());
}

#[test]
#[should_panic(expected = "canonical form Mixed { center: 5 } is inconsistent with a chain")]
fn panics_on_a_center_outside_the_chain() {
    apply_changed(0, &NO_TRUNC, CanonicalForm::Mixed { center: N }, |_| ());
}
