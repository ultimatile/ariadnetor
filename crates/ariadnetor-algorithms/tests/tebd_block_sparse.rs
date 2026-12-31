//! Tests of the TEBD driver and stepper on block-sparse chains.
//!
//! The reference is the same evolution of the dense chain with the same
//! elements, which `tebd.rs` checks against dense propagators. The bond terms
//! are random Hermitian draws of identity flux, and neighboring sites differ
//! in dimension.

use ariadnetor_algorithms::tebd::{TebdError, TebdOps, TebdParams, TebdStepper, TimeStep, tebd};
use ariadnetor_algorithms::test_fixtures::dense_fixtures::{NO_TRUNC, distance, state_vector};
use ariadnetor_core::Scalar;
use ariadnetor_linalg::BlockSparseHostOps;
use ariadnetor_mps::{CanonicalForm, Mps, TensorChain, TruncErrTarget, TruncSvdParams};
use ariadnetor_tensor::test_fixtures::{
    densify_bsp, legs, random_bsp, random_mps_sites, u1_sectors as u1,
};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseLayout,
    DenseStorage, DenseTensor, Direction, QNIndex, U1Sector,
};
use num_complex::Complex;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use Direction::{In, Out};

type C64 = Complex<f64>;
type Term<T> = BlockSparseTensor<T, U1Sector>;
type State<T> = Mps<BlockSparseStorage<T>, BlockSparseLayout<U1Sector>>;
type Sectors = Vec<(U1Sector, usize)>;

const N: usize = 5;
const CHARGE: i32 = 3;

/// Charges 0 and 1 on every site, the latter twice on the odd ones.
fn phys(site: usize) -> Sectors {
    u1(&[(0, 1), (1, 1 + site % 2)])
}

fn random_element<T: Scalar<Real = f64>>(rng: &mut StdRng) -> T {
    let (re, im) = (rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5);
    T::from_real_imag(re, im)
}

/// Random state of unit norm and total charge [`CHARGE`], stored on the right
/// outer bond or in the flux of the last site.
fn state<T: Scalar<Real = f64>>(charge_on_bond: bool, seed: u64) -> State<T> {
    let (end, flux) = if charge_on_bond {
        (CHARGE, 0)
    } else {
        (0, CHARGE)
    };
    let bonds = [
        u1(&[(0, 1)]),
        u1(&[(0, 1), (1, 1)]),
        u1(&[(0, 1), (1, 2), (2, 2)]),
        u1(&[(0, 1), (1, 2), (2, 2), (3, 1)]),
        u1(&[(2, 2), (3, 1)]),
        u1(&[(end, 1)]),
    ];
    let phys: Vec<_> = (0..N).map(phys).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    let flux = |j| U1Sector(if j == N - 1 { flux } else { 0 });
    let mut psi = Mps::from_sites(random_mps_sites(&phys, &bonds, flux, || {
        random_element(&mut rng)
    }));
    let scale = 1.0 / state_vector(&expanded(&psi)).norm();
    psi.site_mut(0).scale(T::from_real_imag(scale, 0.0));
    psi
}

fn term_legs(bond: usize) -> Vec<QNIndex<U1Sector>> {
    legs([
        (phys(bond), Out),
        (phys(bond + 1), Out),
        (phys(bond), In),
        (phys(bond + 1), In),
    ])
}

/// `(a + a^H) / 2` for a random `a` per bond.
fn bond_terms<T: Scalar<Real = f64>>(seed: u64) -> Vec<Term<T>> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..N - 1)
        .map(|bond| {
            let a: Term<T> = random_bsp(term_legs(bond), U1Sector(0), || random_element(&mut rng));
            let adjoint = a.dagger().permute(&[2, 3, 0, 1]).expect("permute");
            BlockSparseTensor::from_block_fn(term_legs(bond), U1Sector(0), |coord, _| {
                let block = |t: &Term<T>| t.block_data(coord).expect("allowed block").to_vec();
                block(&a)
                    .into_iter()
                    .zip(block(&adjoint))
                    .map(|(x, y)| (x + y).scale_real(0.5))
                    .collect()
            })
        })
        .collect()
}

/// The dense chain with the same elements and the same form.
fn expanded<T: Scalar>(psi: &State<T>) -> Mps<DenseStorage<T>, DenseLayout> {
    let mut dense = Mps::from_sites(psi.sites().iter().map(densify_bsp).collect());
    dense.set_canonical_form(psi.canonical_form().clone());
    dense
}

fn expanded_vector<T: Scalar>(psi: &State<T>) -> DenseTensor<T> {
    state_vector(&expanded(psi))
}

/// The left outer bond of every chain here has charge zero.
fn total_charge<T: Scalar>(psi: &State<T>) -> i32 {
    let end = psi.site(N - 1).indices()[2].sector(0).0;
    psi.sites().iter().map(|site| site.flux().0).sum::<i32>() + end
}

fn truncations() -> [TruncSvdParams; 3] {
    [
        NO_TRUNC,
        TruncSvdParams {
            chi_max: Some(3),
            target_trunc_err: None,
        },
        TruncSvdParams {
            chi_max: None,
            target_trunc_err: Some(TruncErrTarget::Relative(0.05)),
        },
    ]
}

/// Step the block-sparse and the dense chain side by side, and compare the
/// norms, the truncation errors, their totals and the states after every
/// step. The total charge must stay the same, and a truncating run must
/// discard something.
fn check_against_dense<T: Scalar<Real = f64>>(time_step: TimeStep) {
    let terms = bond_terms::<T>(100);
    let dense_terms: Vec<_> = terms.iter().map(densify_bsp).collect();
    for charge_on_bond in [false, true] {
        for trunc in truncations() {
            let label = format!("{time_step:?}, {trunc:?}, on bond: {charge_on_bond}");
            let mut psi = state::<T>(charge_on_bond, 7);
            let mut dense_psi = expanded(&psi);
            let mut stepper =
                TebdStepper::new(&mut psi, &terms, time_step, trunc.clone()).expect("stepper");
            let mut dense =
                TebdStepper::new(&mut dense_psi, &dense_terms, time_step, trunc.clone())
                    .expect("dense stepper");
            for step in 0..4 {
                let record = stepper.step().expect("step");
                let expected = dense.step().expect("dense step");
                assert_eq!(record.step, step, "{label}");
                assert!(
                    (record.norm - expected.norm).abs() < 1e-12
                        && (record.trunc_err_sum - expected.trunc_err_sum).abs() < 1e-12,
                    "{label}: {record:?} vs {expected:?}"
                );
                assert_eq!(record.max_bond, stepper.state().max_bond_dim(), "{label}");
                let err = distance(
                    &expanded_vector(stepper.state()),
                    &state_vector(dense.state()),
                );
                assert!(err < 1e-11, "{label}, step {step}: state error {err}");
                assert_eq!(total_charge(stepper.state()), CHARGE, "{label}");
                assert_eq!(
                    *stepper.state().canonical_form(),
                    CanonicalForm::Mixed { center: 0 }
                );
                let (norms, errors) = (stepper.norm_product(), stepper.total_trunc_err());
                assert!(
                    (norms - dense.norm_product()).abs() < 1e-11
                        && (errors - dense.total_trunc_err()).abs() < 1e-11,
                    "{label}, step {step}: norm product {norms}, total error {errors}"
                );
            }
            let truncates = trunc.chi_max.is_some() || trunc.target_trunc_err.is_some();
            let discarded = stepper.total_trunc_err();
            assert_eq!(discarded > 1e-3, truncates, "{label}: {discarded}");
        }
    }
}

#[test]
fn real_time_evolution_matches_the_dense_one() {
    check_against_dense::<C64>(TimeStep::Real(0.1));
}

#[test]
fn imaginary_time_evolution_matches_the_dense_one() {
    check_against_dense::<C64>(TimeStep::Imaginary(0.1));
    check_against_dense::<f64>(TimeStep::Imaginary(0.1));
}

/// One `tebd` call is the steps of a stepper.
#[test]
fn driver_runs_the_steps_of_the_stepper() {
    let terms = bond_terms::<C64>(100);
    let [_, trunc, _] = truncations();
    let params = params(TimeStep::Real(0.1), trunc.clone());
    let (mut by_call, mut by_step) = (state(false, 7), state(false, 7));
    let records = tebd(&mut by_call, &terms, &params).expect("tebd");
    assert_eq!(records.len(), params.n_steps);
    let mut stepper =
        TebdStepper::new(&mut by_step, &terms, params.time_step, trunc).expect("stepper");
    for expected in &records {
        let record = stepper.step().expect("step");
        assert_eq!(record.step, expected.step);
        assert_eq!(record.max_bond, expected.max_bond);
        assert_eq!(record.norm, expected.norm);
        assert_eq!(record.trunc_err_sum, expected.trunc_err_sum);
    }
    assert_unchanged(&by_call, &by_step);
}

// ===========================================================================
// Errors
// ===========================================================================

fn params(time_step: TimeStep, trunc: TruncSvdParams) -> TebdParams {
    TebdParams {
        time_step,
        n_steps: 2,
        trunc,
    }
}

fn assert_unchanged<T: Scalar + PartialEq>(out: &State<T>, psi: &State<T>) {
    assert_eq!(out.canonical_form(), psi.canonical_form());
    assert_eq!(out.len(), psi.len());
    for (j, (a, b)) in out.sites().iter().zip(psi.sites()).enumerate() {
        assert!(
            a.indices() == b.indices()
                && a.flux() == b.flux()
                && a.data().storage().data() == b.data().storage().data(),
            "site {j} differs"
        );
    }
}

/// The error of [`TebdStepper::new`] and of [`tebd`], which must agree and
/// leave the state as it was.
fn rejected<T: Scalar + PartialEq>(
    psi: &State<T>,
    terms: &[Term<T>],
    params: &TebdParams,
) -> TebdError {
    let mut out = psi.clone();
    let Err(err) = tebd(&mut out, terms, params) else {
        panic!("must be rejected");
    };
    assert_unchanged(&out, psi);
    let Err(stepper_err) =
        TebdStepper::new(&mut out, terms, params.time_step, params.trunc.clone())
    else {
        panic!("must be rejected by the stepper too");
    };
    assert_eq!(format!("{stepper_err:?}"), format!("{err:?}"));
    assert_unchanged(&out, psi);
    err
}

/// The exponential alone would accept a term whose output legs carry the
/// charges shifted by `+1` and `-1`, which cancel in every fused sector, and
/// one whose two legs of the left site carry the same shift. Both, and a leg
/// of the wrong direction, are rejected for the legs.
#[test]
fn rejects_a_bond_term_whose_legs_do_not_match_its_sites() {
    let psi = state::<C64>(false, 3);
    let shifted = |site, by| -> Sectors {
        phys(site)
            .into_iter()
            .map(|(U1Sector(q), d)| (U1Sector(q + by), d))
            .collect()
    };
    let bond = 1;
    let (l, r) = (phys(bond), phys(bond + 1));
    let expected = format!("{:?}", term_legs(bond));
    for specs in [
        [
            (shifted(bond, 1), Out),
            (shifted(bond + 1, -1), Out),
            (l.clone(), In),
            (r.clone(), In),
        ],
        [
            (shifted(bond, 7), Out),
            (r.clone(), Out),
            (shifted(bond, 7), In),
            (r.clone(), In),
        ],
        [(l.clone(), In), (r.clone(), Out), (l, In), (r, In)],
    ] {
        let wrong = legs(specs);
        let mut terms = bond_terms::<C64>(100);
        terms[bond] = BlockSparseTensor::zeros(wrong.clone(), U1Sector(0));
        match rejected(&psi, &terms, &params(TimeStep::Real(0.1), NO_TRUNC)) {
            TebdError::BondTermLegs {
                bond: 1,
                expected: e,
                found,
            } => {
                assert_eq!(e, expected);
                assert_eq!(found, format!("{wrong:?}"));
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn rejects_a_bond_term_that_changes_the_charge() {
    let psi = state::<C64>(false, 3);
    let mut terms = bond_terms::<C64>(100);
    terms[2] = random_bsp(term_legs(2), U1Sector(1), || C64::new(1.0, 0.0));
    for time_step in [TimeStep::Real(0.1), TimeStep::Imaginary(0.1)] {
        let err = rejected(&psi, &terms, &params(time_step, NO_TRUNC));
        assert!(
            matches!(err, TebdError::GateConstruction { bond: 2, .. }),
            "{err:?}"
        );
    }
}

#[test]
fn rejects_a_bond_term_that_is_not_hermitian() {
    let psi = state::<C64>(false, 3);
    let mut terms = bond_terms::<C64>(100);
    // Hopping from site 1 to site 0 without its adjoint.
    let hop = BlockCoord(vec![1, 0, 0, 1]);
    terms[0].block_data_mut(&hop).expect("allowed block")[0] += C64::new(1.0, 0.0);
    for time_step in [TimeStep::Real(0.1), TimeStep::Imaginary(0.1)] {
        let err = rejected(&psi, &terms, &params(time_step, NO_TRUNC));
        assert!(
            matches!(err, TebdError::GateConstruction { bond: 0, .. }),
            "{err:?}"
        );
    }
}

#[test]
fn rejects_wrong_counts_and_shapes() {
    let psi = state::<C64>(false, 3);
    let terms = bond_terms::<C64>(100);
    let p = params(TimeStep::Real(0.1), NO_TRUNC);

    let one_site = Mps::from_sites(vec![psi.site(0).clone()]);
    let err = rejected(&one_site, &[], &p);
    assert!(
        matches!(err, TebdError::TooFewSites { n_sites: 1 }),
        "{err:?}"
    );

    let err = rejected(&psi, &terms[..3], &p);
    assert!(
        matches!(
            err,
            TebdError::LengthMismatch {
                bonds: 4,
                bond_terms: 3
            }
        ),
        "{err:?}"
    );

    // Bond 0 joins dimensions (2, 3); the term of bond 1 is (3, 2).
    let mut swapped = terms;
    swapped[0] = swapped[1].clone();
    match rejected(&psi, &swapped, &p) {
        TebdError::BondTermShape {
            bond: 0,
            expected: [2, 3, 2, 3],
            found,
        } => assert_eq!(found, [3, 2, 3, 2]),
        other => panic!("{other:?}"),
    }
}

/// The dispatch method below [`TebdStepper::new`], which checks the shape
/// first and returns an error.
#[test]
#[should_panic(expected = "shape of the term on bond 0")]
fn bond_gate_panics_on_a_term_of_the_wrong_shape() {
    let psi = state::<C64>(false, 3);
    let _ = psi.bond_gate_k(0, &bond_terms(100)[1], TimeStep::Real(0.1), 0.05);
}

#[test]
fn rejects_invalid_parameters() {
    let detail = |err| match err {
        TebdError::InvalidParams { detail } => detail,
        other => panic!("expected InvalidParams, got {other:?}"),
    };
    let psi = state::<C64>(false, 3);
    let terms = bond_terms::<C64>(100);
    let empty = TruncSvdParams {
        chi_max: Some(0),
        target_trunc_err: None,
    };
    let err = rejected(&psi, &terms, &params(TimeStep::Real(0.1), empty));
    assert_eq!(detail(err), "trunc.chi_max must be > 0 if Some");

    let real = state::<f64>(false, 3);
    let p = params(TimeStep::Real(0.1), NO_TRUNC);
    let err = rejected(&real, &bond_terms::<f64>(100), &p);
    assert_eq!(
        detail(err),
        "a real-time step requires a complex scalar type"
    );
}

/// A state with zero elements, and one whose last site has no block that its
/// flux allows, so that nothing is stored for it.
#[test]
fn a_vanishing_state_breaks_down_in_the_first_step() {
    let terms = bond_terms::<C64>(100);
    let mut zero = state::<C64>(false, 3);
    zero.site_mut(2).scale(C64::new(0.0, 0.0));
    let mut blockless = state::<C64>(false, 3);
    let indices = blockless.site(N - 1).indices().to_vec();
    *blockless.site_mut(N - 1) = BlockSparseTensor::zeros(indices, U1Sector(99));
    assert_eq!(blockless.site(N - 1).num_blocks(), 0);
    for psi in [zero, blockless] {
        for trunc in truncations() {
            let p = params(TimeStep::Imaginary(0.1), trunc);
            let err = tebd(&mut psi.clone(), &terms, &p).expect_err("no norm to restore");
            assert!(
                matches!(err, TebdError::NormBreakdown { step: 0 }),
                "{err:?}"
            );
        }
    }
}
