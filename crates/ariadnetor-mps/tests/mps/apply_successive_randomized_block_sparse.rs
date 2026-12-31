//! Fixed-rank `ApplyMethod::SuccessiveRandomized` on block-sparse chains.

use ariadnetor_core::{Complex, Scalar, try_real_from_f64};
use ariadnetor_mps::{
    ApplyError, ApplyMethod, CanonicalForm, Mpo, Mps, SuccessiveRandomizedParams, TensorChain,
    TruncateParams, apply, apply_with_method, braket, inner,
};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::{densify_bsp, legs};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseTensor, Direction, Sector,
    U1Sector, Z2Sector,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use super::helpers::{
    apply_ok, cap, densify, fixed_rank_src_params, is_isometric, relative_frobenius,
};

use Direction::{In, Out};

type Site<T, S> = BlockSparseTensor<T, S>;
type State<T, S> = Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>;
type Operator<T, S> = Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>;

// ===========================================================================
// Fixtures
// ===========================================================================

/// Shape and charges of a random MPO-MPS pair.
struct Spec<'a, S> {
    n: usize,
    phys: &'a [(S, usize)],
    /// Output leg of the MPO.
    out: &'a [(S, usize)],
    bond: &'a [(S, usize)],
    op_bond: &'a [(S, usize)],
    /// Charges of the left and the right outer bond.
    ends: (S, S),
    op_ends: (S, S),
    /// One site, and the flux that it carries.
    flux: (usize, S),
    op_flux: (usize, S),
}

/// Six spin-1/2 sites with the total charge 2 on the right outer bond.
fn u1_spec<'a>() -> Spec<'a, U1Sector> {
    let zero = U1Sector(0);
    Spec {
        n: 6,
        phys: &[(U1Sector(0), 1), (U1Sector(1), 1)],
        out: &[(U1Sector(0), 1), (U1Sector(1), 1)],
        bond: &[(U1Sector(0), 2), (U1Sector(1), 2), (U1Sector(2), 2)],
        op_bond: &[(U1Sector(-1), 1), (U1Sector(0), 2), (U1Sector(1), 1)],
        ends: (zero, U1Sector(2)),
        op_ends: (zero, zero),
        flux: (0, zero),
        op_flux: (0, zero),
    }
}

fn scalar<T: Scalar>(re: f64, im: f64) -> T {
    let real = |x| try_real_from_f64::<T>(x).expect("representable");
    T::from_real_imag(real(re), real(im))
}

fn random_pair<T: Scalar, S: Sector>(
    spec: &Spec<'_, S>,
    seed: u64,
) -> (Operator<T, S>, State<T, S>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut random_site = |indices, flux: &(usize, S), j: usize| {
        let flux = if flux.0 == j {
            flux.1.clone()
        } else {
            S::identity()
        };
        Site::from_block_fn(legs(indices), flux, |_, shape| {
            (0..shape.iter().product())
                .map(|_| scalar(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
                .collect()
        })
    };
    let bond = |j: usize, inner: &[(S, usize)], ends: &(S, S)| {
        if j == 0 {
            vec![(ends.0.clone(), 1)]
        } else if j == spec.n {
            vec![(ends.1.clone(), 1)]
        } else {
            inner.to_vec()
        }
    };
    let phys = || spec.phys.to_vec();
    let psi = (0..spec.n)
        .map(|j| {
            let (l, r) = (
                bond(j, spec.bond, &spec.ends),
                bond(j + 1, spec.bond, &spec.ends),
            );
            random_site(vec![(l, Out), (phys(), Out), (r, In)], &spec.flux, j)
        })
        .collect();
    let op = (0..spec.n)
        .map(|j| {
            let (l, r) = (
                bond(j, spec.op_bond, &spec.op_ends),
                bond(j + 1, spec.op_bond, &spec.op_ends),
            );
            let indices = vec![(l, Out), (phys(), In), (spec.out.to_vec(), Out), (r, In)];
            random_site(indices, &spec.op_flux, j)
        })
        .collect();
    (Mpo::from_sites(op), Mps::from_sites(psi))
}

/// Product state of alternating charges 0 and 1, whose site `j` has the
/// amplitude `amplitude(j)`, and the identity MPO. The bond charge counts the
/// ones.
fn product_pair<T: Scalar>(
    n: usize,
    amplitude: impl Fn(usize) -> f64,
) -> (Operator<T, U1Sector>, State<T, U1Sector>) {
    let one = |q: usize| vec![(U1Sector(i32::try_from(q).expect("small charge")), 1)];
    let phys = || vec![(U1Sector(0), 1), (U1Sector(1), 1)];
    let site = |indices, x: f64| {
        Site::from_block_fn(legs(indices), U1Sector(0), |_, _| vec![scalar(x, 0.0)])
    };
    let psi = (0..n)
        .map(|j| {
            let indices = vec![(one(j / 2), Out), (phys(), Out), (one(j.div_ceil(2)), In)];
            site(indices, amplitude(j))
        })
        .collect();
    let op = (0..n)
        .map(|_| {
            let indices = vec![(one(0), Out), (phys(), In), (phys(), Out), (one(0), In)];
            site(indices, 1.0)
        })
        .collect();
    (Mpo::from_sites(op), Mps::from_sites(psi))
}

fn src(output_dim: usize) -> ApplyMethod {
    ApplyMethod::SuccessiveRandomized(fixed_rank_src_params(output_dim, 1))
}

fn run<T: Scalar, S: Sector>(
    (op, psi): &(Operator<T, S>, State<T, S>),
    method: ApplyMethod,
) -> State<T, S> {
    apply_ok(&NativeBackend::new(), op, psi, None, method)
}

fn exact<T: Scalar, S: Sector>((op, psi): &(Operator<T, S>, State<T, S>)) -> State<T, S> {
    apply(&NativeBackend::new(), op, psi, None)
}

fn vector<T: Scalar, S: Sector>(psi: &State<T, S>) -> DenseTensor<T> {
    let sites = psi.sites().iter().map(densify_bsp).collect();
    densify(&NativeBackend::new(), &Mps::from_sites(sites))
}

fn error<T: Scalar, S: Sector>(a: &State<T, S>, b: &State<T, S>) -> f64 {
    relative_frobenius(&vector(a), &vector(b))
}

/// The state with site `j` multiplied by `factor`.
fn scaled<T: Scalar, S: Sector>(psi: &State<T, S>, j: usize, factor: T) -> State<T, S> {
    let mut psi = psi.clone();
    psi.site_mut(j).scale(factor);
    psi
}

// ===========================================================================
// Accuracy
// ===========================================================================

/// Exact when no rank is requested below that of the product, on the legs
/// that the lossless method gives, and with no bond above the clamps.
fn check_full_rank<T: Scalar, S: Sector>(label: &str, spec: &Spec<'_, S>, tol: f64) {
    let pair = random_pair::<T, S>(spec, 5);
    let expected = exact(&pair);
    let out = run(&pair, src(usize::MAX));
    let err = error(&out, &expected);
    assert!(err < tol, "{label}: error {err:e}");

    let n = spec.n;
    assert_eq!(
        out.site(0).indices()[0].blocks(),
        expected.site(0).indices()[0].blocks(),
        "{label}: left outer bond"
    );
    assert_eq!(
        out.site(n - 1).indices()[2].blocks(),
        expected.site(n - 1).indices()[2].blocks(),
        "{label}: right outer bond"
    );
    for j in 0..n {
        let (site, reference) = (out.site(j), expected.site(j));
        assert_eq!(site.indices()[1].blocks(), reference.indices()[1].blocks());
        for (leg, other) in site.indices().iter().zip(reference.indices()) {
            assert_eq!(leg.direction(), other.direction());
        }
        if j > 0 {
            let product_bond = pair.0.site(j).shape()[0] * pair.1.site(j).shape()[0];
            let (bond, rows) = (site.shape()[0], site.shape()[1] * site.shape()[2]);
            assert!(
                bond <= product_bond.min(rows),
                "{label}: bond {bond} at {j}"
            );
        }
    }
}

#[test]
fn full_rank_is_exact_for_every_scalar() {
    check_full_rank::<f64, _>("f64", &u1_spec(), 1e-10);
    check_full_rank::<f32, _>("f32", &u1_spec(), 1e-3);
    check_full_rank::<Complex<f64>, _>("complex", &u1_spec(), 1e-10);
}

#[test]
fn full_rank_is_exact_for_a_wide_physical_leg() {
    let spec = Spec {
        n: 4,
        phys: &[(U1Sector(-1), 1), (U1Sector(0), 2), (U1Sector(2), 1)],
        out: &[(U1Sector(-1), 1), (U1Sector(0), 2), (U1Sector(2), 1)],
        ends: (U1Sector(0), U1Sector(1)),
        ..u1_spec()
    };
    check_full_rank::<f64, _>("three sectors", &spec, 1e-10);
}

/// The charge of the product can sit on a site or on an outer bond, of the
/// state and of the MPO.
#[test]
fn full_rank_is_exact_wherever_the_charge_sits() {
    let sites = Spec {
        flux: (1, U1Sector(1)),
        op_flux: (2, U1Sector(1)),
        ..u1_spec()
    };
    check_full_rank::<f64, _>("sites", &sites, 1e-10);
    let bonds = Spec {
        ends: (U1Sector(1), U1Sector(2)),
        op_ends: (U1Sector(1), U1Sector(1)),
        ..u1_spec()
    };
    check_full_rank::<f64, _>("outer bonds", &bonds, 1e-10);
}

#[test]
fn full_rank_is_exact_for_z2() {
    let z = Z2Sector::new;
    let spec = Spec {
        n: 6,
        phys: &[(z(0), 1), (z(1), 1)],
        out: &[(z(0), 1), (z(1), 1)],
        bond: &[(z(0), 2), (z(1), 2)],
        op_bond: &[(z(0), 2), (z(1), 2)],
        ends: (z(0), z(1)),
        op_ends: (z(0), z(0)),
        flux: (1, z(1)),
        op_flux: (3, z(1)),
    };
    check_full_rank::<f64, _>("Z2", &spec, 1e-10);
    check_full_rank::<Complex<f64>, _>("Z2 complex", &spec, 1e-10);
}

/// An MPO from spins 1/2 to a leg of dimension 4.
#[test]
fn full_rank_is_exact_for_a_different_output_leg() {
    let spec = Spec {
        out: &[(U1Sector(0), 1), (U1Sector(1), 3)],
        ..u1_spec()
    };
    check_full_rank::<f64, _>("output leg", &spec, 1e-10);
}

#[test]
fn short_chains_are_exact() {
    let one = Spec {
        n: 1,
        ends: (U1Sector(0), U1Sector(1)),
        ..u1_spec()
    };
    check_full_rank::<f64, _>("one site", &one, 1e-14);
    // The total charge 1 of two spins allows two configurations.
    check_full_rank::<f64, _>("two sites", &Spec { n: 2, ..one }, 1e-12);
}

#[test]
fn low_rank_result_is_canonical_and_near_the_best_one() {
    let pair = random_pair::<f64, _>(&u1_spec(), 5);
    let expected = exact(&pair);
    let out = run(&pair, src(4));
    assert_eq!(out.max_bond_dim(), 4);
    assert_eq!(out.canonical_form(), &CanonicalForm::Mixed { center: 0 });
    for j in 1..out.len() {
        let site = densify_bsp(out.site(j));
        assert!(is_isometric(&site, false, 1e-12), "site {j}");
    }

    let backend = NativeBackend::new();
    let truncate = TruncateParams::from(cap(4));
    let (op, psi) = &pair;
    let best = apply(&backend, op, psi, Some(&truncate));
    let (err, best_err) = (error(&out, &expected), error(&best, &expected));
    assert!(best_err > 1e-3, "the rank must be too low: {best_err:e}");
    assert!(err < 3.0 * best_err, "error {err:e}, best {best_err:e}");
}

#[test]
fn max_dim_limits_the_rank() {
    let pair = random_pair::<f64, _>(&u1_spec(), 5);
    let method = ApplyMethod::SuccessiveRandomized(SuccessiveRandomizedParams {
        max_dim: Some(3),
        ..fixed_rank_src_params(5, 1)
    });
    assert_eq!(run(&pair, method).max_bond_dim(), 3);
}

#[test]
fn finishing_pass_truncates() {
    let (op, psi) = random_pair::<f64, _>(&u1_spec(), 5);
    let params = TruncateParams {
        center: Some(2),
        ..cap(2).into()
    };
    let out = apply_ok(&NativeBackend::new(), &op, &psi, Some(&params), src(6));
    assert_eq!(out.max_bond_dim(), 2);
    assert_eq!(out.canonical_form(), &CanonicalForm::Mixed { center: 2 });
}

/// The result is an ordinary chain for the other operations.
#[test]
fn result_passes_through_the_other_operations() {
    let backend = NativeBackend::new();
    let pair = random_pair::<f64, _>(&u1_spec(), 5);
    let (op, _) = &pair;
    let expected = exact(&pair);
    let mut out = run(&pair, src(usize::MAX));

    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-9 * b.abs(), "{a} and {b}");
    close(
        inner(&backend, &out, &out),
        inner(&backend, &expected, &expected),
    );
    close(
        braket(&backend, &out, op, &out),
        braket(&backend, &expected, op, &expected),
    );
    let twice = apply(&backend, op, &expected, None);
    let again = apply_ok(&backend, op, &out, None, src(usize::MAX));
    assert!(error(&again, &twice) < 1e-9);

    out.canonicalize(&backend, 3);
    assert!(error(&out, &expected) < 1e-10);
    out.truncate(&backend, &cap(1000).into());
    assert!(error(&out, &expected) < 1e-10);
}

#[test]
fn seed_determines_the_result() {
    let pair = random_pair::<f64, _>(&u1_spec(), 5);
    let with_seed = |seed| {
        run(
            &pair,
            ApplyMethod::SuccessiveRandomized(fixed_rank_src_params(3, seed)),
        )
    };
    let elements = |psi: &State<f64, U1Sector>| -> Vec<Vec<f64>> {
        let sites = psi.sites().iter();
        sites.map(|s| s.data().storage().data().to_vec()).collect()
    };
    let first = with_seed(7);
    assert_eq!(elements(&first), elements(&with_seed(7)));
    let distance = error(&with_seed(8), &first);
    assert!(distance > 1e-6, "seeds 7 and 8 differ by {distance:e}");
}

// ===========================================================================
// Range of the scalar
// ===========================================================================

/// Without the normalization, a sketch column is a product of one Gaussian per
/// site and underflows. The physical leg has one sector of dimension 2, so a
/// sketch of zeros would leave the direction of each site undetermined.
#[test]
fn long_chain_keeps_the_sketch_in_range() {
    let zero = |dim| vec![(U1Sector(0), dim)];
    let site = Site::from_block_fn(
        legs([(zero(1), Out), (zero(2), Out), (zero(1), In)]),
        U1Sector(0),
        |_, _| vec![0.6_f32, 0.8],
    );
    let identity = Site::from_block_fn(
        legs([(zero(1), Out), (zero(2), In), (zero(2), Out), (zero(1), In)]),
        U1Sector(0),
        |_, _| vec![1.0, 0.0, 0.0, 1.0],
    );
    let psi = Mps::from_sites(vec![site; 200]);
    let out = run(&(Mpo::from_sites(vec![identity; 200]), psi.clone()), src(1));
    let overlap: f32 = inner(&NativeBackend::new(), &psi, &out);
    assert!((overlap - 1.0).abs() < 1e-3, "overlap {overlap}");
}

/// The norm of the right half is 1e-400 and that of the left half 1e400. With
/// a power of two taken out of each site, that of the right half is still
/// 1.6^400, outside the range of `f32`.
#[test]
fn halves_outside_the_range_are_combined() {
    let n = 800;
    let pair = product_pair::<f32>(n, |j| if j < n / 2 { 10.0 } else { 0.1 });
    let out = run(&pair, src(2));
    let (_, unit) = product_pair::<f32>(n, |_| 1.0);
    let overlap: f32 = inner(&NativeBackend::new(), &unit, &out);
    assert!((overlap - 1.0).abs() < 1e-3, "overlap {overlap}");
}

/// At every site `j`, the product of the MPO and the MPS leaves the range,
/// while the other sites make up for it.
#[test]
fn products_of_two_sites_outside_the_range_are_combined() {
    let (_, unit) = product_pair::<f64>(3, |_| 1.0);
    for factor in [1e-200, 1e200] {
        for j in 0..3 {
            let amplitude = |i| if i == j { factor } else { 1.0 / factor };
            let (mut op, psi) = product_pair::<f64>(3, amplitude);
            op.site_mut(j).scale(factor);
            let out = run(&(op, psi), src(1));
            let overlap: f64 = inner(&NativeBackend::new(), &unit, &out);
            assert!((overlap - 1.0).abs() < 1e-10, "site {j}: overlap {overlap}");
        }
    }
}

/// The power of two taken from the right part, near 10 to the power of 799, is
/// outside the range. It must leave a first site of zeros as it is.
#[test]
fn zero_times_an_unrepresentable_factor_is_zero() {
    let (op, psi) = product_pair::<f64>(800, |j| if j == 0 { 0.0 } else { 10.0 });
    let out = run(&(op, psi), src(2));
    assert_eq!(out.norm(&NativeBackend::new()), 0.0);
}

#[test]
fn elements_near_the_end_of_the_range_are_exact() {
    let (op, psi) = random_pair::<f64, _>(&u1_spec(), 5);
    let expected = exact(&(op.clone(), psi.clone()));
    for factor in [1e-280, 1e-200, 1e200, 1e280] {
        for j in [0, 5] {
            let pair = (op.clone(), scaled(&psi, j, factor));
            let out = run(&pair, src(usize::MAX));
            let err = error(&scaled(&out, 0, factor.recip()), &expected);
            assert!(err < 1e-10, "site {j} times {factor:e}: error {err:e}");
        }
    }
}

// ===========================================================================
// Products that vanish
// ===========================================================================

#[test]
fn zero_site_gives_the_zero_state() {
    let (op, psi) = random_pair::<f64, _>(&u1_spec(), 5);
    for j in 0..psi.len() {
        let out = run(&(op.clone(), scaled(&psi, j, 0.0)), src(4));
        assert_eq!(out.norm(&NativeBackend::new()), 0.0, "zero site {j}");
    }
}

/// A total charge that six spins cannot carry leaves some site without any
/// block.
#[test]
fn forbidden_charge_gives_the_zero_state() {
    let spec = Spec {
        ends: (U1Sector(0), U1Sector(9)),
        ..u1_spec()
    };
    let pair = random_pair::<f64, _>(&spec, 5);
    let backend = NativeBackend::new();
    assert_eq!(exact(&pair).norm(&backend), 0.0);
    let truncate = TruncateParams::from(cap(4));
    let finished = apply_ok(&backend, &pair.0, &pair.1, Some(&truncate), src(4));
    assert_eq!(finished.norm(&backend), 0.0);
    let out = run(&pair, src(4));
    assert_eq!(out.norm(&backend), 0.0);
    // A bond of `out` has dimension zero, which a second apply accepts.
    assert!(out.sites().iter().any(|site| site.shape()[0] == 0));
    let again = run(&(pair.0, out), src(4));
    assert_eq!(again.norm(&backend), 0.0);
}

// ===========================================================================
// Errors
// ===========================================================================

fn assert_non_finite<T: Scalar, S: Sector>(
    (op, psi): (Operator<T, S>, State<T, S>),
    expected_site: usize,
) {
    let result = apply_with_method(&NativeBackend::new(), &op, &psi, None, src(4));
    let Err(ApplyError::NonFinite { site, norm }) = result else {
        panic!("expected ApplyError::NonFinite");
    };
    assert_eq!(site, expected_site);
    assert!(!norm.is_finite());
}

#[test]
fn non_finite_element_is_an_error_at_every_site() {
    let (op, psi) = random_pair::<f64, _>(&u1_spec(), 5);
    for bad in [f64::NAN, f64::INFINITY] {
        for j in 0..psi.len() {
            assert_non_finite((op.clone(), scaled(&psi, j, bad)), j);
            let mut op = op.clone();
            op.site_mut(j).scale(bad);
            assert_non_finite((op, psi.clone()), j);
        }
    }
    let single = Spec {
        n: 1,
        ends: (U1Sector(0), U1Sector(1)),
        ..u1_spec()
    };
    let (op, psi) = random_pair::<f64, _>(&single, 5);
    assert_non_finite((op, scaled(&psi, 0, f64::NAN)), 0);
}

/// The state has no element that the infinite block of the MPO acts on.
#[test]
fn non_finite_element_outside_the_product_is_an_error() {
    let (mut op, psi) = product_pair::<f64>(4, |_| 1.0);
    let site = op.site_mut(1);
    // Site 1 of the state has the charge 1.
    let unused = site.block_metas()[0].coord.clone();
    site.block_data_mut(&unused).expect("stored block")[0] = f64::INFINITY;
    assert_non_finite((op, psi), 1);
}

/// The two elements of the result are finite, but their norm is not.
#[test]
fn overflow_of_the_norm_alone_is_accepted() {
    let zero = |dim| vec![(U1Sector(0), dim)];
    let psi = Site::from_block_fn(
        legs([(zero(1), Out), (zero(2), Out), (zero(1), In)]),
        U1Sector(0),
        |_, _| vec![1.4e308_f64; 2],
    );
    let op = Site::from_block_fn(
        legs([(zero(1), Out), (zero(2), In), (zero(2), Out), (zero(1), In)]),
        U1Sector(0),
        |_, _| vec![1.0, 0.0, 0.0, 1.0],
    );
    assert!(psi.norm().is_infinite());
    let out = run(
        &(Mpo::from_sites(vec![op]), Mps::from_sites(vec![psi])),
        src(1),
    );
    assert_eq!(out.site(0).data().storage().data(), &[1.4e308; 2]);
}

/// The only element of the first site is 1e400 or 1e800.
#[test]
fn overflow_of_an_element_is_an_error() {
    for n in [1, 4] {
        let (mut op, psi) = product_pair::<f64>(n, |_| 1.0);
        op.site_mut(0).scale(1e200);
        assert_non_finite((op, scaled(&psi, 0, 1e200)), 0);
    }
    assert_non_finite(product_pair::<f64>(800, |_| 10.0), 0);
}

// ===========================================================================
// Panics
// ===========================================================================

#[test]
#[should_panic(expected = "adaptive mode is not implemented")]
fn adaptive_mode_panics() {
    let pair = product_pair::<f64>(4, |_| 1.0);
    let method = ApplyMethod::SuccessiveRandomized(SuccessiveRandomizedParams::default());
    run(&pair, method);
}

#[test]
#[should_panic(expected = "lengths must match")]
fn unequal_lengths_panic() {
    let (op, _) = product_pair::<f64>(5, |_| 1.0);
    let (_, psi) = product_pair::<f64>(4, |_| 1.0);
    run(&(op, psi), src(2));
}

#[test]
#[should_panic(expected = "at least one site")]
fn empty_chains_panic() {
    run(
        &(Operator::<f64, U1Sector>::empty(), State::empty()),
        src(2),
    );
}

/// The MPO acts on spins 1/2 and the state has a third physical charge.
#[test]
#[should_panic(expected = "legs must be compatible")]
fn incompatible_physical_legs_panic() {
    let (op, _) = random_pair::<f64, _>(&u1_spec(), 5);
    let spec = Spec {
        phys: &[(U1Sector(0), 1), (U1Sector(1), 1), (U1Sector(2), 1)],
        ..u1_spec()
    };
    let (_, psi) = random_pair::<f64, _>(&spec, 5);
    run(&(op, psi), src(2));
}

/// Apply the MPO to the state after cutting both to the sites `range`, which
/// leaves an outer bond of dimension above 1 where the chain is cut.
fn run_on_part(range: std::ops::Range<usize>) {
    let (op, psi) = random_pair::<f64, _>(&u1_spec(), 5);
    let op = Mpo::from_sites(op.sites()[range.clone()].to_vec());
    let psi = Mps::from_sites(psi.sites()[range].to_vec());
    run(&(op, psi), src(2));
}

#[test]
#[should_panic(expected = "outer bonds must have dimension 1")]
fn wide_left_outer_bond_panics() {
    run_on_part(1..6);
}

#[test]
#[should_panic(expected = "outer bonds must have dimension 1")]
fn wide_right_outer_bond_panics() {
    run_on_part(0..5);
}

fn run_on_one_site<T: Scalar>(params: SuccessiveRandomizedParams) {
    let pair = product_pair::<T>(1, |_| 1.0);
    run(&pair, ApplyMethod::SuccessiveRandomized(params));
}

#[test]
#[should_panic(expected = "output_dim must be at least 1")]
fn zero_output_dim_panics() {
    run_on_one_site::<f64>(fixed_rank_src_params(0, 1));
}

#[test]
#[should_panic(expected = "max_dim must be at least 1")]
fn zero_max_dim_panics() {
    run_on_one_site::<f64>(SuccessiveRandomizedParams {
        max_dim: Some(0),
        ..fixed_rank_src_params(2, 1)
    });
}

#[test]
#[should_panic(expected = "finite and non-negative")]
fn negative_cutoff_panics() {
    run_on_one_site::<f64>(SuccessiveRandomizedParams {
        cutoff: Some(-1.0),
        ..fixed_rank_src_params(2, 1)
    });
}

#[test]
#[should_panic(expected = "representable as a finite value")]
fn cutoff_outside_the_range_of_the_scalar_panics() {
    run_on_one_site::<f32>(SuccessiveRandomizedParams {
        cutoff: Some(1e300),
        ..fixed_rank_src_params(2, 1)
    });
}
