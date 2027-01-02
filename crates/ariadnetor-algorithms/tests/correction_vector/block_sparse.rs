//! The sweep on block-sparse chains, against exact diagonalization and the
//! dense sweep.

use ariadnetor_algorithms::dmrg::{DmrgSweepParams, LocalEigensolverParams, dmrg_2site};
use ariadnetor_algorithms::krylov::LanczosParams;
use ariadnetor_algorithms::test_fixtures::dense_fixtures::random_c64;
use ariadnetor_algorithms::test_fixtures::other_order;
use ariadnetor_core::ComputeBackend;
use ariadnetor_linalg::diagonal_scale;
use ariadnetor_tensor::test_fixtures::{
    densify_bsp, random_bsp, random_mps_sites, u1_sectors as u1,
};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, BlockSparseTensorData,
    DenseTensorData, Direction, QNIndex, Sector, U1Sector, Z2Sector, reorder_data,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::*;
use Direction::{In, Out};

type BspMps<T, S> = Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>;
type BspMpo<T, S> = Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>;

// ---------------------------------------------------------------------------
// Block-sparse chains of dense vectors and matrices
// ---------------------------------------------------------------------------

/// The blocks that `legs` and `flux` allow, cut out of `dense`.
fn blocks_of<T: Scalar, S: Sector>(
    dense: &DenseTensor<T>,
    legs: Vec<QNIndex<S>>,
    flux: S,
) -> BlockSparseTensor<T, S> {
    let dense = dense.reordered(Host::shared().preferred_order());
    BlockSparseTensor::from_block_fn(legs.clone(), flux, |coord, shape| {
        let ranges: Vec<(usize, usize)> = legs
            .iter()
            .zip(&coord.0)
            .zip(shape)
            .map(|((leg, &block), &dim)| {
                let start = (0..block).map(|b| leg.block_dim(b)).sum();
                (start, start + dim)
            })
            .collect();
        dense.data().slice(&ranges).data().to_vec()
    })
}

/// Split a tensor whose legs are a left bond, `per_site` legs of each site and
/// a right bond. The flux ends up on the last site.
fn split_into_sites<T: Scalar, S: Sector>(
    tensor: BlockSparseTensor<T, S>,
    per_site: usize,
) -> Vec<BlockSparseTensor<T, S>> {
    let backend = NativeBackend::new();
    let trunc = TruncSvdParams {
        target_trunc_err: Some(TruncErrTarget::Relative(1e-14)),
        ..NO_TRUNC
    };
    let mut rest = tensor;
    let mut sites = Vec::new();
    while rest.rank() > per_site + 2 {
        let (u, s, vt, _) = trunc_svd(&backend, &rest, per_site + 1, &trunc).expect("svd");
        sites.push(u);
        rest = diagonal_scale(&backend, &vt, &s, 0).expect("scale");
    }
    sites.push(rest);
    sites
}

fn outer_bond<S: Sector>(charge: S, direction: Direction) -> QNIndex<S> {
    QNIndex::new(vec![(charge, 1)], direction)
}

/// `t` with a leg of dimension 1 on either side.
fn with_outer_legs<T: Scalar>(t: &DenseTensor<T>) -> DenseTensor<T> {
    t.reshape_logical([&[1], t.shape(), &[1]].concat())
}

/// The part with `charge` of a state vector flattened row-major over `phys`.
fn state_of<T: Scalar, S: Sector>(
    v: &DenseTensor<T>,
    phys: &[QNIndex<S>],
    charge: S,
) -> BspMps<T, S> {
    let dims = phys.iter().map(QNIndex::total_dim).collect();
    let left = outer_bond(S::identity(), Out);
    let right = outer_bond(S::identity(), In);
    let legs = [&[left], phys, &[right]].concat();
    let blocks = blocks_of(&with_outer_legs(&v.reshape_logical(dims)), legs, charge);
    Mps::from_sites(split_into_sites(blocks, 1))
}

/// The part that conserves the charge of a matrix over the row-major
/// flattening of `phys`, rows being outputs.
fn operator_of<T: Scalar, S: Sector>(h: &DenseTensor<T>, phys: &[QNIndex<S>]) -> BspMpo<T, S> {
    let n = phys.len();
    let dims: Vec<usize> = phys.iter().map(QNIndex::total_dim).collect();
    let paired = h
        .reshape_logical([&dims[..], &dims[..]].concat())
        .permute(&(0..n).flat_map(|i| [n + i, i]).collect::<Vec<_>>())
        .expect("permute");
    let mut legs = vec![outer_bond(S::identity(), Out)];
    legs.extend(phys.iter().flat_map(|leg| [leg.reversed(), leg.clone()]));
    legs.push(outer_bond(S::identity(), In));
    let blocks = blocks_of(&with_outer_legs(&paired), legs, S::identity());
    Mpo::from_sites(split_into_sites(blocks, 2))
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Spins 1/2 whose charge is the number of down spins.
fn spins(n: usize) -> Vec<QNIndex<U1Sector>> {
    vec![QNIndex::new(u1(&[(0, 1), (1, 1)]), Out); n]
}

/// A local spin operator applied to the ground state of the Heisenberg chain.
struct Excitation {
    exact: Exact<f64>,
    mpo: BspMpo<f64, U1Sector>,
    b: DenseTensor<f64>,
    charge: U1Sector,
}

impl Excitation {
    fn chain(&self) -> BspMps<f64, U1Sector> {
        state_of(&self.b, &spins(self.b.len().ilog2() as usize), self.charge)
    }
}

/// `S^z` and `S^+` at site 3 of 6 spins.
fn excitations() -> [Excitation; 2] {
    let (n, c) = (6, 3);
    let h = heisenberg_matrix::<f64>(n);
    let Heisenberg { exact, b, .. } = heisenberg(n, c);
    let down = 1 << (n - 1 - c);
    let ground = exact.state(0);
    let mut raised = DenseTensor::<f64>::zeros(vec![1 << n]);
    for s in (0..1 << n).filter(|s| s & down != 0) {
        raised.set([s ^ down], ground.get([s]));
    }
    [(b, 3), (raised, 2)].map(|(b, charge)| Excitation {
        exact: Exact::new(&h),
        mpo: operator_of(&h, &spins(n)),
        b,
        charge: U1Sector(charge),
    })
}

/// Bond dimension that loses nothing on 6 spins.
const FULL_BOND_6: usize = 8;

/// A random complex Hermitian chain that conserves a charge, with unequal
/// physical legs, and a random `b`.
struct ChargedChain<S: Sector> {
    phys: Vec<QNIndex<S>>,
    exact: Exact<C64>,
    mpo: BspMpo<C64, S>,
    /// The part of `b` with the charge of the chain.
    b: DenseTensor<C64>,
    charge: S,
}

fn charged_chain<S: Sector>(zero: S, one: S, charge: S) -> ChargedChain<S> {
    let ComplexChain { phys: dims, b, .. } = complex_chain();
    let h = bond_term_hamiltonian(&random_bond_terms_c64(&dims, 40), &dims);
    let phys: Vec<QNIndex<S>> = dims
        .iter()
        .map(|d| QNIndex::new(vec![(zero.clone(), 1), (one.clone(), d - 1)], Out))
        .collect();

    let reversed: Vec<_> = phys.iter().map(QNIndex::reversed).collect();
    let h = h.reshape_logical([dims, dims].concat());
    let h = densify_bsp(&blocks_of(
        &h,
        [&phys[..], &reversed[..]].concat(),
        S::identity(),
    ))
    .reshape_logical(vec![36, 36]);
    let b = b.reshape_logical(dims.to_vec());
    let b = densify_bsp(&blocks_of(&b, phys.clone(), charge.clone())).reshape_logical(vec![36]);
    ChargedChain {
        exact: Exact::new(&h),
        mpo: operator_of(&h, &phys),
        phys,
        b,
        charge,
    }
}

/// A random state with the legs and the charge of `chain` that holds its flux
/// on site 0, where [`state_of`] leaves it on the last one.
fn random_start<S: Sector>(chain: &ChargedChain<S>, charges: &[S]) -> BspMps<C64, S> {
    let mut rng = StdRng::seed_from_u64(61);
    let phys: Vec<_> = chain.phys.iter().map(|leg| leg.blocks().to_vec()).collect();
    let inner: Vec<(S, usize)> = charges.iter().map(|q| (q.clone(), 1)).collect();
    let outer = vec![(S::identity(), 1)];
    let bonds = [outer.clone(), inner.clone(), inner.clone(), inner, outer];
    let flux = |j| {
        if j == 0 {
            chain.charge.clone()
        } else {
            S::identity()
        }
    };
    Mps::from_sites(random_mps_sites(&phys, &bonds, flux, || {
        random_c64(&mut rng)
    }))
}

// ---------------------------------------------------------------------------
// Accuracy
// ---------------------------------------------------------------------------

/// A converged result whose overlap and bounds equal `response`.
fn assert_exact(result: &CorrectionVectorResult<f64>, response: f64, tol: f64) {
    assert!(result.converged);
    let error = relative_error(result, response);
    assert!(error < tol, "relative error {error:e}");
    let error = bounds_error(result, response);
    assert!(error < tol, "error of the bounds {error:e}");
    assert!(result.rel_imbalance < tol, "{:e}", result.rel_imbalance);
}

#[test]
fn a_full_sweep_matches_exact_diagonalization_and_the_dense_sweep() {
    let dense_mpo = heisenberg_mpo_f64(6, 0.25);
    for chain in excitations() {
        let b = chain.chain();
        let dense_b = mps_from_vector(&chain.b, &[2; 6]);
        for omega in [0.5, 1.4] {
            let z = chain.exact.energies[0] + omega;
            let params = params(Some(FULL_BOND_6));
            let (result, x) =
                correction_vector_2site(&chain.mpo, &b, z, ETA, &b, &params).expect("sweep");
            assert_exact(&result, chain.exact.overlap(&chain.b, z, ETA), 1e-9);
            assert!(last_sweep(&result).max_rel_trunc_err < 1e-12);
            assert!(last_sweep(&result).max_bond <= FULL_BOND_6);
            assert_eq!(*x.canonical_form(), CanonicalForm::Mixed { center: 0 });
            let solution = state_of(
                &chain.exact.solution(&chain.b, z, ETA),
                &spins(6),
                chain.charge,
            );
            let error = chain_error::<f64, _, _>(&x, &solution);
            assert!(error < 1e-6, "state error {error:e}");

            let (dense, _) =
                correction_vector_2site(&dense_mpo, &dense_b, z, ETA, &dense_b, &params)
                    .expect("sweep");
            assert!(relative_error(&result, dense.overlap) < 1e-9);
            assert!((result.rel_imbalance - dense.rel_imbalance).abs() < 1e-9);
            let [bounds, dense] = [&result, &dense].map(|r| r.bounds.expect("on"));
            for (value, expected) in [
                (bounds.lower, dense.lower),
                (bounds.upper, dense.upper),
                (bounds.block_overlap, dense.block_overlap),
            ] {
                assert!((value / expected - 1.0).abs() < 1e-9);
            }
        }
    }
}

/// The caps are too small for the middle block to span the charge sector.
#[test]
fn the_bounds_of_a_truncated_sweep_enclose_the_exact_response() {
    for chain in excitations() {
        let b = chain.chain();
        for omega in [-0.5, 1.0, 3.0] {
            let z = chain.exact.energies[0] + omega;
            let response = chain.exact.overlap(&chain.b, z, ETA);
            for chi in [1, 2] {
                let (result, x) =
                    correction_vector_2site(&chain.mpo, &b, z, ETA, &b, &params(Some(chi)))
                        .expect("sweep");
                assert!(x.max_bond_dim() <= chi);
                let bounds = result.bounds.expect("on");
                assert!(
                    0.0 < bounds.lower && bounds.lower < response && response < bounds.upper,
                    "omega = {omega}, chi = {chi}: {response} against {bounds:?}"
                );
            }
        }
    }
}

fn check_charged_chain<S: Sector>(chain: &ChargedChain<S>, charges: &[S]) {
    let b = state_of(&chain.b, &chain.phys, chain.charge.clone());
    let start = random_start(chain, charges);
    for z in [-1.0, 0.3] {
        let response = chain.exact.overlap(&chain.b, z, ETA);
        let run = |chi| {
            correction_vector_2site(&chain.mpo, &b, z, ETA, &start, &params(chi)).expect("sweep")
        };
        let (result, x) = run(None);
        assert_exact(&result, response, 1e-9);
        let solution = chain.exact.solution(&chain.b, z, ETA);
        let solution = state_of(&solution, &chain.phys, chain.charge.clone());
        assert!(chain_error::<C64, _, _>(&x, &solution) < 1e-6);

        let bounds = run(Some(1)).0.bounds.expect("on");
        assert!(
            bounds.lower < response && response < bounds.upper,
            "z = {z}: {response} against {bounds:?}"
        );
    }
}

#[test]
fn the_start_may_hold_its_flux_on_another_site() {
    check_charged_chain(
        &charged_chain(U1Sector(0), U1Sector(1), U1Sector(2)),
        &[-2, -1, 0, 1, 2].map(U1Sector),
    );
    let [even, odd] = [0, 1].map(Z2Sector::new);
    check_charged_chain(&charged_chain(even, odd, odd), &[even, odd]);
}

/// The product state of alternating spins.
fn neel() -> BspMps<f64, U1Sector> {
    let mut v = DenseTensor::zeros(vec![1 << 6]);
    v.set([0b010101], 1.0);
    state_of(&v, &spins(6), U1Sector(3))
}

#[test]
fn a_product_state_is_a_valid_start() {
    let [chain, _] = excitations();
    let start = neel();
    assert_eq!(start.max_bond_dim(), 1);
    let z = chain.exact.energies[0] + 1.0;
    let (result, _) =
        correction_vector_2site(&chain.mpo, &chain.chain(), z, ETA, &start, &params(None))
            .expect("sweep");
    assert_exact(&result, chain.exact.overlap(&chain.b, z, ETA), 1e-9);
}

/// `S^z` on the singlet of two spins.
#[test]
fn a_chain_of_two_sites_is_solved() {
    let chain = heisenberg::<f64>(2, 0);
    let b = state_of(&chain.b, &spins(2), U1Sector(1));
    let mpo = operator_of(&heisenberg_matrix(2), &spins(2));
    let z = chain.exact.energies[0] + 0.7;
    let (result, _) = correction_vector_2site(&mpo, &b, z, ETA, &b, &params(None)).expect("sweep");
    assert_exact(&result, chain.exact.overlap(&chain.b, z, ETA), 1e-12);
}

#[test]
fn the_sweep_continues_from_a_dmrg_ground_state() {
    let [_, chain] = excitations();
    let dmrg = DmrgSweepParams {
        max_sweeps: 30,
        min_sweeps: 4,
        energy_tol: 1e-12,
        eigensolver: LocalEigensolverParams::Lanczos(LanczosParams {
            max_iter: 200,
            tol: 1e-12,
            seed: Some(62),
        }),
        trunc: NO_TRUNC,
    };
    let (ground, psi) = dmrg_2site(&chain.mpo, &neel(), &dmrg).expect("dmrg");
    assert!((ground.energy - chain.exact.energies[0]).abs() < 1e-10);

    // `S^+` at site 3.
    let mut raise = Mpo::identity(&spins(6));
    let legs = raise.site(3).indices().to_vec();
    *raise.site_mut(3) = BlockSparseTensor::from_block_fn(legs, U1Sector(-1), |_, _| vec![1.0]);
    let b = apply::<f64, _, _, _>(&NativeBackend::new(), &raise, &psi, None);
    let z = ground.energy + 1.0;
    let (result, _) =
        correction_vector_2site(&chain.mpo, &b, z, ETA, &b, &params(None)).expect("sweep");
    // The ground state is less accurate than the sweep.
    assert_exact(&result, chain.exact.overlap(&chain.b, z, ETA), 1e-6);
}

// ---------------------------------------------------------------------------
// Outer bonds
// ---------------------------------------------------------------------------

/// `x` with another left outer bond and flux of site 0, but the same elements.
fn with_left_end(
    x: &BspMps<f64, U1Sector>,
    bond: QNIndex<U1Sector>,
    flux: U1Sector,
) -> BspMps<f64, U1Sector> {
    with_end(x, [0, 0], bond, flux)
}

/// [`with_left_end`] for the right outer bond and the last site.
fn with_right_end(
    x: &BspMps<f64, U1Sector>,
    bond: QNIndex<U1Sector>,
    flux: U1Sector,
) -> BspMps<f64, U1Sector> {
    with_end(x, [x.len() - 1, 2], bond, flux)
}

fn with_end(
    x: &BspMps<f64, U1Sector>,
    [site, axis]: [usize; 2],
    bond: QNIndex<U1Sector>,
    flux: U1Sector,
) -> BspMps<f64, U1Sector> {
    let old = x.site(site);
    let mut legs = old.indices().to_vec();
    legs[axis] = bond;
    let mut out = x.clone();
    *out.site_mut(site) = BlockSparseTensor::from_block_fn(legs, flux, |coord, _| {
        old.block_data(coord).expect("the same blocks").to_vec()
    });
    out
}

#[test]
fn equal_charges_on_the_outer_bonds_are_accepted() {
    let [_, chain] = excitations();
    let b = chain.chain();
    let z = chain.exact.energies[0] + 1.0;
    let expected = chain.exact.overlap(&chain.b, z, ETA);
    let zero = U1Sector(0);
    let on_bond = with_right_end(&b, outer_bond(chain.charge, In), zero);
    // A bond of charge zero enters the flux alike in either direction.
    let reversed = with_left_end(&b, outer_bond(zero, In), zero);
    let reversed = with_right_end(&reversed, outer_bond(zero, Out), chain.charge);
    for (b, x0) in [(&on_bond, &on_bond), (&reversed, &b), (&b, &reversed)] {
        let (result, _) =
            correction_vector_2site(&chain.mpo, b, z, ETA, x0, &params(None)).expect("sweep");
        assert_exact(&result, expected, 1e-9);
    }
}

// ---------------------------------------------------------------------------
// Route of the bounds
// ---------------------------------------------------------------------------

/// The dense sweep squares the identity MPO.
#[test]
fn the_bounds_apply_the_mpo() {
    let [chain, _] = excitations();
    let b = chain.chain();
    let identity = Mpo::identity(&spins(6));
    let run = |bounds| {
        let params = CorrectionVectorParams {
            max_sweeps: 1,
            bounds,
            ..params(Some(4))
        };
        correction_vector_2site(&identity, &b, 0.0, 1.0, &b, &params)
            .expect("sweep")
            .0
            .bounds
    };
    let auto = run(BoundsEvaluation::Auto).expect("on");
    let fixed = run(BoundsEvaluation::Fixed(BoundsRoute::ApplyMpo)).expect("on");
    assert_eq!(auto.route, BoundsRoute::ApplyMpo);
    assert_eq!(format!("{auto:?}"), format!("{fixed:?}"));
    assert!(run(BoundsEvaluation::Off).is_none());
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

fn error_of(
    mpo: &BspMpo<f64, U1Sector>,
    b: &BspMps<f64, U1Sector>,
    x0: &BspMps<f64, U1Sector>,
    params: &CorrectionVectorParams,
) -> CorrectionVectorError {
    correction_vector_2site(mpo, b, 0.0, ETA, x0, params)
        .map(drop)
        .expect_err("the run must fail")
}

#[test]
fn rejects_the_square_route() {
    let [chain, _] = excitations();
    let b = chain.chain();
    let params = CorrectionVectorParams {
        bounds: BoundsEvaluation::Fixed(BoundsRoute::SquareMpo),
        ..params(None)
    };
    assert_eq!(
        invalid_detail(error_of(&chain.mpo, &b, &b, &params)),
        "bounds: the route SquareMpo requires dense chains"
    );
}

/// The ground state has the charge of `S^z` applied to it, not that of `S^+`.
#[test]
fn rejects_a_start_of_another_charge() {
    let [_, chain] = excitations();
    let b = chain.chain();
    let ground = state_of(&chain.exact.state(0), &spins(6), U1Sector(3));
    let err = error_of(&chain.mpo, &b, &ground, &params(None));
    assert_eq!(
        err.to_string(),
        "b and x0 differ in their outer bonds or total flux: \
         b has left [U1Sector(0)], right [U1Sector(0)], flux U1Sector(2), \
         x0 has left [U1Sector(0)], right [U1Sector(0)], flux U1Sector(3)"
    );

    // The same states as `b`, with the charge in another place.
    let other = U1Sector(-chain.charge.0);
    for moved in [
        with_right_end(&b, outer_bond(chain.charge, In), U1Sector(0)),
        with_left_end(&b, outer_bond(other, Out), other),
    ] {
        let err = error_of(&chain.mpo, &b, &moved, &params(None));
        assert!(
            matches!(err, CorrectionVectorError::ChargeMismatch { .. }),
            "{err:?}"
        );
    }
}

/// Sites 0 and 1 belong to the first block, the others to its environment.
#[test]
fn rejects_other_charges_on_a_physical_leg_of_b() {
    let [chain, _] = excitations();
    let x0 = chain.chain();
    for site in [0, 4] {
        let mut b = x0.clone();
        let mut legs = b.site(site).indices().to_vec();
        legs[1] = QNIndex::new(u1(&[(0, 1), (2, 1)]), Out);
        let flux = *b.site(site).flux();
        *b.site_mut(site) = random_bsp(legs, flux, || 1.0);
        let err = error_of(&chain.mpo, &b, &x0, &params(None));
        assert!(
            matches!(
                err,
                CorrectionVectorError::QnMismatch {
                    site: found,
                    field: "b.physical vs x0.physical",
                    ..
                } if found == site
            ),
            "site {site}: {err:?}"
        );
    }
}

/// The flux of a later site reaches the first block through its environment.
#[test]
fn rejects_an_mpo_with_a_flux() {
    let [chain, _] = excitations();
    let b = chain.chain();
    for (site, expected) in [(0, "W[i].flux"), (1, "W[i+1].flux"), (4, "right.flux")] {
        let mut mpo = chain.mpo.clone();
        let legs = mpo.site(site).indices().to_vec();
        *mpo.site_mut(site) = random_bsp(legs, U1Sector(1), || 1.0);
        let err = error_of(&mpo, &b, &b, &params(None));
        assert!(
            matches!(
                err,
                CorrectionVectorError::QnMismatch { site: 0, field, .. } if field == expected
            ),
            "site {site}: {err:?}"
        );
    }
}

#[test]
fn rejects_sites_of_other_dimensions() {
    let [chain, _] = excitations();
    let x0 = chain.chain();

    let mut b = x0.clone();
    let mut legs = b.site(0).indices().to_vec();
    legs[0] = QNIndex::new(u1(&[(0, 2)]), Out);
    *b.site_mut(0) = random_bsp(legs, U1Sector(0), || 1.0);
    // The environments reject an outer bond of `b` that is not 1.
    let err = error_of(&chain.mpo, &b, &x0, &params(None));
    assert!(
        matches!(
            err,
            CorrectionVectorError::Env(BraketEnvError::MalformedEdgeBond { leg: "ket_left" })
        ),
        "{err:?}"
    );

    let mut b = x0.clone();
    let mut legs = b.site(1).indices().to_vec();
    legs[0] = QNIndex::new(u1(&[(0, 1)]), Out);
    *b.site_mut(1) = random_bsp(legs, U1Sector(0), || 1.0);
    let err = error_of(&chain.mpo, &b, &x0, &params(None));
    assert!(
        matches!(err, CorrectionVectorError::Projection(_)),
        "{err:?}"
    );

    let mut mpo = chain.mpo.clone();
    let mut legs = mpo.site(4).indices().to_vec();
    legs[1] = QNIndex::new(u1(&[(0, 2), (1, 1)]), In);
    *mpo.site_mut(4) = random_bsp(legs, U1Sector(0), || 1.0);
    let err = error_of(&mpo, &x0, &x0, &params(None));
    assert!(
        matches!(err, CorrectionVectorError::Env(BraketEnvError::Contract(_))),
        "{err:?}"
    );
}

/// No environment of the first block contains site 0 of the MPO.
#[test]
fn rejects_an_mpo_site_in_the_other_memory_order() {
    let [chain, _] = excitations();
    let b = chain.chain();
    let mut mpo = chain.mpo.clone();
    let site = mpo.site(0);
    let order = other_order(site.order());
    let flipped = BlockSparseTensorData::from_block_fn(
        site.indices().to_vec(),
        *site.flux(),
        order,
        |coord, shape| {
            let block = site.block_data(coord).expect("an allowed block").to_vec();
            let block = DenseTensorData::from_raw_parts(block, shape.to_vec(), site.order());
            reorder_data(&block, order).data().to_vec()
        },
    );
    *mpo.site_mut(0) = BlockSparseTensor::from_data(flipped);
    let err = error_of(&mpo, &b, &b, &params(None));
    assert!(
        matches!(
            err,
            CorrectionVectorError::OrderMismatch { operand: "w_i", .. }
        ),
        "{err:?}"
    );
}
