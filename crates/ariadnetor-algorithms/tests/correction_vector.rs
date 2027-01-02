//! Tests of the correction-vector sweep against exact diagonalization.
//!
//! The exact solution `X = ((H − z)² + η²)⁻¹ b` is evaluated in the
//! eigenbasis of the dense `H`, which is assembled from bond terms.

use ariadnetor_algorithms::correction_vector::{
    BoundsEvaluation, BoundsRoute, CorrectionVectorError, CorrectionVectorParams,
    CorrectionVectorResult, CorrectionVectorSweepRecord, DEFAULT_H_TARGET_WEIGHT,
    correction_vector_2site,
};
use ariadnetor_algorithms::dmrg::SweepDirection;
use ariadnetor_algorithms::krylov::{CgError, CgParams};
use ariadnetor_algorithms::test_fixtures::dense_fixtures::{
    NO_TRUNC, bond_term_hamiltonian, build_mpo_site_f64, heisenberg_mpo_f64, matvec, op_id, op_sm,
    op_sp, op_sz, product_state_mps, random_bond_terms_c64, random_mps_c64, random_mps_unknown_f64,
};
use ariadnetor_algorithms::test_fixtures::flipped_sites;
use ariadnetor_core::{Scalar, try_real_from_f64};
use ariadnetor_linalg::{DenseHostOps, eigh_with_backend, trunc_svd};
use ariadnetor_mps::{
    BraketEnvError, CanonicalForm, Mpo, Mps, MpsOps, TensorChain, TruncErrTarget, TruncSvdParams,
    apply, inner,
};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{
    ComputeBackendTensorExt, DenseLayout, DenseStorage, DenseTensor, Host, OpsFor, Storage,
    StorageFor, TensorLayout,
};
use num_complex::Complex;
use num_traits::ToPrimitive;

#[path = "correction_vector/block_sparse.rs"]
mod block_sparse;

type C64 = Complex<f64>;
type DenseMps<T> = Mps<DenseStorage<T>, DenseLayout>;
type DenseMpo<T> = Mpo<DenseStorage<T>, DenseLayout>;

// ---------------------------------------------------------------------------
// Dense reference
// ---------------------------------------------------------------------------

fn to_real<T: Scalar>(x: f64) -> T::Real {
    try_real_from_f64::<T>(x).expect("representable")
}

fn to_f64<R: ToPrimitive>(x: R) -> f64 {
    x.to_f64().expect("a real number")
}

/// MPS of a state vector flattened row-major over `phys`.
fn mps_from_vector<T: Scalar>(v: &DenseTensor<T>, phys: &[usize]) -> DenseMps<T> {
    let trunc = TruncSvdParams {
        target_trunc_err: Some(TruncErrTarget::Relative(1e-14)),
        ..NO_TRUNC
    };
    let (last, body) = phys.split_last().expect("at least one site");
    let mut rest = v.reshape_logical(vec![1, v.len()]);
    let mut sites = Vec::new();
    for &d in body {
        let [chi, len] = [rest.shape()[0], rest.shape()[1]];
        let matrix = rest.reshape_logical(vec![chi * d, len / d]);
        let (u, s, vt, _) = trunc_svd(&NativeBackend::new(), &matrix, 1, &trunc).expect("svd");
        sites.push(u.split_leg(0, &[chi, d]));
        rest = vt;
        for k in 0..s.len() {
            for j in 0..len / d {
                let scaled = rest.get([k, j]).scale_real(s.get([k]));
                rest.set([k, j], scaled);
            }
        }
    }
    sites.push(rest.reshape_logical(vec![rest.shape()[0], *last, 1]));
    Mps::from_sites(sites)
}

/// MPO of a matrix over the row-major flattening of `phys`, rows being
/// outputs.
fn mpo_from_matrix<T: Scalar>(h: &DenseTensor<T>, phys: &[usize]) -> DenseMpo<T> {
    let n = phys.len();
    // Pair the input leg of every site with its output leg.
    let perm: Vec<usize> = (0..n).flat_map(|i| [n + i, i]).collect();
    let paired = h
        .reshape_logical([phys, phys].concat())
        .permute(&perm)
        .expect("permute");
    let squares: Vec<usize> = phys.iter().map(|d| d * d).collect();
    let chain = mps_from_vector(&paired.reshape_logical(vec![h.len()]), &squares);
    Mpo::from_sites(
        chain
            .sites()
            .iter()
            .zip(phys)
            .map(|(site, &d)| site.split_leg(1, &[d, d]))
            .collect(),
    )
}

struct Exact<T: Scalar> {
    /// Ascending.
    energies: Vec<f64>,
    /// Eigenvectors in columns.
    vectors: DenseTensor<T>,
}

impl<T: Scalar> Exact<T> {
    fn new(h: &DenseTensor<T>) -> Self {
        let (energies, vectors) = eigh_with_backend(&NativeBackend::new(), h, 1).expect("eigh");
        Self {
            energies: energies.data_slice().iter().map(|&e| to_f64(e)).collect(),
            vectors,
        }
    }

    fn state(&self, n: usize) -> DenseTensor<T> {
        let dim = self.energies.len();
        let data = (0..dim).map(|i| self.vectors.get([i, n])).collect();
        Host::shared().dense(data, vec![dim])
    }

    /// `⟨n|v⟩` for every eigenstate `n`.
    fn components(&self, v: &DenseTensor<T>) -> Vec<T> {
        let dim = self.energies.len();
        (0..dim)
            .map(|n| {
                (0..dim).fold(T::zero(), |sum, i| {
                    sum + self.vectors.get([i, n]).conj() * v.get([i])
                })
            })
            .collect()
    }

    fn solution(&self, b: &DenseTensor<T>, z: f64, eta: f64) -> DenseTensor<T> {
        let coefficients = self
            .components(b)
            .iter()
            .zip(&self.energies)
            .map(|(&c, e)| c.scale_real(to_real::<T>(1.0 / ((e - z).powi(2) + eta * eta))))
            .collect();
        let dim = self.energies.len();
        matvec(
            &self.vectors,
            &Host::shared().dense(coefficients, vec![dim]),
        )
    }

    fn overlap(&self, b: &DenseTensor<T>, z: f64, eta: f64) -> f64 {
        self.components(b)
            .iter()
            .zip(&self.energies)
            .map(|(c, e)| to_f64(c.abs()).powi(2) / ((e - z).powi(2) + eta * eta))
            .sum()
    }
}

/// `‖x − expected‖ / ‖expected‖`. The squared distance comes from overlaps,
/// so rounding leaves a floor of about 1e-8.
fn state_error<T: Scalar>(x: &DenseMps<T>, expected: &DenseTensor<T>) -> f64 {
    let phys: Vec<usize> = x.sites().iter().map(|s| s.shape()[1]).collect();
    chain_error::<T, _, _>(x, &mps_from_vector(expected, &phys))
}

/// [`state_error`] between two chains.
fn chain_error<T, St, L>(x: &Mps<St, L>, expected: &Mps<St, L>) -> f64
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<T, Storage = St, Layout = L>,
    NativeBackend: OpsFor<St>,
{
    let backend = NativeBackend::new();
    let overlap = |a, b| to_f64(inner::<T, _, _, _>(&backend, a, b).re());
    let norm_sq = overlap(expected, expected);
    assert!(norm_sq > 0.0);
    let squared = overlap(x, x) - 2.0 * overlap(expected, x) + norm_sq;
    assert!(squared.is_finite());
    (squared.max(0.0) / norm_sq).sqrt()
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const ETA: f64 = 0.2;

/// Bond dimension that loses nothing on 8 spins: the full space of the four
/// sites on either side of the center, and room for both targets elsewhere.
const FULL_BOND_8: usize = 16;

/// `S^z` at site `c` applied to the ground state of the `n`-site chain
/// `Σ_i S_i · S_{i+1}`.
struct Heisenberg<T: Scalar> {
    exact: Exact<T>,
    phys: Vec<usize>,
    b: DenseTensor<T>,
}

/// The matrix of `Σ_i S_i · S_{i+1}` on `n` spins.
fn heisenberg_matrix<T: Scalar>(n: usize) -> DenseTensor<T> {
    let mut term = DenseTensor::<T>::zeros(vec![2, 2, 2, 2]);
    for [o1, o2, i1, i2, quarters] in [
        [0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
        [0, 1, 0, 1, -1],
        [1, 0, 1, 0, -1],
        [0, 1, 1, 0, 2],
        [1, 0, 0, 1, 2],
    ] {
        let legs = [o1, o2, i1, i2].map(|leg: i32| leg as usize);
        term.set(
            legs,
            T::one().scale_real(to_real::<T>(f64::from(quarters) / 4.0)),
        );
    }
    bond_term_hamiltonian(&vec![term; n - 1], &vec![2; n])
}

fn heisenberg<T: Scalar>(n: usize, c: usize) -> Heisenberg<T> {
    let phys = vec![2; n];
    let exact = Exact::new(&heisenberg_matrix::<T>(n));
    let mut b = exact.state(0);
    for s in 0..b.len() {
        let sz = if (s >> (n - 1 - c)) & 1 == 0 {
            0.5
        } else {
            -0.5
        };
        let scaled = b.get([s]).scale_real(to_real::<T>(sz));
        b.set([s], scaled);
    }
    Heisenberg { exact, phys, b }
}

fn heisenberg_8() -> (Heisenberg<f64>, DenseMpo<f64>, DenseMps<f64>) {
    let chain = heisenberg(8, 4);
    let b = mps_from_vector(&chain.b, &chain.phys);
    // The fixture is written in Pauli matrices, `σ · σ = 4 S · S`.
    (chain, heisenberg_mpo_f64(8, 0.25), b)
}

fn params(chi_max: Option<usize>) -> CorrectionVectorParams {
    CorrectionVectorParams {
        max_sweeps: 6,
        overlap_tol: 1e-9,
        h_target_weight: DEFAULT_H_TARGET_WEIGHT,
        cg: CgParams {
            max_iter: 1000,
            tol: 1e-12,
        },
        trunc: TruncSvdParams {
            chi_max,
            ..NO_TRUNC
        },
        bounds: BoundsEvaluation::Auto,
    }
}

fn last_sweep(result: &CorrectionVectorResult<f64>) -> &CorrectionVectorSweepRecord<f64> {
    result.sweeps.last().expect("max_sweeps is at least 1")
}

fn relative_error(result: &CorrectionVectorResult<f64>, expected: f64) -> f64 {
    ((result.overlap - expected) / expected).abs()
}

/// Largest relative deviation of the bounds and of their block's overlap from
/// `expected`.
fn bounds_error<R: ToPrimitive + Copy>(result: &CorrectionVectorResult<R>, expected: f64) -> f64 {
    let bounds = result.bounds.expect("on");
    let errors = [bounds.lower, bounds.upper, bounds.block_overlap]
        .map(|value| (to_f64(value) / expected - 1.0).abs());
    // `f64::max` would drop a NaN.
    assert!(errors.iter().all(|error| error.is_finite()), "{errors:?}");
    errors.into_iter().fold(0.0, f64::max)
}

/// A complex Hermitian chain with unequal physical dimensions, whose `H` is
/// not symmetric, and a random `b`.
struct ComplexChain {
    phys: [usize; 4],
    exact: Exact<C64>,
    mpo: DenseMpo<C64>,
    b: DenseTensor<C64>,
}

fn complex_chain() -> ComplexChain {
    let phys = [2, 3, 2, 3];
    let h = bond_term_hamiltonian(&random_bond_terms_c64(&phys, 40), &phys);
    let b = random_bond_terms_c64(&[6, 6], 50)[0].reshape_logical(vec![36, 36]);
    let b = Host::shared().dense((0..36).map(|i| b.get([i, 0])).collect(), vec![36]);
    ComplexChain {
        phys,
        exact: Exact::new(&h),
        mpo: mpo_from_matrix(&h, &phys),
        b,
    }
}

// ---------------------------------------------------------------------------
// Accuracy
// ---------------------------------------------------------------------------

#[test]
fn overlap_matches_exact_diagonalization_on_and_off_resonance() {
    let (chain, mpo, b) = heisenberg_8();
    let e0 = chain.exact.energies[0];
    let weights: Vec<f64> = chain
        .exact
        .components(&chain.b)
        .iter()
        .map(|c| c * c)
        .collect();
    // The two strongest lines, the midpoint between them, and a frequency
    // below and one above the whole spectrum.
    let mut lines: Vec<usize> = (0..weights.len()).collect();
    lines.sort_by(|&i, &j| weights[j].total_cmp(&weights[i]));
    let [first, second] = [lines[0], lines[1]].map(|n| chain.exact.energies[n]);
    let top = *chain.exact.energies.last().expect("levels");
    for z in [first, second, 0.5 * (first + second), e0 - 0.5, top + 0.5] {
        let (result, x) = correction_vector_2site(&mpo, &b, z, ETA, &b, &params(Some(FULL_BOND_8)))
            .expect("sweep");
        assert!(result.converged, "z = {z}");
        let expected = chain.exact.overlap(&chain.b, z, ETA);
        let error = relative_error(&result, expected);
        assert!(error < 1e-9, "z = {z}: relative error {error:e}");
        let error = bounds_error(&result, expected);
        assert!(error < 1e-9, "z = {z}: error of the bounds {error:e}");
        let error = state_error(&x, &chain.exact.solution(&chain.b, z, ETA));
        assert!(error < 1e-6, "z = {z}: state error {error:e}");
        assert!(result.rel_imbalance < 1e-9, "{:e}", result.rel_imbalance);
        assert!(
            result.sweeps.iter().all(|s| s.max_rel_trunc_err < 1e-12),
            "nothing is truncated"
        );
    }
}

#[test]
fn solution_matches_for_a_complex_hermitian_chain() {
    let chain = complex_chain();
    let b = mps_from_vector(&chain.b, &chain.phys);
    // A start with other bonds than b, in no canonical form.
    let x0 = random_mps_c64(&chain.phys, &[1, 2, 3, 2, 1], 60);
    let z = 0.3;
    let (result, x) =
        correction_vector_2site(&chain.mpo, &b, z, ETA, &x0, &params(None)).expect("sweep");
    assert!(result.converged);
    let expected = chain.exact.overlap(&chain.b, z, ETA);
    assert!(relative_error(&result, expected) < 1e-9);
    assert!(bounds_error(&result, expected) < 1e-9);
    let error = state_error(&x, &chain.exact.solution(&chain.b, z, ETA));
    assert!(error < 1e-6, "state error {error:e}");
    assert!(result.rel_imbalance < 1e-9, "{:e}", result.rel_imbalance);
}

#[test]
fn two_site_chain_is_solved_in_one_block() {
    let chain = heisenberg::<f64>(2, 0);
    let b = mps_from_vector(&chain.b, &chain.phys);
    let z = chain.exact.energies[0] + 0.7;
    let (result, x) =
        correction_vector_2site(&heisenberg_mpo_f64(2, 0.25), &b, z, ETA, &b, &params(None))
            .expect("sweep");
    assert!(result.converged);
    let expected = chain.exact.overlap(&chain.b, z, ETA);
    assert!(relative_error(&result, expected) < 1e-12);
    assert!(bounds_error(&result, expected) < 1e-12);
    assert!(state_error(&x, &chain.exact.solution(&chain.b, z, ETA)) < 1e-7);
}

#[test]
fn single_precision_reaches_its_working_precision() {
    let chain = heisenberg::<f32>(6, 3);
    let b = mps_from_vector(&chain.b, &chain.phys);
    let w = heisenberg_mpo_f64(6, 0.25);
    let mpo = Mpo::from_sites(
        w.sites()
            .iter()
            .map(|s| {
                let data = s.data_slice().iter().map(|&v| v as f32).collect();
                Host::shared().dense(data, s.shape().to_vec())
            })
            .collect(),
    );
    let z = chain.exact.energies[0] + 1.0;
    let params = CorrectionVectorParams {
        overlap_tol: 1e-4,
        cg: CgParams {
            max_iter: 500,
            tol: 1e-4,
        },
        ..params(None)
    };
    let (result, _) = correction_vector_2site(&mpo, &b, z, 0.5, &b, &params).expect("sweep");
    assert!(result.converged);
    let expected = chain.exact.overlap(&chain.b, z, 0.5);
    let error = (f64::from(result.overlap) / expected - 1.0).abs();
    assert!(error < 1e-3, "relative error {error:e}");
    let error = bounds_error(&result, expected);
    assert!(error < 1e-3, "error of the bounds {error:e}");
}

// ---------------------------------------------------------------------------
// Truncation
// ---------------------------------------------------------------------------

/// The basis of `X` alone settles on a wrong overlap, which the default
/// weight avoids.
#[test]
fn the_second_target_controls_the_error_of_a_truncated_sweep() {
    let (chain, mpo, b) = heisenberg_8();
    let e0 = chain.exact.energies[0];
    for omega in [1.0, 1.7] {
        let z = e0 + omega;
        let expected = chain.exact.overlap(&chain.b, z, ETA);
        let run = |h_target_weight| {
            let params = CorrectionVectorParams {
                h_target_weight,
                max_sweeps: 3,
                cg: CgParams {
                    max_iter: 200,
                    tol: 1e-8,
                },
                ..params(Some(10))
            };
            let (result, x) =
                correction_vector_2site(&mpo, &b, z, ETA, &b, &params).expect("sweep");
            assert!(x.max_bond_dim() <= 10);
            result
        };
        let result = run(DEFAULT_H_TARGET_WEIGHT);
        let with_h = relative_error(&result, expected);
        let without_h = relative_error(&run(0.0), expected);
        assert!(
            with_h < 0.05 && without_h > 10.0 * with_h,
            "omega = {omega}: {with_h:e} with the target, {without_h:e} without"
        );
        let last = last_sweep(&result);
        assert!(last.max_rel_trunc_err > 1e-6);
        assert!(result.rel_imbalance > with_h, "{:e}", result.rel_imbalance);
    }
}

/// The bond caps are too small for the middle block to span the whole space,
/// where the bounds would coincide.
#[test]
fn the_bounds_enclose_the_exact_response_of_a_truncated_sweep() {
    fn check<T: Scalar<Real = f64>>(
        exact: &Exact<T>,
        mpo: &DenseMpo<T>,
        b: &DenseTensor<T>,
        phys: &[usize],
        z: f64,
        chi: usize,
    ) {
        let state = mps_from_vector(b, phys);
        let response = exact.overlap(b, z, ETA);
        let [square, apply] = [BoundsRoute::SquareMpo, BoundsRoute::ApplyMpo].map(|route| {
            let params = CorrectionVectorParams {
                max_sweeps: 2,
                bounds: BoundsEvaluation::Fixed(route),
                ..params(Some(chi))
            };
            let (result, _) =
                correction_vector_2site(mpo, &state, z, ETA, &state, &params).expect("sweep");
            let bounds = result.bounds.expect("on");
            assert_eq!(bounds.route, route);
            for value in [response, bounds.block_overlap] {
                assert!(
                    bounds.lower < value && value < bounds.upper,
                    "z = {z}, chi = {chi}: {value} against {bounds:?}"
                );
            }
            bounds
        });
        for (a, b) in [(square.lower, apply.lower), (square.upper, apply.upper)] {
            assert!((a - b).abs() < 1e-9 * response, "{square:?}, {apply:?}");
        }
    }

    let (chain, mpo, _) = heisenberg_8();
    let e0 = chain.exact.energies[0];
    for omega in [-0.5, 1.0, 3.0] {
        for chi in [2, 6] {
            check(&chain.exact, &mpo, &chain.b, &chain.phys, e0 + omega, chi);
        }
    }
    let chain = complex_chain();
    for z in [-1.0, 0.3, 2.0] {
        for chi in [1, 2] {
            check(&chain.exact, &chain.mpo, &chain.b, &chain.phys, z, chi);
        }
    }
}

/// On 8 sites at a cap of 4, only the identity has a small enough bond.
#[test]
fn the_result_names_the_route_that_was_chosen_automatically() {
    let b = random_mps_unknown_f64(8, 2, 4, 74);
    let params = CorrectionVectorParams {
        max_sweeps: 1,
        ..params(Some(4))
    };
    for (mpo, route) in [
        (Mpo::identity(&[2; 8]), BoundsRoute::SquareMpo),
        (heisenberg_mpo_f64(8, 0.25), BoundsRoute::ApplyMpo),
    ] {
        let (result, _) = correction_vector_2site(&mpo, &b, 0.0, 1.0, &b, &params).expect("sweep");
        assert_eq!(result.bounds.expect("on").route, route);
    }
}

#[test]
fn switching_the_bounds_off_leaves_the_rest_unchanged() {
    let (chain, mpo, b) = heisenberg_8();
    let z = chain.exact.energies[0] + 1.0;
    let [(on, x_on), (off, x_off)] =
        [BoundsEvaluation::Auto, BoundsEvaluation::Off].map(|bounds| {
            let params = CorrectionVectorParams {
                max_sweeps: 2,
                bounds,
                ..params(Some(6))
            };
            correction_vector_2site(&mpo, &b, z, ETA, &b, &params).expect("sweep")
        });
    assert!(on.bounds.is_some());
    assert!(off.bounds.is_none());
    assert_eq!(on.overlap, off.overlap);
    assert_eq!(on.converged, off.converged);
    assert_eq!(on.rel_imbalance, off.rel_imbalance);
    assert_eq!(format!("{:?}", on.sweeps), format!("{:?}", off.sweeps));
    for (on, off) in x_on.sites().iter().zip(x_off.sites()) {
        assert_eq!(on.data_slice(), off.data_slice());
    }
}

/// `H = σˣ ⊗ 1 ⊗ σˣ` between states `|↑↑↑⟩` has `H_eff = 0` in every block, so
/// the sweep solves `(z² + η²) X = b`, although `H² = 1` adds 1 to the factor.
/// The imbalance and the bounds show it: for `η = 1`,
/// `⟨X|(H − z)² + η²|X⟩ = (2 + z²)/(1 + z²)²` against `⟨b|X⟩ = 1/(1 + z²)`.
#[test]
fn a_solution_that_h_eff_gets_wrong_is_exposed() {
    let flip = build_mpo_site_f64(1, 1, &[(0, 0, op_sp, 1.0), (0, 0, op_sm, 1.0)]);
    let mut mpo = Mpo::identity(&[2, 2, 2]);
    *mpo.site_mut(0) = flip.clone();
    *mpo.site_mut(2) = flip;
    let b = product_state_mps(3, 2);
    for (z, overlap, imbalance, lower, upper) in [
        (0.0, 1.0, 1.0, 0.5, 1.0),
        (0.5, 0.8, 0.8, 4.0 / 9.0, 8.0 / 9.0),
    ] {
        let (result, _) =
            correction_vector_2site(&mpo, &b, z, 1.0, &b, &params(Some(1))).expect("sweep");
        assert!(result.converged);
        assert!(last_sweep(&result).max_rel_trunc_err < 1e-12);
        let bounds = result.bounds.expect("on");
        for (value, expected) in [
            (result.overlap, overlap),
            (result.rel_imbalance, imbalance),
            (bounds.block_overlap, overlap),
            (bounds.lower, lower),
            (bounds.upper, upper),
        ] {
            assert!(
                (value - expected).abs() < 1e-12,
                "z = {z}: {value}, expected {expected}"
            );
        }
        // `(H − z)² + η² = a − 2z H` with `a = 2 + z²`.
        let a = 2.0 + z * z;
        let response = a / (a * a - 4.0 * z * z);
        // At `z = 0`, the lower bound equals the response.
        assert!(bounds.lower < response + 1e-12 && response < bounds.upper);
    }
}

/// `H = 64`, `z = 64` and `η = 1/64`, so `X = b / η²`. In `f32`, `z² + η²`
/// rounds to `z²`, and an expanded square would lose the whole `η²` term.
#[test]
fn the_imbalance_survives_a_large_ratio_of_z_to_eta() {
    let up = product_state_mps(2, 2);
    let site = |j: usize| {
        let data = up.site(j).data_slice().iter().map(|&v| v as f32).collect();
        Host::shared().dense(data, vec![1, 2, 1])
    };
    let b = Mps::from_sites(vec![site(0), site(1)]);
    let mut mpo = Mpo::<DenseStorage<f32>, DenseLayout>::identity(&[2, 2]);
    mpo.site_mut(0).scale(64.0_f32);
    let params = CorrectionVectorParams {
        cg: CgParams {
            max_iter: 10,
            tol: 1e-5,
        },
        ..params(Some(2))
    };
    let (result, _) =
        correction_vector_2site(&mpo, &b, 64.0, 1.0 / 64.0, &b, &params).expect("sweep");
    assert!((result.overlap / 4096.0 - 1.0).abs() < 1e-5);
    assert!(result.rel_imbalance < 1e-5, "{}", result.rel_imbalance);
}

/// With `H = σˣ ⊗ σˣ`, `b = |↑↑⟩`, `z = 0` and `η = 1`, `H X` is orthogonal to
/// `X`, and at a weight above 2 a single kept state is that of `H X`, so
/// nothing is left of `X`.
#[test]
fn a_discarded_solution_does_not_converge() {
    let flip = build_mpo_site_f64(1, 1, &[(0, 0, op_sp, 1.0), (0, 0, op_sm, 1.0)]);
    let mpo = Mpo::from_sites(vec![flip.clone(), flip]);
    let b = product_state_mps(2, 2);
    let params = CorrectionVectorParams {
        h_target_weight: 4.0,
        ..params(Some(1))
    };
    let (result, _) = correction_vector_2site(&mpo, &b, 0.0, 1.0, &b, &params).expect("sweep");
    assert_eq!(result.overlap, 0.0);
    assert!(bounds_error(&result, 0.5) < 1e-12);
    assert!(!result.converged);
    assert_eq!(result.rel_imbalance, f64::INFINITY);
    let last = last_sweep(&result);
    assert!((last.max_rel_trunc_err - 1.0).abs() < 1e-12);
}

/// `H = σˣ ⊗ 1` changes only site 0, so only the left-to-right split, whose
/// basis is that of site 0, discards `X`.
#[test]
fn the_truncation_error_covers_both_passes() {
    let mut mpo = Mpo::identity(&[2, 2]);
    *mpo.site_mut(0) = build_mpo_site_f64(1, 1, &[(0, 0, op_sp, 1.0), (0, 0, op_sm, 1.0)]);
    let b = product_state_mps(2, 2);
    let params = CorrectionVectorParams {
        h_target_weight: 4.0,
        ..params(Some(1))
    };
    let (result, _) = correction_vector_2site(&mpo, &b, 0.0, 1.0, &b, &params).expect("sweep");
    assert!((result.overlap - 0.5).abs() < 1e-12);
    assert!((last_sweep(&result).max_rel_trunc_err - 1.0).abs() < 1e-12);
}

/// On two sites every sweep repeats the same truncated solution, here one
/// whose overlap with `b` is negative.
#[test]
fn a_negative_overlap_does_not_converge() {
    let h = [
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 2.0, 2.0, 2.0],
        [0.0, 2.0, -2.0, 0.0],
        [1.0, 2.0, 0.0, 2.0],
    ];
    // Symmetric, so the memory order of the buffer does not matter.
    let h = Host::shared().dense(h.concat(), vec![4, 4]);
    let mpo = mpo_from_matrix(&h, &[2, 2]);
    let b_dense = Host::shared().dense(vec![0.0, 1.0, 0.0, 1.0], vec![4]);
    let b = mps_from_vector(&b_dense, &[2, 2]);
    let (result, _) =
        correction_vector_2site(&mpo, &b, 0.0, 1.0, &b, &params(Some(1))).expect("sweep");
    assert!(result.overlap < -0.05, "{}", result.overlap);
    // The bounds belong to the block before its truncation, here the whole
    // space.
    let expected = Exact::new(&h).overlap(&b_dense, 0.0, 1.0);
    assert!(bounds_error(&result, expected) < 1e-12);
    // `⟨X|(H − z)² + η²|X⟩` is positive, so its ratio to the overlap is not.
    assert!(result.rel_imbalance > 1.0, "{}", result.rel_imbalance);
    let last = last_sweep(&result);
    assert!(last.overlap_change.expect("a second sweep") < 1e-12);
    assert!(last.all_solves_converged);
    assert!(!result.converged);
}

/// `b` an eigenvector and `z` its eigenvalue: `X = b / η²`, and
/// `(H_eff − z) X` is rounding error.
#[test]
fn an_eigenvector_at_its_eigenvalue_keeps_its_own_basis() {
    let (chain, mpo, _) = heisenberg_8();
    let psi0 = mps_from_vector(&chain.exact.state(0), &chain.phys);
    let z = chain.exact.energies[0];
    let (result, _) =
        correction_vector_2site(&mpo, &psi0, z, ETA, &psi0, &params(Some(8))).expect("sweep");
    // Truncating the ground state itself to 8 states costs this much.
    let mut truncated = psi0.clone();
    truncated.truncate(&NativeBackend::new(), &params(Some(8)).trunc.into());
    let kept: f64 = inner(&NativeBackend::new(), &psi0, &truncated);
    let floor = (1.0 - kept).abs();
    let error = relative_error(&result, 1.0 / (ETA * ETA));
    assert!(error < 10.0 * floor, "error {error:e}, floor {floor:e}");
}

// ---------------------------------------------------------------------------
// Starting state and diagnostics
// ---------------------------------------------------------------------------

#[test]
fn the_solution_at_another_frequency_is_a_valid_start() {
    let (chain, mpo, b) = heisenberg_8();
    let e0 = chain.exact.energies[0];
    let (_, previous) =
        correction_vector_2site(&mpo, &b, e0 + 0.9, ETA, &b, &params(Some(FULL_BOND_8)))
            .expect("sweep");
    let before = previous.clone();
    let z = e0 + 1.0;
    let (result, x) =
        correction_vector_2site(&mpo, &b, z, ETA, &previous, &params(Some(FULL_BOND_8)))
            .expect("sweep");
    assert!(result.converged);
    assert!(relative_error(&result, chain.exact.overlap(&chain.b, z, ETA)) < 1e-9);

    // The starting state is untouched, and the solution is centered at site 0.
    for (a, b) in previous.sites().iter().zip(before.sites()) {
        assert_eq!(a.data_slice(), b.data_slice());
    }
    assert_eq!(*x.canonical_form(), CanonicalForm::Mixed { center: 0 });
    let backend = NativeBackend::new();
    let norm: f64 = inner(&backend, &x, &x);
    assert!((x.site(0).norm().powi(2) / norm - 1.0).abs() < 1e-12);
}

/// Whether every solve of a sweep over two sites converges in one iteration to
/// the residual `tol`, from the state `x0[0]|↑↑⟩ + x0[1]|↑↓⟩`. `H` is 1 for a
/// down spin on site 1, so `X = |↑↑⟩ + |↑↓⟩/2` for `b = |↑↑⟩ + |↑↓⟩`.
fn converges_in_one_iteration(x0: [f64; 2], tol: f64) -> bool {
    let down = build_mpo_site_f64(1, 1, &[(0, 0, op_id, 0.5), (0, 0, op_sz, -0.5)]);
    let mut mpo = Mpo::identity(&[2, 2]);
    *mpo.site_mut(1) = down;
    let state = |[a, b]: [f64; 2]| {
        let v = Host::shared().dense(vec![a, b, 0.0, 0.0], vec![4]);
        mps_from_vector(&v, &[2, 2])
    };
    let params = CorrectionVectorParams {
        max_sweeps: 1,
        cg: CgParams { max_iter: 1, tol },
        ..params(None)
    };
    let (result, _) =
        correction_vector_2site(&mpo, &state([1.0, 1.0]), 0.0, 1.0, &state(x0), &params)
            .expect("sweep");
    result.sweeps[0].all_solves_converged
}

/// One iteration gets to `X` neither from zero nor from `−|↑↑⟩`, since both
/// residuals mix the two eigenvalues.
#[test]
fn the_local_solves_start_from_the_current_state() {
    assert!(converges_in_one_iteration([1.0, 0.5], 1e-10));
    assert!(!converges_in_one_iteration([-1.0, 0.0], 1e-10));
}

/// The first of the two solves ends at a residual of 0.53, and the second, which
/// starts from there, at 0.12.
#[test]
fn a_solve_that_misses_its_tolerance_early_in_a_sweep_counts() {
    assert!(!converges_in_one_iteration([-1.0, 0.0], 0.2));
    assert!(converges_in_one_iteration([-1.0, 0.0], 0.6));
}

#[test]
fn the_memory_order_of_the_sites_does_not_matter() {
    let chain = complex_chain();
    let b = mps_from_vector(&chain.b, &chain.phys);
    // At a cap of 2, the bounds differ from each other.
    for chi in [2, 4] {
        let run = |mpo: &DenseMpo<C64>, b: &DenseMps<C64>| {
            let (result, _) =
                correction_vector_2site(mpo, b, 0.3, ETA, b, &params(Some(chi))).expect("sweep");
            let bounds = result.bounds.expect("on");
            [
                result.overlap,
                bounds.lower,
                bounds.upper,
                bounds.block_overlap,
            ]
        };
        let expected = run(&chain.mpo, &b);
        let flipped = run(
            &Mpo::from_sites(flipped_sites(chain.mpo.sites())),
            &Mps::from_sites(flipped_sites(b.sites())),
        );
        for (value, expected) in flipped.into_iter().zip(expected) {
            assert!((value / expected - 1.0).abs() < 1e-10, "chi = {chi}");
        }
    }
}

#[test]
fn records_follow_the_sweeps() {
    let (chain, mpo, mut b) = heisenberg_8();
    b.site_mut(0).scale(10.0);
    let z = chain.exact.energies[0] + 1.0;
    let run = |max_sweeps, overlap_tol| {
        let params = CorrectionVectorParams {
            max_sweeps,
            overlap_tol,
            ..params(Some(6))
        };
        correction_vector_2site(&mpo, &b, z, ETA, &b, &params).expect("sweep")
    };

    let (one, _) = run(1, 1e300);
    assert_eq!(one.sweeps.len(), 1);
    assert_eq!(one.sweeps[0].overlap_change, None);
    assert!(!one.converged, "one sweep has nothing to compare with");

    let (all, x) = run(3, 0.0);
    assert_eq!(all.sweeps.len(), 3);
    for pair in all.sweeps.windows(2) {
        let change = (pair[1].overlap - pair[0].overlap).abs();
        assert_eq!(pair[1].overlap_change, Some(change));
    }
    let last = last_sweep(&all);
    assert_eq!(all.overlap, last.overlap);
    assert_eq!(all.overlap, inner(&NativeBackend::new(), &b, &x));
    assert_eq!(last.max_bond, x.max_bond_dim());

    // The tolerance is relative to the overlap, which is far from 1 here.
    let change = all.sweeps[1].overlap_change.expect("a second sweep");
    let ratio = change / all.sweeps[1].overlap;
    assert!(change > 0.0 && all.sweeps[1].overlap > 10.0);
    let (met, _) = run(2, ratio * 1.001);
    assert!(met.converged);
    let (missed, _) = run(2, ratio * 0.999);
    assert!(!missed.converged);
    let (stopped, _) = run(3, ratio * 1.001);
    assert_eq!(stopped.sweeps.len(), 2);
}

#[test]
fn an_unconverged_solve_prevents_convergence() {
    let (chain, mpo, b) = heisenberg_8();
    let z = chain.exact.energies[0] + 1.0;
    let params = CorrectionVectorParams {
        max_sweeps: 2,
        overlap_tol: 1e300,
        cg: CgParams {
            max_iter: 2,
            tol: 1e-12,
        },
        ..params(Some(8))
    };
    let (result, _) = correction_vector_2site(&mpo, &b, z, ETA, &b, &params).expect("sweep");
    assert!(result.sweeps.iter().all(|s| !s.all_solves_converged));
    assert_eq!(result.sweeps.len(), 2);
    assert!(!result.converged);
    // The bounds do not rely on the solves.
    let response = chain.exact.overlap(&chain.b, z, ETA);
    let bounds = result.bounds.expect("on");
    assert!(
        bounds.lower < response && response < bounds.upper,
        "{response} against {bounds:?}"
    );
}

#[test]
fn only_the_square_of_eta_enters() {
    let chain = heisenberg::<f64>(4, 1);
    let mpo = heisenberg_mpo_f64(4, 0.25);
    let b = mps_from_vector(&chain.b, &chain.phys);
    let z = chain.exact.energies[0] + 1.0;
    let run = |eta| {
        let (result, _) =
            correction_vector_2site(&mpo, &b, z, eta, &b, &params(Some(3))).expect("sweep");
        let bounds = result.bounds.expect("on");
        (result.overlap, bounds.lower, bounds.upper)
    };
    assert_eq!(run(ETA), run(-ETA));
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// The error of a run that must fail.
fn sweep_error<T: Scalar>(
    mpo: &DenseMpo<T>,
    b: &DenseMps<T>,
    z: f64,
    eta: f64,
    x0: &DenseMps<T>,
    params: &CorrectionVectorParams,
) -> CorrectionVectorError {
    correction_vector_2site(mpo, b, z, eta, x0, params)
        .map(drop)
        .expect_err("the run must fail")
}

/// The error of a run on a 4-site chain with `b` as the starting state.
fn error_with(z: f64, eta: f64, params: &CorrectionVectorParams) -> CorrectionVectorError {
    let b = random_mps_unknown_f64(4, 2, 2, 70);
    sweep_error(&heisenberg_mpo_f64(4, 0.25), &b, z, eta, &b, params)
}

fn invalid_detail(err: CorrectionVectorError) -> &'static str {
    match err {
        CorrectionVectorError::InvalidParams { detail } => detail,
        other => panic!("expected InvalidParams, got {other:?}"),
    }
}

#[test]
fn rejects_invalid_parameters() {
    let valid = params(Some(4));
    for z in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            invalid_detail(error_with(z, ETA, &valid)),
            "z must be finite in the real scalar type"
        );
    }
    for eta in [0.0, f64::NAN, f64::INFINITY, 1e-160, 1e160] {
        assert_eq!(
            invalid_detail(error_with(0.0, eta, &valid)),
            "eta squared must be a normal number of the real scalar type",
            "eta = {eta}"
        );
    }
    let cases: Vec<(CorrectionVectorParams, &str)> = vec![
        (
            CorrectionVectorParams {
                max_sweeps: 0,
                ..valid.clone()
            },
            "max_sweeps must be at least 1",
        ),
        (
            CorrectionVectorParams {
                overlap_tol: -1e-9,
                ..valid.clone()
            },
            "overlap_tol must be non-negative and finite in the real scalar type",
        ),
        (
            CorrectionVectorParams {
                overlap_tol: f64::NAN,
                ..valid.clone()
            },
            "overlap_tol must be non-negative and finite in the real scalar type",
        ),
        (
            CorrectionVectorParams {
                h_target_weight: -1.0,
                ..valid.clone()
            },
            "h_target_weight must be non-negative and finite in the real scalar type",
        ),
        (
            CorrectionVectorParams {
                h_target_weight: f64::INFINITY,
                ..valid.clone()
            },
            "h_target_weight must be non-negative and finite in the real scalar type",
        ),
        (
            CorrectionVectorParams {
                cg: CgParams {
                    max_iter: 0,
                    tol: 1e-10,
                },
                ..valid.clone()
            },
            "cg.max_iter must be at least 1",
        ),
        (
            CorrectionVectorParams {
                cg: CgParams {
                    max_iter: 10,
                    tol: -1.0,
                },
                ..valid.clone()
            },
            "cg.tol must be non-negative and finite in the real scalar type",
        ),
        (
            CorrectionVectorParams {
                trunc: TruncSvdParams {
                    chi_max: Some(0),
                    ..NO_TRUNC
                },
                ..valid.clone()
            },
            "trunc.chi_max must be > 0 if Some",
        ),
    ];
    for (params, detail) in cases {
        assert_eq!(invalid_detail(error_with(0.0, ETA, &params)), detail);
    }
}

/// Values that `f32` cannot hold, and negative ones that round to zero in it.
#[test]
fn rejects_parameters_outside_the_range_of_f32() {
    let site = DenseTensor::<f32>::ones(vec![1, 2, 1]);
    let b = Mps::from_sites(vec![site.clone(), site]);
    let mpo = Mpo::identity(&[2, 2]);
    let detail = |z, eta, params: &CorrectionVectorParams| {
        invalid_detail(sweep_error(&mpo, &b, z, eta, &b, params))
    };
    let valid = params(None);
    assert_eq!(
        detail(1e300, ETA, &valid),
        "z must be finite in the real scalar type"
    );
    // 1e-25 is a normal `f32`; its square is not.
    assert_eq!(
        detail(0.0, 1e-25, &valid),
        "eta squared must be a normal number of the real scalar type"
    );
    for bad in [1e60, -1e-60] {
        let cases = [
            (
                CorrectionVectorParams {
                    overlap_tol: bad,
                    ..valid.clone()
                },
                "overlap_tol must be non-negative and finite in the real scalar type",
            ),
            (
                CorrectionVectorParams {
                    cg: CgParams {
                        max_iter: 10,
                        tol: bad,
                    },
                    ..valid.clone()
                },
                "cg.tol must be non-negative and finite in the real scalar type",
            ),
            (
                CorrectionVectorParams {
                    h_target_weight: bad,
                    ..valid.clone()
                },
                "h_target_weight must be non-negative and finite in the real scalar type",
            ),
        ];
        for (params, expected) in cases {
            assert_eq!(detail(0.0, ETA, &params), expected, "{bad:e}");
        }
    }
}

#[test]
fn rejects_chains_that_do_not_fit() {
    let run = |mpo: &DenseMpo<f64>, b: &DenseMps<f64>, x0: &DenseMps<f64>| {
        sweep_error(mpo, b, 0.0, ETA, x0, &params(Some(4)))
    };
    let chain = |n| random_mps_unknown_f64(n, 2, 2, 71);
    let mpo = heisenberg_mpo_f64(4, 0.25);

    let one = chain(1);
    let err = run(&Mpo::identity(&[2]), &one, &one);
    assert!(
        matches!(err, CorrectionVectorError::TooFewSites { n_sites: 1 }),
        "{err:?}"
    );

    let err = run(&mpo, &chain(3), &chain(4));
    assert!(
        matches!(
            err,
            CorrectionVectorError::LengthMismatch {
                mpo: 4,
                b: 3,
                x0: 4
            }
        ),
        "{err:?}"
    );
    let err = run(&mpo, &chain(5), &chain(5));
    assert!(
        matches!(
            err,
            CorrectionVectorError::LengthMismatch {
                mpo: 4,
                b: 5,
                x0: 5
            }
        ),
        "{err:?}"
    );

    // A physical dimension that only site 0, or only a later site, gets wrong.
    for site in [0, 2] {
        let mut b = chain(4);
        let shape = b.site(site).shape().to_vec();
        *b.site_mut(site) = DenseTensor::ones(vec![shape[0], 3, shape[2]]);
        let err = run(&mpo, &b, &chain(4));
        assert!(
            matches!(
                err,
                CorrectionVectorError::ShapeMismatch {
                    site: found,
                    field: "b.physical vs x0.physical",
                    expected: 2,
                    actual: 3
                } if found == site
            ),
            "site {site}: {err:?}"
        );
    }

    let mut b = chain(4);
    let shape = b.site(0).shape().to_vec();
    *b.site_mut(0) = DenseTensor::ones(vec![2, shape[1], shape[2]]);
    let err = run(&mpo, &b, &chain(4));
    assert!(
        matches!(err, CorrectionVectorError::Projection(_)),
        "{err:?}"
    );

    // An MPO site of another physical dimension fails while the environments
    // are built, or in the first block for site 0.
    let mut wide = heisenberg_mpo_f64(4, 0.25);
    *wide.site_mut(2) = DenseTensor::ones(vec![5, 3, 3, 5]);
    let err = run(&wide, &chain(4), &chain(4));
    assert!(
        matches!(err, CorrectionVectorError::Env(BraketEnvError::Contract(_))),
        "{err:?}"
    );
    let mut wide = heisenberg_mpo_f64(4, 0.25);
    *wide.site_mut(0) = DenseTensor::ones(vec![1, 3, 3, 5]);
    let err = run(&wide, &chain(4), &chain(4));
    assert!(
        matches!(
            err,
            CorrectionVectorError::ShapeMismatch {
                site: 0,
                field: "W[i].d_ket vs MPS[i].physical",
                expected: 3,
                actual: 2
            }
        ),
        "{err:?}"
    );
}

/// `|↑↑↑↑⟩` and a state orthogonal to it on the last site, which lies outside
/// the first block.
#[test]
fn reports_a_zero_projection() {
    let up = product_state_mps(4, 2);
    let mut b = up.clone();
    let mut down = DenseTensor::zeros(vec![1, 2, 1]);
    down.set([0, 1, 0], 1.0);
    *b.site_mut(3) = down;
    let err = sweep_error(
        &heisenberg_mpo_f64(4, 0.25),
        &b,
        0.0,
        ETA,
        &up,
        &params(Some(4)),
    );
    assert!(
        matches!(
            err,
            CorrectionVectorError::ZeroProjection {
                sweep: 0,
                direction: SweepDirection::LeftToRight,
                site: 0
            }
        ),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "the projection of b is zero at sweep 0, LeftToRight, site 0"
    );
}

#[test]
fn reports_a_failed_local_solve() {
    let x0 = random_mps_unknown_f64(4, 2, 2, 72);
    let mut b = x0.clone();
    b.site_mut(0).fill(f64::NAN);
    let err = sweep_error(
        &heisenberg_mpo_f64(4, 0.25),
        &b,
        0.0,
        ETA,
        &x0,
        &params(Some(4)),
    );
    assert!(
        matches!(
            err,
            CorrectionVectorError::LocalSolve {
                sweep: 0,
                direction: SweepDirection::LeftToRight,
                site: 0,
                source: CgError::NonFiniteRhs { .. }
            }
        ),
        "{err:?}"
    );
}

/// From a zero starting state, a solver tolerance of 1 accepts the zero
/// vector, which has no direction to build a basis from.
#[test]
fn reports_a_failed_truncated_svd() {
    let b = random_mps_unknown_f64(4, 2, 2, 73);
    let mut x0 = b.clone();
    x0.site_mut(0).fill(0.0);
    let params = CorrectionVectorParams {
        cg: CgParams {
            max_iter: 10,
            tol: 1.0,
        },
        ..params(Some(4))
    };
    let err = sweep_error(&heisenberg_mpo_f64(4, 0.25), &b, 0.0, ETA, &x0, &params);
    assert!(
        matches!(
            err,
            CorrectionVectorError::TruncSvd {
                sweep: 0,
                direction: SweepDirection::LeftToRight,
                site: 0,
                ..
            }
        ),
        "{err:?}"
    );
}

/// The chain builders of this file against the dense operator and state.
#[test]
fn decomposed_chains_reproduce_their_dense_form() {
    let chain = complex_chain();
    let apply_dense = |v: &DenseTensor<C64>| {
        let scaled = chain
            .exact
            .components(v)
            .iter()
            .zip(&chain.exact.energies)
            .map(|(c, e)| c * e)
            .collect();
        matvec(
            &chain.exact.vectors,
            &Host::shared().dense(scaled, vec![36]),
        )
    };
    let psi = mps_from_vector(&chain.b, &chain.phys);
    let applied = apply::<C64, _, _, _>(&NativeBackend::new(), &chain.mpo, &psi, None);
    assert!(state_error(&applied, &apply_dense(&chain.b)) < 1e-7);
    // `H^T b`, which an MPO with swapped physical legs would give.
    let transposed = apply_dense(&chain.b.conj()).conj();
    assert!(state_error(&applied, &transposed) > 0.1);
}
