//! End-to-end MPO-MPS apply bench for `ApplyMethod::SuccessiveRandomized`.
//!
//! Build / run:
//!   cargo bench -p ariadnetor-algorithms --bench mpo_mps_apply
//!
//! The group `mpo_mps_apply` runs dense chains, with three arms per case over
//! Heisenberg-MPO / random-MPS inputs:
//! - `adaptive`: cutoff-driven sketch growth. A random MPS times a
//!   Heisenberg MPO is essentially incompressible, so the sketch grows from
//!   `sketch_dim` to the per-site cap in `sketch_increment` steps — the
//!   regime whose per-round cost the incremental QR is meant to cut. Setup
//!   asserts the growth actually happens, so the timed loop provably
//!   exercises the multi-append path.
//! - `fixed`: one QB pass at a fixed output rank; a single QR per site, no
//!   estimator. Expected to be insensitive to the adaptive-loop internals.
//! - `sum`: the linear-combination entry over two Heisenberg terms with
//!   distinct couplings and states, adaptive mode. Exercises the per-term
//!   environment / cap plumbing end to end; no performance claim rides on
//!   it (the multi-term path is a feature, not an optimization).
//!
//! The group `mpo_mps_apply_block_sparse` applies random U(1) MPOs of a large
//! bond dimension, where the randomized method is meant to win, and compares
//! it at a fixed rank with the density-matrix and the zip-up method. All
//! three give the same bond dimension.
//!
//! The bench lives here rather than in `ariadnetor-mps` because the shared
//! input builders (`test_fixtures::dense_fixtures`) depend on that crate —
//! hosting it there would need a dev-dependency cycle.

use ariadnetor_algorithms::test_fixtures::dense_fixtures::{
    heisenberg_mpo_f64, random_mps_unknown_f64,
};
use ariadnetor_linalg::TruncSvdParams;
use ariadnetor_mps::{
    ApplyMethod, Mpo, Mps, MpsOps, SuccessiveRandomizedParams, TensorChain, TruncateParams,
    apply_sum_successive_randomized, apply_with_method,
};
use ariadnetor_tensor::test_fixtures::legs;
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, Direction, Host, OpsFor, Storage,
    StorageFor, TensorLayout, U1Sector,
};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// `apply_with_method` unwrapped: the bench inputs are finite and at
/// ordinary magnitude, so an `Err` can only mean the apply contract itself
/// broke. Finiteness alone would not be enough — the dense SRC sweep also
/// errors when a panel's column norm outruns the scalar's range, which no
/// input here approaches.
fn apply_ok<St, L, B>(
    backend: &B,
    mpo: &Mpo<St, L>,
    psi: &Mps<St, L>,
    params: Option<&TruncateParams>,
    method: ApplyMethod,
) -> Mps<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<f64, Storage = St, Layout = L>,
    B: OpsFor<St>,
{
    apply_with_method(backend, mpo, psi, params, method)
        .expect("apply must succeed on finite inputs of ordinary magnitude")
}

// ---------------------------------------------------------------------------
// Bench fixture grid: (n_sites, chi). The Heisenberg MPO has bond dimension
// 5, so the adaptive arm's per-site cap — and with an incompressible input,
// its final sketch size — scales as 5 * chi. Sizes kept small enough for a
// criterion sample to finish in seconds; the point is the relative cost of
// the adaptive-loop internals, not absolute wall time.
// ---------------------------------------------------------------------------

struct Case {
    label: &'static str,
    n_sites: usize,
    chi: usize,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            label: "n8_chi8",
            n_sites: 8,
            chi: 8,
        },
        Case {
            label: "n12_chi16",
            n_sites: 12,
            chi: 16,
        },
    ]
}

const RNG_SEED: u64 = 0xD3_BE_BC_AB_CD_EF_00_02;
const SKETCH_DIM: usize = 4;

fn adaptive_method() -> ApplyMethod {
    ApplyMethod::SuccessiveRandomized(SuccessiveRandomizedParams {
        cutoff: Some(1e-8),
        sketch_dim: SKETCH_DIM,
        sketch_increment: 4,
        seed: RNG_SEED,
        ..Default::default()
    })
}

fn fixed_method(chi: usize) -> ApplyMethod {
    ApplyMethod::SuccessiveRandomized(SuccessiveRandomizedParams {
        output_dim: Some(chi),
        seed: RNG_SEED,
        ..Default::default()
    })
}

fn bench_mpo_mps_apply(c: &mut Criterion) {
    let backend = Host::shared();
    let backend = backend.as_ref();
    let mut group = c.benchmark_group("mpo_mps_apply");
    // The adaptive arm sweeps every site to its cap, so one iteration is
    // orders slower than a microbench; a reduced sample keeps the run short
    // while still resolving the arm-level differences this bench is for.
    group.sample_size(30);

    for case in &cases() {
        let mpo = heisenberg_mpo_f64(case.n_sites, 1.0);
        let psi = random_mps_unknown_f64(case.n_sites, 2, case.chi, RNG_SEED);

        // Untimed probe: the timed loop only measures the multi-append
        // growth path if the adaptive run actually grows past the initial
        // sketch. An incompressible input guarantees it; assert rather than
        // assume.
        let probe = apply_ok(backend, &mpo, &psi, None, adaptive_method());
        assert!(
            probe.max_bond_dim() > SKETCH_DIM,
            "adaptive arm did not grow past the initial sketch; the bench \
             would not exercise the incremental path"
        );

        group.bench_with_input(
            BenchmarkId::new("adaptive", case.label),
            &(&mpo, &psi),
            |b, (mpo, psi)| {
                b.iter(|| apply_ok(backend, mpo, psi, None, adaptive_method()));
            },
        );

        group.bench_with_input(
            BenchmarkId::new("fixed", case.label),
            &(&mpo, &psi),
            |b, (mpo, psi)| {
                b.iter(|| apply_ok(backend, mpo, psi, None, fixed_method(case.chi)));
            },
        );

        let mpo2 = heisenberg_mpo_f64(case.n_sites, 0.5);
        let psi2 = random_mps_unknown_f64(case.n_sites, 2, case.chi, RNG_SEED ^ 1);
        let adaptive_src = SuccessiveRandomizedParams {
            cutoff: Some(1e-8),
            sketch_dim: SKETCH_DIM,
            sketch_increment: 4,
            seed: RNG_SEED,
            ..Default::default()
        };
        group.bench_with_input(
            BenchmarkId::new("sum", case.label),
            &[(&mpo, &psi), (&mpo2, &psi2)],
            |b, terms| {
                b.iter(|| {
                    apply_sum_successive_randomized(
                        backend,
                        terms,
                        &[1.0, -0.5],
                        None,
                        adaptive_src,
                    )
                    .expect("apply must succeed on finite inputs of ordinary magnitude")
                });
            },
        );
    }

    group.finish();
}

type U1Tensor = BlockSparseTensor<f64, U1Sector>;
type U1Mps = Mps<BlockSparseStorage<f64>, BlockSparseLayout<U1Sector>>;
type U1Mpo = Mpo<BlockSparseStorage<f64>, BlockSparseLayout<U1Sector>>;

/// The elements are centered on zero. Positive ones, as `random` draws them,
/// would give a product that is easy to compress.
fn random_u1_tensor(specs: Vec<(Vec<(U1Sector, usize)>, Direction)>, rng: &mut StdRng) -> U1Tensor {
    U1Tensor::from_block_fn(legs(specs), U1Sector(0), |_, shape| {
        (0..shape.iter().product())
            .map(|_| rng.random::<f64>() - 0.5)
            .collect()
    })
}

fn u1_phys() -> Vec<(U1Sector, usize)> {
    vec![(U1Sector(0), 1), (U1Sector(1), 1)]
}

/// Random MPS of `n` sites with total charge `n / 2` and at most about `chi`
/// states per bond. They are shared out among the charges in proportion to the
/// largest possible Schmidt rank of each.
fn random_u1_mps(n: usize, chi: usize, rng: &mut StdRng) -> U1Mps {
    let total = n / 2;
    let choose = |n: usize, k: usize| (0..k).fold(1, |c, i| c * (n - i) / (i + 1));
    let bond = |j: usize| -> Vec<(U1Sector, usize)> {
        let ranks: Vec<(usize, usize)> = (total.saturating_sub(n - j)..=total.min(j))
            .map(|q| (q, choose(j, q).min(choose(n - j, total - q))))
            .collect();
        let sum: usize = ranks.iter().map(|(_, rank)| rank).sum();
        ranks
            .into_iter()
            .map(|(q, rank)| {
                let charge = U1Sector(i32::try_from(q).expect("small charge"));
                (charge, (chi * rank / sum).clamp(1, rank))
            })
            .collect()
    };
    let sites = (0..n)
        .map(|j| {
            let legs = vec![
                (bond(j), Direction::Out),
                (u1_phys(), Direction::Out),
                (bond(j + 1), Direction::In),
            ];
            random_u1_tensor(legs, rng)
        })
        .collect();
    Mps::from_sites(sites)
}

/// Random MPO of `n` sites and bond dimension `d`, whose bonds carry the
/// charges -1, 0 and 1.
fn random_u1_mpo(n: usize, d: usize, rng: &mut StdRng) -> U1Mpo {
    let bond = |j: usize| {
        if j == 0 || j == n {
            vec![(U1Sector(0), 1)]
        } else {
            let side = d / 3;
            vec![
                (U1Sector(-1), side),
                (U1Sector(0), d - 2 * side),
                (U1Sector(1), side),
            ]
        }
    };
    let sites = (0..n)
        .map(|j| {
            let legs = vec![
                (bond(j), Direction::Out),
                (u1_phys(), Direction::In),
                (u1_phys(), Direction::Out),
                (bond(j + 1), Direction::In),
            ];
            random_u1_tensor(legs, rng)
        })
        .collect();
    Mpo::from_sites(sites)
}

fn bench_mpo_mps_apply_block_sparse(c: &mut Criterion) {
    let backend = Host::shared();
    let backend = backend.as_ref();
    let mut group = c.benchmark_group("mpo_mps_apply_block_sparse");
    group.sample_size(10);

    let (n, chi) = (16, 128);
    for d in [16, 32] {
        let mut rng = StdRng::seed_from_u64(RNG_SEED);
        let mpo = random_u1_mpo(n, d, &mut rng);
        let psi = random_u1_mps(n, chi, &mut rng);
        let bond = psi.max_bond_dim() * 3 / 4;
        let params = TruncateParams::from(TruncSvdParams {
            chi_max: Some(bond),
            target_trunc_err: None,
        });
        for (name, method) in [
            ("density_matrix", ApplyMethod::DensityMatrix),
            ("zip_up", ApplyMethod::ZipUp),
            ("randomized", fixed_method(bond + 8)),
        ] {
            let out = apply_ok(backend, &mpo, &psi, Some(&params), method);
            assert_eq!(out.max_bond_dim(), bond, "{name}");
            group.bench_function(BenchmarkId::new(name, format!("w{d}_chi{chi}")), |b| {
                b.iter(|| apply_ok(backend, &mpo, &psi, Some(&params), method));
            });
        }
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_mpo_mps_apply,
    bench_mpo_mps_apply_block_sparse
);
criterion_main!(benches);
