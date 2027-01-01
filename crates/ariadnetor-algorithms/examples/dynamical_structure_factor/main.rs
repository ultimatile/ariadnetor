//! Dynamical structure factor `S^zz(q, ω)` of the spin-1/2 Heisenberg open
//! chain `H = J Σ_i S_i · S_{i+1}`, by real-time evolution and by the
//! correction-vector method.
//!
//! For the center site `c = n / 2`, both routes approximate the Lehmann sum
//! broadened by a Lorentzian of half width `η`:
//!
//! ```text
//! S(q, ω) = Σ_n A_n(q) (η/π) / ((ω - ω_n)² + η²),
//! A_n(q) = Σ_x cos(q (x - c)) ⟨0|S^z_x|n⟩⟨n|S^z_c|0⟩,   ω_n = E_n - E₀.
//! ```
//!
//! They start from the same ground state `ψ₀` and energy `E₀`, computed by
//! two-site DMRG, and from `S^z_c ψ₀`, computed by an exact MPO application.
//!
//! # Real-time evolution
//!
//! ```text
//! C_xc(t) = ⟨ψ₀| S^z_x e^{-i(H - E₀)t} S^z_c |ψ₀⟩,
//! C(q, t) = Σ_x cos(q (x - c)) C_xc(t),
//! S(q, ω) = (1/2π) ∫ dt e^{iωt} e^{-η|t|} C(q, t)
//!         = (1/π) Re ∫_0^∞ dt e^{iωt} e^{-ηt} C(q, t).
//! ```
//!
//! The one-sided form holds because, for a real Hamiltonian, `C_xc = C_cx`,
//! so the cosine weights give `C(q, -t) = conj C(q, t)`. The window
//! `e^{-η|t|}` gives the Lorentzian of the Lehmann sum.
//!
//! The steps: real-time TEBD one step at a time, the overlaps
//! `⟨ψ₀|S^z_x|φ(t)⟩` for every `x` at every step, and a trapezoid sum over
//! the samples `t_k = k δt`, `k = 0, …, K`.
//!
//! # Correction vectors
//!
//! ```text
//! ((H - E₀ - ω)² + η²) |X_ω⟩ = S^z_c |ψ₀⟩,
//! S(q, ω) = (η/π) Σ_x cos(q (x - c)) ⟨ψ₀|S^z_x|X_ω⟩.
//! ```
//!
//! One solve per frequency gives every momentum. The sum needs only the
//! solution `X_ω`, not the correction vector `(E₀ + ω + iη - H)⁻¹ S^z_c |ψ₀⟩`
//! itself. Unlike the time evolution, this route has no time step and no time
//! window.
//!
//! Run it with
//!
//! ```text
//! cargo run --release -p ariadnetor-algorithms --example dynamical_structure_factor
//! ```

use std::error::Error;
use std::f64::consts::PI;
use std::process::ExitCode;

use ariadnetor_algorithms::correction_vector::{
    BoundsEvaluation, CorrectionVectorError, CorrectionVectorParams, DEFAULT_H_TARGET_WEIGHT,
    correction_vector_2site,
};
use ariadnetor_algorithms::dmrg::{DmrgError, DmrgSweepParams, LocalEigensolverParams, dmrg_2site};
use ariadnetor_algorithms::krylov::{CgParams, LanczosParams};
use ariadnetor_algorithms::tebd::{TebdError, TebdStepper, TimeStep};
use ariadnetor_mps::{Mpo, Mps, SpinHalf, TensorChain, TruncSvdParams, apply, braket_each_site};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, Host};
use num_complex::Complex;

type C64 = Complex<f64>;
type DenseMps = Mps<DenseStorage<C64>, DenseLayout>;
type DenseMpo = Mpo<DenseStorage<C64>, DenseLayout>;

/// Largest DMRG truncation error, in the last sweep, accepted for the
/// ground state.
const DMRG_TRUNC_BOUND: f64 = 1e-8;

/// Largest value the window `e^{-ηt}` may keep at the last sample.
const WINDOW_TAIL_BOUND: f64 = 1e-4;

/// Largest
/// [`rel_imbalance`](ariadnetor_algorithms::correction_vector::CorrectionVectorResult::rel_imbalance)
/// accepted for a solution `X_ω`.
const CV_IMBALANCE_BOUND: f64 = 1e-6;

/// Largest relative truncation error, in the last sweep, accepted for a
/// solution `X_ω`. The imbalance can vanish although the truncation discards a
/// large part of `X_ω`.
const CV_TRUNC_BOUND: f64 = 1e-4;

/// Inputs of one run; [`Params::new`] lists the checks they go through.
#[derive(Debug, Clone)]
struct Inputs {
    /// Number of sites.
    n_sites: usize,
    /// Exchange coupling `J`.
    j: f64,
    /// Time step `δt`.
    dt: f64,
    /// Number of time steps `K`; the samples are `t_k = k δt`, `k = 0, …, K`.
    n_steps: usize,
    /// Lorentzian half width `η`, the decay rate of the time window.
    eta: f64,
    /// Bond-dimension cap of the DMRG ground state.
    dmrg_chi_max: usize,
    /// Sweep cap of the DMRG ground state.
    dmrg_max_sweeps: usize,
    /// Bond-dimension cap of the time evolution; `None` keeps every
    /// singular value.
    tebd_chi_max: Option<usize>,
    /// Largest accepted truncation error of the evolved state
    /// `e^{-iHt} S^z_c ψ₀`, summed over the TEBD steps.
    trunc_budget: f64,
    /// Bond-dimension cap of the solutions `X_ω`.
    cv_chi_max: usize,
    /// Sweep cap of the solve at each frequency, which needs at least 2
    /// sweeps to converge.
    cv_max_sweeps: usize,
    /// Momenta `q`.
    qs: Vec<f64>,
    /// Frequencies `ω`.
    omegas: Vec<f64>,
}

mod params {
    use std::f64::consts::PI;
    use std::ops::Deref;

    use super::{Inputs, WINDOW_TAIL_BOUND};

    /// Inputs that [`Params::new`] accepted. The field is private to this
    /// module, so every `Params` went through those checks.
    #[derive(Debug, Clone)]
    pub(super) struct Params(Inputs);

    impl Params {
        /// Accept `inputs` for a run.
        ///
        /// # Panics
        ///
        /// - The chain has fewer than 2 sites.
        /// - `J` is not finite and positive: for `J ≤ 0` the ground state is a
        ///   multiplet whose states give different correlations.
        /// - `δt` or `η` is not finite and positive.
        /// - The window at the last sample is above [`WINDOW_TAIL_BOUND`], so
        ///   the cut-off tail biases the `S` of the time evolution.
        /// - A frequency's magnitude is not below `π/δt`.
        /// - A momentum is not finite.
        /// - The truncation budget is negative or NaN.
        /// - A bond-dimension cap or a sweep cap is zero.
        pub(super) fn new(inputs: Inputs) -> Self {
            assert!(
                inputs.n_sites >= 2,
                "the chain needs at least 2 sites, got {}",
                inputs.n_sites
            );
            assert!(
                inputs.j.is_finite() && inputs.j > 0.0,
                "the coupling J must be finite and positive (antiferromagnetic), got {}",
                inputs.j
            );
            assert!(
                inputs.dt.is_finite()
                    && inputs.dt > 0.0
                    && inputs.eta.is_finite()
                    && inputs.eta > 0.0,
                "the time step dt and the window rate eta must be finite and positive, \
                 got dt = {}, eta = {}",
                inputs.dt,
                inputs.eta
            );
            let tail = (-inputs.eta * inputs.dt * inputs.n_steps as f64).exp();
            assert!(
                tail <= WINDOW_TAIL_BOUND,
                "the window e^(-eta t) must decay to at most {WINDOW_TAIL_BOUND:e} at the last sample, \
                 got e^(-eta K dt) = {tail:e}"
            );
            let nyquist = PI / inputs.dt;
            assert!(
                inputs.omegas.iter().all(|w| w.abs() < nyquist),
                "every |omega| must lie below the Nyquist frequency pi/dt = {nyquist}"
            );
            assert!(
                inputs.qs.iter().all(|q| q.is_finite()),
                "every momentum q must be finite"
            );
            assert!(
                inputs.trunc_budget >= 0.0,
                "the truncation budget must be non-negative, got {}",
                inputs.trunc_budget
            );
            assert!(
                inputs.dmrg_chi_max >= 1 && inputs.dmrg_max_sweeps >= 1,
                "the DMRG bond-dimension and sweep caps must be at least 1"
            );
            assert!(
                inputs.tebd_chi_max != Some(0),
                "the TEBD bond-dimension cap must be at least 1"
            );
            assert!(
                inputs.cv_chi_max >= 1 && inputs.cv_max_sweeps >= 1,
                "the correction-vector bond-dimension and sweep caps must be at least 1"
            );
            Self(inputs)
        }

        /// Center site `c`.
        pub(super) fn center(&self) -> usize {
            self.0.n_sites / 2
        }
    }

    impl Deref for Params {
        type Target = Inputs;

        fn deref(&self) -> &Inputs {
            &self.0
        }
    }
}

use params::Params;

/// Errors of a run.
#[derive(Debug, thiserror::Error)]
enum RunError {
    /// `dmrg_2site` failed.
    #[error("DMRG failed")]
    Dmrg(#[from] DmrgError),
    /// DMRG's truncation error is above [`DMRG_TRUNC_BOUND`] or NaN.
    #[error(
        "the DMRG ground state fails the truncation check: truncation error {max_trunc_err:e} is not within {DMRG_TRUNC_BOUND:e}"
    )]
    DmrgTruncated {
        /// The last sweep's largest truncation error, or NaN when DMRG
        /// returned no sweep record.
        max_trunc_err: f64,
    },
    /// DMRG stopped before convergence.
    #[error("DMRG did not converge in {n_sweeps} sweeps")]
    DmrgNotConverged {
        /// Sweeps run.
        n_sweeps: usize,
    },
    /// The TEBD evolution could not be set up.
    #[error("setting up the TEBD evolution failed")]
    TebdSetup(#[source] TebdError),
    /// A TEBD step failed.
    #[error("the TEBD step that produces sample {sample} failed")]
    Tebd {
        /// Sample `k` whose step failed; `k = 1` is the first TEBD step.
        sample: usize,
        /// The error of the step.
        #[source]
        source: TebdError,
    },
    /// The summed TEBD truncation error is above the budget or NaN.
    #[error("TEBD truncation error {sum:e} is not within the budget {budget:e} at sample {sample}")]
    TruncationBudget {
        /// Summed truncation error of the evolved state up to `sample`.
        sum: f64,
        /// [`Inputs::trunc_budget`].
        budget: f64,
        /// Sample `k` whose step left the budget; `k = 1` is the first
        /// TEBD step.
        sample: usize,
    },
    /// `correction_vector_2site` failed.
    #[error("the correction-vector solve at omega = {omega} failed")]
    CorrectionVector {
        /// Frequency of the solve.
        omega: f64,
        /// The error of the solve.
        #[source]
        source: CorrectionVectorError,
    },
    /// The correction-vector sweeps stopped before convergence.
    #[error("the correction-vector solve at omega = {omega} did not converge in {n_sweeps} sweeps")]
    CorrectionVectorNotConverged {
        /// Frequency of the solve.
        omega: f64,
        /// Sweeps run.
        n_sweeps: usize,
    },
    /// The imbalance of a solution is above [`CV_IMBALANCE_BOUND`] or NaN.
    #[error(
        "the correction-vector solve at omega = {omega} gives a wrong solution: relative imbalance {rel_imbalance:e} is not within {CV_IMBALANCE_BOUND:e}"
    )]
    CorrectionVectorImbalance {
        /// Frequency of the solve.
        omega: f64,
        /// `rel_imbalance` of the solve.
        rel_imbalance: f64,
    },
    /// The truncation error of a solution is above [`CV_TRUNC_BOUND`] or NaN.
    #[error(
        "the correction-vector solve at omega = {omega} fails the truncation check: relative truncation error {max_rel_trunc_err:e} is not within {CV_TRUNC_BOUND:e}"
    )]
    CorrectionVectorTruncated {
        /// Frequency of the solve.
        omega: f64,
        /// The last sweep's largest relative truncation error, or NaN when
        /// the solve returned no sweep record.
        max_rel_trunc_err: f64,
    },
}

/// Whether `value` is above `bound` or either is NaN, so that a NaN error or
/// bound fails the check instead of passing it.
fn not_within(value: f64, bound: f64) -> bool {
    value.partial_cmp(&bound).is_none_or(|o| o.is_gt())
}

fn c64(re: f64) -> C64 {
    C64::new(re, 0.0)
}

/// `J (S^z S^z + (S⁺S⁻ + S⁻S⁺)/2)` on two sites, with legs
/// `(out_i, out_i+1, in_i, in_i+1)`.
fn bond_term(j: f64) -> DenseTensor<C64> {
    let (sz, sp, sm) = (
        SpinHalf.sz::<C64>(),
        SpinHalf.sp::<C64>(),
        SpinHalf.sm::<C64>(),
    );
    let mut h = DenseTensor::<C64>::zeros(vec![2, 2, 2, 2]);
    for o1 in 0..2 {
        for o2 in 0..2 {
            for i1 in 0..2 {
                for i2 in 0..2 {
                    let zz = sz.get([o1, i1]) * sz.get([o2, i2]);
                    let flip =
                        sp.get([o1, i1]) * sm.get([o2, i2]) + sm.get([o1, i1]) * sp.get([o2, i2]);
                    h.set([o1, o2, i1, i2], (zz + flip * 0.5) * j);
                }
            }
        }
    }
    h
}

/// MPO of `J Σ_i S_i · S_{i+1}` on `n` sites, from the five-state automaton
/// whose last row starts a term and whose first column ends it.
///
/// # Panics
///
/// Panics if `n < 2`.
fn heisenberg_mpo(n: usize, j: f64) -> DenseMpo {
    assert!(n >= 2, "heisenberg_mpo needs at least 2 sites, got {n}");
    let (id, sz, sp, sm) = (
        SpinHalf.id::<C64>(),
        SpinHalf.sz::<C64>(),
        SpinHalf.sp::<C64>(),
        SpinHalf.sm::<C64>(),
    );
    // (row, column, operator, coefficient) of the 5 × 5 operator matrix.
    let cells = [
        (0, 0, &id, 1.0),
        (1, 0, &sp, 1.0),
        (2, 0, &sm, 1.0),
        (3, 0, &sz, 1.0),
        (4, 1, &sm, 0.5 * j),
        (4, 2, &sp, 0.5 * j),
        (4, 3, &sz, j),
        (4, 4, &id, 1.0),
    ];
    let sites = (0..n)
        .map(|site| {
            let (first, last) = (site == 0, site == n - 1);
            let shape = vec![if first { 1 } else { 5 }, 2, 2, if last { 1 } else { 5 }];
            let mut w = DenseTensor::<C64>::zeros(shape);
            for &(row, col, op, coeff) in &cells {
                if (first && row != 4) || (last && col != 0) {
                    continue;
                }
                let (l, r) = (if first { 0 } else { row }, if last { 0 } else { col });
                for k in 0..2 {
                    for b in 0..2 {
                        // Leg 1 is the input (ket) index, leg 2 the output.
                        w.set([l, k, b, r], op.get([b, k]) * coeff);
                    }
                }
            }
            w
        })
        .collect();
    Mpo::from_sites(sites)
}

/// `S^z` at site `x` of an `n`-site chain, identity elsewhere.
///
/// # Panics
///
/// Panics if `x >= n`.
fn sz_mpo(n: usize, x: usize) -> DenseMpo {
    assert!(x < n, "sz_mpo: site {x} is outside a chain of {n} sites");
    let mut w = DenseMpo::identity(&vec![2; n]);
    let sz = SpinHalf.sz::<C64>();
    for k in 0..2 {
        for b in 0..2 {
            w.site_mut(x).set([0, k, b, 0], sz.get([b, k]));
        }
    }
    w
}

/// Néel product state `|↑↓↑↓…⟩`.
fn neel_state(n: usize) -> DenseMps {
    let sites = (0..n)
        .map(|x| {
            let mut a = DenseTensor::<C64>::zeros(vec![1, 2, 1]);
            a.set([0, x % 2, 0], c64(1.0));
            a
        })
        .collect();
    Mps::from_sites(sites)
}

/// Ground-state energy and state by two-site DMRG from the Néel state.
fn ground_state(params: &Params) -> Result<(f64, DenseMps), RunError> {
    let dmrg = DmrgSweepParams {
        max_sweeps: params.dmrg_max_sweeps,
        min_sweeps: params.dmrg_max_sweeps.min(3),
        energy_tol: 1e-12,
        eigensolver: LocalEigensolverParams::Lanczos(LanczosParams {
            max_iter: 200,
            tol: 1e-12,
            seed: Some(7),
        }),
        trunc: TruncSvdParams {
            chi_max: Some(params.dmrg_chi_max),
            target_trunc_err: None,
        },
    };
    let mpo = heisenberg_mpo(params.n_sites, params.j);
    let (result, psi) = dmrg_2site::<C64, _, _>(&mpo, &neel_state(params.n_sites), &dmrg)?;
    let max_trunc_err = result.sweeps.last().map_or(f64::NAN, |s| s.max_trunc_err);
    if not_within(max_trunc_err, DMRG_TRUNC_BOUND) {
        return Err(RunError::DmrgTruncated { max_trunc_err });
    }
    if !result.converged {
        return Err(RunError::DmrgNotConverged {
            n_sweeps: result.n_sweeps,
        });
    }
    Ok((result.energy, psi))
}

/// `S^z_c ψ₀`, without truncation.
///
/// # Panics
///
/// Panics if `psi0` does not have `n_sites` sites.
fn center_excitation(params: &Params, psi0: &DenseMps) -> DenseMps {
    let n = params.n_sites;
    assert!(
        psi0.len() == n,
        "center_excitation: psi0 has {} sites, but n_sites is {n}",
        psi0.len()
    );
    let sz_c = sz_mpo(n, params.center());
    apply::<C64, _, _, _>(Host::shared().as_ref(), &sz_c, psi0, None)
}

/// `cos(q (x - c))` for every site `x`.
fn momentum_weights(params: &Params, q: f64) -> Vec<f64> {
    let c = params.center() as f64;
    (0..params.n_sites)
        .map(|x| (q * (x as f64 - c)).cos())
        .collect()
}

/// `C_xc(t_k)` indexed by `[k][x]`, with the summed truncation error of the
/// evolved state.
#[derive(Debug, Clone)]
struct Correlations {
    values: Vec<Vec<C64>>,
    trunc_err_sum: f64,
}

/// Measure `C_xc(t_k)` for every site `x` and sample `k`.
///
/// # Panics
///
/// Panics if `psi0` does not have
/// `n_sites` sites.
fn correlations(params: &Params, e0: f64, psi0: &DenseMps) -> Result<Correlations, RunError> {
    let backend = Host::shared();
    let sz = SpinHalf.sz::<C64>();
    let measure = |phi: &DenseMps, factor: C64| -> Vec<C64> {
        braket_each_site(backend.as_ref(), psi0, &sz, phi)
            .into_iter()
            .map(|v| factor * v)
            .collect()
    };

    let mut phi = center_excitation(params, psi0);
    let mut values = vec![measure(&phi, c64(1.0))];
    let trunc = TruncSvdParams {
        chi_max: params.tebd_chi_max,
        target_trunc_err: None,
    };
    let terms = vec![bond_term(params.j); params.n_sites - 1];
    let mut stepper = TebdStepper::new(&mut phi, &terms, TimeStep::Real(params.dt), trunc)
        .map_err(RunError::TebdSetup)?;
    for sample in 1..=params.n_steps {
        stepper
            .step()
            .map_err(|source| RunError::Tebd { sample, source })?;
        let trunc_err_sum = stepper.total_trunc_err();
        if not_within(trunc_err_sum, params.trunc_budget) {
            return Err(RunError::TruncationBudget {
                sum: trunc_err_sum,
                budget: params.trunc_budget,
                sample,
            });
        }
        let t = sample as f64 * params.dt;
        // The stepper keeps the state normalized; the norm product restores
        // the norm the evolution carries, ‖S^z_c ψ₀‖ included.
        let factor = C64::from_polar(stepper.norm_product(), e0 * t);
        values.push(measure(stepper.state(), factor));
    }
    Ok(Correlations {
        values,
        trunc_err_sum: stepper.total_trunc_err(),
    })
}

/// `S(q, ω)` indexed by `[q][ω]` from `C_xc(t_k)` indexed by `[k][x]`.
///
/// # Panics
///
/// Panics if `values` is not
/// `(K + 1) × n_sites`.
fn structure_factor(params: &Params, values: &[Vec<C64>]) -> Vec<Vec<f64>> {
    assert!(
        values.len() == params.n_steps + 1 && values.iter().all(|row| row.len() == params.n_sites),
        "structure_factor needs C_xc(t_k) for k = 0..=K and every site"
    );
    let last = values.len() - 1;
    // Trapezoid weight times the window, per sample.
    let windowed: Vec<f64> = (0..=last)
        .map(|k| {
            let weight = if k == 0 || k == last { 0.5 } else { 1.0 } * params.dt;
            weight * (-params.eta * k as f64 * params.dt).exp()
        })
        .collect();
    params
        .qs
        .iter()
        .map(|&q| {
            let cosines = momentum_weights(params, q);
            let cq: Vec<C64> = values
                .iter()
                .map(|row| row.iter().zip(&cosines).map(|(v, &w)| v * w).sum())
                .collect();
            params
                .omegas
                .iter()
                .map(|&w| {
                    let sum: C64 = cq
                        .iter()
                        .zip(&windowed)
                        .enumerate()
                        .map(|(k, (v, &weight))| {
                            v * C64::from_polar(weight, w * k as f64 * params.dt)
                        })
                        .sum();
                    sum.re / PI
                })
                .collect()
        })
        .collect()
}

/// `S(q, ω)` indexed by `[q][ω]`, with the largest imbalance and the largest
/// last-sweep truncation error over all frequencies.
#[derive(Debug, Clone)]
struct CorrectionVectorSpectrum {
    values: Vec<Vec<f64>>,
    max_rel_imbalance: f64,
    max_rel_trunc_err: f64,
}

/// Compute `S(q, ω)` from one correction-vector solve per frequency.
///
/// # Panics
///
/// Panics if `psi0` does not have `n_sites` sites.
fn correction_vector_spectrum(
    params: &Params,
    e0: f64,
    psi0: &DenseMps,
) -> Result<CorrectionVectorSpectrum, RunError> {
    let backend = Host::shared();
    let sz = SpinHalf.sz::<C64>();
    let mpo = heisenberg_mpo(params.n_sites, params.j);
    let b = center_excitation(params, psi0);
    let solver = CorrectionVectorParams {
        max_sweeps: params.cv_max_sweeps,
        overlap_tol: 1e-9,
        h_target_weight: DEFAULT_H_TARGET_WEIGHT,
        cg: CgParams {
            max_iter: 1000,
            tol: 1e-10,
        },
        trunc: TruncSvdParams {
            chi_max: Some(params.cv_chi_max),
            target_trunc_err: None,
        },
        bounds: BoundsEvaluation::Off,
    };
    let cosines: Vec<Vec<f64>> = params
        .qs
        .iter()
        .map(|&q| momentum_weights(params, q))
        .collect();
    let mut spectrum = CorrectionVectorSpectrum {
        values: vec![Vec::new(); params.qs.len()],
        max_rel_imbalance: 0.0,
        max_rel_trunc_err: 0.0,
    };
    for &omega in &params.omegas {
        let (result, x) = correction_vector_2site(&mpo, &b, e0 + omega, params.eta, &b, &solver)
            .map_err(|source| RunError::CorrectionVector { omega, source })?;
        if !result.converged {
            return Err(RunError::CorrectionVectorNotConverged {
                omega,
                n_sweeps: result.sweeps.len(),
            });
        }
        let rel_imbalance = result.rel_imbalance;
        if not_within(rel_imbalance, CV_IMBALANCE_BOUND) {
            return Err(RunError::CorrectionVectorImbalance {
                omega,
                rel_imbalance,
            });
        }
        let max_rel_trunc_err = result
            .sweeps
            .last()
            .map_or(f64::NAN, |s| s.max_rel_trunc_err);
        if not_within(max_rel_trunc_err, CV_TRUNC_BOUND) {
            return Err(RunError::CorrectionVectorTruncated {
                omega,
                max_rel_trunc_err,
            });
        }
        spectrum.max_rel_imbalance = spectrum.max_rel_imbalance.max(rel_imbalance);
        spectrum.max_rel_trunc_err = spectrum.max_rel_trunc_err.max(max_rel_trunc_err);
        let elements = braket_each_site(backend.as_ref(), psi0, &sz, &x);
        for (row, cosines) in spectrum.values.iter_mut().zip(&cosines) {
            let sum: C64 = elements.iter().zip(cosines).map(|(v, &w)| v * w).sum();
            row.push(params.eta / PI * sum.re);
        }
    }
    Ok(spectrum)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprint!("{}", error_report(&err));
            ExitCode::FAILURE
        }
    }
}

/// `err` and the chain of its sources, one per line.
fn error_report(err: &dyn Error) -> String {
    let mut report = format!("error: {err}\n");
    let mut source = err.source();
    while let Some(cause) = source {
        report.push_str(&format!("  caused by: {cause}\n"));
        source = cause.source();
    }
    report
}

/// Inputs of the run `main` performs.
fn default_inputs() -> Inputs {
    let n_sites = 12;
    Inputs {
        n_sites,
        j: 1.0,
        dt: 0.05,
        n_steps: 500,
        eta: 0.5,
        dmrg_chi_max: 64,
        dmrg_max_sweeps: 30,
        tebd_chi_max: Some(64),
        trunc_budget: 1e-3,
        // The largest bond dimension of 12 spins, so nothing is truncated.
        cv_chi_max: 64,
        cv_max_sweeps: 20,
        qs: (0..=n_sites / 2)
            .map(|k| 2.0 * PI * k as f64 / n_sites as f64)
            .collect(),
        omegas: (0..=40).map(|i| 0.1 * f64::from(i)).collect(),
    }
}

/// Run the default parameters and print the `S(q, ω)` of both routes.
fn run() -> Result<(), RunError> {
    let params = Params::new(default_inputs());
    let (e0, psi0) = ground_state(&params)?;
    let corr = correlations(&params, e0, &psi0)?;
    let tebd = structure_factor(&params, &corr.values);
    let cv = correction_vector_spectrum(&params, e0, &psi0)?;

    println!("# n = {}, J = {}, E0 = {e0:.12}", params.n_sites, params.j);
    println!(
        "# dt = {}, K = {}, eta = {}, summed TEBD truncation error = {:e}",
        params.dt, params.n_steps, params.eta, corr.trunc_err_sum
    );
    println!(
        "# correction-vector method (CV): largest relative imbalance = {:.1e}, largest relative truncation error = {:.1e}",
        cv.max_rel_imbalance, cv.max_rel_trunc_err
    );
    print!(
        "{}",
        format_table(&params.qs, &params.omegas, &tebd, &cv.values)
    );
    Ok(())
}

/// The `S(q, ω)` of both routes, each indexed by `[q][ω]`, as a table with one
/// row per `ω` and, for each `q`, a column per route.
fn format_table(qs: &[f64], omegas: &[f64], tebd: &[Vec<f64>], cv: &[Vec<f64>]) -> String {
    let mut table = String::from("#      ");
    for q in qs {
        table.push_str(&format!(" {:>17}", format!("q={q:.4}")));
    }
    table.push_str("\n# omega");
    for _ in qs {
        table.push_str(&format!(" {:>8} {:>8}", "TEBD", "CV"));
    }
    table.push('\n');
    for (i, w) in omegas.iter().enumerate() {
        table.push_str(&format!("{w:7.3}"));
        for (tebd, cv) in tebd.iter().zip(cv) {
            table.push_str(&format!(" {:8.5} {:8.5}", tebd[i], cv[i]));
        }
        table.push('\n');
    }
    table
}

// The tests use `test_fixtures`, which the published package reaches only with
// the `test-fixtures` feature; gating on it keeps the example buildable there.
#[cfg(all(test, feature = "test-fixtures"))]
mod tests;
