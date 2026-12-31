//! Time-evolving block decimation (TEBD) on an MPS.
//!
//! [`tebd`] evolves an MPS under `H = Σ_i h_i`, where each bond term `h_i`
//! acts on sites `i` and `i + 1`, by repeated second-order Trotter steps.
//! [`TebdStepper`] runs the same steps one at a time, for a caller that needs
//! the state after each of them.
//! On a chain of `n` sites, one step of length `z` (`i·dt` in real time,
//! `tau` in imaginary time) is
//!
//! ```text
//! S(z) = g_0(z/2) ⋯ g_{n-2}(z/2) · g_{n-2}(z/2) ⋯ g_0(z/2),   g_i(w) = exp(-w h_i)
//! ```
//!
//! applied right factor first: a left-to-right pass of half-step gates
//! followed by a right-to-left pass. Each `h_i` enters with total weight
//! `z` and `S(-z) S(z) = 1`, so `S(z) = exp(-zH) + O(z³)`.
//!
//! The gates follow the sweep order: the left-to-right pass leaves the
//! orthogonality center on the right site of each pair and the return pass
//! leaves it on the left site, so from the second gate of an evolution on, the
//! center is already on the gated pair. No gauge step runs between gates,
//! and, given a canonical-form tag that holds, each gate's truncation error
//! is the exact state error it introduces.
//!
//! The chain is dense or block-sparse. The bond terms of a block-sparse chain
//! have identity flux and are exponentiated per charge sector, so the state
//! keeps its total charge.

use ariadnetor_core::{Scalar, try_real_from_f64};
use ariadnetor_linalg::{LinalgError, TruncSvdParams};
use ariadnetor_mps::{CanonicalForm, GateCenter, Mps, MpsOps, TensorChain};
use ariadnetor_tensor::{
    DenseLayout, DenseStorage, Host, OpsFor, Storage, StorageFor, Tensor, TensorLayout,
};
use num_traits::{Float, One, Zero};

use crate::trunc_params::validate_trunc_params;

mod dispatch;
pub use dispatch::TebdOps;

/// Kind and length of one Trotter step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimeStep {
    /// Real-time step `dt`: gates `exp(-i dt/2 h)`. Requires a complex
    /// scalar.
    Real(f64),
    /// Imaginary-time step `tau`: gates `exp(-tau/2 h)`.
    Imaginary(f64),
}

/// Caller-supplied parameters for [`tebd`].
#[derive(Debug, Clone)]
pub struct TebdParams {
    /// Kind and length of each step. The length must be finite and
    /// positive, and so must its half converted to the storage's real
    /// scalar type. Evolving backward in real time is expressed by negating
    /// the bond terms.
    pub time_step: TimeStep,
    /// Number of steps to run.
    pub n_steps: usize,
    /// Truncation applied to the new bond after every gate. A
    /// [`Relative`](ariadnetor_linalg::TruncErrTarget::Relative) target is
    /// measured against the gated pair, whose norm is the state's norm after
    /// the gate given a canonical-form tag that holds (see [`TebdStepper`]). An
    /// [`Absolute`](ariadnetor_linalg::TruncErrTarget::Absolute) target is
    /// not rescaled: in imaginary time the state's norm changes from gate to
    /// gate within a step, so the same bound is a different fraction of it
    /// at each gate.
    pub trunc: TruncSvdParams,
}

/// Diagnostics of one Trotter step.
#[derive(Debug, Clone)]
pub struct TebdStepRecord<R> {
    /// Index of the step, counted from 0 within the [`tebd`] call or the
    /// [`TebdStepper`].
    pub step: usize,
    /// Sum over this step's gates of the Frobenius norms of the discarded
    /// singular values. In real time, given a canonical-form tag that holds
    /// (see [`TebdStepper`]), it bounds the distance between the untruncated
    /// step applied to the incoming state and `norm` times the renormalized
    /// outgoing state.
    pub trunc_err_sum: R,
    /// Norm of the state after this step's gates, before renormalization.
    /// Once an imaginary-time run has converged, `-ln(norm) / tau`
    /// estimates the ground-state energy.
    pub norm: R,
    /// Largest bond dimension after this step.
    pub max_bond: usize,
}

/// Errors returned by [`tebd`] and [`TebdStepper`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TebdError {
    /// The MPS has fewer than 2 sites.
    #[error("TEBD requires at least 2 sites, got {n_sites}")]
    TooFewSites {
        /// The site count supplied.
        n_sites: usize,
    },
    /// The number of bond terms is not the number of bonds.
    #[error("{bonds} bonds but {bond_terms} bond terms")]
    LengthMismatch {
        /// Number of bonds of the MPS (`len() - 1`).
        bonds: usize,
        /// Number of bond terms supplied.
        bond_terms: usize,
    },
    /// A bond term's shape does not match the physical dimensions of its
    /// two sites.
    #[error("bond term {bond} has shape {found:?}, expected {expected:?}")]
    BondTermShape {
        /// Index of the bond.
        bond: usize,
        /// `[d_bond, d_bond+1, d_bond, d_bond+1]`.
        expected: [usize; 4],
        /// The shape supplied.
        found: Vec<usize>,
    },
    /// A block-sparse bond term has the right shape, but a leg whose sectors
    /// or direction do not match its site.
    #[error("bond term {bond} has legs {found}, expected {expected}")]
    BondTermLegs {
        /// Index of the bond.
        bond: usize,
        /// The physical legs of the two sites, then the same legs reversed.
        expected: String,
        /// The legs supplied.
        found: String,
    },
    /// The time step or the truncation parameters failed validation.
    /// `detail` names the constraint that fired.
    #[error("invalid TEBD parameters: {detail}")]
    InvalidParams {
        /// Names the validation constraint that failed.
        detail: &'static str,
    },
    /// Exponentiating a bond term failed, for example for a term that is
    /// not Hermitian within the exponential's tolerance, or for a
    /// block-sparse one whose flux is not the identity.
    #[error("building the gate of bond {bond} failed")]
    GateConstruction {
        /// Index of the bond.
        bond: usize,
        /// The underlying matrix-exponential error.
        #[source]
        source: LinalgError,
    },
    /// The norm after a step's gates is zero or not finite.
    #[error("state norm is zero or not finite after step {step}")]
    NormBreakdown {
        /// Index of the failing step.
        step: usize,
    },
}

/// A TEBD evolution advanced one step at a time, with the state readable
/// between steps.
///
/// [`new`](Self::new) builds the bond gates once, and every
/// [`step`](Self::step) applies them to the borrowed state and renormalizes
/// it. The evolved state `S^k |ψ₀⟩` after `k` steps `S` of the
/// [module docs](self), up to truncation, is
/// [`norm_product`](Self::norm_product) times [`state`](Self::state): an
/// overlap `⟨φ|S^k|ψ₀⟩` is `norm_product` times the overlap of `φ` with
/// `state`. This holds while `norm_product` stays within the range of the
/// real scalar type, which a long imaginary-time run can leave.
///
/// The state may start in any canonical form. The form is trusted, not
/// checked: the sites it marks isometric must be, or the truncation errors
/// stop being state errors.
///
/// The evolution is host-pinned: every kernel runs on the substrate
/// [`Host::shared`] returns.
pub struct TebdStepper<'a, T, St = DenseStorage<T>, L = DenseLayout>
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    psi: &'a mut Mps<St, L>,
    gates: Vec<Tensor<St, L>>,
    trunc: TruncSvdParams,
    /// Steps that returned `Ok`.
    n_done: usize,
    norm_product: T::Real,
    total_trunc_err: T::Real,
}

impl<'a, T, St, L> TebdStepper<'a, T, St, L>
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: TebdOps<T> + MpsOps<T, Storage = St, Layout = L>,
    Host: OpsFor<St>,
{
    /// Check the inputs and build the half-step gate of every bond, leaving
    /// `psi` as it is.
    ///
    /// `bond_terms[i]` is the Hermitian term acting on sites `i` and `i + 1`,
    /// with legs `(out_i, out_i+1, in_i, in_i+1)` as
    /// [`Mps::apply_two_site_gate`] takes them. A block-sparse term must have
    /// identity flux. On-site terms are folded into the bond terms by the
    /// caller. `time_step` and `trunc` are those of [`TebdParams`].
    ///
    /// # Errors
    ///
    /// - [`TebdError::TooFewSites`] if `psi` has fewer than 2 sites.
    /// - [`TebdError::LengthMismatch`] if
    ///   `bond_terms.len() != psi.len() - 1`.
    /// - [`TebdError::BondTermShape`] if a term's shape does not match its
    ///   sites.
    /// - [`TebdError::BondTermLegs`] if a leg of a block-sparse term does not
    ///   match its site in sectors or direction.
    /// - [`TebdError::InvalidParams`] if the step length or its half in the
    ///   real scalar type is not finite and positive, the step is real time
    ///   on a real scalar type, `trunc.chi_max` is `Some(0)`, or the value of
    ///   `trunc.target_trunc_err` is not finite or is negative.
    /// - [`TebdError::GateConstruction`] if exponentiating a term fails.
    ///
    /// # Panics
    ///
    /// `psi` must be a well-formed chain, as [`step`](Self::step) requires.
    /// This is not checked here; a site of rank below 2 panics.
    pub fn new(
        psi: &'a mut Mps<St, L>,
        bond_terms: &[Tensor<St, L>],
        time_step: TimeStep,
        trunc: TruncSvdParams,
    ) -> Result<Self, TebdError> {
        let n_sites = psi.len();
        if n_sites < 2 {
            return Err(TebdError::TooFewSites { n_sites });
        }
        if bond_terms.len() != n_sites - 1 {
            return Err(TebdError::LengthMismatch {
                bonds: n_sites - 1,
                bond_terms: bond_terms.len(),
            });
        }
        for (bond, term) in bond_terms.iter().enumerate() {
            let d_l = psi.site(bond).shape()[1];
            let d_r = psi.site(bond + 1).shape()[1];
            let expected = [d_l, d_r, d_l, d_r];
            if term.shape() != expected {
                return Err(TebdError::BondTermShape {
                    bond,
                    expected,
                    found: term.shape().to_vec(),
                });
            }
        }

        let half = validate_params::<T>(time_step, &trunc)?;
        let gates = bond_terms
            .iter()
            .enumerate()
            .map(|(bond, term)| psi.bond_gate_k(bond, term, time_step, half))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            psi,
            gates,
            trunc,
            n_done: 0,
            norm_product: T::Real::one(),
            total_trunc_err: T::Real::zero(),
        })
    }

    /// Apply one second-order Trotter step and renormalize the state, which
    /// ends in the form `Mixed { center: 0 }` with unit norm.
    ///
    /// # Errors
    ///
    /// [`TebdError::NormBreakdown`] if the norm after the step's gates is
    /// zero or not finite. The state is then the step's unnormalized one,
    /// while [`norm_product`](Self::norm_product) and
    /// [`total_trunc_err`](Self::total_trunc_err) leave the step out.
    ///
    /// # Panics
    ///
    /// The state must be a well-formed chain (every site rank 3, adjacent
    /// bond dimensions equal) whose canonical-form tag is consistent with its
    /// length; [`new`](Self::new) does not check it. Panics where
    /// [`Mps::apply_two_site_gate`] does: on a violation of these conditions,
    /// and if a linear-algebra call inside it fails. In imaginary time the
    /// state is renormalized only between steps, and within a step its norm
    /// changes by about `exp(-tau E)`, which on a long chain can overflow the
    /// real scalar type before the step ends. A panic can leave the state
    /// with the step's earlier gates applied.
    pub fn step(&mut self) -> Result<TebdStepRecord<T::Real>, TebdError> {
        let zero = T::Real::zero();
        let backend = Host::shared();
        let mut trunc_err_sum = zero;
        let bonds = self.gates.iter().enumerate();
        let passes = bonds
            .clone()
            .map(|pair| (pair, GateCenter::Right))
            .chain(bonds.rev().map(|pair| (pair, GateCenter::Left)));
        for ((bond, gate), center) in passes {
            let res =
                self.psi
                    .apply_two_site_gate(backend.as_ref(), bond, gate, &self.trunc, center);
            trunc_err_sum = trunc_err_sum + res.error;
        }

        // The return pass leaves sites 1.. right-isometric, so site 0
        // carries the whole norm, and `norm` reads it there.
        debug_assert_eq!(
            *self.psi.canonical_form(),
            CanonicalForm::Mixed { center: 0 }
        );
        let step = self.n_done;
        let norm = self.psi.norm::<T, _>(backend.as_ref());
        if !(norm.is_finite() && norm > zero) {
            return Err(TebdError::NormBreakdown { step });
        }
        self.psi.normalize_site_k(0);
        // Writing a site resets the form to `Unknown`; without the re-tag the
        // next step's first gate would re-canonicalize the whole chain.
        self.psi
            .set_canonical_form(CanonicalForm::Mixed { center: 0 });

        // The step's error was measured on the incoming state, which is the
        // evolved state divided by the norm product so far, so that product
        // puts the error on the evolved state's scale.
        self.total_trunc_err = self.total_trunc_err + self.norm_product * trunc_err_sum;
        self.norm_product = self.norm_product * norm;
        self.n_done += 1;
        Ok(TebdStepRecord {
            step,
            trunc_err_sum,
            norm,
            max_bond: self.psi.max_bond_dim(),
        })
    }

    /// The current state: the one given to [`new`](Self::new) before the
    /// first step, and of unit norm after a step that returned `Ok`.
    pub fn state(&self) -> &Mps<St, L> {
        self.psi
    }

    /// Product of the [`norm`](TebdStepRecord::norm)s of the steps that
    /// returned `Ok`, 1 before the first.
    ///
    /// In imaginary time it grows or decays exponentially with the number of
    /// steps and can reach infinity or zero, while the state stays
    /// normalized.
    pub fn norm_product(&self) -> T::Real {
        self.norm_product
    }

    /// Truncation error on the scale of the evolved state: the sum, over the
    /// steps that returned `Ok`, of the step's
    /// [`trunc_err_sum`](TebdStepRecord::trunc_err_sum) times the norm
    /// product before that step.
    ///
    /// In real time, given a canonical-form tag that holds, it bounds the
    /// distance between the untruncated evolution of the initial state and
    /// [`norm_product`](Self::norm_product) times [`state`](Self::state). In
    /// imaginary time it is not a bound, because later steps can enlarge the
    /// error of earlier ones. Once the norm product is infinite, the next
    /// step makes it infinite or NaN.
    pub fn total_trunc_err(&self) -> T::Real {
        self.total_trunc_err
    }
}

/// Evolve `psi` in place by `params.n_steps` second-order Trotter steps of
/// `H = Σ_i bond_terms[i]`, renormalizing the state after every step.
///
/// Returns one record per step. This runs a [`TebdStepper`] built from the
/// same arguments, whose docs state the legs of `bond_terms` and what is
/// assumed about `psi`. After each step the canonical form is
/// `Mixed { center: 0 }` and the state has unit norm; with `n_steps == 0`,
/// `psi` is left unchanged.
///
/// # Errors
///
/// Those of [`TebdStepper::new`], returned before `psi` is modified, whatever
/// `n_steps` is, and the [`TebdError::NormBreakdown`] of
/// [`TebdStepper::step`], on which `psi` holds the failing step's
/// unnormalized state.
///
/// # Panics
///
/// As [`TebdStepper::new`] and [`TebdStepper::step`].
pub fn tebd<T, St, L>(
    psi: &mut Mps<St, L>,
    bond_terms: &[Tensor<St, L>],
    params: &TebdParams,
) -> Result<Vec<TebdStepRecord<T::Real>>, TebdError>
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: TebdOps<T> + MpsOps<T, Storage = St, Layout = L>,
    Host: OpsFor<St>,
{
    let mut stepper = TebdStepper::new(psi, bond_terms, params.time_step, params.trunc.clone())?;
    (0..params.n_steps).map(|_| stepper.step()).collect()
}

/// Validate the step and truncation parameters and return the half step
/// length in `T::Real`.
fn validate_params<T: Scalar>(
    time_step: TimeStep,
    trunc: &TruncSvdParams,
) -> Result<T::Real, TebdError> {
    let invalid = |detail| TebdError::InvalidParams { detail };
    let (TimeStep::Real(len) | TimeStep::Imaginary(len)) = time_step;
    if !(len.is_finite() && len > 0.0) {
        return Err(invalid("time step must be finite and positive"));
    }
    let (zero, one) = (T::Real::zero(), T::Real::one());
    if matches!(time_step, TimeStep::Real(_)) && T::from_real_imag(zero, one).im() == zero {
        return Err(invalid("a real-time step requires a complex scalar type"));
    }
    // A step far below the real type's range converts to zero and would make
    // every gate the identity; one far above it converts to infinity.
    let half = try_real_from_f64::<T>(len / 2.0)
        .filter(|h| *h > T::Real::zero())
        .ok_or(invalid(
            "half time step is not a positive finite value in the storage's real scalar type",
        ))?;
    validate_trunc_params(trunc).map_err(invalid)?;
    Ok(half)
}
