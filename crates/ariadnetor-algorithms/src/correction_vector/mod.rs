//! Correction vectors of dynamical DMRG on a dense or block-sparse MPS.
//!
//! For a state `|b⟩`, typically a local operator applied to the ground state,
//! a frequency `ω` and a broadening `η > 0`, [`correction_vector_2site`] finds
//! the MPS `|X⟩` that solves
//!
//! ```text
//! ((H − z)² + η²) |X⟩ = |b⟩,   z = E₀ + ω.
//! ```
//!
//! Two quantities follow from it:
//!
//! - the correction vector `(z + iη − H)⁻¹ |b⟩ = (z − iη − H) |X⟩`,
//! - the spectral function of `|b⟩` at `ω`, broadened by a Lorentzian of half
//!   width `η`, `(η/π) ⟨b|X⟩`.
//!
//! The sweep solves the equation on two neighboring sites at a time, with `H`
//! replaced by the effective Hamiltonian `H_eff` of the block. Applying
//! `H_eff` twice drops the part of `H|X⟩` outside the bond bases of the MPS.
//! Bases chosen from `X` alone do not control that part, and the sweep then
//! generally settles on a wrong solution, even if the bond dimension suffices
//! for `X`. Each truncation therefore keeps the dominant eigenvectors of a
//! density matrix that mixes `X` with `(H_eff − z) X`;
//! [`CorrectionVectorParams::h_target_weight`] sets the mixture.
//!
//! This does not rule out a wrong solution. For example, if the environments
//! make `H_eff` vanish although `H` does not, both targets lack the missing
//! part, and the sweep converges without noticing it.
//! [`CorrectionVectorResult::rel_imbalance`] tests the solution against `H`
//! itself, and [`CorrectionVectorResult::bounds`] encloses the exact `⟨b|X⟩`,
//! with the exceptions that [`ResponseBounds`] lists.
//!
//! On block-sparse chains, the sweep keeps the charge of the starting state,
//! which must be that of `|b⟩`. An operator that changes the charge, such as
//! `S⁺`, gives a `|b⟩` of another charge than the ground state.

use ariadnetor_core::{Scalar, try_real_from_f64};
use ariadnetor_linalg::TruncSvdParams;
use ariadnetor_mps::{
    BraketEnvOps, BraketEnvs, CanonicalForm, Mpo, Mps, MpsOps, TensorChain, apply, inner,
};
use ariadnetor_tensor::{Host, OpsFor, Storage, StorageFor, TensorLayout};
use num_traits::{Float, One, Zero};

use crate::dmrg::SweepDirection;
use crate::krylov::CgParams;
use crate::trunc_params::validate_trunc_params;

mod bounds;
mod dispatch;
mod error;
mod local;

use bounds::BlockStates;
pub use bounds::{BoundsEvaluation, BoundsRoute, ResponseBounds};
pub use dispatch::{BlockProblem, BlockSolution, CorrectionVectorOps, MpoMap, Split, SplitResult};
pub use error::CorrectionVectorError;

/// Default of [`CorrectionVectorParams::h_target_weight`].
pub const DEFAULT_H_TARGET_WEIGHT: f64 = 1.0;

/// Caller-supplied parameters for [`correction_vector_2site`].
#[derive(Debug, Clone)]
pub struct CorrectionVectorParams {
    /// Maximum number of sweeps, each a left-to-right and a right-to-left
    /// pass. Must be at least 1.
    pub max_sweeps: usize,
    /// Tolerance on the change of the real part of `⟨b|X⟩` from one sweep to
    /// the next, relative to that real part. Must be finite and non-negative.
    pub overlap_tol: f64,
    /// Weight of `(H_eff − z) X`, divided by the norm of the correction
    /// vector, in the density matrix that selects the bond bases; `X`,
    /// normalized, has weight 1. Must be finite and non-negative. With a
    /// weight of zero the sweep generally converges to a wrong solution (see
    /// the [module docs](self)).
    pub h_target_weight: f64,
    /// Parameters of the local solves: `max_iter` must be at least 1, and
    /// `tol` finite and non-negative. The number of iterations a solve needs
    /// grows as `η` shrinks. A sweep counts as converged only if all its
    /// solves meet `tol`, so it must be within reach of the scalar type; see
    /// [`conjugate_gradient`](crate::krylov::conjugate_gradient).
    pub cg: CgParams,
    /// Truncation of every new bond, which must pass
    /// [`TruncSvdParams::validate`]. Without a bound, a bond keeps every
    /// direction of both targets and can exceed the dimension `X` needs. An
    /// [`Absolute`](ariadnetor_linalg::TruncErrTarget::Absolute)
    /// `target_trunc_err` bounds the relative truncation error of `X` in each
    /// step, unless `chi_max` discards more.
    pub trunc: TruncSvdParams,
    /// Evaluation of [`CorrectionVectorResult::bounds`], once after the last
    /// sweep.
    pub bounds: BoundsEvaluation,
}

/// Diagnostics of one sweep.
#[derive(Debug, Clone)]
pub struct CorrectionVectorSweepRecord<R> {
    /// Real part of `⟨b|X⟩` after the sweep.
    pub overlap: R,
    /// `|overlap − previous overlap|`, `None` for the first sweep.
    pub overlap_change: Option<R>,
    /// Whether every local solve met the tolerance of
    /// [`CorrectionVectorParams::cg`].
    pub all_solves_converged: bool,
    /// Largest relative truncation error `‖X − X_truncated‖ / ‖X‖` of a step.
    pub max_rel_trunc_err: R,
    /// Largest bond dimension after the sweep.
    pub max_bond: usize,
}

/// Outcome of [`correction_vector_2site`].
#[derive(Debug, Clone)]
pub struct CorrectionVectorResult<R> {
    /// Real part of `⟨b|X⟩` for the returned `X`. The exact value is real and
    /// positive, and `|η|/π` times it is the broadened spectral function.
    pub overlap: R,
    /// Bounds on the exact value of `⟨b|X⟩`. They come from a state before its
    /// truncation, so [`Self::overlap`] can lie outside them. `None` if
    /// [`CorrectionVectorParams::bounds`] is [`BoundsEvaluation::Off`].
    pub bounds: Option<ResponseBounds<R>>,
    /// Whether, in the last sweep, the overlap was positive, its change met
    /// [`CorrectionVectorParams::overlap_tol`] and every local solve
    /// converged. The sweep can converge to a wrong solution; see
    /// [`Self::bounds`] and [`Self::rel_imbalance`].
    pub converged: bool,
    /// `|⟨X|(H − z)² + η²|X⟩ − overlap| / |overlap|` for the returned `X`, with
    /// `H` applied exactly; infinite if the overlap is zero.
    ///
    /// It is zero for the exact solution, up to rounding errors. Beyond those,
    /// it is an error of `X`. A small value does not prove `X` right.
    pub rel_imbalance: R,
    /// One record per sweep.
    pub sweeps: Vec<CorrectionVectorSweepRecord<R>>,
}

/// The diagnostics and the solution `|X⟩`.
type CorrectionVectorOutput<T, St, L> = (CorrectionVectorResult<<T as Scalar>::Real>, Mps<St, L>);

/// Solve `((H − z)² + η²) |X⟩ = |b⟩` by 2-site sweeps from the starting state
/// `x0`.
///
/// `mpo` is `H` and must be Hermitian, which is not checked. Only `η²` enters,
/// so the sign of `eta` has no effect. `x0` is left as it is and need not be
/// normalized or in a canonical form; `b` itself is a good choice, and so is,
/// in a scan over frequencies, the solution at the previous one. The returned
/// `|X⟩` is not normalized and has the form `Mixed { center: 0 }`.
///
/// Every kernel runs on the substrate [`Host::shared`] returns.
///
/// # Errors
///
/// - [`CorrectionVectorError::TooFewSites`] if `x0` has fewer than 2 sites.
/// - [`CorrectionVectorError::LengthMismatch`] if `mpo`, `b` and `x0` differ
///   in length.
/// - [`CorrectionVectorError::InvalidParams`] if `z` is not finite or `eta²`
///   is not a normal number in the real scalar type, if a field of `params`
///   violates its documented constraint, if one of the tolerances
///   `overlap_tol` and `cg.tol` or the target weight is not finite in the real
///   scalar type, or if [`BoundsRoute::SquareMpo`] is requested for
///   block-sparse chains.
/// - [`CorrectionVectorError::ChargeMismatch`] if `b` and `x0` are
///   block-sparse and differ in the charge of an outer bond or in the total
///   flux. The flux may sit on different sites.
/// - [`CorrectionVectorError::Env`], [`CorrectionVectorError::ShapeMismatch`],
///   [`CorrectionVectorError::QnMismatch`] or
///   [`CorrectionVectorError::Projection`] if the site shapes of `mpo`, `b`
///   and `x0`, or the charges on their legs, do not fit each other, or if a
///   block-sparse site of `mpo` has a flux.
/// - [`CorrectionVectorError::ZeroProjection`] if `b` projects to zero on a
///   two-site block.
/// - [`CorrectionVectorError::LocalSolve`] if a local solve fails. One that
///   only misses its tolerance is recorded instead.
/// - [`CorrectionVectorError::TruncSvd`] if a truncated SVD fails.
///
/// # Panics
///
/// `x0` and `b` must be well-formed chains: every site rank 3 and not empty,
/// adjacent bonds equal. Every bond of a block-sparse `mpo` must be `Out` on
/// the left of a site and `In` on its right, as those of [`Mpo::identity`],
/// and block-sparse sites must be stored in the memory order of the host
/// backend. This is not checked, and a violation can panic, for the direction
/// of a bond only after the sweeps, or end in one of the errors above or in
/// [`CorrectionVectorError::OrderMismatch`].
pub fn correction_vector_2site<T, St, L>(
    mpo: &Mpo<St, L>,
    b: &Mps<St, L>,
    z: f64,
    eta: f64,
    x0: &Mps<St, L>,
    params: &CorrectionVectorParams,
) -> Result<CorrectionVectorOutput<T, St, L>, CorrectionVectorError>
where
    T: Scalar,
    St: Storage + StorageFor<L> + Clone,
    L: TensorLayout + Clone,
    Mps<St, L>: CorrectionVectorOps<T> + MpsOps<T, Storage = St, Layout = L>,
    BraketEnvs<St, L>: BraketEnvOps<T, Storage = St, Layout = L>,
    Host: OpsFor<St>,
{
    let n_sites = x0.len();
    if n_sites < 2 {
        return Err(CorrectionVectorError::TooFewSites { n_sites });
    }
    if mpo.len() != n_sites || b.len() != n_sites {
        return Err(CorrectionVectorError::LengthMismatch {
            mpo: mpo.len(),
            b: b.len(),
            x0: n_sites,
        });
    }
    let constants = Constants::<T>::new(z, eta, params)?;
    if params.bounds == BoundsEvaluation::Fixed(BoundsRoute::SquareMpo)
        && <Mps<St, L> as CorrectionVectorOps<T>>::SQUARE_MPO.is_none()
    {
        return Err(CorrectionVectorError::InvalidParams {
            detail: "bounds: the route SquareMpo requires dense chains",
        });
    }
    for (site, (x0_site, b_site)) in x0.sites().iter().zip(b.sites()).enumerate() {
        let [expected, actual] = [x0_site, b_site].map(|s| s.shape()[1]);
        if actual != expected {
            return Err(CorrectionVectorError::ShapeMismatch {
                site,
                field: "b.physical vs x0.physical",
                expected,
                actual,
            });
        }
    }

    x0.check_charges_k(b)?;

    let backend = Host::shared();
    let mut x = x0.clone();
    x.canonicalize(backend.as_ref(), 0);
    let identity = x.identity_k();
    let mut sweeper = Sweeper {
        h_envs: BraketEnvs::build::<T>(&x, mpo, &x)?,
        b_envs: BraketEnvs::build::<T>(&x, &identity, b)?,
        identity,
        middle_block: None,
        x,
        mpo,
        b,
        constants,
        params,
    };

    let mut sweeps: Vec<CorrectionVectorSweepRecord<T::Real>> = Vec::new();
    let mut converged = false;
    for sweep in 0..params.max_sweeps {
        let (all_solves_converged, max_rel_trunc_err) = sweeper.sweep(sweep)?;
        let overlap = inner::<T, _, _, _>(backend.as_ref(), b, &sweeper.x).re();
        let overlap_change = sweeps.last().map(|prev| Float::abs(overlap - prev.overlap));
        // The exact overlap is positive, but a truncation can make it zero or
        // negative.
        converged = all_solves_converged
            && overlap > T::Real::zero()
            && overlap_change.is_some_and(|change| {
                change <= sweeper.constants.overlap_tol * Float::abs(overlap)
            });
        sweeps.push(CorrectionVectorSweepRecord {
            overlap,
            overlap_change,
            all_solves_converged,
            max_rel_trunc_err,
            max_bond: sweeper.x.max_bond_dim(),
        });
        if converged {
            break;
        }
    }
    let overlap = sweeps.last().expect("max_sweeps is at least 1").overlap;
    let Constants { z, eta, .. } = sweeper.constants;
    // `linear_combine` panics on shapes that the sweep reports as errors, so
    // it has to come after the sweep.
    let minus_z = T::from_real_imag(-z, T::Real::zero());
    let shifted_h = Mpo::linear_combine(&[mpo, &sweeper.identity], &[T::one(), minus_z]);
    let rel_imbalance = if overlap == T::Real::zero() {
        T::Real::infinity()
    } else {
        let form = quadratic_form::<T, _, _>(&shifted_h, &sweeper.x, eta);
        Float::abs(form / overlap - T::Real::one())
    };
    let bounds = sweeper.middle_block.and_then(|states| {
        let route = match params.bounds {
            BoundsEvaluation::Off => return None,
            BoundsEvaluation::Auto => states.smaller_route(&shifted_h),
            BoundsEvaluation::Fixed(route) => route,
        };
        Some(states.bounds(&shifted_h, b, eta, route))
    });
    Ok((
        CorrectionVectorResult {
            overlap,
            bounds,
            converged,
            rel_imbalance,
            sweeps,
        },
        sweeper.x,
    ))
}

/// `‖(H − z) x‖² + η² ‖x‖²`, with `H` applied exactly. `shifted_h` is `H − z`.
///
/// `H − z` is applied as one MPO: in the expanded square, terms of size `z²`
/// cancel and can leave nothing of the `η²` term.
fn quadratic_form<T, St, L>(shifted_h: &Mpo<St, L>, x: &Mps<St, L>, eta: T::Real) -> T::Real
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<T, Storage = St, Layout = L>,
    Host: OpsFor<St>,
{
    let backend = Host::shared();
    let shifted_x = apply::<T, _, _, _>(backend.as_ref(), shifted_h, x, None);
    let norm_sq = |psi: &Mps<St, L>| {
        let norm = psi.norm::<T, _>(backend.as_ref());
        norm * norm
    };
    norm_sq(&shifted_x) + eta * eta * norm_sq(x)
}

/// The validated numbers of a run, in the real scalar type.
struct Constants<T: Scalar> {
    z: T::Real,
    eta: T::Real,
    overlap_tol: T::Real,
    /// Square root of the weight of `(H_eff − z) X`.
    h_amplitude: T::Real,
}

impl<T: Scalar> Constants<T> {
    fn new(
        z: f64,
        eta: f64,
        params: &CorrectionVectorParams,
    ) -> Result<Self, CorrectionVectorError> {
        let invalid = |detail| CorrectionVectorError::InvalidParams { detail };
        if params.max_sweeps == 0 {
            return Err(invalid("max_sweeps must be at least 1"));
        }
        if params.cg.max_iter == 0 {
            return Err(invalid("cg.max_iter must be at least 1"));
        }
        // The sign is read before the conversion, which can round a small
        // negative number to zero.
        let non_negative = |x: f64| {
            Some(x)
                .filter(|x| *x >= 0.0)
                .and_then(try_real_from_f64::<T>)
        };
        non_negative(params.cg.tol).ok_or(invalid(
            "cg.tol must be non-negative and finite in the real scalar type",
        ))?;
        validate_trunc_params(&params.trunc).map_err(invalid)?;
        Ok(Self {
            z: try_real_from_f64::<T>(z)
                .ok_or(invalid("z must be finite in the real scalar type"))?,
            eta: try_real_from_f64::<T>(eta)
                .filter(|eta| (*eta * *eta).is_normal())
                .ok_or(invalid(
                    "eta squared must be a normal number of the real scalar type",
                ))?,
            overlap_tol: non_negative(params.overlap_tol).ok_or(invalid(
                "overlap_tol must be non-negative and finite in the real scalar type",
            ))?,
            h_amplitude: non_negative(params.h_target_weight)
                .map(Float::sqrt)
                .ok_or(invalid(
                    "h_target_weight must be non-negative and finite in the real scalar type",
                ))?,
        })
    }
}

/// The state of a run between two blocks.
struct Sweeper<'a, T, St, L>
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    x: Mps<St, L>,
    /// Environments of `⟨X|H|X⟩`.
    h_envs: BraketEnvs<St, L>,
    /// Environments of `⟨X|1|b⟩`.
    b_envs: BraketEnvs<St, L>,
    identity: Mpo<St, L>,
    /// States of the middle block in the latest right-to-left pass, unless the
    /// bounds are off.
    middle_block: Option<BlockStates<T, St, L>>,
    mpo: &'a Mpo<St, L>,
    b: &'a Mps<St, L>,
    constants: Constants<T>,
    params: &'a CorrectionVectorParams,
}

impl<T, St, L> Sweeper<'_, T, St, L>
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: CorrectionVectorOps<T> + MpsOps<T, Storage = St, Layout = L>,
    BraketEnvs<St, L>: BraketEnvOps<T, Storage = St, Layout = L>,
    Host: OpsFor<St>,
{
    /// One left-to-right and one right-to-left pass, starting and ending with
    /// the orthogonality center at site 0. Returns whether every local solve
    /// converged, and the largest relative truncation error.
    fn sweep(&mut self, sweep: usize) -> Result<(bool, T::Real), CorrectionVectorError> {
        let mut all_converged = true;
        let mut max_rel_trunc_err = T::Real::zero();
        let mut record = |(converged, trunc_err): (bool, T::Real)| {
            all_converged &= converged;
            max_rel_trunc_err = max_rel_trunc_err.max(trunc_err);
        };
        let n_blocks = self.x.len() - 1;
        for site in 0..n_blocks {
            // The last block's left site is not absorbed: the right-to-left
            // pass starts at the same block.
            if site > 0 {
                self.h_envs
                    .advance_left::<T>(&self.x, self.mpo, &self.x, site - 1)?;
                self.b_envs
                    .advance_left::<T>(&self.x, &self.identity, self.b, site - 1)?;
            }
            record(self.step(sweep, SweepDirection::LeftToRight, site)?);
        }
        for site in (0..n_blocks).rev() {
            record(self.step(sweep, SweepDirection::RightToLeft, site)?);
            self.h_envs
                .advance_right::<T>(&self.x, self.mpo, &self.x, site + 1)?;
            self.b_envs
                .advance_right::<T>(&self.x, &self.identity, self.b, site + 1)?;
        }
        self.x
            .set_canonical_form(CanonicalForm::Mixed { center: 0 });
        Ok((all_converged, max_rel_trunc_err))
    }

    /// Solve the block at `(site, site + 1)` and write its two new sites.
    /// Returns whether the solve converged, and the relative truncation error.
    fn step(
        &mut self,
        sweep: usize,
        direction: SweepDirection,
        site: usize,
    ) -> Result<(bool, T::Real), CorrectionVectorError> {
        let Constants {
            z,
            eta,
            h_amplitude,
            ..
        } = self.constants;
        let problem = BlockProblem {
            sweep,
            direction,
            site,
            z,
            eta,
            cg: &self.params.cg,
        };
        let solution =
            self.x
                .solve_block_k(&self.h_envs, &self.b_envs, self.mpo, self.b, &problem)?;
        if self.params.bounds != BoundsEvaluation::Off
            && direction == SweepDirection::RightToLeft
            && site == self.x.len() / 2 - 1
        {
            self.middle_block = Some(BlockStates::new(&self.x, site, &solution));
        }
        let split = <Mps<St, L> as CorrectionVectorOps<T>>::split_block_k(
            &solution,
            eta,
            h_amplitude,
            direction,
            &self.params.trunc,
        )
        .map_err(|source| CorrectionVectorError::TruncSvd {
            sweep,
            direction,
            site,
            source,
        })?;
        *self.x.site_mut(site) = split.site_i;
        *self.x.site_mut(site + 1) = split.site_ip1;
        Ok((solution.converged, split.trunc_err))
    }
}

#[cfg(test)]
mod tests;
