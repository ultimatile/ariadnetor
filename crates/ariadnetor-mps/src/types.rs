//! Core MPS/MPO data types.
//!
//! `Mps` / `Mpo` store a `Vec<Tensor<St, L>>` of joined-form site
//! tensors. They carry no compute backend: every operation receives the
//! backend explicitly at its call site (the call-site-supply design), so
//! the chain types are backend-agnostic data containers.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::TruncSvdParams;
use ariadnetor_tensor::{
    DenseLayout, DenseStorage, DenseTensor, Storage, StorageFor, Tensor, TensorLayout,
};
use serde::{Deserialize, Serialize};

/// Canonical form of a tensor chain.
///
/// `Serialize` / `Deserialize` round-trip the form verbatim for MPS
/// serialization. No stricter-than-type validation is imposed on load: the
/// in-memory type does not enforce its documented positional invariants (the
/// setter stores arbitrary values), so rejecting an out-of-order `Partial`
/// would break the lossless round-trip of legally-representable states.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CanonicalForm {
    /// No canonicalization guarantees.
    Unknown,
    /// All sites are left-isometric (A-form). The state is normalized.
    Left,
    /// All sites are right-isometric (B-form). The state is normalized.
    Right,
    /// 0..left_end left-canonical, right_start..N right-canonical.
    /// Non-canonical region spans multiple sites (right_start - left_end > 1).
    Partial {
        /// One past the last left-canonical site: sites `0..left_end` are left-isometric.
        left_end: usize,
        /// First right-canonical site: sites `right_start..N` are right-isometric.
        right_start: usize,
    },
    /// Single-site orthogonality center at `center`.
    /// 0..center left-canonical, center+1..N right-canonical.
    Mixed {
        /// Index of the single orthogonality-center site.
        center: usize,
    },
}

impl CanonicalForm {
    /// The single orthogonality-center site this form pins down on a
    /// chain of `len` sites: `Mixed` names it, and `Left` / `Right` put
    /// it on the last / first site. `None` for `Unknown` and `Partial`.
    ///
    /// # Panics
    ///
    /// Panics if `len` is 0: an empty chain has no center to report.
    pub(crate) fn center_site(&self, len: usize) -> Option<usize> {
        assert!(
            len > 0,
            "center_site: the chain must have at least one site"
        );
        match self {
            CanonicalForm::Mixed { center } => Some(*center),
            CanonicalForm::Left => Some(len - 1),
            CanonicalForm::Right => Some(0),
            CanonicalForm::Unknown | CanonicalForm::Partial { .. } => None,
        }
    }

    /// The bounds `(left, right)` this form guarantees on a chain of `len`
    /// sites: sites `0..left` are left-isometric and `right..len` are
    /// right-isometric. `Unknown` guarantees nothing, `(0, len)`.
    pub(crate) fn isometric_bounds(&self, len: usize) -> (usize, usize) {
        match self {
            CanonicalForm::Mixed { center } => (*center, center.saturating_add(1)),
            CanonicalForm::Left => (len, len),
            CanonicalForm::Right => (0, 0),
            CanonicalForm::Partial {
                left_end,
                right_start,
            } => (*left_end, *right_start),
            CanonicalForm::Unknown => (0, len),
        }
    }
}

#[cfg(test)]
mod tests;

/// How singular values are distributed during truncation sweeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvdAbsorb {
    /// S stays at the current site (against sweep direction).
    Left,
    /// S accompanies the sweep direction (standard algorithm).
    #[default]
    Right,
    /// √S applied to both sides (symmetric split).
    /// Result is not mixed-canonical.
    Both,
}

/// Parameters for MPS/MPO truncation.
#[derive(Debug, Clone)]
pub struct TruncateParams {
    /// Truncated-SVD parameters (bond cap and singular-value cutoff).
    pub svd: TruncSvdParams,
    /// Where the singular values are absorbed after each split.
    pub absorb: SvdAbsorb,
    /// Optional target orthogonality center for the finishing pass;
    /// `None` leaves the center at the sweep's natural end site.
    pub center: Option<usize>,
}

impl From<TruncSvdParams> for TruncateParams {
    fn from(svd: TruncSvdParams) -> Self {
        Self {
            svd,
            absorb: SvdAbsorb::default(),
            center: None,
        }
    }
}

/// Initial-guess generator for [`ApplyMethod::Variational`]. Its truncation
/// to `chi_max` sets the fixed bond the variational sweeps then refine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariationalInit {
    /// Seed from the [`ApplyMethod::ZipUp`] result.
    ZipUp,
    /// Seed from the density-matrix result.
    DensityMatrix,
}

/// Parameters for [`ApplyMethod::SuccessiveRandomized`].
///
/// Two stopping modes:
///
/// - **Fixed rank** (`output_dim = Some(k)`): every output bond is `k`,
///   clamped per site to the exactly representable rank. `cutoff`,
///   `sketch_dim`, `sketch_increment`, and `min_dim` are validated for
///   configuration hygiene but not consulted. If the product does not fit
///   into rank `k`, the error is in general larger than that of the best
///   state of that rank, so choose `k` larger than the bond you want in the
///   end and let the finishing pass truncate to that bond.
/// - **Adaptive** (`output_dim = None`, dense chains only): each bond starts
///   at `sketch_dim` and grows by `sketch_increment` until the leave-one-out
///   error estimate satisfies `err <= cutoff * norm_estimate` (with the bond
///   at least `min_dim`), or the per-site cap is reached. `cutoff` is
///   required in this mode.
///
/// `cutoff` is the per-site randomized QB stopping criterion of the
/// underlying algorithm, not a certified bound on the global relative
/// error of the output MPS: the estimate is statistically unbiased for
/// the previous rank's error and per-bond, so the realized global error
/// can exceed `cutoff` by a modest factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuccessiveRandomizedParams {
    /// Fixed output bond dimension. `Some(k)` short-circuits the adaptive
    /// loop; `None` selects adaptive mode (which requires `cutoff`).
    pub output_dim: Option<usize>,
    /// Relative per-site stopping tolerance for adaptive mode. Must be
    /// finite and non-negative when `Some`.
    pub cutoff: Option<f64>,
    /// Lower bound on each adaptive bond (clamped to the per-site cap).
    pub min_dim: usize,
    /// Upper bound on every output bond. `None` defaults to the product
    /// of the maximum MPO and MPS bond dimensions (the rank beyond which
    /// the product is exactly representable); for the linear-combination
    /// entry
    /// ([`apply_sum_successive_randomized`](crate::apply_sum_successive_randomized))
    /// the default is that product summed over the terms.
    pub max_dim: Option<usize>,
    /// Initial sketch size for adaptive mode.
    pub sketch_dim: usize,
    /// Sketch growth per adaptive round.
    pub sketch_increment: usize,
    /// RNG seed for the Gaussian sketch. Runs with equal seeds and inputs
    /// produce identical output.
    pub seed: u64,
}

impl Default for SuccessiveRandomizedParams {
    /// Adaptive mode (see [`SuccessiveRandomizedParams`] for its limits) at
    /// `cutoff = 1e-6` with a small initial sketch — practical defaults for
    /// small problems; tune `sketch_dim` / `sketch_increment` per workload.
    fn default() -> Self {
        Self {
            output_dim: None,
            cutoff: Some(1e-6),
            min_dim: 1,
            max_dim: None,
            sketch_dim: 4,
            sketch_increment: 4,
            seed: 0,
        }
    }
}

/// Algorithm used by [`apply_with_method`](super::dispatch::apply_with_method)
/// to multiply an MPO into an MPS.
///
/// `Eq` is intentionally not derived: [`Variational`](ApplyMethod::Variational)
/// carries an `f64` tolerance, which is `PartialEq` but not `Eq`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ApplyMethod {
    /// Per-site MPO·MPS product with a streaming forward QR sweep
    /// (or truncated SVD when `forward_cap = Some(k)` and the natural
    /// per-site forward rank exceeds `k * chi_max`). When the caller
    /// passes `Some(TruncateParams)`, the forward sweep is followed by a
    /// standard `canonicalize` + `truncate` finishing pass that honors
    /// every `SvdAbsorb` variant and any in-range `params.center`. When
    /// `params` is `None`, no canonicalization or truncation runs after
    /// the forward sweep, and the result is left in `Mixed { center: n
    /// - 1 }`.
    ///
    /// `forward_cap = None` is lossless streaming naive: the forward
    /// branch is QR-only, and the final state matches a hypothetical
    /// materialize-then-compress baseline modulo QR sign and
    /// floating-point roundoff. The streaming forward keeps peak per-site
    /// bond bounded by the QR ranks rather than the fully inflated
    /// `w_R * chi_R`.
    StreamingNaive {
        /// Cap on the per-site forward rank; `None` keeps the forward
        /// sweep lossless (QR-only), `Some(k)` switches to truncated SVD
        /// once the natural rank exceeds `k * chi_max`.
        forward_cap: Option<std::num::NonZeroUsize>,
    },
    /// Single-pass form of the Stoudenmire-White zip-up algorithm:
    /// right-canonicalize the MPS, then a forward sweep where each site's
    /// SVD bond is truncated directly to `chi_max`, with no separate backward
    /// truncation pass. Consumes `params.svd` (`chi_max`,
    /// `target_trunc_err`); `params = None` keeps full SVD rank at every
    /// bond (lossless). `params.absorb` and `params.center` are not
    /// consulted, because zip-up intrinsically carries the singular values
    /// rightward and ends with the orthogonality center at the last site.
    /// Distinct from
    /// [`StreamingNaive`](ApplyMethod::StreamingNaive), which keeps a full
    /// `chi_max` backward sweep.
    ///
    /// The published algorithm keeps a larger bond in the forward sweep and
    /// reduces it in a return sweep. To add that sweep here, apply with a
    /// larger `chi_max` and call [`Mps::truncate`] on the result.
    ///
    /// Only the MPS is right-canonicalized, so a truncated result depends on
    /// the gauge the MPO was built in. The published algorithm also moves the
    /// MPO's orthogonality center to the first site. That is not done here,
    /// because it weighs each MPO term by its own Frobenius norm and not by
    /// its effect on the state: in `1 + |1...1><0...0|` on `n` spin-1/2 sites
    /// the identity has norm `2^(n/2)` and the string has norm 1, so the
    /// string is cut first even where both contribute equally to the result.
    /// Where that dependence matters, use
    /// [`DensityMatrix`](ApplyMethod::DensityMatrix) or
    /// [`StreamingNaive`](ApplyMethod::StreamingNaive) with
    /// `forward_cap = None`, which truncate by the product itself.
    ZipUp,
    /// Density-matrix compression: materialize the untruncated product
    /// `φ = Wψ`, accumulate the `⟨φ|φ⟩` right environment, then a single
    /// left-to-right sweep that forms the reduced density matrix
    /// `ρ = θ · R · θ†` at each bond and keeps its largest `chi_max`
    /// eigenvectors. Because `ρ` is Hermitian positive-semidefinite, its
    /// dominant eigenvectors are its dominant left singular vectors, so the
    /// truncation reuses the SVD (for a PSD matrix the SVD coincides with the
    /// eigendecomposition). Only `params.svd.chi_max` is consulted; `params =
    /// None` (or `chi_max = None`) keeps full rank at every bond (lossless).
    /// `params.svd.target_trunc_err`, `params.absorb`, and `params.center` are
    /// not consulted — the sweep carries the orthogonality center to the last
    /// site like [`ZipUp`](ApplyMethod::ZipUp), and a `target_trunc_err` cutoff
    /// in the caller's Schmidt-value domain would need a dedicated truncated
    /// eigensolver (forming `ρ` moves truncation into the squared-eigenvalue
    /// domain). Forming `ρ` also squares the Schmidt spectrum, so with
    /// `chi_max` set, Schmidt values below roughly `√ε` relative to the largest
    /// can be lost even if `chi_max` has room for them.
    /// [`StreamingNaive`](ApplyMethod::StreamingNaive) with
    /// `forward_cap = None` truncates the same product without forming `ρ`.
    DensityMatrix,
    /// Variational (fit) compression: minimize `‖φ − Wψ‖` at the fixed bond
    /// set by the initial guess, via single-site DMRG-style sweeps whose local
    /// update replaces the center tensor with the `⟨φ|W|ψ⟩` environment
    /// projection `P_j = L(j)·W_j·ψ_j·R(j+1)`. Because the off-center sites are
    /// isometric, `P_j` is the exact per-site minimizer of `‖φ − Wψ‖²`.
    ///
    /// Seeded from `init` (zip-up or density-matrix, truncated to
    /// `params.svd.chi_max`), then swept until the relative change of the
    /// center overlap `‖P_center‖²` between successive cycles is at or below
    /// `tol`, or `max_sweeps` full L→R + R→L cycles have run. Only
    /// `params.svd.chi_max` is consulted (it sizes the seed and thus the fixed
    /// bond); `params.absorb`, `params.center`, and `params.target_trunc_err`
    /// are not — the bond is held fixed at the seed's. Like the other
    /// compression methods the sweep maintains a single orthogonality center (a
    /// single-site gauge); it merely ends at a different site (see below).
    ///
    /// Host-pinned: this method builds on the host-resident
    /// [`BraketEnvs`](crate::BraketEnvs) primitive, so — like DMRG — the whole
    /// computation runs on the `Host` substrate and the `backend` passed to
    /// [`apply_with_method`](super::dispatch::apply_with_method) is **not
    /// consulted**. The result is left in `Mixed { center: 0 }` (the R→L
    /// half-sweep runs last, matching the DMRG sweep convention), unlike
    /// [`ZipUp`](ApplyMethod::ZipUp) / [`DensityMatrix`](ApplyMethod::DensityMatrix)
    /// which end at `center: n − 1`.
    Variational {
        /// Initial-guess generator; its `chi_max` truncation fixes the bond
        /// the sweeps refine.
        init: VariationalInit,
        /// Maximum number of full L→R + R→L sweep cycles.
        max_sweeps: usize,
        /// Relative-change convergence tolerance on the center overlap
        /// `‖P_center‖²` between successive cycles.
        tol: f64,
    },
    /// Successive randomized compression (SRC): a single right-to-left
    /// sweep that computes a compressed `η ≈ Wψ` directly, without ever
    /// materializing the `w_R * chi_R` product MPS. Each site is the Q
    /// factor of a randomized QB decomposition whose test matrix is a
    /// Khatri-Rao product of per-site Gaussian matrices, realized as
    /// cached batched environment recursions; the output bond is fixed or
    /// chosen adaptively from a leave-one-out error estimate (see
    /// [`SuccessiveRandomizedParams`]). Algorithm from arXiv:2504.06475.
    ///
    /// On block-sparse chains the sketch keeps the charge sectors apart, and
    /// each site but the first consists of the leading singular vectors of
    /// the sketch over all sectors, so the requested rank is the total over
    /// the sectors of a bond.
    ///
    /// The result is a random variable of the seed: exact with
    /// probability one whenever the product is exactly representable at
    /// the selected bond, and near the tolerance-selected rank otherwise.
    /// Exact means up to rounding errors relative to the norms of the
    /// sites. If the contributions of large elements cancel or vanish, so
    /// that the product is smaller than these errors, it can be lost without
    /// an error.
    ///
    /// The sweep ends with the orthogonality center at the first site
    /// (`Mixed { center: 0 }`), like
    /// [`Variational`](ApplyMethod::Variational). When the caller passes
    /// `Some(TruncateParams)`, the sweep is followed by the standard
    /// `canonicalize` + `truncate` finishing pass (the
    /// [`StreamingNaive`](ApplyMethod::StreamingNaive) convention); all
    /// truncation-side knobs live there, none are consulted during the
    /// sweep itself.
    ///
    /// # Errors
    ///
    /// The only method whose dispatch can return an error:
    /// [`ApplyError::NonFinite`], in both adaptive and fixed mode. See the
    /// variant doc for what is checked and when.
    ///
    /// # Panics
    ///
    /// Panics on empty chains, on an MPO and an MPS whose lengths or
    /// connecting legs differ, on an outer bond of a dimension other than 1,
    /// and on block-sparse chains in adaptive mode. Also panics on parameter
    /// violations documented in [`SuccessiveRandomizedParams`]
    /// (zero dimensions; a missing `cutoff` in adaptive mode; a
    /// non-finite, negative, or not-representable-in-the-scalar's-real-type
    /// `cutoff` in any mode — validation runs even in fixed mode).
    SuccessiveRandomized(SuccessiveRandomizedParams),
}

impl Default for ApplyMethod {
    fn default() -> Self {
        Self::StreamingNaive { forward_cap: None }
    }
}

/// Errors from applying an MPO to an MPS
/// ([`apply_with_method`](crate::apply_with_method)), a linear
/// combination of MPO-MPS products
/// ([`apply_sum_successive_randomized`](crate::apply_sum_successive_randomized)),
/// or an SRC-based rounding
/// ([`Mps::round_successive_randomized`]).
///
/// This carries only genuine runtime failures the caller can recover
/// from. Caller-side contract violations (mismatched chain lengths,
/// invalid parameters, a block-sparse chain passed to a dense-only
/// method) remain panics — they are programmer errors, not recoverable
/// conditions.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ApplyError {
    /// A scan found a non-finite quantity (NaN/inf): the input held one, an
    /// overflowed contraction produced `inf`, or `inf - inf` / `0 * inf`
    /// produced NaN downstream. For
    /// [`ApplyMethod::SuccessiveRandomized`] the scanned quantities are, on
    /// dense chains, every sketch panel (in adaptive mode, that of each
    /// growth round), on block-sparse chains, every given site tensor, and
    /// on both, every assembled site tensor, so an `Ok` state contains only
    /// finite elements. A poisoned state must not flow on as a normal result,
    /// where it would silently corrupt every downstream computation. Only
    /// entry points that perform the scan can report this error — the
    /// SRC-based ones alone (`ApplyMethod::SuccessiveRandomized`, the
    /// linear-combination apply, and the SRC rounding). The other apply
    /// methods do not scan, so a poisoned state they return comes back as
    /// `Ok`.
    ///
    /// The scan runs before the optional finishing pass, so it does not
    /// cover non-finite values arising only inside a requested
    /// `canonicalize` + `truncate`. The elementwise state scans do not
    /// reject a finite state whose Frobenius norm merely overflows the
    /// scalar's real type. On dense chains, both stopping modes
    /// additionally report this error when a sketch panel's column norm
    /// overflow leaves the QR factorization without a finite triangular
    /// factor: the basis such a factorization yields can be elementwise
    /// finite and still column-orthonormal, leaving no state scan able to reject it,
    /// while spanning an arbitrary subspace rather than the sketch's, so
    /// the sites built from it would be silently wrong (see the
    /// successive-randomized module doc). The diagnostic is carried
    /// as `f64` so the error type stays non-generic.
    #[error(
        "MPO-MPS apply produced a non-finite quantity (detected at site {site}): norm = {norm}"
    )]
    NonFinite {
        /// Site index (0-based) where the poison was detected. This is the
        /// detection locus, not necessarily the poison's origin: the
        /// first scanned quantity that folds the poisoned data reports
        /// it, so on dense chains, poison already present in the inputs is
        /// detected at the sweep's first processed site. The locus follows
        /// the sweep's internal check placement and is informational, not a
        /// stable contract.
        site: usize,
        /// The offending non-finite quantity (lossily cast to `f64`,
        /// non-finite by construction): the offending tensor's
        /// Frobenius norm when an elementwise scan fired, or the
        /// degenerated QR diagonal magnitude when the degenerated-factor
        /// check fired.
        norm: f64,
    },
}

/// Result of a truncation operation.
#[derive(Debug, Clone)]
pub struct TruncResult<T: Scalar> {
    /// Truncation error: the discarded singular-value weight accumulated
    /// over the operation.
    pub error: T::Real,
}

/// Internal data container for MPS/MPO tensor chains.
#[derive(Debug, Clone)]
pub(crate) struct TensorChainData<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    pub(crate) sites: Vec<Tensor<St, L>>,
    pub(crate) canonical_form: CanonicalForm,
}

/// Matrix Product State — rank-3 tensor chain.
#[derive(Debug, Clone)]
pub struct Mps<St, L>(pub(crate) TensorChainData<St, L>)
where
    St: Storage + StorageFor<L>,
    L: TensorLayout;

/// Matrix Product Operator — rank-4 tensor chain.
#[derive(Debug, Clone)]
pub struct Mpo<St, L>(pub(crate) TensorChainData<St, L>)
where
    St: Storage + StorageFor<L>,
    L: TensorLayout;

// ============================================================================
// Generic constructors (Mps / Mpo). The chain carries no backend; sites
// are stored as-is and the supplied backend reaches each operation at its
// call site.
// ============================================================================

impl<St, L> Mps<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    /// Create an MPS from a non-empty list of sites.
    ///
    /// # Panics
    ///
    /// Panics if `sites` is empty (use [`empty`](Self::empty) instead).
    pub fn from_sites(sites: Vec<Tensor<St, L>>) -> Self {
        assert!(
            !sites.is_empty(),
            "Mps::from_sites: pass at least one site, or use Mps::empty() for an empty chain",
        );
        Self(TensorChainData {
            sites,
            canonical_form: CanonicalForm::Unknown,
        })
    }

    /// Create an empty MPS.
    pub fn empty() -> Self {
        Self(TensorChainData {
            sites: Vec::new(),
            canonical_form: CanonicalForm::Unknown,
        })
    }
}

impl<St, L> Mpo<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    /// Create an MPO from a non-empty list of sites. See
    /// [`Mps::from_sites`] for semantics.
    pub fn from_sites(sites: Vec<Tensor<St, L>>) -> Self {
        assert!(
            !sites.is_empty(),
            "Mpo::from_sites: pass at least one site, or use Mpo::empty() for an empty chain",
        );
        Self(TensorChainData {
            sites,
            canonical_form: CanonicalForm::Unknown,
        })
    }

    /// Create an empty MPO.
    pub fn empty() -> Self {
        Self(TensorChainData {
            sites: Vec::new(),
            canonical_form: CanonicalForm::Unknown,
        })
    }
}

/// One term of an SRC linear combination: an MPO paired with the MPS it
/// applies to (see
/// [`apply_sum_successive_randomized`](crate::apply_sum_successive_randomized)).
pub type SumTerm<'a, St, L> = (&'a Mpo<St, L>, &'a Mps<St, L>);

impl<T: Scalar> Mpo<DenseStorage<T>, DenseLayout> {
    /// Identity MPO over the given per-site physical dimensions: every
    /// site is the `(1, d, d, 1)` reshaped `d x d` identity matrix, so
    /// applying the operator to any MPS with matching physical dimensions
    /// reproduces the state exactly. All bond dimensions are 1.
    ///
    /// # Panics
    ///
    /// Panics if `phys_dims` is empty or contains a zero dimension: an
    /// identity over zero sites (or a zero-dimensional site space) has no
    /// consumer, and failing here beats failing later at an apply entry.
    pub fn identity(phys_dims: &[usize]) -> Self {
        assert!(
            !phys_dims.is_empty(),
            "Mpo::identity: pass at least one physical dimension"
        );
        let sites = phys_dims
            .iter()
            .map(|&d| {
                assert!(
                    d >= 1,
                    "Mpo::identity: physical dimensions must be at least 1"
                );
                let mut w = DenseTensor::<T>::zeros(vec![1, d, d, 1]);
                for k in 0..d {
                    w.set([0, k, k, 0], num_traits::One::one());
                }
                w
            })
            .collect();
        Self::from_sites(sites)
    }
}
