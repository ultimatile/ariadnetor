//! Chain-keyed dispatch for MPS operations over different storage /
//! layout flavors.
//!
//! [`MpsOps`] is keyed on the chain type itself
//! ([`Mps<DenseStorage<T>, DenseLayout>`](Mps) and
//! [`Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>`](Mps)); each
//! implementation routes to its storage-specific kernel. The trait is
//! **sealed** (its `sealed::Sealed` supertrait is crate-private), so it
//! cannot be implemented downstream and the storage / layout taxonomy is
//! reachable only as its sealed associated types rather than as free
//! `Storage` / `Layout` bounds on a public surface.
//!
//! The public entry points are the multi-arg free functions in
//! [`entries`] ([`inner`], [`braket`], [`apply`], [`apply_with_method`],
//! [`apply_sum_successive_randomized`]) plus the inherent methods on [`Mps`]
//! and [`Mpo`] below. All are generic over the storage and layout of the
//! chain and dispatch through the sealed trait; none names a storage or
//! layout primitive on its own bounds beyond the chain's own type
//! parameters. The free function `braket_each_site`, defined only for Dense
//! chains, sits outside this trait.
//!
//! # Operation authority
//!
//! Every operation of [`MpsOps`] that runs linalg kernels takes its compute
//! backend explicitly at the call site and, but for the host-pinned
//! [`MpsOps::apply_variational_k`], dispatches all of them through that handle
//! via the explicit-backend (`*_with_backend`) paths. The backend is bound by
//! [`OpsFor<Self::Storage>`](ariadnetor_tensor::OpsFor) — the same capability
//! gate the linalg surface enforces — so only a backend that has declared
//! it operates on this chain's storage can be supplied. The chain itself
//! carries no backend, so there is a single, unambiguous authority per
//! call. Block-sparse layout-order safety is enforced inside the linalg
//! twins (their release-active entry checks compare each operand's layout
//! order against the supplied backend's preferred order); dense paths
//! self-normalize.

use std::num::NonZeroUsize;

use crate::chain::TensorChain;
use ariadnetor_core::Scalar;
use ariadnetor_linalg::TruncSvdParams;
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, DenseLayout, DenseStorage, OpsFor, Sector, Storage,
    StorageFor, Tensor, TensorLayout,
};

use super::gate::GateCenter;
use super::types::{
    ApplyError, Mpo, Mps, SuccessiveRandomizedParams, SumTerm, TruncResult, TruncateParams,
    VariationalInit,
};

mod entries;
pub use entries::{apply, apply_sum_successive_randomized, apply_with_method, braket, inner};

mod sealed {
    use ariadnetor_core::Scalar;
    use ariadnetor_tensor::{
        BlockSparseLayout, BlockSparseStorage, DenseLayout, DenseStorage, Sector,
    };

    use crate::types::Mps;

    /// Crate-private supertrait that seals [`super::MpsOps`] against
    /// downstream implementation. Carries no associated surface, so the
    /// public trait projects no taxonomy through it.
    pub trait Sealed {}

    impl<T: Scalar> Sealed for Mps<DenseStorage<T>, DenseLayout> {}
    impl<T: Scalar, S: Sector> Sealed for Mps<BlockSparseStorage<T>, BlockSparseLayout<S>> {}
}

/// Chain-keyed dispatch trait for MPS operations.
///
/// Implemented for the two concrete `Mps` chain types, each pairing a
/// storage / layout via [`MpsOps::Storage`] / [`MpsOps::Layout`] and
/// routing each operation to its storage-specific kernel. Sealed: only the
/// in-crate impls exist, and the trait carries the storage / layout taxa as
/// associated types rather than exposing them on a `pub` bound surface.
///
/// The methods are the kernels behind the public functions and the methods of
/// [`Mps`] and [`Mpo`] whose bounds name this trait; they are not called
/// directly.
pub trait MpsOps<T: Scalar>: sealed::Sealed {
    /// Layout type paired with this chain. Needed to name the sibling
    /// chain type [`Mpo<Self::Storage, Self::Layout>`](Mpo) in the
    /// multi-arg methods, which `Self = Mps<St, L>` alone cannot recover.
    type Layout: TensorLayout;
    /// Storage type paired with this chain. The `StorageFor<Self::Layout>`
    /// bound lets the methods name the sibling `Mpo<Self::Storage,
    /// Self::Layout>` (whose own bound requires the pairing).
    type Storage: Storage + StorageFor<Self::Layout>;

    /// Compute the inner product ⟨ψ|φ⟩.
    fn inner_k<B: OpsFor<Self::Storage>>(backend: &B, psi: &Self, phi: &Self) -> T;

    /// Compute the norm ‖ψ‖.
    fn norm_k<B: OpsFor<Self::Storage>>(backend: &B, psi: &Self) -> T::Real;

    /// Compute the expectation value ⟨ψ|O|φ⟩.
    fn braket_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        psi: &Self,
        op: &Mpo<Self::Storage, Self::Layout>,
        phi: &Self,
    ) -> T;

    /// Apply an MPO to an MPS: O|ψ⟩ via the streaming-naive algorithm.
    ///
    /// `forward_cap = None` keeps the forward pass on its QR-only branch
    /// (lossless streaming naive). `forward_cap = Some(k)` falls to a
    /// truncated SVD with cap `k * chi_max` when the natural per-site
    /// forward rank exceeds it.
    fn apply_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        op: &Mpo<Self::Storage, Self::Layout>,
        psi: &Self,
        params: Option<&TruncateParams>,
        forward_cap: Option<NonZeroUsize>,
    ) -> Self
    where
        Self: Sized;

    /// Apply an MPO to an MPS via a single-pass form of the Stoudenmire-White
    /// zip-up algorithm: right-canonicalize `psi`, then a single forward sweep
    /// with per-site SVD truncated directly to `chi_max` (from `params.svd`)
    /// and no backward pass. `params = None` keeps full rank (lossless).
    fn apply_zipup_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        op: &Mpo<Self::Storage, Self::Layout>,
        psi: &Self,
        params: Option<&TruncateParams>,
    ) -> Self
    where
        Self: Sized;

    /// Apply an MPO to an MPS via the density-matrix algorithm: materialize
    /// the untruncated product, accumulate the `⟨φ|φ⟩` right environment, then
    /// a single forward sweep truncating each bond's reduced density matrix to
    /// `chi_max` (from `params.svd`) via its dominant eigenvectors. `params =
    /// None` keeps full rank (lossless).
    fn apply_density_matrix_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        op: &Mpo<Self::Storage, Self::Layout>,
        psi: &Self,
        params: Option<&TruncateParams>,
    ) -> Self
    where
        Self: Sized;

    /// Apply an MPO to an MPS via single-site variational fitting: seed from
    /// zip-up or density-matrix (`init`, truncated to `params.svd.chi_max`),
    /// then DMRG-style single-site sweeps whose local update is the `⟨φ|W|ψ⟩`
    /// environment projection, iterated until the center overlap's relative
    /// change is at or below `tol` or `max_sweeps` cycles run.
    ///
    /// Host-pinned: builds on the host-resident `BraketEnvs` primitive, so
    /// `backend` is not consulted (the concrete impls run on `Host`).
    fn apply_variational_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        op: &Mpo<Self::Storage, Self::Layout>,
        psi: &Self,
        params: Option<&TruncateParams>,
        init: VariationalInit,
        max_sweeps: usize,
        tol: f64,
    ) -> Self
    where
        Self: Sized;

    /// Apply an MPO to an MPS via successive randomized compression (SRC):
    /// a single right-to-left randomized sweep with adaptive or fixed-rank
    /// bond selection. See
    /// [`ApplyMethod::SuccessiveRandomized`](super::types::ApplyMethod::SuccessiveRandomized)
    /// for the errors and panics.
    fn apply_successive_randomized_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        op: &Mpo<Self::Storage, Self::Layout>,
        psi: &Self,
        params: Option<&TruncateParams>,
        src: SuccessiveRandomizedParams,
    ) -> Result<Self, ApplyError>
    where
        Self: Sized;

    /// Apply a coefficient-weighted sum of MPO-MPS products via SRC in one
    /// sweep, sharing the Gaussian sketch across terms (see
    /// [`apply_sum_successive_randomized`]).
    fn apply_sum_successive_randomized_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        terms: &[SumTerm<'_, Self::Storage, Self::Layout>],
        coeffs: &[T],
        params: Option<&TruncateParams>,
        src: SuccessiveRandomizedParams,
    ) -> Result<Self, ApplyError>
    where
        Self: Sized;

    /// Round (compress) the chain in place via SRC with an identity MPO
    /// (see [`Mps::round_successive_randomized`]).
    fn round_successive_randomized_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        chain: &mut Self,
        src: SuccessiveRandomizedParams,
    ) -> Result<(), ApplyError>;

    /// Position the orthogonality center at `center`.
    fn canon_k<B: OpsFor<Self::Storage>>(backend: &B, chain: &mut Self, center: usize);

    /// Truncate bond dimensions according to `params`.
    fn trunc_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        chain: &mut Self,
        params: &TruncateParams,
    ) -> TruncResult<T>;

    /// Apply a two-site gate to sites `site` and `site + 1` (see
    /// [`Mps::apply_two_site_gate`]).
    fn apply_two_site_gate_k<B: OpsFor<Self::Storage>>(
        backend: &B,
        chain: &mut Self,
        site: usize,
        gate: &Tensor<Self::Storage, Self::Layout>,
        svd: &TruncSvdParams,
        center: GateCenter,
    ) -> TruncResult<T>;

    /// Linear combination of MPOs (see [`Mpo::linear_combine`]).
    fn linear_combine_mpos_k(
        mpos: &[&Mpo<Self::Storage, Self::Layout>],
        coefs: &[T],
    ) -> Mpo<Self::Storage, Self::Layout>;
}

// ---------------------------------------------------------------------------
// Dense implementation
// ---------------------------------------------------------------------------

impl<T: Scalar> MpsOps<T> for Mps<DenseStorage<T>, DenseLayout> {
    type Storage = DenseStorage<T>;
    type Layout = DenseLayout;

    fn inner_k<B: OpsFor<DenseStorage<T>>>(backend: &B, psi: &Self, phi: &Self) -> T {
        super::inner::inner_dense(backend, psi, phi)
    }

    fn norm_k<B: OpsFor<DenseStorage<T>>>(backend: &B, psi: &Self) -> T::Real {
        super::inner::norm_dense(backend, psi)
    }

    fn braket_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        psi: &Self,
        op: &Mpo<DenseStorage<T>, DenseLayout>,
        phi: &Self,
    ) -> T {
        super::inner::braket_dense(backend, psi, op, phi)
    }

    fn apply_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        op: &Mpo<DenseStorage<T>, DenseLayout>,
        psi: &Self,
        params: Option<&TruncateParams>,
        forward_cap: Option<NonZeroUsize>,
    ) -> Self {
        super::apply::apply_streaming_naive_dense(backend, op, psi, params, forward_cap)
    }

    fn apply_zipup_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        op: &Mpo<DenseStorage<T>, DenseLayout>,
        psi: &Self,
        params: Option<&TruncateParams>,
    ) -> Self {
        super::apply::apply_zipup_dense(backend, op, psi, params)
    }

    fn apply_density_matrix_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        op: &Mpo<DenseStorage<T>, DenseLayout>,
        psi: &Self,
        params: Option<&TruncateParams>,
    ) -> Self {
        super::apply::apply_density_matrix_dense(backend, op, psi, params)
    }

    // Host-pinned: `_backend` is ignored — the kernel runs on `Host` (see
    // `ApplyMethod::Variational`).
    fn apply_variational_k<B: OpsFor<DenseStorage<T>>>(
        _backend: &B,
        op: &Mpo<DenseStorage<T>, DenseLayout>,
        psi: &Self,
        params: Option<&TruncateParams>,
        init: VariationalInit,
        max_sweeps: usize,
        tol: f64,
    ) -> Self {
        super::apply::apply_variational_dense(op, psi, params, init, max_sweeps, tol)
    }

    fn apply_successive_randomized_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        op: &Mpo<DenseStorage<T>, DenseLayout>,
        psi: &Self,
        params: Option<&TruncateParams>,
        src: SuccessiveRandomizedParams,
    ) -> Result<Self, ApplyError> {
        super::apply::apply_successive_randomized_dense(backend, op, psi, params, src)
    }

    fn apply_sum_successive_randomized_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        terms: &[SumTerm<'_, DenseStorage<T>, DenseLayout>],
        coeffs: &[T],
        params: Option<&TruncateParams>,
        src: SuccessiveRandomizedParams,
    ) -> Result<Self, ApplyError> {
        super::apply::apply_sum_successive_randomized_dense(backend, terms, coeffs, params, src)
    }

    fn round_successive_randomized_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        chain: &mut Self,
        src: SuccessiveRandomizedParams,
    ) -> Result<(), ApplyError> {
        assert!(
            chain.len() > 0,
            "round_successive_randomized: chain must have at least one site"
        );
        // The identity MPO is built once per call from the chain's own
        // physical dimensions; rounding is the truncation, so the sweep
        // runs without a finishing pass.
        let phys_dims: Vec<usize> = (0..chain.len()).map(|i| chain.site(i).shape()[1]).collect();
        let id = Mpo::identity(&phys_dims);
        *chain = super::apply::apply_successive_randomized_dense(backend, &id, chain, None, src)?;
        Ok(())
    }

    fn canon_k<B: OpsFor<DenseStorage<T>>>(backend: &B, chain: &mut Self, center: usize) {
        super::canonicalize::canonicalize_dense(backend, chain, center);
    }

    fn trunc_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        chain: &mut Self,
        params: &TruncateParams,
    ) -> TruncResult<T> {
        super::truncate::truncate_dense(backend, chain, params)
    }

    fn apply_two_site_gate_k<B: OpsFor<DenseStorage<T>>>(
        backend: &B,
        chain: &mut Self,
        site: usize,
        gate: &Tensor<DenseStorage<T>, DenseLayout>,
        svd: &TruncSvdParams,
        center: GateCenter,
    ) -> TruncResult<T> {
        super::gate::apply_two_site_gate_dense(backend, chain, site, gate, svd, center)
    }

    fn linear_combine_mpos_k(
        mpos: &[&Mpo<DenseStorage<T>, DenseLayout>],
        coefs: &[T],
    ) -> Mpo<DenseStorage<T>, DenseLayout> {
        super::linear_combine::linear_combine_dense(mpos, coefs)
    }
}

// ---------------------------------------------------------------------------
// BlockSparse implementation
// ---------------------------------------------------------------------------

/// Shared panic for the SRC-based entries without a block-sparse kernel.
fn src_dense_only_panic(entry: &str) -> ! {
    panic!("{entry} is dense-only: it is not implemented for block-sparse chains");
}

impl<T: Scalar, S: Sector> MpsOps<T> for Mps<BlockSparseStorage<T>, BlockSparseLayout<S>> {
    type Storage = BlockSparseStorage<T>;
    type Layout = BlockSparseLayout<S>;

    fn inner_k<B: OpsFor<BlockSparseStorage<T>>>(backend: &B, psi: &Self, phi: &Self) -> T {
        super::inner::inner_bsp(backend, psi, phi)
    }

    fn norm_k<B: OpsFor<BlockSparseStorage<T>>>(backend: &B, psi: &Self) -> T::Real {
        super::inner::norm_bsp(backend, psi)
    }

    fn braket_k<B: OpsFor<BlockSparseStorage<T>>>(
        backend: &B,
        psi: &Self,
        op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        phi: &Self,
    ) -> T {
        super::inner::braket_bsp(backend, psi, op, phi)
    }

    fn apply_k<B: OpsFor<BlockSparseStorage<T>>>(
        backend: &B,
        op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        psi: &Self,
        params: Option<&TruncateParams>,
        forward_cap: Option<NonZeroUsize>,
    ) -> Self {
        super::apply::apply_streaming_naive_bsp(backend, op, psi, params, forward_cap)
    }

    fn apply_zipup_k<B: OpsFor<BlockSparseStorage<T>>>(
        backend: &B,
        op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        psi: &Self,
        params: Option<&TruncateParams>,
    ) -> Self {
        super::apply::apply_zipup_bsp(backend, op, psi, params)
    }

    fn apply_density_matrix_k<B: OpsFor<BlockSparseStorage<T>>>(
        backend: &B,
        op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        psi: &Self,
        params: Option<&TruncateParams>,
    ) -> Self {
        super::apply::apply_density_matrix_bsp(backend, op, psi, params)
    }

    // Host-pinned: `_backend` is ignored — the kernel runs on `Host` (see
    // `ApplyMethod::Variational`).
    fn apply_variational_k<B: OpsFor<BlockSparseStorage<T>>>(
        _backend: &B,
        op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        psi: &Self,
        params: Option<&TruncateParams>,
        init: VariationalInit,
        max_sweeps: usize,
        tol: f64,
    ) -> Self {
        super::apply::apply_variational_bsp(op, psi, params, init, max_sweeps, tol)
    }

    fn apply_successive_randomized_k<B: OpsFor<BlockSparseStorage<T>>>(
        backend: &B,
        op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        psi: &Self,
        params: Option<&TruncateParams>,
        src: SuccessiveRandomizedParams,
    ) -> Result<Self, ApplyError> {
        super::apply::apply_successive_randomized_bsp(backend, op, psi, params, src)
    }

    fn apply_sum_successive_randomized_k<B: OpsFor<BlockSparseStorage<T>>>(
        _backend: &B,
        _terms: &[SumTerm<'_, BlockSparseStorage<T>, BlockSparseLayout<S>>],
        _coeffs: &[T],
        _params: Option<&TruncateParams>,
        _src: SuccessiveRandomizedParams,
    ) -> Result<Self, ApplyError> {
        src_dense_only_panic("apply_sum_successive_randomized");
    }

    fn round_successive_randomized_k<B: OpsFor<BlockSparseStorage<T>>>(
        _backend: &B,
        _chain: &mut Self,
        _src: SuccessiveRandomizedParams,
    ) -> Result<(), ApplyError> {
        src_dense_only_panic("round_successive_randomized");
    }

    fn canon_k<B: OpsFor<BlockSparseStorage<T>>>(backend: &B, chain: &mut Self, center: usize) {
        super::canonicalize::canonicalize_bsp(backend, chain, center);
    }

    fn trunc_k<B: OpsFor<BlockSparseStorage<T>>>(
        backend: &B,
        chain: &mut Self,
        params: &TruncateParams,
    ) -> TruncResult<T> {
        super::truncate::truncate_bsp(backend, chain, params)
    }

    fn apply_two_site_gate_k<B: OpsFor<BlockSparseStorage<T>>>(
        backend: &B,
        chain: &mut Self,
        site: usize,
        gate: &Tensor<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        svd: &TruncSvdParams,
        center: GateCenter,
    ) -> TruncResult<T> {
        super::gate::apply_two_site_gate_bsp(backend, chain, site, gate, svd, center)
    }

    fn linear_combine_mpos_k(
        mpos: &[&Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>],
        coefs: &[T],
    ) -> Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>> {
        super::linear_combine::linear_combine_bsp(mpos, coefs)
    }
}

// ---------------------------------------------------------------------------
// Inherent methods on `Mps` and `Mpo`. Keyed on the chain, they dispatch
// through the sealed trait without naming a storage / layout primitive on
// their public bounds beyond the chain's own type parameters.
// ---------------------------------------------------------------------------

impl<St, L> Mpo<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    /// The MPO of the operator `Σ_t coefs[t] · mpos[t]`.
    ///
    /// The result is not compressed: each of its inner bond dimensions is the
    /// sum of those of `mpos`. The outer bonds are those of every MPO in
    /// `mpos`, which must be the same. Each site has the memory order of that
    /// site of `mpos[0]`.
    ///
    /// Block-sparse MPOs must also agree, site by site, in the flux, in both
    /// physical legs and in the directions of the bonds. Two operators that
    /// change the total charge by the same amount, but carry it as the flux of
    /// different sites, are therefore rejected.
    ///
    /// # Panics
    ///
    /// Panics if `mpos` is empty, if `coefs` does not hold one finite
    /// coefficient per MPO, if the MPOs have no sites or differ in length, in
    /// a physical dimension or in the dimension of an outer bond, if a site
    /// does not have four legs, or if two neighboring sites of an MPO disagree
    /// on their bond: on its dimension for dense MPOs, on the whole leg for
    /// block-sparse ones. Also panics if block-sparse MPOs do not agree as
    /// stated above.
    pub fn linear_combine<T>(mpos: &[&Self], coefs: &[T]) -> Self
    where
        T: Scalar,
        Mps<St, L>: MpsOps<T, Storage = St, Layout = L>,
    {
        <Mps<St, L> as MpsOps<T>>::linear_combine_mpos_k(mpos, coefs)
    }
}

impl<St, L> Mps<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    /// Position the orthogonality center at `center`.
    pub fn canonicalize<T, B>(&mut self, backend: &B, center: usize)
    where
        T: Scalar,
        Mps<St, L>: MpsOps<T, Storage = St, Layout = L>,
        B: OpsFor<St>,
    {
        <Self as MpsOps<T>>::canon_k(backend, self, center);
    }

    /// Truncate bond dimensions according to `params`.
    pub fn truncate<T, B>(&mut self, backend: &B, params: &TruncateParams) -> TruncResult<T>
    where
        T: Scalar,
        Mps<St, L>: MpsOps<T, Storage = St, Layout = L>,
        B: OpsFor<St>,
    {
        <Self as MpsOps<T>>::trunc_k(backend, self, params)
    }

    /// Apply the two-site operator `gate` to sites `site` and `site + 1`,
    /// truncating the new bond between them according to `svd`.
    ///
    /// `gate` has legs `(out_site, out_site+1, in_site, in_site+1)`, outputs
    /// before inputs like the rows and columns of the
    /// [`SiteOps`](crate::SiteOps) matrices. It need not be unitary.
    ///
    /// - A dense gate is the `reshape_logical([d, d', d, d'])` of a
    ///   `d·d' × d·d'` operator matrix whose rows are outputs.
    /// - Each output leg of a block-sparse gate equals the physical leg of its
    ///   site, and each input leg is that leg
    ///   [`reversed`](ariadnetor_tensor::QNIndex::reversed). The gate may have
    ///   any flux, by which it shifts the total charge of the state.
    ///
    /// The sites outside the pair must be isometric toward it. Whatever part
    /// of that the canonical form does not already guarantee is established
    /// first by QR / LQ steps that move the gauge toward the pair, so a center
    /// `k` sites away costs `k` steps and a center on the pair costs none
    /// (`Unknown` canonicalizes the whole chain). On return the form is
    /// `Mixed` with the center on the site `center` selects.
    ///
    /// Returns the Frobenius norm of the discarded singular values. The
    /// sites the canonical form covers are trusted to be isometric as it
    /// claims, not re-checked; when they are, this equals the absolute state
    /// error the truncation introduced. The state is not
    /// renormalized.
    ///
    /// # Panics
    ///
    /// Panics if `site + 1 >= self.len()`, if `gate.shape()` is not
    /// `[d_site, d_site+1, d_site, d_site+1]` for the physical dimensions of
    /// the two sites, if the legs of a block-sparse gate are not those stated
    /// above, if [`TruncSvdParams::validate`] rejects `svd`, or if the stored
    /// canonical form is inconsistent with the chain length `n` (a `Mixed`
    /// center at or past `n`, a `Partial` `right_start` past `n`, or a
    /// `Partial` whose `left_end` exceeds its `right_start`). Also panics if a
    /// site of the pair is not rank 3, if a bond that the call contracts
    /// differs between its two sites, or if an internal linear-algebra call
    /// returns an error.
    pub fn apply_two_site_gate<T, B>(
        &mut self,
        backend: &B,
        site: usize,
        gate: &Tensor<St, L>,
        svd: &TruncSvdParams,
        center: GateCenter,
    ) -> TruncResult<T>
    where
        T: Scalar,
        Mps<St, L>: MpsOps<T, Storage = St, Layout = L>,
        B: OpsFor<St>,
    {
        <Self as MpsOps<T>>::apply_two_site_gate_k(backend, self, site, gate, svd, center)
    }

    /// Round (compress) the MPS in place via successive randomized
    /// compression: apply an identity MPO — built once per call from the
    /// chain's own physical dimensions — through the SRC sweep, selecting
    /// each output bond adaptively (or at the fixed rank) per `src`. This
    /// is the adaptive counterpart of [`truncate`](Self::truncate): the
    /// bond is chosen by the sweep's leave-one-out error estimate instead
    /// of a pre-canonicalized SVD cut, and no prior canonicalization of
    /// the input is required. The result is left in `Mixed { center: 0 }`.
    ///
    /// The sweep runs without a finishing pass (rounding is the
    /// truncation); callers wanting a specific gauge or a further SVD cut
    /// compose [`canonicalize`](Self::canonicalize) /
    /// [`truncate`](Self::truncate) afterwards.
    ///
    /// # Panics
    ///
    /// Panics on block-sparse chains, for which the rounding is not
    /// implemented, on an empty chain, on an outer bond of a dimension other
    /// than 1, on a site with a zero physical dimension (via the
    /// [`Mpo::identity`] construction), and on the parameter violations
    /// documented in [`SuccessiveRandomizedParams`].
    ///
    /// # Errors
    ///
    /// Returns [`ApplyError::NonFinite`] when a non-finite element
    /// reaches a result boundary of the underlying SRC sweep, or when an
    /// elementwise-finite panel's column norm overflow degenerates that
    /// sweep's QR factorization; `self` is left unmodified in either
    /// case. See [`ApplyError::NonFinite`] for the exact contract.
    pub fn round_successive_randomized<T, B>(
        &mut self,
        backend: &B,
        src: SuccessiveRandomizedParams,
    ) -> Result<(), ApplyError>
    where
        T: Scalar,
        Mps<St, L>: MpsOps<T, Storage = St, Layout = L>,
        B: OpsFor<St>,
    {
        <Self as MpsOps<T>>::round_successive_randomized_k(backend, self, src)
    }

    /// Compute the norm ‖ψ‖.
    pub fn norm<T, B>(&self, backend: &B) -> T::Real
    where
        T: Scalar,
        Mps<St, L>: MpsOps<T, Storage = St, Layout = L>,
        B: OpsFor<St>,
    {
        <Self as MpsOps<T>>::norm_k(backend, self)
    }
}
