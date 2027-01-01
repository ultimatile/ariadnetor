//! Matrix Product State (MPS) and Matrix Product Operator (MPO) crate.
//!
//! Builds on [`ariadnetor_tensor`] for tensor storage and [`ariadnetor_linalg`]
//! for linear algebra. Consumed by `ariadnetor_algorithms`.
//!
//! # Index convention
//!
//! - **MPS**: `(χ_L, d, χ_R)` — left-bond, physical, right-bond
//! - **MPO**: `(χ_L, d_ket, d_bra, χ_R)` — left-bond, ket, bra, right-bond

#![deny(missing_docs)]

mod absorb;
mod apply;
mod canonicalize;
mod chain;
mod compress;
mod dispatch;
mod env;
mod env_block_sparse;
mod gate;
mod identity;
mod inner;
mod linear_combine;
mod power_of_two;
mod product;
mod serialize;
mod site_ops;
mod truncate;
mod types;

// Sealed chain-keyed dispatch trait — enables generic algorithms over the
// Dense / BlockSparse `Mps` chains. Sealed (not downstream-implementable).
pub use dispatch::MpsOps;

// Multi-arg free functions (dispatch via the MpsOps trait). The other
// operations are inherent methods on `Mps` and `Mpo` rather than free functions.
pub use dispatch::{apply, apply_sum_successive_randomized, apply_with_method, braket, inner};

// Dense-only free function; does not go through the MpsOps trait.
pub use inner::braket_each_site;

pub use gate::GateCenter;

// Sealed trait that selects the flavor of `Mpo::identity` by its argument.
pub use identity::IdentityLeg;

// Three-layer ⟨bra|W|ket⟩ environment primitive (Dense / BlockSparse),
// consumed by DMRG (bra = ket) and, later, variational fitting (distinct
// bra / ket). Its dispatch trait is sealed (not downstream-implementable).
pub use env::{BraketEnvError, BraketEnvOps, BraketEnvs};

pub use chain::TensorChain;
pub use compress::CompressError;
// MPS serialization primitive: lossless, deterministic save/load for restart.
pub use serialize::{
    MpsCodec, MpsIoError, MpsManifest, OrderTag, SiteMeta, load_mps, load_mps_from_path, save_mps,
    save_mps_to_path,
};
pub use site_ops::{Qubit, SiteOps, SpinHalf};
pub use types::{
    ApplyError, ApplyMethod, CanonicalForm, Mpo, Mps, SuccessiveRandomizedParams, SumTerm,
    SvdAbsorb, TruncResult, TruncateParams, VariationalInit,
};

// Re-export the truncation parameters for convenience
pub use ariadnetor_linalg::{TruncErrTarget, TruncSvdParams};
