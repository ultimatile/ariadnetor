//! Krylov-subspace eigensolvers for the smallest eigenvalue and
//! corresponding eigenvector of a Hermitian linear operator, the problem
//! DMRG's local effective Hamiltonian poses.
//!
//! - [`lanczos_smallest`] runs the Lanczos iteration with full
//!   reorthogonalization.
//! - `arpack_smallest`, behind the `arpack` feature, delegates the
//!   iteration to ARPACK-NG.
//!
//! The operator is supplied through the [`LinearOp`] trait, which is the
//! only contract callers need to implement.

mod kernels;
mod lanczos;
mod linear_op;

#[cfg(feature = "arpack")]
mod arpack;

pub use lanczos::{LanczosError, LanczosParams, LanczosResult, lanczos_smallest};
pub use linear_op::LinearOp;

#[cfg(feature = "arpack")]
pub use arpack::{ArpackError, ArpackParams, ArpackResult, ArpackScalar, arpack_smallest};
