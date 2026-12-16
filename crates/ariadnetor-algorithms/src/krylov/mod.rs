//! Krylov-subspace solvers for a Hermitian linear operator: the
//! smallest eigenpair, the problem DMRG's local effective Hamiltonian
//! poses, and a positive-definite linear system, the problem dynamical
//! DMRG's correction vector poses.
//!
//! - [`lanczos_smallest`] runs the Lanczos iteration with full
//!   reorthogonalization.
//! - `arpack_smallest`, behind the `arpack` feature, delegates the
//!   iteration to ARPACK-NG.
//! - [`conjugate_gradient`] solves `A x = b` for a positive-definite `A`.
//!
//! The operator is supplied through the [`LinearOp`] trait, which is the
//! only contract callers need to implement.

mod cg;
mod kernels;
mod lanczos;
mod linear_op;

#[cfg(feature = "arpack")]
mod arpack;

pub use cg::{CgError, CgParams, CgResult, conjugate_gradient};
pub use lanczos::{LanczosError, LanczosParams, LanczosResult, lanczos_smallest};
pub use linear_op::LinearOp;

#[cfg(feature = "arpack")]
pub use arpack::{ArpackError, ArpackParams, ArpackResult, ArpackScalar, arpack_smallest};
