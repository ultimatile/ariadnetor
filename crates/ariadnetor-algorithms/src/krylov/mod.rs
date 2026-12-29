//! Krylov-subspace solvers for Hermitian linear operators.
//!
//! Two eigensolvers find the smallest eigenvalue and corresponding
//! eigenvector, the problem DMRG's local effective Hamiltonian poses:
//!
//! - [`lanczos_smallest`] runs the Lanczos iteration with full
//!   reorthogonalization.
//! - `arpack_smallest`, behind the `arpack` feature, delegates the
//!   iteration to ARPACK-NG.
//!
//! [`conjugate_gradient`] solves a linear system whose operator is also
//! positive definite, the problem the correction vector of dynamical DMRG
//! poses in its real form `((H − z)² + η²) X = b`.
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
pub(crate) use kernels::sub_real_axpy;
pub use lanczos::{LanczosError, LanczosParams, LanczosResult, lanczos_smallest};
pub use linear_op::LinearOp;

#[cfg(feature = "arpack")]
pub use arpack::{ArpackError, ArpackParams, ArpackResult, ArpackScalar, arpack_smallest};
