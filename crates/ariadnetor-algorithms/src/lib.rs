//! Tensor-network algorithms: DMRG with the Krylov solvers it relies on,
//! the conjugate-gradient solver dynamical DMRG's correction vector needs,
//! and TEBD time evolution.
//!
//! Builds on [`ariadnetor_tensor`] for tensor operations and [`ariadnetor_mps`] for
//! MPS / MPO data structures.

#![deny(missing_docs)]

pub mod dmrg;
pub mod krylov;
pub mod tebd;
mod trunc_params;

#[cfg(any(test, feature = "test-fixtures"))]
pub mod test_fixtures;
