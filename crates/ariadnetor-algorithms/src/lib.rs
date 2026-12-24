//! Tensor-network algorithms: DMRG, the Krylov solvers for its local
//! problems, and TEBD time evolution.
//!
//! Builds on [`ariadnetor_tensor`] for tensor operations and [`ariadnetor_mps`] for
//! MPS / MPO data structures.

#![deny(missing_docs)]

pub mod dmrg;
pub mod krylov;
pub mod tebd;
mod trunc_params;
mod two_site_heff;

#[cfg(any(test, feature = "test-fixtures"))]
pub mod test_fixtures;
