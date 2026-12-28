//! Tensor-network algorithms: DMRG, the correction vectors of dynamical
//! DMRG, the Krylov solvers for their local problems, and TEBD time
//! evolution.
//!
//! Builds on [`ariadnetor_tensor`] for tensor operations and [`ariadnetor_mps`] for
//! MPS / MPO data structures.

#![deny(missing_docs)]

pub mod correction_vector;
pub mod dmrg;
pub mod krylov;
pub mod tebd;
mod trunc_params;
mod two_site_heff;

#[cfg(any(test, feature = "test-fixtures"))]
pub mod test_fixtures;
