//! In-crate white-box unit tests for `dmrg_2site_step`, the Dense
//! per-step primitive, and the effective Hamiltonian it solves. They
//! drive the step directly to assert on per-step outputs (eigenvalue, SVD
//! split, error variants), and check that the effective Hamiltonian of a
//! Hermitian MPO is Hermitian and linear.

mod error_paths;
mod predicate_coverage;
mod step;

#[cfg(feature = "arpack")]
mod arpack;
