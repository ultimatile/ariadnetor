//! In-crate white-box unit tests for `dmrg_2site_step`, the Dense
//! per-step primitive. They drive it directly to assert on per-step
//! outputs (eigenvalue, SVD split, error variants), and build the
//! effective Hamiltonian it solves for a dense reference.

mod error_paths;
mod predicate_coverage;
mod step;

#[cfg(feature = "arpack")]
mod arpack;
