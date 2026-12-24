//! In-crate white-box unit tests for `dmrg_2site_step_block_sparse`, the
//! BlockSparse / U(1) per-step primitive. They drive it directly to
//! assert on per-step outputs — eigenvalue, canonical form, flux
//! propagation, and error variants — and check the matvec of the
//! effective Hamiltonian it solves against a Dense reference.
//!
//! Unless a test builds its own, the chains carry the XY hopping
//! interaction `H = J (S+_a S-_{a+1} + S-_a S+_{a+1})` and come from
//! `crate::test_fixtures::fixtures`.

mod errors;
mod matvec;
