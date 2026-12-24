//! Tests of the effective Hamiltonian constructors and matvecs.
//!
//! Both chains have four sites and the block under test sits at sites 1
//! and 2, so that both environments are contractions rather than
//! boundaries and the `site` an error reports is not 0.

mod block_sparse;
mod dense;

/// Left site of the block under test.
const SITE: usize = 1;
