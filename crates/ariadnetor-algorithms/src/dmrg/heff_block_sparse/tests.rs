//! In-crate white-box unit tests for the BlockSparse / U(1) `heff`
//! per-step primitives (`EffectiveHamiltonian2SiteBlockSparse`,
//! `dmrg_2site_step_block_sparse`). They construct the operator and
//! drive the per-step entry point directly to assert on per-step
//! outputs — matvec vs a Dense oracle, eigenvalue, canonical form,
//! flux propagation, and error variants — so they live next to the
//! crate-internal code they exercise.
//!
//! Fixtures use the XY hopping interaction
//! `H = J (S+_a S-_{a+1} + S-_a S+_{a+1})`. The chain builders
//! (`make_n2_*` / `make_n3_*`) come from `crate::test_fixtures::fixtures`
//! and return `ariadnetor_mps` types; the environments are built
//! in-test via `BraketEnvs::build`, which `n2_f64_chain` below does
//! for the n=2 f64 chain.

use crate::test_fixtures::fixtures;
use ariadnetor_mps::{BraketEnvs, Mpo, Mps};
use ariadnetor_tensor::{BlockSparseLayout, BlockSparseStorage, U1Sector};

mod errors;
mod matvec;

type F64Storage = BlockSparseStorage<f64>;
type U1Layout = BlockSparseLayout<U1Sector>;

/// The two-site U(1) f64 chain (`make_n2_mps_f64`, `make_n2_mpo_f64(1.5)`)
/// with its environments built.
fn n2_f64_chain() -> (
    Mps<F64Storage, U1Layout>,
    Mpo<F64Storage, U1Layout>,
    BraketEnvs<F64Storage, U1Layout>,
) {
    let mps = fixtures::make_n2_mps_f64();
    let mpo = fixtures::make_n2_mpo_f64(1.5);
    let envs = BraketEnvs::build(&mps, &mpo, &mps).expect("envs build");
    (mps, mpo, envs)
}
