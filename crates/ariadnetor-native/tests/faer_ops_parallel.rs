//! Results of parallel faer ops called off the Rayon workers.

mod common;

use ariadnetor_core::backend::ExecPolicy;
use common::run_faer_ops;

/// On a Rayon worker an op runs on the calling thread, so the two calls differ
/// in how the op reaches the pool.
#[test]
fn parallel_faer_ops_give_the_same_bits_on_and_off_a_rayon_worker() {
    let policy = ExecPolicy::Parallel(2);
    let off = run_faer_ops(128, policy);
    let on = rayon::scope(|_| run_faer_ops(128, policy));
    assert_eq!(off.len(), 8);
    for ((name, off), (_, on)) in off.iter().zip(&on) {
        assert!(off.iter().any(|&bits| bits != 0), "{name} wrote nothing");
        assert!(off == on, "{name} differs");
    }
}
