//! faer ops that leave the global Rayon pool unstarted.
//!
//! The file holds one test, so that it runs in a process of its own: the
//! global Rayon pool can be started only once per process.

mod common;

use std::thread;

use ariadnetor_core::backend::ExecPolicy;
use common::run_faer_ops;

/// `Parallel(0)` is not among the policies: it takes the width of the global
/// pool, and reading the width starts the pool.
#[test]
fn serial_and_unsplit_faer_ops_leave_the_global_rayon_pool_unstarted() {
    thread::scope(|s| {
        s.spawn(|| run_faer_ops(256, ExecPolicy::Sequential));
        s.spawn(|| run_faer_ops(256, ExecPolicy::Parallel(1)));
        s.spawn(|| run_faer_ops(8, ExecPolicy::Parallel(2)));
    });
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("nothing has started the global Rayon pool");
}
