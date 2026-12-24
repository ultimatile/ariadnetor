//! faer ops with a global Rayon pool of one thread.
//!
//! The file holds one test, so that it runs in a process of its own: the width
//! of the global Rayon pool can be set only once per process.

mod common;

use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use ariadnetor_core::backend::ExecPolicy;
use common::run_faer_ops;

/// faer does not split an op over one thread, so the op needs no worker. It has
/// to finish while the only one is busy with a job that waits for it.
#[test]
fn faer_ops_finish_while_the_only_worker_waits_for_them() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .unwrap();
    let (started, on_start) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    rayon::spawn(move || {
        started.send(()).unwrap();
        // An error means that the test is over.
        let _ = released.recv();
    });
    on_start.recv().unwrap();

    let (done, on_done) = mpsc::channel();
    thread::spawn(move || {
        run_faer_ops(256, ExecPolicy::Parallel(0));
        done.send(()).unwrap();
    });
    on_done
        .recv_timeout(Duration::from_secs(60))
        .expect("the ops wait for the busy worker");
    drop(release);
}
