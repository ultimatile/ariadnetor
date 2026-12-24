//! The transpose pool built by `NativeBackend::init_transpose_pool`.
//!
//! The file holds one test, so that it runs in a process of its own: the
//! transpose pool and the global Rayon pool can each be set only once per
//! process.

use std::num::NonZeroUsize;

use ariadnetor_core::backend::{
    BackendError, ComputeBackend, ExecPolicy, MemoryOrder, TransposeDescriptor,
};
use ariadnetor_native::NativeBackend;

/// A transpose that found no pool would start the global Rayon pool to read its
/// width, and `build_global` would fail.
#[test]
fn a_transpose_after_the_init_leaves_the_global_rayon_pool_unstarted() {
    let threads = NonZeroUsize::new(2).unwrap();
    NativeBackend::init_transpose_pool(threads).unwrap();

    // More than one worker, so that `Parallel(0)` asks for the pool.
    let app = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let mut output = [0.0; 6];
    let desc = TransposeDescriptor {
        input: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        output: &mut output,
        shape: &[2, 3],
        perm: &[1, 0],
        order: MemoryOrder::ColumnMajor,
        conj: false,
        policy: ExecPolicy::Parallel(0),
    };
    app.install(|| NativeBackend::new().transpose(desc))
        .unwrap();
    assert_eq!(output, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);

    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("nothing has started the global Rayon pool");

    let again = NativeBackend::init_transpose_pool(threads);
    assert!(
        matches!(&again, Err(BackendError::ExecutionFailed(message)) if message.contains("already decided")),
        "{again:?}"
    );
}
