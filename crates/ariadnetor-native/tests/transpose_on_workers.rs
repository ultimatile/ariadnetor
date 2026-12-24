//! Parallel transposes called from the items of an outer `par_iter`.
//!
//! The file holds one test, so that it runs in a process of its own: it fixes
//! the width of the global Rayon pool, which can be set only once per process
//! and which the backend's transpose pool takes on first use.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{ComputeBackend, ExecPolicy, MemoryOrder, TransposeDescriptor};
use ariadnetor_native::NativeBackend;
use num_complex::Complex;
use rayon::prelude::*;
use strided_perm::{Exec, Pool, copy_ns_per_element};

const WIDTH: usize = 4;
const ITEMS: usize = 64;
const SHAPE: [usize; 3] = [64, 48, 512];
const PERM: [usize; 3] = [2, 0, 1];
const LEN: usize = SHAPE[0] * SHAPE[1] * SHAPE[2];

thread_local! {
    /// How many items are in progress on this thread's stack.
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[test]
fn transposes_from_a_par_iter_do_not_nest_on_a_workers_stack() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(WIDTH)
        .build_global()
        .unwrap();
    assert!(
        copy_width() > 1,
        "strided-perm keeps the copy serial, so no item would reach the pool"
    );

    let real: Vec<f64> = (0..LEN).map(|i| i as f64).collect();
    check(&real, false);
    let complex: Vec<Complex<f64>> = real.iter().map(|&x| Complex::new(x, x + 0.5)).collect();
    check(&complex, true);
}

/// The width strided-perm runs a `LEN`-element copy at on a `WIDTH`-thread
/// pool, for a caller outside that pool.
fn copy_width() -> usize {
    let pool = Pool::builder().threads(WIDTH).build().unwrap();
    let estimate = Duration::from_secs_f64(LEN as f64 * copy_ns_per_element() * 1e-9);
    let exec = Exec::new(&pool, WIDTH).unwrap();
    exec.width_for(estimate, 1).get()
}

/// Transpose `input` from every item. Each output must equal the serial one,
/// and no item may start on a stack where another is still in progress.
fn check<T: Scalar + PartialEq>(input: &[T], conj: bool) {
    let serial = transpose(input, conj, ExecPolicy::Sequential);
    let finished = AtomicUsize::new(0);
    let deepest = AtomicUsize::new(0);
    (0..ITEMS).into_par_iter().with_max_len(1).for_each(|_| {
        let depth = DEPTH.get() + 1;
        DEPTH.set(depth);
        deepest.fetch_max(depth, Ordering::Relaxed);
        let output = transpose(input, conj, ExecPolicy::Parallel(0));
        DEPTH.set(depth - 1);
        assert!(output == serial, "output differs from the serial transpose");
        finished.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(finished.into_inner(), ITEMS);
    assert_eq!(deepest.into_inner(), 1);
}

fn transpose<T: Scalar>(input: &[T], conj: bool, policy: ExecPolicy) -> Vec<T> {
    let mut output = vec![T::zero(); input.len()];
    NativeBackend::new()
        .transpose(TransposeDescriptor {
            input,
            output: &mut output,
            shape: &SHAPE,
            perm: &PERM,
            order: MemoryOrder::ColumnMajor,
            conj,
            policy,
        })
        .unwrap();
    output
}
