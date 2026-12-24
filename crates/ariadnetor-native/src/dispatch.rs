//! Dispatch of an op to its per-scalar kernel, and the thread a faer kernel
//! runs on.
//!
//! faer splits a parallel op many times. Off a Rayon worker, each split enters
//! the global Rayon pool from outside and the caller sleeps until it is done.
//! [`run_or_hand_over`] can hand the whole op to the pool as one job instead, so
//! that every split starts from a worker, which is cheaper.

use std::sync::{Mutex, TryLockError};

use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{BackendError, ExecPolicy, OpDesc, ScalarKernels};

/// The smallest size [`run_or_hand_over`] hands over.
///
/// Handing an op over costs tens of microseconds, more than a small op takes.
/// The thresholds of the faer ops in [`ThresholdTable`](crate::ThresholdTable)
/// lie above it.
const MIN_JOB_SIZE: usize = 128;

/// Held by a caller off the Rayon workers while its op runs as one job.
pub(crate) static JOB_TURN: Mutex<()> = Mutex::new(());

/// The size of an op whose work grows as `a * b * c`: the edge of the cube with
/// that volume, rounded down.
pub(crate) fn work_size(a: usize, b: usize, c: usize) -> usize {
    (a as f64 * b as f64 * c as f64).cbrt() as usize
}

/// Run `op` with the kernel for its scalar type, a faer op through
/// [`run_or_hand_over`]. The size of a faer op is the key its `par_for_*` method
/// compares with the threshold, and `n` for the tridiagonal one.
pub(crate) fn run_op<K: ScalarKernels + Sync, T: Scalar>(
    kernels: &K,
    turn: &Mutex<()>,
    op: OpDesc<'_, T>,
) -> Result<(), BackendError> {
    let (policy, size) = match &op {
        OpDesc::Gemm(d) => (d.policy, work_size(d.m, d.n, d.k)),
        OpDesc::Svd(d) => (d.policy, work_size(d.m, d.n, d.m.min(d.n))),
        OpDesc::Qr(d) => (d.policy, work_size(d.m, d.n, d.m.min(d.n))),
        OpDesc::Lq(d) => (d.policy, work_size(d.m, d.n, d.m.min(d.n))),
        OpDesc::Eigh(d) => (d.policy, d.n),
        OpDesc::TridiagEigh(d) => (d.policy, d.n),
        OpDesc::Eig(d) => (d.policy, d.n),
        OpDesc::Solve(d) => (d.policy, d.n),
        OpDesc::Transpose(_) => return T::dispatch_op(kernels, op),
    };
    run_or_hand_over(turn, policy, size, || T::dispatch_op(kernels, op))
}

/// Run `kernel`, a faer op of `size` under `policy`, as one job on the global
/// Rayon pool if that can pay, and on the calling thread otherwise.
///
/// It stays on the calling thread when the policy allows one thread, when
/// `size` is below [`MIN_JOB_SIZE`], when the caller is a Rayon worker, where
/// splits are cheap already, and when another caller holds `turn`.
///
/// One op at a time is handed over because a worker that waits for a split
/// picks up other jobs of its pool. If every op were one, whole ops would nest
/// on the stack of such a worker, and the outer one would wait for the inner.
fn run_or_hand_over<R: Send>(
    turn: &Mutex<()>,
    policy: ExecPolicy,
    size: usize,
    kernel: impl FnOnce() -> R + Send,
) -> R {
    if matches!(policy, ExecPolicy::Sequential | ExecPolicy::Parallel(1))
        || size < MIN_JOB_SIZE
        || rayon::current_thread_index().is_some()
    {
        return kernel();
    }
    // Bound to a name so that the turn is held until `kernel` returns. The lock
    // guards no data, so one poisoned by a panicking kernel is as good as free.
    let turn = turn.try_lock();
    match turn {
        Err(TryLockError::WouldBlock) => kernel(),
        Ok(_) | Err(TryLockError::Poisoned(_)) => rayon::scope(|_| kernel()),
    }
}

#[cfg(test)]
mod tests;
