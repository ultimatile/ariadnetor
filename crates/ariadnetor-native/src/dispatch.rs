//! Dispatch of an op to its per-scalar kernel, and the thread a faer kernel
//! runs on.
//!
//! faer may split a parallel op many times. Off a Rayon worker, each split enters
//! the global Rayon pool from outside and the caller sleeps until it is done.
//! [`run_or_hand_over`] can hand the whole op to the pool as one job instead, so
//! that every split starts from a worker, which is cheaper.

use std::sync::{Mutex, TryLockError};

use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{BackendError, ExecPolicy, OpDesc, ScalarKernels};
use num_complex::Complex;

use crate::{eig, eigh, gemm, lq, qr, solve, svd, transpose, tridiag_eigh};

/// The smallest size [`run_or_hand_over`] hands over.
///
/// This is the smallest threshold that the built-in tables of
/// [`ThresholdTable`](crate::ThresholdTable) give a decomposition or a solve, so
/// with them the automatic policy runs no smaller one in parallel. Of the
/// smaller ones that a caller runs in parallel itself, faer splits some and not
/// others. Handing over one that it does not split takes time and gains
/// nothing, so all of them stay on the calling thread. faer may also leave a
/// larger op with one very long extent unsplit. Such an op is handed over all
/// the same, since faer does not tell in advance what it will split.
const MIN_JOB_SIZE: usize = 256;

/// Held by a caller off the Rayon workers while its op runs as one job.
static JOB_TURN: Mutex<()> = Mutex::new(());

/// The size of a GEMM with an `m` by `n` result and inner extent `k`: the cube
/// root of `m * n * k`, computed in floating point and truncated.
pub(crate) fn gemm_size(m: usize, n: usize, k: usize) -> usize {
    (m as f64 * n as f64 * k as f64).cbrt() as usize
}

/// The size of an SVD, a QR or an LQ of an `m` by `n` matrix: that of a GEMM with
/// the same `m` and `n` and the inner extent `min(m, n)`.
pub(crate) fn decomposition_size(m: usize, n: usize) -> usize {
    gemm_size(m, n, m.min(n))
}

/// Run `op` with the kernels of this backend.
pub(crate) fn dispatch<T: Scalar>(op: OpDesc<'_, T>) -> Result<(), BackendError> {
    run_op(&NativeKernels, &JOB_TURN, op)
}

/// Run `op` with the kernel for its scalar type, a decomposition or a solve
/// through [`run_or_hand_over`]. Its size is the key its `par_for_*` method
/// compares with the threshold, and `n` for the tridiagonal EIGH.
///
/// A GEMM enters the pool far less often than those, so handing it over gains
/// little. It can also cost memory: on x86-64 with AVX2, faer keeps a packing
/// buffer of twice the size of the L3 cache for each thread that calls its GEMM,
/// and every worker that took such a job would get one. The other ops call GEMMs
/// on the workers anyway.
fn run_op<K: ScalarKernels + Sync, T: Scalar>(
    kernels: &K,
    turn: &Mutex<()>,
    op: OpDesc<'_, T>,
) -> Result<(), BackendError> {
    let (policy, size) = match &op {
        OpDesc::Svd(d) => (d.policy, decomposition_size(d.m, d.n)),
        OpDesc::Qr(d) => (d.policy, decomposition_size(d.m, d.n)),
        OpDesc::Lq(d) => (d.policy, decomposition_size(d.m, d.n)),
        OpDesc::Eigh(d) => (d.policy, d.n),
        OpDesc::TridiagEigh(d) => (d.policy, d.n),
        OpDesc::Eig(d) => (d.policy, d.n),
        OpDesc::Solve(d) => (d.policy, d.n),
        OpDesc::Gemm(_) | OpDesc::Transpose(_) => return T::dispatch_op(kernels, op),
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
/// picks up other jobs of its pool. If every op were such a job, whole ops
/// would nest on the stack of a worker, and the outer one would wait for the
/// inner.
fn run_or_hand_over<R: Send>(
    turn: &Mutex<()>,
    policy: ExecPolicy,
    size: usize,
    kernel: impl FnOnce() -> R + Send,
) -> R {
    if size < MIN_JOB_SIZE || rayon::current_thread_index().is_some() || is_serial(policy) {
        return kernel();
    }
    // The guard lives until the end of the match, so the turn is held while
    // `kernel` runs. The lock guards no data, so one poisoned by a panicking
    // kernel is as good as free.
    match turn.try_lock() {
        Err(TryLockError::WouldBlock) => kernel(),
        Ok(_) | Err(TryLockError::Poisoned(_)) => rayon::scope(|_| kernel()),
    }
}

/// Whether `policy` allows one thread. `Parallel(0)` takes the width of the
/// global Rayon pool off the Rayon workers; reading it starts that pool.
fn is_serial(policy: ExecPolicy) -> bool {
    match policy {
        ExecPolicy::Sequential | ExecPolicy::Parallel(1) => true,
        ExecPolicy::Parallel(0) => rayon::current_num_threads() == 1,
        ExecPolicy::Parallel(_) => false,
    }
}

/// Shared rejection for complex `tridiag_eigh` instantiations: a general
/// complex symmetric tridiagonal matrix is not Hermitian, so no complex
/// kernel exists — reject instead of silently reinterpreting the data.
/// One definition keeps the c64/c32 dispatch arms' error text identical.
fn tridiag_eigh_complex_unsupported() -> Result<(), BackendError> {
    Err(BackendError::NotSupported(
        "tridiag_eigh: requires a real scalar type".into(),
    ))
}

/// faer / transpose kernel set the call-site dispatcher routes to.
///
/// `DispatchScalar::dispatch_op` resolves a generic `OpDesc<'_, T>` to one of
/// these four methods, where the scalar is concrete; each method then matches the op
/// and calls the corresponding monomorphic kernel directly. This is what lets
/// the generic `ComputeBackend` methods reach the per-type kernels without an
/// `unsafe` `Descriptor<T>` -> `Descriptor<concrete>` reinterpretation.
struct NativeKernels;

impl ScalarKernels for NativeKernels {
    fn run_f64(&self, op: OpDesc<'_, f64>) -> Result<(), BackendError> {
        match op {
            OpDesc::Gemm(d) => gemm::gemm_f64(d),
            OpDesc::Svd(d) => svd::svd_f64(d),
            OpDesc::Qr(d) => qr::qr_f64(d),
            OpDesc::Lq(d) => lq::lq_f64(d),
            OpDesc::Eigh(d) => eigh::eigh_f64(d),
            OpDesc::TridiagEigh(d) => tridiag_eigh::tridiag_eigh_f64(d),
            OpDesc::Eig(d) => eig::eig_f64(d),
            OpDesc::Solve(d) => solve::solve_f64(d),
            OpDesc::Transpose(d) => transpose::transpose_f64(d),
        }
    }

    fn run_f32(&self, op: OpDesc<'_, f32>) -> Result<(), BackendError> {
        match op {
            OpDesc::Gemm(d) => gemm::gemm_f32(d),
            OpDesc::Svd(d) => svd::svd_f32(d),
            OpDesc::Qr(d) => qr::qr_f32(d),
            OpDesc::Lq(d) => lq::lq_f32(d),
            OpDesc::Eigh(d) => eigh::eigh_f32(d),
            OpDesc::TridiagEigh(d) => tridiag_eigh::tridiag_eigh_f32(d),
            OpDesc::Eig(d) => eig::eig_f32(d),
            OpDesc::Solve(d) => solve::solve_f32(d),
            OpDesc::Transpose(d) => transpose::transpose_f32(d),
        }
    }

    fn run_c64(&self, op: OpDesc<'_, Complex<f64>>) -> Result<(), BackendError> {
        match op {
            OpDesc::Gemm(d) => gemm::gemm_c64(d),
            OpDesc::Svd(d) => svd::svd_c64(d),
            OpDesc::Qr(d) => qr::qr_c64(d),
            OpDesc::Lq(d) => lq::lq_c64(d),
            OpDesc::Eigh(d) => eigh::eigh_c64(d),
            OpDesc::TridiagEigh(_) => tridiag_eigh_complex_unsupported(),
            OpDesc::Eig(d) => eig::eig_c64(d),
            OpDesc::Solve(d) => solve::solve_c64(d),
            OpDesc::Transpose(d) => transpose::transpose_c64(d),
        }
    }

    fn run_c32(&self, op: OpDesc<'_, Complex<f32>>) -> Result<(), BackendError> {
        match op {
            OpDesc::Gemm(d) => gemm::gemm_c32(d),
            OpDesc::Svd(d) => svd::svd_c32(d),
            OpDesc::Qr(d) => qr::qr_c32(d),
            OpDesc::Lq(d) => lq::lq_c32(d),
            OpDesc::Eigh(d) => eigh::eigh_c32(d),
            OpDesc::TridiagEigh(_) => tridiag_eigh_complex_unsupported(),
            OpDesc::Eig(d) => eig::eig_c32(d),
            OpDesc::Solve(d) => solve::solve_c32(d),
            OpDesc::Transpose(d) => transpose::transpose_c32(d),
        }
    }
}

#[cfg(test)]
mod tests;
