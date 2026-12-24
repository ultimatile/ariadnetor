//! CPU compute backend for ariadnetor
//!
//! Provides [`NativeBackend`] implementing `ComputeBackend` via:
//! - **GEMM**: faer (f64, f32, `Complex<f64>`, `Complex<f32>`)
//! - **SVD/QR/LQ/EIGH**: faer (f64, f32, `Complex<f64>`, `Complex<f32>`)
//! - **Tridiagonal EIGH**: faer (f64, f32; the eigensystem of a real
//!   symmetric tridiagonal matrix is real, so complex scalars are rejected)
//! - **Transpose**: strided-perm (f64, f32, `Complex<f64>`, `Complex<f32>`),
//!   conjugating or not

#![deny(missing_docs)]

mod dispatch;
mod eig;
mod eigh;
mod gemm;
mod lq;
mod performance;
mod qr;
mod solve;
mod svd;
mod transpose;
mod tridiag_eigh;

#[cfg(test)]
mod test_util;

use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock};

use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{
    BackendError, ComputeBackend, DeviceType, EigDescriptor, EighDescriptor, ExecPolicy,
    GemmDescriptor, LqDescriptor, MemoryOrder, OpDesc, QrDescriptor, ScalarKernels,
    SolveDescriptor, SvdDescriptor, TransposeDescriptor, TridiagEighDescriptor,
};
use num_complex::Complex;

use dispatch::{JOB_TURN, run_op, work_size};

pub use performance::{PerformanceManager, ThresholdTable};

/// Map an [`ExecPolicy`] to faer's per-call parallelism selector.
///
/// `Parallel(0)` defers to faer's Rayon default (current thread pool size).
/// `Parallel(n)` for `n > 0` is an advisory thread-count hint passed to
/// `faer::Par::rayon(n)`; faer dispatches on the current Rayon pool (the
/// global one unless the caller installed another), so
/// `n` influences work partitioning rather than guaranteeing exactly
/// `n` OS threads.
pub(crate) fn to_faer_par(policy: ExecPolicy) -> faer::Par {
    match policy {
        ExecPolicy::Sequential => faer::Par::Seq,
        ExecPolicy::Parallel(0) => faer::Par::rayon(0),
        ExecPolicy::Parallel(n) => faer::Par::rayon(n),
    }
}

/// Native backend using faer for GEMM and the decompositions, and
/// strided-perm for transpose.
///
/// This is the sole owner of the faer and strided-perm dependencies in the
/// workspace.
/// Other crates access these capabilities through the `ComputeBackend` trait.
/// The faer ops split over the current Rayon pool (the global one unless the
/// caller installed another): `ExecPolicy::Parallel(0)` takes its width, and
/// `Parallel(n)` is a partitioning hint rather than a thread count.
/// Holds a `PerformanceManager` that drives the `par_for_*` dispatch
/// decisions for each op based on a hardware-aware threshold table.
///
/// # Threads of the faer ops
///
/// A faer op starts on the thread that calls it, with one exception: a parallel
/// op called off the Rayon workers may run as a whole on a worker of the global
/// Rayon pool while the calling thread waits. It then uses the stack of that
/// worker, whose size `rayon::ThreadPoolBuilder::stack_size` sets.
///
/// No job on the pool an op splits over may wait for the thread that called the
/// op. A worker that waits for a part of the op can pick such a job up, and then
/// neither of them finishes.
///
/// # Transpose pool
///
/// Transposes that strided-perm splits run on a dedicated pool, which is kept
/// for the life of the process. An application chooses its width, and the
/// thread that builds it, with [`init_transpose_pool`](Self::init_transpose_pool).
///
/// Without that call, the pool is as wide as the global Rayon pool. Any
/// transpose under `ExecPolicy::Parallel` may then build it, even one too small
/// to split or one inside a permutation or a contraction:
///
/// * This starts the global Rayon pool if nothing has yet, so configure that
///   pool first.
/// * On Linux, the threads started then inherit the CPU affinity of the thread
///   that made the transpose. If an application restricts its Rayon workers to
///   some cores, a transpose on such a worker can leave both pools on those
///   cores. Call `init_transpose_pool` to avoid this.
#[derive(Debug, Clone)]
pub struct NativeBackend {
    perf: PerformanceManager,
}

impl NativeBackend {
    /// Construct a `NativeBackend` with thresholds auto-detected from the
    /// current machine via `ThresholdTable::detect()`.
    pub fn new() -> Self {
        Self {
            perf: PerformanceManager::new(ThresholdTable::detect()),
        }
    }

    /// Construct a `NativeBackend` with a user-supplied `PerformanceManager`.
    ///
    /// Use this to override the auto-detected threshold table, e.g. to pin
    /// the laptop profile on a workstation for reproducible benchmarks.
    pub fn with_perf(perf: PerformanceManager) -> Self {
        Self { perf }
    }

    /// Borrow the `PerformanceManager` driving this backend's dispatch.
    pub fn perf(&self) -> &PerformanceManager {
        &self.perf
    }

    /// Get a shared singleton instance.
    ///
    /// All tensors using the default backend share this single Arc,
    /// avoiding per-tensor allocation.
    pub fn shared() -> Arc<NativeBackend> {
        static INSTANCE: OnceLock<Arc<NativeBackend>> = OnceLock::new();
        INSTANCE
            .get_or_init(|| Arc::new(NativeBackend::new()))
            .clone()
    }

    /// Build the transpose pool of this process, with `threads` threads.
    ///
    /// Call it once, before the first transpose under `ExecPolicy::Parallel`;
    /// [`NativeBackend`] describes what happens without it. All
    /// `NativeBackend` values share the pool. The call does not start the
    /// global Rayon pool, and leaves the threads faer uses as they are.
    ///
    /// On Linux the threads of the pool inherit the CPU affinity of the calling
    /// thread, so call it from a thread that may run on every core the pool
    /// should use.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::ExecutionFailed`] when an earlier call or a
    /// parallel transpose has already decided the pool, and when the threads
    /// cannot be started. After the latter the pool is still undecided, so the
    /// call can be repeated.
    pub fn init_transpose_pool(threads: NonZeroUsize) -> Result<(), BackendError> {
        transpose::init_pool(&transpose::POOL, threads)
    }
}

impl Default for NativeBackend {
    fn default() -> Self {
        Self::new()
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

/// Run `op` with the kernels of this backend.
fn dispatch_native<T: Scalar>(op: OpDesc<'_, T>) -> Result<(), BackendError> {
    run_op(&NativeKernels, &JOB_TURN, op)
}

/// faer-backed decomposition / solve kernels accept column-major slices only.
/// Reject any other order at the dispatcher boundary so per-type kernels
/// never see a layout they cannot interpret.
fn require_column_major(op: &str, order: MemoryOrder) -> Result<(), BackendError> {
    if order != MemoryOrder::ColumnMajor {
        return Err(BackendError::InvalidArgument(format!(
            "NativeBackend::{op} supports ColumnMajor only, got {order:?}"
        )));
    }
    Ok(())
}

impl ComputeBackend for NativeBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn preferred_order(&self) -> MemoryOrder {
        MemoryOrder::ColumnMajor
    }

    /// GEMM: C = alpha * A * B + beta * C
    ///
    /// Dispatches to faer for f64/f32/`Complex<f64>`/`Complex<f32>`.
    fn gemm<T: Scalar>(&self, desc: GemmDescriptor<'_, T>) -> Result<(), BackendError> {
        dispatch_native(OpDesc::Gemm(desc))
    }

    /// Transpose tensor axes according to permutation.
    ///
    /// Copies through strided-perm, conjugating each element of a complex
    /// type when `conj` is set. Under `ExecPolicy::Parallel(n)` strided-perm
    /// may split the copy over at most `n` threads of the transpose pool that
    /// [`NativeBackend`] describes; a copy it does not split runs on the
    /// calling thread. For `n == 0` the limit is the width of the caller's
    /// Rayon pool on a Rayon worker, and the width of the transpose pool
    /// elsewhere. The limit holds for each call, not for concurrent calls
    /// together.
    ///
    /// Calls made on Rayon workers use the transpose pool one at a time: while
    /// one does, the others copy on their calling threads. The worker whose
    /// copy is on the pool blocks until it is done and runs no other job of its
    /// own pool meanwhile.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgument`] when `perm` is not a
    /// permutation of `0..shape.len()`, when the element count of `shape`
    /// overflows `usize`, or when `input` or `output` does not hold exactly
    /// that many elements; nothing is written in that case. Returns
    /// [`BackendError::ExecutionFailed`] when strided-view or strided-perm
    /// rejects the copy.
    fn transpose<T: Scalar>(&self, desc: TransposeDescriptor<'_, T>) -> Result<(), BackendError> {
        if transpose::validate(&desc)? == 0 {
            return Ok(());
        }
        dispatch_native(OpDesc::Transpose(desc))
    }

    /// Thin SVD via faer: A = U * diag(S) * Vt
    ///
    /// Dispatches to faer for f64/f32/`Complex<f64>`/`Complex<f32>`.
    /// For complex types, Vt stores V^H (conjugate transpose).
    /// faer's SVD is column-major only; descriptors with any other
    /// order are rejected with `BackendError::InvalidArgument`.
    fn svd<T: Scalar>(&self, desc: SvdDescriptor<'_, T>) -> Result<(), BackendError> {
        require_column_major("svd", desc.order)?;
        dispatch_native(OpDesc::Svd(desc))
    }

    /// Thin QR via faer: A = Q * R
    ///
    /// Dispatches to faer for f64/f32/`Complex<f64>`/`Complex<f32>`.
    /// faer's QR is column-major only; descriptors with any other
    /// order are rejected with `BackendError::InvalidArgument`.
    fn qr<T: Scalar>(&self, desc: QrDescriptor<'_, T>) -> Result<(), BackendError> {
        require_column_major("qr", desc.order)?;
        dispatch_native(OpDesc::Qr(desc))
    }

    /// Thin LQ via faer: A = L * Q
    ///
    /// Internally computes QR of A^H (adjoint), then takes conjugate transposes.
    /// Dispatches to faer for f64/f32/`Complex<f64>`/`Complex<f32>`.
    /// faer's QR (and hence this LQ) is column-major only; descriptors
    /// with any other order are rejected with `BackendError::InvalidArgument`.
    fn lq<T: Scalar>(&self, desc: LqDescriptor<'_, T>) -> Result<(), BackendError> {
        require_column_major("lq", desc.order)?;
        dispatch_native(OpDesc::Lq(desc))
    }

    /// Self-adjoint eigenvalue decomposition via faer
    ///
    /// Dispatches to faer for f64/f32/`Complex<f64>`/`Complex<f32>`.
    /// faer's eigendecomposition is column-major only; descriptors with
    /// any other order are rejected with `BackendError::InvalidArgument`.
    fn eigh<T: Scalar>(&self, desc: EighDescriptor<'_, T>) -> Result<(), BackendError> {
        require_column_major("eigh", desc.order)?;
        dispatch_native(OpDesc::Eigh(desc))
    }

    /// Real symmetric tridiagonal eigenvalue decomposition via faer
    ///
    /// Dispatches to faer for f64/f32; complex scalars are rejected
    /// with `BackendError::NotSupported` (a general complex symmetric
    /// tridiagonal matrix is not Hermitian, so no complex kernel
    /// exists). The eigenvector output is column-major only;
    /// descriptors with any other order are rejected with
    /// `BackendError::InvalidArgument`.
    fn tridiag_eigh<T: Scalar>(
        &self,
        desc: TridiagEighDescriptor<'_, T>,
    ) -> Result<(), BackendError> {
        require_column_major("tridiag_eigh", desc.order)?;
        dispatch_native(OpDesc::TridiagEigh(desc))
    }

    /// General eigenvalue decomposition via faer
    ///
    /// Dispatches to faer for f64/f32/`Complex<f64>`/`Complex<f32>`.
    /// faer's eigendecomposition is column-major only; descriptors with
    /// any other order are rejected with `BackendError::InvalidArgument`.
    fn eig<T: Scalar>(&self, desc: EigDescriptor<'_, T>) -> Result<(), BackendError> {
        require_column_major("eig", desc.order)?;
        dispatch_native(OpDesc::Eig(desc))
    }

    /// Linear solve via faer LU decomposition with partial pivoting
    ///
    /// Dispatches to faer for f64/f32/`Complex<f64>`/`Complex<f32>`.
    /// faer's LU is column-major only; descriptors with any other
    /// order are rejected with `BackendError::InvalidArgument`.
    fn solve<T: Scalar>(&self, desc: SolveDescriptor<'_, T>) -> Result<(), BackendError> {
        require_column_major("solve", desc.order)?;
        dispatch_native(OpDesc::Solve(desc))
    }

    fn par_for_svd(&self, m: usize, n: usize) -> ExecPolicy {
        let work_proxy = work_size(m, n, m.min(n));
        PerformanceManager::policy_by_n(self.perf.thresholds().svd, work_proxy)
    }

    fn par_for_qr(&self, m: usize, n: usize) -> ExecPolicy {
        let work_proxy = work_size(m, n, m.min(n));
        PerformanceManager::policy_by_n(self.perf.thresholds().qr, work_proxy)
    }

    fn par_for_lq(&self, m: usize, n: usize) -> ExecPolicy {
        let work_proxy = work_size(m, n, m.min(n));
        PerformanceManager::policy_by_n(self.perf.thresholds().lq, work_proxy)
    }

    fn par_for_eigh(&self, n: usize) -> ExecPolicy {
        PerformanceManager::policy_by_n(self.perf.thresholds().eigh, n)
    }

    fn par_for_eig(&self, n: usize) -> ExecPolicy {
        PerformanceManager::policy_by_n(self.perf.thresholds().eig, n)
    }

    fn par_for_gemm(&self, m: usize, n: usize, k: usize) -> ExecPolicy {
        let work_proxy = work_size(m, n, k);
        PerformanceManager::policy_by_n(self.perf.thresholds().gemm, work_proxy)
    }

    fn par_for_solve(&self, n: usize, _nrhs: usize) -> ExecPolicy {
        PerformanceManager::policy_by_n(self.perf.thresholds().solve, n)
    }

    fn par_for_transpose(&self, shape: &[usize]) -> ExecPolicy {
        // Saturate on overflow so very large shapes don't wrap below the
        // threshold and silently dispatch Sequential.
        let total: usize = shape.iter().copied().fold(1usize, usize::saturating_mul);
        PerformanceManager::policy_by_n(self.perf.thresholds().transpose, total)
    }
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
