//! Transpose kernels.
//!
//! `NativeBackend::transpose` checks the descriptor with [`validate`] and
//! returns for a zero-size tensor before dispatching, so the four
//! `transpose_*` entry points — the per-scalar kernels the call-site
//! dispatcher (`DispatchScalar::dispatch_op` via the backend's
//! `ScalarKernels`) routes to once the type is concrete — take a valid,
//! nonempty descriptor. Each copies through strided-perm: a conjugating
//! transpose of a complex type through `strided_perm::copy_conj_into`, which
//! conjugates each element as it stores it, and every other transpose through
//! `strided_perm::copy_into`. For real types conjugation is the identity, so a
//! real `conj = true` transpose is a plain copy.
//!
//! A copy that strided-perm splits runs on a dedicated `threadteam` pool, not
//! on the global Rayon pool; any other copy runs on the calling thread.

use std::num::NonZeroUsize;
use std::sync::{Mutex, OnceLock, TryLockError};
use std::thread;
use std::time::Duration;

use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{BackendError, ExecPolicy, MemoryOrder, TransposeDescriptor};
use strided_perm::{Exec, Pool};
use strided_view::{ElementOpApply, StridedView, StridedViewMut};

pub(crate) fn transpose_f64(desc: TransposeDescriptor<'_, f64>) -> Result<(), BackendError> {
    strided(desc)
}

pub(crate) fn transpose_f32(desc: TransposeDescriptor<'_, f32>) -> Result<(), BackendError> {
    strided(desc)
}

pub(crate) fn transpose_c64(
    desc: TransposeDescriptor<'_, num_complex::Complex<f64>>,
) -> Result<(), BackendError> {
    transpose_complex(desc)
}

pub(crate) fn transpose_c32(
    desc: TransposeDescriptor<'_, num_complex::Complex<f32>>,
) -> Result<(), BackendError> {
    transpose_complex(desc)
}

/// A complex transpose: `copy_conj_into` when it conjugates, `copy_into`
/// otherwise.
fn transpose_complex<T: Scalar + ElementOpApply>(
    desc: TransposeDescriptor<'_, T>,
) -> Result<(), BackendError> {
    if desc.conj {
        strided_with(desc, strided_perm::copy_conj_into::<T>)
    } else {
        strided(desc)
    }
}

// ---------------------------------------------------------------------------
// Descriptor validation
// ---------------------------------------------------------------------------

/// Reject a descriptor no kernel can transpose correctly.
///
/// Every kernel indexes `input` and `output` through strides derived from
/// `shape` and `perm`, so each needs `perm` to be a permutation of
/// `0..shape.len()` and both buffers to hold exactly `product(shape)`
/// elements. Checked before any element is read or written; returns that
/// element count.
pub(crate) fn validate<T>(desc: &TransposeDescriptor<'_, T>) -> Result<usize, BackendError> {
    let rank = desc.shape.len();
    if desc.perm.len() != rank {
        return Err(BackendError::InvalidArgument(format!(
            "transpose: perm {:?} has {} entries for a rank-{rank} shape {:?}",
            desc.perm,
            desc.perm.len(),
            desc.shape
        )));
    }
    let mut seen = vec![false; rank];
    for &axis in desc.perm {
        if axis >= rank {
            return Err(BackendError::InvalidArgument(format!(
                "transpose: perm {:?} names axis {axis}, out of range for rank {rank}",
                desc.perm
            )));
        }
        if seen[axis] {
            return Err(BackendError::InvalidArgument(format!(
                "transpose: perm {:?} names axis {axis} more than once",
                desc.perm
            )));
        }
        seen[axis] = true;
    }
    // A zero extent makes the element count 0 whatever the other extents are;
    // only an all-nonzero shape can overflow.
    let total = if desc.shape.contains(&0) {
        Some(0)
    } else {
        desc.shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }
    .ok_or_else(|| {
        BackendError::InvalidArgument(format!(
            "transpose: element count of shape {:?} overflows usize",
            desc.shape
        ))
    })?;
    if desc.input.len() != total || desc.output.len() != total {
        return Err(BackendError::InvalidArgument(format!(
            "transpose: shape {:?} has {total} elements, but input has {} and output has {}",
            desc.shape,
            desc.input.len(),
            desc.output.len()
        )));
    }
    Ok(total)
}

// ---------------------------------------------------------------------------
// strided-perm route
// ---------------------------------------------------------------------------

/// Copy `input` permuted by `perm` into `output` with `strided_perm::copy_into`.
fn strided<T: Scalar>(desc: TransposeDescriptor<'_, T>) -> Result<(), BackendError> {
    strided_with(desc, strided_perm::copy_into::<T>)
}

/// A strided-perm copy entry point: `copy_into` or `copy_conj_into`.
type CopyFn<T> =
    fn(&mut StridedViewMut<'_, T>, &StridedView<'_, T>, Exec<'_>) -> strided_view::Result<()>;

/// Copy `input` permuted by `perm` into `output` with `copy`.
///
/// The source view walks `input` in output-axis order: output axis `a` has
/// extent `shape[perm[a]]` and the stride input axis `perm[a]` has under
/// `order`. Copying it into a contiguous destination of the same `order`
/// writes `output[y] = input[x]` with `x[perm[a]] = y[a]`, conjugated when
/// `copy` is `copy_conj_into`.
///
/// # Panics
///
/// On an empty `output`: a zero extent would let the stride products below
/// multiply the remaining extents past `usize::MAX`. `NativeBackend::transpose`
/// returns before dispatching for a zero-size tensor.
fn strided_with<T: Scalar>(
    desc: TransposeDescriptor<'_, T>,
    copy: CopyFn<T>,
) -> Result<(), BackendError> {
    let TransposeDescriptor {
        input,
        output,
        shape,
        perm,
        order,
        policy,
        ..
    } = desc;
    assert!(!output.is_empty(), "strided_with() takes a nonempty tensor");
    let input_strides = compute_strides(shape, order);
    let dims: Vec<usize> = perm.iter().map(|&axis| shape[axis]).collect();
    let src_strides: Vec<isize> = perm
        .iter()
        .map(|&axis| stride_to_isize(input_strides[axis]))
        .collect();
    let dst_strides: Vec<isize> = compute_strides(&dims, order)
        .into_iter()
        .map(stride_to_isize)
        .collect();
    let src = StridedView::new(input, &dims, &src_strides, 0).map_err(strided_failure)?;
    let len = output.len();
    let mut dst = StridedViewMut::new(output, &dims, &dst_strides, 0).map_err(strided_failure)?;
    in_turn(&WORKER_TURN, exec_for(policy), len, |exec| {
        copy(&mut dst, &src, exec)
    })
    .map_err(strided_failure)
}

/// Convert a stride to the `isize` strided-view takes.
///
/// With every extent at least 1, a stride is a product of extents and so at
/// most `product(shape)`, the slice length `validate` admitted, which a slice
/// keeps within `isize::MAX`.
fn stride_to_isize(stride: usize) -> isize {
    isize::try_from(stride).expect("a stride is at most the slice length")
}

fn strided_failure(e: impl std::fmt::Display) -> BackendError {
    BackendError::ExecutionFailed(format!("strided-perm transpose: {e}"))
}

/// The process-wide pool the strided-perm route runs parallel copies on.
/// Unless [`init_pool`] has set it, the first transpose allowed more than one
/// slot builds it, whatever the size of that transpose. `None` when that build
/// failed; copies then run serially.
pub(crate) static POOL: OnceLock<Option<Pool>> = OnceLock::new();

/// The shared pool. Its threads are separate from the global Rayon pool's.
fn pool() -> Option<&'static Pool> {
    POOL.get_or_init(build_pool).as_ref()
}

/// Set `cell` to a pool of `threads` threads built on the calling thread, which
/// may be a worker of any Rayon pool. The global Rayon pool is not started.
///
/// Fails when `cell` is already set, even to `None`, and when the pool cannot
/// be built; `cell` is left as it was in both cases.
pub(crate) fn init_pool(
    cell: &OnceLock<Option<Pool>>,
    threads: NonZeroUsize,
) -> Result<(), BackendError> {
    init_with(cell, || named_pool(threads.get()))
}

/// [`init_pool`] with the pool that `build` returns.
fn init_with(
    cell: &OnceLock<Option<Pool>>,
    build: impl FnOnce() -> Result<Pool, String>,
) -> Result<(), BackendError> {
    let decided = || {
        BackendError::ExecutionFailed(
            "the transpose pool is already decided, by an earlier initialisation \
             or by a parallel transpose"
                .into(),
        )
    };
    if cell.get().is_some() {
        return Err(decided());
    }
    let pool = build().map_err(|e| {
        BackendError::ExecutionFailed(format!("the transpose pool cannot be built: {e}"))
    })?;
    // Another thread may have set the cell during `build`.
    cell.set(Some(pool)).map_err(|_| decided())
}

/// A pool of `threads` threads named `transpose-<index>`.
///
/// The names do more than label the threads. Without one, `threadteam` may
/// take over the threads of a dropped pool, and on Linux it then waits for each
/// of them. The build for [`POOL`]'s first transpose would hang if that
/// transpose, or another one waiting for `POOL`, ran on such a thread. A pool
/// with named threads always starts new ones.
fn named_pool(threads: usize) -> Result<Pool, String> {
    Pool::builder()
        .threads(threads)
        .thread_name(|index| format!("transpose-{index}"))
        .build()
        .map_err(|e| e.to_string())
}

/// Build a pool as wide as the global Rayon pool, so that a limit on that
/// pool, such as `RAYON_NUM_THREADS`, limits this one too. The caller may be a
/// worker of any Rayon pool.
fn build_pool() -> Option<Pool> {
    on_plain_thread(|| named_pool(rayon::current_num_threads()).ok())
}

/// Run `build` on a new thread, which belongs to no Rayon pool, and return
/// its result. `None` when the thread cannot be spawned or `build` panics, as
/// `rayon::current_num_threads` does when the global pool cannot be started.
///
/// `build_pool` needs such a thread when its caller is a Rayon worker:
/// `rayon::current_num_threads` reads the pool of the calling worker, and
/// Rayon has no function that reads the global pool's width from there.
fn on_plain_thread(build: impl FnOnce() -> Option<Pool> + Send + 'static) -> Option<Pool> {
    let handle = thread::Builder::new().spawn(build).ok()?;
    handle.join().ok().flatten()
}

/// Held by a Rayon worker during a copy that strided-perm's estimate would
/// split over the shared pool.
static WORKER_TURN: Mutex<()> = Mutex::new(());

/// Run `copy` on `len` elements with `exec`, narrowed to the width that
/// strided-perm's estimate gives such a copy. When that is more than one slot,
/// the caller is a Rayon worker and another worker holds `turn`, `copy` gets a
/// serial token instead.
///
/// The items of an outer `par_iter` tend to transpose at the same time. A batch
/// that already fills the cores would gain nothing from the pool if every
/// worker handed its copy over, and would pay for the hand-over. A lone call,
/// such as one made directly inside `ThreadPool::install`, finds the turn free.
fn in_turn<'p, R>(
    turn: &Mutex<()>,
    exec: Exec<'p>,
    len: usize,
    copy: impl FnOnce(Exec<'p>) -> R,
) -> R {
    // strided-perm narrows the token by the same estimate. Doing it here first
    // keeps a copy too small to split from holding the turn.
    let estimate = Duration::from_secs_f64(len as f64 * strided_perm::copy_ns_per_element() * 1e-9);
    let width = exec.width_for(estimate, 1);
    let exec = exec.limit(width);
    if width.get() == 1 || rayon::current_thread_index().is_none() {
        return copy(exec);
    }
    // Bound to a name so that the turn is held until `copy` returns. The lock
    // guards no data, so one poisoned by a panicking copy is as good as free.
    let turn = turn.try_lock();
    let exec = match turn {
        Err(TryLockError::WouldBlock) => Exec::serial(),
        Ok(_) | Err(TryLockError::Poisoned(_)) => exec,
    };
    copy(exec)
}

/// The placement token for a strided-perm copy under `policy`, on the
/// shared pool.
fn exec_for(policy: ExecPolicy) -> Exec<'static> {
    exec_in(pool, policy)
}

/// Map `policy` to a token on the pool `pool` yields.
///
/// * `Sequential` → one slot.
/// * `Parallel(0)` → on a Rayon worker, as many slots as its pool has threads,
///   so that a caller inside a narrower pool keeps each copy within that width.
///   Elsewhere, the whole width of `pool`.
/// * `Parallel(n)` → `n` slots.
///
/// One slot gives a serial token without calling `pool`. Without a pool the
/// token is serial too. `Exec::new` clamps the slots to the pool's width.
fn exec_in<'p>(pool: impl FnOnce() -> Option<&'p Pool>, policy: ExecPolicy) -> Exec<'p> {
    let budget = match policy {
        ExecPolicy::Sequential => 1,
        ExecPolicy::Parallel(0) if rayon::current_thread_index().is_none() => usize::MAX,
        ExecPolicy::Parallel(0) => rayon::current_num_threads(),
        ExecPolicy::Parallel(n) => n,
    };
    if budget == 1 {
        return Exec::serial();
    }
    let Some(pool) = pool() else {
        return Exec::serial();
    };
    // `Exec::new` fails only on a zero budget, and a Rayon pool has at least
    // one thread.
    Exec::new(pool, budget).expect("the budget is nonzero")
}

/// Compute contiguous strides for a given shape and memory order.
fn compute_strides(shape: &[usize], order: MemoryOrder) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    match order {
        MemoryOrder::RowMajor => {
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
        }
        MemoryOrder::ColumnMajor => {
            for i in 1..shape.len() {
                strides[i] = strides[i - 1] * shape[i - 1];
            }
        }
    }
    strides
}

#[cfg(test)]
mod tests;
