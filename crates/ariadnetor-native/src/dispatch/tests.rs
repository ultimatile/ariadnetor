//! Tests of the thread a kernel runs on.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::thread::{self, ThreadId};

use ariadnetor_core::backend::{
    ComputeBackend, EigDescriptor, EighDescriptor, GemmDescriptor, LqDescriptor, MemoryOrder,
    QrDescriptor, SolveDescriptor, SvdDescriptor, TransposeDescriptor, TridiagEighDescriptor,
};
use num_complex::Complex;

use super::*;
use crate::test_util::rayon_pool;
use crate::{NativeBackend, ThresholdTable};

/// A policy that allows several threads whatever the width of the global pool.
const POLICY: ExecPolicy = ExecPolicy::Parallel(2);

/// Where a kernel ran.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Place {
    thread: ThreadId,
    on_worker: bool,
}

fn here() -> Place {
    Place {
        thread: thread::current().id(),
        on_worker: rayon::current_thread_index().is_some(),
    }
}

fn place_of(turn: &Mutex<()>, policy: ExecPolicy, size: usize) -> Place {
    run_or_hand_over(turn, policy, size, here)
}

#[test]
fn a_parallel_op_off_the_workers_runs_on_a_worker() {
    let turn = Mutex::new(());
    assert!(place_of(&turn, POLICY, MIN_JOB_SIZE).on_worker);
    // `Parallel(0)` allows one thread where the global pool has one.
    let place = place_of(&turn, ExecPolicy::Parallel(0), MIN_JOB_SIZE);
    assert_eq!(place.on_worker, rayon::current_num_threads() > 1);
}

#[test]
fn a_serial_or_small_op_stays_on_the_calling_thread() {
    let turn = Mutex::new(());
    for (policy, size) in [
        (ExecPolicy::Sequential, MIN_JOB_SIZE),
        (ExecPolicy::Parallel(1), MIN_JOB_SIZE),
        (ExecPolicy::Parallel(0), MIN_JOB_SIZE - 1),
        (ExecPolicy::Parallel(2), MIN_JOB_SIZE - 1),
    ] {
        let place = place_of(&turn, policy, size);
        assert_eq!(place, here(), "{policy:?}, size {size}");
    }
}

#[test]
fn an_op_on_a_worker_stays_on_it_and_leaves_the_turn_free() {
    let turn = Mutex::new(());
    rayon_pool(2).install(|| {
        let kernel = || (here(), turn.try_lock().is_ok());
        let (place, turn_is_free) = run_or_hand_over(&turn, POLICY, MIN_JOB_SIZE, kernel);
        assert_eq!(place, here());
        assert!(turn_is_free);
    });
}

#[test]
fn an_op_stays_on_the_calling_thread_while_the_turn_is_taken() {
    let turn = Mutex::new(());
    let held = turn.lock().unwrap();
    assert_eq!(place_of(&turn, POLICY, MIN_JOB_SIZE), here());
    drop(held);
    assert!(place_of(&turn, POLICY, MIN_JOB_SIZE).on_worker);
}

/// Whether the turn is taken while a kernel that was handed over runs.
fn turn_is_taken_during_a_job(turn: &Mutex<()>) -> bool {
    run_or_hand_over(turn, POLICY, MIN_JOB_SIZE, || {
        assert!(here().on_worker);
        matches!(turn.try_lock(), Err(TryLockError::WouldBlock))
    })
}

#[test]
fn a_job_holds_the_turn_until_it_is_done() {
    let turn = Mutex::new(());
    assert!(turn_is_taken_during_a_job(&turn));
    assert!(turn.try_lock().is_ok());
}

#[test]
fn a_panic_reaches_the_caller_and_leaves_the_turn_usable() {
    let turn = Mutex::new(());
    let job = || {
        run_or_hand_over(&turn, POLICY, MIN_JOB_SIZE, || {
            panic!("raised by the kernel")
        })
    };
    let payload = catch_unwind(AssertUnwindSafe(job)).unwrap_err();
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"raised by the kernel")
    );
    assert!(turn.is_poisoned());
    assert!(turn_is_taken_during_a_job(&turn));
}

#[test]
fn an_error_of_a_job_reaches_the_caller() {
    let result = run_or_hand_over(&Mutex::new(()), POLICY, MIN_JOB_SIZE, || {
        assert!(here().on_worker);
        Err::<(), _>("raised by the kernel")
    });
    assert_eq!(result, Err("raised by the kernel"));
}

#[test]
fn the_minimum_size_is_the_smallest_threshold_of_a_faer_op() {
    let tables = [ThresholdTable::laptop(), ThresholdTable::workstation()];
    let smallest = tables.map(|table| {
        let ThresholdTable {
            svd,
            qr,
            lq,
            eigh,
            eig,
            gemm,
            solve,
            transpose: _,
        } = table;
        [svd, qr, lq, eigh, eig, gemm, solve].into_iter().min()
    });
    assert_eq!(smallest.into_iter().min(), Some(Some(MIN_JOB_SIZE)));
}

/// Kernels that compute nothing and record where they ran.
struct Recorder(Mutex<Option<Place>>);

impl ScalarKernels for Recorder {
    fn run_f64(&self, _: OpDesc<'_, f64>) -> Result<(), BackendError> {
        *self.0.lock().unwrap() = Some(here());
        Ok(())
    }

    fn run_f32(&self, _: OpDesc<'_, f32>) -> Result<(), BackendError> {
        unreachable!("the ops are f64")
    }

    fn run_c64(&self, _: OpDesc<'_, Complex<f64>>) -> Result<(), BackendError> {
        unreachable!("the ops are f64")
    }

    fn run_c32(&self, _: OpDesc<'_, Complex<f32>>) -> Result<(), BackendError> {
        unreachable!("the ops are f64")
    }
}

fn place_of_op(op: OpDesc<'_, f64>) -> Place {
    let recorder = Recorder(Mutex::new(None));
    run_op(&recorder, &Mutex::new(()), op).unwrap();
    recorder.0.into_inner().unwrap().expect("the kernel ran")
}

const ORDER: MemoryOrder = MemoryOrder::ColumnMajor;

/// A GEMM with inner extent `k`, and the decompositions of an `m` by `n` matrix.
/// The slices are empty, since `Recorder` does not read them.
fn rectangular_ops((m, n): (usize, usize), k: usize) -> [(&'static str, OpDesc<'static, f64>); 4] {
    [
        (
            "gemm",
            OpDesc::Gemm(GemmDescriptor {
                m: 96,
                n: 192,
                k,
                alpha: 1.0,
                a: &[],
                b: &[],
                beta: 0.0,
                c: &mut [],
                trans_a: false,
                trans_b: false,
                order: ORDER,
                policy: POLICY,
            }),
        ),
        (
            "svd",
            OpDesc::Svd(SvdDescriptor {
                m,
                n,
                a: &[],
                u: &mut [],
                s: &mut [],
                vt: &mut [],
                order: ORDER,
                policy: POLICY,
            }),
        ),
        (
            "qr",
            OpDesc::Qr(QrDescriptor {
                m,
                n,
                a: &[],
                q: &mut [],
                r: &mut [],
                order: ORDER,
                policy: POLICY,
            }),
        ),
        (
            "lq",
            OpDesc::Lq(LqDescriptor {
                m,
                n,
                a: &[],
                l: &mut [],
                q: &mut [],
                order: ORDER,
                policy: POLICY,
            }),
        ),
    ]
}

/// The other faer ops, all on an `n` by `n` matrix, the solve with `nrhs`
/// right-hand sides.
fn square_ops(n: usize, nrhs: usize) -> [(&'static str, OpDesc<'static, f64>); 4] {
    [
        (
            "eigh",
            OpDesc::Eigh(EighDescriptor {
                n,
                a: &[],
                w: &mut [],
                v: &mut [],
                order: ORDER,
                policy: POLICY,
            }),
        ),
        (
            "tridiag_eigh",
            OpDesc::TridiagEigh(TridiagEighDescriptor {
                n,
                d: &[],
                e: &[],
                w: &mut [],
                v: &mut [],
                order: ORDER,
                policy: POLICY,
            }),
        ),
        (
            "eig",
            OpDesc::Eig(EigDescriptor {
                n,
                a: &[],
                w: &mut [],
                v: &mut [],
                order: ORDER,
                policy: POLICY,
            }),
        ),
        (
            "solve",
            OpDesc::Solve(SolveDescriptor {
                n,
                nrhs,
                a: &[],
                b: &[],
                x: &mut [],
                order: ORDER,
                policy: POLICY,
            }),
        ),
    ]
}

/// `96 * 192 * 384` and `96 * 768 * 96` are both `192^3`. The extents next to 384
/// and 768 do not depend on how the cube root of an exact cube is rounded.
#[test]
fn every_faer_op_of_the_minimum_size_is_handed_over() {
    let wide = rectangular_ops((96, 769), 385);
    let tall = rectangular_ops((769, 96), 385);
    let square = square_ops(MIN_JOB_SIZE, 1);
    for (name, op) in wide.into_iter().chain(tall).chain(square) {
        assert!(place_of_op(op).on_worker, "{name}");
    }
}

#[test]
fn every_faer_op_below_the_minimum_size_stays_on_the_calling_thread() {
    let wide = rectangular_ops((96, 767), 383);
    let tall = rectangular_ops((767, 96), 383);
    let square = square_ops(MIN_JOB_SIZE - 1, 10_000);
    for (name, op) in wide.into_iter().chain(tall).chain(square) {
        assert_eq!(place_of_op(op), here(), "{name}");
    }
}

#[test]
fn a_transpose_stays_on_the_calling_thread() {
    let op = OpDesc::Transpose(TransposeDescriptor {
        input: &[],
        output: &mut [],
        shape: &[4096, 4096],
        perm: &[1, 0],
        order: ORDER,
        conj: false,
        policy: POLICY,
    });
    assert_eq!(place_of_op(op), here());
}

/// The slices are too short for the extents, so the kernel panics. That poisons
/// the shared turn if the op was handed over, and leaves it alone otherwise.
#[test]
fn an_op_of_the_backend_is_handed_over_under_the_shared_turn() {
    let [(_, OpDesc::Gemm(desc)), ..] = rectangular_ops((96, 769), 385) else {
        unreachable!("the first op is the GEMM")
    };
    let op = || NativeBackend::new().gemm(desc);
    catch_unwind(AssertUnwindSafe(op)).unwrap_err();
    assert!(JOB_TURN.is_poisoned());
    JOB_TURN.clear_poison();
}
