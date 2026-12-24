//! The thread that `NativeBackend` runs a parallel faer op on.
//!
//! The file holds one test, so that it runs in a process of its own: it
//! replaces the panic hook of the process.

use std::panic::{self, AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;

use ariadnetor_core::backend::{
    BackendError, ComputeBackend, EigDescriptor, EighDescriptor, ExecPolicy, GemmDescriptor,
    LqDescriptor, MemoryOrder, QrDescriptor, SolveDescriptor, SvdDescriptor,
};
use ariadnetor_native::NativeBackend;

/// Whether the thread that panicked last was a Rayon worker.
static PANICKED_ON_WORKER: Mutex<Option<bool>> = Mutex::new(None);

/// Run `op`, whose kernel has to panic, and tell whether it ran on a worker.
fn ran_on_worker(op: impl FnOnce() -> Result<(), BackendError>) -> bool {
    catch_unwind(AssertUnwindSafe(op)).unwrap_err();
    let on_worker = PANICKED_ON_WORKER.lock().unwrap().take();
    on_worker.expect("the kernel panicked")
}

/// The slices are empty, so that each kernel panics before it splits its work,
/// on the thread it was started on. The tridiagonal EIGH is missing because its
/// kernel returns an error for them.
#[test]
fn a_decomposition_or_solve_starts_on_a_worker_and_a_gemm_on_the_calling_thread() {
    panic::set_hook(Box::new(|_| {
        let on_worker = rayon::current_thread_index().is_some();
        *PANICKED_ON_WORKER.lock().unwrap() = Some(on_worker);
    }));
    let backend = NativeBackend::new();
    let n = 256;
    let order = MemoryOrder::ColumnMajor;
    let policy = ExecPolicy::Parallel(2);
    let (a, b) = (&[] as &[f64], &[] as &[f64]);

    let svd = SvdDescriptor {
        m: n,
        n,
        a,
        u: &mut [],
        s: &mut [],
        vt: &mut [],
        order,
        policy,
    };
    let svd = ran_on_worker(|| backend.svd(svd));
    let qr = QrDescriptor {
        m: n,
        n,
        a,
        q: &mut [],
        r: &mut [],
        order,
        policy,
    };
    let qr = ran_on_worker(|| backend.qr(qr));
    let lq = LqDescriptor {
        m: n,
        n,
        a,
        l: &mut [],
        q: &mut [],
        order,
        policy,
    };
    let lq = ran_on_worker(|| backend.lq(lq));
    let eigh = EighDescriptor {
        n,
        a,
        w: &mut [],
        v: &mut [],
        order,
        policy,
    };
    let eigh = ran_on_worker(|| backend.eigh(eigh));
    let eig = EigDescriptor {
        n,
        a,
        w: &mut [],
        v: &mut [],
        order,
        policy,
    };
    let eig = ran_on_worker(|| backend.eig(eig));
    let solve = SolveDescriptor {
        n,
        nrhs: n,
        a,
        b,
        x: &mut [],
        order,
        policy,
    };
    let solve = ran_on_worker(|| backend.solve(solve));
    let gemm = GemmDescriptor {
        m: n,
        n,
        k: n,
        alpha: 1.0,
        a,
        b,
        beta: 0.0,
        c: &mut [],
        trans_a: false,
        trans_b: false,
        order,
        policy,
    };
    let gemm = ran_on_worker(|| backend.gemm(gemm));

    drop(panic::take_hook());
    let ran = [
        ("svd", svd, true),
        ("qr", qr, true),
        ("lq", lq, true),
        ("eigh", eigh, true),
        ("eig", eig, true),
        ("solve", solve, true),
        ("gemm", gemm, false),
    ];
    for (name, on_worker, expected) in ran {
        assert_eq!(on_worker, expected, "{name}");
    }
}
