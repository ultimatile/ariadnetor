//! Placement-token and pool-construction tests for the strided-perm route.

use super::*;

fn pool_of(threads: usize) -> Pool {
    Pool::builder().threads(threads).build().unwrap()
}

fn rayon_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

fn budget(exec: Exec<'_>) -> usize {
    exec.budget().get()
}

/// The budget of the token `exec_in` gives `policy` on `pool`.
fn budget_on(pool: &Pool, policy: ExecPolicy) -> usize {
    budget(exec_in(|| Some(pool), policy))
}

#[test]
fn a_one_slot_token_is_serial_and_asks_for_no_pool() {
    let one_slot = |policy| budget(exec_in(|| panic!("asked for the pool"), policy));
    assert_eq!(one_slot(ExecPolicy::Sequential), 1);
    assert_eq!(one_slot(ExecPolicy::Parallel(1)), 1);
    let got = rayon_pool(1).install(|| one_slot(ExecPolicy::Parallel(0)));
    assert_eq!(got, 1);
}

/// The pool is one thread wider than the global Rayon pool, so a budget read
/// from Rayon would differ.
#[test]
fn parallel_zero_off_a_rayon_worker_takes_the_pools_width() {
    let width = rayon::current_num_threads() + 1;
    assert_eq!(budget_on(&pool_of(width), ExecPolicy::Parallel(0)), width);
}

#[test]
fn parallel_zero_on_a_rayon_worker_takes_its_pools_width() {
    let pool = pool_of(4);
    for (width, expected) in [(1, 1), (2, 2), (6, 4)] {
        let got = rayon_pool(width).install(|| budget_on(&pool, ExecPolicy::Parallel(0)));
        assert_eq!(got, expected, "in a {width}-wide Rayon pool");
    }
}

#[test]
fn parallel_n_is_clamped_to_the_pool_only() {
    let pool = pool_of(4);
    let narrow = rayon_pool(2);
    for (n, expected) in [(1, 1), (3, 3), (64, 4)] {
        let policy = ExecPolicy::Parallel(n);
        assert_eq!(budget_on(&pool, policy), expected, "n = {n}, off a worker");
        let got = narrow.install(|| budget_on(&pool, policy));
        assert_eq!(got, expected, "n = {n}, on a worker");
    }
}

#[test]
fn parallel_without_a_pool_is_serial() {
    assert_eq!(budget(exec_in(|| None, ExecPolicy::Parallel(2))), 1);
}

#[test]
fn exec_for_follows_the_shared_pool() {
    let width = pool().expect("pool builds").width().get();
    assert_eq!(width, rayon::current_num_threads());
    assert_eq!(budget(exec_for(ExecPolicy::Sequential)), 1);
    assert_eq!(budget(exec_for(ExecPolicy::Parallel(0))), width);
    rayon::scope(|_| {
        assert_eq!(budget(exec_for(ExecPolicy::Parallel(0))), width);
    });
}

/// The calling worker's pool is one thread wider than the global Rayon pool,
/// so a width read on that worker would differ.
#[test]
fn build_pool_on_a_rayon_worker_takes_the_global_width() {
    let global = rayon::current_num_threads();
    let built = rayon_pool(global + 1).install(build_pool);
    assert_eq!(built.expect("pool builds").width().get(), global);
}

/// Neither width is that of the caller's Rayon pool, and at most one of them is
/// that of the global one.
#[test]
fn init_pool_takes_the_requested_width_on_a_rayon_worker() {
    for width in [2, 3] {
        let cell = OnceLock::new();
        let threads = NonZeroUsize::new(width).unwrap();
        rayon_pool(5)
            .install(|| init_pool(&cell, threads))
            .expect("pool builds");
        let pool = cell.get().unwrap().as_ref().unwrap();
        assert_eq!(pool.width().get(), width);
    }
}

/// The message of the `ExecutionFailed` that `init_with` returns.
fn init_failure(
    cell: &OnceLock<Option<Pool>>,
    build: impl FnOnce() -> Result<Pool, String>,
) -> String {
    match init_with(cell, build) {
        Err(BackendError::ExecutionFailed(message)) => message,
        other => panic!("expected ExecutionFailed, got {other:?}"),
    }
}

#[test]
fn a_decided_pool_is_kept_without_building_another() {
    for decided in [Some(pool_of(2)), None] {
        let width = decided.as_ref().map(Pool::width);
        let cell = OnceLock::from(decided);
        let message = init_failure(&cell, || panic!("built a second pool"));
        assert!(message.contains("already decided"), "{message}");
        assert_eq!(cell.get().unwrap().as_ref().map(Pool::width), width);
    }
}

#[test]
fn a_pool_decided_during_the_build_is_kept() {
    let cell = OnceLock::new();
    let message = init_failure(&cell, || {
        cell.set(Some(pool_of(2))).unwrap();
        Ok(pool_of(3))
    });
    assert!(message.contains("already decided"), "{message}");
    assert_eq!(cell.get().unwrap().as_ref().unwrap().width().get(), 2);
}

#[test]
fn a_failed_init_reports_its_cause_and_can_be_repeated() {
    let cell = OnceLock::new();
    let message = init_failure(&cell, || Err("raised by the build".into()));
    assert!(message.contains("raised by the build"), "{message}");
    assert!(cell.get().is_none());
    init_with(&cell, || Ok(pool_of(2))).unwrap();
    assert!(cell.get().unwrap().is_some());
}

#[test]
fn the_threads_of_a_pool_are_named() {
    let cell = OnceLock::new();
    init_pool(&cell, NonZeroUsize::new(3).unwrap()).expect("pool builds");
    let explicit = cell.into_inner().flatten().unwrap();
    let lazy = build_pool().expect("pool builds");
    for pool in [explicit, lazy] {
        let width = pool.width().get();
        // One slot runs on the caller, which is no thread of the pool.
        if width == 1 {
            continue;
        }
        let names = Mutex::new(Vec::new());
        Exec::new(&pool, width)
            .unwrap()
            .broadcast(|index| {
                let name = thread::current().name().map(str::to_owned);
                names.lock().unwrap().push((index, name));
            })
            .unwrap();
        let mut names = names.into_inner().unwrap();
        names.sort();
        let expected: Vec<_> = (0..width)
            .map(|index| (index, Some(format!("transpose-{index}"))))
            .collect();
        assert_eq!(names, expected);
    }
}

#[test]
fn a_build_that_yields_no_pool_gives_none() {
    assert!(on_plain_thread(|| None).is_none());
}

#[test]
fn a_panic_in_the_build_gives_none() {
    assert!(on_plain_thread(|| panic!("raised by the build")).is_none());
}

/// Element counts strided-perm splits, and keeps on one thread, on a 4-thread
/// pool on every host class.
const LARGE: usize = 1 << 24;
const SMALL: usize = 1 << 10;

/// A 4-thread pool and a turn that no other test shares.
fn pool_and_turn() -> (Pool, Mutex<()>) {
    (pool_of(4), Mutex::new(()))
}

/// The slots `in_turn` hands to a copy of `inner` elements that starts, on the
/// same thread, while a copy of `outer` elements is in progress.
fn slots_during(turn: &Mutex<()>, pool: &Pool, outer: usize, inner: usize) -> usize {
    let exec = || Exec::new(pool, 4).unwrap();
    in_turn(turn, exec(), outer, |_| {
        in_turn(turn, exec(), inner, budget)
    })
}

fn slots_alone(turn: &Mutex<()>, pool: &Pool, len: usize) -> usize {
    in_turn(turn, Exec::new(pool, 4).unwrap(), len, budget)
}

#[test]
fn one_large_worker_copy_at_a_time_gets_the_pool() {
    let (pool, turn) = pool_and_turn();
    rayon_pool(2).install(|| {
        assert_eq!(slots_during(&turn, &pool, LARGE, LARGE), 1);
        assert!(slots_alone(&turn, &pool, LARGE) > 1);
    });
}

#[test]
fn a_small_worker_copy_does_not_hold_the_turn() {
    let (pool, turn) = pool_and_turn();
    rayon_pool(2).install(|| {
        assert_eq!(slots_alone(&turn, &pool, SMALL), 1);
        assert!(slots_during(&turn, &pool, SMALL, LARGE) > 1);
    });
}

#[test]
fn copies_off_rayon_workers_take_no_turn() {
    let (pool, turn) = pool_and_turn();
    assert!(slots_during(&turn, &pool, LARGE, LARGE) > 1);
}

#[test]
fn a_turn_poisoned_by_a_panicking_copy_still_works() {
    let (pool, turn) = pool_and_turn();
    rayon_pool(2).install(|| {
        let copy = || {
            in_turn(&turn, Exec::new(&pool, 4).unwrap(), LARGE, |_| {
                panic!("raised by the copy")
            })
        };
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(copy)).unwrap_err();
        assert!(turn.is_poisoned());
        assert!(slots_alone(&turn, &pool, LARGE) > 1);
        assert_eq!(slots_during(&turn, &pool, LARGE, LARGE), 1);
    });
}

thread_local! {
    static SLOTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A `CopyFn` that copies nothing and records the slots it was given.
fn record_slots(
    _: &mut StridedViewMut<'_, f64>,
    _: &StridedView<'_, f64>,
    exec: Exec<'_>,
) -> strided_view::Result<()> {
    SLOTS.set(budget(exec));
    Ok(())
}

/// The slots `strided_with` gives a `LARGE` transpose under `Parallel(0)`.
fn slots_of_a_transpose() -> usize {
    let input = vec![0.0; LARGE];
    let mut output = vec![0.0; LARGE];
    let desc = TransposeDescriptor {
        input: &input,
        output: &mut output,
        shape: &[LARGE / 4096, 4096],
        perm: &[1, 0],
        order: MemoryOrder::ColumnMajor,
        conj: false,
        policy: ExecPolicy::Parallel(0),
    };
    strided_with(desc, record_slots).unwrap();
    SLOTS.get()
}

#[test]
fn transposes_on_rayon_workers_share_one_turn() {
    let width = pool().expect("pool builds").width().get();
    rayon_pool(2).install(|| {
        let turn = WORKER_TURN.lock().unwrap();
        assert_eq!(slots_of_a_transpose(), 1);
        drop(turn);
        assert_eq!(slots_of_a_transpose(), width.min(2));
    });
}
