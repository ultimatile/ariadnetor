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

/// The pool is one thread wider than the global Rayon pool, so a budget taken
/// from the pool's own width would differ.
#[test]
fn parallel_zero_off_a_rayon_worker_takes_the_global_width() {
    let global = rayon::current_num_threads();
    let pool = pool_of(global + 1);
    assert_eq!(budget_on(&pool, ExecPolicy::Parallel(0)), global);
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

#[test]
fn a_build_that_yields_no_pool_gives_none() {
    assert!(on_plain_thread(|| None).is_none());
}

#[test]
fn a_panic_in_the_build_gives_none() {
    assert!(on_plain_thread(|| panic!("raised by the build")).is_none());
}
