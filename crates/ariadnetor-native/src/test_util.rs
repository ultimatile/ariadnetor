//! Helpers shared by the unit tests of this crate.

/// A Rayon pool of its own with `threads` threads.
pub(crate) fn rayon_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}
