//! Hardware-aware parallelism threshold tables for `NativeBackend`.
//!
//! A `ThresholdTable` stores the minimum problem-size key at which each
//! linear-algebra op is worth running in parallel on this machine; for
//! `transpose`, the key from which strided-perm may pick a parallel width
//! (see `ThresholdTable::laptop`). The
//! sentinel `usize::MAX` means "no finite parallel threshold" — either
//! the op is unmeasured on this profile, or calibration showed no
//! regime where parallel beats sequential (e.g. `ThresholdTable::workstation().svd`).
//! `PerformanceManager` pairs a table with the comparison logic that
//! `NativeBackend::par_for_*` methods call.

use ariadnetor_core::backend::ExecPolicy;

/// Per-op parallelism thresholds.
///
/// Each field is the smallest problem-size key at which the op should
/// dispatch as `ExecPolicy::Parallel(0)`. Keys are op-specific and
/// produced by the corresponding `NativeBackend::par_for_*` method:
/// `svd`/`qr`/`lq` and `gemm` use `cbrt(m*n*min(m,n))` and `cbrt(m*n*k)`
/// respectively, `eigh`/`eig`/`solve` use `n`, `transpose` uses total
/// element count.
///
/// `usize::MAX` marks "no finite parallel threshold": either unmeasured
/// on this profile, or a calibrated decision that parallel never wins
/// (e.g. `ThresholdTable::workstation().svd`). `policy_by_n` treats it
/// as `ExecPolicy::Sequential` in both cases.
#[derive(Clone, Debug)]
pub struct ThresholdTable {
    /// SVD threshold; key is `cbrt(m*n*min(m,n))`.
    pub svd: usize,
    /// QR threshold; key is `cbrt(m*n*min(m,n))`.
    pub qr: usize,
    /// LQ threshold; key is `cbrt(m*n*min(m,n))`.
    pub lq: usize,
    /// Hermitian-eigendecomposition threshold; key is the dimension `n`.
    pub eigh: usize,
    /// General-eigendecomposition threshold; key is the dimension `n`.
    pub eig: usize,
    /// GEMM threshold; key is `cbrt(m*n*k)`.
    pub gemm: usize,
    /// Linear-solve threshold; key is the dimension `n`.
    pub solve: usize,
    /// Transpose threshold; key is the total element count.
    pub transpose: usize,
}

impl ThresholdTable {
    /// Thresholds calibrated for laptop-class CPUs (Apple M2 8-core).
    ///
    /// Every value but `transpose` comes from
    /// `crates/ariadnetor-linalg/benches/sweep_{decomp,decomp_rect,gemm,solve}_par.rs`
    /// run in a single session.
    ///
    /// `transpose` permits parallelism from 65_536 total elements.
    /// strided-perm picks its own width and keeps a copy on one thread until
    /// it is large enough to repay a fan-out, which under its cost model takes
    /// about 150_000 elements or more on every host class for a caller outside
    /// the transpose pool, as every `NativeBackend::transpose` caller is. This
    /// value only has to sit below that point; below it `par_for_transpose`
    /// returns `Sequential`, which mints no parallel token.
    pub fn laptop() -> Self {
        Self {
            svd: 384,
            qr: 384,
            lq: 512,
            eigh: 256,
            eig: 256,
            gemm: 192,
            solve: 768,
            transpose: 65_536,
        }
    }

    /// Thresholds calibrated for workstation-class CPUs (Xeon NUMA, 112 cores).
    ///
    /// Every value but `transpose` is calibrated with the same four sweeps
    /// listed for `laptop()`. Most
    /// ops carry the `usize::MAX` sentinel: at workstation scale parallel
    /// sync cost is high enough that `svd`/`qr`/`lq`/`eigh`/`eig`/`solve`
    /// never beat sequential at any `n ≤ 1024` tested. Of the calibrated ops,
    /// only large GEMMs (`cbrt(m*n*k) ≥ 768`) benefit from parallel
    /// dispatch.
    ///
    /// `transpose` permits parallelism from 131_072 total elements, below the
    /// smallest copy strided-perm splits (see [`ThresholdTable::laptop`]), so
    /// this value never keeps a copy serial that strided-perm would split. The
    /// dispatch key is total elements for any rank.
    pub fn workstation() -> Self {
        Self {
            svd: usize::MAX,
            qr: usize::MAX,
            lq: usize::MAX,
            eigh: usize::MAX,
            eig: usize::MAX,
            gemm: 768,
            solve: usize::MAX,
            transpose: 131_072,
        }
    }

    /// Pick a profile based on `std::thread::available_parallelism()`.
    ///
    /// Reads the logical-core count (falling back to the conservative `1`
    /// when the query fails) and delegates the profile choice to
    /// `Self::profile_for_parallelism`.
    pub fn detect() -> Self {
        let n = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        Self::profile_for_parallelism(n)
    }

    /// Map a logical-core count to a profile: `> 16` cores → `workstation`,
    /// otherwise `laptop`. Kept pure (no environment read) so the boundary
    /// is testable independently of the host's actual core count.
    fn profile_for_parallelism(n: usize) -> Self {
        if n > 16 {
            Self::workstation()
        } else {
            Self::laptop()
        }
    }
}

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

/// Pairs a `ThresholdTable` with the comparison logic used by
/// `NativeBackend::par_for_*` to translate a problem-size key into an
/// `ExecPolicy`.
#[derive(Clone, Debug)]
pub struct PerformanceManager {
    thresholds: ThresholdTable,
}

impl PerformanceManager {
    /// Wrap a calibrated threshold table in a performance manager.
    pub fn new(thresholds: ThresholdTable) -> Self {
        Self { thresholds }
    }

    /// Borrow the underlying per-op threshold table.
    pub fn thresholds(&self) -> &ThresholdTable {
        &self.thresholds
    }

    /// Map a problem-size key to an `ExecPolicy`.
    ///
    /// Returns `Parallel(0)` iff the threshold is non-sentinel
    /// (`!= usize::MAX`) and the key meets or exceeds it; otherwise
    /// `Sequential`. The explicit `usize::MAX` check covers both
    /// "unmeasured" thresholds and calibrated-no-win sentinels (see
    /// the crate-level note on `usize::MAX` semantics) and prevents
    /// either from ever tripping Parallel, even if `n` were also
    /// `usize::MAX`.
    pub(crate) fn policy_by_n(threshold: usize, n: usize) -> ExecPolicy {
        if threshold != usize::MAX && n >= threshold {
            ExecPolicy::Parallel(0)
        } else {
            ExecPolicy::Sequential
        }
    }
}

#[cfg(test)]
mod tests;
