//! Test-only helpers. Two compute backends delegate the actual work to a
//! `NativeBackend`: `RecordingBackend` records the descriptor `ExecPolicy`
//! values and the svd / qr / lq / eigh / eig / solve `par_for_*` queries,
//! and `RowMajorBackend` forces the row-major branch. The module also
//! holds an error-message assertion, a test-tensor builder, a
//! truncated-SVD parameter builder, and scalar and matrix comparison
//! helpers.
//!
//! The recording backend verifies policy forwarding: BSp default wrappers
//! hardcode `Sequential` and BSp `_with_policy` wrappers forward the caller's
//! policy into every per-sector dense or gemm call.

use std::sync::Mutex;

use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{
    BackendError, ComputeBackend, DeviceType, EigDescriptor, EighDescriptor, ExecPolicy,
    GemmDescriptor, LqDescriptor, MemoryOrder, QrDescriptor, SolveDescriptor, SvdDescriptor,
    TransposeDescriptor, TridiagEighDescriptor,
};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{BlockSparseStorage, DenseStorage, DenseTensor, Host, OpsFor};
use num_traits::{Float, NumCast, One, Zero};

use crate::error::LinalgError;
use crate::{TruncSvdParams, tensordot};

/// Assert that `result` is an `InvalidArgument` whose message contains `substr`.
pub(crate) fn assert_invalid_argument<T>(result: Result<T, LinalgError>, substr: &str) {
    if !matches!(&result, Err(LinalgError::InvalidArgument(msg)) if msg.contains(substr)) {
        let got = result.err().map_or("Ok".to_string(), |e| format!("{e:?}"));
        panic!("expected InvalidArgument containing {substr:?}, got {got}");
    }
}

/// Truncated-SVD parameters that cap the kept singular values at `chi`,
/// with no error target.
pub(crate) fn chi_only(chi: usize) -> TruncSvdParams {
    TruncSvdParams {
        chi_max: Some(chi),
        target_trunc_err: None,
    }
}

/// `a - b` for scalars without a `Sub` bound (`Scalar` carries none).
fn sub<T: Scalar>(a: T, b: T) -> T {
    a + b.scale_real(-T::Real::one())
}

/// A hundred machine epsilons of `T`'s real type.
pub(crate) fn tol<T: Scalar>() -> T::Real {
    let hundred = <T::Real as NumCast>::from(100.0).expect("100 fits the real type");
    T::Real::epsilon() * hundred
}

/// Assert that `a` and `b` have the same length and that each pair of
/// entries lies less than `atol` apart in absolute value.
pub(crate) fn assert_close<T: Scalar<Real = f64>>(a: &[T], b: &[T], atol: f64) {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let d = ((x.re() - y.re()).powi(2) + (x.im() - y.im()).powi(2)).sqrt();
        assert!(
            d < atol,
            "index {i}: ({},{}) vs ({},{}) d={d}",
            x.re(),
            x.im(),
            y.re(),
            y.im()
        );
    }
}

/// Frobenius distance between two equal-shape matrices, via the
/// order-aware accessor so mixed memory orders compare correctly.
pub(crate) fn frob_dist<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> T::Real {
    assert_eq!(a.shape().len(), 2, "frob_dist compares matrices");
    assert_eq!(a.shape(), b.shape());
    let mut acc = T::Real::zero();
    for i in 0..a.shape()[0] {
        for j in 0..a.shape()[1] {
            let d = sub(a.get([i, j]), b.get([i, j])).abs();
            acc = acc + d * d;
        }
    }
    acc.sqrt()
}

/// Assert that the columns of the matrix `q` are orthonormal:
/// `Qᴴ Q` deviates from the identity by at most [`tol`] in every entry.
pub(crate) fn assert_orthonormal<T: Scalar>(q: &DenseTensor<T>, msg: &str) {
    let backend = Host::shared();
    let backend = backend.as_ref();
    assert_eq!(q.shape().len(), 2, "assert_orthonormal checks a matrix");
    let gram = tensordot(backend, &q.conj(), q, &[0], &[0]).expect("gram contraction");
    let k = q.shape()[1];
    for i in 0..k {
        for j in 0..k {
            let expected = if i == j { T::one() } else { T::zero() };
            assert!(
                sub(gram.get([i, j]), expected).abs() <= tol::<T>(),
                "{msg}: gram deviates from identity at [{i},{j}]"
            );
        }
    }
}

/// Dense tensor of the given shape with distinct, non-degenerate entries
/// (`1, 2, 3, …` over the flat buffer), so a contraction result depends on
/// every element.
pub(crate) fn ramp(shape: Vec<usize>) -> DenseTensor<f64> {
    let mut t = DenseTensor::<f64>::zeros(shape);
    for (i, v) in t.data_slice_mut().iter_mut().enumerate() {
        *v = (i + 1) as f64;
    }
    t
}

/// Compute backend that records the `policy` field of every descriptor it
/// receives, then delegates to an inner `NativeBackend`.
///
/// One `Mutex<Vec<ExecPolicy>>` per op — tests poll whichever list matches
/// the op under inspection. Other ops' lists stay empty.
///
/// It also records the problem-size key of the svd, qr, lq, eigh, eig and
/// solve `par_for_*` queries ([`PolicyQuery`]), answering each with
/// `Sequential` like the trait default.
pub(crate) struct RecordingBackend {
    inner: NativeBackend,
    pub gemm_policies: Mutex<Vec<ExecPolicy>>,
    pub svd_policies: Mutex<Vec<ExecPolicy>>,
    pub qr_policies: Mutex<Vec<ExecPolicy>>,
    pub lq_policies: Mutex<Vec<ExecPolicy>>,
    pub eigh_policies: Mutex<Vec<ExecPolicy>>,
    pub tridiag_eigh_policies: Mutex<Vec<ExecPolicy>>,
    pub eig_policies: Mutex<Vec<ExecPolicy>>,
    pub solve_policies: Mutex<Vec<ExecPolicy>>,
    pub transpose_policies: Mutex<Vec<ExecPolicy>>,
    policy_queries: Mutex<Vec<PolicyQuery>>,
}

impl RecordingBackend {
    pub(crate) fn new() -> Self {
        Self {
            inner: NativeBackend::new(),
            gemm_policies: Mutex::new(Vec::new()),
            svd_policies: Mutex::new(Vec::new()),
            qr_policies: Mutex::new(Vec::new()),
            lq_policies: Mutex::new(Vec::new()),
            eigh_policies: Mutex::new(Vec::new()),
            tridiag_eigh_policies: Mutex::new(Vec::new()),
            eig_policies: Mutex::new(Vec::new()),
            solve_policies: Mutex::new(Vec::new()),
            transpose_policies: Mutex::new(Vec::new()),
            policy_queries: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn svd_recorded(&self) -> Vec<ExecPolicy> {
        self.svd_policies.lock().unwrap().clone()
    }

    pub(crate) fn qr_recorded(&self) -> Vec<ExecPolicy> {
        self.qr_policies.lock().unwrap().clone()
    }

    pub(crate) fn lq_recorded(&self) -> Vec<ExecPolicy> {
        self.lq_policies.lock().unwrap().clone()
    }

    pub(crate) fn gemm_recorded(&self) -> Vec<ExecPolicy> {
        self.gemm_policies.lock().unwrap().clone()
    }

    pub(crate) fn queries_recorded(&self) -> Vec<PolicyQuery> {
        self.policy_queries.lock().unwrap().clone()
    }

    fn record_query(&self, query: PolicyQuery) -> ExecPolicy {
        self.policy_queries.lock().unwrap().push(query);
        ExecPolicy::Sequential
    }
}

/// A `par_for_*` policy query observed by [`RecordingBackend`]: which op
/// asked, and the problem-size key it asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PolicyQuery {
    Svd { m: usize, n: usize },
    Qr { m: usize, n: usize },
    Lq { m: usize, n: usize },
    Eigh { n: usize },
    Eig { n: usize },
    Solve { n: usize, nrhs: usize },
}

impl ComputeBackend for RecordingBackend {
    fn name(&self) -> &'static str {
        "recording"
    }

    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }

    fn preferred_order(&self) -> MemoryOrder {
        self.inner.preferred_order()
    }

    fn gemm<T: Scalar>(&self, desc: GemmDescriptor<'_, T>) -> Result<(), BackendError> {
        self.gemm_policies.lock().unwrap().push(desc.policy);
        self.inner.gemm(desc)
    }

    fn transpose<T: Scalar>(&self, desc: TransposeDescriptor<'_, T>) -> Result<(), BackendError> {
        self.transpose_policies.lock().unwrap().push(desc.policy);
        self.inner.transpose(desc)
    }

    fn svd<T: Scalar>(&self, desc: SvdDescriptor<'_, T>) -> Result<(), BackendError> {
        self.svd_policies.lock().unwrap().push(desc.policy);
        self.inner.svd(desc)
    }

    fn qr<T: Scalar>(&self, desc: QrDescriptor<'_, T>) -> Result<(), BackendError> {
        self.qr_policies.lock().unwrap().push(desc.policy);
        self.inner.qr(desc)
    }

    fn lq<T: Scalar>(&self, desc: LqDescriptor<'_, T>) -> Result<(), BackendError> {
        self.lq_policies.lock().unwrap().push(desc.policy);
        self.inner.lq(desc)
    }

    fn eigh<T: Scalar>(&self, desc: EighDescriptor<'_, T>) -> Result<(), BackendError> {
        self.eigh_policies.lock().unwrap().push(desc.policy);
        self.inner.eigh(desc)
    }

    fn tridiag_eigh<T: Scalar>(
        &self,
        desc: TridiagEighDescriptor<'_, T>,
    ) -> Result<(), BackendError> {
        self.tridiag_eigh_policies.lock().unwrap().push(desc.policy);
        self.inner.tridiag_eigh(desc)
    }

    fn eig<T: Scalar>(&self, desc: EigDescriptor<'_, T>) -> Result<(), BackendError> {
        self.eig_policies.lock().unwrap().push(desc.policy);
        self.inner.eig(desc)
    }

    fn solve<T: Scalar>(&self, desc: SolveDescriptor<'_, T>) -> Result<(), BackendError> {
        self.solve_policies.lock().unwrap().push(desc.policy);
        self.inner.solve(desc)
    }

    // The par_for_* overrides answer Sequential, as the trait defaults do.
    // The tests that exercise `svd_block_sparse(..)` etc. call the BSp
    // default wrapper, which hardcodes Sequential without consulting
    // par_for_*, so Sequential matches the BSp wrapper's intent. Tests for the
    // expert wrapper pass policy explicitly.

    fn par_for_svd(&self, m: usize, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Svd { m, n })
    }

    fn par_for_qr(&self, m: usize, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Qr { m, n })
    }

    fn par_for_lq(&self, m: usize, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Lq { m, n })
    }

    fn par_for_eigh(&self, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Eigh { n })
    }

    fn par_for_eig(&self, n: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Eig { n })
    }

    fn par_for_solve(&self, n: usize, nrhs: usize) -> ExecPolicy {
        self.record_query(PolicyQuery::Solve { n, nrhs })
    }
}

/// Test-only backend that returns `MemoryOrder::RowMajor` from
/// `preferred_order()` so RM-only branches in layout-aware ops can be
/// exercised. The production `NativeBackend` is column-major, leaving the
/// RM branch otherwise unreachable from tests.
///
/// All kernels delegate to the inner `NativeBackend`. GEMM and transpose
/// honor the descriptor's `order` field for both `RowMajor` and
/// `ColumnMajor`. SVD serves a `RowMajor` descriptor by running the inner
/// column-major SVD on the transpose, as its `svd` impl below explains.
/// The rest of the decomposition family (QR, LQ, eigh, tridiag_eigh, eig,
/// solve) is column-major only, so a descriptor constructed with
/// `order: MemoryOrder::RowMajor` and dispatched through this wrapper returns
/// `BackendError::InvalidArgument`. Callers must pass descriptors and
/// buffers consistent with the memory order they expect.
pub(crate) struct RowMajorBackend {
    inner: NativeBackend,
}

impl RowMajorBackend {
    pub(crate) fn new() -> Self {
        Self {
            inner: NativeBackend::new(),
        }
    }
}

impl ComputeBackend for RowMajorBackend {
    fn name(&self) -> &'static str {
        "row-major-test"
    }

    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }

    fn preferred_order(&self) -> MemoryOrder {
        MemoryOrder::RowMajor
    }

    fn gemm<T: Scalar>(&self, desc: GemmDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.gemm(desc)
    }

    fn transpose<T: Scalar>(&self, desc: TransposeDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.transpose(desc)
    }

    /// A row-major `m × n` buffer of `A` is the column-major `n × m` buffer
    /// of `Aᵀ`. The inner SVD of `Aᵀ = U' S V'ᴴ` gives `A = (V'ᴴ)ᵀ S U'ᵀ`,
    /// so the row-major `U` of `A` is the column-major `V'ᴴ` and the
    /// row-major `Vᴴ` of `A` is the column-major `U'`: the call swaps `m`
    /// and `n` and the `u` and `vt` buffers, with no conjugation.
    fn svd<T: Scalar>(&self, desc: SvdDescriptor<'_, T>) -> Result<(), BackendError> {
        match desc.order {
            MemoryOrder::ColumnMajor => self.inner.svd(desc),
            MemoryOrder::RowMajor => self.inner.svd(SvdDescriptor {
                m: desc.n,
                n: desc.m,
                a: desc.a,
                u: desc.vt,
                s: desc.s,
                vt: desc.u,
                order: MemoryOrder::ColumnMajor,
                policy: desc.policy,
            }),
        }
    }

    fn qr<T: Scalar>(&self, desc: QrDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.qr(desc)
    }

    fn lq<T: Scalar>(&self, desc: LqDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.lq(desc)
    }

    fn eigh<T: Scalar>(&self, desc: EighDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.eigh(desc)
    }

    fn tridiag_eigh<T: Scalar>(
        &self,
        desc: TridiagEighDescriptor<'_, T>,
    ) -> Result<(), BackendError> {
        self.inner.tridiag_eigh(desc)
    }

    fn eig<T: Scalar>(&self, desc: EigDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.eig(desc)
    }

    fn solve<T: Scalar>(&self, desc: SolveDescriptor<'_, T>) -> Result<(), BackendError> {
        self.inner.solve(desc)
    }
}

// `RecordingBackend` delegates every kernel to a full `NativeBackend`, so it
// genuinely supports both storage flavors and declares the capability exactly
// as an out-of-tree backend would (`OpsFor` is deliberately unsealed). This
// lets it be passed to the `OpsFor`-gated twins it exercises.
//
// `RowMajorBackend` deliberately does NOT declare `OpsFor`: it is a partial
// backend (its row-major decomposition paths other than SVD fail at runtime
// with `InvalidArgument` from the column-major-only inner backend), used only to force
// the row-major branch of the `pub(crate)` `*_dense` kernels, which take a plain
// `ComputeBackend`. It is never handed to a gated public twin, so claiming the
// capability would advertise support it does not have.
impl<T: Scalar> OpsFor<DenseStorage<T>> for RecordingBackend {}
impl<T: Scalar> OpsFor<BlockSparseStorage<T>> for RecordingBackend {}
