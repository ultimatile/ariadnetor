use ariadnetor_core::backend::{
    ComputeBackend, ExecPolicy, MemoryOrder, QrDescriptor, SvdDescriptor,
};
use ariadnetor_core::{Scalar, scale_safe_norm};
use ariadnetor_tensor::{ComputeBackendTensorExt, DenseTensor, DenseTensorData};
use num_traits::{ToPrimitive, Zero};

use crate::error::LinalgError;
use crate::reorder_route::reorder_via_backend;

/// Result of a thin SVD decomposition: `(U, S, Vt)`.
///
/// - `U`: Left singular vectors
/// - `S`: Singular values (real-valued, descending)
/// - `Vt`: Right singular vectors transposed
pub type SvdResult<T> = (
    DenseTensor<T>,
    DenseTensor<<T as Scalar>::Real>,
    DenseTensor<T>,
);

/// Internal kernel form of [`SvdResult`] operating on joined
/// [`DenseTensorData<T>`].
pub(crate) type SvdResultDense<T> = (
    DenseTensorData<T>,
    DenseTensorData<<T as Scalar>::Real>,
    DenseTensorData<T>,
);

/// Result of a truncated SVD decomposition: `(U, S, Vt, trunc_err)`.
///
/// - `U`: Left singular vectors (truncated)
/// - `S`: Singular values (real-valued, descending, truncated)
/// - `Vt`: Right singular vectors transposed (truncated)
/// - `trunc_err`: Truncation error -- Frobenius norm of discarded singular values
pub type TruncSvdResult<T> = (
    DenseTensor<T>,
    DenseTensor<<T as Scalar>::Real>,
    DenseTensor<T>,
    <T as Scalar>::Real,
);

/// Internal kernel form of [`TruncSvdResult`] operating on joined
/// [`DenseTensorData<T>`].
pub(crate) type TruncSvdResultDense<T> = (
    DenseTensorData<T>,
    DenseTensorData<<T as Scalar>::Real>,
    DenseTensorData<T>,
    <T as Scalar>::Real,
);

/// Parameters for truncated SVD.
///
/// Controls bond dimension via maximum rank (`chi_max`) and/or
/// target truncation error (`target_trunc_err`). When both are set,
/// the stricter (smaller) bound applies.
///
/// The truncated SVD returns [`LinalgError::InvalidArgument`] for
/// parameters [`validate`](Self::validate) rejects.
#[derive(Debug, Clone)]
pub struct TruncSvdParams {
    /// Maximum number of singular values to keep.
    pub chi_max: Option<usize>,
    /// Bound on the discarded singular values.
    pub target_trunc_err: Option<TruncErrTarget>,
}

impl TruncSvdParams {
    /// Check that `chi_max` is not `Some(0)` and that the target's value is
    /// finite and non-negative.
    ///
    /// # Errors
    ///
    /// [`LinalgError::InvalidArgument`] naming the first parameter that
    /// fails.
    pub fn validate(&self) -> Result<(), LinalgError> {
        if self.chi_max == Some(0) {
            return Err(LinalgError::InvalidArgument(
                "chi_max must be at least 1".into(),
            ));
        }
        if let Some(target) = self.target_trunc_err {
            let value = target.value();
            if !(value.is_finite() && value >= 0.0) {
                return Err(LinalgError::InvalidArgument(format!(
                    "target_trunc_err must be finite and non-negative, got {target:?}"
                )));
            }
        }
        Ok(())
    }
}

mod lq;
mod trunc_target;
pub use lq::LqResult;
pub(crate) use lq::{lq_dense, lq_with_policy_dense};
pub use trunc_target::TruncErrTarget;
pub(crate) use trunc_target::kept_by_target;

/// Reshape tensor to 2D (m x n) using row-major axis merge, then convert to target order.
///
/// For rank > 2 tensors, direct column-major flattening merges axes in
/// column-major order, which differs from the standard mathematical reshape.
/// This function ensures row-major merge semantics regardless of input layout.
pub(super) fn reshape_for_backend<T: Scalar>(
    backend: &impl ComputeBackend,
    tensor: &DenseTensorData<T>,
    m: usize,
    n: usize,
    order: MemoryOrder,
) -> Result<DenseTensorData<T>, LinalgError> {
    // Reorder to RowMajor layout, reshape to 2D, then reorder to backend order
    let rm = reorder_via_backend(backend, tensor, MemoryOrder::RowMajor)?;
    let mat_2d =
        DenseTensorData::from_raw_parts(rm.data().to_vec(), vec![m, n], MemoryOrder::RowMajor);
    // mat_2d data is in RowMajor; convert to backend's preferred order
    reorder_via_backend(backend, &mat_2d, order)
}

/// Internal kernel for the SVD operation on the joined
/// [`DenseTensorData<T>`] form.
pub(crate) fn svd_dense<T: Scalar>(
    backend: &impl ComputeBackend,
    tensor: &DenseTensorData<T>,
    nrow: usize,
) -> Result<SvdResultDense<T>, LinalgError> {
    let (m, n) = if nrow == 0 || nrow >= tensor.rank() {
        (0, 0)
    } else {
        let m: usize = tensor.shape()[..nrow].iter().product();
        let n: usize = tensor.shape()[nrow..].iter().product();
        (m, n)
    };
    let policy = backend.par_for_svd(m, n);
    svd_with_policy_dense(backend, tensor, nrow, policy)
}

/// Internal kernel for the dense SVD with a caller-specified execution policy,
/// on the joined [`DenseTensorData<T>`] form. The public entry is the
/// tensor-keyed [`expert::svd`](crate::expert::svd); the auto-policy entry
/// [`svd`](crate::svd) wraps [`svd_dense`], which consults `backend.par_for_svd`.
pub(crate) fn svd_with_policy_dense<T: Scalar>(
    backend: &impl ComputeBackend,
    tensor: &DenseTensorData<T>,
    nrow: usize,
    policy: ExecPolicy,
) -> Result<SvdResultDense<T>, LinalgError> {
    let shape = tensor.shape();
    let rank = tensor.rank();

    if nrow == 0 || nrow >= rank {
        return Err(LinalgError::InvalidArgument(format!(
            "nrow must satisfy 1 <= nrow < rank, got nrow={nrow} for rank={rank}"
        )));
    }

    let order = backend.preferred_order();
    let m: usize = shape[..nrow].iter().product();
    let n: usize = shape[nrow..].iter().product();
    let k = m.min(n);

    // Reshape to 2D using row-major merge (standard mathematical convention),
    // then convert to the backend's preferred order.
    let mat_2d = reshape_for_backend(backend, tensor, m, n, order)?;

    let mut u_data = vec![T::zero(); m * k];
    let mut s_data = vec![T::Real::zero(); k];
    let mut vt_data = vec![T::zero(); k * n];

    let desc = SvdDescriptor {
        m,
        n,
        a: mat_2d.data(),
        u: &mut u_data,
        s: &mut s_data,
        vt: &mut vt_data,
        order,
        policy,
    };

    backend.svd(desc)?;

    let u_tensor = backend.make_tensor(u_data, vec![m, k]);
    let s_tensor = DenseTensorData::from_raw_parts(s_data, vec![k], order);
    let vt_tensor = backend.make_tensor(vt_data, vec![k, n]);

    Ok((u_tensor, s_tensor, vt_tensor))
}

/// Internal kernel for the truncated SVD operation on the joined
/// [`DenseTensorData<T>`] form.
pub(crate) fn trunc_svd_dense<T: Scalar>(
    backend: &impl ComputeBackend,
    tensor: &DenseTensorData<T>,
    nrow: usize,
    params: &TruncSvdParams,
) -> Result<TruncSvdResultDense<T>, LinalgError> {
    let (m, n) = if nrow == 0 || nrow >= tensor.rank() {
        (0, 0)
    } else {
        let m: usize = tensor.shape()[..nrow].iter().product();
        let n: usize = tensor.shape()[nrow..].iter().product();
        (m, n)
    };
    let policy = backend.par_for_svd(m, n);
    trunc_svd_with_policy_dense(backend, tensor, nrow, params, policy)
}

/// Internal kernel for the dense truncated SVD with a caller-specified
/// execution policy, on the joined [`DenseTensorData<T>`] form. The public
/// entry is the tensor-keyed [`expert::trunc_svd`](crate::expert::trunc_svd);
/// the auto-policy entry [`trunc_svd`](crate::trunc_svd) wraps
/// [`trunc_svd_dense`], which consults `backend.par_for_svd`.
pub(crate) fn trunc_svd_with_policy_dense<T: Scalar>(
    backend: &impl ComputeBackend,
    tensor: &DenseTensorData<T>,
    nrow: usize,
    params: &TruncSvdParams,
    policy: ExecPolicy,
) -> Result<TruncSvdResultDense<T>, LinalgError> {
    params.validate()?;
    let (u_full, s_full, vt_full) = svd_with_policy_dense(backend, tensor, nrow, policy)?;

    let shape = tensor.shape();
    let m: usize = shape[..nrow].iter().product();
    let n: usize = shape[nrow..].iter().product();
    let k_full = m.min(n);

    // Determine how many singular values to keep
    let mut chi = k_full;

    // Apply chi_max bound
    if let Some(chi_max) = params.chi_max {
        chi = chi.min(chi_max);
    }

    // S is always 1D -- data() works for any 1D contiguous tensor
    let s_data = s_full.data();

    // Apply target_trunc_err bound: keep the largest singular values
    // such that the norm of discarded values stays within the threshold.
    // Widening each value to f64 keeps the comparison against the user's
    // f64 target free of precision loss in the real type.
    if let Some(target) = params.target_trunc_err {
        let chi_err = kept_by_target(k_full, |i| s_data[i].to_f64().unwrap(), target);
        // Keep at least one singular value even with an aggressive target,
        // but none of an empty spectrum: `chi` is already at most `k_full`.
        chi = chi.min(chi_err.max(1));
    }

    if chi == k_full {
        // No truncation needed
        return Ok((u_full, s_full, vt_full, T::Real::zero()));
    }

    // Compute truncation error: Frobenius norm of discarded singular values,
    // accumulated scale-safely so it stays finite where a naive sum of squares
    // would saturate to inf (or underflow to zero) at extreme singular-value
    // magnitudes.
    let trunc_err = scale_safe_norm(s_data[chi..].iter().copied());

    // Truncate S: [k_full] -> [chi]
    let s_trunc: Vec<T::Real> = s_data[..chi].to_vec();

    // Truncate U: [m, k_full] -> [m, chi], and Vt: [k_full, n] -> [chi, n],
    // each in the order its buffer is stored in.
    let (u_order, vt_order) = (u_full.order(), vt_full.order());
    let u_trunc = truncate_cols(u_full.data(), m, k_full, chi, u_order);
    let vt_trunc = truncate_rows(vt_full.data(), k_full, n, chi, vt_order);

    let u_tensor = DenseTensorData::from_raw_parts(u_trunc, vec![m, chi], u_order);
    let s_tensor = DenseTensorData::from_raw_parts(s_trunc, vec![chi], s_full.order());
    let vt_tensor = DenseTensorData::from_raw_parts(vt_trunc, vec![chi, n], vt_order);

    Ok((u_tensor, s_tensor, vt_tensor, trunc_err))
}

/// Keep the first `k_t` columns of an `m × k_f` matrix.
///
/// `data` holds the `m × k_f` matrix in `order`, and `k_t <= k_f`.
pub(crate) fn truncate_cols<T: Scalar>(
    data: &[T],
    m: usize,
    k_f: usize,
    k_t: usize,
    order: MemoryOrder,
) -> Vec<T> {
    assert_eq!(data.len(), m * k_f, "data is not an m × k_f matrix");
    assert!(k_t <= k_f, "cannot keep {k_t} of {k_f} columns");
    match order {
        MemoryOrder::RowMajor => {
            let mut buf = vec![T::zero(); m * k_t];
            for r in 0..m {
                buf[r * k_t..(r + 1) * k_t].copy_from_slice(&data[r * k_f..r * k_f + k_t]);
            }
            buf
        }
        MemoryOrder::ColumnMajor => data[..k_t * m].to_vec(),
    }
}

/// Keep the first `k_t` rows of a `k_f × n` matrix.
///
/// `data` holds the `k_f × n` matrix in `order`, and `k_t <= k_f`.
pub(crate) fn truncate_rows<T: Scalar>(
    data: &[T],
    k_f: usize,
    n: usize,
    k_t: usize,
    order: MemoryOrder,
) -> Vec<T> {
    assert_eq!(data.len(), k_f * n, "data is not a k_f × n matrix");
    assert!(k_t <= k_f, "cannot keep {k_t} of {k_f} rows");
    match order {
        MemoryOrder::RowMajor => data[..k_t * n].to_vec(),
        MemoryOrder::ColumnMajor => {
            let mut buf = vec![T::zero(); k_t * n];
            for c in 0..n {
                buf[c * k_t..(c + 1) * k_t].copy_from_slice(&data[c * k_f..c * k_f + k_t]);
            }
            buf
        }
    }
}

/// Result of a thin QR decomposition: `(Q, R)`.
///
/// - `Q`: Orthogonal/unitary matrix, shape `[m, k]` where `k = min(m, n)`
/// - `R`: Upper triangular matrix, shape `[k, n]`
pub type QrResult<T> = (DenseTensor<T>, DenseTensor<T>);

/// Internal kernel form of [`QrResult`] operating on joined
/// [`DenseTensorData<T>`].
pub(crate) type QrResultDense<T> = (DenseTensorData<T>, DenseTensorData<T>);

/// Internal kernel for the QR operation on the joined
/// [`DenseTensorData<T>`] form.
pub(crate) fn qr_dense<T: Scalar>(
    backend: &impl ComputeBackend,
    tensor: &DenseTensorData<T>,
    nrow: usize,
) -> Result<QrResultDense<T>, LinalgError> {
    let (m, n) = if nrow == 0 || nrow >= tensor.rank() {
        (0, 0)
    } else {
        let m: usize = tensor.shape()[..nrow].iter().product();
        let n: usize = tensor.shape()[nrow..].iter().product();
        (m, n)
    };
    let policy = backend.par_for_qr(m, n);
    qr_with_policy_dense(backend, tensor, nrow, policy)
}

/// Internal kernel for the dense QR with a caller-specified execution policy,
/// on the joined [`DenseTensorData<T>`] form. The public entry is the
/// tensor-keyed [`expert::qr`](crate::expert::qr); the auto-policy entry
/// [`qr`](crate::qr) wraps [`qr_dense`], which consults `backend.par_for_qr`.
pub(crate) fn qr_with_policy_dense<T: Scalar>(
    backend: &impl ComputeBackend,
    tensor: &DenseTensorData<T>,
    nrow: usize,
    policy: ExecPolicy,
) -> Result<QrResultDense<T>, LinalgError> {
    let shape = tensor.shape();
    let rank = tensor.rank();

    if nrow == 0 || nrow >= rank {
        return Err(LinalgError::InvalidArgument(format!(
            "nrow must satisfy 1 <= nrow < rank, got nrow={nrow} for rank={rank}"
        )));
    }

    let order = backend.preferred_order();
    let m: usize = shape[..nrow].iter().product();
    let n: usize = shape[nrow..].iter().product();
    let k = m.min(n);

    let mat_2d = reshape_for_backend(backend, tensor, m, n, order)?;

    let mut q_data = vec![T::zero(); m * k];
    let mut r_data = vec![T::zero(); k * n];

    let desc = QrDescriptor {
        m,
        n,
        a: mat_2d.data(),
        q: &mut q_data,
        r: &mut r_data,
        order,
        policy,
    };

    backend.qr(desc)?;

    let q_tensor = backend.make_tensor(q_data, vec![m, k]);
    let r_tensor = backend.make_tensor(r_data, vec![k, n]);

    Ok((q_tensor, r_tensor))
}

#[cfg(test)]
mod tests;
