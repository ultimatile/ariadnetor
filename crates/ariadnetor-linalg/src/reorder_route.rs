//! Route a cross-order memory reorder through the backend transpose.
//!
//! The linalg row-major sandwich normalizes operands across memory order with
//! `ariadnetor_tensor::reorder_data`, a backend-less per-element loop. A
//! cross-order reorder at fixed logical shape is a physical axis-reversal
//! permutation, so the backend transpose computes the same bytes with the
//! backend's blocked kernel (strided-perm on the native backend).

use ariadnetor_core::Scalar;
use ariadnetor_core::backend::{ComputeBackend, MemoryOrder, TransposeDescriptor};
use ariadnetor_tensor::{DenseLayout, DenseTensorData};

use crate::error::LinalgError;

/// Convert `tensor` to memory order `to` at fixed logical shape, routing the
/// conversion through `backend.transpose`.
///
/// A reorder from `from` to the opposite order keeps the logical index but
/// moves each element from its `from`-layout slot to its `to`-layout slot —
/// exactly `backend.transpose` with the reverse permutation and the SOURCE
/// order. On the native backend that path is the blocked strided-perm copy,
/// which can parallelize, where `reorder_data` is always a sequential
/// per-element loop. The transpose emits
/// the buffer for the reversed shape; it is re-wrapped under the original
/// logical shape and `to`, which is byte-identical to `reorder_data(tensor, to)`.
///
/// Rank ≤ 1 and `from == to` need no data movement and skip the transpose.
pub(crate) fn reorder_via_backend<T: Scalar>(
    backend: &impl ComputeBackend,
    tensor: &DenseTensorData<T>,
    to: MemoryOrder,
) -> Result<DenseTensorData<T>, LinalgError> {
    let from = tensor.order();
    if from == to {
        return Ok(tensor.clone());
    }
    let shape = tensor.shape().to_vec();
    // A rank-0 / rank-1 tensor has one byte layout shared by both orders, so
    // re-tag the order by cloning the Arc-backed storage (zero-copy) rather
    // than moving data.
    if shape.len() <= 1 {
        return Ok(DenseTensorData::new(
            tensor.storage().clone(),
            DenseLayout::new(shape, to),
        ));
    }
    let total = tensor.len();
    if total == 0 {
        return Ok(DenseTensorData::from_raw_parts(Vec::new(), shape, to));
    }
    let perm: Vec<usize> = (0..shape.len()).rev().collect();
    let policy = backend.par_for_transpose(&shape);
    let mut output = vec![T::zero(); total];
    backend.transpose(TransposeDescriptor {
        input: tensor.data(),
        output: &mut output,
        shape: &shape,
        perm: &perm,
        order: from,
        conj: false,
        policy,
    })?;
    Ok(DenseTensorData::from_raw_parts(output, shape, to))
}

#[cfg(test)]
mod tests;
