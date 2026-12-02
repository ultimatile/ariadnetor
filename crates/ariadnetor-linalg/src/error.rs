//! Error types for the linalg layer.

use ariadnetor_core::backend::BackendError;
use ariadnetor_tensor::TensorError;

/// Error from a linalg operation.
///
/// Separates linalg-layer argument validation from backend-originated errors.
/// The `Backend` / `Tensor` variants are pure repackages of their child error
/// types: they add no layer context, so they forward `Display` and `source()`
/// to the inner error via `#[error(transparent)]`. Keeping the cause out of the
/// wrapper's own `Display` avoids surfacing it twice in a `source()`-walking
/// reporter (e.g. `anyhow`'s `{:#}`).
#[derive(Debug, thiserror::Error)]
pub enum LinalgError {
    /// Argument validation failed in the linalg layer.
    ///
    /// The backend was never called. Examples: nrow out of range,
    /// non-square matrix where square is required, shape mismatch.
    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    /// The backend reported an error during execution.
    #[error(transparent)]
    Backend(#[from] BackendError),

    /// An error raised by an underlying `ariadnetor-tensor` operation.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

#[cfg(test)]
mod tests;
