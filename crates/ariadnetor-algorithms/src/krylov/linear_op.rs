//! The operator contract the Krylov solvers drive.

use ariadnetor_core::Scalar;
use ariadnetor_tensor::DenseTensor;

/// A Hermitian linear operator on a flat vector of length `dim`.
///
/// The Krylov solvers only ever need to apply the operator to a
/// vector — they never inspect matrix elements directly. Closures of
/// type `Fn(&DenseTensor<T>) -> DenseTensor<T>` automatically
/// implement this trait via the blanket impl.
pub trait LinearOp<T: Scalar> {
    /// Apply the operator to `v`, returning `H · v`.
    fn apply(&self, v: &DenseTensor<T>) -> DenseTensor<T>;
}

impl<T, F> LinearOp<T> for F
where
    T: Scalar,
    F: Fn(&DenseTensor<T>) -> DenseTensor<T>,
{
    fn apply(&self, v: &DenseTensor<T>) -> DenseTensor<T> {
        self(v)
    }
}
