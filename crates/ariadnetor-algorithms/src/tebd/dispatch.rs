//! Chain-keyed dispatch for TEBD.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{
    expm_antihermitian_block_sparse_with_backend, expm_antihermitian_with_backend,
    expm_hermitian_block_sparse_with_backend, expm_hermitian_with_backend,
};
use ariadnetor_mps::{Mps, MpsOps, TensorChain};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseLayout, DenseStorage,
    DenseTensor, Host, Sector, Storage, StorageFor, Tensor, TensorLayout,
};
use num_traits::Zero;

use super::{TebdError, TimeStep};

/// Chain-keyed dispatch trait for TEBD.
///
/// Keyed on the [`Mps`] chain with [`MpsOps<T>`] as supertrait, whose
/// [`Storage`](MpsOps::Storage) and [`Layout`](MpsOps::Layout) name the
/// chain's own. Sealed transitively through [`MpsOps`]. The methods are the
/// steps of [`TebdStepper`](super::TebdStepper) that depend on the storage;
/// they are not called directly.
pub trait TebdOps<T: Scalar>: MpsOps<T> {
    /// The gate of `bond`: `exp(-i half term)` for a real-time step and
    /// `exp(-half term)` for an imaginary-time one, with the legs of `term`.
    /// Computed on [`Host::shared`].
    ///
    /// # Errors
    ///
    /// - [`TebdError::BondTermLegs`] if the legs of a block-sparse term do
    ///   not match its sites.
    /// - [`TebdError::GateConstruction`] if the exponential fails.
    ///
    /// # Panics
    ///
    /// Panics if the shape of `term` does not match the two sites of `bond`.
    fn bond_gate_k(
        &self,
        bond: usize,
        term: &Tensor<Self::Storage, Self::Layout>,
        time_step: TimeStep,
        half: T::Real,
    ) -> Result<Tensor<Self::Storage, Self::Layout>, TebdError>;

    /// Scale site `site` to unit norm.
    ///
    /// # Panics
    ///
    /// Panics if the site has norm zero.
    fn normalize_site_k(&mut self, site: usize);
}

/// The shape a term on `bond` must have.
pub(super) fn bond_term_shape<St, L>(psi: &Mps<St, L>, bond: usize) -> [usize; 4]
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    let d_l = psi.site(bond).shape()[1];
    let d_r = psi.site(bond + 1).shape()[1];
    [d_l, d_r, d_l, d_r]
}

/// `-i half` for a real-time step, `-half` for an imaginary-time one.
fn exponent_factor<T: Scalar>(time_step: TimeStep, half: T::Real) -> T {
    let zero = T::Real::zero();
    match time_step {
        TimeStep::Real(_) => T::from_real_imag(zero, -half),
        TimeStep::Imaginary(_) => T::from_real_imag(-half, zero),
    }
}

impl<T: Scalar> TebdOps<T> for Mps<DenseStorage<T>, DenseLayout> {
    fn bond_gate_k(
        &self,
        bond: usize,
        term: &DenseTensor<T>,
        time_step: TimeStep,
        half: T::Real,
    ) -> Result<DenseTensor<T>, TebdError> {
        let shape = bond_term_shape(self, bond);
        assert_eq!(term.shape(), shape, "shape of the term on bond {bond}");
        let backend = Host::shared();
        let backend = backend.as_ref();
        let dim = shape[0] * shape[1];
        let exponent = term
            .reshape_logical(vec![dim, dim])
            .scaled(exponent_factor::<T>(time_step, half));
        match time_step {
            TimeStep::Real(_) => expm_antihermitian_with_backend(backend, &exponent, 1),
            TimeStep::Imaginary(_) => expm_hermitian_with_backend(backend, &exponent, 1),
        }
        .map(|gate| gate.reshape_logical(shape.to_vec()))
        .map_err(|source| TebdError::GateConstruction { bond, source })
    }

    fn normalize_site_k(&mut self, site: usize) {
        self.site_mut(site).normalize();
    }
}

impl<T: Scalar, S: Sector> TebdOps<T> for Mps<BlockSparseStorage<T>, BlockSparseLayout<S>> {
    fn bond_gate_k(
        &self,
        bond: usize,
        term: &BlockSparseTensor<T, S>,
        time_step: TimeStep,
        half: T::Real,
    ) -> Result<BlockSparseTensor<T, S>, TebdError> {
        let shape = bond_term_shape(self, bond);
        assert_eq!(term.shape(), shape, "shape of the term on bond {bond}");
        let phys_l = &self.site(bond).indices()[1];
        let phys_r = &self.site(bond + 1).indices()[1];
        let expected = [
            phys_l.clone(),
            phys_r.clone(),
            phys_l.reversed(),
            phys_r.reversed(),
        ];
        // The exponential relates the legs of the term only to each other.
        if term.indices() != expected {
            return Err(TebdError::BondTermLegs {
                bond,
                expected: format!("{expected:?}"),
                found: format!("{:?}", term.indices()),
            });
        }
        let backend = Host::shared();
        let backend = backend.as_ref();
        let exponent = term.scaled(exponent_factor::<T>(time_step, half));
        match time_step {
            TimeStep::Real(_) => {
                expm_antihermitian_block_sparse_with_backend(backend, &exponent, 2)
            }
            TimeStep::Imaginary(_) => {
                expm_hermitian_block_sparse_with_backend(backend, &exponent, 2)
            }
        }
        .map_err(|source| TebdError::GateConstruction { bond, source })
    }

    fn normalize_site_k(&mut self, site: usize) {
        self.site_mut(site).data_mut().normalize();
    }
}
