//! Identity MPOs.

use ariadnetor_core::Scalar;
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseLayout, DenseStorage,
    DenseTensor, Direction, QNIndex, Sector, Storage, StorageFor, Tensor, TensorLayout,
};

use crate::Mpo;

mod sealed {
    use ariadnetor_tensor::{QNIndex, Sector};

    /// Crate-private supertrait that seals [`super::IdentityLeg`] against
    /// downstream implementation.
    pub trait Sealed {}

    impl Sealed for usize {}
    impl<S: Sector> Sealed for QNIndex<S> {}
}

/// A physical leg from which [`Mpo::identity`] builds one site with elements
/// of type `T`.
pub trait IdentityLeg<T: Scalar>: sealed::Sealed {
    /// Layout of the site.
    type Layout: TensorLayout;
    /// Storage of the site.
    type Storage: Storage + StorageFor<Self::Layout>;

    /// The identity on this leg as an MPO site whose bonds have dimension 1.
    fn identity_site(&self) -> Tensor<Self::Storage, Self::Layout>;
}

impl<T: Scalar> IdentityLeg<T> for usize {
    type Layout = DenseLayout;
    type Storage = DenseStorage<T>;

    fn identity_site(&self) -> DenseTensor<T> {
        let d = *self;
        assert!(
            d >= 1,
            "Mpo::identity: physical dimensions must be at least 1"
        );
        let mut w = DenseTensor::<T>::zeros(vec![1, d, d, 1]);
        for k in 0..d {
            w.set([0, k, k, 0], T::one());
        }
        w
    }
}

impl<T: Scalar, S: Sector> IdentityLeg<T> for QNIndex<S> {
    type Layout = BlockSparseLayout<S>;
    type Storage = BlockSparseStorage<T>;

    fn identity_site(&self) -> BlockSparseTensor<T, S> {
        assert!(
            self.num_blocks() >= 1,
            "Mpo::identity: physical legs must hold at least one charge"
        );
        let left = QNIndex::new(vec![(S::identity(), 1)], Direction::Out);
        let right = left.reversed();
        let legs = vec![left, self.reversed(), self.clone(), right];
        // Flux zero allows only the blocks of equal ket and bra charge, each of
        // which is an identity matrix, the same in both memory orders.
        BlockSparseTensor::from_block_fn(legs, S::identity(), |_, shape| {
            let d = shape[1];
            (0..d * d)
                .map(|k| {
                    if k % (d + 1) == 0 {
                        T::one()
                    } else {
                        T::zero()
                    }
                })
                .collect()
        })
    }
}

impl<St, L> Mpo<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    /// The identity MPO on the sites with the physical legs `legs`. All bond
    /// dimensions are 1.
    ///
    /// For a dense MPO, a leg is given by its dimension. For a block-sparse
    /// MPO, it is the physical leg of the MPS site, which becomes the bra leg;
    /// the ket leg is the same leg
    /// [`reversed`](ariadnetor_tensor::QNIndex::reversed). The bonds of a
    /// block-sparse MPO hold the identity charge, `Out` on the left of a site
    /// and `In` on its right, and every site has identity flux.
    ///
    /// # Panics
    ///
    /// Panics if `legs` is empty or contains a leg of dimension zero.
    pub fn identity<T, P>(legs: &[P]) -> Self
    where
        T: Scalar,
        P: IdentityLeg<T, Storage = St, Layout = L>,
    {
        assert!(
            !legs.is_empty(),
            "Mpo::identity: pass at least one physical leg"
        );
        Self::from_sites(legs.iter().map(P::identity_site).collect())
    }
}
