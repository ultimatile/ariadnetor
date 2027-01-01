//! Linear combinations of MPOs.

use ariadnetor_core::{Scalar, all_finite};
use ariadnetor_tensor::{
    DenseLayout, DenseStorage, DenseTensor, DenseTensorData, Storage, StorageFor, TensorLayout,
    linear_combine,
};

use crate::chain::assert_bonds_match;
use crate::{Mpo, TensorChain};

mod block_sparse;
pub(crate) use block_sparse::linear_combine_bsp;

/// Dense kernel of [`Mpo::linear_combine`].
pub(crate) fn linear_combine_dense<T: Scalar>(
    mpos: &[&Mpo<DenseStorage<T>, DenseLayout>],
    coefs: &[T],
) -> Mpo<DenseStorage<T>, DenseLayout> {
    let n = check_arguments(mpos, coefs);
    for mpo in mpos {
        assert_bonds_match(*mpo, "Mpo::linear_combine");
    }

    let sites = (0..n)
        .map(|j| {
            let order = mpos[0].site(j).order();
            let sites: Vec<DenseTensor<T>> = mpos
                .iter()
                .map(|mpo| mpo.site(j).reordered(order))
                .collect();
            match (j == 0, j + 1 == n) {
                (true, true) => linear_combine(&sites.iter().collect::<Vec<_>>(), coefs)
                    .expect("Mpo::linear_combine: the sites must have equal shapes"),
                (true, false) => {
                    let scaled = sites.iter().zip(coefs).map(|(s, &c)| s.scaled(c));
                    join(scaled.map(|s| s.data().clone()), 3)
                }
                (false, true) => join(sites.iter().map(|s| s.data().clone()), 0),
                (false, false) => join(block_rows(&sites), 0),
            }
        })
        .collect();
    Mpo::from_sites(sites)
}

/// Panics unless `mpos` is a non-empty list of MPOs of equal length, each site
/// of which has four legs, and `coefs` holds one finite coefficient per MPO.
/// Returns the length.
fn check_arguments<T, St, L>(mpos: &[&Mpo<St, L>], coefs: &[T]) -> usize
where
    T: Scalar,
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    let n = mpos
        .first()
        .expect("Mpo::linear_combine: pass at least one MPO")
        .len();
    assert_eq!(
        coefs.len(),
        mpos.len(),
        "Mpo::linear_combine: pass one coefficient per MPO"
    );
    assert!(
        all_finite(coefs),
        "Mpo::linear_combine: coefficients must be finite"
    );
    for mpo in mpos {
        assert_eq!(
            mpo.len(),
            n,
            "Mpo::linear_combine: the MPOs must have equal lengths"
        );
        for (j, site) in mpo.sites().iter().enumerate() {
            assert_eq!(
                site.rank(),
                4,
                "Mpo::linear_combine: site {j} must have four legs"
            );
        }
    }
    n
}

/// The block rows of the block-diagonal matrix in the bond indices whose
/// diagonal blocks are `sites`.
fn block_rows<T: Scalar>(sites: &[DenseTensor<T>]) -> impl Iterator<Item = DenseTensorData<T>> {
    let total: usize = sites.iter().map(|s| s.shape()[3]).sum();
    sites.iter().scan(0, move |before, s| {
        let width = s.shape()[3];
        let after = total - *before - width;
        let row = s.data().expand(&[(0, 0), (0, 0), (0, 0), (*before, after)]);
        *before += width;
        Some(row)
    })
}

fn join<T: Scalar>(
    blocks: impl Iterator<Item = DenseTensorData<T>>,
    axis: usize,
) -> DenseTensor<T> {
    let blocks: Vec<_> = blocks.collect();
    DenseTensor::from_data(DenseTensorData::concatenate(
        &blocks.iter().collect::<Vec<_>>(),
        axis,
    ))
}
