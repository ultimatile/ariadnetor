//! Linear combinations of MPOs.

use ariadnetor_core::{Scalar, all_finite};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, DenseTensorData, linear_combine};

use crate::{Mpo, TensorChain};

impl<T: Scalar> Mpo<DenseStorage<T>, DenseLayout> {
    /// The MPO of the operator `Σ_t coefs[t] · mpos[t]`. Dense only.
    ///
    /// The result is not compressed: each of its inner bond dimensions is the
    /// sum of those of `mpos`. The outer bonds of every MPO must have
    /// dimension 1, which is not checked.
    ///
    /// # Panics
    ///
    /// Panics if `mpos` is empty, if `coefs` does not hold one finite
    /// coefficient per MPO, if the MPOs have no sites or differ in length or
    /// in a physical dimension, or if two neighboring sites of an MPO
    /// disagree on the dimension of their bond.
    pub fn linear_combine(mpos: &[&Self], coefs: &[T]) -> Self {
        let first = mpos
            .first()
            .expect("Mpo::linear_combine: pass at least one MPO");
        assert_eq!(
            coefs.len(),
            mpos.len(),
            "Mpo::linear_combine: pass one coefficient per MPO"
        );
        assert!(
            all_finite(coefs),
            "Mpo::linear_combine: coefficients must be finite"
        );
        let n = first.len();
        for mpo in mpos {
            assert_eq!(
                mpo.len(),
                n,
                "Mpo::linear_combine: the MPOs must have equal lengths"
            );
            for (bond, pair) in mpo.sites().windows(2).enumerate() {
                assert_eq!(
                    pair[0].shape()[3],
                    pair[1].shape()[0],
                    "Mpo::linear_combine: the sites next to bond {bond} disagree on its dimension"
                );
            }
        }

        let sites = (0..n)
            .map(|j| {
                let order = first.site(j).order();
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
        Self::from_sites(sites)
    }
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
