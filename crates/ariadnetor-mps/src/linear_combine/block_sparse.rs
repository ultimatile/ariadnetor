//! Linear combinations of BlockSparse MPOs.

use ariadnetor_core::{MemoryOrder, Scalar};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, BlockSparseTensorData,
    DenseTensorData, QNIndex, Sector, reorder_data,
};

use super::check_arguments;
use crate::{Mpo, TensorChain};

type BlockSparseMpo<T, S> = Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>;

/// BlockSparse kernel of [`Mpo::linear_combine`].
pub(crate) fn linear_combine_bsp<T: Scalar, S: Sector>(
    mpos: &[&BlockSparseMpo<T, S>],
    coefs: &[T],
) -> BlockSparseMpo<T, S> {
    let n = check_arguments(mpos, coefs);
    for mpo in mpos {
        check_legs_within(mpo);
    }
    let sites = (0..n)
        .map(|j| {
            let sites: Vec<_> = mpos.iter().map(|mpo| mpo.site(j)).collect();
            let summed: &[usize] = match (j == 0, j + 1 == n) {
                (true, true) => &[],
                (true, false) => &[3],
                (false, true) => &[0],
                (false, false) => &[0, 3],
            };
            check_sites_agree(&sites, summed, j);
            if n == 1 {
                sum(&sites, coefs)
            } else if j == 0 {
                let scaled: Vec<_> = sites.iter().zip(coefs).map(|(s, &c)| s.scaled(c)).collect();
                direct_sum(&scaled.iter().collect::<Vec<_>>(), summed)
            } else {
                direct_sum(&sites, summed)
            }
        })
        .collect();
    Mpo::from_sites(sites)
}

/// Panics unless every site has four legs and every two neighboring sites hold
/// the same leg, in opposite directions, for the bond between them.
fn check_legs_within<T: Scalar, S: Sector>(mpo: &BlockSparseMpo<T, S>) {
    for (j, site) in mpo.sites().iter().enumerate() {
        assert_eq!(
            site.rank(),
            4,
            "Mpo::linear_combine: site {j} must have four legs"
        );
    }
    for (bond, pair) in mpo.sites().windows(2).enumerate() {
        assert!(
            pair[0].indices()[3] == pair[1].indices()[0].reversed(),
            "Mpo::linear_combine: the sites next to bond {bond} disagree on its leg"
        );
    }
}

/// Panics unless the sites at position `j` of all MPOs agree in flux, in the
/// legs outside `summed`, and in the directions of the legs in `summed`.
fn check_sites_agree<T: Scalar, S: Sector>(
    sites: &[&BlockSparseTensor<T, S>],
    summed: &[usize],
    j: usize,
) {
    let (first, rest) = sites.split_first().expect("the list is not empty");
    for site in rest {
        assert!(
            site.flux() == first.flux(),
            "Mpo::linear_combine: the MPOs must have equal fluxes on site {j}"
        );
        for (axis, (leg, expected)) in site.indices().iter().zip(first.indices()).enumerate() {
            if summed.contains(&axis) {
                assert_eq!(
                    leg.direction(),
                    expected.direction(),
                    "Mpo::linear_combine: the MPOs must have equal directions of leg {axis} on \
                     site {j}"
                );
            } else {
                assert!(
                    leg == expected,
                    "Mpo::linear_combine: the MPOs must have equal legs {axis} on site {j}"
                );
            }
        }
    }
}

/// `Σ_t coefs[t] · sites[t]` for sites of equal legs and flux.
fn sum<T: Scalar, S: Sector>(
    sites: &[&BlockSparseTensor<T, S>],
    coefs: &[T],
) -> BlockSparseTensor<T, S> {
    let first = sites[0];
    let order = first.order();
    let data = BlockSparseTensorData::from_block_fn(
        first.indices().to_vec(),
        first.flux().clone(),
        order,
        |coord, _| {
            let blocks: Vec<_> = sites.iter().map(|s| block(s, coord, order)).collect();
            DenseTensorData::linear_combine(&blocks.iter().collect::<Vec<_>>(), coefs)
                .expect("blocks of equal legs have equal shapes")
                .data()
                .to_vec()
        },
    );
    BlockSparseTensor::from_data(data)
}

/// The tensor that is block diagonal in the legs `summed`, with `sites` as its
/// diagonal blocks.
///
/// Within one charge of a summed leg, the states of `sites[t]` follow those of
/// `sites[..t]`. Two neighboring sites of the sum therefore agree on the
/// position of each state of their bond.
fn direct_sum<T: Scalar, S: Sector>(
    sites: &[&BlockSparseTensor<T, S>],
    summed: &[usize],
) -> BlockSparseTensor<T, S> {
    let first = sites[0];
    let order = first.order();
    let mut legs = first.indices().to_vec();
    for &axis in summed {
        let parts: Vec<_> = sites.iter().map(|site| &site.indices()[axis]).collect();
        legs[axis] = merged_leg(&parts);
    }
    let data = BlockSparseTensorData::from_block_fn(
        legs.clone(),
        first.flux().clone(),
        order,
        |coord, shape| {
            let mut merged = DenseTensorData::zeros_in_order(shape.to_vec(), order);
            let mut begin = vec![0; shape.len()];
            for site in sites {
                // `None` on a leg of `site` that lacks the charge of this block.
                let own: Vec<Option<usize>> = (legs.iter().zip(site.indices()))
                    .zip(&coord.0)
                    .map(|((leg, own), &b)| {
                        let charge = leg.sector(b);
                        own.blocks().binary_search_by(|(q, _)| q.cmp(charge)).ok()
                    })
                    .collect();
                if let Some(own) = own.iter().copied().collect() {
                    merged.replace_slice(&block(site, &BlockCoord(own), order), &begin);
                }
                for &axis in summed {
                    begin[axis] += own[axis].map_or(0, |b| site.indices()[axis].block_dim(b));
                }
            }
            merged.data().to_vec()
        },
    );
    BlockSparseTensor::from_data(data)
}

/// The leg that holds every charge of `legs`, with the sum of its dimensions.
fn merged_leg<S: Sector>(legs: &[&QNIndex<S>]) -> QNIndex<S> {
    let mut blocks: Vec<(S, usize)> = legs.iter().flat_map(|leg| leg.blocks().to_vec()).collect();
    blocks.sort_by(|a, b| a.0.cmp(&b.0));
    blocks.dedup_by(|next, kept| {
        let equal = next.0 == kept.0;
        if equal {
            kept.1 += next.1;
        }
        equal
    });
    QNIndex::new(blocks, legs[0].direction())
}

/// The stored block of `site` at `coord`, in the memory order `order`.
fn block<T: Scalar, S: Sector>(
    site: &BlockSparseTensor<T, S>,
    coord: &BlockCoord,
    order: MemoryOrder,
) -> DenseTensorData<T> {
    let data = site.block_data(coord).expect("the block is allowed");
    let shape = site.block_shape(coord).expect("the block is allowed");
    reorder_data(
        &DenseTensorData::from_raw_parts(data.to_vec(), shape, site.order()),
        order,
    )
}
