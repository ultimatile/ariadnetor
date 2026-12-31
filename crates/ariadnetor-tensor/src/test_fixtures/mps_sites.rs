//! Random site tensors of a BlockSparse MPS.

use super::legs;
use crate::block_sparse::Direction;
use crate::{BlockSparseTensor, Scalar, Sector};

/// Site tensors of a BlockSparse MPS with elements drawn by `draw`.
///
/// Site `j` has the legs `(bonds[j], Out)`, `(phys[j], Out)` and
/// `(bonds[j + 1], In)` and the flux `flux(j)`. The elements are drawn site by
/// site, each site in storage order.
///
/// # Panics
///
/// Panics unless `bonds` holds one sector list per site boundary, the outer
/// ones included: `bonds.len() == phys.len() + 1`.
pub fn random_mps_sites<T: Scalar, S: Sector>(
    phys: &[Vec<(S, usize)>],
    bonds: &[Vec<(S, usize)>],
    flux: impl Fn(usize) -> S,
    mut draw: impl FnMut() -> T,
) -> Vec<BlockSparseTensor<T, S>> {
    assert_eq!(bonds.len(), phys.len() + 1, "one bond per site boundary");
    phys.iter()
        .zip(bonds.windows(2))
        .enumerate()
        .map(|(j, (phys, bond))| {
            let indices = legs([
                (bond[0].clone(), Direction::Out),
                (phys.clone(), Direction::Out),
                (bond[1].clone(), Direction::In),
            ]);
            BlockSparseTensor::from_block_fn(indices, flux(j), |_, shape| {
                (0..shape.iter().product()).map(|_| draw()).collect()
            })
        })
        .collect()
}
