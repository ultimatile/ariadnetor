//! Random BlockSparse tensors with a caller-supplied element distribution.

use super::legs;
use crate::block_sparse::{Direction, QNIndex};
use crate::{BlockSparseTensor, Scalar, Sector};

/// BlockSparse tensor whose stored elements are drawn by `draw`, in storage
/// order.
pub fn random_bsp<T: Scalar, S: Sector>(
    indices: Vec<QNIndex<S>>,
    flux: S,
    mut draw: impl FnMut() -> T,
) -> BlockSparseTensor<T, S> {
    BlockSparseTensor::from_block_fn(indices, flux, |_, shape| {
        (0..shape.iter().product()).map(|_| draw()).collect()
    })
}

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
            random_bsp(indices, flux(j), &mut draw)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::random_mps_sites;
    use crate::U1Sector;

    #[test]
    #[should_panic(expected = "one bond per site boundary")]
    fn random_mps_sites_rejects_a_missing_outer_bond() {
        let leg = vec![(U1Sector(0), 1)];
        random_mps_sites(
            &vec![leg.clone(); 2],
            &vec![leg; 2],
            |_| U1Sector(0),
            || 1.0,
        );
    }
}
