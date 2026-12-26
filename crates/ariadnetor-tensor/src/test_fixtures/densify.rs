//! BlockSparse densify / template helpers: densify a `BlockSparseTensor` to a
//! `DenseTensor`, build per-template-block flat offset tables, and convert
//! back and forth between flat-template-aware vectors and Dense rank-4
//! tensors in the global shape.

use crate::MemoryOrder;
use crate::{
    BlockSparseTensor, ComputeBackendTensorExt, DenseTensor, DenseTensorData, Host, Scalar, Sector,
    U1Sector, flat_index,
};

/// Densify a BlockSparse tensor into a `DenseTensor` of the same shape and
/// memory order, zero wherever no block is stored.
///
/// Along each leg the sectors keep their stored order, so an entry of a
/// block lies at its index within the block plus the extents of the leg's
/// earlier sectors.
pub fn densify_bsp<T: Scalar, S: Sector>(bsp: &BlockSparseTensor<T, S>) -> DenseTensor<T> {
    let order = bsp.data().order();
    let global_dims: Vec<usize> = bsp.shape().to_vec();
    let total: usize = global_dims.iter().product();
    let mut out = vec![T::zero(); total];
    let rank = global_dims.len();
    let prefix_offsets: Vec<Vec<usize>> = bsp
        .indices()
        .iter()
        .map(|idx| {
            let mut acc = 0usize;
            (0..idx.num_blocks())
                .map(|b| {
                    let cur = acc;
                    acc += idx.block_dim(b);
                    cur
                })
                .collect()
        })
        .collect();
    for meta in bsp.block_metas() {
        let coord = &meta.coord;
        let block_shape = bsp.block_shape(coord).expect("allowed block");
        let block_data = bsp.block_data(coord).expect("allowed block");
        let offsets: Vec<usize> = (0..rank)
            .map(|axis| prefix_offsets[axis][coord.0[axis]])
            .collect();
        let block_total: usize = block_shape.iter().product();
        let mut local = vec![0_usize; rank];
        for _ in 0..block_total {
            let global: Vec<usize> = offsets.iter().zip(&local).map(|(o, l)| o + l).collect();
            out[flat_index(&global, &global_dims, order)] =
                block_data[flat_index(&local, &block_shape, order)];
            for axis in (0..rank).rev() {
                local[axis] += 1;
                if local[axis] < block_shape[axis] {
                    break;
                }
                local[axis] = 0;
            }
        }
    }
    DenseTensor::from_data(DenseTensorData::from_raw_parts(out, global_dims, order))
}

/// Prefix-sum offsets into a template-flat buffer: one entry per block
/// giving its start, plus a trailing entry holding the total length.
pub fn template_block_offsets(template: &BlockSparseTensor<f64, U1Sector>) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(template.num_blocks() + 1);
    let mut running = 0_usize;
    for meta in template.block_metas() {
        offsets.push(running);
        running += template
            .block_shape(&meta.coord)
            .expect("template block")
            .iter()
            .product::<usize>();
    }
    offsets.push(running);
    offsets
}

/// Build a zeroed rank-4 two-site `psi` template from a neighboring MPS
/// pair, taking the outer legs of each site and the fused flux.
pub fn template_from_mps_pair(
    mps_i: &BlockSparseTensor<f64, U1Sector>,
    mps_ip1: &BlockSparseTensor<f64, U1Sector>,
) -> BlockSparseTensor<f64, U1Sector> {
    let psi_indices = vec![
        mps_i.indices()[0].clone(),
        mps_i.indices()[1].clone(),
        mps_ip1.indices()[1].clone(),
        mps_ip1.indices()[2].clone(),
    ];
    let psi_flux = mps_i.flux().fuse(mps_ip1.flux());
    BlockSparseTensor::<f64, U1Sector>::zeros(psi_indices, psi_flux)
}

/// Densified rank-4 → flat-template-aware vec. Used to build the
/// "expected" output of the BlockSparse matvec given a Dense matvec
/// applied to densified inputs.
pub fn dense_to_template_flat(
    dense: &DenseTensor<f64>,
    template: &BlockSparseTensor<f64, U1Sector>,
) -> Vec<f64> {
    let global_dims: Vec<usize> = dense.shape().to_vec();
    let rank = global_dims.len();
    let prefix_offsets: Vec<Vec<usize>> = template
        .indices()
        .iter()
        .map(|idx| {
            let mut acc = 0usize;
            (0..idx.num_blocks())
                .map(|b| {
                    let cur = acc;
                    acc += idx.block_dim(b);
                    cur
                })
                .collect()
        })
        .collect();
    let dense_rm = dense.reordered(MemoryOrder::RowMajor);
    let dense_data = dense_rm.data_slice();
    let block_offsets = template_block_offsets(template);
    let total_dim = *block_offsets.last().unwrap_or(&0);
    let mut flat = vec![0.0_f64; total_dim];
    for (k, meta) in template.block_metas().iter().enumerate() {
        let coord = &meta.coord;
        let block_shape = template.block_shape(coord).expect("template block");
        let offsets: Vec<usize> = (0..rank)
            .map(|axis| prefix_offsets[axis][coord.0[axis]])
            .collect();
        let lo = block_offsets[k];
        let block_total: usize = block_shape.iter().product();
        let mut local = vec![0_usize; rank];
        for _ in 0..block_total {
            let mut cm_flat = 0_usize;
            let mut stride = 1_usize;
            for axis in 0..rank {
                cm_flat += local[axis] * stride;
                stride *= block_shape[axis];
            }
            let mut g = 0_usize;
            for axis in 0..rank {
                g = g * global_dims[axis] + (offsets[axis] + local[axis]);
            }
            flat[lo + cm_flat] = dense_data[g];
            for axis in (0..rank).rev() {
                local[axis] += 1;
                if local[axis] < block_shape[axis] {
                    break;
                }
                local[axis] = 0;
            }
        }
    }
    flat
}

/// Build the dense `psi[chi_l, d_i, d_{i+1}, chi_r]` by scattering
/// a template-flat slice into the right global positions, returning
/// a Dense in CM (NativeBackend preferred order).
pub fn build_dense_psi_from_flat(
    flat: &[f64],
    template: &BlockSparseTensor<f64, U1Sector>,
) -> DenseTensor<f64> {
    let global_dims: Vec<usize> = template.shape().to_vec();
    let total: usize = global_dims.iter().product();
    let rank = global_dims.len();
    let mut cm_data = vec![0.0_f64; total];
    let prefix_offsets: Vec<Vec<usize>> = template
        .indices()
        .iter()
        .map(|idx| {
            let mut acc = 0usize;
            (0..idx.num_blocks())
                .map(|b| {
                    let cur = acc;
                    acc += idx.block_dim(b);
                    cur
                })
                .collect()
        })
        .collect();
    let block_offsets = template_block_offsets(template);
    for (k, meta) in template.block_metas().iter().enumerate() {
        let coord = &meta.coord;
        let block_shape = template.block_shape(coord).expect("template block");
        let offsets: Vec<usize> = (0..rank)
            .map(|axis| prefix_offsets[axis][coord.0[axis]])
            .collect();
        let lo = block_offsets[k];
        let block_total: usize = block_shape.iter().product();
        let mut local = vec![0_usize; rank];
        for _ in 0..block_total {
            let mut cm_flat = 0_usize;
            let mut stride = 1_usize;
            for axis in 0..rank {
                cm_flat += local[axis] * stride;
                stride *= block_shape[axis];
            }
            let mut g = 0_usize;
            let mut g_stride = 1_usize;
            for axis in 0..rank {
                g += (offsets[axis] + local[axis]) * g_stride;
                g_stride *= global_dims[axis];
            }
            cm_data[g] = flat[lo + cm_flat];
            for axis in (0..rank).rev() {
                local[axis] += 1;
                if local[axis] < block_shape[axis] {
                    break;
                }
                local[axis] = 0;
            }
        }
    }
    Host::shared().dense(cm_data, global_dims)
}

#[cfg(test)]
mod tests {
    use super::densify_bsp;
    use crate::test_fixtures::legs;
    use crate::{BlockCoord, BlockSparseTensor, BlockSparseTensorData, Direction, U1Sector};
    use crate::{MemoryOrder, flat_index};

    /// Legs `Out (0:1, 1:2)`, `Out (0:2)`, `In (0:2, 1:3)` at flux 0 store
    /// `(0, 0, 0)` of shape `[1, 2, 2]` at the origin and `(1, 0, 1)` of
    /// shape `[2, 2, 3]` at `[1, 0, 2]`. The entry of the dense tensor at
    /// `[i, j, k]` is written as `1000 + 100 i + 10 j + k`, so a misplaced entry
    /// shows, and is zero where `i` and `k` lie in different sectors.
    #[test]
    fn densify_places_wide_blocks_in_both_orders() {
        let entry = |[i, j, k]: [usize; 3]| (1000 + 100 * i + 10 * j + k) as f64;
        for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
            let mut t = BlockSparseTensorData::<f64, U1Sector>::zeros(
                legs([
                    (vec![(U1Sector(0), 1), (U1Sector(1), 2)], Direction::Out),
                    (vec![(U1Sector(0), 2)], Direction::Out),
                    (vec![(U1Sector(0), 2), (U1Sector(1), 3)], Direction::In),
                ]),
                U1Sector(0),
                order,
            );
            for (coord, shape, start) in [
                ([0, 0, 0], [1, 2, 2], [0, 0, 0]),
                ([1, 0, 1], [2, 2, 3], [1, 0, 2]),
            ] {
                let block = t.block_data_mut(&BlockCoord(coord.to_vec())).unwrap();
                assert_eq!(block.len(), shape.iter().product::<usize>());
                for i in 0..shape[0] {
                    for j in 0..shape[1] {
                        for k in 0..shape[2] {
                            block[flat_index(&[i, j, k], &shape, order)] =
                                entry([start[0] + i, start[1] + j, start[2] + k]);
                        }
                    }
                }
            }
            let dense = densify_bsp(&BlockSparseTensor::from_data(t));
            assert_eq!(dense.shape(), [3, 2, 5], "{order:?}");
            assert_eq!(dense.data().order(), order);
            for i in 0..3 {
                for j in 0..2 {
                    for k in 0..5 {
                        let expected = if (i < 1) == (k < 2) {
                            entry([i, j, k])
                        } else {
                            0.0
                        };
                        assert_eq!(dense.get([i, j, k]), expected, "{order:?} [{i}, {j}, {k}]");
                    }
                }
            }
        }
    }
}
