//! Block-sparse kernels of one two-site block.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{LinalgError, TruncSvdParams, tensordot, trunc_svd};
use ariadnetor_mps::{BraketEnvs, Mps, TensorChain};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseTensorData,
    Direction, Host, QNIndex, Sector,
};
use num_traits::One;

use super::target_factors;
use crate::correction_vector::dispatch::{Split, SplitResult};
use crate::dmrg::SweepDirection;

/// Block-sparse counterpart of [`current_block`](super::current_block).
pub(in crate::correction_vector) fn current_block<T: Scalar, S: Sector>(
    x: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    site: usize,
) -> BlockSparseTensor<T, S> {
    tensordot(
        Host::shared().as_ref(),
        x.site(site),
        x.site(site + 1),
        &[2],
        &[0],
    )
    .expect("neighboring sites share a bond")
}

/// Block-sparse counterpart of [`project`](super::project).
pub(in crate::correction_vector) fn project<T: Scalar, S: Sector>(
    envs: &BraketEnvs<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    b: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    site: usize,
) -> Result<BlockSparseTensor<T, S>, LinalgError> {
    let backend = Host::shared();
    let left = envs.left(site).expect("advanced ahead of the block");
    let right = envs.right(site + 2).expect("advanced ahead of the block");
    // left(a,w,b) × b(b,i,c) → (a,w,i,c)
    let t = tensordot(backend.as_ref(), left, b.site(site), &[2], &[0])?;
    // (a,w,i,c) × b(c,j,d) → (a,w,i,j,d)
    let t = tensordot(backend.as_ref(), &t, b.site(site + 1), &[3], &[0])?;
    // (a,w,i,j,d) × right(e,w,d) → (a,i,j,e)
    tensordot(backend.as_ref(), &t, right, &[1, 4], &[1, 2])
}

/// Block-sparse counterpart of [`split_block`](super::split_block). The two
/// targets differ in an additional leg of dimension 2 and charge zero, so the
/// singular vectors are those of each charge sector.
pub(in crate::correction_vector) fn split_block<T: Scalar, S: Sector>(
    x: &BlockSparseTensor<T, S>,
    hx: &BlockSparseTensor<T, S>,
    eta: T::Real,
    h_amplitude: T::Real,
    direction: SweepDirection,
    trunc: &TruncSvdParams,
) -> SplitResult<BlockSparseStorage<T>, BlockSparseLayout<S>, T::Real> {
    let backend = Host::shared();
    let backend = backend.as_ref();
    let dot = |a: &BlockSparseTensor<T, S>,
               b: &BlockSparseTensor<T, S>,
               legs_a: &[usize],
               legs_b: &[usize]| {
        tensordot(backend, a, b, legs_a, legs_b).expect("the contracted legs belong to one block")
    };
    let x_norm = x.norm();
    let [x_factor, hx_factor] = target_factors::<T>(x_norm, hx.norm(), eta, h_amplitude);
    let targets = [x.scaled(x_factor), hx.scaled(hx_factor)];

    let (site_i, site_ip1) = match direction {
        SweepDirection::LeftToRight => {
            let (u, ..) = trunc_svd(backend, &stack(&targets, x.rank()), 2, trunc)?;
            let center = dot(&u.dagger(), x, &[0, 1], &[0, 1]);
            (u, center)
        }
        SweepDirection::RightToLeft => {
            let (_, _, vt, _) = trunc_svd(backend, &stack(&targets, 0), 3, trunc)?;
            let center = dot(x, &vt.dagger(), &[2, 3], &[1, 2]);
            (center, vt)
        }
    };
    let kept = dot(&site_i, &site_ip1, &[2], &[0]);
    let lost =
        BlockSparseTensor::from_block_fn(x.indices().to_vec(), x.flux().clone(), |coord, _| {
            let [x, kept] = [x, &kept].map(|t| t.block_data(coord).expect("an allowed block"));
            x.iter()
                .zip(kept)
                .map(|(&x, &kept)| x + kept.scale_real(-T::Real::one()))
                .collect()
        });
    Ok(Split {
        site_i,
        site_ip1,
        trunc_err: lost.norm() / x_norm,
    })
}

/// Two tensors of equal legs and flux, told apart by a new leg at `axis`.
fn stack<T: Scalar, S: Sector>(
    tensors: &[BlockSparseTensor<T, S>; 2],
    axis: usize,
) -> BlockSparseTensor<T, S> {
    let [first, _] = tensors;
    let mut legs = first.indices().to_vec();
    legs.insert(axis, QNIndex::new(vec![(S::identity(), 2)], Direction::Out));
    BlockSparseTensor::from_block_fn(legs, first.flux().clone(), |coord, shape| {
        let mut own = coord.0.clone();
        own.remove(axis);
        let own = BlockCoord(own);
        let mut shape = shape.to_vec();
        shape[axis] = 1;
        let [a, b] = [0, 1].map(|k: usize| {
            let t = &tensors[k];
            let data = t.block_data(&own).expect("an allowed block").to_vec();
            DenseTensorData::from_raw_parts(data, shape.clone(), t.order())
        });
        DenseTensorData::concatenate(&[&a, &b], axis)
            .data()
            .to_vec()
    })
}
