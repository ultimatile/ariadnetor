//! Fixed-rank successive randomized compression of block-sparse chains.
//!
//! Read as a matrix across a cut, the product is block diagonal in the
//! charge, `A = diag(A_q)`. If `x_q` is the part of a sketch column `x` that
//! has charge `q`, then the part of `A x` that has charge `q` is `A_q x_q`.
//! So one column samples every sector, and the sketch leg keeps the parts
//! apart by holding the same columns once per charge.
//!
//! The sketch environments run from left to right, as in the dense sweep.
//! After each site, every column is divided by its norm over all sectors. The
//! space that the columns span does not depend on their norms, but which of
//! its directions a truncation keeps does, and an undivided column is a
//! product of many Gaussians, which leaves the range of the scalar on a long
//! chain.
//!
//! In the sweep from right to left, a truncated SVD across all sectors takes
//! the place of the dense QR, because the rank has to be shared out among the
//! sectors.

use std::collections::BTreeSet;

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{
    TruncSvdParams, fuse_legs_block_sparse_with_backend, permute_block_sparse_with_backend,
    tensordot, trunc_svd,
};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, BlockSparseTensorData,
    DenseTensor, Direction, MemoryOrder, OpsFor, QNIndex, Sector, flat_index,
};
use num_traits::{Float, One, Zero};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::env::gaussian_block;
use super::{real_from_f64, validate};
use crate::apply::density_matrix::flip_dir;
use crate::apply::{check_finite, finish_bsp};
use crate::power_of_two::{exponent_near, power_of_two_factors};
use crate::{
    ApplyError, CanonicalForm, Mpo, Mps, SuccessiveRandomizedParams, TensorChain, TruncateParams,
};

#[cfg(test)]
mod tests;

/// Apply a block-sparse MPO to a block-sparse MPS at a fixed rank.
///
/// See [`ApplyMethod::SuccessiveRandomized`](crate::ApplyMethod::SuccessiveRandomized)
/// for the errors and panics.
pub(crate) fn apply_successive_randomized_bsp<T, S, B>(
    backend: &B,
    op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    psi: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    params: Option<&TruncateParams>,
    src: SuccessiveRandomizedParams,
) -> Result<Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>, ApplyError>
where
    T: Scalar,
    S: Sector,
    B: OpsFor<BlockSparseStorage<T>>,
{
    validate(&src);
    let _ = src.cutoff.map(real_from_f64::<T>);
    let Some(output_dim) = src.output_dim else {
        panic!(
            "ApplyMethod::SuccessiveRandomized needs a fixed rank (`output_dim`) on \
             block-sparse chains: the adaptive mode is not implemented for them"
        );
    };
    let n = psi.len();
    assert_eq!(n, op.len(), "MPO and MPS lengths must match");
    assert!(n > 0, "must have at least one site");

    let ranks = bond_ranks(op, psi, output_dim.min(src.max_dim.unwrap_or(usize::MAX)));
    let cols = ranks.iter().copied().max().expect("at least one site");

    // The product of the given chains is that of the rescaled ones times two to
    // the power of `exponent`, which goes into the first site at the end. So a
    // part of the product may leave the range of the scalar if the whole does
    // not. A value that is not finite would spoil the power of its site, also
    // if nothing in the product depends on it.
    let (mut op, mut psi) = (op.clone(), psi.clone());
    let mut exponent = 0;
    for j in 0..n {
        check_finite(j, op.site(j).data().storage().data())?;
        check_finite(j, psi.site(j).data().storage().data())?;
        exponent += take_exponent(op.site_mut(j)) + take_exponent(psi.site_mut(j));
    }

    let dot = |a: &BlockSparseTensor<T, S>,
               b: &BlockSparseTensor<T, S>,
               a_legs: &[usize],
               b_legs: &[usize]| {
        tensordot(backend, a, b, a_legs, b_legs)
            .expect("SRC contraction: MPO/MPS site legs must be compatible")
    };
    // (sketch, MPS bond, MPO bond) -> (sketch, MPS bond, output, MPO bond).
    let absorb = |env: &BlockSparseTensor<T, S>, j: usize| {
        let t = dot(env, psi.site(j), &[1], &[0]);
        dot(&t, op.site(j), &[1, 2], &[0, 1])
    };
    let order = backend.preferred_order();

    // `envs[j]` covers the sites to the left of `j`.
    let mut envs = vec![boundary(
        order,
        (Direction::Out, cols),
        mirrored(&psi.site(0).indices()[0]),
        mirrored(&op.site(0).indices()[0]),
    )];
    let mut rng = StdRng::seed_from_u64(src.seed);
    for j in 0..n - 1 {
        let omega = gaussian_block(cols, op.site(j).shape()[2], &mut rng);
        let mut env = merge_output_leg(&absorb(&envs[j], j), &omega);
        normalize_columns(&mut env, cols);
        envs.push(env);
    }

    // The part of the product to the right of a bond, projected on the new
    // sites, up to a power of two that goes into `exponent`. The legs are (new
    // bond, MPO bond, MPS bond).
    let mut cap = boundary(
        order,
        (Direction::In, 1),
        mirrored(&op.site(n - 1).indices()[3]),
        mirrored(&psi.site(n - 1).indices()[2]),
    );
    let mut sites = Vec::with_capacity(n);
    for j in (1..n).rev() {
        let env = envs.pop().expect("one environment per site");
        let mut panel = dot(&absorb(&env, j), &cap, &[3, 1], &[1, 2]);
        normalize_columns(&mut panel, cols);
        let svd_params = TruncSvdParams {
            chi_max: Some(ranks[j]),
            target_trunc_err: None,
        };
        let (_u, _s, site, _err) = trunc_svd(backend, &panel, 1, &svd_params)
            .expect("sketch SVD: the sites are finite and rescaled, and so is the panel");

        let t = dot(&site.dagger(), &cap, &[2], &[0]);
        let t = dot(&t, op.site(j), &[1, 2], &[2, 3]);
        cap = dot(&t, psi.site(j), &[1, 3], &[2, 1]);
        exponent += take_exponent(&mut cap);
        sites.push(site);
    }

    let t = dot(op.site(0), psi.site(0), &[1], &[1]);
    let t = dot(&t, &cap, &[2, 4], &[1, 2]);
    // (MPO bond, output, MPS bond, new bond) -> (left bond, output, new bond).
    let t = permute_block_sparse_with_backend(backend, &t, &[0, 2, 1, 3])
        .expect("first site: rank-4 permutation is always well-formed");
    let mut first = fuse_legs_block_sparse_with_backend(backend, &t, 0, 2, Direction::Out)
        .expect("first site: the left legs are adjacent");
    scale_by_power_of_two(&mut first, exponent);
    sites.push(first);

    sites.reverse();
    for (j, site) in sites.iter().enumerate() {
        check_finite(j, site.data().storage().data())?;
    }
    let mut result = Mps::from_sites(sites);
    result.set_canonical_form(CanonicalForm::Mixed { center: 0 });
    finish_bsp(backend, &mut result, params);
    Ok(result)
}

/// The largest rank to keep at the bond to the left of each site: `max_rank`,
/// clamped to the bond of the product and to the dimension that the output leg
/// and the new bond on the right have together.
///
/// It is at least 1, which [`trunc_svd`] requires, also where a bond without
/// any sector has dimension zero.
fn bond_ranks<T: Scalar, S: Sector>(
    op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    psi: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    max_rank: usize,
) -> Vec<usize> {
    let mut ranks = vec![1; psi.len()];
    let mut right = 1;
    for j in (1..psi.len()).rev() {
        let (w, a) = (op.site(j).shape(), psi.site(j).shape());
        let rows = w[2].saturating_mul(right);
        right = max_rank.min(w[0].saturating_mul(a[0])).min(rows).max(1);
        ranks[j] = right;
    }
    ranks
}

/// `leg` with the opposite direction.
fn mirrored<S: Sector>(leg: &QNIndex<S>) -> QNIndex<S> {
    QNIndex::new(leg.blocks().to_vec(), flip_dir(leg.direction()))
}

/// Tensor of ones that closes one end of the chain, with identity flux and
/// the legs (`lead`, `leg`, `other`).
///
/// The one sector of the leading leg, whose direction and dimension are
/// `lead`, balances the charges of the other two, so that a total charge on
/// an outer bond of the chain is carried over.
fn boundary<T: Scalar, S: Sector>(
    order: MemoryOrder,
    lead: (Direction, usize),
    leg: QNIndex<S>,
    other: QNIndex<S>,
) -> BlockSparseTensor<T, S> {
    let mut charge = S::identity();
    for leg in [&leg, &other] {
        assert_eq!(leg.total_dim(), 1, "outer bonds must have dimension 1");
        charge = charge.fuse(&leg.direction().apply(leg.sector(0)));
    }
    let (direction, dim) = lead;
    let lead = QNIndex::new(vec![(direction.apply(&charge.dual()), dim)], direction);
    BlockSparseTensor::from_data(BlockSparseTensorData::from_block_fn(
        vec![lead, leg, other],
        S::identity(),
        order,
        |_, shape| vec![T::one(); shape.iter().product()],
    ))
}

/// Contract the output leg of `t` with the Gaussians `omega[c, b]`, where `c`
/// is the sketch column of the element of `t`, and move the charge of the
/// output leg and the flux of `t` into the charge of the sketch leg.
///
/// The legs of `t` are (sketch, MPS bond, output, MPO bond), the first one
/// outgoing. The result has the legs (sketch, MPS bond, MPO bond) and
/// identity flux.
fn merge_output_leg<T: Scalar, S: Sector>(
    t: &BlockSparseTensor<T, S>,
    omega: &DenseTensor<T>,
) -> BlockSparseTensor<T, S> {
    let order = t.order();
    let cols = omega.shape()[0];
    let (sketch, output) = (&t.indices()[0], &t.indices()[2]);
    debug_assert_eq!(sketch.direction(), Direction::Out);
    debug_assert!(sketch.blocks().iter().all(|(_, dim)| *dim == cols));
    let charge = |coord: &BlockCoord| {
        let out = output.direction().apply(output.sector(coord.0[2]));
        sketch.sector(coord.0[0]).fuse(&out).fuse(&t.flux().dual())
    };
    let charges: BTreeSet<S> = t.block_metas().iter().map(|m| charge(&m.coord)).collect();
    let charges: Vec<S> = charges.into_iter().collect();
    let mut merged = BlockSparseTensor::from_data(BlockSparseTensorData::zeros(
        vec![
            QNIndex::new(
                charges.iter().map(|q| (q.clone(), cols)).collect(),
                Direction::Out,
            ),
            t.indices()[1].clone(),
            t.indices()[3].clone(),
        ],
        S::identity(),
        order,
    ));

    for meta in t.block_metas() {
        let c = &meta.coord.0;
        let sector = charges
            .binary_search(&charge(&meta.coord))
            .expect("the charge of every stored block is listed");
        let shape = t.block_shape(&meta.coord).expect("stored block");
        let source = t.block_data(&meta.coord).expect("stored block");
        let merged_shape = [cols, shape[1], shape[3]];
        let target = merged
            .block_data_mut(&BlockCoord(vec![sector, c[1], c[3]]))
            .expect("the sketch charge makes the block allowed");
        let offset: usize = (0..c[2]).map(|s| output.block_dim(s)).sum();
        for b in 0..shape[2] {
            let weights: Vec<T> = (0..cols).map(|k| omega.get([k, offset + b])).collect();
            for w in 0..shape[3] {
                for x in 0..shape[1] {
                    let from = &source[flat_index(&[0, x, b, w], &shape, order)..];
                    let to = &mut target[flat_index(&[0, x, w], &merged_shape, order)..];
                    match order {
                        MemoryOrder::ColumnMajor => add_products(to, from, &weights),
                        MemoryOrder::RowMajor => {
                            let rows = merged_shape[1] * merged_shape[2];
                            let from = from.iter().step_by(shape[2] * rows);
                            add_products(to.iter_mut().step_by(rows), from, &weights);
                        }
                    }
                }
            }
        }
    }
    merged
}

/// Add the products of `source` and `weights` to `target`, element by element,
/// up to the length of `weights`.
fn add_products<'a, T: Scalar>(
    target: impl IntoIterator<Item = &'a mut T>,
    source: impl IntoIterator<Item = &'a T>,
    weights: &[T],
) {
    for ((y, x), weight) in target.into_iter().zip(source).zip(weights) {
        *y = *y + *weight * *x;
    }
}

/// Divide each of the `cols` sketch columns of `t`, whose first leg is the
/// sketch leg, by its norm over all sectors. A column of zeros stays as it
/// is.
///
/// The norm can overflow although the elements are finite, so a column is
/// first divided by its largest component. `ariadnetor_core::NormAccumulator`
/// gives the same norm, but its branches keep the loops from being vectorized,
/// which shows in the run time of the whole sweep.
fn normalize_columns<T: Scalar, S: Sector>(t: &mut BlockSparseTensor<T, S>, cols: usize) {
    let (zero, one) = (T::Real::zero(), T::Real::one());
    let nonzero_or_one = |x: &mut T::Real| {
        if x.is_zero() {
            *x = one;
        }
    };

    let mut largest = vec![zero; cols];
    for_each_with_column(t, &mut largest, |x, largest| {
        let component = Float::max(Float::abs(x.re()), Float::abs(x.im()));
        *largest = largest.max(component);
    });
    largest.iter_mut().for_each(nonzero_or_one);
    for_each_with_column(t, &mut largest, |x, largest| *x = x.div_real(*largest));

    let mut norms = vec![zero; cols];
    for_each_with_column(t, &mut norms, |x, sum| {
        *sum = *sum + x.re() * x.re() + x.im() * x.im();
    });
    norms.iter_mut().for_each(|sum| *sum = sum.sqrt());
    norms.iter_mut().for_each(nonzero_or_one);
    for_each_with_column(t, &mut norms, |x, norm| *x = x.div_real(*norm));
}

/// Call `f` for every element of `t` with the value in `columns` that belongs
/// to its index within the sector of the first leg. All sectors of that leg
/// have the dimension `columns.len()`.
fn for_each_with_column<T: Scalar, S: Sector>(
    t: &mut BlockSparseTensor<T, S>,
    columns: &mut [T::Real],
    f: impl Fn(&mut T, &mut T::Real),
) {
    let mut sectors = t.indices()[0].blocks().iter();
    debug_assert!(sectors.all(|(_, dim)| *dim == columns.len()));
    let order = t.order();
    let coords: Vec<BlockCoord> = t.block_metas().iter().map(|m| m.coord.clone()).collect();
    for coord in &coords {
        let block = t.block_data_mut(coord).expect("stored block");
        match order {
            MemoryOrder::ColumnMajor => {
                for row in block.chunks_exact_mut(columns.len()) {
                    for (x, column) in row.iter_mut().zip(columns.iter_mut()) {
                        f(x, column);
                    }
                }
            }
            MemoryOrder::RowMajor => {
                let rows = block.len() / columns.len();
                for (elements, column) in block.chunks_exact_mut(rows).zip(columns.iter_mut()) {
                    for x in elements {
                        f(x, column);
                    }
                }
            }
        }
    }
}

/// Divide `t` by a power of two chosen by its norm, and return the exponent.
fn take_exponent<T: Scalar, S: Sector>(t: &mut BlockSparseTensor<T, S>) -> i32 {
    let exponent = exponent_near(t.norm());
    scale_by_power_of_two(t, -exponent);
    exponent
}

/// Multiply `t` by two to the power of `exponent`.
fn scale_by_power_of_two<T: Scalar, S: Sector>(t: &mut BlockSparseTensor<T, S>, exponent: i32) {
    for factor in power_of_two_factors::<T::Real>(exponent) {
        t.scale(factor);
    }
}
