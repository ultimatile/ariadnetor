//! The problem of one two-site block: its operator and right-hand side, its
//! solution, and the truncation of the solution back to two sites.

use ariadnetor_core::{Scalar, combine_norms};
use ariadnetor_linalg::{LinalgError, TruncSvdParams, contract, trunc_svd};
use ariadnetor_mps::{BraketEnvs, Mps, TensorChain};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, DenseTensorData, Host, Tensor};
use num_traits::{One, Zero};

use super::CorrectionVectorError;
use super::dispatch::{BlockProblem, BlockSolution, Split, SplitResult};
use crate::dmrg::SweepDirection;
use crate::krylov::{LinearOp, conjugate_gradient, sub_real_axpy};
use crate::two_site_heff::TwoSiteHeff;

pub(super) mod block_sparse;

/// The operator `(H_eff − z)² + η²` of a two-site block.
struct LocalOperator<T: Scalar, H> {
    heff: H,
    z: T::Real,
    eta: T::Real,
}

impl<T: Scalar, H: LinearOp<T>> LocalOperator<T, H> {
    /// `(H_eff − z) v`.
    fn shifted_heff(&self, v: &DenseTensor<T>) -> DenseTensor<T> {
        let mut out = self.heff.apply(v);
        sub_real_axpy(&mut out, self.z, v);
        out
    }
}

impl<T: Scalar, H: LinearOp<T>> LinearOp<T> for LocalOperator<T, H> {
    fn apply(&self, v: &DenseTensor<T>) -> DenseTensor<T> {
        let mut out = self.shifted_heff(&self.shifted_heff(v));
        sub_real_axpy(&mut out, -(self.eta * self.eta), v);
        out
    }
}

/// Solve the block of `heff` for the two-site tensor `rhs`, starting from
/// `guess`.
pub(super) fn solve_block<T: Scalar, H: TwoSiteHeff<T>>(
    heff: H,
    rhs: &Tensor<H::Storage, H::Layout>,
    guess: &Tensor<H::Storage, H::Layout>,
    problem: &BlockProblem<'_, T::Real>,
) -> Result<BlockSolution<H::Storage, H::Layout>, CorrectionVectorError> {
    let &BlockProblem {
        sweep,
        direction,
        site,
        z,
        eta,
        cg,
    } = problem;
    let [rhs, guess] = [rhs, guess].map(|psi| heff.flat_vector(psi));
    if rhs.norm() == T::Real::zero() {
        return Err(CorrectionVectorError::ZeroProjection {
            sweep,
            direction,
            site,
        });
    }
    let op = LocalOperator::<T, H> { heff, z, eta };
    let solve = conjugate_gradient(&op, &rhs, Some(&guess), cg).map_err(|source| {
        CorrectionVectorError::LocalSolve {
            sweep,
            direction,
            site,
            source,
        }
    })?;
    Ok(BlockSolution {
        x: op.heff.two_site_tensor(&solve.solution),
        shifted_x: op.heff.two_site_tensor(&op.shifted_heff(&solve.solution)),
        converged: solve.converged,
    })
}

/// The two sites of `x` at `(site, site + 1)` as a two-site tensor.
pub(super) fn current_block<T: Scalar>(
    x: &Mps<DenseStorage<T>, DenseLayout>,
    site: usize,
) -> DenseTensor<T> {
    contract(
        Host::shared().as_ref(),
        x.site(site),
        x.site(site + 1),
        "aib,bjc->aijc",
    )
    .expect("neighboring sites share a bond")
}

/// `b` projected onto the block at `(site, site + 1)`, as a two-site tensor.
/// `envs` holds the environments of `⟨X|1|b⟩`.
pub(super) fn project<T: Scalar>(
    envs: &BraketEnvs<DenseStorage<T>, DenseLayout>,
    b: &Mps<DenseStorage<T>, DenseLayout>,
    site: usize,
) -> Result<DenseTensor<T>, LinalgError> {
    let backend = Host::shared();
    let left = envs.left(site).expect("advanced ahead of the block");
    let right = envs.right(site + 2).expect("advanced ahead of the block");
    let t = contract(backend.as_ref(), left, b.site(site), "awb,bic->awic")?;
    let t = contract(backend.as_ref(), &t, b.site(site + 1), "awic,cjd->awijd")?;
    contract(backend.as_ref(), &t, right, "awijd,ewd->aije")
}

/// The square roots of the weights of `x` and `hx` in the density matrix of
/// [`split_block_k`](super::CorrectionVectorOps::split_block_k).
///
/// `hx` is divided by the norm of the correction vector instead of its own
/// because it can be all rounding error, if `x` is an eigenvector at `z`.
fn target_factors<T: Scalar>(
    x_norm: T::Real,
    hx_norm: T::Real,
    eta: T::Real,
    h_amplitude: T::Real,
) -> [T::Real; 2] {
    let cv_norm = combine_norms(hx_norm, eta * x_norm);
    [T::Real::one() / x_norm, h_amplitude / cv_norm]
}

/// Dense kernel of
/// [`split_block_k`](super::CorrectionVectorOps::split_block_k).
///
/// The basis is computed as the singular vectors of the two weighted targets
/// put next to each other, since forming the density matrix would square the
/// spectrum.
pub(super) fn split_block<T: Scalar>(
    x: &DenseTensor<T>,
    hx: &DenseTensor<T>,
    eta: T::Real,
    h_amplitude: T::Real,
    direction: SweepDirection,
    trunc: &TruncSvdParams,
) -> SplitResult<DenseStorage<T>, DenseLayout, T::Real> {
    let backend = Host::shared();
    let ein = |a: &DenseTensor<T>, b: &DenseTensor<T>, spec: &str| {
        contract(backend.as_ref(), a, b, spec).expect("the contracted legs belong to one block")
    };
    let (row_legs, col_legs) = x.shape().split_at(2);
    let matrix = vec![row_legs.iter().product(), col_legs.iter().product()];
    let x_mat = x.reshape_logical(matrix.clone());
    let x_norm = x.norm();
    let [x_factor, hx_factor] = target_factors::<T>(x_norm, hx.norm(), eta, h_amplitude);
    let x_target = x_mat.scaled(x_factor);
    let hx_target = hx.reshape_logical(matrix).scaled(hx_factor);
    let targets = |axis| {
        DenseTensor::from_data(DenseTensorData::concatenate(
            &[x_target.data(), hx_target.data()],
            axis,
        ))
    };

    let (left, right) = match direction {
        SweepDirection::LeftToRight => {
            let (u, ..) = trunc_svd(backend.as_ref(), &targets(1), 1, trunc)?;
            let center = ein(&u.conj(), &x_mat, "mk,mn->kn");
            (u, center)
        }
        SweepDirection::RightToLeft => {
            let (_, _, vt, _) = trunc_svd(backend.as_ref(), &targets(0), 1, trunc)?;
            let center = ein(&x_mat, &vt.conj(), "mn,kn->mk");
            (center, vt)
        }
    };
    let kept = ein(&left, &right, "mk,kn->mn");
    let mut lost = x_mat.reordered(kept.order());
    sub_real_axpy(&mut lost, T::Real::one(), &kept);
    Ok(Split {
        site_i: left.split_leg(0, row_legs),
        site_ip1: right.split_leg(1, col_legs),
        rel_trunc_err: lost.norm() / x_norm,
    })
}

#[cfg(test)]
mod tests;
