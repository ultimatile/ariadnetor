//! The problem of one two-site block: its operator and right-hand side, and
//! the truncation of its solution back to two sites.

use ariadnetor_core::{Scalar, combine_norms};
use ariadnetor_linalg::{LinalgError, TruncSvdParams, contract, trunc_svd};
use ariadnetor_mps::{BraketEnvs, Mps, TensorChain};
use ariadnetor_tensor::{
    DenseLayout, DenseStorage, DenseTensor, DenseTensorData, Host, linear_combine,
};
use num_traits::{One, Zero};

use crate::dmrg::SweepDirection;
use crate::krylov::LinearOp;
use crate::two_site_heff::EffectiveHamiltonian2Site;

/// The real number `x` as a `T`.
fn real<T: Scalar>(x: T::Real) -> T {
    T::from_real_imag(x, T::Real::zero())
}

/// The operator `(H_eff − z)² + η²` of a two-site block.
pub(super) struct LocalOperator<'a, T: Scalar> {
    pub(super) heff: EffectiveHamiltonian2Site<'a, T>,
    pub(super) z: T::Real,
    pub(super) eta: T::Real,
}

impl<T: Scalar> LocalOperator<'_, T> {
    /// `(H_eff − z) v`.
    pub(super) fn shifted_heff(&self, v: &DenseTensor<T>) -> DenseTensor<T> {
        linear_combine(&[&self.heff.apply(v), v], &[T::one(), real(-self.z)])
            .expect("H_eff keeps the shape and the order of a block vector")
    }
}

impl<T: Scalar> LinearOp<T> for LocalOperator<'_, T> {
    fn apply(&self, v: &DenseTensor<T>) -> DenseTensor<T> {
        let squared = self.shifted_heff(&self.shifted_heff(v));
        linear_combine(&[&squared, v], &[T::one(), real(self.eta * self.eta)])
            .expect("H_eff keeps the shape and the order of a block vector")
    }
}

/// The two sites at `(site, site + 1)` as a flat vector of the block.
pub(super) fn block_vector<T: Scalar>(
    x: &Mps<DenseStorage<T>, DenseLayout>,
    site: usize,
) -> DenseTensor<T> {
    let psi = contract(
        Host::shared().as_ref(),
        x.site(site),
        x.site(site + 1),
        "aib,bjc->aijc",
    )
    .expect("neighboring sites share a bond");
    psi.reshape(vec![psi.len()])
}

/// `b` projected onto the block at `(site, site + 1)`, as a flat vector.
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
    let t = contract(backend.as_ref(), &t, right, "awijd,ewd->aije")?;
    Ok(t.reshape(vec![t.len()]))
}

/// The two sites a block is split into.
pub(super) struct Split<T: Scalar> {
    pub(super) site_i: DenseTensor<T>,
    pub(super) site_ip1: DenseTensor<T>,
    /// `‖X − X_split‖ / ‖X‖`.
    pub(super) trunc_err: T::Real,
}

/// Split the block tensor `x`, of shape `[chi_l, d_i, d_{i+1}, chi_r]`, in a
/// basis chosen from `x` and `hx = (H_eff − z) x`.
///
/// The basis holds the dominant eigenvectors of the reduced density matrix
///
/// ```text
/// x x† / ‖x‖² + a² hx hx† / (‖hx‖² + η² ‖x‖²),   a = h_amplitude.
/// ```
///
/// They are the singular vectors of the two weighted targets put next to
/// each other, which is how they are computed: forming the density matrix
/// would square the spectrum. `hx` is divided by the norm of the correction
/// vector instead of its own because it can be all rounding error, if `x` is
/// an eigenvector at `z`.
///
/// The site the sweep leaves behind is isometric, and the other one carries
/// the projection of `x`.
pub(super) fn split_block<T: Scalar>(
    x: &DenseTensor<T>,
    hx: &DenseTensor<T>,
    eta: T::Real,
    h_amplitude: T::Real,
    direction: SweepDirection,
    trunc: &TruncSvdParams,
) -> Result<Split<T>, LinalgError> {
    let backend = Host::shared();
    let ein = |a: &DenseTensor<T>, b: &DenseTensor<T>, spec: &str| {
        contract(backend.as_ref(), a, b, spec).expect("the factors share the kept bond")
    };
    let (row_legs, col_legs) = x.shape().split_at(2);
    let matrix = vec![row_legs.iter().product(), col_legs.iter().product()];
    let x_mat = x.reshape_logical(matrix.clone());
    let x_norm = x.norm();
    let cv_norm = combine_norms(hx.norm(), eta * x_norm);
    let x_target = x_mat.scaled(real::<T>(T::Real::one() / x_norm));
    let hx_target = hx
        .reshape_logical(matrix)
        .scaled(real::<T>(h_amplitude / cv_norm));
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
    let lost = linear_combine(
        &[&x_mat.reordered(kept.order()), &kept],
        &[T::one(), real(-T::Real::one())],
    )
    .expect("both are the block matrix");
    Ok(Split {
        site_i: left.split_leg(0, row_legs),
        site_ip1: right.split_leg(1, col_legs),
        trunc_err: lost.norm() / x_norm,
    })
}

#[cfg(test)]
mod tests;
