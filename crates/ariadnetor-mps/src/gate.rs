//! Two-site gate application on an MPS: contract a neighboring pair, apply
//! the operator, and split the result back by truncated SVD.

use std::ops::Range;

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{TruncSvdParams, contract, diagonal_scale, trunc_svd};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseLayout, DenseStorage,
    DenseTensor, OpsFor, Sector, Storage, StorageFor, Tensor, TensorLayout,
};

use super::canonicalize::{left_qr_step, left_qr_step_bsp, right_lq_step, right_lq_step_bsp};
use super::chain::TensorChain;
use super::types::{CanonicalForm, Mps, TruncResult};

/// Which site of the gated pair carries the orthogonality center after
/// [`Mps::apply_two_site_gate`] splits it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateCenter {
    /// The center lands on `site`; `site + 1` is right-isometric.
    Left,
    /// The center lands on `site + 1`; `site` is left-isometric.
    Right,
}

/// Two-site gate on a Dense chain. See [`Mps::apply_two_site_gate`].
pub(crate) fn apply_two_site_gate_dense<T, B>(
    backend: &B,
    psi: &mut Mps<DenseStorage<T>, DenseLayout>,
    site: usize,
    gate: &DenseTensor<T>,
    svd: &TruncSvdParams,
    center: GateCenter,
) -> TruncResult<T>
where
    T: Scalar,
    B: OpsFor<DenseStorage<T>>,
{
    check_entry(psi, site, gate, svd);
    let (from_left, from_right) = gauge_steps(psi, site);
    for j in from_left {
        left_qr_step(psi, j, backend);
    }
    for j in from_right.rev() {
        right_lq_step(psi, j, backend);
    }

    let theta = contract(backend, psi.site(site), psi.site(site + 1), "lar,rbs->labs")
        .expect("pair contraction: adjacent sites of a well-formed chain share their bond");
    let theta = contract(backend, gate, &theta, "xyab,labr->lxyr")
        .expect("gate contraction: validated by entry point");
    let shape = theta.shape();

    let (u, s, vt, error) =
        trunc_svd(backend, &theta, 2, svd).expect("trunc_svd failed during gate application");
    let u = u.split_leg(0, &shape[..2]);
    let vt = vt.split_leg(1, &shape[2..]);
    let (left, right) = match center {
        GateCenter::Left => {
            let us = diagonal_scale(backend, &u, s.data_slice(), 2)
                .expect("U·S scaling failed during gate application");
            (us, vt)
        }
        GateCenter::Right => {
            let svt = diagonal_scale(backend, &vt, s.data_slice(), 0)
                .expect("S·Vt scaling failed during gate application");
            (u, svt)
        }
    };
    write_pair(psi, site, left, right, center);
    TruncResult { error }
}

/// Two-site gate on a BlockSparse chain. See [`Mps::apply_two_site_gate`].
pub(crate) fn apply_two_site_gate_bsp<T, S, B>(
    backend: &B,
    psi: &mut Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    site: usize,
    gate: &BlockSparseTensor<T, S>,
    svd: &TruncSvdParams,
    center: GateCenter,
) -> TruncResult<T>
where
    T: Scalar,
    S: Sector,
    B: OpsFor<BlockSparseStorage<T>>,
{
    check_entry(psi, site, gate, svd);
    let phys_l = &psi.site(site).indices()[1];
    let phys_r = &psi.site(site + 1).indices()[1];
    // The contraction below compares the input legs only; an output leg that
    // differs would become the site's physical leg.
    assert_eq!(
        gate.indices(),
        [
            phys_l.clone(),
            phys_r.clone(),
            phys_l.reversed(),
            phys_r.reversed(),
        ],
        "apply_two_site_gate: gate legs must be the physical legs of the pair, then the same \
         legs reversed",
    );
    let (from_left, from_right) = gauge_steps(psi, site);
    for j in from_left {
        left_qr_step_bsp(psi, j, backend);
    }
    for j in from_right.rev() {
        right_lq_step_bsp(psi, j, backend);
    }

    let theta = contract(backend, psi.site(site), psi.site(site + 1), "lar,rbs->labs")
        .expect("pair contraction: adjacent sites of a well-formed chain share their bond");
    let theta = contract(backend, gate, &theta, "xyab,labr->lxyr")
        .expect("gate contraction: validated by entry point");

    let (u, s, vt, error) =
        trunc_svd(backend, &theta, 2, svd).expect("trunc_svd failed during gate application");
    let (left, right) = match center {
        GateCenter::Left => {
            let us = diagonal_scale(backend, &u, &s, 2)
                .expect("U·S scaling failed during gate application");
            (us, vt)
        }
        GateCenter::Right => {
            let svt = diagonal_scale(backend, &vt, &s, 0)
                .expect("S·Vt scaling failed during gate application");
            (u, svt)
        }
    };
    write_pair(psi, site, left, right, center);
    TruncResult { error }
}

/// The checks on the arguments that read only shapes and parameters.
fn check_entry<St, L>(psi: &Mps<St, L>, site: usize, gate: &Tensor<St, L>, svd: &TruncSvdParams)
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    let n = psi.len();
    assert!(
        site < n.saturating_sub(1),
        "apply_two_site_gate: site {site} has no right neighbor in a chain of length {n}",
    );
    let d_l = psi.site(site).shape()[1];
    let d_r = psi.site(site + 1).shape()[1];
    assert_eq!(
        gate.shape(),
        [d_l, d_r, d_l, d_r],
        "apply_two_site_gate: gate shape must be [d_site, d_site+1, d_site, d_site+1]",
    );
    if let Err(err) = svd.validate() {
        panic!("apply_two_site_gate: invalid truncation parameters: {err}");
    }
}

/// The sites left of the pair to pass by QR steps in ascending order, and
/// those right of it to pass by LQ steps in descending order.
///
/// The error identity needs sites `0..site` left-isometric and `site + 2..n`
/// right-isometric. These are the ones the canonical form does not already
/// guarantee, so the cost scales with the distance to the pair rather than
/// with `n`.
fn gauge_steps<St, L>(psi: &Mps<St, L>, site: usize) -> (Range<usize>, Range<usize>)
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    let n = psi.len();
    let (left, right) = psi.canonical_form().isometric_bounds(n);
    assert!(
        left <= right && right <= n,
        "apply_two_site_gate: canonical form {:?} is inconsistent with a chain of length {n}",
        psi.canonical_form(),
    );
    (left..site, site + 2..right)
}

/// Store the split pair and tag the chain with its new center.
fn write_pair<St, L>(
    psi: &mut Mps<St, L>,
    site: usize,
    left: Tensor<St, L>,
    right: Tensor<St, L>,
    center: GateCenter,
) where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    let center = match center {
        GateCenter::Left => site,
        GateCenter::Right => site + 1,
    };
    // `site_mut` resets the form to `Unknown`, so set it after the writes.
    *psi.site_mut(site) = left;
    *psi.site_mut(site + 1) = right;
    psi.set_canonical_form(CanonicalForm::Mixed { center });
}
