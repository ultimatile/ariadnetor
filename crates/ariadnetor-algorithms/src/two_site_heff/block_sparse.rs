//! The BlockSparse / U(1) 2-site effective Hamiltonian.
//!
//! ## Flat-buffer adapter
//!
//! [`LinearOp`] works on flat `DenseTensor<T>` vectors, so that the
//! Krylov solvers need no BlockSparse path of their own. `apply` goes
//! through three steps:
//!
//! 1. **Scatter** the flat input into a clone of the psi template, a
//!    zero `BlockSparseTensor` whose legs and flux are those of the
//!    two-site block.
//! 2. **Contract** it with the env and MPO tensors in four [`tensordot`]
//!    calls. Their natural output order `lhs_free | rhs_free` ends in
//!    `[chi_l, d_i, d_{i+1}, chi_r]`, the input's leg order, so no axis
//!    swap is needed.
//! 3. **Gather** the rank-4 result back into a flat vector, walking the
//!    template's blocks and looking each one up in the result by
//!    coordinate.
//!
//! Symmetry preservation is structural: the template only allocates
//! flux-allowed blocks, and `tensordot` propagates flux as
//! `lhs.flux().fuse(rhs.flux())`. The constructor requires identity flux
//! of the env and MPO tensors, so the output's flux equals the block's.
//!
//! The template is owned by the operator, so an `apply` allocates one
//! clone of it, the contraction intermediates, and the flat output.

use std::sync::Arc;

use ariadnetor_core::{ComputeBackend, Scalar};
use ariadnetor_linalg::tensordot;
use ariadnetor_mps::{BraketEnvs, Mpo, Mps};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, ComputeBackendTensorExt,
    DenseTensor, Host, Sector,
};

use super::{TwoSiteHeffError, TwoSiteOperands};
use crate::krylov::LinearOp;

mod validation;

/// Effective Hamiltonian of the BlockSparse two-site block at `(i, i+1)`.
pub(crate) struct EffectiveHamiltonian2SiteBlockSparse<'a, T, S>
where
    T: Scalar,
    S: Sector,
{
    left: &'a BlockSparseTensor<T, S>,
    w_i: &'a BlockSparseTensor<T, S>,
    w_ip1: &'a BlockSparseTensor<T, S>,
    right: &'a BlockSparseTensor<T, S>,
    /// Zero-filled rank-4 BlockSparseTensor with the psi indices /
    /// flux. Cloned on every `apply` to receive the scattered flat
    /// input; also reused on the gather side so the output indexing
    /// matches.
    psi_template: BlockSparseTensor<T, S>,
    /// Cumulative flat offsets for each block in
    /// `psi_template.block_metas()` order.
    block_offsets: Vec<usize>,
    /// Cached `BlockCoord` per template block in
    /// `psi_template.block_metas()` order. Cached so the matvec hot
    /// path (`scatter_flat_to_template`) does not clone the coord
    /// `Vec` on every Lanczos / ARPACK iteration.
    block_coords: Vec<BlockCoord>,
    /// Host substrate handle; the matvec body's contractions dispatch
    /// through it. The operator is host-pinned, so this is a concrete
    /// `Arc<Host>` rather than an erased call-site backend.
    backend: Arc<Host>,
    psi_flux: S,
    dim: usize,
}

impl<'a, T, S> EffectiveHamiltonian2SiteBlockSparse<'a, T, S>
where
    T: Scalar,
    S: Sector,
{
    /// Build the operator of the block at `(site, site + 1)`.
    ///
    /// The MPS only supplies the block's legs and flux; see the
    /// [module docs](super) for what the environments must hold.
    ///
    /// # Errors
    ///
    /// Any [`TwoSiteHeffError`] variant. `OrderMismatch` covers the four
    /// contracted operands only: the psi template derived from the MPS
    /// sites is built in host order whatever theirs is.
    pub(crate) fn new(
        envs: &'a BraketEnvs<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        mps: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        mpo: &'a Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        site: usize,
    ) -> Result<Self, TwoSiteHeffError> {
        let operands = TwoSiteOperands::locate(envs, mps, mpo, site)?;
        validation::check_operands(&operands, site)?;
        let TwoSiteOperands {
            left,
            w_i,
            w_ip1,
            right,
            mps_i,
            mps_ip1,
        } = operands;

        let backend = Host::shared();
        let expected = backend.preferred_order();
        for (operand, tensor) in [
            ("left_env", left),
            ("w_i", w_i),
            ("w_ip1", w_ip1),
            ("right_env", right),
        ] {
            let actual = tensor.data().layout().order();
            if actual != expected {
                return Err(TwoSiteHeffError::OrderMismatch {
                    operand,
                    detail: format!(
                        "layout order {actual:?}, expected {expected:?} (host preferred_order)"
                    ),
                });
            }
        }

        let psi_indices = vec![
            mps_i.indices()[0].clone(),
            mps_i.indices()[1].clone(),
            mps_ip1.indices()[1].clone(),
            mps_ip1.indices()[2].clone(),
        ];
        let psi_flux = mps_i.flux().fuse(mps_ip1.flux());
        let psi_template = BlockSparseTensor::<T, S>::zeros(psi_indices, psi_flux.clone());

        let mut block_offsets = Vec::with_capacity(psi_template.num_blocks() + 1);
        let mut block_coords = Vec::with_capacity(psi_template.num_blocks());
        let mut running = 0_usize;
        for meta in psi_template.block_metas() {
            block_offsets.push(running);
            block_coords.push(meta.coord.clone());
            running += meta.size;
        }
        block_offsets.push(running);
        let dim = running;
        if dim == 0 {
            // Every leg has a sector, but none of their combinations
            // needs to reach the combined flux of the two MPS sites. The
            // Krylov solvers require `dim >= 1`.
            return Err(TwoSiteHeffError::QnMismatch {
                site,
                field: "psi_template",
                detail: format!(
                    "no flux-allowed (q_l, q_p, q_p, q_r) tuple satisfies psi_flux = {psi_flux:?} \
                     given MPS[i].axis 0 = {:?}, MPS[i].axis 1 = {:?}, \
                     MPS[i+1].axis 1 = {:?}, MPS[i+1].axis 2 = {:?}",
                    mps_i.indices()[0].blocks(),
                    mps_i.indices()[1].blocks(),
                    mps_ip1.indices()[1].blocks(),
                    mps_ip1.indices()[2].blocks(),
                ),
            });
        }

        Ok(Self {
            left,
            w_i,
            w_ip1,
            right,
            psi_template,
            block_offsets,
            block_coords,
            backend,
            psi_flux,
            dim,
        })
    }

    /// Length of the flat vector the matvec consumes / produces.
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// Read a flat vector of length [`Self::dim`] as the two-site tensor
    /// `[chi_l, d_i, d_{i+1}, chi_r]`.
    ///
    /// # Panics
    ///
    /// Panics if `v` does not have shape `[dim]`.
    pub(crate) fn two_site_tensor(&self, v: &DenseTensor<T>) -> BlockSparseTensor<T, S> {
        assert_eq!(
            v.shape(),
            &[self.dim],
            "BlockSparse heff input must have shape [dim]"
        );
        scatter_flat_to_template(
            v.data_slice(),
            &self.psi_template,
            &self.block_offsets,
            &self.block_coords,
        )
    }
}

impl<T, S> LinearOp<T> for EffectiveHamiltonian2SiteBlockSparse<'_, T, S>
where
    T: Scalar,
    S: Sector,
{
    fn apply(&self, v: &DenseTensor<T>) -> DenseTensor<T> {
        let psi = self.two_site_tensor(v);

        // env(a,b,c) × psi(c,i,j,f) → tmp1(a,b,i,j,f)
        let tmp1 = tensordot(self.backend.as_ref(), self.left, &psi, &[2], &[0])
            .expect("BlockSparse heff step 1: operands pre-validated");

        // tmp1(a,b,i,j,f) × W[i](b,i,s,m) → tmp2(a,j,f,s,m)
        let tmp2 = tensordot(self.backend.as_ref(), &tmp1, self.w_i, &[1, 2], &[0, 1])
            .expect("BlockSparse heff step 2: operands pre-validated");

        // tmp2(a,j,f,s,m) × W[i+1](m,j,t,g) → tmp3(a,f,s,t,g)
        let tmp3 = tensordot(self.backend.as_ref(), &tmp2, self.w_ip1, &[1, 4], &[1, 0])
            .expect("BlockSparse heff step 3: operands pre-validated");

        // tmp3(a,f,s,t,g) × right(h,g,f) → out(a,s,t,h)
        let out = tensordot(self.backend.as_ref(), &tmp3, self.right, &[1, 4], &[2, 1])
            .expect("BlockSparse heff step 4: operands pre-validated");

        assert_eq!(
            out.flux(),
            &self.psi_flux,
            "BlockSparse heff matvec output flux must equal psi_flux"
        );
        assert_eq!(
            out.indices().len(),
            self.psi_template.indices().len(),
            "BlockSparse heff matvec output rank must match template"
        );
        for (axis, (out_idx, tmpl_idx)) in out
            .indices()
            .iter()
            .zip(self.psi_template.indices().iter())
            .enumerate()
        {
            assert_eq!(
                out_idx.direction(),
                tmpl_idx.direction(),
                "BlockSparse heff matvec output axis {axis} direction must match template"
            );
            assert_eq!(
                out_idx.blocks(),
                tmpl_idx.blocks(),
                "BlockSparse heff matvec output axis {axis} sector list must match template"
            );
        }

        let flat = gather_template_aware(&out, &self.psi_template, &self.block_offsets, self.dim);
        // 1D output is layout-invariant and host-resident, matching the
        // Krylov family's 1-D scratch space.
        self.backend.dense(flat, vec![self.dim])
    }
}

/// Scatter a flat slice into a clone of the psi template.
fn scatter_flat_to_template<T, S>(
    flat: &[T],
    template: &BlockSparseTensor<T, S>,
    block_offsets: &[usize],
    block_coords: &[BlockCoord],
) -> BlockSparseTensor<T, S>
where
    T: Scalar,
    S: Sector,
{
    let mut out = template.clone();
    for (k, coord) in block_coords.iter().enumerate() {
        let lo = block_offsets[k];
        let hi = block_offsets[k + 1];
        let dst = out
            .block_data_mut(coord)
            .expect("template's allocated block must be writable");
        debug_assert_eq!(
            dst.len(),
            hi - lo,
            "scatter: block size mismatch with offsets"
        );
        dst.copy_from_slice(&flat[lo..hi]);
    }
    out
}

/// Gather a rank-4 BlockSparse output back into a flat `Vec<T>` of
/// length `dim`.
fn gather_template_aware<T, S>(
    out_4d: &BlockSparseTensor<T, S>,
    template: &BlockSparseTensor<T, S>,
    block_offsets: &[usize],
    dim: usize,
) -> Vec<T>
where
    T: Scalar,
    S: Sector,
{
    let mut flat = vec![T::zero(); dim];
    for (k, meta) in template.block_metas().iter().enumerate() {
        if let Some(src) = out_4d.block_data(&meta.coord) {
            let lo = block_offsets[k];
            let hi = block_offsets[k + 1];
            debug_assert_eq!(src.len(), hi - lo, "gather: block size mismatch");
            flat[lo..hi].copy_from_slice(src);
        }
    }
    flat
}
