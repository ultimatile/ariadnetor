//! Chain-keyed dispatch for the correction-vector sweep.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{LinalgError, TruncSvdParams, qr};
use ariadnetor_mps::{BraketEnvs, Mpo, Mps, MpsOps, TensorChain};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseLayout, DenseStorage,
    DenseTensor, Host, QNIndex, Sector, Storage, StorageFor, Tensor, TensorLayout,
};
use num_traits::Zero;

use super::CorrectionVectorError;
use super::local::{block_sparse, current_block, project, solve_block, split_block};
use crate::dmrg::SweepDirection;
use crate::krylov::CgParams;
use crate::two_site_heff::{EffectiveHamiltonian2Site, EffectiveHamiltonian2SiteBlockSparse};

/// The equation of one two-site block, and where in the run it stands.
#[derive(Debug, Clone, Copy)]
pub struct BlockProblem<'a, R> {
    /// Index of the sweep.
    pub sweep: usize,
    /// Direction of the half-sweep.
    pub direction: SweepDirection,
    /// Left site of the block.
    pub site: usize,
    /// Shift `z` of the equation.
    pub z: R,
    /// Broadening `η` of the equation.
    pub eta: R,
    /// Parameters of the solver.
    pub cg: &'a CgParams,
}

/// The solution of a [`BlockProblem`], as two-site tensors
/// `[chi_l, d_i, d_{i+1}, chi_r]`.
#[derive(Debug, Clone)]
pub struct BlockSolution<St, L>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    /// The solution `X`.
    pub x: Tensor<St, L>,
    /// `(H_eff − z) X`.
    pub hx: Tensor<St, L>,
    /// Whether the solver met its tolerance.
    pub converged: bool,
}

/// The two sites a block is split into.
#[derive(Debug, Clone)]
pub struct Split<St, L, R>
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
{
    /// The left site.
    pub site_i: Tensor<St, L>,
    /// The right site.
    pub site_ip1: Tensor<St, L>,
    /// `‖X − X_split‖ / ‖X‖`.
    pub trunc_err: R,
}

/// The split of a block, or the error of its truncated SVD.
pub type SplitResult<St, L, R> = Result<Split<St, L, R>, LinalgError>;

/// A function from an MPO to another one.
pub type MpoMap<St, L> = fn(&Mpo<St, L>) -> Mpo<St, L>;

/// Chain-keyed dispatch trait for the correction-vector sweep.
///
/// Keyed on the [`Mps`] chain with [`MpsOps<T>`] as supertrait, whose
/// [`Storage`](MpsOps::Storage) and [`Layout`](MpsOps::Layout) name the
/// chain's own. Sealed transitively through [`MpsOps`]. The items are the
/// parts of [`correction_vector_2site`](super::correction_vector_2site) that
/// depend on the storage, and run on [`Host::shared`].
pub trait CorrectionVectorOps<T: Scalar>: MpsOps<T> + Sized {
    /// The square of an MPO, `None` if the storage has no product of MPOs.
    const SQUARE_MPO: Option<MpoMap<Self::Storage, Self::Layout>>;

    /// Check that `b`, whose physical dimensions are those of `self`, also has
    /// its charges.
    ///
    /// # Errors
    ///
    /// - [`CorrectionVectorError::QnMismatch`] if a physical leg differs.
    /// - [`CorrectionVectorError::ChargeMismatch`] if the charge of an outer
    ///   bond or the total flux differs.
    fn check_charges_k(&self, b: &Self) -> Result<(), CorrectionVectorError>;

    /// The identity MPO on the sites of `self`.
    fn identity_k(&self) -> Mpo<Self::Storage, Self::Layout>;

    /// Solve a block of the state `self`, starting from its current sites.
    /// `h_envs` are the environments of `⟨self|mpo|self⟩`, `b_envs` those of
    /// `⟨self|1|b⟩`.
    ///
    /// # Errors
    ///
    /// Those of [`correction_vector_2site`](super::correction_vector_2site)
    /// that concern the operands or the solution of one block.
    ///
    /// # Panics
    ///
    /// Panics if the chains and the environments differ in length, if the
    /// block lies outside the chain, or if the environments are not advanced
    /// to it.
    fn solve_block_k(
        &self,
        h_envs: &BraketEnvs<Self::Storage, Self::Layout>,
        b_envs: &BraketEnvs<Self::Storage, Self::Layout>,
        mpo: &Mpo<Self::Storage, Self::Layout>,
        b: &Self,
        problem: &BlockProblem<'_, T::Real>,
    ) -> Result<BlockSolution<Self::Storage, Self::Layout>, CorrectionVectorError>;

    /// Split the solution of a block in a basis that holds the dominant
    /// eigenvectors of the density matrix
    ///
    /// ```text
    /// x x† / ‖x‖² + a² hx hx† / (‖hx‖² + η² ‖x‖²),   a = h_amplitude,
    /// ```
    ///
    /// with `x` and `hx` read as matrices whose rows are the legs
    /// `(chi_l, d_i)`. This is the left-to-right pass. In the right-to-left
    /// pass, `x† x` and `hx† hx` take the place of `x x†` and `hx hx†`.
    ///
    /// The site the sweep leaves behind is isometric, and the other one
    /// carries the projection of `x`.
    ///
    /// # Errors
    ///
    /// The error of a failed truncated SVD.
    fn split_block_k(
        solution: &BlockSolution<Self::Storage, Self::Layout>,
        eta: T::Real,
        h_amplitude: T::Real,
        direction: SweepDirection,
        trunc: &TruncSvdParams,
    ) -> SplitResult<Self::Storage, Self::Layout, T::Real>;

    /// The state with `block`, normalized unless it is zero, in the place of
    /// the sites `(site, site + 1)`, and the norm of `block`.
    ///
    /// The outer legs of `block` must fit the neighboring sites, which is not
    /// checked.
    fn with_block_k(
        &self,
        site: usize,
        block: &Tensor<Self::Storage, Self::Layout>,
    ) -> (Self, T::Real);
}

impl<T: Scalar> CorrectionVectorOps<T> for Mps<DenseStorage<T>, DenseLayout> {
    const SQUARE_MPO: Option<MpoMap<DenseStorage<T>, DenseLayout>> =
        Some(|mpo| mpo.product(Host::shared().as_ref(), mpo));

    fn check_charges_k(&self, _b: &Self) -> Result<(), CorrectionVectorError> {
        Ok(())
    }

    fn identity_k(&self) -> Mpo<DenseStorage<T>, DenseLayout> {
        let phys: Vec<usize> = self.sites().iter().map(|s| s.shape()[1]).collect();
        Mpo::identity(&phys)
    }

    fn solve_block_k(
        &self,
        h_envs: &BraketEnvs<DenseStorage<T>, DenseLayout>,
        b_envs: &BraketEnvs<DenseStorage<T>, DenseLayout>,
        mpo: &Mpo<DenseStorage<T>, DenseLayout>,
        b: &Self,
        problem: &BlockProblem<'_, T::Real>,
    ) -> Result<BlockSolution<DenseStorage<T>, DenseLayout>, CorrectionVectorError> {
        let site = problem.site;
        let heff = EffectiveHamiltonian2Site::new(h_envs, self, mpo, site)?;
        let rhs = project(b_envs, b, site).map_err(CorrectionVectorError::Projection)?;
        solve_block(heff, &rhs, &current_block(self, site), problem)
    }

    fn split_block_k(
        solution: &BlockSolution<DenseStorage<T>, DenseLayout>,
        eta: T::Real,
        h_amplitude: T::Real,
        direction: SweepDirection,
        trunc: &TruncSvdParams,
    ) -> SplitResult<DenseStorage<T>, DenseLayout, T::Real> {
        split_block(
            &solution.x,
            &solution.hx,
            eta,
            h_amplitude,
            direction,
            trunc,
        )
    }

    fn with_block_k(&self, site: usize, block: &DenseTensor<T>) -> (Self, T::Real) {
        let (block, norm) = if block.norm() == T::Real::zero() {
            (block.clone(), T::Real::zero())
        } else {
            block.normalized()
        };
        let row_legs = &block.shape()[..2];
        let mut chain = self.clone();
        *chain.site_mut(site) = DenseTensor::eye(row_legs.iter().product()).split_leg(0, row_legs);
        *chain.site_mut(site + 1) = block.fuse_legs(0..2);
        (chain, norm)
    }
}

impl<T, S> CorrectionVectorOps<T> for Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>
where
    T: Scalar,
    S: Sector,
{
    const SQUARE_MPO: Option<MpoMap<BlockSparseStorage<T>, BlockSparseLayout<S>>> = None;

    fn check_charges_k(&self, b: &Self) -> Result<(), CorrectionVectorError> {
        for (site, (x0, b)) in self.sites().iter().zip(b.sites()).enumerate() {
            let [x0, b] = [x0, b].map(|t| &t.indices()[1]);
            if b != x0 {
                return Err(CorrectionVectorError::QnMismatch {
                    site,
                    field: "b.physical vs x0.physical",
                    detail: format!("{b:?} vs {x0:?}"),
                });
            }
        }
        let [x0, b] = [self, b].map(ChainCharge::new);
        if b != x0 {
            return Err(CorrectionVectorError::ChargeMismatch {
                b: b.to_string(),
                x0: x0.to_string(),
            });
        }
        Ok(())
    }

    fn identity_k(&self) -> Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>> {
        let phys: Vec<QNIndex<S>> = self
            .sites()
            .iter()
            .map(|s| s.indices()[1].clone())
            .collect();
        Mpo::identity(&phys)
    }

    fn solve_block_k(
        &self,
        h_envs: &BraketEnvs<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        b_envs: &BraketEnvs<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        mpo: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        b: &Self,
        problem: &BlockProblem<'_, T::Real>,
    ) -> Result<BlockSolution<BlockSparseStorage<T>, BlockSparseLayout<S>>, CorrectionVectorError>
    {
        let site = problem.site;
        let heff = EffectiveHamiltonian2SiteBlockSparse::new(h_envs, self, mpo, site)?;
        let rhs =
            block_sparse::project(b_envs, b, site).map_err(CorrectionVectorError::Projection)?;
        solve_block(
            heff,
            &rhs,
            &block_sparse::current_block(self, site),
            problem,
        )
    }

    fn split_block_k(
        solution: &BlockSolution<BlockSparseStorage<T>, BlockSparseLayout<S>>,
        eta: T::Real,
        h_amplitude: T::Real,
        direction: SweepDirection,
        trunc: &TruncSvdParams,
    ) -> SplitResult<BlockSparseStorage<T>, BlockSparseLayout<S>, T::Real> {
        block_sparse::split_block(
            &solution.x,
            &solution.hx,
            eta,
            h_amplitude,
            direction,
            trunc,
        )
    }

    fn with_block_k(&self, site: usize, block: &BlockSparseTensor<T, S>) -> (Self, T::Real) {
        let (block, norm) = if block.norm() == T::Real::zero() {
            (block.clone(), T::Real::zero())
        } else {
            let (block, norm) = block.data().normalized();
            (BlockSparseTensor::from_data(block), norm)
        };
        let (q, r) =
            qr(Host::shared().as_ref(), &block, 2).expect("a two-site tensor in the host order");
        let mut chain = self.clone();
        *chain.site_mut(site) = q;
        *chain.site_mut(site + 1) = r;
        (chain, norm)
    }
}

/// Where a block-sparse chain holds its charge.
#[derive(PartialEq)]
struct ChainCharge<S> {
    /// The charges of the left outer bond, as they enter the flux.
    left: Vec<S>,
    /// Those of the right outer bond.
    right: Vec<S>,
    /// The fluxes of all sites, fused.
    flux: S,
}

impl<S: Sector> ChainCharge<S> {
    fn new<T: Scalar>(chain: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>) -> Self {
        let charges = |leg: &QNIndex<S>| {
            leg.blocks()
                .iter()
                .map(|(charge, _)| leg.direction().apply(charge))
                .collect()
        };
        Self {
            left: charges(&chain.site(0).indices()[0]),
            right: charges(&chain.site(chain.len() - 1).indices()[2]),
            flux: chain
                .sites()
                .iter()
                .fold(S::identity(), |sum, site| sum.fuse(site.flux())),
        }
    }
}

impl<S: Sector> std::fmt::Display for ChainCharge<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "left {:?}, right {:?}, flux {:?}",
            self.left, self.right, self.flux
        )
    }
}
