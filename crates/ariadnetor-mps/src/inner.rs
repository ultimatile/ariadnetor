//! Inner product, norm, and expectation values for MPS.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{contract, tensordot};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseLayout,
    DenseStorage, DenseTensor, Direction, OpsFor, QNIndex, Sector,
};
use num_traits::{Float, One};

use super::chain::TensorChain;
use super::types::{CanonicalForm, Mpo, Mps};

/// Compute the inner product ⟨ψ|φ⟩ of two MPS via the transfer matrix method.
///
/// Contracts left-to-right, accumulating a (χ_ψ × χ_φ) environment tensor.
///
/// # Panics
///
/// Panics if the MPS lengths differ or either is empty.
pub(super) fn inner_dense<T, B>(
    backend: &B,
    psi: &Mps<DenseStorage<T>, DenseLayout>,
    phi: &Mps<DenseStorage<T>, DenseLayout>,
) -> T
where
    T: Scalar,
    B: OpsFor<DenseStorage<T>>,
{
    let n = psi.len();
    assert_eq!(n, phi.len(), "MPS lengths must match");
    assert!(n > 0, "MPS must have at least one site");

    // Environment: (χ_ψ, χ_φ), starts as 1×1 identity.
    let mut env: DenseTensor<T> = DenseTensor::ones(vec![1, 1]);

    for j in 0..n {
        let psi_j = psi.site(j).conj();
        let phi_j = phi.site(j);

        // env(a,b) × conj(ψ)(a,d,c) → temp(b,d,c)
        let temp = contract(backend, &env, &psi_j, "ab,adc->bdc")
            .expect("inner product contraction failed");

        // temp(b,d,c) × φ(b,d,e) → new_env(c,e)
        env = contract(backend, &temp, phi_j, "bdc,bde->ce")
            .expect("inner product contraction failed");
    }

    // Final environment is 1×1; extract the single element.
    env.data_slice()[0]
}

/// Compute the norm ‖ψ‖ = √⟨ψ|ψ⟩.
///
/// The kernel exploits canonical form when available:
/// - `Left` / `Right`: returns 1.0 (normalized by construction).
/// - `Mixed`: returns Frobenius norm of the orthogonality center
///   tensor (O(d) where d is the center site size).
/// - Otherwise: full inner-product evaluation, O(n × χ³).
pub(super) fn norm_dense<T, B>(backend: &B, psi: &Mps<DenseStorage<T>, DenseLayout>) -> T::Real
where
    T: Scalar,
    B: OpsFor<DenseStorage<T>>,
{
    match psi.canonical_form() {
        CanonicalForm::Left | CanonicalForm::Right => T::Real::one(),
        CanonicalForm::Mixed { center } => psi.site(*center).norm(),
        _ => {
            let overlap = inner_dense(backend, psi, psi);
            overlap.re().sqrt()
        }
    }
}

/// Compute ⟨ψ|A|φ⟩ — the MPO-inserted inner product (bra-ket with operator).
pub(super) fn braket_dense<T, B>(
    backend: &B,
    psi: &Mps<DenseStorage<T>, DenseLayout>,
    op: &Mpo<DenseStorage<T>, DenseLayout>,
    phi: &Mps<DenseStorage<T>, DenseLayout>,
) -> T
where
    T: Scalar,
    B: OpsFor<DenseStorage<T>>,
{
    let n = psi.len();
    assert_eq!(n, phi.len(), "MPS lengths must match");
    assert_eq!(n, op.len(), "MPO length must match MPS length");
    assert!(n > 0, "must have at least one site");

    // Environment: (χ_ψ, χ_A, χ_φ), starts as 1×1×1.
    let mut env: DenseTensor<T> = DenseTensor::ones(vec![1, 1, 1]);

    for j in 0..n {
        let psi_j = psi.site(j).conj(); // bra: (ψ_L, d_bra, ψ_R)
        let a_j = op.site(j); // operator: (A_L, d_ket, d_bra, A_R)
        let phi_j = phi.site(j); // ket: (φ_L, d_ket, φ_R)

        // env(a,b,c) × conj(ψ)(a,d,e) → temp1(b,c,d,e)
        let temp1 = contract(backend, &env, &psi_j, "abc,ade->bcde")
            .expect("braket contraction step 1 failed");

        // temp1(b,c,d,e) × A(b,f,d,g) → temp2(c,e,f,g)
        let temp2 = contract(backend, &temp1, a_j, "bcde,bfdg->cefg")
            .expect("braket contraction step 2 failed");

        // temp2(c,e,f,g) × φ(c,f,h) → env_new(e,g,h)
        env = contract(backend, &temp2, phi_j, "cefg,cfh->egh")
            .expect("braket contraction step 3 failed");
    }

    // Final environment is 1×1×1; extract the single element.
    env.data_slice()[0]
}

/// Compute ⟨ψ|O_x|φ⟩ for every site `x`, with the same single-site operator
/// `O` placed at each site in turn. Entry `x` of the result is the value for
/// site `x`; an empty chain gives an empty vector.
///
/// `op` has legs `(out, in)`, the orientation of the
/// [`SiteOps`](crate::SiteOps) matrices: `op[s', s]` is `⟨s'|O|s⟩`, with
/// `s'` contracted with ψ and `s` with φ. An [`Mpo`] site orders these two
/// legs the other way around. Neither state is assumed to be normalized or
/// in any canonical form.
///
/// One right-to-left and one left-to-right sweep share the environments of
/// ⟨ψ|φ⟩ among the sites, so the cost is `O(n)` site contractions for a
/// chain of `n` sites, where one [`braket`](crate::braket) per site takes
/// `O(n²)`. The right environments of all bonds are held at the same time.
///
/// Dense-only: on a block-sparse chain the operator would also have to carry
/// its charge, which a [`DenseTensor`] cannot express. Use one
/// [`braket`](crate::braket) per site there.
///
/// # Panics
///
/// Panics if the MPS lengths differ, or if `op` is not `d × d` for the
/// physical dimension `d` of every site of both chains. Also panics if
/// either chain is malformed: a site that is not rank 3, adjacent bond
/// dimensions that disagree, or an edge bond whose dimension is not 1.
pub fn braket_each_site<T, B>(
    backend: &B,
    psi: &Mps<DenseStorage<T>, DenseLayout>,
    op: &DenseTensor<T>,
    phi: &Mps<DenseStorage<T>, DenseLayout>,
) -> Vec<T>
where
    T: Scalar,
    B: OpsFor<DenseStorage<T>>,
{
    let n = psi.len();
    assert_eq!(n, phi.len(), "braket_each_site: MPS lengths must match");
    for (name, chain) in [("psi", psi), ("phi", phi)] {
        for x in 0..n {
            let d = chain.site(x).shape()[1];
            assert_eq!(
                op.shape(),
                [d, d],
                "braket_each_site: operator shape must be [d, d] for the physical dimension d of {name} site {x}",
            );
        }
    }
    let ein = |a: &DenseTensor<T>, b: &DenseTensor<T>, spec: &str| {
        contract(backend, a, b, spec).expect("braket_each_site contraction failed")
    };

    // Environments of ⟨ψ|φ⟩ have legs (χ_ψ, χ_φ). `rights` holds the right
    // environments of sites n-1, ..., 0 in that order, so the left-to-right
    // sweep pops them in site order.
    let mut rights: Vec<DenseTensor<T>> = vec![DenseTensor::ones(vec![1, 1])];
    for x in (1..n).rev() {
        let right = &rights[rights.len() - 1];
        // φ(b,d,f) × right(c,f) → temp(b,d,c); conj(ψ)(a,d,c) × temp → (a,b)
        let temp = ein(phi.site(x), right, "bdf,cf->bdc");
        rights.push(ein(&psi.site(x).conj(), &temp, "adc,bdc->ab"));
    }

    let mut left = DenseTensor::ones(vec![1, 1]);
    let mut values = Vec::with_capacity(n);
    for x in 0..n {
        let right = rights.pop().expect("one right environment per site");
        // left(a,b) × conj(ψ)(a,d,c) → bra(b,d,c), shared by the value and
        // the next left environment.
        let bra = ein(&left, &psi.site(x).conj(), "ab,adc->bdc");
        let with_op = ein(&bra, op, "bdc,de->bec");
        let open = ein(&with_op, phi.site(x), "bec,bef->cf");
        values.push(ein(&open, &right, "cf,cf->").data_slice()[0]);
        left = ein(&bra, phi.site(x), "bdc,bdf->cf");
    }
    values
}

// ============================================================================
// BlockSparse inner product, norm, and braket
// ============================================================================

/// Compute the inner product ⟨ψ|φ⟩ for block-sparse MPS via the transfer
/// matrix method.
pub(super) fn inner_bsp<T, S, B>(
    backend: &B,
    psi: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    phi: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
) -> T
where
    T: Scalar,
    S: Sector,
    B: OpsFor<BlockSparseStorage<T>>,
{
    let n = psi.len();
    assert_eq!(n, phi.len(), "MPS lengths must match");
    assert!(n > 0, "MPS must have at least one site");

    let mut env = {
        let psi_left = &psi.site(0).data().layout().indices()[0];
        let phi_left = &phi.site(0).data().layout().indices()[0];
        let env_leg0 = QNIndex::new(psi_left.blocks().to_vec(), psi_left.direction());
        let phi_dir_flipped = match phi_left.direction() {
            Direction::Out => Direction::In,
            Direction::In => Direction::Out,
        };
        let env_leg1 = QNIndex::new(phi_left.blocks().to_vec(), phi_dir_flipped);
        let mut e = BlockSparseTensor::<T, S>::zeros(vec![env_leg0, env_leg1], S::identity());
        if let Some(d) = e.data_mut().block_data_mut(&BlockCoord(vec![0, 0])) {
            d[0] = T::one();
        }
        e
    };

    for j in 0..n {
        let bra_j = psi.site(j).dagger();
        let phi_j = phi.site(j);

        let step1 = tensordot(backend, &env, &bra_j, &[0], &[0])
            .expect("inner product step 1 contraction failed");

        env = tensordot(backend, &step1, phi_j, &[0, 1], &[0, 1])
            .expect("inner product step 2 contraction failed");
    }

    // Extract scalar from the final rank-2 env (shape [1, 1]).
    match env.data().block_data(&BlockCoord(vec![0, 0])) {
        None => T::zero(),
        Some(d) => {
            assert_eq!(
                d.len(),
                1,
                "final environment must be 1×1 (MPS boundary bonds must be dim 1)",
            );
            d[0]
        }
    }
}

/// Compute ⟨ψ|A|φ⟩ for block-sparse MPS/MPO via the transfer matrix method.
pub(super) fn braket_bsp<T, S, B>(
    backend: &B,
    psi: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    op: &Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>,
    phi: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
) -> T
where
    T: Scalar,
    S: Sector,
    B: OpsFor<BlockSparseStorage<T>>,
{
    let n = psi.len();
    assert_eq!(n, phi.len(), "MPS lengths must match");
    assert_eq!(n, op.len(), "MPO length must match MPS length");
    assert!(n > 0, "must have at least one site");

    let mut env = {
        let psi_left = &psi.site(0).data().layout().indices()[0];
        let a_left = &op.site(0).data().layout().indices()[0];
        let phi_left = &phi.site(0).data().layout().indices()[0];
        let flip = |d: Direction| match d {
            Direction::Out => Direction::In,
            Direction::In => Direction::Out,
        };
        let env_leg0 = QNIndex::new(psi_left.blocks().to_vec(), psi_left.direction());
        let env_leg1 = QNIndex::new(a_left.blocks().to_vec(), flip(a_left.direction()));
        let env_leg2 = QNIndex::new(phi_left.blocks().to_vec(), flip(phi_left.direction()));
        let mut e =
            BlockSparseTensor::<T, S>::zeros(vec![env_leg0, env_leg1, env_leg2], S::identity());
        if let Some(d) = e.data_mut().block_data_mut(&BlockCoord(vec![0, 0, 0])) {
            d[0] = T::one();
        }
        e
    };

    for j in 0..n {
        let bra_j = psi.site(j).dagger();
        let a_j = op.site(j);
        let phi_j = phi.site(j);

        let step1 =
            tensordot(backend, &env, &bra_j, &[0], &[0]).expect("braket step 1 contraction failed");

        let step2 = tensordot(backend, &step1, a_j, &[0, 2], &[0, 2])
            .expect("braket step 2 contraction failed");

        env = tensordot(backend, &step2, phi_j, &[0, 2], &[0, 1])
            .expect("braket step 3 contraction failed");
    }

    match env.data().block_data(&BlockCoord(vec![0, 0, 0])) {
        None => T::zero(),
        Some(d) => {
            assert_eq!(
                d.len(),
                1,
                "final braket environment must be 1×1×1 (boundary bonds must be dim 1)",
            );
            d[0]
        }
    }
}

/// Compute the norm ‖ψ‖ = √⟨ψ|ψ⟩ for a block-sparse MPS.
pub(super) fn norm_bsp<T, S, B>(
    backend: &B,
    psi: &Mps<BlockSparseStorage<T>, BlockSparseLayout<S>>,
) -> T::Real
where
    T: Scalar,
    S: Sector,
    B: OpsFor<BlockSparseStorage<T>>,
{
    match psi.canonical_form() {
        CanonicalForm::Left | CanonicalForm::Right => T::Real::one(),
        CanonicalForm::Mixed { center } => psi.site(*center).norm(),
        _ => {
            let overlap = inner_bsp(backend, psi, psi);
            overlap.re().sqrt()
        }
    }
}
