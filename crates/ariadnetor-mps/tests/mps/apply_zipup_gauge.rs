//! Zip-up apply against the gauge of the MPO and the spread of its norm.

use ariadnetor_linalg::{contract, tensordot};
use ariadnetor_mps::{
    ApplyMethod, Mpo, Mps, MpsOps, TensorChain, TruncErrTarget, TruncateParams, apply_with_method,
    inner,
};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::Direction::{In, Out};
use ariadnetor_tensor::test_fixtures::{densify_bsp_f64, legs, out_in_legs};
use ariadnetor_tensor::{
    BlockCoord, BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, DenseLayout,
    DenseStorage, DenseTensor, OpsFor, Storage, StorageFor, TensorLayout, U1Sector,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::helpers::{
    apply_ok, bsp_mps_contract_full, cap, cm_dense_tensor, dense_basis_site,
    make_2site_entangled_u1_mps, make_identity_mpo, make_identity_u1_mpo, make_total_n_dense_mpo,
    make_total_n_u1_mpo, mps_to_dense, random_mps, random_tensor, relative_frobenius, target_only,
    with_site_scaled,
};

type U1Storage = BlockSparseStorage<f64>;
type U1Layout = BlockSparseLayout<U1Sector>;

fn u1_mps_to_dense(psi: &Mps<U1Storage, U1Layout>) -> DenseTensor<f64> {
    densify_bsp_f64(&bsp_mps_contract_full(psi))
}

/// A matrix far from unitary, and its inverse. Both are symmetric, so the
/// entries read the same in either memory order.
const X: [f64; 4] = [10.0, 3.0, 3.0, 1.0];
const X_INV: [f64; 4] = [1.0, -3.0, -3.0, 10.0];

const MPO_BONDS: [usize; 7] = [1, 2, 2, 2, 2, 2, 1];

fn random_problem() -> (
    Mpo<DenseStorage<f64>, DenseLayout>,
    Mps<DenseStorage<f64>, DenseLayout>,
) {
    let psi = random_mps(&[2; 6], &[1, 2, 4, 8, 4, 2, 1], 1);
    let mut rng = StdRng::seed_from_u64(101);
    let op = Mpo::from_sites(
        MPO_BONDS
            .windows(2)
            .map(|bond| random_tensor(vec![bond[0], 2, 2, bond[1]], &mut rng))
            .collect(),
    );
    (op, psi)
}

/// `op` with `X X⁻¹` inserted on every bond.
fn regauged(op: &Mpo<DenseStorage<f64>, DenseLayout>) -> Mpo<DenseStorage<f64>, DenseLayout> {
    let backend = NativeBackend::new();
    let [x, x_inv] = [X, X_INV].map(|m| cm_dense_tensor(m.to_vec(), vec![2, 2]));
    let mut op = op.clone();
    for j in 0..op.len() - 1 {
        *op.site_mut(j) = contract(&backend, op.site(j), &x, "abcd,de->abce").expect("X");
        *op.site_mut(j + 1) =
            contract(&backend, &x_inv, op.site(j + 1), "ea,abcd->ebcd").expect("X inverse");
    }
    op
}

fn sectors(sectors: &[(i32, usize)]) -> Vec<(U1Sector, usize)> {
    sectors.iter().map(|&(q, dim)| (U1Sector(q), dim)).collect()
}

/// BlockSparse counterpart of [`random_problem`], at total charge 3.
fn random_u1_problem() -> (Mpo<U1Storage, U1Layout>, Mps<U1Storage, U1Layout>) {
    let mut rng = StdRng::seed_from_u64(3);
    let phys = sectors(&[(0, 1), (1, 1)]);
    let psi_bonds = [
        sectors(&[(0, 1)]),
        sectors(&[(0, 1), (1, 1)]),
        sectors(&[(0, 1), (1, 2), (2, 1)]),
        sectors(&[(0, 1), (1, 3), (2, 3), (3, 1)]),
        sectors(&[(1, 1), (2, 2), (3, 1)]),
        sectors(&[(2, 1), (3, 1)]),
        sectors(&[(3, 1)]),
    ];
    let psi = psi_bonds
        .windows(2)
        .map(|bond| {
            let legs = legs([
                (bond[0].clone(), Out),
                (phys.clone(), Out),
                (bond[1].clone(), In),
            ]);
            BlockSparseTensor::random(legs, U1Sector(0), &mut rng)
        })
        .collect();
    let op = MPO_BONDS
        .windows(2)
        .map(|bond| {
            let legs = legs([
                (sectors(&[(0, bond[0])]), Out),
                (phys.clone(), In),
                (phys.clone(), Out),
                (sectors(&[(0, bond[1])]), In),
            ]);
            BlockSparseTensor::random(legs, U1Sector(0), &mut rng)
        })
        .collect();
    (Mpo::from_sites(op), Mps::from_sites(psi))
}

/// BlockSparse counterpart of [`regauged`].
fn regauged_u1(op: &Mpo<U1Storage, U1Layout>) -> Mpo<U1Storage, U1Layout> {
    let backend = NativeBackend::new();
    let bond = sectors(&[(0, 2)]);
    let [x, x_inv] = [X, X_INV].map(|m| {
        let legs = out_in_legs(bond.clone(), bond.clone());
        BlockSparseTensor::from_block_fn(legs, U1Sector(0), |_, _| m.to_vec())
    });
    let mut op = op.clone();
    for j in 0..op.len() - 1 {
        *op.site_mut(j) = tensordot(&backend, op.site(j), &x, &[3], &[0]).expect("X");
        *op.site_mut(j + 1) =
            tensordot(&backend, &x_inv, op.site(j + 1), &[1], &[0]).expect("X inverse");
    }
    op
}

/// Checks a truncated zip-up on two MPOs of the same operator.
fn check_gauge_independence<St, L>(
    (op, regauged): (&Mpo<St, L>, &Mpo<St, L>),
    psi: &Mps<St, L>,
    to_dense: fn(&Mps<St, L>) -> DenseTensor<f64>,
) where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<f64, Storage = St, Layout = L>,
    NativeBackend: OpsFor<St>,
{
    let backend = NativeBackend::new();
    let lossless = apply_ok(&backend, op, psi, None, ApplyMethod::ZipUp);
    for svd in [cap(3), target_only(TruncErrTarget::Relative(0.1))] {
        let params = TruncateParams::from(svd);
        let a = apply_ok(&backend, op, psi, Some(&params), ApplyMethod::ZipUp);
        let b = apply_ok(&backend, regauged, psi, Some(&params), ApplyMethod::ZipUp);
        assert!(
            a.max_bond_dim() < lossless.max_bond_dim(),
            "{params:?} must truncate: {:?}",
            a.bond_dims()
        );
        assert_eq!(a.bond_dims(), b.bond_dims(), "{params:?}");
        let distance = relative_frobenius(&to_dense(&b), &to_dense(&a));
        assert!(distance < 1e-10, "{params:?}: states differ by {distance}");
    }
}

#[test]
fn truncated_zip_up_does_not_depend_on_the_mpo_gauge() {
    let (op, psi) = random_problem();
    check_gauge_independence((&op, &regauged(&op)), &psi, mps_to_dense);
}

#[test]
fn truncated_zip_up_does_not_depend_on_the_mpo_gauge_block_sparse() {
    let (op, psi) = random_u1_problem();
    check_gauge_independence((&op, &regauged_u1(&op)), &psi, u1_mps_to_dense);
}

/// Ratio of the zip-up error to the density-matrix error at the same bond cap.
fn error_ratio_to_density_matrix<St, L>(
    op: &Mpo<St, L>,
    psi: &Mps<St, L>,
    to_dense: fn(&Mps<St, L>) -> DenseTensor<f64>,
) -> f64
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<f64, Storage = St, Layout = L>,
    NativeBackend: OpsFor<St>,
{
    let backend = NativeBackend::new();
    let exact = to_dense(&apply_ok(&backend, op, psi, None, ApplyMethod::default()));
    let params = TruncateParams::from(cap(3));
    let error = |method| {
        let phi = apply_ok(&backend, op, psi, Some(&params), method);
        relative_frobenius(&to_dense(&phi), &exact)
    };
    error(ApplyMethod::ZipUp) / error(ApplyMethod::DensityMatrix)
}

#[test]
fn zip_up_error_on_a_badly_gauged_mpo_is_near_the_density_matrix_error() {
    let (op, psi) = random_problem();
    let ratio = error_ratio_to_density_matrix(&regauged(&op), &psi, mps_to_dense);
    assert!(ratio < 2.0, "{ratio}");
}

#[test]
fn zip_up_error_on_a_badly_gauged_mpo_is_near_the_density_matrix_error_block_sparse() {
    let (op, psi) = random_u1_problem();
    let ratio = error_ratio_to_density_matrix(&regauged_u1(&op), &psi, u1_mps_to_dense);
    assert!(ratio < 1.2, "{ratio}");
}

/// The Frobenius norm of this MPO is `2^128`, beyond the range of `f32`.
#[test]
fn zip_up_on_a_long_f32_chain_does_not_overflow() {
    let backend = NativeBackend::new();
    let n = 256;
    let mut up = DenseTensor::<f32>::zeros(vec![1, 2, 1]);
    up.set([0, 0, 0], 1.0);
    let psi: Mps<DenseStorage<f32>, DenseLayout> = Mps::from_sites(vec![up; n]);
    let op = Mpo::identity(&vec![2; n]);

    let params = TruncateParams::from(cap(1));
    let phi = apply_ok(&backend, &op, &psi, Some(&params), ApplyMethod::ZipUp);
    let (norm_sq, overlap): (f32, f32) = (inner(&backend, &phi, &phi), inner(&backend, &psi, &phi));
    assert!((norm_sq - 1.0).abs() < 1e-3, "{norm_sq}");
    assert!((overlap - 1.0).abs() < 1e-3, "{overlap}");
}

fn check_zero_state<St, L>(
    op: &Mpo<St, L>,
    psi: &Mps<St, L>,
    to_dense: fn(&Mps<St, L>) -> DenseTensor<f64>,
) where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<f64, Storage = St, Layout = L>,
    NativeBackend: OpsFor<St>,
{
    let backend = NativeBackend::new();
    for params in [None, Some(&TruncateParams::from(cap(3)))] {
        let phi = apply_ok(&backend, op, psi, params, ApplyMethod::ZipUp);
        assert_eq!(to_dense(&phi).norm(), 0.0, "{params:?}");
    }
}

#[test]
fn zero_mpo_sites_give_the_zero_state() {
    let (mut op, psi) = random_problem();
    op.site_mut(2).scale(0.0);
    check_zero_state(&op, &psi, mps_to_dense);
    (0..op.len()).for_each(|j| op.site_mut(j).scale(0.0));
    check_zero_state(&op, &psi, mps_to_dense);
}

#[test]
fn zero_mpo_sites_give_the_zero_state_block_sparse() {
    let (mut op, psi) = random_u1_problem();
    op.site_mut(2).scale(0.0);
    check_zero_state(&op, &psi, u1_mps_to_dense);
    (0..op.len()).for_each(|j| op.site_mut(j).scale(0.0));
    check_zero_state(&op, &psi, u1_mps_to_dense);
}

/// Entries of this size are finite, but the norm of a few of them is not.
const HUGE: f64 = 1.7e308;
/// For [`HUGE`] on MPO site 0 and on site 1, a factor on the state that keeps the
/// product finite and the matrix cut at the bond where its SVD is accurate.
const SHRINK: [f64; 2] = [1e-200, 1e-3];

/// Checks zip-up of `huge_op` and `small_psi` against `op` and `psi`, of which they
/// are the multiples by [`HUGE`] and by `shrink`.
fn check_overflowing_site_norm<St, L>(
    [op, huge_op]: [&Mpo<St, L>; 2],
    [psi, small_psi]: [&Mps<St, L>; 2],
    shrink: f64,
    to_dense: fn(&Mps<St, L>) -> DenseTensor<f64>,
) where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<f64, Storage = St, Layout = L>,
    NativeBackend: OpsFor<St>,
{
    let backend = NativeBackend::new();
    let exact = to_dense(&apply_ok(&backend, op, psi, None, ApplyMethod::default()));
    let params = TruncateParams::from(cap(4));
    let phi = apply_with_method(
        &backend,
        huge_op,
        small_psi,
        Some(&params),
        ApplyMethod::ZipUp,
    )
    .expect("zip-up returns no error");
    let state = to_dense(&phi).scaled(1.0 / (HUGE * shrink));
    let distance = relative_frobenius(&state, &exact);
    assert!(distance < 1e-12, "{distance}");
}

#[test]
fn an_mpo_whose_site_norm_overflows_is_applied() {
    let op = make_total_n_dense_mpo(2);
    let psi = random_mps(&[2; 2], &[1, 2, 1], 5);
    for (j, shrink) in SHRINK.into_iter().enumerate() {
        let small_psi = with_site_scaled(&psi, 0, shrink);
        let mut huge_op = op.clone();
        huge_op.site_mut(j).scale(HUGE);
        assert!(huge_op.site(j).norm().is_infinite());
        check_overflowing_site_norm([&op, &huge_op], [&psi, &small_psi], shrink, mps_to_dense);
    }
}

#[test]
fn an_mpo_whose_site_norm_overflows_is_applied_block_sparse() {
    let op = make_total_n_u1_mpo(2);
    let psi = make_2site_entangled_u1_mps();
    for (j, shrink) in SHRINK.into_iter().enumerate() {
        let mut small_psi = psi.clone();
        small_psi.site_mut(0).scale(shrink);
        let mut huge_op = op.clone();
        huge_op.site_mut(j).scale(HUGE);
        assert!(huge_op.site(j).norm().is_infinite());
        check_overflowing_site_norm([&op, &huge_op], [&psi, &small_psi], shrink, u1_mps_to_dense);
    }
}

/// Checks an untruncated zip-up of an `op` that maps `psi` to itself.
fn check_keeps_state<St, L>(
    op: &Mpo<St, L>,
    psi: &Mps<St, L>,
    to_dense: fn(&Mps<St, L>) -> DenseTensor<f64>,
) where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<f64, Storage = St, Layout = L>,
    NativeBackend: OpsFor<St>,
{
    let phi = apply_with_method(&NativeBackend::new(), op, psi, None, ApplyMethod::ZipUp)
        .expect("zip-up returns no error");
    let distance = relative_frobenius(&to_dense(&phi), &to_dense(psi));
    assert!(distance < 1e-12, "{distance}");
}

/// Diagonal entries of the last MPO site. Dividing them by their norm makes the
/// second one zero.
const FAR_APART: [f64; 2] = [1e250, 1e-100];

#[test]
fn untruncated_zip_up_keeps_mpo_entries_far_apart_in_size() {
    let mut op = make_identity_mpo(2, 2);
    op.site_mut(0).scale(1.0 / FAR_APART[1]);
    for (p, value) in FAR_APART.into_iter().enumerate() {
        op.site_mut(1).set([0, p, p, 0], value);
    }
    let psi = Mps::from_sites(vec![dense_basis_site(0), dense_basis_site(1)]);
    check_keeps_state(&op, &psi, mps_to_dense);
}

#[test]
fn untruncated_zip_up_keeps_mpo_entries_far_apart_in_size_block_sparse() {
    let mut op = make_identity_u1_mpo(2);
    op.site_mut(0).scale(1.0 / FAR_APART[1]);
    for (p, value) in FAR_APART.into_iter().enumerate() {
        let block = op.site_mut(1).block_data_mut(&BlockCoord(vec![0, p, p, 0]));
        block.expect("a diagonal block")[0] = value;
    }
    // Drop the |10⟩ term, on which the MPO overflows.
    let mut psi = make_2site_entangled_u1_mps();
    let block = psi.site_mut(0).block_data_mut(&BlockCoord(vec![0, 1, 1]));
    block.expect("the charge-1 block")[0] = 0.0;
    check_keeps_state(&op, &psi, u1_mps_to_dense);
}

#[test]
fn a_charged_mpo_site_keeps_the_product() {
    let backend = NativeBackend::new();
    let (mut op, psi) = random_u1_problem();
    let legs = op.site(2).indices().to_vec();
    *op.site_mut(2) = BlockSparseTensor::random(legs, U1Sector(1), &mut StdRng::seed_from_u64(4));
    let params = TruncateParams::from(cap(64));
    let zip_up = apply_ok(&backend, &op, &psi, Some(&params), ApplyMethod::ZipUp);
    let exact = apply_ok(&backend, &op, &psi, None, ApplyMethod::default());
    let distance = relative_frobenius(&u1_mps_to_dense(&zip_up), &u1_mps_to_dense(&exact));
    assert!(distance < 1e-12, "{distance}");
}

/// Factors on the sites of a three-site identity MPO, with product one.
const FACTORS: [f64; 3] = [6.0, 1.0 / 3.0, 0.5];

/// Nonzero entries `(left, phys, right)` of the sites of `0.8 |100⟩ + 0.6 |001⟩`,
/// with the charge so far as the index of the two inner bonds.
const TWO_TERM_STATE: [[([usize; 3], f64); 2]; 3] = [
    [([0, 1, 1], 0.8), ([0, 0, 0], 0.6)],
    [([0, 0, 0], 1.0), ([1, 0, 1], 1.0)],
    [([0, 1, 0], 1.0), ([1, 0, 0], 1.0)],
];

/// `psi` has Schmidt values 0.8 and 0.6 on both bonds. The factors to the left of
/// a bond scale them to 3.6 and 1.2 at the smaller one, so an absolute target
/// between those cuts only the second bond.
fn check_absolute_target<St, L>(op: &Mpo<St, L>, psi: &Mps<St, L>)
where
    St: Storage + StorageFor<L>,
    L: TensorLayout,
    Mps<St, L>: MpsOps<f64, Storage = St, Layout = L>,
    NativeBackend: OpsFor<St>,
{
    let backend = NativeBackend::new();
    for (target, bonds) in [(1.1, [2, 2]), (1.3, [2, 1]), (3.5, [2, 1]), (3.7, [1, 1])] {
        let params = TruncateParams::from(target_only(TruncErrTarget::Absolute(target)));
        let phi = apply_ok(&backend, op, psi, Some(&params), ApplyMethod::ZipUp);
        assert_eq!(phi.bond_dims(), bonds, "target {target}");
    }
}

#[test]
fn absolute_target_sees_the_norm_each_mpo_site_came_with() {
    let mut sites = [[1, 2, 2], [2, 2, 2], [2, 2, 1]].map(|s| DenseTensor::zeros(s.to_vec()));
    for (site, entries) in sites.iter_mut().zip(TWO_TERM_STATE) {
        entries
            .iter()
            .for_each(|&(index, value)| site.set(index, value));
    }
    let psi = Mps::from_sites(sites.to_vec());
    let mut op = make_identity_mpo(3, 2);
    (0..3).for_each(|j| op.site_mut(j).scale(FACTORS[j]));
    check_absolute_target(&op, &psi);
}

#[test]
fn absolute_target_sees_the_norm_each_mpo_site_came_with_block_sparse() {
    let charges = sectors(&[(0, 1), (1, 1)]);
    let bonds = [
        sectors(&[(0, 1)]),
        charges.clone(),
        charges.clone(),
        sectors(&[(1, 1)]),
    ];
    let mut sites = Vec::new();
    for (bond, entries) in bonds.windows(2).zip(TWO_TERM_STATE) {
        let legs = legs([
            (bond[0].clone(), Out),
            (charges.clone(), Out),
            (bond[1].clone(), In),
        ]);
        let mut site = BlockSparseTensor::zeros(legs, U1Sector(0));
        for (index, value) in entries {
            let block = site.block_data_mut(&BlockCoord(index.to_vec()));
            block.expect("a 1x1x1 block").copy_from_slice(&[value]);
        }
        sites.push(site);
    }
    let psi = Mps::from_sites(sites);
    let mut op = make_identity_u1_mpo(3);
    (0..3).for_each(|j| op.site_mut(j).scale(FACTORS[j]));
    check_absolute_target(&op, &psi);
}
