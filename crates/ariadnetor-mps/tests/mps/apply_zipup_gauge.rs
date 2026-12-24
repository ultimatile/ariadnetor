//! Zip-up apply against the gauge of the MPO and the spread of its norm.

use ariadnetor_core::backend::MemoryOrder;
use ariadnetor_linalg::{contract, tensordot};
use ariadnetor_mps::{
    ApplyMethod, Mpo, Mps, MpsOps, TensorChain, TruncErrTarget, TruncateParams, inner,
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
    apply_ok, bsp_mps_contract_full, cap, make_identity_mpo, make_identity_u1_mpo, mps_to_dense,
    random_mps, random_tensor, relative_frobenius, rm_dense_tensor, target_only,
};

type DenseMps = Mps<DenseStorage<f64>, DenseLayout>;
type DenseMpo = Mpo<DenseStorage<f64>, DenseLayout>;
type U1Mps = Mps<BlockSparseStorage<f64>, BlockSparseLayout<U1Sector>>;
type U1Mpo = Mpo<BlockSparseStorage<f64>, BlockSparseLayout<U1Sector>>;

fn u1_mps_to_dense(psi: &U1Mps) -> DenseTensor<f64> {
    densify_bsp_f64(&bsp_mps_contract_full(psi))
}

/// Row-major entries of a matrix far from unitary, and of its inverse.
const X: [f64; 4] = [20.0, 10.0, 0.0, 0.1];
const X_INV: [f64; 4] = [0.05, -5.0, 0.0, 10.0];

const MPO_BONDS: [usize; 7] = [1, 2, 2, 2, 2, 2, 1];

fn random_problem() -> (DenseMpo, DenseMps) {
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
fn regauged(op: &DenseMpo) -> DenseMpo {
    let backend = NativeBackend::new();
    let x = rm_dense_tensor(X.to_vec(), vec![2, 2]);
    let x_inv = rm_dense_tensor(X_INV.to_vec(), vec![2, 2]);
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
fn random_u1_problem() -> (U1Mpo, U1Mps) {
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

fn charge_zero_matrix([a, b, c, d]: [f64; 4]) -> BlockSparseTensor<f64, U1Sector> {
    let bond = sectors(&[(0, 2)]);
    let mut m = BlockSparseTensor::zeros(out_in_legs(bond.clone(), bond), U1Sector(0));
    let data = match m.order() {
        MemoryOrder::RowMajor => [a, b, c, d],
        MemoryOrder::ColumnMajor => [a, c, b, d],
    };
    m.block_data_mut(&BlockCoord(vec![0, 0]))
        .expect("the single charge-0 block")
        .copy_from_slice(&data);
    m
}

/// BlockSparse counterpart of [`regauged`].
fn regauged_u1(op: &U1Mpo) -> U1Mpo {
    let backend = NativeBackend::new();
    let (x, x_inv) = (charge_zero_matrix(X), charge_zero_matrix(X_INV));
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
///
/// Sweeping over the MPO in the gauge [`regauged`] leaves it in gives 8.1, and
/// 1.8 for its BlockSparse counterpart.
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
    assert!(ratio < 1.4, "{ratio}");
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

#[test]
fn a_charged_mpo_site_keeps_the_product() {
    let backend = NativeBackend::new();
    let (mut op, psi) = random_u1_problem();
    let legs = op.site(2).indices().to_vec();
    *op.site_mut(2) = BlockSparseTensor::random(legs, U1Sector(1), &mut StdRng::seed_from_u64(4));
    let zip_up = apply_ok(&backend, &op, &psi, None, ApplyMethod::ZipUp);
    let exact = apply_ok(&backend, &op, &psi, None, ApplyMethod::default());
    let distance = relative_frobenius(&u1_mps_to_dense(&zip_up), &u1_mps_to_dense(&exact));
    assert!(distance < 1e-12, "{distance}");
}

/// Factors on the sites of a three-site identity MPO, with product one.
const FACTORS: [f64; 3] = [6.0, 1.0 / 3.0, 0.5];

/// Nonzero entries `(left, phys, right)` of the sites of `0.8 |100⟩ + 0.6 |001⟩`,
/// with the charge so far as the bond index.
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
