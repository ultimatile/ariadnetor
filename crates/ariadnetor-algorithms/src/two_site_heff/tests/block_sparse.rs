use super::{SITE, assert_rejects_bad_lengths_sites_and_stale_envs, shape};
use crate::krylov::LinearOp;
use crate::test_fixtures::dense_fixtures::distance;
use crate::test_fixtures::fixtures::{densify_chain_f64, n2_f64_chain};
use crate::test_fixtures::{envs_at, other_order, panic_message};
use crate::two_site_heff::{
    EffectiveHamiltonian2Site, EffectiveHamiltonian2SiteBlockSparse, TwoSiteHeff, TwoSiteHeffError,
};
use ariadnetor_core::ComputeBackend;
use ariadnetor_mps::{BraketEnvs, Mpo, Mps, TensorChain};
use ariadnetor_tensor::test_fixtures::{
    build_dense_psi_from_flat, dense_to_template_flat, densify_bsp, legs, random_mpo_sites,
    random_mps_sites, template_from_mps_pair, u1_sectors as u1,
};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, BlockSparseTensorData,
    ComputeBackendTensorExt, DenseTensor, Direction, Host, QNIndex, Sector, U1Sector,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

type Site = BlockSparseTensor<f64, U1Sector>;
type U1Mps = Mps<BlockSparseStorage<f64>, BlockSparseLayout<U1Sector>>;
type U1Mpo = Mpo<BlockSparseStorage<f64>, BlockSparseLayout<U1Sector>>;
type U1Envs = BraketEnvs<BlockSparseStorage<f64>, BlockSparseLayout<U1Sector>>;
/// `(charge, dimension)` per sector.
type Sectors = &'static [(i32, usize)];
type Leg = (Sectors, Direction);

use Direction::{In, Out};

const PHYS: [Sectors; 4] = [
    &[(0, 1), (1, 1)],
    &[(0, 1), (1, 1)],
    &[(0, 2), (1, 1)],
    &[(0, 1), (1, 1)],
];
const BONDS: [Sectors; 5] = [
    &[(0, 1)],
    &[(0, 1), (1, 1)],
    &[(0, 1), (1, 2), (2, 1)],
    &[(1, 3), (2, 2)],
    &[(2, 1)],
];
const W_BONDS: [Sectors; 5] = [
    &[(0, 1)],
    &[(0, 1), (1, 1)],
    &[(-1, 1), (0, 2)],
    &[(0, 3), (1, 1)],
    &[(0, 1)],
];

fn mps_legs(i: usize) -> [Leg; 3] {
    [(BONDS[i], Out), (PHYS[i], Out), (BONDS[i + 1], In)]
}

fn mpo_legs(i: usize) -> [Leg; 4] {
    [
        (W_BONDS[i], Out),
        (PHYS[i], In),
        (PHYS[i], Out),
        (W_BONDS[i + 1], In),
    ]
}

fn u1_legs(specs: &[Leg]) -> Vec<QNIndex<U1Sector>> {
    legs(specs.iter().map(|&(s, d)| (u1(s), d)))
}

fn zero_site(specs: &[Leg], flux: U1Sector) -> Site {
    BlockSparseTensor::zeros(u1_legs(specs), flux)
}

fn chain() -> (U1Mps, U1Mpo, U1Envs) {
    let mut rng = StdRng::seed_from_u64(0x66);
    let id = U1Sector::identity();
    let phys = PHYS.map(u1);
    let mps = Mps::from_sites(random_mps_sites(
        &phys,
        &BONDS.map(u1),
        |_| id,
        || rng.random(),
    ));
    let mpo = Mpo::from_sites(random_mpo_sites(
        &phys,
        &phys,
        &W_BONDS.map(u1),
        |_| id,
        || rng.random(),
    ));
    let envs = envs_at(&mps, &mpo, &mps, SITE);
    (mps, mpo, envs)
}

fn error_at(envs: &U1Envs, mps: &U1Mps, mpo: &U1Mpo, site: usize) -> TwoSiteHeffError {
    EffectiveHamiltonian2SiteBlockSparse::new(envs, mps, mpo, site)
        .err()
        .expect("expected an error")
}

fn assert_matches_the_dense_operator(mps: &U1Mps, mpo: &U1Mpo, site: usize) {
    let envs = envs_at(mps, mpo, mps, site);
    let heff = EffectiveHamiltonian2SiteBlockSparse::new(&envs, mps, mpo, site).expect("heff");
    let (mps_d, mpo_d, envs_d) = densify_chain_f64(mps, mpo, site);
    let heff_d = EffectiveHamiltonian2Site::new(&envs_d, &mps_d, &mpo_d, site).expect("dense heff");

    let v = DenseTensor::<f64>::random(vec![heff.dim()], &mut StdRng::seed_from_u64(0x77));
    let template = template_from_mps_pair(mps.site(site), mps.site(site + 1));
    let psi_d = build_dense_psi_from_flat(v.data_slice(), &template);

    let psi = heff.two_site_tensor(&v);
    assert_eq!(psi.flux(), template.flux());
    assert_eq!(densify_bsp(&psi).data_slice(), psi_d.data_slice());
    assert_eq!(heff.flat_vector(&psi).data_slice(), v.data_slice());

    let out = heff.apply(&v);
    let out_d = heff_d
        .apply(&psi_d.reshape(vec![heff_d.dim()]))
        .reshape(template.shape().to_vec());
    let expected = dense_to_template_flat(&out_d, &template);
    assert!(expected.iter().any(|x| x.abs() > 1e-3), "trivial reference");
    let expected = Host::shared().dense(expected, vec![heff.dim()]);
    assert!(distance(&out, &expected) < 1e-10);
}

#[test]
fn matvec_matches_the_dense_operator() {
    let (mps, mpo, _) = chain();
    assert_matches_the_dense_operator(&mps, &mpo, SITE);
}

#[test]
fn matvec_of_a_charged_two_site_chain_matches_the_dense_operator() {
    let (mps, mpo, _) = n2_f64_chain();
    let flux = mps.site(0).flux().fuse(mps.site(1).flux());
    assert_ne!(flux, U1Sector::identity());
    assert_matches_the_dense_operator(&mps, &mpo, 0);
}

#[test]
fn two_site_tensor_rejects_a_vector_of_another_length() {
    let message = panic_message(|| {
        let (mps, mpo, envs) = chain();
        let heff =
            EffectiveHamiltonian2SiteBlockSparse::new(&envs, &mps, &mpo, SITE).expect("heff");
        let len = heff.dim() + 1;
        heff.two_site_tensor(&Host::shared().dense(vec![0.0; len], vec![len]));
    });
    assert!(message.contains("must have shape [dim]"), "{message}");
}

#[test]
fn flat_vector_rejects_a_tensor_of_other_legs_or_flux() {
    let message_for = |change: fn(&mut Vec<Leg>) -> U1Sector| {
        panic_message(move || {
            let (mps, mpo, envs) = chain();
            let heff =
                EffectiveHamiltonian2SiteBlockSparse::new(&envs, &mps, &mpo, SITE).expect("heff");
            let mut legs = vec![
                (BONDS[SITE], Out),
                (PHYS[SITE], Out),
                (PHYS[SITE + 1], Out),
                (BONDS[SITE + 2], In),
            ];
            let flux = change(&mut legs);
            heff.flat_vector(&zero_site(&legs, flux));
        })
    };
    let message = message_for(|_| U1Sector(1));
    assert!(message.contains("must have the flux"), "{message}");
    let message = message_for(|legs| {
        legs[1].0 = &[(0, 1), (2, 1)];
        U1Sector(0)
    });
    assert!(message.contains("must have the legs"), "{message}");
}

#[test]
fn new_rejects_bad_lengths_sites_and_stale_environments() {
    let (mps, mpo, _) = chain();
    assert_rejects_bad_lengths_sites_and_stale_envs(&mps, &mpo, error_at);
}

fn qn(field: &'static str, detail: String) -> TwoSiteHeffError {
    TwoSiteHeffError::QnMismatch {
        site: SITE,
        field,
        detail,
    }
}

fn sectors(field: &'static str, lhs: Sectors, rhs: Sectors) -> TwoSiteHeffError {
    qn(
        field,
        format!(
            "sector lists {:?} vs {:?} (must match by sector + per-sector dim)",
            u1(lhs),
            u1(rhs)
        ),
    )
}

fn not_opposite(field: &'static str, both: Direction) -> TwoSiteHeffError {
    qn(
        field,
        format!("directions {both:?} vs {both:?} (must be opposite)"),
    )
}

fn with_leg<const N: usize>(mut legs: [Leg; N], axis: usize, leg: Leg) -> [Leg; N] {
    legs[axis] = leg;
    legs
}

/// The error when site `i` of the MPS is replaced by one with `legs`.
fn mps_error(i: usize, legs: &[Leg]) -> TwoSiteHeffError {
    let (mut mps, mpo, envs) = chain();
    *mps.site_mut(i) = zero_site(legs, U1Sector::identity());
    error_at(&envs, &mps, &mpo, SITE)
}

/// The error when site `i` of the MPO is replaced by one with `legs`.
fn mpo_error(i: usize, legs: &[Leg]) -> TwoSiteHeffError {
    let (mps, mut mpo, envs) = chain();
    *mpo.site_mut(i) = zero_site(legs, U1Sector::identity());
    error_at(&envs, &mps, &mpo, SITE)
}

/// The error when the environments are built with a bra whose bond
/// `bond` is `leg` seen from the site on its left.
fn bra_error(bond: usize, (sectors, direction): Leg) -> TwoSiteHeffError {
    let (mps, mpo, _) = chain();
    let mut bra = mps.clone();
    let flipped = if direction == In { Out } else { In };
    let id = U1Sector::identity();
    *bra.site_mut(bond - 1) = zero_site(&with_leg(mps_legs(bond - 1), 2, (sectors, direction)), id);
    *bra.site_mut(bond) = zero_site(&with_leg(mps_legs(bond), 0, (sectors, flipped)), id);
    error_at(&envs_at(&bra, &mpo, &mps, SITE), &mps, &mpo, SITE)
}

/// The rank of the right environment has no case: `BraketEnvs` only
/// builds it with rank 3.
#[test]
fn new_rejects_sites_of_the_wrong_shape() {
    const EMPTY: Sectors = &[];
    const SEVEN: Sectors = &[(0, 7)];
    let mps_leg = |i, axis, leg| mps_error(i, &with_leg(mps_legs(i), axis, leg));
    let mpo_leg = |i, axis, leg| mpo_error(i, &with_leg(mpo_legs(i), axis, leg));

    let (mps, mut mpo, _) = chain();
    let extra: Leg = (&[(0, 1)], In);
    *mpo.site_mut(0) = zero_site(&[&mpo_legs(0)[..], &[extra]].concat(), U1Sector(0));
    let rank_4_left = envs_at(&mps, &mpo, &mps, SITE);

    let cases = [
        (
            error_at(&rank_4_left, &mps, &mpo, SITE),
            shape("left.rank", 3, 4),
        ),
        (mpo_error(1, &mpo_legs(1)[..3]), shape("W[i].rank", 4, 3)),
        (mpo_error(2, &mpo_legs(2)[..3]), shape("W[i+1].rank", 4, 3)),
        (mps_error(1, &mps_legs(1)[..2]), shape("MPS[i].rank", 3, 2)),
        (
            mps_error(2, &mps_legs(2)[..2]),
            shape("MPS[i+1].rank", 3, 2),
        ),
        (
            bra_error(1, (EMPTY, In)),
            shape("left.top_bra (chi_l) total_dim", 1, 0),
        ),
        (
            bra_error(3, (EMPTY, In)),
            shape("right.top_bra (chi_r) total_dim", 1, 0),
        ),
        (
            mps_leg(1, 1, (EMPTY, Out)),
            shape("MPS[i].physical total_dim", 1, 0),
        ),
        (
            mps_leg(2, 1, (EMPTY, Out)),
            shape("MPS[i+1].physical total_dim", 1, 0),
        ),
        (
            mpo_leg(1, 0, (EMPTY, Out)),
            shape("W[i].W_l total_dim", 1, 0),
        ),
        (
            mpo_leg(1, 3, (EMPTY, In)),
            shape("W[i].W_r total_dim", 1, 0),
        ),
        (
            mpo_leg(2, 3, (EMPTY, In)),
            shape("W[i+1].W_r total_dim", 1, 0),
        ),
        (
            mps_leg(1, 0, (SEVEN, Out)),
            shape("left.bot_ket vs MPS[i].left_bond total_dim", 2, 7),
        ),
        (
            bra_error(1, (SEVEN, In)),
            shape("left.bot_ket vs left.top_bra total_dim", 2, 7),
        ),
        (
            mps_leg(2, 2, (SEVEN, In)),
            shape("right.bot_ket vs MPS[i+1].right_bond total_dim", 5, 7),
        ),
        (
            bra_error(3, (SEVEN, In)),
            shape("right.bot_ket vs right.top_bra total_dim", 5, 7),
        ),
        (
            mpo_leg(1, 0, (SEVEN, Out)),
            shape("left.W_bond vs W[i].W_l total_dim", 2, 7),
        ),
        (
            mpo_leg(2, 3, (SEVEN, In)),
            shape("right.W_bond vs W[i+1].W_r total_dim", 4, 7),
        ),
        (
            mpo_leg(1, 3, (SEVEN, In)),
            shape("W[i].W_r vs W[i+1].W_l total_dim", 7, 3),
        ),
        (
            mpo_leg(1, 1, (SEVEN, In)),
            shape("W[i].d_ket vs MPS[i] phys total_dim", 7, 2),
        ),
        (
            mpo_leg(1, 2, (SEVEN, Out)),
            shape("W[i].d_bra vs MPS[i] phys total_dim", 7, 2),
        ),
        (
            mpo_leg(2, 1, (SEVEN, In)),
            shape("W[i+1].d_ket vs MPS[i+1] phys total_dim", 7, 3),
        ),
        (
            mpo_leg(2, 2, (SEVEN, Out)),
            shape("W[i+1].d_bra vs MPS[i+1] phys total_dim", 7, 3),
        ),
    ];
    for (actual, expected) in cases {
        assert_eq!(actual, expected);
    }
}

/// The checks that a W's bra direction equals the physical direction of
/// the MPS have no case: the ones before them already force it, a
/// direction having two values.
#[test]
fn new_rejects_legs_that_do_not_pair() {
    const TWO: Sectors = &[(5, 2)];
    const THREE: Sectors = &[(5, 3)];
    const FOUR: Sectors = &[(5, 4)];
    const FIVE: Sectors = &[(5, 5)];
    let mps_leg = |i, axis, leg| mps_error(i, &with_leg(mps_legs(i), axis, leg));
    let mpo_leg = |i, axis, leg| mpo_error(i, &with_leg(mpo_legs(i), axis, leg));

    let field = "left.bot_ket vs psi.axis 0 (MPS[i].left_bond)";
    assert_eq!(mps_leg(1, 0, (TWO, Out)), sectors(field, BONDS[1], TWO));
    assert_eq!(mps_leg(1, 0, (BONDS[1], In)), not_opposite(field, In));

    let field = "left.W_bond vs W[i].W_l";
    assert_eq!(mpo_leg(1, 0, (TWO, Out)), sectors(field, W_BONDS[1], TWO));
    assert_eq!(mpo_leg(1, 0, (W_BONDS[1], In)), not_opposite(field, In));

    let field = "psi.axis 1 (MPS[i].phys) vs W[i].ket";
    assert_eq!(mpo_leg(1, 1, (TWO, In)), sectors(field, PHYS[1], TWO));
    assert_eq!(mpo_leg(1, 1, (PHYS[1], Out)), not_opposite(field, Out));

    let field = "psi.axis 2 (MPS[i+1].phys) vs W[i+1].ket";
    assert_eq!(mpo_leg(2, 1, (THREE, In)), sectors(field, PHYS[2], THREE));
    assert_eq!(mpo_leg(2, 1, (PHYS[2], Out)), not_opposite(field, Out));

    let field = "W[i].W_r vs W[i+1].W_l";
    assert_eq!(
        mpo_leg(1, 3, (THREE, In)),
        sectors(field, THREE, W_BONDS[2])
    );
    assert_eq!(mpo_leg(1, 3, (W_BONDS[2], Out)), not_opposite(field, Out));

    let field = "psi.axis 3 (MPS[i+1].right_bond) vs right.bot_ket";
    assert_eq!(mps_leg(2, 2, (FIVE, In)), sectors(field, FIVE, BONDS[3]));
    assert_eq!(mps_leg(2, 2, (BONDS[3], Out)), not_opposite(field, Out));

    let field = "right.W_bond vs W[i+1].W_r";
    assert_eq!(mpo_leg(2, 3, (FOUR, In)), sectors(field, W_BONDS[3], FOUR));
    assert_eq!(mpo_leg(2, 3, (W_BONDS[3], Out)), not_opposite(field, Out));

    let field = "left.top_bra vs psi.axis 0 (MPS[i].left_bond)";
    assert_eq!(bra_error(1, (TWO, In)), sectors(field, TWO, BONDS[1]));
    assert_eq!(
        bra_error(1, (BONDS[1], Out)),
        qn(field, "directions In vs Out (must be equal)".to_owned())
    );

    let field = "right.top_bra vs psi.axis 3 (MPS[i+1].right_bond)";
    assert_eq!(bra_error(3, (FIVE, In)), sectors(field, FIVE, BONDS[3]));
    assert_eq!(
        bra_error(3, (BONDS[3], Out)),
        qn(field, "directions Out vs In (must be equal)".to_owned())
    );

    let field = "W[i].bra vs W[i].ket";
    assert_eq!(mpo_leg(1, 2, (TWO, Out)), sectors(field, TWO, PHYS[1]));
    assert_eq!(mpo_leg(1, 2, (PHYS[1], In)), not_opposite(field, In));

    let field = "W[i+1].bra vs W[i+1].ket";
    assert_eq!(mpo_leg(2, 2, (THREE, Out)), sectors(field, THREE, PHYS[2]));
    assert_eq!(mpo_leg(2, 2, (PHYS[2], In)), not_opposite(field, In));
}

/// The environments take their flux from the MPO sites they contract, so
/// a charged site 0 or 3 charges the left or the right environment.
#[test]
fn new_rejects_charged_environments_and_mpo_sites() {
    let (mps, good_mpo, good_envs) = chain();
    for (i, field) in [
        (0, "left.flux"),
        (3, "right.flux"),
        (1, "W[i].flux"),
        (2, "W[i+1].flux"),
    ] {
        let mut mpo = good_mpo.clone();
        *mpo.site_mut(i) = zero_site(&mpo_legs(i), U1Sector(1));
        let error = if i == 0 || i == 3 {
            error_at(&envs_at(&mps, &mpo, &mps, SITE), &mps, &mpo, SITE)
        } else {
            error_at(&good_envs, &mps, &mpo, SITE)
        };
        assert_eq!(
            error,
            qn(
                field,
                format!("{field} = {:?} (must be identity)", U1Sector(1))
            )
        );
    }
}

/// Of the four contracted tensors only the MPO sites can be in the other
/// order: `BraketEnvs` builds the environments in host order.
#[test]
fn new_rejects_mpo_sites_in_the_other_layout_order() {
    let host = Host::shared().preferred_order();
    let other = other_order(host);
    let (mps, good_mpo, envs) = chain();
    for (i, operand) in [(1, "w_i"), (2, "w_ip1")] {
        let mut mpo = good_mpo.clone();
        *mpo.site_mut(i) = BlockSparseTensor::from_data(BlockSparseTensorData::zeros(
            u1_legs(&mpo_legs(i)),
            U1Sector::identity(),
            other,
        ));
        assert_eq!(
            error_at(&envs, &mps, &mpo, SITE),
            TwoSiteHeffError::OrderMismatch {
                operand,
                detail: format!("layout order {other:?}, expected {host:?} (host preferred_order)"),
            }
        );
    }
}

#[test]
fn new_rejects_a_block_without_allowed_sectors() {
    let (mut mps, mpo, envs) = chain();
    *mps.site_mut(1) = zero_site(&mps_legs(1), U1Sector(9));
    assert_eq!(
        error_at(&envs, &mps, &mpo, SITE),
        qn(
            "psi_template",
            format!(
                "no flux-allowed (q_l, q_p, q_p, q_r) tuple satisfies psi_flux = {:?} \
                 given MPS[i].axis 0 = {:?}, MPS[i].axis 1 = {:?}, \
                 MPS[i+1].axis 1 = {:?}, MPS[i+1].axis 2 = {:?}",
                U1Sector(9),
                u1(BONDS[1]),
                u1(PHYS[1]),
                u1(PHYS[2]),
                u1(BONDS[3]),
            )
        )
    );
}
