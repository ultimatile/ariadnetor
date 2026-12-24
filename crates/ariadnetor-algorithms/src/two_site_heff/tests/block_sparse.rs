//! BlockSparse operator: the matvec against the Dense operator of the
//! densified chain, and every constructor check the inputs can fail.

use super::SITE;
use crate::krylov::LinearOp;
use crate::test_fixtures::fixtures::{densify_mpo_f64, densify_mps_f64};
use crate::test_fixtures::{other_order, panic_message};
use crate::two_site_heff::{
    EffectiveHamiltonian2Site, EffectiveHamiltonian2SiteBlockSparse, TwoSiteHeffError,
};
use approx::assert_abs_diff_eq;
use ariadnetor_core::ComputeBackend;
use ariadnetor_mps::{BraketEnvs, Mpo, Mps, TensorChain};
use ariadnetor_tensor::test_fixtures::{
    build_dense_psi_from_flat, dense_to_template_flat, densify_bsp_f64, legs,
    template_from_mps_pair,
};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, BlockSparseTensor, BlockSparseTensorData,
    ComputeBackendTensorExt, Direction, Host, Sector, U1Sector,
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

// Total dimensions around the block: physical 2 and 3, MPS bonds 2, 4
// and 5, MPO bonds 2, 3 and 4.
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

fn u1(sectors: Sectors) -> Vec<(U1Sector, usize)> {
    sectors.iter().map(|&(q, d)| (U1Sector(q), d)).collect()
}

fn random_site(specs: &[Leg], flux: U1Sector, rng: &mut StdRng) -> Site {
    BlockSparseTensor::random(legs(specs.iter().map(|&(s, d)| (u1(s), d))), flux, rng)
}

fn zero_site(specs: &[Leg], flux: U1Sector) -> Site {
    BlockSparseTensor::zeros(legs(specs.iter().map(|&(s, d)| (u1(s), d))), flux)
}

/// Environments of `⟨bra|W|ket⟩` with every slot the block needs.
fn envs_of(bra: &U1Mps, mpo: &U1Mpo, ket: &U1Mps) -> U1Envs {
    let mut envs = BraketEnvs::build(bra, mpo, ket).expect("build");
    envs.advance_left(bra, mpo, ket, 0).expect("advance_left");
    envs
}

fn chain() -> (U1Mps, U1Mpo, U1Envs) {
    let mut rng = StdRng::seed_from_u64(0x66);
    let id = U1Sector::identity();
    let mps = Mps::from_sites(
        (0..4)
            .map(|i| random_site(&mps_legs(i), id, &mut rng))
            .collect(),
    );
    let mpo = Mpo::from_sites(
        (0..4)
            .map(|i| random_site(&mpo_legs(i), id, &mut rng))
            .collect(),
    );
    let envs = envs_of(&mps, &mpo, &mps);
    (mps, mpo, envs)
}

fn error_at(envs: &U1Envs, mps: &U1Mps, mpo: &U1Mpo, site: usize) -> TwoSiteHeffError {
    EffectiveHamiltonian2SiteBlockSparse::new(envs, mps, mpo, site)
        .err()
        .expect("expected an error")
}

#[test]
fn matvec_matches_the_dense_operator() {
    let (mps, mpo, envs) = chain();
    let heff = EffectiveHamiltonian2SiteBlockSparse::new(&envs, &mps, &mpo, SITE).expect("heff");

    let (mps_d, mpo_d) = (densify_mps_f64(&mps), densify_mpo_f64(&mpo));
    let mut envs_d = BraketEnvs::build(&mps_d, &mpo_d, &mps_d).expect("dense build");
    envs_d
        .advance_left(&mps_d, &mpo_d, &mps_d, 0)
        .expect("dense advance_left");
    let heff_d = EffectiveHamiltonian2Site::new(&envs_d, &mps_d, &mpo_d, SITE).expect("dense heff");

    let mut rng = StdRng::seed_from_u64(0x77);
    let flat: Vec<f64> = (0..heff.dim())
        .map(|_| rng.random_range(-0.5..0.5))
        .collect();
    let v = Host::shared().dense(flat.clone(), vec![heff.dim()]);
    let template = template_from_mps_pair(mps.site(1), mps.site(2));
    let psi_d = build_dense_psi_from_flat(&flat, &template);

    let psi = heff.two_site_tensor(&v);
    assert_eq!(psi.flux(), &U1Sector::identity());
    assert_eq!(densify_bsp_f64(&psi).data_slice(), psi_d.data_slice());

    let out = heff.apply(&v);
    let out_d = heff_d
        .apply(&psi_d.reshape(vec![heff_d.dim()]))
        .reshape(vec![2, 2, 3, 5]);
    let expected = dense_to_template_flat(&out_d, &template);
    assert_eq!(out.shape(), &[heff.dim()]);
    assert!(expected.iter().any(|x| x.abs() > 1e-3), "trivial reference");
    for (a, b) in out.data_slice().iter().zip(&expected) {
        assert_abs_diff_eq!(*a, *b, epsilon = 1e-10);
    }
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
fn new_rejects_bad_lengths_sites_and_stale_environments() {
    let (mps, mpo, mut envs) = chain();
    let short_mps = Mps::from_sites(mps.sites()[..3].to_vec());
    let short_mpo = Mpo::from_sites(mpo.sites()[..2].to_vec());
    assert_eq!(
        error_at(&envs, &short_mps, &mpo, SITE),
        TwoSiteHeffError::LengthMismatch {
            mps: 3,
            mpo: 4,
            envs: 4
        }
    );
    assert_eq!(
        error_at(&envs, &mps, &short_mpo, SITE),
        TwoSiteHeffError::LengthMismatch {
            mps: 4,
            mpo: 2,
            envs: 4
        }
    );
    for site in [3, usize::MAX] {
        assert_eq!(
            error_at(&envs, &mps, &mpo, site),
            TwoSiteHeffError::InvalidSite { site, n_sites: 4 }
        );
    }
    assert_eq!(
        error_at(&envs, &mps, &mpo, 2),
        TwoSiteHeffError::StaleEnv {
            side: "left",
            index: 2
        }
    );
    for i in 1..3 {
        envs.advance_left(&mps, &mpo, &mps, i)
            .expect("advance_left");
    }
    assert_eq!(
        error_at(&envs, &mps, &mpo, SITE),
        TwoSiteHeffError::StaleEnv {
            side: "right",
            index: 3
        }
    );
}

/// `ShapeMismatch` at `SITE`.
fn shape(field: &'static str, expected: usize, actual: usize) -> TwoSiteHeffError {
    TwoSiteHeffError::ShapeMismatch {
        site: SITE,
        field,
        expected,
        actual,
    }
}

/// `QnMismatch` at `SITE`.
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

/// `legs` with leg `axis` replaced.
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
    error_at(&envs_of(&bra, &mpo, &mps), &mps, &mpo, SITE)
}

/// Every rank and extent check but the ranks of the environments, which
/// `BraketEnvs` only builds with rank 3.
#[test]
fn new_rejects_sites_of_the_wrong_shape() {
    const EMPTY: Sectors = &[];
    const SEVEN: Sectors = &[(0, 7)];
    let mps_leg = |i, axis, leg| mps_error(i, &with_leg(mps_legs(i), axis, leg));
    let mpo_leg = |i, axis, leg| mpo_error(i, &with_leg(mpo_legs(i), axis, leg));

    let cases = [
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

/// Every leg-pair check, once with other sectors of the same total
/// dimension and once with the wrong direction. The checks that a W's
/// bra direction equals the physical direction of the MPS have no case:
/// the ones before them already force it, a direction having two values.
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
            error_at(&envs_of(&mps, &mpo, &mps), &mps, &mpo, SITE)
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

/// `BraketEnvs` builds the environments in host order, so only the MPO
/// sites can be in the other one.
#[test]
fn new_rejects_mpo_sites_in_the_other_layout_order() {
    let host = Host::shared().preferred_order();
    let other = other_order(host);
    let (mps, good_mpo, envs) = chain();
    for (i, operand) in [(1, "w_i"), (2, "w_ip1")] {
        let mut mpo = good_mpo.clone();
        *mpo.site_mut(i) = BlockSparseTensor::from_data(BlockSparseTensorData::zeros(
            legs(mpo_legs(i).map(|(s, d)| (u1(s), d))),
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
