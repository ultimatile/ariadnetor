//! Dense operator: the matvec against an explicit sum, and every
//! constructor check the inputs can fail.

use super::SITE;
use crate::krylov::LinearOp;
use crate::test_fixtures::dense_fixtures::{identity_mpo, product_state_mps, random_mps_c64};
use crate::test_fixtures::{envs_at, panic_message};
use crate::two_site_heff::{EffectiveHamiltonian2Site, TwoSiteHeffError};
use approx::assert_abs_diff_eq;
use ariadnetor_mps::{BraketEnvs, Mpo, Mps, TensorChain};
use ariadnetor_tensor::{ComputeBackendTensorExt, DenseLayout, DenseStorage, DenseTensor, Host};
use num_complex::Complex;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

type C64 = Complex<f64>;
type DenseMps = Mps<DenseStorage<C64>, DenseLayout>;
type DenseMpo = Mpo<DenseStorage<C64>, DenseLayout>;
type DenseEnvs = BraketEnvs<DenseStorage<C64>, DenseLayout>;

// The two-site tensor has shape [2, 3, 4, 5], so that swapping two of its
// legs changes the shape.
const PHYS: [usize; 4] = [2, 3, 4, 2];
const BONDS: [usize; 5] = [1, 2, 3, 5, 1];
const W_BONDS: [usize; 5] = [1, 2, 3, 4, 1];

fn random_data(len: usize, rng: &mut StdRng) -> Vec<C64> {
    (0..len)
        .map(|_| {
            Complex::new(
                rng.random_range(-0.5_f64..0.5),
                rng.random_range(-0.5_f64..0.5),
            )
        })
        .collect()
}

fn random_mpo() -> DenseMpo {
    let mut rng = StdRng::seed_from_u64(0x11);
    let sites = (0..PHYS.len())
        .map(|i| {
            let shape = vec![W_BONDS[i], PHYS[i], PHYS[i], W_BONDS[i + 1]];
            Host::shared().dense(random_data(shape.iter().product(), &mut rng), shape)
        })
        .collect();
    Mpo::from_sites(sites)
}

fn chain() -> (DenseMps, DenseMpo, DenseEnvs) {
    let mps = random_mps_c64(&PHYS, &BONDS, 0x22);
    let mpo = random_mpo();
    let envs = envs_at(&mps, &mpo, &mps, SITE);
    (mps, mpo, envs)
}

fn error_at(envs: &DenseEnvs, mps: &DenseMps, mpo: &DenseMpo, site: usize) -> TwoSiteHeffError {
    EffectiveHamiltonian2Site::new(envs, mps, mpo, site).expect_err("expected an error")
}

#[test]
fn two_site_tensor_keeps_the_buffer_and_restores_the_legs() {
    let (mps, mpo, envs) = chain();
    let heff = EffectiveHamiltonian2Site::new(&envs, &mps, &mpo, SITE).expect("heff");
    assert_eq!(heff.dim(), 2 * 3 * 4 * 5);

    let v = Host::shared().dense(
        random_data(heff.dim(), &mut StdRng::seed_from_u64(0x33)),
        vec![heff.dim()],
    );
    let psi = heff.two_site_tensor(&v);
    assert_eq!(psi.shape(), &[2, 3, 4, 5]);
    assert_eq!(psi.data_slice(), v.data_slice());
}

#[test]
fn two_site_tensor_rejects_a_vector_of_another_length() {
    let message = panic_message(|| {
        let (mps, mpo, envs) = chain();
        let heff = EffectiveHamiltonian2Site::new(&envs, &mps, &mpo, SITE).expect("heff");
        let len = heff.dim() + 1;
        heff.two_site_tensor(&DenseTensor::zeros(vec![len]));
    });
    assert!(message.contains("storage.flat_len() = 121"), "{message}");
}

/// `out[a, s, t, h] = Σ L[a, b, c] W_i[b, i, s, m] W_{i+1}[m, j, t, g]
/// R[h, g, f] ψ[c, i, j, f]`, summed element by element from the tensors
/// the module docs name for the block.
#[test]
fn matvec_matches_the_explicit_sum() {
    let (mps, mpo, envs) = chain();
    let heff = EffectiveHamiltonian2Site::new(&envs, &mps, &mpo, SITE).expect("heff");
    let shape = vec![2, 3, 4, 5];
    let v = Host::shared().dense(
        random_data(120, &mut StdRng::seed_from_u64(0x44)),
        vec![120],
    );
    let psi = v.reshape(shape.clone());
    let out = heff.apply(&v).reshape(shape);

    let left = envs.left(1).expect("left");
    let right = envs.right(3).expect("right");
    let (w_i, w_ip1) = (mpo.site(1), mpo.site(2));

    // Sum over the left half first: x[a, s, m, j, f].
    let half = |a: usize, s: usize, m: usize, j: usize, f: usize| -> C64 {
        let mut sum = Complex::new(0.0, 0.0);
        for b in 0..2 {
            for c in 0..2 {
                for i in 0..3 {
                    sum += left.get([a, b, c]) * w_i.get([b, i, s, m]) * psi.get([c, i, j, f]);
                }
            }
        }
        sum
    };
    for a in 0..2 {
        for s in 0..3 {
            let mut x = vec![Complex::new(0.0, 0.0); 3 * 4 * 5];
            for m in 0..3 {
                for j in 0..4 {
                    for f in 0..5 {
                        x[(m * 4 + j) * 5 + f] = half(a, s, m, j, f);
                    }
                }
            }
            for t in 0..4 {
                for h in 0..5 {
                    let mut expected = Complex::new(0.0, 0.0);
                    for m in 0..3 {
                        for j in 0..4 {
                            for f in 0..5 {
                                for g in 0..4 {
                                    expected += x[(m * 4 + j) * 5 + f]
                                        * w_ip1.get([m, j, t, g])
                                        * right.get([h, g, f]);
                                }
                            }
                        }
                    }
                    let actual = out.get([a, s, t, h]);
                    assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1e-10);
                    assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1e-10);
                }
            }
        }
    }
}

#[test]
fn new_rejects_chains_of_different_lengths() {
    let (mps, mpo, envs) = chain();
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
}

#[test]
fn new_rejects_sites_without_a_right_neighbor() {
    let (mps, mpo, envs) = chain();
    for site in [3, usize::MAX] {
        assert_eq!(
            error_at(&envs, &mps, &mpo, site),
            TwoSiteHeffError::InvalidSite { site, n_sites: 4 }
        );
    }

    let (mps, mpo) = (product_state_mps(1, 2), identity_mpo(1, 2));
    let envs = BraketEnvs::build(&mps, &mpo, &mps).expect("build");
    assert_eq!(
        EffectiveHamiltonian2Site::new(&envs, &mps, &mpo, 0).err(),
        Some(TwoSiteHeffError::InvalidSite {
            site: 0,
            n_sites: 1
        })
    );
}

#[test]
fn new_rejects_stale_environments() {
    let (mps, mpo, envs) = chain();
    assert_eq!(
        error_at(&envs, &mps, &mpo, 2),
        TwoSiteHeffError::StaleEnv {
            side: "left",
            index: 2
        }
    );
    assert_eq!(
        error_at(&envs_at(&mps, &mpo, &mps, 3), &mps, &mpo, SITE),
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

/// Every rank and extent check that reads an MPS or MPO site. Each case
/// replaces one site by a tensor of another shape.
#[test]
fn new_rejects_sites_of_the_wrong_shape() {
    let (mps, mpo, envs) = chain();

    let mps_cases: [(usize, &[usize], TwoSiteHeffError); 6] = [
        (1, &[2, 3], shape("MPS[i].rank", 3, 2)),
        (2, &[3, 4], shape("MPS[i+1].rank", 3, 2)),
        (1, &[2, 0, 3], shape("d_i (MPS[i] physical)", 1, 0)),
        (2, &[3, 0, 5], shape("d_ip1 (MPS[i+1] physical)", 1, 0)),
        (
            1,
            &[7, 3, 3],
            shape("left.bot_ket vs MPS[i].left_bond", 2, 7),
        ),
        (
            2,
            &[3, 4, 7],
            shape("right.bot_ket vs MPS[i+1].right_bond", 5, 7),
        ),
    ];
    for (site, dims, expected) in mps_cases {
        let mut bad = mps.clone();
        *bad.site_mut(site) = DenseTensor::zeros(dims.to_vec());
        assert_eq!(error_at(&envs, &bad, &mpo, SITE), expected);
    }

    let mpo_cases: [(usize, &[usize], TwoSiteHeffError); 12] = [
        (1, &[2, 3, 3], shape("W[i].rank", 4, 3)),
        (2, &[3, 4, 4], shape("W[i+1].rank", 4, 3)),
        (1, &[0, 3, 3, 3], shape("W[i].W_l", 1, 0)),
        (1, &[2, 3, 3, 0], shape("W[i].W_r (= W_mid)", 1, 0)),
        (2, &[3, 4, 4, 0], shape("W[i+1].W_r", 1, 0)),
        (1, &[7, 3, 3, 3], shape("left.W_bond vs W[i].W_l", 2, 7)),
        (2, &[3, 4, 4, 7], shape("right.W_bond vs W[i+1].W_r", 4, 7)),
        (
            1,
            &[2, 3, 3, 7],
            shape("W[i].W_r vs W[i+1].W_l (W_mid)", 7, 3),
        ),
        (
            1,
            &[2, 7, 3, 3],
            shape("W[i].d_ket vs MPS[i].physical", 7, 3),
        ),
        (
            1,
            &[2, 3, 7, 3],
            shape("W[i].d_bra vs MPS[i].physical", 7, 3),
        ),
        (
            2,
            &[3, 7, 4, 4],
            shape("W[i+1].d_ket vs MPS[i+1].physical", 7, 4),
        ),
        (
            2,
            &[3, 4, 7, 4],
            shape("W[i+1].d_bra vs MPS[i+1].physical", 7, 4),
        ),
    ];
    for (site, dims, expected) in mpo_cases {
        let mut bad = mpo.clone();
        *bad.site_mut(site) = DenseTensor::zeros(dims.to_vec());
        assert_eq!(error_at(&envs, &mps, &bad, SITE), expected);
    }
}

/// The extent checks that read the environments alone: a bra that is not
/// the ket, and an empty bond. Their ranks have no case, since
/// `BraketEnvs` only builds them with rank 3.
#[test]
fn new_rejects_environments_of_another_bra() {
    let (mps, mpo, _) = chain();
    let cases = [
        (
            [1, 7, 3, 5, 1],
            shape("left.bot_ket vs left.top_bra (bra=ket)", 2, 7),
        ),
        (
            [1, 2, 3, 7, 1],
            shape("right.bot_ket vs right.top_bra (bra=ket)", 5, 7),
        ),
        ([1, 0, 3, 5, 1], shape("chi_l (left bond)", 1, 0)),
        ([1, 2, 3, 0, 1], shape("chi_r (right bond)", 1, 0)),
    ];
    for (bonds, expected) in cases {
        let bra = random_mps_c64(&PHYS, &bonds, 0x55);
        let envs = envs_at(&bra, &mpo, &mps, SITE);
        assert_eq!(error_at(&envs, &mps, &mpo, SITE), expected);
    }
}
