//! Tests for `Mpo::compress`.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::LinalgError;
use ariadnetor_mps::{CanonicalForm, CompressError, Mpo, Qubit, TensorChain, braket};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::DenseTensor;
use num_traits::ToPrimitive;

use super::helpers::{densify, frobenius_distance, random_mpo, random_mps, relative_frobenius};
use super::linear_combine::{C64, DenseMpo};
use super::product::malformed;

/// `Σ_j Z_j Z_{j+1} + 0.7 Σ_j X_j` on `n` spins 1/2, with bond dimension 3.
fn ising(n: usize) -> DenseMpo<f64> {
    let terms = [
        (0, 0, Qubit.id()),
        (0, 1, Qubit.z()),
        (0, 2, Qubit.x().scaled(0.7)),
        (1, 2, Qubit.z()),
        (2, 2, Qubit.id()),
    ];
    let sites = (0..n)
        .map(|j| {
            // The first site keeps the first row only, the last site the last
            // column.
            let rows = if j == 0 { 0..1 } else { 0..3 };
            let columns = if j + 1 == n { 2..3 } else { 0..3 };
            let mut site = DenseTensor::zeros(vec![rows.len(), 2, 2, columns.len()]);
            for (row, column, op) in &terms {
                if !(rows.contains(row) && columns.contains(column)) {
                    continue;
                }
                for (ket, bra) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let index = [*row, ket, bra, column - columns.start];
                    site.set(index, op.get([bra, ket]));
                }
            }
            site
        })
        .collect();
    Mpo::from_sites(sites)
}

#[test]
fn squared_ising_chain_compresses_without_changing() {
    let backend = NativeBackend::new();
    let h = ising(6);
    let squared = h.product(&backend, &h);
    assert_eq!(squared.bond_dims(), [9; 5]);

    let mut compressed = squared.clone();
    compressed.set_canonical_form(CanonicalForm::Mixed { center: 1 });
    compressed.compress(&backend, 1e-12).expect("finite sites");

    // On an edge site the squared operator acts only with 1, X and Z.
    assert_eq!(compressed.bond_dims(), [3, 5, 5, 5, 3]);
    assert_eq!(*compressed.canonical_form(), CanonicalForm::Unknown);
    let error = relative_frobenius(
        &densify(&backend, &compressed),
        &densify(&backend, &squared),
    );
    assert!(error < 1e-13, "{error}");

    let state = |seed| random_mps::<f64>(&[2; 6], &[1, 2, 3, 3, 3, 2, 1], seed);
    let (bra, ket) = (state(1), state(2));
    let expected: f64 = braket(&backend, &bra, &squared, &ket);
    let actual: f64 = braket(&backend, &bra, &compressed, &ket);
    assert!((actual / expected - 1.0).abs() < 1e-11);
}

#[test]
fn truncation_error_stays_within_the_bound() {
    let backend = NativeBackend::new();
    let bonds = [1, 4, 6, 6, 4, 1];
    let mpo = random_mpo::<C64>(&[(2, 3); 5], &bonds, 3);
    let dense = densify(&backend, &mpo);
    let norm = dense.norm();
    for rel_tol in [0.3, 0.6] {
        let mut compressed = mpo.clone();
        compressed
            .compress(&backend, rel_tol)
            .expect("finite sites");

        let (before, after) = (mpo.bond_dims(), compressed.bond_dims());
        assert!(after.iter().zip(&before).all(|(a, b)| a <= b));
        assert!(after != before, "rel_tol = {rel_tol}: nothing discarded");
        let error = frobenius_distance(&densify(&backend, &compressed), &dense);
        let bound = 4.0_f64.sqrt() * rel_tol * norm;
        assert!(error <= bound, "rel_tol = {rel_tol}: {error} > {bound}");
    }
}

/// `log2(c)` of an MPO that is `c > 0` times the identity with bond
/// dimension 1.
fn log2_identity_factor<T: Scalar + ToPrimitive>(mpo: &DenseMpo<T>, tol: f64) -> f64 {
    let (mut sign, mut log) = (1.0, 0.0);
    for site in mpo.sites() {
        assert_eq!(site.shape(), [1, 2, 2, 1]);
        let entry = |ket, bra| site.get([0, ket, bra, 0]).to_f64().expect("a real number");
        let c = entry(0, 0);
        assert!((entry(1, 1) / c - 1.0).abs() < tol);
        assert!((entry(0, 1) / c).abs() < tol && (entry(1, 0) / c).abs() < tol);
        sign *= c.signum();
        log += c.abs().log2();
    }
    assert_eq!(sign, 1.0);
    log
}

/// The norm of the operator on 300 sites, `2^151`, is beyond the range of
/// `f32`.
#[test]
fn compresses_a_short_chain_and_one_whose_norm_overflows() {
    for n in [2, 300] {
        let id = DenseMpo::<f32>::identity(&vec![2; n]);
        let mut twice = Mpo::linear_combine(&[&id, &id], &[1.0, 1.0]);
        assert_eq!(twice.max_bond_dim(), 2);

        twice
            .compress(&NativeBackend::new(), 1e-4)
            .expect("finite sites");

        assert_eq!(twice.max_bond_dim(), 1);
        assert!((log2_identity_factor(&twice, 1e-5) - 1.0).abs() < 1e-3);
        for site in twice.sites() {
            let norm = site.norm();
            assert!((0.5..=4.0).contains(&norm), "{norm}");
        }
    }
}

/// The product of the norms of two neighboring sites leaves the range of
/// `f64`, or the norm of a single site overflows or is subnormal.
#[test]
fn keeps_an_operator_with_sites_of_extreme_norm() {
    let large = 2.0_f64.powi(700);
    for scales in [
        &[1e-200, 1e-200, 1e200, 1e200][..],
        &[1e200, 1e200, 1e-200, 1e-200],
        &[SUBNORMAL, SUBNORMAL, large, large, large],
        &[large, large, large, SUBNORMAL, SUBNORMAL],
        &[1e-200, 1.0, 1.0, 1.7e308],
        &[1.7e308, 1.0, 1.0, 1e-200],
    ] {
        let mut mpo = scaled_identity(scales);

        mpo.compress(&NativeBackend::new(), 1e-12)
            .expect("finite sites");

        let expected: f64 = scales.iter().map(|c| c.log2()).sum();
        let error = (log2_identity_factor(&mpo, 1e-14) - expected).abs();
        assert!(error < 1e-11, "{scales:?}: {error}");
    }
}

/// `2^-1050`, which `powi` would round to zero.
const SUBNORMAL: f64 = f64::MIN_POSITIVE / (1 << 28) as f64;

/// The identity on spins 1/2, with site `j` multiplied by `scales[j]`.
fn scaled_identity(scales: &[f64]) -> DenseMpo<f64> {
    let id = DenseMpo::<f64>::identity(&vec![2; scales.len()]);
    let sites = id.sites().iter().zip(scales).map(|(s, &c)| s.scaled(c));
    Mpo::from_sites(sites.collect())
}

#[test]
fn zero_stays_zero() {
    let backend = NativeBackend::new();
    let random = random_mpo::<f64>(&[(2, 2); 3], &[1, 3, 3, 1], 4);
    for zero_sites in [vec![0], vec![1], vec![2], vec![0, 1, 2]] {
        let mut mpo = random.clone();
        for &j in &zero_sites {
            mpo.site_mut(j).scale(0.0);
        }

        mpo.compress(&backend, 1e-12).expect("finite sites");

        assert_eq!(mpo.bond_dims(), [1, 1], "{zero_sites:?}");
        assert_eq!(densify(&backend, &mpo).norm(), 0.0, "{zero_sites:?}");
        let norm = mpo.site(2).norm();
        assert!((0.25..=4.0).contains(&norm), "{zero_sites:?}: {norm}");
    }
}

fn assert_unchanged(actual: &DenseMpo<f64>, expected: &DenseMpo<f64>) {
    assert_eq!(actual.canonical_form(), expected.canonical_form());
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.sites().iter().zip(expected.sites()) {
        assert_eq!((a.shape(), a.order()), (e.shape(), e.order()));
        assert_eq!(a.data_slice(), e.data_slice());
    }
}

/// The error of compressing `mpo`, which must leave it unchanged.
fn compress_error(mpo: &DenseMpo<f64>, rel_tol: f64) -> CompressError {
    let mut compressed = mpo.clone();
    let result = compressed.compress(&NativeBackend::new(), rel_tol);
    assert_unchanged(&compressed, mpo);
    result.expect_err("the compression must fail")
}

#[test]
fn an_mpo_without_a_bond_stays_as_it_is() {
    for mpo in [random_mpo::<f64>(&[(2, 3)], &[1, 1], 5), Mpo::empty()] {
        let mut compressed = mpo.clone();
        compressed
            .compress(&NativeBackend::new(), 0.5)
            .expect("no SVD to fail");
        assert_unchanged(&compressed, &mpo);
    }
}

#[test]
fn rejects_an_invalid_tolerance() {
    for bonds in [&[1, 1][..], &[1, 2, 2, 1]] {
        let mpo = random_mpo::<f64>(&vec![(2, 2); bonds.len() - 1], bonds, 6);
        for rel_tol in [-1e-3, f64::NAN, f64::INFINITY] {
            let error = compress_error(&mpo, rel_tol);
            assert!(
                matches!(
                    error,
                    CompressError::Linalg(LinalgError::InvalidArgument(_))
                ),
                "{} sites, rel_tol = {rel_tol}: {error:?}",
                mpo.len()
            );
        }
    }
}

#[test]
#[should_panic(expected = "Mpo::compress: the sites next to bond 1 disagree on its dimension")]
fn rejects_an_mpo_whose_neighboring_sites_do_not_fit() {
    let _ = malformed().compress(&NativeBackend::new(), 1e-12);
}

#[test]
fn a_result_out_of_range_is_an_error() {
    for scale in [1.7e308, SUBNORMAL, f64::from_bits(1)] {
        let error = compress_error(&scaled_identity(&[scale; 2]), 1e-12);
        assert!(
            matches!(error, CompressError::OutOfRange),
            "scale {scale}: {error:?}"
        );
    }
}

#[test]
fn an_error_of_the_svd_leaves_the_mpo_as_it_was() {
    for j in 0..3 {
        let mut mpo = random_mpo::<f64>(&[(2, 2); 3], &[1, 3, 3, 1], 7);
        mpo.site_mut(j).set([0, 1, 0, 0], f64::INFINITY);
        mpo.set_canonical_form(CanonicalForm::Mixed { center: 1 });

        let error = compress_error(&mpo, 1e-12);
        assert!(
            matches!(error, CompressError::Linalg(LinalgError::Backend(_))),
            "site {j}: {error:?}"
        );
    }
}
