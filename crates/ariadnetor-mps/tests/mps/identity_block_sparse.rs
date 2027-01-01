//! Tests for `Mpo::identity` on block-sparse chains.

use ariadnetor_mps::{ApplyMethod, Mpo, TensorChain, VariationalInit, braket, inner};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::test_fixtures::{densify_bsp, u1_sectors};
use ariadnetor_tensor::{
    BlockSparseLayout, BlockSparseStorage, Direction, QNIndex, Sector, U1Sector, Z2Sector,
};

use super::helpers::{
    apply_ok, assert_block_sparse_close, bsp_mps_contract_full, dense_mpo, fixed_rank_src_params,
    make_3site_u1_mps_multipath_middle, make_identity_u1_mpo, relative_frobenius,
};
use super::linear_combine::{C64, DenseMpo};

type Operator<T, S> = Mpo<BlockSparseStorage<T>, BlockSparseLayout<S>>;

/// The identity on `legs` has the documented legs and flux, and the elements
/// of the dense identity.
fn check<S: Sector>(legs: &[QNIndex<S>]) {
    let identity: Operator<C64, S> = Mpo::identity(legs);
    let dims: Vec<usize> = legs.iter().map(QNIndex::total_dim).collect();
    let expected = DenseMpo::<C64>::identity(&dims);
    assert_eq!(identity.len(), legs.len());

    let bond = QNIndex::new(vec![(S::identity(), 1)], Direction::Out);
    for (leg, site) in legs.iter().zip(identity.sites()) {
        let expected_legs = [bond.clone(), leg.reversed(), leg.clone(), bond.reversed()];
        assert_eq!(site.indices(), expected_legs);
        assert_eq!(*site.flux(), S::identity());
    }
    for (site, expected) in dense_mpo(&identity).sites().iter().zip(expected.sites()) {
        assert_eq!(site.order(), expected.order());
        assert_eq!(site.data_slice(), expected.data_slice());
    }
}

#[test]
fn matches_the_dense_identity() {
    check(&[
        QNIndex::new(u1_sectors(&[(0, 2), (1, 1)]), Direction::Out),
        QNIndex::new(u1_sectors(&[(-1, 1), (1, 3)]), Direction::Out),
        QNIndex::new(u1_sectors(&[(0, 1), (1, 2)]), Direction::In),
    ]);
    let pair = |q, p| (U1Sector(q), Z2Sector::new(p));
    check(&[QNIndex::new(
        vec![(pair(0, 0), 1), (pair(1, 0), 1), (pair(1, 1), 2)],
        Direction::Out,
    )]);
}

#[test]
fn matches_a_hand_written_identity() {
    let leg = QNIndex::new(u1_sectors(&[(0, 1), (1, 1)]), Direction::Out);
    let identity: Operator<f64, _> = Mpo::identity(&[leg.clone(), leg.clone(), leg]);
    for (site, expected) in identity.sites().iter().zip(make_identity_u1_mpo(3).sites()) {
        assert_block_sparse_close(site, expected, f64::MIN_POSITIVE);
    }
}

#[test]
fn leaves_every_state_unchanged() {
    let backend = NativeBackend::new();
    let psi = make_3site_u1_mps_multipath_middle();
    let legs: Vec<_> = psi.sites().iter().map(|s| s.indices()[1].clone()).collect();
    let identity = Mpo::identity(&legs);

    let norm_sq: f64 = inner(&backend, &psi, &psi);
    let element: f64 = braket(&backend, &psi, &identity, &psi);
    assert!((element - norm_sq).abs() < 1e-13 * norm_sq);

    let expected = densify_bsp(&bsp_mps_contract_full(&psi));
    for method in [
        ApplyMethod::StreamingNaive { forward_cap: None },
        ApplyMethod::ZipUp,
        ApplyMethod::DensityMatrix,
        ApplyMethod::Variational {
            init: VariationalInit::ZipUp,
            max_sweeps: 4,
            tol: 1e-12,
        },
        ApplyMethod::SuccessiveRandomized(fixed_rank_src_params(usize::MAX, 1)),
    ] {
        let result = apply_ok(&backend, &identity, &psi, None, method);
        let error = relative_frobenius(&densify_bsp(&bsp_mps_contract_full(&result)), &expected);
        assert!(error < 1e-12, "{method:?}: {error}");
    }
}

#[test]
#[should_panic(expected = "Mpo::identity: pass at least one physical leg")]
fn rejects_an_empty_list() {
    Operator::<f64, U1Sector>::identity::<f64, QNIndex<U1Sector>>(&[]);
}

#[test]
#[should_panic(expected = "physical legs must hold at least one charge")]
fn rejects_a_leg_without_charges() {
    let leg = QNIndex::<U1Sector>::new(vec![], Direction::Out);
    let _: Operator<f64, _> = Mpo::identity(&[leg]);
}
