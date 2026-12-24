//! Step / canonical-form / flux-propagation tests on the
//! n=2 fixture (boundary envs) and the n=3 fixture (one extended
//! env via `extend_right_step`).

use crate::dmrg::LocalEigensolverParams;
use crate::dmrg::heff_block_sparse::dmrg_2site_step_block_sparse;
use crate::krylov::{LanczosParams, LinearOp};
use crate::test_fixtures::dense_fixtures::{NO_TRUNC, smallest_eigenvalue};
use crate::test_fixtures::fixtures::{make_n3_mpo_f64, make_n3_mps_f64, n2_f64_chain};
use crate::two_site_heff::EffectiveHamiltonian2SiteBlockSparse;
use ariadnetor_mps::BraketEnvs;
use ariadnetor_mps::TensorChain;
use ariadnetor_tensor::MemoryOrder;
use ariadnetor_tensor::{ComputeBackendTensorExt, Host};
use ariadnetor_tensor::{Sector, U1Sector};

use ariadnetor_tensor::test_fixtures::densify_bsp_f64;

#[test]
fn bsp_heff_step_converges_with_an_extended_right_env() {
    let mps = make_n3_mps_f64();
    let mpo = make_n3_mpo_f64(1.5);
    let envs = BraketEnvs::build(&mps, &mpo, &mps).expect("envs build");

    // At site 0 of three, `right(2)` is contracted through MPS[2] and
    // W[2], a path the n=2 fixture cannot reach.
    let right_total_dim = envs.right(2).expect("right").shape()[0];
    assert!(
        right_total_dim > 1,
        "n=3 site=0 must exercise an extended right env; \
         got total_dim={right_total_dim} (single-sector dim-1 = boundary path, not bulk)"
    );

    let params = LocalEigensolverParams::Lanczos(LanczosParams {
        max_iter: 200,
        tol: 1e-12,
        seed: Some(7),
    });
    let trunc = NO_TRUNC;
    let result = dmrg_2site_step_block_sparse(&envs, &mps, &mpo, 0, &params, &trunc)
        .expect("step at site=0");
    assert!(result.converged);
    assert!(result.eigenvalue.is_finite());
}

#[test]
fn bsp_heff_step_eigenvalue_matches_eigh_on_bsp_flat() {
    let (mps, mpo, envs) = n2_f64_chain();
    let bsp_heff =
        EffectiveHamiltonian2SiteBlockSparse::new(&envs, &mps, &mpo, 0).expect("bsp heff");
    let dim = bsp_heff.dim();
    assert!(
        dim >= 2,
        "fixture dim should be >= 2 for a meaningful eigh oracle"
    );

    // Build H_bsp_flat column-by-column (column-major:
    // data[i + dim*j] = H[i, j]).
    let mut h_data = vec![0.0_f64; dim * dim];
    for j in 0..dim {
        let mut e_j = vec![0.0_f64; dim];
        e_j[j] = 1.0;
        let out = bsp_heff.apply(&Host::shared().dense(e_j, vec![dim]));
        for i in 0..dim {
            h_data[i + dim * j] = out.data_slice()[i];
        }
    }

    // Hermiticity assertion (real-symmetric for f64).
    for i in 0..dim {
        for j in (i + 1)..dim {
            let a = h_data[i + dim * j];
            let b = h_data[j + dim * i];
            assert!(
                (a - b).abs() <= 1e-10,
                "H_bsp_flat not symmetric at ({i},{j}): H[{i},{j}]={a}, H[{j},{i}]={b}"
            );
        }
    }

    let h_dense = Host::shared().dense(h_data, vec![dim, dim]);
    let eigh_smallest = smallest_eigenvalue(&h_dense);

    let params = LocalEigensolverParams::Lanczos(LanczosParams {
        max_iter: 200,
        tol: 1e-12,
        seed: Some(42),
    });
    let trunc = NO_TRUNC;
    let result = dmrg_2site_step_block_sparse(&envs, &mps, &mpo, 0, &params, &trunc).expect("step");
    assert!(result.converged, "Lanczos must converge");

    let diff = (result.eigenvalue - eigh_smallest).abs();
    assert!(
        diff <= 1e-10,
        "Lanczos eigenvalue {} vs eigh {} (|diff|={})",
        result.eigenvalue,
        eigh_smallest,
        diff
    );
}

#[test]
fn bsp_heff_step_uvt_canonical_form() {
    let (mps, mpo, envs) = n2_f64_chain();
    let params = LocalEigensolverParams::Lanczos(LanczosParams {
        max_iter: 200,
        tol: 1e-12,
        seed: Some(42),
    });
    let trunc = NO_TRUNC;
    let result = dmrg_2site_step_block_sparse(&envs, &mps, &mpo, 0, &params, &trunc).expect("step");

    let u_d = densify_bsp_f64(&result.u);
    let u_shape = u_d.shape().to_vec();
    let m: usize = u_shape[0] * u_shape[1];
    let n: usize = u_shape[2];
    let u_2d = u_d.reshape(vec![m, n]);
    let u_2d_rm = u_2d.reordered(MemoryOrder::RowMajor);
    let u_data = u_2d_rm.data_slice();
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0_f64;
            for k in 0..m {
                acc += u_data[k * n + i] * u_data[k * n + j];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            let diff = (acc - expected).abs();
            assert!(
                diff <= 1e-10,
                "U^†U at ({i},{j}) = {acc}, expected {expected} (|diff|={diff})"
            );
        }
    }

    let vt_d = densify_bsp_f64(&result.vt);
    let vt_shape = vt_d.shape().to_vec();
    let p: usize = vt_shape[0];
    let q: usize = vt_shape[1] * vt_shape[2];
    let vt_2d = vt_d.reshape(vec![p, q]);
    let vt_2d_rm = vt_2d.reordered(MemoryOrder::RowMajor);
    let vt_data = vt_2d_rm.data_slice();
    for i in 0..p {
        for j in 0..p {
            let mut acc = 0.0_f64;
            for k in 0..q {
                acc += vt_data[i * q + k] * vt_data[j * q + k];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            let diff = (acc - expected).abs();
            assert!(
                diff <= 1e-10,
                "Vt Vt^† at ({i},{j}) = {acc}, expected {expected} (|diff|={diff})"
            );
        }
    }
}

#[test]
fn bsp_heff_step_flux_propagation() {
    let (mps, mpo, envs) = n2_f64_chain();

    let psi_flux = mps.site(0).flux().fuse(mps.site(1).flux());
    assert_ne!(
        psi_flux,
        U1Sector::identity(),
        "fixture must have non-identity 2-site flux"
    );

    let params = LocalEigensolverParams::Lanczos(LanczosParams {
        max_iter: 200,
        tol: 1e-12,
        seed: Some(42),
    });
    let trunc = NO_TRUNC;
    let result = dmrg_2site_step_block_sparse(&envs, &mps, &mpo, 0, &params, &trunc).expect("step");

    assert_eq!(
        result.u.flux(),
        &U1Sector::identity(),
        "U.flux must be identity"
    );
    assert_eq!(result.vt.flux(), &psi_flux, "Vt.flux must equal psi_flux");
}

#[test]
fn bsp_heff_step_n2_edge_case() {
    let (mps, mpo, envs) = n2_f64_chain();
    let params = LocalEigensolverParams::Lanczos(LanczosParams::default());
    let trunc = NO_TRUNC;
    let result = dmrg_2site_step_block_sparse(&envs, &mps, &mpo, 0, &params, &trunc);
    assert!(result.is_ok(), "n=2 step must succeed at site=0");
    let r = result.unwrap();
    assert!(r.converged);
    assert!(r.eigenvalue.is_finite());
}
