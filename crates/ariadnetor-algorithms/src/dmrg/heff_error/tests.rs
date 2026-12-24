use super::*;
use crate::krylov::LanczosError;
use crate::two_site_heff::TwoSiteHeffError;

// The `?` on the Lanczos arm of the DMRG step relies on
// `From<LanczosError>` routing to the `Lanczos` variant with the payload
// intact. Pin it so the conversion cannot silently decay to a different
// variant or drop a diagnostic field.
#[test]
fn from_lanczos_error_preserves_payload_in_lanczos_variant() {
    let err: DmrgHeffError = LanczosError::NonFinite {
        iters: 7,
        eigenvalue: f64::NAN,
        residual: f64::INFINITY,
    }
    .into();
    match err {
        DmrgHeffError::Lanczos(LanczosError::NonFinite {
            iters,
            eigenvalue,
            residual,
        }) => {
            assert_eq!(iters, 7);
            assert!(eigenvalue.is_nan());
            assert_eq!(residual, f64::INFINITY);
        }
        other => panic!("expected DmrgHeffError::Lanczos(NonFinite), got {other:?}"),
    }
}

// Each constructor error of the effective Hamiltonian becomes the variant
// of the same name with every field in place. The numbers within a case
// differ, so a swap of two fields shows up.
#[test]
fn from_two_site_heff_error_preserves_variant_and_payload() {
    let cases = [
        (
            TwoSiteHeffError::LengthMismatch {
                mps: 1,
                mpo: 2,
                envs: 3,
            },
            "LengthMismatch { mps: 1, mpo: 2, envs: 3 }",
        ),
        (
            TwoSiteHeffError::InvalidSite {
                site: 1,
                n_sites: 2,
            },
            "InvalidSite { site: 1, n_sites: 2 }",
        ),
        (
            TwoSiteHeffError::StaleEnv {
                side: "left",
                index: 1,
            },
            "StaleEnv { side: \"left\", index: 1 }",
        ),
        (
            TwoSiteHeffError::ShapeMismatch {
                site: 1,
                field: "f",
                expected: 2,
                actual: 3,
            },
            "ShapeMismatch { site: 1, field: \"f\", expected: 2, actual: 3 }",
        ),
        (
            TwoSiteHeffError::QnMismatch {
                site: 1,
                field: "f",
                detail: "d".to_owned(),
            },
            "QnMismatch { site: 1, field: \"f\", detail: \"d\" }",
        ),
        (
            TwoSiteHeffError::OrderMismatch {
                operand: "w_i",
                detail: "d".to_owned(),
            },
            "OrderMismatch { operand: \"w_i\", detail: \"d\" }",
        ),
    ];
    for (err, expected) in cases {
        assert_eq!(format!("{:?}", DmrgHeffError::from(err)), expected);
    }
}
