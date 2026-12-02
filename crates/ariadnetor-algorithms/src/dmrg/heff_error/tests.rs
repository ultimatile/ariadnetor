use super::*;
use crate::krylov::LanczosError;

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
