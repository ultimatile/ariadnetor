//! Entry-point validation of [`TruncSvdParams`] shared by the drivers.

use ariadnetor_linalg::TruncSvdParams;

/// Reject a `chi_max` of `Some(0)` and a `target_trunc_err` whose value is
/// not finite or is negative. `Err` names the constraint that failed.
pub(crate) fn validate_trunc_params(trunc: &TruncSvdParams) -> Result<(), &'static str> {
    if trunc.chi_max == Some(0) {
        return Err("trunc.chi_max must be > 0 if Some");
    }
    if let Some(target) = trunc.target_trunc_err {
        let te = target.value();
        if !te.is_finite() {
            return Err("trunc.target_trunc_err must be finite");
        }
        if te < 0.0 {
            return Err("trunc.target_trunc_err must be non-negative");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
