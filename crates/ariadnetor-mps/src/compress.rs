//! Compression of MPOs.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{LinalgError, TruncErrTarget, TruncSvdParams};
use ariadnetor_tensor::{DenseLayout, DenseStorage, OpsFor};
use num_traits::{Float, One, ToPrimitive, Zero};

use crate::canonicalize::left_qr_step;
use crate::chain::assert_bonds_match;
use crate::truncate::left_trunc_step;
use crate::{Mpo, SvdAbsorb, TensorChain};

impl<T: Scalar> Mpo<DenseStorage<T>, DenseLayout> {
    /// Reduce the bond dimensions by a truncated SVD at every bond. Dense
    /// only.
    ///
    /// Each SVD discards the smallest singular values, but never the largest
    /// one, as long as their norm stays within `rel_tol` times the norm of all
    /// singular values at that bond. For `n` sites the Frobenius norm of the
    /// change of the operator is then at most `sqrt(n - 1) * rel_tol` times
    /// that of the operator, up to rounding.
    ///
    /// The Frobenius norm bounds an expectation value only loosely: the norm
    /// of the identity grows exponentially with the number of sites, so on a
    /// long chain a term that matters for some states can lie below the
    /// tolerance and be discarded.
    ///
    /// The method is the rescaled SVD of Hubig, McCulloch and Schollwöck,
    /// [arXiv:1611.02498](https://arxiv.org/abs/1611.02498), which spreads the
    /// norm of the operator over the sites, so that it does not overflow on a
    /// long chain. The sites of the result are therefore not normalized, and
    /// its canonical form is `Unknown`. An MPO of fewer than two sites stays
    /// as it is.
    ///
    /// # Errors
    ///
    /// Returns [`LinalgError::InvalidArgument`] if `rel_tol` is negative or
    /// not finite, and the error of the SVD if one fails, as it does when a
    /// site holds a value that is not finite. The MPO is unchanged after an
    /// error.
    ///
    /// # Panics
    ///
    /// Panics if two neighboring sites disagree on the dimension of their
    /// bond.
    pub fn compress<B: OpsFor<DenseStorage<T>>>(
        &mut self,
        backend: &B,
        rel_tol: f64,
    ) -> Result<(), LinalgError> {
        let params = TruncSvdParams {
            chi_max: None,
            target_trunc_err: Some(TruncErrTarget::Relative(rel_tol)),
        };
        params.validate()?;
        assert_bonds_match(self, "Mpo::compress");

        let mut chain = self.clone();
        let n = chain.len();
        for j in 1..n {
            with_rescaled_site(&mut chain, j - 1, |chain| {
                left_qr_step(chain, j - 1, backend);
            });
        }
        for j in (1..n).rev() {
            with_rescaled_site(&mut chain, j, |chain| {
                left_trunc_step(chain, j, &params, SvdAbsorb::Right, backend)
            })?;
        }
        *self = chain;
        Ok(())
    }
}

/// Run `step`, which decomposes site `j` and passes one factor on to a
/// neighbor, with the site divided by a power of two chosen by its norm, and
/// multiply the factor that stays at site `j` by that power.
///
/// This does not change the operator, and it keeps the norm of the site out of
/// the factor passed on, which would otherwise grow from site to site.
fn with_rescaled_site<T: Scalar, R>(
    chain: &mut Mpo<DenseStorage<T>, DenseLayout>,
    j: usize,
    step: impl FnOnce(&mut Mpo<DenseStorage<T>, DenseLayout>) -> R,
) -> R {
    let one = T::Real::one();
    let two = one + one;
    let norm = chain.site(j).norm();
    let power = if norm.is_zero() {
        one
    } else {
        // Within these bounds the power and its reciprocal are both finite
        // and nonzero.
        let norm = norm
            .max(T::Real::min_positive_value())
            .min(T::Real::max_value() / two);
        let exponent = norm.log2().floor().to_i32();
        two.powi(exponent.expect("the exponent of a finite float fits i32"))
    };
    chain.site_mut(j).scale(power.recip());
    let result = step(chain);
    chain.site_mut(j).scale(power);
    result
}
