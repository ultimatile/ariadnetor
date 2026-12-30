//! Compression of MPOs.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{LinalgError, TruncErrTarget, TruncSvdParams};
use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensor, OpsFor};
use num_traits::{Float, One, ToPrimitive, Zero};

use crate::canonicalize::left_qr_step;
use crate::chain::assert_bonds_match;
use crate::truncate::left_trunc_step;
use crate::{Mpo, SvdAbsorb, TensorChain};

/// Errors of [`Mpo::compress`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CompressError {
    /// The tolerance is invalid, or an SVD failed.
    #[error(transparent)]
    Linalg(#[from] LinalgError),
    /// The norm of a site of the result overflows or underflows.
    #[error("the compressed MPO leaves the range of the scalar type")]
    OutOfRange,
}

impl<T: Scalar> Mpo<DenseStorage<T>, DenseLayout> {
    /// Reduce the bond dimensions by a truncated SVD at every bond. Dense
    /// only.
    ///
    /// Each SVD discards the smallest singular values, but never the largest
    /// one, as long as their norm stays within `rel_tol` times the norm of all
    /// singular values at that bond. For `n` sites the Frobenius norm of the
    /// change of the operator is then at most `sqrt(n - 1) * rel_tol` times
    /// that of the operator, up to rounding. The bound does not cover values
    /// that underflow during the computation, which is not detected. This can
    /// happen if the elements of a site differ by many orders of magnitude.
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
    /// Returns [`CompressError::Linalg`] if `rel_tol` is negative or not
    /// finite, or if an SVD fails, as it does when a site holds a value that
    /// is not finite, and [`CompressError::OutOfRange`] if the norm of a site
    /// of the result overflows or underflows. The MPO is unchanged after an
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
    ) -> Result<(), CompressError> {
        let params = TruncSvdParams {
            chi_max: None,
            target_trunc_err: Some(TruncErrTarget::Relative(rel_tol)),
        };
        params.validate()?;
        assert_bonds_match(self, "Mpo::compress");

        let n = self.len();
        if n < 2 {
            return Ok(());
        }

        // The operator is `chain` times two to the power of `exponent`. A
        // step multiplies a factor into a neighboring site, so all sites are
        // rescaled before the first one.
        let mut chain = self.clone();
        let mut exponent: i64 = (0..n).map(|j| take_exponent(chain.site_mut(j))).sum();
        for j in 0..n - 1 {
            exponent += take_exponent(chain.site_mut(j));
            left_qr_step(&mut chain, j, backend);
        }
        for j in (1..n).rev() {
            exponent += take_exponent(chain.site_mut(j));
            left_trunc_step(&mut chain, j, &params, SvdAbsorb::Right, backend)?;
        }

        // The shares differ by at most one and add up to `exponent`.
        for j in 0..n {
            let share = (exponent + j as i64).div_euclid(n as i64);
            let site = chain.site_mut(j);
            let is_zero = site.norm().is_zero();
            scale_by_power_of_two(site, share);
            if !is_zero && !site.norm().is_normal() {
                return Err(CompressError::OutOfRange);
            }
        }
        *self = chain;
        Ok(())
    }
}

/// Divide `site` by a power of two chosen by its norm, and return the
/// exponent.
fn take_exponent<T: Scalar>(site: &mut DenseTensor<T>) -> i64 {
    let norm = site.norm();
    if norm.is_zero() {
        return 0;
    }
    // The norm of a site can overflow although its elements are finite.
    let exponent = norm.min(T::Real::max_value()).log2().floor().to_i64();
    let exponent = exponent.expect("the exponent of a finite float is an integer");
    scale_by_power_of_two(site, -exponent);
    exponent
}

/// Multiply `site` by two to the power of `exponent`, in two steps because
/// the power can leave the range of the scalar type where the result does not.
fn scale_by_power_of_two<T: Scalar>(site: &mut DenseTensor<T>, exponent: i64) {
    let two = T::Real::one() + T::Real::one();
    let half = exponent / 2;
    site.scale(two.powi(half as i32));
    site.scale(two.powi((exponent - half) as i32));
}
