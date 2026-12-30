//! Scalar trait for tensor element types
//!
//! Provides `Scalar` trait unifying real and complex floating-point types.
//! This auxiliary trait resolves E0592 (inherent impl overlap) that prevents
//! separate generic impls for `DenseTensorData<T: Float>` and
//! `DenseTensorData<Complex<T: Float>>`.

use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::backend::DispatchScalar;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for num_complex::Complex<f32> {}
    impl Sealed for num_complex::Complex<f64> {}
}

/// Scalar type for tensor elements (sealed trait).
///
/// Sealed: like its `DispatchScalar` supertrait, it admits only the four
/// types `ScalarKernels` has a method for (`f32`, `f64`, `Complex<f32>`,
/// `Complex<f64>`).
pub trait Scalar:
    sealed::Sealed
    + Clone
    + Copy
    + 'static
    + Send
    + Sync
    + Zero
    + One
    + std::ops::Add<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Mul<Self::Real, Output = Self>
    + DispatchScalar
{
    /// The real part type. Always `Scalar + Float` — supports both tensor
    /// element storage and floating-point math (`sqrt`, `exp`, etc.).
    type Real: Scalar + num_traits::Float;
    /// The complex type having this scalar's real type as its components.
    type Complex: Scalar;
    /// Absolute value (modulus), as the real type.
    fn abs(self) -> Self::Real;
    /// Real part.
    fn re(self) -> Self::Real;
    /// Imaginary part (always zero for real scalars).
    fn im(self) -> Self::Real;
    /// Multiply by a real factor.
    fn scale_real(self, factor: Self::Real) -> Self;
    /// Divide by a real divisor. Dividing per element avoids the
    /// intermediate overflow that scaling by a precomputed `1 / divisor`
    /// incurs when the divisor is subnormal-magnitude.
    fn div_real(self, divisor: Self::Real) -> Self;
    /// Complex conjugate (identity for real scalars).
    fn conj(self) -> Self;
    /// Widen into the corresponding complex type.
    fn into_complex(self) -> Self::Complex;
    /// Build from real and imaginary parts; for real scalars the
    /// imaginary part is ignored.
    fn from_real_imag(re: Self::Real, im: Self::Real) -> Self;
}

impl Scalar for f32 {
    type Real = f32;
    type Complex = Complex<f32>;
    #[inline]
    fn abs(self) -> Self::Real {
        self.abs()
    }
    #[inline]
    fn re(self) -> Self::Real {
        self
    }
    #[inline]
    fn im(self) -> Self::Real {
        0.0
    }
    #[inline]
    fn scale_real(self, factor: Self::Real) -> Self {
        self * factor
    }
    #[inline]
    fn div_real(self, divisor: Self::Real) -> Self {
        self / divisor
    }
    #[inline]
    fn conj(self) -> Self {
        self
    }
    #[inline]
    fn into_complex(self) -> Self::Complex {
        Complex::new(self, 0.0)
    }
    #[inline]
    fn from_real_imag(re: Self::Real, im: Self::Real) -> Self {
        let _ = im;
        re
    }
}

impl Scalar for f64 {
    type Real = f64;
    type Complex = Complex<f64>;
    #[inline]
    fn abs(self) -> Self::Real {
        self.abs()
    }
    #[inline]
    fn re(self) -> Self::Real {
        self
    }
    #[inline]
    fn im(self) -> Self::Real {
        0.0
    }
    #[inline]
    fn scale_real(self, factor: Self::Real) -> Self {
        self * factor
    }
    #[inline]
    fn div_real(self, divisor: Self::Real) -> Self {
        self / divisor
    }
    #[inline]
    fn conj(self) -> Self {
        self
    }
    #[inline]
    fn into_complex(self) -> Self::Complex {
        Complex::new(self, 0.0)
    }
    #[inline]
    fn from_real_imag(re: Self::Real, im: Self::Real) -> Self {
        let _ = im;
        re
    }
}

impl Scalar for Complex<f32> {
    type Real = f32;
    type Complex = Complex<f32>;
    #[inline]
    fn abs(self) -> Self::Real {
        self.norm()
    }
    #[inline]
    fn re(self) -> Self::Real {
        self.re
    }
    #[inline]
    fn im(self) -> Self::Real {
        self.im
    }
    #[inline]
    fn scale_real(self, factor: Self::Real) -> Self {
        Complex::new(self.re * factor, self.im * factor)
    }
    #[inline]
    fn div_real(self, divisor: Self::Real) -> Self {
        Complex::new(self.re / divisor, self.im / divisor)
    }
    #[inline]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }
    #[inline]
    fn into_complex(self) -> Self::Complex {
        self
    }
    #[inline]
    fn from_real_imag(re: Self::Real, im: Self::Real) -> Self {
        Complex::new(re, im)
    }
}

impl Scalar for Complex<f64> {
    type Real = f64;
    type Complex = Complex<f64>;
    #[inline]
    fn abs(self) -> Self::Real {
        self.norm()
    }
    #[inline]
    fn re(self) -> Self::Real {
        self.re
    }
    #[inline]
    fn im(self) -> Self::Real {
        self.im
    }
    #[inline]
    fn scale_real(self, factor: Self::Real) -> Self {
        Complex::new(self.re * factor, self.im * factor)
    }
    #[inline]
    fn div_real(self, divisor: Self::Real) -> Self {
        Complex::new(self.re / divisor, self.im / divisor)
    }
    #[inline]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }
    #[inline]
    fn into_complex(self) -> Self::Complex {
        self
    }
    #[inline]
    fn from_real_imag(re: Self::Real, im: Self::Real) -> Self {
        Complex::new(re, im)
    }
}

/// Whether the real and imaginary parts of every value are finite.
pub fn all_finite<T: Scalar>(values: &[T]) -> bool {
    values
        .iter()
        .all(|v| v.re().is_finite() && v.im().is_finite())
}

#[cfg(test)]
mod tests;
