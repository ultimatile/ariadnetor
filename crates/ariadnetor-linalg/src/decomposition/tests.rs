//! Unit tests for the dense truncated SVD on a row-major backend and for the
//! truncation helpers it shares with the block-sparse path. They reach the
//! `pub(crate)` kernel and the `pub(crate)` `RowMajorBackend`, which
//! integration tests cannot.

use ariadnetor_core::backend::MemoryOrder;
use ariadnetor_core::{Complex, Scalar};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{DenseTensor, DenseTensorData, Host, Tensor, flat_index};

use num_traits::Zero;

use super::{svd_dense, trunc_svd_dense, truncate_cols, truncate_rows};
use crate::permute_with_backend;
use crate::test_util::{RowMajorBackend, assert_close, assert_orthonormal, chi_only, frob_dist};

/// Flat buffer, in `order`, of the `rows × cols` matrix with entries `f(i, j)`.
fn layout<T: Clone + Zero>(
    rows: usize,
    cols: usize,
    order: MemoryOrder,
    f: impl Fn(usize, usize) -> T,
) -> Vec<T> {
    let mut data = vec![T::zero(); rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            data[flat_index(&[i, j], &[rows, cols], order)] = f(i, j);
        }
    }
    data
}

/// Entry of the Hilbert matrix, `1 / (i + j + 1)`.
fn hilbert(i: usize, j: usize) -> f64 {
    1.0 / (i + j + 1) as f64
}

/// Entry of a complex `3 × 4` matrix: the Hilbert entry plus an imaginary
/// part that is nonzero on every entry but `(0, 0)`, so `Aᵀ ≠ Aᴴ` and a
/// transpose / adjoint mix-up in a row-major SVD changes the result. Its
/// singular values are about `1.8847, 0.85209, 0.52018`.
fn complex_3x4_entry(i: usize, j: usize) -> Complex<f64> {
    assert!(i < 3 && j < 4, "({i}, {j}) lies outside the 3 × 4 fixture");
    let flat = 4 * i + j;
    Complex::new(hilbert(i, j), 0.1 * flat as f64 - 0.3 * (flat % 3) as f64)
}

/// `U diag(S) Vᴴ` of a truncated SVD, read through the order-aware accessor.
fn rank_chi_product<T: Scalar>(
    u: &DenseTensorData<T>,
    s: &DenseTensorData<T::Real>,
    vt: &DenseTensorData<T>,
) -> DenseTensor<T> {
    let (m, n) = (u.shape()[0], vt.shape()[1]);
    let mut product = DenseTensor::<T>::zeros(vec![m, n]);
    for i in 0..m {
        for j in 0..n {
            let mut acc = T::zero();
            for (l, &sigma) in s.data().iter().enumerate() {
                acc = acc + u.get(&[i, l]).scale_real(sigma) * vt.get(&[l, j]);
            }
            product.set([i, j], acc);
        }
    }
    product
}

/// Truncate the row-major `m × n` matrix with entries `entry(i, j)` to
/// `chi = 2` on `RowMajorBackend` and on `NativeBackend`, and check that the
/// row-major result is the native one in row-major layout.
///
/// U and Vt are fixed only up to a sign (real) or phase (complex) per
/// singular vector, so they are compared through the rank-2 product, which
/// is unique because every fixture has `σ₂ > σ₃`, and through their
/// orthonormality, rather than entry by entry.
fn check_row_major_matches_native<T: Scalar<Real = f64>>(
    m: usize,
    n: usize,
    entry: impl Fn(usize, usize) -> T,
) {
    let a = DenseTensorData::from_raw_parts(
        layout(m, n, MemoryOrder::RowMajor, entry),
        vec![m, n],
        MemoryOrder::RowMajor,
    );
    let params = chi_only(2);
    let (u, s, vt, err) = trunc_svd_dense(&RowMajorBackend::new(), &a, 1, &params).unwrap();
    let (u_ref, s_ref, vt_ref, err_ref) =
        trunc_svd_dense(&NativeBackend::new(), &a, 1, &params).unwrap();
    let label = format!("{m}x{n} {}", std::any::type_name::<T>());

    // Only the spectrum is needed here, to check the fixture's premise.
    let s_full = svd_dense(&NativeBackend::new(), &a, 1).unwrap().1;
    assert!(
        s_full.data()[1] > s_full.data()[2],
        "{label}: the rank-2 truncation is unique only when sigma_2 > sigma_3"
    );

    assert_eq!(u.shape(), &[m, 2], "{label}");
    assert_eq!(s.shape(), &[2], "{label}");
    assert_eq!(vt.shape(), &[2, n], "{label}");
    for order in [u.order(), s.order(), vt.order()] {
        assert_eq!(order, MemoryOrder::RowMajor, "{label}");
    }

    assert_close(s.data(), s_ref.data(), 1e-12);
    assert!(err > 0.0, "{label}: trunc_err must be nonzero");
    assert!(
        (err - err_ref).abs() <= 1e-12,
        "{label}: trunc_err {err} vs {err_ref}"
    );

    let product = rank_chi_product(&u, &s, &vt);
    let product_ref = rank_chi_product(&u_ref, &s_ref, &vt_ref);
    assert!(
        frob_dist(&product_ref, &DenseTensor::zeros(vec![m, n])) > 0.1,
        "{label}: reference product must be nonzero"
    );
    assert!(
        frob_dist(&product, &product_ref) <= 1e-12,
        "{label}: rank-2 product differs from the native one"
    );

    assert_orthonormal(&Tensor::from_data(u.clone()), &format!("{label} U columns"));
    let host = Host::shared();
    let vt_transposed =
        permute_with_backend(host.as_ref(), &Tensor::from_data(vt.clone()), &[1, 0]).unwrap();
    assert_orthonormal(&vt_transposed, &format!("{label} Vt rows"));
}

#[test]
fn trunc_svd_row_major_matches_native_tall() {
    check_row_major_matches_native::<f64>(4, 3, hilbert);
}

#[test]
fn trunc_svd_row_major_matches_native_wide() {
    check_row_major_matches_native::<f64>(3, 4, hilbert);
}

#[test]
fn trunc_svd_row_major_matches_native_complex() {
    check_row_major_matches_native::<Complex<f64>>(3, 4, complex_3x4_entry);
}

#[test]
fn truncate_cols_keeps_leading_columns() {
    let entry = |i: usize, j: usize| (10 * i + j) as f64;
    for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
        assert_eq!(
            truncate_cols(&layout(3, 4, order, entry), 3, 4, 2, order),
            layout(3, 2, order, entry),
            "{order:?}"
        );
    }
}

#[test]
fn truncate_rows_keeps_leading_rows() {
    let entry = |i: usize, j: usize| (10 * i + j) as f64;
    for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
        assert_eq!(
            truncate_rows(&layout(4, 3, order, entry), 4, 3, 2, order),
            layout(2, 3, order, entry),
            "{order:?}"
        );
    }
}

/// Each precondition of the truncation helpers panics with its own message
/// when violated, in either order.
#[test]
fn truncate_helpers_reject_violated_preconditions() {
    type Case = (&'static str, fn(MemoryOrder) -> Vec<f64>);
    let cases: [Case; 4] = [
        ("data is not an m × k_f matrix", |o| {
            truncate_cols(&[0.0; 5], 2, 3, 1, o)
        }),
        ("cannot keep 4 of 3 columns", |o| {
            truncate_cols(&[0.0; 6], 2, 3, 4, o)
        }),
        ("data is not a k_f × n matrix", |o| {
            truncate_rows(&[0.0; 5], 3, 2, 1, o)
        }),
        ("cannot keep 4 of 3 rows", |o| {
            truncate_rows(&[0.0; 6], 3, 2, 4, o)
        }),
    ];
    for (expected, call) in cases {
        for order in [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor] {
            let panic = std::panic::catch_unwind(|| call(order)).expect_err(expected);
            let message = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(message.contains(expected), "{order:?}: got {message:?}");
        }
    }
}
