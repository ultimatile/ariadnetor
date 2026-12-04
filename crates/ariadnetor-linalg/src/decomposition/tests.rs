//! Unit tests for the dense truncated SVD on a row-major backend and for the
//! truncation helpers it shares with the block-sparse path. They reach the
//! `pub(crate)` kernel and the `pub(crate)` `RowMajorBackend`, which
//! integration tests cannot.

use ariadnetor_core::backend::MemoryOrder;
use ariadnetor_core::{Complex, Scalar};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{DenseTensor, DenseTensorData, Host, Tensor, reorder_data};
use num_traits::{NumCast, ToPrimitive};

use super::{TruncSvdParams, trunc_svd_dense, truncate_cols, truncate_rows};
use crate::permute_with_backend;
use crate::test_util::{RowMajorBackend, assert_orthonormal, frob_dist};

/// Flat buffer, in `order`, of the `rows × cols` matrix with entries `f(i, j)`.
fn layout<T>(
    rows: usize,
    cols: usize,
    order: MemoryOrder,
    f: impl Fn(usize, usize) -> T,
) -> Vec<T> {
    (0..rows * cols)
        .map(|k| match order {
            MemoryOrder::RowMajor => f(k / cols, k % cols),
            MemoryOrder::ColumnMajor => f(k % rows, k / rows),
        })
        .collect()
}

/// Entry of the Hilbert matrix, `1 / (i + j + 1)`.
fn hilbert(i: usize, j: usize) -> f64 {
    1.0 / (i + j + 1) as f64
}

/// Complex `3 × 4` entry: the Hilbert entry plus an imaginary part that is
/// not symmetric in `(i, j)`, so `Aᵀ ≠ Aᴴ` and a transpose / adjoint mix-up
/// in a row-major SVD changes the result. Its singular values are about
/// `1.8847, 0.85209, 0.52018`.
fn complex_entry(i: usize, j: usize) -> Complex<f64> {
    let flat = 4 * i + j;
    Complex::new(hilbert(i, j), 0.1 * flat as f64 - 0.3 * (flat % 3) as f64)
}

fn real<T: Scalar>(x: f64) -> T::Real {
    <T::Real as NumCast>::from(x).expect("f64 fits the real type")
}

/// Host-ordered copy of a kernel output, for the host-backed helpers.
fn to_host<T: Scalar>(t: &DenseTensorData<T>) -> DenseTensor<T> {
    Tensor::from_data(reorder_data(t, MemoryOrder::ColumnMajor))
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
fn check_row_major_matches_native<T: Scalar>(
    m: usize,
    n: usize,
    entry: impl Fn(usize, usize) -> T,
) {
    let a = DenseTensorData::from_raw_parts(
        layout(m, n, MemoryOrder::RowMajor, entry),
        vec![m, n],
        MemoryOrder::RowMajor,
    );
    let params = TruncSvdParams {
        chi_max: Some(2),
        target_trunc_err: None,
    };
    let (u, s, vt, err) = trunc_svd_dense(&RowMajorBackend::new(), &a, 1, &params).unwrap();
    let (u_ref, s_ref, vt_ref, err_ref) =
        trunc_svd_dense(&NativeBackend::new(), &a, 1, &params).unwrap();
    let label = format!("{m}x{n} {}", std::any::type_name::<T>());

    assert_eq!(u.shape(), &[m, 2], "{label}");
    assert_eq!(s.shape(), &[2], "{label}");
    assert_eq!(vt.shape(), &[2, n], "{label}");
    for order in [u.order(), s.order(), vt.order()] {
        assert_eq!(order, MemoryOrder::RowMajor, "{label}");
    }

    let close = real::<T>(1e-12);
    let f64_of = |x: T::Real| x.to_f64().expect("the real type converts to f64");
    for (&x, &y) in s.data().iter().zip(s_ref.data()) {
        let (x, y) = (f64_of(x), f64_of(y));
        assert!((x - y).abs() <= 1e-12, "{label}: S {x} vs {y}");
    }
    let (err, err_ref) = (f64_of(err), f64_of(err_ref));
    assert!(err > 0.0, "{label}: trunc_err must be nonzero");
    assert!(
        (err - err_ref).abs() <= 1e-12,
        "{label}: trunc_err {err} vs {err_ref}"
    );

    let product = rank_chi_product(&u, &s, &vt);
    let product_ref = rank_chi_product(&u_ref, &s_ref, &vt_ref);
    assert!(
        frob_dist(&product_ref, &DenseTensor::zeros(vec![m, n])) > real::<T>(0.1),
        "{label}: reference product must be nonzero"
    );
    assert!(
        frob_dist(&product, &product_ref) <= close,
        "{label}: rank-2 product differs from the native one"
    );

    assert_orthonormal(&to_host(&u), &format!("{label} U columns"));
    let host = Host::shared();
    let vt_transposed = permute_with_backend(host.as_ref(), &to_host(&vt), &[1, 0]).unwrap();
    assert_orthonormal(&vt_transposed, &format!("{label} Vt rows"));
}

#[test]
fn trunc_svd_row_major_matches_column_major() {
    check_row_major_matches_native::<f64>(4, 3, hilbert);
    check_row_major_matches_native::<f64>(3, 4, hilbert);
    check_row_major_matches_native::<Complex<f64>>(3, 4, complex_entry);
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
