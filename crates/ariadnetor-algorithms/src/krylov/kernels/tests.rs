//! Direct unit tests for the private helpers `apply_checked`,
//! `sub_real_axpy`, `sub_two_real_axpy`, `sub_complex_axpy`, and
//! `random_unit_vector`.
use super::*;
use crate::test_fixtures::{PanicCase, panic_message};
use ariadnetor_core::MemoryOrder;
use num_complex::Complex;
use num_traits::Float;
use rand::SeedableRng;

fn real_from_f64<T: Scalar>(x: f64) -> T::Real {
    ariadnetor_core::try_real_from_f64::<T>(x).expect("test value must be representable in T::Real")
}

fn dense_from_real<T: Scalar>(values: &[f64]) -> DenseTensor<T> {
    let data: Vec<T> = values
        .iter()
        .map(|&x| T::from_real_imag(real_from_f64::<T>(x), T::Real::zero()))
        .collect();
    Host::shared().dense(data, vec![values.len()])
}

fn assert_dense_close<T>(got: &DenseTensor<T>, expected: &DenseTensor<T>, tol: T::Real)
where
    T: Scalar + std::fmt::Debug,
    T::Real: std::fmt::Debug,
{
    assert_eq!(got.shape(), expected.shape());
    let neg_one = T::Real::zero() - T::Real::one();
    for (i, (&g, &e)) in got
        .data_slice()
        .iter()
        .zip(expected.data_slice().iter())
        .enumerate()
    {
        let diff = Scalar::abs(g + e.scale_real(neg_one));
        assert!(
            diff <= tol,
            "mismatch at index {i}: got = {g:?}, expected = {e:?}, diff = {diff:?}",
        );
    }
}

fn check_sub_real_axpy<T>()
where
    T: Scalar + std::fmt::Debug,
    T::Real: std::fmt::Debug,
{
    let w = dense_from_real::<T>(&[10.0, 20.0, 30.0]);
    let v = dense_from_real::<T>(&[1.0, 2.0, 3.0]);
    let alpha = real_from_f64::<T>(2.0);
    let expected = dense_from_real::<T>(&[8.0, 16.0, 24.0]);
    let mut w = w;
    sub_real_axpy(&mut w, alpha, &v);
    assert_dense_close::<T>(&w, &expected, real_from_f64::<T>(1e-12));

    // Aliasing case: `w` shares its storage buffer with `v` via clone.
    // The copy-on-write detach in `data_slice_mut` must give `w` a private
    // buffer before the first write, so `w` becomes v - 2*v = [-1, -2, -3]
    // and `v` itself stays unmodified.
    let v_alias = dense_from_real::<T>(&[1.0, 2.0, 3.0]);
    let mut w_alias = v_alias.clone();
    sub_real_axpy(&mut w_alias, alpha, &v_alias);
    let expected_alias = dense_from_real::<T>(&[-1.0, -2.0, -3.0]);
    assert_dense_close::<T>(&w_alias, &expected_alias, real_from_f64::<T>(1e-12));
    let v_untouched = dense_from_real::<T>(&[1.0, 2.0, 3.0]);
    assert_dense_close::<T>(&v_alias, &v_untouched, real_from_f64::<T>(1e-12));
}

#[test]
fn sub_real_axpy_subtracts_alpha_v_for_real_and_complex() {
    check_sub_real_axpy::<f64>();
    check_sub_real_axpy::<Complex<f64>>();
}

fn check_sub_two_real_axpy<T>()
where
    T: Scalar + std::fmt::Debug,
    T::Real: std::fmt::Debug,
{
    let w = dense_from_real::<T>(&[10.0, 20.0]);
    let v = dense_from_real::<T>(&[1.0, 2.0]);
    let u = dense_from_real::<T>(&[4.0, 5.0]);
    let alpha = real_from_f64::<T>(2.0);
    let beta = real_from_f64::<T>(3.0);
    let expected = dense_from_real::<T>(&[-4.0, 1.0]);
    let mut w = w;
    sub_two_real_axpy(&mut w, alpha, &v, beta, &u);
    assert_dense_close::<T>(&w, &expected, real_from_f64::<T>(1e-12));

    // Aliasing case: `w` shares its storage buffer with `v` via clone. The
    // copy-on-write detach must keep the `v` read intact, so `w` becomes
    // v - 2*v - 3*u = -v - 3*u = [-13, -17] and `v` stays unmodified.
    let v_alias = dense_from_real::<T>(&[1.0, 2.0]);
    let u2 = dense_from_real::<T>(&[4.0, 5.0]);
    let mut w_alias = v_alias.clone();
    sub_two_real_axpy(&mut w_alias, alpha, &v_alias, beta, &u2);
    let expected_alias = dense_from_real::<T>(&[-13.0, -17.0]);
    assert_dense_close::<T>(&w_alias, &expected_alias, real_from_f64::<T>(1e-12));
    let v_untouched = dense_from_real::<T>(&[1.0, 2.0]);
    assert_dense_close::<T>(&v_alias, &v_untouched, real_from_f64::<T>(1e-12));
}

#[test]
fn sub_two_real_axpy_subtracts_alpha_v_and_beta_u_for_real_and_complex() {
    check_sub_two_real_axpy::<f64>();
    check_sub_two_real_axpy::<Complex<f64>>();
}

fn check_sub_complex_axpy<T>()
where
    T: Scalar + std::fmt::Debug,
    T::Real: std::fmt::Debug,
{
    let w = dense_from_real::<T>(&[10.0, 20.0, 30.0]);
    let v = dense_from_real::<T>(&[1.0, 2.0, 3.0]);
    let gamma = T::from_real_imag(real_from_f64::<T>(2.0), T::Real::zero());
    let expected = dense_from_real::<T>(&[8.0, 16.0, 24.0]);
    let mut w = w;
    sub_complex_axpy(&mut w, gamma, &v);
    assert_dense_close::<T>(&w, &expected, real_from_f64::<T>(1e-12));

    // Aliasing case: `w` shares its storage buffer with `v` via clone.
    // The copy-on-write detach in `data_slice_mut` must give `w` a
    // private buffer before the first write, so the result is exact
    // (v - gamma * v = [-1, -2, -3]) and `v` itself stays unmodified.
    let v_alias = dense_from_real::<T>(&[1.0, 2.0, 3.0]);
    let mut w_alias = v_alias.clone();
    sub_complex_axpy(&mut w_alias, gamma, &v_alias);
    let expected_alias = dense_from_real::<T>(&[-1.0, -2.0, -3.0]);
    assert_dense_close::<T>(&w_alias, &expected_alias, real_from_f64::<T>(1e-12));
    let v_untouched = dense_from_real::<T>(&[1.0, 2.0, 3.0]);
    assert_dense_close::<T>(&v_alias, &v_untouched, real_from_f64::<T>(1e-12));
}

#[test]
fn sub_complex_axpy_subtracts_gamma_v_and_is_alias_safe_for_real_and_complex() {
    check_sub_complex_axpy::<f64>();
    check_sub_complex_axpy::<Complex<f64>>();
}

fn check_random_unit_vector_matches_unaltered_path<T>()
where
    T: Scalar + std::fmt::Debug,
    T::Real: std::fmt::Debug,
{
    let dim = 4;
    let seed = 42_u64;

    let mut rng = StdRng::seed_from_u64(seed);
    let observed = random_unit_vector::<T>(dim, &mut rng);

    let mut rng = StdRng::seed_from_u64(seed);
    let raw: Vec<T> = (0..dim)
        .map(|_| {
            let re_f64: f64 = rng.random_range(-0.5..0.5);
            let im_f64: f64 = rng.random_range(-0.5..0.5);
            T::from_real_imag(real_from_f64::<T>(re_f64), real_from_f64::<T>(im_f64))
        })
        .collect();
    let raw_norm = raw
        .iter()
        .map(|&x| {
            let a = Scalar::abs(x);
            a * a
        })
        .fold(T::Real::zero(), |acc, x| acc + x)
        .sqrt();
    assert!(
        raw_norm > T::Real::zero(),
        "test seed must produce a non-zero sample so the un-overwritten path is exercised",
    );
    let inv_norm = T::Real::one() / raw_norm;
    let expected_data: Vec<T> = raw.iter().map(|&x| x.scale_real(inv_norm)).collect();
    let expected = Host::shared().dense(expected_data, vec![dim]);

    assert_dense_close::<T>(&observed, &expected, real_from_f64::<T>(1e-12));
}

#[test]
fn random_unit_vector_matches_unaltered_path_for_real_and_complex() {
    check_random_unit_vector_matches_unaltered_path::<f64>();
    check_random_unit_vector_matches_unaltered_path::<Complex<f64>>();
}

fn other_order(order: MemoryOrder) -> MemoryOrder {
    match order {
        MemoryOrder::RowMajor => MemoryOrder::ColumnMajor,
        MemoryOrder::ColumnMajor => MemoryOrder::RowMajor,
    }
}

#[test]
fn apply_checked_passes_through_output_in_the_input_order() {
    let v = dense_from_real::<f64>(&[1.0, 2.0, 3.0]);
    let op = |_: &DenseTensor<f64>| dense_from_real::<f64>(&[2.0, -4.0, 7.0]);
    let w = apply_checked(&op, &v);
    assert_eq!(w.order(), v.order());
    assert_eq!(w.data_slice(), &[2.0, -4.0, 7.0]);
}

#[test]
fn apply_checked_returns_output_of_the_other_order_in_the_input_order() {
    let v = dense_from_real::<f64>(&[1.0, 2.0, 3.0]);
    let op = |x: &DenseTensor<f64>| {
        let out = dense_from_real::<f64>(&[2.0, -4.0, 7.0]).reordered(other_order(x.order()));
        assert_ne!(out.order(), x.order());
        out
    };
    let w = apply_checked(&op, &v);
    assert_eq!(w.order(), v.order());
    assert_eq!(w.data_slice(), &[2.0, -4.0, 7.0]);
}

#[test]
fn apply_checked_rejects_output_whose_shape_is_not_the_input_shape() {
    let cases: [PanicCase; 2] = [
        Box::new(|| {
            let v = dense_from_real::<f64>(&[1.0, 2.0, 3.0]);
            let op = |_: &DenseTensor<f64>| Host::shared().dense(vec![0.0_f64; 4], vec![4]);
            drop(apply_checked(&op, &v));
        }),
        Box::new(|| {
            let v = dense_from_real::<f64>(&[1.0, 2.0, 3.0]);
            let op = |_: &DenseTensor<f64>| Host::shared().dense(vec![0.0_f64; 3], vec![3, 1]);
            drop(apply_checked(&op, &v));
        }),
    ];
    for f in cases {
        let message = panic_message(f);
        assert!(
            message.contains("LinearOp::apply must return a rank-1 tensor of shape [dim]"),
            "{message}"
        );
    }
}
