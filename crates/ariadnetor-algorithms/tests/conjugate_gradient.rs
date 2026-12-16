//! Tests for the conjugate-gradient linear solver.
//!
//! Validation strategy: drive the solver through a closure that applies a
//! dense matrix, and compare against an LU solve (`DenseHostOps::solve`),
//! which shares no code with CG. The dynamical-DMRG tests solve the real
//! form `((H − z)² + η²) X = b` and check that `(z − iη) X − H X`
//! reproduces the LU solution of the complex system `(z + iη − H) c = b`,
//! the identity the real form rests on.

use std::cell::Cell;

use ariadnetor_algorithms::krylov::{CgError, CgParams, CgResult, conjugate_gradient};
use ariadnetor_algorithms::test_fixtures::dense_fixtures::{
    matvec, random_hermitian_complex_f64, random_hermitian_f64,
};
use ariadnetor_algorithms::test_fixtures::{PanicCase, panic_message};
use ariadnetor_core::{MemoryOrder, Scalar};
use ariadnetor_linalg::{DenseHostOps, contract};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{ComputeBackendTensorExt, DenseTensor, Host, linear_combine};
use num_complex::Complex;
use num_traits::One;
use rand::SeedableRng;
use rand::rngs::StdRng;

type C64 = Complex<f64>;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn vector<T: Scalar>(data: Vec<T>) -> DenseTensor<T> {
    let n = data.len();
    Host::shared().dense(data, vec![n])
}

/// `s · I` of size `n`.
fn scalar_matrix<T: Scalar>(s: T, n: usize) -> DenseTensor<T> {
    vector(vec![s; n])
        .diag()
        .expect("a rank-1 tensor has a diagonal matrix")
}

fn diag_matrix(diag: &[f64]) -> DenseTensor<f64> {
    vector(diag.to_vec())
        .diag()
        .expect("a rank-1 tensor has a diagonal matrix")
}

fn random_vector(n: usize, seed: u64) -> DenseTensor<f64> {
    DenseTensor::<f64>::random(vec![n], &mut StdRng::seed_from_u64(seed))
}

fn neg_one<T: Scalar>() -> T {
    T::one().scale_real(-T::Real::one())
}

/// `a − b`.
fn difference<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> DenseTensor<T> {
    linear_combine(&[a, b], &[T::one(), neg_one()]).expect("difference")
}

/// `‖b − A x‖ / ‖b‖`, measured with the dense matrix.
fn relative_residual<T: Scalar<Real = f64>>(
    a: &DenseTensor<T>,
    b: &DenseTensor<T>,
    x: &DenseTensor<T>,
) -> f64 {
    difference(b, &matvec(a, x)).norm() / b.norm()
}

/// LU solution of `A x = b`.
fn lu_solve<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> DenseTensor<T> {
    let n = b.len();
    a.solve(&b.reshape_logical(vec![n, 1]), 1)
        .expect("LU solve")
        .reshape_logical(vec![n])
}

fn matmul<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> DenseTensor<T> {
    contract(&NativeBackend::new(), a, b, "ij,jk->ik").expect("matmul")
}

/// The dense matrix `(H − z)² + η²` of the real form, and the operator that
/// applies it as two products with `H − z`, the way a sweep applies the
/// local effective Hamiltonian twice.
fn ddmrg_real_form<T: Scalar<Real = f64>>(
    h: &DenseTensor<T>,
    z: f64,
    eta: f64,
) -> (DenseTensor<T>, impl Fn(&DenseTensor<T>) -> DenseTensor<T>) {
    let n = h.shape()[0];
    let real = |s: f64| T::from_real_imag(s, 0.0);
    let m =
        linear_combine(&[h, &scalar_matrix(real(z), n)], &[T::one(), neg_one()]).expect("H - z");
    let a = linear_combine(
        &[&matmul(&m, &m), &scalar_matrix(real(eta * eta), n)],
        &[T::one(), T::one()],
    )
    .expect("(H - z)^2 + eta^2");
    let op = move |v: &DenseTensor<T>| {
        let mmv = matvec(&m, &matvec(&m, v));
        linear_combine(&[&mmv, v], &[T::one(), real(eta * eta)]).expect("real-form matvec")
    };
    (a, op)
}

/// Element-wise lift of a real tensor, preserving its logical layout.
fn lift(t: &DenseTensor<f64>) -> DenseTensor<C64> {
    match *t.shape() {
        [n] => vector((0..n).map(|i| C64::new(t.get([i]), 0.0)).collect()),
        [rows, cols] => {
            let mut out = DenseTensor::<C64>::zeros(vec![rows, cols]);
            for i in 0..rows {
                for j in 0..cols {
                    out.set([i, j], C64::new(t.get([i, j]), 0.0));
                }
            }
            out
        }
        _ => unreachable!("lift takes vectors and matrices"),
    }
}

/// Distance between the correction vector `(z − iη) X − H X` rebuilt from
/// the real-form solution `X` and the LU solution of `(z + iη − H) c = b`,
/// relative to the latter.
fn correction_vector_error(
    h: &DenseTensor<C64>,
    b: &DenseTensor<C64>,
    x: &DenseTensor<C64>,
    z: f64,
    eta: f64,
) -> f64 {
    let n = b.len();
    let coefficient = linear_combine(
        &[&scalar_matrix(C64::new(z, eta), n), h],
        &[C64::one(), C64::new(-1.0, 0.0)],
    )
    .expect("z + i eta - H");
    let expected = lu_solve(&coefficient, b);
    let rebuilt = linear_combine(
        &[x, &matvec(h, x)],
        &[C64::new(z, -eta), C64::new(-1.0, 0.0)],
    )
    .expect("(z - i eta) X - H X");
    difference(&rebuilt, &expected).norm() / expected.norm()
}

fn params(max_iter: usize, tol: f64) -> CgParams {
    CgParams { max_iter, tol }
}

fn solve<T: Scalar>(
    op: &impl Fn(&DenseTensor<T>) -> DenseTensor<T>,
    b: &DenseTensor<T>,
    initial: Option<&DenseTensor<T>>,
    params: &CgParams,
) -> CgResult<T> {
    conjugate_gradient(op, b, initial, params).expect("conjugate_gradient")
}

// ---------------------------------------------------------------------------
// Agreement with LU
// ---------------------------------------------------------------------------

#[test]
fn cg_real_form_reproduces_the_correction_vector() {
    // z sits inside the spectrum of H, as E₀ + ω does for an ω inside the
    // excitation band, so H − z is indefinite and only η keeps the real form
    // positive definite.
    let (z, eta) = (0.3, 0.2);
    for &n in &[8usize, 32] {
        let h = random_hermitian_f64(n, 0xD0 + n as u64);
        let b = random_vector(n, 0xB0 + n as u64);
        let (a, op) = ddmrg_real_form(&h, z, eta);

        let result = solve(&op, &b, None, &params(20 * n, 1e-12));

        assert!(result.converged, "n = {n}: {result:?}");
        assert!(result.relative_residual <= 1e-12);
        let measured = relative_residual(&a, &b, &result.solution);
        assert!(measured <= 1e-11, "n = {n}: dense residual {measured}");
        let error = correction_vector_error(&lift(&h), &lift(&b), &lift(&result.solution), z, eta);
        assert!(error <= 1e-9, "n = {n}: correction vector error {error}");
    }
}

#[test]
fn cg_complex_real_form_reproduces_the_correction_vector() {
    let (z, eta) = (-0.4, 0.25);
    let n = 24;
    let h = random_hermitian_complex_f64(n, 0xC1);
    let b = linear_combine(
        &[&lift(&random_vector(n, 1)), &lift(&random_vector(n, 2))],
        &[C64::one(), C64::new(0.0, 1.0)],
    )
    .expect("complex rhs");
    let (_, op) = ddmrg_real_form(&h, z, eta);

    let result = solve(&op, &b, None, &params(20 * n, 1e-12));

    assert!(result.converged, "{result:?}");
    let error = correction_vector_error(&h, &b, &result.solution, z, eta);
    assert!(error <= 1e-9, "correction vector error {error}");
}

#[test]
fn cg_converges_in_as_many_iterations_as_distinct_eigenvalues() {
    // In exact arithmetic CG minimizes the A-norm error over a Krylov space
    // that, for an operator with k distinct eigenvalues, holds the solution
    // after k steps. Rounding keeps that within a step here.
    let distinct = [1.0, 4.0, 9.0];
    let diag: Vec<f64> = (0..12).map(|i| distinct[i % 3]).collect();
    let a = diag_matrix(&diag);
    let b = random_vector(12, 3);

    let result = solve(
        &|v: &DenseTensor<f64>| matvec(&a, v),
        &b,
        None,
        &params(50, 1e-12),
    );

    assert!(result.converged, "{result:?}");
    assert!(result.iters <= 3, "iters = {}", result.iters);
    let expected = lu_solve(&a, &b);
    assert!(difference(&result.solution, &expected).norm() <= 1e-12 * expected.norm());
}

// ---------------------------------------------------------------------------
// Starting guess
// ---------------------------------------------------------------------------

#[test]
fn cg_starts_from_the_exact_solution_without_iterating() {
    let n = 10;
    let h = random_hermitian_f64(n, 11);
    let (a, op) = ddmrg_real_form(&h, 0.0, 0.5);
    let b = random_vector(n, 12);
    let exact = lu_solve(&a, &b);

    let result = solve(&op, &b, Some(&exact), &params(100, 1e-10));

    assert_eq!(result.iters, 0);
    assert!(result.converged, "{result:?}");
    assert!(difference(&result.solution, &exact).norm() <= 1e-12 * exact.norm());
}

#[test]
fn cg_warm_start_from_a_nearby_frequency_needs_fewer_iterations() {
    // A sweep over a frequency grid hands the solution at ω to the solve at
    // the next ω; the warm start must be used, not discarded.
    let n = 40;
    let h = random_hermitian_f64(n, 21);
    let b = random_vector(n, 22);
    let eta = 0.3;
    let (_, op_prev) = ddmrg_real_form(&h, 0.50, eta);
    let (a, op) = ddmrg_real_form(&h, 0.52, eta);
    let tight = params(40 * n, 1e-11);
    let previous = solve(&op_prev, &b, None, &tight).solution;

    let cold = solve(&op, &b, None, &tight);
    let warm = solve(&op, &b, Some(&previous), &tight);

    assert!(
        cold.converged && warm.converged,
        "cold {cold:?}, warm {warm:?}"
    );
    assert!(
        warm.iters < cold.iters,
        "warm iters = {}, cold iters = {}",
        warm.iters,
        cold.iters
    );
    assert!(relative_residual(&a, &b, &warm.solution) <= 1e-10);
}

// ---------------------------------------------------------------------------
// Tolerance
// ---------------------------------------------------------------------------

#[test]
fn cg_tolerance_is_relative_to_the_rhs_norm() {
    // Scaling b scales every iterate, so a relative exit test runs the same
    // iterations for b and 10⁸ b.
    let n = 16;
    let h = random_hermitian_f64(n, 31);
    let (_, op) = ddmrg_real_form(&h, 0.1, 0.4);
    let b = random_vector(n, 32);
    let mut b_scaled = b.clone();
    b_scaled.scale(1e8);
    let budget = params(20 * n, 1e-10);

    let plain = solve(&op, &b, None, &budget);
    let scaled = solve(&op, &b_scaled, None, &budget);

    assert!(
        plain.converged && scaled.converged,
        "plain {plain:?}, scaled {scaled:?}"
    );
    assert_eq!(plain.iters, scaled.iters);
    assert!((plain.relative_residual - scaled.relative_residual).abs() <= 1e-14);
}

#[test]
fn cg_zero_tolerance_stops_at_an_exact_solution() {
    // For A = I the first step lands on x = b with a residual of exactly
    // zero. tol = 0 must accept it; another step would take the zero search
    // direction and misreport its zero curvature as an indefinite operator.
    let b = vector(vec![1.0, 2.0]);

    let result = solve(
        &|v: &DenseTensor<f64>| v.clone(),
        &b,
        None,
        &params(10, 0.0),
    );

    assert_eq!(result.iters, 1);
    assert!(result.converged);
    assert_eq!(result.relative_residual, 0.0);
    assert_eq!(result.solution.data_slice(), b.data_slice());
}

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

#[test]
fn cg_accepts_rhs_and_initial_in_different_memory_orders() {
    let a = diag_matrix(&[1.0, 2.0, 3.0, 5.0]);
    let host = vector(vec![1.0, -1.0, 2.0, 0.5]);
    let other = match host.order() {
        MemoryOrder::RowMajor => MemoryOrder::ColumnMajor,
        MemoryOrder::ColumnMajor => MemoryOrder::RowMajor,
    };
    let b = host.reordered(other);
    assert_ne!(b.order(), host.order());
    let initial = vector(vec![0.5; 4]);
    let expected = lu_solve(&a, &host);
    let op = |v: &DenseTensor<f64>| matvec(&a, v);

    for start in [None, Some(&initial)] {
        let result = solve(&op, &b, start, &params(20, 1e-12));

        assert!(result.converged, "start {start:?}: {result:?}");
        assert_eq!(result.solution.order(), b.order());
        let error = difference(&result.solution, &expected.reordered(b.order())).norm();
        assert!(error <= 1e-12 * expected.norm());
    }
}

#[test]
fn cg_zero_rhs_returns_zero_without_applying_the_operator() {
    let b = vector(vec![0.0; 4]);
    let initial = vector(vec![1.0; 4]);
    let op = |_: &DenseTensor<f64>| -> DenseTensor<f64> { panic!("operator must not be applied") };

    let result = solve(&op, &b, Some(&initial), &params(10, 1e-10));

    assert_eq!(result.iters, 0);
    assert!(result.converged);
    assert_eq!(result.relative_residual, 0.0);
    assert!(result.solution.data_slice().iter().all(|&x| x == 0.0));
}

#[test]
fn cg_reports_an_exhausted_iteration_budget_as_not_converged() {
    let diag: Vec<f64> = (1..=10).map(f64::from).collect();
    let a = diag_matrix(&diag);
    let b = vector(vec![1.0; 10]);
    let applications = Cell::new(0usize);
    let op = |v: &DenseTensor<f64>| {
        applications.set(applications.get() + 1);
        matvec(&a, v)
    };

    let result = solve(&op, &b, None, &params(2, 1e-12));

    assert_eq!(result.iters, 2);
    assert!(!result.converged);
    // Two iterations plus the final true-residual product.
    assert_eq!(applications.get(), 3);
    let measured = relative_residual(&a, &b, &result.solution);
    assert!((result.relative_residual - measured).abs() <= 1e-14);
    assert!(measured > 1e-12);
}

#[test]
fn cg_accepts_operator_returning_other_memory_order() {
    let a = diag_matrix(&[1.0, 2.0, 3.0, 5.0]);
    let b = vector(vec![1.0, -1.0, 2.0, 0.5]);
    let op = |v: &DenseTensor<f64>| {
        let other = match v.order() {
            MemoryOrder::RowMajor => MemoryOrder::ColumnMajor,
            MemoryOrder::ColumnMajor => MemoryOrder::RowMajor,
        };
        matvec(&a, v).reordered(other)
    };

    let result = solve(&op, &b, None, &params(20, 1e-12));

    assert!(result.converged, "{result:?}");
    let expected = lu_solve(&a, &b);
    assert!(difference(&result.solution, &expected).norm() <= 1e-12 * expected.norm());
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[test]
fn cg_rejects_negative_curvature() {
    let a = diag_matrix(&[-1.0, -2.0]);
    let b = vector(vec![1.0, 1.0]);

    let err = conjugate_gradient(
        &|v: &DenseTensor<f64>| matvec(&a, v),
        &b,
        None,
        &params(10, 1e-10),
    )
    .unwrap_err();

    match err {
        CgError::NotPositiveDefinite { iters, curvature } => {
            assert_eq!(iters, 1);
            assert_eq!(curvature, -3.0);
        }
        other => panic!("expected NotPositiveDefinite, got {other:?}"),
    }
}

#[test]
fn cg_rejects_zero_curvature() {
    // p₀ = b = (1, 1) is A-orthogonal to itself for A = diag(1, −1).
    let a = diag_matrix(&[1.0, -1.0]);
    let b = vector(vec![1.0, 1.0]);

    let err = conjugate_gradient(
        &|v: &DenseTensor<f64>| matvec(&a, v),
        &b,
        None,
        &params(10, 1e-10),
    )
    .unwrap_err();

    assert!(
        matches!(err, CgError::NotPositiveDefinite { iters: 1, curvature } if curvature == 0.0),
        "{err:?}"
    );
}

#[test]
fn cg_rejects_an_operator_emitting_nan() {
    let b = vector(vec![1.0, 2.0]);
    let op = |v: &DenseTensor<f64>| vector(vec![f64::NAN; v.len()]);

    let err = conjugate_gradient(&op, &b, None, &params(10, 1e-10)).unwrap_err();

    assert!(
        matches!(err, CgError::NonFinite { iters: 1, .. }),
        "{err:?}"
    );
}

#[test]
fn cg_rejects_a_non_finite_starting_residual() {
    // The starting residual b − A x₀ is NaN, so the loop never runs and the
    // final residual check must still refuse the result.
    let a = diag_matrix(&[1.0, 2.0]);
    let b = vector(vec![1.0, 2.0]);
    let initial = vector(vec![f64::NAN, 0.0]);

    let err = conjugate_gradient(
        &|v: &DenseTensor<f64>| matvec(&a, v),
        &b,
        Some(&initial),
        &params(10, 1e-10),
    )
    .unwrap_err();

    assert!(
        matches!(err, CgError::NonFinite { iters: 0, .. }),
        "{err:?}"
    );
}

#[test]
fn cg_panics_on_caller_contract_violations() {
    let identity = |v: &DenseTensor<f64>| v.clone();
    let cases: Vec<(PanicCase, &str)> = vec![
        (
            Box::new(move || {
                let b = DenseTensor::<f64>::zeros(vec![2, 2]);
                let _ = conjugate_gradient(&identity, &b, None, &params(10, 1e-10));
            }),
            "rhs must be rank 1",
        ),
        (
            Box::new(move || {
                let b = vector(Vec::<f64>::new());
                let _ = conjugate_gradient(&identity, &b, None, &params(10, 1e-10));
            }),
            "rhs must be non-empty",
        ),
        (
            Box::new(move || {
                let b = vector(vec![1.0, 2.0]);
                let x0 = vector(vec![1.0, 2.0, 3.0]);
                let _ = conjugate_gradient(&identity, &b, Some(&x0), &params(10, 1e-10));
            }),
            "initial must have the shape of rhs",
        ),
        (
            Box::new(move || {
                let b = vector(vec![1.0, 2.0]);
                let _ = conjugate_gradient(&identity, &b, None, &params(0, 1e-10));
            }),
            "max_iter must be >= 1",
        ),
        (
            Box::new(move || {
                let b = vector(vec![1.0, 2.0]);
                let _ = conjugate_gradient(&identity, &b, None, &params(10, -1.0));
            }),
            "tol must be a finite non-negative f64",
        ),
        (
            Box::new(move || {
                let b = vector(vec![1.0, 2.0]);
                let _ = conjugate_gradient(&identity, &b, None, &params(10, f64::NAN));
            }),
            "tol must be a finite non-negative f64",
        ),
        (
            Box::new(|| {
                let b = vector(vec![1.0, 2.0]);
                let wrong = |_: &DenseTensor<f64>| vector(vec![1.0, 2.0, 3.0]);
                let _ = conjugate_gradient(&wrong, &b, None, &params(10, 1e-10));
            }),
            "LinearOp::apply must return a rank-1 tensor of shape [dim]",
        ),
    ];
    for (case, expected) in cases {
        let message = panic_message(case);
        assert!(
            message.contains(expected),
            "expected {expected:?}, got {message:?}"
        );
    }
}
