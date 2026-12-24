//! Tests for the conjugate-gradient linear solver.
//!
//! Validation strategy: drive the solver through a closure that applies a
//! matrix, and compare against an LU solve (`DenseHostOps::solve`), which
//! shares no code with CG. The dynamical-DMRG tests solve the real form
//! `((H − z)² + η²) X = b` and check that `(z − iη) X − H X` reproduces the
//! LU solution of the complex system `(z + iη − H) c = b`, the identity the
//! real form rests on.

use std::cell::Cell;

use ariadnetor_algorithms::krylov::{CgError, CgParams, CgResult, conjugate_gradient};
use ariadnetor_algorithms::test_fixtures::dense_fixtures::{
    counted, diag_matrix, distance, matmul, matvec, random_hermitian_complex_f64,
    random_hermitian_f64, smallest_eigenvalue,
};
use ariadnetor_algorithms::test_fixtures::{PanicCase, other_order, panic_message};
use ariadnetor_core::{MemoryOrder, Scalar};
use ariadnetor_linalg::DenseHostOps;
use ariadnetor_tensor::{ComputeBackendTensorExt, DenseTensor, Host, add_all, linear_combine};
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
    diag_matrix(&vec![s; n])
}

/// The operator of the diagonal matrix `diag`, applied entry by entry, so
/// that a non-finite entry of the input reaches only its own output entry.
fn diag_op<T: Scalar>(diag: &[T]) -> impl Fn(&DenseTensor<T>) -> DenseTensor<T> {
    let diag = diag.to_vec();
    move |v| {
        vector(
            v.data_slice()
                .iter()
                .zip(&diag)
                .map(|(&x, &d)| d * x)
                .collect(),
        )
    }
}

/// The diagonal `1, 2, …, 10` and a right-hand side of ones.
fn one_to_ten<T: Scalar + From<u8>>() -> (Vec<T>, DenseTensor<T>) {
    (
        (1..=10u8).map(T::from).collect(),
        vector(vec![T::one(); 10]),
    )
}

fn random_vector(n: usize, seed: u64) -> DenseTensor<f64> {
    DenseTensor::<f64>::random(vec![n], &mut StdRng::seed_from_u64(seed))
}

/// `‖b − A x‖ / ‖b‖`, measured with the dense matrix.
fn relative_residual<T: Scalar<Real = f64>>(
    a: &DenseTensor<T>,
    b: &DenseTensor<T>,
    x: &DenseTensor<T>,
) -> f64 {
    distance(b, &matvec(a, x)) / b.norm()
}

/// LU solution of `A x = b`.
fn lu_solve<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> DenseTensor<T> {
    let n = b.len();
    a.solve(&b.reshape_logical(vec![n, 1]), 1)
        .expect("LU solve")
        .reshape_logical(vec![n])
}

fn lift(t: &DenseTensor<f64>) -> DenseTensor<C64> {
    DenseTensor::from_data(t.data().to_complex())
}

/// `a + s · I`.
fn shifted<T: Scalar>(a: &DenseTensor<T>, s: T) -> DenseTensor<T> {
    add_all(&[a, &scalar_matrix(s, a.shape()[0])]).expect("a + s I")
}

/// The dense matrix `(H − z)² + η²` of the real form, and the operator that
/// applies it as two products with `H − z`, the way a sweep applies the
/// local effective Hamiltonian twice.
fn ddmrg_real_form<T: Scalar<Real = f64>>(
    h: &DenseTensor<T>,
    z: f64,
    eta: f64,
) -> (DenseTensor<T>, impl Fn(&DenseTensor<T>) -> DenseTensor<T>) {
    let real = |s: f64| T::from_real_imag(s, 0.0);
    let m = shifted(h, real(-z));
    let a = shifted(&matmul(&m, &m), real(eta * eta));
    let op = move |v: &DenseTensor<T>| {
        let mmv = matvec(&m, &matvec(&m, v));
        linear_combine(&[&mmv, v], &[T::one(), real(eta * eta)]).expect("real-form matvec")
    };
    (a, op)
}

/// Assert that `z` lies strictly between the extreme eigenvalues of `h`.
fn assert_inside_spectrum<T: Scalar<Real = f64>>(h: &DenseTensor<T>, z: f64) {
    let lowest = smallest_eigenvalue(h);
    let highest = -smallest_eigenvalue(&h.scaled(-1.0));
    assert!(lowest < z && z < highest, "{lowest} < {z} < {highest}");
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
    let coefficient = shifted(&h.scaled(-1.0), C64::new(z, eta));
    let expected = lu_solve(&coefficient, b);
    let rebuilt = linear_combine(
        &[x, &matvec(h, x)],
        &[C64::new(z, -eta), C64::new(-1.0, 0.0)],
    )
    .expect("(z - i eta) X - H X");
    distance(&rebuilt, &expected) / expected.norm()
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

/// The error of a solve with a budget of 10 iterations.
fn solve_err(
    op: &impl Fn(&DenseTensor<f64>) -> DenseTensor<f64>,
    b: &[f64],
    initial: Option<&[f64]>,
) -> CgError {
    let initial = initial.map(|x0| vector(x0.to_vec()));
    conjugate_gradient(
        op,
        &vector(b.to_vec()),
        initial.as_ref(),
        &params(10, 1e-10),
    )
    .expect_err("conjugate_gradient")
}

// ---------------------------------------------------------------------------
// Agreement with LU
// ---------------------------------------------------------------------------

#[test]
fn cg_real_form_reproduces_the_correction_vector() {
    // z sits inside the spectrum of H, as E₀ + ω does for an ω inside the
    // excitation band. H − z is then indefinite, out of reach of CG, while
    // the real form is positive definite.
    let (z, eta) = (0.3, 0.2);
    for &n in &[8usize, 32] {
        let h = random_hermitian_f64(n, 0xD0 + n as u64);
        assert_inside_spectrum(&h, z);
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
    assert_inside_spectrum(&h, z);
    let b = linear_combine(
        &[&lift(&random_vector(n, 1)), &lift(&random_vector(n, 2))],
        &[C64::one(), C64::new(0.0, 1.0)],
    )
    .expect("complex rhs");
    let (a, op) = ddmrg_real_form(&h, z, eta);

    let result = solve(&op, &b, None, &params(20 * n, 1e-12));

    assert!(result.converged, "{result:?}");
    let measured = relative_residual(&a, &b, &result.solution);
    assert!(measured <= 1e-11, "dense residual {measured}");
    let error = correction_vector_error(&h, &b, &result.solution, z, eta);
    assert!(error <= 1e-9, "correction vector error {error}");
}

#[test]
fn cg_converges_in_as_many_iterations_as_distinct_eigenvalues() {
    // In exact arithmetic CG minimizes the A-norm error over a Krylov space
    // that, for an operator with k distinct eigenvalues, holds the solution
    // after k steps. For these well-separated eigenvalues rounding must not
    // cost an extra iteration.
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
    assert!(distance(&result.solution, &expected) <= 1e-12 * expected.norm());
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
    assert_eq!(result.solution.data_slice(), exact.data_slice());
}

#[test]
fn cg_starting_guess_saves_the_directions_it_already_solves() {
    // The guess solves the first two eigendirections exactly, so its residual
    // (0, 0, 1) is an eigenvector and one step finishes the solve.
    let op = diag_op(&[1.0, 4.0, 9.0]);
    let b = vector(vec![1.0; 3]);
    let guess = vector(vec![1.0, 0.25, 0.0]);
    let budget = params(10, 1e-12);

    let cold = solve(&op, &b, None, &budget);
    let warm = solve(&op, &b, Some(&guess), &budget);

    assert!(
        cold.converged && warm.converged,
        "cold {cold:?}, warm {warm:?}"
    );
    assert_eq!(warm.iters, 1);
    assert!(cold.iters > 1, "cold iters = {}", cold.iters);
    let expected = vector(vec![1.0, 0.25, 1.0 / 9.0]);
    assert!(distance(&warm.solution, &expected) <= 1e-15);
}

// ---------------------------------------------------------------------------
// Tolerance and convergence
// ---------------------------------------------------------------------------

#[test]
fn cg_default_params() {
    let CgParams { max_iter, tol } = CgParams::default();

    assert_eq!(max_iter, 200);
    assert_eq!(tol, 1e-10);
}

#[test]
fn cg_tolerance_is_relative_to_the_rhs_norm() {
    // Scaling b by a power of two scales every iterate without rounding, so a
    // relative exit test runs the same iterations for both.
    let n = 16;
    let h = random_hermitian_f64(n, 31);
    let (_, op) = ddmrg_real_form(&h, 0.1, 0.4);
    let b = random_vector(n, 32);
    let b_scaled = b.scaled(2f64.powi(27));
    let budget = params(20 * n, 1e-10);

    let plain = solve(&op, &b, None, &budget);
    let scaled = solve(&op, &b_scaled, None, &budget);

    assert!(
        plain.converged && scaled.converged,
        "plain {plain:?}, scaled {scaled:?}"
    );
    assert_eq!(plain.iters, scaled.iters);
    assert!((plain.relative_residual - scaled.relative_residual).abs() <= 1e-14);
    let expected = plain.solution.scaled(2f64.powi(27));
    assert_eq!(scaled.solution.data_slice(), expected.data_slice());
}

#[test]
fn cg_accepts_a_residual_equal_to_the_tolerance() {
    // The zero start has a relative residual of exactly 1.
    let b = vector(vec![1.0, 2.0]);

    let result = solve(&diag_op(&[1.0, 1.0]), &b, None, &params(10, 1.0));

    assert_eq!(result.iters, 0);
    assert_eq!(result.relative_residual, 1.0);
    assert!(result.converged);
}

#[test]
fn cg_zero_tolerance_stops_at_an_exact_solution() {
    // For A = I the first step lands on x = b with a residual of exactly
    // zero. tol = 0 must accept it; another step would take the zero search
    // direction and misreport its zero curvature as an indefinite operator.
    let b = vector(vec![1.0, 2.0]);

    let result = solve(&diag_op(&[1.0, 1.0]), &b, None, &params(10, 0.0));

    assert_eq!(result.iters, 1);
    assert!(result.converged);
    assert_eq!(result.relative_residual, 0.0);
    assert_eq!(result.solution.data_slice(), b.data_slice());
}

#[test]
fn cg_zero_tolerance_stops_at_working_precision() {
    // Without the stop at working precision, the recursive residual would go
    // on shrinking until its squared norm underflows, and the solve would end
    // in an error well inside this budget.
    let (diag, b) = one_to_ten::<f64>();

    let result = solve(&diag_op(&diag), &b, None, &params(1000, 0.0));

    assert!(result.relative_residual <= 1e-14, "{result:?}");
}

#[test]
fn cg_tolerance_below_working_precision_is_reported_as_not_converged() {
    // The default tolerance of 1e-10 is out of reach for f32.
    let (diag, b) = one_to_ten::<f32>();

    let result = solve(&diag_op(&diag), &b, None, &CgParams::default());

    assert!(!result.converged, "{result:?}");
    assert!(result.relative_residual <= 1e-6, "{result:?}");
}

#[test]
fn cg_decides_convergence_from_the_true_residual() {
    // 1 − 2⁵⁵ rounds to −2⁵⁵, so the first step lands on x = 0 with a
    // recursive residual of exactly zero, while b − x is still b.
    let b = vector(vec![1.0]);
    let guess = vector(vec![2f64.powi(55)]);

    let result = solve(&diag_op(&[1.0]), &b, Some(&guess), &params(10, 1e-12));

    assert_eq!(result.iters, 1);
    assert_eq!(result.relative_residual, 1.0);
    assert!(!result.converged);
}

#[test]
fn cg_reports_an_exhausted_iteration_budget_as_not_converged() {
    let (diag, b) = one_to_ten::<f64>();
    let a = diag_matrix(&diag);
    let applications = Cell::new(0usize);
    let op = counted(&applications, |v| matvec(&a, v));

    // Two iterations plus the true residual of the solution, and that of the
    // starting guess when there is one.
    for (start, expected_applications) in [(None, 3), (Some(&vector(vec![0.5; 10])), 4)] {
        applications.set(0);
        let result = solve(&op, &b, start, &params(2, 1e-12));

        assert_eq!(result.iters, 2);
        assert!(!result.converged);
        assert_eq!(applications.get(), expected_applications);
        let measured = relative_residual(&a, &b, &result.solution);
        assert!((result.relative_residual - measured).abs() <= 1e-14);
        assert!(measured > 1e-12);
    }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

#[test]
fn cg_accepts_every_combination_of_memory_orders() {
    let a = diag_matrix(&[1.0, 2.0, 3.0, 5.0]);
    let b = vector(vec![1.0, -1.0, 2.0, 0.5]);
    let guess = vector(vec![0.5; 4]);
    let expected = lu_solve(&a, &b);
    let orders = [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor];

    for rhs_order in orders {
        for output_order in orders {
            let op = |v: &DenseTensor<f64>| matvec(&a, v).reordered(output_order);
            let rhs = b.reordered(rhs_order);
            for guess_order in [None, Some(orders[0]), Some(orders[1])] {
                let start = guess_order.map(|order| guess.reordered(order));

                let result = solve(&op, &rhs, start.as_ref(), &params(20, 1e-12));

                let case =
                    format!("rhs {rhs_order:?}, A x {output_order:?}, guess {guess_order:?}");
                assert!(result.converged, "{case}: {result:?}");
                assert_eq!(result.solution.order(), rhs_order, "{case}");
                let error = distance(&result.solution, &expected);
                assert!(error <= 1e-12 * expected.norm(), "{case}: error {error}");
            }
        }
    }
}

#[test]
fn cg_zero_rhs_returns_zero_without_applying_the_operator() {
    let host = vector(vec![0.0; 4]);
    let b = host.reordered(other_order(host.order()));
    let initial = vector(vec![1.0; 4]);
    let op = |_: &DenseTensor<f64>| -> DenseTensor<f64> { panic!("operator must not be applied") };

    let result = solve(&op, &b, Some(&initial), &params(10, 1e-10));

    assert_eq!(result.iters, 0);
    assert!(result.converged);
    assert_eq!(result.relative_residual, 0.0);
    assert_eq!(result.solution.order(), b.order());
    assert_eq!(result.solution.data_slice(), [0.0; 4]);
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[test]
fn cg_rejects_non_positive_curvature() {
    // With b = (1, 1) as the first search direction, the curvature is the sum
    // of the diagonal. In the last case the operator is positive definite,
    // but the squares of the entries underflow. For diag(3, -1) the first
    // curvature is 2 and the first step length 1, which leaves the residual
    // (-2, 2) and the second search direction (2, 6): 3 * 4 - 36 = -24.
    let cases: [(&[f64], &[f64], usize, f64); 4] = [
        (&[-1.0, -2.0], &[1.0, 1.0], 1, -3.0),
        (&[1.0, -1.0], &[1.0, 1.0], 1, 0.0),
        (&[3.0, -1.0], &[1.0, 1.0], 2, -24.0),
        (&[1.0, 1.0], &[1e-200, 1e-200], 1, 0.0),
    ];
    for (diag, b, expected_iter, expected) in cases {
        let err = solve_err(&diag_op(diag), b, None);

        assert!(
            matches!(err, CgError::NotPositiveDefinite { iter, curvature }
                if iter == expected_iter && curvature == expected),
            "diag {diag:?}: {err:?}"
        );
        assert_eq!(
            err.to_string(),
            format!(
                "conjugate gradient met non-positive curvature p^H A p = {expected} at \
                 iteration {expected_iter}: the operator is not positive definite to \
                 working precision, or the curvature underflowed"
            )
        );
    }
}

#[test]
fn cg_rejects_non_finite_curvature() {
    let nan_op = |v: &DenseTensor<f64>| vector(vec![f64::NAN; v.len()]);
    // The squares of the entries overflow.
    let overflow = solve_err(&diag_op(&[1.0, 1.0]), &[1e200, 1e200], None);
    // r^H r underflows to zero while p^H A p does not, so the next search
    // direction is NaN.
    let underflow = solve_err(&diag_op(&[1e30, 2e30]), &[1e-170, 1e-170], None);
    let cases = [
        (solve_err(&nan_op, &[1.0, 2.0], None), 1, "NaN"),
        (overflow, 1, "inf"),
        (underflow, 2, "NaN"),
    ];
    for (err, expected_iter, expected) in cases {
        assert!(
            matches!(err, CgError::NonFiniteCurvature { iter, curvature }
                if iter == expected_iter && curvature.to_string() == expected),
            "{err:?}"
        );
        assert_eq!(
            err.to_string(),
            format!(
                "conjugate gradient met non-finite curvature p^H A p = {expected} at \
                 iteration {expected_iter}: the operator returned a non-finite vector, or \
                 an inner product overflowed or underflowed"
            )
        );
    }
}

#[test]
fn cg_rejects_a_non_finite_starting_guess() {
    for (entry, expected) in [(f64::NAN, "NaN"), (f64::INFINITY, "inf")] {
        let err = solve_err(&diag_op(&[1.0, 2.0]), &[1.0, 2.0], Some(&[entry, 0.0]));

        assert!(
            matches!(err, CgError::NonFiniteResult { iters: 0, relative_residual }
                if relative_residual.to_string() == expected),
            "{err:?}"
        );
        assert_eq!(
            err.to_string(),
            format!(
                "conjugate gradient produced a non-finite solution or relative residual \
                 after 0 iterations: relative residual = {expected}"
            )
        );
    }
}

#[test]
fn cg_rejects_a_non_finite_solution_with_a_finite_residual() {
    // diag(1, 0) written so that it never reads the second entry: the
    // infinity in the guess leaves no trace in the residual.
    let op = |v: &DenseTensor<f64>| vector(vec![v.data_slice()[0], 0.0]);

    let err = solve_err(&op, &[1.0, 0.0], Some(&[1.0, f64::INFINITY]));

    assert!(
        matches!(
            err,
            CgError::NonFiniteResult { iters: 0, relative_residual } if relative_residual == 0.0
        ),
        "{err:?}"
    );

    // The same with an infinity in the imaginary part alone.
    let op = |v: &DenseTensor<C64>| vector(vec![v.data_slice()[0], C64::new(0.0, 0.0)]);
    let b = vector(vec![C64::one(), C64::new(0.0, 0.0)]);
    let guess = vector(vec![C64::one(), C64::new(0.0, f64::INFINITY)]);

    let err = conjugate_gradient(&op, &b, Some(&guess), &params(10, 1e-10)).unwrap_err();

    assert!(
        matches!(err, CgError::NonFiniteResult { iters: 0, relative_residual } if relative_residual == 0.0),
        "{err:?}"
    );
}

#[test]
fn cg_rejects_a_residual_that_turns_non_finite_after_the_last_iteration() {
    // The identity solves b in one step; only the application that forms the
    // true residual of the solution emits NaN.
    let applications = Cell::new(0usize);
    let op = counted(&applications, |v: &DenseTensor<f64>| {
        if applications.get() == 1 {
            v.clone()
        } else {
            vector(vec![f64::NAN; v.len()])
        }
    });

    let err = solve_err(&op, &[1.0, 2.0], None);

    assert!(
        matches!(err, CgError::NonFiniteResult { iters: 1, relative_residual } if relative_residual.is_nan()),
        "{err:?}"
    );
}

#[test]
fn cg_rejects_an_rhs_of_non_finite_norm() {
    let applications = Cell::new(0usize);
    let identity = counted(&applications, |v: &DenseTensor<f64>| v.clone());
    // The entries of the last case are finite, and only their norm overflows.
    // Started from the exact solution, it would otherwise pass as converged:
    // a zero residual over an infinite norm is zero.
    let cases = [
        ([f64::NAN, 1.0], "NaN"),
        ([f64::INFINITY, 1.0], "inf"),
        ([f64::MAX, f64::MAX], "inf"),
    ];
    for (b, expected) in cases {
        let err = solve_err(&identity, &b, Some(&b));

        assert!(
            matches!(err, CgError::NonFiniteRhs { norm } if norm.to_string() == expected),
            "b = {b:?}: {err:?}"
        );
        assert_eq!(
            err.to_string(),
            format!(
                "conjugate gradient needs a right-hand side of finite norm, got norm {expected}"
            )
        );
    }
    assert_eq!(applications.get(), 0);
}

#[test]
fn cg_panics_on_caller_contract_violations() {
    /// Solve with the identity operator.
    fn identity_case(
        b: DenseTensor<f64>,
        initial: Option<DenseTensor<f64>>,
        params: CgParams,
    ) -> PanicCase {
        Box::new(move || {
            let identity = |v: &DenseTensor<f64>| v.clone();
            drop(conjugate_gradient(&identity, &b, initial.as_ref(), &params));
        })
    }
    let b = || vector(vec![1.0, 2.0]);
    let cases: Vec<(PanicCase, &str)> = vec![
        (
            identity_case(DenseTensor::zeros(vec![2, 2]), None, params(10, 1e-10)),
            "conjugate_gradient: rhs must be rank 1",
        ),
        (
            identity_case(vector(vec![]), None, params(10, 1e-10)),
            "conjugate_gradient: rhs must be non-empty",
        ),
        (
            identity_case(b(), Some(vector(vec![1.0, 2.0, 3.0])), params(10, 1e-10)),
            "conjugate_gradient: initial must have the shape of rhs",
        ),
        (
            identity_case(b(), None, params(0, 1e-10)),
            "conjugate_gradient: max_iter must be >= 1",
        ),
        (
            identity_case(b(), None, params(10, -1.0)),
            "conjugate_gradient: tol must be a finite non-negative f64, got -1",
        ),
        (
            identity_case(b(), None, params(10, f64::NAN)),
            "conjugate_gradient: tol must be a finite non-negative f64, got NaN",
        ),
        (
            identity_case(b(), None, params(10, f64::INFINITY)),
            "conjugate_gradient: tol must be a finite non-negative f64, got inf",
        ),
        (
            Box::new(|| {
                let identity = |v: &DenseTensor<f32>| v.clone();
                let b = vector(vec![1.0f32, 2.0]);
                drop(conjugate_gradient(&identity, &b, None, &params(10, 1e300)));
            }),
            "conjugate_gradient: tol = 1e300 is too large for the real scalar type",
        ),
        (
            Box::new(|| {
                let wrong = |_: &DenseTensor<f64>| vector(vec![1.0, 2.0, 3.0]);
                let b = vector(vec![1.0, 2.0]);
                drop(conjugate_gradient(&wrong, &b, None, &params(10, 1e-10)));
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
