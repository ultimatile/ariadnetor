//! Dense test fixtures (no U(1) block structure) shared across the algorithms
//! crate's tests, examples, and benchmarks: a minimal spin-1/2 Heisenberg
//! MPO builder, a product-state MPS and an identity MPO, random Dense MPS
//! generators, random Hermitian matrices and
//! bond terms, a bond term embedded into the full space and the dense
//! Hamiltonian of a list of bond terms, a diagonal matrix, the dense
//! matrix-vector and matrix-matrix products, the distance between two
//! vectors, the smallest eigenvalue of a dense Hermitian matrix, and
//! truncation parameters that keep every singular value. `counted` wraps a
//! vector operator so that a test can count its applications.
//!
//! Heisenberg rather than TFI is the test Hamiltonian because it is U(1)
//! symmetric, which keeps the Dense results comparable with the
//! BlockSparse / U(1) tests that use it too.

use std::cell::Cell;

use ariadnetor_core::Scalar;
use ariadnetor_linalg::{DenseHostOps, contract, eigh_with_backend};
use ariadnetor_mps::{Mpo, Mps, TruncSvdParams};
use ariadnetor_native::NativeBackend;
use ariadnetor_tensor::{
    ComputeBackendTensorExt, DenseLayout, DenseStorage, DenseTensor, Host, add_all,
};
use num_complex::Complex;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Truncated-SVD parameters that keep every singular value.
pub const NO_TRUNC: TruncSvdParams = TruncSvdParams {
    chi_max: None,
    target_trunc_err: None,
};

/// Physical (spin-1/2) dimension of the Heisenberg MPO toolkit below.
pub const D: usize = 2;

/// `(k_ket, b_bra)` → matrix element of a single-site operator.
pub type Op = fn(usize, usize) -> f64;

/// Identity single-site operator (Kronecker delta `δ_{k,b}`).
pub fn op_id(k: usize, b: usize) -> f64 {
    if k == b { 1.0 } else { 0.0 }
}

/// Diagonal `Sz`-type operator: `+1` on basis state 0, `-1` on basis state 1.
pub fn op_sz(k: usize, b: usize) -> f64 {
    if k == b {
        if k == 0 { 1.0 } else { -1.0 }
    } else {
        0.0
    }
}

/// σ⁺ raises (|down⟩ → |up⟩); single non-zero element at (k_ket=1, b_bra=0).
pub fn op_sp(k: usize, b: usize) -> f64 {
    if k == 1 && b == 0 { 1.0 } else { 0.0 }
}

/// σ⁻ lowers (|up⟩ → |down⟩); single non-zero element at (k_ket=0, b_bra=1).
pub fn op_sm(k: usize, b: usize) -> f64 {
    if k == 0 && b == 1 { 1.0 } else { 0.0 }
}

/// Fill a rank-4 MPO site tensor `[w_l_dim, D, D, w_r_dim]` column-major:
/// each `(vl, vr, op, scale)` cell adds `scale * op(k, b)` at virtual
/// bond indices `(vl, vr)`.
pub fn build_mpo_site_f64(
    w_l_dim: usize,
    w_r_dim: usize,
    cells: &[(usize, usize, Op, f64)],
) -> DenseTensor<f64> {
    let len = w_l_dim * D * D * w_r_dim;
    let mut data = vec![0.0_f64; len];
    for &(vl, vr, op, scale) in cells {
        for k in 0..D {
            for b in 0..D {
                let idx = vl + w_l_dim * (k + D * (b + D * vr));
                data[idx] += scale * op(k, b);
            }
        }
    }
    Host::shared().dense(data, vec![w_l_dim, D, D, w_r_dim])
}

/// Spin-1/2 Heisenberg `H = J Σ σ_i · σ_{i+1}` in Pauli matrices
/// (`= 4J Σ S_i · S_{i+1}`) as a bond-dim-5 MPO.
pub fn heisenberg_mpo_f64(n: usize, j: f64) -> Mpo<DenseStorage<f64>, DenseLayout> {
    assert!(n >= 2, "heisenberg_mpo_f64 requires n >= 2");
    let mut sites = Vec::with_capacity(n);

    sites.push(build_mpo_site_f64(
        1,
        5,
        &[
            (0, 1, op_sm, 2.0 * j),
            (0, 2, op_sp, 2.0 * j),
            (0, 3, op_sz, j),
            (0, 4, op_id, 1.0),
        ],
    ));

    for _ in 1..n - 1 {
        sites.push(build_mpo_site_f64(
            5,
            5,
            &[
                (0, 0, op_id, 1.0),
                (1, 0, op_sp, 1.0),
                (2, 0, op_sm, 1.0),
                (3, 0, op_sz, 1.0),
                (4, 1, op_sm, 2.0 * j),
                (4, 2, op_sp, 2.0 * j),
                (4, 3, op_sz, j),
                (4, 4, op_id, 1.0),
            ],
        ));
    }

    sites.push(build_mpo_site_f64(
        5,
        1,
        &[
            (0, 0, op_id, 1.0),
            (1, 0, op_sp, 1.0),
            (2, 0, op_sm, 1.0),
            (3, 0, op_sz, 1.0),
        ],
    ));

    Mpo::from_sites(sites)
}

/// Random Dense MPS with physical dimensions `phys` and bond dimensions
/// `bonds` (boundaries included, so `bonds.len()` is `phys.len() + 1`) and
/// no canonical form set. Entries are drawn by `draw` site by site, each
/// site in storage order.
fn random_mps<T: Scalar>(
    phys: &[usize],
    bonds: &[usize],
    seed: u64,
    mut draw: impl FnMut(&mut StdRng) -> T,
) -> Mps<DenseStorage<T>, DenseLayout> {
    assert_eq!(bonds.len(), phys.len() + 1, "one bond per site boundary");
    let mut rng = StdRng::seed_from_u64(seed);
    let sites = (0..phys.len())
        .map(|j| {
            let shape = vec![bonds[j], phys[j], bonds[j + 1]];
            let data = (0..shape.iter().product::<usize>())
                .map(|_| draw(&mut rng))
                .collect();
            Host::shared().dense(data, shape)
        })
        .collect();
    Mps::from_sites(sites)
}

/// Bond dimensions of an `n`-site chain: `chi` inside, 1 at both ends.
fn uniform_bonds(n: usize, chi: usize) -> Vec<usize> {
    (0..=n)
        .map(|j| if j == 0 || j == n { 1 } else { chi })
        .collect()
}

/// Random complex Dense MPS with `n` sites of physical dimension `d` and
/// internal bond dimension `chi`, and no canonical form set.
pub fn random_mps_unknown_c64(
    n: usize,
    d: usize,
    chi: usize,
    seed: u64,
) -> Mps<DenseStorage<Complex<f64>>, DenseLayout> {
    random_mps_c64(&vec![d; n], &uniform_bonds(n, chi), seed)
}

/// Random complex Dense MPS canonicalized with the orthogonality center at
/// site 0.
pub fn random_mps_center_zero_c64(
    n: usize,
    d: usize,
    chi: usize,
    seed: u64,
) -> Mps<DenseStorage<Complex<f64>>, DenseLayout> {
    let mut mps = random_mps_unknown_c64(n, d, chi, seed);
    mps.canonicalize(&NativeBackend::new(), 0);
    mps
}

/// Random Dense MPS canonicalized with the orthogonality center at site 0.
pub fn random_mps_center_zero_f64(
    n: usize,
    d: usize,
    chi: usize,
    seed: u64,
) -> Mps<DenseStorage<f64>, DenseLayout> {
    let mut mps = random_mps_unknown_f64(n, d, chi, seed);
    mps.canonicalize(&NativeBackend::new(), 0);
    mps
}

/// Random real symmetric matrix `H = (A + Aᵀ) / 2` of size `n×n`, with the
/// data laid out column-major.
pub fn random_hermitian_f64(n: usize, seed: u64) -> DenseTensor<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let a = DenseTensor::<f64>::random(vec![n, n], &mut rng);
    let a_data = a.data_slice();
    let mut data = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let aij = a_data[i + n * j];
            let aji = a_data[j + n * i];
            data[i + n * j] = 0.5 * (aij + aji);
        }
    }
    Host::shared().dense(data, vec![n, n])
}

/// Random complex Hermitian matrix `H = (A + A^H) / 2` of size `n×n`, with
/// the data laid out column-major.
pub fn random_hermitian_complex_f64(n: usize, seed: u64) -> DenseTensor<Complex<f64>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let real = DenseTensor::<f64>::random(vec![n, n], &mut rng);
    let imag = DenseTensor::<f64>::random(vec![n, n], &mut rng);
    let r = real.data_slice();
    let im = imag.data_slice();
    let mut data = vec![Complex::new(0.0, 0.0); n * n];
    for i in 0..n {
        for j in 0..n {
            let aij = Complex::new(r[i + n * j], im[i + n * j]);
            let aji = Complex::new(r[j + n * i], im[j + n * i]);
            data[i + n * j] = (aij + aji.conj()) * 0.5;
        }
    }
    Host::shared().dense(data, vec![n, n])
}

/// Square matrix with `diag` on the diagonal.
pub fn diag_matrix<T: Scalar>(diag: &[T]) -> DenseTensor<T> {
    Host::shared()
        .dense(diag.to_vec(), vec![diag.len()])
        .diag()
        .expect("a rank-1 tensor has a diagonal matrix")
}

/// Matrix-vector product `a v` of a dense matrix `a` and vector `v`.
pub fn matvec<T: Scalar>(a: &DenseTensor<T>, v: &DenseTensor<T>) -> DenseTensor<T> {
    contract(&NativeBackend::new(), a, v, "ij,j->i").expect("matvec")
}

/// Matrix-matrix product `a b` of two dense matrices.
pub fn matmul<T: Scalar>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> DenseTensor<T> {
    contract(&NativeBackend::new(), a, b, "ij,jk->ik").expect("matmul")
}

/// The operator `op`, adding one to `count` before each application.
pub fn counted<T: Scalar>(
    count: &Cell<usize>,
    op: impl Fn(&DenseTensor<T>) -> DenseTensor<T>,
) -> impl Fn(&DenseTensor<T>) -> DenseTensor<T> {
    move |v| {
        count.set(count.get() + 1);
        op(v)
    }
}

/// `‖a − b‖` of two vectors, whatever their memory orders.
pub fn distance<T: Scalar<Real = f64>>(a: &DenseTensor<T>, b: &DenseTensor<T>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    (0..a.shape()[0])
        .map(|i| (a.get([i]) + b.get([i]).scale_real(-1.0)).abs().powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Smallest eigenvalue of the Hermitian matrix `h`, by dense `eigh`.
pub fn smallest_eigenvalue<T: Scalar>(h: &DenseTensor<T>) -> T::Real {
    let (eigvals, _) = eigh_with_backend(&NativeBackend::new(), h, 1).expect("eigh");
    eigvals
        .data_slice()
        .iter()
        .copied()
        .reduce(|a, b| if b < a { b } else { a })
        .expect("smallest_eigenvalue requires a non-empty matrix")
}

/// Random complex Dense MPS with per-site physical dimensions `phys` and
/// bond dimensions `bonds` (boundaries included, so `bonds.len()` is
/// `phys.len() + 1`), and no canonical form set.
pub fn random_mps_c64(
    phys: &[usize],
    bonds: &[usize],
    seed: u64,
) -> Mps<DenseStorage<Complex<f64>>, DenseLayout> {
    random_mps(phys, bonds, seed, |rng| {
        Complex::new(
            rng.random_range(-0.5_f64..0.5),
            rng.random_range(-0.5_f64..0.5),
        )
    })
}

/// One random complex Hermitian bond term per neighboring pair of `phys`,
/// with legs `(out_i, out_i+1, in_i, in_i+1)`. For a generic draw,
/// neighboring terms do not commute and no term is symmetric under
/// transposition.
pub fn random_bond_terms_c64(phys: &[usize], seed: u64) -> Vec<DenseTensor<Complex<f64>>> {
    phys.windows(2)
        .zip(0..)
        .map(|(pair, k)| {
            random_hermitian_complex_f64(pair[0] * pair[1], seed.wrapping_add(k))
                .reshape_logical(vec![pair[0], pair[1], pair[0], pair[1]])
        })
        .collect()
}

/// Shape `[d_bond, d_{bond+1}, d_bond, d_{bond+1}]` of a term on `bond`.
fn bond_term_shape(phys: &[usize], bond: usize) -> [usize; 4] {
    [phys[bond], phys[bond + 1], phys[bond], phys[bond + 1]]
}

/// `term` at `bond` embedded into the full space as `1 ⊗ h ⊗ 1`, a matrix
/// over the row-major flattening of `(d_0, …, d_{n-1})`.
///
/// # Panics
///
/// Panics if `bond + 1` is not a site of `phys`, or if `term`'s shape is
/// not `[d_bond, d_{bond+1}, d_bond, d_{bond+1}]`.
pub fn embed_bond_term<T: Scalar>(
    term: &DenseTensor<T>,
    phys: &[usize],
    bond: usize,
) -> DenseTensor<T> {
    assert!(
        bond + 1 < phys.len(),
        "embed_bond_term: bond {bond} needs sites {bond} and {} of {}",
        bond + 1,
        phys.len()
    );
    let expected = bond_term_shape(phys, bond);
    assert_eq!(
        term.shape(),
        expected,
        "embed_bond_term: term shape does not match the sites of bond {bond}"
    );
    let left: usize = phys[..bond].iter().product();
    let right: usize = phys[bond + 2..].iter().product();
    let pair = phys[bond] * phys[bond + 1];
    let h = term.reshape_logical(vec![pair, pair]);
    let dim = left * pair * right;
    let mut out = DenseTensor::<T>::zeros(vec![dim, dim]);
    for l in 0..left {
        for r in 0..right {
            for a in 0..pair {
                for b in 0..pair {
                    out.set(
                        [(l * pair + a) * right + r, (l * pair + b) * right + r],
                        h.get([a, b]),
                    );
                }
            }
        }
    }
    out
}

/// `H = Σ_i h_i` as a dense matrix, with `terms[i]` acting on sites `i` and
/// `i + 1`.
///
/// # Panics
///
/// Panics if `terms` does not hold one term per bond of `phys` (at least
/// one), or if a term's shape does not match the sites of its bond.
pub fn bond_term_hamiltonian<T: Scalar>(
    terms: &[DenseTensor<T>],
    phys: &[usize],
) -> DenseTensor<T> {
    assert!(
        !terms.is_empty() && terms.len() + 1 == phys.len(),
        "bond_term_hamiltonian: {} terms for {} sites; need one per bond, at least one",
        terms.len(),
        phys.len()
    );
    for (bond, term) in terms.iter().enumerate() {
        let expected = bond_term_shape(phys, bond);
        assert_eq!(
            term.shape(),
            expected,
            "bond_term_hamiltonian: term {bond} does not match the sites of its bond"
        );
    }
    let embedded: Vec<_> = terms
        .iter()
        .enumerate()
        .map(|(bond, term)| embed_bond_term(term, phys, bond))
        .collect();
    add_all(&embedded.iter().collect::<Vec<_>>()).expect("terms share one shape and order")
}

/// Random Dense MPS with no canonical form set (`CanonicalForm::Unknown`);
/// the caller is responsible for canonicalizing.
pub fn random_mps_unknown_f64(
    n: usize,
    d: usize,
    chi: usize,
    seed: u64,
) -> Mps<DenseStorage<f64>, DenseLayout> {
    random_mps(&vec![d; n], &uniform_bonds(n, chi), seed, |rng| {
        rng.random_range(-0.5_f64..0.5)
    })
}

/// Product state |0...0⟩ with bond dim 1 at every internal bond.
pub fn product_state_mps(n: usize, d: usize) -> Mps<DenseStorage<f64>, DenseLayout> {
    let sites: Vec<DenseTensor<f64>> = (0..n)
        .map(|_| {
            let mut data = vec![0.0_f64; d];
            data[0] = 1.0;
            Host::shared().dense(data, vec![1, d, 1])
        })
        .collect();
    Mps::from_sites(sites)
}

/// Identity MPO at every site, bond dim 1.
pub fn identity_mpo(n: usize, d: usize) -> Mpo<DenseStorage<f64>, DenseLayout> {
    let sites: Vec<DenseTensor<f64>> = (0..n)
        .map(|_| {
            let mut data = vec![0.0_f64; d * d];
            for k in 0..d {
                data[k + d * k] = 1.0;
            }
            Host::shared().dense(data, vec![1, d, d, 1])
        })
        .collect();
    Mpo::from_sites(sites)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::{PanicCase, panic_message};

    fn term(d_l: usize, d_r: usize) -> DenseTensor<f64> {
        DenseTensor::<f64>::zeros(vec![d_l, d_r, d_l, d_r])
    }

    #[test]
    fn bond_term_helpers_reject_malformed_inputs() {
        let cases: [(PanicCase, &str); 5] = [
            (
                Box::new(|| drop(embed_bond_term(&term(2, 2), &[2, 2], 1))),
                "embed_bond_term: bond 1 needs sites 1 and 2 of 2",
            ),
            (
                Box::new(|| drop(embed_bond_term(&term(3, 2), &[2, 3], 0))),
                "embed_bond_term: term shape does not match the sites of bond 0",
            ),
            (
                Box::new(|| drop(bond_term_hamiltonian(&[term(2, 2), term(2, 2)], &[2, 2]))),
                "bond_term_hamiltonian: 2 terms for 2 sites",
            ),
            (
                Box::new(|| drop(bond_term_hamiltonian(&[term(2, 3), term(2, 2)], &[2, 3, 2]))),
                "bond_term_hamiltonian: term 1 does not match the sites of its bond",
            ),
            (
                Box::new(|| drop(bond_term_hamiltonian::<f64>(&[], &[2]))),
                "bond_term_hamiltonian: 0 terms for 1 sites",
            ),
        ];
        for (f, expected) in cases {
            let message = panic_message(f);
            assert!(message.contains(expected), "{message}");
        }
    }
}
