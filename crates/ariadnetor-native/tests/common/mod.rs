//! The faer ops of `NativeBackend` on square `f64` inputs.

use ariadnetor_core::backend::{
    ComputeBackend, EigDescriptor, EighDescriptor, ExecPolicy, GemmDescriptor, LqDescriptor,
    MemoryOrder, QrDescriptor, SolveDescriptor, SvdDescriptor, TridiagEighDescriptor,
};
use ariadnetor_native::NativeBackend;
use num_complex::Complex;

/// Run every faer op on `n` by `n` inputs under `policy`. Returns the name and
/// the bits of all outputs of each.
pub(crate) fn run_faer_ops(n: usize, policy: ExecPolicy) -> Vec<(&'static str, Vec<u64>)> {
    let backend = NativeBackend::new();
    let order = MemoryOrder::ColumnMajor;
    // Entries without structure, on a diagonal large enough for the solve.
    let entry = |i: usize, j: usize| {
        let noise = ((i * 7919 + j * 104_729) % 1009) as f64 / 1009.0 - 0.5;
        if i == j { noise + n as f64 } else { noise }
    };
    let matrix = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..n * n).map(|at| f(at % n, at / n)).collect()
    };
    let a = matrix(&entry);
    let symmetric = matrix(&|i, j| entry(i.min(j), i.max(j)));
    let zeros = || vec![0.0; n * n];
    let mut results = Vec::new();

    let mut c = zeros();
    backend
        .gemm(GemmDescriptor {
            m: n,
            n,
            k: n,
            alpha: 1.0,
            a: &a,
            b: &symmetric,
            beta: 0.0,
            c: &mut c,
            trans_a: false,
            trans_b: false,
            order,
            policy,
        })
        .unwrap();
    results.push(("gemm", bits(&[&c])));

    let (mut u, mut s, mut vt) = (zeros(), vec![0.0; n], zeros());
    backend
        .svd(SvdDescriptor {
            m: n,
            n,
            a: &a,
            u: &mut u,
            s: &mut s,
            vt: &mut vt,
            order,
            policy,
        })
        .unwrap();
    results.push(("svd", bits(&[&u, &s, &vt])));

    let (mut q, mut r) = (zeros(), zeros());
    backend
        .qr(QrDescriptor {
            m: n,
            n,
            a: &a,
            q: &mut q,
            r: &mut r,
            order,
            policy,
        })
        .unwrap();
    results.push(("qr", bits(&[&q, &r])));

    let (mut l, mut q) = (zeros(), zeros());
    backend
        .lq(LqDescriptor {
            m: n,
            n,
            a: &a,
            l: &mut l,
            q: &mut q,
            order,
            policy,
        })
        .unwrap();
    results.push(("lq", bits(&[&l, &q])));

    let (mut w, mut v) = (vec![0.0; n], zeros());
    backend
        .eigh(EighDescriptor {
            n,
            a: &symmetric,
            w: &mut w,
            v: &mut v,
            order,
            policy,
        })
        .unwrap();
    results.push(("eigh", bits(&[&w, &v])));

    let (mut w, mut v) = (vec![0.0; n], zeros());
    backend
        .tridiag_eigh(TridiagEighDescriptor {
            n,
            d: &a[..n],
            e: &a[n..2 * n - 1],
            w: &mut w,
            v: &mut v,
            order,
            policy,
        })
        .unwrap();
    results.push(("tridiag_eigh", bits(&[&w, &v])));

    let zero = Complex::new(0.0, 0.0);
    let (mut w, mut v) = (vec![zero; n], vec![zero; n * n]);
    backend
        .eig(EigDescriptor {
            n,
            a: &a,
            w: &mut w,
            v: &mut v,
            order,
            policy,
        })
        .unwrap();
    let parts: Vec<f64> = w.iter().chain(&v).flat_map(|z| [z.re, z.im]).collect();
    results.push(("eig", bits(&[&parts])));

    let mut x = zeros();
    backend
        .solve(SolveDescriptor {
            n,
            nrhs: n,
            a: &a,
            b: &symmetric,
            x: &mut x,
            order,
            policy,
        })
        .unwrap();
    results.push(("solve", bits(&[&x])));

    results
}

fn bits(outputs: &[&[f64]]) -> Vec<u64> {
    outputs.concat().into_iter().map(f64::to_bits).collect()
}
