//! Structured linear algebra for repeated evaluations at large state dimension.
//!
//! The transfer matrix `C (sI - A)^-1 B + D` is evaluated at many points by
//! reducing `A` to upper Hessenberg form once, so each point costs `O(n^2 m)`
//! instead of a dense `O(n^3)` LU factorization.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::{Conj, Mat, MatRef, Par, c64};

/// Purpose: Orthogonal Hessenberg reduction `A = Q H Q^T`, returning `(H, Q)`.
/// Rationale: faer's blocked Householder reduction (the same kernel its eigensolver uses); `Q` is formed explicitly because it is applied to `B` and `C` once.
/// Reference: Req: SRS-LTI-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: G. H. Golub, C. F. Van Loan, Matrix Computations, 4th ed., Sec. 7.4.3
pub fn hessenberg(a: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
    let n = a.nrows();
    let mut h = a.to_owned();
    let mut q = Mat::<f64>::identity(n, n);
    if n < 3 {
        return (h, q);
    }
    let bs = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<f64>(n - 1, n - 1);
    let par = Par::Seq;
    let req = faer::linalg::evd::hessenberg::hessenberg_in_place_scratch::<f64>(
        n,
        bs,
        par,
        Default::default(),
    )
    .or(
        faer::linalg::householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<f64>(
            n - 1,
            bs,
            n - 1,
        ),
    );
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);
    let mut hh = Mat::<f64>::zeros(bs, n - 1);
    faer::linalg::evd::hessenberg::hessenberg_in_place(
        h.as_mut(),
        hh.as_mut(),
        par,
        stack,
        Default::default(),
    );
    faer::linalg::householder::apply_block_householder_sequence_on_the_right_in_place_with_conj(
        h.as_ref().submatrix(1, 0, n - 1, n - 1),
        hh.as_ref(),
        Conj::No,
        q.as_mut().submatrix_mut(1, 1, n - 1, n - 1),
        par,
        stack,
    );
    for j in 0..n {
        for i in j + 2..n {
            h[(i, j)] = 0.0;
        }
    }
    (h, q)
}

/// Purpose: Transfer-matrix evaluator `G(s) = C (sI - A)^-1 B + D` for many points (the `tb05ad` idea).
/// Rationale: One Hessenberg reduction, then per point a Hessenberg LU with adjacent-row partial pivoting and a back substitution, `O(n^2 (m + 1))`.
/// Reference: Req: SRS-LTI-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: A. J. Laub, Efficient multivariable frequency response computations, IEEE TAC 26(2), 1981
pub struct HessenbergEvaluator {
    n: usize,
    m: usize,
    /// `H` row-major, `h[i * n + j]`.
    h: Vec<f64>,
    /// `Q^T B` row-major, `bq[i * m + j]`.
    bq: Vec<f64>,
    cq: Mat<c64>,
    d: Mat<c64>,
}

impl HessenbergEvaluator {
    /// Reduce `(A, B, C, D)` once.
    pub fn new(a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, d: MatRef<'_, f64>) -> Self {
        let (n, m) = (a.nrows(), b.ncols());
        let (h, q) = hessenberg(a);
        let bq = q.transpose() * b;
        let cq = c * &q;
        HessenbergEvaluator {
            n,
            m,
            h: (0..n * n).map(|k| h[(k / n, k % n)]).collect(),
            bq: (0..n * m).map(|k| bq[(k / m, k % m)]).collect(),
            cq: Mat::from_fn(cq.nrows(), n, |i, j| c64::new(cq[(i, j)], 0.0)),
            d: Mat::from_fn(d.nrows(), d.ncols(), |i, j| c64::new(d[(i, j)], 0.0)),
        }
    }

    /// `G(s)`, or `None` when `sI - A` is exactly singular.
    pub fn eval(&self, s: c64) -> Option<Mat<c64>> {
        let (n, m) = (self.n, self.m);
        // M = sI - H, row-major; only the Hessenberg band is touched.
        let mut mm = vec![c64::new(0.0, 0.0); n * n];
        for i in 0..n {
            for j in i.saturating_sub(1)..n {
                mm[i * n + j] = c64::new(-self.h[i * n + j], 0.0);
            }
            mm[i * n + i] += s;
        }
        let mut x: Vec<c64> = self.bq.iter().map(|&v| c64::new(v, 0.0)).collect();
        for k in 0..n.saturating_sub(1) {
            if mm[(k + 1) * n + k].norm() > mm[k * n + k].norm() {
                for j in k..n {
                    mm.swap(k * n + j, (k + 1) * n + j);
                }
                for j in 0..m {
                    x.swap(k * m + j, (k + 1) * m + j);
                }
            }
            let piv = mm[k * n + k];
            if piv == c64::new(0.0, 0.0) {
                return None;
            }
            let l = mm[(k + 1) * n + k] / piv;
            if l != c64::new(0.0, 0.0) {
                let (top, bot) = mm.split_at_mut((k + 1) * n);
                for j in k + 1..n {
                    bot[j] -= l * top[k * n + j];
                }
                let (top, bot) = x.split_at_mut((k + 1) * m);
                for j in 0..m {
                    bot[j] -= l * top[k * m + j];
                }
            }
        }
        for i in (0..n).rev() {
            let piv = mm[i * n + i];
            if piv == c64::new(0.0, 0.0) {
                return None;
            }
            let (head, tail) = x.split_at_mut((i + 1) * m);
            let xi = &mut head[i * m..];
            for j in i + 1..n {
                let a = mm[i * n + j];
                let xj = &tail[(j - i - 1) * m..(j - i) * m];
                for (v, w) in xi.iter_mut().zip(xj) {
                    *v -= a * w;
                }
            }
            let r = c64::new(1.0, 0.0) / piv;
            for v in xi.iter_mut() {
                *v *= r;
            }
        }
        let xm = Mat::from_fn(n, m, |i, j| x[i * m + j]);
        Some(&self.cq * &xm + &self.d)
    }
}

/// Purpose: Test-only scalar reference for `HessenbergEvaluator::eval`, kept to cross-check the vectorized evaluator.
/// Rationale: A verbatim copy of the interleaved-`c64` elimination before vectorization; the SIMD kernels may fuse or reorder operations, so agreement is checked to a relative tolerance.
/// Reference: Req: SRS-LTI-010, plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md
#[cfg(test)]
mod oracle {
    use super::HessenbergEvaluator;
    use faer::{Mat, c64};

    pub fn eval_scalar(ev: &HessenbergEvaluator, s: c64) -> Option<Mat<c64>> {
        let (n, m) = (ev.n, ev.m);
        // M = sI - H, row-major; only the Hessenberg band is touched.
        let mut mm = vec![c64::new(0.0, 0.0); n * n];
        for i in 0..n {
            for j in i.saturating_sub(1)..n {
                mm[i * n + j] = c64::new(-ev.h[i * n + j], 0.0);
            }
            mm[i * n + i] += s;
        }
        let mut x: Vec<c64> = ev.bq.iter().map(|&v| c64::new(v, 0.0)).collect();
        for k in 0..n.saturating_sub(1) {
            if mm[(k + 1) * n + k].norm() > mm[k * n + k].norm() {
                for j in k..n {
                    mm.swap(k * n + j, (k + 1) * n + j);
                }
                for j in 0..m {
                    x.swap(k * m + j, (k + 1) * m + j);
                }
            }
            let piv = mm[k * n + k];
            if piv == c64::new(0.0, 0.0) {
                return None;
            }
            let l = mm[(k + 1) * n + k] / piv;
            if l != c64::new(0.0, 0.0) {
                let (top, bot) = mm.split_at_mut((k + 1) * n);
                for j in k + 1..n {
                    bot[j] -= l * top[k * n + j];
                }
                let (top, bot) = x.split_at_mut((k + 1) * m);
                for j in 0..m {
                    bot[j] -= l * top[k * m + j];
                }
            }
        }
        for i in (0..n).rev() {
            let piv = mm[i * n + i];
            if piv == c64::new(0.0, 0.0) {
                return None;
            }
            let (head, tail) = x.split_at_mut((i + 1) * m);
            let xi = &mut head[i * m..];
            for j in i + 1..n {
                let a = mm[i * n + j];
                let xj = &tail[(j - i - 1) * m..(j - i) * m];
                for (v, w) in xi.iter_mut().zip(xj) {
                    *v -= a * w;
                }
            }
            let r = c64::new(1.0, 0.0) / piv;
            for v in xi.iter_mut() {
                *v *= r;
            }
        }
        let xm = Mat::from_fn(n, m, |i, j| x[i * m + j]);
        Some(&ev.cq * &xm + &ev.d)
    }

    fn val(k: usize) -> f64 {
        ((k.wrapping_mul(2654435761) % 1000) as f64) / 500.0 - 1.0
    }

    #[test]
    fn eval_matches_scalar_oracle() {
        for &(n, m, p) in &[(1, 1, 1), (2, 1, 2), (3, 2, 1), (8, 2, 3), (33, 3, 2), (100, 1, 1)] {
            let a = Mat::from_fn(n, n, |i, j| val(i * 13 + j * 5 + 1) - if i == j { 2.0 } else { 0.0 });
            let b = Mat::from_fn(n, m, |i, j| val(i * 3 + j + 501));
            let c = Mat::from_fn(p, n, |i, j| val(i + j * 11 + 901));
            let d = Mat::from_fn(p, m, |i, j| val(i + j + 1301));
            let ev = HessenbergEvaluator::new(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref());
            for &w in &[1e-3, 0.1, 1.0, 10.0, 1e3] {
                for s in [c64::new(0.0, w), c64::new(-0.5, w)] {
                    let got = ev.eval(s).expect("nonsingular");
                    let want = eval_scalar(&ev, s).expect("nonsingular");
                    let scale = (0..p).flat_map(|i| (0..m).map(move |j| (i, j))).fold(1.0f64, |acc, (i, j)| acc.max(want[(i, j)].norm()));
                    for i in 0..p {
                        for j in 0..m {
                            let e = (got[(i, j)] - want[(i, j)]).norm();
                            assert!(e <= 1e-12 * scale, "n={n} s={s}: {} vs {}", got[(i, j)], want[(i, j)]);
                        }
                    }
                }
            }
        }
    }
}
