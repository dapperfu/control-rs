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
    /// Purpose: One frequency point of the Hessenberg evaluator, vectorized.
    /// Rationale: Real and imaginary parts are kept in separate arrays so each complex multiply-add is two real FMAs per lane. The right-hand sides are stored one column per input, so back substitution is a contiguous complex dot product of a row of `M` with a solution column. The whole point runs inside one `pulp` dispatch.
    /// Constraints: Same pivoting as the scalar oracle; FMA and reordered sums make agreement rounding-level (`oracle::eval_matches_scalar_oracle`).
    /// Reference: Req: SRS-LTI-010, plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md
    pub fn eval(&self, s: c64) -> Option<Mat<c64>> {
        pulp::Arch::new().dispatch(EvalOp { ev: self, s })
    }
}

struct EvalOp<'a> {
    ev: &'a HessenbergEvaluator,
    s: c64,
}

/// `(sum ar*br - ai*bi, sum ar*bi + ai*br)` over equal-length slices.
#[inline(always)]
fn cdot<S: pulp::Simd>(simd: S, ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    let (arh, art) = S::as_simd_f64s(ar);
    let (aih, ait) = S::as_simd_f64s(ai);
    let (brh, brt) = S::as_simd_f64s(br);
    let (bih, bit) = S::as_simd_f64s(bi);
    let (mut rr, mut ii, mut ri, mut ir) = (simd.splat_f64s(0.0), simd.splat_f64s(0.0), simd.splat_f64s(0.0), simd.splat_f64s(0.0));
    for k in 0..arh.len() {
        rr = simd.mul_add_f64s(arh[k], brh[k], rr);
        ii = simd.mul_add_f64s(aih[k], bih[k], ii);
        ri = simd.mul_add_f64s(arh[k], bih[k], ri);
        ir = simd.mul_add_f64s(aih[k], brh[k], ir);
    }
    let mut sr = simd.reduce_sum_f64s(rr) - simd.reduce_sum_f64s(ii);
    let mut si = simd.reduce_sum_f64s(ri) + simd.reduce_sum_f64s(ir);
    for k in 0..art.len() {
        sr += art[k] * brt[k] - ait[k] * bit[k];
        si += art[k] * bit[k] + ait[k] * brt[k];
    }
    (sr, si)
}

/// `y -= l * x` for complex scalar `l` and split-storage vectors.
#[inline(always)]
fn caxpy_neg<S: pulp::Simd>(simd: S, lr: f64, li: f64, xr: &[f64], xi: &[f64], yr: &mut [f64], yi: &mut [f64]) {
    let (nlr, nli, pli) = (simd.splat_f64s(-lr), simd.splat_f64s(-li), simd.splat_f64s(li));
    let (xrh, xrt) = S::as_simd_f64s(xr);
    let (xih, xit) = S::as_simd_f64s(xi);
    let (yrh, yrt) = S::as_mut_simd_f64s(yr);
    let (yih, yit) = S::as_mut_simd_f64s(yi);
    for k in 0..xrh.len() {
        // yr -= lr*xr - li*xi ; yi -= lr*xi + li*xr
        yrh[k] = simd.mul_add_f64s(pli, xih[k], simd.mul_add_f64s(nlr, xrh[k], yrh[k]));
        yih[k] = simd.mul_add_f64s(nli, xrh[k], simd.mul_add_f64s(nlr, xih[k], yih[k]));
    }
    for k in 0..xrt.len() {
        yrt[k] -= lr * xrt[k] - li * xit[k];
        yit[k] -= lr * xit[k] + li * xrt[k];
    }
}

impl pulp::WithSimd for EvalOp<'_> {
    type Output = Option<Mat<c64>>;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let EvalOp { ev, s } = self;
        let (n, m) = (ev.n, ev.m);
        // M = sI - H, row-major split storage; only the Hessenberg band is filled.
        let mut mr = vec![0.0; n * n];
        let mut mi = vec![0.0; n * n];
        for i in 0..n {
            for j in i.saturating_sub(1)..n {
                mr[i * n + j] = -ev.h[i * n + j];
            }
            mr[i * n + i] += s.re;
            mi[i * n + i] += s.im;
        }
        // Right-hand sides Q^T B, one column of length n per input: x[c * n + i].
        let mut xr: Vec<f64> = (0..m * n).map(|q| ev.bq[(q % n) * m + q / n]).collect();
        let mut xi = vec![0.0; m * n];
        let norm = |r: f64, i: f64| r.hypot(i);
        for k in 0..n.saturating_sub(1) {
            let (d, b) = (k * n + k, (k + 1) * n + k);
            if norm(mr[b], mi[b]) > norm(mr[d], mi[d]) {
                for j in k..n {
                    mr.swap(k * n + j, (k + 1) * n + j);
                    mi.swap(k * n + j, (k + 1) * n + j);
                }
                for c in 0..m {
                    xr.swap(c * n + k, c * n + k + 1);
                    xi.swap(c * n + k, c * n + k + 1);
                }
            }
            let piv = c64::new(mr[d], mi[d]);
            if piv == c64::new(0.0, 0.0) {
                return None;
            }
            let l = c64::new(mr[b], mi[b]) / piv;
            if l != c64::new(0.0, 0.0) {
                let (top_r, bot_r) = mr.split_at_mut((k + 1) * n);
                let (top_i, bot_i) = mi.split_at_mut((k + 1) * n);
                caxpy_neg(
                    simd,
                    l.re,
                    l.im,
                    &top_r[k * n + k + 1..(k + 1) * n],
                    &top_i[k * n + k + 1..(k + 1) * n],
                    &mut bot_r[k + 1..n],
                    &mut bot_i[k + 1..n],
                );
                for c in 0..m {
                    let (t, u) = (c * n + k, c * n + k + 1);
                    let (tr, ti) = (xr[t], xi[t]);
                    xr[u] -= l.re * tr - l.im * ti;
                    xi[u] -= l.re * ti + l.im * tr;
                }
            }
        }
        for i in (0..n).rev() {
            let piv = c64::new(mr[i * n + i], mi[i * n + i]);
            if piv == c64::new(0.0, 0.0) {
                return None;
            }
            let r = c64::new(1.0, 0.0) / piv;
            let (rowr, rowi) = (&mr[i * n + i + 1..(i + 1) * n], &mi[i * n + i + 1..(i + 1) * n]);
            for c in 0..m {
                let col = c * n;
                let (sr, si) = cdot(simd, rowr, rowi, &xr[col + i + 1..col + n], &xi[col + i + 1..col + n]);
                let v = (c64::new(xr[col + i], xi[col + i]) - c64::new(sr, si)) * r;
                xr[col + i] = v.re;
                xi[col + i] = v.im;
            }
        }
        let xm = Mat::from_fn(n, m, |i, c| c64::new(xr[c * n + i], xi[c * n + i]));
        Some(&ev.cq * &xm + &ev.d)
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
