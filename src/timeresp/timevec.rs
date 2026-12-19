//! Automatic simulation horizon and time-vector selection.

use faer::Mat;
use num_complex::Complex64 as c64;

use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::{eigvals, linspace, norm1};
use crate::lti::System;
use crate::statesp::StateSpace;

fn spacing(x: f64) -> f64 {
    let a = x.abs();
    a.next_up() - a
}

/// Purpose: Balancing `b = D^-1 P^T A P D` as scipy `matrix_balance(A, separate=True)` (LAPACK >= 3.12 DGEBAL, job 'B').
/// Rationale: scipy `matrix_balance` conditions the eigenproblem before eigenvector sensitivities are measured; the permutation must match because python applies the eigenvectors of the permuted matrix.
/// Reference: Req: SRS-TIMERESP-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, _ideal_tfinal_and_dt
/// Reference: E. Anderson et al., LAPACK Users' Guide, 3rd ed., SIAM 1999, DGEBAL
///
/// Returns `(b, scale, perm)` with scipy's `(sca, perm)` conventions.
pub fn balance_scale(a: &Mat<f64>) -> (Mat<f64>, Vec<f64>, Vec<usize>) {
    let n = a.nrows();
    let mut b = a.clone();
    let mut ps = vec![1.0; n];
    let swap = |b: &mut Mat<f64>, i: usize, j: usize, rows_to: usize, cols_from: usize| {
        for r in 0..rows_to {
            let t = b[(r, i)];
            b[(r, i)] = b[(r, j)];
            b[(r, j)] = t;
        }
        for c in cols_from..n {
            let t = b[(i, c)];
            b[(i, c)] = b[(j, c)];
            b[(j, c)] = t;
        }
    };
    // permutation: rows isolating an eigenvalue go to the bottom
    let (mut k, mut l) = (0usize, n);
    let mut noconv = n > 0;
    'rows: while noconv {
        noconv = false;
        let mut i = l;
        while i > 0 {
            i -= 1;
            if i >= l {
                continue;
            }
            if (0..l).all(|j| j == i || b[(i, j)] == 0.0) {
                ps[l - 1] = i as f64;
                if i != l - 1 {
                    swap(&mut b, i, l - 1, l, k);
                }
                noconv = true;
                if l == 1 {
                    l = 0;
                    break 'rows;
                }
                l -= 1;
            }
        }
    }
    // columns isolating an eigenvalue go to the top
    noconv = l > 0;
    while noconv {
        noconv = false;
        let mut j = k;
        while j < l {
            if (k..l).all(|i| i == j || b[(i, j)] == 0.0) {
                ps[k] = j as f64;
                if j != k {
                    swap(&mut b, j, k, l, k);
                }
                noconv = true;
                k += 1;
            }
            j += 1;
        }
    }
    let (lo, hi) = (k, l); // active window [lo, hi)
    let mut scale = vec![1.0; n];
    let sfmin1 = f64::MIN_POSITIVE / f64::EPSILON;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * 2.0;
    let sfmax2 = 1.0 / sfmin2;
    let mut noconv = true;
    let mut iter = 0;
    while noconv && iter < 1000 {
        iter += 1;
        noconv = false;
        for i in lo..hi {
            let mut c = (lo..hi).map(|k| b[(k, i)].powi(2)).sum::<f64>().sqrt();
            let mut r = (lo..hi).map(|k| b[(i, k)].powi(2)).sum::<f64>().sqrt();
            let mut ca = (0..hi).map(|k| b[(k, i)].abs()).fold(0.0, f64::max);
            let mut ra = (lo..n).map(|k| b[(i, k)].abs()).fold(0.0, f64::max);
            if c == 0.0 || r == 0.0 || !(c + r).is_finite() {
                continue;
            }
            let mut g = r / 2.0;
            let mut f: f64 = 1.0;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f *= 2.0;
                c *= 2.0;
                ca *= 2.0;
                r /= 2.0;
                g /= 2.0;
                ra /= 2.0;
            }
            g = c / 2.0;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
                f /= 2.0;
                c /= 2.0;
                g /= 2.0;
                ca /= 2.0;
                r *= 2.0;
                ra *= 2.0;
            }
            if c + r >= 0.95 * s {
                continue;
            }
            if f < 1.0 && scale[i] < 1.0 && f * scale[i] <= sfmin1 {
                continue;
            }
            if f > 1.0 && scale[i] > 1.0 && scale[i] >= sfmax1 / f {
                continue;
            }
            scale[i] *= f;
            noconv = true;
            for k in lo..n {
                b[(i, k)] /= f;
            }
            for k in 0..hi {
                b[(k, i)] *= f;
            }
        }
    }
    // scipy's perm vector from the DGEBAL interchange record
    let mut perm: Vec<usize> = (0..n).collect();
    for (ind, x) in (hi..n).rev().map(|i| ps[i] as usize).enumerate().map(|(e, x)| (e + 1, x)) {
        if n - ind != x {
            perm.swap(x, n - ind);
        }
    }
    for (ind, &x) in ps.iter().take(lo).enumerate() {
        let x = x as usize;
        if ind != x {
            perm.swap(x, ind);
        }
    }
    (b, scale, perm)
}

/// Normalise a complex vector to unit 2-norm with its largest-modulus entry real (LAPACK DGEEV convention).
fn lapack_normalize(v: &mut [c64]) {
    let nrm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    if nrm == 0.0 {
        return;
    }
    let mut k = 0;
    let mut best = -1.0;
    for (i, z) in v.iter().enumerate() {
        if z.norm_sqr() > best {
            best = z.norm_sqr();
            k = i;
        }
    }
    let ph = v[k] / v[k].norm();
    let f = ph.conj() / nrm;
    for z in v.iter_mut() {
        *z *= f;
    }
}

/// Eigenvalues with right and left eigenvectors (columns), each normalised as LAPACK DGEEV does.
fn eig_left_right(b: &Mat<f64>) -> Result<(Vec<c64>, Mat<c64>, Mat<c64>)> {
    let n = b.nrows();
    let e = b.eigen().map_err(|e| Error::LinAlg(format!("eigendecomposition failed: {e:?}")))?;
    let p: Vec<c64> = (0..n).map(|i| e.S().column_vector()[i]).collect();
    let mut r = e.U().to_owned();
    for j in 0..n {
        let mut col: Vec<c64> = (0..n).map(|i| r[(i, j)]).collect();
        lapack_normalize(&mut col);
        for i in 0..n {
            r[(i, j)] = col[i];
        }
    }
    // Left eigenvectors: right eigenvectors of b^T, matched to the eigenvalues of b.
    let et = b
        .transpose()
        .to_owned()
        .eigen()
        .map_err(|e| Error::LinAlg(format!("eigendecomposition failed: {e:?}")))?;
    let pt: Vec<c64> = (0..n).map(|i| et.S().column_vector()[i]).collect();
    let mut used = vec![false; n];
    let mut l = Mat::<c64>::zeros(n, n);
    for j in 0..n {
        let mut best = usize::MAX;
        let mut bd = f64::INFINITY;
        for k in 0..n {
            // u^H b = p u^H  <=>  b^T u = conj(p) u for real b
            let dist = (pt[k] - p[j].conj()).norm();
            if !used[k] && dist < bd {
                bd = dist;
                best = k;
            }
        }
        used[best] = true;
        let mut col: Vec<c64> = (0..n).map(|i| et.U()[(i, best)]).collect();
        lapack_normalize(&mut col);
        for i in 0..n {
            l[(i, j)] = col[i];
        }
    }
    // For an upper-triangular b (e.g. after the balancing permutation) LAPACK's
    // DTREVC sets the component at the eigenvalue's diagonal position to +1, so
    // fix the otherwise arbitrary sign of real eigenvectors the same way.
    let triangular = (0..n).all(|j| (j + 1..n).all(|i| b[(i, j)] == 0.0));
    if triangular {
        let mut taken = vec![false; n];
        for j in 0..n {
            if p[j].im != 0.0 {
                continue;
            }
            let Some(k) = (0..n).find(|&k| !taken[k] && b[(k, k)] == p[j].re) else { continue };
            taken[k] = true;
            for m in [&mut r, &mut l] {
                if m[(k, j)].re < 0.0 {
                    for i in 0..n {
                        m[(i, j)] = -m[(i, j)];
                    }
                }
            }
        }
    }
    Ok((p, r, l))
}

fn is_static(ss: &StateSpace) -> bool {
    ss.nstates() == 0 || (ss.a.col_iter().all(|c| c.iter().all(|&v| v == 0.0)) && ss.b.col_iter().all(|c| c.iter().all(|&v| v == 0.0)))
}

/// Purpose: Ideal simulation horizon `tfinal` and step `dt` from the system's modes.
/// Rationale: Port of Ilhan Polat's modal-relevance heuristic so default time vectors match python-control.
/// Reference: Req: SRS-TIMERESP-002, SRS-TIMERESP-004, SRS-TIMERESP-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, _ideal_tfinal_and_dt
/// Reference: G. H. Golub, C. F. Van Loan, Matrix Computations, Sec. 7.2.2
pub fn ideal_tfinal_and_dt(sys: &System, is_step: bool) -> Result<(f64, f64)> {
    let ss = sys.to_ss()?;
    let sqrt_eps = f64::EPSILON.sqrt();
    let default_tfinal = 5.0;
    let default_dt = 0.1;
    let total_cycles = 5.0;
    let pts_per_cycle = 25.0;
    let log_decay_percent = 1000f64.ln();
    let sdt = ss.dt().sampling_time();
    let isdt = matches!(ss.dt(), Timebase::Discrete(_) | Timebase::DiscreteUnspecified);
    let dtval = match ss.dt() {
        Timebase::Discrete(d) => d,
        _ => 1.0,
    };
    let _ = sdt;
    if is_static(&ss) {
        return Ok((default_tfinal, if isdt { dtval } else { default_dt }));
    }
    if isdt {
        let dt = dtval;
        let mut tfinal: f64 = default_tfinal;
        let p_all = eigvals(ss.a.as_ref())?;
        let ln = |z: c64| z.ln() / dt;
        let (p_u, mut p): (Vec<c64>, Vec<c64>) = p_all.into_iter().partition(|z| z.norm() >= 1.0 + sqrt_eps);
        let notreal: Vec<&c64> = p_u.iter().filter(|z| !(z.re < 0.0 && z.im.abs() < sqrt_eps)).collect();
        if !notreal.is_empty() {
            let t = notreal.iter().map(|z| log_decay_percent / ln(**z).norm()).fold(f64::MIN, f64::max);
            tfinal = tfinal.max(t);
        }
        p.retain(|z| z.norm() >= sqrt_eps);
        let (p_nr, rest): (Vec<c64>, Vec<c64>) =
            p.into_iter().partition(|z| z.re < 0.0 && z.im.abs() < sqrt_eps && (z.re + 1.0).abs() > sqrt_eps);
        p = rest;
        if !p_nr.is_empty() {
            let t = p_nr.iter().map(|z| log_decay_percent / ln(*z).re.abs()).fold(f64::MIN, f64::max);
            tfinal = tfinal.max(t);
        }
        let (p_int, rest): (Vec<c64>, Vec<c64>) = p.into_iter().partition(|z| z.re - 1.0 < sqrt_eps && z.im.abs() < sqrt_eps);
        p = rest;
        let (p_w, rest): (Vec<c64>, Vec<c64>) = p.into_iter().partition(|z| (z.norm() - 1.0).abs() < sqrt_eps);
        p = rest;
        if !p_w.is_empty() {
            let m = p_w.iter().map(|z| ln(*z).norm()).fold(f64::INFINITY, f64::min);
            tfinal = tfinal.max(total_cycles * 2.0 * std::f64::consts::PI / m);
        }
        if !p.is_empty() {
            let m = p.iter().map(|z| ln(*z).re.abs()).fold(f64::INFINITY, f64::min);
            tfinal = tfinal.max(log_decay_percent / m);
        }
        if !p_int.is_empty() {
            tfinal *= 5.0;
        }
        return Ok((tfinal, dt));
    }

    // continuous time
    let n = ss.nstates();
    let (b, sca, perm) = balance_scale(&ss.a);
    let (mut p, mut r, mut l) = eig_left_right(&b)?;
    let eig_sens: Vec<f64> = (0..n)
        .map(|j| {
            let s: c64 = (0..n).map(|i| l[(i, j)] * r[(i, j)]).sum();
            (1.0 / s.re.max(1e-12)).min(1e12)
        })
        .collect();
    let bn = norm1(b.as_ref());
    for j in 0..n {
        if p[j].norm() < spacing(eig_sens[j] * bn) {
            p[j] = c64::new(0.0, 0.0);
        }
    }
    for i in 0..n {
        for j in 0..n {
            // python: l[perm, :] *= 1/sca[:, None]
            l[(perm[i], j)] /= sca[i];
            r[(perm[i], j)] *= sca[i];
        }
    }
    let (ny, nu) = (ss.c.nrows(), ss.b.ncols());
    // w = C r  (ny x n), v = l^H B (n x nu)
    let wcol_norm = |j: usize| -> f64 {
        (0..ny)
            .map(|i| (0..n).map(|k| r[(k, j)] * ss.c[(i, k)]).sum::<c64>().norm_sqr())
            .sum::<f64>()
            .sqrt()
    };
    let vrow_norm = |j: usize| -> f64 {
        (0..nu)
            .map(|m| (0..n).map(|k| l[(k, j)].conj() * ss.b[(k, m)]).sum::<c64>().norm_sqr())
            .sum::<f64>()
            .sqrt()
    };
    let wn: Vec<f64> = p.iter().map(|z| z.norm()).collect();
    let origin = wn.iter().any(|&w| w == 0.0);
    let ok: Vec<bool> = eig_sens.iter().map(|e| e.abs() <= 1.0 / sqrt_eps).collect();
    let mut dc = vec![0.0; n];
    for j in 0..n {
        if ok[j] {
            dc[j] = vrow_norm(j) * wcol_norm(j) * eig_sens[j];
        }
        if wn[j] != 0.0 {
            if is_step {
                dc[j] /= wn[j];
            }
        } else {
            dc[j] = 0.0;
        }
        if p[j].im != 0.0 {
            dc[j] *= 2.0;
        }
    }
    let dcmax = dc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut tf_list = vec![];
    let mut dt_list = vec![];
    for j in 0..n {
        if !(dc[j] > 0.1 * dcmax || !ok[j]) {
            continue;
        }
        let (pj, wj) = (p[j], wn[j]);
        let int = wj == 0.0;
        let iw = pj.im != 0.0 && pj.re.abs() <= sqrt_eps;
        if iw {
            tf_list.push(total_cycles * 2.0 * std::f64::consts::PI / wj);
            dt_list.push(2.0 * std::f64::consts::PI / pts_per_cycle / wj);
        } else if !int {
            let texp = log_decay_percent / pj.re.abs();
            tf_list.push(texp);
            dt_list.push((texp / 50.0).min(2.0 * std::f64::consts::PI / pts_per_cycle / wj));
        }
    }
    let _ = &mut r;
    if tf_list.is_empty() {
        return Ok((default_tfinal * 5.0, default_dt * 5.0));
    }
    let tfinal = tf_list.iter().copied().fold(f64::NEG_INFINITY, f64::max) * if origin { 5.0 } else { 1.0 };
    let dt = dt_list.iter().copied().fold(f64::INFINITY, f64::min);
    Ok((tfinal, dt))
}

/// Purpose: Default time vector with a reasonable number of points (`_default_time_vector`).
/// Rationale: Uses [`ideal_tfinal_and_dt`] and the python point-count clamps (100..5000 CT, 20..5000 DT).
/// Reference: Req: SRS-TIMERESP-002, SRS-TIMERESP-004, SRS-TIMERESP-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, _default_time_vector
pub fn default_time_vector(sys: &System, n: Option<usize>, tfinal: Option<f64>, is_step: bool) -> Result<Vec<f64>> {
    let (n_max, n_min_ct, n_min_dt) = (5000.0, 100.0, 20.0);
    let (ideal_tfinal, ideal_dt) = ideal_tfinal_and_dt(sys, is_step)?;
    let dt = match sys {
        System::Ss(s) => s.dt(),
        System::Tf(t) => t.dt(),
        System::Frd(_) => return Err(Error::Type("time response of FRD not supported".into())),
    };
    if let Some(sdt) = match dt {
        Timebase::Discrete(d) => Some(d),
        Timebase::DiscreteUnspecified => Some(1.0), // python: dt=True acts as 1
        _ => None,
    } {
        let (nn, tf) = match tfinal {
            None => {
                let nn = ((ideal_tfinal / sdt).ceil() + 1.0).clamp(n_min_dt, n_max) as usize;
                (nn, sdt * (nn - 1) as f64)
            }
            Some(tf) => {
                let nn = (tf / sdt).ceil() as usize + 1;
                (nn, sdt * (nn - 1) as f64)
            }
        };
        return Ok(linspace(0.0, tf, nn));
    }
    let tf = tfinal.unwrap_or(ideal_tfinal);
    let nn = n.unwrap_or_else(|| ((tf / ideal_dt).ceil() + 1.0).clamp(n_min_ct, n_max) as usize);
    Ok(linspace(0.0, tf, nn))
}

/// Default time vector covering a list of systems (longest horizon, most points).
pub fn default_time_vector_list(systems: &[System], n: Option<usize>, tfinal: Option<f64>, is_step: bool) -> Result<Vec<f64>> {
    let (mut tmax, mut nmax) = (0.0f64, 0usize);
    for s in systems {
        let tv = default_time_vector(s, n, tfinal, is_step)?;
        tmax = tmax.max(*tv.last().unwrap_or(&0.0));
        nmax = nmax.max(tv.len());
    }
    Ok(linspace(0.0, tmax, nmax))
}
