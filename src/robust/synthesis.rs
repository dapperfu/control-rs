//! Riccati-based H2 and H-infinity output-feedback synthesis (the
//! algorithms behind SLICOT SB10HD / SB10AD, which `rlicot` does not port).
//!
//! The plant is partitioned as
//! `P = [A | B1 B2; C1 | D11 D12; C2 | D21 D22]` with `ncon` control inputs
//! (last inputs) and `nmeas` measurements (last outputs), then normalized so
//! that `D12 = [0; I]` and `D21 = [0 I]` (SB10PD).

use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{Mat, eigvals, eye, hstack, inv, singular_values, solve, svd, vstack};
use crate::mateqn::{RiccatiOptions, care};
use crate::statesp::StateSpace;

/// Relative accuracy of the H-infinity gamma bisection.
pub(crate) const GTOL: f64 = 1e-6;

fn sub(m: &Mat<f64>, r0: usize, r1: usize, c0: usize, c1: usize) -> Mat<f64> {
    Mat::from_fn(r1 - r0, c1 - c0, |i, j| m[(r0 + i, c0 + j)])
}

fn hcat(blocks: &[&Mat<f64>]) -> Result<Mat<f64>> {
    hstack(&blocks.iter().map(|b| b.as_ref()).collect::<Vec<_>>())
}

fn vcat(blocks: &[&Mat<f64>]) -> Result<Mat<f64>> {
    vstack(&blocks.iter().map(|b| b.as_ref()).collect::<Vec<_>>())
}

fn rcond(m: &Mat<f64>) -> Result<f64> {
    let s = singular_values(m.as_ref())?;
    match (s.first(), s.last()) {
        (Some(&hi), Some(&lo)) if hi > 0.0 => Ok(lo / hi),
        (Some(_), Some(_)) => Ok(0.0),
        _ => Ok(1.0),
    }
}

/// Lower Cholesky factor of a symmetric positive definite matrix.
fn chol_lower(a: &Mat<f64>) -> Result<Mat<f64>> {
    let n = a.nrows();
    let mut l = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        let mut d = a[(j, j)];
        for k in 0..j {
            d -= l[(j, k)] * l[(j, k)];
        }
        if d <= 0.0 {
            return Err(Error::Value("matrix is not positive definite".into()));
        }
        let d = d.sqrt();
        l[(j, j)] = d;
        for i in j + 1..n {
            let mut s = a[(i, j)];
            for k in 0..j {
                s -= l[(i, k)] * l[(j, k)];
            }
            l[(i, j)] = s / d;
        }
    }
    Ok(l)
}

/// Normalized plant data plus the input/output scalings.
pub(crate) struct Normalized {
    pub a: Mat<f64>,
    pub b1: Mat<f64>,
    pub b2: Mat<f64>,
    pub c1: Mat<f64>,
    pub c2: Mat<f64>,
    pub d11: Mat<f64>,
    pub d12: Mat<f64>,
    pub d21: Mat<f64>,
    pub d22: Mat<f64>,
    /// `u = tu * u_n`.
    pub tu: Mat<f64>,
    /// `y_n = ty * y`.
    pub ty: Mat<f64>,
    pub rcond_tu: f64,
    pub rcond_ty: f64,
}

impl Normalized {
    fn dims(&self) -> (usize, usize, usize, usize) {
        (self.b1.ncols(), self.b2.ncols(), self.c1.nrows(), self.c2.nrows())
    }
}

/// Partition and normalize the plant (SB10PD).
pub(crate) fn normalize(p: &StateSpace, nmeas: usize, ncon: usize) -> Result<Normalized> {
    let (n, m, np_) = (p.nstates(), p.ninputs(), p.noutputs());
    if ncon > m || nmeas > np_ {
        return Err(Error::Value(format!(
            "ncon ({ncon}) and nmeas ({nmeas}) must not exceed the plant inputs ({m}) and outputs ({np_})"
        )));
    }
    let (m1, m2, p1, p2) = (m - ncon, ncon, np_ - nmeas, nmeas);
    if m2 > p1 || p2 > m1 {
        return Err(Error::Value(
            "the plant must satisfy ncon <= noutputs - nmeas and nmeas <= ninputs - ncon".into(),
        ));
    }
    let b1 = sub(&p.b, 0, n, 0, m1);
    let b2 = sub(&p.b, 0, n, m1, m);
    let c1 = sub(&p.c, 0, p1, 0, n);
    let c2 = sub(&p.c, p1, np_, 0, n);
    let d11 = sub(&p.d, 0, p1, 0, m1);
    let d12 = sub(&p.d, 0, p1, m1, m);
    let d21 = sub(&p.d, p1, np_, 0, m1);
    let d22 = sub(&p.d, p1, np_, m1, m);
    let eps = f64::EPSILON;
    // D12 = U [S1; 0] V^T  ->  Uz = [U2 U1], tu = V S1^-1
    let (u, s12, v) = svd(d12.as_ref())?;
    if m2 > 0 && s12[m2 - 1] <= s12[0] * eps * (p1.max(m2) as f64) * 10.0 {
        return Err(Error::Value(
            "D12 does not have full column rank".into(),
        ));
    }
    let uz = Mat::from_fn(p1, p1, |i, j| {
        if j < p1 - m2 {
            u[(i, m2 + j)]
        } else {
            u[(i, j - (p1 - m2))]
        }
    });
    let tu = Mat::from_fn(m2, m2, |i, j| v[(i, j)] / s12[j]);
    // D21 = W [S1 0] Z^T  ->  Vw = [Z2 Z1], ty = S1^-1 W^T
    let (w, s21, z) = svd(d21.as_ref())?;
    if p2 > 0 && s21[p2 - 1] <= s21[0] * eps * (m1.max(p2) as f64) * 10.0 {
        return Err(Error::Value("D21 does not have full row rank".into()));
    }
    let vw = Mat::from_fn(m1, m1, |i, j| {
        if j < m1 - p2 {
            z[(i, p2 + j)]
        } else {
            z[(i, j - (m1 - p2))]
        }
    });
    let ty = Mat::from_fn(p2, p2, |i, j| w[(j, i)] / s21[i]);
    let rcond_tu = if m2 > 0 { s12[m2 - 1] / s12[0] } else { 1.0 };
    let rcond_ty = if p2 > 0 { s21[p2 - 1] / s21[0] } else { 1.0 };
    let uzt = uz.transpose().to_owned();
    Ok(Normalized {
        a: p.a.clone(),
        b1: &b1 * &vw,
        b2: &b2 * &tu,
        c1: &uzt * &c1,
        c2: &ty * &c2,
        d11: &uzt * &d11 * &vw,
        d12: &uzt * &d12 * &tu,
        d21: &ty * &d21 * &vw,
        d22: &ty * &d22 * &tu,
        tu,
        ty,
        rcond_tu,
        rcond_ty,
    })
}

/// Map a controller of the normalized, `D22 = 0` plant back to the plant.
pub(crate) fn denormalize(k: StateSpace, nz: &Normalized, p: &StateSpace) -> Result<StateSpace> {
    let k = if nz.d22.nrows() * nz.d22.ncols() > 0 && crate::linalg::norm_inf(nz.d22.as_ref()) > 0.0 {
        let g = StateSpace::static_gain(nz.d22.clone(), None)?;
        k.feedback(&g, -1.0)?
    } else {
        k
    };
    let (a, b, c, d) = (
        k.a.clone(),
        &k.b * &nz.ty,
        &nz.tu * &k.c,
        &nz.tu * &k.d * &nz.ty,
    );
    StateSpace::new_dt(a, b, c, d, p.io.dt)
}

fn stabilizing_care(
    a: &Mat<f64>,
    b: &Mat<f64>,
    q: &Mat<f64>,
    r: &Mat<f64>,
    s: &Mat<f64>,
) -> Option<Mat<f64>> {
    let (x, l, _) = care(
        a.as_ref(),
        b.as_ref(),
        q.as_ref(),
        Some(r.as_ref()),
        Some(s.as_ref()),
        None,
        &RiccatiOptions::default(),
    )
    .ok()?;
    let scale = 1.0 + crate::linalg::norm_inf(a.as_ref());
    if l.iter().any(|e| !e.re.is_finite() || e.re >= -1e-10 * scale) {
        return None;
    }
    if (0..x.nrows()).any(|i| (0..x.ncols()).any(|j| !x[(i, j)].is_finite())) {
        return None;
    }
    Some(Mat::from_fn(x.nrows(), x.ncols(), |i, j| 0.5 * (x[(i, j)] + x[(j, i)])))
}

fn min_eig_sym(x: &Mat<f64>) -> Result<f64> {
    Ok(eigvals(x.as_ref())?
        .iter()
        .map(|e| e.re)
        .fold(f64::INFINITY, f64::min))
}

fn spectral_radius(x: &Mat<f64>) -> Result<f64> {
    Ok(eigvals(x.as_ref())?
        .iter()
        .map(|e| e.norm())
        .fold(0.0, f64::max))
}

/// Lower bound on gamma from the feedthrough blocks
/// `max(||[D1111 D1112]||, ||[D1111; D1121]||)`.
pub(crate) fn gamma_lower_bound(nz: &Normalized) -> Result<f64> {
    let (m1, m2, p1, p2) = nz.dims();
    let top = sub(&nz.d11, 0, p1 - m2, 0, m1);
    let left = sub(&nz.d11, 0, p1, 0, m1 - p2);
    let n = |m: &Mat<f64>| -> Result<f64> {
        Ok(singular_values(m.as_ref())?.first().copied().unwrap_or(0.0))
    };
    Ok(n(&top)?.max(n(&left)?))
}

/// Central H-infinity controller of the normalized plant at level `gamma`
/// (Glover-Doyle 1988 general formulas, Zhou-Doyle-Glover Thm 17.?), or
/// `None` when no controller achieves `gamma`. Returns the controller and
/// the Riccati solutions `(X, Y)`.
pub(crate) fn hinf_central(
    nz: &Normalized,
    gamma: f64,
) -> Result<Option<(StateSpace, Mat<f64>, Mat<f64>)>> {
    let (m1, m2, p1, p2) = nz.dims();
    let n = nz.a.nrows();
    let g2 = gamma * gamma;
    if gamma <= gamma_lower_bound(nz)? * (1.0 + 1e-12) {
        return Ok(None);
    }
    let b = hcat(&[&nz.b1, &nz.b2])?;
    let c = vcat(&[&nz.c1, &nz.c2])?;
    let d1s = hcat(&[&nz.d11, &nz.d12])?; // p1 x (m1+m2)
    let ds1 = vcat(&[&nz.d11, &nz.d21])?; // (p1+p2) x m1
    let mut r = d1s.transpose() * &d1s;
    for i in 0..m1 {
        r[(i, i)] -= g2;
    }
    let mut rt = &ds1 * ds1.transpose();
    for i in 0..p1 {
        rt[(i, i)] -= g2;
    }
    let x = match stabilizing_care(
        &nz.a,
        &b,
        &(nz.c1.transpose() * &nz.c1),
        &r,
        &(nz.c1.transpose() * &d1s),
    ) {
        Some(x) => x,
        None => return Ok(None),
    };
    let y = match stabilizing_care(
        &nz.a.transpose().to_owned(),
        &c.transpose().to_owned(),
        &(&nz.b1 * nz.b1.transpose()),
        &rt,
        &(&nz.b1 * ds1.transpose()),
    ) {
        Some(y) => y,
        None => return Ok(None),
    };
    let tol = 1e-10;
    let sx = 1.0 + crate::linalg::norm_inf(x.as_ref());
    let sy = 1.0 + crate::linalg::norm_inf(y.as_ref());
    if n > 0 && (min_eig_sym(&x)? < -tol * sx || min_eig_sym(&y)? < -tol * sy) {
        return Ok(None);
    }
    if n > 0 && spectral_radius(&(&x * &y))? >= g2 * (1.0 - 1e-12) {
        return Ok(None);
    }
    // F = -R^-1 (D1*' C1 + B' X),  H = -(B1 D*1' + Y C') Rt^-1
    let f = -solve(r.as_ref(), (d1s.transpose() * &nz.c1 + b.transpose() * &x).as_ref())?;
    let ht = solve(rt.as_ref(), (&ds1 * nz.b1.transpose() + &c * &y).as_ref())?;
    let h = -ht.transpose().to_owned();
    let f2 = sub(&f, m1, m1 + m2, 0, n);
    let f12 = sub(&f, m1 - p2, m1, 0, n);
    let h2 = sub(&h, 0, n, p1, p1 + p2);
    let h12 = sub(&h, 0, n, p1 - m2, p1);
    let d1111 = sub(&nz.d11, 0, p1 - m2, 0, m1 - p2);
    let d1112 = sub(&nz.d11, 0, p1 - m2, m1 - p2, m1);
    let d1121 = sub(&nz.d11, p1 - m2, p1, 0, m1 - p2);
    let d1122 = sub(&nz.d11, p1 - m2, p1, m1 - p2, m1);
    let ga = eye(p1 - m2) * g2 - &d1111 * d1111.transpose();
    let gb = eye(m1 - p2) * g2 - d1111.transpose() * &d1111;
    let gai = inv(ga.as_ref())?;
    let gbi = inv(gb.as_ref())?;
    let dh11 = -(&d1121 * d1111.transpose() * &gai * &d1112) - &d1122;
    let dh12 = match chol_lower(&(eye(m2) - &d1121 * &gbi * d1121.transpose())) {
        Ok(l) => l,
        Err(_) => return Ok(None),
    };
    let dh21 = match chol_lower(&(eye(p2) - d1112.transpose() * &gai * &d1112)) {
        Ok(l) => l.transpose().to_owned(),
        Err(_) => return Ok(None),
    };
    let zinv = eye(n) - &y * &x * (1.0 / g2);
    let zm = inv(zinv.as_ref())?;
    let bh2 = &zm * (&nz.b2 + &h12) * &dh12;
    let ch2 = -(&dh21 * (&nz.c2 + &f12));
    let dh12i = inv(dh12.as_ref())?;
    let dh21i = inv(dh21.as_ref())?;
    let bh1 = -(&zm * &h2) + &bh2 * &dh12i * &dh11;
    let ch1 = &f2 + &dh11 * &dh21i * &ch2;
    let ah = &nz.a + &b * &f + &bh1 * &dh21i * &ch2;
    let k = StateSpace::new(ah, bh1, ch1, dh11)?;
    Ok(Some((k, x, y)))
}

/// H2-optimal controller of the normalized plant (SB10HD algorithm).
pub(crate) fn h2_central(nz: &Normalized) -> Result<StateSpace> {
    let (_, m2, _, p2) = nz.dims();
    let x = stabilizing_care(
        &nz.a,
        &nz.b2,
        &(nz.c1.transpose() * &nz.c1),
        &eye(m2),
        &(nz.c1.transpose() * &nz.d12),
    )
    .ok_or_else(|| Error::Value("the X-Riccati equation has no stabilizing solution".into()))?;
    let y = stabilizing_care(
        &nz.a.transpose().to_owned(),
        &nz.c2.transpose().to_owned(),
        &(&nz.b1 * nz.b1.transpose()),
        &eye(p2),
        &(&nz.b1 * nz.d21.transpose()),
    )
    .ok_or_else(|| Error::Value("the Y-Riccati equation has no stabilizing solution".into()))?;
    let f = -(nz.b2.transpose() * &x + nz.d12.transpose() * &nz.c1);
    let l = -(&y * nz.c2.transpose() + &nz.b1 * nz.d21.transpose());
    let ak = &nz.a + &nz.b2 * &f + &l * &nz.c2;
    StateSpace::new(ak, -l, f, Mat::zeros(m2, p2))
}

/// Reciprocal 2-norm condition number (used for the `rcond` diagnostics).
pub(crate) fn rcond_of(m: &Mat<f64>) -> Result<f64> {
    rcond(m)
}
