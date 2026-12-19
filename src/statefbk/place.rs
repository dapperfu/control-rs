//! Pole placement: `place`, `place_varga`, `place_acker`.

use rlicot::s::sb01::sb01bd;
use rlicot::types::Dico;

use super::{check_b, check_square, ctrb};
use crate::error::{Error, Result};
use crate::linalg::{Mat, MatRef, c64, eigvals, matrix_rank, poly_c, solve};

/// Arrange poles for SB01BD: complex pairs adjacent (positive imaginary part
/// first), checking that every complex pole has its conjugate.
fn split_poles(p: &[c64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let scale = p.iter().map(|z| z.norm()).fold(1.0, f64::max);
    let tol = 1e-12 * scale;
    let mut used = vec![false; p.len()];
    let (mut wr, mut wi) = (vec![], vec![]);
    for i in 0..p.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        if p[i].im.abs() <= tol {
            wr.push(p[i].re);
            wi.push(0.0);
            continue;
        }
        let j = (0..p.len())
            .find(|&j| !used[j] && (p[j] - p[i].conj()).norm() <= tol)
            .ok_or_else(|| {
                Error::Value("Complex poles must come with their conjugates".into())
            })?;
        used[j] = true;
        let (re, im) = (p[i].re, p[i].im.abs());
        wr.extend([re, re]);
        wi.extend([im, -im]);
    }
    Ok((wr, wi))
}

/// Run SB01BD and check that `nap` eigenvalues were assigned.
fn sb01(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    p: &[c64],
    dico: Dico,
    alpha: f64,
) -> Result<(Mat<f64>, usize)> {
    let (mut wr, mut wi) = split_poles(p)?;
    let mut aw = a.to_owned();
    let r = sb01bd(dico, alpha, aw.as_mut(), b, &mut wr, &mut wi, 0.0)?;
    Ok((-r.f, r.nap))
}

/// Purpose: Pole placement by state feedback, `A - B K` with the given eigenvalues (`place`).
/// Rationale: python calls scipy `place_poles(method='YT')`; this port validates the poles with scipy's rules (count, conjugate pairs, multiplicity <= rank B) and computes the gain with SLICOT SB01BD (Varga's Schur method), assigning every eigenvalue.
/// Assumptions: for multi-input systems the gain is not unique, so `K` can differ from scipy's YT gain while placing the same poles.
/// Reference: Req: SRS-STATEFBK-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, place
/// Reference: A. Varga, A Schur method for pole assignment, IEEE TAC 26(2):517-519, 1981
pub fn place(a: MatRef<'_, f64>, b: MatRef<'_, f64>, p: &[c64]) -> Result<Mat<f64>> {
    let n = check_square(a)?;
    check_b(b, n)?;
    if p.len() > n {
        return Err(Error::Value(format!(
            "maximum number of poles is {n} but you asked for {}",
            p.len()
        )));
    }
    if p.len() < n {
        return Err(Error::Value(format!(
            "number of poles is {} but you should provide {n}",
            p.len()
        )));
    }
    let rank_b = matrix_rank(b, None)?;
    for z in p {
        let mult = p.iter().filter(|w| (*w - z).norm() <= 1e-12 * (1.0 + z.norm())).count();
        if mult > rank_b {
            return Err(Error::Value(
                "at least one of the requested pole is repeated more than rank(B) times".into(),
            ));
        }
    }
    let min_re = eigvals(a)?.iter().map(|e| e.re).fold(f64::INFINITY, f64::min);
    let alpha = if min_re.is_finite() { min_re - 1.0 - min_re.abs() } else { 0.0 };
    let (k, nap) = sb01(a, b, p, Dico::Continuous, alpha)?;
    if nap < n {
        return Err(Error::Value(
            "System not reachable; pole placement invalid".into(),
        ));
    }
    Ok(k)
}

/// Purpose: Pole placement with Varga's method (`place_varga`).
/// Rationale: SLICOT SB01BD as python's slycot call; eigenvalues of `A` left of `alpha` (continuous) or inside radius `alpha` (discrete) are kept, the rest replaced by `p`.
/// Reference: Req: SRS-STATEFBK-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, place_varga
/// Reference: A. Varga, A Schur method for pole assignment, IEEE TAC 26(2):517-519, 1981
pub fn place_varga(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    p: &[c64],
    dtime: bool,
    alpha: Option<f64>,
) -> Result<Mat<f64>> {
    let n = check_square(a)?;
    check_b(b, n)?;
    let alpha = match alpha {
        None if dtime => 0.0,
        None => {
            let min_re = eigvals(a)?.iter().map(|e| e.re).fold(f64::INFINITY, f64::min);
            -2.0 * min_re.abs()
        }
        Some(al) if dtime && al < 0.0 => {
            return Err(Error::Value(
                "Discrete time systems require alpha > 0".into(),
            ));
        }
        Some(al) => al,
    };
    let dico = if dtime { Dico::Discrete } else { Dico::Continuous };
    Ok(sb01(a, b, p, dico, alpha)?.0)
}

/// Purpose: Pole placement by Ackermann's formula (`place_acker`).
/// Rationale: Same construction as python: `K = last row of ctrb^-1 * phi(A)` with `phi` the desired characteristic polynomial.
/// Constraints: single-input only; a non-square controllability matrix is a `LinAlg` error as numpy's `solve`.
/// Reference: Req: SRS-STATEFBK-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, place_acker
pub fn place_acker(a: MatRef<'_, f64>, b: MatRef<'_, f64>, poles: &[c64]) -> Result<Mat<f64>> {
    let n = check_square(a)?;
    if b.nrows() != n {
        return Err(Error::Dimension(format!(
            "B has the wrong number of rows; expected {n}, got {}",
            b.nrows()
        )));
    }
    let ct = ctrb(a, b, None)?;
    if matrix_rank(ct.as_ref(), None)? != n {
        return Err(Error::Value(
            "System not reachable; pole placement invalid".into(),
        ));
    }
    let p: Vec<f64> = poly_c(poles).iter().map(|c| c.re).collect();
    let np = p.len();
    let mut pmat = Mat::<f64>::identity(n, n) * p[np - 1];
    let mut apow = Mat::<f64>::identity(n, n);
    for i in 1..np {
        apow = &apow * a;
        pmat += &apow * p[np - i - 1];
    }
    if ct.nrows() != ct.ncols() {
        return Err(Error::LinAlg(
            "Last 2 dimensions of the array must be square".into(),
        ));
    }
    let k = solve(ct.as_ref(), pmat.as_ref())?;
    Ok(Mat::from_fn(1, n, |_, j| k[(n - 1, j)]))
}

/// Purpose: Alias of [`place_acker`] (`acker`).
/// Rationale: python binds `acker = place_acker`.
/// Reference: Req: SRS-STATEFBK-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, acker
pub fn acker(a: MatRef<'_, f64>, b: MatRef<'_, f64>, poles: &[c64]) -> Result<Mat<f64>> {
    place_acker(a, b, poles)
}
