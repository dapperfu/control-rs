//! Functions for converting systems to canonical forms (port of `control/canonical.py`).

use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::{Mat, c64, eye, matrix_rank, poly_matrix, singular_values, solve};
use crate::lti::System;
use crate::statesp::StateSpace;
use faer::MatRef;
use rlicot::m::mb03::{Sort, mb03rd};

/// Controllability matrix `[B, AB, ..., A^(n-1) B]` (python `statefbk.ctrb`).
fn ctrb(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let (n, m) = (a.nrows(), b.ncols());
    let mut w = Mat::<f64>::zeros(n, n * m);
    let mut blk = b.to_owned();
    for k in 0..n {
        for i in 0..n {
            for j in 0..m {
                w[(i, k * m + j)] = blk[(i, j)];
            }
        }
        blk = a * &blk;
    }
    w
}

/// Observability matrix `[C; CA; ...; C A^(n-1)]` (python `statefbk.obsv`).
fn obsv(a: MatRef<'_, f64>, c: MatRef<'_, f64>) -> Mat<f64> {
    ctrb(a.transpose(), c.transpose()).transpose().to_owned()
}

/// `M / y` in the MATLAB sense: `y * inv(M)` computed as `solve(M^T, y^T)^T`.
fn rsolve(m: MatRef<'_, f64>, y: MatRef<'_, f64>) -> Result<Mat<f64>> {
    Ok(solve(m.transpose(), y.transpose())?.transpose().to_owned())
}

/// Purpose: Convert a system into a canonical form (`canonical_form`).
/// Rationale: Dispatches on the python form name to the specific conversion.
/// Reference: Req: SRS-CANONICAL-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/canonical.py, canonical_form
pub fn canonical_form(xsys: &StateSpace, form: &str) -> Result<(StateSpace, Mat<f64>)> {
    match form {
        "reachable" => reachable_form(xsys),
        "observable" => observable_form(xsys),
        "modal" => modal_form(&System::Ss(xsys.clone()), None, false),
        _ => Err(Error::NotImplemented(format!(
            "Canonical form '{form}' not yet implemented"
        ))),
    }
}

/// Purpose: Convert a SISO system into reachable canonical form (`reachable_form`).
/// Rationale: Companion matrix of the characteristic polynomial and `Tzx = Wrz inv(Wrx)` from the two controllability matrices, as python.
/// Reference: Req: SRS-CANONICAL-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/canonical.py, reachable_form
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021, Sec. 7.1
pub fn reachable_form(xsys: &StateSpace) -> Result<(StateSpace, Mat<f64>)> {
    if !xsys.issiso() {
        return Err(Error::NotImplemented(
            "Canonical forms for MIMO systems not yet supported".into(),
        ));
    }
    let n = xsys.nstates();
    let mut zsys = xsys.clone();
    zsys.b = Mat::zeros(n, 1);
    if n > 0 {
        zsys.b[(0, 0)] = 1.0;
    }
    let apoly = poly_matrix(xsys.a.as_ref())?;
    zsys.a = Mat::zeros(n, n);
    for i in 0..n {
        zsys.a[(0, i)] = -apoly[i + 1] / apoly[0];
        if i + 1 < n {
            zsys.a[(i + 1, i)] = 1.0;
        }
    }
    let wrx = ctrb(xsys.a.as_ref(), xsys.b.as_ref());
    let wrz = ctrb(zsys.a.as_ref(), zsys.b.as_ref());
    if matrix_rank(wrx.as_ref(), None)? != n {
        return Err(Error::Value(
            "System not controllable to working precision.".into(),
        ));
    }
    let tzx = rsolve(wrx.as_ref(), wrz.as_ref())?;
    if matrix_rank(tzx.as_ref(), None)? != n {
        return Err(Error::Value(
            "Transformation matrix singular to working precision.".into(),
        ));
    }
    zsys.c = rsolve(tzx.as_ref(), xsys.c.as_ref())?;
    Ok((zsys, tzx))
}

/// Purpose: Convert a SISO system into observable canonical form (`observable_form`).
/// Rationale: Companion matrix in observable form and `Tzx = inv(Wrz) Wrx` from the observability matrices, as python.
/// Reference: Req: SRS-CANONICAL-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/canonical.py, observable_form
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021, Sec. 8.2
pub fn observable_form(xsys: &StateSpace) -> Result<(StateSpace, Mat<f64>)> {
    if !xsys.issiso() {
        return Err(Error::NotImplemented(
            "Canonical forms for MIMO systems not yet supported".into(),
        ));
    }
    let n = xsys.nstates();
    let mut zsys = xsys.clone();
    zsys.c = Mat::zeros(1, n);
    if n > 0 {
        zsys.c[(0, 0)] = 1.0;
    }
    let apoly = poly_matrix(xsys.a.as_ref())?;
    zsys.a = Mat::zeros(n, n);
    for i in 0..n {
        zsys.a[(i, 0)] = -apoly[i + 1] / apoly[0];
        if i + 1 < n {
            zsys.a[(i, i + 1)] = 1.0;
        }
    }
    let wrx = obsv(xsys.a.as_ref(), xsys.c.as_ref());
    let wrz = obsv(zsys.a.as_ref(), zsys.c.as_ref());
    let tzx = solve(wrz.as_ref(), wrx.as_ref())?;
    if matrix_rank(tzx.as_ref(), None)? != n {
        return Err(Error::Value(
            "Transformation matrix singular to working precision.".into(),
        ));
    }
    zsys.b = &tzx * &xsys.b;
    Ok((zsys, tzx))
}

/// Purpose: Change coordinates of a state-space system (`similarity_transform`).
/// Rationale: `z = T x` (or `x = T z` when `inverse`) with optional time scaling, using linear solves instead of explicit inverses, as python.
/// Reference: Req: SRS-CANONICAL-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/canonical.py, similarity_transform
///
/// python defaults: `timescale = 1.0`, `inverse = false`.
pub fn similarity_transform(
    xsys: &StateSpace,
    t: &Mat<f64>,
    timescale: f64,
    inverse: bool,
) -> Result<StateSpace> {
    let mut z = xsys.clone();
    if !inverse {
        z.a = rsolve(t.as_ref(), (t * &xsys.a).as_ref())? * (1.0 / timescale);
        z.b = (t * &xsys.b) * (1.0 / timescale);
        z.c = rsolve(t.as_ref(), xsys.c.as_ref())?;
    } else {
        z.a = solve(t.as_ref(), xsys.a.as_ref())? * t * (1.0 / timescale);
        z.b = solve(t.as_ref(), xsys.b.as_ref())? * (1.0 / timescale);
        z.c = &xsys.c * t;
    }
    Ok(z)
}

const IM_ZERO_TOL: f64 = 1.4901161193847656e-8; // eps ** 0.5
const PMAX_SEARCH_TOL: f64 = 1.001;

/// One `mb03rd` result: block-diagonal A, transformation, block sizes, eigenvalues.
type Mb03 = (Mat<f64>, Mat<f64>, Vec<usize>, Vec<c64>);

fn run_mb03rd(aschur: &Mat<f64>, tschur: &Mat<f64>, pmax: f64) -> Result<Mb03> {
    let (mut a, mut x) = (aschur.clone(), tschur.clone());
    let r = mb03rd(Sort::None, pmax, 0.0, a.as_mut(), Some(x.as_mut()))?;
    let ev = r.wr.iter().zip(&r.wi).map(|(&re, &im)| c64::new(re, im)).collect();
    Ok((a, x, r.blsize, ev))
}

fn cond(a: &Mat<f64>) -> Result<f64> {
    let s = singular_values(a.as_ref())?;
    let mx = s.iter().cloned().fold(0.0, f64::max);
    let mn = s.iter().cloned().fold(f64::INFINITY, f64::min);
    Ok(mx / mn)
}

/// Purpose: Whether a block diagonal decomposition is defective (`_bdschur_defective`).
/// Rationale: Blocks larger than 2, or 2x2 blocks with (nearly) real eigenvalues, are defective, as python.
/// Reference: Req: SRS-CANONICAL-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/canonical.py, _bdschur_defective
fn bdschur_defective(blksizes: &[usize], eigvals: &[c64]) -> bool {
    if blksizes.iter().any(|&b| b > 2) {
        return true;
    }
    let mut i0 = 0;
    for &b in blksizes {
        if b == 2 {
            let e = eigvals[i0];
            if e.im.abs() < IM_ZERO_TOL * e.re.abs() {
                return true;
            }
        }
        i0 += b;
    }
    false
}

/// Purpose: Find the block diagonalization with the smallest blocks whose transformation has condition number below `condmax` (`_bdschur_condmax_search`).
/// Rationale: Same doubling then geometric bisection over MB03RD's `pmax`, as python.
/// Reference: Req: SRS-CANONICAL-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/canonical.py, _bdschur_condmax_search
fn bdschur_condmax_search(aschur: &Mat<f64>, tschur: &Mat<f64>, condmax: f64) -> Result<Mb03> {
    let mut pmaxlower = condmax.sqrt();
    let first = run_mb03rd(aschur, tschur, pmaxlower)?;
    let mut reslower = if cond(&first.1)? <= condmax {
        first
    } else {
        pmaxlower = 1.0;
        let r = run_mb03rd(aschur, tschur, pmaxlower)?;
        let c = cond(&r.1)?;
        if c > condmax {
            return Err(Error::Value(format!(
                "minimum cond={c} > condmax={condmax}; try increasing condmax"
            )));
        }
        r
    };
    let mut pmax = pmaxlower;
    let mut pmaxupper = None;
    for _ in 0..50 {
        let r = run_mb03rd(aschur, tschur, pmax)?;
        if cond(&r.1)? < condmax {
            pmaxlower = pmax;
            if !bdschur_defective(&r.2, &r.3) {
                return Ok(r);
            }
            reslower = r;
            pmax *= 2.0;
        } else {
            pmaxupper = Some(pmax);
            break;
        }
    }
    let Some(mut pmaxupper) = pmaxupper else {
        return Ok(reslower);
    };
    for _ in 0..50 {
        let pmax = (pmaxlower * pmaxupper).sqrt();
        let r = run_mb03rd(aschur, tschur, pmax)?;
        if cond(&r.1)? < condmax {
            if !bdschur_defective(&r.2, &r.3) {
                return Ok(r);
            }
            pmaxlower = pmax;
            reslower = r;
        } else {
            pmaxupper = pmax;
        }
        if pmaxupper / pmaxlower < PMAX_SEARCH_TOL {
            return Ok(reslower);
        }
    }
    Err(Error::Value(format!(
        "bisection failed to converge; pmaxlower={pmaxlower}, pmaxupper={pmaxupper}"
    )))
}

/// Purpose: Block-diagonal Schur decomposition (`bdschur`).
/// Rationale: Real Schur form by LAPACK DGEES then SLICOT MB03RD block diagonalization with the python `condmax` search, the same routines python reaches through scipy and slycot.
/// Reference: Req: SRS-CANONICAL-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/canonical.py, bdschur
/// Reference: C. Bavely, G. W. Stewart, An algorithm for computing reducing subspaces by block diagonalization, SIAM J. Numer. Anal. 16(2), 1979
///
/// `condmax` defaults to `1/sqrt(eps)`; `sort` is `None`, `Some("continuous")`
/// or `Some("discrete")`. Returns `(amodal, tmodal, blksizes)` with
/// `amodal = inv(tmodal) a tmodal`.
pub fn bdschur(
    a: &Mat<f64>,
    condmax: Option<f64>,
    sort: Option<&str>,
) -> Result<(Mat<f64>, Mat<f64>, Vec<usize>)> {
    let condmax = condmax.unwrap_or(1.0 / f64::EPSILON.sqrt());
    if !(condmax >= 1.0) {
        return Err(Error::Value(format!(
            "condmax=\"{condmax}\" must be a scalar >= 1.0"
        )));
    }
    if let Some(s) = sort {
        if s != "continuous" && s != "discrete" {
            return Err(Error::Value(format!("unknown sort value \"{s}\"")));
        }
    }
    if a.nrows() == 0 || a.ncols() == 0 {
        return Ok((a.clone(), Mat::zeros(a.ncols(), a.nrows()), vec![]));
    }
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::Value("a must be square".into()));
    }
    let mut aschur = a.clone();
    let mut tschur = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    rlicot::la::dgees::dgees(aschur.as_mut(), tschur.as_mut(), &mut wr, &mut wi)?;
    let (mut amodal, mut tmodal, mut blksizes, eigvals) =
        bdschur_condmax_search(&aschur, &tschur, condmax)?;
    if let Some(s) = sort {
        let mut idxs = Vec::with_capacity(blksizes.len());
        let mut i0 = 0;
        for &b in &blksizes {
            idxs.push(i0);
            i0 += b;
        }
        let ev: Vec<c64> = idxs
            .iter()
            .map(|&i| {
                let e = c64::new(eigvals[i].re, eigvals[i].im.abs());
                if s == "discrete" { e.ln() } else { e }
            })
            .collect();
        let mut order: Vec<usize> = (0..ev.len()).collect();
        order.sort_by(|&x, &y| {
            (ev[x].re, ev[x].im)
                .partial_cmp(&(ev[y].re, ev[y].im))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        order.reverse();
        let perm: Vec<usize> = order
            .iter()
            .flat_map(|&k| idxs[k]..idxs[k] + blksizes[k])
            .collect();
        tmodal = Mat::from_fn(n, n, |i, j| tmodal[(i, perm[j])]);
        amodal = Mat::from_fn(n, n, |i, j| amodal[(perm[i], perm[j])]);
        blksizes = order.iter().map(|&k| blksizes[k]).collect();
    }
    Ok((amodal, tmodal, blksizes))
}

/// Purpose: Convert a system into modal canonical form (`modal_form`).
/// Rationale: [`bdschur`] of `A` followed by [`similarity_transform`] with `inverse = true`, as python.
/// Reference: Req: SRS-CANONICAL-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/canonical.py, modal_form
///
/// With `sort`, blocks are ordered by decreasing real part (continuous
/// time) or magnitude (discrete time).
pub fn modal_form(
    xsys: &System,
    condmax: Option<f64>,
    sort: bool,
) -> Result<(StateSpace, Mat<f64>)> {
    let bd_sort = if sort {
        let discrete = matches!(
            xsys.dt(),
            Timebase::Discrete(_) | Timebase::DiscreteUnspecified
        );
        Some(if discrete { "discrete" } else { "continuous" })
    } else {
        None
    };
    let xsys = xsys.to_ss()?;
    let (_, tmodal, _) = bdschur(&xsys.a, condmax, bd_sort)?;
    let tmodal = if tmodal.nrows() == 0 { eye(0) } else { tmodal };
    Ok((similarity_transform(&xsys, &tmodal, 1.0, true)?, tmodal))
}
