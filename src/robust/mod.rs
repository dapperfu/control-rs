//! Robust control synthesis (`control/robust.py`): H2 and H-infinity
//! output-feedback synthesis and mixed-sensitivity plant augmentation.

mod synthesis;

use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{Mat, MatRef, eye, singular_values};
use crate::lti::System;
use crate::statesp::StateSpace;
use rlicot::s::sb10::{Sb10adJob, sb10ad, sb10hd};
use synthesis::{GTOL, Normalized, denormalize, gamma_lower_bound, h2_central, hinf_central, normalize, rcond_of};

/// Result of [`hinfsyn`]: controller, closed loop, achieved gamma and the
/// reciprocal condition numbers `rcond` (python's 4-tuple).
#[derive(Debug, Clone)]
pub struct HinfsynResult {
    /// Controller `K` (inputs: measurements, outputs: controls).
    pub k: StateSpace,
    /// Closed-loop system from the exogenous inputs to the errors.
    pub cl: StateSpace,
    /// Achieved H-infinity level.
    pub gamma: f64,
    /// SB10AD's RCOND: control and measurement transformations, X- and Y-Riccati equations.
    pub rcond: [f64; 4],
}

/// Purpose: H2 optimal output-feedback controller synthesis (`h2syn`).
/// Rationale: SLICOT SB10HD through `rlicot`, with the same arguments as python's slycot call (`tol = 0`, the routine default).
/// Constraints: `D12` must have full column rank and `D21` full row rank; the stabilizing Riccati solutions must exist (else a `Slycot` error, as python raises a slycot error).
/// Reference: Req: SRS-ROBUST-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: Plan TODO Phase 1, plans/20261219_234622_use-rlicot-sb10-and-tb04ad.md
/// Reference: python-control/control/robust.py, h2syn
/// Reference: SLICOT SB10HD
pub fn h2syn(p: &StateSpace, nmeas: usize, ncon: usize) -> Result<StateSpace> {
    let r = sb10hd(ncon, nmeas, p.a.as_ref(), p.b.as_ref(), p.c.as_ref(), p.d.as_ref(), 0.0)?;
    StateSpace::new(r.ak, r.bk, r.ck, r.dk)
}

/// Purpose: Reject plants whose D12 lacks full column rank or D21 full row rank.
/// Rationale: SB10PD tests `sigma_min / sigma_max <= tol`, which is `NaN` (and passes) for a zero block; SB10AD then finds no stabilizing gamma and its scan from `gamma = 1e100` never terminates (python with slycot hangs the same way).
/// Reference: Plan TODO Phase 2, plans/20261219_234622_use-rlicot-sb10-and-tb04ad.md
/// Reference: SLICOT SB10PD
fn check_feedthrough_rank(p: &StateSpace, nmeas: usize, ncon: usize) -> Result<()> {
    let (np, m) = (p.d.nrows(), p.d.ncols());
    if ncon > m || nmeas > np {
        return Err(Error::Value("hinfsyn: ncon or nmeas exceeds the plant dimensions".into()));
    }
    let (np1, m1) = (np - nmeas, m - ncon);
    let full_rank = |blk: MatRef<'_, f64>| -> Result<bool> {
        let s = singular_values(blk)?;
        let k = blk.nrows().min(blk.ncols());
        Ok(k == 0 || (s[0] > 0.0 && s[k - 1] > f64::EPSILON.sqrt() * s[0]))
    };
    if !full_rank(p.d.submatrix(0, m1, np1, ncon))? {
        return Err(Error::Value("hinfsyn: D12 does not have full column rank".into()));
    }
    if !full_rank(p.d.submatrix(np1, 0, nmeas, m1))? {
        return Err(Error::Value("hinfsyn: D21 does not have full row rank".into()));
    }
    Ok(())
}

/// Purpose: H-infinity optimal output-feedback controller synthesis (`hinfsyn`).
/// Rationale: SLICOT SB10AD through `rlicot` with python's slycot arguments: initial `gamma = 1e100`, `job = 3` (bisection then scan), `gtol = actol = 0` (routine defaults). The closed loop is SB10AD's `[AC BC; CC DC]`.
/// Constraints: SB10AD errors (rank conditions, Riccati failure, no stabilizing controller) are returned as `Slycot` errors, as python raises a slycot error.
/// Reference: Req: SRS-ROBUST-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: Plan TODO Phase 2, plans/20261219_234622_use-rlicot-sb10-and-tb04ad.md
/// Reference: python-control/control/robust.py, hinfsyn
/// Reference: SLICOT SB10AD
pub fn hinfsyn(p: &StateSpace, nmeas: usize, ncon: usize) -> Result<HinfsynResult> {
    check_feedthrough_rank(p, nmeas, ncon)?;
    let r = sb10ad(
        Sb10adJob::Combined,
        ncon,
        nmeas,
        1e100,
        p.a.as_ref(),
        p.b.as_ref(),
        p.c.as_ref(),
        p.d.as_ref(),
        0.0,
        0.0,
    )?;
    Ok(HinfsynResult {
        k: StateSpace::new(r.ak, r.bk, r.ck, r.dk)?,
        cl: StateSpace::new(r.ac, r.bc, r.cc, r.dc)?,
        gamma: r.gamma,
        rcond: r.rcond,
    })
}

fn size_as_needed(w: Option<&System>, wname: &str, n: usize) -> Result<StateSpace> {
    match w {
        Some(w) => {
            let w = w.to_ss()?;
            if w.ninputs() == 1 && w.noutputs() == 1 {
                let mut out = w.clone();
                for _ in 1..n {
                    out = out.append(&w)?;
                }
                Ok(out)
            } else if w.ninputs() != n {
                Err(Error::Value(format!(
                    "{wname}: weighting function has {} inputs, expected {n}",
                    w.ninputs()
                )))
            } else {
                Ok(w)
            }
        }
        None => StateSpace::static_gain(Mat::zeros(0, 0), None),
    }
}

/// Purpose: Augment a plant with mixed-sensitivity weights (`augw`).
/// Rationale: Same `append` + `connect` construction as python, so the state ordering of the result matches: states of w1, w2, w3, then g.
/// Reference: Req: SRS-ROBUST-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/robust.py, augw
pub fn augw(
    g: &System,
    w1: Option<&System>,
    w2: Option<&System>,
    w3: Option<&System>,
) -> Result<StateSpace> {
    if w1.is_none() && w2.is_none() && w3.is_none() {
        return Err(Error::Value(
            "At least one weighting must not be None".into(),
        ));
    }
    let g = g.to_ss()?;
    let (ny, nu) = (g.noutputs(), g.ninputs());
    let w1 = size_as_needed(w1, "w1", ny)?;
    let w2 = size_as_needed(w2, "w2", nu)?;
    let w3 = size_as_needed(w3, "w3", ny)?;
    let ie = StateSpace::static_gain(eye(ny), None)?;
    let iu = StateSpace::static_gain(eye(nu), None)?;
    let sysall = w1
        .append(&w2)?
        .append(&w3)?
        .append(&ie)?
        .append(&g)?
        .append(&iu)?;
    let (niw1, niw2, niw3) = (w1.ninputs(), w2.ninputs(), w3.ninputs());
    let (now1, now2, now3) = (w1.noutputs() as i64, w2.noutputs() as i64, w3.noutputs() as i64);
    let (nyi, nui) = (ny as i64, nu as i64);
    let base = 1 + now1 + now2 + now3;
    let nq = niw1 + niw2 + niw3 + ny + nu;
    let mut q = vec![vec![0i64; 2]; nq];
    for (i, row) in q.iter_mut().enumerate() {
        row[0] = i as i64 + 1;
    }
    for k in 0..niw1 {
        q[k][1] = base + k as i64;
    }
    for k in 0..niw2 {
        q[niw1 + k][1] = base + 2 * nyi + k as i64;
    }
    for k in 0..niw3 {
        q[niw1 + niw2 + k][1] = base + nyi + k as i64;
    }
    for k in 0..ny {
        q[niw1 + niw2 + niw3 + k][1] = -(base + nyi + k as i64);
    }
    for k in 0..nu {
        q[niw1 + niw2 + niw3 + ny + k][1] = base + 2 * nyi + k as i64;
    }
    let mut ii: Vec<i64> = (base..base + nyi).collect();
    ii.extend(base + nyi + nui..base + nyi + 2 * nui);
    let oi: Vec<i64> = (1..base + nyi).collect();
    crate::bdalg::connect(&sysall, &q, &ii, &oi)
}

/// Purpose: Mixed-sensitivity H-infinity synthesis (`mixsyn`).
/// Rationale: As python: `augw` then `hinfsyn` with `nmeas = g.noutputs`, `ncon = g.ninputs`; `info = (gamma, rcond)`.
/// Reference: Req: SRS-ROBUST-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/robust.py, mixsyn
/// Reference: S. Skogestad, I. Postlethwaite, Multivariable Feedback Control, 2nd ed., Wiley, 2005, sec. 3.8
pub fn mixsyn(
    g: &System,
    w1: Option<&System>,
    w2: Option<&System>,
    w3: Option<&System>,
) -> Result<(StateSpace, StateSpace, (f64, [f64; 4]))> {
    let gs = g.to_ss()?;
    let p = augw(g, w1, w2, w3)?;
    let r = hinfsyn(&p, gs.noutputs(), gs.ninputs())?;
    Ok((r.k, r.cl, (r.gamma, r.rcond)))
}

