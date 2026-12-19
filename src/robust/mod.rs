//! Robust control synthesis (`control/robust.py`): H2 and H-infinity
//! output-feedback synthesis and mixed-sensitivity plant augmentation.

mod synthesis;

use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{Mat, eigvals, eye};
use crate::lti::System;
use crate::statesp::StateSpace;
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
    /// `[rcond(TU), rcond(TY), rcond(I + X), rcond(I + Y)]` (see [`hinfsyn`]).
    pub rcond: [f64; 4],
}

/// Purpose: H2 optimal output-feedback controller synthesis (`h2syn`).
/// Rationale: SLICOT SB10HD is not in `rlicot`; this is the same algorithm (Doyle-Glover-Khargonekar-Francis 1989): normalize D12/D21 (SB10PD), solve the control and filter Riccati equations, form the observer-based optimal controller and undo the scalings and D22 loop.
/// Constraints: `D12` must have full column rank and `D21` full row rank; the stabilizing Riccati solutions must exist (else a `Value` error, python raises a slycot error).
/// Reference: Req: SRS-ROBUST-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/robust.py, h2syn
/// Reference: J. C. Doyle, K. Glover, P. P. Khargonekar, B. A. Francis, State-space solutions to standard H2 and H-infinity control problems, IEEE TAC 34(8):831-847, 1989
pub fn h2syn(p: &StateSpace, nmeas: usize, ncon: usize) -> Result<StateSpace> {
    let nz = normalize(p, nmeas, ncon)?;
    let k = h2_central(&nz)?;
    denormalize(k, &nz, p).map(|k| k.with_dt(crate::iosys::Timebase::default_dt()))
}

fn closed_loop(p: &StateSpace, k: &StateSpace, nmeas: usize, ncon: usize) -> Result<StateSpace> {
    p.lft(k, Some(ncon), Some(nmeas))
}

fn is_stable(s: &StateSpace) -> Result<bool> {
    Ok(eigvals(s.a.as_ref())?.iter().all(|e| e.re < 0.0))
}

fn try_gamma(
    nz: &Normalized,
    p: &StateSpace,
    nmeas: usize,
    ncon: usize,
    gamma: f64,
) -> Result<Option<(StateSpace, StateSpace, Mat<f64>, Mat<f64>)>> {
    match hinf_central(nz, gamma)? {
        Some((k, x, y)) => {
            let k = denormalize(k, nz, p)?;
            let cl = closed_loop(p, &k, nmeas, ncon)?;
            if is_stable(&cl)? {
                Ok(Some((k, cl, x, y)))
            } else {
                Ok(None)
            }
        }
        None => Ok(None),
    }
}

/// Purpose: H-infinity optimal output-feedback controller synthesis (`hinfsyn`).
/// Rationale: SLICOT SB10AD is not in `rlicot`; gamma is minimized by bisection (relative accuracy 1e-6) on the Glover-Doyle existence conditions (stabilizing X, Y >= 0, rho(XY) < gamma^2, feedthrough bound) and the central controller of the general (D11 != 0) formulas is returned with the closed loop `lft(P, K)`.
/// Assumptions: `rcond[2..4]` are the reciprocal 2-norm condition numbers of `I + X` and `I + Y` (SB10AD reports Riccati condition estimates there); `rcond[0..2]` are those of the D12/D21 scalings as in SB10AD.
/// Reference: Req: SRS-ROBUST-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/robust.py, hinfsyn
/// Reference: K. Glover, J. C. Doyle, State-space formulae for all stabilizing controllers that satisfy an H-infinity norm bound, Systems & Control Letters 11:167-172, 1988
/// Reference: K. Zhou, J. C. Doyle, K. Glover, Robust and Optimal Control, Prentice Hall, 1996, ch. 17
pub fn hinfsyn(p: &StateSpace, nmeas: usize, ncon: usize) -> Result<HinfsynResult> {
    let nz = normalize(p, nmeas, ncon)?;
    let lb0 = gamma_lower_bound(&nz)?;
    let mut lb = lb0;
    let mut ub = f64::max(1.0, 2.0 * lb);
    let mut best = loop {
        if let Some(sol) = try_gamma(&nz, p, nmeas, ncon, ub)? {
            break sol;
        }
        lb = ub;
        ub *= 2.0;
        if ub > 1e100 {
            return Err(Error::Value(
                "hinfsyn: no stabilizing controller found (gamma > 1e100)".into(),
            ));
        }
    };
    while ub - lb > GTOL * ub && ub > 1e-10 {
        let g = 0.5 * (lb + ub);
        match try_gamma(&nz, p, nmeas, ncon, g)? {
            Some(sol) => {
                best = sol;
                ub = g;
            }
            None => lb = g,
        }
    }
    let (k, cl, x, y) = best;
    let n = x.nrows();
    let rcond = [
        nz.rcond_tu,
        nz.rcond_ty,
        rcond_of(&(eye(n) + &x))?,
        rcond_of(&(eye(n) + &y))?,
    ];
    let dt = crate::iosys::Timebase::default_dt();
    Ok(HinfsynResult {
        k: k.with_dt(dt),
        cl: cl.with_dt(dt),
        gamma: ub,
        rcond,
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

