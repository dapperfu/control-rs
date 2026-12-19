//! Passivity analysis (`control/passivity.py`): passivity test and
//! input-feedforward / output-feedback passivity indices.
//!
//! python solves the dissipativity LMI
//! `[A'P + PA - C'QC, PB - C'S - C'QD; *, -(D'QD + D'S + S'D + R)] <= 0`,
//! `P >= 0`, with `Q = -rho I`, `R = -nu I`, `S = (1 + rho nu)/2 I`, using
//! cvxopt. By the KYP lemma this is the frequency-domain condition
//! `Phi(w) = -rho G*G + S (G + G*) - nu I >= 0` on the stability boundary,
//! which is evaluated here directly (grid search plus golden-section
//! refinement of every local minimum) instead of an SDP solver.

use faer::Side;

use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{CMat, c64, logspace, linspace};
use crate::lti::{Lti, System};
use crate::statesp::StateSpace;

/// Solution of [`solve_passivity_LMI`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassivityLmiSolution {
    /// Optimal index (`sol[-1]` in python) when `rho` or `nu` was `None`;
    /// `None` for a pure feasibility problem.
    pub index: Option<f64>,
}

/// Feasibility tolerance on the minimum eigenvalue of `Phi(w)`, relative to
/// `1 + ||G(w)||^2`.
const FEAS_TOL: f64 = 1e-9;
const NGRID: usize = 4000;

fn herm_min_eig(m: &CMat) -> f64 {
    let n = m.nrows();
    if n == 1 {
        return m[(0, 0)].re;
    }
    let h = CMat::from_fn(n, n, |i, j| (m[(i, j)] + m[(j, i)].conj()) * 0.5);
    h.self_adjoint_eigenvalues(Side::Lower)
        .ok()
        .and_then(|v| v.first().copied())
        .unwrap_or(f64::NAN)
}

/// Frequency points: `(s, w)` with `s` the Laplace/z variable.
struct Response<'a> {
    sys: &'a StateSpace,
    discrete: bool,
}

impl Response<'_> {
    /// Frequency response at parameter `w` (rad/s, or rad/sample in
    /// discrete time); `w = inf` gives `D` in continuous time.
    fn at(&self, w: f64) -> Option<CMat> {
        if !self.discrete && w.is_infinite() {
            let d = &self.sys.d;
            return Some(CMat::from_fn(d.nrows(), d.ncols(), |i, j| c64::new(d[(i, j)], 0.0)));
        }
        let s = if self.discrete {
            c64::new(0.0, w).exp()
        } else {
            c64::new(0.0, w)
        };
        let g = self.sys.eval_at(s).ok()?;
        let finite = (0..g.nrows()).all(|i| (0..g.ncols()).all(|j| g[(i, j)].re.is_finite() && g[(i, j)].im.is_finite()));
        finite.then_some(g)
    }
}

fn gram_parts(g: &CMat) -> (CMat, CMat) {
    let m = g.ncols();
    let he = CMat::from_fn(m, m, |i, j| (g[(i, j)] + g[(j, i)].conj()) * 0.5);
    let gg = CMat::from_fn(m, m, |i, j| {
        (0..g.nrows()).map(|k| g[(k, i)].conj() * g[(k, j)]).sum::<c64>()
    });
    (he, gg)
}

fn norm2sq(g: &CMat) -> f64 {
    (0..g.nrows())
        .flat_map(|i| (0..g.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| g[(i, j)].norm_sqr())
        .sum()
}

/// Largest `rho` with `A - rho B >= 0` (B Hermitian PSD).
fn max_rho(a: &CMat, b: &CMat) -> f64 {
    let m = a.nrows();
    if m == 1 {
        let (a, b) = (a[(0, 0)].re, b[(0, 0)].re);
        return if b > 1e-300 {
            a / b
        } else if a >= 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    let e = match b.self_adjoint_eigen(Side::Lower) {
        Ok(e) => e,
        Err(_) => return f64::NAN,
    };
    let (u, s) = (e.U(), e.S());
    let scale = (0..m).map(|k| s[k].re.abs()).fold(0.0, f64::max).max(1e-300);
    let w = CMat::from_fn(m, m, |i, j| u[(i, j)] / s[j].re.max(1e-14 * scale).sqrt());
    let wh = CMat::from_fn(m, m, |i, j| w[(j, i)].conj());
    herm_min_eig(&(&wh * a * &w))
}

/// Minimum over frequency of `f(w)` (`NaN`/non-finite samples skipped).
fn minimize_over_frequency(sys: &StateSpace, f: &dyn Fn(&CMat) -> f64) -> Result<f64> {
    let discrete = sys.isdtime(true);
    let resp = Response { sys, discrete };
    let eval = |w: f64| -> f64 { resp.at(w).map(|g| f(&g)).filter(|v| !v.is_nan()).unwrap_or(f64::INFINITY) };
    let (grid, logscale): (Vec<f64>, bool) = if discrete {
        (linspace(0.0, std::f64::consts::PI, NGRID), false)
    } else {
        let mags: Vec<f64> = sys.poles()?.iter().map(|p| p.norm()).collect();
        let mags: Vec<f64> = mags.into_iter().filter(|m| *m > 1e-12 && m.is_finite()).collect();
        let lo = mags.iter().copied().fold(1.0, f64::min);
        let hi = mags.iter().copied().fold(1.0, f64::max);
        let (a, b) = ((lo.log10() - 3.0).floor(), (hi.log10() + 3.0).ceil());
        let mut g = vec![0.0];
        g.extend(logspace(a, b, NGRID));
        g.push(f64::INFINITY);
        (g, true)
    };
    let vals: Vec<f64> = grid.iter().map(|&w| eval(w)).collect();
    let mut best = vals.iter().copied().fold(f64::INFINITY, f64::min);
    for k in 1..grid.len() - 1 {
        if !(vals[k] <= vals[k - 1] && vals[k] <= vals[k + 1]) || !grid[k + 1].is_finite() {
            continue;
        }
        // golden section on [w_{k-1}, w_{k+1}] (in log w for continuous time)
        let (tr, inv): (Box<dyn Fn(f64) -> f64>, Box<dyn Fn(f64) -> f64>) = if logscale && grid[k - 1] > 0.0 {
            (Box::new(|w: f64| w.ln()), Box::new(|x: f64| x.exp()))
        } else {
            (Box::new(|w| w), Box::new(|x| x))
        };
        let (mut a, mut b) = (tr(grid[k - 1]), tr(grid[k + 1]));
        let gr = (5f64.sqrt() - 1.0) / 2.0;
        let mut c = b - gr * (b - a);
        let mut d = a + gr * (b - a);
        let (mut fc, mut fd) = (eval(inv(c)), eval(inv(d)));
        for _ in 0..200 {
            if (b - a).abs() <= 1e-15 * (1.0 + a.abs()) {
                break;
            }
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - gr * (b - a);
                fc = eval(inv(c));
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + gr * (b - a);
                fd = eval(inv(d));
            }
        }
        best = best.min(fc).min(fd);
    }
    Ok(best)
}

fn to_square_ss(sys: &System) -> Result<StateSpace> {
    let s = sys.to_ss()?;
    if s.ninputs() != s.noutputs() {
        return Err(Error::Dimension(
            "The number of system inputs must be the same as the number of system outputs.".into(),
        ));
    }
    Ok(s)
}

fn unstable(s: &StateSpace) -> Result<bool> {
    let m = s.minreal(1e-9).unwrap_or_else(|_| s.clone());
    let discrete = s.isdtime(true);
    Ok(m.poles()?
        .iter()
        .any(|p| if discrete { p.norm() > 1.0 + 1e-9 } else { p.re > 1e-9 }))
}

/// Purpose: Solve the passivity LMI: feasibility for given `rho`, `nu`, or the optimal index when one of them is `None` (`solve_passivity_LMI`).
/// Rationale: The KYP lemma turns python's cvxopt SDP into the frequency-domain inequality `Phi(w) >= 0` (see module docs), evaluated exactly on the stability boundary; returns `None` when infeasible (python's `None` solution).
/// Assumptions: the storage matrix `P` is not returned (only the index, python's `sol[-1]`); for feasibility problems a system with unstable minimal poles is infeasible (no `P >= 0` exists).
/// Reference: Req: SRS-PASSIVITY-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/passivity.py, solve_passivity_LMI
/// Reference: S. Boyd, L. El Ghaoui, E. Feron, V. Balakrishnan, Linear Matrix Inequalities in System and Control Theory, SIAM, 1994, sec. 2.7
#[allow(non_snake_case)]
pub fn solve_passivity_LMI(
    sys: &System,
    rho: Option<f64>,
    nu: Option<f64>,
) -> Result<Option<PassivityLmiSolution>> {
    let s = to_square_ss(sys)?;
    match (rho, nu) {
        (None, None) => Err(Error::Argument(
            "rho or nu must be given a numerical value.".into(),
        )),
        (Some(rho), Some(nu)) => {
            if unstable(&s)? {
                return Ok(None);
            }
            let sc = 0.5 * (1.0 + rho * nu);
            let worst = minimize_over_frequency(&s, &|g| {
                let (he, gg) = gram_parts(g);
                let m = he.nrows();
                let phi = CMat::from_fn(m, m, |i, j| {
                    he[(i, j)] * (2.0 * sc) - gg[(i, j)] * rho - if i == j { c64::new(nu, 0.0) } else { c64::new(0.0, 0.0) }
                });
                herm_min_eig(&phi) / (1.0 + norm2sq(g))
            })?;
            Ok((worst >= -FEAS_TOL).then_some(PassivityLmiSolution { index: None }))
        }
        (Some(rho), None) => {
            // max nu with He(G) - rho G*G - nu I >= 0
            let v = minimize_over_frequency(&s, &|g| {
                let (he, gg) = gram_parts(g);
                herm_min_eig(&CMat::from_fn(he.nrows(), he.ncols(), |i, j| he[(i, j)] - gg[(i, j)] * rho))
            })?;
            Ok(v.is_finite().then_some(PassivityLmiSolution { index: Some(v) }))
        }
        (None, Some(nu)) => {
            // max rho with He(G) - nu I - rho G*G >= 0
            let v = minimize_over_frequency(&s, &|g| {
                let (he, gg) = gram_parts(g);
                let m = he.nrows();
                let a = CMat::from_fn(m, m, |i, j| he[(i, j)] - if i == j { c64::new(nu, 0.0) } else { c64::new(0.0, 0.0) });
                max_rho(&a, &gg)
            })?;
            Ok(v.is_finite().then_some(PassivityLmiSolution { index: Some(v) }))
        }
    }
}

/// Purpose: Output feedback passivity index `rho` (`get_output_fb_index`).
/// Rationale: As python: `solve_passivity_LMI(sys, nu=0)`; an infeasible or unbounded problem is an error (python `RuntimeError`).
/// Reference: Req: SRS-PASSIVITY-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/passivity.py, get_output_fb_index
pub fn get_output_fb_index(sys: &System) -> Result<f64> {
    solve_passivity_LMI(sys, None, Some(0.0))?
        .and_then(|s| s.index)
        .ok_or_else(|| Error::Value("LMI passivity problem is infeasible".into()))
}

/// Purpose: Input feedforward passivity index `nu` (`get_input_ff_index`).
/// Rationale: As python: `solve_passivity_LMI(sys, rho=0)`; an infeasible or unbounded problem is an error (python `RuntimeError`).
/// Reference: Req: SRS-PASSIVITY-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/passivity.py, get_input_ff_index
pub fn get_input_ff_index(sys: &System) -> Result<f64> {
    solve_passivity_LMI(sys, Some(0.0), None)?
        .and_then(|s| s.index)
        .ok_or_else(|| Error::Value("LMI passivity problem is infeasible".into()))
}

/// Purpose: Check passivity, optionally with output-feedback / input-feedforward indices (`ispassive`).
/// Rationale: As python: feasibility of `solve_passivity_LMI(sys, rho=ofp_index, nu=ifp_index)`; python's defaults are `0, 0`.
/// Reference: Req: SRS-PASSIVITY-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/passivity.py, ispassive
pub fn ispassive(sys: &System, ofp_index: f64, ifp_index: f64) -> Result<bool> {
    Ok(solve_passivity_LMI(sys, Some(ofp_index), Some(ifp_index))?.is_some())
}
