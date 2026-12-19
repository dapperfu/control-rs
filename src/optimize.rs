//! Numerical optimisation support (no python-control twin).
//!
//! python-control delegates to `scipy.optimize` (`minimize`, `root`) and
//! `numpy.linalg.lstsq` / `scipy.linalg.null_space`. This module provides
//! the subset of that functionality used by `nlsys`, `optimal` and
//! `flatsys`: a BFGS quasi-Newton minimiser for unconstrained problems, an
//! SLSQP-style sequential quadratic programming method for problems with
//! equality / inequality constraints, a Levenberg-Marquardt root finder, a
//! minimum-norm least-squares solve and an SVD null space.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::linalg::{Mat, svd};

/// Scalar objective `f(x)`.
pub type ObjectiveFn = Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>;
/// Vector function `c(x)`.
pub type VectorFn = Arc<dyn Fn(&[f64]) -> Vec<f64> + Send + Sync>;

/// Purpose: Constraint `lb <= fun(x) <= ub` passed to [`minimize`] (scipy `NonlinearConstraint`).
/// Rationale: A closure plus bound vectors covers both scipy `LinearConstraint` (closure `A x`) and `NonlinearConstraint`; entries with `lb == ub` become equality constraints, infinite bounds are dropped.
/// Reference: Req: SRS-OPTIMAL-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, sp.optimize.NonlinearConstraint usage
#[derive(Clone)]
pub struct NonlinearConstraint {
    /// Constraint function.
    pub fun: VectorFn,
    /// Lower bounds (may be `-inf`).
    pub lb: Vec<f64>,
    /// Upper bounds (may be `+inf`).
    pub ub: Vec<f64>,
}

impl std::fmt::Debug for NonlinearConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NonlinearConstraint")
            .field("lb", &self.lb)
            .field("ub", &self.ub)
            .finish()
    }
}

impl NonlinearConstraint {
    /// Create a constraint from a closure and bounds.
    pub fn new(
        fun: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static,
        lb: Vec<f64>,
        ub: Vec<f64>,
    ) -> Self {
        NonlinearConstraint {
            fun: Arc::new(fun),
            lb,
            ub,
        }
    }
}

/// Minimisation method (scipy `minimize(method=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Quasi-Newton BFGS (scipy default without constraints).
    Bfgs,
    /// Sequential least-squares / quadratic programming (scipy default with constraints).
    Slsqp,
}

impl Method {
    /// Parse a scipy method name (case insensitive).
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "bfgs" => Ok(Method::Bfgs),
            "slsqp" => Ok(Method::Slsqp),
            other => Err(Error::NotImplemented(format!(
                "minimize method '{other}' not implemented"
            ))),
        }
    }
}

/// Purpose: Options of [`minimize`] (scipy `minimize` keywords `method`, `tol`, `options={'maxiter',...}`).
/// Rationale: Defaults equal scipy's: method chosen from the presence of constraints, BFGS `gtol=1e-5`, SLSQP `ftol=1e-6`, `maxiter` 200*n (BFGS) / 100 (SLSQP).
/// Reference: Req: SRS-OPTIMAL-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, minimize_method minimize_options
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MinimizeOptions {
    /// Method; `None` selects SLSQP when constraints are present, else BFGS.
    pub method: Option<Method>,
    /// Convergence tolerance (`gtol` for BFGS, `ftol` for SLSQP).
    pub tol: Option<f64>,
    /// Iteration limit.
    pub maxiter: Option<usize>,
}

/// Purpose: Result of [`minimize`] / [`root`] (scipy `OptimizeResult`).
/// Rationale: Plain struct with the fields python-control reads (`x`, `fun`, `success`, `message`, `nit`, `nfev`).
/// Reference: Req: SRS-OPTIMAL-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, OptimalControlResult (scipy OptimizeResult base)
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeResult {
    /// Solution vector.
    pub x: Vec<f64>,
    /// Objective value at `x` (for [`root`]: residual vector norm).
    pub fun: f64,
    /// Whether the solver reports convergence.
    pub success: bool,
    /// Termination message.
    pub message: String,
    /// Number of iterations.
    pub nit: usize,
    /// Number of objective evaluations.
    pub nfev: usize,
}

// ---------------------------------------------------------------------------
// Small dense helpers
// ---------------------------------------------------------------------------

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Dense matrix stored as rows.
type Rows = Vec<Vec<f64>>;

fn matvec(a: &Rows, x: &[f64]) -> Vec<f64> {
    a.iter().map(|r| dot(r, x)).collect()
}

fn matvec_t(a: &Rows, y: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (r, &yi) in a.iter().zip(y) {
        for j in 0..n {
            out[j] += r[j] * yi;
        }
    }
    out
}

/// Gaussian elimination with partial pivoting; `None` if singular.
fn dense_solve(mut a: Rows, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() < 1e-300 || !a[p][k].is_finite() {
            return None;
        }
        a.swap(k, p);
        b.swap(k, p);
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            if f != 0.0 {
                for j in k..n {
                    a[i][j] -= f * a[k][j];
                }
                b[i] -= f * b[k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|j| a[k][j] * x[j]).sum();
        x[k] = (b[k] - s) / a[k][k];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Forward-difference step used by scipy `approx_derivative` (2-point).
fn fd_step(xi: f64) -> f64 {
    let h = f64::EPSILON.sqrt() * xi.abs().max(1.0);
    if xi < 0.0 { -h } else { h }
}

/// Forward-difference gradient of a scalar function.
pub fn approx_gradient(f: &dyn Fn(&[f64]) -> f64, x: &[f64], f0: f64) -> Vec<f64> {
    let mut xp = x.to_vec();
    (0..x.len())
        .map(|i| {
            let h = fd_step(x[i]);
            xp[i] = x[i] + h;
            let dh = xp[i] - x[i];
            let g = (f(&xp) - f0) / dh;
            xp[i] = x[i];
            g
        })
        .collect()
}

/// Forward-difference Jacobian (rows = components of `f`).
pub fn approx_jacobian(f: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], f0: &[f64]) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut jac = vec![vec![0.0; n]; f0.len()];
    let mut xp = x.to_vec();
    for j in 0..n {
        let h = fd_step(x[j]);
        xp[j] = x[j] + h;
        let dh = xp[j] - x[j];
        let fp = f(&xp);
        for i in 0..f0.len() {
            jac[i][j] = (fp.get(i).copied().unwrap_or(f64::NAN) - f0[i]) / dh;
        }
        xp[j] = x[j];
    }
    jac
}

// ---------------------------------------------------------------------------
// minimize
// ---------------------------------------------------------------------------

/// Purpose: Minimise a scalar function subject to optional constraints (scipy `optimize.minimize`).
/// Rationale: python-control calls `minimize` with default method selection: BFGS when no constraints are given and SLSQP otherwise; both are reimplemented here with forward-difference derivatives as scipy uses when no `jac` is supplied.
/// Assumptions: Problem sizes are small to moderate (dense linear algebra).
/// Constraints: Iterates differ from scipy's Fortran SLSQP in rounding, so solutions agree to the solver tolerance, not bit-for-bit.
/// Reference: Req: SRS-OPTIMAL-003, SRS-FLATSYS-FLATSYS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, OptimalControlProblem.compute_trajectory (sp.optimize.minimize)
/// Reference: D. Kraft, A software package for sequential quadratic programming, DFVLR-FB 88-28, 1988
pub fn minimize(
    fun: &dyn Fn(&[f64]) -> f64,
    x0: &[f64],
    constraints: &[NonlinearConstraint],
    opts: &MinimizeOptions,
) -> OptimizeResult {
    let method = opts.method.unwrap_or(if constraints.is_empty() {
        Method::Bfgs
    } else {
        Method::Slsqp
    });
    match method {
        Method::Bfgs if constraints.is_empty() => bfgs(fun, x0, opts),
        _ => slsqp(fun, x0, constraints, opts),
    }
}

fn bfgs(fun: &dyn Fn(&[f64]) -> f64, x0: &[f64], opts: &MinimizeOptions) -> OptimizeResult {
    let n = x0.len();
    let gtol = opts.tol.unwrap_or(1e-5);
    let maxiter = opts.maxiter.unwrap_or(200 * n.max(1));
    let nfev = std::cell::Cell::new(0usize);
    let f = |x: &[f64]| {
        nfev.set(nfev.get() + 1);
        fun(x)
    };
    let mut x = x0.to_vec();
    let mut fx = f(&x);
    let mut g = approx_gradient(&|z| fun(z), &x, fx);
    nfev.set(nfev.get() + n);
    let mut h: Rows = (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let inf_norm = |v: &[f64]| v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
    let mut nit = 0;
    let mut message = "Optimization terminated successfully.".to_string();
    let mut success = true;
    while inf_norm(&g) > gtol {
        if nit >= maxiter {
            success = false;
            message = "Maximum number of iterations has been exceeded.".into();
            break;
        }
        nit += 1;
        let mut p: Vec<f64> = matvec(&h, &g).iter().map(|v| -v).collect();
        let mut slope = dot(&g, &p);
        if slope >= 0.0 {
            // reset to steepest descent
            for (i, row) in h.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = if i == j { 1.0 } else { 0.0 };
                }
            }
            p = g.iter().map(|v| -v).collect();
            slope = dot(&g, &p);
        }
        // backtracking line search with Armijo condition
        let mut alpha = 1.0;
        let mut accepted = None;
        for _ in 0..60 {
            let xn: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + alpha * b).collect();
            let fnew = f(&xn);
            if fnew.is_finite() && fnew <= fx + 1e-4 * alpha * slope {
                accepted = Some((xn, fnew));
                break;
            }
            alpha *= 0.5;
        }
        let Some((xn, fnew)) = accepted else {
            success = false;
            message = "Desired error not necessarily achieved due to precision loss.".into();
            break;
        };
        let gn = approx_gradient(&|z| fun(z), &xn, fnew);
        nfev.set(nfev.get() + n);
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gn.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy = dot(&s, &y);
        let fchange = (fx - fnew).abs();
        x = xn;
        g = gn;
        let fold = fx;
        fx = fnew;
        if sy > 1e-14 * norm(&s) * norm(&y) && sy > 0.0 {
            // H+ = (I - rho s y') H (I - rho y s') + rho s s'
            let rho = 1.0 / sy;
            let hy = matvec(&h, &y);
            let yhy = dot(&y, &hy);
            for i in 0..n {
                for j in 0..n {
                    h[i][j] += -rho * (s[i] * hy[j] + hy[i] * s[j])
                        + (rho * rho * yhy + rho) * s[i] * s[j];
                }
            }
        }
        if norm(&s) < 1e-14 * (1.0 + norm(&x)) && fchange <= 1e-15 * (1.0 + fold.abs()) {
            if inf_norm(&g) > gtol {
                success = false;
                message = "Desired error not necessarily achieved due to precision loss.".into();
            }
            break;
        }
    }
    OptimizeResult {
        x,
        fun: fx,
        success,
        message,
        nit,
        nfev: nfev.get(),
    }
}

/// Convex QP `min 0.5 d'Bd + g'd  s.t.  E d = e,  G d >= h` by a
/// primal-dual interior point method. Returns `(d, lambda_eq, lambda_in)`.
fn solve_qp(
    b: &Rows,
    g: &[f64],
    e_mat: &Rows,
    e_rhs: &[f64],
    g_mat: &Rows,
    h_rhs: &[f64],
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = g.len();
    let me = e_rhs.len();
    let mi = h_rhs.len();
    let kkt_solve = |hm: &Rows, r1: &[f64], r2: &[f64]| -> Option<(Vec<f64>, Vec<f64>)> {
        let dim = n + me;
        let mut k = vec![vec![0.0; dim]; dim];
        for i in 0..n {
            k[i][..n].copy_from_slice(&hm[i]);
            for j in 0..me {
                k[i][n + j] = -e_mat[j][i];
                k[n + j][i] = e_mat[j][i];
            }
        }
        let mut rhs = r1.to_vec();
        rhs.extend_from_slice(r2);
        let sol = dense_solve(k, rhs)?;
        Some((sol[..n].to_vec(), sol[n..].to_vec()))
    };
    if mi == 0 {
        let r1: Vec<f64> = g.iter().map(|v| -v).collect();
        let (d, y) = kkt_solve(b, &r1, e_rhs)?;
        return Some((d, y, vec![]));
    }
    let mut d = vec![0.0; n];
    let mut y = vec![0.0; me];
    let gd0 = matvec(g_mat, &d);
    let mut s: Vec<f64> = (0..mi).map(|i| (gd0[i] - h_rhs[i]).max(1.0)).collect();
    let mut z = vec![1.0; mi];
    let scale = 1.0 + g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for _ in 0..200 {
        let bd = matvec(b, &d);
        let ety = matvec_t(e_mat, &y, n);
        let gtz = matvec_t(g_mat, &z, n);
        let rd: Vec<f64> = (0..n).map(|i| bd[i] + g[i] - ety[i] - gtz[i]).collect();
        let ed = matvec(e_mat, &d);
        let re: Vec<f64> = (0..me).map(|i| ed[i] - e_rhs[i]).collect();
        let gd = matvec(g_mat, &d);
        let ri: Vec<f64> = (0..mi).map(|i| gd[i] - s[i] - h_rhs[i]).collect();
        let mu = dot(&s, &z) / mi as f64;
        let res = norm(&rd).max(norm(&re)).max(norm(&ri));
        if res < 1e-12 * scale && mu < 1e-13 * scale {
            return Some((d, y, z));
        }
        let sigma = 0.1;
        // reduced system
        let w: Vec<f64> = (0..mi).map(|i| z[i] / s[i]).collect();
        let mut hm = b.clone();
        for k in 0..mi {
            for i in 0..n {
                let gi = g_mat[k][i] * w[k];
                if gi != 0.0 {
                    for j in 0..n {
                        hm[i][j] += gi * g_mat[k][j];
                    }
                }
            }
        }
        let t: Vec<f64> = (0..mi)
            .map(|k| -z[k] + sigma * mu / s[k] - w[k] * ri[k])
            .collect();
        let gtt = matvec_t(g_mat, &t, n);
        let r1: Vec<f64> = (0..n).map(|i| -rd[i] + gtt[i]).collect();
        let r2: Vec<f64> = re.iter().map(|v| -v).collect();
        let (dd, dy) = kkt_solve(&hm, &r1, &r2)?;
        let gdd = matvec(g_mat, &dd);
        let ds: Vec<f64> = (0..mi).map(|k| gdd[k] + ri[k]).collect();
        let dz: Vec<f64> = (0..mi).map(|k| t[k] - w[k] * gdd[k]).collect();
        let mut alpha: f64 = 1.0;
        for k in 0..mi {
            if ds[k] < 0.0 {
                alpha = alpha.min(-0.995 * s[k] / ds[k]);
            }
            if dz[k] < 0.0 {
                alpha = alpha.min(-0.995 * z[k] / dz[k]);
            }
        }
        for i in 0..n {
            d[i] += alpha * dd[i];
        }
        for i in 0..me {
            y[i] += alpha * dy[i];
        }
        for k in 0..mi {
            s[k] = (s[k] + alpha * ds[k]).max(1e-300);
            z[k] = (z[k] + alpha * dz[k]).max(1e-300);
        }
        if !d.iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    // accept an approximately feasible answer
    let gd = matvec(g_mat, &d);
    let viol = (0..mi).fold(0.0f64, |m, k| m.max(h_rhs[k] - gd[k]));
    let ed = matvec(e_mat, &d);
    let evio = (0..me).fold(0.0f64, |m, k| m.max((ed[k] - e_rhs[k]).abs()));
    (viol < 1e-8 * scale && evio < 1e-8 * scale).then_some((d, y, z))
}

struct ConstraintSet<'a> {
    cons: &'a [NonlinearConstraint],
}

impl ConstraintSet<'_> {
    /// Evaluate equality residuals and inequality values (`>= 0`).
    fn eval(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut eq, mut ineq) = (vec![], vec![]);
        for c in self.cons {
            let v = (c.fun)(x);
            for (i, &vi) in v.iter().enumerate() {
                let lb = c.lb.get(i).copied().unwrap_or(f64::NEG_INFINITY);
                let ub = c.ub.get(i).copied().unwrap_or(f64::INFINITY);
                if lb == ub {
                    eq.push(vi - lb);
                } else {
                    if lb.is_finite() {
                        ineq.push(vi - lb);
                    }
                    if ub.is_finite() {
                        ineq.push(ub - vi);
                    }
                }
            }
        }
        (eq, ineq)
    }
}

fn slsqp(
    fun: &dyn Fn(&[f64]) -> f64,
    x0: &[f64],
    constraints: &[NonlinearConstraint],
    opts: &MinimizeOptions,
) -> OptimizeResult {
    let n = x0.len();
    let acc = opts.tol.unwrap_or(1e-6);
    let maxiter = opts.maxiter.unwrap_or(100);
    let cs = ConstraintSet { cons: constraints };
    let both = |x: &[f64]| {
        let (mut e, i) = cs.eval(x);
        e.extend(i);
        e
    };
    let mut nfev = 0usize;
    let mut x = x0.to_vec();
    let mut fx = fun(&x);
    nfev += 1;
    let (mut ce, mut ci) = cs.eval(&x);
    let mut me = ce.len();
    let mut grad = approx_gradient(fun, &x, fx);
    nfev += n;
    let mut cvals: Vec<f64> = ce.iter().chain(&ci).copied().collect();
    let mut jac = approx_jacobian(&both, &x, &cvals);
    let mut bmat: Rows = (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let mut rho: Vec<f64> = vec![0.0; cvals.len()];
    let violation = |ce: &[f64], ci: &[f64]| {
        ce.iter().map(|v| v.abs()).sum::<f64>() + ci.iter().map(|v| (-v).max(0.0)).sum::<f64>()
    };
    let mut nit = 0;
    let mut reset = 0;
    loop {
        if nit >= maxiter {
            return OptimizeResult {
                x,
                fun: fx,
                success: false,
                message: "Iteration limit reached".into(),
                nit,
                nfev,
            };
        }
        nit += 1;
        let e_mat: Rows = jac[..me].to_vec();
        let g_mat: Rows = jac[me..].to_vec();
        let e_rhs: Vec<f64> = ce.iter().map(|v| -v).collect();
        let h_rhs: Vec<f64> = ci.iter().map(|v| -v).collect();
        let Some((d, lam_e, lam_i)) = solve_qp(&bmat, &grad, &e_mat, &e_rhs, &g_mat, &h_rhs)
        else {
            if reset < 2 {
                // reset the Hessian approximation and retry (as SLSQP does)
                reset += 1;
                for (i, row) in bmat.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = if i == j { 1.0 } else { 0.0 };
                    }
                }
                continue;
            }
            return OptimizeResult {
                x,
                fun: fx,
                success: false,
                message: "Inequality constraints incompatible".into(),
                nit,
                nfev,
            };
        };
        let lam: Vec<f64> = lam_e.iter().chain(&lam_i).copied().collect();
        for (r, l) in rho.iter_mut().zip(&lam) {
            *r = l.abs().max(0.5 * (*r + l.abs()));
        }
        let merit = |f: f64, ce: &[f64], ci: &[f64]| {
            f + ce
                .iter()
                .zip(&rho)
                .map(|(c, r)| r * c.abs())
                .sum::<f64>()
                + ci
                    .iter()
                    .zip(&rho[me..])
                    .map(|(c, r)| r * (-c).max(0.0))
                    .sum::<f64>()
        };
        let phi0 = merit(fx, &ce, &ci);
        let dphi = dot(&grad, &d) - (phi0 - fx);
        let viol0 = violation(&ce, &ci);
        let dnorm = norm(&d);
        if (dot(&grad, &d).abs() < acc || dnorm < acc) && viol0 < acc {
            return OptimizeResult {
                x,
                fun: fx,
                success: true,
                message: "Optimization terminated successfully".into(),
                nit,
                nfev,
            };
        }
        let mut alpha = 1.0;
        let mut step = None;
        for _ in 0..10 {
            let xn: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + alpha * b).collect();
            let fnew = fun(&xn);
            nfev += 1;
            let (cen, cin) = cs.eval(&xn);
            let phin = merit(fnew, &cen, &cin);
            if phin.is_finite() && (phin <= phi0 + 0.1 * alpha * dphi.min(0.0) || dphi >= 0.0) {
                step = Some((xn, fnew, cen, cin));
                break;
            }
            alpha = (alpha * 0.5).max(0.1 * alpha);
        }
        let Some((xn, fnew, cen, cin)) = step else {
            // accept a small step anyway (SLSQP "positive directional derivative" exit)
            let ok = viol0 < acc;
            return OptimizeResult {
                x,
                fun: fx,
                success: ok,
                message: if ok {
                    "Optimization terminated successfully".into()
                } else {
                    "Positive directional derivative for linesearch".into()
                },
                nit,
                nfev,
            };
        };
        let fold = fx;
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        // Lagrangian gradient at old point
        let lag_old: Vec<f64> = {
            let jl = matvec_t(&jac, &lam, n);
            (0..n).map(|i| grad[i] - jl[i]).collect()
        };
        x = xn;
        fx = fnew;
        ce = cen;
        ci = cin;
        me = ce.len();
        grad = approx_gradient(fun, &x, fx);
        nfev += n;
        cvals = ce.iter().chain(&ci).copied().collect();
        jac = approx_jacobian(&both, &x, &cvals);
        if rho.len() != cvals.len() {
            rho = vec![0.0; cvals.len()];
        }
        let lag_new: Vec<f64> = {
            let jl = matvec_t(&jac, &lam, n);
            (0..n).map(|i| grad[i] - jl[i]).collect()
        };
        let mut y: Vec<f64> = (0..n).map(|i| lag_new[i] - lag_old[i]).collect();
        // Powell-damped BFGS update
        let bs = matvec(&bmat, &s);
        let sbs = dot(&s, &bs);
        let sy = dot(&s, &y);
        if sbs > 0.0 {
            if sy < 0.2 * sbs {
                let theta = 0.8 * sbs / (sbs - sy);
                for i in 0..n {
                    y[i] = theta * y[i] + (1.0 - theta) * bs[i];
                }
            }
            let sy = dot(&s, &y);
            if sy > 0.0 {
                for i in 0..n {
                    for j in 0..n {
                        bmat[i][j] += y[i] * y[j] / sy - bs[i] * bs[j] / sbs;
                    }
                }
            }
        }
        let viol = violation(&ce, &ci);
        if ((fx - fold).abs() < acc || norm(&s) < acc) && viol < acc {
            return OptimizeResult {
                x,
                fun: fx,
                success: true,
                message: "Optimization terminated successfully".into(),
                nit,
                nfev,
            };
        }
    }
}

// ---------------------------------------------------------------------------
// root
// ---------------------------------------------------------------------------

/// Purpose: Find a zero of a vector function (scipy `optimize.root`).
/// Rationale: Levenberg-Marquardt with forward-difference Jacobian handles both square systems (as scipy's default `hybr`) and over/under-determined systems that `find_operating_point` can produce.
/// Constraints: Convergence uses scipy's `xtol = 1.49012e-8` relative step test or a residual below `1e-12`.
/// Reference: Req: SRS-NLSYS-005, SRS-NLSYS-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, find_operating_point (scipy.optimize.root)
pub fn root(fun: &dyn Fn(&[f64]) -> Vec<f64>, x0: &[f64]) -> OptimizeResult {
    let n = x0.len();
    let xtol = 1.49012e-8;
    let mut x = x0.to_vec();
    let mut f = fun(&x);
    let mut nfev = 1;
    let mut lambda = 1e-3;
    let mut nit = 0;
    let fnorm = |v: &[f64]| norm(v);
    loop {
        let r = fnorm(&f);
        if r <= 1e-14 || n == 0 {
            return OptimizeResult {
                x,
                fun: r,
                success: r.is_finite(),
                message: "The solution converged.".into(),
                nit,
                nfev,
            };
        }
        if nit >= 200 * (n + 1) {
            return OptimizeResult {
                x,
                fun: r,
                success: false,
                message: "The iteration is not making good progress.".into(),
                nit,
                nfev,
            };
        }
        nit += 1;
        let j = approx_jacobian(fun, &x, &f);
        nfev += n;
        // normal equations (J'J + lambda diag) dx = -J'f
        let m = f.len();
        let mut jtj = vec![vec![0.0; n]; n];
        for row in &j {
            for a in 0..n {
                for b in 0..n {
                    jtj[a][b] += row[a] * row[b];
                }
            }
        }
        let jtf = matvec_t(&j, &f, n);
        let _ = m;
        let mut improved = false;
        for _ in 0..30 {
            let mut a = jtj.clone();
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += lambda * jtj[i][i].max(1e-12);
            }
            let Some(dx) = dense_solve(a, jtf.iter().map(|v| -v).collect()) else {
                lambda *= 10.0;
                continue;
            };
            let xn: Vec<f64> = x.iter().zip(&dx).map(|(a, b)| a + b).collect();
            let fnew = fun(&xn);
            nfev += 1;
            let rn = fnorm(&fnew);
            if rn.is_finite() && rn < r {
                let step = norm(&dx);
                x = xn;
                f = fnew;
                lambda = (lambda / 10.0).max(1e-15);
                improved = true;
                if step <= xtol * (norm(&x) + xtol) {
                    let rr = fnorm(&f);
                    // a vanishing step at a nonzero residual is a least-squares
                    // minimum, not a root (scipy hybr reports failure there)
                    let ok = rr < 1e-8;
                    return OptimizeResult {
                        x,
                        fun: rr,
                        success: ok,
                        message: if ok {
                            "The solution converged.".into()
                        } else {
                            "The iteration is not making good progress.".into()
                        },
                        nit,
                        nfev,
                    };
                }
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            let rr = fnorm(&f);
            // stationary point of |f|^2: a root only if the residual is tiny
            let ok = rr < 1e-10;
            return OptimizeResult {
                x,
                fun: rr,
                success: ok,
                message: if ok {
                    "The solution converged.".into()
                } else {
                    "The iteration is not making good progress.".into()
                },
                nit,
                nfev,
            };
        }
    }
}

// ---------------------------------------------------------------------------
// least squares and null space
// ---------------------------------------------------------------------------

fn sorted_svd(a: &Mat<f64>) -> Result<(Mat<f64>, Vec<f64>, Mat<f64>)> {
    let (u, s, v) = svd(a.as_ref())?;
    let mut idx: Vec<usize> = (0..s.len()).collect();
    idx.sort_by(|&i, &j| s[j].total_cmp(&s[i]));
    let k = s.len();
    let us = Mat::from_fn(u.nrows(), u.ncols(), |r, c| {
        if c < k { u[(r, idx[c])] } else { u[(r, c)] }
    });
    let vs = Mat::from_fn(v.nrows(), v.ncols(), |r, c| {
        if c < k { v[(r, idx[c])] } else { v[(r, c)] }
    });
    let ss = idx.iter().map(|&i| s[i]).collect();
    Ok((us, ss, vs))
}

/// Purpose: Minimum-norm least-squares solution of `M a = z` (`numpy.linalg.lstsq(M, z, rcond=None)`).
/// Rationale: SVD pseudo-inverse with numpy's cutoff `eps * max(m, n) * s_max`; also returns the numerical rank used by `point_to_point` to detect a too-small basis.
/// Reference: Req: SRS-FLATSYS-FLATSYS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, point_to_point (np.linalg.lstsq)
pub fn lstsq(m: &Mat<f64>, z: &[f64]) -> Result<(Vec<f64>, usize)> {
    let (r, c) = (m.nrows(), m.ncols());
    if z.len() != r {
        return Err(Error::Dimension("lstsq: incompatible dimensions".into()));
    }
    if r == 0 || c == 0 {
        return Ok((vec![0.0; c], 0));
    }
    let (u, s, v) = sorted_svd(m)?;
    let tol = f64::EPSILON * r.max(c) as f64 * s.first().copied().unwrap_or(0.0);
    let mut x = vec![0.0; c];
    let mut rank = 0;
    for (k, &sk) in s.iter().enumerate() {
        if sk > tol {
            rank += 1;
            let coef: f64 = (0..r).map(|i| u[(i, k)] * z[i]).sum::<f64>() / sk;
            for (j, xj) in x.iter_mut().enumerate() {
                *xj += coef * v[(j, k)];
            }
        }
    }
    Ok((x, rank))
}

/// Purpose: Orthonormal basis of the null space of `M` (`scipy.linalg.null_space`).
/// Rationale: Right singular vectors whose singular value is below `eps * max(m, n) * s_max`, as scipy computes it.
/// Reference: Req: SRS-FLATSYS-FLATSYS-003, SRS-FLATSYS-FLATSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, point_to_point (sp.linalg.null_space)
pub fn null_space(m: &Mat<f64>) -> Result<Mat<f64>> {
    let (r, c) = (m.nrows(), m.ncols());
    if r == 0 {
        return Ok(crate::linalg::eye(c));
    }
    let (_u, s, v) = sorted_svd(m)?;
    let tol = f64::EPSILON * r.max(c) as f64 * s.first().copied().unwrap_or(0.0);
    let num = s.iter().filter(|&&x| x > tol).count();
    Ok(Mat::from_fn(c, c - num, |i, j| v[(i, num + j)]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rosenbrock_bfgs() {
        let f = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
        let r = minimize(&f, &[-1.2, 1.0], &[], &MinimizeOptions::default());
        assert!(r.success, "{}", r.message);
        assert!((r.x[0] - 1.0).abs() < 1e-4 && (r.x[1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn slsqp_constrained() {
        // min (x-1)^2 + (y-2.5)^2 s.t. x - 2y + 2 >= 0, -x - 2y + 6 >= 0, -x + 2y + 2 >= 0, x, y >= 0
        let f = |x: &[f64]| (x[0] - 1.0).powi(2) + (x[1] - 2.5).powi(2);
        let c = NonlinearConstraint::new(
            |x| vec![x[0] - 2.0 * x[1] + 2.0, -x[0] - 2.0 * x[1] + 6.0, -x[0] + 2.0 * x[1] + 2.0, x[0], x[1]],
            vec![0.0; 5],
            vec![f64::INFINITY; 5],
        );
        let r = minimize(&f, &[2.0, 0.0], &[c], &MinimizeOptions::default());
        assert!(r.success, "{}", r.message);
        assert!((r.x[0] - 1.4).abs() < 1e-5 && (r.x[1] - 1.7).abs() < 1e-5, "{:?}", r.x);
    }

    #[test]
    fn slsqp_equality() {
        let f = |x: &[f64]| x[0] * x[0] + x[1] * x[1];
        let c = NonlinearConstraint::new(|x| vec![x[0] + x[1]], vec![1.0], vec![1.0]);
        let r = minimize(&f, &[0.0, 0.0], &[c], &MinimizeOptions::default());
        assert!(r.success);
        assert!((r.x[0] - 0.5).abs() < 1e-6 && (r.x[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn root_and_lstsq() {
        let r = root(&|x: &[f64]| vec![x[0] * x[0] - 2.0, x[1] - x[0]], &[1.0, 0.0]);
        assert!(r.success);
        assert!((r.x[0] - 2f64.sqrt()).abs() < 1e-10);
        let m = Mat::from_fn(1, 2, |_, _| 1.0);
        let (x, rank) = lstsq(&m, &[2.0]).unwrap();
        assert_eq!(rank, 1);
        assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12);
        let ns = null_space(&m).unwrap();
        assert_eq!(ns.ncols(), 1);
        assert!((ns[(0, 0)] + ns[(1, 0)]).abs() < 1e-12);
    }
}
