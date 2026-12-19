//! Explicit Runge–Kutta ODE integrator (support module, no python twin).
//!
//! Reproduces `scipy.integrate.solve_ivp` for the `RK45` (Dormand–Prince)
//! and `RK23` (Bogacki–Shampine) methods: same initial step selection,
//! step-size controller, error norm and dense-output interpolant, so that
//! results evaluated at `t_eval` agree with scipy to round-off.

use crate::error::{Error, Result};

/// Purpose: Select the explicit Runge–Kutta scheme used by [`solve_ivp`].
/// Rationale: python-control forwards `solve_ivp_method` to scipy; the two explicit methods scipy defaults to are provided.
/// Reference: Req: SRS-TIMERESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: scipy/integrate/_ivp/rk.py, RK45 RK23
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OdeMethod {
    /// Dormand–Prince 5(4), scipy default.
    #[default]
    RK45,
    /// Bogacki–Shampine 3(2).
    RK23,
}

impl OdeMethod {
    /// Parse a scipy method name (`"RK45"`, `"RK23"`).
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "RK45" => Ok(OdeMethod::RK45),
            "RK23" => Ok(OdeMethod::RK23),
            _ => Err(Error::Value(format!("unsupported solve_ivp method '{name}'"))),
        }
    }
}

/// Purpose: Options of [`solve_ivp`], mirroring scipy keyword arguments.
/// Rationale: Default equals scipy defaults (rtol 1e-3, atol 1e-6, max_step inf).
/// Reference: Req: SRS-TIMERESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: scipy/integrate/_ivp/ivp.py, solve_ivp
#[derive(Debug, Clone, PartialEq)]
pub struct SolveIvpOptions {
    /// Integration method.
    pub method: OdeMethod,
    /// Times at which to store the solution (sorted in the direction of integration).
    pub t_eval: Option<Vec<f64>>,
    /// Relative tolerance.
    pub rtol: f64,
    /// Absolute tolerance.
    pub atol: f64,
    /// Maximum allowed step size.
    pub max_step: f64,
    /// Initial step size (`None` = automatic selection).
    pub first_step: Option<f64>,
}

impl Default for SolveIvpOptions {
    fn default() -> Self {
        SolveIvpOptions {
            method: OdeMethod::RK45,
            t_eval: None,
            rtol: 1e-3,
            atol: 1e-6,
            max_step: f64::INFINITY,
            first_step: None,
        }
    }
}

/// Purpose: Result of [`solve_ivp`] (scipy `OdeResult` subset).
/// Rationale: `y[i][k]` is state `i` at time `t[k]`, the scipy layout.
/// Reference: Req: SRS-TIMERESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: scipy/integrate/_ivp/ivp.py, OdeResult
#[derive(Debug, Clone, PartialEq)]
pub struct OdeSolution {
    /// Time points.
    pub t: Vec<f64>,
    /// Solution, one row per state.
    pub y: Vec<Vec<f64>>,
    /// True when the integration reached the end of the interval.
    pub success: bool,
    /// scipy status: 0 finished, -1 failed.
    pub status: i32,
    /// Human-readable termination reason.
    pub message: String,
    /// Number of right-hand-side evaluations.
    pub nfev: usize,
}

struct Tableau {
    c: &'static [f64],
    a: &'static [&'static [f64]],
    b: &'static [f64],
    e: &'static [f64],
    p: &'static [&'static [f64]],
    order: f64,
    error_order: f64,
}

static RK45: Tableau = Tableau {
    c: &[0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0],
    a: &[
        &[],
        &[1.0 / 5.0],
        &[3.0 / 40.0, 9.0 / 40.0],
        &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        &[19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
        &[9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0],
    ],
    b: &[35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
    e: &[
        -71.0 / 57600.0,
        0.0,
        71.0 / 16695.0,
        -71.0 / 1920.0,
        17253.0 / 339200.0,
        -22.0 / 525.0,
        1.0 / 40.0,
    ],
    p: &[
        &[1.0, -8048581381.0 / 2820520608.0, 8663915743.0 / 2820520608.0, -12715105075.0 / 11282082432.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[0.0, 131558114200.0 / 32700410799.0, -68118460800.0 / 10900136933.0, 87487479700.0 / 32700410799.0],
        &[0.0, -1754552775.0 / 470086768.0, 14199869525.0 / 1410260304.0, -10690763975.0 / 1880347072.0],
        &[0.0, 127303824393.0 / 49829197408.0, -318862633887.0 / 49829197408.0, 701980252875.0 / 199316789632.0],
        &[0.0, -282668133.0 / 205662961.0, 2019193451.0 / 616988883.0, -1453857185.0 / 822651844.0],
        &[0.0, 40617522.0 / 29380423.0, -110615467.0 / 29380423.0, 69997945.0 / 29380423.0],
    ],
    order: 5.0,
    error_order: 4.0,
};

static RK23: Tableau = Tableau {
    c: &[0.0, 1.0 / 2.0, 3.0 / 4.0],
    a: &[&[], &[1.0 / 2.0], &[0.0, 3.0 / 4.0]],
    b: &[2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0],
    e: &[5.0 / 72.0, -1.0 / 12.0, -1.0 / 9.0, 1.0 / 8.0],
    p: &[
        &[1.0, -4.0 / 3.0, 5.0 / 9.0],
        &[0.0, 1.0, -2.0 / 3.0],
        &[0.0, 4.0 / 3.0, -8.0 / 9.0],
        &[0.0, -1.0, 1.0],
    ],
    order: 3.0,
    error_order: 2.0,
};

const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

fn rms(v: impl Iterator<Item = f64>, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    (v.map(|x| x * x).sum::<f64>() / n as f64).sqrt()
}

/// Purpose: Integrate `dy/dt = f(t, y)` over `t_span` from `y0`.
/// Rationale: Faithful port of scipy's explicit RK solvers so that `input_output_response` and phase-plane trajectories match python-control within tolerance.
/// Constraints: Only forward or backward integration over a finite span; `f` must return a vector of length `y0.len()`.
/// Reference: Req: SRS-TIMERESP-001, SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: scipy/integrate/_ivp/ivp.py, solve_ivp; scipy/integrate/_ivp/rk.py, RungeKutta
/// Reference: J. R. Dormand, P. J. Prince, "A family of embedded Runge-Kutta formulae", J. Comp. Appl. Math. 6(1), 1980
pub fn solve_ivp<F>(mut f: F, t_span: (f64, f64), y0: &[f64], opts: &SolveIvpOptions) -> Result<OdeSolution>
where
    F: FnMut(f64, &[f64]) -> Vec<f64>,
{
    let tab = match opts.method {
        OdeMethod::RK45 => &RK45,
        OdeMethod::RK23 => &RK23,
    };
    let (t0, tf) = t_span;
    if !t0.is_finite() || !tf.is_finite() {
        return Err(Error::Value("t_span must contain finite values".into()));
    }
    if opts.max_step <= 0.0 {
        return Err(Error::Value("`max_step` must be positive.".into()));
    }
    if !(opts.rtol > 0.0) || opts.atol < 0.0 {
        return Err(Error::Value("invalid tolerances".into()));
    }
    let rtol = opts.rtol.max(100.0 * f64::EPSILON);
    let atol = opts.atol;
    let n = y0.len();
    let direction = if tf != t0 { (tf - t0).signum() } else { 1.0 };

    if let Some(te) = &opts.t_eval {
        let (lo, hi) = (t0.min(tf), t0.max(tf));
        if te.iter().any(|&x| x < lo || x > hi) {
            return Err(Error::Value("Values in `t_eval` are not within `t_span`.".into()));
        }
        let ok = te.windows(2).all(|w| direction * (w[1] - w[0]) >= 0.0);
        if !ok {
            return Err(Error::Value("Values in `t_eval` are not properly sorted.".into()));
        }
    }

    let mut nfev = 0usize;
    let mut fun = |t: f64, y: &[f64], nfev: &mut usize| -> Result<Vec<f64>> {
        *nfev += 1;
        let r = f(t, y);
        if r.len() != n {
            return Err(Error::Dimension(format!(
                "right-hand side returned {} values, expected {n}",
                r.len()
            )));
        }
        Ok(r)
    };

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut fy = fun(t, &y, &mut nfev)?;

    let mut h_abs = match opts.first_step {
        Some(h) => {
            if h <= 0.0 || h > (tf - t0).abs() {
                return Err(Error::Value("`first_step` exceeds bounds.".into()));
            }
            h
        }
        None => {
            // select_initial_step
            if n == 0 {
                f64::INFINITY
            } else {
                let len = (tf - t0).abs();
                if len == 0.0 {
                    0.0
                } else {
                    let scale: Vec<f64> = y.iter().map(|v| atol + v.abs() * rtol).collect();
                    let d0 = rms(y.iter().zip(&scale).map(|(a, s)| a / s), n);
                    let d1 = rms(fy.iter().zip(&scale).map(|(a, s)| a / s), n);
                    let mut h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 };
                    h0 = h0.min(len);
                    let y1: Vec<f64> = y.iter().zip(&fy).map(|(a, b)| a + h0 * direction * b).collect();
                    let f1 = fun(t0 + h0 * direction, &y1, &mut nfev)?;
                    let d2 = rms(f1.iter().zip(&fy).zip(&scale).map(|((a, b), s)| (a - b) / s), n) / h0;
                    let h1 = if d1 <= 1e-15 && d2 <= 1e-15 {
                        (h0 * 1e-3).max(1e-6)
                    } else {
                        (0.01 / d1.max(d2)).powf(1.0 / (tab.error_order + 1.0))
                    };
                    (100.0 * h0).min(h1).min(len).min(opts.max_step)
                }
            }
        }
    };

    let stages = tab.c.len();
    let mut ts: Vec<f64> = Vec::new();
    let mut ys: Vec<Vec<f64>> = vec![Vec::new(); n];
    let mut t_eval_i = 0usize;
    match &opts.t_eval {
        None => {
            ts.push(t);
            for i in 0..n {
                ys[i].push(y[i]);
            }
        }
        Some(_) => {}
    }
    let err_exp = -1.0 / (tab.error_order + 1.0);
    let _ = tab.order;

    let mut status = 0;
    let mut message = String::from("The solver successfully reached the end of the integration interval.");

    // Handle the degenerate cases scipy treats as immediately finished.
    let finished_immediately = n == 0 || t == tf;
    if finished_immediately {
        if let Some(te) = &opts.t_eval {
            for &tv in te {
                ts.push(tv);
                for i in 0..n {
                    ys[i].push(y[i]);
                }
            }
        } else if t != tf {
            ts.push(tf);
        }
    }

    let mut k: Vec<Vec<f64>> = vec![vec![0.0; n]; stages + 1];
    while !finished_immediately && direction * (t - tf) < 0.0 {
        let next = if direction > 0.0 { t.next_up() } else { t.next_down() };
        let min_step = 10.0 * (next - t).abs();
        if h_abs > opts.max_step {
            h_abs = opts.max_step;
        } else if h_abs < min_step {
            h_abs = min_step;
        }
        let mut step_rejected = false;
        let (t_new, y_new, f_new, h) = loop {
            if h_abs < min_step {
                status = -1;
                message = "Required step size is less than spacing between numbers.".into();
                break (t, y.clone(), fy.clone(), 0.0);
            }
            let mut h = h_abs * direction;
            let mut t_new = t + h;
            if direction * (t_new - tf) > 0.0 {
                t_new = tf;
            }
            h = t_new - t;
            h_abs = h.abs();

            // rk_step
            k[0].clone_from(&fy);
            for s in 1..stages {
                let a = tab.a[s];
                let ys_: Vec<f64> = (0..n)
                    .map(|i| y[i] + h * a.iter().enumerate().map(|(j, aj)| aj * k[j][i]).sum::<f64>())
                    .collect();
                k[s] = fun(t + tab.c[s] * h, &ys_, &mut nfev)?;
            }
            let y_new: Vec<f64> = (0..n)
                .map(|i| y[i] + h * tab.b.iter().enumerate().map(|(j, bj)| bj * k[j][i]).sum::<f64>())
                .collect();
            let f_new = fun(t + h, &y_new, &mut nfev)?;
            k[stages].clone_from(&f_new);

            let err_norm = rms(
                (0..n).map(|i| {
                    let e = h * tab.e.iter().enumerate().map(|(j, ej)| ej * k[j][i]).sum::<f64>();
                    let sc = atol + y[i].abs().max(y_new[i].abs()) * rtol;
                    e / sc
                }),
                n,
            );
            if err_norm < 1.0 {
                let mut factor = if err_norm == 0.0 {
                    MAX_FACTOR
                } else {
                    MAX_FACTOR.min(SAFETY * err_norm.powf(err_exp))
                };
                if step_rejected {
                    factor = factor.min(1.0);
                }
                h_abs *= factor;
                break (t_new, y_new, f_new, h);
            } else {
                h_abs *= MIN_FACTOR.max(SAFETY * err_norm.powf(err_exp));
                step_rejected = true;
            }
        };
        if status != 0 {
            break;
        }

        // Record output
        match &opts.t_eval {
            None => {
                ts.push(t_new);
                for i in 0..n {
                    ys[i].push(y_new[i]);
                }
            }
            Some(te) => {
                // searchsorted(t_eval, t_new, side='right') in the direction of integration
                let mut t_eval_i_new = t_eval_i;
                while t_eval_i_new < te.len() && direction * (te[t_eval_i_new] - t_new) <= 0.0 {
                    t_eval_i_new += 1;
                }
                if t_eval_i_new > t_eval_i {
                    // Dense output: Q = K^T P
                    let pcols = tab.p[0].len();
                    let q: Vec<Vec<f64>> = (0..n)
                        .map(|i| {
                            (0..pcols)
                                .map(|c| (0..=stages).map(|j| k[j][i] * tab.p[j][c]).sum())
                                .collect()
                        })
                        .collect();
                    for &tv in &te[t_eval_i..t_eval_i_new] {
                        let x = (tv - t) / h;
                        let mut p = Vec::with_capacity(pcols);
                        let mut acc = 1.0;
                        for _ in 0..pcols {
                            acc *= x;
                            p.push(acc);
                        }
                        ts.push(tv);
                        for i in 0..n {
                            let v: f64 = q[i].iter().zip(&p).map(|(a, b)| a * b).sum();
                            ys[i].push(y[i] + h * v);
                        }
                    }
                    t_eval_i = t_eval_i_new;
                }
            }
        }
        t = t_new;
        y = y_new;
        fy = f_new;
    }

    Ok(OdeSolution { t: ts, y: ys, success: status >= 0, status, message, nfev })
}
