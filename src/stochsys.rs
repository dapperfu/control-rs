//! Stochastic systems (`control/stochsys.py`): linear quadratic estimators,
//! a Kalman filter I/O system, white noise and correlation functions.

use rand::Rng;
use rand_distr::{Distribution, Normal};

use crate::error::{Error, Result};
use crate::iosys::{
    IndexSpec, InputOutputSystem, IoOptions, LabelSpec, SignalSpec,
    process_control_disturbance_indices, process_labels,
};
use crate::linalg::{Mat, MatRef, c64, inv, solve};
use crate::lti::System;
use crate::mateqn::{MateqnOptions, RiccatiOptions, care, dare};
use crate::nlsys::{NonlinearIOSystem, Params, sysfn};
use crate::statesp::StateSpace;

/// Keyword arguments of [`lqe`] / [`dlqe`] (`method=None`,
/// `symmetric_kwargs=None`).
#[derive(Debug, Clone, Default)]
pub struct LqeOptions {
    /// Riccati solver: `'slycot'`, `'scipy'` or `None`.
    pub method: Option<String>,
    /// `(rtol, atol)` of the symmetry checks (numpy `allclose` defaults).
    pub symmetric_tol: Option<(f64, f64)>,
}

fn check_shape(m: MatRef<'_, f64>, n: usize, k: usize, name: &str) -> Result<()> {
    if m.nrows() != n || m.ncols() != k {
        return Err(Error::Dimension(format!(
            "Incompatible dimensions of {name} matrix; expected ({n}, {k}) but found ({}, {})",
            m.nrows(),
            m.ncols()
        )));
    }
    Ok(())
}

fn check_symmetric(m: MatRef<'_, f64>, name: &str, tol: Option<(f64, f64)>) -> Result<()> {
    if m.nrows() != m.ncols() {
        return Err(Error::Dimension(format!("{name} must be a square matrix")));
    }
    // scipy.linalg.issymmetric default: exact symmetry
    let (rtol, atol) = tol.unwrap_or((0.0, 0.0));
    let sym = (0..m.nrows())
        .all(|i| (0..m.ncols()).all(|j| (m[(i, j)] - m[(j, i)]).abs() <= atol + rtol * m[(j, i)].abs()));
    if !sym {
        return Err(Error::Argument(format!("{name} must be a symmetric matrix")));
    }
    Ok(())
}

fn riccati_opts(o: &LqeOptions) -> RiccatiOptions {
    RiccatiOptions {
        stabilizing: true,
        mateqn: MateqnOptions {
            method: o.method.clone(),
            symmetric_tol: o.symmetric_tol,
        },
    }
}

type Estimate = (Mat<f64>, Mat<f64>, Vec<c64>);

fn estimator_gain(
    dico_discrete: bool,
    a: MatRef<'_, f64>,
    g: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    qn: MatRef<'_, f64>,
    rn: MatRef<'_, f64>,
    nn: Option<MatRef<'_, f64>>,
    opts: &LqeOptions,
) -> Result<Estimate> {
    if nn.is_some() {
        return Err(Error::NotImplemented(
            "cross-covariance not implemented".into(),
        ));
    }
    check_shape(qn, g.ncols(), g.ncols(), "QN")?;
    let gqg = g * qn * g.transpose();
    let (at, ct) = (a.transpose().to_owned(), c.transpose().to_owned());
    let (p, e, lt) = if dico_discrete {
        dare(at.as_ref(), ct.as_ref(), gqg.as_ref(), rn, None, None, &riccati_opts(opts))?
    } else {
        care(at.as_ref(), ct.as_ref(), gqg.as_ref(), Some(rn), None, None, &riccati_opts(opts))?
    };
    Ok((lt.transpose().to_owned(), p, e))
}

/// Purpose: Continuous-time linear quadratic estimator (Kalman-Bucy) gain (`lqe`), returning `(L, P, E)`.
/// Rationale: As python: the dual Riccati equation `care(A', C', G QN G', RN)`, `L = LT'`.
/// Constraints: a cross-covariance `NN` raises `ControlNotImplemented` as in python.
/// Reference: Req: SRS-STOCHSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/stochsys.py, lqe
pub fn lqe(
    a: MatRef<'_, f64>,
    g: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    qn: MatRef<'_, f64>,
    rn: MatRef<'_, f64>,
    nn: Option<MatRef<'_, f64>>,
    opts: &LqeOptions,
) -> Result<Estimate> {
    estimator_gain(false, a, g, c, qn, rn, nn, opts)
}

/// Purpose: `lqe(sys, QN, RN)` on a state-space system (`G = B`); discrete-time systems dispatch to [`dlqe`].
/// Rationale: python's `lqe(*args)` overload taking an LTI system first.
/// Reference: Req: SRS-STOCHSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/stochsys.py, lqe
pub fn lqe_sys(
    sys: &System,
    qn: MatRef<'_, f64>,
    rn: MatRef<'_, f64>,
    nn: Option<MatRef<'_, f64>>,
    opts: &LqeOptions,
) -> Result<Estimate> {
    let discrete = sys.as_lti().isdtime(true);
    let System::Ss(s) = sys else {
        return Err(Error::Argument(
            "LTI system must be in state space form".into(),
        ));
    };
    estimator_gain(discrete, s.a.as_ref(), s.b.as_ref(), s.c.as_ref(), qn, rn, nn, opts)
}

/// Purpose: Discrete-time linear quadratic estimator (Kalman filter) gain (`dlqe`), returning `(L, P, E)`.
/// Rationale: As python: `dare(A', C', G QN G', RN)`, `L = LT'`.
/// Reference: Req: SRS-STOCHSYS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/stochsys.py, dlqe
pub fn dlqe(
    a: MatRef<'_, f64>,
    g: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    qn: MatRef<'_, f64>,
    rn: MatRef<'_, f64>,
    nn: Option<MatRef<'_, f64>>,
    opts: &LqeOptions,
) -> Result<Estimate> {
    if nn.is_some() {
        return Err(Error::NotImplemented(
            "cross-covariance not yet implemented".into(),
        ));
    }
    estimator_gain(true, a, g, c, qn, rn, None, opts)
}

/// Purpose: `dlqe(sys, QN, RN)` on a discrete-time state-space system.
/// Rationale: python's `dlqe(*args)` overload; continuous-time systems are a `ControlArgument` error.
/// Reference: Req: SRS-STOCHSYS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/stochsys.py, dlqe
pub fn dlqe_sys(
    sys: &System,
    qn: MatRef<'_, f64>,
    rn: MatRef<'_, f64>,
    nn: Option<MatRef<'_, f64>>,
    opts: &LqeOptions,
) -> Result<Estimate> {
    if sys.as_lti().isctime(true) {
        return Err(Error::Argument(
            "dlqr() called with a continuous-time system".into(),
        ));
    }
    let System::Ss(s) = sys else {
        return Err(Error::Argument(
            "LTI system must be in state space form".into(),
        ));
    };
    dlqe(s.a.as_ref(), s.b.as_ref(), s.c.as_ref(), qn, rn, nn, opts)
}

/// Keyword arguments of [`create_estimator_iosystem`] (python defaults).
#[derive(Debug, Clone)]
pub struct EstimatorOptions {
    /// Initial covariance (default: the steady-state `lqe` covariance).
    pub p0: Option<Mat<f64>>,
    /// Disturbance input matrix (default: `B` at the disturbance indices).
    pub g: Option<Mat<f64>>,
    /// Measurement matrix when the system output is the full state.
    pub c: Option<Mat<f64>>,
    /// Inputs that are controls.
    pub control_indices: Option<IndexSpec>,
    /// Inputs that are disturbances.
    pub disturbance_indices: Option<IndexSpec>,
    /// Estimate labels (default `'xhat[{i}]'`).
    pub estimate_labels: LabelSpec,
    /// Covariance label format with `{i}` and `{j}` (default `'P[{i},{j}]'`), or a list.
    pub covariance_labels: LabelSpec,
    /// Measurement labels.
    pub measurement_labels: Option<LabelSpec>,
    /// Control labels.
    pub control_labels: Option<LabelSpec>,
    /// Estimator input labels.
    pub inputs: Option<Vec<String>>,
    /// Estimator output labels.
    pub outputs: Option<Vec<String>>,
    /// Estimator state labels.
    pub states: Option<Vec<String>>,
    /// `(rtol, atol)` of the `P0` symmetry check.
    pub symmetric_tol: Option<(f64, f64)>,
    /// Estimator name.
    pub name: Option<String>,
}

impl Default for EstimatorOptions {
    fn default() -> Self {
        EstimatorOptions {
            p0: None,
            g: None,
            c: None,
            control_indices: None,
            disturbance_indices: None,
            estimate_labels: LabelSpec::Format("xhat[{i}]".into()),
            covariance_labels: LabelSpec::Format("P[{i},{j}]".into()),
            measurement_labels: None,
            control_labels: None,
            inputs: None,
            outputs: None,
            states: None,
            symmetric_tol: None,
            name: None,
        }
    }
}

fn allclose_zero(m: &Mat<f64>) -> bool {
    (0..m.nrows()).all(|i| (0..m.ncols()).all(|j| m[(i, j)].abs() <= 1e-8))
}

fn select_cols(m: &Mat<f64>, idx: &[usize]) -> Mat<f64> {
    Mat::from_fn(m.nrows(), idx.len(), |i, j| m[(i, idx[j])])
}

fn mat_of(v: &[f64], r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| v[i * c + j])
}

/// Purpose: Create a Kalman filter I/O system for a linear system (`create_estimator_iosystem`).
/// Rationale: Same states (`xhat` and the row-major covariance `P`), inputs (measurements, then controls), prediction/correction updates and `correct` parameter (1.0 = true) as python, as a `NonlinearIOSystem`.
/// Reference: Req: SRS-STOCHSYS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/stochsys.py, create_estimator_iosystem
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021, ch. 8
pub fn create_estimator_iosystem(
    sys: &StateSpace,
    qn: MatRef<'_, f64>,
    rn: MatRef<'_, f64>,
    opts: &EstimatorOptions,
) -> Result<NonlinearIOSystem> {
    let n = sys.nstates();
    let a = sys.a.clone();
    let (ctrl_idx, dist_idx) = process_control_disturbance_indices(
        sys,
        opts.control_indices.as_ref(),
        opts.disturbance_indices.as_ref(),
    )?;
    let b = select_cols(&sys.b, &ctrl_idx);
    if !allclose_zero(&sys.d) {
        return Err(Error::NotImplemented(
            "nonzero 'D' matrix not yet implemented".into(),
        ));
    }
    let c_given = opts.c.is_some();
    let c = match &opts.c {
        Some(c) => {
            let full = sys.c.nrows() == n
                && (0..n).all(|i| (0..n).all(|j| (sys.c[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() <= 1e-8));
            if !full {
                return Err(Error::Value("System output must be full state".into()));
            }
            if c.nrows() != rn.nrows() {
                return Err(Error::Value("System output is the wrong size for C".into()));
            }
            c.clone()
        }
        None => sys.c.clone(),
    };
    let g = match &opts.g {
        Some(g) => g.clone(),
        None if dist_idx.is_empty() => sys.b.clone(),
        None => select_cols(&sys.b, &dist_idx),
    };
    check_shape(g.as_ref(), n, dist_idx.len(), "G")?;
    let p0 = match &opts.p0 {
        Some(p) => p.clone(),
        None => lqe(a.as_ref(), g.as_ref(), c.as_ref(), qn, rn, None, &LqeOptions::default())?.1,
    };
    check_symmetric(p0.as_ref(), "P0", opts.symmetric_tol)?;
    check_shape(p0.as_ref(), n, n, "P0")?;
    let estimate_labels = process_labels(
        Some(&opts.estimate_labels),
        "estimate",
        (0..n).map(|i| format!("xhat[{i}]")).collect(),
    )?;
    let outputs = opts.outputs.clone().unwrap_or_else(|| estimate_labels.clone());
    let measurement_labels = if c_given {
        process_labels(
            opts.measurement_labels.as_ref(),
            "measurement",
            (0..c.nrows()).map(|i| format!("y[{i}]")).collect(),
        )?
    } else {
        process_labels(
            opts.measurement_labels.as_ref(),
            "measurement",
            sys.output_labels().to_vec(),
        )?
    };
    let control_labels = process_labels(
        opts.control_labels.as_ref(),
        "control",
        ctrl_idx.iter().map(|&i| sys.input_labels()[i].clone()).collect(),
    )?;
    let inputs = opts
        .inputs
        .clone()
        .unwrap_or_else(|| [measurement_labels, control_labels].concat());
    if qn.nrows() != qn.ncols() {
        return Err(Error::Dimension("QN must be a square matrix".into()));
    }
    check_shape(qn, g.ncols(), g.ncols(), "QN")?;
    if rn.nrows() != rn.ncols() {
        return Err(Error::Dimension("RN must be a square matrix".into()));
    }
    check_shape(rn, c.nrows(), c.nrows(), "RN")?;
    let cov_labels: Vec<String> = match &opts.covariance_labels {
        LabelSpec::Format(f) => (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| f.replace("{i}", &i.to_string()).replace("{j}", &j.to_string()))
            .collect(),
        LabelSpec::List(v) => v.clone(),
    };
    let states = opts
        .states
        .clone()
        .unwrap_or_else(|| [estimate_labels, cov_labels].concat());
    let gqg = &g * qn * g.transpose();
    let ny = c.nrows();
    let rn = rn.to_owned();
    let discrete = sys.isdtime(true);
    let r_inv = inv(rn.as_ref())?;
    let update = move |_t: f64, x: &[f64], u: &[f64], params: &Params| -> Vec<f64> {
        let correct = params.get("correct").copied().unwrap_or(1.0) != 0.0;
        let xhat = mat_of(&x[..n], n, 1);
        let p = mat_of(&x[n..n + n * n], n, n);
        let y = mat_of(&u[..ny], ny, 1);
        let uc = mat_of(&u[ny..], u.len() - ny, 1);
        let mut dxhat = &a * &xhat + &b * &uc;
        let dp = if !discrete {
            let l = &p * c.transpose() * &r_inv;
            if correct {
                dxhat -= &l * (&c * &xhat - &y);
            }
            let mut dp = &a * &p + &p * a.transpose() + &gqg;
            if correct {
                dp -= &p * c.transpose() * &r_inv * &c * &p;
            }
            dp
        } else {
            let s = &rn + &c * &p * c.transpose();
            let apc = &a * &p * c.transpose();
            let l = solve(s.transpose(), apc.transpose())
                .map(|m| m.transpose().to_owned())
                .unwrap_or_else(|_| Mat::from_fn(n, ny, |_, _| f64::NAN));
            if correct {
                dxhat -= &l * (&c * &xhat - &y);
            }
            let mut dp = &a * &p * a.transpose() + &gqg;
            if correct {
                dp -= &l * &c * &p * a.transpose();
            }
            dp
        };
        let mut out: Vec<f64> = (0..n).map(|i| dxhat[(i, 0)]).collect();
        out.extend((0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| dp[(i, j)]));
        out
    };
    let output = move |_t: f64, x: &[f64], _u: &[f64], _p: &Params| -> Vec<f64> { x[..n].to_vec() };
    NonlinearIOSystem::new(
        Some(sysfn(update)),
        Some(sysfn(output)),
        Params::new(),
        &IoOptions {
            name: opts.name.clone(),
            inputs: Some(SignalSpec::Names(inputs)),
            outputs: Some(SignalSpec::Names(outputs)),
            states: Some(SignalSpec::Names(states)),
            dt: Some(sys.io.dt),
        },
    )
}

fn check_time(t: &[f64]) -> Result<f64> {
    if t.len() < 2 {
        return Err(Error::Value("Time vector T must have at least two points".into()));
    }
    let dt = t[1] - t[0];
    let ok = t
        .windows(2)
        .all(|w| ((w[1] - w[0]) - dt).abs() <= 1e-8 + 1e-5 * dt.abs());
    if !ok {
        return Err(Error::Value("Time values must be equally spaced.".into()));
    }
    Ok(dt)
}

/// Symmetric matrix square root via the eigendecomposition.
fn sqrtm_sym(q: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let qs = Mat::from_fn(q.nrows(), q.ncols(), |i, j| 0.5 * (q[(i, j)] + q[(j, i)]));
    let e = qs
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| Error::LinAlg(format!("{e:?}")))?;
    let (u, s) = (e.U(), e.S());
    let n = q.nrows();
    Ok(Mat::from_fn(n, n, |i, j| {
        (0..n).map(|k| u[(i, k)] * s[k].max(0.0).sqrt() * u[(j, k)]).sum()
    }))
}

/// Purpose: Generate a white noise signal with covariance `Q` (`white_noise`), using the thread RNG.
/// Rationale: As python: unit normals scaled by `1/sqrt(dt)` (`dt = T[1]-T[0]` in continuous time, 1 when `dt != 0`), multiplied by `sqrtm(Q)`.
/// Assumptions: `Q` is symmetric positive semidefinite (its symmetric square root is used); the numbers differ from numpy's generator.
/// Reference: Req: SRS-STOCHSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/stochsys.py, white_noise
pub fn white_noise(t: &[f64], q: MatRef<'_, f64>, dt: f64) -> Result<Mat<f64>> {
    white_noise_with_rng(t, q, dt, &mut rand::rng())
}

/// Purpose: [`white_noise`] with a caller-supplied random generator (for reproducible signals).
/// Rationale: Rust has no global seeded generator like numpy's; passing the RNG keeps runs repeatable.
/// Reference: Req: SRS-STOCHSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/stochsys.py, white_noise
pub fn white_noise_with_rng<R: Rng + ?Sized>(
    t: &[f64],
    q: MatRef<'_, f64>,
    dt: f64,
    rng: &mut R,
) -> Result<Mat<f64>> {
    if q.nrows() != q.ncols() {
        return Err(Error::Value("Covariance matrix Q must be square".into()));
    }
    let step = if dt != 0.0 { 1.0 } else { check_time(t)? };
    if dt != 0.0 {
        check_time(t)?;
    }
    let normal = Normal::new(0.0, 1.0 / step.sqrt())
        .map_err(|e| Error::Value(format!("{e}")))?;
    let w = Mat::from_fn(q.nrows(), t.len(), |_, _| normal.sample(rng));
    Ok(sqrtm_sym(q)? * w)
}

/// Purpose: Correlation of time signals (`correlation`), returning `(tau, R)`.
/// Rationale: Full discrete cross-correlation (`scipy.signal.correlate`) of every signal pair, scaled by `dt / (T[-1] - T[0])`; `R[j][i]` correlates `X[i]` with `Y[j]` as in python.
/// Assumptions: `R` is returned unsqueezed (`ny x nx x len(tau)`), i.e. python's `squeeze=False`; use `R[0][0]` for scalar signals.
/// Reference: Req: SRS-STOCHSYS-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/stochsys.py, correlation
pub fn correlation(
    t: &[f64],
    x: MatRef<'_, f64>,
    y: Option<MatRef<'_, f64>>,
) -> Result<(Vec<f64>, Vec<Vec<Vec<f64>>>)> {
    let y = y.unwrap_or(x);
    if t.len() != x.ncols() || t.len() != y.ncols() {
        return Err(Error::Value(
            "Signals X and Y must have same length as T".into(),
        ));
    }
    let dt = check_time(t)?;
    let (nx, ny_len) = (x.ncols(), y.ncols());
    let scale = dt / (t[t.len() - 1] - t[0]);
    let r = (0..y.nrows())
        .map(|j| {
            (0..x.nrows())
                .map(|i| {
                    (0..nx + ny_len - 1)
                        .map(|idx| {
                            let k = idx as i64 - (ny_len as i64 - 1);
                            (0..ny_len)
                                .filter_map(|m| {
                                    let a = m as i64 + k;
                                    (a >= 0 && (a as usize) < nx).then(|| x[(i, a as usize)] * y[(j, m)])
                                })
                                .sum::<f64>()
                                * scale
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let tau = (0..nx + ny_len - 1)
        .map(|idx| (idx as f64 - (ny_len as f64 - 1.0)) * dt)
        .collect();
    Ok((tau, r))
}
