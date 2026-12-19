//! Operating points and linearization (`find_operating_point`,
//! `find_eqpt`, `OperatingPoint`, `linearize`).

use super::{NlDynamics, Params, process_vector_argument};
use crate::error::{Error, Result};
use crate::iosys::{IoOptions, SignalSpec};
use crate::linalg::Mat;
use crate::optimize::{OptimizeResult, root};
use crate::statesp::StateSpace;

/// Purpose: Result of [`find_operating_point`] (`OperatingPoint`).
/// Rationale: Python's object unpacks to `(x, u[, y][, result])`; Rust exposes the fields directly. On failure `states`/`inputs`/`outputs` are `None`, as python sets them.
/// Reference: Req: SRS-NLSYS-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, OperatingPoint
#[derive(Debug, Clone, PartialEq)]
pub struct OperatingPoint {
    /// Equilibrium state.
    pub states: Option<Vec<f64>>,
    /// Equilibrium input.
    pub inputs: Option<Vec<f64>>,
    /// Output at the equilibrium.
    pub outputs: Option<Vec<f64>>,
    /// Root-finder result.
    pub result: OptimizeResult,
}

/// Purpose: Keyword arguments of [`find_operating_point`].
/// Rationale: Mirrors python's optional arguments; `None` means "not given".
/// Reference: Req: SRS-NLSYS-010, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, find_operating_point
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FindOperatingPointOptions {
    /// Desired outputs `y0`.
    pub outputs: Option<Vec<f64>>,
    /// Evaluation time.
    pub t: f64,
    /// Parameters.
    pub params: Option<Params>,
    /// Fixed input indices `iu`.
    pub input_indices: Option<Vec<usize>>,
    /// Constrained output indices `iy`.
    pub output_indices: Option<Vec<usize>>,
    /// Fixed state indices `ix`.
    pub state_indices: Option<Vec<usize>>,
    /// Constrained derivative indices `idx`.
    pub deriv_indices: Option<Vec<usize>>,
    /// Desired derivatives `dx0`.
    pub derivs: Option<Vec<f64>>,
}

/// Purpose: Find an equilibrium / operating point of a system (`find_operating_point`).
/// Rationale: Builds the same residual functions as python (state derivative, discrete-time fixed point, output targets, fixed index sets) and solves them with [`crate::optimize::root`].
/// Constraints: The root finder is Levenberg-Marquardt instead of MINPACK `hybr`; results agree at solver tolerance. A one-element `x0`/`u0` is broadcast.
/// Reference: Req: SRS-NLSYS-005, SRS-NLSYS-010, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, find_operating_point
pub fn find_operating_point(
    sys: &dyn NlDynamics,
    x0: &[f64],
    u0: Option<&[f64]>,
    opts: &FindOperatingPointOptions,
) -> Result<OperatingPoint> {
    let (ns, ni, no) = (sys.nstates(), sys.ninputs(), sys.noutputs());
    let x0 = process_vector_argument(x0, "initial_states", ns)?;
    let u0 = match u0 {
        Some(u) => Some(process_vector_argument(u, "inputs", ni)?),
        None => None,
    };
    let y0 = match &opts.outputs {
        Some(y) => Some(process_vector_argument(y, "outputs", no)?),
        None => None,
    };
    if opts.derivs.as_ref().is_some_and(|d| d.len() != ns) {
        return Err(Error::Value("length of input arguments does not match system".into()));
    }
    let p = sys.merged_params(opts.params.as_ref());
    let t = opts.t;
    let discrete = sys.isdtime(true);
    let rhs = |x: &[f64], u: &[f64]| -> Vec<f64> {
        let mut d = sys.rhs(t, x, u, &p).unwrap_or_else(|_| vec![f64::NAN; ns]);
        if discrete {
            for (di, xi) in d.iter_mut().zip(x) {
                *di -= xi;
            }
        }
        d
    };
    let out = |x: &[f64], u: &[f64]| sys.out(t, x, u, &p).unwrap_or_else(|_| vec![f64::NAN; no]);
    let none_idx = opts.input_indices.is_none()
        && opts.output_indices.is_none()
        && opts.state_indices.is_none()
        && opts.deriv_indices.is_none();
    let (x, u, result) = if none_idx {
        let u0v = u0.clone().unwrap_or_else(|| vec![0.0; ni]);
        match &y0 {
            None => {
                let r = root(&|z: &[f64]| rhs(z, &u0v), &x0);
                (r.x.clone(), u0v, r)
            }
            Some(y0) => {
                let mut z0 = x0.clone();
                z0.extend(&u0v);
                let r = root(
                    &|z: &[f64]| {
                        let (x, u) = z.split_at(ns);
                        let mut v = rhs(x, u);
                        v.extend(out(x, u).iter().zip(y0).map(|(a, b)| a - b));
                        v
                    },
                    &z0,
                );
                (r.x[..ns].to_vec(), r.x[ns..].to_vec(), r)
            }
        }
    } else {
        let uniq = |v: &Option<Vec<usize>>, n: usize, what: &str| -> Result<Option<Vec<usize>>> {
            match v {
                None => Ok(None),
                Some(v) => {
                    let mut v = v.clone();
                    v.sort_unstable();
                    v.dedup();
                    if v.iter().any(|&i| i >= n) {
                        return Err(Error::Value(format!("One or more {what} indices is invalid")));
                    }
                    Ok(Some(v))
                }
            }
        };
        let iu = uniq(&opts.input_indices, ni, "input")?.unwrap_or_default();
        let iy = uniq(&opts.output_indices, no, "output")?.unwrap_or_else(|| (0..no).collect());
        let ix = uniq(&opts.state_indices, ns, "state")?.unwrap_or_default();
        let idx = uniq(&opts.deriv_indices, ns, "deriv")?.unwrap_or_else(|| (0..ns).collect());
        let state_vars: Vec<usize> = (0..ns).filter(|i| !ix.contains(i)).collect();
        let input_vars: Vec<usize> = (0..ni).filter(|i| !iu.contains(i)).collect();
        let xb = x0.clone();
        let ub = u0.clone().unwrap_or_else(|| vec![0.0; ni]);
        let dx0 = opts.derivs.clone().unwrap_or_else(|| vec![0.0; ns]);
        let nsv = state_vars.len();
        let unpack = |z: &[f64]| {
            let (mut x, mut u) = (xb.clone(), ub.clone());
            for (k, &i) in state_vars.iter().enumerate() {
                x[i] = z[k];
            }
            for (k, &i) in input_vars.iter().enumerate() {
                u[i] = z[nsv + k];
            }
            (x, u)
        };
        let fun = |z: &[f64]| {
            let (x, u) = unpack(z);
            let dx: Vec<f64> = rhs(&x, &u).iter().zip(&dx0).map(|(a, b)| a - b).collect();
            let mut v: Vec<f64> = idx.iter().map(|&i| dx[i]).collect();
            if let Some(y0) = &y0 {
                let y = out(&x, &u);
                v.extend(iy.iter().map(|&i| y[i] - y0[i]));
            }
            v
        };
        let mut z0: Vec<f64> = state_vars.iter().map(|&i| xb[i]).collect();
        z0.extend(input_vars.iter().map(|&i| ub[i]));
        let r = root(&fun, &z0);
        let (x, u) = unpack(&r.x);
        (x, u, r)
    };
    if result.success {
        let y = out(&x, &u);
        Ok(OperatingPoint {
            states: Some(x),
            inputs: Some(u),
            outputs: Some(y),
            result,
        })
    } else {
        Ok(OperatingPoint {
            states: None,
            inputs: None,
            outputs: None,
            result,
        })
    }
}

/// Purpose: Alias of [`find_operating_point`] (`find_eqpt`).
/// Rationale: python keeps the legacy name.
/// Reference: Req: SRS-NLSYS-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, find_eqpt
pub fn find_eqpt(
    sys: &dyn NlDynamics,
    x0: &[f64],
    u0: Option<&[f64]>,
    opts: &FindOperatingPointOptions,
) -> Result<OperatingPoint> {
    find_operating_point(sys, x0, u0, opts)
}

pub(crate) fn linearize_impl<S: NlDynamics + ?Sized>(
    sys: &S,
    x0: &[f64],
    u0: &[f64],
    t: f64,
    params: Option<&Params>,
    eps: f64,
) -> Result<StateSpace> {
    let (ns, ni) = (sys.nstates(), sys.ninputs());
    let x0 = process_vector_argument(x0, "x0", ns)?;
    let u0 = if u0.is_empty() { vec![0.0; ni] } else { process_vector_argument(u0, "u0", ni)? };
    let p = sys.merged_params(params);
    let f0 = sys.rhs(t, &x0, &u0, &p)?;
    let h0 = sys.out(t, &x0, &u0, &p)?;
    let no = h0.len();
    let mut a = Mat::zeros(ns, ns);
    let mut b = Mat::zeros(ns, ni);
    let mut c = Mat::zeros(no, ns);
    let mut d = Mat::zeros(no, ni);
    for i in 0..ns {
        let mut x = x0.clone();
        x[i] += eps;
        let (f, h) = (sys.rhs(t, &x, &u0, &p)?, sys.out(t, &x, &u0, &p)?);
        for r in 0..ns {
            a[(r, i)] = (f[r] - f0[r]) / eps;
        }
        for r in 0..no {
            c[(r, i)] = (h[r] - h0[r]) / eps;
        }
    }
    for i in 0..ni {
        let mut u = u0.clone();
        u[i] += eps;
        let (f, h) = (sys.rhs(t, &x0, &u, &p)?, sys.out(t, &x0, &u, &p)?);
        for r in 0..ns {
            b[(r, i)] = (f[r] - f0[r]) / eps;
        }
        for r in 0..no {
            d[(r, i)] = (h[r] - h0[r]) / eps;
        }
    }
    StateSpace::with_options(a, b, c, d, &IoOptions::dt(sys.dt()))
}

/// Purpose: Linearize a system about an operating point (`linearize`).
/// Rationale: Forward differences with step `eps` (python default `1e-6`), so the Jacobians equal python's to rounding; `copy_names` copies signal names and appends the `linearized` name prefix/suffix.
/// Reference: Req: SRS-NLSYS-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, linearize NonlinearIOSystem.linearize
pub fn linearize(
    sys: &dyn NlDynamics,
    xeq: &[f64],
    ueq: &[f64],
    t: f64,
    params: Option<&Params>,
    eps: f64,
    copy_names: bool,
) -> Result<StateSpace> {
    let mut lin = linearize_impl(sys, xeq, ueq, t, params, eps)?;
    if copy_names {
        let name = crate::iosys::extended_system_name(sys.name(), "", "", Some("linearized"));
        IoOptions {
            name: Some(name),
            inputs: Some(SignalSpec::Names(sys.input_labels().to_vec())),
            outputs: Some(SignalSpec::Names(sys.output_labels().to_vec())),
            states: Some(SignalSpec::Names(sys.state_labels().to_vec())),
            dt: None,
        }
        .apply(&mut lin)?;
    }
    Ok(lin)
}
