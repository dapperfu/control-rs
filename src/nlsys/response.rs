//! Simulation of nonlinear systems (`input_output_response`).

use super::{NlDynamics, Params, process_vector_argument};
use crate::error::{Error, Result};
use crate::iosys::Timebase;
use crate::ode::{SolveIvpOptions, solve_ivp};

/// Purpose: Keyword arguments of [`input_output_response`].
/// Rationale: Mirrors python's `params`, `ignore_errors`, `solve_ivp_kwargs` and `evaluation_times` (default: the input time points).
/// Reference: Req: SRS-NLSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, input_output_response
#[derive(Debug, Clone, Default)]
pub struct IoResponseOptions {
    /// Parameter overrides.
    pub params: Option<Params>,
    /// Return a result instead of an error when the integrator fails.
    pub ignore_errors: bool,
    /// Integrator settings (method, rtol, atol, ...); `t_eval` is ignored, use `evaluation_times`.
    pub solve_ivp: SolveIvpOptions,
    /// Output times (`None` → `timepts`).
    pub evaluation_times: Option<Vec<f64>>,
}

/// Purpose: Time response of a nonlinear simulation (the `TimeResponseData` fields python fills in `input_output_response`).
/// Rationale: Rows are signals and columns are times (python's non-transposed, non-squeezed layout).
/// Reference: Req: SRS-NLSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, input_output_response (TimeResponseData)
#[derive(Debug, Clone, PartialEq)]
pub struct InputOutputResponse {
    /// Time points.
    pub time: Vec<f64>,
    /// Outputs, `outputs[i][k]`.
    pub outputs: Vec<Vec<f64>>,
    /// States, `states[i][k]`.
    pub states: Vec<Vec<f64>>,
    /// Inputs, `inputs[i][k]`.
    pub inputs: Vec<Vec<f64>>,
    /// Whether the integration succeeded.
    pub success: bool,
    /// Integrator failure message.
    pub message: Option<String>,
    /// System name.
    pub sysname: String,
    /// Input labels.
    pub input_labels: Vec<String>,
    /// Output labels.
    pub output_labels: Vec<String>,
    /// State labels.
    pub state_labels: Vec<String>,
    /// Whether the system is SISO.
    pub issiso: bool,
}

/// Purpose: Simulate an input/output system (`input_output_response`).
/// Rationale: Continuous-time systems are integrated with the scipy-compatible `ode::solve_ivp` and the input is linearly interpolated between time points (python's `ufun`); discrete-time systems are iterated step by step.
/// Assumptions: `inputs` has one row per system input, each of length `timepts.len()` or 1 (constant); a single row is broadcast to every input.
/// Reference: Req: SRS-NLSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, input_output_response
pub fn input_output_response(
    sys: &dyn NlDynamics,
    timepts: &[f64],
    inputs: &[Vec<f64>],
    initial_state: &[f64],
    opts: &IoResponseOptions,
) -> Result<InputOutputResponse> {
    let nt = timepts.len();
    if nt == 0 {
        return Err(Error::Value("timepts must contain at least one point".into()));
    }
    let ni = sys.ninputs();
    let row = |r: &Vec<f64>| -> Result<Vec<f64>> {
        match r.len() {
            1 => Ok(vec![r[0]; nt]),
            n if n == nt => Ok(r.clone()),
            _ => Err(Error::Value(format!(
                "Parameter `U`: Wrong shape (rows, columns): ({}, {}); expected ({ni}, {nt})",
                inputs.len(),
                r.len()
            ))),
        }
    };
    let u: Vec<Vec<f64>> = if inputs.is_empty() {
        vec![vec![0.0; nt]; ni]
    } else if inputs.len() == 1 && ni != 1 {
        let r = row(&inputs[0])?;
        if inputs[0].len() != 1 && ni != 0 {
            return Err(Error::Value(format!(
                "Parameter `U`: Wrong shape (rows, columns): (1, {nt}); expected ({ni}, {nt})"
            )));
        }
        vec![r; ni]
    } else if inputs.len() == ni {
        inputs.iter().map(row).collect::<Result<_>>()?
    } else {
        return Err(Error::Value(format!(
            "Parameter `U`: Wrong shape (rows, columns): ({}, ?); expected ({ni}, {nt})",
            inputs.len()
        )));
    };
    let ns = sys.nstates();
    let x0 = process_vector_argument(initial_state, "X0", ns)?;
    let p = sys.merged_params(opts.params.as_ref());
    let ufun = |t: f64| -> Vec<f64> {
        if nt == 1 {
            return u.iter().map(|r| r[0]).collect();
        }
        let pos = timepts.partition_point(|&v| v < t);
        let idx = pos.clamp(1, nt - 1);
        let dt = (t - timepts[idx - 1]) / (timepts[idx] - timepts[idx - 1]);
        u.iter().map(|r| r[idx - 1] * (1.0 - dt) + r[idx] * dt).collect()
    };
    let t_eval = opts.evaluation_times.clone().unwrap_or_else(|| timepts.to_vec());
    let finish = |time: Vec<f64>, states: Vec<Vec<f64>>, success: bool, message: Option<String>| -> Result<InputOutputResponse> {
        let mut uout = vec![vec![0.0; time.len()]; ni];
        let mut yout = vec![vec![0.0; time.len()]; sys.noutputs()];
        for (k, &t) in time.iter().enumerate() {
            let uk = ufun(t);
            let xk: Vec<f64> = (0..ns).map(|i| states[i][k]).collect();
            let yk = sys.out(t, &xk, &uk, &p)?;
            if yk.len() != sys.noutputs() {
                return Err(Error::Value(format!(
                    "inconsistent size of outputs; system specified {}, output function returned {}",
                    sys.noutputs(),
                    yk.len()
                )));
            }
            for i in 0..ni {
                uout[i][k] = uk[i];
            }
            for (i, y) in yk.into_iter().enumerate() {
                yout[i][k] = y;
            }
        }
        Ok(InputOutputResponse {
            time,
            outputs: yout,
            states,
            inputs: uout,
            success,
            message,
            sysname: sys.name().to_string(),
            input_labels: sys.input_labels().to_vec(),
            output_labels: sys.output_labels().to_vec(),
            state_labels: sys.state_labels().to_vec(),
            issiso: sys.issiso(),
        })
    };
    if ns == 0 {
        return finish(t_eval.clone(), vec![], true, None);
    }
    match sys.dt() {
        Timebase::Continuous | Timebase::Unspecified => {
            let mut so = opts.solve_ivp.clone();
            so.t_eval = Some(t_eval);
            let mut err = None;
            let soln = solve_ivp(
                |t, x| match sys.rhs(t, x, &ufun(t), &p) {
                    Ok(v) => v,
                    Err(e) => {
                        err.get_or_insert(e);
                        vec![f64::NAN; ns]
                    }
                },
                (timepts[0], timepts[nt - 1]),
                &x0,
                &so,
            )?;
            if let Some(e) = err {
                return Err(e);
            }
            let message = if soln.success {
                None
            } else {
                let m = format!("solve_ivp failed: {}", soln.message);
                if !opts.ignore_errors {
                    return Err(Error::Value(m));
                }
                Some(m)
            };
            finish(soln.t, soln.y, soln.success, message)
        }
        dt => {
            if t_eval.len() > 1 {
                let step = t_eval[1] - t_eval[0];
                if t_eval.windows(2).any(|w| ((w[1] - w[0]) - step).abs() > 1e-8 + 1e-5 * step.abs()) {
                    return Err(Error::Value(
                        "parameter `t_eval`: time values must be equally spaced".into(),
                    ));
                }
                if let Timebase::Discrete(ts) = dt {
                    if (step - ts).abs() > 1e-8 + 1e-5 * ts.abs() {
                        return Err(Error::Value("Time steps `T` must be equal to sampling time".into()));
                    }
                }
            }
            let mut x = x0;
            let mut states = vec![vec![0.0; t_eval.len()]; ns];
            for (k, &t) in t_eval.iter().enumerate() {
                for i in 0..ns {
                    states[i][k] = x[i];
                }
                x = sys.rhs(t, &x, &ufun(t), &p)?;
            }
            finish(t_eval.clone(), states, true, None)
        }
    }
}

fn rows_to_ndarray(rows: &[Vec<f64>], nt: usize) -> crate::timeresp::NdArray {
    crate::timeresp::NdArray { shape: vec![rows.len(), nt], data: rows.iter().flatten().copied().collect() }
}

impl InputOutputResponse {
    /// Purpose: Express a nonlinear simulation result as the common `TimeResponseData` python returns from `input_output_response`.
    /// Rationale: The simulator keeps its row-per-signal layout; this conversion fills the same TimeResponseData fields python sets (labels, sysname, title, issiso, success, message), so nonlinear and linear responses share one type for plotting and post-processing.
    /// Reference: Req: SRS-NLSYS-004, SRS-TIMERESP-006, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/nlsys.py, input_output_response (return TimeResponseData(...))
    pub fn to_time_response_data(&self) -> Result<crate::timeresp::TimeResponseData> {
        use crate::timeresp::{TimeResponseData, TimeResponseDataOptions};
        let nt = self.time.len();
        let opts = TimeResponseDataOptions {
            states: Some(rows_to_ndarray(&self.states, nt)),
            inputs: Some(rows_to_ndarray(&self.inputs, nt)),
            issiso: Some(self.issiso),
            output_labels: Some(self.output_labels.clone()),
            state_labels: Some(self.state_labels.clone()),
            input_labels: Some(self.input_labels.clone()),
            title: Some(format!("Input/output response for {}", self.sysname)),
            sysname: Some(self.sysname.clone()),
            success: self.success,
            message: self.message.clone(),
            ..Default::default()
        };
        TimeResponseData::new(self.time.clone(), rows_to_ndarray(&self.outputs, nt), opts)
    }
}

impl TryFrom<InputOutputResponse> for crate::timeresp::TimeResponseData {
    type Error = Error;
    /// Purpose: `TryFrom` form of [`InputOutputResponse::to_time_response_data`].
    /// Rationale: Lets callers write `TimeResponseData::try_from(resp)?`.
    /// Reference: Req: SRS-NLSYS-004, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/nlsys.py, input_output_response
    fn try_from(r: InputOutputResponse) -> Result<Self> {
        r.to_time_response_data()
    }
}
