//! Step response characteristics (`step_info`).

use super::simulate::{StepResponseOptions, step_response};
use crate::error::{Error, Result};
use crate::lti::System;

/// Purpose: Step response characteristics of one input/output channel (python dict returned by `step_info`).
/// Rationale: Named fields instead of dict keys; values follow python (NaN/inf when undefined).
/// Reference: Req: SRS-TIMERESP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, step_info
#[allow(non_snake_case)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepInfo {
    /// Time from 10% to 90% of the steady-state value.
    pub RiseTime: f64,
    /// Time to enter the settling band.
    pub SettlingTime: f64,
    /// Minimum value after rise time.
    pub SettlingMin: f64,
    /// Maximum value after rise time.
    pub SettlingMax: f64,
    /// Percentage overshoot.
    pub Overshoot: f64,
    /// Percentage undershoot.
    pub Undershoot: f64,
    /// Absolute peak value.
    pub Peak: f64,
    /// Time of the peak.
    pub PeakTime: f64,
    /// Steady-state value.
    pub SteadyStateValue: f64,
}

impl StepInfo {
    /// Look up a value by python dict key.
    pub fn get(&self, key: &str) -> Option<f64> {
        Some(match key {
            "RiseTime" => self.RiseTime,
            "SettlingTime" => self.SettlingTime,
            "SettlingMin" => self.SettlingMin,
            "SettlingMax" => self.SettlingMax,
            "Overshoot" => self.Overshoot,
            "Undershoot" => self.Undershoot,
            "Peak" => self.Peak,
            "PeakTime" => self.PeakTime,
            "SteadyStateValue" => self.SteadyStateValue,
            _ => return None,
        })
    }
}

/// Purpose: Result of `step_info`: one record for SISO data, a `[output][input]` table otherwise.
/// Rationale: Mirrors python returning a dict or a list of lists of dicts.
/// Reference: Req: SRS-TIMERESP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, step_info
#[derive(Debug, Clone, PartialEq)]
pub enum StepInfoResult {
    /// SISO result.
    Siso(StepInfo),
    /// MIMO result indexed `[output][input]`.
    Mimo(Vec<Vec<StepInfo>>),
}

impl StepInfoResult {
    /// The SISO record (errors for MIMO results).
    pub fn siso(&self) -> Result<&StepInfo> {
        match self {
            StepInfoResult::Siso(s) => Ok(s),
            StepInfoResult::Mimo(_) => Err(Error::Value("step_info result is MIMO".into())),
        }
    }
    /// Record for `(output, input)`; SISO results accept `(0, 0)`.
    pub fn at(&self, i: usize, j: usize) -> Result<&StepInfo> {
        match self {
            StepInfoResult::Siso(s) if i == 0 && j == 0 => Ok(s),
            StepInfoResult::Mimo(m) => m
                .get(i)
                .and_then(|r| r.get(j))
                .ok_or_else(|| Error::Index(format!("index ({i}, {j}) out of range"))),
            _ => Err(Error::Index(format!("index ({i}, {j}) out of range"))),
        }
    }
}

/// Purpose: Keyword arguments of [`step_info`].
/// Rationale: Defaults equal python (`SettlingTimeThreshold=0.02`, `RiseTimeLimits=(0.1, 0.9)`).
/// Reference: Req: SRS-TIMERESP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, step_info
#[allow(non_snake_case)]
#[derive(Debug, Clone, PartialEq)]
pub struct StepInfoOptions {
    /// Number of time points when computing the time vector.
    pub timepts_num: Option<usize>,
    /// Steady-state value(s) `[output][input]` (None = DC gain or last sample).
    pub final_output: Option<Vec<Vec<f64>>>,
    /// Settling band.
    pub SettlingTimeThreshold: f64,
    /// Rise-time limits.
    pub RiseTimeLimits: (f64, f64),
    /// Parameters.
    pub params: Option<Vec<(String, f64)>>,
}

impl Default for StepInfoOptions {
    fn default() -> Self {
        StepInfoOptions {
            timepts_num: None,
            final_output: None,
            SettlingTimeThreshold: 0.02,
            RiseTimeLimits: (0.1, 0.9),
            params: None,
        }
    }
}

fn channel_info(t: &[f64], yout: &[f64], inf: f64, o: &StepInfoOptions) -> Result<StepInfo> {
    let mut r = StepInfo {
        RiseTime: f64::NAN,
        SettlingTime: f64::NAN,
        SettlingMin: f64::NAN,
        SettlingMax: f64::NAN,
        Peak: f64::INFINITY,
        PeakTime: f64::INFINITY,
        Undershoot: f64::NAN,
        Overshoot: f64::NAN,
        SteadyStateValue: f64::NAN,
    };
    if !inf.is_finite() {
        return Ok(r);
    }
    let sgn = if inf > 0.0 {
        1.0
    } else if inf < 0.0 {
        -1.0
    } else {
        0.0
    };
    let first = |lim: f64| -> Result<usize> {
        yout.iter()
            .position(|&y| sgn * (y - lim * inf) >= 0.0)
            .ok_or_else(|| Error::Index("index 0 is out of bounds for axis 0 with size 0".into()))
    };
    let lo = first(o.RiseTimeLimits.0)?;
    let up = first(o.RiseTimeLimits.1)?;
    r.RiseTime = t[up] - t[lo];
    let settled = yout
        .iter()
        .rposition(|&y| (y / inf - 1.0).abs() >= o.SettlingTimeThreshold)
        .map_or(0, |k| k + 1);
    if settled < t.len() {
        r.SettlingTime = t[settled];
    }
    let tail = &yout[up..];
    r.SettlingMin = tail.iter().copied().fold(f64::INFINITY, f64::min).min(inf);
    r.SettlingMax = tail.iter().copied().fold(f64::NEG_INFINITY, f64::max).max(inf);
    let y_os = yout.iter().map(|y| sgn * y).fold(f64::NEG_INFINITY, f64::max);
    let dy_os = y_os.abs() - inf.abs();
    r.Overshoot = if dy_os > 0.0 { (100.0 * dy_os / inf).abs() } else { 0.0 };
    // argmin of sgn*y (first occurrence)
    let mut k_us = 0;
    for (k, y) in yout.iter().enumerate() {
        if sgn * y < sgn * yout[k_us] {
            k_us = k;
        }
    }
    let y_us = yout[k_us];
    r.Undershoot = if sgn * y_us < 0.0 { -100.0 * y_us / inf } else { 0.0 };
    let mut kp = 0;
    for (k, y) in yout.iter().enumerate() {
        if y.abs() > yout[kp].abs() {
            kp = k;
        }
    }
    r.Peak = yout[kp].abs();
    r.PeakTime = t[kp];
    r.SteadyStateValue = inf;
    Ok(r)
}

fn table(t: &[f64], y: &[Vec<Vec<f64>>], inf: &[Vec<f64>], o: &StepInfoOptions) -> Result<Vec<Vec<StepInfo>>> {
    y.iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, yy)| {
                    let v = inf
                        .get(i)
                        .and_then(|r| r.get(j))
                        .copied()
                        .ok_or_else(|| Error::Index("final_output has the wrong shape".into()))?;
                    channel_info(t, yy, v, o)
                })
                .collect()
        })
        .collect()
}

/// Purpose: Step response characteristics (rise time, settling time, etc).
/// Rationale: Same definitions as python (and MATLAB `stepinfo`); the steady-state value defaults to the DC gain.
/// Reference: Req: SRS-TIMERESP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, step_info
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
pub fn step_info(sys: &System, timepts: Option<&[f64]>, o: &StepInfoOptions) -> Result<StepInfoResult> {
    let resp = step_response(
        sys,
        timepts,
        &StepResponseOptions {
            timepts_num: o.timepts_num,
            squeeze: Some(false),
            params: o.params.clone(),
            ..Default::default()
        },
    )?;
    let y = resp.y.to_vec3()?;
    let inf: Vec<Vec<f64>> = match &o.final_output {
        Some(f) if !f.is_empty() => f.clone(),
        _ => {
            let g = sys.as_lti().dcgain()?;
            (0..g.nrows()).map(|i| (0..g.ncols()).map(|j| g[(i, j)]).collect()).collect()
        }
    };
    let tab = table(&resp.t, &y, &inf, o)?;
    let lti = sys.as_lti();
    if lti.ninputs() == 1 && lti.noutputs() == 1 {
        Ok(StepInfoResult::Siso(tab[0][0]))
    } else {
        Ok(StepInfoResult::Mimo(tab))
    }
}

/// Purpose: `step_info` applied to time response data instead of a system.
/// Rationale: Python accepts a 1-D (SISO) or 3-D `[output][input][time]` array plus a time vector; the steady state defaults to the last sample.
/// Reference: Req: SRS-TIMERESP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, step_info
pub fn step_info_data(y: &[Vec<Vec<f64>>], timepts: &[f64], siso: bool, o: &StepInfoOptions) -> Result<StepInfoResult> {
    let errmsg = "For time response data, a matching time vector must be given";
    if y.iter().flatten().any(|r| r.len() != timepts.len()) {
        return Err(Error::Value(errmsg.into()));
    }
    let inf: Vec<Vec<f64>> = match &o.final_output {
        Some(f) if !f.is_empty() => f.clone(),
        _ => y.iter().map(|r| r.iter().map(|c| *c.last().unwrap_or(&f64::NAN)).collect()).collect(),
    };
    let tab = table(timepts, y, &inf, o)?;
    if siso {
        Ok(StepInfoResult::Siso(tab[0][0]))
    } else {
        Ok(StepInfoResult::Mimo(tab))
    }
}

/// SISO convenience form of [`step_info_data`] for a 1-D response.
pub fn step_info_siso_data(y: &[f64], timepts: &[f64], o: &StepInfoOptions) -> Result<StepInfo> {
    match step_info_data(&[vec![y.to_vec()]], timepts, true, o)? {
        StepInfoResult::Siso(s) => Ok(s),
        StepInfoResult::Mimo(_) => unreachable!(),
    }
}
