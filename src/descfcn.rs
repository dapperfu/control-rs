//! Describing functions (`control/descfcn.py`).

use std::cell::Cell;
use std::f64::consts::PI;

use crate::ctrlplot::{ControlPlot, Line};
use crate::error::{Error, Result};
use crate::freqplot::{
    NyquistPlotOptions, NyquistResponseData, NyquistResponseOptions, nyquist_plot_responses,
    nyquist_response,
};
use crate::linalg::c64;
use crate::lti::{Lti, System};
use crate::optimize::{MinimizeOptions, minimize};

/// Purpose: Base interface of nonlinearities with a describing function (`DescribingFunctionNonlinearity`).
/// Rationale: A trait with python's three methods; `call` takes `&self` and stateful nonlinearities (hysteresis, backlash) keep their state in `Cell`s so they can be evaluated inside optimiser closures.
/// Reference: Req: SRS-DESCFCN-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/descfcn.py, DescribingFunctionNonlinearity
pub trait DescribingFunctionNonlinearity {
    /// Evaluate the nonlinearity at `x` (python `__call__`).
    fn call(&self, x: f64) -> f64;
    /// Analytical describing function; `NotImplemented` falls back to numerical integration.
    fn describing_function(&self, _a: f64) -> Result<c64> {
        Err(Error::NotImplemented(
            "describing function not implemented for this function".into(),
        ))
    }
    /// Static (memoryless) nonlinearity (python `_isstatic`).
    fn isstatic(&self) -> bool {
        false
    }
}

/// Helper `_f` of python's base class (used by the backlash describing function).
pub fn df_f(x: f64) -> f64 {
    if x.abs() > 1.0 {
        x.signum()
    } else {
        (x.asin() + x * (1.0 - x * x).sqrt()) * 2.0 / PI
    }
}

/// A static nonlinearity given by a function (python passes plain callables).
pub struct FnNonlinearity<F: Fn(f64) -> f64>(pub F);

impl<F: Fn(f64) -> f64> DescribingFunctionNonlinearity for FnNonlinearity<F> {
    fn call(&self, x: f64) -> f64 {
        (self.0)(x)
    }
    fn isstatic(&self) -> bool {
        true
    }
}

/// Keyword arguments of [`describing_function`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DescribingFunctionOptions {
    /// Integration points over one period (default 100).
    pub num_points: usize,
    /// Require `F(0) = 0` for `A = 0` (default true).
    pub zero_check: bool,
    /// Use the analytical describing function if available (default true).
    pub try_method: bool,
}

impl Default for DescribingFunctionOptions {
    fn default() -> Self {
        DescribingFunctionOptions { num_points: 100, zero_check: true, try_method: true }
    }
}

/// Purpose: Describing function of a nonlinearity at amplitudes `A` (`describing_function`).
/// Rationale: Analytical method when provided, else the first Fourier coefficients by rectangle-rule integration over `num_points` samples of one period, after a warm-up pass for stateful nonlinearities, exactly as python.
/// Reference: Req: SRS-DESCFCN-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/descfcn.py, describing_function
pub fn describing_function(
    f: &dyn DescribingFunctionNonlinearity,
    a: &[f64],
    opts: &DescribingFunctionOptions,
) -> Result<Vec<c64>> {
    if opts.try_method {
        match a.iter().map(|&x| f.describing_function(x)).collect::<Result<Vec<_>>>() {
            Ok(v) => return Ok(v),
            Err(Error::NotImplemented(_)) => {}
            Err(e) => return Err(e),
        }
    }
    let n = opts.num_points;
    let dtheta = 2.0 * PI / n as f64;
    let theta: Vec<f64> = (0..n).map(|k| k as f64 * dtheta).collect();
    let (sin, cos): (Vec<f64>, Vec<f64>) = theta.iter().map(|t| (t.sin(), t.cos())).unzip();
    if !f.isstatic() {
        let amin = a.iter().copied().fold(f64::INFINITY, f64::min);
        for s in &sin {
            f.call(amin * s);
        }
    }
    let mut out = Vec::with_capacity(a.len());
    for &ai in a {
        if ai == 0.0 {
            if opts.zero_check && f.call(0.0) != 0.0 {
                return Err(Error::Value("function must evaluate to zero at zero".into()));
            }
            out.push(c64::new(1.0, 0.0));
            continue;
        } else if ai < 0.0 {
            return Err(Error::Value("cannot evaluate describing function for A < 0".into()));
        }
        let scale = dtheta / PI / ai;
        let fe: Vec<f64> = sin.iter().map(|s| f.call(ai * s)).collect();
        let re: f64 = fe.iter().zip(&sin).map(|(x, y)| x * y).sum::<f64>() * scale;
        let im: f64 = fe.iter().zip(&cos).map(|(x, y)| x * y).sum::<f64>() * scale;
        out.push(c64::new(re, im));
    }
    Ok(out)
}

/// Purpose: Result of [`describing_function_response`] (`DescribingFunctionResponse`).
/// Rationale: Keeps the Nyquist response, `-1/N(A)` and the intersections `(amplitude, frequency)` with their positions; python's iteration over the object is iteration over `intersections`.
/// Reference: Req: SRS-DESCFCN-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/descfcn.py, DescribingFunctionResponse
#[derive(Debug, Clone, PartialEq)]
pub struct DescribingFunctionResponse {
    /// Nyquist response of the linear part.
    pub response: NyquistResponseData,
    /// `-1/N(A)` at the given amplitudes.
    pub n_vals: Vec<c64>,
    /// `H(j omega)` at each intersection.
    pub positions: Vec<c64>,
    /// `(amplitude, frequency)` of each intersection.
    pub intersections: Vec<(f64, f64)>,
}

impl DescribingFunctionResponse {
    /// Number of intersections.
    pub fn len(&self) -> usize {
        self.intersections.len()
    }
    /// No intersections.
    pub fn is_empty(&self) -> bool {
        self.intersections.is_empty()
    }
    /// Plot (see [`describing_function_plot`]).
    pub fn plot(&self, opts: &DescribingFunctionPlotOptions) -> Result<ControlPlot> {
        describing_function_plot(self, opts)
    }
}

/// Keyword arguments of [`describing_function_response`].
#[derive(Debug, Clone, PartialEq)]
pub struct DescribingFunctionResponseOptions {
    /// Frequencies of the Nyquist contour (`None`: default contour).
    pub omega: Option<Vec<f64>>,
    /// Refine intersections by minimising `|1 + H(j w) N(A)|^2` (default true).
    pub refine: bool,
    /// Further Nyquist options.
    pub nyquist: NyquistResponseOptions,
}

impl Default for DescribingFunctionResponseOptions {
    fn default() -> Self {
        DescribingFunctionResponseOptions { omega: None, refine: true, nyquist: Default::default() }
    }
}

/// Segment intersection of `[l1a, l1b]` and `[l2a, l2b]` (`_find_intersection`).
fn find_intersection(l1a: c64, l1b: c64, l2a: c64, l2b: c64) -> Option<(f64, f64)> {
    let (l1t, l2t, b) = (l1b - l1a, l2b - l2a, l1a - l2a);
    let det = l1t.im * l2t.re - l1t.re * l2t.im;
    if det.abs() < 1e-8 {
        return None;
    }
    let s1 = (l2t.im * b.re - l2t.re * b.im) / det;
    if !(0.0..=1.0).contains(&s1) {
        return None;
    }
    let s2 = (l1t.im * b.re - l1t.re * b.im) / det;
    if !(0.0..=1.0).contains(&s2) {
        return None;
    }
    Some((s1, s2))
}

/// Purpose: Limit cycle prediction by harmonic balance (`describing_function_response`).
/// Rationale: Intersections of the Nyquist curve of `H` with `-1/N(A)` by piecewise-linear segment intersection, refined with BFGS on `|1 + H(j w) N(A)|^2` (scipy `minimize` default), as python; no time simulation is involved.
/// Constraints: BFGS stops at gradient tolerance 1e-5 like scipy, so refined values agree with python to about 1e-6.
/// Reference: Req: SRS-DESCFCN-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/descfcn.py, describing_function_response
pub fn describing_function_response(
    h: &System,
    f: &dyn DescribingFunctionNonlinearity,
    a: &[f64],
    opts: &DescribingFunctionResponseOptions,
) -> Result<DescribingFunctionResponse> {
    let mut nopts = opts.nyquist.clone();
    if opts.omega.is_some() {
        nopts.omega = opts.omega.clone();
    }
    let response = nyquist_response(std::slice::from_ref(h), &nopts)?.0.remove(0);
    let h_omega: Vec<f64> = response.contour.iter().map(|c| c.im).collect();
    let h_vals: Vec<c64> = h.call(&response.contour)?.iter().map(|m| m[(0, 0)]).collect();
    let df = describing_function(f, a, &Default::default())?;
    let n_vals: Vec<c64> = df.iter().map(|d| -c64::new(1.0, 0.0) / d).collect();
    let (mut positions, mut intersections) = (Vec::new(), Vec::new());
    let hj = |w: f64| -> c64 { h.eval_at(c64::new(0.0, w)).map_or(c64::new(f64::NAN, f64::NAN), |m| m[(0, 0)]) };
    for i in 0..n_vals.len().saturating_sub(1) {
        for j in 0..h_vals.len().saturating_sub(1) {
            let Some((s_amp, s_om)) = find_intersection(n_vals[i], n_vals[i + 1], h_vals[j], h_vals[j + 1]) else {
                continue;
            };
            let a_guess = (1.0 - s_amp) * a[i] + s_amp * a[i + 1];
            let w_guess = (1.0 - s_om) * h_omega[j] + s_om * h_omega[j + 1];
            let (mut af, mut wf) = (a_guess, w_guess);
            if opts.refine {
                let cost = |x: &[f64]| -> f64 {
                    if x[0] < 0.0 || x[1] < 0.0 {
                        return 1.0;
                    }
                    match describing_function(f, &[x[0]], &Default::default()) {
                        Ok(d) => (c64::new(1.0, 0.0) + hj(x[1]) * d[0]).norm_sqr(),
                        Err(_) => f64::NAN,
                    }
                };
                let res = minimize(&cost, &[a_guess, w_guess], &[], &MinimizeOptions::default());
                if res.success {
                    af = res.x[0];
                    wf = res.x[1];
                }
            }
            positions.push(hj(wf));
            intersections.push((af, wf));
        }
    }
    Ok(DescribingFunctionResponse { response, n_vals, positions, intersections })
}

/// Keyword arguments of [`describing_function_plot`].
#[derive(Debug, Clone, PartialEq)]
pub struct DescribingFunctionPlotOptions {
    /// Intersection label format with `%5.2g @ %-5.2g`-style formatting (`None` disables).
    pub point_label: Option<String>,
    /// Nyquist plot options.
    pub nyquist: NyquistPlotOptions,
}

impl Default for DescribingFunctionPlotOptions {
    fn default() -> Self {
        DescribingFunctionPlotOptions { point_label: Some("%5.2g @ %-5.2g".into()), nyquist: Default::default() }
    }
}

/// Minimal printf `%[-][w].[p]g` formatting of two values.
fn format_point(fmt: &str, a: f64, w: f64) -> String {
    let mut out = String::new();
    let mut vals = [a, w].into_iter();
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let mut spec = String::new();
        while let Some(&d) = chars.peek() {
            chars.next();
            if d.is_ascii_alphabetic() {
                spec.push(d);
                break;
            }
            spec.push(d);
        }
        let left = spec.starts_with('-');
        let body = spec.trim_start_matches('-');
        let body = &body[..body.len().saturating_sub(1)];
        let (wd, pr) = body.split_once('.').unwrap_or((body, "6"));
        let wd: usize = wd.parse().unwrap_or(0);
        let pr: usize = pr.parse().unwrap_or(6);
        let v = vals.next().unwrap_or(f64::NAN);
        let s = crate::lti::fmt_g(v, pr);
        out += &if left { format!("{s:<wd$}") } else { format!("{s:>wd$}") };
    }
    out
}

/// Purpose: Describing function plot (`describing_function_plot`).
/// Rationale: Nyquist plot of the linear part plus the `-1/N(A)` curve and labelled intersection points, as python.
/// Reference: Req: SRS-DESCFCN-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/descfcn.py, describing_function_plot
pub fn describing_function_plot(
    dfresp: &DescribingFunctionResponse,
    opts: &DescribingFunctionPlotOptions,
) -> Result<ControlPlot> {
    let mut cplt = nyquist_plot_responses(std::slice::from_ref(&dfresp.response), &opts.nyquist)?;
    let ax = &mut cplt.figure.axes[0][0];
    let l = Line::new(
        dfresp.n_vals.iter().map(|c| c.re).collect(),
        dfresp.n_vals.iter().map(|c| c.im).collect(),
        "_describing_function",
        &crate::ctrlplot::get_color(None, Some(1), None),
    );
    let idx = ax.plot(l);
    cplt.lines[0][0].push(idx);
    if let Some(fmt) = &opts.point_label {
        for (p, (a, w)) in dfresp.positions.iter().zip(&dfresp.intersections) {
            ax.texts.push((p.re, p.im, format_point(fmt, *a, *w)));
        }
    }
    Ok(cplt)
}

/// Purpose: Saturation nonlinearity (`saturation_nonlinearity`).
/// Rationale: Clip to `[lb, ub]` with the analytical describing function of python.
/// Reference: Req: SRS-DESCFCN-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/descfcn.py, saturation_nonlinearity
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaturationNonlinearity {
    /// Lower bound.
    pub lb: f64,
    /// Upper bound.
    pub ub: f64,
}

/// `saturation_nonlinearity(ub=1, lb=None)`: `lb = None` gives `[-|ub|, |ub|]`.
pub fn saturation_nonlinearity(ub: f64, lb: Option<f64>) -> SaturationNonlinearity {
    let (lb, ub) = match lb {
        None => (-ub.abs(), ub.abs()),
        Some(l) => (l, ub),
    };
    SaturationNonlinearity { lb, ub }
}

impl DescribingFunctionNonlinearity for SaturationNonlinearity {
    fn call(&self, x: f64) -> f64 {
        x.max(self.lb).min(self.ub)
    }
    fn isstatic(&self) -> bool {
        true
    }
    fn describing_function(&self, a: f64) -> Result<c64> {
        if a < 0.0 {
            return Err(Error::Value("cannot evaluate describing function for A < 0".into()));
        }
        if self.lb <= a && a <= self.ub {
            return Ok(c64::new(1.0, 0.0));
        }
        let (al, be) = ((self.ub / a).asin(), (-self.lb / a).asin());
        Ok(c64::new(((al + be).sin() * (al - be).cos() + (al + be)) / PI, 0.0))
    }
}

/// Purpose: Relay with hysteresis (`relay_hysteresis_nonlinearity`).
/// Rationale: Output `+-b`, switching at `+-c`; the branch is state kept in a `Cell`.
/// Reference: Req: SRS-DESCFCN-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/descfcn.py, relay_hysteresis_nonlinearity
#[derive(Debug, Clone, PartialEq)]
pub struct RelayHysteresisNonlinearity {
    /// Relay output value.
    pub b: f64,
    /// Hysteresis half-width.
    pub c: f64,
    branch: Cell<i8>,
}

/// `relay_hysteresis_nonlinearity(b, c)` (starts on the lower branch).
pub fn relay_hysteresis_nonlinearity(b: f64, c: f64) -> RelayHysteresisNonlinearity {
    RelayHysteresisNonlinearity { b, c, branch: Cell::new(-1) }
}

impl DescribingFunctionNonlinearity for RelayHysteresisNonlinearity {
    fn call(&self, x: f64) -> f64 {
        if x > self.c {
            self.branch.set(1);
            self.b
        } else if x < -self.c {
            self.branch.set(-1);
            -self.b
        } else if self.branch.get() == -1 {
            -self.b
        } else {
            self.b
        }
    }
    fn describing_function(&self, a: f64) -> Result<c64> {
        if a < 0.0 {
            return Err(Error::Value("cannot evaluate describing function for A < 0".into()));
        }
        if a < self.c {
            return Ok(c64::new(f64::NAN, 0.0));
        }
        Ok(c64::new(
            4.0 * self.b * (1.0 - (self.c / a).powi(2)).sqrt() / (a * PI),
            -4.0 * self.b * self.c / (PI * a * a),
        ))
    }
}

/// Purpose: Friction-dominated backlash (`friction_backlash_nonlinearity`).
/// Rationale: Output follows the input after a dead band of width `b`; the centre position is state kept in a `Cell`.
/// Reference: Req: SRS-DESCFCN-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/descfcn.py, friction_backlash_nonlinearity
#[derive(Debug, Clone, PartialEq)]
pub struct FrictionBacklashNonlinearity {
    /// Backlash distance.
    pub b: f64,
    center: Cell<f64>,
}

/// `friction_backlash_nonlinearity(b)` (centre starts at 0).
pub fn friction_backlash_nonlinearity(b: f64) -> FrictionBacklashNonlinearity {
    FrictionBacklashNonlinearity { b, center: Cell::new(0.0) }
}

impl DescribingFunctionNonlinearity for FrictionBacklashNonlinearity {
    fn call(&self, x: f64) -> f64 {
        let c = self.center.get();
        if x - c > self.b / 2.0 {
            self.center.set(x - self.b / 2.0);
        } else if x - c < -self.b / 2.0 {
            self.center.set(x + self.b / 2.0);
        }
        self.center.get()
    }
    fn describing_function(&self, a: f64) -> Result<c64> {
        if a < 0.0 {
            return Err(Error::Value("cannot evaluate describing function for A < 0".into()));
        }
        if a <= self.b / 2.0 {
            return Ok(c64::new(0.0, 0.0));
        }
        Ok(c64::new(
            (1.0 + df_f(1.0 - self.b / a)) / 2.0,
            -(2.0 * self.b / a - (self.b / a).powi(2)) / PI,
        ))
    }
}
