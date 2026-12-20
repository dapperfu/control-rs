//! State-space systems (`control/statesp.py`).
//!
//! * [`mod.rs`](self): the [`StateSpace`] type, construction, evaluation,
//!   poles/zeros and representations.
//! * [`ops`]: arithmetic, feedback, LFT, append and indexing.
//! * [`convert`]: sampling, minimal realization, ss/tf conversion.
//! * [`factory`]: python factory functions (`ss`, `rss`, `drss`, ...).
//! * [`licsys`]: `LinearICSystem`.

mod convert;
mod factory;
mod licsys;
mod ops;

pub use convert::{SampleMethod, cont2discrete, tf2ss_siso};
pub use factory::*;
pub use licsys::LinearICSystem;

use crate::config;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, IoOptions, IoSignals, SignalSpec, Timebase};
use crate::linalg::{
    CMat, Mat, MatRef, c64, eigvals, eigvals_generalized, np_array_repr, np_array_str,
    to_complex,
};
use crate::lti::Lti;

/// Purpose: Linear system in state-space form `dx = A x + B u, y = C x + D u` (`StateSpace`).
/// Rationale: Plain matrices plus the shared [`IoSignals`] record; every operation returns a new system, as python does.
/// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, StateSpace
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
#[derive(Debug, Clone, PartialEq)]
pub struct StateSpace {
    /// Dynamics matrix (`n x n`).
    pub a: Mat<f64>,
    /// Input matrix (`n x m`).
    pub b: Mat<f64>,
    /// Output matrix (`p x n`).
    pub c: Mat<f64>,
    /// Feedthrough matrix (`p x m`).
    pub d: Mat<f64>,
    /// Names and timebase.
    pub io: IoSignals,
}

fn check_shape(m: MatRef<'_, f64>, r: usize, c: usize, name: &str) -> Result<()> {
    if m.nrows() != r || m.ncols() != c {
        return Err(Error::Value(format!(
            "{name} is the wrong shape; expected ({r}, {c}); got ({}, {})",
            m.nrows(),
            m.ncols()
        )));
    }
    Ok(())
}

impl StateSpace {
    /// `StateSpace(A, B, C, D)` with the default timebase (unspecified for
    /// static gains, `config.defaults['control.default_dt']` otherwise).
    pub fn new(a: Mat<f64>, b: Mat<f64>, c: Mat<f64>, d: Mat<f64>) -> Result<Self> {
        Self::with_options(a, b, c, d, &IoOptions::default())
    }

    /// `StateSpace(A, B, C, D, dt)`.
    pub fn new_dt(
        a: Mat<f64>,
        b: Mat<f64>,
        c: Mat<f64>,
        d: Mat<f64>,
        dt: Timebase,
    ) -> Result<Self> {
        Self::with_options(a, b, c, d, &IoOptions::dt(dt))
    }

    /// `StateSpace(A, B, C, D, dt=..., name=..., inputs=..., ...)`.
    ///
    /// Shape rules follow `_ssmatrix`/python: a `0x0` or zero `1x1` `D`
    /// becomes a zero `p x m` matrix; an empty `B`/`C` takes its width from `D`.
    pub fn with_options(
        a: Mat<f64>,
        b: Mat<f64>,
        c: Mat<f64>,
        d: Mat<f64>,
        opts: &IoOptions,
    ) -> Result<Self> {
        let n = a.nrows();
        if a.ncols() != n {
            return Err(Error::Value(format!(
                "A must be square; got ({}, {})",
                a.nrows(),
                a.ncols()
            )));
        }
        let mut b = b;
        let mut c = c;
        let mut d = d;
        // python accepts 1-D B / C given as a row / column
        if n > 0 && b.nrows() == 1 && b.ncols() == n && n != 1 {
            b = b.transpose().to_owned();
        }
        if n > 0 && c.ncols() == 1 && c.nrows() == n && n != 1 {
            c = c.transpose().to_owned();
        }
        let d_zero_scalar = (d.nrows() == 0 && d.ncols() == 0)
            || (d.nrows() == 1 && d.ncols() == 1 && d[(0, 0)] == 0.0);
        if d_zero_scalar && b.ncols() > 0 && c.nrows() > 0 {
            d = Mat::zeros(c.nrows(), b.ncols());
        }
        if d.nrows() * d.ncols() > 0 && b.nrows() * b.ncols() == 0 {
            b = Mat::zeros(0, d.ncols());
        }
        if d.nrows() * d.ncols() > 0 && c.nrows() * c.ncols() == 0 {
            c = Mat::zeros(d.nrows(), 0);
        }
        let (m, p) = (b.ncols(), c.nrows());
        check_shape(b.as_ref(), n, m, "B")?;
        check_shape(c.as_ref(), p, n, "C")?;
        check_shape(d.as_ref(), p, m, "D")?;
        let static_ = n == 0;
        let dt = match opts.dt {
            Some(dt) => dt,
            None if static_ => Timebase::Unspecified,
            None => Timebase::default_dt(),
        };
        let mut io = IoSignals::new(m, p, n, dt);
        if let Some(name) = &opts.name {
            io.name = crate::iosys::name_or_default(Some(name), None)?;
        }
        let mut sys = StateSpace { a, b, c, d, io };
        IoOptions {
            name: None,
            dt: None,
            ..opts.clone()
        }
        .apply(&mut sys)?;
        if config::get_bool("statesp.remove_useless_states").unwrap_or(false) {
            sys.remove_useless_states();
        }
        Ok(sys)
    }

    /// Static gain system `y = D u` (no states, unspecified timebase).
    pub fn static_gain(d: Mat<f64>, dt: Option<Timebase>) -> Result<Self> {
        let (p, m) = (d.nrows(), d.ncols());
        Self::with_options(
            Mat::zeros(0, 0),
            Mat::zeros(0, m),
            Mat::zeros(p, 0),
            d,
            &IoOptions {
                dt,
                ..Default::default()
            },
        )
    }

    /// Builder: set the system name.
    pub fn with_name(mut self, name: &str) -> Result<Self> {
        self.set_name(name)?;
        Ok(self)
    }
    /// Builder: set input labels.
    pub fn with_inputs(mut self, inputs: impl Into<SignalSpec>) -> Result<Self> {
        self.set_inputs(inputs.into(), "u")?;
        Ok(self)
    }
    /// Builder: set output labels.
    pub fn with_outputs(mut self, outputs: impl Into<SignalSpec>) -> Result<Self> {
        self.set_outputs(outputs.into(), "y")?;
        Ok(self)
    }
    /// Builder: set state labels.
    pub fn with_states(mut self, states: impl Into<SignalSpec>) -> Result<Self> {
        self.set_states(states.into(), "x")?;
        Ok(self)
    }
    /// Builder: set the timebase.
    pub fn with_dt(mut self, dt: Timebase) -> Self {
        self.io.dt = dt;
        self
    }

    /// Internal constructor that keeps generic names and skips shape fixing.
    pub(crate) fn raw(
        a: Mat<f64>,
        b: Mat<f64>,
        c: Mat<f64>,
        d: Mat<f64>,
        dt: Timebase,
    ) -> Result<Self> {
        Self::with_options(a, b, c, d, &IoOptions::dt(dt))
    }

    /// Remove states that have no effect on the I/O dynamics
    /// (`_remove_useless_states`).
    pub fn remove_useless_states(&mut self) {
        let n = self.a.nrows();
        let zero_row = |m: &Mat<f64>, i: usize| (0..m.ncols()).all(|j| m[(i, j)] == 0.0);
        let zero_col = |m: &Mat<f64>, j: usize| (0..m.nrows()).all(|i| m[(i, j)] == 0.0);
        let keep: Vec<usize> = (0..n)
            .filter(|&i| {
                let u1 = zero_row(&self.a, i) && zero_row(&self.b, i);
                let u2 = zero_col(&self.a, i) && zero_col(&self.c, i);
                !(u1 || u2)
            })
            .collect();
        if keep.len() == n {
            return;
        }
        let all_m: Vec<usize> = (0..self.b.ncols()).collect();
        let all_p: Vec<usize> = (0..self.c.nrows()).collect();
        self.a = crate::linalg::select(self.a.as_ref(), &keep, &keep);
        self.b = crate::linalg::select(self.b.as_ref(), &keep, &all_m);
        self.c = crate::linalg::select(self.c.as_ref(), &all_p, &keep);
        self.io.states = keep.iter().map(|&i| self.io.states[i].clone()).collect();
    }

    /// Evaluate the transfer matrix at complex points (`horner`).
    ///
    /// A singular `xI - A` gives `nan` if `x` is a zero of the system and
    /// `inf + nan j` otherwise, as python does.
    pub fn horner(&self, x: &[c64]) -> Result<Vec<CMat>> {
        let (n, p, m) = (self.a.nrows(), self.c.nrows(), self.b.ncols());
        let d = to_complex(self.d.as_ref());
        if n == 0 {
            return Ok(x.iter().map(|_| d.clone()).collect());
        }
        /* Hessenberg reduction once, O(n^2 m) per point */
        let ev = crate::linalg_fast::HessenbergEvaluator::new(
            self.a.as_ref(),
            self.b.as_ref(),
            self.c.as_ref(),
            self.d.as_ref(),
        );
        // Reference: Req: SRS-LTI-010, SRS-LTI-011, plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md
        // Points are independent, so they are evaluated on rayon's pool; below
        // PAR_MIN_STATES the per-point work is too small to repay the threading.
        const PAR_MIN_STATES: usize = 32;
        let evals: Vec<Option<CMat>> = if n >= PAR_MIN_STATES && x.len() > 1 {
            use rayon::prelude::*;
            x.par_iter().map(|&s| ev.eval(s)).collect()
        } else {
            x.iter().map(|&s| ev.eval(s)).collect()
        };
        let mut zeros_cache: Option<Vec<c64>> = None;
        x.iter()
            .zip(evals)
            .map(|(&s, g)| {
                match g.ok_or(()) {
                    Ok(g) => Ok(g),
                    Err(_) => {
                        if zeros_cache.is_none() {
                            zeros_cache = Some(self.zeros().unwrap_or_default());
                        }
                        let is_zero = zeros_cache.as_ref().is_some_and(|z| z.contains(&s));
                        let v = if is_zero {
                            c64::new(f64::NAN, f64::NAN)
                        } else {
                            c64::new(f64::INFINITY, f64::NAN)
                        };
                        Ok(Mat::from_fn(p, m, |_, _| v))
                    }
                }
            })
            .collect()
    }

    /// State derivative / update `A x + B u` (`dynamics`).
    pub fn dynamics(&self, _t: f64, x: &[f64], u: &[f64]) -> Result<Vec<f64>> {
        let (n, m) = (self.a.nrows(), self.b.ncols());
        if x.len() != n {
            return Err(Error::Value(format!(
                "len(x) must be equal to number of states ({n})"
            )));
        }
        if u.len() != m {
            return Err(Error::Value(format!(
                "len(u) must be equal to number of inputs ({m})"
            )));
        }
        Ok((0..n)
            .map(|i| {
                (0..n).map(|j| self.a[(i, j)] * x[j]).sum::<f64>()
                    + (0..m).map(|j| self.b[(i, j)] * u[j]).sum::<f64>()
            })
            .collect())
    }

    /// Output `C x + D u` (`output`).
    pub fn output(&self, _t: f64, x: &[f64], u: &[f64]) -> Result<Vec<f64>> {
        let (n, m, p) = (self.a.nrows(), self.b.ncols(), self.c.nrows());
        if x.len() != n {
            return Err(Error::Value(format!(
                "len(x) must be equal to number of states ({n})"
            )));
        }
        if u.len() != m {
            return Err(Error::Value(format!(
                "len(u) must be equal to number of inputs ({m})"
            )));
        }
        Ok((0..p)
            .map(|i| {
                (0..n).map(|j| self.c[(i, j)] * x[j]).sum::<f64>()
                    + (0..m).map(|j| self.d[(i, j)] * u[j]).sum::<f64>()
            })
            .collect())
    }

    /// `str(sys)`.
    pub fn to_str(&self) -> String {
        let mut s = format!("{}\n\n", self.str_info());
        let parts: Vec<String> = [
            ("A", &self.a),
            ("B", &self.b),
            ("C", &self.c),
            ("D", &self.d),
        ]
        .iter()
        .map(|(n, m)| {
            format!(
                "{n} = {}",
                np_array_str(m.as_ref())
                    .lines()
                    .collect::<Vec<_>>()
                    .join("\n    ")
            )
        })
        .collect();
        s += &parts.join("\n\n");
        s
    }

    /// LaTeX/HTML representation (`_repr_html_`), `None` when too large.
    ///
    /// Layout follows python's `_latex_partitioned`, `_latex_partitioned_stateless`
    /// and `_latex_separate`; numbers are split by `_f2s` using
    /// `statesp.latex_num_format` (a `.<n>g` format).
    pub fn latex(&self) -> Result<Option<String>> {
        let size = self.nstates() + self.noutputs().max(self.ninputs());
        if size as f64 > config::get_f64("statesp.latex_maxsize").unwrap_or(10.0) {
            return Ok(None);
        }
        let ty = config::get_str("statesp.latex_repr_type").unwrap_or_else(|| "partitioned".into());
        let nf = config::get_str("statesp.latex_num_format").unwrap_or_else(|| ".3g".into());
        let prec: usize = nf
            .strip_prefix('.')
            .and_then(|r| r.strip_suffix('g'))
            .and_then(|r| r.parse().ok())
            .ok_or_else(|| Error::Value(format!("unsupported statesp.latex_num_format '{nf}'")))?;
        let f2s = |x: f64| -> String {
            let raw = crate::lti::fmt_g(x, prec).to_lowercase();
            let (sig, exp) = match raw.split_once('e') {
                Some((s, e)) => (s.to_string(), Some(e.parse::<i32>().unwrap_or(0))),
                None => (raw.clone(), None),
            };
            let mut s = match sig.split_once('.') {
                Some((w, f)) => format!("{w}.&\\hspace{{-1em}}{f}"),
                None => format!("{sig}\\phantom{{.}}&\\hspace{{-1em}}"),
            };
            match exp {
                Some(e) => s += &format!("&\\hspace{{-1em}}\\cdot10^{{{e}}}"),
                None => s += "&\\hspace{-1em}\\phantom{\\cdot}",
            }
            s
        };
        let rows = |l: &Mat<f64>, r: Option<&Mat<f64>>| -> Vec<String> {
            (0..l.nrows())
                .map(|i| {
                    let mut v: Vec<String> = (0..l.ncols()).map(|j| f2s(l[(i, j)])).collect();
                    if let Some(r) = r {
                        v.extend((0..r.ncols()).map(|j| f2s(r[(i, j)])));
                    }
                    v.join("&") + "\\\\"
                })
                .collect()
        };
        let (n, m) = (self.nstates(), self.ninputs());
        let mut lines: Vec<String> = vec!["$$".into()];
        match ty.as_str() {
            "partitioned" if n == 0 => {
                lines.push(format!("\\left[\\begin{{array}}{{{}}}", "rll".repeat(m)));
                lines.extend(rows(&self.d, None));
                lines.push("\\end{array}\\right]".into());
            }
            "partitioned" => {
                lines.push(format!(
                    "\\left[\\begin{{array}}{{{}|{}}}",
                    "rll".repeat(n),
                    "rll".repeat(m)
                ));
                lines.extend(rows(&self.a, Some(&self.b)));
                lines.push("\\hline".into());
                lines.extend(rows(&self.c, Some(&self.d)));
                lines.push("\\end{array}\\right]".into());
            }
            "separate" => {
                lines.push("\\begin{array}{ll}".into());
                let fmt_matrix = |mat: &Mat<f64>, name: &str| -> Vec<String> {
                    let mut v = vec![format!(
                        "{name} = \\left[\\begin{{array}}{{{}}}",
                        "rll".repeat(mat.ncols())
                    )];
                    v.extend(rows(mat, None));
                    v.push("\\end{array}\\right]".into());
                    v
                };
                if n > 0 {
                    lines.extend(fmt_matrix(&self.a, "A"));
                    lines.push("&".into());
                    lines.extend(fmt_matrix(&self.b, "B"));
                    lines.push("\\\\".into());
                    lines.extend(fmt_matrix(&self.c, "C"));
                    lines.push("&".into());
                }
                lines.extend(fmt_matrix(&self.d, "D"));
                lines.push("\\end{array}".into());
            }
            _ => {
                return Err(Error::Value(format!(
                    "Unknown statesp.latex_repr_type '{ty}'"
                )));
            }
        }
        lines.push("$$".into());
        Ok(Some(format!("{}\n{}", self.repr_info(true), lines.join("\n"))))
    }
}

impl InputOutputSystem for StateSpace {
    fn io(&self) -> &IoSignals {
        &self.io
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        &mut self.io
    }
    fn class_name(&self) -> &'static str {
        "StateSpace"
    }
    fn repr_eval(&self) -> String {
        let mut out = format!(
            "StateSpace(\n{},\n{},\n{},\n{}",
            np_array_repr(self.a.as_ref()),
            np_array_repr(self.b.as_ref()),
            np_array_repr(self.c.as_ref()),
            np_array_repr(self.d.as_ref())
        );
        out += &self.dt_repr(",\n", "");
        let labels = self.label_repr(None);
        if !labels.is_empty() {
            out += &format!(",\n{labels}");
        }
        out + ")"
    }
    fn repr_html(&self) -> Option<String> {
        self.latex().ok().flatten()
    }
}

impl std::fmt::Display for StateSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_str())
    }
}

impl Lti for StateSpace {
    /// Eigenvalues of `A` (`StateSpace.poles`).
    fn poles(&self) -> Result<Vec<c64>> {
        eigvals(self.a.as_ref())
    }

    /// Invariant zeros via SLICOT AB08ND (`StateSpace.zeros`, slycot path).
    fn zeros(&self) -> Result<Vec<c64>> {
        if self.nstates() == 0 {
            return Ok(vec![]);
        }
        let out = rlicot::a::ab08::ab08nd(
            false,
            self.a.as_ref(),
            self.b.as_ref(),
            self.c.as_ref(),
            self.d.as_ref(),
            0.0,
        )?;
        if out.nu == 0 {
            return Ok(vec![]);
        }
        let z = eigvals_generalized(out.af.as_ref(), out.bf.as_ref())?;
        Ok(z.into_iter()
            .filter(|z| z.re.is_finite() && z.im.is_finite())
            .collect())
    }

    fn eval_at(&self, x: c64) -> Result<CMat> {
        Ok(self.horner(&[x])?.remove(0))
    }

    fn call(&self, x: &[c64]) -> Result<Vec<CMat>> {
        self.horner(x)
    }
}
