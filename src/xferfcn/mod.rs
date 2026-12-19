//! Transfer functions (`control/xferfcn.py`).
//!
//! * [`mod.rs`](self): [`TransferFunction`], construction, evaluation,
//!   poles/zeros and string forms.
//! * [`ops`]: arithmetic, feedback, append, minreal, indexing.
//! * [`convert`]: common denominators, ss→tf, sampling.
//! * [`factory`]: `tf`, `zpk`, `ss2tf`, `tfdata`.

mod convert;
mod factory;
mod ops;

pub use factory::*;

use crate::config;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, IoOptions, IoSignals, Timebase};
use crate::linalg::{CMat, Mat, c64, polyval, roots};
use crate::lti::{Lti, fmt_g};

/// Polynomial coefficient vector, highest power first.
pub type Poly = Vec<f64>;
/// Matrix of polynomials indexed `[output][input]`.
pub type PolyMatrix = Vec<Vec<Poly>>;

/// Purpose: Rational transfer matrix `G(s) = num(s)/den(s)` (`TransferFunction`).
/// Rationale: Numerators and denominators are nested vectors of numpy-ordered coefficient vectors, exactly python's `num`/`den` lists.
/// Reference: Req: SRS-XFERFCN-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/xferfcn.py, TransferFunction
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
#[derive(Debug, Clone, PartialEq)]
pub struct TransferFunction {
    /// Numerators `[output][input]`.
    pub num: PolyMatrix,
    /// Denominators `[output][input]`.
    pub den: PolyMatrix,
    /// Names and timebase.
    pub io: IoSignals,
    /// Display format override (`'poly'` or `'zpk'`).
    pub display_format: Option<String>,
}

fn truncate(p: &[f64]) -> Poly {
    match p.iter().position(|&x| x != 0.0) {
        Some(k) => p[k..].to_vec(),
        None => vec![0.0],
    }
}

impl TransferFunction {
    /// `TransferFunction(num, den)` with the default timebase.
    pub fn new(num: PolyMatrix, den: PolyMatrix) -> Result<Self> {
        Self::with_options(num, den, &IoOptions::default())
    }

    /// `TransferFunction(num, den, dt)`.
    pub fn new_dt(num: PolyMatrix, den: PolyMatrix, dt: Timebase) -> Result<Self> {
        Self::with_options(num, den, &IoOptions::dt(dt))
    }

    /// SISO `TransferFunction(num, den, dt)`.
    pub fn siso(num: Poly, den: Poly, dt: Timebase) -> Result<Self> {
        Self::new_dt(vec![vec![num]], vec![vec![den]], dt)
    }

    /// `TransferFunction(num, den, dt=..., name=..., inputs=..., outputs=...)`.
    ///
    /// Errors as python: mismatched shapes are `Value` errors, a zero
    /// denominator is a `Value` error, `states=` is a `Type` error.
    pub fn with_options(num: PolyMatrix, den: PolyMatrix, opts: &IoOptions) -> Result<Self> {
        if opts.states.is_some() {
            return Err(Error::Type(
                "states keyword not allowed for transfer functions".into(),
            ));
        }
        let p = num.len();
        let m = num.first().map_or(0, |r| r.len());
        for (i, r) in num.iter().enumerate() {
            if r.len() != m {
                return Err(Error::Value(format!(
                    "Row 0 of the numerator matrix has {m} elements, but row {i} has {}.",
                    r.len()
                )));
            }
        }
        if den.len() != p {
            return Err(Error::Value(format!(
                "The numerator has {p} output(s), but the denominator has {} output(s).",
                den.len()
            )));
        }
        if den.iter().any(|r| r.len() != m) {
            return Err(Error::Value(format!(
                "The numerator has {m} input(s), but the denominator has {} input(s).",
                den.first().map_or(0, |r| r.len())
            )));
        }
        let mut num = num;
        let mut den = den;
        for i in 0..p {
            for j in 0..m {
                if num[i][j].is_empty() || den[i][j].is_empty() {
                    return Err(Error::Value(
                        "polynomial coefficient arrays may not be empty".into(),
                    ));
                }
                if den[i][j].iter().all(|&x| x == 0.0) {
                    return Err(Error::Value(format!(
                        "Input {}, output {} has a zero denominator.",
                        j + 1,
                        i + 1
                    )));
                }
                if num[i][j].iter().all(|&x| x == 0.0) {
                    den[i][j] = vec![1.0];
                }
                num[i][j] = truncate(&num[i][j]);
                den[i][j] = truncate(&den[i][j]);
            }
        }
        let static_ = num
            .iter()
            .flatten()
            .chain(den.iter().flatten())
            .all(|v| v.len() <= 1);
        let dt = match opts.dt {
            Some(dt) => dt,
            None if static_ => Timebase::Unspecified,
            None => Timebase::default_dt(),
        };
        let mut io = IoSignals::new(m, p, 0, dt);
        if let Some(name) = &opts.name {
            io.name = crate::iosys::name_or_default(Some(name), None)?;
        }
        let mut tf = TransferFunction {
            num,
            den,
            io,
            display_format: None,
        };
        IoOptions {
            name: None,
            dt: None,
            ..opts.clone()
        }
        .apply(&mut tf)?;
        Ok(tf)
    }

    /// Builder: display format `'poly'` or `'zpk'`.
    pub fn with_display_format(mut self, fmt: &str) -> Result<Self> {
        if fmt != "poly" && fmt != "zpk" {
            return Err(Error::Value(format!(
                "display_format must be 'poly' or 'zpk', got '{fmt}'"
            )));
        }
        self.display_format = Some(fmt.to_string());
        Ok(self)
    }

    /// Builder: set the name.
    pub fn with_name(mut self, name: &str) -> Result<Self> {
        self.set_name(name)?;
        Ok(self)
    }

    /// Builder: set the timebase.
    pub fn with_dt(mut self, dt: Timebase) -> Self {
        self.io.dt = dt;
        self
    }

    /// `TransferFunction.s`: the differentiation operator `s`.
    pub fn s() -> Self {
        TransferFunction::siso(vec![1.0, 0.0], vec![1.0], Timebase::Continuous).expect("valid")
    }

    /// `TransferFunction.z`: the unit advance `z`.
    pub fn z() -> Self {
        TransferFunction::siso(vec![1.0, 0.0], vec![1.0], Timebase::DiscreteUnspecified)
            .expect("valid")
    }

    /// Static-gain check (`_isstatic`).
    pub fn isstatic(&self) -> bool {
        self.num
            .iter()
            .flatten()
            .chain(self.den.iter().flatten())
            .all(|v| v.len() <= 1)
    }

    /// Evaluate at complex points (`horner`), returning one `p x m` matrix per point.
    pub fn horner(&self, x: &[c64]) -> Vec<CMat> {
        x.iter()
            .map(|&s| {
                Mat::from_fn(self.noutputs(), self.ninputs(), |i, j| {
                    let (n, d) = (polyval(&self.num[i][j], s), polyval(&self.den[i][j], s));
                    if d == c64::new(0.0, 0.0) {
                        // numpy semantics: x / 0j = (x.re / 0) + (x.im / 0) j
                        c64::new(n.re / 0.0, n.im / 0.0)
                    } else {
                        n / d
                    }
                })
            })
            .collect()
    }

    /// Variable name used in printing (`s` or `z`).
    fn var(&self) -> &'static str {
        if self.isctime(false) { "s" } else { "z" }
    }

    fn display_fmt(&self) -> String {
        self.display_format.clone().unwrap_or_else(|| {
            config::get_str("xferfcn.display_format").unwrap_or_else(|| "poly".into())
        })
    }

    fn num_den_strings(&self, i: usize, j: usize, var: &str) -> Result<(String, String)> {
        Ok(match self.display_fmt().as_str() {
            "zpk" => {
                let num = &self.num[i][j];
                let (z, p, k) = if num.len() == 1 && num[0] == 0.0 {
                    let (_, p, _) = tf2zpk(&[1.0], &self.den[i][j])?;
                    (vec![], p, 0.0)
                } else {
                    tf2zpk(num, &self.den[i][j])?
                };
                (
                    factorized_to_string(&z, k, var),
                    factorized_to_string(&p, 1.0, var),
                )
            }
            _ => (
                poly_to_string(&self.num[i][j], var),
                poly_to_string(&self.den[i][j], var),
            ),
        })
    }

    /// `str(sys)`.
    pub fn to_str(&self) -> String {
        let var = self.var();
        let mimo = !self.issiso();
        let mut out = self.str_info();
        for ni in 0..self.ninputs() {
            for no in 0..self.noutputs() {
                out += "\n";
                if mimo {
                    out += &format!("\nInput {} to output {}:\n", ni + 1, no + 1);
                }
                let (mut ns, mut ds) = self.num_den_strings(no, ni, var).unwrap_or_default();
                let dc = ns.len().max(ds.len());
                if ns.len() < dc {
                    ns = format!("{}{ns}", " ".repeat((dc - ns.len()) / 2));
                }
                if ds.len() < dc {
                    ds = format!("{}{ds}", " ".repeat((dc - ds.len()) / 2));
                }
                out += &format!("\n  {ns}\n  {}\n  {ds}", "-".repeat(dc));
            }
        }
        out
    }

    /// LaTeX/HTML representation (`_repr_html_`).
    pub fn latex(&self) -> String {
        let var = self.var();
        let mimo = !self.issiso();
        let mut out = vec![self.repr_info(true), "\n$$".to_string()];
        if mimo {
            out.push(r"\begin{bmatrix}".into());
        }
        for no in 0..self.noutputs() {
            for ni in 0..self.ninputs() {
                let (ns, ds) = self.num_den_strings(no, ni, var).unwrap_or_default();
                out.extend([
                    r"\dfrac{".to_string(),
                    string_to_latex(&ns, var),
                    "}{".into(),
                    string_to_latex(&ds, var),
                    "}".into(),
                ]);
                if mimo && ni + 1 < self.ninputs() {
                    out.push("&".into());
                }
            }
            if mimo {
                out.push(r"\\".into());
            }
        }
        if mimo {
            out.push(r" \end{bmatrix}".into());
        }
        out.push("$$".into());
        out.concat()
    }
}

/// `scipy.signal.tf2zpk`: zeros, poles and gain of a SISO polynomial pair.
pub fn tf2zpk(num: &[f64], den: &[f64]) -> Result<(Vec<c64>, Vec<c64>, f64)> {
    let num = truncate(num);
    let den = truncate(den);
    let k = num[0] / den[0];
    Ok((roots(&num)?, roots(&den)?, k))
}

/// `scipy.signal.zpk2tf` for real-coefficient results.
pub fn zpk2tf(zeros: &[c64], poles: &[c64], gain: f64) -> (Poly, Poly) {
    let num: Poly = crate::linalg::poly(zeros)
        .into_iter()
        .map(|c| c * gain)
        .collect();
    (num, crate::linalg::poly(poles))
}

/// Python `f"{value:{xferfcn.floating_point_format}}"`.
pub fn float2str(x: f64) -> String {
    let spec = config::get_str("xferfcn.floating_point_format").unwrap_or_else(|| ".4g".into());
    py_format_spec(x, &spec)
}

/// Minimal python format-spec support (`.Ng`, `.Nf`, `.Ne`).
pub fn py_format_spec(x: f64, spec: &str) -> String {
    let spec = spec.trim_start_matches(':');
    let (prec, ty) = spec
        .trim_start_matches('.')
        .split_at(spec.trim_start_matches('.').len().saturating_sub(1));
    let prec: usize = prec.parse().unwrap_or(6);
    match ty {
        "f" => format!("{x:.prec$}"),
        "e" => {
            let s = format!("{x:.prec$e}");
            let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
            let e: i32 = e.parse().unwrap_or(0);
            format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
        }
        _ => fmt_g(x, prec),
    }
}

/// `_tf_polynomial_to_string`.
pub fn poly_to_string(coeffs: &[f64], var: &str) -> String {
    let mut s = String::from("0");
    let n = coeffs.len() - 1;
    for (k, &c) in coeffs.iter().enumerate() {
        let cs = float2str(c.abs());
        let power = n - k;
        let new = match power {
            0 => {
                if cs != "0" {
                    cs.clone()
                } else if k == 0 {
                    "0".into()
                } else {
                    String::new()
                }
            }
            1 => match cs.as_str() {
                "0" => String::new(),
                "1" => var.to_string(),
                _ => format!("{cs} {var}"),
            },
            _ => match cs.as_str() {
                "0" => String::new(),
                "1" => format!("{var}^{power}"),
                _ => format!("{cs} {var}^{power}"),
            },
        };
        if k > 0 {
            if !new.is_empty() {
                s = if c < 0.0 {
                    format!("{s} - {new}")
                } else {
                    format!("{s} + {new}")
                };
            }
        } else if !new.is_empty() && c < 0.0 {
            s = format!("-{new}");
        } else {
            s = new;
        }
    }
    s
}

fn complex_str(z: c64) -> String {
    // python formats complex as (a+bj) with the float format on each part
    let re = float2str(z.re);
    let im = float2str(z.im.abs());
    format!("{re}{}{im}j", if z.im < 0.0 { '-' } else { '+' })
}

/// `_tf_factorized_polynomial_to_string`.
pub fn factorized_to_string(roots: &[c64], gain: f64, var: &str) -> String {
    if roots.is_empty() {
        return float2str(gain);
    }
    let mut r = roots.to_vec();
    r.sort_by(|a, b| {
        b.re.partial_cmp(&a.re)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.im.partial_cmp(&a.im).unwrap_or(std::cmp::Ordering::Equal))
    });
    let mut factors: Vec<String> = r
        .iter()
        .map(|&root| {
            if root.im == 0.0 {
                if root.re == 0.0 {
                    var.to_string()
                } else if root.re > 0.0 {
                    format!("{var} - {}", float2str(root.re.abs()))
                } else {
                    format!("{var} + {}", float2str(root.re.abs()))
                }
            } else if root.re == 0.0 {
                if root.im > 0.0 {
                    format!("{var} - {}j", float2str(root.norm()))
                } else {
                    format!("{var} + {}j", float2str(root.norm()))
                }
            } else if root.re > 0.0 {
                format!("{var} - ({})", complex_str(root))
            } else {
                format!("{var} + ({})", complex_str(-root))
            }
        })
        .collect();
    let mult = if (gain * 1e4).round_ties_even() / 1e4 != 1.0 {
        format!("{} ", float2str(gain))
    } else {
        String::new()
    };
    if factors.len() > 1 || !mult.is_empty() {
        factors = factors.iter().map(|f| format!("({f})")).collect();
    }
    mult + &factors.join(" ")
}

/// `_tf_string_to_latex`.
pub fn string_to_latex(s: &str, var: &str) -> String {
    let mut out = String::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        // var^NN (2+ digits) -> var^{NN}
        if s[i..].starts_with(var) && s[i + var.len()..].starts_with('^') {
            let start = i + var.len() + 1;
            let end = start
                + s[start..]
                    .bytes()
                    .take_while(|c| c.is_ascii_digit())
                    .count();
            if end - start >= 2 {
                out += &format!("{var}^{{{}}}", &s[start..end]);
                i = end;
                continue;
            }
        }
        if (b[i] == b'e' || b[i] == b'E')
            && i + 1 < b.len()
            && (b[i + 1] == b'+' || b[i + 1] == b'-')
        {
            let neg = b[i + 1] == b'-';
            let start = i + 2;
            let digits: String = s[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if !digits.is_empty() {
                let trimmed = digits.trim_start_matches('0');
                let d = if trimmed.is_empty() { "0" } else { trimmed };
                out += &format!(" \\times 10^{{{}{d}}}", if neg { "-" } else { "" });
                i = start + digits.len();
                continue;
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

impl InputOutputSystem for TransferFunction {
    fn io(&self) -> &IoSignals {
        &self.io
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        &mut self.io
    }
    fn class_name(&self) -> &'static str {
        "TransferFunction"
    }
    fn has_states(&self) -> bool {
        false
    }
    fn repr_eval(&self) -> String {
        let arr = |p: &[f64]| {
            crate::linalg::np_array_repr(Mat::from_fn(1, p.len(), |_, j| p[j]).as_ref())
                .replacen("array([[", "array([", 1)
                .replacen("]])", "])", 1)
        };
        let mut out = if self.issiso() {
            format!(
                "TransferFunction(\n{},\n{}",
                arr(&self.num[0][0]),
                arr(&self.den[0][0])
            )
        } else {
            let mut out = String::from("TransferFunction(\n[");
            for (e, entry) in [&self.num, &self.den].into_iter().enumerate() {
                for i in 0..self.noutputs() {
                    out += if i == 0 { "[" } else { "\n [" };
                    let mut linelen = 0;
                    for j in 0..self.ninputs() {
                        if j != 0 {
                            out += ", ";
                        }
                        let s = arr(&entry[i][j]);
                        if linelen + s.len() > 72 {
                            out += "\n  ";
                            linelen = 0;
                        }
                        linelen += s.len();
                        out += &s;
                    }
                    out += if i + 1 < self.noutputs() { "]," } else { "]" };
                }
                out += if e == 0 { "],\n[" } else { "]" };
            }
            out
        };
        out += &self.dt_repr(",\n", "");
        let labels = self.label_repr(None);
        if !labels.is_empty() {
            out += &format!(",\n{labels}");
        }
        out + ")"
    }
    fn repr_html(&self) -> Option<String> {
        Some(self.latex())
    }
}

impl std::fmt::Display for TransferFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_str())
    }
}

impl Lti for TransferFunction {
    /// Poles from the column common denominators (`TransferFunction.poles`).
    fn poles(&self) -> Result<Vec<c64>> {
        let (_, den, order) = self.common_den_nonproper(None)?;
        let mut r = Vec::new();
        for (j, &o) in order.iter().enumerate() {
            let d: Vec<f64> = (0..=o).map(|k| den[(j, k)]).collect();
            r.extend(roots(&d)?);
        }
        Ok(r)
    }

    /// Zeros of a SISO transfer function (`TransferFunction.zeros`).
    fn zeros(&self) -> Result<Vec<c64>> {
        if !self.issiso() {
            return Err(Error::NotImplemented(
                "TransferFunction.zeros is currently only implemented for SISO systems.".into(),
            ));
        }
        roots(&self.num[0][0])
    }

    fn eval_at(&self, x: c64) -> Result<CMat> {
        Ok(self.horner(&[x]).remove(0))
    }

    fn call(&self, x: &[c64]) -> Result<Vec<CMat>> {
        Ok(self.horner(x))
    }
}
