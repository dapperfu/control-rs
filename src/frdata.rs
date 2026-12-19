//! Frequency response data systems (`control/frdata.py`).

use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, IoOptions, IoSignals, Timebase, extended_system_name};
use crate::linalg::{CMat, Mat, c64, csolve, np_array_repr};
use crate::lti::{Lti, System, fmt_g};

/// Bound for exact frequency matching (`FRD._epsw`).
pub const EPSW: f64 = 1e-8;

/// Purpose: Frequency response data model (`FrequencyResponseData`).
/// Rationale: Stores the complex response `[output][input][frequency]` with its frequency grid; optional interpolation replaces scipy's `splprep(s=0)` interpolating spline.
/// Reference: Req: SRS-FRDATA-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/frdata.py, FrequencyResponseData
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyResponseData {
    /// Complex response `[output][input][k]`.
    pub fresp: Vec<Vec<Vec<c64>>>,
    /// Frequencies (rad/s).
    pub omega: Vec<f64>,
    /// Names and timebase.
    pub io: IoSignals,
    /// Interpolation enabled (python `smooth=True` / `_ifunc`).
    pub smooth: bool,
    /// Plot type hint (`'bode'`, `'nichols'`, `'svplot'`).
    pub plot_type: Option<String>,
    /// Return magnitude/phase when unpacked (python `return_magphase`).
    pub return_magphase: bool,
}

/// Natural cubic interpolation helper: interpolating spline with
/// FITPACK's `s=0` knot choice (not-a-knot for 4+ points, polynomial
/// interpolation otherwise).
fn interp(x: &[f64], y: &[f64], t: f64) -> f64 {
    let n = x.len();
    if n <= 3 {
        // Lagrange polynomial of degree n-1
        let mut s = 0.0;
        for i in 0..n {
            let mut l = 1.0;
            for j in 0..n {
                if i != j {
                    l *= (t - x[j]) / (x[i] - x[j]);
                }
            }
            s += l * y[i];
        }
        return s;
    }
    // not-a-knot cubic spline: solve for second derivatives M. Rows are
    // stored as (sub, diag, sup, rhs); the two end rows have one entry
    // outside the band, eliminated with the neighbouring row, then the
    // Thomas algorithm solves the tridiagonal system in O(n).
    let h: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let mut sub = vec![0.0; n];
    let mut dia = vec![0.0; n];
    let mut sup = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    for i in 1..n - 1 {
        sub[i] = h[i - 1];
        dia[i] = 2.0 * (h[i - 1] + h[i]);
        sup[i] = h[i];
        rhs[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
    }
    // row 0: [h1, -(h0+h1), h0]; remove the h0 entry with row 1
    let f0 = h[0] / sup[1];
    dia[0] = h[1] - f0 * sub[1];
    sup[0] = -(h[0] + h[1]) - f0 * dia[1];
    rhs[0] = -f0 * rhs[1];
    // row n-1: [h_{n-2}, -(h_{n-3}+h_{n-2}), h_{n-3}]; remove the first entry with row n-2
    let fl = h[n - 2] / sub[n - 2];
    sub[n - 1] = -(h[n - 3] + h[n - 2]) - fl * dia[n - 2];
    dia[n - 1] = h[n - 3] - fl * sup[n - 2];
    rhs[n - 1] = -fl * rhs[n - 2];
    let (mut cp, mut dp) = (vec![0.0; n], vec![0.0; n]);
    cp[0] = sup[0] / dia[0];
    dp[0] = rhs[0] / dia[0];
    for i in 1..n {
        let den = dia[i] - sub[i] * cp[i - 1];
        cp[i] = if i + 1 < n { sup[i] / den } else { 0.0 };
        dp[i] = (rhs[i] - sub[i] * dp[i - 1]) / den;
    }
    let mut msol = vec![0.0; n];
    msol[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        msol[i] = dp[i] - cp[i] * msol[i + 1];
    }
    let mm = Mat::from_fn(n, 1, |i, _| if msol[i].is_finite() { msol[i] } else { 0.0 });
    let k = match x.iter().position(|&xi| xi > t) {
        Some(0) => 0,
        Some(k) => k - 1,
        None => n - 2,
    }
    .min(n - 2);
    let (m0, m1, hk) = (mm[(k, 0)], mm[(k + 1, 0)], h[k]);
    let (u, v) = (x[k + 1] - t, t - x[k]);
    m0 * u.powi(3) / (6.0 * hk)
        + m1 * v.powi(3) / (6.0 * hk)
        + (y[k] / hk - m0 * hk / 6.0) * u
        + (y[k + 1] / hk - m1 * hk / 6.0) * v
}

impl FrequencyResponseData {
    /// `FrequencyResponseData(response, omega, dt)` with generic names.
    ///
    /// Errors: a response whose frequency length differs from `omega` is a
    /// `Type` error (as python).
    pub fn new(fresp: Vec<Vec<Vec<c64>>>, omega: Vec<f64>, dt: Timebase) -> Result<Self> {
        let p = fresp.len();
        let m = fresp.first().map_or(0, |r| r.len());
        if fresp
            .iter()
            .any(|r| r.len() != m || r.iter().any(|v| v.len() != omega.len()))
        {
            return Err(Error::Type(
                "The frequency data constructor needs a 1-d or 3-d response data array and a matching frequency vector size".into(),
            ));
        }
        Ok(FrequencyResponseData {
            fresp,
            omega,
            io: IoSignals::new(m, p, 0, dt),
            smooth: false,
            plot_type: Some("bode".into()),
            return_magphase: false,
        })
    }

    /// SISO data from a single complex response vector.
    pub fn siso(response: Vec<c64>, omega: Vec<f64>) -> Result<Self> {
        Self::new(vec![vec![response]], omega, Timebase::Unspecified)
    }

    /// `FrequencyResponseData(sys, omega)`: sample an LTI system.
    pub fn from_lti(sys: &dyn Lti, omega: &[f64], smooth: bool) -> Result<Self> {
        let mut w = omega.to_vec();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let s: Vec<c64> = match (sys.isctime(false), sys.dt().sampling_time()) {
            (false, Some(dt)) => w.iter().map(|&x| c64::from_polar(1.0, x * dt)).collect(),
            _ => w.iter().map(|&x| c64::new(0.0, x)).collect(),
        };
        let r = sys.call(&s)?;
        let (p, m) = (sys.noutputs(), sys.ninputs());
        let fresp = (0..p)
            .map(|i| {
                (0..m)
                    .map(|j| r.iter().map(|x| x[(i, j)]).collect())
                    .collect()
            })
            .collect();
        let mut f = Self::new(fresp, w, sys.dt())?;
        f.io.inputs = sys.input_labels().to_vec();
        f.io.outputs = sys.output_labels().to_vec();
        let generic = sys.name().starts_with("sys[");
        if !generic {
            f.io.name = extended_system_name(sys.name(), "", "", Some("sampled"));
        }
        f.set_smooth(smooth)?;
        Ok(f)
    }

    /// Enable/disable interpolation (`smooth`).
    pub fn set_smooth(&mut self, smooth: bool) -> Result<()> {
        if smooth && self.omega.len() < 2 {
            return Err(Error::Value("can't smooth with only 1 frequency".into()));
        }
        self.smooth = smooth;
        Ok(())
    }

    /// Whether interpolation is available (python `_ifunc is not None`).
    pub fn has_ifunc(&self) -> bool {
        self.smooth
    }

    fn with_data(&self, fresp: Vec<Vec<Vec<c64>>>, smooth: bool) -> Result<Self> {
        let mut f = Self::new(fresp, self.omega.clone(), Timebase::Unspecified)?;
        f.set_smooth(smooth)?;
        Ok(f)
    }

    /// Magnitudes `[output][input][k]` (`magnitude`).
    pub fn magnitude(&self) -> Vec<Vec<Vec<f64>>> {
        self.fresp
            .iter()
            .map(|r| {
                r.iter()
                    .map(|v| v.iter().map(|c| c.norm()).collect())
                    .collect()
            })
            .collect()
    }

    /// Phases in radians `[output][input][k]` (`phase`).
    pub fn phase(&self) -> Vec<Vec<Vec<f64>>> {
        self.fresp
            .iter()
            .map(|r| {
                r.iter()
                    .map(|v| v.iter().map(|c| c.arg()).collect())
                    .collect()
            })
            .collect()
    }

    /// Frequencies (`frequency`).
    pub fn frequency(&self) -> &[f64] {
        &self.omega
    }

    /// Complex response (`complex` / `response`).
    pub fn complex(&self) -> &Vec<Vec<Vec<c64>>> {
        &self.fresp
    }

    /// Evaluate at real frequencies (`eval`): exact grid points, or
    /// interpolated values when `smooth`.
    pub fn eval(&self, omega: &[f64]) -> Result<Vec<CMat>> {
        let (p, m) = (self.noutputs(), self.ninputs());
        if !self.smooth {
            let idx: Vec<usize> = (0..self.omega.len())
                .filter(|&k| omega.contains(&self.omega[k]))
                .collect();
            if idx.len() < omega.len() {
                return Err(Error::Value(
                    "not all frequencies are in frequency list of FRD system. Try an interpolating FRD for additional points.".into(),
                ));
            }
            return Ok(idx
                .iter()
                .map(|&k| Mat::from_fn(p, m, |i, j| self.fresp[i][j][k]))
                .collect());
        }
        Ok(omega
            .iter()
            .map(|&w| {
                Mat::from_fn(p, m, |i, j| {
                    let re: Vec<f64> = self.fresp[i][j].iter().map(|c| c.re).collect();
                    let im: Vec<f64> = self.fresp[i][j].iter().map(|c| c.im).collect();
                    c64::new(interp(&self.omega, &re, w), interp(&self.omega, &im, w))
                })
            })
            .collect())
    }

    /// `str(sys)`.
    pub fn to_str(&self) -> String {
        let mimo = !self.issiso();
        let mut out = vec![self.str_info()];
        let (nl, sp) = if mimo { ("\n  ", "  ") } else { ("\n", "") };
        for i in 0..self.ninputs() {
            for j in 0..self.noutputs() {
                if mimo {
                    out.push(format!("\nInput {} to output {}:", i + 1, j + 1));
                }
                out.push(format!("{nl}Freq [rad/s]  Response"));
                out.push(format!("{sp}------------  ---------------------"));
                for (k, w) in self.omega.iter().enumerate() {
                    let c = self.fresp[j][i][k];
                    let im = fmt_g(c.im, 4);
                    let im = if c.im >= 0.0 && !im.starts_with('-') {
                        format!("+{im}")
                    } else {
                        im
                    };
                    out.push(format!("{sp}{w:12.3}  {:>10}{:>10}j", fmt_g(c.re, 4), im));
                }
            }
        }
        out.join("\n")
    }

    /// Negation.
    pub fn neg(&self) -> Result<Self> {
        self.with_data(self.map(|c| -c), false)
    }

    fn map(&self, f: impl Fn(c64) -> c64) -> Vec<Vec<Vec<c64>>> {
        self.fresp
            .iter()
            .map(|r| {
                r.iter()
                    .map(|v| v.iter().map(|&c| f(c)).collect())
                    .collect()
            })
            .collect()
    }

    fn broadcast_siso(&self, p: usize, m: usize) -> Self {
        let mut f = self.clone();
        f.fresp = vec![vec![self.fresp[0][0].clone(); m]; p];
        f.io = IoSignals::new(m, p, 0, self.io.dt);
        f
    }

    /// Parallel connection (`__add__`) with another FRD on the same grid.
    pub fn add(&self, other: &FrequencyResponseData) -> Result<Self> {
        let other = convert_to_frd(&System::Frd(other.clone()), &self.omega, 1, 1)?;
        let (mut s, mut o) = (self.clone(), other);
        if s.issiso() && !o.issiso() {
            s = s.broadcast_siso(o.noutputs(), o.ninputs());
        } else if !s.issiso() && o.issiso() {
            o = o.broadcast_siso(s.noutputs(), s.ninputs());
        }
        if s.ninputs() != o.ninputs() {
            return Err(Error::Value(format!(
                "The first summand has {} input(s), but the second has {}.",
                s.ninputs(),
                o.ninputs()
            )));
        }
        if s.noutputs() != o.noutputs() {
            return Err(Error::Value(format!(
                "The first summand has {} output(s), but the second has {}.",
                s.noutputs(),
                o.noutputs()
            )));
        }
        let fresp = (0..s.noutputs())
            .map(|i| {
                (0..s.ninputs())
                    .map(|j| {
                        s.fresp[i][j]
                            .iter()
                            .zip(&o.fresp[i][j])
                            .map(|(a, b)| a + b)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let mut out = Self::new(fresp, o.omega.clone(), Timebase::Unspecified)?;
        out.smooth = false;
        Ok(out)
    }

    /// Add an LTI system (evaluated on this grid) or FRD.
    pub fn add_sys(&self, other: &System) -> Result<Self> {
        self.add(&convert_to_frd(other, &self.omega, 1, 1)?)
    }

    /// Add a scalar to every entry.
    pub fn add_scalar(&self, k: f64) -> Result<Self> {
        self.with_data(self.map(|c| c + k), true)
    }

    /// Difference.
    pub fn sub(&self, other: &FrequencyResponseData) -> Result<Self> {
        self.add(&other.neg()?)
    }

    /// Multiply by a scalar.
    pub fn mul_scalar(&self, k: f64) -> Result<Self> {
        self.with_data(self.map(|c| c * k), self.smooth)
    }

    /// Series connection `self * other` (`__mul__`).
    pub fn mul(&self, other: &FrequencyResponseData) -> Result<Self> {
        let other = convert_to_frd(&System::Frd(other.clone()), &self.omega, 1, 1)?;
        let (mut s, mut o) = (self.clone(), other);
        if s.issiso() && !o.issiso() {
            s = s.diag_siso(o.noutputs());
        } else if !s.issiso() && o.issiso() {
            o = o.diag_siso(s.ninputs());
        }
        if s.ninputs() != o.noutputs() {
            return Err(Error::Value(format!(
                "H = G1*G2: input-output size mismatch: G1 has {} input(s), G2 has {} output(s).",
                s.ninputs(),
                o.noutputs()
            )));
        }
        let (p, m, q) = (s.noutputs(), o.ninputs(), s.ninputs());
        let nw = s.omega.len();
        let fresp = (0..p)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        (0..nw)
                            .map(|k| (0..q).map(|l| s.fresp[i][l][k] * o.fresp[l][j][k]).sum())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        self.with_data(fresp, s.smooth && o.smooth)
    }

    fn diag_siso(&self, n: usize) -> Self {
        let z = vec![c64::new(0.0, 0.0); self.omega.len()];
        let mut f = self.clone();
        f.fresp = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            self.fresp[0][0].clone()
                        } else {
                            z.clone()
                        }
                    })
                    .collect()
            })
            .collect();
        f.io = IoSignals::new(n, n, 0, self.io.dt);
        f
    }

    /// Multiply by an LTI system or FRD.
    pub fn mul_sys(&self, other: &System) -> Result<Self> {
        self.mul(&convert_to_frd(other, &self.omega, 1, 1)?)
    }

    /// SISO division (`__truediv__`).
    pub fn div(&self, other: &FrequencyResponseData) -> Result<Self> {
        let other = convert_to_frd(&System::Frd(other.clone()), &self.omega, 1, 1)?;
        if !other.issiso() {
            return Err(Error::NotImplemented(
                "FRD.__truediv__ is currently only implemented for SISO systems.".into(),
            ));
        }
        // a SISO divisor broadcasts over every channel, as numpy does
        let d = &other.fresp[0][0];
        let r = self
            .fresp
            .iter()
            .map(|row| row.iter().map(|x| x.iter().zip(d).map(|(a, b)| a / b).collect()).collect())
            .collect();
        self.with_data(r, self.smooth && other.smooth)
    }

    /// Divide by a scalar.
    pub fn div_scalar(&self, k: f64) -> Result<Self> {
        self.with_data(self.map(|c| c / k), self.smooth)
    }

    /// Integer power (`__pow__`), SISO for negative powers.
    pub fn pow(&self, k: i32) -> Result<Self> {
        let one = || {
            self.with_data(
                vec![vec![vec![c64::new(1.0, 0.0); self.omega.len()]]],
                self.smooth,
            )
        };
        match k {
            0 => one(),
            k if k > 0 => self.mul(&self.pow(k - 1)?),
            _ => one()?.div(self)?.mul(&self.pow(k + 1)?),
        }
    }

    /// Purpose: Feedback interconnection (`FrequencyResponseData.feedback`).
    /// Rationale: Pointwise `G (I - sign H G)^-1` on the common grid; python ignores `sign` and always uses negative feedback, which equals `sign = -1` here.
    /// Reference: Req: SRS-FRDATA-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/frdata.py, FrequencyResponseData.feedback
    pub fn feedback(&self, other: &System, sign: f64) -> Result<Self> {
        let o = convert_to_frd(other, &self.omega, self.noutputs(), self.ninputs())?;
        if self.noutputs() != o.ninputs() || self.ninputs() != o.noutputs() {
            return Err(Error::Value("FRD.feedback, inputs/outputs mismatch".into()));
        }
        let (p, m) = (self.noutputs(), self.ninputs());
        let nw = self.omega.len();
        let mut fresp = vec![vec![vec![c64::new(0.0, 0.0); nw]; m]; p];
        for k in 0..nw {
            let g = Mat::from_fn(p, m, |i, j| self.fresp[i][j][k]);
            let h = Mat::from_fn(m, p, |i, j| o.fresp[i][j][k]);
            let iab = Mat::from_fn(m, m, |i, j| {
                if i == j {
                    c64::new(1.0, 0.0)
                } else {
                    c64::new(0.0, 0.0)
                }
            }) - Mat::from_fn(m, m, |i, j| (&h * &g)[(i, j)] * sign);
            // G inv(I_AB) = (inv(I_AB)^T G^T)^T
            let x = csolve(iab.transpose(), g.transpose())?;
            for i in 0..p {
                for j in 0..m {
                    fresp[i][j][k] = x[(j, i)];
                }
            }
        }
        self.with_data(fresp, self.smooth)
    }

    /// Append another system block-diagonally (`append`).
    pub fn append(&self, other: &System) -> Result<Self> {
        let o = convert_to_frd(other, &self.omega, other.ninputs(), other.noutputs())?;
        let (p1, m1, p2, m2) = (self.noutputs(), self.ninputs(), o.noutputs(), o.ninputs());
        let nw = self.omega.len();
        let mut fresp = vec![vec![vec![c64::new(0.0, 0.0); nw]; m1 + m2]; p1 + p2];
        for i in 0..p1 {
            for j in 0..m1 {
                fresp[i][j] = self.fresp[i][j].clone();
            }
        }
        for i in 0..p2 {
            for j in 0..m2 {
                fresp[p1 + i][m1 + j] = o.fresp[i][j].clone();
            }
        }
        self.with_data(fresp, self.smooth)
    }

    /// Subsystem by indices (`sys[outputs, inputs]`).
    pub fn subsystem(&self, outputs: &[usize], inputs: &[usize]) -> Result<Self> {
        if outputs.iter().any(|&i| i >= self.noutputs())
            || inputs.iter().any(|&j| j >= self.ninputs())
        {
            return Err(Error::Index("index out of range".into()));
        }
        let fresp = outputs
            .iter()
            .map(|&i| inputs.iter().map(|&j| self.fresp[i][j].clone()).collect())
            .collect();
        let mut f = Self::new(fresp, self.omega.clone(), self.io.dt)?;
        f.smooth = self.smooth;
        f.io.name = extended_system_name(&self.io.name, "", "", Some("indexed"));
        f.io.inputs = inputs.iter().map(|&j| self.io.inputs[j].clone()).collect();
        f.io.outputs = outputs
            .iter()
            .map(|&i| self.io.outputs[i].clone())
            .collect();
        Ok(f)
    }
}

/// Purpose: Convert a system or constant to FRD on a frequency grid (`_convert_to_frd`).
/// Rationale: FRDs must already be on the same grid (within `EPSW`); LTI systems are evaluated and marked smooth.
/// Reference: Req: SRS-FRDATA-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/frdata.py, _convert_to_frd
pub fn convert_to_frd(
    sys: &System,
    omega: &[f64],
    _inputs: usize,
    _outputs: usize,
) -> Result<FrequencyResponseData> {
    let mut w = omega.to_vec();
    w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    match sys {
        System::Frd(f) => {
            if w.len() == f.omega.len() && w.iter().zip(&f.omega).all(|(a, b)| (a - b).abs() < EPSW)
            {
                Ok(f.clone())
            } else {
                Err(Error::NotImplemented(
                    "Frequency ranges of FRD do not match, conversion not implemented".into(),
                ))
            }
        }
        other => {
            let mut f = FrequencyResponseData::from_lti(other.as_lti(), &w, false)?;
            f.io = IoSignals::new(f.ninputs(), f.noutputs(), 0, Timebase::Unspecified);
            f.set_smooth(w.len() >= 2)?;
            Ok(f)
        }
    }
}

/// Constant gain as FRD (`_convert_to_frd(k, omega, inputs, outputs)`).
pub fn gain_to_frd(
    k: f64,
    omega: &[f64],
    inputs: usize,
    outputs: usize,
) -> Result<FrequencyResponseData> {
    let mut f = FrequencyResponseData::new(
        vec![vec![vec![c64::new(k, 0.0); omega.len()]; inputs]; outputs],
        omega.to_vec(),
        Timebase::Unspecified,
    )?;
    f.set_smooth(omega.len() >= 2)?;
    Ok(f)
}

impl InputOutputSystem for FrequencyResponseData {
    fn io(&self) -> &IoSignals {
        &self.io
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        &mut self.io
    }
    fn class_name(&self) -> &'static str {
        "FrequencyResponseData"
    }
    fn has_states(&self) -> bool {
        false
    }
    fn repr_eval(&self) -> String {
        let w = Mat::from_fn(1, self.omega.len(), |_, j| self.omega[j]);
        let data: Vec<String> = self
            .fresp
            .iter()
            .map(|r| {
                r.iter()
                    .map(|v| {
                        format!(
                            "[{}]",
                            v.iter()
                                .map(|c| format!("{}{:+}j", c.re, c.im))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .collect();
        let mut out = format!(
            "FrequencyResponseData(\narray([[{}]]),\n{}{}",
            data.join("], ["),
            np_array_repr(w.as_ref())
                .replacen("array([[", "array([", 1)
                .replacen("]])", "])", 1),
            if self.smooth { ",\nsmooth=True" } else { "" }
        );
        out += &self.dt_repr(",\n", "");
        let labels = self.label_repr(None);
        if !labels.is_empty() {
            out += &format!(",\n{labels}");
        }
        out + ")"
    }
}

impl std::fmt::Display for FrequencyResponseData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_str())
    }
}

impl Lti for FrequencyResponseData {
    fn poles(&self) -> Result<Vec<c64>> {
        Err(Error::NotImplemented(
            "poles are not defined for frequency response data".into(),
        ))
    }
    fn zeros(&self) -> Result<Vec<c64>> {
        Err(Error::NotImplemented(
            "zeros are not defined for frequency response data".into(),
        ))
    }
    fn is_frd(&self) -> bool {
        true
    }
    fn as_frd(&self) -> Option<&FrequencyResponseData> {
        Some(self)
    }
    /// `sys(1j*w)`: only purely imaginary arguments are allowed.
    fn eval_at(&self, x: c64) -> Result<CMat> {
        if x.re.abs() > 0.0 {
            return Err(Error::Value(
                "FRD.__call__ can only evaluate at purely imaginary frequencies".into(),
            ));
        }
        Ok(self.eval(&[x.im])?.remove(0))
    }
    fn frequency_response(&self, omega: &[f64]) -> Result<FrequencyResponseData> {
        let mut w = omega.to_vec();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let r = self.eval(&w)?;
        let (p, m) = (self.noutputs(), self.ninputs());
        let fresp = (0..p)
            .map(|i| {
                (0..m)
                    .map(|j| r.iter().map(|x| x[(i, j)]).collect())
                    .collect()
            })
            .collect();
        let mut f = FrequencyResponseData::new(fresp, w, self.io.dt)?;
        f.io.name = self.io.name.clone();
        f.io.inputs = self.io.inputs.clone();
        f.io.outputs = self.io.outputs.clone();
        Ok(f)
    }
    fn dcgain(&self) -> Result<Mat<f64>> {
        let r = self.eval(&[0.0])?.remove(0);
        Ok(Mat::from_fn(r.nrows(), r.ncols(), |i, j| r[(i, j)].re))
    }
}

/// Purpose: Alias `FRD` for [`FrequencyResponseData`].
/// Rationale: Python exports both names.
/// Reference: Req: SRS-FRDATA-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/frdata.py, FRD
pub type FRD = FrequencyResponseData;

/// Purpose: Create a frequency response data model (`frd(frdata, omega)`).
/// Rationale: Data form of python's factory; [`frd_from`] samples an LTI system.
/// Reference: Req: SRS-FRDATA-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/frdata.py, frd
pub fn frd(
    response: Vec<Vec<Vec<c64>>>,
    omega: Vec<f64>,
    smooth: bool,
    opts: &IoOptions,
) -> Result<FrequencyResponseData> {
    let mut f =
        FrequencyResponseData::new(response, omega, opts.dt.unwrap_or(Timebase::Unspecified))?;
    f.set_smooth(smooth)?;
    IoOptions {
        dt: None,
        ..opts.clone()
    }
    .apply(&mut f)?;
    Ok(f)
}

/// `frd(sys, omega)`: frequency response of an LTI system as FRD.
pub fn frd_from(
    sys: &dyn Lti,
    omega: &[f64],
    smooth: bool,
    opts: &IoOptions,
) -> Result<FrequencyResponseData> {
    let mut f = FrequencyResponseData::from_lti(sys, omega, smooth)?;
    opts.apply(&mut f)?;
    Ok(f)
}
