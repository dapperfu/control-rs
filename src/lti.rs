//! Linear time-invariant system interface (`control/lti.py`).
//!
//! [`Lti`] is the trait shared by [`StateSpace`], [`TransferFunction`] and
//! [`FrequencyResponseData`]; [`System`] is the enum used where python
//! accepts any LTI object.

use std::f64::consts::PI;

use crate::config;
use crate::error::{Error, Result};
use crate::frdata::FrequencyResponseData;
use crate::iosys::{InputOutputSystem, IoSignals};
use crate::linalg::{CMat, Mat, c64, logspace};
use crate::statesp::StateSpace;
use crate::xferfcn::TransferFunction;

/// Purpose: Common interface of LTI systems (python base class `LTI`).
/// Rationale: Each system type supplies poles, zeros and point evaluation; damping, DC gain, frequency response and bandwidth are derived from those exactly as in python.
/// Reference: Req: SRS-LTI-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, LTI
pub trait Lti: InputOutputSystem {
    /// System poles (`poles`).
    fn poles(&self) -> Result<Vec<c64>>;
    /// System zeros (`zeros`).
    fn zeros(&self) -> Result<Vec<c64>>;
    /// Evaluate the transfer matrix at one complex point `x` (python
    /// `sys(x)`); returns a `noutputs x ninputs` matrix.
    fn eval_at(&self, x: c64) -> Result<CMat>;
    /// True for frequency-response data (used by frequency-range logic).
    fn is_frd(&self) -> bool {
        false
    }
    /// Downcast helper: the FRD itself, when this is frequency data.
    fn as_frd(&self) -> Option<&FrequencyResponseData> {
        None
    }

    /// Evaluate at several complex points (`__call__` with an array).
    fn call(&self, x: &[c64]) -> Result<Vec<CMat>> {
        x.iter().map(|&s| self.eval_at(s)).collect()
    }

    /// Natural frequency, damping ratio and poles (`LTI.damp`).
    fn damp(&self) -> Result<(Vec<f64>, Vec<f64>, Vec<c64>)> {
        let p = self.poles()?;
        let sp: Vec<c64> = match (self.isdtime(true), self.dt().sampling_time()) {
            (true, Some(dt)) => p.iter().map(|z| z.ln() / dt).collect(),
            _ => p.clone(),
        };
        let wn: Vec<f64> = sp.iter().map(|s| s.norm()).collect();
        let zeta = sp.iter().zip(&wn).map(|(s, w)| -s.re / w).collect();
        Ok((wn, zeta, p))
    }

    /// DC gain (`LTI.dcgain`): the response at `s = 0` or `z = 1`.
    fn dcgain(&self) -> Result<Mat<f64>> {
        let x = if self.isctime(false) {
            c64::new(0.0, 0.0)
        } else {
            c64::new(1.0, 0.0)
        };
        let r = self.eval_at(x)?;
        Ok(Mat::from_fn(r.nrows(), r.ncols(), |i, j| r[(i, j)].re))
    }

    /// Frequency response at the given frequencies (`LTI.frequency_response`).
    /// Frequencies are sorted; discrete systems are evaluated at `exp(j w dt)`.
    fn frequency_response(&self, omega: &[f64]) -> Result<FrequencyResponseData> {
        let mut w = omega.to_vec();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let dt = if self.isdtime(true) {
            self.dt().sampling_time()
        } else {
            None
        };
        let s: Vec<c64> = w
            .iter()
            .map(|&wk| match dt {
                Some(dt) => c64::from_polar(1.0, wk * dt),
                None => c64::new(0.0, wk),
            })
            .collect();
        let resp = self.call(&s)?;
        let (p, m) = (self.noutputs(), self.ninputs());
        let fresp = (0..p)
            .map(|i| {
                (0..m)
                    .map(|j| resp.iter().map(|r| r[(i, j)]).collect())
                    .collect()
            })
            .collect();
        let mut frd = FrequencyResponseData::new(fresp, w, self.dt())?;
        frd.io.name = self.name().to_string();
        frd.io.inputs = self.input_labels().to_vec();
        frd.io.outputs = self.output_labels().to_vec();
        frd.plot_type = Some("bode".into());
        Ok(frd)
    }

    /// Bandwidth for a given dB drop (`LTI.bandwidth`); SISO only.
    fn bandwidth(&self, dbdrop: f64) -> Result<f64> {
        if !self.issiso() {
            return Err(Error::Type("system should be a SISO system".into()));
        }
        if dbdrop >= 0.0 || !dbdrop.is_finite() {
            return Err(Error::Value(
                "expecting dbdrop be a negative scalar in dB".into(),
            ));
        }
        let dc = self.dcgain()?[(0, 0)];
        if dc.is_infinite() {
            return Ok(f64::NAN);
        }
        let omega = default_frequency_range(&[self], false, None, None)?;
        let fr = self.frequency_response(&omega)?;
        let target = dc * 10f64.powf(dbdrop / 20.0);
        let mag: Vec<f64> = fr.fresp[0][0].iter().map(|c| c.norm()).collect();
        let Some(idx) = mag.iter().position(|&m| m - target < 0.0) else {
            return Ok(f64::INFINITY);
        };
        if idx == 0 {
            return Ok(fr.omega[0]);
        }
        let dt = if self.isdtime(true) {
            self.dt().sampling_time()
        } else {
            None
        };
        let f = |w: f64| -> Result<f64> {
            let s = match dt {
                Some(dt) => c64::from_polar(1.0, w * dt),
                None => c64::new(0.0, w),
            };
            Ok(self.eval_at(s)?[(0, 0)].norm() - dc.abs() * 10f64.powf(dbdrop / 20.0))
        };
        Ok(bisect(f, fr.omega[idx - 1], fr.omega[idx])?.abs())
    }
}

/// Bisection root finder with `scipy.optimize.root_scalar(method='bisect')`
/// default tolerances (`xtol = 2e-12`, `rtol = 4 eps`, 100 iterations).
pub fn bisect(f: impl Fn(f64) -> Result<f64>, a: f64, b: f64) -> Result<f64> {
    let (xtol, rtol) = (2e-12, 4.0 * f64::EPSILON);
    let (fa, fb) = (f(a)?, f(b)?);
    if fa * fb > 0.0 {
        return Err(Error::Value(
            "f(a) and f(b) must have different signs".into(),
        ));
    }
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    let (mut xa, mut dm, mut xm) = (a, b - a, a);
    for _ in 0..100 {
        dm *= 0.5;
        xm = xa + dm;
        let fm = f(xm)?;
        if fm * fa >= 0.0 {
            xa = xm;
        }
        if fm == 0.0 || dm.abs() < xtol + rtol * xm.abs() {
            return Ok(xm);
        }
    }
    Ok(xm)
}

// ---------------------------------------------------------------------------
// System enum
// ---------------------------------------------------------------------------

/// Any LTI system object, for APIs that accept heterogeneous systems.
#[derive(Debug, Clone, PartialEq)]
pub enum System {
    /// State-space system.
    Ss(StateSpace),
    /// Transfer function.
    Tf(TransferFunction),
    /// Frequency response data.
    Frd(FrequencyResponseData),
}

impl System {
    /// Borrow as an LTI trait object.
    pub fn as_lti(&self) -> &dyn Lti {
        match self {
            System::Ss(s) => s,
            System::Tf(s) => s,
            System::Frd(s) => s,
        }
    }
    /// Convert to state space (FRD is a `Type` error).
    pub fn to_ss(&self) -> Result<StateSpace> {
        match self {
            System::Ss(s) => Ok(s.clone()),
            System::Tf(t) => StateSpace::from_tf(t),
            System::Frd(_) => Err(Error::Type(
                "Can't convert FRD to StateSpace system.".into(),
            )),
        }
    }
    /// Convert to a transfer function (FRD is a `Type` error).
    pub fn to_tf(&self) -> Result<TransferFunction> {
        match self {
            System::Ss(s) => TransferFunction::from_ss(s),
            System::Tf(t) => Ok(t.clone()),
            System::Frd(_) => Err(Error::Type(
                "Can't convert given FRD to TransferFunction system.".into(),
            )),
        }
    }
}

impl From<StateSpace> for System {
    fn from(s: StateSpace) -> Self {
        System::Ss(s)
    }
}
impl From<TransferFunction> for System {
    fn from(s: TransferFunction) -> Self {
        System::Tf(s)
    }
}
impl From<FrequencyResponseData> for System {
    fn from(s: FrequencyResponseData) -> Self {
        System::Frd(s)
    }
}

impl InputOutputSystem for System {
    fn io(&self) -> &IoSignals {
        match self {
            System::Ss(s) => s.io(),
            System::Tf(s) => s.io(),
            System::Frd(s) => s.io(),
        }
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        match self {
            System::Ss(s) => s.io_mut(),
            System::Tf(s) => s.io_mut(),
            System::Frd(s) => s.io_mut(),
        }
    }
    fn class_name(&self) -> &'static str {
        self.as_lti().class_name()
    }
    fn has_states(&self) -> bool {
        self.as_lti().has_states()
    }
    fn repr_eval(&self) -> String {
        self.as_lti().repr_eval()
    }
}

impl Lti for System {
    fn poles(&self) -> Result<Vec<c64>> {
        self.as_lti().poles()
    }
    fn zeros(&self) -> Result<Vec<c64>> {
        self.as_lti().zeros()
    }
    fn eval_at(&self, x: c64) -> Result<CMat> {
        self.as_lti().eval_at(x)
    }
    fn is_frd(&self) -> bool {
        matches!(self, System::Frd(_))
    }
    fn as_frd(&self) -> Option<&FrequencyResponseData> {
        match self {
            System::Frd(f) => Some(f),
            _ => None,
        }
    }
    fn dcgain(&self) -> Result<Mat<f64>> {
        self.as_lti().dcgain()
    }
    fn frequency_response(&self, omega: &[f64]) -> Result<FrequencyResponseData> {
        self.as_lti().frequency_response(omega)
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// Purpose: Compute system poles (`poles`).
/// Rationale: Delegates to the system type, as python does.
/// Reference: Req: SRS-LTI-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, poles
pub fn poles(sys: &dyn Lti) -> Result<Vec<c64>> {
    sys.poles()
}

/// Purpose: Compute system zeros (`zeros`).
/// Rationale: Delegates to the system type, as python does.
/// Reference: Req: SRS-LTI-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, zeros
pub fn zeros(sys: &dyn Lti) -> Result<Vec<c64>> {
    sys.zeros()
}

/// Purpose: Natural frequencies, damping ratios and poles, optionally printed (`damp`).
/// Rationale: Table printing is user-requested output (python `doprint`), kept with the same format.
/// Reference: Req: SRS-LTI-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, damp
pub fn damp(sys: &dyn Lti, doprint: bool) -> Result<(Vec<f64>, Vec<f64>, Vec<c64>)> {
    let (wn, zeta, p) = sys.damp()?;
    if doprint {
        println!("{}", damp_table(&wn, &zeta, &p));
    }
    Ok((wn, zeta, p))
}

/// Text table printed by [`damp`].
pub fn damp_table(wn: &[f64], zeta: &[f64], p: &[c64]) -> String {
    let mut out = String::from("    Eigenvalue (pole)       Damping     Frequency");
    for ((p, z), w) in p.iter().zip(zeta).zip(wn) {
        if p.im.abs() < 1e-12 {
            out += &format!(
                "\n           {:>10}    {:>10}    {:>10}",
                fmt_g4(p.re),
                fmt_g4(1.0),
                fmt_g4(*w)
            );
        } else {
            let im = fmt_g4(p.im);
            let im = if p.im >= 0.0 { format!("+{im}") } else { im };
            out += &format!(
                "\n{:>10}{:>10}j    {:>10}    {:>10}",
                fmt_g4(p.re),
                im,
                fmt_g4(*z),
                fmt_g4(*w)
            );
        }
    }
    out
}

/// Python `%.4g` formatting.
pub fn fmt_g4(x: f64) -> String {
    fmt_g(x, 4)
}

/// Python `%.{prec}g` formatting.
pub fn fmt_g(x: f64, prec: usize) -> String {
    if x == 0.0 {
        return "0".into();
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let p = prec.max(1);
    let e = format!("{:.*e}", p - 1, x);
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if exp < -4 || exp >= p as i32 {
        let mant = trim_zeros(mant);
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        let dec = (p as i32 - 1 - exp).max(0) as usize;
        trim_zeros(&format!("{x:.dec$}"))
    }
}

fn trim_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}

/// Purpose: Evaluate an LTI system at a complex frequency (`evalfr`).
/// Rationale: Returns the full `p x m` matrix; python's squeeze to a scalar for SISO is `result[(0, 0)]`.
/// Reference: Req: SRS-LTI-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, evalfr
pub fn evalfr(sys: &dyn Lti, x: c64) -> Result<CMat> {
    sys.eval_at(x)
}

/// Keyword arguments of [`frequency_response`].
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyResponseOptions {
    /// Frequencies (rad/s). A two-element vector is treated as limits, as in python.
    pub omega: Option<Vec<f64>>,
    /// Frequency limits `(wmin, wmax)`.
    pub omega_limits: Option<(f64, f64)>,
    /// Number of points (default `freqplot.number_of_samples`).
    pub omega_num: Option<usize>,
    /// Round default range limits to decades in Hz.
    pub hz: bool,
}

impl Default for FrequencyResponseOptions {
    fn default() -> Self {
        FrequencyResponseOptions {
            omega: None,
            omega_limits: None,
            omega_num: None,
            hz: false,
        }
    }
}

/// Purpose: Default frequency range for a set of systems (`freqplot._default_frequency_range`).
/// Rationale: Needed by `frequency_response` and `bandwidth`; lives here so the core does not depend on plotting modules.
/// Reference: Req: SRS-LTI-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, _default_frequency_range
pub fn default_frequency_range<S: Lti + ?Sized>(
    syslist: &[&S],
    hz: bool,
    number_of_samples: Option<usize>,
    feature_periphery_decades: Option<f64>,
) -> Result<Vec<f64>> {
    let n = number_of_samples.unwrap_or_else(|| {
        config::get_f64("freqplot.number_of_samples").map_or(50, |x| x as usize)
    });
    let fpd = feature_periphery_decades
        .unwrap_or_else(|| config::get_f64("freqplot.feature_periphery_decades").unwrap_or(1.0));
    let mut features: Vec<f64> = Vec::new();
    let mut interesting: Vec<f64> = Vec::new();
    for sys in syslist {
        if let Some(frd) = sys.as_frd() {
            let (mn, mx) = frd
                .omega
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &w| {
                    (a.min(w), b.max(w))
                });
            features.push(mn * 10f64.powf(fpd));
            features.push(mx / 10f64.powf(fpd));
            continue;
        }
        let pz = || -> Result<Vec<c64>> {
            let mut v = sys.poles()?;
            v.extend(sys.zeros()?);
            Ok(v)
        };
        if sys.isctime(false) {
            let Ok(pz) = pz() else { continue };
            features.extend(pz.iter().map(|c| c.norm()).filter(|a| a.abs() > 1e-8));
        } else if sys.isdtime(true) {
            let dt = sys.dt().sampling_time().unwrap_or(1.0);
            interesting.push(PI / dt * 0.9);
            let Ok(pz) = pz() else { continue };
            // python takes abs() first, so every feature is real and non-negative
            for a in pz.iter().map(|c| c.norm()) {
                if a <= 0.0 || (a - 1.0).abs() < 1e-10 {
                    continue;
                }
                features.push((a.ln() / dt).abs());
            }
        }
    }
    if features.is_empty() {
        features.push(1.0);
    }
    let conv = |f: f64| {
        if hz {
            (f / (2.0 * PI)).log10()
        } else {
            f.log10()
        }
    };
    let fl: Vec<f64> = features.iter().map(|&f| conv(f)).collect();
    let mn = fl.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = fl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lo = (mn - fpd).round_ties_even();
    let mut hi = (mx + fpd).round_ties_even();
    if hz {
        lo += (2.0 * PI).log10();
        hi += (2.0 * PI).log10();
    }
    if !interesting.is_empty() {
        lo = lo.min(
            interesting
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .log10(),
        );
        hi = hi.max(
            interesting
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .log10(),
        );
    }
    Ok(logspace(lo, hi, n))
}

/// Frequency vector selection (`freqplot._determine_omega_vector`):
/// returns `(omega, omega_range_given)`.
pub fn determine_omega_vector(
    syslist: &[&dyn Lti],
    opts: &FrequencyResponseOptions,
) -> Result<(Vec<f64>, bool)> {
    let num = opts.omega_num.unwrap_or_else(|| {
        config::get_f64("freqplot.number_of_samples").map_or(50, |x| x as usize)
    });
    let (mut omega, mut limits) = (opts.omega.clone(), opts.omega_limits);
    if omega.is_none() || limits.is_none() {
        if let Some(w) = &omega {
            if w.len() == 2 {
                limits = Some((w[0], w[1]));
                omega = None;
            }
        }
    }
    match (omega, limits) {
        (Some(w), _) => Ok((w, true)),
        (None, Some((a, b))) => Ok((logspace(a.log10(), b.log10(), num), true)),
        (None, None) => Ok((
            default_frequency_range(syslist, opts.hz, Some(num), None)?,
            false,
        )),
    }
}

/// Purpose: Frequency response of an LTI system (`frequency_response`).
/// Rationale: Same omega selection as python; FRD systems without interpolation keep their own grid, discrete systems are limited to the Nyquist frequency unless a range was given.
/// Reference: Req: SRS-LTI-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, frequency_response
pub fn frequency_response(
    sys: &dyn Lti,
    opts: &FrequencyResponseOptions,
) -> Result<FrequencyResponseData> {
    Ok(frequency_response_list(&[sys], opts)?.remove(0))
}

/// List form of [`frequency_response`] (python `FrequencyResponseList`).
pub fn frequency_response_list(
    syslist: &[&dyn Lti],
    opts: &FrequencyResponseOptions,
) -> Result<Vec<FrequencyResponseData>> {
    let (omega, given) = determine_omega_vector(syslist, opts)?;
    syslist
        .iter()
        .map(|sys| {
            let w = match sys.as_frd() {
                Some(f) if !f.has_ifunc() && !given => f.omega.clone(),
                _ => {
                    let mut w = omega.clone();
                    if sys.isdtime(true) && !given {
                        let ny = PI / sys.dt().sampling_time().unwrap_or(1.0);
                        w.retain(|&x| x < ny);
                    }
                    w
                }
            };
            sys.frequency_response(&w)
        })
        .collect()
}

/// Purpose: Legacy frequency response (`freqresp`, deprecated in python).
/// Rationale: Pass-through to [`frequency_response`] with explicit frequencies.
/// Reference: Req: SRS-LTI-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, freqresp
pub fn freqresp(sys: &dyn Lti, omega: &[f64]) -> Result<FrequencyResponseData> {
    frequency_response(
        sys,
        &FrequencyResponseOptions {
            omega: Some(omega.to_vec()),
            ..Default::default()
        },
    )
}

/// Purpose: Zero-frequency (DC) gain (`dcgain`).
/// Rationale: Delegates to the system type.
/// Reference: Req: SRS-LTI-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, dcgain
pub fn dcgain(sys: &dyn Lti) -> Result<Mat<f64>> {
    sys.dcgain()
}

/// Purpose: Bandwidth of a SISO system for a dB drop (`bandwidth`).
/// Rationale: Delegates to [`Lti::bandwidth`] (bisection as in scipy root_scalar).
/// Reference: Req: SRS-LTI-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/lti.py, bandwidth
pub fn bandwidth(sys: &dyn Lti, dbdrop: f64) -> Result<f64> {
    sys.bandwidth(dbdrop)
}
