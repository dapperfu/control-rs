//! State-space conversions: sampling, minimal realization and
//! transfer function to state space.

use super::StateSpace;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::{Mat, expm, eye, hstack, solve, vstack};
use crate::xferfcn::TransferFunction;

/// Discretization method of [`StateSpace::sample`] /
/// `TransferFunction::sample` (python `method=` string).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SampleMethod {
    /// `'zoh'`: zero-order hold (default).
    Zoh,
    /// `'foh'`: first-order hold.
    Foh,
    /// `'impulse'`: impulse-invariant.
    Impulse,
    /// `'gbt'`: generalized bilinear transformation with parameter `alpha`.
    Gbt(f64),
    /// `'bilinear'` / `'tustin'` (`gbt` with alpha 0.5).
    Bilinear,
    /// `'euler'` (forward difference, `gbt` with alpha 0).
    Euler,
    /// `'backward_diff'` (`gbt` with alpha 1).
    BackwardDiff,
    /// `'matched'` pole-zero matching (transfer functions only).
    Matched,
}

impl SampleMethod {
    /// Parse the python method string (`alpha` is used by `'gbt'`).
    pub fn parse(method: &str, alpha: Option<f64>) -> Result<Self> {
        Ok(match method {
            "zoh" => SampleMethod::Zoh,
            "foh" => SampleMethod::Foh,
            "impulse" => SampleMethod::Impulse,
            "gbt" => SampleMethod::Gbt(alpha.ok_or_else(|| {
                Error::Value(
                    "Alpha parameter must be within the interval [0,1] for the gbt method".into(),
                )
            })?),
            "bilinear" | "tustin" => SampleMethod::Bilinear,
            "euler" => SampleMethod::Euler,
            "backward_diff" => SampleMethod::BackwardDiff,
            "matched" => SampleMethod::Matched,
            _ => {
                return Err(Error::Value(format!(
                    "Unknown transformation method '{method}'"
                )));
            }
        })
    }

    fn alpha(&self) -> Option<f64> {
        match *self {
            SampleMethod::Gbt(a) => Some(a),
            SampleMethod::Bilinear => Some(0.5),
            SampleMethod::Euler => Some(0.0),
            SampleMethod::BackwardDiff => Some(1.0),
            _ => None,
        }
    }
}

/// Purpose: Continuous-to-discrete conversion of `(A, B, C, D)` (`scipy.signal.cont2discrete`).
/// Rationale: Same formulas as scipy for zoh, foh, impulse and the gbt family, so sampled systems match python.
/// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: scipy/signal/_lti_conversion.py, cont2discrete
pub fn cont2discrete(
    a: &Mat<f64>,
    b: &Mat<f64>,
    c: &Mat<f64>,
    d: &Mat<f64>,
    dt: f64,
    method: SampleMethod,
) -> Result<(Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>)> {
    let (n, m) = (a.nrows(), b.ncols());
    if let Some(alpha) = method.alpha() {
        if !(0.0..=1.0).contains(&alpha) {
            return Err(Error::Value(
                "Alpha parameter must be within the interval [0,1] for the gbt method".into(),
            ));
        }
        let ima = eye(n) - alpha * dt * a;
        let ad = solve(ima.as_ref(), (eye(n) + (1.0 - alpha) * dt * a).as_ref())?;
        let bd = solve(ima.as_ref(), (dt * b).as_ref())?;
        let cd = solve(ima.transpose(), c.transpose())?
            .transpose()
            .to_owned();
        let dd = d + alpha * (c * &bd);
        return Ok((ad, bd, cd, dd));
    }
    match method {
        SampleMethod::Zoh => {
            let em = vstack(&[
                hstack(&[a.as_ref(), b.as_ref()])?.as_ref(),
                Mat::<f64>::zeros(m, n + m).as_ref(),
            ])?;
            let ms = expm((dt * &em).as_ref())?;
            let ad = Mat::from_fn(n, n, |i, j| ms[(i, j)]);
            let bd = Mat::from_fn(n, m, |i, j| ms[(i, n + j)]);
            Ok((ad, bd, c.clone(), d.clone()))
        }
        SampleMethod::Foh => {
            let mut em = Mat::<f64>::zeros(n + 2 * m, n + 2 * m);
            for i in 0..n {
                for j in 0..n {
                    em[(i, j)] = a[(i, j)] * dt;
                }
                for j in 0..m {
                    em[(i, n + j)] = b[(i, j)] * dt;
                }
            }
            for k in 0..m {
                em[(n + k, n + m + k)] = 1.0;
            }
            let ms = expm(em.as_ref())?;
            let ms11 = Mat::from_fn(n, n, |i, j| ms[(i, j)]);
            let ms12 = Mat::from_fn(n, m, |i, j| ms[(i, n + j)]);
            let ms13 = Mat::from_fn(n, m, |i, j| ms[(i, n + m + j)]);
            let bd = &ms12 - &ms13 + &ms11 * &ms13;
            let dd = d + c * &ms13;
            Ok((ms11, bd, c.clone(), dd))
        }
        SampleMethod::Impulse => {
            let ad = expm((dt * a).as_ref())?;
            let bd = &ad * b * dt;
            let dd = c * b * dt;
            Ok((ad, bd, c.clone(), dd))
        }
        _ => Err(Error::Value("Unknown transformation method".into())),
    }
}

impl StateSpace {
    /// Purpose: Convert a continuous-time system to discrete time (`StateSpace.sample`).
    /// Rationale: Uses [`cont2discrete`]; bilinear prewarping rescales the sampling time as python does.
    /// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/statesp.py, StateSpace.sample
    pub fn sample(
        &self,
        ts: f64,
        method: SampleMethod,
        prewarp_frequency: Option<f64>,
        name: Option<&str>,
        copy_names: bool,
    ) -> Result<StateSpace> {
        if !self.isctime(false) {
            return Err(Error::Value("System must be continuous-time system".into()));
        }
        if method == SampleMethod::Matched {
            return Err(Error::Value(
                "Unknown transformation method 'matched'".into(),
            ));
        }
        let twarp = match prewarp_frequency {
            Some(w) if method.alpha() == Some(0.5) => 2.0 * (w * ts / 2.0).tan() / w,
            _ => ts,
        };
        let (ad, bd, cd, dd) = cont2discrete(&self.a, &self.b, &self.c, &self.d, twarp, method)?;
        let mut sysd = StateSpace::raw(ad, bd, cd, dd, Timebase::from_f64(ts)?)?;
        if copy_names {
            sysd.copy_names_from(self, Some("sampled"));
            if let Some(n) = name {
                sysd.set_name(n)?;
            }
        }
        Ok(sysd)
    }

    /// Purpose: Remove unobservable and uncontrollable states (`StateSpace.minreal`).
    /// Rationale: SLICOT TB01PD (job 'M', equil 'S'), the routine python calls through slycot.
    /// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/statesp.py, StateSpace.minreal
    pub fn minreal(&self, tol: f64) -> Result<StateSpace> {
        let (n, m, p) = (self.nstates(), self.ninputs(), self.noutputs());
        if n == 0 {
            return Ok(self.clone());
        }
        let mx = m.max(p).max(1);
        let mut a = self.a.clone();
        let mut b = Mat::<f64>::zeros(n, mx);
        let mut c = Mat::<f64>::zeros(mx, n);
        for i in 0..n {
            for j in 0..m {
                b[(i, j)] = self.b[(i, j)];
            }
        }
        for i in 0..p {
            for j in 0..n {
                c[(i, j)] = self.c[(i, j)];
            }
        }
        let r = rlicot::t::tb01::tb01pd(
            rlicot::t::tb01::Tb01pdJob::Minimal,
            rlicot::a::ag08::Equil::Scale,
            m,
            p,
            a.as_mut(),
            b.as_mut(),
            c.as_mut(),
            tol,
        )?;
        let nr = r.nr;
        StateSpace::raw(
            Mat::from_fn(nr, nr, |i, j| a[(i, j)]),
            Mat::from_fn(nr, m, |i, j| b[(i, j)]),
            Mat::from_fn(p, nr, |i, j| c[(i, j)]),
            self.d.clone(),
            self.io.dt,
        )
    }

    /// Purpose: Convert a transfer function to state space (`_convert_to_statespace`).
    /// Rationale: Static gains become `D`; SISO systems use scipy's controller canonical form (python's no-slycot path, which defines the reference values); MIMO systems use SLICOT TD04AD on the column common denominator, as python's slycot path.
    /// Reference: Req: SRS-STATESP-005, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/statesp.py, _convert_to_statespace
    pub fn from_tf(tf: &TransferFunction) -> Result<StateSpace> {
        let (p, m) = (tf.noutputs(), tf.ninputs());
        let nonproper = tf
            .num
            .iter()
            .flatten()
            .zip(tf.den.iter().flatten())
            .any(|(n, d)| n.len() > d.len());
        if nonproper {
            return Err(Error::Value(
                "transfer function is non-proper; can't convert to StateSpace system".into(),
            ));
        }
        let maxn = tf.num.iter().flatten().map(|v| v.len()).max().unwrap_or(1);
        let maxd = tf.den.iter().flatten().map(|v| v.len()).max().unwrap_or(1);
        let mut out = if maxn == 1 && maxd == 1 {
            let d = Mat::from_fn(p, m, |i, j| tf.num[i][j][0] / tf.den[i][j][0]);
            StateSpace::with_options(
                Mat::zeros(0, 0),
                Mat::zeros(0, m),
                Mat::zeros(p, 0),
                d,
                &crate::iosys::IoOptions::dt(tf.io.dt),
            )?
        } else if tf.issiso() {
            let (a, b, c, d) = tf2ss_siso(&tf.num[0][0], &tf.den[0][0])?;
            StateSpace::raw(a, b, c, d, tf.io.dt)?
        } else {
            let (num, den, denorder) = tf
                .common_den(None, false)?
                .ok_or_else(|| Error::Value("transfer function is not proper".into()))?;
            let kd = den.ncols();
            let ucoeff: Vec<Mat<f64>> = (0..kd)
                .map(|k| Mat::from_fn(p, m, |i, j| num[i][j][k]))
                .collect();
            let r = rlicot::t::td04::td04ad(
                rlicot::t::td03::RowCol::Columns,
                m,
                p,
                &denorder,
                den.as_ref(),
                &ucoeff,
                0.0,
            )?;
            StateSpace::raw(r.a, r.b, r.c, r.d, tf.io.dt)?
        };
        out.io.name = tf.io.name.clone();
        out.io.inputs = tf.io.inputs.clone();
        out.io.outputs = tf.io.outputs.clone();
        Ok(out)
    }
}

/// Purpose: SISO transfer function to controller canonical form (`scipy.signal.tf2ss`).
/// Rationale: Reproduces scipy's realization so converted systems match the reference values.
/// Reference: Req: SRS-STATESP-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: scipy/signal/_lti_conversion.py, tf2ss
pub fn tf2ss_siso(num: &[f64], den: &[f64]) -> Result<(Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>)> {
    let den = crate::linalg::poly_trim(den);
    if den == [0.0] {
        return Err(Error::Value(
            "Denominator must have at least one nonzero element.".into(),
        ));
    }
    let num: Vec<f64> = crate::linalg::poly_trim(num)
        .iter()
        .map(|x| x / den[0])
        .collect();
    let den: Vec<f64> = den.iter().map(|x| x / den[0]).collect();
    let (nn, mm) = (num.len(), den.len());
    if nn > mm {
        return Err(Error::Value(
            "Improper transfer function. `num` is longer than `den`.".into(),
        ));
    }
    let mut nump = vec![0.0; mm - nn];
    nump.extend(num);
    let d = Mat::from_fn(1, 1, |_, _| nump[0]);
    if mm == 1 {
        return Ok((Mat::zeros(0, 0), Mat::zeros(0, 1), Mat::zeros(1, 0), d));
    }
    let k = mm - 1;
    let a = Mat::from_fn(k, k, |i, j| {
        if i == 0 {
            -den[j + 1]
        } else if i == j + 1 {
            1.0
        } else {
            0.0
        }
    });
    let b = Mat::from_fn(k, 1, |i, _| if i == 0 { 1.0 } else { 0.0 });
    let c = Mat::from_fn(1, k, |_, j| nump[j + 1] - nump[0] * den[j + 1]);
    Ok((a, b, c, d))
}
