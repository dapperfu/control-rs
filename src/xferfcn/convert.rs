//! Transfer-function conversions: common denominators, state space to
//! transfer function, and sampling.

use rlicot::t::tb04::{Tb04adRowcol, tb04ad};
use super::{PolyMatrix, TransferFunction, tf2zpk, zpk2tf};
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::{Mat, c64, poly, roots};
use crate::lti::Lti;
use crate::statesp::{SampleMethod, StateSpace};

/// Result of [`TransferFunction::common_den`]: numerators `[i][j][k]`
/// (padded, `max(p,m) x max(p,m) x kd`), denominators (`m x kd`) and
/// denominator orders (one per input).
pub type CommonDen = (Vec<Vec<Vec<f64>>>, Mat<f64>, Vec<usize>);

fn isclose(a: f64, b: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + 1e-5 * b.abs()
}

impl TransferFunction {
    /// Purpose: Column-wise common denominators and adjusted numerators (`_common_den`).
    /// Rationale: Same pole collection and matching tolerances as python; returns `None` (python `num = None`) for a non-proper entry when `allow_nonproper`.
    /// Reference: Req: SRS-XFERFCN-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/xferfcn.py, TransferFunction._common_den
    pub fn common_den(
        &self,
        imag_tol: Option<f64>,
        allow_nonproper: bool,
    ) -> Result<Option<CommonDen>> {
        let (num, den, order, nonproper) = self.common_den_impl(imag_tol, allow_nonproper)?;
        if nonproper {
            Ok(None)
        } else {
            Ok(Some((num, den, order)))
        }
    }

    /// Denominator part of `_common_den(allow_nonproper=True)`.
    pub(crate) fn common_den_nonproper(&self, imag_tol: Option<f64>) -> Result<CommonDen> {
        let (num, den, order, _) = self.common_den_impl(imag_tol, true)?;
        Ok((num, den, order))
    }

    #[allow(clippy::type_complexity)]
    fn common_den_impl(
        &self,
        imag_tol: Option<f64>,
        allow_nonproper: bool,
    ) -> Result<(Vec<Vec<Vec<f64>>>, Mat<f64>, Vec<usize>, bool)> {
        let (p, m) = (self.noutputs(), self.ninputs());
        let eps = f64::EPSILON;
        let real_tol = (eps * (m * p) as f64).sqrt();
        let imag_tol = imag_tol.unwrap_or(2.0 * real_tol);
        struct PS {
            z: Vec<c64>,
            p: Vec<c64>,
            k: f64,
            missing: Vec<usize>,
            known: usize,
        }
        let mut poleset: Vec<Vec<PS>> = Vec::new();
        for i in 0..p {
            let mut row = Vec::new();
            for j in 0..m {
                if self.num[i][j]
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, x| a.max(x.abs()))
                    <= eps
                {
                    row.push(PS {
                        z: vec![],
                        p: roots(&self.den[i][j])?,
                        k: 0.0,
                        missing: vec![],
                        known: 0,
                    });
                } else {
                    let (z, pp, k) = tf2zpk(&self.num[i][j], &self.den[i][j])?;
                    row.push(PS {
                        z,
                        p: pp,
                        k,
                        missing: vec![],
                        known: 0,
                    });
                }
            }
            poleset.push(row);
        }
        let mut poles: Vec<Vec<c64>> = vec![Vec::new(); m];
        for j in 0..m {
            for i in 0..p {
                let current = poleset[i][j].p.clone();
                let mut nothave = vec![true; current.len()];
                for (ip, pl) in poles[j].iter().enumerate() {
                    let hit = current.iter().enumerate().position(|(k, c)| {
                        nothave[k]
                            && isclose(c.re, pl.re, real_tol)
                            && isclose(c.im, pl.im, imag_tol)
                    });
                    match hit {
                        Some(k) => nothave[k] = false,
                        None => poleset[i][j].missing.push(ip),
                    }
                }
                for (h, c) in nothave.iter().zip(&current) {
                    if *h {
                        let c = if c.im.abs() < imag_tol {
                            c64::new(c.re, 0.0)
                        } else {
                            *c
                        };
                        poles[j].push(c);
                    }
                }
                poleset[i][j].known = poles[j].len();
            }
        }
        let maxindex = poles.iter().map(|v| v.len()).max().unwrap_or(0);
        let mut den = Mat::<f64>::zeros(m, maxindex + 1);
        let nn = p.max(m).max(1);
        let mut num = vec![vec![vec![0.0; maxindex + 1]; nn]; nn];
        let mut order = vec![0usize; m];
        let mut nonproper = false;
        for j in 0..m {
            if poles[j].is_empty() {
                den[(j, 0)] = 1.0;
                for i in 0..p {
                    num[i][j][0] = poleset[i][j].k;
                }
            } else {
                let mi = poles[j].len();
                let d = poly(&poles[j]);
                for (k, v) in d.iter().enumerate() {
                    den[(j, k)] = *v;
                }
                order[j] = mi;
                for i in 0..p {
                    let ps = &poleset[i][j];
                    let mut nz = ps.z.clone();
                    for &ip in ps
                        .missing
                        .iter()
                        .chain((ps.known..mi).collect::<Vec<_>>().iter())
                    {
                        nz.push(poles[j][ip]);
                    }
                    let np: Vec<f64> = poly(&nz).into_iter().map(|c| c * ps.k).collect();
                    if np.len() > mi + 1 {
                        if allow_nonproper {
                            // python breaks only the output loop and keeps
                            // building the remaining input denominators
                            nonproper = true;
                            break;
                        }
                        return Err(Error::Value(format!(
                            "{}is not a proper transfer function. The degree of the numerators must not exceed the degree of the denominators.",
                            self.to_str()
                        )));
                    }
                    let off = mi + 1 - np.len();
                    for (k, v) in np.iter().enumerate() {
                        num[i][j][off + k] = *v;
                    }
                }
            }
        }
        Ok((num, den, order, nonproper))
    }

    /// Purpose: Convert a state-space system to a transfer function (`_convert_to_transfer_function`).
    /// Rationale: Static systems give `D`; otherwise SLICOT TB04AD through `rlicot` with python's slycot arguments (`rowcol = 'R'`, `tol1 = tol2 = 0`): each output row is a polynomial vector over its monic least common denominator from a minimal realization.
    /// Assumptions: As python, every row's numerators and denominator keep the padded length `max(index) + 1` that slycot returns, with zeros past row `i`'s degree `index[i]`; a lower-degree row is therefore multiplied by `s^k / s^k`, exactly as python-control's coefficients.
    /// Reference: Req: SRS-XFERFCN-004, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: Plan TODO Phase 3, plans/20261219_234622_use-rlicot-sb10-and-tb04ad.md
    /// Reference: python-control/control/xferfcn.py, _convert_to_transfer_function
    /// Reference: SLICOT TB04AD
    pub fn from_ss(sys: &StateSpace) -> Result<TransferFunction> {
        let (p, m, n) = (sys.noutputs(), sys.ninputs(), sys.nstates());
        let (num, den): (PolyMatrix, PolyMatrix) = if n == 0 {
            (
                (0..p)
                    .map(|i| (0..m).map(|j| vec![sys.d[(i, j)]]).collect())
                    .collect(),
                vec![vec![vec![1.0]; m]; p],
            )
        } else {
            let (mut a, mut b, mut c, mut d) =
                (sys.a.clone(), sys.b.clone(), sys.c.clone(), sys.d.clone());
            let r = tb04ad(Tb04adRowcol::Rows, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0, 0.0)?;
            let kd = r.index.iter().copied().max().unwrap_or(0) + 1;
            let coef = |i: usize, k: usize, v: f64| if k <= r.index[i] { v } else { 0.0 };
            let num = (0..p)
                .map(|i| {
                    (0..m)
                        .map(|j| (0..kd).map(|k| coef(i, k, r.ucoeff[k][(i, j)])).collect())
                        .collect()
                })
                .collect();
            let den = (0..p)
                .map(|i| vec![(0..kd).map(|k| coef(i, k, r.dcoeff[(i, k)])).collect(); m])
                .collect();
            (num, den)
        };
        let mut t = TransferFunction::new_dt(num, den, sys.io.dt)?;
        t.io.name = sys.io.name.clone();
        t.io.inputs = sys.io.inputs.clone();
        t.io.outputs = sys.io.outputs.clone();
        Ok(t)
    }

    /// Purpose: Convert a continuous-time SISO transfer function to discrete time (`TransferFunction.sample`).
    /// Rationale: Matched pole-zero mapping per python `_c2d_matched`; other methods go through state space and `cont2discrete`, as scipy does for `(num, den)` input.
    /// Reference: Req: SRS-XFERFCN-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/xferfcn.py, TransferFunction.sample
    pub fn sample(
        &self,
        ts: f64,
        method: SampleMethod,
        prewarp_frequency: Option<f64>,
        name: Option<&str>,
        copy_names: bool,
    ) -> Result<TransferFunction> {
        if !self.isctime(false) {
            return Err(Error::Value("System must be continuous-time system".into()));
        }
        if !self.issiso() {
            return Err(Error::MimoNotImplemented(
                "Not implemented for MIMO systems".into(),
            ));
        }
        let mut sysd = if method == SampleMethod::Matched {
            c2d_matched(self, ts)?
        } else {
            let (a, b, c, d) = crate::statesp::tf2ss_siso(&self.num[0][0], &self.den[0][0])?;
            let s = StateSpace::new_dt(a, b, c, d, Timebase::Continuous)?;
            let sd = s.sample(ts, method, prewarp_frequency, None, false)?;
            // scipy's ss2tf on the sampled realization
            let t = TransferFunction::from_ss(&sd)?;
            TransferFunction::siso(
                t.num[0][0].clone(),
                t.den[0][0].clone(),
                Timebase::from_f64(ts)?,
            )?
        };
        if copy_names {
            sysd.copy_names_from(self, Some("sampled"));
        }
        if let Some(n) = name {
            sysd.set_name(n)?;
        }
        Ok(sysd)
    }
}

/// `_c2d_matched`: pole-zero matching with origin factors handled as in python.
fn c2d_matched(sys: &TransferFunction, ts: f64) -> Result<TransferFunction> {
    let (sz, sp, sk) = tf2zpk(&sys.num[0][0], &sys.den[0][0])?;
    let one = c64::new(1.0, 0.0);
    let (mut oz, mut op) = (0i32, 0i32);
    let (mut numgain, mut dengain) = (c64::new(sk, 0.0), one);
    let (mut pre_n, mut pre_d) = (one, one);
    let zz: Vec<c64> = sz
        .iter()
        .map(|&s| {
            let z = (s * ts).exp();
            if s == c64::new(0.0, 0.0) {
                oz += 1;
            } else {
                numgain *= -s;
                pre_n *= one - z;
            }
            z
        })
        .collect();
    let zp: Vec<c64> = sp
        .iter()
        .map(|&s| {
            let z = (s * ts).exp();
            if s == c64::new(0.0, 0.0) {
                op += 1;
            } else {
                dengain *= -s;
                pre_d *= one - z;
            }
            z
        })
        .collect();
    let zgain = pre_n / pre_d;
    let gain = if oz != 0 || op != 0 {
        (numgain / dengain).re * ts.powi(op - oz) / zgain.re
    } else {
        sys.dcgain()?[(0, 0)] / zgain.re
    };
    let (n, d) = zpk2tf(&zz, &zp, gain);
    TransferFunction::siso(n, d, Timebase::from_f64(ts)?)
}
