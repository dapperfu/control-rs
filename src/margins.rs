//! Stability margins (`control/margins.py`).
//!
//! Gain, phase and stability margins of SISO loop transfer functions by the
//! polynomial method (continuous and discrete time) or by interpolation of
//! frequency response data, plus disk margins.

use std::f64::consts::PI;

use crate::ctrlutil::mag2db;
use crate::error::{Error, Result};
use crate::frdata::FrequencyResponseData;
use crate::iosys::InputOutputSystem;
use crate::linalg::{Mat, c64, polyder, polymul, polysub, polyval_re, roots};
use crate::lti::{Lti, System, default_frequency_range};
use crate::statesp::StateSpace;
use crate::xferfcn::TransferFunction;

/// Method used by [`stability_margins`] (python `method=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MarginMethod {
    /// Polynomial method, falling back to `Frd` for ill-conditioned discrete systems.
    #[default]
    Best,
    /// Polynomial method only.
    Poly,
    /// Numerical interpolation of a frequency response.
    Frd,
}

impl MarginMethod {
    /// Parse python's method string (`'best'`, `'poly'`, `'frd'`).
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "best" => Ok(Self::Best),
            "poly" => Ok(Self::Poly),
            "frd" => Ok(Self::Frd),
            _ => Err(Error::Value(format!("method {s} unknown"))),
        }
    }
}

/// Keyword arguments of [`stability_margins`] (`epsw`, `method`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StabilityMarginsOptions {
    /// Frequencies below this value are treated as static gain (default 0).
    pub epsw: f64,
    /// Computation method (default `Best`).
    pub method: MarginMethod,
}

/// Loop data accepted by the margin functions: an LTI system or the
/// `(mag, phase_deg, omega)` triple of python.
#[derive(Debug, Clone)]
pub enum MarginData {
    /// A linear system.
    Sys(System),
    /// Magnitude (absolute), phase (degrees) and frequency (rad/s).
    MagPhase {
        /// Magnitude.
        mag: Vec<f64>,
        /// Phase in degrees.
        phase: Vec<f64>,
        /// Frequencies in rad/s.
        omega: Vec<f64>,
    },
}

impl From<System> for MarginData {
    fn from(s: System) -> Self {
        MarginData::Sys(s)
    }
}
impl From<&System> for MarginData {
    fn from(s: &System) -> Self {
        MarginData::Sys(s.clone())
    }
}
impl From<StateSpace> for MarginData {
    fn from(s: StateSpace) -> Self {
        MarginData::Sys(s.into())
    }
}
impl From<&StateSpace> for MarginData {
    fn from(s: &StateSpace) -> Self {
        MarginData::Sys(s.clone().into())
    }
}
impl From<TransferFunction> for MarginData {
    fn from(s: TransferFunction) -> Self {
        MarginData::Sys(s.into())
    }
}
impl From<&TransferFunction> for MarginData {
    fn from(s: &TransferFunction) -> Self {
        MarginData::Sys(s.clone().into())
    }
}
impl From<FrequencyResponseData> for MarginData {
    fn from(s: FrequencyResponseData) -> Self {
        MarginData::Sys(s.into())
    }
}
impl From<&FrequencyResponseData> for MarginData {
    fn from(s: &FrequencyResponseData) -> Self {
        MarginData::Sys(s.clone().into())
    }
}

/// Minimum margins (python `stability_margins(returnall=False)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Margins {
    /// Gain margin (absolute).
    pub gm: f64,
    /// Phase margin (degrees).
    pub pm: f64,
    /// Stability margin (minimum distance of the Nyquist curve to -1).
    pub sm: f64,
    /// Phase crossover frequency (gain margin).
    pub wpc: f64,
    /// Gain crossover frequency (phase margin).
    pub wgc: f64,
    /// Frequency of the stability margin.
    pub wms: f64,
}

/// All margins found (python `stability_margins(returnall=True)`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AllMargins {
    /// Gain margins.
    pub gm: Vec<f64>,
    /// Phase margins (degrees).
    pub pm: Vec<f64>,
    /// Stability margins.
    pub sm: Vec<f64>,
    /// Phase crossover frequencies.
    pub wpc: Vec<f64>,
    /// Gain crossover frequencies.
    pub wgc: Vec<f64>,
    /// Stability margin frequencies.
    pub wms: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Scalar numerical helpers (scipy.optimize.brentq / minimize_scalar)
// ---------------------------------------------------------------------------

/// Brent's root finder on a sign-changing bracket (scipy `brentq`,
/// xtol 2e-12, rtol 4 eps).
pub(crate) fn brentq(f: impl Fn(f64) -> f64, a: f64, b: f64) -> Result<f64> {
    let (xtol, rtol) = (2e-12, 4.0 * f64::EPSILON);
    let (mut xpre, mut xcur) = (a, b);
    let (mut fpre, mut fcur) = (f(xpre), f(xcur));
    if fpre * fcur > 0.0 {
        return Err(Error::Value("f(a) and f(b) must have different signs".into()));
    }
    if fpre == 0.0 {
        return Ok(xpre);
    }
    if fcur == 0.0 {
        return Ok(xcur);
    }
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..100 {
        if fpre != 0.0 && fcur != 0.0 && fpre.signum() != fcur.signum() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return Ok(xcur);
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = f(xcur);
    }
    Ok(xcur)
}

/// Brent minimisation of a unimodal function on `[a, b]` (scipy
/// `minimize_scalar` / `fminbound` with xtol 1.48e-8).
pub(crate) fn minimize_bounded(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let gr = 0.5 * (3.0 - 5f64.sqrt());
    let (mut a, mut b) = (a.min(b), a.max(b));
    let mut x = a + gr * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = f(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut d, mut e): (f64, f64) = (0.0, 0.0);
    for _ in 0..500 {
        let m = 0.5 * (a + b);
        let tol = 1.48e-8 * x.abs() + 1e-11;
        let t2 = 2.0 * tol;
        if (x - m).abs() <= t2 - 0.5 * (b - a) {
            break;
        }
        let mut golden = true;
        if e.abs() > tol {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            if p.abs() < (0.5 * q * e).abs() && p > q * (a - x) && p < q * (b - x) {
                e = d;
                d = p / q;
                let u = x + d;
                if u - a < t2 || b - u < t2 {
                    d = if x < m { tol } else { -tol };
                }
                golden = false;
            }
        }
        if golden {
            e = if x < m { b - x } else { a - x };
            d = gr * e;
        }
        let u = if d.abs() >= tol {
            x + d
        } else {
            x + if d > 0.0 { tol } else { -tol }
        };
        let fu = f(u);
        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    x
}

// ---------------------------------------------------------------------------
// Polynomial helpers (python _poly_iw*, _poly_z*)
// ---------------------------------------------------------------------------

/// Complex polynomial product.
fn cpolymul(a: &[c64], b: &[c64]) -> Vec<c64> {
    let mut r = vec![c64::new(0.0, 0.0); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            r[i + j] += x * y;
        }
    }
    r
}

/// `p(s)` evaluated at `s = i w` as a complex coefficient vector (`_poly_iw`).
fn poly_iw(p: &[f64]) -> Vec<c64> {
    let n = p.len();
    p.iter()
        .enumerate()
        .map(|(k, &c)| c64::new(0.0, 1.0).powi((n - 1 - k) as i32) * c)
        .collect()
}

/// `|p(iw)|^2` as a real polynomial in `w` (`_poly_iw_sqr`).
fn poly_iw_sqr(p: &[c64]) -> Vec<f64> {
    let conj: Vec<c64> = p.iter().map(|c| c.conj()).collect();
    cpolymul(p, &conj).iter().map(|c| c.re).collect()
}

/// Real roots (numpy `isreal`: exact zero imaginary part).
fn real_roots(p: &[f64]) -> Result<Vec<f64>> {
    Ok(roots(p)?.into_iter().filter(|r| r.im == 0.0).map(|r| r.re).collect())
}

/// `np.roots` as LAPACK `dgeev` computes it: the companion matrix is
/// balanced (Parlett-Reinsch, radix 2) before the eigenvalue solve. The
/// stability-margin polynomial spans many decades and loses its small roots
/// without it (margin_test.py::test_zmore_stability_margins).
fn balanced_roots(p: &[f64]) -> Result<Vec<c64>> {
    let first = p.iter().position(|x| *x != 0.0);
    let last = p.iter().rposition(|x| *x != 0.0);
    let (Some(f), Some(l)) = (first, last) else { return Ok(vec![]) };
    let q = &p[f..=l];
    let n = q.len() - 1;
    let mut r = vec![c64::new(0.0, 0.0); p.len() - 1 - l];
    if n == 0 {
        return Ok(r);
    }
    let mut a = Mat::from_fn(n, n, |i, j| {
        if i == 0 {
            -q[j + 1] / q[0]
        } else if i == j + 1 {
            1.0
        } else {
            0.0
        }
    });
    let mut done = false;
    while !done {
        done = true;
        for i in 0..n {
            let c: f64 = (0..n).filter(|&j| j != i).map(|j| a[(j, i)].abs()).sum();
            let rr: f64 = (0..n).filter(|&j| j != i).map(|j| a[(i, j)].abs()).sum();
            if c == 0.0 || rr == 0.0 {
                continue;
            }
            let (mut f, mut c2) = (1.0, c);
            while c2 < rr / 2.0 {
                f *= 2.0;
                c2 *= 4.0;
            }
            while c2 >= rr * 2.0 {
                f /= 2.0;
                c2 /= 4.0;
            }
            if c * f + rr / f < 0.95 * (c + rr) {
                done = false;
                for j in 0..n {
                    a[(i, j)] /= f;
                    a[(j, i)] *= f;
                }
            }
        }
    }
    r.extend(crate::linalg::eigvals(a.as_ref())?);
    Ok(r)
}

fn re(v: &[c64]) -> Vec<f64> {
    v.iter().map(|c| c.re).collect()
}
fn im(v: &[c64]) -> Vec<f64> {
    v.iter().map(|c| c.im).collect()
}

fn poly_iw_real_crossing(num_iw: &[c64], den_iw: &[c64], epsw: f64) -> Result<Vec<f64>> {
    let test_w = polysub(
        &polymul(&im(num_iw), &re(den_iw)),
        &polymul(&re(num_iw), &im(den_iw)),
    );
    Ok(real_roots(&test_w)?.into_iter().filter(|&w| w >= epsw).collect())
}

fn poly_iw_mag1_crossing(num_iw: &[c64], den_iw: &[c64], epsw: f64) -> Result<Vec<f64>> {
    let p = polysub(&poly_iw_sqr(num_iw), &poly_iw_sqr(den_iw));
    Ok(real_roots(&p)?.into_iter().filter(|&w| w > epsw).collect())
}

fn cpolyadd(a: &[c64], b: &[c64]) -> Vec<c64> {
    let n = a.len().max(b.len());
    let mut r = vec![c64::new(0.0, 0.0); n];
    for (i, x) in a.iter().enumerate() {
        r[n - a.len() + i] += x;
    }
    for (i, x) in b.iter().enumerate() {
        r[n - b.len() + i] += x;
    }
    r
}

fn poly_iw_wstab(num_iw: &[c64], den_iw: &[c64], epsw: f64) -> Result<Vec<f64>> {
    let n = poly_iw_sqr(&cpolyadd(num_iw, den_iw));
    let d = poly_iw_sqr(den_iw);
    let test = polysub(&polymul(&polyder(&n), &d), &polymul(&polyder(&d), &n));
    let dtest = polyder(&test);
    Ok(balanced_roots(&test)?
        .into_iter()
        .filter(|r| r.im == 0.0)
        .map(|r| r.re)
        .filter(|&w| w > epsw)
        .filter(|&w| polyval_re(&dtest, w) > 0.0)
        .collect())
}

struct ZArgs {
    num: Vec<f64>,
    den: Vec<f64>,
    num_inv: Vec<f64>,
    den_inv: Vec<f64>,
    p_q: i64,
    dt: f64,
}

fn poly_z_invz(sys: &TransferFunction) -> Result<ZArgs> {
    let num = sys.num[0][0].clone();
    let den = sys.den[0][0].clone();
    let p_q = num.len() as i64 - den.len() as i64;
    if p_q > 0 {
        return Err(Error::Value(
            "Not a proper transfer function: Denominator must have equal or higher order than numerator."
                .into(),
        ));
    }
    let mut num_inv = num.clone();
    num_inv.reverse();
    let mut den_inv = den.clone();
    den_inv.reverse();
    Ok(ZArgs {
        num,
        den,
        num_inv,
        den_inv,
        p_q,
        dt: sys.io.dt.sampling_time().unwrap_or(1.0),
    })
}

fn z_shift(p_q: i64) -> Vec<f64> {
    let mut x = vec![1.0];
    x.extend(std::iter::repeat_n(0.0, (-p_q) as usize));
    x
}

fn z_filter(z: &[c64], dt: f64, eps: f64) -> (Vec<c64>, Vec<f64>) {
    z.iter()
        .filter(|z| (z.norm() - 1.0).abs() < eps)
        .filter(|z| {
            let a = z.arg();
            (0.0..PI).contains(&a)
        })
        .map(|z| (*z, z.arg() / dt))
        .unzip()
}

fn poly_z_real_crossing(z: &ZArgs, epsw: f64) -> Result<(Vec<c64>, Vec<f64>)> {
    let p1 = polymul(&z.num, &z.den_inv);
    let mut p2 = polymul(&z.num_inv, &z.den);
    if z.p_q < 0 {
        p2 = polymul(&p2, &z_shift(z.p_q));
    }
    let r = roots(&polysub(&p1, &p2))?;
    let eps = f64::EPSILON.powf(1.0 / p2.len() as f64);
    let (zz, w) = z_filter(&r, z.dt, eps);
    Ok(zz.into_iter().zip(w).filter(|(_, w)| *w >= epsw).unzip())
}

fn poly_z_mag1_crossing(z: &ZArgs, epsw: f64) -> Result<(Vec<c64>, Vec<f64>)> {
    let mut p1 = polymul(&z.num, &z.num_inv);
    let p2 = polymul(&z.den, &z.den_inv);
    if z.p_q < 0 {
        p1 = polymul(&p1, &z_shift(z.p_q));
    }
    let r = roots(&polysub(&p1, &p2))?;
    let eps = f64::EPSILON.powf(1.0 / p2.len() as f64);
    let (zz, w) = z_filter(&r, z.dt, eps);
    Ok(zz.into_iter().zip(w).filter(|(_, w)| *w > epsw).unzip())
}

/// `_poly_z_wstab`: python minimises `|1 + G(e^{iwdt})|` with L-BFGS-B
/// from the best point of a 100-point log grid; here Brent's method runs on
/// the grid interval around that point (same minimiser, tolerance ~1e-8).
fn poly_z_wstab(z: &ZArgs) -> (Vec<c64>, Vec<f64>) {
    let fun = |wdt: f64| {
        let s = c64::from_polar(1.0, wdt);
        (c64::new(1.0, 0.0) + crate::linalg::polyval(&z.num, s) / crate::linalg::polyval(&z.den, s))
            .norm()
    };
    let grid = crate::linalg::logspace(1e-4f64.log10(), (2.0 * PI).log10(), 100);
    let vals: Vec<f64> = grid.iter().map(|&w| fun(w)).collect();
    let mut k = 0;
    for (i, v) in vals.iter().enumerate() {
        if *v < vals[k] || vals[k].is_nan() {
            k = i;
        }
    }
    let lo = if k == 0 { 0.0 } else { grid[k - 1] };
    let hi = if k + 1 < grid.len() { grid[k + 1] } else { 2.0 * PI };
    let wdt = minimize_bounded(fun, lo, hi);
    (vec![c64::from_polar(1.0, wdt)], vec![wdt / z.dt])
}

fn likely_numerical_inaccuracy(sys: &TransferFunction) -> Result<bool> {
    let z = poly_z_invz(sys)?;
    let mut p1 = polymul(&z.num, &z.num_inv);
    let p2 = polymul(&z.den, &z.den_inv);
    if z.p_q < 0 {
        p1 = polymul(&p1, &z_shift(z.p_q));
    }
    let n = |p: &[f64]| p.iter().map(|x| x * x).sum::<f64>().sqrt();
    Ok(n(&p1) < 1e-4 * n(&p2))
}

/// Evaluate a SISO transfer function with numpy's complex division
/// semantics at poles (`x/0 = inf + nan j`).
fn tf_eval(sys: &TransferFunction, s: c64) -> c64 {
    let n = crate::linalg::polyval(&sys.num[0][0], s);
    let d = crate::linalg::polyval(&sys.den[0][0], s);
    if d == c64::new(0.0, 0.0) {
        let r = if n.re != 0.0 { n.re.signum() * f64::INFINITY } else { f64::NAN };
        c64::new(r, f64::NAN)
    } else {
        n / d
    }
}

/// numpy's lexicographic complex `x <= 0`.
fn cle0(x: c64) -> bool {
    x.re < 0.0 || (x.re == 0.0 && x.im <= 0.0)
}

fn argsort(v: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    idx
}

fn sorted_pair(w: Vec<f64>, r: Vec<c64>) -> (Vec<f64>, Vec<c64>) {
    let idx = argsort(&w);
    (idx.iter().map(|&i| w[i]).collect(), idx.iter().map(|&i| r[i]).collect())
}

fn frd_eval(sys: &FrequencyResponseData, w: f64) -> Result<c64> {
    Ok(sys.eval(&[w])?[0][(0, 0)])
}

/// The loop data after python's type dispatch: a SISO transfer function or
/// an interpolating FRD.
enum Loop {
    Tf(TransferFunction),
    Frd(FrequencyResponseData),
}

fn to_loop(sysdata: MarginData) -> Result<Loop> {
    let sys = match sysdata {
        MarginData::MagPhase { mag, phase, omega } => {
            if mag.len() != phase.len() || mag.len() != omega.len() {
                return Err(Error::Value(
                    "Margin sysdata must be either a linear system or a 3-sequence of mag, phase, omega."
                        .into(),
                ));
            }
            let r = mag
                .iter()
                .zip(&phase)
                .map(|(m, p)| c64::from_polar(*m, p * PI / 180.0))
                .collect();
            let mut f = FrequencyResponseData::siso(r, omega)?;
            f.set_smooth(true)?;
            Loop::Frd(f)
        }
        MarginData::Sys(System::Frd(f)) => {
            let mut f = f.clone();
            f.set_smooth(true)?;
            Loop::Frd(f)
        }
        MarginData::Sys(s) => Loop::Tf(s.to_tf()?),
    };
    let siso = match &sys {
        Loop::Tf(t) => t.issiso(),
        Loop::Frd(f) => f.issiso(),
    };
    if !siso {
        return Err(Error::MimoNotImplemented(
            "Can only do margins for SISO system".into(),
        ));
    }
    Ok(sys)
}

/// Accurate evaluator of a continuous-time SISO loop `G(iw)` used to verify
/// the polynomial-method crossings and by the frequency sweep. A state-space
/// loop is reduced once to Hessenberg form `A = Q H Q'` and evaluated as
/// `c Q (iw - H)^-1 Q' b + d` (O(n^2) per frequency; faer 0.24's eigenvectors
/// are inaccurate, so no modal form); otherwise the transfer function.
enum LoopEval {
    Hess { h: Mat<f64>, qb: Vec<f64>, cq: Vec<f64>, d: f64, poles: Vec<c64> },
    Tf(TransferFunction),
}

impl LoopEval {
    fn new(ss: Option<&StateSpace>, tf: &TransferFunction) -> Result<Self> {
        if let Some(s) = ss.filter(|s| s.nstates() > 1) {
            let n = s.nstates();
            let mut h = s.a.clone();
            let tau = rlicot::la::dgehrd::dgehrd(0, n, h.as_mut());
            let mut q = h.clone();
            let tau: Vec<f64> = (0..tau.nrows()).map(|i| tau[i]).collect();
            rlicot::la::dorghr::dorghr(1, n, q.as_mut(), &tau);
            for j in 0..n {
                for i in j + 2..n {
                    h[(i, j)] = 0.0;
                }
            }
            return Ok(LoopEval::Hess {
                qb: (0..n).map(|j| (0..n).map(|i| q[(i, j)] * s.b[(i, 0)]).sum()).collect(),
                cq: (0..n).map(|j| (0..n).map(|i| s.c[(0, i)] * q[(i, j)]).sum()).collect(),
                d: s.d[(0, 0)],
                poles: crate::linalg::eigvals(s.a.as_ref())?,
                h,
            });
        }
        Ok(LoopEval::Tf(tf.clone()))
    }

    fn at(&self, w: f64) -> c64 {
        match self {
            LoopEval::Hess { h, qb, cq, d, .. } => hess_solve_dot(h, qb, cq, w) + d,
            LoopEval::Tf(t) => tf_eval(t, c64::new(0.0, w)),
        }
    }

    /// Characteristic frequencies (pole magnitudes) bounding the sweep.
    fn scales(&self) -> Vec<f64> {
        let v: Vec<c64> = match self {
            LoopEval::Hess { poles, .. } => poles.clone(),
            LoopEval::Tf(t) => {
                let mut r = roots(&t.den[0][0]).unwrap_or_default();
                r.extend(roots(&t.num[0][0]).unwrap_or_default());
                r
            }
        };
        v.iter().map(|x| x.norm()).filter(|x| x.is_finite() && *x > 0.0).collect()
    }
}

/// `cq (iw I - H)^-1 qb` for upper Hessenberg `H`: Gaussian elimination
/// with partial pivoting between adjacent rows, O(n^2).
fn hess_solve_dot(h: &Mat<f64>, qb: &[f64], cq: &[f64], w: f64) -> c64 {
    let n = qb.len();
    let mut m: Vec<Vec<c64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let v = if j + 1 >= i { -h[(i, j)] } else { 0.0 };
                    c64::new(v, if i == j { w } else { 0.0 })
                })
                .collect()
        })
        .collect();
    let mut x: Vec<c64> = qb.iter().map(|&v| c64::new(v, 0.0)).collect();
    for k in 0..n.saturating_sub(1) {
        if m[k + 1][k].norm() > m[k][k].norm() {
            m.swap(k, k + 1);
            x.swap(k, k + 1);
        }
        if m[k][k] == c64::new(0.0, 0.0) {
            continue;
        }
        let f = m[k + 1][k] / m[k][k];
        if f != c64::new(0.0, 0.0) {
            for j in k..n {
                let t = m[k][j];
                m[k + 1][j] -= f * t;
            }
            let t = x[k];
            x[k + 1] -= f * t;
        }
    }
    for k in (0..n).rev() {
        let mut acc = x[k];
        for j in k + 1..n {
            acc -= m[k][j] * x[j];
        }
        x[k] = acc / m[k][k];
    }
    cq.iter().zip(&x).map(|(c, v)| v * c).sum()
}

/// Crossings found by the polynomial method are accepted only if the
/// accurate evaluator confirms them: `G(iw)` real for phase crossovers,
/// `|G(iw)| = 1` for gain crossovers and a local minimum of `|1 + G(iw)|`
/// for the stability-margin frequencies.
fn crossings_verified(ev: &LoopEval, w_180: &[f64], wc: &[f64], wstab: &[f64]) -> bool {
    const TOL: f64 = 1e-6;
    let finite = |g: c64| g.re.is_finite() && g.im.is_finite();
    let real_ok = w_180.iter().all(|&w| {
        let g = ev.at(w);
        finite(g) && g.im.abs() <= TOL * g.norm().max(1e-300)
    });
    let mag_ok = wc.iter().all(|&w| {
        let g = ev.at(w);
        finite(g) && (g.norm() - 1.0).abs() <= TOL
    });
    let h = |w: f64| (ev.at(w) + 1.0).norm();
    let min_ok = wstab.iter().all(|&w| {
        let (h0, dw) = (h(w), 1e-4 * w.max(1e-12));
        h0.is_finite() && h(w + dw) >= h0 * (1.0 - 1e-9) && h(w - dw) >= h0 * (1.0 - 1e-9)
    });
    real_ok && mag_ok && min_ok
}

/// Frequency sweep for continuous-time loops whose margin polynomials are
/// too ill-conditioned for the root finder (high order): crossings are
/// bracketed on a dense logarithmic grid spanning the pole magnitudes and
/// refined with Brent's method on the accurate evaluator.
fn sweep_crossings(ev: &LoopEval, epsw: f64) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let sc = ev.scales();
    let lo = sc.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = sc.iter().copied().fold(0.0f64, f64::max);
    let (lo, hi) = if lo.is_finite() && hi > 0.0 { (lo / 100.0, hi * 100.0) } else { (1e-3, 1e3) };
    let (a, b) = (lo.log10(), hi.log10());
    let npts = ((b - a) * 300.0).ceil() as usize + 1;
    let w = crate::linalg::logspace(a, b, npts.max(2));
    let g: Vec<c64> = w.iter().map(|&x| ev.at(x)).collect();
    if g.iter().any(|x| !(x.re.is_finite() && x.im.is_finite())) {
        return Err(Error::LinAlg("Array must not contain infs or NaNs".into()));
    }
    let mut w_180 = Vec::new();
    if epsw <= 0.0 && cle0(ev.at(0.0)) {
        w_180.push(0.0);
    }
    let (mut wc, mut wstab) = (Vec::new(), Vec::new());
    let hm: Vec<f64> = g.iter().map(|x| (x + 1.0).norm()).collect();
    for i in 0..w.len() - 1 {
        if (g[i].im > 0.0) != (g[i + 1].im > 0.0) && (g[i].re < 0.0 || g[i + 1].re < 0.0) {
            w_180.push(brentq(|x| ev.at(x).im, w[i], w[i + 1])?);
        }
        if (g[i].norm() > 1.0) != (g[i + 1].norm() > 1.0) {
            wc.push(brentq(|x| ev.at(x).norm() - 1.0, w[i], w[i + 1])?);
        }
        if i > 0 && hm[i] < hm[i - 1] && hm[i] <= hm[i + 1] {
            wstab.push(minimize_bounded(|x| (ev.at(x) + 1.0).norm(), w[i - 1], w[i + 1]));
        }
    }
    w_180.retain(|&x| x >= epsw);
    wc.retain(|&x| x > epsw);
    wstab.retain(|&x| x > epsw);
    Ok((w_180, wc, wstab))
}

fn tf_to_frd(sys: &TransferFunction, smooth: bool) -> Result<FrequencyResponseData> {
    let mut w = default_frequency_range(&[sys], false, None, None)?;
    if let Some(dt) = sys.io.dt.sampling_time().filter(|_| !sys.isctime(false)) {
        w.retain(|&x| x < PI / dt);
    }
    FrequencyResponseData::from_lti(sys, &w, smooth)
}

/// Purpose: All stability margins and crossover frequencies (`stability_margins(..., returnall=True)`).
/// Rationale: Polynomial method on `G(iw)` / `G(z)` as python; FRD data uses Brent root finding and Brent minimisation in place of scipy `brentq` / `minimize_scalar`. For continuous-time loops with `method = Best`, crossings the polynomial method returns are checked against an accurate evaluation of `G(iw)` (modal form for state-space input); if one fails or the polynomials overflow (high order), a dense frequency sweep with Brent refinement replaces them.
/// Assumptions: For discrete systems the stability-margin frequency is a single minimiser of `|1+G|` (as python).
/// Reference: Req: SRS-MARGINS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/margins.py, stability_margins
/// Reference: P. Seiler, A. Packard, P. Gahinet, An introduction to disk margins, IEEE Control Systems Magazine 40(5), 2020
pub fn stability_margins_all(
    sysdata: impl Into<MarginData>,
    opts: &StabilityMarginsOptions,
) -> Result<AllMargins> {
    let epsw = opts.epsw;
    let data = sysdata.into();
    let ss_loop = match &data {
        MarginData::Sys(System::Ss(s)) if s.isctime(false) && s.issiso() => Some(s.clone()),
        _ => None,
    };
    let mut sys = to_loop(data)?;
    if let Loop::Tf(t) = &sys {
        let ct = t.isctime(false);
        match opts.method {
            MarginMethod::Frd => sys = Loop::Frd(tf_to_frd(t, !ct)?),
            MarginMethod::Best if !ct && likely_numerical_inaccuracy(t)? => {
                sys = Loop::Frd(tf_to_frd(t, true)?)
            }
            _ => {}
        }
    }
    let (w_180, w180_resp, wc, wc_resp, wstab, ws_resp) = match &sys {
        Loop::Tf(t) => {
            let (w_180, w180_resp, wc, wc_resp, wstab, ws_resp);
            if t.isctime(false) {
                let poly = (|| -> Result<_> {
                    let (num_iw, den_iw) = (poly_iw(&t.num[0][0]), poly_iw(&t.den[0][0]));
                    Ok((
                        poly_iw_real_crossing(&num_iw, &den_iw, epsw)?,
                        poly_iw_mag1_crossing(&num_iw, &den_iw, epsw)?,
                        poly_iw_wstab(&num_iw, &den_iw, epsw)?,
                    ))
                })();
                /* python's polynomial method loses accuracy as the order
                 * grows (spurious and missed crossings from n ~ 64, inf/NaN
                 * coefficients from n ~ 256); with `Best`, results it cannot
                 * confirm are recomputed by a frequency sweep */
                let mut ev = None;
                let sweep = opts.method == MarginMethod::Best
                    && match &poly {
                        Err(_) => true,
                        Ok((a, b, c)) => {
                            let e = LoopEval::new(ss_loop.as_ref(), t)?;
                            let a: Vec<f64> =
                                a.iter().copied().filter(|&w| cle0(tf_eval(t, c64::new(0.0, w)))).collect();
                            let ok = crossings_verified(&e, &a, b, c);
                            ev = Some(e);
                            !ok
                        }
                    };
                if sweep {
                    let e = match ev {
                        Some(e) => e,
                        None => LoopEval::new(ss_loop.as_ref(), t)?,
                    };
                    let (a, b, c) = sweep_crossings(&e, epsw)?;
                    w180_resp = a.iter().map(|&w| e.at(w)).collect::<Vec<_>>();
                    wc_resp = b.iter().map(|&w| e.at(w)).collect::<Vec<_>>();
                    ws_resp = c.iter().map(|&w| e.at(w)).collect::<Vec<_>>();
                    (w_180, wc, wstab) = (a, b, c);
                } else {
                    (w_180, wc, wstab) = poly?;
                    w180_resp = w_180.iter().map(|&w| tf_eval(t, c64::new(0.0, w))).collect::<Vec<_>>();
                    wc_resp = wc.iter().map(|&w| tf_eval(t, c64::new(0.0, w))).collect::<Vec<_>>();
                    ws_resp = wstab.iter().map(|&w| tf_eval(t, c64::new(0.0, w))).collect::<Vec<_>>();
                }
            } else {
                let z = poly_z_invz(t)?;
                let (zz, w) = poly_z_real_crossing(&z, epsw)?;
                w_180 = w;
                w180_resp = zz.iter().map(|&s| tf_eval(t, s)).collect();
                let (zz, w) = poly_z_mag1_crossing(&z, epsw)?;
                wc = w;
                wc_resp = zz.iter().map(|&s| tf_eval(t, s)).collect();
                let (zz, w) = poly_z_wstab(&z);
                wstab = w;
                ws_resp = zz.iter().map(|&s| tf_eval(t, s)).collect();
            }
            let (w_180, w180_resp): (Vec<f64>, Vec<c64>) = w_180
                .into_iter()
                .zip(w180_resp)
                .filter(|(_, r)| cle0(*r))
                .unzip();
            let (a, b) = sorted_pair(w_180, w180_resp);
            let (c, d) = sorted_pair(wc, wc_resp);
            let (e, f) = sorted_pair(wstab, ws_resp);
            (a, b, c, d, e, f)
        }
        Loop::Frd(f) => {
            let om = &f.omega;
            let g = |w: f64| frd_eval(f, w);
            let arg = |w: f64| (-g(w).unwrap_or(c64::new(f64::NAN, f64::NAN))).arg();
            let md = |w: f64| g(w).map_or(f64::NAN, |x| x.norm()) - 1.0;
            let dstab = |w: f64| (g(w).unwrap_or(c64::new(f64::NAN, 0.0)) + 1.0).norm();
            let sign = |x: f64| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 };
            // values at the grid points are the data itself (the spline
            // interpolates them), so only the root/minimum searches interpolate
            let node: &Vec<c64> = &f.fresp[0][0];
            let n_arg: Vec<f64> = node.iter().map(|x| sign((-x).arg())).collect();
            let n_md: Vec<f64> = node.iter().map(|x| sign(x.norm() - 1.0)).collect();
            let mut w_180 = Vec::new();
            for i in 0..om.len().saturating_sub(1) {
                if n_arg[i + 1] != n_arg[i] && node[i].re <= 0.0 {
                    w_180.push(brentq(arg, om[i], om[i + 1])?);
                }
            }
            let w180_resp = w_180.iter().map(|&w| g(w)).collect::<Result<Vec<_>>>()?;
            let mut wc = Vec::new();
            for i in 0..om.len().saturating_sub(1) {
                if n_md[i + 1] != n_md[i] {
                    wc.push(brentq(md, om[i], om[i + 1])?);
                }
            }
            let wc_resp = wc.iter().map(|&w| g(w)).collect::<Result<Vec<_>>>()?;
            let ds: Vec<f64> = node.iter().map(|x| (x + 1.0).norm()).collect();
            let dd: Vec<f64> = ds.windows(2).map(|x| sign(x[1] - x[0])).collect();
            let mut wstab = Vec::new();
            for i in 0..dd.len().saturating_sub(1) {
                if dd[i + 1] - dd[i] > 0.0 {
                    let hi = om[(i + 2).min(om.len() - 1)];
                    wstab.push(minimize_bounded(dstab, om[i], hi));
                }
            }
            wstab.retain(|&w| w >= om[0] && w <= om[om.len() - 1]);
            let ws_resp = wstab.iter().map(|&w| g(w)).collect::<Result<Vec<_>>>()?;
            (w_180, w180_resp, wc, wc_resp, wstab, ws_resp)
        }
    };
    let gm = w180_resp.iter().map(|r| 1.0 / r.norm()).collect();
    let pm = wc_resp
        .iter()
        .map(|r| (r.arg().to_degrees()).rem_euclid(360.0) - 180.0)
        .collect();
    let sm = ws_resp.iter().map(|r| (r + 1.0).norm()).collect();
    Ok(AllMargins { gm, pm, sm, wpc: w_180, wgc: wc, wms: wstab })
}

/// Purpose: Minimum stability margins and crossover frequencies (`stability_margins`).
/// Rationale: Selects the margins closest to instability exactly like python's `returnall=False` branch (gain margin by `|log gm|`, phase margin by `|pm|`).
/// Reference: Req: SRS-MARGINS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/margins.py, stability_margins
/// Reference: P. Seiler, A. Packard, P. Gahinet, An introduction to disk margins, IEEE Control Systems Magazine 40(5), 2020
pub fn stability_margins(
    sysdata: impl Into<MarginData>,
    opts: &StabilityMarginsOptions,
) -> Result<Margins> {
    let m = stability_margins_all(sysdata, opts)?;
    let first_min = |v: &[f64], key: &dyn Fn(f64) -> f64| -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, &x) in v.iter().enumerate() {
            let k = key(x);
            if k.is_nan() {
                continue;
            }
            if best.is_none_or(|b| k < key(v[b])) {
                best = Some(i);
            }
        }
        best
    };
    let gmidx = if !m.gm.is_empty() && !m.gm.iter().all(|g| g.is_infinite()) {
        first_min(&m.gm, &|g: f64| g.ln().abs())
    } else {
        None
    };
    let pmidx = first_min(&m.pm, &|p: f64| p.abs());
    let smidx = first_min(&m.sm, &|s: f64| s);
    Ok(Margins {
        gm: gmidx.map_or(f64::INFINITY, |i| m.gm[i]),
        pm: pmidx.map_or(f64::INFINITY, |i| m.pm[i]),
        sm: smidx.map_or(f64::INFINITY, |i| m.sm[i]),
        wpc: gmidx.map_or(f64::NAN, |i| m.wpc[i]),
        wgc: pmidx.map_or(f64::NAN, |i| m.wgc[i]),
        wms: smidx.map_or(f64::NAN, |i| m.wms[i]),
    })
}

/// Purpose: Nyquist real-axis crossings (`phase_crossover_frequencies`).
/// Rationale: Same polynomial crossing computation as the margins (continuous `G(iw)`, discrete `G(z)`).
/// Reference: Req: SRS-MARGINS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/margins.py, phase_crossover_frequencies
/// Reference: P. Seiler, A. Packard, P. Gahinet, An introduction to disk margins, IEEE Control Systems Magazine 40(5), 2020
pub fn phase_crossover_frequencies(sys: &System) -> Result<(Vec<f64>, Vec<f64>)> {
    let tf = sys.to_tf()?;
    if !tf.issiso() {
        return Err(Error::MimoNotImplemented(
            "Can only calculate crossovers for SISO system".into(),
        ));
    }
    if sys.isctime(false) {
        let (n, d) = (poly_iw(&tf.num[0][0]), poly_iw(&tf.den[0][0]));
        let omega = poly_iw_real_crossing(&n, &d, 0.0)?;
        let gains = omega.iter().map(|&w| tf_eval(&tf, c64::new(0.0, w)).re).collect();
        Ok((omega, gains))
    } else {
        let z = poly_z_invz(&tf)?;
        let (zz, omega) = poly_z_real_crossing(&z, 0.0)?;
        Ok((omega, zz.iter().map(|&s| tf_eval(&tf, s).re).collect()))
    }
}

/// Purpose: Gain and phase margins with crossover frequencies (`margin`).
/// Rationale: Returns `(gm, pm, wcg, wcp)` from [`stability_margins`]; the `margin(mag, phase, omega)` form is `MarginData::MagPhase`.
/// Reference: Req: SRS-MARGINS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/margins.py, margin
/// Reference: P. Seiler, A. Packard, P. Gahinet, An introduction to disk margins, IEEE Control Systems Magazine 40(5), 2020
pub fn margin(sysdata: impl Into<MarginData>) -> Result<(f64, f64, f64, f64)> {
    let m = stability_margins(sysdata, &StabilityMarginsOptions::default())?;
    Ok((m.gm, m.pm, m.wpc, m.wgc))
}

/// Frequency-dependent disk margins (python `disk_margins(returnall=True)`).
#[derive(Debug, Clone, PartialEq)]
pub struct DiskMargins {
    /// Disk margin.
    pub dm: Vec<f64>,
    /// Disk-based gain margin (dB).
    pub dgm: Vec<f64>,
    /// Disk-based phase margin (degrees).
    pub dpm: Vec<f64>,
}

/// Purpose: Frequency-dependent disk margins (`disk_margins(..., returnall=True)`).
/// Rationale: SISO uses `1/|S + (skew-1)/2|` as python without slycot; MIMO uses the structured singular value upper bound of SLICOT AB13MD (from RLICOT), as python with slycot.
/// Reference: Req: SRS-MARGINS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/margins.py, disk_margins
/// Reference: P. Seiler, A. Packard, P. Gahinet, An introduction to disk margins, IEEE Control Systems Magazine 40(5), 2020
pub fn disk_margins_all(l: &System, omega: &[f64], skew: f64) -> Result<DiskMargins> {
    if matches!(l, System::Frd(_)) {
        return Err(Error::Value(
            "Loop gain must be state-space or transfer function object".into(),
        ));
    }
    let lss = l.to_ss()?;
    if lss.ninputs() != lss.noutputs() {
        return Err(Error::Value(
            "Loop gain must be square (n_inputs = n_outputs)".into(),
        ));
    }
    let n = lss.noutputs();
    let siso = l.issiso();
    let id = StateSpace::static_gain(crate::linalg::eye(n), None)?;
    let s = id.feedback(&lss, -1.0)?;
    let st = s.add(&id.mul_scalar(0.5 * (skew - 1.0))?)?;
    let fr = st.frequency_response(omega)?;
    let resp: Vec<crate::linalg::CMat> = (0..omega.len())
        .map(|k| Mat::from_fn(n, n, |i, j| fr.fresp[i][j][k]))
        .collect();
    let mut dm = vec![0.0; omega.len()];
    let mut dgm = vec![0.0; omega.len()];
    let mut dpm = vec![0.0; omega.len()];
    for ii in 0..omega.len() {
        dm[ii] = if siso {
            1.0 / resp[ii][(0, 0)].norm()
        } else {
            let nblock = vec![1usize; n];
            let itype = vec![rlicot::a::ab13::BlockType::Complex; n];
            let mut x = vec![0.0; (2 * n).max(1)];
            let r = rlicot::a::ab13::ab13md(
                rlicot::a::ab13::Ab13mdFact::NoInfo,
                resp[ii].as_ref(),
                &nblock,
                &itype,
                &mut x,
            )
            .map_err(|e| Error::Slycot(format!("ab13md: {e:?}")))?;
            1.0 / r.bound
        };
        let d = dm[ii];
        let gamma_min = (1.0 - 0.5 * d * (1.0 - skew)) / (1.0 + 0.5 * d * (1.0 + skew));
        let gamma_max = (1.0 + 0.5 * d * (1.0 - skew)) / (1.0 - 0.5 * d * (1.0 + skew));
        let a = 1.0 / gamma_min;
        // numpy.minimum propagates NaN
        let mn = if a.is_nan() || gamma_max.is_nan() { f64::NAN } else { a.min(gamma_max) };
        dgm[ii] = mag2db(mn);
        if dgm[ii].is_nan() {
            dgm[ii] = f64::INFINITY;
        }
        if gamma_max.is_infinite() {
            dpm[ii] = 90.0;
        } else {
            let v = (1.0 + gamma_min * gamma_max) / (gamma_min + gamma_max);
            dpm[ii] = if v.abs() >= 1.0 { f64::INFINITY } else { v.acos().to_degrees() };
        }
    }
    Ok(DiskMargins { dm, dgm, dpm })
}

/// Purpose: Worst-case disk margins (`disk_margins`).
/// Rationale: Minimum over frequency of [`disk_margins_all`], `inf` when no finite value exists (python `returnall=False`).
/// Reference: Req: SRS-MARGINS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/margins.py, disk_margins
/// Reference: P. Seiler, A. Packard, P. Gahinet, An introduction to disk margins, IEEE Control Systems Magazine 40(5), 2020
pub fn disk_margins(l: &System, omega: &[f64], skew: f64) -> Result<(f64, f64, f64)> {
    let d = disk_margins_all(l, omega, skew)?;
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let dgm = if !d.dgm.is_empty() && !d.dgm.iter().all(|x| x.is_infinite()) {
        min(&d.dgm)
    } else {
        f64::INFINITY
    };
    Ok((min(&d.dm), dgm, min(&d.dpm)))
}

