//! System norms (`control/sysnorm.py`): H2 and L-infinity norms of linear
//! systems.

use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{Mat, c64, eigvals, eye, inv, norm2};
use crate::lti::{Lti, System};
use crate::mateqn::{MateqnOptions, dlyap, lyap};
use crate::statesp::StateSpace;

/// Keyword arguments of [`system_norm`] (`tol=1e-6`, `print_warning=True`,
/// `method=None`).
#[derive(Debug, Clone)]
pub struct SystemNormOptions {
    /// Relative tolerance of the L-infinity bisection.
    pub tol: f64,
    /// Print warnings to stderr (python `UserWarning`).
    pub print_warning: bool,
    /// `'slycot'`, `'scipy'` or `None` (slycot, which is always available
    /// through `rlicot`).
    pub method: Option<String>,
}

impl Default for SystemNormOptions {
    fn default() -> Self {
        SystemNormOptions {
            tol: 1e-6,
            print_warning: true,
            method: None,
        }
    }
}

fn warn(print: bool, msg: &str) {
    if print {
        eprintln!("UserWarning: {msg}");
    }
}

fn isclose(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 + 1e-5 * b.abs()
}

fn use_slycot(method: &Option<String>) -> Result<bool> {
    match method.as_deref() {
        None | Some("slycot") => Ok(true),
        Some("scipy") => Ok(false),
        Some(o) => Err(Error::Argument(format!("Unknown method {o}"))),
    }
}

fn h2norm_slycot(g: &StateSpace, print: bool) -> Result<f64> {
    let (n, d) = (g.nstates(), &g.d);
    let ct = g.isctime(false);
    let dnz = (0..d.nrows()).any(|i| (0..d.ncols()).any(|j| d[(i, j)] != 0.0));
    if n == 0 {
        if ct {
            if dnz {
                warn(print, "System has a direct feedthrough term!");
                return Ok(f64::INFINITY);
            }
            return Ok(0.0);
        }
        let ddt = d * d.transpose();
        return Ok((0..ddt.nrows()).map(|i| ddt[(i, i)]).sum::<f64>().sqrt());
    }
    let dico = if ct {
        rlicot::types::Dico::Continuous
    } else {
        rlicot::types::Dico::Discrete
    };
    let (mut a, mut b, mut c, mut dd) = (g.a.clone(), g.b.clone(), g.c.clone(), g.d.clone());
    match rlicot::a::ab13::ab13bd(
        dico,
        rlicot::a::ab13::Ab13bdJobn::H2,
        a.as_mut(),
        b.as_mut(),
        c.as_mut(),
        dd.as_mut(),
        0.0,
    ) {
        Ok(r) => Ok(r.norm),
        Err(rlicot::Error::Computation { info: 3, .. }) => {
            warn(print, "System has pole(s) on the stability boundary!");
            Ok(f64::INFINITY)
        }
        Err(rlicot::Error::Computation { info: 5, .. }) => {
            warn(print, "System has a direct feedthrough term!");
            Ok(f64::INFINITY)
        }
        Err(rlicot::Error::Computation { info: 6, .. }) => {
            warn(print, "System is unstable!");
            Ok(f64::INFINITY)
        }
        Err(e) => Err(e.into()),
    }
}

fn trace(m: &Mat<f64>) -> f64 {
    (0..m.nrows()).map(|i| m[(i, i)]).sum()
}

fn h2norm(g: &StateSpace, slycot: bool, print: bool) -> Result<f64> {
    let poles = g.poles()?;
    let dnz = (0..g.d.nrows()).any(|i| (0..g.d.ncols()).any(|j| g.d[(i, j)] != 0.0));
    let bbt = &g.b * g.b.transpose();
    let ct = g.isctime(false);
    if ct {
        if poles.iter().any(|p| isclose(p.re, 0.0)) {
            warn(
                print,
                "Poles close to, or on, the imaginary axis. Norm value may be uncertain.",
            );
            return Ok(f64::INFINITY);
        } else if poles.iter().any(|p| p.re > 0.0) {
            warn(print, "System is unstable!");
            return Ok(f64::INFINITY);
        } else if dnz {
            warn(print, "System has a direct feedthrough term!");
            return Ok(f64::INFINITY);
        }
    } else {
        if poles.iter().any(|p| isclose(p.norm(), 1.0)) {
            warn(
                print,
                "Poles close to, or on, the complex unit circle. Norm value may be uncertain.",
            );
            return Ok(f64::INFINITY);
        } else if poles.iter().any(|p| p.norm() > 1.0) {
            warn(print, "System is unstable!");
            return Ok(f64::INFINITY);
        }
    }
    if slycot {
        return h2norm_slycot(g, print);
    }
    let opts = MateqnOptions {
        method: Some("scipy".into()),
        ..Default::default()
    };
    let p = if ct {
        lyap(g.a.as_ref(), bbt.as_ref(), None, None, &opts)?
    } else {
        dlyap(g.a.as_ref(), bbt.as_ref(), None, None, &opts)?
    };
    if eigvals(p.as_ref())?.iter().any(|e| e.re < 0.0) {
        warn(
            print,
            if ct {
                "There appears to be poles close to the imaginary axis. Norm value may be uncertain."
            } else {
                "There appears to be poles close to the complex unit circle. Norm value may be uncertain."
            },
        );
        return Ok(f64::INFINITY);
    }
    let mut w = &g.c * &p * g.c.transpose();
    if !ct {
        w += &g.d * g.d.transpose();
    }
    let v = trace(&w).sqrt();
    if v.is_nan() {
        return Err(Error::Argument("Norm computation resulted in NaN.".into()));
    }
    Ok(v)
}

fn hinf_hamiltonian(
    a: &Mat<f64>,
    b: &Mat<f64>,
    c: &Mat<f64>,
    d: &Mat<f64>,
    gamma: f64,
) -> Result<Vec<c64>> {
    let (n, p, m) = (a.nrows(), d.nrows(), d.ncols());
    let r = eye(m) * (gamma * gamma) - d.transpose() * d;
    let ri = inv(r.as_ref())?;
    let a1 = a + b * &ri * d.transpose() * c;
    let b1 = b * &ri * b.transpose();
    let c1 = -(c.transpose() * (eye(p) + d * &ri * d.transpose()) * c);
    let h = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => a1[(i, j)],
        (true, false) => b1[(i, j - n)],
        (false, true) => c1[(i - n, j)],
        (false, false) => -a1[(j - n, i - n)],
    });
    eigvals(h.as_ref())
}

fn hinfnorm(g: &StateSpace, tol: f64, slycot: bool, print: bool) -> Result<f64> {
    let poles = g.poles()?;
    let dtime = g.isdtime(true);
    if dtime {
        if poles.iter().any(|p| isclose(p.norm(), 1.0)) {
            warn(
                print,
                "Poles close to, or on, the complex unit circle. Norm value may be uncertain.",
            );
            return Ok(f64::INFINITY);
        }
    } else if poles.iter().any(|p| isclose(p.re, 0.0)) {
        warn(
            print,
            "Poles close to, or on, the imaginary axis. Norm value may be uncertain.",
        );
        return Ok(f64::INFINITY);
    }
    if slycot {
        return Ok(crate::statesp::linfnorm(&System::Ss(g.clone()), Some(tol))?.0);
    }
    let (mut a, mut b, mut c, mut d) = (g.a.clone(), g.b.clone(), g.c.clone(), g.d.clone());
    if dtime {
        if eigvals(a.as_ref())?.iter().any(|e| isclose(e.norm(), 0.0)) {
            return Err(Error::Argument(
                "L-infinity norm computation for discrete-time system with pole(s) in z=0 currently not supported unless Slycot installed.".into(),
            ));
        }
        let n = a.nrows();
        let i = eye(n);
        let adinv = inv((&a + &i).as_ref())?;
        let a2 = (&a - &i) * &adinv * 2.0;
        let b2 = &adinv * &b * 2.0;
        let c2 = &c * &adinv * 2.0;
        let d2 = &d - &c * &adinv * &b;
        (a, b, c, d) = (a2, b2, c2, d2);
    }
    let any_imag = |gam: f64| -> Result<bool> {
        Ok(hinf_hamiltonian(&a, &b, &c, &d, gam)?
            .iter()
            .any(|e| isclose(e.re, 0.0)))
    };
    let mut gaml = norm2(d.as_ref())?;
    let mut gamu = f64::max(1.0, 2.0 * gaml);
    while any_imag(gamu)? {
        gamu *= 2.0;
    }
    let mut gam = gamu;
    while (gamu - gaml) / gamu > tol {
        gam = (gamu + gaml) / 2.0;
        if any_imag(gam)? {
            gaml = gam;
        } else {
            gamu = gam;
        }
    }
    Ok(gam)
}

/// Purpose: Compute the H2 or L-infinity norm of a linear system (`system_norm`).
/// Rationale: H2 by SLICOT AB13BD (slycot path) or the controllability Gramian (scipy path); L-infinity by SLICOT AB13DD (slycot) or Hamiltonian bisection (scipy), each preceded by python's stability-boundary checks.
/// Constraints: `p` is `2.0` or `f64::INFINITY` (python `2` / `"inf"`); any other value is a `ControlArgument` error.
/// Reference: Req: SRS-SYSNORM-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/sysnorm.py, system_norm
/// Reference: S. Boyd, V. Balakrishnan, P. Kabamba, A bisection method for computing the H-infinity norm of a transfer matrix, MCSS 2:207-219, 1989
pub fn system_norm(system: &System, p: f64, opts: &SystemNormOptions) -> Result<f64> {
    let g = match system {
        System::Frd(_) => {
            return Err(Error::Type(
                "Parameter `system`: must be a `StateSpace` or `TransferFunction`".into(),
            ));
        }
        s => s.to_ss()?,
    };
    let slycot = use_slycot(&opts.method)?;
    if p == 2.0 {
        h2norm(&g, slycot, opts.print_warning)
    } else if p == f64::INFINITY {
        hinfnorm(&g, opts.tol, slycot, opts.print_warning)
    } else {
        Err(Error::Argument(format!(
            "Norm computation for p={p} currently not supported."
        )))
    }
}

/// Purpose: Alias of [`system_norm`] (`norm`).
/// Rationale: python binds `norm = system_norm`.
/// Reference: Req: SRS-SYSNORM-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/sysnorm.py, norm
pub fn norm(system: &System, p: f64, opts: &SystemNormOptions) -> Result<f64> {
    system_norm(system, p, opts)
}
