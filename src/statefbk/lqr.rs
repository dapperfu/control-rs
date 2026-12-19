//! Linear quadratic regulators: `lqr`, `dlqr`.

use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{Mat, MatRef, c64};
use crate::lti::System;
use crate::mateqn::{MateqnOptions, RiccatiOptions, care, dare};

/// Keyword arguments of [`lqr`] / [`dlqr`] (`method=None`,
/// `integral_action=None`).
#[derive(Debug, Clone, Default)]
pub struct LqrOptions {
    /// Riccati solver: `'slycot'`, `'scipy'` or `None`.
    pub method: Option<String>,
    /// Integral action matrix `C_int` (`nint x nstates`); the state is
    /// augmented with `nint` integrators and `Q`, `N` must be sized for it.
    pub integral_action: Option<Mat<f64>>,
}

fn augment(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    ci: Option<&Mat<f64>>,
    discrete: bool,
) -> Result<(Mat<f64>, Mat<f64>)> {
    let Some(ci) = ci else {
        return Ok((a.to_owned(), b.to_owned()));
    };
    let (n, m) = (a.nrows(), b.ncols());
    if ci.ncols() != n {
        return Err(Error::Argument(
            "Integral gain size must match system state size".into(),
        ));
    }
    let ni = ci.nrows();
    let aa = Mat::from_fn(n + ni, n + ni, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (true, false) => 0.0,
        (false, true) => ci[(i - n, j)],
        (false, false) => {
            if discrete && i == j {
                1.0
            } else {
                0.0
            }
        }
    });
    let bb = Mat::from_fn(n + ni, m, |i, j| if i < n { b[(i, j)] } else { 0.0 });
    Ok((aa, bb))
}

fn riccati_opts(method: &Option<String>) -> RiccatiOptions {
    RiccatiOptions {
        stabilizing: true,
        mateqn: MateqnOptions {
            method: method.clone(),
            symmetric_tol: None,
        },
    }
}

/// Purpose: Continuous-time linear quadratic regulator (`lqr`), returning `(K, S, E)`.
/// Rationale: As python: optional integral-action augmentation, then `care(A, B, Q, R, N)`; `K = R^-1 (B' S + N')`, `E` the closed-loop eigenvalues.
/// Reference: Req: SRS-STATEFBK-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, lqr
pub fn lqr(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    r: MatRef<'_, f64>,
    n: Option<MatRef<'_, f64>>,
    opts: &LqrOptions,
) -> Result<(Mat<f64>, Mat<f64>, Vec<c64>)> {
    let (a, b) = augment(a, b, opts.integral_action.as_ref(), false)?;
    let (x, l, g) = care(
        a.as_ref(),
        b.as_ref(),
        q,
        Some(r),
        n,
        None,
        &riccati_opts(&opts.method),
    )?;
    Ok((g, x, l))
}

/// Purpose: `lqr(sys, Q, R[, N])` on a system; discrete-time systems dispatch to [`dlqr`] as in python.
/// Rationale: python's `lqr(*args)` overload taking an LTI system first.
/// Reference: Req: SRS-STATEFBK-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, lqr
pub fn lqr_sys(
    sys: &System,
    q: MatRef<'_, f64>,
    r: MatRef<'_, f64>,
    n: Option<MatRef<'_, f64>>,
    opts: &LqrOptions,
) -> Result<(Mat<f64>, Mat<f64>, Vec<c64>)> {
    let s = match sys {
        System::Ss(s) => s,
        _ => {
            return Err(Error::Argument(
                "LTI system must be in state space form".into(),
            ));
        }
    };
    if s.isdtime(true) {
        return dlqr(s.a.as_ref(), s.b.as_ref(), q, r, n, opts);
    }
    lqr(s.a.as_ref(), s.b.as_ref(), q, r, n, opts)
}

/// Purpose: Discrete-time linear quadratic regulator (`dlqr`), returning `(K, S, E)`.
/// Rationale: As python: optional integral-action augmentation (unit-delay integrators), `N = 0` default, then `dare(A, B, Q, R, N)`.
/// Reference: Req: SRS-STATEFBK-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, dlqr
pub fn dlqr(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    r: MatRef<'_, f64>,
    n: Option<MatRef<'_, f64>>,
    opts: &LqrOptions,
) -> Result<(Mat<f64>, Mat<f64>, Vec<c64>)> {
    let n = n
        .map(|x| x.to_owned())
        .unwrap_or_else(|| Mat::zeros(q.nrows(), r.ncols()));
    let (a, b) = augment(a, b, opts.integral_action.as_ref(), true)?;
    let (x, l, g) = dare(
        a.as_ref(),
        b.as_ref(),
        q,
        r,
        Some(n.as_ref()),
        None,
        &riccati_opts(&opts.method),
    )?;
    Ok((g, x, l))
}

/// Purpose: `dlqr(sys, Q, R[, N])` on a discrete-time system.
/// Rationale: python's `dlqr(*args)` overload; a continuous-time system is a `ControlArgument` error.
/// Reference: Req: SRS-STATEFBK-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, dlqr
pub fn dlqr_sys(
    sys: &System,
    q: MatRef<'_, f64>,
    r: MatRef<'_, f64>,
    n: Option<MatRef<'_, f64>>,
    opts: &LqrOptions,
) -> Result<(Mat<f64>, Mat<f64>, Vec<c64>)> {
    if sys.as_lti().isctime(true) {
        return Err(Error::Argument(
            "dsys must be discrete time (dt != 0)".into(),
        ));
    }
    let s = match sys {
        System::Ss(s) => s,
        _ => {
            return Err(Error::Argument(
                "LTI system must be in state space form".into(),
            ));
        }
    };
    dlqr(s.a.as_ref(), s.b.as_ref(), q, r, n, opts)
}
