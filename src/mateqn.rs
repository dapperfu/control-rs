//! Matrix equation solvers: Lyapunov, Sylvester and Riccati
//! (`control/mateqn.py`), on the SLICOT routines of `rlicot`.

use rlicot::types::{Dico, Trans, Uplo};

use crate::error::{Error, Result};
use crate::linalg::{Mat, MatRef, c64, solve};

/// Keyword arguments shared by the solvers (`method=`, `symmetric_kwargs=`).
#[derive(Debug, Clone, Default)]
pub struct MateqnOptions {
    /// `'slycot'`, `'scipy'` or `None`. Both run the native SLICOT port; the
    /// value is validated and `'scipy'` keeps python's restrictions.
    pub method: Option<String>,
    /// Absolute/relative tolerance of the symmetry check (numpy `allclose`
    /// defaults when `None`).
    pub symmetric_tol: Option<(f64, f64)>,
}

fn check_method(m: &Option<String>) -> Result<bool> {
    match m.as_deref() {
        None | Some("slycot") => Ok(false),
        Some("scipy") => Ok(true),
        Some(o) => Err(Error::Argument(format!("Unknown method {o}"))),
    }
}

fn check_shape(
    m: MatRef<'_, f64>,
    n: usize,
    k: usize,
    square: bool,
    symmetric: bool,
    name: &str,
    tol: Option<(f64, f64)>,
) -> Result<()> {
    if (square || symmetric) && m.nrows() != m.ncols() {
        return Err(Error::Dimension(format!("{name} must be a square matrix")));
    }
    if symmetric {
        // scipy.linalg.issymmetric default: exact symmetry
        let (rtol, atol) = tol.unwrap_or((0.0, 0.0));
        let sym = (0..m.nrows()).all(|i| {
            (0..m.ncols()).all(|j| (m[(i, j)] - m[(j, i)]).abs() <= atol + rtol * m[(j, i)].abs())
        });
        if !sym {
            return Err(Error::Argument(format!(
                "{name} must be a symmetric matrix"
            )));
        }
    }
    if m.nrows() != n || m.ncols() != k {
        return Err(Error::Dimension(format!(
            "Incompatible dimensions of {name} matrix; expected ({n}, {k}) but found ({}, {})",
            m.nrows(),
            m.ncols()
        )));
    }
    Ok(())
}

/// python's `method='scipy'` path inverts E and raises on a singular E.
fn check_e_scipy(scipy: bool, e: MatRef<'_, f64>) -> Result<()> {
    if scipy && solve(e, Mat::<f64>::identity(e.nrows(), e.nrows()).as_ref()).is_err() {
        return Err(Error::Argument(
            "method='scipy' requires E to be nonsingular; a truly singular E (descriptor system) is not supported by either method".into(),
        ));
    }
    Ok(())
}

fn symmetrize(x: Mat<f64>) -> Mat<f64> {
    let n = x.nrows();
    Mat::from_fn(n, n, |i, j| 0.5 * (x[(i, j)] + x[(j, i)]))
}

/// Lyapunov via SB03MD: `A X + X A^T = -Q` (continuous) or
/// `A X A^T - X = -Q` (discrete).
fn sb03(a: MatRef<'_, f64>, q: MatRef<'_, f64>, dico: Dico) -> Result<Mat<f64>> {
    let n = a.nrows();
    let mut aw = a.to_owned();
    let mut u = Mat::<f64>::identity(n, n);
    let mut c = -q.to_owned();
    let r = rlicot::s::sb03::sb03md(
        dico,
        rlicot::s::sb03::Sb03mdJob::Solution,
        rlicot::s::sb03::Sb03mdFact::NotFactored,
        Trans::Yes,
        aw.as_mut(),
        u.as_mut(),
        c.as_mut(),
    )?;
    if r.perturbed {
        return Err(Error::Slycot("the matrix A has (nearly) reciprocal or opposite eigenvalues; solution may be inaccurate".into()));
    }
    Ok(c * (1.0 / r.scale))
}

/// Generalized Lyapunov via SG03AD with `trans = 'T'`.
fn sg03(
    a: MatRef<'_, f64>,
    e: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    dico: Dico,
) -> Result<Mat<f64>> {
    let mut aw = a.to_owned();
    let mut ew = e.to_owned();
    let mut x = -q.to_owned();
    let r = rlicot::s::sg03::sg03ad(
        dico,
        rlicot::s::sg03::Sg03adJob::Solution,
        Trans::Yes,
        Uplo::Lower,
        aw.as_mut(),
        ew.as_mut(),
        None,
        x.as_mut(),
    )?;
    Ok(x * (1.0 / r.scale))
}

/// Purpose: Solve continuous-time Lyapunov, Sylvester or generalized Lyapunov equations (`lyap`).
/// Rationale: `A X + X A^T + Q = 0` by SB03MD, `A X + X Q + C = 0` by SB04MD, `A X E^T + E X A^T + Q = 0` by SG03AD, the slycot routines python uses.
/// Reference: Req: SRS-MATEQN-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/mateqn.py, lyap
/// Reference: T. Penzl, Numerical solution of generalized Lyapunov equations, Adv. Comput. Math. 8:33-48, 1998
pub fn lyap(
    a: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    c: Option<MatRef<'_, f64>>,
    e: Option<MatRef<'_, f64>>,
    opts: &MateqnOptions,
) -> Result<Mat<f64>> {
    let scipy = check_method(&opts.method)?;
    let n = a.nrows();
    check_shape(a, n, n, true, false, "A", None)?;
    match (c, e) {
        (None, None) => {
            check_shape(q, n, n, true, true, "Q", opts.symmetric_tol)?;
            sb03(a, q, Dico::Continuous)
        }
        (Some(c), None) => {
            let m = q.nrows();
            check_shape(q, m, m, true, false, "Q", None)?;
            check_shape(c, n, m, false, false, "C", None)?;
            let (mut aw, mut qw, mut cw) = (a.to_owned(), q.to_owned(), -c.to_owned());
            rlicot::s::sb04::sb04md(aw.as_mut(), qw.as_mut(), cw.as_mut())?;
            Ok(cw)
        }
        (None, Some(e)) => {
            check_shape(q, n, n, true, true, "Q", opts.symmetric_tol)?;
            check_shape(e, n, n, true, false, "E", None)?;
            check_e_scipy(scipy, e)?;
            Ok(symmetrize(sg03(a, e, q, Dico::Continuous)?))
        }
        _ => Err(Error::Argument("Invalid set of input parameters".into())),
    }
}

/// Purpose: Solve discrete-time Lyapunov, Sylvester or generalized Lyapunov equations (`dlyap`).
/// Rationale: `A X A^T - X + Q = 0` by SB03MD, `A X Q^T - X + C = 0` by SB04QD, `A X A^T - E X E^T + Q = 0` by SG03AD.
/// Reference: Req: SRS-MATEQN-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/mateqn.py, dlyap
/// Reference: G. H. Golub, S. Nash, C. Van Loan, A Hessenberg-Schur method for the problem AX + XB = C, IEEE TAC 24, 1979
pub fn dlyap(
    a: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    c: Option<MatRef<'_, f64>>,
    e: Option<MatRef<'_, f64>>,
    opts: &MateqnOptions,
) -> Result<Mat<f64>> {
    let scipy = check_method(&opts.method)?;
    let n = a.nrows();
    check_shape(a, n, n, true, false, "A", None)?;
    match (c, e) {
        (None, None) => {
            check_shape(q, n, n, true, true, "Q", opts.symmetric_tol)?;
            sb03(a, q, Dico::Discrete)
        }
        (Some(c), None) => {
            let m = q.nrows();
            check_shape(q, m, m, true, false, "Q", None)?;
            check_shape(c, n, m, false, false, "C", None)?;
            let (mut aw, mut qw, mut cw) = (-a.to_owned(), q.transpose().to_owned(), c.to_owned());
            rlicot::s::sb04::sb04qd(aw.as_mut(), qw.as_mut(), cw.as_mut())?;
            Ok(cw)
        }
        (None, Some(e)) => {
            check_shape(q, n, n, true, true, "Q", opts.symmetric_tol)?;
            check_shape(e, n, n, true, false, "E", None)?;
            check_e_scipy(scipy, e)?;
            Ok(symmetrize(sg03(a, e, q, Dico::Discrete)?))
        }
        _ => Err(Error::Argument("Invalid set of input parameters".into())),
    }
}

/// Keyword arguments of [`care`] / [`dare`].
#[derive(Debug, Clone)]
pub struct RiccatiOptions {
    /// Return the stabilizing (true, default) or anti-stabilizing solution.
    pub stabilizing: bool,
    /// Method and symmetry options.
    pub mateqn: MateqnOptions,
}

impl Default for RiccatiOptions {
    fn default() -> Self {
        RiccatiOptions {
            stabilizing: true,
            mateqn: MateqnOptions::default(),
        }
    }
}

/// Riccati solution, closed-loop eigenvalues and gain `(X, L, G)`.
pub type RiccatiSolution = (Mat<f64>, Vec<c64>, Mat<f64>);

#[allow(clippy::too_many_arguments)]
fn riccati(
    dico: Dico,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    r: Option<MatRef<'_, f64>>,
    s: Option<MatRef<'_, f64>>,
    e: Option<MatRef<'_, f64>>,
    opts: &RiccatiOptions,
) -> Result<RiccatiSolution> {
    let scipy = check_method(&opts.mateqn.method)?;
    let n = a.nrows();
    let m = b.ncols();
    let tol = opts.mateqn.symmetric_tol;
    let r = r
        .map(|x| x.to_owned())
        .unwrap_or_else(|| Mat::identity(m, m));
    check_shape(a, n, n, true, false, "A", None)?;
    check_shape(b, n, m, false, false, "B", None)?;
    check_shape(q, n, n, true, true, "Q", tol)?;
    check_shape(r.as_ref(), m, m, true, true, "R", tol)?;
    if let Some(e) = e {
        check_shape(e, n, n, true, false, "E", None)?;
    }
    if let Some(s) = s {
        check_shape(s, n, m, false, false, "S", None)?;
    }
    if scipy && !opts.stabilizing {
        return Err(Error::Argument(
            "method='scipy' not valid when stabilizing is not True".into(),
        ));
    }
    let e = e
        .map(|x| x.to_owned())
        .unwrap_or_else(|| Mat::identity(n, n));
    let s = s.map(|x| x.to_owned()).unwrap_or_else(|| Mat::zeros(n, m));
    let sort = if opts.stabilizing {
        rlicot::s::sg02::Sort::Stable
    } else {
        rlicot::s::sg02::Sort::Unstable
    };
    let out = rlicot::s::sg02::sg02ad(
        dico,
        rlicot::s::sb02::Jobb::B,
        rlicot::s::sb02::Fact::None,
        Uplo::Upper,
        sort,
        a,
        e.as_ref(),
        b,
        q,
        Some(r.as_ref()),
        Some(s.as_ref()),
        false,
        true,
        0.0,
    )?;
    let x = out.x;
    let l: Vec<c64> = (0..n)
        .map(|i| c64::new(out.alfar[i], out.alfai[i]) / out.beta[i])
        .collect();
    let bt = b.transpose();
    let g = match dico {
        Dico::Continuous => solve(r.as_ref(), (bt * &x * &e + s.transpose()).as_ref())?,
        Dico::Discrete => solve(
            (bt * &x * b + &r).as_ref(),
            (bt * &x * a + s.transpose()).as_ref(),
        )?,
    };
    Ok((x, l, g))
}

/// Purpose: Solve the continuous-time algebraic Riccati equation (`care`), returning `(X, L, G)`.
/// Rationale: SLICOT SG02AD on the extended pencil handles the cross term `S` and descriptor `E` in one path; `G = R^-1 (B^T X E + S^T)` as python.
/// Reference: Req: SRS-MATEQN-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/mateqn.py, care
pub fn care(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    r: Option<MatRef<'_, f64>>,
    s: Option<MatRef<'_, f64>>,
    e: Option<MatRef<'_, f64>>,
    opts: &RiccatiOptions,
) -> Result<RiccatiSolution> {
    riccati(Dico::Continuous, a, b, q, r, s, e, opts)
}

/// Purpose: Solve the discrete-time algebraic Riccati equation (`dare`), returning `(X, L, G)`.
/// Rationale: SLICOT SG02AD as python's slycot path; `G = (B^T X B + R)^-1 (B^T X A + S^T)`.
/// Reference: Req: SRS-MATEQN-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/mateqn.py, dare
pub fn dare(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    r: MatRef<'_, f64>,
    s: Option<MatRef<'_, f64>>,
    e: Option<MatRef<'_, f64>>,
    opts: &RiccatiOptions,
) -> Result<RiccatiSolution> {
    riccati(Dico::Discrete, a, b, q, Some(r), s, e, opts)
}
