//! State feedback design (`control/statefbk.py`): controllability and
//! observability matrices, Gramians, pole placement, LQR and state-feedback
//! controller construction.

mod iosystem;
mod lqr;
mod place;

pub use iosystem::{
    ControllerType, FeedfwdPattern, StatefbkGain, StatefbkOptions, create_statefbk_iosystem,
};
pub use lqr::{LqrOptions, dlqr, dlqr_sys, lqr, lqr_sys};
pub use place::{acker, place, place_acker, place_varga};

use rlicot::s::sb03::{Sb03mdFact, Sb03mdJob, sb03md, sb03od};
use rlicot::types::{Dico, Trans};

use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{Mat, MatRef};
use crate::lti::Lti;
use crate::statesp::StateSpace;

/// Shape check of `A` (`_ssmatrix(A, square=True, name="A")`).
pub(crate) fn check_square(a: MatRef<'_, f64>) -> Result<usize> {
    if a.nrows() != a.ncols() {
        return Err(Error::Dimension(format!(
            "A must be a square matrix; got ({}, {})",
            a.nrows(),
            a.ncols()
        )));
    }
    Ok(a.nrows())
}

/// Shape check of `B` (`_ssmatrix(B, axis=0, rows=n, name="B")`).
pub(crate) fn check_b(b: MatRef<'_, f64>, n: usize) -> Result<()> {
    if b.nrows() != n {
        return Err(Error::Dimension(format!(
            "B has the wrong number of rows; expected {n}, got {}",
            b.nrows()
        )));
    }
    Ok(())
}

/// Purpose: Controllability matrix `[B, AB, ..., A^(t-1) B]` (`ctrb`).
/// Rationale: Same column-block recursion as python; `t = None` or `t > n` means `n`.
/// Reference: Req: SRS-STATEFBK-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, ctrb
pub fn ctrb(a: MatRef<'_, f64>, b: MatRef<'_, f64>, t: Option<usize>) -> Result<Mat<f64>> {
    let n = check_square(a)?;
    check_b(b, n)?;
    let m = b.ncols();
    let t = match t {
        Some(t) if t <= n => t,
        _ => n,
    };
    let mut out = Mat::<f64>::zeros(n, t * m);
    let mut blk = b.to_owned();
    for k in 0..t {
        if k > 0 {
            blk = a * &blk;
        }
        for i in 0..n {
            for j in 0..m {
                out[(i, k * m + j)] = blk[(i, j)];
            }
        }
    }
    Ok(out)
}

/// Purpose: Observability matrix `[C; CA; ...; C A^(t-1)]` (`obsv`).
/// Rationale: Same row-block recursion as python; `t = None` or `t > n` means `n`.
/// Reference: Req: SRS-STATEFBK-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, obsv
pub fn obsv(a: MatRef<'_, f64>, c: MatRef<'_, f64>, t: Option<usize>) -> Result<Mat<f64>> {
    let n = check_square(a)?;
    if c.ncols() != n {
        return Err(Error::Dimension(format!(
            "C has the wrong number of columns; expected {n}, got {}",
            c.ncols()
        )));
    }
    let p = c.nrows();
    let t = match t {
        Some(t) if t <= n => t,
        _ => n,
    };
    let mut out = Mat::<f64>::zeros(t * p, n);
    let mut blk = c.to_owned();
    for k in 0..t {
        if k > 0 {
            blk = &blk * a;
        }
        for i in 0..p {
            for j in 0..n {
                out[(k * p + i, j)] = blk[(i, j)];
            }
        }
    }
    Ok(out)
}

/// Purpose: Controllability / observability Gramian or its Cholesky factor (`gram`).
/// Rationale: SLICOT SB03MD (`'c'`, `'o'`) and SB03OD (`'cf'`, `'of'`, upper-triangular factor) with the same arguments python passes to slycot.
/// Reference: Req: SRS-STATEFBK-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, gram
pub fn gram(sys: &StateSpace, type_: &str) -> Result<Mat<f64>> {
    if !["c", "o", "cf", "of"].contains(&type_) {
        return Err(Error::Value("That type is not supported!".into()));
    }
    let dico = if sys.isctime(false) {
        if sys.poles()?.iter().any(|p| p.re >= 0.0) {
            return Err(Error::Value("Oops, the system is unstable!".into()));
        }
        Dico::Continuous
    } else {
        if sys.poles()?.iter().any(|p| p.norm() >= 1.0) {
            return Err(Error::Value("Oops, the system is unstable!".into()));
        }
        Dico::Discrete
    };
    let n = sys.nstates();
    match type_ {
        "c" | "o" => {
            let (tra, mut c) = if type_ == "c" {
                (Trans::Yes, -(&sys.b * sys.b.transpose()))
            } else {
                (Trans::No, -(sys.c.transpose() * &sys.c))
            };
            let mut a = sys.a.clone();
            let mut u = Mat::<f64>::zeros(n, n);
            sb03md(
                dico,
                Sb03mdJob::Solution,
                Sb03mdFact::NotFactored,
                tra,
                a.as_mut(),
                u.as_mut(),
                c.as_mut(),
            )?;
            Ok(c)
        }
        _ => {
            let mut q = Mat::<f64>::zeros(n, n);
            let r = if type_ == "cf" {
                let mut a = sys.a.transpose().to_owned();
                let bt = sys.b.transpose().to_owned();
                sb03od(dico, Sb03mdFact::NotFactored, Trans::No, a.as_mut(), q.as_mut(), bt.as_ref())?
            } else {
                let mut a = sys.a.clone();
                sb03od(dico, Sb03mdFact::NotFactored, Trans::No, a.as_mut(), q.as_mut(), sys.c.as_ref())?
            };
            Ok(r.u)
        }
    }
}
