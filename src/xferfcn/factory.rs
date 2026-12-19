//! Factory functions of `control/xferfcn.py`.

use super::{Poly, PolyMatrix, TransferFunction, zpk2tf};
use crate::error::{Error, Result};
use crate::iosys::{IoOptions, Timebase};
use crate::linalg::c64;
use crate::lti::System;
use crate::statesp::StateSpace;

/// Purpose: Create a transfer function from numerator/denominator arrays (`tf(num, den, dt, ...)`).
/// Rationale: A single denominator is broadcast to the numerator's shape, as python does.
/// Reference: Req: SRS-XFERFCN-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/xferfcn.py, tf
pub fn tf(num: PolyMatrix, den: PolyMatrix, opts: &IoOptions) -> Result<TransferFunction> {
    let den = if den.len() == 1
        && den[0].len() == 1
        && num.iter().map(|r| r.len()).sum::<usize>() > 1
    {
        num.iter()
            .map(|r| r.iter().map(|_| den[0][0].clone()).collect())
            .collect()
    } else {
        den
    };
    TransferFunction::with_options(num, den, opts)
}

/// SISO `tf(num, den, dt)`.
pub fn tf_siso(num: &[f64], den: &[f64], opts: &IoOptions) -> Result<TransferFunction> {
    TransferFunction::with_options(vec![vec![num.to_vec()]], vec![vec![den.to_vec()]], opts)
}

/// `tf('s')` / `tf('z')`.
pub fn tf_var(var: &str) -> Result<TransferFunction> {
    match var {
        "s" => Ok(TransferFunction::s()),
        "z" => Ok(TransferFunction::z()),
        _ => Err(Error::Type(format!(
            "tf(sys): sys must be a StateSpace or TransferFunction object.   It is {var}."
        ))),
    }
}

/// `tf(sys)`: convert an LTI system to a transfer function and apply names.
pub fn tf_from(sys: &System, opts: &IoOptions) -> Result<TransferFunction> {
    // python's tf(sys) dispatches a StateSpace to ss2tf (naming included)
    if let System::Ss(s) = sys {
        return ss2tf(s, opts);
    }
    let mut t = sys.to_tf()?;
    opts.apply(&mut t)?;
    Ok(t)
}

/// Purpose: Transfer function from zeros, poles and gain (`zpk`).
/// Rationale: `scipy.signal.zpk2tf` then the TransferFunction constructor.
/// Reference: Req: SRS-XFERFCN-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/xferfcn.py, zpk
pub fn zpk(zeros: &[c64], poles: &[c64], gain: f64, opts: &IoOptions) -> Result<TransferFunction> {
    let (n, d) = zpk2tf(zeros, poles, gain);
    tf_siso(&n, &d, opts)
}

/// Purpose: Convert a state-space system to a transfer function (`ss2tf(sys)`).
/// Rationale: Uses [`TransferFunction::from_ss`]; converted names get the `converted` prefix/suffix unless the source name is generic.
/// Reference: Req: SRS-XFERFCN-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/xferfcn.py, ss2tf
pub fn ss2tf(sys: &StateSpace, opts: &IoOptions) -> Result<TransferFunction> {
    let mut t = TransferFunction::from_ss(sys)?;
    let generic = sys.io.name.starts_with("sys[") && sys.io.name.ends_with(']');
    if !generic {
        t.io.name = crate::iosys::extended_system_name(&sys.io.name, "", "", Some("converted"));
    } else {
        t.io.name = crate::iosys::generic_system_name();
    }
    opts.apply(&mut t)?;
    Ok(t)
}

/// `ss2tf(A, B, C, D)`.
pub fn ss2tf_abcd(
    a: crate::linalg::Mat<f64>,
    b: crate::linalg::Mat<f64>,
    c: crate::linalg::Mat<f64>,
    d: crate::linalg::Mat<f64>,
    opts: &IoOptions,
) -> Result<TransferFunction> {
    let s = StateSpace::new_dt(a, b, c, d, opts.dt.unwrap_or_else(Timebase::default_dt))?;
    let mut t = TransferFunction::from_ss(&s)?;
    opts.apply(&mut t)?;
    Ok(t)
}

/// Purpose: Return numerator and denominator lists of a system (`tfdata`).
/// Rationale: Converts to a transfer function first.
/// Reference: Req: SRS-XFERFCN-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/xferfcn.py, tfdata
pub fn tfdata(sys: &System) -> Result<(Vec<Vec<Poly>>, Vec<Vec<Poly>>)> {
    let t = sys.to_tf()?;
    Ok((t.num, t.den))
}
