//! Functions involving time delays (port of `control/delay.py`).

use crate::error::{Error, Result};

/// Purpose: Create a linear system that approximates a time delay `T` (`pade`).
/// Rationale: Closed-form Pade coefficients computed by the same recurrence as python, normalized so the leading denominator coefficient is 1.
/// Reference: Req: SRS-DELAY-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/delay.py, pade
/// Reference: G. A. Baker, P. Graves-Morris, Pade Approximants, Cambridge University Press, 1996
///
/// `n` is the denominator degree; `numdeg` the numerator degree (`None`
/// means `n`, a negative value means `n + numdeg`). Returns `(num, den)`,
/// highest power first.
pub fn pade(t: f64, n: i64, numdeg: Option<i64>) -> Result<(Vec<f64>, Vec<f64>)> {
    let numdeg = match numdeg {
        None => n,
        Some(d) if d < 0 => d + n,
        Some(d) => d,
    };
    if !(t >= 0.0) {
        return Err(Error::Value("require T >= 0".into()));
    }
    if n < 0 {
        return Err(Error::Value("require n >= 0".into()));
    }
    if !(0 <= numdeg && numdeg <= n) {
        return Err(Error::Value("require 0 <= numdeg <= n".into()));
    }
    if t == 0.0 {
        return Ok((vec![1.0], vec![1.0]));
    }
    let (nd, n) = (numdeg as usize, n as usize);
    let mut num = vec![0.0; nd + 1];
    num[nd] = 1.0;
    let mut cn = 1.0;
    for k in 1..=nd {
        cn *= -t * (nd - k + 1) as f64 / (nd + n - k + 1) as f64 / k as f64;
        num[nd - k] = cn;
    }
    let mut den = vec![0.0; n + 1];
    den[n] = 1.0;
    let mut cd = 1.0;
    for k in 1..=n {
        cd *= t * (n - k + 1) as f64 / (nd + n - k + 1) as f64 / k as f64;
        den[n - k] = cd;
    }
    let d0 = den[0];
    Ok((
        num.iter().map(|c| c / d0).collect(),
        den.iter().map(|c| c / d0).collect(),
    ))
}
