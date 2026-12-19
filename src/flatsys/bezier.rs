//! Bezier curve basis functions.

use super::basis::{BasisFamily, binom, factorial};
use crate::error::{Error, Result};

/// Purpose: Bernstein/Bezier basis of degree `N-1` on `[0, T]` (`BezierFamily`).
/// Rationale: Same explicit derivative sum as python so values agree to rounding.
/// Reference: Req: SRS-FLATSYS-BEZIER-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/bezier.py, BezierFamily
#[derive(Debug, Clone, PartialEq)]
pub struct BezierFamily {
    /// Number of basis functions.
    pub n: usize,
    /// Final time used for rescaling.
    pub t_final: f64,
}

impl BezierFamily {
    /// Create a Bezier basis with `n` functions and time scale `t_final` (python default 1).
    pub fn new(n: usize, t_final: f64) -> Self {
        BezierFamily { n, t_final }
    }
}

impl BasisFamily for BezierFamily {
    fn n(&self) -> usize {
        self.n
    }

    fn eval_deriv(&self, i: usize, k: usize, t: f64, _var: Option<usize>) -> Result<f64> {
        if i >= self.n {
            return Err(Error::Value("Basis function index too high".into()));
        } else if k >= self.n {
            return Ok(0.0);
        }
        let n = self.n - 1;
        let u = t / self.t_final;
        if k == 0 {
            return Ok(binom(n, i) * u.powi(i as i32) * (1.0 - u).powi((n - i) as i32));
        }
        let s: f64 = (i.max(k)..=n)
            .map(|j| {
                let sign = if (j - i) % 2 == 0 { 1.0 } else { -1.0 };
                sign * binom(n - i, j - i) * factorial(j) / factorial(j - k) * u.powi((j - k) as i32)
                    / self.t_final.powi(k as i32)
            })
            .sum();
        Ok(binom(n, i) * s)
    }

    fn repr(&self) -> String {
        format!("<BezierFamily: nvars=None, N={}>", self.n)
    }
}
