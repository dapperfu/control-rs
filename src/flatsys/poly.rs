//! Polynomial basis functions `(t/T)^i`.

use super::basis::{BasisFamily, factorial};
use crate::error::Result;

/// Purpose: Polynomial basis `phi_i(t) = (t/T)^i` (`PolyFamily`).
/// Rationale: Closed-form derivatives `i!/(i-k)! (t/T)^(i-k) / T^k` as in python.
/// Reference: Req: SRS-FLATSYS-POLY-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/poly.py, PolyFamily
#[derive(Debug, Clone, PartialEq)]
pub struct PolyFamily {
    /// Number of basis functions (degree + 1 terms counted as python's `N`).
    pub n: usize,
    /// Final time used for rescaling.
    pub t_final: f64,
}

impl PolyFamily {
    /// Create a polynomial basis of order `n` with time scale `t_final` (python default 1).
    pub fn new(n: usize, t_final: f64) -> Self {
        PolyFamily { n, t_final }
    }
}

impl BasisFamily for PolyFamily {
    fn n(&self) -> usize {
        self.n
    }

    fn eval_deriv(&self, i: usize, k: usize, t: f64, _var: Option<usize>) -> Result<f64> {
        if i < k {
            return Ok(0.0);
        }
        let tt = self.t_final;
        Ok(factorial(i) / factorial(i - k) * (t / tt).powi((i - k) as i32) / tt.powi(k as i32))
    }

    fn repr(&self) -> String {
        format!("<PolyFamily: nvars=None, N={}>", self.n)
    }
}
