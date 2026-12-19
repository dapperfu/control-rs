//! Base trait for flat-system basis function families.

use std::fmt::Debug;

use crate::error::{Error, Result};

/// Purpose: Family of basis functions used to represent flat outputs (`BasisFamily`).
/// Rationale: Python uses an abstract base class whose subclasses implement `eval_deriv`; a trait with provided methods gives the same shared `__call__`, `var_ncoefs` and `eval` behaviour.
/// Assumptions: `nvars() == None` means one variable shared by every flat output.
/// Reference: Req: SRS-FLATSYS-BASIS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/basis.py, BasisFamily
pub trait BasisFamily: Debug + Send + Sync {
    /// Total number of basis functions / coefficients (`N`).
    fn n(&self) -> usize;

    /// Number of independent variables (`nvars`), `None` for a scalar basis.
    fn nvars(&self) -> Option<usize> {
        None
    }

    /// Coefficient offset of each variable (`coef_offset`).
    fn coef_offset(&self) -> Vec<usize> {
        vec![0]
    }

    /// Coefficient count of each variable (`coef_length`).
    fn coef_length(&self) -> Vec<usize> {
        vec![self.n()]
    }

    /// `k`-th derivative of the `i`-th basis function at `t` (`eval_deriv`).
    fn eval_deriv(&self, i: usize, k: usize, t: f64, var: Option<usize>) -> Result<f64>;

    /// Value of the `i`-th basis function at `t` (`__call__`).
    fn call(&self, i: usize, t: f64, var: Option<usize>) -> Result<f64> {
        self.eval_deriv(i, 0, t, var)
    }

    /// Number of coefficients of variable `var` (`var_ncoefs`).
    fn var_ncoefs(&self, var: usize) -> usize {
        match self.nvars() {
            None => self.n(),
            Some(_) => self.coef_length().get(var).copied().unwrap_or(0),
        }
    }

    /// Evaluate `sum_i coeffs[i] phi_i(t)` at each time (`eval`).
    ///
    /// Returns one row per variable: a single row for a scalar basis or when
    /// `var` is given, `nvars` rows otherwise.
    fn eval(&self, coeffs: &[f64], tlist: &[f64], var: Option<usize>) -> Result<Vec<Vec<f64>>> {
        let sum = |off: usize, len: usize, v: Option<usize>| -> Result<Vec<f64>> {
            tlist
                .iter()
                .map(|&t| {
                    (0..len).try_fold(0.0, |acc, i| {
                        Ok(acc + coeffs.get(off + i).copied().unwrap_or(0.0) * self.call(i, t, v)?)
                    })
                })
                .collect()
        };
        match (self.nvars(), var) {
            (None, Some(_)) => Err(Error::Value("multi-variable call to a scalar basis".into())),
            (None, None) => Ok(vec![sum(0, self.n(), None)?]),
            (Some(nv), None) => {
                let mut off = 0;
                let mut out = Vec::with_capacity(nv);
                for j in 0..nv {
                    let len = self.var_ncoefs(j);
                    out.push(sum(off, len, Some(j))?);
                    off += len;
                }
                Ok(out)
            }
            (Some(_), Some(v)) => Ok(vec![sum(0, self.var_ncoefs(v), Some(v))?]),
        }
    }

    /// Python `repr`.
    fn repr(&self) -> String;
}

/// `n!` as a float (scipy `factorial`).
pub(crate) fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |a, k| a * k as f64)
}

/// Binomial coefficient (scipy `binom`).
pub(crate) fn binom(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    (0..k).fold(1.0, |a, j| a * (n - j) as f64 / (j + 1) as f64)
}
