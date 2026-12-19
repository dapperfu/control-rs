//! B-spline basis functions.

use super::basis::BasisFamily;
use crate::error::{Error, Result};

/// Purpose: B-spline basis of piecewise polynomials over breakpoints with given degree and smoothness (`BSplineFamily`).
/// Rationale: Knot vectors are built exactly as python does; evaluation replaces `scipy.interpolate.BSpline(...).derivative(k)(t)` by the Cox-de Boor recursion on the knot interval scipy selects (last interval at the right end, end polynomials for extrapolation).
/// Reference: Req: SRS-FLATSYS-BSPLINE-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/bspline.py, BSplineFamily
#[derive(Debug, Clone, PartialEq)]
pub struct BSplineFamily {
    /// Breakpoints (strictly increasing).
    pub breakpoints: Vec<f64>,
    /// Degree per variable.
    pub degree: Vec<usize>,
    /// Smoothness per variable.
    pub smoothness: Vec<usize>,
    /// Knot vector per variable.
    pub knotpoints: Vec<Vec<f64>>,
    nvars: Option<usize>,
    coef_offset: Vec<usize>,
    coef_length: Vec<usize>,
    n: usize,
}

impl BSplineFamily {
    /// Create a B-spline basis. `degree`/`smoothness` hold one value (used
    /// for every variable) or one per variable; `smoothness = None` uses
    /// `degree - 1`; `vars = None` describes a single unindexed variable.
    pub fn new(
        breakpoints: &[f64],
        degree: &[usize],
        smoothness: Option<&[usize]>,
        vars: Option<usize>,
    ) -> Result<Self> {
        if breakpoints.len() < 2 {
            return Err(Error::Value("break point vector must have at least 2 values".into()));
        }
        if breakpoints.windows(2).any(|w| w[1] - w[0] <= 0.0) {
            return Err(Error::Value("break points must be strictly increasing values".into()));
        }
        let nvars = vars.unwrap_or(1);
        let expand = |v: &[usize], name: &str, min: usize| -> Result<Vec<usize>> {
            let out = if v.len() == 1 {
                vec![v[0]; nvars]
            } else if v.len() == nvars {
                v.to_vec()
            } else {
                return Err(Error::Value(format!(
                    "length of '{name}' does not match number of variables"
                )));
            };
            if out.iter().any(|&x| x < min) {
                return Err(Error::Value(format!(
                    "invalid value for '{name}'; must be at least {min}"
                )));
            }
            Ok(out)
        };
        let degree = expand(degree, "degree", 1)?;
        let smoothness = match smoothness {
            Some(s) => expand(s, "smoothness", 0)?,
            None => degree.iter().map(|d| d - 1).collect(),
        };
        if (0..nvars).any(|i| degree[i] < smoothness[i] + 1) {
            return Err(Error::Value("degree must be greater than smoothness".into()));
        }
        let nb = breakpoints.len();
        let (mut coef_offset, mut coef_length, mut offset) = (vec![], vec![], 0);
        let mut knotpoints = vec![];
        for i in 0..nvars {
            let ncoefs = (degree[i] + 1) * (nb - 1) - (smoothness[i] + 1) * (nb - 2);
            coef_offset.push(offset);
            coef_length.push(ncoefs);
            offset += ncoefs;
            let mut k = vec![breakpoints[0]; degree[i] + 1];
            for &b in &breakpoints[1..nb - 1] {
                k.extend(std::iter::repeat_n(b, degree[i] - smoothness[i]));
            }
            k.extend(std::iter::repeat_n(breakpoints[nb - 1], degree[i] + 1));
            knotpoints.push(k);
        }
        Ok(BSplineFamily {
            breakpoints: breakpoints.to_vec(),
            degree,
            smoothness,
            knotpoints,
            nvars: vars,
            coef_offset,
            coef_length,
            n: offset,
        })
    }
}

/// `k`-th derivative of B-spline basis `B_{i,p}` restricted to knot interval `l`.
fn bspline_deriv(t: &[f64], i: usize, p: usize, k: usize, l: usize, x: f64) -> f64 {
    if k > p {
        return 0.0;
    }
    if p == 0 {
        return if i == l { 1.0 } else { 0.0 };
    }
    let frac = |num: f64, den: f64| if den == 0.0 { 0.0 } else { num / den };
    let (d1, d2) = (t[i + p] - t[i], t[i + p + 1] - t[i + 1]);
    if k == 0 {
        frac(x - t[i], d1) * bspline_deriv(t, i, p - 1, 0, l, x)
            + frac(t[i + p + 1] - x, d2) * bspline_deriv(t, i + 1, p - 1, 0, l, x)
    } else {
        p as f64
            * (frac(bspline_deriv(t, i, p - 1, k - 1, l, x), d1)
                - frac(bspline_deriv(t, i + 1, p - 1, k - 1, l, x), d2))
    }
}

impl BasisFamily for BSplineFamily {
    fn n(&self) -> usize {
        self.n
    }

    fn nvars(&self) -> Option<usize> {
        self.nvars
    }

    fn coef_offset(&self) -> Vec<usize> {
        self.coef_offset.clone()
    }

    fn coef_length(&self) -> Vec<usize> {
        self.coef_length.clone()
    }

    fn eval_deriv(&self, i: usize, k: usize, t: f64, var: Option<usize>) -> Result<f64> {
        let var = match (self.nvars, var) {
            (None, _) | (Some(1), None) => 0,
            (Some(_), None) => {
                return Err(Error::Value(
                    "scalar variable call to multi-variable splines".into(),
                ));
            }
            (Some(_), Some(v)) => v,
        };
        let knots = self.knotpoints.get(var).ok_or_else(|| Error::Index("bad variable".into()))?;
        let p = self.degree[var];
        let ncoef = self.coef_length[var];
        if i >= ncoef {
            return Err(Error::Index("basis function index out of range".into()));
        }
        // interval l with knots[l] <= t < knots[l+1], p <= l < ncoef
        let mut l = p;
        while l + 1 < ncoef && t >= knots[l + 1] {
            l += 1;
        }
        Ok(bspline_deriv(knots, i, p, k, l, t))
    }

    fn repr(&self) -> String {
        let nv = self.nvars.map_or("None".to_string(), |v| v.to_string());
        format!(
            "<BSplineFamily: nvars={nv}, degree={:?}, smoothness={:?}>",
            self.degree, self.smoothness
        )
    }
}
