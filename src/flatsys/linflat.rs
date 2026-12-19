//! Flat system representation of a linear SISO system.

use super::flatsys::Flat;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, IoOptions, IoSignals};
use crate::linalg::{Mat, inv, matrix_rank, poly_matrix, solve};
use crate::nlsys::{NlDynamics, Params};
use crate::statesp::StateSpace;

/// Purpose: Differentially flat form of a reachable linear SISO system (`LinearFlatSystem`).
/// Rationale: The flat output is the first state of the reachable canonical form; the transformation is computed exactly as python's `reachable_form` (ratio of reachability matrices) with rows flipped.
/// Assumptions: Continuous time, single input and output, reachable.
/// Reference: Req: SRS-FLATSYS-LINFLAT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/linflat.py, LinearFlatSystem
/// Reference: M. J. van Nieuwstadt, Trajectory Generation for Nonlinear Control Systems, PhD thesis, California Institute of Technology, 1997
#[derive(Debug, Clone)]
pub struct LinearFlatSystem {
    /// Underlying linear system.
    pub ss: StateSpace,
    /// Input function coefficients `F`.
    pub f: Vec<f64>,
    /// State transformation `T` (rows flipped reachable-form transform).
    pub t: Mat<f64>,
    /// Inverse of `T`.
    pub tinv: Mat<f64>,
    /// Flat output map `Cf`.
    pub cf: Vec<f64>,
}

fn ctrb(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let n = a.nrows();
    let mut w = Mat::zeros(n, n);
    let mut v: Vec<f64> = (0..n).map(|i| b[(i, 0)]).collect();
    for k in 0..n {
        for i in 0..n {
            w[(i, k)] = v[i];
        }
        v = (0..n).map(|i| (0..n).map(|j| a[(i, j)] * v[j]).sum()).collect();
    }
    w
}

impl LinearFlatSystem {
    /// Build from a linear system; `opts` renames signals (python `**kwargs`).
    pub fn new(linsys: &StateSpace, opts: &IoOptions) -> Result<Self> {
        if !linsys.isctime(false) {
            return Err(Error::NotImplemented(
                "requires continuous-time, linear control system".into(),
            ));
        }
        if !linsys.issiso() {
            return Err(Error::NotImplemented(
                "only single input, single output systems are supported".into(),
            ));
        }
        let mut ss = linsys.clone();
        opts.apply(&mut ss)?;
        let n = ss.nstates();
        // reachable canonical form (canonical.reachable_form)
        let apoly = poly_matrix(ss.a.as_ref())?;
        let mut az = Mat::zeros(n, n);
        let mut bz = Mat::zeros(n, 1);
        if n > 0 {
            bz[(0, 0)] = 1.0;
        }
        for i in 0..n {
            az[(0, i)] = -apoly[i + 1] / apoly[0];
            if i + 1 < n {
                az[(i + 1, i)] = 1.0;
            }
        }
        let wrx = ctrb(&ss.a, &ss.b);
        let wrz = ctrb(&az, &bz);
        if matrix_rank(wrx.as_ref(), None)? != n {
            return Err(Error::Value("System not controllable to working precision.".into()));
        }
        // Tzx = Wrz * inv(Wrx)
        let tzx = solve(wrx.transpose(), wrz.transpose())?.transpose().to_owned();
        let t = Mat::from_fn(n, n, |i, j| tzx[(n - 1 - i, j)]);
        let tinv = inv(t.as_ref())?;
        let f: Vec<f64> = (0..n).map(|j| az[(0, n - 1 - j)]).collect();
        // Cf = [1 0 ... 0] T
        let cf: Vec<f64> = (0..n).map(|j| t[(0, j)]).collect();
        Ok(LinearFlatSystem { ss, f, t, tinv, cf })
    }
}

impl InputOutputSystem for LinearFlatSystem {
    fn io(&self) -> &IoSignals {
        &self.ss.io
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        &mut self.ss.io
    }
    fn class_name(&self) -> &'static str {
        "LinearFlatSystem"
    }
}

impl NlDynamics for LinearFlatSystem {
    fn params(&self) -> &Params {
        NlDynamics::params(&self.ss)
    }
    fn rhs(&self, t: f64, x: &[f64], u: &[f64], p: &Params) -> Result<Vec<f64>> {
        self.ss.rhs(t, x, u, p)
    }
    fn out(&self, t: f64, x: &[f64], u: &[f64], p: &Params) -> Result<Vec<f64>> {
        self.ss.out(t, x, u, p)
    }
    fn as_statespace(&self) -> Option<&StateSpace> {
        Some(&self.ss)
    }
}

impl Flat for LinearFlatSystem {
    fn forward(&self, x: &[f64], u: &[f64], _params: &Params) -> Result<Vec<Vec<f64>>> {
        let n = self.ss.nstates();
        let mut z = vec![0.0; n + 1];
        z[0] = self.cf.iter().zip(x).map(|(a, b)| a * b).sum();
        let ax_bu: Vec<f64> = self.ss.dynamics(0.0, x, u)?;
        let mut h = self.cf.clone();
        for zi in z.iter_mut().skip(1) {
            *zi = h.iter().zip(&ax_bu).map(|(a, b)| a * b).sum();
            h = (0..n).map(|j| (0..n).map(|k| h[k] * self.ss.a[(k, j)]).sum()).collect();
        }
        Ok(vec![z])
    }

    fn reverse(&self, zflag: &[Vec<f64>], _params: &Params) -> Result<(Vec<f64>, Vec<f64>)> {
        let n = self.ss.nstates();
        let zf = zflag.first().ok_or_else(|| Error::Value("empty flat flag".into()))?;
        if zf.len() != n + 1 {
            return Err(Error::Value(format!("flat flag must have {} entries", n + 1)));
        }
        let z = &zf[..n];
        let x: Vec<f64> = (0..n).map(|i| (0..n).map(|j| self.tinv[(i, j)] * z[j]).sum()).collect();
        let u = zf[n] - self.f.iter().zip(z).map(|(a, b)| a * b).sum::<f64>();
        Ok((x, vec![u]))
    }
}
