//! Trajectories of differentially flat systems (`SystemTrajectory`).

use std::sync::Arc;

use super::basis::BasisFamily;
use super::flatsys::Flat;
use crate::error::Result;
use crate::nlsys::{InputOutputResponse, Params};

/// Purpose: Feasible state/input trajectory of a flat system (`SystemTrajectory`).
/// Rationale: Stores the basis coefficients of each flat output and rebuilds states and inputs through the system's `reverse` map, as python does.
/// Reference: Req: SRS-FLATSYS-SYSTRAJ-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/systraj.py, SystemTrajectory
#[derive(Debug, Clone)]
pub struct SystemTrajectory {
    /// Flat system.
    pub system: Arc<dyn Flat>,
    /// Basis family.
    pub basis: Arc<dyn BasisFamily>,
    /// Coefficients per flat output.
    pub coeffs: Vec<Vec<f64>>,
    /// Flag length (number of derivatives + 1) per flat output.
    pub flaglen: Vec<usize>,
    /// Parameters used for the trajectory.
    pub params: Params,
    /// Optimal cost (set by the optimizing generators).
    pub cost: Option<f64>,
    /// Optimizer success flag.
    pub success: Option<bool>,
    /// Optimizer message.
    pub message: Option<String>,
}

impl SystemTrajectory {
    /// Create an empty trajectory (`SystemTrajectory(sys, basis, params=)`).
    pub fn new(system: Arc<dyn Flat>, basis: Arc<dyn BasisFamily>, params: Option<Params>) -> Self {
        let params = params.unwrap_or_else(|| system.params().clone());
        SystemTrajectory {
            system,
            basis,
            coeffs: vec![],
            flaglen: vec![],
            params,
            cost: None,
            success: None,
            message: None,
        }
    }

    /// States and inputs at the given times (`eval`), as `(x[i][k], u[i][k])`.
    pub fn eval(&self, tlist: &[f64]) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        let (ns, ni) = (self.system.nstates(), self.system.ninputs());
        let mut xd = vec![vec![0.0; tlist.len()]; ns];
        let mut ud = vec![vec![0.0; tlist.len()]; ni];
        for (k, &t) in tlist.iter().enumerate() {
            let mut zflag = vec![];
            for i in 0..ni {
                let fl = self.flaglen[i];
                let mut z = vec![0.0; fl];
                for j in 0..self.basis.var_ncoefs(i) {
                    for (q, zq) in z.iter_mut().enumerate() {
                        *zq += self.coeffs[i][j] * self.basis.eval_deriv(j, q, t, Some(i).filter(|_| self.basis.nvars().is_some()))?;
                    }
                }
                zflag.push(z);
            }
            let (x, u) = self.system.reverse(&zflag, &self.params)?;
            for i in 0..ns {
                xd[i][k] = x[i];
            }
            for i in 0..ni {
                ud[i][k] = u[i];
            }
        }
        Ok((xd, ud))
    }

    /// Trajectory as time response data (`response`).
    pub fn response(&self, timepts: &[f64]) -> Result<InputOutputResponse> {
        let (x, u) = self.eval(timepts)?;
        let sys = &self.system;
        let mut y = vec![vec![0.0; timepts.len()]; sys.noutputs()];
        for (k, &t) in timepts.iter().enumerate() {
            let xk: Vec<f64> = x.iter().map(|r| r[k]).collect();
            let uk: Vec<f64> = u.iter().map(|r| r[k]).collect();
            for (i, v) in sys.out(t, &xk, &uk, &self.params)?.into_iter().enumerate() {
                y[i][k] = v;
            }
        }
        Ok(InputOutputResponse {
            time: timepts.to_vec(),
            outputs: y,
            states: x,
            inputs: u,
            success: true,
            message: None,
            sysname: sys.name().to_string(),
            input_labels: sys.input_labels().to_vec(),
            output_labels: sys.output_labels().to_vec(),
            state_labels: sys.state_labels().to_vec(),
            issiso: sys.issiso(),
        })
    }
}
