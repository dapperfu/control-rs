//! Optimization-based control and estimation (port of `control/optimal.py`).
//!
//! * [`OptimalControlProblem`] / [`solve_optimal_trajectory`] /
//!   [`create_mpc_iosystem`]: finite-horizon optimal control by shooting
//!   (simulate the system) or collocation (states are decision variables).
//! * [`OptimalEstimationProblem`] / [`solve_optimal_estimate`]: moving
//!   horizon estimation.
//! * Cost and constraint helpers (`quadratic_cost`, `*_range_constraint`,
//!   `*_poly_constraint`, ...).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::flatsys::BasisFamily;
use crate::iosys::{InputOutputSystem, IoOptions, SignalSpec, Timebase};
use crate::linalg::{Mat, inv};
use crate::nlsys::{
    DynSys, IoResponseOptions, NonlinearIOSystem, Params, SysFn, input_output_response,
};
use crate::ode::SolveIvpOptions;
use crate::optimize::{MinimizeOptions, NonlinearConstraint, OptimizeResult, lstsq, minimize};

/// Cost function `L(x, u)`.
pub type CostFn = Arc<dyn Fn(&[f64], &[f64]) -> f64 + Send + Sync>;
/// Estimation cost function `L(xhat, u, v, w)`.
pub type EstCostFn = Arc<dyn Fn(&[f64], &[f64], &[f64], &[f64]) -> f64 + Send + Sync>;

/// Purpose: Trajectory / terminal constraint `lb <= g(x, u) <= ub` (python's `(LinearConstraint, A, lb, ub)` / `(NonlinearConstraint, fun, lb, ub)` tuples).
/// Rationale: An enum replaces the scipy constraint class used as a type tag.
/// Reference: Req: SRS-OPTIMAL-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, _process_constraints
#[derive(Clone)]
pub enum TrajectoryConstraint {
    /// `lb <= A [x; u] <= ub`.
    Linear {
        /// Constraint matrix over `[x; u]`.
        a: Mat<f64>,
        /// Lower bounds.
        lb: Vec<f64>,
        /// Upper bounds.
        ub: Vec<f64>,
    },
    /// `lb <= fun(x, u) <= ub`.
    Nonlinear {
        /// Constraint function.
        fun: Arc<dyn Fn(&[f64], &[f64]) -> Vec<f64> + Send + Sync>,
        /// Lower bounds.
        lb: Vec<f64>,
        /// Upper bounds.
        ub: Vec<f64>,
    },
}

impl std::fmt::Debug for TrajectoryConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (k, lb, ub) = match self {
            TrajectoryConstraint::Linear { lb, ub, .. } => ("Linear", lb, ub),
            TrajectoryConstraint::Nonlinear { lb, ub, .. } => ("Nonlinear", lb, ub),
        };
        write!(f, "{k}Constraint(lb={lb:?}, ub={ub:?})")
    }
}

impl TrajectoryConstraint {
    fn bounds(&self) -> (&[f64], &[f64]) {
        match self {
            TrajectoryConstraint::Linear { lb, ub, .. } | TrajectoryConstraint::Nonlinear { lb, ub, .. } => {
                (lb, ub)
            }
        }
    }
    fn is_eq(&self) -> bool {
        let (lb, ub) = self.bounds();
        lb == ub
    }
    fn eval(&self, x: &[f64], u: &[f64]) -> Vec<f64> {
        match self {
            TrajectoryConstraint::Linear { a, .. } => {
                let xu: Vec<f64> = x.iter().chain(u).copied().collect();
                matvec(a, &xu)
            }
            TrajectoryConstraint::Nonlinear { fun, .. } => fun(x, u),
        }
    }
}

/// Purpose: Estimation constraint `lb <= g(xhat, u, v, w) <= ub`.
/// Rationale: Same as [`TrajectoryConstraint`] over the estimation variables.
/// Reference: Req: SRS-OPTIMAL-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, OptimalEstimationProblem._constraint_function
#[derive(Clone)]
pub enum EstimationConstraint {
    /// `lb <= A [xhat; u; v; w] <= ub`.
    Linear {
        /// Constraint matrix.
        a: Mat<f64>,
        /// Lower bounds.
        lb: Vec<f64>,
        /// Upper bounds.
        ub: Vec<f64>,
    },
    /// `lb <= fun(xhat, u, v, w) <= ub`.
    Nonlinear {
        /// Constraint function.
        fun: Arc<dyn Fn(&[f64], &[f64], &[f64], &[f64]) -> Vec<f64> + Send + Sync>,
        /// Lower bounds.
        lb: Vec<f64>,
        /// Upper bounds.
        ub: Vec<f64>,
    },
}

impl EstimationConstraint {
    fn bounds(&self) -> (&[f64], &[f64]) {
        match self {
            EstimationConstraint::Linear { lb, ub, .. } | EstimationConstraint::Nonlinear { lb, ub, .. } => {
                (lb, ub)
            }
        }
    }
    fn eval(&self, x: &[f64], u: &[f64], v: &[f64], w: &[f64]) -> Vec<f64> {
        match self {
            EstimationConstraint::Linear { a, .. } => {
                let z: Vec<f64> = x.iter().chain(u).chain(v).chain(w).copied().collect();
                matvec(a, &z)
            }
            EstimationConstraint::Nonlinear { fun, .. } => fun(x, u, v, w),
        }
    }
}

fn matvec(a: &Mat<f64>, x: &[f64]) -> Vec<f64> {
    (0..a.nrows())
        .map(|i| (0..a.ncols().min(x.len())).map(|j| a[(i, j)] * x[j]).sum())
        .collect()
}

fn col(m: &[Vec<f64>], k: usize) -> Vec<f64> {
    m.iter().map(|r| r[k]).collect()
}

/// Trajectory method (`trajectory_method=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrajectoryMethod {
    /// Simulate the system for each candidate input.
    Shooting,
    /// States are decision variables tied by trapezoidal collocation.
    Collocation,
}

impl TrajectoryMethod {
    /// Parse `'shooting'` / `'collocation'`.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "shooting" => Ok(Self::Shooting),
            "collocation" => Ok(Self::Collocation),
            _ => Err(Error::NotImplemented(format!("Unknown method {s}"))),
        }
    }
}

/// Initial guess for [`OptimalControlProblem`]: inputs (rows per input,
/// length 1 or `len(timepts)`) and, for collocation, states.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InitialGuess {
    /// Input guess.
    pub inputs: Option<Vec<Vec<f64>>>,
    /// State guess (collocation only).
    pub states: Option<Vec<Vec<f64>>>,
}

/// Purpose: Keyword arguments of [`OptimalControlProblem::new`] / [`solve_optimal_trajectory`].
/// Rationale: Defaults equal python's (`trajectory_method` from the timebase, `optimal.*` config defaults for minimize / solve_ivp settings).
/// Reference: Req: SRS-OPTIMAL-001, SRS-OPTIMAL-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, OptimalControlProblem.__init__
#[derive(Clone, Default)]
pub struct OcpOptions {
    /// Constraints applied at every time point.
    pub trajectory_constraints: Vec<TrajectoryConstraint>,
    /// Terminal cost `V(x_f, u_f)`.
    pub terminal_cost: Option<CostFn>,
    /// Constraints applied at the final time.
    pub terminal_constraints: Vec<TrajectoryConstraint>,
    /// Initial guess.
    pub initial_guess: InitialGuess,
    /// `None` → collocation for continuous time, shooting for discrete time.
    pub trajectory_method: Option<TrajectoryMethod>,
    /// Basis functions parameterising the inputs.
    pub basis: Option<Arc<dyn BasisFamily>>,
    /// Minimizer settings.
    pub minimize: MinimizeOptions,
    /// Integrator settings (shooting, continuous time).
    pub solve_ivp: Option<SolveIvpOptions>,
}

/// Purpose: Finite-horizon optimal control problem (`OptimalControlProblem`).
/// Rationale: Same decision-variable layout, cost quadrature (trapezoid for continuous time, sum for discrete time) and constraint stacking as python, solved with [`crate::optimize::minimize`].
/// Reference: Req: SRS-OPTIMAL-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, OptimalControlProblem
/// Reference: R. M. Murray, Optimization-Based Control, 2023
pub struct OptimalControlProblem {
    /// System being controlled.
    pub system: DynSys,
    /// Time points of the horizon.
    pub timepts: Vec<f64>,
    /// Integral cost.
    pub integral_cost: CostFn,
    /// Terminal cost.
    pub terminal_cost: Option<CostFn>,
    /// Trajectory constraints.
    pub trajectory_constraints: Vec<TrajectoryConstraint>,
    /// Terminal constraints.
    pub terminal_constraints: Vec<TrajectoryConstraint>,
    /// Basis (optional).
    pub basis: Option<Arc<dyn BasisFamily>>,
    /// Shooting or collocation.
    pub method: TrajectoryMethod,
    /// Minimizer settings.
    pub minimize_options: MinimizeOptions,
    /// Integrator settings.
    pub solve_ivp_options: SolveIvpOptions,
    /// Processed initial guess (decision vector).
    pub initial_guess: Mutex<Vec<f64>>,
    /// Cost function calls.
    pub cost_evaluations: AtomicUsize,
    /// Inequality constraint calls.
    pub constraint_evaluations: AtomicUsize,
    /// Equality constraint calls.
    pub eqconst_evaluations: AtomicUsize,
    /// System simulations (shooting).
    pub system_simulations: AtomicUsize,
    params: Params,
}

impl OptimalControlProblem {
    /// Create an optimal control problem.
    pub fn new(system: DynSys, timepts: &[f64], integral_cost: CostFn, opts: OcpOptions) -> Result<Self> {
        if timepts.is_empty() {
            return Err(Error::Value("timepts must not be empty".into()));
        }
        let method = opts.trajectory_method.unwrap_or(if system.isctime(false) {
            TrajectoryMethod::Collocation
        } else {
            TrajectoryMethod::Shooting
        });
        if system.isdtime(true) && opts.solve_ivp.is_some() {
            return Err(Error::Type(
                "solve_ivp method, kwargs not allowed for discrete-time systems".into(),
            ));
        }
        let params = system.params().clone();
        let mut ocp = OptimalControlProblem {
            system,
            timepts: timepts.to_vec(),
            integral_cost,
            terminal_cost: opts.terminal_cost,
            trajectory_constraints: opts.trajectory_constraints,
            terminal_constraints: opts.terminal_constraints,
            basis: opts.basis,
            method,
            minimize_options: opts.minimize,
            solve_ivp_options: opts.solve_ivp.unwrap_or_default(),
            initial_guess: Mutex::new(vec![]),
            cost_evaluations: AtomicUsize::new(0),
            constraint_evaluations: AtomicUsize::new(0),
            eqconst_evaluations: AtomicUsize::new(0),
            system_simulations: AtomicUsize::new(0),
            params,
        };
        let g = ocp.process_initial_guess(&opts.initial_guess)?;
        ocp.initial_guess = Mutex::new(g);
        Ok(ocp)
    }

    fn nt(&self) -> usize {
        self.timepts.len()
    }

    fn broadcast(&self, g: &[Vec<f64>], rows: usize) -> Result<Vec<Vec<f64>>> {
        let nt = self.nt();
        let rowfix = |r: &Vec<f64>| -> Result<Vec<f64>> {
            match r.len() {
                1 => Ok(vec![r[0]; nt]),
                n if n == nt => Ok(r.clone()),
                _ => Err(Error::Value("initial guess is the wrong shape".into())),
            }
        };
        if g.len() == rows {
            g.iter().map(rowfix).collect()
        } else if g.len() == 1 && g[0].len() == rows {
            // 1-D guess of length `rows`: one constant value per signal
            Ok(g[0].iter().map(|&v| vec![v; nt]).collect())
        } else {
            Err(Error::Value("initial guess is the wrong shape".into()))
        }
    }

    fn inputs_to_coeffs(&self, inputs: &[Vec<f64>]) -> Result<Vec<f64>> {
        let Some(basis) = &self.basis else {
            return Ok(inputs.concat());
        };
        let mut coeffs = vec![];
        for (i, row) in inputs.iter().enumerate() {
            let nc = basis.var_ncoefs(i);
            let mut m = Mat::zeros(self.nt(), nc);
            for (j, &t) in self.timepts.iter().enumerate() {
                for k in 0..nc {
                    m[(j, k)] = basis.call(k, t, None)?;
                }
            }
            coeffs.extend(lstsq(&m, row)?.0);
        }
        Ok(coeffs)
    }

    fn coeffs_to_inputs(&self, coeffs: &[f64]) -> Result<Vec<Vec<f64>>> {
        let ni = self.system.ninputs();
        match &self.basis {
            None => Ok((0..ni).map(|i| coeffs[i * self.nt()..(i + 1) * self.nt()].to_vec()).collect()),
            Some(basis) => {
                let mut out = vec![vec![0.0; self.nt()]; ni];
                let mut off = 0;
                for (i, row) in out.iter_mut().enumerate() {
                    let len = basis.var_ncoefs(i);
                    for (j, &t) in self.timepts.iter().enumerate() {
                        for k in 0..len {
                            row[j] += coeffs[off + k] * basis.call(k, t, None)?;
                        }
                    }
                    off += len;
                }
                Ok(out)
            }
        }
    }

    fn n_input_coeffs(&self) -> usize {
        let ni = self.system.ninputs();
        match &self.basis {
            None => ni * self.nt(),
            Some(b) => (0..ni).map(|i| b.var_ncoefs(i)).sum(),
        }
    }

    fn process_initial_guess(&self, g: &InitialGuess) -> Result<Vec<f64>> {
        let ni = self.system.ninputs();
        let input_guess = match &g.inputs {
            Some(u) => {
                let u = self.broadcast(u, ni)?;
                self.inputs_to_coeffs(&u)?
            }
            None => vec![0.0; self.n_input_coeffs()],
        };
        if self.method == TrajectoryMethod::Collocation {
            let ns = self.system.nstates();
            let states = match &g.states {
                Some(s) => self.broadcast(s, ns)?,
                None => {
                    let inputs = self.coeffs_to_inputs(&input_guess)?;
                    self.simulate_states(&vec![0.0; ns], &inputs)?
                }
            };
            let mut v = input_guess;
            v.extend(states.concat());
            Ok(v)
        } else {
            Ok(input_guess)
        }
    }

    fn simulate_states(&self, x0: &[f64], inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        self.system_simulations.fetch_add(1, Ordering::Relaxed);
        let r = input_output_response(
            self.system.as_ref(),
            &self.timepts,
            inputs,
            x0,
            &IoResponseOptions {
                solve_ivp: self.solve_ivp_options.clone(),
                ignore_errors: true,
                ..Default::default()
            },
        )?;
        Ok(r.states)
    }

    /// Split a decision vector into `(states, inputs)` (`_compute_states_inputs`).
    pub fn compute_states_inputs(&self, coeffs: &[f64], x0: &[f64]) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        let ns = self.system.nstates();
        let nt = self.nt();
        let (ccoef, states) = if self.method == TrajectoryMethod::Collocation {
            let split = coeffs.len() - ns * nt;
            let st: Vec<Vec<f64>> = (0..ns).map(|i| coeffs[split + i * nt..split + (i + 1) * nt].to_vec()).collect();
            (&coeffs[..split], Some(st))
        } else {
            (coeffs, None)
        };
        let inputs = self.coeffs_to_inputs(ccoef)?;
        let states = match states {
            Some(s) => s,
            None => self.simulate_states(x0, &inputs)?,
        };
        Ok((states, inputs))
    }

    fn cost_value(&self, coeffs: &[f64], x0: &[f64]) -> f64 {
        self.cost_evaluations.fetch_add(1, Ordering::Relaxed);
        let Ok((x, u)) = self.compute_states_inputs(coeffs, x0) else {
            return f64::NAN;
        };
        let nt = self.nt();
        let mut cost = if self.system.isctime(false) {
            let costs: Vec<f64> = (0..nt).map(|k| (self.integral_cost)(&col(&x, k), &col(&u, k))).collect();
            (0..nt.saturating_sub(1))
                .map(|k| 0.5 * (costs[k] + costs[k + 1]) * (self.timepts[k + 1] - self.timepts[k]))
                .sum()
        } else {
            (0..nt - 1).map(|k| (self.integral_cost)(&col(&x, k), &col(&u, k))).sum()
        };
        if let Some(tc) = &self.terminal_cost {
            cost += tc(&col(&x, nt - 1), &col(&u, nt - 1));
        }
        cost
    }

    fn constraint_values(&self, coeffs: &[f64], x0: &[f64], eq: bool) -> Vec<f64> {
        if eq {
            self.eqconst_evaluations.fetch_add(1, Ordering::Relaxed);
        } else {
            self.constraint_evaluations.fetch_add(1, Ordering::Relaxed);
        }
        let Ok((x, u)) = self.compute_states_inputs(coeffs, x0) else {
            return vec![f64::NAN];
        };
        let nt = self.nt();
        let mut v = vec![];
        for k in 0..nt {
            for c in &self.trajectory_constraints {
                if c.is_eq() == eq {
                    v.extend(c.eval(&col(&x, k), &col(&u, k)));
                }
            }
        }
        for c in &self.terminal_constraints {
            if c.is_eq() == eq {
                v.extend(c.eval(&col(&x, nt - 1), &col(&u, nt - 1)));
            }
        }
        v
    }

    fn collocation_values(&self, coeffs: &[f64], x0: &[f64]) -> Result<Vec<f64>> {
        if !self.system.isctime(false) {
            return Err(Error::NotImplemented(
                "collocation not yet implemented for discrete-time systems".into(),
            ));
        }
        let (x, u) = self.compute_states_inputs(coeffs, x0)?;
        let ns = self.system.nstates();
        let nt = self.nt();
        let mut vals = vec![vec![0.0; nt]; ns];
        let mut fk = self.system.rhs(self.timepts[0], &col(&x, 0), &col(&u, 0), &self.params)?;
        for i in 0..ns {
            vals[i][0] = x[i][0] - x0[i];
        }
        for k in 1..nt {
            let fkp1 = self.system.rhs(self.timepts[k], &col(&x, k), &col(&u, k), &self.params)?;
            let h = self.timepts[k] - self.timepts[k - 1];
            for i in 0..ns {
                vals[i][k] = x[i][k] - x[i][k - 1] - 0.5 * h * (fkp1[i] + fk[i]);
            }
            fk = fkp1;
        }
        Ok(vals.concat())
    }

    fn build_constraints(self: &Arc<Self>, x0: &[f64]) -> Vec<NonlinearConstraint> {
        let nt = self.nt();
        let (mut lb, mut ub, mut eqv) = (vec![], vec![], vec![]);
        for _ in 0..nt {
            for c in &self.trajectory_constraints {
                let (l, u) = c.bounds();
                if c.is_eq() {
                    eqv.extend_from_slice(l);
                } else {
                    lb.extend_from_slice(l);
                    ub.extend_from_slice(u);
                }
            }
        }
        for c in &self.terminal_constraints {
            let (l, u) = c.bounds();
            if c.is_eq() {
                eqv.extend_from_slice(l);
            } else {
                lb.extend_from_slice(l);
                ub.extend_from_slice(u);
            }
        }
        let mut cons = vec![];
        if !lb.is_empty() {
            let (me, x) = (self.clone(), x0.to_vec());
            cons.push(NonlinearConstraint::new(move |c| me.constraint_values(c, &x, false), lb, ub));
        }
        if !eqv.is_empty() {
            let (me, x) = (self.clone(), x0.to_vec());
            cons.push(NonlinearConstraint::new(move |c| me.constraint_values(c, &x, true), eqv.clone(), eqv));
        }
        if self.method == TrajectoryMethod::Collocation {
            let (me, x) = (self.clone(), x0.to_vec());
            let z = vec![0.0; self.system.nstates() * nt];
            cons.push(NonlinearConstraint::new(
                move |c| me.collocation_values(c, &x).unwrap_or_else(|_| vec![f64::NAN; z.len().max(1)]),
                vec![0.0; self.system.nstates() * nt],
                vec![0.0; self.system.nstates() * nt],
            ));
        }
        cons
    }

    /// Solve the problem from initial state `x` (`compute_trajectory`).
    pub fn compute_trajectory(self: &Arc<Self>, x: &[f64], initial_guess: Option<&InitialGuess>) -> Result<OptimalControlResult> {
        let x0 = crate::nlsys::process_vector_argument(x, "x0", self.system.nstates())?;
        let guess = match initial_guess {
            Some(g) => self.process_initial_guess(g)?,
            None => self.initial_guess.lock().map_err(|_| Error::Value("poisoned".into()))?.clone(),
        };
        let cons = self.build_constraints(&x0);
        let me = self.clone();
        let xx = x0.clone();
        let res = minimize(&move |c: &[f64]| me.cost_value(c, &xx), &guess, &cons, &self.minimize_options);
        OptimalControlResult::new(self, res, &x0)
    }

    /// First input of the optimal trajectory (`compute_mpc`).
    pub fn compute_mpc(self: &Arc<Self>, x: &[f64]) -> Result<Vec<f64>> {
        let r = self.compute_trajectory(x, None)?;
        Ok(col(&r.inputs, 0))
    }

    /// Summary statistics text (`_print_statistics`), optionally resetting the counters.
    pub fn statistics(&self, reset: bool) -> String {
        let ld = |a: &AtomicUsize| a.load(Ordering::Relaxed);
        let mut s = format!("Summary statistics:\n* Cost function calls: {}\n", ld(&self.cost_evaluations));
        if ld(&self.constraint_evaluations) > 0 {
            s += &format!("* Constraint calls: {}\n", ld(&self.constraint_evaluations));
        }
        if ld(&self.eqconst_evaluations) > 0 {
            s += &format!("* Eqconst calls: {}\n", ld(&self.eqconst_evaluations));
        }
        s += &format!("* System simulations: {}\n", ld(&self.system_simulations));
        if reset {
            for a in [&self.cost_evaluations, &self.constraint_evaluations, &self.eqconst_evaluations, &self.system_simulations] {
                a.store(0, Ordering::Relaxed);
            }
        }
        s
    }

    /// Model predictive controller as an I/O system (`create_mpc_iosystem` method).
    pub fn create_mpc_iosystem(self: &Arc<Self>, opts: &IoOptions) -> Result<NonlinearIOSystem> {
        if self.system.dt() == Timebase::Continuous {
            return Err(Error::NotImplemented(
                "MPC for continuous-time systems not implemented".into(),
            ));
        }
        let ni = self.system.ninputs();
        let (me1, me2) = (self.clone(), self.clone());
        let has_basis = self.basis.is_some();
        let upd: SysFn = Arc::new(move |_t, x, u, _p| {
            let nper = x.len() / ni.max(1);
            let guess: Vec<f64> = if has_basis {
                x.to_vec()
            } else {
                (0..ni)
                    .flat_map(|i| {
                        let r = &x[i * nper..(i + 1) * nper];
                        r[1..].iter().copied().chain(r.last().copied())
                    })
                    .collect()
            };
            if let Ok(mut g) = me1.initial_guess.lock() {
                *g = guess;
            }
            match me1.compute_trajectory(u, None) {
                Ok(r) => r.inputs.concat(),
                Err(_) => vec![f64::NAN; x.len()],
            }
        });
        let out: SysFn = Arc::new(move |_t, x, u, _p| {
            if let Ok(mut g) = me2.initial_guess.lock() {
                *g = x.to_vec();
            }
            match me2.compute_trajectory(u, None) {
                Ok(r) => col(&r.inputs, 0),
                Err(_) => vec![f64::NAN; ni],
            }
        });
        let mut o = opts.clone();
        o.inputs.get_or_insert(SignalSpec::Names(self.system.state_labels().to_vec()));
        o.outputs.get_or_insert(SignalSpec::Names(self.system.input_labels().to_vec()));
        o.states.get_or_insert(SignalSpec::Count(self.n_input_coeffs()));
        o.dt = Some(self.system.dt());
        NonlinearIOSystem::new(Some(upd), Some(out), Params::new(), &o)
    }
}

/// Purpose: Result of an optimal control computation (`OptimalControlResult`).
/// Rationale: The scipy `OptimizeResult` fields plus the time, input and state trajectories python attaches.
/// Reference: Req: SRS-OPTIMAL-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, OptimalControlResult
#[derive(Debug, Clone, PartialEq)]
pub struct OptimalControlResult {
    /// Raw optimizer result.
    pub result: OptimizeResult,
    /// Final cost.
    pub cost: f64,
    /// Whether the optimizer succeeded.
    pub success: bool,
    /// Optimizer message.
    pub message: String,
    /// Time points.
    pub time: Vec<f64>,
    /// Optimal inputs `inputs[i][k]`.
    pub inputs: Vec<Vec<f64>>,
    /// Resulting states `states[i][k]`.
    pub states: Vec<Vec<f64>>,
}

impl OptimalControlResult {
    fn new(ocp: &OptimalControlProblem, res: OptimizeResult, x0: &[f64]) -> Result<Self> {
        let (states, inputs) = ocp.compute_states_inputs(&res.x, x0)?;
        Ok(OptimalControlResult {
            cost: res.fun,
            success: res.success,
            message: res.message.clone(),
            result: res,
            time: ocp.timepts.clone(),
            inputs,
            states,
        })
    }
}

/// Purpose: Solve an optimal control problem in one call (`solve_optimal_trajectory`, alias `solve_ocp`).
/// Rationale: Builds an [`OptimalControlProblem`] and calls `compute_trajectory`, as python does.
/// Reference: Req: SRS-OPTIMAL-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, solve_optimal_trajectory
pub fn solve_optimal_trajectory(
    sys: DynSys,
    timepts: &[f64],
    initial_state: &[f64],
    integral_cost: CostFn,
    opts: OcpOptions,
) -> Result<OptimalControlResult> {
    let ocp = Arc::new(OptimalControlProblem::new(sys, timepts, integral_cost, opts)?);
    ocp.compute_trajectory(initial_state, None)
}

/// Alias of [`solve_optimal_trajectory`] (`solve_ocp`).
pub fn solve_ocp(
    sys: DynSys,
    timepts: &[f64],
    initial_state: &[f64],
    integral_cost: CostFn,
    opts: OcpOptions,
) -> Result<OptimalControlResult> {
    solve_optimal_trajectory(sys, timepts, initial_state, integral_cost, opts)
}

/// Purpose: Create a model predictive controller I/O system (`create_mpc_iosystem`).
/// Rationale: Builds the problem and delegates to [`OptimalControlProblem::create_mpc_iosystem`].
/// Reference: Req: SRS-OPTIMAL-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, create_mpc_iosystem
pub fn create_mpc_iosystem(
    sys: DynSys,
    timepts: &[f64],
    integral_cost: CostFn,
    opts: OcpOptions,
    io: &IoOptions,
) -> Result<NonlinearIOSystem> {
    let ocp = Arc::new(OptimalControlProblem::new(sys, timepts, integral_cost, opts)?);
    ocp.create_mpc_iosystem(io)
}

// ---------------------------------------------------------------------------
// Optimal estimation
// ---------------------------------------------------------------------------

/// Purpose: Moving-horizon optimal estimation problem (`OptimalEstimationProblem`).
/// Rationale: Decision vector `[xhat (n x N), v (ndist x N)]` with collocation constraints and the python cost quadrature.
/// Reference: Req: SRS-OPTIMAL-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, OptimalEstimationProblem
pub struct OptimalEstimationProblem {
    /// System model.
    pub system: DynSys,
    /// Time points.
    pub timepts: Vec<f64>,
    /// Integral cost `L(xhat, u, v, w)`.
    pub integral_cost: EstCostFn,
    /// Terminal (arrival) cost `V(xhat_0, x0)`.
    pub terminal_cost: Option<CostFn>,
    /// Trajectory constraints.
    pub trajectory_constraints: Vec<EstimationConstraint>,
    /// Control input indices (`None` → derived from the data).
    pub control_indices: Option<Vec<usize>>,
    /// Disturbance input indices.
    pub disturbance_indices: Option<Vec<usize>>,
    /// Minimizer settings.
    pub minimize_options: MinimizeOptions,
    params: Params,
}

struct EstData {
    u: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    x0: Option<Vec<f64>>,
    ctrl: Vec<usize>,
    dist: Vec<usize>,
}

/// Purpose: Result of an estimation (`OptimalEstimationResult`).
/// Rationale: Optimizer result plus the estimated states, disturbances (`inputs`) and residuals (`outputs`) as python stores them.
/// Reference: Req: SRS-OPTIMAL-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, OptimalEstimationResult
#[derive(Debug, Clone, PartialEq)]
pub struct OptimalEstimationResult {
    /// Raw optimizer result.
    pub result: OptimizeResult,
    /// Final cost.
    pub cost: f64,
    /// Success flag.
    pub success: bool,
    /// Time points.
    pub time: Vec<f64>,
    /// Estimated states.
    pub states: Vec<Vec<f64>>,
    /// Estimated disturbances `v`.
    pub inputs: Vec<Vec<f64>>,
    /// Measurement residuals `w = y - yhat`.
    pub outputs: Vec<Vec<f64>>,
}

impl OptimalEstimationProblem {
    /// Create an estimation problem.
    pub fn new(
        system: DynSys,
        timepts: &[f64],
        integral_cost: EstCostFn,
        terminal_cost: Option<CostFn>,
        trajectory_constraints: Vec<EstimationConstraint>,
        control_indices: Option<Vec<usize>>,
        disturbance_indices: Option<Vec<usize>>,
        minimize_options: MinimizeOptions,
    ) -> Result<Self> {
        if timepts.len() < 2 {
            return Err(Error::Value("timepts must have at least two points".into()));
        }
        let params = system.params().clone();
        Ok(OptimalEstimationProblem {
            system,
            timepts: timepts.to_vec(),
            integral_cost,
            terminal_cost,
            trajectory_constraints,
            control_indices,
            disturbance_indices,
            minimize_options,
            params,
        })
    }

    fn indices(&self, ndist_from_data: Option<usize>) -> Result<(Vec<usize>, Vec<usize>)> {
        let ni = self.system.ninputs();
        let complement = |v: &[usize]| (0..ni).filter(|i| !v.contains(i)).collect::<Vec<_>>();
        match (&self.control_indices, &self.disturbance_indices) {
            (Some(c), _) => Ok((c.clone(), complement(c))),
            (None, Some(d)) => Ok((complement(d), d.clone())),
            (None, None) => match ndist_from_data {
                Some(k) if k <= ni => {
                    let d: Vec<usize> = (ni - k..ni).collect();
                    Ok((complement(&d), d))
                }
                Some(_) => Err(Error::Value("input vector is incorrect shape".into())),
                None => Ok(((0..ni).collect(), (0..ni).collect())),
            },
        }
    }

    fn unpack(&self, xvec: &[f64], d: &EstData) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        let (ns, nt) = (self.system.nstates(), self.timepts.len());
        let nd = d.dist.len();
        let xhat: Vec<Vec<f64>> = (0..ns).map(|i| xvec[i * nt..(i + 1) * nt].to_vec()).collect();
        let off = ns * nt;
        let v: Vec<Vec<f64>> = (0..nd).map(|i| xvec[off + i * nt..off + (i + 1) * nt].to_vec()).collect();
        let mut w = vec![vec![0.0; nt]; self.system.noutputs()];
        for k in 0..nt {
            let inp = self.full_inputs(d, &v, k, true);
            let yh = self.system.out(self.timepts[k], &col(&xhat, k), &inp, &self.params)?;
            for (i, row) in w.iter_mut().enumerate() {
                row[k] = d.y[i][k] - yh[i];
            }
        }
        Ok((xhat, d.u.clone(), v, w))
    }

    fn full_inputs(&self, d: &EstData, v: &[Vec<f64>], k: usize, assign: bool) -> Vec<f64> {
        let mut inp = vec![0.0; self.system.ninputs()];
        for (j, &i) in d.ctrl.iter().enumerate() {
            inp[i] = d.u[j][k];
        }
        for (j, &i) in d.dist.iter().enumerate() {
            if assign {
                inp[i] = v[j][k];
            } else {
                inp[i] += v[j][k];
            }
        }
        inp
    }

    fn cost(&self, xvec: &[f64], d: &EstData) -> f64 {
        let Ok((xh, u, v, w)) = self.unpack(xvec, d) else { return f64::NAN };
        let nt = self.timepts.len();
        let costs: Vec<f64> = (0..nt)
            .map(|k| (self.integral_cost)(&col(&xh, k), &col(&u, k), &col(&v, k), &col(&w, k)))
            .collect();
        let mut c = if self.system.isctime(false) {
            (0..nt - 1).map(|k| 0.5 * (costs[k] + costs[k + 1]) * (self.timepts[k + 1] - self.timepts[k])).sum()
        } else {
            costs.iter().sum()
        };
        if let (Some(tc), Some(x0)) = (&self.terminal_cost, &d.x0) {
            c += tc(&col(&xh, 0), x0);
        }
        c
    }

    fn constraint_values(&self, xvec: &[f64], d: &EstData, eq: bool) -> Vec<f64> {
        let Ok((xh, u, v, w)) = self.unpack(xvec, d) else { return vec![f64::NAN] };
        let mut out = vec![];
        for k in 0..self.timepts.len() {
            for c in &self.trajectory_constraints {
                let (lb, ub) = c.bounds();
                if (lb == ub) == eq {
                    out.extend(c.eval(&col(&xh, k), &col(&u, k), &col(&v, k), &col(&w, k)));
                }
            }
        }
        out
    }

    fn collocation(&self, xvec: &[f64], d: &EstData) -> Vec<f64> {
        let Ok((xh, _u, v, _w)) = self.unpack(xvec, d) else { return vec![f64::NAN] };
        let (ns, nt) = (self.system.nstates(), self.timepts.len());
        let mut vals = vec![vec![0.0; nt - 1]; ns];
        let inp = |k: usize| self.full_inputs(d, &v, k, false);
        let rhs = |k: usize| self.system.rhs(self.timepts[k], &col(&xh, k), &inp(k), &self.params);
        if self.system.isctime(false) {
            let Ok(mut fk) = rhs(0) else { return vec![f64::NAN] };
            for k in 0..nt - 1 {
                let Ok(fkp1) = rhs(k + 1) else { return vec![f64::NAN] };
                let h = self.timepts[k + 1] - self.timepts[k];
                for i in 0..ns {
                    vals[i][k] = xh[i][k + 1] - xh[i][k] - 0.5 * h * (fkp1[i] + fk[i]);
                }
                fk = fkp1;
            }
        } else {
            for k in 0..nt - 1 {
                let Ok(f) = rhs(k) else { return vec![f64::NAN] };
                for i in 0..ns {
                    vals[i][k] = xh[i][k + 1] - f[i];
                }
            }
        }
        vals.concat()
    }

    /// Estimate the state trajectory from measurements (`compute_estimate`).
    ///
    /// `outputs` is `noutputs x N`, `inputs` is `ncontrols x N`;
    /// `initial_guess` is `(states n x N, disturbances ndist x N)`.
    pub fn compute_estimate(
        self: &Arc<Self>,
        outputs: &[Vec<f64>],
        inputs: &[Vec<f64>],
        initial_state: Option<&[f64]>,
        initial_guess: Option<(&[Vec<f64>], &[Vec<f64>])>,
    ) -> Result<OptimalEstimationResult> {
        let nt = self.timepts.len();
        if outputs.iter().chain(inputs).any(|r| r.len() != nt) {
            return Err(Error::Value(format!("measurement/input rows must have length {nt}")));
        }
        let (ctrl, dist) = self.indices(Some(self.system.ninputs().saturating_sub(inputs.len())))?;
        if inputs.len() != ctrl.len() {
            return Err(Error::Value(format!(
                "input vector is incorrect shape; should be {} x {nt}",
                ctrl.len()
            )));
        }
        if outputs.len() != self.system.noutputs() {
            return Err(Error::Value(format!(
                "measurements vector is incorrect shape; should be {} x {nt}",
                self.system.noutputs()
            )));
        }
        let ns = self.system.nstates();
        let nd = dist.len();
        let guess = match initial_guess {
            None => vec![0.0; (ns + nd) * nt],
            Some((xs, vs)) => {
                if xs.len() != ns || xs.iter().any(|r| r.len() != nt) {
                    return Err(Error::Value(format!(
                        "initial guess for state estimate must have shape {ns} x {nt}"
                    )));
                }
                if vs.len() != nd || vs.iter().any(|r| r.len() != nt) {
                    return Err(Error::Value(format!(
                        "initial guess for disturbances must have shape {nd} x {nt}"
                    )));
                }
                xs.concat().into_iter().chain(vs.concat()).collect()
            }
        };
        let data = Arc::new(EstData {
            u: inputs.to_vec(),
            y: outputs.to_vec(),
            x0: initial_state.map(|x| x.to_vec()),
            ctrl,
            dist,
        });
        let (mut lb, mut ub, mut eqv) = (vec![], vec![], vec![]);
        for _ in 0..nt {
            for c in &self.trajectory_constraints {
                let (l, u) = c.bounds();
                if l == u {
                    eqv.extend_from_slice(l);
                } else {
                    lb.extend_from_slice(l);
                    ub.extend_from_slice(u);
                }
            }
        }
        let mut cons = vec![];
        if !lb.is_empty() {
            let (me, d) = (self.clone(), data.clone());
            cons.push(NonlinearConstraint::new(move |x| me.constraint_values(x, &d, false), lb, ub));
        }
        if !eqv.is_empty() {
            let (me, d) = (self.clone(), data.clone());
            cons.push(NonlinearConstraint::new(move |x| me.constraint_values(x, &d, true), eqv.clone(), eqv));
        }
        {
            let (me, d) = (self.clone(), data.clone());
            let z = vec![0.0; ns * (nt - 1)];
            cons.push(NonlinearConstraint::new(move |x| me.collocation(x, &d), z.clone(), z));
        }
        let (me, d) = (self.clone(), data.clone());
        let res = minimize(&move |x: &[f64]| me.cost(x, &d), &guess, &cons, &self.minimize_options);
        let (xh, _u, v, w) = self.unpack(&res.x, &data)?;
        Ok(OptimalEstimationResult {
            cost: res.fun,
            success: res.success,
            result: res,
            time: self.timepts.clone(),
            states: xh,
            inputs: v,
            outputs: w,
        })
    }

    /// Moving horizon estimator as an I/O system (`create_mhe_iosystem`).
    ///
    /// Inputs are the measurements followed by the control inputs; outputs
    /// are the state estimates.
    pub fn create_mhe_iosystem(self: &Arc<Self>, opts: &IoOptions) -> Result<NonlinearIOSystem> {
        if self.system.dt() == Timebase::Continuous {
            return Err(Error::NotImplemented(
                "MHE for continuous-time systems not implemented".into(),
            ));
        }
        if opts.states.is_some() {
            return Err(Error::Value("user-specified state signal names not allowed".into()));
        }
        let (ctrl, dist) = self.indices(None)?;
        let sys = &self.system;
        let (ns, ni, no) = (sys.nstates(), sys.ninputs(), sys.noutputs());
        let nt = self.timepts.len();
        let nstates = (ns + ni + no) * nt;
        let (nc, nd) = (ctrl.len(), dist.len());
        let me = self.clone();
        let upd: SysFn = Arc::new(move |_t, xvec, uvec, _p| {
            let take = |off: usize, rows: usize| -> Vec<Vec<f64>> {
                (0..rows).map(|i| xvec[off + i * nt..off + (i + 1) * nt].to_vec()).collect()
            };
            let shift = |m: Vec<Vec<f64>>, newcol: Option<&[f64]>| -> Vec<Vec<f64>> {
                m.into_iter()
                    .enumerate()
                    .map(|(i, r)| {
                        let last = newcol.map_or(r[nt - 1], |c| c[i]);
                        r[1..].iter().copied().chain(std::iter::once(last)).collect()
                    })
                    .collect()
            };
            let y = &uvec[..no];
            let u = &uvec[no..];
            let xhat = shift(take(0, ns), None);
            let uu = shift(take(ns * nt, nc), Some(u));
            let vv = shift(take((ns + nc) * nt, nd), None);
            let yy = shift(take((ns + nc + nd) * nt, no), Some(y));
            let x0 = col(&xhat, 0);
            match me.compute_estimate(&yy, &uu, Some(&x0), Some((&xhat, &vv))) {
                Ok(est) => est
                    .states
                    .concat()
                    .into_iter()
                    .chain(uu.concat())
                    .chain(est.inputs.concat())
                    .chain(yy.concat())
                    .collect(),
                Err(_) => vec![f64::NAN; xvec.len()],
            }
        });
        let me2 = self.clone();
        let out: SysFn = Arc::new(move |t, xvec, _u, _p| {
            let xhat: Vec<f64> = (0..ns).map(|i| xvec[i * nt + nt - 1]).collect();
            let uv: Vec<f64> = (0..ni).map(|i| xvec[ns * nt + i * nt + nt - 1]).collect();
            me2.system.rhs(t, &xhat, &uv, &me2.params).unwrap_or_else(|_| vec![f64::NAN; ns])
        });
        let estimate: Vec<String> = (0..ns).map(|i| format!("xhat[{i}]")).collect();
        let mut inputs = sys.output_labels().to_vec();
        inputs.extend(ctrl.iter().map(|&i| sys.input_labels()[i].clone()));
        let mut o = opts.clone();
        o.inputs.get_or_insert(SignalSpec::Names(inputs));
        o.outputs.get_or_insert(SignalSpec::Names(estimate));
        o.states = Some(SignalSpec::Count(nstates));
        o.dt = Some(sys.dt());
        NonlinearIOSystem::new(Some(upd), Some(out), Params::new(), &o)
    }
}

/// Purpose: Solve an optimal estimation problem in one call (`solve_optimal_estimate`, alias `solve_oep`).
/// Rationale: Builds an [`OptimalEstimationProblem`] and calls `compute_estimate`.
/// Reference: Req: SRS-OPTIMAL-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, solve_optimal_estimate
pub fn solve_optimal_estimate(
    sys: DynSys,
    timepts: &[f64],
    outputs: &[Vec<f64>],
    inputs: &[Vec<f64>],
    integral_cost: EstCostFn,
    initial_state: Option<&[f64]>,
    trajectory_constraints: Vec<EstimationConstraint>,
    initial_guess: Option<(&[Vec<f64>], &[Vec<f64>])>,
) -> Result<OptimalEstimationResult> {
    let oep = Arc::new(OptimalEstimationProblem::new(
        sys,
        timepts,
        integral_cost,
        None,
        trajectory_constraints,
        None,
        None,
        MinimizeOptions::default(),
    )?);
    oep.compute_estimate(outputs, inputs, initial_state, initial_guess)
}

// ---------------------------------------------------------------------------
// Costs and constraints
// ---------------------------------------------------------------------------

fn square_or_scalar(m: &Mat<f64>, n: usize, what: &str) -> Result<Mat<f64>> {
    if m.nrows() == 1 && m.ncols() == 1 {
        Ok(Mat::from_fn(n, n, |i, j| if i == j { m[(0, 0)] } else { 0.0 }))
    } else if m.nrows() == n && m.ncols() == n {
        Ok(m.clone())
    } else {
        Err(Error::Value(format!("{what} matrix is the wrong shape")))
    }
}

fn quad(m: &Mat<f64>, v: &[f64]) -> f64 {
    let mv = matvec(m, v);
    v.iter().zip(&mv).map(|(a, b)| a * b).sum()
}

/// Purpose: Quadratic cost `(x-x0)'Q(x-x0) + (u-u0)'R(u-u0)` (`quadratic_cost`).
/// Rationale: Scalar `Q`/`R` (1x1) are expanded to multiples of the identity; `None` drops that term, as in python.
/// Reference: Req: SRS-OPTIMAL-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, quadratic_cost
pub fn quadratic_cost(
    sys: &dyn InputOutputSystem,
    q: Option<&Mat<f64>>,
    r: Option<&Mat<f64>>,
    x0: Option<&[f64]>,
    u0: Option<&[f64]>,
) -> Result<CostFn> {
    let q = q.map(|q| square_or_scalar(q, sys.nstates(), "Q")).transpose()?;
    let r = r.map(|r| square_or_scalar(r, sys.ninputs(), "R")).transpose()?;
    let x0 = x0.map(|v| crate::nlsys::process_vector_argument(v, "x0", sys.nstates())).transpose()?;
    let u0 = u0.map(|v| crate::nlsys::process_vector_argument(v, "u0", sys.ninputs())).transpose()?;
    Ok(Arc::new(move |x: &[f64], u: &[f64]| {
        let dx: Vec<f64> = x.iter().enumerate().map(|(i, v)| v - x0.as_ref().map_or(0.0, |o| o[i])).collect();
        let du: Vec<f64> = u.iter().enumerate().map(|(i, v)| v - u0.as_ref().map_or(0.0, |o| o[i])).collect();
        q.as_ref().map_or(0.0, |q| quad(q, &dx)) + r.as_ref().map_or(0.0, |r| quad(r, &du))
    }))
}

/// Purpose: Gaussian negative log-likelihood cost `v'Rv^-1 v + w'Rw^-1 w` (`gaussian_likelihood_cost`).
/// Rationale: Inverses are computed once when the cost is built.
/// Reference: Req: SRS-OPTIMAL-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, gaussian_likelihood_cost
pub fn gaussian_likelihood_cost(
    sys: &dyn InputOutputSystem,
    rv: Option<&Mat<f64>>,
    rw: Option<&Mat<f64>>,
) -> Result<EstCostFn> {
    let rvi = rv.map(|m| inv(m.as_ref())).transpose()?;
    let rwi = rw
        .map(|m| square_or_scalar(m, sys.noutputs(), "Rw").and_then(|m| inv(m.as_ref())))
        .transpose()?;
    Ok(Arc::new(move |_x: &[f64], _u: &[f64], v: &[f64], w: &[f64]| {
        rvi.as_ref().map_or(0.0, |m| quad(m, v)) + rwi.as_ref().map_or(0.0, |m| quad(m, w))
    }))
}

/// Purpose: Polytope state constraint `A x <= b` (`state_poly_constraint`).
/// Rationale: Linear constraint over `[x; u]` with zero input columns and `-inf` lower bounds.
/// Reference: Req: SRS-OPTIMAL-010, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, state_poly_constraint
pub fn state_poly_constraint(sys: &dyn InputOutputSystem, a: &Mat<f64>, b: &[f64]) -> Result<TrajectoryConstraint> {
    let (n, m) = (sys.nstates(), sys.ninputs());
    if a.ncols() != n {
        return Err(Error::Value("polytope matrix must match number of states".into()));
    }
    if a.nrows() != b.len() {
        return Err(Error::Value("number of bounds must match number of constraints".into()));
    }
    Ok(TrajectoryConstraint::Linear {
        a: Mat::from_fn(a.nrows(), n + m, |i, j| if j < n { a[(i, j)] } else { 0.0 }),
        lb: vec![f64::NEG_INFINITY; b.len()],
        ub: b.to_vec(),
    })
}

/// Purpose: Box state constraint `lb <= x <= ub` (`state_range_constraint`).
/// Rationale: Identity on the state part of `[x; u]`.
/// Reference: Req: SRS-OPTIMAL-011, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, state_range_constraint
pub fn state_range_constraint(sys: &dyn InputOutputSystem, lb: &[f64], ub: &[f64]) -> Result<TrajectoryConstraint> {
    let (n, m) = (sys.nstates(), sys.ninputs());
    if lb.len() != n || ub.len() != n {
        return Err(Error::Value("state bounds must match number of states".into()));
    }
    Ok(TrajectoryConstraint::Linear {
        a: Mat::from_fn(n, n + m, |i, j| if i == j { 1.0 } else { 0.0 }),
        lb: lb.to_vec(),
        ub: ub.to_vec(),
    })
}

/// Purpose: Polytope input constraint `A u <= b` (`input_poly_constraint`).
/// Rationale: Linear constraint over `[x; u]` with zero state columns.
/// Reference: Req: SRS-OPTIMAL-012, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, input_poly_constraint
pub fn input_poly_constraint(sys: &dyn InputOutputSystem, a: &Mat<f64>, b: &[f64]) -> Result<TrajectoryConstraint> {
    let (n, m) = (sys.nstates(), sys.ninputs());
    if a.ncols() != m {
        return Err(Error::Value("polytope matrix must match number of inputs".into()));
    }
    if a.nrows() != b.len() {
        return Err(Error::Value("number of bounds must match number of constraints".into()));
    }
    Ok(TrajectoryConstraint::Linear {
        a: Mat::from_fn(a.nrows(), n + m, |i, j| if j >= n { a[(i, j - n)] } else { 0.0 }),
        lb: vec![f64::NEG_INFINITY; b.len()],
        ub: b.to_vec(),
    })
}

/// Purpose: Box input constraint `lb <= u <= ub` (`input_range_constraint`).
/// Rationale: Identity on the input part of `[x; u]`.
/// Reference: Req: SRS-OPTIMAL-013, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, input_range_constraint
pub fn input_range_constraint(sys: &dyn InputOutputSystem, lb: &[f64], ub: &[f64]) -> Result<TrajectoryConstraint> {
    let (n, m) = (sys.nstates(), sys.ninputs());
    if lb.len() != m || ub.len() != m {
        return Err(Error::Value("input bounds must match number of inputs".into()));
    }
    Ok(TrajectoryConstraint::Linear {
        a: Mat::from_fn(m, n + m, |i, j| if j == n + i { 1.0 } else { 0.0 }),
        lb: lb.to_vec(),
        ub: ub.to_vec(),
    })
}

/// Purpose: Polytope output constraint `A y <= b` (`output_poly_constraint`).
/// Rationale: Nonlinear constraint evaluating the system output at `t = 0` with default parameters.
/// Reference: Req: SRS-OPTIMAL-014, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, output_poly_constraint
pub fn output_poly_constraint(sys: DynSys, a: &Mat<f64>, b: &[f64]) -> Result<TrajectoryConstraint> {
    if a.ncols() != sys.noutputs() {
        return Err(Error::Value("polytope matrix must match number of outputs".into()));
    }
    if a.nrows() != b.len() {
        return Err(Error::Value("number of bounds must match number of constraints".into()));
    }
    let a2 = a.clone();
    let p = sys.params().clone();
    Ok(TrajectoryConstraint::Nonlinear {
        fun: Arc::new(move |x, u| match sys.out(0.0, x, u, &p) {
            Ok(y) => matvec(&a2, &y),
            Err(_) => vec![f64::NAN; a2.nrows()],
        }),
        lb: vec![f64::NEG_INFINITY; b.len()],
        ub: b.to_vec(),
    })
}

/// Purpose: Box output constraint `lb <= y <= ub` (`output_range_constraint`).
/// Rationale: Nonlinear constraint evaluating the system output.
/// Reference: Req: SRS-OPTIMAL-015, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, output_range_constraint
pub fn output_range_constraint(sys: DynSys, lb: &[f64], ub: &[f64]) -> Result<TrajectoryConstraint> {
    let p = sys.noutputs();
    if lb.len() != p || ub.len() != p {
        return Err(Error::Value("output bounds must match number of outputs".into()));
    }
    let params = sys.params().clone();
    Ok(TrajectoryConstraint::Nonlinear {
        fun: Arc::new(move |x, u| sys.out(0.0, x, u, &params).unwrap_or_else(|_| vec![f64::NAN; p])),
        lb: lb.to_vec(),
        ub: ub.to_vec(),
    })
}

/// Purpose: Range constraint on the disturbance inputs of an estimation problem (`disturbance_range_constraint`).
/// Rationale: Linear constraint over `[xhat; u; v; w]` selecting the last `len(lb)` inputs, laid out exactly as python's matrix.
/// Reference: Req: SRS-OPTIMAL-016, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/optimal.py, disturbance_range_constraint
pub fn disturbance_range_constraint(sys: &dyn InputOutputSystem, lb: &[f64], ub: &[f64]) -> Result<EstimationConstraint> {
    if lb.len() != ub.len() {
        return Err(Error::Value("upper and lower bound shapes must match".into()));
    }
    let nd = lb.len();
    let (n, m, p) = (sys.nstates(), sys.ninputs(), sys.noutputs());
    let len = n + m + p;
    let start = (n + m).checked_sub(nd).ok_or_else(|| Error::Value("too many disturbances".into()))?;
    Ok(EstimationConstraint::Linear {
        a: Mat::from_fn(nd, len, |i, j| if j == start + i { 1.0 } else { 0.0 }),
        lb: lb.to_vec(),
        ub: ub.to_vec(),
    })
}
