//! Differentially flat systems and trajectory generation (`FlatSystem`,
//! `flatsys`, `point_to_point`, `solve_flat_optimal`).

use std::sync::Arc;

use super::basis::BasisFamily;
use super::linflat::LinearFlatSystem;
use super::poly::PolyFamily;
use super::systraj::SystemTrajectory;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, IoOptions, IoSignals};
use crate::linalg::Mat;
use crate::nlsys::{NlDynamics, NonlinearIOSystem, Params, SysFn};
use crate::optimal::{CostFn, TrajectoryConstraint};
use crate::optimize::{MinimizeOptions, NonlinearConstraint, lstsq, minimize, null_space};
use crate::statesp::StateSpace;

/// Forward map `(x, u, params) -> zflag`.
pub type ForwardFn = Arc<dyn Fn(&[f64], &[f64], &Params) -> Vec<Vec<f64>> + Send + Sync>;
/// Reverse map `(zflag, params) -> (x, u)`.
pub type ReverseFn = Arc<dyn Fn(&[Vec<f64>], &Params) -> (Vec<f64>, Vec<f64>) + Send + Sync>;

/// Purpose: Interface of differentially flat systems (python `FlatSystem.forward` / `reverse`).
/// Rationale: A trait lets user-defined [`FlatSystem`]s and [`LinearFlatSystem`] share the trajectory generators.
/// Reference: Req: SRS-FLATSYS-FLATSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, FlatSystem
pub trait Flat: NlDynamics {
    /// Flat flag from state and input (`forward`).
    fn forward(&self, x: &[f64], u: &[f64], params: &Params) -> Result<Vec<Vec<f64>>>;
    /// State and input from the flat flag (`reverse`).
    fn reverse(&self, zflag: &[Vec<f64>], params: &Params) -> Result<(Vec<f64>, Vec<f64>)>;
}

/// Purpose: Nonlinear differentially flat system (`FlatSystem`).
/// Rationale: Wraps a [`NonlinearIOSystem`]; when no output function is given the output is the flat output `zflag[i][0]`, as in python.
/// Reference: Req: SRS-FLATSYS-FLATSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, FlatSystem
/// Reference: M. B. Milam, Real-Time Optimal Trajectory Generation for Constrained Dynamical Systems, PhD thesis, California Institute of Technology, 2003
#[derive(Clone)]
pub struct FlatSystem {
    /// Underlying nonlinear system.
    pub sys: NonlinearIOSystem,
    /// Forward map.
    pub forward_fn: ForwardFn,
    /// Reverse map.
    pub reverse_fn: ReverseFn,
}

impl std::fmt::Debug for FlatSystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlatSystem").field("sys", &self.sys).finish()
    }
}

impl FlatSystem {
    /// Create a flat system (`FlatSystem(forward, reverse, updfcn, outfcn, **kwargs)`).
    pub fn new(
        forward: ForwardFn,
        reverse: ReverseFn,
        updfcn: Option<SysFn>,
        outfcn: Option<SysFn>,
        params: Params,
        opts: &IoOptions,
    ) -> Result<Self> {
        let updfcn = updfcn.ok_or_else(|| {
            Error::NotImplemented("update function for flat system not given".into())
        })?;
        let outfcn = outfcn.unwrap_or_else(|| {
            let fwd = forward.clone();
            Arc::new(move |_t, x, u, p| fwd(x, u, p).iter().map(|z| z[0]).collect())
        });
        Ok(FlatSystem {
            sys: NonlinearIOSystem::new(Some(updfcn), Some(outfcn), params, opts)?,
            forward_fn: forward,
            reverse_fn: reverse,
        })
    }
}

impl InputOutputSystem for FlatSystem {
    fn io(&self) -> &IoSignals {
        &self.sys.io
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        &mut self.sys.io
    }
    fn class_name(&self) -> &'static str {
        "FlatSystem"
    }
}

impl NlDynamics for FlatSystem {
    fn params(&self) -> &Params {
        &self.sys.params
    }
    fn rhs(&self, t: f64, x: &[f64], u: &[f64], p: &Params) -> Result<Vec<f64>> {
        self.sys.rhs(t, x, u, p)
    }
    fn out(&self, t: f64, x: &[f64], u: &[f64], p: &Params) -> Result<Vec<f64>> {
        self.sys.out(t, x, u, p)
    }
}

impl Flat for FlatSystem {
    fn forward(&self, x: &[f64], u: &[f64], params: &Params) -> Result<Vec<Vec<f64>>> {
        Ok((self.forward_fn)(x, u, params))
    }
    fn reverse(&self, zflag: &[Vec<f64>], params: &Params) -> Result<(Vec<f64>, Vec<f64>)> {
        Ok((self.reverse_fn)(zflag, params))
    }
}

/// Purpose: Create a flat system from forward/reverse maps (`flatsys(forward, reverse, updfcn, outfcn)`).
/// Rationale: Python dispatches on argument count; Rust uses explicit optional arguments, and [`flatsys_from_ss`] for the linear case.
/// Reference: Req: SRS-FLATSYS-FLATSYS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, flatsys
pub fn flatsys(
    forward: ForwardFn,
    reverse: ReverseFn,
    updfcn: Option<SysFn>,
    outfcn: Option<SysFn>,
    params: Params,
    opts: &IoOptions,
) -> Result<FlatSystem> {
    FlatSystem::new(forward, reverse, updfcn, outfcn, params, opts)
}

/// Purpose: Flat representation of a linear system (`flatsys(StateSpace)`).
/// Rationale: Returns a [`LinearFlatSystem`] as python does.
/// Reference: Req: SRS-FLATSYS-FLATSYS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, flatsys
pub fn flatsys_from_ss(sys: &StateSpace, opts: &IoOptions) -> Result<LinearFlatSystem> {
    LinearFlatSystem::new(sys, opts)
}

/// Matrix mapping basis coefficients to the flat flag at time `t` (`_basis_flag_matrix`).
fn basis_flag_matrix(ninputs: usize, basis: &dyn BasisFamily, flag: &[Vec<f64>], t: f64) -> Result<Mat<f64>> {
    let rows: usize = flag.iter().map(Vec::len).sum();
    let cols: usize = (0..ninputs).map(|i| basis.var_ncoefs(i)).sum();
    let mut m = Mat::zeros(rows, cols);
    let (mut fo, mut co) = (0, 0);
    let var = |i: usize| basis.nvars().map(|_| i);
    for (i, f) in flag.iter().enumerate() {
        let cl = basis.var_ncoefs(i);
        for j in 0..cl {
            for k in 0..f.len() {
                m[(fo + k, co + j)] = basis.eval_deriv(j, k, t, var(i))?;
            }
        }
        fo += f.len();
        co += cl;
    }
    Ok(m)
}

fn matvec(m: &Mat<f64>, v: &[f64]) -> Vec<f64> {
    (0..m.nrows()).map(|i| (0..m.ncols()).map(|j| m[(i, j)] * v[j]).sum()).collect()
}

fn reshape(z: &[f64], ninputs: usize) -> Vec<Vec<f64>> {
    let per = z.len() / ninputs.max(1);
    (0..ninputs).map(|i| z[i * per..(i + 1) * per].to_vec()).collect()
}

/// Purpose: Keyword arguments of [`point_to_point`] / [`solve_flat_optimal`].
/// Rationale: Mirrors python's optional arguments; `basis = None` uses `PolyFamily(2 (n + m))`.
/// Reference: Req: SRS-FLATSYS-FLATSYS-003, SRS-FLATSYS-FLATSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, point_to_point
#[derive(Clone, Default)]
pub struct FlatTrajectoryOptions {
    /// Initial time when `timepts` has a single entry.
    pub initial_time: f64,
    /// Integral cost `L(x, u)`.
    pub integral_cost: Option<CostFn>,
    /// Terminal cost (only [`solve_flat_optimal`]).
    pub terminal_cost: Option<CostFn>,
    /// Basis family.
    pub basis: Option<Arc<dyn BasisFamily>>,
    /// Trajectory constraints.
    pub trajectory_constraints: Vec<TrajectoryConstraint>,
    /// Initial guess of the flat outputs (only [`solve_flat_optimal`]), one row per flat output over `timepts`.
    pub initial_guess: Option<Vec<Vec<f64>>>,
    /// Parameters (`None` → system defaults).
    pub params: Option<Params>,
    /// Minimizer settings.
    pub minimize: MinimizeOptions,
}

fn constraints_fn(
    sys: Arc<dyn Flat>,
    cons: Vec<TrajectoryConstraint>,
    mt: Vec<Mat<f64>>,
    alpha: Vec<f64>,
    n: Mat<f64>,
    params: Params,
) -> NonlinearConstraint {
    let (mut lb, mut ub) = (vec![], vec![]);
    for _ in 0..mt.len() {
        for c in &cons {
            let (l, u) = match c {
                TrajectoryConstraint::Linear { lb, ub, .. } | TrajectoryConstraint::Nonlinear { lb, ub, .. } => (lb, ub),
            };
            lb.extend_from_slice(l);
            ub.extend_from_slice(u);
        }
    }
    let ni = sys.ninputs();
    NonlinearConstraint::new(
        move |nc| {
            let nn = matvec(&n, nc);
            let coeffs: Vec<f64> = alpha.iter().zip(&nn).map(|(a, b)| a + b).collect();
            let mut v = vec![];
            for m in &mt {
                let z = reshape(&matvec(m, &coeffs), ni);
                let Ok((x, u)) = sys.reverse(&z, &params) else { return vec![f64::NAN] };
                for c in &cons {
                    match c {
                        TrajectoryConstraint::Linear { a, .. } => {
                            let xu: Vec<f64> = x.iter().chain(&u).copied().collect();
                            v.extend(matvec(a, &xu));
                        }
                        TrajectoryConstraint::Nonlinear { fun, .. } => v.extend(fun(&x, &u)),
                    }
                }
            }
            v
        },
        lb,
        ub,
    )
}

fn finish(
    sys: Arc<dyn Flat>,
    basis: Arc<dyn BasisFamily>,
    params: Params,
    alpha: &[f64],
    zflag_t0: &[Vec<f64>],
    opt: Option<(f64, bool, String)>,
) -> SystemTrajectory {
    let mut traj = SystemTrajectory::new(sys.clone(), basis.clone(), Some(params));
    if let Some((c, s, m)) = opt {
        traj.cost = Some(c);
        traj.success = Some(s);
        traj.message = Some(m);
    }
    let mut off = 0;
    for i in 0..sys.ninputs() {
        let len = basis.var_ncoefs(i);
        traj.coeffs.push(alpha[off..off + len].to_vec());
        off += len;
        traj.flaglen.push(zflag_t0[i].len());
    }
    traj
}

fn check_vec(v: &[f64], n: usize, what: &str) -> Result<Vec<f64>> {
    match v.len() {
        l if l == n => Ok(v.to_vec()),
        1 => Ok(vec![v[0]; n]),
        0 => Ok(vec![0.0; n]),
        _ => Err(Error::Value(format!("{what}: Wrong shape; expected {n} entries"))),
    }
}

/// Purpose: Point-to-point trajectory of a flat system (`point_to_point`).
/// Rationale: Least-squares fit of basis coefficients to the initial and final flat flags; with a cost or constraints the remaining null-space coordinates are optimized, as in python.
/// Constraints: The optimizer is [`crate::optimize::minimize`]; optimized trajectories agree with scipy at solver tolerance.
/// Reference: Req: SRS-FLATSYS-FLATSYS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, point_to_point
pub fn point_to_point(
    sys: Arc<dyn Flat>,
    timepts: &[f64],
    x0: &[f64],
    u0: &[f64],
    xf: &[f64],
    uf: &[f64],
    opts: &FlatTrajectoryOptions,
) -> Result<SystemTrajectory> {
    let (ns, ni) = (sys.nstates(), sys.ninputs());
    let x0 = check_vec(x0, ns, "Initial state")?;
    let u0 = check_vec(u0, ni, "Initial input")?;
    let xf = check_vec(xf, ns, "Final state")?;
    let uf = check_vec(uf, ni, "Final input")?;
    let tf = *timepts.last().ok_or_else(|| Error::Value("timepts must not be empty".into()))?;
    let t0 = if timepts.len() > 1 { timepts[0] } else { opts.initial_time };
    let basis: Arc<dyn BasisFamily> = opts.basis.clone().unwrap_or_else(|| Arc::new(PolyFamily::new(2 * (ns + ni), 1.0)));
    if basis.nvars().is_some_and(|n| n != ni) {
        return Err(Error::Value("size of basis does not match flat system size".into()));
    }
    let ncoefs: usize = (0..ni).map(|i| basis.var_ncoefs(i)).sum();
    let mut cost = opts.integral_cost.clone();
    let mut cons = opts.trajectory_constraints.clone();
    if ncoefs < 2 * (ns + ni) {
        return Err(Error::Value("basis set is too small".into()));
    } else if (cost.is_some() || !cons.is_empty()) && ncoefs == 2 * (ns + ni) {
        // python warns: minimal basis specified; optimization not possible
        cost = None;
        cons.clear();
    }
    let params = opts.params.clone().unwrap_or_else(|| sys.params().clone());
    let z0 = sys.forward(&x0, &u0, &params)?;
    let zf = sys.forward(&xf, &uf, &params)?;
    let m0 = basis_flag_matrix(ni, basis.as_ref(), &z0, t0)?;
    let mf = basis_flag_matrix(ni, basis.as_ref(), &zf, tf)?;
    let m = Mat::from_fn(m0.nrows() + mf.nrows(), m0.ncols(), |i, j| {
        if i < m0.nrows() { m0[(i, j)] } else { mf[(i - m0.nrows(), j)] }
    });
    let z: Vec<f64> = z0.concat().into_iter().chain(zf.concat()).collect();
    let (mut alpha, _rank) = lstsq(&m, &z)?;
    let mut opt_info = None;
    if cost.is_some() || !cons.is_empty() {
        if timepts.len() < 3 {
            return Err(Error::Argument(
                "There must be at least three time points if trajectory cost or constraints are specified".into(),
            ));
        }
        let n = null_space(&m)?;
        let inner = &timepts[1..timepts.len() - 1];
        let mt: Vec<Mat<f64>> = inner
            .iter()
            .map(|&t| basis_flag_matrix(ni, basis.as_ref(), &z0, t))
            .collect::<Result<_>>()?;
        let (s2, a2, n2, mt2, p2) = (sys.clone(), alpha.clone(), n.clone(), mt.clone(), params.clone());
        let tp = timepts.to_vec();
        let cost2 = cost.clone();
        let traj_cost = move |nc: &[f64]| -> f64 {
            let nn = matvec(&n2, nc);
            let coeffs: Vec<f64> = a2.iter().zip(&nn).map(|(a, b)| a + b).collect();
            match &cost2 {
                None => coeffs.iter().map(|c| c * c).sum(),
                Some(cf) => {
                    let mut total = 0.0;
                    for (i, mtt) in mt2.iter().enumerate() {
                        let zz = reshape(&matvec(mtt, &coeffs), ni);
                        let Ok((x, u)) = s2.reverse(&zz, &p2) else { return f64::NAN };
                        total += cf(&x, &u) * (tp[i + 1] - tp[i]);
                    }
                    total
                }
            }
        };
        let mc = if cons.is_empty() {
            vec![]
        } else {
            vec![constraints_fn(sys.clone(), cons, mt, alpha.clone(), n.clone(), params.clone())]
        };
        let res = minimize(&traj_cost, &vec![0.0; m.ncols() - m.nrows().min(m.ncols())].into_iter().take(n.ncols()).collect::<Vec<_>>(), &mc, &opts.minimize);
        let delta = matvec(&n, &res.x);
        for (a, d) in alpha.iter_mut().zip(delta) {
            *a += d;
        }
        opt_info = Some((res.fun, res.success, res.message));
    }
    Ok(finish(sys, basis, params, &alpha, &z0, opt_info))
}

/// Purpose: Optimal trajectory of a flat system from an initial point (`solve_flat_optimal`, alias `solve_flat_ocp`).
/// Rationale: Fixes the initial flat flag by least squares and optimizes the null-space coordinates for the integral and terminal costs, as python does.
/// Reference: Req: SRS-FLATSYS-FLATSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/flatsys/flatsys.py, solve_flat_optimal
pub fn solve_flat_optimal(
    sys: Arc<dyn Flat>,
    timepts: &[f64],
    x0: &[f64],
    u0: &[f64],
    opts: &FlatTrajectoryOptions,
) -> Result<SystemTrajectory> {
    let (ns, ni) = (sys.nstates(), sys.ninputs());
    let x0 = check_vec(x0, ns, "Initial state")?;
    let u0 = check_vec(u0, ni, "Initial input")?;
    if timepts.is_empty() {
        return Err(Error::Value("timepts must not be empty".into()));
    }
    let t0 = if timepts.len() > 1 { timepts[0] } else { 0.0 };
    if opts.integral_cost.is_none() && opts.terminal_cost.is_none() {
        return Err(Error::Type("need trajectory and/or terminal cost required".into()));
    }
    let basis: Arc<dyn BasisFamily> = opts.basis.clone().unwrap_or_else(|| Arc::new(PolyFamily::new(2 * (ns + ni), 1.0)));
    if basis.nvars().is_some_and(|n| n != ni) {
        return Err(Error::Value("size of basis does not match flat system size".into()));
    }
    let ncoefs: usize = (0..ni).map(|i| basis.var_ncoefs(i)).sum();
    if ncoefs <= ns + ni {
        return Err(Error::Value("basis set is too small".into()));
    }
    let params = opts.params.clone().unwrap_or_else(|| sys.params().clone());
    let z0 = sys.forward(&x0, &u0, &params)?;
    let m0 = basis_flag_matrix(ni, basis.as_ref(), &z0, t0)?;
    let (mut alpha, _) = lstsq(&m0, &z0.concat())?;
    let mt: Vec<Mat<f64>> = timepts
        .iter()
        .map(|&t| basis_flag_matrix(ni, basis.as_ref(), &z0, t))
        .collect::<Result<_>>()?;
    let n = null_space(&m0)?;
    let (s2, a2, n2, mt2, p2, tp) = (sys.clone(), alpha.clone(), n.clone(), mt.clone(), params.clone(), timepts.to_vec());
    let (ic, tc) = (opts.integral_cost.clone(), opts.terminal_cost.clone());
    let traj_cost = move |nc: &[f64]| -> f64 {
        let nn = matvec(&n2, nc);
        let coeffs: Vec<f64> = a2.iter().zip(&nn).map(|(a, b)| a + b).collect();
        let mut total = 0.0;
        if let Some(cf) = &ic {
            for i in 0..tp.len() - 1 {
                let zz = reshape(&matvec(&mt2[i], &coeffs), ni);
                let Ok((x, u)) = s2.reverse(&zz, &p2) else { return f64::NAN };
                total += cf(&x, &u) * (tp[i + 1] - tp[i]);
            }
        }
        if let Some(cf) = &tc {
            let zz = reshape(&matvec(&mt2[tp.len() - 1], &coeffs), ni);
            let Ok((x, u)) = s2.reverse(&zz, &p2) else { return f64::NAN };
            total += cf(&x, &u);
        }
        total
    };
    let mc = if opts.trajectory_constraints.is_empty() {
        vec![]
    } else {
        vec![constraints_fn(sys.clone(), opts.trajectory_constraints.clone(), mt, alpha.clone(), n.clone(), params.clone())]
    };
    let initial: Vec<f64> = match &opts.initial_guess {
        None => vec![1.0; n.ncols()],
        Some(guess) => {
            let mut coefs = vec![];
            for i in 0..ni {
                let nc = basis.var_ncoefs(i);
                let var = basis.nvars().map(|_| i);
                let mut mz = Mat::zeros(timepts.len(), nc);
                for (k, &t) in timepts.iter().enumerate() {
                    for j in 0..nc {
                        mz[(k, j)] = basis.eval_deriv(j, 0, t, var)?;
                    }
                }
                let row = guess.get(i).ok_or_else(|| Error::Value("initial guess has too few rows".into()))?;
                coefs.extend(lstsq(&mz, row)?.0);
            }
            lstsq(&n, &coefs)?.0
        }
    };
    let res = minimize(&traj_cost, &initial, &mc, &opts.minimize);
    let delta = matvec(&n, &res.x);
    for (a, d) in alpha.iter_mut().zip(delta) {
        *a += d;
    }
    Ok(finish(sys, basis, params, &alpha, &z0, Some((res.fun, res.success, res.message))))
}

/// Alias of [`solve_flat_optimal`] (`solve_flat_ocp`).
pub fn solve_flat_ocp(
    sys: Arc<dyn Flat>,
    timepts: &[f64],
    x0: &[f64],
    u0: &[f64],
    opts: &FlatTrajectoryOptions,
) -> Result<SystemTrajectory> {
    solve_flat_optimal(sys, timepts, x0, u0, opts)
}
