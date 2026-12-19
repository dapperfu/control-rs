//! Phase plane plots (port of `control/phaseplot.py`).
//!
//! Systems are supplied through the [`PhasePlaneSystem`] trait, implemented
//! here for closures ([`FnSystem`]) and planar [`StateSpace`] systems; the
//! `nlsys` module implements it for `NonlinearIOSystem`.

use faer::Mat;

use crate::config;
use crate::ctrlplot::{Arrow, Axes, ControlPlot, Figure, Line, add_arrows_to_line2d, get_color, update_plot_title};
use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::linspace;
use crate::ode::{SolveIvpOptions, solve_ivp};
use crate::statesp::StateSpace;

/// Purpose: Hook through which phase plane functions evaluate a planar vector field.
/// Rationale: python accepts a `NonlinearIOSystem` or a callable; a trait lets closures, `StateSpace` and nonlinear systems share one code path.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, _create_system
pub trait PhasePlaneSystem {
    /// State derivative `dx/dt = f(t, x)` with zero input.
    fn rhs(&self, t: f64, x: &[f64]) -> Vec<f64>;
    /// Number of states (must be 2 for phase plane plots).
    fn nstates(&self) -> usize {
        2
    }
    /// System name (used in the title).
    fn name(&self) -> String {
        "_callable".into()
    }
    /// State labels (used for axis labels).
    fn state_labels(&self) -> Vec<String> {
        vec!["x[0]".into(), "x[1]".into()]
    }
}

/// Purpose: Planar vector field given by a closure `f(t, x, params)` (python callable `sys(t, x, *args)`).
/// Rationale: Parameters are stored alongside the closure as python stores `params['args']`.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, _create_system
pub struct FnSystem<F: Fn(f64, &[f64], &[f64]) -> Vec<f64>> {
    /// Vector field.
    pub f: F,
    /// Extra arguments passed to `f`.
    pub params: Vec<f64>,
}

impl<F: Fn(f64, &[f64], &[f64]) -> Vec<f64>> FnSystem<F> {
    /// Wrap a closure with parameters.
    pub fn new(f: F, params: Vec<f64>) -> Self {
        FnSystem { f, params }
    }
}

impl<F: Fn(f64, &[f64], &[f64]) -> Vec<f64>> PhasePlaneSystem for FnSystem<F> {
    fn rhs(&self, t: f64, x: &[f64]) -> Vec<f64> {
        (self.f)(t, x, &self.params)
    }
}

impl PhasePlaneSystem for StateSpace {
    fn rhs(&self, _t: f64, x: &[f64]) -> Vec<f64> {
        (0..self.a.nrows()).map(|i| (0..self.a.ncols()).map(|j| self.a[(i, j)] * x[j]).sum()).collect()
    }
    fn nstates(&self) -> usize {
        self.a.nrows()
    }
    fn name(&self) -> String {
        InputOutputSystem::name(self).to_string()
    }
    fn state_labels(&self) -> Vec<String> {
        InputOutputSystem::state_labels(self).to_vec()
    }
}

/// Time-reversed system used for backward trajectories.
struct Reversed<'a>(&'a dyn PhasePlaneSystem);

impl PhasePlaneSystem for Reversed<'_> {
    fn rhs(&self, t: f64, x: &[f64]) -> Vec<f64> {
        self.0.rhs(t, x).into_iter().map(|v| -v).collect()
    }
}

fn check_planar(sys: &dyn PhasePlaneSystem) -> Result<()> {
    if sys.nstates() != 2 {
        return Err(Error::Value("system must be planar".into()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Grids

/// Purpose: Points on the edge of a box (`phaseplot.boxgrid`).
/// Rationale: Same ordering as python (lower, right, upper, left edge).
/// Reference: Req: SRS-PHASEPLOT-001, SRS-PHASEPLOT-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, boxgrid
pub fn boxgrid(xvals: &[f64], yvals: &[f64]) -> Vec<[f64; 2]> {
    let (nx, ny) = (xvals.len(), yvals.len());
    if nx == 0 || ny == 0 {
        return vec![];
    }
    let mut p = vec![];
    p.extend(xvals[..nx - 1].iter().map(|&x| [x, yvals[0]]));
    p.extend(yvals[..ny - 1].iter().map(|&y| [xvals[nx - 1], y]));
    p.extend(xvals[1..].iter().rev().map(|&x| [x, yvals[ny - 1]]));
    p.extend(yvals[1..].iter().rev().map(|&y| [xvals[0], y]));
    p
}

/// Purpose: Points on a rectangular mesh (`phaseplot.meshgrid`), x varying fastest.
/// Rationale: Same ordering as `np.meshgrid` flattened row-major.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, meshgrid
pub fn meshgrid(xvals: &[f64], yvals: &[f64]) -> Vec<[f64; 2]> {
    yvals.iter().flat_map(|&y| xvals.iter().map(move |&x| [x, y])).collect()
}

/// Purpose: Points on circles around centres (`phaseplot.circlegrid`).
/// Rationale: Same angle sequence as python (`linspace(0, 2 pi, num, endpoint=False)`).
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, circlegrid
pub fn circlegrid(centers: &[[f64; 2]], radius: f64, num: usize) -> Vec<[f64; 2]> {
    let mut g = vec![];
    for c in centers {
        for k in 0..num {
            let th = 2.0 * std::f64::consts::PI * k as f64 / num as f64;
            g.push([c[0] + radius * th.cos(), c[1] + radius * th.sin()]);
        }
    }
    g
}

/// Purpose: Generate list of points on edge of box (legacy `box_grid`).
/// Rationale: Deprecated python wrapper around [`boxgrid`] taking `(min, max, num)` triples.
/// Reference: Req: SRS-PHASEPLOT-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, box_grid
#[deprecated(note = "use phaseplot::boxgrid")]
pub fn box_grid(xlimp: (f64, f64, usize), ylimp: (f64, f64, usize)) -> Vec<[f64; 2]> {
    boxgrid(&linspace(xlimp.0, xlimp.1, xlimp.2), &linspace(ylimp.0, ylimp.1, ylimp.2))
}

/// Point data: a bounding box `[xmin, xmax, ymin, ymax]` or explicit points.
#[derive(Debug, Clone, PartialEq)]
pub enum PointData {
    /// Bounding box.
    Box([f64; 4]),
    /// Explicit points.
    Points(Vec<[f64; 2]>),
}

impl Default for PointData {
    fn default() -> Self {
        PointData::Box([-1.0, 1.0, -1.0, 1.0])
    }
}

/// Grid type for generating initial conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseGridType {
    /// Points on the box boundary.
    BoxGrid,
    /// Rectangular mesh.
    MeshGrid,
    /// Circles.
    CircleGrid,
}

/// Simulation time specification (python `timedata`).
#[derive(Debug, Clone, PartialEq)]
pub enum TimeData {
    /// `linspace(0, tf)` (50 points).
    Final(f64),
    /// Explicit time points.
    Points(Vec<f64>),
    /// Time points per initial condition.
    PerPoint(Vec<Vec<f64>>),
}

fn make_timepts(t: Option<&TimeData>, i: usize) -> Vec<f64> {
    match t {
        None => linspace(0.0, 1.0, 50),
        Some(TimeData::Final(tf)) => linspace(0.0, *tf, 50),
        Some(TimeData::Points(p)) => p.clone(),
        Some(TimeData::PerPoint(p)) => p.get(i).cloned().unwrap_or_default(),
    }
}

/// Generate points (`_make_points`); returns points and the grid spec used.
fn make_points(pd: &PointData, gridspec: Option<&[f64]>, gridtype: Option<PhaseGridType>) -> Result<(Vec<[f64; 2]>, Option<Vec<f64>>)> {
    if let (PointData::Points(p), None) = (pd, gridtype) {
        return Ok((p.clone(), None));
    }
    let parse = |def: Vec<f64>| -> Result<Vec<f64>> {
        match gridspec {
            None => Ok(def),
            Some(g) if g.len() == def.len() => Ok(g.to_vec()),
            _ => Err(Error::Value("invalid grid specification".into())),
        }
    };
    let bx = |pd: &PointData| -> Result<[f64; 4]> {
        match pd {
            PointData::Box(b) => Ok(*b),
            PointData::Points(_) => Err(Error::Value("grid requires a bounding box".into())),
        }
    };
    match gridtype.unwrap_or(PhaseGridType::BoxGrid) {
        PhaseGridType::BoxGrid => {
            let g = parse(vec![6.0, 4.0])?;
            let b = bx(pd)?;
            Ok((boxgrid(&linspace(b[0], b[1], g[0] as usize), &linspace(b[2], b[3], g[1] as usize)), Some(g)))
        }
        PhaseGridType::MeshGrid => {
            let g = parse(vec![9.0, 6.0])?;
            let b = bx(pd)?;
            Ok((meshgrid(&linspace(b[0], b[1], g[0] as usize), &linspace(b[2], b[3], g[1] as usize)), Some(g)))
        }
        PhaseGridType::CircleGrid => {
            let g = parse(vec![0.5, 10.0])?;
            let pts = match pd {
                PointData::Points(p) => circlegrid(p, g[0], g[1] as usize),
                // python uses the x-range midpoint for both coordinates
                PointData::Box(b) => {
                    let c = (b[0] + b[1]) / 2.0;
                    circlegrid(&[[c, c]], g[0], g[1] as usize)
                }
            };
            Ok((pts, Some(g)))
        }
    }
}

/// Update axis limits from point data (`_set_axis_limits`); returns `(xlim, ylim, maxlim)`.
fn set_axis_limits(ax: &mut Axes, pd: &PointData) -> ((f64, f64), (f64, f64), f64) {
    let (mut xl, mut yl) = if ax.lines.is_empty() {
        ((f64::INFINITY, f64::NEG_INFINITY), (f64::INFINITY, f64::NEG_INFINITY))
    } else {
        let l = ax.limits();
        ((l.0, l.1), (l.2, l.3))
    };
    let upd = |cur: (f64, f64), lo: f64, hi: f64| (cur.0.min(lo), cur.1.max(hi));
    match pd {
        PointData::Box(b) => {
            xl = upd(xl, b[0], b[1]);
            yl = upd(yl, b[2], b[3]);
        }
        PointData::Points(p) => {
            let xs = p.iter().map(|q| q[0]);
            let ys = p.iter().map(|q| q[1]);
            xl = upd(xl, xs.clone().fold(f64::INFINITY, f64::min), xs.fold(f64::NEG_INFINITY, f64::max));
            yl = upd(yl, ys.clone().fold(f64::INFINITY, f64::min), ys.fold(f64::NEG_INFINITY, f64::max));
        }
    }
    let maxlim = (xl.1 - xl.0).max(yl.1 - yl.0);
    ax.xlim = Some(xl);
    ax.ylim = Some(yl);
    (xl, yl, maxlim)
}

/// Arrow placement (python `arrows` keyword).
#[derive(Debug, Clone, PartialEq)]
pub enum Arrows {
    /// Number of evenly spaced arrows.
    Count(usize),
    /// Arrow positions as fractions of arc length.
    Positions(Vec<f64>),
}

fn arrow_positions(arrows: Option<&Arrows>) -> Vec<f64> {
    let a = arrows.cloned().unwrap_or_else(|| Arrows::Count(config::get_f64("phaseplot.arrows").unwrap_or(2.0) as usize));
    match a {
        Arrows::Count(0) => vec![],
        Arrows::Count(n) => (0..n).map(|k| 0.5 / n as f64 + k as f64 / n as f64).collect(),
        Arrows::Positions(mut p) => {
            p.sort_by(f64::total_cmp);
            p
        }
    }
}

/// Integration direction for streamlines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Forward in time.
    Forward,
    /// Backward in time.
    Reverse,
    /// Both directions.
    Both,
}

fn simulate(sys: &dyn PhasePlaneSystem, t: &[f64], x0: &[f64]) -> Result<Vec<Vec<f64>>> {
    if t.is_empty() {
        return Ok(vec![vec![]; 2]);
    }
    let o = SolveIvpOptions { t_eval: Some(t.to_vec()), ..Default::default() };
    let r = solve_ivp(|tt, x| sys.rhs(tt, x), (t[0], t[t.len() - 1]), x0, &o)?;
    Ok(r.y)
}

/// Trajectory through `x0`, clipped to the window (`_create_trajectory`).
fn create_trajectory(
    sys: &dyn PhasePlaneSystem,
    t: &[f64],
    x0: &[f64],
    dir: Direction,
    xlim: (f64, f64),
    ylim: (f64, f64),
) -> Result<Vec<Vec<f64>>> {
    let rev = Reversed(sys);
    let traj: Vec<Vec<f64>> = match dir {
        Direction::Forward => simulate(sys, t, x0)?,
        Direction::Reverse => simulate(&rev, t, x0)?.into_iter().map(|r| r.into_iter().rev().collect()).collect(),
        Direction::Both => {
            let f = simulate(sys, t, x0)?;
            let r = simulate(&rev, t, x0)?;
            (0..2)
                .map(|i| {
                    // revresp.states[:, :1:-1] (indices n-1 down to 2)
                    let mut v: Vec<f64> = r[i].iter().skip(2).rev().copied().collect();
                    v.extend(&f[i]);
                    v
                })
                .collect()
        }
    };
    let n = traj[0].len();
    let inr: Vec<bool> = (0..n)
        .map(|k| traj[0][k] >= xlim.0 && traj[0][k] <= xlim.1 && traj[1][k] >= ylim.0 && traj[1][k] <= ylim.1)
        .collect();
    let mut keep = inr.clone();
    for k in 0..n.saturating_sub(1) {
        keep[k] = inr[k] || inr[k + 1];
    }
    let keep1 = keep.clone();
    for k in 1..n {
        keep[k] = keep1[k] || keep1[k - 1];
    }
    Ok(traj.iter().map(|row| row.iter().zip(&keep).filter(|(_, k)| **k).map(|(v, _)| *v).collect()).collect())
}

/// Equilibrium search near `x0` by damped Newton iteration with forward-difference Jacobian.
fn find_equilibrium(sys: &dyn PhasePlaneSystem, x0: &[f64]) -> Option<Vec<f64>> {
    let n = x0.len();
    let mut x = x0.to_vec();
    let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
    let mut f = sys.rhs(0.0, &x);
    for _ in 0..200 {
        if !f.iter().all(|v| v.is_finite()) {
            return None;
        }
        let eps = f64::EPSILON.sqrt();
        let j = Mat::<f64>::from_fn(n, n, |r, c| {
            let h = eps * x[c].abs().max(1.0);
            let mut xp = x.clone();
            xp[c] += h;
            (sys.rhs(0.0, &xp)[r] - f[r]) / h
        });
        let rhs = Mat::<f64>::from_fn(n, 1, |r, _| -f[r]);
        let dx = crate::linalg::solve(j.as_ref(), rhs.as_ref()).ok()?;
        let dx: Vec<f64> = (0..n).map(|r| dx[(r, 0)]).collect();
        let mut lam = 1.0;
        let f0 = norm(&f);
        loop {
            let xn: Vec<f64> = x.iter().zip(&dx).map(|(a, b)| a + lam * b).collect();
            let fn_ = sys.rhs(0.0, &xn);
            if norm(&fn_) < f0 || lam < 1e-4 {
                let step = norm(&dx) * lam;
                x = xn;
                f = fn_;
                if step <= 1.49012e-8 * (norm(&x) + 1.49012e-8) {
                    return if norm(&f) < 1e-6 { Some(x) } else { None };
                }
                break;
            }
            lam /= 2.0;
        }
    }
    None
}

/// Find distinct equilibrium points from a set of starting points (`_find_equilpts`).
fn find_equilpts(sys: &dyn PhasePlaneSystem, points: &[[f64; 2]]) -> Vec<Vec<f64>> {
    let mut eq: Vec<Vec<f64>> = vec![];
    for p in points {
        if let Some(x) = find_equilibrium(sys, p) {
            let seen = eq.iter().any(|e| e.iter().zip(&x).all(|(a, b)| (a - b).abs() <= 1e-8 + 1e-5 * b.abs()));
            if !seen {
                eq.push(x);
            }
        }
    }
    eq
}

// ---------------------------------------------------------------------------
// Plot elements

/// Purpose: Options shared by the phase plane element functions.
/// Rationale: Typed form of the python keyword arguments of `vectorfield`, `streamlines`, `equilpoints`, `separatrices`.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, streamlines
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ElementOptions {
    /// Grid specification.
    pub gridspec: Option<Vec<f64>>,
    /// Grid type.
    pub gridtype: Option<PhaseGridType>,
    /// Time data.
    pub timedata: Option<TimeData>,
    /// Streamline direction.
    pub dir: Option<Direction>,
    /// Line colour (separatrices: used for both subspaces).
    pub color: Option<String>,
    /// Separatrix colours `(stable, unstable)`.
    pub separatrix_colors: Option<(String, String)>,
    /// Arrow placement.
    pub arrows: Option<Arrows>,
}

/// Purpose: Plot a vector field in the phase plane (`phaseplot.vectorfield`).
/// Rationale: Returns the quiver data `[x, y, dx, dy]` and draws each vector as an arrow.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, vectorfield
pub fn vectorfield(sys: &dyn PhasePlaneSystem, pointdata: &PointData, ax: &mut Axes, o: &ElementOptions) -> Result<Vec<[f64; 4]>> {
    check_planar(sys)?;
    let (points, _) = make_points(pointdata, o.gridspec.as_deref(), Some(PhaseGridType::MeshGrid))?;
    let (xl, yl, _) = set_axis_limits(ax, pointdata);
    let color = get_color(o.color.as_deref(), None, Some(ax));
    let vf: Vec<[f64; 4]> = points
        .iter()
        .map(|p| {
            let d = sys.rhs(0.0, p);
            [p[0], p[1], d[0], d[1]]
        })
        .collect();
    // matplotlib autoscale: longest arrow ~ one grid cell
    let vmax = vf.iter().map(|v| v[2].hypot(v[3])).fold(0.0, f64::max);
    let n = (points.len() as f64).sqrt().max(1.0);
    let s = if vmax > 0.0 { ((xl.1 - xl.0).max(yl.1 - yl.0) / n) / vmax } else { 0.0 };
    for v in &vf {
        ax.arrows.push(Arrow { tail: (v[0], v[1]), head: (v[0] + s * v[2], v[1] + s * v[3]), color: color.clone() });
    }
    Ok(vf)
}

/// Purpose: Gridded vector field data for a stream plot (`phaseplot.streamplot`).
/// Rationale: matplotlib's streamplot integrator is a rendering detail; the field, magnitudes and grid are returned and drawn as a normalised quiver.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, streamplot
#[derive(Debug, Clone, PartialEq)]
pub struct StreamplotData {
    /// x grid `[ny][nx]`.
    pub xs: Vec<Vec<f64>>,
    /// y grid `[ny][nx]`.
    pub ys: Vec<Vec<f64>>,
    /// x components.
    pub us: Vec<Vec<f64>>,
    /// y components.
    pub vs: Vec<Vec<f64>>,
    /// Vector magnitudes.
    pub magnitudes: Vec<Vec<f64>>,
}

/// Purpose: Compute stream plot data (`phaseplot.streamplot`).
/// Rationale: See [`StreamplotData`].
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, streamplot
pub fn streamplot(sys: &dyn PhasePlaneSystem, pointdata: &PointData, ax: &mut Axes, o: &ElementOptions) -> Result<StreamplotData> {
    check_planar(sys)?;
    let (points, gs) = make_points(pointdata, o.gridspec.as_deref(), Some(PhaseGridType::MeshGrid))?;
    let gs = gs.unwrap_or_else(|| vec![9.0, 6.0]);
    let (nx, ny) = (gs[0] as usize, gs[1] as usize);
    let (xl, yl, _) = set_axis_limits(ax, pointdata);
    let color = get_color(o.color.as_deref(), None, Some(ax));
    let grid = |f: &dyn Fn(usize) -> f64| -> Vec<Vec<f64>> { (0..ny).map(|r| (0..nx).map(|c| f(r * nx + c)).collect()).collect() };
    let d: Vec<Vec<f64>> = points.iter().map(|p| sys.rhs(0.0, p)).collect();
    let data = StreamplotData {
        xs: grid(&|k| points[k][0]),
        ys: grid(&|k| points[k][1]),
        us: grid(&|k| d[k][0]),
        vs: grid(&|k| d[k][1]),
        magnitudes: grid(&|k| d[k][0].hypot(d[k][1])),
    };
    let cell = ((xl.1 - xl.0) / nx.max(1) as f64).min((yl.1 - yl.0) / ny.max(1) as f64) * 0.8;
    for (k, p) in points.iter().enumerate() {
        let m = d[k][0].hypot(d[k][1]);
        if m > 0.0 && m.is_finite() {
            ax.arrows.push(Arrow {
                tail: (p[0], p[1]),
                head: (p[0] + cell * d[k][0] / m, p[1] + cell * d[k][1] / m),
                color: color.clone(),
            });
        }
    }
    Ok(data)
}

/// Purpose: Plot stream lines in the phase plane (`phaseplot.streamlines`).
/// Rationale: Simulates from each grid point (forward/reverse/both) with the scipy-compatible RK45 integrator and clips to the window; returns the indices of the lines added to `ax`.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, streamlines
pub fn streamlines(sys: &dyn PhasePlaneSystem, pointdata: &PointData, ax: &mut Axes, o: &ElementOptions) -> Result<Vec<usize>> {
    check_planar(sys)?;
    let arrow_pos = arrow_positions(o.arrows.as_ref());
    let (points, _) = make_points(pointdata, o.gridspec.as_deref(), o.gridtype)?;
    let dir = o.dir.unwrap_or(if o.gridtype == Some(PhaseGridType::MeshGrid) { Direction::Both } else { Direction::Forward });
    let (xl, yl, _) = set_axis_limits(ax, pointdata);
    let color = get_color(o.color.as_deref(), None, Some(ax));
    let timedata = o.timedata.clone().or(Some(TimeData::Final(1.0)));
    let mut out = vec![];
    for (i, x0) in points.iter().enumerate() {
        let t = make_timepts(timedata.as_ref(), i);
        let traj = create_trajectory(sys, &t, x0, dir, xl, yl)?;
        if traj[0].len() > 1 {
            let k = ax.plot(Line::new(traj[0].clone(), traj[1].clone(), "_nolegend_", &color));
            add_arrows_to_line2d(ax, k, &arrow_pos, 1)?;
            out.push(k);
        }
    }
    Ok(out)
}

/// Purpose: Plot equilibrium points in the phase plane (`phaseplot.equilpoints`).
/// Rationale: Equilibria are searched from a 5x5 mesh (default) and drawn as black circles.
/// Assumptions: scipy `root(method='hybr')` is replaced by damped Newton; the same equilibria are found except for starting points near basin boundaries.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, equilpoints
pub fn equilpoints(sys: &dyn PhasePlaneSystem, pointdata: &PointData, ax: &mut Axes, o: &ElementOptions) -> Result<Vec<usize>> {
    check_planar(sys)?;
    set_axis_limits(ax, pointdata);
    let gs = o.gridspec.clone().unwrap_or_else(|| vec![5.0, 5.0]);
    let (points, _) = make_points(pointdata, Some(&gs), Some(PhaseGridType::MeshGrid))?;
    let color = o.color.clone().unwrap_or_else(|| "black".into());
    let mut out = vec![];
    for xeq in find_equilpts(sys, &points) {
        let mut l = Line::new(vec![xeq[0]], vec![xeq[1]], "_nolegend_", &color);
        l.marker = "o".into();
        l.linestyle = String::new();
        out.push(ax.plot(l));
    }
    Ok(out)
}

/// Equilibrium points of a planar system found from a mesh of starting points.
pub fn find_equilibria(sys: &dyn PhasePlaneSystem, pointdata: &PointData, gridspec: Option<&[f64]>) -> Result<Vec<Vec<f64>>> {
    let gs = gridspec.map(<[f64]>::to_vec).unwrap_or_else(|| vec![5.0, 5.0]);
    let (points, _) = make_points(pointdata, Some(&gs), Some(PhaseGridType::MeshGrid))?;
    Ok(find_equilpts(sys, &points))
}

/// Purpose: Plot separatrices in the phase plane (`phaseplot.separatrices`).
/// Rationale: Flows backward along stable and forward along unstable eigenvectors of the forward-difference linearization at each saddle/node.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, separatrices
pub fn separatrices(sys: &dyn PhasePlaneSystem, pointdata: &PointData, ax: &mut Axes, o: &ElementOptions) -> Result<Vec<usize>> {
    check_planar(sys)?;
    let arrow_pos = arrow_positions(o.arrows.as_ref());
    let gs = o.gridspec.clone().unwrap_or_else(|| vec![5.0, 5.0]);
    let (points, _) = make_points(pointdata, Some(&gs), Some(PhaseGridType::MeshGrid))?;
    let eqs = find_equilpts(sys, &points);
    let radius = config::get_f64("phaseplot.separatrices_radius").unwrap_or(0.1);
    let (xl, yl, maxlim) = set_axis_limits(ax, pointdata);
    let (sc, uc) = match (&o.separatrix_colors, &o.color) {
        (Some((s, u)), _) => (s.clone(), u.clone()),
        (None, Some(c)) => (c.clone(), c.clone()),
        (None, None) => ("red".to_string(), "blue".to_string()),
    };
    let mut out = vec![];
    for (i, xeq) in eqs.iter().enumerate() {
        let eps = 1e-6;
        let f0 = sys.rhs(0.0, xeq);
        let a = Mat::<f64>::from_fn(2, 2, |r, c| {
            let mut xp = xeq.clone();
            xp[c] += eps;
            (sys.rhs(0.0, &xp)[r] - f0[r]) / eps
        });
        let e = a.eigen().map_err(|e| Error::LinAlg(format!("{e:?}")))?;
        let evals: Vec<_> = (0..2).map(|k| e.S().column_vector()[k]).collect();
        if evals.iter().any(|z| z.im != 0.0) {
            continue;
        }
        for j in 0..2 {
            let re = evals[j].re;
            if re == 0.0 {
                continue;
            }
            let t = match &o.timedata {
                Some(td) => make_timepts(Some(td), i),
                None => linspace(0.0, (maxlim / radius).ln() / re.abs(), 50),
            };
            let mut dir = [e.U()[(0, j)].re, e.U()[(1, j)].re];
            let nrm = dir[0].hypot(dir[1]);
            if nrm > 0.0 {
                dir = [dir[0] / nrm, dir[1] / nrm];
            }
            for s in [-radius, radius] {
                let x0 = [xeq[0] + dir[0] * s, xeq[1] + dir[1] * s];
                let (d, color, ls) = if re < 0.0 { (Direction::Reverse, &sc, "--") } else { (Direction::Forward, &uc, "-") };
                let traj = create_trajectory(sys, &t, &x0, d, xl, yl)?;
                if traj[0].len() > 1 {
                    let mut l = Line::new(traj[0].clone(), traj[1].clone(), "_nolegend_", color);
                    l.linestyle = ls.into();
                    let k = ax.plot(l);
                    add_arrows_to_line2d(ax, k, &arrow_pos, 1)?;
                    out.push(k);
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// phase_plane_plot

/// Purpose: Keyword arguments of [`phase_plane_plot`].
/// Rationale: Defaults equal the python signature.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, phase_plane_plot
#[derive(Debug, Clone, PartialEq)]
pub struct PhasePlaneOptions {
    /// Bounding box or points.
    pub pointdata: PointData,
    /// Time data for streamlines.
    pub timedata: Option<TimeData>,
    /// Grid type.
    pub gridtype: Option<PhaseGridType>,
    /// Grid specification.
    pub gridspec: Option<Vec<f64>>,
    /// Plot streamlines.
    pub plot_streamlines: Option<bool>,
    /// Plot vector field.
    pub plot_vectorfield: Option<bool>,
    /// Plot stream plot (default when nothing else selected).
    pub plot_streamplot: Option<bool>,
    /// Plot equilibrium points.
    pub plot_equilpoints: bool,
    /// Plot separatrices.
    pub plot_separatrices: bool,
    /// Existing figure (1x1).
    pub ax: Option<Figure>,
    /// Suppress integration warnings.
    pub suppress_warnings: bool,
    /// Title (None = "Phase portrait for <name>").
    pub title: Option<String>,
    /// Arrow placement (streamline keyword).
    pub arrows: Option<Arrows>,
    /// Streamline direction (streamline keyword).
    pub dir: Option<Direction>,
    /// Colour.
    pub color: Option<String>,
}

impl Default for PhasePlaneOptions {
    fn default() -> Self {
        PhasePlaneOptions {
            pointdata: PointData::default(),
            timedata: None,
            gridtype: None,
            gridspec: None,
            plot_streamlines: None,
            plot_vectorfield: None,
            plot_streamplot: None,
            plot_equilpoints: true,
            plot_separatrices: true,
            ax: None,
            suppress_warnings: false,
            title: None,
            arrows: None,
            dir: None,
            color: None,
        }
    }
}

/// Purpose: Result of [`phase_plane_plot`] (python `ControlPlot` whose `lines` is `[streamlines+separatrices, quiver, equilpoints, streamplot]`).
/// Rationale: Each element keeps its own typed data.
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, phase_plane_plot
#[derive(Debug, Clone, PartialEq)]
pub struct PhasePlanePlot {
    /// The plot (`cplt.lines[0][0]` lists all line indices).
    pub cplt: ControlPlot,
    /// Streamline and separatrix line indices (`out[0]`).
    pub lines: Vec<usize>,
    /// Vector field data (`out[1]`).
    pub vectorfield: Option<Vec<[f64; 4]>>,
    /// Equilibrium point line indices (`out[2]`).
    pub equilpoints: Vec<usize>,
    /// Stream plot data (`out[3]`).
    pub streamplot: Option<StreamplotData>,
}

/// Purpose: Plot phase plane diagram.
/// Rationale: Same element selection logic as python (streamplot by default; streamline keywords imply streamlines).
/// Reference: Req: SRS-PHASEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, phase_plane_plot
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
pub fn phase_plane_plot(sys: &dyn PhasePlaneSystem, o: &PhasePlaneOptions) -> Result<PhasePlanePlot> {
    check_planar(sys)?;
    let mut plot_streamlines = o.plot_streamlines;
    let mut plot_streamplot = o.plot_streamplot;
    if plot_streamlines.is_none() {
        if o.arrows.is_some() || o.dir.is_some() {
            plot_streamlines = Some(true);
        }
        if !matches!(o.gridtype, None | Some(PhaseGridType::MeshGrid)) {
            plot_streamlines = Some(true);
        }
    }
    if plot_streamlines.is_none() && o.plot_vectorfield.is_none() && plot_streamplot.is_none() {
        plot_streamplot = Some(true);
    }
    let (sl, vf, sp) = (plot_streamlines == Some(true), o.plot_vectorfield == Some(true), plot_streamplot == Some(true));
    let mut gridspec = o.gridspec.clone();
    if sp && !sl && !vf {
        gridspec = gridspec.or(Some(vec![25.0, 25.0]));
    }
    let user_ax = o.ax.is_some();
    let mut fig = crate::ctrlplot::process_ax_keyword(o.ax.clone(), (1, 1))?;
    let ax = fig.ax_mut(0, 0)?;
    let mut res_lines = vec![];
    let mut res_vf = None;
    let mut res_sp = None;
    let mut res_eq = vec![];
    let eo = ElementOptions {
        gridspec: gridspec.clone(),
        gridtype: o.gridtype,
        timedata: o.timedata.clone(),
        dir: o.dir,
        color: o.color.clone(),
        separatrix_colors: None,
        arrows: o.arrows.clone(),
    };
    if sl {
        res_lines.extend(streamlines(sys, &o.pointdata, ax, &eo)?);
    }
    if !matches!(o.gridtype, None | Some(PhaseGridType::BoxGrid) | Some(PhaseGridType::MeshGrid)) {
        gridspec = None;
    }
    let eo2 = ElementOptions { gridspec: gridspec.clone(), gridtype: None, timedata: None, ..eo.clone() };
    if vf {
        res_vf = Some(vectorfield(sys, &o.pointdata, ax, &eo2)?);
    }
    if sp {
        if !matches!(o.gridtype, None | Some(PhaseGridType::MeshGrid)) {
            return Err(Error::Value("gridtype must be 'meshgrid' when using streamplot".into()));
        }
        res_sp = Some(streamplot(sys, &o.pointdata, ax, &eo2)?);
    }
    if o.plot_separatrices {
        let eo3 = ElementOptions { gridspec: gridspec.clone(), gridtype: None, timedata: None, dir: None, color: o.color.clone(), separatrix_colors: None, arrows: o.arrows.clone() };
        res_lines.extend(separatrices(sys, &o.pointdata, ax, &eo3)?);
    }
    if o.plot_equilpoints {
        let eo4 = ElementOptions { gridspec: gridspec.clone(), ..Default::default() };
        res_eq = equilpoints(sys, &o.pointdata, ax, &eo4)?;
    }
    if !user_ax {
        let labels = sys.state_labels();
        ax.xlabel = labels.first().cloned().unwrap_or_default();
        ax.ylabel = labels.get(1).cloned().unwrap_or_default();
        let title = o.title.clone().unwrap_or_else(|| format!("Phase portrait for {}", sys.name()));
        update_plot_title(Some(&title), &mut fig, "axes", false)?;
    }
    let all: Vec<usize> = res_lines.iter().chain(&res_eq).copied().collect();
    Ok(PhasePlanePlot {
        cplt: ControlPlot::new(fig, vec![vec![all]]),
        lines: res_lines,
        vectorfield: res_vf,
        equilpoints: res_eq,
        streamplot: res_sp,
    })
}

// ---------------------------------------------------------------------------
// Legacy phase_plot

/// Purpose: Arguments of the legacy [`phase_plot`].
/// Rationale: Mirrors the python keyword list; `odefun` is always called as `f(t, x)` (python `tfirst=True`).
/// Reference: Req: SRS-PHASEPLOT-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, phase_plot
#[derive(Debug, Clone, PartialEq)]
pub struct PhasePlotOptions {
    /// x grid `(min, max, num)`.
    pub x: Option<(f64, f64, usize)>,
    /// y grid `(min, max, num)`.
    pub y: Option<(f64, f64, usize)>,
    /// Arrow scale (None = tailless arrows).
    pub scale: Option<f64>,
    /// Initial conditions.
    pub x0: Option<Vec<[f64; 2]>>,
    /// Simulation time (`T`): final time, or explicit points.
    pub t: Option<TimeData>,
    /// Number of arrows per trajectory, linearly spaced.
    pub lingrid: Option<usize>,
    /// Logarithmic arrow placement `(N, lambda)`.
    pub logtime: Option<(usize, f64)>,
    /// Explicit arrow times.
    pub timepts: Option<Vec<f64>>,
}

impl Default for PhasePlotOptions {
    fn default() -> Self {
        PhasePlotOptions { x: None, y: None, scale: Some(1.0), x0: None, t: None, lingrid: None, logtime: None, timepts: None }
    }
}

/// Purpose: Data produced by the legacy [`phase_plot`].
/// Rationale: The python function draws with pyplot and returns nothing; the drawn data are returned here.
/// Reference: Req: SRS-PHASEPLOT-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, phase_plot
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PhasePlotData {
    /// Quiver `[x, y, dx, dy]` on the X/Y mesh.
    pub quiver: Vec<[f64; 4]>,
    /// Trajectories `(time, [x1, x2])`.
    pub trajectories: Vec<(Vec<f64>, [Vec<f64>; 2])>,
    /// Arrows on trajectories `[x, y, dx, dy]` (`[trajectory][arrow]`).
    pub arrows: Vec<Vec<[f64; 4]>>,
    /// Figure with the drawn elements.
    pub figure: Figure,
}

/// Purpose: (legacy) Phase plot for 2D dynamical systems.
/// Rationale: Port of the deprecated MATLAB-style routine; trajectories use RK45 with odeint's default tolerances (1.49e-8).
/// Constraints: scipy `odeint` (LSODA) is replaced by RK45, so trajectories agree to integration tolerance only.
/// Reference: Req: SRS-PHASEPLOT-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, phase_plot
#[deprecated(note = "use phase_plane_plot")]
pub fn phase_plot(odefun: &dyn Fn(f64, &[f64]) -> Vec<f64>, o: &PhasePlotOptions) -> Result<PhasePlotData> {
    let mut data = PhasePlotData { figure: Figure::new(1, 1), ..Default::default() };
    let (mut auto, mut logt, mut tpts) = (false, false, false);
    let mut narrows = 0usize;
    let mut timefactor = 1.0;
    if let Some(n) = o.lingrid {
        auto = true;
        narrows = n;
    } else if let Some((n, f)) = o.logtime {
        logt = true;
        narrows = n;
        timefactor = f;
    } else if let Some(tp) = &o.timepts {
        tpts = true;
        narrows = tp.len();
    } else if let (Some(x), Some(y)) = (o.x, o.y) {
        let xs = linspace(x.0, x.1, x.2);
        let ys = linspace(y.0, y.1, y.2);
        narrows = ys.len();
        if narrows > 0 {
            let sc = match o.scale {
                None => return Err(Error::Index("index 2 is out of bounds for axis 2 with size 2".into())),
                Some(s) => s.abs(),
            };
            for p in meshgrid(&xs, &ys) {
                let d = odefun(0.0, &p);
                data.quiver.push([p[0], p[1], d[0] * sc, d[1] * sc]);
            }
            let ax = data.figure.ax_mut(0, 0)?;
            if o.scale != Some(0.0) {
                for q in &data.quiver {
                    ax.arrows.push(Arrow { tail: (q[0], q[1]), head: (q[0] + q[2], q[1] + q[3]), color: "black".into() });
                }
            }
            ax.xlabel = "x1".into();
            ax.ylabel = "x2".into();
        }
    }
    let Some(x0) = &o.x0 else { return Ok(data) };
    if x0.is_empty() {
        return Ok(data);
    }
    let tspan = match &o.t {
        None => linspace(0.0, 50.0, 100),
        Some(TimeData::Final(t)) => linspace(0.0, *t, 100),
        Some(TimeData::Points(p)) => p.clone(),
        Some(TimeData::PerPoint(_)) => return Err(Error::Value("T must be a scalar or a vector".into())),
    };
    let (xmin, xmax) = x0.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p[0]), a.1.max(p[0])));
    let (ymin, ymax) = x0.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p[1]), a.1.max(p[1])));
    let opts = SolveIvpOptions { t_eval: Some(tspan.clone()), rtol: 1.49012e-8, atol: 1.49012e-8, ..Default::default() };
    for (i, p) in x0.iter().enumerate() {
        let r = solve_ivp(odefun, (tspan[0], tspan[tspan.len() - 1]), p, &opts)?;
        let st = [r.y[0].clone(), r.y[1].clone()];
        let color = get_color(None, Some(i), None);
        data.figure.ax_mut(0, 0)?.plot(Line::new(st[0].clone(), st[1].clone(), "_nolegend_", &color));
        let mut arr = vec![[0.0; 4]; narrows];
        if auto || logt || tpts {
            for (j, a) in arr.iter_mut().enumerate() {
                let k: i64 = if o.scale.is_none() { -1 } else { 0 };
                let n = st[0].len() as i64;
                let tind: i64 = if auto {
                    ((n as f64 / narrows as f64) * (j as i64 - k) as f64).floor() as i64 + k
                } else if logt {
                    let lim = (j as i64 - k) as f64 / timefactor;
                    tspan.iter().rposition(|&t| t < lim).map_or(0, |v| v as i64)
                } else {
                    let lim = o.timepts.as_ref().unwrap()[j];
                    tspan.iter().rposition(|&t| t < lim).map_or(0, |v| v as i64)
                };
                if tind == 0 && o.scale.is_none() {
                    continue;
                }
                let ti = tind.rem_euclid(n.max(1)) as usize;
                let (x1, x2) = (st[0][ti], st[1][ti]);
                a[0] = x1;
                a[1] = x2;
                if o.scale.is_some() || (x1 <= xmax && x1 >= xmin && x2 <= ymax && x2 >= ymin) {
                    let v = odefun(0.0, &[x1, x2]);
                    a[2] = v[0];
                    a[3] = v[1];
                }
            }
        }
        if narrows > 0 && o.scale != Some(0.0) {
            let s = o.scale.map_or(1.0, f64::abs);
            let ax = data.figure.ax_mut(0, 0)?;
            for a in &arr {
                ax.arrows.push(Arrow { tail: (a[0], a[1]), head: (a[0] + s * a[2], a[1] + s * a[3]), color: "black".into() });
            }
        }
        data.trajectories.push((r.t.clone(), st));
        data.arrows.push(arr);
    }
    Ok(data)
}
