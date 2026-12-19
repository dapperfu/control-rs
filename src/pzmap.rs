//! Pole/zero maps and plots (`control/pzmap.py`).

use crate::config;
use crate::ctrlplot::{Axes, ControlPlot, Figure, Legend, Line, get_color};
use crate::error::{Error, Result};
use crate::grid::{nogrid, sgrid, zgrid};
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::c64;
use crate::lti::{Lti, System};
use crate::rlocus::{rl_find_roots, rl_sort_roots, systopoly1d};

/// Purpose: Pole/zero (and root locus) data of one system (`PoleZeroData`).
/// Rationale: Plain data record; python's tuple unpacking is `(poles, zeros)`; loci are `loci[gain_index][branch]`.
/// Reference: Req: SRS-PZMAP-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/pzmap.py, PoleZeroData
#[derive(Debug, Clone, PartialEq)]
pub struct PoleZeroData {
    /// Poles.
    pub poles: Vec<c64>,
    /// Zeros.
    pub zeros: Vec<c64>,
    /// Root locus gains.
    pub gains: Option<Vec<f64>>,
    /// Root locus roots `[gain][branch]`.
    pub loci: Option<Vec<Vec<c64>>>,
    /// Timebase.
    pub dt: Timebase,
    /// System name.
    pub sysname: String,
    /// The system (root locus data keeps it for gain lookup).
    pub sys: Option<System>,
}

impl PoleZeroData {
    #[allow(clippy::too_many_arguments)]
    /// Construct as python `PoleZeroData(poles, zeros, gains, loci, ...)`; loci are sorted into continuous branches when `sort_loci`.
    pub fn new(
        poles: Vec<c64>,
        zeros: Vec<c64>,
        gains: Option<Vec<f64>>,
        loci: Option<Vec<Vec<c64>>>,
        dt: Timebase,
        sysname: &str,
        sys: Option<System>,
        sort_loci: bool,
    ) -> Self {
        let loci = loci.map(|l| if sort_loci { rl_sort_roots(&l) } else { l });
        PoleZeroData { poles, zeros, gains, loci, dt, sysname: sysname.into(), sys }
    }
    /// Plot this data.
    pub fn plot(&self, opts: &PoleZeroPlotOptions) -> Result<ControlPlot> {
        pole_zero_plot_data(std::slice::from_ref(self), opts)
    }
}

/// Purpose: List of pole/zero data (`PoleZeroList`).
/// Rationale: A `Vec` newtype with python's `plot()`; `replot` recomputation is GUI-only.
/// Reference: Req: SRS-PZMAP-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/pzmap.py, PoleZeroList
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PoleZeroList(pub Vec<PoleZeroData>);

impl std::ops::Deref for PoleZeroList {
    type Target = Vec<PoleZeroData>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl PoleZeroList {
    /// Plot all entries.
    pub fn plot(&self, opts: &PoleZeroPlotOptions) -> Result<ControlPlot> {
        pole_zero_plot_data(&self.0, opts)
    }
}

/// Purpose: Poles and zeros of systems (`pole_zero_map`).
/// Rationale: Collects `poles()`, `zeros()`, timebase and name per system.
/// Reference: Req: SRS-PZMAP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/pzmap.py, pole_zero_map
pub fn pole_zero_map(syslist: &[System]) -> Result<PoleZeroList> {
    syslist
        .iter()
        .map(|s| {
            Ok(PoleZeroData {
                poles: s.poles()?,
                zeros: s.zeros()?,
                gains: None,
                loci: None,
                dt: s.dt(),
                sysname: s.name().to_string(),
                sys: None,
            })
        })
        .collect::<Result<Vec<_>>>()
        .map(PoleZeroList)
}

/// Grid choice of [`pole_zero_plot`] (python `grid=True/False/'empty'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PzGridOption {
    /// s- or z-plane grid.
    Grid,
    /// Stability boundary only.
    NoGrid,
    /// Empty axes.
    Empty,
}

/// Keyword arguments of [`pole_zero_plot`]; `None` uses `config.defaults`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PoleZeroPlotOptions {
    /// Grid (`pzmap.grid`, or `rlocus.grid` for root loci).
    pub grid: Option<PzGridOption>,
    /// Figure title.
    pub title: Option<String>,
    /// Marker/line colour.
    pub color: Option<String>,
    /// Marker size (`pzmap.marker_size`).
    pub marker_size: Option<f64>,
    /// Marker width (`pzmap.marker_width`).
    pub marker_width: Option<f64>,
    /// x limits.
    pub xlim: Option<(f64, f64)>,
    /// y limits.
    pub ylim: Option<(f64, f64)>,
    /// Axis scaling (default `'equal'`).
    pub scaling: Option<String>,
    /// Mark the closed-loop roots at this gain (root locus).
    pub initial_gain: Option<f64>,
    /// Labels, one per trace.
    pub label: Option<Vec<String>>,
    /// Show legend (`None`: when more than one label).
    pub show_legend: Option<bool>,
}

/// Plot limits for a root locus response (`_compute_root_locus_limits`).
pub fn compute_root_locus_limits(response: &PoleZeroData) -> Result<((f64, f64), (f64, f64))> {
    let loci = response.loci.as_ref().ok_or_else(|| Error::Value("no root locus data".into()))?;
    let zeros = match &response.sys {
        Some(s) => s.zeros()?,
        None => vec![],
    };
    let (mut xlim, mut ylim) = if !zeros.is_empty() {
        (
            (
                0f64.min(zeros.iter().map(|z| z.re).fold(f64::INFINITY, f64::min)),
                0f64.max(zeros.iter().map(|z| z.re).fold(f64::NEG_INFINITY, f64::max)),
            ),
            0f64.max(zeros.iter().map(|z| z.im).fold(f64::NEG_INFINITY, f64::max)),
        )
    } else {
        ((f64::INFINITY, f64::NEG_INFINITY), 0.0)
    };
    let rho = config::get_f64("pzmap.buffer_factor").unwrap_or(1.05);
    let nb = loci.first().map_or(0, |r| r.len());
    for b in 0..nb {
        let locus: Vec<c64> = loci.iter().map(|r| r[b]).collect();
        xlim = (xlim.0.min(locus[0].re), xlim.1.max(locus[0].re));
        ylim = ylim.max(locus[0].im);
        let peaks = |f: &dyn Fn(c64) -> f64| -> Vec<f64> {
            locus
                .windows(2)
                .map(|w| if f(w[1]).abs() - f(w[0]).abs() < 0.0 { f(w[0]) } else { 0.0 })
                .collect()
        };
        let xp = peaks(&|c: c64| c.re);
        if !xp.is_empty() {
            let mn = xp.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = xp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            xlim = (xlim.0.min(mn * rho), xlim.1.max(mx * rho));
        }
        let yp = peaks(&|c: c64| c.im);
        if !yp.is_empty() {
            ylim = ylim.max(yp.iter().copied().fold(f64::NEG_INFINITY, f64::max) * rho);
        }
    }
    if response.dt.is_continuous() || response.dt == Timebase::Unspecified {
        let rho = config::get_f64("pzmap.expansion_factor").unwrap_or(1.8);
        xlim.0 = if xlim.0 < 0.0 { rho * xlim.0 } else { 0.0 };
        xlim.1 = if xlim.1 > 0.0 { rho * xlim.1 } else { 0.0 };
        ylim = if ylim > 0.0 { rho * ylim } else { xlim.0.abs().max(xlim.1.abs()) };
    }
    if xlim == (0.0, 0.0) {
        xlim = (-1.0, 1.0);
    }
    if ylim == 0.0 {
        ylim = 1.0;
    }
    Ok((xlim, (-ylim, ylim)))
}

/// Closed-loop roots at gain `k` (`_mark_root_locus_gain` data).
pub fn root_locus_gain_roots(sys: &System, k: f64) -> Result<Vec<c64>> {
    let (n, d) = systopoly1d(sys)?;
    Ok(rl_find_roots(&n, &d, &[k])?.remove(0))
}

/// Gain and closed-loop pole for a clicked point `s` (`_find_root_locus_gain`),
/// given the current axis limits; `None` if the point is not on the locus.
pub fn find_root_locus_gain(sys: &System, s: c64, xlim: (f64, f64), ylim: (f64, f64)) -> Result<Option<f64>> {
    let ev = |x: c64| -> Result<c64> { Ok(sys.eval_at(x)?[(0, 0)]) };
    let k = -c64::new(1.0, 0.0) / ev(s)?;
    let kx = -c64::new(1.0, 0.0) / ev(s + 0.05 * (xlim.1 - xlim.0).abs())?;
    let ky = -c64::new(1.0, 0.0) / ev(s + c64::new(0.0, 0.05 * (ylim.1 - ylim.0).abs()))?;
    let (xt, yt) = (0.1 * (xlim.1 - xlim.0).abs(), 0.1 * (ylim.1 - ylim.0).abs());
    let tol = (xt + yt) / 2.0 * 0.1 + 0.1 * (ky.im / ky.re).abs().max((kx.im / kx.re).abs());
    if k.re.abs() > 1e-8 && (k.im / k.re).abs() < tol && k.re > 0.0 {
        Ok(Some(k.re))
    } else {
        Ok(None)
    }
}

/// Title text for a selected root locus point (`_create_root_locus_label`).
pub fn create_root_locus_label(sys: &System, k: f64, s: c64) -> String {
    let zeta = if sys.isdtime(true) { -(s.ln().arg()).cos() } else { -s.re / s.norm() };
    let g = |x: f64| crate::lti::fmt_g(x, 4);
    let im = if s.im >= 0.0 { format!("+{}", g(s.im)) } else { g(s.im) };
    format!("Clicked at: {}{}j   gain = {}  damping = {}", g(s.re), im, g(k), g(zeta))
}

fn add_grid(ax: &mut Axes, grid: PzGridOption, data: &[PoleZeroData], scaling: Option<&str>) -> Result<()> {
    match grid {
        PzGridOption::Grid => {
            if data.iter().all(|r| !r.dt.is_discrete()) {
                let (x0, x1, y0, y1) = ax.limits();
                sgrid(ax, (x0, x1), (y0, y1), scaling);
            } else if data.iter().all(|r| r.dt.is_discrete() || r.dt == Timebase::Unspecified) {
                zgrid(ax, None, None, scaling);
            } else {
                return Err(Error::Value("incompatible time bases; don't know how to grid".into()));
            }
        }
        PzGridOption::NoGrid => nogrid(ax, data.first().map(|r| r.dt), scaling),
        PzGridOption::Empty => {}
    }
    Ok(())
}

/// Purpose: Pole/zero (or root locus) plot of computed data (`pole_zero_plot` on `PoleZeroData`).
/// Rationale: x markers for poles, o markers for zeros, one line per locus branch with python's automatic limits, the s/z grid or stability boundary, and the optional `initial_gain` marker.
/// Reference: Req: SRS-PZMAP-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/pzmap.py, pole_zero_plot
pub fn pole_zero_plot_data(data: &[PoleZeroData], opts: &PoleZeroPlotOptions) -> Result<ControlPlot> {
    let rlocus_plot = data.iter().any(|r| r.loci.is_some());
    let grid = opts.grid.unwrap_or_else(|| {
        let key = if rlocus_plot { "rlocus.grid" } else { "pzmap.grid" };
        if config::get_bool(key).unwrap_or(rlocus_plot) { PzGridOption::Grid } else { PzGridOption::NoGrid }
    });
    let ms = opts.marker_size.or_else(|| config::get_f64("pzmap.marker_size")).unwrap_or(6.0);
    let mw = opts.marker_width.or_else(|| config::get_f64("pzmap.marker_width")).unwrap_or(1.5);
    if let Some(l) = &opts.label {
        if l.len() != data.len() {
            return Err(Error::Value("number of labels must match number of traces".into()));
        }
    }
    let mut fig = Figure::new(1, 1);
    let mut lines = vec![vec![Vec::new()]];
    let ax = &mut fig.axes[0][0];
    let (mut xlim, mut ylim) = ((f64::INFINITY, f64::NEG_INFINITY), (f64::INFINITY, f64::NEG_INFINITY));
    for (idx, r) in data.iter().enumerate() {
        let color = get_color(opts.color.as_deref(), Some(idx), None);
        if !r.poles.is_empty() {
            let label = match &opts.label {
                Some(l) => l[idx].clone(),
                None if r.loci.is_none() => r.sysname.clone(),
                None => "_poles".into(),
            };
            let mut l = Line::new(r.poles.iter().map(|p| p.re).collect(), r.poles.iter().map(|p| p.im).collect(), &label, &color);
            l.linestyle = String::new();
            l.marker = "x".into();
            l.linewidth = mw * ms / 6.0;
            lines[0][0].push(ax.plot(l));
        }
        if !r.zeros.is_empty() {
            let mut l = Line::new(r.zeros.iter().map(|p| p.re).collect(), r.zeros.iter().map(|p| p.im).collect(), "_zeros", &color);
            l.linestyle = String::new();
            l.marker = "o".into();
            lines[0][0].push(ax.plot(l));
        }
        if let Some(loci) = &r.loci {
            let label = opts.label.as_ref().map_or(r.sysname.clone(), |l| l[idx].clone());
            let nb = loci.first().map_or(0, |x| x.len());
            for b in 0..nb {
                let lab = if b == 0 { label.clone() } else { format!("_{label}") };
                let l = Line::new(loci.iter().map(|x| x[b].re).collect(), loci.iter().map(|x| x[b].im).collect(), &lab, &color);
                lines[0][0].push(ax.plot(l));
            }
            let (rx, ry) = compute_root_locus_limits(r)?;
            xlim = (xlim.0.min(rx.0), xlim.1.max(rx.1));
            ylim = (ylim.0.min(ry.0), ylim.1.max(ry.1));
            if let (Some(k), Some(sys)) = (opts.initial_gain, &r.sys) {
                let rts = root_locus_gain_roots(sys, k)?;
                let mut l = Line::new(rts.iter().map(|p| p.re).collect(), rts.iter().map(|p| p.im).collect(), "_gain_point", "k");
                l.linestyle = String::new();
                l.marker = "s".into();
                ax.plot(l);
            }
        }
    }
    if rlocus_plot {
        ax.xlim = Some(opts.xlim.unwrap_or(xlim));
        ax.ylim = Some(opts.ylim.unwrap_or(ylim));
    } else {
        ax.xlim = opts.xlim;
        ax.ylim = opts.ylim;
    }
    add_grid(ax, grid, data, opts.scaling.as_deref())?;
    let vis: Vec<&Line> = ax.lines.iter().filter(|l| !l.label.starts_with('_')).collect();
    let labels: Vec<String> = vis.iter().map(|l| l.label.clone()).collect();
    if opts.show_legend == Some(true) || (opts.show_legend != Some(false) && labels.len() > 1) {
        ax.legend = Some(Legend {
            loc: "upper right".into(),
            colors: vis.iter().map(|l| l.color.clone()).collect(),
            labels: labels.clone(),
        });
    }
    let title = opts.title.clone().unwrap_or_else(|| {
        format!("{}{}", if rlocus_plot { "Root locus plot for " } else { "Pole/zero plot for " }, labels.join(", "))
    });
    if !title.is_empty() {
        fig.suptitle = Some(title);
    }
    Ok(ControlPlot::new(fig, lines))
}

/// Purpose: Pole/zero plot of systems (`pole_zero_plot`).
/// Rationale: [`pole_zero_map`] followed by [`pole_zero_plot_data`]; the deprecated `plot=False` return is [`pole_zero_map`].
/// Reference: Req: SRS-PZMAP-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/pzmap.py, pole_zero_plot
pub fn pole_zero_plot(syslist: &[System], opts: &PoleZeroPlotOptions) -> Result<ControlPlot> {
    pole_zero_plot_data(&pole_zero_map(syslist)?, opts)
}

/// Purpose: Alias `pzmap` of [`pole_zero_plot`].
/// Rationale: Python exports `pzmap = pole_zero_plot` (MATLAB name).
/// Reference: Req: SRS-PZMAP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/pzmap.py, pzmap
pub fn pzmap(syslist: &[System], opts: &PoleZeroPlotOptions) -> Result<ControlPlot> {
    pole_zero_plot(syslist, opts)
}
