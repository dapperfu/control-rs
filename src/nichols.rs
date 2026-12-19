//! Nichols charts (`control/nichols.py`).

use crate::config;
use crate::ctrlplot::{ControlPlot, Figure, Legend, Line, get_color};
use crate::ctrlutil::unwrap;
use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{c64, linspace};
use crate::lti::System;

/// Keyword arguments of [`nichols_plot`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NicholsPlotOptions {
    /// Frequencies (rad/s).
    pub omega: Option<Vec<f64>>,
    /// Draw the Nichols grid (`nichols.grid`).
    pub grid: Option<bool>,
    /// Figure title.
    pub title: Option<String>,
    /// Line labels, one per trace.
    pub label: Option<Vec<String>>,
    /// Show legend (`None`: when more than one label).
    pub show_legend: Option<bool>,
}

/// Purpose: Nichols plot (`nichols_plot`).
/// Rationale: Unwrapped phase in degrees against magnitude in dB per SISO response, with the `-180 deg / 0 dB` marker and an optional [`nichols_grid`], as python.
/// Constraints: MIMO responses are `NotImplemented` as python.
/// Reference: Req: SRS-NICHOLS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nichols.py, nichols_plot
pub fn nichols_plot(data: &[System], opts: &NicholsPlotOptions) -> Result<ControlPlot> {
    let grid = opts.grid.or_else(|| config::get_bool("nichols.grid")).unwrap_or(true);
    let resp = crate::freqplot::bode::to_responses(data, opts.omega.clone(), None, None, false)?;
    if resp.iter().any(|r| r.ninputs() > 1 || r.noutputs() > 1) {
        return Err(Error::NotImplemented("MIMO Nichols plots not implemented".into()));
    }
    let mut fig = Figure::new(1, 1);
    let mut lines = vec![vec![Vec::new()]];
    let ax = &mut fig.axes[0][0];
    for (idx, r) in resp.iter().enumerate() {
        let (x, y) = nichols_data(&r.fresp[0][0]);
        let label = opts.label.as_ref().map_or(r.io.name.clone(), |l| l[idx].clone());
        lines[0][0].push(ax.plot(Line::new(x, y, &label, &get_color(None, Some(idx), None))));
    }
    ax.xlabel = "Phase [deg]".into();
    ax.ylabel = "Magnitude [dB]".into();
    let mut l = Line::new(vec![-180.0], vec![0.0], "_critical", "red");
    l.linestyle = String::new();
    l.marker = "+".into();
    ax.plot(l);
    if grid {
        let ext = ax.limits();
        let g = nichols_grid(None, None, Some((ext.0, ext.2, ext.1, ext.3)), true)?;
        g.draw(ax);
    }
    let vis: Vec<&Line> = ax.lines.iter().filter(|l| !l.label.starts_with('_')).collect();
    let labels: Vec<String> = vis.iter().map(|l| l.label.clone()).collect();
    if opts.show_legend == Some(true) || (opts.show_legend != Some(false) && labels.len() > 1) {
        ax.legend = Some(Legend {
            loc: "upper left".into(),
            colors: vis.iter().map(|l| l.color.clone()).collect(),
            labels: labels.clone(),
        });
    }
    let title = opts.title.clone().unwrap_or_else(|| format!("Nichols plot for {}", labels.join(", ")));
    if !title.is_empty() {
        fig.suptitle = Some(title);
    }
    Ok(ControlPlot::new(fig, lines))
}

/// Nichols coordinates of a SISO response: unwrapped phase (degrees) and
/// magnitude (dB).
pub fn nichols_data(resp: &[c64]) -> (Vec<f64>, Vec<f64>) {
    let ph: Vec<f64> = resp.iter().map(|r| r.arg().to_degrees()).collect();
    (unwrap(&ph, Some(360.0)), resp.iter().map(|r| 20.0 * r.norm().log10()).collect())
}

/// Purpose: Alias `nichols` of [`nichols_plot`].
/// Rationale: Python exports `nichols = nichols_plot`.
/// Reference: Req: SRS-NICHOLS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nichols.py, nichols
pub fn nichols(data: &[System], opts: &NicholsPlotOptions) -> Result<ControlPlot> {
    nichols_plot(data, opts)
}

/// Lines and labels of a Nichols grid (python returns the matplotlib
/// artists `cl_mag_lines, cl_phase_lines, cl_mag_labels, cl_phase_labels`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NicholsGrid {
    /// Constant closed-loop magnitude contours `(phase_deg, mag_db)`.
    pub cl_mag_lines: Vec<(Vec<f64>, Vec<f64>)>,
    /// Constant closed-loop phase contours.
    pub cl_phase_lines: Vec<(Vec<f64>, Vec<f64>)>,
    /// Magnitude labels `(x, y, text, align)`.
    pub cl_mag_labels: Vec<(f64, f64, String, String)>,
    /// Phase labels `(x, y, text, align)`.
    pub cl_phase_labels: Vec<(f64, f64, String, String)>,
    /// Axis limits `[xmin, xmax, ymin, ymax]`.
    pub axis: [f64; 4],
}

impl NicholsGrid {
    /// Add the grid to an axes (dotted light-gray lines, gray labels, limits).
    pub fn draw(&self, ax: &mut crate::ctrlplot::Axes) {
        for (x, y) in self.cl_mag_lines.iter().chain(&self.cl_phase_lines) {
            let mut l = Line::new(x.clone(), y.clone(), "_nichols_grid", "lightgray");
            l.linestyle = ":".into();
            ax.lines.insert(0, l);
        }
        for (x, y, t, _) in self.cl_mag_labels.iter().chain(&self.cl_phase_labels) {
            ax.texts.push((*x, *y, t.clone()));
        }
        ax.xlim = Some((self.axis[0], self.axis[1]));
        ax.ylim = Some((self.axis[2], self.axis[3]));
    }
}

fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    (0..n).map(|k| start + k as f64 * step).collect()
}

/// python `x % d` (result has the sign of `d`).
fn pymod(x: f64, d: f64) -> f64 {
    let r = x - d * (x / d).floor();
    if r == d { 0.0 } else { r }
}

/// python `str(float)` for grid labels.
fn pystr(x: f64) -> String {
    crate::iosys::py_float(x)
}

/// Purpose: Nichols chart grid of constant closed-loop magnitude and phase (`nichols_grid`).
/// Rationale: Same contour sets, spacing rules, label placement and axis limits as python; the existing axes extents (python `_inner_extents`) are passed as `extents = (phase_min, mag_min, phase_max, mag_max)`.
/// Reference: Req: SRS-NICHOLS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nichols.py, nichols_grid
pub fn nichols_grid(
    cl_mags: Option<Vec<f64>>,
    cl_phases: Option<Vec<f64>>,
    extents: Option<(f64, f64, f64, f64)>,
    label_cl_phases: bool,
) -> Result<NicholsGrid> {
    let (ol_phase_min, ol_mag_min, ol_phase_max, ol_mag_max) =
        extents.unwrap_or((-359.99, -40.0, 0.0, 50.0));
    let default_ol_mag_max = 50.0;
    let cl_mags = cl_mags.unwrap_or_else(|| {
        let key = [-40.0, -20.0, -12.0, -6.0, -3.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 3.0, 6.0, 12.0];
        let mut v = arange(-40.0, ol_mag_min - 20.0, -20.0);
        v.extend_from_slice(&key);
        v
    });
    let phase_round_max = 360.0 * (ol_phase_max / 360.0).ceil();
    let phase_round_min = (phase_round_max - 360.0).min(360.0 * (ol_phase_min / 360.0).floor());
    let cl_phases = match cl_phases {
        None => {
            let span = phase_round_max - phase_round_min;
            let spacing = ((span / 8.0 / 45.0).round_ties_even() * 45.0).clamp(45.0, 180.0);
            let mut v = vec![-0.25, -359.75];
            v.extend(arange(-spacing, -360.0, -spacing));
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v.dedup();
            v
        }
        Some(p) => {
            let mn = p.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !(-360.0 < mn && mx < 0.0) {
                return Err(Error::Value("cl_phases must between -360 and 0, exclusive".into()));
            }
            p
        }
    };
    let pmin = cl_phases.iter().copied().fold(f64::INFINITY, f64::min);
    let pmax = cl_phases.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mmin = cl_mags.iter().copied().fold(f64::INFINITY, f64::min);
    let mmax = cl_mags.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let m = m_circles(&cl_mags, pmin, pmax);
    let n = n_circles(&cl_phases, mmin, mmax);
    let to_mp = |c: &Vec<Vec<c64>>, ncol: usize| -> Vec<(Vec<f64>, Vec<f64>)> {
        (0..ncol)
            .map(|j| {
                let ph = c.iter().map(|r| pymod(r[j].arg().to_degrees(), -360.0)).collect();
                let mg = c.iter().map(|r| 20.0 * r[j].norm().log10()).collect();
                (ph, mg)
            })
            .collect()
    };
    let mcols = to_mp(&m, cl_mags.len());
    let ncols = to_mp(&n, cl_phases.len());
    let mut g = NicholsGrid::default();
    for off in arange(phase_round_min, phase_round_max, 360.0).into_iter().map(|o| o + 360.0) {
        for (ph, mg) in &mcols {
            g.cl_mag_lines.push((ph.iter().map(|p| p + off).collect(), mg.clone()));
        }
        for (ph, mg) in &ncols {
            g.cl_phase_lines.push((ph.iter().map(|p| p + off).collect(), mg.clone()));
        }
        for ((ph, mg), mv) in mcols.iter().zip(&cl_mags) {
            let k = ph.len() - 1;
            let align = if *mv < 0.0 { "right" } else { "left" };
            g.cl_mag_labels.push((ph[k] + off, mg[k], format!("{} dB", pystr(*mv)), align.into()));
        }
        if label_cl_phases {
            for ((ph, mg), p) in ncols.iter().zip(&cl_phases) {
                let align = if *p > -175.0 {
                    "right"
                } else if *p > -185.0 {
                    "center"
                } else {
                    "left"
                };
                g.cl_phase_labels.push((
                    ph[0] + off,
                    mg[0],
                    format!("{}\u{b0}", p.round_ties_even() as i64),
                    align.into(),
                ));
            }
        }
    }
    g.axis = [phase_round_min, phase_round_max, mmin.min(ol_mag_min), ol_mag_max.max(default_ol_mag_max)];
    Ok(g)
}

/// Closed-loop contours `Gcl / (1 - Gcl)` for magnitudes and phases
/// (radians) of equal shape (`closed_loop_contours`).
pub fn closed_loop_contours(gcl_mags: &[Vec<f64>], gcl_phases: &[Vec<f64>]) -> Vec<Vec<c64>> {
    gcl_mags
        .iter()
        .zip(gcl_phases)
        .map(|(m, p)| {
            m.iter()
                .zip(p)
                .map(|(m, p)| {
                    let g = c64::from_polar(1.0, *p) * *m;
                    g / (c64::new(1.0, 0.0) - g)
                })
                .collect()
        })
        .collect()
}

/// Constant closed-loop magnitude contours (`m_circles`):
/// `result[phase_index][mag_index]` over 2000 phases.
pub fn m_circles(mags: &[f64], phase_min: f64, phase_max: f64) -> Vec<Vec<c64>> {
    let phases: Vec<f64> = linspace(phase_min, phase_max, 2000).into_iter().map(f64::to_radians).collect();
    let gm: Vec<Vec<f64>> = phases.iter().map(|_| mags.iter().map(|m| 10f64.powf(m / 20.0)).collect()).collect();
    let gp: Vec<Vec<f64>> = phases.iter().map(|p| vec![*p; mags.len()]).collect();
    closed_loop_contours(&gm, &gp)
}

/// Constant closed-loop phase contours (`n_circles`):
/// `result[mag_index][phase_index]` over 2000 magnitudes.
pub fn n_circles(phases: &[f64], mag_min: f64, mag_max: f64) -> Vec<Vec<c64>> {
    let mags = linspace(10f64.powf(mag_min / 20.0), 10f64.powf(mag_max / 20.0), 2000);
    let gm: Vec<Vec<f64>> = mags.iter().map(|m| vec![*m; phases.len()]).collect();
    let gp: Vec<Vec<f64>> = mags.iter().map(|_| phases.iter().map(|p| p.to_radians()).collect()).collect();
    closed_loop_contours(&gm, &gp)
}
