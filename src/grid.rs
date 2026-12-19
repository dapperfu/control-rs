//! s-plane and z-plane grids for pole/zero and root locus plots
//! (`control/grid.py`). The grid functions add lines and labels to a
//! backend-neutral [`crate::ctrlplot::Axes`].

use std::f64::consts::PI;

use crate::ctrlplot::{Axes, GridType, Line};
use crate::iosys::Timebase;
use crate::linalg::linspace;

/// Purpose: Tick label formatter of the s-plane grid (`FormatterDMS`).
/// Rationale: Angle ticks of the polar grid are labelled with the damping ratio `cos(180 - angle)` to two decimals, as python.
/// Reference: Req: SRS-GRID-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/grid.py, FormatterDMS
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FormatterDMS;

impl FormatterDMS {
    /// Format angle tick values (`__call__(direction, factor, values)`).
    pub fn call(&self, _direction: &str, factor: f64, values: &[f64]) -> Vec<String> {
        values
            .iter()
            .map(|v| format!("{:.2}", ((180.0 - v / factor) * PI / 180.0).cos()))
            .collect()
    }
}

/// Purpose: Extreme finder of the curvilinear s-plane grid (`ModifiedExtremeFinderCycle`).
/// Rationale: Samples the axes rectangle on an `nx x ny` grid, maps it to (angle, radius), handles the angle cycle, pads by one grid step and clips to the min/max ranges, as python (matplotlib `ExtremeFinderCycle` with a 360-degree cycle fix).
/// Reference: Req: SRS-GRID-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/grid.py, ModifiedExtremeFinderCycle
#[derive(Debug, Clone, PartialEq)]
pub struct ModifiedExtremeFinderCycle {
    /// Samples in x.
    pub nx: usize,
    /// Samples in y.
    pub ny: usize,
    /// Longitude (angle) cycle.
    pub lon_cycle: Option<f64>,
    /// Latitude (radius) cycle.
    pub lat_cycle: Option<f64>,
    /// Longitude range.
    pub lon_minmax: Option<(f64, f64)>,
    /// Latitude range.
    pub lat_minmax: Option<(f64, f64)>,
}

impl ModifiedExtremeFinderCycle {
    /// Extremes `(lon_min, lon_max, lat_min, lat_max)` of the transformed rectangle.
    pub fn call(
        &self,
        transform_xy: impl Fn(&[f64], &[f64]) -> (Vec<f64>, Vec<f64>),
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
    ) -> (f64, f64, f64, f64) {
        let xs = linspace(x1, x2, self.nx);
        let ys = linspace(y1, y2, self.ny);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for yv in &ys {
            for xv in &xs {
                x.push(*xv);
                y.push(*yv);
            }
        }
        let (mut lon, mut lat) = transform_xy(&x, &y);
        let nanmin = |v: &[f64]| v.iter().copied().filter(|x| !x.is_nan()).fold(f64::INFINITY, f64::min);
        let nanmax = |v: &[f64]| v.iter().copied().filter(|x| !x.is_nan()).fold(f64::NEG_INFINITY, f64::max);
        if self.lon_cycle.is_some() {
            let l0 = nanmin(&lon);
            lon.iter_mut().for_each(|l| {
                if *l - l0 > 360.0 {
                    *l -= 360.0
                }
            });
        }
        if self.lat_cycle.is_some() {
            let l0 = nanmin(&lat);
            lat.iter_mut().for_each(|l| {
                if *l - l0 > 180.0 {
                    *l -= 360.0
                }
            });
        }
        let (mut lon_min, mut lon_max) = (nanmin(&lon), nanmax(&lon));
        let (mut lat_min, mut lat_max) = (nanmin(&lat), nanmax(&lat));
        // matplotlib ExtremeFinderSimple._add_pad: one sample step each side
        let dx = (lon_max - lon_min) / self.nx as f64;
        let dy = (lat_max - lat_min) / self.ny as f64;
        lon_min -= dx;
        lon_max += dx;
        lat_min -= dy;
        lat_max += dy;
        if let Some(c) = self.lon_cycle {
            lon_max = lon_max.min(lon_min + c);
        }
        if let Some(c) = self.lat_cycle {
            lat_max = lat_max.min(lat_min + c);
        }
        if let Some((a, b)) = self.lon_minmax {
            lon_min = lon_min.max(a);
            lon_max = lon_max.min(b);
        }
        if let Some((a, b)) = self.lat_minmax {
            lat_min = lat_min.max(a);
            lat_max = lat_max.min(b);
        }
        (lon_min, lon_max, lat_min, lat_max)
    }
}

fn grid_line(x: Vec<f64>, y: Vec<f64>) -> Line {
    let mut l = Line::new(x, y, "_grid", "grey");
    l.linestyle = ":".into();
    l.linewidth = 0.75;
    l
}

fn final_setup(ax: &mut Axes, _scaling: Option<&str>) {
    ax.xlabel = "Real".into();
    ax.ylabel = "Imaginary".into();
    let mut h = Line::new(vec![-1e300, 1e300], vec![0.0, 0.0], "_axhline", "black");
    h.linewidth = 0.25;
    let mut v = Line::new(vec![0.0, 0.0], vec![-1e300, 1e300], "_axvline", "black");
    v.linewidth = 0.25;
    ax.lines.insert(0, h);
    ax.lines.insert(0, v);
}

/// "Nice" tick values covering `[0, rmax]` (matplotlib `MaxNLocator`-like).
fn nice_ticks(rmax: f64, nbins: usize) -> Vec<f64> {
    if !(rmax > 0.0) || !rmax.is_finite() {
        return vec![];
    }
    let raw = rmax / nbins as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
    (1..).map(|k| k as f64 * step).take_while(|r| *r <= rmax * (1.0 + 1e-12)).collect()
}

/// Purpose: s-plane grid of constant damping and natural frequency (`sgrid`).
/// Rationale: python draws a curvilinear polar grid with matplotlib axisartist: damping rays every 15 degrees in the left half plane (labelled by [`FormatterDMS`]) and circles of constant natural frequency; here the same rays and circles are added as lines for the axes limits `xlim`, `ylim`.
/// Assumptions: Circle radii use nice ticks of the largest visible radius (axisartist's default locator), so radii may differ from matplotlib by tick choice.
/// Reference: Req: SRS-GRID-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/grid.py, sgrid
pub fn sgrid(ax: &mut Axes, xlim: (f64, f64), ylim: (f64, f64), scaling: Option<&str>) {
    let finder = ModifiedExtremeFinderCycle {
        nx: 20,
        ny: 20,
        lon_cycle: Some(360.0),
        lat_cycle: None,
        lon_minmax: Some((90.0, 270.0)),
        lat_minmax: Some((0.0, f64::INFINITY)),
    };
    let polar = |x: &[f64], y: &[f64]| -> (Vec<f64>, Vec<f64>) {
        x.iter()
            .zip(y)
            .map(|(x, y)| (y.atan2(*x).to_degrees().rem_euclid(360.0), x.hypot(*y)))
            .unzip()
    };
    let (lon_min, lon_max, _, rmax) = finder.call(polar, xlim.0, ylim.0, xlim.1, ylim.1);
    let angles: Vec<f64> = (0..=24).map(|k| k as f64 * 15.0).filter(|a| *a >= lon_min && *a <= lon_max).collect();
    let labels = FormatterDMS.call("", 1.0, &angles);
    for (a, lab) in angles.iter().zip(labels) {
        let (c, s) = (a.to_radians().cos(), a.to_radians().sin());
        ax.lines.insert(0, grid_line(vec![0.0, rmax * c], vec![0.0, rmax * s]));
        ax.texts.push((rmax * c, rmax * s, lab));
    }
    let th = linspace(90f64.to_radians(), 270f64.to_radians(), 100);
    for r in nice_ticks(rmax, 6) {
        ax.lines.insert(0, grid_line(th.iter().map(|t| r * t.cos()).collect(), th.iter().map(|t| r * t.sin()).collect()));
        ax.texts.push((0.0, r, crate::iosys::py_float(r)));
    }
    ax.grid_type = Some(GridType::SGrid);
    ax.grid = true;
    final_setup(ax, scaling);
}

/// Purpose: Plain pole/zero axes (`nogrid`).
/// Rationale: Draws the unit circle for strictly discrete timebases and the axis lines, as python.
/// Reference: Req: SRS-GRID-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/grid.py, nogrid
pub fn nogrid(ax: &mut Axes, dt: Option<Timebase>, scaling: Option<&str>) {
    if dt.is_some_and(|d| d.is_discrete()) {
        let s = linspace(0.0, 2.0 * PI, 100);
        let mut l = Line::new(s.iter().map(|t| t.cos()).collect(), s.iter().map(|t| t.sin()).collect(), "_unit_circle", "black");
        l.linestyle = "--".into();
        l.linewidth = 0.5;
        ax.lines.insert(0, l);
    }
    ax.grid_type = Some(GridType::NoGrid);
    final_setup(ax, scaling);
}

/// Purpose: z-plane grid of constant damping and natural frequency (`zgrid`).
/// Rationale: Same curves and annotations as python: damping spirals `exp(-pi zeta/sqrt(1-zeta^2) x) e^{+-i pi x}` and natural frequency curves `exp(-pi a cos x) e^{i pi a sin x}`, limits `[-1.1, 1.1]`.
/// Reference: Req: SRS-GRID-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/grid.py, zgrid
pub fn zgrid(ax: &mut Axes, zetas: Option<&[f64]>, wns: Option<&[f64]>, scaling: Option<&str>) {
    let dz = linspace(0.0, 0.9, 10);
    for &zeta in zetas.unwrap_or(&dz) {
        let factor = zeta / (1.0 - zeta * zeta).sqrt();
        let x = linspace(0.0, (1.0 - zeta * zeta).sqrt(), 200);
        let mag: Vec<f64> = x.iter().map(|x| (-PI * factor * x).exp()).collect();
        for sgn in [1.0, -1.0] {
            let xr: Vec<f64> = x.iter().zip(&mag).map(|(x, m)| m * (sgn * PI * x).cos()).collect();
            let yr: Vec<f64> = x.iter().zip(&mag).map(|(x, m)| m * (sgn * PI * x).sin()).collect();
            if sgn < 0.0 {
                let i = (xr.len() as f64 / 2.5) as usize;
                let z = (zeta * 100.0).round_ties_even() / 100.0;
                ax.texts.push((xr[i], yr[i], crate::iosys::py_float(z)));
            }
            ax.lines.insert(0, grid_line(xr, yr));
        }
    }
    let dw = linspace(0.0, 1.0, 10);
    for &a in wns.unwrap_or(&dw) {
        let x = linspace(-PI / 2.0, PI / 2.0, 200);
        let xr: Vec<f64> = x.iter().map(|x| (-PI * a * x.cos()).exp() * (PI * a * x.sin()).cos()).collect();
        let yr: Vec<f64> = x.iter().map(|x| (-PI * a * x.cos()).exp() * (PI * a * x.sin()).sin()).collect();
        let n = xr.len() - 1;
        ax.texts.push((xr[n], yr[n], format!("$\\frac{{{a:.1}\\pi}}{{T}}$")));
        ax.lines.insert(0, grid_line(xr, yr));
    }
    ax.xlim = Some((-1.1, 1.1));
    ax.ylim = Some((-1.1, 1.1));
    ax.grid_type = Some(GridType::ZGrid);
    final_setup(ax, scaling);
}
