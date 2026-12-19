//! Nyquist response and plot (`nyquist_response`, `nyquist_plot` in
//! `control/freqplot.py`).

use std::f64::consts::PI;

use crate::config;
use crate::ctrlplot::{ControlPlot, Figure, Legend, Line, add_arrows_to_line2d, get_color};
use crate::ctrlutil::unwrap;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::{c64, linspace};
use crate::lti::{Lti, System, default_frequency_range};

/// Indentation direction around imaginary-axis poles (`indent_direction`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndentDirection {
    /// Indent to the right (default).
    Right,
    /// Indent to the left.
    Left,
    /// No indentation.
    None,
}

impl IndentDirection {
    /// Parse python's string value.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "right" => Ok(Self::Right),
            "left" => Ok(Self::Left),
            "none" => Ok(Self::None),
            _ => Err(Error::Value("unknown value for indent_direction".into())),
        }
    }
}

/// Keyword arguments of [`nyquist_response`]; `None` uses `config.defaults`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NyquistResponseOptions {
    /// Frequencies (rad/s) or 2-element limits.
    pub omega: Option<Vec<f64>>,
    /// Frequency limits.
    pub omega_limits: Option<(f64, f64)>,
    /// Number of frequency points.
    pub omega_num: Option<usize>,
    /// Keep the contour in the result's iteration (python `return_contour`).
    pub return_contour: bool,
    /// Indentation radius (`nyquist.indent_radius`).
    pub indent_radius: Option<f64>,
    /// Encirclement threshold (`nyquist.encirclement_threshold`).
    pub encirclement_threshold: Option<f64>,
    /// Indentation direction (`nyquist.indent_direction`); explicit values override the pole-side rule.
    pub indent_direction: Option<IndentDirection>,
    /// Points used for an indentation (`nyquist.indent_points`).
    pub indent_points: Option<usize>,
}

/// Purpose: Nyquist response of one system (`NyquistResponseData`).
/// Rationale: Holds the encirclement count, the (indented) contour and the response on it; python's tuple unpacking is `count` (and `contour` with `return_contour`).
/// Reference: Req: SRS-FREQPLOT-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, NyquistResponseData
#[derive(Debug, Clone, PartialEq)]
pub struct NyquistResponseData {
    /// Number of encirclements of -1 (counterclockwise negative).
    pub count: i64,
    /// Contour in the s-plane (continuous) or z-plane (discrete).
    pub contour: Vec<c64>,
    /// System response on the contour.
    pub response: Vec<c64>,
    /// Timebase.
    pub dt: Timebase,
    /// System name.
    pub sysname: String,
    /// Whether the contour is part of the unpacked result.
    pub return_contour: bool,
}

impl NyquistResponseData {
    /// Number of unpacked items (python `len`).
    pub fn len(&self) -> usize {
        if self.return_contour { 2 } else { 1 }
    }
    /// Always false (there is at least the count).
    pub fn is_empty(&self) -> bool {
        false
    }
    /// Plot this response.
    pub fn plot(&self, opts: &NyquistPlotOptions) -> Result<ControlPlot> {
        nyquist_plot_responses(std::slice::from_ref(self), opts)
    }
}

/// Purpose: List of Nyquist responses (`NyquistResponseList`).
/// Rationale: A `Vec` newtype with python's `plot()` method.
/// Reference: Req: SRS-FREQPLOT-013, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, NyquistResponseList
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NyquistResponseList(pub Vec<NyquistResponseData>);

impl std::ops::Deref for NyquistResponseList {
    type Target = Vec<NyquistResponseData>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl NyquistResponseList {
    /// Plot all responses in one figure.
    pub fn plot(&self, opts: &NyquistPlotOptions) -> Result<ControlPlot> {
        nyquist_plot_responses(&self.0, opts)
    }
}

fn eval_points(sys: &System, pts: &[c64]) -> Result<Vec<c64>> {
    Ok(sys.call(pts)?.iter().map(|m| m[(0, 0)]).collect())
}

fn is_close0(x: f64) -> bool {
    x.abs() <= 1e-8
}

/// Purpose: Nyquist response with indentation and encirclement count (`nyquist_response`).
/// Rationale: Same contour construction as python: zero-start frequency grid with `feature_periphery_decades=2`, indentation around imaginary-axis poles (log-mapped for discrete systems), encirclements from the unwrapped phase of `1 + L`.
/// Constraints: SISO only (`MimoNotImplemented`); python warnings are not emitted.
/// Reference: Req: SRS-FREQPLOT-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, nyquist_response
pub fn nyquist_response(
    syslist: &[System],
    opts: &NyquistResponseOptions,
) -> Result<NyquistResponseList> {
    let omega_num_given = opts.omega_num.is_some();
    let omega_num = opts
        .omega_num
        .or_else(|| config::get_f64("freqplot.number_of_samples").map(|x| x as usize))
        .unwrap_or(1000);
    let indent_radius = opts
        .indent_radius
        .or_else(|| config::get_f64("nyquist.indent_radius"))
        .unwrap_or(1e-4);
    let indent_points = opts
        .indent_points
        .or_else(|| config::get_f64("nyquist.indent_points").map(|x| x as usize))
        .unwrap_or(200);
    let indent_direction_arg = opts.indent_direction.is_some();
    let indent_direction = match opts.indent_direction {
        Some(d) => d,
        None => IndentDirection::parse(
            &config::get_str("nyquist.indent_direction").unwrap_or_else(|| "right".into()),
        )?,
    };
    let (mut omega_in, mut limits) = (opts.omega.clone(), opts.omega_limits);
    if omega_in.is_none() || limits.is_none() {
        if let Some(w) = &omega_in {
            if w.len() == 2 && limits.is_none() {
                limits = Some((w[0], w[1]));
                omega_in = None;
            }
        }
    }
    let (mut omega, given) = match (omega_in, limits) {
        (Some(w), _) => (w, true),
        (None, Some((a, b))) => (crate::linalg::logspace(a.log10(), b.log10(), omega_num), true),
        (None, None) => {
            let refs: Vec<&dyn Lti> = syslist.iter().map(|s| s as &dyn Lti).collect();
            (default_frequency_range(&refs, false, Some(omega_num), Some(2.0))?, false)
        }
    };
    if !given {
        if omega_num_given {
            omega[0] = 0.0;
        } else {
            let mut w = linspace(0.0, omega[0], indent_points);
            w.extend_from_slice(&omega[1..]);
            omega = w;
        }
    }
    let mut out = Vec::new();
    for (idx, sys) in syslist.iter().enumerate() {
        if !sys.issiso() {
            return Err(Error::MimoNotImplemented(
                "Nyquist plot currently only supports SISO systems.".into(),
            ));
        }
        let mut omega_sys = match sys {
            System::Frd(f) if !f.has_ifunc() && !given => f.omega.clone(),
            _ => omega.clone(),
        };
        let dt = sys.dt();
        let dtv = dt.sampling_time().filter(|_| sys.isdtime(true));
        if let Some(dt) = dtv {
            let nyq = PI / dt;
            if !given {
                omega_sys.retain(|&w| w < nyq);
                omega_sys.push(nyq);
            }
        }
        let mut contour: Vec<c64> = omega_sys.iter().map(|&w| c64::new(0.0, w)).collect();
        let is_lin = !matches!(sys, System::Frd(_));
        if is_lin && indent_direction != IndentDirection::None {
            let splane_poles: Vec<c64> = if let Some(dt) = dtv {
                sys.poles()?
                    .into_iter()
                    .filter(|p| !is_close0(p.norm()))
                    .map(|p| p.ln() / dt)
                    .collect()
            } else {
                sys.poles()?
            };
            for p in splane_poles.clone() {
                if p.im < 0.0 || p.re.abs() > indent_radius || given {
                    continue;
                }
                let below: Vec<usize> = (0..contour.len())
                    .filter(|&k| contour[k].im - p.im.abs() < -indent_radius)
                    .collect();
                let (first, start) = match below.last() {
                    Some(&k) => (k, p.im - indent_radius),
                    None => (0, 0.0),
                };
                let last = (0..contour.len())
                    .find(|&k| contour[k].im - p.im.abs() > indent_radius)
                    .ok_or_else(|| Error::Value("indentation exceeds frequency range".into()))?;
                let mut nc: Vec<c64> = contour[..=first].to_vec();
                nc.extend(
                    linspace(start, p.im + indent_radius, indent_points)
                        .into_iter()
                        .map(|w| c64::new(0.0, w)),
                );
                nc.extend_from_slice(&contour[last..]);
                contour = nc;
            }
            if !splane_poles.is_empty() {
                for s in contour.iter_mut() {
                    let p = *splane_poles
                        .iter()
                        .min_by(|a, b| (*a - *s).norm().partial_cmp(&(*b - *s).norm()).unwrap())
                        .unwrap();
                    if (*s - p).norm() < indent_radius {
                        let d = *s - p;
                        let offset = (indent_radius.powi(2) - d.im.powi(2)).sqrt() - d.re;
                        let right = if indent_direction_arg {
                            indent_direction == IndentDirection::Right
                        } else {
                            p.re < 0.0 || (p.re == 0.0 && indent_direction == IndentDirection::Right)
                        };
                        if right {
                            *s += offset;
                        } else {
                            *s -= offset;
                        }
                    }
                }
            }
        }
        let contour: Vec<c64> = match dtv {
            Some(dt) => contour.iter().map(|s| (s * dt).exp()).collect(),
            None => contour,
        };
        if is_lin {
            let poles = sys.poles()?;
            if poles.iter().any(|p| contour.contains(p)) {
                return Err(Error::Value("attempt to evaluate at a pole; indent required".into()));
            }
        }
        let resp = eval_points(sys, &contour)?;
        let ph: Vec<f64> = resp.iter().map(|r| (r + 1.0).arg()).collect();
        let phase: Vec<f64> = unwrap(&ph, None).into_iter().map(|x| -x).collect();
        let enc: f64 = phase.windows(2).map(|w| w[1] - w[0]).sum::<f64>() / PI;
        let count = enc.round_ties_even() as i64;
        let sysname = if sys.name().is_empty() { format!("Unknown-{idx}") } else { sys.name().to_string() };
        out.push(NyquistResponseData {
            count,
            contour,
            response: resp,
            dt,
            sysname,
            return_contour: opts.return_contour,
        });
    }
    Ok(NyquistResponseList(out))
}

/// Keyword arguments of [`nyquist_plot`]; `None` uses `config.defaults`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NyquistPlotOptions {
    /// Response computation options (used when given systems).
    pub response: NyquistResponseOptions,
    /// Label every n-th frequency point (0 = off).
    pub label_freq: usize,
    /// Line colour.
    pub color: Option<String>,
    /// Line labels, one per trace.
    pub label: Option<Vec<String>>,
    /// Figure title.
    pub title: Option<String>,
    /// Draw the unit circle.
    pub unit_circle: bool,
    /// Complementary sensitivity circles.
    pub mt_circles: Option<Vec<f64>>,
    /// Sensitivity circles.
    pub ms_circles: Option<Vec<f64>>,
    /// Arrow positions as fractions of the curve (`None`: `nyquist.arrows` evenly spaced).
    pub arrows: Option<Vec<f64>>,
    /// Maximum curve magnitude (`nyquist.max_curve_magnitude`).
    pub max_curve_magnitude: Option<f64>,
    /// Blend fraction (`nyquist.blend_fraction`).
    pub blend_fraction: Option<f64>,
    /// Maximum primary/mirror offset (`nyquist.max_curve_offset`).
    pub max_curve_offset: Option<f64>,
    /// Draw the mirror image (default true).
    pub mirror: Option<bool>,
    /// Start marker (`nyquist.start_marker`, empty disables).
    pub start_marker: Option<String>,
    /// Show legend (`None`: when more than one label).
    pub show_legend: Option<bool>,
}

/// Arc-length based offset of the scaled curve segments (`_compute_curve_offset`).
pub(crate) fn compute_curve_offset(resp: &[c64], mask: &[bool], max_offset: f64) -> Vec<f64> {
    let n = resp.len();
    let s_total: f64 = resp.windows(2).map(|w| (w[1] - w[0]).norm()).sum();
    let mut offset = vec![0.0; n];
    let mut arclen = vec![0.0; n];
    let mut i = 0;
    while i < n {
        while i < n && mask[i] {
            i += 1;
            if i == n {
                break;
            }
            arclen[i] = arclen[i - 1] + (resp[i] - resp[i - 1]).norm();
        }
        if i == n {
            break;
        }
        let seg_start = i;
        while i < n && !mask[i] {
            i += 1;
            if i == n {
                break;
            }
            arclen[i] = arclen[i - 1] + (resp[i] - resp[i - 1]).norm();
        }
        if i == n {
            break;
        }
        let seg_end = i;
        let s_seg = arclen[seg_end - 1] - arclen[seg_start];
        for k in seg_start..seg_end {
            offset[k] = max_offset * s_seg / s_total * (PI * (arclen[k] - arclen[seg_start]) / s_seg).sin();
        }
    }
    offset
}

/// Power of 1000 of a number (`get_pow1000`).
pub fn get_pow1000(num: f64) -> i32 {
    if num == 0.0 {
        return 0;
    }
    (num.abs().log10() / 3.0).floor() as i32
}

/// SI prefix for a power of 1000 (`gen_prefix`).
pub fn gen_prefix(pow1000: i32) -> Result<&'static str> {
    const P: [&str; 17] = ["Y", "Z", "E", "P", "T", "G", "M", "k", "", "m", "$\\mu$", "n", "p", "f", "a", "z", "y"];
    if !(-8..=8).contains(&pow1000) {
        return Err(Error::Value("Value is out of the range covered by the SI prefixes.".into()));
    }
    Ok(P[(8 - pow1000) as usize])
}

fn masked(v: &[f64], mask: &[bool]) -> Vec<f64> {
    v.iter().zip(mask).map(|(x, m)| if *m { f64::NAN } else { *x }).collect()
}

/// Purpose: Nyquist plot of responses (`nyquist_plot` given response data).
/// Rationale: Same curve processing as python: large values are blended onto a circle of radius `max_curve_magnitude`, scaled parts are drawn with the secondary style and offset along their arc length, mirror image, arrows, start marker, -1 marker and optional unit/M circles.
/// Reference: Req: SRS-FREQPLOT-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, nyquist_plot
pub fn nyquist_plot_responses(
    responses: &[NyquistResponseData],
    opts: &NyquistPlotOptions,
) -> Result<ControlPlot> {
    let g = |k: &str, d: f64| config::get_f64(k).unwrap_or(d);
    let max_mag = opts.max_curve_magnitude.unwrap_or_else(|| g("nyquist.max_curve_magnitude", 15.0));
    let blend = opts.blend_fraction.unwrap_or_else(|| g("nyquist.blend_fraction", 0.15));
    let max_off = opts.max_curve_offset.unwrap_or_else(|| g("nyquist.max_curve_offset", 0.02));
    let start_marker = opts
        .start_marker
        .clone()
        .unwrap_or_else(|| config::get_str("nyquist.start_marker").unwrap_or_else(|| "o".into()));
    if !(0.0..=1.0).contains(&blend) {
        return Err(Error::Value("blend_fraction must be between 0 and 1".into()));
    }
    let arrow_pos = match &opts.arrows {
        Some(a) => {
            let mut a = a.clone();
            a.sort_by(|x, y| x.partial_cmp(y).unwrap());
            a
        }
        None => {
            let n = g("nyquist.arrows", 3.0) as usize;
            (0..n).map(|k| 0.5 / n as f64 + k as f64 / n as f64).collect()
        }
    };
    if let Some(l) = &opts.label {
        if l.len() != responses.len() {
            return Err(Error::Value("number of labels must match number of traces".into()));
        }
    }
    let blend_start = (1.0 - blend) * max_mag;
    let mut fig = Figure::new(1, 1);
    let mut lines = vec![vec![Vec::new()]];
    let ax = &mut fig.axes[0][0];
    for (idx, r) in responses.iter().enumerate() {
        let mut resp = r.response.clone();
        let splane: Vec<c64> = match r.dt.sampling_time().filter(|_| r.dt.is_discrete()) {
            Some(dt) => r.contour.iter().map(|z| z.ln() / dt).collect(),
            None => r.contour.clone(),
        };
        let n = resp.len();
        let reg: Vec<bool> = (0..n)
            .map(|k| resp[k].norm() > blend_start || !is_close0(splane[k].re))
            .collect();
        let scale: Vec<bool> = (0..n)
            .map(|k| !reg[k] && !reg[(k + 1).min(n - 1)] && !reg[k.saturating_sub(1)])
            .collect();
        let rescale: Vec<bool> = resp.iter().map(|x| x.norm() > blend_start).collect();
        for k in 0..n {
            if rescale[k] {
                let a = resp[k].norm();
                let u = resp[k] / a;
                resp[k] = if blend_start == max_mag {
                    u * max_mag
                } else {
                    u * (blend_start + (max_mag - blend_start) * (a - blend_start) / (a + max_mag - 2.0 * blend_start))
                };
            }
        }
        let label = opts.label.as_ref().map_or(r.sysname.clone(), |l| l[idx].clone());
        let color = get_color(opts.color.as_deref(), Some(idx), None);
        let re: Vec<f64> = resp.iter().map(|c| c.re).collect();
        let im: Vec<f64> = resp.iter().map(|c| c.im).collect();
        let (xr, yr) = (masked(&re, &reg), masked(&im, &reg));
        lines[0][0].push(ax.plot(Line::new(xr.clone(), yr.clone(), &label, &color)));
        let off = compute_curve_offset(&resp, &scale, max_off);
        let (xs, ys) = (masked(&re, &scale), masked(&im, &scale));
        let has_scl = xs.iter().any(|x| !x.is_nan());
        if has_scl {
            let mut l = Line::new(
                xs.iter().zip(&off).map(|(x, o)| x * (1.0 + o)).collect(),
                ys.iter().zip(&off).map(|(y, o)| y * (1.0 + o)).collect(),
                "_scaled",
                &color,
            );
            l.linestyle = "-.".into();
            lines[0][0].push(ax.plot(l));
        }
        let xo: Vec<f64> = (0..n).map(|k| if reg[k] { re[k] * (1.0 + off[k]) } else { re[k] }).collect();
        let yo: Vec<f64> = (0..n).map(|k| if reg[k] { im[k] * (1.0 + off[k]) } else { im[k] }).collect();
        let mut l = Line::new(xo, yo, "_arrows", &color);
        l.linestyle = String::new();
        let li = ax.plot(l);
        add_arrows_to_line2d(ax, li, &arrow_pos, 1)?;
        if opts.mirror != Some(false) {
            let mut l = Line::new(xr.clone(), yr.iter().map(|y| -y).collect(), "_mirror", &color);
            l.linestyle = "--".into();
            lines[0][0].push(ax.plot(l));
            if has_scl {
                let mut l = Line::new(
                    xs.iter().zip(&off).map(|(x, o)| x * (1.0 - o)).collect(),
                    ys.iter().zip(&off).map(|(y, o)| -y * (1.0 - o)).collect(),
                    "_mirror_scaled",
                    &color,
                );
                l.linestyle = ":".into();
                lines[0][0].push(ax.plot(l));
            }
            let xo: Vec<f64> = (0..n).map(|k| if reg[k] { re[k] * (1.0 - off[k]) } else { re[k] }).collect();
            let yo: Vec<f64> = (0..n).map(|k| -(if reg[k] { im[k] * (1.0 - off[k]) } else { im[k] })).collect();
            let mut l = Line::new(xo, yo, "_arrows_mirror", &color);
            l.linestyle = String::new();
            let li = ax.plot(l);
            add_arrows_to_line2d(ax, li, &arrow_pos, -1)?;
        }
        if !start_marker.is_empty() && n > 0 {
            let mut l = Line::new(vec![re[0]], vec![im[0]], "_start", &color);
            l.linestyle = String::new();
            l.marker = start_marker.clone();
            lines[0][0].push(ax.plot(l));
        }
        let mut l = Line::new(vec![-1.0], vec![0.0], "_critical", "red");
        l.linestyle = String::new();
        l.marker = "+".into();
        ax.plot(l);
        let th = linspace(0.0, 2.0 * PI, 100);
        let circ = |cx: f64, r: f64, lab: &str| {
            let mut l = Line::new(
                th.iter().map(|t| cx + r * t.cos()).collect(),
                th.iter().map(|t| r * t.sin()).collect(),
                lab,
                "black",
            );
            l.linestyle = "--".into();
            l.linewidth = 1.0;
            l
        };
        if opts.unit_circle {
            ax.plot(circ(0.0, 1.0, "_unit_circle"));
        }
        for ms in opts.ms_circles.iter().flatten() {
            let l = circ(-1.0, 1.0 / ms, "_ms_circle");
            ax.texts.push((l.xdata[15], l.ydata[15], crate::iosys::py_float(*ms)));
            ax.plot(l);
        }
        for mt in opts.mt_circles.iter().flatten() {
            if *mt != 1.0 {
                let c = -mt * mt / (mt * mt - 1.0);
                let rr = mt / (mt * mt - 1.0);
                let l = circ(c, rr, "_mt_circle");
                ax.texts.push((l.xdata[15], l.ydata[15], crate::iosys::py_float(*mt)));
                ax.plot(l);
            } else {
                let (_, _, y0, y1) = ax.limits();
                let mut l = Line::new(vec![-0.5, -0.5], vec![y0, y1], "_mt_circle", "black");
                l.linestyle = "--".into();
                ax.texts.push((-0.5, y0 + (y1 - y0) * 15.0 / 99.0, "1".into()));
                ax.plot(l);
            }
        }
        if opts.label_freq > 0 {
            let om: Vec<f64> = splane.iter().filter(|s| s.re == 0.0).map(|s| s.im).collect();
            for (k, w) in om.iter().enumerate().step_by(opts.label_freq) {
                if k >= n {
                    break;
                }
                let f = w / (2.0 * PI);
                let p = get_pow1000(f).clamp(-8, 8);
                let txt = format!(" {} {}Hz", (f / 1000f64.powi(p)).round_ties_even() as i64, gen_prefix(p)?);
                ax.texts.push((re[k], im[k], txt));
            }
        }
    }
    ax.xlabel = "Real axis".into();
    ax.ylabel = "Imaginary axis".into();
    ax.grid = true;
    let vis: Vec<&Line> = ax.lines.iter().filter(|l| !l.label.starts_with('_')).collect();
    if opts.show_legend == Some(true) || (opts.show_legend != Some(false) && vis.len() > 1) {
        ax.legend = Some(Legend {
            loc: "upper right".into(),
            labels: vis.iter().map(|l| l.label.clone()).collect(),
            colors: vis.iter().map(|l| l.color.clone()).collect(),
        });
    }
    let names: Vec<String> = responses.iter().map(|r| r.sysname.clone()).collect();
    let title = opts.title.clone().unwrap_or_else(|| format!("Nyquist plot for {}", names.join(", ")));
    if !title.is_empty() {
        fig.suptitle = Some(title);
    }
    Ok(ControlPlot::new(fig, lines))
}

/// Purpose: Nyquist plot of systems (`nyquist_plot`).
/// Rationale: Computes [`nyquist_response`] and draws it with [`nyquist_plot_responses`].
/// Reference: Req: SRS-FREQPLOT-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, nyquist_plot
pub fn nyquist_plot(data: &[System], opts: &NyquistPlotOptions) -> Result<ControlPlot> {
    let r = nyquist_response(data, &opts.response)?;
    nyquist_plot_responses(&r, opts)
}

/// Purpose: Alias `nyquist` of [`nyquist_plot`].
/// Rationale: Python exports `nyquist = nyquist_plot`.
/// Reference: Req: SRS-FREQPLOT-010, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, nyquist
pub fn nyquist(data: &[System], opts: &NyquistPlotOptions) -> Result<ControlPlot> {
    nyquist_plot(data, opts)
}
