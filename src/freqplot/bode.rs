//! Bode plots (`bode_plot` in `control/freqplot.py`).

use std::f64::consts::PI;

use crate::config;
use crate::ctrlplot::{ControlPlot, Figure, Legend, Line, Scale, get_color, make_legend_labels};
use crate::ctrlutil::unwrap;
use crate::error::{Error, Result};
use crate::frdata::FrequencyResponseData;
use crate::iosys::InputOutputSystem;
use crate::lti::{FrequencyResponseOptions, Lti, System, frequency_response_list};
use crate::margins::{MarginMethod, StabilityMarginsOptions, stability_margins};

/// Phase wrapping rule (python `wrap_phase`: `False`, `True` or a number).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WrapPhase {
    /// `False`: unwrap the phase (default).
    Unwrap,
    /// `True`: keep the phase in `[-180, 180)`.
    Wrap,
    /// Wrap at this angle (degrees if `deg`, else radians).
    At(f64),
}

/// How stability margins are shown (python `display_margins`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayMargins {
    /// No margins (default).
    #[default]
    Off,
    /// Margins written in the axes title (`True`).
    Title,
    /// Margins written inside the plot (`'overlay'`).
    Overlay,
}

/// Keyword arguments of [`bode_plot`]; `None` fields use `config.defaults`.
#[derive(Debug, Clone, PartialEq)]
pub struct BodePlotOptions {
    /// Frequencies (rad/s) or 2-element limits.
    pub omega: Option<Vec<f64>>,
    /// Frequency limits.
    pub omega_limits: Option<(f64, f64)>,
    /// Number of frequency points.
    pub omega_num: Option<usize>,
    /// Magnitude in dB (`freqplot.dB`).
    pub db: Option<bool>,
    /// Phase in degrees (`freqplot.deg`).
    pub deg: Option<bool>,
    /// Frequency in Hz (`freqplot.Hz`).
    pub hz: Option<bool>,
    /// Grid (`freqplot.grid`).
    pub grid: Option<bool>,
    /// Phase wrapping (`freqplot.wrap_phase`).
    pub wrap_phase: Option<WrapPhase>,
    /// Initial phase (degrees if `deg`).
    pub initial_phase: Option<f64>,
    /// Plot magnitude.
    pub plot_magnitude: bool,
    /// Plot phase (`None`: from data).
    pub plot_phase: Option<bool>,
    /// Overlay outputs in one row pair.
    pub overlay_outputs: bool,
    /// Overlay inputs in one column.
    pub overlay_inputs: bool,
    /// Margin display.
    pub display_margins: DisplayMargins,
    /// Margin computation method.
    pub margins_method: MarginMethod,
    /// Figure title (`None`: automatic; `Some("")` disables like `title=False`).
    pub title: Option<String>,
    /// Line labels, one per trace.
    pub label: Option<Vec<String>>,
    /// Magnitude axis label.
    pub magnitude_label: Option<String>,
    /// Phase axis label.
    pub phase_label: Option<String>,
    /// Show legend (`None`: when more than one label).
    pub show_legend: Option<bool>,
}

impl Default for BodePlotOptions {
    fn default() -> Self {
        BodePlotOptions {
            omega: None,
            omega_limits: None,
            omega_num: None,
            db: None,
            deg: None,
            hz: None,
            grid: None,
            wrap_phase: None,
            initial_phase: None,
            plot_magnitude: true,
            plot_phase: None,
            overlay_outputs: false,
            overlay_inputs: false,
            display_margins: DisplayMargins::Off,
            margins_method: MarginMethod::Best,
            title: None,
            label: None,
            magnitude_label: None,
            phase_label: None,
            show_legend: None,
        }
    }
}

/// Processed Bode data of one response (python `plot=False` return).
#[derive(Debug, Clone, PartialEq)]
pub struct BodeData {
    /// Magnitude `[out][in][k]` (absolute).
    pub mag: Vec<Vec<Vec<f64>>>,
    /// Phase `[out][in][k]` in radians after wrapping/unwrapping.
    pub phase: Vec<Vec<Vec<f64>>>,
    /// Frequencies (rad/s).
    pub omega: Vec<f64>,
}

pub(crate) fn flag(v: Option<bool>, key: &str, dflt: bool) -> bool {
    v.or_else(|| config::get_bool(key)).unwrap_or(dflt)
}

/// Evaluate systems (state space / transfer function) to responses; FRD
/// systems that are responses already are used as they are.
pub(crate) fn to_responses(
    data: &[System],
    omega: Option<Vec<f64>>,
    omega_limits: Option<(f64, f64)>,
    omega_num: Option<usize>,
    hz: bool,
) -> Result<Vec<FrequencyResponseData>> {
    if data.iter().any(|s| !matches!(s, System::Frd(_))) {
        let refs: Vec<&dyn Lti> = data.iter().map(|s| s as &dyn Lti).collect();
        frequency_response_list(
            &refs,
            &FrequencyResponseOptions { omega, omega_limits, omega_num, hz },
        )
    } else {
        if let Some((a, b)) = omega_limits {
            if b <= a {
                return Err(Error::Value(format!("invalid limits: omega_limits=({a}, {b})")));
            }
        }
        Ok(data
            .iter()
            .map(|s| match s {
                System::Frd(f) => f.clone(),
                _ => unreachable!(),
            })
            .collect())
    }
}

/// numpy/python `round` (half to even).
fn pyround(x: f64) -> f64 {
    x.round_ties_even()
}

/// Phase processing of `bode_plot` (initial phase, unwrap/wrap).
fn process_phase(
    resp: &FrequencyResponseData,
    deg: bool,
    wrap: WrapPhase,
    initial_phase: Option<f64>,
) -> Vec<Vec<Vec<f64>>> {
    let init = match initial_phase {
        None => {
            if wrap != WrapPhase::Wrap {
                -PI
            } else {
                0.0
            }
        }
        Some(p) => {
            if deg {
                p / 180.0 * PI
            } else {
                p
            }
        }
    };
    resp.phase()
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|mut ph| {
                    if !ph.is_empty() && (ph[0] - init).abs() > PI {
                        let s = 2.0 * PI * pyround((ph[0] - init) / (2.0 * PI));
                        ph.iter_mut().for_each(|p| *p -= s);
                    }
                    match wrap {
                        WrapPhase::Unwrap => unwrap(&ph, None),
                        WrapPhase::Wrap => ph,
                        WrapPhase::At(w) => {
                            let w = if deg { w * PI / 180.0 } else { w };
                            unwrap(&ph, None)
                                .into_iter()
                                .map(|p| p + 2.0 * PI * ((w - p) / (2.0 * PI)).ceil().max(0.0))
                                .collect()
                        }
                    }
                })
                .collect()
        })
        .collect()
}

/// Purpose: Bode magnitude/phase data (`bode_plot(..., plot=False)`).
/// Rationale: The legacy return of python separated from drawing: magnitude, processed phase (radians) and frequency per response.
/// Reference: Req: SRS-FREQPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, bode_plot
pub fn bode_data(data: &[System], opts: &BodePlotOptions) -> Result<Vec<BodeData>> {
    let hz = flag(opts.hz, "freqplot.Hz", false);
    let deg = flag(opts.deg, "freqplot.deg", true);
    let wrap = wrap_option(opts)?;
    let resp = to_responses(data, opts.omega.clone(), opts.omega_limits, opts.omega_num, hz)?;
    Ok(resp
        .iter()
        .map(|r| BodeData {
            mag: r.magnitude(),
            phase: process_phase(r, deg, wrap, opts.initial_phase),
            omega: r.omega.clone(),
        })
        .collect())
}

fn wrap_option(opts: &BodePlotOptions) -> Result<WrapPhase> {
    Ok(match opts.wrap_phase {
        Some(w) => w,
        None => match config::get("freqplot.wrap_phase") {
            Some(serde_json::Value::Bool(true)) => WrapPhase::Wrap,
            Some(serde_json::Value::Number(n)) => WrapPhase::At(n.as_f64().unwrap_or(0.0)),
            Some(serde_json::Value::Bool(false)) | None => WrapPhase::Unwrap,
            Some(v) => return Err(Error::Value(format!("wrap_phase must be bool or float: {v}"))),
        },
    })
}

/// python `'%.2f'`.
fn f2(x: f64) -> String {
    if x.is_infinite() {
        if x > 0.0 { "inf".into() } else { "-inf".into() }
    } else if x.is_nan() {
        "nan".into()
    } else {
        format!("{x:.2}")
    }
}

/// Purpose: Bode plot of one or more systems or frequency responses (`bode_plot`).
/// Rationale: Builds the backend-neutral figure of `ctrlplot` with the same subplot layout (magnitude/phase rows per output, columns per input, overlays), axis labels, Nyquist-frequency markers, margin annotations and titles as python.
/// Reference: Req: SRS-FREQPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, bode_plot
pub fn bode_plot(data: &[System], opts: &BodePlotOptions) -> Result<ControlPlot> {
    let db = flag(opts.db, "freqplot.dB", false);
    let deg = flag(opts.deg, "freqplot.deg", true);
    let hz = flag(opts.hz, "freqplot.Hz", false);
    let mut grid = flag(opts.grid, "freqplot.grid", true);
    if opts.display_margins != DisplayMargins::Off && opts.grid.is_none() {
        grid = false;
    }
    let wrap = wrap_option(opts)?;
    let freq_label = config::get_str("freqplot.freq_label")
        .unwrap_or_else(|| "Frequency [{units}]".into())
        .replace("{units}", if hz { "Hz" } else { "rad/s" });
    let magnitude_label = opts.magnitude_label.clone().unwrap_or_else(|| {
        config::get_str("freqplot.magnitude_label").unwrap_or_else(|| "Magnitude".into())
            + if db { " [dB]" } else { "" }
    });
    let phase_label = opts
        .phase_label
        .clone()
        .unwrap_or_else(|| if deg { "Phase [deg]" } else { "Phase [rad]" }.into());

    let resp = to_responses(data, opts.omega.clone(), opts.omega_limits, opts.omega_num, hz)?;
    if resp.is_empty() {
        return Err(Error::Value("no data to plot".into()));
    }
    let plot_phase = opts.plot_phase.unwrap_or(true);
    let plot_mag = opts.plot_magnitude;
    if !plot_mag && !plot_phase {
        return Err(Error::Value(
            "plot_magnitude and plot_phase both False; no data to plot".into(),
        ));
    }
    let ninputs = resp.iter().map(|r| r.ninputs()).max().unwrap_or(0);
    let noutputs = resp.iter().map(|r| r.noutputs()).max().unwrap_or(0);
    let (oo, oi) = (opts.overlay_outputs, opts.overlay_inputs);
    let per = usize::from(plot_mag) + usize::from(plot_phase);
    let (nrows, ncols) = match (oo, oi) {
        (true, true) => (per, 1),
        (true, false) => (per, ninputs),
        (false, true) => (noutputs * per, 1),
        (false, false) => (noutputs * per, ninputs),
    };
    let both = plot_mag && plot_phase;
    let cell = |i: usize, j: usize, phase: bool| -> (usize, usize) {
        let (r, c) = match (oo, oi) {
            (true, true) => (0, 0),
            (true, false) => (0, j),
            (false, true) => (i, 0),
            (false, false) => (i, j),
        };
        let r = if oo { 0 } else { r };
        if both {
            (r * 2 + usize::from(phase), c)
        } else {
            (r, c)
        }
    };
    let mut fig = Figure::new(nrows, ncols);
    let mut lines = vec![vec![Vec::new(); ncols]; nrows];
    if let Some(l) = &opts.label {
        if l.len() != resp.len() {
            return Err(Error::Value("number of labels must match number of traces".into()));
        }
    }
    let (mut gm_txt, mut pm_txt) = (Vec::new(), Vec::new());
    for (index, r) in resp.iter().enumerate() {
        let mag = r.magnitude();
        let phase = process_phase(r, deg, wrap, opts.initial_phase);
        let color = get_color(None, Some(index), None);
        let sysname = r.name().to_string();
        let om: Vec<f64> = r.omega.iter().map(|w| if hz { w / (2.0 * PI) } else { *w }).collect();
        let nyq = r
            .dt()
            .sampling_time()
            .filter(|_| r.isdtime(true))
            .map(|dt| if hz { 0.5 / dt } else { PI / dt });
        for i in 0..r.noutputs() {
            for j in 0..r.ninputs() {
                let label = match &opts.label {
                    Some(l) => l[index].clone(),
                    None => {
                        let mut s = String::new();
                        if noutputs > 1 && oo {
                            s += &r.output_labels()[i];
                        }
                        if ninputs > 1 && oi {
                            if !s.is_empty() {
                                s += ", ";
                            }
                            s += &r.input_labels()[j];
                        }
                        if !s.is_empty() {
                            s += ", ";
                        }
                        s + &sysname
                    }
                };
                if plot_mag {
                    let (rr, cc) = cell(i, j, false);
                    let y: Vec<f64> = mag[i][j]
                        .iter()
                        .map(|m| if db { 20.0 * m.log10() } else { *m })
                        .collect();
                    let ax = &mut fig.axes[rr][cc];
                    ax.xscale = Scale::Log;
                    ax.yscale = if db { Scale::Linear } else { Scale::Log };
                    ax.grid = grid;
                    lines[rr][cc].push(ax.plot(Line::new(om.clone(), y, &label, &color)));
                    if let Some(f) = nyq {
                        let mut l = Line::new(vec![f, f], vec![f64::NAN, f64::NAN], &format!("_nyq_mag_{sysname}"), &color);
                        l.linestyle = "--".into();
                        ax.plot(l);
                    }
                }
                if plot_phase {
                    let (rr, cc) = cell(i, j, true);
                    let y: Vec<f64> =
                        phase[i][j].iter().map(|p| if deg { p * 180.0 / PI } else { *p }).collect();
                    let ax = &mut fig.axes[rr][cc];
                    ax.xscale = Scale::Log;
                    ax.grid = grid;
                    lines[rr][cc].push(ax.plot(Line::new(om.clone(), y, &label, &color)));
                    if let Some(f) = nyq {
                        let mut l = Line::new(vec![f, f], vec![f64::NAN, f64::NAN], &format!("_nyq_phase_{sysname}"), &color);
                        l.linestyle = "--".into();
                        ax.plot(l);
                    }
                }
            }
        }
        if opts.display_margins != DisplayMargins::Off {
            if ninputs > 1 || noutputs > 1 {
                return Err(Error::NotImplemented(
                    "margins are not available for MIMO systems".into(),
                ));
            }
            if opts.display_margins == DisplayMargins::Overlay && resp.len() > 1 {
                return Err(Error::NotImplemented(
                    "display_margins='overlay' not supported for multi-trace plots".into(),
                ));
            }
            let m = stability_margins(
                r,
                &StabilityMarginsOptions { epsw: 0.0, method: opts.margins_method },
            )?;
            let (gm, pm) = (m.gm, m.pm);
            let (mut wcg, mut wcp) = (m.wpc, m.wgc);
            let k = r
                .omega
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - wcp).abs().partial_cmp(&(b.1 - wcp).abs()).unwrap_or(std::cmp::Ordering::Greater))
                .map_or(0, |x| x.0);
            let phase_limit = if phase[0][0].get(k).copied().unwrap_or(-1.0) >= 0.0 { 180.0 } else { -180.0 };
            if hz {
                wcg /= 2.0 * PI;
                wcp /= 2.0 * PI;
            }
            let pl = if deg { phase_limit } else { f64::to_radians(phase_limit) };
            let mk = |x: Vec<f64>, y: Vec<f64>, style: &str| {
                let mut l = Line::new(x, y, "_margin", "black");
                l.linestyle = style.into();
                l
            };
            if plot_mag {
                let (rr, cc) = cell(0, 0, false);
                let ax = &mut fig.axes[rr][cc];
                let one = if db { 0.0 } else { 1.0 };
                ax.plot(mk(vec![f64::NAN, f64::NAN], vec![one, one], ":"));
                if gm.is_finite() && !wcg.is_nan() {
                    ax.plot(mk(vec![wcg, wcg], vec![f64::NAN, f64::NAN], ":"));
                    let y = if db { vec![0.0, -20.0 * gm.log10()] } else { vec![1.0, 1.0 / gm] };
                    ax.plot(mk(vec![wcg, wcg], y, "-"));
                }
                if plot_phase && pm.is_finite() && !wcp.is_nan() {
                    ax.plot(mk(vec![wcp, wcp], vec![f64::NAN, f64::NAN], ":"));
                }
            }
            if plot_phase {
                let (rr, cc) = cell(0, 0, true);
                let ax = &mut fig.axes[rr][cc];
                ax.plot(mk(vec![f64::NAN, f64::NAN], vec![pl, pl], ":"));
                if pm.is_finite() && !wcp.is_nan() {
                    ax.plot(mk(vec![wcp, wcp], vec![f64::NAN, f64::NAN], ":"));
                    let top = if deg { phase_limit + pm } else { (phase_limit + pm).to_radians() };
                    ax.plot(mk(vec![wcp, wcp], vec![top, pl], "-"));
                }
                if plot_mag && gm.is_finite() && !wcg.is_nan() {
                    ax.plot(mk(vec![wcg, wcg], vec![f64::NAN, f64::NAN], ":"));
                }
            }
            let gmv = if db { 20.0 * gm.log10() } else { gm };
            let pmv = if deg { pm } else { pm.to_radians() };
            let unit = if hz { "Hz" } else { "rad/s" };
            let gtxt = format!("G.M.: {} {}\nFreq: {} {}", f2(gmv), if db { "dB " } else { "" }, f2(wcg), unit);
            let ptxt = format!("P.M.: {} {}\nFreq: {} {}", f2(pmv), if deg { "deg" } else { "rad" }, f2(wcp), unit);
            if opts.display_margins == DisplayMargins::Overlay {
                gm_txt.push(gtxt);
                pm_txt.push(ptxt);
            } else {
                let (rr, cc) = cell(0, 0, !plot_mag);
                let ax = &mut fig.axes[rr][cc];
                if !ax.title.is_empty() {
                    ax.title += "\n";
                }
                ax.title += &format!(
                    "{sysname}: Gm = {} {}(at {} {unit}), Pm = {} {} (at {} {unit})",
                    f2(gmv),
                    if db { "dB " } else { "" },
                    f2(wcg),
                    f2(pmv),
                    if deg { "deg" } else { "rad" },
                    f2(wcp)
                );
            }
        }
    }
    // Overlay margin text is placed at the lower left corner of the axes.
    for (t, ph) in gm_txt.iter().map(|t| (t, false)).chain(pm_txt.iter().map(|t| (t, true))) {
        if (ph && !plot_phase) || (!ph && !plot_mag) {
            continue;
        }
        let (rr, cc) = cell(0, 0, ph);
        let ax = &mut fig.axes[rr][cc];
        let (x0, _, y0, _) = ax.limits();
        ax.texts.push((x0, y0, t.clone()));
    }
    if let Some((a, b)) = opts.omega_limits {
        for row in fig.axes.iter_mut() {
            for ax in row.iter_mut() {
                ax.xlim = Some((a, b));
            }
        }
    }
    let r0 = &resp[0];
    for j in 0..ncols {
        if ((noutputs > 1 && !oo) || ninputs > 1) && !oi {
            fig.axes[0][j].title = format!("From {}", r0.input_labels()[j]);
        }
        fig.axes[nrows - 1][j].xlabel = freq_label.clone();
    }
    for i in 0..(if oo { 1 } else { noutputs }) {
        let to = if (noutputs > 1 || ninputs > 1) && !oo {
            format!("To {}\n", r0.output_labels()[i])
        } else {
            String::new()
        };
        if plot_mag {
            let (rr, cc) = cell(i, 0, false);
            fig.axes[rr][cc].ylabel = format!("{to}{magnitude_label}");
        }
        if plot_phase {
            let (rr, cc) = cell(i, 0, true);
            fig.axes[rr][cc].ylabel = format!("{}{phase_label}", if plot_mag { "" } else { &to });
        }
    }
    let mut sysnames: Vec<String> = Vec::new();
    for r in &resp {
        if !sysnames.contains(&r.io.name) {
            sysnames.push(r.io.name.clone());
        }
    }
    let title = opts.title.clone().unwrap_or_else(|| format!("Bode plot for {}", sysnames.join(", ")));
    if !title.is_empty() {
        fig.suptitle = Some(title);
    }
    if opts.show_legend != Some(false) {
        let ax = &mut fig.axes[0][ncols - 1];
        let vis: Vec<&Line> = ax.lines.iter().filter(|l| !l.label.starts_with('_')).collect();
        let labels = make_legend_labels(
            &vis.iter().map(|l| l.label.clone()).collect::<Vec<_>>(),
            opts.label.is_some(),
        );
        if opts.show_legend == Some(true) || labels.len() > 1 {
            ax.legend = Some(Legend {
                loc: "center right".into(),
                colors: vis.iter().map(|l| l.color.clone()).collect(),
                labels,
            });
        }
    }
    Ok(ControlPlot::new(fig, lines))
}

/// Purpose: Alias `bode` of [`bode_plot`].
/// Rationale: Python exports `bode = bode_plot` (MATLAB name).
/// Reference: Req: SRS-FREQPLOT-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, bode
pub fn bode(data: &[System], opts: &BodePlotOptions) -> Result<ControlPlot> {
    bode_plot(data, opts)
}
