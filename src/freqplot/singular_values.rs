//! Singular value plots (`singular_values_response`, `singular_values_plot`
//! in `control/freqplot.py`).

use std::f64::consts::PI;

use crate::ctrlplot::{ControlPlot, Figure, Legend, Line, Scale, get_color};
use crate::error::{Error, Result};
use crate::frdata::FrequencyResponseData;
use crate::iosys::InputOutputSystem;
use crate::linalg::{Mat, c64, csingular_values};
use crate::lti::System;

use super::bode::{flag, to_responses};
use super::FrequencyResponseList;

/// Keyword arguments of [`singular_values_response`] / [`singular_values_plot`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SingularValuesOptions {
    /// Frequencies (rad/s) or 2-element limits.
    pub omega: Option<Vec<f64>>,
    /// Frequency limits.
    pub omega_limits: Option<(f64, f64)>,
    /// Number of frequency points.
    pub omega_num: Option<usize>,
    /// Default frequency range in Hz.
    pub hz: Option<bool>,
    /// Plot in dB (`freqplot.dB`).
    pub db: Option<bool>,
    /// Grid (`freqplot.grid`).
    pub grid: Option<bool>,
    /// Line colour.
    pub color: Option<String>,
    /// Line labels, one per trace.
    pub label: Option<Vec<String>>,
    /// Figure title.
    pub title: Option<String>,
    /// Show legend (`None`: when more than one label).
    pub show_legend: Option<bool>,
}

/// Purpose: Singular values of the frequency response (`singular_values_response`).
/// Rationale: SVD of the complex response matrix at every frequency; the result is an FRD with one input and one output per singular value, `plot_type = 'svplot'`, as python.
/// Reference: Req: SRS-FREQPLOT-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, singular_values_response
pub fn singular_values_response(
    syslist: &[System],
    opts: &SingularValuesOptions,
) -> Result<FrequencyResponseList> {
    let hz = opts.hz.unwrap_or(false);
    let refs: Vec<System> = syslist.to_vec();
    let resp = if refs.iter().all(|s| matches!(s, System::Frd(_))) {
        refs.iter()
            .map(|s| match s {
                System::Frd(f) if !f.has_ifunc() && opts.omega.is_none() && opts.omega_limits.is_none() => {
                    Ok(f.clone())
                }
                _ => Ok(to_responses(
                    std::slice::from_ref(s),
                    opts.omega.clone(),
                    opts.omega_limits,
                    opts.omega_num,
                    hz,
                )?
                .remove(0)),
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        to_responses(&refs, opts.omega.clone(), opts.omega_limits, opts.omega_num, hz)?
    };
    let mut out = Vec::new();
    for r in &resp {
        let (p, m) = (r.noutputs(), r.ninputs());
        let nw = r.omega.len();
        let k = p.min(m);
        let mut sigma = vec![vec![Vec::with_capacity(nw)]; k];
        for w in 0..nw {
            let a: Mat<c64> = Mat::from_fn(p, m, |i, j| r.fresp[i][j][w]);
            let s = csingular_values(a.as_ref())?;
            for (i, v) in s.into_iter().enumerate().take(k) {
                sigma[i][0].push(c64::new(v, 0.0));
            }
        }
        let mut f = FrequencyResponseData::new(sigma, r.omega.clone(), r.io.dt)?;
        f.io.outputs = (0..k).map(|i| format!("$\\sigma_{{{}}}$", i + 1)).collect();
        f.io.inputs = vec!["inputs".into()];
        f.io.name = r.io.name.clone();
        f.plot_type = Some("svplot".into());
        f.return_magphase = false;
        out.push(f);
    }
    Ok(FrequencyResponseList(out))
}

/// Purpose: Singular value plot (`singular_values_plot`).
/// Rationale: One log-log (or semilog dB) axes with every singular value curve per system, Nyquist-frequency markers for discrete systems, as python; the legacy `(sigma, omega)` return is [`singular_values_response`].
/// Reference: Req: SRS-FREQPLOT-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, singular_values_plot
pub fn singular_values_plot(data: &[System], opts: &SingularValuesOptions) -> Result<ControlPlot> {
    let responses = if data.iter().any(|s| !matches!(s, System::Frd(_))) {
        singular_values_response(data, opts)?.0
    } else {
        if let Some((a, b)) = opts.omega_limits {
            if b <= a {
                return Err(Error::Value(format!("invalid limits: omega_limits=({a}, {b})")));
            }
        }
        data.iter()
            .map(|s| match s {
                System::Frd(f) => f.clone(),
                _ => unreachable!(),
            })
            .collect()
    };
    singular_values_plot_responses(&responses, opts)
}

/// Plot already computed singular value responses (python
/// `singular_values_plot(response)`).
pub fn singular_values_plot_responses(
    responses: &[FrequencyResponseData],
    opts: &SingularValuesOptions,
) -> Result<ControlPlot> {
    let db = flag(opts.db, "freqplot.dB", false);
    let hz = flag(opts.hz, "freqplot.Hz", false);
    let grid = flag(opts.grid, "freqplot.grid", true);
    if let Some(l) = &opts.label {
        if l.len() != responses.len() {
            return Err(Error::Value("number of labels must match number of traces".into()));
        }
    }
    let mut fig = Figure::new(1, 1);
    let mut lines = vec![vec![Vec::new()]];
    let ax = &mut fig.axes[0][0];
    ax.xscale = Scale::Log;
    ax.yscale = if db { Scale::Linear } else { Scale::Log };
    for (idx, r) in responses.iter().enumerate() {
        let om: Vec<f64> = r.omega.iter().map(|w| if hz { w / (2.0 * PI) } else { *w }).collect();
        let color = get_color(opts.color.as_deref(), Some(idx), None);
        let label = opts.label.as_ref().map_or(r.io.name.clone(), |l| l[idx].clone());
        for (k, row) in r.fresp.iter().enumerate() {
            let y: Vec<f64> = row[0]
                .iter()
                .map(|s| if db { 20.0 * s.re.log10() } else { s.re })
                .collect();
            let lab = if k == 0 { label.clone() } else { format!("_{label}") };
            lines[0][0].push(ax.plot(Line::new(om.clone(), y, &lab, &color)));
        }
        if let Some(dt) = r.io.dt.sampling_time().filter(|_| r.isdtime(true)) {
            let f = if hz { 0.5 / dt } else { PI / dt };
            let mut l = Line::new(vec![f, f], vec![f64::NAN, f64::NAN], &format!("_nyq_freq_{}", r.io.name), &color);
            l.linestyle = "--".into();
            ax.plot(l);
        }
    }
    if let Some(lim) = opts.omega_limits {
        ax.xlim = Some(lim);
    }
    ax.grid = grid;
    ax.ylabel = if db { "Singular Values [dB]" } else { "Singular Values" }.into();
    ax.xlabel = if hz { "Frequency [Hz]" } else { "Frequency [rad/sec]" }.into();
    let vis: Vec<&Line> = ax.lines.iter().filter(|l| !l.label.starts_with('_')).collect();
    let labels: Vec<String> = vis.iter().map(|l| l.label.clone()).collect();
    if opts.show_legend == Some(true) || (opts.show_legend != Some(false) && labels.len() > 1) {
        ax.legend = Some(Legend {
            loc: "center right".into(),
            colors: vis.iter().map(|l| l.color.clone()).collect(),
            labels: labels.clone(),
        });
    }
    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| format!("Singular values for {}", labels.join(", ")));
    if !title.is_empty() {
        fig.suptitle = Some(title);
    }
    Ok(ControlPlot::new(fig, lines))
}
