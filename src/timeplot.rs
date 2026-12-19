//! Time response plots (port of `control/timeplot.py`).

use crate::config;
use crate::ctrlplot::{
    ControlPlot, Figure, Legend, Line, color_to_hex, make_legend_labels, process_ax_keyword,
    process_legend_keywords, process_line_labels, update_plot_title,
};
use crate::error::{Error, Result};
use crate::timeresp::{NdArray, TimeResponseData, TimeResponseDataOptions, TimeResponseList};

/// Purpose: Line properties (`{'color': ..., 'linestyle': ...}` dicts of python).
/// Rationale: Only the properties python-control's defaults use are modelled.
/// Reference: Req: SRS-TIMEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeplot.py, _timeplot_defaults
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LineProps {
    /// Colour.
    pub color: Option<String>,
    /// Line style.
    pub linestyle: Option<String>,
    /// Line width.
    pub linewidth: Option<f64>,
    /// Marker.
    pub marker: Option<String>,
}

impl LineProps {
    fn update(&mut self, o: &LineProps) {
        if o.color.is_some() {
            self.color.clone_from(&o.color);
        }
        if o.linestyle.is_some() {
            self.linestyle.clone_from(&o.linestyle);
        }
        if o.linewidth.is_some() {
            self.linewidth = o.linewidth;
        }
        if o.marker.is_some() {
            self.marker.clone_from(&o.marker);
        }
    }
    fn from_json(v: &serde_json::Value) -> LineProps {
        LineProps {
            color: v.get("color").and_then(|c| c.as_str()).map(str::to_string),
            linestyle: v.get("linestyle").and_then(|c| c.as_str()).map(str::to_string),
            linewidth: v.get("linewidth").and_then(|c| c.as_f64()),
            marker: v.get("marker").and_then(|c| c.as_str()).map(str::to_string),
        }
    }
}

fn props_from_config(key: &str) -> Vec<LineProps> {
    match config::get(key) {
        Some(serde_json::Value::Array(a)) => a.iter().map(LineProps::from_json).collect(),
        _ => vec![LineProps::default()],
    }
}

/// Purpose: `plot_inputs` argument: `False`, `True` or `'overlay'`.
/// Rationale: Typed form of python's bool-or-string argument.
/// Reference: Req: SRS-TIMEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeplot.py, time_response_plot
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotInputs {
    /// Do not plot inputs.
    False,
    /// Inputs on their own axes.
    True,
    /// Inputs overlaid on the output axes.
    Overlay,
}

/// Purpose: Keyword arguments of [`time_response_plot`].
/// Rationale: Defaults equal the python signature and `timeplot.*` config entries.
/// Reference: Req: SRS-TIMEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeplot.py, time_response_plot
#[derive(Debug, Clone, PartialEq)]
pub struct TimeResponsePlotOptions {
    /// Existing figure to draw on (python `ax`).
    pub ax: Option<Figure>,
    /// Input plotting (None = data's `plot_inputs`).
    pub plot_inputs: Option<PlotInputs>,
    /// Plot outputs.
    pub plot_outputs: bool,
    /// Inputs left, outputs right; traces stacked vertically.
    pub transpose: bool,
    /// Combine all traces in one row.
    pub overlay_traces: bool,
    /// Combine all signals in one axes.
    pub overlay_signals: bool,
    /// Prepend a zero to step inputs.
    pub add_initial_zero: bool,
    /// Line labels (one per trace or per trace/signal/(output,input)).
    pub label: Option<Vec<String>>,
    /// Trace labels.
    pub trace_labels: Option<Vec<String>>,
    /// Title (None = data title); `Some("")` suppresses.
    pub title: Option<String>,
    /// Relabel axes (deprecated in python).
    pub relabel: bool,
    /// `legend_loc` (Some(None) = python `False`).
    pub legend_loc: Option<Option<String>>,
    /// `legend_map`.
    pub legend_map: Option<Option<Vec<Vec<Option<String>>>>>,
    /// `show_legend`.
    pub show_legend: Option<bool>,
    /// Time axis label (None = `timeplot.time_label`).
    pub time_label: Option<String>,
    /// Properties for combined inputs.
    pub input_props: Option<Vec<LineProps>>,
    /// Properties for combined outputs.
    pub output_props: Option<Vec<LineProps>>,
    /// Properties for multiple traces.
    pub trace_props: Option<Vec<LineProps>>,
    /// Format applied to every line (python `*fmt`); disables the property cycles.
    pub fmt: Option<LineProps>,
    /// Extra line properties applied to all lines (python `**kwargs`).
    pub line_props: LineProps,
}

impl Default for TimeResponsePlotOptions {
    fn default() -> Self {
        TimeResponsePlotOptions {
            ax: None,
            plot_inputs: None,
            plot_outputs: true,
            transpose: false,
            overlay_traces: false,
            overlay_signals: false,
            add_initial_zero: true,
            label: None,
            trace_labels: None,
            title: None,
            relabel: true,
            legend_loc: None,
            legend_map: None,
            show_legend: None,
            time_label: None,
            input_props: None,
            output_props: None,
            trace_props: None,
            fmt: None,
            line_props: LineProps::default(),
        }
    }
}

fn make_line(x: Vec<f64>, y: Vec<f64>, label: &str, p: &LineProps) -> Line {
    let mut l = Line::new(x, y, label, &color_to_hex(p.color.as_deref().unwrap_or("C0")));
    if let Some(ls) = &p.linestyle {
        l.linestyle = ls.clone();
    }
    if let Some(w) = p.linewidth {
        l.linewidth = w;
    }
    if let Some(m) = &p.marker {
        l.marker = m.clone();
    }
    l
}

/// Purpose: Plot the time response of an input/output system.
/// Rationale: Computes the subplot layout, lines, labels, legends and title exactly as python-control and returns them as a [`ControlPlot`].
/// Reference: Req: SRS-TIMEPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeplot.py, time_response_plot
pub fn time_response_plot(data: &TimeResponseData, opts: &TimeResponsePlotOptions) -> Result<ControlPlot> {
    let ax_user = opts.ax.is_some();
    time_response_plot_impl(data, opts, opts.ax.clone(), ax_user)
}

/// Plot a list of responses as overlaid traces (python `TimeResponseList.plot`).
pub fn time_response_list_plot(list: &TimeResponseList, opts: &TimeResponsePlotOptions) -> Result<ControlPlot> {
    let mut fig = opts.ax.clone();
    let ax_user = fig.is_some();
    let mut lines: Option<Vec<Vec<Vec<usize>>>> = None;
    let mut last: Option<ControlPlot> = None;
    for (i, r) in list.iter().enumerate() {
        let mut o = opts.clone();
        o.label = opts.label.as_ref().and_then(|l| l.get(i)).map(|s| vec![s.clone()]);
        let c = time_response_plot_impl(r, &o, fig.take(), ax_user)?;
        match &mut lines {
            None => lines = Some(c.lines.clone()),
            Some(l) => {
                for (row, crow) in l.iter_mut().zip(&c.lines) {
                    for (cell, ccell) in row.iter_mut().zip(crow) {
                        cell.extend(ccell);
                    }
                }
            }
        }
        fig = Some(c.figure.clone());
        last = Some(c);
    }
    let last = last.ok_or_else(|| Error::Value("empty response list".into()))?;
    Ok(ControlPlot::new(last.figure, lines.unwrap_or_default()))
}

fn time_response_plot_impl(
    data: &TimeResponseData,
    opts: &TimeResponsePlotOptions,
    ax: Option<Figure>,
    ax_user: bool,
) -> Result<ControlPlot> {
    let time_label = opts
        .time_label
        .clone()
        .or_else(|| config::get_str("timeplot.time_label"))
        .unwrap_or_else(|| "Time [s]".into());
    let input_props = opts.input_props.clone().unwrap_or_else(|| props_from_config("timeplot.input_props"));
    let output_props = opts.output_props.clone().unwrap_or_else(|| props_from_config("timeplot.output_props"));
    let trace_props = opts.trace_props.clone().unwrap_or_else(|| props_from_config("timeplot.trace_props"));
    let (iprop_len, oprop_len, tprop_len) = (input_props.len().max(1), output_props.len().max(1), trace_props.len().max(1));

    let plot_inputs = opts.plot_inputs.unwrap_or(if data.plot_inputs { PlotInputs::True } else { PlotInputs::False });
    let pi = plot_inputs != PlotInputs::False;
    let pi_true = plot_inputs == PlotInputs::True;
    let overlay = plot_inputs == PlotInputs::Overlay;
    let plot_outputs = opts.plot_outputs;
    let ninputs = if pi { data.ninputs } else { 0 };
    let noutputs = if plot_outputs { data.noutputs } else { 0 };
    let ntraces = data.ntraces.max(1);
    if ninputs == 0 && noutputs == 0 {
        return Err(Error::Value("plot_inputs and plot_outputs both False; no data to plot".into()));
    } else if overlay && noutputs == 0 {
        return Err(Error::Value("can't overlay inputs with no outputs".into()));
    } else if pi && data.ninputs == 0 {
        return Err(Error::Value("input plotting requested but no inputs in time response data".into()));
    }
    let (ov_sig, ov_tr) = (opts.overlay_signals, opts.overlay_traces);
    let (mut nrows, noutput_axes, ninput_axes) = if overlay && !ov_sig {
        (ninputs.max(noutputs), 0, 0)
    } else if ov_sig {
        (
            plot_outputs as usize + pi_true as usize,
            if plot_outputs && pi_true { 1 } else { 0 },
            if pi_true { 1 } else { 0 },
        )
    } else {
        (noutputs + ninputs, if plot_outputs { noutputs } else { 0 }, if pi { ninputs } else { 0 })
    };
    let mut ncols = if ov_tr { 1 } else { ntraces };
    if opts.transpose {
        std::mem::swap(&mut nrows, &mut ncols);
    }
    let mut fig = process_ax_keyword(ax, (nrows, ncols))?;
    let lk = process_legend_keywords(
        opts.legend_loc.clone(),
        opts.legend_map.clone(),
        opts.show_legend,
        Some((nrows, ncols)),
        "center right",
    )?;
    let (legend_loc, mut legend_map, show_legend) = (lk.legend_loc, lk.legend_map, lk.show_legend);

    let omap = |i: usize, j: usize| -> (usize, usize) {
        let s = if ov_sig { 0 } else { i };
        let t = if ov_tr { 0 } else { j };
        if opts.transpose { (t, s + ninput_axes) } else { (s, t) }
    };
    let imap = |i: usize, j: usize| -> (usize, usize) {
        let s = noutput_axes + if ov_sig { 0 } else { i };
        let t = if ov_tr { 0 } else { j };
        if opts.transpose { (t, s - noutput_axes) } else { (s, t) }
    };
    let ny = data.y.reshape3(data.noutputs, ntraces)?;
    let nu = match (&data.u, pi) {
        (Some(u), true) => Some(u.reshape3(data.ninputs, ntraces)?),
        _ => None,
    };
    let mut out = vec![vec![Vec::<usize>::new(); ncols]; nrows];
    let trace_labels = opts.trace_labels.clone().filter(|l| !l.is_empty());
    let sysname = data.sysname.clone().unwrap_or_else(|| "None".into());
    let make_line_label = |si: usize, labels: &Option<Vec<String>>, ti: usize| -> String {
        let mut label = String::new();
        if ov_sig || overlay {
            label += labels.as_ref().map_or("", |l| l[si].as_str());
        }
        if (ov_tr && ntraces > 1) || trace_labels.is_some() {
            if !label.is_empty() {
                label += ", ";
            }
            if let Some(tl) = &trace_labels {
                label += &tl[ti];
            } else if let Some(tl) = &data.trace_labels {
                label += &tl[ti];
            } else {
                label += &format!("trace {ti}");
            }
        }
        if !label.is_empty() {
            label += ", ";
        }
        label += &sysname;
        label
    };
    let output_offset = fig.output_offset;
    let input_offset = fig.input_offset;
    let line_labels = process_line_labels(opts.label.as_deref(), ntraces, ninputs.max(noutputs), 2)?;
    for trace in 0..ntraces {
        for i in 0..noutputs {
            let label = match &line_labels {
                None => make_line_label(i, &data.output_labels, trace),
                Some(l) => l[trace][i][0].clone(),
            };
            let props = match &opts.fmt {
                None => {
                    let mut p = output_props[if ov_sig { (i + output_offset) % oprop_len } else { output_offset % oprop_len }].clone();
                    p.update(&trace_props[if ov_tr { trace % tprop_len } else { 0 }]);
                    p.update(&opts.line_props);
                    p
                }
                Some(f) => {
                    let mut p = f.clone();
                    p.update(&opts.line_props);
                    p
                }
            };
            let (r, c) = omap(i, trace);
            let ax = fig.ax_mut(r, c)?;
            let k = ax.plot(make_line(data.t.clone(), ny[i][trace].clone(), &label, &props));
            out[r][c].push(k);
        }
        for i in 0..ninputs {
            let label = match &line_labels {
                None => make_line_label(i, &data.input_labels, trace),
                Some(l) => l[trace][i][1].clone(),
            };
            let u = &nu.as_ref().ok_or_else(|| Error::Value("no input data".into()))?[i][trace];
            let is_step = data.ntraces > i
                && data.trace_types.as_ref().and_then(|t| t.get(i)).is_some_and(|t| t == "step");
            let (x, y) = if opts.add_initial_zero && is_step {
                (
                    std::iter::once(data.t[0]).chain(data.t.iter().copied()).collect(),
                    std::iter::once(0.0).chain(u.iter().copied()).collect(),
                )
            } else {
                (data.t.clone(), u.clone())
            };
            let props = match &opts.fmt {
                None => {
                    let mut p = input_props[if ov_sig { (i + input_offset) % iprop_len } else { input_offset % iprop_len }].clone();
                    p.update(&trace_props[if ov_tr { trace % tprop_len } else { 0 }]);
                    p.update(&opts.line_props);
                    p
                }
                Some(f) => {
                    let mut p = f.clone();
                    p.update(&opts.line_props);
                    p
                }
            };
            let (r, c) = imap(i, trace);
            let ax = fig.ax_mut(r, c)?;
            let k = ax.plot(make_line(x, y, &label, &props));
            out[r][c].push(k);
        }
    }
    fig.output_offset = (output_offset + if ov_sig { noutputs } else { 1 }) % oprop_len;
    fig.input_offset = (input_offset + if ov_sig { ninputs } else { 1 }) % iprop_len;

    if !opts.relabel {
        return Ok(ControlPlot::new(fig, out));
    }
    for col in 0..ncols {
        fig.ax_mut(nrows - 1, col)?.xlabel.clone_from(&time_label);
    }
    let overlaid_title = "Inputs, Outputs";
    let lbl = |l: &Option<Vec<String>>, i: usize| l.as_ref().map_or_else(String::new, |v| v[i].clone());
    if opts.transpose {
        if ov_sig && pi {
            let label = if overlay { overlaid_title } else { "Inputs" };
            for trace in 0..ntraces {
                let (r, c) = imap(0, trace);
                fig.ax_mut(r, c)?.ylabel = label.into();
            }
        } else {
            for i in 0..ninputs {
                let label = if overlay { overlaid_title.into() } else { lbl(&data.input_labels, i) };
                for trace in 0..ntraces {
                    let (r, c) = imap(i, trace);
                    fig.ax_mut(r, c)?.ylabel.clone_from(&label);
                }
            }
        }
        if ov_sig && plot_outputs {
            let label = if overlay { overlaid_title } else { "Outputs" };
            for trace in 0..ntraces {
                let (r, c) = omap(0, trace);
                fig.ax_mut(r, c)?.ylabel = label.into();
            }
        } else {
            for i in 0..noutputs {
                let label = if overlay { overlaid_title.into() } else { lbl(&data.output_labels, i) };
                for trace in 0..ntraces {
                    let (r, c) = omap(i, trace);
                    fig.ax_mut(r, c)?.ylabel.clone_from(&label);
                }
            }
        }
        if ntraces > 1 && !ov_tr {
            for trace in 0..ntraces {
                let ax = fig.ax_mut(trace, 0)?;
                let prefix = if let Some(tl) = &trace_labels {
                    tl[trace].clone()
                } else if let Some(tl) = &data.trace_labels {
                    tl[trace].clone()
                } else {
                    format!("Trace {trace}")
                };
                ax.ylabel = format!("{prefix}\n{}", ax.ylabel);
            }
        }
    } else {
        if ntraces > 1 && !ov_tr {
            for trace in 0..ntraces {
                let label = if let Some(tl) = &trace_labels {
                    tl[trace].clone()
                } else if let Some(tl) = &data.trace_labels {
                    tl[trace].clone()
                } else {
                    format!("Trace {trace}")
                };
                fig.ax_mut(0, trace)?.title = label;
            }
        }
        if ov_sig && plot_outputs {
            let (r, c) = omap(0, 0);
            fig.ax_mut(r, c)?.ylabel = "Outputs".into();
        } else {
            for i in 0..noutputs {
                let (r, c) = omap(i, 0);
                fig.ax_mut(r, c)?.ylabel = if overlay { overlaid_title.into() } else { lbl(&data.output_labels, i) };
            }
        }
        if ov_sig && pi {
            let (r, c) = imap(0, 0);
            fig.ax_mut(r, c)?.ylabel = if overlay { overlaid_title } else { "Inputs" }.into();
        } else {
            for i in 0..ninputs {
                let (r, c) = imap(i, 0);
                fig.ax_mut(r, c)?.ylabel = if overlay { overlaid_title.into() } else { lbl(&data.input_labels, i) };
            }
        }
    }

    if show_legend != Some(false) && legend_map.is_none() {
        let mut lm = vec![vec![None; ncols]; nrows];
        let loc = Some(legend_loc.clone());
        let last = ncols - 1;
        if opts.transpose {
            if (ov_sig || overlay) && ov_tr {
                if plot_outputs {
                    lm[0][ninput_axes] = loc.clone();
                }
                if pi_true {
                    lm[0][0] = loc.clone();
                }
            } else if ov_sig {
                if pi_true {
                    lm[0][0] = loc.clone();
                }
                if plot_outputs {
                    lm[0][ninput_axes] = loc.clone();
                }
            } else if overlay {
                for i in 0..ntraces {
                    lm[0][i] = loc.clone();
                }
            } else {
                lm[0][last] = loc.clone();
            }
        } else if (ov_sig || overlay) && ov_tr || ov_sig {
            if plot_outputs {
                lm[0][last] = loc.clone();
            }
            if pi_true {
                lm[noutput_axes][last] = loc.clone();
            }
        } else if overlay {
            for i in 0..ninputs.max(noutputs) {
                lm[i][last] = loc.clone();
            }
        } else {
            lm[0][last] = loc.clone();
        }
        legend_map = Some(lm);
    }
    let mut legend_arr = vec![vec![None::<Legend>; ncols]; nrows];
    if show_legend != Some(false) {
        if let Some(lm) = &legend_map {
            for i in 0..nrows {
                for j in 0..ncols {
                    let Some(Some(loc)) = lm.get(i).and_then(|r| r.get(j)) else { continue };
                    let ax = fig.ax_mut(i, j)?;
                    let mut labels: Vec<String> = ax.lines.iter().map(|l| l.label.clone()).collect();
                    let colors: Vec<String> = ax.lines.iter().map(|l| l.color.clone()).collect();
                    if line_labels.is_none() {
                        labels = make_legend_labels(&labels, overlay);
                    }
                    if show_legend == Some(true) || labels.len() > 1 {
                        let lg = Legend { loc: loc.clone(), labels, colors };
                        ax.legend = Some(lg.clone());
                        legend_arr[i][j] = Some(lg);
                    }
                }
            }
        }
    }

    if !ax_user && opts.title.is_none() {
        update_plot_title(data.title.as_deref(), &mut fig, "axes", true)?;
    } else if !ax_user {
        let t = opts.title.as_deref().filter(|t| !t.is_empty());
        update_plot_title(t, &mut fig, "axes", false)?;
    }
    let mut cplt = ControlPlot::new(fig, out);
    cplt.legend = legend_arr;
    Ok(cplt)
}

/// Purpose: Combine individual time responses into a multi-trace response.
/// Rationale: Stacks traces along the trace axis and builds trace labels/types as python does.
/// Reference: Req: SRS-TIMEPLOT-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeplot.py, combine_time_responses
pub fn combine_time_responses(
    response_list: &[TimeResponseData],
    trace_labels: Option<Vec<String>>,
    title: Option<String>,
) -> Result<TimeResponseData> {
    let base = response_list.first().ok_or_else(|| Error::Value("empty response list".into()))?;
    let title = title.or_else(|| base.title.clone());
    let mut ntraces = base.ntraces.max(1);
    let mut nstates = base.nstates;
    for r in &response_list[1..] {
        if r.t.len() != base.t.len() || r.t.iter().zip(&base.t).any(|(a, b)| (a - b).abs() > 1e-8 + 1e-5 * b.abs()) {
            return Err(Error::Value("all responses must have the same time vector".into()));
        }
        if base.ninputs != r.ninputs || base.noutputs != r.noutputs {
            return Err(Error::Value("all responses must have the same number of inputs, outputs, and states".into()));
        }
        if nstates != r.nstates {
            nstates = 0;
        }
        ntraces += r.ntraces.max(1);
    }
    let nt = base.t.len();
    let mut inputs = vec![vec![vec![0.0; nt]; ntraces]; base.ninputs];
    let mut outputs = vec![vec![vec![0.0; nt]; ntraces]; base.noutputs];
    let mut states = vec![vec![vec![0.0; nt]; ntraces]; nstates];
    let generate = trace_labels.is_none();
    let mut labels = match trace_labels {
        None => vec![],
        Some(l) if l.len() != ntraces => {
            return Err(Error::Value("number of trace labels does not match number of traces".into()));
        }
        Some(l) => l,
    };
    let mut trace_types: Vec<String> = vec![];
    let mut offset = 0;
    for r in response_list {
        let nr = r.ntraces.max(1);
        let y = r.y.reshape3(r.noutputs, nr)?;
        let u = match &r.u {
            Some(u) => Some(u.reshape3(r.ninputs, nr)?),
            None => None,
        };
        let x = match &r.x {
            Some(x) if nstates > 0 => Some(x.reshape3(r.nstates, nr)?),
            _ => None,
        };
        for k in 0..nr {
            for i in 0..base.noutputs {
                outputs[i][offset] = y[i][k].clone();
            }
            if let Some(u) = &u {
                for i in 0..base.ninputs {
                    inputs[i][offset] = u[i][k].clone();
                }
            }
            if let Some(x) = &x {
                for i in 0..nstates {
                    states[i][offset] = x[i][k].clone();
                }
            }
            if generate {
                if r.ntraces == 0 {
                    labels.push(r.title.clone().or_else(|| r.sysname.clone()).unwrap_or_else(|| "unknown".into()));
                } else if let Some(tl) = &r.trace_labels {
                    labels.push(tl[k].clone());
                } else {
                    labels.push(format!("{}, trace {k}", r.title.clone().unwrap_or_default()));
                }
            }
            offset += 1;
        }
        match &r.trace_types {
            Some(tt) if r.ntraces == 0 => trace_types.push(tt.first().cloned().unwrap_or_default()),
            Some(tt) => trace_types.extend(tt.iter().cloned()),
            None => trace_types.extend(std::iter::repeat_n(String::new(), nr)),
        }
    }
    TimeResponseData::new(
        base.t.clone(),
        NdArray::from_3d(&outputs)?,
        TimeResponseDataOptions {
            states: if nstates > 0 { Some(NdArray::from_3d(&states)?) } else { None },
            inputs: if base.ninputs > 0 { Some(NdArray::from_3d(&inputs)?) } else { None },
            output_labels: base.output_labels.clone(),
            input_labels: base.input_labels.clone(),
            state_labels: if nstates > 0 { base.state_labels.clone() } else { None },
            title,
            transpose: base.transpose,
            return_x: base.return_x,
            issiso: Some(base.issiso),
            squeeze: base.squeeze,
            sysname: base.sysname.clone(),
            trace_labels: Some(labels),
            trace_types: Some(trace_types),
            plot_inputs: base.plot_inputs,
            multi_trace: true,
            ..Default::default()
        },
    )
}
