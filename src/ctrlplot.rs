//! Shared plotting infrastructure (port of `control/ctrlplot.py`).
//!
//! Plot functions in control_rs compute a backend-neutral [`Figure`]
//! (axes, lines, titles, legends) and return it inside a [`ControlPlot`].
//! Rendering to SVG/PNG with `plotters` is available under the `plot`
//! cargo feature ([`Figure::save_svg`], [`Figure::save_png`]).

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::iosys::Timebase;

/// Purpose: matplotlib default colour cycle (`axes.prop_cycle`), used to colour traces like python-control.
/// Rationale: Line colours are part of the returned data, so the same cycle as matplotlib is used.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _get_color
pub const COLOR_CYCLE: [&str; 10] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
];

// ---------------------------------------------------------------------------
// rcParams

/// Purpose: Default font-size parameters for control plots (`rcParams_default`).
/// Rationale: Kept as string pairs exactly as python-control lists them.
/// Reference: Req: SRS-CTRLPLOT-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, rcParams_default
pub const RCPARAMS_DEFAULT: [(&str, &str); 6] = [
    ("axes.labelsize", "small"),
    ("axes.titlesize", "small"),
    ("figure.titlesize", "medium"),
    ("legend.fontsize", "x-small"),
    ("xtick.labelsize", "small"),
    ("ytick.labelsize", "small"),
];

fn rc_from_config() -> BTreeMap<String, String> {
    match crate::config::get("ctrlplot.rcParams") {
        Some(serde_json::Value::Object(m)) => m
            .into_iter()
            .map(|(k, v)| (k, v.as_str().map_or_else(|| v.to_string(), str::to_string)))
            .collect(),
        _ => RCPARAMS_DEFAULT.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
    }
}

fn rc_to_config(m: &BTreeMap<String, String>) {
    let obj: serde_json::Map<String, serde_json::Value> =
        m.iter().map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone()))).collect();
    let _ = crate::config::set_defaults("ctrlplot", &[("rcParams", serde_json::Value::Object(obj))]);
}

/// Purpose: Access the `rcParams` dictionary used by all control plots.
/// Rationale: Python aliases `config.defaults['ctrlplot.rcParams']`; Rust returns a snapshot of that config entry, mutated through [`set_rcParam`].
/// Reference: Req: SRS-CTRLPLOT-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, rcParams
#[allow(non_snake_case)]
pub fn rcParams() -> BTreeMap<String, String> {
    rc_from_config()
}

/// Purpose: Set one entry of the control-plot `rcParams` (python `ct.rcParams[key] = value`).
/// Rationale: Rust cannot hand out a mutable global dict, so a setter writes the config entry.
/// Reference: Req: SRS-CTRLPLOT-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, rcParams
#[allow(non_snake_case)]
pub fn set_rcParam(key: &str, value: &str) {
    let mut m = rc_from_config();
    m.insert(key.to_string(), value.to_string());
    rc_to_config(&m);
}

/// Purpose: Reset rcParams to default values for control plots.
/// Rationale: Python updates the dict with the defaults (extra keys remain); the same is done here.
/// Reference: Req: SRS-CTRLPLOT-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, reset_rcParams
#[allow(non_snake_case)]
pub fn reset_rcParams() {
    let mut m = rc_from_config();
    for (k, v) in RCPARAMS_DEFAULT {
        m.insert(k.to_string(), v.to_string());
    }
    rc_to_config(&m);
}

/// Convert a matplotlib colour name (`tab:blue`, `C0`, `b`, hex) to a hex/named colour string.
pub fn color_to_hex(c: &str) -> String {
    let tab = [
        ("blue", 0), ("orange", 1), ("green", 2), ("red", 3), ("purple", 4), ("brown", 5), ("pink", 6),
        ("gray", 7), ("grey", 7), ("olive", 8), ("cyan", 9),
    ];
    if let Some(name) = c.strip_prefix("tab:") {
        if let Some((_, i)) = tab.iter().find(|(n, _)| *n == name) {
            return COLOR_CYCLE[*i].to_string();
        }
    }
    if let Some(d) = c.strip_prefix('C') {
        if let Ok(i) = d.parse::<usize>() {
            return COLOR_CYCLE[i % COLOR_CYCLE.len()].to_string();
        }
    }
    c.to_string()
}

// ---------------------------------------------------------------------------
// Figure model

/// Axis scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scale {
    /// Linear axis.
    #[default]
    Linear,
    /// Base-10 logarithmic axis.
    Log,
}

/// Purpose: One plotted line (matplotlib `Line2D` data).
/// Rationale: Plot functions return data; a line stores everything needed to render it or test it.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, ControlPlot.lines
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Line {
    /// x data.
    pub xdata: Vec<f64>,
    /// y data.
    pub ydata: Vec<f64>,
    /// Legend label (labels starting with `_` are hidden, as in matplotlib).
    pub label: String,
    /// Colour (hex string).
    pub color: String,
    /// Line style (`"-"`, `"--"`, `":"`, `"-."`, `""` for none).
    pub linestyle: String,
    /// Marker (`""` for none, else matplotlib marker char).
    pub marker: String,
    /// Line width in points.
    pub linewidth: f64,
}

impl Line {
    /// New solid line with the given data, label and colour.
    pub fn new(xdata: Vec<f64>, ydata: Vec<f64>, label: &str, color: &str) -> Self {
        Line {
            xdata,
            ydata,
            label: label.to_string(),
            color: color.to_string(),
            linestyle: "-".into(),
            marker: String::new(),
            linewidth: 1.5,
        }
    }
}

/// Arrow drawn on a line (`FancyArrowPatch`).
#[derive(Debug, Clone, PartialEq)]
pub struct Arrow {
    /// Tail point.
    pub tail: (f64, f64),
    /// Head point.
    pub head: (f64, f64),
    /// Colour.
    pub color: String,
}

/// Legend placed on an axes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Legend {
    /// Location string (matplotlib loc names).
    pub loc: String,
    /// Entry labels.
    pub labels: Vec<String>,
    /// Entry colours.
    pub colors: Vec<String>,
}

/// Grid type of an axes created by [`pole_zero_subplots`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridType {
    /// Plain axes (`grid='empty'`).
    Empty,
    /// s-plane damping/frequency grid.
    SGrid,
    /// z-plane damping/frequency grid.
    ZGrid,
    /// Only stability boundary.
    NoGrid,
}

/// Purpose: One subplot (matplotlib `Axes`).
/// Rationale: Holds the lines and decorations that a plot function produces in one panel.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, ControlPlot.axes
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Axes {
    /// Lines in drawing order.
    pub lines: Vec<Line>,
    /// Arrows.
    pub arrows: Vec<Arrow>,
    /// Axes title.
    pub title: String,
    /// x label.
    pub xlabel: String,
    /// y label.
    pub ylabel: String,
    /// x scale.
    pub xscale: Scale,
    /// y scale.
    pub yscale: Scale,
    /// Explicit x limits.
    pub xlim: Option<(f64, f64)>,
    /// Explicit y limits.
    pub ylim: Option<(f64, f64)>,
    /// Draw grid lines.
    pub grid: bool,
    /// Legend, if any.
    pub legend: Option<Legend>,
    /// Grid type when created by [`pole_zero_subplots`].
    pub grid_type: Option<GridType>,
    /// Timebase associated with the axes (pole/zero plots).
    pub dt: Option<Timebase>,
    /// Free text annotations `(x, y, text)` in data coordinates.
    pub texts: Vec<(f64, f64, String)>,
}

impl Axes {
    /// Add a line and return its index.
    pub fn plot(&mut self, line: Line) -> usize {
        self.lines.push(line);
        self.lines.len() - 1
    }

    /// Data limits `(xmin, xmax, ymin, ymax)` over all finite points, or explicit limits if set.
    pub fn limits(&self) -> (f64, f64, f64, f64) {
        let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for l in &self.lines {
            for (&x, &y) in l.xdata.iter().zip(&l.ydata) {
                if x.is_finite() && y.is_finite() {
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                    y0 = y0.min(y);
                    y1 = y1.max(y);
                }
            }
        }
        if !x0.is_finite() {
            (x0, x1) = (0.0, 1.0);
        }
        if !y0.is_finite() {
            (y0, y1) = (0.0, 1.0);
        }
        let (x0, x1) = self.xlim.unwrap_or((x0, x1));
        let (y0, y1) = self.ylim.unwrap_or((y0, y1));
        (x0, x1, y0, y1)
    }
}

/// Purpose: A figure with a 2D array of axes (matplotlib `Figure`).
/// Rationale: Backend-neutral container returned by every plot function.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, ControlPlot.figure
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Figure {
    /// Axes array, `axes[row][col]`.
    pub axes: Vec<Vec<Axes>>,
    /// Figure-level title (`suptitle`).
    pub suptitle: Option<String>,
    /// Horizontal centre of the title in figure coordinates.
    pub suptitle_x: f64,
    /// Output colour offset for overlaid time plots (python `fig._output_offset`).
    pub output_offset: usize,
    /// Input colour offset for overlaid time plots (python `fig._input_offset`).
    pub input_offset: usize,
}

impl Figure {
    /// Create a figure with `nrows x ncols` empty axes.
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Figure {
            axes: vec![vec![Axes::default(); ncols]; nrows],
            suptitle: None,
            suptitle_x: 0.5,
            output_offset: 0,
            input_offset: 0,
        }
    }
    /// `(nrows, ncols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.axes.len(), self.axes.first().map_or(0, |r| r.len()))
    }
    /// Axes at `(row, col)`.
    pub fn ax(&self, row: usize, col: usize) -> Result<&Axes> {
        self.axes
            .get(row)
            .and_then(|r| r.get(col))
            .ok_or_else(|| Error::Index(format!("axes index ({row}, {col}) out of range")))
    }
    /// Mutable axes at `(row, col)`.
    pub fn ax_mut(&mut self, row: usize, col: usize) -> Result<&mut Axes> {
        self.axes
            .get_mut(row)
            .and_then(|r| r.get_mut(col))
            .ok_or_else(|| Error::Index(format!("axes index ({row}, {col}) out of range")))
    }
}

/// Purpose: Return class for control plotting functions.
/// Rationale: Python returns Line2D arrays plus axes/figure/legend; here `lines[r][c]` holds indices of the lines each plot call added to `figure.axes[r][c]`.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, ControlPlot
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ControlPlot {
    /// Line indices per subplot (`lines[row][col]`).
    pub lines: Vec<Vec<Vec<usize>>>,
    /// The figure (axes are `figure.axes`).
    pub figure: Figure,
    /// Legend locations per subplot (None = no legend).
    pub legend: Vec<Vec<Option<Legend>>>,
}

impl ControlPlot {
    /// Build from a figure and line index array; legends are read from the axes.
    pub fn new(figure: Figure, lines: Vec<Vec<Vec<usize>>>) -> Self {
        let legend = figure
            .axes
            .iter()
            .map(|row| row.iter().map(|a| a.legend.clone()).collect())
            .collect();
        ControlPlot { lines, figure, legend }
    }
    /// Shape of the lines array.
    pub fn shape(&self) -> (usize, usize) {
        (self.lines.len(), self.lines.first().map_or(0, |r| r.len()))
    }
    /// Number of rows (python `len(cplt)`).
    pub fn len(&self) -> usize {
        self.lines.len()
    }
    /// True if there are no subplots.
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
    /// Axes array.
    pub fn axes(&self) -> &Vec<Vec<Axes>> {
        &self.figure.axes
    }
    /// The lines drawn in subplot `(row, col)` by this plot call.
    pub fn lines_at(&self, row: usize, col: usize) -> Result<Vec<&Line>> {
        let ax = self.figure.ax(row, col)?;
        let idx = self
            .lines
            .get(row)
            .and_then(|r| r.get(col))
            .ok_or_else(|| Error::Index(format!("lines index ({row}, {col}) out of range")))?;
        Ok(idx.iter().filter_map(|&i| ax.lines.get(i)).collect())
    }
    /// Set the title for a control plot (`set_plot_title`).
    pub fn set_plot_title(&mut self, title: &str, frame: &str) -> Result<()> {
        update_plot_title(Some(title), &mut self.figure, frame, false)
    }
    /// Refresh the legend array from the figure.
    pub fn refresh_legend(&mut self) {
        self.legend = self
            .figure
            .axes
            .iter()
            .map(|row| row.iter().map(|a| a.legend.clone()).collect())
            .collect();
    }
}

/// Purpose: Add a centered title to a figure (deprecated python API).
/// Rationale: Same as `ControlPlot::set_plot_title`; kept for API parity.
/// Reference: Req: SRS-CTRLPLOT-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, suptitle
#[deprecated(note = "use ControlPlot::set_plot_title")]
pub fn suptitle(title: &str, fig: &mut Figure, frame: &str) -> Result<()> {
    update_plot_title(Some(title), fig, frame, false)
}

/// Purpose: Get the array of axes associated with a line array (deprecated python API).
/// Rationale: Lines live inside their axes, so the axes array is the figure's axes array.
/// Reference: Req: SRS-CTRLPLOT-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, get_plot_axes
#[deprecated(note = "use ControlPlot::axes")]
pub fn get_plot_axes(cplt: &ControlPlot) -> Vec<Vec<&Axes>> {
    cplt.figure.axes.iter().map(|r| r.iter().collect()).collect()
}

/// Purpose: Grid style for one subplot of [`pole_zero_subplots`] (python `True`, `False`/`None`, `'empty'`).
/// Rationale: Typed form of the python grid argument.
/// Reference: Req: SRS-CTRLPLOT-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, pole_zero_subplots
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PzGrid {
    /// `grid=True`.
    Grid,
    /// `grid=False` or `None`.
    NoGrid,
    /// `grid='empty'`.
    Empty,
}

/// Purpose: Create axes for pole/zero plots.
/// Rationale: Each subplot is tagged with its grid type and timebase; the stability boundary (imaginary axis or unit circle) is drawn for `NoGrid`; the s/z grid lines themselves are added by the `grid` module.
/// Reference: Req: SRS-CTRLPLOT-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, pole_zero_subplots
pub fn pole_zero_subplots(
    nrows: usize,
    ncols: usize,
    grid: &[PzGrid],
    dt: &[Option<Timebase>],
) -> Result<Figure> {
    let n = nrows * ncols;
    let expand = |len: usize, what: &str| -> Result<()> {
        if len != 1 && len != n && len != 0 {
            return Err(Error::Value(format!("{what} list must have {n} entries")));
        }
        Ok(())
    };
    expand(grid.len(), "grid")?;
    expand(dt.len(), "dt")?;
    let mut fig = Figure::new(nrows, ncols);
    for idx in 0..n {
        let (r, c) = (idx / ncols, idx % ncols);
        let g = *grid.get(if grid.len() == 1 { 0 } else { idx }).unwrap_or(&PzGrid::NoGrid);
        let d = dt.get(if dt.len() == 1 { 0 } else { idx }).copied().flatten();
        let ct = matches!(d, None | Some(Timebase::Continuous) | Some(Timebase::Unspecified));
        let ax = &mut fig.axes[r][c];
        ax.dt = d;
        ax.grid_type = Some(match (g, ct) {
            (PzGrid::Empty, _) => GridType::Empty,
            (PzGrid::Grid, true) => GridType::SGrid,
            (PzGrid::Grid, false) => GridType::ZGrid,
            (PzGrid::NoGrid, _) => GridType::NoGrid,
        });
        if g == PzGrid::NoGrid {
            if ct {
                let mut l = Line::new(vec![0.0, 0.0], vec![-1e300, 1e300], "_stability", "black");
                l.linestyle = "-".into();
                l.linewidth = 0.75;
                ax.plot(l);
            } else {
                let th: Vec<f64> = (0..=200).map(|k| k as f64 * std::f64::consts::TAU / 200.0).collect();
                let mut l = Line::new(
                    th.iter().map(|t| t.cos()).collect(),
                    th.iter().map(|t| t.sin()).collect(),
                    "_stability",
                    "black",
                );
                l.linewidth = 0.75;
                ax.plot(l);
            }
        }
    }
    Ok(fig)
}

// ---------------------------------------------------------------------------
// Internal helpers shared by plotting modules

/// Purpose: Process the `ax` argument of plot functions (`_process_ax_keyword`).
/// Rationale: Reuse an existing figure when its shape matches, else create a new one, as python does with the current figure.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _process_ax_keyword
pub fn process_ax_keyword(fig: Option<Figure>, shape: (usize, usize)) -> Result<Figure> {
    match fig {
        None => Ok(Figure::new(shape.0, shape.1)),
        Some(f) => {
            let s = f.shape();
            if s.0 * s.1 == shape.0 * shape.1 && s != shape {
                // reshape
                let flat: Vec<Axes> = f.axes.into_iter().flatten().collect();
                let mut it = flat.into_iter();
                let axes = (0..shape.0).map(|_| (0..shape.1).map(|_| it.next().unwrap()).collect()).collect();
                Ok(Figure { axes, ..f })
            } else if s == shape {
                Ok(f)
            } else {
                Err(Error::Value(format!(
                    "specified axes are not the right shape; got ({}, {}) but expecting ({}, {})",
                    s.0, s.1, shape.0, shape.1
                )))
            }
        }
    }
}

/// Purpose: Expand a line label specification to one label per trace/input/output (`_process_line_labels`).
/// Rationale: Returns `labels[trace][input][output]`; a single label is broadcast across traces.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _process_line_labels
pub fn process_line_labels(
    label: Option<&[String]>,
    ntraces: usize,
    ninputs: usize,
    noutputs: usize,
) -> Result<Option<Vec<Vec<Vec<String>>>>> {
    let Some(label) = label else { return Ok(None) };
    let (ni, no) = (ninputs.max(1), noutputs.max(1));
    let label: Vec<String> = if label.len() == 1 && ntraces > 1 {
        vec![label[0].clone(); ntraces]
    } else {
        label.to_vec()
    };
    if label.len() == ntraces {
        return Ok(Some(label.iter().map(|l| vec![vec![l.clone(); no]; ni]).collect()));
    }
    if label.len() == ntraces * ni * no {
        let mut it = label.into_iter();
        return Ok(Some(
            (0..ntraces)
                .map(|_| (0..ni).map(|_| (0..no).map(|_| it.next().unwrap()).collect()).collect())
                .collect(),
        ));
    }
    if ninputs > 0 && noutputs > 0 && label.len() % ntraces.max(1) == 0 {
        Err(Error::Value("labels must be given for each input/output pair".into()))
    } else {
        Err(Error::Value("number of labels must match number of traces".into()))
    }
}

/// Purpose: Collect unique `(label, color)` legend entries of an axes (`_get_line_labels`).
/// Rationale: Hidden (`_`) labels are skipped and `Unknown` systems are numbered by colour.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _get_line_labels
pub fn get_line_labels(ax: &Axes, use_color: bool) -> (Vec<usize>, Vec<String>) {
    let mut lc: Vec<(String, String)> = Vec::new();
    let mut lines = Vec::new();
    let (mut last_color, mut counter): (Option<String>, usize) = (None, 0);
    for (i, line) in ax.lines.iter().enumerate() {
        let mut label = line.label.clone();
        if use_color && label.starts_with("Unknown") {
            label = format!("Unknown-{counter}");
            if last_color.as_deref() != Some(line.color.as_str()) {
                counter += 1;
            }
            last_color = Some(line.color.clone());
        } else if label.is_empty() || label.starts_with('_') {
            continue;
        }
        let key = (label, line.color.clone());
        if !lc.contains(&key) {
            lines.push(i);
            lc.push(key);
        }
    }
    (lines, lc.into_iter().map(|(l, _)| l).collect())
}

/// Purpose: Processed legend options (`_process_legend_keywords`).
/// Rationale: Typed result of python's legend keyword handling.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _process_legend_keywords
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LegendKeywords {
    /// Legend location.
    pub legend_loc: String,
    /// Per-axes legend locations.
    pub legend_map: Option<Vec<Vec<Option<String>>>>,
    /// Whether to show the legend (`None` = plot-function default).
    pub show_legend: Option<bool>,
}

/// Purpose: Resolve `legend_loc` / `legend_map` / `show_legend` (`_process_legend_keywords`).
/// Rationale: `legend_loc = Some(None)` stands for python `legend_loc=False`.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _process_legend_keywords
pub fn process_legend_keywords(
    legend_loc: Option<Option<String>>,
    legend_map: Option<Option<Vec<Vec<Option<String>>>>>,
    show_legend: Option<bool>,
    shape: Option<(usize, usize)>,
    default_loc: &str,
) -> Result<LegendKeywords> {
    if shape.is_none() && legend_map.is_some() {
        return Err(Error::Type("unexpected keyword argument 'legend_map'".into()));
    }
    let mut show = show_legend;
    let disabled = matches!(legend_loc, Some(None)) || matches!(legend_map, Some(None));
    let (loc, map) = if disabled {
        show = Some(false);
        (None, None)
    } else {
        if legend_loc.is_some() || legend_map.is_some() {
            show = Some(true);
        }
        (legend_loc.flatten(), legend_map.flatten())
    };
    if let (Some(m), Some(s)) = (&map, shape) {
        if m.len() != s.0 || m.iter().any(|r| r.len() != s.1) {
            return Err(Error::Value("legend_map shape just match axes shape".into()));
        }
    }
    Ok(LegendKeywords {
        legend_loc: loc.unwrap_or_else(|| default_loc.to_string()),
        legend_map: map,
        show_legend: show,
    })
}

fn common_prefix(strs: &[String]) -> String {
    let Some(first) = strs.first() else { return String::new() };
    let mut n = first.chars().count();
    for s in &strs[1..] {
        n = n.min(first.chars().zip(s.chars()).take_while(|(a, b)| a == b).count());
    }
    first.chars().take(n).collect()
}

/// Purpose: Strip the common `, `-delimited prefix and suffix from legend labels (`_make_legend_labels`).
/// Rationale: Same string algorithm as python (os.path.commonprefix on characters).
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _make_legend_labels
pub fn make_legend_labels(labels: &[String], ignore_common: bool) -> Vec<String> {
    if labels.len() == 1 {
        return labels.to_vec();
    }
    let cp = common_prefix(labels);
    let mut prefix: String = match cp.rfind(", ") {
        None => String::new(),
        Some(_) if ignore_common => String::new(),
        Some(0) => cp.clone(),
        Some(p) => cp[..p + 2].to_string(),
    };
    if cp.rfind(", ").is_none() || ignore_common {
        prefix.clear();
    }
    let plen = prefix.chars().count();
    let rev: Vec<String> = labels.iter().map(|l| l.chars().rev().collect()).collect();
    let suffix: Vec<char> = common_prefix(&rev).chars().rev().collect();
    let mut slen = suffix.len();
    while slen > 0 && suffix[suffix.len() - slen] != ',' {
        slen -= 1;
    }
    labels
        .iter()
        .map(|l| {
            let c: Vec<char> = l.chars().collect();
            let end = if slen > 0 && !ignore_common { c.len().saturating_sub(slen) } else { c.len() };
            c[plen.min(end)..end].iter().collect()
        })
        .collect()
}

/// Purpose: Set or merge the figure title (`_update_plot_title`).
/// Rationale: With `use_existing`, a new title differing from the old one after a common word prefix is appended, as python does when overlaying plots.
/// Reference: Req: SRS-CTRLPLOT-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _update_plot_title
pub fn update_plot_title(title: Option<&str>, fig: &mut Figure, frame: &str, use_existing: bool) -> Result<()> {
    let Some(title) = title else { return Ok(()) };
    let mut title = title.to_string();
    if use_existing {
        if let Some(old) = &fig.suptitle {
            let mut cp = common_prefix(&[old.clone(), title.clone()]);
            if let Some(p) = cp.rfind(' ') {
                if p > 0 {
                    cp.truncate(p);
                }
            }
            let n = cp.len();
            if old.get(n..) != title.get(n..) {
                let sep = if !cp.is_empty() { "," } else { ";" };
                title = format!("{old}{sep}{}", &title[n..]);
            }
        }
    }
    match frame {
        "figure" => fig.suptitle_x = 0.5,
        "axes" => fig.suptitle_x = 0.5,
        _ => return Err(Error::Value(format!("unknown frame '{frame}'"))),
    }
    fig.suptitle = Some(title);
    Ok(())
}

/// Purpose: Compute arrow positions along a line (`_add_arrows_to_line2D`).
/// Rationale: Arrows are placed at fractions of the arc length; short lines get one or no arrow, relative to the axes diagonal.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _add_arrows_to_line2D
pub fn add_arrows_to_line2d(ax: &mut Axes, line_idx: usize, arrow_locs: &[f64], dir: i32) -> Result<Vec<Arrow>> {
    let line = ax
        .lines
        .get(line_idx)
        .ok_or_else(|| Error::Value("expected a line in the axes".into()))?
        .clone();
    let (x, y) = (&line.xdata, &line.ydata);
    if x.len() < 2 {
        return Ok(vec![]);
    }
    let (x0, x1, y0, y1) = ax.limits();
    let diag = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
    let mut s = Vec::with_capacity(x.len() - 1);
    let mut acc = 0.0;
    for i in 1..x.len() {
        acc += ((x[i] - x[i - 1]).powi(2) + (y[i] - y[i - 1]).powi(2)).sqrt();
        s.push(acc);
    }
    let total = *s.last().unwrap();
    let frac = (total / diag).min(1.0);
    let locs: Vec<f64> = if !arrow_locs.is_empty() && frac < 0.05 {
        vec![]
    } else if !arrow_locs.is_empty() && frac < 0.2 {
        vec![0.5]
    } else {
        arrow_locs.to_vec()
    };
    let mut out = Vec::new();
    for loc in locs {
        let target = total * loc;
        let mut n = s.partition_point(|&v| v < target);
        if dir == 1 && n == 0 {
            n = 1;
        }
        let m = (n as i64 - dir as i64).clamp(0, x.len() as i64 - 1) as usize;
        let n = n.min(x.len() - 1);
        let a = Arrow { tail: (x[m], y[m]), head: (x[n], y[n]), color: line.color.clone() };
        ax.arrows.push(a.clone());
        out.push(a);
    }
    Ok(out)
}

/// Purpose: Next colour-cycle offset after the lines already in an axes (`_get_color_offset`).
/// Rationale: Overlaid plots continue the colour cycle, as in python.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _get_color_offset
pub fn get_color_offset(ax: &Axes) -> usize {
    let mut off = 0;
    if let Some(l) = ax.lines.iter().rev().find(|l| !l.label.starts_with("_stability")) {
        if let Some(i) = COLOR_CYCLE.iter().position(|c| *c == l.color) {
            off = i + 1;
        }
    }
    off % COLOR_CYCLE.len()
}

/// Purpose: Colour to use for the next line (`_get_color`).
/// Rationale: A user colour wins; otherwise the cycle entry at `offset`, or the entry after the last line drawn.
/// Reference: Req: SRS-CTRLPLOT-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlplot.py, _get_color
pub fn get_color(colorspec: Option<&str>, offset: Option<usize>, ax: Option<&Axes>) -> String {
    if let Some(c) = colorspec {
        return c.to_string();
    }
    if let Some(o) = offset {
        return COLOR_CYCLE[o % COLOR_CYCLE.len()].to_string();
    }
    COLOR_CYCLE[ax.map_or(0, get_color_offset)].to_string()
}

// ---------------------------------------------------------------------------
// Rendering (feature "plot")

#[cfg(feature = "plot")]
mod render {
    use super::*;
    use plotters::coord::Shift;
    use plotters::prelude::*;

    fn parse_color(c: &str) -> RGBColor {
        let named = match c {
            "black" | "k" => Some((0, 0, 0)),
            "red" | "r" => Some((255, 0, 0)),
            "blue" | "b" => Some((0, 0, 255)),
            "green" | "g" => Some((0, 128, 0)),
            "gray" | "grey" => Some((128, 128, 128)),
            _ => None,
        };
        if let Some((r, g, b)) = named {
            return RGBColor(r, g, b);
        }
        let h = c.trim_start_matches('#');
        if h.len() == 6 {
            let p = |i| u8::from_str_radix(&h[i..i + 2], 16).unwrap_or(0);
            return RGBColor(p(0), p(2), p(4));
        }
        RGBColor(0, 0, 0)
    }

    fn tr(v: f64, s: Scale) -> f64 {
        match s {
            Scale::Linear => v,
            Scale::Log => v.log10(),
        }
    }

    fn draw_axes<DB: DrawingBackend>(area: &DrawingArea<DB, Shift>, ax: &Axes) -> std::result::Result<(), String> {
        let (x0, x1, y0, y1) = ax.limits();
        let (mut x0, mut x1) = (tr(x0.max(f64::MIN_POSITIVE), ax.xscale), tr(x1, ax.xscale));
        if ax.xscale == Scale::Linear {
            (x0, x1) = (ax.limits().0, ax.limits().1);
        }
        let (mut y0, mut y1) = (tr(y0.max(f64::MIN_POSITIVE), ax.yscale), tr(y1, ax.yscale));
        if ax.yscale == Scale::Linear {
            (y0, y1) = (ax.limits().2, ax.limits().3);
        }
        if x1 <= x0 {
            x1 = x0 + 1.0;
        }
        if y1 <= y0 {
            let m = (y0.abs() * 0.05).max(1e-3);
            (y0, y1) = (y0 - m, y1 + m);
        }
        let mut chart = ChartBuilder::on(area)
            .caption(&ax.title, ("sans-serif", 14))
            .margin(8)
            .x_label_area_size(30)
            .y_label_area_size(45)
            .build_cartesian_2d(x0..x1, y0..y1)
            .map_err(|e| e.to_string())?;
        let xl = if ax.xscale == Scale::Log { format!("log10 {}", ax.xlabel) } else { ax.xlabel.clone() };
        let yl = if ax.yscale == Scale::Log { format!("log10 {}", ax.ylabel) } else { ax.ylabel.clone() };
        let mut mesh = chart.configure_mesh();
        mesh.x_desc(xl).y_desc(yl);
        if !ax.grid {
            mesh.disable_mesh();
        }
        mesh.draw().map_err(|e| e.to_string())?;
        for l in &ax.lines {
            let col = parse_color(&l.color);
            let pts: Vec<(f64, f64)> = l
                .xdata
                .iter()
                .zip(&l.ydata)
                .map(|(&x, &y)| (tr(x, ax.xscale), tr(y, ax.yscale)))
                .filter(|(x, y)| x.is_finite() && y.is_finite())
                .map(|(x, y)| (x, y.clamp(y0 - (y1 - y0), y1 + (y1 - y0))))
                .collect();
            let style = ShapeStyle::from(&col).stroke_width(l.linewidth.max(1.0) as u32);
            let label = l.label.clone();
            if !l.linestyle.is_empty() {
                let s = chart.draw_series(LineSeries::new(pts.clone(), style)).map_err(|e| e.to_string())?;
                if !label.is_empty() && !label.starts_with('_') && ax.legend.is_some() {
                    s.label(label.clone())
                        .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 15, y)], col));
                }
            }
            if !l.marker.is_empty() {
                chart
                    .draw_series(pts.iter().map(|p| Circle::new(*p, 3, col.filled())))
                    .map_err(|e| e.to_string())?;
            }
        }
        for a in &ax.arrows {
            let col = parse_color(&a.color);
            let h = (tr(a.head.0, ax.xscale), tr(a.head.1, ax.yscale));
            chart
                .draw_series(std::iter::once(TriangleMarker::new(h, 5, col.filled())))
                .map_err(|e| e.to_string())?;
        }
        if ax.legend.is_some() {
            chart
                .configure_series_labels()
                .background_style(WHITE.mix(0.8))
                .border_style(BLACK)
                .draw()
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub(super) fn draw_figure<DB: DrawingBackend>(root: DrawingArea<DB, Shift>, fig: &Figure) -> Result<()> {
        root.fill(&WHITE).map_err(|e| Error::Value(e.to_string()))?;
        let root = match &fig.suptitle {
            Some(t) => root.titled(t, ("sans-serif", 18)).map_err(|e| Error::Value(e.to_string()))?,
            None => root,
        };
        let (nr, nc) = fig.shape();
        if nr == 0 || nc == 0 {
            return Ok(());
        }
        let areas = root.split_evenly((nr, nc));
        for (i, area) in areas.iter().enumerate() {
            draw_axes(area, &fig.axes[i / nc][i % nc]).map_err(Error::Value)?;
        }
        root.present().map_err(|e| Error::Value(e.to_string()))
    }
}

#[cfg(feature = "plot")]
impl Figure {
    /// Render the figure to an SVG file.
    pub fn save_svg(&self, path: &str, size: (u32, u32)) -> Result<()> {
        use plotters::prelude::IntoDrawingArea;
        let root = plotters::prelude::SVGBackend::new(path, size).into_drawing_area();
        render::draw_figure(root, self)
    }
    /// Render the figure to a PNG (bitmap) file.
    pub fn save_png(&self, path: &str, size: (u32, u32)) -> Result<()> {
        use plotters::prelude::IntoDrawingArea;
        let root = plotters::prelude::BitMapBackend::new(path, size).into_drawing_area();
        render::draw_figure(root, self)
    }
}
