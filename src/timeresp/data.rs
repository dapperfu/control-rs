//! Time response data containers (`TimeResponseData`, `TimeResponseList`).

use std::ops::{Deref, DerefMut};

use crate::error::{Error, Result};

/// Purpose: N-dimensional real array (row-major) used for time response signals whose rank depends on squeeze/transpose processing.
/// Rationale: python returns 1-D, 2-D or 3-D ndarrays depending on keywords; a shape-carrying array reproduces those shapes exactly.
/// Reference: Req: SRS-TIMERESP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, _process_time_response
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NdArray {
    /// Dimensions.
    pub shape: Vec<usize>,
    /// Row-major data.
    pub data: Vec<f64>,
}

impl NdArray {
    /// Scalar (0-d) array.
    pub fn scalar(v: f64) -> Self {
        NdArray { shape: vec![], data: vec![v] }
    }
    /// 1-D array.
    pub fn from_1d(v: Vec<f64>) -> Self {
        NdArray { shape: vec![v.len()], data: v }
    }
    /// 2-D array from rows (rows must have equal length).
    pub fn from_2d(rows: &[Vec<f64>]) -> Result<Self> {
        let nc = rows.first().map_or(0, |r| r.len());
        if rows.iter().any(|r| r.len() != nc) {
            return Err(Error::Value("ragged 2-D array".into()));
        }
        Ok(NdArray { shape: vec![rows.len(), nc], data: rows.iter().flatten().copied().collect() })
    }
    /// 3-D array from nested vectors.
    pub fn from_3d(v: &[Vec<Vec<f64>>]) -> Result<Self> {
        let n1 = v.first().map_or(0, |r| r.len());
        let n2 = v.first().and_then(|r| r.first()).map_or(0, |r| r.len());
        if v.iter().any(|r| r.len() != n1 || r.iter().any(|c| c.len() != n2)) {
            return Err(Error::Value("ragged 3-D array".into()));
        }
        Ok(NdArray { shape: vec![v.len(), n1, n2], data: v.iter().flatten().flatten().copied().collect() })
    }
    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    /// Total number of elements.
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }
    fn strides(&self) -> Vec<usize> {
        let mut s = vec![1; self.shape.len()];
        for i in (0..self.shape.len().saturating_sub(1)).rev() {
            s[i] = s[i + 1] * self.shape[i + 1];
        }
        s
    }
    /// Element at a multi-index.
    pub fn get(&self, idx: &[usize]) -> Result<f64> {
        if idx.len() != self.shape.len() || idx.iter().zip(&self.shape).any(|(i, n)| i >= n) {
            return Err(Error::Index(format!("index {idx:?} out of bounds for shape {:?}", self.shape)));
        }
        let off: usize = idx.iter().zip(self.strides()).map(|(i, s)| i * s).sum();
        Ok(self.data[off])
    }
    /// Sub-array obtained by fixing the first index (`a[i]`).
    pub fn index0(&self, i: usize) -> Result<NdArray> {
        if self.shape.is_empty() || i >= self.shape[0] {
            return Err(Error::Index(format!("index {i} out of bounds for shape {:?}", self.shape)));
        }
        let inner: usize = self.shape[1..].iter().product();
        Ok(NdArray { shape: self.shape[1..].to_vec(), data: self.data[i * inner..(i + 1) * inner].to_vec() })
    }
    /// As a 1-D vector (errors unless ndim == 1).
    pub fn to_vec1(&self) -> Result<Vec<f64>> {
        if self.ndim() != 1 {
            return Err(Error::Value(format!("expected 1-D array, got shape {:?}", self.shape)));
        }
        Ok(self.data.clone())
    }
    /// As rows (errors unless ndim == 2).
    pub fn to_vec2(&self) -> Result<Vec<Vec<f64>>> {
        if self.ndim() != 2 {
            return Err(Error::Value(format!("expected 2-D array, got shape {:?}", self.shape)));
        }
        Ok(self.data.chunks(self.shape[1].max(1)).take(self.shape[0]).map(|c| c.to_vec()).collect())
    }
    /// As nested 3-D vectors (errors unless ndim == 3).
    pub fn to_vec3(&self) -> Result<Vec<Vec<Vec<f64>>>> {
        if self.ndim() != 3 {
            return Err(Error::Value(format!("expected 3-D array, got shape {:?}", self.shape)));
        }
        (0..self.shape[0]).map(|i| self.index0(i)?.to_vec2()).collect()
    }
    /// Reshape to `(n0, n1, -1)` nested vectors (python `a.reshape(n0, n1, -1)`).
    pub fn reshape3(&self, n0: usize, n1: usize) -> Result<Vec<Vec<Vec<f64>>>> {
        let n = self.size();
        if n0 * n1 == 0 {
            return Ok(vec![vec![vec![]; n1]; n0]);
        }
        if n % (n0 * n1) != 0 {
            return Err(Error::Value(format!("cannot reshape array of size {n} into ({n0}, {n1}, -1)")));
        }
        let n2 = n / (n0 * n1);
        Ok((0..n0)
            .map(|i| (0..n1).map(|j| self.data[(i * n1 + j) * n2..(i * n1 + j + 1) * n2].to_vec()).collect())
            .collect())
    }
    /// Remove all length-1 dimensions (`np.squeeze`).
    pub fn squeeze(&self) -> NdArray {
        NdArray { shape: self.shape.iter().copied().filter(|&n| n != 1).collect(), data: self.data.clone() }
    }
    /// Move the last axis to the front (`np.transpose(a, np.roll(range(ndim), 1))`).
    pub fn roll_time_first(&self) -> NdArray {
        let nd = self.ndim();
        if nd < 2 {
            return self.clone();
        }
        let axes: Vec<usize> = std::iter::once(nd - 1).chain(0..nd - 1).collect();
        self.permute(&axes)
    }
    /// General axis permutation (`np.transpose(a, axes)`).
    pub fn permute(&self, axes: &[usize]) -> NdArray {
        let shape: Vec<usize> = axes.iter().map(|&a| self.shape[a]).collect();
        let old_strides = self.strides();
        let n = self.size();
        let mut data = Vec::with_capacity(n);
        let mut idx = vec![0usize; shape.len()];
        for _ in 0..n {
            let off: usize = idx.iter().zip(axes).map(|(i, &a)| i * old_strides[a]).sum();
            data.push(self.data[off]);
            for d in (0..shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        NdArray { shape, data }
    }
}

/// Purpose: A processed time-response signal with its labels (python `NamedSignal` of arbitrary rank).
/// Rationale: Outputs/states/inputs keep their python shape while still supporting lookup by signal name.
/// Reference: Req: SRS-TIMERESP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, TimeResponseData.outputs
#[derive(Debug, Clone, PartialEq)]
pub struct TimeSignal {
    /// Values.
    pub array: NdArray,
    /// Signal labels (first axis when not squeezed).
    pub signal_labels: Option<Vec<String>>,
    /// Trace labels.
    pub trace_labels: Option<Vec<String>>,
}

impl Deref for TimeSignal {
    type Target = NdArray;
    fn deref(&self) -> &NdArray {
        &self.array
    }
}

impl TimeSignal {
    /// Sub-array of the signal with the given label.
    pub fn by_name(&self, name: &str) -> Result<NdArray> {
        let labels = self
            .signal_labels
            .as_ref()
            .ok_or_else(|| Error::Index("signal has no labels".into()))?;
        let i = labels
            .iter()
            .position(|l| l == name)
            .ok_or_else(|| Error::Index(format!("signal name '{name}' not found")))?;
        self.array.index0(i)
    }
}

/// Purpose: Process squeeze/transpose for time response signals (`_process_time_response`).
/// Rationale: Single function so outputs, states and inputs follow identical shape rules.
/// Reference: Req: SRS-TIMERESP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, _process_time_response
pub fn process_time_response(signal: &NdArray, issiso: bool, transpose: bool, squeeze: Option<bool>) -> Result<NdArray> {
    let mut s = match squeeze {
        Some(true) => signal.squeeze(),
        Some(false) => signal.clone(),
        None => {
            if issiso {
                if signal.ndim() == 3 {
                    signal.index0(0)?.index0(0)?
                } else {
                    signal.index0(0)?
                }
            } else {
                signal.clone()
            }
        }
    };
    if transpose {
        s = s.roll_time_first();
    }
    Ok(s)
}

/// Purpose: Optional keyword arguments of the `TimeResponseData` constructor.
/// Rationale: Default matches the python constructor defaults.
/// Reference: Req: SRS-TIMERESP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, TimeResponseData.__init__
#[derive(Debug, Clone, PartialEq)]
pub struct TimeResponseDataOptions {
    /// State array.
    pub states: Option<NdArray>,
    /// Input array.
    pub inputs: Option<NdArray>,
    /// SISO flag (None = infer).
    pub issiso: Option<bool>,
    /// Output labels.
    pub output_labels: Option<Vec<String>>,
    /// State labels.
    pub state_labels: Option<Vec<String>>,
    /// Input labels.
    pub input_labels: Option<Vec<String>>,
    /// Title.
    pub title: Option<String>,
    /// Transpose flag.
    pub transpose: bool,
    /// Return states when unpacked.
    pub return_x: bool,
    /// Squeeze processing.
    pub squeeze: Option<bool>,
    /// Treat 2-D outputs as (trace, time).
    pub multi_trace: bool,
    /// Trace labels.
    pub trace_labels: Option<Vec<String>>,
    /// Trace types (`'step'`, `'impulse'`, ...).
    pub trace_types: Option<Vec<String>>,
    /// Whether plots show inputs.
    pub plot_inputs: bool,
    /// System name.
    pub sysname: Option<String>,
    /// Parameters used for the simulation.
    pub params: Option<Vec<(String, f64)>>,
    /// Simulation success.
    pub success: bool,
    /// Solver message.
    pub message: Option<String>,
}

impl Default for TimeResponseDataOptions {
    fn default() -> Self {
        TimeResponseDataOptions {
            states: None,
            inputs: None,
            issiso: None,
            output_labels: None,
            state_labels: None,
            input_labels: None,
            title: None,
            transpose: false,
            return_x: false,
            squeeze: None,
            multi_trace: false,
            trace_labels: None,
            trace_types: None,
            plot_inputs: true,
            sysname: None,
            params: None,
            success: true,
            message: None,
        }
    }
}

/// Purpose: Input/output system time response data.
/// Rationale: Internal arrays keep python's raw layout (`y`: outputs x time or outputs x traces x time); the accessor methods apply squeeze/transpose.
/// Reference: Req: SRS-TIMERESP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, TimeResponseData
#[derive(Debug, Clone, PartialEq)]
pub struct TimeResponseData {
    /// Time vector.
    pub t: Vec<f64>,
    /// Raw outputs (2-D or 3-D).
    pub y: NdArray,
    /// Raw states.
    pub x: Option<NdArray>,
    /// Raw inputs.
    pub u: Option<NdArray>,
    /// Number of outputs.
    pub noutputs: usize,
    /// Number of states.
    pub nstates: usize,
    /// Number of inputs.
    pub ninputs: usize,
    /// Number of traces (0 = single trace, not indexed).
    pub ntraces: usize,
    /// Output labels.
    pub output_labels: Option<Vec<String>>,
    /// State labels.
    pub state_labels: Option<Vec<String>>,
    /// Input labels.
    pub input_labels: Option<Vec<String>>,
    /// Trace labels.
    pub trace_labels: Option<Vec<String>>,
    /// Trace types.
    pub trace_types: Option<Vec<String>>,
    /// Title.
    pub title: Option<String>,
    /// System name.
    pub sysname: Option<String>,
    /// Parameters.
    pub params: Option<Vec<(String, f64)>>,
    /// SISO flag.
    pub issiso: bool,
    /// Squeeze processing.
    pub squeeze: Option<bool>,
    /// Transpose flag.
    pub transpose: bool,
    /// Return states when unpacked.
    pub return_x: bool,
    /// Whether plots show inputs.
    pub plot_inputs: bool,
    /// Simulation success.
    pub success: bool,
    /// Solver message.
    pub message: Option<String>,
}

/// Purpose: Validate a label list against the signal count (`_process_labels`).
/// Rationale: Same error texts as python.
/// Reference: Req: SRS-TIMERESP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, _process_labels
pub fn process_labels(labels: Option<Vec<String>>, signal: &str, length: usize) -> Result<Option<Vec<String>>> {
    match labels {
        None => Ok(None),
        Some(l) if l.is_empty() => Ok(None),
        Some(l) if l.len() != length => Err(Error::Value(format!("List of {signal} labels is the wrong length"))),
        Some(l) => Ok(Some(l)),
    }
}

impl TimeResponseData {
    /// Create a time response object (python `TimeResponseData(time, outputs, ...)`).
    pub fn new(time: Vec<f64>, outputs: NdArray, o: TimeResponseDataOptions) -> Result<Self> {
        let nt = time.len();
        let mut multi_trace = o.multi_trace;
        let mut y = outputs;
        let (noutputs, ntraces) = match (y.ndim(), multi_trace) {
            (3, _) => {
                multi_trace = true;
                (y.shape[0], y.shape[1])
            }
            (2, true) => (1, y.shape[0]),
            (2, false) => (y.shape[0], 0),
            (1, false) => {
                y = NdArray { shape: vec![1, y.shape[0]], data: y.data };
                (1, 0)
            }
            _ => return Err(Error::Value("Output vector is the wrong shape".into())),
        };
        let output_labels = process_labels(o.output_labels, "output", noutputs)?;
        if y.shape.last().copied() != Some(nt) {
            return Err(Error::Value("Output vector does not match time vector".into()));
        }
        let (x, nstates) = match o.states {
            None => (None, 0),
            Some(x) => {
                let ns = x.shape.first().copied().unwrap_or(0);
                if (multi_trace && (x.ndim() != 3 || x.shape[1] != ntraces)) || (!multi_trace && x.ndim() != 2) {
                    return Err(Error::Value("State vector is the wrong shape".into()));
                }
                if x.shape.last().copied() != Some(nt) {
                    return Err(Error::Value("State vector does not match time vector".into()));
                }
                (Some(x), ns)
            }
        };
        let state_labels = process_labels(o.state_labels, "state", nstates)?;
        let (u, ninputs, plot_inputs) = match o.inputs {
            None => (None, 0, false),
            Some(u) => {
                let (u, ni) = if multi_trace && u.ndim() == 3 && u.shape[1] == ntraces {
                    let n = u.shape[0];
                    (u, n)
                } else if multi_trace && u.ndim() == 2 && u.shape[0] == ntraces {
                    (u, 1)
                } else if !multi_trace && u.ndim() == 2 && ntraces == 0 {
                    let n = u.shape[0];
                    (u, n)
                } else if !multi_trace && u.ndim() == 1 {
                    (NdArray { shape: vec![1, u.shape[0]], data: u.data }, 1)
                } else {
                    return Err(Error::Value("Input vector is the wrong shape".into()));
                };
                if u.shape.last().copied() != Some(nt) {
                    return Err(Error::Value("Input vector does not match time vector".into()));
                }
                (Some(u), ni, o.plot_inputs)
            }
        };
        let input_labels = process_labels(o.input_labels, "input", ninputs)?;
        let trace_labels = process_labels(o.trace_labels, "trace", ntraces)?;
        let issiso = match o.issiso {
            None => {
                if ninputs == 1 {
                    noutputs == 1
                } else if ninputs > 1 {
                    false
                } else {
                    return Err(Error::Value("Can't determine if system is SISO".into()));
                }
            }
            Some(true) if ninputs > 1 || noutputs > 1 => {
                return Err(Error::Value("Keyword `issiso` does not match data".into()));
            }
            Some(b) => b,
        };
        Ok(TimeResponseData {
            t: time,
            y,
            x,
            u,
            noutputs,
            nstates,
            ninputs,
            ntraces,
            output_labels,
            state_labels,
            input_labels,
            trace_labels,
            trace_types: o.trace_types,
            title: o.title,
            sysname: o.sysname,
            params: o.params,
            issiso,
            squeeze: o.squeeze,
            transpose: o.transpose,
            return_x: o.return_x,
            plot_inputs,
            success: o.success,
            message: o.message,
        })
    }

    /// Copy with updated processing keywords (python `response(transpose=..., squeeze=..., ...)`).
    pub fn with_options(
        &self,
        transpose: Option<bool>,
        squeeze: Option<Option<bool>>,
        return_x: Option<bool>,
        input_labels: Option<Vec<String>>,
        output_labels: Option<Vec<String>>,
        state_labels: Option<Vec<String>>,
    ) -> Result<Self> {
        let mut r = self.clone();
        if let Some(t) = transpose {
            r.transpose = t;
        }
        if let Some(s) = squeeze {
            r.squeeze = s;
        }
        if let Some(x) = return_x {
            r.return_x = x;
        }
        if input_labels.is_some() {
            r.input_labels = process_labels(input_labels, "input", r.ninputs)?;
        }
        if output_labels.is_some() {
            r.output_labels = process_labels(output_labels, "output", r.noutputs)?;
        }
        if state_labels.is_some() {
            r.state_labels = process_labels(state_labels, "state", r.nstates)?;
        }
        Ok(r)
    }

    /// Time vector (`time` property).
    pub fn time(&self) -> &[f64] {
        &self.t
    }

    /// Output response, squeezed/transposed per settings (`outputs` property).
    pub fn outputs(&self) -> Result<TimeSignal> {
        Ok(TimeSignal {
            array: process_time_response(&self.y, self.issiso, self.transpose, self.squeeze)?,
            signal_labels: self.output_labels.clone(),
            trace_labels: self.trace_labels.clone(),
        })
    }

    /// State response (`states` property); `None` when no states were stored.
    pub fn states(&self) -> Result<Option<TimeSignal>> {
        let Some(x) = &self.x else { return Ok(None) };
        let mut a = process_time_response(x, false, self.transpose, self.squeeze)?;
        if self.issiso && self.ntraces == 1 && a.ndim() == 3 && self.squeeze != Some(false) {
            // x[:, 0, :]
            a = a.permute(&[1, 0, 2]).index0(0)?;
        }
        Ok(Some(TimeSignal { array: a, signal_labels: self.state_labels.clone(), trace_labels: self.trace_labels.clone() }))
    }

    /// Input signal (`inputs` property).
    pub fn inputs(&self) -> Result<Option<TimeSignal>> {
        let Some(u) = &self.u else { return Ok(None) };
        Ok(Some(TimeSignal {
            array: process_time_response(u, self.issiso, self.transpose, self.squeeze)?,
            signal_labels: self.input_labels.clone(),
            trace_labels: self.trace_labels.clone(),
        }))
    }

    /// Legacy state array returned on tuple unpacking (`_legacy_states`).
    pub fn legacy_states(&self) -> Result<Option<NdArray>> {
        let Some(x) = &self.x else { return Ok(None) };
        let mut a = if self.ninputs == 1 && self.noutputs == 1 && self.ntraces == 1 && x.ndim() == 3 {
            x.permute(&[1, 0, 2]).index0(0)?
        } else {
            x.clone()
        };
        if self.transpose {
            a = a.roll_time_first();
        }
        Ok(Some(a))
    }

    /// Legacy tuple access: `(time, outputs, states?)` (python `t, y = resp`).
    pub fn as_tuple(&self) -> Result<(Vec<f64>, NdArray, Option<NdArray>)> {
        let states = if self.return_x { self.legacy_states()? } else { None };
        Ok((self.t.clone(), self.outputs()?.array, states))
    }

    /// Tuple length (`len(resp)`).
    pub fn len(&self) -> usize {
        if self.return_x { 3 } else { 2 }
    }

    /// Always false (python tuples have length 2 or 3).
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Column table equivalent to `to_pandas()`: `(column name, values)` pairs.
    pub fn to_pandas(&self) -> Vec<(String, Vec<f64>)> {
        let reps = self.ntraces.max(1);
        let mut cols = vec![("time".to_string(), self.t.repeat(reps))];
        let mut push = |arr: &NdArray, labels: &Option<Vec<String>>, prefix: &str, n: usize| {
            for i in 0..n {
                let name = labels.as_ref().map_or(format!("{prefix}[{i}]"), |l| l[i].clone());
                if let Ok(row) = arr.index0(i) {
                    cols.push((name, row.data));
                }
            }
        };
        if let Some(u) = &self.u {
            push(u, &self.input_labels, "u", self.ninputs);
        }
        push(&self.y, &self.output_labels, "y", self.noutputs);
        if let Some(x) = &self.x {
            push(x, &self.state_labels, "x", self.nstates);
        }
        cols
    }

    /// Plot the response (`plot` method, see `time_response_plot`).
    pub fn plot(&self, opts: &crate::timeplot::TimeResponsePlotOptions) -> Result<crate::ctrlplot::ControlPlot> {
        crate::timeplot::time_response_plot(self, opts)
    }
}

/// Purpose: List of time responses with plotting capability.
/// Rationale: Newtype over `Vec` so it behaves as a list and adds `plot`.
/// Reference: Req: SRS-TIMERESP-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, TimeResponseList
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TimeResponseList(pub Vec<TimeResponseData>);

impl Deref for TimeResponseList {
    type Target = Vec<TimeResponseData>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for TimeResponseList {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl TimeResponseList {
    /// Plot all responses as overlaid traces on one set of axes.
    pub fn plot(&self, opts: &crate::timeplot::TimeResponsePlotOptions) -> Result<crate::ctrlplot::ControlPlot> {
        crate::timeplot::time_response_list_plot(self, opts)
    }
}
