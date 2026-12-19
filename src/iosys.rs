//! Input/output system base: names, signal labels and timebase
//! (`control/iosys.py`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;

use crate::config;
use crate::error::{Error, Result};

// ---------------------------------------------------------------------------
// Timebase
// ---------------------------------------------------------------------------

/// Purpose: Typed form of python's `dt` attribute (`None`, `0`, `True`, or a positive float).
/// Rationale: Python overloads one attribute with four meanings; an enum makes each case explicit.
/// Reference: Req: SRS-IOSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, InputOutputSystem.dt
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Timebase {
    /// `dt = None`: timebase not specified (compatible with anything).
    #[default]
    Unspecified,
    /// `dt = 0`: continuous time.
    Continuous,
    /// `dt = True`: discrete time with unspecified sampling period.
    DiscreteUnspecified,
    /// `dt > 0`: discrete time with the given sampling period.
    Discrete(f64),
}

impl Timebase {
    /// Convert a python-style numeric `dt` (0 → continuous, >0 → discrete).
    /// Negative values are a `Value` error.
    pub fn from_f64(dt: f64) -> Result<Self> {
        if dt == 0.0 {
            Ok(Timebase::Continuous)
        } else if dt > 0.0 {
            Ok(Timebase::Discrete(dt))
        } else {
            Err(Error::Value(format!("invalid timebase, dt = {dt}")))
        }
    }

    /// Convert a JSON value (as stored in `config.defaults`).
    pub fn from_value(v: &Value) -> Result<Self> {
        match v {
            Value::Null => Ok(Timebase::Unspecified),
            Value::Bool(true) => Ok(Timebase::DiscreteUnspecified),
            Value::Bool(false) => Ok(Timebase::Continuous),
            Value::Number(n) => Timebase::from_f64(n.as_f64().unwrap_or(0.0)),
            _ => Err(Error::Value(format!("invalid timebase {v}"))),
        }
    }

    /// Default timebase from `config.defaults['control.default_dt']`.
    pub fn default_dt() -> Self {
        config::get("control.default_dt")
            .and_then(|v| Timebase::from_value(&v).ok())
            .unwrap_or(Timebase::Continuous)
    }

    /// Numeric value as python would compare it (`True` → 1, `None` → None).
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Timebase::Unspecified => None,
            Timebase::Continuous => Some(0.0),
            Timebase::DiscreteUnspecified => Some(1.0),
            Timebase::Discrete(dt) => Some(dt),
        }
    }

    /// Sampling period for discrete systems (`True` → 1.0), `None` otherwise.
    pub fn sampling_time(&self) -> Option<f64> {
        match *self {
            Timebase::DiscreteUnspecified => Some(1.0),
            Timebase::Discrete(dt) => Some(dt),
            _ => None,
        }
    }

    /// `dt > 0` or `dt is True`.
    pub fn is_discrete(&self) -> bool {
        matches!(self, Timebase::DiscreteUnspecified | Timebase::Discrete(_))
    }

    /// `dt == 0`.
    pub fn is_continuous(&self) -> bool {
        matches!(self, Timebase::Continuous)
    }

    /// Python `repr` of the timebase value.
    pub fn repr(&self) -> String {
        match *self {
            Timebase::Unspecified => "None".into(),
            Timebase::Continuous => "0".into(),
            Timebase::DiscreteUnspecified => "True".into(),
            Timebase::Discrete(dt) => py_float(dt),
        }
    }
}

impl From<f64> for Timebase {
    fn from(dt: f64) -> Self {
        Timebase::from_f64(dt).unwrap_or(Timebase::Unspecified)
    }
}

impl From<bool> for Timebase {
    fn from(b: bool) -> Self {
        if b {
            Timebase::DiscreteUnspecified
        } else {
            Timebase::Continuous
        }
    }
}

/// Format a float the way python's `repr(float)` does for common values.
pub fn py_float(x: f64) -> String {
    if x.is_finite() && x == x.trunc() && x.abs() < 1e16 {
        format!("{x:.1}")
    } else if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf".into() } else { "-inf".into() }
    } else {
        let s = format!("{x}");
        if s.len() > 17 { format!("{x:e}") } else { s }
    }
}

// ---------------------------------------------------------------------------
// Signal specifications
// ---------------------------------------------------------------------------

/// A signal list specification: python accepts an integer count, a single
/// name or a list of names for `inputs=`, `outputs=`, `states=`.
#[derive(Debug, Clone, PartialEq)]
pub enum SignalSpec {
    /// `n` generic signals named `prefix[i]`.
    Count(usize),
    /// Explicit names.
    Names(Vec<String>),
}

impl From<usize> for SignalSpec {
    fn from(n: usize) -> Self {
        SignalSpec::Count(n)
    }
}
impl From<&str> for SignalSpec {
    fn from(s: &str) -> Self {
        SignalSpec::Names(vec![s.to_string()])
    }
}
impl From<String> for SignalSpec {
    fn from(s: String) -> Self {
        SignalSpec::Names(vec![s])
    }
}
impl From<Vec<String>> for SignalSpec {
    fn from(v: Vec<String>) -> Self {
        SignalSpec::Names(v)
    }
}
impl From<&[&str]> for SignalSpec {
    fn from(v: &[&str]) -> Self {
        SignalSpec::Names(v.iter().map(|s| s.to_string()).collect())
    }
}
impl<const N: usize> From<[&str; N]> for SignalSpec {
    fn from(v: [&str; N]) -> Self {
        SignalSpec::Names(v.iter().map(|s| s.to_string()).collect())
    }
}
impl From<&Vec<String>> for SignalSpec {
    fn from(v: &Vec<String>) -> Self {
        SignalSpec::Names(v.clone())
    }
}

/// Expand a signal spec into labels (`_process_signal_list`).
pub fn process_signal_list(spec: &SignalSpec, prefix: &str) -> Vec<String> {
    match spec {
        SignalSpec::Count(n) => (0..*n).map(|i| format!("{prefix}[{i}]")).collect(),
        SignalSpec::Names(v) => v.clone(),
    }
}

/// Reject input/output names containing `.` (`_process_signal_list` with
/// `allow_dot=False`; state names may contain dots).
fn check_signal_names(v: &[String]) -> Result<()> {
    match v.iter().find(|s| s.contains('.')) {
        Some(s) => Err(Error::Value(format!(
            "invalid signal name '{s}' ('.' not allowed)"
        ))),
        None => Ok(()),
    }
}

/// Generic labels `prefix[0] .. prefix[n-1]`.
pub fn generic_labels(prefix: &str, n: usize) -> Vec<String> {
    process_signal_list(&SignalSpec::Count(n), prefix)
}

static ID_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Next generic system name `sys[k]` (python `_name_or_default(None)`).
pub fn generic_system_name() -> String {
    format!("sys[{}]", ID_COUNTER.fetch_add(1, Ordering::SeqCst))
}

/// Validate a system name (no `.` allowed) or generate a generic one.
pub fn name_or_default(name: Option<&str>, prefix_suffix_name: Option<&str>) -> Result<String> {
    let name = match name {
        None => generic_system_name(),
        Some(n) if n.contains('.') => {
            return Err(Error::Value(format!(
                "invalid system name '{n}' ('.' not allowed)"
            )));
        }
        Some(n) => n.to_string(),
    };
    Ok(extended_system_name(&name, "", "", prefix_suffix_name))
}

/// Purpose: Build a derived system name (`_extended_system_name`).
/// Rationale: Prefix/suffix come from `iosys.<kind>_system_name_{prefix,suffix}` defaults.
/// Reference: Req: SRS-IOSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, _extended_system_name
pub fn extended_system_name(
    name: &str,
    prefix: &str,
    suffix: &str,
    prefix_suffix_name: Option<&str>,
) -> String {
    let (p, s) = match prefix_suffix_name {
        Some(k) => (
            config::get_str(&format!("iosys.{k}_system_name_prefix")).unwrap_or_default(),
            config::get_str(&format!("iosys.{k}_system_name_suffix")).unwrap_or_default(),
        ),
        None => (String::new(), String::new()),
    };
    format!("{p}{prefix}{name}{suffix}{s}")
}

fn is_generic(label: &str, base: &str) -> bool {
    label
        .strip_prefix(base)
        .and_then(|r| r.strip_prefix('['))
        .and_then(|r| r.strip_suffix(']'))
        .is_some_and(|d| d.bytes().all(|c| c.is_ascii_digit()))
}

fn is_word(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '$')
}

/// Split `base[idx]` into `(base, idx)`.
fn split_indexed(var: &str) -> Option<(&str, usize)> {
    let (b, r) = var.split_once('[')?;
    let d = r.strip_suffix(']')?;
    if !is_word(b) || d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((b, d.parse().ok()?))
}

/// Find a list of signals by name, `base[i:j]` slice or base name
/// (`InputOutputSystem._find_signals`). Returns `None` if any is missing.
pub fn find_signals(names: &[&str], labels: &[String]) -> Option<Vec<usize>> {
    let index: HashMap<&str, usize> = labels
        .iter()
        .enumerate()
        .map(|(i, l)| (l.as_str(), i))
        .collect();
    let mut out = Vec::new();
    for &name in names {
        let slice = name
            .strip_suffix(']')
            .and_then(|r| r.split_once('['))
            .and_then(|(b, r)| {
                let (s, e) = r.split_once(':')?;
                let ok = |x: &str| x.bytes().all(|c| c.is_ascii_digit());
                (is_word(b) && ok(s) && ok(e))
                    .then(|| (b, s.parse::<usize>().ok(), e.parse::<usize>().ok()))
            });
        if let Some((base, start, stop)) = slice {
            for (i, var) in labels.iter().enumerate() {
                if let Some((b, k)) = split_indexed(var) {
                    if b == base && start.is_none_or(|s| k >= s) && stop.is_none_or(|e| k < e) {
                        out.push(i);
                    }
                }
            }
        } else if is_word(name) && !index.contains_key(name) {
            for (i, var) in labels.iter().enumerate() {
                if split_indexed(var).is_some_and(|(b, _)| b == name) {
                    out.push(i);
                }
            }
        } else {
            out.push(*index.get(name)?);
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

// ---------------------------------------------------------------------------
// Shared I/O data and trait
// ---------------------------------------------------------------------------

/// Names and timebase shared by every I/O system (`InputOutputSystem`
/// attributes).
#[derive(Debug, Clone, PartialEq)]
pub struct IoSignals {
    /// System name.
    pub name: String,
    /// Input signal labels.
    pub inputs: Vec<String>,
    /// Output signal labels.
    pub outputs: Vec<String>,
    /// State labels (empty for systems without states).
    pub states: Vec<String>,
    /// Timebase.
    pub dt: Timebase,
    /// Per-system representation format (`None` → `iosys.repr_format`).
    pub repr_format: Option<String>,
}

impl IoSignals {
    /// Construct with generic labels and a generic name.
    pub fn new(ninputs: usize, noutputs: usize, nstates: usize, dt: Timebase) -> Self {
        IoSignals {
            name: generic_system_name(),
            inputs: generic_labels("u", ninputs),
            outputs: generic_labels("y", noutputs),
            states: generic_labels("x", nstates),
            dt,
            repr_format: None,
        }
    }
}

/// Purpose: Common interface of all input/output systems (`InputOutputSystem`).
/// Rationale: Python uses a base class; Rust uses a trait over a shared [`IoSignals`] record so every system type gets naming, lookup and timebase queries for free.
/// Reference: Req: SRS-IOSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, InputOutputSystem
pub trait InputOutputSystem {
    /// Shared I/O record.
    fn io(&self) -> &IoSignals;
    /// Mutable shared I/O record.
    fn io_mut(&mut self) -> &mut IoSignals;
    /// Python class name (for reprs).
    fn class_name(&self) -> &'static str;

    /// Whether the system type carries states (python `nstates is not None`).
    fn has_states(&self) -> bool {
        true
    }
    /// System-specific loadable representation (`_repr_eval_`).
    fn repr_eval(&self) -> String {
        self.repr_info(false)
    }
    /// HTML/LaTeX representation (`_repr_html_`), if any.
    fn repr_html(&self) -> Option<String> {
        None
    }

    /// System name.
    fn name(&self) -> &str {
        &self.io().name
    }
    /// Set the system name.
    fn set_name(&mut self, name: &str) -> Result<()> {
        if name.contains('.') {
            return Err(Error::Value(format!(
                "invalid system name '{name}' ('.' not allowed)"
            )));
        }
        self.io_mut().name = name.to_string();
        Ok(())
    }
    /// Number of inputs.
    fn ninputs(&self) -> usize {
        self.io().inputs.len()
    }
    /// Number of outputs.
    fn noutputs(&self) -> usize {
        self.io().outputs.len()
    }
    /// Number of states.
    fn nstates(&self) -> usize {
        self.io().states.len()
    }
    /// Timebase.
    fn dt(&self) -> Timebase {
        self.io().dt
    }
    /// Input labels.
    fn input_labels(&self) -> &[String] {
        &self.io().inputs
    }
    /// Output labels.
    fn output_labels(&self) -> &[String] {
        &self.io().outputs
    }
    /// State labels.
    fn state_labels(&self) -> &[String] {
        &self.io().states
    }
    /// `(noutputs, ninputs)`.
    fn shape(&self) -> (usize, usize) {
        (self.noutputs(), self.ninputs())
    }

    /// Rename inputs (`set_inputs`); the count may not change.
    fn set_inputs(&mut self, inputs: SignalSpec, prefix: &str) -> Result<()> {
        let v = process_signal_list(&inputs, prefix);
        check_signal_names(&v)?;
        if v.len() != self.ninputs() {
            return Err(Error::Value(format!(
                "number of inputs ({}) does not match system ({})",
                v.len(),
                self.ninputs()
            )));
        }
        self.io_mut().inputs = v;
        Ok(())
    }
    /// Rename outputs (`set_outputs`).
    fn set_outputs(&mut self, outputs: SignalSpec, prefix: &str) -> Result<()> {
        let v = process_signal_list(&outputs, prefix);
        check_signal_names(&v)?;
        if v.len() != self.noutputs() {
            return Err(Error::Value(format!(
                "number of outputs ({}) does not match system ({})",
                v.len(),
                self.noutputs()
            )));
        }
        self.io_mut().outputs = v;
        Ok(())
    }
    /// Rename states (`set_states`).
    fn set_states(&mut self, states: SignalSpec, prefix: &str) -> Result<()> {
        let v = process_signal_list(&states, prefix);
        if v.len() != self.nstates() {
            return Err(Error::Value(format!(
                "number of states ({}) does not match system ({})",
                v.len(),
                self.nstates()
            )));
        }
        self.io_mut().states = v;
        Ok(())
    }
    /// Index of an input by name (`find_input`).
    fn find_input(&self, name: &str) -> Option<usize> {
        self.io().inputs.iter().position(|l| l == name)
    }
    /// Indices of inputs by name/pattern (`find_inputs`).
    fn find_inputs(&self, names: &[&str]) -> Option<Vec<usize>> {
        find_signals(names, &self.io().inputs)
    }
    /// Index of an output by name (`find_output`).
    fn find_output(&self, name: &str) -> Option<usize> {
        self.io().outputs.iter().position(|l| l == name)
    }
    /// Indices of outputs by name/pattern (`find_outputs`).
    fn find_outputs(&self, names: &[&str]) -> Option<Vec<usize>> {
        find_signals(names, &self.io().outputs)
    }
    /// Index of a state by name (`find_state`).
    fn find_state(&self, name: &str) -> Option<usize> {
        self.io().states.iter().position(|l| l == name)
    }
    /// Indices of states by name/pattern (`find_states`).
    fn find_states(&self, names: &[&str]) -> Option<Vec<usize>> {
        find_signals(names, &self.io().states)
    }

    /// Update names (`update_names`): any `Some` argument replaces the
    /// corresponding labels.
    fn update_names(
        &mut self,
        name: Option<&str>,
        inputs: Option<SignalSpec>,
        outputs: Option<SignalSpec>,
        states: Option<SignalSpec>,
    ) -> Result<()> {
        if let Some(n) = name {
            self.set_name(n)?;
        }
        if let Some(s) = inputs {
            self.set_inputs(s, "u")?;
        }
        if let Some(s) = outputs {
            self.set_outputs(s, "y")?;
        }
        if let Some(s) = states {
            self.set_states(s, "x")?;
        }
        Ok(())
    }

    /// Copy the system and signal names of another system (`_copy_names`).
    fn copy_names_from(&mut self, sys: &dyn InputOutputSystem, prefix_suffix_name: Option<&str>) {
        let name = extended_system_name(sys.name(), "", "", prefix_suffix_name);
        let io = self.io_mut();
        io.name = name;
        if io.inputs.len() == sys.ninputs() {
            io.inputs = sys.input_labels().to_vec();
        }
        if io.outputs.len() == sys.noutputs() {
            io.outputs = sys.output_labels().to_vec();
        }
        if !io.states.is_empty() && io.states.len() == sys.nstates() {
            io.states = sys.state_labels().to_vec();
        }
    }

    /// Continuous-time check (`isctime`).
    fn isctime(&self, strict: bool) -> bool {
        match self.dt() {
            Timebase::Unspecified => !strict,
            t => t.is_continuous(),
        }
    }
    /// Discrete-time check (`isdtime`).
    fn isdtime(&self, strict: bool) -> bool {
        match self.dt() {
            Timebase::Unspecified => !strict,
            t => t.is_discrete(),
        }
    }
    /// Single-input single-output check (`issiso`).
    fn issiso(&self) -> bool {
        self.ninputs() == 1 && self.noutputs() == 1
    }

    /// Representation format in effect (`repr_format` property).
    fn repr_format(&self) -> String {
        self.io().repr_format.clone().unwrap_or_else(|| {
            config::get_str("iosys.repr_format").unwrap_or_else(|| "eval".into())
        })
    }

    /// `dt` suffix used in representations (`_dt_repr`).
    fn dt_repr(&self, separator: &str, space: &str) -> String {
        if Timebase::default_dt() != self.dt() {
            format!("{separator}dt{space}={space}{}", self.dt().repr())
        } else {
            String::new()
        }
    }

    /// Info representation `<Class name: [inputs] -> [outputs]>` (`_repr_info_`).
    fn repr_info(&self, html: bool) -> String {
        let out = format!(
            "<{} {}: {} -> {}{}>",
            self.class_name(),
            self.name(),
            py_list(self.input_labels()),
            py_list(self.output_labels()),
            self.dt_repr(", ", "")
        );
        if html {
            out.chars()
                .map(|c| match c {
                    '$' => r"\$".to_string(),
                    '<' => "&lt;".to_string(),
                    '>' => "&gt;".to_string(),
                    c => c.to_string(),
                })
                .collect()
        } else {
            out
        }
    }

    /// Python `__str__` of the base class.
    fn str_info(&self) -> String {
        let mut out = format!("<{}>: {}", self.class_name(), self.name());
        out += &format!(
            "\nInputs ({}): {}",
            self.ninputs(),
            py_list(self.input_labels())
        );
        out += &format!(
            "\nOutputs ({}): {}",
            self.noutputs(),
            py_list(self.output_labels())
        );
        if self.has_states() {
            out += &format!(
                "\nStates ({}): {}",
                self.nstates(),
                py_list(self.state_labels())
            );
        }
        out += &self.dt_repr("\n", " ");
        out
    }

    /// Keyword part of eval reprs (`_label_repr`).
    fn label_repr(&self, show_count: Option<bool>) -> String {
        let show_count =
            show_count.unwrap_or_else(|| config::get_bool("iosys.repr_show_count").unwrap_or(true));
        let mut out = String::new();
        let mut count = 0usize;
        if !is_generic(self.name(), "sys") {
            let spec = format!("name='{}'", self.name());
            count += spec.len();
            out += &spec;
        }
        for (sig_name, def, labels) in [
            ("states", "x", self.state_labels()),
            ("outputs", "y", self.output_labels()),
            ("inputs", "u", self.input_labels()),
        ] {
            if sig_name == "states" && !self.has_states() {
                continue;
            }
            let spec = if labels.iter().any(|l| !is_generic(l, def)) {
                format!("{sig_name}={}", py_list(labels))
            } else if show_count {
                format!("{sig_name}={}", labels.len())
            } else {
                String::new()
            };
            if count == 0 {
                count = spec.len();
            } else if count + spec.len() > 72 {
                out += ",\n";
                count = spec.len();
            } else if !spec.is_empty() {
                out += ", ";
                count += spec.len() + 2;
            }
            out += &spec;
        }
        out
    }
}

/// Python list repr of strings: `['a', 'b']`.
pub fn py_list(v: &[String]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|s| format!("'{s}'"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Purpose: Check whether a system is single-input single-output (`issiso`).
/// Rationale: Scalars are represented by `None`, which counts as SISO unless `strict`.
/// Reference: Req: SRS-IOSYS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, issiso
pub fn issiso(sys: Option<&dyn InputOutputSystem>, strict: bool) -> Result<bool> {
    match sys {
        None if !strict => Ok(true),
        None => Err(Error::Value("Object is not an I/O or LTI system".into())),
        Some(s) => Ok(s.issiso()),
    }
}

/// Purpose: Return the timebase of a system (`timebase`).
/// Rationale: With `strict`, `dt = True` is returned as 1.0; scalars (`None`) have no timebase.
/// Reference: Req: SRS-IOSYS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, timebase
pub fn timebase(sys: Option<&dyn InputOutputSystem>, strict: bool) -> Option<Timebase> {
    let s = sys?;
    match s.dt() {
        Timebase::Unspecified => None,
        Timebase::DiscreteUnspecified if strict => Some(Timebase::Discrete(1.0)),
        t => Some(t),
    }
}

/// Purpose: Find the common timebase when interconnecting systems (`common_timebase`).
/// Rationale: `None` is compatible with anything, `True` adopts the other discrete period, otherwise periods must be close.
/// Reference: Req: SRS-IOSYS-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, common_timebase
pub fn common_timebase(dt1: Timebase, dt2: Timebase) -> Result<Timebase> {
    let err = || Error::Value("Systems have incompatible timebases".into());
    match (dt1, dt2) {
        (Timebase::Unspecified, d) => Ok(d),
        (d, Timebase::Unspecified) => Ok(d),
        (Timebase::DiscreteUnspecified, d) => {
            if d.is_discrete() {
                Ok(d)
            } else {
                Err(err())
            }
        }
        (d, Timebase::DiscreteUnspecified) => {
            if d.is_discrete() {
                Ok(d)
            } else {
                Err(err())
            }
        }
        (Timebase::Continuous, Timebase::Continuous) => Ok(Timebase::Continuous),
        (Timebase::Discrete(a), Timebase::Discrete(b))
            if (a - b).abs() <= 1e-8 + 1e-5 * b.abs() =>
        {
            Ok(dt1)
        }
        _ => Err(err()),
    }
}

/// Purpose: Check whether a system (or bare timebase) is discrete time (`isdtime`).
/// Rationale: `sys` and `dt` are mutually exclusive as in python; neither given means a constant.
/// Reference: Req: SRS-IOSYS-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, isdtime
pub fn isdtime(
    sys: Option<&dyn InputOutputSystem>,
    strict: bool,
    dt: Option<Timebase>,
) -> Result<bool> {
    match (sys, dt) {
        (Some(_), Some(_)) => Err(Error::Type(
            "passing both system and timebase not allowed".into(),
        )),
        (Some(s), None) => Ok(s.isdtime(strict)),
        (None, Some(Timebase::Unspecified)) | (None, None) => Ok(!strict),
        (None, Some(d)) => Ok(d.is_discrete()),
    }
}

/// Purpose: Check whether a system (or bare timebase) is continuous time (`isctime`).
/// Rationale: Mirror of [`isdtime`].
/// Reference: Req: SRS-IOSYS-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, isctime
pub fn isctime(
    sys: Option<&dyn InputOutputSystem>,
    dt: Option<Timebase>,
    strict: bool,
) -> Result<bool> {
    match (sys, dt) {
        (Some(_), Some(_)) => Err(Error::Type(
            "passing both system and timebase not allowed".into(),
        )),
        (Some(s), None) => Ok(s.isctime(strict)),
        (None, Some(Timebase::Unspecified)) | (None, None) => Ok(!strict),
        (None, Some(d)) => Ok(d.is_continuous()),
    }
}

/// Purpose: Return a representation of an I/O system (`iosys_repr`).
/// Rationale: Dispatches on `'info'`, `'eval'`, `'latex'` like python; unknown formats are a `Value` error.
/// Reference: Req: SRS-IOSYS-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, iosys_repr
pub fn iosys_repr(sys: &dyn InputOutputSystem, format: Option<&str>) -> Result<String> {
    let f = format
        .map(str::to_string)
        .unwrap_or_else(|| config::get_str("iosys.repr_format").unwrap_or_else(|| "eval".into()));
    match f.as_str() {
        "info" => Ok(sys.repr_info(false)),
        "eval" => Ok(sys.repr_eval()),
        "latex" => Ok(sys.repr_html().unwrap_or_default()),
        _ => Err(Error::Value(format!("format '{f}' unknown"))),
    }
}

// ---------------------------------------------------------------------------
// NamedSignal
// ---------------------------------------------------------------------------

/// Purpose: Signal array whose rows can be indexed by name (`NamedSignal`).
/// Rationale: Python subclasses ndarray; here a 2-D array (signal x sample) carries its labels and offers name lookup.
/// Constraints: Only the 2-D (signal, time) layout is provided; multi-trace data is a `Vec<NamedSignal>`.
/// Reference: Req: SRS-IOSYS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, NamedSignal
#[derive(Debug, Clone, PartialEq)]
pub struct NamedSignal {
    /// Data, one row per signal.
    pub data: Vec<Vec<f64>>,
    /// Signal labels (one per row).
    pub signal_labels: Vec<String>,
    /// Optional trace labels.
    pub trace_labels: Option<Vec<String>>,
}

impl NamedSignal {
    /// Construct; labels default to `s[i]`.
    pub fn new(data: Vec<Vec<f64>>, signal_labels: Option<Vec<String>>) -> Result<Self> {
        let labels = signal_labels.unwrap_or_else(|| generic_labels("s", data.len()));
        if labels.len() != data.len() {
            return Err(Error::Value(
                "number of signal labels does not match data".into(),
            ));
        }
        Ok(NamedSignal {
            data,
            signal_labels: labels,
            trace_labels: None,
        })
    }
    /// Row by integer index.
    pub fn row(&self, i: usize) -> Result<&[f64]> {
        self.data
            .get(i)
            .map(|v| v.as_slice())
            .ok_or_else(|| Error::Index(format!("index {i} out of range")))
    }
    /// Row by signal name (python `sig['name']`).
    pub fn get(&self, name: &str) -> Result<&[f64]> {
        let i = self
            .signal_labels
            .iter()
            .position(|l| l == name)
            .ok_or_else(|| Error::Index(format!("signal name '{name}' not found")))?;
        Ok(&self.data[i])
    }
    /// Rows by names or patterns (python `sig[['a', 'b']]`).
    pub fn select(&self, names: &[&str]) -> Result<NamedSignal> {
        let idx = find_signals(names, &self.signal_labels)
            .ok_or_else(|| Error::Index(format!("signals {names:?} not found")))?;
        Ok(NamedSignal {
            data: idx.iter().map(|&i| self.data[i].clone()).collect(),
            signal_labels: idx.iter().map(|&i| self.signal_labels[i].clone()).collect(),
            trace_labels: self.trace_labels.clone(),
        })
    }
}

// ---------------------------------------------------------------------------
// Common constructor keywords
// ---------------------------------------------------------------------------

/// Common constructor keywords of python system factories
/// (`name=`, `inputs=`, `outputs=`, `states=`, `dt=`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IoOptions {
    /// System name (`None` → generic `sys[k]`).
    pub name: Option<String>,
    /// Input labels or count.
    pub inputs: Option<SignalSpec>,
    /// Output labels or count.
    pub outputs: Option<SignalSpec>,
    /// State labels or count.
    pub states: Option<SignalSpec>,
    /// Timebase (`None` → `config.defaults['control.default_dt']`, or
    /// unspecified for static systems).
    pub dt: Option<Timebase>,
}

impl IoOptions {
    /// Options with only a timebase.
    pub fn dt(dt: Timebase) -> Self {
        IoOptions {
            dt: Some(dt),
            ..Default::default()
        }
    }
    /// Options with only a name.
    pub fn named(name: &str) -> Self {
        IoOptions {
            name: Some(name.to_string()),
            ..Default::default()
        }
    }

    /// Apply the names in these options to a system (counts must match).
    pub fn apply(&self, sys: &mut dyn InputOutputSystem) -> Result<()> {
        if let Some(n) = &self.name {
            sys.set_name(n)?;
        }
        if let Some(s) = &self.inputs {
            sys.set_inputs(s.clone(), "u")?;
        }
        if let Some(s) = &self.outputs {
            sys.set_outputs(s.clone(), "y")?;
        }
        if let Some(s) = &self.states {
            sys.set_states(s.clone(), "x")?;
        }
        if let Some(dt) = self.dt {
            sys.io_mut().dt = dt;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Index and label argument processing (used by statefbk / stochsys factories)
// ---------------------------------------------------------------------------

/// One entry of an index list: a position or a signal name.
#[derive(Debug, Clone, PartialEq)]
pub enum IndexItem {
    /// Signal position.
    Idx(usize),
    /// Signal label.
    Name(String),
}

/// Index argument of python factories (`control_indices=`, `state_indices=`, ...).
#[derive(Debug, Clone, PartialEq)]
pub enum IndexSpec {
    /// Integer `k`: the first `k` signals (`k > 0`) or the last `-k` (`k <= 0`).
    Count(i64),
    /// Explicit list of positions and/or names.
    List(Vec<IndexItem>),
}

/// Purpose: Resolve an index argument into signal positions (`_process_indices`).
/// Rationale: Same rules as python: `None` means all `length` signals, an integer counts from the start (or from the end when negative), names are looked up in `labels`.
/// Reference: Req: SRS-IOSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, _process_indices
pub fn process_indices(
    arg: Option<&IndexSpec>,
    name: &str,
    labels: &[String],
    length: usize,
) -> Result<Vec<usize>> {
    match arg {
        None => Ok((0..length).collect()),
        Some(IndexSpec::Count(k)) => {
            if *k > 0 {
                Ok((0..*k as usize).collect())
            } else {
                let start = length.saturating_sub(k.unsigned_abs() as usize);
                Ok(if *k == 0 { (0..length).collect() } else { (start..length).collect() })
            }
        }
        Some(IndexSpec::List(v)) => {
            if v.len() > length {
                return Err(Error::Value(format!(
                    "{name}_indices list is too long; max length = {length}"
                )));
            }
            v.iter()
                .map(|it| match it {
                    IndexItem::Idx(i) => Ok(*i),
                    IndexItem::Name(s) => labels
                        .iter()
                        .position(|l| l == s)
                        .ok_or_else(|| Error::Value(format!("'{s}' is not in list"))),
                })
                .collect()
        }
    }
}

/// Purpose: Split system inputs into control and disturbance indices (`_process_control_disturbance_indices`).
/// Rationale: Same complement rules as python; an integer disturbance count is taken from the end of the input vector.
/// Reference: Req: SRS-IOSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, _process_control_disturbance_indices
pub fn process_control_disturbance_indices(
    sys: &dyn InputOutputSystem,
    control_indices: Option<&IndexSpec>,
    disturbance_indices: Option<&IndexSpec>,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let m = sys.ninputs();
    match (control_indices, disturbance_indices) {
        (None, None) => Ok(((0..m).collect(), (0..m).collect())),
        (Some(c), _) => {
            let ctrl = process_indices(Some(c), "control", sys.input_labels(), m)?;
            let dist = (0..m).filter(|i| !ctrl.contains(i)).collect();
            Ok((ctrl, dist))
        }
        (None, Some(d)) => {
            let d = match d {
                IndexSpec::Count(k) => IndexSpec::Count(-k),
                other => other.clone(),
            };
            let dist = process_indices(Some(&d), "disturbance", sys.input_labels(), m)?;
            let ctrl = (0..m).filter(|i| !dist.contains(i)).collect();
            Ok((ctrl, dist))
        }
    }
}

/// Label argument of python factories: a format string with `{i}` or a list.
#[derive(Debug, Clone, PartialEq)]
pub enum LabelSpec {
    /// Format string, `{i}` replaced by the signal index.
    Format(String),
    /// Explicit labels.
    List(Vec<String>),
}

/// Purpose: Resolve a label argument against its default list (`_process_labels`).
/// Rationale: Same rules as python: a format string is expanded over the default length, a list must have the default length.
/// Reference: Req: SRS-IOSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, _process_labels
pub fn process_labels(
    labels: Option<&LabelSpec>,
    name: &str,
    default: Vec<String>,
) -> Result<Vec<String>> {
    match labels {
        None => Ok(default),
        Some(LabelSpec::Format(f)) => Ok((0..default.len())
            .map(|i| f.replace("{i}", &i.to_string()))
            .collect()),
        Some(LabelSpec::List(v)) => {
            if v.len() != default.len() {
                return Err(Error::Value(format!(
                    "incorrect length of {name}_labels: {} instead of {}",
                    v.len(),
                    default.len()
                )));
            }
            Ok(v.clone())
        }
    }
}
