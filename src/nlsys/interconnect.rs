//! Interconnected input/output systems (`InterconnectedSystem`,
//! `interconnect`, `connection_table`).

use std::collections::{BTreeMap, BTreeSet};

use super::{DynSys, NlDynamics, Params};
use crate::error::{Error, Result};
use crate::iosys::{
    InputOutputSystem, IoOptions, IoSignals, SignalSpec, Timebase, common_timebase, find_signals,
    process_signal_list,
};
use crate::linalg::Mat;
use crate::statesp::{LinearICSystem, StateSpace};

/// System part of a signal specification.
#[derive(Debug, Clone, PartialEq)]
pub enum SysSpec {
    /// Index in the system list.
    Index(usize),
    /// System name (may start with `-` for a negative gain).
    Name(String),
}

/// Signal part of a signal specification.
#[derive(Debug, Clone, PartialEq)]
pub enum SigSpec {
    /// Signal index.
    Index(usize),
    /// Several signal indices.
    Indices(Vec<usize>),
    /// Signal name, slice `u[0:2]` or base name (may start with `-`).
    Name(String),
}

/// Purpose: Signal specification used by `interconnect` (python `int`, `'sys.sig'` string or `(sys, sig, gain)` tuple).
/// Rationale: An enum covers the python forms; `From` conversions keep call sites close to python (`"P.u"`, `(0, 1)`, `("P", "y", -1.0)`).
/// Reference: Req: SRS-NLSYS-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, _parse_spec
#[derive(Debug, Clone, PartialEq)]
pub enum Spec {
    /// `'sys'`, `'sys.sig'`, `'-sys.sig'`, `'sys.-sig'` or a bare signal name.
    Str(String),
    /// `(sys, sig, gain)`; `sig = None` selects every signal.
    Tuple(SysSpec, Option<SigSpec>, Option<f64>),
}

impl From<&str> for Spec {
    fn from(s: &str) -> Self {
        Spec::Str(s.to_string())
    }
}
impl From<String> for Spec {
    fn from(s: String) -> Self {
        Spec::Str(s)
    }
}
impl From<usize> for Spec {
    fn from(i: usize) -> Self {
        Spec::Tuple(SysSpec::Index(i), None, None)
    }
}
impl From<(usize, usize)> for Spec {
    fn from((s, i): (usize, usize)) -> Self {
        Spec::Tuple(SysSpec::Index(s), Some(SigSpec::Index(i)), None)
    }
}
impl From<(usize, usize, f64)> for Spec {
    fn from((s, i, g): (usize, usize, f64)) -> Self {
        Spec::Tuple(SysSpec::Index(s), Some(SigSpec::Index(i)), Some(g))
    }
}
impl From<(&str, &str)> for Spec {
    fn from((s, i): (&str, &str)) -> Self {
        Spec::Tuple(SysSpec::Name(s.into()), Some(SigSpec::Name(i.into())), None)
    }
}
impl From<(&str, &str, f64)> for Spec {
    fn from((s, i, g): (&str, &str, f64)) -> Self {
        Spec::Tuple(SysSpec::Name(s.into()), Some(SigSpec::Name(i.into())), Some(g))
    }
}

/// One entry of `inplist` / `outlist`: a single spec or a list of specs
/// that are summed / fanned out together.
#[derive(Debug, Clone, PartialEq)]
pub enum SpecList {
    /// Single specification.
    One(Spec),
    /// List of specifications.
    Many(Vec<Spec>),
}

impl<T: Into<Spec>> From<T> for SpecList {
    fn from(s: T) -> Self {
        SpecList::One(s.into())
    }
}
impl From<Vec<Spec>> for SpecList {
    fn from(v: Vec<Spec>) -> Self {
        SpecList::Many(v)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Input,
    Output,
}

fn labels(sys: &dyn NlDynamics, kind: Kind) -> &[String] {
    match kind {
        Kind::Input => sys.input_labels(),
        Kind::Output => sys.output_labels(),
    }
}

/// Purpose: Resolve a signal specification to `(system index, signal indices, gain)` (`_parse_spec`).
/// Rationale: Same parsing rules as python, including `-` prefixes for negative gain and errors for doubly specified gains.
/// Reference: Req: SRS-NLSYS-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/iosys.py, _parse_spec
fn parse_spec(syslist: &[DynSys], spec: &Spec, kind: Kind) -> Result<(usize, Vec<usize>, f64)> {
    let signame = if kind == Kind::Input { "input" } else { "output" };
    let (sys_spec, sig_spec, gain) = match spec {
        Spec::Str(s) => {
            let parts: Vec<&str> = s.split('.').collect();
            if parts.len() > 2 {
                return Err(Error::Value(format!("couldn't parse signal reference '{s}'")));
            }
            (
                SysSpec::Name(parts[0].to_string()),
                parts.get(1).map(|p| SigSpec::Name(p.to_string())),
                None,
            )
        }
        Spec::Tuple(a, b, g) => (a.clone(), b.clone(), *g),
    };
    let neg_sys = matches!(&sys_spec, SysSpec::Name(n) if n.starts_with('-'));
    let neg_sig = matches!(&sig_spec, Some(SigSpec::Name(n)) if n.starts_with('-'));
    let (sys_spec, sig_spec, gain) = if (neg_sys && gain.is_some())
        || (neg_sig && gain.is_some())
        || (neg_sys && neg_sig)
    {
        return Err(Error::Value(format!("gain specified multiple times '{spec:?}'")));
    } else if neg_sys {
        let SysSpec::Name(n) = &sys_spec else { unreachable!() };
        (SysSpec::Name(n[1..].to_string()), sig_spec, -1.0)
    } else if neg_sig {
        let Some(SigSpec::Name(n)) = &sig_spec else { unreachable!() };
        (sys_spec, Some(SigSpec::Name(n[1..].to_string())), -1.0)
    } else {
        (sys_spec, sig_spec, gain.unwrap_or(1.0))
    };
    let isys = match &sys_spec {
        SysSpec::Index(i) => *i,
        SysSpec::Name(n) => syslist
            .iter()
            .position(|s| s.name() == n)
            .ok_or_else(|| Error::Value(format!("couldn't find system '{n}'")))?,
    };
    let sys = syslist
        .get(isys)
        .ok_or_else(|| Error::Value(format!("system index '{isys}' is out of range")))?;
    let labs = labels(sys.as_ref(), kind);
    let indices = match sig_spec {
        None => (0..labs.len()).collect(),
        Some(SigSpec::Index(i)) => vec![i],
        Some(SigSpec::Indices(v)) => v,
        Some(SigSpec::Name(n)) => find_signals(&[n.as_str()], labs)
            .ok_or_else(|| Error::Value(format!("couldn't find {signame} signal '{n}'")))?,
    };
    if let Some(&bad) = indices.iter().find(|&&i| i >= labs.len()) {
        return Err(Error::Value(format!("{signame} index '{bad}' is out of range")));
    }
    Ok((isys, indices, gain))
}

/// Purpose: Interconnection of input/output systems (`InterconnectedSystem`).
/// Rationale: Stores the subsystem list and the python connection matrices: subsystem inputs `u_s = connect_map y_s + input_map u`, outputs `y = output_map [y_s; u_s]`; the static signals are resolved by python's fixed-point iteration so algebraic loops are detected the same way.
/// Assumptions: Subsystem state, input and output counts are fixed.
/// Constraints: Python's copy of a duplicated subsystem object is not reproduced; duplicate names are renamed `name_k` as python does.
/// Reference: Req: SRS-NLSYS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, InterconnectedSystem
#[derive(Debug, Clone)]
pub struct InterconnectedSystem {
    /// Names and timebase.
    pub io: IoSignals,
    /// Default parameters (union of the subsystem parameters unless given).
    pub params: Params,
    /// Subsystems.
    pub syslist: Vec<DynSys>,
    /// Name → index into `syslist`.
    pub syslist_index: BTreeMap<String, usize>,
    /// Offset of each subsystem's states.
    pub state_offset: Vec<usize>,
    /// Offset of each subsystem's inputs.
    pub input_offset: Vec<usize>,
    /// Offset of each subsystem's outputs.
    pub output_offset: Vec<usize>,
    /// Subsystem inputs x subsystem outputs.
    pub connect_map: Mat<f64>,
    /// Subsystem inputs x external inputs.
    pub input_map: Mat<f64>,
    /// External outputs x (subsystem outputs + subsystem inputs).
    pub output_map: Mat<f64>,
    /// `"implicit"`, `"explicit"` or `None`.
    pub connection_type: Option<String>,
    /// Warnings python would emit (unused signals, duplicate names, ...).
    pub warnings: Vec<String>,
}

impl InterconnectedSystem {
    fn skeleton(
        syslist: Vec<DynSys>,
        params: Option<Params>,
        opts: &IoOptions,
        ninputs_ext: usize,
        noutputs_ext: usize,
    ) -> Result<Self> {
        let mut dt = opts.dt.unwrap_or(Timebase::Unspecified);
        let (mut ns, mut ni, mut no) = (0, 0, 0);
        let (mut so, mut io_, mut oo) = (vec![], vec![], vec![]);
        let mut index = BTreeMap::new();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut warnings = vec![];
        let mut sysnames = vec![];
        for (i, sys) in syslist.iter().enumerate() {
            dt = common_timebase(dt, sys.dt())?;
            so.push(ns);
            io_.push(ni);
            oo.push(no);
            ns += sys.nstates();
            ni += sys.ninputs();
            no += sys.noutputs();
            let name = sys.name().to_string();
            if let Some(c) = counts.get_mut(&name) {
                let new = format!("{name}_{c}");
                *c += 1;
                warnings.push(format!("duplicate name found in system list; renamed to {new}"));
                index.insert(new.clone(), i);
                sysnames.push(new);
            } else {
                counts.insert(name.clone(), 1);
                index.insert(name.clone(), i);
                sysnames.push(name);
            }
        }
        let delim = crate::config::get_str("iosys.state_name_delim").unwrap_or_else(|| "_".into());
        let delim = delim.as_str();
        let states = match &opts.states {
            Some(s) => process_signal_list(s, "x"),
            None => syslist
                .iter()
                .zip(&sysnames)
                .flat_map(|(s, n)| s.state_labels().iter().map(move |x| format!("{n}{delim}{x}")))
                .collect(),
        };
        if states.len() != ns {
            return Err(Error::Value(format!(
                "construction of state labels failed; found: {} labels; expecting {ns}",
                states.len()
            )));
        }
        let inputs = match &opts.inputs {
            Some(s) => process_signal_list(s, "u"),
            None => super::generic("u", ninputs_ext),
        };
        let outputs = match &opts.outputs {
            Some(s) => process_signal_list(s, "y"),
            None => super::generic("y", noutputs_ext),
        };
        let params = params.unwrap_or_else(|| {
            let mut p = Params::new();
            for s in &syslist {
                p.extend(s.params().iter().map(|(k, v)| (k.clone(), *v)));
            }
            p
        });
        let name = crate::iosys::name_or_default(opts.name.as_deref(), None)?;
        Ok(InterconnectedSystem {
            io: IoSignals {
                name,
                inputs,
                outputs,
                states,
                dt,
                repr_format: None,
            },
            params,
            syslist,
            syslist_index: index,
            state_offset: so,
            input_offset: io_,
            output_offset: oo,
            connect_map: Mat::zeros(ni, no),
            input_map: Mat::zeros(ni, ninputs_ext),
            output_map: Mat::zeros(noutputs_ext, no + ni),
            connection_type: None,
            warnings,
        })
    }

    /// Build directly from connection matrices (used by the operators).
    pub fn from_maps(
        syslist: Vec<DynSys>,
        connect_map: Mat<f64>,
        input_map: Mat<f64>,
        output_map: Mat<f64>,
        params: Option<Params>,
        opts: &IoOptions,
    ) -> Result<Self> {
        let mut s = Self::skeleton(syslist, params, opts, input_map.ncols(), output_map.nrows())?;
        if connect_map.nrows() != s.connect_map.nrows() || connect_map.ncols() != s.connect_map.ncols() {
            return Err(Error::Value("Connection map is not the right shape".into()));
        }
        s.connect_map = connect_map;
        s.set_input_map(input_map)?;
        s.set_output_map(output_map)?;
        Ok(s)
    }

    /// Create an interconnected system from explicit connections and
    /// (already parsed) input / output lists (`InterconnectedSystem(...)`).
    pub fn new(
        syslist: Vec<DynSys>,
        connections: &[Vec<Spec>],
        inplist: &[SpecList],
        outlist: &[SpecList],
        params: Option<Params>,
        opts: &IoOptions,
        connection_type: Option<&str>,
    ) -> Result<Self> {
        let nin = match &opts.inputs {
            Some(s) => process_signal_list(s, "u").len(),
            None => inplist.len(),
        };
        let nout = match &opts.outputs {
            Some(s) => process_signal_list(s, "y").len(),
            None => outlist.len(),
        };
        let mut s = Self::skeleton(syslist, params, opts, nin, nout)?;
        s.connection_type = connection_type.map(str::to_string);
        for conn in connections {
            let Some((first, rest)) = conn.split_first() else { continue };
            let inputs = s.parse_input_spec(first)?;
            for ospec in rest {
                let (outs, gain) = s.parse_output_spec(ospec)?;
                if outs.len() != inputs.len() {
                    return Err(Error::Value(format!(
                        "inconsistent number of signals in connecting '{ospec:?}' to '{first:?}'"
                    )));
                }
                for (&ii, &oi) in inputs.iter().zip(&outs) {
                    if oi >= s.connect_map.ncols() {
                        return Err(Error::Value(format!(
                            "can't connect subsystem input to an input ('{ospec:?}')"
                        )));
                    }
                    if s.connect_map[(ii, oi)] != 0.0 {
                        s.warnings.push(format!(
                            "multiple connections given for input {ii}; combining with previous entries"
                        ));
                    }
                    s.connect_map[(ii, oi)] += gain;
                }
            }
        }
        for (index, entry) in inplist.iter().enumerate() {
            let specs: Vec<&Spec> = match entry {
                SpecList::One(sp) => vec![sp],
                SpecList::Many(v) => v.iter().collect(),
            };
            for sp in specs {
                for (j, ui) in s.parse_input_spec(sp)?.into_iter().enumerate() {
                    if index + j >= s.input_map.ncols() {
                        return Err(Error::Value("`inputs` incompatible with `inplist`".into()));
                    }
                    s.input_map[(ui, index + j)] += 1.0;
                }
            }
        }
        for (index, entry) in outlist.iter().enumerate() {
            let specs: Vec<&Spec> = match entry {
                SpecList::One(sp) => vec![sp],
                SpecList::Many(v) => v.iter().collect(),
            };
            for sp in specs {
                let (ys, gain) = s.parse_output_spec(sp)?;
                for (j, yi) in ys.into_iter().enumerate() {
                    if index + j >= s.output_map.nrows() {
                        return Err(Error::Value("`outputs` incompatible with `outlist`".into()));
                    }
                    s.output_map[(index + j, yi)] += gain;
                }
            }
        }
        Ok(s)
    }

    fn parse_input_spec(&self, spec: &Spec) -> Result<Vec<usize>> {
        let (isys, idx, gain) = parse_spec(&self.syslist, spec, Kind::Input)?;
        if gain != 1.0 {
            return Err(Error::Value(format!("gain not allowed in spec '{spec:?}'")));
        }
        Ok(idx.into_iter().map(|i| self.input_offset[isys] + i).collect())
    }

    fn parse_output_spec(&self, spec: &Spec) -> Result<(Vec<usize>, f64)> {
        match parse_spec(&self.syslist, spec, Kind::Output) {
            Ok((isys, idx, gain)) => {
                Ok((idx.into_iter().map(|i| self.output_offset[isys] + i).collect(), gain))
            }
            Err(_) => {
                let (isys, idx, gain) = parse_spec(&self.syslist, spec, Kind::Input)
                    .map_err(|_| Error::Value(format!("couldn't find input or output signal '{spec:?}'")))?;
                let off = self.connect_map.ncols() + self.input_offset[isys];
                Ok((idx.into_iter().map(|i| off + i).collect(), gain))
            }
        }
    }

    /// Replace the connection map (`set_connect_map`).
    pub fn set_connect_map(&mut self, connect_map: Mat<f64>) -> Result<()> {
        if connect_map.nrows() != self.connect_map.nrows() || connect_map.ncols() != self.connect_map.ncols() {
            return Err(Error::Value("Connection map is not the right shape".into()));
        }
        self.connect_map = connect_map;
        Ok(())
    }

    /// Replace the input map (`set_input_map`); the external input count follows its columns.
    pub fn set_input_map(&mut self, input_map: Mat<f64>) -> Result<()> {
        if input_map.nrows() != self.connect_map.nrows() {
            return Err(Error::Value("Input map is not the right shape".into()));
        }
        if input_map.ncols() != self.io.inputs.len() {
            self.io.inputs = super::generic("u", input_map.ncols());
        }
        self.input_map = input_map;
        Ok(())
    }

    /// Replace the output map (`set_output_map`); a map over subsystem outputs only is padded with zeros.
    pub fn set_output_map(&mut self, output_map: Mat<f64>) -> Result<()> {
        let (ni, no) = (self.connect_map.nrows(), self.connect_map.ncols());
        let om = if output_map.ncols() == no {
            Mat::from_fn(output_map.nrows(), no + ni, |i, j| if j < no { output_map[(i, j)] } else { 0.0 })
        } else if output_map.ncols() == no + ni {
            output_map
        } else {
            return Err(Error::Value("Output map is not the right shape".into()));
        };
        if om.nrows() != self.io.outputs.len() {
            self.io.outputs = super::generic("y", om.nrows());
        }
        self.output_map = om;
        Ok(())
    }

    fn sub_params(&self, sys: &DynSys, params: &Params) -> Params {
        let mut p = sys.params().clone();
        p.extend(params.iter().map(|(k, v)| (k.clone(), *v)));
        p
    }

    /// Resolve all subsystem inputs and outputs (`_compute_static_io`).
    fn compute_static_io(&self, t: f64, x: &[f64], u: &[f64], params: &Params) -> Result<(Vec<f64>, Vec<f64>)> {
        let (ni, no) = (self.connect_map.nrows(), self.connect_map.ncols());
        let ext: Vec<f64> = (0..ni)
            .map(|i| (0..u.len().min(self.input_map.ncols())).map(|j| self.input_map[(i, j)] * u[j]).sum())
            .collect();
        let mut ulist = ext.clone();
        let mut ylist = vec![0.0; no + ni];
        let mut cycle = self.syslist.len() + 1;
        while cycle > 0 {
            for (k, sys) in self.syslist.iter().enumerate() {
                let (s0, i0, o0) = (self.state_offset[k], self.input_offset[k], self.output_offset[k]);
                let xs = &x[s0..s0 + sys.nstates()];
                let us = &ulist[i0..i0 + sys.ninputs()];
                let ys = sys.out(t, xs, us, &self.sub_params(sys, params))?;
                ylist[o0..o0 + sys.noutputs()].copy_from_slice(&ys);
                ylist[no + i0..no + i0 + sys.ninputs()].copy_from_slice(us);
            }
            let new: Vec<f64> = (0..ni)
                .map(|i| ext[i] + (0..no).map(|j| self.connect_map[(i, j)] * ylist[j]).sum::<f64>())
                .collect();
            if new == ulist {
                break;
            }
            ulist = new;
            cycle -= 1;
        }
        if cycle == 0 {
            return Err(Error::Value("algebraic loop detected".into()));
        }
        Ok((ulist, ylist))
    }

    fn check_xu(&self, x: &[f64], u: &[f64]) -> Result<()> {
        if x.len() != self.nstates() || u.len() != self.ninputs() {
            return Err(Error::Value(format!(
                "state/input vector has wrong size; expected {} states and {} inputs",
                self.nstates(),
                self.ninputs()
            )));
        }
        Ok(())
    }

    /// Unused subsystem inputs and outputs (`unused_signals`), keyed by
    /// `(system index, signal index)` with value `sysname.signal`.
    pub fn unused_signals(&self) -> (BTreeMap<(usize, usize), String>, BTreeMap<(usize, usize), String>) {
        let (ni, no) = (self.connect_map.nrows(), self.connect_map.ncols());
        let mut used_in = BTreeSet::new();
        let mut used_out = BTreeSet::new();
        for i in 0..ni {
            if (0..self.input_map.ncols()).any(|j| self.input_map[(i, j)] != 0.0) {
                used_in.insert(i);
            }
            for j in 0..no {
                if self.connect_map[(i, j)] != 0.0 {
                    used_in.insert(i);
                    used_out.insert(j);
                }
            }
        }
        for j in 0..self.output_map.ncols() {
            if (0..self.output_map.nrows()).any(|i| self.output_map[(i, j)] != 0.0) {
                used_out.insert(j);
            }
        }
        let mut ins = BTreeMap::new();
        let mut outs = BTreeMap::new();
        for (k, sys) in self.syslist.iter().enumerate() {
            for (s, l) in sys.input_labels().iter().enumerate() {
                if !used_in.contains(&(self.input_offset[k] + s)) {
                    ins.insert((k, s), format!("{}.{l}", sys.name()));
                }
            }
            for (s, l) in sys.output_labels().iter().enumerate() {
                if !used_out.contains(&(self.output_offset[k] + s)) {
                    outs.insert((k, s), format!("{}.{l}", sys.name()));
                }
            }
        }
        (ins, outs)
    }

    fn ignore_map(&self, names: &[String], kind: Kind) -> Result<BTreeMap<(usize, usize), String>> {
        let mut m = BTreeMap::new();
        for name in names {
            if !name.contains('.') {
                let mut found = false;
                for (k, sys) in self.syslist.iter().enumerate() {
                    for (s, l) in labels(sys.as_ref(), kind).iter().enumerate() {
                        if l == name {
                            m.insert((k, s), format!("{}.{name}", sys.name()));
                            found = true;
                        }
                    }
                }
                if !found {
                    let what = if kind == Kind::Input { "input" } else { "output" };
                    return Err(Error::Value(format!(
                        "Couldn't find ignored {what} {name} in subsystems"
                    )));
                }
            } else {
                let (k, idx, _) = parse_spec(&self.syslist, &Spec::Str(name.clone()), kind)?;
                for s in idx {
                    m.insert((k, s), name.clone());
                }
            }
        }
        Ok(m)
    }

    /// Check for unused subsystem signals (`check_unused_signals`).
    ///
    /// Returns the unused, non-ignored `(inputs, outputs)`; when
    /// `print_warning` is set, python's warning texts are appended to
    /// [`InterconnectedSystem::warnings`].
    pub fn check_unused_signals(
        &mut self,
        ignore_inputs: &[String],
        ignore_outputs: &[String],
        print_warning: bool,
    ) -> Result<(Vec<(usize, usize)>, Vec<(usize, usize)>)> {
        let (ui, uo) = self.unused_signals();
        let ii = self.ignore_map(ignore_inputs, Kind::Input)?;
        let io_ = self.ignore_map(ignore_outputs, Kind::Output)?;
        let dropped_in: Vec<_> = ui.keys().filter(|k| !ii.contains_key(k)).copied().collect();
        let dropped_out: Vec<_> = uo.keys().filter(|k| !io_.contains_key(k)).copied().collect();
        if print_warning {
            if !dropped_in.is_empty() {
                let s: Vec<String> = dropped_in.iter().map(|k| format!("{k:?}={}", ui[k])).collect();
                self.warnings.push(format!("Unused input(s) in InterconnectedSystem: {}", s.join("; ")));
            }
            if !dropped_out.is_empty() {
                let s: Vec<String> = dropped_out.iter().map(|k| format!("{k:?} : {}", uo[k])).collect();
                self.warnings.push(format!("Unused output(s) in InterconnectedSystem: {}", s.join("; ")));
            }
            let used_ign_in: Vec<String> =
                ii.iter().filter(|(k, _)| !ui.contains_key(k)).map(|(k, v)| format!("{k:?} : {v}")).collect();
            if !used_ign_in.is_empty() {
                self.warnings.push(format!(
                    "Input(s) specified as ignored is (are) used: {}",
                    used_ign_in.join("; ")
                ));
            }
            let used_ign_out: Vec<String> =
                io_.iter().filter(|(k, _)| !uo.contains_key(k)).map(|(k, v)| format!("{k:?}={v}")).collect();
            if !used_ign_out.is_empty() {
                self.warnings.push(format!(
                    "Output(s) specified as ignored is (are) used: {}",
                    used_ign_out.join("; ")
                ));
            }
        }
        Ok((dropped_in, dropped_out))
    }

    /// Text table of signal sources and destinations (`connection_table`).
    pub fn connection_table(&mut self, show_names: bool, column_width: usize) -> String {
        let mut out = format!("{:<10}{:<cw$}| destination\n", "signal", "| source", cw = column_width);
        out += &"-".repeat(10 + column_width * 2);
        out.push('\n');
        if self.connection_type.as_deref() != Some("implicit") {
            self.warnings.push(
                "connection_table only gives useful output for implicitly-connected systems".into(),
            );
        }
        let mut sigs = BTreeSet::new();
        for s in &self.syslist {
            sigs.extend(s.input_labels().iter().cloned());
            sigs.extend(s.output_labels().iter().cloned());
        }
        for sig in sigs {
            let mut sources = "| ".to_string();
            let mut dests = "| ".to_string();
            if self.find_input(&sig).is_some() {
                sources += "input";
            }
            if self.find_output(&sig).is_some() {
                dests += "output";
            }
            for (idx, sys) in self.syslist.iter().enumerate() {
                let tag = if show_names { sys.name().to_string() } else { format!("system {idx}") };
                if sys.find_output(&sig).is_some() {
                    if !sources.ends_with(' ') {
                        sources += ", ";
                    }
                    sources += &tag;
                }
                if sys.find_input(&sig).is_some() {
                    if !dests.ends_with(' ') {
                        dests += ", ";
                    }
                    dests += &tag;
                }
            }
            if sources.len() >= column_width {
                sources = format!("{}.. ", &sources[..column_width.saturating_sub(3)]);
            }
            if dests.len() > column_width {
                dests = format!("{}.. ", &dests[..column_width.saturating_sub(3)]);
            }
            out += &format!("{sig:<10}{sources:<cw$}{dests:<cw$}\n", cw = column_width);
        }
        out
    }

    /// Equivalent [`LinearICSystem`] when every subsystem is linear
    /// (python's `interconnect` returns one in that case).
    pub fn to_linear_ic(&self) -> Option<Result<LinearICSystem>> {
        let subs: Option<Vec<StateSpace>> =
            self.syslist.iter().map(|s| s.as_statespace().cloned()).collect();
        let subs = subs?;
        Some(LinearICSystem::new(
            subs,
            self.connect_map.clone(),
            self.input_map.clone(),
            self.output_map.clone(),
            self.io.clone(),
            self.connection_type.clone(),
        ))
    }
}

impl InputOutputSystem for InterconnectedSystem {
    fn io(&self) -> &IoSignals {
        &self.io
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        &mut self.io
    }
    fn class_name(&self) -> &'static str {
        "InterconnectedSystem"
    }
}

impl NlDynamics for InterconnectedSystem {
    fn params(&self) -> &Params {
        &self.params
    }
    fn rhs(&self, t: f64, x: &[f64], u: &[f64], params: &Params) -> Result<Vec<f64>> {
        self.check_xu(x, u)?;
        let (ulist, _) = self.compute_static_io(t, x, u, params)?;
        let mut xdot = vec![0.0; self.nstates()];
        for (k, sys) in self.syslist.iter().enumerate() {
            let n = sys.nstates();
            if n == 0 {
                continue;
            }
            let (s0, i0) = (self.state_offset[k], self.input_offset[k]);
            let d = sys.rhs(t, &x[s0..s0 + n], &ulist[i0..i0 + sys.ninputs()], &self.sub_params(sys, params))?;
            xdot[s0..s0 + n].copy_from_slice(&d);
        }
        Ok(xdot)
    }
    fn out(&self, t: f64, x: &[f64], u: &[f64], params: &Params) -> Result<Vec<f64>> {
        self.check_xu(x, u)?;
        let (_, ylist) = self.compute_static_io(t, x, u, params)?;
        Ok((0..self.output_map.nrows())
            .map(|i| (0..ylist.len()).map(|j| self.output_map[(i, j)] * ylist[j]).sum())
            .collect())
    }
}

/// How subsystem signals are connected (`connections=` argument).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Connections {
    /// `None`: connect signals with matching names.
    #[default]
    Implicit,
    /// `False`: no connections, no unused-signal check.
    Disabled,
    /// Explicit list of `[input, output, output, ...]` connections.
    Explicit(Vec<Vec<Spec>>),
}

/// Purpose: Keyword arguments of [`interconnect`].
/// Rationale: Defaults equal python's (`connections=None`, `check_unused=True`, `add_unused=False`).
/// Reference: Req: SRS-NLSYS-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, interconnect
#[derive(Debug, Clone, PartialEq)]
pub struct InterconnectOptions {
    /// Connections.
    pub connections: Connections,
    /// External inputs (`inplist`).
    pub inplist: Option<Vec<SpecList>>,
    /// External outputs (`outlist`).
    pub outlist: Option<Vec<SpecList>>,
    /// Names/timebase of the result (`inputs`, `outputs`, `states`, `name`, `dt`).
    pub io: IoOptions,
    /// Parameters (`None` → union of subsystem parameters).
    pub params: Option<Params>,
    /// Check for unused signals.
    pub check_unused: bool,
    /// Add unused subsystem inputs/outputs as external signals.
    pub add_unused: bool,
    /// Subsystem inputs allowed to be unused.
    pub ignore_inputs: Vec<String>,
    /// Subsystem outputs allowed to be unused.
    pub ignore_outputs: Vec<String>,
}

impl Default for InterconnectOptions {
    fn default() -> Self {
        InterconnectOptions {
            connections: Connections::Implicit,
            inplist: None,
            outlist: None,
            io: IoOptions::default(),
            params: None,
            check_unused: true,
            add_unused: false,
            ignore_inputs: vec![],
            ignore_outputs: vec![],
        }
    }
}

fn names_of(spec: &Option<SignalSpec>) -> Option<Vec<String>> {
    match spec {
        Some(SignalSpec::Names(v)) => Some(v.clone()),
        _ => None,
    }
}

fn tuple(isys: usize, isig: usize, gain: f64) -> Spec {
    Spec::Tuple(SysSpec::Index(isys), Some(SigSpec::Index(isig)), Some(gain))
}

/// Resolve bare signal names in `inplist`/`outlist` (python's pre-processing loop).
fn preprocess_list(
    syslist: &[DynSys],
    list: Vec<SpecList>,
    kind: Kind,
    list_none: bool,
    names: Option<Vec<String>>,
) -> Result<(Vec<SpecList>, Vec<String>)> {
    let mut new_list = vec![];
    let mut new_names = if list_none { vec![] } else { names.clone().unwrap_or_default() };
    for (iitem, item) in list.into_iter().enumerate() {
        match item {
            SpecList::One(Spec::Str(s)) if !s.contains('.') => {
                let (sname, gain) = match s.strip_prefix('-') {
                    Some(r) => (r.to_string(), -1.0),
                    None => (s.clone(), 1.0),
                };
                let (mut found_sys, mut found_sig) = (false, false);
                let mut conns: Vec<Vec<Spec>> = vec![];
                for (isys, sys) in syslist.iter().enumerate() {
                    let labs = labels(sys.as_ref(), kind);
                    let idx = find_signals(&[sname.as_str()], labs);
                    if sname == sys.name() {
                        for isig in 0..labs.len() {
                            new_list.push(SpecList::One(tuple(isys, isig, gain)));
                        }
                        found_sys = true;
                    } else if let Some(idx) = idx {
                        let nc: Vec<Spec> = idx.iter().map(|&i| tuple(isys, i, gain)).collect();
                        if conns.is_empty() {
                            conns = nc.into_iter().map(|c| vec![c]).collect();
                            if list_none {
                                if idx.len() != 1 {
                                    new_names.extend(idx.iter().map(|&i| labs[i].clone()));
                                } else {
                                    new_names.push(
                                        names.as_ref().and_then(|n| n.get(iitem).cloned()).unwrap_or_else(|| sname.clone()),
                                    );
                                }
                            }
                        } else {
                            for (i, c) in nc.into_iter().enumerate() {
                                if let Some(v) = conns.get_mut(i) {
                                    v.push(c);
                                }
                            }
                        }
                        found_sig = true;
                    }
                }
                if found_sys && found_sig {
                    return Err(Error::Value(format!("signal '{sname}' is both signal and system name")));
                } else if found_sig {
                    new_list.extend(conns.into_iter().map(SpecList::Many));
                } else if !found_sys {
                    return Err(Error::Value(format!("could not find signal {sname}")));
                }
            }
            SpecList::Many(v) if kind == Kind::Input => {
                let mut sl = vec![];
                for sp in &v {
                    let (isys, idx, gain) = parse_spec(syslist, sp, Kind::Input)?;
                    sl.extend(idx.into_iter().map(|i| tuple(isys, i, gain)));
                }
                new_list.push(SpecList::Many(sl));
            }
            SpecList::One(sp) if kind == Kind::Input => {
                let (isys, idx, gain) = parse_spec(syslist, &sp, Kind::Input)?;
                new_list.extend(idx.into_iter().map(|i| SpecList::One(tuple(isys, i, gain))));
            }
            other => {
                let find = |sp: &Spec| -> Result<Vec<Spec>> {
                    match parse_spec(syslist, sp, Kind::Output) {
                        Ok((osys, idx, gain)) => Ok(idx.into_iter().map(|i| tuple(osys, i, gain)).collect()),
                        Err(_) => {
                            let (isys, idx, gain) = parse_spec(syslist, sp, Kind::Input)
                                .map_err(|_| Error::Value(format!("couldn't find input or output signal '{sp:?}'")))?;
                            let sys = &syslist[isys];
                            Ok(idx
                                .into_iter()
                                .map(|i| {
                                    Spec::Tuple(
                                        SysSpec::Name(sys.name().to_string()),
                                        Some(SigSpec::Name(sys.input_labels()[i].clone())),
                                        Some(gain),
                                    )
                                })
                                .collect())
                        }
                    }
                };
                match other {
                    SpecList::Many(v) => {
                        let mut sl = vec![];
                        for sp in &v {
                            sl.extend(find(sp)?);
                        }
                        new_list.push(SpecList::Many(sl));
                    }
                    SpecList::One(sp) => new_list.extend(find(&sp)?.into_iter().map(SpecList::One)),
                }
            }
        }
    }
    Ok((new_list, new_names))
}

/// Purpose: Interconnect a set of input/output systems (`interconnect`).
/// Rationale: Ports python's pre-processing of implicit (name-matched) and explicit connections and of bare signal names in `inplist`/`outlist`, then builds an [`InterconnectedSystem`]; use [`InterconnectedSystem::to_linear_ic`] for the `LinearICSystem` python returns when every subsystem is linear.
/// Constraints: python warnings are collected in [`InterconnectedSystem::warnings`]; the `debug` keyword is not ported.
/// Reference: Req: SRS-NLSYS-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, interconnect
pub fn interconnect(syslist: Vec<DynSys>, opts: &InterconnectOptions) -> Result<InterconnectedSystem> {
    let mut check_unused = opts.check_unused;
    if !check_unused && (!opts.ignore_inputs.is_empty() || !opts.ignore_outputs.is_empty()) {
        return Err(Error::Value(
            "check_unused is False, but either ignore_inputs or ignore_outputs non-empty".into(),
        ));
    }
    let inputs_names = names_of(&opts.io.inputs);
    let outputs_names = names_of(&opts.io.outputs);
    let (connections, connection_type) = match &opts.connections {
        Connections::Implicit => {
            let mut c = vec![];
            for isys in &syslist {
                for iname in isys.input_labels() {
                    let mut conn = vec![Spec::Str(format!("{}.{iname}", isys.name()))];
                    for osys in &syslist {
                        if osys.output_labels().contains(iname) {
                            conn.push(Spec::Str(format!("{}.{iname}", osys.name())));
                        }
                    }
                    if conn.len() > 1 {
                        c.push(conn);
                    }
                }
            }
            (c, Some("implicit"))
        }
        Connections::Disabled => {
            check_unused = false;
            (vec![], None)
        }
        Connections::Explicit(c) => (c.clone(), Some("explicit")),
    };
    // resolve connection specs to tuples
    let mut new_conns = vec![];
    for conn in &connections {
        let Some((first, rest)) = conn.split_first() else {
            return Err(Error::Value("invalid connection: empty list".into()));
        };
        let (isys, iidx, igain) = parse_spec(&syslist, first, Kind::Input)?;
        let mut nc = vec![Spec::Tuple(SysSpec::Index(isys), Some(SigSpec::Indices(iidx)), Some(igain))];
        for sp in rest {
            let (osys, oidx, ogain) = parse_spec(&syslist, sp, Kind::Output)?;
            nc.push(Spec::Tuple(SysSpec::Index(osys), Some(SigSpec::Indices(oidx)), Some(ogain)));
        }
        new_conns.push(nc);
    }
    // the input spec of a connection carries no gain in InterconnectedSystem
    for nc in &mut new_conns {
        if let Spec::Tuple(_, _, g) = &mut nc[0] {
            if *g == Some(1.0) {
                *g = None;
            }
        }
    }
    let inplist_none = opts.inplist.is_none();
    let outlist_none = opts.outlist.is_none();
    let inplist = opts.inplist.clone().unwrap_or_else(|| {
        inputs_names.clone().unwrap_or_default().into_iter().map(|s| SpecList::One(Spec::Str(s))).collect()
    });
    let outlist = opts.outlist.clone().unwrap_or_else(|| {
        outputs_names.clone().unwrap_or_default().into_iter().map(|s| SpecList::One(Spec::Str(s))).collect()
    });
    let (mut inplist, mut inputs) = preprocess_list(&syslist, inplist, Kind::Input, inplist_none, inputs_names.clone())?;
    let (mut outlist, mut outputs) =
        preprocess_list(&syslist, outlist, Kind::Output, outlist_none, outputs_names.clone())?;
    // python compares the preprocessed (base-name expanded) signal lists
    let count = |s: &Option<SignalSpec>, names: &Vec<String>| {
        if names.is_empty() { s.as_ref().map(|s| process_signal_list(s, "u").len()) } else { Some(names.len()) }
    };
    if let Some(n) = count(&opts.io.inputs, &inputs) {
        if n != inplist.len() && n != 0 {
            return Err(Error::Value("`inputs` incompatible with `inplist`".into()));
        }
    }
    if let Some(n) = count(&opts.io.outputs, &outputs) {
        if n != outlist.len() && n != 0 {
            return Err(Error::Value("`outputs` incompatible with `outlist`".into()));
        }
    }
    let mk_io = |inputs: &Vec<String>, outputs: &Vec<String>, nin: usize, nout: usize| IoOptions {
        inputs: if inputs.len() == nin && nin > 0 {
            Some(SignalSpec::Names(inputs.clone()))
        } else {
            opts.io.inputs.clone().filter(|s| process_signal_list(s, "u").len() == nin)
        },
        outputs: if outputs.len() == nout && nout > 0 {
            Some(SignalSpec::Names(outputs.clone()))
        } else {
            opts.io.outputs.clone().filter(|s| process_signal_list(s, "y").len() == nout)
        },
        ..opts.io.clone()
    };
    let io = mk_io(&inputs, &outputs, inplist.len(), outlist.len());
    let mut newsys = InterconnectedSystem::new(
        syslist.clone(),
        &new_conns,
        &inplist,
        &outlist,
        opts.params.clone(),
        &io,
        connection_type,
    )?;
    if opts.add_unused {
        let (di, dout) = newsys.check_unused_signals(&opts.ignore_inputs, &opts.ignore_outputs, false)?;
        for (isys, isig) in di {
            inplist.push(SpecList::One((isys, isig).into()));
            inputs.push(syslist[isys].input_labels()[isig].clone());
        }
        for (osys, osig) in dout {
            outlist.push(SpecList::One((osys, osig).into()));
            outputs.push(syslist[osys].output_labels()[osig].clone());
        }
        let io = mk_io(&inputs, &outputs, inplist.len(), outlist.len());
        newsys = InterconnectedSystem::new(
            syslist,
            &new_conns,
            &inplist,
            &outlist,
            opts.params.clone(),
            &io,
            connection_type,
        )?;
    }
    if check_unused {
        newsys.check_unused_signals(&opts.ignore_inputs, &opts.ignore_outputs, true)?;
    }
    Ok(newsys)
}

/// Purpose: Print-style table of signal sources and destinations (`connection_table`).
/// Rationale: Returns the text python prints so callers decide where it goes.
/// Reference: Req: SRS-NLSYS-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, connection_table
pub fn connection_table(sys: &mut InterconnectedSystem, show_names: bool, column_width: usize) -> String {
    sys.connection_table(show_names, column_width)
}
