//! Nonlinear input/output systems (port of `control/nlsys.py`).
//!
//! * [`NonlinearIOSystem`] / [`nlsys`]: systems defined by update and output
//!   closures plus a parameter dictionary.
//! * [`NlDynamics`]: the evaluation interface shared by nonlinear systems,
//!   interconnections and linear [`StateSpace`] systems, so linear systems
//!   can be simulated, linearized and interconnected the same way.
//! * [`interconnect`] / [`InterconnectedSystem`] (in `interconnect.rs`),
//!   [`input_output_response`] (in `response.rs`), [`find_operating_point`]
//!   and [`linearize`] (in `operating.rs`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::iosys::{
    InputOutputSystem, IoOptions, IoSignals, SignalSpec, Timebase, common_timebase,
    extended_system_name, generic_labels, process_signal_list,
};
use crate::linalg::Mat;
use crate::statesp::{LinearICSystem, StateSpace};

pub mod interconnect;
pub mod operating;
pub mod response;

pub use interconnect::{
    Connections, InterconnectOptions, InterconnectedSystem, SigSpec, Spec, SpecList, SysSpec,
    connection_table, interconnect,
};
pub use operating::{
    FindOperatingPointOptions, OperatingPoint, find_eqpt, find_operating_point, linearize,
};
pub use response::{InputOutputResponse, IoResponseOptions, input_output_response};

/// Parameter dictionary passed to update/output functions (python `params` dict).
pub type Params = BTreeMap<String, f64>;

/// Update or output function `f(t, x, u, params)`.
pub type SysFn = Arc<dyn Fn(f64, &[f64], &[f64], &Params) -> Vec<f64> + Send + Sync>;

/// Purpose: Evaluation interface of every system that can be simulated, linearized or interconnected (python `_rhs`, `_out`, `params`).
/// Rationale: Python relies on duck typing over `InputOutputSystem` subclasses; a trait lets `NonlinearIOSystem`, `InterconnectedSystem`, `StateSpace` and `LinearICSystem` be mixed in one subsystem list. Parameters are passed explicitly instead of python's mutable `_current_params`, which keeps systems shareable (`Arc`).
/// Reference: Req: SRS-NLSYS-001, SRS-NLSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, NonlinearIOSystem._rhs _out _update_params
pub trait NlDynamics: InputOutputSystem + Send + Sync + fmt::Debug {
    /// Default parameter values of this system.
    fn params(&self) -> &Params;

    /// State derivative (continuous time) or next state (discrete time)
    /// with fully merged parameters.
    fn rhs(&self, t: f64, x: &[f64], u: &[f64], params: &Params) -> Result<Vec<f64>>;

    /// Output with fully merged parameters.
    fn out(&self, t: f64, x: &[f64], u: &[f64], params: &Params) -> Result<Vec<f64>>;

    /// The linear realization when this system is a [`StateSpace`].
    fn as_statespace(&self) -> Option<&StateSpace> {
        None
    }

    /// Defaults overridden by `params` (python `_update_params`).
    fn merged_params(&self, params: Option<&Params>) -> Params {
        let mut p = self.params().clone();
        if let Some(extra) = params {
            p.extend(extra.iter().map(|(k, v)| (k.clone(), *v)));
        }
        p
    }

    /// Public `dynamics(t, x, u, params)`.
    fn nl_dynamics(&self, t: f64, x: &[f64], u: &[f64], params: Option<&Params>) -> Result<Vec<f64>> {
        self.rhs(t, x, u, &self.merged_params(params))
    }

    /// Public `output(t, x, u, params)`.
    fn nl_output(&self, t: f64, x: &[f64], u: &[f64], params: Option<&Params>) -> Result<Vec<f64>> {
        self.out(t, x, u, &self.merged_params(params))
    }

    /// Linearize about `(x0, u0)` by forward differences (`linearize` method).
    fn linearize_at(
        &self,
        x0: &[f64],
        u0: &[f64],
        t: f64,
        params: Option<&Params>,
        eps: f64,
    ) -> Result<StateSpace> {
        operating::linearize_impl(self, x0, u0, t, params, eps)
    }
}

static EMPTY_PARAMS: std::sync::LazyLock<Params> = std::sync::LazyLock::new(Params::new);

impl NlDynamics for StateSpace {
    fn params(&self) -> &Params {
        &EMPTY_PARAMS
    }
    fn rhs(&self, t: f64, x: &[f64], u: &[f64], _p: &Params) -> Result<Vec<f64>> {
        self.dynamics(t, x, u)
    }
    fn out(&self, t: f64, x: &[f64], u: &[f64], _p: &Params) -> Result<Vec<f64>> {
        self.output(t, x, u)
    }
    fn as_statespace(&self) -> Option<&StateSpace> {
        Some(self)
    }
}

impl NlDynamics for LinearICSystem {
    fn params(&self) -> &Params {
        &EMPTY_PARAMS
    }
    fn rhs(&self, t: f64, x: &[f64], u: &[f64], _p: &Params) -> Result<Vec<f64>> {
        self.ss.dynamics(t, x, u)
    }
    fn out(&self, t: f64, x: &[f64], u: &[f64], _p: &Params) -> Result<Vec<f64>> {
        self.ss.output(t, x, u)
    }
    fn as_statespace(&self) -> Option<&StateSpace> {
        Some(&self.ss)
    }
}

/// Purpose: Nonlinear input/output system defined by update and output functions (`NonlinearIOSystem`).
/// Rationale: Python callables become shared closures `f(t, x, u, params)`; a missing update function means a static system and a missing output function means `y = x` (python's defaults).
/// Assumptions: The state count is known at construction (python allows deferring it to simulation time).
/// Reference: Req: SRS-NLSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, NonlinearIOSystem
#[derive(Clone)]
pub struct NonlinearIOSystem {
    /// Names and timebase.
    pub io: IoSignals,
    /// Default parameter values.
    pub params: Params,
    /// Update function (`None` for static systems).
    pub updfcn: Option<SysFn>,
    /// Output function (`None` → `y = x[:noutputs]`).
    pub outfcn: Option<SysFn>,
}

impl fmt::Debug for NonlinearIOSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NonlinearIOSystem")
            .field("io", &self.io)
            .field("params", &self.params)
            .finish()
    }
}

impl NonlinearIOSystem {
    /// Create a nonlinear system (`NonlinearIOSystem(updfcn, outfcn, params=, **kwargs)`).
    ///
    /// Signal counts come from `opts`; unspecified inputs default to none,
    /// unspecified outputs default to the states when no output function is
    /// given. A missing `dt` uses `control.default_dt`.
    pub fn new(
        updfcn: Option<SysFn>,
        outfcn: Option<SysFn>,
        params: Params,
        opts: &IoOptions,
    ) -> Result<Self> {
        let labels = |s: &Option<SignalSpec>, p: &str| s.as_ref().map(|s| process_signal_list(s, p));
        let states = labels(&opts.states, "x");
        let inputs = labels(&opts.inputs, "u").unwrap_or_default();
        let mut outputs = labels(&opts.outputs, "y");
        let states = match (&updfcn, states) {
            (None, None) => vec![],
            (None, Some(s)) if s.is_empty() => vec![],
            (None, Some(_)) => {
                return Err(Error::Value(
                    "states specified but no update function given.".into(),
                ));
            }
            (Some(_), Some(s)) => s,
            (Some(_), None) => {
                return Err(Error::Value(
                    "number of states must be specified for a nonlinear system".into(),
                ));
            }
        };
        if outfcn.is_none() {
            match &outputs {
                None => outputs = Some(states.clone()),
                Some(o) if o.is_empty() || o.len() == states.len() => {}
                Some(_) => {
                    return Err(Error::Value(
                        "outputs specified but no output function (and nstates not known).".into(),
                    ));
                }
            }
        }
        let outputs = outputs.unwrap_or_default();
        let dt = opts.dt.unwrap_or_else(Timebase::default_dt);
        let name = crate::iosys::name_or_default(opts.name.as_deref(), None)?;
        let io = IoSignals {
            name,
            inputs,
            outputs,
            states,
            dt,
            repr_format: None,
        };
        Ok(NonlinearIOSystem {
            io,
            params,
            updfcn,
            outfcn,
        })
    }

    /// Evaluate a static system `y = h(u)` (`__call__`).
    pub fn call(&self, u: &[f64], params: Option<&Params>) -> Result<Vec<f64>> {
        if self.nstates() != 0 {
            return Err(Error::Type(
                "function evaluation is only supported for static input/output systems".into(),
            ));
        }
        self.nl_output(0.0, &[], u, params)
    }

    /// Whether the system has no states (`_isstatic`).
    pub fn isstatic(&self) -> bool {
        self.nstates() == 0
    }

    /// Public `dynamics(t, x, u, params)`.
    pub fn dynamics(&self, t: f64, x: &[f64], u: &[f64], params: Option<&Params>) -> Result<Vec<f64>> {
        self.nl_dynamics(t, x, u, params)
    }

    /// Public `output(t, x, u, params)`.
    pub fn output(&self, t: f64, x: &[f64], u: &[f64], params: Option<&Params>) -> Result<Vec<f64>> {
        self.nl_output(t, x, u, params)
    }

    /// Linearize about an operating point (`NonlinearIOSystem.linearize`).
    pub fn linearize(&self, x0: &[f64], u0: &[f64], t: f64, params: Option<&Params>) -> Result<StateSpace> {
        self.linearize_at(x0, u0, t, params, 1e-6)
    }

    /// String form (`__str__`).
    pub fn to_str(&self) -> String {
        let mut out = self.str_info();
        if !self.params.is_empty() {
            let keys: Vec<String> = self.params.keys().map(|k| format!("'{k}'")).collect();
            out += &format!("\nParameters: [{}]", keys.join(", "));
        }
        out += "\n\nUpdate: <function>\nOutput: <function>";
        out
    }
}

impl InputOutputSystem for NonlinearIOSystem {
    fn io(&self) -> &IoSignals {
        &self.io
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        &mut self.io
    }
    fn class_name(&self) -> &'static str {
        "NonlinearIOSystem"
    }
}

fn check_len(v: &[f64], n: usize, what: &str) -> Result<()> {
    if v.len() != n {
        return Err(Error::Value(format!(
            "len({what}) must be equal to number of {what}s ({n}); got {}",
            v.len()
        )));
    }
    Ok(())
}

impl NlDynamics for NonlinearIOSystem {
    fn params(&self) -> &Params {
        &self.params
    }
    fn rhs(&self, t: f64, x: &[f64], u: &[f64], params: &Params) -> Result<Vec<f64>> {
        match &self.updfcn {
            None => Ok(vec![]),
            Some(f) => {
                let dx = f(t, x, u, params);
                check_len(&dx, self.nstates(), "state")?;
                Ok(dx)
            }
        }
    }
    fn out(&self, t: f64, x: &[f64], u: &[f64], params: &Params) -> Result<Vec<f64>> {
        match &self.outfcn {
            None => Ok(x.iter().take(self.noutputs()).copied().collect()),
            Some(f) => {
                let y = f(t, x, u, params);
                check_len(&y, self.noutputs(), "output")?;
                Ok(y)
            }
        }
    }
}

/// Purpose: Create a nonlinear I/O system from functions or convert a `StateSpace` system (`nlsys`).
/// Rationale: Python dispatches on the type of the first argument; Rust offers `nlsys` for closures and [`nlsys_from_ss`] for linear systems.
/// Reference: Req: SRS-NLSYS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, nlsys
pub fn nlsys(
    updfcn: Option<SysFn>,
    outfcn: Option<SysFn>,
    params: Params,
    opts: &IoOptions,
) -> Result<NonlinearIOSystem> {
    NonlinearIOSystem::new(updfcn, outfcn, params, opts)
}

/// Wrap a closure as a [`SysFn`].
pub fn sysfn(f: impl Fn(f64, &[f64], &[f64], &Params) -> Vec<f64> + Send + Sync + 'static) -> SysFn {
    Arc::new(f)
}

/// Purpose: Convert a linear system into a `NonlinearIOSystem` (`nlsys(StateSpace)`).
/// Rationale: Keeps the signal names and appends the `converted` name prefix/suffix, as python does.
/// Reference: Req: SRS-NLSYS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, nlsys
pub fn nlsys_from_ss(sys: &StateSpace, opts: &IoOptions) -> Result<NonlinearIOSystem> {
    let s1 = sys.clone();
    let s2 = sys.clone();
    let mut o = opts.clone();
    o.inputs.get_or_insert(SignalSpec::Names(sys.io.inputs.clone()));
    o.outputs.get_or_insert(SignalSpec::Names(sys.io.outputs.clone()));
    o.states.get_or_insert(SignalSpec::Names(sys.io.states.clone()));
    o.dt.get_or_insert(sys.io.dt);
    if o.name.is_none() {
        o.name = Some(extended_system_name(&sys.io.name, "", "", Some("converted")));
    }
    let upd: Option<SysFn> = if sys.nstates() > 0 {
        Some(Arc::new(move |t, x, u, _p| s1.dynamics(t, x, u).unwrap_or_default()))
    } else {
        None
    };
    let nl = NonlinearIOSystem::new(
        upd,
        Some(Arc::new(move |t, x, u, _p| s2.output(t, x, u).unwrap_or_default())),
        Params::new(),
        &o,
    )?;
    if nl.nstates() != sys.nstates() || nl.shape() != sys.shape() {
        return Err(Error::Value(
            "new input, output, or state specification doesn't match system size".into(),
        ));
    }
    Ok(nl)
}

/// Purpose: Static gain system `y = K u` (`_convert_to_iosystem` for scalars and arrays).
/// Rationale: Used by the operator overloads to promote constants to systems.
/// Reference: Req: SRS-NLSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, _convert_to_iosystem
pub fn gain_iosystem(k: &Mat<f64>) -> Result<NonlinearIOSystem> {
    let k2 = k.clone();
    let (p, m) = (k.nrows(), k.ncols());
    NonlinearIOSystem::new(
        None,
        Some(Arc::new(move |_t, _x, u, _p| {
            (0..p).map(|i| (0..m).map(|j| k2[(i, j)] * u[j]).sum()).collect()
        })),
        Params::new(),
        &IoOptions {
            inputs: Some(SignalSpec::Count(m)),
            outputs: Some(SignalSpec::Count(p)),
            dt: Some(Timebase::Unspecified),
            ..Default::default()
        },
    )
}

/// Shared handle to any system with nonlinear dynamics.
pub type DynSys = Arc<dyn NlDynamics>;

fn ident(n: usize, m: usize, k: f64) -> Mat<f64> {
    Mat::from_fn(n, m, |i, j| if i == j { k } else { 0.0 })
}

/// Purpose: Block-diagram operators on nonlinear systems (`__mul__`, `__add__`, `__sub__`, `__neg__`, `feedback`).
/// Rationale: Each python operator builds an `InterconnectedSystem` with explicit connection, input and output maps; these functions build the same maps.
/// Reference: Req: SRS-NLSYS-001, SRS-NLSYS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/nlsys.py, NonlinearIOSystem.__mul__ __add__ __sub__ __neg__ feedback
pub mod ops {
    use super::*;

    /// Series connection `sys2 * sys1` (output of `sys1` feeds `sys2`).
    pub fn series(sys1: DynSys, sys2: DynSys) -> Result<InterconnectedSystem> {
        if sys1.noutputs() != sys2.ninputs() {
            return Err(Error::Value(
                "can't multiply systems with incompatible inputs and outputs".into(),
            ));
        }
        common_timebase(sys1.dt(), sys2.dt())?;
        let (m1, p1, m2, p2) = (sys1.ninputs(), sys1.noutputs(), sys2.ninputs(), sys2.noutputs());
        let mut cm = Mat::zeros(m1 + m2, p1 + p2);
        for i in 0..m2.min(p1) {
            cm[(m1 + i, i)] = 1.0;
        }
        let input_map = Mat::from_fn(m1 + m2, m1, |i, j| if i == j { 1.0 } else { 0.0 });
        let output_map = Mat::from_fn(p2, p1 + p2 + m1 + m2, |i, j| if j == p1 + i { 1.0 } else { 0.0 });
        InterconnectedSystem::from_maps(vec![sys1, sys2], cm, input_map, output_map, None, &IoOptions::default())
    }

    /// Parallel connection `sys1 + sys2` (or `sys1 - sys2` with `sign = -1`).
    pub fn parallel(sys1: DynSys, sys2: DynSys, sign: f64) -> Result<InterconnectedSystem> {
        if sys1.ninputs() != sys2.ninputs() || sys1.noutputs() != sys2.noutputs() {
            return Err(Error::Value(
                "Can't add systems with incompatible numbers of inputs or outputs".into(),
            ));
        }
        let (m, p) = (sys1.ninputs(), sys1.noutputs());
        let cm = Mat::zeros(2 * m, 2 * p);
        let input_map = Mat::from_fn(2 * m, m, |i, j| if i % m == j && m > 0 { 1.0 } else { 0.0 });
        let output_map = Mat::from_fn(p, 2 * p + 2 * m, |i, j| {
            if j == i {
                1.0
            } else if j == p + i {
                sign
            } else {
                0.0
            }
        });
        InterconnectedSystem::from_maps(vec![sys1, sys2], cm, input_map, output_map, None, &IoOptions::default())
    }

    /// Negation `-sys`.
    pub fn negate(sys: DynSys) -> Result<InterconnectedSystem> {
        let (m, p) = (sys.ninputs(), sys.noutputs());
        let dt = sys.dt();
        InterconnectedSystem::from_maps(
            vec![sys],
            Mat::zeros(m, p),
            ident(m, m, 1.0),
            Mat::from_fn(p, p + m, |i, j| if i == j { -1.0 } else { 0.0 }),
            None,
            &IoOptions::dt(dt),
        )
    }

    /// Feedback interconnection of `sys` with `other` (`feedback`, `sign = -1` negative feedback).
    pub fn feedback(sys: DynSys, other: DynSys, sign: f64, params: Option<Params>) -> Result<InterconnectedSystem> {
        if sys.noutputs() != other.ninputs() || other.noutputs() != sys.ninputs() {
            return Err(Error::Value(
                "Can't connect systems with incompatible inputs and outputs".into(),
            ));
        }
        let dt = common_timebase(sys.dt(), other.dt())?;
        let (m1, p1, m2, p2) = (sys.ninputs(), sys.noutputs(), other.ninputs(), other.noutputs());
        let mut cm = Mat::zeros(m1 + m2, p1 + p2);
        for i in 0..m1.min(p2) {
            cm[(i, p1 + i)] = sign;
        }
        for i in 0..m2.min(p1) {
            cm[(m1 + i, i)] = 1.0;
        }
        let input_map = Mat::from_fn(m1 + m2, m1, |i, j| if i == j { 1.0 } else { 0.0 });
        let output_map = Mat::from_fn(p1, p1 + p2 + m1 + m2, |i, j| if i == j { 1.0 } else { 0.0 });
        InterconnectedSystem::from_maps(vec![sys, other], cm, input_map, output_map, params, &IoOptions::dt(dt))
    }
}

/// Flatten / broadcast a vector argument to `size` entries (`_process_vector_argument`).
///
/// A single value is broadcast; a shorter vector is padded with zeros.
pub fn process_vector_argument(arg: &[f64], name: &str, size: usize) -> Result<Vec<f64>> {
    if arg.len() == size {
        return Ok(arg.to_vec());
    }
    if arg.len() == 1 {
        return Ok(vec![arg[0]; size]);
    }
    if arg.len() < size {
        let mut v = arg.to_vec();
        v.resize(size, 0.0);
        return Ok(v);
    }
    Err(Error::Value(format!(
        "inconsistent information to determine size of {name}; expected {size} values, received {}",
        arg.len()
    )))
}

pub(crate) fn generic(prefix: &str, n: usize) -> Vec<String> {
    generic_labels(prefix, n)
}

/// Purpose: Let nonlinear systems be drawn by `phase_plane_plot` (python accepts any `NonlinearIOSystem`).
/// Rationale: The phase-plane trait needs the zero-input vector field with default parameters.
/// Reference: Req: SRS-NLSYS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/phaseplot.py, _create_system
impl crate::phaseplot::PhasePlaneSystem for NonlinearIOSystem {
    fn rhs(&self, t: f64, x: &[f64]) -> Vec<f64> {
        let u = vec![0.0; self.ninputs()];
        NlDynamics::rhs(self, t, x, &u, &self.params).unwrap_or_else(|_| vec![f64::NAN; x.len()])
    }
    fn nstates(&self) -> usize {
        InputOutputSystem::nstates(self)
    }
    fn name(&self) -> String {
        self.io.name.clone()
    }
    fn state_labels(&self) -> Vec<String> {
        self.io.states.clone()
    }
}
