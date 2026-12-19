//! `create_statefbk_iosystem`: state-feedback controller and closed loop.

use crate::error::{Error, Result};
use crate::iosys::{
    IndexSpec, InputOutputSystem, IoOptions, IoSignals, LabelSpec, SignalSpec, process_indices,
    process_labels,
};
use crate::linalg::{Mat, eye, hstack};
use crate::statesp::{LinearICSystem, StateSpace};

/// Controller implementation (`controller_type=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControllerType {
    /// `'linear'`: a `StateSpace` controller.
    Linear,
    /// `'nonlinear'`: python builds a `NonlinearIOSystem` with gain parameter `K`.
    Nonlinear,
    /// `'iosystem'`: the gain is itself an I/O system acting on `x - xd`.
    IoSystem,
}

/// Feedforward design pattern (`feedfwd_pattern=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FeedfwdPattern {
    /// `'trajgen'`: inputs `xd`, `ud`, `u = ud - K (x - xd)`.
    #[default]
    Trajgen,
    /// `'refgain'`: input `r`, `u = Kf r - K x`.
    Refgain,
}

/// The `gain` argument: a matrix, a gain-scheduling table `(gains, points)`,
/// or an I/O system.
#[derive(Debug, Clone)]
pub enum StatefbkGain {
    /// Constant gain `K` (`ninputs x (nstates + nintegrators)`).
    Matrix(Mat<f64>),
    /// Gain scheduling: one gain per scheduling point.
    Scheduled {
        /// Gains at the scheduling points.
        gains: Vec<Mat<f64>>,
        /// Scheduling points (each of the scheduling-variable dimension).
        points: Vec<Vec<f64>>,
    },
    /// Feedback I/O system acting on the state error.
    System(StateSpace),
}

/// Keyword arguments of [`create_statefbk_iosystem`] (python defaults).
#[derive(Debug, Clone)]
pub struct StatefbkOptions {
    /// Reference gain `Kf` (refgain pattern only).
    pub feedfwd_gain: Option<Mat<f64>>,
    /// Integral action matrix `C_int`.
    pub integral_action: Option<Mat<f64>>,
    /// State estimator (`None`: the system output is the state).
    pub estimator: Option<StateSpace>,
    /// Controller type (`None`: linear, or nonlinear when gain scheduled).
    pub controller_type: Option<ControllerType>,
    /// Desired-state labels (default `xd[i]`).
    pub xd_labels: Option<LabelSpec>,
    /// Desired-input labels (default `ud[i]`).
    pub ud_labels: Option<LabelSpec>,
    /// Reference labels (default `r[i]`).
    pub ref_labels: Option<LabelSpec>,
    /// Feedforward pattern (default `'trajgen'`).
    pub feedfwd_pattern: FeedfwdPattern,
    /// Scheduling variable indices into the controller inputs.
    pub gainsched_indices: Option<IndexSpec>,
    /// `'linear'` (default), `'nearest'` or `'cubic'`.
    pub gainsched_method: String,
    /// System inputs driven by the controller.
    pub control_indices: Option<IndexSpec>,
    /// Estimator outputs used as the state.
    pub state_indices: Option<IndexSpec>,
    /// Controller name.
    pub name: Option<String>,
    /// Controller input labels.
    pub inputs: Option<Vec<String>>,
    /// Controller output labels.
    pub outputs: Option<Vec<String>>,
    /// Controller state labels or count.
    pub states: Option<SignalSpec>,
}

impl Default for StatefbkOptions {
    fn default() -> Self {
        StatefbkOptions {
            feedfwd_gain: None,
            integral_action: None,
            estimator: None,
            controller_type: None,
            xd_labels: None,
            ud_labels: None,
            ref_labels: None,
            feedfwd_pattern: FeedfwdPattern::Trajgen,
            gainsched_indices: None,
            gainsched_method: "linear".into(),
            control_indices: None,
            state_indices: None,
            name: None,
            inputs: None,
            outputs: None,
            states: None,
        }
    }
}

fn cols(m: &Mat<f64>, c0: usize, c1: usize) -> Mat<f64> {
    Mat::from_fn(m.nrows(), c1 - c0, |i, j| m[(i, c0 + j)])
}

fn hcat(blocks: &[Mat<f64>]) -> Result<Mat<f64>> {
    hstack(&blocks.iter().map(|b| b.as_ref()).collect::<Vec<_>>())
}

/// Linear `interconnect(syslist, inplist=inputs, outlist=outputs,
/// add_unused=True)` with implicit connection by signal name.
fn interconnect_named(
    syslist: Vec<StateSpace>,
    inplist: &[String],
    outlist: &[String],
    name: String,
) -> Result<LinearICSystem> {
    let ins: Vec<(usize, String)> = syslist
        .iter()
        .enumerate()
        .flat_map(|(k, s)| s.input_labels().iter().map(move |l| (k, l.clone())))
        .collect();
    let outs: Vec<(usize, String)> = syslist
        .iter()
        .enumerate()
        .flat_map(|(k, s)| s.output_labels().iter().map(move |l| (k, l.clone())))
        .collect();
    let (ms, ps) = (ins.len(), outs.len());
    let mut connect = Mat::<f64>::zeros(ms, ps);
    for (i, (ki, li)) in ins.iter().enumerate() {
        for (j, (ko, lo)) in outs.iter().enumerate() {
            if li == lo && ki != ko {
                connect[(i, j)] = 1.0;
            }
        }
    }
    let mut inputs: Vec<String> = inplist.to_vec();
    let driven = |i: usize, inputs: &[String]| {
        (0..ps).any(|j| connect[(i, j)] != 0.0) || inputs.contains(&ins[i].1)
    };
    let mut extra_in = vec![];
    for i in 0..ms {
        if !driven(i, &inputs) && !extra_in.contains(&ins[i].1) {
            extra_in.push(ins[i].1.clone());
        }
    }
    inputs.extend(extra_in);
    let mut outputs: Vec<String> = outlist.to_vec();
    for (j, (_, lo)) in outs.iter().enumerate() {
        let used = (0..ms).any(|i| connect[(i, j)] != 0.0);
        if !used && !outputs.contains(lo) {
            outputs.push(lo.clone());
        }
    }
    let input_map = Mat::from_fn(ms, inputs.len(), |i, k| {
        if ins[i].1 == inputs[k] && (0..ps).all(|j| connect[(i, j)] == 0.0) {
            1.0
        } else {
            0.0
        }
    });
    let mut output_map = Mat::<f64>::zeros(outputs.len(), ps + ms);
    for (r, lab) in outputs.iter().enumerate() {
        let hits: Vec<usize> = (0..ps).filter(|&j| &outs[j].1 == lab).collect();
        if !hits.is_empty() {
            for j in hits {
                output_map[(r, j)] = 1.0;
            }
        } else if let Some(i) = (0..ms).find(|&i| &ins[i].1 == lab) {
            output_map[(r, ps + i)] = 1.0;
        } else {
            return Err(Error::Value(format!("could not find signal {lab}")));
        }
    }
    let dt = syslist
        .iter()
        .try_fold(syslist[0].io.dt, |d, s| crate::iosys::common_timebase(d, s.io.dt))?;
    let io = IoSignals {
        name,
        inputs,
        outputs,
        states: vec![],
        dt,
        repr_format: None,
    };
    LinearICSystem::new(syslist, connect, input_map, output_map, io, None)
}

/// Purpose: Create a state-feedback controller and the closed-loop system (`create_statefbk_iosystem`).
/// Rationale: Same argument processing, signal naming and controller matrices as python; the closed loop is the name-based linear interconnection of plant, controller and (optional) estimator, with unused signals added.
/// Assumptions: `'nonlinear'` controllers with a constant gain are returned as their (identical) linear realization; gain scheduling needs a `NonlinearIOSystem` and returns `NotImplemented` after python's argument checks.
/// Reference: Req: SRS-STATEFBK-010, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statefbk.py, create_statefbk_iosystem
pub fn create_statefbk_iosystem(
    sys: &StateSpace,
    gain: &StatefbkGain,
    opts: &StatefbkOptions,
) -> Result<(StateSpace, LinearICSystem)> {
    let pattern = opts.feedfwd_pattern;
    if opts.feedfwd_gain.is_some() && pattern != FeedfwdPattern::Refgain {
        return Err(Error::Argument(
            "feedfwd_gain specified but feedfwd_pattern != 'refgain'".into(),
        ));
    }
    let control_indices = process_indices(
        opts.control_indices.as_ref(),
        "control",
        sys.input_labels(),
        sys.ninputs(),
    )?;
    let sys_ninputs = control_indices.len();
    let est_is_sys = opts.estimator.is_none();
    let estimator = opts.estimator.as_ref().unwrap_or(sys);
    let state_indices = process_indices(
        opts.state_indices.as_ref(),
        "state",
        estimator.state_labels(),
        sys.nstates(),
    )?;
    let sys_nstates = state_indices.len();
    if estimator.noutputs() < sys_nstates {
        return Err(Error::Argument(format!(
            "{} output must include the full state",
            if est_is_sys { "system" } else { "estimator" }
        )));
    } else if est_is_sys {
        let ok = state_indices.iter().enumerate().all(|(a, &i)| {
            state_indices.iter().enumerate().all(|(b, &j)| {
                sys.c[(i, j)] == if a == b { 1.0 } else { 0.0 }
            }) && (0..sys.ninputs()).all(|k| sys.d[(i, k)] == 0.0)
        });
        if !ok {
            eprintln!("UserWarning: cannot verify system output is system state");
        }
    }
    let c = match &opts.integral_action {
        Some(ci) => {
            if ci.ncols() != sys_nstates {
                return Err(Error::Argument(
                    "Integral gain size must match system state size".into(),
                ));
            }
            ci.clone()
        }
        None => Mat::zeros(0, sys_nstates),
    };
    let nint = c.nrows();
    let mut controller_type = opts.controller_type;
    let (k, gainsched, fbkctrl) = match gain {
        StatefbkGain::Matrix(k) => {
            if k.nrows() != sys_ninputs || k.ncols() != estimator.noutputs() + nint {
                return Err(Error::Argument(format!(
                    "control gain must be an array of size {sys_ninputs} x {sys_nstates}{}",
                    if nint > 0 { format!("+{nint}") } else { String::new() }
                )));
            }
            (k.clone(), false, None)
        }
        StatefbkGain::Scheduled { .. } => {
            if pattern != FeedfwdPattern::Trajgen {
                return Err(Error::NotImplemented(
                    "Gain scheduling is not implemented for pattern 'refgain'".into(),
                ));
            }
            (Mat::zeros(0, 0), true, None)
        }
        StatefbkGain::System(f) if pattern != FeedfwdPattern::Refgain => {
            if !matches!(controller_type, None | Some(ControllerType::IoSystem)) {
                return Err(Error::Argument(format!(
                    "incompatible controller type '{}'",
                    match controller_type {
                        Some(ControllerType::Linear) => "linear",
                        _ => "nonlinear",
                    }
                )));
            }
            controller_type = Some(ControllerType::IoSystem);
            (Mat::zeros(0, 0), false, Some(f))
        }
        StatefbkGain::System(_) => {
            return Err(Error::Argument("gain must be an array or a tuple".into()));
        }
    };
    let controller_type = match controller_type {
        Some(ControllerType::Linear) if gainsched => {
            return Err(Error::Argument(
                "controller_type 'linear' not allowed for gain scheduled controller".into(),
            ));
        }
        Some(t) => t,
        None if gainsched => ControllerType::Nonlinear,
        None => ControllerType::Linear,
    };
    let inputs = match pattern {
        FeedfwdPattern::Trajgen => {
            let xd = process_labels(
                opts.xd_labels.as_ref(),
                "xd",
                (0..sys_nstates).map(|i| format!("xd[{i}]")).collect(),
            )?;
            let ud = process_labels(
                opts.ud_labels.as_ref(),
                "ud",
                (0..sys_ninputs).map(|i| format!("ud[{i}]")).collect(),
            )?;
            match &opts.inputs {
                Some(v) => v.clone(),
                None => [xd, ud, estimator.output_labels().to_vec()].concat(),
            }
        }
        FeedfwdPattern::Refgain => {
            let r = process_labels(
                opts.ref_labels.as_ref(),
                "r",
                (0..sys_ninputs).map(|i| format!("r[{i}]")).collect(),
            )?;
            match &opts.inputs {
                Some(v) => v.clone(),
                None => [r, estimator.output_labels().to_vec()].concat(),
            }
        }
    };
    let outputs = match &opts.outputs {
        Some(v) => v.clone(),
        None => control_indices
            .iter()
            .map(|&i| sys.input_labels()[i].clone())
            .collect(),
    };
    let states = opts.states.clone().unwrap_or(SignalSpec::Count(nint));
    if let StatefbkGain::Scheduled { gains, points } = gain {
        let idx = process_indices(
            opts.gainsched_indices.as_ref(),
            "gainsched",
            &inputs,
            sys_nstates,
        )?;
        let dim = points.first().map(|p| p.len()).unwrap_or(0);
        if idx.len() != dim {
            return Err(Error::Argument(
                "length of gainsched_indices must match dimension of scheduling variables".into(),
            ));
        }
        if !["linear", "nearest", "cubic"].contains(&opts.gainsched_method.as_str()) {
            return Err(Error::Argument(format!(
                "unknown gain scheduling method '{}'",
                opts.gainsched_method
            )));
        }
        if gains.len() != points.len() {
            return Err(Error::Value("gains and points must have the same length".into()));
        }
        return Err(Error::NotImplemented(
            "gain-scheduled controllers need a NonlinearIOSystem (nlsys), not yet available".into(),
        ));
    }
    let dt_ctrl = sys.io.dt;
    let io_opts = |st: SignalSpec, dt| IoOptions {
        name: opts.name.clone(),
        inputs: Some(SignalSpec::Names(inputs.clone())),
        outputs: Some(SignalSpec::Names(outputs.clone())),
        states: Some(st),
        dt: Some(dt),
    };
    let integ_a = || {
        if sys.isctime(false) {
            Mat::<f64>::zeros(nint, nint)
        } else {
            eye(nint)
        }
    };
    let ctrl = match (controller_type, pattern) {
        (ControllerType::IoSystem, FeedfwdPattern::Trajgen) => {
            let f = fbkctrl.expect("iosystem controller has a feedback system");
            let b = hcat(&[-&f.b, Mat::zeros(f.nstates(), sys_ninputs), f.b.clone()])?;
            let d = hcat(&[-&f.d, eye(sys_ninputs), f.d.clone()])?;
            StateSpace::with_options(
                f.a.clone(),
                b,
                f.c.clone(),
                d,
                &io_opts(SignalSpec::Names(f.state_labels().to_vec()), f.io.dt),
            )?
        }
        (_, FeedfwdPattern::Trajgen) => {
            let b = hcat(&[-&c, Mat::zeros(nint, sys_ninputs), c.clone()])?;
            let cc = -cols(&k, sys_nstates, k.ncols());
            let kp = cols(&k, 0, sys_nstates);
            let d = hcat(&[kp.clone(), eye(sys_ninputs), -&kp])?;
            StateSpace::with_options(integ_a(), b, cc, d, &io_opts(states, dt_ctrl))?
        }
        (ControllerType::Nonlinear, FeedfwdPattern::Refgain) => {
            return Err(Error::Argument(
                "refgain design pattern only supports linear controllers".into(),
            ));
        }
        (_, FeedfwdPattern::Refgain) => {
            let kf = opts.feedfwd_gain.as_ref().ok_or_else(|| {
                Error::Argument("'feedfwd_gain' required for reference gain pattern".into())
            })?;
            if kf.nrows() != sys.ninputs() || kf.ncols() != sys.ninputs() {
                return Err(Error::Argument(
                    "feedfwd_gain is not the right shape".into(),
                ));
            }
            let ei = Mat::from_fn(nint, sys_ninputs, |i, j| if i == j { 1.0 } else { 0.0 });
            let b = hcat(&[-ei, c.clone()])?;
            let cc = -cols(&k, sys_nstates, k.ncols());
            let d = hcat(&[kf.clone(), -cols(&k, 0, sys_nstates)])?;
            StateSpace::with_options(integ_a(), b, cc, d, &io_opts(states, dt_ctrl))?
        }
    };
    let ninp = inputs.len().saturating_sub(sys.nstates());
    let inplist: Vec<String> = inputs[..ninp].to_vec();
    let mut outlist: Vec<String> = sys.output_labels().to_vec();
    outlist.extend(control_indices.iter().map(|&i| sys.input_labels()[i].clone()));
    let mut syslist = vec![sys.clone(), ctrl.clone()];
    if !est_is_sys {
        syslist.push(estimator.clone());
    }
    let name = format!("{}_{}", sys.name(), ctrl.name());
    let closed = interconnect_named(syslist, &inplist, &outlist, name)?;
    Ok((ctrl, closed))
}
