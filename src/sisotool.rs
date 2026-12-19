//! SISO design tool (`control/sisotool.py`).
//!
//! The interactive matplotlib parts of python (mouse clicks on the root
//! locus that update the other panels) have no GUI here: [`sisotool`]
//! computes the four panels for a given gain, and the click handling helpers
//! of `pzmap` ([`crate::pzmap::find_root_locus_gain`]) let an application
//! recompute them for a new gain.

use crate::bdalg::connect;
use crate::config;
use crate::ctrlplot::{ControlPlot, Figure, Line};
use crate::error::{Error, Result};
use crate::freqplot::{BodePlotOptions, DisplayMargins, bode_plot};
use crate::iosys::{InputOutputSystem, IoOptions, SignalSpec, Timebase, common_timebase};
use crate::linalg::{Mat, eye, inv};
use crate::lti::System;
use crate::pzmap::PoleZeroPlotOptions;
use crate::rlocus::root_locus_map;
use crate::statesp::{StateSpace, summing_junction};
use crate::timeresp::{StepResponseOptions, step_response};
use crate::xferfcn::TransferFunction;

/// Keyword arguments of [`sisotool`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SisotoolOptions {
    /// Loop gain (`sisotool.initial_gain`).
    pub initial_gain: Option<f64>,
    /// Root locus x limits.
    pub xlim_rlocus: Option<(f64, f64)>,
    /// Root locus y limits.
    pub ylim_rlocus: Option<(f64, f64)>,
    /// Bode frequencies.
    pub omega: Option<Vec<f64>>,
    /// Bode magnitude in dB.
    pub db: Option<bool>,
    /// Bode frequency in Hz.
    pub hz: Option<bool>,
    /// Bode phase in degrees.
    pub deg: Option<bool>,
    /// Bode frequency limits.
    pub omega_limits: Option<(f64, f64)>,
    /// Bode number of points.
    pub omega_num: Option<usize>,
    /// Show margins on the Bode plot (default true).
    pub margins_bode: Option<bool>,
    /// Step response time vector.
    pub tvect: Option<Vec<f64>>,
}

/// Panels computed by [`sisotool`]: `figure.axes[0][0]` Bode magnitude,
/// `[1][0]` Bode phase, `[0][1]` root locus, `[1][1]` step response.
pub type SisotoolPlot = ControlPlot;

/// Closed loop used for the step response panel (`_SisotoolUpdate`).
fn sisotool_closed_loop(sys: &System, k: f64) -> Result<StateSpace> {
    let s = sys.to_ss()?;
    if sys.issiso() {
        s.mul_scalar(k)?.feedback_scalar(1.0, -1.0)
    } else {
        let g = StateSpace::static_gain(Mat::from_fn(1, 1, |_, _| -k), None)?;
        let ap = s.append(&g)?;
        connect(&ap, &[vec![1, 3], vec![3, 1]], &[2], &[2])
    }
}

/// Purpose: Collective root locus / Bode / step response design panels (`sisotool`).
/// Rationale: Computes the same four panels as python for the gain `initial_gain`: Bode plot of `K L` with margins, root locus of `L` with the gain marker, and the step response of the closed loop (`feedback(K L)` or, for a 2x2 system, `connect(append(sys, -K), [[1,3],[3,1]], 2, 2)`).
/// Constraints: No interactive gain selection (GUI-only, see tests/OMITTED.md).
/// Reference: Req: SRS-SISOTOOL-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/sisotool.py, sisotool
pub fn sisotool(sys: &System, opts: &SisotoolOptions) -> Result<SisotoolPlot> {
    if !sys.issiso() && !(sys.ninputs() == 2 && sys.noutputs() == 2) {
        return Err(Error::MimoNotImplemented("sys must be SISO or 2-input, 2-output".into()));
    }
    let k = opts
        .initial_gain
        .or_else(|| config::get_f64("sisotool.initial_gain"))
        .unwrap_or(1.0);
    let loop_ss = if sys.issiso() { sys.to_ss()? } else { sys.to_ss()?.subsystem(&[0], &[0])? };
    let loop_sys: System = loop_ss.clone().into();
    let bode = bode_plot(
        &[loop_ss.mul_scalar(k)?.into()],
        &BodePlotOptions {
            omega: opts.omega.clone(),
            omega_limits: opts.omega_limits,
            omega_num: opts.omega_num,
            db: opts.db,
            hz: opts.hz,
            deg: opts.deg,
            display_margins: if opts.margins_bode.unwrap_or(true) {
                DisplayMargins::Overlay
            } else {
                DisplayMargins::Off
            },
            title: Some(String::new()),
            ..Default::default()
        },
    )?;
    let rl = root_locus_map(std::slice::from_ref(&loop_sys), None, opts.xlim_rlocus, opts.ylim_rlocus)?.plot(
        &PoleZeroPlotOptions {
            xlim: opts.xlim_rlocus,
            ylim: opts.ylim_rlocus,
            initial_gain: Some(k),
            grid: Some(crate::pzmap::PzGridOption::NoGrid),
            title: Some(String::new()),
            ..Default::default()
        },
    )?;
    let cl: System = sisotool_closed_loop(sys, k)?.into();
    let step = step_response(
        &cl,
        opts.tvect.as_deref(),
        &StepResponseOptions { timepts_num: if opts.tvect.is_none() { Some(100) } else { None }, ..Default::default() },
    )?;
    let t = step.t.clone();
    let y: Vec<f64> = step.y.data.iter().take(t.len()).copied().collect();

    let mut fig = Figure::new(2, 2);
    fig.axes[0][0] = bode.figure.axes[0][0].clone();
    fig.axes[1][0] = bode.figure.axes.get(1).map_or_else(Default::default, |r| r[0].clone());
    fig.axes[0][1] = rl.figure.axes[0][0].clone();
    fig.axes[0][0].title = "Bode magnitude".into();
    fig.axes[1][0].title = "Bode phase".into();
    fig.axes[0][1].title = "Root locus".into();
    fig.axes[0][1].xlabel = "Real".into();
    fig.axes[0][1].ylabel = "Imag".into();
    let ax = &mut fig.axes[1][1];
    ax.title = "Step response".into();
    ax.xlabel = "Time (seconds)".into();
    ax.ylabel = "Output".into();
    let mut l = Line::new(t, y, "_step", &crate::ctrlplot::get_color(None, Some(0), None));
    if cl.isdtime(true) {
        l.linestyle = String::new();
        l.marker = ".".into();
    }
    let li = ax.plot(l);
    let mut one = Line::new(vec![f64::NEG_INFINITY, f64::INFINITY], vec![1.0, 1.0], "_one", "black");
    one.linestyle = ":".into();
    ax.plot(one);
    let lines = vec![
        vec![bode.lines[0][0].clone(), rl.lines[0][0].clone()],
        vec![bode.lines.get(1).map_or_else(Vec::new, |r| r[0].clone()), vec![li]],
    ];
    Ok(ControlPlot::new(fig, lines))
}

/// Gain selected for tuning in [`rootlocus_pid_designer`] (`gain=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PidGain {
    /// Proportional gain (default).
    #[default]
    P,
    /// Integral gain.
    I,
    /// Derivative gain.
    D,
}

impl PidGain {
    /// Parse `'P'`, `'I'`, `'D'` (either case).
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "P" | "p" => Ok(Self::P),
            "I" | "i" => Ok(Self::I),
            "D" | "d" => Ok(Self::D),
            _ => Err(Error::Value(format!("{s} gain not recognized."))),
        }
    }
}

/// Keyword arguments of [`rootlocus_pid_designer`].
#[derive(Debug, Clone, PartialEq)]
pub struct PidDesignerOptions {
    /// Gain to vary.
    pub gain: PidGain,
    /// Sign of the varied gain (+1/-1).
    pub sign: f64,
    /// Input of the loop transfer function: `'r'` or `'d'`.
    pub input_signal: String,
    /// Initial proportional gain.
    pub kp0: f64,
    /// Initial integral gain.
    pub ki0: f64,
    /// Initial derivative gain.
    pub kd0: f64,
    /// Gain increment used as sisotool's initial gain.
    pub delta_k: f64,
    /// Derivative filter time constant.
    pub tau: f64,
    /// Static feedforward gain.
    pub c_ff: f64,
    /// Derivative acts on `-y` instead of `e`.
    pub derivative_in_feedback_path: bool,
}

impl Default for PidDesignerOptions {
    fn default() -> Self {
        PidDesignerOptions {
            gain: PidGain::P,
            sign: 1.0,
            input_signal: "r".into(),
            kp0: 0.0,
            ki0: 0.0,
            kd0: 0.0,
            delta_k: 0.001,
            tau: 0.01,
            c_ff: 0.0,
            derivative_in_feedback_path: false,
        }
    }
}

fn named_ss(sys: StateSpace, inputs: &[&str], outputs: &[&str]) -> Result<StateSpace> {
    let opts = IoOptions {
        inputs: Some(SignalSpec::from(inputs.iter().map(|s| s.to_string()).collect::<Vec<_>>())),
        outputs: Some(SignalSpec::from(outputs.iter().map(|s| s.to_string()).collect::<Vec<_>>())),
        ..Default::default()
    };
    let mut s = sys;
    opts.apply(&mut s)?;
    Ok(s)
}

fn named_tf(num: &[f64], den: &[f64], dt: Timebase, input: &str, output: &str) -> Result<StateSpace> {
    let t = TransferFunction::siso(num.to_vec(), den.to_vec(), dt)?;
    named_ss(StateSpace::from_tf(&t)?, &[input], &[output])
}

fn gain_block(d: &[&[f64]], inputs: &[&str], outputs: &[&str]) -> Result<StateSpace> {
    let m = Mat::from_fn(d.len(), d[0].len(), |i, j| d[i][j]);
    named_ss(StateSpace::static_gain(m, None)?, inputs, outputs)
}

/// Exact linear interconnection by signal name (python `interconnect` with
/// implicit connections on LTI blocks): every subsystem input is driven by
/// the sum of all subsystem outputs of the same name; external inputs drive
/// the inputs named in `inplist`, external outputs sum the outputs named in
/// `outlist`.
fn interconnect_by_name(blocks: &[StateSpace], inplist: &[&str], outlist: &[&str]) -> Result<StateSpace> {
    let mut dt = Timebase::Unspecified;
    for b in blocks {
        dt = common_timebase(dt, b.io.dt)?;
    }
    let mut app = blocks[0].clone();
    for b in &blocks[1..] {
        app = app.append(b)?;
    }
    let ulab: Vec<String> = blocks.iter().flat_map(|b| b.input_labels().to_vec()).collect();
    let ylab: Vec<String> = blocks.iter().flat_map(|b| b.output_labels().to_vec()).collect();
    let (nu, ny) = (ulab.len(), ylab.len());
    let k = Mat::from_fn(nu, ny, |i, j| if ulab[i] == ylab[j] { 1.0 } else { 0.0 });
    let e = Mat::from_fn(nu, inplist.len(), |i, j| if ulab[i] == inplist[j] { 1.0 } else { 0.0 });
    /* python's outlist parser reads `y[0]` as element 0 of signal `y`, so an
     * output labelled `y[0]` also feeds the external output `y` */
    let base = |l: &str| l.strip_suffix("[0]").unwrap_or(l).to_string();
    let f = Mat::from_fn(outlist.len(), ny, |i, j| if base(&ylab[j]) == outlist[i] { 1.0 } else { 0.0 });
    let (a, b, c, d) = (&app.a, &app.b, &app.c, &app.d);
    let minv = inv((eye(ny) - d * &k).as_ref())?;
    let mc = &minv * c;
    let mde = &minv * (d * &e);
    let acl = a + b * &k * &mc;
    let bcl = b * &e + b * &k * &mde;
    let ccl = &f * &mc;
    let dcl = &f * &mde;
    let mut s = StateSpace::new_dt(acl, bcl, ccl, dcl, dt)?;
    s.io.inputs = inplist.iter().map(|x| x.to_string()).collect();
    s.io.outputs = outlist.iter().map(|x| x.to_string()).collect();
    Ok(s)
}

/// Two-input, two-output loop of [`rootlocus_pid_designer`]: input 0 /
/// output 0 close the loop over the varied gain, input 1 is `input_signal`,
/// output 1 is `y`.
pub fn rootlocus_pid_loop(plant: &System, opts: &PidDesignerOptions) -> Result<StateSpace> {
    let p = plant.to_ss()?;
    let plant = match p.ninputs() {
        1 => named_ss(p, &["u"], &["y"])?,
        2 => named_ss(p, &["u", "d"], &["y"])?,
        _ => return Err(Error::Value("plant must have one or two inputs".into())),
    };
    let c_ff = gain_block(&[&[opts.c_ff]], &["r"], &["uff"])?;
    let dt = common_timebase(plant.io.dt, c_ff.io.dt)?;
    let e_summer = summing_junction(SignalSpec::from(vec!["r".to_string(), "-y".to_string()]), Some("e"), None, None, None)?;
    let u_in: Vec<String> = if plant.ninputs() == 2 {
        vec!["ufb".into(), "uff".into()]
    } else {
        vec!["ufb".into(), "uff".into(), "d".into()]
    };
    let u_summer = summing_junction(SignalSpec::from(u_in), Some("u"), None, None, None)?;
    let (prop, integ, mut deriv) = if plant.isctime(false) {
        (
            named_tf(&[1.0], &[1.0], Timebase::Unspecified, "e", "prop_e")?,
            named_tf(&[1.0], &[1.0, 0.0], Timebase::Continuous, "e", "int_e")?,
            named_tf(&[1.0, 0.0], &[opts.tau, 1.0], Timebase::Continuous, "y", "deriv")?,
        )
    } else {
        let h = dt.sampling_time().unwrap_or(1.0);
        (
            named_tf(&[1.0], &[1.0], dt, "e", "prop_e")?,
            named_tf(&[h / 2.0, h / 2.0], &[1.0, -1.0], dt, "e", "int_e")?,
            named_tf(&[1.0, -1.0], &[h, 0.0], dt, "y", "deriv")?,
        )
    };
    if opts.derivative_in_feedback_path {
        /* Python's `-deriv` resets the output label to `y[0]`, which no
         * block input consumes but the external output `y` sums (see
         * interconnect_by_name); reproduced for 1:1 results. */
        deriv = named_ss(deriv.neg()?, &["e"], &["y[0]"])?;
    }
    let sg = -opts.sign;
    let (kp, ki, kd) = (opts.kp0, opts.ki0, opts.kd0);
    let kpgain = match opts.gain {
        PidGain::P => gain_block(&[&[0.0, 1.0], &[sg, kp]], &["input", "prop_e"], &["output", "ufb"])?,
        _ => gain_block(&[&[kp]], &["prop_e"], &["ufb"])?,
    };
    let kigain = match opts.gain {
        PidGain::I => gain_block(&[&[0.0, 1.0], &[sg, ki]], &["input", "int_e"], &["output", "ufb"])?,
        _ => gain_block(&[&[ki]], &["int_e"], &["ufb"])?,
    };
    let kdgain = match opts.gain {
        PidGain::D => gain_block(&[&[0.0, 1.0], &[sg, kd]], &["input", "deriv"], &["output", "ufb"])?,
        _ => gain_block(&[&[kd]], &["deriv"], &["ufb"])?,
    };
    let mut l = interconnect_by_name(
        &[plant, kpgain, kigain, kdgain, prop, integ, deriv, c_ff, e_summer, u_summer],
        &["input", &opts.input_signal],
        &["output", "y"],
    )?;
    l.io.dt = common_timebase(l.io.dt, dt)?;
    Ok(l)
}

/// Purpose: Root locus based PID design loop (`rootlocus_pid_designer`).
/// Rationale: Builds the PID loop of python (plant, P/I/D branches, feedforward, summing junctions) with the selected gain broken out as an extra input/output, connected exactly by signal name, and returns the closed loop from `input_signal` to `y` with the initial gains; `plot=True` corresponds to calling [`sisotool`] on [`rootlocus_pid_loop`] with `initial_gain = delta_k`.
/// Reference: Req: SRS-SISOTOOL-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/sisotool.py, rootlocus_pid_designer
pub fn rootlocus_pid_designer(plant: &System, opts: &PidDesignerOptions) -> Result<StateSpace> {
    let l = rootlocus_pid_loop(plant, opts)?;
    let cl = l.subsystem(&[1], &[1])?;
    StateSpace::new_dt(cl.a.clone(), cl.b.clone(), cl.c.clone(), cl.d.clone(), cl.io.dt)
}
