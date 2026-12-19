//! Factory and utility functions of `control/statesp.py`.

use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;

use super::StateSpace;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, IoOptions, SignalSpec, Timebase};
use crate::linalg::{Mat, c64, singular_values, solve};
use crate::lti::System;
use crate::xferfcn::TransferFunction;

/// Purpose: Create a state-space system (`ss(A, B, C, D, dt, name=..., ...)`).
/// Rationale: Matrix form of python's factory; other argument forms are [`ss_from`] and [`tf2ss`].
/// Reference: Req: SRS-STATESP-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, ss
pub fn ss(
    a: Mat<f64>,
    b: Mat<f64>,
    c: Mat<f64>,
    d: Mat<f64>,
    opts: &IoOptions,
) -> Result<StateSpace> {
    StateSpace::with_options(a, b, c, d, opts)
}

/// `ss(sys)`: convert any LTI system to state space and apply new names.
pub fn ss_from(sys: &System, opts: &IoOptions) -> Result<StateSpace> {
    let mut s = sys.to_ss()?;
    if let System::Tf(t) = sys {
        // python: _convert_to_statespace(sys, use_prefix_suffix=not sys._generic_name_check())
        let generic = t
            .name()
            .strip_prefix("sys[")
            .and_then(|r| r.strip_suffix(']'))
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()));
        s.copy_names_from(t, if generic { None } else { Some("converted") });
    }
    opts.apply(&mut s)?;
    Ok(s)
}

/// Purpose: Convert a transfer function to state space (`tf2ss(sys)`).
/// Rationale: Uses [`StateSpace::from_tf`] then applies keyword names.
/// Reference: Req: SRS-STATESP-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, tf2ss
pub fn tf2ss(sys: &TransferFunction, opts: &IoOptions) -> Result<StateSpace> {
    let mut s = StateSpace::from_tf(sys)?;
    let generic = sys.io.name.starts_with("sys[") && sys.io.name.ends_with(']');
    s.io.name = if generic {
        crate::iosys::generic_system_name()
    } else {
        crate::iosys::extended_system_name(&sys.io.name, "", "", Some("converted"))
    };
    opts.apply(&mut s)?;
    Ok(s)
}

/// `tf2ss(num, den)` for a SISO system.
pub fn tf2ss_numden(num: &[f64], den: &[f64], opts: &IoOptions) -> Result<StateSpace> {
    let tf = TransferFunction::siso(
        num.to_vec(),
        den.to_vec(),
        opts.dt.unwrap_or_else(Timebase::default_dt),
    )?;
    tf2ss(
        &tf,
        &IoOptions {
            dt: None,
            ..opts.clone()
        },
    )
}

/// Purpose: Deprecated conversion of a state-space system to an I/O system (`ss2io`).
/// Rationale: In python 0.10 every StateSpace is already an I/O system, so this returns a renamed copy.
/// Reference: Req: SRS-STATESP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, ss2io
pub fn ss2io(sys: &StateSpace, opts: &IoOptions) -> Result<StateSpace> {
    let mut s = sys.clone();
    opts.apply(&mut s)?;
    Ok(s)
}

/// Purpose: Deprecated conversion of a transfer function to an I/O system (`tf2io`).
/// Rationale: Equivalent to [`tf2ss`], as in python.
/// Reference: Req: SRS-STATESP-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, tf2io
pub fn tf2io(sys: &TransferFunction, opts: &IoOptions) -> Result<StateSpace> {
    tf2ss(sys, opts)
}

/// Purpose: Return the `(A, B, C, D)` matrices of a system (`ssdata`).
/// Rationale: Converts to state space first, as python does.
/// Reference: Req: SRS-STATESP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, ssdata
pub fn ssdata(sys: &System) -> Result<(Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>)> {
    let s = sys.to_ss()?;
    Ok((s.a, s.b, s.c, s.d))
}

/// Purpose: L-infinity norm of a linear system (`linfnorm`), returning `(gpeak, fpeak)`.
/// Rationale: SLICOT AB13DD as python's slycot path; discrete peak frequency is divided by `dt`.
/// Reference: Req: SRS-STATESP-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, linfnorm
pub fn linfnorm(sys: &System, tol: Option<f64>) -> Result<(f64, f64)> {
    let tol = tol.unwrap_or(1e-10);
    let s = sys.to_ss()?;
    let (n, m, p) = (s.nstates(), s.ninputs(), s.noutputs());
    if n == 0 {
        return Ok((
            singular_values(s.d.as_ref())?
                .first()
                .copied()
                .unwrap_or(0.0),
            0.0,
        ));
    }
    let _ = (m, p);
    let dico = if s.isctime(false) {
        rlicot::types::Dico::Continuous
    } else {
        rlicot::types::Dico::Discrete
    };
    let jobd = if (0..s.d.nrows()).all(|i| (0..s.d.ncols()).all(|j| s.d[(i, j)] == 0.0)) {
        rlicot::a::ab13::Ab13ddJobd::Zero
    } else {
        rlicot::a::ab13::Ab13ddJobd::D
    };
    let e = crate::linalg::eye(n);
    let r = rlicot::a::ab13::ab13dd(
        dico,
        rlicot::a::ab13::Ab13ddJobe::Identity,
        true,
        jobd,
        [0.0, 1.0],
        s.a.as_ref(),
        e.as_ref(),
        s.b.as_ref(),
        s.c.as_ref(),
        s.d.as_ref(),
        tol,
    )?;
    let gpeak = if r.gpeak[1] == 0.0 {
        f64::INFINITY
    } else {
        r.gpeak[0]
    };
    let mut fpeak = if r.fpeak[1] == 0.0 {
        f64::INFINITY
    } else {
        r.fpeak[0]
    };
    if let (false, Some(dt)) = (s.isctime(false), s.io.dt.sampling_time()) {
        fpeak /= dt;
    }
    Ok((gpeak, fpeak))
}

/// Keyword arguments of [`rss`] / [`drss`].
#[derive(Debug, Clone, Default)]
pub struct RssOptions {
    /// Force `D = 0`.
    pub strictly_proper: bool,
    /// Seed for reproducible systems (`None` → OS entropy).
    pub seed: Option<u64>,
    /// Names and timebase.
    pub io: IoOptions,
}

fn rss_generate(
    states: usize,
    inputs: usize,
    outputs: usize,
    discrete: bool,
    strictly_proper: bool,
    rng: &mut StdRng,
) -> Result<(Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>)> {
    if states < 1 {
        return Err(Error::Value(format!(
            "states must be a positive integer.  states = {states}."
        )));
    }
    if inputs < 1 {
        return Err(Error::Value(format!(
            "inputs must be a positive integer.  inputs = {inputs}."
        )));
    }
    if outputs < 1 {
        return Err(Error::Value(format!(
            "outputs must be a positive integer.  outputs = {outputs}."
        )));
    }
    let (p_repeat, p_real, p_bcmask, p_dmask, p_dzero) = (0.05, 0.6, 0.8, 0.3, 0.5);
    let mut poles = vec![c64::new(0.0, 0.0); states];
    let mut i = 0;
    while i < states {
        if rng.random::<f64>() < p_repeat && i != 0 && i != states - 1 {
            if poles[i - 1].im == 0.0 {
                poles[i] = poles[i - 1];
                i += 1;
            } else {
                // python copies the previous pair; at i == states-1 this is excluded above
                poles[i] = poles[i - 2];
                if i + 1 < states {
                    poles[i + 1] = poles[i - 1];
                }
                i += 2;
            }
        } else if rng.random::<f64>() < p_real || i == states - 1 {
            poles[i] = if discrete {
                c64::new(2.0 * rng.random::<f64>() - 1.0, 0.0)
            } else {
                let n: f64 = rng.sample(StandardNormal);
                c64::new(-n.exp(), 0.0)
            };
            i += 1;
        } else {
            poles[i] = if discrete {
                let mag = rng.random::<f64>();
                let ph = 2.0 * std::f64::consts::PI * rng.random::<f64>();
                c64::from_polar(mag, ph)
            } else {
                let (n1, n2): (f64, f64) = (rng.sample(StandardNormal), rng.sample(StandardNormal));
                c64::new(-n1.exp(), 3.0 * n2.exp())
            };
            poles[i + 1] = poles[i].conj();
            i += 2;
        }
    }
    let mut a = Mat::<f64>::zeros(states, states);
    let mut i = 0;
    while i < states {
        if poles[i].im == 0.0 || i + 1 >= states {
            a[(i, i)] = poles[i].re;
            i += 1;
        } else {
            a[(i, i)] = poles[i].re;
            a[(i + 1, i + 1)] = poles[i].re;
            a[(i, i + 1)] = poles[i].im;
            a[(i + 1, i)] = -poles[i].im;
            i += 2;
        }
    }
    let randn = |r: usize, c: usize, rng: &mut StdRng| {
        Mat::from_fn(r, c, |_, _| rng.sample::<f64, _>(StandardNormal))
    };
    let a = loop {
        let t = randn(states, states, rng);
        if let Ok(x) = solve(t.as_ref(), a.as_ref()) {
            break &x * &t;
        }
    };
    let b = randn(states, inputs, rng);
    let c = randn(outputs, states, rng);
    let d = randn(outputs, inputs, rng);
    let mask = |r: usize, c: usize, p: f64, rng: &mut StdRng, retry: bool| loop {
        let m = Mat::from_fn(r, c, |_, _| if rng.random::<f64>() < p { 1.0 } else { 0.0 });
        if !retry || (0..r).any(|i| (0..c).any(|j| m[(i, j)] != 0.0)) {
            break m;
        }
    };
    let bmask = mask(states, inputs, p_bcmask, rng, true);
    let cmask = mask(outputs, states, p_bcmask, rng, true);
    let dmask = if rng.random::<f64>() < p_dzero {
        Mat::zeros(outputs, inputs)
    } else {
        mask(outputs, inputs, p_dmask, rng, false)
    };
    let had = |x: &Mat<f64>, m: &Mat<f64>| {
        Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] * m[(i, j)])
    };
    let d = if strictly_proper {
        Mat::zeros(outputs, inputs)
    } else {
        had(&d, &dmask)
    };
    Ok((a, had(&b, &bmask), had(&c, &cmask), d))
}

fn make_rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_os_rng(),
    }
}

/// Purpose: Random stable continuous-time state-space system (`rss`).
/// Rationale: Same pole-placement recipe and masking probabilities as python's `_rss_generate`; randomness from `rand` (values differ from numpy's generator).
/// Reference: Req: SRS-STATESP-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, rss
pub fn rss(states: usize, outputs: usize, inputs: usize, opts: &RssOptions) -> Result<StateSpace> {
    let discrete = opts.io.dt.is_some_and(|d| d.is_discrete());
    let (a, b, c, d) = rss_generate(
        states,
        inputs,
        outputs,
        discrete,
        opts.strictly_proper,
        &mut make_rng(opts.seed),
    )?;
    let io = IoOptions {
        dt: Some(opts.io.dt.unwrap_or(Timebase::Continuous)),
        ..opts.io.clone()
    };
    StateSpace::with_options(a, b, c, d, &io)
}

/// Purpose: Random stable discrete-time state-space system (`drss`).
/// Rationale: As [`rss`] with poles inside the unit circle; `dt` defaults to `True` and a continuous timebase is an error.
/// Reference: Req: SRS-STATESP-010, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, drss
pub fn drss(states: usize, outputs: usize, inputs: usize, opts: &RssOptions) -> Result<StateSpace> {
    let dt = match opts.io.dt {
        Some(Timebase::Continuous) => {
            return Err(Error::Value("drss called with continuous timebase".into()));
        }
        None | Some(Timebase::Unspecified) => Timebase::DiscreteUnspecified,
        Some(d) => d,
    };
    let (a, b, c, d) = rss_generate(
        states,
        inputs,
        outputs,
        true,
        opts.strictly_proper,
        &mut make_rng(opts.seed),
    )?;
    let mut s = StateSpace::with_options(
        a,
        b,
        c,
        d,
        &IoOptions {
            dt: Some(dt),
            ..opts.io.clone()
        },
    )?;
    if opts.io.dt == Some(Timebase::Unspecified) {
        s.io.dt = Timebase::Unspecified;
    }
    Ok(s)
}

fn parse_signals(spec: &SignalSpec, prefix: &str) -> (Vec<String>, Vec<f64>) {
    match spec {
        SignalSpec::Count(n) => (
            (0..*n).map(|i| format!("{prefix}[{i}]")).collect(),
            vec![1.0; *n],
        ),
        SignalSpec::Names(v) => v
            .iter()
            .map(|s| match s.strip_prefix('-') {
                Some(r) => (r.to_string(), -1.0),
                None => (s.clone(), 1.0),
            })
            .unzip(),
    }
}

/// Purpose: Summing junction as a static state-space system (`summing_junction`).
/// Rationale: Names with a leading `-` get gain -1; `dimension` vectorizes every signal like python.
/// Reference: Req: SRS-STATESP-011, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, summing_junction
pub fn summing_junction(
    inputs: SignalSpec,
    output: Option<&str>,
    dimension: Option<usize>,
    prefix: Option<&str>,
    name: Option<&str>,
) -> Result<StateSpace> {
    let (mut in_names, in_gains) = parse_signals(&inputs, prefix.unwrap_or("u"));
    let (mut out_names, out_gains) = parse_signals(&SignalSpec::from(output.unwrap_or("y")), "y");
    if out_names.len() > 1 {
        return Err(Error::NotImplemented(
            "vector outputs not yet supported".into(),
        ));
    }
    let dim = match dimension {
        Some(0) => return Err(Error::Value("unrecognized dimension value '0'".into())),
        Some(d) => {
            in_names = in_names
                .iter()
                .flat_map(|n| (0..d).map(move |k| format!("{n}[{k}]")))
                .collect();
            out_names = out_names
                .iter()
                .flat_map(|n| (0..d).map(move |k| format!("{n}[{k}]")))
                .collect();
            d
        }
        None => 1,
    };
    let n_in = in_gains.len();
    let d = Mat::from_fn(dim, n_in * dim, |i, j| {
        if j % dim == i {
            in_gains[j / dim] * out_gains[0]
        } else {
            0.0
        }
    });
    let opts = IoOptions {
        name: name.map(str::to_string),
        inputs: Some(SignalSpec::Names(in_names)),
        outputs: Some(SignalSpec::Names(out_names)),
        ..Default::default()
    };
    StateSpace::with_options(
        Mat::zeros(0, 0),
        Mat::zeros(0, n_in * dim),
        Mat::zeros(dim, 0),
        d,
        &opts,
    )
}
