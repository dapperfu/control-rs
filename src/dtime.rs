//! Functions for manipulating discrete-time systems (port of `control/dtime.py`).

use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, SignalSpec};
use crate::lti::System;
use crate::statesp::SampleMethod;

/// Purpose: Keyword arguments of `sample_system` / `c2d`.
/// Rationale: Default values equal the python defaults (`method='zoh'`, `copy_names=True`).
/// Reference: Req: SRS-DTIME-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/dtime.py, sample_system
#[derive(Debug, Clone, PartialEq)]
pub struct SampleSystemOptions {
    /// Conversion method (`'zoh'`, `'foh'`, `'impulse'`, `'gbt'`, `'bilinear'`/`'tustin'`, `'euler'`, `'backward_diff'`, `'matched'`).
    pub method: String,
    /// `alpha` for the `'gbt'` method.
    pub alpha: Option<f64>,
    /// Prewarp frequency for the bilinear method.
    pub prewarp_frequency: Option<f64>,
    /// Name of the sampled system.
    pub name: Option<String>,
    /// Copy system and signal names (system name gets the sampled suffix).
    pub copy_names: bool,
    /// Input labels of the result.
    pub inputs: Option<SignalSpec>,
    /// Output labels of the result.
    pub outputs: Option<SignalSpec>,
    /// State labels of the result (state space only).
    pub states: Option<SignalSpec>,
}

impl Default for SampleSystemOptions {
    fn default() -> Self {
        SampleSystemOptions {
            method: "zoh".into(),
            alpha: None,
            prewarp_frequency: None,
            name: None,
            copy_names: true,
            inputs: None,
            outputs: None,
            states: None,
        }
    }
}

/// Purpose: Convert a continuous-time system to discrete time by sampling (`sample_system`).
/// Rationale: Dispatches to `StateSpace::sample` / `TransferFunction::sample` exactly as python calls `sysc.sample`.
/// Reference: Req: SRS-DTIME-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/dtime.py, sample_system
pub fn sample_system(sysc: &System, ts: f64, opts: &SampleSystemOptions) -> Result<System> {
    if !sysc.isctime(false) {
        return Err(Error::Value(
            "First argument must be continuous-time system".into(),
        ));
    }
    let method = SampleMethod::parse(&opts.method, opts.alpha)?;
    let name = opts.name.as_deref();
    let mut out = match sysc {
        System::Ss(s) => System::Ss(s.sample(ts, method, opts.prewarp_frequency, name, opts.copy_names)?),
        System::Tf(t) => System::Tf(t.sample(ts, method, opts.prewarp_frequency, name, opts.copy_names)?),
        System::Frd(_) => {
            return Err(Error::Type(
                "FrequencyResponseData systems cannot be sampled".into(),
            ));
        }
    };
    if !opts.copy_names {
        if let Some(n) = name {
            out.set_name(n)?;
        }
    }
    out.update_names(None, opts.inputs.clone(), opts.outputs.clone(), opts.states.clone())?;
    Ok(out)
}

/// Purpose: MATLAB-style alias of [`sample_system`] (`c2d`).
/// Rationale: python defines `c2d = sample_system`; a thin wrapper keeps one implementation.
/// Reference: Req: SRS-DTIME-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/dtime.py, c2d
pub fn c2d(sysc: &System, ts: f64, opts: &SampleSystemOptions) -> Result<System> {
    sample_system(sysc, ts, opts)
}
