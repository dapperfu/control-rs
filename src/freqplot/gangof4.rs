//! Gang of four (`gangof4_response`, `gangof4_plot` in `control/freqplot.py`).

use crate::ctrlplot::ControlPlot;
use crate::error::{Error, Result};
use crate::frdata::FrequencyResponseData;
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::c64;
use crate::lti::{FrequencyResponseOptions, Lti, System, determine_omega_vector};
use crate::xferfcn::TransferFunction;

use super::bode::{BodePlotOptions, bode_plot};

/// Purpose: Frequency responses of the gang of four (`gangof4_response`).
/// Rationale: `T = PC/(1+PC)`, `PS`, `CS`, `S` evaluated pointwise on `j omega`; the 2x2 FRD has outputs `y, u` and inputs `r, d` with `T, PS / CS, S` as python.
/// Constraints: SISO `P` and `C` only (`MimoNotImplemented`).
/// Reference: Req: SRS-FREQPLOT-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, gangof4_response
pub fn gangof4_response(
    p: &System,
    c: &System,
    omega: Option<Vec<f64>>,
    omega_limits: Option<(f64, f64)>,
    omega_num: Option<usize>,
    hz: bool,
) -> Result<FrequencyResponseData> {
    if !p.issiso() || !c.issiso() {
        return Err(Error::MimoNotImplemented(
            "Gang of four is currently only implemented for SISO systems.".into(),
        ));
    }
    let (pt, ct) = (p.to_tf()?, c.to_tf()?);
    let l = pt.mul(&ct)?;
    let one = TransferFunction::siso(vec![1.0], vec![1.0], l.io.dt)?;
    let s = TransferFunction::div(&one, &one.add(&l)?)?;
    let sys_s: System = s.into();
    let (omega, _) = determine_omega_vector(
        &[p as &dyn Lti, c as &dyn Lti, &sys_s as &dyn Lti],
        &FrequencyResponseOptions { omega, omega_limits, omega_num, hz },
    )?;
    let ev = |sys: &System, w: f64| -> Result<c64> { Ok(sys.eval_at(c64::new(0.0, w))?[(0, 0)]) };
    let mut data = vec![vec![Vec::new(), Vec::new()], vec![Vec::new(), Vec::new()]];
    for &w in &omega {
        let (pw, cw) = (ev(p, w)?, ev(c, w)?);
        let sw = c64::new(1.0, 0.0) / (c64::new(1.0, 0.0) + pw * cw);
        data[0][0].push(pw * cw * sw);
        data[0][1].push(pw * sw);
        data[1][0].push(cw * sw);
        data[1][1].push(sw);
    }
    let mut f = FrequencyResponseData::new(data, omega, Timebase::Unspecified)?;
    f.io.outputs = vec!["y".into(), "u".into()];
    f.io.inputs = vec!["r".into(), "d".into()];
    f.io.name = format!("P={}, C={}", p.name(), c.name());
    Ok(f)
}

/// Purpose: Gang of four Bode magnitude plot (`gangof4_plot`).
/// Rationale: Magnitude-only Bode plot of [`gangof4_response`] (python sets `plot_phase=False` on the response) with title `Gang of Four for P=..., C=...`.
/// Reference: Req: SRS-FREQPLOT-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, gangof4_plot
pub fn gangof4_plot(
    p: &System,
    c: &System,
    omega: Option<Vec<f64>>,
    opts: &BodePlotOptions,
) -> Result<ControlPlot> {
    let r = gangof4_response(p, c, omega, opts.omega_limits, opts.omega_num, opts.hz.unwrap_or(false))?;
    let title = format!("Gang of Four for P={}, C={}", p.name(), c.name());
    let o = BodePlotOptions {
        plot_phase: Some(opts.plot_phase.unwrap_or(false)),
        title: Some(opts.title.clone().unwrap_or(title)),
        omega: None,
        omega_num: None,
        ..opts.clone()
    };
    bode_plot(&[r.into()], &o)
}

/// Purpose: Alias `gangof4` of [`gangof4_plot`].
/// Rationale: Python exports `gangof4 = gangof4_plot`.
/// Reference: Req: SRS-FREQPLOT-011, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, gangof4
pub fn gangof4(p: &System, c: &System, omega: Option<Vec<f64>>, opts: &BodePlotOptions) -> Result<ControlPlot> {
    gangof4_plot(p, c, omega, opts)
}
