//! Control system utility functions (`control/ctrlutil.py`).

use std::any::Any;
use std::f64::consts::PI;

/// Purpose: Unwrap a phase angle to give a continuous curve (`unwrap`).
/// Rationale: Same cumulative-correction formula as python, using python's floor modulo.
/// Reference: Req: SRS-CTRLUTIL-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlutil.py, unwrap
pub fn unwrap(angle: &[f64], period: Option<f64>) -> Vec<f64> {
    let period = period.unwrap_or(2.0 * PI);
    let mut out = angle.to_vec();
    let mut correction = 0.0;
    for i in 1..angle.len() {
        let dangle = angle[i] - angle[i - 1];
        let desired = (dangle + period / 2.0).rem_euclid(period) - period / 2.0;
        correction += desired - dangle;
        out[i] += correction;
    }
    out
}

/// Purpose: Check whether an object is an LTI system (`issys`, deprecated in python).
/// Rationale: Python uses `isinstance(obj, LTI)`; Rust downcasts to the three LTI types.
/// Reference: Req: SRS-CTRLUTIL-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlutil.py, issys
pub fn issys(obj: &dyn Any) -> bool {
    obj.is::<crate::statesp::StateSpace>()
        || obj.is::<crate::xferfcn::TransferFunction>()
        || obj.is::<crate::frdata::FrequencyResponseData>()
        || obj.is::<crate::lti::System>()
}

/// Purpose: Convert a gain in decibels to a magnitude (`db2mag`).
/// Rationale: `10 ** (db / 20)` as in python.
/// Reference: Req: SRS-CTRLUTIL-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlutil.py, db2mag
pub fn db2mag(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// Purpose: Convert a magnitude to decibels (`mag2db`).
/// Rationale: `20 * log10(mag)` as in python.
/// Reference: Req: SRS-CTRLUTIL-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/ctrlutil.py, mag2db
pub fn mag2db(mag: f64) -> f64 {
    20.0 * mag.log10()
}
