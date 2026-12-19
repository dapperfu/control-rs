//! Python exception names and optional-package checks from
//! `control/exception.py`. The exception classes are variants of
//! [`crate::Error`]; the constructors below keep the python names.

use crate::error::Error;

/// Purpose: Construct the `ControlSlycot` exception.
/// Rationale: Exceptions are enum variants in Rust; this keeps the python name searchable.
/// Reference: Req: SRS-EXCEPTION-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, ControlSlycot
#[allow(non_snake_case)]
pub fn ControlSlycot(msg: impl Into<String>) -> Error {
    Error::Slycot(msg.into())
}

/// Purpose: Construct the `ControlDimension` exception.
/// Rationale: See [`ControlSlycot`].
/// Reference: Req: SRS-EXCEPTION-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, ControlDimension
#[allow(non_snake_case)]
pub fn ControlDimension(msg: impl Into<String>) -> Error {
    Error::Dimension(msg.into())
}

/// Purpose: Construct the `ControlArgument` exception.
/// Rationale: See [`ControlSlycot`].
/// Reference: Req: SRS-EXCEPTION-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, ControlArgument
#[allow(non_snake_case)]
pub fn ControlArgument(msg: impl Into<String>) -> Error {
    Error::Argument(msg.into())
}

/// Purpose: Construct the `ControlIndexError` exception.
/// Rationale: See [`ControlSlycot`].
/// Reference: Req: SRS-EXCEPTION-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, ControlIndexError
#[allow(non_snake_case)]
pub fn ControlIndexError(msg: impl Into<String>) -> Error {
    Error::Index(msg.into())
}

/// Purpose: Construct the `ControlMIMONotImplemented` exception.
/// Rationale: See [`ControlSlycot`].
/// Reference: Req: SRS-EXCEPTION-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, ControlMIMONotImplemented
#[allow(non_snake_case)]
pub fn ControlMIMONotImplemented(msg: impl Into<String>) -> Error {
    Error::MimoNotImplemented(msg.into())
}

/// Purpose: Construct the `ControlNotImplemented` exception.
/// Rationale: See [`ControlSlycot`].
/// Reference: Req: SRS-EXCEPTION-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, ControlNotImplemented
#[allow(non_snake_case)]
pub fn ControlNotImplemented(msg: impl Into<String>) -> Error {
    Error::NotImplemented(msg.into())
}

/// Purpose: Report whether SLICOT routines are available.
/// Rationale: SLICOT is provided natively by the `rlicot` crate, so this is always true.
/// Reference: Req: SRS-EXCEPTION-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, slycot_check
pub fn slycot_check() -> bool {
    true
}

/// Purpose: Report whether pandas is available.
/// Rationale: There is no pandas in Rust; data-frame export is not provided.
/// Reference: Req: SRS-EXCEPTION-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, pandas_check
pub fn pandas_check() -> bool {
    false
}

/// Purpose: Report whether cvxopt is available.
/// Rationale: No cvxopt backend exists; LMI-based code uses native solvers.
/// Reference: Req: SRS-EXCEPTION-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, cvxopt_check
pub fn cvxopt_check() -> bool {
    false
}
