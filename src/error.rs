//! Crate error type. Every python-control exception (and the builtin
//! `ValueError`/`TypeError`/`IndexError`/`LinAlgError` that python-control
//! raises) maps onto one [`Error`] variant.

use std::fmt;

/// Purpose: Single error type returned by every fallible control_rs API.
/// Rationale: Python raises typed exceptions; Rust returns `Result<_, Error>` with one variant per exception class so callers can match on the kind.
/// Reference: Req: SRS-EXCEPTION-001, SRS-EXCEPTION-002, SRS-EXCEPTION-003, SRS-EXCEPTION-004, SRS-EXCEPTION-005, SRS-EXCEPTION-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/exception.py, ControlSlycot ControlDimension ControlArgument ControlIndexError ControlMIMONotImplemented ControlNotImplemented
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// `ControlSlycot`: a SLICOT routine failed or is unavailable.
    Slycot(String),
    /// `ControlDimension`: incompatible matrix / system dimensions.
    Dimension(String),
    /// `ControlArgument`: invalid combination of arguments.
    Argument(String),
    /// `ControlIndexError`: bad signal/system index.
    Index(String),
    /// `ControlMIMONotImplemented`: operation only implemented for SISO.
    MimoNotImplemented(String),
    /// `ControlNotImplemented`: feature not implemented.
    NotImplemented(String),
    /// Python `ValueError`.
    Value(String),
    /// Python `TypeError`.
    Type(String),
    /// numpy `LinAlgError` (singular matrix, non-convergence).
    LinAlg(String),
}

impl Error {
    /// Name of the python exception class this variant corresponds to.
    pub fn python_name(&self) -> &'static str {
        match self {
            Error::Slycot(_) => "ControlSlycot",
            Error::Dimension(_) => "ControlDimension",
            Error::Argument(_) => "ControlArgument",
            Error::Index(_) => "ControlIndexError",
            Error::MimoNotImplemented(_) => "ControlMIMONotImplemented",
            Error::NotImplemented(_) => "ControlNotImplemented",
            Error::Value(_) => "ValueError",
            Error::Type(_) => "TypeError",
            Error::LinAlg(_) => "LinAlgError",
        }
    }

    /// The message carried by the error.
    pub fn message(&self) -> &str {
        match self {
            Error::Slycot(m)
            | Error::Dimension(m)
            | Error::Argument(m)
            | Error::Index(m)
            | Error::MimoNotImplemented(m)
            | Error::NotImplemented(m)
            | Error::Value(m)
            | Error::Type(m)
            | Error::LinAlg(m) => m,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.python_name(), self.message())
    }
}

impl std::error::Error for Error {}

impl From<rlicot::Error> for Error {
    fn from(e: rlicot::Error) -> Self {
        Error::Slycot(format!("{e:?}"))
    }
}

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, Error>;
