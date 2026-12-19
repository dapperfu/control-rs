//! Tests of src/exception.rs and the crate `Error` variants, which stand in
//! for the python-control exception classes of control/exception.py.
//! Requirements: SRS-EXCEPTION-001..009.

use control_rs::Error;
use control_rs::exception::*;

#[test]
fn test_exception_constructors() {
    let cases = [
        (ControlSlycot("a"), Error::Slycot("a".into()), "ControlSlycot"),
        (ControlDimension("b"), Error::Dimension("b".into()), "ControlDimension"),
        (ControlArgument("c"), Error::Argument("c".into()), "ControlArgument"),
        (ControlIndexError("d"), Error::Index("d".into()), "ControlIndexError"),
        (ControlMIMONotImplemented("e"), Error::MimoNotImplemented("e".into()), "ControlMIMONotImplemented"),
        (ControlNotImplemented("f"), Error::NotImplemented("f".into()), "ControlNotImplemented"),
    ];
    for (got, want, name) in cases {
        assert_eq!(got, want);
        assert_eq!(got.python_name(), name);
        assert_eq!(got.to_string(), format!("{name}: {}", got.message()));
    }
}

#[test]
fn test_builtin_error_names() {
    assert_eq!(Error::Value("x".into()).python_name(), "ValueError");
    assert_eq!(Error::Type("x".into()).python_name(), "TypeError");
    assert_eq!(Error::LinAlg("x".into()).python_name(), "LinAlgError");
    assert_eq!(Error::Value("msg".into()).message(), "msg");
    let e: Box<dyn std::error::Error> = Box::new(Error::Value("v".into()));
    assert_eq!(e.to_string(), "ValueError: v");
}

#[test]
fn test_package_checks() {
    assert!(slycot_check());
    assert!(!pandas_check());
    assert!(!cvxopt_check());
}
