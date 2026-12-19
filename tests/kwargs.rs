//! kwargs_test.py maps python keyword arguments to Rust `*Options`
//! structs. Python's tests check kwarg plumbing (unknown keywords raise
//! TypeError), which the type system enforces; here each Options `Default`
//! is checked against python's default argument values.
//! Requirements: SRS-NLSYS-004, SRS-NLSYS-007, SRS-NLSYS-010.

use control_rs::iosys::IoOptions;
use control_rs::nlsys::{Connections, FindOperatingPointOptions, InterconnectOptions, IoResponseOptions};
use control_rs::ode::{OdeMethod, SolveIvpOptions};

/// input_output_response(..., solve_ivp_method='RK45', params=None,
/// evaluation_times=None, ignore_errors=False); scipy solve_ivp defaults
/// rtol=1e-3, atol=1e-6, max_step=inf, first_step=None.
#[test]
fn test_input_output_response_defaults() {
    let o = IoResponseOptions::default();
    assert!(o.params.is_none());
    assert!(!o.ignore_errors);
    assert!(o.evaluation_times.is_none());
    let s = SolveIvpOptions::default();
    assert!(matches!(s.method, OdeMethod::RK45));
    assert_eq!(s.rtol, 1e-3);
    assert_eq!(s.atol, 1e-6);
    assert_eq!(s.max_step, f64::INFINITY);
    assert!(s.first_step.is_none() && s.t_eval.is_none());
}

/// find_operating_point(sys, x0, u0=None, y0=None, t=0, params=None,
/// iu=None, iy=None, ix=None, idx=None, dx0=None, ...)
#[test]
fn test_find_operating_point_defaults() {
    let o = FindOperatingPointOptions::default();
    assert_eq!(o.t, 0.0);
    assert!(o.outputs.is_none() && o.params.is_none() && o.derivs.is_none());
    assert!(o.input_indices.is_none() && o.output_indices.is_none());
    assert!(o.state_indices.is_none() && o.deriv_indices.is_none());
}

/// interconnect(syslist, connections=None, inplist=None, outlist=None,
/// params=None, check_unused=True, add_unused=False, ignore_inputs=None,
/// ignore_outputs=None, ...)
#[test]
fn test_interconnect_defaults() {
    let o = InterconnectOptions::default();
    assert_eq!(o.connections, Connections::Implicit);
    assert!(o.inplist.is_none() && o.outlist.is_none() && o.params.is_none());
    assert!(o.check_unused);
    assert!(!o.add_unused);
    assert!(o.ignore_inputs.is_empty() && o.ignore_outputs.is_empty());
    assert_eq!(o.io, IoOptions::default());
}

/// test_mutable_defaults analogue: each `default()` call returns a fresh value.
#[test]
fn test_fresh_defaults() {
    let mut a = InterconnectOptions::default();
    a.ignore_inputs.push("x".into());
    assert!(InterconnectOptions::default().ignore_inputs.is_empty());
}
