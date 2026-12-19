//! Port of python-control/control/tests/passivity_test.py
//! (fixture cases in tests/fixtures/passivity.json).
//! Requirements: SRS-PASSIVITY-001 .. SRS-PASSIVITY-004.
//!
//! python needs cvxopt for these tests (no fixtures); the expected verdicts
//! are the python test assertions.

mod common;

use common::*;
use control_rs::iosys::IoOptions;
use control_rs::linalg::{Mat, mat};
use control_rs::lti::System;
use control_rs::passivity::*;
use control_rs::statesp::{SampleMethod, StateSpace};
use control_rs::xferfcn::tf_siso;

fn ss(a: &Mat<f64>, b: &Mat<f64>, c: &Mat<f64>, d: &Mat<f64>) -> System {
    System::Ss(StateSpace::new(a.clone(), b.clone(), c.clone(), d.clone()).unwrap())
}

fn base() -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
    (
        mat(&[&[0.0, 1.0], &[-2.0, -2.0]]).unwrap(),
        mat(&[&[0.0], &[1.0]]).unwrap(),
        mat(&[&[-1.0, 2.0]]).unwrap(),
        mat(&[&[1.5]]).unwrap(),
    )
}

#[test]
fn fixtures() {
    let f = fixture("passivity");
    for name in ["ispassive_analytic_true", "ispassive_analytic_false"] {
        let (i, e) = case(&f, name);
        let sys = System::Ss(fx_ss(&i["sys"]));
        assert_eq!(ispassive(&sys, 0.0, 0.0).unwrap(), e["value"].as_bool().unwrap(), "{name}");
    }
}

#[test]
fn ispassive_ctime() {
    let (a, b, c, d) = base();
    assert!(ispassive(&ss(&a, &b, &c, &d), 0.0, 0.0).unwrap());
    assert!(!ispassive(&ss(&a, &b, &c, &(-&d)), 0.0, 0.0).unwrap());
}

#[test]
fn ispassive_dtime() {
    let (a, b, c, d) = base();
    let s = StateSpace::new(a, b, c, d).unwrap();
    let sd = s.sample(1.0, SampleMethod::Bilinear, None, None, true).unwrap();
    assert!(ispassive(&System::Ss(sd), 0.0, 0.0).unwrap());
}

fn index_roundtrip(sys: StateSpace, eps: f64) {
    let s = System::Ss(sys.clone());
    let iff = get_input_ff_index(&s).unwrap();
    let ofb = get_output_fb_index(&s).unwrap();
    let ff = |k: f64| System::Ss(sys.add_scalar(-k).unwrap());
    let fb = |k: f64| System::Ss(sys.feedback_scalar(k, 1.0).unwrap());
    assert!(ispassive(&ff(iff), 0.0, 0.0).unwrap(), "ff passive");
    assert!(ispassive(&fb(ofb), 0.0, 0.0).unwrap(), "fb passive");
    assert!(!ispassive(&ff(iff + eps), 0.0, 0.0).unwrap(), "ff not passive");
    assert!(!ispassive(&fb(ofb + eps), 0.0, 0.0).unwrap(), "fb not passive");
}

#[test]
fn passivity_indices_ctime() {
    let g = tf_siso(&[1.0, 1.0, 5.0, 0.1], &[1.0, 2.0, 3.0, 4.0], &IoOptions::default()).unwrap();
    index_roundtrip(StateSpace::from_tf(&g).unwrap(), 1e-6);
}

#[test]
fn passivity_indices_dtime() {
    let g = tf_siso(&[1.0, 1.0, 5.0, 0.1], &[1.0, 2.0, 3.0, 4.0], &IoOptions::default()).unwrap();
    let s = StateSpace::from_tf(&g).unwrap();
    let sd = s.sample(0.1, SampleMethod::Zoh, None, None, true).unwrap();
    index_roundtrip(sd, 1e-2);
}

#[test]
fn system_dimension() {
    let (a, b, _, _) = base();
    let c = mat(&[&[-1.0, 2.0], &[0.0, 1.0]]).unwrap();
    let d = mat(&[&[1.5], &[1.0]]).unwrap();
    assert!(matches!(ispassive(&ss(&a, &b, &c, &d), 0.0, 0.0), Err(control_rs::Error::Dimension(_))));
}

#[test]
fn ispassive_edge_cases() {
    let ad = mat(&[&[-2.0, 0.0], &[0.0, 0.0]]).unwrap();
    let a = mat(&[&[-3.0, 0.0], &[0.0, -2.0]]).unwrap();
    let b = mat(&[&[0.0], &[1.0]]).unwrap();
    let c = mat(&[&[-1.0, 2.0]]).unwrap();
    let d = mat(&[&[1.5]]).unwrap();
    let z = |m: &Mat<f64>| Mat::<f64>::zeros(m.nrows(), m.ncols());
    for (s, want) in [
        (ss(&a, &b, &c, &z(&d)), true),
        (ss(&ad, &b, &c, &d), true),
        (ss(&a, &z(&b), &z(&c), &d), true),
        (ss(&z(&a), &b, &c, &d), true),
        (ss(&z(&a), &z(&b), &z(&c), &z(&d)), true),
    ] {
        assert_eq!(ispassive(&s, 0.0, 0.0).unwrap(), want);
    }
}

#[test]
fn rho_and_nu_are_none() {
    let z = mat(&[&[0.0]]).unwrap();
    let s = ss(&z, &z, &z, &z);
    assert!(matches!(solve_passivity_LMI(&s, None, None), Err(control_rs::Error::Argument(_))));
}

#[test]
fn transfer_function() {
    let o = IoOptions::default();
    assert!(ispassive(&System::Tf(tf_siso(&[1.0], &[1.0, 2.0], &o).unwrap()), 0.0, 0.0).unwrap());
    assert!(!ispassive(&System::Tf(tf_siso(&[1.0], &[1.0, -2.0], &o).unwrap()), 0.0, 0.0).unwrap());
}

#[test]
fn analytic_indices() {
    // G = 1/(s+2): Re G(jw) = 2/(w^2+4) >= 0 -> nu = 0 at w = inf,
    // Re(1/G) = 2 -> rho = 2.
    let g = System::Tf(tf_siso(&[1.0], &[1.0, 2.0], &IoOptions::default()).unwrap());
    assert_close(get_input_ff_index(&g).unwrap(), 0.0, 0.0, 1e-12, "nu");
    assert_close(get_output_fb_index(&g).unwrap(), 2.0, 1e-9, 0.0, "rho");
    let sol = solve_passivity_LMI(&g, Some(0.0), Some(0.0)).unwrap().unwrap();
    assert_eq!(sol.index, None);
}
