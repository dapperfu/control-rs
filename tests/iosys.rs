//! Port of python-control/control/tests/iosys_test.py and namedio_test.py
//! (naming, signal lookup and timebase parts).
//! Requirements: SRS-IOSYS-001..008.

use control_rs::iosys::*;
use control_rs::*;

fn sys() -> StateSpace {
    StateSpace::new(
        control_rs::linalg::mat(&[&[-1.0, 0.0], &[0.0, -2.0]]).unwrap(),
        control_rs::linalg::mat(&[&[1.0], &[1.0]]).unwrap(),
        control_rs::linalg::mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        control_rs::linalg::mat(&[&[0.0], &[0.0]]).unwrap(),
    )
    .unwrap()
}

#[test]
fn test_labels_and_lookup() {
    let mut s = sys();
    assert_eq!(s.input_labels(), &["u[0]".to_string()]);
    assert_eq!(s.output_labels(), &["y[0]".to_string(), "y[1]".to_string()]);
    assert!(s.name().starts_with("sys["));
    s.set_outputs(SignalSpec::from(["a", "b"]), "y").unwrap();
    assert_eq!(s.find_output("b"), Some(1));
    assert_eq!(s.find_output("c"), None);
    assert_eq!(s.find_outputs(&["b", "a"]), Some(vec![1, 0]));
    assert!(s.set_outputs(SignalSpec::from(["a"]), "y").is_err());
    let labels = generic_labels("x", 3);
    assert_eq!(find_signals(&["x[1:3]"], &labels), Some(vec![1, 2]));
    assert_eq!(find_signals(&["x"], &labels), Some(vec![0, 1, 2]));
    assert_eq!(
        process_signal_list(&SignalSpec::Count(2), "u"),
        vec!["u[0]", "u[1]"]
    );
}

#[test]
fn test_timebase_functions() {
    let c = sys();
    let d = sys().with_dt(Timebase::Discrete(0.1));
    assert_eq!(timebase(Some(&c), true), Some(Timebase::Continuous));
    assert_eq!(timebase(Some(&d), true), Some(Timebase::Discrete(0.1)));
    assert!(isctime(Some(&c), None, false).unwrap());
    assert!(isdtime(Some(&d), false, None).unwrap());
    assert_eq!(
        common_timebase(Timebase::Discrete(0.1), Timebase::DiscreteUnspecified).unwrap(),
        Timebase::Discrete(0.1)
    );
    assert!(common_timebase(Timebase::Discrete(0.1), Timebase::Discrete(0.2)).is_err());
    assert_eq!(Timebase::from(true), Timebase::DiscreteUnspecified);
    assert_eq!(Timebase::from(0.0), Timebase::Continuous);
    assert!(issiso(Some(&c), false).is_ok_and(|v| !v));
    assert!(issiso(None, true).is_err());
}

#[test]
fn test_repr_and_named_signal() {
    let s = sys().with_name("P").unwrap();
    let r = iosys_repr(&s, Some("info")).unwrap();
    assert_eq!(r, "<StateSpace P: ['u[0]'] -> ['y[0]', 'y[1]']>");
    assert!(iosys_repr(&s, Some("bogus")).is_err());
    let ns = NamedSignal::new(
        vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        Some(vec!["a".into(), "b".into()]),
    )
    .unwrap();
    assert_eq!(ns.get("b").unwrap(), &[3.0, 4.0]);
    assert!(ns.get("c").is_err());
}

#[test]
fn test_extended_names() {
    let s = sys().with_name("G").unwrap();
    let t = ss2tf(&s, &IoOptions::default()).unwrap();
    assert_eq!(t.name(), "G$converted");
    let named = ss2tf(&s, &IoOptions::named("H")).unwrap();
    assert_eq!(named.name(), "H");
}

// ---- iosys_test.py ports (TestIOSys and module-level tests) ----

use control_rs::linalg::mat;
use control_rs::nlsys::{self as nl, IoResponseOptions, Params};
use control_rs::statesp::{RssOptions, drss, rss};
use std::sync::Arc;

fn kincar() -> nl::NonlinearIOSystem {
    nl::nlsys(
        Some(nl::sysfn(|_t, x, u, _p| vec![x[2].cos() * u[0], x[2].sin() * u[0], u[1]])),
        Some(nl::sysfn(|_t, x, _u, _p| x[0..2].to_vec())),
        Params::new(),
        &IoOptions {
            states: Some(SignalSpec::Count(3)),
            inputs: Some(SignalSpec::Count(2)),
            outputs: Some(SignalSpec::Count(2)),
            ..Default::default()
        },
    )
    .unwrap()
}

fn siso_linsys() -> StateSpace {
    StateSpace::new(
        mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(),
        mat(&[&[0.0], &[1.0]]).unwrap(),
        mat(&[&[1.0, 0.0]]).unwrap(),
        mat(&[&[0.0]]).unwrap(),
    )
    .unwrap()
}

fn assert_mat(a: &control_rs::Mat<f64>, rows: &[&[f64]], tol: f64) {
    for (i, r) in rows.iter().enumerate() {
        for (j, v) in r.iter().enumerate() {
            assert!((a[(i, j)] - v).abs() < tol, "({i},{j}) {} vs {v}", a[(i, j)]);
        }
    }
}

/// TestIOSys.test_linearize (the "x0 too short" warning is python-only).
#[test]
fn test_linearize() {
    let lin = siso_linsys();
    let io = nl::nlsys_from_ss(&lin, &IoOptions::default()).unwrap();
    let l = io.linearize(&[0.0, 0.0], &[0.0], 0.0, None).unwrap();
    assert_mat(&l.a, &[&[-1.0, 1.0], &[0.0, -2.0]], 1e-6);
    assert_mat(&l.b, &[&[0.0], &[1.0]], 1e-6);
    assert_mat(&l.c, &[&[1.0, 0.0]], 1e-6);
    assert_mat(&l.d, &[&[0.0]], 1e-6);

    let l = kincar().linearize(&[0.0, 0.0, 0.0], &[0.0, 0.0], 0.0, None).unwrap();
    assert_mat(&l.a, &[&[0.0; 3], &[0.0; 3], &[0.0; 3]], 1e-6);
    assert_mat(&l.b, &[&[1.0, 0.0], &[0.0, 0.0], &[0.0, 1.0]], 1e-6);
    assert_mat(&l.c, &[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]], 1e-6);
    assert_mat(&l.d, &[&[0.0, 0.0], &[0.0, 0.0]], 1e-6);

    // fewer than the required elements are padded
    let padded = nl::linearize(&kincar(), &[0.0, 0.0], &[0.0], 0.0, None, 1e-6, false).unwrap();
    assert_eq!(padded.nstates(), 3);
    assert_eq!(padded.ninputs(), 2);
}

/// TestIOSys.test_static_nonlinearity: linear system in series after a
/// saturation equals the linear response to the saturated input.
#[test]
fn test_static_nonlinearity() {
    let sat = |u: f64| if u.abs() < 1.0 { u } else { u.signum() };
    let nlsat: nl::DynSys = Arc::new(
        nl::nlsys(None, Some(nl::sysfn(move |_t, _x, u, _p| vec![sat(u[0])])), Params::new(), &IoOptions {
            inputs: Some(SignalSpec::Count(1)),
            outputs: Some(SignalSpec::Count(1)),
            ..Default::default()
        })
        .unwrap(),
    );
    let t = control_rs::linalg::linspace(0.0, 10.0, 100);
    let u: Vec<f64> = t.iter().map(|t| 2.0 * t.sin()).collect();
    let usat: Vec<f64> = u.iter().map(|&v| sat(v)).collect();
    let ser = nl::ops::series(nlsat, Arc::new(siso_linsys())).unwrap();
    let ios = nl::input_output_response(&ser, &t, &[u], &[0.0, 0.0], &IoResponseOptions::default()).unwrap();
    let lti = nl::input_output_response(&siso_linsys(), &t, &[usat], &[0.0, 0.0], &IoResponseOptions::default()).unwrap();
    for (a, b) in ios.outputs[0].iter().zip(&lti.outputs[0]) {
        // python compares with decimal=2 (integrator tolerance)
        assert!((a - b).abs() < 1e-2, "{a} vs {b}");
    }
}

/// test_find_size: inconsistent sizes are rejected.
/// Deviation: python lets `nlsys` omit all sizes and infers them from
/// X0/U at simulation time; control_rs requires `states` for a system with
/// dynamics, so the first (size-inference) part is checked with sizes given.
#[test]
fn test_find_size() {
    let f = || nl::sysfn(|_t, x, u, _p| x.iter().zip(u).map(|(x, u)| -x + u).collect());
    let g = || nl::sysfn(|_t, x, _u, _p| x[..1].to_vec());
    let t = control_rs::linalg::linspace(0.0, 1.0, 50);
    let sys = nl::nlsys(Some(f()), Some(g()), Params::new(), &IoOptions {
        states: Some(SignalSpec::Count(2)),
        inputs: Some(SignalSpec::Count(2)),
        outputs: Some(SignalSpec::Count(1)),
        ..Default::default()
    })
    .unwrap();
    let r = nl::input_output_response(&sys, &t, &[vec![0.0], vec![1.0]], &[0.0, 0.0], &Default::default()).unwrap();
    assert_eq!(r.states.len(), 2);
    assert_eq!(r.inputs.len(), 2);
    assert_eq!(r.outputs.len(), 1);

    let fixed = |outputs: Option<SignalSpec>| {
        nl::nlsys(Some(f()), Some(g()), Params::new(), &IoOptions {
            inputs: Some(SignalSpec::Count(2)),
            states: Some(SignalSpec::Count(2)),
            outputs,
            ..Default::default()
        })
        .unwrap()
    };
    let sys = fixed(None);
    assert!(nl::input_output_response(&sys, &t, &[vec![0.0], vec![1.0]], &[0.0, 0.0, 1.0], &Default::default()).is_err());
    assert!(nl::input_output_response(&sys, &t, &[vec![0.0], vec![1.0], vec![2.0]], &[0.0, 0.0], &Default::default()).is_err());
    let sys = fixed(Some(SignalSpec::Count(2)));
    assert!(nl::input_output_response(&sys, &t, &[vec![0.0], vec![1.0]], &[0.0, 0.0], &Default::default()).is_err());
}

/// test_rss: sizes, names, timebase and stability of random systems.
#[test]
fn test_rss() {
    let s = rss(1, 1, 1, &RssOptions::default()).unwrap();
    assert_eq!((s.ninputs(), s.noutputs(), s.nstates()), (1, 1, 1));
    assert_eq!(s.dt(), Timebase::Continuous);
    assert!(s.poles().unwrap().iter().all(|p| p.re < 0.0));

    let opts = RssOptions { io: IoOptions { dt: Some(Timebase::Unspecified), name: Some("sys".into()), ..Default::default() }, ..Default::default() };
    let s = rss(4, 3, 2, &opts).unwrap();
    assert_eq!(s.name(), "sys");
    assert_eq!((s.ninputs(), s.noutputs(), s.nstates()), (2, 3, 4));
    assert_eq!(s.dt(), Timebase::Unspecified);
    assert!(s.poles().unwrap().iter().all(|p| p.re < 0.0));

    let opts = RssOptions { io: IoOptions { dt: Some(Timebase::DiscreteUnspecified), ..Default::default() }, ..Default::default() };
    for s in [rss(1, 1, 2, &opts).unwrap(), drss(1, 1, 2, &opts).unwrap()] {
        assert_eq!(s.ninputs(), 2);
        assert_eq!(s.dt(), Timebase::DiscreteUnspecified);
        assert!(s.poles().unwrap().iter().all(|p| p.norm() < 1.0));
    }
    let cont = RssOptions { io: IoOptions::dt(Timebase::Continuous), ..Default::default() };
    assert!(matches!(drss(2, 1, 1, &cont), Err(control_rs::Error::Value(m)) if m.contains("continuous timebase")));
}
