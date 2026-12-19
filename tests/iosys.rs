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
use control_rs::nlsys::{self as nl, IoResponseOptions, NlDynamics, Params};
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

// ---- simulation comparisons against forced_response ----

use control_rs::timeresp::{ForcedResponseOptions, forced_response};

fn tvec() -> Vec<f64> {
    control_rs::linalg::linspace(0.0, 10.0, 100)
}

fn mimo1() -> StateSpace {
    StateSpace::new(
        mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap()
}

fn mimo2() -> StateSpace {
    StateSpace::new(
        mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(),
        mat(&[&[0.0, 1.0], &[1.0, 0.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap()
}

fn lti_y(lti: &StateSpace, t: &[f64], u: &[Vec<f64>], x0: &[f64]) -> Vec<Vec<f64>> {
    let r = forced_response(
        &System::Ss(lti.clone()),
        Some(t),
        &ForcedResponseOptions {
            inputs: control_rs::timeresp::ArrayArg::Vec2(u.to_vec()),
            initial_state: control_rs::timeresp::ArrayArg::Vec1(x0.to_vec()),
            squeeze: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    r.outputs().unwrap().to_vec2().unwrap()
}

fn ios_y(ios: &dyn nl::NlDynamics, t: &[f64], u: &[Vec<f64>], x0: &[f64]) -> Vec<Vec<f64>> {
    nl::input_output_response(ios, t, u, x0, &IoResponseOptions::default()).unwrap().outputs
}

/// python: assert_allclose(..., atol=0.002, rtol=0) (integrator tolerance).
fn assert_y(a: &[Vec<f64>], b: &[Vec<f64>], atol: f64) {
    assert_eq!(a.len(), b.len());
    for (ra, rb) in a.iter().zip(b) {
        for (x, y) in ra.iter().zip(rb) {
            assert!((x - y).abs() <= atol, "{x} vs {y}");
        }
    }
}

fn differs(a: &[Vec<f64>], b: &[Vec<f64>]) -> bool {
    a.iter().zip(b).any(|(ra, rb)| ra.iter().zip(rb).any(|(x, y)| (x - y).abs() >= 1e-3))
}

fn sin_u() -> Vec<Vec<f64>> {
    vec![tvec().iter().map(|t| t.sin()).collect()]
}

fn sincos_u() -> Vec<Vec<f64>> {
    let t = tvec();
    vec![t.iter().map(|t| t.sin()).collect(), t.iter().map(|t| t.cos()).collect()]
}

fn arc(s: StateSpace) -> nl::DynSys {
    Arc::new(s)
}

/// TestIOSys.test_linear_iosys
#[test]
fn test_linear_iosys() {
    let lin = siso_linsys();
    for (x, u) in [([0.0, 0.0], 0.0), ([1.0, 0.0], 0.0), ([0.0, 1.0], 0.0), ([0.0, 0.0], 1.0)] {
        let rhs = nl::NlDynamics::rhs(&lin, 0.0, &x, &[u], &Params::new()).unwrap();
        let want = [-x[0] + x[1], -2.0 * x[1] + u];
        assert_eq!(rhs, want);
    }
    let t = tvec();
    assert_y(&ios_y(&lin, &t, &sin_u(), &[0.0, 0.0]), &lti_y(&lin, &t, &sin_u(), &[0.0, 0.0]), 0.002);
    let g = StateSpace::static_gain(mat(&[&[1.0]]).unwrap(), None).unwrap();
    assert_eq!(g.dt(), Timebase::Unspecified);
    let g = StateSpace::static_gain(mat(&[&[1.0]]).unwrap(), Some(Timebase::Discrete(0.1))).unwrap();
    assert_eq!(g.dt(), Timebase::Discrete(0.1));
}

/// TestIOSys.test_tf2io (FutureWarning is python-only)
#[test]
fn test_tf2io() {
    let lin = siso_linsys();
    let tfsys = ss2tf(&lin, &IoOptions::default()).unwrap();
    let io = control_rs::statesp::tf2io(&tfsys, &IoOptions::default()).unwrap();
    let t = tvec();
    assert_y(&ios_y(&io, &t, &sin_u(), &[0.0, 0.0]), &lti_y(&lin, &t, &sin_u(), &[0.0, 0.0]), 0.002);
    let s = control_rs::xferfcn::tf(vec![vec![vec![1.0, 0.0]]], vec![vec![vec![1.0]]], &IoOptions::default()).unwrap();
    assert!(matches!(control_rs::statesp::tf2io(&s, &IoOptions::default()), Err(control_rs::Error::Value(_))));
}

/// TestIOSys.test_sstf_rename
#[test]
fn test_sstf_rename() {
    let sys = rss(4, 1, 1, &RssOptions::default()).unwrap();
    let names = |i: &str, o: &str| IoOptions { inputs: Some(i.into()), outputs: Some(o.into()), ..Default::default() };
    let s2 = control_rs::statesp::ss_from(&System::Ss(sys.clone()), &names("u1", "y1")).unwrap();
    assert_eq!(s2.input_labels(), ["u1"]);
    assert_eq!(s2.output_labels(), ["y1"]);
    assert_eq!(s2.name(), sys.name());
    let t = control_rs::xferfcn::tf_from(&System::Ss(sys.clone()), &names("a", "c")).unwrap();
    assert_eq!(t.input_labels(), ["a"]);
    assert_eq!(t.output_labels(), ["c"]);
    assert_ne!(t.name(), s2.name());
}

fn predprey() -> nl::NonlinearIOSystem {
    nl::nlsys(
        Some(nl::sysfn(|_t, x, _u, _p| {
            let (r, d, b, k, a, c) = (2.0, 0.7, 0.3, 10.0, 8.0, 4.0);
            vec![
                r * x[0] * (1.0 - x[0] / k) - a * x[1] * x[0] / (c + x[0]),
                b * a * x[1] * x[0] / (c + x[0]) - d * x[1],
            ]
        })),
        None,
        Params::new(),
        &IoOptions { states: Some(2.into()), inputs: Some(1.into()), outputs: Some(2.into()), ..Default::default() },
    )
    .unwrap()
}

/// TestIOSys.test_nonlinear_iosys
#[test]
fn test_nonlinear_iosys() {
    let t = tvec();
    let zero = vec![vec![0.0; t.len()]];
    let y = ios_y(&predprey(), &t, &zero, &[0.0, 0.0]);
    assert!(y.iter().flatten().all(|v| v.abs() < 1e-6));
    ios_y(&predprey(), &t, &zero, &[0.5, 0.5]);

    let lin = siso_linsys();
    let (a, b, c) = (lin.a.clone(), lin.b.clone(), lin.c.clone());
    let nlin = nl::nlsys(
        Some(nl::sysfn(move |_t, x, u, _p| (0..2).map(|i| a[(i, 0)] * x[0] + a[(i, 1)] * x[1] + b[(i, 0)] * u[0]).collect())),
        Some(nl::sysfn(move |_t, x, _u, _p| vec![c[(0, 0)] * x[0] + c[(0, 1)] * x[1]])),
        Params::new(),
        &IoOptions { states: Some(2.into()), inputs: Some(1.into()), outputs: Some(1.into()), ..Default::default() },
    )
    .unwrap();
    assert_y(&ios_y(&nlin, &t, &sin_u(), &[0.0, 0.0]), &lti_y(&lin, &t, &sin_u(), &[0.0, 0.0]), 0.002);
}

/// TestIOSys.test_summer
#[test]
fn test_summer() {
    let t = tvec();
    let l = mimo1();
    let lin = l.add(&l).unwrap();
    let ios = nl::ops::parallel(arc(l.clone().with_name("linio1").unwrap()), arc(l.with_name("linio2").unwrap()), 1.0).unwrap();
    assert_y(&ios_y(&ios, &t, &sincos_u(), &[0.0; 4]), &lti_y(&lin, &t, &sincos_u(), &[0.0; 4]), 0.002);
}

/// TestIOSys.test_rmul: u^2 -> linear -> y^2
#[test]
fn test_rmul() {
    let t = tvec();
    let sq = || -> nl::DynSys {
        Arc::new(
            nl::nlsys(None, Some(nl::sysfn(|_t, _x, u, _p| vec![u[0] * u[0]])), Params::new(), &IoOptions {
                inputs: Some(1.into()),
                outputs: Some(1.into()),
                ..Default::default()
            })
            .unwrap(),
        )
    };
    let sys1 = nl::ops::series(arc(siso_linsys()), sq()).unwrap();
    let sys2 = nl::ops::series(sq(), Arc::new(sys1)).unwrap();
    let u = sin_u();
    let u2 = vec![u[0].iter().map(|v| v * v).collect()];
    let ios = ios_y(&sys2, &t, &u, &[0.0, 0.0]);
    let lti = lti_y(&siso_linsys(), &t, &u2, &[0.0, 0.0]);
    let lti2 = vec![lti[0].iter().map(|v| v * v).collect::<Vec<_>>()];
    // python: decimal=3
    assert_y(&ios, &lti2, 1.5e-3);
}

/// TestIOSys.test_bdalg_functions
#[test]
fn test_bdalg_functions() {
    let t = tvec();
    let (l1, l2) = (mimo1(), mimo2());
    let u = sincos_u();
    let x0 = [0.0; 4];
    let ser = ios_y(&nl::ops::series(arc(l1.clone()), arc(l2.clone())).unwrap(), &t, &u, &x0);
    assert_y(&ser, &lti_y(&l2.mul(&l1).unwrap(), &t, &u, &x0), 0.002);
    assert!(differs(&lti_y(&l1.mul(&l2).unwrap(), &t, &u, &x0), &ser));
    let par = ios_y(&nl::ops::parallel(arc(l1.clone()), arc(l2.clone()), 1.0).unwrap(), &t, &u, &x0);
    assert_y(&par, &lti_y(&l1.add(&l2).unwrap(), &t, &u, &x0), 0.002);
    let neg = ios_y(&nl::ops::negate(arc(l1.clone())).unwrap(), &t, &u, &[0.0; 2]);
    assert_y(&neg, &lti_y(&l1.neg().unwrap(), &t, &u, &[0.0; 2]), 0.002);
    let fb = ios_y(&nl::ops::feedback(arc(l1.clone()), arc(l2.clone()), -1.0, None).unwrap(), &t, &u, &x0);
    assert_y(&fb, &lti_y(&l1.feedback(&l2, -1.0).unwrap(), &t, &u, &x0), 0.002);
}

/// TestIOSys.test_algebraic_functions
#[test]
fn test_algebraic_functions() {
    let t = tvec();
    let (l1, l2) = (mimo1(), mimo2());
    let u = sincos_u();
    let x0 = [0.0; 4];
    let mul = ios_y(&nl::ops::series(arc(l1.clone()), arc(l2.clone())).unwrap(), &t, &u, &x0);
    assert_y(&mul, &lti_y(&l2.mul(&l1).unwrap(), &t, &u, &x0), 0.002);
    let sub = ios_y(&nl::ops::parallel(arc(l1.clone()), arc(l2.clone()), -1.0).unwrap(), &t, &u, &x0);
    assert_y(&sub, &lti_y(&l1.sub(&l2).unwrap(), &t, &u, &x0), 0.002);
    assert!(differs(&lti_y(&l2.sub(&l1).unwrap(), &t, &u, &x0), &sub));
}

/// TestIOSys.test_nonsquare_bdalg
#[test]
fn test_nonsquare_bdalg() {
    let t = tvec();
    let a = mat(&[&[-1.0, 1.0, 0.0], &[0.0, -2.0, 0.0], &[0.0, 0.0, -3.0]]).unwrap();
    let s23 = StateSpace::new(a.clone(), mat(&[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]]).unwrap(), control_rs::Mat::identity(3, 3), control_rs::Mat::zeros(3, 2)).unwrap();
    let s32 = StateSpace::new(a, control_rs::Mat::identity(3, 3), mat(&[&[1.0, 0.0, 1.0], &[0.0, 1.0, -1.0]]).unwrap(), control_rs::Mat::zeros(2, 3)).unwrap();
    let u2 = sincos_u();
    let mut u3 = sincos_u();
    u3.push(t.clone());
    let x0 = [0.0; 6];
    let m1 = ios_y(&nl::ops::series(arc(s23.clone()), arc(s32.clone())).unwrap(), &t, &u2, &x0);
    assert_y(&m1, &lti_y(&s32.mul(&s23).unwrap(), &t, &u2, &x0), 0.002);
    let m2 = ios_y(&nl::ops::series(arc(s32.clone()), arc(s23.clone())).unwrap(), &t, &u3, &x0);
    assert_y(&m2, &lti_y(&s23.mul(&s32).unwrap(), &t, &u3, &x0), 0.002);
    let fb = ios_y(&nl::ops::feedback(arc(s32.clone()), arc(s23.clone()), -1.0, None).unwrap(), &t, &u3, &x0);
    assert_y(&fb, &lti_y(&s32.feedback(&s23, -1.0).unwrap(), &t, &u3, &x0), 0.002);
    assert!(matches!(nl::ops::series(arc(s32.clone()), arc(s32)), Err(control_rs::Error::Value(_))));
}

fn assert_ss_close(a: &StateSpace, b: &StateSpace, tol: f64) {
    for (x, y) in [(&a.a, &b.a), (&a.b, &b.b), (&a.c, &b.c), (&a.d, &b.d)] {
        assert_eq!(x.shape(), y.shape());
        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                assert!((x[(i, j)] - y[(i, j)]).abs() < tol, "({i},{j}) {} vs {}", x[(i, j)], y[(i, j)]);
            }
        }
    }
}

fn mimo1_nl(io: IoOptions) -> nl::NonlinearIOSystem {
    let l = mimo1();
    let (a, b, c) = (l.a.clone(), l.b.clone(), l.c.clone());
    let mv = |m: &control_rs::Mat<f64>, v: &[f64]| (0..m.nrows()).map(|i| (0..v.len()).map(|j| m[(i, j)] * v[j]).sum()).collect::<Vec<f64>>();
    nl::nlsys(
        Some(nl::sysfn(move |_t, x, u, _p| mv(&a, x).iter().zip(mv(&b, u)).map(|(p, q)| p + q).collect())),
        Some(nl::sysfn(move |_t, x, _u, _p| mv(&c, x))),
        Params::new(),
        &io,
    )
    .unwrap()
}

fn uy_io(i: &[&str], o: &[&str], name: &str) -> IoOptions {
    IoOptions {
        inputs: Some(SignalSpec::from(i)),
        outputs: Some(SignalSpec::from(o)),
        states: Some(2.into()),
        name: Some(name.into()),
        ..Default::default()
    }
}

/// TestIOSys.test_named_signals
#[test]
fn test_named_signals() {
    let sys1: nl::DynSys = Arc::new(mimo1_nl(uy_io(&["u[0]", "u[1]"], &["y[0]", "y[1]"], "sys1")));
    let sys2: nl::DynSys = Arc::new(mimo2().with_inputs(SignalSpec::from(["u[0]", "u[1]"])).unwrap().with_name("sys2").unwrap());
    let ss_series = mimo1().mul(&mimo2()).unwrap();
    let lin = |s: &nl::InterconnectedSystem| s.linearize_at(&[0.0; 4], &[0.0; 2], 0.0, None, 1e-6).unwrap();
    assert_ss_close(&lin(&nl::ops::series(sys2.clone(), sys1.clone()).unwrap()), &ss_series, 1e-6);

    use nl::{SigSpec, Spec, SpecList, SysSpec};
    let ic = nl::InterconnectedSystem::new(
        vec![sys2.clone(), sys1.clone()],
        &[vec![("sys1", "u[0]").into(), "sys2.y[0]".into()], vec!["sys1.u[1]".into(), "sys2.y[1]".into()]],
        &[SpecList::from("sys2.u[0]"), SpecList::One(Spec::Tuple(SysSpec::Name("sys2".into()), Some(SigSpec::Index(1)), None))],
        &[SpecList::One(Spec::Tuple(SysSpec::Index(1), Some(SigSpec::Name("y[0]".into())), None)), SpecList::from("sys1.y[1]")],
        None,
        &IoOptions::default(),
        None,
    )
    .unwrap();
    assert_ss_close(&lin(&ic), &ss_series, 1e-6);
}

/// TestIOSys.test_named_signals_linearize_inconsistent: x0/u0 lengths
/// inconsistent with the system are rejected. (Signal-count mismatches
/// between names and the update function are only detectable when called;
/// covered by test_find_size.)
#[test]
fn test_named_signals_linearize_inconsistent() {
    let sys2 = mimo1_nl(uy_io(&["u[0]", "u[1]"], &["y[0]", "y[1]"], "sys1"));
    for (x0, u0) in [(&[0.0, 0.0, 0.0][..], &[0.0, 0.0][..]), (&[0.0, 0.0][..], &[0.0, 0.0, 0.0][..])] {
        assert!(sys2.linearize(x0, u0, 0.0, None).is_err(), "{x0:?} {u0:?}");
    }
}

/// TestIOSys.test_lineariosys_statespace
#[test]
fn test_lineariosys_statespace() {
    let s1 = siso_linsys().with_name("siso").unwrap();
    let s2 = siso_linsys().with_name("siso2").unwrap();
    let p = s1.poles().unwrap();
    let mut re: Vec<f64> = p.iter().map(|z| z.re).collect();
    re.sort_by(f64::total_cmp);
    assert_eq!(re, vec![-2.0, -1.0]);
    let ss_series = siso_linsys().mul(&siso_linsys()).unwrap();
    assert_ss_close(&s1.mul(&s2).unwrap(), &ss_series, 1e-12);
    let ser = control_rs::bdalg::series(&[System::Ss(s1.clone()), System::Ss(s2.clone())], &IoOptions::default()).unwrap();
    let System::Ss(ser) = ser else { panic!("series of StateSpace must be StateSpace") };
    assert_ss_close(&ser, &ss_series, 1e-12);
    assert_ss_close(&s1.feedback(&s2, -1.0).unwrap(), &siso_linsys().feedback(&siso_linsys(), -1.0).unwrap(), 1e-12);
    let a = rss(2, 3, 2, &RssOptions::default()).unwrap();
    let b = rss(2, 2, 3, &RssOptions::default()).unwrap();
    let m = b.mul(&a).unwrap();
    assert_eq!((m.ninputs(), m.noutputs(), m.nstates()), (2, 2, 4));
}

fn plant(out: usize, inp: usize) -> StateSpace {
    rss(2, out, inp, &RssOptions { strictly_proper: true, ..Default::default() }).unwrap().with_name("P").unwrap()
}

/// TestIOSys.test_operand_conversion (all parametrized cases; python's
/// operator dunders map onto the StateSpace arithmetic methods).
#[test]
fn test_operand_conversion() {
    let p = plant(2, 2);
    let c = || rss(2, 2, 2, &RssOptions::default()).unwrap();
    let k = mat(&[&[0.3, 0.7], &[0.1, 0.9]]).unwrap();
    let results = [
        p.mul(&c()).unwrap(),
        p.mul_scalar(2.0).unwrap(),
        p.mul_mat(k.as_ref()).unwrap(),
        c().mul(&p).unwrap(),
        p.rmul_mat(k.as_ref()).unwrap(),
        p.add(&c()).unwrap(),
        p.add_scalar(2.0).unwrap(),
        p.add_mat(k.as_ref()).unwrap(),
        c().add(&p).unwrap(),
        (2.0 + &p).unwrap(),
        p.sub(&c()).unwrap(),
        p.add_scalar(-2.0).unwrap(),
        c().sub(&p).unwrap(),
        (2.0 - &p).unwrap(),
    ];
    for pc in results {
        assert_eq!((pc.noutputs(), pc.ninputs()), (2, 2));
    }
    // mixed StateSpace / scalar (2x3 plant times 2 → still 2x3)
    let p23 = plant(2, 3);
    assert_eq!((p23.mul_scalar(2.0).unwrap().noutputs(), p23.mul_scalar(2.0).unwrap().ninputs()), (2, 3));
}

/// TestIOSys.test_operand_incompatible
#[test]
fn test_operand_incompatible() {
    let p = plant(2, 2);
    let p23 = plant(2, 3);
    let r32 = rss(2, 3, 2, &RssOptions::default()).unwrap();
    let r23 = rss(2, 2, 3, &RssOptions::default()).unwrap();
    let k = mat(&[&[2.0]]).unwrap();
    let errs = [
        p.mul(&r32),
        p23.mul_mat(k.as_ref()),
        r23.mul(&p),
        p.add(&r32),
        r23.add(&p),
        p23.add_mat(k.as_ref()),
        p.sub(&r32),
        r23.sub(&p),
    ];
    for e in errs {
        assert!(matches!(&e, Err(control_rs::Error::Value(m)) if m.contains("incompatible")), "{e:?}");
    }
    // NonlinearIOSystem operators
    let (pa, r32a, r23a) = (arc(p), arc(r32), arc(r23));
    assert!(nl::ops::series(r32a.clone(), pa.clone()).is_err());
    assert!(nl::ops::series(pa.clone(), r23a.clone()).is_err());
    assert!(nl::ops::parallel(pa.clone(), r32a.clone(), 1.0).is_err());
    assert!(nl::ops::parallel(r23a.clone(), pa.clone(), 1.0).is_err());
    assert!(nl::ops::parallel(pa.clone(), r32a, -1.0).is_err());
    assert!(nl::ops::parallel(r23a, pa, -1.0).is_err());
}

/// TestIOSys.test_duplicates (name-collision part; python's "duplicate
/// object" identity warning has no Rust equivalent since Arc'd systems are
/// distinct values)
#[test]
fn test_duplicates() {
    let sq = |name: &str| -> nl::DynSys {
        Arc::new(
            nl::nlsys(None, Some(nl::sysfn(|_t, _x, u, _p| vec![u[0] * u[0]])), Params::new(), &IoOptions {
                inputs: Some(1.into()),
                outputs: Some(1.into()),
                name: Some(name.into()),
                ..Default::default()
            })
            .unwrap(),
        )
    };
    // python passes states=0 and silently ends with nstates=0 despite the
    // subsystem states; control_rs rejects that label count, so states are left generic.
    let io0 = IoOptions { inputs: Some(0.into()), outputs: Some(0.into()), ..Default::default() };
    let ic = nl::InterconnectedSystem::new(vec![sq("sys"), arc(siso_linsys()), sq("sys")], &[], &[], &[], None, &io0, None).unwrap();
    assert!(ic.warnings.iter().any(|w| w.contains("duplicate name")), "{:?}", ic.warnings);
    let ic = nl::InterconnectedSystem::new(vec![sq("nlios1"), arc(siso_linsys()), sq("nlios2")], &[], &[], &[], None, &io0, None).unwrap();
    assert!(!ic.warnings.iter().any(|w| w.contains("duplicate")), "{:?}", ic.warnings);
}

fn ic_new(sys: Vec<nl::DynSys>, conns: &[Vec<nl::Spec>], inp: &[nl::SpecList], out: &[nl::SpecList]) -> nl::InterconnectedSystem {
    nl::InterconnectedSystem::new(sys, conns, inp, out, None, &IoOptions::default(), None).unwrap()
}

/// TestIOSys.test_connect
#[test]
fn test_connect() {
    let t = tvec();
    let u = sin_u();
    let x0 = [0.0; 4];
    let s1 = arc(siso_linsys().with_name("iosys1").unwrap());
    let s2 = arc(siso_linsys().with_name("iosys2").unwrap());
    let lin_series = siso_linsys().mul(&siso_linsys()).unwrap();
    let ser = ic_new(vec![s1.clone(), s2.clone()], &[vec![1.into(), 0.into()]], &[0.into()], &[1.into()]);
    assert_y(&ios_y(&ser, &t, &u, &x0), &lti_y(&lin_series, &t, &u, &x0), 0.002);
    assert!(isctime(Some(&ser), None, true).unwrap());
    let fb = ic_new(
        vec![s1, s2],
        &[vec![1.into(), 0.into()], vec![0.into(), (1usize, 0usize, -1.0).into()]],
        &[0.into()],
        &[0.into()],
    );
    let lin_fb = siso_linsys().feedback(&siso_linsys(), -1.0).unwrap();
    assert_y(&ios_y(&fb, &t, &u, &x0), &lti_y(&lin_fb, &t, &u, &x0), 0.002);
}

/// TestIOSys.test_connect_spec_variants (all parametrized cases)
#[test]
fn test_connect_spec_variants() {
    use nl::{SigSpec, Spec, SpecList, SysSpec};
    let t = tvec();
    let u = sin_u();
    let x0 = [0.0; 4];
    let lti = lti_y(&siso_linsys().mul(&siso_linsys()).unwrap(), &t, &u, &x0);
    let one = |v: Vec<Spec>| SpecList::Many(v);
    let tup = |s: usize, i: usize| -> Spec { (s, i).into() };
    let tupg = |s: usize, i: usize, g: f64| -> Spec { (s, i, g).into() };
    type Case = (Vec<Vec<Spec>>, Vec<SpecList>, Vec<SpecList>);
    let cases: Vec<Case> = vec![
        (vec![vec![tup(1, 0), tupg(0, 0, 1.0)]], vec![one(vec![tupg(0, 0, 1.0)])], vec![one(vec![tupg(1, 0, 1.0)])]),
        (vec![vec![tup(1, 0), tupg(0, 0, -1.0)]], vec![one(vec![tup(0, 0)])], vec![one(vec![tupg(1, 0, -1.0)])]),
        (vec![vec![tup(1, 0), tup(0, 0)]], vec![one(vec![tup(0, 0)])], vec![one(vec![tup(1, 0)])]),
        (vec![vec![tup(1, 0), tup(0, 0)]], vec![tup(0, 0).into()], vec![tup(1, 0).into()]),
        (vec![vec!["sys2.u[0]".into(), "sys1.y[0]".into()]], vec!["sys1.u[0]".into()], vec!["sys2.y[0]".into()]),
        (vec![vec!["sys2.u[0]".into(), "-sys1.y[0]".into()]], vec!["sys1.u[0]".into()], vec!["-sys2.y[0]".into()]),
        (
            vec![vec!["sys2.u[0]".into(), Spec::Tuple(SysSpec::Name("sys1".into()), Some(SigSpec::Name("y[0]".into())), None)]],
            vec![tup(0, 0).into()],
            vec![Spec::Tuple(SysSpec::Index(1), None, None).into()],
        ),
        (vec![vec![1.into(), 0.into()]], vec![0.into()], vec![1.into()]),
    ];
    for (c, i, o) in cases {
        let s1 = arc(siso_linsys().with_name("sys1").unwrap());
        let s2 = arc(siso_linsys().with_name("sys2").unwrap());
        let ic = ic_new(vec![s1, s2], &c, &i, &o);
        let y = ios_y(&ic, &t, &u, &x0);
        assert_y(&y, &lti, 0.002);
    }
}

fn discrete_siso() -> StateSpace {
    siso_linsys().with_dt(Timebase::DiscreteUnspecified)
}

/// TestIOSys.test_discrete
#[test]
fn test_discrete() {
    let t = tvec();
    let lin = discrete_siso();
    // dt=True: one sample per step, so integer sample times are used
    let tt: Vec<f64> = (0..100).map(|k| k as f64).collect();
    let u = vec![tt.iter().map(|t| t.sin()).collect::<Vec<f64>>()];
    assert_y(&ios_y(&lin, &tt, &u, &[0.0, 0.0]), &lti_y(&lin, &tt, &u, &[0.0, 0.0]), 0.002);
    let dt = t[1] - t[0];
    let lin = mimo1().with_dt(Timebase::Discrete(dt));
    assert_y(&ios_y(&lin, &t, &sincos_u(), &[0.0; 2]), &lti_y(&lin, &t, &sincos_u(), &[0.0; 2]), 0.002);
}

/// TestIOSys.test_discrete_iosys
#[test]
fn test_discrete_iosys() {
    let nld = nl::nlsys(
        Some(nl::sysfn(|_t, x, u, p| vec![p["a00"] * x[0] + p["a01"] * x[1], p["a11"] * x[1] + u[0]])),
        Some(nl::sysfn(|_t, x, _u, _p| vec![x[0]])),
        Params::new(),
        &IoOptions { inputs: Some(1.into()), outputs: Some(1.into()), states: Some(2.into()), dt: Some(Timebase::DiscreteUnspecified), ..Default::default() },
    )
    .unwrap();
    let p: Params = [("a00", -1.0), ("a01", 1.0), ("a11", -2.0)].iter().map(|(k, v)| (k.to_string(), *v)).collect();
    let tt: Vec<f64> = (0..100).map(|k| k as f64).collect();
    let u = vec![tt.iter().map(|t| t.sin()).collect::<Vec<f64>>()];
    let y = nl::input_output_response(&nld, &tt, &u, &[0.0, 0.0], &IoResponseOptions { params: Some(p), ..Default::default() }).unwrap().outputs;
    assert_y(&y, &lti_y(&discrete_siso(), &tt, &u, &[0.0, 0.0]), 0.002);
}

/// test_nonuniform_timepts (all parametrized sizes)
#[test]
fn test_nonuniform_timepts() {
    for (ns, ni, no) in [(2, 1, 1), (4, 2, 3), (0, 1, 1), (0, 3, 2)] {
        let sys = if ns > 0 {
            rss(ns, no, ni, &RssOptions { seed: Some(7), ..Default::default() }).unwrap()
        } else {
            let d = control_rs::Mat::from_fn(no, ni, |i, j| 0.1 + 0.3 * i as f64 + 0.2 * j as f64);
            StateSpace::new(control_rs::Mat::zeros(0, 0), control_rs::Mat::zeros(0, ni), control_rs::Mat::zeros(no, 0), d).unwrap()
        };
        let unifpts: Vec<f64> = (0..=10).map(|k| k as f64).collect();
        let uniform = vec![vec![1.0, 2.0, 3.0, 2.0, 1.0, -1.0, -3.0, -5.0, -7.0, -3.0, 1.0]; ni];
        let x0 = vec![0.0; ns];
        let y_unif = ios_y(&sys, &unifpts, &uniform, &x0);
        let noufpts = [0.0, 2.0, 4.0, 8.0, 10.0];
        let nonunif = vec![vec![1.0, 3.0, 1.0, -7.0, 1.0]; ni];
        let y_nouf = ios_y(&sys, &noufpts, &nonunif, &x0);
        let pick: Vec<Vec<f64>> = y_unif.iter().map(|r| [0, 2, 4, 8, 10].iter().map(|&k| r[k]).collect()).collect();
        // python: decimal=6
        assert_y(&pick, &y_nouf, 1.5e-6);
        let y_even = nl::input_output_response(&sys, &noufpts, &nonunif, &x0, &IoResponseOptions {
            evaluation_times: Some(unifpts.clone()),
            ..Default::default()
        })
        .unwrap()
        .outputs;
        assert_y(&y_unif, &y_even, 1.5e-6);
    }
}

fn eqpt_sys() -> nl::NonlinearIOSystem {
    nl::nlsys(
        Some(nl::sysfn(|_t, x, u, _p| vec![x[0] / 2.0 + u[0], x[0] - x[1] * x[1] + u[1], x[1] - x[2]])),
        Some(nl::sysfn(|_t, x, u, _p| vec![x[0], x[1] + u[1]])),
        Params::new(),
        &IoOptions { states: Some(3.into()), inputs: Some(2.into()), outputs: Some(2.into()), dt: Some(Timebase::Discrete(1.0)), ..Default::default() },
    )
    .unwrap()
}

/// test_operating_point. The return_outputs/return_result tuple forms are
/// python return-shape plumbing: `OperatingPoint` always carries states,
/// inputs, outputs and the solver result.
#[test]
fn test_operating_point() {
    let sys = eqpt_sys();
    let op = nl::find_operating_point(&sys, &[0.0], Some(&[0.0]), &Default::default()).unwrap();
    let xs = op.states.clone().unwrap();
    let us = op.inputs.clone().unwrap();
    let l1 = nl::linearize(&sys, &xs, &us, 0.0, None, 1e-6, false).unwrap();
    let l2 = sys.linearize(&xs, &us, 0.0, None).unwrap();
    assert_ss_close(&l1, &l2, 1e-12);
    assert!(op.outputs.is_some());
    assert!(op.result.success);
}

/// test_iosys_sample
#[test]
fn test_iosys_sample() {
    let c = rss(2, 1, 1, &RssOptions::default()).unwrap();
    let d = c.sample(0.1, control_rs::statesp::SampleMethod::Zoh, None, None, true).unwrap();
    assert_eq!(d.dt(), Timebase::Discrete(0.1));
    let d = control_rs::dtime::sample_system(&System::Ss(c), 0.1, &Default::default()).unwrap();
    let System::Ss(d) = d else { panic!("sample_system of StateSpace must be StateSpace") };
    assert_eq!(d.dt(), Timebase::Discrete(0.1));
}

/// test_update_names: update_names maps onto the set_name/set_inputs/
/// set_outputs/set_states setters (prefix is the setter's second argument).
/// The TypeError cases (bad keyword, positional argument) are enforced by
/// the method signatures.
#[test]
fn test_update_names() {
    let mut sys = rss(2, 2, 2, &RssOptions { io: IoOptions { states: Some(SignalSpec::from(["x1", "x2"])), ..Default::default() }, ..Default::default() }).unwrap();
    sys.set_name("new").unwrap();
    sys.set_states(2.into(), "x").unwrap();
    sys.set_inputs(SignalSpec::from(["u1", "u2"]), "u").unwrap();
    sys.set_outputs(2.into(), "yy").unwrap();
    assert_eq!(sys.name(), "new");
    assert_eq!(sys.input_labels(), ["u1", "u2"]);
    assert_eq!(sys.output_labels(), ["yy[0]", "yy[1]"]);
    assert_eq!(sys.state_labels(), ["x[0]", "x[1]"]);
    assert!(sys.set_inputs(3.into(), "u").is_err());
    assert!(sys.set_outputs(3.into(), "y").is_err());
    assert!(sys.set_states(3.into(), "x").is_err());
    let mut t = control_rs::xferfcn::tf_siso(&[1.0], &[1.0, 2.0, 1.0], &IoOptions::default()).unwrap();
    assert!(t.set_states(2.into(), "x").is_err());
}

/// test_signal_indexing (name lookup; python's tuple-of-names keys have no
/// Rust equivalent, an unknown name gives ControlIndexError-like `Error::Index`)
#[test]
fn test_signal_indexing() {
    use control_rs::timeresp::{StepResponseOptions, initial_response, step_response};
    let sys = System::Ss(rss(4, 2, 1, &RssOptions { strictly_proper: true, ..Default::default() }).unwrap());
    let r = initial_response(&sys, None, &StepResponseOptions::default()).unwrap();
    let y = r.outputs().unwrap();
    assert_eq!(y.by_name("y[0]").unwrap().shape, y.shape[1..].to_vec());
    assert_eq!(y.get(&[0, 0]).unwrap(), 0.0);
    let r = step_response(&sys, None, &StepResponseOptions { squeeze: Some(true), ..Default::default() }).unwrap();
    let y = r.outputs().unwrap();
    assert_eq!(y.by_name("y[0]").unwrap().shape, y.shape[1..].to_vec());
    assert!(matches!(y.by_name("u[0]"), Err(control_rs::Error::Index(_))));
}

fn relabel() -> IoOptions {
    IoOptions {
        inputs: Some("u".into()),
        outputs: Some("y".into()),
        states: Some("x".into()),
        name: Some("new".into()),
        ..Default::default()
    }
}

/// test_relabeling (ss, tf, frd, nlsys, flatsys)
#[test]
fn test_relabeling() {
    let sys = rss(1, 1, 1, &RssOptions { io: IoOptions::named("sys"), ..Default::default() }).unwrap();
    let no_states = IoOptions { states: None, ..relabel() };
    let check = |s: &dyn InputOutputSystem| {
        assert_eq!(s.input_labels(), ["u"]);
        assert_eq!(s.output_labels(), ["y"]);
        if s.nstates() > 0 {
            assert_eq!(s.state_labels(), ["x"]);
        }
        assert_eq!(s.name(), "new");
    };
    check(&control_rs::statesp::ss_from(&System::Ss(sys.clone()), &relabel()).unwrap());
    check(&control_rs::xferfcn::tf_from(&System::Ss(sys.clone()), &no_states).unwrap());
    check(&control_rs::frdata::frd_from(&sys, &[0.1, 1.0, 10.0], false, &no_states).unwrap());
    check(&nl::nlsys_from_ss(&sys, &relabel()).unwrap());
    check(&control_rs::flatsys::flatsys_from_ss(&sys, &relabel()).unwrap());
}

/// test_signal_prefixing (ss, tf, frd, nlsys; flatsys shares nlsys naming)
#[test]
fn test_signal_prefixing() {
    let sys = rss(2, 1, 1, &RssOptions::default()).unwrap();
    let pre = |s: &mut dyn InputOutputSystem| {
        s.set_inputs(1.into(), "uu").unwrap();
        s.set_outputs(1.into(), "yy").unwrap();
        if s.nstates() > 0 {
            s.set_states(s.nstates().into(), "xx").unwrap();
        }
        assert_eq!(s.input_labels(), ["uu[0]"]);
        assert_eq!(s.output_labels(), ["yy[0]"]);
        if s.nstates() > 0 {
            assert_eq!(s.state_labels(), ["xx[0]", "xx[1]"]);
        }
    };
    pre(&mut sys.clone());
    pre(&mut ss2tf(&sys, &IoOptions::default()).unwrap());
    pre(&mut control_rs::frdata::frd_from(&sys, &[0.1, 1.0, 10.0], false, &IoOptions::default()).unwrap());
    pre(&mut nl::nlsys_from_ss(&sys, &IoOptions::default()).unwrap());
    pre(&mut control_rs::flatsys::flatsys_from_ss(&sys, &IoOptions::default()).unwrap());
}

fn eqpt_dt(dt: Timebase) -> nl::NonlinearIOSystem {
    nl::nlsys(
        Some(nl::sysfn(|_t, x, u, _p| vec![x[0] / 2.0 + u[0], x[0] - x[1] * x[1] + u[1], x[1] - x[2]])),
        Some(nl::sysfn(|_t, x, u, _p| vec![x[0], x[1] + u[1]])),
        Params::new(),
        &IoOptions { states: Some(3.into()), inputs: Some(2.into()), outputs: Some(2.into()), dt: Some(dt), ..Default::default() },
    )
    .unwrap()
}

/// test_find_eqpt (all parametrized cases; dx0/idx/ix are None in every case)
#[test]
fn test_find_eqpt() {
    let r2 = 2f64.sqrt();
    let (c, u, d) = (Timebase::Continuous, Timebase::Unspecified, Timebase::Discrete(1.0));
    type Case = (Vec<f64>, Vec<f64>, Option<Vec<usize>>, Option<Vec<f64>>, Option<Vec<usize>>, Timebase, Option<(Vec<f64>, Vec<f64>)>);
    let cases: Vec<Case> = vec![
        (vec![0.0], vec![0.0], None, None, None, c, Some((vec![0.0; 3], vec![0.0; 2]))),
        (vec![0.0], vec![0.0], None, None, None, u, Some((vec![0.0; 3], vec![0.0; 2]))),
        (vec![0.9; 3], vec![-1.0, 0.0], None, None, None, c, Some((vec![2.0, r2, r2], vec![-1.0, 0.0]))),
        (vec![0.9, -0.9, 0.9], vec![-1.0, 0.0], None, None, None, c, Some((vec![2.0, -r2, -r2], vec![-1.0, 0.0]))),
        (vec![0.0], vec![0.0], None, None, None, d, Some((vec![0.0; 3], vec![0.0; 2]))),
        (vec![0.0], vec![-1.0, 0.0], None, None, None, d, None),
        (vec![0.0, -0.1, 0.0], vec![0.0, -0.25], None, None, None, d, Some((vec![0.0, -0.5, -0.25], vec![0.0, -0.25]))),
        (vec![0.9; 3], vec![-0.9, 0.0], None, Some(vec![2.0, r2]), None, c, Some((vec![2.0, r2, r2], vec![-1.0, 0.0]))),
        (vec![0.0], vec![0.0, -0.25], None, Some(vec![0.0, -0.75]), None, d, Some((vec![0.0, -0.5, -0.25], vec![0.0, -0.25]))),
        (vec![0.9; 3], vec![-1.0, 0.0], Some(vec![0]), Some(vec![2.0, r2]), Some(vec![1]), c, Some((vec![2.0, r2, r2], vec![-1.0, 0.0]))),
        (vec![0.0], vec![0.0, -0.22], Some(vec![0]), Some(vec![0.0, -0.75]), Some(vec![1]), d, Some((vec![0.0, -0.5, -0.25], vec![0.0, -0.25]))),
    ];
    for (k, (x0, u0, iu, y0, iy, dt, expect)) in cases.into_iter().enumerate() {
        let sys = eqpt_dt(dt);
        let op = nl::find_eqpt(&sys, &x0, Some(&u0), &nl::FindOperatingPointOptions {
            outputs: y0,
            input_indices: iu,
            output_indices: iy,
            ..Default::default()
        })
        .unwrap();
        match expect {
            None => {
                assert!(op.states.is_none() && op.inputs.is_none(), "case {k}");
            }
            Some((xe, ue)) => {
                // python: atol=1e-6
                let x = op.states.unwrap();
                let u = op.inputs.unwrap();
                for (a, b) in x.iter().zip(&xe).chain(u.iter().zip(&ue)) {
                    assert!((a - b).abs() < 1e-6, "case {k}: {x:?} {u:?}");
                }
            }
        }
    }
}

/// test_find_operating_point (default solver: no exact solution gives
/// `None` states/inputs and an unsuccessful result; root_method selection
/// is not exposed, see FindOperatingPointOptions)
#[test]
fn test_find_operating_point() {
    let sys = eqpt_dt(Timebase::Discrete(1.0));
    let op = nl::find_operating_point(&sys, &[0.0], Some(&[-1.0, 0.0]), &Default::default()).unwrap();
    assert!(op.states.is_none());
    assert!(op.inputs.is_none());
    assert!(!op.result.success);
}
