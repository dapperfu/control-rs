//! Tests for `nlsys` (ports of python-control `nlsys_test.py` and
//! `interconnect_test.py` plus golden fixtures).

mod common;

use std::sync::Arc;

use common::*;
use control_rs::iosys::{InputOutputSystem, IoOptions, SignalSpec, Timebase};
use control_rs::linalg::{Mat, mat};
use control_rs::nlsys::*;
use control_rs::statesp::{StateSpace, ss, summing_junction};
use control_rs::{Lti, linalg};

fn pendulum() -> NonlinearIOSystem {
    let mut p = Params::new();
    p.insert("k".into(), 1.0);
    nlsys(
        Some(sysfn(|_t, x, u, p| {
            vec![x[1], -p.get("k").copied().unwrap_or(1.0) * x[0].sin() - 0.5 * x[1] + u[0]]
        })),
        None,
        p,
        &IoOptions {
            inputs: Some(SignalSpec::Count(1)),
            states: Some(SignalSpec::Count(2)),
            ..Default::default()
        },
    )
    .unwrap()
}

fn rows(v: &serde_json::Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(vec_f).collect()
}

#[test]
fn fixture_pendulum_free_tight() {
    let fx = fixture("nlsys");
    let (inp, exp) = case(&fx, "pendulum_free_tight");
    let t = vec_f(&inp["T"]);
    let mut opts = IoResponseOptions::default();
    opts.solve_ivp.rtol = 1e-9;
    opts.solve_ivp.atol = 1e-12;
    let r = input_output_response(&pendulum(), &t, &[vec![0.0]], &vec_f(&inp["X0"]), &opts).unwrap();
    let x = rows(&exp["x"]);
    for i in 0..2 {
        // same RK45 algorithm and tolerances; agreement limited by the integrator tolerance
        assert_vec_close(&r.states[i], &x[i], 1e-7, 1e-9, "pendulum states");
    }
}

#[test]
fn fixture_find_eqpt_pendulum() {
    let fx = fixture("nlsys");
    let (inp, exp) = case(&fx, "find_eqpt_pendulum");
    let op = find_eqpt(&pendulum(), &vec_f(&inp["x0"]), Some(&[num(&inp["u0"])]), &Default::default()).unwrap();
    assert!(op.result.success);
    // root finders differ; equilibrium agrees to solver tolerance
    assert_vec_close(op.states.as_ref().unwrap(), &vec_f(&exp["xe"]), 0.0, 1e-9, "xe");
    assert_vec_close(op.inputs.as_ref().unwrap(), &vec_f(&exp["ue"]), 0.0, 1e-12, "ue");
}

#[test]
fn fixture_linearize_pendulum() {
    let fx = fixture("nlsys");
    let (inp, exp) = case(&fx, "linearize_pendulum");
    let lin = linearize(&pendulum(), &vec_f(&inp["xeq"]), &vec_f(&inp["ueq"]), 0.0, None, 1e-6, false).unwrap();
    let e = fx_ss(&exp["sys"]);
    assert_mat_close(&lin.a, &e.a, RTOL, ATOL, "A");
    assert_mat_close(&lin.b, &e.b, RTOL, ATOL, "B");
    assert_mat_close(&lin.c, &e.c, RTOL, ATOL, "C");
    assert_mat_close(&lin.d, &e.d, RTOL, ATOL, "D");
}

#[test]
fn fixture_input_output_response_linear() {
    let fx = fixture("nlsys");
    let (inp, exp) = case(&fx, "input_output_response_linear");
    let sys = fx_ss(&inp["sys"]);
    let t = vec_f(&inp["T"]);
    let r = input_output_response(&sys, &t, &[vec![1.0]], &[0.0, 0.0], &Default::default()).unwrap();
    // default rtol 1e-3 / atol 1e-6 integration on both sides
    assert_vec_close(&r.outputs[0], &vec_f(&exp["y"]), 1e-9, 1e-11, "y");
}

#[test]
fn test_nlsys_basic() {
    let mut p = Params::new();
    p.insert("l".into(), 1.0);
    let kincar = nlsys(
        Some(sysfn(|_t, x, u, p| {
            vec![x[2].cos() * u[0], x[2].sin() * u[0], u[1].tan() * u[0] / p["l"]]
        })),
        Some(sysfn(|_t, x, _u, _p| x[0..2].to_vec())),
        p.clone(),
        &IoOptions {
            states: Some(SignalSpec::from(["x", "y", "theta"])),
            inputs: Some(SignalSpec::from(["U[0]", "U[1]"])),
            outputs: Some(SignalSpec::Count(2)),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(kincar.input_labels(), ["U[0]", "U[1]"]);
    assert_eq!(kincar.output_labels(), ["y[0]", "y[1]"]);
    assert_eq!(kincar.state_labels(), ["x", "y", "theta"]);
    assert_eq!(kincar.params, p);
    let dx = kincar.dynamics(0.0, &[0.0, 0.0, 0.0], &[1.0, 0.0], None).unwrap();
    assert_eq!(dx, vec![1.0, 0.0, 0.0]);
}

#[test]
fn test_nlsys_errors() {
    assert!(nlsys(None, None, Params::new(), &IoOptions { states: Some(SignalSpec::Count(2)), ..Default::default() }).is_err());
    let s = nlsys(None, Some(sysfn(|_t, _x, u, _p| vec![2.0 * u[0]])), Params::new(), &IoOptions {
        inputs: Some(SignalSpec::Count(1)),
        outputs: Some(SignalSpec::Count(1)),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(s.call(&[3.0], None).unwrap(), vec![6.0]);
    assert!(pendulum().call(&[1.0], None).is_err());
}

#[test]
fn test_ss2io_conversion() {
    let sys = ss(mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(), mat(&[&[0.0], &[1.0]]).unwrap(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::named("G")).unwrap();
    let nl = nlsys_from_ss(&sys, &IoOptions::default()).unwrap();
    assert_eq!(nl.state_labels(), sys.state_labels());
    let lin = nl.linearize(&[0.0, 0.0], &[0.0], 0.0, None).unwrap();
    assert_mat_close(&lin.a, &sys.a, 1e-6, 1e-6, "A");
    assert!(nlsys_from_ss(&sys, &IoOptions { states: Some(SignalSpec::Count(3)), ..Default::default() }).is_err());
}

fn first_order(a_key: f64) -> StateSpace {
    ss(mat(&[&[a_key]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap()
}

#[test]
fn test_interconnect_implicit_feedback() {
    let p = first_order(-1.0).with_name("P").unwrap().with_inputs("u").unwrap().with_outputs("y").unwrap();
    let c = StateSpace::static_gain(mat(&[&[3.0]]).unwrap(), None).unwrap().with_name("C").unwrap().with_inputs("e").unwrap().with_outputs("u").unwrap();
    let sum = summing_junction(SignalSpec::from(["r", "-y"]), Some("e"), None, None, Some("sum")).unwrap();
    let ic = interconnect(
        vec![Arc::new(c), Arc::new(p), Arc::new(sum)],
        &InterconnectOptions {
            inplist: Some(vec!["r".into()]),
            outlist: Some(vec!["y".into()]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(ic.warnings.is_empty(), "{:?}", ic.warnings);
    let lin = ic.linearize_at(&[0.0], &[0.0], 0.0, None, 1e-6).unwrap();
    // closed loop xdot = -x + 3 (r - x) = -4x + 3r
    assert_close(lin.a[(0, 0)], -4.0, 1e-6, 1e-6, "A");
    assert_close(lin.b[(0, 0)], 3.0, 1e-6, 1e-6, "B");
    let licsys = ic.to_linear_ic().unwrap().unwrap();
    assert_close(licsys.ss.a[(0, 0)], -4.0, RTOL, ATOL, "LIC A");
    // python names the signals generically when only inplist/outlist are given
    assert_eq!(ic.input_labels(), ["u[0]"]);
    assert_eq!(ic.output_labels(), ["y[0]"]);

    // explicit connections give the same system
    let p = first_order(-1.0).with_name("P").unwrap();
    let c = StateSpace::static_gain(mat(&[&[3.0]]).unwrap(), None).unwrap().with_name("C").unwrap();
    let ic2 = interconnect(
        vec![Arc::new(c), Arc::new(p)],
        &InterconnectOptions {
            connections: Connections::Explicit(vec![
                vec!["P.u".into(), "C.y".into()],
                vec!["C.u".into(), "-P.y".into()],
            ]),
            inplist: Some(vec!["C.u".into()]),
            outlist: Some(vec!["P.y".into()]),
            ..Default::default()
        },
    )
    .unwrap();
    let lin2 = ic2.to_linear_ic().unwrap().unwrap();
    assert_close(lin2.ss.a[(0, 0)], -4.0, RTOL, ATOL, "explicit A");

    // signal not found
    let p = first_order(-1.0).with_name("P").unwrap();
    let err = interconnect(vec![Arc::new(p)], &InterconnectOptions { inplist: Some(vec!["x".into()]), ..Default::default() });
    assert!(matches!(err, Err(control_rs::Error::Value(m)) if m.contains("could not find")));
}

#[test]
fn test_interconnect_params() {
    let mut p1 = Params::new();
    p1.insert("a".into(), 2.0);
    p1.insert("c".into(), 2.0);
    let sys1: DynSys = Arc::new(
        nlsys(Some(sysfn(|_t, x, u, p| vec![p["a"] * x[0] + u[0]])), None, p1, &IoOptions {
            states: Some(SignalSpec::Count(1)),
            inputs: Some("u".into()),
            outputs: Some("y".into()),
            ..Default::default()
        })
        .unwrap(),
    );
    let mut p2 = Params::new();
    p2.insert("a".into(), 4.0);
    p2.insert("b".into(), 3.0);
    let sys2: DynSys = Arc::new(
        nlsys(None, Some(sysfn(|_t, _x, u, _p| vec![u[0]])), p2, &IoOptions {
            inputs: Some("r".into()),
            outputs: Some("u".into()),
            ..Default::default()
        })
        .unwrap(),
    );
    let io = IoOptions { inputs: Some("r".into()), outputs: Some("y".into()), ..Default::default() };
    let opts = InterconnectOptions { io: io.clone(), ..Default::default() };
    let sys = interconnect(vec![sys1.clone(), sys2.clone()], &opts).unwrap();
    let expect: Params = [("a", 4.0), ("b", 3.0), ("c", 2.0)].iter().map(|(k, v)| (k.to_string(), *v)).collect();
    assert_eq!(sys.params, expect);
    assert_eq!(sys.nl_dynamics(0.0, &[1.0], &[0.0], None).unwrap()[0], 4.0);

    let opts = InterconnectOptions { io: io.clone(), params: Some([("b".to_string(), 1.0)].into()), ..Default::default() };
    let sys = interconnect(vec![sys1.clone(), sys2.clone()], &opts).unwrap();
    assert_eq!(sys.nl_dynamics(0.0, &[1.0], &[0.0], None).unwrap()[0], 2.0);
    let a5: Params = [("a".to_string(), 5.0)].into();
    assert_eq!(sys.nl_dynamics(0.0, &[1.0], &[0.0], Some(&a5)).unwrap()[0], 5.0);

    let opts = InterconnectOptions { io, params: Some([("a".to_string(), 1.0)].into()), ..Default::default() };
    let sys = interconnect(vec![sys1, sys2], &opts).unwrap();
    let poles = sys.linearize_at(&[0.0], &[0.0], 0.0, None, 1e-6).unwrap().poles().unwrap();
    assert_close(poles[0].re, 1.0, 1e-6, 1e-6, "unstable pole");
    let am1: Params = [("a".to_string(), -1.0)].into();
    let poles = sys.linearize_at(&[0.0], &[0.0], 0.0, Some(&am1), 1e-6).unwrap().poles().unwrap();
    assert_close(poles[0].re, -1.0, 1e-6, 1e-6, "stable pole");
    let t = linalg::linspace(0.0, 10.0, 50);
    let r = input_output_response(&sys, &t, &[vec![0.0]], &[1.0], &IoResponseOptions { params: Some(am1), ..Default::default() }).unwrap();
    assert!(r.states[0][49] < 2.0 * (-10f64).exp());
}

#[test]
fn test_parallel_and_series_ops() {
    let s1: DynSys = Arc::new(first_order(-1.0).with_name("S1").unwrap());
    let s2: DynSys = Arc::new(first_order(-2.0).with_name("S2").unwrap());
    let par = ops::parallel(s1.clone(), s2.clone(), 1.0).unwrap();
    let y = par.nl_output(0.0, &[1.0, 2.0], &[0.0], None).unwrap();
    assert_eq!(y, vec![3.0]);
    let sub = ops::parallel(s1.clone(), s2.clone(), -1.0).unwrap();
    assert_eq!(sub.nl_output(0.0, &[1.0, 2.0], &[0.0], None).unwrap(), vec![-1.0]);
    let ser = ops::series(s1.clone(), s2.clone()).unwrap();
    // x2dot = -2 x2 + y1
    assert_eq!(ser.nl_dynamics(0.0, &[1.0, 0.0], &[0.0], None).unwrap(), vec![-1.0, 1.0]);
    let neg = ops::negate(s1.clone()).unwrap();
    assert_eq!(neg.nl_output(0.0, &[1.0], &[0.0], None).unwrap(), vec![-1.0]);
    let fb = ops::feedback(s1.clone(), s2, -1.0, None).unwrap();
    assert_eq!(fb.nl_dynamics(0.0, &[0.0, 1.0], &[0.0], None).unwrap(), vec![-1.0, -2.0]);

    // parallel interconnect via lists (issue #1015)
    let ic = interconnect(
        vec![s1.clone(), Arc::new(first_order(-2.0).with_name("S2").unwrap())],
        &InterconnectOptions {
            inplist: Some(vec![SpecList::Many(vec!["S1.u[0]".into(), "S2.u[0]".into()])]),
            outlist: Some(vec![SpecList::Many(vec!["S1.y[0]".into(), "S2.y[0]".into()])]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(ic.nl_output(0.0, &[1.0, 2.0], &[0.0], None).unwrap(), vec![3.0]);
}

#[test]
fn test_algebraic_loop() {
    let k = |n: &str| -> DynSys {
        Arc::new(StateSpace::static_gain(mat(&[&[1.0]]).unwrap(), None).unwrap().with_name(n).unwrap())
    };
    let fb = ops::feedback(k("a"), k("b"), 1.0, None).unwrap();
    assert!(fb.nl_output(0.0, &[], &[1.0], None).is_err());
}

#[test]
fn test_discrete_response_and_eqpt() {
    let sys = ss(mat(&[&[0.5]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::dt(Timebase::Discrete(1.0))).unwrap();
    let t = [0.0, 1.0, 2.0, 3.0];
    let r = input_output_response(&sys, &t, &[vec![1.0]], &[0.0], &Default::default()).unwrap();
    assert_eq!(r.outputs[0], vec![0.0, 1.0, 1.5, 1.75]);
    // discrete equilibrium with output target y = 2  ->  x = 2, u = 1
    let op = find_operating_point(&sys, &[0.0], Some(&[0.0]), &FindOperatingPointOptions { outputs: Some(vec![2.0]), ..Default::default() }).unwrap();
    assert_close(op.states.unwrap()[0], 2.0, 1e-9, 1e-9, "x");
    assert_close(op.inputs.unwrap()[0], 1.0, 1e-9, 1e-9, "u");
}

#[test]
fn test_find_operating_point_indices() {
    // pendulum with fixed state angle and free input: x = [0.3, 0], solve for u
    let op = find_operating_point(
        &pendulum(),
        &[0.3, 0.0],
        Some(&[0.0]),
        &FindOperatingPointOptions { state_indices: Some(vec![0, 1]), ..Default::default() },
    )
    .unwrap();
    assert!(op.result.success);
    assert_close(op.inputs.unwrap()[0], 0.3f64.sin(), 1e-9, 1e-9, "u");
}

#[test]
fn test_connection_table() {
    let p = first_order(-1.0).with_name("P").unwrap().with_inputs("u").unwrap().with_outputs("y").unwrap();
    let c = StateSpace::static_gain(mat(&[&[3.0]]).unwrap(), None).unwrap().with_name("C").unwrap().with_inputs("e").unwrap().with_outputs("u").unwrap();
    let sum = summing_junction(SignalSpec::from(["r", "-y"]), Some("e"), None, None, Some("sum")).unwrap();
    let mut ic = interconnect(
        vec![Arc::new(c), Arc::new(p), Arc::new(sum)],
        &InterconnectOptions { inplist: Some(vec!["r".into()]), outlist: Some(vec!["y".into()]), ..Default::default() },
    )
    .unwrap();
    let tab = connection_table(&mut ic, true, 32);
    assert!(tab.starts_with("signal    | source"));
    assert!(tab.contains("y         | P"));
    assert!(tab.contains("| sum"));
    let _ = Mat::<f64>::zeros(0, 0);
}

/// nlsys_test.py / timeresp: input_output_response returns TimeResponseData in python.
#[test]
fn test_input_output_response_time_response_data() {
    let t: Vec<f64> = (0..11).map(|k| k as f64 * 0.1).collect();
    let r = input_output_response(&pendulum(), &t, &[vec![0.5]], &[0.1, 0.0], &IoResponseOptions::default()).unwrap();
    let d = control_rs::timeresp::TimeResponseData::try_from(r.clone()).unwrap();
    assert_eq!(d.time(), &t[..]);
    assert_eq!(d.y.shape, vec![2, 11]);
    assert_eq!(d.x.as_ref().unwrap().shape, vec![2, 11]);
    assert_eq!(d.u.as_ref().unwrap().shape, vec![1, 11]);
    assert_eq!(d.y.get(&[1, 5]).unwrap(), r.outputs[1][5]);
    assert_eq!(d.x.as_ref().unwrap().get(&[0, 10]).unwrap(), r.states[0][10]);
    assert_eq!(d.ninputs, 1);
    assert_eq!(d.nstates, 2);
    assert!(d.success);
}

/// nlsys_test.py::test_nlsys_params_str
#[test]
fn test_nlsys_params_str() {
    let cases: [(&[&str], &str); 3] = [
        (&[], "States (1): ['x[0]']\n\n"),
        (&["a"], "States (1): ['x[0]']\nParameters: ['a']\n\n"),
        (&["a", "b"], "States (1): ['x[0]']\nParameters: ['a', 'b']\n\n"),
    ];
    for (keys, expected) in cases {
        let p: Params = keys.iter().map(|k| (k.to_string(), 1.0)).collect();
        let s = nlsys(Some(sysfn(|_t, x, _u, _p| vec![-x[0]])), None, p, &IoOptions {
            inputs: Some(SignalSpec::Count(1)),
            outputs: Some(SignalSpec::Count(1)),
            states: Some(SignalSpec::Count(1)),
            ..Default::default()
        })
        .unwrap();
        let out = s.to_str();
        assert!(out.contains(expected), "{out:?}");
    }
}

/// nlsys_test.py::test_nlsys_empty_io
#[test]
fn test_nlsys_empty_io() {
    let sys = nlsys(Some(sysfn(|_t, x, _u, _p| x.iter().map(|v| -v).collect())), Some(sysfn(|_t, x, _u, _p| x[0..2].to_vec())), Params::new(), &IoOptions {
        name: Some("no inputs".into()),
        states: Some(SignalSpec::Count(3)),
        inputs: Some(SignalSpec::Count(0)),
        outputs: Some(SignalSpec::Count(2)),
        ..Default::default()
    })
    .unwrap();
    let p = sys.linearize(&[0.0; 3], &[], 0.0, None).unwrap();
    assert_eq!((p.a.shape(), p.b.shape(), p.c.shape(), p.d.shape()), ((3, 3), (3, 0), (2, 3), (2, 0)));
    let x = [1.0, 2.0, 3.0];
    assert_eq!(sys.dynamics(0.0, &x, &[], None).unwrap(), vec![-1.0, -2.0, -3.0]);
    assert_eq!(sys.output(0.0, &x, &[], None).unwrap(), vec![1.0, 2.0]);
    let t = linalg::linspace(0.0, 1.0, 50);
    let r = input_output_response(&sys, &t, &[], &x, &Default::default()).unwrap();
    for (xi, x0) in r.states.iter().zip(x) {
        // python: atol=rtol=1e-3 (default integrator tolerances)
        assert_close(xi[49], x0 * (-1f64).exp(), 1e-3, 1e-3, "x(1)");
    }

    let sys = nlsys(Some(sysfn(|_t, x, u, _p| x.iter().map(|v| -v + u[0]).collect())), None, Params::new(), &IoOptions {
        name: Some("no outputs".into()),
        states: Some(SignalSpec::Count(3)),
        inputs: Some(SignalSpec::Count(1)),
        outputs: Some(SignalSpec::Count(0)),
        ..Default::default()
    })
    .unwrap();
    let p = sys.linearize(&[0.0; 3], &[0.0], 0.0, None).unwrap();
    assert_eq!((p.a.shape(), p.b.shape(), p.c.shape(), p.d.shape()), ((3, 3), (3, 1), (0, 3), (0, 1)));
}
