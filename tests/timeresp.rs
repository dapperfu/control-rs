//! Tests for `control_rs::timeresp` (port of control/tests/timeresp_test.py
//! plus golden fixtures from tests/fixtures/timeresp.json).

mod common;

use common::*;
use control_rs::statesp::StateSpace;
use control_rs::timeresp::*;
use control_rs::{Error, IoOptions, System, linalg::linspace, tf_siso};

fn tfs(n: &[f64], d: &[f64]) -> control_rs::Result<control_rs::TransferFunction> {
    tf_siso(n, d, &IoOptions::default())
}

fn sys_of(v: &serde_json::Value) -> System {
    if v.get("A").is_some() { System::Ss(fx_ss(v)) } else { System::Tf(fx_tf(v)) }
}

fn ss(a: &[&[f64]], b: &[&[f64]], c: &[&[f64]], d: &[&[f64]], dt: f64) -> System {
    let m = |r: &[&[f64]]| control_rs::linalg::mat(r).unwrap();
    let mut s = StateSpace::new(m(a), m(b), m(c), m(d)).unwrap();
    if dt != 0.0 {
        s = StateSpace::new_dt(s.a.clone(), s.b.clone(), s.c.clone(), s.d.clone(), control_rs::Timebase::Discrete(dt)).unwrap();
    }
    System::Ss(s)
}

// ---------------------------------------------------------------- fixtures

#[test]
fn fixture_forced_response() {
    let fx = fixture("timeresp");
    for name in ["forced_response_ss", "forced_response_discrete"] {
        let (inp, exp) = case(&fx, name);
        let sys = sys_of(&inp["sys"]);
        let t = vec_f(&inp["T"]);
        let mut o = ForcedResponseOptions { inputs: vec_f(&inp["U"]).into(), ..Default::default() };
        if let Some(x0) = inp.get("X0") {
            o.initial_state = vec_f(x0).into();
        }
        let r = forced_response(&sys, Some(&t), &o).unwrap();
        assert_vec_close(&r.outputs().unwrap().to_vec1().unwrap(), &vec_f(&exp["y"]), 1e-9, 1e-12, name);
        let x = r.states().unwrap().unwrap().to_vec2().unwrap();
        for (i, row) in exp["x"].as_array().unwrap().iter().enumerate() {
            assert_vec_close(&x[i], &vec_f(row), 1e-9, 1e-12, name);
        }
    }
}

#[test]
fn fixture_step_impulse_initial() {
    let fx = fixture("timeresp");
    for name in ["step_response_ss", "step_response_tf", "step_response_discrete", "impulse_response_ss", "impulse_response_tf", "initial_response_ss"] {
        let (inp, exp) = case(&fx, name);
        let sys = sys_of(&inp["sys"]);
        let t = vec_f(&inp["T"]);
        let mut o = StepResponseOptions::default();
        if let Some(x0) = inp.get("X0") {
            o.initial_state = vec_f(x0).into();
        }
        let r = if name.starts_with("step") {
            step_response(&sys, Some(&t), &o)
        } else if name.starts_with("impulse") {
            impulse_response(&sys, Some(&t), &o)
        } else {
            initial_response(&sys, Some(&t), &o)
        }
        .unwrap();
        assert_vec_close(&r.outputs().unwrap().to_vec1().unwrap(), &vec_f(&exp["y"]), 1e-9, 1e-12, name);
        if let Some(te) = exp.get("t") {
            assert_vec_close(r.time(), &vec_f(te), 1e-12, 1e-14, name);
        }
    }
}

#[test]
fn fixture_auto_time_vector() {
    let fx = fixture("timeresp");
    for name in ["step_response_auto_time_tf", "step_response_auto_time_unstable"] {
        let (inp, exp) = case(&fx, name);
        let r = step_response(&sys_of(&inp["sys"]), None, &Default::default()).unwrap();
        assert_vec_close(r.time(), &vec_f(&exp["t"]), 1e-9, 1e-12, name);
        if let Some(y) = exp.get("y") {
            assert_vec_close(&r.outputs().unwrap().to_vec1().unwrap(), &vec_f(y), 1e-9, 1e-12, name);
        }
    }
}

#[test]
fn fixture_step_info() {
    let fx = fixture("timeresp");
    let keys = ["RiseTime", "SettlingTime", "SettlingMin", "SettlingMax", "Overshoot", "Undershoot", "Peak", "PeakTime", "SteadyStateValue"];
    for name in ["step_info_tf_siso", "step_info_tf_2nd", "step_info_tf_nonmin", "step_info_data"] {
        let (inp, exp) = case(&fx, name);
        let info = if name == "step_info_data" {
            step_info_siso_data(&vec_f(&inp["y"]), &vec_f(&inp["T"]), &Default::default()).unwrap()
        } else {
            *step_info(&sys_of(&inp["sys"]), None, &Default::default()).unwrap().siso().unwrap()
        };
        for k in keys {
            assert_close(info.get(k).unwrap(), num(&exp[k]), 1e-9, 1e-12, &format!("{name}.{k}"));
        }
    }
}

// ---------------------------------------------------------------- ported tests

#[test]
fn test_step_response_mimo() {
    let s = ss(&[&[-1.0, 1.0], &[0.0, -2.0]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[0.0, 0.0], &[0.0, 0.0]], 0.0);
    let t = linspace(0.0, 1.0, 5);
    let r = step_response(&s, Some(&t), &Default::default()).unwrap();
    assert_eq!(r.y.shape, vec![2, 2, 5]);
    assert_eq!(r.outputs().unwrap().shape, vec![2, 2, 5]);
    assert_close(r.y.get(&[0, 1, 4]).unwrap(), 0.19978820044686404, 1e-9, 1e-12, "y01");
    assert_close(r.y.get(&[1, 1, 4]).unwrap(), 0.4323323583816937, 1e-9, 1e-12, "y11");
    // single input/output selection is SISO
    let r = step_response(&s, Some(&t), &StepResponseOptions { input_indices: Some(1), output_indices: Some(0), ..Default::default() }).unwrap();
    assert!(r.issiso);
    assert_eq!(r.outputs().unwrap().shape, vec![5]);
}

#[test]
fn test_step_info_values() {
    let g = System::Tf(tfs(&[1.0, 0.5], &[1.0, 1.4, 1.0]).unwrap());
    let i = *step_info(&g, None, &Default::default()).unwrap().siso().unwrap();
    assert_close(i.RiseTime, 0.5980740501283236, 1e-9, 1e-12, "RiseTime");
    assert_close(i.SettlingTime, 4.784592401026588, 1e-9, 1e-12, "SettlingTime");
    assert_close(i.Overshoot, 41.558278873822864, 1e-9, 1e-12, "Overshoot");
    assert_close(i.PeakTime, 1.7942221503849705, 1e-9, 1e-12, "PeakTime");
    assert_close(i.SteadyStateValue, 0.5, 1e-12, 1e-12, "ss");
}

#[test]
fn test_step_info_mimo() {
    let s = ss(&[&[-1.0, 1.0], &[0.0, -2.0]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[0.0, 0.0], &[0.0, 0.0]], 0.0);
    let m = step_info(&s, None, &Default::default()).unwrap();
    let i = m.at(1, 1).unwrap();
    assert_close(i.RiseTime, 1.0942978659773681, 1e-9, 1e-12, "RiseTime");
    assert_close(i.SettlingTime, 1.9834148820839796, 1e-9, 1e-12, "SettlingTime");
    assert_close(i.Peak, 0.4999995, 1e-6, 1e-9, "Peak");
}

#[test]
fn test_discrete_time_impulse() {
    let d = ss(&[&[(-0.5f64).exp()]], &[&[1.0 - (-0.5f64).exp()]], &[&[1.0]], &[&[0.0]], 0.5);
    let t: Vec<f64> = (0..6).map(|k| k as f64 * 0.5).collect();
    let r = impulse_response(&d, Some(&t), &Default::default()).unwrap();
    let exp = [0.0, 0.78693868, 0.47730244, 0.28949856, 0.17558975, 0.10650057];
    assert_vec_close(&r.outputs().unwrap().to_vec1().unwrap(), &exp, 1e-7, 1e-8, "impulse");
}

#[test]
fn test_ideal_tfinal_and_dt() {
    let (tf_, dt) = ideal_tfinal_and_dt(&System::Tf(tfs(&[1.0], &[1.0, 1001.0, 1000.0]).unwrap()), true).unwrap();
    assert_close(tf_, 6.907755278982137, 1e-9, 0.0, "tfinal");
    assert_close(dt, 0.13815510557964272, 1e-9, 0.0, "dt");
    let (tf_, dt) = ideal_tfinal_and_dt(&System::Tf(tfs(&[1.0], &[1.0, 0.0, 1.0]).unwrap()), true).unwrap();
    assert_close(tf_, 31.41592653589793, 1e-9, 0.0, "tfinal osc");
    assert_close(dt, 0.25132741228718347, 1e-9, 0.0, "dt osc");
    let d = ss(&[&[(-0.5f64).exp()]], &[&[1.0]], &[&[1.0]], &[&[0.0]], 0.5);
    let (tf_, dt) = ideal_tfinal_and_dt(&d, true).unwrap();
    assert_eq!((tf_, dt), (25.0, 0.5));
}

#[test]
fn test_default_timevector_double_pole() {
    let r = step_response(&System::Tf(tfs(&[1.0], &[1.0, 2.0, 1.0]).unwrap()), None, &Default::default()).unwrap();
    assert_eq!(r.t.len(), 100);
    assert_close(*r.t.last().unwrap(), 6.907755278982137, 1e-9, 0.0, "tfinal");
}

#[test]
fn test_forced_response_return_x_and_legacy_tuple() {
    let s = ss(&[&[-1.0]], &[&[1.0]], &[&[1.0]], &[&[0.0]], 0.0);
    let t = linspace(0.0, 2.0, 5);
    let r = forced_response(&s, Some(&t), &ForcedResponseOptions { inputs: vec![1.0; 5].into(), return_states: Some(true), ..Default::default() }).unwrap();
    let exp = [0.0, 0.39346934, 0.63212056, 0.77686984, 0.86466472];
    let (tt, y, x) = r.as_tuple().unwrap();
    assert_eq!(tt, t);
    assert_vec_close(&y.data, &exp, 1e-7, 1e-8, "y");
    assert_vec_close(&x.unwrap().data, &exp, 1e-7, 1e-8, "x");
    assert_eq!(r.len(), 3);
}

#[test]
fn test_forced_response_discrete_no_t_and_interpolate() {
    let d = ss(&[&[(-0.5f64).exp()]], &[&[1.0 - (-0.5f64).exp()]], &[&[1.0]], &[&[0.0]], 0.5);
    let r = forced_response(&d, None, &ForcedResponseOptions { inputs: vec![1.0; 4].into(), ..Default::default() }).unwrap();
    assert_vec_close(&r.t, &[0.0, 0.5, 1.0, 1.5], 1e-12, 1e-14, "t");
    let t = [0.0, 1.0, 2.0];
    let r = forced_response(&d, Some(&t), &ForcedResponseOptions { inputs: vec![1.0; 3].into(), interpolate: true, ..Default::default() }).unwrap();
    assert_vec_close(&r.t, &[0.0, 0.5, 1.0, 1.5, 2.0], 1e-12, 1e-14, "t interp");
    assert_vec_close(&r.outputs().unwrap().data, &[0.0, 0.39346934, 0.63212056, 0.77686984, 0.86466472], 1e-7, 1e-8, "y interp");
}

#[test]
fn test_forced_response_invalid() {
    let s = ss(&[&[-1.0]], &[&[1.0]], &[&[1.0]], &[&[0.0]], 0.0);
    // continuous time needs T
    assert!(matches!(forced_response(&s, None, &Default::default()), Err(Error::Value(_))));
    // wrong X0 shape
    let t = linspace(0.0, 1.0, 3);
    let e = forced_response(&s, Some(&t), &ForcedResponseOptions { initial_state: vec![1.0, 2.0].into(), ..Default::default() });
    assert!(matches!(e, Err(Error::Value(m)) if m.starts_with("Parameter `X0`: Wrong shape")));
    // unequally spaced
    let e = forced_response(&s, Some(&[0.0, 1.0, 3.0]), &Default::default());
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("equally spaced")));
    // discrete: T and U both missing
    let d = ss(&[&[0.5]], &[&[1.0]], &[&[1.0]], &[&[0.0]], 0.1);
    assert!(matches!(forced_response(&d, None, &Default::default()), Err(Error::Value(_))));
    // discrete: time step not multiple of dt
    let e = forced_response(&d, Some(&[0.0, 0.15, 0.3]), &Default::default());
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("multiples")));
}

#[test]
fn test_squeeze_and_transpose() {
    let s = ss(&[&[-1.0, 0.0], &[0.0, -2.0]], &[&[1.0], &[1.0]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[0.0], &[0.0]], 0.0);
    let t = linspace(0.0, 1.0, 4);
    // SIMO forced response: outputs 2-D
    let r = forced_response(&s, Some(&t), &Default::default()).unwrap();
    assert_eq!(r.outputs().unwrap().shape, vec![2, 4]);
    // step response: (2, 1, 4) unless squeezed
    let r = step_response(&s, Some(&t), &Default::default()).unwrap();
    assert_eq!(r.outputs().unwrap().shape, vec![2, 1, 4]);
    let r = step_response(&s, Some(&t), &StepResponseOptions { squeeze: Some(true), ..Default::default() }).unwrap();
    assert_eq!(r.outputs().unwrap().shape, vec![2, 4]);
    let r = step_response(&s, Some(&t), &StepResponseOptions { transpose: true, ..Default::default() }).unwrap();
    assert_eq!(r.outputs().unwrap().shape, vec![4, 2, 1]);
    // SISO with squeeze=False keeps dims
    let g = System::Tf(tfs(&[1.0], &[1.0, 1.0]).unwrap());
    let r = step_response(&g, Some(&t), &StepResponseOptions { squeeze: Some(false), ..Default::default() }).unwrap();
    assert_eq!(r.outputs().unwrap().shape, vec![1, 1, 4]);
}

#[test]
fn test_time_response_data_errors() {
    let t = vec![0.0, 1.0, 2.0];
    assert!(TimeResponseData::new(t.clone(), NdArray::from_1d(vec![1.0, 2.0]), Default::default()).is_err());
    let r = TimeResponseData::new(t.clone(), NdArray::from_1d(vec![1.0, 2.0, 3.0]), TimeResponseDataOptions { inputs: Some(NdArray::from_1d(vec![0.0; 3])), ..Default::default() }).unwrap();
    assert!(r.issiso);
    assert!(TimeResponseData::new(t.clone(), NdArray::from_1d(vec![1.0; 3]), Default::default()).is_err(), "can't determine SISO");
    let e = TimeResponseData::new(
        t,
        NdArray::from_1d(vec![1.0; 3]),
        TimeResponseDataOptions { issiso: Some(true), output_labels: Some(vec!["a".into(), "b".into()]), ..Default::default() },
    );
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("wrong length")));
}

#[test]
fn test_signal_labels_and_pandas() {
    let s = ss(&[&[-1.0]], &[&[1.0]], &[&[1.0]], &[&[0.0]], 0.0);
    let t = linspace(0.0, 1.0, 3);
    let r = forced_response(&s, Some(&t), &ForcedResponseOptions { inputs: 1.0.into(), ..Default::default() }).unwrap();
    let r2 = r.with_options(None, Some(Some(false)), None, None, Some(vec!["y0".into()]), None).unwrap();
    let y = r2.outputs().unwrap();
    assert_eq!(y.by_name("y0").unwrap().data.len(), 3);
    let cols = r.to_pandas();
    let names: Vec<&str> = cols.iter().map(|c| c.0.as_str()).collect();
    assert_eq!(names, vec!["time", "u[0]", "y[0]", "x[0]"]);
}

#[test]
fn test_list_responses() {
    let a = System::Tf(tfs(&[1.0], &[1.0, 1.0]).unwrap());
    let b = System::Tf(tfs(&[1.0], &[1.0, 2.0, 1.0]).unwrap());
    let l = step_response_list(&[a, b], None, &Default::default()).unwrap();
    assert_eq!(l.len(), 2);
    assert_eq!(l[0].t, l[1].t);
}

#[test]
fn test_ideal_tfinal_and_dt_complex_modes() {
    let a = System::Tf(tfs(&[1.0, 2.0], &[1.0, 0.2, 4.0, 0.5, 3.0]).unwrap());
    let (t, d) = ideal_tfinal_and_dt(&a, true).unwrap();
    assert_close(t, 280.5126929394002, 1e-9, 0.0, "tfinal");
    assert_close(d, 0.14537454004080602, 1e-9, 0.0, "dt");
    let b = ss(&[&[-0.1, 5.0, 0.0], &[-5.0, -0.1, 1.0], &[0.0, 0.0, -3.0]], &[&[1.0], &[0.0], &[1.0]], &[&[1.0, 0.0, 1.0]], &[&[0.0]], 0.0);
    let (t, d) = ideal_tfinal_and_dt(&b, true).unwrap();
    assert_close(t, 69.07755278982137, 1e-9, 0.0, "tfinal");
    assert_close(d, 0.04605170185988091, 1e-9, 0.0, "dt");
    let c = System::Tf(tfs(&[1.0], &[1.0, 0.0, 0.0]).unwrap());
    assert_eq!(ideal_tfinal_and_dt(&c, true).unwrap(), (25.0, 0.5));
}

fn tfd(n: &[f64], d: &[f64], dt: control_rs::Timebase) -> System {
    System::Tf(tf_siso(n, d, &IoOptions { dt: Some(dt), ..Default::default() }).unwrap())
}

#[test]
fn test_step_nostates() {
    for dt in [control_rs::Timebase::Continuous, control_rs::Timebase::Discrete(1.0)] {
        let r = step_response(&tfd(&[1.0], &[1.0], dt), None, &Default::default()).unwrap();
        let y = r.outputs().unwrap().to_vec1().unwrap();
        assert_vec_close(&y, &vec![1.0; r.t.len()], 1e-9, 1e-12, "constant step");
    }
}

#[test]
fn test_step_info_invalid() {
    let e = step_info_siso_data(&[1.0; 15], &linspace(0.0, 1.0, 20), &Default::default());
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("matching time vector")));
}

#[test]
#[allow(clippy::type_complexity)]
fn test_lsim_double_integrator() {
    let s = ss(&[&[0.0, 1.0], &[0.0, 0.0]], &[&[0.0], &[1.0]], &[&[1.0, 0.0]], &[&[0.0]], 0.0);
    let t = linspace(0.0, 1.0, 10);
    let cases: [(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>); 3] = [
        (vec![0.0; 10], vec![2.0, 3.0], t.iter().map(|v| 2.0 + 3.0 * v).collect(), vec![3.0; 10]),
        (vec![1.0; 10], vec![0.0, 0.0], t.iter().map(|v| 0.5 * v * v).collect(), t.clone()),
        (t.clone(), vec![0.0, 0.0], t.iter().map(|v| v.powi(3) / 6.0).collect(), t.iter().map(|v| v * v / 2.0).collect()),
    ];
    for (u, x0, x1, x2) in cases {
        let o = ForcedResponseOptions { inputs: u.into(), initial_state: x0.into(), return_states: Some(true), ..Default::default() };
        let r = forced_response(&s, Some(&t), &o).unwrap();
        let x = r.states().unwrap().unwrap().to_vec2().unwrap();
        // python compares to 6 decimals
        assert_vec_close(&x[0], &x1, 0.0, 1e-6, "x0");
        assert_vec_close(&x[1], &x2, 0.0, 1e-6, "x1");
        assert_vec_close(&r.outputs().unwrap().to_vec1().unwrap(), &x1, 0.0, 1e-6, "y");
    }
}

#[test]
fn test_auto_generated_time_vector_tfinal() {
    let c = System::Tf(tfs(&[1.0], &[1.0, 0.5]).unwrap());
    let d = match &c {
        System::Tf(t) => System::Tf(t.sample(0.1, control_rs::statesp::SampleMethod::Zoh, None, None, false).unwrap()),
        _ => unreachable!(),
    };
    let i = System::Tf(tfs(&[1.0], &[1.0, 0.5, 0.0]).unwrap());
    for (k, (sys, tfinal)) in [(c, 13.81551), (d, 25.0), (i, 25.0)].into_iter().enumerate() {
        let (it, idt) = ideal_tfinal_and_dt(&sys, true).unwrap();
        assert_close(it, tfinal, 1e-4, 0.0, &format!("ideal tfinal case {k}"));
        let t = default_time_vector(&sys, None, None, true).unwrap();
        assert_close(*t.last().unwrap(), tfinal, 0.0, 0.5 * idt, "T[-1]");
    }
}

#[test]
fn test_discrete_time_negative_one_settling() {
    let g = tfd(&[1.0, 3.0, 0.0], &[1.0, 3.0, 2.0], control_rs::Timebase::DiscreteUnspecified);
    let r = impulse_response(&g, None, &Default::default()).unwrap();
    assert_eq!(r.t.len(), 26);
    assert_vec_close(&r.outputs().unwrap().to_vec1().unwrap()[..4], &[1.0, 0.0, -2.0, 6.0], 1e-9, 1e-12, "y");
}

#[test]
fn test_auto_generated_time_vector_dt_cont1() {
    for (wn, zeta) in [(10.0, 0.0), (100.0, 0.0), (100.0, 0.1)] {
        let g = System::Tf(tfs(&[1.0], &[1.0, 2.0 * zeta * wn, wn * wn]).unwrap());
        let (_, dt) = ideal_tfinal_and_dt(&g, true).unwrap();
        // python checks 5 decimals against 0.25133/wn
        assert_close(dt, 0.25133 / wn, 0.0, 1.5e-5, "dt");
    }
}

#[test]
fn test_step_pole_cancellation() {
    let a = System::Tf(tfs(&[1.881e6], &[188.1, 1.881e6]).unwrap());
    let b = System::Tf(tfs(&[1.067e5, 5.791e4], &[10.67, 1.067e5, 5.791e4]).unwrap());
    let ia = *step_info(&a, None, &Default::default()).unwrap().siso().unwrap();
    let ib = *step_info(&b, None, &Default::default()).unwrap().siso().unwrap();
    let (_, dt) = ideal_tfinal_and_dt(&a, true).unwrap();
    for k in ["RiseTime", "SettlingTime", "PeakTime"] {
        assert_close(ia.get(k).unwrap(), ib.get(k).unwrap(), 0.0, dt, k);
    }
    for k in ["Overshoot", "Undershoot", "Peak", "SteadyStateValue"] {
        assert_close(ia.get(k).unwrap(), ib.get(k).unwrap(), 5e-3, 0.0, k);
    }
}

#[test]
fn test_discrete_time_impulse_input() {
    for (dt, tb) in [(1.0, control_rs::Timebase::DiscreteUnspecified), (0.5, control_rs::Timebase::Discrete(0.5))] {
        let s = match ss(&[&[0.5, 0.25], &[0.0, 0.5]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[0.0, 0.0], &[0.0, 0.0]], 0.0) {
            System::Ss(s) => System::Ss(s.with_dt(tb)),
            _ => unreachable!(),
        };
        let r = impulse_response(&s, Some(&[dt * 3.0]), &Default::default()).unwrap();
        let u = r.inputs().unwrap().unwrap();
        assert_eq!(u.shape, vec![2, 2, 4]);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..4 {
                    let e = if i == j && k == 0 { 1.0 / dt } else { 0.0 };
                    assert_eq!(u.get(&[i, j, k]).unwrap(), e);
                }
            }
        }
    }
}
