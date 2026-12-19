//! Port of python-control/control/tests/bdalg_test.py plus the
//! tests/fixtures/bdalg.json cases.
//! Requirements: SRS-BDALG-001..008.

mod common;

use common::*;
use control_rs::linalg::{Mat, mat};
use control_rs::*;

fn none() -> IoOptions {
    IoOptions::default()
}
fn ss_of(s: System) -> StateSpace {
    match s {
        System::Ss(s) => s,
        o => panic!("expected StateSpace, got {}", o.class_name()),
    }
}
fn tf_of(s: System) -> TransferFunction {
    match s {
        System::Tf(s) => s,
        o => panic!("expected TransferFunction, got {}", o.class_name()),
    }
}
fn m(rows: &[&[f64]]) -> Mat<f64> {
    mat(rows).unwrap()
}
fn ssys(a: &[&[f64]], b: &[&[f64]], c: &[&[f64]], d: &[&[f64]]) -> StateSpace {
    StateSpace::new_dt(m(a), m(b), m(c), m(d), Timebase::Continuous).unwrap()
}
fn tfs(n: &[f64], d: &[f64]) -> TransferFunction {
    TransferFunction::siso(n.to_vec(), d.to_vec(), Timebase::Continuous).unwrap()
}
fn sys1() -> TransferFunction {
    tfs(&[1., 2.], &[1., 2., 3.])
}
fn sys2() -> StateSpace {
    ssys(&[&[1., 4.], &[3., 2.]], &[&[1.], &[-4.]], &[&[1., 0.]], &[&[0.]])
}
fn sys3() -> StateSpace {
    ssys(&[&[-1.]], &[&[1.]], &[&[1.]], &[&[0.]])
}
fn close_ss(s: &StateSpace, a: &[&[f64]], b: &[&[f64]], c: &[&[f64]], d: &[&[f64]]) {
    assert_mat_close(&s.a, &m(a), 1e-6, 1e-6, "A");
    assert_mat_close(&s.b, &m(b), 1e-6, 1e-6, "B");
    assert_mat_close(&s.c, &m(c), 1e-6, 1e-6, "C");
    assert_mat_close(&s.d, &m(d), 1e-6, 1e-6, "D");
}

// ---------------------------------------------------------------- fixtures

fn fx_sys(v: &serde_json::Value) -> System {
    if v.get("A").is_some() {
        System::Ss(fx_ss(v))
    } else {
        System::Tf(fx_tf(v))
    }
}

#[test]
fn fixture_cases() {
    let f = fixture("bdalg");
    for (name, c) in f.as_object().unwrap() {
        let i = &c["inputs"];
        let e = &c["expected"];
        let r: System = match name.split('_').next().unwrap() {
            "series" => series(&[fx_sys(&i["a"]), fx_sys(&i["b"])], &none()).unwrap(),
            "parallel" => parallel(&[fx_sys(&i["a"]), fx_sys(&i["b"])], &none()).unwrap(),
            "append" => append(&[fx_sys(&i["a"]), fx_sys(&i["b"])], &none()).unwrap(),
            "negate" => negate(&fx_sys(&i["a"]), &none()).unwrap(),
            "feedback" => {
                let b: Block = match i.get("b") {
                    Some(b) => fx_sys(b).into(),
                    None => 1.0.into(),
                };
                let sign = i.get("sign").map(num).unwrap_or(-1.0);
                feedback(&fx_sys(&i["a"]).into(), &b, sign, &none()).unwrap()
            }
            "connect" => {
                let q: Vec<Vec<i64>> = i["Q"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|r| r.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect())
                    .collect();
                let iv: Vec<i64> = i["inputv"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
                let ov: Vec<i64> = i["outputv"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
                System::Ss(connect(&fx_ss(&i["sys"]), &q, &iv, &ov).unwrap())
            }
            "combine" => {
                let arr: Vec<Vec<Block>> = i["tf_array"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|r| r.as_array().unwrap().iter().map(|t| Block::from(fx_tf(t))).collect())
                    .collect();
                System::Tf(combine_tf(&arr, &none()).unwrap())
            }
            "split" => {
                let parts = split_tf(&fx_tf(&i["tf"])).unwrap();
                let ex = e["tf_array"].as_array().unwrap();
                for (pi, row) in parts.iter().enumerate() {
                    for (pj, t) in row.iter().enumerate() {
                        assert_tf_close(t, &fx_tf(&ex[pi][pj]), RTOL, ATOL, name);
                    }
                }
                continue;
            }
            _ => panic!("unknown case {name}"),
        };
        if let Some(es) = e.get("sys") {
            let (r, es) = (ss_of(r), fx_ss(es));
            assert_mat_close(&r.a, &es.a, RTOL, ATOL, name);
            assert_mat_close(&r.b, &es.b, RTOL, ATOL, name);
            assert_mat_close(&r.c, &es.c, RTOL, ATOL, name);
            assert_mat_close(&r.d, &es.d, RTOL, ATOL, name);
        } else {
            assert_tf_close(&tf_of(r), &fx_tf(&e["tf"]), RTOL, ATOL, name);
        }
    }
}

// ---------------------------------------------------------------- TestFeedback

#[test]
fn test_scalar_scalar() {
    let a1 = tf_of(feedback(&2.5.into(), &(-3.0).into(), -1.0, &none()).unwrap());
    let a2 = tf_of(feedback(&2.5.into(), &(-3.0).into(), 1.0, &none()).unwrap());
    assert_close(a1.num[0][0][0] / a1.den[0][0][0], -2.5 / 6.5, 1e-9, 1e-12, "neg");
    assert_close(a2.num[0][0][0] / a2.den[0][0][0], 2.5 / 8.5, 1e-9, 1e-12, "pos");
}

#[test]
fn test_scalar_ss() {
    let a1 = ss_of(feedback(&2.5.into(), &sys2().into(), -1.0, &none()).unwrap());
    let a2 = ss_of(feedback(&2.5.into(), &sys2().into(), 1.0, &none()).unwrap());
    close_ss(&a1, &[&[-1.5, 4.], &[13., 2.]], &[&[2.5], &[-10.]], &[&[-2.5, 0.]], &[&[2.5]]);
    close_ss(&a2, &[&[3.5, 4.], &[-7., 2.]], &[&[2.5], &[-10.]], &[&[2.5, 0.]], &[&[2.5]]);
}

#[test]
fn test_scalar_tf() {
    let a1 = tf_of(feedback(&2.5.into(), &sys1().into(), -1.0, &none()).unwrap());
    let a2 = tf_of(feedback(&2.5.into(), &sys1().into(), 1.0, &none()).unwrap());
    assert_tf_close(&a1, &tfs(&[2.5, 5., 7.5], &[1., 4.5, 8.]), 1e-9, 1e-9, "neg");
    assert_tf_close(&a2, &tfs(&[2.5, 5., 7.5], &[1., -0.5, -2.]), 1e-9, 1e-9, "pos");
}

#[test]
fn test_ss_scalar() {
    let a1 = ss_of(feedback(&sys2().into(), &2.5.into(), -1.0, &none()).unwrap());
    let a2 = ss_of(feedback(&sys2().into(), &2.5.into(), 1.0, &none()).unwrap());
    close_ss(&a1, &[&[-1.5, 4.], &[13., 2.]], &[&[1.], &[-4.]], &[&[1., 0.]], &[&[0.]]);
    close_ss(&a2, &[&[3.5, 4.], &[-7., 2.]], &[&[1.], &[-4.]], &[&[1., 0.]], &[&[0.]]);
}

#[test]
fn test_ss_ss1() {
    let a1 = ss_of(feedback(&sys2().into(), &sys2().into(), -1.0, &none()).unwrap());
    close_ss(
        &a1,
        &[&[1., 4., -1., 0.], &[3., 2., 4., 0.], &[1., 0., 1., 4.], &[-4., 0., 3., 2.]],
        &[&[1.], &[-4.], &[0.], &[0.]],
        &[&[1., 0., 0., 0.]],
        &[&[0.]],
    );
}

#[test]
fn test_ss_ss2() {
    let s3 = ssys(&[&[-1., 4.], &[2., -3.]], &[&[2.], &[3.]], &[&[-3., 1.]], &[&[-2.]]);
    let s4 = ssys(&[&[-3., -2.], &[1., 4.]], &[&[-2.], &[-6.]], &[&[2., -3.]], &[&[3.]]);
    let a1 = ss_of(feedback(&s3.into(), &s4.into(), -1.0, &none()).unwrap());
    close_ss(
        &a1,
        &[
            &[-4.6, 5.2, 0.8, -1.2],
            &[-3.4, -1.2, 1.2, -1.8],
            &[-1.2, 0.4, -1.4, -4.4],
            &[-3.6, 1.2, 5.8, -3.2],
        ],
        &[&[-0.4], &[-0.6], &[-0.8], &[-2.4]],
        &[&[0.6, -0.2, -0.8, 1.2]],
        &[&[0.4]],
    );
}

#[test]
fn test_mimo_ss_scalar_feedback() {
    let st = StateSpace::static_gain(m(&[&[1., 0.], &[0., 2.]]), None).unwrap();
    let a1 = ss_of(feedback(&st.clone().into(), &1.0.into(), -1.0, &none()).unwrap());
    let a2 = ss_of(feedback(&st.clone().into(), &control_rs::linalg::eye(2).into(), -1.0, &none()).unwrap());
    assert_mat_close(&a1.d, &a2.d, 1e-9, 1e-12, "D");
    let a3 = ss_of(feedback(&st.clone().into(), &2.0.into(), -1.0, &none()).unwrap());
    let a4 = ss_of(feedback(&st.into(), &(control_rs::linalg::eye(2) * 2.0).into(), -1.0, &none()).unwrap());
    assert_mat_close(&a3.d, &a4.d, 1e-9, 1e-12, "D");
    let nonsq = StateSpace::static_gain(m(&[&[1., 2., 3.], &[4., 5., 6.]]), None).unwrap();
    assert!(matches!(
        feedback(&nonsq.into(), &1.0.into(), -1.0, &none()),
        Err(Error::Value(_))
    ));
}

#[test]
fn test_tf_scalar_and_tftf() {
    let a1 = tf_of(feedback(&sys1().into(), &2.5.into(), -1.0, &none()).unwrap());
    assert_tf_close(&a1, &tfs(&[1., 2.], &[1., 4.5, 8.]), 1e-9, 1e-9, "tf scalar");
    let a2 = tf_of(feedback(&sys1().into(), &2.5.into(), 1.0, &none()).unwrap());
    assert_tf_close(&a2, &tfs(&[1., 2.], &[1., -0.5, -2.]), 1e-9, 1e-9, "tf scalar +");
    let a3 = tf_of(feedback(&sys1().into(), &sys1().into(), -1.0, &none()).unwrap());
    assert_tf_close(&a3, &tfs(&[1., 4., 7., 6.], &[1., 4., 11., 16., 13.]), 1e-9, 1e-9, "tftf");
    let a4 = tf_of(feedback(&sys1().into(), &sys1().into(), 1.0, &none()).unwrap());
    assert_tf_close(&a4, &tfs(&[1., 4., 7., 6.], &[1., 4., 9., 8., 5.]), 1e-9, 1e-9, "tftf +");
}

#[test]
fn test_lists() {
    let s = [
        tfs(&[1., 1.], &[1., 2.]),
        tfs(&[1., 3.], &[1., 4.]),
        tfs(&[1., 5.], &[1., 6.]),
        tfs(&[1., 7.], &[1., 8.]),
        tfs(&[1., 9.], &[1., 0.]),
    ];
    let sys: Vec<System> = s.iter().cloned().map(System::Tf).collect();
    let re = |v: Vec<c64>| sorted(v).iter().map(|z| z.re).collect::<Vec<_>>();
    let poles_ref: [&[f64]; 4] = [&[-4., -2.], &[-6., -4., -2.], &[-8., -6., -4., -2.], &[-8., -6., -4., -2., 0.]];
    let zeros_ref: [&[f64]; 4] = [&[-3., -1.], &[-5., -3., -1.], &[-7., -5., -3., -1.], &[-9., -7., -5., -3., -1.]];
    for k in 2..=5 {
        let r = series(&sys[..k], &none()).unwrap();
        assert_vec_close(&re(r.poles().unwrap()), poles_ref[k - 2], 1e-6, 1e-6, "series poles");
        assert_vec_close(&re(r.zeros().unwrap()), zeros_ref[k - 2], 1e-6, 1e-6, "series zeros");
        let r = parallel(&sys[..k], &none()).unwrap();
        assert_vec_close(&re(r.poles().unwrap()), poles_ref[k - 2], 1e-6, 1e-6, "parallel poles");
        let mut sum = s[0].clone();
        for t in &s[1..k] {
            sum = TransferFunction::add(&sum, t).unwrap();
        }
        assert_vec_close(&re(r.zeros().unwrap()), &re(sum.zeros().unwrap()), 1e-6, 1e-6, "parallel zeros");
    }
}

#[test]
fn test_mimo_series() {
    let g1 = StateSpace::static_gain(m(&[&[1., 2.], &[0., 3.]]), None).unwrap();
    let g2 = StateSpace::static_gain(m(&[&[1., 0.], &[2., 3.]]), None).unwrap();
    let rf = g2.mul(&g1).unwrap();
    let t = ss_of(series(&[g1.into(), g2.into()], &none()).unwrap());
    assert_eq!(rf.d, t.d);
}

#[test]
fn test_feedback_args() {
    let h = tfs(&[1.], &[1., 2., 2.]);
    let omega = control_rs::linalg::logspace(-1.0, 2.0, 10);
    let f = FrequencyResponseData::from_lti(&h, &omega, false).unwrap();
    let r = feedback(&1.0.into(), &f.clone().into(), -1.0, &none()).unwrap();
    assert!(matches!(r, System::Frd(_)));
    // tf/ss with FRD feedback is a type error, as in python
    assert!(matches!(feedback(&sys1().into(), &f.into(), -1.0, &none()), Err(Error::Type(_))));
}

#[test]
fn test_connect() {
    let sys = ss_of(append(&[sys2().into(), sys3().into()], &none()).unwrap());
    let ok = |s: &StateSpace, q: &[Vec<i64>], i: &[i64], o: &[i64]| connect(s, q, i, o).unwrap();
    ok(&sys, &[vec![1, 2], vec![2, -2]], &[2], &[1, 2]);
    ok(&sys, &[vec![1, 2], vec![2, 0]], &[2], &[1, 2]);
    ok(&sys, &[vec![1, 2, 0], vec![2, -2, 1]], &[2], &[1, 2]);
    ok(&sys, &[vec![1, 2], vec![2, -2]], &[2, 1], &[1]);
    let s3 = ss_of(append(&[sys.clone().into(), sys3().into()], &none()).unwrap());
    let q3 = [vec![1, 2, 0], vec![2, -2, 1], vec![3, -3, 0]];
    ok(&s3, &q3, &[2], &[1, 2]);
    ok(&s3, &q3, &[1, 2, 3], &[3]);
    ok(&s3, &q3, &[2, 3], &[2, 1]);
    let err = |q: &[Vec<i64>], i: &[i64], o: &[i64]| {
        assert!(matches!(connect(&sys, q, i, o), Err(Error::Index(_))), "{q:?} {i:?} {o:?}")
    };
    err(&[vec![1, 3], vec![2, -2]], &[2], &[1, 2]);
    err(&[vec![0, 2], vec![2, -2]], &[2], &[1, 2]);
    err(&[vec![1, 2], vec![2, -3]], &[2], &[1, 2]);
    err(&[vec![1, 2], vec![2, 4]], &[2], &[1, 2]);
    let q = [vec![1, 2], vec![2, -2]];
    err(&q, &[3], &[1, 2]);
    err(&q, &[0], &[1, 2]);
    err(&q, &[-2], &[1, 2]);
    err(&q, &[2], &[1, 3]);
    err(&q, &[2], &[1, 0]);
    err(&q, &[2], &[1, -1]);
}

#[test]
fn test_bdalg_update_names() {
    let s = |seed: f64| {
        ssys(&[&[-1., seed], &[0., -2.]], &[&[1.], &[1.]], &[&[1., 0.]], &[&[0.]])
    };
    let mk = |ni: usize, no: usize, nx: usize| IoOptions {
        name: Some("newsys".into()),
        inputs: Some(["in1", "in2"][..ni].into()),
        outputs: Some(["out1", "out2"][..no].into()),
        states: Some(["x1", "x2", "x3", "x4"][..nx].into()),
        dt: None,
    };
    let l: Vec<System> = vec![s(0.5).into(), s(0.2).into()];
    let cases: Vec<(System, usize, usize, usize)> = vec![
        (series(&l, &mk(1, 1, 4)).unwrap(), 1, 1, 4),
        (parallel(&l, &mk(1, 1, 4)).unwrap(), 1, 1, 4),
        (feedback(&l[0].clone().into(), &l[1].clone().into(), -1.0, &mk(1, 1, 4)).unwrap(), 1, 1, 4),
        (append(&l, &mk(2, 2, 4)).unwrap(), 2, 2, 4),
        (negate(&l[0], &mk(1, 1, 2)).unwrap(), 1, 1, 2),
    ];
    for (sys, ni, no, nx) in cases {
        assert_eq!(sys.name(), "newsys");
        assert_eq!(sys.input_labels(), &["in1", "in2"][..ni]);
        assert_eq!(sys.output_labels(), &["out1", "out2"][..no]);
        assert_eq!(sys.state_labels(), &["x1", "x2", "x3", "x4"][..nx]);
    }
}

#[test]
fn test_bdalg_update_names_errors() {
    let l: Vec<System> = vec![sys3().into(), sys3().into()];
    let o = |f: fn(&mut IoOptions)| {
        let mut x = IoOptions::default();
        f(&mut x);
        x
    };
    assert!(matches!(series(&l, &o(|x| x.inputs = Some(2.into()))), Err(Error::Value(_))));
    assert!(matches!(series(&l, &o(|x| x.outputs = Some(2.into()))), Err(Error::Value(_))));
    assert!(matches!(series(&l, &o(|x| x.states = Some(3.into()))), Err(Error::Value(_))));
    assert!(matches!(series(&l, &o(|x| x.dt = Some(Timebase::Discrete(1.0)))), Err(Error::Type(_))));
}

// ---------------------------------------------------------------- combine / split

#[test]
fn test_ensure_tf() {
    let t = tfs(&[1.], &[1., 2., 3.]);
    assert_tf_close(&bdalg::ensure_tf(&t.clone().into(), None).unwrap(), &t, 1e-12, 1e-12, "tf");
    assert_tf_close(&bdalg::ensure_tf(&t.clone().into(), Some(Timebase::Continuous)).unwrap(), &t, 1e-12, 1e-12, "tf0");
    let g = bdalg::ensure_tf(&2.0.into(), None).unwrap();
    assert_eq!((g.num[0][0].clone(), g.den[0][0].clone()), (vec![2.0], vec![1.0]));
    let g = bdalg::ensure_tf(&m(&[&[2., 0., 3.], &[1., 2., 3.]]).into(), None).unwrap();
    assert_eq!(g.shape(), (2, 3));
    assert_eq!(g.num[1][2], vec![3.0]);
    assert!(matches!(
        bdalg::ensure_tf(&t.into(), Some(Timebase::Discrete(0.1))),
        Err(Error::Value(_))
    ));
    assert!(matches!(bdalg::ensure_tf(&sys3().into(), None), Err(Error::Value(_))));
}

#[test]
fn test_combine_tf_mixed() {
    let s = TransferFunction::s();
    let g = TransferFunction::div(&1.0f64.into_tf(), &s.add_scalar(1.0).unwrap()).unwrap();
    let r = combine_tf(
        &[
            vec![g.clone().into(), 1.0.into()],
            vec![m(&[&[2., 3.]]).into()],
        ],
        &none(),
    )
    .unwrap();
    assert_eq!(r.shape(), (2, 2));
    assert_eq!(r.num[1][1], vec![3.0]);
    let parts = split_tf(&r).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0][1].input_labels(), &["u[1]"]);
    assert_eq!(parts[1][0].output_labels(), &["y[1]"]);
    // round trip
    let rt: Vec<Vec<Block>> = parts.iter().map(|r| r.iter().map(|t| t.clone().into()).collect()).collect();
    let back = combine_tf(&rt, &none()).unwrap();
    assert_eq!(back.num, r.num);
}

trait IntoTf {
    fn into_tf(self) -> TransferFunction;
}
impl IntoTf for f64 {
    fn into_tf(self) -> TransferFunction {
        TransferFunction::siso(vec![self], vec![1.0], Timebase::Continuous).unwrap()
    }
}

#[test]
fn test_error_combine_tf() {
    let t = tfs(&[1.], &[1., 1.]);
    let td = TransferFunction::siso(vec![1.], vec![1., 1.], Timebase::Discrete(0.1)).unwrap();
    // mismatched timebases
    assert!(matches!(combine_tf(&[vec![t.clone().into(), td.into()]], &none()), Err(Error::Value(_))));
    // mismatched outputs in a row
    let t2 = combine_tf(&[vec![t.clone().into()], vec![t.clone().into()]], &none()).unwrap();
    assert!(matches!(
        combine_tf(&[vec![t.clone().into(), t2.into()]], &none()),
        Err(Error::Value(_))
    ));
    // mismatched inputs across rows
    assert!(matches!(
        combine_tf(&[vec![t.clone().into(), t.clone().into()], vec![t.into()]], &none()),
        Err(Error::Value(_))
    ));
}
