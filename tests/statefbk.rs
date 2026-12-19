//! Port of python-control/control/tests/statefbk_test.py
//! (fixture cases in tests/fixtures/statefbk.json).
//! Requirements: SRS-STATEFBK-001 .. SRS-STATEFBK-010.

mod common;

use common::*;
use control_rs::iosys::IoOptions;
use control_rs::linalg::{Mat, c64, eigvals, eye, mat};
use control_rs::lti::System;
use control_rs::statefbk::*;
use control_rs::statesp::StateSpace;
use control_rs::{InputOutputSystem, Timebase};
use serde_json::Value;

fn poles_of(v: &Value) -> Vec<c64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| match x {
            Value::Array(_) => cnum(x),
            _ => c64::new(num(x), 0.0),
        })
        .collect()
}

fn check_placed(want: &[c64], a: &Mat<f64>, b: &Mat<f64>, k: &Mat<f64>, tol: f64) {
    let got = sorted(eigvals((a - b * k).as_ref()).unwrap());
    let want = sorted(want.to_vec());
    assert_cvec_close(&got, &want, 0.0, tol, "placed poles");
}

#[test]
fn ctrb_obsv_fixtures() {
    let f = fixture("statefbk");
    for name in ["ctrb_siso", "ctrb_mimo", "ctrb_t2"] {
        let (i, e) = case(&f, name);
        let t = i.get("t").map(|t| num(t) as usize);
        let w = ctrb(fx_mat(&i["A"]).as_ref(), fx_mat(&i["B"]).as_ref(), t).unwrap();
        assert_mat_close(&w, &fx_mat(&e["Wc"]), RTOL, ATOL, name);
    }
    for name in ["obsv_siso", "obsv_mimo"] {
        let (i, e) = case(&f, name);
        let t = i.get("t").map(|t| num(t) as usize);
        let w = obsv(fx_mat(&i["A"]).as_ref(), fx_mat(&i["C"]).as_ref(), t).unwrap();
        assert_mat_close(&w, &fx_mat(&e["Wo"]), RTOL, ATOL, name);
    }
}

#[test]
fn ctrb_obsv_reject_mismatch() {
    let a = mat(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
    let a32 = mat(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]]).unwrap();
    let b3 = mat(&[&[1.0], &[2.0], &[3.0]]).unwrap();
    assert!(matches!(ctrb(a32.as_ref(), b3.as_ref(), None), Err(control_rs::Error::Dimension(m)) if m.contains("A must be a square matrix")));
    assert!(matches!(ctrb(a.as_ref(), b3.as_ref(), None), Err(control_rs::Error::Dimension(m)) if m.contains("B has the wrong number of rows")));
    let c3 = mat(&[&[1.0, 2.0, 3.0]]).unwrap();
    assert!(matches!(obsv(a.as_ref(), c3.as_ref(), None), Err(control_rs::Error::Dimension(m)) if m.contains("C has the wrong number of columns")));
}

#[test]
fn ctrb_obsv_duality() {
    let a = mat(&[&[1.2, -2.3], &[3.4, -4.5]]).unwrap();
    let b = mat(&[&[5.8, 6.9], &[8.0, 9.1]]).unwrap();
    let wc = ctrb(a.as_ref(), b.as_ref(), None).unwrap();
    let wo = obsv(a.transpose(), b.transpose(), None).unwrap();
    assert_mat_close(&wc, &wo.transpose().to_owned(), RTOL, ATOL, "duality");
}

#[test]
fn gram_fixtures() {
    let f = fixture("statefbk");
    for (name, ty) in [
        ("gram_c_reference", "c"),
        ("gram_o_reference", "o"),
        ("gram_cf_reference", "cf"),
        ("gram_of_reference", "of"),
    ] {
        let (i, e) = case(&f, name);
        let sys = fx_ss(&i["sys"]);
        let w = gram(&sys, ty).unwrap();
        // scipy Lyapunov/Cholesky reference vs SLICOT: different algorithms.
        assert_mat_close(&w, &fx_mat(&e["W"]), 1e-9, 1e-10, name);
    }
}

#[test]
fn gram_errors() {
    let unstable = StateSpace::new(
        mat(&[&[1.0, -2.0], &[3.0, 4.0]]).unwrap(),
        mat(&[&[5.0], &[7.0]]).unwrap(),
        mat(&[&[6.0, 8.0]]).unwrap(),
        mat(&[&[9.0]]).unwrap(),
    )
    .unwrap();
    assert!(gram(&unstable, "c").is_err());
    assert!(gram(&unstable, "o").is_err());
    let stable = StateSpace::new(
        mat(&[&[-1.0, -2.0], &[3.0, -4.0]]).unwrap(),
        mat(&[&[5.0], &[7.0]]).unwrap(),
        mat(&[&[6.0, 8.0]]).unwrap(),
        mat(&[&[9.0]]).unwrap(),
    )
    .unwrap();
    assert!(gram(&stable, "bad").is_err());
    // discrete-time Gramian satisfies A W A' - W + B B' = 0
    let d = stable.sample(0.1, control_rs::statesp::SampleMethod::Zoh, None, None, true).unwrap();
    let w = gram(&d, "c").unwrap();
    let r = &d.a * &w * d.a.transpose() - &w + &d.b * d.b.transpose();
    assert_mat_close(&r, &Mat::zeros(2, 2), 0.0, 1e-9, "dlyap residual");
}

#[test]
fn place_fixtures() {
    let f = fixture("statefbk");
    let (i, e) = case(&f, "place_siso");
    let (a, b) = (fx_mat(&i["A"]), fx_mat(&i["B"]));
    let k = place(a.as_ref(), b.as_ref(), &poles_of(&i["p"])).unwrap();
    assert_mat_close(&k, &fx_mat(&e["K"]), 1e-9, 1e-12, "place K");
    let (i, e) = case(&f, "place_mimo");
    let (a, b) = (fx_mat(&i["A"]), fx_mat(&i["B"]));
    let k = place(a.as_ref(), b.as_ref(), &poles_of(&i["p"])).unwrap();
    check_placed(&poles_of(&e["poles"]), &a, &b, &k, 1e-8);
    let (i, e) = case(&f, "place_acker");
    let (a, b) = (fx_mat(&i["A"]), fx_mat(&i["B"]));
    let k = place_acker(a.as_ref(), b.as_ref(), &poles_of(&i["p"])).unwrap();
    assert_mat_close(&k, &fx_mat(&e["K"]), 1e-9, 1e-12, "acker K");
    let k2 = acker(a.as_ref(), b.as_ref(), &poles_of(&i["p"])).unwrap();
    assert_eq!(k, k2);
}

#[test]
fn place_errors() {
    let f = fixture("statefbk");
    let (i, _) = case(&f, "place_mimo");
    let (a, b) = (fx_mat(&i["A"]), fx_mat(&i["B"]));
    let p = poles_of(&i["p"]);
    let a_bad = Mat::from_fn(3, 4, |r, c| a[(r + 1, c)]);
    let b_bad = Mat::from_fn(3, 2, |r, c| b[(r + 1, c)]);
    assert!(matches!(place(a_bad.as_ref(), b.as_ref(), &p), Err(control_rs::Error::Dimension(_))));
    assert!(matches!(place(a.as_ref(), b_bad.as_ref(), &p), Err(control_rs::Error::Dimension(_))));
    let rep: Vec<c64> = [-0.5, -0.5, -0.5, -8.6659].iter().map(|&x| c64::new(x, 0.0)).collect();
    assert!(matches!(place(a.as_ref(), b.as_ref(), &rep), Err(control_rs::Error::Value(_))));
    let bad: Vec<c64> = vec![c64::new(-1.0, 1.0), c64::new(-2.0, 0.0), c64::new(-3.0, 0.0), c64::new(-4.0, 0.0)];
    assert!(place(a.as_ref(), b.as_ref(), &bad).is_err());
}

#[test]
fn place_variants() {
    let a = mat(&[&[-1.0, 2.0], &[0.5, -3.0]]).unwrap();
    let b1 = mat(&[&[1.0], &[0.5]]).unwrap();
    let b2 = mat(&[&[1.0, 0.0], &[0.3, 1.0]]).unwrap();
    let p = [c64::new(-1.0, 0.0), c64::new(-2.0, 0.0)];
    for b in [&b1, &b2] {
        check_placed(&p, &a, b, &place(a.as_ref(), b.as_ref(), &p).unwrap(), 1e-9);
        check_placed(&p, &a, b, &place_varga(a.as_ref(), b.as_ref(), &p, false, None).unwrap(), 1e-9);
    }
    check_placed(&p, &a, &b1, &place_acker(a.as_ref(), b1.as_ref(), &p).unwrap(), 1e-9);
    assert!(matches!(place_acker(a.as_ref(), b2.as_ref(), &p), Err(control_rs::Error::LinAlg(m)) if m.contains("must be square")));
}

#[test]
fn place_varga_cases() {
    let r = |v: &[f64]| v.iter().map(|&x| c64::new(x, 0.0)).collect::<Vec<_>>();
    let a = mat(&[&[1.0, -2.0], &[3.0, -4.0]]).unwrap();
    let b = mat(&[&[5.0], &[7.0]]).unwrap();
    let k = place_varga(a.as_ref(), b.as_ref(), &r(&[-2.0, -2.0]), false, None).unwrap();
    check_placed(&r(&[-2.0, -2.0]), &a, &b, &k, 1e-6);
    // regression for python-control bug #177
    let a2 = mat(&[&[0.0, 1.0], &[100.0, 0.0]]).unwrap();
    let b2 = mat(&[&[0.0], &[1.0]]).unwrap();
    let p2 = [c64::new(-20.0, 10.0), c64::new(-20.0, -10.0)];
    let k = place_varga(a2.as_ref(), b2.as_ref(), &p2, false, None).unwrap();
    check_placed(&p2, &a2, &b2, &k, 1e-8);
    // partial eigenvalue assignment
    let k = place_varga(a.as_ref(), b.as_ref(), &r(&[-3.0]), false, Some(-1.5)).unwrap();
    check_placed(&r(&[-2.0, -3.0]), &a, &b, &k, 1e-9);
    let ad = mat(&[&[1.0, 0.0], &[0.0, 0.5]]).unwrap();
    let k = place_varga(ad.as_ref(), b.as_ref(), &r(&[0.5, 0.5]), true, None).unwrap();
    check_placed(&r(&[0.5, 0.5]), &ad, &b, &k, 1e-6);
    let k = place_varga(ad.as_ref(), b.as_ref(), &r(&[0.2, 0.6]), true, Some(0.51)).unwrap();
    check_placed(&r(&[0.5, 0.6]), &ad, &b, &k, 1e-9);
    assert!(place_varga(ad.as_ref(), b.as_ref(), &r(&[0.2]), true, Some(-1.0)).is_err());
}

fn check_lqr(case_name: &str, k: &Mat<f64>, s: &Mat<f64>, e: &[c64]) {
    let f = fixture("statefbk");
    let (_, x) = case(&f, case_name);
    assert_mat_close(k, &fx_mat(&x["K"]), 1e-9, 1e-12, "K");
    assert_mat_close(s, &fx_mat(&x["S"]), 1e-9, 1e-12, "S");
    assert_cvec_close(&sorted(e.to_vec()), &sorted(poles_of(&x["E"])), 1e-9, 1e-12, "E");
}

#[test]
fn lqr_fixtures() {
    let f = fixture("statefbk");
    let o = LqrOptions::default();
    for (name, cross) in [("lqr", false), ("lqr_cross", true)] {
        let (i, _) = case(&f, name);
        let n = cross.then(|| fx_mat(&i["N"]));
        let (a, b, q, r) = (fx_mat(&i["A"]), fx_mat(&i["B"]), fx_mat(&i["Q"]), fx_mat(&i["R"]));
        let (k, s, e) = lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), n.as_ref().map(|x| x.as_ref()), &o).unwrap();
        check_lqr(name, &k, &s, &e);
        // system form, scipy method
        let sys = System::Ss(StateSpace::new(a.clone(), b.clone(), eye(2), Mat::zeros(2, 1)).unwrap());
        let os = LqrOptions { method: Some("scipy".into()), ..Default::default() };
        let (k, s, e) = lqr_sys(&sys, q.as_ref(), r.as_ref(), n.as_ref().map(|x| x.as_ref()), &os).unwrap();
        check_lqr(name, &k, &s, &e);
    }
    let (i, _) = case(&f, "dlqr");
    let (a, b, q, r) = (fx_mat(&i["A"]), fx_mat(&i["B"]), fx_mat(&i["Q"]), fx_mat(&i["R"]));
    let (k, s, e) = dlqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), None, &o).unwrap();
    check_lqr("dlqr", &k, &s, &e);
    // lqr on a discrete-time system dispatches to dlqr
    let dsys = System::Ss(StateSpace::new_dt(a.clone(), b.clone(), eye(2), Mat::zeros(2, 1), Timebase::Discrete(0.1)).unwrap());
    let (k, s, e) = lqr_sys(&dsys, q.as_ref(), r.as_ref(), None, &o).unwrap();
    check_lqr("dlqr", &k, &s, &e);
    let (k2, _, _) = dlqr_sys(&dsys, q.as_ref(), r.as_ref(), None, &o).unwrap();
    assert_eq!(k, k2);
    let csys = System::Ss(StateSpace::new(a.clone(), b.clone(), eye(2), Mat::zeros(2, 1)).unwrap());
    assert!(matches!(dlqr_sys(&csys, q.as_ref(), r.as_ref(), None, &o), Err(control_rs::Error::Argument(m)) if m.contains("dsys must be discrete")));
}

#[test]
fn lqr_errors() {
    let a = mat(&[&[0.0, 1.0], &[-2.0, -3.0]]).unwrap();
    let b = mat(&[&[0.0], &[1.0]]).unwrap();
    let (q, r) = (eye(2), eye(1));
    let bad = LqrOptions { method: Some("magic".into()), ..Default::default() };
    assert!(matches!(lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), None, &bad), Err(control_rs::Error::Argument(m)) if m.contains("Unknown method")));
    let ia = LqrOptions { integral_action: Some(eye(3)), ..Default::default() };
    assert!(matches!(lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), None, &ia), Err(control_rs::Error::Argument(m)) if m.contains("gain size must match")));
    let q3 = eye(3);
    assert!(lqr(a.as_ref(), b.as_ref(), q3.as_ref(), r.as_ref(), None, &LqrOptions::default()).is_err());
    let tf = System::Tf(control_rs::xferfcn::tf_siso(&[1.0], &[1.0, 1.0], &IoOptions::default()).unwrap());
    assert!(matches!(lqr_sys(&tf, eye(1).as_ref(), r.as_ref(), None, &LqrOptions::default()), Err(control_rs::Error::Argument(m)) if m.contains("LTI system must be")));
}

#[test]
fn lqr_integral_continuous_and_discrete() {
    let a = mat(&[&[-1.0, 0.5], &[0.0, -2.0]]).unwrap();
    let b = mat(&[&[1.0], &[1.0]]).unwrap();
    let ci = mat(&[&[1.0, 0.0]]).unwrap();
    let o = LqrOptions { integral_action: Some(ci.clone()), ..Default::default() };
    let (k, _, e) = lqr(a.as_ref(), b.as_ref(), eye(3).as_ref(), eye(1).as_ref(), None, &o).unwrap();
    assert_eq!((k.nrows(), k.ncols()), (1, 3));
    assert!(e.iter().all(|p| p.re < 0.0));
    let ad = mat(&[&[0.9, 0.05], &[0.0, 0.8]]).unwrap();
    let (k, _, e) = dlqr(ad.as_ref(), b.as_ref(), eye(3).as_ref(), eye(1).as_ref(), None, &o).unwrap();
    assert_eq!((k.nrows(), k.ncols()), (1, 3));
    assert!(e.iter().all(|p| p.norm() < 1.0));
}

fn plant() -> StateSpace {
    StateSpace::new(
        mat(&[&[0.0, 1.0], &[-2.0, -3.0]]).unwrap(),
        mat(&[&[0.0], &[1.0]]).unwrap(),
        eye(2),
        Mat::zeros(2, 1),
    )
    .unwrap()
}

#[test]
fn create_statefbk_fixture() {
    let f = fixture("statefbk");
    let (i, e) = case(&f, "create_statefbk_iosystem_linear");
    let sys = fx_ss(&i["sys"]);
    let k = fx_mat(&i["K"]);
    let (ctrl, cl) = create_statefbk_iosystem(&sys, &StatefbkGain::Matrix(k), &StatefbkOptions::default()).unwrap();
    let want = fx_ss(&e["clsys"]);
    let s = cl.to_ss();
    assert_mat_close(&s.a, &want.a, RTOL, ATOL, "A");
    assert_mat_close(&s.b, &want.b, RTOL, ATOL, "B");
    assert_mat_close(&s.c, &want.c, RTOL, ATOL, "C");
    assert_mat_close(&s.d, &want.d, RTOL, ATOL, "D");
    assert_mat_close(&ctrl.d, &fx_mat(&e["ctrl"]["D"]), RTOL, ATOL, "ctrl D");
    assert_eq!(ctrl.input_labels(), ["xd[0]", "xd[1]", "ud[0]", "y[0]", "y[1]"]);
    assert_eq!(s.input_labels(), ["xd[0]", "xd[1]", "ud[0]"]);
    assert_eq!(s.output_labels(), ["y[0]", "y[1]", "u[0]"]);
}

#[test]
fn statefbk_iosys_integral_and_estimator() {
    let sys = plant();
    let (n, m) = (2, 1);
    let ci = mat(&[&[1.0, 0.0]]).unwrap();
    // augmented LQR design
    let o = LqrOptions { integral_action: Some(ci.clone()), ..Default::default() };
    let (k, _, _) = lqr(sys.a.as_ref(), sys.b.as_ref(), eye(3).as_ref(), eye(1).as_ref(), None, &o).unwrap();
    let kp = Mat::from_fn(m, n, |i, j| k[(i, j)]);
    let ki = Mat::from_fn(m, 1, |i, _| k[(i, n)]);
    for ty in [ControllerType::Linear, ControllerType::Nonlinear] {
        let opts = StatefbkOptions {
            integral_action: Some(ci.clone()),
            controller_type: Some(ty),
            name: Some("ctl".into()),
            ..Default::default()
        };
        let (ctrl, cl) = create_statefbk_iosystem(&sys, &StatefbkGain::Matrix(k.clone()), &opts).unwrap();
        assert_eq!(ctrl.name(), "ctl");
        let s = cl.to_ss();
        let ac = &sys.a - &sys.b * &kp;
        let want_a = Mat::from_fn(3, 3, |i, j| match (i < 2, j < 2) {
            (true, true) => ac[(i, j)],
            (true, false) => -(&sys.b * &ki)[(i, 0)],
            (false, true) => ci[(0, j)],
            _ => 0.0,
        });
        assert_mat_close(&s.a, &want_a, 1e-12, 1e-12, "A");
    }
    // iosystem controller: integrator on x - xd with output -Ki z - Kp e
    let fbk = StateSpace::new(Mat::zeros(1, 1), ci.clone(), -&ki, -&kp).unwrap();
    let opts = StatefbkOptions {
        integral_action: Some(ci.clone()),
        ..Default::default()
    };
    let (_, cl_io) = create_statefbk_iosystem(&sys, &StatefbkGain::System(fbk), &opts).unwrap();
    let (_, cl_lin) = create_statefbk_iosystem(&sys, &StatefbkGain::Matrix(k.clone()), &opts).unwrap();
    // same closed loop up to the sign convention of the integrator state
    let ev = |s: &StateSpace| sorted(eigvals(s.a.as_ref()).unwrap());
    assert_cvec_close(&ev(cl_io.to_ss()), &ev(cl_lin.to_ss()), 1e-9, 1e-12, "poles");

    // estimator with distinct signal names
    let sys2 = StateSpace::new(sys.a.clone(), sys.b.clone(), mat(&[&[1.0, 0.0]]).unwrap(), Mat::zeros(1, 1)).unwrap();
    let l = mat(&[&[1.0], &[2.0]]).unwrap();
    let mut labels = sys2.output_labels().to_vec();
    labels.extend(sys2.input_labels().to_vec());
    let est = StateSpace::with_options(
        &sys2.a - &l * &sys2.c,
        control_rs::linalg::hstack(&[l.as_ref(), sys2.b.as_ref()]).unwrap(),
        eye(2),
        Mat::zeros(2, 2),
        &IoOptions {
            inputs: Some(labels.into()),
            outputs: Some(vec!["xhat[0]".to_string(), "xhat[1]".to_string()].into()),
            ..Default::default()
        },
    )
    .unwrap();
    let opts = StatefbkOptions { estimator: Some(est.clone()), ..Default::default() };
    let (_, cl) = create_statefbk_iosystem(&sys2, &StatefbkGain::Matrix(kp.clone()), &opts).unwrap();
    let s = cl.to_ss();
    let (be1, be2) = (Mat::from_fn(2, 1, |i, _| est.b[(i, 0)]), Mat::from_fn(2, 1, |i, _| est.b[(i, 1)]));
    let blocks = [
        [sys2.a.clone(), -(&sys2.b * &kp)],
        [&be1 * &sys2.c, &est.a - &be2 * &kp],
    ];
    let want = Mat::from_fn(4, 4, |i, j| blocks[i / 2][j / 2][(i % 2, j % 2)]);
    assert_mat_close(&s.a, &want, 1e-12, 1e-12, "estimator A");
    assert_eq!(s.noutputs(), 2);
}

#[test]
fn statefbk_unused_inputs() {
    let sys = plant();
    let aug = StateSpace::with_options(
        sys.a.clone(),
        mat(&[&[0.0, 1.0], &[1.0, 0.0]]).unwrap(),
        eye(2),
        Mat::zeros(2, 2),
        &IoOptions { inputs: Some(vec!["u[0]".to_string(), "d".to_string()].into()), ..Default::default() },
    )
    .unwrap();
    let k = mat(&[&[1.0, 2.0]]).unwrap();
    let opts = StatefbkOptions {
        control_indices: Some(control_rs::iosys::IndexSpec::List(vec![control_rs::iosys::IndexItem::Idx(0)])),
        ..Default::default()
    };
    let (_, cl) = create_statefbk_iosystem(&aug, &StatefbkGain::Matrix(k.clone()), &opts).unwrap();
    assert!(cl.to_ss().input_labels().contains(&"d".to_string()));
    let (_, cl0) = create_statefbk_iosystem(&sys, &StatefbkGain::Matrix(k), &StatefbkOptions::default()).unwrap();
    assert_mat_close(&cl.to_ss().a, &cl0.to_ss().a, RTOL, ATOL, "A");
}

#[test]
fn refgain_pattern() {
    let sys = StateSpace::new(
        mat(&[&[0.0, 1.0], &[-2.0, -3.0]]).unwrap(),
        mat(&[&[0.0, 1.0], &[1.0, 0.0]]).unwrap(),
        eye(2),
        Mat::zeros(2, 2),
    )
    .unwrap();
    let kp = mat(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
    let ki = mat(&[&[5.0], &[6.0]]).unwrap();
    let k = control_rs::linalg::hstack(&[kp.as_ref(), ki.as_ref()]).unwrap();
    let kf = mat(&[&[7.0, 0.0], &[0.0, 8.0]]).unwrap();
    let ci = mat(&[&[1.0, 0.0]]).unwrap();
    let opts = StatefbkOptions {
        feedfwd_gain: Some(kf.clone()),
        integral_action: Some(ci.clone()),
        feedfwd_pattern: FeedfwdPattern::Refgain,
        ..Default::default()
    };
    let (ctrl, cl) = create_statefbk_iosystem(&sys, &StatefbkGain::Matrix(k), &opts).unwrap();
    assert_eq!(ctrl.a, Mat::<f64>::zeros(1, 1));
    assert_eq!(ctrl.b, mat(&[&[-1.0, 0.0, 1.0, 0.0]]).unwrap());
    assert_eq!(ctrl.c, -&ki);
    assert_eq!(ctrl.d, control_rs::linalg::hstack(&[kf.as_ref(), (-&kp).as_ref()]).unwrap());
    let s = cl.to_ss();
    let ac = &sys.a - &sys.b * &kp;
    let bki = -(&sys.b * &ki);
    let want_a = Mat::from_fn(3, 3, |i, j| match (i < 2, j < 2) {
        (true, true) => ac[(i, j)],
        (true, false) => bki[(i, 0)],
        (false, true) => ci[(0, j)],
        _ => 0.0,
    });
    assert_mat_close(&s.a, &want_a, 0.0, 1e-14, "A");
    let bkf = &sys.b * &kf;
    let want_b = Mat::from_fn(3, 2, |i, j| if i < 2 { bkf[(i, j)] } else if j == 0 { -1.0 } else { 0.0 });
    assert_mat_close(&s.b, &want_b, 0.0, 1e-14, "B");
    let want_d = Mat::from_fn(4, 2, |i, j| if i < 2 { 0.0 } else { kf[(i - 2, j)] });
    assert_mat_close(&s.d, &want_d, 0.0, 1e-14, "D");
    // feedfwd_gain required
    let no_kf = StatefbkOptions { feedfwd_pattern: FeedfwdPattern::Refgain, ..Default::default() };
    let k2 = mat(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
    assert!(matches!(create_statefbk_iosystem(&sys, &StatefbkGain::Matrix(k2), &no_kf), Err(control_rs::Error::Argument(m)) if m.contains("'feedfwd_gain' required")));
}

#[test]
fn statefbk_errors() {
    let sys = plant();
    let k = mat(&[&[1.0, 2.0]]).unwrap();
    let e = |o: &StatefbkOptions, g: &StatefbkGain| create_statefbk_iosystem(&sys, g, o).unwrap_err();
    let kf = StatefbkOptions { feedfwd_gain: Some(eye(1)), ..Default::default() };
    assert!(e(&kf, &StatefbkGain::Matrix(k.clone())).message().contains("feedfwd_pattern != 'refgain'"));
    let bad = mat(&[&[1.0, 2.0, 3.0]]).unwrap();
    assert!(e(&StatefbkOptions::default(), &StatefbkGain::Matrix(bad)).message().contains("must be an array of size"));
    let ia = StatefbkOptions { integral_action: Some(eye(3)), ..Default::default() };
    assert!(e(&ia, &StatefbkGain::Matrix(k.clone())).message().contains("gain size must match"));
    let sys1 = StateSpace::new(sys.a.clone(), sys.b.clone(), mat(&[&[1.0, 0.0]]).unwrap(), Mat::zeros(1, 1)).unwrap();
    assert!(create_statefbk_iosystem(&sys1, &StatefbkGain::Matrix(k.clone()), &StatefbkOptions::default())
        .unwrap_err()
        .message()
        .contains("system output must include the full state"));
    let sched = StatefbkGain::Scheduled { gains: vec![k.clone(), k.clone()], points: vec![vec![0.0], vec![1.0]] };
    let lin = StatefbkOptions { controller_type: Some(ControllerType::Linear), ..Default::default() };
    assert!(e(&lin, &sched).message().contains("not allowed for gain scheduled"));
    let gi = StatefbkOptions {
        gainsched_indices: Some(control_rs::iosys::IndexSpec::List(vec![])),
        ..Default::default()
    };
    assert!(e(&gi, &sched).message().contains("length of gainsched_indices"));
    let gm = StatefbkOptions { gainsched_method: "unknown".into(), gainsched_indices: Some(control_rs::iosys::IndexSpec::Count(1)), ..Default::default() };
    assert!(e(&gm, &sched).message().contains("unknown gain scheduling method"));
}

// python reference values below are printed to 6 decimals in the test
// (assert_array_almost_equal); slycot is unavailable to regenerate them.
const PY6: f64 = 1e-6;

fn gram_sys(mimo: bool) -> StateSpace {
    let a = mat(&[&[1.0, -2.0], &[3.0, -4.0]]).unwrap();
    if mimo {
        StateSpace::new(
            a,
            mat(&[&[5.0, 6.0], &[7.0, 8.0]]).unwrap(),
            mat(&[&[4.0, 5.0], &[6.0, 7.0]]).unwrap(),
            mat(&[&[13.0, 14.0], &[15.0, 16.0]]).unwrap(),
        )
        .unwrap()
    } else {
        StateSpace::new(a, mat(&[&[5.0], &[7.0]]).unwrap(), mat(&[&[6.0, 8.0]]).unwrap(), mat(&[&[9.0]]).unwrap()).unwrap()
    }
}

fn c2d(s: &StateSpace) -> StateSpace {
    s.sample(0.2, control_rs::statesp::SampleMethod::Zoh, None, None, true).unwrap()
}

#[test]
fn test_gram_wc2() {
    let s = gram_sys(false);
    let want = mat(&[&[7.166667, 9.833333], &[9.833333, 13.5]]).unwrap();
    assert_mat_close(&gram(&s, "c").unwrap(), &want, 0.0, PY6, "Wc");
    let want = mat(&[&[1.418978, 1.946180], &[1.946180, 2.670758]]).unwrap();
    assert_mat_close(&gram(&c2d(&s), "c").unwrap(), &want, 0.0, PY6, "Wc discrete");
}

#[test]
fn test_gram_rc() {
    let s = gram_sys(true);
    let want = mat(&[&[4.30116263, 5.6961343], &[0.0, 0.23249528]]).unwrap();
    assert_mat_close(&gram(&s, "cf").unwrap(), &want, 0.0, PY6, "Rc");
    let want = mat(&[&[1.91488054, 2.53468814], &[0.0, 0.10290372]]).unwrap();
    assert_mat_close(&gram(&c2d(&s), "cf").unwrap(), &want, 0.0, PY6, "Rc discrete");
}

#[test]
fn test_gram_wo() {
    let s = gram_sys(true);
    let want = mat(&[&[257.5, -94.5], &[-94.5, 56.5]]).unwrap();
    assert_mat_close(&gram(&s, "o").unwrap(), &want, 0.0, PY6, "Wo");
    let want = mat(&[&[1305.369179, -440.046414], &[-440.046414, 333.034844]]).unwrap();
    assert_mat_close(&gram(&c2d(&s), "o").unwrap(), &want, 0.0, PY6, "Wo discrete");
}

fn scalar(x: f64) -> Mat<f64> {
    mat(&[&[x]]).unwrap()
}

fn check_lqr_scalar(k: &Mat<f64>, s: &Mat<f64>, e: &[c64], q: f64, r: f64) {
    let se = (q * r).sqrt();
    assert_close(s[(0, 0)], se, 1e-9, 1e-12, "S");
    assert_close(k[(0, 0)], se / r, 1e-9, 1e-12, "K");
    assert_close(e[0].re, -se / r, 1e-9, 1e-12, "pole");
}

#[test]
fn test_lqr_integrator() {
    for method in [None, Some("scipy".to_string())] {
        let o = LqrOptions { method, ..Default::default() };
        let (k, s, e) = lqr(scalar(0.0).as_ref(), scalar(1.0).as_ref(), scalar(10.0).as_ref(), scalar(2.0).as_ref(), None, &o).unwrap();
        check_lqr_scalar(&k, &s, &e, 10.0, 2.0);
    }
}

#[test]
fn test_lqr_3args() {
    let sys = System::Ss(StateSpace::new(scalar(0.0), scalar(1.0), scalar(1.0), scalar(0.0)).unwrap());
    for method in [None, Some("scipy".to_string())] {
        let o = LqrOptions { method, ..Default::default() };
        let (k, s, e) = lqr_sys(&sys, scalar(10.0).as_ref(), scalar(2.0).as_ref(), None, &o).unwrap();
        check_lqr_scalar(&k, &s, &e, 10.0, 2.0);
    }
}

fn check_dlqr_scalar(k: &Mat<f64>, s: &Mat<f64>, e: &[c64]) {
    assert_close(s[(0, 0)], 10.0, 1e-9, 1e-12, "S");
    assert_close(k[(0, 0)], 0.0, 0.0, 1e-12, "K");
    assert_close(e[0].norm(), 0.0, 0.0, 1e-12, "pole");
}

#[test]
fn test_dlqr_3args() {
    let sys = System::Ss(StateSpace::new_dt(scalar(0.0), scalar(1.0), scalar(1.0), scalar(0.0), Timebase::Discrete(0.1)).unwrap());
    let (k, s, e) = dlqr_sys(&sys, scalar(10.0).as_ref(), scalar(2.0).as_ref(), None, &LqrOptions::default()).unwrap();
    check_dlqr_scalar(&k, &s, &e);
}

#[test]
fn test_dlqr_4args() {
    let (k, s, e) = dlqr(scalar(0.0).as_ref(), scalar(1.0).as_ref(), scalar(10.0).as_ref(), scalar(2.0).as_ref(), None, &LqrOptions::default()).unwrap();
    check_dlqr_scalar(&k, &s, &e);
}

#[test]
fn test_lqr_badmethod() {
    let bad = LqrOptions { method: Some("nosuchmethod".into()), ..Default::default() };
    let (a, b, q, r) = (scalar(0.0), scalar(1.0), scalar(10.0), scalar(2.0));
    assert!(matches!(lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), None, &bad), Err(control_rs::Error::Argument(m)) if m.contains("Unknown method")));
    assert!(matches!(dlqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), None, &bad), Err(control_rs::Error::Argument(m)) if m.contains("Unknown method")));
}

#[test]
fn test_care() {
    use control_rs::mateqn::{RiccatiOptions, care};
    let a = mat(&[&[1.0, 0.0], &[0.0, -1.0]]).unwrap();
    let (b, q, r, s, e) = (eye(2), eye(2), eye(2), Mat::<f64>::zeros(2, 2), eye(2));
    let (_, l, _) = care(a.as_ref(), b.as_ref(), q.as_ref(), Some(r.as_ref()), Some(s.as_ref()), Some(e.as_ref()), &RiccatiOptions::default()).unwrap();
    assert!(l.iter().all(|z| z.re < 0.0));
    // anti-stabilizing solution (slycot path only in python)
    let anti = RiccatiOptions { stabilizing: false, ..Default::default() };
    let (_, l, _) = care(a.as_ref(), b.as_ref(), q.as_ref(), Some(r.as_ref()), Some(s.as_ref()), Some(e.as_ref()), &anti).unwrap();
    assert!(l.iter().all(|z| z.re > 0.0));
    let scipy_anti = RiccatiOptions { stabilizing: false, mateqn: control_rs::mateqn::MateqnOptions { method: Some("scipy".into()), ..Default::default() } };
    assert!(matches!(care(a.as_ref(), b.as_ref(), q.as_ref(), Some(r.as_ref()), Some(s.as_ref()), Some(e.as_ref()), &scipy_anti), Err(control_rs::Error::Argument(_))));
}

#[test]
fn test_dare() {
    use control_rs::mateqn::{RiccatiOptions, dare};
    let a = mat(&[&[0.5, 0.0], &[0.0, 2.0]]).unwrap();
    let (b, q, r, s, e) = (eye(2), eye(2), eye(2), Mat::<f64>::zeros(2, 2), eye(2));
    for stabilizing in [true, false] {
        let o = RiccatiOptions { stabilizing, ..Default::default() };
        let (_, l, _) = dare(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), Some(s.as_ref()), Some(e.as_ref()), &o).unwrap();
        let sgn = if stabilizing { -1.0 } else { 1.0 };
        assert!(l.iter().all(|z| sgn * (z.norm() - 1.0) > 0.0), "{l:?}");
    }
}
