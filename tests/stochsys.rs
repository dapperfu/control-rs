//! Port of python-control/control/tests/stochsys_test.py
//! (fixture cases in tests/fixtures/stochsys.json).
//! Requirements: SRS-STOCHSYS-001 .. SRS-STOCHSYS-005.

mod common;

use common::*;
use control_rs::linalg::{Mat, c64, eye, mat};
use control_rs::lti::System;
use control_rs::nlsys::{IoResponseOptions, Params, input_output_response};
use control_rs::statesp::StateSpace;
use control_rs::stochsys::*;
use control_rs::{InputOutputSystem, Lti, Timebase};
use rand::SeedableRng;

fn eig_of(v: &serde_json::Value) -> Vec<c64> {
    v.as_array().unwrap().iter().map(cnum).collect()
}

#[test]
fn lqe_dlqe_fixtures() {
    let f = fixture("stochsys");
    let o = LqeOptions::default();
    for (name, disc) in [("lqe", false), ("dlqe", true)] {
        let (i, e) = case(&f, name);
        let (a, g, c, qn, rn) = (fx_mat(&i["A"]), fx_mat(&i["G"]), fx_mat(&i["C"]), fx_mat(&i["QN"]), fx_mat(&i["RN"]));
        let (l, p, ev) = if disc {
            dlqe(a.as_ref(), g.as_ref(), c.as_ref(), qn.as_ref(), rn.as_ref(), None, &o).unwrap()
        } else {
            lqe(a.as_ref(), g.as_ref(), c.as_ref(), qn.as_ref(), rn.as_ref(), None, &o).unwrap()
        };
        assert_mat_close(&l, &fx_mat(&e["L"]), 1e-9, 1e-12, "L");
        assert_mat_close(&p, &fx_mat(&e["P"]), 1e-9, 1e-12, "P");
        assert_cvec_close(&sorted(ev), &sorted(eig_of(&e["E"])), 1e-9, 1e-12, "E");
        // system form (G = B), with lqe dispatching on the timebase
        let dt = if disc { Timebase::Discrete(1.0) } else { Timebase::Continuous };
        let sys = System::Ss(StateSpace::new_dt(a.clone(), g.clone(), c.clone(), Mat::zeros(1, 1), dt).unwrap());
        let (l2, _, _) = lqe_sys(&sys, qn.as_ref(), rn.as_ref(), None, &o).unwrap();
        assert_mat_close(&l2, &l, 1e-12, 1e-14, "lqe_sys");
        if disc {
            let (l3, _, _) = dlqe_sys(&sys, qn.as_ref(), rn.as_ref(), None, &o).unwrap();
            assert_mat_close(&l3, &l, 1e-12, 1e-14, "dlqe_sys");
        } else {
            assert!(dlqe_sys(&sys, qn.as_ref(), rn.as_ref(), None, &o).is_err());
        }
        // cross covariance is not implemented
        assert!(matches!(
            lqe_sys(&sys, qn.as_ref(), rn.as_ref(), Some(eye(1).as_ref()), &o),
            Err(control_rs::Error::NotImplemented(_))
        ));
        // wrong QN size
        assert!(matches!(
            lqe(a.as_ref(), g.as_ref(), c.as_ref(), eye(2).as_ref(), rn.as_ref(), None, &o),
            Err(control_rs::Error::Dimension(_))
        ));
    }
}

#[test]
fn lqe_symmetric_check() {
    let a = mat(&[&[-2.0, 1.0], &[0.0, -1.0]]).unwrap();
    let g = eye(2);
    let c = mat(&[&[1.0, 0.0]]).unwrap();
    let qn = mat(&[&[1.0, 1e-6], &[0.0, 1.0]]).unwrap();
    let rn = eye(1);
    let o = LqeOptions::default();
    assert!(lqe(a.as_ref(), g.as_ref(), c.as_ref(), qn.as_ref(), rn.as_ref(), None, &o).is_err());
    let loose = LqeOptions { symmetric_tol: Some((1e-3, 1e-3)), ..Default::default() };
    assert!(lqe(a.as_ref(), g.as_ref(), c.as_ref(), qn.as_ref(), rn.as_ref(), None, &loose).is_ok());
}

fn dsys() -> StateSpace {
    StateSpace::new_dt(
        mat(&[&[0.5, 0.1, 0.0, 0.0], &[0.0, 0.4, 0.2, 0.0], &[0.0, 0.0, -0.3, 0.1], &[0.1, 0.0, 0.0, 0.2]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0], &[0.5, 0.0], &[0.0, 0.3]]).unwrap(),
        mat(&[&[1.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 1.0, 0.0]]).unwrap(),
        Mat::zeros(2, 2),
        Timebase::Discrete(1.0),
    )
    .unwrap()
}

#[test]
fn estimator_iosys_discrete_structure() {
    let sys = dsys();
    let opts = EstimatorOptions { p0: Some(eye(4)), ..Default::default() };
    let est = create_estimator_iosystem(&sys, eye(2).as_ref(), eye(2).as_ref(), &opts).unwrap();
    assert_eq!(est.nstates(), 4 + 16);
    assert_eq!(est.input_labels(), ["y[0]", "y[1]", "u[0]", "u[1]"]);
    assert_eq!(est.output_labels()[0], "xhat[0]");
    assert_eq!(est.state_labels()[4], "P[0,0]");
    assert_eq!(est.state_labels()[5], "P[0,1]");
    // one step from P0 = I matches the Kalman filter recursion
    let mut x = vec![0.0; 20];
    for i in 0..4 {
        x[4 + 5 * i] = 1.0;
    }
    let u = [1.0, -1.0, 0.5, 0.2];
    let next = (est.updfcn.as_ref().unwrap())(0.0, &x, &u, &Params::new());
    let (a, c, b) = (&sys.a, &sys.c, &sys.b);
    let s = eye(2) + c * c.transpose();
    let l = a * c.transpose() * control_rs::linalg::inv(s.as_ref()).unwrap();
    let y = mat(&[&[1.0], &[-1.0]]).unwrap();
    let uc = mat(&[&[0.5], &[0.2]]).unwrap();
    let xh = b * &uc + &l * &y;
    for i in 0..4 {
        assert_close(next[i], xh[(i, 0)], 1e-12, 1e-14, "xhat");
    }
    let p = a * a.transpose() + b * b.transpose() - &l * c * a.transpose();
    for i in 0..4 {
        for j in 0..4 {
            assert_close(next[4 + 4 * i + j], p[(i, j)], 1e-12, 1e-14, "P");
        }
    }
    // correct = 0 turns off the correction
    let mut prm = Params::new();
    prm.insert("correct".into(), 0.0);
    let pred = (est.updfcn.as_ref().unwrap())(0.0, &x, &u, &prm);
    let xp = b * &uc;
    assert_close(pred[0], xp[(0, 0)], 1e-12, 1e-14, "prediction");
}

#[test]
fn estimator_iosys_ctime_converges() {
    let sys = StateSpace::new(
        mat(&[&[-1.0, 0.1], &[0.0, -2.0]]).unwrap(),
        mat(&[&[0.0], &[1.0]]).unwrap(),
        mat(&[&[1.0, 0.0]]).unwrap(),
        Mat::zeros(1, 1),
    )
    .unwrap();
    let (qn, rn) = (eye(1), eye(1));
    let est = create_estimator_iosystem(&sys, qn.as_ref(), rn.as_ref(), &EstimatorOptions::default()).unwrap();
    let (_, pf, _) = lqe_sys(&System::Ss(sys.clone()), qn.as_ref(), rn.as_ref(), None, &LqeOptions::default()).unwrap();
    // the steady-state covariance is an equilibrium of the estimator
    let mut x = vec![0.0; 6];
    for i in 0..2 {
        for j in 0..2 {
            x[2 + 2 * i + j] = pf[(i, j)];
        }
    }
    let d = (est.updfcn.as_ref().unwrap())(0.0, &x, &[0.0, 0.0], &Params::new());
    for v in &d[2..] {
        assert!(v.abs() < 1e-10, "dP = {v}");
    }
    // and P converges to it from P0 = I
    let t: Vec<f64> = (0..200).map(|k| k as f64 * 0.1).collect();
    let mut x0 = vec![0.0; 6];
    x0[2] = 1.0;
    x0[5] = 1.0;
    let r = input_output_response(&est, &t, &[vec![0.0], vec![0.0]], &x0, &IoResponseOptions::default()).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            let v = *r.states[2 + 2 * i + j].last().unwrap();
            assert_close(v, pf[(i, j)], 1e-3, 1e-6, "P(T)");
        }
    }
    assert!(sys.poles().unwrap().iter().all(|p| p.re < 0.0));
}

#[test]
fn estimator_errors() {
    let sys = dsys();
    let (qn, rn) = (eye(2), eye(2));
    let o = EstimatorOptions { c: Some(Mat::from_fn(2, 4, |i, j| if i == j { 1.0 } else { 0.0 })), ..Default::default() };
    assert!(create_estimator_iosystem(&sys, qn.as_ref(), rn.as_ref(), &o).unwrap_err().message().contains("output must be full state"));
    let fs = StateSpace::new_dt(sys.a.clone(), sys.b.clone(), eye(4), Mat::zeros(4, 2), Timebase::Discrete(1.0)).unwrap();
    let o = EstimatorOptions { c: Some(Mat::from_fn(1, 4, |_, j| if j == 0 { 1.0 } else { 0.0 })), ..Default::default() };
    assert!(create_estimator_iosystem(&fs, qn.as_ref(), rn.as_ref(), &o).unwrap_err().message().contains("output is the wrong size"));
    let withd = StateSpace::new_dt(sys.a.clone(), sys.b.clone(), sys.c.clone(), eye(2), Timebase::Discrete(1.0)).unwrap();
    assert!(matches!(
        create_estimator_iosystem(&withd, qn.as_ref(), rn.as_ref(), &EstimatorOptions::default()),
        Err(control_rs::Error::NotImplemented(_))
    ));
}

#[test]
fn white_noise_shape_and_stats() {
    let f = fixture("stochsys");
    let (i, e) = case(&f, "white_noise_shape");
    let n = num(&i["T_len"]) as usize;
    let t: Vec<f64> = (0..n).map(|k| k as f64).collect();
    let q = fx_mat(&i["Q"]);
    let v = white_noise(&t, q.as_ref(), 0.0).unwrap();
    let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    assert_eq!(vec![v.nrows(), v.ncols()], shape);
    // statistics (python test_white_noise): mean ~ 0, variance ~ Q/dt
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let t: Vec<f64> = (0..20000).map(|k| k as f64 * 0.5).collect();
    let q = mat(&[&[0.5, 0.1], &[0.1, 0.2]]).unwrap();
    let v = white_noise_with_rng(&t, q.as_ref(), 0.0, &mut rng).unwrap();
    let m = t.len() as f64;
    for a in 0..2 {
        let mean: f64 = (0..t.len()).map(|k| v[(a, k)]).sum::<f64>() / m;
        assert!(mean.abs() < 0.05);
        for b in 0..2 {
            let cov: f64 = (0..t.len()).map(|k| v[(a, k)] * v[(b, k)]).sum::<f64>() / m;
            assert!((cov - q[(a, b)] / 0.5).abs() < 0.05, "cov {cov}");
        }
    }
    let bad = mat(&[&[1.0, 2.0]]).unwrap();
    assert!(white_noise(&t, bad.as_ref(), 0.0).is_err());
    assert!(white_noise(&[0.0, 1.0, 3.0], q.as_ref(), 0.0).is_err());
}

#[test]
fn correlation_fixture() {
    let f = fixture("stochsys");
    let (i, e) = case(&f, "correlation_deterministic");
    let t = vec_f(&i["T"]);
    let x = fx_mat(&i["X"]);
    let (tau, r) = correlation(&t, x.as_ref(), None).unwrap();
    assert_vec_close(&tau, &vec_f(&e["tau"]), 1e-12, 1e-14, "tau");
    assert_vec_close(&r[0][0], &vec_f(&e["R"]), 1e-9, 1e-12, "R");
    let short = Mat::<f64>::zeros(1, 3);
    assert!(correlation(&t, short.as_ref(), None).is_err());
}

fn near_symmetric() -> Mat<f64> {
    mat(&[&[1.0, 0.2], &[0.2 + 1e-15, 1.0]]).unwrap()
}

#[test]
fn test_lqe_symmetric_kwargs() {
    let a = mat(&[&[-1.0, 0.0], &[0.0, -2.0]]).unwrap();
    let (g, c, rn) = (eye(2), eye(2), eye(2));
    let o = LqeOptions { method: Some("scipy".into()), ..Default::default() };
    let r = lqe(a.as_ref(), g.as_ref(), c.as_ref(), near_symmetric().as_ref(), rn.as_ref(), None, &o);
    assert!(matches!(r, Err(control_rs::Error::Argument(m)) if m.contains("symmetric")));
    let o = LqeOptions { symmetric_tol: Some((1e-12, 0.0)), ..o };
    assert!(lqe(a.as_ref(), g.as_ref(), c.as_ref(), near_symmetric().as_ref(), rn.as_ref(), None, &o).is_ok());
}

#[test]
fn test_dlqe_symmetric_kwargs() {
    let a = mat(&[&[0.5, 0.0], &[0.0, 0.4]]).unwrap();
    let (g, c, rn) = (eye(2), eye(2), eye(2));
    let o = LqeOptions { method: Some("scipy".into()), ..Default::default() };
    let r = dlqe(a.as_ref(), g.as_ref(), c.as_ref(), near_symmetric().as_ref(), rn.as_ref(), None, &o);
    assert!(matches!(r, Err(control_rs::Error::Argument(m)) if m.contains("symmetric")));
    let o = LqeOptions { symmetric_tol: Some((1e-12, 0.0)), ..o };
    assert!(dlqe(a.as_ref(), g.as_ref(), c.as_ref(), near_symmetric().as_ref(), rn.as_ref(), None, &o).is_ok());
}

/// python test_indices simulates the estimator with correct=False and
/// compares against the plant; here the same property is checked on the
/// estimator dynamics directly: with the correction off, d(xhat)/dt equals
/// A xhat + B[:, ctrl] u for every way of specifying the control and
/// disturbance inputs.
#[test]
fn test_indices() {
    use control_rs::iosys::{IndexItem::*, IndexSpec};
    let sys = StateSpace::new(
        mat(&[&[-1.0, 1.0, 0.0, 0.0], &[0.0, -2.0, 1.0, 0.0], &[0.0, 0.0, -3.0, 1.0], &[0.0, 0.0, 0.0, -4.0]]).unwrap(),
        mat(&[&[0.0, 0.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 0.1, 0.0], &[0.0, 0.0, 1.0, 0.0, 0.1]]).unwrap(),
        mat(&[&[1.0, 0.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 0.0]]).unwrap(),
        Mat::zeros(2, 5),
    )
    .unwrap();
    let names = |v: &[&str]| IndexSpec::List(v.iter().map(|s| Name(s.to_string())).collect());
    let idx = |v: &[usize]| IndexSpec::List(v.iter().map(|&i| Idx(i)).collect());
    let cases: Vec<(Option<IndexSpec>, Option<IndexSpec>, Vec<usize>)> = vec![
        (Some(idx(&[0, 1, 2])), None, vec![0, 1, 2]),
        (Some(IndexSpec::Count(3)), None, vec![0, 1, 2]),
        (None, Some(IndexSpec::Count(2)), vec![0, 1, 2]),
        (Some(idx(&[0, 1, 4])), None, vec![0, 1, 4]),
        (Some(names(&["u[0]", "u[1]", "u[4]"])), None, vec![0, 1, 4]),
        (Some(names(&["u[0]", "u[1]", "u[4]"])), Some(names(&["u[1]", "u[3]"])), vec![0, 1, 4]),
        (Some(idx(&[0, 1, 2])), Some(idx(&[3, 4])), vec![0, 1, 2]),
    ];
    let qn = |n: usize| eye(n);
    for (k, (ci, di, ctrl)) in cases.into_iter().enumerate() {
        let ndist = match (&ci, &di) {
            (_, Some(IndexSpec::List(v))) => v.len(),
            (_, Some(IndexSpec::Count(n))) => *n as usize,
            _ => 5 - ctrl.len(),
        };
        let o = EstimatorOptions { control_indices: ci, disturbance_indices: di, ..Default::default() };
        let est = create_estimator_iosystem(&sys, qn(ndist).as_ref(), eye(2).as_ref(), &o).unwrap();
        assert_eq!(est.ninputs(), 2 + ctrl.len(), "case {k}");
        let mut x = vec![0.0; 20];
        x[..4].copy_from_slice(&[0.3, -0.2, 0.5, 1.0]);
        for i in 0..4 {
            x[4 + 5 * i] = 1.0;
        }
        let mut u = vec![0.7, -0.4];
        u.extend((0..ctrl.len()).map(|i| (i as f64 + 1.0).sin()));
        let mut prm = Params::new();
        prm.insert("correct".into(), 0.0);
        let d = (est.updfcn.as_ref().unwrap())(0.0, &x, &u, &prm);
        for (i, di) in d.iter().take(4).enumerate() {
            let want: f64 = (0..4).map(|j| sys.a[(i, j)] * x[j]).sum::<f64>()
                + ctrl.iter().enumerate().map(|(m, &j)| sys.b[(i, j)] * u[2 + m]).sum::<f64>();
            assert_close(*di, want, 1e-12, 1e-14, &format!("case {k} xhat'[{i}]"));
        }
    }
}
