//! Port of the sampling tests of python-control/control/tests/discrete_test.py
//! (test_sample_system*, test_sample_ss, test_sample_tf) plus the
//! tests/fixtures/dtime.json cases.
//! Requirements: SRS-DTIME-001, SRS-DTIME-002.

mod common;

use common::*;
use control_rs::linalg::{Mat, eye, mat};
use control_rs::*;

fn opts(method: &str) -> SampleSystemOptions {
    SampleSystemOptions {
        method: method.into(),
        ..Default::default()
    }
}

fn ss_of(s: &System) -> StateSpace {
    match s {
        System::Ss(s) => s.clone(),
        _ => panic!("expected StateSpace"),
    }
}
fn tf_of(s: &System) -> TransferFunction {
    match s {
        System::Tf(s) => s.clone(),
        _ => panic!("expected TransferFunction"),
    }
}

#[test]
fn fixture_sample_system() {
    let f = fixture("dtime");
    for (name, c) in f.as_object().unwrap() {
        let i = &c["inputs"];
        let mut o = SampleSystemOptions::default();
        if let Some(m) = i.get("method") {
            o.method = m.as_str().unwrap().into();
        }
        if let Some(a) = i.get("alpha") {
            o.method = "gbt".into();
            o.alpha = Some(num(a));
        }
        if let Some(w) = i.get("prewarp_frequency") {
            o.method = "tustin".into();
            o.prewarp_frequency = Some(num(w));
        }
        let ts = num(&i["Ts"]);
        if let Some(e) = c["expected"].get("sys") {
            let r = ss_of(&sample_system(&System::Ss(fx_ss(&i["sys"])), ts, &o).unwrap());
            let e = fx_ss(e);
            assert_mat_close(&r.a, &e.a, RTOL, ATOL, name);
            assert_mat_close(&r.b, &e.b, RTOL, ATOL, name);
            assert_mat_close(&r.c, &e.c, RTOL, ATOL, name);
            assert_mat_close(&r.d, &e.d, RTOL, ATOL, name);
            assert_eq!(r.dt(), Timebase::Discrete(ts));
        } else {
            let r = tf_of(&c2d(&System::Tf(fx_tf(&i["sys"])), ts, &o).unwrap());
            assert_tf_close(&r, &fx_tf(&c["expected"]["tf"]), RTOL, ATOL, name);
        }
    }
}

fn siso_ss(dt: Timebase) -> StateSpace {
    StateSpace::new_dt(
        mat(&[&[-1., 1., 0.], &[-2., -3., 0.5], &[0., 0., -4.]]).unwrap(),
        mat(&[&[0.], &[1.], &[1.]]).unwrap(),
        mat(&[&[1., 0., 2.]]).unwrap(),
        mat(&[&[0.]]).unwrap(),
        dt,
    )
    .unwrap()
}

fn mimo_ss(dt: Timebase) -> StateSpace {
    StateSpace::new_dt(
        mat(&[&[-3., 4., 2.], &[-1., -3., 0.], &[2., 5., 3.]]).unwrap(),
        mat(&[&[1., 4.], &[-3., -3.], &[-2., 1.]]).unwrap(),
        mat(&[&[4., 2., -3.], &[1., 4., 3.]]).unwrap(),
        mat(&[&[-2., 4.], &[0., 1.]]).unwrap(),
        dt,
    )
    .unwrap()
}

fn siso_tf(num: &[f64], den: &[f64], dt: Timebase) -> TransferFunction {
    TransferFunction::siso(num.to_vec(), den.to_vec(), dt).unwrap()
}

#[test]
fn test_sample_system() {
    let systems: Vec<System> = vec![
        siso_tf(&[1., 1.], &[1., 2., 1.], Timebase::Unspecified).into(),
        siso_tf(&[1., 1.], &[1., 0.2, 1.], Timebase::Continuous).into(),
        siso_ss(Timebase::Unspecified).into(),
        siso_ss(Timebase::Continuous).into(),
        mimo_ss(Timebase::Unspecified).into(),
        mimo_ss(Timebase::Continuous).into(),
    ];
    for s in &systems {
        for m in ["zoh", "bilinear", "euler", "backward_diff"] {
            let d = sample_system(s, 1.0, &opts(m)).unwrap();
            assert_eq!(d.dt(), Timebase::Discrete(1.0));
        }
    }
    for s in &systems[..2] {
        let d = sample_system(s, 1.0, &opts("matched")).unwrap();
        assert_eq!(d.dt(), Timebase::Discrete(1.0));
    }
}

#[test]
fn test_sample_system_prewarp() {
    let plants: Vec<System> = vec![
        siso_ss(Timebase::Continuous).into(),
        siso_tf(&[1., 1.], &[1., 0.2, 1.], Timebase::Continuous).into(),
    ];
    for plant in &plants {
        for wwarp in [0.1, 1.0, 3.0] {
            for ts in [0.1, 1.0] {
                for m in ["bilinear", "tustin", "gbt"] {
                    let o = SampleSystemOptions {
                        method: m.into(),
                        alpha: (m == "gbt").then_some(0.5),
                        prewarp_frequency: Some(wwarp),
                        ..Default::default()
                    };
                    let fr = plant.eval_at(c64::new(0.0, wwarp)).unwrap()[(0, 0)];
                    for d in [
                        sample_system(plant, ts, &o).unwrap(),
                        c2d(plant, ts, &o).unwrap(),
                    ] {
                        let z = c64::new(0.0, wwarp * ts).exp();
                        let frd = d.eval_at(z).unwrap()[(0, 0)];
                        assert!((fr - frd).norm() < 1e-6, "{m} {wwarp} {ts}");
                    }
                }
            }
        }
    }
}

#[test]
fn test_sample_system_errors() {
    let sd = siso_ss(Timebase::Discrete(0.1));
    assert!(matches!(
        sample_system(&sd.clone().into(), 1.0, &opts("zoh")),
        Err(Error::Value(_))
    ));
    let td = siso_tf(&[1.], &[1., 1.], Timebase::Discrete(0.1));
    assert!(matches!(
        sample_system(&td.into(), 1.0, &opts("zoh")),
        Err(Error::Value(_))
    ));
    assert!(matches!(
        sample_system(&siso_ss(Timebase::Unspecified).into(), 1.0, &opts("unknown")),
        Err(Error::Value(_))
    ));
}

#[test]
fn test_sample_ss() {
    let sys1 = StateSpace::new_dt(
        mat(&[&[0., 1.], &[0., 0.]]).unwrap(),
        mat(&[&[0.], &[1.]]).unwrap(),
        mat(&[&[1., 0.]]).unwrap(),
        mat(&[&[0.]]).unwrap(),
        Timebase::Continuous,
    )
    .unwrap();
    let sys2 = StateSpace::new_dt(
        mat(&[&[0., 0.], &[1., 0.]]).unwrap(),
        mat(&[&[1.], &[0.]]).unwrap(),
        mat(&[&[0., 1.]]).unwrap(),
        mat(&[&[0.]]).unwrap(),
        Timebase::Continuous,
    )
    .unwrap();
    for sys in [sys1, sys2] {
        for h in [0.1, 0.5, 1.0, 2.0] {
            let ad: Mat<f64> = eye(2) + &sys.a * h;
            let bd: Mat<f64> = &sys.b * h + (&sys.a * &sys.b) * (0.5 * h * h);
            let d = ss_of(&sample_system(&sys.clone().into(), h, &opts("zoh")).unwrap());
            assert_mat_close(&d.a, &ad, 1e-9, 1e-9, "A");
            assert_mat_close(&d.b, &bd, 1e-9, 1e-9, "B");
            assert_mat_close(&d.c, &sys.c, 1e-9, 1e-9, "C");
            assert_mat_close(&d.d, &sys.d, 1e-9, 1e-9, "D");
            assert_eq!(d.dt(), Timebase::Discrete(h));
        }
    }
}

#[test]
fn test_sample_tf() {
    let sys = siso_tf(&[1.], &[1., 0., 0.], Timebase::Continuous);
    for h in [0.1, 0.5, 1.0, 2.0] {
        let d = tf_of(&sample_system(&sys.clone().into(), h, &opts("zoh")).unwrap());
        assert_eq!(d.dt(), Timebase::Discrete(h));
        let num = strip(&d.num[0][0], 1e-12);
        assert_vec_close(&num, &[0.5 * h * h, 0.5 * h * h], 1e-7, 1e-7, "num");
        assert_vec_close(&d.den[0][0], &[1., -2., 1.], 1e-7, 1e-7, "den");
    }
}
