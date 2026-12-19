//! Port of python-control/control/tests/freqresp_test.py (computational parts).
//! Requirements: SRS-LTI-005, SRS-FREQPLOT-001.

mod common;
use common::*;
use control_rs::freqplot::*;
use control_rs::linalg::{c64, linspace, logspace, mat};
use control_rs::lti::{FrequencyResponseOptions, frequency_response};
use control_rs::{IoOptions, Lti, StateSpace, System, Timebase, TransferFunction, tf_siso};
use std::f64::consts::PI;

fn tf(n: &[f64], d: &[f64]) -> TransferFunction {
    tf_siso(n, d, &IoOptions::default()).unwrap()
}

fn ss_siso() -> StateSpace {
    StateSpace::new(
        mat(&[&[1.0, 1.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[0.0], &[1.0]]).unwrap(),
        mat(&[&[1.0, 0.0]]).unwrap(),
        mat(&[&[0.0]]).unwrap(),
    )
    .unwrap()
}

/// Frequency response must equal direct evaluation at s = jw.
fn check_resp(sys: &dyn Lti, w: &[f64]) {
    let r = sys.frequency_response(w).unwrap();
    for (k, x) in w.iter().enumerate() {
        let e = sys.eval_at(c64::new(0.0, *x)).unwrap();
        for i in 0..e.nrows() {
            for j in 0..e.ncols() {
                assert!((r.fresp[i][j][k] - e[(i, j)]).norm() <= 1e-9 * e[(i, j)].norm() + 1e-12);
            }
        }
    }
}

#[test]
fn test_freqresp_siso() {
    check_resp(&ss_siso(), &linspace(10e-2, 10e2, 1000));
}

#[test]
fn test_freqresp_mimo() {
    let s = StateSpace::new(
        mat(&[&[1.0, 1.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[1.0, 0.0]]).unwrap(),
        mat(&[&[0.0, 0.0]]).unwrap(),
    )
    .unwrap();
    let w = linspace(10e-2, 10e2, 1000);
    check_resp(&s, &w);
    let t = control_rs::ss2tf(&s, &IoOptions::default()).unwrap();
    let (a, b) = (s.frequency_response(&w).unwrap(), t.frequency_response(&w).unwrap());
    for j in 0..2 {
        assert_cvec_close(&a.fresp[0][j], &b.fresp[0][j], 1e-8, 1e-12, "ss vs tf");
    }
}

#[test]
fn test_doubleint() {
    let s: System = StateSpace::new(
        mat(&[&[0.0, 1.0], &[0.0, 0.0]]).unwrap(),
        mat(&[&[0.0], &[1.0]]).unwrap(),
        mat(&[&[1.0, 0.0]]).unwrap(),
        mat(&[&[0.0]]).unwrap(),
    )
    .unwrap()
    .into();
    let d = bode_data(&[s], &Default::default()).unwrap();
    // 1/s^2: magnitude 1/w^2, phase -pi
    for (k, w) in d[0].omega.iter().enumerate() {
        assert_close(d[0].mag[0][0][k], 1.0 / (w * w), 1e-9, 0.0, "mag");
        assert_close(d[0].phase[0][0][k], -PI, 1e-9, 1e-12, "phase");
    }
}

#[test]
fn test_discrete() {
    let a = mat(&[&[-3., 4., 2.], &[-1., -3., 0.], &[2., 5., 3.]]).unwrap();
    let b = mat(&[&[1., 4.], &[-3., -3.], &[-2., 1.]]).unwrap();
    let c = mat(&[&[4., 2., -3.], &[1., 4., 3.]]).unwrap();
    let d = mat(&[&[-2., 4.], &[0., 1.]]).unwrap();
    for dt in [Timebase::from_f64(0.1).unwrap(), Timebase::DiscreteUnspecified] {
        let ts = dt.sampling_time().unwrap_or(1.0);
        let w: Vec<f64> = linspace(10e-4, 0.99, 100).iter().map(|x| x * PI / ts).collect();
        let mimo = StateSpace::new(a.clone(), b.clone(), c.clone(), d.clone()).unwrap().with_dt(dt);
        let t = tf(&[2.0, 1.0], &[2.0, 1.0, 1.0]).with_dt(dt);
        for sys in [System::from(mimo), System::from(t.clone())] {
            let r = sys.frequency_response(&w).unwrap();
            for (k, x) in w.iter().enumerate() {
                let e = sys.eval_at(c64::from_polar(1.0, x * ts)).unwrap();
                assert!((r.fresp[0][0][k] - e[(0, 0)]).norm() < 1e-9 * (1.0 + e[(0, 0)].norm()));
            }
        }
        // bode on the discrete SISO system: range limited to Nyquist frequency
        let bd = bode_data(&[t.into()], &Default::default()).unwrap();
        assert!(bd[0].omega.iter().all(|x| *x <= PI / ts));
    }
}

#[test]
fn test_initial_phase() {
    // (denominator order, initial_phase deg, default phase, expected phase)
    let cases = [
        (1, None, -PI / 2.0, -PI / 2.0),
        (1, Some(180.0), -PI / 2.0, 3.0 * PI / 2.0),
        (2, None, -PI, -PI),
        (2, Some(180.0), -PI, PI),
        (3, None, -1.5 * PI, -1.5 * PI),
        (3, Some(180.0), -1.5 * PI, PI / 2.0),
        (4, None, 0.0, 0.0),
        (4, Some(180.0), 0.0, 0.0),
        (4, Some(-360.0), 0.0, -2.0 * PI),
    ];
    for (n, ip, def, exp) in cases {
        let mut den = vec![0.0; n + 1];
        den[0] = 1.0;
        let sys: System = tf(&[1.0], &den).into();
        let d = bode_data(std::slice::from_ref(&sys), &Default::default()).unwrap();
        assert!((d[0].phase[0][0][0] - def).abs() < 0.1, "default n={n}");
        let o = BodePlotOptions { initial_phase: ip, ..Default::default() };
        let d = bode_data(std::slice::from_ref(&sys), &o).unwrap();
        assert!((d[0].phase[0][0][0] - exp).abs() < 0.1, "initial n={n} {ip:?}");
        if let Some(p) = ip {
            let o = BodePlotOptions { initial_phase: Some(p.to_radians()), deg: Some(false), ..Default::default() };
            let d = bode_data(&[sys], &o).unwrap();
            assert!((d[0].phase[0][0][0] - exp).abs() < 0.1, "rad n={n}");
        }
    }
}

#[test]
fn test_phase_wrap() {
    let cases = [
        (1, WrapPhase::Unwrap, -PI / 2.0, 0.0),
        (1, WrapPhase::Wrap, -PI, PI),
        (1, WrapPhase::At(-270.0), -1.5 * PI, PI / 2.0),
        (3, WrapPhase::Unwrap, -1.5 * PI, 0.0),
        (3, WrapPhase::Wrap, -PI, PI),
        (3, WrapPhase::At(-270.0), -1.5 * PI, PI / 2.0),
        (5, WrapPhase::Wrap, -PI, PI),
        (5, WrapPhase::At(-270.0), -1.5 * PI, PI / 2.0),
    ];
    for (n, wrap, lo, hi) in cases {
        let mut den = vec![0.0; n + 1];
        den[0] = 1.0;
        let o = BodePlotOptions { wrap_phase: Some(wrap), ..Default::default() };
        let d = bode_data(&[tf(&[1.0], &den).into()], &o).unwrap();
        let p = &d[0].phase[0][0];
        assert!(p.iter().all(|x| *x >= lo - 1e-12 && *x <= hi + 1e-12), "n={n} {wrap:?}");
    }
}

#[test]
fn test_phase_wrap_multiple_systems() {
    let one = c64::new(1.0, 0.0);
    let sys: System = control_rs::zpk(&[], &[one, one], 1.0, &IoOptions::default()).unwrap().into();
    for list in [vec![sys.clone()], vec![sys.clone(), sys]] {
        for d in bode_data(&list, &Default::default()).unwrap() {
            assert!(d.phase[0][0].iter().all(|p| *p >= -2.0 * PI && *p <= -PI));
        }
    }
}

#[test]
fn test_freqresp_warn_infinite() {
    let fin = tf(&[1.0], &[1.0, 0.01]);
    let inf = tf(&[1.0], &[1.0, 0.01, 0.0]);
    let z = c64::new(0.0, 0.0);
    assert_close(fin.eval_at(z).unwrap()[(0, 0)].re, 100.0, 1e-12, 0.0, "finite tf");
    let v = inf.eval_at(z).unwrap()[(0, 0)];
    assert!(v.re == f64::INFINITY && v.im.is_nan(), "tf at pole: {v}");
    let fin = control_rs::tf2ss(&fin, &IoOptions::default()).unwrap();
    assert_close(fin.eval_at(z).unwrap()[(0, 0)].re, 100.0, 1e-12, 0.0, "finite ss");
    let inf = control_rs::tf2ss(&inf, &IoOptions::default()).unwrap();
    let v = inf.eval_at(z).unwrap()[(0, 0)];
    assert!(v.re == f64::INFINITY && v.im.is_nan(), "ss at pole: {v}");
}

#[test]
fn test_dcgain_consistency() {
    let z = c64::new(0.0, 0.0);
    let t = tf(&[1.0], &[1.0, 0.0]);
    let s = control_rs::tf2ss(&t, &IoOptions::default()).unwrap();
    assert!(t.poles().unwrap().contains(&z) && s.poles().unwrap().contains(&z));
    for v in [t.eval_at(z).unwrap()[(0, 0)], s.eval_at(z).unwrap()[(0, 0)]] {
        assert!(v.re == f64::INFINITY && v.im.is_nan());
    }
    assert_eq!(t.dcgain().unwrap()[(0, 0)], f64::INFINITY);
    assert_eq!(s.dcgain().unwrap()[(0, 0)], f64::INFINITY);
    // pole and zero at the origin
    let t = tf(&[1.0, 0.0], &[1.0, 0.0]);
    let v = t.eval_at(z).unwrap()[(0, 0)];
    assert!(v.re.is_nan() && v.im.is_nan());
    assert!(t.dcgain().unwrap()[(0, 0)].is_nan());
    // pole on the imaginary axis with complex numerator
    let t = tf(&[1.0, 1.0], &[1.0, 0.0, 1.0]);
    let v = t.eval_at(c64::new(0.0, 1.0)).unwrap()[(0, 0)];
    assert!(v.re == f64::INFINITY && v.im == f64::INFINITY, "{v}");
    let s = control_rs::tf2ss(&t, &IoOptions::default()).unwrap();
    let v = s.eval_at(c64::new(0.0, 1.0)).unwrap()[(0, 0)];
    assert!(!v.is_finite() || v.norm() > 1e15);
    assert_close(t.dcgain().unwrap()[(0, 0)], 1.0, 1e-12, 0.0, "dc tf");
    assert_close(s.dcgain().unwrap()[(0, 0)], 1.0, 1e-12, 0.0, "dc ss");
    // signed DC gain
    let t = tf(&[-1.0], &[1.0, 1.0]);
    assert_close(t.dcgain().unwrap()[(0, 0)], -1.0, 1e-12, 0.0, "signed");
    let s = control_rs::tf2ss(&t, &IoOptions::default()).unwrap();
    assert_close(s.dcgain().unwrap()[(0, 0)], -1.0, 1e-12, 0.0, "signed ss");
}

#[test]
fn test_singular_values_plot() {
    let d2 = mat(&[&[0.0, 0.0], &[0.0, 0.0]]).unwrap();
    let b = mat(&[&[87.8 / 75.0, -86.4 / 75.0], &[108.2 / 75.0, -109.6 / 75.0]]).unwrap();
    let a = mat(&[&[-1.0 / 75.0, 0.0], &[0.0, -1.0 / 75.0]]).unwrap();
    let ct = StateSpace::new(a, b, control_rs::linalg::eye(2), d2.clone()).unwrap();
    let dt = StateSpace::new(
        mat(&[&[0.98675516, 0.0], &[0.0, 0.98675516]]).unwrap(),
        mat(&[&[1.16289679, -1.14435402], &[1.43309149, -1.45163427]]).unwrap(),
        control_rs::linalg::eye(2),
        d2,
    )
    .unwrap()
    .with_dt(Timebase::from_f64(1.0).unwrap());
    let siso = StateSpace::new(
        mat(&[&[-1.0 / 75.0]]).unwrap(),
        mat(&[&[1.0 / 75.0]]).unwrap(),
        mat(&[&[87.8]]).unwrap(),
        mat(&[&[0.0]]).unwrap(),
    )
    .unwrap();
    let miso = StateSpace::new(
        mat(&[&[-1.0 / 75.0]]).unwrap(),
        mat(&[&[87.8 / 75.0, -86.4 / 75.0]]).unwrap(),
        mat(&[&[1.0]]).unwrap(),
        mat(&[&[0.0, 0.0]]).unwrap(),
    )
    .unwrap();
    let simo = StateSpace::new(
        mat(&[&[-1.0 / 75.0]]).unwrap(),
        mat(&[&[1.0 / 75.0]]).unwrap(),
        mat(&[&[87.8], &[108.2]]).unwrap(),
        mat(&[&[0.0], &[0.0]]).unwrap(),
    )
    .unwrap();
    let cases: Vec<(StateSpace, Vec<f64>, Vec<Vec<f64>>)> = vec![
        (ct, vec![0.0, 0.01], vec![vec![197.20868123, 157.76694498], vec![1.39141948, 1.11313558]]),
        (miso, vec![0.0, 0.01], vec![vec![123.1819792, 98.54558336]]),
        (simo, vec![0.0, 0.01], vec![vec![139.34159465, 111.47327572]]),
        (siso, vec![0.0, 0.01], vec![vec![87.8, 70.24]]),
        (
            dt,
            vec![0.0, 0.001, 0.01],
            vec![vec![197.20865428, 196.6563423, 157.76758858], vec![1.39141936, 1.38752248, 1.11314018]],
        ),
    ];
    // python passes numpy arrays (evaluation points); a two-element Rust
    // vector means frequency limits, so each point is evaluated on its own.
    for (sys, w, sig) in cases {
        let sys: System = sys.into();
        for (k, x) in w.iter().enumerate() {
            let r = singular_values_response(
                std::slice::from_ref(&sys),
                &SingularValuesOptions { omega: Some(vec![*x]), ..Default::default() },
            )
            .unwrap();
            for (i, row) in sig.iter().enumerate() {
                // python reference values are printed to 8 decimals (assert_almost_equal)
                assert_close(r[0].fresp[i][0][0].re, row[k], 0.0, 1e-7, "sigma");
            }
        }
    }
}

#[test]
fn test_freqresp_omega_limits() {
    let sys = control_rs::rss(4, 1, 1, &Default::default()).unwrap();
    let r0 = frequency_response(&sys, &Default::default()).unwrap();
    let (a, b) = (r0.omega[0], *r0.omega.last().unwrap());
    let r1 = frequency_response(&sys, &FrequencyResponseOptions { omega_limits: Some((a, b)), ..Default::default() }).unwrap();
    assert_eq!(r0.omega, r1.omega);
    let r2 = frequency_response(&sys, &FrequencyResponseOptions { omega: Some(vec![a, b]), ..Default::default() }).unwrap();
    assert_eq!(r0.omega, r2.omega);
    assert!(r2.omega.len() > 100);
    let _ = logspace;
}
