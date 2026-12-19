//! Port of the timebase, interconnection and matched-sampling tests of
//! python-control/control/tests/discrete_test.py (sampling-method tests are
//! in tests/dtime.rs).

#![allow(non_snake_case)]

mod common;

use common::*;
use control_rs::linalg::{c64, mat};
use control_rs::timeresp::*;
use control_rs::*;

use Timebase::{Continuous as C, Discrete as D, DiscreteUnspecified as T, Unspecified as N};

fn ssd(dt: Timebase) -> StateSpace {
    let m = |r: &[&[f64]]| mat(r).unwrap();
    StateSpace::new(m(&[&[-1.0, 0.5], &[0.0, -2.0]]), m(&[&[1.0], &[1.0]]), m(&[&[1.0, 0.0]]), m(&[&[0.0]])).unwrap().with_dt(dt)
}
fn mimo(dt: Timebase) -> StateSpace {
    let m = |r: &[&[f64]]| mat(r).unwrap();
    StateSpace::new(
        m(&[&[-3.0, 4.0, 2.0], &[-1.0, -3.0, 0.0], &[2.0, 5.0, 3.0]]),
        m(&[&[1.0, 4.0], &[-3.0, -3.0], &[-2.0, 1.0]]),
        m(&[&[4.0, 2.0, -3.0], &[1.0, 4.0, 3.0]]),
        m(&[&[-2.0, 4.0], &[0.0, 1.0]]),
    )
    .unwrap()
    .with_dt(dt)
}
fn tfd(den: &[f64], dt: Timebase) -> TransferFunction {
    tf_siso(&[1.0, 1.0], den, &IoOptions::default()).unwrap().with_dt(dt)
}

#[test]
fn test_CompatibleTimebases() {
    for (a, b) in [(N, N), (N, C), (D(0.1), N), (N, D(0.1)), (D(0.1), T), (T, D(0.1))] {
        assert!(common_timebase(a, b).is_ok(), "{a:?} {b:?}");
    }
    assert!(matches!(common_timebase(D(0.1), C), Err(Error::Value(_))));
    assert!(matches!(common_timebase(D(0.1), D(0.2)), Err(Error::Value(_))));
}

#[test]
fn test_SystemInitialization_and_CopyConstructor() {
    for dt in [N, C, D(0.1), D(0.2), T] {
        assert_eq!(ssd(dt).dt(), dt);
        assert_eq!(ssd(dt).clone().dt(), dt);
        assert_eq!(tfd(&[1.0, 2.0, 1.0], dt).dt(), dt);
    }
    let st = tf_siso(&[1.0], &[1.0], &IoOptions { dt: Some(D(0.1)), ..Default::default() }).unwrap();
    assert_eq!(st.dt(), D(0.1));
}

#[test]
fn test_timebase() {
    let s = |dt| ssd(dt);
    assert_eq!(timebase(None, true), None);
    assert_eq!(timebase(Some(&s(N)), false), None);
    assert_eq!(timebase(Some(&s(N)), true), None);
    assert_eq!(timebase(Some(&s(C)), true), Some(C));
    assert_eq!(timebase(Some(&s(D(0.1))), true), Some(D(0.1)));
    assert_eq!(timebase(Some(&tfd(&[1.0, 0.2, 0.1], D(0.2))), true), Some(D(0.2)));
    // python: strict=True returns dt=True as 1
    assert_eq!(timebase(Some(&s(T)), true), Some(D(1.0)));
}

#[test]
fn test_timebase_conversions() {
    let den = [1.0, 2.0, 3.0];
    let (tf1, tf2, tf3, tf4) = (tfd(&den, N), tfd(&den, C), tfd(&den, T), tfd(&den, D(0.1)));
    for (a, b, exp) in [(&tf1, &tf1, N), (&tf1, &tf2, C), (&tf1, &tf3, T), (&tf1, &tf4, D(0.1)), (&tf3, &tf4, D(0.1)), (&tf3, &tf3, T)] {
        for (x, y) in [(a, b), (b, a)] {
            assert_eq!(x.mul(y).unwrap().dt(), exp);
            assert_eq!(x.add(y).unwrap().dt(), exp);
            assert_eq!(x.feedback(y, -1.0).unwrap().dt(), exp);
        }
    }
    for (a, b) in [(&tf2, &tf3), (&tf2, &tf4)] {
        for (x, y) in [(a, b), (b, a)] {
            for r in [x.mul(y), x.add(y), x.feedback(y, -1.0)] {
                assert!(matches!(r, Err(Error::Value(m)) if m.contains("incompatible timebases")));
            }
        }
    }
}

#[test]
fn test_isdtime_isctime() {
    assert!(isdtime(None, false, None).unwrap());
    assert!(!isdtime(None, true, None).unwrap());
    assert!(isctime(None, None, false).unwrap());
    assert!(!isctime(None, None, true).unwrap());
    // (dt, isdtime, isdtime strict, isctime, isctime strict)
    for (dt, d, ds, c, cs) in [(N, true, false, true, false), (C, false, false, true, true), (D(0.1), true, true, false, false), (T, true, true, false, false)] {
        let s = ssd(dt);
        let t = tfd(&[1.0, 0.2, 0.1], dt);
        for sys in [&s as &dyn InputOutputSystem, &t] {
            assert_eq!(isdtime(Some(sys), false, None).unwrap(), d);
            assert_eq!(isdtime(Some(sys), true, None).unwrap(), ds);
            assert_eq!(isctime(Some(sys), None, false).unwrap(), c);
            assert_eq!(isctime(Some(sys), None, true).unwrap(), cs);
        }
    }
}

#[test]
fn test_Addition_Multiplication_Feedback() {
    let ok = [(N, D(0.1)), (N, C), (C, N), (D(0.1), N), (C, C), (D(0.1), D(0.1)), (D(0.1), T)];
    for (a, b) in ok {
        let (x, y) = (ssd(a), ssd(b));
        assert!(x.add(&y).is_ok() && x.mul(&y).is_ok() && x.feedback(&y, -1.0).is_ok());
        let (x, y) = (tfd(&[1.0, 0.2, 0.1], a), tfd(&[1.0, 0.2, 0.1], b));
        assert!(x.add(&y).is_ok() && x.mul(&y).is_ok() && x.feedback(&y, -1.0).is_ok());
    }
    for (a, b) in [(C, D(0.1)), (D(0.1), D(0.2))] {
        let (x, y) = (mimo(a), mimo(b));
        assert!(matches!(x.add(&y), Err(Error::Value(_))));
        assert!(matches!(x.mul(&y), Err(Error::Value(_))));
        assert!(matches!(x.feedback(&y, -1.0), Err(Error::Value(_))));
        let (x, y) = (tfd(&[1.0, 0.2, 0.1], a), tfd(&[1.0, 0.2, 0.1], b));
        assert!(matches!(x.add(&y), Err(Error::Value(_))));
        assert!(matches!(x.mul(&y), Err(Error::Value(_))));
        assert!(matches!(x.feedback(&y, -1.0), Err(Error::Value(_))));
    }
}

#[test]
fn test_Simulation() {
    let t: Vec<f64> = (0..100).map(|k| k as f64).collect();
    let u: Vec<f64> = t.iter().map(|v| v.sin()).collect();
    let s1 = System::Ss(ssd(D(1.0)));
    assert!(step_response(&s1, None, &Default::default()).is_ok());
    assert!(step_response(&s1, Some(&t), &Default::default()).is_ok());
    assert!(impulse_response(&s1, None, &Default::default()).is_ok());
    assert!(impulse_response(&s1, Some(&t), &Default::default()).is_ok());
    for dt in [D(1.0), D(0.5), T] {
        let o = ForcedResponseOptions { inputs: u.clone().into(), initial_state: 0.0.into(), return_states: Some(true), ..Default::default() };
        let tt: Vec<f64> = match dt {
            D(d) => t.iter().map(|v| v * d).collect(),
            _ => t.clone(),
        };
        let r = forced_response(&System::Ss(ssd(dt)), Some(&tt), &o).unwrap();
        assert_eq!(r.as_tuple().unwrap().2.unwrap().shape, vec![2, 100]);
    }
}

fn tf_of(s: &System) -> TransferFunction {
    match s {
        System::Tf(t) => t.clone(),
        _ => panic!("expected tf"),
    }
}

fn nearest(v: &[c64], z: c64) -> c64 {
    *v.iter().min_by(|a, b| (**a - z).norm().total_cmp(&(**b - z).norm())).unwrap()
}

#[test]
fn test_c2d_matched() {
    for (num, den) in [(vec![1.0], vec![1.0, 1.0]), (vec![1.0, 2.0], vec![1.0, 3.0]), (vec![1.0, 2.0], vec![3.0, 4.0, 5.0])] {
        let ct_ = tf_siso(&num, &den, &IoOptions::default()).unwrap();
        for dt in [0.1, 2.0] {
            for method in ["zoh", "bilinear", "matched"] {
                let d = tf_of(&sample_system(&System::Tf(ct_.clone()), dt, &SampleSystemOptions { method: method.into(), ..Default::default() }).unwrap());
                assert_eq!(d.dt(), D(dt));
                let g0 = ct_.eval_at(c64::new(0.0, 0.0)).unwrap()[(0, 0)];
                let g1 = d.eval_at(c64::new(1.0, 0.0)).unwrap()[(0, 0)];
                assert_close(g1.re, g0.re, 1e-9, 1e-12, "dc gain");
                assert_close(d.dcgain().unwrap()[(0, 0)], ct_.dcgain().unwrap()[(0, 0)], 1e-9, 1e-12, "dcgain");
                if method != "bilinear" {
                    let zp = d.poles().unwrap();
                    for p in ct_.poles().unwrap() {
                        let e = (p * dt).exp();
                        assert!((nearest(&zp, e) - e).norm() <= 1e-9 * e.norm(), "pole {method}");
                    }
                }
                if method == "matched" {
                    let zz = d.zeros().unwrap();
                    for z in ct_.zeros().unwrap() {
                        let e = (z * dt).exp();
                        assert!((nearest(&zz, e) - e).norm() <= 1e-9 * e.norm(), "zero");
                    }
                }
            }
        }
    }
}

#[test]
fn test_c2d_matched_origin() {
    let cases: [(&[f64], &[f64]); 7] = [
        (&[1.0], &[1.0, 0.0]),
        (&[1.0], &[1.0, 0.0, 0.0]),
        (&[2.0, 5.0], &[1.0, 0.0]),
        (&[1.0], &[1.0, 1.0, 0.0]),
        (&[1.0, 0.0], &[1.0, 2.0, 5.0]),
        (&[2.0, 0.0, 0.0], &[1.0, 3.0, 3.0, 1.0]),
        (&[1.0, 0.0], &[1.0, 0.0, 0.0]),
    ];
    for (num, den) in cases {
        for dt in [0.1, 0.5] {
            let c = tf_siso(num, den, &IoOptions::default()).unwrap();
            let d = tf_of(&sample_system(&System::Tf(c.clone()), dt, &SampleSystemOptions { method: "matched".into(), ..Default::default() }).unwrap());
            assert!(d.num[0][0].iter().chain(d.den[0][0].iter()).all(|v| v.is_finite()));
            let w = 1e-3 / dt;
            let gc = c.eval_at(c64::new(0.0, w)).unwrap()[(0, 0)].norm();
            let gd = d.eval_at(c64::new(0.0, w * dt).exp()).unwrap()[(0, 0)].norm();
            // python: np.isclose(rtol=1e-4)
            assert_close(gd, gc, 1e-4, 1e-8, "origin gain");
        }
    }
}

#[test]
fn test_c2d_matched_integrator() {
    for k in 1..=3usize {
        for dt in [0.1, 0.5, 2.0] {
            let mut den = vec![1.0];
            den.extend(std::iter::repeat_n(0.0, k));
            let c = tf_siso(&[1.0], &den, &IoOptions::default()).unwrap();
            let d = c.sample(dt, statesp::SampleMethod::Matched, None, None, false).unwrap();
            assert_vec_close(&d.num[0][0], &[dt.powi(k as i32)], 1e-7, 0.0, "num");
            let binom: Vec<f64> = match k {
                1 => vec![1.0, -1.0],
                2 => vec![1.0, -2.0, 1.0],
                _ => vec![1.0, -3.0, 3.0, -1.0],
            };
            assert_vec_close(&d.den[0][0], &binom, 1e-7, 0.0, "den");
        }
    }
}
