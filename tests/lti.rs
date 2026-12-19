//! Port of python-control/control/tests/lti_test.py fixture cases
//! (tests/fixtures/lti.json).
//! Requirements: SRS-LTI-001..009.

mod common;

use common::*;
use control_rs::linalg::c64;
use control_rs::lti::FrequencyResponseOptions;
use control_rs::*;

#[test]
fn fixture_lti_functions() {
    let f = fixture("lti");
    let (i, e) = case(&f, "poles_ss");
    let s = fx_ss(&i["sys"]);
    assert_cvec_close(
        &sorted(poles(&s).unwrap()),
        &vec_c(&e["poles"]),
        1e-12,
        1e-12,
        "poles",
    );
    let (i, e) = case(&f, "zeros_tf");
    assert_cvec_close(
        &sorted(zeros(&fx_tf(&i["sys"])).unwrap()),
        &vec_c(&e["zeros"]),
        1e-12,
        1e-12,
        "zeros",
    );
    let (i, e) = case(&f, "issiso");
    assert_eq!(
        issiso(Some(&fx_ss(&i["sys"])), false).unwrap(),
        e["value"].as_bool().unwrap()
    );
    let (i, e) = case(&f, "dcgain_tf");
    assert_mat_close(
        &dcgain(&fx_tf(&i["sys"])).unwrap(),
        &fx_mat_any(&e["dcgain"]),
        RTOL,
        ATOL,
        "dcgain",
    );
    let (i, e) = case(&f, "evalfr_tf");
    let v = evalfr(&fx_tf(&i["sys"]), cnum(&i["s"])).unwrap()[(0, 0)];
    assert_cvec_close(&[v], &[cnum(&e["value"])], RTOL, ATOL, "evalfr");
    let (i, e) = case(&f, "damp_tf");
    let (wn, zeta, _) = damp(&fx_tf(&i["sys"]), false).unwrap();
    assert_vec_close(&wn, &vec_f(&e["wn"]), 1e-12, 1e-12, "wn");
    assert_vec_close(&zeta, &vec_f(&e["zeta"]), 1e-12, 1e-12, "zeta");
    for name in ["bandwidth_tf", "bandwidth_first_order"] {
        let (i, e) = case(&f, name);
        let sys: Box<dyn Lti> = if i["sys"].get("A").is_some() {
            Box::new(fx_ss(&i["sys"]))
        } else {
            Box::new(fx_tf(&i["sys"]))
        };
        // root bracketing (scipy bisect xtol 2e-12)
        assert_close(
            bandwidth(sys.as_ref(), -3.0).unwrap(),
            num(&e["bandwidth"]),
            1e-9,
            1e-10,
            name,
        );
    }
    let (i, e) = case(&f, "frequency_response_tf");
    let opts = FrequencyResponseOptions {
        omega: Some(vec_f(&i["omega"])),
        ..Default::default()
    };
    let r = frequency_response(&fx_tf(&i["sys"]), &opts).unwrap();
    let mag: Vec<f64> = r.fresp[0][0].iter().map(|z| z.norm()).collect();
    let ph: Vec<f64> = r.fresp[0][0].iter().map(|z| z.arg()).collect();
    assert_vec_close(&mag, &vec_f(&e["magnitude"]), RTOL, ATOL, "mag");
    assert_vec_close(&ph, &vec_f(&e["phase"]), RTOL, ATOL, "phase");
    assert_vec_close(&r.omega, &vec_f(&e["omega"]), RTOL, ATOL, "omega");
}

fn fx_mat_any(v: &serde_json::Value) -> control_rs::linalg::Mat<f64> {
    if v.is_array() {
        fx_mat(v)
    } else {
        control_rs::linalg::Mat::from_fn(1, 1, |_, _| num(v))
    }
}

#[test]
fn test_bandwidth_errors_and_static() {
    let k = TransferFunction::siso(vec![2.0], vec![1.0], Timebase::Continuous).unwrap();
    assert!(bandwidth(&k, -3.0).unwrap().is_infinite());
    let g = TransferFunction::siso(vec![1.0], vec![1.0, 1.0], Timebase::Continuous).unwrap();
    assert!(bandwidth(&g, 3.0).is_err());
    let mimo = TransferFunction::new(
        vec![vec![vec![1.0], vec![1.0]]],
        vec![vec![vec![1.0, 1.0], vec![1.0, 2.0]]],
    )
    .unwrap();
    assert!(bandwidth(&mimo, -3.0).is_err());
}

#[test]
fn test_system_enum_and_timebase() {
    let g = TransferFunction::siso(vec![1.0], vec![1.0, 1.0], Timebase::Continuous).unwrap();
    let s = System::from(g.clone());
    assert_eq!(s.to_ss().unwrap().nstates(), 1);
    assert!(isctime(Some(&g), None, true).unwrap());
    assert!(!isdtime(Some(&g), true, None).unwrap());
    assert_eq!(
        common_timebase(Timebase::Unspecified, Timebase::Discrete(0.1)).unwrap(),
        Timebase::Discrete(0.1)
    );
    assert!(common_timebase(Timebase::Continuous, Timebase::Discrete(0.1)).is_err());
    let r = g.call(&[c64::new(0.0, 1.0)]).unwrap();
    assert!((r[0][(0, 0)] - c64::new(0.5, -0.5)).norm() < 1e-15);
}

// ---- lti_test.py ports (W2-G2) ----

fn tfs(n: &[f64], d: &[f64]) -> TransferFunction {
    TransferFunction::siso(n.to_vec(), d.to_vec(), Timebase::Continuous).unwrap()
}

fn ss1(a: f64, b: f64, c: f64, d: f64) -> StateSpace {
    let m = |x: f64| control_rs::linalg::mat(&[&[x]]).unwrap();
    StateSpace::new(m(a), m(b), m(c), m(d)).unwrap()
}

fn tf_mimo() -> TransferFunction {
    TransferFunction::new(
        vec![vec![vec![-1., 41.], vec![1.]], vec![vec![1., 2.], vec![3., 4.]]],
        vec![vec![vec![1., 10.], vec![1., 20.]], vec![vec![1., 30.], vec![1., 40.]]],
    )
    .unwrap()
}

#[test]
fn test_poles() {
    let t = tfs(&[126.], &[-1., 42.]);
    let s = ss1(42., 1., 1., 0.);
    for p in [t.poles().unwrap(), poles(&t).unwrap(), s.poles().unwrap(), poles(&s).unwrap()] {
        assert_cvec_close(&p, &[c64::new(42., 0.)], RTOL, ATOL, "poles");
    }
}

#[test]
fn test_zeros() {
    // tf(126, [-1, 42]) has no zeros; python compares an empty array with 42
    let t = tfs(&[126.], &[-1., 42.]);
    assert!(t.zeros().unwrap().is_empty() && zeros(&t).unwrap().is_empty());
    let s = ss1(42., 1., 1., 0.);
    assert!(s.zeros().unwrap().is_empty() && zeros(&s).unwrap().is_empty());
}

#[test]
fn test_issiso() {
    assert!(issiso(None, false).unwrap());
    assert!(matches!(issiso(None, true), Err(Error::Value(_))));
    let t = tfs(&[-1., 42.], &[1., 10.]);
    assert!(issiso(Some(&t), false).unwrap() && issiso(Some(&t), true).unwrap());
    let s = tf2ss(&t, &IoOptions::default()).unwrap();
    assert!(issiso(Some(&s), false).unwrap() && issiso(Some(&s), true).unwrap());
}

#[test]
fn test_issiso_mimo() {
    let t = tf_mimo();
    assert!(!issiso(Some(&t), false).unwrap() && !issiso(Some(&t), true).unwrap());
    let s = tf2ss(&t, &IoOptions::default()).unwrap();
    assert!(!issiso(Some(&s), false).unwrap() && !issiso(Some(&s), true).unwrap());
}

#[test]
fn test_damp() {
    let (zeta, wn): (f64, f64) = (0.1, 42.);
    let p = c64::new(-wn * zeta, wn * (1. - zeta * zeta).sqrt());
    let sys = tfs(&[1.], &[1., 2. * zeta * wn, wn * wn]);
    for (w, z, pp) in [sys.damp().unwrap(), damp(&sys, false).unwrap()] {
        assert_vec_close(&w, &[wn, wn], 1e-7, 0.0, "wn");
        assert_vec_close(&z, &[zeta, zeta], 1e-7, 0.0, "zeta");
        assert_cvec_close(&sorted(pp), &sorted(vec![p, p.conj()]), 1e-7, 0.0, "p");
    }
    let dt = 0.001;
    let opts = control_rs::dtime::SampleSystemOptions { method: "matched".into(), ..Default::default() };
    let sd = c2d(&System::Tf(sys), dt, &opts).unwrap();
    let pz = (p * dt).exp();
    let (w, z, pp) = damp(sd.as_lti(), false).unwrap();
    // python: assert_almost_equal (decimal 7)
    assert_vec_close(&w, &[wn, wn], 0.0, 1e-7, "wn dt");
    assert_vec_close(&z, &[zeta, zeta], 0.0, 1e-7, "zeta dt");
    assert_cvec_close(&sorted(pp), &sorted(vec![pz, pz.conj()]), 0.0, 1e-7, "p dt");
    // negative real discrete pole
    let s2 = TransferFunction::siso(vec![1.], vec![1., 0.2], Timebase::Discrete(dt)).unwrap();
    let (w2, z2, p2) = s2.damp().unwrap();
    // p = -wn zeta + j wn sqrt(1 - zeta^2) with a complex square root
    let ps = c64::new(-w2[0] * z2[0], 0.) + c64::new(0., w2[0]) * c64::new(1. - z2[0] * z2[0], 0.).sqrt();
    let pzz = (ps * dt).exp();
    assert!((p2[0] - pzz).norm() < 1e-7, "{} vs {}", p2[0], pzz);
}

#[test]
fn test_dcgain() {
    let t = tfs(&[84.], &[1., 2.]);
    assert_close(t.dcgain().unwrap()[(0, 0)], 42., RTOL, ATOL, "dc");
    assert_close(dcgain(&t).unwrap()[(0, 0)], 42., RTOL, ATOL, "dc");
}

#[test]
fn test_bandwidth() {
    let s1 = tfs(&[0.1], &[1., 0.1]);
    // matlab references, python checks rtol 1e-7
    assert_close(bandwidth(&s1, -3.0).unwrap(), 0.099762834511098, 1e-7, 0.0, "bw1");
    let sd1 = TransferFunction::siso(vec![0.1, 0.], vec![1., -0.9], Timebase::Discrete(1.0)).unwrap();
    assert_close(bandwidth(&sd1, -3.0).unwrap(), 0.105207775532932, 1e-7, 0.0, "bwd");
    let s2 = s1.mul(&tfs(&[1.], &[1., 0.002, 1.])).unwrap();
    assert_close(bandwidth(&s2, -3.0).unwrap(), 0.101848388240241, 1e-7, 0.0, "bw2");
    assert!(bandwidth(&tfs(&[1.], &[1.]), -3.0).unwrap().is_infinite());
    assert!(bandwidth(&tfs(&[1.], &[1., 0.]), -3.0).unwrap().is_nan());
    assert!(bandwidth(&tf_mimo(), -3.0).is_err());
    assert!(matches!(bandwidth(&s1, 3.0), Err(Error::Value(_))));
}

#[test]
fn test_common_timebase() {
    let tb = |v: Option<f64>, b: bool| match (v, b) {
        (None, false) => Timebase::Unspecified,
        (_, true) => Timebase::DiscreteUnspecified,
        (Some(x), _) => Timebase::from(x),
    };
    // (dt1, dt2, expected); `true` is dt=True
    let cases = [
        ((None, false), (None, false), (None, false)),
        ((None, false), (Some(0.), false), (Some(0.), false)),
        ((None, false), (Some(1.), false), (Some(1.), false)),
        ((None, false), (None, true), (None, true)),
        ((None, true), (None, true), (None, true)),
        ((None, true), (Some(1.), false), (Some(1.), false)),
        ((Some(1.), false), (Some(1.), false), (Some(1.), false)),
        ((Some(0.), false), (Some(0.), false), (Some(0.), false)),
    ];
    for (a, b, e) in cases {
        let (a, b, e) = (tb(a.0, a.1), tb(b.0, b.1), tb(e.0, e.1));
        let s1 = TransferFunction::siso(vec![1.], vec![1., 2., 3.], a).unwrap();
        let s2 = TransferFunction::siso(vec![1.], vec![1., 4., 5.], b).unwrap();
        for (x, y) in [(a, b), (s1.dt(), s2.dt())] {
            assert_eq!(common_timebase(x, y).unwrap(), e);
            assert_eq!(common_timebase(y, x).unwrap(), e);
        }
    }
}

#[test]
fn test_common_timebase_errors() {
    for (a, b) in [
        (Timebase::DiscreteUnspecified, Timebase::Continuous),
        (Timebase::Continuous, Timebase::Discrete(1.)),
        (Timebase::Discrete(1.), Timebase::Discrete(2.)),
    ] {
        assert!(matches!(common_timebase(a, b), Err(Error::Value(_))));
        assert!(matches!(common_timebase(b, a), Err(Error::Value(_))));
    }
}

#[test]
fn test_isdtime() {
    for (dt, r, sr) in [
        (Timebase::Unspecified, true, false),
        (Timebase::Continuous, false, false),
        (Timebase::Discrete(1.), true, true),
        (Timebase::DiscreteUnspecified, true, true),
    ] {
        let lti = TransferFunction::siso(vec![1.], vec![1., 1.], dt).unwrap();
        let nl = nlsys(
            Some(control_rs::nlsys::sysfn(|_t, x, _u, _p| x.to_vec())),
            None,
            Default::default(),
            &IoOptions { dt: Some(dt), states: Some(SignalSpec::Count(1)), ..Default::default() },
        )
        .unwrap();
        let objs: [&dyn InputOutputSystem; 2] = [&lti, &nl];
        for o in objs {
            assert_eq!(isdtime(Some(o), false, None).unwrap(), r);
            assert_eq!(isdtime(Some(o), true, None).unwrap(), sr);
            let (cr, csr) = if dt == Timebase::Unspecified { (r, sr) } else { (!r, !sr) };
            assert_eq!(isctime(Some(o), None, false).unwrap(), cr);
            assert_eq!(isctime(Some(o), None, true).unwrap(), csr);
        }
    }
}

#[test]
fn test_squeeze() {
    // Rust returns full (noutputs x ninputs [x nomega]) arrays; python's squeeze
    // shapes are a numpy-only presentation. Check the unsqueezed shapes for
    // each system class.
    for (n, p, m) in [(1, 1, 1), (2, 2, 1), (3, 1, 2), (2, 2, 2)] {
        let s = rss(n, p, m, &RssOptions { seed: Some(7), ..Default::default() }).unwrap();
        let t = ss2tf(&s, &IoOptions::default()).unwrap();
        let f = control_rs::frdata::frd_from(&s, &[1e-2, 1e-1, 1., 1e1, 1e2], false, &IoOptions::default()).unwrap();
        let systems: [&dyn Lti; 3] = [&s, &t, &f];
        for sys in systems {
            let omega = [0.1, 1., 10.];
            let pts: Vec<c64> = omega.iter().map(|w| c64::new(0., *w)).collect();
            let r = sys.call(&pts).unwrap();
            assert_eq!(r.len(), 3);
            assert_eq!((r[0].nrows(), r[0].ncols()), (p, m));
            let e = evalfr(sys, pts[0]).unwrap();
            assert_eq!((e.nrows(), e.ncols()), (p, m));
            let fr = sys.frequency_response(&omega).unwrap();
            assert_eq!((fr.fresp.len(), fr.fresp[0].len(), fr.fresp[0][0].len()), (p, m, 3));
        }
    }
}

#[test]
fn test_subsys_indexing() {
    let sys = rss(4, 3, 3, &RssOptions { seed: Some(11), ..Default::default() }).unwrap();
    let t = ss2tf(&sys, &IoOptions::default()).unwrap();
    let omega = control_rs::linalg::logspace(-1., 1., 50);
    let f = control_rs::frdata::frd_from(&sys, &omega, false, &IoOptions::default()).unwrap();
    type Key<'a> = (&'a [usize], &'a [usize], &'a [&'a str], &'a [&'a str]);
    let keys: [Key; 4] = [
        (&[0], &[1], &["y[0]"], &["u[1]"]),
        (&[0, 1], &[1, 2], &["y[0]", "y[1]"], &["u[1]", "u[2]"]),
        (&[2, 1], &[2, 0], &["y[2]", "y[1]"], &["u[2]", "u[0]"]),
        (&[0, 1], &[1, 2], &["y[0]", "y[1]"], &["u[1]", "u[2]"]),
    ];
    for (o, i, on, inn) in keys {
        let chk = sys.subsystem(o, i).unwrap();
        let ss_n = sys.subsystem_by_name(on, inn).unwrap();
        for (a, b) in [(&ss_n.a, &chk.a), (&ss_n.b, &chk.b), (&ss_n.c, &chk.c), (&ss_n.d, &chk.d)] {
            assert_mat_close(a, b, 0.0, 0.0, "ss");
        }
        let tn = t.subsystem_by_name(on, inn).unwrap();
        let tchk = ss2tf(&chk, &IoOptions::default()).unwrap();
        let (r1, r2) = (tn.frequency_response(&omega).unwrap(), tchk.frequency_response(&omega).unwrap());
        for a in 0..o.len() {
            for b in 0..i.len() {
                assert_cvec_close(&r1.fresp[a][b], &r2.fresp[a][b], 1e-7, 1e-9, "tf");
            }
        }
        let fs = f.subsystem(o, i).unwrap();
        let fchk = control_rs::frdata::frd_from(&chk, &omega, false, &IoOptions::default()).unwrap();
        for a in 0..o.len() {
            for b in 0..i.len() {
                assert_cvec_close(&fs.fresp[a][b], &fchk.fresp[a][b], 1e-12, 1e-14, "frd");
            }
        }
    }
}

#[test]
fn test_scalar_algebra() {
    let s = rss(4, 2, 2, &RssOptions { seed: Some(5), ..Default::default() }).unwrap();
    let t = ss2tf(&s, &IoOptions::default()).unwrap();
    let f = control_rs::frdata::frd_from(&s, &[0.1, 1., 10.], false, &IoOptions::default()).unwrap();
    let j = c64::new(0., 1.);
    let g = s.eval_at(j).unwrap();
    let chk = |scaled: &dyn Lti, op: &dyn Fn(c64) -> c64, what: &str| {
        let r = scaled.eval_at(j).unwrap();
        for a in 0..2 {
            for b in 0..2 {
                assert!((r[(a, b)] - op(g[(a, b)])).norm() < 1e-7, "{what}");
            }
        }
    };
    let two = c64::new(2., 0.);
    chk(&s.mul_scalar(2.).unwrap(), &|x| x * two, "ss mul");
    chk(&s.add_scalar(2.).unwrap(), &|x| x + two, "ss add");
    chk(&s.add_scalar(-2.).unwrap(), &|x| x - two, "ss sub");
    chk(&s.neg().unwrap().add_scalar(2.).unwrap(), &|x| two - x, "ss rsub");
    chk(&t.mul_scalar(2.).unwrap(), &|x| x * two, "tf mul");
    chk(&t.add_scalar(2.).unwrap(), &|x| x + two, "tf add");
    chk(&t.add_scalar(-2.).unwrap(), &|x| x - two, "tf sub");
    chk(&t.neg().unwrap().add_scalar(2.).unwrap(), &|x| two - x, "tf rsub");
    chk(&f.mul_scalar(2.).unwrap(), &|x| x * two, "frd mul");
    chk(&f.add_scalar(2.).unwrap(), &|x| x + two, "frd add");
    chk(&f.add_scalar(-2.).unwrap(), &|x| x - two, "frd sub");
    chk(&f.neg().unwrap().add_scalar(2.).unwrap(), &|x| two - x, "frd rsub");
}

#[test]
fn test_printoptions() {
    // default numpy print options (suppress=False) only
    let s = ss1(-1e-12, 1., 2., 3.);
    let r = iosys_repr(&s, Some("eval")).unwrap();
    assert!(r.starts_with("StateSpace(\narray([[-1.e-12]])"), "{r}");
    assert!(s.repr_html().unwrap().contains("10^{-12}"));
    let t = tfs(&[1., 1e-12, 1.], &[1., 2., 1.]);
    let r = iosys_repr(&t, Some("eval")).unwrap();
    assert!(r.contains("[1.e+00, 1.e-12, 1.e+00]"), "{r}");
    assert!(t.to_string().contains("s^2 + 1e-12 s + 1"), "{t}");
    assert!(t.repr_html().unwrap().contains("1 \\times 10^{-12}"));
}
