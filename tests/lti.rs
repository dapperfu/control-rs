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
