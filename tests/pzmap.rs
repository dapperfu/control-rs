//! Port of control/tests/pzmap_test.py (computational parts) plus fixtures.

mod common;
use common::*;
use control_rs::pzmap::*;
use control_rs::{IoOptions, Lti, System, tf_siso};

#[test]
fn fixture_pole_zero_map() {
    let fx = fixture("pzmap");
    let (i, e) = case(&fx, "pole_zero_map");
    let sys: System = fx_tf(&i["sys"]).into();
    let pz = pole_zero_map(&[sys]).unwrap();
    assert_cvec_close(&sorted(pz.0[0].poles.clone()), &sorted(vec_c(&e["poles"])), 1e-9, 1e-12, "poles");
    assert_cvec_close(&sorted(pz.0[0].zeros.clone()), &sorted(vec_c(&e["zeros"])), 1e-9, 1e-12, "zeros");
}

#[test]
fn test_polezerodata() {
    let sys: System = control_rs::rss(4, 1, 1, &Default::default()).unwrap().into();
    let pz = pole_zero_map(std::slice::from_ref(&sys)).unwrap();
    assert_eq!(pz.0[0].poles, sys.poles().unwrap());
    assert_eq!(pz.0[0].zeros, sys.zeros().unwrap());
}

#[test]
fn test_pzmap_raises_and_limits() {
    let s1: System = control_rs::rss(2, 1, 1, &Default::default()).unwrap().into();
    let s2 = control_rs::c2d(&s1, 0.1, &Default::default()).unwrap();
    let o = PoleZeroPlotOptions { grid: Some(PzGridOption::Grid), ..Default::default() };
    assert!(pole_zero_plot(&[s1, s2], &o).is_err());
    let sys: System = tf_siso(&[1.0, 2.0], &[1.0, 2.0, 3.0], &IoOptions::default()).unwrap().into();
    let cplt = pole_zero_plot(&[sys.clone()], &PoleZeroPlotOptions { xlim: Some((-1.0, 1.0)), ylim: Some((-1.0, 1.0)), ..Default::default() }).unwrap();
    assert_eq!(cplt.figure.axes[0][0].xlim, Some((-1.0, 1.0)));
    assert_eq!(cplt.figure.axes[0][0].ylim, Some((-1.0, 1.0)));
    pzmap(&[sys], &Default::default()).unwrap();
}
