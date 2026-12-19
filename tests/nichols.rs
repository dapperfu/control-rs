//! Port of control/tests/nichols_test.py (computational parts) plus fixtures.

mod common;
use common::*;
use control_rs::linalg::c64;
use control_rs::nichols::*;
use control_rs::{IoOptions, System, tf_siso};

fn rows_c(v: &serde_json::Value) -> Vec<Vec<c64>> {
    v.as_array().unwrap().iter().map(vec_c).collect()
}

#[test]
fn fixture_circles() {
    let fx = fixture("nichols");
    let (i, e) = case(&fx, "m_circles");
    let got = m_circles(&vec_f(&i["mags"]), -359.75, -0.25);
    for (g, x) in got.iter().zip(rows_c(&e["contours"])) {
        assert_cvec_close(g, &x, 1e-9, 1e-9, "m_circles");
    }
    let (i, e) = case(&fx, "n_circles");
    let got = n_circles(&vec_f(&i["phases"]), -40.0, 12.0);
    for (g, x) in got.iter().zip(rows_c(&e["contours"])) {
        assert_cvec_close(g, &x, 1e-9, 1e-12, "n_circles");
    }
}

#[test]
fn test_closed_loop_contours() {
    // the fixture case uses complex magnitudes (not meaningful for the real
    // API); python reference for real broadcast inputs instead
    let got = closed_loop_contours(&[vec![1.5, 0.5], vec![-0.3, 2.0]], &[vec![0.5, 0.5], vec![0.5, 0.5]]);
    let expect = [
        [c64::new(-1.51255189, 1.16506377), c64::new(0.50693459, 0.64366688)],
        [c64::new(-0.21853631, -0.08897201), c64::new(-1.50693459, 0.64366688)],
    ];
    for (g, x) in got.iter().zip(expect) {
        assert_cvec_close(g, &x, 1e-7, 1e-8, "contours");
    }
}

#[test]
fn fixture_nichols_data() {
    let fx = fixture("nichols");
    let (i, e) = case(&fx, "nichols_data_loop3");
    let sys: System = fx_tf(&i["sys"]).into();
    let w = vec_f(&i["omega"]);
    let resp: Vec<c64> = w.iter().map(|x| control_rs::Lti::eval_at(&sys, c64::new(0.0, *x)).unwrap()[(0, 0)]).collect();
    let (ph, mag) = nichols_data(&resp);
    assert_vec_close(&mag, &vec_f(&e["mag_db"]), RTOL, 1e-9, "mag");
    assert_vec_close(&ph, &vec_f(&e["phase_deg"]), RTOL, 1e-9, "phase");
}

#[test]
fn test_nichols_plot_and_grid() {
    let sys: System = tf_siso(&[1.0], &[1.0, 1.0, 1.0], &IoOptions::default()).unwrap().into();
    nichols_plot(&[sys.clone()], &Default::default()).unwrap();
    nichols(&[sys], &Default::default()).unwrap();
    let g = nichols_grid(None, None, None, true).unwrap();
    assert!(!g.cl_phase_labels.is_empty());
    let g = nichols_grid(None, None, None, false).unwrap();
    assert!(g.cl_phase_labels.is_empty());
}
