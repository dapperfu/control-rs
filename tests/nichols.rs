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

#[test]
fn test_minimal_phase() {
    let g = tf_siso(&[1.0], &[1.0, 1.0], &IoOptions::default())
        .unwrap()
        .mul(&tf_siso(&[1.0], &[1.0, 0.2, 1.0], &IoOptions::default()).unwrap())
        .unwrap();
    let cplt = nichols(&[g.into()], &Default::default()).unwrap();
    let ax = &cplt.figure.axes[0][0];
    let xmax = ax.xlim.map(|l| l.1).unwrap_or_else(|| {
        ax.lines.iter().flat_map(|l| l.xdata.iter().copied()).fold(f64::NEG_INFINITY, f64::max)
    });
    assert!(xmax <= 0.0, "phase extent {xmax}");
}

#[test]
fn test_fixed_view() {
    let o = IoOptions::default();
    let (n, d) = control_rs::delay::pade(0.01, 5, None).unwrap();
    let g = tf_siso(&[1.0], &[1.0, 0.02, 1.0], &o)
        .unwrap()
        .mul(&tf_siso(&[1.0], &[1e-4, 2e-5, 1.0], &o).unwrap())
        .unwrap()
        .mul(&tf_siso(&n, &d, &o).unwrap())
        .unwrap();
    let cplt = nichols(&[g.into()], &Default::default()).unwrap();
    let ax = &cplt.figure.axes[0][0];
    let (x, y) = (ax.xlim.unwrap(), ax.ylim.unwrap());
    assert_eq!(x.0, -1440.0);
    assert!(y.0 <= -240.0);
}
