//! Port of control/tests/rlocus_test.py (computational parts) plus fixtures.

mod common;
use common::*;
use control_rs::linalg::mat;
use control_rs::rlocus::*;
use control_rs::{IoOptions, Lti, StateSpace, System, Timebase, tf_siso};

fn rows_c(v: &serde_json::Value) -> Vec<Vec<control_rs::linalg::c64>> {
    v.as_array().unwrap().iter().map(vec_c).collect()
}

#[test]
fn fixture_root_locus_map() {
    let fx = fixture("rlocus");
    for name in ["root_locus_map", "root_locus_map_second_order"] {
        let (i, e) = case(&fx, name);
        let sys: System = fx_tf(&i["sys"]).into();
        let g = vec_f(&i["gains"]);
        let r = root_locus_map(&[sys], Some(&g), None, None).unwrap();
        let loci = r.0[0].loci.as_ref().unwrap();
        for (k, x) in rows_c(&e["loci"]).into_iter().enumerate() {
            assert_cvec_close(&sorted(loci[k].clone()), &sorted(x), 1e-7, 1e-7, name);
        }
    }
}

fn systems() -> Vec<System> {
    let mut v = Vec::new();
    for dt in [Timebase::Continuous, Timebase::Unspecified] {
        v.push(tf_siso(&[1.0, 2.0], &[1.0, 2.0, 3.0], &IoOptions::default()).unwrap().with_dt(dt).into());
        let s = StateSpace::new(
            mat(&[&[1.0, 4.0], &[3.0, 2.0]]).unwrap(),
            mat(&[&[1.0], &[-4.0]]).unwrap(),
            mat(&[&[1.0, 0.0]]).unwrap(),
            mat(&[&[0.0]]).unwrap(),
        )
        .unwrap();
        v.push(s.into());
    }
    v
}

fn check_cl_poles(sys: &System, loci: &[Vec<control_rs::linalg::c64>], gains: &[f64]) {
    for (k, poles) in gains.iter().zip(loci) {
        let cl = sys.to_ss().unwrap().feedback_scalar(*k, -1.0).unwrap();
        assert_cvec_close(&sorted(poles.clone()), &sorted(cl.poles().unwrap()), 1e-6, 1e-6, "cl poles");
    }
}

#[test]
fn test_root_locus_basic() {
    for sys in systems() {
        let g = [-1.0, 0.0, 1.0];
        let r = root_locus_map(std::slice::from_ref(&sys), Some(&g), None, None).unwrap();
        assert_eq!(r.0[0].gains.as_ref().unwrap(), &g.to_vec());
        check_cl_poles(&sys, r.0[0].loci.as_ref().unwrap(), &g);
        let r = root_locus_map(std::slice::from_ref(&sys), None, None, None).unwrap();
        check_cl_poles(&sys, r.0[0].loci.as_ref().unwrap(), r.0[0].gains.as_ref().unwrap());
        root_locus_plot(&[sys], None, &Default::default()).unwrap();
    }
}

#[test]
fn test_root_locus_neg_false_gain_nonproper() {
    let sys: System = tf_siso(&[-1.0, 2.0], &[1.0, 2.0], &IoOptions::default()).unwrap().into();
    assert!(root_locus(&[sys], None, &Default::default()).is_err());
}

#[test]
fn test_rlocus_singleton_and_aliases() {
    let sys: System = tf_siso(&[1.0], &[1.0, 2.0, 1.0], &IoOptions::default()).unwrap().into();
    let r = root_locus_map(std::slice::from_ref(&sys), Some(&[1.0]), None, None).unwrap();
    assert_eq!(r.0[0].loci.as_ref().unwrap().len(), 1);
    rlocus(&[sys], None, &Default::default()).unwrap();
}

#[test]
fn test_rlocus_default_wn() {
    // zpk2tf([-1e-2, 1-1e7j, 1+1e7j], [0, -1e7j, 1e7j], 1): widely spread
    // poles/zeros must not hang the default gain/grid computation.
    let num = [1.0, -1.99, 100000000000000.98, 1000000000000.01];
    let den = [1.0, 0.0, 1e14, 0.0];
    let sys: System = tf_siso(&num, &den, &IoOptions::default()).unwrap().into();
    let t = std::time::Instant::now();
    root_locus_plot(&[sys], None, &Default::default()).unwrap();
    assert!(t.elapsed().as_secs_f64() < 2.0);
}
