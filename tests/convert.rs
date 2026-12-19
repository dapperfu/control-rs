//! Port of python-control/control/tests/convert_test.py (state-space <->
//! transfer function conversions).
//! Requirements: SRS-STATESP-005, SRS-XFERFCN-004.

mod common;

use common::*;
use control_rs::linalg::{c64, mat, matrix_rank};
use control_rs::*;

fn eval(sys: &dyn Lti, w: f64) -> c64 {
    sys.eval_at(c64::new(0., w)).unwrap()[(0, 0)]
}

#[test]
fn test_convert() {
    // python checks SISO always and MIMO with slycot; TD04AD is available here.
    let omega: Vec<f64> = control_rs::linalg::logspace(-2.0, 2.0, 25);
    let mut seed = 0u64;
    for states in 1..4 {
        for inputs in 1..5 {
            for outputs in 1..5 {
                seed += 1;
                let opts = RssOptions { seed: Some(seed), ..Default::default() };
                let sso = rss(states, outputs, inputs, &opts).unwrap();
                let cm = control_rs::statefbk::ctrb(sso.a.as_ref(), sso.b.as_ref(), None).unwrap();
                let om = control_rs::statefbk::obsv(sso.a.as_ref(), sso.c.as_ref(), None).unwrap();
                if matrix_rank(cm.as_ref(), None).unwrap() != states
                    || matrix_rank(om.as_ref(), None).unwrap() != states
                {
                    continue;
                }
                let tfo = ss2tf(&sso, &IoOptions::default()).unwrap();
                let sst = tf2ss(&tfo, &IoOptions::default()).unwrap();
                let tft = ss2tf(&sst, &IoOptions::default()).unwrap();
                for i in 0..inputs {
                    for o in 0..outputs {
                        let sub = sso.subsystem(&[o], &[i]).unwrap();
                        let tf1 = tfo.subsystem(&[o], &[i]).unwrap();
                        let ss2 = sst.subsystem(&[o], &[i]).unwrap();
                        let tf2 = tft.subsystem(&[o], &[i]).unwrap();
                        for &w in &omega {
                            let r = eval(&sub, w);
                            // python: decimal=6 for the TF, decimal=5 after round trips
                            assert!((eval(&tf1, w) - r).norm() < 1.5e-6, "tf {states}{inputs}{outputs}");
                            assert!((eval(&ss2, w) - r).norm() < 1.5e-5, "ss2 {states}{inputs}{outputs}");
                            assert!((eval(&tf2, w) - r).norm() < 1.5e-5, "tf2 {states}{inputs}{outputs}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_convert_mimo() {
    // slycot branch of testConvertMIMO (TD04AD is always available)
    let t = tf(
        vec![vec![vec![-235., 1.146e4], vec![-235., 1.146e4], vec![-235., 1.146e4, 0.]]],
        vec![vec![vec![1., 48.78, 0.], vec![1., 48.78, 0., 0.], vec![0.008, 1.39, 48.78]]],
        &IoOptions::default(),
    )
    .unwrap();
    let s = tf2ss(&t, &IoOptions::default()).unwrap();
    assert_eq!(s.b.ncols(), 3);
    assert_eq!(s.c.nrows(), 1);
}

#[test]
fn test_tf2ss_static_siso_mimo() {
    let g = tf2ss(&tf_siso(&[23.], &[46.], &IoOptions::default()).unwrap(), &IoOptions::default()).unwrap();
    assert_eq!((g.nstates(), g.ninputs(), g.noutputs()), (0, 1, 1));
    assert_close(g.d[(0, 0)], 0.5, RTOL, ATOL, "D");
    let g = tf2ss(
        &tf(
            vec![vec![vec![23.], vec![3.], vec![5.]], vec![vec![-1.], vec![0.125], vec![101.3]]],
            vec![vec![vec![46.], vec![0.1], vec![80.]], vec![vec![2.], vec![-0.1], vec![1.]]],
            &IoOptions::default(),
        )
        .unwrap(),
        &IoOptions::default(),
    )
    .unwrap();
    assert_eq!((g.nstates(), g.ninputs(), g.noutputs()), (0, 3, 2));
    let d = mat(&[&[0.5, 30., 0.0625], &[-0.5, -1.25, 101.3]]).unwrap();
    assert_mat_close(&g.d, &d, RTOL, ATOL, "D mimo");
}

#[test]
fn test_ss2tf_static_siso_mimo() {
    let e = |r, c| control_rs::linalg::Mat::<f64>::zeros(r, c);
    let g = ss2tf(
        &StateSpace::new(e(0, 0), e(0, 1), e(1, 0), mat(&[&[0.5]]).unwrap()).unwrap(),
        &IoOptions::default(),
    )
    .unwrap();
    assert_vec_close(&g.num[0][0], &[0.5], RTOL, ATOL, "num");
    assert_vec_close(&g.den[0][0], &[1.], RTOL, ATOL, "den");
    let d = mat(&[&[0.5, 30., 0.0625], &[-0.5, -1.25, 101.3]]).unwrap();
    let g = ss2tf(&StateSpace::new(e(0, 0), e(0, 3), e(2, 0), d.clone()).unwrap(), &IoOptions::default()).unwrap();
    for i in 0..2 {
        for j in 0..3 {
            assert_close(g.num[i][j][0] / g.den[i][j][0], d[(i, j)], RTOL, ATOL, "gain");
        }
    }
}

fn sorted_re(mut v: Vec<c64>) -> Vec<c64> {
    v.sort_by(|a, b| a.re.partial_cmp(&b.re).unwrap().then(a.im.partial_cmp(&b.im).unwrap()));
    v
}

#[test]
fn test_tf2ss_duplicate_poles() {
    let g = tf(
        vec![vec![vec![1.], vec![0.]], vec![vec![0.], vec![1.]]],
        vec![vec![vec![1., 0.], vec![1.]], vec![vec![1.], vec![1., 0.]]],
        &IoOptions::default(),
    )
    .unwrap();
    let s = tf2ss(&g, &IoOptions::default()).unwrap();
    assert_cvec_close(&sorted_re(g.poles().unwrap()), &sorted_re(s.poles().unwrap()), RTOL, 1e-12, "poles");
}

#[test]
fn test_tf2ss_robustness() {
    let num = vec![vec![vec![0.], vec![1.]], vec![vec![1.], vec![0.]]];
    for den in [
        vec![vec![vec![1.], vec![1., 1.]], vec![vec![1., 4.], vec![1.]]],
        vec![vec![vec![1.], vec![1e-10, 1., 1.]], vec![vec![1., 4.], vec![1.]]],
    ] {
        let t = tf(num.clone(), den, &IoOptions::default()).unwrap();
        let s = tf2ss(&t, &IoOptions::default()).unwrap();
        let (pt, ps) = (sorted_re(t.poles().unwrap()), sorted_re(s.poles().unwrap()));
        // python: assert_array_almost_equal (decimal=6)
        assert_eq!(pt.len(), ps.len());
        for (a, b) in pt.iter().zip(&ps) {
            assert!((a - b).norm() < 1.5e-6, "{a} vs {b}");
        }
    }
}

#[test]
fn test_tf2ss_nonproper() {
    let num = vec![vec![vec![0.], vec![1., 0.]], vec![vec![1.], vec![0.]]];
    for den in [
        vec![vec![vec![1.], vec![1.]], vec![vec![1., 4.], vec![1.]]],
        vec![vec![vec![1.], vec![0., 1.]], vec![vec![1., 4.], vec![1.]]],
    ] {
        let t = tf(num.clone(), den, &IoOptions::default()).unwrap();
        let r = tf2ss(&t, &IoOptions::default());
        assert!(matches!(r, Err(Error::Value(_))), "{r:?}");
    }
}
