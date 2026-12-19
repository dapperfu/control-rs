//! Port of python-control/control/tests/delay_test.py plus the
//! tests/fixtures/delay.json cases.
//! Requirements: SRS-DELAY-001.

mod common;

use common::*;
use control_rs::pade;

const REF: &[(i64, i64, &[f64], &[f64])] = &[
    (1, 1, &[1., 2.], &[-1., 2.]),
    (1, 0, &[1., 1.], &[1.]),
    (2, 2, &[1., 6., 12.], &[1., -6., 12.]),
    (2, 1, &[1., 4., 6.], &[-2., 6.]),
    (3, 3, &[1., 12., 60., 120.], &[-1., 12., -60., 120.]),
    (3, 2, &[1., 9., 36., 60.], &[3., -24., 60.]),
    (4, 4, &[1., 20., 180., 840., 1680.], &[1., -20., 180., -840., 1680.]),
    (4, 3, &[1., 16., 120., 480., 840.], &[-4., 60., -360., 840.]),
    (5, 5, &[1., 30., 420., 3360., 15120., 30240.], &[-1., 30., -420., 3360., -15120., 30240.]),
    (5, 4, &[1., 25., 300., 2100., 8400., 15120.], &[5., -120., 1260., -6720., 15120.]),
];

#[test]
fn test_refs() {
    for &(dd, nd, rden, rnum) in REF {
        let (num, den) = pade(1.0, dd, Some(nd)).unwrap();
        assert_vec_close(&den, rden, 1e-14, 0.0, "den");
        assert_vec_close(&num, rnum, 1e-14, 0.0, "num");
    }
}

#[test]
fn test_t_values() {
    for t in [1.0f64 / 53.0, 21.95] {
        for &(dd, nd, bden, bnum) in REF {
            let mut rden: Vec<f64> = bden
                .iter()
                .enumerate()
                .map(|(i, c)| c * t.powi((dd as usize - i) as i32))
                .collect();
            let mut rnum: Vec<f64> = bnum
                .iter()
                .enumerate()
                .map(|(i, c)| c * t.powi((nd as usize - i) as i32))
                .collect();
            let d0 = rden[0];
            rnum.iter_mut().for_each(|c| *c /= d0);
            rden.iter_mut().for_each(|c| *c /= d0);
            let (num, den) = pade(t, dd, Some(nd)).unwrap();
            assert_vec_close(&den, &rden, 1e-13, 0.0, "den");
            assert_vec_close(&num, &rnum, 1e-13, 0.0, "num");
        }
    }
}

#[test]
fn test_errors() {
    assert!(pade(-1.0, 1, None).is_err());
    assert!(pade(1.0, -1, None).is_err());
    assert!(pade(1.0, 1, Some(-2)).is_err());
    assert!(pade(1.0, 1, Some(2)).is_err());
    assert!(pade(f64::NAN, 1, None).is_err());
}

#[test]
fn test_numdeg() {
    let t = 1.0;
    let r = pade(t, 4, None).unwrap();
    assert_eq!(r, pade(t, 4, Some(4)).unwrap());
    let r = pade(t, 4, Some(0)).unwrap();
    assert_eq!(r, pade(t, 4, Some(-4)).unwrap());
    let r = pade(t, 4, Some(2)).unwrap();
    assert_eq!(r, pade(t, 4, Some(-2)).unwrap());
}

#[test]
fn test_t0() {
    for (dd, nd) in [(1, 1), (2, 0), (3, 2)] {
        assert_eq!(pade(0.0, dd, Some(nd)).unwrap(), (vec![1.0], vec![1.0]));
    }
}

#[test]
fn fixture_pade() {
    let f = fixture("delay");
    for (name, c) in f.as_object().unwrap() {
        let i = &c["inputs"];
        let nd = i.get("numdeg").and_then(|v| v.as_i64());
        let (num, den) = pade(num(&i["T"]), i["n"].as_i64().unwrap(), nd).unwrap();
        assert_vec_close(&num, &vec_f(&c["expected"]["num"]), RTOL, ATOL, name);
        assert_vec_close(&den, &vec_f(&c["expected"]["den"]), RTOL, ATOL, name);
    }
}
