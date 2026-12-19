//! Port of python-control/control/tests/ctrlutil_test.py.
//! Requirements: SRS-CTRLUTIL-001..004.

use control_rs::ctrlutil::*;
use control_rs::{StateSpace, Timebase, TransferFunction};
use std::f64::consts::PI;

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-12, "{x} != {y}");
    }
}

#[test]
fn test_unwrap() {
    let data = [0.0, PI / 2.0, PI, 3.0 * PI / 2.0, 2.0 * PI, 5.0 * PI / 2.0];
    let wrapped: Vec<f64> = data.iter().map(|x| x % (2.0 * PI)).collect();
    close(&unwrap(&wrapped, None), &data);
    let deg = [0.0, 90.0, 180.0, 270.0, 0.0, 90.0];
    close(
        &unwrap(&deg, Some(360.0)),
        &[0.0, 90.0, 180.0, 270.0, 360.0, 450.0],
    );
    let dec = [3.0, 2.0, 1.0, 0.0, 2.0 * PI - 1.0];
    close(&unwrap(&dec, None), &[3.0, 2.0, 1.0, 0.0, -1.0]);
}

#[test]
fn test_db_mag() {
    for (db, mag) in [
        (0.0, 1.0),
        (20.0, 10.0),
        (-20.0, 0.1),
        (6.020599913279624, 2.0),
    ] {
        assert!((db2mag(db) - mag).abs() < 1e-12 * mag.max(1.0));
        assert!((mag2db(mag) - db).abs() < 1e-12);
    }
}

#[test]
fn test_issys() {
    let t = TransferFunction::siso(vec![1.0], vec![1.0, 1.0], Timebase::Continuous).unwrap();
    let s = StateSpace::from_tf(&t).unwrap();
    assert!(issys(&t));
    assert!(issys(&s));
    assert!(!issys(&1.0f64));
}
