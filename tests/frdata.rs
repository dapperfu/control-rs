//! Port of python-control/control/tests/frd_test.py fixture cases
//! (tests/fixtures/frdata.json).
//! Requirements: SRS-FRDATA-001..003.

mod common;

use common::*;
use control_rs::linalg::c64;
use control_rs::*;

fn assert_frd(a: &FrequencyResponseData, b: &FrequencyResponseData, rtol: f64, what: &str) {
    assert_vec_close(&a.omega, &b.omega, RTOL, ATOL, what);
    assert_eq!(a.fresp.len(), b.fresp.len(), "{what} outputs");
    for (ra, rb) in a.fresp.iter().zip(&b.fresp) {
        for (x, y) in ra.iter().zip(rb) {
            assert_cvec_close(x, y, rtol, 1e-12, what);
        }
    }
}

#[test]
fn fixture_arithmetic() {
    let f = fixture("frdata");
    for name in ["add", "mul", "div", "feedback"] {
        let (i, e) = case(&f, name);
        let (a, b) = (fx_frd(&i["a"]), fx_frd(&i["b"]));
        let r = match name {
            "add" => a.add(&b),
            "mul" => a.mul(&b),
            "div" => a.div(&b),
            _ => a.feedback(&System::Frd(b), -1.0),
        }
        .unwrap();
        assert_frd(&r, &fx_frd(&e["frd"]), RTOL, name);
    }
}

#[test]
fn fixture_construction_and_eval() {
    let f = fixture("frdata");
    let (i, e) = case(&f, "frd_from_tf");
    let r = FrequencyResponseData::from_lti(&fx_tf(&i["tf"]), &vec_f(&i["omega"]), false).unwrap();
    assert_frd(&r, &fx_frd(&e["frd"]), RTOL, "frd_from_tf");
    let (_, e) = case(&f, "frd_mimo");
    let ex = fx_frd(&e["frd"]);
    let m = frd(
        ex.fresp.clone(),
        ex.omega.clone(),
        false,
        &IoOptions::default(),
    )
    .unwrap();
    assert_eq!(m.shape(), (ex.fresp.len(), ex.fresp[0].len()));
    let (i, e) = case(&f, "eval_at_grid");
    let fr = fx_frd(&i["frd"]);
    let v = fr.eval(&vec_f(&i["omega"])).unwrap();
    let ev = vec_c(&e["value"]);
    assert_cvec_close(
        &v.iter().map(|m| m[(0, 0)]).collect::<Vec<_>>(),
        &ev,
        RTOL,
        ATOL,
        "eval_at_grid",
    );
    let (i, e) = case(&f, "eval_interp_smooth");
    let mut fr = fx_frd(&i["frd"]);
    fr.set_smooth(true).unwrap();
    let v = fr.eval(&vec_f(&i["omega"])).unwrap();
    // spline interpolation differs from scipy splprep in the last bits
    assert_cvec_close(
        &v.iter().map(|m| m[(0, 0)]).collect::<Vec<_>>(),
        &vec_c(&e["value"]),
        1e-6,
        1e-9,
        "interp",
    );
}

#[test]
fn test_errors_and_scalars() {
    let a =
        FrequencyResponseData::siso(vec![c64::new(1.0, 1.0), c64::new(2.0, 0.0)], vec![1.0, 2.0])
            .unwrap();
    assert!(a.eval(&[1.5]).is_err(), "no interpolation without smooth");
    let b = FrequencyResponseData::siso(vec![c64::new(1.0, 0.0)], vec![3.0]).unwrap();
    assert!(a.add(&b).is_err());
    let r = a.mul_scalar(2.0).unwrap();
    assert_eq!(r.fresp[0][0][0], c64::new(2.0, 2.0));
    assert_eq!(a.neg().unwrap().fresp[0][0][1], c64::new(-2.0, 0.0));
    assert!(FrequencyResponseData::siso(vec![c64::new(1.0, 0.0)], vec![1.0, 2.0]).is_err());
}
