//! Port of python-control/control/tests/mateqn_test.py fixture cases
//! (tests/fixtures/mateqn.json).
//! Requirements: SRS-MATEQN-001..004.

mod common;

use common::*;
use control_rs::linalg::Mat;
use control_rs::mateqn::*;

fn residual_ok(r: &Mat<f64>, what: &str) {
    for i in 0..r.nrows() {
        for j in 0..r.ncols() {
            assert!(r[(i, j)].abs() < 1e-9, "{what} residual {}", r[(i, j)]);
        }
    }
}

#[test]
fn fixture_lyap_dlyap() {
    let f = fixture("mateqn");
    let o = MateqnOptions::default();
    for name in ["lyap_simple", "lyap_n"] {
        let (i, e) = case(&f, name);
        let (a, q) = (fx_mat(&i["A"]), fx_mat(&i["Q"]));
        let x = lyap(a.as_ref(), q.as_ref(), None, None, &o).unwrap();
        assert_mat_close(&x, &fx_mat(&e["X"]), 1e-9, 1e-12, name);
        residual_ok(&(&a * &x + &x * a.transpose() + &q), name);
    }
    let (i, e) = case(&f, "lyap_sylvester");
    let (a, q, c) = (fx_mat(&i["A"]), fx_mat(&i["Q"]), fx_mat(&i["C"]));
    let x = lyap(a.as_ref(), q.as_ref(), Some(c.as_ref()), None, &o).unwrap();
    assert_mat_close(&x, &fx_mat(&e["X"]), 1e-9, 1e-12, "sylvester");
    for name in ["dlyap_simple", "dlyap_n"] {
        let (i, e) = case(&f, name);
        let (a, q) = (fx_mat(&i["A"]), fx_mat(&i["Q"]));
        let x = dlyap(a.as_ref(), q.as_ref(), None, None, &o).unwrap();
        assert_mat_close(&x, &fx_mat(&e["X"]), 1e-9, 1e-12, name);
    }
}

#[test]
fn fixture_care_dare() {
    let f = fixture("mateqn");
    let o = RiccatiOptions::default();
    for name in [
        "care_simple",
        "care_cross",
        "dare_simple",
        "dare_unstable_a",
    ] {
        let (i, e) = case(&f, name);
        let (a, b, q, r) = (
            fx_mat(&i["A"]),
            fx_mat(&i["B"]),
            fx_mat(&i["Q"]),
            fx_mat(&i["R"]),
        );
        let s = i.get("S").map(fx_mat);
        let (x, l, g) = if name.starts_with("care") {
            care(
                a.as_ref(),
                b.as_ref(),
                q.as_ref(),
                Some(r.as_ref()),
                s.as_ref().map(|m| m.as_ref()),
                None,
                &o,
            )
        } else {
            dare(
                a.as_ref(),
                b.as_ref(),
                q.as_ref(),
                r.as_ref(),
                s.as_ref().map(|m| m.as_ref()),
                None,
                &o,
            )
        }
        .unwrap();
        // Schur-based Riccati solvers (SG02AD vs scipy): 1e-8 relative
        assert_mat_close(&x, &fx_mat(&e["X"]), 1e-8, 1e-10, name);
        assert_mat_close(&g, &fx_mat(&e["G"]), 1e-8, 1e-10, name);
        let el: Vec<_> = e["L"].as_array().unwrap().iter().map(cnum).collect();
        assert_cvec_close(&tsort(l), &tsort(el), 1e-8, 1e-10, name);
    }
}

/// Sort eigenvalues with real parts compared to 1e-8 so conjugate pairs
/// whose real parts differ in the last bits keep a stable order.
fn tsort(mut v: Vec<control_rs::linalg::c64>) -> Vec<control_rs::linalg::c64> {
    v.sort_by(|a, b| {
        ((a.re * 1e8).round())
            .total_cmp(&(b.re * 1e8).round())
            .then(a.im.total_cmp(&b.im))
    });
    v
}

#[test]
fn test_errors() {
    let o = MateqnOptions::default();
    let a = Mat::<f64>::identity(2, 2);
    let q = Mat::<f64>::zeros(3, 3);
    assert!(lyap(a.as_ref(), q.as_ref(), None, None, &o).is_err());
    let bad = MateqnOptions {
        method: Some("foo".into()),
        ..Default::default()
    };
    assert!(lyap(a.as_ref(), a.as_ref(), None, None, &bad).is_err());
    let asym = control_rs::linalg::mat(&[&[1.0, 2.0], &[0.0, 1.0]]).unwrap();
    assert!(lyap((-&a).as_ref(), asym.as_ref(), None, None, &o).is_err());
}
