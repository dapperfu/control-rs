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

fn m(r: &[&[f64]]) -> Mat<f64> {
    control_rs::linalg::mat(r).unwrap()
}

fn zero_res(r: &Mat<f64>, what: &str) {
    assert_mat_close(r, &Mat::zeros(r.nrows(), r.ncols()), 0.0, 1e-10, what);
}

#[test]
fn test_lyap() {
    let o = MateqnOptions::default();
    for (a, q) in [
        (m(&[&[-1.0, 1.0], &[-1.0, 0.0]]), m(&[&[1.0, 0.0], &[0.0, 1.0]])),
        (m(&[&[1.0, 2.0], &[-3.0, -4.0]]), m(&[&[3.0, 1.0], &[1.0, 1.0]])),
    ] {
        let x = lyap(a.as_ref(), q.as_ref(), None, None, &o).unwrap();
        zero_res(&(&a * &x + &x * a.transpose() + &q), "lyap");
    }
}

#[test]
fn test_lyap_sylvester() {
    let o = MateqnOptions::default();
    let cases = [
        (m(&[&[5.0]]), m(&[&[4.0, 3.0], &[4.0, 3.0]]), m(&[&[2.0, 1.0]])),
        (
            m(&[&[2.0, 1.0], &[1.0, 2.0]]),
            m(&[&[1.0, 2.0], &[0.5, 0.1]]),
            m(&[&[1.0, 0.0], &[0.0, 1.0]]),
        ),
    ];
    for (a, b, c) in cases {
        let x = lyap(a.as_ref(), b.as_ref(), Some(c.as_ref()), None, &o).unwrap();
        zero_res(&(&a * &x + &x * &b + &c), "sylvester");
    }
}

#[test]
fn test_lyap_g() {
    let a = m(&[&[-1.0, 2.0], &[-3.0, -4.0]]);
    let q = m(&[&[3.0, 1.0], &[1.0, 1.0]]);
    let e = m(&[&[1.0, 2.0], &[2.0, 1.0]]);
    let x = lyap(a.as_ref(), q.as_ref(), None, Some(e.as_ref()), &MateqnOptions::default()).unwrap();
    zero_res(&(&a * &x * e.transpose() + &e * &x * a.transpose() + &q), "lyap_g");
}

#[test]
fn test_dlyap() {
    let a = m(&[&[-0.6, 0.0], &[-0.1, -0.4]]);
    for q in [m(&[&[1.0, 0.0], &[0.0, 1.0]]), m(&[&[3.0, 1.0], &[1.0, 1.0]])] {
        let x = dlyap(a.as_ref(), q.as_ref(), None, None, &MateqnOptions::default()).unwrap();
        zero_res(&(&a * &x * a.transpose() - &x + &q), "dlyap");
    }
}

#[test]
fn test_dlyap_g() {
    let a = m(&[&[-0.6, 0.0], &[-0.1, -0.4]]);
    let q = m(&[&[3.0, 1.0], &[1.0, 1.0]]);
    let e = m(&[&[1.0, 1.0], &[2.0, 1.0]]);
    let x = dlyap(a.as_ref(), q.as_ref(), None, Some(e.as_ref()), &MateqnOptions::default()).unwrap();
    zero_res(&(&a * &x * a.transpose() - &e * &x * e.transpose() + &q), "dlyap_g");
}

#[test]
fn test_dlyap_sylvester() {
    let o = MateqnOptions::default();
    let cases = [
        (m(&[&[5.0]]), m(&[&[4.0, 3.0], &[4.0, 3.0]]), m(&[&[2.0, 1.0]])),
        (
            m(&[&[2.0, 1.0], &[1.0, 2.0]]),
            m(&[&[1.0, 2.0], &[0.5, 0.1]]),
            m(&[&[1.0, 0.0], &[0.0, 1.0]]),
        ),
    ];
    for (a, b, c) in cases {
        let x = dlyap(a.as_ref(), b.as_ref(), Some(c.as_ref()), None, &o).unwrap();
        zero_res(&(&a * &x * b.transpose() - &x + &c), "dsylvester");
    }
}

#[test]
fn test_dlyap_sylvester_singular_scipy() {
    let a = m(&[&[2.0, 0.0], &[0.0, 3.0]]);
    let q = m(&[&[0.5, 0.0], &[0.0, 0.7]]);
    let c = m(&[&[1.0, 0.0], &[0.0, 1.0]]);
    let o = MateqnOptions { method: Some("scipy".into()), ..Default::default() };
    assert!(dlyap(a.as_ref(), q.as_ref(), Some(c.as_ref()), None, &o).is_err());
}

#[test]
fn test_lyap_g_singular_e_scipy() {
    let a = m(&[&[-1.0, 2.0], &[-3.0, -4.0]]);
    let q = m(&[&[3.0, 1.0], &[1.0, 1.0]]);
    let e = m(&[&[1.0, 2.0], &[2.0, 4.0]]);
    let o = MateqnOptions { method: Some("scipy".into()), ..Default::default() };
    assert!(lyap(a.as_ref(), q.as_ref(), None, Some(e.as_ref()), &o).is_err());
    assert!(dlyap(a.as_ref(), q.as_ref(), None, Some(e.as_ref()), &o).is_err());
}

#[test]
fn test_care() {
    let a = m(&[&[-2.0, -1.0], &[-1.0, -1.0]]);
    let q = m(&[&[0.0, 0.0], &[0.0, 1.0]]);
    let b = m(&[&[1.0, 0.0], &[0.0, 4.0]]);
    let (x, _, g) = care(a.as_ref(), b.as_ref(), q.as_ref(), None, None, None, &RiccatiOptions::default()).unwrap();
    zero_res(&(a.transpose() * &x + &x * &a - &x * &b * b.transpose() * &x + &q), "care");
    assert_mat_close(&g, &(b.transpose() * &x), 1e-9, 1e-12, "G");
}

fn care_g_check(b: Mat<f64>, r: Mat<f64>, s: Mat<f64>) {
    let a = m(&[&[-2.0, -1.0], &[-1.0, -1.0]]);
    let q = m(&[&[0.0, 0.0], &[0.0, 1.0]]);
    let e = m(&[&[2.0, 1.0], &[1.0, 2.0]]);
    let (x, _, g) = care(a.as_ref(), b.as_ref(), q.as_ref(), Some(r.as_ref()), Some(s.as_ref()), Some(e.as_ref()), &RiccatiOptions::default()).unwrap();
    let gref = control_rs::linalg::solve(r.as_ref(), (b.transpose() * &x * &e + s.transpose()).as_ref()).unwrap();
    assert_mat_close(&g, &gref, 1e-9, 1e-12, "G");
    zero_res(&(a.transpose() * &x * &e + e.transpose() * &x * &a - (e.transpose() * &x * &b + &s) * &gref + &q), "care_g");
}

#[test]
fn test_care_g() {
    care_g_check(m(&[&[1.0, 0.0], &[0.0, 4.0]]), m(&[&[2.0, 0.0], &[0.0, 1.0]]), Mat::zeros(2, 2));
}

#[test]
fn test_care_g2() {
    care_g_check(m(&[&[1.0], &[0.0]]), m(&[&[1.0]]), m(&[&[1.0], &[0.0]]));
}

fn dare_check(a: Mat<f64>, b: Mat<f64>, q: Mat<f64>, r: Mat<f64>, s: Option<Mat<f64>>, e: Option<Mat<f64>>) -> (Mat<f64>, Vec<control_rs::linalg::c64>, Mat<f64>) {
    let (x, l, g) = dare(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), s.as_ref().map(|v| v.as_ref()), e.as_ref().map(|v| v.as_ref()), &RiccatiOptions::default()).unwrap();
    let n = a.nrows();
    let s = s.unwrap_or_else(|| Mat::zeros(n, b.ncols()));
    let e = e.unwrap_or_else(|| Mat::identity(n, n));
    let gref = control_rs::linalg::solve((b.transpose() * &x * &b + &r).as_ref(), (b.transpose() * &x * &a + s.transpose()).as_ref()).unwrap();
    assert_mat_close(&g, &gref, 1e-9, 1e-12, "G");
    zero_res(&(e.transpose() * &x * &e - (a.transpose() * &x * &a - (a.transpose() * &x * &b + &s) * &gref + &q)), "dare");
    // closed-loop generalized eigenvalues inside the unit circle
    assert!(l.iter().all(|z| z.norm() < 1.0));
    (x, l, g)
}

#[test]
fn test_dare() {
    dare_check(m(&[&[-0.6, 0.0], &[-0.1, -0.4]]), m(&[&[2.0, 1.0], &[0.0, 1.0]]), m(&[&[2.0, 1.0], &[1.0, 0.0]]), Mat::identity(2, 2), None, None);
    dare_check(m(&[&[1.0, 0.0], &[-1.0, 1.0]]), m(&[&[1.0], &[0.0]]), m(&[&[0.0, 1.0], &[1.0, 1.0]]), m(&[&[2.0]]), None, None);
}

#[test]
fn test_dare_compare() {
    let (a, b) = (m(&[&[-0.6, 0.0], &[-0.1, -0.4]]), m(&[&[2.0, 1.0], &[0.0, 1.0]]));
    let q = m(&[&[2.0, 1.0], &[1.0, 0.0]]);
    let (x1, _, g1) = dare_check(a.clone(), b.clone(), q.clone(), Mat::identity(2, 2), None, None);
    let (x2, _, g2) = dare_check(a, b, q, Mat::identity(2, 2), Some(Mat::zeros(2, 2)), Some(Mat::identity(2, 2)));
    assert_mat_close(&x1, &x2, 1e-9, 1e-12, "X");
    assert_mat_close(&g1, &g2, 1e-9, 1e-12, "G");
}

#[test]
fn test_dare_g() {
    dare_check(
        m(&[&[-0.6, 0.0], &[-0.1, -0.4]]),
        m(&[&[1.0, 5.0], &[2.0, 4.0]]),
        m(&[&[2.0, 1.0], &[1.0, 3.0]]),
        Mat::identity(2, 2),
        Some(m(&[&[1.0, 0.0], &[2.0, 0.0]])),
        Some(m(&[&[2.0, 1.0], &[1.0, 2.0]])),
    );
}

#[test]
fn test_dare_g2() {
    dare_check(
        m(&[&[-0.6, 0.0], &[-0.1, -0.4]]),
        m(&[&[1.0], &[2.0]]),
        m(&[&[2.0, 1.0], &[1.0, 3.0]]),
        m(&[&[1.0]]),
        Some(m(&[&[1.0], &[2.0]])),
        Some(m(&[&[2.0, 1.0], &[1.0, 2.0]])),
    );
}

#[test]
fn test_raise() {
    use control_rs::Error;
    let o = MateqnOptions::default();
    let a = m(&[&[1.0, 0.0], &[-1.0, -1.0]]);
    let q = m(&[&[2.0, 1.0], &[1.0, 2.0]]);
    let c = m(&[&[1.0, 0.0], &[0.0, 1.0]]);
    let e = m(&[&[2.0, 1.0], &[1.0, 2.0]]);
    let afq = m(&[&[1.0, 0.0, 0.0], &[-1.0, -1.0, 0.0]]);
    let qfq = m(&[&[2.0, 1.0, 0.0], &[1.0, 2.0, 0.0]]);
    let qfs = m(&[&[2.0, 1.0], &[-1.0, 2.0]]);
    let cfd = m(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]);
    let efq = m(&[&[2.0, 1.0, 0.0], &[1.0, 2.0, 0.0]]);
    type F = fn(control_rs::linalg::MatRef<'_, f64>, control_rs::linalg::MatRef<'_, f64>, Option<control_rs::linalg::MatRef<'_, f64>>, Option<control_rs::linalg::MatRef<'_, f64>>, &MateqnOptions) -> control_rs::Result<Mat<f64>>;
    for f in [lyap as F, dlyap as F] {
        let dim = |r: control_rs::Result<Mat<f64>>| assert!(matches!(r, Err(Error::Dimension(_))), "{r:?}");
        let arg = |r: control_rs::Result<Mat<f64>>| assert!(matches!(r, Err(Error::Argument(_))), "{r:?}");
        dim(f(afq.as_ref(), q.as_ref(), None, None, &o));
        dim(f(a.as_ref(), qfq.as_ref(), None, None, &o));
        arg(f(a.as_ref(), qfs.as_ref(), None, None, &o));
        dim(f(afq.as_ref(), q.as_ref(), Some(c.as_ref()), None, &o));
        dim(f(a.as_ref(), qfq.as_ref(), Some(c.as_ref()), None, &o));
        dim(f(a.as_ref(), q.as_ref(), Some(cfd.as_ref()), None, &o));
        dim(f(a.as_ref(), qfq.as_ref(), None, Some(e.as_ref()), &o));
        dim(f(a.as_ref(), q.as_ref(), None, Some(efq.as_ref()), &o));
        arg(f(a.as_ref(), qfs.as_ref(), None, Some(e.as_ref()), &o));
        arg(f(a.as_ref(), q.as_ref(), Some(c.as_ref()), Some(e.as_ref()), &o));
    }
    let ro = RiccatiOptions::default();
    let b = m(&[&[1.0, 0.0], &[0.0, 1.0]]);
    let bf = m(&[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]]);
    let s = Mat::<f64>::zeros(2, 2);
    let sf = Mat::<f64>::zeros(2, 3);
    let ef = m(&[&[2.0, 1.0], &[1.0, 2.0], &[1.0, 2.0]]);
    let (r, rfs, rfq) = (q.clone(), qfs.clone(), qfq.clone());
    assert!(matches!(care(afq.as_ref(), b.as_ref(), q.as_ref(), None, None, None, &ro), Err(Error::Dimension(_))));
    assert!(matches!(care(a.as_ref(), b.as_ref(), qfq.as_ref(), None, None, None, &ro), Err(Error::Dimension(_))));
    assert!(matches!(care(a.as_ref(), bf.as_ref(), q.as_ref(), None, None, None, &ro), Err(Error::Dimension(_))));
    let one = m(&[&[1.0]]);
    assert!(matches!(care(one.as_ref(), b.as_ref(), one.as_ref(), None, None, None, &ro), Err(Error::Dimension(_))));
    assert!(matches!(care(a.as_ref(), b.as_ref(), qfs.as_ref(), None, None, None, &ro), Err(Error::Argument(_))));
    assert!(matches!(dare(a.as_ref(), b.as_ref(), q.as_ref(), rfs.as_ref(), None, None, &ro), Err(Error::Argument(_))));
    let both = |a: &Mat<f64>, b: &Mat<f64>, q: &Mat<f64>, r: &Mat<f64>, s: &Mat<f64>, e: &Mat<f64>| {
        [
            care(a.as_ref(), b.as_ref(), q.as_ref(), Some(r.as_ref()), Some(s.as_ref()), Some(e.as_ref()), &ro).map(|_| ()),
            dare(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), Some(s.as_ref()), Some(e.as_ref()), &ro).map(|_| ()),
        ]
    };
    for res in [
        both(&afq, &b, &q, &r, &s, &e),
        both(&a, &b, &qfq, &r, &s, &e),
        both(&a, &bf, &q, &r, &s, &e),
        both(&a, &b, &q, &r, &s, &ef),
        both(&a, &b, &q, &rfq, &s, &e),
        both(&a, &b, &q, &r, &sf, &e),
    ] {
        for x in res {
            assert!(matches!(x, Err(Error::Dimension(_))), "{x:?}");
        }
    }
    for res in [both(&a, &b, &qfs, &r, &s, &e), both(&a, &b, &q, &rfs, &s, &e)] {
        for x in res {
            assert!(matches!(x, Err(Error::Argument(_))), "{x:?}");
        }
    }
}

#[test]
fn test_is_symmetric_scale_aware() {
    // python _is_symmetric uses scipy.linalg.issymmetric: exact by default
    let a = m(&[&[-1.0, 0.0], &[0.0, -2.0]]);
    let q = m(&[&[1e8, 1e8], &[1e8 + 1e-8, 1e8]]);
    let r = lyap(a.as_ref(), q.as_ref(), None, None, &MateqnOptions::default());
    assert!(matches!(r, Err(control_rs::Error::Argument(_))));
    let o = MateqnOptions { symmetric_tol: Some((1e-12, 0.0)), ..Default::default() };
    assert!(lyap(a.as_ref(), q.as_ref(), None, None, &o).is_ok());
}

#[test]
fn test_is_symmetric_rejects_asymmetric() {
    let a = m(&[&[-1.0, 0.0], &[0.0, -2.0]]);
    let q = m(&[&[1.0, 2.0], &[5.0, 1.0]]);
    assert!(matches!(lyap(a.as_ref(), q.as_ref(), None, None, &MateqnOptions::default()), Err(control_rs::Error::Argument(_))));
}
