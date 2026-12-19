//! Shared helpers for integration tests: fixture loading (schema in
//! tests/fixtures/README.md) and tolerance assertions (SSS-NUM-001).
#![allow(dead_code)]

use control_rs::linalg::{Mat, c64};
use control_rs::{FrequencyResponseData, StateSpace, Timebase, TransferFunction};
use serde_json::Value;

/// Default tolerances of the brief: rtol 1e-9, atol 1e-12.
pub const RTOL: f64 = 1e-9;
pub const ATOL: f64 = 1e-12;

/// Load `tests/fixtures/<module>.json`.
pub fn fixture(module: &str) -> Value {
    let path = format!(
        "{}/tests/fixtures/{module}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let s = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&s).expect("valid fixture JSON")
}

/// One fixture case `(inputs, expected)`.
pub fn case<'a>(fx: &'a Value, name: &str) -> (&'a Value, &'a Value) {
    let c = fx
        .get(name)
        .unwrap_or_else(|| panic!("missing fixture case {name}"));
    (&c["inputs"], &c["expected"])
}

/// Real number (accepts "nan", "inf", "-inf").
pub fn num(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) => match s.as_str() {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            _ => panic!("bad number {s}"),
        },
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => panic!("not a number: {v}"),
    }
}

/// Complex number `[re, im]` or a real.
pub fn cnum(v: &Value) -> c64 {
    match v {
        Value::Array(a) if a.len() == 2 => c64::new(num(&a[0]), num(&a[1])),
        _ => c64::new(num(v), 0.0),
    }
}

/// Real vector (a scalar becomes a 1-vector).
pub fn vec_f(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().map(num).collect(),
        _ => vec![num(v)],
    }
}

/// Complex vector.
pub fn vec_c(v: &Value) -> Vec<c64> {
    match v {
        Value::Array(a) => a.iter().map(cnum).collect(),
        _ => vec![cnum(v)],
    }
}

/// Real matrix; `[]` is `0 x 0`, a 1-D list is a row.
pub fn fx_mat(v: &Value) -> Mat<f64> {
    let rows = v.as_array().expect("matrix");
    if rows.is_empty() {
        return Mat::zeros(0, 0);
    }
    if !rows[0].is_array() {
        let r = vec_f(v);
        return Mat::from_fn(1, r.len(), |_, j| r[j]);
    }
    let r: Vec<Vec<f64>> = rows.iter().map(vec_f).collect();
    Mat::from_fn(r.len(), r[0].len(), |i, j| r[i][j])
}

/// Timebase encoding of the fixtures.
pub fn dt(v: &Value) -> Timebase {
    match v {
        Value::Null => Timebase::Unspecified,
        Value::Bool(true) => Timebase::DiscreteUnspecified,
        Value::Bool(false) => Timebase::Continuous,
        _ => Timebase::from_f64(num(v)).unwrap(),
    }
}

/// State-space system `{"A","B","C","D","dt"}`.
pub fn fx_ss(v: &Value) -> StateSpace {
    let (a, b, c, d) = (
        fx_mat(&v["A"]),
        fx_mat(&v["B"]),
        fx_mat(&v["C"]),
        fx_mat(&v["D"]),
    );
    let n = a.nrows();
    let m = if b.ncols() > 0 { b.ncols() } else { d.ncols() };
    let p = if c.nrows() > 0 { c.nrows() } else { d.nrows() };
    let b = if b.nrows() == 0 { Mat::zeros(n, m) } else { b };
    let c = if c.nrows() == 0 { Mat::zeros(p, n) } else { c };
    StateSpace::new_dt(a, b, c, d, dt(&v["dt"])).expect("fixture ss")
}

/// Polynomial matrix `[i][j][k]`.
pub fn polys(v: &Value) -> Vec<Vec<Vec<f64>>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(vec_f).collect())
        .collect()
}

/// Transfer function `{"num","den","dt"}`.
pub fn fx_tf(v: &Value) -> TransferFunction {
    TransferFunction::new_dt(polys(&v["num"]), polys(&v["den"]), dt(&v["dt"])).expect("fixture tf")
}

/// FRD `{"omega","fresp"}`.
pub fn fx_frd(v: &Value) -> FrequencyResponseData {
    let fresp = v["fresp"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(vec_c).collect())
        .collect();
    FrequencyResponseData::new(fresp, vec_f(&v["omega"]), Timebase::Unspecified)
        .expect("fixture frd")
}

/// `|a - b| <= atol + rtol |b|` with nan == nan and equal infinities.
pub fn close(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= atol + rtol * b.abs()
}

pub fn assert_close(a: f64, b: f64, rtol: f64, atol: f64, what: &str) {
    assert!(close(a, b, rtol, atol), "{what}: {a} != {b}");
}

pub fn assert_vec_close(a: &[f64], b: &[f64], rtol: f64, atol: f64, what: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{what}: length {} != {}",
        a.len(),
        b.len()
    );
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_close(*x, *y, rtol, atol, &format!("{what}[{i}]"));
    }
}

pub fn assert_cvec_close(a: &[c64], b: &[c64], rtol: f64, atol: f64, what: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{what}: length {} != {}  ({a:?} vs {b:?})",
        a.len(),
        b.len()
    );
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x.re.is_nan() && y.re.is_nan()) || (x - y).norm() <= atol + rtol * y.norm(),
            "{what}[{i}]: {x} != {y}"
        );
    }
}

pub fn assert_mat_close(a: &Mat<f64>, b: &Mat<f64>, rtol: f64, atol: f64, what: &str) {
    assert_eq!(
        (a.nrows(), a.ncols()),
        (b.nrows(), b.ncols()),
        "{what}: shape"
    );
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            assert_close(
                a[(i, j)],
                b[(i, j)],
                rtol,
                atol,
                &format!("{what}[{i},{j}]"),
            );
        }
    }
}

/// numpy.sort_complex.
pub fn sorted(mut v: Vec<c64>) -> Vec<c64> {
    control_rs::linalg::sort_complex(&mut v);
    v
}

/// Compare transfer functions coefficient-wise after normalizing each
/// entry so the denominator is monic (realizations may scale differently).
pub fn assert_tf_close(
    a: &TransferFunction,
    b: &TransferFunction,
    rtol: f64,
    atol: f64,
    what: &str,
) {
    use control_rs::InputOutputSystem;
    assert_eq!(a.shape(), b.shape(), "{what}: shape");
    for i in 0..a.noutputs() {
        for j in 0..a.ninputs() {
            let norm = |n: &[f64], d: &[f64]| -> (Vec<f64>, Vec<f64>) {
                let s = d[0];
                (
                    n.iter().map(|x| x / s).collect(),
                    d.iter().map(|x| x / s).collect(),
                )
            };
            let (na, da) = norm(&a.num[i][j], &a.den[i][j]);
            let (nb, db) = norm(&b.num[i][j], &b.den[i][j]);
            assert_vec_close(
                &strip(&na, 1e-10),
                &strip(&nb, 1e-10),
                rtol,
                atol,
                &format!("{what} num[{i}][{j}]"),
            );
            assert_vec_close(&da, &db, rtol, atol, &format!("{what} den[{i}][{j}]"));
        }
    }
}

/// Strip leading coefficients that are zero up to `tol` (relative to the max).
pub fn strip(p: &[f64], tol: f64) -> Vec<f64> {
    let m = p.iter().fold(0.0f64, |a, x| a.max(x.abs())).max(1e-300);
    match p.iter().position(|x| x.abs() > tol * m) {
        Some(k) => p[k..].to_vec(),
        None => vec![0.0],
    }
}

/// Compare two state-space systems through their transfer matrices at a
/// few test points (realizations may differ by a similarity transform).
pub fn assert_ss_equiv(a: &StateSpace, b: &StateSpace, rtol: f64, what: &str) {
    use control_rs::{InputOutputSystem, Lti};
    assert_eq!(a.shape(), b.shape(), "{what}: shape");
    assert_eq!(a.nstates(), b.nstates(), "{what}: nstates");
    for s in [c64::new(0.3, 0.7), c64::new(-0.2, 2.0), c64::new(1.5, -0.4)] {
        let (ra, rb) = (a.eval_at(s).unwrap(), b.eval_at(s).unwrap());
        for i in 0..ra.nrows() {
            for j in 0..ra.ncols() {
                assert!(
                    (ra[(i, j)] - rb[(i, j)]).norm() <= 1e-12 + rtol * rb[(i, j)].norm(),
                    "{what} at {s}: {} != {}",
                    ra[(i, j)],
                    rb[(i, j)]
                );
            }
        }
    }
}
