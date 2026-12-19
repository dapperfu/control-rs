//! Input loading and result encoding shared by the TP-001 benchmark cases.

use std::path::PathBuf;

use control_rs::{CMat, IoOptions, Mat, StateSpace, Timebase, TransferFunction, c64, tf_siso};
use serde_json::{Map, Value};

/// Named flat float arrays; keys starting with `set:` hold complex sets as re,im pairs.
pub type Out = Vec<(String, Vec<f64>)>;

/// Purpose: Locate the committed benchmark systems and the derived inputs written by `tools/bench_python.py gen`.
/// Rationale: Both harnesses read the same files, so the inputs are identical.
/// Reference: Req: TP-BENCH-002, plans/20261219_124159_port-python-control-to-rust.md
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(path: PathBuf) -> Value {
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("benchmark input is valid JSON")
}

/// Row-major JSON matrix to a faer matrix (an empty list is 0 x 0).
pub fn mat(v: &Value) -> Mat<f64> {
    let rows: Vec<Vec<f64>> = v
        .as_array()
        .expect("matrix")
        .iter()
        .map(|r| r.as_array().expect("row").iter().map(|x| x.as_f64().expect("number")).collect())
        .collect();
    let nc = rows.first().map_or(0, |r| r.len());
    Mat::from_fn(rows.len(), nc, |i, j| rows[i][j])
}

fn vecf(v: &Value) -> Vec<f64> {
    v.as_array().expect("vector").iter().map(|x| x.as_f64().expect("number")).collect()
}

/// Purpose: Load `benches/data/<prefix>_n<N>.json` as a state-space system.
/// Rationale: The systems come from python-control rss/drss with seed N (tools/gen_bench_systems.py).
/// Reference: Req: TP-BENCH-002, plans/20261219_124159_port-python-control-to-rust.md
pub fn load_ss(prefix: &str, n: usize) -> StateSpace {
    let d = read(root().join(format!("benches/data/{prefix}_n{n}.json")));
    let dt = match &d["dt"] {
        Value::Null => Timebase::Continuous,
        Value::Bool(true) => Timebase::DiscreteUnspecified,
        v => Timebase::Discrete(v.as_f64().expect("dt")),
    };
    StateSpace::new_dt(mat(&d["A"]), mat(&d["B"]), mat(&d["C"]), mat(&d["D"]), dt)
        .expect("benchmark system is valid")
}

/// Derived input JSON object from `target/bench_data/<name>`.
pub fn load_derived(name: &str) -> Map<String, Value> {
    match read(root().join("target/bench_data").join(name)) {
        Value::Object(m) => m,
        _ => panic!("{name}: expected an object"),
    }
}

/// SISO transfer function `target/bench_data/tf_n<N>.json` (ss2tf of system N, channel 0,0).
pub fn load_tf(n: usize) -> TransferFunction {
    let d = load_derived(&format!("tf_n{n}.json"));
    tf_siso(&vecf(&d["num"]), &vecf(&d["den"]), &IoOptions::default()).expect("valid tf")
}

/// Row-major flattening, as numpy `ravel`.
pub fn flat(m: &Mat<f64>) -> Vec<f64> {
    (0..m.nrows()).flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)])).collect()
}

/// Complex values as interleaved re,im pairs.
pub fn cset(v: &[c64]) -> Vec<f64> {
    v.iter().flat_map(|z| [z.re, z.im]).collect()
}

/// Row-major real and imaginary parts of a complex matrix.
pub fn cmat(m: &CMat) -> (Vec<f64>, Vec<f64>) {
    let idx = || (0..m.nrows()).flat_map(|i| (0..m.ncols()).map(move |j| (i, j)));
    (idx().map(|ij| m[ij].re).collect(), idx().map(|ij| m[ij].im).collect())
}

/// JSON form of a case result: `{name: [..]}`, non-finite values as strings.
pub fn to_json(out: &Out) -> Value {
    let num = |x: f64| {
        if x.is_finite() {
            Value::from(x)
        } else if x.is_nan() {
            Value::from("nan")
        } else if x > 0.0 {
            Value::from("inf")
        } else {
            Value::from("-inf")
        }
    };
    Value::Object(
        out.iter()
            .map(|(k, v)| (k.clone(), Value::Array(v.iter().map(|&x| num(x)).collect())))
            .collect(),
    )
}
