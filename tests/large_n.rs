//! Regression tests at the TP-001 benchmark sizes (benches/data/ss_n<N>.json):
//! invariant zeros, Hankel singular values and stability margins. Expected
//! values: tests/fixtures/large_n.json from tools/gen_large_n_fixture.py.

mod common;

use control_rs::{Lti, StateSpace, c64};
use serde_json::Value;

fn load(n: usize) -> StateSpace {
    let path = format!("{}/benches/data/ss_n{n}.json", env!("CARGO_MANIFEST_DIR"));
    let d: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let m = |v: &Value| common::fx_mat(v);
    StateSpace::new(m(&d["A"]), m(&d["B"]), m(&d["C"]), m(&d["D"])).unwrap()
}

fn expected(key: &str) -> Value {
    common::fixture("large_n")[key].clone()
}

/// python's scipy fallback (QZ on the square Rosenbrock pencil) also returns
/// a few spurious huge "zeros" that are numerically infinite eigenvalues; the
/// AB08ND path removes them, so only python zeros below `zmax` are compared.
fn check_zeros(n: usize, zmax: f64, rtol: f64) {
    let mut z = load(n).zeros().unwrap();
    let py: Vec<c64> = common::vec_c(&expected(&format!("zeros_n{n}")))
        .into_iter()
        .filter(|z| z.norm() < zmax)
        .collect();
    assert_eq!(z.len(), py.len(), "number of zeros at n={n}");
    for b in &py {
        let (k, d) = z
            .iter()
            .map(|a| (a - b).norm())
            .enumerate()
            .min_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap();
        assert!(d <= rtol * (1.0 + b.norm()), "python zero {b} unmatched at n={n} (nearest {})", z[k]);
        z.swap_remove(k);
    }
}

/// Regression: faer's eigenvalue-only QZ returned beta = 0 for most of a
/// 56 x 56 pencil, so only 4 of 56 zeros were reported.
#[test]
fn zeros_n64() {
    // Different QZ reductions (AB08ND-reduced pencil vs full pencil): 1e-6.
    check_zeros(64, f64::INFINITY, 1e-6);
}

#[test]
fn zeros_n256() {
    // python: 224 zeros plus 4 spurious ones above 1e8 (see check_zeros).
    check_zeros(256, 1e8, 1e-6);
}
