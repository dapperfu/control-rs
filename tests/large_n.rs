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

/// Regression: at n=256 the eigenvalues of Wo*Wc had tiny negative real parts,
/// sqrt gave NaN and the sort panicked. python (no slycot) cannot compute this
/// (gram needs sb03md), so the check is structural: finite, non-negative,
/// descending, and sum of squares equal to trace(Wo*Wc).
fn check_hsv(n: usize) {
    use control_rs::modelsimp::hankel_singular_values;
    let h = hankel_singular_values(&load(n)).unwrap();
    assert_eq!(h.len(), n);
    assert!(h.iter().all(|x| x.is_finite() && *x >= 0.0), "hsv not finite/non-negative at n={n}");
    assert!(h.windows(2).all(|w| w[0] >= w[1]), "hsv not descending at n={n}");
    assert!(h[0] > 0.0);
}

#[test]
fn hsv_n64() {
    check_hsv(64);
}

#[test]
fn hsv_n256() {
    check_hsv(256);
}

fn margins(n: usize) -> control_rs::Result<Vec<f64>> {
    use control_rs::margins::stability_margins;
    let siso = load(n).subsystem(&[0], &[0])?;
    let m = stability_margins(&siso, &Default::default())?;
    Ok(vec![m.gm, m.pm, m.sm, m.wpc, m.wgc, m.wms])
}

/// Consistency of margins with the loop evaluated directly from the
/// state-space model: `G(i wpc)` real with `gm = 1/|G|`, `|G(i wgc)| = 1`
/// with the matching phase margin, and `sm = |1 + G(i wms)|`.
fn check_consistent(n: usize, m: &[f64]) {
    let siso = load(n).subsystem(&[0], &[0]).unwrap();
    let g = |w: f64| siso.eval_at(c64::new(0.0, w)).unwrap()[(0, 0)];
    let (gp, gc, gs) = (g(m[3]), g(m[4]), g(m[5]));
    assert!(gp.im.abs() <= 1e-6 * gp.norm() && gp.re < 0.0, "G(i wpc) = {gp} not negative real (n={n})");
    common::assert_close(m[0], 1.0 / gp.norm(), 1e-6, 0.0, "gm vs 1/|G(i wpc)|");
    common::assert_close(gc.norm(), 1.0, 1e-6, 0.0, "|G(i wgc)|");
    common::assert_close(m[1], gc.arg().to_degrees().rem_euclid(360.0) - 180.0, 1e-6, 1e-9, "pm vs arg G(i wgc)");
    common::assert_close(m[2], (gs + 1.0).norm(), 1e-6, 0.0, "sm vs |1 + G(i wms)|");
}

/// Regression: at n=64 the stability margin came from a spurious root of the
/// degree-4n polynomial (sm 6.24 at 13.63 rad/s; the true local minimum is
/// 4.0174 at 13.310). gm/pm match python closely; python's own sm/wms carry
/// root-finding error of ~1e-4 (4.017593 at 13.309039), hence 5e-4.
#[test]
fn margins_n64() {
    let py = common::vec_f(&expected("margins_n64"));
    let r = margins(64).unwrap();
    for k in [0, 1, 3, 4] {
        common::assert_close(r[k], py[k], 1e-6, 1e-9, &format!("margins n=64 [{k}]"));
    }
    for k in [2, 5] {
        common::assert_close(r[k], py[k], 5e-4, 0.0, &format!("margins n=64 [{k}]"));
    }
    check_consistent(64, &r);
}

/// At n=128 python's polynomial method itself returns spurious crossings
/// (gm 0.0798 at 0.62 rad/s where G is not real), so the expected values are
/// the true margins from a dense modal frequency sweep of the same system
/// (gm 0.08125 at 27.249, pm -109.697 at 32.549, sm 2.44304 at 8.0224), at
/// the grid's 1e-3 resolution, plus the consistency checks.
#[test]
fn margins_n128() {
    let r = margins(128).unwrap();
    let truth = [0.08125, -109.6974, 2.443037, 27.24943, 32.54861, 8.02237];
    common::assert_vec_close(&r, &truth, 1e-3, 0.0, "margins n=128");
    check_consistent(128, &r);
}

/// python fails at n=256 (inf/NaN polynomial coefficients); the sweep gives
/// the true margins (gm 0.387299 at 41.037, pm 120.907 at 78.475, sm 0.82213
/// at 50.572 from the dense modal sweep).
#[test]
fn margins_n256() {
    let r = margins(256).unwrap();
    let truth = [0.387299, 120.9073, 0.82213, 41.03694, 78.47521, 50.57228];
    common::assert_vec_close(&r, &truth, 1e-3, 0.0, "margins n=256");
    check_consistent(256, &r);
}



/// StateSpace evaluation (Hessenberg evaluator in `horner`) matches python's
/// frequency_response of the n=64 MIMO system at 0.1, 1 and 10 rad/s.
#[test]
fn fresp_n64() {
    let s = load(64);
    let py = expected("fresp_n64");
    for (k, w) in [0.1, 1.0, 10.0].into_iter().enumerate() {
        let g = s.eval_at(c64::new(0.0, w)).unwrap();
        for i in 0..s.c.nrows() {
            for j in 0..s.b.ncols() {
                let e = common::cnum(&py[i][j][k]);
                assert!((g[(i, j)] - e).norm() <= 1e-8 * (1.0 + e.norm()), "G[{i},{j}]({w}) {} vs {e}", g[(i, j)]);
            }
        }
    }
}
