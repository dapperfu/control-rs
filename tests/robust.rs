//! Port of python-control/control/tests/robust_test.py
//! (fixture cases in tests/fixtures/robust.json).
//! Requirements: SRS-ROBUST-001, SRS-ROBUST-002, SRS-ROBUST-003, SRS-ROBUST-004.
//!
//! python's hinfsyn/h2syn/mixsyn tests need slycot (no fixture); the
//! expected values below are the Octave/SB10AD numbers quoted in the python
//! tests, plus closed-loop checks (stability, ||CL||inf <= gamma).

mod common;

use common::*;
use control_rs::linalg::{Mat, mat, polymul};
use control_rs::lti::System;
use control_rs::robust::{augw, h2syn, hinfsyn, mixsyn};
use control_rs::statesp::StateSpace;
use control_rs::sysnorm::{SystemNormOptions, system_norm};
use control_rs::xferfcn::tf_siso;
use control_rs::{IoOptions, InputOutputSystem, Lti};

fn ss4(a: &[&[f64]], b: &[&[f64]], c: &[&[f64]], d: &[&[f64]]) -> StateSpace {
    StateSpace::new(mat(a).unwrap(), mat(b).unwrap(), mat(c).unwrap(), mat(d).unwrap()).unwrap()
}

fn test_plant() -> StateSpace {
    ss4(&[&[-1.0]], &[&[1.0, 1.0]], &[&[1.0], &[1.0]], &[&[0.0, 1.0], &[1.0, 0.0]])
}

fn hinf(s: &StateSpace) -> f64 {
    let o = SystemNormOptions {
        print_warning: false,
        ..Default::default()
    };
    system_norm(&System::Ss(s.clone()), f64::INFINITY, &o).unwrap()
}

#[test]
fn test_hinfsyn() {
    let r = hinfsyn(&test_plant(), 1, 1).unwrap();
    let t = 1e-6;
    assert_mat_close(&r.k.a, &mat(&[&[-3.0]]).unwrap(), 0.0, t, "K.A");
    assert_mat_close(&r.k.b, &mat(&[&[1.0]]).unwrap(), 0.0, t, "K.B");
    assert_mat_close(&r.k.c, &mat(&[&[-1.0]]).unwrap(), 0.0, t, "K.C");
    assert_mat_close(&r.k.d, &mat(&[&[0.0]]).unwrap(), 0.0, t, "K.D");
    assert_mat_close(&r.cl.a, &mat(&[&[-1.0, -1.0], &[1.0, -3.0]]).unwrap(), 0.0, t, "CL.A");
    assert_mat_close(&r.cl.b, &mat(&[&[1.0], &[1.0]]).unwrap(), 0.0, t, "CL.B");
    assert_mat_close(&r.cl.c, &mat(&[&[1.0, -1.0]]).unwrap(), 0.0, t, "CL.C");
    assert_mat_close(&r.cl.d, &mat(&[&[0.0]]).unwrap(), 0.0, t, "CL.D");
}

#[test]
fn test_h2syn() {
    let k = h2syn(&test_plant(), 1, 1).unwrap();
    let t = 1e-9;
    assert_mat_close(&k.a, &mat(&[&[-3.0]]).unwrap(), 0.0, t, "K.A");
    assert_mat_close(&k.b, &mat(&[&[1.0]]).unwrap(), 0.0, t, "K.B");
    assert_mat_close(&k.c, &mat(&[&[-1.0]]).unwrap(), 0.0, t, "K.C");
    assert_mat_close(&k.d, &mat(&[&[0.0]]).unwrap(), 0.0, t, "K.D");
}

#[test]
fn augw_fixtures() {
    let f = fixture("robust");
    for name in ["augw_w1", "augw_w1_w2_w3"] {
        let (i, e) = case(&f, name);
        let g = System::Ss(fx_ss(&i["g"]));
        let w = |k: &str| i.get(k).map(|v| System::Ss(fx_ss(v)));
        let (w1, w2, w3) = (w("w1"), w("w2"), w("w3"));
        let p = augw(&g, w1.as_ref(), w2.as_ref(), w3.as_ref()).unwrap();
        let want = fx_ss(&e["P"]);
        assert_mat_close(&p.a, &want.a, RTOL, ATOL, "A");
        assert_mat_close(&p.b, &want.b, RTOL, ATOL, "B");
        assert_mat_close(&p.c, &want.c, RTOL, ATOL, "C");
        assert_mat_close(&p.d, &want.d, RTOL, ATOL, "D");
    }
}

#[test]
fn augw_errors() {
    let g1 = System::Ss(ss4(&[&[-1.0]], &[&[1.0]], &[&[1.0]], &[&[0.0]]));
    let eye2 = Mat::<f64>::identity(2, 2);
    let g2 = System::Ss(StateSpace::new(-&eye2, eye2.clone(), eye2.clone(), Mat::zeros(2, 2)).unwrap());
    assert!(augw(&g1, None, None, None).is_err());
    assert!(augw(&g1, Some(&g2), None, None).is_err());
    assert!(augw(&g1, None, Some(&g2), None).is_err());
    assert!(augw(&g1, None, None, Some(&g2)).is_err());
}

#[test]
fn mixsyn_siso() {
    // Skogestad & Postlethwaite, Example 2.11
    let o = IoOptions::default();
    let den = polymul(&polymul(&[10.0, 1.0], &[0.05, 1.0]), &[0.05, 1.0]);
    let g = System::Tf(tf_siso(&[200.0], &den, &o).unwrap());
    let (m, wb, a) = (1.5, 10.0, 1e-4);
    let w1 = System::Tf(tf_siso(&[1.0 / m, wb], &[1.0, wb * a], &o).unwrap());
    let w2 = System::Tf(tf_siso(&[1.0], &[1.0], &o).unwrap());
    let p = augw(&g, Some(&w1), Some(&w2), None).unwrap();
    let r = hinfsyn(&p, 1, 1).unwrap();
    let (k, cl, (gam, rcond)) = mixsyn(&g, Some(&w1), Some(&w2), None).unwrap();
    assert_close(gam, 1.37, 0.0, 1e-2, "gamma");
    assert_eq!(k.a, r.k.a);
    assert_eq!(k.b, r.k.b);
    assert_eq!(k.c, r.k.c);
    assert_eq!(k.d, r.k.d);
    /*
     * Purpose: Check SB10AD's RCOND against python-control with slycot 0.7.1.
     * Rationale: python gives [1, 1, 6.6e-10, 0]; rcond(Y) is exactly 0 at the scanned gamma_opt and rcond(X) is a near-zero condition estimate whose digits are rounding noise.
     */
    assert_eq!(&rcond[..2], &[1.0, 1.0]);
    assert!(rcond[2] < 1e-8 && rcond[3] == 0.0, "rcond {rcond:?}");
    // closed loop is stable and meets the bound
    assert!(cl.poles().unwrap().iter().all(|p| p.re < 0.0));
    let n = hinf(&cl);
    /*
     * Purpose: Check the closed loop meets the synthesized gamma within numerical accuracy.
     * Rationale: Bisection stops next to gamma_opt, where X diverges (rcond(I+X) ~ 1e-13 here), so the central controller's achieved norm can exceed gamma by a few ppm.
     * Assumptions: hinfsyn bisects gamma to GTOL = 1e-6 relative accuracy.
     */
    assert!(n <= gam * (1.0 + 1e-5), "||CL|| {n} > gamma {gam}");
    assert!(n >= gam * 0.99, "||CL|| {n} far below gamma {gam}");
}

#[test]
fn hinfsyn_mimo_closed_loop_bound() {
    // MIMO plant from robust_test.py with W1, W2, W3 weighting
    let g = ss4(
        &[&[-1.0, -2.0], &[-3.0, -4.0]],
        &[&[1.0, 0.0], &[0.0, 1.0]],
        &[&[1.0, 0.0], &[0.0, 1.0]],
        &[&[0.0, 0.0], &[0.0, 0.0]],
    );
    let w1 = ss4(&[&[-2.0]], &[&[2.0]], &[&[1.0]], &[&[2.0]]);
    let w2 = ss4(&[&[-3.0]], &[&[3.0]], &[&[1.0]], &[&[0.1]]);
    let (k, cl, (gam, _)) = mixsyn(
        &System::Ss(g.clone()),
        Some(&System::Ss(w1)),
        Some(&System::Ss(w2)),
        None,
    )
    .unwrap();
    assert_eq!((k.ninputs(), k.noutputs()), (2, 2));
    assert!(cl.poles().unwrap().iter().all(|p| p.re < 0.0));
    let n = hinf(&cl);
    assert!(n <= gam * (1.0 + 1e-6) && n >= gam * 0.99, "{n} vs {gam}");
}

#[test]
fn synthesis_rank_errors() {
    // D12 = 0: not full column rank
    let p = ss4(&[&[-1.0]], &[&[1.0, 1.0]], &[&[1.0], &[1.0]], &[&[0.0, 0.0], &[1.0, 0.0]]);
    assert!(hinfsyn(&p, 1, 1).is_err());
    assert!(h2syn(&p, 1, 1).is_err());
}

/// Frequency-domain check of the augmented plant: at several points s,
/// P(s) = [[W1, -W1 G], [0, W2], [0, W3 G], [I, -G]] (python siso_almost_equal
/// on each channel compares the same transfer functions). A SISO weight is
/// expanded to w*I as augw does.
fn check_augw(g: &StateSpace, w1: Option<&StateSpace>, w2: Option<&StateSpace>, w3: Option<&StateSpace>) {
    use control_rs::linalg::{CMat, c64};
    let ny = g.noutputs();
    let nu = g.ninputs();
    let ws = |w: Option<&StateSpace>| w.map(|w| System::Ss(w.clone()));
    let p = augw(&System::Ss(g.clone()), ws(w1).as_ref(), ws(w2).as_ref(), ws(w3).as_ref()).unwrap();
    let nz: usize = [(w1, ny), (w2, nu), (w3, ny)].iter().filter(|(w, _)| w.is_some()).map(|(_, n)| n).sum();
    assert_eq!(p.noutputs(), nz + ny);
    assert_eq!(p.ninputs(), ny + nu);
    let expand = |w: &StateSpace, n: usize, s: c64| -> CMat {
        let m = w.eval_at(s).unwrap();
        if m.nrows() == 1 && n > 1 { CMat::from_fn(n, n, |i, j| if i == j { m[(0, 0)] } else { c64::new(0.0, 0.0) }) } else { m }
    };
    for s in [c64::new(0.0, 0.3), c64::new(0.5, 1.0), c64::new(-0.2, 4.0)] {
        let pv = p.eval_at(s).unwrap();
        let gv = g.eval_at(s).unwrap();
        let z = c64::new(0.0, 0.0);
        let mut want = CMat::from_fn(nz + ny, ny + nu, |_, _| z);
        let mut row = 0;
        let mut put = |r0: usize, c0: usize, m: &CMat| {
            for i in 0..m.nrows() {
                for j in 0..m.ncols() {
                    want[(r0 + i, c0 + j)] = m[(i, j)];
                }
            }
        };
        if let Some(w) = w1 {
            let wv = expand(w, ny, s);
            put(row, 0, &wv);
            put(row, ny, &(-(&wv * &gv)));
            row += ny;
        }
        if let Some(w) = w2 {
            put(row, ny, &expand(w, nu, s));
            row += nu;
        }
        if let Some(w) = w3 {
            put(row, ny, &(&expand(w, ny, s) * &gv));
            row += ny;
        }
        put(row, 0, &CMat::from_fn(ny, ny, |i, j| if i == j { c64::new(1.0, 0.0) } else { z }));
        put(row, ny, &(-&gv));
        for i in 0..want.nrows() {
            for j in 0..want.ncols() {
                assert!((pv[(i, j)] - want[(i, j)]).norm() <= 1e-9 * (1.0 + want[(i, j)].norm()), "P[{i},{j}] at {s}: {} vs {}", pv[(i, j)], want[(i, j)]);
            }
        }
    }
}

fn siso_g() -> StateSpace {
    ss4(&[&[-1.0]], &[&[1.0]], &[&[1.0]], &[&[1.0]])
}

fn mimo_g() -> StateSpace {
    ss4(&[&[-1.0, -2.0], &[-3.0, -4.0]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[1.0, 0.0], &[0.0, 1.0]], &[&[1.0, 0.0], &[0.0, 1.0]])
}

fn w(p: f64, b: f64, d: f64) -> StateSpace {
    ss4(&[&[-p]], &[&[b]], &[&[1.0]], &[&[d]])
}

#[test]
fn test_siso_w1() {
    check_augw(&siso_g(), Some(&w(2.0, 2.0, 2.0)), None, None);
}

#[test]
fn test_siso_w2() {
    check_augw(&siso_g(), None, Some(&w(2.0, 1.0, 2.0)), None);
}

#[test]
fn test_siso_w3() {
    check_augw(&siso_g(), None, None, Some(&w(2.0, 1.0, 2.0)));
}

#[test]
fn test_siso_w123() {
    check_augw(&siso_g(), Some(&w(2.0, 2.0, 2.0)), Some(&w(3.0, 3.0, 3.0)), Some(&w(4.0, 4.0, 4.0)));
}

fn mimo_w2() -> StateSpace {
    w(3.0, 3.0, 3.0).append(&w(4.0, 4.0, 4.0)).unwrap()
}

fn mimo_w3() -> StateSpace {
    ss4(&[&[-4.0, -5.0], &[-6.0, -7.0]], &[&[2.0, 3.0], &[5.0, 7.0]], &[&[11.0, 13.0], &[17.0, 19.0]], &[&[23.0, 29.0], &[31.0, 37.0]])
}

#[test]
fn test_mimo_w1() {
    check_augw(&mimo_g(), Some(&w(2.0, 2.0, 2.0)), None, None);
}

#[test]
fn test_mimo_w2() {
    check_augw(&mimo_g(), None, Some(&w(2.0, 2.0, 2.0)), None);
}

#[test]
fn test_mimo_w3() {
    check_augw(&mimo_g(), None, None, Some(&w(2.0, 2.0, 2.0)));
}

#[test]
fn test_mimo_w123() {
    check_augw(&mimo_g(), Some(&w(2.0, 2.0, 2.0)), Some(&mimo_w2()), Some(&mimo_w3()));
}
