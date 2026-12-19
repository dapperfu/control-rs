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
    assert!(rcond.iter().all(|x| *x > 0.0 && *x <= 1.0));
    // closed loop is stable and meets the bound
    assert!(cl.poles().unwrap().iter().all(|p| p.re < 0.0));
    let n = hinf(&cl);
    assert!(n <= gam * (1.0 + 1e-6), "||CL|| {n} > gamma {gam}");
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
