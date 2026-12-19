//! Port of python-control/control/tests/canonical_test.py plus the
//! tests/fixtures/canonical.json cases. The fixture skips the slycot cases
//! (modal_form, bdschur); those are verified here by similarity and
//! block-structure identities, as the python tests do.
//! Requirements: SRS-CANONICAL-001..006.

mod common;

use common::*;
use control_rs::linalg::{Mat, eigvals, eye, inv, mat, poly, solve};
use control_rs::*;

fn m(rows: &[&[f64]]) -> Mat<f64> {
    mat(rows).unwrap()
}
fn ssys(a: Mat<f64>, b: Mat<f64>, c: Mat<f64>, d: Mat<f64>, dt: Timebase) -> StateSpace {
    StateSpace::new_dt(a, b, c, d, dt).unwrap()
}
fn close(a: &Mat<f64>, b: &Mat<f64>, what: &str) {
    assert_mat_close(a, b, 1e-6, 1e-6, what);
}

fn t_true() -> Mat<f64> {
    m(&[
        &[-0.27144004, -0.39933167, 0.75634684, 0.44135471],
        &[-0.74855725, -0.39136285, -0.18142339, -0.50356997],
        &[-0.40688007, 0.81416369, 0.38002113, -0.16483334],
        &[-0.44769516, 0.15654653, -0.50060858, 0.72419146],
    ])
}

/// numpy `polycompanion(polyfromroots(eigvals)).real`.
fn companion_from_eig(ev: &[c64]) -> Mat<f64> {
    let hi = poly(ev); // highest power first, monic
    let n = hi.len() - 1;
    let low: Vec<f64> = hi.iter().rev().copied().collect();
    Mat::from_fn(n, n, |i, j| {
        let mut v = if i == j + 1 { 1.0 } else { 0.0 };
        if j == n - 1 {
            v -= low[i] / low[n];
        }
        v
    })
}

fn re(v: &[f64]) -> Vec<c64> {
    v.iter().map(|&x| c64::new(x, 0.0)).collect()
}

#[test]
fn fixture_cases() {
    let f = fixture("canonical");
    for name in ["canonical_form_reachable", "canonical_form_observable", "reachable_form", "observable_form"] {
        let (i, e) = case(&f, name);
        let sys = fx_ss(&i["sys"]);
        let (z, t) = match name {
            "canonical_form_reachable" => canonical_form(&sys, "reachable").unwrap(),
            "canonical_form_observable" => canonical_form(&sys, "observable").unwrap(),
            "reachable_form" => reachable_form(&sys).unwrap(),
            _ => observable_form(&sys).unwrap(),
        };
        let ez = fx_ss(&e["sys"]);
        // solves differ from LAPACK in the last bits
        assert_mat_close(&z.a, &ez.a, 1e-9, 1e-11, name);
        assert_mat_close(&z.b, &ez.b, 1e-9, 1e-11, name);
        assert_mat_close(&z.c, &ez.c, 1e-9, 1e-11, name);
        assert_mat_close(&z.d, &ez.d, 1e-9, 1e-11, name);
        assert_mat_close(&t, &fx_mat(&e["T"]), 1e-9, 1e-11, name);
    }
    for name in ["similarity_transform", "similarity_transform_inverse_ts"] {
        let (i, e) = case(&f, name);
        let ts = i.get("timescale").map(num).unwrap_or(1.0);
        let inverse = i.get("inverse").and_then(|v| v.as_bool()).unwrap_or(false);
        let z = similarity_transform(&fx_ss(&i["sys"]), &fx_mat(&i["T"]), ts, inverse).unwrap();
        let ez = fx_ss(&e["sys"]);
        assert_mat_close(&z.a, &ez.a, RTOL, 1e-12, name);
        assert_mat_close(&z.b, &ez.b, RTOL, 1e-12, name);
        assert_mat_close(&z.c, &ez.c, RTOL, 1e-12, name);
    }
}

#[test]
fn test_reachable_form() {
    let a_true = m(&[&[-4., -3., -2., -1.], &[1., 0., 0., 0.], &[0., 1., 0., 0.], &[0., 0., 1., 0.]]);
    let b_true = m(&[&[1.], &[0.], &[0.], &[0.]]);
    let c_true = m(&[&[1., 1., 1., 1.]]);
    let t = t_true();
    let a = solve(t.as_ref(), a_true.as_ref()).unwrap() * &t;
    let b = solve(t.as_ref(), b_true.as_ref()).unwrap();
    let c = &c_true * &t;
    let sys = ssys(a, b, c, m(&[&[42.]]), Timebase::Continuous);
    let (z, tc) = canonical_form(&sys, "reachable").unwrap();
    close(&z.a, &a_true, "A");
    close(&z.b, &b_true, "B");
    close(&z.c, &c_true, "C");
    close(&z.d, &m(&[&[42.]]), "D");
    close(&tc, &t, "T");
    let mimo = ssys(m(&[&[-1.]]), m(&[&[1., 1.]]), m(&[&[1.]]), m(&[&[0., 0.]]), Timebase::Continuous);
    assert!(matches!(reachable_form(&mimo), Err(Error::NotImplemented(_))));
    assert!(matches!(observable_form(&mimo), Err(Error::NotImplemented(_))));
}

#[test]
fn test_unreachable_unobservable() {
    let sys = ssys(
        m(&[&[1., 2., 2.], &[4., 5., 5.], &[7., 8., 8.]]),
        m(&[&[1.], &[1.], &[1.]]),
        m(&[&[1., 1., 1.]]),
        m(&[&[42.]]),
        Timebase::Continuous,
    );
    assert!(matches!(canonical_form(&sys, "reachable"), Err(Error::Value(_))));
    assert!(matches!(canonical_form(&sys, "observable"), Err(Error::Value(_))));
}

#[test]
fn test_observable_form() {
    let a_true = m(&[&[-4., 1., 0., 0.], &[-3., 0., 1., 0.], &[-2., 0., 0., 1.], &[-1., 0., 0., 0.]]);
    let b_true = m(&[&[1.], &[1.], &[1.], &[1.]]);
    let c_true = m(&[&[1., 0., 0., 0.]]);
    let t = t_true();
    let a = solve(t.as_ref(), a_true.as_ref()).unwrap() * &t;
    let b = solve(t.as_ref(), b_true.as_ref()).unwrap();
    let c = &c_true * &t;
    let sys = ssys(a, b, c, m(&[&[42.]]), Timebase::Continuous);
    let (z, tc) = canonical_form(&sys, "observable").unwrap();
    close(&z.a, &a_true, "A");
    close(&z.b, &b_true, "B");
    close(&z.c, &c_true, "C");
    close(&tc, &t, "T");
}

#[test]
fn test_arguments() {
    let sys = ssys(m(&[&[-1.]]), m(&[&[1.]]), m(&[&[1.]]), m(&[&[0.]]), Timebase::Continuous);
    assert!(matches!(canonical_form(&sys, "unknown"), Err(Error::NotImplemented(_))));
}

#[test]
fn test_similarity() {
    let siso = tf2ss(&tf_siso(&[1., 1.], &[1., 1., 1.], &IoOptions::default()).unwrap(), &IoOptions::default()).unwrap();
    for form in ["reachable", "observable"] {
        let (can, t) = canonical_form(&siso, form).unwrap();
        let sim = similarity_transform(&can, &inv(t.as_ref()).unwrap(), 1.0, false).unwrap();
        close(&sim.a, &siso.a, "A");
        close(&sim.b, &siso.b, "B");
        close(&sim.c, &siso.c, "C");
        close(&sim.d, &siso.d, "D");
    }
    let mimo = ssys(
        m(&[&[-1., 1., 0., 0.], &[0., -2., 1., 0.], &[0., 0., -3., 1.], &[0., 0., 0., -4.]]),
        m(&[&[1., 0.], &[0., 0.], &[0., 1.], &[1., 1.]]),
        m(&[&[1., 0., 0., 0.], &[0., 1., 0., 0.], &[0., 0., 1., 0.]]),
        Mat::zeros(3, 2),
        Timebase::Continuous,
    );
    let txf = m(&[&[0., 1., 0., 0.], &[2., 0., 0., 0.], &[0., 0., -1., 0.], &[0., 0., 0., 1.]]);
    let txi = inv(txf.as_ref()).unwrap();
    let chk = |s: &StateSpace| {
        close(&s.a, &mimo.a, "A");
        close(&s.b, &mimo.b, "B");
        close(&s.c, &mimo.c, "C");
        close(&s.d, &mimo.d, "D");
    };
    let st = |s: &StateSpace, t: &Mat<f64>, ts: f64| similarity_transform(s, t, ts, false).unwrap();
    chk(&st(&st(&mimo, &txf, 1.0), &txi, 1.0));
    chk(&st(&mimo, &eye(4), 1.0));
    chk(&st(&st(&mimo, &eye(4), 0.3), &eye(4), 1.0 / 0.3));
    chk(&st(&st(&mimo, &txf, 0.3), &txi, 1.0 / 0.3));
    chk(&st(&st(&st(&mimo, &txf, 0.3), &eye(4), 1.0 / 0.3), &txi, 1.0));
}

fn blocks_ok(b: &Mat<f64>, blk: &[usize]) {
    let mut start = vec![0usize; b.nrows()];
    let mut i0 = 0;
    for &s in blk {
        for k in i0..i0 + s {
            start[k] = i0;
        }
        i0 += s;
    }
    assert_eq!(i0, b.nrows());
    for i in 0..b.nrows() {
        for j in 0..b.ncols() {
            if start[i] != start[j] {
                assert!(b[(i, j)].abs() < 1e-6, "off-block entry ({i},{j}) = {}", b[(i, j)]);
            }
        }
    }
}

#[test]
fn test_bdschur_ref() {
    let cases: Vec<(Vec<c64>, Option<f64>, Vec<usize>)> = vec![
        (re(&[-1., -2., -3., -4., -5.]), None, vec![1, 1, 1, 1, 1]),
        (re(&[-1., -2., -3., -4., -5.]), Some(1.01), vec![5]),
        (re(&[-1., -1., -2., -2., -2.]), None, vec![2, 3]),
        (
            vec![c64::new(-1., 1.), c64::new(-1., -1.), c64::new(-2., 2.), c64::new(-2., -2.), c64::new(-2., 0.)],
            None,
            vec![2, 2, 1],
        ),
    ];
    for (ev, condmax, blk) in cases {
        let a = companion_from_eig(&ev);
        let (b, t, mut tb) = bdschur(&a, condmax, None).unwrap();
        blocks_ok(&b, &tb);
        tb.sort();
        let mut blk = blk;
        blk.sort();
        assert_eq!(tb, blk);
        close(&(solve(t.as_ref(), a.as_ref()).unwrap() * &t), &b, "inv(t) a t");
    }
}

fn block_diag_from_eig(ev: &[c64]) -> Mat<f64> {
    let n = ev.len();
    let mut a = Mat::<f64>::zeros(n, n);
    let mut i = 0;
    while i < n {
        let e = ev[i];
        if e.im == 0.0 {
            a[(i, i)] = e.re;
            i += 1;
        } else {
            a[(i, i)] = e.re;
            a[(i, i + 1)] = e.im;
            a[(i + 1, i)] = -e.im;
            a[(i + 1, i + 1)] = e.re;
            i += 2;
        }
    }
    a
}

#[test]
fn test_bdschur_sort() {
    let cx = |v: &[(f64, f64)]| v.iter().map(|&(r, i)| c64::new(r, i)).collect::<Vec<_>>();
    let ex = |v: Vec<c64>| v.into_iter().map(|z| z.exp()).collect::<Vec<_>>();
    let cases = vec![
        (re(&[-2., -1., 0., 1., 2.]), re(&[2., 1., 0., -1., -2.]), "continuous"),
        (
            cx(&[(-2., 0.), (-2., 2.), (-2., -2.), (-2., -3.), (-2., 3.)]),
            cx(&[(-2., 3.), (-2., 2.), (-2., 0.)]),
            "continuous",
        ),
        (ex(re(&[-0.2, -0.1, 0., 0.1, 0.2])), ex(re(&[0.2, 0.1, 0., -0.1, -0.2])), "discrete"),
        (
            ex(cx(&[(-0.2, 0.2), (-0.2, -0.2), (-0.01, 0.), (-0.03, -0.3), (-0.03, 0.3)])),
            ex(cx(&[(-0.01, 0.), (-0.03, 0.3), (-0.2, 0.2)])),
            "discrete",
        ),
    ];
    for (ev, sorted_ev, sort) in cases {
        let a = block_diag_from_eig(&ev);
        let (b, t, blk) = bdschur(&a, None, Some(sort)).unwrap();
        assert_eq!(blk.len(), sorted_ev.len());
        close(&(&t * &b * t.transpose()), &a, "t b t'");
        close(&t.transpose().to_owned(), &inv(t.as_ref()).unwrap(), "orthogonal");
        let mut i0 = 0;
        for (&s, want) in blk.iter().zip(&sorted_ev) {
            let sub = Mat::from_fn(s, s, |i, j| b[(i0 + i, i0 + j)]);
            for e in eigvals(sub.as_ref()).unwrap() {
                assert_close(e.re, want.re, 1e-7, 1e-9, "real");
                assert_close(e.im.abs(), want.im, 1e-7, 1e-9, "imag");
            }
            i0 += s;
        }
    }
}

#[test]
fn test_bdschur_defective_empty_errors() {
    let a = companion_from_eig(&re(&[-1., -1.]));
    bdschur(&a, Some(1e200), None).unwrap();
    let (b, t, blk) = bdschur(&Mat::zeros(0, 0), None, None).unwrap();
    assert_eq!((b.nrows(), t.nrows(), blk.len()), (0, 0, 0));
    let one = m(&[&[1.]]);
    assert!(matches!(bdschur(&one, Some(1.0 - f64::EPSILON), None), Err(Error::Value(_))));
    assert!(matches!(bdschur(&one, None, Some("no-such-sort")), Err(Error::Value(_))));
}

#[test]
fn test_modal_form() {
    let cases = vec![
        (
            Mat::from_fn(4, 4, |i, j| if i == j { 4.0 - i as f64 } else { 0.0 }),
            m(&[&[1.1], &[2.2], &[3.3], &[4.4]]),
            m(&[&[1.3, 1.4, 1.5, 1.6]]),
            m(&[&[42.]]),
        ),
        (
            m(&[&[-1., 1., 0., 0.], &[-1., -1., 0., 0.], &[0., 0., -2., 1.], &[0., 0., 0., -3.]]),
            m(&[&[0., 0.], &[1., 0.], &[0., 0.], &[0., 1.]]),
            m(&[&[1., 0., 1., 0.], &[0., 1., 0., 0.], &[0., 0., 0., 1.]]),
            m(&[&[0., 1.], &[1., 0.], &[0., 0.]]),
        ),
    ];
    let t = t_true();
    for (at, bt, ct, dt) in cases {
        let a = solve(t.as_ref(), at.as_ref()).unwrap() * &t;
        let b = solve(t.as_ref(), bt.as_ref()).unwrap();
        let c = &ct * &t;
        let sys = ssys(a.clone(), b.clone(), c.clone(), dt.clone(), Timebase::Continuous);
        let (z, tc) = modal_form(&sys.clone().into(), None, false).unwrap();
        let (abd, tbd, _) = bdschur(&a, None, None).unwrap();
        close(&z.a, &abd, "A");
        close(&tc, &tbd, "T");
        close(&z.b, &solve(tbd.as_ref(), b.as_ref()).unwrap(), "B");
        close(&z.c, &(&c * &tbd), "C");
        close(&z.d, &dt, "D");
        let (cf, tcf) = canonical_form(&sys, "modal").unwrap();
        close(&cf.a, &z.a, "cf A");
        close(&tcf, &tc, "cf T");
        // Markov parameters are invariant
        let (mut p1, mut p2) = (bt.clone(), z.b.clone());
        for _ in 0..4 {
            close(&(&ct * &p1), &(&z.c * &p2), "markov");
            p1 = &at * &p1;
            p2 = &z.a * &p2;
        }
    }
}

#[test]
fn test_modal_form_condmax() {
    for (condmax, nblk) in [(Some(1.1), 1usize), (None, 5)] {
        let a = companion_from_eig(&re(&[-1., -2., -3., -4., -5.]));
        let (am, tm, blk) = bdschur(&a, condmax, None).unwrap();
        assert_eq!(blk.len(), nblk);
        let x = ssys(
            a.clone(),
            m(&[&[1.], &[0.], &[0.], &[0.], &[0.]]),
            m(&[&[0., 0., 0., 0., 1.]]),
            m(&[&[0.]]),
            Timebase::Continuous,
        );
        let (z, t) = modal_form(&x.clone().into(), condmax, false).unwrap();
        close(&z.a, &am, "A");
        close(&t, &tm, "T");
        close(&z.b, &solve(tm.as_ref(), x.b.as_ref()).unwrap(), "B");
        close(&z.c, &(&x.c * &tm), "C");
    }
}

#[test]
fn test_modal_form_sort() {
    for (sort, dt) in [("continuous", Timebase::Continuous), ("discrete", Timebase::DiscreteUnspecified)] {
        let a = companion_from_eig(&[
            c64::new(0.1, 0.9),
            c64::new(0.1, -0.9),
            c64::new(0.2, 0.8),
            c64::new(0.2, -0.8),
        ]);
        let (am, tm, _) = bdschur(&a, None, Some(sort)).unwrap();
        close(&am, &(solve(tm.as_ref(), a.as_ref()).unwrap() * &tm), "amodal");
        let x = ssys(a, m(&[&[1.], &[0.], &[0.], &[0.]]), m(&[&[0., 0., 0., 1.]]), m(&[&[0.]]), dt);
        let (z, t) = modal_form(&x.clone().into(), None, true).unwrap();
        close(&t, &tm, "T");
        close(&z.a, &am, "A");
        close(&z.b, &solve(tm.as_ref(), x.b.as_ref()).unwrap(), "B");
        close(&z.c, &(&x.c * &tm), "C");
    }
}

#[test]
fn test_modal_form_empty() {
    let insys = StateSpace::static_gain(m(&[&[123.]]), None).unwrap();
    let (out, t) = modal_form(&insys.clone().into(), None, false).unwrap();
    assert_eq!(out.d, insys.d);
    assert_eq!(out.a.nrows(), 0);
    assert_eq!((t.nrows(), t.ncols()), (0, 0));
}

#[test]
fn test_observable_form_mimo() {
    // python: tf([[[1], [1]]], [[[1, 2, 1], [1, 2, 1]]]), one output, two inputs
    let sys = ssys(
        m(&[&[-2., -1.], &[1., 0.]]),
        m(&[&[1., 1.], &[0., 0.]]),
        m(&[&[0., 1.]]),
        m(&[&[0., 0.]]),
        Timebase::Continuous,
    );
    assert!(matches!(canonical::observable_form(&sys), Err(Error::NotImplemented(_))));
}
