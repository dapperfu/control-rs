//! Port of python-control/control/tests/frd_test.py fixture cases
//! (tests/fixtures/frdata.json).
//! Requirements: SRS-FRDATA-001..003.

mod common;

use common::*;
use control_rs::iosys::SignalSpec;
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

// ---- frd_test.py TestFRD ports (python-control/control/tests/frd_test.py) ----

fn logw() -> Vec<f64> {
    control_rs::linalg::logspace(-1.0, 2.0, 10)
}

fn chk() -> Vec<f64> {
    logw().into_iter().step_by(3).collect()
}

/// Compare complex frequency responses of two systems at `w`.
fn assert_resp(a: &dyn Lti, b: &dyn Lti, w: &[f64], what: &str) {
    let (ra, rb) = (a.frequency_response(w).unwrap(), b.frequency_response(w).unwrap());
    assert_frd(&ra, &rb, 1e-9, what);
}

fn tfs(n: &[f64], d: &[f64]) -> TransferFunction {
    tf_siso(n, d, &IoOptions::default()).unwrap()
}

fn ss2() -> StateSpace {
    use control_rs::linalg::mat;
    StateSpace::new(
        mat(&[&[-0.5, 0.0], &[0.0, -1.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap()
}

#[test]
fn test_inconsistent_dimension() {
    let r = frd(vec![vec![vec![c64::new(1.0, 0.0); 2]]], vec![1.0, 2.0, 3.0], false, &IoOptions::default());
    assert!(r.is_err());
}

#[test]
fn test_siso_tf() {
    let h = tfs(&[1.0], &[1.0, 2.0, 2.0]);
    let f = frd_from(&h, &logw(), false, &IoOptions::default()).unwrap();
    assert_resp(&f, &h, &[logw()[3]], "siso tf");
}

#[test]
fn test_operators() {
    let (h1, h2) = (tfs(&[1.0], &[1.0, 2.0, 2.0]), tfs(&[1.0], &[0.1, 1.0]));
    let f1 = frd_from(&h1, &logw(), false, &IoOptions::default()).unwrap();
    let f2 = frd_from(&h2, &logw(), false, &IoOptions::default()).unwrap();
    let w = chk();
    assert_resp(&f1.add(&f2).unwrap(), &h1.add(&h2).unwrap(), &w, "add");
    assert_resp(&f1.sub(&f2).unwrap(), &h1.sub(&h2).unwrap(), &w, "sub");
    assert_resp(&f1.mul(&f2).unwrap(), &h1.mul(&h2).unwrap(), &w, "mul");
    assert_resp(&f1.div(&f2).unwrap(), &TransferFunction::div(&h1, &h2).unwrap(), &w, "div");
    assert_resp(&f1.neg().unwrap(), &h1.neg().unwrap(), &w, "neg");
    assert_resp(&f1.pow(2).unwrap(), &h1.mul(&h1).unwrap(), &w, "pow");
    // operators against a TF (testOperatorsTf)
    assert_resp(&f1.add_sys(&h2.clone().into()).unwrap(), &h1.add(&h2).unwrap(), &w, "add tf");
    assert_resp(&f1.mul_sys(&h2.clone().into()).unwrap(), &h1.mul(&h2).unwrap(), &w, "mul tf");
}

#[test]
fn test_feedback() {
    let h1 = tfs(&[1.0], &[1.0, 2.0, 2.0]);
    let f1 = frd_from(&h1, &logw(), false, &IoOptions::default()).unwrap();
    let one = tfs(&[1.0], &[1.0]);
    assert_resp(
        &f1.feedback(&one.clone().into(), -1.0).unwrap(),
        &h1.feedback(&one, -1.0).unwrap(),
        &chk(),
        "feedback",
    );
}

#[test]
fn test_append_siso() {
    let d1: Vec<c64> = [(1., 2.), (1., -2.), (1., 4.), (1., -4.), (1., 6.), (1., -6.)]
        .iter()
        .map(|&(a, b)| c64::new(a, b))
        .collect();
    let d2: Vec<c64> = d1.iter().map(|x| x + 2.0).collect();
    let d3: Vec<c64> = d1.iter().map(|x| x - c64::new(0.0, 1.0)).collect();
    let w: Vec<f64> = (0..6).map(f64::from).collect();
    let f = |d: &Vec<c64>| FrequencyResponseData::siso(d.clone(), w.clone()).unwrap();
    let app = f(&d1).append(&System::Frd(f(&d2))).unwrap().append(&System::Frd(f(&d3))).unwrap();
    let z = vec![c64::new(0.0, 0.0); 6];
    for (i, d) in [&d1, &d2, &d3].iter().enumerate() {
        for j in 0..3 {
            assert_eq!(&app.fresp[i][j], if i == j { *d } else { &z });
        }
    }
}

#[test]
fn test_mimo() {
    let s = ss2();
    let f = frd_from(&s, &logw(), false, &IoOptions::default()).unwrap();
    assert_resp(&f, &s, &chk(), "mimo");
    // testMIMOMult
    assert_resp(&f.mul(&f).unwrap(), &s.mul(&s).unwrap(), &chk(), "mimo mult");
    // testMIMOfb
    let k = StateSpace::static_gain(control_rs::linalg::mat(&[&[0.1, 0.3], &[0.0, 1.0]]).unwrap(), None).unwrap();
    let f1 = f.feedback(&k.clone().into(), -1.0).unwrap();
    let f2 = frd_from(&s.feedback(&k, -1.0).unwrap(), &logw(), false, &IoOptions::default()).unwrap();
    assert_resp(&f1, &f2, &chk(), "mimo fb");
}

#[test]
fn test_mimo_fb2() {
    use control_rs::linalg::{eye, mat};
    let s = StateSpace::new(
        mat(&[&[-2.0, 0.0, 0.0], &[0.0, -1.0, 1.0], &[0.0, 0.0, -3.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 0.0], &[0.0, 1.0]]).unwrap(),
        eye(3),
        mat(&[&[0.0, 0.0], &[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap();
    let k = StateSpace::static_gain(mat(&[&[1.0, 0.3, 0.0], &[0.1, 0.0, 0.0]]).unwrap(), None).unwrap();
    let f1 = frd_from(&s, &logw(), false, &IoOptions::default()).unwrap().feedback(&k.clone().into(), -1.0).unwrap();
    let f2 = frd_from(&s.feedback(&k, -1.0).unwrap(), &logw(), false, &IoOptions::default()).unwrap();
    assert_resp(&f1, &f2, &chk(), "mimo fb2");
}

#[test]
fn test_frequency_mismatch() {
    let f = |d: [f64; 3], w: Vec<f64>| {
        FrequencyResponseData::siso(d[..w.len()].iter().map(|x| c64::new(*x, 0.0)).collect(), w).unwrap()
    };
    let s1 = f([1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]);
    assert!(s1.add(&f([2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0])).is_err());
    assert!(s1.add(&f([2.0, 3.0, 0.0], vec![4.0, 5.0])).is_err());
}

#[test]
fn test_size_mismatch() {
    let w = control_rs::linalg::logspace(-1.0, 1.0, 10);
    let mk = |n, p, m| frd_from(&control_rs::rss(n, p, m, &Default::default()).unwrap(), &w, false, &IoOptions::default()).unwrap();
    let s1 = mk(2, 2, 2);
    assert!(matches!(s1.add(&mk(3, 1, 2)), Err(Error::Value(_))));
    let s2 = mk(3, 2, 1);
    assert!(matches!(s1.add(&s2), Err(Error::Value(_))));
    assert!(s2.mul(&s1).is_err());
    assert!(matches!(s2.feedback(&System::Frd(s1), -1.0), Err(Error::Value(_))));
}

#[test]
fn test_add_sub_mimo_siso() {
    let w = control_rs::linalg::logspace(-1.0, 1.0, 10);
    let mimo = frd_from(&control_rs::rss(2, 2, 2, &Default::default()).unwrap(), &w, false, &IoOptions::default()).unwrap();
    let siso = frd_from(&control_rs::rss(2, 1, 1, &Default::default()).unwrap(), &w, false, &IoOptions::default()).unwrap();
    let sum = mimo.add(&siso).unwrap();
    let rsum = siso.add(&mimo).unwrap();
    let diff = mimo.sub(&siso).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..w.len() {
                let e = mimo.fresp[i][j][k] + siso.fresp[0][0][k];
                assert!((sum.fresp[i][j][k] - e).norm() < 1e-12);
                assert!((rsum.fresp[i][j][k] - e).norm() < 1e-12);
                let e = mimo.fresp[i][j][k] - siso.fresp[0][0][k];
                assert!((diff.fresp[i][j][k] - e).norm() < 1e-12);
            }
        }
    }
}

#[test]
fn test_eval() {
    let h = tfs(&[1.0], &[1.0, 2.0, 1.0]);
    let f = frd_from(&h, &control_rs::linalg::logspace(-1.0, 1.0, 3), false, &IoOptions::default()).unwrap();
    let e = h.eval_at(c64::new(0.0, 1.0)).unwrap()[(0, 0)];
    assert!((f.eval(&[1.0]).unwrap()[0][(0, 0)] - e).norm() < 1e-12);
    assert!((f.eval_at(c64::new(0.0, 1.0)).unwrap()[(0, 0)] - e).norm() < 1e-12);
    assert!(matches!(f.eval(&[2.0]), Err(Error::Value(_))));
    assert!(matches!(f.eval_at(c64::new(2.0, 0.0)), Err(Error::Value(_))));
}

#[test]
fn test_named_signals() {
    let h = tfs(&[1.0], &[1.0, 2.0, 2.0]);
    let f = frd_from(&h, &logw(), false, &IoOptions::default()).unwrap();
    assert_eq!(f.input_labels(), ["u[0]"]);
    assert_eq!(f.output_labels(), ["y[0]"]);
    let o = IoOptions {
        name: Some("mysys".into()),
        inputs: Some(SignalSpec::from("u0")),
        outputs: Some(SignalSpec::from("y0")),
        ..Default::default()
    };
    let f = frd_from(&h, &logw(), false, &o).unwrap();
    assert_eq!(f.name(), "mysys");
    assert_eq!(f.input_labels(), ["u0"]);
    assert_eq!(f.output_labels(), ["y0"]);
}

#[test]
fn test_frequency_response() {
    let sys = control_rs::rss(2, 2, 2, &Default::default()).unwrap();
    let w = control_rs::linalg::logspace(-2.0, 2.0, 20);
    let r = sys.frequency_response(&w).unwrap();
    assert_eq!(r.omega, w);
    let (mag, ph) = (r.magnitude(), r.phase());
    for (k, x) in w.iter().enumerate() {
        let e = sys.eval_at(c64::new(0.0, *x)).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert_close(mag[i][j][k], e[(i, j)].norm(), 1e-12, 1e-14, "mag");
                assert_close(ph[i][j][k], e[(i, j)].arg(), 1e-12, 1e-14, "phase");
            }
        }
    }
}

#[test]
fn test_bdalg() {
    use control_rs::bdalg::{Block, feedback, negate, parallel, series};
    let (h1, h2) = (tfs(&[1.0], &[1.0, 2.0, 2.0]), tfs(&[1.0], &[0.1, 1.0]));
    let f1: System = frd_from(&h1, &logw(), false, &IoOptions::default()).unwrap().into();
    let f2: System = frd_from(&h2, &logw(), false, &IoOptions::default()).unwrap().into();
    let (t1, t2): (System, System) = (h1.into(), h2.into());
    let o = IoOptions::default();
    let w = chk();
    let pairs = [
        (series(&[f1.clone(), f2.clone()], &o).unwrap(), series(&[t1.clone(), t2.clone()], &o).unwrap()),
        (parallel(&[f1.clone(), f2.clone()], &o).unwrap(), parallel(&[t1.clone(), t2.clone()], &o).unwrap()),
        (
            feedback(&Block::Sys(f1.clone()), &Block::Sys(f2), -1.0, &o).unwrap(),
            feedback(&Block::Sys(t1.clone()), &Block::Sys(t2), -1.0, &o).unwrap(),
        ),
        (negate(&f1, &o).unwrap(), negate(&t1, &o).unwrap()),
    ];
    for (a, b) in &pairs {
        assert_resp(a, b, &w, "bdalg");
    }
}

#[test]
fn test_append_mimo() {
    let n = 7;
    let w: Vec<f64> = (0..n).map(f64::from).collect();
    let data = |p: usize, m: usize, s: f64| -> Vec<Vec<Vec<c64>>> {
        (0..p)
            .map(|i| (0..m).map(|j| (0..n).map(|k| c64::new(s + i as f64, j as f64 + 0.1 * k as f64)).collect()).collect())
            .collect()
    };
    let (d1, d2, d3) = (data(2, 2, 1.0), data(3, 1, 5.0), data(1, 2, 9.0));
    let mk = |d: &Vec<Vec<Vec<c64>>>| FrequencyResponseData::new(d.clone(), w.clone(), Default::default()).unwrap();
    let app = mk(&d1).append(&System::Frd(mk(&d2))).unwrap().append(&System::Frd(mk(&d3))).unwrap();
    assert_eq!(app.shape(), (6, 5));
    let z = vec![c64::new(0.0, 0.0); n as usize];
    for i in 0..6 {
        for j in 0..5 {
            let e = match (i, j) {
                (0..=1, 0..=1) => &d1[i][j],
                (2..=4, 2) => &d2[i - 2][0],
                (5, 3..=4) => &d3[0][j - 3],
                _ => &z,
            };
            assert_eq!(&app.fresp[i][j], e, "({i},{j})");
        }
    }
}

#[test]
fn test_auto() {
    let w = logw();
    let f1 = control_rs::frdata::gain_to_frd(1.0, &w, 1, 1).unwrap();
    assert!(f1.fresp[0][0].iter().all(|x| *x == c64::new(1.0, 0.0)));
    let g = StateSpace::static_gain(control_rs::linalg::mat(&[&[1.0, 0.0], &[0.1, -1.0]]).unwrap(), None).unwrap();
    let f2 = control_rs::frdata::convert_to_frd(&g.into(), &w, 2, 2).unwrap();
    assert_eq!(f2.fresp[1][0][3], c64::new(0.1, 0.0));
    assert_eq!(f2.fresp[1][1][0], c64::new(-1.0, 0.0));
}

#[test]
fn test_mimo_smooth() {
    use control_rs::linalg::mat;
    let s = StateSpace::new(
        mat(&[&[-0.5, 0.0], &[0.0, -1.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]]).unwrap(),
        mat(&[&[0.0, 0.0], &[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap();
    let k = StateSpace::static_gain(mat(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]).unwrap(), None).unwrap();
    let s2 = k.mul(&s).unwrap();
    let f1 = frd_from(&s, &logw(), true, &IoOptions::default()).unwrap();
    let f2 = frd_from(&s2, &logw(), true, &IoOptions::default()).unwrap();
    assert_resp(&f1.mul(&f2).unwrap(), &s.mul(&s2).unwrap(), &chk(), "mimo smooth");
}

#[test]
fn test_against_octave() {
    use control_rs::linalg::{eye, mat};
    let s = StateSpace::new(
        mat(&[&[-2.0, 0.0, 0.0], &[0.0, -1.0, 1.0], &[0.0, 0.0, -3.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 0.0], &[0.0, 1.0]]).unwrap(),
        eye(3),
        mat(&[&[0.0, 0.0], &[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap();
    let mut w = logw();
    w.push(1.0);
    w.sort_by(f64::total_cmp);
    let f = frd_from(&s, &w, false, &IoOptions::default()).unwrap();
    let r = f.eval(&[1.0]).unwrap().remove(0);
    let z = c64::new(0.0, 0.0);
    let e = [[c64::new(0.4, -0.2), z], [z, c64::new(0.1, -0.2)], [z, c64::new(0.3, -0.1)]];
    for i in 0..3 {
        for j in 0..2 {
            assert!((r[(i, j)] - e[i][j]).norm() < 1e-12, "({i},{j})");
        }
    }
}

#[test]
fn test_operator_conversion() {
    let w = control_rs::linalg::logspace(-1.0, 1.0, 10);
    let f = frd_from(&tfs(&[1.0], &[1.0, 2.0, 1.0]), &w, false, &IoOptions::default()).unwrap();
    let two = FrequencyResponseData::siso(vec![c64::new(2.0, 0.0); 10], w.clone()).unwrap();
    assert_frd(&f.add_scalar(2.0).unwrap(), &f.add(&two).unwrap(), 1e-12, "add");
    assert_frd(&f.add_scalar(-2.0).unwrap(), &f.sub(&two).unwrap(), 1e-12, "sub");
    assert_frd(&f.mul_scalar(2.0).unwrap(), &f.mul(&two).unwrap(), 1e-12, "mul");
    assert_frd(&f.div_scalar(2.0).unwrap(), &f.div(&two).unwrap(), 1e-12, "div");
    let fb = f.feedback(&System::Frd(two.clone()), -1.0).unwrap();
    let one = FrequencyResponseData::siso(vec![c64::new(1.0, 0.0); 10], w.clone()).unwrap();
    let e = f.div(&one.add(&f.mul(&two).unwrap()).unwrap()).unwrap();
    assert_frd(&fb, &e, 1e-12, "feedback");
}

#[test]
fn test_mul_mimo_siso() {
    let w = control_rs::linalg::logspace(-1.0, 1.0, 10);
    let mimo = TransferFunction::new(
        vec![vec![vec![2.0], vec![1.0]], vec![vec![-1.0], vec![4.0]]],
        vec![vec![vec![10.0, 1.0], vec![20.0, 1.0]], vec![vec![20.0, 1.0], vec![30.0, 1.0]]],
    )
    .unwrap();
    let siso = tfs(&[2.0], &[1.0, 0.0]);
    let expected = TransferFunction::new(
        vec![vec![vec![4.0], vec![2.0]], vec![vec![-2.0], vec![8.0]]],
        vec![vec![vec![10.0, 1.0, 0.0], vec![20.0, 1.0, 0.0]], vec![vec![20.0, 1.0, 0.0], vec![30.0, 1.0, 0.0]]],
    )
    .unwrap();
    let ef = frd_from(&expected, &w, false, &IoOptions::default()).unwrap();
    let fm = frd_from(&mimo, &w, false, &IoOptions::default()).unwrap();
    let fs = frd_from(&siso, &w, false, &IoOptions::default()).unwrap();
    assert_frd(&fs.mul_sys(&mimo.clone().into()).unwrap(), &ef, 1e-12, "siso*mimo");
    assert_frd(&fm.mul_sys(&siso.into()).unwrap(), &ef, 1e-12, "mimo*siso");
    // test_truediv_mimo_siso: MIMO FRD / SISO FRD
    let q = fm.div(&fs).unwrap();
    let e = fm.mul(&FrequencyResponseData::siso(fs.fresp[0][0].iter().map(|x| 1.0 / x).collect(), w).unwrap()).unwrap();
    assert_frd(&q, &e, 1e-12, "mimo/siso");
}
