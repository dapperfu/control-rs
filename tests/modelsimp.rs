//! Port of python-control/control/tests/modelsimp_test.py plus the
//! tests/fixtures/modelsimp.json cases. Time responses are simulated
//! locally with the discrete-time recursion (timeresp is another module).
//! Requirements: SRS-MODELSIMP-001..011.

mod common;

use common::*;
use control_rs::linalg::{Mat, eigvals, mat};
use control_rs::modelsimp::{Array3, Sig};
use control_rs::*;

fn m(rows: &[&[f64]]) -> Mat<f64> {
    mat(rows).unwrap()
}
fn ssc(a: Mat<f64>, b: Mat<f64>, c: Mat<f64>, d: Mat<f64>) -> StateSpace {
    StateSpace::new_dt(a, b, c, d, Timebase::Continuous).unwrap()
}

/// Discrete-time simulation `x+ = A x + B u`, `y = C x + D u` (outputs `q x l`).
fn simulate(s: &StateSpace, u: &Mat<f64>) -> Mat<f64> {
    let (n, l) = (s.nstates(), u.ncols());
    let mut x = Mat::<f64>::zeros(n, 1);
    let mut y = Mat::<f64>::zeros(s.noutputs(), l);
    for k in 0..l {
        let uk = Mat::from_fn(u.nrows(), 1, |i, _| u[(i, k)]);
        let yk = &s.c * &x + &s.d * &uk;
        for i in 0..y.nrows() {
            y[(i, k)] = yk[(i, 0)];
        }
        x = &s.a * &x + &s.b * &uk;
    }
    y
}

/// Impulse response samples `[q][p][l]` of a discrete system (python
/// `impulse_response` scales the input pulse by `1/dt`, giving `C A^(k-1) B / dt`).
fn impulse(s: &StateSpace, l: usize, dt: f64) -> Array3 {
    let (q, p) = (s.noutputs(), s.ninputs());
    let mut out = vec![vec![vec![0.0; l]; p]; q];
    for j in 0..p {
        let u = Mat::from_fn(p, l, |i, k| if i == j && k == 0 { 1.0 / dt } else { 0.0 });
        let y = simulate(s, &u);
        for i in 0..q {
            for k in 0..l {
                out[i][j][k] = y[(i, k)];
            }
        }
    }
    out
}

#[test]
fn fixture_cases() {
    let f = fixture("modelsimp");
    for (name, method) in [("model_reduction_matchdc", "matchdc"), ("model_reduction_truncate", "truncate")] {
        let (i, e) = case(&f, name);
        let o = ModelReductionOptions {
            elim_states: Some(vec![Sig::Idx(2)]),
            method: method.into(),
            ..Default::default()
        };
        let r = model_reduction(&fx_ss(&i["sys"]), &o).unwrap();
        let es = fx_ss(&e["sys"]);
        assert_mat_close(&r.a, &es.a, RTOL, ATOL, name);
        assert_mat_close(&r.b, &es.b, RTOL, ATOL, name);
        assert_mat_close(&r.c, &es.c, RTOL, ATOL, name);
        assert_mat_close(&r.d, &es.d, RTOL, ATOL, name);
    }
    let (i, e) = case(&f, "markov_from_io");
    let y = Mat::from_fn(1, vec_f(&i["Y"]).len(), |_, k| vec_f(&i["Y"])[k]);
    let u = Mat::from_fn(1, vec_f(&i["U"]).len(), |_, k| vec_f(&i["U"])[k]);
    let h = markov(&y, &u, &MarkovOptions { m: Some(5), ..Default::default() }).unwrap();
    assert_vec_close(&h[0][0], &vec_f(&e["H"]), RTOL, 1e-12, "markov_from_io");

    let (i, e) = case(&f, "markov_from_response");
    let d = fx_ss(&i["sys"]);
    let u = Mat::from_fn(1, 20, |_, k| if k == 0 { 1.0 } else { 0.0 });
    let y = simulate(&d, &u);
    let h = markov(&y, &u, &MarkovOptions { m: Some(5), ..Default::default() }).unwrap();
    assert_vec_close(&h[0][0], &vec_f(&e["H"]), RTOL, 1e-12, "markov_from_response");

    let (i, e) = case(&f, "eigensys_realization");
    let yy: Array3 = vec![vec![vec_f(&i["Y"])]];
    let (sys, hsv) = eigensys_realization(&yy, 2, None, None, Timebase::DiscreteUnspecified, false).unwrap();
    // only the leading (significant) singular values are reproducible
    assert_vec_close(&hsv[..2], &vec_f(&e["hsv"])[..2], 1e-9, 1e-12, "era hsv");
    // the realization is unique up to a similarity: compare Markov parameters
    let mk = impulse(&sys, 20, 1.0);
    assert_vec_close(&mk[0][0], &vec_f(&e["markov_of_result"]), 1e-9, 1e-12, "era markov");
    assert_eq!(sys.dt(), Timebase::DiscreteUnspecified);
}

#[test]
fn test_hsvd() {
    let sys = ssc(m(&[&[1., -2.], &[3., -4.]]), m(&[&[5.], &[7.]]), m(&[&[6., 8.]]), m(&[&[9.]]));
    let hsv = hsvd(&sys).unwrap();
    assert_vec_close(&hsv, &[24.42686, 0.5731395], 1e-6, 1e-6, "hsv");
    let dsys = StateSpace::new_dt(sys.a.clone(), sys.b.clone(), sys.c.clone(), sys.d.clone(), Timebase::Discrete(0.1)).unwrap();
    assert!(matches!(hankel_singular_values(&dsys), Err(Error::NotImplemented(_))));
}

#[test]
fn test_markov_signature() {
    let u = m(&[&[1., 1., 1., 1., 1., 1., 1.]]);
    let y = u.clone();
    let mo = |k: Option<usize>| MarkovOptions { m: k, ..Default::default() };
    let u2 = Mat::from_fn(1, 14, |_, _| 1.0);
    assert!(matches!(markov(&y, &u2, &mo(Some(3))), Err(Error::Dimension(_))));
    let h = markov(&y, &u, &mo(None)).unwrap();
    assert_vec_close(&h[0][0], &[1., 0., 0., 0., 0., 0., 0.], 1e-6, 1e-6, "m=l");
    let h = markov(&y, &u, &mo(Some(3))).unwrap();
    assert_vec_close(&h[0][0], &[1., 0., 0.], 1e-6, 1e-6, "m=3");
    // transposed data: [time][signal] in, [m][p][q] out
    let ht = markov(
        &y.transpose().to_owned(),
        &u.transpose().to_owned(),
        &MarkovOptions { m: Some(3), transpose: true, ..Default::default() },
    )
    .unwrap();
    assert_eq!(ht.len(), 3);
    assert_close(ht[0][0][0], 1.0, 1e-6, 1e-6, "transpose");
    // truncate
    let h = markov(&y, &u, &MarkovOptions { m: Some(3), truncate: true, ..Default::default() }).unwrap();
    // python gives the minimum-norm solution [1/3, 1/3, 1/3] here
    assert_vec_close(&h[0][0], &[1. / 3.; 3], 1e-9, 1e-12, "truncate");
}

#[test]
fn test_markov_results() {
    for (k, mm, n) in [(2usize, 2usize, 2usize), (2, 5, 5), (5, 2, 2), (5, 5, 5), (5, 10, 10)] {
        let hc = rss(k, 1, 1, &RssOptions::default()).unwrap();
        let w = eigvals(hc.a.as_ref()).unwrap();
        let ts = w.iter().map(|e| -e.re).fold(f64::INFINITY, f64::min) / 10.0;
        let hd = match sample_system(&hc.into(), ts, &SampleSystemOptions::default()).unwrap() {
            System::Ss(s) => s,
            _ => unreachable!(),
        };
        let mut mtrue = vec![hd.d[(0, 0)]];
        let mut ab = hd.b.clone();
        for _ in 0..mm - 1 {
            mtrue.push((&hd.c * &ab)[(0, 0)]);
            ab = &hd.a * &ab;
        }
        let u = Mat::from_fn(1, n, |_, i| {
            let t = i as f64 * ts;
            t.cos() + (t / std::f64::consts::PI).sin()
        });
        let y = simulate(&hd, &u);
        let mc = markov(&y, &u, &MarkovOptions { m: Some(mm), ..Default::default() }).unwrap();
        assert_vec_close(&mc[0][0], &mtrue, 1e-6, 1e-8, "markov");
        let ms = markov(&y, &u, &MarkovOptions { m: Some(mm), dt: Some(ts), ..Default::default() }).unwrap();
        let scaled: Vec<f64> = mtrue.iter().map(|x| x / ts).collect();
        assert_vec_close(&ms[0][0], &scaled, 1e-6, 1e-8, "markov scaled");
    }
}

#[test]
fn test_era_signature() {
    let h_true = [0., 1., 1., 2., 3., 5., 8., 13., 21., 34.];
    let fib = StateSpace::new_dt(m(&[&[0., 1.], &[1., 1.]]), m(&[&[1.], &[1.]]), m(&[&[1., 0.]]), m(&[&[0.]]), Timebase::DiscreteUnspecified).unwrap();
    let ir = impulse(&fib, 10, 1.0);
    assert_vec_close(&ir[0][0], &h_true, 1e-12, 0.0, "fib");
    let (est, _) = era(&ir, 2, None, None, Timebase::DiscreteUnspecified, false).unwrap();
    assert_vec_close(&impulse(&est, 10, 1.0)[0][0], &h_true, 1e-6, 1e-8, "era siso");

    // MIMO mass-spring-damper
    let (m1, k1, c1, m2, k2, c2, k3, c3) = (1., 4., 1., 2., 2., 1., 6., 2.);
    let sys = ssc(
        m(&[
            &[0., 0., 1., 0.],
            &[0., 0., 0., 1.],
            &[-(k1 + k2) / m1, k2 / m1, -(c1 + c2) / m1, c2 / m1],
            &[k2 / m2, -(k2 + k3) / m2, c2 / m2, -(c2 + c3) / m2],
        ]),
        m(&[&[0., 0.], &[0., 0.], &[1. / m1, 0.], &[0., 1. / m2]]),
        m(&[&[1., 0., 0., 0.], &[0., 1., 0., 0.]]),
        Mat::zeros(2, 2),
    );
    let dt = 0.1;
    let sd = sys.sample(dt, control_rs::statesp::SampleMethod::Zoh, None, None, true).unwrap();
    let ir = impulse(&sd, 100, dt);
    let (est, _) = era(&ir, 4, None, None, Timebase::Discrete(dt), false).unwrap();
    // step responses agree
    let step = Mat::from_fn(2, 100, |_, _| 1.0);
    for j in 0..2 {
        let u = Mat::from_fn(2, 100, |i, k| if i == j { step[(i, k)] } else { 0.0 });
        let (yt, ye) = (simulate(&sd, &u), simulate(&est, &u));
        for i in 0..2 {
            for k in 0..100 {
                assert_close(ye[(i, k)], yt[(i, k)], 1e-6, 1e-8, "era mimo step");
            }
        }
    }
    // transposed input gives the same realization
    let irt: Array3 = (0..100).map(|k| (0..2).map(|j| (0..2).map(|i| ir[i][j][k]).collect()).collect()).collect();
    let (est2, _) = era(&irt, 4, None, None, Timebase::Discrete(dt), true).unwrap();
    assert_mat_close(&est2.a, &est.a, 1e-9, 1e-12, "transpose");
    // argument checks
    assert!(matches!(era(&ir, 4, Some(1), Some(1), Timebase::Discrete(dt), false), Err(Error::Value(_))));
    assert!(matches!(era(&ir, 40, None, None, Timebase::Discrete(dt), false), Err(Error::Value(_))));
}

fn balanced_sys() -> StateSpace {
    ssc(
        m(&[
            &[-1.958, -1.194, 1.824, -1.464],
            &[-1.194, -0.8344, 2.563, -1.351],
            &[-1.824, -2.563, -1.124, 2.704],
            &[-1.464, -1.351, -2.704, -11.08],
        ]),
        m(&[&[-0.9057], &[-0.4068], &[-0.3263], &[-0.3474]]),
        m(&[&[-0.9057, -0.4068, 0.3263, -0.3474]]),
        m(&[&[0.]]),
    )
}

fn elim(v: &[usize], method: &str) -> ModelReductionOptions {
    ModelReductionOptions {
        elim_states: Some(v.iter().map(|&i| Sig::Idx(i)).collect()),
        method: method.into(),
        ..Default::default()
    }
}

#[test]
fn test_modred_matchdc() {
    let r = modred(&balanced_sys(), &elim(&[2, 3], "matchdc")).unwrap();
    assert_mat_close(&r.a, &m(&[&[-4.431, -4.552], &[-4.552, -5.361]]), 0.0, 1.5e-3, "A");
    assert_mat_close(&r.b, &m(&[&[-1.362], &[-1.031]]), 0.0, 1.5e-3, "B");
    assert_mat_close(&r.c, &m(&[&[-1.362, -1.031]]), 0.0, 1.5e-3, "C");
    assert_mat_close(&r.d, &m(&[&[-0.08384]]), 0.0, 1.5e-2, "D");
}

#[test]
fn test_modred_unstable() {
    let sys = ssc(
        m(&[
            &[4.5418, 3.3999, 5.0342, 4.3808],
            &[0.3890, 0.3599, 0.4195, 0.1760],
            &[-4.2117, -3.2395, -4.6760, -4.2180],
            &[0.0052, 0.0429, 0.0155, 0.2743],
        ]),
        m(&[&[1., 1.], &[2., 2.], &[3., 3.], &[4., 4.]]),
        m(&[&[1., 2., 3., 4.], &[1., 2., 3., 4.]]),
        Mat::zeros(2, 2),
    );
    let r1 = modred(&sys, &elim(&[2, 3], "matchdc")).unwrap();
    let mut o = elim(&[2, 3], "matchdc");
    o.warn_unstable = false;
    let r2 = model_reduction(&sys, &o).unwrap();
    assert_eq!(r1.a, r2.a);
}

#[test]
fn test_modred_truncate() {
    let r = modred(&balanced_sys(), &elim(&[2, 3], "truncate")).unwrap();
    assert_mat_close(&r.a, &m(&[&[-1.958, -1.194], &[-1.194, -0.8344]]), 0.0, 1e-6, "A");
    assert_mat_close(&r.b, &m(&[&[-0.9057], &[-0.4068]]), 0.0, 1e-6, "B");
    assert_mat_close(&r.c, &m(&[&[-0.9057, -0.4068]]), 0.0, 1e-6, "C");
    assert_mat_close(&r.d, &m(&[&[0.]]), 0.0, 1e-6, "D");
}

fn canon_sys() -> StateSpace {
    ssc(
        m(&[&[-15., -7.5, -6.25, -1.875], &[8., 0., 0., 0.], &[0., 4., 0., 0.], &[0., 0., 1., 0.]]),
        m(&[&[2.], &[0.], &[0.], &[0.]]),
        m(&[&[0.5, 0.6875, 0.7031, 0.5]]),
        m(&[&[0.]]),
    )
}

/// Undo the sign/permutation freedom of the balanced realization, as the python test does.
fn normalize(r: &StateSpace, a_true: &Mat<f64>) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let ts = [m(&[&[1., 0.], &[0., -1.]]), m(&[&[-1., 0.], &[0., 1.]]), m(&[&[0., 1.], &[1., 0.]])];
    for t in &ts {
        let at = t * &r.a * t;
        if control_rs::linalg::allclose(at.as_ref(), a_true.as_ref(), 1e-2, 1e-2) {
            return (at, t * &r.b, &r.c * t);
        }
    }
    (r.a.clone(), r.b.clone(), r.c.clone())
}

#[test]
fn test_balred_truncate() {
    let r = &balred(&canon_sys(), &[2], "truncate", None).unwrap()[0];
    let at = m(&[&[-1.958, -1.194], &[-1.194, -0.8344]]);
    let (a, b, c) = normalize(r, &at);
    // MATLAB reference values are given to 4 digits
    assert_mat_close(&a, &at, 0.0, 1.5e-2, "A");
    assert_mat_close(&b, &m(&[&[0.9057], &[0.4068]]), 0.0, 1.5e-4, "B");
    assert_mat_close(&c, &m(&[&[0.9057, 0.4068]]), 0.0, 1.5e-4, "C");
    assert_mat_close(&r.d, &m(&[&[0.]]), 0.0, 1.5e-4, "D");
}

#[test]
fn test_balred_matchdc() {
    let r = &balred(&canon_sys(), &[2], "matchdc", None).unwrap()[0];
    let at = m(&[&[-4.43094773, -4.55232904], &[-4.55232904, -5.36195206]]);
    let (a, b, c) = normalize(r, &at);
    assert_mat_close(&a, &at, 0.0, 1.5e-2, "A");
    assert_mat_close(&b, &m(&[&[1.36235673], &[1.03114388]]), 0.0, 1.5e-4, "B");
    assert_mat_close(&c, &m(&[&[1.36235673, 1.03114388]]), 0.0, 1.5e-4, "C");
    assert_mat_close(&r.d, &m(&[&[-0.08383902]]), 0.0, 1.5e-4, "D");
}

#[test]
fn test_balred_unstable_and_orders() {
    // one unstable mode is kept exactly; the stable part is reduced
    let sys = ssc(
        m(&[&[1., 0., 0.], &[0., -2., 0.], &[0., 0., -10.]]),
        m(&[&[1.], &[1.], &[1.]]),
        m(&[&[1., 1., 0.1]]),
        m(&[&[0.]]),
    );
    let rs = balanced_reduction(&sys, &[2, 1], "truncate", None).unwrap();
    assert_eq!(rs[0].nstates(), 2);
    assert_eq!(rs[1].nstates(), 1);
    let mut p = eigvals(rs[0].a.as_ref()).unwrap();
    p.sort_by(|a, b| b.re.partial_cmp(&a.re).unwrap());
    assert_close(p[0].re, 1.0, 1e-9, 1e-12, "unstable pole kept");
    assert!(balanced_reduction(&sys, &[2], "other", None).is_err());
}

#[test]
fn test_minimal_realization() {
    let s = ssc(
        m(&[&[-1., 0.], &[0., -2.]]),
        m(&[&[1.], &[0.]]),
        m(&[&[1., 1.]]),
        m(&[&[0.]]),
    );
    let r = minimal_realization(&s.into(), None, false).unwrap();
    assert_eq!(r.nstates(), 1);
    let t = tf_siso(&[1., 1.], &[1., 3., 2.], &IoOptions::default()).unwrap();
    let r = minreal(&t.into(), None, false).unwrap();
    match r {
        System::Tf(t) => assert_eq!(t.den[0][0].len(), 2),
        _ => panic!(),
    }
}

#[test]
fn test_model_reduction_keep_elim() {
    let sys = rss(5, 3, 3, &RssOptions::default()).unwrap();
    let idx = |v: &[usize]| Some(v.iter().map(|&i| Sig::Idx(i)).collect::<Vec<_>>());
    let cases: Vec<(ModelReductionOptions, Option<(usize, usize, usize)>)> = vec![
        (ModelReductionOptions { elim_states: idx(&[1, 3]), ..Default::default() }, Some((3, 3, 3))),
        (ModelReductionOptions { elim_inputs: idx(&[1, 2]), keep_states: idx(&[1, 3]), ..Default::default() }, Some((2, 3, 1))),
        (ModelReductionOptions { elim_outputs: idx(&[1, 2]), keep_inputs: idx(&[0, 1]), ..Default::default() }, Some((5, 1, 2))),
        (ModelReductionOptions { keep_states: idx(&[2, 0]), keep_outputs: idx(&[0, 1]), ..Default::default() }, Some((2, 2, 3))),
        (
            ModelReductionOptions {
                keep_states: Some(vec!["x[0]".into(), "x[3]".into()]),
                keep_inputs: Some(vec!["u[0]".into()]),
                ..Default::default()
            },
            Some((2, 3, 1)),
        ),
        (ModelReductionOptions { elim_inputs: idx(&[0, 1, 2]), ..Default::default() }, Some((5, 3, 0))),
        (ModelReductionOptions { elim_outputs: idx(&[0, 1, 2]), ..Default::default() }, Some((5, 0, 3))),
        (ModelReductionOptions { elim_states: idx(&[0, 1, 2, 3, 4]), ..Default::default() }, Some((0, 3, 3))),
        (ModelReductionOptions { elim_states: idx(&[0, 1]), keep_states: idx(&[1, 2]), ..Default::default() }, None),
    ];
    for method in ["truncate", "matchdc"] {
        for (o, want) in &cases {
            let o = ModelReductionOptions { method: method.into(), warn_unstable: false, ..o.clone() };
            match want {
                None => assert!(matches!(model_reduction(&sys, &o), Err(Error::Value(_)))),
                Some((nx, ny, nu)) => {
                    let r = model_reduction(&sys, &o).unwrap();
                    assert_eq!((r.nstates(), r.noutputs(), r.ninputs()), (*nx, *ny, *nu));
                    if method == "matchdc" && *nu > 0 && *ny > 0 {
                        let chk = ssc(
                            sys.a.clone(),
                            Mat::from_fn(5, *nu, |i, j| sys.b[(i, j)]),
                            Mat::from_fn(*ny, 5, |i, j| sys.c[(i, j)]),
                            Mat::from_fn(*ny, *nu, |i, j| sys.d[(i, j)]),
                        );
                        let z = c64::new(0.0, 0.0);
                        let (g1, g2) = (r.eval_at(z).unwrap(), chk.eval_at(z).unwrap());
                        for i in 0..*ny {
                            for j in 0..*nu {
                                assert!((g1[(i, j)] - g2[(i, j)]).norm() < 1e-7 * (1.0 + g2[(i, j)].norm()));
                            }
                        }
                    }
                }
            }
        }
    }
}
