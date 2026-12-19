//! Port of python-control/control/tests/statesp_test.py plus fixture parity
//! (tests/fixtures/statesp.json).
//! Requirements: SRS-STATESP-001..011.

mod common;

use common::*;
use control_rs::linalg::{Mat, c64, mat as m, sort_complex};
use control_rs::*;

fn sys322() -> StateSpace {
    StateSpace::new(
        m(&[&[-3., 4., 2.], &[-1., -3., 0.], &[2., 5., 3.]]).unwrap(),
        m(&[&[1., 4.], &[-3., -3.], &[-2., 1.]]).unwrap(),
        m(&[&[4., 2., -3.], &[1., 4., 3.]]).unwrap(),
        m(&[&[-2., 4.], &[0., 1.]]).unwrap(),
    )
    .unwrap()
    .with_name("sys322")
    .unwrap()
}

fn in_ss(case_name: &str, key: &str) -> StateSpace {
    let f = fixture("statesp");
    let (i, _) = case(&f, case_name);
    fx_ss(&i[key])
}

fn expect_ss(case_name: &str) -> StateSpace {
    let f = fixture("statesp");
    let (_, e) = case(&f, case_name);
    fx_ss(&e["sys"])
}

fn assert_ss_mats(a: &StateSpace, b: &StateSpace, what: &str) {
    assert_mat_close(&a.a, &b.a, RTOL, ATOL, &format!("{what} A"));
    assert_mat_close(&a.b, &b.b, RTOL, ATOL, &format!("{what} B"));
    assert_mat_close(&a.c, &b.c, RTOL, ATOL, &format!("{what} C"));
    assert_mat_close(&a.d, &b.d, RTOL, ATOL, &format!("{what} D"));
}

#[test]
fn fixture_binary_ops() {
    for (name, op) in [
        ("add_sys322_sys222", "add"),
        ("sub_sys322_sys222", "sub"),
        ("mul_sys322_sys222", "mul"),
        ("feedback_sys322_sys222", "feedback"),
        ("lft_sys322_sys222", "lft"),
        ("append_siso", "append"),
    ] {
        let (a, b) = (in_ss(name, "a"), in_ss(name, "b"));
        let r = match op {
            "add" => &a + &b,
            "sub" => &a - &b,
            "mul" => &a * &b,
            "feedback" => a.feedback(&b, -1.0),
            "lft" => a.lft(&b, None, None),
            _ => a.append(&b),
        }
        .unwrap();
        assert_ss_mats(&r, &expect_ss(name), name);
    }
}

#[test]
fn fixture_neg_slice_sample() {
    let a = in_ss("neg_sys322", "sys");
    assert_ss_mats(&a.neg().unwrap(), &expect_ss("neg_sys322"), "neg");

    let f = fixture("statesp");
    let (i, _) = case(&f, "slice_sys322");
    let s = fx_ss(&i["sys"]);
    let (r, c) = (num(&i["row"]) as usize, num(&i["col"]) as usize);
    assert_ss_mats(
        &s.subsystem(&[r], &[c]).unwrap(),
        &expect_ss("slice_sys322"),
        "slice",
    );

    for (name, method) in [
        ("sample_zoh", SampleMethod::Zoh),
        ("sample_tustin", SampleMethod::Bilinear),
    ] {
        let (i, _) = case(&f, name);
        let s = fx_ss(&i["sys"]);
        let sd = s.sample(num(&i["Ts"]), method, None, None, true).unwrap();
        // expm is a different (Higham) implementation than scipy's: allow 1e-12 relative
        let e = expect_ss(name);
        assert_mat_close(&sd.a, &e.a, 1e-12, 1e-14, name);
        assert_mat_close(&sd.b, &e.b, 1e-12, 1e-14, name);
        assert_mat_close(&sd.c, &e.c, 1e-12, 1e-14, name);
        assert_mat_close(&sd.d, &e.d, 1e-12, 1e-14, name);
        assert_eq!(sd.dt(), Timebase::Discrete(num(&i["Ts"])));
    }
}

#[test]
fn fixture_poles_zeros_damp() {
    let f = fixture("statesp");
    let (i, e) = case(&f, "pole_sys322");
    // eigenvalues: LAPACK vs faer differ in the last bits
    assert_cvec_close(
        &sorted(fx_ss(&i["sys"]).poles().unwrap()),
        &vec_c(&e["poles"]),
        1e-12,
        1e-12,
        "poles",
    );
    for name in ["zero_sys322", "zero_siso"] {
        let (i, e) = case(&f, name);
        // AB08ND reduces the pencil differently than scipy's QZ on the full Rosenbrock matrix
        assert_cvec_close(
            &sorted(fx_ss(&i["sys"]).zeros().unwrap()),
            &vec_c(&e["zeros"]),
            1e-9,
            1e-9,
            name,
        );
    }
    let (i, e) = case(&f, "damp_sys322");
    let (wn, zeta, p) = fx_ss(&i["sys"]).damp().unwrap();
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| {
        p[a].re
            .partial_cmp(&p[b].re)
            .unwrap()
            .then(p[a].im.partial_cmp(&p[b].im).unwrap())
    });
    let ep = vec_c(&e["poles"]);
    let mut epi: Vec<usize> = (0..ep.len()).collect();
    epi.sort_by(|&a, &b| {
        ep[a]
            .re
            .partial_cmp(&ep[b].re)
            .unwrap()
            .then(ep[a].im.partial_cmp(&ep[b].im).unwrap())
    });
    let (ewn, ez) = (vec_f(&e["wn"]), vec_f(&e["zeta"]));
    for (k, l) in idx.iter().zip(&epi) {
        assert_close(wn[*k], ewn[*l], 1e-12, 1e-12, "wn");
        assert_close(zeta[*k], ez[*l], 1e-12, 1e-12, "zeta");
    }
}

#[test]
fn fixture_dcgain_evalfr_freqresp() {
    let f = fixture("statesp");
    let (i, e) = case(&f, "dcgain_sys322");
    assert_mat_close(
        &fx_ss(&i["sys"]).dcgain().unwrap(),
        &fx_mat(&e["dcgain"]),
        RTOL,
        ATOL,
        "dcgain",
    );
    let (i, e) = case(&f, "evalfr_sys322");
    let r = evalfr(&fx_ss(&i["sys"]), cnum(&i["s"])).unwrap();
    let ev: Vec<Vec<c64>> = e["value"].as_array().unwrap().iter().map(vec_c).collect();
    for (k, row) in ev.iter().enumerate() {
        assert_cvec_close(
            &(0..row.len()).map(|j| r[(k, j)]).collect::<Vec<_>>(),
            row,
            RTOL,
            ATOL,
            "evalfr",
        );
    }
    let (i, e) = case(&f, "freqresp_sys322");
    let fr = fx_ss(&i["sys"])
        .frequency_response(&vec_f(&i["omega"]))
        .unwrap();
    let ef = &e["fresp"];
    for (a, row) in ef.as_array().unwrap().iter().enumerate() {
        for (b, v) in row.as_array().unwrap().iter().enumerate() {
            assert_cvec_close(&fr.fresp[a][b], &vec_c(v), RTOL, ATOL, "fresp");
        }
    }
}

#[test]
fn fixture_conversions() {
    let f = fixture("statesp");
    for name in ["ss2tf_siso", "ss2tf_sys322"] {
        let (i, e) = case(&f, name);
        let t = ss2tf(&fx_ss(&i["sys"]), &IoOptions::default()).unwrap();
        // characteristic polynomials via eigenvalues: 1e-9 relative
        assert_tf_close(&t, &fx_tf(&e["tf"]), 1e-9, 1e-9, name);
    }
    let (i, e) = case(&f, "tf2ss_siso");
    let s = tf2ss(&fx_tf(&i["tf"]), &IoOptions::default()).unwrap();
    assert_ss_mats(&s, &fx_ss(&e["sys"]), "tf2ss");
    let (i, e) = case(&f, "is_static_gain");
    let s = fx_ss(&i["sys"]);
    assert_eq!(s.nstates() == 0, e["value"].as_bool().unwrap());
    let (i, e) = case(&f, "returnScipySignalLTI_shapes");
    let s = fx_ss(&i["sys"]);
    assert_eq!(s.ninputs(), num(&e["ninputs"]) as usize);
    assert_eq!(s.noutputs(), num(&e["noutputs"]) as usize);
}

#[test]
fn test_constructor_errors_and_d_broadcast() {
    // wrong B shape
    let r = StateSpace::new(
        Mat::zeros(2, 2),
        Mat::zeros(3, 1),
        Mat::zeros(1, 2),
        Mat::zeros(1, 1),
    );
    assert!(matches!(r, Err(Error::Value(_))));
    // A not square
    assert!(
        StateSpace::new(
            Mat::zeros(2, 3),
            Mat::zeros(2, 1),
            Mat::zeros(1, 2),
            Mat::zeros(1, 1)
        )
        .is_err()
    );
    // scalar zero D broadcasts
    let s = StateSpace::new(
        Mat::zeros(2, 2),
        Mat::zeros(2, 3),
        Mat::zeros(4, 2),
        Mat::zeros(1, 1),
    )
    .unwrap();
    assert_eq!((s.d.nrows(), s.d.ncols()), (4, 3));
    // empty system
    let g = StateSpace::new(
        Mat::zeros(0, 0),
        Mat::zeros(0, 0),
        Mat::zeros(0, 0),
        Mat::zeros(0, 0),
    )
    .unwrap();
    assert_eq!((g.nstates(), g.ninputs(), g.noutputs()), (0, 0, 0));
    // static gain has unspecified timebase
    let g = StateSpace::static_gain(m(&[&[1., 2., 3.], &[4., 5., 6.]]).unwrap(), None).unwrap();
    assert_eq!(g.dt(), Timebase::Unspecified);
    assert_eq!((g.b.nrows(), g.b.ncols()), (0, 3));
}

#[test]
fn test_pow_and_div() {
    let s = sys322();
    let p2 = s.pow(2).unwrap();
    let mm = s.mul(&s).unwrap();
    assert_ss_mats(&p2, &mm, "pow2");
    let inv = s.pow(-1).unwrap();
    let one = s.mul(&inv).unwrap();
    let g = one.eval_at(c64::new(0.5, 1.0)).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((g[(i, j)] - c64::new(want, 0.0)).norm() < 1e-9);
        }
    }
    let d = s.div_scalar(2.0).unwrap();
    assert_mat_close(&d.d, &(&s.d * 0.5), RTOL, ATOL, "div");
}

#[test]
fn test_minreal() {
    let s = StateSpace::new(
        m(&[&[-2., 0.5, 0.], &[0.5, -0.3, 0.], &[0., 0., -0.1]]).unwrap(),
        m(&[&[0.3, -1.3], &[0.1, 0.], &[1.0, 0.0]]).unwrap(),
        m(&[&[0., 0.1, 0.0], &[-0.3, -0.2, 0.0]]).unwrap(),
        m(&[&[0., -0.8], &[-0.3, 0.]]).unwrap(),
    )
    .unwrap();
    let r = s.minreal(0.0).unwrap();
    assert_eq!(r.nstates(), 2);
    let mut e = r.poles().unwrap();
    sort_complex(&mut e);
    assert!((e[0].re + 2.136154).abs() < 1e-6 && (e[1].re + 0.1638459).abs() < 1e-6);
    // static gain regression
    let g = StateSpace::static_gain(m(&[&[1.0]]).unwrap(), None).unwrap();
    assert_eq!(g.minreal(0.0).unwrap().d[(0, 0)], 1.0);
}

#[test]
fn test_remove_useless_states() {
    let mut s = StateSpace::new(
        m(&[
            &[1., 2., 0., 0.],
            &[3., 4., 0., 0.],
            &[5., 6., 0., 0.],
            &[7., 8., 0., 0.],
        ])
        .unwrap(),
        m(&[&[0., 1.], &[0., 0.], &[0., 0.], &[0., 0.]]).unwrap(),
        m(&[&[0., 0., 0., 0.], &[0., 0., 0., 0.], &[1., 1., 0., 0.]]).unwrap(),
        Mat::zeros(3, 2),
    )
    .unwrap();
    s.remove_useless_states();
    assert_eq!(s.nstates(), 2);
    assert_eq!(s.state_labels(), &["x[0]".to_string(), "x[1]".to_string()]);
}

#[test]
fn test_str_and_repr() {
    let s = sys322();
    let tref = "<StateSpace>: sys322
Inputs (2): ['u[0]', 'u[1]']
Outputs (2): ['y[0]', 'y[1]']
States (3): ['x[0]', 'x[1]', 'x[2]']

A = [[-3.  4.  2.]
     [-1. -3.  0.]
     [ 2.  5.  3.]]

B = [[ 1.  4.]
     [-3. -3.]
     [-2.  1.]]

C = [[ 4.  2. -3.]
     [ 1.  4.  3.]]

D = [[-2.  4.]
     [ 0.  1.]]";
    assert_eq!(s.to_string(), tref);
    let rref = "StateSpace(
array([[-3.,  4.,  2.],
       [-1., -3.,  0.],
       [ 2.,  5.,  3.]]),
array([[ 1.,  4.],
       [-3., -3.],
       [-2.,  1.]]),
array([[ 4.,  2., -3.],
       [ 1.,  4.,  3.]]),
array([[-2.,  4.],
       [ 0.,  1.]]),
name='sys322', states=3, outputs=2, inputs=2)";
    assert_eq!(iosys_repr(&s, Some("eval")).unwrap(), rref);
    let sd = s.clone().with_dt(Timebase::DiscreteUnspecified);
    assert!(sd.to_string().contains("\ndt = True\n"));
}

#[test]
fn test_horner_at_pole_and_dcgain_integrator() {
    let s = fx_ss(
        &serde_json::json!({"A": [[0.0]], "B": [[1.0]], "C": [[1.0]], "D": [[0.0]], "dt": 0.0}),
    );
    let g = s.dcgain().unwrap();
    assert!(g[(0, 0)].is_infinite());
    let sd = fx_ss(
        &serde_json::json!({"A": [[1.0]], "B": [[1.0]], "C": [[1.0]], "D": [[0.0]], "dt": 0.1}),
    );
    assert!(sd.dcgain().unwrap()[(0, 0)].is_infinite());
}

#[test]
fn test_dynamics_and_output() {
    let s = sys322();
    let x = [1.0, 2.0, 3.0];
    let u = [1.0, -1.0];
    let dx = s.dynamics(0.0, &x, &u).unwrap();
    assert_eq!(
        dx,
        vec![
            -3. + 8. + 6. + 1. - 4.,
            -1. - 6. - 3. + 3.,
            2. + 10. + 9. - 2. - 1.
        ]
    );
    let y = s.output(0.0, &x, &u).unwrap();
    assert_eq!(y, vec![4. + 4. - 9. - 2. - 4., 1. + 8. + 9. - 1.]);
    assert!(s.dynamics(0.0, &[1.0], &u).is_err());
    assert!(s.output(0.0, &x, &[1.0]).is_err());
}

#[test]
fn test_subsystem_names() {
    let s = sys322()
        .with_inputs(["a", "b"])
        .unwrap()
        .with_outputs(["p", "q"])
        .unwrap();
    let sub = s.subsystem_by_name(&["q"], &["a"]).unwrap();
    assert_eq!(sub.input_labels(), &["a".to_string()]);
    assert_eq!(sub.name(), "sys322$indexed");
    assert!(s.subsystem(&[5], &[0]).is_err());
}

#[test]
fn test_rss_drss() {
    for (n, p, mm) in [(1, 1, 1), (4, 2, 3), (7, 3, 1)] {
        let s = rss(
            n,
            p,
            mm,
            &RssOptions {
                seed: Some(n as u64),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((s.nstates(), s.noutputs(), s.ninputs()), (n, p, mm));
        assert!(s.poles().unwrap().iter().all(|z| z.re < 0.0));
        let d = drss(
            n,
            p,
            mm,
            &RssOptions {
                seed: Some(1 + n as u64),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(d.poles().unwrap().iter().all(|z| z.norm() < 1.0));
        assert_eq!(d.dt(), Timebase::DiscreteUnspecified);
    }
    let s = rss(
        3,
        1,
        1,
        &RssOptions {
            strictly_proper: true,
            seed: Some(3),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(s.d[(0, 0)], 0.0);
    assert!(matches!(
        rss(0, 1, 1, &RssOptions::default()),
        Err(Error::Value(_))
    ));
    assert!(
        drss(
            2,
            1,
            1,
            &RssOptions {
                io: IoOptions::dt(Timebase::Continuous),
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn test_summing_junction() {
    let s = summing_junction(SignalSpec::from(["r", "-y"]), Some("e"), None, None, None).unwrap();
    assert_eq!(s.d[(0, 0)], 1.0);
    assert_eq!(s.d[(0, 1)], -1.0);
    assert_eq!(s.input_labels(), &["r".to_string(), "y".to_string()]);
    let s = summing_junction(SignalSpec::Count(2), None, Some(2), None, None).unwrap();
    assert_eq!((s.noutputs(), s.ninputs()), (2, 4));
    assert_eq!(s.d[(1, 3)], 1.0);
    assert_eq!(s.output_labels(), &["y[0]".to_string(), "y[1]".to_string()]);
}

#[test]
fn test_linfnorm() {
    // G = 1 / (s^2 + 0.2 s + 1): peak 1/(2 zeta sqrt(1 - zeta^2)) at sqrt(1 - 2 zeta^2)
    let t = TransferFunction::siso(vec![1.0], vec![1.0, 0.2, 1.0], Timebase::Continuous).unwrap();
    let (g, w) = linfnorm(&System::Tf(t), None).unwrap();
    let z: f64 = 0.1;
    assert_close(
        g,
        1.0 / (2.0 * z * (1.0 - z * z).sqrt()),
        1e-8,
        0.0,
        "gpeak",
    );
    assert_close(w, (1.0 - 2.0 * z * z).sqrt(), 1e-6, 0.0, "fpeak");
}

#[test]
fn test_ssdata_ss2io_tf2io() {
    let s = sys322();
    let (a, _, _, d) = ssdata(&System::Ss(s.clone())).unwrap();
    assert_mat_close(&a, &s.a, 0.0, 0.0, "A");
    assert_mat_close(&d, &s.d, 0.0, 0.0, "D");
    let io = ss2io(&s, &IoOptions::named("copy")).unwrap();
    assert_eq!(io.name(), "copy");
    let t = TransferFunction::siso(vec![1.0], vec![1.0, 1.0], Timebase::Continuous).unwrap();
    assert_eq!(tf2io(&t, &IoOptions::default()).unwrap().nstates(), 1);
}

#[test]
fn test_linear_ic_system() {
    // unity negative feedback of P = 1/(s+1): closed loop 1/(s+2)
    let p = fx_ss(
        &serde_json::json!({"A": [[-1.0]], "B": [[1.0]], "C": [[1.0]], "D": [[0.0]], "dt": 0.0}),
    );
    let io = IoSignals::new(1, 1, 1, Timebase::Continuous);
    let ic = LinearICSystem::new(
        vec![p],
        m(&[&[-1.0]]).unwrap(),
        m(&[&[1.0]]).unwrap(),
        m(&[&[1.0]]).unwrap(),
        io,
        None,
    )
    .unwrap();
    assert_eq!(ic.ss.a[(0, 0)], -2.0);
    assert_eq!(ic.poles().unwrap()[0].re, -2.0);
}
