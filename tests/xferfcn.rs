//! Port of python-control/control/tests/xferfcn_test.py plus fixture parity
//! (tests/fixtures/xferfcn.json).
//! Requirements: SRS-XFERFCN-001..005.

mod common;

use common::*;
use control_rs::linalg::c64;
use control_rs::*;

fn siso(n: &[f64], d: &[f64]) -> TransferFunction {
    TransferFunction::siso(n.to_vec(), d.to_vec(), Timebase::Continuous).unwrap()
}

#[test]
fn fixture_arithmetic() {
    let f = fixture("xferfcn");
    for name in [
        "add_siso",
        "sub_siso",
        "mul_siso",
        "div_siso",
        "feedback_siso",
        "mimo_mul",
    ] {
        let (i, e) = case(&f, name);
        let (a, b) = (fx_tf(&i["a"]), fx_tf(&i["b"]));
        let r = match name {
            "add_siso" => &a + &b,
            "sub_siso" => &a - &b,
            "mul_siso" | "mimo_mul" => &a * &b,
            "div_siso" => &a / &b,
            _ => a.feedback(&b, -1.0),
        }
        .unwrap();
        let ex = fx_tf(&e["tf"]);
        assert_eq!(r.num, ex.num, "{name} num");
        assert_eq!(r.den, ex.den, "{name} den");
    }
    let (i, e) = case(&f, "pow_siso");
    let r = fx_tf(&i["a"]).pow(num(&i["n"]) as i32).unwrap();
    assert_eq!(r.num, fx_tf(&e["tf"]).num);
    assert_eq!(r.den, fx_tf(&e["tf"]).den);
}

#[test]
fn fixture_eval_poles_zeros() {
    let f = fixture("xferfcn");
    let (i, e) = case(&f, "dcgain_mimo");
    assert_mat_close(
        &fx_tf(&i["tf"]).dcgain().unwrap(),
        &fx_mat(&e["dcgain"]),
        RTOL,
        ATOL,
        "dcgain",
    );
    let (i, e) = case(&f, "evalfr_siso");
    let v = evalfr(&fx_tf(&i["tf"]), cnum(&i["s"])).unwrap()[(0, 0)];
    assert_cvec_close(&[v], &[cnum(&e["value"])], RTOL, ATOL, "evalfr");
    let (i, e) = case(&f, "freqresp_mimo");
    let fr = fx_tf(&i["tf"])
        .frequency_response(&vec_f(&i["omega"]))
        .unwrap();
    for (a, row) in e["fresp"].as_array().unwrap().iter().enumerate() {
        for (b, v) in row.as_array().unwrap().iter().enumerate() {
            assert_cvec_close(&fr.fresp[a][b], &vec_c(v), RTOL, ATOL, "fresp");
        }
    }
    // roots via companion eigenvalues (faer vs LAPACK): 1e-12
    for name in ["poles_mimo", "poles_siso"] {
        let (i, e) = case(&f, name);
        assert_cvec_close(
            &sorted(fx_tf(&i["tf"]).poles().unwrap()),
            &vec_c(&e["poles"]),
            1e-12,
            1e-12,
            name,
        );
    }
    let (i, e) = case(&f, "zeros_siso");
    assert_cvec_close(
        &sorted(fx_tf(&i["tf"]).zeros().unwrap()),
        &vec_c(&e["zeros"]),
        1e-12,
        1e-12,
        "zeros",
    );
}

#[test]
fn fixture_conversion_and_sampling() {
    let f = fixture("xferfcn");
    let (i, e) = case(&f, "tf_from_ss");
    let t = ss2tf(&fx_ss(&i["sys"]), &IoOptions::default()).unwrap();
    assert_tf_close(&t, &fx_tf(&e["tf"]), 1e-9, 1e-9, "tf_from_ss");
    let (i, e) = case(&f, "minreal_cancel");
    assert_tf_close(
        &fx_tf(&i["tf"]).minreal(None).unwrap(),
        &fx_tf(&e["tf"]),
        1e-9,
        1e-12,
        "minreal",
    );
    let (i, e) = case(&f, "zpk");
    let t = zpk(
        &vec_c(&i["zeros"]),
        &vec_c(&i["poles"]),
        num(&i["gain"]),
        &IoOptions::default(),
    )
    .unwrap();
    assert_tf_close(&t, &fx_tf(&e["tf"]), RTOL, ATOL, "zpk");
    for (name, method) in [
        ("sample_zoh", SampleMethod::Zoh),
        ("sample_tustin", SampleMethod::Bilinear),
        ("sample_matched", SampleMethod::Matched),
    ] {
        let (i, e) = case(&f, name);
        let ts = num(&i["Ts"]);
        let sd = fx_tf(&i["tf"])
            .sample(ts, method, None, None, true)
            .unwrap();
        // expm / eigenvalue based: 1e-9 relative
        assert_tf_close(&sd, &fx_tf(&e["tf"]), 1e-9, 1e-12, name);
        assert_eq!(sd.dt(), Timebase::Discrete(ts));
    }
}

#[test]
fn test_constructor_errors() {
    assert!(matches!(
        TransferFunction::new(vec![vec![vec![1.0]]], vec![vec![vec![0.0]]]),
        Err(Error::Value(_))
    ));
    assert!(
        TransferFunction::new(vec![vec![vec![1.0], vec![1.0]]], vec![vec![vec![1.0]]]).is_err()
    );
    assert!(
        TransferFunction::new(
            vec![vec![vec![1.0]], vec![vec![1.0], vec![2.0]]],
            vec![vec![vec![1.0]], vec![vec![1.0], vec![2.0]]]
        )
        .is_err()
    );
    let r = TransferFunction::with_options(
        vec![vec![vec![1.0]]],
        vec![vec![vec![1.0]]],
        &IoOptions {
            states: Some(SignalSpec::Count(1)),
            ..Default::default()
        },
    );
    assert!(matches!(r, Err(Error::Type(_))));
}

#[test]
fn test_truncate_coefficients() {
    let t = siso(&[0., 0., 1., 2.], &[1., 2., 3.]);
    assert_eq!(t.num[0][0], vec![1., 2.]);
    let t = siso(&[0., 0., 0.], &[3., 2., 1.]);
    assert_eq!(t.num[0][0], vec![0.]);
    assert_eq!(t.den[0][0], vec![1.]);
}

#[test]
fn test_scalar_ops_and_neg() {
    let t = siso(&[1., 3.], &[1., 2., 3.]);
    let r = t.add_scalar(5.0).unwrap();
    assert_eq!(r.num[0][0], vec![5., 11., 18.]);
    let r = (&t * 3.0).unwrap();
    assert_eq!(r.num[0][0], vec![3., 9.]);
    let r = (&t / 3.0).unwrap();
    assert_eq!(r.num[0][0], vec![1., 3.]);
    assert_eq!(r.den[0][0], vec![3., 6., 9.]);
    assert_eq!(t.neg().unwrap().num[0][0], vec![-1., -3.]);
}

#[test]
fn test_add_inconsistent_dimension() {
    let a = TransferFunction::new(
        vec![vec![vec![1.0], vec![1.0]]],
        vec![vec![vec![1.0], vec![1.0]]],
    )
    .unwrap();
    let b = TransferFunction::new(
        vec![vec![vec![1.0]], vec![vec![1.0]]],
        vec![vec![vec![1.0]], vec![vec![1.0]]],
    )
    .unwrap();
    assert!(matches!(&a + &b, Err(Error::Value(_))));
    assert!(matches!(&b * &b, Err(Error::Value(_))));
}

#[test]
fn test_common_den() {
    let eps = f64::EPSILON;
    let tol_imag = (eps * 5.0 * 2.0 * 2.0).sqrt() * 0.9;
    let p4 = control_rs::linalg::poly(&[
        c64::new(-2.0, tol_imag),
        c64::new(-2.0, -tol_imag),
        c64::new(-3.0, 0.0),
    ]);
    let numin = vec![vec![vec![1.0]; 5]; 2];
    let denin = vec![
        vec![
            vec![1., 3., 2.],
            vec![1., 6., 11., 6.],
            vec![1., 6., 11., 6.],
            vec![1., 6., 11., 6.],
            vec![1., 6., 11., 6.],
        ],
        vec![
            vec![1., 12., 47., 60.],
            vec![1., 9., 26., 24.],
            vec![1., 7., 16., 12.],
            vec![1., 7., 17., 15.],
            p4,
        ],
    ];
    let sys = TransferFunction::new(numin, denin).unwrap();
    let (num_, den, _) = sys.common_den(None, false).unwrap().unwrap();
    let numref = [
        [
            [0., 0., 1., 12., 47., 60.],
            [0., 0., 0., 1., 4., 0.],
            [0., 0., 0., 1., 2., 0.],
            [0., 0., 0., 1., 4., 5.],
            [0., 0., 0., 1., 2., 0.],
        ],
        [
            [0., 0., 0., 1., 3., 2.],
            [0., 0., 0., 1., 1., 0.],
            [0., 0., 0., 1., 1., 0.],
            [0., 0., 0., 1., 3., 2.],
            [0., 0., 0., 1., 1., 0.],
        ],
    ];
    let denref = [
        [1., 15., 85., 225., 274., 120.],
        [1., 10., 35., 50., 24., 0.],
        [1., 8., 23., 28., 12., 0.],
        [1., 10., 40., 80., 79., 30.],
        [1., 8., 23., 28., 12., 0.],
    ];
    for i in 0..2 {
        for j in 0..5 {
            assert_vec_close(&num_[i][j], &numref[i][j], 1e-6, 1e-6, "num");
        }
    }
    for j in 0..5 {
        assert_vec_close(
            &(0..6).map(|k| den[(j, k)]).collect::<Vec<_>>(),
            &denref[j],
            1e-6,
            1e-6,
            "den",
        );
    }
}

#[test]
fn test_common_den_nonproper_and_poles() {
    let tf1 = TransferFunction::new(
        vec![vec![vec![1., 2., 3.]], vec![vec![1., 2.]]],
        vec![vec![vec![1., -2.]], vec![vec![1., -3.]]],
    )
    .unwrap();
    assert!(matches!(tf1.common_den(None, false), Err(Error::Value(_))));
    assert!(tf1.common_den(None, true).unwrap().is_none());
    let sys = TransferFunction::new(
        vec![vec![vec![1.], vec![1.]], vec![vec![1.], vec![1.]]],
        vec![
            vec![vec![1., 2.], vec![1., 3.]],
            vec![vec![1., 4., 4.], vec![1., 9., 14.]],
        ],
    )
    .unwrap();
    let p: Vec<f64> = sys.poles().unwrap().iter().map(|z| z.re).collect();
    assert_vec_close(&p, &[-2., -2., -7., -3., -2.], 1e-6, 1e-6, "poles");
}

#[test]
fn test_state_space_conversion_mimo() {
    let s = TransferFunction::s();
    let num_ = (&(&s.mul(&s).unwrap() * 0.5).unwrap() + &(&s * 0.1).unwrap())
        .unwrap()
        .add_scalar(0.2)
        .unwrap();
    let den = siso(&[1.0, 3.6, 6.3, 2.3], &[1.0]);
    let h = num_.div(&den).unwrap();
    let hs = h.mul(&s).unwrap();
    let big = TransferFunction::new(
        vec![vec![h.num[0][0].clone()], vec![hs.num[0][0].clone()]],
        vec![vec![h.den[0][0].clone()], vec![h.den[0][0].clone()]],
    )
    .unwrap();
    let sys = StateSpace::from_tf(&big).unwrap();
    let h2 = TransferFunction::from_ss(&sys).unwrap();
    // eigenvalue-based ss2tf: 1e-8
    assert_tf_close(
        &h2.subsystem(&[0], &[0]).unwrap(),
        &big.subsystem(&[0], &[0]).unwrap(),
        1e-8,
        1e-8,
        "H00",
    );
    assert_tf_close(
        &h2.subsystem(&[1], &[0]).unwrap(),
        &big.subsystem(&[1], &[0]).unwrap(),
        1e-8,
        1e-8,
        "H10",
    );
}

#[test]
fn test_minreal_variants() {
    let t = siso(&[1., 3., 2.], &[1., 6., 11., 6.])
        .minreal(None)
        .unwrap();
    assert_tf_close(&t, &siso(&[1.], &[1., 3.]), 1e-9, 1e-12, "minreal");
    let s = TransferFunction::s();
    let g = (&s.add_scalar(1.0).unwrap() / &s.add_scalar(1.0).unwrap().pow(2).unwrap())
        .unwrap()
        .minreal(None)
        .unwrap();
    assert_eq!(g.den[0][0].len(), 2);
}

#[test]
fn test_dcgain_discrete_and_static() {
    let t = TransferFunction::siso(vec![0.5], vec![1.0, -0.5], Timebase::Discrete(0.1)).unwrap();
    assert_close(t.dcgain().unwrap()[(0, 0)], 1.0, 1e-12, 0.0, "dc");
    assert!(siso(&[2.0], &[1.0]).isstatic());
    assert!(!siso(&[1.0], &[1.0, 1.0]).isstatic());
    assert_eq!(siso(&[2.0], &[1.0]).dt(), Timebase::Continuous);
    assert_eq!(
        TransferFunction::new(vec![vec![vec![2.0]]], vec![vec![vec![1.0]]])
            .unwrap()
            .dt(),
        Timebase::Unspecified
    );
}

#[test]
fn test_class_constants() {
    let s = TransferFunction::s();
    assert_eq!(
        (s.num[0][0].clone(), s.den[0][0].clone(), s.dt()),
        (vec![1., 0.], vec![1.], Timebase::Continuous)
    );
    let z = tf_var("z").unwrap();
    assert_eq!(z.dt(), Timebase::DiscreteUnspecified);
}

fn body(t: &TransferFunction) -> String {
    let s = t.to_string();
    s.split_once("\n\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default()
}

#[test]
fn test_printing_polynomial() {
    assert_eq!(
        body(&TransferFunction::new(vec![vec![vec![0.]]], vec![vec![vec![1.]]]).unwrap()),
        "  0\n  -\n  1"
    );
    assert_eq!(
        body(&TransferFunction::new(vec![vec![vec![1.0001]]], vec![vec![vec![-1.1111]]]).unwrap()),
        "    1\n  ------\n  -1.111"
    );
    assert_eq!(
        body(&siso(&[1., 0.], &[2., 1.])),
        "     s\n  -------\n  2 s + 1"
    );
    assert_eq!(
        body(&siso(&[2., 0., -1.], &[1., 0., 0., 1.2])),
        "  2 s^2 - 1\n  ---------\n  s^3 + 1.2"
    );
    let t = TransferFunction::siso(vec![1., 0.], vec![2., 1.], Timebase::Discrete(1.0)).unwrap();
    let s = t.to_string();
    let header: Vec<&str> = s.split("\n\n").next().unwrap().split('\n').collect();
    assert_eq!(header[3], "dt = 1.0");
    assert_eq!(body(&t), "     z\n  -------\n  2 z + 1");
}

#[test]
fn test_printing_zpk() {
    let cases: Vec<(Vec<c64>, Vec<c64>, f64, &str)> = vec![
        (
            vec![c64::new(0., 0.)],
            vec![c64::new(-1., 0.)],
            1.0,
            "    s\n  -----\n  s + 1",
        ),
        (
            vec![c64::new(-1., 0.)],
            vec![c64::new(-1., 0.)],
            2.0,
            "  2 (s + 1)\n  ---------\n    s + 1",
        ),
        (
            vec![c64::new(-1., 0.)],
            vec![c64::new(-1., 0.)],
            0.0,
            "  0\n  -\n  1",
        ),
        (
            vec![c64::new(-1., 0.)],
            vec![c64::new(0., 1.), c64::new(0., -1.)],
            1.0,
            "        s + 1\n  -----------------\n  (s - 1j) (s + 1j)",
        ),
        (
            vec![c64::new(1., 0.)],
            vec![c64::new(-1., 1.), c64::new(-1., -1.)],
            1.0,
            "            s - 1\n  -------------------------\n  (s + (1-1j)) (s + (1+1j))",
        ),
    ];
    for (z, p, k, out) in cases {
        let g = zpk(&z, &p, k, &IoOptions::default())
            .unwrap()
            .with_display_format("zpk")
            .unwrap();
        assert_eq!(body(&g), out);
    }
}

#[test]
fn test_loadable_repr_and_html() {
    let t = siso(&[1., 2.], &[1., 3., 4.]).with_name("G").unwrap();
    let r = iosys_repr(&t, Some("eval")).unwrap();
    assert_eq!(
        r,
        "TransferFunction(\narray([1., 2.]),\narray([1., 3., 4.]),\nname='G', outputs=1, inputs=1)"
    );
    let h = t.latex();
    assert!(h.contains(r"\dfrac{s + 2}{s^2 + 3 s + 4}"));
}

#[test]
fn test_slice_and_append() {
    let t = TransferFunction::new(
        vec![vec![vec![1.], vec![2.]], vec![vec![3.], vec![4.]]],
        vec![
            vec![vec![1., 1.], vec![1., 2.]],
            vec![vec![1., 3.], vec![1., 4.]],
        ],
    )
    .unwrap();
    let s = t.subsystem(&[1], &[0]).unwrap();
    assert_eq!(s.num[0][0], vec![3.]);
    let a = t.append(&siso(&[1.], &[1., 5.])).unwrap();
    assert_eq!(a.shape(), (3, 3));
    assert_eq!(a.num[2][2], vec![1.]);
    assert_eq!(a.num[0][2], vec![0.]);
}

#[test]
fn test_tf_factories() {
    let t = tf(
        vec![vec![vec![1.0], vec![1.0, 1.0]]],
        vec![vec![vec![1.0, 2.0]]],
        &IoOptions::default(),
    );
    // single denominator broadcast only for exactly one coefficient: here it is a real shape error
    assert!(t.is_err());
    let t = tf(
        vec![vec![vec![1.0, 1.0], vec![2.0]]],
        vec![vec![vec![3.0]]],
        &IoOptions::default(),
    )
    .unwrap();
    assert_eq!(t.den[0][1], vec![3.0]);
    let (n, d) = tfdata(&System::Tf(siso(&[1.], &[1., 1.]))).unwrap();
    assert_eq!((n[0][0].clone(), d[0][0].clone()), (vec![1.], vec![1., 1.]));
    let ss_ = StateSpace::new(
        control_rs::linalg::mat(&[&[-1.0]]).unwrap(),
        control_rs::linalg::mat(&[&[1.0]]).unwrap(),
        control_rs::linalg::mat(&[&[1.0]]).unwrap(),
        control_rs::linalg::mat(&[&[0.0]]).unwrap(),
    )
    .unwrap()
    .with_name("P")
    .unwrap();
    assert_eq!(
        ss2tf(&ss_, &IoOptions::default()).unwrap().name(),
        "P$converted"
    );
    assert!(
        tf_from(
            &System::Frd(FrequencyResponseData::siso(vec![c64::new(1., 0.)], vec![1.0]).unwrap()),
            &IoOptions::default()
        )
        .is_err()
    );
}
