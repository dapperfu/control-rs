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

// ---- W2 port: remaining xferfcn_test.py::TestXferFcn methods ----

type P3 = Vec<Vec<Vec<f64>>>;

fn p3(v: &[&[&[f64]]]) -> P3 {
    v.iter()
        .map(|r| r.iter().map(|p| p.to_vec()).collect())
        .collect()
}

fn mimo(n: &[&[&[f64]]], d: &[&[&[f64]]]) -> TransferFunction {
    TransferFunction::new(p3(n), p3(d)).unwrap()
}

fn assert_coeffs(t: &TransferFunction, num: &P3, den: &P3, what: &str) {
    for i in 0..num.len() {
        for j in 0..num[i].len() {
            assert_vec_close(&t.num[i][j], &num[i][j], RTOL, ATOL, what);
            assert_vec_close(&t.den[i][j], &den[i][j], RTOL, ATOL, what);
        }
    }
}

const NUM1: &[&[&[f64]]] = &[
    &[&[1., 2.], &[0., 3.], &[2., -1.]],
    &[&[1.], &[4., 0.], &[1., -4., 3.]],
];
const DEN1: &[&[&[f64]]] = &[
    &[&[-3., 2., 4.], &[1., 0., 0.], &[2., -1.]],
    &[&[3., 0., 0.], &[2., -1., -1.], &[1.]],
];
const NUM2: &[&[&[f64]]] = &[
    &[&[0., 0., -1.], &[2.], &[-1., -1.]],
    &[&[1., 2.], &[-1., -2.], &[4.]],
];
const DEN2: &[&[&[f64]]] = &[
    &[&[-1.], &[1., 2., 3.], &[-1., -1.]],
    &[&[-4., -3., 2.], &[0., 1.], &[1., 0.]],
];

fn sys_a() -> TransferFunction {
    siso(&[1., 3., 5.], &[1., 6., 2., -1.])
}
fn sys_b() -> TransferFunction {
    siso(&[-1., 3.], &[1., 0., -1.])
}

#[test]
fn test_reverse_sign() {
    // test_reverse_sign_scalar / _siso / _mimo
    let t = siso(&[2.], &[-3.]).neg().unwrap();
    assert_eq!((t.num[0][0].clone(), t.den[0][0].clone()), (vec![-2.], vec![-3.]));
    let t = sys_a().neg().unwrap();
    assert_eq!(t.num[0][0], vec![-1., -3., -5.]);
    assert_eq!(t.den[0][0], vec![1., 6., 2., -1.]);
    let t = mimo(NUM1, DEN1).neg().unwrap();
    let n3 = p3(&[
        &[&[-1., -2.], &[-3.], &[-2., 1.]],
        &[&[-1.], &[-4., 0.], &[-1., 4., -3.]],
    ]);
    assert_coeffs(&t, &n3, &mimo(NUM1, DEN1).den, "neg mimo");
}

#[test]
fn test_add_sub_scalar_siso_mimo() {
    // test_add_scalar / test_subtract_scalar
    let (a, b) = (siso(&[1.], &[1.]), siso(&[2.], &[1.]));
    assert_eq!((&a + &b).unwrap().num[0][0], vec![3.]);
    assert_eq!((&a - &b).unwrap().num[0][0], vec![-1.]);
    // test_add_siso / test_subtract_siso
    let den = vec![1., 6., 1., -7., -2., 1.];
    let r = (&sys_a() + &sys_b()).unwrap();
    assert_vec_close(&r.num[0][0], &[20., 4., -8.], RTOL, ATOL, "add");
    assert_vec_close(&r.den[0][0], &den, RTOL, ATOL, "add den");
    let r = (&sys_a() - &sys_b()).unwrap();
    assert_vec_close(&r.num[0][0], &[2., 6., -12., -10., -2.], RTOL, ATOL, "sub");
    assert_vec_close(&r.den[0][0], &den, RTOL, ATOL, "sub den");
    let r = (&sys_b() - &sys_a()).unwrap();
    assert_vec_close(&r.num[0][0], &[-2., -6., 12., 10., 2.], RTOL, ATOL, "rsub");
    // test_add_mimo
    let r = (&mimo(NUM1, DEN1) + &mimo(NUM2, DEN2)).unwrap();
    let n3 = p3(&[
        &[&[3., -3., -6.], &[5., 6., 9.], &[-4., -2., 2.]],
        &[&[3., 2., -3., 2.], &[-2., -3., 7., 2.], &[1., -4., 3., 4.]],
    ]);
    let d3 = p3(&[
        &[&[3., -2., -4.], &[1., 2., 3., 0., 0.], &[-2., -1., 1.]],
        &[&[-12., -9., 6., 0., 0.], &[2., -1., -1.], &[1., 0.]],
    ]);
    assert_coeffs(&r, &n3, &d3, "add mimo");
    // test_subtract_mimo
    let r = (&mimo(NUM1, DEN1) - &mimo(NUM2, DEN2)).unwrap();
    let n3 = p3(&[
        &[&[-3., 1., 2.], &[1., 6., 9.], &[0.]],
        &[&[-3., -10., -3., 2.], &[2., 3., 1., -2.], &[1., -4., 3., -4.]],
    ]);
    let d3 = p3(&[
        &[&[3., -2., -4.], &[1., 2., 3., 0., 0.], &[1.]],
        &[&[-12., -9., 6., 0., 0.], &[2., -1., -1.], &[1., 0.]],
    ]);
    assert_coeffs(&r, &n3, &d3, "sub mimo");
}

#[test]
fn test_multiply_divide() {
    // test_multiply_scalar / test_divide_scalar
    let r = (&siso(&[2.], &[1.]) * &siso(&[1.], &[4.])).unwrap();
    assert_eq!((r.num[0][0].clone(), r.den[0][0].clone()), (vec![2.], vec![4.]));
    let r = (&siso(&[3.], &[-4.]) / &siso(&[5.], &[2.])).unwrap();
    assert_eq!((r.num[0][0].clone(), r.den[0][0].clone()), (vec![6.], vec![-20.]));
    // test_multiply_siso
    for r in [&sys_a() * &sys_b(), &sys_b() * &sys_a()] {
        let r = r.unwrap();
        assert_vec_close(&r.num[0][0], &[-1., 0., 4., 15.], RTOL, ATOL, "mul");
        assert_vec_close(&r.den[0][0], &[1., 6., 1., -7., -2., 1.], RTOL, ATOL, "mul");
    }
    // test_divide_siso
    let r = (&sys_a() / &sys_b()).unwrap();
    assert_vec_close(&r.num[0][0], &[1., 3., 4., -3., -5.], RTOL, ATOL, "div");
    assert_vec_close(&r.den[0][0], &[-1., -3., 16., 7., -3.], RTOL, ATOL, "div");
    let r2 = (&sys_b() / &sys_a()).unwrap();
    assert_eq!((r2.num, r2.den), (r.den, r.num));
    // test_multiply_mimo
    let n2: &[&[&[f64]]] = &[&[&[0., 1., 2.]], &[&[1., -5.]], &[&[-2., 1., 4.]]];
    let d2: &[&[&[f64]]] = &[&[&[1., 0., 0., 0.]], &[&[-2., 1., 3.]], &[&[4., -1., -1., 0.]]];
    let r = (&mimo(NUM1, DEN1) * &mimo(n2, d2)).unwrap();
    let n3 = p3(&[
        &[&[-24., 52., -14., 245., -490., -115., 467., -95., -56., 12., 0., 0., 0.]],
        &[&[24., -132., 138., 345., -768., -106., 510., 41., -79., -69., -23., 17., 6., 0.]],
    ]);
    let d3 = p3(&[
        &[&[48., -92., -84., 183., 44., -97., -2., 12., 0., 0., 0., 0., 0., 0.]],
        &[&[-48., 60., 84., -81., -45., 21., 9., 0., 0., 0., 0., 0., 0.]],
    ]);
    assert_coeffs(&r, &n3, &d3, "mul mimo");
}

#[test]
fn test_div() {
    let s1 = TransferFunction::new(vec![vec![vec![1., 3., 5.]]], vec![vec![vec![1., 6., 2., -1.]]])
        .unwrap()
        .with_dt(Timebase::Unspecified);
    let s2 = TransferFunction::siso(vec![-1., 3.], vec![1., 0., -1.], Timebase::DiscreteUnspecified)
        .unwrap();
    assert_eq!((&s1 / &s2).unwrap().dt(), Timebase::DiscreteUnspecified);
    let s2 = s2.with_dt(Timebase::Discrete(0.5));
    assert_eq!((&s1 / &s2).unwrap().dt(), Timebase::Discrete(0.5));
    let s1 = s1.with_dt(Timebase::Discrete(0.1));
    assert!(matches!(&s1 / &s2, Err(Error::Value(_))));
}

#[test]
fn test_isstatic() {
    let t = |n: P3, d: P3| TransferFunction::new(n, d).unwrap().isstatic();
    let one = |x: f64| vec![vec![vec![x]]];
    assert!(t(one(1.1), one(1.2)));
    let nsm = p3(&[&[&[1.1], &[1.2]], &[&[1.2], &[0.8]]]);
    let dsm = p3(&[&[&[1.9], &[1.2]], &[&[1.2], &[0.8]]]);
    let ndm = p3(&[&[&[1.1, 0.9], &[1.2]], &[&[1.2], &[0.8]]]);
    let ddm = p3(&[&[&[1.1, 0.7], &[0.2]], &[&[1.2], &[0.8]]]);
    assert!(t(nsm.clone(), dsm.clone()));
    assert!(!t(one(1.1), vec![vec![vec![2., 1.]]]));
    assert!(!t(vec![vec![vec![1., 1.]]], vec![vec![vec![2., 1.]]]));
    assert!(!t(vec![vec![vec![1., 1.]]], one(1.2)));
    assert!(!t(nsm, ddm));
    assert!(!t(ndm, dsm));
}

#[test]
fn test_call_siso() {
    // python atol=1e-3 (reference values are rounded); dt in {None, 0, 1e-3}
    for (omega, resp) in [(1.0, c64::new(-0.5, -0.5)), (32.0, c64::new(0.002819593, -0.03062847))] {
        let sys = sys_a();
        let v = evalfr(&sys, c64::new(0., omega)).unwrap()[(0, 0)];
        assert!((v - resp).norm() < 1e-3);
        let sd = sys.sample(1e-3, SampleMethod::Zoh, None, None, true).unwrap();
        let z = (c64::new(0., omega * 1e-3)).exp();
        let v = evalfr(&sd, z).unwrap()[(0, 0)];
        assert!((v - resp).norm() < 1e-3);
    }
}

#[test]
fn test_call_dtime() {
    let sys = TransferFunction::siso(vec![1., 3., 5.], vec![1., 6., 2., -1.], Timebase::Discrete(0.1))
        .unwrap();
    let v = evalfr(&sys, c64::new(0., 1.)).unwrap()[(0, 0)];
    assert!((v - c64::new(-0.5, -0.5)).norm() < 1e-6);
}

#[test]
fn test_call_mimo() {
    let r = evalfr(&mimo(NUM1, DEN1), c64::new(0., 2.)).unwrap();
    let resp = [
        [c64::new(0.147058823529412, 0.0882352941176471), c64::new(-0.75, 0.), c64::new(1., 0.)],
        [
            c64::new(-0.083333333333333, 0.),
            c64::new(-0.188235294117647, -0.847058823529412),
            c64::new(-1., -8.),
        ],
    ];
    for i in 0..2 {
        for j in 0..3 {
            assert!((r[(i, j)] - resp[i][j]).norm() < 1e-6);
        }
    }
}

#[test]
fn test_frequency_response_siso_mimo() {
    let w = [0.1, 1., 10.];
    let fr = sys_a().frequency_response(&w).unwrap();
    // reference values given to ~1e-14 in python
    assert_vec_close(
        &fr.magnitude()[0][0],
        &[4.63507337473906, 0.707106781186548, 0.0866592803995351],
        1e-12,
        1e-12,
        "mag",
    );
    assert_vec_close(
        &fr.phase()[0][0],
        &[-2.89596891081488, -2.35619449019234, -1.32655885133871],
        1e-12,
        1e-12,
        "phase",
    );
    assert_eq!(fr.omega, w.to_vec());
    // test_freqresp_mimo: reference values rounded to 1e-6 (assert_array_almost_equal)
    let fr = mimo(NUM1, DEN1).frequency_response(&w).unwrap();
    let pi = std::f64::consts::PI;
    let mag = [
        [[0.49628709, 0.30714755, 0.03347381], [300., 3., 0.03], [1., 1., 1.]],
        [
            [33.333333, 0.33333333, 0.00333333],
            [0.39028569, 1.26491106, 0.19875914],
            [3.01663720, 4.47213595, 104.92378186],
        ],
    ];
    let ph = [
        [[3.7128711e-4, 0.18534794, 1.30770596], [-pi, -pi, -pi], [0., 0., 0.]],
        [
            [-pi, -pi, -pi],
            [-1.66852323, -1.89254688, -1.62050658],
            [-0.13298964, -1.10714871, -2.75046720],
        ],
    ];
    let (m, p) = (fr.magnitude(), fr.phase());
    for i in 0..2 {
        for j in 0..3 {
            assert_vec_close(&m[i][j], &mag[i][j], 0.0, 1e-6, "mimo mag");
            assert_vec_close(&p[i][j], &ph[i][j], 0.0, 1e-6, "mimo phase");
        }
    }
}

#[test]
fn test_pole_mimo_nonproper_and_double_cancelling() {
    let sys2 = mimo(
        &[&[&[1., 2., 3., 4.], &[1.]], &[&[1.], &[1.]]],
        &[&[&[1., 2.], &[1., 3.]], &[&[1., 4., 4.], &[1., 9., 14.]]],
    );
    let p: Vec<f64> = sys2.poles().unwrap().iter().map(|z| z.re).collect();
    assert_vec_close(&p, &[-2., -2., -7., -3., -2.], 1e-6, 1e-6, "poles");
    let p = siso(&[1., 1.], &[1., 2., 1.]).poles().unwrap();
    for z in p {
        assert!((z - c64::new(-1., 0.)).norm() < 1e-6);
    }
}

#[test]
fn test_feedback_siso() {
    let s1 = siso(&[-1., 4.], &[1., 3., 5.]);
    let s2 = siso(&[2., 3., 0.], &[1., -3., 4., 0.]);
    let r = s1.feedback(&s2, -1.0).unwrap();
    assert_vec_close(&r.num[0][0], &[-1., 7., -16., 16., 0.], RTOL, ATOL, "fb");
    assert_vec_close(&r.den[0][0], &[1., 0., -2., 2., 32., 0.], RTOL, ATOL, "fb");
    let r = s1.feedback(&s2, 1.0).unwrap();
    assert_vec_close(&r.num[0][0], &[-1., 7., -16., 16., 0.], RTOL, ATOL, "fb+");
    assert_vec_close(&r.den[0][0], &[1., 0., 2., -8., 8., 0.], RTOL, ATOL, "fb+");
}

#[test]
fn test_append() {
    let tf1 = mimo(&[&[&[1.], &[1.]]], &[&[&[10., 1.], &[20., 1.]]]);
    let tf2 = mimo(&[&[&[2.], &[2.]]], &[&[&[10., 1.], &[1., 1.]]]);
    let tf3 = siso(&[100.], &[100., 1.]);
    let e1 = mimo(
        &[&[&[1.], &[1.], &[0.], &[0.]], &[&[0.], &[0.], &[2.], &[2.]]],
        &[&[&[10., 1.], &[20., 1.], &[1.], &[1.]], &[&[1.], &[1.], &[10., 1.], &[1., 1.]]],
    );
    let a1 = tf1.append(&tf2).unwrap();
    assert_coeffs(&a1, &e1.num, &e1.den, "append1");
    let a2 = a1.append(&tf3).unwrap();
    assert_eq!(a2.shape(), (3, 5));
    assert_eq!(a2.num[2][4], vec![100.]);
    assert_eq!(a2.den[2][4], vec![100., 1.]);
    assert_eq!(a2.num[2][0], vec![0.]);
}

#[test]
fn test_convert_to_transfer_function() {
    use control_rs::linalg::mat;
    let sys = StateSpace::new(
        mat(&[&[1., -2.], &[-3., 4.]]).unwrap(),
        mat(&[&[6., 5.], &[4., 3.]]).unwrap(),
        mat(&[&[1., -2.], &[3., -4.], &[5., -6.]]).unwrap(),
        mat(&[&[1., 0.], &[0., 1.], &[1., 0.]]).unwrap(),
    )
    .unwrap();
    let t = TransferFunction::from_ss(&sys).unwrap();
    let num: [[&[f64]; 2]; 3] = [
        [&[1., -7., 10.], &[-1., 10.]],
        [&[2., -8.], &[1., -2., -8.]],
        [&[1., 1., -30.], &[7., -22.]],
    ];
    for i in 0..3 {
        for j in 0..2 {
            // eigenvalue based conversion: 1e-9
            assert_vec_close(&strip(&t.num[i][j], 1e-10), num[i][j], 1e-9, 1e-9, "num");
            assert_vec_close(&t.den[i][j], &[1., -5., -2.], 1e-9, 1e-9, "den");
        }
    }
}

#[test]
fn test_minreal_1_2_3_4() {
    let s = TransferFunction::s();
    let sp = |k: f64| s.add_scalar(k).unwrap();
    let s2 = s.mul(&s).unwrap();
    let q = s2.add(&s).unwrap().add_scalar(1.0).unwrap();
    let h = sp(1.0).mul(&sp(2.00000000001)).unwrap();
    let h = TransferFunction::div(&TransferFunction::div(&h, &sp(2.0)).unwrap(), &q).unwrap();
    let hm = h.minreal(None).unwrap();
    assert_vec_close(&hm.num[0][0], &[1., 1.], 0.0, 1e-6, "minreal");
    assert_vec_close(&hm.den[0][0], &[1., 1., 1.], 0.0, 1e-6, "minreal");
    assert_eq!(hm.dt(), Timebase::Continuous);
    // test_minreal_2
    let g = TransferFunction::div(
        &siso(&[6205.], &[1.]),
        &s.mul(&s2.add(&(&s * 13.0).unwrap()).unwrap().add_scalar(1281.0).unwrap())
            .unwrap(),
    )
    .unwrap();
    let heq = g.feedback_scalar(1.0, -1.0).unwrap();
    let h2 = TransferFunction::div(&heq, &TransferFunction::div(&siso(&[1.], &[1.]), &sp(5.0)).unwrap())
        .unwrap()
        .minreal(None)
        .unwrap();
    assert_vec_close(&h2.num[0][0], &[6205.], 0.0, 1e-6, "minreal2");
    assert_vec_close(&h2.den[0][0], &[1., 8., 1241.], 0.0, 1e-6, "minreal2");
    // test_minreal_3
    let g = siso(&[1., 1.], &[1., 1.]).minreal(None).unwrap();
    assert_vec_close(&g.num[0][0], &[1.], 0.0, 1e-6, "minreal3");
    assert_vec_close(&g.den[0][0], &[1.], 0.0, 1e-6, "minreal3");
    // test_minreal_4
    let t = Timebase::Discrete(0.01);
    let z = TransferFunction::siso(vec![1., 0.], vec![1.], t).unwrap();
    let h = z
        .add_scalar(-1.00000000001)
        .unwrap()
        .mul(&z.add_scalar(1.0000000001).unwrap())
        .unwrap();
    let h = TransferFunction::div(&h, &z.mul(&z).unwrap().add_scalar(-1.0).unwrap()).unwrap();
    let hm = h.minreal(None).unwrap();
    assert_vec_close(&hm.num[0][0], &[1.], 1e-7, 0.0, "minreal4");
    assert_eq!(hm.dt(), t);
}

#[test]
fn test_dcgain_cont_discr() {
    let dc = |t: TransferFunction| t.dcgain().unwrap();
    assert_close(dc(siso(&[6.], &[3.]))[(0, 0)], 2.0, RTOL, ATOL, "dc");
    assert_close(dc(siso(&[6.], &[1., 3.]))[(0, 0)], 2.0, RTOL, ATOL, "dc");
    assert_eq!(dc(siso(&[6.], &[1., 0.]))[(0, 0)], f64::INFINITY);
    let s4 = mimo(
        &[&[&[15.], &[21.], &[33.]], &[&[10.], &[14.], &[22.]]],
        &[&[&[1., 3.], &[2., 3.], &[3., 3.]], &[&[1., 5.], &[2., 7.], &[3., 11.]]],
    );
    let g = dc(s4);
    let ex = [[5., 7., 11.], [2., 2., 2.]];
    for i in 0..2 {
        for j in 0..3 {
            assert_close(g[(i, j)], ex[i][j], RTOL, ATOL, "dc mimo");
        }
    }
    let d = |n: &[f64], de: &[f64]| {
        TransferFunction::siso(n.to_vec(), de.to_vec(), Timebase::DiscreteUnspecified).unwrap()
    };
    assert_close(dc(d(&[6.], &[3.]))[(0, 0)], 2.0, RTOL, ATOL, "dc d");
    assert_eq!(dc(d(&[1.], &[1., -1.]))[(0, 0)], f64::INFINITY);
    assert_close(dc(d(&[1., -1.], &[1.]))[(0, 0)], 0.0, RTOL, ATOL, "summer");
}

#[test]
fn test_ss2tf() {
    use control_rs::linalg::mat;
    let t = control_rs::xferfcn::ss2tf_abcd(
        mat(&[&[-4., -1.], &[-1., -4.]]).unwrap(),
        mat(&[&[1.], &[3.]]).unwrap(),
        mat(&[&[3., 1.]]).unwrap(),
        mat(&[&[0.]]).unwrap(),
        &IoOptions::default(),
    )
    .unwrap();
    assert_vec_close(&strip(&t.num[0][0], 1e-10), &[6., 14.], 1e-9, 1e-9, "ss2tf");
    assert_vec_close(&t.den[0][0], &[1., 8., 15.], 1e-9, 1e-9, "ss2tf");
}

#[test]
fn test_class_constants_s_z() {
    let s = TransferFunction::s();
    let g = TransferFunction::div(
        &s.add_scalar(1.0).unwrap(),
        &s.mul(&s).unwrap().add(&(&s * 2.0).unwrap()).unwrap().add_scalar(1.0).unwrap(),
    )
    .unwrap();
    assert_vec_close(&g.num[0][0], &[1., 1.], RTOL, ATOL, "s");
    assert_vec_close(&g.den[0][0], &[1., 2., 1.], RTOL, ATOL, "s");
    assert_eq!(g.dt(), Timebase::Continuous);
    let z = TransferFunction::z();
    let g = TransferFunction::div(
        &z.add_scalar(1.0).unwrap(),
        &z.mul(&z).unwrap().add(&(&z * 2.0).unwrap()).unwrap().add_scalar(1.0).unwrap(),
    )
    .unwrap();
    assert_vec_close(&g.den[0][0], &[1., 2., 1.], RTOL, ATOL, "z");
    assert_eq!(g.dt(), Timebase::DiscreteUnspecified);
}
