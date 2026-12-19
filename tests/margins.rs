//! Port of control/tests/margin_test.py plus golden fixtures (tests/fixtures/margins.json).

mod common;
use common::*;
use control_rs::linalg::{logspace, mat};
use control_rs::margins::*;
use control_rs::{Error, IoOptions, Lti, StateSpace, System, TransferFunction, tf_siso};

fn tf(n: &[f64], d: &[f64]) -> TransferFunction {
    tf_siso(n, d, &IoOptions::default()).unwrap()
}

fn sys_of(v: &serde_json::Value) -> System {
    fx_tf(v).into()
}

/// Reference systems of margin_test.py `tsys` with python reference margins
/// (gm, pm, sm, wpc, wgc, wms), tolerance 1.5e-3 as in python.
fn tsys() -> Vec<(System, [f64; 6])> {
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    let s = TransferFunction::s();
    let a = tf(&[8.75 * 4.0, 8.75 * 0.4, 8.75], &[1.0]);
    let b = tf(&[1.0], &[100.0, 1.0])
        .mul(&tf(&[1.0], &[1.0, 0.22, 1.0]))
        .unwrap()
        .mul(&tf(&[1.0], &[0.01, 0.008, 1.0]))
        .unwrap();
    let big = a.mul(&b).unwrap();
    let _ = s;
    vec![
        (tf(&[1.0, 2.0], &[1.0, 2.0, 3.0]).into(), [inf, inf, inf, nan, nan, nan]),
        (tf(&[1.0], &[1.0, 2.0, 3.0, 4.0]).into(), [2.0, inf, 0.4170, 1.7321, nan, 1.6620]),
        (
            StateSpace::new(
                mat(&[&[1.0, 4.0], &[3.0, 2.0]]).unwrap(),
                mat(&[&[1.0], &[-4.0]]).unwrap(),
                mat(&[&[1.0, 0.0]]).unwrap(),
                mat(&[&[0.0]]).unwrap(),
            )
            .unwrap()
            .into(),
            [inf, 147.0743, inf, nan, 2.5483, nan],
        ),
        (big.into(), [2.2716, 97.5941, 0.5591, 10.0053, 0.0850, 9.9918]),
        (tf(&[1.0], &[1.0, 1.0]).into(), [inf, inf, inf, nan, nan, nan]),
        (tf(&[3.0, 30.0], &[1.0, 2.0]).into(), [inf, inf, inf, nan, nan, nan]),
        (
            tf(&[-0.01, 0.1], &[1.0, 3.0, 2.0]).into(),
            [300.0, inf, 0.9917, 5.6569, nan, 2.3171],
        ),
    ]
}

fn as_arr(m: &Margins) -> [f64; 6] {
    [m.gm, m.pm, m.sm, m.wpc, m.wgc, m.wms]
}

#[test]
fn test_stability_margins() {
    for (sys, r) in tsys() {
        let m = stability_margins(&sys, &StabilityMarginsOptions::default()).unwrap();
        for k in 0..6 {
            assert_close(as_arr(&m)[k], r[k], 0.0, 1.5e-3, "stability_margins");
        }
    }
}

#[test]
fn test_margin_sys() {
    for (sys, r) in tsys() {
        let (gm, pm, wg, wp) = margin(&sys).unwrap();
        for (a, b) in [gm, pm, wg, wp].iter().zip([r[0], r[1], r[3], r[4]]) {
            assert_close(*a, b, 0.0, 1.5e-3, "margin");
        }
    }
}

#[test]
fn test_margin_3input() {
    let omega = logspace(-2.0, 2.0, 2000);
    for (sys, r) in tsys() {
        let fr = sys.frequency_response(&omega).unwrap();
        let mag = fr.magnitude()[0][0].clone();
        let ph: Vec<f64> = fr.phase()[0][0].iter().map(|p| p.to_degrees()).collect();
        let (gm, pm, wg, wp) = margin(MarginData::MagPhase { mag, phase: ph, omega: omega.clone() }).unwrap();
        for (a, b) in [gm, pm, wg, wp].iter().zip([r[0], r[1], r[3], r[4]]) {
            assert_close(*a, b, 0.0, 1.5e-3, "margin 3 input");
        }
    }
}

#[test]
fn test_phase_crossover_frequencies() {
    let cases: Vec<(TransferFunction, Vec<f64>, Vec<f64>)> = vec![
        (tf(&[1.0], &[1.0, 2.0, 3.0, 4.0]), vec![1.7325, 0.0], vec![-0.5, 0.25]),
        (tf(&[1.0], &[1.0, 1.0]), vec![0.0], vec![1.0]),
        (tf(&[2.0], &[1.0, 3.0, 3.0, 1.0]), vec![1.732, 0.0], vec![-0.25, 2.0]),
        (
            tf(&[3e-4, 11e-4, 3e-4], &[1.0, -2.7145, 2.4562, -0.7408])
                .with_dt(control_rs::Timebase::from_f64(0.1).unwrap()),
            vec![1.6235, 0.0],
            vec![-0.28598, 1.88889],
        ),
        (tf(&[200.0], &[1.0, 21.0, 20.0, 0.0]), vec![4.47213595, 0.0], vec![-0.47619048, f64::INFINITY]),
    ];
    for (t, w, g) in cases {
        let (om, gn) = phase_crossover_frequencies(&t.into()).unwrap();
        assert_vec_close(&om, &w, 0.0, 1.5e-3, "omega");
        assert_vec_close(&gn, &g, 0.0, 1.5e-3, "gain");
    }
}

#[test]
fn test_phase_crossover_frequencies_mimo() {
    let t = TransferFunction::new(
        vec![vec![vec![1.0], vec![2.0]], vec![vec![3.0], vec![4.0]]],
        vec![
            vec![vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 1.0]],
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        ],
    )
    .unwrap();
    assert!(matches!(
        phase_crossover_frequencies(&t.into()),
        Err(Error::MimoNotImplemented(_))
    ));
}

#[test]
fn test_mag_phase_omega() {
    let sys: System = tf(&[15.0], &[1.0, 6.0, 11.0, 6.0]).into();
    let a = stability_margins(&sys, &Default::default()).unwrap();
    let omega = logspace(-2.0, 2.0, 1000);
    let fr = sys.frequency_response(&omega).unwrap();
    let ph: Vec<f64> = fr.phase()[0][0].iter().map(|p| p.to_degrees()).collect();
    let b = stability_margins(
        MarginData::MagPhase { mag: fr.magnitude()[0][0].clone(), phase: ph, omega },
        &Default::default(),
    )
    .unwrap();
    for (x, y) in [(a.gm, b.gm), (a.pm, b.pm), (a.wpc, b.wpc), (a.wgc, b.wgc)] {
        assert_close(x, y, 0.0, 1.5e-3, "mag/phase/omega");
    }
}

#[test]
fn test_siso_disk_margin() {
    let omega = logspace(-1.0, 2.0, 1001);
    let l: System = tf(&[25.0], &[1.0, 10.0, 10.0, 10.0]).into();
    let (dm, dgm, dpm) = disk_margins(&l, &omega, 0.0).unwrap();
    assert_close(dm, 0.46, 0.0, 0.1, "DM");
    assert_close(dgm, 4.05, 0.0, 0.1, "DGM");
    assert_close(dpm, 25.8, 0.0, 0.1, "DPM");
    let sm = stability_margins(&l, &Default::default()).unwrap().sm;
    let (dm1, _, _) = disk_margins(&l, &omega, 1.0).unwrap();
    assert_close(dm1, sm, 0.0, 0.01, "DM skew 1 = SM");
    let all = disk_margins_all(&l, &omega, 0.0).unwrap();
    let k = (0..omega.len())
        .min_by(|&a, &b| all.dm[a].partial_cmp(&all.dm[b]).unwrap())
        .unwrap();
    assert_close(omega[k], 1.94, 0.0, 0.01, "peak");
}

#[test]
fn test_mimo_disk_margin() {
    // python marks this test slycot; RLICOT's AB13MD provides the bound here.
    let omega = logspace(-1.0, 3.0, 1001);
    let p = StateSpace::new(
        mat(&[&[0.0, 10.0], &[-10.0, 0.0]]).unwrap(),
        control_rs::linalg::eye(2),
        mat(&[&[1.0, 10.0], &[-10.0, 1.0]]).unwrap(),
        mat(&[&[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap();
    let k = StateSpace::static_gain(mat(&[&[1.0, -2.0], &[0.0, 1.0]]).unwrap(), None).unwrap();
    for l in [p.mul(&k).unwrap(), k.mul(&p).unwrap()] {
        let (dm, dgm, dpm) = disk_margins(&l.into(), &omega, 0.0).unwrap();
        assert_close(dm, 0.3754, 0.0, 0.1, "DM");
        assert_close(dgm, 3.3, 0.0, 0.1, "DGM");
        assert_close(dpm, 21.26, 0.0, 0.1, "DPM");
    }
}

#[test]
fn fixture_margins() {
    let fx = fixture("margins");
    for name in ["margin_discrete", "margin_lightly_damped", "margin_loop3", "margin_type0"] {
        let (i, e) = case(&fx, name);
        let (gm, pm, wpc, wgc) = margin(sys_of(&i["sys"])).unwrap();
        assert_close(gm, num(&e["gm"]), 1e-7, 1e-9, name);
        assert_close(pm, num(&e["pm"]), 1e-7, 1e-9, name);
        assert_close(wpc, num(&e["wpc"]), 1e-7, 1e-9, name);
        assert_close(wgc, num(&e["wgc"]), 1e-7, 1e-9, name);
    }
    for name in [
        "stability_margins_discrete",
        "stability_margins_lightly_damped",
        "stability_margins_loop3",
        "stability_margins_type0",
    ] {
        let (i, e) = case(&fx, name);
        let m = stability_margins(sys_of(&i["sys"]), &Default::default()).unwrap();
        assert_close(m.gm, num(&e["gm"]), 1e-7, 1e-9, name);
        assert_close(m.pm, num(&e["pm"]), 1e-7, 1e-9, name);
        // sm/wms come from a numerical minimisation (scipy L-BFGS-B or
        // polynomial roots); loop3 has sm ~ 0 so an absolute bound is used.
        assert_close(m.sm, num(&e["sm"]), 1e-6, 1e-7, name);
        assert_close(m.wms, num(&e["wms"]), 1e-4, 1e-7, name);
    }
    let (i, e) = case(&fx, "phase_crossover_frequencies_loop3");
    let (w, g) = phase_crossover_frequencies(&sys_of(&i["sys"])).unwrap();
    assert_vec_close(&w, &vec_f(&e["omega"]), 1e-9, 1e-12, "pcf omega");
    assert_vec_close(&g, &vec_f(&e["gain"]), 1e-9, 1e-12, "pcf gain");
    for skew in ["-1.0", "0.0", "1.0"] {
        let (i, e) = case(&fx, &format!("disk_margins_skew{skew}"));
        let (dm, dgm, dpm) =
            disk_margins(&sys_of(&i["sys"]), &vec_f(&i["omega"]), num(&i["skew"])).unwrap();
        assert_close(dm, num(&e["dm"]), RTOL, ATOL, "dm");
        assert_close(dgm, num(&e["dgm"]), RTOL, ATOL, "dgm");
        assert_close(dpm, num(&e["dpm"]), RTOL, ATOL, "dpm");
    }
}

// ---- further margin_test.py ports ----

/// `returnall=True` references of `tsys` (python fixture), same order as [`tsys`].
fn tsys_all() -> Vec<[Vec<f64>; 6]> {
    let e = Vec::new;
    vec![
        [e(), e(), e(), e(), e(), e()],
        [vec![2.0], e(), vec![1.25, 0.4170], vec![1.7321], e(), vec![0.1690, 1.6620]],
        [e(), vec![147.0743], e(), e(), vec![2.5483], e()],
        [
            vec![2.2716],
            vec![97.5941, -157.7844, 134.7359],
            vec![1.0381, 0.5591],
            vec![10.0053],
            vec![0.0850, 0.9373, 1.0919],
            vec![0.4064, 9.9918],
        ],
        [e(), e(), e(), e(), e(), e()],
        [e(), e(), e(), e(), e(), e()],
        [vec![300.0], e(), vec![0.9917], vec![5.6569], e(), vec![2.3171]],
    ]
}

fn all_arr(m: &AllMargins) -> [Vec<f64>; 6] {
    [m.gm.clone(), m.pm.clone(), m.sm.clone(), m.wpc.clone(), m.wgc.clone(), m.wms.clone()]
}

#[test]
fn test_stability_margins_returnall() {
    for ((sys, _), r) in tsys().into_iter().zip(tsys_all()) {
        let m = stability_margins_all(&sys, &Default::default()).unwrap();
        for (a, b) in all_arr(&m).iter().zip(&r) {
            assert_vec_close(a, b, 0.0, 1.5e-2, "returnall");
        }
    }
}

#[test]
fn test_stability_margins_omega() {
    let omega = logspace(-2.0, 2.0, 2000);
    for (sys, r) in tsys() {
        let f = control_rs::frd_from(&sys, &omega, true, &IoOptions::default()).unwrap();
        let m = stability_margins(System::Frd(f), &Default::default()).unwrap();
        for (a, b) in as_arr(&m).iter().zip(r) {
            assert_close(*a, b, 0.0, 1.5e-3, "frd margins");
        }
    }
}

#[test]
fn test_stability_margins_3input() {
    let omega = logspace(-2.0, 2.0, 2000);
    for (sys, r) in tsys() {
        let fr = sys.frequency_response(&omega).unwrap();
        let ph: Vec<f64> = fr.phase()[0][0].iter().map(|p| p.to_degrees()).collect();
        let d = MarginData::MagPhase { mag: fr.magnitude()[0][0].clone(), phase: ph, omega: omega.clone() };
        let m = stability_margins(d, &Default::default()).unwrap();
        for (a, b) in as_arr(&m).iter().zip(r) {
            assert_close(*a, b, 0.0, 1.5e-3, "3 input");
        }
    }
}

#[test]
fn test_frd() {
    use control_rs::linalg::c64;
    let f = [
        0.005, 0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100, 0.200, 0.300, 0.400, 0.500,
        0.750, 1.000, 1.250, 1.500, 1.750, 2.000, 2.250, 2.500, 2.750, 3.000, 3.250, 3.500, 3.750, 4.000, 4.250,
        4.500, 4.750, 5.000, 6.000, 7.000, 8.000, 9.000, 10.000,
    ];
    let gain = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.5, 0.5, -0.4, -2.3, -4.8, -7.3,
        -9.6, -11.7, -13.6, -15.3, -16.9, -18.3, -19.6, -20.8, -22.0, -23.1, -24.1, -25.0, -25.9, -29.1, -31.9,
        -34.2, -36.2, -38.1,
    ];
    let phase = [
        0., -1., -2., -3., -4., -5., -6., -7., -8., -9., -10., -19., -29., -40., -51., -81., -114., -144., -168.,
        -187., -202., -214., -224., -233., -240., -247., -253., -259., -264., -269., -273., -277., -280., -292.,
        -301., -307., -313., -317.,
    ];
    let resp: Vec<c64> =
        gain.iter().zip(phase).map(|(g, p)| c64::from_polar(10f64.powf(g / 20.0), f64::to_radians(p))).collect();
    let w: Vec<f64> = f.iter().map(|x| x * 2.0 * std::f64::consts::PI).collect();
    let mut fr = control_rs::FrequencyResponseData::siso(resp, w).unwrap();
    fr.set_smooth(true).unwrap();
    // C*G = (1 + 1.9 s)/s^2
    let cg: System = tf(&[1.9, 1.0], &[1.0, 0.0, 0.0]).into();
    let open = fr.mul_sys(&cg).unwrap();
    let m = stability_margins(System::Frd(open), &Default::default()).unwrap();
    assert_close(m.pm, 44.55, 0.0, 0.01, "pm");
}

#[test]
fn test_frd_indexing() {
    use control_rs::linalg::{c64, linspace};
    let mk = |w: &[f64], d: Vec<c64>| System::Frd(control_rs::FrequencyResponseData::siso(d, w.to_vec()).unwrap());
    let w = linspace(0.99, 2.01, 11);
    let d = w.iter().map(|x| c64::from_polar(0.6, (-180.0 * (2.0 * x - 1.0)).to_radians())).collect();
    let m = stability_margins_all(mk(&w, d), &Default::default()).unwrap();
    assert_vec_close(&m.gm, &[1.0 / 0.6, 1.0 / 0.6], 0.0, 0.01, "gm");
    assert_vec_close(&m.wpc, &[1.0, 2.0], 0.0, 0.01, "wg");
    let d = w.iter().map(|x| c64::from_polar(-(2.0 * x - 3.0).powi(4) + 2.0, (-90f64).to_radians())).collect();
    let m = stability_margins_all(mk(&w, d), &Default::default()).unwrap();
    assert_vec_close(&m.pm, &[90.0, 90.0], 0.0, 0.01, "pm");
    assert_vec_close(&m.wgc, &[1.0, 2.0], 0.0, 0.01, "wp");
    let w: Vec<f64> = (0..13).map(|k| 0.9 + 0.1 * k as f64).collect();
    let d = w.iter().map(|x| c64::from_polar(0.6, (-180.0 * (2.0 * x - 1.0)).to_radians())).collect();
    let m = stability_margins_all(mk(&w, d), &Default::default()).unwrap();
    assert_vec_close(&m.sm, &[0.4, 0.4], 0.0, 0.01, "sm");
    assert_vec_close(&m.wms, &[1.0, 2.0], 0.0, 0.01, "ws");
}

fn zpk_sys(z: &[f64], p: &[f64], k: f64) -> TransferFunction {
    use control_rs::linalg::c64;
    let c = |v: &[f64]| v.iter().map(|x| c64::new(*x, 0.0)).collect::<Vec<_>>();
    control_rs::zpk(&c(z), &c(p), k, &IoOptions::default()).unwrap()
}

fn example21() -> TransferFunction {
    zpk_sys(&[-0.02, -0.05, -5.0, -10.0], &[0.0005, -0.0001, -0.01, -0.2, -1.0, -100.0, -100.0], 0.002)
}

#[test]
fn test_zmore_margin() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let cases: Vec<(TransferFunction, f64, f64, [f64; 4])> = vec![
        (zpk_sys(&[0.0], &[-1.0], 1.0), 2.0, 1.5e-3, [inf, -120.0007, nan, 0.5774]),
        (zpk_sys(&[], &[-1.0; 3], 1.0), 0.8, 1.5e-3, [10.0014, inf, 1.7322, nan]),
        (zpk_sys(&[], &[-1.0; 3], 1.0), 2.0, 1e-2, [4.000, 67.6058, 1.7322, 0.7663]),
        (zpk_sys(&[-0.1], &[0.0, -1.0], 1.0), 1.0, 1e-4, [inf, 144.9032, nan, 0.3162]),
        (zpk_sys(&[-0.1], &[0.0, 0.0, -1.0], 1.0), 1.0, 1e-4, [inf, 44.4594, nan, 0.7907]),
        (zpk_sys(&[-0.1, -0.1], &[0.0, 0.0, 0.0, -1.0], 1.0), 1.0, 1.5e-3, [0.0626, 37.1748, 0.1119, 0.7951]),
        (example21(), 1.0, 1e-2, [0.0100, -14.5640, 0.0, 0.0022]),
        (example21(), 1000.0, 1e-2, [0.1793, 22.5215, 0.0243, 0.0630]),
        (example21(), 5000.0, 1.5e-3, [4.5596, 21.2101, 0.4385, 0.1868]),
    ];
    for (sys, k, atol, r) in cases {
        let (gm, pm, wpc, wgc) = margin(System::from(sys.mul_scalar(k).unwrap())).unwrap();
        for (a, b) in [gm, pm, wpc, wgc].iter().zip(r) {
            assert_close(*a, b, 0.0, atol, "zmore margin");
        }
    }
}

#[test]
fn test_zmore_stability_margins() {
    let m = stability_margins_all(System::from(example21()), &Default::default()).unwrap();
    let r: [Vec<f64>; 6] = [
        vec![0.01, 179.2931, 2.2798e+4, 1.5946e+07, 7.2477e+08],
        vec![-14.5640],
        vec![0.2496],
        vec![0.0, 0.0243, 0.4385, 6.8640, 84.9323],
        vec![0.0022],
        vec![0.0022],
    ];
    for (a, b) in all_arr(&m).iter().zip(&r) {
        assert_vec_close(a, b, 1e-3, 1e-3, "zmore all");
    }
}

#[test]
fn test_stability_margins_discrete() {
    let pi = std::f64::consts::PI;
    type Case = (Vec<f64>, Vec<f64>, f64, [f64; 6], f64);
    let cases: Vec<Case> = vec![
        (vec![2.0], vec![1.0, 3.0, 2.0, 0.0], 1e-2, [2.955761, 32.398492, 0.429535, 1.403725, 0.749367, 0.923898], 1e-5),
        (vec![2.0], vec![1.0, 3.0, 3.0, 1.0], 0.1, [3.4927, 65.4212, 0.5763, 1.6283, 0.76625, 1.2019], 1e-4),
        (
            vec![1.1 * 4.0 * pi * pi],
            vec![1.0, 2.0 * 0.2 * 2.0 * pi, 4.0 * pi * pi],
            0.05,
            [2.3842, 18.161, 0.26953, 11.712, 8.7478, 9.1504],
            1e-4,
        ),
        (
            vec![5e4],
            vec![1.0, 101.0, 10101.0, 10100.0, 10000.0],
            1e-3,
            [18.8766, 26.3564, 0.406841, 9.76358, 2.32933, 2.55986],
            1e-5,
        ),
    ];
    for (n, d, dt, r, rtol) in cases {
        let sys: System = tf(&n, &d).sample(dt, control_rs::SampleMethod::Zoh, None, None, false).unwrap().into();
        let m = stability_margins(sys.clone(), &Default::default()).unwrap();
        let mf = stability_margins(sys, &StabilityMarginsOptions { method: MarginMethod::Frd, ..Default::default() })
            .unwrap();
        for ((a, b), c) in as_arr(&m).iter().zip(as_arr(&mf)).zip(r) {
            assert_close(*a, c, rtol, 0.0, "discrete");
            assert_close(b, c, rtol, 0.0, "discrete frd");
        }
    }
}

#[test]
fn test_siso_disk_margin_return_all() {
    let omega = logspace(-1.0, 2.0, 1001);
    let l: System = tf(&[25.0], &[1.0, 10.0, 10.0, 10.0]).into();
    let d = disk_margins_all(&l, &omega, 0.0).unwrap();
    let k = (0..omega.len()).min_by(|&a, &b| d.dm[a].partial_cmp(&d.dm[b]).unwrap()).unwrap();
    assert_close(omega[k], 1.94, 0.0, 0.01, "peak");
    assert_close(d.dm[k], 0.46, 0.0, 0.1, "DM");
    assert_close(d.dgm[k], 4.05, 0.0, 0.1, "DGM");
    assert_close(d.dpm[k], 25.8, 0.0, 0.1, "DPM");
}

#[test]
fn test_mimo_disk_margin_return_all() {
    let omega = logspace(-1.0, 3.0, 1001);
    let p = StateSpace::new(
        mat(&[&[0.0, 10.0], &[-10.0, 0.0]]).unwrap(),
        control_rs::linalg::eye(2),
        mat(&[&[1.0, 10.0], &[-10.0, 1.0]]).unwrap(),
        mat(&[&[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap();
    let k = StateSpace::static_gain(mat(&[&[1.0, -2.0], &[0.0, 1.0]]).unwrap(), None).unwrap();
    for l in [p.mul(&k).unwrap(), k.mul(&p).unwrap()] {
        let d = disk_margins_all(&l.into(), &omega, 0.0).unwrap();
        let i = (0..omega.len()).min_by(|&a, &b| d.dm[a].partial_cmp(&d.dm[b]).unwrap()).unwrap();
        assert_close(omega[i], omega[0], 0.0, 0.01, "peak");
        assert_close(d.dm[i], 0.3754, 0.0, 0.1, "DM");
        assert_close(d.dgm[i], 3.3, 0.0, 0.1, "DGM");
        assert_close(d.dpm[i], 21.26, 0.0, 0.1, "DPM");
    }
}
