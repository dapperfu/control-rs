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
