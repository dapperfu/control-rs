//! Port of control/tests/sisotool_test.py (non-interactive parts).

mod common;
use common::*;
use control_rs::linalg::{c64, mat};
use control_rs::sisotool::*;
use control_rs::{Error, IoOptions, Lti, StateSpace, System, Timebase, TransferFunction, tf_siso};

fn tf(n: &[f64], d: &[f64]) -> TransferFunction {
    tf_siso(n, d, &IoOptions::default()).unwrap()
}

fn plant(k: &str) -> System {
    match k {
        "c" => tf(&[1.0], &[1.0, 3.0, 0.0]).into(),
        "d" => {
            let s = StateSpace::from_tf(&tf(&[1.0], &[1.0, 3.0, 0.0])).unwrap();
            let opts = control_rs::SampleSystemOptions::default();
            control_rs::c2d(&s.into(), 0.1, &opts).unwrap()
        }
        _ => StateSpace::new(
            mat(&[&[-0.3, 0.0], &[1.0, 0.0]]).unwrap(),
            mat(&[&[-1.0], &[0.1]]).unwrap(),
            mat(&[&[0.0, -0.3]]).unwrap(),
            mat(&[&[0.0]]).unwrap(),
        )
        .unwrap()
        .into(),
    }
}

#[test]
fn test_pid_designer_reference_values() {
    // python: rootlocus_pid_designer(plant, gain, 1, input, 0, 1., 0.1, 1., 0.01, 1, dfb, plot=False),
    // closed loop evaluated at 0.7j
    let cases: [(&str, &str, bool, c64); 8] = [
        ("c", "r", true, c64::new(-2.1416032803, -2.1265746931)),
        ("c", "r", false, c64::new(-2.2408709988, 0.1648145796)),
        ("c", "d", true, c64::new(-0.0324553211, -1.4729737379)),
        ("c", "d", false, c64::new(-0.8143603994, -0.9985574196)),
        ("d", "r", true, c64::new(-10.0717040698, -14.2675165531)),
        ("d", "d", false, c64::new(-0.0018249811, 0.0037159884)),
        ("m", "r", false, c64::new(-0.11575766, 0.887409633)),
        ("m", "d", true, c64::new(-0.6308098838, -0.1015779222)),
    ];
    for (p, inp, dfb, expect) in cases {
        for gain in [PidGain::P, PidGain::I, PidGain::D] {
            let opts = PidDesignerOptions {
                gain,
                input_signal: inp.into(),
                kp0: 0.0,
                ki0: 1.0,
                kd0: 0.1,
                delta_k: 1.0,
                tau: 0.01,
                c_ff: 1.0,
                derivative_in_feedback_path: dfb,
                ..Default::default()
            };
            let cl = rootlocus_pid_designer(&plant(p), &opts).unwrap();
            assert_eq!(cl.a.nrows(), 4);
            let v = cl.eval_at(c64::new(0.0, 0.7)).unwrap()[(0, 0)];
            assert_cvec_close(&[v], &[expect], 1e-8, 1e-9, &format!("{p} {inp} {dfb}"));
        }
    }
}

#[test]
fn test_pid_designer_2() {
    for p in ["c", "m"] {
        for opts in [
            PidDesignerOptions { input_signal: "r".into(), kp0: 0.01, derivative_in_feedback_path: true, ..Default::default() },
            PidDesignerOptions { input_signal: "d".into(), kp0: 0.01, derivative_in_feedback_path: true, ..Default::default() },
            PidDesignerOptions { input_signal: "r".into(), kd0: 0.01, derivative_in_feedback_path: true, ..Default::default() },
        ] {
            rootlocus_pid_designer(&plant(p), &opts).unwrap();
            let l = rootlocus_pid_loop(&plant(p), &opts).unwrap();
            sisotool(&l.into(), &SisotoolOptions { initial_gain: Some(opts.delta_k), ..Default::default() }).unwrap();
        }
    }
    assert!(PidGain::parse("X").is_err());
}

fn tsys() -> System {
    tf(&[1000.0], &[1.0, 25.0, 100.0, 0.0]).into()
}

#[test]
fn test_sisotool() {
    let cplt = sisotool(&tsys(), &SisotoolOptions { hz: Some(false), ..Default::default() }).unwrap();
    assert_eq!(cplt.figure.shape(), (2, 2));
    // initial gain marker on the root locus (python test values)
    let rl = &cplt.figure.axes[0][1];
    let gp = rl.lines.iter().find(|l| l.label == "_gain_point").unwrap();
    let mut pts: Vec<c64> = gp.xdata.iter().zip(&gp.ydata).map(|(x, y)| c64::new(*x, *y)).collect();
    control_rs::linalg::sort_complex(&mut pts);
    let expect = [c64::new(-22.53155977, 0.0), c64::new(-1.23422011, -6.54667031), c64::new(-1.23422011, 6.54667031)];
    assert_cvec_close(&pts, &expect, 1e-7, 1e-7, "gain point");
    // step response of feedback(K sys) settles at 1
    let st = &cplt.figure.axes[1][1].lines[0];
    assert_eq!(st.xdata.len(), 100);
    assert_eq!(cplt.figure.axes[1][1].title, "Step response");
    // discrete version
    let d = tf(&[1000.0], &[1.0, 25.0, 100.0, 0.0]).with_dt(Timebase::from_f64(0.1).unwrap());
    sisotool(&d.into(), &Default::default()).unwrap();
}

#[test]
fn test_sisotool_tvect_and_gain() {
    let t: Vec<f64> = (0..=20).map(|k| k as f64 * 0.05).collect();
    let cplt = sisotool(&tsys(), &SisotoolOptions { tvect: Some(t.clone()), initial_gain: Some(1.2), ..Default::default() }).unwrap();
    let st = &cplt.figure.axes[1][1].lines[0];
    assert_vec_close(&st.xdata, &t, 0.0, 1e-12, "tvect");
}

#[test]
fn test_sisotool_mimo() {
    let a = mat(&[&[4.0, 1.0], &[2.0, -3.0]]).unwrap();
    let b = mat(&[&[5.0, 2.0], &[-3.0, -3.0]]).unwrap();
    let s222 = StateSpace::new(a.clone(), b.clone(), mat(&[&[2.0, -4.0], &[0.0, 1.0]]).unwrap(), mat(&[&[3.0, 2.0], &[1.0, -1.0]]).unwrap()).unwrap();
    sisotool(&s222.into(), &Default::default()).unwrap();
    let s221 = StateSpace::new(a, b, mat(&[&[0.0, 1.0]]).unwrap(), mat(&[&[1.0, -1.0]]).unwrap()).unwrap();
    assert!(matches!(sisotool(&s221.into(), &Default::default()), Err(Error::MimoNotImplemented(_))));
}
