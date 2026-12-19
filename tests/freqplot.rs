//! Port of the computational parts of control/tests/freqplot_test.py and
//! nyquist_test.py plus golden fixtures (tests/fixtures/freqplot.json).

mod common;
use common::*;
use control_rs::freqplot::*;
use control_rs::linalg::{c64, linspace};
use control_rs::{Error, IoOptions, Lti, StateSpace, System, TransferFunction, tf_siso};

fn tf(n: &[f64], d: &[f64]) -> TransferFunction {
    tf_siso(n, d, &IoOptions::default()).unwrap()
}

/// Number of open-loop RHP poles (`_P` of nyquist_test.py).
fn p_count(sys: &System, left: bool) -> i64 {
    sys.poles()
        .unwrap()
        .iter()
        .filter(|p| if left { p.re >= 0.0 } else { p.re > 0.0 })
        .count() as i64
}

/// Number of closed-loop RHP poles (`_Z`).
fn z_count(sys: &System) -> i64 {
    let s = sys.to_ss().unwrap().feedback_scalar(1.0, -1.0).unwrap();
    s.poles().unwrap().iter().filter(|p| p.re >= 0.0).count() as i64
}

fn count(sys: &System, opts: &NyquistResponseOptions) -> i64 {
    nyquist_response(std::slice::from_ref(sys), opts).unwrap()[0].count
}

#[test]
fn fixture_frequency_response() {
    let fx = fixture("freqplot");
    for name in ["frequency_response_loop3", "frequency_response_siso_tf"] {
        let (i, e) = case(&fx, name);
        let sys: System = fx_tf(&i["sys"]).into();
        let w = vec_f(&i["omega"]);
        let d = bode_data(&[sys.clone()], &BodePlotOptions { omega: Some(w.clone()), ..Default::default() }).unwrap();
        assert_vec_close(&d[0].mag[0][0], &vec_f(&e["magnitude"]), RTOL, ATOL, name);
        let fr = sys.frequency_response(&w).unwrap();
        assert_vec_close(&fr.phase()[0][0], &vec_f(&e["phase"]), RTOL, ATOL, name);
    }
}

#[test]
fn fixture_nyquist_counts() {
    let fx = fixture("freqplot");
    let (i, e) = case(&fx, "nyquist_response_count");
    let sys: System = fx_tf(&i["sys"]).into();
    let n = count(&sys, &NyquistResponseOptions { omega: Some(vec_f(&i["omega"])), ..Default::default() });
    assert_eq!(n, num(&e["count"]) as i64);
    let (i, e) = case(&fx, "nyquist_response_unstable_count");
    let sys: System = fx_tf(&i["sys"]).into();
    assert_eq!(count(&sys, &Default::default()), num(&e["count"]) as i64);
}

#[test]
fn fixture_gangof4_and_singular_values() {
    let fx = fixture("freqplot");
    let (i, e) = case(&fx, "gangof4_response");
    let p: System = fx_tf(&i["P"]).into();
    let c: System = fx_tf(&i["C"]).into();
    let r = gangof4_response(&p, &c, Some(vec_f(&i["omega"])), None, None, false).unwrap();
    let ex = e["fresp"].as_array().unwrap();
    for a in 0..2 {
        for b in 0..2 {
            assert_cvec_close(&r.fresp[a][b], &vec_c(&ex[a][b]), 1e-9, 1e-12, "gangof4");
        }
    }
    assert_eq!(r.io.outputs, vec!["y", "u"]);
    assert_eq!(r.io.inputs, vec!["r", "d"]);
    let (i, e) = case(&fx, "singular_values_response_mimo");
    let sys: System = fx_tf(&i["sys"]).into();
    let sv = singular_values_response(
        &[sys],
        &SingularValuesOptions { omega: Some(vec_f(&i["omega"])), ..Default::default() },
    )
    .unwrap();
    let ex = e["sigma"].as_array().unwrap();
    for (k, row) in ex.iter().enumerate() {
        let got: Vec<f64> = sv[0].fresp[k][0].iter().map(|c| c.re).collect();
        assert_vec_close(&got, &vec_f(row), 1e-9, 1e-12, "sigma");
    }
    assert_eq!(sv[0].plot_type.as_deref(), Some("svplot"));
}

#[test]
fn test_nyquist_basic() {
    let a = control_rs::linalg::mat(&[
        &[-3.56355873, -1.22980795, -1.5626527, -0.4626829, -0.16741484],
        &[-8.52361371, -3.60331459, -3.71574266, -0.43839201, 0.41893656],
        &[-2.50458726, -0.72361335, -1.77795489, -0.4038419, 0.52451147],
        &[-0.281183, 0.23391825, 0.19096003, -0.9771515, 0.66975606],
        &[-3.04982852, -1.1091943, -1.40027242, -0.1974623, -0.78930791],
    ])
    .unwrap();
    let b = control_rs::linalg::mat(&[&[0.0], &[-1.42827213], &[0.76806551], &[-1.07987454], &[0.0]]).unwrap();
    let c = control_rs::linalg::mat(&[&[0.0, 0.35557249, 0.35941791, 0.0, -1.42320969]]).unwrap();
    let sys: System = StateSpace::new(a, b, c, control_rs::linalg::mat(&[&[0.0]]).unwrap()).unwrap().into();
    let n = count(&sys, &NyquistResponseOptions { indent_radius: Some(0.001), ..Default::default() });
    assert_eq!(z_count(&sys), n + p_count(&sys, false));
    let n = count(&sys, &NyquistResponseOptions { indent_radius: Some(0.2), ..Default::default() });
    assert_ne!(z_count(&sys), n + p_count(&sys, false));

    let sys: System = tf(&[10.0], &[1.0, 2.0, 2.0, 1.0]).into();
    assert!(z_count(&sys) > 0);
    assert_eq!(z_count(&sys), count(&sys, &Default::default()) + p_count(&sys, false));

    // poles at the origin, omega specified
    let sys: System = tf(&[1.0], &[1.0, 3.0, 2.0, 0.0]).into();
    let omega = linspace(0.0, 100.0, 100);
    let r = nyquist_response(
        std::slice::from_ref(&sys),
        &NyquistResponseOptions { omega: Some(omega.clone()), return_contour: true, ..Default::default() },
    )
    .unwrap();
    for (k, s) in r[0].contour.iter().enumerate() {
        if s.re == 0.0 {
            assert!((s.im - omega[k]).abs() < 1e-7);
        }
    }
    // turning off the indentation
    let w = linspace(1e-4, 100.0, 100);
    let r = nyquist_response(
        std::slice::from_ref(&sys),
        &NyquistResponseOptions { omega: Some(w.clone()), indent_radius: Some(1e-2), ..Default::default() },
    )
    .unwrap();
    assert!(!r[0].contour.iter().all(|s| s.re == 0.0));
    let r = nyquist_response(
        std::slice::from_ref(&sys),
        &NyquistResponseOptions {
            omega: Some(w.clone()),
            indent_radius: Some(1e-2),
            indent_direction: Some(IndentDirection::None),
            ..Default::default()
        },
    )
    .unwrap();
    let expect: Vec<c64> = w.iter().map(|x| c64::new(0.0, *x)).collect();
    assert_cvec_close(&r[0].contour, &expect, 0.0, 1e-7, "no indent");

    for sys in [
        tf(&[1.0], &[1.0, 3.0, 2.0, 0.0]),
        tf(&[1.0], &[1.0, 3.0, 3.0, 3.0, 2.0]),
        tf(&[1.0], &[1.0, 3.0, 3.0, 3.0, 2.0, 0.0]),
    ] {
        let sys: System = sys.into();
        assert_eq!(z_count(&sys), count(&sys, &Default::default()) + p_count(&sys, false));
    }
}

fn indentsys() -> System {
    // 3 (s+6)^2 / (s (s+1)^2)
    tf(&[3.0, 36.0, 108.0], &[1.0, 2.0, 1.0, 0.0]).into()
}

#[test]
fn test_nyquist_encirclements() {
    let sys = tf(&[0.02, 0.0, -0.1, 0.0], &[1.0, 1.0, 1.0, 0.25, 0.04]);
    let s1: System = sys.clone().into();
    assert_eq!(z_count(&s1), count(&s1, &Default::default()) + p_count(&s1, false));
    let s3: System = sys.mul_scalar(3.0).unwrap().into();
    assert_eq!(z_count(&s3), count(&s3, &Default::default()) + p_count(&s3, false));
    let s: System = tf(&[3.0], &[1.0, 2.0, 2.0, 1.0, 0.0]).into();
    assert_eq!(z_count(&s), count(&s, &Default::default()) + p_count(&s, false));
}

#[test]
fn test_nyquist_indent() {
    let sys = indentsys();
    assert_eq!(z_count(&sys), count(&sys, &Default::default()) + p_count(&sys, false));
    // indent_dont
    let r = nyquist_response(
        std::slice::from_ref(&sys),
        &NyquistResponseOptions { omega: Some(vec![0.0, 0.2, 0.3, 0.4]), indent_radius: Some(0.1007), ..Default::default() },
    )
    .unwrap();
    assert_close(r[0].contour[0].re, 0.1007, 1e-7, 0.0, "contour[0]");
    assert!(r[0].contour[2..].iter().all(|s| s.re == 0.0));
    // indent_do
    let r = nyquist_response(
        std::slice::from_ref(&sys),
        &NyquistResponseOptions { indent_radius: Some(0.01), return_contour: true, ..Default::default() },
    )
    .unwrap();
    assert_eq!(z_count(&sys), r[0].count + p_count(&sys, false));
    for s in &r[0].contour[..50] {
        assert_close(s.norm_sqr(), 1e-4, 1e-7, 0.0, "quarter circle");
    }
    assert_eq!(r[0].len(), 2);
    // indent_left
    let n = count(&sys, &NyquistResponseOptions { indent_direction: Some(IndentDirection::Left), ..Default::default() });
    assert_eq!(z_count(&sys), n + p_count(&sys, true));
}

#[test]
fn test_nyquist_exceptions() {
    let mimo: System = control_rs::rss(2, 2, 2, &Default::default()).unwrap().into();
    assert!(matches!(nyquist_response(&[mimo], &Default::default()), Err(Error::MimoNotImplemented(_))));
    assert!(IndentDirection::parse("up").is_err());
    let sys: System = tf(&[1.0], &[1.0, 1.0]).into();
    let r = nyquist_plot(&[sys], &NyquistPlotOptions { blend_fraction: Some(1.2), ..Default::default() });
    assert!(r.is_err());
}

#[test]
fn test_discrete_nyquist() {
    let sys: System = tf(&[1.0], &[1.0, -0.5]).with_dt(control_rs::Timebase::from_f64(0.1).unwrap()).into();
    let r = nyquist_response(std::slice::from_ref(&sys), &Default::default()).unwrap();
    assert_eq!(r[0].count, 0);
    // contour lies on the unit circle up to the Nyquist frequency
    for z in &r[0].contour {
        assert_close(z.norm(), 1.0, 1e-12, 1e-12, "unit circle");
    }
    let last = r[0].contour.last().unwrap();
    assert_close(last.re, -1.0, 1e-12, 1e-12, "nyquist freq");
}

#[test]
fn test_nyquist_plot_data() {
    let sys = indentsys();
    let cplt = nyquist_plot(&[sys], &NyquistPlotOptions { unit_circle: true, ms_circles: Some(vec![2.0]), mt_circles: Some(vec![1.0, 2.0]), ..Default::default() }).unwrap();
    let ax = &cplt.figure.axes[0][0];
    assert_eq!(ax.xlabel, "Real axis");
    assert!(cplt.figure.suptitle.as_deref().unwrap().starts_with("Nyquist plot for"));
    // rescaled points stay within max_curve_magnitude
    for l in &ax.lines {
        for (x, y) in l.xdata.iter().zip(&l.ydata) {
            if x.is_finite() && y.is_finite() && !l.label.contains("circle") {
                assert!(x.hypot(*y) <= 15.0 * 1.03);
            }
        }
    }
    assert!(!ax.arrows.is_empty());
}

#[test]
fn test_bode_plot_layout() {
    let siso: System = tf(&[1.0], &[1.0, 2.0, 1.0]).into();
    let cplt = bode_plot(&[siso.clone()], &Default::default()).unwrap();
    assert_eq!(cplt.figure.shape(), (2, 1));
    assert_eq!(cplt.figure.axes[0][0].ylabel, "Magnitude");
    assert_eq!(cplt.figure.axes[1][0].ylabel, "Phase [deg]");
    assert_eq!(cplt.figure.axes[1][0].xlabel, "Frequency [rad/s]");
    let cplt = bode_plot(&[siso.clone()], &BodePlotOptions { db: Some(true), hz: Some(true), deg: Some(false), ..Default::default() }).unwrap();
    assert_eq!(cplt.figure.axes[0][0].ylabel, "Magnitude [dB]");
    assert_eq!(cplt.figure.axes[1][0].ylabel, "Phase [rad]");
    assert_eq!(cplt.figure.axes[1][0].xlabel, "Frequency [Hz]");
    let mimo: System = control_rs::rss(3, 2, 3, &Default::default()).unwrap().into();
    let cplt = bode_plot(&[mimo.clone()], &Default::default()).unwrap();
    assert_eq!(cplt.figure.shape(), (4, 3));
    let cplt = bode_plot(&[mimo.clone()], &BodePlotOptions { overlay_outputs: true, ..Default::default() }).unwrap();
    assert_eq!(cplt.figure.shape(), (2, 3));
    let cplt = bode_plot(&[mimo], &BodePlotOptions { overlay_inputs: true, plot_phase: Some(false), ..Default::default() }).unwrap();
    assert_eq!(cplt.figure.shape(), (2, 1));
    assert!(bode_plot(&[siso.clone()], &BodePlotOptions { plot_magnitude: false, plot_phase: Some(false), ..Default::default() }).is_err());
    // margins in the title
    let l: System = tf(&[2.0], &[1.0, 2.0, 1.0, 0.0]).into();
    let cplt = bode_plot(&[l], &BodePlotOptions { display_margins: DisplayMargins::Title, ..Default::default() }).unwrap();
    assert!(cplt.figure.axes[0][0].title.contains("Gm = 1.00"));
}

#[test]
fn test_bode_wrap_phase() {
    let sys: System = tf(&[1.0], &[1.0, 3.0, 3.0, 1.0]).into();
    let w = control_rs::linalg::logspace(-2.0, 2.0, 50);
    let unwrapped = bode_data(&[sys.clone()], &BodePlotOptions { omega: Some(w.clone()), ..Default::default() }).unwrap();
    assert!(unwrapped[0].phase[0][0].last().unwrap() < &-4.0);
    let wrapped = bode_data(&[sys.clone()], &BodePlotOptions { omega: Some(w.clone()), wrap_phase: Some(WrapPhase::Wrap), ..Default::default() }).unwrap();
    assert!(wrapped[0].phase[0][0].iter().all(|p| p.abs() <= std::f64::consts::PI));
    let at = bode_data(&[sys], &BodePlotOptions { omega: Some(w), wrap_phase: Some(WrapPhase::At(-90.0)), ..Default::default() }).unwrap();
    assert!(at[0].phase[0][0].iter().all(|p| *p >= -std::f64::consts::FRAC_PI_2 - 1e-12));
}

#[test]
fn test_gangof4_and_sv_plots() {
    let p: System = tf(&[1.0], &[1.0, 1.0]).into();
    let c: System = tf(&[2.0, 1.0], &[1.0, 0.0]).into();
    let cplt = gangof4_plot(&p, &c, None, &Default::default()).unwrap();
    assert_eq!(cplt.figure.shape(), (2, 2));
    assert!(cplt.figure.suptitle.as_deref().unwrap().starts_with("Gang of Four"));
    let mimo: System = tf(&[1.0], &[1.0, 1.0]).into();
    let cplt = singular_values_plot(&[mimo], &Default::default()).unwrap();
    assert_eq!(cplt.figure.axes[0][0].ylabel, "Singular Values");
}

#[test]
fn test_frequency_response_list_plot() {
    let sys: System = tf(&[1.0], &[1.0, 1.0]).into();
    let sv = singular_values_response(&[sys], &Default::default()).unwrap();
    let cplt = sv.plot(None).unwrap();
    assert_eq!(cplt.figure.axes[0][0].ylabel, "Singular Values");
}

#[test]
fn test_si_prefix() {
    assert_eq!(get_pow1000(0.0), 0);
    assert_eq!(get_pow1000(1500.0), 1);
    assert_eq!(get_pow1000(0.002), -1);
    assert_eq!(gen_prefix(1).unwrap(), "k");
    assert_eq!(gen_prefix(-2).unwrap(), "$\\mu$");
    assert!(gen_prefix(9).is_err());
}

#[test]
fn test_mixed_systypes() {
    // (0.02 s^3 - 0.1 s) / (s^4 + s^3 + s^2 + 0.25 s + 0.04)
    let t = tf(&[0.02, 0.0, -0.1, 0.0], &[1.0, 1.0, 1.0, 0.25, 0.04]);
    let s = control_rs::tf2ss(&t.mul_scalar(2.0).unwrap(), &IoOptions::named("ss")).unwrap();
    let f1 = control_rs::frd_from(&t.mul_scalar(0.5).unwrap(), &control_rs::linalg::logspace(-1.0, 1.0, 15), false, &IoOptions::named("frd1")).unwrap();
    let f2 = control_rs::frd_from(&t.mul_scalar(0.25).unwrap(), &control_rs::linalg::logspace(-3.0, 2.0, 20), false, &IoOptions::named("frd2")).unwrap();
    let list: Vec<System> = vec![t.into(), s.into(), f1.into(), f2.into()];
    let o = BodePlotOptions { plot_phase: Some(false), ..Default::default() };
    let cplt = bode_plot(&list, &o).unwrap();
    assert_eq!(cplt.figure.shape(), (1, 1));
    // FRD systems keep their own frequency grids
    let d = bode_data(&list, &Default::default()).unwrap();
    assert_eq!(d[2].omega.len(), 15);
    assert_eq!(d[3].omega.len(), 20);
}

#[test]
fn test_freqplot_errors() {
    // python raises only for precomputed response data
    let sys: System = control_rs::rss(2, 1, 1, &Default::default()).unwrap().into();
    let resp: Vec<System> = singular_values_response(&[sys], &Default::default()).unwrap().0.into_iter().map(System::Frd).collect();
    let o = BodePlotOptions { omega_limits: Some((1e2, 1e-2)), ..Default::default() };
    assert!(matches!(bode_plot(&resp, &o), Err(Error::Value(_))));
    let o = SingularValuesOptions { omega_limits: Some((1e2, 1e-2)), ..Default::default() };
    assert!(matches!(singular_values_plot(&resp, &o), Err(Error::Value(_))));
}

#[test]
fn test_display_margins() {
    let sys = [
        tf(&[10.0], &[1.0, 1.0, 1.0, 1.0]),
        tf(&[20.0], &[2.0, 2.0, 2.0, 1.0]),
        tf(&[30.0], &[2.0, 3.0, 3.0, 1.0]),
    ];
    for nsys in 1..=3 {
        let data: Vec<System> = sys[..nsys].iter().cloned().map(System::from).collect();
        let cplt = bode_plot(&data, &BodePlotOptions { display_margins: DisplayMargins::Title, ..Default::default() }).unwrap();
        assert_eq!(cplt.figure.axes[0][0].title.split('\n').count(), nsys);
        let r = bode_plot(&data, &BodePlotOptions { display_margins: DisplayMargins::Overlay, ..Default::default() });
        if nsys == 1 {
            assert_eq!(r.unwrap().figure.axes[0][0].title, "");
        } else {
            assert!(matches!(r, Err(Error::NotImplemented(_))));
        }
    }
}
