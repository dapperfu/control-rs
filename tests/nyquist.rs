//! Port of python-control/control/tests/nyquist_test.py tests not already in
//! tests/freqplot.rs. `_Z`/`_P` are the closed/open-loop RHP pole counts.
//! Requirements: SRS-FREQPLOT-003, SRS-FREQPLOT-004.

use control_rs::freqplot::*;
use control_rs::linalg::{c64, linspace, logspace, mat};
use control_rs::{Error, IoOptions, Lti, StateSpace, System, Timebase, TransferFunction, frd_from, tf_siso};

fn tf(n: &[f64], d: &[f64]) -> TransferFunction {
    tf_siso(n, d, &IoOptions::default()).unwrap()
}

fn p_count(sys: &System, left: bool) -> i64 {
    sys.poles().unwrap().iter().filter(|p| if left { p.re >= 0.0 } else { p.re > 0.0 }).count() as i64
}

fn z_count(sys: &System) -> i64 {
    let s = sys.to_ss().unwrap().feedback_scalar(1.0, -1.0).unwrap();
    s.poles().unwrap().iter().filter(|p| p.re >= 0.0).count() as i64
}

fn resp(sys: &System, o: NyquistResponseOptions) -> NyquistResponseData {
    nyquist_response(std::slice::from_ref(sys), &o).unwrap().0.remove(0)
}

fn pade_sys() -> System {
    let (n, d) = control_rs::delay::pade(1.0, 4, None).unwrap();
    tf(&[1.4], &[1.0, 2.0, 1.0]).mul(&tf(&n, &d)).unwrap().into()
}

#[test]
fn test_nyquist_fbs_examples() {
    let systems: Vec<System> = vec![
        pade_sys(),
        tf(&[1.0], &[1.0, 1.8, 1.08, 0.216]).into(), // 1/(s+0.6)^3
        tf(&[1.0], &[1.0, 2.0, 1.0, 0.0]).into(),    // 1/(s (s+1)^2)
        tf(&[3.0, 36.0, 108.0], &[1.0, 2.0, 1.0, 0.0]).into(),
    ];
    for sys in &systems {
        let r = resp(sys, Default::default());
        assert_eq!(z_count(sys), r.count + p_count(sys, false));
        r.plot(&Default::default()).unwrap();
    }
    // zoomed frequency limits give an incorrect count
    let r = resp(&systems[3], NyquistResponseOptions { omega_limits: Some((1.5, 1e3)), ..Default::default() });
    assert_eq!(r.count, -1);
}

#[test]
fn test_nyquist_arrows() {
    let sys = pade_sys();
    let r = resp(&sys, Default::default());
    assert_eq!(z_count(&sys), r.count + p_count(&sys, false));
    for arrows in [None, Some(vec![]), Some(vec![0.1, 0.5, 0.9])] {
        let n = arrows.as_ref().map(|a| a.len());
        let cplt = r.plot(&NyquistPlotOptions { arrows, ..Default::default() }).unwrap();
        if let Some(n) = n {
            // arrows are drawn on the curve and its mirror image
            assert_eq!(cplt.figure.axes[0][0].arrows.len(), 2 * n);
        }
    }
}

#[test]
fn test_sensitivity_circles() {
    let a = mat(&[
        &[-3.56355873, -1.22980795, -1.5626527, -0.4626829],
        &[-8.52361371, -3.60331459, -3.71574266, -0.43839201],
        &[-2.50458726, -0.72361335, -1.77795489, -0.4038419],
        &[-0.281183, 0.23391825, 0.19096003, -0.9771515],
    ])
    .unwrap();
    let b = mat(&[&[0.0], &[-1.42827213], &[0.76806551], &[-1.07987454]]).unwrap();
    let c = mat(&[&[0.0, 0.35557249, 0.35941791, 0.0]]).unwrap();
    let s1 = StateSpace::new(a, b, c, mat(&[&[0.0]]).unwrap()).unwrap();
    let s2 = s1.clone().with_dt(Timebase::from_f64(0.1).unwrap());
    let circ = Some(vec![0.9, 1.0, 1.1, 1.2]);
    for s in [s1, s2] {
        let o = NyquistPlotOptions { unit_circle: true, mt_circles: circ.clone(), ms_circles: circ.clone(), ..Default::default() };
        nyquist_plot(&[s.into()], &o).unwrap();
    }
}

#[test]
fn test_nyquist_indent_im() {
    let sys: System = tf(&[1.0, 1.0], &[1.0, 0.0, 1.0]).into();
    let r = resp(&sys, Default::default());
    assert_eq!(z_count(&sys), r.count + p_count(&sys, false));
    let r = resp(&sys, NyquistResponseOptions { indent_direction: Some(IndentDirection::Left), ..Default::default() });
    assert_eq!(z_count(&sys), r.count + p_count(&sys, true));
    let r = resp(
        &sys,
        NyquistResponseOptions {
            omega: Some(linspace(0.0, 1e3, 1000)),
            indent_direction: Some(IndentDirection::None),
            ..Default::default()
        },
    );
    assert_eq!(z_count(&sys), r.count + p_count(&sys, false));
}

#[test]
fn test_nyquist_indent_near_imaginary_axis() {
    let p = [c64::new(-100.0, 0.0), c64::new(0.001, 1.0), c64::new(0.001, -1.0)];
    let z = [c64::new(-10.0, 0.0), c64::new(-1.0, 0.0)];
    let sys: System = control_rs::zpk(&z, &p, 10.0, &IoOptions::default()).unwrap().into();
    let contour = |d: Option<IndentDirection>| {
        resp(
            &sys,
            NyquistResponseOptions {
                omega: Some(linspace(0.0, 2.0, 21)),
                indent_radius: Some(0.1),
                indent_direction: d,
                return_contour: true,
                ..Default::default()
            },
        )
        .contour
    };
    let (def, right, left) = (contour(None), contour(Some(IndentDirection::Right)), contour(Some(IndentDirection::Left)));
    let k = (0..def.len())
        .min_by(|&a, &b| (def[a].im - 1.0).abs().partial_cmp(&(def[b].im - 1.0).abs()).unwrap())
        .unwrap();
    assert!(def[k].re < 0.0);
    assert!(right[k].re > 0.0);
    assert!(left[k].re < 0.0);
}

#[test]
fn test_nyquist_exceptions_discrete() {
    // MIMO and bad indent direction are in tests/freqplot.rs; plotting above
    // the Nyquist frequency only warns in python, so the plot must succeed.
    let sys: System = StateSpace::new(
        mat(&[&[-0.5, 0.0], &[1.0, 0.5]]).unwrap(),
        mat(&[&[0.0], &[1.0]]).unwrap(),
        mat(&[&[1.0, 0.0]]).unwrap(),
        mat(&[&[0.0]]).unwrap(),
    )
    .unwrap()
    .with_dt(Timebase::from_f64(0.1).unwrap())
    .into();
    let o = NyquistPlotOptions {
        response: NyquistResponseOptions { omega: Some(logspace(-2.0, 3.0, 50)), ..Default::default() },
        ..Default::default()
    };
    nyquist_plot(&[sys], &o).unwrap();
    assert!(matches!(IndentDirection::parse("up"), Err(Error::Value(_))));
}

#[test]
fn test_freqresp_omega_limits() {
    let sys: System = control_rs::rss(4, 1, 1, &Default::default()).unwrap().into();
    let r0 = resp(&sys, Default::default());
    assert!(r0.contour.len() > 2);
    let (a, b) = (r0.contour[1].im, r0.contour.last().unwrap().im);
    let r1 = resp(&sys, NyquistResponseOptions { omega_limits: Some((a, b)), ..Default::default() });
    assert!(r1.contour.len() > 2);
    assert!((r1.contour[0] - r0.contour[1]).norm() < 1e-8 * (1.0 + a.abs()));
    assert!((r1.contour.last().unwrap() - r0.contour.last().unwrap()).norm() < 1e-8 * (1.0 + b.abs()));
    let r2 = resp(&sys, NyquistResponseOptions { omega: Some(vec![a, b]), ..Default::default() });
    assert_eq!(r1.contour, r2.contour);
}

#[test]
fn test_nyquist_frd() {
    let sys = control_rs::rss(4, 1, 1, &Default::default()).unwrap();
    let (w1, w2) = (logspace(-1.0, 1.0, 10), logspace(-2.0, 2.0, 10));
    let s1: System = frd_from(&sys, &w1, false, &IoOptions::named("sys1")).unwrap().into();
    let s2: System = frd_from(&sys, &w2, false, &IoOptions::named("sys2")).unwrap().into();
    let s3: System = frd_from(&sys, &w2, true, &IoOptions::named("sys3")).unwrap().into();
    let r = resp(&s1, NyquistResponseOptions { omega: Some(w1.clone()), ..Default::default() });
    for (c, w) in r.contour.iter().zip(&w1) {
        assert!((c - c64::new(0.0, *w)).norm() < 1e-12 * w);
    }
    let r = nyquist_response(std::slice::from_ref(&s2), &NyquistResponseOptions { omega: Some(w1.clone()), ..Default::default() });
    assert!(matches!(r, Err(Error::Value(_))));
    let w12 = logspace(-1.0, 1.0, 12);
    let r = resp(&s3, NyquistResponseOptions { omega: Some(w12.clone()), ..Default::default() });
    for (c, w) in r.contour.iter().zip(&w12) {
        assert!((c - c64::new(0.0, *w)).norm() < 1e-12 * w);
    }
    nyquist_response(&[s1, s2], &Default::default()).unwrap().plot(&Default::default()).unwrap();
}

#[test]
fn test_no_indent_pole() {
    // ((1 + 5/s)/(1 + 0.5/s))^2 = ((s+5)/(s+0.5))^2: poles at -0.5 only after
    // cancellation; python's unsimplified tf keeps the origin pole.
    let s = TransferFunction::s();
    let one = tf(&[1.0], &[1.0]);
    let a = one.add(&TransferFunction::div(&tf(&[5.0], &[1.0]), &s).unwrap()).unwrap();
    let b = one.add(&TransferFunction::div(&tf(&[0.5], &[1.0]), &s).unwrap()).unwrap();
    let q = TransferFunction::div(&a, &b).unwrap();
    let sys: System = q.mul(&q).unwrap().into();
    let r = nyquist_response(
        std::slice::from_ref(&sys),
        &NyquistResponseOptions { indent_direction: Some(IndentDirection::None), ..Default::default() },
    );
    assert!(r.is_err(), "evaluate at a pole");
}

#[test]
fn test_nyquist_rescale() {
    let base = tf(&[2.0], &[1.0, 1.0]).mul(&tf(&[1.0], &[1.0, 0.0, 0.0])).unwrap();
    for (k, mcm, bf) in [(1.0, None, None), (4.0, Some(17.0), Some(0.05)), (0.25, Some(13.0), Some(0.25)), (12.0, Some(19.0), Some(0.0))] {
        let sys: System = base.mul_scalar(k).unwrap().into();
        let o = NyquistPlotOptions {
            response: NyquistResponseOptions { indent_direction: Some(IndentDirection::Left), ..Default::default() },
            max_curve_magnitude: mcm,
            blend_fraction: bf,
            ..Default::default()
        };
        let cplt = nyquist_plot(&[sys], &o).unwrap();
        let lim = mcm.unwrap_or(15.0);
        for l in &cplt.figure.axes[0][0].lines {
            for (x, y) in l.xdata.iter().zip(&l.ydata) {
                if x.is_finite() && y.is_finite() && !l.label.contains("circle") {
                    assert!(x.hypot(*y) <= lim * 1.03 + 1.0);
                }
            }
        }
    }
    let sys: System = base.into();
    let o = NyquistPlotOptions { blend_fraction: Some(1.2), ..Default::default() };
    assert!(matches!(nyquist_plot(&[sys], &o), Err(Error::Value(_))));
}
