//! Tests for `control_rs::phaseplot` (port of control/tests/phaseplot_test.py
//! plus fixtures and python-control reference values).

mod common;

use common::*;
use control_rs::Error;
use control_rs::ctrlplot::Axes;
use control_rs::phaseplot::*;

fn pend(_t: f64, x: &[f64], _p: &[f64]) -> Vec<f64> {
    vec![x[1], -x[0].sin() - 0.5 * x[1]]
}

fn saddle(_t: f64, x: &[f64], _p: &[f64]) -> Vec<f64> {
    vec![x[1], x[0] - x[0].powi(3)]
}

fn pts(v: &serde_json::Value) -> Vec<[f64; 2]> {
    v.as_array().unwrap().iter().map(|p| { let q = vec_f(p); [q[0], q[1]] }).collect()
}

#[test]
fn fixture_grids() {
    let fx = fixture("phaseplot");
    let (i, e) = case(&fx, "boxgrid");
    assert_eq!(boxgrid(&vec_f(&i["x"]), &vec_f(&i["y"])), pts(&e["points"]));
    let (i, e) = case(&fx, "meshgrid");
    assert_eq!(meshgrid(&vec_f(&i["x"]), &vec_f(&i["y"])), pts(&e["points"]));
    let (i, e) = case(&fx, "circlegrid");
    let got = circlegrid(&[[0.0, 0.0]], num(&i["radius"]), num(&i["num"]) as usize);
    for (g, x) in got.iter().zip(pts(&e["points"])) {
        assert_vec_close(g, &x, 1e-12, 1e-15, "circlegrid");
    }
}

#[test]
#[allow(deprecated)]
fn test_box_grid_legacy() {
    assert_eq!(box_grid((0.0, 1.0, 3), (-1.0, 1.0, 3)), boxgrid(&[0.0, 0.5, 1.0], &[-1.0, 0.0, 1.0]));
}

#[test]
fn streamlines_match_python() {
    let sys = FnSystem::new(pend, vec![]);
    let mut ax = Axes::default();
    let o = ElementOptions { gridtype: Some(PhaseGridType::BoxGrid), gridspec: Some(vec![3.0, 3.0]), timedata: Some(TimeData::Final(2.0)), ..Default::default() };
    let out = streamlines(&sys, &PointData::Box([-1.0, 1.0, -1.0, 1.0]), &mut ax, &o).unwrap();
    assert_eq!(out.len(), 8);
    let l = &ax.lines[out[0]];
    assert_eq!(l.xdata.len(), 8);
    assert_vec_close(&l.xdata[..3], &[-1.0, -1.0397005467484233, -1.0227959606532109], 1e-9, 1e-12, "x");
    assert_close(*l.ydata.last().unwrap(), 0.8031239172251613, 1e-9, 1e-12, "y end");
}

#[test]
fn equilibria_and_separatrices() {
    let sys = FnSystem::new(pend, vec![]);
    let o = PhasePlaneOptions { pointdata: PointData::Box([-4.0, 4.0, -3.0, 3.0]), plot_streamplot: Some(false), plot_separatrices: false, ..Default::default() };
    let p = phase_plane_plot(&sys, &o).unwrap();
    let ax = p.cplt.figure.ax(0, 0).unwrap();
    let mut eq: Vec<f64> = p.equilpoints.iter().map(|&k| ax.lines[k].xdata[0]).collect();
    eq.sort_by(f64::total_cmp);
    assert_vec_close(&eq, &[-std::f64::consts::PI, 0.0, std::f64::consts::PI], 1e-7, 1e-9, "equilibria");
    assert_eq!(p.cplt.figure.suptitle.as_deref(), Some("Phase portrait for _callable"));

    let sad = FnSystem::new(saddle, vec![]);
    let mut ax = Axes::default();
    let lines = separatrices(&sad, &PointData::Box([-2.0, 2.0, -2.0, 2.0]), &mut ax, &Default::default()).unwrap();
    assert_eq!(lines.len(), 4);
    assert!(lines.iter().all(|&k| ax.lines[k].xdata.len() == 50));
    let mut ax = Axes::default();
    assert_eq!(equilpoints(&sad, &PointData::Box([-2.0, 2.0, -2.0, 2.0]), &mut ax, &Default::default()).unwrap().len(), 3);
}

#[test]
fn test_system_types_statespace() {
    use control_rs::statesp::StateSpace;
    let a = control_rs::linalg::mat(&[&[0.0, 1.0], &[-1.0, -1.0]]).unwrap();
    let s = StateSpace::new(a, control_rs::linalg::mat(&[&[0.0], &[1.0]]).unwrap(), control_rs::linalg::mat(&[&[1.0, 0.0]]).unwrap(), control_rs::linalg::mat(&[&[0.0]]).unwrap()).unwrap();
    let p = phase_plane_plot(&s, &PhasePlaneOptions { plot_vectorfield: Some(true), ..Default::default() }).unwrap();
    assert_eq!(p.vectorfield.as_ref().unwrap().len(), 9 * 6);
    assert_eq!(p.equilpoints.len(), 1);
    assert!(p.streamplot.is_none());
    // default is a streamplot on a 25x25 mesh
    let p = phase_plane_plot(&s, &Default::default()).unwrap();
    assert_eq!(p.streamplot.unwrap().xs.len(), 25);
}

#[test]
fn test_phaseplane_errors() {
    use control_rs::statesp::StateSpace;
    let s3 = StateSpace::new(control_rs::linalg::eye(3), control_rs::linalg::zeros(3, 1), control_rs::linalg::zeros(1, 3), control_rs::linalg::zeros(1, 1)).unwrap();
    assert!(matches!(phase_plane_plot(&s3, &Default::default()), Err(Error::Value(m)) if m.contains("planar")));
    let sys = FnSystem::new(pend, vec![]);
    let o = PhasePlaneOptions { gridtype: Some(PhaseGridType::CircleGrid), plot_streamplot: Some(true), ..Default::default() };
    assert!(matches!(phase_plane_plot(&sys, &o), Err(Error::Value(m)) if m.contains("meshgrid")));
    let mut ax = Axes::default();
    let o = ElementOptions { gridspec: Some(vec![1.0, 2.0, 3.0]), ..Default::default() };
    assert!(matches!(streamlines(&sys, &PointData::default(), &mut ax, &o), Err(Error::Value(m)) if m.contains("grid specification")));
}

#[test]
#[allow(deprecated)]
fn test_legacy_phase_plot() {
    let f = |_t: f64, x: &[f64]| vec![x[1], -x[0]];
    let o = PhasePlotOptions { x: Some((-1.0, 1.0, 3)), y: Some((-1.0, 1.0, 3)), x0: Some(vec![[1.0, 0.0]]), t: Some(TimeData::Final(std::f64::consts::PI)), lingrid: None, ..Default::default() };
    let d = phase_plot(&f, &o).unwrap();
    assert_eq!(d.quiver.len(), 9);
    let (t, x) = &d.trajectories[0];
    assert_eq!(t.len(), 100);
    // harmonic oscillator: x1(pi) = -1
    assert_close(*x[0].last().unwrap(), -1.0, 1e-6, 1e-6, "x(pi)");
}
