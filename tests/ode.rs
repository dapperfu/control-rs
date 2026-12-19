//! Tests for `control_rs::ode::solve_ivp` against `scipy.integrate.solve_ivp`
//! reference values (scipy 1.x, same RK tableaus and step control).

mod common;

use common::*;
use control_rs::linalg::linspace;
use control_rs::ode::{OdeMethod, SolveIvpOptions, solve_ivp};

fn forced_osc(t: f64, y: &[f64]) -> Vec<f64> {
    vec![y[1], -y[0] - 0.5 * y[1] + t.sin()]
}

#[test]
fn rk45_t_eval_matches_scipy() {
    let o = SolveIvpOptions { t_eval: Some(linspace(0.0, 10.0, 6)), ..Default::default() };
    let r = solve_ivp(forced_osc, (0.0, 10.0), &[1.0, 0.0], &o).unwrap();
    assert!(r.success);
    let y0 = [1.0, 0.6205784827384214, 0.29544957098085145, -1.4032435348604892, 0.4398087160377657, 1.4226307693949425];
    let y1 = [0.0, 0.0637439441904876, -0.7524532118888148, -0.24284323479175685, 1.5609490575528913, -1.0230956085056513];
    assert_vec_close(&r.y[0], &y0, 1e-9, 1e-12, "y0");
    assert_vec_close(&r.y[1], &y1, 1e-9, 1e-12, "y1");
    assert_eq!(r.nfev, 98);
}

#[test]
fn rk45_steps_match_scipy() {
    let r = solve_ivp(forced_osc, (0.0, 10.0), &[1.0, 0.0], &Default::default()).unwrap();
    assert_eq!(r.t.len(), 16);
    assert_vec_close(&r.t[..4], &[0.0, 0.000999000999000999, 0.010989010989010988, 0.11088911088911087], 1e-12, 1e-15, "t");
    assert_close(*r.y[0].last().unwrap(), 1.4226307693949425, 1e-9, 1e-12, "y end");
}

#[test]
fn rk23_tolerances_match_scipy() {
    let o = SolveIvpOptions { method: OdeMethod::RK23, rtol: 1e-6, atol: 1e-9, t_eval: Some(vec![0.0, 2.5, 10.0]), ..Default::default() };
    let r = solve_ivp(forced_osc, (0.0, 10.0), &[1.0, 0.0], &o).unwrap();
    assert_vec_close(&r.y[0], &[1.0, 0.6697793350764547, 1.4238120332681226], 1e-9, 1e-12, "y0");
    assert_vec_close(&r.y[1], &[0.0, 0.10217020007795123, -1.023225448247786], 1e-9, 1e-12, "y1");
    assert_eq!(r.nfev, 1463);
}

#[test]
fn backward_integration() {
    let o = SolveIvpOptions { t_eval: Some(vec![5.0, 2.5, 0.0]), ..Default::default() };
    let r = solve_ivp(|_, y| vec![-y[0]], (5.0, 0.0), &[1.0], &o).unwrap();
    assert_vec_close(&r.y[0], &[1.0, 12.184451113159941, 148.3944087369886], 1e-9, 1e-12, "y");
}

#[test]
fn invalid_arguments() {
    let o = SolveIvpOptions { t_eval: Some(vec![0.0, 20.0]), ..Default::default() };
    assert!(solve_ivp(forced_osc, (0.0, 10.0), &[1.0, 0.0], &o).is_err());
    let o = SolveIvpOptions { max_step: 0.0, ..Default::default() };
    assert!(solve_ivp(forced_osc, (0.0, 10.0), &[1.0, 0.0], &o).is_err());
    assert!(solve_ivp(|_, _| vec![0.0], (0.0, 1.0), &[1.0, 0.0], &Default::default()).is_err());
}
