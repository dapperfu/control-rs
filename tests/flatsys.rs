//! Tests for `flatsys` (ports of python-control `flatsys_test.py`,
//! `bspline_test.py` plus golden fixtures).

mod common;

use std::sync::Arc;

use common::*;
use control_rs::flatsys::*;
use control_rs::iosys::IoOptions;
use control_rs::linalg::{Mat, mat};
use control_rs::nlsys::{Params, sysfn};
use control_rs::optimal::{input_range_constraint, quadratic_cost};
use control_rs::statesp::ss;

fn check_basis(name: &str, basis: &dyn BasisFamily) {
    let fx = fixture("flatsys");
    let (inp, exp) = case(&fx, name);
    let t = vec_f(&inp["t"]);
    assert_eq!(basis.n(), num(&inp["N"]) as usize);
    let rows: Vec<Vec<f64>> = exp["eval_deriv_i_k_t"].as_array().unwrap().iter().map(vec_f).collect();
    let mut r = 0;
    for i in 0..basis.n() {
        for k in 0..3 {
            let got: Vec<f64> = t.iter().map(|&ti| basis.eval_deriv(i, k, ti, None).unwrap()).collect();
            assert_vec_close(&got, &rows[r], RTOL, 1e-10, &format!("{name} i={i} k={k}"));
            r += 1;
        }
    }
}

#[test]
fn fixture_basis_poly4() {
    check_basis("basis_poly4", &PolyFamily::new(4, 1.0));
}

#[test]
fn fixture_basis_bezier4() {
    check_basis("basis_bezier4", &BezierFamily::new(4, 2.0));
}

#[test]
fn fixture_basis_bspline() {
    check_basis("basis_bspline", &BSplineFamily::new(&[0.0, 0.5, 1.0], &[4], None, None).unwrap());
}

fn double_integrator() -> control_rs::statesp::StateSpace {
    ss(mat(&[&[0.0, 1.0], &[0.0, 0.0]]).unwrap(), mat(&[&[0.0], &[1.0]]).unwrap(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap()
}

#[test]
fn fixture_point_to_point_double_integrator() {
    let fx = fixture("flatsys");
    let (inp, exp) = case(&fx, "point_to_point_double_integrator");
    let fsys = Arc::new(LinearFlatSystem::new(&fx_ss(&inp["sys"]), &IoOptions::default()).unwrap());
    let traj = point_to_point(
        fsys,
        &[num(&inp["Tf"])],
        &vec_f(&inp["x0"]),
        &[0.0],
        &vec_f(&inp["xf"]),
        &[0.0],
        &FlatTrajectoryOptions { basis: Some(Arc::new(PolyFamily::new(6, 1.0))), ..Default::default() },
    )
    .unwrap();
    let (x, u) = traj.eval(&vec_f(&inp["t"])).unwrap();
    let ex: Vec<Vec<f64>> = exp["x"].as_array().unwrap().iter().map(vec_f).collect();
    let eu: Vec<Vec<f64>> = exp["u"].as_array().unwrap().iter().map(vec_f).collect();
    // python's own values carry ~1e-13 rounding from lstsq
    for i in 0..2 {
        assert_vec_close(&x[i], &ex[i], 1e-9, 1e-10, "x");
    }
    assert_vec_close(&u[0], &eu[0], 1e-9, 1e-10, "u");
}

#[test]
fn test_linear_flat_forward_reverse() {
    let sys = ss(mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(), mat(&[&[0.0], &[1.0]]).unwrap(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap();
    let f = LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap();
    let p = Params::new();
    let z = f.forward(&[0.3, -0.7], &[1.2], &p).unwrap();
    let (x, u) = f.reverse(&z, &p).unwrap();
    assert_vec_close(&x, &[0.3, -0.7], 1e-12, 1e-12, "x");
    assert_close(u[0], 1.2, 1e-12, 1e-12, "u");
    let d = ss(Mat::zeros(1, 1), mat(&[&[1.0]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::dt(control_rs::Timebase::Discrete(1.0))).unwrap();
    assert!(LinearFlatSystem::new(&d, &IoOptions::default()).is_err());
}

#[test]
fn test_point_to_point_with_cost_and_constraints() {
    let sys = double_integrator();
    let fsys: Arc<dyn Flat> = Arc::new(LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap());
    let cost = quadratic_cost(&sys, None, Some(&mat(&[&[1.0]]).unwrap()), None, None).unwrap();
    let t: Vec<f64> = control_rs::linalg::linspace(0.0, 1.0, 11);
    let traj = point_to_point(
        fsys.clone(),
        &t,
        &[0.0, 0.0],
        &[0.0],
        &[1.0, 0.0],
        &[0.0],
        &FlatTrajectoryOptions {
            integral_cost: Some(cost),
            basis: Some(Arc::new(PolyFamily::new(8, 1.0))),
            trajectory_constraints: vec![input_range_constraint(&sys, &[-8.0], &[8.0]).unwrap()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(traj.success, Some(true));
    let (x, u) = traj.eval(&t).unwrap();
    assert_close(x[0][10], 1.0, 1e-8, 1e-8, "endpoint");
    assert!(u[0].iter().all(|v| v.abs() <= 8.0 + 1e-6));
    assert!(point_to_point(fsys, &t, &[0.0, 0.0], &[0.0], &[1.0, 0.0], &[0.0], &FlatTrajectoryOptions { basis: Some(Arc::new(PolyFamily::new(3, 1.0))), ..Default::default() }).is_err());
}

#[test]
fn test_solve_flat_optimal() {
    let sys = double_integrator();
    let fsys: Arc<dyn Flat> = Arc::new(LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap());
    let q = mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap();
    let cost = quadratic_cost(&sys, Some(&q), Some(&mat(&[&[1.0]]).unwrap()), None, None).unwrap();
    let t = control_rs::linalg::linspace(0.0, 3.0, 10);
    let traj = solve_flat_optimal(fsys, &t, &[1.0, 0.0], &[0.0], &FlatTrajectoryOptions { integral_cost: Some(cost), basis: Some(Arc::new(PolyFamily::new(6, 3.0))), ..Default::default() }).unwrap();
    assert_eq!(traj.success, Some(true));
    let (x, _) = traj.eval(&[0.0, 3.0]).unwrap();
    assert_close(x[0][0], 1.0, 1e-9, 1e-9, "initial");
    assert!(x[0][1].abs() < 0.5);
}

#[test]
fn test_nonlinear_flat_system() {
    // double integrator written as a nonlinear flat system
    let fwd: ForwardFn = Arc::new(|x, u, _p| vec![vec![x[0], x[1], u[0]]]);
    let rev: ReverseFn = Arc::new(|z, _p| (vec![z[0][0], z[0][1]], vec![z[0][2]]));
    let fs = flatsys(
        fwd,
        rev,
        Some(sysfn(|_t, x, u, _p| vec![x[1], u[0]])),
        None,
        Params::new(),
        &IoOptions { inputs: Some(1.into()), outputs: Some(1.into()), states: Some(2.into()), ..Default::default() },
    )
    .unwrap();
    use control_rs::nlsys::NlDynamics;
    assert_eq!(fs.nl_output(0.0, &[2.0, 3.0], &[0.0], None).unwrap(), vec![2.0]);
    let traj = point_to_point(Arc::new(fs), &[0.0, 1.0], &[0.0, 0.0], &[0.0], &[1.0, 0.0], &[0.0], &Default::default()).unwrap();
    let r = traj.response(&[0.0, 0.5, 1.0]).unwrap();
    assert_vec_close(&r.outputs[0], &[0.0, 0.5, 1.0], 1e-9, 1e-9, "y");
}

#[test]
fn test_bspline_errors_and_multivar() {
    assert!(BSplineFamily::new(&[0.0], &[3], None, None).is_err());
    assert!(BSplineFamily::new(&[0.0, 1.0, 0.5], &[3], None, None).is_err());
    assert!(BSplineFamily::new(&[0.0, 1.0], &[3], Some(&[3]), None).is_err());
    let b = BSplineFamily::new(&[0.0, 0.5, 1.0], &[3, 4], Some(&[1, 2]), Some(2)).unwrap();
    assert_eq!(b.coef_length(), vec![6, 7]);
    assert_eq!(b.n(), 13);
    assert!(b.eval_deriv(0, 0, 0.1, None).is_err());
    // partition of unity
    for var in 0..2 {
        let s: f64 = (0..b.var_ncoefs(var)).map(|i| b.eval_deriv(i, 0, 0.37, Some(var)).unwrap()).sum();
        assert_close(s, 1.0, 1e-12, 1e-12, "unity");
    }
    assert!(BezierFamily::new(4, 1.0).eval_deriv(4, 0, 0.1, None).is_err());
}
