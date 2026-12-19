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

fn check_endpoints(traj: &SystemTrajectory, tf: f64, x0: &[f64], u0: &[f64], xf: &[f64], uf: &[f64], tol: f64) {
    let (x, u) = traj.eval(&[0.0, tf]).unwrap();
    for i in 0..x0.len() {
        assert_close(x[i][0], x0[i], 0.0, tol, "x0");
        assert_close(x[i][1], xf[i], 0.0, tol, "xf");
    }
    for i in 0..u0.len() {
        assert_close(u[i][0], u0[i], 0.0, tol, "u0");
        assert_close(u[i][1], uf[i], 0.0, tol, "uf");
    }
}

/// Simulate the system with the trajectory's inputs and compare the states.
fn check_simulation(sys: &dyn control_rs::nlsys::NlDynamics, traj: &SystemTrajectory, tf: f64, x0: &[f64], atol: f64, rtol: f64) {
    use control_rs::nlsys::{IoResponseOptions, input_output_response};
    // 200 points (python bspline_test); input interpolation error dominates
    let t = control_rs::linalg::linspace(0.0, tf, 200);
    let (xd, ud) = traj.eval(&t).unwrap();
    let mut o = IoResponseOptions::default();
    o.solve_ivp.rtol = 1e-9;
    o.solve_ivp.atol = 1e-11;
    let r = input_output_response(sys, &t, &ud, x0, &o).unwrap();
    for (i, (got, want)) in r.states.iter().zip(&xd).enumerate() {
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= atol + rtol * w.abs(), "x[{i}][{k}] {g} vs {w}");
        }
    }
}

#[test]
fn test_double_integrator() {
    let sys = ss(mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(), mat(&[&[0.0], &[1.0]]).unwrap(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap();
    let fsys: Arc<dyn Flat> = Arc::new(LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap());
    let bs = || -> Arc<dyn BasisFamily> { Arc::new(BSplineFamily::new(&[0.0, 1.5, 3.0], &[4], None, None).unwrap()) };
    type Case = (Vec<f64>, Vec<f64>, f64, Arc<dyn BasisFamily>);
    let cases: Vec<Case> = vec![
        (vec![1.0, 0.0], vec![0.0], 2.0, Arc::new(PolyFamily::new(6, 1.0))),
        (vec![0.0, 1.0], vec![0.0], 3.0, Arc::new(PolyFamily::new(6, 1.0))),
        (vec![0.0, 1.0], vec![0.0], 3.0, Arc::new(BezierFamily::new(6, 1.0))),
        (vec![0.0, 1.0], vec![0.0], 3.0, bs()),
        (vec![1.0, 1.0], vec![1.0], 4.0, Arc::new(PolyFamily::new(6, 1.0))),
        (vec![1.0, 1.0], vec![1.0], 4.0, Arc::new(BezierFamily::new(6, 1.0))),
        (vec![1.0, 1.0], vec![1.0], 4.0, bs()),
    ];
    for (xf, uf, tf, basis) in cases {
        let traj = point_to_point(fsys.clone(), &[tf], &[0.0, 0.0], &[0.0], &xf, &uf, &FlatTrajectoryOptions { basis: Some(basis), ..Default::default() }).unwrap();
        // python: assert_array_almost_equal (decimal=6)
        check_endpoints(&traj, tf, &[0.0, 0.0], &[0.0], &xf, &uf, 1.5e-6);
        // python: decimal=3 against forced_response
        check_simulation(&sys, &traj, tf, &[0.0, 0.0], 1.5e-3, 0.0);
    }
}

fn vehicle_flat() -> FlatSystem {
    let (fwd, rev, upd) = vehicle_parts();
    let names = |v: &[&str]| -> control_rs::iosys::SignalSpec { v.iter().map(|s| s.to_string()).collect::<Vec<_>>().into() };
    flatsys(
        fwd,
        rev,
        Some(upd),
        Some(sysfn(|_t, x, _u, _p| x.to_vec())),
        Params::new(),
        &IoOptions { inputs: Some(names(&["v", "delta"])), outputs: Some(names(&["x", "y", "theta"])), states: Some(names(&["x", "y", "theta"])), ..Default::default() },
    )
    .unwrap()
}

fn vehicle_parts() -> (ForwardFn, ReverseFn, control_rs::nlsys::SysFn) {
    let b = 3.0;
    let fwd: ForwardFn = Arc::new(move |x, u, _p| {
        let thdot = (u[0] / b) * u[1].tan();
        vec![
            vec![x[0], u[0] * x[2].cos(), -u[0] * thdot * x[2].sin()],
            vec![x[1], u[0] * x[2].sin(), u[0] * thdot * x[2].cos()],
        ]
    });
    let rev: ReverseFn = Arc::new(move |z, _p| {
        let th = z[1][1].atan2(z[0][1]);
        let v = z[0][1] * th.cos() + z[1][1] * th.sin();
        let thdot_v = z[1][2] * th.cos() - z[0][2] * th.sin();
        (vec![z[0][0], z[1][0], th], vec![v, thdot_v.atan2(v * v / b)])
    });
    let upd = sysfn(move |_t, x, u, _p| vec![x[2].cos() * u[0], x[2].sin() * u[0], (u[0] / b) * u[1].tan()]);
    (fwd, rev, upd)
}

#[test]
fn test_kinematic_car() {
    let car = Arc::new(vehicle_flat());
    let (x0, u0, xf, uf, tf) = ([0.0, -2.0, 0.0], [10.0, 0.0], [100.0, 2.0, 0.0], [10.0, 0.0], 10.0);
    let bases: Vec<Arc<dyn BasisFamily>> = vec![
        Arc::new(PolyFamily::new(6, 1.0)),
        Arc::new(PolyFamily::new(8, 1.0)),
        Arc::new(BezierFamily::new(6, 1.0)),
        Arc::new(BSplineFamily::new(&[0.0, 10.0], &[8], None, None).unwrap()),
        Arc::new(BSplineFamily::new(&[0.0, 5.0, 10.0], &[4], None, None).unwrap()),
    ];
    for (k, basis) in bases.into_iter().enumerate() {
        let traj = point_to_point(car.clone(), &[tf], &x0, &u0, &xf, &uf, &FlatTrajectoryOptions { basis: Some(basis), ..Default::default() }).unwrap();
        check_endpoints(&traj, tf, &x0, &u0, &xf, &uf, 1.5e-6);
        // python: allclose(atol=0.01, rtol=0.01); python itself xfails the
        // single-segment degree-8 B-spline (open-loop drift), so skip it.
        if k == 3 {
            continue;
        }
        check_simulation(car.as_ref(), &traj, tf, &x0, 1e-2, 1e-2);
    }
}

#[test]
fn test_basis_class() {
    let t = control_rs::linalg::linspace(0.0, 1.0, 10);
    let bases: Vec<Box<dyn BasisFamily>> = vec![
        Box::new(PolyFamily::new(4, 1.0)),
        Box::new(BezierFamily::new(4, 1.0)),
        Box::new(BSplineFamily::new(&[0.0, 1.0], &[4], None, None).unwrap()),
        Box::new(BSplineFamily::new(&[0.0, 1.0], &[4], None, Some(2)).unwrap()),
        Box::new(BSplineFamily::new(&[0.0, 1.0], &[4, 3], Some(&[2, 1]), Some(2)).unwrap()),
    ];
    for b in bases {
        let phi = |j: usize, var: Option<usize>| -> Vec<f64> { t.iter().map(|&ti| b.eval_deriv(j, 0, ti, var).unwrap()).collect() };
        match b.nvars() {
            None => {
                for j in 0..b.n() {
                    let mut c = vec![0.0; b.n()];
                    c[j] = 1.0;
                    assert_vec_close(&b.eval(&c, &t, None).unwrap()[0], &phi(j, None), 0.0, 1e-12, "eval");
                }
            }
            Some(nv) => {
                let mut offset = 0;
                for i in 0..nv {
                    for j in 0..b.var_ncoefs(i) {
                        let mut c = vec![0.0; b.var_ncoefs(i)];
                        c[j] = 1.0;
                        assert_vec_close(&b.eval(&c, &t, Some(i)).unwrap()[0], &phi(j, Some(i)), 0.0, 1e-12, "eval var");
                        let mut c = vec![0.0; b.n()];
                        c[offset] = 1.0;
                        assert_vec_close(&b.eval(&c, &t, None).unwrap()[i], &phi(j, Some(i)), 0.0, 1e-12, "eval all");
                        offset += 1;
                    }
                }
            }
        }
    }
}

#[test]
fn test_response() {
    let sys = ss(mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(), mat(&[&[0.0], &[1.0]]).unwrap(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap();
    let fsys: Arc<dyn Flat> = Arc::new(LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap());
    for (xf, uf, tf) in [([1.0, 0.0], [0.0], 2.0), ([0.0, 1.0], [0.0], 3.0), ([1.0, 1.0], [1.0], 4.0)] {
        let traj = point_to_point(fsys.clone(), &[tf], &[0.0, 0.0], &[0.0], &xf, &uf, &FlatTrajectoryOptions { basis: Some(Arc::new(PolyFamily::new(6, 1.0))), ..Default::default() }).unwrap();
        let t = control_rs::linalg::linspace(0.0, tf, 10);
        let (x, u) = traj.eval(&t).unwrap();
        let r = traj.response(&t).unwrap();
        assert_vec_close(&r.time, &t, 0.0, 1e-12, "time");
        assert_vec_close(&r.inputs[0], &u[0], 0.0, 1e-12, "u");
        for (got, want) in r.states.iter().zip(&x) {
            assert_vec_close(got, want, 0.0, 1e-12, "x");
        }
    }
}

#[test]
fn test_point_to_point_errors() {
    let sys = double_integrator();
    let fsys: Arc<dyn Flat> = Arc::new(LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap());
    let (x0, u0, xf, uf) = ([1.0, 0.0], [0.0], [0.0, 0.0], [0.0]);
    let t = control_rs::linalg::linspace(0.0, 10.0, 10);
    let p2p = |x0: &[f64], u0: &[f64], xf: &[f64], uf: &[f64], o: &FlatTrajectoryOptions| point_to_point(fsys.clone(), &t, x0, u0, xf, uf, o);
    let traj = p2p(&x0, &u0, &xf, &uf, &Default::default()).unwrap();
    check_endpoints(&traj, 10.0, &x0, &u0, &xf, &uf, 1.5e-6);
    let msg = |r: control_rs::Result<SystemTrajectory>| r.err().map(|e| e.message().to_string()).unwrap_or_default();
    assert!(msg(p2p(&[0.0; 3], &u0, &xf, &uf, &Default::default())).contains("Initial state: Wrong shape"));
    assert!(msg(p2p(&x0, &[0.0; 3], &xf, &uf, &Default::default())).contains("Initial input: Wrong shape"));
    assert!(msg(p2p(&x0, &u0, &[0.0; 3], &uf, &Default::default())).contains("Final state: Wrong shape"));
    assert!(msg(p2p(&x0, &u0, &xf, &[0.0; 3], &Default::default())).contains("Final input: Wrong shape"));
    // constraint with no free coefficients: optimization not possible, still feasible
    let wide = FlatTrajectoryOptions { basis: Some(Arc::new(PolyFamily::new(6, 1.0))), trajectory_constraints: vec![input_range_constraint(&sys, &[-100.0], &[100.0]).unwrap()], ..Default::default() };
    let traj = p2p(&x0, &u0, &xf, &uf, &wide).unwrap();
    check_endpoints(&traj, 10.0, &x0, &u0, &xf, &uf, 1.5e-6);
    // too few time points for a cost
    let cost = quadratic_cost(&sys, Some(&mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap()), Some(&mat(&[&[1.0]]).unwrap()), None, None).unwrap();
    let few = FlatTrajectoryOptions { basis: Some(Arc::new(PolyFamily::new(10, 1.0))), integral_cost: Some(cost), ..Default::default() };
    assert!(msg(point_to_point(fsys.clone(), &t[..2], &x0, &u0, &xf, &uf, &few)).contains("at least three time points"));
    // infeasible constraint
    let tight = FlatTrajectoryOptions { basis: Some(Arc::new(PolyFamily::new(8, 1.0))), trajectory_constraints: vec![input_range_constraint(&sys, &[-0.01], &[0.01]).unwrap()], ..Default::default() };
    let traj = p2p(&x0, &u0, &xf, &uf, &tight).unwrap();
    assert_eq!(traj.success, Some(false));
}

#[test]
fn test_flat_default_output() {
    let car = vehicle_flat();
    let (fwd, rev, upd) = vehicle_parts();
    let plain = flatsys(fwd, rev, Some(upd), None, Params::new(), &IoOptions { inputs: Some(2.into()), outputs: Some(2.into()), states: Some(3.into()), ..Default::default() }).unwrap();
    let (x0, u0, xf, uf) = ([0.0, -2.0, 0.0], [10.0, 0.0], [100.0, 2.0, 0.0], [10.0, 0.0]);
    let o = FlatTrajectoryOptions { basis: Some(Arc::new(PolyFamily::new(6, 1.0))), ..Default::default() };
    let car = Arc::new(car);
    let plain = Arc::new(plain);
    let t1 = point_to_point(car.clone(), &[10.0], &x0, &u0, &xf, &uf, &o).unwrap();
    let t2 = point_to_point(plain.clone(), &[10.0], &x0, &u0, &xf, &uf, &o).unwrap();
    let t = control_rs::linalg::linspace(0.0, 10.0, 10);
    let ((x1, u1), (x2, u2)) = (t1.eval(&t).unwrap(), t2.eval(&t).unwrap());
    for i in 0..3 {
        assert_vec_close(&x1[i], &x2[i], 0.0, 1e-9, "x");
    }
    for i in 0..2 {
        assert_vec_close(&u1[i], &u2[i], 0.0, 1e-9, "u");
    }
    use control_rs::nlsys::{IoResponseOptions, input_output_response};
    let r1 = input_output_response(car.as_ref(), &t, &u1, &x0, &IoResponseOptions::default()).unwrap();
    let r2 = input_output_response(plain.as_ref(), &t, &u1, &x0, &IoResponseOptions::default()).unwrap();
    for i in 0..2 {
        assert_vec_close(&r1.outputs[i], &r2.outputs[i], 0.0, 1.5e-6, "y");
    }
}

/// bspline_test.py::test_double_integrator
#[test]
fn test_bspline_double_integrator() {
    let sys = ss(mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(), mat(&[&[0.0], &[1.0]]).unwrap(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap();
    let fsys: Arc<dyn Flat> = Arc::new(LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap());
    for (xf, uf, tf) in [([1.0, 0.0], [0.0], 2.0), ([0.0, 1.0], [0.0], 3.0), ([1.0, 1.0], [1.0], 4.0)] {
        let basis = Arc::new(BSplineFamily::new(&[0.0, tf / 2.0, tf], &[4], Some(&[2]), None).unwrap());
        let traj = point_to_point(fsys.clone(), &[tf], &[0.0, 0.0], &[0.0], &xf, &uf, &FlatTrajectoryOptions { basis: Some(basis), ..Default::default() }).unwrap();
        check_endpoints(&traj, tf, &[0.0, 0.0], &[0.0], &xf, &uf, 1.5e-6);
        check_simulation(&sys, &traj, tf, &[0.0, 0.0], 1.5e-3, 0.0);
    }
}

/// bspline_test.py::test_kinematic_car and test_kinematic_car_multivar
#[test]
fn test_bspline_kinematic_car() {
    let car = Arc::new(vehicle_flat());
    let (x0, u0, xf, uf) = ([0.0, -2.0, 0.0], [10.0, 0.0], [100.0, 2.0, 0.0], [10.0, 0.0]);
    let bases = [
        BSplineFamily::new(&[0.0, 5.0, 10.0], &[5], Some(&[3]), None).unwrap(),
        BSplineFamily::new(&[0.0, 5.0, 10.0], &[5, 6], Some(&[3, 4]), Some(2)).unwrap(),
    ];
    for b in bases {
        let traj = point_to_point(car.clone(), &[10.0], &x0, &u0, &xf, &uf, &FlatTrajectoryOptions { basis: Some(Arc::new(b)), ..Default::default() }).unwrap();
        check_endpoints(&traj, 10.0, &x0, &u0, &xf, &uf, 1.5e-6);
    }
}

#[test]
fn test_solve_flat_ocp_scalar_timepts() {
    let sys = ss(mat(&[&[-1.0]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap();
    let f: Arc<dyn Flat> = Arc::new(LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap());
    let term: control_rs::optimal::CostFn = Arc::new(|x: &[f64], u: &[f64]| (x[0] - 5.0).powi(2) + u[0] * u[0]);
    let o = FlatTrajectoryOptions { terminal_cost: Some(term), ..Default::default() };
    let t1 = solve_flat_optimal(f.clone(), &[0.0, 1.0], &[23.0], &[0.0], &o).unwrap();
    let t2 = solve_flat_optimal(f, &[1.0], &[23.0], &[0.0], &o).unwrap();
    let te = control_rs::linalg::linspace(0.0, 1.0, 101);
    let (r1, r2) = (t1.response(&te).unwrap(), t2.response(&te).unwrap());
    assert_eq!(r1.states, r2.states);
    assert_eq!(r1.outputs, r2.outputs);
    assert_eq!(r1.inputs, r2.inputs);
}

#[test]
fn test_solve_flat_ocp_errors() {
    let sys = double_integrator();
    let f: Arc<dyn Flat> = Arc::new(LinearFlatSystem::new(&sys, &IoOptions::default()).unwrap());
    let t = control_rs::linalg::linspace(0.0, 10.0, 10);
    let (x0, u0) = ([1.0, 0.0], [0.0]);
    let cost = quadratic_cost(&sys, Some(&mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap()), Some(&mat(&[&[1.0]]).unwrap()), None, None).unwrap();
    let with_cost = FlatTrajectoryOptions { integral_cost: Some(cost.clone()), ..Default::default() };
    let traj = solve_flat_optimal(f.clone(), &t, &x0, &u0, &with_cost).unwrap();
    let (x, u) = traj.eval(&t).unwrap();
    assert_close(x[0][0], 1.0, 0.0, 1.5e-6, "x0");
    assert_close(x[1][0], 0.0, 0.0, 1.5e-6, "x0");
    assert_close(u[0][0], 0.0, 0.0, 1.5e-6, "u0");
    let msg = |r: control_rs::Result<SystemTrajectory>| r.err().map(|e| e.message().to_string()).unwrap_or_default();
    assert!(msg(solve_flat_optimal(f.clone(), &t, &x0, &u0, &Default::default())).contains("cost required"));
    let small = FlatTrajectoryOptions { basis: Some(Arc::new(PolyFamily::new(2, 1.0))), ..with_cost.clone() };
    assert!(msg(solve_flat_optimal(f.clone(), &t, &x0, &u0, &small)).contains("basis set is too small"));
    assert!(msg(solve_flat_optimal(f.clone(), &t, &[0.0; 3], &u0, &with_cost)).contains("Initial state: Wrong shape"));
    assert!(msg(solve_flat_optimal(f, &t, &x0, &[0.0; 3], &with_cost)).contains("Initial input: Wrong shape"));
}
