//! Tests for `optimal` (ports of python-control `optimal_test.py` plus
//! golden fixtures).

mod common;

use std::sync::Arc;

use common::*;
use control_rs::flatsys::BezierFamily;
use control_rs::iosys::{InputOutputSystem, IoOptions, Timebase};
use control_rs::linalg::{Mat, eye, mat};
use control_rs::nlsys::{DynSys, NlDynamics};
use control_rs::optimal::*;
use control_rs::statesp::{StateSpace, ss};

#[test]
fn fixture_quadratic_cost_eval() {
    let fx = fixture("optimal");
    let (inp, exp) = case(&fx, "quadratic_cost_eval");
    let sys = ss(eye(2), mat(&[&[0.0], &[1.0]]).unwrap(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap();
    let cost = quadratic_cost(&sys, Some(&fx_mat(&inp["Q"])), Some(&fx_mat(&inp["R"])), None, None).unwrap();
    assert_close(cost(&vec_f(&inp["x"]), &vec_f(&inp["u"])), num(&exp["cost"]), RTOL, ATOL, "cost");
}

#[test]
fn fixture_solve_optimal_trajectory_lq() {
    let fx = fixture("optimal");
    let (inp, exp) = case(&fx, "solve_optimal_trajectory_lq");
    let sys = fx_ss(&inp["sys"]);
    let cost = quadratic_cost(&sys, Some(&fx_mat(&inp["Q"])), Some(&fx_mat(&inp["R"])), None, None).unwrap();
    let term = quadratic_cost(&sys, Some(&fx_mat(&inp["Qf"])), None, None, None).unwrap();
    let res = solve_optimal_trajectory(
        Arc::new(sys),
        &vec_f(&inp["timepts"]),
        &vec_f(&inp["x0"]),
        cost,
        OcpOptions { terminal_cost: Some(term), ..Default::default() },
    )
    .unwrap();
    assert!(res.success, "{}", res.message);
    assert_eq!(res.success, exp["success"].as_bool().unwrap());
    // scipy BFGS stops at gtol=1e-5; both solutions approximate the same unique optimum
    assert_close(res.cost, num(&exp["cost"]), 1e-7, 1e-9, "cost");
    assert_vec_close(&res.inputs[0], &vec_f(&exp["inputs"]), 0.0, 2e-4, "inputs");
}

#[test]
fn test_finite_horizon_simple() {
    let sys = ss(
        mat(&[&[1.0, 1.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[1.0], &[0.5]]).unwrap(),
        eye(2),
        Mat::zeros(2, 1),
        &IoOptions::dt(Timebase::Discrete(1.0)),
    )
    .unwrap();
    let cons = vec![TrajectoryConstraint::Linear { a: eye(3), lb: vec![-5.0, -5.0, -1.0], ub: vec![5.0, 5.0, 1.0] }];
    let cost = quadratic_cost(&sys, Some(&eye(2)), Some(&eye(1)), None, None).unwrap();
    let res = solve_optimal_trajectory(
        Arc::new(sys),
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        &[4.0, 0.0],
        cost.clone(),
        OcpOptions { trajectory_constraints: cons, terminal_cost: Some(cost), ..Default::default() },
    )
    .unwrap();
    assert!(res.success, "{}", res.message);
    // python checks decimal=4
    assert_vec_close(&res.inputs[0], &[-1.0, -1.0, 0.1393, 0.3361, 0.0], 0.0, 1e-4, "u");
    assert_close(res.cost, 32.4898, 1e-5, 0.0, "cost");
}

fn integrator2(dt: Timebase) -> StateSpace {
    ss(if dt == Timebase::Continuous { Mat::zeros(2, 2) } else { eye(2) }, eye(2), eye(2), Mat::zeros(2, 2), &IoOptions::dt(dt)).unwrap()
}

#[test]
fn test_terminal_constraints_discrete() {
    let sys = integrator2(Timebase::Discrete(1.0));
    let cost = quadratic_cost(&sys, Some(&Mat::zeros(2, 2)), Some(&eye(2)), None, None).unwrap();
    let final_point = vec![state_range_constraint(&sys, &[0.0, 0.0], &[0.0, 0.0]).unwrap()];
    let ocp = Arc::new(
        OptimalControlProblem::new(Arc::new(sys.clone()), &[0.0, 1.0, 2.0], cost, OcpOptions { terminal_constraints: final_point.clone(), ..Default::default() }).unwrap(),
    );
    let res = ocp.compute_trajectory(&[4.0, 3.0], None).unwrap();
    assert!(res.success, "{}", res.message);
    assert_vec_close(&[res.states[0][2], res.states[1][2]], &[0.0, 0.0], 0.0, 1e-4, "final state");
    // straight line: u = -x0/Tf on the first two steps
    assert_vec_close(&res.inputs[0][..2], &[-2.0, -2.0], 0.0, 1e-4, "u0");
    assert_vec_close(&res.inputs[1][..2], &[-1.5, -1.5], 0.0, 1e-4, "u1");

    // same answer with a Bezier basis
    let cost = quadratic_cost(&sys, Some(&Mat::zeros(2, 2)), Some(&eye(2)), None, None).unwrap();
    let res2 = solve_optimal_trajectory(
        Arc::new(sys.clone()),
        &[0.0, 1.0, 2.0],
        &[4.0, 3.0],
        cost.clone(),
        OcpOptions { terminal_constraints: final_point.clone(), basis: Some(Arc::new(BezierFamily::new(8, 2.0))), ..Default::default() },
    )
    .unwrap();
    assert_vec_close(&res2.inputs[0][..2], &res.inputs[0][..2], 0.0, 1e-2, "basis u0");

    // input bounds make the problem infeasible from far away
    let ocp = Arc::new(
        OptimalControlProblem::new(
            Arc::new(sys.clone()),
            &[0.0, 1.0, 2.0],
            cost,
            OcpOptions {
                trajectory_constraints: vec![input_range_constraint(&sys, &[-1.0, -1.0], &[1.0, 1.0]).unwrap()],
                terminal_constraints: final_point,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let res = ocp.compute_trajectory(&[10.0, 3.0], None).unwrap();
    assert!(!res.success);
}

#[test]
fn test_equality_constraints_continuous() {
    let sys = integrator2(Timebase::Continuous);
    let cost = quadratic_cost(&sys, Some(&Mat::zeros(2, 2)), Some(&eye(2)), None, None).unwrap();
    let lin = vec![state_range_constraint(&sys, &[0.0, 0.0], &[0.0, 0.0]).unwrap()];
    let nl = vec![TrajectoryConstraint::Nonlinear { fun: Arc::new(|x: &[f64], _u: &[f64]| x.to_vec()), lb: vec![0.0, 0.0], ub: vec![0.0, 0.0] }];
    let mut out = vec![];
    for tc in [lin, nl] {
        let ocp = Arc::new(
            OptimalControlProblem::new(Arc::new(sys.clone()), &[0.0, 1.0, 2.0], cost.clone(), OcpOptions { terminal_constraints: tc, ..Default::default() }).unwrap(),
        );
        let res = ocp.compute_trajectory(&[4.0, 3.0], None).unwrap();
        assert!(res.success, "{}", res.message);
        assert_vec_close(&[res.states[0][2], res.states[1][2]], &[0.0, 0.0], 0.0, 1e-4, "final");
        out.push(res);
    }
    assert_vec_close(&out[0].inputs.concat(), &out[1].inputs.concat(), 0.0, 1e-6, "same inputs");
}

#[test]
fn test_continuous_lqr_collocation() {
    let sys = ss(mat(&[&[0.0, 1.0], &[-0.1, -0.01]]).unwrap(), mat(&[&[0.0], &[1.0]]).unwrap(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::default()).unwrap();
    let r = Mat::from_fn(1, 1, |_, _| 10.0);
    let s = control_rs::mateqn::care(sys.a.as_ref(), sys.b.as_ref(), eye(2).as_ref(), Some(r.as_ref()), None, None, &Default::default()).unwrap().0;
    let traj = quadratic_cost(&sys, Some(&eye(2)), Some(&r), None, None).unwrap();
    let term = quadratic_cost(&sys, Some(&s), None, None, None).unwrap();
    let cons = vec![input_range_constraint(&sys, &[-1.0], &[1.0]).unwrap()];
    let timepts = control_rs::linalg::linspace(0.0, 10.0, 10);
    let res = solve_optimal_trajectory(
        Arc::new(sys),
        &timepts,
        &[1.0, 1.0],
        traj,
        OcpOptions { trajectory_constraints: cons, terminal_cost: Some(term), ..Default::default() },
    )
    .unwrap();
    assert!(res.success, "{}", res.message);
    let x0s = [1.0, 1.0];
    let xsx: f64 = (0..2).map(|i| (0..2).map(|j| x0s[i] * s[(i, j)] * x0s[j]).sum::<f64>()).sum();
    assert!(res.cost / xsx < 1.2);
}

#[test]
fn test_mpc_iosystem() {
    let sys = ss(mat(&[&[1.0, 1.0], &[0.0, 1.0]]).unwrap(), mat(&[&[1.0], &[0.5]]).unwrap(), eye(2), Mat::zeros(2, 1), &IoOptions::dt(Timebase::Discrete(1.0))).unwrap();
    let cost = quadratic_cost(&sys, Some(&eye(2)), Some(&eye(1)), None, None).unwrap();
    let ctrl = create_mpc_iosystem(
        Arc::new(sys.clone()),
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        cost.clone(),
        OcpOptions { terminal_cost: Some(cost), trajectory_constraints: vec![input_range_constraint(&sys, &[-1.0], &[1.0]).unwrap()], ..Default::default() },
        &IoOptions::default(),
    )
    .unwrap();
    assert_eq!(ctrl.nstates(), 5);
    assert_eq!(ctrl.ninputs(), 2);
    let u = ctrl.nl_output(0.0, &[0.0; 5], &[4.0, 0.0], None).unwrap();
    assert_close(u[0], -1.0, 0.0, 1e-4, "saturated first input");
    let ct_sys: DynSys = Arc::new(integrator2(Timebase::Continuous));
    let c2 = quadratic_cost(ct_sys.as_ref(), Some(&eye(2)), Some(&eye(2)), None, None).unwrap();
    assert!(create_mpc_iosystem(ct_sys, &[0.0, 1.0], c2, OcpOptions::default(), &IoOptions::default()).is_err());
}

#[test]
fn test_constraint_constructor_errors() {
    let sys = integrator2(Timebase::Continuous);
    assert!(state_poly_constraint(&sys, &eye(3), &[0.0; 3]).is_err());
    assert!(state_poly_constraint(&sys, &eye(2), &[0.0; 3]).is_err());
    assert!(state_range_constraint(&sys, &[0.0], &[0.0, 0.0]).is_err());
    assert!(input_poly_constraint(&sys, &eye(3), &[0.0; 3]).is_err());
    assert!(input_range_constraint(&sys, &[0.0; 3], &[0.0; 3]).is_err());
    assert!(output_poly_constraint(Arc::new(sys.clone()), &eye(3), &[0.0; 3]).is_err());
    assert!(output_range_constraint(Arc::new(sys.clone()), &[0.0], &[0.0]).is_err());
    assert!(quadratic_cost(&sys, Some(&eye(3)), None, None, None).is_err());
    assert!(disturbance_range_constraint(&sys, &[0.0], &[0.0, 1.0]).is_err());
    let c = output_range_constraint(Arc::new(sys.clone()), &[-1.0, -1.0], &[1.0, 1.0]).unwrap();
    let TrajectoryConstraint::Nonlinear { fun, .. } = c else { panic!() };
    assert_eq!(fun(&[0.5, 0.25], &[0.0, 0.0]), vec![0.5, 0.25]);
}

#[test]
fn test_optimal_estimation_discrete() {
    // x+ = 0.9 x + v, y = x + w; noiseless data from x0 = 1
    let sys = ss(mat(&[&[0.9]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::dt(Timebase::Discrete(1.0))).unwrap();
    let timepts: Vec<f64> = (0..6).map(f64::from).collect();
    let y: Vec<f64> = timepts.iter().map(|&k| 0.9f64.powf(k)).collect();
    let cost = gaussian_likelihood_cost(&sys, Some(&eye(1)), Some(&Mat::from_fn(1, 1, |_, _| 0.01))).unwrap();
    let res = solve_optimal_estimate(Arc::new(sys), &timepts, &[y.clone()], &[], cost, None, vec![], None).unwrap();
    assert!(res.success);
    assert_vec_close(&res.states[0], &y, 0.0, 1e-4, "xhat");
}

#[test]
fn test_discrete_lqr() {
    let a = mat(&[&[0.5403, -0.8415], &[0.8415, 0.5403]]).unwrap();
    let b = mat(&[&[-0.4597], &[0.8415]]).unwrap();
    let sys = ss(a.clone(), b.clone(), mat(&[&[1.0, 0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), &IoOptions::dt(Timebase::Discrete(1.0))).unwrap();
    let r = Mat::from_fn(1, 1, |_, _| 1.0);
    let (k, s, _) = control_rs::statefbk::dlqr(a.as_ref(), b.as_ref(), eye(2).as_ref(), r.as_ref(), None, &Default::default()).unwrap();
    let integral = quadratic_cost(&sys, Some(&eye(2)), Some(&r), None, None).unwrap();
    let terminal = quadratic_cost(&sys, Some(&s), None, None, None).unwrap();
    // LQR closed-loop trajectory from x0 = (1, 1)
    let time = [0.0, 1.0, 2.0, 3.0, 4.0];
    let acl = &a - &b * &k;
    let mut x = vec![mat(&[&[1.0], &[1.0]]).unwrap()];
    for _ in 1..time.len() {
        let nx = &acl * x.last().unwrap();
        x.push(nx);
    }
    let lqr_u: Vec<f64> = x.iter().map(|xi| -(&k * xi)[(0, 0)]).collect();
    let guess = InitialGuess { inputs: Some(vec![lqr_u.clone()]), states: None };
    let ocp = Arc::new(
        OptimalControlProblem::new(Arc::new(sys.clone()), &time, integral.clone(), OcpOptions { terminal_cost: Some(terminal.clone()), initial_guess: guess.clone(), ..Default::default() }).unwrap(),
    );
    let res1 = ocp.compute_trajectory(&[1.0, 1.0], None).unwrap();
    // python: assert_almost_equal (decimal=7)
    assert_vec_close(&res1.inputs[0], &lqr_u, 0.0, 1e-6, "u");
    for i in 0..2 {
        let xs: Vec<f64> = x.iter().map(|xi| xi[(i, 0)]).collect();
        assert_vec_close(&res1.states[i], &xs, 0.0, 1e-6, "x");
    }
    // input constraint changes the answer
    let cons = vec![TrajectoryConstraint::Linear { a: eye(3), lb: vec![-5.0, -5.0, -0.5], ub: vec![5.0, 5.0, 0.5] }];
    let res2 = solve_optimal_trajectory(
        Arc::new(sys),
        &time,
        &[1.0, 1.0],
        integral,
        OcpOptions { trajectory_constraints: cons, terminal_cost: Some(terminal), initial_guess: guess, ..Default::default() },
    )
    .unwrap();
    assert!(res1.inputs[0].iter().zip(&res2.inputs[0]).any(|(p, q)| (p - q).abs() > 0.1));
}

#[test]
fn test_optimal_basis_simple() {
    use control_rs::flatsys::{BSplineFamily, BasisFamily, PolyFamily};
    let sys = ss(mat(&[&[1.0, 1.0], &[0.0, 1.0]]).unwrap(), mat(&[&[1.0], &[0.5]]).unwrap(), eye(2), Mat::zeros(2, 1), &IoOptions::dt(Timebase::Discrete(1.0))).unwrap();
    let cons = vec![TrajectoryConstraint::Linear { a: eye(3), lb: vec![-5.0, -5.0, -1.0], ub: vec![5.0, 5.0, 1.0] }];
    let cost = quadratic_cost(&sys, Some(&eye(2)), Some(&eye(1)), None, None).unwrap();
    let time = [0.0, 1.0, 2.0, 3.0, 4.0];
    let bases: Vec<Arc<dyn BasisFamily>> = vec![
        Arc::new(PolyFamily::new(4, 1.0)),
        Arc::new(PolyFamily::new(6, 1.0)),
        Arc::new(BezierFamily::new(4, 1.0)),
        Arc::new(BSplineFamily::new(&[0.0, 4.0, 8.0], &[6], None, None).unwrap()),
    ];
    for basis in bases {
        let solve = |guess: InitialGuess| {
            solve_optimal_trajectory(
                Arc::new(sys.clone()),
                &time,
                &[4.0, 0.0],
                cost.clone(),
                OcpOptions { trajectory_constraints: cons.clone(), terminal_cost: Some(cost.clone()), basis: Some(basis.clone()), initial_guess: guess, ..Default::default() },
            )
            .unwrap()
        };
        let res1 = solve(InitialGuess::default());
        assert!(res1.success, "{}", res1.message);
        assert!(res1.states[0].iter().chain(&res1.states[1]).all(|v| v.abs() < 5.0 + 1e-6));
        assert!(res1.inputs[0].iter().all(|v| v.abs() < 1.0 + 1e-6));
        let g: Vec<f64> = res1.inputs[0].iter().map(|v| 0.99 * v).collect();
        let res2 = solve(InitialGuess { inputs: Some(vec![g]), states: None });
        assert!(res2.success, "{}", res2.message);
        for (p, q) in res2.inputs[0].iter().zip(&res1.inputs[0]) {
            assert!((p - q).abs() <= 0.01 + 0.01 * q.abs(), "{p} vs {q}");
        }
    }
}

#[test]
fn test_mpc_iosystem_rename() {
    let sys = ss(mat(&[&[1.0, 1.0], &[0.0, 1.0]]).unwrap(), mat(&[&[0.0], &[1.0]]).unwrap(), eye(2), Mat::zeros(2, 1), &IoOptions::dt(Timebase::Discrete(1.0))).unwrap();
    let cost = quadratic_cost(&sys, Some(&eye(2)), Some(&eye(1)), None, None).unwrap();
    let timepts = [0.0, 1.0, 2.0, 3.0, 4.0];
    let mpc = create_mpc_iosystem(Arc::new(sys.clone()), &timepts, cost.clone(), OcpOptions::default(), &IoOptions::default()).unwrap();
    assert_eq!(mpc.input_labels(), sys.state_labels());
    assert_eq!(mpc.output_labels(), sys.input_labels());
    let states: Vec<String> = (0..5).map(|i| format!("x_[{i}]")).collect();
    let o = IoOptions {
        inputs: Some(vec!["x1".to_string(), "x2".to_string()].into()),
        outputs: Some(vec!["u".to_string()].into()),
        states: Some(states.clone().into()),
        name: Some("mpc_relabeled".into()),
        ..Default::default()
    };
    let m2 = create_mpc_iosystem(Arc::new(sys), &timepts, cost, OcpOptions::default(), &o).unwrap();
    assert_eq!(m2.input_labels(), ["x1", "x2"]);
    assert_eq!(m2.output_labels(), ["u"]);
    assert_eq!(m2.state_labels(), states.as_slice());
    assert_eq!(m2.name(), "mpc_relabeled");
}

#[test]
fn test_constraint_specification() {
    let sys = ss(mat(&[&[1.0, 1.0], &[0.0, 1.0]]).unwrap(), mat(&[&[1.0], &[0.5]]).unwrap(), eye(2), Mat::zeros(2, 1), &IoOptions::dt(Timebase::Discrete(1.0))).unwrap();
    let ds: DynSys = Arc::new(sys.clone());
    let pm1 = mat(&[&[1.0], &[-1.0]]).unwrap();
    let box4 = mat(&[&[1.0, 0.0], &[0.0, 1.0], &[-1.0, 0.0], &[0.0, -1.0]]).unwrap();
    let lists: Vec<Vec<TrajectoryConstraint>> = vec![
        vec![TrajectoryConstraint::Linear { a: eye(3), lb: vec![-5.0, -5.0, -1.0], ub: vec![5.0, 5.0, 1.0] }],
        vec![state_range_constraint(&sys, &[-5.0, -5.0], &[5.0, 5.0]).unwrap(), input_range_constraint(&sys, &[-1.0], &[1.0]).unwrap()],
        vec![state_range_constraint(&sys, &[-5.0, -5.0], &[5.0, 5.0]).unwrap(), input_poly_constraint(&sys, &pm1, &[1.0, 1.0]).unwrap()],
        vec![state_poly_constraint(&sys, &box4, &[5.0; 4]).unwrap(), input_poly_constraint(&sys, &pm1, &[1.0, 1.0]).unwrap()],
        vec![output_range_constraint(ds.clone(), &[-5.0, -5.0], &[5.0, 5.0]).unwrap(), input_poly_constraint(&sys, &pm1, &[1.0, 1.0]).unwrap()],
        vec![output_poly_constraint(ds.clone(), &box4, &[5.0; 4]).unwrap(), input_poly_constraint(&sys, &pm1, &[1.0, 1.0]).unwrap()],
        vec![TrajectoryConstraint::Nonlinear { fun: Arc::new(|x: &[f64], u: &[f64]| vec![x[0], x[1], u[0]]), lb: vec![-5.0, -5.0, -1.0], ub: vec![5.0, 5.0, 1.0] }],
    ];
    let cost = quadratic_cost(&sys, Some(&eye(2)), Some(&eye(1)), None, None).unwrap();
    for (k, cons) in lists.into_iter().enumerate() {
        let ocp = Arc::new(
            OptimalControlProblem::new(ds.clone(), &[0.0, 1.0, 2.0, 3.0, 4.0], cost.clone(), OcpOptions { trajectory_constraints: cons, terminal_cost: Some(cost.clone()), ..Default::default() }).unwrap(),
        );
        let res = ocp.compute_trajectory(&[4.0, 0.0], None).unwrap();
        // python: decimal=3 against the MPT3 solution
        assert_vec_close(&res.inputs[0], &[-1.0, -1.0, 0.1393, 0.3361, 0.0], 0.0, 1.5e-3, &format!("case {k}"));
    }
}
