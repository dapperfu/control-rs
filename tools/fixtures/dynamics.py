"""Fixture cases for timeresp, nlsys, phaseplot, optimal and flatsys."""
import numpy as np

import control as ct
import control.flatsys as fs
import control.optimal as opt

from .common import Fixture, siso_ss, siso_tf, stable_ss

T = np.linspace(0, 5, 51)


def timeresp():
    fx = Fixture("timeresp")
    s, g = stable_ss(), siso_tf()
    for name, sys in [("ss", s), ("tf", g)]:
        r = ct.step_response(sys, T=T)
        fx.add(f"step_response_{name}", {"sys": sys, "T": T},
               {"t": r.time, "y": r.outputs})
        r = ct.impulse_response(sys, T=T)
        fx.add(f"impulse_response_{name}", {"sys": sys, "T": T},
               {"t": r.time, "y": r.outputs})
    r = ct.initial_response(s, T=T, X0=[1., -1.])
    fx.add("initial_response_ss", {"sys": s, "T": T, "X0": [1., -1.]},
           {"y": r.outputs, "x": r.states})
    U = np.sin(T)
    r = ct.forced_response(s, T=T, U=U, X0=[0.5, 0.])
    fx.add("forced_response_ss", {"sys": s, "T": T, "U": U,
                                  "X0": [0.5, 0.]},
           {"y": r.outputs, "x": r.states})
    d = ct.sample_system(s, 0.1)
    Td = np.arange(0, 3.05, 0.1)
    r = ct.forced_response(d, T=Td, U=np.ones_like(Td))
    fx.add("forced_response_discrete", {"sys": d, "T": Td,
                                        "U": np.ones_like(Td)},
           {"y": r.outputs, "x": r.states})
    r = ct.step_response(d, T=Td)
    fx.add("step_response_discrete", {"sys": d, "T": Td}, {"y": r.outputs})
    r = ct.step_response(siso_ss())
    fx.add("step_response_auto_time_unstable", {"sys": siso_ss()},
           {"t": r.time})
    r = ct.step_response(g)
    fx.add("step_response_auto_time_tf", {"sys": g},
           {"t": r.time, "y": r.outputs})
    # step_info cases from timeresp_test.py
    for name, sys in [("tf_2nd", ct.tf([1.], [1., 0.6, 1.])),
                      ("tf_siso", g),
                      ("tf_nonmin", ct.tf([-1., 1.], [1., 2., 1.]))]:
        info = ct.step_info(sys)
        fx.add(f"step_info_{name}", {"sys": sys}, info)
    yd = ct.step_response(ct.tf([1.], [1., 0.6, 1.]), T=T)
    fx.add("step_info_data", {"y": yd.outputs, "T": T},
           ct.step_info(yd.outputs, T))
    return fx


def nlsys():
    fx = Fixture("nlsys")

    def upd(t, x, u, params):
        return np.array([x[1], -params.get("k", 1.) * np.sin(x[0])
                         - 0.5 * x[1] + u[0]])

    pend = ct.nlsys(upd, None, inputs=1, states=2, params={"k": 1.})
    Tn = np.linspace(0, 5, 26)
    r = ct.input_output_response(pend, Tn, 0., X0=[1., 0.],
                                 solve_ivp_kwargs={"rtol": 1e-9,
                                                   "atol": 1e-12})
    fx.add("pendulum_free_tight",
           {"T": Tn, "X0": [1., 0.], "k": 1., "damping": 0.5,
            "rtol": 1e-9, "atol": 1e-12}, {"x": r.states})
    xe, ue = ct.find_operating_point(pend, [0.5, 0.], 0.)
    fx.add("find_eqpt_pendulum", {"x0": [0.5, 0.], "u0": 0.},
           {"xe": xe, "ue": ue})
    lin = ct.linearize(pend, [0., 0.], [0.])
    fx.add("linearize_pendulum", {"xeq": [0., 0.], "ueq": [0.]},
           {"sys": lin})
    s = stable_ss()
    io = ct.ss(s.A, s.B, s.C, s.D)
    r = ct.input_output_response(io, T, np.ones_like(T), X0=[0., 0.])
    fx.add("input_output_response_linear", {"sys": io, "T": T, "U": 1.0},
           {"y": r.outputs})
    return fx


def phaseplot():
    fx = Fixture("phaseplot")
    fx.add("boxgrid", {"x": [0., 1., 3], "y": [-1., 1., 3]},
           {"points": ct.phaseplot.boxgrid([0., 1., 3], [-1., 1., 3])})
    fx.add("meshgrid", {"x": [0., 1., 3], "y": [-1., 1., 3]},
           {"points": ct.phaseplot.meshgrid([0., 1., 3], [-1., 1., 3])})
    fx.add("circlegrid", {"centers": [[0., 0.]], "radius": 1., "num": 4},
           {"points": ct.phaseplot.circlegrid([[0., 0.]], 1., 4)})
    return fx


def optimal():
    fx = Fixture("optimal")
    sys = ct.sample_system(stable_ss(), 0.1)
    Q, R = np.eye(2), np.eye(1)
    cost = opt.quadratic_cost(sys, Q, R)
    fx.add("quadratic_cost_eval",
           {"Q": Q, "R": R, "x": [1., 2.], "u": [0.5]},
           {"cost": cost(np.array([1., 2.]), np.array([0.5]))})
    # Unconstrained finite-horizon LQ: optimum is well defined.
    timepts = np.arange(0, 1.01, 0.1)
    res = opt.solve_optimal_trajectory(
        sys, timepts, [1., 0.], cost,
        terminal_cost=opt.quadratic_cost(sys, 10 * Q, None),
        print_summary=False)
    fx.add("solve_optimal_trajectory_lq",
           {"sys": sys, "timepts": timepts, "x0": [1., 0.], "Q": Q,
            "R": R, "Qf": 10 * Q},
           {"cost": res.cost, "inputs": res.inputs, "success": res.success})
    return fx


def flatsys():
    fx = Fixture("flatsys")
    t = np.array([0., 0.3, 0.7, 1.])
    for name, basis in [("poly4", fs.PolyFamily(4)),
                        ("bezier4", fs.BezierFamily(4, 2.)),
                        ("bspline", fs.BSplineFamily([0., 0.5, 1.], 4))]:
        vals = [[basis.eval_deriv(i, k, ti) for ti in t]
                for i in range(basis.N) for k in range(3)]
        fx.add(f"basis_{name}", {"t": t, "N": basis.N},
               {"eval_deriv_i_k_t": np.array(vals)})
    sys = ct.ss([[0., 1.], [0., 0.]], [[0.], [1.]], [[1., 0.]], [[0.]])
    fsys = fs.LinearFlatSystem(sys)
    x0, xf = [0., 0.], [1., 0.]
    traj = fs.point_to_point(fsys, 1., x0, 0., xf, 0.,
                             basis=fs.PolyFamily(6))
    x, u = traj.eval(t)
    fx.add("point_to_point_double_integrator",
           {"sys": sys, "Tf": 1., "x0": x0, "xf": xf, "basis": "poly6",
            "t": t}, {"x": x, "u": u})
    return fx


ALL = [timeresp, nlsys, phaseplot, optimal, flatsys]
