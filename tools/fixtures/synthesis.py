"""Fixture cases for statefbk, robust, passivity, sysnorm and stochsys."""
import numpy as np

import control as ct

from .common import Fixture, stable_ss

A = np.array([[0., 1.], [-2., -3.]])
B = np.array([[0.], [1.]])
C = np.array([[1., 0.]])


def statefbk():
    fx = Fixture("statefbk")
    # statefbk_test.py
    Am = np.array([[1., 2.], [3., 4.]])
    Bm = np.array([[5.], [7.]])
    Cm = np.array([[6., 8.]])
    fx.add("ctrb_siso", {"A": Am, "B": Bm}, {"Wc": ct.ctrb(Am, Bm)})
    fx.add("obsv_siso", {"A": Am, "C": Cm}, {"Wo": ct.obsv(Am, Cm)})
    A3 = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
    B3 = np.array([[5., 6.], [7., 8.], [9., 10.]])
    fx.add("ctrb_mimo", {"A": A3, "B": B3}, {"Wc": ct.ctrb(A3, B3)})
    fx.add("ctrb_t2", {"A": A3, "B": B3, "t": 2},
           {"Wc": ct.ctrb(A3, B3, t=2)})
    fx.add("obsv_mimo", {"A": A3, "C": B3.T}, {"Wo": ct.obsv(A3, B3.T)})
    sys = ct.ss([[1., -2.], [3., -4.]],
                [[5., 6.], [7., 8.]], [[4., 5.], [6., 7.]],
                [[13., 14.], [15., 16.]])
    fx.add("gram_c", {"sys": sys, "type": "c"},
           lambda: {"W": ct.gram(sys, "c")})
    fx.add("gram_o", {"sys": sys, "type": "o"},
           lambda: {"W": ct.gram(sys, "o")})
    fx.add("gram_cf", {"sys": sys, "type": "cf"},
           lambda: {"W": ct.gram(sys, "cf")})
    fx.add("gram_of", {"sys": sys, "type": "of"},
           lambda: {"W": ct.gram(sys, "of")})
    # scipy reference for the gramians when slycot is absent.
    import scipy.linalg as sl
    Wc = sl.solve_continuous_lyapunov(sys.A, -sys.B @ sys.B.T)
    Wo = sl.solve_continuous_lyapunov(sys.A.T, -sys.C.T @ sys.C)
    fx.add("gram_c_reference", {"sys": sys, "type": "c"}, {"W": Wc})
    fx.add("gram_o_reference", {"sys": sys, "type": "o"}, {"W": Wo})
    fx.add("gram_cf_reference", {"sys": sys, "type": "cf"},
           {"W": np.linalg.cholesky(Wc).T})
    fx.add("gram_of_reference", {"sys": sys, "type": "of"},
           {"W": np.linalg.cholesky(Wo).T})
    p = [-5., -6.]
    K = ct.place(A, B, p)
    fx.add("place_siso", {"A": A, "B": B, "p": p},
           {"K": K, "poles": np.sort_complex(np.linalg.eigvals(A - B @ K))})
    A4 = np.array([[1.380, -0.2077, 6.715, -5.676],
                   [-0.5814, -4.290, 0, 0.6750],
                   [1.067, 4.273, -6.654, 5.893],
                   [0.0480, 4.273, 1.343, -2.104]])
    B4 = np.array([[0, 5.679], [1.136, 1.136], [0, 0], [-3.146, 0]])
    p4 = [-0.5 + 1j, -0.5 - 1j, -5.0566, -8.6659]
    K = ct.place(A4, B4, p4)
    fx.add("place_mimo", {"A": A4, "B": B4, "p": p4},
           {"poles": np.sort_complex(np.linalg.eigvals(A4 - B4 @ K))})
    fx.add("place_acker", {"A": A, "B": B, "p": p},
           {"K": ct.place_acker(A, B, p)})
    fx.add("place_varga", {"A": A, "B": B, "p": p},
           lambda: {"K": ct.place_varga(A, B, p)})
    Q, R = np.eye(2), np.eye(1)
    K, S, E = ct.lqr(A, B, Q, R)
    fx.add("lqr", {"A": A, "B": B, "Q": Q, "R": R},
           {"K": K, "S": S, "E": np.sort_complex(E)})
    N = np.array([[0.1], [0.]])
    K, S, E = ct.lqr(A, B, Q, R, N)
    fx.add("lqr_cross", {"A": A, "B": B, "Q": Q, "R": R, "N": N},
           {"K": K, "S": S, "E": np.sort_complex(E)})
    Ad = np.array([[1., 0.1], [0., 1.]])
    Bd = np.array([[0.005], [0.1]])
    K, S, E = ct.dlqr(Ad, Bd, Q, R)
    fx.add("dlqr", {"A": Ad, "B": Bd, "Q": Q, "R": R},
           {"K": K, "S": S, "E": np.sort_complex(E)})
    sys = ct.ss(A, B, np.eye(2), 0)
    K, _, _ = ct.lqr(sys, Q, R)
    ctrl, clsys = ct.create_statefbk_iosystem(sys, K)
    fx.add("create_statefbk_iosystem_linear", {"sys": sys, "K": K},
           {"clsys": ct.ss(clsys), "ctrl": ct.ss(ctrl)})
    return fx


def robust():
    fx = Fixture("robust")
    g = ct.tf([11.], [1., 1.]) * ct.tf([1.], [1., 2.])
    w1 = ct.tf([1., 1.], [10., 1.])
    w2 = ct.tf([2.], [1.])
    w3 = ct.tf([1., 0.5], [0.1, 1.])
    fx.add("augw_w1", {"g": ct.ss(g), "w1": ct.ss(w1)},
           {"P": ct.augw(ct.ss(g), ct.ss(w1))})
    fx.add("augw_w1_w2_w3", {"g": ct.ss(g), "w1": ct.ss(w1),
                             "w2": ct.ss(w2), "w3": ct.ss(w3)},
           lambda: {"P": ct.augw(ct.ss(g), ct.ss(w1), ct.ss(w2), ct.ss(w3))})
    P = ct.augw(ct.ss(g), ct.ss(w1), ct.ss(w2))
    fx.add("hinfsyn", {"P": P, "nmeas": 1, "ncon": 1},
           lambda: dict(zip(["K", "CL", "gam", "rcond"],
                            ct.hinfsyn(P, 1, 1))))
    fx.add("h2syn", {"P": P, "nmeas": 1, "ncon": 1},
           lambda: {"K": ct.h2syn(P, 1, 1)})
    fx.add("mixsyn", {"g": ct.ss(g), "w1": ct.ss(w1), "w2": ct.ss(w2)},
           lambda: dict(zip(["K", "CL", "info"],
                            ct.mixsyn(ct.ss(g), ct.ss(w1), ct.ss(w2)))))
    return fx


def passivity():
    fx = Fixture("passivity")
    # passivity_test.py: needs cvxopt; record only inputs + python verdicts.
    sys = ct.ss([[-2.]], [[1.]], [[1.]], [[1.]])
    fx.add("ispassive_simple", {"sys": sys},
           lambda: {"value": ct.ispassive(sys)})
    fx.add("get_output_fb_index", {"sys": sys},
           lambda: {"value": ct.get_output_fb_index(sys)})
    fx.add("get_input_ff_index", {"sys": sys},
           lambda: {"value": ct.get_input_ff_index(sys)})
    # Hand-derived verdicts (positive-real check), independent of cvxopt.
    fx.add("ispassive_analytic_true", {"sys": sys}, {"value": True})
    bad = ct.ss([[-2.]], [[1.]], [[1.]], [[-1.]])
    fx.add("ispassive_analytic_false", {"sys": bad}, {"value": False})
    return fx


def sysnorm():
    fx = Fixture("sysnorm")
    # sysnorm_test.py; p=inf values are the MATLAB references quoted there
    # because python-control needs slycot for the H-infinity norm.
    s = ct.tf("s")
    g1 = 1 / (s + 1)
    g4 = ct.ss([[-1.017041847539126, -0.224182952826418, 0.042538079149249],
                [-0.310374015319095, -0.516461581407780, -0.119195790221750],
                [-1.452723568727942, 1.7995860837102088, -1.491935830615152]],
               [[0.312858596637428, -0.164879019209038],
                [-0.864879917324456, 0.627707287528727],
                [-0.030051296196269, 1.093265669039484]],
               [[1.109273297614398, 0.077359091130425, -1.113500741486764],
                [-0.863652821988714, -1.214117043615409, -0.006849328103348]],
               np.zeros((2, 2)))
    cases = [("first_order", g1, 1.0),
             ("first_order_discrete", ct.sample_system(g1, 0.1), 1.0),
             ("unstable", 1 / (1 - s), 1.0),
             ("imag_poles", 1 / (s ** 2 + 1), np.inf),
             ("mimo3", g4, 4.276759162964244),
             ("mimo3_discrete", ct.sample_system(g4, 0.1),
              4.276759162964228)]
    for name, sys, hinf in cases:
        fx.add(f"system_norm_{name}_2", {"sys": sys, "p": 2},
               {"norm": ct.system_norm(sys, p=2, print_warning=False)})
        fx.add(f"system_norm_{name}_inf", {"sys": sys, "p": "inf"},
               {"norm": hinf})
    return fx


def stochsys():
    fx = Fixture("stochsys")
    # stochsys_test.py lqe examples
    Ae = np.array([[-2., 1.], [0., -1.]])
    G = np.array([[1.], [1.]])
    Ce = np.array([[1., 0.]])
    QN = np.array([[1.]])
    RN = np.array([[0.1]])
    L, P, E = ct.lqe(Ae, G, Ce, QN, RN)
    fx.add("lqe", {"A": Ae, "G": G, "C": Ce, "QN": QN, "RN": RN},
           {"L": L, "P": P, "E": np.sort_complex(E)})
    Ad = np.array([[0.9, 0.1], [0., 0.8]])
    L, P, E = ct.dlqe(Ad, G, Ce, QN, RN)
    fx.add("dlqe", {"A": Ad, "G": G, "C": Ce, "QN": QN, "RN": RN},
           {"L": L, "P": P, "E": np.sort_complex(E)})
    T = np.linspace(0, 1, 11)
    X = np.sin(T)[np.newaxis, :]
    tau, Rxx = ct.correlation(T, X)
    fx.add("correlation_deterministic", {"T": T, "X": X},
           {"tau": tau, "R": Rxx})
    W = ct.white_noise(np.linspace(0, 1, 101), np.array([[0.1]]))
    fx.add("white_noise_shape", {"T_len": 101, "Q": [[0.1]]},
           {"shape": list(W.shape)})
    return fx


ALL = [statefbk, robust, passivity, sysnorm, stochsys]
