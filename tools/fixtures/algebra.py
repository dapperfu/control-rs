"""Fixture cases for mateqn, bdalg, canonical, modelsimp, dtime and delay."""
import numpy as np

import control as ct

from .common import Fixture, sys322, siso_ss, siso_tf, stable_ss

A2 = np.array([[1., -2.], [-3., -4.]])
A2S = np.array([[-1., 1.], [-2., -3.]])


def mateqn():
    fx = Fixture("mateqn")
    Q = np.eye(2)
    # From mateqn_test.py
    A = np.array([[-1., 1.], [-1., 0.]])
    fx.add("lyap_simple", {"A": A, "Q": Q}, {"X": ct.lyap(A, Q)})
    A = np.array([[1., 2.], [-3., -4.]])
    Qn = np.array([[3., 1.], [1., 1.]])
    fx.add("lyap_n", {"A": A, "Q": Qn}, {"X": ct.lyap(A, Qn)})
    Ab = np.array([[2., 1.], [-1., -1.]])
    C = np.array([[1., 0.], [2., 1.]])
    fx.add("lyap_sylvester", {"A": Ab, "Q": np.array([[1., 2.], [3., 4.]]),
                            "C": C},
        lambda: {"X": ct.lyap(Ab, np.array([[1., 2.], [3., 4.]]), C)})
    Ad = np.array([[-0.6, 0.], [-0.1, -0.4]])
    fx.add("dlyap_simple", {"A": Ad, "Q": Q}, {"X": ct.dlyap(Ad, Q)})
    Qd = np.array([[1., 0.], [0., 3.]])
    fx.add("dlyap_n", {"A": Ad, "Q": Qd}, {"X": ct.dlyap(Ad, Qd)})
    A = np.array([[-2., -1.], [-1., -1.]])
    B = np.array([[1.], [0.]])
    Q = np.array([[0., 0.], [0., 1.]])
    R = np.array([[1.]])
    X, L, G = ct.care(A, B, Q, R)
    fx.add("care_simple", {"A": A, "B": B, "Q": Q, "R": R},
           {"X": X, "L": np.sort_complex(L), "G": G})
    A = np.array([[1., 0.], [0., 2.]])
    B = np.eye(2)
    S = np.array([[0.1, 0.], [0., 0.2]])
    Rg = np.eye(2)
    X, L, G = ct.care(A, B, np.eye(2), Rg, S)
    fx.add("care_cross", {"A": A, "B": B, "Q": np.eye(2), "R": Rg, "S": S},
           {"X": X, "L": np.sort_complex(L), "G": G})
    A = np.array([[-0.6, 0.], [-0.1, -0.4]])
    Q = np.array([[2., 1.], [1., 0.]])
    B = np.array([[2., 1.], [0., 1.]])
    R = np.array([[1., 0.], [0., 1.]])
    X, L, G = ct.dare(A, B, Q, R)
    fx.add("dare_simple", {"A": A, "B": B, "Q": Q, "R": R},
           {"X": X, "L": np.sort_complex(L), "G": G})
    A = np.array([[1., 0.], [-1., 1.]])
    B = np.array([[1.], [0.]])
    Q = np.eye(2)
    R = np.array([[1.]])
    X, L, G = ct.dare(A, B, Q, R)
    fx.add("dare_unstable_a", {"A": A, "B": B, "Q": Q, "R": R},
           {"X": X, "L": np.sort_complex(L), "G": G})
    return fx


def bdalg():
    fx = Fixture("bdalg")
    g1, g2 = siso_tf(), ct.tf([3.], [1., 1.])
    s1, s2 = siso_ss(), stable_ss()
    fx.add("series_tf", {"a": g1, "b": g2}, {"tf": ct.series(g1, g2)})
    fx.add("parallel_tf", {"a": g1, "b": g2}, {"tf": ct.parallel(g1, g2)})
    fx.add("negate_tf", {"a": g1}, {"tf": ct.negate(g1)})
    fx.add("feedback_tf", {"a": g1, "b": g2}, {"tf": ct.feedback(g1, g2)})
    fx.add("feedback_tf_positive", {"a": g1, "b": g2, "sign": 1},
           {"tf": ct.feedback(g1, g2, sign=1)})
    fx.add("feedback_tf_unity", {"a": g1}, {"tf": ct.feedback(g1)})
    fx.add("series_ss", {"a": s1, "b": s2}, {"sys": ct.series(s1, s2)})
    fx.add("parallel_ss", {"a": s1, "b": s2}, {"sys": ct.parallel(s1, s2)})
    fx.add("feedback_ss", {"a": s1, "b": s2}, {"sys": ct.feedback(s1, s2)})
    fx.add("append_ss", {"a": s1, "b": s2}, {"sys": ct.append(s1, s2)})
    # connect example from bdalg_test.py: append then interconnect
    sys = ct.append(s1, s2)
    Q = np.array([[1, 2], [2, -1]])
    fx.add("connect", {"sys": sys, "Q": Q, "inputv": [1], "outputv": [2]},
           {"sys": ct.connect(sys, Q, [1], [2])})
    arr = [[g1, g2], [g2, g1]]
    fx.add("combine_tf", {"tf_array": arr}, {"tf": ct.combine_tf(arr)})
    m = ct.combine_tf(arr)
    fx.add("split_tf", {"tf": m}, {"tf_array": ct.split_tf(m)})
    return fx


def canonical():
    fx = Fixture("canonical")
    sys = ct.ss([[-1., 2., 0.], [0., -3., 1.], [1., 0., -2.]],
                [[1.], [0.], [1.]], [[1., 1., 0.]], [[0.]])
    for form in ["reachable", "observable", "modal"]:
        fx.add(f"canonical_form_{form}", {"sys": sys, "form": form},
               lambda form=form: dict(zip(["sys", "T"],
                                          ct.canonical_form(sys, form))))
    z, T = ct.reachable_form(sys)
    fx.add("reachable_form", {"sys": sys}, {"sys": z, "T": T})
    z, T = ct.observable_form(sys)
    fx.add("observable_form", {"sys": sys}, {"sys": z, "T": T})
    fx.add("modal_form", {"sys": sys},
           lambda: dict(zip(["sys", "T"], ct.modal_form(sys))))
    T = np.array([[1., 2., 0.], [0., 1., 0.], [1., 0., 1.]])
    fx.add("similarity_transform", {"sys": sys, "T": T},
           {"sys": ct.similarity_transform(sys, T)})
    fx.add("similarity_transform_inverse_ts",
           {"sys": sys, "T": T, "timescale": 2.0, "inverse": True},
           {"sys": ct.similarity_transform(sys, T, timescale=2.0,
                                           inverse=True)})
    a = np.array([[-1., 2., 0.], [-2., -1., 0.], [0., 0., -3.]])
    fx.add("bdschur", {"a": a}, lambda: dict(zip(
        ["amodal", "tmodal", "blksizes"], ct.bdschur(a))))
    return fx


def modelsimp():
    fx = Fixture("modelsimp")
    sys = ct.ss([[-1., 0., 0.], [0., -2., 0.], [0., 0., -10.]],
                [[1.], [1.], [1.]], [[1., 1., 0.1]], [[0.]])
    fx.add("hankel_singular_values", {"sys": sys},
           lambda: {"hsv": ct.hankel_singular_values(sys)})
    fx.add("model_reduction_matchdc", {"sys": sys, "elim": [2],
                                       "method": "matchdc"},
           {"sys": ct.model_reduction(sys, [2], method="matchdc")})
    fx.add("model_reduction_truncate", {"sys": sys, "elim": [2],
                                        "method": "truncate"},
           {"sys": ct.model_reduction(sys, [2], method="truncate")})
    fx.add("balanced_reduction", {"sys": sys, "orders": 2},
           lambda: {"sys": ct.balanced_reduction(sys, 2)})
    fx.add("minimal_realization", {"sys": sys},
           lambda: {"sys": ct.minimal_realization(sys, verbose=False)})
    # markov / era from modelsimp_test.py
    d = ct.ss([[0.5, 0.], [0.1, 0.2]], [[1.], [0.]], [[1., 1.]], [[0.]], True)
    imp = ct.impulse_response(d, T=np.arange(20))
    resp = ct.forced_response(d, T=np.arange(20),
                              U=np.r_[1., np.zeros(19)])
    fx.add("markov_from_io", {"Y": resp.outputs, "U": resp.inputs, "m": 5},
           {"H": ct.markov(resp.outputs, resp.inputs, 5)})
    fx.add("markov_from_response", {"sys": d, "m": 5},
           {"H": ct.markov(resp, 5)})
    H = np.squeeze(imp.outputs)
    era = ct.eigensys_realization(imp, 2)
    fx.add("eigensys_realization", {"Y": H, "r": 2},
           {"sys": era[0], "hsv": era[1],
            "markov_of_result": np.squeeze(
                ct.impulse_response(era[0], T=np.arange(20)).outputs)})
    return fx


def dtime():
    fx = Fixture("dtime")
    s, g = stable_ss(), siso_tf()
    for m in ["zoh", "foh", "bilinear", "tustin", "backward_diff",
              "euler"]:
        fx.add(f"sample_system_ss_{m}", {"sys": s, "Ts": 0.1, "method": m},
               {"sys": ct.sample_system(s, 0.1, method=m)})
    for m in ["zoh", "tustin", "matched"]:
        fx.add(f"sample_system_tf_{m}", {"sys": g, "Ts": 0.1, "method": m},
               {"tf": ct.sample_system(g, 0.1, method=m)})
    fx.add("sample_system_gbt", {"sys": s, "Ts": 0.1, "alpha": 0.3},
           {"sys": ct.sample_system(s, 0.1, method="gbt", alpha=0.3)})
    fx.add("sample_system_prewarp",
           {"sys": s, "Ts": 0.1, "prewarp_frequency": 2.0},
           {"sys": ct.sample_system(s, 0.1, method="tustin",
                                    prewarp_frequency=2.0)})
    return fx


def delay():
    fx = Fixture("delay")
    for T, n, nd in [(1., 1, None), (1., 2, None), (0.5, 3, None),
                     (1., 4, 2), (2., 5, 5), (1., 0, None)]:
        num, den = ct.pade(T, n, nd)
        fx.add(f"pade_T{T}_n{n}_numdeg{nd}",
               {"T": T, "n": n, "numdeg": nd}, {"num": num, "den": den})
    num, den = ct.pade(0., 3)
    fx.add("pade_zero_delay", {"T": 0.0, "n": 3}, {"num": num, "den": den})
    return fx


ALL = [mateqn, bdalg, canonical, modelsimp, dtime, delay]
