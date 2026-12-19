"""Fixture cases for statesp, xferfcn, frdata and lti (model classes)."""
import numpy as np

import control as ct

from .common import Fixture, sys222, sys322, siso_ss, siso_tf, stable_ss

W = np.array([0.1, 1.0, 10.0])


def statesp():
    fx = Fixture("statesp")
    s3, s2 = sys322(), sys222()
    fx.add("pole_sys322", {"sys": s3}, {"poles": np.sort_complex(s3.poles())})
    fx.add("zero_sys322", {"sys": s3}, lambda: {"zeros": np.sort_complex(s3.zeros())})
    fx.add("zero_siso", {"sys": siso_ss()},
           {"zeros": np.sort_complex(siso_ss().zeros())})
    fx.add("add_sys322_sys222", {"a": s3, "b": s2}, {"sys": s3 + s2})
    fx.add("sub_sys322_sys222", {"a": s3, "b": s2}, {"sys": s3 - s2})
    fx.add("mul_sys322_sys222", {"a": s3, "b": s2}, {"sys": s3 * s2})
    fx.add("neg_sys322", {"sys": s3}, {"sys": -s3})
    fx.add("feedback_sys322_sys222", {"a": s3, "b": s2},
           {"sys": s3.feedback(s2)})
    fx.add("evalfr_sys322", {"sys": s3, "s": 1j},
           {"value": s3(1j)})
    fx.add("freqresp_sys322", {"sys": s3, "omega": W},
           {"fresp": s3.frequency_response(W).fresp})
    fx.add("dcgain_sys322", {"sys": s3}, {"dcgain": s3.dcgain()})
    fx.add("minreal_redundant",
           {"sys": ct.ss([[-2., 0.], [0., -1.]], [[1.], [0.]], [[1., 1.]],
                         [[0.]])},
           lambda: {"sys": ct.ss([[-2., 0.], [0., -1.]], [[1.], [0.]],
                                 [[1., 1.]], [[0.]]).minreal()})
    fx.add("ss2tf_siso", {"sys": siso_ss()}, lambda: {"tf": ct.ss2tf(siso_ss())})
    fx.add("ss2tf_sys322", {"sys": s3}, lambda: {"tf": ct.ss2tf(s3)})
    fx.add("tf2ss_siso", {"tf": siso_tf()}, lambda: {"sys": ct.tf2ss(siso_tf())})
    fx.add("append_siso", {"a": siso_ss(), "b": stable_ss()},
           {"sys": ct.append(siso_ss(), stable_ss())})
    fx.add("sample_zoh", {"sys": stable_ss(), "Ts": 0.1},
           {"sys": stable_ss().sample(0.1, method="zoh")})
    fx.add("sample_tustin", {"sys": stable_ss(), "Ts": 0.1},
           {"sys": stable_ss().sample(0.1, method="tustin")})
    fx.add("damp_sys322", {"sys": s3},
           dict(zip(["wn", "zeta", "poles"], s3.damp())))
    fx.add("slice_sys322", {"sys": s3, "row": 1, "col": 0},
           {"sys": s3[1, 0]})
    fx.add("is_static_gain", {"sys": ct.ss([], [], [], [[2.]])},
           {"value": True})
    fx.add("lft_sys322_sys222", {"a": s3, "b": siso_ss()},
           lambda: {"sys": s3.lft(siso_ss())})
    fx.add("returnScipySignalLTI_shapes", {"sys": s3},
           {"ninputs": 2, "noutputs": 2})
    return fx


def xferfcn():
    fx = Fixture("xferfcn")
    g1 = ct.tf([1., 2.], [1., 3., 5.])
    g2 = ct.tf([3.], [1., 1.])
    mimo = ct.tf([[[1.], [2., 1.]], [[1., 0.], [3.]]],
                 [[[1., 1.], [1., 3.]], [[1., 2., 1.], [1., 4.]]])
    fx.add("add_siso", {"a": g1, "b": g2}, {"tf": g1 + g2})
    fx.add("sub_siso", {"a": g1, "b": g2}, {"tf": g1 - g2})
    fx.add("mul_siso", {"a": g1, "b": g2}, {"tf": g1 * g2})
    fx.add("div_siso", {"a": g1, "b": g2}, {"tf": g1 / g2})
    fx.add("feedback_siso", {"a": g1, "b": g2}, {"tf": g1.feedback(g2)})
    fx.add("pow_siso", {"a": g2, "n": 2}, {"tf": g2 ** 2})
    fx.add("evalfr_siso", {"tf": g1, "s": 1j}, {"value": g1(1j)})
    fx.add("freqresp_mimo", {"tf": mimo, "omega": W},
           {"fresp": mimo.frequency_response(W).fresp})
    fx.add("poles_siso", {"tf": g1}, {"poles": np.sort_complex(g1.poles())})
    fx.add("zeros_siso", {"tf": g1}, {"zeros": np.sort_complex(g1.zeros())})
    fx.add("poles_mimo", {"tf": mimo},
           lambda: {"poles": np.sort_complex(mimo.poles())})
    fx.add("dcgain_mimo", {"tf": mimo}, {"dcgain": mimo.dcgain()})
    m = ct.tf([1., 1.], [1., 2., 1.])
    fx.add("minreal_cancel", {"tf": m}, {"tf": m.minreal()})
    fx.add("tf2ss_mimo", {"tf": mimo}, lambda: {"sys": ct.tf2ss(mimo)})
    fx.add("ss2tf_mimo_roundtrip", lambda: {"sys": ct.tf2ss(mimo)},
           lambda: {"tf": ct.ss2tf(ct.tf2ss(mimo))})
    fx.add("sample_zoh", {"tf": g1, "Ts": 0.1},
           {"tf": g1.sample(0.1, method="zoh")})
    fx.add("sample_tustin", {"tf": g1, "Ts": 0.1},
           {"tf": g1.sample(0.1, method="tustin")})
    fx.add("sample_matched", {"tf": g1, "Ts": 0.1},
           {"tf": g1.sample(0.1, method="matched")})
    fx.add("zpk", {"zeros": [-1.], "poles": [-2., -3.], "gain": 4.},
           {"tf": ct.zpk([-1.], [-2., -3.], 4.)})
    fx.add("tf_from_ss", {"sys": stable_ss()}, {"tf": ct.tf(stable_ss())})
    fx.add("mimo_mul", {"a": mimo, "b": mimo}, {"tf": mimo * mimo})
    return fx


def frdata():
    fx = Fixture("frdata")
    g = ct.tf([1., 2.], [1., 3., 5.])
    omega = np.logspace(-1, 1, 5)
    f = ct.frd(g, omega)
    fx.add("frd_from_tf", {"tf": g, "omega": omega}, {"frd": f})
    h = ct.frd(ct.tf([3.], [1., 1.]), omega)
    fx.add("add", {"a": f, "b": h}, {"frd": f + h})
    fx.add("mul", {"a": f, "b": h}, {"frd": f * h})
    fx.add("div", {"a": f, "b": h}, {"frd": f / h})
    fx.add("feedback", {"a": f, "b": h}, {"frd": f.feedback(h)})
    fs = ct.frd(g, omega, smooth=True)
    wi = np.array([0.15, 0.5, 2.0])
    fx.add("eval_interp_smooth", {"frd": fs, "omega": wi},
           {"value": np.array([fs.eval(w) for w in wi])})
    fx.add("eval_at_grid", {"frd": f, "omega": omega[1:3]},
           {"value": np.array([f.eval(w) for w in omega[1:3]])})
    m = ct.frd(ct.tf([[[1.], [2.]], [[1., 0.], [3.]]],
                     [[[1., 1.], [1., 3.]], [[1., 2.], [1., 4.]]]), omega)
    fx.add("frd_mimo", {"omega": omega}, {"frd": m})
    return fx


def lti():
    fx = Fixture("lti")
    s3 = sys322()
    g1 = siso_tf()
    fx.add("poles_ss", {"sys": s3}, {"poles": np.sort_complex(ct.poles(s3))})
    fx.add("zeros_tf", {"sys": g1}, {"zeros": np.sort_complex(ct.zeros(g1))})
    fx.add("damp_tf", {"sys": g1}, dict(zip(["wn", "zeta", "poles"],
                                            ct.damp(g1, doprint=False))))
    fx.add("dcgain_tf", {"sys": g1}, {"dcgain": ct.dcgain(g1)})
    fx.add("evalfr_tf", {"sys": g1, "s": 1 + 1j}, {"value": ct.evalfr(g1, 1 + 1j)})
    fx.add("bandwidth_tf", {"sys": g1}, {"bandwidth": ct.bandwidth(g1)})
    fx.add("bandwidth_first_order", {"sys": ct.tf([1.], [1., 1.])},
           {"bandwidth": ct.bandwidth(ct.tf([1.], [1., 1.]))})
    r = ct.frequency_response(g1, W)
    fx.add("frequency_response_tf", {"sys": g1, "omega": W},
           {"magnitude": r.magnitude, "phase": r.phase, "omega": r.omega})
    fx.add("issiso", {"sys": s3}, {"value": ct.issiso(s3)})
    return fx


ALL = [statesp, xferfcn, frdata, lti]
