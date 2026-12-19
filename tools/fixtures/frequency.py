"""Fixture cases for freqplot (response data), margins, nichols, descfcn,
pzmap and rlocus."""
import numpy as np

import control as ct
import importlib
nic = importlib.import_module("control.nichols")

from .common import Fixture, siso_tf

W = np.logspace(-1, 1, 7)
L3 = ct.tf([1.], [1., 2., 1., 0.]) * 2      # margins_test.py style loop
G2 = ct.tf([1.], [1., 0.2, 1.])


def freqplot():
    fx = Fixture("freqplot")
    for name, sys in [("siso_tf", siso_tf()), ("loop3", L3)]:
        r = ct.frequency_response(sys, W)
        fx.add(f"frequency_response_{name}", {"sys": sys, "omega": W},
               {"magnitude": r.magnitude, "phase": r.phase})
    g = ct.tf([1.], [1., 1., 1.])
    n = ct.nyquist_response(g, omega=W)
    fx.add("nyquist_response_count", {"sys": g, "omega": W},
           {"count": int(n.count)})
    n = ct.nyquist_response(ct.tf([3.], [1., -1.]))
    fx.add("nyquist_response_unstable_count",
           {"sys": ct.tf([3.], [1., -1.])}, {"count": int(n.count)})
    P, C = ct.tf([1.], [1., 1.]), ct.tf([2., 1.], [1., 0.])
    r = ct.gangof4_response(P, C, omega=W)
    fx.add("gangof4_response", {"P": P, "C": C, "omega": W},
           {"fresp": r.fresp})
    m = ct.tf([[[1.], [2.]], [[1., 0.], [3.]]],
              [[[1., 1.], [1., 3.]], [[1., 2.], [1., 4.]]])
    r = ct.singular_values_response(m, omega=W)
    fx.add("singular_values_response_mimo", {"sys": m, "omega": W},
           {"sigma": np.real(r.fresp[:, 0, :])})
    return fx


def margins():
    fx = Fixture("margins")
    cases = [("loop3", L3), ("type0", ct.tf([10.], [1., 3., 3., 1.])),
             ("lightly_damped", ct.tf([1.], [1., 0.2, 1., 0.])),
             ("discrete", ct.sample_system(L3, 0.1))]
    for name, sys in cases:
        gm, pm, sm, wpc, wgc, wms = ct.stability_margins(sys)
        fx.add(f"stability_margins_{name}", {"sys": sys},
               {"gm": gm, "pm": pm, "sm": sm, "wpc": wpc, "wgc": wgc,
                "wms": wms})
        gm, pm, wpc, wgc = ct.margin(sys)
        fx.add(f"margin_{name}", {"sys": sys},
               {"gm": gm, "pm": pm, "wpc": wpc, "wgc": wgc})
    w, g = ct.phase_crossover_frequencies(L3)
    fx.add("phase_crossover_frequencies_loop3", {"sys": L3},
           {"omega": w, "gain": g})
    omega = np.logspace(-1, 2, 50)
    for skew in [0.0, 1.0, -1.0]:
        dm, dgm, dpm = ct.disk_margins(L3, omega, skew=skew)
        fx.add(f"disk_margins_skew{skew}",
               {"sys": L3, "omega": omega, "skew": skew},
               {"dm": dm, "dgm": dgm, "dpm": dpm})
    return fx


def nichols():
    fx = Fixture("nichols")
    mags = np.array([-6., -3., 0., 3., 6.])
    phases = np.array([-120., -60., -10.])
    m = nic.m_circles(mags, phase_min=-359.75, phase_max=-0.25)
    fx.add("m_circles", {"mags": mags}, {"contours": m})
    n = nic.n_circles(phases, mag_min=-40., mag_max=12.)
    fx.add("n_circles", {"phases": phases}, {"contours": n})
    gm = np.array([1.5 + 0.5j, -0.3 + 2j])
    gp = np.array([0.5 + 0.5j])
    fx.add("closed_loop_contours", {"Gcl_mags": gm, "Gcl_phases": gp},
           {"contours": nic.closed_loop_contours(gm, gp)})
    r = ct.frequency_response(L3, W)
    fx.add("nichols_data_loop3", {"sys": L3, "omega": W},
           {"phase_deg": np.degrees(np.unwrap(r.phase)),
            "mag_db": 20 * np.log10(r.magnitude)})
    return fx


def descfcn():
    fx = Fixture("descfcn")
    A = np.array([0.5, 1., 2., 5.])
    for name, nl in [("saturation", ct.saturation_nonlinearity(1.)),
                     ("saturation_lb_ub",
                      ct.saturation_nonlinearity(ub=2., lb=-1.)),
                     ("relay_hysteresis",
                      ct.relay_hysteresis_nonlinearity(1., 0.5)),
                     ("friction_backlash",
                      ct.friction_backlash_nonlinearity(0.5))]:
        fx.add(f"describing_function_{name}", {"A": A},
               {"N": np.array([nl.describing_function(a) for a in A])})
        fx.add(f"describing_function_numerical_{name}", {"A": A},
               {"N": ct.describing_function(nl, A, try_method=False)})
    sat = ct.saturation_nonlinearity(1.)
    fx.add("saturation_call", {"x": [-3., -0.5, 0., 0.7, 2.]},
           {"y": [float(sat(x)) for x in [-3., -0.5, 0., 0.7, 2.]]})
    H = ct.tf([8.], [1., 2., 2., 1.])
    amp = np.linspace(1, 4, 7)
    r = ct.describing_function_response(H, sat, amp, refine=True)
    fx.add("describing_function_response", {"H": H, "amp": amp},
           {"intersections": np.array(r.intersections)})
    return fx


def pzmap():
    fx = Fixture("pzmap")
    g = ct.tf([1., 3.], [1., 4., 13., 0.])
    d = ct.pole_zero_map(g)
    fx.add("pole_zero_map", {"sys": g},
           {"poles": np.sort_complex(d.poles),
            "zeros": np.sort_complex(d.zeros)})
    return fx


def rlocus():
    fx = Fixture("rlocus")
    g = ct.tf([1., 2.], [1., 3., 2., 0.])
    gains = np.array([0., 0.5, 1., 2., 5., 10.])
    d = ct.root_locus_map(g, gains=gains)
    fx.add("root_locus_map", {"sys": g, "gains": gains},
           {"loci": np.sort_complex(d.loci)})
    g2 = ct.tf([1.], [1., 2., 0.])
    d = ct.root_locus_map(g2, gains=gains)
    fx.add("root_locus_map_second_order", {"sys": g2, "gains": gains},
           {"loci": np.sort_complex(d.loci)})
    return fx


ALL = [freqplot, margins, nichols, descfcn, pzmap, rlocus]
