#!/usr/bin/env python3
# Purpose: python-control side of the TP-001 benchmark: run one case once, record its result, and time it with timeit.
# Rationale: One process per (case, n) lets tools/bench_all.py enforce the 60 s limit with a subprocess timeout.
# Assumptions: Run with PYTHONPATH=python-control and single-threaded BLAS (set by tools/bench_all.py).
# Constraints: Inputs come from benches/data (TP-BENCH-002) and from target/bench_data, written by the `gen` command; loading is outside the timed region.
# Reference: Req: SSS-BENCH-001, TP-BENCH-001, TP-BENCH-002, TP-BENCH-003, TP-BENCH-005, plans/20261219_124159_port-python-control-to-rust.md
# Reference: python-control/benchmarks/scipy_fallback_bench.py, python-control/benchmarks/flatsys_bench.py
"""Usage:
  bench_python.py gen                      write derived inputs to target/bench_data
  bench_python.py list                     print "case n" lines
  bench_python.py run CASE N OUT [--time]  run once, write result JSON to OUT
"""
import json
import math
import os
import sys
import time
import timeit
import warnings

import numpy as np

import control as ct
import control.flatsys as flat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "benches", "data")
DERIVED = os.path.join(ROOT, "target", "bench_data")
SIZES = [2 ** k for k in range(1, 11)]
ASV_SIZES = [10, 50, 100, 200, 400]
FLAT_SIZES = [8, 10, 12]
EVAL_W = [0.1, 1.0, 10.0]
SEED = 20260627


def load(prefix, n):
    with open(os.path.join(DATA, f"{prefix}_n{n}.json")) as f:
        d = json.load(f)
    dt = 0 if d["dt"] is None else d["dt"]
    return ct.ss(*(np.array(d[k], dtype=float).reshape(-1, len(d[k][0]) if d[k] else 0)
                   for k in "ABCD"), dt)


def load_derived(name):
    with open(os.path.join(DERIVED, name)) as f:
        return json.load(f)


# ---- result encoding: {name: flat float list}; "set:" keys hold complex sets as re,im pairs


def mat(x):
    return [float(v) for v in np.asarray(x, dtype=float).ravel()]


def cset(v):
    out = []
    for z in np.asarray(v, dtype=complex).ravel():
        out += [float(z.real), float(z.imag)]
    return out


def cplx(x):
    x = np.asarray(x, dtype=complex).ravel()
    return {"re": mat(x.real), "im": mat(x.imag)}


def evals(sys):
    """Realization-independent fingerprint: G(j w) at EVAL_W plus the poles."""
    out = {"set:poles": cset(sys.poles())}
    for i, w in enumerate(EVAL_W):
        g = cplx(sys(1j * w))
        out[f"g{i}_re"], out[f"g{i}_im"] = g["re"], g["im"]
    return out


def ssmats(sys):
    return {k: mat(getattr(sys, k)) for k in "ABCD"}


# ---- cases: name -> (sizes, setup(n) -> state, run(state) -> raw, encode(raw) -> dict)


def eye_q(s):
    return np.eye(s.nstates) + s.B @ s.B.T


def place_poles(n):
    return -np.linspace(1.0, 2.0, n)


def _flat_vehicle():
    def update(t, x, u, params):
        l, phimax = params.get('wheelbase', 3.), params.get('maxsteer', 0.5)
        phi = max(-phimax, min(u[1], phimax))
        return np.array([math.cos(x[2]) * u[0], math.sin(x[2]) * u[0],
                         (u[0] / l) * math.tan(phi)])

    def output(t, x, u, params):
        return x

    def forward(x, u, params={}):
        b = params.get('wheelbase', 3.)
        z = [np.zeros(3), np.zeros(3)]
        z[0][0], z[1][0] = x[0], x[1]
        z[0][1], z[1][1] = u[0] * np.cos(x[2]), u[0] * np.sin(x[2])
        thdot = (u[0] / b) * np.tan(u[1])
        z[0][2] = -u[0] * thdot * np.sin(x[2])
        z[1][2] = u[0] * thdot * np.cos(x[2])
        return z

    def reverse(z, params={}):
        b = params.get('wheelbase', 3.)
        x, u = np.zeros(3), np.zeros(2)
        x[0], x[1] = z[0][0], z[1][0]
        x[2] = np.arctan2(z[1][1], z[0][1])
        u[0] = z[0][1] * np.cos(x[2]) + z[1][1] * np.sin(x[2])
        thdot_v = z[1][2] * np.cos(x[2]) - z[0][2] * np.sin(x[2])
        u[1] = np.arctan2(thdot_v, u[0] ** 2 / b)
        return x, u

    return flat.FlatSystem(forward, reverse, update, output, inputs=('v', 'delta'),
                           outputs=('x', 'y', 'theta'), states=('x', 'y', 'theta'))


def flat_case(basis_name):
    tf = 10.0

    def setup(size):
        if basis_name == 'poly':
            basis = flat.PolyFamily(size, T=tf)
        elif basis_name == 'bezier':
            basis = flat.BezierFamily(size, T=tf)
        else:
            basis = flat.BSplineFamily([0, tf / 2, tf], size)
        return _flat_vehicle(), basis

    def run(st):
        vehicle, basis = st
        return flat.point_to_point(vehicle, tf, [0., -2., 0.], [10., 0.],
                                   [100., 2., 0.], [10., 0.], basis=basis)

    def enc(traj):
        x, u = traj.eval(np.linspace(0, tf, 10))
        return {"x": mat(x), "u": mat(u)}
    return FLAT_SIZES, setup, run, enc


def asv_case(routine):
    def setup(n):
        d = load_derived(f"asv_{routine}_n{n}.json")
        a = {k: np.array(v) for k, v in d.items()}
        if routine == "gen_cont_lyap":
            return lambda: ct.lyap(a["A"], a["Q"], E=a["E"], method="scipy")
        if routine == "gen_disc_lyap":
            return lambda: ct.dlyap(a["A"], a["Q"], E=a["E"], method="scipy")
        return lambda: ct.dlyap(a["A"], a["Q"], a["C"], method="scipy")
    return ASV_SIZES, setup, lambda f: f(), lambda x: {"X": mat(x)}


def ss_case(prefix, run, enc):
    return SIZES, lambda n: load(prefix, n), run, enc


def tf2ss_setup(n):
    d = load_derived(f"tf_n{n}.json")
    return ct.tf(d["num"], d["den"])


T1000 = np.linspace(0, 10, 1000)
CASES = {
    "lyap": ss_case("ss", lambda s: ct.lyap(s.A, eye_q(s)), lambda x: {"X": mat(x)}),
    "dlyap": ss_case("dss", lambda s: ct.dlyap(s.A, eye_q(s)), lambda x: {"X": mat(x)}),
    "care": ss_case("ss", lambda s: ct.care(s.A, s.B, np.eye(s.nstates), np.eye(s.ninputs)),
                    lambda r: {"X": mat(r[0])}),
    "dare": ss_case("dss", lambda s: ct.dare(s.A, s.B, np.eye(s.nstates), np.eye(s.ninputs)),
                    lambda r: {"X": mat(r[0])}),
    "lqr": ss_case("ss", lambda s: ct.lqr(s.A, s.B, np.eye(s.nstates), np.eye(s.ninputs)),
                   lambda r: {"K": mat(r[0])}),
    "dlqr": ss_case("dss", lambda s: ct.dlqr(s.A, s.B, np.eye(s.nstates), np.eye(s.ninputs)),
                    lambda r: {"K": mat(r[0])}),
    "place": ss_case("ss", lambda s: (s, ct.place(s.A, s.B, place_poles(s.nstates))),
                     lambda r: {"set:cl_poles": cset(np.linalg.eigvals(r[0].A - r[0].B @ r[1]))}),
    "ctrb": ss_case("ss", lambda s: ct.ctrb(s.A, s.B), lambda x: {"Wc": mat(x)}),
    "obsv": ss_case("ss", lambda s: ct.obsv(s.A, s.C), lambda x: {"Wo": mat(x)}),
    "gram": ss_case("ss", lambda s: ct.gram(s, 'c'), lambda x: {"Wc": mat(x)}),
    "poles": ss_case("ss", lambda s: ct.poles(s), lambda v: {"set:poles": cset(v)}),
    "zeros": ss_case("ss", lambda s: ct.zeros(s), lambda v: {"set:zeros": cset(v)}),
    # Coefficients and G(j w) at EVAL_W; bench_all passes either group
    # (CASE_ALT): TB04AD's rank decisions at rounding level can pick
    # different, equally valid minimal row degrees in Rust and Fortran.
    "ss2tf": ss_case("ss", lambda s: ct.ss2tf(s), lambda t: {
        "num": [float(c) for row in t.num for p in row for c in p],
        "den": [float(c) for row in t.den for p in row for c in p],
        **{f"g{i}_{part}": v for i, w in enumerate(EVAL_W)
           for part, v in cplx(t(1j * w)).items()}}),
    "tf2ss": (SIZES, tf2ss_setup, lambda t: ct.tf2ss(t), evals),
    "c2d": ss_case("ss", lambda s: ct.c2d(s, 0.1), ssmats),
    "minreal": ss_case("ss", lambda s: ct.minreal(s, verbose=False), evals),
    "hankel_singular_values": ss_case("ss", lambda s: ct.hankel_singular_values(s),
                                      lambda v: {"hsv": mat(v)}),
    "balanced_reduction": ss_case("ss", lambda s: ct.balanced_reduction(s, max(1, s.nstates // 2)),
                                  evals),
    "frequency_response": ss_case(
        "ss", lambda s: ct.frequency_response(s, np.logspace(-2, 2, 1000)),
        lambda r: (lambda c: {"fresp_re": c["re"], "fresp_im": c["im"]})(cplx(r.fresp))),
    "step_response": ss_case("ss", lambda s: ct.step_response(s, T1000),
                             lambda r: {"y": mat(r.y)}),
    "forced_response": ss_case(
        "ss", lambda s: ct.forced_response(s, T1000, np.tile(np.sin(T1000), (s.ninputs, 1))),
        lambda r: {"y": mat(r.y)}),
    "system_norm_h2": ss_case("ss", lambda s: ct.system_norm(s, 2), lambda v: {"norm": [float(v)]}),
    "system_norm_hinf": ss_case("ss", lambda s: ct.system_norm(s, "inf"),
                                lambda v: {"norm": [float(v)]}),
    "stability_margins": ss_case("ss", lambda s: ct.stability_margins(s[0, 0]),
                                 lambda r: {"margins": [float(v) for v in r]}),
    "feedback": ss_case("ss", lambda s: ct.feedback(s, s), ssmats),
    "series": ss_case("ss", lambda s: ct.series(s, s), ssmats),
}
for _r in ("gen_cont_lyap", "gen_disc_lyap", "disc_sylvester"):
    CASES[f"asv_scipy_fallback_{_r}"] = asv_case(_r)
for _b in ("poly", "bezier", "bspline"):
    CASES[f"asv_flatsys_point_to_point_{_b}"] = flat_case(_b)



def _spd(rng, n):
    p = rng.standard_normal((n, n))
    return p @ p.T + n * np.eye(n)


def gen():
    """Write derived inputs: SISO tf per size and the asv scipy_fallback problems."""
    os.makedirs(DERIVED, exist_ok=True)
    for n in SIZES:
        t = ct.ss2tf(load("ss", n)[0, 0])
        with open(os.path.join(DERIVED, f"tf_n{n}.json"), "w") as f:
            json.dump({"num": [float(c) for c in t.num[0][0]],
                       "den": [float(c) for c in t.den[0][0]]}, f)
    for n in ASV_SIZES:
        for routine in ("gen_cont_lyap", "gen_disc_lyap", "disc_sylvester"):
            rng = np.random.default_rng(SEED)
            if routine == "disc_sylvester":
                ma, mq = rng.standard_normal((n, n)), rng.standard_normal((n, n))
                a = ma / (np.linalg.norm(ma, 2) + 1.0)
                q = mq / (np.linalg.norm(mq, 2) + 1.0)
                x = rng.standard_normal((n, n))
                d = {"A": a, "Q": q, "C": x - a @ x @ q.T}
            else:
                e = np.eye(n) + 0.1 * rng.standard_normal((n, n))
                m = rng.standard_normal((n, n))
                if routine == "gen_cont_lyap":
                    a = e @ (m - (np.linalg.norm(m, 2) + 1.0) * np.eye(n))
                    x = _spd(rng, n)
                    q = -(a @ x @ e.T + e @ x @ a.T)
                else:
                    a = e @ (m / (np.linalg.norm(m, 2) + 1.0))
                    x = _spd(rng, n)
                    q = -(a @ x @ a.T - e @ x @ e.T)
                d = {"A": a, "Q": 0.5 * (q + q.T), "E": e}
            with open(os.path.join(DERIVED, f"asv_{routine}_n{n}.json"), "w") as f:
                json.dump({k: v.tolist() for k, v in d.items()}, f)


def time_call(fn, probe_s):
    """Median and IQR (seconds per call) over >= 10 timeit samples after warm-up."""
    number = max(1, int(0.05 / max(probe_s, 1e-9)))
    t = timeit.Timer(fn)
    t.timeit(number)
    samples = np.array(t.repeat(repeat=10, number=number)) / number
    q1, med, q3 = np.percentile(samples, [25, 50, 75])
    return {"median_s": float(med), "iqr_s": float(q3 - q1), "samples": len(samples)}


def run(case, n, out, do_time):
    _, setup, fn, enc = CASES[case]
    state = setup(n)
    call = (lambda: fn(state))
    rec = {"case": case, "n": n}
    try:
        t0 = time.perf_counter()
        raw = call()
        rec["probe_s"] = time.perf_counter() - t0
        rec["result"] = enc(raw)
        rec["status"] = "ok"
    except Exception as e:  # python-control raised: report, do not time
        msg = f"{type(e).__name__}: {e}"
        rec["status"] = "python-unavailable" if "slycot" in msg.lower() else "python-error"
        rec["error"] = msg
    if do_time and rec["status"] == "ok" and rec["probe_s"] <= 60:
        rec["timing"] = time_call(call, rec["probe_s"])
    with open(out, "w") as f:
        json.dump(rec, f)


def main(argv):
    warnings.simplefilter("ignore")
    if argv[0] == "gen":
        gen()
    elif argv[0] == "list":
        for case, (sizes, *_rest) in CASES.items():
            for n in sizes:
                print(case, n)
    elif argv[0] == "run":
        run(argv[1], int(argv[2]), argv[3], "--time" in argv)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
