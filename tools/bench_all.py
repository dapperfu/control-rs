#!/usr/bin/env python3
# Purpose: Drive the TP-001 benchmark: check each Rust result against python-control, time both, and write docs/bench/results.json.
# Rationale: Each (case, n) runs in its own process under a time limit, so a hang or a 60 s case is recorded as a skip instead of stopping the run.
# Assumptions: Run from the repository root; cargo, python3 and python-control (PYTHONPATH=python-control) are available.
# Constraints: Single-threaded BLAS for both sides (OMP/OPENBLAS/MKL/RAYON = 1); one machine, one session.
# Reference: Req: SSS-BENCH-001, TP-BENCH-001, TP-BENCH-004, TP-BENCH-005, TP-BENCH-006, plans/20261219_124159_port-python-control-to-rust.md
"""Usage: tools/bench_all.py [--max-n N] [--cases a,b] [--no-time]"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "bench", "results.json")
LIMIT_S = 60.0
# A probe that does not finish within this wall time is a skip: it covers
# process start-up, input loading and the 60 s probe itself.
WALL_S = 90.0
# A timing run makes >= 11 calls of at most LIMIT_S each.
TIMING_WALL_S = 12 * LIMIT_S + 30.0
RTOL, ATOL = 1e-9, 1e-12
# Per-case relative tolerance where python's algorithm stops early: python's
# Hinf norm (no slycot) is a bisection that stops at relative width tol=1e-6.
CASE_RTOL = {"system_norm_hinf": 1e-6}
# Cases that pass when any one key group agrees, each with its own rtol.
# ss2tf: TB04AD's rank decisions at rounding level can give Rust and Fortran
# different, equally valid minimal row degrees (n = 64), so coefficients may
# differ while G(j w) agrees; evaluating degree-n polynomials loses ~1e-8
# relative at n = 64 and more at n = 128, where the coefficients do agree.
CASE_ALT = {"ss2tf": [(("num", "den"), RTOL),
                      (tuple(f"g{i}_{p}" for i in range(3) for p in ("re", "im")), 1e-6)]}
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           RAYON_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
           PYTHONPATH=os.path.join(ROOT, "python-control"))


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, env=ENV).stdout.strip()
    except OSError:
        return "UNKNOWN"


def build_rust():
    out = subprocess.run(["cargo", "bench", "--bench", "tp001", "--no-run", "--message-format=json"],
                         cwd=ROOT, capture_output=True, text=True, check=True, env=ENV).stdout
    for line in out.splitlines():
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg["target"]["name"] == "tp001" \
                and msg.get("executable"):
            return msg["executable"]
    sys.exit("tp001 bench executable not found")


def meta():
    py = ("import numpy, scipy, sys;"
          "print(sys.version.split()[0], numpy.__version__, scipy.__version__);"
          "\ntry:\n import slycot; print(slycot.__version__)\nexcept Exception: print('not installed')")
    vers = sh([sys.executable, "-W", "ignore", "-c", py]).split()
    cpu = "UNKNOWN"
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"cpu": cpu, "os": f"{platform.system()} {platform.release()}",
            "rustc": sh(["rustc", "-V"]), "python": vers[0], "numpy": vers[1], "scipy": vers[2],
            "slycot": " ".join(vers[3:]), "blas_threads": 1,
            "rust_timing": "criterion 0.5, flat sampling, 10 samples, median and IQR",
            "python_timing": "timeit, 10 repeats after warm-up, median and IQR",
            "tolerance": f"normwise rtol {RTOL}, atol {ATOL} (SSS-NUM-001); per-case {CASE_RTOL}",
            "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "git": sh(["git", "-C", ROOT, "rev-parse", "--short=12", "HEAD"])}


def run(cmd, out):
    """Run one harness process; return its record, or a skip/crash record."""
    wall = TIMING_WALL_S if "--time" in cmd else WALL_S
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=wall)
    except subprocess.TimeoutExpired:
        return {"status": "skip", "error": f"exceeded {LIMIT_S:.0f} s"}
    if p.returncode != 0 or not os.path.exists(out):
        return {"status": "crash", "error": (p.stderr or p.stdout)[-300:]}
    with open(out) as f:
        rec = json.load(f)
    os.remove(out)
    if rec.get("status") == "ok" and rec["probe_s"] > LIMIT_S:
        rec["status"] = "skip"
        rec["error"] = f"single call took {rec['probe_s']:.1f} s > {LIMIT_S:.0f} s"
    return rec


def arr(v):
    return np.array([float(x) for x in v], dtype=float)


def match_sets(r, p):
    """Greedy nearest-neighbour pairing of two complex sets; returns r reordered like p."""
    rz = list(r[0::2] + 1j * r[1::2])
    out = []
    for z in p[0::2] + 1j * p[1::2]:
        k = int(np.argmin([abs(z - w) for w in rz]))
        out.append(rz.pop(k))
    out = np.array(out)
    return np.ravel(np.column_stack([out.real, out.imag]))


# Purpose: Correctness gate of TP-BENCH-004 using the SSS-NUM-001 tolerance.
# Rationale: A normwise test, |r - p|_inf <= rtol |p|_inf + atol, is the relative tolerance for an array result; elementwise tests would reject roundoff in tiny entries of large matrices. Non-finite values must agree in position and value.
# Reference: Req: TP-BENCH-004, SSS-NUM-001, plans/20261219_124159_port-python-control-to-rust.md
def compare(rres, pres, rtol=RTOL):
    if set(rres) != set(pres):
        return f"result keys differ: {sorted(rres)} vs {sorted(pres)}"
    worst = 0.0
    for k in pres:
        p, r = arr(pres[k]), arr(rres[k])
        if p.shape != r.shape:
            return f"{k}: length {r.size} vs {p.size}"
        if k.startswith("set:") and p.size:
            r = match_sets(r, p)
        fin = np.isfinite(p)
        if not np.array_equal(fin, np.isfinite(r)) or \
                not np.array_equal(p[~fin], r[~fin], equal_nan=True):
            return f"{k}: non-finite entries differ"
        if not fin.any():
            continue
        err = np.max(np.abs(r[fin] - p[fin]))
        scale = np.max(np.abs(p[fin]))
        rel = err / (rtol * scale + ATOL)
        worst = max(worst, rel)
        if rel > 1.0:
            return f"{k}: max abs error {err:.3e}, |p|_inf {scale:.3e} (rtol {rtol})"
    return None


def compare_case(case, rres, pres):
    """None when the case's results agree; with CASE_ALT, when any key group agrees."""
    if case not in CASE_ALT:
        return compare(rres, pres, CASE_RTOL.get(case, RTOL))
    errs = []
    for keys, rtol in CASE_ALT[case]:
        sub = lambda res: {k: res[k] for k in keys if k in res}
        err = compare(sub(rres), sub(pres), rtol)
        if err is None:
            return None
        errs.append(err)
    return "; ".join(errs)


def one(exe, case, n, do_time, tmp):
    po, ro = os.path.join(tmp, "py.json"), os.path.join(tmp, "rs.json")
    py = run([sys.executable, "-W", "ignore", "tools/bench_python.py", "run", case, str(n), po], po)
    rs = run([exe, "run", case, str(n), ro], ro)
    row = {"function": case, "n": n, "python_s": None, "rust_s": None,
           "python_iqr_s": None, "rust_iqr_s": None}
    if rs["status"] != "ok":
        row["status"] = "skip" if rs["status"] == "skip" else "failing"
        row["note"] = "rust: " + rs.get("error", rs["status"])
    elif py["status"] == "skip":
        row["status"], row["note"] = "skip", "python: " + py["error"]
    elif py["status"] != "ok":
        row["status"] = "python-unavailable"
        row["note"] = "python: " + py.get("error", py["status"])
    else:
        err = compare_case(case, rs["result"], py["result"])
        row["status"] = "ok" if err is None else "failing"
        if err:
            row["note"] = err
    if not do_time:
        return row
    # Time only what passed the gate; Rust-only cases (python-unavailable) are timed for reference.
    if row["status"] in ("ok", "python-unavailable"):
        rt = run([exe, "run", case, str(n), ro, "--time"], ro)
        if rt.get("timing"):
            row["rust_s"], row["rust_iqr_s"] = rt["timing"]["median_s"], rt["timing"]["iqr_s"]
    if row["status"] == "ok":
        pt = run([sys.executable, "-W", "ignore", "tools/bench_python.py", "run", case, str(n),
                  po, "--time"], po)
        if pt.get("timing"):
            row["python_s"], row["python_iqr_s"] = pt["timing"]["median_s"], pt["timing"]["iqr_s"]
        else:
            row["status"], row["note"] = "skip", "python timing: " + pt.get("error", "no timing")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=1 << 30)
    ap.add_argument("--min-n", type=int, default=0)
    ap.add_argument("--cases", default="")
    ap.add_argument("--no-time", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--merge", action="store_true",
                    help="keep existing rows of --out and replace only the rows run now")
    a = ap.parse_args()
    subprocess.run([sys.executable, "-W", "ignore", "tools/bench_python.py", "gen"], cwd=ROOT,
                   env=ENV, check=True)
    exe = build_rust()
    todo = [l.split() for l in sh([sys.executable, "-W", "ignore", "tools/bench_python.py",
                                   "list"]).splitlines()]
    wanted = set(filter(None, a.cases.split(",")))
    todo = [(c, int(n)) for c, n in todo if a.min_n <= int(n) <= a.max_n and (not wanted or c in wanted)]
    doc = {"meta": meta(), "results": []}
    if a.merge and os.path.exists(a.out):
        with open(a.out) as f:
            old = json.load(f)
        doc["meta"] = old["meta"]
        doc["results"] = [r for r in old["results"] if (r["function"], r["n"]) not in set(todo)]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for case, n in todo:
            row = one(exe, case, n, not a.no_time, tmp)
            doc["results"].append(row)
            doc["results"].sort(key=lambda r: (r["function"], r["n"]))
            print(f"{case:40s} {n:5d} {row['status']:18s} py={row['python_s']} rs={row['rust_s']}"
                  f" {row.get('note', '')[:90]}", flush=True)
            with open(a.out, "w") as f:
                json.dump(doc, f, indent=1)


if __name__ == "__main__":
    main()
