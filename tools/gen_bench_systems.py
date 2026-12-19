#!/usr/bin/env python3
"""Generate the TP-001 benchmark systems shared by both benchmark harnesses.

Usage: PYTHONPATH=python-control python3 -W ignore tools/gen_bench_systems.py

Writes benches/data/ss_n<N>.json (continuous, rss) and
benches/data/dss_n<N>.json (discrete, drss, dt=True) for
N in {2, 4, ..., 1024}, m = p = max(1, N/8), seed = N per size.
Each file is {"A","B","C","D","dt","n","m","p","seed"}, matrices row-major.
"""
import json
import os

import numpy as np

import control as ct

SIZES = [2 ** k for k in range(1, 11)]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "benches", "data")


def encode(sys, n, m, seed):
    return {"A": sys.A.tolist(), "B": sys.B.tolist(), "C": sys.C.tolist(),
            "D": sys.D.tolist(), "dt": None if sys.dt == 0 else
            (True if sys.dt is True else float(sys.dt)),
            "n": n, "m": m, "p": m, "seed": seed}


# Purpose: Produce identical stable random systems for both benchmark harnesses.
# Rationale: rss/drss output depends on numpy's RNG, so the systems are saved
# once with a fixed per-size seed instead of regenerated in Rust.
# Reference: Req: TP-BENCH-002, plans/20261219_124159_port-python-control-to-rust.md
def main():
    os.makedirs(OUT, exist_ok=True)
    for n in SIZES:
        m = max(1, n // 8)
        for prefix, gen in (("ss", ct.rss), ("dss", ct.drss)):
            np.random.seed(n)
            sys = gen(n, m, m, strictly_proper=False)
            path = os.path.join(OUT, f"{prefix}_n{n}.json")
            with open(path, "w") as f:
                json.dump(encode(sys, n, m, n), f, separators=(",", ":"))
            print(f"{os.path.relpath(path)}")


if __name__ == "__main__":
    main()
