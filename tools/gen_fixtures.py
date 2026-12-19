#!/usr/bin/env python3
"""Generate tests/fixtures/<module>.json golden values from python-control.

Usage: PYTHONPATH=python-control python3 -W ignore tools/gen_fixtures.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixtures import (algebra, common, dynamics, frequency,  # noqa: E402
                      lti_models, synthesis)


# Purpose: Run every fixture group and write one JSON file per module.
# Rationale: Golden values come from the vendored python-control so the Rust
# port is checked against the reference implementation.
# Assumptions: No slycot/cvxopt; cases needing them are listed as skipped.
# Reference: Req: SSS-NUM-002, plans/20261219_124159_port-python-control-to-rust.md
def main():
    np.random.seed(0)
    for group in (lti_models, algebra, synthesis, frequency,
                  dynamics):
        for build in group.ALL:
            fx = build()
            path = fx.write()
            print(f"{os.path.relpath(path)}: {len(fx.cases)} cases")
    for s in common.SKIPPED:
        print(f"skipped {s}")


if __name__ == "__main__":
    main()
