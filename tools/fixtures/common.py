"""Shared JSON encoders and case registry for the control-rs golden fixtures.

Schema (see tests/fixtures/README.md): matrices are row-major nested lists,
complex numbers are [re, im] pairs, state-space systems are
{"A","B","C","D","dt"}, transfer functions are {"num","den","dt"} with
per-output/per-input coefficient lists, highest power first.
"""
import json
import os

import numpy as np

import control as ct

FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "tests", "fixtures")


def enc(x):
    """Convert numpy / control objects to the fixture JSON schema."""
    if isinstance(x, ct.StateSpace):
        return ss_enc(x)
    if isinstance(x, ct.TransferFunction):
        return tf_enc(x)
    if isinstance(x, ct.FrequencyResponseData):
        return {"omega": enc(x.omega), "fresp": enc(x.fresp)}
    if isinstance(x, dict):
        return {str(k): enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [enc(v) for v in x]
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return [enc(v) for v in x]
        if np.iscomplexobj(x):
            return _cplx(x)
        if x.dtype == bool:
            return x.tolist()
        return [enc(v) for v in x] if x.ndim else _f(float(x))
    if isinstance(x, (complex, np.complexfloating)):
        return [float(np.real(x)), float(np.imag(x))]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return _f(float(x))
    if x is None or isinstance(x, str):
        return x
    raise TypeError(f"cannot encode {type(x)}")


def _f(v):
    # JSON has no inf/nan; encode them as strings serde can map.
    if np.isnan(v):
        return "nan"
    if np.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def _cplx(a):
    if a.ndim == 0:
        return [_f(float(a.real)), _f(float(a.imag))]
    return [_cplx(v) for v in a]


def ss_enc(sys):
    return {"A": enc(np.atleast_2d(sys.A)), "B": enc(np.atleast_2d(sys.B)),
            "C": enc(np.atleast_2d(sys.C)), "D": enc(np.atleast_2d(sys.D)),
            "dt": _dt(sys.dt)}


def tf_enc(sys):
    return {"num": [[enc(np.atleast_1d(n)) for n in row] for row in sys.num],
            "den": [[enc(np.atleast_1d(d)) for d in row] for row in sys.den],
            "dt": _dt(sys.dt)}


def _dt(dt):
    if dt is True:
        return True
    if dt is None:
        return None
    return float(dt)


SKIPPED = []
OPTIONAL = ["slycot", "cvxopt"]


class Fixture:
    """Collect cases for one module and write tests/fixtures/<module>.json."""

    def __init__(self, module):
        self.module = module
        self.cases = {}

    def add(self, name, inputs, expected):
        if name in self.cases:
            raise KeyError(f"{self.module}: duplicate case {name}")
        if callable(expected):
            try:
                expected = expected()
            except Exception as exc:  # noqa: BLE001 - re-raised below
                need = [m for m in OPTIONAL if m in str(exc).lower()]
                if not need:
                    raise
                SKIPPED.append(f"{self.module}::{name} (needs {need[0]})")
                return
        self.cases[name] = {"inputs": enc(inputs), "expected": enc(expected)}

    def write(self):
        os.makedirs(FIXTURE_DIR, exist_ok=True)
        path = os.path.join(FIXTURE_DIR, self.module + ".json")
        with open(path, "w") as f:
            json.dump(self.cases, f, indent=1, sort_keys=True)
            f.write("\n")
        return path


# Standard test systems, taken from python-control/control/tests.
def sys222():
    """statesp_test.py sys222: 2 states, 2 inputs, 2 outputs."""
    return ct.ss([[4., 1.], [2., -3]], [[5., 2.], [-3., -3.]],
                 [[2., -4], [0., 1.]], [[3., 2.], [1., -1.]])


def sys322():
    """statesp_test.py sys322: 3 states, 2 inputs, 2 outputs."""
    return ct.ss([[-3., 4., 2.], [-1., -3., 0.], [2., 5., 3.]],
                 [[1., 4.], [-3., -3.], [-2., 1.]],
                 [[4., 2., -3.], [1., 4., 3.]],
                 [[-2., 4.], [0., 1.]])


def siso_ss():
    """timeresp_test.py siso_ss1."""
    return ct.ss([[1., -2.], [-3., -4.]], [[5.], [7.]], [[6., 8.]], [[9.]])


def siso_tf():
    return ct.tf([1., 2.], [1., 3., 5.])


def stable_ss():
    return ct.ss([[-1., 1.], [-2., -3.]], [[0.], [1.]], [[1., 0.]], [[0.]])
