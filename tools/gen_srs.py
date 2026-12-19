#!/usr/bin/env python3
# Purpose: Generate one SRS .sdoc per python-control module, one requirement per public symbol.
# Rationale: The public API is data; generating from the vendored source keeps the SRS complete and in step with the baseline.
# Assumptions: python-control is vendored at python-control/ and modules declare __all__ or use public top-level defs.
# Constraints: Uses only the standard library so it runs without python-control's dependencies.
# Reference: Req: SSS-PORT-001, SSS-PORT-002, SSS-PROC-003
"""Usage: tools/gen_srs.py [python-control dir] [output dir]"""
import ast
import pathlib
import sys

SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "python-control/control")
OUT = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "reqs/srs")
SKIP = {"__init__.py"}

# Citations for the algorithm family of each module. All are unverified
# (SSS-PROC-003): check against the institution's repository and add a URL/DOI
# in the implementing commit.
BENNER = ("P. Benner, Contributions to the Numerical Solution of Algebraic Riccati "
          "Equations and Related Eigenvalue Problems, PhD thesis, TU Chemnitz-Zwickau, 1997")
PENZL = ("T. Penzl, Numerische Loesung grosser Lyapunov-Gleichungen, PhD thesis, "
         "TU Chemnitz, 1998")
GUGERCIN = ("S. Gugercin, Projection Methods for Model Reduction of Large-Scale "
            "Dynamical Systems, PhD thesis, Rice University, 2003")
DOYLE = ("J. C. Doyle, Matrix Interpolation Theory and Optimal Control, PhD thesis, "
         "University of California, Berkeley, 1984")
NIEUWSTADT = ("M. J. van Nieuwstadt, Trajectory Generation for Nonlinear Control "
              "Systems, PhD thesis, California Institute of Technology, 1997")
MILAM = ("M. B. Milam, Real-Time Optimal Trajectory Generation for Constrained "
         "Dynamical Systems, PhD thesis, California Institute of Technology, 2003")
DIEHL = ("M. Diehl, Real-Time Optimization for Large Scale Nonlinear Processes, "
         "PhD thesis, University of Heidelberg, 2001")

MODULE_REFS = {
    "mateqn": [BENNER, PENZL],
    "statefbk": [BENNER, "Paper: J. Kautsky, N. K. Nichols, P. Van Dooren, Robust pole assignment in linear state feedback, Int. J. Control 41(5), 1985"],
    "stochsys": [BENNER],
    "modelsimp": [GUGERCIN, "Paper: B. C. Moore, Principal component analysis in linear systems, IEEE TAC 26(1), 1981"],
    "sysnorm": [DOYLE, "Paper: S. Boyd, V. Balakrishnan, P. Kabamba, A bisection method for computing the H-infinity norm, MCSS 2, 1989"],
    "robust": [DOYLE, "Paper: J. C. Doyle, K. Glover, P. Khargonekar, B. Francis, State-space solutions to standard H2 and H-infinity control problems, IEEE TAC 34(8), 1989"],
    "flatsys": [NIEUWSTADT, MILAM],
    "optimal": [MILAM, DIEHL],
    "margins": ["Paper: P. Seiler, A. Packard, P. Gahinet, An introduction to disk margins, IEEE Control Systems Magazine 40(5), 2020"],
    "delay": ["Book: G. A. Baker, P. Graves-Morris, Pade Approximants, Cambridge University Press, 1996"],
    "descfcn": ["Book: A. Gelb, W. E. Vander Velde, Multiple-Input Describing Functions and Nonlinear System Design, McGraw-Hill, 1968"],
    "passivity": ["Book: S. Boyd et al., Linear Matrix Inequalities in System and Control Theory, SIAM, 1994"],
    "canonical": ["Book: T. Kailath, Linear Systems, Prentice-Hall, 1980"],
}
DEFAULT_REF = "Book: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021"


def public_symbols(path):
    tree = ast.parse(path.read_text())
    defs = {n.name: n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    names = None
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in n.targets):
            names = ast.literal_eval(n.value)
    if names is None:
        names = [k for k in defs if not k.startswith("_")]
    return [(name, defs.get(name)) for name in names]


def describe(node):
    if node is None:
        return "alias", "", ""
    doc = (ast.get_docstring(node) or "").strip().splitlines()
    first = doc[0] if doc else ""
    if isinstance(node, ast.ClassDef):
        return "class", "", first
    return "function", f"({ast.unparse(node.args)})", first


def block(text):
    return text.replace("<<<", "< < <").replace(">>>", "> > >")


def sdoc(mod, relpath, symbols):
    uid_mod = mod.upper().replace("/", "-")
    refs = MODULE_REFS.get(mod.split("/")[0], [DEFAULT_REF])
    out = [f"[DOCUMENT]\nTITLE: SRS {mod}: port of python-control {relpath}\n"]
    for i, (name, node) in enumerate(symbols, 1):
        kind, sig, first = describe(node)
        target = name if kind != "class" else f"struct/trait {name}"
        stmt = (f"control_rs::{mod.replace('/', '::')} SHALL provide {target}, a 1:1 port of "
                f"python-control {kind} ``{name}{sig}`` from {relpath}, with the same "
                f"semantics, defaults and errors (SSS-PORT-002..004) and results "
                f"agreeing per SSS-NUM-001.")
        if first:
            stmt += f"\n\nPython summary: {first.replace('*', '\\*')}"
        comment = "\n".join(
            [f"Ported from: {relpath}, {name}"]
            + [f"Reference (unverified, SSS-PROC-003): {r}" for r in refs])
        out.append(
            f"[REQUIREMENT]\nUID: SRS-{uid_mod}-{i:03d}\n"
            f"TITLE: {name}\nSTATEMENT: >>>\n{block(stmt)}\n<<<\n"
            f"COMMENT: >>>\n{block(comment)}\n<<<\n"
            f"RELATIONS:\n- TYPE: Parent\n  VALUE: SSS-PORT-001\n")
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC)
        if path.name in SKIP or rel.parts[0] in ("tests", "bench", "matlab"):
            continue
        mod = "/".join(rel.with_suffix("").parts)
        symbols = public_symbols(path)
        if not symbols:
            continue
        name = "SRS-" + mod.replace("/", "-") + ".sdoc"
        (OUT / name).write_text(sdoc(mod, f"control/{rel}", symbols))
        print(OUT / name)


if __name__ == "__main__":
    main()
