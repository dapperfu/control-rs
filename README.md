# control-rs

A Rust port of [python-control](https://github.com/python-control/python-control),
the Python Control Systems Library: LTI models (`StateSpace`, `TransferFunction`,
`FrequencyResponseData`), interconnection, time and frequency response, state
feedback (LQR, pole placement), Lyapunov and Riccati solvers, model reduction,
nonlinear I/O systems, optimal control and flat systems.

## Status: proof of concept

This crate is mostly a proof of concept. python-control's API leans on Python's
calling conventions: keyword arguments with defaults, optional and positional
arguments that change meaning by type, and functions that accept scalars,
lists, arrays or systems interchangeably. Rust has none of these, so a 1:1 port
ends up with option structs, builder calls and explicit conversions where Python
needs one short call. The result is correct but more verbose to write by hand
than the Python original, and it is not a drop-in replacement for interactive
or notebook use.

Where it may earn its keep is inside an agentic program: generated code
calling a control library where memory safety, no Python runtime, no GIL, and
fast small-system calls matter more than terse syntax. An agent does not mind
writing the option struct.

### Same problem, three languages

LQR design for `ẋ = [0 1; -2 -3]x + [0; 1]u`, `y = [1 0]x`, with
`Q = diag(10, 1)`, `R = 1`, then the closed-loop step response.

**MATLAB**

```matlab
A = [0 1; -2 -3];  B = [0; 1];  C = [1 0];  D = 0;
K = lqr(A, B, diag([10 1]), 1);
[y, t] = step(ss(A - B*K, B, C, D));
```

**python-control**

```python
import numpy as np
import control as ct

A = np.array([[0, 1], [-2, -3]]); B = np.array([[0], [1]]); C = [[1, 0]]; D = 0
K, S, E = ct.lqr(A, B, np.diag([10, 1]), 1)
resp = ct.step_response(ct.ss(A - B @ K, B, C, D))
```

**control-rs** ([examples/lqr_step.rs](examples/lqr_step.rs))

```rust
use control_rs::iosys::IoOptions;
use control_rs::linalg::{diag, mat};
use control_rs::lti::System;
use control_rs::statefbk::{LqrOptions, lqr};
use control_rs::statesp::ss;
use control_rs::timeresp::{StepResponseOptions, step_response};

fn main() -> control_rs::error::Result<()> {
    let a = mat(&[&[0.0, 1.0], &[-2.0, -3.0]])?;
    let b = mat(&[&[0.0], &[1.0]])?;
    let c = mat(&[&[1.0, 0.0]])?;
    let d = mat(&[&[0.0]])?;  // no scalar shorthand: D must be a 1x1 matrix
    let q = diag(&[10.0, 1.0]);
    let r = mat(&[&[1.0]])?;  // likewise R

    // Borrowed views, an explicit `None` for the cross term N, and an options struct
    // replace Python's positional/keyword defaults.
    let (k, _s, _e) = lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), None, &LqrOptions::default())?;
    let acl = &a - &b * &k;
    let sys: System = ss(acl, b, c, d, &IoOptions::default())?.into();
    let resp = step_response(&sys, None, &StepResponseOptions::default())?;
    Ok(())
}
```

The math lines are the same. The Rust version adds six `use` lines, float
literals everywhere (`0.0`, not `0`), a matrix for every scalar, `?` on each
fallible call, `.as_ref()` borrows, explicit `None` for every optional argument,
a `Default` options struct per call, and an `.into()` to the `System` enum.
Rust and python-control give the same `K = [1.7417, 0.6720]` and the same
time vector. The MATLAB snippet was not run here.

## Goals

- **Behavioral parity.** Match python-control results within a normwise
  tolerance of `rtol 1e-9`, `atol 1e-12` (`SSS-NUM-001`).
- **Test parity.** Every python-control test is ported to `tests/` or listed in
  [tests/OMITTED.md](tests/OMITTED.md) with a reason; see
  [tests/PORTING.md](tests/PORTING.md).
- **Requirements traceability.** Behavior is specified in [reqs/](reqs/)
  (SSS, SRS, test procedures) and referenced from code and commits.
- **No Python or Fortran at run time.** Pure Rust linear algebra
  ([faer](https://crates.io/crates/faer)) plus [RLICOT](../RLICOT) in place of
  slycot/SLICOT.
- **Logical module layout** mirroring python-control (`statesp`, `xferfcn`,
  `statefbk`, `timeresp`, `freqplot`, `nlsys`, …).

## Benchmarks

Speedup of control-rs over python-control (python time ÷ Rust time; above 1×
means Rust is faster) on random stable systems of state dimension *n*.
Only results that agree within tolerance are timed.

| Function | n=2 | n=16 | n=128 | n=512 |
| --- | --- | --- | --- | --- |
| `lyap` | 15.7× | 1.1× | 0.6× | 0.4× |
| `dlyap` | 31.7× | 4.7× | 0.6× | mismatch |
| `care` | 23.7× | 1.4× | 1.0× | timeout |
| `dare` | 48.4× | 3.1× | 2.2× | timeout |
| `lqr` | 18.5× | 1.3× | 1.4× | timeout |
| `dlqr` | 54.9× | 2.6× | 2.8× | timeout |
| `place` | 94.0× | mismatch | timeout | timeout |
| `ctrb` | 24.1× | 10.6× | 1.6× | mismatch |
| `obsv` | 14.5× | 6.4× | 0.9× | mismatch |
| `poles` | 16.1× | 0.8× | 1.0× | 1.5× |
| `zeros` | 55.9× | 2.7× | 0.6× | 1.4× |
| `ss2tf` | 169.7× | 3.5× | 1.3× | timeout |
| `tf2ss` | 212.8× | 75.0× | mismatch | mismatch |
| `c2d` | 19.6× | 3.6× | 0.5× | 0.4× |
| `frequency_response` | 26.1× | 2.1× | 0.3× | timeout |
| `step_response` | 19.7× | 7.9× | 0.6× | timeout |
| `forced_response` | 20.4× | — | — | — |
| `gram`, `minreal`, `hankel_singular_values`, `balanced_reduction` | no slycot | no slycot | no slycot | no slycot |

- **mismatch**: Rust and Python results differ beyond tolerance (usually an
  ill-conditioned problem at that size), so no timing is reported.
- **timeout**: one side exceeded 60 s.
- **no slycot**: python-control needs slycot for these and it was not
  installed; the Rust versions run (see `docs/bench/results.json`).

Takeaway: Rust wins by 15–200× on small systems, where Python call overhead
dominates. For large *n* the dense kernels are on par with or slower than
numpy/scipy's LAPACK, and several large cases still time out.

Setup: Intel Core Ultra 7 355, Linux 7.0, rustc 1.98.1, Python 3.12.3,
numpy 2.5.5, scipy 1.15.2, single-threaded BLAS. Rust timed with criterion
(median of 10), Python with `timeit` (median of 10 after warm-up). Raw data
with IQRs: [docs/bench/results.json](docs/bench/results.json). Reproduce with
`tools/bench_all.py`.

## Building

```bash
cargo build --release
cargo test
```

The optional `plot` feature enables plotting through `plotters`. The crate
expects RLICOT checked out next to it at `../RLICOT`.

## License

BSD-3-Clause, as python-control.
