# SIMD acceleration of time-response simulation and Hessenberg frequency evaluation

## Goal

Vectorize the two hot loops faer does not already cover:

1. The per-step state update in `src/timeresp/simulate.rs` (`matvec`, used by `step_response`, `impulse_response`, `forced_response`, `initial_response`).
2. `HessenbergEvaluator::eval` in `src/linalg_fast.rs` (used by `frequency_response`, `bode`, `nyquist` at large n).

Out of scope: `polyval`/`horner` across frequency points, hand SIMD in other modules.

## Decisions (from planning questions)

| # | Question | Decision |
|---|---|---|
| 1 | ISA selection | Runtime dispatch through `pulp` |
| 2 | Accuracy | Existing test tolerances; FMA and reordering allowed |
| 3 | MIMO traces | Batch per-input traces into one faer matrix-matrix product per step |
| 4 | Scalar code | Keep under `cfg(test)` as an oracle for cross-checks |
| 5 | Complex layout | Split real/imaginary arrays in the Hessenberg evaluator |
| 6 | Threads | SIMD plus `rayon` parallel loop over frequency points |
| 7 | Success bar | Any measurable TP-001 gain at large n |
| 8 | Small n | No regression over 5% at n <= 8; scalar fast path below a cutoff if needed |
| 9 | Dependency | `pulp` direct dependency pinned to faer's 0.22.x |
| 10 | Requirements | New performance SRS entries in `reqs/srs/` before implementation |
| 11 | State layout | Contiguous state per time step, transposed once at the end |
| 12 | Results | Plan results table plus detail in `docs/bench` |

## TODOs

- [x] Save this plan to `plans/` and commit it
- [x] Run TP-001 baseline on an idle machine and record numbers below
- [x] Add performance SRS requirements (time-response simulation, multi-point frequency evaluation, small-n no-regression) in `reqs/srs/`: SRS-TIMERESP-008, SRS-TIMERESP-009, SRS-LTI-010, SRS-LTI-011
- [x] Add `pulp` (0.22.x, matching faer) and `rayon` to `Cargo.toml`
- [x] Keep scalar `matvec` and `HessenbergEvaluator::eval` as `cfg(test)` oracles with cross-check tests
- [x] Simulation: contiguous per-step state buffer, reused output buffers, transpose once at end
- [x] Simulation: batch per-input traces of step/impulse into one faer GEMM per time step
- [x] Simulation: branch-free `pulp` matvec kernel for the single-trace paths (`forced_response`, `initial_response`)
- [x] Hessenberg evaluator: split re/im storage and `pulp` FMA kernels for elimination and back substitution
- [x] Hessenberg evaluator: `rayon` parallel loop over frequency points in the callers
- [x] Small-n check: add scalar cutoff if any n <= 8 case regresses more than 5% (none needed, see Small-n check)
- [ ] Run full test suite; all existing tolerances pass unchanged
- [ ] Rerun TP-001; fill results table here and update `docs/bench`

## Results

Baseline run 2026-12-19 21:39 to 2026-12-20 01:31 on commit 3a2c27f, NOT idle: load average 10.2 at start (two RLICOT `compare` tests running, and from about 00:20 a second `tools/bench_all.py` run from another session). Treat these as noisy; rerun both sides on an idle machine before claiming speedups. Median Rust time, python-control in parentheses. `impulse_response` and `initial_response` are not TP-001 cases. Full log not committed; `docs/bench/results.json` was being overwritten by the other run.

| Case | n | Baseline | After | Speedup |
|---|---|---|---|---|
| frequency_response | 8 | 0.001252 s (py 0.01085 s) | | |
| frequency_response | 16 | 0.002925 s (py 0.01239 s) | | |
| frequency_response | 32 | 0.008981 s (py 0.01832 s) | | |
| frequency_response | 64 | 0.04837 s (py 0.05208 s) | | |
| frequency_response | 128 | 0.3828 s (py 0.2859 s) | | |
| frequency_response | 256 | 2.725 s (py 2.241 s) | | |
| frequency_response | 512 | 19.47 s (py 12.33 s) | | |
| step_response | 8 | 0.0005972 s (py 0.007346 s) | | |
| step_response | 16 | 0.002032 s (py 0.01639 s) | | |
| step_response | 32 | 0.007903 s (py 0.03754 s) | | |
| step_response | 64 | 0.03347 s (py 0.09369 s) | | |
| step_response | 128 | 0.206 s (py 0.3718 s) | | |
| step_response | 256 | 1.676 s (py 3.095 s) | | |
| step_response | 512 | 12.1 s (py 25.45 s) | | |
| forced_response | 8 | 0.0005346 s (py 0.00798 s) | | |
| forced_response | 16 | 0.0009164 s (py 0.006229 s) | | |
| forced_response | 32 | 0.001922 s (py 0.007475 s) | | |
| forced_response | 64 | 0.006107 s (py 0.009745 s) | | |
| forced_response | 128 | 0.02691 s (py 0.02176 s) | | |
| forced_response | 256 | 0.1586 s (py 0.09079 s) | | |
| forced_response | 512 | 1.047 s (py 0.3683 s) | | |
| forced_response | 1024 | 8.901 s (py 3.657 s) | | |

## Small-n check

Baseline commit 3a2c27f against 6c18aa4, the two TP-001 binaries run alternately on 2026-12-20 with `RAYON_NUM_THREADS=1`, load average 3 to 6. Median of 3 runs per build (8 for `frequency_response` n=2), each run itself a criterion median.

| Case | n | Baseline | After | Ratio |
|---|---|---|---|---|
| forced_response | 2 | 0.313 ms | 0.103 ms | 0.33 |
| forced_response | 4 | 0.327 ms | 0.117 ms | 0.36 |
| forced_response | 8 | 0.426 ms | 0.165 ms | 0.39 |
| step_response | 2 | 0.324 ms | 0.203 ms | 0.63 |
| step_response | 4 | 0.345 ms | 0.247 ms | 0.72 |
| step_response | 8 | 0.533 ms | 0.305 ms | 0.57 |
| frequency_response | 2 | 0.638 ms | 0.651 ms | 1.02 |
| frequency_response | 4 | 1.20 ms | 0.80 ms | 0.67 |
| frequency_response | 8 | 2.69 ms | 1.25 ms | 0.47 |

All within the 5% limit of SRS-TIMERESP-009 and SRS-LTI-011, so no scalar cutoff was added. `frequency_response` n=2 is the one close case: its After runs were bimodal (most near 0.63 ms, three of eight near 0.86 ms), which looks like machine noise but is not proven to be.
