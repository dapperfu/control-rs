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
- [ ] Run TP-001 baseline on an idle machine and record numbers below
- [ ] Add performance SRS requirements (time-response simulation, multi-point frequency evaluation, small-n no-regression) in `reqs/srs/`
- [ ] Add `pulp` (0.22.x, matching faer) and `rayon` to `Cargo.toml`
- [ ] Keep scalar `matvec` and `HessenbergEvaluator::eval` as `cfg(test)` oracles with cross-check tests
- [ ] Simulation: contiguous per-step state buffer, reused output buffers, transpose once at end
- [ ] Simulation: batch per-input traces of step/impulse into one faer GEMM per time step
- [ ] Simulation: branch-free `pulp` matvec kernel for the single-trace paths (`forced_response`, `initial_response`)
- [ ] Hessenberg evaluator: split re/im storage and `pulp` FMA kernels for elimination and back substitution
- [ ] Hessenberg evaluator: `rayon` parallel loop over frequency points in the callers
- [ ] Small-n check: add scalar cutoff if any n <= 8 case regresses more than 5%
- [ ] Run full test suite; all existing tolerances pass unchanged
- [ ] Rerun TP-001; fill results table here and update `docs/bench`

## Results

| Case | n | Baseline | After | Speedup |
|---|---|---|---|---|
| | | | | |
