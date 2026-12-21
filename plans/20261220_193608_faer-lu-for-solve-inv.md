# Replace the hand-written LU in `solve`, `csolve` and `inv` with faer's partial-pivot LU

## Context

Profiling `forced_response` after the SIMD plan (`plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md`) showed that about 90% of its time at large n is one matrix exponential (`linalg::expm`) of size n+16, and that more than half of that is the final `solve`. `solve` calls the hand-written `lu_solve` (`src/linalg.rs:183`), which is unblocked, works on nested `Vec`s and steps down columns in back substitution.

Scratch measurements (load average 6–7, rough):

| Matrix size | `linalg::solve` | faer `partial_piv_lu().solve` |
|---|---|---|
| 160 | 0.006 s | 0.0008 s |
| 320 | 0.071 s | 0.007 s |
| 640 | 0.56 s | 0.040 s |
| 1280 | 6.36 s | 0.33 s |

`lu_solve` backs `solve` and `csolve`; `inv` calls `solve`. About 35 call sites in 12 modules use them, so every caller should speed up.

`det` already uses faer's `determinant()` (`src/linalg.rs:257`), so its TODO is a check, not a rewrite.

## Decisions

| # | Question | Decision |
|---|---|---|
| 1 | Which paths switch to faer's LU | `solve`, `csolve` and `inv` |
| 2 | When to raise python's "Singular matrix" error | Exactly zero or NaN pivot on the U diagonal, the same rule as today and as numpy/LAPACK `getrf` |
| 3 | Acceptable drift | Existing test tolerances; every current test passes unchanged |
| 4 | Old `lu_solve` | Kept under `cfg(test)` as an oracle, with a cross-check test |
| 5 | `det` | Included: confirm it is faer-backed and covered by a test |
| 6 | `inv` | Uses faer's LU inverse directly, with the same singular check |
| 7 | Threads | faer `Par::rayon(0)` above a measured size cutoff, `Par::Seq` below it |
| 8 | Small matrices | No more than 5% slower at n ≤ 8; keep the old LU below a cutoff only if faer is slower |
| 9 | Requirements | New SRS requirements in `reqs/srs/SRS-statesp.sdoc`, committed before code |
| 10 | Measurement | Targeted old-vs-new timings first, then a full TP-001 rerun at the end |
| 11 | Rayon cutoff | Measured at n = 64..1024, then fixed and recorded here |
| 12 | Results | In this plan and in `docs/bench` |

## Notes

- `tools/bench_all.py` sets `RAYON_NUM_THREADS=1`, so TP-001 measures the single-thread path. The rayon gain is measured separately.
- faer's LU does not fail on a singular matrix. The check reads the U diagonal after factorization.
- Complex `csolve` uses faer's `c64` LU with the same rule.

## TODOs

- [x] Save this plan to `plans/` and commit it
- [x] Write SRS-STATESP-012 (faer-backed `solve`/`csolve`/`inv`, singular rule, tolerance) and SRS-STATESP-013 (no more than 5% slowdown at n ≤ 8) in `reqs/srs/SRS-statesp.sdoc`
- [x] Keep `lu_solve` as a `cfg(test)` oracle with tests comparing `solve`, `csolve` and `inv` against it, including singular inputs
- [ ] Measure faer LU single- and multi-threaded at n = 64..1024 and record the rayon cutoff here
- [ ] Switch `solve` and `csolve` to faer's partial-pivot LU with the singular-pivot check and the measured cutoff
- [ ] Switch `inv` to faer's LU inverse with the same check
- [ ] Confirm `det` is faer-backed and add a test if none covers it
- [ ] Small-n check: old vs new at n = 2, 4, 8, no more than 5% slower
- [ ] Targeted timings: `forced_response`, `c2d`, `step_response` and other `solve` callers, old vs new builds alternated
- [ ] Run the full test suite
- [ ] Full TP-001 rerun; record results here and in `docs/bench`

## Results

(Filled in after the measurements.)
