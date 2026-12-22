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
| 7a | Threads elsewhere | Only the LU threads. faer's `rayon` feature is on, and a `ctor` load-time function sets faer's global default back to `Par::Seq`; the LU passes its own `Par` |
| 8 | Small matrices | No more than 5% slower at n ≤ 8; keep the old LU below a cutoff only if faer is slower |
| 9 | Requirements | New SRS requirements in `reqs/srs/SRS-statesp.sdoc`, committed before code |
| 10 | Measurement | Targeted old-vs-new timings first, then a full TP-001 rerun at the end |
| 11 | Rayon cutoff | Measured at n = 64..1024, then fixed and recorded here |
| 12 | Results | In this plan and in `docs/bench` |

## Notes

- `tools/bench_all.py` sets `RAYON_NUM_THREADS=1`, so TP-001 measures the single-thread path. The rayon gain is measured separately.
- faer's LU does not fail on a singular matrix. The check reads the U diagonal after factorization.
- Complex `csolve` uses faer's `c64` LU with the same rule.

## Rayon cutoff measurement

faer 0.24.4 `partial_piv_lu().solve`, single-threaded (`Par::Seq`) against `Par::rayon(0)` on 8 cores, median time, with faer's `rayon` feature enabled in a scratch crate. Load average 2.7–3.3, two runs; the second run is shown for n ≥ 64, the first for n < 64.

| n | RHS | Seq | Rayon | Rayon / Seq |
|---|---|---|---|---|
| 32 | 32 | 18 µs | 18 µs | 0.96 |
| 64 | 64 | 111 µs | 306 µs | 2.77 |
| 128 | 128 | 0.85 ms | 14.0 ms | 16.5 |
| 256 | 256 | 4.6 ms | 16.4 ms | 3.56 |
| 384 | 384 | 15.0 ms | 15.9 ms | 1.06 |
| 512 | 512 | 48.5 ms | 82.4 ms | 1.70 |
| 1024 | 8 | 62 ms | 394 ms | 6.39 |
| 1024 | 1024 | 236 ms | 404 ms | 1.71 |

Rayon was never reliably faster at any size up to 1024, with 8 or n right-hand sides. The first run had Rayon ahead only at 384×384 (0.90) and 512×512 (0.72); the second run reversed both. The user kept decision 7 (Rayon for large n), so the measurement was extended to larger sizes (load average 2.2 at start, 4.4 at end, one run):

| n | RHS | Seq | Rayon | Rayon / Seq |
|---|---|---|---|---|
| 768 | 8 | 29 ms | 81 ms | 2.77 |
| 768 | 768 | 86 ms | 65 ms | 0.75 |
| 1024 | 8 | 60 ms | 143 ms | 2.37 |
| 1024 | 1024 | 221 ms | 167 ms | 0.76 |
| 1536 | 8 | 186 ms | 115 ms | 0.62 |
| 1536 | 1536 | 847 ms | 444 ms | 0.52 |
| 2048 | 2048 | 1.50 s | 0.93 s | 0.62 |
| 3072 | 3072 | 5.00 s | 1.61 s | 0.32 |
| 4096 | 4096 | 11.1 s | 4.36 s | 0.39 |

At n = 768 and 1024 the result depends on the run and on the number of right-hand sides. From n = 1536 Rayon is faster for both 8 and n right-hand sides. Cutoff: Rayon for matrices of size 1536 or more, `Par::Seq` below.

Side effect found: faer's `rayon` feature is off in this project (`default-features = false`). Turning it on changes faer's global default parallelism from `Seq` to `Rayon(0)` for every faer operation in the library, not only the LU.

## Small-n check

Old LU (`eed49b7`) against faer LU (`17408f0`), separate release builds of a scratch program alternated, 200 000 calls per timing, median of 5 runs (n = 2, 4, 8) and 3 runs (n ≥ 8, second table). `solve` and `csolve` use 2 right-hand sides. Load average 7–9 for the first table, 3–7 for the second.

| n | `solve` | `csolve` | `inv` |
|---|---|---|---|
| 2 | 264 → 397 ns (1.51) | 293 → 396 ns (1.35) | 281 → 516 ns (1.84) |
| 4 | 472 → 565 ns (1.20) | 696 → 615 ns (0.88) | 568 → 1140 ns (2.01) |
| 8 | 1316 → 1259 ns (0.96) | 2356 → 1404 ns (0.60) | 2030 → 2580 ns (1.27) |

New / old time from the second run:

| n | `solve` | `csolve` | `inv` |
|---|---|---|---|
| 8 | 0.79 | 0.59 | 1.19 |
| 12 | 0.76 | 0.48 | 1.03 |
| 16 | 0.58 | 0.43 | 0.62 |
| 24 | 0.37 | 0.37 | 0.55 |
| 32 | 0.29 | 0.32 | 0.29 |

Result: SRS-STATESP-013 fails. `solve` is slower below n = 8, `csolve` at n = 2, and `inv` below n = 16. Decision 8 keeps the old LU below a cutoff; candidate cutoffs are n < 8 for `solve` and `csolve` and n < 16 for `inv`.

### After the small-size fallback (187b4e4)

`solve` and `csolve` use the original LU below n = 8 and `inv` below n = 16. Same method as above, old `eed49b7` against the working tree that became `187b4e4`, median of 5 runs, load average 13–21.

| n | `solve` | `csolve` | `inv` |
|---|---|---|---|
| 2 | 0.97 | 0.98 | 0.97 |
| 4 | 0.99 | 1.05 | 0.94 |
| 7 | 1.01 | 1.02 | 1.05 |
| 8 | 0.97 | 0.60 | 0.96 |
| 15 | 0.68 | 0.42 | 1.00 |
| 16 | 0.52 | 0.40 | 0.65 |

Result: SRS-STATESP-013 is met. Every case is at most 1.05; below the cutoffs both builds run the same LU, so the spread is load noise.

## TODOs

- [x] Save this plan to `plans/` and commit it
- [x] Write SRS-STATESP-012 (faer-backed `solve`/`csolve`/`inv`, singular rule, tolerance) and SRS-STATESP-013 (no more than 5% slowdown at n ≤ 8) in `reqs/srs/SRS-statesp.sdoc`
- [x] Keep `lu_solve` as a `cfg(test)` oracle with tests comparing `solve`, `csolve` and `inv` against it, including singular inputs
- [x] Measure faer LU single- and multi-threaded at n = 64..1024 and record the rayon cutoff here
- [x] Switch `solve` and `csolve` to faer's partial-pivot LU with the singular-pivot check and the measured cutoff
- [x] Switch `inv` to faer's LU inverse with the same check
- [x] Confirm `det` is faer-backed and add a test if none covers it
- [x] Small-n check: old vs new at n = 2, 4, 8, no more than 5% slower
- [ ] Targeted timings: `forced_response`, `c2d`, `step_response` and other `solve` callers, old vs new builds alternated
- [ ] Run the full test suite
- [ ] Full TP-001 rerun; record results here and in `docs/bench`

## Results

(Filled in after the measurements.)
