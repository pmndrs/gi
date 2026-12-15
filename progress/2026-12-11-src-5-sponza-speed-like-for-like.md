# 2026-12-11 · SRC.5 · Speed on example 11's Sponza, timed the same way on both solvers

**Superseded the same day** by `2026-12-11-src-5-sponza-speed-clean-run.md`: the numbers below came from runs another project's GPU jobs disturbed. Read that entry for the numbers.

**Did.**

- Example 11's panel showed different work for the two solvers: the rebuilt solver's whole frame ("GPU frame span") against the port's solver alone ("RC compute"). Dennis's 9 ms against 7.2 ms was those two. The panel now shows the same two lines on both: "Whole frame on the GPU" and "Solver alone".
- New manual GPU page `rc-split-sponza-timing`: example 11's Sponza with the demo's settings, 1920 × 1080 displayed and 960 × 540 rendered, on a still view and on the scripted walk, each timed back to back and at the display's rate, both solvers measured the same way. It can also time the port kernel by kernel and run the rebuilt solver with the scene in one tree.
- Example 11 gains `statics=merged` (measuring): the fixed meshes share one ray tracing tree, the platform's merged-statics lever.

**Measured.** Apple M5 Pro, metal-3, headless Chrome through the bench lock, one clean run of two rounds (medians, GPU ms, back to back):

| | Whole frame, rebuilt | Whole frame, port | Solver alone, rebuilt | Solver alone, port |
|---|---|---|---|---|
| Still, round 1 | 6.47 | 6.68 | 4.90 | 4.61 |
| Still, round 2 | 8.85 | 6.69 | 6.90 | 4.76 |
| Walk, round 1 | 7.98 | 6.14 | 6.37 | 4.30 |
| Walk, round 2 | 7.89 | 5.82 | 6.31 | 4.04 |

- So the gap is real but smaller than the panel made it look: the rebuilt solver's whole frame is level with the port's in one round of four and 1.8 to 2.2 ms behind in the other three. The rebuilt solver's rounds differ from each other by more than the port's do (6.5 against 8.9 ms for the same still view), which is not explained.
- Where the rebuilt solver's time goes, still view, round 1: tracing the first-bounce rays 1.83 ms, tracing the second-bounce rays 1.79 ms, everything else 1.3 ms together (history 0.28, merge 0.28, shading 0.29, probes 0.22, making rays 0.18). Tracing is three quarters of it.
- Probes alive, still view: rebuilt 11,524 / 3,277 / 940 / 276, port 10,585 / 3,928 / 1,428 / 554, of 16,200 / 6,750 / 2,250 / 750.
- One tree for the fixed meshes does not help here: the demo's Sponza is only three meshes (the platform reports 3 merged into 1 group). In the one clean pair, the walk's solver took 5.03 ms with one tree and 5.18 ms without.

**Verified.** Typecheck, lint, unit tests (251 in `examples` and `packages/radiance-cascades`). The first GPU run above passed in 48.6 s.

**Not verified.**

- The second GPU run, with the one-tree arm, overlapped GPU jobs of another project on this Mac (the pathtracer's `bench/runner/run.ts`, which does not take this repo's lock): it took 248.8 s and most of its rows read 20 to 120 ms. Only its rows that match the first run are quoted. The numbers above are therefore one run.
- The changed panel has not been looked at in a browser.
- Windows.

**Third run, the port timed kernel by kernel (same day).** The pathtracer's jobs were still running, so about half of this run's rows are spoiled (10 to 40 ms). The rows below are the ones that read like the clean first run; treat them as one more sample, not a settled result. GPU ms, back to back:

| | Rebuilt | Port |
|---|---|---|
| Tracing both bounces, with the add to the probes | 3.6 to 4.0 (two fused kernels) | about 3.1 to 3.2 (`Trace` 1.1 to 1.2, `TraceSecondary` 1.2, four `Accumulate` kernels 0.75) |
| Every other solver pass | about 1.3 | about 0.7 (four `Merge` 0.36, `Irradiance` 0.12, two `Gather` 0.12) |
| Solver alone | 4.8 to 5.4 | 3.8 to 4.1 |
| Whole frame | 7.1 to 7.7 | 6.0 to 6.2 |

- So there is no single slow thing. The rebuilt solver is about 1.2 times the port in tracing (about 0.5 ms) and about twice the port in the small passes (about 0.6 ms). Timing every pass adds 0.2 to 0.3 ms to the rebuilt solver's whole frame and nothing to the port's (NOTES, 2026-11-28), so part of the whole-frame gap is the measuring.
- One tree for the fixed meshes read about 10% less tracing in the walk's two rounds (3.24 and 3.37 ms against 3.61 and 4.28), a small gain at most.

**Next.**

- A rerun on a quiet GPU, with the pass timers off on both arms (`passes=0`), for the whole-frame gap without the measuring in it.
- The small passes are the new finding: history, merge, shading, probes and making rays take 1.3 ms where the port's equivalents take 0.7.
- Then the tracing itself: the two trace kernels are where a saving has to come from. What is already known (NOTES, 2026-11-28): our nearest-hit walk measured 1.23 times the port's on the same rays on the gallery, mostly unexplained.
- Why the rebuilt solver's whole frame moved 6.5 to 8.9 ms between rounds on the same view.
