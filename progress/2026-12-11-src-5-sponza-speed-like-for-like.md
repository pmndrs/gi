# 2026-12-11 · SRC.5 · Speed on example 11's Sponza, timed the same way on both solvers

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
- The port timed kernel by kernel: the arm is written and has not run.
- The changed panel has not been looked at in a browser.
- Windows.

**Next.**

- Rerun the page when the GPU is quiet, with the port kernel by kernel, to set its tracing beside our 3.6 ms. The port's solver time leaves out its per-pixel gather (NOTES, 2026-12-02), so whole frames stay the comparison.
- Then the tracing itself: the two trace kernels are where a saving has to come from. What is already known (NOTES, 2026-11-28): our nearest-hit walk measured 1.23 times the port's on the same rays on the gallery, mostly unexplained.
- Why the rebuilt solver's whole frame moved 6.5 to 8.9 ms between rounds on the same view.
