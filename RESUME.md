# RESUME: #244 merged statics costs (paused 2026-12-09, Dennis travelling)

Branch `measure/issue-244-merged-statics-costs` (from origin/main 1dbbe407). Measurement only; no library change. No PR yet. Delete this file before the PR.

## Done
- New manual page `tools/gpu/pages/trace-merged-statics-cost` (+ `to-csv.ts`): Sponza / Bistro interior through the three adapter, lever off ("instanced") vs on ("merged"), every single-use mesh marked `giStatic` in both modes. Measures load (handover to trees ready, main-thread update ms, long tasks), JS heap + arrays the trees keep, two static objects moved (per-frame CPU / wall / stamped GPU span until the group switch, then until settled), DDGI `ddgi/trace` and `ddgi/gi-direct` at 1,024 probes/frame.
- `tools/gpu/pages/trace-bench/frame-probe.ts`: `trace-trim-split`'s FrameProbe moved out to share (trim-split imports it; typecheck clean, page not re-run).
- Runner: `GPU_TEST_EXPOSE_GC=1` adds `--js-flags=--expose-gc --enable-precise-memory-info` (chrome.ts, session.ts, unit test).
- `tlas-oracle` with `VITE_GI_TRACE_LEVERS=merged-statics`: starting instances get own meshes + `static`, frame 0's moves make all leave; waits for that, requires all left and 0 groups. NOT RUN yet.
- Checks: `pnpm typecheck` clean; eslint clean on changed files; `vitest run tools/gpu` 201 passed. Full `pnpm lint && pnpm test` not run yet.
- Untracked helpers in the worktree: `.hold-244.sh` (denoiser FIFO lock -> bench lock --cpu-timed --cool-below 56 -> one page run per mode in a fresh browser, order I,M,M,I), `.watch-244.ps1` (logs other headless browsers: OURS / INTEL / OTHER), `.junction-244.cjs` (assets/downloads junction; `make` / `remove`; removed now).

## Numbers so far (RTX 3060 Laptop, Chrome 158, Sponza only)
Hold h2 VALID (start 55 C, 0% of 14 loaded samples throttled, loaded SM median 1,125 MHz; watcher: only our Chrome and Intel runs). Rows in `bench/results/trace-levers.csv` (`merged-statics-cost/h2/...`). Runs I, M, M, I:
- Load, handover to trees ready: instanced 1,590 / 1,478 ms, merged 1,851 / 1,671 ms. Main-thread update ms: instanced 753 / 729, merged 1,155 / 996 (one long task each, the first update).
- Move of a merged static (1,560 or 46,285 triangles): move frame CPU 195-276 ms, wall 157-205 ms, GPU span 39-60 ms; the group's tree without it is placed on the next frame; the move frame makes ~1,554 MB of new GPU buffers (H-PLOC rebuild of the whole 448-instance group). Instanced: move frame ~4-6 ms wall, +0-1 ms.
- Arrays the trees keep when merged: 81.8 MB (merged-away meshes) + 169.4 MB (the group's world-space version) = 251 MB; instanced 0.
- DDGI passes, merged vs instanced: `ddgi/trace` 1.42 / 1.65 vs 2.27 / 2.26 ms; `ddgi/gi-direct` 0.34 / 0.40 vs 0.64 / 0.61 ms.
- Heap delta (settled less before handover): instanced +11 / +18 MB, merged -32 / +192 MB. NOT reliable yet: the first handover in a page also frees load leftovers. Use the tree-array accounting, or fix the baseline (e.g. an untimed warm-up handover first).
INVALID / not used: h1 (Sponza, 2 rounds in one page; 2 of 7 loaded samples throttled; also a disposed platform's heap never fell, so later runs started on leftovers). Intel debug run (not timing).

## Next
1. Holds still owed: Bistro interior x3, Sponza x2 more (`bash .hold-244.sh h3-bistro bistro-interior`, then to-csv with `--hold` and `--clock-file`). Recreate the junction first (`node .junction-244.cjs make`). Don't run CPU-heavy work during a hold (it's --cpu-timed).
2. Correctness: RTX in one hold `VITE_GI_TRACE_LEVERS=merged-statics pnpm test:gpu --gpu nvidia --filter trace-oracle,tlas-oracle`; Intel one page at a time.
3. Fix the heap baseline, then note, progress entry, TASKS row (#53), PR "Part of #244" with a recommendation.
- Likely library leak (Next, not this task): a disposed GIPlatformImpl stays reachable (`device.lost.then` closure in gi-platform.ts), and `PlatformRayQueries.creating` still holds the resolved SceneTrees after `dispose` sets `trees = null`; the heap did not fall after dispose. Unverified by heap snapshot.
- Early read for the recommendation: merging is faster for DDGI (about 1.4-1.8x) but a static object's first move costs a ~200 ms hitch and a ~1.5 GB transient GPU allocation on Sponza, plus ~250 MB CPU arrays. Leaning: keep it off by default until the group rebuild is cheaper (smaller groups, or rebuild off the frame).
