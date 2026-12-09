## 2026-12-10 · #244 · what merged static trees cost: a moving static, load, CPU memory, DDGI's passes · implementer (Opus 5.5)

Did (measurement only; no library change):
- New manual page `tools/gpu/pages/trace-merged-statics-cost` (+ `to-csv.ts`). It loads Sponza or Bistro interior as the viewer does and hands it to the three adapter, with the `mergedStatics` lever off or on. Every single-use mesh is marked `giStatic` in both modes. It times the first handover and a second one (until nothing builds, with the main-thread update time), measures the heap after gc and the arrays the trees keep, moves two static objects and times each frame (CPU, submit-to-done wall, and the GPU's span stamped from outside), and times DDGI's `ddgi/trace` and `ddgi/gi-direct`.
- `trace-trim-split`'s frame probe moved to `tools/gpu/pages/trace-bench/frame-probe.ts`, shared. The runner's `GPU_TEST_EXPOSE_GC=1` gives pages `gc()` and exact `performance.memory` (chrome.ts, session.ts, unit test).
- `tlas-oracle` with `VITE_GI_TRACE_LEVERS=merged-statics` now merges: its starting instances get their own meshes and are marked static. Frame 0's moves take every one out, and the page waits for that, then requires every instance to have left and no group to remain.

Verified:
- RTX 3060 Laptop (`--gpu nvidia`, ampere, Chrome 158), one bench-lock hold, with `merged-statics`: `trace-oracle` and `tlas-oracle` PASS. In tlas-oracle, 40 instances (scripted, GPU refit and CPU fallback) and 2,000 (many) merged into one group and all left; 0 mismatches; the GPU refit and the CPU fallback disagreed on 0 of 96,000 rays.
- Intel UHD (`--gpu intel`, gen-12lp), one page at a time, the same two pages: PASS.
- Deliberate break: with `staticChanged` not passed to `trees.update`, tlas-oracle (merged, Intel) failed with "0 of 40 merged instances left". Reverted.
- `pnpm typecheck` clean. `pnpm test`: 2,459 passed. `pnpm lint` is clean except my untracked junction helper.

Not verified: the viewer and X3 by hand; a heap snapshot naming what holds a disposed platform (see Next); merging on a scene with repeated meshes (in both scenes every mesh is single-use).

Numbers (RTX 3060 Laptop; rows `merged-statics-cost/*` in `bench/results/trace-levers.csv`, section in its README). VALID holds: Sponza h2, h7 and h8; Bistro interior h5, h6 and h9. Each hold queued in pmndrs/denoiser's GPU lock, then took gi's bench lock (`--cpu-timed`) and ran one page per mode in a fresh browser, interleaved. Holds started at 51-55 C with 0% thermal samples; the loaded SM median was 1,125-2,055 MHz and the hottest reading 64-82 C. The watcher saw only Intel runs from other sessions. h1 (INVALID, 29% thermal), h3 (no verdict, 3 loaded samples) and h4 (INVALID, 15% thermal) are not quoted. Medians [range]:

| | Sponza instanced | Sponza merged | Bistro int. instanced | Bistro int. merged |
| --- | --- | --- | --- | --- |
| Move frame, wall ms (one-off per object) | 4.0 [3.1-6.0] | 161 [121-205] | 3.6 [2.8-4.5] | 28.5 [27-41] |
| Move frame, CPU / GPU ms | 2.1 / 1.0 | 195 [86-276] / 41 [37-60] | 2.2 / 1.5 | 29.5 / 10.4 |
| New GPU buffers in the move frame | 0 | 1,554 MB | 0 | 285 MB |
| First load, handover to ready (h7, h8 / h5, h6, h9) | 792-800 ms | 859-974 ms | 1,151 [1,022-1,369] ms | 1,156 [1,145-1,416] ms |
| Main thread in that load | 347-357 ms | 549-564 ms | 489 [448-596] ms | 567 [547-769] ms |
| Heap held after settling | 90 MB | 256-268 MB | 42 MB | 65-84 MB |
| Arrays the trees keep | 0 | 251 MB | 0 | 50 MB |
| `ddgi/trace`, 1,024 probes | 2.36 ms | 1.65 ms | 3.07 ms | 2.49 ms |
| `ddgi/gi-direct` | 0.69 ms | 0.40 ms | 2.50 ms | 1.74 ms |

- Sponza's move frames in h2 (195-276 ms CPU) ran while other sessions loaded the CPU; in h7 and h8 they took 86-101 ms. The group's rebuilt tree is placed on the next frame in every move.
- **Recommendation (Dennis decides):** keep merging off by default for now. It is faster in every DDGI pass (about 1.2-1.7x), and it acts only on objects the host marked static. But each marked object's first move, hide or show stalls one frame by about 120-200 ms on Sponza. It also asks for about 1.5 GB of new GPU buffers at once, which could exhaust a 4-6 GB GPU. On top of that it keeps 170 MB more JS heap. Turn it on by default once a leave rebuilds only part of the scene (smaller groups) and doesn't allocate the whole group's build buffers again.

Next:
- **Platform leak (separate issue):** a disposed `GIPlatformImpl` stays reachable until its device is lost (`docs/notes/2026-12-10-platform-disposed-platform-held-until-device-lost.md`). Likely cause: the `device.lost.then` closure, plus `PlatformRayQueries.creating`. Confirmed with WeakRefs; there was no heap snapshot.
- **#244 / pmndrs/bvh:** bounded group rebuilds (spatial groups, a leave rebuilding one part), and build buffers reused across versions.
- A scene with repeated meshes (Bistro exterior) to see what merges when hosts mark everything.
