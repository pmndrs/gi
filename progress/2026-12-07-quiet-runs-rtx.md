## 2026-12-07 · #110 #22 #16/#212 #23 #192 #15 #24 #169 · quiet timing runs on the RTX 3060 · measurer (Opus 5.5)

Did: timed each issue's owed run on the RTX 3060 Laptop (`vendor=nvidia architecture=ampere`, headless Chrome 158.0.8127.108), main at 8df5d86d. Each run was a separate `bench-lock run` hold. Before each hold it waited for an idle GPU, and inside the hold it waited for the temperature to settle (≤ 54 C, or a 3-minute floor under 66 C). New page `tools/gpu/pages/ddgi-resting-cost` (manual) times #212's resting on against off; no library code changed. Only VALID runs are quoted below. INVALID runs are counted but their numbers are left out of the CSVs.
Verified: lint and typecheck of the new page. The verdicts are the bench lock's own (start temperature, thermal share). Every run's adapter was NVIDIA Ampere.
Not verified: #110's accuracy half: `cycles-untextured-gi.exr` exists only in `bench/references/sponza/colonnade-from-the-floor/invalid-zero-albedo-table-2026-11-28/`, so it was skipped. #192: X3's frame time has no page (X3 is paced by rAF, and its stats time only GI's passes), and rebuilding the 448-draw copy isn't cheap, so it's owed. #15: the `04-moving-objects` spike and the saved-bake start-up on a big scene have no page, so they're owed. #169's Intel half: see below.

Numbers (rows in `bench/results/timing.csv`, `three-composite.csv`, `native.csv`):

| Run | Result (VALID runs) | VALID / tries | Start temp |
| --- | --- | --- | --- |
| #110 upscaler cost, Sponza 2560×1440 | own compute: Performance 1.58 ms, Quality 1.76 ms (1 Dec: 1.57 / 1.75). Showing GI through Performance: composite 0.648, + half GTAO 0.996, + full GTAO 1.861 ms | 1 / 4 | 48 C |
| #22 Bistro exterior, budget 2 ms ±10% | 1.654 ms at 170 probes **FAIL**; 1.814 at 238 PASS; 1.638 at 186 **FAIL**. Median 1.654 (−17%) | 3 / 7 | 64, 55, 52 C |
| #212 still Sponza, 512 probes a frame, GI GPU ms median | off 1.894 / 1.827 / 3.317, on 0.666 / 0.685 / 1.426. Medians: off 1.894, on 0.685 (−64%). On lists 21-22 probes a frame; 18,819 of 19,425 rest | 3 / 5 | 57, 50, 54 C |
| #23 Sponza scene copy, main-thread ms | 1,374.6 / 1,073.7 / 1,029.6, median 1,073.7 (bar 150; Nov 816) | 3 / 4 | 55, 55, 49 C |
| #15 budget 2 ms + start-up | Cornell 955 probes at 1.949 ms, two-room 619 at 1.961, Sponza 118 at 1.844 (all PASS). First GI shown from creation: 1.95 / 1.90 / 3.06 s | 3 / 3 | 46-47 C |
| #24 native, Sponza, our grid (19,425 probes) | trace / blend ms: 256 rays 9.41, 9.88, 10.08 / 3.19, 3.46, 3.41 (medians 9.88 / 3.41); 128 rays 6.90 / 2.35; 64 rays 4.87 / 1.44 | no verdict (5 runs) | 46-48 C |

Flags:
- **The GPU's clock state.** #15's three runs and #212's run 5 ran at a 780-847 MHz loaded clock with 0% power or thermal limit: the low clock state M2 recorded. Their milliseconds are VALID by the rule, but they are slow-clock numbers: Sponza calibrated 118 probes (M1 268, M2 154), and #212's run 5 reads about 1.8× its other runs. The on/off ratio held at 0.35-0.43.
- **#22's calibration varies between VALID runs.** It took 6.3-6.5 µs a probe on the two failing runs and 4.9 on the passing one, so the batch is set short and the update lands 17% under budget.
- **#212's p95 is high** in both variants (3-7 ms against medians of 0.7-1.9).
- **Contention.** Another project's bench (pmndrs/pathtracer `bench/runner/run.ts --page wf-sched-ab`) ran on the RTX outside our lock, twice, once during my hold. Dennis's desktop Chrome also used 98% of the GPU for a while. The runs that overlapped were discarded.
- **#24 is "no verdict".** The minimized harness never shows 70% use in nvidia-smi (known, bench/results README). Its runs started at 46-48 C and ended at 55-58 C. The 128 and 64-ray runs ran at 847-945 MHz against 1,252-1,335 at 256.

#169, the full suite on the RTX (correctness, in four lock holds: `ddgi-*`, `radiance-cache-*`, `rc-*` and `three-*`, then the rest; 123 non-manual pages, with `wgsl-error` left out): 120 ran, **118 PASS, 2 FAIL**, and 3 were left out by the runner because the optional sibling `@pathtracer/mlp` isn't cloned (`radiance-cache-neural-tail`, `rc-split-bounce-energy`, `rc-split-bounce-network`). No browser was replaced.
- All 30 `ddgi-*` pages pass. 27 of the 29 radiance-cache pages that ran pass, including `change-noise` (798 s), `stability`, `stability-sharc`, `temporal` and `denoiser-change`.
- **FAIL `radiance-cache-depth-motion`:** "60 buffer(s) mapped during pan frames", in every variant. Its accuracy gate itself passes (99.7% of velocity's gain kept).
- **FAIL `radiance-cache-probe-mask`:** "encodeScreen submitted 0 times and mapped 6 buffers".
- A lead for both, not checked: 231bcdc4 (#107) reads the world cache's cell count back each frame.
- `examples-site` and `rc-rail` failed at first on my own build: Git Bash rewrote `PAGES_BASE=/gi/`, which NOTES already warns about. Rebuilt from PowerShell, both pass.
- The runner's self-tests (`wgsl-error`, the no-WebGPU Chrome) run only without a filter, so they were not run.

#169's Intel half, on the Intel UHD (`vendor=intel architecture=gen-12lp`, correctness only, with no other run on Intel at the time). It used the same chunks, but only the 11 radiance-cache pages that take under 10 s on the RTX. The other 19 radiance-cache pages (`change-noise`, `stability` and the like) would take hours on Intel and are still owed.
- **Batched: 90 of 102 pass.** 11 pages lost the device with `DXGI_ERROR_DEVICE_HUNG`: `ddgi-change-still`, `-distance-format`, `-furnace`, `-sun-layer`, `-trees-no-subgroups`, `-warmup`, `radiance-cache-probe-mask`, `rc-split-deposit`, `rc-split-solver`, `m4-see-through-walls` and `trace-inline`. Separately, `trace-oracle` failed: "only 0 of 3 meshes are on GPU trees".
- **Each page alone, in a fresh runner:** all 12 pass, except `radiance-cache-probe-mask`, which fails as on the RTX ("encodeScreen submitted 0 times and mapped 6 buffers").
- **Flag:** 11 hangs in one batched run is many more than M2's 2 in 18 runs.

Next: #169's two failures need their own issues (`radiance-cache-depth-motion`, and `radiance-cache-probe-mask` on both GPUs), and so do the Intel hangs in batched runs. Intel's long radiance-cache pages are still owed. #22 needs a look at budget v2's Bistro calibration, which lands short, not a rerun. #212 suggests resting saves about 1.2 ms a frame on a still Sponza; whether to turn it on by default is Dennis's call. #192 X3 frame time and #15's spike and saved-bake start-up need pages first. #110's accuracy half needs the untextured Cycles render redone.
