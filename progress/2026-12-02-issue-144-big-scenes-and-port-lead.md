## 2026-12-02 · #146 (the port's lead), #144 (the change response on the big scenes) · port-lead implementer (Opus 5.5)

Did: branch `split-rc-port-lead` from main c695b7aa, with `origin/split-rc-quiet-timings` merged in (it had the entry below and its CSV; docs only). `tools/gpu/pages/rc-port-kernels` rewritten: the arms it compares are open together in groups of at most 4 and measured in 12-frame back-to-back blocks taken in turn, each group of each round reported with its comparisons, ratios taken block by block; new arms on the separate passes and with no timestamps (whole frames). The gallery (verify mode only): `trace=separate|fused`, `passes=0` turns three's timestamps off for the port too, one whole-frame timer kept between measured calls (`measurement.ts`). `viewer-split-rc-motion`: Sponza cases with a moving object defined on the page (`box-slide`, `awning-slide`), errors 8, 32 and 100 frames after the motion stops, the changed region near and far from the moved object, frames that carried changes. No production code changed.

Verified (Apple M5 Pro, metal-3, Chrome 158 headless, bench lock; other agents' CPU work beside): `rc-port-kernels` PASS three times with the final groups (9 rounds; the third run also on the final code, which compares the pictures across groups), `rc-split-timing` PASS twice, `viewer-split-rc-motion` PASS six times. lint, typecheck, `pnpm test` (159 files, 2,282 pass). Every timing row kept has 0 of its 5 s samples with another project's GPU page running (NOTES), except `rc-split-timing` run 1, whose sampler was broken.

**#146: the port's lead was an old build.** The quiet run's gallery pages ran an `examples/dist` built on 2026-11-30, before #129 (NOTES): the stand-alone transport. On main's build (fused trace, the platform's 5 trees), 640 x 360, stride 2:

| Ours against the port | Bounce off | Bounce on |
| --- | --- | --- |
| `rc-split-timing` solver ms, ours / port (6 rounds) | 0.694 to 0.699 (one round 0.99: the slower state) / 0.704 to 0.713 | 1.159 to 1.169 / 1.223 to 1.233 |
| the same on tinybvh's trees | 0.699 to 0.704 | 1.179 to 1.186 |
| solver over the port grouped, block by block (9 rounds) | 0.975 to 0.995 | 0.940 to 0.951 |
| whole frame, no timestamps either side | 0.885 to 0.911 | 0.880 to 0.909 |

By stage, ms, against the port's kernels (fast-state groups): probes 0.047 / 0.067; rays, trace, deposit and history 0.49 / 0.64 (the port's `Trace` 0.51, `Accumulate` 0.07, ray counts and offsets 0.05); merge 0.050 / 0.045; shading 0.10 / 0.02 (the port gathers each pixel in its composite's fragment shader, outside its compute time); positions 0.008 / none; the bounce 0.42 / 0.52. The lights (shadow rays and light sampling): ours x1.01 to 1.03, the port's x1.30 to 1.37; without lights ours is x1.15 to 1.20 of the port's kernels (the shading pass). Our separate passes over the fused kernel: x1.05 to 1.08 off, x1.11 to 1.14 on. Timing every pass adds 0.20 to 0.30 ms to our whole frame, nothing to the port's. Probes alive the same per cascade (1,098 / 350 / 108 / 38 off); GPU memory: our solver 33.4 MB plus 4.0 MB of rays, the port's 50.1 MB plus 2.3 MB of hit records.
Where the old build's third went (0.94 ms then, 0.70 now; inference across builds): its shadow-ray pass (0.13 ms) against the platform's lights now (0.03 to 0.06 on the separate passes), about 0.08; separate passes to the fused kernel, 0.05 (measured on main); probes 0.08 to 0.05 (skipping repeated requests), 0.03; its separate direct-light pass, 0.01. About 0.06 ms is not attributed.

**#144, the change response on the big scenes** (`viewer-split-rc-motion`, 1280 x 720, viewer defaults but the response; three samples a motion, each its own run from a settled start; the object cases run twice, within about 1 point of each other; rows `split-rc-change-response.csv`). The changed region is the 10% of pixels the motion changed most; % are of the settled light, signed mean / mean per pixel:

| Case | Response | Region, during | Region, at the stop | +8 | +32 | +100 | Whole picture per pixel, during |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sponza, a pale box slides 3 m in view (1 s into 3) | off | -16 / 17 | -3.6 / 7.1 | -3.1 / 5.8 | -1.9 / 3.3 | -0.7 / 1.5 | 7.8 |
| | 1 ray | -9 / 10.4 | -1.2 / 2.7 | -0.9 / 2.1 | -0.5 / 1.6 | -0.2 / 1.2 | 5.5 |
| | none | -2.9 / 7.0 | -1.8 / 7.7 | -0.8 / 4.5 | 0.0 / 1.7 | 0.0 / 1.1 | 4.5 |
| Sponza, a dark slab 9.5 m up slides 6 m: only its shadow is seen (1.3 s into 4) | off | -11.5 / 18.0 | -2.3 / 6.0 | -2.0 / 5.3 | -1.6 / 3.9 | -0.8 / 2.5 | 9.1 |
| | 1 ray | -11.2 / 18.1 | -2.7 / 5.0 | -2.4 / 4.4 | -1.9 / 3.5 | -0.9 / 2.4 | 8.5 |
| | none | -11.4 / 18.0 | -2.2 / 4.8 | -1.8 / 4.4 | -1.4 / 3.1 | -0.4 / 2.2 | 8.8 |
| Sponza, the arcade lamp glides 6 m (2 s and 4 s) | off | -1.9 / 4.0; -4.2 / 5.3 | -9.2 / 9.4 | -7.5 / 7.7 | -4.4 / 4.5 | -1.6 / 1.8 | 1.9 to 3.1 |
| | 1 ray | -0.9 / 4.9; -2.7 / 4.5 | -4.0 / 4.2 | -2.7 / 3.1 | -1.3 / 1.7 | -0.6 / 1.5 | 2.8 to 3.1 |
| | none | 0.2 / 11.0; -0.2 / 9.5 | -1.7 / 7.2 | 0.2 / 6.9 | 0.2 / 1.6 | 0.3 / 1.0 | 9.8 to 10.4 |
| Bistro interior, lamp-3 glides 4 m (1.3 s and 2.7 s) | off | 3.8 / 16.6; 6.3 / 23.9 | 0.1 / 22.1 | 0.0 / 18.5 | 0.7 / 12.0 | 0.9 / 5.3 | 9.7 to 13.3 |
| | 1 ray | 2.0 / 10.0; 0.2 / 11.4 | 2.2 / 12.0 | 3.4 / 9.3 | 1.3 / 6.4 | 1.5 / 5.0 | 6.4 to 9.0 |
| | none | 0.8 / 15.8; -0.8 / 13.4 | -2.6 / 13.2 | -2.3 / 12.2 | -0.3 / 7.5 | -2.5 / 5.1 | 14.0 to 15.4 |

- A still big scene is unchanged with it on: in every case and arm, no frame of the still start or the hold carried a scene change to Split RC (2 of 951 still frames did: the pose put back between sample runs), and the still noise floor (0.7% Sponza, 0.8 to 0.9% under the slab, 1.1 to 1.2% Bistro) and the settled mean (0.03572 to 0.03579 Sponza) are the same off and on.
- The box: the pixels more than 1 m from anything the box swept are caught as well as those near it (1 ray: far -8 / 9 against off -16 / 16), through the probes' directions that look at the box.
- A shadow far from the object's box (the slab): the response catches none of it. Off, 1 ray and none are within about 1.3 points of each other during the motion and after it stops (two runs each); all 92,153 changed pixels are far from the slab. Only at the end, where the slab comes within 1 m of the upper gallery (3,600 pixels), does it act there (off +34 / 34, 1 ray +8 to +16, none +3 / 12).
- Keeping none forgets most during the motion but makes the whole picture noisy while a light moves: per pixel 10% on Sponza and 14 to 15% on Bistro against 3% and 6 to 9% keeping one, and its error at the moment the box stops is no smaller than keeping one (7.5 to 7.8% per pixel against 2.7%). Both settle to the same within 32 frames.

Not verified: Windows; any big scene's timing (the motion runs' GPU times were overlapped by other projects' GPU work at first and are not rows); the port's own walk on our trees; `rc-split-upscale` and `rc-rail-budget` on a fresh build (their quiet rows are the old build too).
Numbers: `split-rc-quiet-timings.csv` under `port-lead/`, `split-rc-change-response.csv` (README).
Next: Dennis picks #144's default; the evidence says on, keeping one ray (as now). Re-run `rc-split-upscale` on a fresh build. Outside this task: `tools/gpu/run.ts` could refuse a gallery page when `examples/dist` is older than the gallery's sources; the pathtracer project's runner takes no lock here; `apps/viewer/src/techniques/split-rc-settings.ts` keeps the comment "Off until Dennis picks" above the line that turns the response on; TASKS' SRC.5g still says "Behind a setting that is off"; our `GpuTimer` costs 0.2 to 0.3 ms of the gallery's whole frame when every pass is timed.
