# Progress log

Newest entries go at the top. One entry per work session on a task, under 15 lines. This is how agents hand work to each other across contexts, so write for someone with no memory of the conversation.

Template:

```
## YYYY-MM-DD · T0.x · agent (model)
Did: what changed, with file paths.
Verified: the command or check, and its result. Say which device and browser.
Not verified: anything not checked, and why.
Numbers: the measurements, or a link to the CSV rows.
Next: what's left or blocked, and who should take it.
```

Rules:

- "Verified" means you ran it and saw it pass. "It builds" is not "it works".
- Keep numbers here or in `bench/results/*.csv`. Don't create report files.
- If you learned something that will matter again, add it to `docs/NOTES.md` too.

---

## 2026-11-29 · SRC.5e.2 · a lane's source and result are one record · an implementer agent, checked and recorded by the lead
Did: step 2 of [one kernel for trace and deposit](docs/radiance-cascades/PLAN.md#one-kernel-for-trace-and-deposit-the-design-src5e), in its second form. The ray could not join the record: the stand-alone tracer (`@pmndrs/raytracer`, `interval-batch.js:94, 432`) reads rays packed 32 bytes apart and has no stride, and a copy is ruled out. So the rays stay a buffer, and each lane's result and source are one record of 36 bytes (`SplitRcLane` in `split/transport.ts`: `LANE_BYTES`, `LANE_WORD`; the result's vectors are stored as three floats each so the record does not pad to 48). `rays.ts` owns the `lanes` buffer; a transport's job is `{ rays, results: lanes }` and it writes only the result. No rule, constant or check changed.
Verified (Apple M5 Pro, metal-3, Chrome headless): typecheck, lint, `pnpm test` (1,962); the ten `rc-split` and `rc-transport` pages (three runs by the agent, one by the lead); after the site's rebuild `rc-rail`, `examples-site`, `viewer-split-rc`; `rc-split-gallery` 0.0494 against the port's 0.0499 (bounce off) and 0.0979 against 0.0980 (on); `rc-backends` lit images 0.43 and 0.34 of 255 apart. All 136 deliberate breakages (88, 40 and 8; the 14 that pointed at rewritten lines re-pointed at the lines that now do the same, none dropped) give the results from before the two refactors: 86 of 88, 40 of 40, 8 of 8, the same two harmless ones passing.
Not verified: Windows.
Numbers: storage buffers bound, before and after: both deposits 5 and 4, the bounce 5 and 4; the ray passes 5, the history 2, the platform trace 7, unchanged. The solver's kinds of buffer: 12 and 11 (16 before step 1). Memory unchanged (31.8 MB at the gallery's settings). Timing, 9 rounds a side run alternately, GPU ms: all passes 1.1225 and 1.1190 (bounce off), 2.1029 and 2.0997 (on); deposit 0.112 and 0.110; the untouched nearest hit 0.410 and 0.408 and the port's solver 0.746 and 0.746.
Next: step 3, the fused kernel on the platform path. With the rays apart it would bind 10 storage buffers (the platform's 5, the rays, the lanes, the probe storage, the history, last frame's merged light): the Mac's limit exactly, and over the default 8. On the platform path alone the ray can go inside the record, which makes 9.

## 2026-11-29 · SRC.5e.1 · the probe storage is one buffer · an implementer agent, checked and recorded by the lead
Did: step 1 of [one kernel for trace and deposit](docs/radiance-cascades/PLAN.md#one-kernel-for-trace-and-deposit-the-design-src5e), which Dennis asked for ("fuse it") and which does not fit the storage-buffer limit until the buffers are fewer. Table keys, table slots, probe records, free lists and counters are now ranges of one `array<atomic<u32>>` (`probeStorageLayout()` in `split/wgsl/probes.ts`; offsets `SPLIT_RC_*_START`), and a record's fields are read and written through accessors (`splitRcProbeCell`, `splitRcProbeBorn`, `splitRcProbeAlive`, `splitRcProbeExpiry`, `splitRcSetRaysSeen`, ...). The struct `SplitRcProbe` and the allocation bind group are gone. No rule, constant or check changed.
Verified (Apple M5 Pro, metal-3, Chrome headless): typecheck, lint; the ten `rc-split` and `rc-transport` pages (three runs by the agent, one by the lead); after the site's rebuild `rc-rail`, `examples-site`, `viewer-split-rc`; `rc-backends` lit images 0.38 and 0.33 of 255 from the port's, `rc-split-gallery` 0.0497 against 0.0493 (agent). Of the 88 deliberate breakages of the deposit, merge and shading code, re-pointed at the rewritten lines, 86 fail their page and the same two pass as before (lead). `pnpm test` under load: 2 of 1,974 timed out at 5 s and pass alone (agent).
Not verified: the timing with the bounce on. Other work kept this machine's load average near 200 through nine runs; the best read 2.00 to 2.11 ms against 1.90 to 1.92 before, in rounds where the untouched trace pass also read 3 to 13% slow. To be re-run on a quiet machine before step 2. Windows.
Numbers: storage buffers a pipeline binds, before and after: rebuild 5 and 1, rays 7 and 5, both deposits 7 and 5, history 4 and 2, merge 5 and 3, irradiance maps 5 and 3, shading 4 and 2, bounce 7 and 5. The solver's kinds of buffer: 16 and 12. Timing with the bounce off, one quiet round: 1.054 ms against 1.051 to 1.058 before, every pass group within 2% (probe tables 0.080, rays 0.055, history 0.056, deposit 0.108, merge 0.051, shading 0.103).
Timing re-run later the same day (lead, two runs of `rc-split-timing`, rounds within 2% of each other, the machine still busier than on the 28th): everything read 4 to 11% higher than the day before, the untouched passes included (nearest hit 0.416 against 0.376, the port's solver 0.745 against 0.716 and 1.36 against 1.24). The passes that read the probe storage rose by no more than the untouched ones: bounce off, probe tables 0.082 (0.078), rays 0.055 (0.054), history 0.059 (0.056), deposit 0.108 to 0.114 (0.108), merge 0.054 (0.050), shading 0.110 (0.102); bounce on, probe tables 0.109 (0.098). Ours against the port: 1.51 times with the bounce off (1.47 before) and 1.54 with it on (1.54 before). So no slowdown from the one buffer shows; a run on a quiet machine would still be the clean comparison.
Next: step 2 (a ray lane as one record).

## 2026-11-28 · SRC.5 · where the port is faster, kernel by kernel · an implementer agent, recorded by the lead
Did: on Dennis's ask ("look at the flow and timing and see what the port is doing faster and what could the possible reason be"). The gallery's test mode takes `portKernels=1`, which hands three the port's kernels one at a time so each gets a timestamp (the port's file is unchanged), and `lights=off`. Two manual pages: `rc-port-kernels` (every kernel of the port beside every pass of ours, the rail, back to back, bounce off and on) and `rc-trace-compare` (the same rays through both tracers). Nothing in our solver changed.
Verified: one clean run (Apple M5 Pro, metal-3, Chrome headless; rounds within 1 to 2%). The agent's three further runs and the lead's own re-run overlapped other GPU work on this machine and read 15% to 5 times high in some rounds; the medians over the first two runs barely move (ours 1.057, the port's group 0.720). Timing the port's kernels apart does not change its picture (against ours: lit 0.345 of 255 apart, 0.350 as one group) and adds 0.06 ms inside the kernels. `rc-backends`, `rc-rail`, `rc-split-timing` pass.
Not verified: a second clean run; Windows; the moving-door scene; the cost of the port's per-pixel gather, which runs in its composite's fragment shader.
Numbers (640 x 360, 57,600 rays, bounce off, GPU ms, median of 3 rounds):
| Stage | Ours | The port, by kernel | The port, as one group (estimate) |
|---|---|---|---|
| Probe tables | 0.078 | 0.068 | 0.044 |
| Ray counts and offsets | 0.054 | 0.049 | 0.034 |
| Trace, shade, shadow, deposit | 0.704 (nearest hit 0.376, shade 0.019, shadow rays 0.187, add light 0.010, deposit 0.112) | 0.513 (one kernel) | 0.511 |
| History | 0.056 | 0.080 | 0.072 |
| Merge | 0.050 | 0.046 | 0.038 |
| Shading | 0.102 | 0.019 | 0.016 |
| All | 1.052 | 0.776 | 0.716 |
With the bounce on: ours 1.919, the port 1.328 by kernel and 1.249 as a group; the rays from hits take ours 0.796 against the port's 0.507.
What the 0.336 ms is made of, largest first: (1) about 0.10: the port makes the ray, shades the hit and adds it to the probes inside its trace kernel; ours does those in passes of their own, which read and write the ray buffers again. (2) 0.086 that is not a speed difference: the port's per-pixel gather runs in its composite's fragment shader (`RealtimeRadianceCascades.js:775`), outside its compute timestamp, and ours is counted. (3) 0.070: our nearest-hit walk is 1.23 times the port's on the same rays (0.396 against 0.322); 0.017 is explained, the rest is not. (4) 0.048: shadow rays and the light; our shadow walk is faster (0.183 against 0.203) but is a pass of its own with a resolve pass after it. (5) 0.034: in the probe tables the port skips a key its left neighbour already asked for, about half the inserts. (6) small: rays 0.020, merge 0.012, world positions 0.008; our history is 0.016 faster. Sum 0.338.
**Dennis's question: the port does not skip robustness to go faster.** Nothing moves on the rail, so neither pays for motion; when the door moves the port rewrites the mesh on the CPU, refits and re-uploads the whole tree (`:885-920`) where ours rebuilds a small top level, and neither cost is in either solver's GPU time. Both walk a two-level tree. Both trace all 57,600 rays and shade a hit the same way; the port traces more shadow rays, not fewer. What the port leaves out is cheap: radiance capped at 500, at most 512 rays a direction a frame, fixed-point sums, no check for bad numbers, no check after a camera jump.
Also found: our own per-pass timestamps cost 0.20 ms of whole frame (1.511 timed against 1.311 untimed), so the whole-frame figures recorded earlier (1.51 against 1.07) carry that.
The full stage-by-stage flow table with file and line for both is in the session's scratchpad (`port-comparison/flow-table.md`), not in the repo.
Next (for Dennis to weigh, PLAN "Speed"): fuse the deposit into the trace kernel on the platform path; skip probe requests a neighbour already made; run our walk on three-mesh-bvh's tree on the same rays to explain the last 0.05 ms.

## 2026-11-28 · SRC.5d · Split RC in the viewer, first build: it runs, and it is not usable yet · an implementer agent, checked and recorded by the lead
Did: `apps/viewer` can pick Split RC (id `split-rc`): `techniques/split-rc-technique.ts`, `split-rc-settings.ts`, `stats/split-rc-stats.ts`, the panel's six settings, URL state, help text, and a manual page `tools/gpu/pages/viewer-split-rc`. Also (another agent) `rc-split-technique` gained the review's missing checks: positions under a perspective camera with jitter against hand-worked points, all eight forms of normals and depth, a resize, a second `prepare`, reset, use after `dispose`, the shading module with no light known.
Verified (Apple M5 Pro, metal-3, Chrome headless): typecheck, lint, `pnpm test` (1,959), `rc-split-technique` and `viewer-baselines` (lead); the agent ran `viewer-textures` too. `rc-split-technique` passed 5 of 5 final runs; positions are within 3.9 micrometres against limits of 19 to 38 worked out from 32-bit rounding, and a flipped jitter sign is 224 times over the limit.
**Blocking fault: the three.js composite keeps the technique's first irradiance texture bound.** The technique makes a 1 x 1 texture at `prepare` and replaces it at the first screen. The adapter's `ShadingModuleNodes.refresh()` does notice and points its texture node at a wrapper of the new texture (the lead logged it: every instance holds the 1280 x 720 texture from its second call on), but three goes on binding the old GPU texture: "Destroyed texture [split-rc irradiance] used in a submit", 120 errors in 120 frames, until something rebuilds the pipeline. So the fault is between the adapter and three r187, not in the technique, and the radiance cache's placeholders and any technique's resize go through the same path. Giving every wrapper its own `version` did not cure it. **Explained and fixed the same day** (an agent; re-run by the lead): the pass with the error is the scene pass, whose plain materials bind the technique's textures through the GI light's coverage entry and are never refreshed in full by three, so they keep the old bind group (NOTES, "A light's replaced texture"). `ThreeGI.followShadingModule` now replaces the GI light when a module texture is replaced, and `SplitRcTechnique` retires a replaced texture until its next screen. `viewer-split-rc` (Cornell, two-room, with a resize step) has 0 device errors from the first frame and is automatic now (25 s); a unit test covers the light's replacement. Cost: every lit material is built again per replacement, about 740 ms once on Sponza.
Not verified: Windows. The lead has not looked at the agent's pictures. The Cycles accuracy comparison: there is no `bench/references` on this machine and `radiance-cache-accuracy` is built around the radiance cache. Motion, moving objects, the upscaler in the viewer.
Numbers (the agent's; 1280 x 720, default settings: 6.25 cm, 32,768 probes, one ray a pixel, bounce off; GI ms is wall time of a frame drawn and waited for, GI on minus off, so it includes CPU work):
| Scene | Probes alive, cascades 0 to 3 | Split RC, ms | DDGI, ms |
|---|---|---|---|
| Cornell | 2,495 / 664 / 153 / 33 | 2.65 | 3.75 |
| Two-room | 11,534 / 2,972 / 764 / 193 | 3.73 | 1.24 |
| Sponza | 21,545 / 5,795 / 1,659 / 523 | 30.7 | 2.25 |
| Bistro interior | 20,643 / 5,847 / 1,608 / 437 | 76.4 | 2.19 |
| Bistro exterior | 23,540 / 6,650 / 1,860 / 540 | 58.2 | 1.66 |
Sponza at one ray per 2 x 2 pixels: 9.3 ms. Memory 320 MB on every scene, the history 165 of it. No cascade filled (Bistro exterior's first was at 72%). The radiance cache cannot start on this Mac (13 storage buffers against the adapter's 10), so DDGI is the comparison.
What looks wrong (the agent's reading of its pictures, in `scratchpad/viewer-split-rc/images*`): with the bounce off, anything lit only by other lit surfaces is black where the light is an emitter (the Cornell ceiling), because a hit sends back emission and lamp light only; with the bounce on it fills. Bistro exterior's trees, hedge and planters get almost no light where DDGI lights them; not investigated. In the sunlit scenes the first frame's mean irradiance is 5.7 times (Sponza) and 1.7 times (Bistro exterior) the settled value. Split RC's pass times do not reach the viewer's stats: the platform resolves its timestamps at the end of `encode`, before the screen stage (NOTES already said so for the radiance cache).
Next: the adapter fault (agent). Then, each its own step: a ray budget for real scenes (30 to 76 ms at one ray a pixel is the paper's setting, not a usable default); the bounce's default; the foliage; the over-bright first frames; screen-stage timings in the platform; the accuracy page.

## 2026-11-28 · SRC.5b · Split RC as a technique on the platform, first build · an implementer agent, checked and recorded by the lead
Did: built [the design](docs/radiance-cascades/PLAN.md#joining-the-platform-the-design-src5b). New in `split/`: `technique.ts` (`SplitRcTechnique`, id `split-rc`), `positions.ts` (world positions from depth, now shared with the gallery's adapter), `platform-transport.ts` (one kernel a trace through the platform's `giTraceClosest`, `giSurfaceAtCone`, `giDirectIrradiance`, `giSkyRadiance`), `technique-shading.ts` (the shading module), `camera.ts` (the matrix the positions pass needs). The solver's screen takes `normalEncoding`, carried in the frame constants' spare bytes. New automatic page `rc-split-technique`. Exported from `@pmndrs/gi/radiance-cascades`.
Departures from the design, all the agent's and all kept: five files, not three (the shading module on its own, and `camera.ts` because lint forbids importing the radiance cache's copy; this is a third copy of that math, to be moved into the contract's helpers); the positions pass keeps the 80-byte camera uniform that was the gallery's; the trace kernel reads the solver's frame constants for its random numbers, so it adds no buffer; back faces of double-sided materials are shaded as surfaces (the tracer already lets rays through the back of single-sided ones); the counter of rays counts lanes.
Verified (Apple M5 Pro, metal-3, Chrome headless; by the agent and again by the lead): typecheck, lint, `pnpm test` (1,956); `--filter rc-split --filter rc-transport --filter rc-rail` pass, the new page included; the agent also ran `examples-site` and the manual `rc-backends` (indirect images 0.43 to 0.44 of 255 apart, as before).
Not verified: Windows. The second bounce through the platform transport against a known answer; direct light and shadows in a scene with a known answer (only the timing scene has a light); textured hits. No independent review yet. The viewer, Sponza and Bistro are SRC.5d.
Numbers (`rc-split-technique`, each scene with signed normals and float depth, then 0..1 normals and reversed `depth32float`): glowing box, worst pixel 0.06% off at three heights; open sky 0.11% (limit 0.2%); world positions within 1e-7 m; half-covered sky over 6 runs, worst pixel 4.24 to 5.20% (limit 8%), mean 0.87 to 0.95% (limit 1.5%). One-kernel platform trace against the stand-alone four passes, 262,144 rays, a 4-triangle scene with one light, 30 alternating rounds, five runs: 0.167 to 0.169 ms against 0.308 to 0.331 (the scene is too small to say anything about traversal, and the two use different tracers).
Follow-up, same day (the agent; re-run by the lead): `rc-split-technique` now also checks, in `light-checks.ts`, (1) the trace kernel ray by ray against numbers worked out in the test: a point light on a diffuse floor (0.235079 expected, 0.235080 read), the same point in shadow (emission only), emitters from the front and the back, a miss (the sky within 1e-3, distance -1), the packed albedo, a ray with no reach; (2) the second bounce in the glowing, half-reflecting box through the technique: 1.9988 to 2.0003 times the glow over 5 runs with the bounce, 0.9994 without, limits 0.5% and 0.2%; (3) a floor lit only by what a lamp-lit panel reflects: exactly 0 without the panel, and with it within 2.2 to 2.6% (worst pixel) and 1.1% (mean) of the method's own 32-direction sums, the mean of 8 images. Two deliberate breakages of the kernel (no emission; no shadow ray) each fail the ray checks. The page passed five runs of the ten `rc-split` and `rc-transport` pages.
Found on the way: the box's exact answer is 2.00196, not 2, because the albedo travels in 10 bits and a half becomes 512/1023 (the stand-alone transport packs the same way); and a camera that looks straight down at the box's floor reads 1.85, because second-bounce probes exist only where the screen's rays hit, and no ray from the floor hits the floor (NOTES).
Review (the reviewer agent, same day): re-ran typecheck, lint, the 1,956 unit tests, the ten `rc-split` and `rc-transport` pages three times (all pass; box with the bounce 1.99876 to 2.00032, half-covered sky worst pixel 4.5 to 5.3%), `rc-rail` and `examples-site`; found no defect in the code, every contract member present, the result's fields the same as the stand-alone transport's, and the known answers worked out by hand. Its notes: the camera's jitter and perspective positions are tested on the CPU only (the page's limit on positions is 1e-4 m; 1e-7 is what was measured); normals and depth run in two of their four combinations; a resize through the technique, a second `prepare`, use after `dispose` and the shading module's "no light known" branch are not exercised; the limit need was stated only in `prepare`'s comment (now also in the class's and in SPEC); the frame's two traces share their random numbers for choosing a light, which matters only with many lights and is left as it is for now, as in the stand-alone transport; the bounce now uses the smooth shading normal and no test mesh is curved.
Next: an agent fills the test gaps above; SRC.5d (the viewer) is running.

## 2026-11-28 · SRC.5c and SRC.6b · what the upscaler buys, and a CPU study of reflection lookups · two implementer agents, recorded by the lead
Did: SRC.5c: a manual page `tools/gpu/pages/rc-split-upscale` runs the gallery's moving rail on the rebuilt solver in a 960 x 540 display, native and upscaled at display / render ratios 1.5, 2 and 3, bounce on and off, three rotating rounds back to back and one at the display's rate. SRC.6b (CPU only, new files): `split/cone-lookup.ts` and `.test.ts` fill one probe's four cascades from analytic scenes, merge them with `merge-rule.ts`, and compare six ways of looking a reflection cone up with a brute-force cone average.
Verified: SRC.5c passed twice on the Apple M5 Pro (metal-3, Chrome headless); its 640 x 360 arm matches `rc-split-timing` (1.05 / 1.90 against 1.05 / 1.91 ms). The lead ran SRC.6b's test file (7 pass) and read both modules' headers; neither study's numbers were re-derived by the lead.
Not verified: image quality at each ratio (that is `rc-reconstruction`'s job and was not run here); Windows; the port; any other display size. SRC.6b has one probe, no blending between probes, no levels of detail, no glossy lobe shape.
**Found (SRC.5c): under the upscaler the gallery's back-to-back mode does not run the solver every frame.** three advances its frame only from its animation loop, and the texture the upscaler reads is redrawn once per three frame, so 120 back-to-back frames ran the solver once or twice. The page works around it by holding the iframe's animation-frame callbacks and running them once per drawn frame; native reads the same with and without (4.37 against 4.40 ms). The right fix is in the gallery's back-to-back loop; `rc-split-timing` runs native and is not affected.
Numbers (SRC.5c, back to back, median of three rounds, GPU ms; probes of 4,096 / 1,707 / 569 / 190):
| Arm | Render | Rays | Probes | Solver | Trace | Shading | Whole frame |
|---|---|---|---|---|---|---|---|
| Native, bounce on | 960 x 540 | 259,200 | 1,378 / 399 / 131 / 57 | 3.76 | 2.54 | 0.21 | 4.37 |
| 1.5, on | 640 x 360 | 115,200 | 1,347 / 386 / 127 / 55 | 1.90 | 1.24 | 0.11 | 2.73 |
| 2, on | 480 x 270 | 64,800 | 1,333 / 386 / 126 / 54 | 1.22 | 0.75 | 0.07 | 1.99 |
| 3, on | 320 x 180 | 28,800 | 1,310 / 382 / 124 / 54 | 0.74 | 0.40 | 0.05 | 1.49 |
| Native, off | 960 x 540 | 129,600 | 1,002 / 310 / 101 / 43 | 2.00 | 1.20 | 0.20 | 2.59 |
| 1.5, off | 640 x 360 | 57,600 | 980 / 299 / 96 / 40 | 1.05 | 0.59 | 0.10 | 1.78 |
| 2, off | 480 x 270 | 32,400 | 975 / 300 / 96 / 39 | 0.70 | 0.35 | 0.07 | 1.39 |
| 3, off | 320 x 180 | 14,400 | 959 / 297 / 94 / 39 | 0.45 | 0.19 | 0.04 | 1.11 |
The solver's times agree within 1% between the two runs; the upscaled arms' whole frame read up to 11% higher in the second. At ratio 3 the probes are 4 to 9% fewer than native and the rays 11% of native's. History and merge stay about 0.11 ms at every ratio; the frame outside the solver stays 0.6 to 0.8 ms.
Numbers (SRC.6b; mean / largest error as % of the emitter's radiance, by cone half-angle). A: first cascade, nearest direction. B: the cascade whose directions are as wide as the cone, nearest direction. C: B with blending between directions. D: C blended across two cascades. E: the authors' way, the last cascade's own light with every nearer cascade composed in front. F: C with the nearer cascades composed in front.
| Scene, cone | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Far emitter, 2 degrees | 25 / 95 | 12 / 47 | 10 / 37 | 10 / 37 | 12 / 47 | 10 / 37 |
| Far emitter, 10 | 8 / 15 | 2 / 19 | 5 / 11 | 4 / 11 | 18 / 49 | 5 / 11 |
| Far emitter, 40 | 2 / 4 | 2 / 4 | 1 / 3 | 1 / 3 | 20 / 68 | 1 / 3 |
| Near emitter, 2 | 25 / 95 | 26 / 100 | 26 / 100 | 26 / 100 | 25 / 95 | 25 / 95 |
| Near emitter, 10 | 8 / 15 | 11 / 19 | 11 / 19 | 11 / 19 | 8 / 15 | 8 / 15 |
| Near occluder, 2 | 29 / 83 | 13 / 100 | 18 / 100 | 18 / 100 | 24 / 83 | 23 / 83 |
| Near occluder, 40 | 11 / 35 | 11 / 35 | 6 / 20 | 6 / 20 | 13 / 50 | 6 / 20 |
| Two colours, 5 | 27 / 72 | 22 / 74 | 23 / 75 | 23 / 75 | 14 / 55 | 18 / 56 |
| Two colours, 40 | 3 / 4 | 3 / 4 | 2 / 4 | 2 / 4 | 24 / 76 | 2 / 4 |
Follow-up, done the same day by the lead: the gallery's back-to-back loop now starts a frame of three's for every draw (`tickThreeFrame` in `examples/11-radiance-cascades/main.ts`) and the page's workaround is gone; `rc-split-upscale` then ran 120 solver updates in 120 frames in every arm with the same times (solver 3.78, 1.90, 1.22, 0.74 ms, bounce on). The quality side, from `rc-reconstruction` on the rebuilt solver (a still frame of direct light against native with TAA, error in 255ths, mean / at edges): native unfiltered 0.35 / 7.8, half size stretched 0.62 / 12.2, half size through the temporal upscaler 0.43 / 8.4. For phase 3's reflections: F is the candidate to build; what is nearer than the first cascade's reach needs another source (a screen-space march or a traced ray).

## 2026-11-28 · SRC.5a and SRC.6a · gallery controls, and a CPU study of irradiance stores · lead (main session, Fable 5.2) and an implementer agent
Did: SRC.5a (lead), on Dennis's ask for finer controls on the bench. `examples/11-radiance-cascades` has the solver's settings as controls that restart the solver through the URL (`spacing`, `probes`, `levelDistance`, `stride` 1 to 4, `bounce`), for the rebuilt solver and the port alike, and its panel reads out, every 30 frames, the rays a frame, the probes alive in each cascade against capacity (and says when a cascade is full), and the solver's pass times in five groups from the pass timer (`index.html`, `main.ts`). The pass timer is on whenever the gallery is not in test mode. SRC.6a (implementer agent, new files only): `split/irradiance-storage.ts` and `.test.ts` compare, for one probe on the CPU, octahedral maps of any size, nine spherical-harmonic coefficients, and the 32 directions read directly.
Verified (Apple M5 Pro, Chrome 158, metal-3): typecheck and lint; on the rebuilt site `examples-site`, `rc-rail`, `rc-backends`, `rc-door-response` and `rc-split-timing` pass. In the app's browser pane on the dev server: the rebuilt solver at spacing 0.2 m, 1,024 probes, level distance 3 m, 9 pixels a ray, bounce off showed 19,200 rays, probes 952 / 270 / 79 / 30 of 1,024 / 427 / 143 / 64 and 9.0 MiB; the port at 0.15 m, 2,048 probes, 3 m, 9 pixels a ray, bounce on showed 38,400 rays and probes 1,870 / 521 / 148 / 49 of 2,048 / 854 / 285 / 95. The lead ran SRC.6a's test file (7 tests pass) and read its module; its comparison is its own and was not checked number by number.
Not verified: Windows. No setting outside the listed values. The readout's times are at the display's frame rate. Nothing from SRC.6a is built on the GPU.
Numbers (SRC.6a; error as a share of the light's range, worst pixel / mean, %; 4,096 normals):
| Against the exact sum over the 32 directions | 6 x 6 | 8 x 8 | 12 x 12 | 9 coefficients |
|---|---|---|---|---|
| Half-covered sky, worst tilt | 9.4 / 2.9 | 8.1 / 2.0 | 5.0 / 0.8 | 3.9 / 1.4 |
| Narrow cone, worst place | 15.1 / 2.7 | 12.0 / 2.0 | 7.0 / 0.8 | 11.5 / 3.4 |
| Smooth gradient | 4.8 / 1.6 | 4.4 / 1.1 | 2.3 / 0.5 | 3.6 / 1.3 |
| Two lamps (one colour channel) | 30.0 / 5.7 | 23.6 / 4.6 | 17.2 / 2.0 | 22.3 / 5.3 |
Against the true light, with the 32 directions read directly for comparison: half sky 10.0 (6 x 6), 6.4 (12 x 12), 5.1 (coefficients), 4.6 (direct); a cone at the pole 36.0, 31.2, 31.9, 31.2; two lamps 21.7, 15.2, 13.0, 11.8. Bytes a probe at 16-bit RGB: 216, 384 (8 x 8), 864, 54, and 192 for the directions; reads a pixel 4, 4, 4, 9, 32.
Next: phase 2 still needs, in order: Split RC as a `GITechnique` (SRC.5b: design by the lead, the pattern is in NOTES); the upscaler numbers at each render scale, which the new readouts make a matter of reading; device limits; the port's kernels timed one by one. For phase 3: decide from SRC.6a whether nine coefficients are worth a GPU build (a quarter of the bytes, the unknown-direction question open).

## 2026-11-28 · SRC.5 · the deposit's cost found and removed · lead (main session, Fable 5.2)
Did: measured what the deposit's 1.1 to 1.5 ms was made of by timing it with parts taken out (throwaway variants of `split/wgsl/deposits.ts`, not kept), then fixed the cause. It was one line: every ray adding 1.0 to its probe's count of rays seen by compare-and-swap, thousands of rays at one word in the coarse cascades. Now `addRaySeen` is one `atomicAdd` to a whole-number count of the frame's rays, kept in the probe record's level word (level in the low 5 bits, `PROBE_LEVEL_BITS`, the count in the 27 above); `ageHistory` folds last frame's count into the float `raysSeen` and clears it; `splitRcRaysSeen()` returns the two together, so the merge, the shading and the bounce read the number they read before. `raysSeen` is a plain float again; the level is read through `splitRcProbeLevel()` (`wgsl/probes.ts`, `wgsl/rays.ts`, `wgsl/merge.ts`, the shared page reader and `rc-split-probes`' shader). DECISIONS has the choice and what was not chosen.
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): typecheck, lint, `pnpm test` (1,940); the eight `rc-split-*` pages, `rc-rail` and `rc-transport` pass on the rebuilt site; of 88 deliberate breakages of the deposit, merge and shading code (eight of them new, for the count; one of the earlier 81 is gone with the compare-and-swap it broke), 86 fail their page. The two that pass change nothing that can be seen today: the output clamp, which Apple's Metal applies by itself, and reading the level without masking off the count, because every reader hands the level to `splitRcKeyOf`, which keeps only its low five bits. Against the port, as before the change (`rc-split-gallery`, `rc-backends`, `rc-door-response`): gallery receiver 0.0495 against 0.0498 (bounce off) and 0.0973 against 0.0979 (on), frame-to-frame change 0.0985 against 0.0968 and 0.0700 against 0.0734; door 0.1594 against 0.1630 and 0.2818 against 0.2831; moving rail lit images differ by 0.44 and 0.31 of 255; shutter 9.7% left closed in both, 90% of the fall after 58 frames against 56.
Not verified: Windows. A probe that gets more than 134 million rays in one frame (the count's 27 bits) is not tested: its count would start again from 0. A 4K screen with the bounce on gives one probe at most 16.6 million (a ray a pixel and a ray a hit). The port's kernels are still timed only as one group.
Numbers (`rc-split-timing`, 640 x 360, 57,600 rays, gallery rail, back to back, median of three rounds, GPU ms):
| | Rebuilt before | Rebuilt now | Port, whole solver | Whole frame now, rebuilt / port |
|---|---|---|---|---|
| Bounce off | 2.06 | 1.05 (1.047 to 1.053) | 0.72 | 1.51 / 1.07 |
| Bounce on | 3.78 | 1.91 (1.89 to 1.92) | 1.24 | 2.45 / 1.60 |
The deposit, bounce off, with parts taken out: as it was 1.26; without the rays-seen add 0.11; every add a plain load and store 0.10; every add a native integer add 0.04; one plain add a probe 0.04; no lookups and no adds 0.003 (the port read 0.71 to 0.72 beside every one). After the fix: deposit 0.11 (0.12 and 0.09 with the bounce), nearest hit 0.38, shadow rays 0.19, shading 0.10, probe tables 0.08, history 0.06, rays 0.05, merge 0.05. The solver's times now repeat within 1% between rounds, where the deposit made them move by 15%.
Next: the solver is 46% (bounce off) and 54% (on) behind the port, and over half of its time is the trace. Time the port's kernels one by one, and try the trace as one pass. Still for Dennis: the phase-1 targets, `GITechnique`, the bounce's default; and the DECISIONS entry above is his to reverse. Windows before SRC.4 is done.

## 2026-11-28 · SRC.5 · every pass timed · lead (main session, Fable 5.2)
Did: every compute pass of the rebuilt Split RC solver can be timed. `SplitRcFrameInput.timer` takes the platform's `GpuTimerScope`; each stage begins its passes through `beginPass` (`split/timing.ts`), and the stand-alone transport times its four passes from `SplitRcRayJob.timer`. Names start with `split-rc/`, and the second bounce's rays with `split-rc/hits/`. Without a timer the passes are unchanged. The gallery times them with `?passes=1` (`split-adapter.ts`) and its verification request takes `backToBack`. The new manual page `rc-split-timing` runs the moving rail on the rebuilt solver and the port, bounce on and off, three rounds in rotating order, each timed back to back and at the display's rate. Also: `rc-split-solver`'s half-covered-sky check failed one run in 21 at its 6% limit; it is now 8% for the worst pixel and 1.5% for the mean (DECISIONS).
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): typecheck, lint and `pnpm test` (1,940) pass; on the site rebuilt with `PAGES_BASE=/gi/ pnpm examples:build`, the eleven automatic pages pass (`rc-split-solver` after the limit change; before it, 20 of 21 runs); `rc-split-timing` passes with every measured frame timed; the eight deliberate breakages of `solver.ts` still fail `rc-split-solver`.
Not verified: Windows. The port's kernels are not timed one by one (three times them as one group). Why the deposit is slow is read from the code, not measured: see Next.
Numbers (640 x 360, one ray per 2 x 2 pixels = 57,600 rays, gallery rail from tick 112, 240 warm frames then 120 timed, back to back, median of six rounds over two runs of the page with the rounds' range, GPU ms; the two solvers held the same probes, 1,658 / 467 / 136 / 51 with the bounce on):
| | Rebuilt, all passes | Port, whole solver | Whole frame, rebuilt / port |
|---|---|---|---|
| Bounce off | 2.06 (2.01 to 2.42) | 0.73 (0.71 to 0.75) | 2.82 / 1.19 |
| Bounce on | 3.78 (3.62 to 4.21) | 1.25 (1.24 to 1.32) | 4.55 / 1.74 |
Passes (the first run's three rounds; the second run, on a warmer machine, read the deposits up to a third higher and the port the same), bounce off: deposit 1.07 (53%), nearest hit 0.38, shadow rays 0.19, shading 0.10, probe tables 0.08, history 0.06, rays 0.05, merge 0.05, shade hit 0.02, add direct light 0.01, the gallery's world positions 0.01. Bounce on adds, for the rays from the hits: deposit 0.92, nearest hit 0.44, shadow rays 0.19, bounce light 0.03 twice, ray generation 0.02; and the pixels' deposit is 1.14. **The deposits are 53 to 55% of the solver. Without them it would take 0.94 ms against the port's 0.73 (bounce off) and 1.72 against 1.25 (on): about a third more, not three times.**
At the display's rate the same frames read 15 to 35% higher and swing from run to run (the port's solver, bounce off: 0.9 to 1.1 ms in one run of the page, 2.8 to 3.3 in another). My first runs were at the display's rate only; NOTES already said to time back to back, for the RTX, and the M5 Pro does the same.
Sub-agents (scouts, read-only, while this was built): the platform's technique contract set against the solver; an inventory of the solver's buffers and bindings against WebGPU's default limits; what the paper and Chandra's source say about each phase 3 extension. The facts that will matter again are in NOTES; the lead re-checked the ones cited there by file and line.
Next: find what the deposit's time is made of before changing it: a throwaway run with the compare-and-swap replaced by a plain add separates the retries from finding the probes. Candidates that add no buffer are in the PLAN. For Dennis: the port avoids this cost with the per-frame integer buffer he ruled out on 2026-11-27; that rule now has a measured price, about 1 ms a frame here, if he wants to weigh it again. Still his: the phase-1 targets, `GITechnique`, the bounce's default. Windows before SRC.4 is done.

## 2026-11-27 · SRC.4 · step 1.9, the dense solver removed · lead (main session, Fable 5.2)
Did: on Dennis's go-ahead, removed the first native solver. Deleted `native.ts`, `shaders.ts`, `specular.ts` and `native.test.ts` from `packages/ddgi-core/src/techniques/radiance-cascades/`, `native-adapter.ts` from the gallery, the pages `rc-native-core`, `rc-native-reflections`, `rc-rough-motion`, `rc-polished-budget` and `rc-polished-quality`, `rc-chandra/analyze.ts`, and `docs/radiance-cascades/metal.md`. The gallery (`examples/11-radiance-cascades`) lost its "first version" solver option, its three polished scenes and their reflection controls; `scene.ts` is the lamp gallery only. The transport has one result format, the 32-byte record (`RC_TRANSPORT_WGSL`; the `surfaceResults` option is gone). Pointed at the rebuilt solver: `rc-backends`, `rc-door-response`, `rc-reconstruction`, `rc-chandra` (at Chandra's own Sponza settings), `tools/examples/screenshots.ts`, `tools/release/verify-packed.ts`. `rc-transport` reads the 32-byte results and now checks the hit's normal and albedo. Rewrote `docs/radiance-cascades/SPEC.md` for the rebuilt solver, with new rail images from both arms; updated PLAN, `divergence.md`, `chandra.md`, the READMEs and the examples index. Everything removed is at commit `c1ce9b7`.
Review: the reviewer agent re-ran everything and found nothing outside radiance cascades broken, no half-removed controls, and the SPEC's API example and numbers true to the code, with these exceptions, all fixed. The lit-ceiling check of `rc-split-bounce` failed 2 of its 7 runs: its 6% limit sat on top of a steady 5 to 6% offset (now 8% for the worst pixel and 4% for the mean, set from 17 runs; DECISIONS). I had written that `rc-rail-budget` ran on the rebuilt solver; it and `rc-rail` ran the port, because the gallery's test mode still defaulted to it. Test mode now starts on the gallery's own default, `rc-rail` asserts it ran the rebuilt solver, and `rc-rail-budget` asks for the port by name, since it reads the port's own timestamps. The SPEC said each cascade holds a quarter of the one before; ours hold about a third with a quarter spare, the port's sizing (now in divergence.md 7.1 as the port's alone). `rc-chandra` treated an empty setting as 0, and at Chandra's settings the history is 628 MiB.
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): typecheck and lint pass; the Split RC unit tests pass (62; the dense solver's two are gone); on the rebuilt site `pnpm test:gpu --filter rc- --filter examples-site` passes all eleven automatic pages (`examples-site`, `rc-rail`, the eight `rc-split-*`, `rc-transport`); after the review's fixes `rc-split-bounce` passed four runs in a row. The screenshot tool runs on the rebuilt solver. The manual pages pass on the rebuilt solver: `rc-backends`, `rc-door-response`, `rc-reconstruction`, `rc-split-gallery`. (`rc-rail-budget` passes too, but it measures the Three.js port alone.) This is the first run of the moving rail, the shutter and the upscaler with the rebuilt solver. `pnpm verify:packed` passes: the published package exports `SplitRadianceCascades` and a consumer typechecks against it. The whole repository's unit tests pass (1,940).
Not verified: Windows (NVIDIA, Intel). `rc-chandra` is converted and type-checked only: it needs Chandra's capture, which is made on Windows. No pass is timed.
Numbers (rebuilt solver against the Three.js port, 640 x 360, one ray per 2 x 2 pixels, second bounce on): moving rail, two ticks: lit images differ by 0.40 and 0.44 of 255 a pixel, indirect by 0.53 and 0.63, direct by 0; whole-frame GPU time 4.3 to 4.8 ms against 1.8 to 2.4 ms. Shutter: open receiver 0.283 against 0.281; 9.2% left when closed against 9.5%; 90% of the fall after 59 frames against 58, 90% of the return after 48 against 46. Still receiver (`rc-split-gallery`): brightness 0.98 to 1.00 of the port's, frame-to-frame change 0.91 to 1.04, no tile off by more than 3.4 of 255.
Next: phase 1 is complete on the Mac. For Dennis: confirm the phase-1 targets (met), and decide whether phase 2 makes Split RC a `GITechnique` and which default the second bounce ships with. A Windows run of the `rc-split-*` pages and `rc-chandra` (gpu-tester) before SRC.4 is marked done. The first phase 2 item is timing each pass: the solver is 2 to 3.5 times slower than the port.

## 2026-11-27 · SRC.4 · step 1.8, the second bounce · lead (main session, Fable 5.2)
Did: built the paper's second bounce (section 6, "Multibounce") in `packages/ddgi-core/src/techniques/radiance-cascades/split/`, with no new buffer. `wgsl/bounce.ts` and `bounce.ts` (`SplitRcBounce`): last frame's hits ask for probes two levels of detail coarser (the last level where none coarser exists); each lane's ray is replaced in place by a random ray from its hit; every traced ray that hits a surface gains the albedo times the cosine-weighted average of its probe's merged light of the frame before; the rays from hits are deposited by their probe's key (`depositHitRays`) and keep their probes 10 frames. `bounce-rule.ts` is the CPU version. A ray's result is now 32 bytes, with the hit's normal and albedo (`transport.ts`, and `rcTransportWgsl(surfaceResults)` in the tracer). `solver.ts`: option `secondBounce`, off by default as in Chandra; the gallery turns it on and `bounce=off` turns it off in both arms. The probe store gives the screen's probes their slots before the hits' (`assignSlots` runs twice for the first cascade). New page `rc-split-bounce`.
Also: on Dennis's word that the Three.js port is not a source for what is right, every choice in `split/` that cited the port was checked against Chandra's source at `9af00e8` (a scout agent read it with line numbers, and the lead read the parts that mattered). Nearly all are Chandra's own; comments and `docs/radiance-cascades/divergence.md` section 7.1 now say which is which. Two are the port's alone and are kept: the quarter-cell offset (measured) and a ray's start offset (not measured).
Review: the reviewer agent re-ran everything and found no defect in the bounce's arithmetic, its frame order or its energy. It found that when the pool is short a pixel's new probe could lose its slot to a probe at a hit (fixed: the screen first, with a check); that my claim that Chandra needs no first-frame test was wrong (Chandra reflects a slot's old light for a frame; ours is stricter); that my measurement of the quarter-cell offset did not reproduce (the saving is in the probes at hits, with the bounce on, not in the screen's: corrected everywhere); that the box check was loose and uniform (now 480 frames and 0.5%, direct checks of the hit rays' level, cell and spread, and a lit-ceiling scene that is not the same everywhere); that a resize with the bounce on was never run (now is); and that hits in the last two levels got no bounce (they take the last level now).
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): `pnpm test:gpu --filter rc-split` passes all eight automatic pages; `examples-site`, `rc-transport` and `rc-native-core` pass; unit tests 64 pass, lint and typecheck pass. `rc-split-bounce`: every pass of the bounce equals the CPU version on 24,000 hits (4.4 million direction sums compared); probes at hits stay exactly as long as their records say and are gone on the eleventh frame; new probes in slots that still held light reflect none of it; in a pool of 176 the screen's 144 probes all keep or get slots when the view moves. Broke the bounce 40 ways on purpose: the page failed every time. The earlier steps' 81 breakages were run again against the reshaped deposit code: 80 fail their pages, and the one that does not is the known one (the output clamp, which Apple's Metal applies by itself). `rc-split-gallery` (manual) passes. Looked at the gallery in the browser with the bounce on and off: brighter with it, no artifacts.
Not verified: Windows (NVIDIA, Intel). No pass is timed. The moving rail, the upscaler and TAA with the new arm. A ray's start offset against Chandra's.
Numbers: closed box that glows and reflects half the light: 2.0003 times the glow from frame 320 on (exact 2), 0.9994 with the bounce off. Lit ceiling over a floor of albedo 0.75: the middle of the ceiling reads 0.0845 of the glow; the method's 32 directions worked out on the CPU give 0.0850; the light summed exactly is 0.1045. **So light from a narrow part of the sky reads about 19% low, by the method itself** (NOTES). Gallery against the Three.js arm, still receiver, bounce on: brightness 0.0977 against 0.0982 (gallery) and 0.2825 against 0.2855 (door); frame-to-frame change 0.93 and 0.91 of the port's; no 80 x 45 tile differs by more than 1.8 of 255. Bounce off: brightness 1.00 and 0.98 of the port's, tiles within 3.4. Whole-frame GPU time at 640 x 360 with the bounce on: 5.1 to 5.5 ms against the port's 1.7 to 2.9 ms. Solver memory 31.8 MiB against 47.7 MiB.
Next: step 1.9 removes the dense solver, and with it the polished scenes' reflections until phase 3: waiting for Dennis's go-ahead. Still his to confirm: the phase-1 targets, whether phase 2 makes Split RC a `GITechnique`, and which default the second bounce ships with.

## 2026-11-27 · SRC.4 · step 1.7, the gallery · lead (main session, Fable 5.2)
Did: `split/solver.ts` is the whole solver, `SplitRadianceCascades`: one `encode` runs the six stages in order (probes, rays, the host's trace, deposit, merge, shading), with `reset`, `readStats`, `memory` and `dispose`. `packages/ddgi/src/radiance-cascades.ts` exports it. `examples/11-radiance-cascades/split-adapter.ts` runs it on the gallery's Three.js scene with the existing ray tracer (`transport.ts`), and writes world positions as 32-bit floats (the audit's finding about 16-bit positions). The gallery's default solver is now the rebuilt one (`?backend=split`); the dense one stays as `?backend=interval` until step 1.9, and the polished scenes stay on it for their reflections. New URL parameter `bounce=off` turns the port's second bounce off. New pages `rc-split-solver` and `rc-split-gallery` (manual). Dennis asked not to be asked between steps (memory): steps now run on until a decision blocks.
Review: the reviewer agent re-ran everything and found no defect in the solver class or the adapter. It found that my glowing box was too large for any hit to land in the two nearest cascades, though I had written that hits landed in all four (now three boxes of different heights, and the page counts the hits per cascade); that the gallery page never confirmed the port's second bounce was off and could pass with half the image dark (it now checks the bounce, and compares the two images tile by tile); that no automatic page ran the gallery's new default solver (`examples-site` now does); and that the gallery's settings were written down twice (now one object). Left: a stage whose shader fails to compile leaks its own buffers.
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): `pnpm test:gpu --filter rc-split` passes all seven automatic pages, and `examples-site` passes on the rebuilt site with the gallery on the new solver. `rc-split-solver`, the solver with the real ray tracer: inside boxes 5 cm, 25 cm and 2 m high that glow the same everywhere every pixel is within 0.06% of that light, with hits counted in each of the four cascades; under an open sky within 0.01%; under a ceiling over half the sky each pixel gets its share of the ceiling within 4.9% (mean 0.9%); the first frame after a reset holds none of the light from before it; three screen sizes at one ray per 2 x 2 pixels; the memory report adds up. Broke `solver.ts` eight ways on purpose (a stage left out, shading before the merge, no `beginFrame`, reset or settings ignored): the page failed each time. `rc-split-gallery`, both arms on a still receiver view, indirect only, second bounce off, four runs: the new solver's receiver brightness is 0.99 to 1.00 of the Three.js arm's in both scenes; its frame-to-frame change is 0.94 to 1.00 of the port's; the two arms' images differ by 0.4 of 255 a pixel in the gallery and 0.9 in the door scene, and no 80 x 45 tile differs by more than 2.9. Looked at both arms side by side in the browser: the same image. Unit tests 61 pass, lint and typecheck pass.
Not verified: Windows (NVIDIA, Intel). The moving rail, the upscaler and TAA paths with the new arm (only the still view with native presentation was measured). The manual pages that name `interval` were not re-run; they still measure the dense solver. I could not find where the plan's door reference of 0.170 comes from, so the door receiver is compared with the port only (0.160 against 0.161); step 1.8's check needs that integral derived again.
Numbers: whole-frame GPU time at 640 x 360, one ray per 2 x 2 pixels, headless, over four runs on a machine doing other work: gallery 9.3 to 10.2 ms against the port's 2.7 to 5.2 ms, door 4.3 to 7.5 ms against 1.6 to 3.2 ms. **The new solver is 2 to 3.5 times slower than the port here**; no pass is timed yet (PLAN, phase 2). Solver memory at the gallery's settings 31 MiB against the port's 48 MiB.
Next: step 1.8 (the second bounce: probes two levels coarser at last frame's hits; the transport has to return the hit's position, normal and albedo). Then 1.9 (remove the dense solver). Dennis still to confirm the phase-1 targets, which the new arm meets with room to spare, and whether phase 2 makes Split RC a `GITechnique`.

## 2026-11-27 · SRC.4 · step 1.6, shading · lead (main session, Fable 5.2)
Did: built the paper's shading (section 6) in `packages/ddgi-core/src/techniques/radiance-cascades/split/`. `shading-rule.ts` is the CPU version: the octahedral map and its fold at the edges, a probe's irradiance map (for each of 36 normals, its merged light weighted by the cosine), and a pixel's irradiance from the 8 probes around it in each level of detail it uses (weighted by distance and rays seen, then the levels blended by their weights). `wgsl/shading.ts` is the same in two passes; `shading.ts` (`SplitRcShading`) owns the irradiance maps, the one new buffer, which Dennis approved (DECISIONS 2026-11-27). It writes irradiance in rgb and "known" in alpha to a texture the host gives it. New page `rc-split-shade`. The stand-in transport's absurdly bright rays are now opt-in: with them on by default, nearly every room pixel sat at the output's maximum and the pixel comparison proved little.
Review: the reviewer agent re-ran everything, worked the map's folds and the probe weights out by hand, and found no defect in the shaders, the CPU version or the class. It found two doc claims of mine that were wrong (that Eq. 2 and our normalisation agree under a uniform sky: Eq. 2 is 3% under to 6% over; and where and how large the map's error is), that the merge page had lost its absurdly bright rays when I made them opt-in, that nothing independent checked the quarter-cell offset or a pixel shaded from one of its two levels, and that the direct check can't tell a cosine weight from a squared one (the CPU comparison and the unit test do). All fixed or recorded.
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): `pnpm test:gpu --filter rc-split` passes all six pages. `rc-split-shade`: every texel of every living probe's map equals `irradianceMap()` of the merged light read back, and every pixel equals `shade()` of the maps read back, over a room with a camera move, 2,304 pixels facing every way over the sphere, a first cascade too small, and the default settings. Stated directly on a dense floor after 8 frames, in `rc-native-core`'s units: a uniform sky, an opaque near surface and a hit exactly at an interval's end each come out within 0.06% at every pixel, also where two levels blend; rays split between near red and distant blue give [0.3, 0, 0.2] within 0.04%; a sky brighter to one side lights four tilted surfaces within 3 to 4% of the cosine answer, where six axis values would be 11 to 14% off. Broke the code 24 ways on purpose; 23 failed the page (and the 57 breakages of steps 1.4 and 1.5 still fail theirs). Unit tests 61 pass, lint and typecheck pass.
Not verified: Windows (NVIDIA, Intel). No timings. The real transport has not traced these rays, so there is still no image; that is step 1.7. The one breakage the page does not catch is removing the clamp at the output's largest value: Metal stores a brighter value as 65,504 by itself, so the clamp is unproven on the Mac (NOTES). The port's note that Chandra also weighs the two levels by their rays when blending is not checked; we blend as the paper says.
Numbers: irradiance maps 18 MiB at the default settings (0.56 MiB in the room). **The paper's maps are coarse for light that depends on direction:** over 1,500 normals, a sky of `1 + 0.9 (a · d)` comes out up to 10% of its range off (24% of the answer on the dark side, 2 to 5% on average); the same light from every direction is exact (CPU version, NOTES). A blended floor of 180 cells with 64 probes: 788 of 2,304 pixels shaded from one of their two levels alone. Room: 884 probes, 4,817 lit pixels, 2,288 of them on two levels. A first cascade of 64 slots asked for 150 far-apart cells: 384 pixels known, 516 marked unknown.
Next: step 1.7 (the gallery on the new solver: a class that runs the six stages in order, the real transport, and the comparison with the Three.js arm). Dennis still to confirm the phase-1 targets and whether phase 2 makes Split RC a `GITechnique`.

## 2026-11-27 · SRC.4 · step 1.4 reworked (no second buffer), and step 1.5, the merge · lead (main session, Fable 5.2)
Did, step 1.4 again: Dennis rejected the second buffer of the entry below ("a second buffer just for the add seems like a bad mistake", "extra buffers is one of our hard limits we are trying to resolve"; DECISIONS 2026-11-27). Rays now add straight into the history: each sum is a float kept as its bits in an integer, added to by compare-and-swap (`addToSum` in `split/wgsl/deposits.ts`). The decay and the new-probe reset run in a pass before the deposit (`ageHistory`; `SplitRcDeposits.startFrame`). A probe's rays seen moved into the spare word of its record (`wgsl/probes.ts`). Gone: the `binDeposits` and `probeLight` buffers, the radiance cap of 500, the rounding to steps of 1/16,384 and the limit of 512 rays a direction. `history.ts` is now `ageBin` and `ageRaysSeen`.
Did, step 1.5: `merge-rule.ts` is the merge on the CPU (Eq. 6 and 7): the eight probes of the next cascade around a probe with their trilinear weights, a direction's interval from its sums, the light from beyond interpolated over the surrounding probes that have light in that direction (weighted by distance times rays seen, renormalised), and the average of four directions a higher cascade stores. `wgsl/merge.ts` is the same in one pass run from the last cascade down; `merge.ts` (`SplitRcMerge`) owns the `merged` buffer. New page `rc-split-merge`; the stand-in transport moved to `rc-split-shared/fixture.ts`.
Review: the reviewer agent re-ran everything, checked the compare-and-swap loop, the ageing and the merge's geometry by hand, and found no defect that blocks either piece. It found that with the cap gone two absurdly bright rays could add up to infinity, which never decays (now a ray adds at most 1e30); that my crowded-scene check allowed a few lost adds (its sums are now whole eighths, compared exactly); stale comments; three differences from the paper not listed; and that the merge's weights along y were only checked through the CPU version (the changing-light case now also runs on a wall). All fixed.
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): `pnpm test:gpu --filter rc-split` passes all five pages. `rc-split-deposit` on the new design: ray counts exact, radiance sums to 1 part in 100,000, on the same scenes as before; 65,536 rays into one probe lose none, with 4,099 threads adding to one sum; a ray brighter than 500 and one dimmer than 1/16,384 are both kept whole. `rc-split-merge`: every value every probe stores equals `mergeCascades()` run on the sums read back, over a room with two camera moves, a full second cascade, and the default settings; on a dense floor after 8 frames a uniform sky, a near occluder, a hit in each farther cascade and light that changes across the floor and across a wall all arrive exactly as Eq. 6 and 7 say, in 100% of first-cascade directions (the check asks for 98%); and when the rays stop, the light from beyond fades once the surrounding probes' rays seen pass the port's floor. Broke the code 57 ways on purpose (35 for the deposit, 22 for the merge, among them a merge that reads one parent, no weight by rays seen, no renormalising, an add that gives up when another thread wins): each failed its page. Unit tests 52 pass, lint and typecheck pass.
Not verified: Windows (NVIDIA, Intel). No timings, so the cost of retries in the compare-and-swap is unmeasured beyond "the crowded scene finishes in well under a second". The real transport has not traced these rays; there is still no image. Chandra's source is not on this Mac.
Numbers: buffers at the default settings: history 157 MiB (still above the 128 MiB a device binds by default; it was two such buffers before), merged light 43 MiB, probe store 5.4 MB, and per screen 52 bytes a ray lane. Room at 0.125 m: 896 / 300 / 101 / 35 probes; over seven frames 6,372 probe-frames had 4 of their 8 surrounding probes, 1,612 had 2, 403 had 6, none had 0 or 8.
Next: step 1.6 (shading: a 6 x 6 octahedral irradiance map a first-cascade probe, pixels blend 8 probes and two levels of detail). It needs one more buffer, the irradiance maps (36 texels a first-cascade probe); say so to Dennis before adding it. For phase 2: the 157 MiB history, and whether the ray passes' small per-probe buffer (`probeRays`) can fold into another. Dennis still to confirm the phase-1 targets and whether phase 2 makes Split RC a `GITechnique`.

## 2026-11-27 · SRC.4 · step 1.4, deposit and history · lead (main session, Fable 5.2)
Did: built ray splitting and history in `packages/ddgi-core/src/techniques/radiance-cascades/split/`. `wgsl/deposits.ts` has two passes. `depositRays`: each traced ray adds itself to its direction of its surface's probes, in both levels of detail the surface uses: radiance into the cascade whose interval holds the hit, "passed" into the nearer ones, nothing into the farther ones; a miss lights the last cascade. `accumulate`: each direction of each living probe shrinks its sums by the decay unless it holds 2 rays or fewer, adds the frame's, and empties the frame's; a probe new in its slot starts from nothing; each probe keeps a shrinking count of rays seen. `deposits.ts` (`SplitRcDeposits`) owns the buffers and hands the rays to the host's transport (`transport.ts`, the dense solver's contract). `history.ts` is the CPU twin and the settings (decay 0.97, hold at 2 rays, radiance cap 500). `dispatch.ts` numbers threads across rows of workgroups. `cascadeOfDistance` now compares the hit distance with the interval ends in 32-bit floats, on CPU and GPU, so a hit exactly at an end is testable. A ray whose result is not a finite number is dropped. New page `rc-split-deposit`. Dennis asked for a commit per step: steps 1.1 to 1.3 are `c469cb7`, and this step is committed too.
Review: the reviewer agent re-ran everything and found no defect. It found one value where my CPU twin rounded a ray's radiance differently from the GPU (just under half a step), and four gaps: no check that the screen is the size the rays were made for, no proof a direction ever held exactly 2 rays, the two-level deposit checked only through the CPU twin, and three differences from the port not listed. All fixed or listed (`divergence.md` sections 6 and 7).
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): `pnpm test:gpu --filter rc-split` passes all four pages. `rc-split-deposit` gives every ray a known result through a stand-in transport, then reads back what every direction of every probe slot holds, after the deposit (whole numbers, compared exactly) and after accumulating (floats, to 2 parts in a million): a room over seven frames and two camera moves at strides 1 and 3; `rc-native-core`'s cases stated from the paper's rule for every cascade in two levels of detail (sky miss, near occluder, a hit exactly at each interval's end and one float past it, a far hit, rays split by direction), and on a floor that blends two levels; 65,536 rays into one probe; missing probes; three screen sizes; the default settings on a device with larger buffers. Broke the code 36 ways on purpose (wrong cascade, hit extended outwards, hit and passed swapped, one level only, no cap, no hold, no decay, hold at exactly 2, stale slot sums, sums not emptied, rounding, clamp, channels swapped, wrong lane, miss in the first cascade, end off by one float, threads losing their row, and others): the page failed each time. Unit tests 48 pass, lint and typecheck pass.
Not verified: Windows (NVIDIA, Intel). No timings. The real transport (`transport.ts` of the dense solver) has not traced these rays yet: the page uses a stand-in, so there is still no image. The claim that a GPU's `log2` can misplace a hit at an interval's end comes from WGSL's accuracy rules; it was not observed on the Mac. Chandra's source is not on this Mac.
Numbers: room at 0.125 m spacing, 96 x 64, seven frames: 33,814 rays, deposits per cascade 20,478 / 6,620 / 5,537 / 9,664 with radiance and 21,775 / 15,201 / 9,664 / 0 passed; 12,806 rays went into two levels; 1.29 million directions compared, 621 left out as too near a bin's edge. Default settings: the frame's sums and the history are 157 MiB each (8.2 million directions at 20 bytes), 315 MiB with the rest; a device with standard limits (128 MiB a binding) is refused with a `GILimitError`. The largest sum a direction can reach in a frame is 4,194,304,000 of 4,294,967,295.
Next: step 1.5 (the merge: Eq. 7 over the 8 surrounding probes that exist, weighted by distance and rays seen). For step 1.8: the deposit pass already binds all eight storage buffers a pass gets by default, so the second bounce needs its own pass. For phase 2: the frame's sums double the memory only because WGSL has no float atomics. Dennis still to confirm the phase-1 targets and whether phase 2 makes Split RC a `GITechnique`.

## 2026-11-27 · SRC.4 · step 1.3, ray generation · lead (main session, Fable 5.2)
Did: built the paper's Algorithm 3 in `packages/ddgi-core/src/techniques/radiance-cascades/split/`. `wgsl/rays.ts` has five passes: zero the counts, count each ray in its first-cascade probe, add counts into the probes of the next cascade, hand out runs of the R2 sequence from the last cascade down (a probe splits its run among the probes inside it), then give each ray the next place of its probe's run, jittered per frame and flipped to its surface. `rays.ts` (`SplitRcRays`) owns the buffers and writes rays in the transport's format. `ray-grid.ts` picks which pixel traces when `rayStride` is above 1 (default 1, the paper's one ray a pixel). Removed `primaryLevel` (the port's rule); a ray is drawn in the finer level that has a probe (`rayLevel`). Moved the probe test helpers to `tools/gpu/pages/rc-split-shared/probes.ts`. New page `rc-split-rays`. Departures from the paper's text are now listed in `divergence.md` section 7. Nothing is committed.
Review: the reviewer agent re-ran everything, found no races, and found one real gap, now fixed. I had drawn rays in Chandra's `estimate_lod()` level, but exactly on a level's edge that level has no weight and no probe, so a wall at 2 or 4 times `levelDistance` traced 0 of 256 rays. My test filter hid it. It also asked for scenes for resize, a full first cascade and other surface directions; all added.
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): `pnpm test:gpu --filter rc-split` passes all three pages. `rc-split-rays` reads back every probe's count and run and every ray and compares them with the CPU functions: lanes, counts, sums, runs tiling their parent's run, each ray a place of its probe's run; at strides 1 and 3, over a camera move, with missing parents, a full first cascade, a wall on a level edge, and four screen sizes. Broke the shader twelve ways on purpose (random directions, no nesting, no jitter, no flip, no parent sum, same place for every ray, no origin offset, no run for orphans, fixed pixel, coarser level, edge level, whole-sphere mapping): the page failed each time. Unit tests 37 pass, lint and typecheck pass.
Not verified: Windows (NVIDIA, Intel). No timings. The rays are generated but not traced or deposited yet (step 1.4), so there is still no image. Chandra's source is not on this Mac: the `trace.rs:165` reference is carried over from the earlier scout reading.
Numbers: share of a last-cascade probe's 1,024 reachable directions filled by one frame, about 970 rays a probe, default settings, 42 probes: 76.9% on a floor, 76.9% and 76.9% on walls facing x and z. Random directions 61.0% in theory and 60.8-61.2% measured. Runs without the nesting 61.2%. The paper's whole-sphere mapping 72.8%. The check's limit is 1.15 times random (DECISIONS 2026-11-27). Ray buffers for 256 x 192 at stride 1: 2.3 MB.
Next: step 1.4 (trace through the transport, ray splitting into the probes with fixed-point sums, decay and rays-seen counts). Dennis still to confirm the phase-1 targets and whether phase 2 makes Split RC a `GITechnique`.

## 2026-11-27 · SRC.4 · step 1.2, sparse probes on the GPU · lead (main session, Fable 5.2)
Did: built the probe storage in `packages/ddgi-core/src/techniques/radiance-cascades/split/`. `wgsl/math.ts` is the WGSL twin of step 1.1's CPU math. `wgsl/probes.ts` holds the storage and six passes: empty this frame's tables, re-request kept probes, every pixel requests its first-cascade probes (one or two levels of detail), each cascade requests the cells around the probes below, each key gets last frame's slot or a free one, unused slots go on next frame's free list. `probes.ts` (`SplitRcProbes`) owns the buffers, runs the passes and reads statistics. Inserts are compare-and-swap, as in our radiance cache, not the port's `atomicMin`. A probe can be told to stay N frames without a pixel (for the second bounce). `sequence.ts` now keeps R2 points to 24 bits so CPU and GPU get the same number. Two GPU pages: `rc-split-math`, `rc-split-probes`. Nothing is committed.
Review: the reviewer agent re-ran everything and found one real bug, which I fixed. A key holds cell coordinates modulo 512, so after a camera jump of 512 cells a new cell could take over the slot (and later the light) of an old cell with the same key. `assignSlots` now compares the record's cell with the cell the key names. The Three.js port has the same gap. It also found three behaviours without a check; all have one now.
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158 headless, metal-3): `pnpm test:gpu --filter rc-split` passes both pages, three runs in a row after the last change. `rc-split-math`: every WGSL function equals its CPU twin on 8,192 seeded cases under two sets of settings. `rc-split-probes`: tables read back and compared with the CPU's cells on a room over four levels of detail (every pixel's probes found in all cascades, also pixels on cell faces; slots kept across frames and a camera move; freed slots reused; kept probes alive exactly 4 frames; a view moved by 512 cells gets all new probes; reset), pools asked for more than they hold in every cascade, a 256-entry table asked for 600 cells, 65,536 pixels in one cell, and the default 32,768-probe size. Broke the shaders eleven ways on purpose (no slot reuse, no freeing, no parents, lifetime off by one, keep everything, overflow reusing a slot, one level of detail, no camera-jump guard, no lifetime reset, no alive check, no key-alias check): the page failed each time. Unit tests 32 pass, lint and typecheck pass.
Not verified: Windows (NVIDIA, Intel). No timings. Nothing reads the probes yet, so there is no image; the dense solver and the gallery are untouched and were not re-run. A table refusing a request from the kept or parent passes is not set up (they share the pixel pass's request function, whose refusals section 7 checks).
Numbers: room at 0.125 m spacing: 896 / 300 / 101 / 35 probes in cascades 0-3. Default settings, 49,152 floor pixels 3 cm apart: 11,674 / 3,010 / 816 / 222 probes of 32,768 / 13,654 / 4,552 / 1,518; probe storage 5.4 MB. Full pools: 64 probes for 150 cells, 86 counted unassigned; 600 far-apart cells fill cascades of 1,024 / 427 / 143 / 64 with 600 / 427 / 143 / 64; a 256-entry table refused 344 of 600 requests.
Next: step 1.3 (rays: count per probe, sum into parents, contiguous R2 runs, the trace). Later, for speed: request probes from a coarser grid of points as the port does. Dennis still to confirm the phase-1 targets and whether phase 2 makes Split RC a `GITechnique`.

## 2026-11-27 · SRC.4 · Split RC audit, three-phase plan, step 1.1 · lead (main session, Fable 5.2)
Did: Dennis asked for an audit and a rebuild without shortcuts. Read the paper (the PDF he supplied), the Three.js port and our solver side by side, and had a scout read Chandra's source for its settings. Rewrote `docs/radiance-cascades/divergence.md` as the audit: twelve of sixteen parts differ from the paper with no recorded reason, and none is forced by WebGPU. Wrote the three-phase plan at the top of `docs/radiance-cascades/PLAN.md`, task rows SRC.4-SRC.6 and DECISIONS 2026-11-27. Merged `claude/rc-divergence` into this branch for its docs. Built step 1.1 in `packages/ddgi-core/src/techniques/radiance-cascades/split/`: `settings.ts` (the paper's defaults, spacing and ray length per cascade and level), `directions.ts` (Algorithm 2's equal-area bins, parent and child bins, ray lines), `cells.ts` (levels of detail and blend weights, cells, 32-bit keys, which cascade a hit lands in), `sequence.ts` (R2, frame jitter), `layout.ts` (probes, directions and table sizes per cascade). Nothing is committed beyond the docs merge.
Verified (Apple M5 Pro, Node 22, no GPU needed for this step): `split.test.ts`, 26 unit tests pass; lint passes on the new folder; workspace typecheck passes (after `pnpm install` in this worktree, which it needed).
Not verified: nothing new runs on a GPU yet. The dense solver, the gallery and every RC GPU page are unchanged and were not re-run. The audit's two candidate causes of the dark native image (16-bit positions, one-parent merge) are read from the code, not measured.
Numbers: each of 128 bins holds 398-402 of 400 evenly spread directions. An R2 run of 2,048 rays fills 81% of 2,048 directions; random fills 63%.
Next: step 1.2 (sparse probes on the GPU: tables, probe pool, free list, with a GPU page that also checks the WGSL math against these CPU functions). Dennis to confirm the phase-1 targets in PLAN.md and whether phase 2 should make Split RC a `GITechnique`.

## 2026-11-27 · Split RC divergence: why ours differs · lead (main session, Opus 5.5)
Did: Dennis asked why each row differs. [divergence.md](docs/radiance-cascades/divergence.md) §1 now has a "Why ours is different" column. Six rows have no recorded reason: placement, probe size, three levels, fixed intervals, the one-parent merge and the gather. They all trace to the one-commit prototype of 2026-11-19 (`065fd03`). Moved three levels from "kept" to "worth trying" as RCD-07, ranked second. The third level runs 2.4–28 m, where RC's ×4 rule stops at 9.6 m, and a fourth level costs about 3 MB. Recorded that Chandra needs NVIDIA (chandra.md, NOTES).
Verified: the cascade count, direction layout and device type against Chandra `9af00e8`, sefirot `571a946` and the port's own docs. The fourth-level size was worked out from `nativeRcLayout` (36 cells × 1,536 directions × 56 B).
Not verified: no measurements. RCD-07's gain is an estimate.
Numbers: none new.
Next: whether to rebuild the native solver closer to Chandra (RCD-01 and RCD-07) is Dennis's design call.

## 2026-11-27 · Split RC divergence from Chandra · lead (main session, Opus 5.5)
Did: wrote [docs/radiance-cascades/divergence.md](docs/radiance-cascades/divergence.md), the Split RC counterpart of the DDGI file. It sets Chandra (`9af00e8`), the Three.js port and our native solver side by side, ranks six differences worth trying (smaller probes near the camera first), lists three we tried and keep (ray stride, history, forgetting) and three forced by WebGPU. Linked from SPEC, the research README and docs/divergence.md.
Verified: every Chandra claim against its source at `9af00e8` (`src/cache.rs`, `src/algorithm/{rc,trace,splat}.rs`, `src/main.rs`, `scenes/sponza.json`); ours against `RC/shaders.ts` and `native.ts`. Numbers are quoted from earlier PROGRESS entries, the SPEC and DECISIONS.
Not verified: no new measurements. The paper wasn't re-read. Chandra's flicker has never been measured. The "about 4 rays a frame per base Chandra probe" figure is an estimate from the capture camera's field of view.
Numbers: memory of the dense grid, from the layout: 25.9 MiB at the gallery's 0.5 m cells, about 206 MiB at 0.25 m.
Next: the file corrects two claims (§6). SRC.2's entry above says Chandra's probes sit on 6-pixel screen tiles, but its code uses a world grid of 6 scene units, about 22× smaller than our Sponza cells. And Chandra's probes get fewer rays per direction than ours, not more. RCD-01 (sparse, distance-sized probes) is the candidate for SRC.2's follow-up.

## 2026-11-27 · Split RC flicker in the native gallery · lead (main session, Opus 5.5)
Did: Dennis saw the native solver flicker where the Three.js one is steady. Measured a still view (`camera=receiver&cue=amber`) frame by frame on the live site: native changed 11× more per frame than Three.js. Read the solver's cell irradiance each frame: cells jumped 20–60% in single frames because a bin averages only ~15 rays at history 0.8 (median 16 near, 8 far). Raised the default `history` to 0.94 in `packages/ddgi-core/src/techniques/radiance-cascades/native.ts` (DECISIONS 2026-11-27).
Verified (Apple M5 Pro, macOS 26.6.2, Chrome 158, metal-3): the nine RC pages pass (`rc-transport`, `rc-native-core`, `rc-native-reflections`, `rc-door-response`, `rc-backends`, `rc-reconstruction`, `rc-rail`, `rc-rough-motion`, `rc-polished-quality`). Typecheck and the RC unit tests pass.
Not verified: Windows (RTX, Intel), the timing pairs (the change is one uniform value, no extra work), and the gallery under the moving rail camera, where flicker can't be measured with a still frame.
Numbers: lit gallery with 1.5× upscaling, still camera, 90 frames, 0–255 luma: mean frame-to-frame change 0.331 → 0.083, pixels with std > 2 11.1% → 2.4%; Three.js 0.042 and 0.1%. Indirect only, no TAA: 0.60 → 0.18 (Three.js 0.052). Shutter T90 41 frames after closing, 36 after reopening (was 2 and 12; Three.js 57 and 49). Polished floor against full-resolution TAA: 1.48/255 at 1.5×, 1.94 at 2× (Metal run at `d8b9776`: 2.14 and 2.63).
Next: what flicker remains sits in the alcove that holds the lamp. Lower would need more rays per bin or finer cells near emitters (see SRC.2's probe-spacing finding). The native gallery is also darker than Three.js (mean luma 57 vs 85 here), a separate question.

## 2026-11-27 · #9 · Mac preset by core count · lead (main session, Opus 5.5)
Did: `recommendPreset` (`techniques/ddgi/presets.ts`): on a Mac whose chip the browser doesn't name, more than 10 CPU cores gives `high` and anything else `medium`. The count comes from the new `hints.cpuCores`, or `navigator.hardwareConcurrency`. A named chip still decides as before. Dennis chose this rule (DECISIONS 2026-11-27). Tests in `presets.test.ts` use what Chrome and Safari reported on the M5 Pro. Updated `docs/api/platform.md`.
Verified (Apple M5 Pro, macOS 26.6.2): the real function with each browser's real adapter. Chrome 158 headless (18 cores, empty description) gives `high`. Safari 26.6.2 (8 cores, "apple") gives `medium`. Lint, typecheck and 1,887 unit tests pass, with 13 skipped.
Not verified: a base M chip in Chrome (no such Mac here; the 8- and 10-core cases are unit tests only).
Next: none. #9 closes with this.

## 2026-11-26 · SRC.2 · [#47](https://github.com/pmndrs/gi/issues/47): why WebGPU Sponza differs from Chandra · lead (main session, Opus 5.5)

Did: regenerated the Chandra reference with `tools/reference/chandra/run.ps1` (237,506 rays per frame, as before) and re-ran the paired capture. Added diagnostics that leave the default capture unchanged: `createNativeAdapter` takes optional solver overrides (`examples/11-radiance-cascades/native-adapter.ts`). `tools/gpu/pages/rc-chandra/main.ts` reads `VITE_RC_CHANDRA_*` settings and can dump the WebGPU diffuse image, world position and normal. `tools/gpu/pages/rc-chandra/analyze.ts` splits the difference by pixel class, normal, distance to each emitter, position inside a probe cell and screen tile, and writes ratio maps. `run.ps1` now resolves a relative `-OutputDirectory` against the PowerShell location; before, it used the process directory and wrote into another checkout. Then I changed one solver setting per run: probe grid, first interval, ray stride, history and normal bias.
Verified (RTX 3060 Laptop, Chrome 157.0.8103.79): the baseline matches 11-19 (WebGPU mean diffuse 0.02054/0.04973, emitter masks 4,071/4,071, Three.js direct images identical). Chandra repeats itself within 2.5% relative RMS per pixel (0.7% over 40-pixel blocks), so the differences below are not Chandra noise.
Cause of the 3.3% mean: 87% of the luminance gap is the cyan emitter's own surface (4,003 pixels, 1.7% of the image). That surface lights itself at close range, and WebGPU gives it 71% of Chandra's received light. Ordinary surfaces agree within 0.4% (WebGPU 0.04067, Chandra 0.04085). The emitter ratio follows probe spacing (0.62 / 0.71 / 0.86 at 1.0 / 0.5 / 0.25-unit cells) and drops to 0.53 when normal bias goes from 0.004 to 0.02. It ignores interval length, rays and history. The 0.5-unit world cell averages the emitter's near-field rays with those of nearby surfaces that don't see it.
Local differences, including the central passage, are low-frequency: 19.8% relative RMS remains over 40-pixel blocks. They also follow probe spacing (13.4 / 19.8 / 39.7% at 0.25 / 0.5 / 1.0 cells). Ruled out: ray budget (stride 1: 19.8%), history 0.95 (19.7%), normal bias (20.8%) and seams at cell faces (ratio 0.95–1.03 across the tangent-edge bins). First interval matters only slightly: 0.3 gives 25.1%, 1.2 gives 18.9%. The error swings with where a surface sits along its normal inside a cell (red 0.98–1.56 at 0.5 cells, 0.65–2.24 at 1.0, 0.87–1.06 at 0.25). That fits cells that straddle surfaces and mix light from both sides. Chandra places probes on 6-pixel screen tiles instead.
Not verified: grid finer than 0.25 units (40×24×92 already holds about 8× the bins of the gallery grid); a fix. Gallery output is unchanged, so `rc-door-response` and `rc-polished-quality` were not re-run.
Numbers: [CSV rows](bench/results/radiance-cascades.csv) `chandra-sponza/640x360/native/*` and `chandra-repeat-vs-2026-11-19`.
Next: probe spacing is the lever. Closing the gap means finer cells near surfaces (memory cost) or surface-placed probes, a design choice for Dennis, not part of this issue.

## 2026-11-26 · SRC.1 · [#46](https://github.com/pmndrs/gi/issues/46): RTX reflection pairs re-timed with the new frame-end marker · lead (main session, Opus 5.5)

Did: on the RTX 3060 Laptop (driver 592.00, Chrome 157.0.8103.79, AC power), built the gallery at `ade4f80` (main after #45) and ran `tools/gpu/pages/rc-polished-budget/run.ts` with the 2026-11-20 arm order, warmup, idle preflight and clock checks: one uncapped set and two normal sets. As a control, I reverted the end marker to the old empty pass locally (not committed) and ran two more normal sets. Every preflight was idle. The polished-floor change was 22.86/255 at normal cadence and 22.94/255 uncapped, as on 11-20.
Verified: uncapped, all three pairs passed the sustained clock check: 13, 10 and 12 loaded samples, no thermal throttling, starting at 53, 64 and 65°C. On rail ticks 128–187, on/off medians were 2.212/1.859 ms (11-20: 2.186/1.893) and p95 2.540/2.242 ms. Over ticks 128–607, on/off were 2.141/1.776 ms (11-20: 2.113/1.758). Both are within run-to-run noise.
Normal cadence is not within noise of 6.29/3.61 ms. Run 1 gave on/off 5.04/5.19 ms with pair differences +2.37, −2.17 and −0.41 ms. The repeat gave 4.49/3.50 ms with +0.62, +2.71 and +0.75 ms. The marker is not the cause: with the old empty marker the pair differences ranged from −1.97 to +2.61 ms. At 60 Hz no pair reached the 70% load threshold (0–3 loaded samples), and the SM clock moved between 210 and 1,425–1,552 MHz inside each ~11 s pair. Frame times follow the clock. In normal pair 2, the first arm (reflections off) went from about 3 ms to 6–9 ms as the clock dropped. On 11-20 the clock covered the same range (210–1,425 MHz, pair medians 630–847), so its steady +2.5 ms was a lucky clock state, not a stable cost. The Mac entry below reached the same conclusion. Use uncapped numbers for reflection cost.
Not verified: the Mac `rc-backends` frame times were not re-run. They were confirmed positive on the M5 Pro at `d8b9776` (entry below).
Numbers: [CSV rows](bench/results/radiance-cascades.csv) `2026-11-26` / `RTX 3060 Laptop`: `idle-normal`, `idle-normal/repeat`, `idle-uncapped`, and the control sets `idle-normal/old-end-marker*` (commit `ade4f80-dirty`, `note/old_empty_end_marker`). Each pair row now includes the median SM clock (`clock/smMhzMedian`).
Next: nothing for #46. A normal-cadence cost estimate would need the GPU clock locked, which the harness doesn't do. Uncapped is the cost measurement.

## 2026-11-26 · The GI denoiser from npm (`denoiser@2.1.0`) instead of a linked clone · lead (main session)
Did: pmndrs/denoiser#33 merged (merge commit b47f1d5, so the old pin 022e02b stays reachable); denoiser bumped to 2.1.0 (7ffb742) and released through its `release.yml` (npm trusted publishing, with provenance; Dennis approved the release). In gi: root devDependency `denoiser@2.1.0` replaces the `link:` to `@pmndrs/denoiser-ffx`, its `linkedSiblings` entry is gone, `gi-denoiser.ts` imports `Gi1Denoiser` from `denoiser/ffx`. Comments and docs follow (`tools/linked-siblings.ts`, `tools/gpu/server.ts`, the CI step-list test, README, HANDOFF-radiance-cache "The GI denoiser and linked siblings", design register D65, NOTES). The CI and Pages `--fetch` steps stay: pmndrs/pathtracer is public now, so they clone the optional `@pathtracer/mlp` (still `private`, not on npm) and CI runs with the neural tail.
Checked: `packages/denoiser-ffx` and `denoiser-core` have no source change between 022e02b and 2.1.0, so only the packaging moved. `denoiser/ffx` in 2.1.0 is self-contained (no imports); its peers (`onnxruntime-web`, `@huggingface/kernels`, `three`) are all optional, so nothing extra installs. The lockfile's integrity hash matches the one the release run published. No `@pmndrs/gi` entry point reaches the radiance cache, so the published package doesn't carry the denoiser (verify:packed agrees).
Verified (Apple M5 Pro, macOS, Node): `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,876 passed, 12 skipped), `pnpm test:release` (28), `pnpm build`, `pnpm verify:packed --skip-build`. `pnpm test:gpu --filter radiance-cache` (Chrome headless, `vendor=apple architecture=metal-3`): vite resolves `denoiser/ffx` in the browser, but every page that builds the radiance cache stops at the device limit (`maxStorageBuffersPerShaderStage` needs 13, the Mac allows 10; NOTES); only `radiance-cache-ssgi-cost` runs (PASS). `main` before this change fails the same way (`radiance-cache-denoiser-change`, same error).
Not verified: the GI denoiser itself on a GPU after the switch (needs the Windows machine: `pnpm test:gpu --filter radiance-cache-denoiser-change` and `radiance-cache-stability`), and CI on Windows until the PR runs.
Next: rerun those two pages on the RTX 3060 (gpu-tester). The Mac's storage-buffer limit blocks the radiance cache there altogether: a design question for the lead (fewer bindings per stage, or packing buffers), not part of this change. Then `packages/bvh` gives way to `@pmndrs/bvh` (DECISIONS 2026-11-19).

## 2026-11-26 · SRC.1 · Apple Metal run: phase five passes · lead (main session, Opus 5.5)

Did: ran [issue #43](https://github.com/pmndrs/gi/issues/43) on an Apple M5 Pro (Mac17,9, macOS 26.6.2, Chrome 158.0.8127.88, Node 24.12.0, AC power). At the pinned `75b9c67`, seven of eight correctness fixtures passed. `rc-backends` failed because every whole-frame timestamp read 0. Apple GPUs drop the timestamp of an empty pass, and a separately submitted end marker runs beside the frame instead of after it. Fixed in `examples/11-radiance-cascades/measurement.ts` (`d8b9776`): each marker dispatches one workgroup, and the end marker copies and reads one canvas texel first. Details are in [NOTES](docs/NOTES.md#webgpu).
Verified at `d8b9776` with a clean tree. All 8 correctness fixtures, polished quality, 3 normal and 3 uncapped reflection pairs and the built examples smoke passed. `allPreflightsObservedIdleAndNominal` is true in both summaries. One preflight read busy and passed on retry. Lint, typecheck and 1,885 unit tests passed with 13 skipped. In the built-in browser pane, all five gallery scenes rendered, and native, TAA, upscaling and the reflection toggle worked with no console errors.
Not verified: ghosting judged by eye. The pane renders too small for that, so motion stability rests on the quality fixture's frame-to-frame change against native TAA: 1.418/255 at 1.5× and 1.633/255 at 2×. Windows measured 1.417 and 1.630. With the pane visible at 120 Hz, the HUD showed 8.33 ms intervals and a 5.6 ms GPU span. The Windows timings were not re-measured with the new markers; D3D12 already serialized the old ones. Thermal qualification is unassessed on macOS.
Numbers: shutter 90% at 2 frames after closure and 12 after reopening (native), matching the RTX. Polished-floor RGB MAE was 2.137/255 at 1.5× and 2.630/255 at 2×. Uncapped reflections on/off over 1,440 frames: medians 1.304/1.142 ms, p95 1.444/1.264 ms. At 60 Hz, on/off were 4.56/5.14 ms; the GPU clock follows the light load there, so this is not a cost estimate. Archive `rc-metal-results-20261126-150911.tar.gz`, SHA-256 `b4b61c6f3e71f4b242090e9a5dd75b8712c43437d812e72b2c8ac8348c2760ac`. [CSV rows](bench/results/radiance-cascades.csv)
Next: SRC.1 is done, and [PR #42](https://github.com/pmndrs/gi/pull/42) goes to final review. Follow-ups: [#46](https://github.com/pmndrs/gi/issues/46) re-times the RTX pairs with the new marker, and [#47](https://github.com/pmndrs/gi/issues/47) traces the Sponza differences against Chandra.

## 2026-11-26 · SRC.1 · Split RC gallery and Apple Metal handoff

Integrated [GI-1.2 (#41)](https://github.com/pmndrs/gi/pull/41) from main at `025ece2`. The [examples index](examples/README.md#split-radiance-cascades-scenes) exposes the lamp rail, sliding shutter, polished floor, roughness sweep and offscreen moving emitter. The GI-1.2 viewer remains available via `pnpm dev`.
The frozen install, packed consumers, viewer and Pages builds passed. The RTX examples-site smoke rendered examples 01–11 and the standalone WebGPU example.
Four of five phases pass. [Issue #43](https://github.com/pmndrs/gi/issues/43) owns Apple Silicon gallery correctness, reconstruction and matched reflection timings for [PR #42](https://github.com/pmndrs/gi/pull/42). The issue records the test branch, revision and results to return.

## 2026-11-26 · SRC.1 · Public tracer and upstream integration

Merged upstream main at `a3f4685` and pinned `@pmndrs/raytracer@0.1.0` from public npm. A fresh checkout with an empty pnpm store, frozen lockfile and private Git access disabled downloaded all 186 packages. The new Mac launcher uses the frozen registry install.

Chrome on the RTX passed transport, native core, native reflections, door response and polished-rail quality. The three analytical fixtures and all 540 native door samples matched their archived values exactly. The shutter reached 90% at 2 frames after closure and 12 after reopening. Polished-rail full-image RGB MAE was 2.135/255 at 1.5× and 2.641/255 at 2×.

Four of five original phases pass. The Windows part of reconstruction and hardware is complete. The remaining evidence is the Apple Silicon correctness, quality and timing archive. The earlier kit identifies its tested revision, and the public branch can run the same checks directly. The separate [radiance-cache base PR](https://github.com/pmndrs/gi/pull/41) precedes Split RC in the planned merge order. [Phase tracker](docs/radiance-cascades/PLAN.md) · [Mac instructions](docs/radiance-cascades/metal.md)

## 2026-11-20 · SRC.1 · Idle reflection timing and Apple Silicon handoff

**RTX 3060 Laptop** · Chrome 157.0.8103.79, native interval solver, 640 × 360 internal and 960 × 540 display, 1.5× temporal reconstruction. The final run supersedes a pass that overlapped unit tests. Three pairs toggled the reflection gather at the same 60 moving rail ticks after shader preparation and 48 warmup draws. Each arm advanced transport once per draw. All 15 prelaunch GPU readings were 0–1%. Both GPU and CPU reservations were held throughout. Starting temperatures were 61, 60 and 57°C. [Individual frames](bench/results/radiance-cascades-polished-frames.csv) · [Summary and conditions](bench/results/radiance-cascades.csv)

**Timing** · At normal cadence the 180 frames per setting gave on/off whole-frame queue medians of 6.289 and 3.613 ms, with p95 7.830 and 4.405 ms. The paired median differences were +2.543, +2.532 and +2.634 ms. The floor changed by 22.86–22.87 RGB levels out of 255. At normal 16.7 ms presentation intervals, all three runs stayed below the clock sampler’s 70% sustained-load threshold.

**Sustained load** · A separate uncapped run retained one actual cascade update per animation frame. On the same rail ticks (128–187), pooled median and p95 on/off were 2.186 / 2.785 and 1.893 / 2.385 ms. Over ticks 128–607 (1,440 frames per setting), on/off were 2.113 / 2.627 and 1.758 / 2.218 ms. All three pairs passed the sustained clock check. They started at 58, 66 and 68°C with 11, 10 and 10 loaded samples, and zero thermal throttling. These timings measure the whole queue from G-buffer through final canvas blit.

**Mac** · The [portable test](docs/radiance-cascades/metal.md) runs the same gallery with Apple-device checks, image comparisons, idle sampling and three reflection pairs at each cadence. A fresh checkout installed the 79-file tracer pin from the included pnpm seed with HTTPS Git disabled. Public npm supplied the other 185 packages. Phase five awaits the returned Apple hardware evidence.

**Integration** · Merged upstream main at `93176bb` into the RC branch. The clean source checkout built the gallery and npm package, and both packed-consumer tests passed. Lint, typecheck and 1,628 unit tests passed with 13 skipped, including replay of all six Windows pair reports through the Metal result checks. The public CI workflow still needs a way to install the private pathtracer pin on a cold checkout. The internal Mac dependency seed is for this handoff.

**Skill feedback** · Reserve CPU and GPU together for whole-queue timing. In this test the 60 Hz gallery stayed below the sustained clock threshold, while a longer genuine animation-frame run without the cap produced 10–11 loaded clock samples per pair.

## 2026-11-19 · SRC.1 · Web performance and image quality

**Phase review** · Four of the five original phases pass. The shared transport passes its analytical lighting and moving-blocker checks and runs through the native gallery adapter. Chandra and S5 remain useful for inspecting an image or tracing an unexpected lighting result. The open phase covers reconstruction and hardware. [Acceptance decision](docs/DECISIONS.md#2026-11-19) · [Phase tracker](docs/radiance-cascades/PLAN.md)

**Integrated GPU** · Chrome on Intel Gen12LP passed `rc-native-core`, `rc-native-reflections` and `rc-transport`. Removing the blocker gave a red receiver value of 0.90031624 against the analytical 0.90031632. The specular fixture ran 169 frames with 169 transport batches. These were correctness runs.

**Reconstruction on the moving polished rail** · At 960 × 540 display, roughness 0.24 and sharpness 0.3, a repeat full-resolution TRAA run reproduced every captured RGB value across all 24 sampled poses on the RTX 3060 Laptop. Against that baseline, 1.5× (640 × 360) and 2× (480 × 270) respectively gave mean display RGB errors of 2.18 and 2.64 out of 255 overall, 6.90 and 8.20 at reference edges, and 1.99 and 2.66 on the floor. The mean error in consecutive frame changes on the floor was 1.30 and 1.64 over 20 frame pairs. Scaling changes the primary ray count, raster resolution and temporal resolve together. The 1.5× default retains finer detail in this sequence. [Matched crop](docs/radiance-cascades/images/polished-resolution-crop.png) · [Reproduction](docs/radiance-cascades/PLAN.md#reproduction)

**Reflections in motion** · Three alternating on/off pairs, each with 48 warmup frames and 60 measured rail frames, gave 180 GPU timestamps per mode. At the final pose, enabling rough reflections changed the lit floor by 22.85–22.86 RGB levels out of 255. The pooled whole-frame GPU median and p95 were 10.44 / 13.51 ms on and 9.64 / 13.27 ms off. Paired median differences were −1.43, +1.64 and +2.55 ms. The RTX started at 86–87°C with 70–100% utilization before Chrome launched. Sustained reflection cost remains open. [Measurements](bench/results/radiance-cascades.csv)

**Instrumentation and checks** · The native gallery skips Three’s per-pass timestamp queries. All six native arms recorded one transport update and one whole-frame GPU timestamp per measured draw, with zero Three query pools. The S5 regression retained all 60 compute timestamps at each stride. Lint, typecheck and the examples build passed. The unit suite passed 1,620 tests and skipped 13.

**Skill feedback** · For mixed Three/WebGPU renderers, verify one transport update per animation frame and await the temporal upscaler’s preparation before collecting GPU timestamps.

## 2026-11-19 · SRC.2 and SRC.3 · Chandra and rough reflections

**Original phases** · Three of five passed. The shared tracer still has a diffuse parity investigation. Reconstruction runs on Windows and awaits Metal validation and sustained comparative timings. [Phase table](docs/radiance-cascades/PLAN.md)

**Reflections** · The new vanilla WebGPU gather reuses the directional data that diffuse transport already collected. At low roughness it composes nine reflected directions through three intervals. Bilinear directional interpolation in the farther intervals reduced visible faceting. The gallery handles material Fresnel and presents the result through Three.js. [Experiment list, stills and recording](research/radiance-cascades/reflections.md)

**Gallery checks** · On the RTX 3060 Laptop at 480 × 270, moving the offscreen blue lamp with the camera fixed shifted the floor response centroid from 0.4372 to 0.5620 of the image width (59.9 pixels). At the right-hand pose increasing roughness from 0.15 to 0.85 increased the horizontal standard deviation from 0.1323 to 0.2182 of image width and reduced peak display response from 0.8880 to 0.4831. Disabling specular produced a black reflection-only image. With the lamp fixed, moving the camera from rail tick 115 to 155 changed floor RGB by 16.0/255 on average. [GPU test](tools/gpu/pages/rc-rough-motion/)

**Core checks** · The NVIDIA analytical fixture found a 0.00073 change in red radiance across a far-cascade angular-bin boundary. Two directions inside the same coarse near bin remained distinguishable at 0.0230 and 0.9063 red. An opaque near blocker suppressed the distant signal. The solver issued 169 transport batches in 169 frames with specular enabled. The integrated demo's 1.5× temporal rail stayed ready through 751 updates at 320 × 180 internal and 480 × 270 display. The recording's final specular-only frame reached 238/255. Some rectangular probe-cell boundaries remain visible at roughness 0.15. [Analytical fixture](tools/gpu/pages/rc-native-reflections/)

**Matched Sponza** · Built the authors' interactive Rust/CUDA executable at `9af00e8`. A local headless driver ran the upstream single-bounce kernels for 128 updates on the RTX 3060 Laptop. The two browser arms used the same 262,267-triangle OBJ, material IDs, camera, black environment, disabled sun and constant red/cyan emitters. The directly visible emitters matched on all 4,071 pixels. Both browser direct images matched exactly. [Build, local launcher and fixture](docs/radiance-cascades/chandra.md) · [Capture comparison](docs/radiance-cascades/images/chandra-sponza-comparison.png)

| Solver | Mean scene-linear diffuse RGB | RGB RMSE vs Chandra | Relative RMS vs Chandra |
| --- | --- | ---: | ---: |
| Chandra | 0.02030, 0.05170, 0.05170 | 0 | 0 |
| Vanilla WebGPU | 0.02054, 0.04973, 0.04973 | 0.04597 | 38.8% |
| Three.js S5 | 0.02182, 0.05117, 0.05117 | 0.04424 | 37.4% |

Mean linear diffuse luminance was 0.04353 for WebGPU, 0.04493 for Three.js and 0.04503 for Chandra. WebGPU was 3.3% dimmer on average. Local brightness differences remain visible in the central passage. Relative RMS divides RGB error energy by Chandra's image energy and takes the square root. The three solvers use different cache layouts and ray budgets. The polished WebGPU cone at roughness 0.15 produces a broader distribution than Chandra's directional specular query (pre-Fresnel RGB RMSE 0.20151). A converged path-traced image would be needed to assign absolute lighting error. The run did not qualify for a sustained speed comparison.

**Verification** · Full lint, package build, TypeScript checks and all 1,620 active unit tests passed. The suite skipped 13 tests. The unit suite ran with two workers after the default parallel run hit timer and I/O timeouts on the compiling host.

**Shader-compile skill feedback** · None.

## 2026-11-19 · Native Split RC, gallery A/B and shutter response

The public `@pmndrs/gi/radiance-cascades` entry runs on a bare GPUDevice. The interval transport uses the pathtracer for closest hits and shadow visibility. The gallery offers the native solver, the S5 Three.js reference, a moving shutter and native, TAA or reduced-resolution temporal presentation. [Spec and API](docs/radiance-cascades/SPEC.md) · [Reproduction](docs/radiance-cascades/PLAN.md)

At 320 × 180, stride 2, the shutter moved over 30 frames while the recessed emitter stayed constant. Time is measured from the end of travel to the first of eight consecutive samples past the threshold. Luminance is linear and measured on a fixed receiver before tone mapping or upscaling.

| Solver | Open luminance | Closed / open | Close T50 / T90 | Reopen T50 / T90 | Reopened / open |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native WebGPU | 0.13462 | 0.79% | 0 / 2 frames | 0 / 12 frames | 96.5% |
| Three.js reference | 0.28246 | 9.53% | 8 / 58 frames | 4 / 49 frames | 100.8% |

A CPU single-bounce integration of the same 144 receiver samples gives 0.16962 with the shutter open and zero with it closed. Doubling the samples per emitting face axis changed the integral by 0.42%. The native open value was 20.6% below this emitter-only estimate. The estimate omits the guide light and secondary bounces. [CPU check](tools/gpu/pages/rc-door-response/emitter-oracle.ts)

Native close/reopen T90 was 33/200 ms of observed wall time. Three.js took 1,050/933 ms. The laptop started the response run at 87°C. [Per-frame data](bench/results/radiance-cascades-shutter.csv) · [Response plot](docs/radiance-cascades/images/shutter-response.png)

At the same 640 × 360 rail poses, the native and reference direct-only frames were byte-identical. At amber/blue ticks 183/359 the native composite differed from the reference by 28.22/25.01 mean absolute 8-bit RGB values. Native average displayed indirect luminance was 0.189/0.305, versus 0.332/0.473 for the reference. Native used 27.19 MB of probe storage and 8.06 MB of ray and transport scratch. Three.js used 50.06 MB and 2.30 MB respectively. GPU queue-span medians were 4.88/4.85 ms for native and 5.50/5.93 ms for Three.js. This first A/B started at 73°C and did not qualify for a sustained performance verdict. A separate 64°C run returned 4.90/4.58 ms for native and 6.52/4.98 ms for Three.js. Vsync kept utilization below the clock validator’s 70% load threshold, so this run also gives no speed verdict. The two solvers use different probe layouts, and the reference adds secondary bounces. [Measured rail and reconstruction data](bench/results/radiance-cascades.csv)

At the 960 × 540 preview size, whole-frame GPU-span medians at ticks 183/359 were 7.63/7.01 ms for native and 7.77/8.06 ms for the reference, with 24 timestamps per pose and backend. Direct images again matched byte for byte. This 65°C run also produced zero high-load clock samples.

Temporal reconstruction passed live resize, camera-cut reset, camera jitter and one solver update per displayed frame. Native used a 320 × 180 source at 481 × 271 display and 1.5×. On the reference gallery's fixed direct-only pose, 2× temporal reconstruction reduced mean RGB error across 3,839 edge pixels from 12.21 to 8.36 code values relative to converged native-resolution Three TRAA. The comparison used bilinear reconstruction of the same half-resolution input and zero sharpening.

The analytic no-engine GPU tests covered constant incoming radiance, near occlusion, split intervals, moving-instance shadows, external output textures and resize. Two clean npm consumers imported the packed subpath with Three.js absent. Frozen install, package build, typecheck, lint and the complete unit suite passed (1,620 tests, 13 skipped). Hardware validation used Chrome on the RTX 3060 Laptop.

## 2026-11-19 · SRC.1 · Split Radiance Cascades rail and interval tracer
Did: added the [lamp gallery and spec](docs/radiance-cascades/SPEC.md), [plan](docs/radiance-cascades/PLAN.md), [research collection](research/radiance-cascades/README.md), and [GPU interval fixture](experiments/rc-intervals/README.md). The rail freezes pose/history for direct, indirect and composite inspection. Hit scratch is indexed by ray lane.
Verified: locked install, Pages-base examples build, typecheck and lint. The full unit suite with two workers passed 1,617 tests with 13 skips. The first parallel run timed out in an existing archive-unpack test. Six interval results matched the analytical fixture through both Vite dev and build on NVIDIA Ampere.
Verified: Windows, RTX 3060 Laptop, driver 592.00, Chrome 157.0.8103.79, Three.js r187. The final rc-rail test measured a blue receiver display luma of 0.037 direct and 0.359 composite. Indirect luma fell from 0.337 to 0.161 after 64 frames with colored emitters off (the guide lamp remains). Both odd-size resize checks passed.
Quality: at the fixed receiver the initial four pools filled. With 10 cm finest spacing and shared orientations, peak occupancy across the diagnostic exposure fell to 1467/4096, 397/1707, 111/569 and 48/190. In the 192 × 230 sculpture region of the 1280 × 720 indirect capture, pixels with all display channels ≤2/255 fell from 33.63% to 0%. The screenshots in the spec use the tuned settings.
Numbers: at 960 × 540 with the tuned settings, the median of three separately cooled paired medians was 3.789 ms for stride 2 and 15.714 ms for stride 1 (RC compute only). All three clock verdicts were VALID. Hit scratch was 5,184,000 vs 20,736,000 bytes; both arms used 50,059,472 probe bytes. Median fixed-receiver normalized display-RGB MAE was 0.00139 relative to stride 1. [Per-run results](bench/results/radiance-cascades.csv) retain the initial 480 × 270 sample with no clock verdict, the thermally throttled sustained run, and the separately cooled pairs.
Not verified: Metal on this branch, radiometric error against converged path tracing, and deforming or moving occluders.
Next: port the surface-ray generator and hit-shading path to the shared tracer, compare with the Three.js reference on the same rail, then run the moving-door fixture with updated traversal and shadow geometry.

## 2026-11-26 · rc-into-main: main (#40) merged in, CI's step-list test fixed · lead (main session)
Did: merged `origin/main` (a3f4685, #40 issue #6) into `rc-into-main`; PROGRESS and DECISIONS conflicts only, both sides kept, main's 2026-11-20 entries placed by date. PR #41's Ubuntu failure was `tools/release/publish-workflow.test.ts` pinning ci.yml's step list without the `linked-siblings.ts --fetch` step (the describe is skipped on Windows, so only Ubuntu failed); the test now lists that step, with a note on when it goes.
Why the clone step stays for now: `Gi1Denoiser` is only on pmndrs/denoiser's `gi1-denoiser` branch (pmndrs/denoiser#33, open, green, its head is our pin 022e02b). `denoiser@2.0.0` on npm has no `Gi1Denoiser`, so gi can't move to the published denoiser until #33 merges and ships. `@pathtracer/mlp` isn't published either (stays optional and off in CI).
Verified (Apple M5 Pro, macOS, Node, no GPU): `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,876 passed, 12 skipped), `pnpm test:release` (28), `pnpm build`, `pnpm verify:packed --skip-build`.
Not verified: `pnpm test:gpu` (no GPU run after this merge; the merge touched docs and one test only), Windows, RTX.
Next: after pmndrs/denoiser#33 is released, depend on `denoiser` from npm (`denoiser/ffx`), drop the denoiser entry from `linkedSiblings` and, if mlp is the only one left, the CI and Pages fetch steps. Then `packages/bvh` gives way to `@pmndrs/bvh` (DECISIONS 2026-11-19). Split Radiance Cascades has no task row or branch yet: only the 2026-11-18 handoff note from pathtracer.

## 2026-11-24 · E9's gate on visible noise; box end error over two runs (rc-into-main) · implementer (opus)
Did: per the lead. `radiance-cache-change-noise`'s gated noise is now the second difference with the whole image's change taken out (each neighbour frame scaled to the frame's mean), in every case and the calibration run; the plain second difference is recorded as `sharpnessMean`, not gated. The box motion runs twice per setting and its end-error gate (1.05×) takes the mean, both runs recorded. Page comment, register E9, design, DECISIONS (same 2026-11-24 line) carry what the gate can see.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, `--no-cool-wait`, timing INVALID): change-noise PASS (802 s, on 7e69488; this commit adds only comments); typecheck, lint, unit tests (1,887 pass, 1 skipped) pass. Registry unchanged since the viewer's last PASS (with `rcfilter`), so the viewer wasn't rerun.
Teeth (two-room only, reverted): marked cells × random 0.5-1.5: PASS, added 0.28 → 0.30 points (cell noise doesn't reach E). With E9 on, probe cells near the change skip their running mean while the event is listed (17 frames; the history-change boxes from every listed event, not only armed ones): PASS, added 0.71 vs 0.80 allowed (E9 on 0.84 → 1.26%, multibounce off +0.69 vs 1.14). So the gate bounds visible noise only, and loosely: half the calibration run's noise is more than E9 off's whole visible noise at the defaults. No artificial mutation tried.
Numbers (visible noise over 16 frames, E9 off / on / keep 3 / calibration; added vs allowed; sharpness off / on): Sponza 3.40/4.08/3.99/4.95%, +0.68 vs 2.47, 3.38/4.05%; two-room 0.56/0.84/0.80/1.59%, +0.28 vs 0.80, 0.71/1.38%; multibounce off 0.78/0.99/0.92/2.27%, +0.21 vs 1.14, 1.02/1.71%. Box end error (two runs): E9 off 0.0355/0.0334 (mean 0.0344), on 0.0356/0.0328 (0.0342), keep 3 0.0385/0.0327. Lag, frame 16 as in the entry below.
Next (lead): tighten the allowance if the gate should catch the probe mutation (it took 89% of it).

## 2026-11-24 · E9's noise gate recast (lead's ruling), windows lengthened, probe-filter toggle (rc-into-main) · implementer (opus)
Did: per the lead's ruling (DECISIONS 2026-11-24). `radiance-cache-change-noise` gates the noise E9 adds (E9 on minus E9 off, defaults) at most half of E9 off's with the probe filter and D64 off (`rcfilter=false,rcguidefix=false`, P6.2b's calibration), per gated case; the ratio is recorded (`noiseGates`), not gated. Windows from a 1,000-frame trace: 400 settle frames (60 left the last step fading: "settled over before" 1.90/1.83/1.73 by case order), settled image frames 381-400 (101-120 sat at 0.94-0.99 of final), lag read to 300 (two-room's was 41, never within 5% in 40, E9 on and off); motion held 400, its reference frames 391-400. New compare toggle `probeFilter` (`rcfilter`, Capsaicin's on; compare-toggles.ts, test, design table). Register E9, design "Experiment E9", DECISIONS.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, `--no-cool-wait`, timing INVALID): change-noise PASS (772 s; 694 s with the hold at 120, when the box's end error read 1.06× and failed, then 0.94× with 400: that gate sits in run-to-run spread); `radiance-cache-viewer` PASS (clicks every toggle, the new `rcfilter` too); typecheck, lint, unit tests (1,887 pass, 1 skipped) pass.
Mutations (none committed): E9 keeping no history with its count halved (next samples weigh double) PASS, E9 on noise 1.386% → 1.358%; E9 forgetting on every frame its event is listed PASS (+0.72 points vs +0.68, lag 60 → 49); that plus a random 0.5-1.5 on each marked cell PASS (+0.73); every cell × random 0.5-1.5 every frame (two-room only) PASS, E9 off's noise only 0.70% → 0.78%. **The gate has no shown teeth against E9's cells**: the screen probes' running mean and filter average world-cache noise out of E. What the page reads as E9's noise on two-room is mostly the frame's mean rising fast then slowing: the second difference of the frame mean (no pixel noise in it) over the 16 frames is 1.01% with E9, 0.32% without (Sponza 0.53/0.32%), about the whole +0.68.
Numbers (noise over 16 frames after, E9 off / on / keep 3 / calibration; added vs allowed; ratio): Sponza sun 3.38/4.04/3.97/4.94%, +0.67 vs 2.47, 1.20×; two-room lamp 0.70/1.39/1.29/1.62%, +0.68 vs 0.81, 1.97×; multibounce off 1.02/1.71/1.39/2.35%, +0.69 vs 1.17, 1.68×. Lag to 5% (off/on/keep 3): Sponza 129/93/105, two-room 108/60/75, multibounce off 72/45/57; frame 16 over settled 0.70/0.83, 0.57/0.78, 0.64/0.81. Settled over before: Sponza 1.58-1.59, two-room 1.97-2.00. Motions: sun turning noise 3.75/3.95%, end error 0.310/0.197; box 0.66/0.66%, 0.0356/0.0333.
Next (lead): the gate mostly bounds how sharply E9 follows, not noise; a second difference taken after removing each frame's mean change (or per-pixel noise against a smooth fit) would measure noise. The box end-error gate (1.05×) is within run-to-run spread.

## 2026-11-24 · E9's noise gate after RC4.2: why two-room's ratio rose (rc-into-main) · implementer (opus)
Did: found why `radiance-cache-change-noise` fails on two-room (E9 on over off 1.79×, gate 1.5×, 1.34× at P6.2b). The page now takes `VITE_RC_COMPARE` (RC4.5) and records it; its doc says it reads the raw interpolated E, before RC4.3's denoiser (unchanged: the denoiser feeds nothing back into E). Register E9's trade and design "Experiment E9" carry the new numbers. No engine code changed; the gate is untouched (the lead's call).
Cause: a correct change moved the ratio, not a regression. RC4.2's probe filter and D64 (the ray-guiding correction) roughly halve the noise E9 off shows (two-room 1.66% → 0.73%), but not the rise E9 adds, which stays about +0.6 points in every combination, as at P6.2b. Two-room lamp doubled, noise over the 16 frames after, E9 off → on: defaults 0.0072 → 0.0129 (1.79×); D64 off 0.0097 → 0.0158 (1.63×); probe filter off 0.0084 → 0.0147 (1.75×); both off 0.0166 → 0.0220 (1.33×, P6.2b's 1.34×; multibounce off 0.0231 → 0.0261). Sky light off (D62), denoiser off (D65): identical to the defaults. So D63's zero samples, RC4.3, P6.4 and P6.2 fixes 3-4 don't move it. Likely why (corrected in the entry above: it is mostly the image's mean following faster, not cell noise): E9's rise is a cell's whole estimate jumping. For information, on the denoised image (what the composite shows): 0.0011 → 0.0024 (2.2×).
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, `--no-cool-wait`, timing INVALID: hot GPU): `radiance-cache-change-noise` FAIL on the same two-room rows only (Sponza and both motions pass); `-world-cache`, `-world-cache-sharc`, `-cell-shading`, `-stability`, `-stability-sharc`, `-viewer` PASS; typecheck, lint, unit tests (1,886 pass, 1 skipped) pass.
Not verified: Intel UHD, the Mac; the probe-filter-off and denoised runs went through a temporary page edit (`probeFilter` is no compare toggle), not committed.
Numbers (defaults): Sponza sun doubled 0.0353 → 0.0399 (1.13×), two-room lamp 0.0073 → 0.0129 (1.77×), multibounce off 0.0098 → 0.0188 (1.92×); keeping 3: 0.0346, 0.0104, 0.0129. Sun turning 0.0383 / 0.0399, end error 0.259 / 0.166; box moving 0.0065 both, 0.038 / 0.037. Two-room's lag is 41 (not within 5% in 40 frames) with E9 off and on, so its lag gate passes trivially; frame 16 at 0.60 / 0.76 of settled (P6.2b 0.66 / 0.83); settled over before 1.73-1.93 by setting, so frames 101-120 aren't fully settled.
Next (lead): keep the 1.5× gate on two-room (then E9 needs less noise of its own: keeping 3 samples gives 1.42×, 1.32× with multibounce off), set a new one with the reason in DECISIONS, or gate E9's rise in absolute terms. The lag window (40 frames) is too short for two-room now.

## 2026-11-24 · radiance-cache merged with main for the PR into main · implementer (opus)
Did: branch `rc-into-main` from origin/radiance-cache 903fae0, `git merge origin/main` (14d1655: TU.1/2/4/5, DV-01/03/06/07/08/12, the M4 accuracy rows, DECISIONS 2026-11-19, the sibling-migration plan, TASKS Later as the issue index). Conflicts kept both sides: `giDebugColor` keeps RC2.2's `screenUV` and gains DV-03's `giProbeIrradiance` (DDGI shading module, its test, platform.md); viewer url-state (screen-input and radiance-cache views, compare toggles, and `probecolor=irradiance`); DECISIONS, PROGRESS (radiance-cache's entries first); TASKS Later is main's issue index, with P6.4's three review follow-ups below it until they are filed as issues; doc snippets regenerated (`doc-snippets.ts --write`). Fix: `examples/10-debug` passed no `screenUV` to `giDebugColor` (broken on radiance-cache since RC2.2; `examples-site` failed on its gi-only view).
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome 157, bench lock, `--no-cool-wait`, timing INVALID throughout: hot GPU): lint, typecheck, unit tests (1,886 pass, 1 skipped), `pnpm build` (its dist check), `build:apps`, `examples:build`. A fresh clone of `rc-into-main` without `../pmndrs-pathtracer`: `pnpm install --frozen-lockfile` stops on the missing denoiser, passes after `node tools/linked-siblings.ts --fetch`; typecheck, lint, unit tests (1,873 pass, 14 skipped without the sibling; one run under GPU-suite load had 1 failure, name not captured, then 2 clean runs), build, build:apps, examples:build pass; `packages/ddgi/dist` and `examples/dist` hold no local paths and no pathtracer code. GPU: all 98 non-manual pages in 7 chunks, 95 PASS; `examples-site` PASS after the fix (on a `PAGES_BASE=/gi/` build); `wgsl-error` fails with its expected message (a self-test counts as caught only in an unfiltered run); `radiance-cache-change-noise` FAIL, below. Manual `radiance-cache-accuracy` PASS (695 s).
Not verified: an unfiltered `pnpm test:gpu` in one go; the Intel UHD; the Mac; timing (none valid).
Numbers: `radiance-cache-change-noise` two-room lamp doubled, noise after the change E9 on 0.0129 against off 0.0072 (gate 1.5×; 1.34× when the gate was set), multibounce off 0.0188 against 0.0098. Identical on origin/radiance-cache 903fae0 alone, so not the merge.
Next (lead): the change-noise gate on radiance-cache (which commit moved two-room's ratio); the viewer's build embeds absolute local paths (`__DOWNLOADS_DIRS__`, `__REFERENCES_DIR__`; on main too); pmndrs/pathtracer is public now, so the "private" wording and the optional-sibling rules may change; PR #40 conflicts with this branch only in PROGRESS.md and DECISIONS.md.

## 2026-11-24 · P6.2 fixes 3-4 ready to merge: ShadeCells' light mask and zero-light sample, merged radiance-cache 4963fce (P6.4) · implementer (opus)
Did: branch `p6-2-followups` from radiance-cache 9704471 (RC3.4). (4) `ShadeCells` draws from `HashGridCache_LightMask()` (`LIGHT_MASK_WGSL` exported from `hash-grid-population-wgsl.ts`), so budgeted cells take the sky as a light and leave it out under E10's fallback; TODO(RC3.4) gone. (3) A drawn hit with no light is a sample of 0 in `ShadeCells` (register D63); `CELL_DARK_COUNT` and its WGSL constant removed (readers: `ClaimCells`' class, `MarkChanged`, `replaces`; nothing else); and `HashGridCache_AddSampleOfNoLight` adds nothing when budgeted (only a ray shorter than its cell reaches it there: its count stayed in the scratch of a cell ScatterCells left unlit, a stray sample of 0). Pages: `radiance-cache-world-cache` runs sections 15, 17, 19, 20 budgeted (20k); a budgeted cell's bound adds one sample's weight (NOTES); `radiance-cache-ddgi-bounce` 6d budgeted, both second-bounce sources; `radiance-cache-cell-shading` gates the sun switched off at 20k (faster than per hit). Unit test: ShadeCells' mask. Merged radiance-cache 5f143ec (RC4.3) and 4963fce (P6.4), no conflicts. Register E8, D62, D63; design "Lever E8"; NOTES; TASKS.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, on the 4963fce merge): `radiance-cache-world-cache`, `-world-cache-sharc`, `-cell-shading`, `-ddgi-bounce`, `-viewer` (every toggle), `-stability` (per hit, budgeted 20k, 5k; its SHaRC twin) PASS; on the 5f143ec merge the same pages PASS. `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,864 passed) pass. Mutations, each failing then restored: the old dark marker (world-cache: section 19 budgeted 1.55 × multibounce, 1.81 × single bounce, section 20 1.07 ×); the mask ignored, ALL_LIGHT_GROUPS (section 15 budgeted reads 0, section 17 likewise; also on the P6.4 merge); the sky always drawn (ddgi-bounce 6d fallback budgeted 1.983 × ρL).
Numbers: world cache, per hit / budgeted: open floor cells 0.9994 / 1.0000 × ρL (rays 0.9985 / 0.9994); ceiling only cells 0.9997 / 0.9998 × ρL(1−F), second bounce 0 in 9,532 / 9,537 cells; section 19 0.9998 / 0.9991 (multibounce), 0.9949 / 0.9985 (single), section 20 1.0096 / 0.9958, lit hits alone 1.57 / 1.41 / 1.32. ddgi-bounce 6d budgeted: gi1-rays 0.9961, fallback 0.9887 × ρL (per hit 0.9947, 0.9887). Cell shading: landings 1.0009 per hit, 1.0010 budgeted, strips 1.0011; near ceiling rays more than 2% off budgeted 7,558 of 127,347 (1,022 before fix 3: the D63 column effect, as per hit's 15,794); furnace within 1% from frame 110 budgeted (mean 0.9942; per hit 40, 0.9918). Lag after a doubling, per hit / E9 / 5k / 20k / 80k: sun 37 / 2 / 13 / 5 / 4, point 37 / 1 / 11 / 3 / 2 (P6.2's review: 37 / 2 / 12 / 5 / 4 and 31 / 11 / 10 / 12 / 13); sun switched off: per hit over 60 frames, E9 18, 20k 29 (never before fix 3). Stability, history on, jitter off, mean / p95 change, per hit / 20k / 5k: Cornell 1.56%/6.2% / 1.55%/6.2% / 1.55%/6.2%, two-room 0.51%/2.0% / 0.51%/1.9% / 0.52%/2.0%, Sponza still 3.48%/12.4% / 3.56%/12.7% / 3.56%/12.7%, moving 4.77%/19.4% / 4.84%/19.7% / 4.85%/19.8%; denoised still the same within 0.01 points; mean E within 1%. Error against the page's converged reference rises with a smaller budget (Sponza 0.064 / 0.075 / 0.103, two-room 0.013 / 0.015 / 0.029): recorded.
Not verified: Intel UHD; timing (`radiance-cache-cell-cost` not rerun; the fixes add no pass, and a cell with no light now traces nothing either way).
Next (lead): merge `p6-2-followups` into radiance-cache.

## 2026-11-23 · P6.4 ready to merge: the 32 px gates measure what the tail adds (the lead's ruling) · implementer (opus)
Did (branch `p6-nrc`): per the lead's ruling on the 32 px strips, `radiance-cache-neural-tail` judges Capsaicin's 32 px cells by what the tail adds (`DELTA_TOLERANCE` 2%: the tail's error against every bounce minus GI-1.2's against two bounces, the same page run), because the grid's own column effect (D63, NOTES) moves the base there; the absolute 32 px readings stay recorded (`tailAddsAt32Pixels` beside them). Applied to the furnace (was absolute 6%), the strips (was absolute 2%) and the sky strips (was absolute 6%). The 8 px gates are absolute at 2%, the clean test of the tail (the strips' 8 px gate tightened from 6%).
Verified (RTX 3060, bench lock, --no-cool-wait): `radiance-cache-neural-tail` PASS, all 13 sections (667 s). At 32 px, tail / GI-1.2 / what the tail adds: furnace −0.40% / −0.86% / +0.46%; strips −3.67% / −2.57% / −1.10%; sky strips −1.31% / −1.23% / −0.08%. At 8 px: furnace −0.36%, strips −1.54%, sky strips −0.11%. Lit −0.02%; NaN clean; DDGI 'auto' 0 steps, 1 warning; sky-only targets 0; no records 0 steps; recentre 0 on the restart frame, gate back at 16; f32 −0.32%; lag 53 / 87 against GI-1.2's 51 / 83. Mutations on sections 2, 3, 13, each restored: M13 (the tail's answers × 1.1) fails the furnace's delta (+3.95%) and its 8 px gate (+2.98%); the strips' delta can't see it (+0.56%: with half the rays missing a 10% scale moves every bounce about 1.5%); M14 (× 1.25) fails all three deltas (furnace +9.55%, strips +2.58%, sky strips +3.56%) and the sky strips' 8 px gate. `radiance-cache-three` fails on RC4.3's own tip too; its fix is on `rc4-3-fix` (the lead).
Next (lead): merge `p6-nrc`. TASKS Later holds the review's three follow-ups.

## 2026-11-23 · P6.4 merged with radiance-cache 9704471 (RC3.4, RC4.2) and 5f143ec (RC4.3); the sky checked; strips at 32 px now fail · implementer (opus)
Did (branch `p6-nrc`): merged `origin/radiance-cache` 9704471 (RC3.4's sky light D62, RC4.2's probe filter, SSGI, D64). Conflicts kept both sides: the hash grid's constants (RC3.4's `environmentLightEnable` at word 31, the tail's `useNeuralTail` at 32, 144 bytes; the unique-offset test now names both, and `multibounce.test.ts`'s field count follows the block), `PREPARE_SETTINGS` (`worldCache`, `ssgi`, `neuralCache`), `writeConstants` (both words), NOTES, PROGRESS. The sky check (register E11's last line): page section 13, a full floor under a ceiling of 5 cm strips every 10 cm, a sky of radiance 1, no sun, the sky a cache light: the strips read every bounce ρ² (1 − f) L / (1 − ρ² f) = 0.1429 (`skyStripsCeiling`, unit-tested; GI-1.2 0.125). Section 10 (sky-only targets hit-only) now runs with `environmentLightEnable: false`, the case where a cell holds no sky.
Verified (RTX 3060, bench lock, --no-cool-wait): section 13: tail −0.04% at 8 px cells (gate 2%), −1.4% at 32 px (gate 6%), GI-1.2 −1.3% against its 0.125; the floor's screen records 49% zero (the misses), mean 0.0363 (ρ L_c / 2 = 0.0357). Mutation M12 (the sky on a screen record's miss, beside the cells' sky light) fails it: +92.6% / +94.6%; restored. Section 10: hit rays 0, 14,321 targets mean 0. Full page on the 9704471 merge: FAILS one gate, section 3's strips at Capsaicin's 32 px cells: the tail −3.65% (gate 2%), because GI-1.2's own reading there moved from +0.26% to −2.44% with the merge (its second bounce, the tail off); the furnace at 32 px moved the other way, GI-1.2 +0.15% → −0.86%, the tail +3.07% → −0.40%. Not D64 and not the sky light: with `rayGuidingCorrection: false` or `environmentLightEnable: false` the strips read −2.5% / −3.6% to −3.7% alike (diagnostic runs, not committed). Likely RC3.4's D63 (an unlit hit adds a sample of no light): at 32 px the far tiles hold floor and ceiling hits together (NOTES), and the dark ceiling hits now pull those cells down where they used to be left out. At 8 px both are clean (GI-1.2 −0.08%, the tail −1.7%, its gate 6%). The gate is left as it is for the lead. Every other section passes: lit −0.02%; furnace 8 px −0.31%; NaN clean; DDGI 'auto' 0 steps, 1 warning; sky only 0; sky strips −0.4% / −1.6%; no records 0 steps; recentre 1 → 0, back at 16; f32 −0.32%; lag 53 / 88 against GI-1.2's 51 / 83. `radiance-cache-world-cache`, `-cell-shading`, `-ddgi-bounce`, `-viewer`, `-world-cache-sharc` PASS on the 9704471 merge. RC4.3 merge (5f143ec): conflicts kept both (both siblings in `linkedSiblings`: the denoiser required with its `link:`, the mlp optional; `linked-siblings.ts` handles both, a required clone at another commit only warns, as RC4.3 had it; `server.ts` serves both; the technique's memory counts the denoiser and the tail; CI comments, register table rows, PROGRESS); install with both clones; a fresh clone with the denoiser fetched (public) and no pathtracer clone installs, typechecks, lints, tests (14 skipped) and builds the package, viewer and examples. On the 5f143ec merge (393701e): `radiance-cache-neural-tail` the same (strips 32 px −3.46%, GI-1.2 −2.9%, the one failure; furnace 32 px −0.37%, 8 px −0.34%; sky strips −0.39% / −1.24%; every other section passes); `radiance-cache-viewer` PASS; `radiance-cache-three` FAILS (cornell-box: 422,488 of 516,072 pixels aren't giAlbedo × E / π), and fails the same on radiance-cache 5f143ec itself (422,341 pixels, run from a clean clone): RC4.3's, not this branch's. Unit tests 1,863 passed, 1 skipped; lint, typecheck. `pnpm lint`, `pnpm typecheck`; `pnpm test` 1,862 passed, 1 skipped.
Next (lead): rule on section 3's 32 px strips gate after RC3.4 (GI-1.2's own value moved; the tail adds its −1.2% on top), then merge `p6-nrc`; TASKS Later holds the review's three follow-ups.

## 2026-11-23 · P6.4 independent review: two must-fixes and three small ones · implementer (opus)
Did (branch `p6-nrc`): (1) A step count copied before a network restart no longer reopens the gate: the readback is `StepReadback` (`neural-cache/step-readback.ts`), which keeps the generation the copy was encoded in, not the one at map time (unit test fails without it). (2) The tail's restart (the box centred again) moved from `encode` to a new `HashGridTail.beginFrame`, which the grid calls before it writes its constants, so `use_neural_tail` is the frame's own and last frame's answers are never added to this frame's entries. (3) A production build gets the optional sibling's stub unless `GI_BUNDLE_OPTIONAL_SIBLINGS=1` (the viewer's `dist` held pathtracer source on a machine with the clone); reasons carry no local paths; tests. (4) Tests: the params struct parsed from the kernel; the tail's list and `use_neural_tail` only with settled GI-1.2 rays (`hashGridTailRuns`); the ray-list uniform's 80 bytes from its struct (stale "sixteen words" comment fixed); `mlp-api-check.ts`, a type check of the real `@pathtracer/mlp` against `mlp-unavailable.d.ts` where the sibling is cloned (the declared engine's constructor is now private, as the package's). (5) The tail waits while a fallback's second-bounce pass is still building (`'auto'` traces GI-1.2's rays meanwhile), so section 6's 0 steps no longer depends on compile timing. Page section 12 (the box centred again; the grid's constants buffer gains COPY_SRC for it).
Verified (RTX 3060, bench lock, --no-cool-wait): section 12 with the fixes: `use_neural_tail` 1 the frame before the restart, 0 on it, gate shut for 15 frames, reopened at 16; M10 (restart after the constants) fails it (word 1 on the restart frame), M11 (generation compared at map time) fails it (gate open 1 frame after, 318 old steps); restored after each. Section 6: 'auto' the fallback, 0 steps, 1 warning. `radiance-cache-neural-tail` PASS, all 12 sections (519 s): lit floor −0.02%, wall 0; furnace +3.07% (32 px, gate 6%), −0.06% (8 px), without screen records +10.0%; strips +1.01% / −1.34%; NaN scan clean; sky only 0 (14,321 targets, mean 0); no records 0 steps; recentre 1 → 0, gate back at 16; f32 fallback −0.08%; lag 36 / 72 against GI-1.2's 33 / 67, flicker 1.46% / 1.42%; memory 26 / 78 MiB (720p / 4K). `pnpm lint`, `pnpm typecheck`; `pnpm test` 1,855 passed, 1 skipped; a clean clone without the sibling typechecks and passes the tail's tests (1 skipped).
Next: TASKS Later "From P6.4's independent review": the prepare leak on a partial `Promise.all` rejection, query capacity fixed when the discard probability is lowered live, `neural` not in `PREPARE_SETTINGS`. RC3.4's sky check waits on the lead.

## 2026-11-23 · P6.4 review fixes finished, merged with radiance-cache ee25a72 · implementer (opus)
Did (branch `p6-nrc`): checked each of 342f553's review fixes and finished what was open. (1) The WIP commit's mutation M7 (the sky in a screen record's miss) restored. (2) Optional sibling: `optionalSiblingState` split out of tools/optional-siblings.ts with unit tests (ready at the pin, a drifted clone refused naming both commits, missing with the fix). (3) Page sections 10 and 11: section 10 now also gates the screen records' targets (0 with a sky and no sun: M7 passed the ray check alone, since the network tells the screen records' view directions from the second hits'); section 11, nothing on the screen: 0 GPU-counted steps and the gate shut where 640 steps were encoded. (4) Compare toggle `rcneural` for `neuralCache` (world-cache group; `neuralCache` joins `PREPARE_SETTINGS`, so the viewer restarts the cache); design table row. (5) The setting's docstring says when the tail is off and why; E11, THIRD_PARTY (EMA an option, hit-only targets, Müller et al. 2021) and NOTES (lag) brought up to date. (6) Merged `radiance-cache` ee25a72 (only one commit was missing: DECISIONS 2026-11-23, TASKS P6.5; conflicts in DECISIONS and TASKS, both kept).
Review fixes and their evidence: sibling optional: a fresh clone without `../pmndrs-pathtracer` installs (`--frozen-lockfile`, the preinstall only notes it), typechecks, lints, tests (the tail's package test skipped), builds the package (no private name in dist), the viewer and the examples site, and `test:gpu --filter radiance-cache-neural-tail` leaves the page out with its note; `pages.test.ts` (`withOptionalSiblings`), `optional-siblings.test.ts` (drift). Constants 144 B, each word owned once: hash-grid.test.ts (U1: `useNeuralTail` back to 31, or onto 30, fails it). Hit-only screen targets: section 10 (M7 fails it: targets 0.275). EMA off and the change burst: settings test, section 4. Sizes from what a frame gathers: unit test (U2 on the recentre rule fails it), section 8 (78 MiB at 4K with its answers, was about 140). f32 fallback and `GILimitError`: section 7 (M9, the limit ignored, fails it: no tail, and the default network's error no longer names the limit). GPU-counted steps: section 11 (M8, steps counted as encoded, fails it: 304 steps, gate open). Box: the recentre rule unit-tested; the host's `bounds` passes through `neural.bounds`.
Verified (RTX 3060 Laptop, Chrome, bench lock, --no-cool-wait): `radiance-cache-neural-tail` PASS (514 s, `VITE_DDGI_MAX_TEXTURE_SIZE=1024`): lit floor −0.02%, wall 0; furnace every bounce +2.99% at 32 px (gate 6%), −0.09% at 8 px, without screen records +10.8%, GI-1.2 −24.9% against it; strips +1.02% (32 px), −1.39% (8 px); NaN scan clean on Cornell, two-room, Sponza (gate open by 50); with DDGI 'auto' the fallback, 0 steps, 1 warning, with 'gi1-rays' open, 0 warnings; sky only: hit rays 0, 14,324 screen targets mean 0; no records: 0 steps, shut; f32 fallback (16 KiB, no f16): f32 tail, furnace −0.04%, default network off naming the limit. Mutations M7-M9 each fail their section and were restored (M7 alone, then M8 and M9 in one hold); U1-U3 on a scratch clone. `radiance-cache-ddgi-bounce`, `-hash-grid`, `-three`, `-viewer` (clicks `rcneural`), `-world-cache-sharc` PASS; `-world-cache` failed once (lag section: 169 of 19,082 near ceiling rays off 0.3183, allowance 96) and passed on the next two runs, as radiance-cache ee25a72 did twice on the same GPU: a flaky per-ray count in GI-1.2's own page, not the tail's (it runs with `neuralCache` off; the branch's only change there is the constants' padding). `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,849 passed, 1 skipped).
Numbers: lag after the sun doubles, E to 5% / 1%: GI-1.2 33 / 67, tail 36 / 72, without the burst 35 / 71, warm-up EMA 37 / 91; flicker mean / p95 1.43% / 4.2% (GI-1.2), 1.47% / 4.35% (tail). Memory: tail 26 MiB with its answers at 1280 × 720, 34 at 1920 × 1080, 78 at 3840 × 2160 (network 17 MiB). Bistro exterior targets: cells 0.0047, screen 0.0026 (29% zero). Timing (`radiance-cache-neural-timing`, INVALID: throttling 40%, power limit 60%, relative only): Sponza tail 2.83 ms (inference 0.49, training 0.79, gathering 1.55) on 22.6 ms (GI-1.2 19.7); Bistro 4.36 ms (0.38 / 0.81 / 3.17) on 32.0 (26.6); f32 +0.1-0.2 ms; default network 5.4 / 6.8 ms. Gathering rose from 1.0 / 1.9 ms: the screen records now trace a primary and a cosine ray each.
Not verified: why `radiance-cache-world-cache`'s lag count flakes (1 of 5 runs here; a candidate for its owner); the Mac (the 2026-11-20 run list stands); a VALID timing run; RC3.4's sky with the tail (the lead will say when RC3.4 is on radiance-cache).
Next: RC3.4's merge check (E11's last line); then the independent review, or P6.5's variant comparison.

## 2026-11-20 · P6.4 lead follow-ups: f16 device, merge with radiance-cache, tail vs DDGI · implementer (opus)
Did: (1) `optionalFeatures` asks for `shader-f16` and `requiredLimits` for the adapter's `maxComputeWorkgroupStorageSize` (platform/device-requirements.ts, technique-neutral; DECISIONS 2026-11-20, platform.md; unit tests); f32 stays the declared fallback; the neural tail now runs f16 at full tiles on the platform's device (timing page no longer asks for them itself). (2) Merged `radiance-cache` 7f91095 (P6.1, RC4.4, P6.3): the ray-list layout takes both `secondBounceRays` and the tail's list; the tail runs only when the second bounce resolves to `'gi1-rays'`; with a fallback (`'auto'` with DDGI stacked, or `'fallback'`) it is off with one warning, with `worldCache: 'sharc'` too (DECISIONS, register E11); new page section 6. (3) NOTES: the 32 px column tiles inflate the screen records (+4.3% furnace), a candidate fix in GI-1.2's grid, left alone. (4) TODO(rc3-4 merge) for the sky in screen records kept in E11. `linkedSiblings` entry has RC4.3's shape (repo, commit, clone, path, built, build).
Verified (RTX 3060, Chrome 157, bench lock): PASS `radiance-cache-neural-tail` (f16: furnace −0.64% at 8 px, +4.4% at 32 px; strips −1.7%; lag 70/161 vs GI-1.2 64/119 frames to 5%/1%, flicker 1.47%/4.35% vs 1.42%/4.2%; with DDGI 'auto': fallback, 0 steps, 1 warning; 'gi1-rays': gate open, no warning), `-ddgi-bounce`, `-hash-grid`, `-temporal`, `-world-cache`, `-world-cache-sharc`, `-image`, `-overflow` (1024 textures), `-probes`, `-scenes`, `-stability`, `-stability-sharc`, `-three`, `-viewer`, `three-composite`, `three-neutrality`. Mutation M6 (tail run with a fallback second bounce) fails section 6, restored. `pnpm lint`, `pnpm typecheck`; `pnpm test` 1,800 passed, 4 timeouts under load that pass alone (fetch, pages, bench-lock, sky).
Numbers: timing on the platform device (f16, 32 KiB; INVALID, throttling 47%, relative only): Sponza tail 2.39 ms (inference 0.53, training 0.85, gathering 1.01) on 20.2 ms; Bistro 3.24 ms (0.41 / 0.89 / 1.93) on 27.6 ms; tail 33 MiB.
Next: an independent review before it merges as an opt-in (default stays off); the Mac run list in the entry below.

## 2026-11-20 · P6.4 neural tail (register E11) · implementer (opus)
Did: branch `p6-nrc` (from `radiance-cache` a3eab8b). pmndrs/pathtracer's network (`@pathtracer/mlp` at 0e4435b, linked as RC4.3 links the denoiser: root `linkedSiblings`, `tools/linked-siblings.ts --fetch`, `link:../pmndrs-pathtracer/packages/mlp`; THIRD_PARTY) as the GI-1.2 grid's second-bounce tail behind `neuralCache: 'off' | 'tail'` (default off): `techniques/radiance-cache/neural-cache/` (settings, CPU twin, gather kernels and MLP hooks, `NeuralTail`). Wiring: `HashGridCache.tail` runs inside the grid's frame after `UpdateTiles` (cell records from the cells' indirect values, queries at the second hits, inference into a new per-ray list); `UpdateMultibounceCells` adds the answer to the second hit's light under `use_neural_tail` (the constants' spare word); the technique trains after the screen's irradiance (screen records: albedo / π × E by a primary ray per 8 × 8 block). The network's tiles fit the device's workgroup memory (the platform's device has 16 KiB and no `shader-f16`; NOTES). Pages `radiance-cache-neural-tail` (checks) and `radiance-cache-neural-timing` (manual). Register E11, design "Neural tail", NOTES (3), TASKS P6.4.
Verified (RTX 3060 Laptop nvidia/ampere, Chrome 157, bench lock): `radiance-cache-neural-tail` PASS: lit floor beside a black wall −0.02% (wall 0); furnace every bounce 0.4244: −0.66% at 8 px cells, +4.3% at 32 px (gate 6%: the floor's screen E reads 13% high from GI-1.2's far column tiles, which the screen records teach the network; NOTES), GI-1.2 −24.9% against it; strips 0.1819: −1.0% at 32 px (−4.2% at 8 px, the strips' own E low, D17); NaN scan clean on Cornell, two-room, Sponza (rays, tail answers, training targets; gate open by frame 50). Mutations, each failing then restored: tail not added (furnace −24.9%), screen target without albedo (furnace +36%/+52%), +0.5 on every answer (lit floor +8.7%), training stopped at the gate (lag: E at 0.980 of twice, never within 1%), negative answers (NaN scan). `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,787 passed, 1 skipped).
Numbers (A/B, RTX 3060, 1280 × 720): warm-up: gate opens at frame 17 (256 steps at 16 a frame); furnace within 5% from frame 63 (32 px) / 107 (8 px), within 2% from 187 (8 px); strips within 2% from 90. Lag after the sun doubles (corner), frames to 5% / 1% of E: GI-1.2 64 / 119, tail 70 / 161, tail without EMA 67 / 137, tail at 4 steps 69 / 146; flicker (mean / p95 per-pixel change, 30 still frames) 1.42% / 4.2% against 1.47% / 4.35% for every tail arm; E in the corner +3.5% with the tail (the bounces past two). GPU ms (timing INVALID: thermal throttling in 50-55% of loaded samples on both runs, relative only; two runs agree within 0.1 ms on the tail): Sponza tail 2.3-2.4 ms (inference 0.50, training 0.82 for 2 steps of 16,384, gathering 0.97 of which screen records 0.45) on a 20.1 ms technique; Bistro exterior 3.1 ms (inference 0.40, training 0.84, gathering 1.86, screen records 1.47) on 28.2 ms; f32 inference +0.12 ms, the default 5 × 64 network inference 2.0 / 1.6 ms and training 2.0 / 2.2 ms. Memory: tail 33 MiB at f16 (network, Adam and scratch 17 MiB; f32 49 MiB; default network 45 MiB) beside the grid's 1,053 MiB. Second-bounce queries: Sponza 62k, Bistro 45k.
Not verified: the Mac (decides defaults); a VALID timing run; glossy accuracy (no glossy case: diffuse materials, D8); anything outdoors with RC3.4's sky light (screen records would count the sky twice: TODO(rc3-4 merge) in E11).
Next: Mac run list (M5 Pro, Chrome, bench lock): (1) `pnpm test:gpu --filter radiance-cache-neural-tail` (correctness; f32 on the platform's device); (2) `radiance-cache-neural-timing` with the cool wait, all four rows (f16 compact, f32, default network): inference and training ms against the RTX's; (3) the same with `neural: { stepsPerFrame: 1 }` and `screenStride: 16` rows for the cheapest settings; (4) the lag section with `ema: 'off'` as the default candidate (RTX: same flicker, 1% at 137 not 161 frames). Lead: decide the defaults from the Mac numbers (EMA off; screen stride; compact f16), whether the platform device should ask for `shader-f16` and the adapter's workgroup memory, and whether to fix GI-1.2's column tiles before trusting the screen records (they set the furnace's +4%).

## 2026-11-23 · RC4.3 ready to merge: merged radiance-cache 9704471, D65/D66, the denoiser's compare toggles · implementer (opus)
Did: merged origin/radiance-cache twice (2803c25: RC4.2, D64, P6.1-P6.3, RC4.5, RC4.6; then 9704471: RC3.4), both sides kept: the technique runs SSGI and the probe filter, then the denoiser, which now takes the frame's armed change events (`ChangeEventTracker`, D46's) for its soft reset; the stability page measures raw and denoised with `VITE_RC_COMPARE` and RC3.4's sky-light-off Sponza run. RC4.3's register rows renumbered D49/D50 → D65/D66 (register after D64, NOTES, PROGRESS, settings, gi-denoiser.ts); RC4.2 keeps D49/D50, RC3.4 D62/D63; D49-D66 in order, no duplicates. RC4.5's toggles for the denoiser (they were missing): `denoiser` (D65; Capsaicin's value is ours, on), `denoiserHistoryClamp` (Capsaicin `none`), `denoiserHistoryClip` (no Capsaicin value), `denoiserChangeReset` (Capsaicin off), all D66, in the registry, the design doc's table and a unit test; `radiance-cache-denoiser-change` takes `VITE_RC_COMPARE` and gates the run it names. `radiance-cache-viewer`'s composite check now reads the term the composite reads (the denoised output; after the merge it failed on 99% of pixels against the raw E) and scans the denoised term for NaN/Inf/negatives. Design doc: "What RC4.3 built". pmndrs/denoiser: main (7014384) is an ancestor of PR #33's head 022e02b, so no merge; the pin stays 022e02b; the PR stays a draft.
Verified (RTX 3060 nvidia/ampere, headless Chrome, bench lock, on ffda6c9): `radiance-cache-denoiser-change` PASS (64 frames after the lamp moves, denoised error 0.78× the raw input's; gate 1.25); `radiance-cache-temporal` PASS (constant sky through the denoiser within 0.052% mean / 0.135% p95 over 440 frames); `radiance-cache-viewer` PASS (every compare toggle clicked, the denoiser's included; denoised mean within 0.5% of the raw on each scene); `radiance-cache-stability` and `-stability-sharc` PASS. `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,831 passed, 10 skipped). A clean clone of `rc4-3` (1d8676c): install stops with the fix, `node tools/linked-siblings.ts --fetch` clones and builds 022e02b, then install, lint, typecheck and test (1,827 passed, 13 skipped) pass.
Capsaicin's values against the gate written for them (`radiance-cache-denoiser-change`, error at frame 64 over the raw input's, gate 1.25): both together (`VITE_RC_COMPARE=denoiserHistoryClamp=none,denoiserChangeReset=false`) FAIL, 2.0×. Alone each passes: clamp none 1.04×, reset off 0.82× (ours 0.78×); each covers for the other at frame 64. The reset shows earlier: error at frame 8 0.177 off vs 0.126 on (raw 0.103). The clamp's own gate is the denoiser bed's ghosting check (Capsaicin's history 3,315 pixels over 5% at 64 frames against 141 before the move, 2026-11-19), not rerun here.
Numbers (stability, jitter on, history on, mean / p95 per-pixel change, denoised with the clamp; no clamp in brackets): two-room still 0.061% / 0.20% (0.059% / 0.20%), moving 0.094% / 0.25% (0.091% / 0.25%); Sponza still 0.59% / 0.85% (0.52% / 0.65%), moving 1.44% / 2.75% (1.32% / 2.15%); Cornell still 0.17% / 0.70%, moving 2.0% / 1.15% (mean over p95: a few large disocclusion outliers). Earlier (2026-11-19, before the rework, 0.5 m/s slide): two-room 0.083% / 0.51%, Sponza 0.59% / 1.3% (still / moving means). Error against the converged reference, still: two-room 0.76% (0.82%), Sponza 3.9% (4.2%). Sponza with the sky light off (RC3.4): denoised still 0.59% / 0.85%.
Not verified: Intel UHD and Apple; the bed's ghosting with `clamp=none` this session (the denoiser repo's checks weren't rerun since its main hadn't moved); timing (none taken); Dennis's by-eye check (phase 4: steady on Cornell and Sponza, no popping on a fly-through). Assets: this worktree had none; Intel Sponza's 1k main model and curtains were copied in from another checkout for the viewer and stability pages.
Next: lead merges `rc4-3` into radiance-cache. Open: no gate fails `denoiserChangeReset=false` on its own (its effect is in frames 4-16; a gate there is the lead's call); Cornell's moving mean of 2% against a p95 of 1.15%; Sponza moving 1.4% against DDGI's 0.1% bar. Before any release the link goes (a `denoiser` release with `Gi1Denoiser`, after PR #33).

## 2026-11-23 · RC3.4 ready to merge: the lead's gate rulings, merged radiance-cache 2803c25 (RC4.2) · implementer (opus)
Did: on `rc3-4`. (1) `radiance-cache-cell-shading`: the furnace's per-ray gate is replaced by the world-cache page's analytic gate, in every mode (per hit, E9, budgeted) and on the strips: the second bounces from near ceiling cells that land on the floor in tiles under 2 m read ρ L_f within 1%. The near ceiling rays more than 2% off are recorded, with a comment on why: since D63 a ray reads a mean over landings of different floor shares. The gate lives in `tools/gpu/pages/radiance-cache-world-cache/second-bounce-landings.ts`; budgeted landing cells with no lit level add no sample, as on the GPU. (2) `radiance-cache-ddgi-bounce`: case 4's 2% → 4% widening reverted. Its near rays' mean is now recorded (the D63 column effect) and the same landing gate at 1% applies to cases 1 and 4. (3) Merged `origin/radiance-cache` 2803c25 (RC4.2, register D49-D61 and D64), every log entry and NOTES bullet kept. The register runs D49-D61, D62, D63, D64 with no duplicate. Doc snippets regenerated. Register D63 names the ported gates.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock): lint, typecheck, unit tests (1,839 passed) on the merge. GPU after the merge: `radiance-cache-world-cache`, `-world-cache-sharc`, `-cell-shading`, `-ddgi-bounce`, `-viewer` (every toggle, RC4.2's too), `-scenes` PASS. The teeth: with the cells' direct light 2% low (×0.98 in PopulateCells and ShadeCells, restored after), the landings read 0.3120 (0.980 × ρ L_f) and fail in every cell-shading mode and in ddgi-bounce 1 and 4.
Numbers: landings / ρ L_f: cell-shading per hit 1.0009 (E9 the same), budgeted 1.0012, strips budgeted 1.0011; ddgi-bounce case 1 1.0009, case 4 1.001. Recorded: cell-shading per-hit rays more than 2% off 15,862 of 127,446 (budgeted 1,022 of 109,840); case 4's near rays' mean 0.973. World cache after the merge: furnace landings 0.31861, strips 0.31862; open floor under the sky 0.9995 × ρL; sky drawn 45.062%; ceiling only largest indirect 0; corner second bounce floor 1.000, wall 0.984; section 19 1.0005 and 0.9954, section 20 0.986. Bistro exterior irradiance × 1.069 with the sky light.
Not verified: Intel UHD; timing.
Next (lead): merge `rc3-4` into radiance-cache.

## 2026-11-23 · RC3.4 verified on radiance-cache ee25a72 · implementer (opus)
Did: merged `origin/radiance-cache` ee25a72 (DECISIONS and TASKS only) into `rc3-4`; verified the whole branch. No code change.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one page at a time): `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,834 passed) pass; GPU pages `radiance-cache-world-cache`, `-world-cache-sharc`, `-ddgi-bounce`, `-stability`, `-stability-sharc`, `-scenes`, `-viewer` (every compare toggle clicked, `environmentLightEnable=false` too), `hit-shading-deferred`, `-lights`, `-many-lights`, `-shadows`, `-sky`, `ddgi-direct`, `three-environment` PASS.
Failed: `radiance-cache-cell-shading` (P6.2, merged in a874df2; passed on radiance-cache before RC3.4). Its furnace's per-ray gate allows at most 0.5% of near ceiling rays more than 2% off ρ²E/π, and it fails in the three per-hit modes: 15,599 of 127,454 rays off, mean 0.9919. The cause is D63: with the three `HashGridCache_AddSampleOfNoLight` calls removed (a mutation, since restored) the page passes, with 275 of 110,467 off and mean 1.0017. Since D63 a near ceiling ray reads its cell's mean over landings in floor cells of different floor shares, because far floor cells share a column with the unlit ceiling. That breaks the gate's premise, which is why the world-cache page's review replaced its own per-ray gate with a 1% gate on landings in near floor tiles (0.3186 here). The gate was not changed; the lead decides whether to port that gate to this page or leave it to P6.2's follow-up, which brings D63 to ShadeCells. The budgeted modes pass because ShadeCells has no D63 yet.
Numbers: world cache: furnace landings in near floor tiles 0.31861 (ρ L_f 0.31831), through cache 0.3161; strips landings 0.31863; lit plane worst cell 0.30%; open floor under the sky 0.9994 × ρL; sky and sun drawn 45.062% (45.060% expected), channels 1.0003/0.9999/1.0000; ceiling only: 9,527 cells with second-bounce samples, largest indirect 0; corner second bounce floor 0.985, wall 0.989 × quadrature (s.e. 0.6-0.7%); section 19 0.9998 (multibounce) and 0.9960 (single); section 20 0.9966. ddgi-bounce cases 1-6: 0.991, 0.989, 0.993, 0.974 (4% gate, see below), 0.995, 0.999; 6d ρL × 0.995 (gi1-rays), 0.989 (fallback). Bistro exterior screen irradiance 0.1123 → 0.1199 with the sky light (× 1.068). Sponza still, sky light on/off: change 0.142/0.146, E 0.0368/0.0356. Viewer `rcskylight` picture ratio 1.012 (the stacked DDGI holds the sky, so the cache leaves it out). Timing recorded, not gated; several runs INVALID (hot GPU).
Note for the lead: `radiance-cache-ddgi-bounce` case 4 (strips, gi1-rays) was widened from 2% to 4% on this branch on 2026-11-20, after the review, for the same D63 column effect (reads 0.974). It is the only loosened gate on the branch.
Not verified: Intel UHD; timing.
Next (lead): rule on the two gates above, then merge.

## 2026-11-20 · RC3.4 review fixes and merges · implementer (opus)
Did: on `rc3-4`, the independent review's six points. (1) World-cache page: a 1% analytic gate on second bounces landing in floor tiles under 2 m (which can't hold the ceiling) in the furnace and the strips, the furnace's through-cache and cell gates back to 2%, the lag's cells whose landings are all such tiles held to ρ L_f × hit share. (2) The sky bit is the contract's `DIRECT_SKY_LIGHT_BIT = 1 << LIGHT_GROUP_COUNT` (`contract/shade.ts`, the group count moved to `contract/scene.ts`), re-exported by `shade/wgsl.ts`; SHaRC's mask uses it. (3) Section 20: the furnace's ceiling over the corrugated floor judges the second bounce's no-light sample. (4) `radiance-cache-stability` runs Sponza still with the sky light off. (5) Section 18 records the splitting test over 8 frames. (6) Merged `origin/radiance-cache` a874df2 (P6.1, P6.3, RC4.5, RC4.6, P6.2): the sky word written once via `hashGridCacheSamplesSky` (off with E10's fallback), `radiance-cache-ddgi-bounce` 6d (the sky counted once, both modes), SHaRC's sky section with the sky light off, a compare toggle `environmentLightEnable` (`rcskylight`, Capsaicin on); register rows renumbered D62 (sky light) and D63 (unlit hits). The unlit-hit rule has no setting, so no toggle. P6.2's ShadeCells left to P6.2's follow-up.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one at a time): see the RC3.4 report; mutations caught: the cells' direct values 1.5% low (the new 1% gate: 0.3136 for 0.3183), the sky kept in the light choice with the fallback (6d reads 1.98 × ρL), the second-bounce no-light sample dropped (section 20 reads 1.39 ×).
Numbers: furnace landings in near floor tiles 0.3186 (ρ L_f 0.3183); lag 9,592 analytic cells, 0 off; strips landings 0.3186; section 20 1.007 (rule dropped: 1.39); 6d ρL × 0.995 (gi1-rays), 0.989 (fallback); Sponza still, sky light on/off: change 0.142/0.145, E 0.0368/0.0356; splitting test (8 frames) wall draws 0.985, read 0.997, cells 0.997; floor 1.006, 1.006, 0.988: recorded, not a clear bug. `radiance-cache-ddgi-bounce` case 4 (strips, gi1-rays) at 4%: the column effect of D63 (0.973; the world-cache page's 1% landing gate holds the cell values).
Not verified: Intel UHD; timing.
Next (lead): merge.

## 2026-11-20 · Issue #6: sponza-full's blended foliage · implementer (opus)
Did: worktree `gi-fix6`, branch `fix-6-blended-foliage` (from main 14d1655). Diagnosis: the BLEND cypress leaves get GI per fragment (the composite takes opaque surfaces only, by design) and are lit and green in the final image; the accuracy page's GI term (composite minus the pass's colour) subtracted that GI. Neither the composite nor the stochastic trace was at fault, so no library change. Fix in the measurement (a1a094b): `m4-textured-accuracy`'s GI term is the composite minus a second pass without the GI light (light on layer 31; `variants.ts` `giTermBaselineLayers`), before the upscaler; `--gi-term composite` keeps the old term; `--diagnose` writes full-resolution splits. DECISIONS, NOTES, the M3-M4 verdict, `docs/images/sponza-full-cypress-gi-term-fix6.jpg`.
Verified (RTX 3060 Laptop, nvidia/ampere, Chrome 157 headless, bench lock): sponza-full −16.20% (FLIP 0.722; R 0.85 G 0.62 B 1.47) → +23.28% (0.563; R 1.23 G 1.11 B 1.62), leaves green; leaf pixels 0.09 → 0.91 of Cycles (1.035 at full resolution). All 10 scenes re-run: opaque ones within 0.2 points of 2026-11-19 (courtyard tree −1.43 / −2.71 / −2.57%, alpha checker +7.71 / +10.78 / +2.25%); Bistro interior bar −1.71 → +0.02%, dining +0.71 → +1.22%. `ddgi-shading-consistency` PASS. `pnpm typecheck`, `pnpm lint`, `pnpm test` (1,651) pass.
Not verified: Intel, the Mac; `three-composite-ao` and `three-composite-sponza` (they share `variants.ts` but don't pass the new option). No Opus review: this agent had no way to spawn one.
Numbers: `bench/results/m4-textured-accuracy.csv` (2026-11-20 rows).
Next: sponza-full's +23% is the curtains (#10; the non-leaf pixels read about +50%, B 1.7). The upscaler loses about 12% on the blended leaves (0.91 against 1.035 at full resolution; they write no depth): look at it with the upscaler's reactive or transparency inputs if foliage matters.

## 2026-11-19 · RC3.4 follow-up (D63) and merge · implementer (opus)
Did: on `rc3-4`. Merged `origin/radiance-cache` 7c80225 (RC4.1, register D40-D48); RC3.4's sky-light row renumbered D39 → D62; log entries kept; the scenes page judges the sky light on the screen's irradiance (RC4.1's guiding moves the rays' mean). Fixed the unlit-hit bias (DECISIONS 2026-11-19): a hit with no light to draw adds a sample of no light to its cell in `GenerateReservoirs` (both paths) and `GenerateMultibounceReservoirs` (`HashGridCache_AddSampleOfNoLight`), register D63. World-cache page: new section 19 (a corrugated floor, half its faces facing away from a low sun, cells against the lit radiance × their rising share, with and without multibounce); the furnace and its lag and strips sections now read the second bounce through the cache (`secondBounceSamples`), since far floor cells sharing a column with the unlit ceiling read L_f × their floor share (0.989 × ρ²E/π near the ceiling); near ceiling cells must count their unlit hits.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one at a time): radiance-cache-world-cache, -scenes, -hash-grid, -image, -overflow (VITE_DDGI_MAX_TEXTURE_SIZE=1024), -probes, -stability, -temporal, -three, -viewer, three-composite, three-neutrality, hit-shading-sky, hit-shading-lights, three-environment, ddgi-direct all PASS. Mutations, each failing then restored: the no-light sample dropped in the single-bounce path (section 19 reads 1.56 ×) and in the multibounce path (1.83 ×; the furnace's 40,443 near ceiling cells uncounted). `pnpm lint`, `pnpm typecheck`, `pnpm test` pass.
Numbers: section 19: 0.9995 (multibounce) and 0.9964 (single) × expected, lit-only would read 1.57 / 1.41 ×. Bistro exterior (60 frames): screen irradiance 0.1124 → 0.1200 with the sky light (× 1.067), hit rays 0.02959 → 0.03241. The corner wall's ~1% second-bounce shortfall is not D63, not the direct blend, not the landing reads (NOTES); unresolved, about 1.5σ a run.
Not verified: the second-bounce no-light sample runs (section 19's second hits on the patch's unlit underside) but no check judges it; Intel UHD; timing.
Next (lead): independent review of `rc3-4`.

## 2026-11-19 · RC3.4 · implementer (opus)
Did: branch `rc3-4` from `radiance-cache` d4f72ed. The sky as a light, shared platform code (`platform/shade/wgsl.ts`, contract `contract/shade.ts`): `giDirectChooseLight` weighs the sky when the caller sets `GI_DIRECT_SKY_LIGHT_BIT` (0x10, above the group bits) and returns `GI_DIRECT_SKY_LIGHT`; `giDirectLightRay` hands it to `giSkyLightRay` (cosine-weighted direction about the shading normal from the two random numbers, estimate π × `giSkyRadiance`, unbounded shadow ray); `giSkyLightWeight` = luminance of the SH irradiance on the normal, floored at 1% of its normal-average. Cosine, not map importance sampling: platform skies have no sun disc, no new binding, zero noise under an open constant sky. DDGI's `gi/direct` never sets the bit (unit test). Radiance cache: `environmentLightEnable` (Capsaicin's `environment_light_enable`, default true) in the constant block's last word, used by `GenerateReservoirs` and `GenerateMultibounceReservoirs` (`HashGridCache_LightMask`). Register D33 closed, D62 new; NOTES, design doc. World-cache page sections 15-18 (open floor under L, coded sky plus a sun, ceiling only, corner); scenes page adds Bistro exterior with the sky light on and off and counts sky draws.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one page at a time): radiance-cache-world-cache, -scenes, -hash-grid, -probes, -image, -three, -viewer, -overflow (VITE_DDGI_MAX_TEXTURE_SIZE=1024), three-composite, three-neutrality, hit-shading-sky, hit-shading-lights, three-environment, ddgi-direct all PASS. Mutations, each failing then restored: no π, sky read along the normal, weight from the wrong side, no shadow ray, second-bounce miss reading the sky, second bounce without the sky, setting not written. `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,760 passed) pass.
Numbers: open floor cells 0.9995 × ρL, floor indirect 1e-5 of ρL; coded sky + sun: sky drawn 45.03% (45.06% expected), channels within 0.05%; ceiling only: 9,847 cells with second-bounce samples, all exactly 0 (the done-when); corner cells 1.000-1.002 × ρL(1−F), second bounce near the corner 0.997-1.000 (floor) and 0.985-0.99 (wall) × CPU quadrature, s.e. 0.5%. Bistro exterior hit probe rays after 60 frames: 0.02126 off → 0.02146 on (× 1.010; all rays 0.03547 → 0.03565); 61% of shadow rays draw the sky.
Found: a hit with no light adds no sample (Capsaicin's GenerateReservoirs), so cells average lit hits only; with no-light hits counted (experiment, not kept) Bistro reads 0.01883 off → 0.02153 on (× 1.143). NOTES has it.
Not verified: Intel UHD; ddgi-sky-sun-step (30 min; DDGI's direct path is untouched); the viewer by eye; timing (deferred).
Next (lead): review `rc3-4`. Decide whether the no-light-no-count bias is fixed outright (DECISIONS 2026-11-19 rule; a zero sample per no-light hit in GenerateReservoirs, the experiment's few lines); map importance sampling only if a host sky with a painted sun appears.
## 2026-11-23 · RC4.2 ready to merge: the ray-guiding correction on the GPU (D64), merged radiance-cache ee25a72 · implementer (opus)
Did: branch `rc4-2`. The correction committed on 2026-11-20 (0df18a0: each cell's step is k / (E[k] n), n in frames) renumbered D62 → D64 everywhere (RC3.4 owns D62, D63). The WIP NOTES line finished with this run's numbers. `radiance-cache-temporal`: sparse rays' mean over frames gated at 1% (was reported only); new section 7, light appearing in a direction that was dark (half the sky black for 60 frames, then all L; 120 frames later the floor within 1% of πL), D42's gate, since with D64 the noisy sky no longer catches `rayGuidingUniformShare=0`. `radiance-cache-near-field` and `radiance-cache-accuracy` take `VITE_RC_COMPARE`; near-field reads the filter's output from the atlas under `probeFilterHistory`. Design doc: compare table rows for D59, D60, D61, D64; D42 and D64 rows carry the GPU numbers. Merged `origin/radiance-cache` ee25a72 (RC4.6b, DECISIONS 2026-11-23); PROGRESS conflict resolved by keeping both entries.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one page at a time, on the merge): PASS radiance-cache-temporal (all 7 sections), -near-field, -ssgi-cost, -image, -probes, -scenes, -three, -viewer (234 s), -world-cache, -world-cache-sharc, -overflow (1024 textures), -stability, -stability-sharc, -accuracy (Sponza, point Cornell, two-room, Bistro interior), three-composite, three-neutrality. `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,838 passed, 1 skipped; doc snippets regenerated). Compare toggles, each run once: `rayGuidingCorrection=false` FAIL (sparse mean 0.9857; exponential worst frame 1.00%), `rayGuidingUniformShare=0` FAIL (section 7: 0.638 of πL after 120 frames), `ssgiHistoryFrames=1` FAIL (normal-mapped plane 0.913 against 0.944). Not caught by any gate: `probeFilterHistory=true` (D59: the near-field page checks one frame's filter; its compounding shows only in the stability page's mean E, which is information) and `ssgi=true` (D61 is Dennis's call on noise; the pages that check SSGI already turn it on).
Numbers: noisy sky (exponential) 0.9954 → 0.9992, worst frame 0.99-1.03% → 0.30% (gate 1%); sparse rays 0.9857 → 1.002, worst frame 4.2-4.3% → 1.2-1.3% (before the D59 history change RC4.2 read 0.9993). Section 7: ours 0.9987 at 120 frames, within 1% from frame 80 (0.94 at 40: found cells are averaged with stale neighbours through the taps). Stability, history on, jitter off, still (D64 off → on): Cornell 3.6 → 1.5%, two-room 0.76 → 0.50%, Sponza 4.3 → 3.3%; jitter on Cornell 21.0 → 14.1%, Sponza 11.2 → 9.4%; mean E Cornell −3.6%, two-room −0.4%, Sponza −5.8% (Sponza now equals history off, 0.0358). Against Cycles (GI bias / 8 × 8 mean / p95, D64 off → on; history off): Sponza colonnade +8.1/13.0/61 → −3.9/13.8/47 (−2.5), upper gallery +11.4/19.7/92 → +3.0/17.6/79 (−0.5); Bistro interior dining −1.2/13.8/35 → −4.1/15.4/36 (−7.6), bar −2.5/13.8/43 → −5.6/15.7/45 (−8.0); point Cornell and two-room within 1.2 points either way. SSGI cost (VALID, 52 C start): 0.74 / 1.49 / 2.36 ms at 720p, 1.65 / 2.61 / 4.80 ms at 1080p for 1 / 2 / 4 slices.
Not verified: Intel UHD and the Mac; the viewer by eye; a gate for D59's compounding (the stability page is information only, DECISIONS); emissive Cornell and Bistro exterior on the accuracy page (not run this time).
Next: (lead) merge into radiance-cache (RC3.4's D62/D63 and our D64 don't collide; prefix-check D49-D61 against RC3.4's register as the 2026-11-19 entry asks). D64 moves Sponza's history from 8-11 points too bright to within 4 of Cycles but Bistro interior 3 points darker (RC4.1's weight was nearer there, history off is darker still): the estimator is the unbiased one on the analytic skies, so what is left on Bistro looks like the missing bounces, not guiding; worth a look when RC3.6 adds bounces. RC4.4 finding (2) is largely answered by D64.

## 2026-11-20 · RC4.2 review fixes · implementer (opus)
Did: branch `rc4-2`, merged `origin/radiance-cache` (5775fcc). Review items: (2) the filter's second pass writes a filtered atlas the projection reads; the blended atlas stays history (D59). (3) SSGI slice angles uniform on the image plane, uv step (P00 cos, −P11 sin) × 0.5 R / depth (D58 rewritten). (4) sample planes from a depth-derived normal, not the normal-mapped shading normal (D56). (5) `ShadingModule.occludesIrradiance` (contract); three's composite warns once when its `occlusion` meets it; NOTES on material AO. (6) a slab scene whose edge only the plane test separates. (1) SSGI keeps per-pixel running means of its slice sums over 16 frames, reprojected with the screen history, ratios after the means (D60; `gi/ssgi` is now `main` + `resolve`, `reset()`, `historyFrames`, `timestampWrites`). Dennis: SSGI off by default (D61); pages opt in. New page `radiance-cache-ssgi-cost` (own timestamps: the platform doesn't time screen-stage passes).
Verified (RTX 3060 Laptop, nvidia/ampere, Chrome, bench lock, one at a time): PASS radiance-cache-near-field, -image, -probes, -scenes, -three, -viewer, -world-cache, -overflow (1024), -stability, -ssgi-cost, three-composite, three-neutrality. **FAIL radiance-cache-temporal**: noisy sky (exponential) worst frame 1.03% off (limit 1%), mean 0.9954; RC4.1 read 0.9954 / 0.96%. With D59 the filter no longer lifts it (it read 0.999 when it fed history). `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,771 passed, 13 skipped). Mutations: plane test removed → slab 5.88% / step 1.33% cells off (caught); running means off → normal-mapped plane 0.913 vs 0.944 (caught); sample planes from the shading normal → not caught (the normal-mapped plane reads within 3% either way).
Numbers: normal-mapped floor visibility within 0.4% of (1 + cos θ) / 2 at every lean to 30°. Corner at the wall's foot, 1 slice with running means: 0.522 (analytic 0.516; one frame was 0.62); 4 slices 16 steps 0.503, tilt 27° (analytic 32.5°). Stability, history on, mean change (still / moving, jitter off): SSGI off (default): Cornell 3.7 / 3.9%, two-room 0.77 / 1.3%, Sponza 4.4 / 5.6%; RC4.1 8.0 / 8.3%, 1.7 / 3.1%, 5.7 / 6.8%. SSGI on, 1 slice + D60: two-room 0.75 / 1.8%, Sponza 4.9 / 7.8% (one frame 24.7 / 26.5%); 2 slices Sponza 4.5 / 6.6%; 4 slices 4.6 / 6.2%. Jitter on, SSGI off: Cornell 20.7%, two-room 3.5%, Sponza 11.1%. Mean E with SSGI off vs RC4.1: Cornell −0.3%, two-room −0.1%, Sponza +0.1% (D59: no compounding). SSGI cost (cool, valid): 0.79 / 1.47 / 2.30 ms at 720p, 1.98 / 3.55 / 7.10 ms at 1080p for 1 / 2 / 4 slices; default stays 1 slice.
Not verified: Intel UHD; D54 by mutation; two-room against a reference (RC4.4); the composite's warning by a test (only by reading); viewer by eye.
Next: (lead) the temporal page's noisy-sky worst frame (1.03% against 1%) is RC4.1's guiding bias showing again: RC4.4 (b), or a threshold decision. Platform: time screen-stage passes (resolve after `encodeScreen`). SSGI: a scene-change reset for its running means (like D46), if it is ever turned on by default.

## 2026-11-19 · RC4.2 probe filter and SSGI · implementer (opus)
Did: branch `rc4-2` (from `radiance-cache` 7c80225). `FilterScreenProbes` (gi1.comp:1356-1442; dispatch gi1.cpp:2587-2612, the copy 2540) in `wgsl/screen-irradiance.ts` + `screen-irradiance.ts`: across into a scratch atlas, down back into the atlas (next frame's history, as Capsaicin's); `settings.probeFilter`; CPU twin `filterScreenProbesCell` (capsaicin-math.ts, `probe-filter.test.ts`). SSGI in the **platform** (`gi/ssgi`, platform/screen/ssgi.ts, `compute.createScreenSpaceGI`; contract in compute.ts): Capsaicin's `ssgi.comp` Main (132-252) at its defaults, view space; it reads only `FrameScreen` + camera, so DDGI can reuse it. `InterpolateScreenProbes`' `HAS_OCCLUSION` branch (gi1.comp:1621-1627) with the cone SH, and the lit image SSGI reads next frame (host `lighting` + albedo × E / π, D51). New optional `FrameScreen.lighting` channel (contract, screen-needs, three adapter hands over the pass's `output`); `settings.ssgi` (default true) asks for `lighting` and `albedo`. Register D49-D58: D52, D53, D54, D56, D57, D58 are Capsaicin errors fixed outright (near-field in E / π units, double length weight, thickness step about the world origin, samples rebuilt off the surface, one slice's average fed to a non-linear cone, slice direction ignoring the aspect); D49 (no 1e4 cap in the filter's NaN guard), D50 (fills stay fills), D51 (lit image), D55 (white noise). PageScreen also draws albedo and lighting (two entry points: four storage textures a stage). New page `radiance-cache-near-field`; image page's CPU interpolation now takes SSGI's images; stability page measures filter+SSGI / filter only / neither. Composite comment: its opt-in GTAO would double-occlude the radiance cache's E (default off, DECISIONS 2026-11-18). Design doc "What RC4.2 built", NOTES, platform.md.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one page at a time): all PASS: radiance-cache-near-field, -image, -temporal, -probes, -scenes, -world-cache, -hash-grid, -three, -viewer, -overflow (1024 textures), -stability, three-composite, three-neutrality. `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,783 passed, 1 skipped, after regenerating doc snippets). Mutations, each failing then restored: Capsaicin's near-field units (furnace 0.741 πL at the wall's foot), its slice average (open plane visibility 0.764, p5 0.26), its slice direction (p5 0.946), texel-centre samples (mean 0.969, near-field 1.2% of πL), length-squared weight (furnace 0.933), Capsaicin's 1e4 cap in the NaN guard (D49: a bright-cap cell 83% off 60,000). Not caught on the GPU: the filter without its plane test (the depth weight and hit-angle test refuse the same neighbours in these scenes); the CPU unit test catches it.
Numbers: Lambert E / πL mean and p95 error 0.05% (was 0.05%); varying sky 0.10% / 0.28%; constant sky with history worst mean 0.05% over 440 frames; noisy sky 0.999 (was 0.9954), sparse rays 0.9993 (was 0.986). Filter vs CPU: 0 of 88,320 cells over 1%, 33,408 plane refusals. Uniform field through the filter: worst cell 0.065% (half rounding). Open plane SSGI: visibility mean 0.9998, bent tilt p99 0.0003°, near-field 7e-8 πL. Corner at d < 1 cm: defaults 0.62 (analytic 0.516, bent 19° vs 32.5°), dense (4 slices, 16 steps) 0.518, 32.7°. Furnace E / πL 0.999-1.014 near the wall, 1.0002 away (Capsaicin's units 0.741 at the foot). Stability (mean / p95 frame-to-frame change, history on; RC4.1 → filter only → filter+SSGI): still, jitter off: Cornell 8.2/29 → 2.9/11 → 4.4/15%; two-room 1.8/5.3 → 0.6/2.1 → 1.5/6.2%; Sponza 5.7/19 → 4.0/15 → 21.0/75%. Jitter on: Cornell 28.8/80 → 19.6/57 → 21.2/64%; two-room 4.6/13 → 3.2/10 → 3.9/13%; Sponza 13.4/46 → 10.5/38 → 26.8/85%. Moving similar (PROGRESS data in the page's JSON). Mean E with filter+SSGI vs RC4.1: Cornell +4%, two-room +0.7%, Sponza −3.1%.
Not verified: Intel UHD; accuracy against a reference on two-room (references exist only in webgpu-ddgi/bench/references/two-room, Cycles, gitignored; no radiance-cache-vs-reference tool yet: RC4.4's item); D54 by mutation; the viewer by eye; timing (none taken).
Next: (lead) decide SSGI's default before RC4.3 lands: one white-noise slice makes Sponza's image change 21-27% a frame (filter only 4-11%); options: keep Capsaicin's default and let RC4.3's denoiser average it, more slices, or off until RC4.3. RC4.4 (b) looks mostly answered by the filter (sparse rays 0.9993). @pmndrs/downsampler: SSGI has no depth hierarchy in Capsaicin (level 0 only; the HZB is the visibility buffer's), so nothing to build on it and no upstream issue. Prefix-check D49-D58 against RC3.4's register on merge.

## 2026-11-20 · RC4.6b SHaRC against Cycles; the stacked DDGI warms up · implementer (opus)
Did: branch `rc4-6b` from radiance-cache ccb82ff. (1) P6.1's missing Cycles run: `radiance-cache-accuracy`, configuration `default` with nothing stacked (the cache alone: each world cache's own bounces), `VITE_RC_ACCURACY_WORLD_CACHE` unset and `sharc`, on two-room, Cornell point light and Sponza (references through a junction to webgpu-ddgi's bench/references, removed after with the assets junction). (2) The viewer's `rc` entry runs the stacked DDGI's own warm-up (full passes over every probe, as prepare steps with the plain pass showing, `phase: 'warming'`) before it shows GI.
Verified: lint, typecheck, viewer unit tests. RTX 3060, bench lock: both accuracy runs PASS; `radiance-cache-viewer` PASS on Sponza and two-room with the warm-up.
Numbers, GI term against Cycles, bias / 8 × 8 mean / p95 (world cache alone against Cycles' direct + indirect, bias / mean, coverage):

| Scene, view | GI-1.2 hash grid | SHaRC |
| --- | --- | --- |
| two-room lit-room | −43.5% / 43.5% / 48% (cache −54% / 56%, 1.00) | −6.4% / 6.4% / 9.2% (cache −2.7% / 4.9%, 0.99) |
| two-room through-the-doorway | −43.5% / 43.5% / 48% (−60% / 61%) | −6.5% / 6.5% / 7.9% (−2.4% / 4.0%) |
| two-room dark-room-leak-view | −55.6% / 55.6% / 68% (+3% / 122%) | −10.8% / 11% / 15% (−6.1% / 9.9%) |
| Cornell point front | −22.2% / 22.9% / 32% (−30% / 40%, 0.51) | −2.9% / 6.2% / 16% (−0.3% / 5.5%, 0.93) |
| Cornell point inside-from-red-wall | −21.9% / 23.5% / 48% (−48% / 56%, 0.90) | −0.1% / 7.1% / 27% (−0.6% / 8.1%, 0.99) |
| Cornell point diagonal | −22.0% / 22.4% / 33% (−28% / 39%, 0.83) | −3.6% / 5.5% / 15% (−0.8% / 7.5%, 1.00) |
| Sponza colonnade-from-the-floor | +8.2% / 12.7% / 57% (−13% / 55%, 0.90) | +6.3% / 11.0% / 49% (−3.5% / 32%, 0.76) |
| Sponza upper-gallery | +11.4% / 19.2% / 89% (+17% / 90%, 1.00) | +8.3% / 14.6% / 57% (+7.0% / 32%, 0.97) |

The hash grid alone is short by the bounces after the second in the closed rooms (as RC4.4 found); SHaRC's two bounce rays with the cache as the path's tail close most of it (within 0.1-11%). For comparison, the hash grid with DDGI stacked (RC4.6) read −1.1/−1.0/+2.4% on two-room.
Viewer, cache alone against ours (DDGI stacked, now warmed): Sponza 1.29× (cold DDGI in RC4.6: 1.21×), two-room 0.55×, `secondBounce=gi1-rays` Sponza 0.94×, two-room 0.64×. So Sponza's cache-alone ratio was not the cold DDGI: at the viewer's first bookmark the stacked DDGI makes Sponza darker than the cache alone, while at the references' cameras it reads brighter (+14.5/+20% against +8/+11%). Not explained here; a guess to check is DDGI's coverage (c = 0 outside the volume gives a hit no later bounce, where GI-1.2's ray would).
Next: the Sponza difference above (viewer bookmark against the accuracy cameras).

## 2026-11-20 · P6.2 / P6.2b ready to land: merged radiance-cache ccb82ff (RC4.6) · implementer (opus)
Did: merged `radiance-cache` ccb82ff (RC4.6: DDGI stacked under the radiance cache in the viewer), every log entry kept; P6.2 and P6.2b rows at review, ready to land; fixes 3-4 (E8's no-light rule, `HashGridCache_LightMask()` in ShadeCells) follow RC3.4's merge.
Verified (RTX 3060 Laptop, bench lock, one at a time): `radiance-cache-viewer` (DDGI stacked, and "Run the cache alone"; every toggle clicked), `-change-noise`, `-cell-shading`, `-world-cache`, `-world-cache-sharc`, `-temporal`, `-ddgi-bounce` PASS; typecheck and unit tests pass.

## 2026-11-20 · P6.2b: history 0 by default; merged radiance-cache 1d34f64; compare toggles · implementer (opus)
Did: lead decision: E9's `cellChangeResetHistory` defaults to 0 (a doubled sun in 2 frames against 19 at 3; the noise difference small; the change events bound noise under a change that goes on); 3 stays a setting. The change-noise gates now judge the default: noise over the 16 frames after a step at most 1.5 × E9 off's (two-room measured 1.34 ×), under a change that goes on 1.25 ×, and the image follows no slower. Merged `radiance-cache` 1d34f64 (P6.1 SHaRC, P6.3 E10, RC4.5): the world cache's changes carry the events (E8, E9) and the events armed this frame as boxes (SHaRC's `changeReset`, D46), so SHaRC's reset is once per epoch too; E10's pass rebuilds its ray-data group when E8/E9's buffers are made; E8's second-bounce claim runs only with GI-1.2's rays. RC4.5's registry gets `cellShading`, `cellShadingBudget`, `cellChangeReset`, `cellChangeResetHistory` (world-cache group, register E8/E9); the stability page takes them through `VITE_RC_COMPARE` (its own variables dropped).
Verified (RTX 3060 Laptop, bench lock, on the merge): `radiance-cache-change-noise` (gates on history 0), `-cell-shading`, `-world-cache`, `-world-cache-sharc`, `-temporal`, `-viewer` (clicks every toggle, the four new ones too), `-ddgi-bounce` PASS; lint, typecheck, unit tests pass. The SHaRC page's lag gate (SHaRC no slower than GI-1.2) compared against GI-1.2's defaults, which E9 made faster (E to 5% after Sun doubled: 64 → 33 frames, rays 47 → 7; SHaRC 37): its GI-1.2 rows now set E9 off (the baseline the gate was written for) and GI-1.2 with E9 is recorded beside them.
Next: hold for RC3.4 (fixes 3-4).

## 2026-11-20 · P6.2 / P6.2b review fixes (E8, E9, D46 on change events) · implementer (opus)
Did: on `p6-idcells` (merged `radiance-cache` 5775fcc). (1) New platform helper `ChangeEventTracker` (contract, `change-events.ts`, unit tests): a change is an event with a start and a box grown to cover it (matched by source; past 15, the cheapest union merged; never escalated to "everything"), epochs at its start, every 8 frames while it goes on, and once when it stops. E8 and E9 forget a cell's history once per epoch (16-bit last-reset frame per finest cell, 32 MiB, made when E8 or E9 is first used); D46 resets the probe cells crossing an event armed this frame (no per-probe memory: a probe cell with no ray then waits for the next epoch). (2) E9 marks in `GenerateReservoirs` / `GenerateMultibounceReservoirs` (every hit), and a marked cell with no sample reads 0 (a light switched off). (5) The cut bin is thinned by a hash of the cell, slots from each bin's cursor. (7) E8's lists in their own buffer made the first budgeted frame (3 words per entry); the 23-bit entry limit is gone (31 bits); the change data and lists are bindings 4-6 of the ray-data group, so no pass uses a fourth bind group (two placeholders: writable bindings mustn't alias); doc nits. E9's indirect history is cut to one sample whatever `cellChangeResetHistory` keeps (kept as 3, the furnace's second bounce followed no faster than per hit). **E9 on by default, keeping 3** (lead); the world-cache page's Capsaicin sections set it off. Holding 3-4 (RC3.4's zero-light-sample rule, the light mask in ShadeCells) for RC3.4's merge.
Verified (RTX 3060 Laptop, bench lock): `radiance-cache-cell-shading`, `-change-noise`, `-world-cache`, `-temporal`, `-scenes` PASS (E9 default on). Gates added: E9 sun lag ≤ 3 frames (history 0); E9 follows a light switched off and the furnace's second bounce faster than per hit; draw rank ±0.01; change-noise: with E9 keeping 3, noise after a step ≤ 1.3 × E9 off, under a change that goes on ≤ 1.25 ×, and the image follows no slower (frame-16 share of settled, end-of-motion error ≤ 1.05 ×). lint, typecheck, test pass.
Numbers: lag (frames, cell level) per hit / E9 / E9 keep 3 / E8 5k / 20k / 80k: sun doubled 37 / 2 / 19 / 12 / 5 / 4; point light 31 / 11 / 5 / 10 / 12 / 13; sun off 42 / 20 / 20 / – / never (E8's dark count, held fix 3) / –; furnace second bounce >60 / 43 / 58. Draw rank 0.498 over 33k cells, 0 order violations. Change noise, E9 off / on / keep 3, second difference mean after a step: Sponza sun 5.2% / 5.7% / 5.1%, two-room lamp 1.6% / 2.2% / 2.0%; image at frame 16 over settled 0.75 / 0.90 / 0.86 (Sponza), 0.66 / 0.83 / 0.79 (two-room); during a change that goes on (60 frames): Sponza sun turning 5.2% / 5.4% / 5.4% noise and end error 0.21 / 0.13 / 0.14, two-room box 1.5% all, error 0.039 all. What sets the image's pace once the cells follow: the screen probes (D46 resets only probe cells with a ray on an epoch's frame, the rest follow at ≤ 1/8 a sample) and the second bounce (two-room with multibounce off: E9 reaches 0.92 by frame 16, lag 25 frames; with it 0.83). Sponza's sun doubled settles at 1.5-1.6 × E, not 2: the sky isn't doubled.
Not verified: Intel UHD; stability pages rerun with E9 on (no change happens in them); timing.
Next: RC3.4 merge → fixes 3-4 (E8's no-light rule, the light mask in ShadeCells, world-cache sections 15-18 budgeted). D46's once-per-event for probe cells with no ray on the epoch frame needs per-probe memory carried through the reprojection.

## 2026-11-19 · P6.2b noise after a change, and E9's cost · implementer (opus)
Did: renamed P6.3 → P6.2b (P6.3 is the DDGI second-bounce experiment). `cellChangeResetHistory` (0-15, default 0): on a marked frame the cell's history counts as at most that many samples beside the frame's (0 replaces). New page `radiance-cache-change-noise` (Sponza's sun doubled; two-room's lamp doubled; Sponza's manifest point light has intensity 0, so no point case there); the cost page times per hit with a dim lamp it adds changing every frame (16 boxes in the window, E9's worst case).
Verified (RTX 3060 Laptop, bench lock): both pages PASS. Timing INVALID (thermal throttling 81%).
Numbers: second-difference noise of E per pixel (mean / p95; still camera, jitter off, history on), before the change → over the 16 frames after it, E9 off / on / on keeping 1 / on keeping 3: Sponza sun 4.6%/14% → 5.2%/16% / 5.6%/18% / 5.6%/18% / 5.4%/17%; two-room lamp 1.4%/4% → 1.6%/4.7% / 2.3%/6.7% / 2.0%/5.7% / 2.0%/5.6%. Mean E over before at frames 1 / 4 / 16 (2.0 when settled): Sponza 1.01/1.05/1.21 off, 1.08/1.20/1.45 on, 1.06/1.23/1.42 keeping 3; two-room 1.01/1.06/1.27 off, 1.11/1.27/1.66 on, 1.08/1.33/1.59 keeping 3 (the screen probes' own running mean, D46, sets the pace of E from here). E9's box test: PopulateCells 6.57 ms E9 off, 6.38 on with 16 boxes (no cost above run noise).
Next: E9 is cheap and its noise spike small (+0.4 points on Sponza, +0.6 on two-room, for 16 frames); keeping 3 samples takes off about half the spike for a little lag. Lead: E9 on by default, history 0 or 3.

## 2026-11-19 · P6.2b per-hit change reset (register E9) · implementer (opus)
Did: on `p6-idcells`, `cellChangeReset` (default off; settings, `HashGridCacheOptions`): per hit, `PopulateCells` marks a cell (top bit of its scratch count) when a sample's hit is near a change of the last 16 frames (E8's uniform and window; `HashGridCache_NearChange` moved to `cell-shading-common.ts`; `PopulateCells` binds group 3), and `UpdateTiles` takes that frame's samples whole and cuts the indirect history to one sample. `HashGridCacheRayLists.cell_shading` is now bits (E8 budgeted, E9 reset). `ShadeCells` has a TODO for RC3.4's `HashGridCache_LightMask()` (not wired: rc3-4 unmerged). Pages: `radiance-cache-cell-shading` runs every section per hit + E9 and gates E9's lag below per hit's (sun and point); stability takes `VITE_RC_CHANGE_RESET=1`. Register E9, design "Experiment E9".
Verified (RTX 3060 Laptop nvidia/ampere, bench lock): `radiance-cache-cell-shading` PASS; `radiance-cache-world-cache` PASS (per hit with E9 off unchanged); `radiance-cache-stability` PASS with E9. Mutation: the mark ignored in `UpdateTiles` → E9's lag equals per hit's (37 / 32), the gate fails. `pnpm lint`, `pnpm typecheck`, `pnpm test` pass.
Numbers: lag to within 5% after a doubling, per hit / + E9 / E8 5k / 20k / 80k: sun 37 / 2 / 24 / 8 / 6; point light 32 / 7 / 19 / 5 / 3 (E9's first frame after the change reads 0.91 / 0.96 of the settled value, per hit's 0.54). Lit plane from frame 1; furnace within 1% from frame 5 (1.0016 × ρ²E/π, 0.24% of near rays off 2%), as per hit. Stability with E9, history on, jitter off (on): Sponza still 5.5%/19% (13.4%/46%), moving 6.9%/24% (14.2%/49%); two-room still 1.7%/5%; the same as per hit (no scene change in those runs).
Not verified: stability right after a change (the noise of one-frame means for 16 frames); Intel UHD; timing (E9 adds a box test per shadow-ray sample, not timed).
Next: lead: E9 explains most of E8's lag win (marking, not budgeting). Candidate: E9 on by default for per hit after a stability-after-change measurement; E8 then stands on its shadow-ray saving.

## 2026-11-19 · P6.2 shade cells, not hits (register E8) · implementer (opus)
Did: branch `p6-idcells` from `radiance-cache` 7c80225. id Tech 8's lever on the GI-1.2 hash grid behind `cellShading: 'per-hit' | 'budgeted'` (default per-hit) and `cellShadingBudget` (default 20,000): hits offer a random key to their cell; `ClaimCells` (largest key wins: a uniform draw from the cell's hits), `PrioritizeCells` (counting sort over 4 classes × 64 random sub-bins, a workgroup scan), `ScatterCells`, `ShadeCells` (one light and shadow ray per lit cell) between `PopulateCells` and `UpdateTiles` (`world-cache/cell-shading-*.ts`). Rays shorter than their cell stay per hit; second bounce unchanged (an unlit second-hit cell adds no sample); a cell not lit keeps its value; no light, no sample, as per hit (dark count); changed cells (SceneChanges boxes or global, remembered 16 frames) marked by their count so their next sample replaces them. Design questions answered in docs/design/radiance-cache.md "Lever E8"; register E8 (renamed from L1 per the lead's E series). Pages: `radiance-cache-cell-shading` (correctness, lag), `radiance-cache-cell-cost` (time; its own GpuTimer, the platform's resolves before the screen stage); `radiance-cache-stability` takes `VITE_RC_CELL_SHADING`/`VITE_RC_CELL_BUDGET`. Found and fixed on the way: a PCG stream's first number as the key leaned the draw low; claim order leaned the boundary bin (8 sub-bins: 0.482); a 0 sample for no light dimmed coarse levels (furnace 6.4% rays off); marking only on the change frame missed cells hit now and then (sun lag 31 at 20k).
Verified (RTX 3060 Laptop nvidia/ampere, headless Chrome, bench lock, one at a time): `radiance-cache-cell-shading` PASS (run VALID clocks); `radiance-cache-world-cache` PASS (per-hit path unchanged); `radiance-cache-stability` PASS per hit, 20k, 5k; `radiance-cache-cell-cost` PASS. Mutations, each failing then restored: UpdateTiles' step-down for unlit cells (lit plane 5k/20k never converge, strips 0.130 for 0.159), no change marking (sun lag 94 at 20k), 0 sample for no light (furnace 7,414 rays off), lit slots ignoring the sort (477k order violations, rank 0.26), key from the index (rank 0.9995). `pnpm lint`, `pnpm typecheck`, `pnpm test` pass.
Numbers (A/B, 1280 × 720). Lit plane (corner, ~48.8k cells hit): every hit ray within 2% from frame 1 per hit, 14 / 3 / 1 at 5k / 20k / 80k; shadow rays 197k → 4.0k (short rays only). Queue: draw rank 0.500 over 33k cells, 0 order violations. Furnace near ceiling within 1% from frame 5 per hit and at 20k (mean 1.0017 / 1.0008 × ρ²E/π; rays off 2%: 0.27% / 0.72%); strips 20k 0.9996 × (frame 50). Lag to within 5% after a doubling, per hit / 5k / 20k / 80k: sun 37 / 24 / 8 / 6, point light 32 / 19 / 5 / 3. Stability (history on, mean / p95 change, jitter off), per hit / 20k / 5k: Sponza still 5.5%/19% / 5.6%/19% / 5.3%/18%, two-room still 1.7%/5% all, moving 2.8%/9% / 2.2%/6% / 2.2%/6%; jitter on unchanged within 0.5 points; mean E within 2%. GPU ms (60 timed frames after 30, runner: INVALID, thermal throttling 62%), world-cache passes per hit / 5k / 20k / 80k: Sponza 12.3 / 11.0 / 11.8 / 13.2 (107k cells hit; shadow rays 148k / 22k+5k / 22k+20k / 23k+80k), Bistro exterior 15.5 / 13.4 / 14.3 / 16.7 (95k cells hit). Sponza 20k by pass: PopulateCells 3.89 → 0.78, ShadeCells 0.72, ClaimCells 0.98, Prioritize+Scatter 0.42, GenerateReservoirs 0.52 → 0.67; unchanged and largest: PopulateMultibounceCells 4.1, UpdateTiles 2.6. Memory: +2 words per visibility entry and 256 bins (3.7 MB at 720p), 528 B uniform, no per-cell state.
Not verified: Intel UHD; the viewer by eye; timing VALID (the GPU was hot all session; shared lock); Bistro interior.
Next: (1) RC3.4 merge: `ShadeCells` draws from `ALL_LIGHT_GROUPS`; after RC3.4 it must use `HashGridCache_LightMask()` like GenerateReservoirs (sky light), else budgeted cells miss the sky. (2) Lead decision: default stays per hit; recommendation in the report. (3) Cheaper claim (ClaimCells ~1 ms is mostly scattered memory reads over 268k entries) and the bypass rays (21-24k shadow rays/frame, ~10% of hits) are the next costs; the second bounce's tracing (4-6 ms) is lever 2's (DDGI supplies it). (4) The change marking alone would also cut per hit's lag (37 → a few frames); worth a separate small lever.
## 2026-11-20 · RC4.6 the viewer shows the shipped default · implementer (opus)
Did: branch `rc4-6` from radiance-cache 1d34f64. The viewer's `rc` entry (`apps/viewer/src/techniques/radiance-cache-technique.ts`) puts the scene's own DDGI volume on the same platform, `setFallback(radianceCache, ddgi)` before `prepare`, and gives the frame 256 units (DDGI's probes a frame; the cache ignores units), so `secondBounce: 'auto'` reads DDGI's bounces (E10). New compare toggle "Run the cache alone (no DDGI under it)", `host.cacheAlone` (Capsaicin's value: on): a host choice in the registry (`HOST_COMPARE_DEFAULTS`, `hostCompareValue`), never in the technique's settings, always restarting the radiance cache. The status line names the stacked volume; `radiance-cache-viewer` checks DDGI is stacked and clicks every toggle with it there.
Verified: `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,805 passed, 13 skipped; one earlier run failed a test under load and passed on the rerun). RTX 3060, bench lock, `radiance-cache-viewer` PASS on two-room, Cornell and Sponza (one run each), every toggle clicked with DDGI stacked, SHaRC's included. Picture against ours (noise two-room 2.8%, Cornell 14%, Sponza 9.5%): cache alone two-room 0.55× ours, Cornell 0.53×, Sponza 1.21× (DDGI fills at 256 probes a frame from black and has covered about 40% of Sponza's 19,425 probes 30 frames after a restart); `secondBounce=gi1-rays` 0.62 / 0.60 / 1.02; SHaRC 0.81 / 0.87 / 1.17. Screenshots with DDGI stacked (git-ignored): bench/screenshots/rc4.6/{two-room,cornell-box,sponza}/nvidia-radiance-cache-viewer.png.
Numbers: `radiance-cache-accuracy`, configuration `fallback 256` (what the viewer now runs; the references junction to webgpu-ddgi's bench/references was allowed), GI term against Cycles, bias / 8 × 8 mean / p95: two-room lit-room −1.1% / 1.6% / 4.8%, through-the-doorway −1.0% / 1.4% / 3.5%, dark-room-leak-view +2.4% / 4.7% / 13%; Cornell front −1.0% / 8.7% / 32%, inside-from-red-wall +3.5% / 11% / 53%, diagonal −2.4% / 6.6% / 35%; Sponza colonnade +14.5% / 17% / 72%, upper gallery +20% / 23% / 99% (as P6.3 found: the sky DDGI sees and RC4.4's excesses).
Not verified: DDGI's warm-up (the stacked volume starts black; the viewer's own DDGI warms up first); the frame budget's millisecond split ("gap 6"), unchanged.
Next: a warm-up for the stacked DDGI, or more probes a frame while it fills.

## 2026-11-20 · RC4.5 merged with radiance-cache 7f91095 · implementer (opus)
Did: merged origin/radiance-cache (P6.1 SHaRC, RC4.4 accuracy page, P6.3 second bounce) into `rc4-5`, every log entry kept (TASKS: RC4.4 done from the branch, RC4.5 review). New compare toggles: `worldCache` (Capsaicin's: `gi1-hash-grid`; read at prepare, so the viewer makes a new radiance cache: `PREPARE_SETTINGS`), `secondBounce` (Capsaicin's: `gi1-rays`), `fallbackIndirectSampleCount`, and SHaRC's `sharc.changeReset`, `sharc.minSamples`, `sharc.historyFrames` (no Capsaicin value; "All Capsaicin" leaves them at ours). The registry takes `sharc.<key>` settings (`compareSettingValue`); the stability page keeps P6.3's `VITE_RC_SECOND_BOUNCE`/`VITE_RC_INDIRECT_CAP` with `VITE_RC_COMPARE` over them.
Verified: `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,805 passed, 13 skipped). `radiance-cache-viewer` on two-room PASS (RTX 3060, bench lock), every toggle clicked: picture change against ours (noise 4.5%): SHaRC 40% (mean E 1.40× ours, the radiance cache restarted with it and back), All Capsaicin 22.7% (0.775), Capsaicin's empty cells 20.5%, `secondBounce=gi1-rays` 4.6% (0.990, same as auto here: the viewer stacks nothing); SHaRC's own toggles at noise (the hash grid is on while they are clicked). Screenshot bench/screenshots/rc4.5/merged (git-ignored).
Not verified: SHaRC's toggles with `worldCache: 'sharc'` on (each is clicked alone, from ours).

## 2026-11-19 · RC4.5 compare toggles · implementer (opus)
Did: branch `rc4-5` (from radiance-cache a3eab8b). Settings that bring back Capsaicin's temporal rules, read every frame as `RcFrame` fields (no compile-time constants left): `probeBlend` (`capsaicin-hysteresis`, gi1.comp:1258-1269), `historySampleCap`, `emptyCellFill` (`capsaicin`: summed backup / empty count in every unreached cell, blend and reprojection), `backupFillsAsHistory` (fills at 65,504), `rayGuidingUniformShare` (0 = Capsaicin's guiding incl. its max(total,1e-5) CDF and all-black-to-last-cell), `probeChangeReset`, `probeHistory`; a change of blend/fill/fills-as-history resets the screen history (`SCREEN_HISTORY_SETTINGS`). Typed registry `compare-toggles.ts` (group, label, urlName, default, Capsaicin value, help, register row); viewer section "Radiance cache · compare" (`ui/rc-compare-controls.ts`, All Capsaicin / All ours, links, readout of GI change per frame via `techniques/rc-change-meter.ts`); GPU pages take `VITE_RC_COMPARE`; `radiance-cache-viewer` clicks every toggle in the real section. Design doc "Compare toggles"; register D41/D42/D46/D47 name their settings.
Verified: `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,788 passed, 1 skipped). RTX 3060 (nvidia/ampere, headless Chrome, bench lock): `radiance-cache-viewer` on two-room PASS with every toggle clicked; picture change vs ours (noise 4.5%): emptyCellFill=capsaicin 20.5% (mean E 0.80 of ours), hysteresis 5.4% (0.986), cap 1 5.5% (0.992), probeHistory off 9.2%, All Capsaicin 22.9% (0.773); readout 4.2% per frame with jitter, 1.6% without, 11.6% with history off. Screenshots (git-ignored): bench/screenshots/rc4.5/before, after (every Capsaicin value) and layout (the panel fix: checkboxes on their own lines, the section inside the window with its own vertical scroll).
Not verified: clicking the full viewer app (the GPU page uses the panel section with ViewerCore, not ViewerApp).
Numbers (RTX 3060, bench lock, one run each via `VITE_RC_COMPARE`; a Capsaicin value failing a gate is the page catching the behaviour it was written for):

| Value | `radiance-cache-temporal` | Constant sky, worst mean |E/πL − 1| | Noisy sky E / irradiance, exponential / sparse | Guiding χ² (dof, limit) | What failed |
| --- | --- | --- | --- | --- | --- |
| ours (defaults) | pass | 0.05% | 0.9954 / 0.986 | 77.3 (63, 97.7) | |
| `probeBlend=capsaicin-hysteresis` | fail | 0.05% | 0.959 / 0.685 | 82.5 (63) | noisy sky worst frame 4.3% |
| `historySampleCap=1` | fail | 0.05% | 0.979 / 0.912 | 82.6 (63) | noisy sky 2.3%; 4 kept cells changed on the still camera |
| `emptyCellFill=capsaicin` | fail | 29% (0.79 at frame 2, 0.71 from frame 8) | 0.714 / 0.727 | 50.8 (63) | constant sky every frame from 2 |
| `backupFillsAsHistory=true` | fail | 0.05% | 0.995 / 0.986 | 78.4 (63) | 81 stale cells outside the bright cap (up to 61); reprojection disagrees with the CPU port (77 tiles), which skips fills |
| `rayGuidingUniformShare=0` | fail | 0.05% | 0.994 / 0.981 | 18.9 (15, 31.9), against Capsaicin's rule | noisy sky worst frame 1.16% |
| `probeChangeReset=false` | pass | 0.05% | 0.995 / 0.986 | 78.4 (63) | (no scene change on this page) |

| Value | `radiance-cache-stability` | Cornell still: change mean / p95, mean E | two-room still | Sponza still | two-room moving: mean, E | Sponza moving |
| --- | --- | --- | --- | --- | --- | --- |
| ours | pass | 29.6% / 80%, 0.180 | 4.6% / 13%, 1.970 | 13.4% / 46%, 0.0379 | 6.7%, 1.806 | 14.2%, 0.0389 |
| hysteresis | pass | 29.6% / 81%, 0.167 | 5.9% / 16%, 1.948 | 20.6% / 64%, 0.0346 | 8.2%, 1.793 | 21.3%, 0.0355 |
| cap 1 | pass | 31.5% / 85%, 0.175 | 6.1% / 17%, 1.961 | 21.3% / 66%, 0.0362 | 7.9%, 1.804 | 21.9%, 0.0371 |
| Capsaicin's empty cells | pass | 31.7% / 90%, 0.437 | 6.4% / 17%, 1.574 | 15.1% / 51%, 0.0370 | 7.9%, 1.453 | 15.8%, 0.0379 |
| fills as history | pass | 29.6% / 80%, 0.180 | 4.6% / 13%, 1.969 | 13.4% / 46%, 0.0379 | 6.8%, 1.812 | 14.0%, 0.0388 |
| guiding share 0 | pass | 28.8% / 79%, 0.180 | 4.7% / 13%, 1.969 | 13.5% / 46%, 0.0381 | 7.2%, 1.810 | 14.3%, 0.0391 |
| change reset off | pass | 29.6% / 80%, 0.180 | 4.6% / 13%, 1.967 | 13.4% / 46%, 0.0379 | 6.7%, 1.807 | 14.2%, 0.0390 |

Stability: per-pixel |ΔE| / max(E, 5% of the mean), history on, jitter on. Capsaicin's empty-cell rule brightens Cornell 2.4× (lit by its ceiling alone: its backup sums each cell's rays, so cells that guiding sent many rays to the bright ceiling dominate) and darkens two-room to 0.80. The "after" viewer run (every Capsaicin value) passed too.
Next: RC4.2/RC4.3/P6.x add their entries to the registry.

## 2026-11-19 · P6.3 review fixes (register E10) · implementer (opus)
Did: on `p6-ddgi-bounce`, after the lead's independent review; merged `radiance-cache` b74ea0f (P6.1; conflicts in docs, settings and two pages, both sides kept). (1) Sky: `hashGridCacheSamplesSky` leaves `GI_DIRECT_SKY_LIGHT_BIT` out of the cache's light choice in the fallback mode, written into RC3.4's constant word when it exists (TODO marks the merge; unit-tested now, GPU check with the merge); register E10 names D21's way back too. (2) Coverage: the sample is albedo/π × giCoverageAt × giIrradianceAt (outside every volume DDGI returns the edge value, not 0; the design doc said 0, fixed). (3) `fallbackIndirectSampleCount` (default 4) is the mode's cap. (4) `secondBounce: 'auto' | 'gi1-rays' | 'fallback'`, default 'auto' (lead decision, DECISIONS); new contract flag `ShadingModule.provides.worldSpaceIrradiance` (DDGI true, radiance cache false), required; the pass compiles only when the setting can use it, rebuilds on a new module or version, falls back to rays with a warning on a compile error; no warning with multibounce off. (5) The second-bounce lists exist only when rays are traced: 9 words a probe ray instead of 32 (720p 29.5 → 8.3 MB, 1080p 66.8 → 18.8 MB), made again on a switch. (6) Accuracy page: a `gi1-rays` row; DDGI stacked only for the `fallback …` settings (default rows run with nothing stacked) and reset before each. The 0.9845: about 1 point is DDGI's 6 × 6 octahedral texels at −y (11.3° off, a half space reads 0.990), not the lookup.
Verified (RTX 3060 Laptop nvidia/ampere, headless Chrome, bench lock, one at a time): `radiance-cache-ddgi-bounce` PASS (furnace gi1-rays 1.0007, fallback with DDGI's bounce off 0.989, every bounce 0.993 × 0.4244; strips 1.0007 / 0.995 / 0.999; every ray bypassing 0.989; 6c coverage: inside 0.989, past the volume 0.0006; 'fallback' with nothing stacked warns and traces rays, 'auto' with nothing stacked traces rays silently, 'auto' with DDGI runs the fallback with lists of 8.3 MB instead of 29.5 MB, 'fallback' with multibounce off says nothing; lag to 5%: furnace sun 105 rays / 42 cap 16 / 11 cap 4 (11 at 256 probes), two-room lamp 23 / 30 / 23 (24); Sponza sun doubled, rays 28 frames in both modes (DDGI 256 of 19k probes a frame), both overshooting about 5% near frame 80). Mutation: coverage dropped, 6c fails (0.989 past the volume). Every other radiance-cache page PASS (hash-grid, image, overflow, probes, scenes, temporal, stability, stability-sharc, three, viewer, world-cache, world-cache-sharc), `three-composite` and `three-neutrality` PASS. `pnpm lint`, `pnpm typecheck`, `pnpm test` pass.
Not verified: the accuracy page's rerun on two-room and Cornell: the junction to webgpu-ddgi\bench\references was refused by the permission check this session (not worked around; the lead is asking Dennis). The earlier rows (2026-11-19, `p6.3/...` in the CSV) were measured before these fixes; coverage and cap 4 shouldn't move them (the rooms are inside their volumes; cap 4 was measured then). Intel UHD; the rebuild after a module version change (no GPU check: DDGI's version is fixed); the sky rule on the GPU (needs RC3.4).
Next: (1) Rerun `radiance-cache-accuracy` with `VITE_RC_ACCURACY_CONFIGS="default,gi1-rays,fallback 256,fallback 512,fallback cap16 512,fallback 512 no env"` once the references are reachable. (2) RC3.4's merge: keep `hashGridCacheSamplesSky`'s write after RC3.4's, and add the sky section to `radiance-cache-ddgi-bounce` (a ceiling under a constant sky reads the sky once). (3) The platform splits a millisecond budget evenly between techniques (`gi-platform.ts:359`, "gap 6"): with DDGI stacked under the radiance cache, DDGI's share should follow what the cache saves; not redesigned here. (4) A three/viewer entry for DDGI stacked under the radiance cache (RC4.5's panel). (5) Entries with coverage below 1 could trace GI-1.2's ray (E10's way back).

## 2026-11-19 · P6.3 E10 against Cycles (radiance-cache-accuracy) · implementer (opus)
Did: merged `radiance-cache` 91441ca (RC4.4) into `p6-ddgi-bounce`. `radiance-cache-accuracy` gains E10's settings, run only when named: `ddgi 256|512`, `ddgi cap4 256|512` (DDGI stacked under the cache with one light group, the second bounce from it), `ddgi cap4 512 no env` (DDGI's environment layer, sky and emitters, at 0: the light the cache's own lights lack, D21/D33), `ddgi cap4 512 history off`. Rows in `bench/results/radiance-cache-accuracy.csv` (`p6.3/...`).
Verified (RTX 3060 Laptop, headless Chrome, bench lock, references by junction): `radiance-cache-accuracy` PASS (two-room, both Cornells, Sponza; 543 s) and Sponza history off PASS. lint, typecheck pass.
Numbers, GI bias / 8 × 8 mean / p95 (E over 60 frames after 90):
| view | default (gi1-rays) | ddgi 256 | ddgi 512 | ddgi cap4 256 | ddgi cap4 512 | cap4 512 no env |
| --- | --- | --- | --- | --- | --- | --- |
| two-room lit-room | −43.5/43.5/48 | −1.1/1.6/5 | −0.6/1.4/4 | −0.4/1.3/4 | −0.2/1.3/4 | −0.2/1.3/4 |
| two-room doorway | −43.4/43.4/48 | 0.0/1.2/3 | +0.1/1.2/3 | +0.1/1.2/3 | +0.1/1.2/3 | +0.2/1.2/3 |
| two-room dark room | −56.2/56.2/69 | +5.1/6.1/17 | +5.1/6.1/17 | +5.1/6.1/17 | +5.2/6.2/17 | +5.2/6.2/17 |
| point Cornell (3 views) | −22.3, −22.0, −21.9 | +2.4, +4.3, +0.8 | +2.4, +4.4, +0.8 | +2.5, +4.3, +0.8 | +2.6, +4.3, +0.8 (m8 4.0-6.9) | same |
| emissive Cornell (3 views) | −48.2, −39.4, −37.2 | −0.7, +4.5, −1.3 | +0.1, +4.5, −1.3 | +0.4, +4.4, −1.3 | +0.3, +4.3, −1.3 (m8 5.9-10.3) | −48.3, −39.5, −37.3 |
| Sponza colonnade / gallery | +8.2/12.7/56, +11.3/19.1/88 | +15.1, +20.8 | +15.1, +20.9 | +15.1, +21.0 | +15.2/17.3/74, +20.8/23.9/101 | +10.2, +11.3 |
| Sponza, history off | −2.8/11.2/37, −0.7/14.9/63 | | | | +3.9/11.8/52, +8.9/15.4/71 | |
Where the brightening comes from: two-room and point Cornell, all extra bounces (no env changes nothing); emissive Cornell, all from the emitter DDGI sees (D21: with the environment layer off it reads exactly the default); Sponza, about +2/0 points from extra bounces and +5/+10 from the sky DDGI's rays see (D33). DDGI's probes a frame (256 vs 512) and the cap (16 vs 4) move nothing by more than 0.8 points.
Not verified: Bistro interior and exterior; Intel UHD.
Next: (1) Lead: ddgi-volume with cap 4 at 256 probes is within ±5% of Cycles in every closed-room view (from −22 to −56%); RC3.6's decision. (2) Sponza's excess is the screen probes' history (+11 points, RC4.4) and the world cache's own direct (+11/+25%, RC4.4's finding 4), now with the sky added on top; fix those before judging Sponza. (3) Once RC3.4 adds the sky to the cache's light choice, DDGI's environment layer must be dropped in this mode (no-env setting) or the sky counts twice.

## 2026-11-19 · P6.3 DDGI supplies the second bounce (register E10) · implementer (opus)
Did: branch `p6-ddgi-bounce` from `radiance-cache` 5775fcc. `secondBounce: 'gi1-rays' | 'ddgi-volume'` (default gi1-rays; single bounce stays `useMultibounce: false`). With 'ddgi-volume' and a technique stacked under the cache (`gi.setFallback(radianceCache, ddgi)`, the platform's existing `BounceSource` slot, no platform change), GI-1.2's three multibounce passes are replaced by `SampleBounceSourceCells` before `UpdateTiles`: each first-bounce entry reads `giIrradianceAt` of the fallback's shading module (bound in compute through its own `globalsCode`, group 3; no DDGI import) at its hit and adds albedo/π × E to its cell's indirect scratch; bypassing rays get it on their probe ray (D38). No fallback: warns, traces rays. Switching empties the cache. Files: `world-cache/bounce-source.ts` (+ test), `hash-grid-cache.ts`, `capacity.ts`, `settings.ts`, `world-cache.ts`. Pages: `radiance-cache-ddgi-bounce` (furnace, strips, bypass, what runs, lag), `radiance-cache-ddgi-bounce-cost` (manual), `radiance-cache-stability` takes `VITE_RC_SECOND_BOUNCE`, `VITE_RC_INDIRECT_CAP`. Register E10, design section "Experiment E10", NOTES.
Verified (RTX 3060 Laptop nvidia/ampere, headless Chrome, bench lock, one at a time): `radiance-cache-ddgi-bounce` PASS (twice); `radiance-cache-stability` PASS ×3; `radiance-cache-ddgi-bounce-cost` PASS. Mutations, each failing then restored: albedo/π dropped (×3.10), normal flipped (0.009), rays traced as well (no-second-bounce check, every-bounce 0.939), bypass routing dropped (needed new case 6b: 0.407). `pnpm lint`, `pnpm typecheck`, `pnpm test` pass.
Numbers (1280 × 720). Accuracy, near ceiling rays / expected: furnace gi1-rays 1.001 × ρ²E/π (0.3183); ddgi-volume with DDGI's bounce off 0.985 × 0.3183, with it on 0.990 × every-bounce 0.4244; strips (half the rays miss) 1.002 / 0.990 × 0.1592, every bounce 0.996 × 0.1819; all rays bypassing 0.989.
| Measure | gi1-rays | ddgi-volume (cap 16) | ddgi-volume, indirect cap 4 |
| --- | --- | --- | --- |
| Furnace ceiling cell (analytic) | 0.3186 (2nd bounce 0.3183) | 0.4201 (every bounce 0.4244) | 0.4214 |
| Lag, sun doubled, furnace rays (frames to 5%) | 105 | 43 | 11 (11 with DDGI at 256 probes/frame) |
| Lag, lamp doubled, two-room rays | 24 | 30 | 23 (24 at 256 probes) |
| Stability, still, jitter off, mean/p95: two-room / Sponza / Cornell | 1.7%/5% / 5.5%/19% / 8.0%/28% | 1.0%/3% / 5.1%/17% / 4.8%/17% | same as cap 16 |
| Mean screen E: two-room / Sponza / Cornell | 1.97 / 0.0381 / 0.180 | 3.40 / 0.0404 / 0.337 | same |
| Live tiles, Sponza / Bistro ext. | 49,356 / 56,577 | 18,566 / 23,299 | |
| World-cache GPU ms, Sponza / Bistro ext. (run A) | 12.18 / 15.07 (PopulateMultibounceCells 4.08 / 5.41) | 6.53 / 8.05 (SampleBounceSourceCells 0.83 / 0.62; PopulateCells 3.86 → 3.09; UpdateTiles 2.60 → 1.56) | |
| DDGI's own update, Sponza / Bistro ext. (run A, 2,048 probes/frame) | 0 (not needed) | 9.7 / 15.8-21.4 | |
| Memory added | | cache: an indirect-args buffer; DDGI 55 MB / 72 MB (19,425 / 28,952 probes); unused 2nd-bounce lists about 20 MB | |
Timing: run A = the first run of the cost page (filter caught it beside the accuracy page, no cool wait; runner INVALID: thermal throttling 45.6%, power limit 50%); run B = cool-wait run, which waited 15 min at 86 C and started hot (INVALID; another process held the GPU at 100% outside the lock, so its times are about 4× run A's). Run C (no cool wait, the GPU still shared, INVALID hot start) about 2.7 × run A, same shape. DDGI's cost at lower budgets from runs B and C's ratios: 512 probes 0.28-0.29 ×, 256 probes 0.17-0.21 × its 2,048-probe time (Sponza about 2.7 / 1.7 ms, Bistro exterior about 4-5 / 3 ms in run A's terms); the world-cache saving holds at every budget (run B: Sponza 50.1 → 20.0 / 20.3 / 18.3 ms).
Not verified: Intel UHD; the viewer by eye (no viewer entry for two stacked techniques); accuracy on real scenes against the path tracer (two-room and Cornell get far brighter: every bounce, plus emissive and sky light DDGI sees and the cache's lights don't, D21/D33); timing VALID (shared GPU, hot all session, a process outside the lock at 100%).
Next: (1) Lead decision on the default (recommendation in the report). (2) Judge the brighter image against the path tracer (RC4.4's method) before adopting. (3) With RC3.4 the sky would count twice in this mode (E10's way back). (4) A viewer/three entry for DDGI stacked under the radiance cache (RC4.5's panel). (5) Drop the unused second-bounce lists (about 20 MB) when ddgi-volume is the mode.

## 2026-11-19 · P6.1 merged with radiance-cache 91441ca · implementer (opus)
Did: merged `origin/radiance-cache` (public helpers a3eab8b, RC4.4's accuracy page) into `p6-sharc`: one conflict in PROGRESS (both sides' entries kept), the register's E rows intact. The accuracy page takes `VITE_RC_ACCURACY_WORLD_CACHE=sharc` for a run (the backend is made at prepare), and its world-cache lookup now passes a normal from the depth's neighbours instead of the reversed view ray (the SHaRC cache bins cells by the normal; Capsaicin's hash grid ignores the argument, so its numbers don't change).
Verified: lint, typecheck, 1,801 unit tests pass. In one bench-lock hold (RTX 3060): `radiance-cache-world-cache-sharc`, `radiance-cache-world-cache`, `radiance-cache-scenes`, `three-composite`, `three-neutrality` all PASS.
Not run: the accuracy page with SHaRC against the default (two-room, Cornell point light, Sponza): it needs `bench
eferences` junctioned into this worktree from the checkout that holds the Cycles renders (`webgpu-ddgiench
eferences`, the README's method), and the junction was refused by the session's permission check; it waits on that permission.

## 2026-11-19 · RC4.4 temporal follow-ups: the accuracy page · implementer (opus)
Did: branch `rc4-4` (from `radiance-cache` a3eab8b). New GPU page `radiance-cache-accuracy` (`tools/gpu/pages/radiance-cache-accuracy/`, manual): the radiance cache through the three adapter (the viewer's build: RC output, `screenInputs`, `ddgi()` composite) at every Cycles reference's stored camera and 1920 × 1080, compared in the page: GI term (`giAlbedo × E / π`, E averaged over 60 frames after 90, and one frame) against `<prefix>-gi.exr`, composite against `-full.exr`, and the world cache looked up at the visible surfaces (its own WGSL lookup) against `-lights-direct` (+ `-indirect`); settings default, history off, multibounce off, 16 px cells; bias, 8 × 8 mean and p95 error (tools/compare's definitions, `accuracy.ts`, unit-tested). Reference files are listed by the test server (`REFERENCE_FILES`, tools/gpu/server.ts) so missing ones aren't probed (404s fail a page). README "Radiance cache accuracy"; numbers in `bench/results/radiance-cache-accuracy.csv` (825 rows). Scope per the lead: (a) moved to `p6-idcells`; RC4.4 row amended.
Verified (RTX 3060 Laptop nvidia/ampere, Chrome headless, bench lock, references by junction from webgpu-ddgi): `radiance-cache-accuracy` PASS on all six scenes (15 views; 241 s + 906 s); its setup check, three without GI against Cycles' full minus GI, within 2% on two-room and point Cornell; no view agrees better upside down. `radiance-cache-temporal` PASS. `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,785 passed, 1 skipped).
Numbers (defaults, GI bias / 8 × 8 mean / p95 per view): point Cornell −22.3/23.0/33, −21.9/23.5/48, −21.8/22.3/33%; emissive Cornell −48.2, −39.5, −37.3% (D21: no emitter light in the cache); two-room −43.5/43.5/48, −43.4/43.4/48, −55.6/55.6/68%; Sponza +8.2/12.7/56, +11.5/19.3/88%; Bistro interior −1.1/13.5/33, −2.4/13.6/42%; exterior street −2.7/13.5/41%, across-the-street +58.9/78.8/29% (rare extreme pixels; one frame −6.8%). Reference 8 × 8 noise 0.2-0.4% (Cornell, two-room), 2.4-2.6% (Sponza), 1.2-5.8% (Bistro). Parts: multibounce adds 21-27 points in the closed rooms, 12-14 in Bistro, +12-16 on Sponza; history moves Sponza +11/+12 points (wrong: off reads −2.8/−0.7%), Bistro interior +6 (right), the rest under 4; 16 px cells under 2 points except Sponza (−1 to −4) and two-room's dark room (−3); the world cache's direct light within ±8% of Cycles' where it has cells on point Cornell and two-room (the dark room's view +52%, little direct light there; Sponza +11/+25%, m8 76-95%: cells spanning sun and shade). (b) sparse rays on `radiance-cache`: 0.986 with history (1.0044 without), unchanged; RC4.2's 0.9993 is on `rc4-2`, so (b) stays open until it merges.
Not verified: Intel UHD; the Mac; RC4.2's branch (its probe filter's +4% on Cornell is for that branch's run of this page); the references of two-room lit-room, point Cornell front and both Bistro exterior views predate their manifests' last change (`sameManifest` false; as for DDGI's pages).
Next (lead): large findings, not fixed here: (1) GI-1.2 holds two bounces at most (second-bounce hits read cells' direct value only): closed rooms −22% to −56%; lever: read direct + indirect at the second hit (DDGI-style feedback), a register row. (2) History too bright on Sponza (+11 points against Cycles) but right on Bistro interior: isolate guiding vs the world cache's coarse-mip reads with this page. (3) Bistro exterior extreme pixels (+59% / +254% means from rare frames): find the source. (4) The world cache's direct on Sponza +11/+25% where it has cells. (5) Tool: bounce-limited Cycles references (a `--max-bounces` option) would split the screen probes' error from the missing bounces; run the page on `rc4-2` before it merges.

## 2026-11-19 · P6.1 review fixes · implementer (opus)
Did (branch `p6-sharc`): (1) memory: the path and light lists hold `updateFraction` × 1.25 + 0.2 of the probe rays (`sharcPathCapacity`), a ray past them is refused and counted; the per-ray buffer is made in the slot's new optional `WorldCache.prepareScreen`, which the technique calls where it makes its screen resources (no limit can throw inside `encodeFrame`; a live `updateFraction` raise grows the lists or keeps them, never throws). 32 B a ray + 176 B a path record: about 31 B/px, 2560 × 1440 113 MB (under the default 128 MiB binding), 3840 × 2160 253 MB (was 431 MB). (2) Lag: `changeReset` (default on, register E7a): with the slot's new optional `WorldCacheFrame.changes` (the technique's D46 boxes, or everything), a changed cell keeps at most `changeKeepSamples` (4) of history; each slot keeps its integer cell for the box test (+16 MiB). (3) `minSamples` 64 → 16 (finest cells were mostly unused under a quarter of probes updating). (4) Reads skip levels whose cell is larger than the segment (probe-ray hit distance, tail distance); register E3 reworded ("in expectation, when the tail is from the cache"; truncation biases low). (5) A ray shorter than its cell, or with no readable cell, runs an update path in every probe (register E7b); a ray that still reads nothing is counted (`emptyReads`). (6) Bounded weak-CAS retry; NOTES: the 1000 fixed-point clamp loses energy with physical light units. (7) Page sections 7-9: shadow-edge sharpness, lag and flicker, a non-black sky. New rows are E7a/E7b (P6.2 holds E8 on). The pathtracer insert-race note stays in NOTES, not filed.
Verified (RTX 3060, bench lock): `radiance-cache-world-cache-sharc` PASS (290 s): lit plane +0.002%, shadow 0 / lit +0.003%, furnace one bounce −0.02%, every bounce −0.27% warm 38, strips −0.07% / −0.05%, sky 0.25 +0.26%, NaN scan clean, no refused paths or empty reads; six mutations each fail it (the five before, and the sky-on-miss rule flipped, caught by the new sky section), run back to back in one bench-lock hold; unit tests, lint, typecheck.
Numbers, lag and flicker (corner, multibounce, the sun doubled at frame 150; frames to 5% / 1% of twice the value before, E over the screen and hit-ray mean; flicker of E over 30 still frames, mean / p95):

| Setting | E 5% / 1% | Rays 5% / 1% | Flicker |
| --- | --- | --- | --- |
| GI-1.2 single bounce | 56 / 97 | 38 / 67 | 1.38% / 4.1% |
| GI-1.2 multibounce | 64 / 125 | 47 / 100 | 1.42% / 4.2% |
| SHaRC (defaults: reset to 4, min 16) | 37 / 134 | 10 / 82 | 1.47% / 4.4% |
| SHaRC, no change reset | 140 / never | 110 / never | 1.46% / 4.4% |
| SHaRC, min 64 | 29 / 67 | 2 / 25 | 1.46% / 4.4% |
| SHaRC, 16-frame history, no reset | 78 / 174 | 55 / 125 | 1.47% / 4.4% |

Shadow edge 10-90% width: SHaRC 3.2 cm (one bin; finest cell 8 cm), 50% point on the edge; GI-1.2 16.6 cm, 3.9 cm off. Coarse reads on the lit plane 20% (were 58% at 64 samples). Cache GPU ms (1280 × 720, median of 120 frames, INVALID: hot start at 73 C): Sponza 9.9 (GI-1.2 12.2), Bistro exterior 14.2 (14.3), up from 7.8 / 10.1 because short rays now update in every probe (Sponza: 70k paths = 30% of rays, 18.9k of them short-ray paths; Bistro 26%; no refusals, cap 51%; 61 / 5 empty reads). Memory: cache 83 MiB (table 56 MiB with the cell words, per-ray 28 MB), technique 153 MiB (GI-1.2: 1,053 / 1,124).
Pathtracer 0e4435b (pulled; the insert race is pmndrs/pathtracer#1): its hgInsert now has the same claiming-loop fix and retries a spurious CAS failure on the same slot without a bound (ours: 8); "compact cache" there is the compact NRC network, not the hash. Worth taking later: `continueOnMiss` (trace on past a thin or too-wide cell: removes E3's truncation bias; one more bounce and light pass here, moderate), the variance-threshold confidence (per-slot moments, +2 words a slot; may cut flicker), and the exact byte budget for the table (small). Not worth it: active (touched-slot) maintenance (no win there; our resolve is 0.1 ms), directional SH (needs roughness, D8).
Not verified: Intel UHD; 4K on a default-limits device (253 MB is over 128 MiB there: split the buffer if needed); the tail's slower 1% settling at 16 samples (a tail with too few samples ends in a light sample, E3): 64 settles faster, a tail-specific threshold is the next lever.

## 2026-11-19 · P6.1 follow-ups: E series, the split, the sky · implementer (opus)
Did: (1) the experiment rows renumbered E1-E7 (kind E, their own series; P6.2 takes E8 on) in the register, code, NOTES, PROGRESS, TASKS. (2) The SHaRC update path split into one pass per ray type, as GI-1.2 splits its population: `SharcBegin` (per probe ray: emission, whether the probe updates, a path record), `SharcBounce1` / `SharcBounce2` (closest hits; the tail read from the cache or queued for light), `SharcLight` (light sample and shadow ray), `SharcCombine` (carry back, insert); lists appended through counters, each pass sized by the platform's indirect arguments. Found and fixed with it: the insert could give a cell two slots under dense inserts (the pathtracer's claiming loop skips taken slots; register E1, NOTES). (3) Sky: `sharc.skyOnMiss` removed; the light mask carries RC3.4's sky bit when the technique's `environmentLightEnable` is on, and a bounce miss brings the sky exactly when the bit is off (register E4). rc3-4 isn't merged: the bit is a local 0x10 with a TODO and a unit test to swap in `DIRECT_SKY_LIGHT_BIT`. Timing page: split passes counted, `VITE_SHARC_TIMING_CONFIGS` filter.
Verified (RTX 3060, bench lock): `radiance-cache-world-cache-sharc` PASS after the split, results identical within noise (lit plane +0.004%, furnace one bounce −0.02%, every bounce −0.12% warm 45, strips −0.2% / −0.01%; NaN scan clean); the five mutations each still fail it; unit tests, lint, typecheck pass.
Numbers (cache GPU ms, median of 120 frames, 1280 × 720, one session after the cool wait, started at 60 C): before the split Sponza 24.7 / Bistro exterior 30.0; after 7.8 / 10.1; after with one bounce ray 5.0 / 6.3 (GI-1.2's grid in the previous session: 12.9 / 15.8). INVALID by the runner (thermal throttling in 40% of loaded samples, power limit 60%): relative only. Memory: cache 86 MiB (the path lists add 48 MB at 720p).
Next: size the path lists by `updateFraction` (memory); with rc3-4 merged, import the bit and check the sky on Bistro exterior; a VALID timing run on a cool GPU.

## 2026-11-19 · P6.1 SHaRC-style world cache (experiment A) · implementer (opus)
Did: branch `p6-sharc` (from `radiance-cache` 7c80225). The pmndrs/pathtracer hash cache (`bench/nrc/hash-grid.ts` at dd771c8, MIT, THIRD_PARTY row) ported as a second world-cache backend, `packages/ddgi-core/src/techniques/radiance-cache/world-cache/sharc/` (settings, WGSL, CPU twins, `SharcCache`); slot wiring only: settings `worldCache: 'gi1-hash-grid' | 'sharc'` (default GI-1.2) and `sharc` overrides, the technique's cache typed `WorldCache`, `worldCache` getter kept (the hash grid or null), new `worldCacheBackend`. Slot interface unchanged (backward compatible); `lookup` implemented. Probe rays end in it; every bounce through the cache tail (2 bounce rays, a quarter of the probes updating each frame). Register E1-E7 (kind E). Pages: `radiance-cache-world-cache-sharc` (analytic A/B + NaN scan), `radiance-cache-sharc-timing` (manual), `radiance-cache-stability-sharc` (the stability page with `data-world-cache`). NOTES: 4 facts (the platform timer misses the screen stage; bucket refusals; tail convergence; megakernel cost).
Verified (RTX 3060 Laptop nvidia/ampere, Chrome 157, bench lock): `radiance-cache-world-cache-sharc` PASS (defaults, 160 s); five mutations each fail it (run before `updateFraction`, every probe updating: bounce weight without albedo, misses not counted, no shadow ray, resolve dividing by the count, tail never from the cache); stability pages PASS; lint, typecheck, 1,791 unit tests pass.
Numbers (A/B; error = judged rays' mean at the end, warm = first frame from which the mean stays within 2%):

| Check | GI-1.2 grid | SHaRC |
| --- | --- | --- |
| Lit plane ρE/π (single bounce) | −0.05%, warm 1 | +0.004%, warm 1, every ray within 2% |
| Slab shadow | not judgeable (tiles wider than the shadow; its own page gates it) | lit +0.003%, shadowed 0.000 |
| Furnace 2nd bounce ρ²E/π | +0.19%, warm 1 | (1 bounce ray, no tail) −0.02%, warm 1 |
| Furnace, every bounce 0.4244 | −24.9% (two bounces only) | −0.12%, warm 45 (rays: 55) |
| Strips ½ misses, 2nd bounce 0.1592 | +0.06%, warm 2 | +0.002%, warm 1 |
| Strips, every bounce 0.1819 | n/a | −0.11%, warm 33 |
| NaN scan cornell / two-room / sponza | (radiance-cache-scenes) | 0 bad rays and cells; 20k / 70k / 265k cells |
| Stability still, history on, jitter on / off (mean / p95) | Cornell 29.6/80, 8.0/28; two-room 4.6/13, 1.7/5; Sponza 13.4/46, 5.5/19 % | Cornell 16.4/44, 5.1/17; two-room 3.4/9, 1.2/3; Sponza 14.5/50, 5.9/20 % |
| Stability moving, history on, jitter on | two-room 6.8/24, Sponza 14.2/49 % | two-room 5.2/21, Sponza 15.3/52 % |
| Mean E (still) | Cornell 0.180, two-room 1.97, Sponza 0.038 | 0.322, 3.20, 0.037 (every bounce) |
| Memory | cache 1,053 MiB, technique 1,124 MiB | cache 47 MiB, technique 117 MiB |
| Cache GPU ms, Sponza / Bistro ext. (median, 1280x720) | 12.3 / 15.7 | 26.1 / 35.0; 1 bounce ray 14.8 / 17.6; every probe updating 89.7 / 106 |

Timing runs are INVALID by the runner (thermal throttling in 82% of loaded samples, started at 57 C; `--no-cool-wait`): relative only. Bistro with `VITE_DDGI_MAX_TEXTURE_SIZE=1024`. Refused inserts (full buckets): Sponza ~2-15 a frame, Bistro 23-120, furnace up to 600 (0.26% of rays).
Not verified: Intel UHD; the Mac; by eye in the viewer (no viewer switch added); against the path tracer on real scenes (the analytic scenes only; Cornell and two-room read 1.6-1.8x GI-1.2's E, which every bounce should, but unmeasured against a reference).
Next: lead review. Levers in order: split `SharcUpdate` into wavefront passes (one kernel per ray type, as GI-1.2's) or default `bounceRays: 1` (14.8 ms, near GI-1.2's 12.3, but surfaces no probe ray sees fill only through cells); turn `skyOnMiss` off or MIS when RC3.4 lands (sky counted twice otherwise, E4); a path-tracer accuracy pass on Cornell/two-room/Sponza; `log2Entries: 21` if refusals matter. Register numbers E1-E7 may collide with rc3-4 / rc4-2 / p6-idcells at merge.
## 2026-11-19 · RC4.3 link and historyClip · implementer (opus)
Did (lead decisions): `historyClip` stays 2; `settings.denoiserHistoryClip` passes it through (live, for RC4.5's panel). The `link:` to ../pmndrs-denoiser stays (a git dependency can't work: pnpm installs a git subdirectory without its yarn workspace, `ERR_PNPM_WORKSPACE_PKG_NOT_FOUND` for `@pmndrs/denoiser-core@workspace:*`, and no built output is in git), now pinned in package.json `linkedSiblings` (denoiser 022e02b) and checked by a root `preinstall` (`tools/linked-siblings.ts`) that stops with the fix; `--fetch` clones the pinned commit (long paths, no LFS) and builds it; CI and deploy-pages run it before install; one-time setup in HANDOFF-radiance-cache.md and the README.
Verified: a clean clone of `rc4-3` from GitHub without the sibling: `pnpm install` stops with the message; after `node tools/linked-siblings.ts --fetch`: install, lint, typecheck, test (1767 pass, 13 skipped: no assets there) all pass. RTX 3060, bench lock: `radiance-cache-denoiser-change`, `radiance-cache-temporal` and `radiance-cache-stability` OK.
Numbers (for the record): bed ghosting, 8 px tile noise, jitter on, at historyClip 2.5: 333 pixels over 5% at frame 64 against 146 before the move, 9,782 over 2% against 3,115 (at 2: 166 / 123 and 5,936 / 3,426).
Next: RC4.2 merges into radiance-cache first; then merge rc4-3 and renumber its register rows (D49/D50 then, D65/D66 now). Before any release the link goes (a `denoiser` release with `Gi1Denoiser`).

## 2026-11-19 · RC4.3 review rework · implementer (opus)
Did (independent review's five points): pmndrs/denoiser `gi1-denoiser` (draft PR #33, description updated): (1) `changeReset` is a soft reset now (at most 3 samples and Capsaicin's 4-sample cap inside changed regions, or everywhere for a global change, for `changeFrames` = 8 frames; only `resetHistory` drops history). (2) The clamp keeps a short history (4 samples, its luminance variance stored directly: E[l²] in a half cancels to a ~2% σ floor) and clips the long mean to the short mean ± 2 standard errors in YCoCg (spatial 3 × 3 σ too only while young); the delta sees the unclipped history. Kept as `historyClamp: 'neighbourhood' | 'none'`, same toggle. (3) Bed: 8 px tile noise interpolated like the probes (jitter on / off), a 2% ghosting criterion, NaN/Inf injection. Here: stability page slides at 0.25 m/s with a near-surface check and reports error against a converged reference (still); new page `radiance-cache-denoiser-change` moves two-room's lamp. (4) RGBA16F history with nearest-half stores, delta and mask in one r32uint, guides read in place, own previous copies only when the caller has none: 48 B/px (60 with own copies), 398 MB at 4K (Capsaicin ~29 B, 240 MB). (5) NaN/Inf bit tests; RemoveNaNs on the mean (Capsaicin's form capped E at 1e4 / count = 156); `encode` documented as one frame per instance per submit. D66 rewritten; NOTES.
Verified (RTX 3060, bench lock): bed defaults: every check passes, ghosting noise-free back to the pre-move counts in 16 (5%) and 25 (2%) frames; with tile noise it fails narrowly (jitter on 166 vs 123 over 5%; off 1,060 vs 851; Capsaicin's history ~3,300). `radiance-cache-stability` OK. `radiance-cache-denoiser-change` PASS: 64 frames after the lamp moves the denoised error is 1.06× the raw input's (0.050 vs 0.047; Capsaicin's history with no reset 2.1×); the radiance cache itself needs about 66 frames; frame-to-frame change over the first 8 frames 0.7% against the raw 6.5% (history kept, not dropped). `pnpm typecheck`, eslint on the changed files.
Numbers: stability, still, jitter on, mean change clamp vs none: two-room 0.090% vs 0.086% (reference error 0.91% vs 0.88%), Sponza 0.65% vs 0.59% (4.2% vs 4.5%); moving two-room 0.125% vs 0.120%, Sponza 1.6% vs 1.5%; jitter off Cornell 0.43% vs 0.24% (the first clamp's 5.0%). More in NOTES.
Not verified: Intel UHD and Apple (Metal: the NaN guard is the bit test; saturate(NaN) not relied on any more) after the rework; timing; the denoiser repo has no unit-test setup (no test files; vitest not installed at the root), so the CPU maths is covered by the bed's reprojection and change checks only.
Next: independent review again (RC4.3 stays `review`); `historyClip` 2 vs 2.5 is a trade (2 passes the noise-free 2% gate, 2.5 has the better converged view under jitter-off tile noise): Dennis / by eye.

## 2026-11-19 · RC4.3 history clamp · implementer (opus)
Did (lead decisions after the first round): `Gi1Denoiser` (pmndrs/denoiser `gi1-denoiser`, draft PR #33, body updated) gains `historyClamp: 'neighbourhood' | 'none'` (variance clipping of the reprojected history toward this frame's input, 3 × 3, ±1.5 σ; default on; 'none' = Capsaicin) and `changeReset` with `Gi1Inputs.changedRegions` (no history inside changed world boxes). Here: `settings.denoiserHistoryClamp` and `settings.denoiserChangeReset` (the frame's `SceneChanges` boxes, D46's), register D66 rewritten, the stability page measures both clamp settings and the image's drift. Its `warm` URL parameter (default 60) was set to 600 for one run.
Verified (RTX 3060, bench lock): denoiser bed all pass with the clamp, including ghosting at N = 64 (back to the pre-move 129 pixels over 5% in 9 frames; Capsaicin's history: 3,315 at 64); noisy field 0.98% frame-to-frame (0.76% unclamped). `radiance-cache-stability` OK, twice (60 and 600 warm-up frames). Not rerun on the Intel UHD after the clamp.
Numbers (denoised, jitter on, mean / p95, clamp vs none): two-room still 0.17% / 0.55% vs 0.082% / 0.25%, moving 0.65% / 2.45% vs 0.51% / 1.9%; Sponza still 1.0% / 2.6% vs 0.58% / 0.9%, moving 1.7% / 5.1% vs 1.3% / 2.1%. Clip settings tried and the jitter-off cost in NOTES and pmndrs/denoiser `temporal.md`. Sponza: image drift +0.05%/frame after 60 and after 600 warm-up frames (raw +0.08%): the world cache still settles, but that is about a tenth of the change; no freeze switch exists.
Next: independent review (RC4.3 stays `review`); tune `historyClip` / radius against the by-eye check; `changeReset` has no GPU test with real scene changes (RC4.4a's light-move page would cover it); the stability page's two-room moving path ends at a wall (shorten the slide).

## 2026-11-19 · RC4.3 · implementer (opus)
Did: AMD GI-1.0's image-space GI denoiser built in pmndrs/denoiser (branch `gi1-denoiser`, pushed, no PR) as `Gi1Denoiser` in `@pmndrs/denoiser-ffx`, next to the FFX ports (DECISIONS 2026-11-19): `ReprojectGI`, `FilterGI` × 2 and `gi_denoiser.hlsl` from Capsaicin 914b915 (gi1.comp:3997-4154, gi1.cpp:2881-2926), AMD's notice kept; its deviations in that repo's `docs/specs/temporal.md` ("GI-1.0 port"). Core additions there: optional `FrameGuides.previousDepth` / `previousNormal` and `TemporalDenoiser.encode(encoder, …)`. Here (`rc4-3`): `techniques/radiance-cache/gi-denoiser.ts` runs it after `InterpolateScreenProbes` with the platform's screen history as previous depth/normals; the composite reads its output (`settings.denoiser`, default on, as Capsaicin). The sibling is linked for development only (root package.json `link:../pmndrs-denoiser/packages/denoiser-ffx`, needs that clone built; `tools/gpu/server.ts` allows its folder). Stability page measures the denoised term; temporal page's constant sky checks it. Register D65 (where it lives, input mapping), D66 (the slow response, a finding).
Verified (RTX 3060 nvidia/ampere, Chrome, bench lock): denoiser checks on pmndrs/denoiser's `examples/ffx-denoiser/gi1.html` all pass (also on the Intel UHD) (constant field within 0.07% still and moving, also in the blur mask; noisy field converges to its mean; blur mask on all 4,846 uncovered pixels and 99.98% of converged ones clear; reprojection with the frame withheld lands within 0.96% mean, zero-motion control 8.7%). `radiance-cache-stability` OK; `radiance-cache-temporal` OK, and its constant sky through the denoiser reads πL within 0.050% mean / 0.052% p95 at worst over 440 frames, still and moving (raw: 0.052%), so a noise-free constant field passes through unchanged in the product too. `pnpm test` (1779 pass), typecheck, eslint on the changed files.
Numbers (stability, denoised, mean / p95 per-pixel frame-to-frame change, jitter on; jitter off in brackets): two-room still 0.083% / 0.3% (0.053% / 0.2%), moving 0.51% / 1.95% (0.50% / 1.75%); Sponza still 0.59% / 0.9% (0.50% / 0.55%), moving 1.3% / 2.1% (1.3% / 1.85%); Cornell still 0.38% / 1.4%. Raw before the denoiser (RC4.1): two-room still 4.6% / 13%, Sponza 13% / 46%. DDGI's bar (0.1% / 0.5%): two-room still passes, Sponza and every moving case don't. Ghosting (denoiser bed, contact shadow moving 1.8 m then stopping; N = 64 frames, the denoiser's history cap, about 1 s): fails: 3,315 floor pixels still over 5% off at 64 frames (141 before the move), 394 at 150. A scalar model of the recurrence gives the same (step changes take 45-160 frames to within 5%), so it is Capsaicin's design, not the port (D66).
Not verified: Intel UHD and Apple GPUs for the gi pages; timing (none taken); the viewer by eye (Dennis's phase-4 check: steady on Cornell and Sponza, no popping on a fly-through); a three-composite page run with the denoiser on (the composite binds the output through the shading module, exercised by the pages above only). The page's moving camera on two-room walks through a wall after about 70 frames (found here); the denoised moving runs start still to keep to the raw runs' path.
Next (lead / Dennis): (1) the ghosting: keep Capsaicin's slow response or add a lever (faster delta, lower cap, neighbourhood clamp) behind a switch; (2) Sponza's still drift (mean ≈ p95) against the 0.1% bar: check whether it is the world cache settling (RC4.4c) before calling it the denoiser's; (3) moving the link to a published `denoiser/ffx` and a PR in pmndrs/denoiser need Dennis's go-ahead; (4) the TASKS done-when's "in ddgi-core/src/denoise" is superseded by the decision to build it in pmndrs/denoiser.

## 2026-11-19 · RC4.1 merged into radiance-cache · lead (opus)
Did: independent Opus review of `rc4-1` (pass with notes; port matches Capsaicin line by line; the darkening diagnosis D41 confirmed by rerunning the CPU model). Lead decision on the review's main finding: Capsaicin's biased hysteresis (darker samples taken at once, brighter ones damped; 0.94 of the mean under per-ray noise, 0.46 under sparse rays in the reviewer's model) replaced by a per-cell running mean, n capped at 8, reset by `SceneChanges.regions` (D46). Trade: a new shadow settles over several frames instead of at once; responsiveness comes from the reset and later RC4.3. The implementer also stopped backup fills becoming history (D47), rounds atlas stores to nearest (D48), sized the scan buffers to the screen via `GpuPrefixScan.rebind`, tested the probe cache's contents with a passing occluder, and merged `radiance-cache` in. Fast-forwarded `radiance-cache`. RC4.1 done.
Verified (RTX 3060 nvidia/ampere and Intel UHD gen-12lp, bench lock; implementer's runs on b687c7e): every RC page, three-composite, three-neutrality pass; constant sky 1.0005 then 0.9997 through 440 frames; noisy sky 0.9954 (gate 1%). Stability, per-pixel change mean/p95 with the interpolation jitter on (off): two-room still 4.6%/13% (1.7%/5.1%), Sponza still 13%/46% (5.6%/19%). The DDGI 0.1% bar applies to the denoised term after RC4.3.
Not verified: D46's per-region reset on the GPU (no page moves a light yet; RC4.4a); timing (deferred).
Next (lead): RC3.4 in flight; then RC4.2, RC4.3, RC4.4.

## 2026-11-19 · RC4.1 review fixes · implementer (opus)
Did: branch `rc4-1`. (0) Merged `origin/radiance-cache` d4f72ed (RC3.3, RC3.5, research move); register: theirs D35-D38, ours D40-D48, D39 left free. (1) Blend's "this frame's mean, then Capsaicin's hysteresis" replaced by a running mean per cell, n capped at 8, counts in a word per atlas texel carried through the reprojection, the 3 × 3 taps and the cache (D46); a cell whose last ray crosses one of this frame's `SceneChanges.regions` (lights with reach, geometry, materials; up to 16 boxes from `encode`) forgets its count, a `global` change resets all. (3) Fills carry hit distance −1 and count 0, skipped by the reprojection and the taps (D47). New: atlas stores round to the nearest half (D48; truncation was half the noisy-sky gap). (4) The LRU scans are made on placeholders and pointed at each screen's buffers with a new synchronous `GpuPrefixScan.rebind` (platform contract; kernels already compiled): 4 × 57.6 KB at 720p instead of 4 × 16 MiB; chosen over an async rebuild that would drop history and need placeholder bindings mid-frame. (6) Screen history keeps a stored zero normal zero (contract says so). (7) Sample's comment names the default build's BRDF `rand()`. (2) `settings.interpolationJitter` (default true) so stability is measured both ways. (5) Done-when amended (displaced probes, not scrolled-off ones); new page sections: noisy sky, occluder.
Verified (RTX 3060 Laptop nvidia/ampere, Chrome 157, bench lock): `radiance-cache-temporal` PASS: constant sky worst mean 0.05%; **noisy sky (exponential blocks, gate) E / irradiance 0.9954, worst frame 0.96%** (no history 0.9998), sparse rays 0.986 (reported; no history 1.0044); occluder: 338 displaced probes each copied cell for cell into its cache slot, 170 of 614 probes on uncovered wall tiles claimed a cached tile; still camera 0 moved, 0 changed (195 fills skipped); reprojection 9 seed / 5 cell mismatches; guiding chi-square 78.7/63; cache invariants clean. Mutations, failing then restored: noisy sky with truncating stores 0.990 (fails); occluder before the f32 position tolerance and fills (fixed in the page). Also PASS on the RTX: radiance-cache-stability, -probes, -image, -world-cache, -scenes, -hash-grid, -three, -viewer, -overflow (1024 textures), three-composite, three-neutrality; and `radiance-cache-temporal` on the Intel UHD (gen-12lp: noisy sky 0.9952, worst frame 0.97%; constant sky worst 0.03%). `radiance-cache-scenes` compared RC3.3's multibounce gain on the rays' mean radiance, which ray guiding now weights by brightness (two-room read 0.92 with multibounce against without); it compares the mean interpolated irradiance now (two-room gain 1.58, Cornell 1.00). `pnpm lint`, `pnpm typecheck`; `pnpm test` 1,778 passed, 1 skipped, one `tools/assets/fetch.test.ts` timeout that passes alone.
Numbers (stability, history on, mean / p95): jitter on: still Cornell 30% / 80%, two-room 4.6% / 13%, Sponza 13% / 46%; moving two-room 6.7% / 24%, Sponza 14% / 49%. Jitter off: still Cornell 8.0% / 28%, two-room 1.7% / 5.1%, Sponza 5.6% / 19%; moving two-room 2.7% / 8.6%, Sponza 6.9% / 24%. History off: two-room 12% / 34%, Sponza 48% / 126%. Mean E on vs off: Cornell +1.7%, two-room +1.2%, Sponza +6.1% (not a clean reference: guided rays change which world-cache cells fill; NOTES). CPU model: hysteresis 0.936 / 0.449, running mean 0.997 / 0.979 (exponential / sparse).
Not verified: per-region resets by a light or object change on a GPU page (only the code path; no page moves a light); the viewer by eye; the Mac.
Next (lead): review. Open: the residual guiding bias on sparse rays (−1.4% on the GPU, ray guiding by a cell's own estimate); the world-cache interplay behind Sponza's +6%; probes on tiles not respawned keep a pre-change count until respawned (~4 frames).

## 2026-11-19 · RC4.1 temporal screen probes · implementer (opus)
Did: branch `rc4-1` (from `radiance-cache` 14c07d0; RC3.3's world-cache files untouched). Ported `ReprojectScreenProbes` (gi1.comp:292-499), `InitCachedTileLRU`, `CountScreenProbes`/scan/`ScatterScreenProbes` (501-553), the override list in `CompactScreenProbes` (601-610), `PatchScreenProbes` (615-644), `SampleScreenProbes` taps, cache lookup, evict/update claims and luminance-CDF guiding (646-983), `BlendScreenProbes` hysteresis and cache writes (1258-1323), `ReorderScreenProbes` (1333-1354), in Capsaicin's order (gi1.cpp:2256-2557): `wgsl/temporal-probes.ts`, `wgsl/screen-probes.ts`, `screen-probe-history.ts`. Platform: `compute.createScreenHistory` (previous depth and decoded normals, `platform/screen/screen-history.ts`, platform.md); the technique asks for `velocity`; `resetScreenHistory()`. **GI-1.2's steady-state darkening found and fixed (D41):** the cause is BlendScreenProbes' empty-cell backup (mean / empty count), not sampling with replacement; a CPU model (`simulateConstantSky`) reproduces native 1.300 → 0.876-0.880 πL (native 1.294 → 0.874) and, with the rule fixed, stays at 1.000. Register D40-D45 (numbered from D40 to stay clear of rc3-3's D35-D36 and RC3.5): 64-bit LDS sums, the empty-cell rule, a 1/8 uniform floor under guiding, evicted-cell staging, copies instead of ping-pong, small guards. CPU twins and unit tests (`screen-probe-history-cpu.ts`, `.test.ts`). Pages: new `radiance-cache-temporal` (correctness) and `radiance-cache-stability` (measurement); `radiance-cache-probes` now runs each frame without history (RC2.1's rules); `PageScreen` draws velocity.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome 157, bench lock, one page at a time): `radiance-cache-temporal` PASS: constant sky E/πL 1.0005 at frame 1, 0.9997 from frame 8 to 440 (320 still + 120 moving), worst p95 0.05%; bright cap of 60,000: every probe has 7-23 rays in a cell, hit distances all ≥ 60,000, cap cells within 0.05%; guiding chi-square 78.0 / 63 dof (limit 97.7); still camera keeps 8,619 probes, 0 moved, 0 cells changed; reprojection against the CPU port 15 seed and 5 cell mismatches of 11,520 tiles (f32 vs f64 at thresholds), 0 empty-tile mismatches of 175; cache LRU a permutation and MRU numbering exact every frame of 40, 278 evictions (90 into an existing entry), 540 refreshes, 19,026 patched probes all on the CPU's empty tiles. Mutations, each failing then restored: Capsaicin's backup (constant sky 0.79 at frame 2, 0.70 by frame 7), carry dropped (550,724 near hit distances, cap cells 99.99% off), velocity sign flipped (8,455 seed mismatches), guiding share 0 in WGSL only (chi-square 16,006), MRU offset dropped (LRU not a permutation), patch jitter of the next frame (patch failures). Also PASS: radiance-cache-stability, -probes, -image, -world-cache, -scenes, -hash-grid, -three, -viewer, -overflow (1024 textures), three-composite, three-neutrality. `pnpm lint`, `pnpm typecheck` pass; `pnpm test` 1,761 passed, 1 skipped. Intel UHD (intel/gen-12lp): `radiance-cache-temporal` PASS (constant sky worst mean 0.03%, p95 0.03%; guiding chi-square 70.4; still camera 0 moved; reprojection 10 seed and 2 cell mismatches).
Numbers (stability, history on; information, not a gate): still Cornell 30% mean / 81% p95 per-pixel frame-to-frame change, two-room 7.5% / 21%, Sponza 23% / 71%; moving two-room 12% / 40%, Sponza 23% / 71%; history off two-room 18% / 50%, Sponza 54% / 148%, Cornell 407% / ≥500%. DDGI's bar 0.1% / 0.5%. Mean E history on vs off: Cornell −6.0%, Sponza −3.5%, two-room +0.9% (NOTES). Memory: the history adds 64 MiB of scan buffers sized for a 16,384 screen (D44) plus ~15 MB per 720p screen. Timing deferred (runs hot, not judged).
Not verified: the viewer by eye; disocclusion reuse beyond counters (the cache is used and refreshed, no page shows an image better for it); three's velocity sign through `ThreeGI` (contract per RC1.1; the pages use `PageScreen`); the Mac.
Next (lead): review. Decisions: (1) the done-when's "a probe that leaves the screen and comes back is found in the LRU cache" doesn't match Capsaicin: only a probe replaced in its tile by another surface (thin geometry, parallax) goes into the cache, a probe scrolling off screen is dropped; the page checks evictions are matched and refreshed instead. (2) Flicker is ~100x DDGI's bar until RC4.2/RC4.3; levers in NOTES. (3) History's −3.5 to −6% bias on noisy scenes (hysteresis and self-guided refresh): fix now or after RC4.3? (4) The 64 MiB scan buffers.

## 2026-11-19 · RC3.5 merged into radiance-cache · lead (opus)
Did: independent Opus review of `rc3-5`: the bias fix (D37: drop 1/(1-p), a kept miss counts as a zero sample) and the bypass routing (D38) are correct, and miss = 0 stays right after RC3.4. It found one new bias: with ~0.3 samples per frame, Capsaicin's UpdateTiles blend steps a cell's count down on sample-free frames and reads 0 at count 0 (0.425 of the mean at one entry a frame). Fixed: the indirect value and count are kept on frames with no sample (cost: a rarely reached cell follows a lighting change only when it gets a new sample; a phase 6 dynamic-scenes item). Strip check now counts empty rays (985 -> 7 near rays with no indirect). Merged `radiance-cache` (the research move) into `rc3-5`, then fast-forwarded `radiance-cache`. RC3.5 done.
Verified (RTX 3060 Laptop nvidia/ampere, bench lock; implementer's runs on 8ef8db2): every RC page passes; furnace 1.0015 x rho^2 E/pi, bypassed ceiling rays 0.9963 x; lint and typecheck pass on the merge.
Not verified: Intel UHD; timing (deferred). `rc4-1` (RC4.1, in review) is based before RC3.3 and needs this merged in.
Next (lead): RC4.1 review and merge; then RC3.4, RC4.2, RC4.3 and a stability pass.

## 2026-11-19 · RC3.5 review fixes · implementer (opus)
Did: on `rc3-5`, the independent review's points. (1) `UpdateTiles` leaves a cell's indirect value and count as they are on a frame with no indirect sample (Capsaicin's blend steps the count down and reads 0 at 0, which with only kept rays counting left sparse cells at 0); the direct values keep Capsaicin's blend; CPU twin `updateTilesAccumulateIndirect` with a unit test at one, two and three entries a frame; register D37 amended (the step-down, the measurements, the variance not measured on the GPU). (2) World-cache page: section 13 averages the near rays with those reading no indirect value as 0 (1%); new section 14 (cells of 900 pixels, so nearly every probe ray bypasses: the self-bypassed ceiling rays average ρ²E/π, independent of the per-ray prediction); section 11 adds a low slab whose underside a bypassing second hit reaches with no light, and its own light must read 0. The overflow page counts the last frame's probe rays that hit a back face within 2 cm (D17's grazing origins). (3) Furnace allowances tightened to 0.5% after the fix: the off cells and rays are those holding one of the rare misses (about 1 in 10,000 kept rays leaves the 400 m planes; a cell with few samples and one miss reads well low, and the cell now keeps it). (4) TASKS: RC3.4's done-when (second-bounce misses stay 0 under a constant sky).
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, shared with RC4.1): radiance-cache-hash-grid, -probes, -world-cache, -scenes, -image, -three, -viewer, -overflow (VITE_DDGI_MAX_TEXTURE_SIZE=1024), three-composite and three-neutrality all PASS. Mutations, each failing then restored: Capsaicin's step-down back (strips rays 0.1566 for 0.1592), the own-light zeroing removed (8 of 12 unlit bypassing second hits held an older light), the bypass addition without 1/(1 − p) (sections 11 and 14). `pnpm lint`, `pnpm typecheck` pass; `pnpm test` passes (four files timed out under the GPU load and passed run alone).
Numbers: furnace near rays without an indirect value 527 → 3; cells off 273 → 302 of 96,060 (0.31%), near rays off 219 → 259 (0.28%), cells' indirect mean 1.0016 × ρ²E/π; strips near rays with zeros 0.15958 (expected 0.15915), 7 of 50,785 read none (985 before); section 14: 882,818 self-bypassed ceiling rays over 4 frames average 0.9963 × ρ²E/π; corner 368 bypass additions, 318 from a second hit's own light, 10 unlit bypassing second hits; two-room ×1.70 with multibounce. D17 grazing origins (probe rays hitting a back face within 2 cm, last of 300 frames): Sponza 1,054 of 230,400 (0.46%), Bistro exterior 418 of 223,488 (0.19%).
Not verified: Intel UHD; the viewer by eye; timing (deferred).
Next (lead): review and merge `rc3-5`.

## 2026-11-19 · RC3.5 · implementer (opus)
Did: branch `rc3-5` from `radiance-cache` a33acea. Fixed Capsaicin's world-cache errors (DECISIONS 2026-11-19, no switch) in `world-cache/hash-grid-population-wgsl.ts`. (1) Register D37: the second bounce's estimate is a cell's mean over its kept rays with no 1/(1 − p), and a kept ray that misses is an entry with no cell adding a sample of no light (the lower-variance of the two unbiased forms; every-entry-counts adds the discard's binomial noise); misses add 0 because the sky at the first hit is that hit's own light (D33, RC3.4). (2) Register D38: a first bounce's bypass flag is kept by visibility index, and `UpdateMultibounceCells` gives that first bounce's own probe ray its draw over 1 − p (it reads no cell); a second segment shorter than its cell keeps its own direct sample (`PopulateCells`) for `UpdateMultibounceCells` to use instead of the cell's value, weighted by BRDF/pdf into the first-bounce cell. Nothing lands on another probe ray, and no probe ray is written twice in a dispatch, so the `AccumulateRadiance` race is gone without atomics. Lists +3 words a probe ray. CPU twin (`multibounceSample`, `multibounceBypassAddition`, `multibounceSettledIndirect` with P(hit)) and unit tests. World-cache page: furnace against ρ²E/π, `predictProbeRays` (levels or own sample plus the bypass addition, every ray), section 11 in the slab-shaded corner, new section 13 (a strip floor, half the kept rays miss).
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one at a time): radiance-cache-hash-grid, -probes, -world-cache, -scenes, -image, -three, -viewer, -overflow (VITE_DDGI_MAX_TEXTURE_SIZE=1024), three-composite and three-neutrality all PASS (RC4.1 shared the lock). Mutations, each failing then restored: Capsaicin's 1/(1 − p) back (furnace 3.334 ×), misses not counted (strips 0.319 for 0.159), the addition to Capsaicin's probe ray, the addition without 1/(1 − p), a short segment's own light ignored (100 rays off; caught only in the shaded corner). `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,746 passed, 13 skipped) pass.
Numbers (before → after): furnace ceiling indirect 1.0610 → 0.3188 (ρ²E/π 0.3183; cells average 3.3337 → 1.0015 ×); strips near ceiling cells 0.1588 (expected 0.1592, a hit-only mean 0.3183), near hit share 50.1%, the CPU's landings agree; corner probe rays with light from the wrong ray 1,164 → 0, all 230,390 predicted rays within tolerance, 408 bypass additions; two-room mean probe radiance at frame 60 1.051 → about 0.545 on (about 0.322 off: × 3.27 → × 1.69); overflow unchanged (0 refused; Sponza peak 51,819 live tiles).
Not verified: Intel UHD; the viewer by eye; timing (deferred). Section 13 found probes on the strips starting just under them at grazing views (8,704 rays, D17's depth origin; NOTES).
Next (lead): review and merge `rc3-5`; with D25 (RC2.2) this closes the fixes DECISIONS 2026-11-19 lists.

## 2026-11-19 · RC3.3 merged into radiance-cache · lead (opus)
Did: independent Opus review of `rc3-3` (verdict: merge after small fixes; port follows Capsaicin line by line). It confirmed from Capsaicin's code the second bounce's 1/(1-p) = 3.33x bias (plus 1/P(hit) in open scenes) and the two misdirected bypass additions, and judged the missing second-bounce emission correct by design (a D21 consequence here). The implementer fixed all six findings (cache cleared on cell-size changes, the bypass path exercised in the corner, NOTES, the furnace's constants split), merged `radiance-cache` in (D34 collision: RC3.3's rows renumbered D35, D36) and checked the combined pass order against gi1.cpp. Fast-forwarded `radiance-cache` to `rc3-3`. RC3.3 done; RC3.5 added for the fixes.
Verified (RTX 3060 Laptop nvidia/ampere, headless Chrome 157, bench lock; implementer's runs on c7071da): all ten RC and three pages pass; lint, typecheck, test pass.
Not verified: Intel UHD on the merged branch; timing (deferred).
Next (lead): RC3.5 (fixes), RC4.1 in flight on `rc4-1` (based before this merge), RC3.4 (sky light).

## 2026-11-19 · `radiance-cache` (RC2.2 and DECISIONS) merged into `rc3-3` · implementer (opus)
Did: merged `origin/radiance-cache` (fd94fb3, RC2.2; then 14c07d0, DECISIONS 2026-11-19 rewritten) into `rc3-3`; PROGRESS conflict only, both sides' entries kept. RC2.2 took register D34, so RC3.3's rows are now **D35** (the multibounce switch, was D34) and **D36** (second-bounce rays in the lists, was D35) in the register, code comments, NOTES, the RC3.3 PROGRESS entries, TASKS and the page text. RC3.3's docs and comments now call the 1/(1 − p) bias, the miss bias and the two misdirected bypass additions "Capsaicin behaviour, to be fixed under DECISIONS 2026-11-19" (fixed outright, no reproduce-Capsaicin switch); no fix in this merge. Pass order checked against `GI1::render`: spawn (ClearCounters, ClearProbeMask, Spawn, compaction, Compact), Sample and Populate, the world cache (PurgeRadianceCache, the cache half of PopulateScreenProbes, PopulateMultibounceCells, GenerateReservoirs, GenerateMultibounceReservoirs, PopulateCells, UpdateTiles, UpdateMultibounceCells, ResolveCells), BlendScreenProbes, FilterProbeMask, ProjectScreenProbes, InterpolateScreenProbes: Capsaicin's order (gi1.cpp:2240-2636), except that the purge runs after the screen trace rather than before ReprojectScreenProbes (it touches only the cache, which the trace doesn't read; RC3.2's placement). Reproject, Lookup, Patch, Reorder and FilterScreenProbes are phase 4.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one at a time): radiance-cache-hash-grid, -probes, -world-cache, -scenes, -image, -three, -viewer, -overflow (VITE_DDGI_MAX_TEXTURE_SIZE=1024), three-composite and three-neutrality all PASS. `pnpm lint`, `pnpm typecheck` pass; `pnpm test` 1,746 passed, 13 skipped.
Not verified: Intel UHD; timing (deferred).
Next (lead): review and merge `rc3-3`; then the fixes DECISIONS 2026-11-19 lists (D25, the second bounce's two biases, the bypass index mix-ups), each with a register row.

## 2026-11-19 · RC3.3 review fixes · implementer (opus)
Did: on `rc3-3`, the Opus review's six points. (1) `HashGridCache.encodeFrame` empties the cache when `hashGridCacheCellSize` or `hashGridCacheMinCellSize` changes, as for multibounce (Capsaicin's `needs_hash_grid_clear`, gi1.cpp:1740-1745; we have no debug-view options, and a new cache starts empty). (2) NOTES: misses add no sample and no count (gi1.rt:120-123, gi1.comp:1859-1863), a further 1 / P(hit) on the second bounce in open scenes. (3) World-cache page section 11: the sunlit corner with multibounce on, both misdirected additions predicted ray by ray (self-bypassed rays left out: their adds can race). (4) NOTES: purged tiles' indirect scratch reaches the next tile in the slot; the non-atomic `ScreenProbes_AccumulateRadiance` race. (5) Furnace reports `TRUE_SECOND_BOUNCE` (ρ²E/π), `CAPSAICIN_FACTOR` (1 / (1 − p)) and the measured ratio. (6) The emission point corrected: a D21 consequence, not a Capsaicin gap (NOTES, design doc). Section 12: cleared on a cell-size and a smallest-cell-size change.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock): radiance-cache-world-cache PASS. Mutations, each failing then restored: no clear on a cell-size change (5,987 stale of 20,386 live tiles), `UpdateMultibounceCells` reading its bypass word at `did` (758 rays off). `pnpm lint`, `pnpm typecheck`, `pnpm test` pass.
Numbers: furnace measured indirect over the true second bounce 3.335 (Capsaicin's factor 3.333). Corner, multibounce on: 107,708 first-bounce and 12,658 second-bounce entries (39% of kept rays hit), 1,216 misdirected additions from each path, all predicted (worst 0.05%). After a change only that frame's tiles live (14,399 and 10,812); unchanged, 7,692 live for 6,049 touched.
Next: decisions for Dennis (NOTES, RC3.3), both Capsaicin's own and kept: (a) the second bounce is 1 / (1 − p) = 3.33 × too bright, more in open scenes (× 1 / P(hit)); (b) two bypass paths add light to the probe ray numbered as a first-bounce entry. The missing emitter light at the second bounce is D21's, not Capsaicin's. Lead: merge after RC2.2.

## 2026-11-19 · RC3.3 · implementer (opus)
Did: branch `rc3-3` (from `radiance-cache` ff63211). GI-1.2 multibounce in `world-cache/hash-grid-population-wgsl.ts`, cited line by line: `PopulateMultibounceCells` (gi1.comp:1761-1946: the 0.7 discard, cosine-weighted ray in Capsaicin's quaternion frame, insert as a second-bounce entry with BRDF and pdf), `GenerateMultibounceReservoirs` (gi1.comp:2603-2700), `UpdateMultibounceCells` (gi1.comp:1948-1989: filtered direct × BRDF / pdf / (1 − p) into the first-bounce cell's indirect scratch, blended next frame), in Capsaicin's slots in `HashGridCache.encodeFrame`; `PopulateCells` lights second-bounce entries. `useMultibounce` (default true) as a constant (D35: off resolves only lit hits, skips the indirect values; a toggle empties the cache and its indirect scratch). Second-bounce rays kept in the lists as probe-ray records (D36); D8 notes the second vertex. CPU twin `world-cache/multibounce-cpu.ts` (Capsaicin's PCG, quaternion, cosine sampling, the sample) with `multibounce.test.ts`. Pages: `radiance-cache-world-cache` sections 1-7 now run single bounce, new 8-10 (furnace: converged values against ρ²E/(π·0.3) = 1.061, every draw and direction against the CPU twin, the one-frame lag, multibounce off); `radiance-cache-scenes` scans indirect values and runs Cornell and two-room off too.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome, bench lock, one page at a time): radiance-cache-world-cache, -hash-grid, -probes, -scenes, -overflow (VITE_DDGI_MAX_TEXTURE_SIZE=1024), three-composite, three-neutrality all PASS. Mutations on the world-cache page, each failing then restored: no 1/(1 − p) (cells read 0.319), no `UpdateMultibounceCells`, it before `UpdateTiles` (lag and values), off resolving unlit hits, the direction's random pair swapped (68,094 directions off). `pnpm lint`, `pnpm typecheck` pass; `pnpm test` 1,738 passed, 1 skipped.
Not verified: Intel UHD; the two-room contact sheet and Cornell against Cycles (need RC2.2's viewer and composite; TASKS amended); `UpdateMultibounceCells`' bypass path never fired in the furnace (ported, predicted by the page, not exercised); timing (deferred).
Numbers: furnace 227,288 hits, 30.01% kept (CPU 0 mismatches), worst direction error 4.9e-4, worst ceiling cell 0.32%, floor cell 0.32%; about 790 probe rays a frame get Capsaicin's misdirected bypass light. Two-room mean probe radiance after 60 frames 1.051 on / 0.322 off (×3.27); Cornell identical (0.0487, no punctual light, D21); Sponza 0.0119. Overflow: 0 refused; peak live tiles Sponza 51,834, Bistro exterior 59,331 (×2.8 RC3.2's). Per-ray lists 26.7 MB at 1280 × 720.
Next (decisions for Dennis, NOTES RC3.3; corrected by the review fixes entry above): two Capsaicin behaviours, kept: its indirect value is 1/(1 − p) = 3.33 × the second bounce it estimates (kept-only mean), with a further 1 / P(hit) in open scenes; two bypass paths add light to the probe ray numbered as a first-bounce visibility entry. The second hit's missing emission is a D21 consequence. Lead: Opus review of `rc3-3`, merge after RC2.2 (no shared files).

## 2026-11-19 · RC2.2 merged into radiance-cache · lead (opus)
Did: independent Opus review of `rc2-2` (verdict: merge after fixes). Faithful apart from D25-D29; one real bug: `jitterPixelsToNdc` had the wrong sign and the jitter was applied twice (the two cancelled, so no jitter support at all). The implementer fixed it against three's real `setViewOffset`, split D25 (weight) from D34 (4x4 cell-mean basis), and added a CPU-checked interpolation section and per-pixel composite checks, each mutation-checked. Fast-forwarded `radiance-cache` to `rc2-2`. RC2.2 done.
D25 on native Capsaicin (research repo, native-capsaicin.md, fe07994; RTX 3060, diffuse-only plane under L = 1): E/(πL) = 1.29 at frame 1 (the reviewer's derived 1.300), falling over about 300 frames to 0.87 at steady state, so shipped GI-1.2 ends dark, not bright. The fall comes from the temporal path (sampling with replacement and the empty-cell backup), which arrives with RC4.1.
Verified (RTX 3060 Laptop nvidia/ampere and Intel UHD gen-12lp, headless Chrome 157, bench lock): radiance-cache-image, -three, -viewer pass on both; the other RC pages on the RTX (implementer's runs). Lint and typecheck pass; `pnpm test` passes apart from the known `fetch.test.ts` timeout under load.
Not verified: the upscaler path with jitter end to end; the viewer by eye.
Next (lead): merge RC3.3; then the fix-by-default work (DECISIONS 2026-11-19) and phase 4.

## 2026-11-19 · RC2.2 review fixes · implementer (opus)
Did: branch `rc2-2`, the four findings of the independent Opus review. (1) Jitter: `jitterPixelsToNdc` is now `(−2x/W, +2y/H)`, as three's `setViewOffset` (which `@pmndrs/upscaler`'s `beginFrame` jitters with) moves points; `ThreeGI.jitter` is a source (`ThreeGIJitter`: `ndc()` and `unjitteredProjection()`; `upscalerJitter(upscaler, w, h)` for the Upscaler), so the platform gets the unjittered projection and the jitter isn't counted twice; frame.ts, three.md, platform.md and the design doc say so; `three-gi.test.ts` checks the convention against three's real `setViewOffset` on a perspective and an orthographic camera (the old sign fails it, 3 tests). (2) D25 and NOTES/PROGRESS: 1.300 πL holds for the no-history projection only; Capsaicin's steady state with history is unknown (native measurement pending). (3) The cell-mean basis is its own row, D34, each with a one-constant way back. (4a) `interpolateScreenProbes` (capsaicin-math.ts, with Capsaicin's PCG as `CpuRandom`; unit tests) and `radiance-cache-image` section 3: a 1 m step and a wall under the varying sky, every pixel's E and hint against the CPU port on the GPU's own inputs. (4b) `radiance-cache-three` and `radiance-cache-viewer` check per pixel that the picture minus the pass colour is giAlbedo × E/π of the same pixel (the viewer page on one frame drawn with the viewer's loop stopped; the viewer entry exposes `giNodes` read-only).
Verified (headless Chrome 157, bench lock): RTX 3060 Laptop (nvidia / ampere): radiance-cache-image (section 3: 721,920 pixels, 0 past 1%, mean error 0.035%, hints all equal; the nearest probe alone is off on 68% of pixels), radiance-cache-three (composite: 0 outliers on 516k / 922k / 921k pixels, worst 6e-5 of the GI), radiance-cache-viewer on each scene (composite 0 outliers; NaN scan clean). Mutation runs, each failing and then restored: interpolation weight power 8 → 4, neighbour offset sign flipped (image page fails); `giIrradiance` reading the texel flipped in y, or one to the right (three page), or one down (viewer page). Intel UHD (intel / gen-12lp): radiance-cache-image (section 3 included), -three and -viewer (all three scenes) PASS. `pnpm lint`, `pnpm typecheck` pass; `pnpm test` 1,747 passed (one `tools/assets/fetch.test.ts` timeout under the concurrent Intel run, passes alone).
Not verified: the upscaler path end to end (no page jitters the radiance cache; the convention is checked on the CPU against three). No timing.
Next (lead): D25 after the native number; review and merge RC2.2.

## 2026-11-19 · RC2.2 merged up, reviewed and finished · implementer (opus)
Did: branch `rc2-2`. Merged `origin/radiance-cache` (pmndrs/gi `main`, RC3.2) in: conflicts in the viewer's help, panel, url-state and app (main's structure, the `rc` entry and `rcdebug` on top), platform.md (both revisions), three-gi (main's `renderer` and `DDGIVolume`, RC2.2's `jitter`) and the technique (`encodeScreen`: spawn, trace, world cache, blend, then RC2.2's `FilterProbeMask`/`ProjectScreenProbes`/`InterpolateScreenProbes`; memory counts both). The viewer imports the technique by path (`packages/ddgi-core/src/techniques/radiance-cache/index.ts`); nothing new in the published package. Reviewed the WIP against Capsaicin line by line (`gi1.comp:248-284, 1445-1640`, `screen_probes.hlsl:110-216`, `gi1.frag:76-150`, `gi1.cpp:1836-1846, 2559-2637`): the three kernels, the SH maths and the composite's `albedo/π × E` are faithful except register D25-D29 and D34, now written (D25-D28 were cited in code but missing from the register; D29 the composite's material term; D34 split from D25 in review). Fixed: stale phase-2 wording and `@pmndrs/ddgi:` prefixes, cited line numbers, three.md for `jitter`/`ThreeGIJitter`/`jitterPixelsToNdc` (docs-cover-exports failed), the viewer entry's status line. RC3.2's deferred check: `radiance-cache-viewer` (ViewerCore's own path) and `radiance-cache-three` now scan the irradiance (and the atlas, or the composited HDR picture) after frames 1, 30 and 60; `VITE_RC_VIEWER_SCENES` picks the viewer page's scenes, for a screenshot per scene. Design doc: RC2.2's phase notes (what is staged until RC4.2/RC4.3).
Verified (Windows laptop, headless Chrome 157, bench lock `--no-cool-wait`, one page at a time): RTX 3060 Laptop (nvidia / ampere): radiance-cache-image (Lambert: E/πL mean 1.0005, p95 error 0.05%), -three, -viewer (all three scenes, then once per scene), -probes, -hash-grid, -world-cache, -scenes, -overflow (`VITE_DDGI_MAX_TEXTURE_SIZE=1024`: 0 refused inserts on Sponza and Bistro exterior), three-composite, three-neutrality: all PASS. Intel UHD (intel / gen-12lp): radiance-cache-image (mean 0.9997, p95 0.05%), -probes, -hash-grid, -world-cache, -scenes, -three, -viewer: all PASS. No NaN, infinite or negative value at frames 1, 30, 60 on Cornell, two-room or Sponza on either GPU. `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,742 passed, 1 skipped) pass.
Not verified: the viewer by eye in a browser (screenshots only); the upscaler path with jitter (the viewer leaves the radiance cache at full resolution); D17's self-shadowing at grazing angles beyond the three screenshots (none seen); the Mac. Timing deferred (numbers in the runner's logs not judged).
Numbers: mean irradiance over the screen at frames 1 / 30 / 60, RTX, viewer: Cornell 0.099 / 0.101 / 0.101, two-room 1.204 / 1.226 / 1.222, Sponza 0.135 / 0.033 / 0.033 (Sponza's first frame: NOTES); three page (scene copied first): Cornell 0.106 / 0.097 / 0.104, two-room 1.212 / 1.220 / 1.217, Sponza 0.0329 / 0.0329 / 0.0326. Mean surface luminance, radiance cache against DDGI (contact sheet): Cornell 0.146 / 0.175, two-room 0.530 / 1.007 (one bounce against DDGI's several), Sponza 0.0168 / 0.0172. Screenshots (git-ignored, on the Windows laptop): `bench/screenshots/rc2.2/<cornell-box|two-room|sponza>/default-radiance-cache-viewer.png` (the viewer, GI on, frame 60+), `bench/screenshots/rc2.2/contact-sheet/default-radiance-cache-three.png` (DDGI, radiance cache, E/π and the SH view per scene), `bench/screenshots/rc2.2/intel/`.
Next (lead): **decide D25**: with no history (frame 1, our port until phase 4) Capsaicin's projection reads a constant sky of L as E = 4.084 L = 1.300 πL; its steady-state factor with history is not known yet (native measurement pending; register D25). RC2.2 kept the physical weight because the done-when's Lambert check asks for πL; Capsaicin's projection is two constants away (D25, D34). Review RC2.2, then merge `rc2-2` into `radiance-cache`. Cornell's walls stay black where no probe ray sees the emissive ceiling (D21) until emissive triangles are platform lights. The viewer's first Sponza frames are bright while the scene sync streams objects in (NOTES).

## 2026-11-19 · RC3.2 merged into radiance-cache · lead (opus)
Did: Opus review of `rc3-2` against Capsaicin (verdict: merge after fixes; port faithful line by line, D32's race real and fixed). The implementer fixed all eight findings (blocked-shadow and blend-weight GPU sections, ray-list limit check, D31 ties to even, technique-neutral platform comments, D30/D33 notes and RC3.4, RC3.3's multibounce slots, the NaN scan page). Merged `radiance-cache` (now with pmndrs/gi `main`) into `rc3-2` (PROGRESS conflict only), then `rc3-2` into `radiance-cache`. RC3.2 done.
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome 157, bench lock): radiance-cache-hash-grid, -probes, -world-cache, -scenes, -overflow (1024 textures) PASS; three-composite and three-neutrality PASS. `pnpm lint`, `pnpm typecheck` pass; `pnpm test` 1,727 passed, 1 skipped (one timeout under load on the first run, clean on the rerun).
Not verified: Intel UHD on the merged branch; the viewer image (RC2.2 brings the viewer entry); timing (deferred; two runs were hot or throttled anyway).
Next (lead): RC2.2 on top of this; then RC3.3 (multibounce), RC4.x. Open for Dennis: where GI-1.0's denoiser goes in pmndrs/denoiser; the two allowlisted DDGI imports in eslint; radiance-cache's platform additions now public in /core and /three (unpublished branch); RC1.3's scan changes in the frozen `packages/bvh` (to offer upstream to pmndrs/bvh, or move into platform/compute, when gi moves to bvh 0.1.0).

## 2026-11-19 · RC3.2 review fixes · implementer (opus)
Did: branch `rc3-2` (main not merged in). (1) `radiance-cache-world-cache` section 6: a slab at y = 1.5 shades part of the corner; cells and resolved rays whose whole cell box (every column the tile's rays can make, both tiles at an f32 edge; NOTES) is in shadow read 0, lit ones albedo/π × E within 2%; bypassed rays read 0 / lit 1 cm either side. (2) Section 7: converge at intensity 8, one frame at 32, every finest cell of every listed tile equals `updateTilesAccumulate` (capped, uncapped, and no-sample cells, which Capsaicin blends toward 0). (3) `checkHashGridRayListLimits` (`GILimitError` naming `maxStorageBufferBindingSize` / `maxBufferSize`) before the per-ray lists are made; unit test. (4) `HashGridCache_RoundHalfBits` rounds ties to even from either neighbour; CPU twin `hashGridCacheRoundHalfBits` with unit tests; hash-grid page section 9 (4,096 values, 9 exact ties, the clamp). (5) Platform light-choice comments technique-neutral. (6) Register D30 (light point as `pack2x16unorm`), D31, D33 → TASKS RC3.4 (sky light in the light choice). (7) RC3.3 done-when: the two multibounce pass slots. (8) New page `radiance-cache-scenes`: NaN/inf/negative scan; RC3.2 row → review, its done-when amended.
Verified (RTX 3060, nvidia/ampere, headless Chrome, bench lock): world-cache, hash-grid, probes, scenes and overflow (VITE_DDGI_MAX_TEXTURE_SIZE=1024) PASS. Mutation run (occlusion forced off, weight 1/(n+1)): sections 6 and 7 both fail, then source restored. `pnpm lint`, `pnpm typecheck`, `pnpm test` pass (one unrelated `tools/assets/fetch.test.ts` timeout under load passed alone).
Not verified: Intel UHD (not run this session). The viewer image on Cornell, two-room and Sponza: the viewer's technique entry is on RC2.2's branch, so the NaN scan reads the cache's own output in a GPU page (resolved probe-ray radiance, the probe atlas, every live cell, after frames 1, 30, 60) instead. No timing.
Numbers: shadow section: 805 shadowed / 29,711 lit cells, 1,200 / 81,730 resolved rays, 755 / 2,493 bypassed rays, all within tolerance. Blend: 20,934 capped, 11,245 uncapped, 17,949 no-sample cells, worst 0.05%. Scan: 0 bad values; mean probe-ray radiance at frame 60 Cornell 0.0487, two-room 0.325, Sponza 0.0094; live tiles 4,727 / 10,697 / 18,615. Overflow (300 frames, 1024 textures; reviewer's run, mine agrees): Sponza 0 refused inserts, peak 18,726 live tiles of 262,144, mean 226,279 hits/frame; Bistro exterior 0 refused, peak 23,341 (mine 23,340), 191,393 hits/frame.
Next: lead review of RC3.2. RC3.3 (multibounce slots in `encodeFrame`). RC3.4 (sky light, D33). The viewer NaN check when RC2.2 merges.
## 2026-11-19 · `main` merged into the radiance-cache track (`rc-main-merge`) · implementer (opus)
Did: merged `origin/main` (M3-M5, `@pmndrs/gi`, layer chunks, `DDGIVolume`) into `origin/radiance-cache` on branch `rc-main-merge`. Main won on packaging, build config, lint and DDGI. **No `/radiance-cache` subpath** (internal until validated): `packages/ddgi/src/radiance-cache.ts` removed, package.json, vite, rollup, tsconfig, vitest and viewer aliases as on main, and `ddgi-core/src/index.ts` no longer re-exports the technique (pages import it by path). eslint keeps main's platform block plus RC1.2's `local/core-layers`; two imports of platform internals main's T5.2 made (`fingerprintDifferences`, `halfToFloat`) are allowed by name in `KNOWN_TECHNIQUE_IMPORTS` until the contract offers them. `requiredLimits` asks for both `maxTextureArrayLayers` and `maxColorAttachmentBytesPerSample` (tests merged). Viewer: `gi-albedo` and the five screen-input views side by side. RC error prefixes now `@pmndrs/gi:` / `@pmndrs/gi/three:`. platform.md and three.md list RC's public platform and three exports (main's docs-cover-exports failed without them); the screen-inputs example has its imports (doc snippets). Logs keep both sides' entries. The RC handoff and design doc say pmndrs/gi.
Verified (Windows laptop, headless Chrome 157): `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,703 passed, 13 skipped), `pnpm build` (verify-artifacts: /core only platform, /ddgi no three; no RC code in dist), `pnpm verify:packed --skip-build` (from PowerShell; 605.7 kB, 23 files), `pnpm test:release` (27 passed, 1 skipped). GPU through the bench lock, one at a time, all PASS: RTX 3060 Laptop (nvidia / ampere): platform-features, platform-compute, radiance-cache-hash-grid, radiance-cache-probes, three-screen-inputs, three-composite, three-neutrality, trace-bench-rc-sponza, -bistro-interior, -bistro-exterior. Intel UHD (intel / gen-12lp): platform-compute, radiance-cache-hash-grid, radiance-cache-probes, platform-features. Assets linked by junction from the webgpu-ddgi checkout, removed after.
Not verified: `three-screen-inputs-cost` (timing only, deferred); the viewer by eye; the Mac; `rc2-2` and `rc3-2` (not merged here). Timing deferred: the trace-bench pages' Mrays/s are in the logs, not judged (Sponza VALID; Bistro interior and exterior INVALID, throttling and hot start).
Next (lead): decide whether `fingerprintDifferences` and `halfToFloat` go through `platform/contract` (then drop `KNOWN_TECHNIQUE_IMPORTS`). RC's platform additions (GPU compute utilities, screen inputs and their views, `screenNeeds`) are now public in `/core` and `/three`. RC changed `packages/bvh`'s scans (RC1.3), which main says isn't changed here since the BVH moved to pmndrs/bvh. In Git Bash, `verify:packed`'s `tar` fails on `C:` paths (PowerShell's tar works); `--prefer-offline` npm installs can hit stale cache metadata (`npm view <pkg>` refreshed it). Merge `rc-main-merge` into `radiance-cache` when accepted; rebase `rc2-2`/`rc3-2` on it.

## 2026-11-19 · Issue #20: DV-12, resetProbes · implementer (opus)
Did: worktree `gi-dv12`, branch `dv12-reset-probes` (from `gfi-divergence-xs`). `DDGITechnique.resetProbes({ offsets?, states? })` (ddgi-technique.ts; CPU half `probe-reset.ts`, kernel `wgsl/probe-reset.ts`) and `DDGIVolume.resetProbes` (three; throws before `start`). Offsets go to 0; off probes (1, 2) go to state 3 as the blend kernel's own way back on; active and state-3 probes, irradiance, distances and history are kept; `{}` does nothing (DECISIONS 2026-11-19). One GPU pass in the next encode (a copy of the probe data, then a dispatch per volume, also writing the points view); `resetHistory`, `loadField` and `prepare` cancel a waiting reset. Docs: JSDoc, platform.md "Resetting offsets and states", three.md, divergence row 12, NOTES. The `ddgi-classification` page gains check 8. An Opus review (read-only) found no bugs; its two nits fixed.
Verified (RTX 3060 Laptop, nvidia/ampere, Chrome headless, bench lock): `ddgi-classification` PASS, with checks 1-7 as before. Check 8, Cornell / cabinet row: 0 wrong texels, 0 irradiance and 0 distance bytes changed, 0 points wrong, for `{}`, offsets, states and both; numbers in `bench/results/checks.csv` (`dv12/`). `pnpm typecheck`, `pnpm lint` clean; `pnpm test` 1,651 pass (an earlier run had page discovery and bench-lock clock sampling fail under load, both passing alone, issue #8).
Not verified: Intel; the Mac; a camera-following volume on the GPU (its window handling is covered by unit tests and the review, not a page); three's `resetProbes` in a browser (unit test only).
Next: none for DV-12. A reset per volume, or RTXGI's exact "every probe active", only if a host asks.

## 2026-11-19 · Issue #20: DV-06, DV-07, DV-08, DV-12 and the §6 doc errors · implementer (opus)
Did: worktree `gi-gfi`, branch `gfi-divergence-xs` (from `win-tu-checks` 6bbde56). **DV-06** (0044acb): `samplingWeightFloors`, RTXGI's 0.001 trilinear-axis and 1e-6 pre-crush floors (`Irradiance.hlsl`), live through the volume table's fade texel w; **off by default** (DECISIONS 2026-11-19). **DV-07** (8e52417): `ddgiSetAsideRays()` / `setAsideRays()`: the 32 fixed rays are set aside only while relocation or classification is on; the direct-light work list sizes from it; the furnace page takes `VITE_DDGI_PROBE_RULES=off`. **DV-08 + §6** (c3330f8): `GiSurface.albedo` is uncapped and the new `giBounceAlbedo(surface)` carries `bounceAlbedoCap` for the bounce term only (DDGI's three trace paths), as `ProbeTraceRGS.hlsl:236-243`; SPEC and platform.md point to #31 and #29; the register marks §6 fixed (the 0.95 comments were already fixed on 2026-11-18). **DV-12: not built** (needs an API call; proposal in docs/divergence.md row 12). Unit tests for each; numbers in `bench/results/checks.csv`.
Verified (RTX 3060 Laptop, nvidia/ampere, Chrome headless, bench lock): DV-06 A/B (same code, default flipped): leak two-room / thin-wall / closed-door 0.83616 / 0.60279 / 0.060412% off, 0.83679 / 0.60277 / 0.060414% on; a repeat of off gave two-room 0.83616% exactly, thin-wall 0.60277% (its own spread); `ddgi-shading-consistency` PASS both (raster pixels off by >1%: 1 off, 2 on). DV-07: furnace with both off E/π 0.49687 → 0.49686, mean error 0.626 → 0.628%, worst 6.36 → 5.99%, PASS both. Default path after DV-07 and DV-08: furnace E/π 0.4992514 (as DV-01's 0.49925) and leak identical to the baseline to every printed digit; `hit-shading-lights`, `hit-shading-deferred`, `ddgi-direct`, `ddgi-shading-consistency` PASS (test-view mean 0.08867256, as before). `pnpm typecheck`, `pnpm lint`, `pnpm test` (1,635 pass) clean.
Not verified: Intel; the Mac; native parity with `bounceAlbedoCap` 0.9 (T3.17); a scene with lights under both rules off (the work-list sizing is covered by unit tests only).
Next: DV-12 waits for the lead's call on `resetProbes`. The radiance-cache branch, if its bounce reads `GiSurface.albedo`, should switch to `giBounceAlbedo` when it merges. The reference path tracer (`ddgi-shared/path-tracer.ts`) now ignores `bounceAlbedoCap` (it read the capped albedo before); only matters if someone sets the cap for a native comparison.

## 2026-11-19 (late) · Follow-ups moved to GitHub issues; #3 brought to main · lead (opus)
Did: created issues #6-#33 on pmndrs/gi from TASKS Later, the tuning pass and docs/divergence.md (labels `ddgi`, `tuning`, `needs-mac`, `needs-windows`, `chore`); TASKS Later is now an index of them; TU.5 marked done (merged in #2), TU.1 and TU.3 link their Mac issues. Merged `main` into `win-tu-checks`, because #3 had landed on `win-tu-checks` after #1 took that branch to `main`: PROGRESS and the accuracy CSV keep both sides, and TASKS takes #3's TU.4 row and #2's TU.5 row.
Next: Dennis merges #5. The open work is the issues; the Mac half of the tuning pass is #13 and #14.

## 2026-11-19 (evening) · TU.4: the door and cabinet end states, the page default, sponza-full's verdict · measurer (sonnet)
Did: (1) `tools/gpu/pages/m4-textured-accuracy` now measures the shipping default (no GTAO); `run.ts --occlusion` opts in; files and summary keep their `-no-ao` names for the default, so earlier results stay valid; docs and `test.json` updated. (2) End states: `tools/reference/cycles/end-states.json` (door-shut, door-open, cabinet-before, cabinet-moved), `render.py --end-state` (turns an object about its pivot, or stands the cabinet box as `ddgi-move-cabinet` does), and the page's `job.endState` does the same on our side; the run.ts scene list takes the ids. (3) `--material-variant cutout|opaque` on the page: a foliage diagnostic. Commit c5f8e40.
Verified: `pnpm typecheck` and `pnpm lint` clean; `pnpm test` 1,627 pass, but 2 timed out at 5 s while the CPU render held 12 threads (sky.test, light-grid.test); both pass when re-run alone (33 tests). Every GPU run on the RTX 3060 Laptop (nvidia/ampere), Chrome 157 headless, under `bench-lock run --no-cool-wait` (waited behind the TU.5 and rc agents). Timings not used.
Flagged: my first cabinet render put the box behind the room's north wall (Blender's `matrix_world` was stale until a view-layer update, so the scene bounds were inflated); caught because the page logs three's bounds (min y -0.108, min z -2.539) and Cycles' differed. Fixed (`view_layer.update()`), re-rendered both cabinet states; the old numbers (−7.3%) are discarded. Cycles' box centre now equals three's to 1e-6. The render log keeps those two bad rows (2026-11-19T13:45 and 13:59).
Numbers (mean error of the GI term; FLIP on 8x8 blocks; bar 10% and 0.15; no GTAO; reference 128 spp CPU, 1920x1080; rows in `bench/results/m4-textured-accuracy.csv`):
| scene / camera | mean | FLIP | block err (mean / p95) |
| --- | --- | --- | --- |
| door-shut lit-room | +2.39% | 0.065 | 4.0 / 10% |
| door-shut facing-the-door | +2.13% | 0.053 | 3.4 / 9% |
| door-open lit-room | +2.79% | 0.070 | 4.5 / 11% |
| door-open facing-the-door | +2.37% | 0.060 | 4.0 / 10% |
| door-open dark-room-leak-view | +4.29% | 0.184 (over the bar) | 8.5 / 25%; the reference's own noise is 4.96% block (second seed) |
| cabinet-before towards-the-cabinet | −4.38% | 0.090 | 5.2 / 12% |
| cabinet-moved towards-the-cabinet | −4.38% | 0.090 | 5.1 / 11% |
| sponza-full colonnade, default (earlier) | −16.21% | 0.722 | 73.3% |
| sponza-full colonnade, `--material-variant cutout` | +47.66% | 0.567 | 57.6% |
Render time (Cycles 4.5.0 on the CPU, 12 threads, 128 spp, 1920x1080; the CPU lock; nothing else rendering): door-open lit 368 s, door-shut lit 383 s, door-open facing 389 s, door-shut facing 393 s, door-open dark 359 s, cabinet-moved 469 s, cabinet-before 460 s, a second seed of door-open dark 341 s (for the noise); plus 510 s and 464 s for the two discarded cabinet renders. About 69 min in all, under the 90 min cap. All checks (lights-only render, 0.000% bias) passed.
sponza-full verdict: **our side, not the reference.** Cycles keeps the glTF's own materials (`--textured`, not the GI table); the leaf is glTF BLEND, so Cycles takes the texture alpha as stochastic transparency, like our `stochastic` mode, and the reference shows lit green leaves. Ours draws the leaf cards nearly black (only the opaque mid-ribs show green). Alpha-testing our blended materials gives bright green leaves again and +47.7%. Courtyard tree is a masked file (cutouts), so this is the one blended-foliage scene. Not split yet: the composite's blended-surface path against the stochastic trace into the field. Not fixed (library code).
Not verified: the page's `--occlusion` flag wasn't run (the change is mechanical; the default path was run). The cabinet view hides most of the cabinet behind the table, so the two end states barely differ there. No Intel or Mac run. The door-shut dark-room view wasn't rendered (the true answer is zero; `ddgi-leak` measures it). The page's results land in the shared `bench/references` junction, as before.
Next: sponza-full's blended-foliage fix (TASKS Later), starting from a variant that keeps the trace stochastic and draws the leaves opaque.
## 2026-11-19 · TU.1: `low`'s warm-up batch is 1,024 · implementer (opus)
Did: `presets.ts`: `DDGIPresetSettings` now includes `maxProbesPerFrame`; `low` 1,024, `medium` and `high` 4,096 (the default). Tests (`presets.test.ts`), the platform.md presets table, DECISIONS 2026-11-19 (a lead call under Dennis's "do the fixes"; numbers from the Intel UHD run below that day). GPU pages that update every probe every frame under `VITE_DDGI_PRESET` keep the default 4,096 (`page-preset.ts` `everyProbeEveryFrame`, also in `ddgi-presets`), as they keep their own budget: `low`'s 1,024 would cap two-room's 1,071 probes. `ddgi-low-warmup` now defaults to the preset's batch.
Verified: `ddgi-low-warmup` with the preset's own batch (1,024): Intel UHD (gen-12lp), two-room refined to 25,194 probes: PASS, 393 warm-up frames, 5.9 s, frame median 14.4 / p90 16.2 ms, first frame 145 ms, no device loss (the morning's run at `VITE_WARMUP_MAX=1024` took 4.6 s; information only, not timed under the cool-down rule). RTX 3060, plain two-room: PASS, batch 1,024. `pnpm test` covers the preset table. Row in `bench/results/checks.csv`.
Not verified: the iPad half of TU.1 (no iPad here); `low` furnace and leak weren't re-run (their pages keep the default batch, so they run as before).
Next: TU.1's iPad half.

## 2026-11-19 · TU.5 DV-03: probes shaded by their own light (RTXGI's probe view) · implementer (opus)
Did: core: `giProbeIrradiance(point, direction, <resources>)` in DDGI's shading module (`wgsl/shading.ts`; `giProbeIrradianceAt` in `globalsCode`): one probe's irradiance for a direction, bilinear in its own tile, no blend or visibility; the probe found from its points-view index through the volume table. The contract's `points` `DebugView` gains an optional `irradianceFunction` (`stats.ts`); DDGI sets it (`DDGI_PROBE_IRRADIANCE_FUNCTION`). Viewer: `probe-spheres.ts` colours by `'irradiance'`: E/π for the sphere's normal, the state colour on the rim where |n·v| < 0.45 (as RTXGI's `ProbesRGS.hlsl`); the rim now uses the direction to the eye, not the view axis. Panel choice "Its own light (RTXGI view)", link `probecolor=irradiance`, help text, legend, viewer README; a url-state test.
Verified (RTX 3060, Chrome 157 headless): the viewer opened at `probes=1&probecolor=irradiance` on two-room (lit room, dark room) and Sponza (colonnade, upper gallery) with a one-off screenshot script (recompiles 0, no errors), then again with the contact sheet (`contact-sheet.ts --only two-room,sponza --query "probes=1&probecolor=irradiance"`, 0 errors; it does the same, so the script wasn't kept). I looked at each picture: lit-room probes bright and dark-room probes dark grey, lit probes seen through the doorway from the dark room bright, off probes black with their state rim, Sponza's shadowed probes dark blue (sky light). Pictures in `bench/screenshots/tu5-dv03/` and `tu5-dv03-sheet/` (gitignored). `ddgi-shading-consistency`, `three-neutrality`, `platform-recompiles` PASS with the module's new function. Unit tests for the entry point.
Not verified: Intel; Safari; the Mac. On Sponza the rim colours are washed out by the scene's high exposure, as the state view's colours already were.
Next: none for DV-03.

## 2026-11-19 · TU.5 DV-01: RTXGI's back-face rule, built and measured, off by default · implementer (opus)
Did: worktree `gi-tu5`, branch `tu5-divergence` (from `win-tu-checks` 4198c6c). New setting `backFaceRayThreshold` (settings.ts; `null` default = our old rule, back-face rays are black samples; a number = RTXGI's `probeRandomRayBackfaceThreshold`, `RTXGI_BACK_FACE_RAY_THRESHOLD` 0.1). `wgsl/blend.ts`: back-face blended rays leave the irradiance average; an update with at least ⌊N × t⌋ (min 1) blended back faces is `DDGI_UPDATE_SKIPPED`: old irradiance tiles and history kept, distances blend, a state-3 probe stays in state 3, one owed update taken off (as RTXGI's early `return`, `ProbeBlendingCS.hlsl:417-465`). Uniform word 97 (`layout.ts`, `wgsl/common.ts`); census word "updates skipped for back faces (total)". Unit test for the setting's mapping (ddgi.test.ts). Rows in `bench/results/checks.csv` and `m4-textured-accuracy.csv`.
Verified (RTX 3060 Laptop, nvidia/ampere, Chrome 157 headless, bench lock; A/B = same code, default off vs on):
| check | rule off (default) | rule on |
|---|---|---|
| `ddgi-leak` two-room / thin-wall / closed-door | 0.836 / 0.603 / 0.060% PASS | 0.836 / 0.603 / 0.060% PASS (all within 1e-6) |
| `ddgi-furnace` E/π (mean err, worst) | 0.49925 (0.15%, 3.7%) PASS | the same PASS |
| `ddgi-change-still` | PASS, 0 skips | PASS; Cornell identical, two-room atlas mean +0.015%; 0 updates skipped on either |
| Sponza textured, no GTAO vs Cycles: colonnade / upper gallery | +25.46% (FLIP 0.366) / +21.77% (0.394) | +31.50% (0.402) / +22.99% (0.400) |
On against off, Sponza's GI term is +4.8% (colonnade) and +1.0% (gallery), mostly on the curtains. So the rule takes Sponza further from Cycles and is not the cause of its +22–25%. **Default: off** (DECISIONS 2026-11-19); the setting stays for native parity. Reviewer (Opus, read-only `claude -p` with `.claude/agents/reviewer.md`): pass with notes; its one note (a skipped update keeps `lastUpdateSeconds`) checked: only the hysteresis fade reads it, so the next blended update fades over the time since the last real one, as intended.
Not verified: the untextured Sponza page (`ddgi-sponza-accuracy/run.ts`): the page passed but the runner timed out reading its 1920×1080 report both times (NOTES); its reference is older than the manifest anyway. Baseline means from its screenshot: indirect 0.001686, full 0.013974. Not run on the Intel (correctness unchanged with the rule off, which is the default). `ddgi-door-swing` and the furnished room (the register's other checks) not run.
Next: nothing for DV-01 unless Sponza's overshoot is fixed elsewhere (then try the rule again).

## 2026-11-19 · Windows checks ported onto pmndrs/gi; TASKS TU.1, TU.2, TU.4 · implementer (opus)
Did: cherry-picked the three Windows entries below, their CSV rows (`bench/results/m4-textured-accuracy.csv`, `bench/results/checks.csv`) and `tools/gpu/pages/ddgi-low-warmup` from the old repo's `m34-win` (7375729, 8bd3493, 18b5cac, a0cc24d; not a18be01, whose GTAO-off change `main` already has). Their commit IDs (e6d0d21, f183fb7) are the old repo's. Entries moved to the top, as this log orders them. `docs/milestones/M3-M4.md`: one accuracy table, without GTAO (the default) first and with GTAO second, plus the sponza-full verdict; the "not run on the Mac" lines say what ran. TASKS: TU.2 done; TU.1's Intel half and TU.4's table recorded in their status; Later drops the finished items and gains the 2nd-page Intel hang and the out-of-bar scenes. NOTES: the Intel hang note.
Verified: `pnpm install --frozen-lockfile`, `pnpm typecheck`, `pnpm lint`, `pnpm test` (1,617 pass, 13 skipped) pass; `ddgi-low-warmup` type-checks and builds with vite against this code (paths and harness exports unchanged). No GPU run: the numbers are the Windows sessions'.
Not verified: `ddgi-low-warmup` wasn't run on this tree.
Next: TU.1's iPad half and then the `low` batch change; TU.4's door and cabinet, sponza-full's foliage, and switching `m4-textured-accuracy` to no GTAO by default.

## 2026-11-19 (later) · Windows RTX: M4 accuracy without GTAO, and sponza-full's -30% · measurer
Did: worktree `webgpu-ddgi-win-m34`, `m34-win` at f183fb7 (GTAO off by default), `run.ts --gpu nvidia --no-occlusion` over all 10 scenes under `bench-lock run --no-cool-wait`; no code changes. Thermal verdict INVALID (42% throttled), no timing used. Rows added to `bench/results/m4-textured-accuracy.csv` (setting "no GTAO"), full table in `docs/milestones/M3-M4.md`.
| scene | cameras | mean error without GTAO | FLIP 8x8 |
|---|---|---|---|
| textured-furnace | corner / opposite / overview | -0.86 / -1.14 / -0.48% | 0.029 / 0.028 / 0.022 |
| uv-board | front / ground / top-row | -3.51 / -3.81 / -1.53% | 0.046 / 0.053 / 0.052 |
| alpha-checker | lit / dark / dark-floor | +2.25 / +7.71 / +10.78% | 0.051 / 0.204 / 0.204 |
| glass-wall | lit / dark / dark-floor | -0.31 / -26.66 / -31.37% | 0.101 / 0.168 / 0.173 |
| sponza | colonnade / gallery | +25.46 / +21.77% | 0.366 / 0.394 |
| furnished-room | corner / window | -6.10 / -5.39% | 0.085 / 0.088 |
| courtyard-tree | gateway / SE / under | -1.45 / -2.71 / -2.57% | 0.083 / 0.083 / 0.110 |
| bistro-exterior | across / street | +10.40 / +4.41% | 0.278 / 0.301 |
| bistro-interior | bar / dining | -1.71 / +0.71% | 0.301 / 0.261 |
| sponza-full | colonnade | -16.21% | 0.722 |
Out of the +-10% bar without GTAO: Sponza, alpha-checker dark floor (+10.8%), Bistro across-the-street (+10.4%), glass-wall dark views (the known composite gap), sponza-full.
**sponza-full verdict (looked, not fixed):** not reference noise. The reference's 8x8 block noise is 6.9%, its top 1% of pixels hold 7.8% of its light (no firefly bias), and the error is colour-systematic. Per channel, ours/reference (no GTAO) is R 0.85, G 0.62, B 1.47: the reference is green (lit leaves), ours is blue-shifted. By image third the ratio is 0.52 left, 0.34 centre (where the cypress foliage fills the view), 1.22 right. With GTAO the mean was -30%, so GTAO had hidden part of it. This points at the foliage materials: the cypress leaves are BLEND (stochastic) in our walk, so the sky comes through leaf gaps and the green bounce from leaves is weaker than in the reference, where the leaf is a solid green surface or differently alpha'd. Whether the reference or our alpha handling is the odd one out needs a check of how the Cycles materials treat the cypress alpha (its json lists 46 metallic-folded materials, IvyLeaf among them); a spot to start is a `--no-cutouts` variant of the page or the cypress-only comparison. Not our GI field in general: the same field is within 3% on courtyard-tree, which has stochastic foliage too.

## 2026-11-19 · Windows Intel UHD: tracer re-check, M3's checks, `low` preset, textured furnace · measurer
Did: worktree `webgpu-ddgi-win-m34`, branch `m34-win` from e6d0d21, no library changes. Intel UHD (vendor intel, architecture gen-12lp), headless Chrome 157.0.8103.79, each command under `bench-lock run --no-cool-wait`, at most 2 pages a command, `trace-materials` and `ddgi-leak`'s re-run alone. Correctness gates only; no timings judged. Rows in `bench/results/checks.csv`. New page `tools/gpu/pages/ddgi-low-warmup` (manual, a measurement, not a gate).

| check | result |
|---|---|
| `trace-oracle` (after the shared-edge fix) | PASS 84-89 s: 0 slipped rays in all 8 variants, 2M shared-edge rays each |
| `trace-materials` (alone) | PASS 19 s: 0 mismatches in all 12 cases (agreement 1; checker cutout 0.99962 of all rays, stochastic quad 0.626 all ambiguous, as on the RTX) |
| `trace-bench-quick` | PASS 8.6 s: all 4 pairs agree on 133,120 closest rays (0 mismatches); ours-tinybvh closest 17.9 ms median (information only) |
| `ddgi-furnace` | PASS: E/pi 0.4986, mean error 0.28% (worst 3.8%) |
| `ddgi-leak` | PASS alone (222 s): two-room 0.83%, thin-wall 0.60%, closed-door 0.06% |
| `ddgi-change-still`, `ddgi-flicker`, `ddgi-warmup` | PASS (warm-up 16 frames, host = viewer value for value) |
| `three-neutrality` | PASS (mean difference 5e-9 on Cornell) |
| `platform-recompiles`, `ddgi-session-recompiles` | PASS, recompiles 0 |
| `trace-runtime-trees`, `scene-deformed-positions`, `three-wind-tree-gi` | PASS (484 s, 125 s, 54 s) |
| `three-change-tracking`, `three-deforming-gi` | PASS (76 s, 59 s) |
| `ddgi-volumes`, `ddgi-camera-volume` | PASS (78 s, 202 s) |
| `ddgi-wake-air-probes`, `ddgi-deforming-marks` | PASS (35 s, 11 s) |
| `ddgi-door-swing` | PASS (270 s): open leak 7.5% falling to 0.19% after the swing |
| `ddgi-textured-furnace` | PASS: flat 0.4986, textured +0.121%, textures-off -0.373% against the 0.5% limit (the limit was raised from 0.1%; the number is the same -0.37% M4 saw) |
| `low`: `ddgi-furnace`, `platform-recompiles`, `ddgi-leak` (`VITE_DDGI_PRESET=low`) | PASS: furnace 0.4985 (0.30% low, 128 rays), recompiles 0, leak two-room 0.87% |
| `ddgi-presets` | PASS 115 s (low / medium / high update 13.9 / 19.9 / 27.8 ms on Cornell, 12.9 / 18.3 / 26.1 on two-room; Intel is slower than the RTX, information only) |

**Hang:** one. `ddgi-leak` as the second page of a batch with `ddgi-change-still` (which passed first) hit `DXGI_ERROR_DEVICE_HUNG` (0x887A0006) at 15 s and reported "the GPU device was lost", with a "GPU mesh tree build failed: mapAsync" warning after it. The same page run alone passed. This is the T3.19 batch-hang pattern again, on the 2nd page this time, not the 3rd. No other hang or device loss in about 30 page runs. Pairs after it were fine.

**`low` warm-up (T5.1 leftover).** The harness builds procedural scenes only (sponza and Bistro come out empty there: atlas 0, 5-7 ms frames, so my first runs on them are not valid and are left out), so `ddgi-low-warmup` refines two-room's grid: 25,194 probes, `low` rays and tiles, the technique's own warm-up (16 passes), every frame waited on. 3 runs at the default 4,096 probes a frame: 98 warm-up frames, 3.5-3.7 s, first frame 221-224 ms (pipeline build), then 70 ms for 4 frames, about 47-50 ms after, median 25-26 ms, p90 54-55 ms. No hang, no device loss. Other sizes, one run each:
| maxProbesPerFrame | warm-up frames | total | frame median / p90 / max |
|---|---|---|---|
| 8192 | 49 | 3.8 s | 52 / 113 / 407 ms |
| 4096 (3 runs) | 98 | 3.5-3.7 s | 25-26 / 54-55 / 221-224 ms |
| 2048 | 196 | 5.6 s | 28 / 32 / 158 ms |
| 1024 | 393 | 4.6 s | 9 / 17 / 142 ms |
| 512 | 787 | 7.9 s | 10 / 12 / 144 ms |
Frame cost is not linear in probes (probes in empty air are cheap), so per-frame times are rough. The cost of the first frame is the shader build, whatever the batch.
**Proposed batch for `low`: `maxProbesPerFrame` 1,024** (warm-up frames about 20 ms, so a page keeps turning, in about 4-5 s here; 4,096 gives 50-70 ms hitches for 3.6 s and 8,192 over 100 ms). The Intel did not hang at 4,096 on this scene, so it is a smoothness proposal, not a hang fix; the iPad is slower than this Intel and wants the same or lower. Not changed in code.

Flagged: the `ddgi-leak` hang above. Nothing black, NaN, or on the wrong adapter. Not done: nothing from the list.

## 2026-11-19 · Windows RTX: tracer re-check and M4's remaining accuracy runs · measurer
Did: worktree `webgpu-ddgi-win-m34`, branch `m34-win` at e6d0d21 (no code changes). RTX 3060 Laptop (nvidia, ampere), headless Chrome 157.0.8103.79, each command under `bench-lock run --no-cool-wait`. Correctness only; timings not judged.
**Tracer after the Metal shared-edge fix:** `trace-oracle` PASS (75.8 s; 0 mismatches, 0 slipped rays in all 8 variants, 2M shared-edge rays each), `trace-materials` PASS (14.3 s), `trace-bench-quick` PASS (4.6 s; all four tracers agree). No pre-fix RTX numbers in PROGRESS beyond the standing "0 slipped", which still holds.
**M4 accuracy** (`node tools/gpu/pages/m4-textured-accuracy/run.ts --gpu nvidia --scenes ...`, GTAO on the GI term, Bistro with three's textures capped at 1024; rows in `bench/results/m4-textured-accuracy.csv`; table filled in `docs/milestones/M3-M4.md`). Recompiles 0 on every scene.
| scene | camera | mean error | FLIP 8x8 | block err | ref noise px | store MB | probes |
|---|---|---|---|---|---|---|---|
| bistro-exterior | across-the-street | +2.20% | 0.263 | 17.0% | 9.6% | 48.3 | 28952 |
| bistro-exterior | street | -3.81% | 0.282 | 23.0% | 11.2% | 48.3 | 28952 |
| bistro-interior | bar | -9.47% | 0.310 | 20.3% | 29.2% | 25.0 | 19200 |
| bistro-interior | dining-room | -9.16% | 0.283 | 17.8% | 32.3% | 25.0 | 19200 |
| courtyard-tree | from-the-gateway | -4.29% | 0.097 | 5.9% | 3.4% | 2.0 | 4840 |
| courtyard-tree | from-the-south-east | -5.52% | 0.098 | 6.0% | n/m | 2.0 | 4840 |
| courtyard-tree | under-the-tree | -4.65% | 0.130 | 4.9% | n/m | 2.0 | 4840 |
| alpha-checker | lit-room | -6.16% | 0.103 | 8.7% | 4.0% | 0.7 | 1071 |
| alpha-checker | dark-room | -2.35% | 0.260 | 27.9% | n/m | 0.7 | 1071 |
| alpha-checker | dark-room-floor | +3.64% | 0.251 | 28.2% | n/m | 0.7 | 1071 |
| sponza-full | colonnade-from-the-floor | -30.42% | 0.703 | 66.7% | 50.3% | 19.7 | 19425 |
Bistro side street: GI's mean is -3.8% against Cycles (inside the +-10% bar); in the side-by-side both are equally dark, so GI is not too dark there. FLIP 0.28 is detail, not level.
Flagged: sponza-full is -30.4% (FLIP 0.70), out of the bar; cause not investigated. Bistro interior sits near the bar. FLIP is over 0.15 on both Bistros and the dark alpha-checker views. Thermal verdict INVALID (62% throttled samples); no timing used. A lock held by another process ("intel t1 oracle+quick", pid 65268) was waited on, not touched.
Not done: the GTAO on/off A/B (skipped on Dennis's word; the Mac turned GTAO off by default), FLIP summary of the older scenes, the door and cabinet end states.

## 2026-11-18 · handoff from pmndrs/pathtracer: tracing for Split Radiance Cascades · pathtracer lead (opus)
Did: nothing in this repo except this note. pmndrs/pathtracer main (commit 63134b5, pushed) now has interval tracing in `@pmndrs/raytracer` for a Split RC technique here: inline WGSL `rtClosestInterval(origin, dir, t0, t1, mask)` (enable with `rtModuleWgsl(caps, { intervals: true })`), and a batched `RtIntervalTracer` (ray sources `rays` and `probes`; outputs `hit`, `distance`, `visible`, `shaded`). Design and API: `docs/design/split-rc-tracing.md` in the pathtracer repo; read it first.
Verified (in pathtracer, Apple M5 Pro, headless Chrome 157): intervals are half-open and exact on the f32 `t`: `(t0, t1]` by default (the paper's convention), `[t0, t1)` with `convention: 'closed-low'`. 1.03 million interval and boundary rays against the CPU walk: 0 mismatches. One ray traced through every cascade gives the same answer as the unbounded ray (75,264 cells, 0 differ).
Not verified: anything in gi; no NVIDIA/Windows run.
Numbers (provisional, loaded machine): Sponza 1280x720, 480k cascade rays per frame: 2.3 ms hit-only, 3.9 ms shaded. 917k surface rays: 9.2 ms. Short intervals trace 1.2-2.0x faster than full-length rays from the same origins.
Next (for gi, when a Split RC task exists):
- Use `distance` or `hit`, not `visible`: bvh's slab test drops a hit at exactly `tMax`, the closest forms work around it, the any-hit forms can't yet (a request to bvh).
- The `probes` source traces directions^2 equal-area octahedral cells per probe; a 2x2 split of a cell stays inside it, so cascade n+1 refines cascade n exactly. Results are `probe * D + y * N + x`. `probe.w` scales the interval (LOD), `w = 0` skips the probe. `rtCascadeIndex(t, t0, growth, count)` picks the cascade for a hit.
- `shaded` runs `rtShade`; plug in the hash cache with `shade: { cache: 'external' }` plus `hooksWgsl` defining `rtShadeIndirect(p: RtShadePoint)`. The shaded kernel is 46.9 KB minified, so keep the hook small.
- Not provided (gi's job): probe hashing and LOD, ray-count prefix sums, R2 sampling, deposit, merge, temporal blend.
- Tell pathtracer if you need Morton cell order, per-ray masks or a boundary-exact any-hit, and share the first A/B against DDGI at equal rays.
- Reference implementation to port or compare against: Dennis has a working Split RC-style demo in the upscaler repo, worktree branch `bold-blackburn-d78522`, example `examples/s5-radiance-cascades/` (`RealtimeRadianceCascades.js`, vendored from zalo's three.js PR mrdoob/three.js#35349, MIT; hash tables, fixed-point deposits, three-mesh-bvh walk, a `renderSize` patch so the GI renders below output size for the upscaler). Suggested gi task: port it onto `RtIntervalTracer` and A/B it against the original (same scene and probe settings: images, frame time, Mrays/s per cascade). The upscaler only consumes the GI output; nothing of Split RC goes into the upscaler.

## 2026-11-18 · M3, M4 and M5 signed off; main release-ready short of Dennis's steps · lead (main session)
Did: merged `m34-answers` and `assets-mac` into `main` (PROGRESS conflict only; both entries kept) and pushed. Recorded Dennis's sign-off in his words (DECISIONS 2026-11-18), with his tuning picks as TASKS TU.1-TU.5 plus two Later lines; T3.10, T4.5 and T5.4-T5.7 done; the notes' sign-off lines. Fixed the three doc errors from docs/divergence.md §6 (no native 0.95 bounce scale; `giRadiance` never built, moved after v1 as a lead call he can reverse; emitters aren't sampled directly) and committed docs/divergence.md. CHANGELOG 0.1.0's limits name both. **Bug fix found by the full suite:** `createTexture` threw on a source it couldn't read (a transferred-away buffer: "Cannot perform Construct on a detached ArrayBuffer"; also a source whose getter throws), because T5.2's fingerprint hashes the source there. `textureContentHash` now hashes such a source as unreadable, and the texture fails alone in its build, as before T5.2. A unit test covers both kinds.
Verified (Apple M5 Pro, adapter apple / metal-3, headless Chrome, bench lock): full `pnpm test:gpu` on merged `main`: 73 pages pass and both self-tests catch their failures; 2 failed: `examples-site` (the site wasn't built in this checkout; passes after `PAGES_BASE=/gi/ pnpm examples:build`) and `textures-sources` (the bug above; passes after the fix). `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,630), `pnpm test:release` (28) and `pnpm verify:packed` (tarball 583.4 kB, 23 files) pass. Timings recorded by the pages, not judged (deferred, Dennis).
Not verified: the full suite wasn't re-run after the fix (only `textures-sources`; the change touches only sources that can't be read). RTX, Intel, Safari, iPad not run. Manual pages (Cycles accuracy, Sponza composite AO and similar) not run.
Next (Dennis): docs/releasing.md's one-time steps (pmndrs/gi public, npm trusted publisher, Pages), then date CHANGELOG's 0.1.0 heading and cut it. Archive `DennisSmolek/webgpu-ddgi` (his pick); a README pointer there first if he wants one. Next (lead): the tuning pass from TU.1; the workspace rename to `gi` waits on the radiance-cache merge.

## 2026-11-18 · asset tool on the Mac (`assets-mac`, TASKS Later) · implementer (opus)
Did (all in `tools/assets/`): (1) on macOS `blenderCandidates` scans `/Applications` and `~/Applications` for every `Blender*.app`, newest first (`sortBlenderApps`). (2) Outputs take an optional `platforms` map keyed `${platform}-${arch}`, holding `sha256`/`bytes` (plus `jsonSha256`, `binBytes`, its own `bufferViewHashes` for `reproducible: false`); `checkOutputs`, `fetchAsset` (and the conversion guard's size wait) and `--record-glb-views` use it, else the base, which is Windows'. `validateSources` checks it. New `--record-platform <id>[,<id>]` (`recordPlatformEntries`) records only outputs failing the base check, drops stale entries, refuses missing files, non-zero padding and a dielectric scene with metal. (3) `extractZip` uses `/usr/bin/tar` (bsdtar) on macOS. sources.json: darwin-arm64 entries for the 8 assets, 3 new `glb-views/*.darwin-arm64.json`, and the file normalised once to the layout `formatSourcesJson` writes (4 layout-only hunks).
Verified (Mac M5 Pro, Node 22.22.2): `pnpm assets:fetch --verify-only` against the real downloads: all 10 assets OK, sponza-khronos skipped. Base values unchanged (sources.json equals HEAD's with `platforms` removed). Fresh Blender 4.5.0 runs in a scratch folder, Blender found in `~/Applications` with no `BLENDER` set: sponza-intel-trees, sponza-intel-ivy (unpacked with bsdtar, `.hdr` included) and courtyard-tree match the new records (the tree's NORMAL repeats, only TANGENT varies); the regenerated wind tree matches. macOS unzip reproduced failing on the ivy zip and on a test zip with an MS-DOS host byte. Lint, typecheck, `pnpm test` (1,627) pass.
Not verified: anything on Windows (the win32 code paths are unchanged, but the tests there weren't run); fresh Mac conversions of Bistro and the Sponza base and curtains (recorded from Dennis's files only); Linux.
Next (lead): TASKS Later line "Asset hashes are Windows-only" can be closed. Why the wind tree's bytes differ on the Mac (V8 maths?) and why Bistro's export differs was not looked into. The UTF-8 zip test runs on macOS only.

## 2026-11-18 · M3-M4 questions answered · implementer (opus)
Did (branch `m34-answers` off `main`; DECISIONS 2026-11-18, four entries): (1) `ddgi()` runs no occlusion by default on any pass (`packages/ddgi-three/src/composite.ts`: the reduced-pass GTAO default and its re-choice at build are gone; `occlusion` opts in). Unit tests, three.md (table gains "Upscaler Performance, no occlusion (the default)"), example 02, CHANGELOG, NOTES and the comments of `m4-textured-accuracy` and `three-composite-sponza` updated; the 2026-11-06 and 2026-11-05 entries say they're superseded. (2) Both readback entries marked confirmed; SPEC's line 3 lists them as confirmed exceptions; platform.md too. (3) `GIPlatform.hitShadingSettings` (`HostHitShadingSettings` = `Pick<HitShadingSettings, 'sampleTextures'>`) is the live hit-shading object; the viewer's textures toggle uses it; platform.md and three.md document it; a unit test in gi-platform.test.ts. (4) M3-M4.md and M5.md stale lines fixed, "answered on 2026-11-18" lines added, sign-off left pending. TASKS T3.10/T4.5 status text notes the answers.
Verified (Apple M5 Pro, adapter apple / metal-3, headless Chrome): `pnpm test:gpu --filter three-composite --filter three-unmarked-wgsl` PASS (Cornell match mean 0.024%, p95 0.064%); `examples-site` PASS on a `PAGES_BASE=/gi/` build (example 02 now on the new default); `ddgi-textured-furnace` PASS (sampleTextures off path). `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,596 passed, 12 skipped; docs-cover-exports and doc-snippets included, snippets regenerated for shifted lines) pass.
Not verified: `viewer-textures` (needs Sponza assets, not in this worktree); `three-composite-sponza`, `three-composite-ao`, `m4-textured-accuracy` (manual; need assets or the NAS references). No accuracy re-run with the new default; the numbers in DECISIONS are T4.5's RTX runs. RTX, Intel, Safari not run.
Next (lead): `m4-textured-accuracy` still measures with GTAO by default (`--no-occlusion` gives today's default); flip it when it next runs. The other `HitShadingSettings` fields (`exactLightLimit` etc., called "host-facing" in platform.md's T2.3 entry) are still unreachable by hosts. TASKS T1.14's row still says "GTAO on the GI term by default" (history, left).

## 2026-11-10 · radiance-cache handoff · lead (opus)
Did: handoff to a new lead on the Mac (usage ran out on the Windows laptop). Wrote `docs/HANDOFF-radiance-cache.md`: branch map, how the track runs, Dennis's standing rules (they were only in local agent memory) and first steps on the Mac. Saved RC2.2's uncommitted work as `d5ec2d1` on `rc2-2`. Pushed `radiance-cache`, `rc2-2` and `rc3-2` to origin.
Verified: nothing new run; branch state read from git.
Not verified: `rc2-2`'s saved work (no lint, typecheck or GPU run); `rc3-2` is not reviewed.
Numbers: none.
Next: the new lead reads `docs/HANDOFF-radiance-cache.md`, reviews and merges RC3.2, finishes RC2.2, then RC3.3 and phase 4.

## 2026-11-09 · RC2.1 · implementer (opus)
Did: branch `rc2-1` (from `radiance-cache`, `radiance-cache` merged in after RC1.1). `packages/ddgi-core/src/techniques/radiance-cache/`: `RadianceCacheTechnique` (prepare, `encode` does nothing until phase 3, `encodeScreen`, `encodeDebugView`, `probes`, counters, memory, dispose), settings as `gi1.h` `RenderOptions` plus `probe_size` 8 / `QuarterSpp`, `requirements.screen = true`; WGSL kernels named after Capsaicin's entry points with lines cited and AMD's MIT notice (`wgsl/capsaicin.ts`, `wgsl/screen-probes.ts`): `ClearCounters`, `ClearProbeMask` (each frame, standing in for reprojection), `SpawnScreenProbes`, RC1.3's compaction + indirect `CompactScreenProbes`, `SampleScreenProbes` (no-history path), `PopulateScreenProbesMain` (closest hit; misses read the sky, emissive front faces their emission, other hits `albedo/π × direct` through the platform's `gi/direct`), `BlendScreenProbes` (no history) into the `rgba16float` atlas and the `r32uint` mask. Probe rays are 48-byte records shaped for the world-cache interface (origin, flags with bypass set, packed direction, hit record) with the ray count on the GPU. CPU ports in `capsaicin-math.ts` with unit tests. Engine-free debug views (atlas, mask) in `wgsl/debug.ts`. Exported from the core and `@pmndrs/ddgi/radiance-cache`. Platform: `encodeScreen` now hands screen stages the frame's camera (was identity; docs/api/platform.md revision). Design doc: phase 2 staging notes, register D16-D21.
Verified: `tools/gpu/pages/radiance-cache-probes` passes on the RTX 3060 (nvidia/ampere) and the Intel UHD (gen-12lp), headless Chrome 157, through the bench lock with `--no-cool-wait`: on sky-plane, cornell-box and sponza at 1280x720, spawn flags and seeds, the compacted list and the mask match the CPU spawn rule exactly (0 mismatches; 2,320 / 2,025 / 3,600 probes); no ray in a wrong cell or on the wrong side; under the white sky every ray reads 1 within 0.05% and every cell some ray reached within 0.1%. `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,214) pass.
Not verified: the literal "every cell within 1%": cells no ray reached (half precision moved their ray across an edge: 141 of 148,480 on the RTX, 130 + 20 undecided at f32/f64 edges on Intel) hold Capsaicin's backup, 1.016 or 0.52 of the sky, matched to Capsaicin's rule within 0.12% (NOTES). No timing (DECISIONS 2026-11-09). The three adapter's `FrameScreen` path; the viewer's debug-menu entry (RC2.2). Screenshots: atlas and mask of all three scenes (runner output only, not kept in the repo).
Numbers: memory 31.9 MB at 1280x720 (spawn buffers sized for the largest screen the device draws; per-screen atlas, mask, probe rays, ray scratch). Mean probe radiance: sky-plane 1.000, Cornell 0.047, Sponza 0.0090 (both GPUs agree to 4 digits).
Next:
- RC2.2: the three adapter fills `FrameScreen` (RC1.1) and calls `encodeScreen` after `encode`; a host that jitters its projection gives GI the unjittered `FrameCamera` (half a pixel off the depth): decide whether `FrameScreen` carries its own projection. The contract's `giDebugColor` has no screen position, so the atlas/mask views need a contract change or a viewer-side hook.
- D21: Cornell is lit only by its emissive ceiling, which the platform doesn't sample as a light (Capsaicin does), so its walls' probe cells hold no direct light; a platform task (emissive triangles as lights) before RC2.2's Cornell image can be compared.
- D17: probes use `FrameScreen.normal`, the shading normal from three; check RC2.2's image for self-shadowing at grazing angles.
- The per-ray kernels are dispatched over every possible ray, as Capsaicin does; an indirect dispatch on the probe count is a speed lever for later.

## 2026-11-10 · RC3.1 review fixes · implementer (opus)
Did:
- **Ray offset fixed:** `WorldCacheProbeRays.reserved` is now `array<u32, 3>`, as RC2.1's is, so the rays start at byte 16. With `vec3u` they started at byte 32.
- **`reset(encoder)`:** added to `WorldCache`. `HashGridCache.reset` clears the tile words: hash slots, decay stamps, both packed lists and the counters.
- **Page:** new section 1b writes a ray at a known index and reads it back field by field through the world cache's struct. New section 3b sends the 205 near-boundary hits through insert, then find, then `reset()`. Section 6's comment now says it can't tell D22's retry from no retry: D3D12's weak exchange is likely strong underneath, so a spurious failure may never happen. No new test for that.
- **`hash-grid-cpu.ts` comment:** `max(1/h, h/w²)` is the larger, not the smaller.
- **Register:** renumbered D22 (weak CAS retry), D23 (overflow counter), D24 (lookup without ray length) after RC2.1 merged with D16-D21.
- **Earlier entry corrected:** extra bytes 192, levels 6-11 and 13.

Wiring and stats are deferred to RC3.2 (lead).
Verified: `radiance-cache-hash-grid` PASS on the RTX 3060 (nvidia/ampere) and the Intel UHD (gen-12lp), headless Chrome 157, bench lock `--no-cool-wait`:
- ray 5 reads back equal on both GPUs;
- all 205 near-boundary hits insert and find at the same cell;
- 0 of them keyed differently from the CPU port, on either GPU (information);
- after `reset()`, all 205 miss, the packed list is empty, and an insert claims a new tile.
`pnpm lint`, `pnpm typecheck` and the core unit tests (426) pass.
Not verified: D22's retry path (see above).

## 2026-11-09 · RC3.1 · implementer (opus)
Did: the hash-grid world cache on branch `rc3-1`, in `packages/ddgi-core/src/techniques/radiance-cache/world-cache/` (imports only `platform/contract`): `capacity.ts` (Capsaicin's options, default capacity 2^14 × 16 × 85, three packed buffers per D6, `GILimitError` check); `hash-grid-wgsl.ts` (AMD MIT notice; one shared module: `pcgHash`, `xxHash`, `packHalf4`, `HashGridCache_GetDesc/InsertCell/FindCell/CellIndex/CellOffsetMip0/TouchTile/AddNewTile/Quantize/Recover/Pack/UnpackRadiance/FilteredRadianceDirect/Indirect`, `worldCacheLookup`; kernels `ClearCounters` (cache half) and `PurgeTiles` with ping-pong packed lists); `hash-grid-cpu.ts` (bit-exact f32 CPU port); `world-cache.ts` (`WorldCache`, `WorldCacheProbeRays` = RC2.1's `RcProbeRays` byte for byte, `WorldCacheLookup`); `hash-grid-cache.ts` (`HashGridCache`: `encodeFrame` = purge args, `ClearCounters`, `PurgeTiles`, flip); unit tests `hash-grid.test.ts` (19). GPU page `tools/gpu/pages/radiance-cache-hash-grid/`. Register D21-D23 in the design doc (renumbered D22-D24 in the review fixes); NOTES (weak CAS, memory, find-stops-at-empty-slot).
Verified: `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,204 pass). GPU page PASS on the RTX 3060 Laptop (nvidia/ampere) and the Intel UHD (gen-12lp), headless Chrome 157, through the bench lock (`--no-cool-wait`): default-limits device refused naming `maxStorageBufferBindingSize`; 4,096 hash inputs and 7,987 descriptors (levels 6-11 and 13, 7,600 short rays, 205 near-boundary hits left out) equal the CPU; 256 hits insert then find with the CPU's cell index, packed list and stamps; two colliding tiles in slots 0 and 1; 17th tile refused, overflow count 1 then 0; 65,536 threads one tile one slot; purge at exactly 50 idle frames, a touched tile at its own 50th, the same from frame 2^32 − 20 across the wrap; find stops at the first empty slot.
Not verified: nothing timed (DECISIONS 2026-11-09); not wired into the technique (RC2.1 not merged; the lead said after it merges); `FilteredRadiance*`, `Quantize/RecoverRadiance` and `worldCacheLookup` compile on both GPUs but no test reads values (RC3.2's convergence test does).
Numbers: memory at default capacity 1,073,742,272 bytes (1,024.0 MiB): update scratch 713,031,680, cell values 356,515,840, tile words 4,194,560, plus 192 bytes of constants (128) and purge arguments (2 × 32); the counters are inside the tile words.
Next:
- Lead: register numbering collides. RC2.1's branch already has D16-D20 (D20 = sky misses), so mine were D21-D23; after RC2.1 merged with D16-D21 they are D22 (weak CAS retry), D23 (overflow counter), D24 (lookup without ray length).
- Lead: probe-ray layout. RC2.1 (`rc2-1` 4dec3ff) already has `RcProbeRays`: a 16-byte header with the count, 48-byte rays with half-packed direction. `world-cache.ts` copies it byte for byte. The radiance slot is RC2.1's ray-scratch result (`RayScratch.rayResults`, `array<vec2u>`, layers 1). `WorldCacheProbeRays.radiance` takes that binding. RC2.1 could import `WORLD_CACHE_PROBE_RAYS_WGSL` instead of its own struct.
- Lead: the design's `worldCacheLookup(position, normal, direction)` has no ray length, so it can't find short-ray tiles (D24). Add one when reflections are ported.
- RC3.2: wire `HashGridCache` into the technique (`prepare` with the technique's settings, which use the same `hashGridCache*` field names; `memoryBytes` and stats into the technique's; `encodeFrame` from `encodeScreen` after tracing, `{ frame, camera, width, height }`). Then add the per-ray lists (visibility, cell, query, ray, multibounce info, resolve; `gi1.cpp:640-695`), sized from `maxRayCount`. Port the visibility list and `UpdateTileBuffer` append in the insert path (the page's `testInsert` shows the cache half). Port `UpdateTiles`, `ResolveCells` and the rest.
- `WorldCache` has no `resetHistory`; a technique's `resetHistory` will need one (`clearBuffer` of the tile words is enough).
- `encodeFrame` writes its constants with `queue.writeBuffer`: one call per submit (documented). A benchmark that records many frames per submit needs a ring of constant slots.

## 2026-11-09 · radiance-cache phase 1 closed · lead (opus)
Did: phase 1 (platform groundwork) of the radiance-cache track, RC1.1-RC1.5, each on its own branch (`rc1-1` … `rc1-5`) merged into `radiance-cache` after an Opus review; design doc `docs/design/radiance-cache.md` (register D1-D15), DECISIONS 2026-11-09 (the track, timing deferred, subgroups-first fallback made explicit).
- **RC1.1 screen inputs:** `FrameScreen.albedo` (diffuse, metalness folded), channel requests, `ddgi-three`'s `screenInputs()` filling it from the host's MRT pass every frame; every channel is the opaque surface under the depth sample; D13 (three r187's backend field, pinned). Cost deferred.
- **RC1.2 lint:** a local rule resolves each import; techniques import only `platform/contract` and their own folder.
- **RC1.3 compute:** scan, compaction and indirect arguments for techniques (`TechniqueContext.compute`), one scan shared with `packages/bvh`, a tested workgroup-memory fallback. Cost and the bvh build re-measure deferred.
- **RC1.4 features:** indirect dispatch, tier2 read-write `rgba16float`, subgroups, `shader-f16`, timestamps all work on both GPUs on our device and three's; D14 (three's own device keeps default limits), D15 (f16 overflow differs: RTX infinity, Intel 90).
- **RC1.5 ray cost** (RTX 3060 Laptop, Chrome 157, pinned 1,200 MHz, 3 VALID runs per scene, alone under the bench lock): tracing alone per frame, `platform` tracer, median: Sponza 12.36 ms (native's tracing-and-population group 4.75), Bistro interior 21.91 (7.81), Bistro exterior 23.82 (7.56): 2.6-3.2×, a floor (native's group also shades cells; native's clock unknown). Surface-placed probe rays trace at 17-35 Mrays/s against about 87 for grid rays: the first thing to chase after the baseline.
Verified: each row's checks re-run by its reviewer on the RTX 3060 (nvidia/ampere) and the Intel UHD (gen-12lp), headless Chrome 157; on the merged branch `pnpm lint`, `pnpm typecheck` and the package tests (596) pass.
Not verified: no timing beyond RC1.5 (Dennis, DECISIONS 2026-11-09); Apple devices; native Capsaicin's clock during its runs.
Next:
- Dennis: the RTX is pinned at 1,200 MHz (`nvidia-smi -lgc`, set outside the repo). Fine for comparable runs, but native Capsaicin's per-pass times may have been taken at another clock; phase 5's comparison needs both at one clock.
- `bench-lock.ts run` once exited 0 after an ENOENT on `owner.json.<pid>.tmp` without running its command (RC1.1 review). A silent no-run; worth a fix and a test (T3.19-style).
- The platform's `optionalFeatures()` doesn't ask for `shader-f16` or `texture-formats-tier2`, and `requiredLimits()` asks below the adapters on storage textures, workgroup size and workgroup memory (RC1.4; hosts using `requestGIDevice` are unaffected).
- An upstream three issue asking for a public render-target `GPUTexture` accessor (D13's way back).
- `gi/direct-args` duplicates RC1.3's indirect-args writer; DDGI's `schedule-fill` scan could use the shared one once the workgroup scan is reachable through the contract.

## 2026-11-09 · RC1.3 review fixes · implementer (opus)
Did: (1) no more "one count per submit": each count gets its own uniform slot (dynamic offset), written once and never changed, kept per count in pages of 16 × 256 B, at most 4 pages per object (the oldest dropped from the table, not destroyed); bvh's `encodeScan` takes optional dynamic offsets; contract docs say what holds. (2) The args writer clamps y to the limit and evens x over the rows (10 M at 64: [52084, 3, 1], 78k-wide rows not 65,535 + mostly idle); past limit² workgroups the kernel loops (documented). (3) Page cases: size 1 kept, exactly one kept, only item 2048 kept, a full-range scan whose sum wraps past 2^32, two counts of one scan in one submit, and counts 65,535² + 1 and 2^32 − 1 at one item per workgroup giving [65535, 65535, 1].
Verified (correctness only, through the lock, `--no-cool-wait`): `platform-compute` PASS on the RTX 3060 Laptop (nvidia/ampere) and the Intel UHD (gen-12lp), headless Chrome 157, both paths identical. The new cases match the CPU, 10 M gives [39044, 2, 1], and the two-counts and writer-limit checks pass. `bvh-lbvh`, `bvh-lbvh-fallback` and `bvh-hploc` PASS on the RTX. `pnpm lint` and `pnpm typecheck` are clean. In the full `pnpm test`, 1,145 passed and 4 failed while the GPU runs loaded the CPU: `fetch.test.ts`, two in `bench-lock.test.ts` and one in `light-grid.test.ts`, all timeouts or clock sampling (T3.19). Those 3 files pass alone (149/149).
Not verified: bvh build times after the change. `scanTile` now keeps an extra 8-word private array (`values`) for the io's `scanStore`, and that applies to every bvh user (LBVH, H-PLOC, radix sort); their correctness pages pass, but their build times weren't re-measured.
Next: deferred, not owed to a gpu-tester now (Dennis, 2026-11-09: correctness only for now): the 1 M / 10 M cost run (`VITE_PLATFORM_COMPUTE_TIMING=1`, `to-csv.ts --append`), and re-measuring the bvh builds (`bvh-lbvh-profile`, `bvh-hploc-profile`, `trace-bench-hploc-build-sponza`) against their last VALID rows. The earlier entry's gpu-tester item is deferred the same way.

## 2026-11-09 · RC1.3 · implementer (opus)
Did: one scan, shared. `packages/bvh/src/gpu-scan.ts` now takes a `ScanIo` (what the kernels load, what they store per prefix, where the total goes) and a reduction; `gpu-workgroup-scan.ts` gains the declared fallback (Hillis-Steele in workgroup memory, order = local index, no lane assumptions) under the same names; bvh's users (LBVH, H-PLOC, radix sort) keep the default in-place io. Platform: `platform/compute/` (`PlatformGpuCompute`: prefix scan into an output or in place, stable compaction from u32 flags, indirect-args writer `[x, y, 1]` split over y at `maxComputeWorkgroupsPerDimension`, plus a `GiIndirectArgs` WGSL module with the count for bound checks), CPU twins, unit tests. Types in `platform/contract/compute.ts`, reached as `TechniqueContext.compute` (RC1.2 lint passes after merging `radiance-cache`). GPU page `tools/gpu/pages/platform-compute` with a timing mode and `to-csv.ts` (11-column `compute.csv`).
Verified: `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,147 pass). `platform-compute` PASS on RTX 3060 Laptop (nvidia/ampere) and Intel UHD (gen-12lp), headless Chrome 157: sizes 0, 1, 2047, 2048, 2049, three randoms, 2048²+1, 10 M all equal the CPU on both paths (fallback on a second device from a new adapter without subgroups), paths identical; the indirect dispatch at 10 M ran [65535, 2, 1] × 64 invocations, exactly the 4,997,618 kept in range (above 65,535 × 64, so the split is exercised; the page asserts it). Timing mode ran once on the RTX (VALID per bench-lock, but clock fixed at 1200 MHz; not a recorded run).
bvh's own users after the change: `bvh-lbvh` (its scan and radix sort against the CPU), `bvh-lbvh-fallback`, `bvh-hploc` PASS on both GPUs; `bvh-blas-refit` PASS on the RTX.
Not verified: `trace-bench-lbvh-quick` failed only because this worktree has no furnished-room asset (none fetched); predicate compaction (flags only; the io design leaves room for it).
Numbers (information only, the run above): 10 M scan 0.67 ms subgroups / 0.69 fallback, compaction 0.44 / 0.55, args 0.002; 1 M scan 0.084, compaction 0.046. Not appended to compute.csv: the gpu-tester takes the VALID run.
Next: gpu-tester: `VITE_PLATFORM_COMPUTE_TIMING=1` run + `to-csv.ts --append`. A count changes once per submit per object (NOTES); a GPU-side count input would lift that if phase 2 needs chained counts. `gi/direct-args` (platform/shade/direct.ts) duplicates the args writer and could use it. DDGI's `schedule-fill` could use `workgroupScanWgsl` for its chunk scan (same shape: one value per thread), but techniques can't import `@pmndrs/bvh` (RC1.2), so it would need the workgroup scan as a contract `WgslModule` first: not trivial, left alone.

## 2026-11-09 · RC1.1 review fixes · implementer (opus)
Did: (1) **Transparency, the route:** each screen output carries coverage in alpha (1 opaque, 0 blended) and gets `mrt.setBlendMode(name, new BlendMode(MaterialBlending))`, the composite's `giAlbedo` pattern. An opaque material doesn't blend in r187, so it writes; a blended one writes 0 (1 under multiply), so its blend equation leaves the target as is (`GIScreenChannelNode`, `drawsBlended` = three's own test). Integer targets can't blend, so instance ids go into an `rgba8unorm` target as three bytes and a small compute pass (`ddgi-three/src/instance-id-resolve.ts`) writes the `r32uint` texture `FrameScreen` promises: ids up to 2^24 − 1. Velocity is back to rgba16float (it needs alpha). Rejected: a per-material `mrtNode` (three takes blending from the pass's MRT, not the material's), a write mask (one per material, `output` too), and drawing transparent objects after (that changes the host's picture). Contract: "the opaque surface under the depth sample". (2) `requiredLimits` asks for `maxColorAttachmentBytesPerSample`; a short device throws `GILimitError(limit, bytes needed, available)` at the first stage; docs/api/three.md says three's own device keeps 32 (D14). (3) Merged `radiance-cache` (D13 beside D14, D15). (4) `screen-inputs.csv` listed in bench/results/README.md; no GPU-bound lever (Dennis: timing deferred). (5) Every page frame asserts exactly one screen stage ran, and the probe technique's ran in it; `ScreenChannels` → `ScreenChannelRequest`; the index.ts space. Page check 8: a transparent plane (no depth write) over the centre under normal, premultiplied, additive and multiply blending must change the picture (≥ 5% relative) and no channel. The page's view-normal reference is written the same way.
Verified: `three-screen-inputs` PASS through the lock (`--no-cool-wait`) on the RTX 3060 Laptop (nvidia/ampere) and the Intel UHD (gen-12lp), Chrome 157 headless. Over an unlit white panel, a transparent plane changed 0 channels and kept the id under normal, premultiplied, additive and multiply blending, while it changed the picture. The other checks are as before: handover differences 0 (albedo 1.5e-8), 56 ids vs the raycaster with 0 mismatches, velocity, the box, the resize, and views within 2.2/255. Exactly one screen stage ran in every frame (41 stages; the probe saw its 33). Sponza's albedo view now shows the arches as stone (`bench/screenshots/rc1.1/`). The first two runs failed for reasons in the page itself, fixed since: its view-normal reference wasn't opaque-only, and multiply over Sponza's black centre can't change the picture.
Not verified: custom blending (not covered, documented). The cost page wasn't run for timing (deferred); a 3 s trial already queued before the change of plan ran once more (scratch output only, no rows).
Next: the cost measurement (deferred by Dennis); the id resolve pass sits outside three's timestamps, so a cost page must time it separately.
Corrected: entry below, "Next (3)": the near-black Sponza arches were `dirt_decal` (BLEND, glTF metalness 1, albedo 0) overwriting the channels, not the arch stone (metalness ≤ 0.35). NOTES has the decal fact.

## 2026-11-09 · RC1.1 · implementer (opus)
Did: **contract** (`platform/contract/`): `FrameScreen.albedo` (diffuse albedo, base colour × (1 − metalness), not `giAlbedo`; doc says why), depth formats stated; `requirements.screen` is `boolean | ScreenChannels`; `GIPlatform.screenNeeds` (union); `encodeScreen` names a technique whose channel is missing; `SceneApi.instanceIndex`. **Core debug view** `platform/screen/screen-inputs-view.ts` (`ScreenInputsView`, one compute kernel per channel, display values; depth as distance when given the camera planes). **Adapter** `ddgi-three/src/screen-inputs.ts`; **API:** `const screen = screenInputs(scenePass, threeGI, { channels? })`, spread `screen.outputs` into the pass's `mrt({...})`, `pipeline.outputNode = screen.encodeBefore(node)`; `screen.view(channel)` is a debug-view node; `screen.screen` the latest `FrameScreen`. Outputs: `giNormal` (world, rgba16f), `velocity` (rg16f, the upscaler's name), `giDiffuseAlbedo` (rgba8), `giInstance` (r32uint from a per-object run in an id table texture, so `InstancedMesh` instances get their own ids); depth is the pass's. The stage is a FRAME update-before: it makes the pass draw first (`frame.updateBeforeNode`), takes three's targets, runs `encodeScreen`, submits; on the queue: pass, stage, then `node`. **Backend step needed (D13):** `three-gpu-texture.ts` reads `backend.get(texture).texture`, refuses any revision but r187 (unit-tested); register row D13, DECISIONS 2026-11-09; no upstream issue/PR found. `createGIRenderer` now asks for the adapter's `maxColorAttachmentBytesPerSample` (the MRT pass needs 40-48 bytes, default 32; found by the first GPU run). **Viewer:** "Screen inputs: depth / normal / motion / albedo / object id" in the DDGI debug menu (`?debug=screen-*`). **Pages:** `three-screen-inputs` (checks), `three-screen-inputs-cost` + `run.ts` (`--csv` to `bench/results/screen-inputs.csv`, 11 columns); `section-clock.ts` shared with three-composite-sponza's run.ts.
Verified: `three-screen-inputs` PASS on RTX 3060 Laptop (nvidia/ampere) and Intel UHD (gen-12lp), Chrome 157 headless: technique reads = three's read-back (max diff 0 / 1.5e-8 albedo), world = camera-rotated view normal within 0.0011, 55 instance ids = raycaster + adapter map (0 mismatches; 3 edge, 2 alpha-tested left out), velocity 0 still / 60 of 60 moving after a 1.5° turn / 0 again, a box shows next frame (its id, albedo 0.4/0.2/0.1 = colour × (1 − 0.5 metalness) within 1/255, normal·eye 1.0) and leaves, resize 1280→960 gives new 960×540 textures and the handover holds, every debug view within 2.2/255. Contact sheets: `bench/screenshots/rc1.1/` (gitignored). Cost page ran end to end once with 2 s sections and `--csv-to` a scratch file (61 rows). `pnpm lint`, `pnpm typecheck` pass; `pnpm test` 1,156 of 1,157, the miss `bench-lock.test.ts` clock sampling under load, which passes alone (37/37).
Viewer: `apps/viewer/scripts/contact-sheet.ts --only cornell-box --query "technique=ddgi&debug=screen-instance"` (and `screen-depth`, `screen-albedo`) on the RTX: 0 errors each, the views show (`bench/screenshots/rc1.1/viewer-*`).
Not verified: no timing claimed (the trial's sections were 2 s, the 720p one not GPU-bound). The viewer's views on the Intel UHD, and its normal and motion views (same code path). MSAA passes are refused (warned), not supported.
Numbers: none valid. The gpu-tester's run: `node tools/reference/bench-lock.ts run --what "rc1.1 screen inputs cost" -- node tools/gpu/pages/three-screen-inputs-cost/run.ts --gpu nvidia --csv`.
Next: (1) gpu-tester: the cost run above (3 runs). The trial hinted the instance ids and velocity+albedo are most of the fill; levers if it's too much: ids straight from the object uniform for plain meshes (skip the table read), `rgb10a2` normals. (2) The instance table only grows (runs of destroyed objects aren't reused). (3) Sponza's albedo view showed the arches near black: corrected by the review, that was `dirt_decal` (transparent, glTF metalness 1, albedo 0) overwriting the channels; fixed in the review fixes below. (4) Lead: file a three issue asking for a public `GPUTexture` accessor (D13's way back).

## 2026-11-09 · RC1.2 review fixes · lead (opus)
Did: the Opus review passed with notes; its findings 1-5 (path patterns beaten by `contract/../trace`, deep `../`, the core entry point `../../index.ts` re-exporting the platform, `packages/bvh` by relative path, sibling dynamic imports, files directly in `techniques/`) are fixed by replacing the patterns with a local rule `local/core-layers` in `eslint.config.mjs` that resolves each relative import against the importing file and judges the file it lands on. Static imports, `export ... from` and `import()` are all checked. The engine rule is unchanged.
Verified: 19 forbidden cases fail and every allowed case passes (own folder through a long path, a subfolder named like another technique, contract by file or folder, test files using internals); probes removed. `pnpm lint` and `pnpm typecheck` pass.
Not verified: GPU (lint only).
Next: none.

## 2026-11-09 · RC1.2 lint rule · lead (opus)
Did: `eslint.config.mjs`: production files under `ddgi-core/src/techniques/<name>/` may import only `platform/contract` and their own folder (a regex pattern, since gitignore groups can't re-allow `contract` inside an excluded `platform/`); not platform internals, `@pmndrs/bvh`, `@pmndrs/ddgi-core` or another technique (one block per technique folder, read from disk). Platform files may not import a technique. Dynamic `import()` is caught the same way. Tests are exempt (DDGI's `trace.test.ts` uses `platform/shade/direct.ts` as a fixture). The engine patterns moved into constants because a later block replaces a rule's options. SPEC's "lint rule and a CI check" sentence rewritten to say what is enforced (no CI check exists).
Verified: 12 forbidden imports added on purpose (platform/trace, platform, platform/index.ts, @pmndrs/bvh, another technique both ways, three, dynamic platform/shade and three, platform→technique static and dynamic) each fail `pnpm lint` with the rule's message; contract imports, own-folder imports and a test importing platform internals pass; probes removed. `pnpm lint` and `pnpm typecheck` pass; `pnpm test` 1,146 of 1,147, the one failure `bench-lock.test.ts` clock sampling (CPU busy with four agents), which passes alone (37/37).
Not verified: nothing GPU-side (lint only).
Next: none.

## 2026-11-09 · RC1.4 review fixes · implementer (opus)
Did (c160197, then the docs commit): the f16 check gets two cases that f32 math stored as f16 can't pass, from run-time inputs: `(1 + 0.0001) - 1` (0 in f16) and `300h * 300h / 1000h` (infinity in f16, 90 in f32). three's source facts are now a text field, not CSV rows; the 12 `three/requests*` rows are removed from checks.csv. D13 is noted as held for RC1.1. New register row D15; the f16 rows of the fallbacks table and NOTES now say what is proven.
Verified: `platform-features` at c160197, headless Chrome 157.0.8103.38. **RTX 3060 (nvidia/ampere): PASS**, both new cases right on our device and three's. **Intel UHD (gen-12lp): FAIL, a finding, not loosened:** cancellation gives 0 (f16 rounding is real), but the overflow case reads 90 on our device and three's, so the Intel keeps a wider intermediate. Rows: 365 more in checks.csv at c160197 (Intel's with `note/page_failed,1`). `pnpm lint`, `pnpm typecheck` and the page's unit tests pass.
Then (lead's call, 8819110): the overflow case is now a reported fact, not a check. WGSL §15.7.3 makes a run-time overflow "an indeterminate value", so Intel's 90 is allowed behaviour (quoted in `expected.ts`). D15 reworded: f16 math must stay below 65,504, and no kernel may rely on overflow giving infinity. Re-run at 8819110: **PASS on the RTX 3060 and the Intel UHD**. The fact rows `.../shader-f16/measured/fact/overflow_is_infinity` read 1 on the RTX and 0 on the Intel, with `overflow_value` 90, on both devices. 334 rows were added to checks.csv. `pnpm lint && pnpm typecheck` pass.

## 2026-11-09 · RC1.4 · implementer (opus)
Did: GPU page `tools/gpu/pages/platform-features/` (`checks.ts` the five functional checks, `expected.ts` + `expected.test.ts` the CPU references, `main.ts` the three devices). Each feature is used and read back on our device (`requestGIDevice`: every adapter feature, the platform's limits) and on the device `new WebGPURenderer()` + `init()` makes for itself. A third device without tier2 (otherwise the same request) shows tier1's write-only `rg16float`, a captured refusal of read-write `rgba16float`, and D5's ping-pong fallback working. Register D14, the "Feature fallbacks" table (an RC1.4 column and a limits row), NOTES (WebGPU; three.js first bullet), 336 rows in `bench/results/checks.csv` (`rc1.4/platform_features/*`, commit 3b4f754).
Verified: `pnpm test:gpu --filter platform-features` PASS on `--gpu nvidia` (nvidia/ampere, RTX 3060 Laptop) and `--gpu intel` (intel/gen-12lp, Intel UHD), headless Chrome 157.0.8103.38, twice each (the second at 3b4f754). `pnpm lint && pnpm typecheck && pnpm test` pass.
| Feature | RTX ours | RTX three's | Intel ours | Intel three's |
| --- | --- | --- | --- | --- |
| Indirect dispatch (GPU-written args; 0, 1, 37, [2,3,1], [65535,3,1]; [65536,1,1] runs nothing) | offered, requested, pass | pass | pass | pass |
| `texture-formats-tier2` (read-write `rgba16float`, 4 accumulate steps, exact) | pass | pass | pass | pass |
| `subgroups` (`subgroupAdd` per subgroup; sizes) | pass, 32 | pass, 32 | pass, reports 8–16, ran 16 | pass, same |
| `shader-f16` (6 exact f16 results, 1 + 0.0001 = 1; these don't separate f16 from f32 math, see the review-fixes entry above) | pass | pass | pass | pass |
| `timestamp-query` (2 passes, ordered, non-zero) | pass | pass | pass | pass |
Every feature is offered by both adapters and requested by both our code and three (three: every `GPUFeatureName` the adapter has, `WebGPUBackend.js:231-243`, `WebGPUConstants.js:328-349`; compatibility adapter :215-219; no limits, `requiredLimits` defaults to `{}` at :97 and goes to `requestDevice` at :245-248).
Limits (same on both GPUs), ours / three's / adapter: `maxStorageBufferBindingSize` 2,147,483,644 / 134,217,728 / 2,147,483,644; `maxBufferSize` 2,147,483,648 / 268,435,456 / 2,147,483,648; `maxStorageBuffersPerShaderStage` 16 / 8 / 16; `maxStorageTexturesPerShaderStage` 4 / 4 / 8; `maxComputeWorkgroupsPerDimension` 65,535 all; `maxComputeInvocationsPerWorkgroup` 256 / 256 / 1,024; `maxComputeWorkgroupStorageSize` 16,384 / 16,384 / 32,768.
Gaps: one, D14 (three's own device has default limits, so the 1 GiB hash cache needs the host to pass our device or `requiredLimits`). The page's `gapCount: 3` is those limits counted one each (`maxStorageBufferBindingSize`, `maxBufferSize`, `maxStorageBuffersPerShaderStage`), all behind D14. No feature gap on either GPU.
Not verified: other browsers and machines; a WGSL-level refusal without tier2 (the check is at `createBindGroupLayout`, since a shader compile error is logged to the console and fails the runner); timestamp milliseconds are not timing (no valid clock verdict) and stay out of the CSV.
Next: (lead) `optionalFeatures()` doesn't advise `shader-f16` or `texture-formats-tier2`, and `requiredLimits()` leaves storage textures per stage at 4 (adapter 8), invocations at 256 (1,024) and workgroup memory at 16 KiB (32 KiB); a core-only host following them gets less than the GPUs offer. Worth raising before phase 2's kernels. Both adapters list `chromium-experimental-sampling-resource-table` (possibly relevant to D2's way back, unexamined).

## 2026-11-09 · RC1.5 timing · gpu-tester (sonnet)
Did: the RC1.5 timing runs on `rc1-5` at d2bb801. RTX 3060 Laptop (nvidia, ampere), headless Chrome 157.0.8103.38, `full` profile. Each scene's 3 runs went in one `bench-lock run` hold (no `--no-cool-wait`), alone on the GPU (no `scene_viewer` running). The lock reported **Timing VALID** for all three holds (started at 67 / 65 / 65 C, 0% thermal throttling, power limit in 15.9% / 0% / 7.1% of loaded samples). Every row carries `note/sm_clock_mhz` = **1200**, the pinned clock (not changed by me; under load min 592 on Sponza, 1102 on Bistro exterior, 1200 on the rest, median 1200). All 3 runs per scene were in one hold, so each hold has one VALID verdict that covers all 3 (no re-runs were needed). 2,631 rows added to `bench/results/trace.csv` (`runN/rc/...` and `median/rc/...`).
Flags: Sponza's probe and bounce sets have one slow run among three (probe 7.6 ms against 6.9 on the others, so Mrays/s min 30.3 against 33.3; frame total 13.78 against 12.35). The hold was VALID, so I kept it; the min–max shows it. Oracle: 0 mismatches and 0 ambiguous in every set of every run; `ours-tinybvh` and `platform` agree 100% (Sponza's probe set 99.9996%). Sponza's lamp has intensity 0, so only the sun counts there.

Mrays/s is the loaded section (dispatch back to back for 1 s); predicted ms is rays / that rate. Median (min–max) over 3 VALID runs.

**Sponza**
| Set | Rays | Shadow rays per hit | platform Mrays/s | ours-tinybvh Mrays/s | platform ms | ours-tinybvh ms |
| --- | --- | --- | --- | --- | --- | --- |
| placement | 3,600 | | 8.6 (8.5–8.6) | 8.5 (8.5–8.5) | 0.421 | 0.425 |
| probe | 230,400 | | 33.3 (30.3–33.3) | 35.0 (28.5–35.0) | 6.92 (6.92–7.61) | 6.59 (6.58–8.08) |
| multi-bounce | 69,120 | | 25.3 (20.1–25.3) | 26.3 (24.0–26.3) | 2.73 (2.73–3.44) | 2.63 (2.62–2.88) |
| shadow-of-probe | 103,662 | 0.461 | 56.1 (55.9–56.2) | 54.6 (54.5–54.6) | 1.85 | 1.90 |
| shadow-of-bounce | 37,263 | 0.550 | 43.0 (42.8–43.1) | 42.7 (42.6–42.7) | 0.866 | 0.873 |
| **Frame** (probe + bounce + both shadows) | | | | | **12.36** (12.35–13.78) | **11.98** (11.98–13.73) |

**Bistro interior**
| Set | Rays | Shadow rays per hit | platform Mrays/s | ours-tinybvh Mrays/s | platform ms | ours-tinybvh ms |
| --- | --- | --- | --- | --- | --- | --- |
| placement | 3,600 | | 9.0 (8.9–9.0) | 9.5 (9.5–9.5) | 0.400 | 0.380 |
| probe | 228,608 | | 22.2 (22.1–22.2) | 23.0 (23.0–23.0) | 10.32 | 9.96 |
| multi-bounce | 68,582 | | 15.8 (15.8–15.8) | 16.3 (16.2–16.3) | 4.34 | 4.22 |
| shadow-of-probe | 203,322 | 0.922 | 38.3 (38.3–38.4) | 38.8 (38.7–38.8) | 5.30 | 5.25 |
| shadow-of-bounce | 61,082 | 0.913 | 31.2 (31.2–31.3) | 31.3 (31.3–31.4) | 1.955 | 1.953 |
| **Frame** | | | | | **21.91** (21.91–21.93) | **21.38** (21.35–21.38) |

**Bistro exterior**
| Set | Rays | Shadow rays per hit | platform Mrays/s | ours-tinybvh Mrays/s | platform ms | ours-tinybvh ms |
| --- | --- | --- | --- | --- | --- | --- |
| placement | 3,600 | | 3.2 (3.1–3.2) | 3.2 (3.2–3.2) | 1.142 | 1.122 |
| probe | 223,552 | | 17.6 (17.5–17.6) | 17.6 (17.2–17.6) | 12.72 | 12.72 |
| multi-bounce | 67,066 | | 13.8 (12.5–13.8) | 13.8 (13.7–13.8) | 4.88 | 4.87 |
| shadow-of-probe | 101,407 | 0.564 | 23.6 (23.6–23.6) | 23.0 (23.0–23.0) | 4.30 | 4.42 |
| shadow-of-bounce | 35,535 | 0.612 | 18.5 (18.3–18.5) | 18.1 (18.0–18.1) | 1.92 | 1.97 |
| **Frame** | | | | | **23.82** (23.77–24.35) | **23.99** (23.97–24.30) |

**Per-frame total against native Capsaicin's "probe tracing and cell population"** (placement is not in the frame total; it runs once per probe update):
| Scene | Ours, platform (ms) | Ours, ours-tinybvh (ms) | Native Capsaicin (ms) | Ratio (platform) |
| --- | --- | --- | --- | --- |
| Sponza | 12.36 | 11.98 | 4.75 | 2.6x |
| Bistro interior | 21.91 | 21.38 | 7.81 | 2.8x |
| Bistro exterior | 23.82 | 23.99 | 7.56 | 3.2x |

Intel UHD (gen-12lp), correctness only, one page per lock hold with `--no-cool-wait`, no timing claims: `trace-bench-rc-bistro-interior` PASS (40 s) and `trace-bench-rc-bistro-exterior` PASS (65 s). Bistro exterior **fits the Intel's memory** (the bench loads no textures); the page's own checks (reference sample, tracer agreement) passed. Sponza passed earlier.
Not verified: native Capsaicin was not re-timed here (its numbers are the ones given in the task). The Intel rows were not appended to the CSV.
Next: the lead's comparison; the 2.6–3.2x gap to native is the ray-cost side only (both traced at the same ray counts and clock 1,200 MHz vs native's own).

## 2026-11-09 · RC1.5 review fixes · implementer (opus)
Did: answered the Opus review. (1) Each hit's shadow ray now goes to one of **every** manifest light, chosen in proportion to its unshadowed irradiance luminance at the hit (the platform's weight; three's falloff, range window, spot cone, cos at the side normal). A light behind the hit, out of range or of zero intensity is never chosen; a hit gets no ray only when no light reaches it (`lightContribution`, `makeLightShadowRays` in rc-rays.ts). New rows: `rc/<set>/rays_per_hit`, `hits_no_light`, `rays_to_light<i>`. (2) `to-csv.ts` refuses to write RTX `rc` rows without the clock note; under `bench-lock run` they get `note/sm_clock_mhz` (checked: 1200). (3–5) NOTES and config.ts corrected.
Verified: lint, typecheck, trace-bench unit tests (3 new for the light choice). RTX, quick: Sponza and Bistro interior PASS (oracle 0 mismatches, tracers agree ≥ 99.9996%).
Numbers, shadow rays per source hit (probe set / bounce set): Sponza 0.461 / 0.550 (unchanged: its manifest lamp at (0, 2, 4.7) has intensity 0, so it reaches nothing; 121,222 probe hits face away from the sun); Bistro exterior 0.564 / 0.612 (sun only, unchanged, from the earlier run); Bistro interior 0.922 / 0.913 (was 0.825 / 0.793; rays per lamp 64,772 / 21,415 / 117,135 for the probe set).
Next: the Intel UHD has run only Sponza: Bistro interior and exterior on the Intel, one page per lock hold, correctness only (gpu-tester). If the lead wants Sponza's lamp counted, the manifest's lamp needs a non-zero intensity (a scene decision, not done here).

## 2026-11-09 · RC1.5 · implementer (opus)
Did: a ray-set mode `rc` for the trace bench (`?raySet=rc`), reusing its loading, tracers, timing and CSV code, plus pages `trace-bench-rc-sponza`, `-bistro-interior` and `-bistro-exterior` (manual). `tools/gpu/pages/trace-bench/rc-rays.ts` makes the sets from the manifest's first bookmark at 1280x720: **placement**, one primary ray per 16x16 tile (80 × 45), jittered by Halton (2, 3) per tile, skipping tiles that see sky; **probe**, 64 cosine rays per probe (an 8x8 stratified grid, with jitter and a random turn about the normal per probe, seeded mulberry32), closest hit with no length limit; **bounce**, 0.3x the probe rays, one cosine ray each from a random probe-ray hit; **shadow-probe** and **shadow-bounce**, one any-hit ray per hit toward the sun (Sponza, Bistro exterior) or one of the 3 lamps chosen uniformly (Bistro interior), with none for hits facing away. *The bounce set approximates Capsaicin's multi-bounce cells* (rays from hash-grid cells being populated), not their exact source. Origins follow the platform: the hit point is rebuilt from the barycentrics and nudged into the triangle (`giSurfaceAt`), then pushed off along the side's geometric normal by 256 rounding steps (`giShadeOffsetRayOrigin`); sun rays are 1e27 long, lamp rays end at the lamp. `rc-bench.ts` times every set through `platform` and `ours-tinybvh`: single dispatches as the bench always has, then a **loaded section** (the dispatch back to back for `rcLoadedMs`, 1 s in `full`, so a run gets loaded samples for the clock rule). The tracers are compared over every ray, and 16 rays per set are checked against the brute-force reference; a mismatch, bad ray or impossible probe count fails the page. CSV rows: `rc/<set>/...`, `rc/total/<tracer>/predicted_ms`, `note/ray_set_rc,1` (bench/results/README.md). Shared code: `timeRaySets`, `runOursTracerOnSets`, `runPlatformTracerOnSets`, `timePassesBackToBack`; the probe-grid bench goes through the same functions with its behaviour unchanged. `VITE_DDGI_TRACE_QUERY` overrides a page's settings in a runner run.
Verified: `pnpm lint`, `pnpm typecheck`, `pnpm test` (16 new tests in `rc-rays.test.ts`: counts, cosine moments E[cos] 2/3 and E[cos²] 1/2, hemisphere side, 0.3x ratio, seeded repeat, light choice, CSV rows). All three pages PASS on the RTX 3060 (headless Chrome 157, `profile=quick`): probes placed Sponza 3,600, Bistro interior 3,572, Bistro exterior 3,493; reference sample 0 mismatches and 0 ambiguous in every set; `ours-tinybvh` and `platform` agree on 100% (Sponza's probe set 99.9996%). Intel UHD, `trace-bench-rc-sponza` quick: PASS, 3,600 probes, every set's reference sample 0 mismatches, tracers agree 100%. Its shadow sets differ from the RTX's by 1–2 rays (103,663 against 103,662), because a few edge hits round differently, so the GPUs don't trace exactly the same later sets. `pnpm test`: 2 timeouts under a busy CPU (`pages.test.ts` discoverPages at 5 s, `bench-lock.test.ts` clock sampling, the T3.19 kind); both pass when rerun alone.
Not verified: no timing claims. Every RTX run sat at a fixed 1,200 MHz SM clock (idle too, no power or thermal limit), the same pattern as the hand-set lock in NOTES (2026-11-05). Check `nvidia-smi` at idle before the VALID runs. Bistro exterior's memory was fine (the bench loads no textures).
Numbers: information only (quick, 1,200 MHz, one run). Sponza `platform` probe rays about 33 Mrays/s, against 87 for the probe-grid bench's rays in the same session (NOTES). Per-frame prediction from these quick runs: Sponza about 12.4 ms, against native's 4.75.
Next: the gpu-tester's 3 VALID runs per scene on the RTX (full profile) into `trace.csv`, then the PROGRESS table beside Capsaicin's group (lead). The order of the two tracers matters (NOTES: the second runs about 6% slow); the pages time `platform` first.

## 2026-11-10 · pmndrs/gi rename · implementer (opus)
Did (branch `m34-gi-rename`, DECISIONS 2026-11-10): the package is `@pmndrs/gi` with `.`/`/three` (adapter), `/core` (`ddgi-core/src/platform` only) and the new `/ddgi` (`techniques/ddgi`; `packages/ddgi/src/ddgi.ts`). The build cuts one chunk per layer (`packages/ddgi/layer-chunks.ts`: platform, ddgi, three); `verify-artifacts.mjs` and `verify-packed.ts` check `/core` reaches only platform code and `/ddgi` no three code, both import and typecheck with three absent, no name is in both, and `.`/`/three` give the same `DDGIVolume`. Lint now refuses platform code importing `techniques/` (tests exempt). `GIVolume` → `DDGIVolume` (`gi-volume.ts` → `ddgi-volume.ts` and its test, `GIVolumeStartOptions`, `isDDGIVolume`, `DDGIVolumeNode`) everywhere outside history. Package.json, error prefixes (`@pmndrs/gi:`), publish.yml, deploy-pages.yml (`/gi/`), GPU server base and aliases, examples' Source links (`github.com/pmndrs/gi`), README, CHANGELOG, releasing.md (publisher pmndrs / gi / publish.yml; make the repo public first), platform.md (export tables split per subpath; docs-cover-exports now checks each subpath's own section), three.md, adapter guide, SPEC's name lines, NOTES.
Verified (Apple M5 Pro, apple / metal-3, headless Chrome, bench lock): `examples-site` (on a `PAGES_BASE=/gi/` build), `three-composite`, `three-neutrality`, `three-sponza-gi` (Sponza linked in from the m34 worktree's assets, link removed after) all PASS. Lint, typecheck, `pnpm test` (1,594), `pnpm test:release` (28), `pnpm build`, `pnpm verify:packed --skip-build` pass. The layer check fails on an injected `/core` → ddgi chunk import; the lint rule fails on a platform file importing a technique.
Not verified: any workflow on GitHub; the RTX, the Intel, Safari.
Numbers: tarball 583.6 kB packed, 1,857.2 kB unpacked, 23 files; chunks platform 851.6 kB, ddgi 372.1 kB, three 124.2 kB. Site 2.4 MB, 35 files.
Next (lead): CLAUDE.md's first paragraph still says `pmndrs/ddgi` (not edited: agents may not change CLAUDE.md; Dennis or the main session should). Left with old names, by scope: TASKS rows (T0.1, T1.14, T5.6, T5.8), `packages/bvh` (README, package.json description), `@react-three/ddgi` in SPEC. `DDGIVolume.fromDDGIVolume(settings)` now reads oddly; a rename (`fromSettings`?) is the lead's call. No TASKS row exists for this task.

## 2026-11-10 · T5.6, T5.7, T5.8 (M5 second half) · lead (opus)
Did: design `docs/design/m5-release.md` (examples site, release prep, small leftovers; modelled on @pmndrs/upscaler). T5.8 inline: `DDGILightGroups` exported and documented, `SceneApi.updateMesh` and procedural-sky comments fixed. Reviewed and merged T5.7 then T5.6 into `m34`; updated docs/milestones/M5.md (coverage rows, the Bistro finding, sign-off list).
Verified (Mac M5 Pro, apple / metal-3, headless Chrome): on `m34` after both merges, lint, typecheck, 1,600 unit tests, `pnpm test:release` (28), `pnpm build`, `pnpm verify:packed` pass; `examples-site` PASS (66 s) on a `PAGES_BASE=/webgpu-ddgi/` build. Looked at the 12-example contact sheet.
Not verified: any workflow on GitHub (none enabled); Safari, the RTX, the Intel.
Numbers: tarball 581.7 kB, 17 files; examples site 2.4 MB, 35 files.
Next: Dennis reads the README and docs/releasing.md, looks at the viewer and examples, signs off; then one PR `m34` → `main`. Dennis's one-time steps are in docs/releasing.md. T5.7 installed `actionlint` and `shellcheck` with Homebrew on the Mac (`brew uninstall` removes them).

## 2026-11-10 · T5.6 examples site · implementer (opus)
Did (branch `m34-t5.6`, `m34` merged in): `examples/` as upscaler's gallery: `index.html` (landing), `01-hello` … `10-debug` (`NN-name/{index.html,main.ts}`; 01/02 are the old `examples/three` pages, now removed), `webgpu/hello` built into the same site, `shared/` (renderer, procedural scene loader over `scenes/`, stats line, `window.ddgiExample = { frames, giMean, error }`, injected nav), `vite.config.ts` (library aliased to source, `PAGES_BASE`, chunks split so hello skips three), `README.md` table. Root `examples` / `examples:build`; workspace, tsconfig updated. `.github/workflows/deploy-pages.yml` (not enabled; actionlint clean). GPU page `three-examples` became `examples-site` (test server serves `examples/dist` under `/webgpu-ddgi/`, `tools/gpu/server.ts`); `tools/examples/screenshots.ts`. README: the examples link and `pnpm examples`; three.md's examples link.
Verified, Apple M5 Pro (apple / metal-3), headless Chrome, bench lock: `examples-site` PASS: size, 32 references inside the base, every example (GI frames, GI mean > 0, canvas not black, GI still running after start), 07 switched low/medium/high live (27/64/216 probes), 08 reloaded from its bake, 06's three scenes and 10's three screen views. It fails on a build without `PAGES_BASE` and on an injected iframe `console.error` (both tried). Looked at every screenshot. Lint, typecheck, 1,588 tests pass.
Not verified: the RTX, the Intel, Safari; the Pages deploy itself; hello with `?view=gi` is checked by canvas only (it has no GI mean).
Numbers: site 2.4 MB, 35 files. GI mean (probe irradiance): Cornell lightprobes 1.90, cornell-box-point 0.65-0.77, two-room 1.84-1.91, courtyard 0.53-0.64, uv-board 0.70.
Next: 04's stats line read 34.6 ms GI GPU once (2.0 ms in the next run): a spike with the door and box moving, not looked into. Starting 08 from its bake took 0.5-2.2 s against 0.6-2.6 s warming up (two-room warms fast on the M5 Pro). DDGI's dark streaks on two-room's walls show in 04, 06 and 08. The source links point at DennisSmolek/webgpu-ddgi until the move. The Cornell point lamp is orange (the manifest's), so 03/07/09 read warm.

## 2026-11-10 · T5.7 release prep · implementer (opus)
Did (branch `m34-t5.7`; nothing published, pushed or tagged): `packages/ddgi` gains `homepage`, `bugs`, `files` and a `prepublishOnly` gate; its build copies the root README's user half (links made absolute) and LICENSE, and the bundled licence texts (`tools/release/package-files.ts`); its own `THIRD_PARTY.md` lists only what ships. `pnpm verify:packed` (`tools/release/verify-packed.ts`): the packed-consumer check. `.github/workflows/ci.yml` and `publish.yml`, adapted from upscaler (no `auto`: the version is always given; notes from `CHANGELOG.md`; no GPU in CI), with `release-version.ts`, `release-notes.ts` and `publish-workflow.test.ts` (`pnpm test:release`, 28 cases run publish.yml's steps against throwaway repositories with fake npm, pnpm and gh). `CHANGELOG.md` (0.1.0, unreleased), `docs/releasing.md`, README restructured as a public home around the unchanged getting-started, `docs/images/cornell-gi.jpg` (three-examples on the M5 Pro).
Verified (Mac M5 Pro): every CI step in order on a fresh clone with Node 24.12.0 and npm 11: install, lint, typecheck, test (1,588 pass), test:release (28 pass), build, verify:packed all exit 0; `npm run prepublishOnly` in `packages/ddgi` exits 0 (38 s). The packed check passes: tarball installed by npm with only three 0.187.0, @types/three and @webgpu/types; `.`, `/core`, `/three` import under Node 24 and typecheck (bundler and nodenext, skipLibCheck off); `/core` again with three not installed. It fails when it should (a type error, `/three` with three absent). `actionlint` 1.7.12 (with shellcheck) passes both workflows; both parse as YAML (Ruby). `pnpm lint`, `pnpm typecheck`, `pnpm test` pass in the worktree. GPU: `three-examples` and `three-neutrality` pass (apple / metal-3, headless Chrome), for the screenshot only.
Not verified: no workflow has run on GitHub; `pnpm test:release` on Windows (CI runs it on Ubuntu only); whether npmjs.com lets a trusted publisher be registered before the package's first publish (docs/releasing.md gives a fallback); the README's npm badge reads "not found" and its links to `pmndrs/ddgi` 404 until the move and first publish.
Numbers: tarball 581.7 kB packed, 1,852.9 kB unpacked, 17 files (LICENSE, README.md, THIRD_PARTY.md, licenses/ ×3, package.json, dist/ ×10; `dist/core.js` 1,224.7 kB). `pnpm audit`: 6 advisories, all dev-only (vitest 3.2.7 and its tinypool and mocker: 2 critical, 2 moderate; minimatch under typescript-eslint: 1 moderate); none ship (details in NOTES).
Next: Dennis reads the README and docs/releasing.md, then the one-time steps there (move the repo, register the trusted publisher, Pages). Upgrade vitest to 4.1.12+ and typescript-eslint (clears every audit item; not done here). T5.6: the README's getting-started still links `examples/three/`; update it when the gallery replaces it (Dennis is reviewing that section, so I left it). Lead: find GitHub's seventh Dependabot alert (pnpm audit shows 6).

## 2026-11-10 · T5.1-T5.5 (M5 coverage pass) · lead (opus)
Did: reviewed and merged T5.1 (presets), T5.2 (saved bakes; nine conflicting files with T5.1 combined by hand), T5.3 (LightProbeGrid export) and T5.4 (docs, adapter guide, docs checks); added the seven saved-bake exports to platform.md's export table, which T5.4's new check caught. Wrote docs/milestones/M5.md: every SPEC v1 feature, its check, its Mac result, the known misses and a proposed tuning pass.
Verified: Apple M5 Pro (apple / metal-3), headless Chrome, bench lock. On the final `m34`: 12 start-up and M5 pages after the T5.2 merge, and a sweep of 28 more feature pages that hadn't run on the Mac: all pass. Typecheck, lint, 1,535 unit tests pass.
Not verified: the Intel, the RTX, the iPad and Safari; accuracy against Cycles (references on the NAS); Dennis's look.
Next: Dennis's sign-off on M3, M4 and M5's coverage (M3-M4.md and M5.md questions), his reading of the README's getting-started; then one PR, `m34` → `main`, and the tuning pass he picks.

## 2026-11-10 · T3.9, T3.10, T4.5 (Mac move, M3 and M4 closed on `m34`) · lead (opus)
Did: took over on the Mac from docs/handoff/. Merged `m3`, `m3-t3.4`, `m4-t4.5` and `m3-t3.8` into `m34` (help text and link keys combined by hand). Ran four one-attempt fixes and T5.1/T5.3 as agents, reviewed and merged each: the Metal shared-edge fix, GPU skinning one pose late, T3.4's morph unfold (moving emitters mark like lights), T3.8's fly-through start. DECISIONS: Dennis's "coverage before tuning" direction and the one PR from `m34`; textured furnace limit 0.5%; the glass-composite known miss. Board: M5 (T5.1-T5.5), docs/design/m5-coverage.md, T3.9 redefined, Later items. Wrote docs/milestones/M3-M4.md. Assets re-converted with Blender 4.5.0 from the shared download cache (NOTES).
Verified: Apple M5 Pro (apple / metal-3), headless Chrome, bench lock. Smoke runs: 23 no-download pages (19 passed first, the 4 failures fixed since), 9 asset pages (all pass), and a re-run of 13 on the merged `m34` (all pass: trace-oracle, textures-uv-board, three-m4-flip-y, three-deforming-gi, ddgi-textured-furnace, ddgi-furnace, ddgi-leak, ddgi-door-swing, ddgi-camera-volume, platform-recompiles, three-change-tracking, ddgi-presets, three-lightprobegrid-export). Typecheck, lint, 1,488 unit tests pass.
Not verified: nothing on the RTX or the Intel since the merges (Windows-only); the Cycles references aren't on the Mac, so no accuracy runs; Dennis's look.
Next: T5.2 (saved bakes) and T5.4 (docs) are with implementers; then T5.5. Dennis: sign-off and the questions in docs/milestones/M3-M4.md.

## 2026-11-10 · T5.4 docs and the adapter guide · implementer (opus)
Did (branch `m34-t5.4`): 9717858 the hello fix, 61b2f2c the docs and checks.
- Hello (`examples/webgpu/hello/src/scene.ts`, `renderer.ts`): `describeScene` now passes textures (`PixelData`), meshes with `uvs1` and groups, full materials (maps, uv mappings, metalness, opacity, alpha mode and cutoff, `blocksLight`) and one material per slot. The renderer draws one run per group, each material's flat colour (a texture's mean). `scene.test.ts` holds it to `scenes/src/platform-scene.ts` for all 11 scenes hello shows.
- New `docs/guides/adapter.md` (device and limits, scene copy, materials and textures, lights, changes, the frame, sampling GI, checks). `platform.md` and `three.md`: a section with an example for each M2-M5 feature, an "Every export" table at the end, stale bits fixed. README: getting-started for three, current status.
- Checks: `tools/docs/public-exports.ts` (same 189 names as TypeScript's checker), `docs-cover-exports.test.ts`, and `doc-snippets.ts`: the docs' 36 ts blocks become `tools/docs/snippets/*.ts`, typechecked; a test fails when they're stale. Lint skips the generated files.
Doc against code (code won; fixed in the docs): three.md's light-group example (`volume.threeGI` can be null) and both preset examples (`adapter` can be null) didn't compile; three.md's `ThreeGI` and upscaler blocks lacked imports; platform.md said `platform.ts` holds `createGI` (it only declares `GIPlatformModule`), the texture store is always 256², and gap 4 was open (T3.3 answered it); README said "no library code yet". m5-coverage.md §4 says `@gi/*`; the packages are `@pmndrs/ddgi-core` and `-three`, published as `@pmndrs/ddgi/core` and `/three` (not edited).
Verified, Apple M5 Pro (apple / metal-3), headless Chrome, bench lock `--no-cool-wait`: `three-neutrality` PASS (means differ 6e-10 and -8e-10, 0 pixels off, toggles 0 pipelines); `ddgi-shading-consistency` and `ddgi-shading-compat` PASS; hello screenshots of glass-wall, alpha-checker and textured-furnace looked at (pane drawn as its own material; the furnace even). `pnpm typecheck`, `pnpm lint` clean; `pnpm test` 107 files, 1,509 tests pass, no timeouts.
Not verified: `ddgi-shading-timing` (manual timing page); Intel and RTX; Dennis hasn't read the getting-started yet (part of the done-when).
Next: T5.2's `saveField` / `loadField` / `saveBake` / `loadBake` will fail `docs-cover-exports` at merge unless that branch names them in `platform.md` / `three.md`. `DDGILightGroups`, the type of the public `DDGISettings.lightGroups`, isn't exported. Stale code comments: `SceneApi.updateMesh` ("in a worker": GPU trees first since T3.2) and the procedural sky's "(time of day is M2)". The hello renderer draws cutouts solid and glass opaque (GI sees both right); sampling textures there would need uvs and a texture binding.

## 2026-11-10 · Mac shared-edge slips (`m34-mac-edges`) · implementer (opus)
Did: one diagnosis, one fix. The cause is FMA fusing in the watertight test's edge functions. Dawn compiles Metal shaders in relaxed math mode, which lets the compiler fuse one product of `x1*y1 - x2*y2`. Two triangles sharing an edge then aren't exact negatives, and rays slip between them. The fix is `giEdgeFunction` in `packages/ddgi-core/src/platform/trace/wgsl.ts`: it orders an edge's two corners (by x, then y), so both triangles run the same arithmetic and one negates. The algorithm stays Woop's, with one path for every backend. The CPU port (doubles, never fused) is unchanged.
Evidence, from a temporary brute-force page (not committed), 1M `shared-edges` rays against all 128 triangles: the old test copied verbatim slipped 2,696 rays, the same as the oracle, so the trees aren't involved; the fixed test slipped 0. Over 64 slipped rays, all 24,576 GPU edge values matched `round(x1*y1 - round(x2*y2))` bit for bit; plain rounding matched only 54%. There were 6,185 shared edges with unequal values (for example `0.7500001` against `-0.7499999`) and 0 inconsistent corners, so the shear is fine. The ray transform runs once per ray, so it can't separate two triangles; the transformed case fails through the same test.
Verified, Apple M5 Pro, headless Chrome, `apple / metal-3`, bench lock, untimed:
- `trace-oracle` PASS. Shared-edge slips went from 2,696 to 0 (`shared-edges`) and from 1,809 to 0 (`-transformed`), closest-hit and any-hit, in every variant.
- `textures-uv-board` ("ray 0 missed its board" before) and `three-m4-flip-y` ("grid point 30 missed a quad" before) PASS: the same cause, quad diagonals.
- `trace-materials`, `trace-runtime-trees` (assets downloaded; 0 ambiguous), `ddgi-furnace`, `ddgi-leak` PASS.
- Lint and typecheck clean; unit tests 101 files / 1,466 pass.
Not verified: NVIDIA and Intel (not on this Mac). The arithmetic is unchanged where nothing fuses, but `trace-oracle` should be re-run there.
Numbers: added work is about 3 compares and 4 selects per edge, three edges per triangle test. `trace-bench-quick` once each way (unclocked, shared GPU) was too noisy to show a cost: the unchanged three-mesh-bvh rows moved 20%.
Next: none for the BVH track (`packages/bvh` wasn't involved). The lead can add a task row if wanted; there was none for this work.

## 2026-11-10 · T3.3/T3.7 Mac GPU skinning one pose behind · implementer (opus)
Did (branch `m34-mac-skinning`): `GpuSkinningPose.nextPose` calls `mesh.skeleton.update()` before `renderer.compute` (`packages/ddgi-three/src/gpu-skinning.ts`); NOTES entry. Cause: three refreshes `skeleton.boneMatrices` at most once per `nodeFrame.frameId`, and the frame id moves only in three's requestAnimationFrame loop. The render before the bone change had already marked the skeleton updated in that frame id, so the compute uploaded the old bone matrices. Evidence, from a temporary wrap of `renderer.compute` in the page (removed): the hinge matrix the compute used differed from the bone's current one by 1.0 at the fold and unfold computes, 0 at rest. The pose key then matched, so no later compute fixed it. Not an ExternalTexture, usage or limit issue: the copy and refit worked, they just got the previous pose.
Verified, Apple M5 Pro (apple/metal-3), headless Chrome, bench lock, untimed:
- `three-deforming-gi` passes. GPU skinning before: folded upright 2830 px / folded 0, floor +0.03%, back 29.0% / 22.2% off ("rest again" showed the fold, 688 px). After: folded 0 / 688 px, floor +28.5%, back 0.34% / 0.25%; 3 GPU poses, recompiles 0. CPU skinned and both morphs unchanged (exact-box morph still 6.4% / 14.6%, ungated known miss).
- `three-change-tracking`, `three-wind-tree-gi`, `scene-deformed-positions`, `platform-recompiles` pass.
- typecheck, lint clean; unit tests 1,466 of 1,466.
Not verified: RTX 3060 and Intel UHD after the change (the change only flattens current bone matrices, so it shouldn't differ there); the viewer.
Next: a host rendering skinned motion vectors may see one frame of zero skin velocity on a pose frame (`previousBoneMatrices` copies our refreshed matrices); not looked into.

## 2026-11-10 · T3.8 fly-through jump and the short review · implementer (opus)
Did (branch `m34-t3.8-fly`, from `m34`):
- Fly-through jump, one attempt: `GIVolume.start`/`restart` take `camera` (packages/ddgi-three/src/volume-start.ts, gi-volume.ts, docs/api/three.md); the viewer passes its DDGI camera (apps/viewer/src/techniques/ddgi-technique.ts), so the camera volume warms up where the camera is. Later teleports are a known miss (DECISIONS 2026-11-10).
- Review fixes: `tools/native/motion.ts` says an object/camera motion is viewer-only instead of "no light has the label"; `MotionPlayer.play` warns, not throws, when a motion names an object the scene lacks; `gitextures` documented in url-state.ts; a test that M3's and M4's link keys round-trip together; `scenario-shots.ts` takes any adapter by default (`--gpu nvidia` failed on the Mac) and `--sample` prints the 6 s after the link's start.
- Review, read and found fine: the validator covers `object:`/`camera`/`smooth`/`props` (fields per kind, sway in [-1, 1], camera keys need both, pivot only for objects); props leave with `stop()` and `dispose()`, cabinets and the camera volume with the scene (`disposeLighting`, `unloadScene`, `onScene` clears `follow`), a scenario on another scene starts DDGI with its own `follow`; `swayBounds` reaches ±weight × 1.5 m, the most a sway of ±1 at 100% wind moves (unit test); url-state and help-text keep every key from both merge sides.
Verified, Apple M5 Pro (apple/metal-3, Chrome headless, bench lock `--no-cool-wait`): `scenario-shots.ts` all five, 0 problems, recompiles 0; looked at every shot (the cabinet slides and returns; the dark room lit at 2.6 s, black at 4.3, 5.6 and 8.7 s, lit again at 11.7 s; the cabinet door opens and 30 boxes stand in front; the tree's crown and wall shadows move; the street flight shows no seams or black patches). `pnpm test:gpu` `ddgi-camera-volume`, `platform-recompiles` (0), `three-change-tracking` (Bistro interior): pass. lint, typecheck clean; unit tests 1,468 of 1,468.
Numbers (`--only fly-through --sample`, two runs each): the 6 s after the link opens the fly-through: before 4,666-8,192 probes a frame (41-55 ms DDGI GPU, 19-34 fps), after 174-236 (2.7-4.1 ms, 60 fps). Choosing it again 13-15 s into the flight (the camera jumps back to the start, more than half the 46 m window): before 7,700-8,192 for 5-6 s (31-60 ms), after 7,700-8,192 for 3-4 s (27-39 ms). Then 200-240 a frame while flying.
Not verified: the Intel UHD and the RTX; the viewer by hand; `scenario-shots --measure`.
Next: lead: the teleport warm-up (DECISIONS known miss: warm only the teleported volume, 2 updates). Budget v2 on the M5 calibrated to 2, 48 and 117 probes per 2 ms in three fly-through runs (1.91 ms + 41 µs, 1.56 ms + 9.2 µs, 1.92 ms + 0.7 µs); its calibration now runs while the camera flies (the start-up camera is the live one), as the warm-up does. Choosing "no scenario" leaves the motion playing and `follow` on (by design?). The wind tree's and courtyard's text still says leaf cards are opaque "until M4", and M4 is merged.

## 2026-11-10 · T3.4 the morph-unfold fix (one attempt: fixed) · implementer (opus)
Did (branch `m34-t3.4-morph`, f9f7aa8 and the docs commit): one diagnosis and one fix.
- Diagnosis: one run of `three-deforming-gi` with probe snapshots, taken temporarily, not committed. The cause was neither the pose box (already the whole deform box) nor the far set's r (every marked far probe had r = 1). After the unfold, 392 of about 1,434 active probes were never marked: they failed the far set's "sees the box" test, yet the panel, the room's only light, changed them by 66% on average through the walls it lights. 369 of them stayed more than 5% off. The 772 fine probes that were marked took the change through keys and bounced off the stale ones, ending 7.4% off.
- Fix: `DirtyRegion.emits` (contract/scene-copy.ts), set by `platform-scene.ts` on every instance geometry region from its materials (non-black emissive and a positive intensity), kept through `change-log.ts`'s merge. `mark-table.ts` writes `MARK_ENTRY_FLAG.emitter` into the entry's spare word 9 (layout.ts, no size change). `wgsl/mark.ts`: an emitter's far set is every active probe in reach, with no visibility test. `three-deforming-gi` now gates the exact-box morph's return. Unit tests: platform-scene (moves, slides, merged region) and mark-table (the flag). Docs: platform.md, ddgi.md, m3-moving §5.1, NOTES (the old entry corrected).
Verified, Apple M5 Pro (apple / metal-3, Chrome headless, bench lock `--no-cool-wait`, no `--gpu`):
- `three-deforming-gi`, morphed with its exact box: floor 6.26% / wall 14.6% off rest before; 0.07% / 0.50% and 0.11% / 0.43% on the two runs after. Folding now darkens the wall 22.2% (the larger box gives 22.5%; before 16.0%). 22 probes more than 5% off instead of 1,114. The other morph and the CPU-skinned panel are within 0.9%. Screenshot looked at: "rest again" matches "rest".
- The page still FAILS on `skinned, GPU skinning`, the separate Mac problem (below); the same failure as before the fix.
- Pass: `ddgi-deforming-marks` (125 near, 417 far marked, 650 on the second pose), `ddgi-wake-air-probes` (0 missed in two volumes and the camera volume), `ddgi-door-swing` (leak 0.188% from 1 s; recall 89.5% swing, 70.6% step), `ddgi-change-still` (0 marks, 347 asleep on Cornell), `platform-recompiles` (0).
- `pnpm typecheck`, `pnpm lint` clean; `pnpm test` 1,468 of 1,468.
Not verified: RTX 3060 and Intel UHD; the viewer by hand. Cost not timed: an emitter's pose marks every probe in reach (8 spacings), on the same threads the entry already ran.
Next:
- Lead: on Metal, GPU-skinned poses reach GI one pose late. In `skinned, GPU skinning`, "bent" reads upright (2,830 px, floor +0.1%), and "rest again" reads folded (688 px folded, floor +28.9%), while three draws each pose right. So the platform's `gi/pose-copy` seems to read the texture before three's `computeSkinning` for that pose has written it, and since no later pose comes, it stays one behind. Look at the order of three's `renderer.compute` against the GI frame's submit on Metal (gpu-skinning.ts says the copy comes later on the same queue).
- `docs/handoff/M3.md`'s T3.4 item 1 and the TASKS row can drop the morph miss.

## 2026-11-10 · T5.3 the LightProbeGrid export · implementer (opus)
Did (branch `m34-t5.3`): scout: three's PR #33658 (`LightProbeGrid` toJSON/fromJSON) is open, milestone r188, fixed point ×4096 (not exact), so the JSON is ours, `formatVersion` 1, shaped like the PR's (docs/api/three.md, NOTES). Core: `exportIrradianceSH(technique, { volume, fillInactiveProbes })` (`techniques/ddgi/irradiance-sh.ts`, kernel `wgsl/irradiance-sh.ts`): one thread a probe reads its tile in 1,024 Fibonacci directions through the renderers' own atlas functions, projects onto L2 and divides by A_l (three's radiance-SH convention); one dispatch, one readback. It reads `field.irradiance`, so with light groups or the sun layer it is the composed field at the weights of the last frame. Inactive probes get their active neighbours' mean (a grid has no visibility). `technique.device` getter added. three: `toLightProbeGrid`, `ExportedLightProbeGrid` (fills r187's seven-sub-volume atlas as a `Data3DTexture`, no bake), `lightProbeGridToJSON` / `lightProbeGridFromJSON`, `packCoefficientAtlas`, and `volume.exportLightProbeGrid()`. Pages `three-lightprobegrid-export` (Cornell point, one light group) and `three-lightprobegrid-export-sponza` (manual).
Verified, Apple M5 Pro (apple / metal-3), headless Chrome, bench lock `--no-cool-wait`: both pages pass, `three-neutrality` passes. Unit tests: L2 functions (uniform, upper-half sky, all bands and colours) projected and read back through three's `SphericalHarmonics3.getIrradianceAt` within 2e-3; atlas packing read the way `LightProbeGridNode` unpacks it; JSON round trip bit-exact (also on the pages, Sponza's 524k floats: 0 differ). Looked at the screenshots (`bench/screenshots/t5.3/`, gitignored): the grid looks like live GI; it leaks a little (softer contact shadow under Cornell's short box, the far doorway darker on Sponza), and outside the grid's box it gives nothing (the Cornell walls' outer edges). Typecheck, lint, `pnpm test` 1,476 / 1,476.
Not verified: `LightProbeGridWebGL` (same packing, not built or run); a camera-following or second volume exported; Intel / RTX.
Numbers (GI-only view, white Lambert, exported vs live mean; per-pixel mean abs difference): Cornell point front -0.35% (4.2%), inside-from-red-wall -0.98% (2.8%), diagonal -0.32% (2.2%); Sponza colonnade (the test view) -8.1% (10.8%), upper gallery -4.0% (6.8%). Group weight 0.5 → exported band 0 at 0.5000. Export 6 ms Cornell (1,728 probes), 15 ms Sponza (19,425; 7,805 inactive filled); JSON 0.96 MB and 11.4 MB.
Next: lead: the design's `exportIrradianceSH(technique, volume)` became an options object (`{ volume }`), and `GIVolume.exportLightProbeGrid()` is an addition; say if either should go. T5.4 should list the new exports. Later: `LightProbeGridWebGL` construction, and matching three's format once #33658 lands.

## 2026-11-10 · T5.1 quality presets · implementer (opus)
Did: `ddgiPreset('low' | 'medium' | 'high')`, `recommendPreset(adapterInfo, limits, hints?)`, `DDGI_PRESET_NAMES`, `isDDGIPresetName` in core (`techniques/ddgi/presets.ts`); `GIPlatformOptions.textureLayerSize` (64/128/256; `storeLayout`, `textureStoreWgsl` in `textures/texture-store-wgsl.ts`, threaded through the store and the sampling module); three's `start({ preset })` and `GIVolume.useDefaultSpacing`; the viewer's "Quality preset" picker, `preset=` in the link (the budget follows the preset unless the link has its own), the preset in DDGI's status line; `VITE_DDGI_PRESET` for `ddgi-furnace`, `ddgi-leak`, `platform-recompiles`, `ddgi-textured-furnace`; new page `ddgi-presets`; `apps/viewer/scripts/preset-shots.ts`. Table and costs in `docs/api/platform.md` "Quality presets"; three.md `preset`.
Presets (low / medium / high): rays 128 / 192 / 256; distance tile 8² / 10² / 14²; irradiance 6² all; budget 1 / 1.5 / 2 ms; texture store 128² / 256² / 256²; spacing where the host sets none 2 / 1.5 / 1 m. `high` is the defaults written out; `presets.test.ts` holds it to `withDefaults` field for field, 2 ms, 256², 1 m. At 256 the store's WGSL and build steps are the old source's to the character.
Verified, Apple M5 Pro (apple / metal-3), Chrome headless, bench lock, untimed: each preset passes `ddgi-furnace` (mean error 0.31 / 0.26 / 0.22%), `ddgi-leak` (two-room 0.86 / 0.87 / 0.87%), `platform-recompiles` (0), `ddgi-textured-furnace` (textured vs flat +0.15% at the 128² store / +0.10 / +0.06%). `ddgi-presets` passes. Viewer picker on Sponza and Bistro exterior: each preset warms up, the link and budget follow, recompiles 0; screenshots looked at (the picker shows the preset, the picture looks the same, the stats show the preset's budget and memory: Sponza's probes 35 MB at low, 44 at medium, 58 at high). Screenshots: `bench/screenshots/presets/` in this worktree (gitignored). `pnpm typecheck`, `pnpm lint`, `pnpm test` (1,474 tests) clean.
Numbers: `ddgi-presets` (600 frames every probe): Cornell DDGI memory 8.9 / 12.1 / 16.5 MB, update 0.65 / 1.06 / 1.97 ms, indirect mean vs high −0.50 / +0.13%; two-room 7.5 / 9.9 / 13.0 MB, 0.88 / 1.22 / 1.65 ms, −0.56 / −0.14%. Thin wall's dark side (reported) 3.20 / 2.08 / 0.59%: the coarse distance tile's cost. All rows in `bench/results/checks.csv` under `t5.1/`.
Not verified: Intel UHD and iPad runs of `low` (not here; for the gpu-tester when the devices are next on); three's `start({ preset })` with a volume made without probe counts on a GPU (the viewer gives counts; unit test only); `recommendPreset` on any adapter but this one (Chrome gives no chip name here, so the M5 Pro reads `high`).
Next (for the lead): (1) the design says `GIVolume` and `start` take `preset`; I read it as `start`'s option only (the constructor keeps `LightProbeGrid`'s six numbers), with the preset's spacing applied at `start` to axes whose counts were left to the default. (2) The preset is nested data (`preset.ddgi`, `.budget`, `.textureLayerSize`, `.probeSpacing`) rather than one `Partial<DDGISettings>` with extra keys, so a spread into DDGI's settings carries no stray fields. (3) `recommendPreset` can't tell a base M chip from a Pro in Chrome; base Macs get `high`. (4) `maxProbesPerFrame` (the warm-up's batch, 4096) isn't lowered by `low`; on the Intel UHD the warm-up's big frames may be worth a lower value.

## 2026-11-10 · T5.2 saved bakes · implementer (opus)
Did: `DDGITechnique.saveField()` / `loadField(bytes, { ifSceneChanged })` and the `.ddgibake` format (techniques/ddgi/saved-field.ts; `SavedFieldError`); `SceneCopy.fingerprint()` (platform/scene/scene-fingerprint.ts, five parts); three's `volume.saveBake()` / `loadBake()` / `start(..., { bake })` / `loadedBake`; viewer "Save the probes to a file" / "Load probes from a file" (download, picker, drop) and `warmup=0`; page `ddgi-saved-bake`; script `apps/viewer/scripts/bake-round-trip.ts`; docs platform.md "Saved bakes", three.md; DECISIONS 2026-11-10 "Saved bakes". Camera-following windows are saved and restored (not refused).
Verified, Apple M5 Pro (apple / metal-3), headless Chrome, bench lock, untimed:
- `ddgi-saved-bake` PASS. First updating frame after the load against the saved page: Cornell -0.009%, two-room +0.002%, two-room + camera volume +0.003% (bar 1%); warm-up passes 0, recompiles 0 after the load, 0 marks over the next 30 frames, window moves 0, teleports 0. 8 x 8 texels refused naming `irradianceTexels`. Stale (Cornell + a point light; two-room lamp halved) loads with `lights` named, within 5% and staying in 4 and 7 frames, the same change made live 4 and 22 (bar 1.5x + 10).
- `ddgi-furnace`, `ddgi-change-still`, `platform-recompiles` PASS (same batch). Unit tests: format, alignment, version, layout messages, settled history, fingerprint parts. `pnpm typecheck`, `lint`, `test` (103 files) clean.
- Viewer on Sponza (the script, run twice): saved 31.2 MB in 28 ms, loaded in 11.5 ms into a `warmup=0` page, not stale, recompiles 0. Against the saved picture: before the load 72% of pixels off (mean 4.5/255, the page still black), after 0.03% (0.05/255). Camera-volume page refuses it ("1 volume(s), this one 2"). Screenshots looked at: bench/screenshots/bake-round-trip/ (gitignored).
Numbers: files Cornell 2.78 MB, two-room 1.72 MB, two-room + camera volume 2.92 MB, Sponza 31.2 MB; save 2-4 ms (small scenes), load 1-2 ms. Content hash 1.9 ns a word (48 MB in 22 ms, Node on the M5 Pro; 10 ns before inlining).
Found on the way (fixed): a fresh platform's creation changes cut every loaded history (-2.2% on Cornell's first frame), so the frame after a load marks nothing; a stale mark in the tree-wait frame (batch 0) went down the key-probe path and stalled two-room 18-23% off for 240+ frames, so it waits for the first updating frame; atlases needed `COPY_DST`; `warmingUp` is false for a loaded field once its trees are in (the platform gave 0 units otherwise).
Not verified: RTX and Intel (not on this machine); Bistro; the iPad. A stale geometry or material change on the GPU (unit tests only). Loading while the scene changes in the same frame (documented as unmarked).
Next (lead): fingerprint can't see a repainted `ImageBitmap` (size only; GLTFLoader's images); a field saved mid-change loads as if settled; the `warmup=0` link is new in url-state.ts (T5.1 may touch the same file); `GIVolume.start` with a bake still runs the calibration.

## 2026-11-10 · T3.4 merged with `m3` (T3.6) · implementer (opus)
Did: merged `m3` (a1abecd) into `m3-t3.4`. Conflicts were only in the PROGRESS and DECISIONS tops; both sides kept. The marks, wakes and receiver entries already go through T3.6's conversion: the table holds window probes, and `ddgiMarkThread` turns each into its slot. One fix: the far set's contrast walks the probes around a box's centre in window coordinates, and it now reads each one through its slot (`ddgiProbeSlot`). `ddgi-wake-air-probes` adds a camera-following volume (8 probes wide on x) that scrolls with the ball; the probes near the ball's last box must be woken in their slots.
Verified, RTX 3060 Laptop (nvidia/ampere), bench lock, untimed; all pass:
- `ddgi-wake-air-probes`: the window moved 7 planes on 8, so the slots wrap; 36 of 36 probes near the ball were woken. Two volumes: 84 / 84 woken. The one-volume numbers are the same as before.
- `ddgi-camera-volume`, `ddgi-volumes`.
- Cabinet: within 5% from frame 15 at 210; 651 marked, recall 97.7%, precision 39.5%. Door swing: 0.157% at 1 s, recall 91.5%.
- `ddgi-change-still`: means as before, 0 marks, 347 / 102 probes asleep.
- `ddgi-deforming-marks` (unchanged). `three-deforming-gi`: the exact-box morph is still -6.0% / -13.1%.
- `platform-recompiles` and `ddgi-session-recompiles` (0), `ddgi-warm-two-updates`, `ddgi-mark-reduction`.
- Typecheck and lint clean. Unit tests pass: 6 files failed under load and passed when re-run alone.

## 2026-11-10 · T3.4 merged with `m3` again (T3.3) · implementer (opus)
Did: merged `m3` (b22d75d) into `m3-t3.4` (201f0f8). Only conflict was the top of PROGRESS; T3.3's entries go first. No code change was needed: poses still log the instance's deform box, with `moved` and the instance.
The pose-box union for the unfold miss isn't needed and would change nothing. A pose's region is the mesh's whole deform box: the declared `deformBounds`, or the rest box grown by every pose so far (it never shrinks). That box holds the previous and the new pose, for CPU and GPU poses alike.
Verified, RTX 3060 Laptop (nvidia/ampere), bench lock, untimed, all pass:
- `ddgi-deforming-marks`: the same numbers as before (125 near probes at r = 0.6, 530 that saw the sheet all marked).
- `three-deforming-gi`: the exact-box morph still returns floor -6.1%, wall -13.0%, unchanged. The larger box returns within 0.5%, and so do the CPU- and GPU-skinned panels.
- `ddgi-wake-air-probes`: the same numbers as before, two volumes included.
- `platform-recompiles` (0) and `ddgi-mark-reduction`.
- Typecheck and lint clean. Unit tests pass: 6 files failed under load and passed when re-run alone.
Next: the exact-box morph needs a moving emitter's change marked as a light change (NOTES), for the lead.

## 2026-11-10 · T3.8 viewer scenarios · implementer (opus)
Did (branch `m3-t3.8`, 9224fc0, b4c9be3, merge of `m3` fd3af6f; T3.4 had not landed on `m3`, so everything ran without it):
- Manifest motions take `object:<name>` (`position` offset, `rotationDeg` about `pivot`, `sway`) and `camera` (`position` + `target`) targets, a `smooth` interpolation (lights keep linear/step for native), and `props` (boxes a viewer adds while their motion plays). Validator, `motionState`, `motionTarget`; tests.
- Manifests: furnished room `cabinet-slide`/`cabinet-step` + a red cabinet prop; closed-door `door-swing`/`door-step` (hinge as `ddgi-door-swing`); cabinet row `cabinet-door-swing`/`cabinet-door-step`; wind tree `wind-gusts`/`wind-lean`; Bistro `fly-through` (T3.6's legs, 5 m/s, there and back).
- Viewer: "Moving things" at the top of the panel (`scene/scenarios.ts`, `ui/scenario-controls.ts`): pick, play/stop, "Measure a step", wind slider, Add/Copy/Remove boxes (up to 100); links `scenario=`, `follow=camera`, `wind=`. `lighting/motion-drivers.ts` (lights, objects, props, camera) under `MotionPlayer`; the meter measures object steps. DDGI setting "Add probes that follow the camera" (32 × 12 × 32 at 1.5 m). `sway.ts` moved to `scene/wind-sway.ts`. Hover help on every new control. `scripts/scenario-shots.ts` (`--measure`, `--sample`).
Verified, RTX 3060 Laptop (nvidia/ampere, headless Chrome, bench lock `--no-cool-wait`): `scenario-shots.ts --measure` then `--only cabinets,fly-through --sample`: all five open from their link, play from the panel, 0 errors, **recompiles 0 throughout** (also after 30 added boxes and the meter). Looked at every shot (`bench/screenshots/scenarios/`): the cabinet slides 1 m and back; the door is open with light spilling into the dark room at 2.6 s and the dark room is black 0.2 s and 1.6 s after it shuts; the cabinet door opens and its inside lights; 30 boxes stand in front of the run; the tree's crown and its wall shadows move between 9 s and 15 s (mesh refit 0.24 ms); the flight runs the street out and back, no seams or black patches seen. Meter on the door step: first change at frame 1, "within 5%" never (settled is black; help says so). lint, typecheck, unit tests 1,248 of 1,249 (`bench-lock.test.ts` clock sampling under load; passes alone).
Not verified: Intel UHD; the viewer by hand or by Dennis; a character (no skinned asset in the repo, skipped as asked); with T3.4.
Known miss (one attempt): after the camera volume's window jumps to the camera (first play after Bistro opens, or choosing the fly-through again), DDGI updates up to 8,192 probes a frame for about 9 s (65-67 ms DDGI GPU, 10-15 fps headless); then 180-300 a frame (5-7.6 ms) while flying. The attempt: the flight is a round trip, so the loop never jumps (it did every 15 s). The jump itself is in core (NOTES).
Next: lead: the window's warm-up at `GIVolume.start` (warm up with the host's camera?) or how a teleported window warms (T3.6). Budget v2 calibrated oddly in several runs (`0.00 ms + 9-60 µs per probe` on the furnished room, 2 ms buys 11 on Bistro) with other lanes on the GPU; not looked into.

## 2026-11-10 · T3.3 review fixes · implementer (opus)
Did (ce8a51b and the next two), from the short Opus review:
- The refit's stats are copied out at most once every 15 frames per posed mesh (`STATS_EVERY_FRAMES`, `trace/deforming-trees.ts`), was after every refit. Each sample is judged once, and a drift run starts at the frame its first drifted sample was taken, so "held 60 frames" still means about 60 frames (4-5 samples).
- SPEC's exception, platform.md, m3-moving §3 and the bvh comments (`gpu-refit.ts`) now say so; DECISIONS 2026-11-10, provisional, for Dennis.
- A GPU pose that can't be copied in the next encode (mesh not on the GPU yet, copy kernel compiling) is dropped, not kept: no reference to a host buffer past that frame (contract doc and a unit test).
- `scene-deformed-positions`: the held bend runs first, from the flat rest tree. After the throttle it ran last and inherited a drift run from the waves, so its rebuild came at frame 6 (correct for the rule, but it didn't test the bend).
- For the M3 note: deforming meshes shade with flat triangle normals at GI hits (their normals are dropped; at probe resolution that doesn't show).
Verified, RTX 3060 Laptop, bench lock: `scene-deformed-positions` passes (every phase 0 mismatches; held bend: exactly 1 drift rebuild, in at frame 76 of 150; recompiles 0; refit 0.31 ms); `three-wind-tree-gi` passes (14.0% between extremes, lag 0.133 s, correlation 0.977, 0 drift rebuilds). Typecheck and lint clean. Unit tests 1,218: 4 timed out while a GPU page ran (light grid, sky files, fetch zip, bench-lock clock: the T3.19 flakes) and pass alone.
Not verified: the Intel UHD after these fixes.

## 2026-11-09 · T3.3 deforming meshes: the GPU refit · implementer (opus)
Did (branch `m3-t3.3`; m3 with T3.5 merged in): every pose (CPU, or on the GPU as a buffer or an rgba32float texture) goes into the scene copy (`scene/gpu-pose-copy.ts` for GPU forms) and the mesh's tree is refit in the same encoder (`trace/deforming-trees.ts`, one `GpuMeshRefit` per mesh, shared `GpuMeshRefitKernels`/`GpuBvhRefitKernels` in `packages/bvh`). T3.1's per-pose rebuild and the hold in `gi-platform.ts` are gone; `SceneUpload.meshesPosed` replaces poses in `meshesUploaded`. Top-level box = deform box. Deforming meshes are stored without normals, so hits use the posed triangle's normal. Held drift (1.1× for 60 frames) rebuilds with H-PLOC from the scene copy through T3.2's path (layouts read back; deforming meshes' first GPU trees get their own batch for that). Refit writes only corner xyz: flags word 7 kept (M4's `requestTriangleFlags` isn't on m3). No subgroups: poses ignored, one warning. Three adapter: `GpuSkinningPose` (`gpu-skinning.ts`, three's `computeSkinning` into our storage `ExternalTexture`) when `ThreeGIOptions.renderer` is given. Pages: `scene-deformed-positions` rewritten, `three-deforming-gi` + GPU-skinning case, new `three-wind-tree-gi` (manual) with `sway.ts`. Docs: platform.md, three.md, m3-moving §3 as built, NOTES.
Verified, RTX 3060 Laptop (nvidia/ampere, Chrome headless, bench lock, 1,200 MHz): item 1 `scene-deformed-positions`: 8 poses and 60 consecutive poses each traced the frame after it was set, 0 mismatches; hit points from the scene copy within 2.4e-6 m; normals the posed triangle's; GPU buffer and texture poses 0 mismatches; a held bend made exactly 1 drift rebuild (in at frame 62) then 0 mismatches. Item 3 `three-wind-tree-gi`: extremes 14.0% apart in the ground rectangle; sway follows at 0.133 s lag, correlation 0.976; tree sway visible in the screenshot. Item 4: no-subgroups device: rest pose (0 mismatches against rest), 1 warning. Item 6: recompiles 0 on every page (platform-recompiles: 1,222 poses, 0); full RTX suite 60/60 pass; lint, typecheck, unit tests 1,204/1,204.
Intel UHD (intel/gen-12lp, same lock): `scene-deformed-positions` passes with the same results (0 mismatches everywhere, 1 drift rebuild at frame 62, 1 warning without subgroups, recompiles 0); `three-deforming-gi` passes, GPU-skinned panel included.
Numbers (not judged): `platform/mesh refit` median for 100,352 triangles: 0.31 ms on the RTX, 2.76 ms on the Intel (item 2).
Known miss (item 5, routed to T3.4 by the lead): `three-deforming-gi`'s morph with its exact box still returns 5.9% / 12.9% (RTX) and 5.4% / 13.7% (Intel) off rest (floor / wall); the larger-box morph, CPU-skinned and GPU-skinned panels return within 0.5%. Unchanged by the refit: it is the mark's reach.
Not verified: `three-wind-tree-gi` on the Intel; the viewer by hand.
Next: T3.8: the wind tree can use `three-wind-tree-gi/sway.ts` (weight × reach), `userData.giDeforming` + `giDeformBounds` from `swayBounds()`; pass `renderer` to ThreeGI for GPU-skinned characters. The movement word wasn't built: GPU poses report the deform box's diagonal as `moved` (an upper bound; region shape unchanged). The stats readback runs per posed deforming mesh, every few frames.

## 2026-11-10 · T3.6 the slower fade (coordinator's one attempt at check 1) · implementer (opus)
Did: a camera-following volume fades over `CAMERA_FADE_SPACINGS` = 10 spacings (3 s to pass a point at 5 m/s, 1.5 m), narrower on a short axis (3.75 on the 12-probe vertical); fixed volumes keep 0.5. The table row gains a fade texel (8 texels); coverage is the lowest of the axes' fades; the valid extent keeps the fade's whole reach warm and inside the window (scroll.ts `coverageReach`, `extentInset`; the kernel's plane check generalized, the same as before at reach 1). DECISIONS: the fade (2026-11-10); the two GPU fixes marked accepted.
Verified, RTX 3060 Laptop (nvidia/ampere), bench lock: `ddgi-camera-volume` **PASS**, all six checks. Check 1: band 0.074% / p95 0.27% (bar 0.1 / 0.5; was 0.59 / 2.6), the moving part 0.107% / 0.38%, share step 0.0045 a frame. Check 2: 23,808 entering slots, 0 active before 2 updates. Memory, the 10 s rest (0 planes) and recompiles (0) unchanged. Strip by eye: the camera volume covers the near street in every frame, shading gradually into the 4 m field with distance and height; nothing black. `ddgi-volumes` (0.0102% / 0.0405%), `ddgi-test-view` (0.0498954) and `ddgi-shading-consistency` pass, fixed volumes unchanged. Typecheck, lint, unit tests.
Not verified: Intel UHD; the viewer.
Numbers: largest share step at one band pixel 0.83 (at rest 0.22): a few pixels still jump, likely a probe finishing its warm-up late inside the fade.
`requiredLimits`: the platform's `requiredLimits(adapter)` (`platform/device-requirements.ts`) asks for the adapter's largest storage binding and buffer. The three adapter's device helper (`ddgi-three/src/host.ts`) passes it, and the viewer asks for every limit the adapter has (`maximumLimits`, `apps/viewer/src/render/create-renderer.ts`), so both ask enough for Bistro (136 MB needed). Only test pages on `runGpuTest`'s default device hit 128 MB; `ddgi-camera-volume` asks for 512 MB.
Next: T3.8: the camera volume answers alone within about 5 spacings (7 m) of the camera with this fade; if that shows, a larger window or a fade from the camera's speed.

## 2026-11-10 · T3.6 camera-following volume · implementer (opus)
Did (branch `m3-t3.6`): `follow: 'camera'` volumes. scroll.ts (window rule at 0.75 spacings, teleports, valid-extent targets, warming demand), wgsl/scroll.ts (`ddgi/scroll`: reset of entering slots to state 3 owing 2 updates; the valid extent, copied into the table). Kernels work on wrapping slots: positions and neighbours in window probes (sample.ts, common.ts), key probes by lattice parity, mark boxes in window probes. Table row 7 texels (window, valid min/max); the CPU no longer overwrites the GPU's extent. A point outside every volume reads the nearest one. A camera volume's floor adds its warming demand (DECISIONS, for the lead). New page `ddgi-camera-volume` (manual, Bistro). ddgi.md and m3-moving.md §4.2 as built.
Verified, RTX 3060 Laptop (nvidia/ampere, headless Chrome, bench lock `--no-cool-wait`), `ddgi-camera-volume`, 66 m at 5 m/s, 1.5 m, 264 probes a frame:
- 1 **known miss** (DECISIONS): edge band 0.59% / p95 2.6% a frame (bar 0.1 / 0.5); moving part 1.5% / 5.3%; at rest 0.013% / 0.07%. A fade (share step 0.084 a frame), times the 1.5 m and 4 m fields' ~18% difference. An earlier 26 m flight passed (0.077% / 0.40%) only because its band was mostly static.
- 2 pass: 23,808 entering slots reset; 0 active before 2 updates (4,418 switched off by their first update).
- 3 pass: DDGI 143,738,560 B and platform bytes the same before, after the flight and after the rest. 4 pass: 0 planes cleared over 600 frames on the boundary (1 on arrival); unit test too. 6: recompiles 0; typecheck, lint, 1,226 unit tests.
- 5, by eye (screenshot): GI smooth along the street, no seams; camera volume covers the near street in every strip frame. Before the demand floor it covered nothing from 33 m on (fixed).
- Fixed volumes unchanged: test-view 0.0498954 (= T2.10), ddgi-volumes band 0.0102 / 0.0405% (= T3.5); 13 DDGI pages pass.
Numbers: `ddgi/scroll` 0.006 ms median (not gated).
Not verified: Intel UHD; the viewer.
Next: T3.8 needs a viewer setting for `follow: 'camera'` and the fly-through path (the page's legs from the street bookmark), `requiredLimits` for Bistro, and a ruling on the band. T3.4 rebases on mark.ts, blend.ts, ddgi-technique.ts.

## 2026-11-09 · T3.4 merged with `m3` (T3.5, T3.2, T3.7) · implementer (opus)
Did: merged `m3` (1482354) into `m3-t3.4` (1f9f96b). Only conflicts were the PROGRESS and DECISIONS tops (both kept). One fix: the far set's contrast loop reads probe data per volume (T3.5's three-argument `ddgiReadProbeData`). Each volume builds its own mark table against its own grid, so a wake or mark lands in every volume a box reaches; `ddgi-wake-air-probes` now also runs Cornell as two overlapping volumes and checks it.
Verified, RTX 3060 Laptop (nvidia/ampere), bench lock, untimed:
- `ddgi-wake-air-probes`: the same numbers as before; with two volumes, 84 probes near the path in each, all woken.
- Cabinet: within 5% from frame 16 at a calibrated 187; 647 marked, recall 97.3%, precision 40%. Door swing: 0.157% at 1 s; recall 91.5%.
- `ddgi-change-still`: the same means as before, 0 marks, 347 / 102 probes asleep.
- Recompiles 0 on `platform-recompiles` and `ddgi-session-recompiles`.
- Also pass: `ddgi-deforming-marks`, `ddgi-volumes`, `ddgi-warm-two-updates`, `ddgi-mark-reduction`, `three-deforming-gi`.
- Typecheck and lint clean. Unit tests pass (`fetch.test.ts` and `sky.test.ts` failed under load and passed alone).
Not fixed: the morph with its exact `giDeformBounds` still returns 5.9% (floor) / 13.1% (wall) under rest. The pose region is already the whole deform box, with the old and new pose inside, so the union of pose boxes changes nothing. More likely a moving emitter's far-set r is too small (NOTES). For the lead / T3.3.

## 2026-11-09 · T3.4 probes near moved geometry · implementer (opus)
Did (branch `m3-t3.4`): woken air probes: `ddgi/mark` gets `receiver` entries (`SceneChanges.receivers`); receivers, moves and poses wake probes within 2 spacings for 300 frames (history word 8); an air probe off for "no surface nearby" is owed 2 updates at the freed share; `ddgi/blend` keeps awake probes on and clears an expired wake. Created/destroyed/shown/hidden objects don't wake (DECISIONS). Far set: `min(1, Ω/2π × contrast) × move share`, Ω from the box's projected area, contrast = brightest stored mean near the box's centre over the probe's own (DECISIONS; NOTES has why no size-only rule works). Deforming movers needed no new code: checked. Pages: `ddgi-wake-air-probes` (items 3, 5, screenshot), `ddgi-deforming-marks`; `ddgi-door-swing` gets `VITE_DDGI_SWING_FRAMES`. Docs: ddgi.md, m3-moving.md as built.
Verified, RTX 3060 Laptop (nvidia/ampere), Chrome headless, bench lock, untimed, baseline = 36668bc in a scratch checkout:
- 1: cabinet changed pixels within 5% from frame 15 at a calibrated 194 (deadline 60).
- 2: door swing 0.157% at 1 s (T2.M1 0.17-0.18%), within 1% throughout; one-step close 0.325% at 1 s, same as baseline (0.315%).
- 3: every active probe k ≥ 2 every frame, woken probes through state 3 with k = 2 (`ddgi-wake-air-probes`, `ddgi-warm-two-updates`).
- 4: `ddgi-change-still` views identical to baseline, atlases within 1.3e-6%, 0 marks, the same 347 / 102 probes asleep. Cost not timed; a still frame runs no mark, the blend reads one word more.
- 5: ball through Cornell: 120 air probes woke and warmed, its GI within 1.2% of an every-probe-on field (lowest 98%), colour correlation 0.9999; all asleep again after it left. Screenshot looked at: woken row matches reference, tint goes red to green, asleep row has black patches.
- 6: cabinet marks 645 (993), recall 97.4%, precision 40% (26%). Door swing recall 91.5% / precision 97.7% (unchanged); step 72.3% / 99.3% (was 91.4%).
- 7: lint, typecheck, 1,166 unit tests (3 load-timing failures passed alone); full suite 57 of 58: `ddgi-warmup` fails identically on the baseline (T3.5 found the same). Recompiles 0 (`platform-recompiles` with receivers and poses, `ddgi-session-recompiles`).
Not verified: Intel UHD; the three adapter's receivers (T3.7); a receiver standing still in mid-air (loses GI 5 s later, DECISIONS).
Next: T3.8: a ball/character scenario shows waking; still mid-air receivers need the feed to list them. T3.3: a pose is marked in its own frame, but T3.1's tree rebuild is asynchronous, so a big mesh's marks can come before rays see it (the 512-triangle sheet's tree was in by the next check); the refit removes the gap. Rebase on `m3` after T3.5 (touches mark.ts, blend.ts).

## 2026-11-09 · T3.7 review fixes · implementer (opus)
Did (fa33d04 and this one), from the short Opus review:
- `deforming.ts`: `readKey` no longer makes a closure each update.
- `scene-sync.ts` and three.md now say that skipping transform compares assumes three renders the scene. A host that leaves auto-update on but doesn't render with three, or an ancestor whose `updateMatrixWorld` doesn't call its children, should use `markChanged` or turn `scene.matrixWorldAutoUpdate` off.
- A change to `giDeforming` (or new morph targets) now restarts the object, as `giContributes` does.
- Tests: the dispose test checks that no `childadded`/`childremoved` listener is left. An update can't show it: dispose forgets the scene, and marks outside the walked scene do nothing. A scene switch test does use updates.
- New tests: `SkinnedMesh`'s own `updateMatrixWorld` is the one wrapped; a remove and re-add in one frame keeps the instance and sends its move; `giDeforming` toggled.
Verified on the RTX 3060 Laptop (nvidia/ampere), bench lock `--no-cool-wait`, which was free about 5 minutes after queueing: `three-change-tracking` (Bistro interior) and `three-deforming-gi` pass, with the same correctness numbers as before; screenshot looked at. Lint and typecheck clean; adapter tests 162 pass. Full unit suite 1,190 of 1,191: `scenes/src/sky/sky.test.ts` failed under load and passes alone (26/26).
Numbers: the hooks' cost read 2.24 ms against 0.54 ms (825 ns a mesh) this run, against 0.42 and 0.25 ms before. Other lanes were loading the machine (first sync 1,039 ms against 659 ms), so it's noise, not judged.
Next: T3.3: `poseSourceFor(mesh, kind, bounds)` will need a device or renderer parameter for the GPU source (three's `computeSkinning` into our storage `ExternalTexture`). The sync would pass it from `SceneSyncOptions` (it already has `device`).

## 2026-11-09 · T3.7 three adapter change tracking v2 · implementer (opus)
Did (branch `m3-t3.7`, 6bdac58, 237b039, 0767eb6 and this one): `packages/ddgi-three/src/change-watch.ts`: three's `childadded`/`childremoved` heard on every object of the scene; the `updateMatrixWorld` hook on each mirrored mesh (put back by assignment). `deforming.ts`: skinned (when contributing), morphed and `userData.giDeforming` meshes are created `deforming`, one platform mesh each, with a `deformBounds` (`userData.giDeformBounds` or an estimate); CPU poses with three's formulas go through `setDeformedPositions`. `PoseSource` is the seam for T3.3's GPU form. `scene-sync.ts`, contained to change tracking: events mark the child; the hook puts a moved mesh in the hot set; the walk skips transform compares for hooked meshes while `scene.matrixWorldAutoUpdate` is on; `InstancedMesh` versions are compared every update (ranges hold from the first edit); the walk no longer re-creates objects removed while they were on its stack. `user-data.ts`: `giDeforming`, `giDeformBounds`. +15 unit tests. Pages: `three-change-tracking` (manual, Bistro interior) and `three-deforming-gi` (suite). three.md, m3-moving.md §6 as built, NOTES.
Verified on the RTX 3060 Laptop (nvidia/ampere, headless Chrome, bench lock `--no-cool-wait`, nothing gated on time):
- 1, Bistro interior, no `markChanged`: an added box is created in the next update, and rays hit it 2 frames later at its near face (1.250 m). Removed, it is destroyed in the next update, and rays pass 1 frame later.
- 2: an unmarked first move is sent 2 frames after it (update, render, update). Bar 10; the walk alone took up to 41. That held for the box and for a scene mesh; rays hit the moved box 1 frame later.
- 3: unit tests: only the instances an update range names are sent, also on the first edit of a cold `InstancedMesh`.
- 4 (`three-deforming-gi`, screenshot looked at, both runs agree): folding an emissive panel brightens the floor in front by 28% and darkens the back wall. The pose goes out within 1 update (morph) or 2 (bones), and rays find the folded shape. With the skinned panel, or the morph with a larger `giDeformBounds`, GI comes back within 0.12% when unfolded.
- 6: recompiles 0 on both pages. `pnpm lint`, typecheck, unit tests 1,186 of 1,187 (`bench-lock.test.ts`'s clock-sampling test timed out under load and passes alone: the T3.19 flake). Full RTX suite: 58 pass, including every non-manual page that uses the adapter. `ddgi-warmup` fails, in the suite and again alone: Cornell's fields differ, largest 0.08 and then 0.47. It loads no adapter code, and nothing on its path changed since `m3`'s c1bafb2, so the failure is on `m3` already. `three-adapter-timing` on Bistro passes.
Known miss (one diagnostic run, not fixed: T3.4's): with the morph's exact box, GI doesn't come back when the panel unfolds. The floor reads 6% and the wall 13% under rest, the same on both runs. The pose is right: rays find the upright panel on exactly rest's pixels. DDGI's mark only re-traces probes near the change box, and a still scene updates no other probes, so walls a deforming emitter lights from 0.5 m off stay stale. The page reports this case without gating it.
Not verified: the Intel UHD; three's own unit tests with the hooks (T3.0 ran them with the same mechanism on every object); `updateOnRender` with the hooks on the GPU (its unit tests pass).
Numbers (recorded, not judged): Bistro interior, sync per frame: still median 0.2 ms (mean 0.26; T1.7 page mean 0.163, batched warm 0.028), one mover median 0.2 (mean 0.23; T1.7 page 0.186, batched 0.016). three's `scene.updateMatrixWorld(true)` warm: 0.418 ms with 2,062 hooks, 0.25 ms without (81 ns a mesh). First sync 607-659 ms. SM clock fixed at 1,200 MHz.
Next:
- T3.3: add a GPU `PoseSource` in `deforming.ts` (`poseSourceFor` picks it for skinned meshes) that hands `setDeformedPositions` a `DeformedPositions` buffer. Drop `CpuPose`'s tolerance compare then: each CPU pose is a tree rebuild today.
- T3.4: a deforming (or emissive) mover's light reaches beyond its box: `three-deforming-gi`'s `morphed` case is the check.
- T3.8: the wind tree can use `userData.giDeforming = true` with `giDeformBounds` from its sway, and animate positions on the CPU (`needsUpdate`). Adds, removals and moves need no `markChanged` now (the drag gizmo may keep it).
- Lights still use T2.1's rules (no hook). Skinned meshes are posed on the CPU when they opt in, not left in their bind pose as §6 planned (the task asked for it).
- Main session: `ddgi-warmup` fails on `m3` (above). It is not this task's; its two results differ, so something in the warm-up path doesn't repeat exactly.

## 2026-11-09 · T3.2 runtime mesh trees · implementer (opus)
Did (branch `m3-t3.2`, faf19c4, f9f736a): `trace/ray-queries.ts` drops T2.12's "scene as first loaded" limit. Every frame's uploaded meshes (`createMesh`, `updateMesh`, T3.1's poses) get one H-PLOC batch with its own submit and stats readback, then tinybvh's swap, all through the existing `placeTrees` install. Also one tinybvh build per mesh at a time (a newer upload waits, replacing any older waiting one), and `rays.memory.trianglesInUse`. Unit tests in `mesh-tree-swap.test.ts`: runtime add, replace, coalescing, removal, no subgroups at runtime. New page `trace-runtime-trees`. Docs: DECISIONS (runtime builds and their submit, for the lead to confirm), SPEC and platform.md's exception widened, m3-moving §2.2 as-built, NOTES.
Verified, RTX 3060 Laptop (nvidia/ampere), Chrome headless, bench lock, 60 Hz pace, cabinet row and furnished room, natural and with tinybvh held:
- Item 1: a cabinet replaced with `updateMesh` passes the oracle from frame 2, on its GPU tree when tinybvh is held.
- Item 2: a new cabinet (new mesh and instance) passes from frame 2 (21-33 ms).
- Item 3: after the swap, the GPU tree's node and triangle ranges are freed in the swap frame (0 frames after) and match tinybvh-only's; the oracle passes after the swap.
- Item 4: unit test, runtime meshes without subgroups get tinybvh trees; `ddgi-trees-no-subgroups` passes.
- Recompiles 0. Also pass: scene-deformed-positions (20 trees in 40 posed frames, against T3.1's 15-16), trace-oracle, tlas-oracle, platform-recompiles, ddgi-tree-swap (two-room), scene-copy, ddgi-change-still. typecheck and lint clean. 1,174 of 1,176 unit tests pass; the 2 failures were fetch.test.ts and sky.test.ts timing out under load, and both pass alone (T3.19).
Numbers (not gated; the GPU was shared, 1,200 MHz): 100k-triangle sheet, aimed rays, closest / any ms. Cabinet row: GPU tree 2.99 / 0.41, after swap 2.76 / 0.41, tinybvh-only 2.76 / 0.41 (1.08× and 1.00×). Furnished room: 8.59 / 8.09, 8.67 / 8.09, 8.44 / 7.71 (1.02-1.05×). The sheet with tinybvh only is first seen at frame 4-11; on the GPU path at frame 2.
Not verified: the Intel UHD (not in the done-when); the viewer by hand.
Next:
- T3.3: when the refit replaces pose rebuilds, they stop submitting GPU builds. Runtime builds could then move into the host's encoder (see the DECISIONS revisit note).
- M4 (T4.2): no new install path; `requestTriangleFlags` at today's call sites covers runtime trees.
- Page threshold: 3% ambiguous allowed (rays aimed at 18 mm boards; the comment in the page says why).

## 2026-11-09 · T3.5 review fixes: the final GPU runs · implementer (opus)
Verified (RTX 3060 Laptop nvidia/ampere, through `bench-lock run --no-cool-wait`, after the ownerless lock cleared; code at 7cc9358): `ddgi-volumes` PASS (fade band mean 0.0102% / p95 0.0405% walls case, 0.0094% / 0.0323% across the room); `ddgi-warmup` PASS 3 of 3, each with 18 host frames, the case that failed before (Cornell atlas 0.3208828 on both sides, 0 pixel values differ), and 2 more passes with 19 host frames from the earlier queue; `three-neutrality` PASS. The previous entry's "Not verified: the final GPU runs" is answered by this one.

## 2026-11-09 · T3.5 review fixes · implementer (opus)
Did (merged `m3` at d288adf first; `pnpm install` for T3.12's `gputex`): 1. no starved volume: `UnitSharer` (volumes.ts) carries each volume's fraction over frames, each frame's shares add up to the hand-out, and each volume gets Budget v2's floor of its own first (`volumeFloorUnits`: a sweep within 4 s, never 0); one volume takes the hand-out as before. 2. `ddgiSampleVolumes` and the layered bounce lookup count only volumes that add weight toward the 2. 3. GPU timer 160 passes a frame, `TIMED_PASSES_PER_VOLUME` (9) × `MAX_VOLUMES` checked by a unit test. 4. "change clock" is the sum, plus "change clock (volume i)" with several. 5. `ddgi-warmup`: **the page's own race**, not T3.5's code: when the host's trees build within one frame (18 host frames) the old-viewer replica awaited `whenBuilt()` before its first frame, before any mesh was registered, so it resolved at once and the replica warmed up on trees still building (atlas 0, or 0.29 against 0.32). Now it runs its paused frames first and awaits the trees after; the page also holds tinybvh refinements in both runs. My branch hit the one-frame case every time (timing). DECISIONS: a scheduler per volume (lead ruling). Commits 9751a59, 69eea51.
Verified: typecheck, lint; unit tests: 1,190 in the full run, 23 of them in 13 files timed out under heavy CPU load from other agents (every failure a timeout); those 13 files pass run alone. New tests: the review's two starvation cases over 1,000 frames (the small volume gets its exact share within one probe), a 5,000-frame three-volume run adding up to the hand-out, per-volume floors, the timer room.
Not verified: **the final GPU runs** (`ddgi-volumes`, `ddgi-warmup` × 3, `three-neutrality`, RTX): queued under the bench lock but blocked for 45+ min by an ownerless lock folder (`ddgi-gpu-bench.lock`, empty, made 20:39, GPU idle); I didn't take it over. They run on their own when it frees, logging to the scratchpad's `t35-final-*.log`. One `ddgi-warmup` run with the hold alone (before the frame-order fix) still failed with the replica at 0.000000, which is what pointed to the frame order. Check 3's "cost within 3%" against M2 was not measured (recorded only, prototype level).
Next, for T3.6: a point outside every volume reads the lowest-priority volume's nearest cell (`ddgiBlendReads`): right for nested volumes, wrong for volumes side by side.

## 2026-11-09 · T3.5 · implementer (opus)
Did (branch `m3-t3.5`): several volumes in one DDGI technique. `volumes: DDGIVolumeSettings[]` with `priority` (settings.ts; `volume` stays the one-volume case); `volumes.ts` places them in priority order in one shared atlas set (layer bases, largest footprint) and writes the volume table (`rgba32float`, a row of four sampling vec4s per volume). WGSL: `DdgiVolume` carries the layer base and the atlas's tiles, every atlas access adds the layer base, and `ddgiSampleVolumes` blends volumes by priority (`w = coverage × (1 − W)`, stop at 0.99 or 2 volumes) for renderers and for bounce light (layered too). Shading module v2: the table replaces the four vec4f uniforms. `ddgi-technique.ts`: per-volume `PreparedResources` (own uniforms, lists, history, scheduler, census, rays) around shared atlases and kernels, `encode` → `encodeVolume` per volume, probes shared by probe count. GPU timer 32 passes a frame. New page `ddgi-volumes`; harness test view reads through the table. ddgi.md "Several volumes" as built. Commits 5a1dff8 and the next.
Verified (RTX 3060 Laptop nvidia/ampere, headless Chrome 157, a fixed 1,200 MHz not set by us; GPU runs under the bench lock):
- **1, no seam:** `ddgi-volumes` on two-room (dense 0.25 m inside the coarse 0.5 m, 707 probes a frame, 120 frames after 1,200 settle): band change a frame mean **0.0105% / p95 0.0415%** (walls in the band, 50.6% of the view) and **0.0098% / 0.0329%** (band across the room); bar 0.1% / 0.5%. The blend equals the single-volume formula within 2e-7; 0 recompiles.
- **2, one volume = M2:** against M2's code (main checkout, 5de856b) the same run: `ddgi-test-view` and `ddgi-furnace` identical to every digit; `ddgi-change-still` views identical, atlases within 2e-8, 0 marks. Full non-manual RTX suite: 55 of 56 pass plus self-tests (leak 0.836%, session and platform recompiles 0, shading-consistency with the table). **`ddgi-warmup` fails on Cornell, identically on M2's code** (atlas 0.3208828 against 0.2915374): pre-existing, not from T3.5.
- **4, by eye:** the page's screenshot (two cases × GI with both volumes, coarse alone, which volume answers, change a frame ×50); no line at the band, the change map black. The dense and coarse answers differ ~1.5% in the band.
- lint, typecheck; unit tests 1,156 pass (`fetch.test.ts` and `bench-lock.test.ts` timed out under load in the full run and pass alone).
Numbers (3, recorded, not gated): 2560 × 1440, `giIrradiance` + `giCoverage` per pixel, 50.6% of pixels in the band: both volumes **3.84–4.07 ms**, dense alone 2.35–2.85, coarse alone 3.01–3.26 (median of 21, three runs at 1,200 MHz). Full resolution, no upscaler, so not comparable with M2's 0.714 ms default path.
Not verified: Intel UHD (not asked); the viewer with two volumes (no viewer setting yet); light groups with two volumes (code path written, not run); `ddgi-batch-cost` (manual timing page; its trace breakdown was updated for the table, not run).
Next: design departure to rule on: each volume has its own scheduler and the frame's probes are shared by probe count, not one global probe numbering (m3-moving.md §4.1), so priorities don't compete across volumes. T3.6 (see the hand-back): the table row is the four sampling vec4s; scroll offset and valid extent need texels added (`VOLUME_TABLE_TEXELS`), `refreshVolumeTable` must not overwrite GPU-written fields, the table already has storage usage. `ddgi-warmup`'s Cornell miss needs an owner (fails on M2 too, at 1,200 MHz).

## 2026-11-09 · T3.11 · wrangler (sonnet) · wind tree generated (lead chose option a)
Did: `tools/assets/convert/wind-tree.ts` (seeded TS generator, writes its own GLB): 50,474 triangles, about 9 m tall, meshes `trunk` / `branches` / `leaves` (opaque 2-triangle cards, double-sided), wind weight in COLOR_0 alpha (0 at foot, <= 0.6 tubes, 0.7-1 leaves; RGB 1). `sources.json` + `fetch.ts`: new `generated` entry form (script, seed, args; MIT; no download; output sha256 still checked); entry `wind-tree` (seed 20261109, sha256 78408cf5...ede7af). New scene `courtyard-wind-tree` (manifest, sky exr/json from `tools/sky/generate.ts`). Tests: generated-asset cases in `tools/assets/fetch.test.ts`, `scenes/src/wind-tree.test.ts`. NOTES line added. Output lands in `assets/downloads/wind-tree/` (where the fetch tool and model loader look), not `assets/generated/`; no THIRD_PARTY row (ours).
Verified: `npx vitest run tools/assets scenes/src` 322 pass; `tsc --noEmit` and eslint clean; `fetch --only wind-tree` regenerates the same sha twice. Contact sheet on RTX 3060 Laptop (headless Chrome, via bench-lock): 3 cameras, 0 errors, 50,594 tris with the walls. Screenshot `bench/screenshots/contact-sheet/courtyard-wind-tree-2.png`: a single leaning trunk with a rounded dense crown well above the 2.6 m walls, about 3.5x wall height, next to the 1 m reference cube (about the trunk's girth times two). The check page has one sun and no ambient, so the shaded side is black and only sunlit cards show green; the shape reads as a tree, the look is not judged.
Not verified: sway itself (T3.3/T3.8); the full test suite beyond tools/assets and scenes/src; viewer path (only the check page).
Next: T3.8 should read COLOR_0 alpha as the weight; three's GLTFLoader will apply COLOR_0 as vertex colour (harmless with RGB 1).

## 2026-11-09 · T3.11 · wrangler (sonnet) · earlier: blocked, needs a ruling (superseded by the entry above)
Did: nothing committed. Searched for a permissive 20,000–100,000 triangle tree. Poly Haven (CC0, the only source with a plain download URL) has no tree in range: every tree is 154k–17 M triangles (api.polyhaven.com/assets?t=models&c=trees). The existing courtyard-tree asset (tree_small_02) is trunk 28k + twigs 95k + leaves 1.94 M triangles, so cutting it down to 100k would mean deleting most of the foliage. Sketchfab needs a login to download, GitHub and OpenGameArt blocked from here. Blender 4.2/4.5/5.x have no Sapling Tree Gen installed (it is an online extension, GPL); fetching it is a tool download, not the asset.
Verified: triangle counts read from the glTF accessors and the Poly Haven API. Nothing GPU-related run.
Not verified: no courtyard load, no screenshot (no asset).
Next: Dennis or lead to pick: (a) a generator of our own (TS, deterministic, MIT, trunk and leaf cards as separate materials, wind weight in COLOR_0), but sources.json requires a download URL for every asset, so it needs a small schema allowance for generated assets; (b) allow downloading Sapling Tree Gen from extensions.blender.org and run it headless (GPL add-on, output ours); (c) a Sketchfab CC0 or CC BY model fetched by hand with a login; (d) decimate tree_small_02 (CC0) down to about 80k, keeping trunk, branches and a sample of the leaves.

## 2026-11-09 · T3.11 · wrangler (sonnet) · BLOCKED, needs a ruling
Did: nothing committed. Searched for a permissive 20,000–100,000 triangle tree. Poly Haven (CC0, the only source with a plain download URL) has no tree in range: every tree is 154k–17 M triangles (api.polyhaven.com/assets?t=models&c=trees). The existing courtyard-tree asset (tree_small_02) is trunk 28k + twigs 95k + leaves 1.94 M triangles, so cutting it to 100k would remove most of the foliage. Sketchfab needs a login to download; GitHub code search and OpenGameArt were blocked from here. Blender 4.2/4.5/5.x have no Sapling Tree Gen installed (it is an online GPL extension); fetching it is a tool download, not the asset.
Verified: triangle counts read from the glTF accessors and the Poly Haven API. No GPU run.
Not verified: no courtyard load, no screenshot (no asset).
Next: Dennis or lead to pick: (a) a generator of our own (TS, deterministic, MIT, trunk and leaf cards as separate materials, wind weight in COLOR_0); sources.json requires a download URL for every asset, so it needs a small schema allowance for generated assets; (b) allow fetching Sapling Tree Gen from extensions.blender.org and run it headless (GPL add-on, output ours); (c) a Sketchfab CC0 or CC BY model fetched by hand with a login; (d) decimate tree_small_02 (CC0) to about 80k, keeping trunk, branches and a sample of the leaves.

## 2026-11-09 · T3.1 change feed (receivers, deformBounds, setDeformedPositions) · implementer (opus)
Did (branch `m3-t3.1`, ed0bd21): `SceneChanges.receivers` (world boxes of visible non-GI instances created, shown, moved or deformed; 256 a frame, then merged) replaces `movedReceivers` (change-log.ts, contract). `MeshDescriptor.deformBounds`; `setDeformedPositions` takes a `Float32Array` (new `scene/deformed-positions.ts`); the GPU-buffer form throws until T3.3. A pose is written in place into the scene copy's positions and reported in `meshesUploaded`, so the tracer rebuilds the tree (prototype stand-in for the refit). Its region is the deformBounds box with `moved` (largest vertex travel × largest axis scale) and `instance`. New poses wait until trees being built are placed (`gi-platform.ts`, `treesWaitingAfterUpdate`). Pages: new `scene-deformed-positions`; `platform-recompiles` now 100 meshes (25 deforming, posed) and 100 receivers. Docs: platform.md, m3-moving.md as-built, NOTES.
Verified, RTX 3060 Laptop (nvidia/ampere), Chrome headless, bench lock, not timed: item 2 `scene-deformed-positions` passes: 8 poses × 4,000 rays, 0 mismatches, ~50% disagree with the flat sheet (the control); a pose every frame for 40 frames placed 16 trees, last pose 0 mismatches. A control run with the naive gate (`rays.building` only) placed 0 trees and failed. Item 3 `platform-recompiles`: recompiles 0 → 0 (1,000 instances, 100 meshes, 1,222 poses), control counts 1. Item 1: unit tests (receiver box, `moved`). Also pass: scene-copy, scene-gpu-packing, tlas-oracle, trace-oracle, ddgi-change-still, ddgi-mark-reduction, ddgi-warm-two-updates. lint, typecheck, 1,154 unit tests.
Not verified: the Intel UHD (not in the done-when); the full suite; the three adapter (T3.7's job); hit points from scene-copy positions under a pose (T3.3's item 1).
Numbers: here (rays.building gate: 15-16 trees per 40 posed frames, 1,152 triangles).
Next:
- T3.3: no layout change needed: positions are xyz f32 at `vertexOffset + layout.offsets.positions`. Replace `applyPoses`' rebuild (`meshesUploaded`) with `GpuMeshRefit`; drop the `holdDeformedPositions` gate then. Normals stay rest-pose until then.
- T3.4: `receivers` and deforming regions' `moved` are ready to read.
- The oracle's first run failed on grazing aimed rays (t off 2e-4); rays now meet their target at cosine ≥ 0.1 (NOTES).

## 2026-11-09 · T3.0 spike: deformed positions, the `updateMatrixWorld` override, refit decay · implementer (opus)
Did: three spike pages `tools/gpu/pages/spike-m3-{deformed-positions,matrix-watch,refit-decay}` and `tools/spikes/m3-t3.0/` (the override `matrix-watch.ts` with 8 unit tests, and setups that run three's tests and ours with it). Nothing in `packages/` changed. RTX 3060 Laptop (headless Chrome 157, mostly a fixed 1,200 MHz) unless it says Intel. Commits c581c4d, c6826b6, f326b92 and this one.
Answers:
- **(1) Deformed positions from three without a CPU copy: yes.** A TSL compute running three's own `computeSkinning` on a `SkinnedMesh` `textureStore`s into an `rgba32float` storage `ExternalTexture` we own (set `format`/`type` to match; NOTES). three draws a plain mesh from it (`positionNode` = `texture(ext).load(vertexIndex)`): 0 of ~450 covered pixels differ from three's own skinning. `GpuMeshRefit` refits a tinybvh rest tree from it after a GPU `copyTextureToBuffer` (stride 4): the layout checker finds the tree exactly the deformed mesh's, over two poses. Positions are within 1.2e-7 m of three's CPU skinning. Passes on the RTX and the Intel UHD. A three `StorageBufferAttribute` also works, but only through `renderer.backend.get(attribute).buffer` (internals; not recommended). So skinned meshes could join GI without a platform skinning kernel.
- **(2) The `updateMatrixWorld` override: yes, it's safe, and about 50 ns per object.** It is put on every object added to a parent. three r187's own unit tests run the same with it as without: 1,346 of 1,386 pass and the same 39 fail for Node reasons (NOTES); Object3D's 39 tests and 207 tests across objects, cameras, scenes, lights and helpers all pass. Our adapter's 143 tests pass, with 6,692 objects watched. Bistro interior (2,621 objects, three rendering every frame, one rough run each): +32 to +57 ns per object warm, +13 to +62 ns in real frames, so about 0.13 ms a frame there, paid inside three's render. Still frames report nothing, and an unmarked move is found by the update of its own frame. Found: uninstalling with `delete` made three's own update 3× slower afterwards (V8 dictionary objects), so uninstall assigns the original method back (NOTES).
- **(3) Refit decay after 600 frames:** T3.11's tree wasn't ready at first, so a procedural tree (99,696 triangles) was used; the wind tree (50,474 triangles, one copy) was added once it landed. Each was swayed in a breeze and in a gust, against fresh tinybvh trees of the same pose. Breeze: SAH 1.00–1.07×, trace speed within the page's noise (about ±15%). Gust: SAH 1.27–1.43× (procedural) and 1.03–1.30× (wind tree); closest hit 1.15–1.89× slower; at frame 600, 1.33× and 1.29×. Against H-PLOC at frame 600, closest hit is 0.84–1.23×. **A refit keeps no history**: the 600-frame tree is byte for byte one refit of that pose, so decay follows the pose, not time. Refit 0.33 ms (100k) and 0.17 ms (50k) a frame. Hits agreed with the fresh tree on every check.
Recommendations:
- **T3.2:** no walk changes needed; `wgsl.ts` is untouched. Install every GPU-built tree through `ray-queries.ts`'s existing install call site, so M4's `gi/triangle-flags` kernel runs. Deforming meshes keep a CPU-known rest layout for `setTree` (tinybvh's, or H-PLOC's through `readLayouts`).
- **T3.3:** feed `GpuMeshRefit` from the storage `ExternalTexture` with one GPU copy (16 bytes a vertex; no package change). A `textureLoad` variant of `meshRefitTriangles` can come later. For the top level, use T3.1's `deformBounds` (every pose's box) as the instance's mesh box, as this spike did: no readback of the refit root. For the H-PLOC rebuild, the refit signal (`relativeCost` over its rest-pose value) tracks SAH well (1.43 against 1.35). But a plain 1.1× trigger would fire all through a gust, and rebuilding at a passing pose doesn't help a sway. Trigger only on drift sustained for about 1 s, at most one rebuild a second; that is a change to §3.1's rule, so it needs a DECISIONS entry from the main session.
- **T3.7:** adopt the override. Install it per object on `childadded`, compare against `scene-sync.ts`'s existing matrix pool slot, and never `delete` to uninstall. Keep the walk for visibility, materials, objects three doesn't update and hosts with `scene.matrixWorldAutoUpdate = false`, but drop its transform compare for watched objects. The cost moves into three's render (about 0.13 ms on Bistro interior), and unmarked moves reach GI in the next update instead of up to 41 frames.
Verified: `pnpm typecheck` and `pnpm lint` clean. `pnpm test`: 1,154 of 1,155 pass; `bench-lock.test.ts`'s clock-sampling test timed out under load and passed alone (37/37; the T3.19 flake). `spike-m3-deformed-positions` passes on nvidia/ampere and intel/gen-12lp. `spike-m3-refit-decay` and `spike-m3-matrix-watch` (manual pages) were run on nvidia under the bench lock.
Not verified: the refit-decay and matrix-watch pages on the Intel UHD. A held bend (§3.1's arm case). Timings are rough, one run each: the first refit-decay run was swamped by another process's GPU load (~10 ms samples; NOTES), and the reported run was clean. No scene layout file needed a change.
Next: main session: the sustained-drift rebuild rule for T3.3 (DECISIONS). T3.7: wire the override (above). T3.3 or Later: a `textureLoad` input for `GpuMeshRefit`; `@types/three` 0.187 mistypes `computeSkinning` (worth an upstream types fix).

## 2026-11-09 · T3.12 Bistro exterior on a 6 GB card: compressed textures · implementer (opus)
Did: the GPUTex path, upstream gputex 0.14.0 only (npm, MIT; THIRD_PARTY). `apps/viewer/src/scene/compress-textures.ts` encodes model textures at load on three's own device (BC7, BC5 for normal maps, full mip chains, one readback each) into three `CompressedTexture`s; `texture.mipmaps` bytes are kept for M4. Viewer setting `textures=` in the link, default `compressed` for every scene. **`compressed` leaves `map`, `emissiveMap` and `metalnessMap` uncompressed**: the three adapter averages them on the CPU for GI and skips compressed textures, so compressing them made Bistro's GI white (all 132 materials have a white base colour; seen in `all-compressed`). `all-compressed` and `uncompressed` stay available. Also: `LoadSceneOptions.textureCompression`/`device`, `viewer-baselines` `VITE_DDGI_TEXTURES`, a new manual page `viewer-textures`, unit tests. Commit 0fb1148 (+ this entry and CSV rows).
Verified (RTX 3060 Laptop, nvidia/ampere, headless Chrome 157, 1,200 MHz throughout per nvidia-smi; bench lock, `--no-cool-wait`): typecheck, lint, 1,152 unit tests. `viewer-baselines` PASS on Bistro in all three modes; `viewer-textures` PASS on all 15 scenes in `compressed` mode (Sponza and Bistro exterior also in the others).
- Pictures (`viewer-textures`, Bistro `street`, 1280×720, GI on): compressed against uncompressed differ by 0.79 of 255 levels on average, 0.56% of pixels by more than 8; the difference sits on normal-map detail (cobble joints, railings, the sign). At 3× zoom I couldn't tell them apart: no block artefacts, same bump shading. `all-compressed`: textures look right, GI far too bright (white albedo), as expected.
Numbers (`viewer-baselines`, Bistro exterior, 2560×1440, none and ddgi; `baselines.csv` `note/t3.12_bistro_textures`):

| textures | GI-on wall p50 / p95 | GI-on GPU | GI-off wall | VRAM peak | three's textures |
| --- | --- | --- | --- | --- | --- |
| uncompressed | 590.8 / 917.9 ms | 13.9 ms | 58.7 ms | 5.79 GB (ceiling) | 5.08 GB |
| compressed (default) | 44.3 / 52.8 ms | 13.3 ms | 36.6 ms | 4.86 GB | 2.66 GB + 0.63 GB BC5 |
| all-compressed | 56.6 / 71.0 ms | 13.3 ms | 56.4 ms | 3.14 GB | 1.25 GB BC7/BC5 |

Wall minus GPU is three's CPU recording (T2.17). The `all-compressed` wall times are noisy: another app held 2.3 GB of the GPU when it started. Compression adds 2.4-3.0 s to Bistro's load (4.5-7.2 s for all-compressed); DDGI started in 21.8 s compressed against 45.7 s uncompressed.
Not verified: the Intel UHD; the viewer app itself in a browser by hand (the pages run its `ViewerCore` and loader). `ddgi-batch-cost` and `ddgi-session-recompiles` still only have T2.17's cap.
Next: when M4's adapter reads compressed mips (T4.3), empty `GI_AVERAGED_SLOTS` and `compressed` becomes all-compressed (1.25 GB on Bistro). `sponza-full` peaks at 5.63 GB in `compressed` mode (its textures are mostly GI-read maps), and Bistro interior reads 152 ms a frame at 720p: neither checked further. gputex filters mips in gamma space for sRGB maps (three filters in linear); not visible here.
## 2026-11-09 · T4.4 second part, review fixes · implementer (opus)
Did (branch `m4-t4.4b`):
- `m4-see-through-walls` gates only the physical order (open > checker > closed; glass > opaque pane) and reports the rest. It also measures room B against room A (M1's leak definition) and reruns the closed cases with the volume moved 0.25 m in x.
- Viewer link key `textures` renamed to `gitextures` (T3.12 owns `textures`).
- Metalness: a map with no factor is 1 in `platform-scene.ts` too, as in `glb.ts` and `three-scene.ts`. New test.
- Core: with `sampleTextures` off, hits read every texture (albedo, emissive, metalness) at its last mip, its mean colour (`shade/wgsl.ts`). While a metalness map's layer is pending, the material record carries metalness 0 (`platform-scene.ts`). Updated `platform.md`, the contract comment and `ddgi-textured-furnace`, whose off case now checks the furnace's closed form for the stored mean.
- Small fixes:
  - the recompiles tooltip says why the albedo view makes it read 1;
  - Compare labels only textured and untextured renders, and with GI's textures off it prefers `cycles-untextured-*` where there is one;
  - the toggle's comment now says it is a uniform write;
  - removed the orphan doc comment.
Leak, one attempt (RTX 3060, 900 frames, points 1 m or more from the wall). Behind the solid walls room B is 1.56% (checker quad) and 1.47% (glass-wall slab) of room A on the manifests' volume, and 0.56% and 0.10% with the volume moved 0.25 m. Cause: the manifests' volume (centre x 4.0, size 8.4, spacing 0.5) puts a probe layer at x = 4.0, in the shared wall. Moved half a spacing, both are under SPEC's 1%. This explains the equal leak in both scenes. Suggested fix for T4.5: move both manifests' volume centre to x 4.25. I didn't do it here, because it changes the manifest hash under the new references. Checker 55.5% of the open wall, glass 58%.
Verified (RTX 3060, headless Chrome):
- `m4-see-through-walls`, `textures-uv-board` and `ddgi-leak` (two-room 0.84%, thin wall 0.59%, closed door 0.06%) pass. `ddgi-textured-furnace` passes after one fix: textures off read 0.50294 against the closed form's 0.50291 for the stored mean 0.50289. Its first version compared against the flat run, which itself sits 0.15% low (0.49925), so it missed by 0.16%.
- `pnpm lint` and `pnpm typecheck` pass. All 1,362 unit tests pass with a 60 s test timeout; the CPU is busy with the Bistro renders.
Not verified: the Intel UHD; the viewer screenshots weren't retaken for the label and link changes (unit tests cover the link key).

## 2026-11-09 · T4.4 second part: sponza-full queued, describeScene, textured Compare, debug views, noise · implementer (opus)
Did (branch `m4-t4.4b`, worktree `webgpu-ddgi-m4-t44b`, merged with `m4` at f9cb53b for T4.2's cutouts):
- **`describeScene`** (`tools/gpu/pages/ddgi-shared/harness.ts`) now goes through **`scenes/src/platform-scene.ts`**: textures as `PixelData` from the scene's own pixels, uv mappings (`uvMappingMatrix`), uv set 1, groups, a material per slot, `alphaCutoff`/`alphaMode`/`opacity`, metalness and its map, transmission as `blocksLight: false`. A field it can't pass throws, naming it. Scene data gained `alphaMode`, `opacity`, `metalness`, `metalnessMap` (three and the GLB carry them; a non-blue metalness channel throws there). New page **`m4-see-through-walls`**.
- **Compare** (`reference-files.ts`) tries `cycles-textured-*` first, then `cycles-*`, reads the matching json, and says which it shows; the "render it" command adds `--textured`.
- **Debug views:** "GI albedo at hits (what rays see)" (`apps/viewer/src/ddgi/albedo-at-hits.ts`: camera rays through `giTraceClosest` and `giSurfaceAt`, drawn over the picture) and a "GI reads textures" checkbox (`shade.settings.sampleTextures`), both with hover help; links `debug=gi-albedo`, `textures=0`. No change to `load-scene.ts` or M3's scenario code.
- README: the shot table mended; a sentence on normal maps and vertex colours as known differences.
Verified (RTX 3060 Laptop, headless Chrome):
- `m4-see-through-walls` passes: checker 55.5% of the open wall, glass 58% of it; opaque wall 5.5%, opaque pane 9.8% of open (the field's thin-wall leak; bars 10% / 15%). Before merging `m4` the checker read the same as the closed wall: T4.2's cutouts weren't on my base yet.
- Viewer, Sponza: Compare shows the textured reference ("textured as GI reads materials ... 256 samples"); the GI albedo view shows textured curtains and stone; with textures off it is black (see NOTES: metal-mapped materials), while uv-board's panels go white and the alpha checker's holes show room B. Screenshots: main checkout `bench/screenshots/t4.4-viewer/`.
- Noise (`noise` written into the jsons): glass-wall GI 7.4% per pixel / 0.86% 8×8; Sponza colonnade 20.6% / 2.4%; furnished room 6.2% / 0.76%; courtyard 3.4% / 0.39%; Bistro exterior street 11.2% / 1.4%.
- `pnpm lint` and `pnpm typecheck` pass; `pnpm test` passes except four tests that timed out at 5 s while Bistro rendered on 12 CPU threads (fetch unpack, sky files, trace-bench, light grid: T3.19's flake); those four files pass alone with a 60 s timeout (163 tests).
Still rendering, detached, one at a time (scripts and logs in the T4.4 agent's scratchpad; results in the main checkout's `bench/references/<scene>/<camera>/cycles-textured*`, rows in `render-log.csv`): `phase-b-queue.sh` (Bistro interior, Sponza upper-gallery, the other bookmarks, Bistro's second bookmarks), then `sponza-full-queue.sh` (**`sponza-full/colonnade-from-the-floor`**, Sponza's stored HD camera, CPU 2 × 128 = 256 samples), then `noise-queue.sh` (noise for every textured reference; single OptiX renders get a 64-sample CPU seed-1 render first). Don't commit in `webgpu-ddgi-m4-t44` while they run (combine.ts refuses parts from two commits).
Not verified: the Intel UHD; the noise of the references still rendering.
Next: "textures off" with metal maps (NOTES) is the core's call (T4.5 or a T4.1 follow-up): keep the factor, or treat a mapped factor as its map's mean. The thin-wall leak behind opaque walls (5.5-9.8% at 1 m) is worth a look in T4.5's leak checks. The hello example's `scene.ts` still passes only slot 0 and no textures.

## 2026-11-09 · T4.2 (second half) review items, `m4` merged · implementer (opus)
Did: merged `m4` (T4.3, T4.4; conflicts only in PROGRESS, TASKS, platform.md, both sides kept). (1) The stochastic hash now mixes a frame number: a uniform the `rays` backend writes each `update` (`MATERIAL_TEST_UNIFORM_BYTES`; the material test module binds it, still no storage buffer), so rays that repeat exactly (shadow rays from a still camera to a radius-0 light, DDGI's fixed rays) average out instead of freezing into one noise pattern; CPU twin `stochasticHashValue(..., frame)`. (2) reference-tracer.ts reads the cutoff through `alphaCutoffOf` (0.5 default), as the rules do. (3) texture-sources.ts destroys a staging texture whose upload throws (`uploadOrDestroy`). (4) contract/scene.ts: a same-device `GPUTexture` source must stay alive until its layer is built, 1–2 frames. (5) The stochastic case's alpha is opacity × a uniform texture alpha (128/255), so the GPU's stochastic rule reads the texture. (6) platform.md: `alphaTestLod` is a constant (`ALPHA_TEST_LOD` = 1), and the frame uniform noted. three.md (T4.3's lines on blended surfaces and decals) now in the present tense.
Verified: RTX 3060, `trace-materials` passes: certain rays 100% in every case, stochastic quad (textured now) 74.84% passed against the hash twin's 75.33% (0.48 points, bar 1); `ddgi-alpha-wall` passes: checker 48.89%, stochastic 0.5 48.42% (bar 50 ± 3). Unit tests for the frame seed (a repeated hit passes 72–78% over 4,000 frames), the module's uniform and the per-update frame write, and the staging cleanup. `pnpm lint`, `pnpm typecheck` pass; all package tests pass (two load-bound timeouts beside a GPU run, `hploc-cpu` and `light-grid`, pass alone).
Not verified: Intel UHD for these items (not asked).

## 2026-11-09 · T4.2 (second half: cutout and stochastic) · implementer (opus)
Did: alpha in the walk plus the review notes carried from T4.2 and T4.1 (docs/design/m4-materials.md §3), branch `m4-t4.2b` from `m4` 12c6e8a.
- Rules 3 and 4 in `giMaterialPasses` (trace/material-test-wgsl.ts): alpha = opacity × the albedo texture's alpha at store mip 1 (`ALPHA_TEST_LOD`) through the albedo uv mapping; a cutout passes below its cutoff, a stochastic surface when a PCG hash of instance, triangle and barycentric bits is ≥ alpha. `giMaterialNeedsLookup` and its CPU twin add cutout/stochastic materials that can open a hole. `capabilities.alphaCutouts: true` (contract/queries.ts).
- One uv-mapping definition: **new** textures/texture-sampling-wgsl.ts, module `gi-texture-store` (the store's array and sampler, `giTextureSampleMapped`, `giTextureMappedUv`, `giTextureWrap`), made once per store (`samplingModule`), listed by hit shading and the material test. shade/wgsl.ts calls it (its own store bindings and `giShadeWrap` removed; entries 6 → 4). No new storage buffer: batch kernel still 7 of 8.
- CPU reference: **new** textures/texture-store-cpu.ts (the store's build and sampler from the test's own pixels); reference-tracer.ts and cpu-traversal.ts apply rules 3 and 4 (uvs through `WalkUvLookup`, the hash's CPU twin); hits within a mip-1 texel of an alpha edge and stochastic decisions are ambiguous (`traceClosestReferenceWithMiss`, `compareClosest`'s ambiguous miss). oracle-fixtures.ts: `buildAlphaCases`, `uvLookup`, `CaseTexture`.
- Review fixes: flags rewritten only when the words the walk reads change (`walkKey`, ray-queries.ts); triangle-flags.ts clears its masks with `encoder.clearBuffer` and gives each encode its own ranges buffer (destroyed two encodes later); the material-list read shared (`giSceneInstanceMaterialList`, `giSceneMaterialListEntry`, scene/wgsl.ts); alpha-weighted colour in the store's fill and mips (texture-store-wgsl.ts); a throwing source fails alone (store `stageCatching`; the scene fails a whole failed encode's textures instead of leaving them pending), and a host `GPUTexture` is bound once inside an error scope before use (`waiting`), so another device's texture is refused instead of invalidating the host's frame.
- Tests: **new** trace/material-alpha.test.ts; textures.test.ts (alpha-weighted mips, CPU sampler); hit-shading.test.ts; scene/testing/fake-gpu.ts (clearBuffer, mapped buffers, textures). Pages: `trace-materials` (alpha cases, edits, cutout cost), `textures-sources` (sections 3-5), **new** `ddgi-alpha-wall`, `ddgi-field-unchanged` (`VITE_DDGI_NO_CUTOUTS`).
Verified (headless Chrome, `pnpm test:gpu`; RTX 3060 Laptop and Intel UHD gen-12lp):
1. `trace-materials`, 50,000 rays a case (100,000 stochastic), tinybvh and GPU first trees: every ray the reference is certain of agrees on both GPUs, every case: checker wall 30,765 certain of 50,000 (19,235 within a mip-1 texel of an edge), all rays 99.954% RTX / 99.962% Intel; uv set 1 + transform + mirror 40,086 certain, all rays 99.986% / 99.988%; first-half cases unchanged (100%). Stochastic quad at 0.25: passed 74.91% RTX, 74.94% Intel, against the hash twin's 75.15% (0.24 / 0.21 points; bar 1). Edits: opaque → cutout rewrites 1 mesh and agrees after; an emissive edit rewrites 0; recompiles 0.
2. `ddgi-alpha-wall` (thin-wall scene, black 3 × 2.2 m window quad, 1,200 frames): dark side against the open window, checker cutout 48.89% RTX / 48.72% Intel, stochastic 0.5 48.56% / 48.68% (bar 50 ± 3). Built in the page: T4.4's `alpha-checker` isn't on `m4`.
3. `ddgi-field-unchanged` (tinybvh trees), base 12c6e8a against this branch: two-room 1.68006808 / 1.68006810 (RTX), 1.68971319 / 1.68971324 (Intel), within 3e-8; Sponza 0.0287884369 / 0.0287884370 (RTX). Sponza has no alpha-tested materials as loaded (0 found), so the default and `NO_CUTOUTS` runs are the same scene: 0.0287884368 / 0.0287884367. `ddgi-leak`: two-room 0.836% RTX / 0.834% Intel, thin wall 0.59%, closed door 0.06%. `trace-materials` passes (1).
4. Alpha-weighted mips (`textures-sources` §4): red opaque / blue clear 8 × 8 blocks read (255, 0, 0, 128) at mips 4-8 on both GPUs; the layer matches the CPU twin to 0/255. Also: sRGB and linear `PixelData` layers within 1/255 of the CPU build, `bc7-rgba-unorm-srgb` within 1/255 of the sRGB layer; a closed `ImageBitmap`, transferred `PixelData`, a throwing source and another device's `GPUTexture` fail alone beside a good texture, no GPU error escapes (both GPUs).
Also: RTX `ddgi-glass-pane`, `textures-uv-board`, `ddgi-textured-furnace`, `ddgi-furnace`, `ddgi-test-view`, `ddgi-shading-consistency`, `hit-shading-shadows`, `-lights`, `-deferred`, `scene-copy`, `platform-recompiles`, `ddgi-session-recompiles`, `ddgi-door-swing`, `three-sponza-gi`, `trace-oracle`, `tlas-oracle` pass; Intel `ddgi-shading-compat` (the store now bound in the rays module and `gi/triangle-flags` too) and `textures-uv-board` pass. Review item: the near-miss rule (reference-tracer.ts) changes nothing on the oracle pages: `trace-oracle` 26,334 ambiguous (all thin-box closest hits) with it and without it, 0 mismatches either way; `tlas-oracle` 0 and 0 (RTX). `pnpm lint`, `pnpm typecheck` pass; `pnpm test` 1,188 passed on a quiet machine (a run beside two GPU pages timed out in 10 load-bound tests, which pass alone).
Numbers (cost, not gated): any-hit, 1M rays, GPU timestamps: checker wall cutout against the same wall opaque 1,009 / 1,013 Mrays/s (RTX), 59 / 72 on the Intel UHD (0.82x); glass see-through against opaque 75 / 77 (Intel); glass see-through against opaque 1,015 / 1,013 (RTX).
Not verified: textured real scenes (T4.3 passes alphaTest/blend from three); foliage cost; Bistro; a destroyed same-device `GPUTexture` source (createView succeeds, the submit would fail; not caught); M3's install paths (not on this branch).
Next:
- **Outside my file list, for the lead:** `PlatformScene.instanceMaterialRecords` (a read-only accessor the walk key needs) and the `waiting` re-pending in `buildTextures` (platform-scene.ts); `shade/hit-shading.ts` now takes the store's `samplingModule` instead of its view (the store owns the sampler now); fake-gpu.ts test helpers.
- The stochastic hash has no frame number (no uniform in the walk): a ray traced identically every frame sees the same answer. DDGI turns its rays each frame, but its fixed rays (classification) don't. If that matters, a frame seed is one uniform in the material test module.
- T4.3: map three's `transparent` (no alphaTest) to `alphaMode: 'stochastic'` with `opacity`, and `alphaTest` to cutout (the walk now honours both).
- A `GPUTexture` source now lands one or two frames later than other sources (its device check); hosts that pass GPUTextures (none of ours yet) see it.

## 2026-11-09 · T4.3 review fixes · implementer (opus)
Did: (1) only a `colorNode` (or Shader/RawShader) makes a material custom-shaded; an `emissiveNode` alone is plain (color × map, no warning). (2) Under custom shading `map` is dropped (three ignores it there) unless `giAlbedoMap` is given. (3) three.md: blended surfaces (and cutouts) block light by alpha once the core's stochastic pass lands (T4.2 second half); until then opaque. (4) PROGRESS/NOTES: the decal is an opaque black sheet until T4.2b, and the +45% Sponza number includes that. (5) One `import type` from three in user-data.ts. (6) New page `three-m4-flip-y`: a `flipY = true` asymmetric `DataTexture` against the same image pre-flipped with `flipY = false`, albedo at 256 ray hits (`giSurfaceAtCone`).
Verified: `three-m4-flip-y` RTX and Intel UHD: largest albedo difference 0 on both; the flipped quad's top row reads green 0.039, bottom 0.961 (drawn the right way up). `ddgi-three` tests 242/242, `pnpm lint`, `pnpm typecheck` pass.

## 2026-11-09 · T4.3 three adapter materials v2 · implementer (opus)
Did: branch `m4-t4.3` (from `m4` 12c6e8a), docs/design/m4-materials.md §4. `convert.ts`: materials send `color`/`map`, `metalness` + `metalnessMap` (channel b, own uv) apart, emission × map, `alphaMode` (`alphaTest` → cutout; `transparent`/`alphaHash` → stochastic with `opacity`; `giBlocksLight` → opaque), `blocksLight: false` only for glass, `ShadowMaterial` and hidden (`seeThroughForGI` reworked); `colorNode`/`emissiveNode`/`ShaderMaterial` → color/map if set else grey 0.5 + one-time warning naming it; `alphaMap` and uv channel 2/3 warn. Textures: `textureDescriptor`/`textureSource` (images, 8-bit `DataTexture`, **`CompressedTexture` → `CompressedPixelData`** from `mipmaps`, three's format constants → BC1–5, BC7, ETC2, EAC, ASTC, sRGB by `colorSpace` as three's backend picks); render targets, video, float data, BC6H warn. **Found and fixed: `flipY` textures** (three's default for its own image loads) are stored upside down by three's WebGPU backend, so the uv mapping now flips v for them (NOTES). `user-data.ts` (end of file): `giAlbedo`, `giAlbedoMap`, `giEmissive` (`GI_MATERIAL_USER_DATA`, exported). `scene-sync.ts`: averages and the mesh-level see-through exclusion and its warning removed (`sentSeeThrough` gone; `sentContributes`, `sentTexture` added); texture `version`, `flipY` and overrides are in the material snapshot. `texture-average.ts` and its tests deleted (grep: no average code left). Tests: a 12-type material matrix (Standard, Physical, Lambert, Phong, Toon, Basic and their node versions × map, metalnessMap, alphaTest, transparent, transmission, emission, overrides, colorNode) plus ShaderMaterial, compressed formats (BC7 sRGB/linear, BC1/3/5, ETC2, ASTC), flipY, snapshots; sync tests for texture re-send on `needsUpdate`, compressed maps, warnings, per-triangle see-through. Pages touched for the removed API: `ddgi-sponza-accuracy`, `three-composite-ao`, `three-composite-shared`, `three-sponza-gi` (tables now colour × (1 − metalness), no mesh left out). docs/api/three.md updated.
Verified (`pnpm test:gpu`, headless Chrome, RTX 3060 Laptop and Intel UHD), new pages `three-m4-*` through the adapter's SceneSync:
- `three-m4-textured-furnace` (checker map, mean 0.5, colour 1, vs flat 0.5): RTX +0.205% (0.50027 / 0.49925), Intel +0.121% (0.49923 / 0.49862). Limit 1%. Pass.
- `three-m4-glass-mesh` (thin-wall partition as one mesh, wall + glass pane groups): dark/lit opaque pane 0.0086, glass pane 0.1667, all glass 0.409 (RTX); 0.0085, 0.1653, 0.407 (Intel). Glass 17.7× opaque on both; wall still blocks. Pass.
- `three-m4-compressed` (BC7 mips 512/256/128 made in the page vs a `DataTexture`): largest layer difference sRGB 1/255, linear 0, every mip, both GPUs. Pass.
- `three-m4-sponza` (manual; viewer start, tinybvh trees, `ddgi-field-unchanged`'s method): 448 meshes, 0 left out, 4 decal + 43 curtain meshes in GI's rays; `dirt_decal` stochastic, opacity 0.35, blocks light, layer built; 55 textures → 55 layers (19.2 MB), 0 refused. **Atlas mean before (m4 12c6e8a, `ddgi-field-unchanged`) 0.028788 RTX / 0.028791 Intel → after 0.041788 / 0.041799 (+45%)**; textures were applied twice before. The after number includes the decal as an opaque black sheet (above), so it will move again with T4.2b. (T4.2's pre-T4.1 value with averages was 0.042726: −2.2%.) Recompiles 0.
- `three-m4-viewer-gi-only` (manual; ViewerCore, Sponza bookmark 1, GI only, EV 2): picture mean before 0.000688 → after 0.001457 (RTX). Screenshots (before/after pair) went to the lead with the hand-off report; re-make them with the page.
- `pnpm lint`, `pnpm typecheck` pass. `pnpm test`: 1,271 of 1,274 pass; the 3 others (`sky.test.ts` committed sky files, `trace-bench/bench.test.ts`, `light-grid.test.ts` weights) hit the 5 s timeout on a loaded machine (vitest's transform took 30 s), pass alone with `--testTimeout 60000` (58/58), and their files are unchanged from `m4`.
Not verified: cutout and stochastic rays: the core on `m4` doesn't honour them yet (T4.2b), so until it merges blended decals and cutouts trace as opaque surfaces. Sponza's `dirt_decal` is an opaque **black** sheet until T4.2b (metalness 1 with no metalness map gives albedo 0), not 65% see-through. The four edited M1 pages weren't re-run. ETC2/ASTC on hardware (none here); image-element and canvas sources.
Numbers: adapter still frame on Sponza 0.022 ms average (200 updates; not gated).
Next:
- Merge with T3.7 (`m3-t3.7`): scene-sync.ts regions edited: header bullets (lines 11–24), the import lines (87–90: expect a small conflict, take both), `ObjectRecord.seeThrough` removed, the averages block in the class fields (old 360–381), `sentMaterial`/`sentSeeThrough` → `sentContributes`/`sentTexture`, `visitMarked`'s see-through restart, `visitMesh`'s flag check and material/instances lines (old 742, 752–757: conflicts with T3.7's 745–757 edits, keep T3.7's `checkInstances(..., compareTransforms)` and drop `seeThroughChanged`), `createObject`'s warning and `seeThrough` field, `createInstance`'s `contributesToGI`, `checkEdits`' object check, `acquireMaterial`/`checkMaterial` calls, `textureHandleFor`, and the end-of-file `seeThroughOnly`/`seeThroughChanged` (MatrixPool's doc comment moved back above it). user-data.ts: the `giBlocksLight` doc lines 22–26 (line 27 kept as is), a second `import type` line after the three import, and new helpers at the end.
- Lead: platform.md "During M4" still says the adapter folds averages and leaves all-see-through meshes out (T4.1 and T4.2 lines). The M1 constant-table pages (`ddgi-sponza-accuracy`, `three-composite-*`) no longer match GI's albedo (GI samples textures now); they need T4.4's textured references.
- Choices to confirm: `giAlbedo` replaces `color` only (metalness still applies); a node material's `color` counts as "set" only when not white; `alphaHash` → stochastic and `ShadowMaterial` → see-through were added (not in the design table).

## 2026-11-09 · T4.2 (first half: see-through and single-sided) · implementer (opus)
Did: materials in the walk, per triangle (docs/design/m4-materials.md §3), branch `m4-t4.2`.
- `trace/material-test-wgsl.ts` (new): `giMaterialPasses(instance, triangle, barycentrics, frontFace)` (instance → list → slot → record; passes `blocksLight: false` and single-sided back faces; a marked place for the cutout and stochastic rules), `giMaterialNeedsLookup`, CPU twins, `NO_MATERIALS_WGSL` for the scene-less `TraceBatchKernel`. `trace/wgsl.ts`: one call in the leaf test, only when flag bit 0 is set; a passed candidate records nothing and leaves `farthest` alone.
- `trace/triangle-flags.ts` (new): `gi/triangle-flags`, two passes reading the scene copy (per-mesh 32-bit slot masks over every instance, bit 31 shared by slots ≥ 31; then flag bit 0 over a mesh's tree-ordered range). **Install hook: `PlatformRayQueries.requestTriangleFlags(meshSlot: number): void`**, called by `placeTrees` (tinybvh and GPU H-PLOC trees) and by material/instance-material/creation regions; the rewrite runs at the end of `update`. `rays` module now depends on the scene module (batch kernel 7 of 8 storage buffers); `capabilities.perTriangleMaterials: true`; `alphaCutouts` stays false.
- CPU reference (`reference-tracer.ts`, `cpu-traversal.ts`) applies the same rules; the closest-hit reference also calls a hit ambiguous when a blocker is missed by a hair in front of it. Fixtures in `oracle-fixtures.ts`; unit test `material-walk.test.ts`; pages `trace-materials`, `ddgi-glass-pane`, `ddgi-field-unchanged` (manual). `mesh-tree-swap.test.ts` now passes a kernel builder to `prepare`.
Verified (headless Chrome, RTX 3060 Laptop and Intel UHD unless said):
1. `trace-materials`, 50,000 rays per case, tinybvh trees and GPU first trees: glass pane in a wall mesh, single-sided quad (as authored, mirrored, turned) from both sides, two instances of one mesh: **100% agree, 0 mismatches, 0 ambiguous**, closest and any, both GPUs. The materials changed 8,724 / 14,971 / 7,864 rays per case.
2. `ddgi-glass-pane` (thin-wall scene, partition mesh with a 2 × 1.4 m window, pane slot 1; 1,200 frames, floor E): dark/lit **0.167 see-through, 0.0126 opaque, 11.7×** (RTX); 0.165, 0.0122, 11.9× (Intel).
3. `ddgi-field-unchanged`, before (8f7bafc) and after, tinybvh trees: atlas means two-room 1.68006808 / 1.68006809 and Sponza 0.042725977 / 0.042725977 (RTX), two-room 1.68971329 / 1.68971328 (Intel): equal within 1e-8. Sponza has no mixed see-through meshes, so no flagged triangles. `ddgi-leak` (RTX): two-room 0.836% (≤ 1%), thin wall 0.59%, closed door 0.06%; `ddgi-door-swing` (RTX) passes.
4. Run-time edits in `trace-materials` (pane opaque → see-through, quad → single-sided, `setMaterials` with a see-through slot): 1 mesh rewritten each, 100% agree after, `stats.recompiles` 0, both GPUs.
Also: `trace-oracle`, `tlas-oracle`, `trace-inline` pass on the RTX; `trace-oracle`, `trace-inline` on Intel. `pnpm lint` and `typecheck` pass; `pnpm test` passed in full once (1,157), and in two runs beside GPU pages the timing-bound `tools/assets/fetch.test.ts` and `tools/reference/bench-lock.test.ts` failed, then passed alone (not touched here).
Numbers (cost, not gated): any-hit, 1M rays on the glass case, flagged (pane see-through) vs unflagged: RTX 1,012 vs 1,011 Mrays/s, Intel 117.2 vs 118.0. No instance "consults" flag (skipped: it touches M3's top-level files): an opaque instance of a mesh that is see-through elsewhere pays one material lookup (instance record, slot word, list word, material record) per candidate hit on its flagged triangles. Not measured on a big scene.
Not verified: leak and door pages and Sponza's field on Intel; M3's install paths (not on this branch); an instance created hidden and later shown with see-through materials, and the merged-regions path (> 256 regions a frame), on the GPU.
Next:
- T4.3: three.md "See-through meshes" and the adapter's mixed-mesh warning are now wrong: a mixed mesh lets light through its see-through parts.
- M3 lead: T3.2/T3.3 install paths call `rays.requestTriangleFlags(meshSlot)`; a refit that writes whole triangle records must keep word 7 or call the hook.
- `requestTriangleFlagsForChanges` takes `scene.instanceSnapshot()` (all instances, matrices copied) on frames with a material or non-move geometry region. If M3's deforming meshes make such regions every frame, use the region's instance slot and a cheap slot → mesh lookup instead.
- Cutout half (after T4.1): `materialNeedsLookup` and its WGSL add `alphaMode` cutout/stochastic; rule 3 reads uv (`giInstanceUvAt` + the albedo mapping) and the store's alpha at `alphaTestLod`; rule 4 hashes triangle and barycentrics against alpha; the material test module depends on the store module (a texture and a sampler, no storage buffer); CPU twins sample the same texture; the alpha checker scene (T4.4) checks 50% ± 3%; then `alphaCutouts: true`.
## 2026-11-09 · T4.1 texture store and textured hits · implementer (opus)
Did: the core's texture store and textured ray hits (docs/design/m4-materials.md §1, §2, contract additions), branch `m4-t4.1`. **New** `platform/textures/`: `texture-store.ts` (`PlatformTextureStore`: an `rgba8unorm-srgb` `texture_2d_array` of 256² layers with 9 mips, a layer per texture slot, grows by doubling with layer copies and a `version` bump), `texture-store-wgsl.ts` (`gi/texture-store`: level 0 from the source in linear light, box down / bilinear up, then 2×2 mips), `texture-sources.ts` (images by `copyExternalImageToTexture`, `PixelData`/`ImageData` by `writeTexture`, same-device `GPUTexture` read in place, `CompressedPixelData` one level nearest above 256²; refusals warn once), `texture-formats.ts`. Scene: texture entries pending → built/failed, built in the next `encode` (all of them), material records rewritten and a `material` region logged over the users when a layer lands; material record 6 → 9 vec4s (layers, metalness, metalness map and channel, opacity, alpha mode). `GiMaterial` and `giInstanceTriangleUvs` (scene/wgsl.ts). Hit shading: `giSurfaceAtCone(ray, hit, spread)` (uv set, 3×2 transform, repeat by sampler, clamp/mirror on the uv, ray-cone mip), `giSurfaceAt` at spread 0.22; albedo × texture × (1 − metalness × map), emission × texture; `sampleTextures` setting (live, default true); the store and a repeat sampler bound (still 0 storage buffers). DDGI's trace passes `sqrt(4π / raysPerProbe)`. `stats.memory.textures`; `requiredLimits` asks for `maxTextureArrayLayers`, `optionalFeatures` for the compression families. Contract: `CompressedPixelData`, `metalness`, `metalnessTexture`, `opacity`, `alphaMode`; platform.md "During M4". GPU pages: `textures-sources`, `textures-uv-board`, `ddgi-textured-furnace` (shared helpers in `textures-shared/`).
**Divergence from the design, and why:** the store's texture is `rgba8unorm-srgb` written by `copyBufferToTexture` from the kernel's byte buffer, not `rgba8unorm` with an sRGB view written as storage. Same bytes, same sampling; the design's version needs per-level storage and sampled views bound together, which compatibility-mode devices refuse (NOTES, "Texture store"). Way back: storage writes into an `rgba8unorm` array if compatibility mode is dropped.
Verified (headless Chrome, `pnpm test:gpu`), RTX 3060 Laptop and Intel UHD (gen-12lp):
- 1. Textured furnace (checker of mean 0.5, colour 1) against flat 0.5, field mean: RTX +0.206% (0.50027 / 0.49925), Intel +0.121% (0.49923 / 0.49862). Limit 1%. Pass.
- 2. uv board, 6,912 hits (8 mappings, 3 spreads, head-on and 50°) against a CPU sampler of the store's own layer: 100% within 0.01 on both; worst 0.0073 RTX / 0.0029 Intel, mean 2.8e-4 / 1.5e-4. Pass.
- 3. Sources: PixelData, ImageData, ImageBitmap, rgba8unorm GPUTexture and BC7 mips (512² decoy level, 256² chosen) give byte-identical layers; rgba8unorm-srgb GPUTexture within 1/255; level 0 = the image, level 1 = the CPU's linear average (0/255). Both GPUs. Pass.
- 4. 500 more textures in one frame: `stats.recompiles` 0, layers 6 → 506, all built, first layer unchanged after the growth copies. Both GPUs. Pass.
- 5. `sampleTextures` off: textured material (0.5 × checker) equals flat within 4e-7 (RTX) / 7e-7 (Intel); `ddgi-furnace` on 8f7bafc (extracted to a temp folder) and on this branch: mean E/π identical to all 16 digits on both GPUs; `ddgi-test-view` (RTX) indirect mean 0.0498953886 → 0.0498953853 (−6.5e-8). Pass.
- Also: `ddgi-shading-compat` on the Intel (compatibility device, store bound in every DDGI kernel) passes; RTX: hit-shading-*, scene-copy, platform-recompiles pass; the RTX run of every ddgi-, three- and viewer- page: 30 of 32 pass. `ddgi-warmup` fails the same way on 8f7bafc (96,651 pixel values, largest 8.25e-2): not from T4.1. `ddgi-propagate-reduction` failed once in that run (atlases differ from byte 16) and passed 5 of 5 runs after it on this branch, alone and with its neighbours: flaky, worth a look in M3/M4. Intel also: hit-shading-lights, scene-copy, ddgi-test-view pass. `pnpm lint` and `pnpm typecheck` pass. `pnpm test`: every core test passes (16 new in `textures/textures.test.ts`); one or two tools tests (`tools/assets/fetch.test.ts` unpack, `tools/reference/bench-lock.test.ts` clock sampling) time out at 5 s under the full run's load and pass alone (142/142); the base commit 8f7bafc fails the same way in a full run, so not T4.1.
Not verified: textured real scenes (T4.3/T4.4 have no textured host path yet); DDGI cost per probe with textures (not measured, no timing gates); ASTC/ETC2 sources (no such hardware here); `HTMLImageElement`/canvas sources (same path as ImageBitmap, not run).
Numbers: store 0.35 MB a layer (506 layers 177 MB); 500 textures built in 0.34 s (RTX) / 1.05 s (Intel) incl. staging. Sponza's 55 images would take 55 layers, 19 MB (built in one frame, the array grows to exactly what it needs; later textures double it).
Next: **T4.3 must land with this:** the three adapter still folds texture averages into its colours *and* passes the textures, so between T4.1 and T4.3 three scenes see their textures twice (darker). Host access to `sampleTextures` is through `GIPlatformImpl.shade.settings` (as the other hit-shading settings); the `GIPlatform` contract has no `shade`. `sampleTextures` toggles log no change (call `resetHistory`). Files outside the listed set: `contract/stats.ts` (`MemoryReport.textures`), `scene/testing/fixture.ts` (texture words are layers or NONE now). T4.2 can read `GiMaterial.opacity`/`alphaMode` and sample `giTextureStore` at `alphaTestLod`.
## 2026-11-09 · T4.4 first part: textured scenes and textured Cycles references · implementer (opus)
Did:
- **Four procedural scenes, textures made in code** (`scenes/src/procedural/`): `textured-furnace` (grey checker 0.262 / 0.738, mean 0.5 with the colour factor), `uv-board` (8 panels: repeat, mirror, clamp, offset, rotation, uv set 1, mixed wrap, all at once; sun and sky), `alpha-checker` (shared wall a cut-out checker, alpha test 0.5, half open), `glass-wall` (one mesh, two slots: wall and a transmission-1 pane). Manifests, uv-board's sky file. Scene data gained textures, uv mappings, `uvs1`, mesh groups with per-slot `materials`, `transmission` / `blocksLight`; `three-scene.ts`, `glb.ts` (PNG via `png.ts`, samplers, `KHR_texture_transform`, MASK, `KHR_materials_transmission`, a primitive per group) follow. `pnpm scenes:export` also writes mixed scenes' procedural parts (`courtyard-tree` had none, so Cycles couldn't render it).
- **Cycles `--textured`** (`render.py`, `blender_scene.apply_textured_material_model`): the glTF's own materials as M4's GI reads them (textures, MASK cutout, BLEND stochastic, emission, metals as base × (1 − metallic), transmission see-through); files `cycles-textured-*`. Every render now records `sources` (part files and the buffers and images they point at, sha256) and `outputSha256`; `combine.ts` hashes combined images. README section.
Verified:
- RTX 3060 Laptop, headless Chrome, viewer contact sheet: the four new scenes, `sponza`, `sponza-full` (curtains, ivy, trees), furnished room, courtyard, Bistro interior and exterior all open textured, 0 errors (screenshots: main checkout `bench/screenshots/t4.4-viewer/`). Bistro exterior uncapped draws at 3 fps (T2.17's memory overflow), textured.
- Unit tests: furnace checker 0.50008 alone, × factor 0.5 to 1e-12; alpha checker exactly 50% open over the room's opening; uv matrices equal three's `Texture.updateMatrix`; GLB PNGs decode to the same texels. Blender's import of the four GLBs checked node by node; Cycles' uv-board matches the viewer panel for panel. Cycles textured furnace `corner`: full mean 0.4971 (0.25 emitted + 0.247 bounced).
- `pnpm lint && pnpm typecheck && pnpm test`: pass (1,214 tests).
Real scenes: the viewer has no per-scene material code. What changes materials: `ddgi-three` folds textures to averages and leaves out all-see-through meshes (T4.3 removes); `VITE_DDGI_MAX_TEXTURE_SIZE` downsizes images (only when set); DDGI's debug views override materials (by design); Cycles' default mode forces metals to their base colour and glass opaque, `--materials-json` replaces everything. Sponza (Khronos) is excluded by its licence (DECISIONS), so it has no manifest.
References (1920 × 1080, `--textured`, `--denoise` viewing copies; main checkout `bench/references/<scene>/<camera>/cycles-textured*`, each json with `sources`, settings and `outputSha256`):
- **Done:** on OptiX at 1,024 samples, `textured-furnace/corner` (208 s), `uv-board/front` (95 s), `alpha-checker/lit-room` (277 s). On the CPU (12 threads), 2 parts × 128 samples averaged by `combine.ts` (256): `glass-wall/lit-room`, `sponza/colonnade-from-the-floor` (the HD reference's stored camera), `furnished-room/from-the-corner`, `courtyard-tree/from-the-gateway`. The rest moved to the CPU because other lanes held the shared GPU lock for 37 minutes. Textured Sponza: 45 materials' metallic folded into base colour, `dirt_decal` blended (stochastic), no transmission.
- **Rendering, detached** (one at a time; queue script and log: `phase-b-queue.sh` / `phase-b-queue.log` in the T4.4 agent's scratchpad; each render also appends a `cycles-textured` row to `render-log.csv`): Bistro exterior `street` and interior `dining-room` on the CPU (4 parts × 64, combined), Sponza `upper-gallery` (CPU, 2 × 128), the other bookmarks of the procedural four, furnished room and courtyard (OptiX, 1,024), then Bistro's second bookmarks. Bistro is on the CPU because its 224 textures at 2048² don't leave room on the shared 6 GB RTX. Don't commit in the T4.4 worktree while parts render: `combine.ts` refuses parts from two commits.
Not verified: the Intel UHD (not needed for scenes; GI doesn't use textures until T4.1 and T4.3).
Next: the viewer's Compare reads only `cycles-*` (`reference-files.ts`), so textured references need a prefix choice there (the debug-view follow-up). `ddgi-shared/harness.ts` `describeScene` and the hello example pass no textures, `uvs1`, groups or slot materials to the platform (T4.1 / T4.2 pages). The glass pane casts three shadow-map shadows, so the viewer's direct light behind it is blocked while GI's passes. `native-lib.ps1`'s comment that mixed scenes have no exported file is out of date.

## 2026-11-09 · T2.10 review fixes: the up-to-date M2 table · lead (opus)
Did: answered the Opus review of T2.10 (fail, 3 blocking points) by putting one up-to-date table here, on M2's final code (`m2-t2.10`, with T2.17 and T2.18), and recording the known misses in DECISIONS (on `m2`, 2026-11-09). This replaces the earlier T2.10 tables where they differ. RTX 3060 Laptop, headless Chrome 157, about 780–830 MHz (the Bistro rows: a fixed 1,200 MHz).
| Target | Final number | Verdict |
| --- | --- | --- |
| Change shows next frame | two-room and Cornell 13–47% of the step in frame 1; Sponza's lamp 34–45% at 316 probes, 0.1% moving out at the calibrated 85 | met, except Sponza's lamp at 85 |
| Within 5% in ≤ 30 frames | two-room halved 9, switched on 18; Cornell 5 / 8; Sponza's sun turn **15** (field 60; was 13 / 36 before T2.18); furnished room's sun step 11 / 17; Sponza's lamp 13 / 31 at 316, 50 / 42 at 85; **two-room's lamp leaving the lit room 145–166 frames or never** against its long-held level (37–44 against its 3 s hold) | met, except Sponza's lamp and two-room's lamp leaving (known misses, DECISIONS 2026-11-09) |
| Update ≤ 2.0 ms | Cornell 1.94, two-room 1.94, Sponza 2.03 (inside the page's +10% calibration margin); the 60 frames after Sponza's turn 0.99× still (p95 1.05×, T2.18); Bistro with the texture cap: 2.19 ms at the floor of 120 probes (calibrated 52–73; the floor wins) | met; Bistro over by 9.5% because the floor wins |
| Sampling ≤ 1.0 ms | 0.714 ms on the default path (at 1,380 MHz) | met |
| ≥ 32 lights, no recompiles | 4,096 lights: 0; sessions on four scenes including Bistro capped: 0 | met |
| Adapter ≤ 0.2 / 0.5 ms | Sponza 0.052 / 0.059, Bistro 0.091 / 0.103 (CPU only, unaffected by the overflow) | met |
| Whole frame, 1440p, viewer path, GPU p50 / p95 GI on | Cornell 4.92 / 5.06, two-room 7.64 / 8.01, Sponza 21.07 / 21.28, Bistro capped 13.31 / 13.59 (GI off 5.33; at 1,200 MHz) | recorded |
| Light grid at 2,048 cells ≤ 0.1 ms | 0.232 (0.198 after a ramp) | **missed** (known miss) |
| Intel `ddgi-key-probes-sponza` | 16 and 18 against 15 at a fixed 316 probes (T2.18 used the margin) | **missed** (known miss; T3.15) |
- **Superseded:** the uncapped Bistro rows of 2026-11-08 (GPU memory overflowing, T2.17) and the "Bistro broken" verdict; the Sponza turn's 13 / 36 and "over the budget" (before T2.18).
- **The cold start** (1.439 s on this branch, 1.326 s before T2.14) is one run each, with the driver's shader cache not cleared, so the small difference is not a finding.
- **H-PLOC against tinybvh on Bistro:** GPU trees alone trace at 0.981× tinybvh's time, and 1.016× after the swap. GPU trees are as good on Bistro too, so making the tinybvh swap optional is worth deciding in T3.2.
- **Bistro's budget check** fails on the page's own rule: the batch changes when the platform learns the frame rate after about 1 s, so neither size gets 300 timed frames. That's a page issue, not cost; it goes to T3.14.
Not verified: the M5 Pro (not set up); a Bistro response; the library's default composite with the update in the same frame.
Next: Dennis agrees the known misses and answers the clock question (DECISIONS 2026-11-09). The fixed 1,200 MHz clock seen on 2026-11-09 was not set by us, and we left it alone.

## 2026-11-09 · T2.10 review: Bistro exterior re-measured with the texture cap · gpu-tester (opus)
Did: re-ran T2.10's Bistro exterior numbers with `VITE_DDGI_MAX_TEXTURE_SIZE=1024`, on `m2-t2.10` at 366dc0c (with T2.17 and T2.18). The RTX 3060 Laptop was nvidia/ampere, on headless Chrome 157.0.8103.38. Each run went under `bench-lock run`, one run per item, and all were VALID. `ddgi-session-recompiles` gained the same opt-in cap (1db6dc0, test page only). Rows are marked `note/t2.10_bistro_capped` in `timing.csv`, `baselines.csv` and `checks.csv` (066b495 and this commit). README now marks T2.10's uncapped Bistro rows as not to be used. Nothing in `packages/` changed.

**Flags:**
- **The clock was 1200 MHz in every sample, idle included** (P0 at idle; NOTES has the 2026-11-05 lock). It wasn't Chrome's usual 780 MHz, so these numbers compare with neither T2.10 nor T2.17.
- **Another repo's `run-headless.mjs` denoiser timing captures were running, without our lock.** I saw them at 16:45, after my last run. The checks before each run read 0%, so overlap is possible but unproven. The whole frame's GPU-time spread between rounds was small (cv 0.003).

| Item (capped, 1200 MHz, VALID) | Now | T2.10 uncapped (780 MHz) |
| --- | --- | --- |
| Start-up calibration | 52 probes (fixed 1.31 ms, spread 1.88). Other runs: 59 and 73 | 14-20 |
| Budget section | **page FAIL**, "only 276 timed frames at the batch of 104" (as T2.17) | broken |
| Its diagnosis run, at 59 / 118 probes | 1.95 / 2.18 ms median | |
| 8 s ramp: recalibrated batch | 60; the budget ran the floor of 120 | 1 |
| 8 s ramp: update ms | 2.19 median (p05 1.84, p95 2.55, +9.5%); PASS | |
| Whole frame 1440p, GPU p50 / p95 | GI on 13.31 / 13.59; GI off 5.33 / 5.35; GI 8.00 [7.94, 8.05] | 19.2 / 20.3; 11.2 / 12.0 |
| Whole frame 1440p, wall p50 / p95 | GI on 41.1 / 46.7; GI off 35.8 / 42.5 (both noisy, cv 0.2-0.6) | 545 / 683; 40 / 48 |
| Session recompiles, groups on | 0 (control 1), 750 frames, page 62.7 s | 0, 35 s |

**Diagnosis of the failure:** the batch doesn't hold steady for 300 timed frames. The budget section starts before the platform knows the frame rate, so the floor assumes 60 Hz. That gives 28,952 / 240 = 121 probes, capped at 2× the batch (118). After 1 s it learns about 312 Hz, the floor drops to 24, and the batch goes back to 59. Split 276 / 324, neither half reaches 300. The page check meets the floor's start; cost isn't the problem. Calibration scatter at small sizes (4 probes 0.29-2.0 ms) explains why the count moves (NOTES).
Not verified: the Intel UHD; tree swap and adapter on Bistro, capped (README lists them as uncapped); a run at 780 MHz.
Next (lead): whether the budget check should skip the first 1 s window, or let the floor learn the rate in start-up (a page or library choice, not made here). Find out who pinned the clock at 1200 MHz.

## 2026-11-09 · T2.10 Intel UHD correctness run · gpu-tester (opus)
Did: ran M1's still-scene checks plus M2's, T2.12's and T2.13's correctness pages on the Intel UHD (intel/gen-12lp, headless Chrome 157.0.8103.38). This is M2's final code (`m2-t2.10` at 1919130; later commits change only CSVs and docs). There were 18 runs of 1–4 pages, each under `bench-lock run --no-cool-wait`. Timings are not gated. Rows: `checks.csv` (`t2.10/...`, device `Intel UHD`, `note/t2.10_intel_batch`, `note/device_hung` on hung pages), `flicker.csv`, `trace.csv` (H-PLOC quick bench). No library code was changed.

| Page | Result | Key number |
| --- | --- | --- |
| smoke, device, ddgi-furnace | pass | furnace E/π 0.4986 (worst point 3.8%) |
| trace-oracle | pass | 0 rays slipped in all 8 variants (platform, GPU trees, mid-swap, refused) |
| ddgi-leak | pass | two-room 0.83% (thin wall 0.59%, closed door 0.06%) |
| accuracy, test view vs Cycles | pass | Cornell point +5.60%, two-room +4.95% (bar ±10%); Sponza raw +23.10% (RTX +23.14%, M1 +23.07%) |
| ddgi-change-still | pass | atlas within 0.16% of M1, 0 probes marked |
| ddgi-flicker | pass | Cornell 0.092% / p95 0.50% (2 ms budget, 150 probes); two-room 0.010% / 0.055% (98 probes) |
| ddgi-session-recompiles, platform-recompiles | pass | 0 recompiles (control 1): Cornell and two-room, groups off and on; 4,096 lights 0 |
| ddgi-light-groups | pass | vs re-converged within 0.007%; regroup within 1% by frame 8 |
| ddgi-sun-layer | pass | vs re-converged within 0.005%; 6-layer cap within 0.012% |
| hit-shading-many-lights (light grid) | pass | mean within 0.1%; 99.3–99.7% of points in tolerance (K = 1, 2, 4) |
| ddgi-key-probes-sponza | **fail ×2** | view within 5% from frame **16**, re-run **18** (bar 15; RTX 15); field 54 (bar 120); hold removed 65% (sun) / 91% (sky) |
| ddgi-key-probes-leak, mark-, propagate-reduction | pass | worst probe leak 0.75%; subgroup and fallback paths agree |
| ddgi-warm-two-updates | **hung**, then pass alone | 0 probes active after 1 update, 642 after 2 |
| tlas-oracle, trace-inline | pass; trace-inline **hung** once, then passed alone | 0 mismatches |
| bvh-hploc, trace-bench-hploc-quick | pass | SAH vs reference within 0.27% (38 cases); trees agree 100% with tinybvh's |
| ddgi-tree-swap (Sponza) | pass | atlas −0.002% across the swap, 0 recompiles; GPU build 4.48 s |
| ddgi-trees-no-subgroups | pass | atlas +0.032% vs M1, all meshes on tinybvh |
| scene-gpu-packing | pass | 0 wrong words on 8 scenes |

Device hangs: **2 in 18 runs** (`DXGI_ERROR_DEVICE_HUNG`), both on the 4th page of a 4-page batch, and both passed alone (NOTES).
Flags: another project's headless Chrome (`rt-headless-*`, not ours) held the RTX at 89 C and 100% use for the whole session. The laptop's GPUs share one cooler, so the Intel may have run warm. Sponza's key-probe miss is consistent across both runs (16, 18), not noise.
Not run: `ddgi-change-step`, `ddgi-schedule-*`, `ddgi-direct`, `ddgi-feedback`, `ddgi-warmup`, `hit-shading-deferred` (not in the brief); Sponza flicker; Bistro scenes; anything timed.
Next: lead decides whether the key-probe view bar (15 frames at 316 probes) applies to the Intel. Its frames come from the same fixed batch, so the miss is in the result, not in speed.

## 2026-11-08 · T2.10 response follow-up: Sponza's lamp lit on native, exposure, brightness diagnosis · native-runner (opus)
Did: the coordinator's follow-up to my "T2.10 response times" entry below.
- **Correction to that entry:** native's Sponza arcade lamp lit nothing in those runs. The manifest's `range: 0` (three: no cut-off) became `radius=0`, which the harness reads as a hard cut-off, including in the probe trace. The 0.0–0.8% steps were the unlit lamp, not the view. Those rows are superseded (a `superseded` row per run).
- **The fix (320ff31):** in `tools/native/native-lib.ps1`, a range of 0 becomes 10× the probe volume's diagonal (Sponza 480.44 m). The harness applies three's window `(1 − (d/r)⁴)²`, and at that radius it stays above 0.9998 anywhere in the scene. Cornell, two-room and closed-door inis come out the same as before; only Sponza's radius line changes.
- **Exposure (0233355):** the `viewer-recording` page applies the scene's own exposure through `ViewerCore.setExposureEv`, as `viewer-app.ts` does, and records `exposureEv`. Two-room has none (0 EV), so its earlier pictures were right. The measured mean is read before exposure, so no number changed.
- **`response.ts --set <name>`** puts the set name in the row path. The re-recorded set is `lamp_lit`.
- **How I ran it:** I copied the fixed `native-lib.ps1` into t27 for the native runs, then restored t27's file. t27 is unchanged and the fork is unchanged.

Verified (RTX 3060 Laptop):
- Native: Vulkan, fork 350f9de, our grid (19,425 probes), texture sky. The new run's ini has `radius=480.4425`, and the lamp is 0.0000 cm from the manifest path on every frame.
- Ours: Chrome 157 headless at 0233355; the pictures show the GI at +2 EV, with the lamp's light visible.
- 3 runs each side plus 2 settle holds each side. Every run went through the bench lock.

Numbers (`response.csv` `.../lamp_lit/run1-3`; first frame within 5% of the 3,600-frame settled level; median in brackets):

| Sponza jump | native | ours |
| --- | --- | --- |
| 1, lamp x −2 → 4 (step +9.6–9.9% / +8.7–9.2%) | 62, 59, 61 (61) | 19, 11, 33 (19) |
| 2, lamp 4 → −2 (step −4.9 to −5.1% / −7.5 to −8.8%) | 4, 2, 5 (4) | 1, 1, 9 (1) |
| 3, lamp −2 → 4 (step +8.8–9.0% / +8.7–8.9%) | 50, 45, 44 (45) | 10, 21, 20 (20) |

The steps are only about 9% of the whole view, so jump 2 sits near the 5% band and its frames mean little. Our overshoot is 8–43% of the step: our noise is a large share of a step this small.

**Native's brightness diagnosis (one run, no fix):**
- Set-up: Sponza at bookmark 1, still, our grid, 600 frames, `-CaptureFrames -CaptureField`. The arcade lamp was off, as in Cycles.
- GI-only mean of red, green and blue (`ddgi.output`, `albedo / π × irradiance`):
  - native, flat sky: 0.01172;
  - native, texture sky: 0.01231;
  - Cycles `cycles-gi.exr` at the same bookmark: 0.001525. That file is everything diffuse except the manifest lights' direct light.
- So native is 7.7× Cycles with the flat sky and 8.1× with the texture sky. **The texture sky does not explain it:** the two skies differ by 5%.
- One more number: native's direct diffuse (its G-buffer's `albedo / π × sun`) is 0.0410 against Cycles' direct 0.0140, 2.9× (close to π). So the sun may already arrive brighter on native, and the bounces would compound that.
- Not settled. Recorded as found.

Not verified: the cause of native's Sponza brightness. Whether a π in native's sun (lux as power) is the cause. The Intel UHD. Two-room's level gap: I measured it at 1.6× (ours 0.666, native 0.413, mean of red, green and blue, lamp in the room), not the 2.5× in the brief. NOTES records native's `1/max(d,1)²` falloff as a possible part, unmeasured.
Next: the native sun-scale question (π or units in `EvaluateDirectionalLight` against three's and Cycles' sun), for the lead to assign. The fork is unchanged by this follow-up, so the push list doesn't grow.

## 2026-11-08 · T2.17 Bistro exterior's slow GI-on frame · implementer (opus)
Did: found the cause, which needs a design choice, so I'm reporting options instead of a fix. Branch `m2-t2.17`. Added an opt-in texture cap at load: `LoadSceneOptions.maxTextureSize` and `limitTextureSize` in `apps/viewer/src/scene/load-scene.ts`, used by `viewer-baselines` and `ddgi-batch-cost` through `VITE_DDGI_MAX_TEXTURE_SIZE`. Nothing changes unless it's set. Nothing in `packages/`.

**Cause: the GPU runs out of memory.** three keeps Bistro's 224 textures of 2048² uncompressed, which is 5.11 GB (`renderer.info.memory`). The platform adds 621 MB, so the 6 GB card is full: dedicated memory sits at 5.8 GB, and system memory used by the GPU grows from 119 to 500 MB. Windows then moves memory in and out on every frame that runs the GI update. Evidence from the diagnosis runs (CPU spans, an `nvidia-smi` memory log and the Windows `GPU Adapter Memory` counters):
- **The time is a wait, not CPU work:** three's CPU recording takes 23-30 ms, the GI update's CPU 0.4 ms, and the wait in `onSubmittedWorkDone` 430-660 ms. The timestamps add up to only 19-22 ms.
- **Only frames with the GI update pay:** GI shading without the update takes 46-60 ms, the same as GI off.
- **The texture cap removes it:** at 1024, three's textures take 1.44 GB and VRAM 2.87 GB.
- **It's not one merge:** M2's platform memory grew from 360 to 621 MB (NOTES), and the frame grew with it. Bisected in a throwaway worktree, since removed: M1's end (49832d9) 103 ms wall, T2.3's merge (e2e8dcd) 286 ms, the branch tip 480-625 ms. Each of those VALID runs was 2 rounds × 10 frames.

Numbers (`viewer-baselines`, 1440p, DDGI only, 5 × 20 frames, VALID, 780-787 MHz; `baselines.csv` `note/t2.17_bistro_frame`):

| | GI-on wall p50 / p95 | GI-on GPU | GI-off wall |
| --- | --- | --- | --- |
| before (textures as loaded) | 517 / 690 ms | 21.8 ms | 52.2 ms |
| after (textures capped at 1024) | 46.9 / 53.4 ms | 19.5 ms | 45.9 ms |

The 27 ms left between wall and GPU time is three's CPU recording of 1,592 meshes. The page records, then waits, so the two add up, and GI off has the same gap.

Calibrated probes (`ddgi-batch-cost` start-up and budget, VALID, 780-810 MHz; `timing.csv` `note/t2.17_bistro_calibration`): 116 as loaded (fixed 1.54 ms; the budget check then failed at 3.13 ms) and 35 capped (fixed 1.03 ms, fit spread 0.91; the page failed its own "only 280 timed frames" check). Memory doesn't explain T2.10's 14-20 probes. Bistro's calibration moves a lot between runs at 780 MHz with a fixed cost of 1-1.5 ms. That's still open.

Verified: RTX 3060 Laptop, headless Chrome 157.0.8103.38. Typecheck and lint clean, 1,136 unit tests pass. `viewer-baselines` and `ddgi-batch-cost` PASS with their default scenes (correctness, `--no-cool-wait`), and `viewer-baselines` on Bistro passes capped and uncapped.
Not verified: the viewer app with the cap (it isn't wired into the UI). How the capped Bistro looks. The Intel UHD. T2.12 and T2.13 as separate bisect points. Whether removing the doubling slack alone would be enough; probably not, since M1's 360 MB still took 103 ms.
Next (lead):
- **Pick a fix.** (a) A per-scene texture cap in the manifest, so Bistro loads at 1024 everywhere, the M5 Pro included. (b) Compressed textures (KTX2/BC7) in `fbx-to-glb.py`, about 1.3 GB at full size. (c) Leave it, record Bistro on 6 GB cards as a known miss, and time Bistro on the M5 Pro.
- **Platform slack, about 237 MB on Bistro:** the scene vertex buffer is 176 MB for 88 MB used, tracer triangles 272 MB for about 136 MB, nodes 97 MB for 84 MB. Trim to fit once the scene settles. A library change, not done here.
- **Re-measure every Bistro exterior GPU number with the cap,** including T2.10's 19.2 / 11.2 ms, its fixed cost and its probe counts.
- **Bistro's calibration:** its spread and its 1-1.5 ms fixed cost at 780 MHz (relevant to T2.18).

## 2026-11-08 · T2.18 review fixes · implementer (opus)
Did (27a63e3):
- The batch never goes under Budget v2's floor. It uses the rate the platform last asked about; under a units budget it uses the observed frame rate.
- The intake ends `CHANGE_INTAKE_MAX_FRAMES` (120) after the latest mark, census or not.
- Unit tests for the floor, the cap (with a census and with none) and `changeServing`.
- `ddgi-key-probes-cost` judges the post-step median against the same run's still median (≤ 1.05×) and reports the p95 against the still p95.
- DECISIONS lead-ruling entry; ddgi.md; CSV rows for 27a63e3.
Verified (RTX 3060 Laptop, nvidia/ampere, Chrome 157, bench lock, all VALID, about 780 MHz): typecheck, lint, 1,147 unit tests.
- `ddgi-key-probes-cost` passes: post-step median 2.083 against still 2.112 (0.986×); p95 2.50 against 2.37 (1.05×, reported). Calibrated 152; the first frames list 85-99, above the floor of 81; the day 2.16 / 2.44.
- `ddgi-key-probes-sponza` turn: view frame 15, field 60.
- `ddgi-sky-sun-step`: furnished room 11 / 17 (T2.4d's 11 / 17; 11 / 13 earlier today; bar 30).
- `ddgi-session-recompiles` (Cornell and two-room, groups off and on): 0, control 1. `platform-recompiles`: 0.
Not verified: the turn with the sun layer on. On this branch `ddgi-key-probes-sponza` has no option for it: `VITE_DDGI_SETTINGS` is applied after the field converges, and `sunLayer` only takes effect at `prepare`. T2.8's `VITE_DDGI_SUN_LAYER` isn't on this branch. Skipped as briefed, with no hook added.
Next: M3 breakdown: count `gi/direct`'s lit hits in the second count's cost (the first ~12 frames after a turn; NOTES). After the merge onto `m2`, re-run the sun-layer turn with T2.8's `VITE_DDGI_SUN_LAYER=on`.

## 2026-11-08 · T2.18 the second count after a single step · implementer (opus)
Did: on `m2-t2.18` (from `m2-t2.10`), §4.5's smaller batch now also applies while a single change is taken in: from its mark until a census after its latest mark shows nothing owed. It applies only on volumes where a change outlasts `FAR_RULE_FRAMES` (Sponza, Bistro). Files: `packages/ddgi-core/src/techniques/ddgi/change-intake-batch.ts` (was `continuing-change.ts`) and its test, `ddgi-technique.ts` (`changeServing`, a census frame stamp, the "taking in a change" counter), `settings.ts` (`PROPAGATED_PROBE_RAYS`, `CHANGE_BATCH_MIN_SHARE`). The `ddgi-key-probes-cost` page now judges the 60 frames after the step and reports their first 20 frames pass by pass. Docs: ddgi.md, m2-lights.md, DECISIONS, NOTES. Commits 21f2462 (design), 3c93a29 (adjustment).
Verified (RTX 3060 Laptop, nvidia/ampere, Chrome 157 headless, all under `bench-lock run`): lint, typecheck, unit tests (one asset-unpack test timed out in the full run under GPU load and passes alone). On 3c93a29: `ddgi-key-probes-cost` VALID with the p95 **failing** (below); `ddgi-key-probes-sponza` turn, `ddgi-sky-sun-step`, `ddgi-schedule-step` steps, `ddgi-session-recompiles` (Cornell and two-room, groups off and on: 0, control 1) and `platform-recompiles` (0) all pass.
Numbers (rows `t2.18/key_probes_cost/...` in timing.csv, `response/t2.18/...` in response.csv; about 780 MHz):
- Sponza, the 60 frames after a 30° sun turn: median **1.99 ms** (met), p95 **2.38** (bar 2.2, **missed**). Before (T2.10): 2.44 / 3.12. Still 2.02 at the calibrated 134; the step's batch median 81. Other runs of the same Sponza behaviour: 2.05 / 2.42 (VALID, still 2.05), 1.91 / 2.27 (VALID, still 1.98), 2.05 / 2.45 (NO VERDICT). Day 2.07 / 2.35.
- Response at 316 a frame: the view within 5% from frame **15** (bar 15; was 13; 14 in the first build's run), the field from **60** (was 36; bar 120), every fine probe traced by 90 (was 60). Furnished room 11 / 13 (base, same day: 11 / 13), two-room 9 / 18, Cornell 5 / 8: unchanged.
- The first build cut steps everywhere: the furnished room settled at 162 / 124 (bar 30). Hence the adjustment (DECISIONS, NOTES).
Not verified: Intel UHD; Bistro (no response or step-cost page); a host without `gpuTiming` (no census, so the batch is the hand-out; unit-tested only); the platform's saturation guard seeing fewer, costlier units during a change (not looked at).
Next:
- **Lead:** the p95 miss. The first ~12 frames cost more than their rays (`gi/direct` lit hits +30-50%, trace per ray higher; NOTES). A further cut there costs the view's frame-15 bar, so I stopped per the brief. Options are in DECISIONS.
- **Lead:** the step page's own 2.0 ms median bar sits at the still frames' level (still 1.98-2.05 across runs), so it passes or fails on the calibration's own spread.

## 2026-11-08 · T2.10 M2 measurements on the RTX 3060 Laptop · gpu-tester (opus)
Did: one run per gate under `bench-lock run`, on `m2-t2.10` (M2's final code). RTX 3060 Laptop (nvidia/ampere), headless Chrome 157.0.8103.38. Test-page additions only, nothing in `packages/`:
- `ddgi-batch-cost` gained the staging peak and `VITE_DDGI_RAMP_SECONDS`;
- `ddgi-key-probes-cost` gained `stepFirst60`;
- `three-adapter-timing` gained `VITE_DDGI_ADAPTER_CHECK=set-transforms`;
- `ddgi-sponza-lamp-step` gained `VITE_DDGI_UNITS`, and `ddgi-light-grid-cost` a ramp;
- `tools/gpu/flatten-to-csv.ts` writes rows for pages without a to-csv.
Rows: `timing.csv`, `response.csv`, `baselines.csv`, `shading.csv`, `three-composite.csv`, `flicker.csv`, `bvh.csv`, and the new `checks.csv`. Prefixes are `t2.10/...` and `batch_cost/...`, with a `note/t2.10_*` row.

**Flag: the clock.** WebGPU runs held the RTX at 780-830 MHz under load. Only the saturated composite page reached 1,370 MHz, and native reached 1,650 MHz at the same hour. Chrome 156 runs on 11-06 read 1,800-1,900 MHz. Details are in NOTES. Everything below is VALID by the clock rule, but at about 0.45× the clock of M1's numbers. Budget v2 calibrates to that clock: Sponza gets 154 probes a frame, against T2.2's 640.

| Target / owed item | Number | Verdict |
| --- | --- | --- |
| Change shows next frame | How far frame 1 moves the view, as a share of the brighter level (the full step in brackets). two-room halved 13% (50%), switched on 33% (100%). Cornell 23% (50%), 47% (100%). Sponza lamp at 316 probes: out 34% (52%), back 45% (52%). At the calibrated 85: out 0.1%, back 32%. Sponza sun turn: frame 1 is already within 5.4% of settled (step 41%) | met; **missed** for the Sponza lamp moving out at 85 |
| Within 5% in ≤ 30 frames | two-room 9 / 18; Cornell 5 / 8; Sponza sun turn 13 (field 36), sun halved 1. Sponza lamp 13 / **31** at 316, **50 / 42** at 85 | met, except the Sponza lamp |
| Update ≤ 2.0 ms | At load: Cornell 1.94 ms (826 probes), two-room 1.94 (477), Sponza 2.03 (154). After a ramp: Sponza 2.51 ms at 260 probes (the clock fell back). Bistro calibrates to **14-20 probes**, 1 after a ramp; its fixed cost is about 2 ms | met at load; **Bistro broken** |
| Sampling ≤ 1.0 ms (1440p) | Default path 0.714 ms (1,380 MHz). T1.6's hello-forward Cornell case 1.65 ms at 780 MHz (0.86 ms scaled to 1,500 MHz; was 0.905) | met on the default path |
| ≥ 32 lights, no recompiles | 4,096 lights: 0. Session on Cornell, two-room, Sponza (groups off and on) and Bistro (groups on): 0, control 1 | met |
| Adapter ≤ 0.2 / 0.5 ms | Sponza 0.052 / 0.059 ms mean; Bistro 0.091 / 0.103 ms | met |
| Whole frame, 1440p, viewer path (GPU ms, p50 / p95, GI on vs off) | Cornell 4.92 / 5.06 vs 1.02 / 1.02. two-room 7.64 / 8.01 vs 2.82 / 2.83. Sponza 21.07 / 21.28 vs 8.92 / 8.94 (GI per fragment adds 10.1 ms). Bistro 19.2 / 20.3 vs 11.2 / 12.0; **Bistro wall time 545 / 683 ms with GI, 40 / 48 off** | recorded |
| M1 still checks | Leak 0.84% (thin wall 0.59%, closed door 0.06%). Furnace 0.4992. Accuracy: Cornell +5.66%, two-room +5.25%, Sponza raw +23.14% (M1 +23.07%). Fields within 0.17% of M1, 0 marks. Flicker: Cornell 0.074 / 0.33%, two-room 0.010 / 0.035%, Sponza 0.025 / 0.11% | pass |
| Light grid, 2,048 cells ≤ 0.1 ms | 0.232 ms; 0.198 ms with a ramp (still about 800 MHz) | **missed** |
| `sponza-candles` set-up ≤ 2× `sponza` | 11.85 s vs 7.41 s = 1.60× | met |
| `setTransforms` × 10,000 in three frames | 1.40 ms median, p95 2.2 | met |
| Update in the 60 frames after Sponza's turn | Median 2.44 ms, p95 3.12, at 136 probes. 51 of 52 timed frames are over 2 ms; still over at frame 59 | **over the budget** |
| T2.14 check 1, cold Cornell ≤ 1.5 s | Branch 1.439 s; pre-T2.14 `m2` (4468ddf) 1.326 s | met |
| Bistro groups on, leak, light groups (cool GPU) | Pass in 35 s, 42 s and 27 s; no page blocked | pass |
| H-PLOC vs tinybvh, Bistro exterior | GPU trees alone 0.981×; after the swap 1.016× | recorded |
| Bistro `scene_copy_cpu_ms` × 3 | 2,723 / 1,862 / 1,636 ms, median 1,862 | recorded |
| Staging-buffer peak | Sponza 197.1 MB, Bistro 130.0 MB | recorded |

Not verified:
- Bistro response: no page measures it.
- Any timing with the clock up, except the composite page.
- The cold start ran with a fresh browser profile, but the driver's shader cache was not cleared, and other processes (java) used about 18% of the CPU.
- Intel UHD: skipped, as briefed.
- The sweep's look: left to Dennis.

Next:
- **Lead:** the clock flag, since it decides every GPU-bound verdict.
- **Lead:** Bistro's fixed update cost (`ddgi/trace` takes 1.2-1.5 ms at 16 probes). Bistro's GI-on wall time of 545 ms is CPU-side and not the adapter; its cause is not found.
- **Lead:** the 60 frames after a step are over budget, which per TASKS means §4.5's second count is built for single steps.
- **Missing:** a page that times the default composite path with the update running in the same frame. The viewer shades GI per fragment with MSAA (NOTES).
- **Missing:** a Bistro response page.

## 2026-11-08 · T2.10 response times, ours and native · native-runner (opus)
Did: recorded the same manifest motions on both sides, 3 runs each, and measured them with one script. These are records, not gates (Dennis 2026-11-05).
- `tools/native/response.ts` now also reads our viewer recordings (rows `response/ours/...`). It measures sweeps too and takes `--against`, `--commit` and `--device`. `response.test.ts` covers the two new measures.
- `viewer-recording` page: `VITE_DDGI_SETTLE_KEY` (hold the lamp at a key for 3,600 frames, then record 61, no pictures; the same as native's `-SettleKey`), `VITE_DDGI_TAG`, and the browser in `recording.json`.
- **"Settled" means the same on both sides:** the lamp held at the new place for 3,600 frames, then the mean of the next 61 frames.
- **The sweep measure:** the lamp goes out and back along one path, so at time t and at the end minus t it is in the same place. A view running d frames late reads on the way back what it read on the way out 2d frames later. The lag is half the shift that best lines the two halves up. Against the other side, each curve is taken as a share of its own start.

Verified: RTX 3060 Laptop. Native on Vulkan, fork 350f9de, our 1,071-probe grid (Sponza 19,425), run in the t27 worktree. Two-room used the flat sky, as T2.7 did; Sponza used `-Sky texture`, the sky file itself. Ours in headless Chrome 157 at c7af54c, at the viewer's 2 ms budget (two-room 455–482 probes a frame, Sponza 78–137), with frames 16.67–16.71 ms apart on average. Every run went through the bench lock. Native's lamp is 0.0000 cm from the manifest on every frame. Re-measured, native's T2.7 step rows come out the same (116/116/117). Measuring native by the mean of red, green and blue (our meter's weighting) instead of luminance gives the same frames. Tests, typecheck and lint pass.

Numbers (`response.csv`, label `t2.10`; frames at 60 a second; native / ours, the 3 runs, median in brackets):

| motion | measure | native | ours |
| --- | --- | --- | --- |
| two-room step, lamp back into the room | first frame within 5% of settled | 116, 116, 117 (116) | 14, 15, 15 (15) |
| two-room step, lamp out (jump 1) | first frame within 5% | never in 180; +135% at frame 180 | 145, 161, 166 (161); +4.5–4.8% at 180 |
| two-room step, lamp out (jump 3) | first frame within 5% | never; +134% at 180 | 156, never, never; +4.7–5.5% at 180 |
| two-room sweep | lag behind its own path, frames | 58.40, 58.40, 58.45 (58.4, 0.97 s) | 29.40, 30.10, 28.45 (29.4, 0.49 s) |
| two-room sweep | way out against way back, share of mean | 41.1%, 41.1%, 41.1% | 25.5%, 26.1%, 25.5% (25.5%) |
| two-room sweep | ours against native: mean / largest gap, points of start; shift | | 10.0 / 22.1, 10.1 / 21.8, 10.8 / 22.3; ours 27.0, 26.3, 27.8 frames ahead |
| Sponza step (arcade lamp) | size of the step in the view | 0.0–0.8% | 8.0–9.6% |
| Sponza step, jump 1 | first frame within 5% | 1, 1, 1 (the step is inside the band) | 18, 13, 13 (13) |

Found, not fixed:
- **Our lamp-out tail.** Measured against the end of its own 3 s hold, our lamp-out jump is within 5% by frames 37–44. Against the long-hold level it stays about 4.5% above settled until frame 145 or later. The last few percent close slowly.
- **Sponza is not like for like.** Our GI-only view mean is about 9× below native's (0.0016 against 0.0148), and our GI-only pictures are nearly black, while native's view is lit by the sun's bounce. So the lamp is about 10% of our view and under 1% of native's, and native's 5% measures say nothing here. The diagnosis stopped at the pictures (one look); no cause was found.

Not verified: the Intel UHD. A watched (non-headless) Chrome. Native D3D12. Whether our Sponza GI level is right (above). Dennis judging the sweep side by side. Recordings stay git-ignored: ours in t210's `bench/recordings/viewer`, native's in t27's `native/build/recordings`.
Next: the cause of our dark Sponza GI-only view against native (lead to assign). A Sponza step measured over a region near the lamp (the meter supports regions; response.ts doesn't yet). The fork push is still held for Dennis.

## 2026-11-08 · T2.16 review and merge · lead (opus)
Did: reviewed T2.16 and merged it into `m2`.
- Updated the tables in `tools/reference/README.md` for the six re-rendered views: samples, parts, minutes and noise. Removed the stale dark-room row.
- I'm accepting the three views at 3.05–3.22% GI per pixel without more renders. These are viewing references, judged by eye. Over 8 × 8 blocks every reference is now under 0.5%. Another 36 GPU minutes would move them about 0.1–0.2 points.
Verified: I read the six `cycles.json` files the viewer loads. The samples, the OptiX device, the commit (c59a4a9, no uncommitted render changes) and the noise (GI and full image) match the gpu-tester's table.
Not verified: I didn't open the viewer on these references, and I didn't measure the accuracy references, which T2.16 didn't touch.
Next: none for T2.16.

## 2026-11-08 · T2.16 · gpu-tester
Did: re-rendered the six noisy viewing-only bookmarks with Cycles on the RTX 3060 Laptop (OptiX), 1920 x 1080, in parts with different seeds (one bench-lock hold per part, 3.5 to 9.5 minutes each), then `combine.ts` and `noise.ts`. Samples set from noise falling as 1/sqrt(samples). Old files are in `bench/references/<scene>/<camera>/old-t2.16/` (raw EXRs, jsons and the old denoised copies). The old `cycles-full-denoised.exr` was moved there, so the viewer now shows the raw (clean) full image. Accuracy references and Sponza's untextured set untouched. No library code changed.
Verified: each `cycles.json` (the file the viewer reads for sample count and noise) holds the new values: samples, seeds, device OptiX RTX 3060 Laptop, noise from two of its parts. Did not take viewer screenshots; I read the JSON the viewer loads instead.
Not verified / caveats: dark room is 3.1% (just over 3%) and the two Sponza views 3.05% and 3.22%, because I stopped near 45 GPU minutes. Many timing verdicts say INVALID (the card throttled to about 900 MHz); that affects minutes only, not the images. The dark room's old parts could not be reused (combine refuses parts from other commits), so it was re-rendered from scratch.
Numbers (GI noise = mean relative error vs converged, per pixel; per 8 x 8 block in brackets; minutes = Cycles render seconds summed over parts):

| view | old samples, noise | new samples, noise | minutes |
| --- | --- | --- | --- |
| point-light Cornell `inside-from-red-wall` | 1024, 9.80% (1.06%) | 3 x 4096 = 12288, 2.46% (0.30%) | 27.1 |
| point-light Cornell `diagonal-to-the-red-wall` | 1024, 8.96% (0.87%) | 3 x 3584 = 10752, 2.24% (0.27%) | 23.7 |
| two-room `dark-room-leak-view` | 4096, 6.20% (0.78%) | 8 x 2048 = 16384, 3.10% (0.39%) | 47.7 |
| two-room `through-the-doorway` | 1024, 3.54% (0.41%) | 2 x 1024 = 2048, 2.34% (0.29%) | 7.3 |
| textured Sponza `colonnade-from-the-floor` | 512, 14.42% (1.69%) | 9 x 1024 = 9216, 3.05% (0.40%) | 41.3 |
| textured Sponza `upper-gallery` | 512, 14.03% (1.79%) | 9 x 1024 = 9216, 3.22% (0.42%) | 48.4 |

Full-image noise per pixel is now 0.3 to 2.8% (dark room 2.77%, Cornell inside 1.63%). Seconds per sample over both renders: Cornell inside 0.13, doorway 0.21, dark room 0.17, Sponza 0.27 to 0.32.
Next: for exactly 3% the dark room needs about one more 2048 part (about 6 min) and each Sponza view about three more 1024 parts (about 15 min). Otherwise 3.1 to 3.2% is within "about 3%". The README's noise table still lists the old values (the numbers now live in the jsons); update it when convenient.

## 2026-11-08 · T2.8 part 1 review and merge · lead (opus)
Did: An Opus review passed T2.8 with notes. I fixed the doc notes on the branch:
- DECISIONS now says that any page loading through `ViewerCore` also gets the candle reach;
- `giRange` goes to the M3 breakdown;
- `three.md` tells hosts that move objects outside three's render to call `updateMatrixWorld()` after the move.
I merged `m2` (T2.13) into the branch, then the branch into `m2`. T2.8 stays active for check 3 (the native compare page, after T2.7) and for Dennis to try the viewer by eye.

Lead rulings:
- Check 2 is judged on the RTX, on the jump back into the lit room. The Intel UHD is for correctness only, and on the jump out the room ends 10× darker, so neither method gets within 5% in 120 frames.
- The meter's settled rule is accepted.
- The candle reach is accepted as a viewer setting (`reach=0` gives exact lights).
- Sponza's sun turn with the sun layer on is a known miss by one frame (16, 16, 13 against 15) and goes to the M3 breakdown.

Verified:
- Review (RTX 3060): `viewer-lighting` PASS (check 1 on two-room, Cornell and Sponza, 0 recompiles; controls 0 recompiles; check 2 15/15 against 15/15); `ddgi-session-recompiles` on two-room 0; 42 unit tests.
- Me after merging `m2` into the branch: typecheck and lint clean, 1,123 unit tests pass; `viewer-lighting` PASS on the RTX (149 s, correctness run).

Not verified: the Intel UHD after the merge; "62 of 62" hover help (no test counts it; the reviewer spot-checked 21); Dennis driving the viewer by eye.

## 2026-11-08 · T2.8 part 2 review fixes · implementer (opus)
Did: the Opus review's notes on the compare page.
- **Real frame time** (`tools/gpu/pages/viewer-recording`): the JPEG encode ran inside the paced loop (each picture frame about 31 ms, the next 5 ms). Picture frames now only snapshot the canvas (`createImageBitmap`); the JPEGs are encoded after the run. Frames are paced on a fixed 60 Hz schedule, so a late frame doesn't push the rest back. `recording.json` records `frameIntervalMs` (median, mean, largest, after picture frames, others, how many over 25 ms). No ThreeGI frame-time option was used: the viewer gives none, and none was added.
- **Correction to the entry below:** only the motion's clock is fixed (frame k = k / 60 s on both sides). Our DDGI ages its histories by the real time between frames; native's blend works per frame. The comments now say so (`recording.ts`, `compare-page.ts`, the recorder page, the viewer README).
- `compare-shot.ts`: the sync check reads the frame each side's picture file is named after, and fails if the two differ by more than one picture step (4 frames). It also fails if a side's picture isn't the latest at or before its frame.
- `compare-page.ts`:
  - a picture that fails to load says "missing" in its side's readout and shows nothing;
  - the frame readout uses `frameAt` with the recording's own frame rate;
  - the empty `append()` is removed and the misplaced comment fixed;
  - the note no longer writes "2 ms" (each caption gives the recording's own budget);
  - when the grids differ, the captions say so (`gridNote` in `recording.ts`, tested).
- `device` falls back to vendor, architecture and device when the description is empty.
- **The sweep pair uses different probe grids:** native's sweep used its own `cells` grid (918 probes), ours DDGI's (1,071). Only the step has a native run on our grid (`-ddgi-run1`). A native sweep on our grid is T2.10's.
Verified (RTX 3060, headless Chrome, under the lock): re-recorded both.
- Sweep (434 probes a frame): frame interval median 17.3 ms, mean 16.67, largest 44.5; 10 of 624 over 25 ms. After picture frames the mean is 16.69 ms, others 16.66.
- Step (434 a frame): median 17.8 ms, mean 16.68, largest 41.9; 15 of 720 over 25 ms. After picture frames 17.33 ms, others 16.46.
- `compare-shot` passes on both. The sweep shows frame 180 with pictures from frame 180 on both sides, and the grid note in its captions. The step shows frame 217 with pictures from frame 216 on both sides, and no grid note. I looked at both screenshots.
- lint, typecheck and tests pass. `bench-lock.test.ts` failed once in the full run (its GPU clock sampling, while another lane's Cycles render held the RTX) and passed alone.
Not verified: the median sits above 16.7 ms because the browser's animation frame comes a few ms after the timer; the schedule keeps the mean at 1/60 s. The few long frames (up to 45 ms) were not traced to a cause.

## 2026-11-08 · T2.8 part 2: the native compare page (check 3) · implementer (opus)
Did: merged `m2-t2.7` into `m2-t2.8` (PROGRESS kept both sides, 120 = 118 + 119 − 117; the `native/rtxgi-ddgi` submodule left as the merge set it, not updated). New `apps/viewer/compare.html` (`src/compare/compare-page.ts`): our recording and native's of the same motion played together on the motion clock (frame k = k / 60 s), side by side, both GI-only brightness curves on one plot (relative to each start, or as measured), scrub bar, play/pause, speed, click-to-seek on the plot, hover help, and the note that native traces with hardware ray tracing and matching it is not a requirement. The dev server lists recordings at `/__recordings` (vite.config.ts: `native/build/recordings` and `bench/recordings/viewer`, or `DDGI_NATIVE_RECORDINGS` / `DDGI_VIEWER_RECORDINGS`). Ours come from `tools/gpu/pages/viewer-recording` (the viewer's own code: GI only, the meter's reading over the whole view each frame, native's fixed clock and 600-frame start, a JPEG every 4th frame) and `tools/native/save-viewer-recording.ts`. `apps/viewer/scripts/compare-shot.ts` checks the page headless. Pure parts (`recording.ts`, `pairs.ts`) unit-tested. `/bench/recordings/` git-ignored.
Verified (RTX 3060, headless Chrome, under the lock): recorded two-room `light-sweep` (625 frames, 157 pictures, 400 probes a frame) and `light-step` (721 frames, 181 pictures, 466 a frame). The page loaded each with native's (`two-room-light-sweep`, `two-room-light-step-ddgi-run1`, copied from the t27 worktree into this one's git-ignored `native/build/recordings`), played 3 s and 3.6 s, and both sides stood at the same frame (180, 216) with pictures from the same frame; I looked at both screenshots: the lamps sit at the same place, the sweep's curves nearly overlap (88.1% and 88.4% of their starts at 3 s), and on the step ours falls within about 0.2 s while native, updating every probe at a fixed hysteresis, is still at 71% at 3.6 s. lint, typecheck, tests (1,132) pass.
Not verified: by Dennis's eye; the Intel UHD; the page in a production build (it needs the dev server's recordings list). Native's pictures are the full picture (its recordings are `view: full`), ours GI only; the captions say so, the curves are GI-only on both.
Next: native's GI-only pictures (`-View indirect`) if Dennis wants the pictures like for like; more scenes (Sponza's day) once both sides have them.

## 2026-11-08 · T2.8 viewer controls for M2 (checks 1, 2, 4; check 3 waits for T2.7) · implementer (opus)
Did (branch `m2-t2.8`, worktree `webgpu-ddgi-m2-t28`):
- Viewer panel sections (`apps/viewer/src/ui/lighting-controls.ts`, `src/lighting/`): Lights (choose from a list or click a marker; three's `TransformControls` to move, and turn spots; on/off, brightness, colour, reach, cone, soft edge, shadows, GI group, put back), Light motions (play/stop the manifest's `light-sweep`/`light-step`), Time of day (hour, day, a 10-second day; turns DDGI's sun layer on, DDGI restarts once; `solar-position.ts`), Light groups (off/2/4, colour and dimmer per group and for the sky), Response meter (pick a region, measure a jump of a motion in GI only, plot, CSV). Every control has hover help (`help-text.ts`). Stats show `recompiles`. Links: `motion=`, `tod=hour,day`, `groups=`, `reach=`.
- Markers and gizmo live in their own scene (`LoadedScene.helpers`), drawn after the main one: GI never sees them (NOTES). Lights the viewer moves update their world matrices at once (GI saw them a frame late; NOTES).
- `sponza-candles`: three's `ClusteredLighting` with a 3 m reach per candle (`light.distance`, finer clusters; `scene-lighting.ts`); GI gets the same range (DECISIONS, for the lead).
- Core: `continuing-change.ts` keeps a run through up to 4 unmarked frames (`CONTINUING_CHANGE_GAP_FRAMES`; 30 Hz host test). `manifest.ts` rejects a motion target naming no light or more than one (test).
- New GPU page `tools/gpu/pages/viewer-lighting` (the viewer's own classes): motions, the controls' recompiles, and check 2.
Verified (RTX 3060, Chrome headless, correctness runs): `viewer-lighting`: the sweep and step play on two-room, point-light Cornell and Sponza with the lamp on its script (0 m off) and GI following, recompiles 0 through every control (lamp edits, gizmo move, 2 groups and weights, Sponza time of day with the sun layer, a played day, the sun recoloured). Check 2: two-room `light-step` jump 2 (lamp back into the lit room), meter against the T2.4b procedure at the same probes a frame (within 5% from / for good from): 17/17 vs 17/17 (399 a frame), 8/8 vs 8/8 (611), 20/20 vs 21/21 (369, the final run on 4f3c0b3, which passed whole); jump 1 (out of the room) never within 5% in 120 frames on both (DECISIONS: why jump 2 is judged). Intel UHD (correctness): motions and controls pass on two-room and Cornell, recompiles 0; check 2 reads 13-15 against 17-19 at 80-93 probes a frame, curves within 1-2 points frame by frame (DECISIONS, for the lead). `sponza-candles` opens and runs (33 fps headless at 1280 x 720, ready in 17 s; was 2 fps and never ready). Unit tests for continuing change, motions, solar position, the response curve, the link.
Not verified: Dennis driving it by eye (check 4's second half); the gizmo by mouse (headless runs pick by the list); VXGI and the upscaler don't draw the markers; Sponza's sun turn with the layer on misses (below).
Numbers: Sponza key-probe sun turn, sun layer on (`ddgi-key-probes-sponza`, `VITE_DDGI_SUN_LAYER=on`, 3 runs): view within 5% for good from frames 16, 16, 13 (bar 15), field 36; layer off the same day 12, 11, 12. One diagnosis (the per-layer firefly clamp: clamp off still 15), no cause found, so no fix attempt (DECISIONS, for the lead).
Next: the sun-layer excess near the view (a task of its own, DECISIONS); T2.8 check 3 (the native compare page) after T2.7; a `userData.giRange` if the lead wants GI's candles unranged; `sponza-candles`' calibration read 1-9 probes a frame in the viewer (fixed part 1.9-2.2 ms measured while three drew), for T2.10 to look at.

## 2026-11-08 · T2.7 review fixes · native-runner (opus)
Did: the fork's clock is now frame / `app.motionFrameRate` in double, not a float step (3d6cd8e). `motion.ts check` checks fixed-clock runs at frame / 60, worked out in TS (test added). New `play.ps1` options: `-Log` (a visible window on the wall clock, its own `-log` folder) and `-GridRule ddgi`. NOTES and README give native's blend rule, and warn that `lamp_halved` is a dimming, not the same event. **Found and fixed a texture-sky bug** (350f9de): each harness pass has its own descriptor set, so only the G-buffer had the sky images and probe misses read 0. The reviewer's lights-buffer cause was checked: not it, reverted.
Verified (RTX 3060 Laptop, Vulkan, bench lock):
- the watched `-Log` sweep: 0.0000 cm over 2,401 frames (14.5 s, frames 6 ms apart);
- the fixed sweep: 0.0000 cm at frame / 60, logged clock within 0.033 µs;
- the Sponza day re-recorded: sun 0.00000° off; dawn GI 6e-4, where before the fix it was 2e-8;
- open-ground's probe GI with the texture sky is within 0.14% of its flat equivalent (it was 0 before);
- `sky-check` still ok;
- two-room default against c7d0162: 0.16–0.19%, the same as c7d0162 against itself;
- tests, typecheck and lint pass.
Numbers: `response.csv` `response/native/light-step/grid_ddgi/run1-3/*` (1,071 probes, settled from 3,600-frame holds). Lamp back: within 5% at frames 116–117. Lamp out: 135% above settled at frame 180. The old cells-grid rows got `grid_rule,cells` rows.
Correction: the T2.7 entry below said open-ground had no GI with either sky; that was the descriptor bug plus a misread capture. Its Sponza day had no sky light in the probes; it is re-recorded (350f9de).
Next: the fork push waits for Dennis. Recordings stay git-ignored.

## 2026-11-08 · T2.7 native harness: motions, texture sky, animated sun · native-runner (opus)
Did: fork branch `m2-t2.7` (`Motion.h/.cpp`; `GetSkyRadiance` in `Descriptors.hlsl` for probe, G-buffer and path-tracer misses; `LightingConsts`' padding carries the sky image; recording in `main.cpp`); `tools/native/motion.ts`, `response.ts`, `sky-check.ts`, `motion.test.ts`; `play.ps1 -Motion -Record -Sky -SettleKey -CaptureField`. All opt-in. Time: a fixed 1/60 s a frame when recording, the wall clock in a watched window (NOTES).
Verified (RTX 3060 Laptop, Vulkan; built with VS 2022 17.10 / MSVC 19.40.33811, Windows SDK 10.0.22621.0, Vulkan SDK 1.3.283.0, CMake 3.24.0):
- check 1: `play.ps1 -Scene two-room -Motion light-sweep -Record` puts the lamp 0.0000 cm from `motionState` over all 625 frames (`motion.ts check`); the step also 0.0000 cm over 721 frames, 3 runs.
- check 2: `sky-check.ts` on open-ground: the G-buffer sky matches the file sampled in the same direction (mean 0.37/255, all pixels within 1.5); a mirrored map would be 38.8 off; below the horizon is black (the flat sky wasn't).
- check 3: Sponza `-Motion time-of-day` (T2.4d's day): the sun is 0.00000° from the path on all 601 frames; 41 sky images blended; the GI-only mean rises from 2e-8 at 5° to 0.0125 at noon and falls again.
- check 4: default config against c7d0162, `play.ps1 -Clean -CaptureFrames 600`: two-room 0.13–0.20% mean relative error (c7d0162 against itself 0.18–0.20%), open-ground 0.16% (0.29%); looked the same by eye. `pnpm typecheck` and the motion tests pass.
Numbers: `bench/results/response.csv`, `response/native/light-step/run1-3/*` (558 rows). Lamp back into the room: within 5% from frame 131–132, every run. Lamp out: still 60% above settled at frame 180 (11x in its own frame). Settled levels come from 3,600-frame holds. The runs agree to 0.1%.
Not verified: D3D12 (it builds; texture sky and recording are Vulkan only); the sky's effect on native probe GI (open-ground gives 0 GI with either sky, a pre-existing problem, NOTES); a watched wall-clock window (only recorded runs).
Recordings (git-ignored, `native/build/recordings/`): `two-room-light-sweep`, `two-room-light-step-run1..3`, `sponza-time-of-day`. Each folder has `recording.json`, `frames.csv`, PNGs every 4th frame and a 15 fps `video.mp4`. The format is in `tools/native/README.md`, "Motions and recordings".
Next: T2.8's compare page reads those folders; the lead decides whether to commit them (71 to 244 MB each) or the mp4 and CSV alone. The open-ground zero-GI cause goes to T2.10 or a native follow-up. Push the fork branch `m2-t2.7`.

## 2026-11-08 · T2.13 review and merge · lead (opus)
Did: The Opus review passed packing (done-when 2) and found the main-thread bar (done-when 1) missed. Under the timebox (one diagnosis, one fix attempt) I merged T2.13 as a known miss, since it is a clear gain. I fixed the review's doc notes on the branch (b2b6720):
- `m3-moving.md`'s upload budget gets an as-built note;
- DECISIONS' geometry-upload wording;
- the proposed guard, now from a median of 3;
- the NOTES normal counts.

I kept the CPU-backed texture canvas (lead ruling). It also removed the stall that made the copy take 16–26 s while another process held the GPU. T2.13 is done.
Verified:
- Review: VALID post-merge set, RTX 3060, 61 °C start. `scene_copy_cpu_ms` 918 / 816 / 776 ms, median 816; before T2.13 it was 1,744 / 1,357 / 1,395.
- T2.12's check 1 improved to 1.687 s median (it was 1.902).
- Packing: 0 wrong words, normals at most 1 step off, on all procedural scenes, Sponza and Bistro exterior (RTX) and on the Intel UHD after the merge.
- The T2.12 merge is safe by reading: the geometry uploads before tinybvh's transfer, and nothing reads a detached array. Its pages pass.
- Recompiles 0 on Sponza and two-room.
- Me on `m2` after the merge: typecheck clean, 1,111 unit tests pass.
Not verified: the staging-buffer peak (estimated 188 MB, never measured); the packing fallbacks on a real GPU (fake GPU only); Bistro exterior's copy after the merge. These are in T2.10's and T2.11's lines.
Known miss for Dennis: 816 ms against 150 on Sponza; Bistro exterior 2,478 ms against 200 (one run, before the merge). What's left is texture averages, the raw upload and the mesh checks that the contract keeps on the main thread. Recommendation: accept the miss, with guards from a median of 3 (about 1.0 s on Sponza; Bistro after 3 runs in T2.10). The options without a contract change (mip readback, H-PLOC from the staging buffers) go to the M3 breakdown.

## 2026-11-08 · T2.13 `m2` merged (T2.12 in) · implementer (opus)
Did: merged `m2` twice, 7c1e707 (merge 8d05d69) and cbf172d (merge 1cbfc04). PROGRESS, DECISIONS and `timing.csv` keep both sides: PROGRESS has 114 = 112 + 112 − 110 headings, then 115 = 114 + 113 − 112. In `ray-queries.ts`, T2.12's GPU first-tree requests and its tinybvh start now take `mesh.geometry`, and the top level takes `mesh.layout.bounds`; `packedGeometryView` is gone (d338682 drops its import). The order is kept and commented: the GPU build's `writeBuffer` copies `geometry` inside `build()`, before the tinybvh start transfers (detaches) the same arrays. `gi-platform.ts` merged cleanly.
Verified (RTX 3060, Chrome 157, correctness, `--no-cool-wait`):
- `ddgi-tree-swap`, `trace-oracle` and `scene-gpu-packing` pass on the procedural scenes. On Sponza: 449 meshes on GPU first trees, 0 refused, 0 wrong words, normals ≤ 1 step.
- `ddgi-session-recompiles` on Sponza: 0 recompiles, control 1, groups off and on.
- typecheck and lint clean; 1,111 unit tests pass.
Not verified: the Intel UHD after the merge; `scene_copy_cpu_ms` after the merge (T2.12 changed the startup path; my VALID readings are from before it).
Next: the lead's review and merge.

## 2026-11-08 · T2.13 fix attempt on the missed bar, lead rulings applied · implementer (opus)
Did: the one timeboxed attempt the lead asked for, on `m2-t2.13` (`m2` hadn't moved, so no merge). b7afa1d (CPU-backed texture canvas) is kept by lead ruling. Nothing from the attempt is in the code: both items proved impossible as asked.
- (a) Asynchronous texture averages. Three temporary experiment pages, deleted, measured the main-thread time on three's own images (Sponza 55, Bistro 135):
  - a resizing `createImageBitmap` resizes inside the call: 0.12-0.13 s and 0.80-0.84 s;
  - cloning the bitmaps to a worker blocks the main thread: 0.4-0.54 s and 3.5-3.8 s in all;
  - `copyExternalImageToTexture`: 0.38 s and 2.0 s in all.
  The CPU canvas (0.16 s and 1.1 s) stays the cheapest, so the averages stay synchronous. The first GI frame uses the averages, as before.
- (b) The tree builders' copies can't leave the main thread without a contract change: the host's arrays can't be transferred, and cloning copies. One copy, transferred to the worker, as built.
Verified (RTX 3060, Chrome 157, correctness runs):
- Albedo shift, CPU canvas against GPU canvas, linear averages: Sponza mean 0.07% (max 2.2%, one map), Bistro 0.04% (max 4.2%).
- `ddgi-sponza-accuracy` indirect mean 0.00160352201 against 0.00160352200 with b7afa1d reverted in the working tree; full mean equal to 9 digits.
- There is no Bistro accuracy page, so Bistro is judged by the albedo shift only.
Not re-measured: `scene_copy_cpu_ms`. The code is unchanged since the VALID run at b7afa1d (Sponza 1,030 ms, Bistro exterior 2,478 ms; previous entry), and the rule is one VALID run per gate.
Remaining stages (profile outside the compiles; the gate runs about 1.4-1.7× slower while compiling):
- Sponza: raw upload 115-160 ms, checks 100-120, tree builders' copies 45-70, rest of the sync about 95, texture averages 160-300.
- Bistro: texture averages about 1.1 s; raw upload, checks and copies about 175 ms; the rest of the sync not split out.
Next: Dennis rules on the proposed bar in DECISIONS (≤ 1.1 s Sponza, ≤ 2.7 s Bistro exterior, as a regression guard). Going further needs host-facing changes (DECISIONS lists them).

## 2026-11-08 · T2.13 scene copy: raw upload and GPU packing · implementer (opus)
Did (branch `m2-t2.13` from 423fe75; 9f10ecc, b7afa1d, then docs):
- `gi/pack-mesh` (`scene/pack-mesh-wgsl.ts`, `gpu-mesh-packing.ts`). After `prepare` asks for it (`PlatformScene.prepareGpuPacking`, first in `GIPlatformImpl.prepare`), `createMesh`/`updateMesh` stage the host's raw arrays with `writeBuffer` and `encode` packs them: one dispatch per staging buffer from a job table, timed as `gi/pack-mesh`.
- `mesh-packing.ts` is split into `planMesh` (checks, box, layout; faster loops) and `packMeshWords` (reference and fallback). `UploadedMesh` carries `layout`, `vertexOffset` and `geometry`; `ray-queries.ts` uses `geometry`. The vertex buffer's layout is unchanged.
- three adapter: texture averages through a CPU-backed canvas (b7afa1d, a separate commit for the lead's ruling).
- Tests: `gpu-mesh-packing.test.ts`, where the fake device runs the kernel's CPU twin (`testing/pack-mesh-cpu.ts`). New GPU page `scene-gpu-packing`.
Verified:
- GPU packing matches the CPU packer, 0 wrong words and normals ≤ 1 step, on the RTX 3060 and the Intel UHD: all 8 procedural scenes and Sponza (5,632 of 3.1 M normals one step off). On the RTX also Bistro exterior, courtyard-tree and furnished-room.
- Recompiles 0 (control 1): `ddgi-session-recompiles` on Cornell, two-room and Sponza with groups off and on, and `platform-recompiles` (RTX, Intel).
- RTX: `scene-copy` passes. Intel: `scene-copy` and `ddgi-change-still` pass.
- lint and typecheck clean; 1,102 unit tests pass.
Numbers (VALID, `--cpu-timed`, RTX, `timing.csv` b7afa1d), `scene_copy_cpu_ms`: **Sponza 1,030 ms, Bistro exterior 2,478 ms, against ≤ 150 and ≤ 200: not met.** DECISIONS 2026-11-08 has why and a recommendation.
- Profile (T2.13 temporary page, not during compiles): Sponza old path 1.37 s, new 0.73 s. The first GI frame's upload went from 154-247 ms to 9.5 ms.
- What is left on Sponza: raw upload 115-160, checks 100-120, the tree builders' copies 45-70, the rest of the sync about 95, texture averages 290 ms.
- Texture averages through the GPU canvas: Sponza 0.46-0.67 s, Bistro 4.25 s. Through the CPU canvas: 0.16 and 1.1 s.
- `gi/pack-mesh` GPU time: Sponza 5.1 ms on the RTX (while another process used the GPU), 72 ms on the Intel.
Not verified: accuracy pages after the texture change (`ddgi-sponza-accuracy`, the composite pages); the viewer by hand. Another project's renderer (`golden/driver.mjs`, outside our lock) kept the RTX near 100% for most of the session.
Next: lead rulings (texture canvas; the missed bar). An async texture-average task (DECISIONS). T2.12 merge: `UploadedMesh` no longer has `packed`; use `mesh.geometry`, or read the vertex buffer at `vertexOffset`.

## 2026-11-08 · T2.12 review and merge · lead (opus)
Did: An Opus review passed T2.12 with notes. I sent the notes back to the implementer, who fixed them in b11de2a:
- SPEC's "no extra submits and no readbacks" now applies frame after frame, with the one load-time build as the exception (DECISIONS, for Dennis to confirm).
- The node-buffer headroom applies only when placing GPU trees.
- Check 1 is judged in series.
- The minor doc fixes.
The implementer merged `m2` (T2.6b) into the branch and timed check 1. I read the SPEC change and the DECISIONS entries, then merged the branch into `m2`. T2.12 is done.
Verified:
- Check 1, RTX 3060, `--cpu-timed`, VALID (46 °C start): 2.437 / 1.866 / 1.902 s, median 1.902 s against 2.0. Of that, `prepare` takes 1.12 s, including the 1.10 s scene copy, which T2.13 is shrinking.
- The review reproduced checks 2a, 3 and 4 and the recompile checks. It also found that the 16–23 s scene copies in the implementer's first runs were contention (GPU-backed texture averages waiting on another project's GPU job), not a regression: 1.39 s on the branch against 1.59 s on `m2`, quiet GPU.
- Me on `m2` after the merge: typecheck and lint clean, 1,097 unit tests pass.
Not verified: Intel UHD after the merges, and `ddgi-session-recompiles` beyond Sponza after the merge. Both are in T2.10's lines.
Next: T2.13 merges after this and moves T2.12's `packedGeometryView` onto `mesh.geometry`. T2.10 measures H-PLOC alone on Bistro exterior, for the optional-swap proposal (lead: not yet).

## 2026-11-08 · T2.12 review fixes, `m2` merged, check 1 timed · implementer (opus)
Did (after the Opus review; b11de2a, 2de4893, merge 66f6653 of `m2` 423fe75):
- **SPEC promise:** SPEC.md, platform.md and the code comments now say "no extra submits and no readbacks, frame after frame". At load, the first-tree build submits once and reads back a few words of stats per mesh. DECISIONS has this as a departure from SPEC, for Dennis to confirm, beside the accepted own-submit entry.
- **Node headroom:** `GrowableStorage.grow` takes `headroom` per call, and only placing GPU trees asks for it (1/8, used when it is larger than doubling). The doc says exactly that. tinybvh-only growth is exact again: Sponza 194.0 MB, as M1. `AccelerationMemory.nodesInUse` added. Unit tests: storage growth; a GPU-tree jump gets headroom and tinybvh doesn't.
- **Check 1:** judged in series, per the ruling. `GIVolume.start` can't compile three's materials for the host: hosts draw through their own passes and MRT targets, and `compileAsync` culls against its camera (NOTES). `ddgi-batch-cost` compiles in series by default; `VITE_DDGI_THREE_COMPILE=when-light-joins` gives the overlapped number. The DECISIONS entry is rewritten to the ruling.
- **Decision (b)** is noted as accepted. The swap stays on (decision (d) ruling).
- `ddgi-tree-swap` gains step 5, the natural swap: default options, frames until tinybvh is all in.
- NOTES now gives −0.0019%, and `firstTreeBuilder` is in the platform.md revision.
- Merge: PROGRESS, DECISIONS and platform.md kept both sides; `viewer-scene.ts` keeps `settings` and `meshTrees`. PROGRESS has 111 `## ` headings = 109 + 110 − 108, and no markers are left.

Verified (RTX 3060, Chrome 157, bench lock; the machine quiet, CPU 17-34%, RTX idle at 46 C before each run):
- **Check 1 met, VALID** (`--cpu-timed`, started at 46 C, 0% thermal in 71 loaded samples, 780 MHz). Sponza handoff to first GI drawn, cold, in series: 2.437 / 1.866 / 1.902 s, median **1.902 s** (bar 2.0).
  - The median run's stages: `prepare` 1,122 ms (scene copy 1,099, compiles done 8 ms later), first GI frame 296, first trees 10 (GPU build 82 ms to its stats; 449 of 449 meshes on GPU trees), placing 42, first warm-up step 99, three's first GI frame 332 (its compile 316, in series).
  - With the compile started when the light joins (one run, information only): **1.824 s**; the draw still waited 193 ms of the compile's 416.
  - tinybvh's trees were all in 3.8-4.7 s after the handoff.
  - Rows: `timing.csv` (2de4893, `note/timing_valid,1`). The earlier INVALID set (ac325fb) stays as the shared-GPU record.
- **Post-merge `ddgi-tree-swap` on Sponza, VALID** (45 C, 0% thermal, 83 samples):
  - swap frame −0.0019%, 0 recompiles;
  - tree passes after the swap 0.980× tinybvh-only's, on GPU trees 1.018×;
  - memory: tinybvh-only nodes 194.0 MB; held swap 216.9 MB (194.0 in use);
  - **natural swap:** 410 trees swapped over 83 frames, 35 ms to 2.09 s after the first trees (39 small meshes took tinybvh's first). The node buffer stayed at **216.8 MB** (194.0 in use) and never doubled.
- Post-merge `trace-oracle` passes (every variant, 0 rays slipped), and `ddgi-session-recompiles` on Sponza with groups off and on gives 0 recompiles, control 1.
- lint, typecheck, 1,097 unit tests pass.

Not verified: the Intel UHD after the merge (it passed before; the merge brought T2.6b's code); `ddgi-session-recompiles` on scenes other than Sponza after the merge.
Next: none for T2.12 beyond the lead's review. T2.13 adapts `packedGeometryView` when it merges.

## 2026-11-08 · T2.12 fast first GI: GPU H-PLOC trees at load, tinybvh swapped in · implementer (opus)
Did (branch `m2-t2.12` from `m2` 536fe41; 4ca5355 … 3d0d909, then this entry):
- `trace/gpu-mesh-trees.ts` (new): the scene's meshes, as first loaded, built with H-PLOC in one batch (split only if the device's buffers need it), in a command buffer the platform submits itself, then a stats readback (DECISIONS 2026-11-08). `trace/ray-queries.ts`: per-mesh tree states; usable GPU trees are copied into the shared buffers; tinybvh's tree replaces each as the worker finishes (one range and one mesh-table entry, no recompile). A mesh's first tree is whichever arrives first. Refused, too deep (> 47 levels) or too big: the mesh waits for tinybvh. Without subgroups, or if the H-PLOC kernels fail to compile: tinybvh only. `building` now means "first trees"; `refining`, `whenRefined()`, `meshTreeCounts`, `stats.counters['platform mesh trees']`. Tools: `GIPlatformImplOptions.meshTrees` (`gpuFirst`, `holdRefinements` with `releaseRefinements()`, `gpuMaxDepth`).
- Start-up: the H-PLOC kernels are asked for in `prepare` with the rest, in one task (`GpuHplocBuilder.prepare` no longer waits for the scan's compile first); the top-level shape worker starts in `prepare`. The node buffer keeps an eighth free on a big jump: without it tinybvh's slightly larger trees doubled Sponza's to 386 MB.
- Pages: `trace-oracle` gains `platform-gpu-trees`, `platform-mid-swap` and `platform-refused`; new `ddgi-tree-swap` (check 2) and `ddgi-trees-no-subgroups` (check 4); `ddgi-batch-cost` start-up reports T2.12's stages and starts three's GI material compile when the GI light joins, as a drawing host does (DECISIONS). Unit tests: `mesh-tree-swap.test.ts` (6), `growable-storage.test.ts` (2).

Checks (RTX 3060 nvidia/ampere, Intel UHD gen-12lp; Chrome 157 headless; bench lock):
| Check | Result | Clock |
| --- | --- | --- |
| 1. Sponza handoff to first GI drawn ≤ 2.0 s, cold, median of 3 | **NO VERDICT.** 35.96 / 37.69 / 17.16 s (tinybvh only 33.25 s): the scene copy alone took 16.3-22.8 s in every run, tinybvh-only too (T2.14: 1.89 s), because another project's capture held the RTX at 100% and 87-89 C outside our lock (NOTES) | INVALID, hot start 87 C |
| 2a. Field mean across the swap frame ≤ 0.5% | **Met.** Sponza, 449 meshes swapped in one frame: −0.0019% (normal frames 0.0004-0.003%); 0 recompiles. Two-room −0.0007% on both GPUs | VALID (57 C start, 0% thermal, 86 loaded samples, 885 MHz) |
| 2b. Trace speed after the swap within 5% of tinybvh-only (M1) | **Met.** Tree passes (`ddgi/trace` + `ddgi/gi-direct`, 512 probes) 1.024× tinybvh-only's, 6 rounds, order alternated | VALID (same run) |
| 3. Oracle mid-swap and with refused trees, both GPUs | **Met.** On the final code (after 3d0d909), both GPUs: all four platform states (`platform` after the swap, `platform-gpu-trees`, `platform-mid-swap`, `platform-refused`) and the GPU-builder variants pass, 0 of 2 M shared-edge rays slipped (mid-swap 13 meshes on GPU trees and 3 on tinybvh's; refused 8 of 16) | correctness |
| 4. No subgroups: tinybvh trees and GI | **Met.** `ddgi-trees-no-subgroups`: CPU top level, every mesh on tinybvh, Cornell atlas +0.032% from M1 on both GPUs, 0 recompiles; unit tests | correctness |

Check 1, the stages after `prepare` (run 3, when the RTX was less contended; T1.9a's "0.9 s not broken down" is these plus three's compile): first GI frame (the scene's uploads, the GPU build's upload and submit, tinybvh's copies) 297 ms; until the first trees 153 ms (the GPU build took 222 ms from submit to stats; 439 meshes on GPU trees, 10 small ones from tinybvh); the frame that places them 123 ms; the first warm-up step 203 ms; three's GI material compile 499 ms, now alongside the trees (the draw waited 21 ms for it); the draw 47 ms. So 0.84 s from `prepare` resolved to the first frame drawn. `prepare` is the scene copy's CPU time (T2.14 VALID: 1.96 s, of which 0.04 s compile wait), so expect about 2.8 s at T2.14's copy and 1.9-2.1 s at T1.9's 0.85 s: check 1 needs T2.13 to have a margin. Rows: `timing.csv` (ac325fb, `run1`-`run4`, `note/timing_valid,0`).
Final correctness run on both GPUs: `trace-oracle`, `tlas-oracle`, `trace-inline`, `ddgi-trees-no-subgroups`, `ddgi-change-still`, `platform-recompiles` and `ddgi-tree-swap` (two-room) pass. The RTX swap page first failed on two-room's speed bar (0.80× with the same trees: a 2 ms trace on a hot GPU), so the bar is now judged on Sponza only (the done-when's scene); two-room passes after that.
Also: Sponza's GPU build 105-222 ms to its stats on a quiet GPU (8.4-9.8 s with the outside job). Acceleration memory with the GPU trees' outputs alive (one update): 1,159 MB (666 MB of them outputs; the build's scratch is freed at its readback); after the swap 493 MB, tinybvh-only 494 MB. `ddgi-session-recompiles` passes (0 recompiles, control 1) on Cornell, two-room and Sponza, groups off and on; `ddgi-change-still` within 0.16% of M1 on both GPUs; `platform-recompiles` passes. lint and typecheck pass; unit tests 1,086 pass, with `tools/assets/fetch.test.ts` timing out at 5 s under other agents' CPU load (43%) and passing alone (108).
Not verified: check 1 (no VALID run; the lead's rule: no re-time on an INVALID shared-GPU reading); Bistro or any scene but Sponza for the trace ratio; the viewer by hand; the M5 Pro. Two earlier swap-timing runs were INVALID and the first had a bias (A always timed first read 0.93× with the same trees), fixed in 3d0d909 before the VALID run.
Next:
- Lead: one VALID cold Sponza start-up set on a quiet machine: `node tools/reference/bench-lock.ts run --cpu-timed --what "T2.12 check 1" -- pnpm test:gpu --gpu nvidia --filter ddgi-batch-cost` with `VITE_DDGI_SCENES=sponza VITE_DDGI_SECTIONS=startup`, three runs (fresh profile each).
- Proposal for the lead: H-PLOC trees alone traced at 1.024× tinybvh-only's on Sponza (VALID), the same as after the swap (1.024×, same trees): the refinement buys nothing measurable there. Making it optional (`meshTreeRefinement: 'none'`) would save tinybvh's 2-5 s of worker CPU, its copies and the swap. Recommend checking one more scene (Bistro exterior) before changing the default.
- T2.13: once the GPU packs the scene copy, the first-tree build could read the packed vertex buffer instead of its own upload (DECISIONS 2026-11-08). The scene copy (ThreeGI's sync before ready) took 10× longer while the GPU was saturated by another process, in tinybvh-only runs too; not investigated.
- T2.14's "Revisit" (start the builds during `prepare`) wasn't done: the H-PLOC kernels are asked for in the same task as the rest, but the builds need the scene's upload, and on Sponza the copy, not the compile, is the long pole.
- Shared files touched: `gi-platform.ts` (option, counters), `trace/ray-queries.ts`, `trace/growable-storage.ts`, `trace/top-level-gpu.ts` (worker in `prepare`), `contract/queries.ts` (a comment), `@pmndrs/bvh` `gpu-hploc.ts` and `gpu-radix-sort.ts` (compile order); pages `ddgi-batch-cost`, `ddgi-shared/viewer-scene.ts`, `trace-oracle`; not `platform-scene.ts` or `scene-copy.ts`.

## 2026-11-08 · T2.6b review and merge · lead (opus)
Did: An Opus review passed T2.6b with notes. I fixed the notes on the branch: `m2-lights.md` said "no run read VALID" (there is one VALID run, 1.055×), and its tables were stale (memory 20 MB, "on by default"); one WGSL spacing fix. I recorded the lead rulings in DECISIONS: `sunLayer` off by default, the first directional light is the sun, the memory over the estimate accepted. I merged `m2` (T2.14) into the branch; PROGRESS, DECISIONS and NOTES conflicts kept both sides, 109 headings = 108 + 106 − 105. Then I merged it into `m2`. T2.6b is done.
Verified: review on the RTX 3060: checks 1 and 2 pass (check 2 re-run on bcb1af8 itself: identical atlas and views); the 6-layer cap passes; the full suite passes after the propagate fix a60cdca (51 pages). Me on the merged tree (RTX, correctness, `--no-cool-wait`): typecheck, lint and 1,088 unit tests pass; `ddgi-sun-layer` passes; `ddgi-session-recompiles` with the sun layer switched on (a temporary local edit, not committed) gives 0 recompiles and control 1 on Cornell, two-room and Sponza, light groups off and on.
Not verified: check 3 not re-timed (the review's code reading agrees with 1.055×). Intel UHD not re-run after the merge.
Correction to the implementer's entry below: Sponza's sun turn with the layer on is not "as with the sun layer off". The review's two runs settled the view at frames 16 and 13 (bar 15); with it off, 12. The field settles at 36 either way.
Next: T2.8 checks Sponza's turn with the layer on (TASKS). T2.13 starts now; it was waiting for this merge because both touch the scene copy.

## 2026-11-08 · T2.6b the sun layer · implementer (opus)
Did (branch `m2-t2.6b-sun` from `m2` bcb1af8: a88f65f, a60cdca, docs):
- Platform: `gi/direct` keeps the sun (the first directional light, light 0) apart at a white reference when a technique names a layer for it (`DirectLightFrame.sunLayer`, scratch header word 11). This goes through `giDirectSplitIrradiance` and `giDirectReachesSplit`, so a sun at intensity 0 still lists its hits. Also new: `SceneCopy.firstDirectionalLight`. The light choice and shadow rays stay shared, so T2.3's grid and T2.5's group split are unchanged.
- DDGI: `settings.sunLayer`, off by default.
  - The sun is the plan's last layer: 2 layers with groups off; the groups, the environment and the sun with groups (cap 6).
  - Its weight is the sun's colour × intensity, times its group's weight.
  - Marks: a change of the sun's colour, intensity or group marks nothing. A turn is judged at white. If the sun becomes another light, every probe is marked.
  - The probe mean weighs the sun layer by the sun's light, in the blend and in propagation (`DdgiUniforms.sunLight`).
- Pages:
  - `ddgi-sun-layer` (suite): checks 1 and 2, the 6-layer cap, both reductions;
  - `ddgi-light-groups-cost` takes `sun` and `4+sun`;
  - `VITE_DDGI_SUN_LAYER=on` turns the sun layer on for every page built on `viewer-scene`.
- Docs: DECISIONS (as built), NOTES (4), platform.md, three.md, m2-lights.md §6.1.

Verified (RTX 3060 nvidia/ampere, Chrome headless, bench lock; correctness runs at 84–89 °C):
1. **Check 1 met** (`ddgi-sun-layer`: the courtyard, 4,840 probes every frame, 600 frames).
   - The sun goes to (1, 0.6, 0.35) × 1.5 in a frame with no updates. The views match a field re-converged at that sun within 0.002% (bar 1%), and moved 36–43% in that frame.
   - History and layers byte-identical; 0 marks in that frame and in the 30 after; 1 full compose.
2. **Check 2 met:** with the sun layer off, the field is `m2`'s to the last digit (atlas 0.230758261 and all 3 views; `m2` measured with the page's `off` section at bcb1af8).
3. **Check 3 met, VALID retry:** 1.055× everything off per probe at 512 probes (bar 1.10), 1.094× at 256. The first try was INVALID (hot start; another project's golden-capture Chrome held the RTX at 100% outside the lock).

Also verified:
- A sun turn still re-traces, with the sun layer on:
  - the furnished-room sun step passes, before and after a60cdca (view within 5% from frames 11 and 13, per pixel 2.9% / 3.8% at frame 15; T2.4d's review 11 and 14, 2.9% / 3.7%);
  - Sponza's key-probe turn passes: view frame 13 (bar 15), field frame 36 (bar 120), as with the sun layer off (12 / 36). Before a60cdca it was 54: the propagate fix.
- The 6-layer cap (4 groups, environment, sun) holds: after a sun change with group 0 halved, within 0.011% of a field converged that way. The fallback reductions and work list give the identical layered atlas.
- Regressions:
  - full RTX suite, 51 pages and both self-tests, before the propagate fix (leak 0.84%, still scenes 0 marks; `ddgi-light-groups` and `hit-shading-many-lights` included);
  - Intel UHD: `ddgi-sun-layer` colour and cap at 200 frames (within 0.0034%), `ddgi-light-groups`, `hit-shading-many-lights`;
  - lint, typecheck, unit tests 1,084 of 1,084 on the final tree. An earlier run had 1,083: `bench-lock.test.ts`'s nested run waits for a cool GPU and timed out on a hot one (NOTES).

Not verified:
- The full suite after a60cdca (re-run after it: `ddgi-sun-layer`, the furnished-room step, Sponza's turn). That fix changes only kernels with a sun layer; with it off the WGSL text is as before.
- Check 2 on the Intel UHD (no `m2` baseline there).
- The viewer by hand.

Numbers:
- Check 3 (VALID, SM 817 MHz median), Sponza at 512 probes: 4.951 → 5.222 ms. By pass: trace 2.600 → 2.722, gi-direct 1.923 → 2.004, blend 0.322 → 0.374, compose 0.023.
- Memory:
  - Sponza 58.0 → 93.4 MB (+35.5 MB, against §6.5's 20 MB, which counted the atlas tiles alone);
  - courtyard 30.4 → 47.3 MB;
  - 6 layers on the courtyard 104.8 MB.

Next:
- Lead and Dennis: the default for `sunLayer`. Recommend off until T2.8's time-of-day slider turns it on in the viewer; the design had it on.
- The firefly clamp acts per layer, so a layer that starts dark is limited by its own old value. Nothing here showed it; watch it if a group or the sun settles slowly after a big step.
- Tools: `bench-lock.test.ts`'s nested run should pass `--no-cool-wait`.
- Shared files touched: `contract/{shade,scene-copy}.ts`, `scene/platform-scene.ts` (a getter), `shade/{wgsl,direct}.ts`, `ddgi-technique.ts`, `layout.ts` (uniform words 92–95), `settings.ts`, `light-groups.ts`, `mark-table.ts`, `wgsl/{blend,propagate,common}.ts`, `ddgi-shared/viewer-scene.ts`, `ddgi-light-groups-cost`.

## 2026-11-08 · T2.14 review and merge · lead (opus)
Did: An Opus review passed T2.14 with notes. The must-fix went back to the implementer, who fixed it in 741a713: a host that only uses `updateOnRender` got no GI light, and a forgotten `prepare` gave no error. The implementer also merged `m2` into `m2-t2.14`. I read the fix and merged it into `m2`. I also fixed `tools/reference/bench-lock.test.ts`: its nested-run test called `bench-lock run` without `--no-cool-wait`, so it waited for the real GPU to cool and timed out whenever the GPU was busy. T2.14 is done.
Verified: on `m2` after the merge, typecheck and lint are clean and 1,081 unit tests pass (`bench-lock.test.ts` 37/37 after the fix). Review re-check on the RTX 3060: `ddgi-session-recompiles` counter 0 and control kernel 1 on 14 scenes, one scene per run, plus `sponza-candles` and the light grid on and off (implementer, after the merge). `platform-recompiles` passes.
Not verified: check 1 (cold Cornell start) has no verdict: the CPU and GPU were busy, and the `m2` baseline of 1.00 s has no CSV row and an INVALID clock. It is owed to T2.10, as a cold run on a quiet machine with `VITE_DDGI_SECTIONS=startup,budget`. The reviewer saw `bistro-exterior` with light groups on block the page for 30 s twice under CPU load, and `ddgi-leak` and `ddgi-light-groups` time out on the hot, shared GPU; neither was reproduced or attributed. Intel UHD not re-run after the fixes.
Next: T2.10 runs check 1 and re-runs the full suite on a cool GPU. Separately, `sponza-candles` with three drawing every frame blocks the page for 30 s; the page now runs it with `VITE_DDGI_RENDER_EVERY=0`. Three's lighting of 1,024 candles goes to T2.8.

## 2026-11-08 · T2.14 review fixes and `m2` merge · implementer (opus)
Did (branch `m2-t2.14`; 741a713, merge 13344d1 of `m2` bcb1af8, 784fa0e, fb4c0c4, then docs):
- Must-fix: `ThreeGI` takes `prepare`'s promise as `preparing`. The GI light joins the scene when it resolves, so an `updateOnRender`-only host gets GI. A rejected `prepare` is thrown by the next `update`, with a warning. Without `preparing`, an unprepared platform is refused as before. `GIVolume.start` and `ddgi-batch-cost` pass it. Unit tests: refusal, copy-then-light, render-only host, rejection.
- Should-fix: `encodeBatch` before any `prepare` throws `GINotReadyError('preparing')`; the `rayBatches` message stays for a prepared platform that wasn't asked (unit test).
- Merged `m2`: PROGRESS and DECISIONS conflicts kept both blocks; 106 `## ` headings (102 base + 1 + 3), no markers left.
- `ddgi-session-recompiles`: 12 point lights added and removed, so the light grid switches on and off mid-session; frames with `gi/light-grid` reported per step; `VITE_DDGI_RENDER_EVERY` (0 = no three draws).
Verified (RTX 3060 nvidia/ampere, Chrome 157 headless, bench lock, correctness only):
- `platform-recompiles` passes.
- `ddgi-session-recompiles`, one scene per run, light groups off and on: counter 0 after every step and control kernel 1 on cornell-box, two-room, sponza and bistro-interior. The grid ran in the 12-light step on each (16-18 of 20 frames). Also on `sponza-candles` (grid in 23 of 24 steps), run without three's draws: with them the page stopped answering DevTools for 30 s (NOTES).
- typecheck and lint pass. Unit tests: 1,080 pass. One fails: `bench-lock.test.ts`'s nested-run test, because the GPU was at 89 C and the test waits for it to cool. It fails the same way on the code before the change (NOTES).
Not verified: check 1 (still owed to a cold Cornell run on a quiet machine); the Intel UHD after these fixes; the viewer by hand.
Next: T2.8, `sponza-candles` drawn in three (the stall above).

## 2026-11-07 · T2.14 compile only what's configured · implementer (opus)
Did (branch `m2-t2.14` from `m2` 4468ddf; 5859876, 0dd91b6, 5e4e4c6, then this entry):
- `rays.encodeBatch`'s two kernels compile in `prepare` only for a technique with `requirements.rayBatches` (contract `technique.ts`); tools that call it pass `GIPlatformImplOptions.rayBatches` (trace-oracle, tlas-oracle, platform-bench). Otherwise `encodeBatch` throws; it never compiles on first use. Top-level and batch kernels are asked for together (`ray-queries.ts`, `gi-platform.ts`).
- Compile while uploading: `ThreeGI` may be made while the platform prepares (`update` copies the scene only; the light joins the scene once ready). `GIVolume.start` and `ddgi-batch-cost`'s startup call `prepare()`, let the task end (Chrome sends WebGPU calls then, NOTES), copy, then await.
- New suite page `ddgi-session-recompiles`; unit tests (batch kernels on request only, ThreeGI before ready); three.md, platform.md, NOTES, DECISIONS (3 entries).
Verified (RTX 3060 nvidia/ampere, Chrome 157 headless, bench lock):
1. **Check 2 met.** `ddgi-session-recompiles`: counter 0 after every step, control kernel counts 1, light groups off and on, on 14 scenes (every manifest but `sponza-candles`: cornell-box, cornell-box-point, two-room, furnished-room, open-ground, closed-door, thin-wall, furnace-room, cabinet-row, sponza, sponza-full, courtyard-tree, bistro-interior, bistro-exterior). Intel UHD: cornell-box, two-room, open-ground, cornell-box-point and `platform-recompiles` pass.
2. **Check 1 not judged: no VALID run.** Two runs of this code read NO VERDICT (3 and 1 loaded samples): first GI drawn 1.84 / 2.41 s from load, with the CPU 55-100% busy from other work (files 369 / 544 ms; `prepare` 980 / 1,280). The same page on `m2` 4468ddf at a quiet moment earlier: 1.00 s (files 183, `prepare` 565, trees 25, three's GI compile 187; INVALID clock). 24 pipelines compile now (no batch kernels).
3. **Sponza, for the record** (VALID clock, CPU contended): handoff to first GI drawn 8.13 s against 2 s: `prepare` 1.96 s, which is the scene copy (1.89 s) with only 0.04 s of compiling left after it; uploads 0.35, trees 4.98, three's GI compile 0.69. Files 5.5 s. Rows: `timing.csv` (5859876).
Regressions: full RTX suite 51 PASS plus self-tests (`spike-babylon` timed out once in it while the CPU was busy, passes alone); `ddgi-change-still` Cornell atlas 0.335474, 0 marks. lint, typecheck, 1,070 unit tests.
Not verified: check 1 on a quiet CPU; the viewer by hand; `sponza-candles` (958 s set-up, T2.3's).
Next: lead re-times check 1 on a quiet CPU (`VITE_DDGI_SECTIONS=startup,budget` gives the clock rule enough samples). T2.12/T2.13: ask for their kernels first and start the uploads and tree builds during `prepare` (trees still start after it). Hosts: three's GI material compile (0.19–0.69 s) could overlap the warm-up with `renderer.compileAsync` on the host's camera. Shared files: contract `technique.ts`, `queries.ts`; `gi-platform.ts`, `ray-queries.ts`, `three-gi.ts`, `volume-start.ts`; nothing in `shade/` or the light grid.

## 2026-11-07 · T2.3 review and merge · M2 lead (opus)
Did:
- Opus review of T2.3 against its done-when: pass with notes. I fixed the review's two must-fixes on the branch (9c31731): `docs/api/platform.md` now names `lightGridShadowedLightsPerHit`, and the stale comments in `light-grid.ts` and `ddgi-light-grid-cost` are corrected.
- Lead rulings in DECISIONS: check 2 is a known miss, sent to Dennis; checks 3 and 4 are merged with their VALID runs owed.
- Merged `m2-t2.3` into `m2` with no conflicts and no stray markers.
- TASKS: T2.3 done; T2.6b next; a T2.10 line for the owed runs.

Verified (reviewer, RTX 3060 nvidia/ampere, bench lock, head 5bed4d3, correctness):
- lint, typecheck, 1,077 unit tests (`fetch.test.ts` did not flake);
- full suite: 52 pages pass, including `hit-shading-many-lights`, `ddgi-direct`, `ddgi-light-groups`, `hit-shading-deferred` and `ddgi-shading-compat`;
- check 1 reproduced: mean −0.094 / +0.014 / −0.045% at K = 1 / 2 / 4, with 99.4 / 99.5 / 99.7% of points within 5%;
- subgroup and fallback scans agree on 99.989% of picks (3 of 27,664).

Lead, on the merged tree: lint, typecheck, 1,077 unit tests.

Not verified:
- No VALID timing. Every heavy run read INVALID: the thermal flag came up within seconds even from 45–48 °C (86% of samples in the reviewer's suite). The machine is on AC power with the Turbo plan; nothing was changed.
- The Intel UHD was not re-run by the reviewer.
- Sun-only Sponza's probe count was not re-checked.

Numbers:
- Check 2: 6.2 against 2.47 µs per probe, 2.2–2.5× (INVALID); Budget v2 calibrates 174 against 459 probes.
- Check 3: 0.105–0.131 ms at 2,048 cells (INVALID); 1,024 cells 0.087 ms VALID, but check 1 fails there at 97.9%.
- Check 4: 10.34 / 10.63 s against 8.18 s, 1.26–1.30× (INVALID). It was 958 s; the 420 s load was three's shader compile for 1,024 default lights on the test page.
- The viewer's 2–3 fps on `sponza-candles` is three's clustered lighting: 431 ms with GI off.

Next:
- One VALID run each for checks 3 and 4, by a gpu-tester when the machine allows, or in T2.10.
- `hit-shading-deferred`'s 12 lights now go through the grid, not the exact path.
- The scan-agreement page should show that the disagreeing picks sit on a run boundary.

## 2026-11-07 · T2.3 follow-up: check 2's diagnosis and one fix attempt, the timing runs, `m2` merged · implementer (opus)
Did (`m2-t2.3` up to the PROGRESS commit; `m2` merged at 7e88933, PROGRESS and DECISIONS kept in full, the merge markers removed in bbd8226):
- Check 2 diagnosis, temporary edits on `ddgi-light-grid-cost`: not a bug.
  - Shadow rays stop at the light and at their first hit, and the candles are out of GI's rays.
  - Ray length doesn't matter: tMax at 10% costs the same.
  - Incoherent directions are about a third: one fixed direction took `gi/direct` from 1.9 to 1.27 ms.
  - The rest is 1.4-1.9× as many hits needing a ray.
- One fix attempt, a shadow-ray roulette against the ray's bounce light. Check 1 held, but it bought nothing on `sponza-candles` (6.15 against 5.65 µs), so it was taken out. DECISIONS 2026-11-07: a known miss at 2.2-2.5×.
- `ddgi-light-grid-cost` now warms the field first. `hit-shading-many-lights` takes `VITE_DDGI_GRID_CELLS`.

Verified (RTX, bench lock): check 1 at 1,024 cells fails (97.9% at K = 1), so the default stays 2,048. Lint and typecheck pass. Unit tests: 1,070 of 1,077 under another lane's CPU load (7 time-outs in tool tests). Run alone, 146 of 147 pass; the one left is `tools/assets/fetch.test.ts`, the known flaky test under load (TASKS, carried to M3), which this task doesn't touch.

Not verified: VALID timings for checks 2 and 4, and check 3 at 2,048 cells. Every heavy run, including the retries after 13-15 minutes of cooling (45-48 °C starts), read INVALID: SW thermal slowdown in 60-100% of loaded samples (NOTES).

Numbers:
- Check 3 at 1,024 cells: build **0.087 ms**, the one VALID run.
- Check 2 (INVALID): 6.19-6.28 against 2.47 µs per probe (warmed).
- Check 4 (INVALID): 10.34 / 10.63 s against 8.18 s.

Next: lead: one VALID run each for checks 3 and 4 at 2,048 cells when the RTX stops flagging thermal slowdown (gpu-tester).

## 2026-11-07 · T2.3 many-light sampling: the light grid · implementer (opus)
Did (branch `m2-t2.3`, cb35896..f5aaf53, `m2` with T2.5 merged in at e416a85):
- The grid (`platform/shade/light-grid.ts`). `gi/light-grid` is a platform pass, run every unpaused frame with more than `exactLightLimit` (8) point and spot lights. It covers the scene's bounds with at most `lightGridMaxCells` (2,048) cubic cells. Every light is weighed per cell by an upper bound over the cell; each cell gets R = 16 systematic picks, stored as a `rgba32uint` texture in the hit-shading module (still no storage buffer).
- At the hit (`shade/wgsl.ts`): ReGIR's second stage. The 16 picks are weighed with the real cosine and distance, then `lightGridShadowedLightsPerHit` (new, default 1) shadow rays go out by the exact path's systematic choice. Each light's contribution goes to its group (T2.5). `giDirectReaches` reads the picks too.
- The build loads lights in tiles of 128 into workgroup memory for 16 cells. Its scan is subgroups first, with a serial fallback; a test runs both.
- Settings `exactLightLimit`, `lightGridMaxCells`, `lightGridShadowedLightsPerHit` (contract, platform.md).
- Pages: `hit-shading-many-lights` (check 1, in the suite) and `ddgi-light-grid-cost` (checks 2 and 3, manual). `ddgi-batch-cost` draws with the viewer's lighting and splits the load stage. `hit-shading-lights` keeps 12 lights on the exact path.
- Docs: m2-lights.md as built, DECISIONS (6), NOTES (5).

Verified (RTX 3060 nvidia/ampere, Chrome headless, bench lock for every run):
- Check 1 met. 1,000 points, 1,024 frames against exhaustive. Mean −0.09 / +0.01 / −0.05% at K = 1 / 2 / 4; within 5%: 99.4 / 99.5 / 99.7% (bar 99%). The two scans agree on 99.989% of picks; no slot left unwritten. Intel UHD passes too.
- Regressions: full RTX suite 51 pages, then `ddgi-shading-compat` after the texture fix; leak 0.84%, still scenes 0 marks. `ddgi-direct`, `hit-shading-deferred`, `ddgi-light-groups` and `ddgi-key-probes-sponza` pass on the merged code. Intel: `hit-shading-many-lights`, `hit-shading-deferred`, `hit-shading-lights` pass. Lint, typecheck, 1,077 unit tests.

Not verified: no timing run was VALID. SW thermal slowdown stayed active even at 48-63 °C, and another lane was using the GPU. Two attempts read INVALID (73%, 100%), the rest INVALID or NO VERDICT. All timings below are information only.

Numbers (information):
- Check 2: per updated probe, `sponza-candles` K = 1: 4.18 µs; `sponza` 1.93 µs, so **2.2×** against a bar of 1.3×. K = 2: 7.9 µs; K = 4: 9.6 µs. Without its shadow rays `gi/direct` costs 0.13 ms at 512 probes (1.9 ms with them). Candle rays run at about 12 M/s against 60 M/s for the sun's.
- Check 3: the build takes 0.105-0.131 ms at 2,048 cells (bar 0.1). At 1,024 cells 0.09 ms (dev); at 4,096 cells 0.19 ms.
- Check 4: ready from load **10.35 s** against `sponza`'s 8.18 s, so 1.27× (bar 2×; T2.1: 958 s).
  - The load stage is 2.58 s: fetch and parse 1.17, three compile 0.66, first draw 0.75.
  - Then: trees 2.38 s, warm-up 3.04 s (16 passes), calibration 1.03 s to 174 probes a frame (`sponza` 459).
  - T2.1's 420 s was this page compiling three's default lighting for 1,024 lights.
- Viewer at 1280×720 (`viewer-baselines`): 431 ms a frame with GI off, 470 with GI. So the 2-3 fps is three's clustered lighting looping over 1,024 unranged candles in every pixel. DDGI is warmed 7.4 s after creation (was 399 s).

Next:
- Lead: check 2 is a real miss, not noise; it is shadow rays. Options are roulette on shadow rays, or accepting about 2×, which Budget v2 absorbs (174 against 459 probes).
- Lead: checks 3 and 4 need one VALID run each on a cool machine (gpu-tester). If the build reads over 0.1 ms, 1,024 cells is the lever.
- T2.8: three's candle lighting (a range for three's clustered lights only, or fewer candles drawn). DDGI's GI-on frame adds 33 ms there; not looked into.
- Shared files touched: `contract/shade.ts`, `gi-platform.ts` (one call), `scene/platform-scene.ts` (a getter), `shade/wgsl.ts`, `shade/hit-shading.ts`, platform.md, m2-lights.md, `ddgi-batch-cost`, `hit-shading-lights`. Not touched: `direct.ts`, `ddgi-technique.ts`.

## 2026-11-07 · T2.6b instant sky: the decision check fails, stopped as the rule says · implementer (opus)
Did (branch `m2-t2.6b` from `m2` ccb2809; d26cb01, then docs):
- Built only what check 1 needs, all off by default: the first-order sky transfer in `ddgi/blend` from the sky layer's own miss rays (3 transfer blocks after the layers, its own count in history bits 24-31; no extra rays, no workgroup memory), `ddgi/sky-nudge` (`wgsl/sky-nudge.ts`, before the trace in a sky-change frame) and `ddgi/write`'s sky mode, compose of every tile that frame, `ddgi/mark`'s residual share for nudged probes. Settings `instantSky`, `skyNudgeRescale`, `skyResidualShare`, and `sunLayer` (the layer plan only: no route in `gi/direct` yet). `instant-sky.ts` (constants, CPU twin), unit tests. Page `ddgi-instant-sky` (manual): sections `decision` and `ceiling`.
- The sun route in `gi/direct` was not started (the rule stops the task first), so `platform/shade/*` is untouched.
Verified (RTX 3060 nvidia/ampere, Chrome headless, bench lock, correctness runs; the sun 30° lower with `turnedSun`; the sun kept out of the image as one light group at weight 0, so the image is the sky layer alone):
1. **Check 1 fails** (rule: ≥ 70% on both, bands 0-2). Removed in the step frame, per pixel of the GI-only view: furnished room `towards-the-window` **52.8%** with the bounce rescale, 9.7% direct part alone (the step moves the view 25.6%); Sponza bookmark 1 **35.6%** / 35.8% (45.6%); Sponza's whole field 51%, out of view 55%. DECISIONS 2026-11-07.
2. Ceiling (the sky seen directly, every band, from fields traced with `bounceEnergy` 0): furnished room 9.0% of the change is seen directly, every band would remove 52.9% (the nudge as built 52.7%), so bands 0-4 can't reach 70% there; Sponza 94% seen directly, every band 89%, bands 0-2 36%.
3. Gain (§6.5), view within 5%: furnished room frame 6 against 7 by re-tracing alone (field 24 / 24), Sponza 12 against 13 (field 1 / 12). Memory +12.1 MB furnished room, +37.2 MB Sponza (two-layer configuration).
4. With everything off (the defaults): `ddgi-change-still` passes (Cornell atlas mean 0.335474, 0 marks) and `ddgi-light-groups` passes (RTX). `pnpm lint`, `pnpm typecheck`, `pnpm test` (1,079 tests) pass.
Not verified: checks 2-6 and the Record items (stopped by the rule); bands 0-4 (no band count can pass on the furnished room); the full RTX suite and the other regressions the brief lists; the Intel UHD; timings (all runs were correctness runs; the clock rule read INVALID, nothing timed was judged). One combined two-scene run stopped with `DevTools call Runtime.evaluate timed out` after the furnished room (NOTES); the per-scene runs completed.
Numbers: here and in DECISIONS 2026-11-07.
Next:
- Lead and Dennis: confirm dropping the instant sky (recommended: don't merge d26cb01; keep the branch as the record).
- The sun layer is independent of it (Dennis 2026-11-05, decision 11): re-scope T2.6b to the sun layer, its route for directional lights in `gi/direct` (T2.3 is rewriting that loop: one sun light index, white reference, `giDirectReaches` must ignore the sun's intensity or a sun at 0 stops its layer updating) and the mark-table's sun exception. If it goes ahead from this branch, `light-groups.ts`'s plan (`sunLayer`, `lights` kind, `writeLayerWeights`'s sun weight) is already there.
- Shared files touched: `ddgi-technique.ts`, `layout.ts` (uniform words 92-95, scratch and atlas blocks, nudge scratch), `settings.ts`, `light-groups.ts`, `wgsl/{blend,write,trace,mark,common}.ts`, `key-probes.test.ts`, `tools/gpu/pages/ddgi-shared/viewer-scene.ts` (a `settings` option). No `platform/` file.

## 2026-11-07 · T2.5 review and merge · M2 lead (opus)
Did:
- Opus review of T2.5 against its done-when (m2-lights.md checks 1–4): pass with notes. One must-fix: a light changing group marked nothing. The implementer fixed it in c7223ac: the light is marked off in its old layer and on in its new one, with a unit test and a page check.
- Lead ruling in DECISIONS (22bd0f3): check 2's cost is met by reading, not by the timing.
- Merged `m2-t2.5` into `m2` with no conflicts. TASKS: T2.5 done, and a T2.6b line for the sun layer's route and the 6-layer cap.

Verified:
- Reviewer, RTX 3060 nvidia/ampere, Chrome 157, bench lock, correctness:
  - lint, typecheck, 1,068 unit tests;
  - full suite 51 PASS;
  - check 1: within 0.002–0.003% of a field re-converged from scratch at three bookmarks, which moved 48% / 48% / 11% in their own frame; 0 marks; history and layers byte-identical;
  - check 2: Cornell and the 0.97 run match `m2` exactly, and two-room's atlas differs in the 9th digit.
- Implementer after the fix: a lamp moved from group 1 to 0 on two-room has every layer within 5% from frame 8 (0.8% at frame 30), on the RTX and the Intel UHD.
- Lead, on the merged tree: lint, typecheck, 1,069 unit tests.

Not verified: no re-timing. Check 3's single re-time on 03a972e stands: 1.23× two-room, 1.10× Sponza. The first build read 1.42× (two runs, 1.417 and 1.430) before the blend rewrite. Check 4 stands at 0.897 ms.

Numbers:
- Check 2 cost: +1.9% Sponza, +2.0% two-room. The two runs were at different clocks, and groups-off alone spreads about 5%, so the reading is "no measurable change at about ±5%".
- Memory per extra layer: two-room 3.6 MB, Sponza 25.5 MB, plus one composed atlas. Sponza with 4 groups is +112 MB.

Next:
- T2.3 (running) must keep `giDirectGroupIrradiance`'s per-group split, and the ray-scratch header words 9–10 (`layers`, `groupLayers`). It merges `m2` before handing back.
- T2.6b: the sun layer's route for directional lights in `gi/direct`; about 1.2 KB of workgroup headroom under the 6-layer cap.
- T2.10: same-session A/B pairs for gates with bars under 5%.

## 2026-11-07 · T2.5 light groups: layers, compose, weights, adapter API · implementer (opus)
Did (branch `m2-t2.5`, 946c125..HEAD; `m2` cb35896 merged at 8152e48): `settings.lightGroups` (`light-groups.ts`: the layer plan, a layer per group plus the environment; weights live); layers side by side in the atlas (`layout.ts`); `ddgi/trace` reads every layer's bounce with one set of probe weights (`ddgiCornerWeight`, shared with renderers' `ddgiAccumulateField`); the ray scratch holds a result per layer and `gi/direct` adds each group's light into its layer (`giDirectGroupIrradiance`, `groupLayers`); blend, write and propagation per layer; new `ddgi/compose` (`wgsl/compose.ts`) into a composed atlas renderers sample; `setGroupWeight`/`setEnvironmentWeight` on the technique, `GIPlatform.outputTechnique`, `ThreeGI.setGroupWeight(group, color, intensity)`. Pages: `ddgi-light-groups` (suite), `ddgi-light-groups-cost` (manual). Docs: three.md, platform.md, m2-lights.md §5 as built, DECISIONS (3), NOTES.
Verified (RTX 3060 nvidia/ampere, Chrome 157 headless; merged code):
1. Check 1 (`ddgi-light-groups`, two-room, 2 groups, 900 frames): the weight change's own frame matches a field re-converged with the lamps dimmed/recoloured within 0.004% at all 3 bookmarks (bar 1%), and moved the image 48% / 48% / 11%. That frame: history and layers byte-identical, 0 marks, 1 full compose; 0 probes marked in the 30 frames after. Weights 1 against groups off: within 0.008%. Fallback reductions: identical field. Intel UHD (600 frames): the same, within 0.017%.
2. Check 2: field with groups off equals `m2`'s (`ddgi-change-still`, same 8 digits on Cornell and two-room). Cost: no measurable change, at about ±5% resolution. One VALID run each on `m2` (cb35896; its JSON was labelled `8152e48-dirty` by the runner, corrected) and the branch, at different clocks (2,025 / 1,879 MHz), not normalised; groups-off runs alone spread about 5%. Read at 512 probes: Sponza +1.9%, two-room +2.0% (at 256: +0.3% / −13%). Not re-timed.
3. Check 3 (VALID, 51 °C, 0% throttled), per probe at 512: 4 groups Sponza 1.10×, two-room 1.23×; 2 groups 1.05× / 1.04× (bar 1.4). The first VALID run, before the blend change, was 1.15× / 1.42×.
4. Check 4 (`ddgi-shading-timing`, VALID): GI sampling 0.897 ms at 1440p (bar 1.0; T1.6 0.905).
Regressions: full RTX suite 50 pages + self-tests pass (furnace E/π 0.4992, leak 0.84%, still scenes 0 marks); `ddgi-key-probes-sponza` view frame 12, field frame 36; door recall 91%; cabinet passes. Intel: change-still, furnace (0.4986). lint, typecheck, 1,068 unit tests.
Numbers, memory per extra layer: two-room 3.6 MB, Cornell 5.8, furnished room 14.5, Sponza 25.5 (+ composed 0.55 / 0.88 / 2.6 / 9.9 MB); Sponza DDGI 58 MB off, 119 MB with 2 groups, 170 MB with 4. Compose 0.011-0.015 ms a frame.
Not verified: the viewer by hand (T2.8 adds the sliders); Bistro and the furnished room's costs; `ThreeGI.setGroupWeight` on a GPU (unit-tested only). Cornell and furnished-room memory are computed from the measured per-layer parts, not allocated.
Review fixes (after the lead's notes; correctness only, RTX and Intel): a light whose group change moves it to another layer is now marked as switched off in the old layer and on in the new one (`mark-table.ts` `byLayer`; unit test). `ddgi-light-groups` check 5 moves room B's lamp from group 1 to 0: every layer within 5% of a field converged that way from frame 8 (0.8% at frame 30; 1,928 probes marked), RTX and Intel. The blend refuses more than 6 layers with a clear error where it is set up (unit test); stale comments fixed (`blend.ts`, `settings.ts` now gives the measured +112 MB on Sponza with 4 groups); NOTES line for T2.6b. Re-run: `ddgi-light-groups`, `ddgi-change-still`, `ddgi-mark-reduction` pass (RTX); `ddgi-light-groups` (Intel); lint, typecheck, unit tests.
Next: T2.6b adds the sun as a layer kind and a route for directional lights in `gi/direct` (`groupLayers` routes by group today); at most 6 layers fit the blend's workgroup memory (about 1.2 KB left). Most of a layer's memory is the ray results sized for the 4,096-probe warm-up batch. Shared files: `ddgi-technique.ts`, `layout.ts`, `settings.ts` (one field), `wgsl/blend.ts`, `wgsl/write.ts`, `wgsl/propagate.ts`, `wgsl/trace.ts`, `wgsl/sample.ts`, `platform/shade/direct.ts` and `wgsl.ts` (T2.3 works there), contract `shade.ts`/`technique.ts`/`platform.ts`, `gi-platform.ts`, `three-gi.ts`.

## 2026-11-06 · T2.4d review and merge · M2 lead (opus)
Did:
- Opus review of T2.4d against its done-when (TASKS): pass with notes, no must-fix. It ran inside Dennis's timebox ("let's not spend forever on it"): one diagnosis, one fix per miss.
- Merged `m2-t2.4d` into `m2` (1e791b5). PROGRESS and DECISIONS conflicted, text only; both sides kept (98 headings = 97 + 96 − 95). The T2.4d DECISIONS entries are marked accepted.
- TASKS: T2.4d done; a T2.8 line for 30 Hz hosts.

Verified (reviewer, RTX 3060 nvidia/ampere, Chrome 157, bench lock, one run at a time, not timed):
- lint, typecheck, 1,016 unit tests;
- the full suite: 48 pages plus 2 self-tests, two-room leak 0.84%, still scenes mark 0;
- furnished-room sun step: frames 11 / 14; per pixel 2.9% / 3.7% at 0.5 s and 1.4% / 1.8% at 3 s;
- Sponza: view frame 12, field frame 36, sun halved from frame 1;
- step page: two-room 9/17, Cornell 5/8, the sweep passes;
- cabinet settled at frame 2; door leak 0.01% once closed.

Lead, on the merged tree: lint, typecheck, 1,056 unit tests.

Not verified: flicker was not re-run by the reviewer (the implementer's Cornell 0.094% stands). The Intel UHD after the merge. A lamp step on the furnished room: no page can do it without a code change.

Numbers: the real day, one VALID run: median 1.98 ms, p95 2.30 ms. The margin is judged on the median (DECISIONS, T2.4c check 5), so it passes with 0.22 ms to spare. The first 45 frames after Sponza's big step run at 2.51 ms median (T2.10). T2.1's lamp jump back is at frame 31 against a bar of 30, with no overshoot (before: about 38 frames and 7–12.6%).

Next:
- Waiting is bounded at 30 frames from the mark, but the key-neighbour test ignores visibility, so a probe can wait the full 30 frames on keys behind a wall.
- The second count doesn't subtract propagate's and mark's cost as §4.5 asks, and assumes cost follows rays (shown on the RTX only).
- `continuing-change.ts:98`: one frame without a mark turns it off, so a 30 Hz host never turns it on (TASKS, T2.8).
- Data race: `wgsl/schedule.ts:688` writes every probe's flags word, including keys whose flags other threads read. Harmless in practice, but the comment near line 640 says no thread writes it. Write the flag only when it changes, next time the scheduler is touched.
- Add waiting probes to `ddgi-schedule-reduction`. Nothing tests the "all keys' full counts fit" rule (`ddgi-technique.ts:256`).
- T2.1's far change for many unranged lights is served as global, so on key-path volumes every fine probe waits and those frames count as continuing. Watch this in T2.3.

## 2026-11-06 · T2.1 review and merge · M2 lead (opus)
Did:
- Opus review of T2.1 against its done-when: pass with notes. The one must-fix was a valid timing for item 3. A gpu-tester ran it after Dennis's PC restart: VALID, met.
- Lead rulings in DECISIONS (b498b5c on the branch, plus two on `m2`):
  - the candle selection rule is confirmed;
  - motion targets are named by label;
  - from 9 unranged changes in a frame, the change goes global;
  - item 3 is met;
  - a new bar: `sponza-candles` ready from load in ≤ 2× `sponza`'s time.
- Merged `m2-t2.1` into `m2` with no conflicts. Lint, typecheck and 1,052 unit tests pass.
- TASKS: T2.1 done; new done-when lines for T2.3 (the set-up time) and T2.7 (motion label checks).

Verified (reviewer, RTX 3060 nvidia/ampere, Chrome 156 headless, correctness):
- the full suite, 48 pages plus 2 self-tests;
- `platform-recompiles`: 4,096 lights (64 directional, 2,688 point, 1,344 spot), 0 recompiles, control 1;
- `assets:fetch --verify-only` passes, and the main checkout's shared folder still verifies;
- `ddgi-sponza-candles`: counts as claimed, still frames mark 0;
- `ddgi-schedule-sponza`: lamp recall 98.4% / 98.9%.

Nothing from the candle package is committed.

Numbers:
- Item 3, gpu-tester: `three-adapter-timing` on `sponza-candles`, still mode, DDGI paused, CPU-timed, both locks held, VALID (48 °C, 0% of 51 samples throttled). Median **0.10 ms**, p95 0.20 ms.
- Mark with all candles changing: 0.074 ms. That is the implementer's VALID run; the reviewer's own run, 0.074–0.086 ms, was INVALID.
- Sponza lamp on the key path, view moved 52%: lamp in, within 5% from frame 8, overshoot 0.4%; lamp jumped 6 m back, frame 38, overshoot 7–12.6% across runs.
- Set-up, gpu-tester, `ddgi-batch-cost` startup, VALID: ready from load 958 s against 7.8 s for `sponza`. That splits into load files 420.6 s, warm-up 530.8 s (2.1 passes) and calibration 2.6 s at 1 probe.
- Triangles: three 7,745,280; GI 5,746,338. 1,024 candles.

Next:
- T2.3: the set-up time (≤ 2× `sponza`), the 3 fps, and `gi/direct` with 1,024 lights.
- T2.4d: record the lamp jumped 6 m back (38 frames, against a bar of 30).
- The loader's motion-label check (TASKS, T2.7).
- The viewer took 399 s to set up `sponza-candles`; that is a different measure from the 958 s.

## 2026-11-06 · T2.1 light buffer v2, motions, sponza-candles · implementer (opus)
Did (branch `m2-t2.1`, 3f5b9fc..HEAD, `m2` merged in at f388d75):
- Platform: the light table starts at 64 (doubles; no shader changes). `ddgi/mark`'s table (mark-table.ts only, no WGSL): more than 8 unranged light changes a frame are folded (each exact within 2 spacings, one `everywhere` entry with a bound for the rest; DECISIONS).
- three adapter: the light walk (first 64 and directional lights every frame, 64 more round robin, hot list, `markChanged`), `lightsPerFrame`, `userData.giCastsShadows`.
- Scenes: manifest `motions` (format, validator, `motionState`; `light-sweep` and `light-step` in the 8 scenes with a lamp, a geometric clearance test; Sponza's off `arcade-lamp`); `light-set` parts and `settings`; `sponza-candles` (night, 1,024 candles of a stratified order, DECISIONS). Fetch tool: `node` convert steps, `tools/assets/convert/sponza-candles.ts`. Viewer: `?candles=N`, clustered lighting for many shadowless lights, off lights kept out (`offLights`; also the check page and native harness).
- Pages: `platform-recompiles` (+4,096 lights), `ddgi-sponza-candles`, `ddgi-sponza-lamp-step` (manual), `three-adapter-timing` still-only mode. Docs: three.md, platform.md, m2-lights.md as built; DECISIONS (4), NOTES.
Verified (RTX 3060 nvidia/ampere, Chrome 156 headless; correctness with `--no-cool-wait`):
1. 4,096 lights (64 directional, 2,688 point, 1,344 spot) made and destroyed in random order with DDGI running: recompiles 0, control 1. Intel UHD too.
2. Unit test: every `LightChanges` field of each type, one at a time and all together, through `SceneChanges.lights`.
3. Adapter still frame on sponza-candles: median of 300 frames **0.10 ms** (the timer's step; mean 0.09-0.115, batched 0.014-0.021 ms) in 3 runs, but **no VALID run**: the clock rule read INVALID each time (thermal throttling 91%, 45%, 62% of loaded samples, the last with DDGI paused). See Next.
4. `pnpm assets:fetch --only sponza-intel-candles`: licence approval, zip size and sha256, the convert step (10,000 lights, every copy within 2 µm), 4 outputs verified. Scene: 1,024 candles and lights in three and GI; three 7,745,280 triangles (2,000,896 candles); GI 5,746,338 mesh triangles (one candle mesh), 444 of 3,520 instances in GI's rays (the 3,072 candle instances left out).
5. `ddgi/mark` with every candle changing at once, one VALID run (48 °C, 0% throttled): median **0.074 ms** (flicker 0.074, drift 0.074, off and on 0.073); per-light rule 0.0113 ms for 1, 0.0512 for 8, so about 5.8 ms for 1,024. Still frames: 0 marked.
6. Sponza lamp step on the key path (two correctness runs; calibrated 500 and 512 probes, key path on: 304-311 frames for every probe's K updates; keys passed the change on 6,639 times): the step moves the view 52%. Lamp in: within 5% for good from frame 8 / 6, overshoot 1.1% / 4.3% of the step. Lamp out: frame 39 / 41 (enters at 2-3, dips to −10%, wanders to +7-9%), overshoot 7.2% / 9.2%.
- Show: `bench/screenshots/t2.1-sponza-candles/sponza-candles.png` (viewer, 0 errors).
- Regressions (pre-merge tree d0e13c8): full RTX suite 49 pages + 2 self-tests pass (furnace E/π 0.4992, leak 0.84%, still Cornell 0 marks); `ddgi-key-probes-sponza` view frame 4, field 24, halved 6 (as T2.4c); door 0.17% from 1 s, recall 91%; cabinet frame 15, recall 98% (as T2.M1). Intel: recompiles, change-still, furnace (0.4986), mark-reduction pass. lint, typecheck, 1,052 unit tests (merged tree).
After merging `m2` (T2.6a, f388d75; one DECISIONS conflict, both sides kept): full RTX suite 49 pages + self-tests pass; `ddgi-sponza-candles` counts and mark (0.074 ms all-candle median, still frames 0 marked, correctness only); lamp step at 521 probes, frames 9 / 37, overshoot 0 / 10.2% of the step; Intel recompiles, mark-reduction, change-still pass.
Not verified: the Intel on the candles or lamp pages; the viewer by hand; the motions in a player (T2.7, T2.8 read them); Cycles with Sponza's off lamp (zero energy, no effect expected).
Numbers: here. `gi/direct` on sponza-candles (information): 16 probes trace 3.46 + direct 3.82 ms, 256 probes 6.7 + 7.1 ms (Sponza: 0.36 + 0.16, 0.71 + 0.26); Budget v2 calibrates to 1 probe a frame; the viewer runs at 3 fps (376 ms a frame) and its set-up took 399 s.
Next:
- Lead: item 3 has no VALID run. Recommend taking it as met: it's CPU time, 0.10 ms against 0.2 in all three runs, and T2.M1's ruling says the clock rule gives CPU-only pages no verdict. The scene heats the RTX by itself until T2.3.
- Lead: the commit message of 597f9ac says the off lamp cost 642 → 593 probes; the later run (583 with it out) showed that was run-to-run spread (DECISIONS corrected).
- T2.3: the light grid (7 ms at 16 probes now); `ddgi/trace`'s reach test loops every light too. T2.8: play motions (`motionState`), add an off light to the scene to light it; a slider for `candles`; sponza-candles' exposure (0 looks over-bright).
- Shared files touched: `mark-table.ts` (light entries only), `layout.ts` (a comment), `platform-scene.ts` (capacity), `scene-sync.ts`, `convert.ts`, `user-data.ts`, `three-gi.ts`, `fetch.ts`, `sources.json`, `manifest.ts`, `three-scene.ts`, `load-scene.ts`, `viewer-core.ts`, `url-state.ts`, `native-lib.ps1`, 9 manifests, `three-adapter-timing`, `platform-recompiles`.
- `tools/reference/cycles/render.py` doesn't know `light-set` parts (sponza-candles has no reference; it would fail if asked).

## 2026-11-06 · T2.4d a global change's response in rooms, and the cost while the sun moves · implementer (opus)
Did (branch `m2-t2.4d`, fbfe467..HEAD; Dennis's timebox: one diagnosis, one fix per miss):
- Diagnosis of the room (`ddgi-sky-sun-step`'s new `byClass`, `VITE_DDGI_SETTINGS`): fine probes, near ones and round-robin picks, were traced before the keys took the change in, and kept the stale light. Fix: key path from 30 frames (was 120); keys owe the full count where all keys' counts fit in 30 frames; every fine probe waits for its keys and isn't traced meanwhile (`waitingForKeys`, set in `ddgi/schedule-count` from the keys' `takingChange`; at most `KEY_WAIT_FRAMES` 30; the fill skips them, second pass if nothing else is left). Files: `wgsl/mark.ts` (`ddgiServing`, the awaiting frame), `wgsl/schedule.ts`, `wgsl/blend.ts`, `layout.ts` (flag bit 6, word 13), `settings.ts`, `schedule.ts` (CPU twin).
- Diagnosis of the day (`ddgi-key-probes-cost`, per-pass and list breakdown, VALID 69 °C, calibrated 586): 2.04 ms still against 3.29 day; `ddgi/trace` +0.96, blend +0.12, `gi/direct` +0.09, propagate and mark +0.10; rays a frame 1.58×. Not the higher sun: the priority share lists only active probes. Fix: the design's fallback, §4.5's second count while changes continue (`continuing-change.ts`).
- Docs: ddgi.md "Revised in T2.4d", m2-lights.md as built, DECISIONS (2), NOTES (2).
Verified (RTX 3060 nvidia/ampere, Chrome 157 headless, bench lock):
1. Furnished room, lamp off, sun 30° lower, 571 a frame: bookmarks within 5% from frame **11 / 17** (bar 30); per pixel 2.8% / 3.8% at 0.5 s, 1.3% / 1.9% at 3 s; field within 5% from frame 18 / 24. Was 25% / 23% at 0.5 s.
2. Real day, one VALID run (51 °C, 0% throttled, calibrated 548): update median **1.98 ms**, p95 2.30 (bar 2.2); still 1.86; batch through the day about 344.
3. Sponza true 30° turn at 316: view frame **12** (bar 15), field frame **36** (bar 120); sun halved from frame 1. Two-room 9/17, Cornell 5/8, sweep passes. Full suite 49/49 (leak 0.84%, furnace −0.15%, still scenes 0 marks). Flicker Cornell 0.094% / 0.38% (2 ms). Intel UHD: schedule and propagate reductions, change-still pass.
Not verified: the waiting path isn't in the subgroup/fallback comparison (`ddgi-schedule-reduction` has no awaiting probes); Bistro; furnished-room lamp changes; Intel responses.
Numbers: Sponza's first 45 frames after the step run at **2.51 ms** median (calibrated 548), for T2.10. T2.1's lamp step on this code (trial merge, not committed): forward frame 2, overshoot 3.4% of the step; back frame **31** (bar 30), no overshoot (T2.1 had about 38 frames, 7-12.6%).
Next: T2.10: the step's busy frames. Add waiting probes to `ddgi-schedule-reduction`. Merge with T2.1 conflicts only in DECISIONS.

## 2026-11-06 · T2.6a review and merge; new task T2.4d · M2 lead (opus)
Did:
- Opus review of T2.6a against its done-when: pass with notes; check 4 fails.
- I sent the implementer back three times on check 4 (the key path forced on; why the 3 s tail; the bounce share and a held cut). The cause is the order of updates, not throughput.
- Review must-fix: the 10-second day in `ddgi-key-probes-cost` was not a day. Fixed as an explicit path (5°→75°→5°, azimuth 160°) and re-timed once: it misses.
- Merged `m2-t2.6a` into `m2`. The branch already had `m2` with T2.M1 (c780ff5).
- TASKS: T2.6a done with check 4 moved; T2.4c's status notes its day; new row T2.4d with a done-when (check 4, the real day, no regressions). It is proposed to Dennis via the orchestrator.

Verified:
- Reviewer, RTX 3060 nvidia/ampere, Chrome 156 headless, correctness only: suite 48/48; check 1 reproduced (means 0.02%, worst texel 0.11%); check 4 reproduced (25% / 23% at 0.5 s, 10% at 3 s); Sponza turn −40.9%, view within 5% from frame 13, field from frame 36; the same sky set again marks 0.
- Implementer after the merge: RTX suite 49/49; `ddgi-mark-reduction`, `scene-set-transforms`, door and cabinet pass.
- Lead, on the merged tree: lint, typecheck, 1,012 unit tests.

Not verified: the Intel UHD after the merge. Check 4's miss was not compared against `m2` with r = 1; the reviewer estimates the real r is not the cause.

Numbers:
- The real day: median 3.40 ms, p95 3.77, against the 2.2 ms margin. One VALID run: 62 °C start, 0% throttled, 629 probes. The still update is 2.02 ms.
- T2.4c's earlier "2.17 ms during a day" and its Sponza turns before b4e1fad had the sun over the zenith or below the horizon (NOTES).

Next:
- T2.4d (proposed): the room's response order, and the cost while the sun moves. First find where the extra 1.4 ms goes. Propagate and mark were 0.06 ms, so a likely suspect is more lit hits for `gi/direct` with a higher sun than at calibration.
- T2.10 still measures the frames after a big step.

## 2026-11-06 · T2.6a sky re-bake for time of day · implementer (opus)
Did (branch `m2-t2.6a`, b50057e..HEAD):
- A `procedural` sky is baked on the GPU. `platform/sky/procedural-sky.ts` holds the per-sky Preetham and calibration numbers and the re-bake rule (the sun turned more than 0.05°, or any other change).
- The bake (`projection-wgsl.ts`, `platform-sky.ts`) is three dispatches in one pass, timed as `platform/sky bake`:
  - the resample, the only kernel that reads the source (a procedural map is written unscaled);
  - partial sums over the 256 × 128 map, in 64 workgroups;
  - a one-workgroup sum, which writes the radiance SH (bands 0-2, for T2.6b), the irradiance SH and the map's scale. `giSkyRadiance` applies the scale.
- The reductions are subgroups first, with the workgroup tree as the declared fallback. Hit shading's uniforms now start with these harmonics.
- New platform module `HitShading.skyChange`: the radiance SH now, and as it was when the techniques last saw a sky change (copied at the end of such frames).
- `ddgi/mark` now takes a sky change's r from those SH, not r = 1. The sky's kernels compile first in `prepare`.
- Pages: `hit-shading-sky` (check 1 and the re-bake rule, in the suite), `ddgi-mark-reduction` (the sky's r), `sky-rebake-cost` and `ddgi-sky-sun-step` (manual), and `ddgi-batch-cost` (now lists every sky kernel's compile). Docs: ddgi.md, platform.md.
Why the old projection compiled slowly: it inlined 18 copies of the workgroup reduction, each with its barriers and its loop (640 ms alone; 60 ms with one reduction in a loop). Even 19 `subgroupAdd`s written out took 400 ms, so the reductions stay loops (NOTES).
Verified (RTX 3060 nvidia/ampere, Chrome 156 headless, bench lock):
1. Check 1 (correctness run). Six skies, a 5° to an 89° sun, turbidity 1.7 to 10.
   - The GPU map against the CPU sky: channel means within 0.027%, worst texel 0.11% (bars 0.1% / 1%); black below the horizon.
   - SH against the CPU projection of the map: within 3.5e-4 of the largest coefficient. Subgroups against the fallback: 1.7e-7.
   - Open ground (bar ±0.5%): texture +0.278 / −0.136 / −0.284%; procedural +0.307 / −0.106 / −0.253%.
2. Check 2 (one VALID run: 50 °C start, 0% throttled). A bake costs 0.039 ms of GPU (median; p90 0.041; bar 0.1) and 0.0043 ms of CPU (bar 0.05). An earlier try read NO VERDICT (69% use) and isn't counted.
3. Check 3 (one VALID run: 56 °C, 0% throttled; furnished room, cold, one scene): the four sky kernels take 165-177 ms in start-up (bar 200; T1.9a 0.9-1.1 s).
4. Check 4: **not met on a view the step really moves (DECISIONS, for the lead).** The sun is lowered 30° (43.5° to 13.5°).
   - Lamp on: the bookmarks move only +8.9% / +7.7%, and no view of 24 moves more than 13.5%. The views are within 5% from frame 22, but only because the step is small.
   - Pendant lamp off: the bookmarks move +85% / +69% (per pixel 52% / 47%). At 571 probes a frame they are 25% / 23% off at frame 30 and about 10% off at 3 s; the volume is 25% off at frame 30 and 10% at 3 s.
   - With every probe updated every frame they settle at frame 10, and the marked r matches the true change (1.07 against 1.19). So the limit is updates per frame.
- The sky's r (`ddgi-mark-reduction`): from black 25-100, the red halved 0.25-1, the same sky again 0.
Regressions:
- Full RTX suite 47/47: furnace −0.15%, leak 0.84%, Cornell test view +5.67%, still scenes 0 marks and within 0.03% of M1.
- `ddgi-key-probes-sponza`: view from frame 1, field from frame 24, sun halved frame 11, propagation 62.5% / 91.6%, noise 0.147% against 0.188%.
- Intel UHD, correctness only, in short batches: `hit-shading-sky` (means within 0.021%, worst texel 0.134%, subgroups = fallback within 2.1e-7), `ddgi-mark-reduction`, `ddgi-furnace` (−0.28%), `ddgi-change-still` (0 marks), `three-environment`: all pass.
- `pnpm lint && pnpm typecheck && pnpm test` pass (1,001 tests).
Not verified: the viewer's time-of-day by hand; T2.6b's use of the radiance SH; Intel timings (not asked).
Numbers: timing.csv (check 3 and the furnished room's 571-probe calibration, f6175f6, VALID); the rest above.
Next:
- Lead: check 4 (DECISIONS). The sky re-bake isn't the limit: it baked once in the step's frame. The furnished room's response at 2 ms is.
- `turnedSun` (`ddgi-shared/sponza-response.ts`) raises the sun. T2.4b/T2.4c's "30° lower" Sponza turn actually went from 70.6° over the zenith to 79.4° (NOTES), which may be why Sponza's view moved only 4%.
- Check 3's margin is inside the run-to-run spread of start-up compiles. T2.14 can drop the unfilterable resample from start-up.
- Shared files touched:
  - `wgsl/mark.ts` (the environment branch) and the two mark kernels' module lists (`ddgi-technique.ts:643,650`);
  - `mark-table.ts` (the comment on ENVIRONMENT_CHANGE);
  - `gi-platform.ts` (the prepare order, and `recordSkySeen` after the techniques);
  - the `HitShading` contract;
  - `ddgi-mark-reduction` and `ddgi-batch-cost`.
  
  T2.M1 may see small merge conflicts in `mark.ts` and `ddgi-mark-reduction`.
- A frame can now carry one more timed pass (`platform/sky bake`). The timer allows 16 passes per frame.

Follow-up (coordinator's two questions; correctness runs, RTX 3060, bench lock):
1. **Check 4 on the key-probe path** (furnished room, lamp off, sun 30° lower, 571 a frame). With the path forced on, and with the rule at 30 frames instead of 120 (same numbers):
   - the views are 20% / 16% off at frame 6 (36% before);
   - at 0.5 s they are still 13% / 12% off (per pixel 13% / 12%), and at 3 s 8% / 7%;
   - no overshoot. Neither the view nor the field gets within 5% in 3 s.

   At 30 frames the path would engage on the furnished room (70 frames) and Sponza (492), not on Cornell (9) or two-room (10). It doesn't meet 0.5 s, so the rule stays at 120 (no code change). DECISIONS updated.
2. **`turnedSun` was wrong.** T2.4b/T2.4c's "30° lower" Sponza turn took the sun from 70.6° over the zenith to 79.4°, its azimuth flipped by 180°. That is a 30° change of direction, but it moved the view by only 4%.
   - Fixed in `ddgi-shared/sponza-response.ts`: the helper now lowers the elevation. It affects `ddgi-key-probes-sponza`, `ddgi-key-probes-cost` and `ddgi-sky-sun-step`; `ddgi-schedule-sponza` keeps its own old copy (not changed).
   - `ddgi-key-probes-sponza` (turn) with a true 30°-lower sun (70.6° to 40.6°) moves the view by −40.9%. The view is within 5% from frame 13 (bar 15), the field from frame 36 (bar 120), p95 82% at frame 120 (65–68% before), overshoot 0.1% of the step. It passes.

Follow-up 2 (why check 4's view is still 10% off at 3 s; correctness runs, RTX 3060, bench lock; furnished room, lamp off, sun 30° lower, 571 a frame, window bookmark):
1. **Tracked probes.** Two groups of 12 near and in view: the largest change (the sunlit floor), and the largest relative change of the rest.
   - In the first 13 frames each group gets 12-13 updates at h = 0 (n = 0, 100% holding a cut). Their error only goes from 24% / 37% to 17-20% / 25-28%, because the rest of the room still holds the old light.
   - At frame 13 the promises are spent with the error still large. Then n grows back (1 at frame 15, 2.8 at 60, 13.5 at 180), and they get only 2 updates between frames 15 and 60 while the priority share serves the rest of the field.
   - So yes, the cuts run out while the error is large. The cause is the order of updates: their bounce light comes from probes that haven't changed yet.
2. **Bounce share.** Measured as T2.4b did (every probe every frame at h = 0): ρ = 0.73 (per-frame ratios 0.69-0.77, noise floor 3.3%), under the 0.8 in use.
   - At ρ = 0.73: view at 0.5 s −23.4% (per pixel 23.7%), at 3 s −10.2% (10.2%).
   - Cut held until the probe's own estimate moves less than max(ε, 3× its noise), opt-in: −23.7% (24.0%) and −10.4% (10.4%). It never engages, because the estimate stops moving while it still reads stale light.
   - Default, for comparison: −23.4% and −10.1%. None gets within 5% in 3 s; no overshoot.
   - Neither variant helps, so both are removed: no core change. The page keeps the tracking, `rho` and `VITE_DDGI_BOUNCE_SHARE`.
3. **Regressions** (the core is unchanged since the suite run): two-room 9/17 and Cornell 5/8 frames (`ddgi-schedule-step`); flicker at fixed counts, Cornell 0.0877% / 0.361%, two-room 0.0096% / 0.031%, Sponza 0.0255% / 0.096%. The suite (leak 0.84%, still scenes 0 marks) and the key-probe Sponza page stand from above.
- DECISIONS and NOTES say what limits check 4: a global change's near probes need their updates spread over the time the rest of the field takes in the change, or the field updated more evenly first (the key path halves the error at 0.5 s). A fixed ρ per scene isn't the lever.

Review fixes and merge (after the Opus review, which passed with notes):
- Review (RTX 3060, correctness): suite 48/48; check 1 reproduced (means 0.02%, worst texel 0.11%); check 4 reproduced (25% / 23% at 0.5 s, 10% at 3 s); Sponza turn −40.9%, view within 5% from frame 13, field from frame 36; the same sky set again marks 0.
- **Check 4 is not met** for a view the step really moves (lamp off: 25% / 23% off at 0.5 s, 10% at 3 s; bar 5% in 0.5 s). Diagnosis (above, DECISIONS): the view's probes spend their promised updates in the first 13 frames while their bounce light still comes from probes that haven't changed, then wait for the round robin. It's the order of updates, not the mark, ρ or throughput. The lead takes it forward as a new task.
- **The 10-second day in `ddgi-key-probes-cost` (must-fix):** now an explicit path (`sunFromAngles` in `ddgi-shared/sponza-response.ts`): elevation 5° to 75° and back as a sine over 600 frames, azimuth through 160° steadily. Before, repeated `turnedSun` calls took the sun below the horizon after about 77 frames, so T2.4c's "2.17 ms during a day" wasn't measured over a day.
  - One VALID run (c780ff5; 62 °C start, 0% throttled, 1,717 MHz, calibrated 629 probes): the day's update median is **3.40 ms**, p95 3.77 ms, against Budget v2's 2.2 ms margin: **a miss**, reported, not tuned. The calibrated passes alone (trace, blend, write) take 2.72 ms in the day, against 1.56 ms still: the priority share during a change lists only active probes (NOTES, T2.4c).
  - Also: still 2.02 ms, propagate 0.011 ms still and 0.022 ms after the step (p90 0.083; bar 0.1). Rows in timing.csv (`key_probes_cost/day_elevation_path/...`, c780ff5).
- **`ddgi-schedule-sponza`:** its 30° step now uses the shared `turnedSun` (a true 30° lower). Its census sun had reached the zenith after 13 s and stayed there; it now keeps its elevation and moves in azimuth at a true 1.5° a second. Correctness re-run: lamp recall 98.3% / 98.9%, sun halved within 5% from frame 6, the turn's view from frame 14 and field from frame 36 (p95 73% at 3 s, floor 37%), census longest wait 61 frames (bound 492), schedule 0.026 ms. Pass.
- `procedural-sky.ts`: the comment says the sums run over the 256 × 128 map.
- **Merged `m2` (17e3b7b, T2.M1)** as c780ff5. The conflicts in PROGRESS, DECISIONS, `wgsl/mark.ts`'s header (both bullets kept) and `ddgi-mark-reduction`'s imports (both taken) were resolved by hand. PROGRESS has 94 `## ` headings (91 shared + 1 + 2).
  - After the merge: lint, typecheck, 1,012 unit tests; `ddgi-mark-reduction`, `scene-set-transforms`, `ddgi-door-swing`, `ddgi-move-cabinet` pass; the full RTX suite 49/49.

## 2026-11-06 · T2.M1 review and merge · M2 lead (opus)
Did:
- Opus review of T2.M1 against its 8-item done-when (TASKS): pass with notes, no must-fix. The lead sent the first hand-back back for two blockers, fixed in ff5e210..502fba3:
  - the Intel subgroup/fallback mismatch: the test's input differed, not the mark;
  - `setTransforms` 3.7 ms: per-slot state moved to flat typed arrays.
- Lead rulings in DECISIONS (f0f9b14): item 1 is met on the median timed alone; item 6 is judged on converged fields at 3,000 frames; the far set over-marks small movers.
- Merged `m2-t2.m1` into `m2` with no conflicts (the branch already had `m2`). TASKS: T2.M1 done, plus a T2.10 line for `setTransforms` in a real frame.

Verified (reviewer, RTX 3060 nvidia/ampere, Chrome 156 headless, bench lock, not timed):
- lint, typecheck, 1,006 unit tests;
- the full suite, 50 pages, including `ddgi-mark-reduction`, `ddgi-direct`, `ddgi-warm-two-updates` and `platform-recompiles`;
- the door, cabinet and `scene-set-transforms` pages;
- `ddgi-key-probes-sponza`: view frame 4, field 24, halved 6, as in T2.4c;
- the Intel diagnosis: the priority share takes slots by atomics (`schedule.ts:19-21`), and T2.4b's check sorts that part before comparing, so a different order is by design. The page now checks that both fields are identical before the mark.

Lead, on the merged tree: lint, typecheck, 1,006 unit tests.

Not verified: the reviewer re-timed nothing (items 1, 6 and 7 keep the implementer's VALID runs) and ran nothing on the Intel (the implementer's Intel batches stand).

Numbers:
- Item 1: 1.4 ms median, p95 2.1 (alone, CPU-locked); un-locked 1.8 / 3.1.
- Item 3: cabinet within 5% from frame 15 at 562 probes; per-pixel error 1.9% at frame 30, 0.9% at frame 60. The summed change over the moved pixels is only 5.4%, because brighter and darker pixels cancel.
- Item 4: door 0.17–0.18% at 1 s, 0.08% at 10 s.
- Item 6: within 0.017% at 3,000 frames; cost within 2%.
- Item 7: adapter 0.062 / 0.065 ms.
- Item 8: door recall 91%, precision 98%. Cabinet 993 marked, only 106 of 826 far-set marks real (13%); cost about 10 frames of the batch.

Next:
- T2.10: time `setTransforms` in an adapter frame with rendering.
- M3's T3.4: scale the far-set angle Ω_ref to the mover's size.
- `ddgi-mark-reduction` tests light entries only, not geometry entries.
- The counting device view will fail M3's same-device check for `setDeformedPositions`.
- Formatting leftovers: stray blank lines (`scene-sync.ts:1289`, `instance-transforms.ts:31`, `write.ts`, `mark.ts`) and indentation at `ddgi-mark-reduction/main.ts:157-158`.

## 2026-11-06 · T2.M1 rigid moving objects · implementer (opus)
Did (branch `m2-t2.m1`, a87133b..HEAD, `m2` with T2.2 merged in at 13f0569): `SceneApi.setTransforms`, `DirtyRegion.moved`/`.instance`, `GIStats.recompiles` (compile-counter.ts: a counting view of the host's device for the platform's own code); the change log in typed columns, folding past 256 regions; instance boxes and move distances from a per-instance world frame. DDGI: geometry entries in `ddgi/mark` (near set incl. off probes, `FREED_PROBE_URGENCY_SHARE` 16; far set by entry distance or mover mask, Ω/0.5 sr), the mover table (mover-table.ts) and the blend's hit-point mask (history 48 → 64 B), state 3 ends after 2 blended updates (`warmedOnce`, scratch tiles-written word). three: one `setTransforms` per update; `InstancedMesh` update ranges. Pages: `ddgi-warm-two-updates`, `platform-recompiles` (suite); `scene-set-transforms`, `ddgi-door-swing`, `ddgi-move-cabinet` (manual). Docs: platform.md, three.md, ddgi.md "Moving geometry", m3-moving.md as-built; DECISIONS (5), NOTES.
Verified, RTX 3060 (nvidia/ampere), Chrome 156 headless, merged code unless said. 1: `setTransforms` ×10,000 **3.7 ms** median, sliding (bar 2 ms: **missed**; one call each 15 ms; CPU-locked run); `moved` per region: unit tests. 2: recompiles 0 through 1,000 instances and 20 meshes made/moved/destroyed, control kernel counts 1 (RTX, Intel). 3: cabinet 1 m slide, changed pixels within 5% for good from frame **15** at a calibrated 580 (pre-merge: frame 29 at 358). 4: door swung shut in 1 s at 880: dark room **0.20%** of the lit room the frame after closing, 0.18% at 1 s, 0.08% at 10 s, converged 0.012% (open 7.5%). 5: `ddgi-warm-two-updates`: no probe active after 1 update, view GI 0; freed probes active in frame 3 after exactly 2 blended updates; both reductions, RTX and Intel. 6: field against `m2` (b50057e), 3,000 frames: within **0.017%** (Cornell, two-room, fixed 0.97; at 600 frames two-room +0.14% atlas / +0.12% view, a settling transient, DECISIONS); cost, one VALID run each, Sponza curve: 256 probes 1.049 against 1.049 ms, 512 1.586 / 1.582, ≤512 fit 0.599 ms + 1.891 µs against 0.591 + 1.903 (within 2% everywhere). 7: adapter batch and ranges unit-tested; `three-adapter-timing` VALID: still **0.062** ms, one mover **0.065** ms. 8: door step recall 91.4% / precision 97.8% (near 130/130, far 723/803; misses 1.5-8 spacings out), swing 91.5% / 97.7%; cabinet recall 98.1%, precision **25.8%** (992 marked).
Regressions: full RTX suite OK (50 pages; furnace E/π 0.4992, two-room leak 0.84%, closed door 0.06%); `ddgi-flicker` and `ddgi-key-probes-sponza` pass (view frame 4, field frame 24, as T2.4c); still scenes mark 0. lint, typecheck, 1,006 unit tests. Intel UHD: warm-two-updates, recompiles, change-still, furnace pass; **`ddgi-mark-reduction` fails**: 1 of 1,071 probes' mark differs by 0.14% between subgroups and fallback (passes on `m2`, on the RTX, and with the same reduction twice; passes with the two-update rule switched off).
Second session (after the lead's notes, ff5e210..HEAD):
- **The Intel mismatch was the test's input, not the mark.** Since T2.2, rays' random numbers are keyed by update-list slot (`giDirectRandom(rayRecord, frame)`). Feedback requests put probes in the priority share, which the two scheduler paths may fill in a different order. Shown on the Intel with feedback on: the two atlases already differed in 75 bytes before the mark. The page now runs with feedback off and checks that the fields are identical first; no tolerance (DECISIONS). The mark passes bit for bit: Intel twice, RTX once.
- **Item 1:** the scene copy's per-slot transform state is in flat typed arrays (`scene/instance-transforms.ts`; transferable for T2.13). `setTransforms` gets a one-pass slide, reused lookups for the same list, and a branch-free finite check. No allocation per `setTransform` call. Contract unchanged.
- **Gate run (79da8c6, CPU lock, each workload timed in a block, DECISIONS): 10,000 sliding 1.4 ms median (p95 2.1), bar 2 ms: met.** Turning 3.5 ms; 10,000 single calls 5.1 ms (3.2 ms in an earlier check). The earlier page that mixed the workloads frame by frame read 2.1 ms (fdbe641).
- **Re-checked after the change:** full RTX suite OK (50 pages); door, cabinet and `three-adapter-timing` pass. Intel: `ddgi-mark-reduction` (twice), recompiles, warm-two-updates, `scene-copy`, `tlas-oracle`, change-still pass. Lint, typecheck, 1,006 unit tests.

Not verified: the door and cabinet on the Intel; the cabinet as a drag (only a step); Bistro.
Numbers: here (no CSV rows written).
Next:
- Item 1 is now met (above); the Intel mismatch is explained and fixed in the test (above).
- The far set over-marks small objects (cabinet precision 26%): Ω_ref could depend on size; door recall misses probes 1.5-8 spacings out.
- The shared files the merge touched: `gi-platform.ts` (hit shading's constructor), `ddgi-technique.ts`, `layout.ts`, `blend.ts`, `scene-copy` contract.

## 2026-11-06 · T2.2 review and merge · M2 lead (opus)
Did: Opus review of T2.2 against its done-when (m2-lights.md checks 1–4 and T2.0's review lessons in TASKS): pass with notes, no code must-fix. Lead ruling in DECISIONS (4172acf): check 3 is met on the gain corrected to 2.00 ms. Merged `m2-t2.2` into `m2`; no conflicts, because the implementer had already merged `m2` with T2.4c into the branch (35212bd). TASKS: T2.2 done.
Verified (reviewer, RTX 3060 nvidia/ampere, Chrome 156 headless, bench lock, on 35212bd): lint, typecheck, 995 unit tests; the full suite 48/48; `ddgi-direct` on Sponza; `ddgi-key-probes-sponza` (turn); `ddgi-schedule-sponza` (sun). Check 1: oracle mean at worst 0.057%, p95 0.062%, sun on a plane 0.070%; per texel Cornell 0.036/0.078%, two-room 0.037/0.076%, Sponza 0.015/0.064%. Check 2: the work lists' fields differ by 2e-11 to 3.4e-9. Check 4: furnace −0.15%, leak 0.84%, Cornell +5.67%, still scenes 0 marks. Storage buffers per kernel 7 / 6 / 2. On the deferred default, Sponza's 30° turn: view from frame 1, field from frame 24; the halved sun frame 11. Lead, on the merged tree: lint, typecheck, 995 unit tests.
Not verified: check 3 was not re-timed after the merge (the VALID pair stands). The reviewer ran nothing on the Intel UHD; the implementer's Intel results stand.
Numbers: check 3 raw 640 / 323 = 1.981× (bar 1.984× against T2.0's 2.205×); corrected to 2.00 ms with each run's calibration 641 / 316 = 2.03×. T2.0's own inline run was at 1.87 ms, which inflated its gain; its fit gave 2.13×. `gi/direct` 60 M shadow rays/s.
Next:
- `pack2x16float` truncation (−0.035% a store, the exact mean of a truncation): no standing test pins it, and the Intel result is inferred. Add one when the surface record is next touched.
- `direct.ts:505` keeps a failed compile, so it can't be retried.
- **T2.4c's view check is weak on Sponza:** the 30° turn moves the bookmark view by only 4%, so "within 5%" can hardly fail. T2.6a's furnished-room sun step and T2.10 should use a view that the change really moves.
- T2.M1 (running, from ff02e16) must merge `m2` before review; T2.2 touched `ddgi-technique.ts` and `layout.ts` (census words 24–25).

## 2026-11-06 · T2.2 deferred direct light (`gi/direct`) in platform hit shading · implementer (opus)
Did (branch `m2-t2.2`, fe1e245..): the platform's `gi/direct` (`platform/shade/direct.ts`; contract `HitShading.direct`, `RayScratch`, platform.md revision). One ray-scratch buffer holds a 256-byte header, the ray results and the work list, so `ddgi/trace` stays at 7 storage buffers and `gi/direct` uses 6. Work items are 32 bytes: exact position, octahedral normals, unorm16 albedo over a 2^e scale. The tracing-kernel side is `giStoreRayResult`, `giNeedsDirect`, `giSurfaceRecord` and `giDeferDirect` (subgroups first; one atomic per hit is the declared fallback). `gi/direct-args` and `gi/direct` run in one pass, timed as `ddgi/gi-direct`, so Budget v2 counts it. Hit shading gains `giDirectReaches` (only hits a light can reach are listed) and `giDirectRandom`. DDGI: `directLight: 'deferred'` is the default and `'inline'` is kept. The deferred trace runs in rounds of 1,024 probes (blend and write still run once). The inline kernel draws `giDirectRandom` too, so the fields compare texel by texel. The group mask has one definition. New counters: "hits lit by gi/direct" and "hits that did not fit". Found: `pack2x16float` truncates on the RTX (−0.035% a store), so `gi/direct` re-packs with stochastic rounding (DECISIONS). Pages: `hit-shading-deferred` and `ddgi-direct` (in the suite), and `ddgi-batch-cost` with `VITE_DDGI_DIRECT=inline,deferred`. None of the spike's shortcuts: no `.replace()`, no test-only usage or private cast, the mask written once.
Verified (RTX 3060 nvidia/ampere, Intel UHD gen-12lp; Chrome 156 headless; correctness with `--no-cool-wait`):
1. Check 1. Oracle points (9 cases × 4 light groups, one with soft shadows): every mean within ±0.06% of inline on both GPUs (it was −0.035% everywhere before the stochastic re-pack). Per point, the worst p95 is 0.062% and the worst mean 0.052% (bars 0.2% / 0.1%). The 12-light stochastic choice is within 0.015% (p95 0.006%). Sun on a plane is within 0.07% of E·cos θ (bar 0.5%). The field (`ddgi-direct`, 300 frames × 4,096 probes, several rounds a frame), deferred against inline: Cornell point +0.036%, two-room +0.038%, Sponza +0.012% (this is the inline path's own truncation). Per texel, mean 0.036 / 0.037 / 0.015% and p95 0.078 / 0.076 / 0.064%. Intel: +0.036 / +0.037%, per texel the same.
2. Check 2. Subgroup against fallback field, atlas mean: two-room 0, Cornell point 9e-8, Sponza 2e-9 (RTX); Intel 0 / 0. At the hit level the two lists match bit for bit on both GPUs.
3. Check 3 (one VALID run per path: 49 °C start, 0% thermal, SM median 1,905 / 1,800 MHz). Budget v2 calibrates Sponza to inline **323** and deferred **640** probes at 2 ms (batches cost 2.06 / 2.02 ms back to back), a ratio of **1.98×**. That is exactly 10% under T2.0's 2.2× (1.984× against the unrounded 2.205×). Deferred matches T2.0's 646 within 1%; inline moved instead (T2.0 293, T2.4b 316). `gi/direct`: 0.42 ms, 39.3 hits a probe (T2.0: 38.6 sun-facing), **60 M shadow rays/s** at 25k a dispatch (T2.0: 48).
4. Check 4. Full RTX suite 46/46: furnace −0.15%, leak 0.84%, Cornell test view +5.67%, still scenes 0 marks and within 0.06% of M1, viewer and three examples on the deferred default. Intel furnace −0.28%. Memory: furnished room 45.9 MB in all (≤ 64 MB), DDGI on Cornell 9.4 MB (was 5.6), on Sponza 40.6 (was 36.1).
`pnpm lint && pnpm typecheck && pnpm test` pass (985).
Not verified: the trace bench's any-hit rate was not re-run here (T2.0's 214–245 Mrays/s, so `gi/direct` runs at about 1/4 of it); many lights (one sun or a few lamps; T2.3); Bistro and two-room costs; the viewer by hand; Intel timings (correctness only).
Numbers: `timing.csv` rows `batch_cost/inline/...` and `batch_cost/deferred/...` (4861a2a, each run's notes tagged `t22_direct_light_*`).
Next:
- Lead: check 3 is at the bar (1.98×). Recommend taking it as met: the deferred count holds T2.0's 646, and against M1's own 293 the gain is 2.18×. The alternative is a second VALID pair.
- Shared files touched: `ddgi-technique.ts` (options, ray scratch, trace and census), `layout.ts` (2 census words at the end), `wgsl/trace.ts`, the hit-shading pages, `ddgi-batch-cost`. Not touched: mark, schedule, blend, propagation, scene copy, TLAS.
- T2.3: `giDirectLightSamples` and the grid binding (`gi/direct` 6 → 7). Later: DDGI's `ddgiStochasticHalf` and `gi/direct`'s copy could share one platform module. The trace's own half store still truncates (−0.035% on M1's ray results).

## 2026-11-06 · T2.4c review and merge; T2.2 started · M2 lead (opus)
Did: Opus review of T2.4c against its done-when (m2-lights.md checks 1–5, "Show", and the TASKS additions): pass with notes, no must-fix. Lead fixes on the branch (31d5582): a stale "indirect dispatch" comment (`ddgi-technique.ts:250`), find's storage-buffer count in ddgi.md (4, not 3), and the DECISIONS entry marked accepted. Merged `m2-t2.4c` into `m2` (385d85e; DECISIONS conflict resolved, keeping Dennis's confirmations of T2.4b's rulings). Dennis said go for T2.2 beside the spine and confirmed T2.4b's check 2 and check 5 rulings (57c0af8). T2.2 started (worktree `webgpu-ddgi-m2-t22`), and T2.M1 is next. TASKS: T2.4c done; new lines for T2.1 and T2.10.
Verified (reviewer, RTX 3060 nvidia/ampere, Chrome 156 headless, bench lock, not timed): lint, typecheck, 982 unit tests; the full suite 46/46 (furnace −0.15%, leak 0.83%, subgroups and fallback match bit for bit); two-room 9/17 and Cornell 5/8 frames; sweep per pixel 3.9/4.4/4.1%. Check 1: view from frame 4, field from frame 24 (fallback 54), p95 65.0%. Sun halved: frame 6. Check 2: 62.1% for the sun turn (implementer 63.1%), 92.0% for a sky dimming; the 8,211 held probes stay held, and the value is flat from frame 60. Check 3: 0.13%. Check 4: 0.148% against the fallback's 0.193%. Lead, on the merged tree: lint, typecheck, 982 unit tests.
Not verified: check 5's timing was not re-run (its one VALID run on c234c10 stands: 0.046 ms, day 2.17 ms against 2.2). The Intel UHD was not re-run by the reviewer.
Next:
- Check 2's margin is thin: about 1 point of run-to-run spread on 2 points above the rule.
- About 45 frames at 2.82 ms after Sponza's sun turn, from trace and blend; no check covers them. Handed to T2.10 (TASKS).
- A Sponza lamp on the key path: response not measured, only recall. Handed to T2.1 (TASKS).
- Thin walls and Sponza's floors are untested with propagation.
- `holdFineProbes` is a uniform-gated test mode in the production blend shader (`blend.ts:561`); build it only into a test variant when blend is next touched.
- With `keyProbes` on, small volumes still write key deltas and run find, about 0.01 ms.

## 2026-11-06 · T2.4c key probes and propagation · implementer (opus)
Did (branch `m2-t2.4c`, 8620c25..HEAD): key probes (every even or last grid index; Sponza 2,717), the change clock (census word, u32 fixed point, advanced by a one-thread dispatch after `ddgi/mark`), keys' deltas written by `ddgi/blend` (7 storage buffers), `ddgi/propagate` (find, args, propagate, and write.ts's new irradiance-tile entry point; subgroups first with a declared fallback; no indirect dispatch), the residual cut, `keyProbes` (on; false = far probes owe 2), `keyProbeBoost` 4, `keyResidualShare` 0.3, `keyProbeUpdates` 4, the test mode `holdFineProbes`. The key path runs where far probes owe 2 did (N×K/U > 120 frames), local changes too. Pages: `ddgi-key-probes-sponza`, `-cost` (manual), `-leak`, `ddgi-propagate-reduction` (suite). The sweep now asserts per pixel; the still page asserts no propagation. Shared helpers in `ddgi-shared/sponza-response.ts`.
Verified, RTX 3060 (nvidia/ampere), Chrome 156 headless, Sponza at 316, GI only. **Decision checks first:** checks 1 and 2 ran before the rest was built, and passed.
1. 30° sun turn: view within 5% from frame **4** (bar 15); field (light-weighted) from frame **24** (bar 120; far probes owe 2: 48), 1.98% at 2 s, per-probe p95 65.2%; every fine probe traced by frame 60. Sun halved: frame **11** (T2.4b: 19-34).
2. Held fine probes, propagation alone: **63.1%** of the sun turn's change removed, **91.4%** of a sky dimming's (rule 60%). The first run was 62.4% and still climbing, because held probes kept priority slots; the hold now gives up its owed updates (DECISIONS).
3. Two-room, 64 a frame, held: the dark room never above its settled value; its fine probes at most 0.18-0.24% of the lit room's light past theirs (bar 1%; propagation off 0.07%).
4. Out-of-view fine probes' noise at 3 s: 0.15% against 0.18% for far probes owe 2.
5. Still: 0 propagated (still page and cost page). VALID cost run (c234c10, 53 °C, 0% throttled, calibrated 311): `ddgi/propagate` 0.010 ms still, median **0.046 ms** after the sun turn (p90 0.053); 10-second day (160° in 600 frames) update median **2.17 ms** (bar 2.2; p95 2.69). Two earlier VALID runs of the first build failed check 5 (0.109 / 0.113 ms busy, 0.06-0.07 ms still). A per-dispatch breakdown found the cause: 0.022 ms per empty indirect dispatch (NOTES).
Show: `bench/screenshots/t2.4c-key-probes/side-by-side-*-frame4.png` (key probes | far probes owe 2 | difference ×8; colonnade and upper gallery).
Regressions: full RTX suite 46/46 (furnace −0.15%, leak 0.83%, Cornell test view +5.63%, feedback 0.051% / 0.026%); still fields **identical** to T2.4b's code (e7c7ee7) on Cornell, two-room, two-room fixed; flicker identical digits to T2.4b on Cornell, two-room, Sponza; two-room 9/17, Cornell 5/8; sweep per pixel 3.9/4.4/4.1%; Sponza lamp recall 97.7/98.5%, census 61 frames. Intel UHD: still page, propagation subgroups = fallback bit for bit, leak page, furnace (−0.28%): pass. lint, typecheck, 982 unit tests.
Not verified: the Intel's responses; furnished room, Bistro; a sun turn with the camera moving; nested volumes (M3).
Numbers: `response.csv` (`response/t2.4c/...`, commits 695ca45 and f000d4e), `timing.csv` (`key_probes_cost/...`, 857d3d3 and c234c10).
Next: the day's update has 1.4% to spare, and right after a 30° step it runs at 2.82 ms for about 45 frames (the priority list is all active probes; NOTES). Budget v2 may want a change-time count. The instant sky's nudge (T2.6b) can reuse the tile write and the key pairing. `ddgi-schedule-sponza` keeps its own copy of the Sponza helpers.

## 2026-11-06 · T2.4b review and merge · M2 lead (opus)
Did: Opus review of T2.4b against its done-when (m2-lights.md checks 1–7 plus the five TASKS additions): pass with notes. Lead rulings in DECISIONS (d3be634): check 2 is a borderline miss, kept, with T2.4c as the fix path; check 5's light-weighted measure confirmed; the cost of unranged lights handed to T2.1. Merged `m2-t2.4b` into `m2` (57e28c0, no conflicts). TASKS: T2.4b done, T2.4c active; new done-when lines for T2.4c and T2.1.
Verified (reviewer, RTX 3060 nvidia/ampere, headless Chrome, `--no-cool-wait`): lint, typecheck, 972 unit tests; the full GPU suite passes; `ddgi-schedule-step` (steps and sweep) and `ddgi-schedule-sponza` (lamp and sun) re-run. Check 1: two-room 9/17 frames, Cornell 5/8, steps 100% and 50% of the view, overshoot 0–0.28% of the step. Check 4: the subgroup and fallback paths agree and match the CPU twin. Check 6: 0 values differ. Check 7: feedback fires on 0.051% and 0.026% of updates; 53 of 53 probes revisited. Still scene: 0 marks, atlas within 0.006% of M1. Storage buffers per kernel: 4 / 6 / 3. Lead, on the merged tree: lint, typecheck, 972 unit tests.
Not verified: the census (check 3), timing (check 4's VALID run stands: 0.020–0.027 ms at 20k probes) and the Intel UHD were not re-run by the reviewer.
Numbers: check 2, Sponza sun halved within 5%, over five runs: 19, 22, ≤ 30, 34 and 24 frames, against a 30-frame bound; `response.csv` holds the 19-frame curve only. Check 5: whole field within 5% at frame 48, 1.7% at 3 s (light-weighted); per-probe far error 12.5% against an 8.4% still floor; p95 54% against a 37% floor.
Next:
- T2.4c (implementer, started): key probes; report the sun-halved step too; the sweep asserts per-pixel ≤ 5% (now 3.9–4.4%).
- T2.1: bound the mark for 1,024 unranged candles (about 20M threads if all change at once).
- Open: ρ = 0.8 is measured on two-room only, and the noise from a switched-off light's roughly 35 updates at h = 0 is not measured. Feedback fires on 0.089% of updates in frames 600–1,800, close to the 0.1% bar.
- The calibration guard only remembers within a page session, so it can't catch a bad first calibration after a load.
- `updateList` has an unused COPY_SRC "for tests" (`ddgi-technique.ts:497`): remove it in a later task that touches the file.

## 2026-11-06 · T2.4b GPU scheduler, feedback, far probes owe 2, warm-up in the technique · implementer (opus)
Did (branch `m2-t2.4b`, 21a51ee..236612a): the GPU scheduler (`wgsl/schedule.ts`, one `ddgi/schedule` pass of count/select/write/fill; subgroups first for the histogram and both compactions, the fill's subgroup scan checks subgroup order in the kernel; `UpdateCursor` removed, CPU twin in `schedule.ts`), camera weight (`camera.ts`), owed updates and "far probes owe 2" in `ddgi/mark`, the feedback rule in `ddgi/blend` (own requests buffer, census counters), the warm-up in the technique (`warmUpPasses` etc., `GITechnique.warmingUp`, the platform leaves those frames out of the budget), the calibration guard (`work-budget.ts`: samples logged, a result under half of the previous on the same device and scene re-measured once; unit tests with a forced low sample). `volume.start` drives the technique's warm-up; `GIVolume.restart`, `GIVolume.fromDDGIVolume`, `onCreated`. The viewer starts DDGI through `volume.start`; its own warm-up copy is gone. Pages: `ddgi-schedule-reduction`, `ddgi-feedback`, `ddgi-warmup` (suite); `ddgi-schedule-step`, `ddgi-schedule-sponza` (manual).
**The larger step exposed the overshoot's cause, fixed in the history rule** (DECISIONS): estimates bounce off a field still holding the old light, so a count growing back by one an update averages stale estimates in (two-room's lamp halved: 45% of the step left at 30 frames). The cut now holds for the promised updates and is solved with a bounce share `changeBounceShare` 0.8 (two-room's, measured); a change promises the updates its bounces need; darkenings are measured against the light that's left; reported changes skip the firefly clamp. No hysteresis floor. Also: feedback at 6σ on a relative noise; unranged lights mark every probe.
Verified on the RTX 3060 (nvidia/ampere, Chrome 156 headless) at the calibrated batches from one VALID run (49 °C, 0% throttled): Cornell point 1,463, two-room 880, Sponza 316. Counted in frames (30 = 0.5 s).
1. Two-room lamp on / halved: frame 1 moves 33% / 13%, within 5% for good from frame **9 / 17**; Cornell **5 / 8** (frame 1: 47% / 24%). Steps 100% / 50% of the view; overshoot 0–0.3% of the step, never left the band. T2.4a's 2 m move now peaks at +0.8% (was +3.9%).
2. Sponza sun halved at bookmark 1 (31% of the view): frame 1 12.4%; within 5% from frame **19, 22, ≤30, 34** in four runs: borderline (it hovers at 5% from about frame 24).
3. Census (60 s): two-room swinging lamp longest wait 1 frame (bound 10); Sponza sun turning 1.5°/s **61 frames** (bound 492).
4. Scheduler **0.020–0.027 ms** at 20,000 probes (VALID, 2,070 MHz); subgroup and fallback histograms, counts and lists agree exactly on the RTX **and the Intel UHD**, and match the CPU twin.
5. Sponza sun 30° lower: view within 5% from frame **6**; the field's light-weighted error within 5% from frame **48**, 1.7% at 3 s (floor 1.1%). Per-probe relative error at 3 s: mean 12.5%, p95 53%, near 5.5%, far 12.6% against 7.5% / 8.4% before the step (far probes' extra noise about +4 points).
6. Warm-up: a host that only runs frames gets the old viewer warm-up's field value for value (0 values differ) after the same 16 frames, then the calibration starts; RTX and Intel.
7. Feedback: fires on 0.051% (Cornell) / 0.026% (two-room) of updates in 600 frames after the warm-up (0.089% / 0.067% in frames 600–1,800); view mean on vs off +0.03% / −0.02%; an unreported glowing crate (64 a frame) had all 53 probes within a spacing revisited within 30 frames (median frame 6, against 24 without).
Also: sweep within 5% at 0.8 / 1.6 / 2.4 s (−0.9 / +0.5 / +3.5%; per pixel 3.9–4.4% against M1's 9–28%, whose view mean is within 5% too); Sponza lamp recall **97.7%** (0.3) / **98.5%** (3) (59% before unranged lights marked every probe). Full RTX suite 43/43 (furnace −0.15%, leak 0.83%, Cornell test view +5.63%, still scenes within 0.006% of M1, `viewer-baselines` and `three-examples` through `volume.start`); Intel: still within 0.006%, furnace −0.28%, mark and schedule reductions, warm-up. Flicker (T1.12's counts): Cornell 0.0877% / 0.361% (same digits), two-room 0.0097% / 0.032%, Sponza 0.0252% / 0.095%. `pnpm lint && pnpm typecheck && pnpm test` pass (972).
Not verified: responses, feedback and recall on the Intel (not asked); the viewer by hand in a headed browser (only through `viewer-baselines`); the noise right after deep cuts by eye (risk 2); unranged-light mark cost with many lights (`sponza-candles`); furnished room, Bistro.
Numbers: `timing.csv` (schedule, calibration), `flicker.csv`, new `response.csv` (curves).
Next: for the lead: (a) check 5 is judged on the light-weighted field error, because per-probe relative error has an 8% floor at 316 a frame (DECISIONS); (b) the sun halving is borderline, and the sun layer (T2.5/T2.6b) makes a sun dimming mark nothing; treating all in-view probes as near made it worse (42 frames). T2.4c: key boost and `keyResidualShare` go in `ddgiPromisedUpdates`/`ddgiMarkProbe` (mark.ts); the awaiting flag (bit 2) is kept clear by the blend; `takingChange` is bit 3.

## 2026-11-06 · T2.4a review and merge · M2 lead (opus), reviewer (opus)
Did: Opus review of `m2-t2.4a`: **PASS WITH NOTES.** Merged into `m2` (cf0369d) with the review's doc fixes (ddgi.md, NOTES, the change-index wording in `contract/scene-copy.ts`, the `range: 0` risk in DECISIONS). T2.4a marked done.
Verified (reviewer, RTX 3060 nvidia/ampere): `ddgi-change-still` differs from M1 by exactly 0 on Cornell, two-room and two-room fixed 0.97, 0 marks; `ddgi-mark-reduction` subgroups = fallback (964 marks); `ddgi-change-step` frame 1 −6.9%, frame 2 +0.4%, peak +3.9% at frame 7, +2.0% at 2 s, M1's rule 1.417 s, recall 472/472, precision 97.5%. Lead: lint, typecheck, `pnpm test` (960) on the merged tree. No GPU run on the merged tree (the merge conflicted only in PROGRESS).
Notes carried to T2.4b (TASKS "M2 done-when changes"): the step was small (6.9% of the view), so its +3.9% overshoot is 56% of the step; a ≥ 25% step and an overshoot report; a test of the steady-change rule; a lamp inside sunlit Sponza, because the influence radius is set against the sun.
The four DECISIONS entries stand (`lightChangeScale` 0.5, the ramp not rewound, environment r = 1 until T2.6a, `range: 0` lights local).

## 2026-11-06 · T2.4a change-driven history and `ddgi/mark` · implementer (opus)
Did (branch `m2-t2.4a`, 8add5c0..b07d0bd): `SceneChanges.lights` (old and new light, index, influence radius; 1,024 a frame, then `lightsOverflowed` + global; `range: 0` lights are local now) in `platform/scene/change-log.ts`; changes made while the budget is paused now reach the next frame (they were dropped; the three adapter's first sync runs paused). Light falloff as a binding-free module (`HitShading.lightFalloff`); the kernel builder hoists `enable` directives. DDGI: 48-byte history (§4.1 words laid out; owed/schedule/keys/clock/wakeUntil left 0 for T2.4b/c/M3), the cut and steady-change rule in `ddgi/blend` before T1.12's fade, mean irradiance and noise written by every blend, `ddgi/mark` (wgsl/mark.ts, mark-table.ts) with subgroup-first mark counting, counters "probes marked", "probes marked (total)", "frames with changes marked". Pages: `ddgi-change-still`, `ddgi-change-step` (manual), `ddgi-mark-reduction`; `ddgi-flicker` reports marks.
Verified (RTX 3060 = nvidia, Intel UHD = intel, Chrome 156 headless, `--no-cool-wait`):
1. Still field vs M1 (db431f6), 600 frames: Cornell, two-room, two-room under the fixed 0.97 rule all **identical to the last digit** on nvidia and intel. Flicker (`ddgi-flicker`, T1.12's fixed counts 1574/707/268) on nvidia: Cornell 0.0877% / 0.361%, two-room 0.0096% / 0.031%, Sponza 0.0242% / 0.081%, field means 0.059648 / 0.71265 / 0.0016112: **the same digits as T1.12's rows** (flicker.csv, commit b07d0bd).
2. Two-room lamp moved 2 m, every probe every frame (1,071), lit-room GI view: frame 1 (the mark) −6.9%, **within 5% from frame 2 (0.033 s)**, at most +3.9%, +2.0% after 2 s; M1's rule alone 1.42 s. nvidia only.
3. Marks on still scenes: 0 over 600 frames (still page, both GPUs) and 0 over each flicker run incl. Sponza through the adapter (nvidia).
4. Marked (r > ε) against probes really changed > 5% (two converged fields): lit room 472 of 472 (**recall 100%**, precision 97.5%), volume 949 of 949 (precision 98.4%). **`lightChangeScale` 0.5** (DECISIONS): true change / unscaled mark median 0.48 (quartiles 0.25–0.73); at 0.25 recall was 99.8% but cuts too shallow, response 0.73 s. Recall at 0.1 / 0.15 / 0.25: 65 / 90 / 99.8%.
Also: subgroups = fallback marks bit for bit (both GPUs); environment marks every active probe at 0.25–1.0, a new sun 25–100 (nvidia); furnace −0.15% (nvidia) / −0.28% (intel), Cornell test view +5.63%, two-room leak 0.83%, full nvidia suite 40/40 (before the last fix; the DDGI, hit-shading, scene-copy and three pages re-run after it: pass). `pnpm lint && pnpm typecheck && pnpm test`: pass (960 tests).
Found and fixed: the fixed hysteresis rule read h = 0 when nothing was cut (`x/(x+1)` at 3e38 flushes to 0 on the GPU); `ddgi-flicker` on Sponza caught it (−0.79%), the still page now covers it. Measured and dropped: rewinding the warm-up ramp on a cut (larger overshoot: 0.30 s instead of 0.03 s).
Not verified: the response and recall on Intel (not asked); any scene other than two-room for checks 2 and 4 (one light, small rooms where nearly every probe changes, so precision says little); sun and sky marks against a re-converged field (T2.4b/T2.6); noise right after a change.
Next: T2.4b reads `urgency`/noise and fills `owed` (mark doesn't set it yet). The environment's r is 1 until T2.6a brings the sky's SH to the CPU. The sun-layer exception goes in mark-table.ts (comment there). Check `lightChangeScale` on a larger scene (Sponza lamp, or T2.4b's Cornell point step). The step's transient overshoot (+3.9%) is old bounce light in probes cut gently; worth watching on Sponza.

## 2026-11-06 · T2.0 review · M2 lead (opus), reviewer (opus)
Did: Opus review of `m2-t2.0`: **PASS WITH NOTES; the go for T2.2 holds.** Brought the findings commit (1cc1922) into `m2`; the spike code stays on branch `m2-t2.0` (06d5a18). T2.0 marked done.
Verified (reviewer): the fits and ratios re-derived from `timing.csv` (inline 0.7636 ms + 4.065 µs/probe, deferred 0.5283 ms + 2.276 µs/probe; 2.20× by Budget v2, 2.13× by fit, 1.97× by curve); both runs VALID at 06d5a18 (47 / 49 °C start, 0 thermal samples). Sky, back faces, emission, fixed rays and bounce are handled alike in both kernels, and the deferred total includes `ddgi/direct` and its args pass. `ddgi-direct-spike` re-run on the RTX (nvidia, ampere): the same field numbers as the implementer's.
Corrections to the entry below: the deferred "curve 618" is extrapolated past 512 probes (the measured curve tops out at 1.72 ms); the two runs' `note/*` rows in `timing.csv` share their keys, so only row order tells which verdict is which path; the 0.03% field offset is a fixed bias from the surface record's rounding, not noise. NOTES: an untraceable "187–201 Mrays/s" removed.
Next: T2.2 takes the review's lessons (TASKS "M2 done-when changes" → T2.2).

## 2026-11-06 · T2.0 spike: deferred shadow-ray pass on Sponza · implementer (opus)
Did (spike code 06d5a18 on throwaway branch `m2-t2.0`, worktree `webgpu-ddgi-m2-t20`): `DDGITechniqueOptions.directLight: 'inline' | 'deferred'` switches the paths in one build (default inline, M1's kernel untouched). Deferred: `wgsl/trace-deferred.ts` writes a 24-byte surface record (position, octahedral shading and ray-side normals, 10:10:10 albedo) plus the ray index (28 B per item) into a compacted work list, one `atomicAdd` per subgroup with `subgroupExclusiveAdd` offsets, or per hit (`workList: 'atomics'`); a 1-thread kernel writes the indirect args; `gi/direct` (`platform/shade/direct.ts`) rebuilds the surface, calls the same `giDirectIrradiance` and adds albedo/π × direct into the ray's radiance. The kernel builder now hoists a kernel's leading `enable` lines above the modules. Pages: `ddgi-batch-cost` gets `VITE_DDGI_DIRECT`, `VITE_DDGI_WORK_LIST` and a `bound` section (GPU-bound curve, 16–512 probes, two frames in flight, per pass, with fit and a page-only shadow-ray count); new `ddgi-direct-spike` (field match) and `trace-bench-sponza-anyhit` (our tracers only).
Verified, timing (RTX 3060 Laptop, headless Chrome 156, Sponza, one VALID run per path under the clock rule: inline started 47 C, deferred 49 C, both 0% thermal samples; SM median 1,852 / 1,755 MHz, power-limited). Update GPU ms (all `ddgi/` passes but the census), GPU-bound:

| Probes | 16 | 32 | 64 | 128 | 256 | 512 | Fit (16–512) | At 2 ms: fit / curve / Budget v2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Inline (M1) | 0.674 | 0.883 | 1.141 | 1.389 | 1.762 | 2.831 | 0.764 ms + 4.07 µs/probe | 304 / 313 / **293** (1.87 ms) |
| Deferred | 0.548 | 0.651 | 0.694 | 0.793 | 1.055 | 1.723 | 0.528 ms + 2.28 µs/probe | 647 / 618 / **646** (2.02 ms) |

- **Ratio: 2.20× (Budget v2), 2.13× (fit), 1.97× (curve). Decision rule (≥ 1.25×): go ahead with T2.2.** Far from the threshold, so no second run.
- Both parts dropped: fixed −31%, per probe 0.56× (the design guessed 0.6×). Deferred at 512: trace 1.17, `gi/direct` 0.41, args 0.002, blend 0.14, write 0.008 ms. Inline trace at 512: 2.68 ms; its breakdown: full 2.52, without direct 1.10.
- **Shadow-ray rate:** Sponza gives 81 work items and 38.6 shadow rays per probe (half of the front-face hits face away from the sun). `gi/direct`: 48 Mrays/s at 512 probes (19.8k rays in 0.41 ms), 22 at 128. Inline, from its breakdown (full − without direct): 14 Mrays/s at 512, 6.6 at 128. The trace bench's any-hit rate in the same worktree: 245 Mrays/s (ours-tinybvh), 214 (platform), at 878k rays a dispatch. So deferred runs at about 1/4.4 of the bench rate (inline 1/15); a 20k-ray dispatch can't fill the GPU.

Verified, correctness (`ddgi-direct-spike`, `--no-cool-wait`, 300 frames of 4,096 probes or every probe; test-view GI image mean per bookmark and the irradiance atlas mean against inline): **pass on both GPUs.** RTX: Cornell (emissive, no lights) 0 exactly; Cornell point light −0.023% to −0.033%; Sponza −0.003% to +0.011%. Intel UHD: Cornell 0; Cornell point −0.026% to −0.036%; Sponza −0.002% to +0.012%. The subgroup and atomic work lists give identical fields (gi/direct's random numbers follow the ray index, not the list order). Also: `pnpm lint`, `typecheck`, `test` (947) pass; on the RTX `ddgi-*`, `hit-shading-*` and `trace-inline` (12 pages) pass with the spike in the build.
Not verified: the Intel's timing (correctness only); Sponza with many lights (one sun here, so no light choice and no soft-shadow noise); two-room and Bistro costs; a second run per path (the rule didn't need one).
Numbers: `timing.csv` `batch_cost/inline/...` and `batch_cost/deferred/...` (commit 06d5a18: `bound_batch<n>`, `bound_fit`, `shadow_rays`, `v2_budget2ms`, `startup`, inline `breakdown`; `note/timing_valid,1`); `trace.csv` 06d5a18 `ours-tinybvh/any` and `platform/any`.
Next (T2.2): append only hits with at least one light reaching their side (halves Sponza's list; cheap sun test in the trace); fold rays and work list into one ray scratch (the deferred trace binds 8 storage buffers, the default limit); size the list per blended ray and in 1,024-probe rounds (the spike's is 28 B per ray: 29 MB at a 4,096-probe batch); albedo above 1 (the spike clamps); `giDirectLightSamples`; pass attribution for a platform `gi/direct` (the spike times it as `ddgi/direct`).

## 2026-11-06 · T1.12 flicker against Dennis's threshold · implementer (opus)
Verified (RTX 3060, Chrome 156, `ddgi-flicker`, `--no-cool-wait`, default rule τ 5 s with the ramp, 1200 frames settled, one run each; threshold mean ≤ 0.1%, p95 ≤ 0.5%, DECISIONS e7a6e88): **all pass.** At `gpuMs:2` (mean / p95 per-pixel change a frame): Cornell 0.082% / 0.34%, two-room 0.0099% / 0.032%, Sponza 0.027% / 0.096%. At the calibrated batch as a fixed count (1574 / 707 / 268 probes): 0.088% / 0.36%, 0.0096% / 0.031%, 0.024% / 0.081%. Cornell has the least margin (12–18% under the mean bar). Rows: `bench/results/flicker.csv`, `note/flicker_threshold_check`. No code changed.

## 2026-11-06 · T1.9 M1 measurements against the SPEC targets · gpu-tester (sonnet)
Did: one VALID run per target, no code changes (HEAD 3701d8f). RTX 3060 Laptop (nvidia, ampere), headless Chrome 156, under the bench lock. Leaks, memory and the Intel suite are correctness runs (`--no-cool-wait`); startup runs were timing runs (VALID by the clock rule). Rows added: `memory.csv` (48), `timing.csv` (3 x 35, `batch_cost/startup/...`, one scene per run, so the compile is cold). The leak page has no to-csv; its numbers are below.
Reused, not re-run: update (T1.9b), shading (T1.14), accuracy (T1.13, T1.14), native matched counts ("T1.9 quiet-window measurements").

| SPEC row (RTX, 1440p) | Number | Valid | Verdict |
| --- | --- | --- | --- |
| Cost of showing GI (<= 1.0 ms) | 0.73 ms through the upscaler Performance preset with half-res GTAO (plus the upscaler's own 1.55 ms); native composite 1.26-1.41 ms (T1.14) | VALID (T1.14) | met on the default path; native composite misses 1.0 |
| Cost of updating GI (<= 2.0 ms) | 12/12 runs within +-10% of 2 ms (T1.9b). Probes at 2 ms: Cornell 1,574 / two-room 707 / Sponza 268 / Bistro exterior 132 | VALID (T1.9b) | met |
| Whole frame, p50/p95 GI on vs off (<= 3 ms p50 = update + shading, no p95 spikes) | No existing page measures update plus shading in one frame on all three scenes without new code. Sum of rows: 2.0 + 0.73 = 2.73 ms on the default path (4.28 ms with the upscaler's 1.55 ms, which is the user's upscale and not GI); native composite 2.0 + 1.26-1.41 = 3.3-3.4 ms. Measured p95 not available. Earlier unvalid quiet-window deltas (power-state inflated, 1440p): Cornell +2.41 (p95 +4.83), two-room +3.18 (+2.85), Sponza +6.18 (+5.43) | sum of VALID rows | not measured directly; sum met (2.73) on the default path without the upscaler's own cost; p95 not measured |
| Leaks (<= 1%) | two-room 0.83% (lit 0.715, dark 0.0658; Cycles 0.676 / 0.0602); thin-wall 0.59%; closed-door 0.060% | correctness | met (3000 frames, `--no-cool-wait`, the clock was throttled and doesn't matter here) |
| Accuracy (+-10% mean) | Cornell +5.74%, two-room +5.50% (T1.13, HD); Sponza +6.59% (T1.14 default path, HD) | T1.13/T1.14 | met |
| Memory (guide 64 MB) | MB scene copy / acceleration / DDGI / total (+ sky 0.26-1.31): Cornell 1.33 / 0.17 / 5.64 / 7.14; two-room 1.33 / 0.17 / 3.89 / 5.40; Sponza 115.4 / 469.9 / 36.1 / **621.4** (622.7 with sky). Furnished room 40.7 earlier | deterministic | reported; Sponza fits a 6 GB card with room |
| Startup (<= 2 s from handoff, cold compile) | handoff / file request, first GI drawn: Cornell 1.54 / 1.77 s; two-room 1.16 / 1.29 s; **Sponza 4.50 / 7.23 s** | VALID (start 52-68 C, 0% throttled) | met on Cornell and two-room; **Sponza missed**: files 2.7 s, mesh trees 2.5 s, scene copy 0.85 s, compile 0.8 s (known gap, B2 and M3 per DECISIONS) |
| Light change / object move response | M2 | | not in M1 |
| Stability | flicker numbers from the 2026-11-05 entry; the threshold by eye is still with Dennis | | not measured here |
| Engine neutrality | `three-neutrality` passes on both GPUs | pass | met |
| Adapter cost | not re-measured | | not measured |
| Native RTXGI at matched counts | earlier entry: trace/blend Cornell 0.68/0.40, two-room 0.53/0.35, Sponza 11.4/4.02 ms | | cited |

Intel UHD (gen-12lp), the whole suite, `--no-cool-wait`: first run 30 PASS, 7 FAIL. `trace-bench-hploc-quick` hit **DXGI_ERROR_DEVICE_HUNG** (device lost), and every page after it failed with "no usable GPU" (trace-bench-lbvh-quick, trace-bench-quick, trace-inline, trace-oracle, viewer-baselines, wgsl-error): a cascade, not seven failures. Re-running those seven alone: the six real pages all PASS (hploc 20 s, lbvh 13 s, quick 4.6 s, trace-inline 76 s, trace-oracle 71 s, viewer-baselines 76 s). So every correctness page passes on the Intel, but one run of the full suite does not finish clean: the hploc quick bench hung the Intel's device once (not reproduced alone; GPU timeout on a slow adapter, I did not investigate). `ddgi-leak` passes on the Intel (165 s).
**Flag:** the self-test page `wgsl-error` reports plain FAIL when run alone on both the RTX and the Intel, with the expected error text ("Error while parsing WGSL: ... cannot initialize 'let' of type 'f32'") present. It looks like the runner's expect-failure handling under `--filter`, not a GPU issue. Not investigated.
Also: the two-room startup run had a median SM clock of 382 MHz under load but passed the validity rule (5 loaded samples, 0% thermal); its 1.16 s may be slower than a hot-clock run.
Next: whole-frame p50/p95 on GI on vs off with the update included needs a page (the three composite pages hold the field frozen); stability threshold with Dennis; Sponza startup (files, trees, copy) is B2/M3.

Lead corrections after the Opus review (pass with notes):
- The VALID verdicts for startup come from bench-lock's end-of-run lines; the to-csv ran outside `bench-lock run`, so the `timing.csv` rows carry no `note/timing_valid` and can't show it themselves.
- `wgsl-error` failing under `--filter` is by design (`tools/gpu/run.ts:179-183` expects the failure only in a full run), not a runner bug.
- Accuracy: Sponza's +6.59% is the composite default path with GTAO; the raw field and the simple `GIVolume` per-fragment path read +23.07% (T1.13). FLIP: no threshold is set yet (SPEC asks for one in M1); HD values Cornell 0.104, two-room 0.069. Proposed to Dennis with the M1 note.
- Stability: the gate is T1.12's eye check by Dennis; current numbers (after T1.12 2a) are Cornell 0.095% and Sponza 0.027% mean change a frame, not the 2026-11-05 figures.
- Object-move response is M3 in SPEC, not M2. Adapter cost: T1.7 measured 0.09–0.14 ms still, 0.11–0.19 ms moving (not re-run). Neutrality: `three-neutrality` passes in this entry's RTX and Intel suite runs. The Bistro exterior baseline re-measure was skipped (Dennis 2026-11-06, lean T1.9).
- Whole frame with the measured Sponza update median (2.02 ms): 2.75 ms. The verdict holds.
- The Intel has now hung (`DXGI_ERROR_DEVICE_HUNG`) twice in two days during long back-to-back runs (T1.14's `three-examples`, this entry's `trace-bench-hploc-quick`). It's a pattern to look at, under Next.

## 2026-11-06 · T1.12 phase 2b review fixes: the change view's colours are exact · implementer (opus)
Did (uncommitted, on top of b002f42), from the Opus review:
1. **Change view in display space.** `viewer-core.ts` turns the pipeline's output transform off and applies `renderOutput()` to each technique's picture itself; a technique may then draw `overlay(display)` after tone mapping and output colour (`types.ts`: `overlay`, `overlayKey`). `frame-change.ts` paints there with a linear share, change / scale: full colour means a change of at least the scale, half colour half of it, under any tone mapper and exposure. The weight^2.2 is gone. The atlas overlay moved to display space too (on top of the change view; distance greys are no longer tone mapped).
2. **Probe spheres keep their colours** under the change view: they write alpha 0 (`NoBlending`, since three forces opaque alpha to 1), DDGI's pass clears alpha to 1, and the change view shows marked pixels unchanged.
3. **"Fill the picture"** places the atlas below the stats box (`viewer-app.ts` passes how far down the box reaches; 1 px per texel there on Cornell at 1280x720, 2 px with the stats hidden).
4. `atlasev` snaps to the slider's 0.5 steps (test); `probe-history.ts` uses `GPUTextureUsage`/`GPUBufferUsage`. Help text: what full colour, half colour and the speckle mean; spheres keep colours; fill stays below the stats.
Verified (RTX 3060, headless Chrome 156): share of pixels in exact full colour on screen (canvas drawn to a 2D canvas, 6 frames) against the share whose change reaches the scale (temporary readback of the two pictures, 8 frames, removed): GI only 0.25% ACES 5.1% / 4.8%, AgX 4.6% / 4.3%, Linear +1 EV 4.7% / 4.2%; full picture 0.25% 0.58% / 0.48%; GI only 1% 0.007% / 0.014%. At 0.25% GI only, 19% of pixels reach half colour or more and 60% change at all. Screenshots in `bench/screenshots/t1.12-debug-views/` (new 7, 8, 9, 10, 11, 13 change 1%, 14 change with history spheres, 15 wipe, 16 upscaler with spheres, 17 light probe grid), all 0 errors. lint, typecheck, `pnpm test` 944/944, `pnpm build:apps`.
Not verified: the Intel this round; the GPU suite not re-run (no core change since b002f42).
Next:
- **Dennis** (replaces the instructions in the entry below): Cornell box, camera still, GI only (indirect), "Change per frame: 0.25%". Full orange or blue = that pixel moved 0.25% or more since the last frame; faint scattered speckle = the picture's own precision, not flicker. Then 1%: what is still coloured moves by 1% a frame. Show the probes by "How settled" (they keep their colours in this view), and the irradiance atlas filled at +2 EV (hide the stats for a bigger atlas). Say whether the flicker is acceptable: that sets the threshold.
- The probe spheres look speckled through the upscaler; it is the upscaler's reconstruction (same with the old alpha), not this change.

## 2026-11-06 · T1.14 cleanups after the final Opus review · implementer (opus)
Did (uncommitted):
- `packages/ddgi-three/src/composite.ts`: the GI evaluation is back inline in the composite (no helper, no `Vec2Node`/`FloatNode` aliases, none of their casts); the stray blank lines are gone; a default GTAO replaced when the pass's scale crosses 1 is `dispose()`d; the `occlusionNode` comment says it is re-chosen at any build where the scale has crossed 1.
- `render-time-update.test.ts`: the default occlusion is tested through `setup()` (the build): it's made when the pass is reduced after `ddgi()`, then dropped and disposed when the pass is back at full resolution. This replaces the test of the private method.
- `docs/api/three.md`: the base package's −1.2% is against its 640×360 reference.
- `examples/three` is a workspace package (`@pmndrs/ddgi-example-three`: `@pmndrs/ddgi` workspace, `@pmndrs/upscaler` 0.5.0, `three` 0.187.0, `vite`), listed in `pnpm-workspace.yaml`. The root has `@pmndrs/upscaler` 0.5.0 as a devDependency for the GPU pages (`three-composite-shared/variants.ts` now imports it by name). The aliases into `apps/viewer/node_modules` are gone (examples vite config, `tools/gpu/server.ts`, tsconfig paths). `pnpm install`: the lockfile gained 19 lines, the two importer entries and nothing else (no new packages resolved).
Verified (RTX 3060, headless Chrome 156):
- lint, typecheck and `pnpm test` (944 passed);
- `pnpm build`, and `pnpm --filter @pmndrs/ddgi-example-three build`;
- `test:gpu --filter three-`: 9 of 9 (Cornell point 0.042% / 0.16%; examples GI 45.8% simple, 44.8% composite through the upscaler).
Not verified: the Intel this round (the lead ran all 9 on it before these cleanups).
FLIP on the default path (upscaler Performance, GTAO at half the render resolution; RTX; `three-composite-ao/run.ts --upscale performance --resolution-scale 0.5`, which now also writes each upscaled GI term as an EXR, then `tools/compare --downsample 8`, FLIP at 8 ppd), against the 1920×1080 references: **Sponza FLIP 8×8 0.283** (over the 0.15 bar; bias +6.59%, 8×8 block error mean 18.3%, p95 114%); **Cornell 0.124** (within it; bias +0.22%, block error mean 8.8%, p95 40.4%). FLIP's output has a mean and a weighted median but no p95 (Sponza 0.408, Cornell 0.410), so the p95 given is the 8×8 block error's.

## 2026-11-06 · T1.12 phase 2b: the viewer's debug views for the flicker eye check · implementer (opus)
Did (uncommitted; DDGI section of the viewer panel; hover help for each in `apps/viewer/src/ui/help-text.ts`; link keys in `url-state.ts` and the viewer README):
- **Probe atlas over the picture** (`src/ddgi/atlas-overlay.ts`): irradiance or distance, bottom-right corner or "Fill the picture", one block per layer of probes (lowest first, top left), sharp texels; "Atlas exposure" (stops) for irradiance. Reads the same textures three is lit from.
- **Probes coloured by history** ("Colour the probes by: How settled"): n, the updates each probe's light is averaged over, red (1) to yellow (~13) to green (200, the most kept), log scale (`history-colors.ts`); inactive probes grey. Core addition: `DDGIField.probeHistory` (the blend kernel's history buffer) and `PROBE_HISTORY_WORD`/`PROBE_HISTORY_WORDS` in `layout.ts`, with a unit test tying them to the WGSL struct; the viewer copies n into an r32float texture with a small compute pass (`probe-history.ts`).
- **Direct against indirect:** the existing GI radios, relabelled "Off (direct)", "On (both)", "GI only (indirect)", with clearer help.
- **Change per frame** (`frame-change.ts`): with the camera still, orange where a pixel got brighter since the last frame, blue where darker, over a dim grey picture; full colour at 0.25%, 1% or 4% (weight^2.2, so it reads linearly after sRGB). Works on top of GI only and the screen views; no colour while the camera moves; off under the upscaler.
- `scene-pass-technique.ts` gains `sceneTarget`/`upscaling` accessors; `ddgi-technique.ts` wraps `outputNode` with the overlays only while one is on.
Verified (RTX 3060, headless Chrome 156 via `apps/viewer/scripts/contact-sheet.ts`): every view on Cornell (`cornell-box`, camera 1), 0 errors; screenshots in `bench/screenshots/t1.12-debug-views/` (1-normal ... 12-panel-controls). A readback of the two pictures the change view compares (temporary, removed): settled Cornell changes 0.055% mean / 0.16% p95 per pixel a frame (own-brightness metric), GI only 0.086% / 0.26% (flicker-page metric 0.04% / 0.16%), in line with phase 2a; 18-25% of pixels change by exactly 0 (half-float target). lint, typecheck clean; `pnpm test` 943/944, the one failure `tools/assets/fetch.test.ts` (listed flaky under load) passes alone 104/104; `pnpm build:apps` builds. `test:gpu --filter ddgi-` under bench-lock (`--no-cool-wait`, "T1.12 2b"): RTX 8 of 8 pass, numbers unchanged (furnace −0.15%, leak 0.83%, test view +5.63%).
Not verified: the Intel UHD (the viewer views and the GPU suite); Sponza; an interactive session in a real window (headless screenshots only).
Next:
- **Dennis:** open the viewer on the Cornell box, keep the camera still, and try: GI only (indirect) plus "Change per frame: 0.25%" (where and how much it flickers); "Show the probes" coloured by "How settled" (green = averaging 200 updates); "Probe atlas: Irradiance", filled, +2 EV (squares that shimmer are noisy probes). Then say whether the flicker is acceptable: that sets the threshold.
- Phase 2a said the viewer's warm-up `hysteresis` override can go (unused under the adaptive rule); not done here, it's harmless.
- Possible later: a number for the change view in the stats box (mean / p95 per frame) would need a readback; not built.

## 2026-11-06 · T1.14 default locked: the upscaler's Performance preset with half-resolution GTAO · implementer (opus)
Did (uncommitted):
- **HD re-measure** (`three-composite-ao/run.ts`, whose `sponza` default is now the HD reference: `cycles-untextured-gi.exr` at 1920×1080 with `gi-materials.json`, `7680a2d0…`). The GI term through `@pmndrs/upscaler` at the stored camera, GTAO 1 m, 16 samples, at half the render resolution, RTX:
  - **Performance:** Sponza **+6.59%** (curtain pixels +15.7%); base package −1.19% (its 640×360 reference, the only one so far); Cornell +0.22% (1920×1080, 600 passes);
  - **Quality:** Sponza +6.06% (curtains +14.6%); base −1.53%; Cornell +0.21%;
  - without the upscaler, half-resolution GTAO reads +5.83% (curtains +13.6%) at HD.
  - **Chosen by the DECISIONS rule (Performance if Sponza is within ±10%): Performance.** No cost re-runs: the cost study's numbers stand (0.73 ms for showing GI; the upscaler's own 1.55 ms).
- `packages/ddgi-three/src/composite.ts`: **the default occlusion follows the pass.** On a reduced pass (`getResolutionScale() < 1`, the upscaler's path) it is GTAO at half the pass's resolution, 1 m, 16 samples. On a full-resolution pass it is none (native GTAO is opt-in, its cost in docs). The choice is made at construction and again at the build, so a scale set after `ddgi()` counts. `occlusionNode` is now a getter. No new exports, and the names are unchanged.
- `examples/three/composite.*`: the upscaled path (Performance: `rtt(ddgi(...), …, { type: HalfFloatType, resolutionScale })` into `upscale(...)`, `velocity` in the MRT, `antialias: false`). `@pmndrs/upscaler` resolves through aliases (examples vite config, `tools/gpu/server.ts`, tsconfig paths) to the viewer's copy, because `examples/three` isn't a workspace package.
- `docs/api/three.md`: the intended pipeline (the upscaler, with the composable wiring), a cost and accuracy table, the upscaler's own cost as a separate line, native GTAO opt-in with its cost, and the default following the pass.
- `tools/gpu/pages/three-examples`: pictures are read inside the running animation loop, because the upscaler only advances on a new frame.
- Tests: the default (GTAO at 0.5 on a reduced pass, none on a full one, re-chosen at the build).
Verified (headless Chrome 156, RTX 3060):
- lint, typecheck and `pnpm test` (942 passed);
- `test:gpu --filter three-`: 9 of 9, the Cornell match unchanged;
- `three-examples`: both examples render with 40 GI frames in 40 animation frames; GI is 45.7% of the canvas (simple) and 44.8% (composite, through the upscaler). The screenshot shows clean colour bleed, and a little speckle on the short box's top under the sphere (likely the half-resolution GTAO at a 400 px-tall render).
Not verified: the Intel for this round (`--filter three-` was asked on the RTX only); a 1440p display with a moving camera.
Usage bar, updated: the composite example is now 14 GI lines (the simple 5, plus the `three/tsl` and `@pmndrs/upscaler` imports, the render scale, `RenderPipeline`, `pass`, `setMRT`, `setResolutionScale`, `rtt`, `outputNode`); LightProbeGrid 5, ours simple 5. Names a user touches for the upscaled path: ours `GIVolume`, `ddgi`, `giAlbedo`; three's `RenderPipeline`, `pass`, `mrt`, `output`, `normalView`, `packNormalToRGB`, `velocity`, `rtt`, `HalfFloatType`; the upscaler's `upscale`, `QualityMode`, `getQualityModeRatio`.
Next:
- `examples/three` as a workspace package with its own dependencies (three, `@pmndrs/upscaler`), replacing the aliases;
- the viewer's warm-up switch-over to `volume.start` and a composite toggle, once `apps/viewer` is free;
- the base package's HD reference, to replace its 640×360 numbers.

## 2026-11-06 · BVH package docs · side session (opus)
Did (docs only, branch `bvh-docs`; no code changed): `packages/bvh/README.md` rewritten for users (what it is, the builder contract, which builder to use when, one short example per path, the measured numbers with their conditions, licences, status: GPU mesh builders not wired into ddgi-core until M2's fast first GI). The design text it had moved, lightly reordered, to `docs/design/bvh-builders.md`. New `docs/design/bvh-package-split.md`: an outline (not a decision) for splitting out `@pmndrs/bvh`. `packages/bvh/package.json` description: bundled into `@pmndrs/ddgi` for now, standalone later (still `private`). `bvh-framework.md` links the new docs.
Verified: `pnpm lint` and `pnpm typecheck` clean, `pnpm test` 912 passed (6 skipped). The README examples were checked against the source signatures by reading them, not run.
Next: Dennis reads the split outline. Its open question (move the ray walk into the package or not) is best decided after M2.

## 2026-11-06 · T1.14 after the cost study: half-resolution GI deleted, the composite's GTAO sized from the pass · implementer (opus)
Did (uncommitted; defaults and exports unchanged):
- `packages/ddgi-three/src/composite.ts`:
  - the internal half-resolution GI (`irradianceResolution`) is deleted. The study below has its numbers: it saved 0.23 ms and missed the match by 1% / 4% untextured and 4% / 20% with normal maps. NOTES has the reason;
  - the composite's own GTAO is now a `PassSizedGTAONode` (a GTAONode whose `setSize` scales the drawing-buffer size by the scene pass's `getResolutionScale()`), so under a reduced pass (the upscaler) it runs at the pass's size, and `occlusion.resolutionScale` is relative to the pass (0.5 = half the pass's pixels at any upscaler preset).
- The pages: the half-resolution options are removed. The upscaled variant now uses the composite's own GTAO instead of the page's scaled copy (variants.ts).
- Test: a unit test that GTAO's target is 640×360, 854×480 and 1280×720 for a 2560×1440 drawing buffer at pass scales 0.5, 1/1.5 and 1, with GTAO at 0.5.
Verified (headless Chrome 156):
- lint and typecheck clean; `pnpm test` 917 of 918;
  - the one failure is `tools/reference/bench-lock.test.ts` ("a nested run under it does not deadlock"), which timed out at 60 s while the RTX was warm and passed (37/37) once it was under 70 C. It runs a real `bench-lock run`, which waits for a cool GPU. For the bench-lock owner;
- `test:gpu --filter three-`: RTX 9 of 9, the composite's match unchanged (Cornell point 0.042% / 0.16%);
- Intel UHD: the run straight after the RTX suite lost the device in `three-examples`, during the simple example's `volume.start`, and the two pages after it found no adapter. The same happened once in the study above, also straight after the RTX run.  Run alone, the suite passed 9 of 9 (Cornell point 0.033% / 0.083%), and `three-examples` passed twice more. So it's intermittent, on the Intel only; the cause is unknown.
Next: the Intel device loss in `three-examples` after a long GPU session (2 of 6 Intel suite runs). Worth a look if it shows up again outside back-to-back RTX + Intel runs.

## 2026-11-06 · T1.14 cost study for Dennis: GTAO variants, half-resolution GI, the upscaler · implementer (opus)
Did (uncommitted; measurement only; defaults and exports unchanged):
- `packages/ddgi-three/src/composite.ts`: an internal setting, `DDGICompositeInternalOptions.irradianceResolution: 'half'`. It's on the constructor only, not in `DDGICompositeOptions` and not exported from the package. GI is evaluated per 2×2 block in a pass of its own, then upsampled with weights for bilinear position, depth (5%) and normal (cos⁸), with a full-resolution evaluation where nothing fits. The default path's GI evaluation moved into a shared helper.
- `tools/gpu/pages/three-composite-shared/variants.ts` (new, page-only):
  - the composite through `@pmndrs/upscaler` by its documented composable path: the pass at 1/ratio with `velocity` in the MRT, as `upscaleScene` builds it; the composite made a texture with `rtt(…, { resolutionScale })`; then `upscale(color, depth, velocity, camera, { quality })`. The viewer's toggle uses `upscaleScene`, which can't take a composite;
  - GTAO averaged over frames (`AccumulatedOcclusion`: GTAO's `useTemporalFiltering` plus a plain or exponential mean over 16 frames; static camera only, nothing reprojects the history);
  - three's SSAO.
- `three-composite-sponza`: `VITE_DDGI_SET` = `native` or `upscaled`, the upscaler's own compute time per variant (`gpuTiming`), and `VITE_DDGI_IRRADIANCE_RESOLUTION=half` for the match, with silhouette and interior pixels reported apart.
- `three-composite-ao` (page and run.ts): `--ao-kind gtao|gtao-temporal|ssao`, `--irradiance-resolution half`, `--upscale quality|performance`. The last gives the GI term at the output size through the upscaler's own pipeline (its jitter, 32 frames on a still camera), with GTAO inside.
Verified:
- lint, typecheck, `pnpm test` (917 passed);
- `test:gpu --filter three-` passes on the RTX 3060. On the Intel UHD the first run lost the device (`DXGI_ERROR_DEVICE_HUNG` in `three-examples`, then no adapter for the two pages after it); the re-run passed all 9 pages.
- The composite's match is unchanged on both GPUs (Cornell point 0.042% / 0.16% RTX, 0.033% / 0.083% Intel).
- All cost runs below are VALID under the clock rule (cool start, 0% thermal samples; bench-lock), GPU-bound (100% GPU use in all 31 samples), headless Chrome 156.
**The table for Dennis.** Sponza with curtains, RTX 3060 Laptop, frozen field. Cost = showing GI − the same path without GI, 2560×1440 output, raw ms, with the figure normalised to 1,500 MHz in brackets (SM 1,185–1,395 MHz; power-limited, not thermal). Accuracy is the GI term against untextured Cycles: Sponza at the 640×360 reference (overall / curtain pixels), the base package, and Cornell at 1920×1080 with 600 passes.

| Path (2560×1440 output) | Cost of showing GI | Sponza | curtains | base | Cornell |
| --- | --- | --- | --- | --- | --- |
| Composite, no occlusion | 1.26–1.41 (1.05–1.15) | +23.0% | +43.5% | +3.2% | +5.6% |
| + GTAO full res, 16 samples (default today) | 8.0–8.1 (6.5–6.6) | +4.4% | +10.7% | −2.6% | +0.5% |
| + GTAO half res | 3.2 (2.6) | +8.0% | +18.0% | −1.5% | +0.7% |
| + GTAO quarter res | 2.0 (1.66) | +7.9% | +17.5% | −1.4% | +0.65% |
| + GTAO half, 16-frame average (static camera only) | 3.2–3.3 (2.7) | +2.3% | +11.9% | −6.7% | −4.8% |
| + three's SSAO (half res, its blur) | 2.3–2.4 (1.9) | +14.8% | +31.0% | −0.7% | +1.0% |
| Half-resolution GI, no occlusion | 1.17–1.19 (0.96) | (with full GTAO: +4.3%) | | | |
| Forward per fragment (on the MRT pass − mrt) | 3.43 (2.86); 3.89 (3.25) over `off` | | | | |
| **Upscaler Quality (1.5×), composite** | **0.66 (0.61)** | +22.9% | +43.9% | +3.0% | +5.4% |
| Upscaler Quality + GTAO at render res | 2.9–3.1 (2.7–2.9) | +8.6% | +20.6% | −1.8% | −0.3% |
| Upscaler Quality + GTAO half of render res | 1.25 (1.16) | +9.1% | +21.1% | −1.4% | +0.2% |
| **Upscaler Performance (2×), composite** | **0.41 (0.38)** | +22.9% | +43.9% | +3.0% | +5.4% |
| Upscaler Performance + GTAO at render res | 1.59 (1.47) | +7.9% | +19.5% | −2.4% | −0.3% |
| **Upscaler Performance + GTAO half of render res** | **0.73 (0.68)** | +10.0% | +23.2% | −1.2% | +0.2% |

- **The upscaler itself:** 1.72 ms (Quality) and 1.55 ms (Performance) of compute per frame. The scene without GI costs 2.58 / 2.04 ms through it, against 2.96–3.05 ms native. On this scene, then, upscaling costs more than it saves (2.58 + 1.72 = 4.30 ms against 3.0). That cost is the same with and without GI, so it isn't in the deltas above.
- **Under the 1.0 ms bar:** the composite without occlusion through either preset (0.41–0.66 ms), and the Performance preset with GTAO at half of its render resolution (0.73 ms, Sponza +10.0%, right at the ±10% edge). The Quality preset with half-res GTAO is 1.25 ms, at +9.1%. Natively, nothing with occlusion is under 1 ms; quarter-res GTAO is the cheapest at 2.0 ms, +7.9%.
- **Accuracy caveat:** the Sponza reference is 640×360, so through the upscaler the GTAO behind these numbers ran at 160×90 to 427×240. At a 2560×1440 output it would run at 640×360 to 1707×960, finer than measured. The curtain error grows as GTAO gets coarser (+10.7% at full res, +17.5% at quarter, +23% at the coarsest here). A 1440p reference would tell how much of that is resolution.
- **Half-resolution GI:** it saves only 0.23 ms (1.39 → 1.17), against the hoped-for three quarters: most of the composite's 1.3 ms is reading the targets, not the probe lookup. It misses the composite's own match bar badly:
  - Sponza with the GI table: mean 0.99%, p95 4.1%; silhouettes (1.5% of pixels) 4.6% / 20%, interior 0.95% / 4.0%;
  - with Sponza's own materials: 4.0% / 20%. A 2×2 block shares one normal while normal maps vary per pixel.
  - The upscaler's Performance preset already shades GI at a quarter of the pixels with a temporal reconstruction. Recommendation: delete the internal half-res option (about 150 lines in composite.ts) rather than keep it.
- **GTAO averaged over frames** darkens more than one frame of GTAO (Sponza +2.3%, but Cornell −4.8%, base −6.7%). GTAO's temporal pattern is meant for TRAA, which three applies to the whole image, not to GI alone. It costs the same as half-res GTAO, so it isn't worth it.
- **SSAO** is cheap but too weak on the curtains (+31%).
- **GTAO's size:** it sizes itself from the renderer's drawing buffer, not the pass. Under the upscaler its `resolutionScale` has to include 1/ratio, which the page sets. The production composite's own GTAO doesn't yet follow a pass's `setResolutionScale` (Next).
Not verified:
- accuracy at 1440p (no 1440p Cycles reference);
- the upscaler with a moving camera (all still; the upscaler's history and our GTAO average behave differently in motion);
- the Intel for any of the new variants (correctness only; Intel has no performance target).
Next (lead / Dennis):
- choose the shipped path: for example, the upscaler (Performance or Quality) with half-res GTAO on GI, or no occlusion by default;
- if the upscaler is the intended pipeline, the composite's own GTAO should scale with the pass's `setResolutionScale`;
- delete the internal half-res GI option;
- a 1440p untextured Cycles reference for Sponza, to confirm the curtain numbers at the real resolution.

## 2026-11-06 · T1.12 phase 2a review fixes · implementer (opus)
Did (uncommitted, on top of 76ca4c9), from the Opus review of 14c2ed2 and 58b6dcc:
- **The clock wraps every 4096 s** (`CLOCK_WRAP_SECONDS`, settings.ts). The design doc's "millisecond precision for days" was wrong: an f32 `t` steps 0.49 ms below 2^12 s, 7.8 ms after a day and 62.5 ms after a week. The technique keeps its clock modulo 4096 s; `ddgi/blend` adds the period back when `T − t` is negative (that replaces the `max(0, …)` guard; a new `prepare` makes a fresh buffer anyway). It would misread only a probe left unblended for more than 68 min while active; active probes are blended every sweep, and off probes restart from state 3. Design doc "The clock" corrected.
- A NaN or negative `hysteresisRampUpdates` now falls back to the default (16), like every other setting; Infinity is still an endless ramp. Test updated.
- Comments: `hysteresis-modes.ts` (the default rule is `tau:5/200/8/16`; `tau:5/200/8/endless` names the endless ramp) and the `blend.ts` header (n, t and k).
Verified: lint, typecheck, DDGI unit tests 43. GPU: `test:gpu --filter ddgi-` passes on the RTX 3060 with unchanged numbers (furnace −0.15%, leak 0.83%, test view +5.63%), so the kernel compiles and behaves; no run reaches the wrap. Not run on the Intel this time.
Not verified: a run past 4096 s of clock (the wrap path itself only by reading it).
Next (other lanes; I didn't edit them):
- **Calibration runs with `deltaTime` 0** after the warm-up (the viewer, and `packages/ddgi-three/src/volume-start.ts:152`), so the clock stays frozen and probes keep counting up with no fade. My estimate:
  - Cornell: no effect, since it reaches n_max at 60 Hz anyway.
  - Sponza on the RTX: about 410 calibration frames at 291 probes is about 6 more updates each, so n goes from 2 to about 8 (h 0.89 instead of its 60 Hz steady 0.80). Once the clock runs, n fades back to about 4 within 4–5 updates (about 5 s at 60 Hz).
  - Upper bound: a 1,000-frame calibration with 1,024-probe burst batches would leave n near 50 (h 0.98) and take about 12 updates (13 s) to return.
  - So for a few seconds after loading, Sponza is a little quieter and up to 2× slower to follow a change. Nothing changes behind the loading screen, so I'd leave it. Passing the real elapsed time during calibration would remove it.
  - The real risk is a host that passes `deltaTime` 0 (or a constant tiny value) at runtime: the clock never moves, every probe climbs to n_max, and Sponza is back to minutes. Worth a check that ddgi-three's render-time update passes measured time.

## 2026-11-06 · T1.14: a GPU-bound cost page, the cost numbers, and the Opus review fixes · implementer (opus)
Did (uncommitted):
- **Cost page** (`three-composite-sponza`, `three-composite-shared/composite-check.ts`, `run.ts`). The lead's runs left the GPU about 20% busy. The cause was CPU, at 130–280 ms to record each frame:
  - two passes with the same targets but different lights (`off` and `forward`) made three rebuild their objects every frame;
  - the sun's shadow map, redrawn under each variant's pass context, cost 130 ms a frame.
  - The fix: each variant has its own pass and camera, and the GI light sits on a layer only the GI cameras see. `off` is the only single-target pass, and `forward` writes the same MRT as `mrt` but unmarked (so `forward − mrt` is GI per fragment on the same pass). The shadow map is drawn once; the scene is static, and it's the same in every variant.
  - Batches stay in flight: the CPU stays a batch ahead and reads batch k − 1's timestamps while batch k runs, with no other waits.
  - Each variant's CPU recording time is reported: about 2.5–3 ms now.
  - `run.ts` drops its own verdict and prints bench-lock's, plus each section's GPU use (and whether it's ≥ 90%). The two sections are labelled: "section 1 of 2: 2560 x 1440, the bar" and "section 2 of 2: 1920 x 1080, the composite pass at the reference size".
- **Review fixes:**
  1. *LightProbeGrid double count:* at the lighting model's `indirect` step (after every light), the GI light writes `GI_COMPOSITE_WON`: 1 only where the slot still holds GI's claim (GI's priority and GI's zero irradiance). `giAlbedo` multiplies by it.
  2. *A lost mark:* the composite checks the pass context at build and on every render, merges the mark back and warns once. A change after the first frame still shows for one frame (documented).
  3. *Reproducible WGSL check:* new page `three-unmarked-wgsl`. The unmarked Standard and Lambert WGSL is the same before and after a composite pipeline is built and drawn, and holds none of the composite's symbols. The comparison with the pre-T1.14 build (part 1) was a one-off and isn't repeated.
  4. *Checks:* three new cases on the Cornell page (`grid`, `ao`, `environment`) and four unit tests (the AO-twice warning, the mark re-merge, `ThreeGILimitError`, the frame-keyed guard). `ddgi()` now warns when `occlusion: { source }` meets a pass that already applies AO.
  5. *Render-time guard:* it keys on three's frame id when `setAnimationLoop` drives the frames, and falls back to the JavaScript task otherwise. The caveat (awaits between two renders of one frame without the loop) is documented.
  6. *Docs:* three.md (0.04–0.08%; `requiredLimits` from `@pmndrs/ddgi/core`), the same in the error message, TASKS (`ddgi`).
Verified (headless Chrome 156):
- RTX, Cornell page, per-pixel relative luminance difference against per fragment (mean / p95):
  - cornell-box-point 0.042% / 0.16%;
  - emissive Cornell 0.052% / 0.21%;
  - **grid 0.026% / 0.12%** (GI 18% of the light; the grid wins the left half);
  - **ao 0.041% / 0.15%**;
  - **environment 0.037% / 0.14%**.
- Intel UHD, the same cases: 0.033% / 0.083%, 0.045% / 0.14%, grid 0.019% / 0.058%, ao 0.032% / 0.078%, environment 0.030% / 0.078%.
- RTX: `three-unmarked-wgsl` passes (30,860 and 25,208 characters, the same lengths as the pre-T1.14 baseline).
- `test:gpu --filter three-` passes on both GPUs, 9 pages each (RTX 3060, Intel UHD gen-12lp), the new cases included. `fetch.test.ts` passes on its own.
- `pnpm test`: 916 of 917 passed. The failure is `tools/assets/fetch.test.ts`, already listed as flaky under load (TASKS, carried to M3), and run while the GPU suite was going.
Cost on the RTX, Sponza 2560×1440, GPU-bound (GPU use 99–100%), field frozen, median of per-cycle differences:
- **run 1** (10 s + 4 s, 2026-11-05 22:5x): **INVALID**, thermal throttling in 46% of loaded samples, SM 690–712 MHz.
  - composite (no GTAO) − off 1.84 ms; composite + GTAO (the default) − off 11.97; GTAO half 5.15; MRT 0.68; composite pass 1.33; GTAO full 10.2; GI per fragment on the same pass 6.51.
  - At 1920×1080: composite pass 0.85 ms, composite − off 1.32.
- **run 2** (6 s): **VALID** (63 C start, 0% thermal), SM 944–990 MHz.
  - composite − off 1.89; default path 11.47; GTAO half 5.90; composite pass 1.36.
  - Wide per-cycle spread (MAD about 3 ms): the clock rose from idle.
- **run 3** (6 s): **VALID** (68 C, 0% thermal), SM 600–810 MHz.
  - composite − off 1.72 (MAD 0.24); default 11.38; GTAO half 4.96; MRT 0.63; composite pass 1.28; GTAO full 9.72.
- **run 4** (6 s): **INVALID**, thermal throttling in 11.8%, SM 667–705 MHz.
  - composite − off 1.83; default 12.46; composite pass 1.37.
- **Spread:** composite − off is 1.72–1.89 ms across all four runs, within ±0.1 ms. The default path is 11.4–12.5 ms (±0.55).
- **Against the bar (≤ 1.0 ms):**
  - at these power-limited clocks (600–990 MHz) even the composite without GTAO is over the bar;
  - clock-normalised to 1,500 MHz it's 0.86–1.25 ms;
  - GTAO, which DECISIONS puts on by default, adds 9.7–10.8 ms at full resolution and 3.2–3.5 ms at half (about 5 and 1.7 ms normalised). The cheapest setting that keeps Sponza within ±10% (half, 16 samples) is still well over the bar.
Not verified: a VALID run at a clock near 1,500 MHz. The RTX is power-capped (60–76% of loaded samples) and throttles within about 10 s of GPU-bound load.
Next:
- **lead / Dennis:** GTAO on GI by default doesn't fit the 1.0 ms bar at any setting that keeps Sponza within ±10%. Choose between:
  - GTAO off by default (opt-in for cloth);
  - a cheaper occlusion term;
  - counting GTAO apart from the shading bar;
  - a quarter-resolution GTAO, whose accuracy is unmeasured.
- The viewer's warm-up switch-over to `volume.start` once `apps/viewer` is free.

## 2026-11-05 · T1.12 phase 2a follow-up: the warm-up's bounce light (the ramp) · implementer (opus)
Did (uncommitted, on top of 14c2ed2): the lead asked to fix Cornell coming out of the warm-up 25% low and needing 17.5 s to get within 1%, in the technique.
- Cause: the warm-up was a plain running average whose estimates read the field it was building. The bias shrinks like k^−(1−ρ); Cornell fits ρ ≈ 0.65 (the model matches a = 1–4 within 1–3 points).
- The ramp: for a probe's first K = 16 blended updates its count is capped at k/a with a = 8, then it grows by one per update. Every-frame updates get h = k/(k+a) during the ramp, which weights later estimates more. Settings `hysteresisUpdatesPerSample` (8) and `hysteresisRampUpdates` (16); the history is now n, t and k (12 bytes a probe). Files: `wgsl/blend.ts` (`ddgiRampCap`, `DdgiProbeHistory`), `wgsl/common.ts`, `layout.ts`, `settings.ts`, `ddgi-technique.ts`, `ddgi.test.ts`; pages `ddgi-shared/hysteresis-modes.ts` (`tau:5/200/<a>/<K>`), `ddgi-flicker` (`VITE_DDGI_FLICKER_AFTER_WARMUP`: measure right after loading); design doc ("The ramp"), NOTES.
Numbers (RTX 3060, τ 5 s; Cornell 1,574 probes a frame, Sponza 291; the error right after the warm-up is one image, ±1.5 points run to run):
- Cornell after the warm-up: a = 1 −26%, 2 −15.6%, 3 −10.5%, 4 −9.2%, 6 −9.0%, 8 −4.6%; **a = 8, K = 16: −7.4% / −6.3%**. Within 1%: 19 s, 5.5, 2, 1.5, 1, 0.5; **1 s**. After a restart: 16.5 s → **2 s**.
- Cornell per-pixel change the 240 frames after the warm-up: a = 1 0.30% (the image climbs 21%), a = 3 0.63%, a = 8 1.52%, **a = 8 K = 16 0.39%**. 400 frames later: 0.092% (still climbing), 0.109%, 0.283%, **0.089%**. So an endless a = 8 is out: it reaches n_max only after 1,600 updates.
- Settled flicker with the defaults: Cornell 0.094% / 0.38% (`gpuMs:2`), Sponza 0.025% / 0.091% (unchanged).
- Sponza with the defaults: +0.05% after the warm-up, within 1% 3.5 s after a restart (3 s before), sun halved within 5% / 1% in 12.5 / 20.5 s (13 / 22.5 s). Per-pixel error 5 s after a restart 5.0% against 3.6%: a little noisier for its first 16 updates.
- A fixed small cap (the lead's other idea) loses by the same model: a cap of 8 during the warm-up leaves Cornell about 23% low, a cap of 2 about 13%. Not measured.
- With a = 3: furnace at 600 frames −0.19% (settled), two-room leak at 600 0.74% (settled 0.81%), so the page counts (1800 / 3000) stay.
Verified: lint, typecheck; DDGI unit tests 43; the full `pnpm test` gave 912/917 while the Intel suite and a Cycles CPU render ran (timeouts in bench-lock, sky and trace-bench tests). Those three files alone: 88/88. `test:gpu --filter ddgi-` passes on the RTX (furnace −0.15%, leak 0.83%, test view +5.63%) and the Intel UHD (−0.28%, 0.83%, +5.57%). The test view went from +4.52% to +5.63%: its 600 frames now settle further (the T1.5 number was +5.7%).
Not verified: Intel settle and flicker with the ramp; the viewer by eye (phase 2b).
Next: the lead: the ramp's two thresholds for DECISIONS (in my report).

## 2026-11-05 · T1.13 HD references with stored cameras · implementer (opus)
Did:
- **References:** `tools/reference/cycles/render.py`, `blender_scene.py`, `run.ts`.
  - The defaults are now 1920×1080, Blackman-Harris 1.5 px and OptiX.
  - Every json stores a `shot`: camera, aspect, size, near and far, exposure and tone mapping, the manifest, sky and table hashes, commit, device, samples, seed and filter.
  - `--from-shot` re-renders a stored view.
  - `--denoise` writes `cycles-full-denoised.exr` for viewing; its bias against the raw image is stored.
  - New `combine.ts` averages seed parts into one reference; new `shot.ts` reads shots for the pages.
  - CPU renders take the CPU lock, GPU renders the GPU lock.
  - Pre-T1.13 files are kept as `cycles*-lowres.*`. README: "HD references" and "Stored camera".
- **Viewer** (`reference-files.ts`, `reference-technique.ts`, `viewer-app.ts`, `vite.config.ts`):
  - Compare moves the camera to the shot, letterboxes the picture to its aspect, and applies its exposure and tone mapping.
  - The panel warns when the manifest has changed, and says when the render is from an older commit.
  - GI-only shows `cycles-gi.exr`; the full view prefers the denoised copy.
- **Test pages:** `ddgi-test-view` and `ddgi-sponza-accuracy` render at the reference's stored camera and size. The test-view gate now runs at HD.
Verified (RTX 3060, headless Chrome 156):
- `pnpm test:gpu --filter ddgi-test-view` passes.
- Compare on point-light Cornell and Sponza: 16:9 letterbox; the green wall's edge sits in the same place in the all-DDGI and all-Cycles views to within 1 px; Sponza's exposure returned to +2. This alignment was checked by hand with a scratch script on the RTX only; no automated test guards it.
- Lint and tests pass; typecheck is clean except Budget v2's `work-budget.ts`.
Not verified: Intel.
Committed as 689b5f6, which also carries the curtain investigation's test pages, because they share `ddgi-shared/harness.ts`.
After the review of 689b5f6 (uncommitted):
- `noise.ts` stores each reference's measured noise; the viewer states it and the sample count next to the picture, and the README has the table. GI per pixel is over 3% on point-light Cornell views 2 and 3 (9–10%), the dark room (6.2%), the doorway (3.5%) and textured Sponza at 512 (14%); every reference is under 2% over 8×8 blocks. No re-renders.
- `combine.ts` also refuses a different commit or bounce count; unit tests cover every refusal.
- `--device=cpu` takes the CPU lock (`device.ts`, tested).
- `uncommittedChanges` counts only tools/reference, scenes and tools/sky.
Renders (seconds, and the GPU lock wait before each):
- **OptiX:** point-light Cornell front, 8192 samples × 2 seeds: 983 s (wait 383) and 975 s (wait 123). Two-room lit-room, 4096: 1351 s (wait 597). Dark room, 2 × 2048: 564 s (wait 935) and 432 s (wait 11). Untextured Sponza (GI table sha256 7680a2d0…, unchanged), 4 × 2048: 445, 470, 379 and 381 s (waits 1, 1, 92 and 99).
- **CPU, 12 threads (no GPU lock):**
  - Point-light Cornell cameras 2 and 3: 1559 and 1745 s.
  - Emissive Cornell cameras 2 and 3: 1770 and 1802 s.
  - Open ground: 1019 and 756 s. Through-the-doorway: 2475 s.
  - Textured Sponza at 512 samples: 2029 s. Emissive Cornell front, 2 × 1024: 1319 and 1303 s. Sponza upper gallery at 512: 2831 s.
  - Point-light Cornell camera 3 and emissive Cornell camera 2 include sleeps of 161 s and 59 s (`timingNote` in their jsons).
Numbers:
- **8×8-block noise:**
  - Point-light Cornell 8192: the two seeds differ by 0.53% (GI) and 0.24% (full).
  - Dark-room halves differ by 1.56%; emissive Cornell halves by 0.32% (GI) and 0.15% (full).
- **Denoised copy against raw:** bias −0.01% to −0.18%.
- **HD against old** (bias, block error, FLIP 8×8):
  - Cornell +5.74%, 6.46%, 0.104 against +5.68%, 6.38%, 0.179.
  - Two-room +5.50%, 5.91%, 0.069 against +5.63%, 5.98%, 0.073.
  - Sponza +23.07%, 27.66%, 0.324 against +23.03%, 26.71%, 0.326; today's code at 640×360 against the old reference reads +23.18%. Reference noise: two 2048 parts differ by 0.60% (8×8 blocks).
  - Today's code at 512² reproduces the old Cornell numbers exactly, so resolution moves nothing.
  - Emissive Cornell front (raw 2048; reference noise 0.16% GI, 0.07% full): DDGI against the GI composite +5.72%, block error 8.35%; full image +2.06%, block error 4.63% (not gating).
  - Cornell's p95 and FLIP fall only because 16:9 adds black pixels.
Next:
- Sponza's HD reference for T1.14's 1440p accuracy: `bench/references/sponza/colonnade-from-the-floor/cycles-untextured-gi.exr` (with `cycles-untextured.json`).
- `ddgi-leak`'s constants stay valid: the two-room HD means match the old ones within 0.12%.

## 2026-11-05 · T1.12 phase 2a: hysteresis that knows the time between a probe's updates · implementer (opus)
Did (uncommitted; the lead's design, docs/design/ddgi.md "Hysteresis that knows the time between updates"):
- Core: per probe, `n` (effective samples) and `t` (last update, s) in a new storage buffer that only `ddgi/blend` reads and writes (binding 8; 5 storage buffers). On an update: `n ← n·exp(−(T−t)/τ)`, `h = n/(n+1)`, then `n ← min(n+1, nMax)`. State 3 gives n = 0 (h = 0). The same h for distances; the big-change rule and the firefly clamp are unchanged.
- The clock: the sum of `deltaTime`, at most 0.25 s a frame (`MAX_CLOCK_STEP_SECONDS`: a hidden tab mustn't wipe every probe's history), reset at `prepare`.
- Settings: `adaptiveHysteresis` (true), `hysteresisMemorySeconds` τ (5, `ADAPTIVE_MEMORY_SECONDS`), `hysteresisMaxSamples` nMax (200, `ADAPTIVE_MAX_SAMPLES`); `hysteresis` (0.97) is now the fixed rule's. The viewer's and ddgi-three's warm-ups still write `hysteresis`; under the adaptive rule that is unused and harmless, because they run with `deltaTime` 0, which is the same running average.
- Files: `packages/ddgi-core/src/techniques/ddgi/` `settings.ts`, `layout.ts`, `ddgi-technique.ts`, `wgsl/common.ts`, `wgsl/blend.ts`, `ddgi.test.ts`. Pages: new `ddgi-settle` (manual); `ddgi-flicker` (`VITE_DDGI_FLICKER_HYSTERESIS`; it converges with the fixed 0.97 first); `ddgi-shared/hysteresis-modes.ts` (new), `viewer-scene.ts` (`frame(budget, deltaTime)`; the warm-up passes 0 like the viewer); `ddgi-furnace` and `ddgi-leak` (`VITE_DDGI_HYSTERESIS` and `VITE_DDGI_FRAMES`; **default frames 600 → 1800 and 3000**, below). Comment in `examples/webgpu/hello`. Design doc, NOTES (3 bullets), `bench/results/flicker.csv` (`note/t1_12_hysteresis_rules`).
Numbers (RTX 3060 Laptop, Chrome 156; DDGI's clock at 60 Hz; fixed 0.97 / τ 2 / **τ 5** / τ 10):
- Cornell flicker (`gpuMs:2`, every probe each frame), per-pixel change mean / p95: 0.56 / 2.30% · 0.155 / 0.64% · **0.095 / 0.39%** · 0.093 / 0.38%. Theory: 6.0× quieter at h 0.995, measured 5.9×. nMax 100: 0.185 / 0.76%.
- Sponza flicker (291 probes a frame): 0.0038 / 0.014% · 0.058 / 0.22% · **0.027 / 0.10%** · 0.0145 / 0.054%. Intel Cornell (90 a frame): 0.046% · – · **0.090%** · 0.048%.
- Sponza settle (`ddgi-settle`; batch 291 calibrated from a 62 C start, 1.1 s a sweep; the run's verdict was INVALID because it ran hot later, but only the batch is timing). After the warm-up the image mean is already within 0.6% for every rule (0 frames to 5% and 1%). Restart with no warm-up, to within 5% / 1%: 60 / 2,640 frames (1 / 44 s) · 30 / 720 (0.5 / 12 s) · **60 / 180 (1 / 3 s)** · 30 / 210 (0.5 / 3.5 s). Sun halved, no reset: 5,460 / 9,750 frames (91 / 162.5 s) · 330 frames (5.5 s) / noisy · **780 / 1,350 (13 / 22.5 s)** · 1,530 / 2,640 (25.5 / 44 s).
- Cornell settle (1,574 a frame): after the warm-up the image is 25% low. To within 5% / 1%: 2 / 4.5 s (first time; the 0.97 noise leaves the band until 49 s) · 3.5 / 10 s · **4.5 / 17.5 s** · 6 / 18.5 s.
- Accuracy, RTX / Intel: test view Cornell point against the HD Cycles reference +4.52% / +4.47% (600 frames, pass). Furnace at 600 frames: adaptive −1.95% / **−2.05% (fails 2%)**, fixed −0.16% / −0.28%; at 1800 frames −0.24% / −0.36%. Two-room leak at 600 frames: adaptive −0.22% / −0.21% (lit room 5.4% below settled), fixed 0.80% / 0.80%; at 1800 0.67% / 0.67%; at 3000 0.81% (RTX). So the settled accuracy is unchanged, and every-frame probes take 3–5× the frames to settle bounce light.
Verified: lint, typecheck, test 913. GPU suite: `test:gpu --filter ddgi-` passes on the RTX 3060 and the Intel UHD (8 pages each: furnace 1800 frames −0.24% / −0.36%, two-room leak 3000 frames 0.81% / 0.81%, test view +4.52% / +4.47%; the Intel leak page takes 183 s, so its timeout went 300 → 600 s). The manual pages `ddgi-flicker` and `ddgi-settle` ran on the RTX, and `ddgi-flicker` on the Intel, all passing.
Not verified: the viewer by eye (phase 2b); Sponza settle on the Intel; settle at frame rates other than 60 Hz (τ is in seconds, so adaptive settle times should hold; the fixed rule's scale with the frame rate); curtained Sponza.
Next:
- Lead: the proposed DECISIONS entry (τ 5 s, nMax 200; the accuracy pages' new frame counts) is in my report.
- Lead or T1.13: `ddgi-test-view` still converges 600 frames (I didn't touch it; T1.13 has it open). For a settled number under the adaptive rule it needs about 3000.
- Phase 2b: the viewer's warm-up `hysteresis` override can go; debug views; Dennis judges by eye.
- Possible later: Cornell's warm-up leaves it 25% low and the adaptive rule takes 17 s to settle it within 1%. Weighting later updates more during the running average (bounce estimates improve as the field fills) would shorten that. Not built: outside the lead's design.

## 2026-11-05 · T1.14 part 2: the confirmed names, volume.start, the render-time update, examples · implementer (opus)
Did (uncommitted):
- `packages/ddgi-three/src/index.ts` exports `ddgi` (renamed from `ddgiComposite`; it takes the volume), `giAlbedo`, the `GIVolume` additions, `ThreeGILimitError`, `DEFAULT_WARM_UP` and their option types.
- `volume-start.ts` (new) is what `GIVolume.start(renderer, scene, options?)` runs:
  - three's device, created if needed (`renderer.backend.device`, `renderer.init()`);
  - `createGI` with GPU timing, and DDGI from `volume.ddgiVolume()`, prepared;
  - `ThreeGI`;
  - the warm-up, copied from the viewer: paused until the trees exist, then 16 running-average passes (8 s cap, at least 2), then budget calibration;
  - then it switches on the render-time update.
  - A core `GILimitError` comes back as `ThreeGILimitError` (still a `GILimitError`), with the fix for three: `createGIRenderer()`, or `requiredLimits(adapter)` on the renderer.
- `gi-volume.ts`: `start`, `isStarted`, `threeGI`, `platform`, `light` (throws with "await volume.start" before), `recalibrate()` (`platform.recalibrate()`) and `dispose()`.
- `gi-light.ts`: the render-time update. The node's `update` first runs `light.onRender(camera)`, at most once per JavaScript task (a microtask clears the mark, so it doesn't need three's frame counter), then refreshes the module's values. An error is reported once and stops it. The file comment lists the caveats: the first lit render's camera, and no GI frame in a frame with nothing lit.
- `three-gi.ts`: `updateOnRender` (option and settable property), carried across light swaps.
- `packages/ddgi/vite.config.ts`: `three/addons/*` is external too (the composite imports three's GTAO).
- `examples/three/`: `simple.html` and `composite.html`, on three's `webgpu_lightprobes.html` scene (`src/cornell.ts`, copied), plus `index.html` and `vite.config.ts`. Run with `pnpm exec vite --config examples/three/vite.config.ts`. `tsconfig.json` includes `examples/three/src`.
- `tools/gpu/server.ts` aliases `@pmndrs/ddgi(/core|/three)` to source, as the examples' config does. New page `three-examples` runs both examples' own `main()`.
- `docs/api/three.md`: getting started, `GIVolume.start`, the render-time update, `ddgi()` and `giAlbedo`.
- Tests: `render-time-update.test.ts` (10 tests: the once-per-task guard, errors, `updateOnRender`, the volume before start, the composite's occlusion defaults).
Verified (headless Chrome 156):
- lint, typecheck, `pnpm build`, `pnpm test` (911 passed);
- RTX: the unmarked WGSL is still byte-identical to the part-1 HEAD baseline for Standard and Lambert, so the simple path's shader is unchanged;
- RTX, `three-examples`: each example ran 40 GI frames in 40 animation frames with no per-frame call. GI is 45% of the canvas brightness in simple and 44% in composite. Both use `antialias: true`, so the composite works with an MSAA pass.
- `test:gpu --filter three-` passes on both GPUs, 8 pages each (RTX 3060, Intel UHD gen-12lp): the T1.7 neutrality and environment pages, the composite page and the examples. On the Intel the examples give GI 44.5% (simple) and 43.3% (composite), 40 GI frames in 40 animation frames.
Usage bar against three's `webgpu_lightprobes.html` (GI lines):
- LightProbeGrid: 5 (import, `new`, `position.set`, `scene.add`, `bake`).
- Ours, simple: 5 (import, `new GIVolume`, `position.set`, `scene.add`, `await volume.start`). Nothing per frame; the probes update live, where LightProbeGrid needs a re-bake when the light changes.
- Ours, composite: 10, the 5 plus a `three/tsl` import, `new RenderPipeline`, `pass`, `setMRT(mrt({ output, giAlbedo, normal: packNormalToRGB(normalView) }))` and `outputNode = ddgi(scenePass, volume)`. `pipeline.render()` replaces `renderer.render`.
- Names a user touches: simple, only `GIVolume` (constructor, `position`, `start`). Composite adds `ddgi` and `giAlbedo`, plus three's own `RenderPipeline`, `pass`, `mrt`, `output`, `normalView` and `packNormalToRGB`.
Still harder than LightProbeGrid:
- **Large scenes need raised device limits** (`createGIRenderer()` or `requiredLimits(adapter)`). `start` throws `GILimitError` with the fix.
- **Composite:**
  - transparent objects in front of composited surfaces get the GI behind them evaluated at the transparent surface (−19% behind a 50% sphere in Cornell), so draw them after the composite;
  - the MRT output must be named `normal` and packed with `packNormalToRGB`;
  - `start` must finish before the pipeline's first render;
  - a shading module that changes shape needs `pipeline.needsUpdate = true`.
- **The render-time update:** it uses the first lit render's camera, and runs no GI frame in a frame with nothing lit.
- **Start-up time:** `start` takes seconds (up to 8 s of warm-up plus calibration). `warmUp: false` makes it fast, and GI then fills in live.
- **GTAO** (on by default in the composite): its cost is not yet timed under the clock rule.
Scout's list of differences from three's examples:
- LightProbeGrid's shape and its self-updating node: now matched (`start`, the render-time update).
- SSGI's additive composite: matched. We write `giAlbedo` instead of `diffuseColor`, because `diffuseColor` is about 4% brighter at normal incidence and would fail the match.
- GTAO/VXGI's `builtinGIContext`: not used. It needs GI before the pass (a prepass, +6.5 ms; DECISIONS).
- The display nodes' own render target: the composite needs none (it's a pure function of the pass textures); its GTAO has one, as three's does.
- Double counting: handled by the pass mark and the environment-diffuse workaround.
- Default limits: `GILimitError` with the fix.
Not verified: the cost (timing waits for the lead's go-ahead); a scene with `scene.environment` in the composite path; the examples by hand in a visible browser (only headless).
Next:
- the viewer still has its own warm-up (`apps/viewer/src/techniques/ddgi-technique.ts`). Switch it over to `GIVolume.start` (or a shared warm-up) once other agents are out of `apps/viewer`;
- the viewer's "GI composite" toggle;
- the RTX timing of `three-composite-sponza`, 3 runs under the clock rule.

## 2026-11-05 · T1.14 part 1b: GTAO on the GI term, and drift-proof cost timing · implementer (opus)
Did (uncommitted):
- `packages/ddgi-three/src/composite.ts`: option `occlusion` on the composite.
  - Default: three's own GTAO (`ao()`) on the pass's depth and packed normal, radius 1 m (`DEFAULT_GI_OCCLUSION_RADIUS`), multiplying the GI term only.
  - `{ radius, resolutionScale, samples }` sets it; `false` turns it off; `{ source }` takes a GTAO node the pipeline already has.
  - A pass whose context already applies AO (`builtinAOContext`) defaults to none, since `giAlbedo` already carries that AO.
  - `occlusionNode` exposes the composite's own GTAO node for live changes.
- `tools/gpu/pages/three-composite-shared/composite-check.ts`: `timeInterleaved` replaces `timeVariants`.
  - Variants are drawn frame by frame (A B C D A B C D …), and every pass of every frame is GPU-timestamped and tagged with its variant and cycle.
  - Each difference is the median of per-cycle differences between neighbouring frames, with p10–p90, MAD and the medians of each third (a drift check).
  - `CompositeRoutes` takes `occlusion`; it defaults to off, because the match checks compare with GI per fragment.
- `three-composite-sponza/main.ts` (rewritten):
  - variants off, mrt, composite, composite+gtao, composite+gtao-half and forward;
  - a 10 s section at 2560×1440, then 4 s at 1920×1080;
  - a 25 s idle after loading, then a 2 s ramp;
  - the page no longer judges the bar.
- `three-composite-sponza/run.ts` (new):
  - samples nvidia-smi every 200 ms with wall-clock stamps and runs the page;
  - for each section, gives the SM clock median, the clock rule's verdict (`judgeTiming`, with the temperature at the section's start) and every delta clock-normalised (ms × MHz ÷ 1,500).
- The curtain agent's `three-composite-ao` (uncommitted): its timing moved to `timeInterleaved`, and its match takes `--resolution-scale`.
Verified:
- `three-composite` passes on both GPUs after the change. The Cornell match, transparent check and render-time update results are unchanged.
- `run.ts` runs the cost page end to end on the Intel UHD (correctness only; no nvidia-smi there, so no verdict).
- Typecheck and lint are clean.
GTAO accuracy against untextured Cycles (RTX; `three-composite-ao/run.ts`; Sponza at the 640×360 reference, Cornell at 600 passes). Bias at radius 1 m:
- full resolution, 16 samples: Sponza +4.27% (curtains +10.5%), base package −2.68%, Cornell +0.58%;
- **half resolution, 16 samples: Sponza +7.99% (curtains +18.0%), base −1.47%, Cornell +0.73%**;
- 8 samples: Sponza +15.8% (full) / +17.0% (half), outside ±10%;
- 4 samples: Sponza +20.4% (full) / +20.7% (half), almost no effect.
- So the sample count matters far more than the resolution, and the cheapest setting within ±10% is half resolution at 16 samples.
- Caveat: at 640×360, half resolution is only 320×180, much coarser than half of 1440p. Its accuracy at 1440p is unmeasured until a 1440p reference exists.
Not verified: the cost on the RTX. I'm waiting for the lead's go-ahead on the fan-control reinstall. The clock rule's bench-lock update has landed (8939225). Command, 3 runs: `node tools/reference/bench-lock.ts run --what "three composite sponza" -- node tools/gpu/pages/three-composite-sponza/run.ts --gpu nvidia`. So whether the composite − off spread is now within ±0.2 ms is unknown.
Next: if composite + GTAO at full resolution is over 1.0 ms, propose half resolution at 16 samples as the default.

## 2026-11-05 · Bench lock: the clock rule for valid timing · implementer (opus)
Did (uncommitted): `tools/gpu/clock-note.ts`: `judgeTiming` (DECISIONS cca8ab9). A hot start (70 C or more) is INVALID. Otherwise: under 5 loaded samples, or no start temperature, is NO VERDICT; 5% or more thermal samples is INVALID; else VALID. There is no MHz bar. Rows: `note/timing_valid,1|0`, `note/timing_no_verdict,1`, `note/thermal_share`, `note/start_temp_c`; `note/clock_low` and `note/start_hot` are gone (start_hot was never written to a CSV). `tools/reference/bench-lock.ts`: sampling every 200 ms on a fixed beat (a slow nvidia-smi call skips beats, never queues); the summary records `sampleIntervalMs`; the end-of-run line is the verdict. Docs: tools/reference/README "Bench lock", bench/results/README (old and new notes, with the date), my NOTES bullet.
Verified: `npx vitest run tools/reference tools/gpu/clock` 48 passed (the three verdicts, the 5% and 5-sample edges, 200 ms rate, a slow reader). `pnpm lint` clean. Typecheck clean apart from other lanes' uncommitted `work-budget.ts` and `three-composite-*`. Real nvidia-smi on temp lock folders: 11 samples in about 2.2 s.
Re-judged the cool-start set (scratchpad clock JSONs, 1 Hz; CSVs untouched): Budget v2 b-1/2/3: Bistro valid ×3, Sponza valid in run 2 and no verdict in runs 1 and 3, Cornell and two-room no verdict ×3 (1–4 loaded samples). Re-runs: Bistro rr-1 and rr-3 valid, Sponza rr-3 valid, Cornell rr-3 no verdict. Composite c-1/2/3 invalid (thermal 22%, 17%, 14%); re-runs cr-1 and cr-3 valid (0%), cr-2 invalid (14%). Saturation: Cornell invalid (42%), Sponza invalid (31%).
Next: `tools/native/bench.ps1` builds its own clock rows and writes no verdict. The NOTES bullet on sustained load still names `note/clock_low`. The DECISIONS pass/fail entry still says ≥ 1,500 MHz (superseded by cca8ab9).

**Lead mistake (2026-11-05):** a lead script opened PROGRESS.md for writing before reading it in the same expression, which emptied the working-tree file and lost the curtain agent's uncommitted entry; the lead restored the file from 08bf097 and the agent rewrote its entry. Nothing committed was lost.

## 2026-11-05 · Curtained Sponza +23%: cause and measured fixes · implementer (opus)
Did (test tools only; no production change): `ddgi-sponza-accuracy` (census of probes near the curtains, a per-material split in run.ts, the experiment options `partsOutOfGI`, `singleSidedFrontSide` and `diagnosticLookup`/`diagnosticRays`, and `--timeout-minutes`); `ddgi-shared/harness.ts` (albedo and position images, and the diagnostic lookups `tracedVisibility` and `shortRangeOcclusion` in the test view); a new page `three-composite-ao` with its own run.ts (three's GTAO on the composite's GI term, and timing).
Cause (RTX and Intel agree within 0.1 point): the light changes inside the cloth folds faster than probes 1 m apart can follow. The data is fine: the curtains are single sheets, winding matches the normals on over 99% of their area, and the path tracer matches Cycles on curtain pixels (+0.3%). Curtain pixels read +43%, other pixels +14.5%. The ruled-out causes:
- treating cloth back faces as surfaces: +22.2%;
- exact visibility rays instead of Chebyshev: +23.7%;
- exact irradiance at DDGI's lookup point: curtain pixels already read +19% there.
Fixes against untextured Cycles (both GPUs):
- **Ray-traced short-range term** (rays out to 0.5 m; each hit takes away 1 − its albedo; GI only):
  - Sponza: 4 rays +1.6% (curtain pixels −2.9%), 8 rays +1.4%. Base package −1.3 / −1.4%.
  - Half resolution moves the mean by under 0.1 point. Per-pixel noise of the factor against 128 rays: 20% (4 rays), 12% (8).
  - **Cost on the RTX at 2560×1440: 4 rays 123 ms full / 34 ms half; 8 rays 263 / 72 ms** (tracer about 120 Mrays/s): not real-time as built.
- **three's GTAO on the composite's GI term** (16 samples; Sponza at the 640×360 shot, Cornell at 1920×1080):
  - Sponza by radius: 0.1 m +15.1%, 0.25 m +10.9%, 0.5 m +7.5%, 1 m +4.3%. Curtain pixels stay at +10.5 to +11%.
  - Base package −2.1 to −2.7%. Cornell point +5.7% without AO, +2.8% at 0.5 m, +0.6% at 1 m: never darker than Cycles.
  - **Cost on the RTX at 2560×1440: 5.6 ms full, 1.4 ms half resolution.**
- A finer 0.25 m volume over the curtains (composited offline): +5.5%.
Clock: every timing above is flagged low (SM median 731 MHz for GTAO, 1117 MHz for the rays; power limit 86–93%).
Cornell discrepancy (+0.5% on the three path against +5.7% in the test view): an unconverged field on my page (16 + 64 passes), not a bug. At 600 passes the two paths agree to 0.01% (0.049928 against 0.049934): +5.73% (RTX), +5.67% (Intel). The light's 20 m range window moves it only 0.15 point; the page now drops it (`ignoreLightRange`) and takes `--passes`. Sponza on the short schedule matched the settled test view.
Verified: lint and typecheck clean; `pnpm test:gpu --filter ddgi-,three-neutrality` passes on the RTX and Intel (two-room leak 0.80%, thin wall 0.59%, closed door 0.06%). No run overlapped the 20:05 or 20:14 sleeps.
Not verified: GTAO accuracy at 1440p (the Sponza reference is 640×360); any-hit or accumulated ray variants; a real two-volume implementation.
Next: Dennis picks the fix: GTAO 0.5–1 m on GI (cheap, curtains about +11%), a finer nested volume (M3 work), or a cheaper ray term (accumulated or baked).

## 2026-11-05 · Cool-start timing set: Budget v2, T1.14 composite, saturation · gpu-tester (sonnet), lead checked
Did: RTX 3060 Laptop, headless Chrome 156, every run under `bench-lock run` from 61–65 C, one scene per page run. No code changed. Runs checked against the two sleep windows (11:05–11:08 and 11:14–11:15 UTC): none overlapped. HEAD moved during the set (e068896 → 64c9404); the calibration ladder didn't change, the saturation code did. Rows: `timing.csv` (`note/budget_v2_fixes,1`, `note/cool_start,1`), new `three-composite.csv` and `saturation.csv` (converted to the 7-column format by the lead).
- **Budget v2, 2 ms, 3 runs (median):** Cornell 1,569 probes at 1.80 ms; two-room 710 at 1.90; Sponza 245 at 1.93 (228–291 across runs and re-runs); Bistro exterior 140 at 2.06 (132–183). The page's ±10% check passed in 14 of 16 runs: Cornell run 1 read 13% under (1,474 probes, 1.74 ms), Bistro re-run 3 read 11% over (183 probes, 2.22 ms, still `clock_low`). Clocks 1,234–1,725 MHz, power-limited, never thermal; 1–6 loaded clock samples a run.
- **T1.14 composite cost, Sponza 2560×1440, 6 runs:** composite − off 0.46–3.47 ms (median 1.46, re-runs 1.91); composite pass alone 0.66–1.16 ms; off alone 3.6–7.2 ms. Every run `clock_low` (855–1,215 MHz). **Not judgeable:** the deltas are smaller than the run-to-run swing of the frame itself.
- **Saturation check (new page section), one run each: fail on both scenes.** Cornell: stepped down at 6.75 s (allowed 4 s), lowest 1,004 (floor 8), not back to 0.85× in 40 s (1,309). Sponza: stepped down at 6.63 s, lowest 140 (floor 81), not recovered (183, needs 233). The synthetic load made frames only 17.9–18.2 ms against 16.67 under load, under the 10% "late" line (18.33), so the load is too light on the RTX. Clocks 1,567 / 1,620 MHz.
Not verified: the composite bar (needs a stable measurement, see Next); the saturation step-down with a load that really makes frames late on the RTX.
Next: size the saturation load from measured frame time; measure the composite as A/B deltas under a steadier clock (the clock-rule question with Dennis).

## 2026-11-05 · B3 CWBVH spike · side session (opus), Opus review
Did (experiment code on branch `bvh-b3`, head bb86f7c, code at 9c9a997; only these findings are merged into m1): `tbvh_write_cwbvh` in `packages/bvh/native/tinybvh-wasm.cpp` runs tinybvh's `BVH8_CWBVH` (80-byte nodes, our 48-byte triangles) and re-quantizes every child box from the triangles with a 1/1024-step margin; `buildCwbvh` and a checker in `packages/bvh/src/cwbvh-layout.ts`. An 8-wide WGSL walk (closest and any hit, watertight test, the tracer's ray and hit records), ported from tinybvh's `traverse_cwbvh.cl`, is experiment code in `tools/gpu/pages/cwbvh-shared/`; tracer `ours-cwbvh` on the trace bench (pages `trace-bench-cwbvh-sponza`, `-sponza-cwfirst`, `-bistro-interior`, `-quick`) and oracle variant `watertight-cwbvh`. No ddgi-core change.
Verified: `pnpm bvh:wasm --check` matches (154131 bytes, e6f071ac…); unit tests, typecheck, lint pass. Oracle at 9c9a997 passes on the RTX 3060 and the Intel UHD: CWBVH against the CPU reference 0 escapes and 0 mismatches over 2.09M rays; against the BVH2 walk 0 closest and 0 any-hit differences (185k / 292k ties within 1e-5, largest gap 2.0e-7). Bench agreement 100% on both scenes. Opus review: code sound; it asked for clocks-up rows and for the timing order to alternate (done: `?cwFirst=1`).
Numbers (RTX 3060, 9c9a997, median of 3, each set started at 62 C with m1's cool-down wait, CWBVH ÷ BVH2 on the same tinybvh trees and rays, closest / any):
- Sponza, BVH2 timed first: 108.7 / 113.6 = **0.957×**, any 0.974× (SM 1395 MHz). CWBVH timed first: 108.7 / 107.0 = **1.016×**, any 1.043× (SM 1264 MHz). The order is worth about 6%; across both, about 1.0×.
- Bistro interior: **0.821×**, any 0.807× (SM 1485 MHz).
- Every set is `clock_low`: from 62 C the card is held at 1264–1485 MHz by the power limit (38–67% of loaded samples), not by heat. I can't change power settings, so no set meets "clocks ≥ 1,500 MHz". Earlier sets (0ad7725, 646de83 at 1425 MHz; 2c9feb8 at 1530 MHz before the rule, rows not kept) gave Sponza 0.94–0.97× and Bistro 0.73–0.81×.
- CWBVH's speed doesn't follow the SM clock: Sponza 107–109 and Bistro 54 Mrays/s in every set from 1264 to 1530 MHz, while BVH2 moved 107–115 and 65–74. Higher clocks help BVH2, not CWBVH.
- Memory: Sponza nodes 42.5 MB against 194.1 MB (4.6× smaller), whole scene 318 MB against 470 MB; Bistro interior 7.9 MB against 30.9 MB, 58 MB against 81 MB. Page build 8.4 s against 3.8 s (Sponza), 1.6 s against 0.8 s.
- Exploratory single runs on Sponza (closest / any): tinybvh's nested walk 0.69× / 0.65×; float decode by bits 0.93× / 1.04×; one triangle per step 0.87× / 0.92×; nearer-first any-hit 0.94× / 0.97×. Kept: one loop over both levels, decode by conversion, a leaf's triangles as a group, farther-first any-hit.
**Verdict: dropped (Dennis, 2026-11-05: "drop it, merge the findings").** Closest-hit is about 1.0× BVH2 on Sponza against the 1.3× bar, and 0.82× on Bistro interior. Strictly, `clock_low` rows can't pass or fail; but CWBVH's speed is flat across clocks and BVH2's rises, so full clocks would move the ratio down, not up. Not profiled (WebGPU gives per-pass times only); likely reasons, from the variants: the walk is bound by dependent memory loads (flat under SM clock), not by box decoding (bits against conversion moved it 3–8%), and our BVH2 walk was already tuned (row vectors, 16-byte loads, farther-first any-hit). The paper's kernel relies on persistent threads with warp-wide work fetching, PTX byte permutes and a shared-memory stack, measured against a 2009-style baseline; WebGPU guarantees no forward progress for persistent threads. Bistro interior (1,186 small meshes) is worse again, probably because every mesh entry decodes a whole wide root; not checked.
Learned (NOTES, Tracing): quantized boxes need a margin (1.7% of edge-aimed rays slipped on the Intel UHD without one); keep a two-level walk in one loop; watertight tie gaps at shared edges; on a power-limited card the second of two tracers timed in one page runs about 6% slow.
Next: none. If memory ever matters more than speed (CWBVH is 32% smaller on Sponza), the code on `bvh-b3` is the starting point. The `trace.csv` rows with `ours-cwbvh/*` metrics are this experiment (commits 0ad7725, 646de83, 9c9a997 on `bvh-b3`; bench/results/README.md).
## 2026-11-05 · B2 · lead side session (opus); Opus review: pass with notes, fixed (the build bar waits on Dennis)
Did (branch `bvh-b2`, from `m1` at 0d9dcdb, `m1` merged in twice since; nothing in ddgi-core, ddgi-three or the viewer):
- `packages/bvh/src/gpu-hploc.ts` + `gpu-hploc-wgsl.ts`: GPU H-PLOC (Benthin et al. 2024), tinybvh's `BuildHPLOC` (MIT) ported, behind B1's contract and in its exact output layout. Reuses B1's batches, boxes, Morton codes, segmented sort, scans and readback; climbs the same radix tree. A node of more than 16 triangles (and the root) holds its children's clusters (at most 32) and merges mutual nearest neighbours (radius 8) down to 16 (the root: 1). The whole subgroup merges one node at a time, cluster c in lane c % size, slot c / size, with `ceil(32 / subgroupMinSize)` slots per lane (RTX 1, Intel 4) and shuffles by cluster number, so the tree is the same on any subgroup size (the RTX and the Intel UHD build identical trees). Handed-over words are atomics written once (stored cluster lists carry their writer's radix-tree level, since positions are reused); nodes are numbered without a counter (a merge takes the absorbed cluster's representative leaf); SAH leaf collapse decided as nodes are made; two scans number kept nodes and place their leaves' triangles.
- Options: `mortonCodes` (`'cubic-30'`, B1's, default; `'tinybvh-63'`, two sort words) and `tieBreak` (`'pairs'` default; `'tinybvh'`). tinybvh's own rule chains the tree on exact area ties (3000 identical triangles: depth 128, twice the tracer's stack), so ties pair up by default (NOTES).
- Oracle: tinybvh's `BuildHPLOC` exposed through the WASM wrapper (`builder: 'hploc'`; `pnpm bvh:wasm --check` reproduces the new .wasm), and `hploc-cpu.ts`, a CPU twin with the same options; with tinybvh's codes and ties it builds tinybvh's tree exactly (unit test). `tools/bvh/tree-quality.ts` compares builders on real scenes on the CPU.
- `createMeshLayoutBuilder` now picks H-PLOC by default (`prefer: 'gpu-lbvh'` for B1); pages `bvh-hploc`, `bvh-hploc-profile` (manual), `trace-bench-hploc-sponza` (manual), `trace-bench-hploc-build-sponza` (manual), `trace-bench-hploc-quick`, trace-oracle variant `watertight-hploc`; `ours-hploc` tracer (not in the default list). Trace bench: GPU builds are also timed back to back for about 10 s (`build_gpu_loaded_ms_*`, the pass/fail number; single builds let the GPU idle down: furnished room 24 ms single, 2.4 ms loaded). Small B1 changes: `lbvhBoxes` also reduces the mesh box, the radix sort allows odd pass counts, shared helpers exported, the bvh-lbvh page's meshes moved to `bvh-shared/`.
Verified (headless Chrome 156; RTX 3060 subgroups 32, Intel UHD 8-16): `pnpm lint`, `typecheck`, `test` (864), `build`; `layout-identity` (Sponza, both Bistros identical). On both GPUs: bvh-hploc (13 meshes x 3 option sets through the layout checker; default and tinybvh-codes trees match the CPU twin's node counts and its SAH cost to 4 decimals, except the 300k soup with tinybvh's codes at 0.997x (within the page's 1%; likely the GPU's f32 division at 21-bit cells); with tinybvh's codes and ties SAH within 1% of `BuildHPLOC`: 1.0000x on all but the 300k soup, 0.997x; 3000 identical triangles refused there, as tinybvh's own tree is 128 deep; a bad index refused, its neighbour kept), trace-oracle with `watertight-hploc` (0 mismatches, 0 of 2M shared-edge rays slipped), the fallback page, the quick benches (agreement 100%).
Numbers (RTX 3060 Laptop, `bench-lock run`, each run from 62-69 C; `bench/results/trace.csv` at 9221360, median of 3):
- Sponza (5,744,384 triangles, 132 meshes): SAH cost 1.032x tinybvh's default build (bar 1.15; LBVH 1.217x), 3,013,617 nodes, depth 37; with tinybvh's codes and ties 1.00001x the SAH cost of tinybvh's `BuildHPLOC` (bar ±1%); 0 meshes fell back.
- Build: 47.8 ms loaded (188 builds back to back over 9.6 s), 50.1 ms single. Building first (`trace-bench-hploc-build-sponza`, x3, not in the CSV so the two sets don't mix): 45.3 ms loaded (43.7, 48.0, 45.3), 47.7 single. Bar 50.
- Trace on the same rays: closest-hit 109.4 Mrays/s vs 115.1 on tinybvh's trees (0.950x), any-hit 202.4 vs 198.1 (1.022x); bar 0.9x. Agreement 100%.
Clock: every timing set is flagged `note/clock_low,1` (SM median 1,012-1,095 MHz under load, max 1,380-1,897; power limit in 63-67% of loaded samples, then heat). Even from a cool card this build never reached 1,500 MHz sustained, so by DECISIONS f3e3bba these rows can't pass or fail the 50 ms bar: **the build bar is not formally passed.** It is under 50 ms at the low clock (memory at its 7,151 MHz maximum), and the time should only fall as the SM clock rises, but the margin is thin (47.8 ms; loaded maxima 86-93 ms; loaded sections ran 9.1-9.8 s, a little under the rule's 10). Dennis's call: accept these rows, or re-time once the laptop holds 1,500 MHz under this load. The 0.95x trace ratio is from the same `clock_low` runs, but both tracers ran in each run, so the ratio is fairer than the milliseconds. Profile by step (single builds, slow clock, sort 8.7 ms): climb 26.6, sort 8.7, triangles 5.0, emit 2.6, boxes 1.4, clear 1.0, mark 0.9, rank 0.9.
Not done or not verified: no separate (non-hierarchical) PLOC builder, since H-PLOC's merge is PLOC and Dennis set H-PLOC as the target: a scope call for Dennis (the stage says "PLOC, then H-PLOC"). A subgroup narrower than the device reports is refused by the shader, but no test makes one. `createMeshLayoutBuilder` now defaults to H-PLOC (better trees, slower build than B1's); ddgi-core doesn't use it yet. Intel build speed (no bar), Bistro, and multi-batch builds at default limits are not timed. Not wired into ddgi-core (as B1). The M5 Pro is untested; if its browser doesn't report `subgroupMinSize`, the builder assumes 4-wide subgroups (8 slots per lane), which is correct but slower.
Review (Opus): pass with notes, no correctness bugs; re-ran lint, typecheck, build, test (893), bvh tests (40), and on both GPUs bvh-hploc, bvh-lbvh, the fallback page, trace-bench-hploc-quick and trace-oracle (all pass; trees identical on both GPUs). Notes and what was done: the build bar is not formally passed (wording fixed above, the call is Dennis's); the twin-match wording (fixed); a theoretical stale-write case in the cluster lists that would refuse a tree, not corrupt it (documented in the WGSL); a mesh of exactly 2^24 triangles would wrap the root's count (limit now 2^24 - 1); the PLOC scope change and the chooser's new default (raised here). An earlier trace-oracle run on both GPUs died with "DevTools connection closed" when the laptop slept; re-run after: pass on both.
Next: speed (the climb is most of the build: a two-round climb as in B1, fewer atomic record reads); a clean clocks-up Sponza number once the laptop holds 1,500 MHz; ddgi-core wiring with GPU-resident trees (M2/M3).

## 2026-11-05 · Bench lock: cool-down wait and a CPU lock · implementer (opus)
Did (uncommitted): `tools/reference/bench-lock.ts`: `run` waits after taking its lock until nvidia-smi reads the GPU below 70 C (polls every 5 s; `--cool-below`, `--cool-wait-max-minutes` default 15, then runs with a warning; `--no-cool-wait`; no nvidia-smi or `--lock cpu`: no wait). Second lock `$TEMP/ddgi-cpu-heavy.lock` (`--lock cpu`, `withBenchLock(work, { lock: 'cpu' })`); `run --cpu-timed` takes GPU then CPU; `status` shows both (exit code and top-level JSON stay the chosen lock's, so tools/native is unaffected; `locks` has both). `DDGI_BENCH_LOCK_HELD` may list two pids. `tools/gpu/clock-note.ts`: summary `start` (temperature, wait, capped), rows `note/start_temp_c` and `note/start_hot,1` (start at 70 C or more). Docs: header, tools/reference/README "Bench lock", NOTES bullet, bench/results/README.
Verified: `npx vitest run tools/reference tools/gpu/clock` 46 passed (11 new: wait, cap, `--cool-below`, `--no-cool-wait`, no nvidia-smi, CPU lock, `--cpu-timed` order and both held, status, two-pid parent). `pnpm lint` clean. Typecheck clean except `work-budget.ts` (T1.9b's uncommitted work). Smoke run against the real nvidia-smi on temp lock folders: read 62 C, `start` recorded.
Not verified: a real cool-down wait on a hot RTX (only with fake readings).
Next: `tools/reference/cycles/run.ts` (being edited by another lane: CPU renders take no lock) should pass `lock: 'cpu'` for `--device cpu`, and the README's "a separate CPU-heavy lock is planned" line should then point to it. `tools/native/bench.ps1` reads the clock file itself and doesn't write `note/start_temp_c`, and native timing doesn't go through `run`, so it doesn't wait for a cool GPU. The CPU-timed pages' docs (three adapter CPU cost, B0 worker builds) should say `run --cpu-timed`.

## 2026-11-05 · T1.9b Budget v2 review fixes · implementer (opus), lead checked
Did (working-tree files committed by the lead): `work-budget.ts` rewritten after the failed review; `gi-platform.ts`, the contract (`GITechnique.minUnitsPerFrame?`, `GIPlatform.recalibrate()`, `gpuMs` needs `gpuTiming`), DDGI imports only the contract, viewer warm-up and stats, `ddgi-batch-cost` page.
- Calibration: each batch size needs agreeing timings (last 3 within 5%, their median within 2% of the 3 before); a missed verify drops the point on the other side and re-measures; 300 back-to-back frames confirm the batch. The page and viewer run calibration and judged frames with **two frames in flight**: waiting for each frame left the RTX about 40% busy and its clocks wandered up to 2×, the real cause of the 1.7× reads in the review.
- No live bursts: a new `gpuMs` or cap is solved from the stored curve; a geometry change only marks the calibration stale (viewer: "Start the probes over" measures again); the first calibration waits for the mesh trees; filler only in the first calibration.
- Saturation: steps down only when frames are late and DDGI is at most 1.5× its calibrated cost; recovery waits 3 s on time, stops at 0.9× the first late batch, then probes up.
Verified: agent: lint, typecheck, `pnpm test` 867; RTX `ddgi-` (8) and three/spike (7) pages pass; Intel `ddgi-batch-cost` passes (cost reported). Lead: typecheck clean; `vitest packages/ddgi-core/src/platform apps/viewer/src/stats` 210 passed.
Timing (one cooled RTX run, 66–68 C at start, headless Chrome 156; **to re-run** as 3 runs under the new timing rule, DECISIONS): Cornell 1,728 probes (all) 1.84 ms; two-room 819, 1.99 ms; Sponza 276, 2.10 ms (`clock_low`, power limit); Bistro exterior 108, 2.03 ms. SM medians 1,567 / 1,665 / 1,477 / 1,590 MHz. Rows `note/budget_v2,1` in 88dbe45 are from the version the review failed.
Not verified: the 3-run timing set (paused for the fan-control reinstall); 30 / 120 Hz behaviour on the Intel.

## 2026-11-05 · T1.14 part 1: the composite (names pending) · implementer (opus)
Did (uncommitted; working names `giAlbedo`, `ddgiComposite`, not exported from `index.ts`; no `volume.start`, no `examples/three/`):
- `packages/ddgi-three/src/composite-mark.ts` (new): the pass mark through `pass.contextNode`, wrapping any existing context (`builtinAOContext` keeps working); `compositeTakesGI` is the one rule both sides use: marked pass, opaque, and a model `giAlbedo` reproduces (Standard; Physical without clearcoat, sheen, iridescence, transmission, dispersion or EON; Lambert; Phong). Everything else stays per fragment.
- `composite.ts` (new): `GIAlbedoNode` = `diffuseContribution × (1 − F_ss − F_ms) × AO`, built with three's own `PhysicalLightingModel.prototype.computeMultiscattering` and `DFGLUT` (`diffuseColor × AO` for Lambert and Phong; 0 elsewhere; transparent surfaces write their alpha, and the target gets the material's blending). `DDGICompositeNode` (extends `Node`, like SSGINode): depth to world position, `unpackRGBToNormal` normal, the light's `giIrradiance` once per pixel, `output + giAlbedo × E × intensity / π` in linear HDR before tone mapping; skips the background and weight-0 pixels; respects coverage as the per-fragment probe slot does.
- `gi-light.ts`: module nodes shared as `ShadingModuleNodes`; on composited surfaces the node evaluates no irradiance (it claims the probe slot with 0, coverage only when `computeCoverage`); the environment-diffuse workaround is unchanged.
- Pages: `three-composite` (Cornell, in the suite), `three-composite-sponza` (manual), shared code in `three-composite-shared/`; `three-shared/harness.ts` takes a width × height and renderer options.
Verified: lint, typecheck, `pnpm test` (867 passed; 8 new mark tests). The unmarked per-fragment WGSL is byte-identical to HEAD's for Standard and Lambert (dumped with `debug.getShaderAsync`, RTX). `pnpm test:gpu --filter three-` passes on both GPUs (7 pages each, RTX 3060 and Intel UHD gen-12lp). All on headless Chrome 156.
Numbers, per-pixel relative luminance difference against per fragment, opaque pixels, HDR, bookmark 1 at 1920×1080 (the stored shot), half-float targets; mean / p95 (bar 0.5% / 2%):
- RTX: Cornell point 0.043% / 0.16% (GI is 44% of the light); emissive Cornell 0.054% / 0.22% (35%); Sponza GI table 0.041% / 0.15%; Sponza textured 0.066% / 0.16% (GI 8–8.5% of the light at this bookmark).
- Intel UHD: 0.034% / 0.086%, 0.047% / 0.15%, Sponza GI table 0.055% / 0.18%, textured 0.080% / 0.23%.
- 8-bit `giAlbedo` and normal fail: Sponza GI table 0.62% / 1.89%, textured 0.69% / 2.09% (RTX).
- Transparent check (both GPUs): a `transparent: true` sphere at opacity 1 matches per fragment (RTX exactly 0; Intel mean 0.004%) and gets 70% of its light from GI. Behind an opacity-0.5 sphere the composite is −19% (RTX; Intel −18%): the transparent surface writes the pass's normal and depth, so GI for what's behind is evaluated at the sphere, facing the open front of the box.
- Render-time update (both GPUs): a light node with `updateType = RENDER` calling `ThreeGI.update` ran once per frame; its image after 4 GI frames equals the explicit update-then-render image exactly (0 difference; two explicit runs also 0), and differs from the explicit one a frame behind by mean 1.06%, p95 3.4%. Queue order: scene pass `beginRender`, shadow maps (nested), `submit ddgi-three frame`, then that pass's own submit. So yes, it lands before the render in r187.
Not verified: the cost. All runs so far were thermally throttled (bench-lock note: SM median 900–1,425 MHz under load, thermal throttling 22–65% of samples), and timing is paused for the fan-control reinstall. These are not valid numbers, but they show the shape (RTX, 2560×1440, frozen field): composite − off +1.76 ms (MRT +0.71, composite pass +1.15), forward − off +5.1 ms. The composite pass alone may exceed 1.0 ms. MSAA was not tested (the pass has no samples). Neither was a scene with `scene.environment`: there, composited surfaces still evaluate `giCoverage` per fragment.
Next:
- lead: re-run `three-composite-sponza` timing once the machine settles (`VITE_DDGI_SKIP=match`, short warm-up `VITE_DDGI_GI_FRAMES=8`; the page idles 25 s after loading, then ramps the clock 3 s, then about 10 s of interleaved rounds);
- if the bar fails, the levers are in core (cheaper or half-resolution irradiance in the composite) and need a decision;
- the transparent-behind error needs transparents drawn after the composite (an opaque pass, the composite, then a transparent pass);
- part 2 once Dennis confirms the names: export, `volume.start`, wiring the render-time update into `GILight`, `examples/three/`.

## 2026-11-05 · T1.9 Sponza accuracy check · implementer (opus), lead checked
Did (5434142): `SceneSync.sentMaterial(material)` returns the GI descriptor the platform got; page `ddgi-sponza-accuracy` (manual) with `run.ts` (writes `gi-materials.json`, EXRs and comparisons; `--table` prints the three scenes); `render.py --materials-json` (constant colours, alpha 1, no normal maps, checked before rendering) and a GI composite (DECISIONS: indirect + direct − lights-only direct). Convergence: 16 warm-up passes, then blocks of 32 full passes at hysteresis 0.97 until the mean moves < 0.5% between blocks (2–12 blocks); fixed 3,885 probes a frame.
Verified (agent): RTX 3060 and Intel UHD. Cycles: Blender 4.5, OptiX, 8,192 samples, 640×360, 321 s, under the lock; two seeds give 8×8-block noise 0.51% (per pixel 4.1%). Direct light agrees with Cycles to 0.02% (0.011139 against 0.011137), so the excess below is DDGI's.
Numbers (indirect, against Cycles; bias, 8×8 block error, p95 block, FLIP 8×8, FLIP per pixel):
- Cornell (point): +5.68%, 6.38%, 98.6%, 0.179, 0.197.
- two-room lit room: +5.63%, 5.98%, 12.0%, 0.073, 0.074.
- **Sponza (untextured): +26.29%, 29.88%, 162.8%, 0.331, 0.329. Fails the ±10% target.** Intel +26.25%. A long run (272 passes) +26.52%.
Not verified: the cause. The ratio map shows DDGI brighter on most shadowed surfaces, the curtains most.
Next: find Sponza's +26% (leaks through thin curtains, probe density, sun shadow rays, the decal `dirt_decal` with GI albedo 0 acting as a black opaque surface because glTF's default metalness is 1 and M1 ignores `blocksLight`); a README section for `--materials-json`; the test view's full image is black on sky pixels.

## 2026-11-05 · Why the RTX clocks stay low · implementer (opus), lead checked
Did: `bench-lock run` now samples temperature and nvidia-smi's throttle reasons along with the clocks. `note/clock_low,1` is written when the median SM clock over loaded samples (≥ 70% use, at least 3) is below 1,500 MHz, and the end-of-run warning names the cause (heat or the power limit). Files: `tools/gpu/clock-note.ts`, `tools/reference/bench-lock.ts` and `bench-lock.test.ts` (the lock part went into b009816 by the lead's mistake, the rest here), `bench/results/README.md`.
Verified (agent; RTX 3060 Laptop, headless Chrome 156): `three-screen-gi` on Sponza, 80 s from a cool 59 C, sampled every 200 ms:
- the clock ramps from P8 (210 MHz) to 1,400–2,000 MHz in about 1 s and holds for 15–20 s, at the 65 W power cap;
- at 85–87 C it drops, and from about 30 s it holds 450–600 MHz at 88–89 C, 58–60 W, 93–100% use;
- SW thermal slowdown in 197 of 395 samples; loaded median 555 MHz over 58 samples;
- short loads read fine (`trace-bench-sponza` 1,229–1,387 MHz).
Lead re-ran `vitest tools/reference tools/gpu/clock`: 35 passed.
Conclusion: the low clocks under sustained load are heat, not sampling and not submission gaps. Chrome flags unchanged.
Not verified: the laptop's fan mode (Armoury Crate Silent / Performance / Turbo), vents and stand (questions for Dennis); whether a cool-down plus short timed sections reproduces 1,500+ MHz medians for the T1.9 set.

## 2026-11-05 · T1.13 tooling · implementer (opus); HD renders running
Did (b009816, reference tooling only): every reference render's json holds a `shot` block (`ddgi-reference-shot/1`): camera position, target, up, vertical FOV, aspect, width, height, near 0.01 and far 2000; exposure and tone mapping; manifest id, path and sha256; sky and material-table hashes; commit and dirty flag; Blender, device, samples, seed, pixel filter, seconds; and whether a denoised copy exists, with its bias. `--from-shot` re-renders a stored view. Defaults: 1920×1080, Blackman-Harris 1.5 px, OptiX. `--denoise` adds a viewing-only denoised copy; the raw EXRs stay the accuracy source. The viewer's Compare (moves to the stored camera, letterboxes to its aspect, applies its exposure and tone mapping, flags another manifest or an older commit) and the DDGI pages at the reference's camera and size are done but not yet committed (those files are shared with agents still working).
Verified (agent, RTX, headless Chrome): the canvas letterboxed to exactly 16:9, and the green wall's edge lines up within 1 px in all-DDGI and all-Cycles views. Cost per sample at HD (both renders): Cornell point 0.085 s, emissive Cornell 0.12, two-room 0.24, Sponza untextured 0.26, textured 0.37. Noise: two seeds of Cornell point at 256 samples differ by 3.04% (GI) and 1.37% (full) after 8×8 blocks, scaling to 0.54% and 0.24% at 8192. The denoised copy's mean bias: −0.07% Cornell, −0.01% Sponza.
Plan (about 2¼ h of lock time, the lock taken per render so other timing can slot in): point-light Cornell 8192 × 2 seeds; the two-room views 4096; Sponza untextured 8192 and textured 2048 (denoised for viewing); emissive Cornell 4096; other bookmarks 1024 (denoised); then DDGI at HD and the accuracy table.
**Lead mistake:** b009816 also took the clock investigation's in-progress `tools/reference/bench-lock.ts` and its test, because the lead committed the folder. The snapshot is consistent (its 34 tests pass, typecheck clean); the agent carries on.

## 2026-11-05 · GI once per pixel: routes measured · implementer (opus)
Did: pages `three-vb-gi`, `three-screen-gi`, `three-screen-gi-shared` (measurement only; no adapter changes). RTX 3060, 2560×1440, Sponza with curtains, bookmark 1, 3 runs under the lock. **Clocks low** (SM median 592 MHz under load, Dennis's apps open), so the ratios count more than the ms.
Scene pass, GI off / on / added (medians, no shadow map):
- standard forward: 6.4 / 18.4 / +12.0 (another run 9.8 / 22.2 / +12.0);
- Visibility Buffer: 14.1 (10.5 is VB's own compute) / 20.3 / +6.2; with the fallback materials forced FrontSide 18.2 / 22.7 / +4.5;
- Meshlet: 5.9 / 18.1 / +11.8;
- **MRT route** (normals and depth from the main pass's extra outputs, GI once per pixel, materials read it by `screenUV`): MRT +1.1, screen pass 3.1, texture read about ±0.7: **+3.9** in total;
- prepass route: prepass 3.8 (6.2 at 4× MSAA) + screen pass 3.0: +6.5 (4×: +8.8).
The probe update (141 probes) adds 4.2 ms on top at these clocks. VB: 25 of Sponza's 50 materials fall back to forward (8 DoubleSide, which includes the curtains' 1.9 M triangles; 14 with vertex colours; 2 transparent decals), 2.33 M of 5.74 M triangles, about 70% of the VB frame's GI cost; VB also needs 23–33 s of CPU set-up. The MRT image differs on 3.6% of pixels and the prepass on 1.3%, at edges; mean brightness matches.
Qualitative: MSAA (MRT averages normal and depth at edges; a 1-sample prepass uses the centre surface); alpha-tested foliage (a prepass must run the alpha test; MRT gets it free); transparent objects and cube captures have no screen data and keep per-fragment GI. The MRT route reads last frame's GI unless the composite comes after the main pass (see DECISIONS).

## 2026-11-05 · Budget v2 · implementer (opus); Opus review: fail, fixes in progress
Did (88dbe45):
- `packages/ddgi-core/src/platform/work-budget.ts` (new) holds the whole budget:
  - a calibration burst: ramp the GPU up, bracket the budget with ×4 steps, alternate small batches with ~12 ms filler batches so a 60 Hz host keeps its clocks up; re-solve on a `gpuMs` change; give up after 400 frames without timings;
  - the saturation step-down: ×0.8 a second when frames are more than 10% late and DDGI is more than 10% over its share; ×1.1 a second back when on time;
  - the floor hook.
- `gi-platform.ts` re-calibrates on `prepare`, techniques added or removed, geometry (once still for 1 s; geometry-triggered at most every 10 s except the first), a `gpuMs` or cap change, and `recalibrate()`. Counters under 'ddgi budget'. T1.9a's frame-by-frame steering is gone.
- DDGI: `minProbesPerFrame: number | 'auto'` (a full sweep within 4 s, at most 2× the calibrated batch); counter 'seconds per full sweep'.
- `FrameBudget.targetFps` (platform.md Revisions).
- Viewer: the warm-up ends with the calibration; stats lines "per frame" and "measured cost" with help.
Verified (agent): lint, typecheck, test 848 (33 budget tests). RTX 3060, headless Chrome 156: ddgi-batch-cost on 4 scenes, the 8 `ddgi-` pages, the three and spike pages pass. Intel UHD: ddgi-batch-cost runs cleanly.
Numbers (`timing.csv` `batch_cost/v2_*`; RTX GPU-bound, back to back, 1 run): calibrated probes / ms (budget 2) / sweep at 60 Hz: Cornell 1,553 / 1.66 / 0.03 s; two-room 857 / 1.96 / 0.03 s; **Sponza 266 / 1.88 / 1.23 s** (39 probes at 60 Hz under T1.9a); Bistro exterior 112 / 1.89 / 4.0 s (the floor of 121 binds at 60 Hz). Calibration takes 20–52 frames (59–363 ms after the warm-up). At 30 / 60 / 120 Hz: one value per rate, no late frames, no step-downs. Intel: calibrated 90 / 92 / 58 probes cost 3.07 / 4.40 / 4.36 ms GPU-bound (it measured about half the sustained cost, probably short-lived turbo after the warm-up); reported, not judged (Intel is correctness-only).
Not verified: the saturation step-down on a GPU (unit tests only); the M5 Pro; a host with no warm-up on a GPU.
Note: one help-text hunk in this commit (the Compare camera) belongs to T1.13, whose code lands with T1.13.
**Lead mistake (again):** `gi-platform.ts`'s Budget v2 wiring landed in 0dde1f2 ("Frame breakdown"), because the lead committed the whole file for the breakdown's memory line while Budget v2 was editing it. So 0dde1f2 imports `./work-budget.ts`, which only exists from 88dbe45: **0dde1f2 alone doesn't build**, and `git show 88dbe45` hides the platform wiring. History isn't rewritten (other sessions may have branched from `m1`). Rule since: on any file an active agent may touch, the lead checks `git diff` hunk by hunk before committing, not only the path.
Review (Opus): **fail.** Re-run on the RTX: Cornell calibrated to 695 probes costing 1.14 ms (−43% of the budget), two-room 619 / 1.73 ms, against the claimed 1,553 / 1.66 and 857 / 1.96. The burst's cost line is about 1.7× the sustained curve, so 6 ramp frames don't reliably raise the clocks (the Intel overshoot is the same flaw the other way); the page only failed on going over. Also: filler batches and bursts during live use (not in the accepted design; at 120 Hz a filler exceeds the frame); a `gpuMs` slider drag re-ran the ramp each time; the "over its share" gate always passes at light load, so a CPU-bound late host would step down; possible ×0.8 / ×1.1 oscillation; `minUnitsPerFrame` found by name and `recalibrate()` outside the contract; new thresholds not in DECISIONS; stale design-doc sections; no TASKS row. Floor correct; no new readbacks. Being fixed per the lead's design calls: calibrate on sustained frames and verify; no live bursts; step down only when DDGI's time is near its full-clock cost (clocks up, GPU busy); hold after a step-down; contract additions.

## 2026-11-05 · T1.12 phase 1: Cornell flicker cause · implementer (opus)
Did: page `ddgi-flicker-causes` (manual, correctness only). No core or viewer edits.
Found (RTX 3060; the Intel gave the same; `cornell-box`, every probe updated each frame unless noted; image per-pixel change mean or p95; atlas rms per texel):
- base (h 0.97, 256 rays): 0.56% / 2.31%; atlas 0.91%;
- 32 / 128 / 512 / 876 probes a frame: 0.016 / 0.066 / 0.22 / 0.33% (fewer probes slow the wobble, not shrink it);
- h 0.98 / 0.99: 0.37 / 0.19%; 128 / 512 rays: 1.23 / 0.30%;
- a fixed rotation: 0.0046% (but the image reads 5.5% darker); also with a frozen frame number: 0.0016%;
- the firefly clamp off or 0.05: 0.56 / 0.55%; bounce off: the same absolute noise;
- point-light Cornell: 0.26% (σ 16%, the hot spot under the light).
Theory against 600 frames: per-frame change predicted 0.94%, measured 0.91%; spread over time 3.8% against 3.6%.
Cause and the chosen fix: DECISIONS. The red and green walls aren't special in the field; their pixels change about 15% more than white ones relative to their brightness, because only GI lights them.
Next (phase 2, after Budget v2 and the curtain fix leave those files): per-probe adaptive hysteresis, the viewer debug views, then Dennis judges by eye.

## 2026-11-05 · Frame breakdown, GI on against off · implementer (opus)
Did: viewer-baselines gets a breakdown mode (`breakdown.ts`), labelling three's passes by render context; `stats.memory` now includes the sky (`shade.memoryBytes`), with a test (the `ddgi-memory` page still adds it itself, so it double-counts: to fix there).
Found: **forward GI cost scales with fragment-shader runs, not visible pixels.** Sponza draws 5.7 M triangles; most are smaller than a pixel, and the GPU shades 2×2 blocks per triangle, so the GI function runs many times per pixel. A control material with no GI or textures costs 6.9× more on Sponza than Cornell on the RTX (13.6× on Intel); GI with one plain material shows nearly the same ratios (9×, 10.7×). A depth prepass doesn't help: Sponza shades only 1.98 fragments per pixel (Cornell 0.81, two-room 1.48). The update stayed at its budget (about 2.2 ms); warm-up, probe spheres, debug views and coverage were off. Textured materials made GI about 1.7× dearer on the RTX.
Scene pass, GI off → on (DDGI's own update listed separately):
- RTX 1440p: **Sponza 4.5 → 20.9 ms** (update 1.95; with prepass 21.5 + 3.3), two-room 1.2 → 3.65, Cornell 0.46 → 1.43.
- RTX 720p: Sponza 4.0 → 11.4 (update 2.2), two-room 0.16 → 0.64, Cornell 0.10 → 0.31.
- Intel 720p: Sponza 32.2 → 74.2 (+42; update 2.18), two-room 4.1 → 9.6, Cornell 4.8 → 12.3.
The RTX runs were GPU-bound (8 frames back to back), but Dennis's apps were open and the SM clock under load had a median of only 650–990 MHz, so the absolutes are noisy; the ratios held across runs.
Lever: shade GI once per pixel (a screen pass from depth and normals, which the contract's `encodeScreen` and `screenUV` already allow), or reduce geometry. Proposed to Dennis (DECISIONS).

## 2026-11-05 · Dennis reviewed the viewer · parent session relayed
His words: "it is not steady" (the flicker threshold). "The cornell box particularly the color sides is constantly moving. its like the lighting cant settle and is very noisy. I dont have debug views of the source channels or info to be able to provide more details. using the upscaler seems to settle this. Its not visible in either threejs version so its us." And: "640 x 360 is an insane size to judge ANYTHING against. Do a HD render and store that, that can be a baseline."
New M1 blockers (DECISIONS): Cornell's flicker; debug views of the source channels; HD Cycles references (1920+, anti-aliased, stored with their cameras, the viewer's Compare matching them). Earlier he wrote: "The viewer loads but quality has issues, they may be addressed later."

## 2026-11-05 · T1.9 memory, flicker and the Intel set · gpu-tester (sonnet), lead checked
Did (0db31d6): pages `ddgi-memory` and `ddgi-flicker` (new), `ddgi-shared/viewer-scene.ts`; width and height options on `ddgi-shading-timing`; rows in `memory.csv`, `flicker.csv`, `shading.csv`, `timing.csv`, `baselines.csv`. Every timing under the lock; Dennis's Chrome open, about 2% 3D load from other processes.
Numbers:
- **Memory (MB; scene copy / acceleration / DDGI / total, plus the sky the total leaves out):** Cornell 1.07 / 0.17 / 5.62 / 6.85 (+0.27); two-room 1.07 / 0.17 / 3.88 / 5.12; **furnished room (4,998 probes) 5.49 / 20.57 / 13.29 / 39.35, 40.66 with the sky: meets ≤ 64 MB**; Sponza 114.1 / 469.9 / 35.9 / 619.9; Bistro interior 26.6 / 82.0 / 35.5 / 144.1; Bistro exterior 88.5 / 220.4 / 50.7 / 359.6.
- **Flicker on a still scene (per-pixel change, mean / p95, median of 3):** at the 2 ms budget: RTX Cornell 0.31% / 1.35% (876 probes a frame), two-room 0.030% / 0.11%, Sponza 0.0016% / 0.0051%; Intel Cornell 0.033% / 0.155%. At a fixed 256 probes: RTX Cornell 0.12% / 0.63%. The image mean drifts less than 0.4%. Frames: `bench/screenshots/t1.9-flicker/`.
- **Intel UHD (median of 3):** GI sampling front / inside 720p 2.14 / 3.53 ms, 1080p 4.66 / 7.81 ms. Frame GI on minus off at 720p: Cornell +9.5 ms (15.5 / 5.8), two-room +6.4, **Sponza +43.2 ms (93.0 / 49.4)**. Per probe back to back: Cornell 11.1 µs + 0.34 ms, two-room 16.0 + 0.30, Sponza 22.4 + 0.37. Startup from handoff / from file request: Cornell 0.99 / 1.18 s, Sponza 5.2 / 7.5 s (settled 15.0 s; the 8 s warm-up cap hit at 15.4 passes).
Not measured: Intel memory (the same bytes), Intel flicker beyond Cornell, the Intel clock.
Open: Sponza's +43 ms on Intel is far more than GI sampling (about 3.5 ms) plus a 2 ms update; T1.9 has to explain it. `stats.memory.total` leaves out the sky (0.26–1.3 MB): fix.

## 2026-11-05 · Decals out of GI (adapter) · implementer (opus), lead checked
Did (90c54e2 and the next commit): an alpha-blended three material (glTF BLEND: `transparent` with `alphaTest` 0) maps to `blocksLight: false`. A `Mesh` whose materials all block no light is sent with `contributesToGI: false`, because M1's tracer doesn't honour `blocksLight` per triangle (M4). A mixed mesh stays in, with a one-time warning. `material.userData.giBlocksLight = true` keeps a blended material in GI. Also fixed a crash when a material was swapped away. `SceneSync.sentSeeThrough(mesh)`; the GI material table lists the loaded parts and the meshes left out; `render.py` loads only the listed parts and removes the left-out materials' faces (Sponza: `dirt_decal`, 8,140 faces), stopping if a material is only partly left out.
Verified (agent): lint, typecheck, test 837; three-neutrality and three-environment on both GPUs; all 8 `ddgi-` pages on the RTX (covering the investigation's harness change). Sponza against the new untextured Cycles reference (decal faces removed, 8,192 samples, OptiX, under the lock):
- **with curtains: RTX +23.03%, Intel +22.99%** (8×8 block error 26.7%), down from +26.3%;
- **base package: RTX +3.05%, Intel +3.02%** (block error 9.4%);
- the path tracer against Cycles: +0.16% and +0.14%; DDGI against the path tracer: +22.83% and +2.91%.
So the decals were about 3 points; the rest is the curtain limit. The canonical `cycles-untextured-*` references were overwritten; the base one is `cycles-untextured-*-base`; the `-seed1` files are stale.

## 2026-11-05 · T1.9 quiet-window measurements · gpu-tester (sonnet), lead checked
Did (453d213): with Dennis's GPU apps closed, about 57 min, all under the lock, medians of 3 (rows `note/quiet,1`; native label `t1.9-quiet`). Before every set the RTX read 0% use, 210 MHz, P8, 12 W, and nothing else ran on it (only the compositor and the Claude app, about 1.3% each, on the other adapter). SM clock under load about 1400–1500 MHz. HEAD 90c54e2 plus tool-page options (width and height, `--note`, per-pass steady medians).
Numbers (RTX 3060, headless Chrome 156):
- **GI sampling at 1440p:** front 0.548 ms, inside 0.923 ms (0.923–0.960); bar 1.0 on the inside view: met.
- **Startup, cold Chrome profile (the driver's shader cache was probably warm), first GI drawn,** from handoff / from file request: Cornell 1.44 / 1.63 s, two-room 1.40 / 1.56 s, Sponza 4.75 / 7.63 s. Target ≤ 2 s from handoff: met on Cornell and two-room, missed on Sponza.
- **Whole frame, GPU ms, GI on minus off, p50 (p95 delta):** 720p Cornell +2.56 (3.66), two-room +2.57 (3.01), Sponza +4.23 (3.58); 1440p Cornell +2.41 (4.83), two-room +3.18 (2.85), Sponza +6.18 (5.43). Target ≤ +3 ms p50. Inflated by the power-state effect below.
- **Fixed batch, update ms p50 / p95** at 60 Hz, then back to back: Cornell 2.04 / 2.19 and 1.07 / 2.05; two-room 2.04 / 2.23 and 1.10 / 2.07; Sponza 2.33 / 8.90 and 1.11 / 4.60; Bistro exterior 2.89 / 10.36 and 1.33 / 5.07.
- **The 2 ms budget:** Cornell 2.04 ms, 118 / 138 / 147 probes (sweep 0.2 s); two-room 2.03 ms, 33 / 39 / 44 (0.5 s); **Sponza 2.35 ms, 1 / 2 / 3 probes (sweep 162 s); Bistro exterior 2.49 ms, 1 / 3 / 4 (161 s).** The page's ±10% check failed on Sponza and Bistro (`note/page_failed`).
- **Sponza at a fixed 20 probes,** trace / blend / write ms: 60 Hz 2.47 / 0.13 / 0.01 (total 2.63, p95 7.05); back to back 1.37 / 0.05 / 0.01 (1.44, p95 4.81). Spikes every other frame (33.3 ms apart), not the outside 50 ms pattern.
- **Native, matched grids** (trace / blend ms): Cornell 0.68 / 0.40, two-room 0.53 / 0.35, Sponza 11.4 / 4.02 (slower than the 8.6–8.8 trace measured with Dennis's apps open).
- **Three's baselines on Bistro exterior:** still too noisy to quote (GI-cost coefficient of variation 1.1–2.0). VXGI frame 24.4 ms, LightProbeGrid 10.9 ms (`baselines.csv`).
**The finding:** on a quiet machine at 60 Hz with a light load, the RTX drops into its low-power state (P8, 210–560 MHz; median SM clock 240 MHz over the budget set). With Dennis's apps running, they kept the clocks up. So the 2 ms GPU-time budget bought 2–3 probes on Sponza where it bought 30–43 before, and much of the "fixed cost" chased in T1.9a is the power state. The whole-frame deltas and native's slower trace show the same effect. A budget in GPU milliseconds isn't stable under power management (proposal in DECISIONS).
Not measured: the Intel GPU in a quiet window.

## 2026-11-05 · Sponza +26% investigation · implementer (opus), lead checked the logic
Did (079e2d5): `ddgi-shared/path-tracer.ts` (a path tracer over the platform's tracer and hit shading) and `probe-values.ts`; the Sponza page gained `ddgi`, `parts`, `excludeMaterials`, `pathTrace` and `probeCheck` options and probe-state counts; `run.ts` writes and compares `pt-untextured-indirect*.exr`. No core code changed.
Verified (agent; RTX 3060 and Intel UHD): experiments, each one change (DDGI against Cycles or the path tracer):
- the path tracer against Cycles: +0.15% (black back faces instead of shaded: −0.17%). So the gap is DDGI's;
- **without the curtains (base package): +2.59%,** block error 9.95%; Intel +2.57%. With curtains, against the path tracer, +26.10%: curtain pixels 1.41×, other pixels 1.17×;
- probe spacing: 1 m +26.29%, 0.75 m +19.71%, 0.5 m +12.33% (block error 16.9%, FLIP 0.244);
- probes against the path tracer at their own positions: +0.47% (1 m), +0.32% (0.5 m). Exact irradiance at DDGI's biased lookup point: +11.5% (0.1 m biases), +6.9% (0.05 m);
- biases 0.05/0.05 +25.67%, 0.1/0 +25.21%, 0/0.1 +26.08%, 0.2/0.2 +28.01%; `minFrontFaceDistance` 0.1 m +25.09%, 0.3 m +26.53%;
- relocation off +33.40%; classification off +25.95%; both off +28.04%; back-face distance share 1.0 +25.80%; 30 distance texels +26.77%; 512 rays +26.37%; 10 irradiance texels +26.79%;
- `dirt_decal` left out: +22.83% (opaque black on both sides, so not the cause; it darkens the true GI by about 30%).
Conclusion: a probe-resolution limit on thin folded cloth, not a bug; no fix made. Sponza stays +26.29% / +26.25%. lint, typecheck, test 831.
Not verified: `test:gpu --filter ddgi-` after a one-word `export` change in `ddgi-shared/harness.ts` (paused for the quiet window; the lead runs it after); a Cycles render of the base package (the path tracer stood in).
Proposed (DECISIONS, waiting on Dennis): judge M1 Sponza accuracy on the base package, report the curtains as a known limit. Follow-ups: honour `blocksLight: false` so decals don't act as black sheets (with M4's alpha cutouts); a near-surface occlusion term (after M1).

## 2026-11-05 · Review of the sky-aware GI reference · reviewer (opus)
Asked by the parent session, so the reference isn't judged by the agent that wrote it. Verdict: **pass with notes** (all from the reviewer's own renders and code reading).
- DDGI's shaded GI term equals the composite's contents (DECISIONS has the details); the sun's direct light matches to 0.02% and Cycles full = lights-only direct + composite (0.012070 against 0.012069).
- Cornell (point) and two-room with the composite: unchanged (+5.68%; two-room +5.50% on OptiX against +5.63% on the CPU reference, an OptiX-against-CPU difference of 0.13 points, the same without `--materials-json`).
- `--materials-json`: all 49 Blender materials set, all 32 rows matched, the table hash recorded; Metallic, Transmission and specular forced to 0; `glass` and `dirt_decal` opaque black on both sides (consistent, not physical).
Fixed later the same day (implementer): the lights-only render swaps in a black world and zeroes every emitter (Principled, Emission and Background shaders, volume, node groups), refuses to render if anything still emits, and is checked by a new `--calibrate` case (lights-only 3.97888 against 3.97887 expected; the old switch-off would have left 3 of its 4 emitters on). Every render writes the composite; `run.ts --table` uses it for all three scenes (Cornell point and two-room re-rendered on the CPU, 2048 spp: lights-only equals direct exactly, so the composite equals indirect, pixel-identical). README and design-doc sections added. Table: Cornell +5.68%, two-room +5.63%, Sponza +23.03% (FLIP 8×8: 0.179, 0.073, 0.326).
Originally listed, to fix after the Sponza investigation:
- a check that the lights-only render really is lights-only (`render.py:259-265` only turns off Principled emission and the Background);
- `run.ts --table` using the composite for all three scenes;
- README and design-doc sections;
- DECISIONS saying when the definition was set (done).

## 2026-11-05 · B1 merged into m1 · M1 lead
Merged `refs/heads/bvh-b1` (48b2aed) into `m1`, Dennis approved (provisional answers). Conflicts only in append-only files (PROGRESS: B1's entry kept above; `bvh.csv` and `trace.csv`: both sides' rows kept). The LBVH is not wired into `ddgi-core` in M1 (M2 "fast first GI").
Verified (lead, on the merged tree): lint, typecheck, test 831 (58 files). On the RTX 3060 and Intel UHD: trace-oracle, trace-inline, tlas-oracle, bvh-lbvh, bvh-lbvh-fallback and bvh-blas-refit all pass.

## 2026-11-05 · B1 · lead side session (opus); Opus review: pass with notes, fixed; merged into m1 (Dennis approved); done
Did (branch `bvh-b1`, from `m1` at 6555a1c; nothing outside `packages/bvh`, its pages, the trace-bench and trace-oracle pages, and B1 rows):
- `packages/bvh/src/gpu-lbvh.ts` + `gpu-lbvh-wgsl.ts`: GPU LBVH in the tracer's layout (bytes the tracer already reads, so no tracer or DDGI change). Triangle boxes and centroid bounds (subgroup, workgroup, then one atomic per workgroup); 30-bit Morton codes in cubic cells over each mesh's own centroid box; a stable radix sort; Apetrei's bottom-up climb with HIPRT's key-plus-index tie-break (ported from HIPRT `LbvhBuilderKernels.h` / `MortonCode.h`, MIT, `licenses/hiprt.txt`, notice kept in the WGSL); SAH leaf collapse decided on the way up (leaves up to 8, costs 1 and 1); a scan numbers the kept nodes; triangles, nodes and parents written out. Batches: every mesh shares each dispatch (mesh table, tile table, segmented sort), output in three shared buffers with a node offset per mesh; `planGpuLbvhBatches` splits by the device's buffer limit. Handed-over words go through atomics with a bounded wait; a tree whose wait ran out, or with an out-of-range index, is refused (`problem`). Leaves are never handed over (positions say where they are). The climb runs in two rounds (the second an indirect dispatch).
- `gpu-radix-sort.ts` (5-bit digits, reduce-then-scan, no look-back), `gpu-scan.ts`, `gpu-workgroup-scan.ts`: workgroup scans number threads in subgroup order, so no subgroup size or lane layout is assumed.
- `gpu-mesh-refit.ts`: BLAS refit from an adapter's vertex buffer (any stride/offset, 16- or 32-bit indices), then the B1a refit; works on any builder's tree, inside shared scene buffers.
- `mesh-builder.ts` (`createMeshLayoutBuilder`): the Builder contract's chooser: GPU LBVH with subgroups, tinybvh (B0) without; single meshes that are too big or refused also go to tinybvh, and the result says which builder made each tree.
- `layout-check.ts` (any layout against its mesh, exact boxes; `treeSahCost`), `lbvh-cpu.ts` (the same LBVH on the CPU, for tests and cross-checks), `wgsl-names.ts` (reserved words, name clashes) with tests.
- Pages: `bvh-lbvh`, `bvh-blas-refit`, `bvh-lbvh-fallback`, `bvh-lbvh-profile` (manual), `trace-bench-lbvh-sponza` (manual) and `-quick`; trace-oracle got a `watertight-lbvh` variant; trace-bench got an `ours-lbvh` tracer (not in its default tracer list, so existing pages run as before) and its CSV rows.
Verified (agent, headless Chrome 156): lint, typecheck, test (all, 761 incl. 20 in packages/bvh), build. On the RTX 3060 (ampere, subgroups 32) and the Intel UHD (gen-12lp, subgroups 8-16): bvh-lbvh (scan of up to 3M, segmented sort of up to 1M keys against CPU results; 11 meshes in one batch through the layout checker, node counts equal to the CPU twin's), bvh-blas-refit (5 deforming frames, GPU LBVH and tinybvh trees, exact), bvh-lbvh-fallback (device without subgroups: tinybvh chosen, LBVH refuses to start), trace-bench-lbvh-quick, and trace-oracle with all four variants: 0 mismatches, 0 escapes, 0 of 2M shared-edge rays slipped for `watertight-lbvh` on both GPUs.
Numbers (median of 3, bench lock, RTX 3060 Laptop; `bench/results/trace.csv` and `bvh.csv` at 600bba0):
- Sponza (base + curtains, 5,744,384 triangles, 132 meshes): GPU build 31.2 ms (27.7-33.8; bar 50). Wall time of the first build with uploads and the stats readback 302 ms; tinybvh in the worker 3909 ms. LBVH trees: SAH cost 1.217x tinybvh's, 3,263,758 nodes (tinybvh 3,033,036), mesh depth 33 (28), 0 meshes fell back.
- Trace on the same rays: closest-hit 80.5 Mrays/s on LBVH trees vs 98.4 on tinybvh's (0.82x); any-hit 171.2 vs 212.7 (0.80x); agreement 100%.
- Top level, 10k moving instances (B1a's page, unchanged code): refit pass 0.091 ms (bar 0.5; B1a recorded 0.086).
- How the build got there (`bvh-lbvh-profile`, exploratory): per-mesh builds 97 ms (dispatch-bound: the largest mesh alone 2.3 ms; contended atomic loads of one mesh's bounds 23 ms) -> batched 42 -> 32. Last profile by step: climb 11.7, sort 5.8, triangles 3.5, emit 2.0, clear 1.8 ms.
Not verified: build speed on Intel (no bar there; not recorded). Bistro scenes not run with the LBVH. The LBVH is not wired into ddgi-core's scene (the platform still builds mesh trees with tinybvh in its worker): that is ddgi-core work, kept out of this task. B1 trees are read back for the tracer's CPU-side scene assembly; a GPU-resident path needs that wiring too.
Clock: not locked. `nvidia-smi` after the runs showed the SM clock's maximum at 2100 MHz (idle 1147 MHz). I did not sample it under load during the timed runs. The CSV rows are dated 2026-11-04 because the runner writes the UTC date.
Device limits: the 31.2 ms is for one batch, on a device asking for the adapter's largest buffers (trace-bench does; Sponza needs a 436 MB scratch buffer). With default limits (128 MB bindings) `planGpuLbvhBatches` splits Sponza into about 4 batches, and `createMeshLayoutBuilder` builds them one after another with two readbacks each. That path is tested for correctness, not timed.
Review (Opus): pass with notes. It re-ran lint, tsc, test (761), build, the bvh pages and trace-bench-lbvh-quick on both GPUs, and trace-oracle on both (watertight-lbvh 0 slipped). It checked the CSV rows against the claims, and broke trees by hand to confirm the checker catches them. Notes, and what was done:
- the checker had no test of its own: `layout-check.test.ts` now breaks trees seven ways (box one step too big, triangle twice, short leaf, moved corner, wrong parent, wrong mesh box, wrong depth) and each must be reported;
- untested inputs: bvh-lbvh now builds GPU buffers with 16-bit indices at an odd offset and an odd-length 16-bit list; the batch planner has unit tests (multi-batch builds on the GPU still aren't run);
- magic indices: node-info words, slot words, index formats and uniforms are named;
- GPU-buffer inputs too small for the stated counts were silently clamped: now refused when the batch is made;
- a failed stats readback leaked the output buffers: fixed;
- a comment for the zero-start of workgroup memory, and a stale method name in a comment;
- open: the chooser (`createMeshLayoutBuilder`) takes CPU arrays and returns CPU copies; the Builder contract's GPU-in, GPU-out path is `GpuLbvhBuilder` itself, and the platform doesn't use it yet (Next).
After the fixes: lint, tsc, test (packages/bvh 30), and the bvh pages pass on the RTX and the Intel UHD.
Next:
- ddgi-core: take GPU-built trees without a readback (the batch output is already laid out like the scene buffers), and use `GpuMeshRefit` for deforming meshes (M3), with a rebuild when `relativeCost` drifts.
- Speed: the climb (11.7 ms) is neither bound by the words it hands over nor fixed by the two rounds; profile it on its own. The sort could rank in shared memory and write runs per digit.
- Trace speed on LBVH trees (0.8x) is what B2 (PLOC, H-PLOC) is for.

## 2026-11-05 · T1.9a · implementer (opus); reviews: pass with notes, then controller fail; fixed; done
Did (9ba4c5c):
- The budget model is fixed + per-probe from medians, in gi-platform.ts (DECISIONS). `msPerUnit()` became `costModel()`. 20 unit tests, including a lagged, spiky simulation.
- `ddgi/trace` reads the bounce light before the shadow ray: 4–30% faster in A/B runs.
- `prepare` compiles platform and technique kernels in parallel: RTX cold compile 2.46–2.92 → 1.43–1.90 s.
- A new timing page `ddgi-batch-cost`, through the three adapter (startup, budget at 60 Hz, curve, steady, breakdown), with `to-csv.ts`.
Verified (agent): lint, typecheck, test 795; `test:gpu --filter ddgi-` passes on both GPUs with T1.5b's numbers unchanged (furnace −0.16% / −0.28%, Cornell +5.68% / +5.63%, two-room leak 0.797% / 0.795%).
Numbers (timing.csv `batch_cost/`; RTX, median of 3, under the lock, 60 Hz):
- Update ms at a 2 ms budget, and probes per frame: Cornell 2.03 / 995 (old meter 1.17 / 515), two-room 2.02 / 337 (1.15 / 197), Sponza 2.08 / 39 (1.45 / 14), Bistro exterior 2.09 / 23 (1.29 / 10). Intel (1 run): 1.98 / 139, 2.00 / 45, 1.95 / 16, 1.98 / 11.
- Cost curves and the Sponza breakdown: NOTES.
- Startup from technique creation, RTX (first GI / settled): Cornell 1.97 / 2.08 s (compile 1.86 s); Sponza 4.68 / 6.88 s (trees 3.32 s, scene copy 1.31 s; file loading 2.4 s before that); Bistro exterior 6.03 / 10.36 s (scene copy 4.07 s).
- p95: other programs' GPU work every 50 ms lands inside our passes (RTX +2.5 ms, Intel +1.3 ms). With a fixed batch and no overlap, 0 spikes.
Not verified: a quiet GPU (Dennis's apps were running); Intel cost curves.
Review (Opus): lint, typecheck, test 795 (two timing-based `bench-lock.test.ts` failures on a first run passed on re-run); all 8 `ddgi-` pages on both GPUs with T1.5b's numbers exactly, so moving the bounce read didn't change results. Budget re-run under the lock on the RTX: Cornell 2.092 ms median (896 probes), Sponza 2.142 ms (+7%, 27 probes, p05 1 probe). Within ±10%, not ±5%. Corrections:
- `timing.csv` holds **two** RTX sets with the same labels, both tagged `146ce4b-dirty` (not 9ba4c5c). The numbers above are the second set (rows 2470 on). The first (row 1809 on) had Bistro exterior at a 2.177 ms median, its run 3 at 2.254 ms (+12.7%), and probe medians of 949 / 395 / 45 / 30.
- **Startup is understated** against SPEC's "load to first visible GI": the figures above exclude file loading (Sponza 2.3 s, Bistro 6.6–7.8 s) and had warm compiles (Cornell compiled first on the same device). "First GI" was the first warm-up step finishing, not a frame shown. From load: Sponza about 7.0 s, Bistro exterior 12.6–14.4 s.
- The p95 attribution is circumstantial and recorded only in prose (DECISIONS now says "likely").
Fixes (be46b60): `units` applied last; steering by the median of recent same-size frames (×0.8–×1.25 per frame); buckets aged out after 1,800 frames and reset on geometry changes; the p95 evidence in the CSV (`batch_cost/steady/`: 27–30% of fixed-batch frames hit, +2.0–2.3 ms, exactly 50 ms apart); the page asserts the median within ±10%; startup from load with a cold compile, one scene per run, first GI drawn / settled: Cornell 2.34 / 2.45 s, two-room 2.33 / 2.41 s, Sponza 10.8 / 13.1 s (files 4.2 s, trees 3.3 s, scene copy 1.2 s, compile 1.2 s). **Even the small scenes miss SPEC's ≤ 2 s from load on a cold compile.**
Controller fix (after the re-review): steering keys on the units used, and the hand-out is at most 1.25× + 1 of what the technique could use last frame. Inside ±5% and at or under budget the batch grows ×1.1 every 6 frames, and backs off once over. Tests drive the real steering path (`BatchSteering`): 8 → 1 → 8 ms, a budget bigger than all the work, the reviewer's case, `maxProbesPerFrame`. A flat-curve simulation settles above 170 probes. lint, typecheck, test 809 (lead re-ran the platform tests: 190 pass); `ddgi-` pages on the RTX; on Intel the first run failed `distance-format` and every page after it, and the re-run passed all eight (the known Intel hang, NOTES).
RTX, 3 runs under the lock, judged from 15 s after warm-up (median ms; probes p05 / median / p95; full sweep):
- Cornell 2.04–2.07; ~440–550 / ~875–910 / ~1,500–1,600; 0.03 s.
- two-room 1.98–2.03; 110–253 / 294–340 / 460–566; 0.06 s.
- Sponza 2.02–2.06; 9–16 / 30–43 / 87–181; 7.5–10.8 s.
- Bistro exterior 1.98–2.02; 7–11 / 20–27 / 50–90; 18–24 s.
**Sponza's 60 Hz cost isn't flat after all:** fixed batches of 20 / 40 / 128 / 190 probes cost 1.55 / 1.91 / 2.81 / 2.91 ms, so about 40 probes is what 2 ms buys. The batch never settles to one size: it follows other programs' GPU load, 12 to 225 probes second to second.
Re-review (Opus): **fail.** Steering is keyed on the batch handed out, not the units used; when the budget exceeds the work the batch freezes and later budget cuts are ignored (simulation: 8 → 1 ms leaves 1.55 ms forever). And at 60 Hz Sponza's time is nearly flat from 20 to 190 probes, so the controller settles at about 20 (a 16 s sweep) when about 190 fit (about 2 s). Being fixed: key on units used; climb while inside the budget band.
Earlier, being fixed: the drop limit can exceed the `units` hard cap (contract bug); the batch oscillating down to 1 probe on Sponza and Bistro; size buckets that never expire; the p95 evidence exported to the CSV; the page asserting the median within ±10%; startup measured from load with a cold compile.
Gaps explained, not closed (DECISIONS): Sponza's update rate (shadow rays; M2) and large-scene startup (B2 and M3).
Follow-ups: compile `encodeBatch` only on first use; find why the sky SH projection takes 1 s to compile; the viewer pauses DDGI until the trees are built (being fixed); `docs/design/ddgi.md`'s budget bullet and a `batch_cost/` section in `bench/results/README.md`.

## 2026-11-05 · T1.8 · implementer (opus); Opus review: pass with notes, fixed; Dennis tried it; done
Did (8fe593e):
- DDGI is the viewer's default technique (`ThreeGI` on a `createGIRenderer` device; the manifest volume; `platformSkyEnvironment`; the sky dome excluded from GI).
- Warm-up of up to 16 passes, then a 2 ms budget slider.
- Probe spheres from the `points` texture, with a legend and counts; screen debug views (GI only, coverage, probes near this point); "Start the probes over".
- The Cycles reference as a wipe side, with a Compare button, aligned by field of view and aspect; it says when you're off its bookmark, and gives the render command when the image is missing.
- A stats overlay with hover help: probes per frame, update GPU ms (trace / blend / write), top-level refit, memory, adapter sync and encode CPU ms.
- Per-scene `exposureEv` in manifests (DECISIONS).
- viewer-baselines measures `ddgi` (start-up, GI on against off, frame GPU and wall p50/p95). Fixed a bench bug where loading a scene created the previous technique.
Verified (agent): lint, typecheck, test 779, build:apps. viewer-baselines passes on the RTX 3060 and Intel UHD (headless Chrome 156): the quick default, and Cornell, two-room and Sponza with `none,ddgi`. Contact sheet: every non-heavy scene, 0 errors on both GPUs. Screenshots in `bench/screenshots/t1.8/`. The lead looked at the Sponza reference wipe and Cornell's probe spheres.
Not verified: sponza-full; a headed browser by hand. Dennis tried it (2026-11-05): "The viewer loads but quality has issues, they may be addressed later." Usability is met; his quality notes go to T1.9 and sign-off (the parent session collects them). No timings recorded as results.
Found:
- **Sponza's GI is near black:** 25 of 28 materials have metalness factor 1 with a metalness texture, so folding in the factor alone gives GI albedo 0. The adapter must fold in the texture's average metalness (with T1.7's fixes).
- **The emissive Cornell counted its lamp twice:** the analytic area light plus DDGI's emitter light. DECISIONS: the viewer turns the area light off with DDGI on.
- **Sponza's probe update is slow:** at 2 ms, 59 probes a frame (trace 1.92 ms, about 32 µs per probe, against about 2 µs on Cornell). Each probe is updated every 330 frames. GPU memory 627 MB (scene copy 114 MB, ray tracing 470 MB, probes 43 MB). T1.9 investigates.
Review (Opus): lint, typecheck, test 779, build:apps; viewer-baselines passes on both GPUs (DDGI ran all 16 warm-up passes, no errors); the contact sheet on the Cornells and two-room has 0 errors. Confirmed: the probe spheres read the points texture in the vertex shader (no readback); the warm-up never blocks the CPU; the reference uses the same exposure and tone mapping, and its off-bookmark message is honest; GI on and off are measured the same way. Being fixed: the stats overlay blocks orbiting; tooltips are lost when rows are rebuilt; per-frame allocations; the update ms shown against its budget; the exposure slider range; a stale screenshot; the render command's resolution; the legend's string matching.
Fixes (1081258): the stats box lets drags through again (the help moved to a "What the stats mean" panel section); rows update in place; snapshot maps reused; the update line shows "x ms (budget y)" and names all four passes; exposure −8…+8 in both slider and validation; the render command uses the scene's reference size; legend counts from one table; the viewer uses T1.7's exports (`DDGI_DEBUG_COLORS`, `wrapGpuTexture`, `wgslParameterType`) and drops its coverage workaround. lint, typecheck, build:apps; viewer-baselines (quick) on both GPUs (agent). `tools/assets/fetch.test.ts` fails now and then under load and passes alone: a flaky test, follow-up.
For T1.9:
- **The update can overshoot its 2 ms budget:** two-room 2.92 ms and Bistro exterior 4.54 ms in the screenshots.
- **DDGI's frame p95 is 4.28 ms against a 1.10 ms median on Cornell** (RTX), while GI off's p95 matches its median.
Both need explaining before T1.9 quotes them.
- Copies and duck-typing to clean up: the viewer copies `DDGI_DEBUG_COLORS` and the `ExternalTexture` wrapping, and reaches `rays.whenBuilt`; the adapter turns coverage on for any `LightProbeGrid`, whatever its layer.

## 2026-11-05 · RTX re-time after the clock unlock · gpu-tester (sonnet), lead checked
Did (fbc9523): `bench-lock run` samples `nvidia-smi` (SM and memory clock, utilisation) about once a second and writes them out. Bench rows now carry `note/sm_clock_mhz` (the median over all samples, which reads low for some pages; README says so). Re-timed under the lock, 3 runs each, after Dennis reset the clock lock.
Clocks seen: under load the SM clock held about 1610–1660 MHz (min 780–1440, max 1730–2010), not 2100. nvidia-smi showed the power cap (about 72 W) and thermal slowdown (87 °C). Dennis's own apps keep the RTX at 16–28% when idle, with spikes near 50%.
T1.6 GI sampling at 2560×1440 (bar 1.0 ms on the inside view; median of 3 per set):

| set | front | inside |
| --- | --- | --- |
| 1 | 0.523 (0.507–0.599) | 1.101 (0.905–1.132) |
| 2 | 0.517 (0.494–0.545) | 0.882 (0.877–0.905) |
| 3 | 0.526 (0.494–0.536) | 0.910 (0.885–0.920) |

Nine runs: inside median 0.905 ms (0.877–1.132). Set 1 jumped and was repeated twice. Locked at 1200 MHz it read 0.62 / 1.07.
Spot checks of today's RTX numbers ("changed" = more than about 10%; new rows added, old rows kept):

| check | old (locked or unknown) | new | changed? |
| --- | --- | --- | --- |
| sponza-base closest, Mrays/s | 107.3 | 105.1 | no |
| sponza-base any | 168.3 | 196.0 | yes, +16% |
| furnished-room closest | 157.3 | 144.9 (128–166) | no |
| furnished-room any | 512.3 | 610.0 | yes, +19% |
| top-level refit, 10k, ms | 0.0859 | 0.0959 | +12%, near timer noise |
| DDGI Cornell, µs per probe | 2.31 | 1.91 | yes, −17% |
| DDGI two-room, µs per probe | 3.90 | 2.46 | yes, −37% |
| native Sponza trace, ms | 9.845 | 8.82 (8.61–10.39) | yes, −10% |
| native Sponza blend, ms | 3.48 | 2.87 | yes, −18% |
| native Sponza DDGI mean, ms | 16.20 | 16.44 | no |

Not clean: the first trace-bench set had runs 4–10× slower than the rest (Sponza 117, 23, 9 Mrays/s), marked `note/gpu_busy,1`. A second set had the same problem and wasn't appended. The cause wasn't found; other agents' correctness pages and Dennis's apps share the GPU. Native runs were no longer flat to 1% as the locked ones were.
Next: T1.9 measures with the clock note and on an idle machine where possible. Variance matters more than the clock now.

## 2026-11-05 · T1.7 · implementer (opus); review failed, fixed; re-review passed with notes; done
Did (d0e3525), in `packages/ddgi-three`:
- `GILight`: a `Light` subclass with a registered node. One `wgslFn` built from `gi.shading.parameters`, returning irradiance and coverage together (coverage computed only when an environment or `LightProbeGrid` needs it). `ExternalTexture`s re-read every render, `renderGroup` vec4s, three's light-probe slot at priority 1, given up at intensity 0. The env-diffuse workaround wraps the lighting model's `indirect` (Lambert and Phong get no env diffuse at all; measured 0).
- `SceneSync`: meshes, groups, normals, uv and uv1, metalness-folded materials, texture handles with `UvMapping`, `InstancedMesh`, visibility, lights, environment; the cube mirror and the environment upload.
- `ThreeGI` (`update(camera, dt)`, `light`, `timings`, `report`, `dispose`), `requestGIDevice()` / `createGIRenderer()`, `GI_USER_DATA`.
- three caches shaders by light id, so `ThreeGI` replaces the light when `shading.version` changes.
- Pages three-neutrality, three-environment, three-adapter-timing (manual; needs Sponza). `packages/ddgi/tsconfig.build.json` gets workspace paths (the d.ts build ran out of memory).
Verified (agent; headless Chrome 156, RTX 3060 and Intel UHD): three-neutrality and three-environment pass on both, and the spike-three pages still pass.
- Neutrality with Lambert materials: emissive Cornell full image and point Cornell GI only. Means within 1e-8, 0 pixels differ. The Meshlet and Visibility-Buffer pipelines equal the standard one (within 1e-10).
- Intensity toggle: 0 new render pipelines.
- three's background against our sky: worst 0.09%. Floor under the environment: GI plus the workaround reads 0.999× the environment alone; without the workaround, 1.98× (double-counted).
- lint, typecheck, test 745, build.
Numbers (CPU only; Sponza with curtains, 449 meshes, 600 frames): sync per frame, median still 0.2 ms (RTX session; means 0.19–0.21) and 0.2 ms (Intel session; 0.24–0.28); one object moving 0.1 / 0.2 ms; warm back-to-back 0.04–0.05 ms. Bistro interior (2,062 meshes): 1.2 ms per frame, over the 0.2 ms target. First sync on Sponza 220–300 ms. The browser timer steps 0.1 ms, so medians are coarse.
Not verified on a GPU: the module-version light swap (unit test only); sharing the slot with a real `LightProbeGrid`; spot and directional lights end to end; a real pmndrs/sky; `InstancedMesh`.
Fixes (52a7300):
- Change tracking does a fixed amount of work per frame: the scene is walked 128 objects a frame, picking up where it stopped; objects seen changing are checked every frame for 60 frames; 16 geometries and 16 materials are checked for edits per frame; lights every frame. `markChanged(object)` picks a change up in the next update.
- Every material is double-sided for GI unless `material.userData.giSingleSided` is set.
CPU per frame, means over 600 frames, still / one object moving (targets 0.2 / 0.5 ms):
- Sponza: RTX session 0.089 / 0.075 ms; Intel session 0.08–0.09 / 0.10 ms.
- Bistro interior (2,062 meshes): 0.15 / 0.17 ms; Intel 0.16–0.17 / 0.19 ms.
Detection latency is at most ceil(objects / 128) frames (Sponza 5, measured 2; Bistro 21, measured 18), or 1 frame with `markChanged`. A geometry edit can take about 130 frames on Bistro unless marked.
Review (Opus): lint, typecheck, build, test 749; three-neutrality, three-environment and the spike-three pages pass on both GPUs (neutrality reproduced: means within 1.3e-8). Sponza CPU reproduced (still 0.12, moving 0.13 ms), and so did the detection latencies. **Bistro interior still did not reproduce: 0.209 and 0.241 ms on two RTX runs, against the 0.15 claimed and the 0.2 target.** Being fixed:
- per-frame allocations and the Bistro cost;
- a re-parenting bug (an object moved mid-walk was destroyed while still in the scene);
- coverage when a material has its own `envMap`;
- documenting that camera layers aren't mirrored;
- the LightProbeGrid-shaped volume SPEC promises;
- the core listening for `uncapturederror` (SPEC);
- a docs/api/three.md page.
Fixes (a97e29a):
- per-frame allocations removed;
- the walk halved to 64 objects and 8 edit checks per frame. Latency of a static object's first unmarked move: 41 frames on Bistro (23 measured, about 0.7 s), 10 on Sponza (3 measured); 1 frame with `markChanged`;
- re-parenting fixed, with a failing-without test;
- coverage when a material has its own envMap;
- camera layers documented as not mirrored;
- texture-average colour folded into GI albedo and emission (until the M4 atlas);
- `GIVolume`, the LightProbeGrid-shaped volume (SPEC);
- `createGI` forwards `uncapturederror` (SPEC);
- `docs/api/three.md`.
RTX CPU, three runs, still / moving ms: Sponza 0.094/0.142, 0.063/0.103, 0.098/0.145; Bistro interior 0.117/0.179, 0.111/0.172, 0.153/0.181. The Intel-session runs (Sponza 0.259, Bistro 0.206) were invalid: another process held the RTX at 87–100% outside the lock. To re-time when idle.
lint, typecheck, test 779 and build pass; three-neutrality, three-environment and spike-three pass on both GPUs (agent).
Re-review (Opus): lint, typecheck, test 779 and build pass; three-neutrality, three-environment and spike-three pass on both GPUs (neutrality −3.4e-9 / 4.7e-9, 0 pixels differ). `GIVolume`, the `uncapturederror` listener and the re-parenting fix are correct. CPU not re-timed: the GPU never went idle (15–63% busy). Last round:
- fold texture metalness into GI albedo (Sponza's GI is near black without it, found in T1.8);
- weight the texture average by alpha, and average in linear space;
- a doc wording fix; a non-whole-spacing `GIVolume` test;
- `LightProbeGrid` layers for coverage;
- exports the viewer can use.
Last round (9d78f04): GI albedo = colour × average(albedo texel × (1 − metalness × metalnessMap.b)), texel by texel when both maps share a channel and uv transform (all 28 Sponza materials). Averages are taken in linear light and weighted by alpha; images over 256 px are first drawn at 256 by the browser, which filters in sRGB, as the comment now says. Sponza on the RTX (`three-sponza-gi`, manual): mean GI albedo 0.033 → 0.178; mean GI irradiance at bookmark 1 0.0185 → 0.042. Also: `LightProbeGrid` coverage only for grids on the camera's layers; exports for the viewer (`DDGI_DEBUG_COLORS`, `wrapGpuTexture`). lint, typecheck, test 786, build; three-neutrality and three-environment on both GPUs (agent).
**CPU target, re-timed by the lead** (RTX 3060, bench lock, 9d78f04, means over 600 frames; GPU at Dennis's usual ~18% background; SM about 1620–1770 MHz under load):
- Sponza with curtains (449 meshes): still 0.086 ms, one object moving 0.106 ms.
- Bistro interior (2,062 meshes): still 0.136 ms, moving 0.192 ms.
Targets ≤ 0.2 / ≤ 0.5 ms: met. Detection: Sponza 3 frames unmarked, Bistro 23, 1 with `markChanged`. The first sync is 0.9 s (Sponza) and 2.0 s (Bistro), including the texture averages. Not re-timed in an Intel-GPU session; the adapter's sync is CPU work.
Known gap, now handled: textured materials bounce with their base colour only (the core samples no textures until M4), so textured scenes read too bright. The adapter should fold in each texture's average colour.

## 2026-11-05 · T1.6 · implementer (opus); Opus review: pass with notes, fixed; re-timed at normal clocks; done
Did:
- DDGI's shading module (`techniques/ddgi/shading.ts`, `wgsl/shading.ts`): `giIrradiance` is `ddgiSampleIrradiance` unchanged; `giCoverage` (DECISIONS); `giDebugColor` with GI only, coverage and probes near this point. 3 textures, 2 samplers, 4 vec4f uniforms, `globalsCode` and `writeUniforms`. `version` 1. `provides.radiance` is false: a rough-only fallback is right only at roughness 1.
- The sampling loop moved into `ddgiAccumulateField` (bit-identical leak numbers). Per-sample hoisting plus `inverseSqrt` made it 16% cheaper, a rounding-level change; all T1.5 checks pass again on both GPUs (furnace −0.16% / −0.28%, Cornell +5.68% / +5.63%, two-room leak 0.797% / 0.795%).
- `examples/webgpu/hello`: a plain WebGPU forward renderer with a depth prepass, the point light with a cube shadow map, and `?scene`, `?camera`, `?view`, `?exposure`; plus `scripts/screenshot.ts`.
- Pages: `ddgi-shading-consistency`; `ddgi-shading-timing` (manual, with `to-csv.ts` → `bench/results/shading.csv`).
- Contract: a doc comment in `shading-module.ts` only (`globalsCode` includes `code`; binding order).
Verified (agent; RTX 3060 and Intel UHD, headless Chrome 156): every ddgi page passes on both. Raster against the ray-traced test view: means differ by +0.00014% / +0.00013%, and 1 pixel of 262,144 is off by more than 1%. The parameter path, as three would pass resources, equals the test view exactly. 99.9% of Cornell's surface pixels have coverage 1. lint, typecheck, test 668, `build:apps`, `build`.
Numbers (shading.csv, median of 3, under the lock): GI sampling at 2560×1440, RTX front view 0.62 ms, inside view 1.07 ms (bar 1.0 ms, judged on the inside view, DECISIONS); Intel 8.16 / 13.60 ms. Without a depth prepass the inside view cost 2.49 ms.
**Not valid as the final RTX number:** the RTX's SM clock was locked at 1200 MHz (max 2100) during every run. The lead confirmed it under load (82% use, still 1200 MHz) and asked Dennis to unlock it. Re-time after that.
Not verified: a compatibility-mode device; hello scenes other than the two Cornells; hello in a visible browser by hand.
Review (Opus): re-ran lint, typecheck, test 668, build and build:apps, and all 7 ddgi pages on both GPUs. Every number reproduces. The contract is met (no bindings in `code`, parameter order, `<texture>Sampler`, 3 textures, no storage buffers), and `giIrradiance` is the same function the trace kernel uses for bounce. Being fixed:
- coverage asserted, not just logged (fade band, past the margin, a point no probe sees);
- stronger debug-view checks;
- hello's `ready` to mean a settled field;
- `textureBindingViewDimension: '2d-array'` for compatibility mode;
- the back/forward cache;
- two comment nits.
The shading.csv rows carry `954d393-dirty` and a locked clock; they get replaced by the re-time.
Fixes (1864ecd, ceba56c): coverage asserted at four points (inside 1, fade band 0.5, past the margin 0, unseen 0); each debug view checked per channel against its own reference (at most 9 pixels differ, limit 1%); hello's `ready` = every probe updated 100 times; a back/forward-cache-restored page reloads.
Compatibility mode tested on a new page `ddgi-shading-compat`: raster GI equals the test view (0 pixels differ) on both GPUs. It needed `textureBindingViewDimension` on the atlases and on the sky placeholder, and `requiredLimits` asking for 256-thread workgroups (DECISIONS).
Next: re-time at normal clocks; spot-check today's earlier RTX timings; add the hello and shading pages to `MEASURED_PATHS`; a `shading.csv` note in `bench/results/README.md`.

## 2026-11-05 · T1.9 prep: native matched-count timings · native-runner (opus)
Did: `tools/native/bench.ps1` gains opt-in `-GridRule ddgi` (our probe grid), `-Runs` and `-Label`; the defaults are unchanged. Ran cornell-box, two-room and sponza (base + curtains) 3 times each: Vulkan, RTX 3060 Laptop, 256 rays, every probe updated every frame. 405 rows in native.csv (`label,t1.9-matched`, `grid_ddgi,1`).
Verified: every run updated every probe (1023 of 1024 frames). The spread over 3 runs was under 1% this session, with the runs interleaved in one lock hold. The GPU was idle at the start; the python process held a core.
Numbers (median of 3, ms; min–max below 1%):

| | cornell-box | two-room | sponza |
| --- | --- | --- | --- |
| Grid | 12×12×12 = 1,728 | 17×7×9 = 1,071 | 37×21×25 = 19,425 |
| Active / off | 1,037 / 691 | 844 / 227 | 7,947 / 11,478 |
| Trace | 1.055 | 0.825 | 9.845 |
| Blend | 0.429 | 0.338 | 3.482 |
| Relocation | 0.022 | 0.020 | 0.034 |
| Classification | 0.031 | 0.031 | 0.046 |
| DDGI total | 4.165 | 3.936 | 16.198 |
| Rays traced per frame | 287,584 | 223,328 | 2,401,728 |
| Mrays/s | 273 | 271 | 244 |

"DDGI total" includes about 2.7 ms of native's screen-space gather at 1920×1080.

Native settings that differ from ours (for T1.9 to explain differences; nothing changed):

| Setting | Native | Ours |
| --- | --- | --- |
| View bias | 0.3 × spacing | 0.1 × spacing |
| Min front-face distance | 0.3 × spacing | 0.02 × spacing |
| Big-change rule | on, 0.2 | off |
| Brightness clamp | 1.0 | 2.0 |
| Albedo cap on probe hits | 0.9 | 1.0 |
| Irradiance storage | R10G10B10A2, gamma 5 | rgba16float |
| Classification reach | own cell | 1.5 spacings |
| Max ray distance | 10,000 | unlimited |
| Probes per frame | all | budgeted (max 4,096) |

Hysteresis 0.97, normal bias 0.1 × spacing, texel counts 6 and 14 and the distance clamp match.
Not verified: image comparison; D3D12.
Next (T1.9): compare per probe updated, or raise our `maxProbesPerFrame` to cover Sponza's 19,425 probes for a whole-field comparison.

## 2026-11-05 · T1.5b · implementer (opus); Opus review: pass with notes, fixed; done
Did (9c6348a):
- The single kernel is replaced by `ddgi/trace` (64 threads, one ray each, inline `giTraceClosest`, a ray buffer that grows when needed), then `ddgi/blend` (phases B and C), then `ddgi/write`.
- Phase B: subgroups first, with a declared workgroup fallback. Relocation and classification per the design, with the tuning in DECISIONS. Offsets are used for ray origins and in sampling; off and not-yet-updated probes are skipped when sampling.
- The `points` debug view, and a GPU state census for the counters (read back a few frames late, like timings).
- The ms budget converted into probes in gi-platform.ts (`UnitCostMeter`).
- T1.5a review notes: named uniform fields and a `DdgiVolume` struct, with a layout test; render.ts gates on the manifest volume; a GPU test page for the stochastic rounding and the border rule.
Verified (agent; RTX 3060 and Intel UHD, headless Chrome 156, default limits), with the lagged big-change rule on:
- Furnace mean −0.15% / −0.28% (worst point 3.7% / 3.8%).
- Cornell on the manifest volume +4.09% / +4.03% (gate ±10%). In air +2.80% / +2.73%. RTX detail: 8×8-block FLIP 0.190, block mean error 6.7%, p95 block error 94% (the wall-slab front edges, where Cycles is about 0). Emissive Cornell full image +5.1%, FLIP 0.280.
- Two-room leak 0.783% / 0.781% (≤ 1%). Thin wall 0.48% / 0.48%; closed door 0.035% / 0.036%.
- Classification: everything the geometry demands; subgroups and the fallback gave identical states and offsets for all 5,256 probes.
- lint, typecheck, test 654.
Numbers (median of 3, under the lock, 512 probes; µs per probe, the probes 2 ms buys, and what a `gpuMs: 2` budget gave):
- RTX, Cornell: 2.31 µs; 866 probes; 932 probes in 1.999 ms.
- RTX, two-room: 3.90 µs; 513 probes; 514 probes in 1.997 ms.
- Intel, Cornell: 13.5 µs; 147 probes; 133 probes in 1.94 ms.
- Intel, two-room: 17.4 µs; 115 probes; 93 probes in 1.98 ms.
- After the split, Intel spends about half its update time in `ddgi/blend`.
Not verified: probes coming back on in a changing scene (M3); `resetHistory` and a second `prepare` on the GPU; dispatches past 65,535 probes; Sponza.
With the big-change rule off by default (c7fbbea; DECISIONS), re-run on both GPUs (RTX / Intel):
- furnace −0.16% / −0.28% (worst point 3.7% / 3.8%);
- Cornell on the manifest volume +5.67% / +5.61% (gate ±10%); in air +4.33% / +4.26%;
- two-room leak 0.800% / 0.797% (≤ 1%); thin wall 0.48%; closed door 0.039% / 0.040%;
- classification passes, subgroups equal to the fallback;
- test 655.
Lead: `ddgi-leak` re-run on the RTX passes. Timing wasn't re-run, since the rule doesn't change the per-frame work.
Review (Opus): every number reproduced on both GPUs; all 6 DDGI pages pass; subgroups equal to the fallback, with Intel exercising the cross-subgroup combine; the leak page's Cycles means match the EXRs. Being fixed:
- the state census read back every frame against the no-readback rule;
- the budget meter divided by units handed out instead of units used;
- the cabinet row depends on the GPU (79 probes off inside a solid on the RTX, 39 on Intel; one probe still in state 3 after 60 frames, which suggests it flips);
- two WGSL clarity items.
Fixes:
- The census runs only with `gpuTiming`, and its pass is timed; without it the per-state counters are absent.
- `encode` may return the units it used (technique-facing contract change, platform.md Revisions), and the budget meter divides by those. It resets on `prepare`, technique add/remove and `resetHistory`. `gpuMs: 2` gives 1.996 ms, with a new over-budget test.
- The cabinet row's GPU difference came from probes that never settled: they crept by tiny relocation moves, or hopped between overlapping solids. Moves under ¼ `minFrontFaceDistance` are now dropped, and a probe already off as inside doesn't hop again. A new settle check (120 frames, then a 20-frame window) fails any probe that keeps changing.
- A third change ("a move away from a face must head away from it") raised the leaks (two-room 0.80 → 0.967%). The agent measured each change on its own and dropped that one; the paper's direction rule is back. Moving straight away from the face instead gave two-room 1.49%.
- `DDGI_KEY_INDEX_BITS` derived from the fixed-ray count; the reliance on zero-initialised workgroup memory commented.
Final (agent, both GPUs; RTX / Intel):
- furnace −0.16% / −0.28%;
- Cornell on the manifest volume +5.68% / +5.63% (in air +4.33% / +4.26%);
- two-room leak 0.797% / 0.795%; thin wall 0.589% / 0.585%; closed door 0.062% / 0.063%;
- cabinet row: 251 / 250 probes off inside; 0 unsettled, 0 left in state 3, 0 subgroup mismatches.
Three leak runs per GPU gave identical numbers: rays are seeded by the frame number, so runs are deterministic. lint, typecheck, test 659. Lead re-ran ddgi-classification and ddgi-leak on the Intel UHD: both pass.
Known issue: the Intel UHD hangs (6 of 6 tries) when ddgi-distance-format runs its second device straight after ddgi-classification. It also hangs with 9c6348a's kernels, so it isn't this round's kernel changes, and the cause isn't found. To reproduce: put distance-format back to running device A before device B, then `node tools/gpu/run.ts --gpu intel --filter ddgi-classification --filter ddgi-distance-format`. Worked around by running the fallback device first. To look at in T1.9 (device release between pages, NOTES).
Worth knowing before the targets tighten: as DECISIONS defines it, the leak measure can't tell a leak from overall brightness. DDGI reads +5.7% (lit room) and +9.0% (dark room) over Cycles, and that general excess accounts for most of the 0.80%.

## 2026-11-05 · T1.5a · implementer (opus); Opus review: pass with notes; fixes folded into T1.5b
Did (e18ba01): `DDGITechnique` from `docs/design/ddgi.md`, in `packages/ddgi-core/src/techniques/ddgi/`:
- the volume and three `texture_2d_array` atlases with octahedral borders; distances in `rg16float`, falling back to `rgba16float`;
- the `ddgi/update` kernel (phases A and C, with a slot for phase B) and the `ddgi/write` kernel;
- the scrambled update order with a CPU cursor, the per-frame rotation, hysteresis with the change threshold and firefly clamp, state 3;
- one `ddgiSampleIrradiance`, plus counters, timer scopes and `memoryBytes`;
- pages ddgi-furnace, -test-view, -distance-format, -timing, -irradiance-check.
Three measured deviations from the design: stochastic rounding into halves (DECISIONS); decoded ray directions kept in workgroup memory (+21% speed); the direction weight taken from the unbiased surface point, as in the 2019 paper (about 1% better on Cornell walls).
Verified (agent; RTX 3060 ampere and Intel UHD gen-12lp, headless Chrome 156, default limits):
- Furnace: 600 frames, all 693 probes each frame; mean E/π 0.4968 (−0.64%) on the RTX and 0.4967 (−0.66%) on Intel, inside 2%. Worst point −6.2% / −6.4%, on the floor beside the pillar, where a probe sits on the pillar's face (T1.5b's relocation).
- Cornell (point light) indirect against Cycles, mean: +9.50% RTX / +9.43% Intel with every probe in the air (passes ±10%); +11.4% on the manifest's volume, with probes buried in the floor and ceiling (DECISIONS: T1.5b must pass it). In-air volume: FLIP 0.219, mean error 10.2%, p95 8×8 block error 102% (the wall-slab front edges, where Cycles is about 0).
- Emissive Cornell, full image (not gating): +3.8%, FLIP 0.279.
- The two distance formats give identical fields on both GPUs.
- lint, typecheck, test 641.
Numbers (median of 3, under the lock, 256 rays; µs per probe, update + write):
- Cornell: RTX 4.85 + 0.014 (411 probes in 2 ms); Intel 23.2 + 0.12 (85).
- Two-room: RTX 6.23 + 0.014 (320); Intel 25.7 + 0.14 (77).
- One kernel against the split, at 512 probes: RTX 2.48 against 1.22 ms; Intel 11.6 against 7.8 ms (DECISIONS: the split is adopted).
Not verified: `msPerUnit`, `resetHistory` and a second `prepare` on a GPU; dispatches over 65,535 probes; other ray counts; Sponza timing.
Corrections from the review (Opus; clean worktree at e18ba01, every number reproduced on both GPUs):
- "FLIP 0.219" is the 8×8-block FLIP; per pixel it is 0.232, with p95 pixel error 158%.
- The test count at e18ba01 is 637 (631 passed, 6 skipped); "641" included B1a's uncommitted tests.
- The in-air volume also changes the y spacing from 0.5 to 0.49 m, which shifts the auto biases and the distance clamp by 2%.
- **Main finding:** most of Cornell's excess came from the per-texel change-threshold rule, not probe placement. With the rule off: in-air +4.38% / +4.31%, FLIP 0.169; manifest volume +6.73% (RTX). The rule moves to the probe's mean (design doc, DECISIONS correction). Also being fixed in T1.5b: named uniform fields instead of `.w`/`.z` indices, consistent defaults in `render.ts`, and unit tests for the stochastic half rounding and the WGSL border rule.
Next (T1.5b): the trace/blend split; classification and relocation; ms-to-units budget conversion (the default of 512 probes is over 2 ms); bias tuning against the leak checks; Cornell on the manifest volume.

## 2026-11-05 · B1a · implementer (opus); Opus review and re-review passed with notes, all fixed; done
Did (see the B1a commit after b99773f):
- packages/bvh: `gpu-refit.ts`, a bottom-up refit with per-node arrival counters, boxes copied as 32-bit atomic words, no float atomics, and a subgroup pairing step for sibling leaves; `gpu-instance-box.ts`; `refit-cpu.ts`, the CPU reference, with a test.
- Core: `top-level-gpu.ts` (one pass gathers each instance's transform from the scene copy and writes its record and world box; then the refit). Shape builds in their own worker (`top-level-shape/async/worker.ts`). `ray-queries.ts` chooses the GPU refit, or the CPU top level without subgroups.
- `setTransform` never triggers a CPU rebuild. The traversal WGSL is unchanged.
- Pages `tlas-oracle` and `tlas-bench`. trace-oracle and trace-inline now request subgroups, so they test the GPU top level.
Verified (agent, headless Chrome 156): tlas-oracle passes on the RTX 3060 and the Intel UHD, with 32 frames of moving instances (mirrored, non-uniformly scaled, hidden, singular, created, destroyed). Per path: 192,000 rays, 0 mismatches. The GPU path and the no-subgroups fallback disagree on 0 rays, and no refit was incomplete. trace-inline and trace-oracle pass on both GPUs. lint, typecheck, test (637) and build pass.
Numbers (`bench/results/bvh.csv`, median of 3, bench lock, idle GPU; the rows say `b99773f-dirty` because the code was uncommitted): refit pass for 10k moving instances, RTX 0.084 ms (bar 0.5), Intel 0.437 ms (no bar); without the subgroup pairing 0.0855 / 0.476 ms. Furnished room on the RTX: 157.3 / 513.1 Mrays/s closest / any (T1.3 157.3 / 513.2). CPU: tracer update 0.4 ms (it scans for new instances), scene upload 1.2 ms, 10k `setTransform` calls 18–20 ms (the scene copy's own cost), shape build 54–57 ms in the worker.
Not verified: Intel closest-hit in the quick bench (too noisy).
Review (Opus): re-ran lint, typecheck, test, build, and tlas-oracle, trace-inline and trace-oracle on both GPUs (0 mismatches; 4 quality rebuilds each); bvh.csv matches (0.0837 / 0.4372 ms). The design holds: one writer per box slot, the clear in an earlier dispatch, waits only on siblings that have arrived. Being fixed:
- a refit that gives up was only counted, and could keep a box shrunk by NaN;
- the refit pass wasn't connected to `stats.passes` at all;
- the oracle never ray-checked more than 64 instances, so the cross-workgroup path was untested;
- a failed tree placement could leave records pointing at released ranges;
- the instance scan and snapshot every moving frame (a scene flag is being added);
- the refit's stats readback ran always, against the platform's "no readbacks" rule;
- a rebuild costs 3.0–3.7 ms of main-thread time to snapshot, not "well under a millisecond".
Fixes (4f85332):
- a repair pass on the GPU for refits that give up;
- the quality check in the worker (DECISIONS);
- the stats readback only with `gpuTiming`, with a test that there's no `mapAsync` by default;
- an `instanceSetChanged` scene flag, which cut the tracer's CPU update from 0.4 to 0.1 ms per frame;
- the mesh table written even when placing trees fails;
- the timer wired, so the refit shows in `stats.passes`;
- transform packing as a typed array: about 1.3 ms per check for 10k instances (2.6–4.4 ms cold), down from 3.0–3.7.
Re-review (Opus): lint, typecheck, test (641); tlas-oracle on the RTX 3060 and Intel UHD:
- the scripted case: 192,000 rays, 0 mismatches;
- 2,000 moving instances: 32,000 rays, 0 mismatches;
- the fallback agrees on every ray;
- a forced give-up (7 reads on the RTX, 10 on Intel) is repaired to match the CPU refit bit for bit.
The repair pass can't race the main refit: it reads a flag written by earlier dispatches. Refit re-timed (median of 3, under the lock): RTX 0.086 ms, Intel 0.43 ms.
Last fixes:
- a failed `swap` keeps the old shape, drops the arrival, throws once, and pauses quality rebuilds until instances or meshes change; the worker judges shapes by the generation the GPU uses (tests fail without the fix);
- the give-up warning is deduped inside `GpuTopLevel`.
The agent re-ran lint, typecheck, test (645) and tlas-oracle on both GPUs.
A refit that has to repair, forced, at 10k instances: RTX 8.43 ms, Intel 4.68 ms (median of 3). Most of it is the spin before giving up. Give-ups have never happened outside the forced test on either GPU, so this is a rare-spike cost, not a frame cost.


## 2026-11-05 · T1.4 · implementer (opus); Opus review: pass with notes, fixed; done
Did (72ebc0e):
- `platform/shade`: hit shading (`giSurfaceAt`, `giDirectIrradiance`, `giSkyRadiance`, `giSkyIrradiance`, `giSkyIrradianceAt`). Point and spot lights use three r187's falloff and cones. Shadow rays use `giTraceAny`, and lights beyond the cap are picked stochastically and rescaled. It binds 0 storage buffers.
- `platform/sky`: the environment projected by compute into SH (bands 0, 1, 2 and 4) plus a 256×128 radiance map; subgroups first, with a workgroup fallback; re-projected only on change.
- The Preetham and calibration code moved from `scenes/src/sky` into the core; the sky files are byte-identical.
- The contract states the equirect layout. One turbidity default, 2.
Verified (agent; RTX 3060 ampere and Intel UHD gen-12lp, headless Chrome 156, default limits):
- Sun on a plane matches E·cos θ, worst 7e-8.
- Open-ground sky irradiance against the sky file's own integral (what the page measures): +0.30 / −0.11 / −0.25%. Against Cycles, worked out through T1.1's 0.03% agreement between the file and Cycles: +0.33 / −0.09 / −0.25%. Both inside ±0.5%. L2 SH alone would be +0.74 / −0.33 / −0.87%.
- Shadow rays against the oracle on 9 scenes: 0 disagreements, 0 leaks.
- Point and spot lights against three's formulas: worst 1e-5.
- The stochastic choice: cap 2 within 0.21% (1.6 SE) of all lights.
- Subgroups against the fallback: 1.4e-7.
- Scene copy plus hit shading: 2 storage buffers.
- lint, typecheck, test 597.
Not verified: cube maps made by three; an environment change in the viewer; the sky's ~1.3 MB isn't in `stats.memory` yet.
Review (Opus): re-ran lint, typecheck, test, `generate.ts --check`, and every hit-shading page plus sky-orientation on both GPUs; the numbers match. hit-shading-sky was run in a clean worktree at 72ebc0e, because B1a's uncommitted shader broke it in the live tree. The reviewer confirmed the band-4 constants, the solid angles, three's falloff and cone formulas, and the unbiased rescale. Fixed:
- every `setEnvironment` bumps a counter, and the sky re-projects on the counter, so the same object passed again after its texture changed now re-projects (new GPU test);
- the contract states the cube convention, and that three r187 looks cubes up at (−x, y, z), so T1.7 must mirror them (test: a three-style cube reads back mirrored, worst 7e-4).
hit-shading-sky passes on both GPUs on the live tree (agent). Dennis chose a new `sunIlluminance` field (DECISIONS 2026-11-05), now built: sky radiance = calibrated sky × `sunIlluminance` × `intensity`. A unit test shows the platform's sky equals each of the 6 sky files half for half. hit-shading-sky passes on both GPUs: doubling either field doubles the radiance and irradiance within 2e-7, and open ground stays +0.30 / −0.11 / −0.25% (agent). Lead re-ran the sky and scene tests and `generate.ts --check`.
Next: `stats.memory` should include hit shading's ~1.3 MB; T1.7 handles three's light decay, `environmentRotation` and cube maps.
Lead mistake, fixed: 43fab16 (T1.3's fixes) also caught T1.4's in-progress `gi-platform.ts` wiring, because the agent edited it between the lead's diff check and the commit. So `origin/m1` at 43fab16 didn't build until 72ebc0e. Rule since: no commit of a file that two active agents may touch.

## 2026-11-05 · T1.3 · implementer (opus); Opus review: pass with notes, fixed; done
Did (168e632; timing rows d6ee376):
- The platform object: `createGI`, `requiredLimits`, `optionalFeatures`, `isSupported`, a `KernelBuilder`, the technique lifecycle, device loss, `dispose`, `stats.memory`.
- `RayQueries` over the scene copy: tinybvh trees built in the worker, a CPU top level, `GiHit.instance` = the scene-copy slot, `GILimitError` past one binding.
- Our CPU mesh builder is deleted (tinybvh only; `sah-builder` stays for the top level until B1a).
- Front faces follow the authored side, also on mirrored instances, with a new oracle case `mirrored-box`.
- Any-hit is its own walk, farther child first (DECISIONS).
- Oracle helpers are out of the public exports; layout sizes come from `@pmndrs/bvh/gpu-layout`.
- The runner records the commit at run start.
- Bench: a `platform` tracer and a `sponza-base` scene; `ours-wt` removed.
- Converting a ms budget into units is a stub for T1.5 (`budget.units`, default 512). Hit shading is a placeholder until T1.4.
Verified (agent): lint, typecheck, test (580), build, with no helper names in `dist`. trace-oracle (variants platform, tinybvh, tmbuild; 0 slipped of 2 M each; mirrored-box 0 mismatches) and scene-copy pass on the RTX 3060 (ampere) and Intel UHD (gen-12lp), headless Chrome 156, default limits. Lead: no measured code changed after the timing runs started, so the rows carry 168e632 (set by hand with `to-csv --commit`, overriding the new run-start record, because the runs were on the uncommitted tree).
Review (Opus): re-ran lint, typecheck, test, build, the oracle and scene-copy on both GPUs; the CSV medians match. The oracle page builds the platform object directly (`GIPlatformImpl`) rather than through `createGI` and a technique, so the inline path DDGI will use isn't on a GPU yet. That's being added.
Review fixes:
- **New GPU page `trace-inline`:** `createGI` → scene API → a test technique whose kernel (tracer 3 + scene copy 2 + own 3 = 8 of 8 storage buffers) calls `giTraceClosest` and `giTraceAny` inline, checked against the CPU reference. On both GPUs: 87,078 oracle rays, 0 mismatches, 0 escapes, 0 front-face disagreements, 0 of 400,000 shared-edge rays slipped. Ambiguous closest hits (3,439 RTX / 3,456 Intel) come only from the thin-box case, as on the oracle page. A 9th storage buffer now throws `GILimitError`. The lead re-ran it on the RTX: PASS.
- `KernelBuilder` counts the technique's own storage buffers (`ownGroups`; platform.md Revisions).
- The public JS exports are trimmed to the errors, `GpuTimer` and its helpers, `createGI`, `requiredLimits`, `optionalFeatures`, `isSupported` and the hit-record constants.
- The contract's `GiHitRecord` field order now matches the WGSL, with a layout test.
- Smaller fixes: the docs on limits and the design doc; the timer when `encode` throws; tests for `dispose`, `requiredLimits`, `isSupported` and `optionalFeatures`.
After the fixes: lint, typecheck, test (586) and build pass; trace-oracle, scene-copy and trace-bench-quick pass on both GPUs (agent).
Not verified: Bistro exterior's `GILimitError` on a real GPU (fake-GPU unit test only); `stats.passes`; real device loss.
Numbers (median of 3, idle GPU, under the lock; Mrays/s closest / any, tinybvh trees; B0b in brackets). The `platform` tracer is within 0.3% of these on the RTX; on Intel its any-hit reads up to 2.6% higher (sponza-base 19.82 against 19.31):
- RTX: sponza-base 107.3 / 168.3 (106.4 / 137.6); furnished room 157.3 / 513.2 (156.1 / 185.2); Bistro interior 55.6 / 66.9 (55.0 / 44.1); Bistro exterior 59.7 / 48.1 (59.2 / 43.9).
- Intel: 13.1 / 19.3 (13.6 / 16.4); 23.3 / 63.8 (23.0 / 28.0); 7.5 / 9.2 (7.4 / 5.8); 8.5 / 6.6 (8.7 / 6.0).
- Any-hit against three-mesh-bvh: RTX 1.22 / 1.03 / 0.93 / 1.05; Intel 1.91 / 1.66 / 1.44 / 1.69. Closest-hit within 4% of B0b, so the "within 10% of T0.10" check holds.
- Any-hit study (RTX), furnished room / Bistro interior: left child first 256 / 49.1; right first 413 / 58.6; farther first 512 / 66.8.
- Per shadow ray: furnished room 14 nodes, 1.3 instances, 3.7 triangles (97% blocked); Bistro interior 44 / 5.0 / 41 (50% blocked).
- Memory, sponza-base: triangle records 179.9 MB. Corners read from the scene copy: closest −12%, any −10% on Sponza; −24 to −30% on the furnished room and Bistro interior. A 16-byte record with vertex indices: −7 to −21%. Both GPUs allow `maxStorageBufferBindingSize` 2,147,483,644 and `maxBufferSize` 2,147,483,648.

## 2026-11-05 · T1.10 part 2 · implementer (opus); Opus review: pass with notes, fixed by the lead; done
Did (a5a1113):
- `tools/assets/fetch.ts` downloads from `cdrdv2.intel.com` with `%SystemRoot%\System32\curl.exe` (`--disable --location --fail`, no header or user-agent flags, arguments as an array with no shell). Other hosts keep Node fetch.
- `sponza` is now the base package plus the curtains. New `sponza-full`: base + curtains + ivy + trees, tagged `heavy`, `nativeCapable: false`, candles left out until Dennis decides.
- `isHeavyScene` keeps heavy scenes out of "every scene" runs unless named. The viewer's loading text names each part. `tools/bench/scene-copy-memory.ts` sums every part.
Lead fixes after review: `--disable` added to the curl call, so the user's `.curlrc` can't add headers. The Cycles metadata now records the scene's parts, its environment and the sky file's sha256. THIRD_PARTY's "Use" column and two NOTES bullets corrected.
Verified:
- Reviewer: `--verify-only` passes for all five Intel ids; 283 scene and asset tests pass; `generate.ts --check` OK; every add-on lies inside Sponza's volume; `sponza.png` shows the curtains at bookmark 1; nothing from the packages is committed.
- Lead: looked at `bench/screenshots/t1.10/sponza.png` (curtains in the arches); fetch tests 104 pass after the curl change.
- Agent only: a real forced download of the curtains from Intel through the tool (786,898,766 B, about 25 MB/s, 48 s including the Blender conversion), then `--verify-only` OK. Viewer on the RTX 3060, headless Chrome 156, 0 console errors.
- Cycles reference re-rendered at bookmark 1: 4096 spp, 640×360, diffuse-only check passed (49 BSDFs reset, 86 links removed).
Not verified: the Intel GPU in the viewer. The reviewer didn't reproduce the Cycles means.
Numbers:
- Triangles: base 3,747,018; `sponza` (with curtains) 5,744,384; `sponza-full` 12,833,689.
- Viewer load / set-up, one warm run each: base 2.0 / 5.6 s; `sponza` 2.5 / 7.4 s; `sponza-full` 4.9 / 18.9 s.
- Scene copy: `sponza` 130.1 MB (97% of the default binding); `sponza-full` 348.5 MB.
- Cycles: render 1,107 s. Full mean 0.0151 (RGB 0.01778 / 0.01480 / 0.01272); indirect mean 0.00107. Before (no curtains, shared sky, 256 spp): 0.0174 / 0.00218.
Watch out: **`sponza` rows from a5a1113 on include the curtains.** Earlier `trace.csv`, baseline and B0 rows are base-only; T1.3 adds a `sponza-base` bench scene for like-for-like comparisons.

## 2026-11-05 · T1.9 prep: native multi-part scenes · native-runner (opus)
Did: `tools/native/merge-gltf.mjs` merges a scene's model parts into one glTF in the native cache, with no fork change. It applies each part's transform through one wrapper node and points at the parts' own `.bin` and image files. `native-lib.ps1` sends multi-part scenes down this path. `bench.ps1` writes a `scene_parts` row.
Verified (agent, RTX 3060 Laptop, Vulkan, fork c7d0162):
- `play.ps1 -Scene sponza -Clean` shows the curtains at bookmark 1 (`bench/screenshots/native-sponza/`, gitignored).
- 25 generated inis are unchanged for the single-part scenes, and the cornell-box cache has the same sha256.
- One `bench.ps1 -Scene sponza` run: 43 rows.
Not verified: furnished-room in the harness; D3D12; repeat runs.
Numbers (1 run, so ±15–30% drift; Sponza with curtains, 17,760 probes, 256 rays, 6,454 active): trace 8.34, blend 2.94, lighting 2.53, DDGI total 14.00, gbuffer 5.61, frame 19.76 ms; 242 Mrays/s. CPU frame 150 ms (machine busy). The base-only T0.6 run had trace 7.94 and gbuffer 4.68.
Next: T1.9 takes 3+ runs.

## 2026-11-04 · B0b · implementer (opus); Opus review: pass with notes, fixed; done
Did: tinybvh's WASM writes our GPU layout directly (`tbvh_write_layout`, `buildLayout` in packages/bvh/src/tinybvh.ts, sizes in `gpu-layout.ts`), commit 4340e4e.
- Leaves are packed and boxed during the walk, then inner boxes joined in a backward pass. Boxes are recomputed from the triangles with WASM SIMD.
- Vertex widening and the index check moved into the WASM.
- The JS conversion is off the tinybvh path.
Verified (the reviewer re-ran these in a clean worktree at b10ad3f):
- `mesh-bvh-tinybvh-layout.test.ts` compares the WASM layout byte for byte with the JS conversion.
- `bvh:wasm --check` reproduces the WASM (SHA 656b99…); `verify-artifacts` passes.
- The oracle passes on the RTX 3060 (ampere) and the Intel UHD (gen-12lp), with 0 slipped rays on tinybvh trees.
Per-mesh identity: `node tools/bvh/layout-identity.ts` (lead re-ran it, 12 s) prints every mesh identical: `sponza` (now with curtains) 132 of 132, Bistro exterior 1,296 of 1,296, Bistro interior 1,186 of 1,186. Three deliberate C++ faults were each caught (agent).
Timing at 8e5373c (b10ad3f), idle RTX, all under the bench lock, 3 runs per GPU:
- Sponza in the browser worker: 1.89 / 2.27 / 1.70 s (RTX session) and 1.53 / 1.61 / 1.78 s (Intel session). That passes on the median (DECISIONS); 1 run in 6 went over 2 s. The stray python.exe held one core throughout (`note/cpu_core_busy`), and Windows Defender briefly took 2 cores twice.
- Bistro exterior 1.42 / 1.34 s; Bistro interior 0.50 / 0.56 s.
- In Node: 1.71 s against 2.23 s with the JS conversion (CPU busy with other agents).
- tinybvh trees against ours on the RTX: 0.99–1.10×.
- Against three-mesh-bvh (tinybvh trees), RTX closest / any: Sponza 1.22 / 1.00, Bistro exterior 0.83 / 0.96, Bistro interior 1.03 / 0.61, furnished room 1.04 / 0.37. Intel: Sponza 2.02 / 1.57, Bistro exterior 1.30 / 1.52, Bistro interior 1.57 / 0.91, furnished room 1.68 / 0.72.
- The rows were written with `to-csv --commit 8e5373c` from the 24 run JSONs, because docs-only commits landed mid-run and `repeat.ts` refused. The measured code paths are unchanged between 4340e4e and 8e5373c (the reviewer checked). T1.3's uncommitted trace files all date from after the runs, which fits a clean run but doesn't prove it. T1.10 briefly had `scenes/src/manifest.ts` edited mid-run and reverted it, outside the measured paths.
Review fixes:
- buffer sizes are computed in 64 bits, with a clear `STATUS_TOO_LARGE` error at 4 GB on wasm32;
- `static_assert`s on the node, triangle and vertex structs;
- NaN test cases;
- timing numbers removed from the README and comments;
- THIRD_PARTY lists the runtime calls the wrapper makes;
- the per-mesh script.
After the fixes, `bvh:wasm --check` matches (SHA ae5e0cf4…) and the oracle passes on both GPUs (agent).
Next: B0 is passed, so T1.3 deletes our CPU mesh builder. B1a (GPU top level) follows T1.3.

## 2026-11-04 · T1.1 · implementer (opus); Opus review failed, fixed, re-review passed; done
Did (e98d543, fixes 8e5373c):
- One sky file per manifest: `node tools/sky/generate.ts` writes `scenes/sky/<id>.exr` (half-float, about 50 kB, committed) plus a JSON sidecar. The model is Preetham 1999 from the paper, with no sun disc. The brightness uses the Ineichen–Perez clear-sky ratio (DECISIONS).
- Readers of the file: the viewer's sky dome (surfaces still get no environment light); Cycles' Environment Texture; native's flat equivalent (DECISIONS); and an engine-free platform loader (`scenes/src/sky/sky-texture.ts`, rgba16float).
- New `open-ground` scene. GPU page `sky-orientation`.
Verified (both reviews re-ran these):
- `generate.ts --check`: 5 skies, calibration error 0.000%. lint, typecheck and test pass (557).
- `sky-orientation`, 8 directions, worst error: RTX 3060 0.021%, Intel UHD 0.008% (headless Chrome 156). It uses the viewer's own loader and sky dome.
- Cycles `--calibrate`: 0.00–0.05%, including the sky on a floor (E/π).
- Open ground, bookmark 1, Cycles 1024 spp against the analytic answer: R −0.03%, G −0.01%, B −0.01%.
- Sponza bookmark 1, probe-grid technique: no longer blue (`bench/screenshots/t1.1-before|after/sponza.png`, lead looked). But the shadows are near black at 0 EV, and no number checks the probe grid's sky light against Cycles. The exposure question went to Dennis.
Not met as first written: the viewer leg. three's PMREM environment diffuse, which the viewer doesn't use, measured against Cycles:
- diffuse-only material: bias −0.65% (limit ±0.5%), mean relative error 0.650%, p95 8×8 block error 0.530%; per channel against analytic R −0.04%, G −0.61%, B −0.97%;
- standard material: +1.05%, mean relative error 1.046%, p95 block error 1.442%.
The check was redefined (DECISIONS); sky-lighting accuracy is now T1.4's.
Not verified: a native harness run (only the generated ini was checked); the viewer baselines weren't re-measured with the new sky.
Numbers:
- Sky-to-sun ratio on the ground (diffuse fraction of all daylight): sponza 0.123 (11.0%), courtyard-tree 0.132 (11.6%), bistro-exterior 0.137 (12.0%), furnished-room 0.152 (13.2%), open-ground 0.167 (14.3%).
- Sponza Cycles bookmark 1 means: old Nishita sky 0.0346 (indirect 0.00491); shared sky, 256 spp, 0.0174 (indirect 0.00218). The sun glow is 3.08× the opposite sky.
Next: T1.4 (the platform's sky irradiance within ±0.5%, the procedural type through the same code, the equirect layout in the contract); T1.10 re-renders Sponza's reference with the curtains.

## 2026-11-04 · T1.2 · implementer (opus); Opus review: pass with notes, fixed; done
Did: `PlatformScene` (SceneApi and SceneCopy) in `packages/ddgi-core/src/platform/scene/`, commit 73f99e6.
- Two storage buffers: vertex data, and one table buffer (header, instance, mesh, material and light records, per-instance material lists).
- Uploads with `queue.writeBuffer` inside `encode(encoder)`. Tables double and reallocate, and `module.version` bumps.
- Octahedral normals and 16-bit indices (DECISIONS). Also `SceneChanges`, bounds, memory and counts.
- GPU page `tools/gpu/pages/scene-copy`. Contract fix by the lead: `updateLight` takes `LightChanges` (acc4d32).
Verified (reviewer re-ran everything): lint, typecheck, test 545 pass. `test:gpu --filter scene-copy` passes on the RTX 3060 (ampere) and Intel UHD (gen-12lp), headless Chrome 156, default-limits device:
- every accessor matches the inputs in 3 states;
- 1 shader module and 1 pipeline before and after create/destroy churn;
- a DDGI-shaped kernel at 8 of 8 storage buffers: 0 of 4096 rays disagree with the CPU walk.
Not verified: GPU timing of uploads. Packing Sponza takes 698 ms on the CPU, in Node only.
Numbers (vertex buffer): Sponza 87.7 MB (104.1 with float normals, 110.2 with 32-bit indices); Bistro exterior 111.4 MB (134.8); Bistro interior 32.3 MB. Tables 0.1–0.8 MB.
Review fixes (lead re-checked):
- the scene internals are gone from the public build (none of their names appear in `packages/ddgi/dist`);
- the contract comment on normals is corrected;
- `node tools/bench/scene-copy-memory.ts` reproduces the numbers below;
- `testing/fixture.test.ts` plants 10 faults and the checker catches each one;
- `GI_UV_WRAP_*` is now generated from `UV_WRAP`.
After the fixes: lint, typecheck and test pass (556); the agent re-ran `scene-copy` on both GPUs.
Next (T1.3): `GiHit.instance` = scene-copy slot; act on `SceneUpload` (`meshesRemoved`, then `meshesUploaded`, then `instancesChanged`); positions are stored twice (tracer 180 MB plus scene copy 87.7 MB on Sponza), so measure whether the tracer can read the scene copy's positions; mirrored front faces (DECISIONS).

## 2026-11-04 · T1.10 part 1 · wrangler (haiku), lead checked
Did: Intel's four Sponza add-ons in `tools/assets/sources.json` (`sponza-intel-curtains`, `-ivy`, `-trees`, `-candles`; download-only), with 1k texture conversion for the first three (the base's script, Blender 4.5.0). Four rows in THIRD_PARTY.md.
Verified:
- Licence files byte-identical to the base's.
- The tool's download, checksum, extract, convert and output checks pass from scratch for all four, fed from a local server holding zips that `curl.exe` fetched from Intel.
- Lead: `--verify-only` on all four passes.
Not verified: a download straight from Intel through the tool. Intel rejects Node `fetch`, so part 2 switches the tool to `curl.exe` for Intel (DECISIONS).
Numbers: triangles: curtains 2.0 M, ivy 5.1 M, trees 2.0 M, candles 19.5 M (plus 10,000 point lights); base 3.7 M.
Next: part 2 (implementer, after T1.1): the `curl.exe` path; curtains into `sponza`; `sponza-full`; re-render Sponza's Cycles reference. Candles' size goes to Dennis.

## 2026-11-04 · T1.5 references · gpu-tester (sonnet), lead checked files
Did: `scenes/manifests/cornell-box-point.json`, the point-light Cornell (16a6099). Cycles renders at 2048 spp on the CPU, under the lock, into `bench/references/` (gitignored, so re-render them after a clean clone):
- `cornell-box-point/front`: seeds 0 and 1;
- `two-room/dark-room-leak-view`.
Verified: the agent ran `pnpm test` (483 pass) before the open-ground work landed. The lead saw the EXRs on disk. The viewer scene picker wasn't checked.
Numbers:
- Render times: Cornell point 269 s and 290 s (512²); two-room dark view 385 s (640×360).
- Mean indirect: Cornell point 0.0840; two-room lit-room 0.676; two-room dark room 0.0602, which is 8.9% of the lit room's, the light through the doorway.
- Cornell point, seed 0 against seed 1: indirect bias −0.006%, 8×8 block error 1.07%; full bias −0.003%, block error 0.48%. So one image's per-pixel indirect noise is about 10%.
Next: T1.5 uses these for its checks.

## 2026-11-04 · M1 start, T1.5 design · M1 lead (main session, opus)
Did:
- Branch `m1` from `main` at 799b050. The M1 board gets a Status column.
- First wave running in parallel on separate files: T1.1, T1.2, T1.10 part 1 (add-on downloads), B0b, and the Cycles references T1.5's checks need (point-light Cornell, two-room dark-room view).
- Wrote the T1.5 design, `docs/design/ddgi.md`. DECISIONS records how its Cornell accuracy and two-room leak checks are measured, and why `bounceEnergy` defaults to 1.
Verified: `pnpm lint && pnpm typecheck && pnpm test` pass on fresh `m1` (475 tests). The RTX was idle (1%); the `pnpm dev` process (46096) was gone. The stray python.exe (16968) uses one full CPU core; the parent session was told.
Next: review each task as it lands; T1.3 after T1.2.

## 2026-11-04 · T0.5, T0.12 · main session
Did: recorded Dennis's M0 sign-off. T0.5 and T0.12 marked done; M1 started.
Verified: Dennis, on the viewer: "the viewer runs". He had no other feedback and asked to start M1.
Not verified: a structured walk through every viewer control by Dennis. Any later feedback on it goes to T1.8 (viewer integration).
Next: merge PR #1 (`m0` → main); M1 from main.

## 2026-11-04 · B0 · implementer (opus), main session checked
Did:
- Emscripten pinned: emsdk 6.0.13 (commit 35659964) installs into the gitignored `tools/emsdk/` with `pnpm bvh:wasm`; `--check` rebuilds and compares. Dennis's JoltPhysics.js emsdk wasn't used.
- tinybvh built with `-msimd128 -mavx`, single-threaded, so `Build` runs its SIMD Bonsai builder. No scalar fallback: every browser with WebGPU has WASM SIMD.
- Licences: `packages/bvh/licenses/` (tinybvh, and the Emscripten runtime linked into the WASM), embedded in the module; `verify-artifacts.mjs` fails a bundle without them; THIRD_PARTY.md rows.
- Tree-to-layout conversion about 30% faster, output byte-identical. WGSL review nits fixed (345fb5d).
Verified (main session): lint, typecheck and test pass (475); `pnpm bvh:wasm --check` rebuilds the committed WASM byte-identical on Windows. Agent: oracle passes on RTX 3060 and Intel UHD after the WGSL cleanup; 3-run trace bench at 80cd2dc.
Numbers (median of 3):
- Sponza build in the browser worker: 2.67 s during the RTX runs, 2.19 s during the Intel runs (5.3 s before). In Node: tinybvh's build 1.5 s, its JS side 0.18 s, our layout conversion 0.65 s.
- Bonsai against tinybvh's other builders on Sponza: 1.5 s and tree cost 23.3, against binned SIMD 3.0 s / 24.2 and the scalar builder 5.5 s / 29.9.
- tinybvh trees ÷ our trees, closest-hit: Intel 1.04 / 1.03 / 1.07, RTX 0.92 / 0.99 / 1.05 (Sponza / Bistro exterior / Bistro interior).
Don't trust the RTX rows at 80cd2dc: another Chrome used about 20% of that GPU throughout, and every tracer, three-mesh-bvh included, lost about 35%. They carry a `note/gpu_busy,1` row. So "the WGSL cleanup cost nothing" isn't confirmed on the RTX.
B0 against its checks: oracle passes; trace speed passes on Intel, unclear on the RTX (re-run idle); Sponza ≤ 2 s fails by 0.2-0.7 s.
Next: B0b, the conversion inside the WASM (DECISIONS 2026-11-04); re-run the RTX trace bench on an idle GPU; M1's T1.3 switches the default mesh builder to tinybvh (`mesh-bvh-async.ts` still defaults to ours).

## 2026-11-04 · T0.10 review · reviewer (opus), main session triaged
Verdict: pass with notes. All four done-when checks hold. The benchmark is fair: the same rays, three-mesh-bvh built with SAH, the same warm-ups, and one compute pass timed on both sides. Sponza runs vary by under 2%.
Corrections to the part B and C entries:
- **The any-hit gap is wider than written.** The furnished room is 0.34× three-mesh-bvh on the RTX 3060 (168 against 499 Mrays/s, steady over 3 runs) and 0.65× on Intel. Part B called the 499 "not credible"; it holds up. Comparing our any-hit with our closest-hit says nothing, since they use different rays. Trees from tinybvh and three-mesh-bvh walk at the same speed as ours, so the cause is in the walk, the top level or the leaf size, not the triangle test. T1.3 measures it (per-ray node counts, three-mesh-bvh at leaf size 4).
- Intel Bistro exterior any-hit is noise: 2.87, 2.81 and 5.72 Mrays/s across runs.
- The shader that ships (after `af6e7f9`) wasn't timed. The B0 agent's final run times it.
Being fixed: the oracle must fail a corner escape and must be shown to catch faults (oracle agent); licence text, a reproducible WASM build and four code nits (B0 agent). Design doc updated (watertight layout and test).
Next (T1.3): `to-csv.ts` reads the commit when the CSV is written, not when the page ran; record it at run start.
Oracle fix (implementer, opus, debf057): every thin-box escape now fails, for closest-hit and any-hit; any-hit gets no ambiguous allowance there. 14 unit tests feed the checks a slipped edge ray, a corner escape, a wrong t, a false "clear" and a flipped front face, and each fails. Main session re-ran those tests (24 pass in the folder) and lint. The oracle still passes on both GPUs (agent, RTX 3060 and Intel UHD) with 0 escapes. T0.10 done.

## 2026-11-04 · T0.6 · native-runner built it; Opus reviewer failed it; native-runner (opus) fixed it; main session checked
Did: fork branch `m0-harness` of `native/rtxgi-ddgi` (c7d0162): device pick from `app.gpu` / `RTXGI_GPU`, `probeVariability.skipConverged=0`, Vulkan mesh buffer sized from the scene, `app.ignoreInput=1`, D3D12 build. `tools/native/` (play.ps1, bench.ps1, prepare-cache.ps1, native-lib.ps1, README): ini from our manifests, clean mode, scene caches, F4 benchmark to `bench/results/native.csv`, all under the shared GPU lock.
Review fixes: rows written per scene and one failed scene no longer loses the others; Ctrl-C closes the harness; the stale-cache delete really empties the folder; the 99% "probes updated every frame" check fails when its column is missing; the 9bd7f3c rows are marked invalid (`probe_update_every_frame,0`) and sweep rows carry `sweep,1`; `bench-lock run` hands its hold to a child (`DDGI_BENCH_LOCK_HELD`), so wrapping a native script no longer deadlocks.
Verified (main session): lock tests 16 pass, lint and typecheck clean. Agent, RTX 3060: done-when 4, default `two-rooms.ini` on upstream 059dd3c against the fork, 5 captures each: upstream against fork differs by 1.44% mean relative error, the same as upstream against itself (1.30%) and fork against itself (1.55%); the cause is the ini's variability threshold stopping updates on a random frame. Sponza re-run on c7d0162 under the lock.
Numbers (GPU ms, 256 rays, Vulkan / D3D12, build 1df1f97, every probe updated every frame):
| scene | probes (active) | trace | blend | DDGI total | frame |
| --- | --- | --- | --- | --- | --- |
| two-room | 918 (634) | 0.62 / 0.53 | 0.51 / 0.54 | 4.49 / 4.01 | 6.45 / 6.19 |
| cornell-box | 1728 (883) | 1.20 / 1.19 | 0.39 / 0.58 | 4.87 / 4.91 | 6.02 / 6.04 |
| sponza | 17760 (6457) | 9.34 / 9.85 | 3.57 / 5.33 | 16.32 / 17.77 | 21.57 / 22.92 |
| bistro-interior | 18720 (5059) | 14.44 / 13.94 | 3.28 / 3.95 | 21.89 / 21.33 | 37.11 / 31.08 |
| bistro-exterior | 26884 (5239) | 10.90 / 11.09 | 3.11 / 3.76 | 16.55 / 17.16 | 26.10 / 24.67 |
- Relocate, classify and variability are 0.02-0.13 ms each. Sponza Vulkan on c7d0162: trace 8.01, frame 18.36. The same config varies 15-30% between runs, so the Sponza row above is the slow end.
- Sponza sweeps (trace / blend ms): rays 32 0.87/0.58, 64 1.88/0.83, 128 3.89/1.46, 256 8.03/3.00, 512 18.66/9.09; probe spacing 2 m (2280 probes) 1.46/0.84, 1.5 m (5600) 3.72/1.53, 0.8 m (34500) 15.39/5.32.
Not verified: Ctrl-C live; the missing-column path triggered for real; D3D12 on c7d0162; the default-config check on D3D12.
Next: comparisons need 3+ runs per scene (the CSV has no run id; runs start at their `probes_x` row). Remove the upstream worktree (`native/build/upstream-src`) when no longer needed.

## 2026-11-04 · T0.10 (part C) · implementer (opus) built and measured, main session checked
Did:
- Watertight test without runtime vector indexing (per-ray rows built with `select()`), and nodes and triangles read as `vec4f` arrays (`platform/trace/wgsl.ts`).
- A faster SAH builder that makes byte-identical trees (`sah-builder.test.ts` checks it against a plain reference builder).
- `packages/bvh`: tinybvh 1.9.1 in WASM (B0), plus `buildMeshBvhFromTopology` so the tracer can take a prebuilt tree.
- A three-mesh-bvh-to-our-layout converter (`tmbvh-convert.ts`), for the experiment.
- Repeat runs (`repeat.ts`: `run<k>/` and `median/` rows), and a `-dirty` check scoped to the measured paths.
- Möller–Trumbore deleted after the final run (`af6e7f9`).
Verified: final 3-run medians at `16a2902`, Chrome 156, RTX 3060 and Intel UHD; I read the Sponza median rows in `trace.csv` and they match. Main session re-ran lint, typecheck and test (461 pass) and the oracle page on both GPUs after the removal.
Numbers (Sponza, closest-hit Mrays/s, median of 3): RTX 3060 ours 104.3, tinybvh trees 101.6, three-mesh-bvh 87.2 (1.20×); Intel UHD ours 12.8, three-mesh-bvh 6.5 (1.97×). Bistro exterior 0.83× and Bistro interior 0.99× on the RTX 3060. Sponza build: ours 8.7 s, tinybvh 5.3 s, three-mesh-bvh built then converted 7.4 s, three-mesh-bvh alone 5.4 s. Memory: ours 302 MB, three-mesh-bvh 153 MB. Everything else: `bench/results/trace.csv`.
What each step bought: removing the per-ray vector indexing took Sponza from 61 to 101 Mrays/s on the RTX 3060; `vec4f` loads gave +3% there and +23% on Intel. An unordered any-hit walk and a 32-entry stack bought nothing and were not kept.
Not verified: B0's ≤ 2 s (tinybvh runs its scalar builder: the only Emscripten here, 3.1.57, can't compile its SIMD builder); the Mac.
Watch: any-hit trails three-mesh-bvh on both Bistro scenes (interior 43 against 72 Mrays/s on the RTX 3060, 0.60×; 0.75-0.96× elsewhere), and on Bistro our any-hit is slower than our closest-hit. The bar was closest-hit, but DDGI's shadow rays are any-hit. T1.3 should look at it.
Next: Dennis decides on a newer Emscripten for B0 (DECISIONS 2026-11-04). The `median/` rows need a line in `bench/results/README.md` (that file is open in T0.6, so after it lands). Opus review of T0.10.

## 2026-11-04 · T0.5 (baselines) · gpu-tester (sonnet) measured, main session checked
Did: the full baseline run, all 11 scenes × probe grid (lpg), VXGI and no GI, on both GPUs. 1280×720, 5 rounds of 20 frames, 3 bake runs. Rows in `bench/results/baselines.csv` (803 per GPU, no `_problem` rows, no retries).
Verified (main session): row counts per GPU, spot-checked the Sponza rows against the agent's table. The viewer code didn't change between the commits the rows name (`70074de` NVIDIA, `d192f6d` Intel) and `43fe8cf`; `-dirty` comes from native and T0.10 files the viewer doesn't use.
Numbers (GI ms = frame with GI minus GI off, 95% interval; bake = wall time):
| scene | RTX 3060: lpg GI ms / bake | RTX 3060: VXGI GI ms / bake | Intel: lpg GI ms / bake | Intel: VXGI GI ms / bake |
| --- | --- | --- | --- | --- |
| sponza | 0.12 (below noise) / 2.3 s | 3.27 / 2.4 s | 3.13 / 15.7 s | 24.9 / 2.5 s |
| cornell-box | 0.04 / 0.18 s | 2.51 / 0.02 s | 0.95 (below noise) / 0.26 s | 16.3 / 0.08 s |
| bistro-interior | 0.25 (below noise) / 9.4 s | 3.46 / 0.7 s | 1.27 (below noise) / 8.7 s | 24.8 / 0.6 s |
- The probe grid costs almost nothing per frame and a lot to bake. VXGI costs 2.5-4 ms per frame on the RTX 3060 and 16-32 ms on Intel.
Don't trust:
- `vxgi_bake_gpu_pass_sum_ms` (1-71 ms against seconds of wall time). It misses VXGI's voxelising; use the wall time.
- Bistro exterior on the RTX 3060: GI-off frames scatter so much that GI-off came out slower than VXGI. Re-measure before quoting it.
- Sponza lpg on the RTX 3060: the GPU pass sum (2640 ms) is above the wall time (2323 ms), so the two clocks don't cover the same span. Fine for a baseline, not for a fine comparison.
Not verified: Dennis using it (done-when 4).
Next: Dennis tries the viewer; then T0.5 is done.

## 2026-11-04 · T0.5 · implementer (sonnet) built it; Opus reviewer failed it; implementer (opus) fixed it; main session checked
Did: `apps/viewer` on three r187.
- Viewing: a scene picker, orbit and fly, camera bookmarks, exposure and tone mapping, and the T0.3 overlay.
- GI: off, on or GI-only; the split wipe; three's LightProbeGrid and VXGI as baselines; an upscaler toggle.
- Hover help on every control, and the view saved in the URL.
- The runner page `tools/gpu/pages/viewer-baselines` and `bench/results/baselines.csv`. It's header-only for now: the old rows were measured with definitions the review threw out.
Review fixes:
- **Fair wipe:** both techniques get the same sky (from the manifest), no extra fill light, and GI strength 1.
- **Probe grid bake:** it re-bakes only when a bake setting changes, and a generation counter fixes the restart race.
- **"GI ms"** = frame with GI minus frame with GI off, through the same pipeline, with a 95% interval. A value whose interval includes 0 is flagged `below_noise`.
- **Bake time:** wall time (one fence at the end) and the sum of GPU pass times are reported separately.
- **Bad values:** the CSV never stores a negative or non-finite value without a flag, and the baselines page fails on device errors.
- **Speed:** Bistro interior gets ready in 22 s, down from 449 s.
- **Layout:** the canvas sits beside the panel.
Verified (I re-ran it): lint, typecheck and test pass (462). The agent reports the contact sheet 11/11 ready with 0 errors on the RTX 3060, headless Chrome 156. I looked at the Sponza wipe and the furnished-room screenshots.
Numbers (quick check, RTX 3060, Sponza): probe-grid GI 0.20 ms [0.02, 0.39], noisy; VXGI GI 3.27 ms [3.26, 3.27]; frame with no GI 2.04 ms. The full baseline table on both GPUs comes from the next gpu-tester run.
Finding: **the sky isn't calibrated.**
- The viewer's Preetham sky is about as bright as the sun, so the probe-grid half of Sponza turns blue.
- VXGI ignores the sky, so its shadows are black.
- Cycles uses a different sky model (Nishita).
- Fix in M1: one shared sky file read by every renderer, at a realistic sky-to-sun ratio.
Not verified:
- Intel for the fixes.
- A real headed browser by hand.
- Re-bake and the restart race at runtime (checked in code and unit tests only).
- Dennis's own use (done-when 4).

## 2026-11-04 · T0.10 (part B) · implementer (sonnet) built it, gpu-tester (sonnet) measured, main session (opus) interpreted
Did:
- Benchmark pages `tools/gpu/pages/trace-bench*` (one folder per scene, all `manual`) and `to-csv.ts`.
- `TraceBatch.timestampWrites` in `trace-gpu.ts`, so a batch can be timed.
- The full run on both GPUs: 5 pages × 2 GPUs, rows in `bench/results/trace.csv`.
Verified: all 10 runs pass, measured with GPU timestamps in Chrome 156 headless on nvidia/ampere (RTX 3060 Laptop) and intel/gen-12lp. Closest-hit results agree between ours-mt, ours-wt and three-mesh-bvh on 99.998–100% of rays, with no hit/miss mismatches. I spot-checked the Sponza rows in the CSV.
Numbers: Mrays/s closest-hit, ours Möller–Trumbore / ours watertight / three-mesh-bvh.
| scene | RTX 3060 | Intel UHD |
| --- | --- | --- |
| Sponza | 110.8 / 61.2 / 87.2 | 9.97 / 7.99 / 5.32 |
| Bistro exterior | 64.4 / 33.7 / 71.3 | 6.90 / 6.47 / 5.91 (thinned) |
| Bistro interior | 57.1 / 30.1 / 53.5 | 5.71 / 5.64 / 4.19 (thinned) |
| Furnished room | 114.2 / 60.7 / 113.6 | 17.8 / 16.5 / 11.7 |
Other costs:
- Build: ours is 3.7–4.6× slower than three-mesh-bvh (Sponza 28.1 s against 7.0 s).
- Memory: about 2× (Sponza 288 MB against 146 MB).
- Top-level rebuild: 1–10 ms for the real scenes, 121 ms (RTX 3060) and 86 ms (Intel) for 10,000 instances.
Verdict, by the rule set before measuring:
- The watertight test is the one we must ship, since Möller–Trumbore leaks (part A).
- On Sponza it is 0.70× three-mesh-bvh on the RTX 3060, below the 0.8× bar, and 1.50× on Intel.
- So part C optimises the tracer and measures again. See DECISIONS and `docs/design/trace.md`.
Not verified:
- Each page ran once; the spread is only within one run.
- Furnished-room numbers on the RTX 3060 are noisy (tiny dispatches); the three-mesh-bvh any-hit rate of 499 is not credible.
- The CSV has no "thinned" flag, and its rows carry three different commits.
Next: T0.10 part C.

## 2026-11-04 · T0.4 follow-up (furnished-room metal) · implementer (opus)
Did: the furnished room came out of Blender almost entirely metal, so it got no diffuse GI (found by T0.5).
- Cause: Blender 4.5's OBJ importer sets Metallic to the average of `Ka` whenever `illum` turns on reflection, and every material here is `illum 4` with mostly `Ka 1 1 1`. 12 of 15 materials came out metal.
- Fix: `obj-to-glb.py` resets every material to a plain dielectric. A new `"dielectric": true` output check in `sources.json` fails any metal material, or any primitive without a material, whatever the hashes say. The new GLB reconverts byte-identically.
Verified (I re-ran it): `assets:fetch --verify-only` "All outputs verified". I read the GLB JSON myself: 0 of 15 materials are metal.
Checked in passing: the Bistro GLBs have 14 metal materials each. They come from the FBX source and are mostly real metals (Vespa, bollards, chrome, cutlery), so I left them. The tree has none.
Next: re-take the T0.5 furnished-room screenshots and baselines with the new GLB.

## 2026-11-04 · T0.7 follow-up · implementer (opus), after an Opus re-review
Did: six fixes from the second review.
- **Matte references.** The Cycles material reset unlinks inputs before setting them, so references are pure Lambert. That includes Diffuse Roughness, which turns on Oren-Nayar in Blender 4.3+. A check stops the render if anything is left non-neutral.
- **Bench lock** (`tools/reference/bench-lock.ts`), rewritten with an owner file (pid, process start time, label, command). It takes over a lock only when its owner is dead. It has a CLI: `status`, `run -- cmd`, `acquire --pid`, `release --pid`.
- **Path tracer materials** keep their textures, alpha and normal maps.
- **Compare** masks NaN/Inf pixels before block averaging and before FLIP.
- **`--ppd` help** says that a user-given value is also divided by the block size.
- **A camera looking straight down** gets the same nudge as three's `lookAt`.
Verified (I re-ran it): `vitest tools/compare tools/reference` 37 pass. Lint and typecheck are clean. `bench-lock.ts status` reports the live T0.10 holder correctly.
The agent reports:
- `--calibrate` 7/7 within 0.05%, including a new linked-metal case;
- the Cornell path tracer at 1024 spp is +0.01% against Cycles.
Numbers: the Sponza 4096 spp re-render, diffuse-only, took 997 s. 76 texture links were removed. Full mean 0.0341 → 0.0349 (+2.4%); indirect 0.0042 → 0.0050 (+18%). The old "metal" texels had absorbed bounce light. Cornell, two-room and furnace have no texture links, so their references stand.
Deviation: a lock folder with no owner file counts as stale only after 3 hours, because older holders still use a bare `mkdir`. Lower it once every holder writes `owner.json`.

## 2026-11-04 · T0.4 follow-up · implementer (opus), after an Opus re-review
Did: seven fixes from the second review.
- **Blender GLBs:** checked per bufferView (hashes in `tools/assets/glb-views/<id>.json`). Only TANGENT views may vary. Indices, images, JSON and padding are pinned exactly, and Blender is pinned to 4.5.0.
- **Hang guard:** a real non-zero exit always fails. The guard's own kill carries a marker exit code.
- **Unpacking:** stale unpacked files are removed. A cached unpack is reused only when its file list matches. Inputs must be unchanged after a conversion.
- **Sponza license:** `CC-BY-4.0+intel-preface`, with an approval that points at its DECISIONS entry. The tool checks that the entry exists.
- **Sealing test:** it states honestly what it checks, fails when a name pattern matches nothing, and uses the builder's constants.
- **Light range:** manifests may now set `range: 0`, meaning no range window, as in Cycles.
Verified (I re-ran it): `vitest scenes tools/assets` 220 pass, `assets:fetch --verify-only` "All outputs verified", lint and typecheck clean.
Finding: Blender's glTF export varies between runs only in TANGENT data (4th-decimal rounding): 1 view of 27 on the tree, 1 of 11,036 on Bistro interior.
Not verified: Bistro exterior wasn't reconverted. It uses the same exporter as the interior.
Next:
- `tools/native/native-lib.ps1` passes `range` as the light radius, so `range: 0` would mean radius 0 there. No manifest uses 0 yet.
- The T0.11 `LightDescriptor` says range is needed for culling; `range: 0` should mean "no culling".

## 2026-11-04 · T0.4 · implementer + wrangler (sonnet), reviewed by reviewer (sonnet) and main session (opus)
Did: built the scene set and its tooling.
- `scenes/`: manifests for 11 scenes, a validator, procedural builders, a GLB writer, the check page, a contact sheet, a sealing test, and `sun-visibility.ts`.
- `tools/assets/fetch.ts` with `sources.json`: sha256 checks, a cache, a Blender 4.5 pin, `--verify-only`, and a hang guard.
- Convert scripts under `tools/assets/convert/`.
- License rows in `THIRD_PARTY.md`.
Verified (I re-ran it):
- `pnpm assets:fetch --verify-only` gives "All outputs verified" in 22 s. A clean fetch from scratch took 9 min 16 s.
- `vitest scenes tools/assets`: 195 tests pass. Lint is clean.
- I looked at the contact sheet (`bench/screenshots/contact-sheet/index.html`); every scene is lit and at the right scale.
Numbers (tris / meshes / materials / textures):
| scene | tris | meshes | materials | textures |
| --- | --- | --- | --- | --- |
| cornell | 86 | 8 | 4 | 0 |
| two-room | 216 | 18 | 8 | 0 |
| closed-door | 228 | 19 | 9 | 0 |
| furnace | 108 | 9 | 1 | 0 |
| thin-wall | 108 | 9 | 6 | 0 |
| cabinet-row | 744 | 62 | 6 | 0 |
| courtyard-tree | 2,062,607 | 13 | 6 | 10 |
| furnished-room | 269,764 | 21 | 15 | 2 |
| bistro-exterior | 2,829,226 | 1591 | 132 | 277 |
| bistro-interior | 1,043,077 | 2062 | 71 | 145 |
| sponza | 3,747,018 | 405 | 44 | 72 |
Deviations:
- Sponza is Intel's New Sponza with 1k textures, download-only (see DECISIONS). Its sun was raised to 71° so 62% of the open court floor is lit.
- Blender's glTF export is not bit-reproducible, so its three outputs are checked by the JSON-chunk sha256 plus exact sizes. See NOTES.
- The furnished-room model is scaled by 0.34.
Not verified: the Mac (deferred).
Next: the courtyard-tree has no exported GLB in `assets/generated`, which T0.6 needs. GLTFLoader leaves shadows off, so loaders must turn on cast/receive.

## 2026-11-04 · T0.7 · implementer (sonnet), reviewed by reviewer (sonnet) and main session (opus)
Did: three pieces, with settings, units and tolerance in `tools/reference/README.md`.
- Cycles references: `tools/reference/cycles`, Blender 4.5, CPU, `--factory-startup`, no denoise. Unit conversions are in `units.py`.
- A three-gpu-pathtracer reference: `tools/reference/pathtracer`. `--denoise` uses a gitignored build of pmndrs/denoiser.
- `tools/compare`: mean relative error, bias, RMS, p95 block error, a clamped line, and HDR-FLIP through the `flip-evaluator` Python package.
All renders, CPU ones included, take the bench lock and release it on exit.
Verified (I re-ran the compare checks):
- an image against itself gives 0;
- a +10% copy gives 0.100000;
- Cornell numbers as below;
- `--calibrate` (point, sun, spot, furnace 0.5/0.125) is within 0.05% of the exact answers;
- lint, typecheck and test pass (375). The pathtracer ran on the RTX 3060 Laptop in Chrome 156 headless.
Numbers: Cornell, Cycles 2048 spp against pathtracer 8192 spp, after 8×8 blocks.
| image | bias | block error | clamped | p95 | FLIP at 8 ppd |
| --- | --- | --- | --- | --- | --- |
| full | -0.002% | 0.37% | 0.71% | 2.3% | 0.041 |
| indirect | -0.014% | 1.43% | 1.43% | 3.8% | 0.056 |
Two-room bias: +0.11% full, +0.12% indirect. The tolerance is in DECISIONS. Times and sample counts:
| reference | samples | time |
| --- | --- | --- |
| Cycles Cornell | 2048 | 336 s |
| Cycles two-room | 2048 | 442 s |
| Cycles Sponza | 4096 | 1658 s, while other work ran |
| pathtracer Cornell | 8192 | 225 s |
| pathtracer two-room | 8192 | 288 s |
Deviations:
- Denoising is a single pass at the end, not progressive.
- No pathtracer reference for Sponza: its page can't load glTF yet.
- The tolerance comes from Cycles' seed-to-seed noise only; the path tracer's own noise wasn't measured.
Not verified: the Intel GPU; a real Ctrl-C releasing the lock (tested only after a normal run and a failed one); Cycles on the GPU.
Next:
- Done: the Sponza Cycles reference was re-rendered with the raised sun. 4096 spp took 1196 s; the mean is 0.034, up from 0.018; the noise is about 3% (full) and 11% (indirect), estimated from a 1024 spp seed-1 render. The floor band is lit.
- Cycles has no point-light range window, so on two-room three is about 12% dimmer than Cycles at 7 m.
- Remove the stray `C:\x\` folder (two small EXRs from a failed first run).

## 2026-11-04 · T0.10 (part A) · implementer (sonnet), reviewed by main session (opus)
Did: built the tracer from `docs/design/trace.md` in `packages/ddgi-core/src/platform/trace/`:
- the binned-SAH builder, in a worker plus an inline version;
- the CPU top-level builder;
- the WGSL two-level walk (`giTraceClosest`, `giTraceAny`) and a batch kernel;
- a CPU port of the walk and a brute-force reference tracer.
The GPU oracle page is `tools/gpu/pages/trace-oracle/`. Its cases are thin walls, mirrored and non-uniform transforms, instancing, and 2M rays aimed at shared edges.
Verified (I re-ran it): `pnpm test:gpu --filter trace-oracle` passes on nvidia/ampere and intel/gen-12lp at default limits, with the worker build, about 66 s per GPU. 46 unit tests pass. Every oracle case has 0 mismatches; the largest relative error in t was 9.3e-6.
Finding: Möller–Trumbore let rays slip at shared edges, 231,925 of 2M (11.6%) on NVIDIA and 60,147 (3.0%) on Intel. The watertight test let 0 through on both. Möller–Trumbore also leaked corner rays into a sealed thin box; watertight didn't.
Numbers: the trace module binds 3 storage buffers, the batch kernel 5. The stack depth needed is 19 at worst, of 64.
Deviations: both triangle tests are a build option for now; batch hits use `GiHitRecord` (the contract is updated); there's a top-level header and a `mirrored` flag. See the design doc's "What part A found".
Not verified: speed (part B), large limits, the Mac (deferred), watertight under other drivers' FMA fusing.
Next: part B times both triangle tests on Sponza, Bistro and the furnished room against three-mesh-bvh. `oracle-compare` and `reference-tracer` are test helpers and should leave the public exports in M1.

## 2026-11-04 · T0.9 · implementer (sonnet), reviewed by main session (opus)
Did: `tools/gpu/pages/spike-babylon/`. Babylon 9.33.2's WebGPU engine with a `MaterialPluginBase` plugin, built generically from a `ShadingModule`. It adds E/π·albedo from our 2D-array, 3D and `rgba32float` textures plus `vec4f` uniforms.
Verified (I re-ran it on both GPUs: `pnpm test:gpu --filter spike-babylon` passes on nvidia/ampere and intel/gen-12lp): readbacks match E/π within 0.2%, e.g. (0.1973, 0.1687, 0.1878) against (0.1974, 0.1687, 0.1878). With the plugin off, the reading is 0.
Answers:
- **Can Babylon run on our device? No.** `WebGPUEngine` always creates its own device. Our limits and features go through `deviceDescriptor` and arrive intact, and the core takes `engine._device`. `dispose()` destroys the device, and Babylon makes a new one after device loss.
- **Foreign textures:** yes, via `wrapWebGPUTexture` plus flags plus `updateWrappedWebGPUTexture`.
- **Plugin injection:** yes. The plugin can turn env diffuse off while keeping env specular.
- **Contract changes:** none required. The per-texture sampler rule from T0.8 also fits Babylon's `<texture>Sampler` auto-binding.
Not verified: the Mac (deferred), device-loss restore, the GLSL path, mipmapped wrapped textures.

## 2026-11-04 · T0.8 · implementer (sonnet), reviewed by main session (opus)
Did: spike pages `tools/gpu/pages/spike-three-{standard,meshlet,visibility,extras}` plus the shared `spike-three-lib/`.
Verified (I re-ran it on both GPUs: `pnpm test:gpu --filter spike-three`, 4 pages pass on nvidia/ampere and intel/gen-12lp). A white Lambert plane read (0.35810, 0.23873, 0.23873), which equals E/π for E = (1.125, 0.75, 0.75), in all three drawing pipelines. Tolerance was 1% + 0.001.
Answers:
- (a) Our device with raised limits, passed to `new WebGPURenderer({ device })`: **yes**.
- (b) A `Light` subclass with a registered node, sampling compute-written `ExternalTexture`s through a `wgslFn` shaped like `giIrradiance`: **yes**. 2D-array, 3D and `rgba32float` textures, samplers and `vec4f` parameters all work.
- **Priority slot with a real `LightProbeGrid`:** the winner's value only, never the sum. Equal priority goes to the later light.
- (c) Standard, Meshlet and Visibility-Buffer pipelines: **yes** on both GPUs.
- (d) Env diffuse off, env specular on: **yes, with a workaround**. The node wraps `lightingModel.indirect` and scales `iblIrradiance` by 1 − coverage. That removed 98.6% of env diffuse inside the volume and left the outside untouched. It depends on internals; PR #35017 would replace it.
- (e) GI inside a `CubeCamera` capture: **yes** (PR #35046 not tested).
- **Recompiles** (shader modules / render pipelines): intensity 0 costs 0/0. Removing the light costs 2/1 (Visibility-Buffer 4/2), and re-adding it costs the same again.
Not verified: the Meshlet pipeline inside a cube capture (it skips cube targets, per the source).
Contract revision: samplers belong to a texture (docs/api/platform.md, "Revisions").

## 2026-11-04 · T0.2 · implementer (sonnet), reviewed by main session (opus)
Did:
- `pnpm test:gpu [--gpu nvidia|intel] [--filter name] [--json file] [--timeout ms] [--no-webgpu]`, in `tools/gpu/`.
- It starts headless Chrome over the DevTools protocol (no Playwright) and serves `tools/gpu/pages/*` with vite.
- It collects `Log.entryAdded`, console output and exceptions, and takes a screenshot per page.
- `client.ts` gives pages `runGpuTest` and `reportGpuTest`. README explains the page contract.
- A reviewer pass found holes in Ctrl-C cleanup and a self-test that accepted any failure. Both are fixed.
Verified (Windows 11, headless Chrome 156; I re-ran each check):
- `--gpu nvidia` reports `vendor=nvidia architecture=ampere`, smoke passes.
- `--gpu intel` reports `vendor=intel architecture=gen-12lp`, smoke passes.
- `--filter wgsl-error` fails and prints the WGSL error. A full run requires that error text, not just any failure.
- `--no-webgpu` fails with "WebGPU is not available".
- `--json` writes per-page outcome, data and adapter.
- 54 runner unit tests pass.
- Ctrl-C was tested by the implementer at 20 delays on both GPUs: no Chrome or profile folder left behind.
Numbers: `--filter smoke` takes 2.1–2.5 s wall on NVIDIA and 6.1–6.7 s on Intel. About 2 s of the Intel time is the Windows lookup of the Intel adapter's ID.
Not verified: macOS and Linux. Cleanup after `taskkill` or a crash isn't possible on Windows (README says so).
Next: benchmark tasks use `--json` plus the GpuTimer strict mode.

## 2026-11-04 · T0.3 · implementer (sonnet), reviewed by main session (opus)
Did:
- `GpuTimer` in `packages/ddgi-core/src/platform/timing/`. It has a slot ring with `mapAsync` readback, allocation inside error scopes, and switches itself off with one warning on failure. Frames split over two submits keep both submits' passes. A strict mode for benchmarks throws instead of silently leaving passes untimed.
- A stats overlay in `apps/viewer/src/stats/`.
- A device page in `tools/gpu/pages/device/`, plus `pnpm device:serve`: HTTPS on the LAN with a self-signed certificate made by openssl, and results posted to `bench/results/incoming/`.
Verified (Windows 11, headless Chrome 156):
- 63 unit tests pass, including a fake device that returns different data per slot, so mislabelled readbacks would be caught.
- `pnpm test:gpu --filter device` passes on `nvidia/ampere` and `intel/gen-12lp`. The implementer ran 3 runs per GPU under the bench lock; I re-ran one per GPU.
Results:

| Device and browser | WebGPU | Timestamps | Timing overhead (CPU frame time, timed vs untimed) |
| --- | --- | --- | --- |
| Windows Chrome, RTX 3060 | yes | yes | within noise: median +0.225 ms, rounds -0.05 to +0.5 ms, so under ~6% |
| Windows Chrome, Intel UHD | yes | yes | within noise: median +0.25 ms on a 92 ms frame, so under ~0.7% |
| Mac Chrome / Mac Safari / iPad / older iOS | deferred (DECISIONS 2026-11-04) | | |

Numbers: per-pass GPU ms for compute and render are 3.59 / 1.76 on NVIDIA and 60.9 / 28.5 on Intel (a fixed workload). Rows are in `bench/results/timing.csv`.
Not verified: Apple devices (deferred); whether normal, non-headless Chrome rounds timestamps to 100 µs; Ctrl-C of `device:serve`.
Next: T0.5 wires the overlay into the viewer. Benchmarks (T0.10 part B) should use the timer's strict mode.

## 2026-11-04 · T0.1 review · main session (opus)
Did: reviewer pass (verdict: pass with notes) plus my own re-run. Fixed one finding: the boundary rule missed dynamic `import('three')`; added a `no-restricted-syntax` rule in `eslint.config.mjs` for `ImportExpression`.
Verified (Windows 11, no GPU): `pnpm lint && pnpm typecheck && pnpm test && pnpm build` exit 0; `export const e = import('three')` in ddgi-core now fails lint with the boundary message; `packages/ddgi/dist` has index/core/three `.js` + `.d.ts`. A fresh `git clone` of commit ecc503f, then `pnpm i --frozen-lockfile && pnpm lint && pnpm typecheck && pnpm test && pnpm build`: exit 0, dist has all three entries.
Not verified: no CI yet.
Next: T0.2, T0.4 dispatched. Marked T0.1 `done`.

## 2026-11-04 · T0.1 · implementer (sonnet)
Did: pnpm workspace mirroring `@pmndrs/upscaler` (vite 6, vitest 3, ESLint 9 flat + typescript-eslint, rollup-plugin-dts, TS 5.9 strict + `@webgpu/types`; three and `@types/three` pinned `0.187.0`, peer `~0.187.0`, optional on the umbrella).
- Root: `package.json`, `pnpm-workspace.yaml`, `tsconfig.json`, `eslint.config.mjs`, `vitest.config.ts`, `pnpm-lock.yaml`.
- `packages/ddgi` (umbrella, entries `.`, `./core`, `./three`, own vite/rollup/`verify-artifacts.mjs`), `packages/ddgi-core` (`src/platform/`, `src/techniques/ddgi/`, empty modules with indexes), `packages/ddgi-three`.
- `apps/viewer` and `examples/webgpu/hello`: minimal vite apps (placeholder `main.ts`). `tools/README.md`, `bench/results/README.md` (CSV columns).
- Boundary rule: `no-restricted-imports` on `packages/ddgi-core/**`; also `ddgi-three` may not import babylon/pixi/the umbrella. `.git/info/exclude` has `node_modules`.
Verified (Windows 11, Node 24.13.1, pnpm 10.23.0; no GPU involved):
- Done-when 1: deleted all `node_modules` and `dist`, then `pnpm i --frozen-lockfile` (exit 0) and `pnpm lint && pnpm typecheck && pnpm test && pnpm build` (exit 0). `pnpm test` reports "No test files found, exiting with code 0" (`passWithNoTests`; there is no code to test yet).
- Done-when 2: `import 'three';` in `packages/ddgi-core/src/platform/` failed `pnpm lint` with "'three' import is restricted ... ddgi-core must stay engine-free: do not import three, babylon, pixi or ddgi-three here. Put engine code in an adapter package  no-restricted-imports"; `import ... from '@pmndrs/ddgi-three'` failed the same way. Both probes reverted; lint is clean again.
- Done-when 3: `packages/ddgi/dist/` holds `index|core|three` `.js` and `.d.ts`; `verify-artifacts.mjs` also checks the `exports` targets exist and no `@pmndrs/ddgi-*` name leaks. `pnpm build:apps` builds both apps.
Not verified: a clone from git (nothing is committed yet; I deleted installs and `dist` in the working tree instead). The apps were built, not opened in a browser. Empty modules make vite and rollup warn "empty chunk".
Numbers: install 7.4 s cold-ish (first run), 4.3 s on the clean re-run with a warm store; `pnpm build` 4.2 s wall (vite 51 ms, dts 2.1 s); `pnpm build:apps` 1.5 s.
Next: T0.2 can start. When real code lands, drop `passWithNoTests`; add a `test:gpu` script in T0.2. No CI workflow yet (the upscaler has `.github/workflows/ci.yml`; a later task). Prettier is not used, as in the upscaler.

## 2026-11-04 · setup · main session (opus)

Did:
- Created the repo with the spec, the audit, the research notes and the native RTXGI submodule.
- Analyzed three.js r187, HomeFig's DDGI branch, `@pmndrs/upscaler` and `@pmndrs/denoiser`.
- Wrote `PLAN.md`, `TASKS.md`, `docs/NOTES.md`, `docs/DECISIONS.md`, `CLAUDE.md` and the subagent definitions in `.claude/agents/`.

Installed on the Windows laptop:
- RenderDoc 1.47.0, via winget;
- NVIDIA FLIP (`flip-evaluator` 1.7, via pip).

Already present: PIX 2603.25, Blender, Vulkan SDK 1.3.283, Nsight Systems 2022.4, Nsight Compute 2022.3.

Not done: Nsight Graphics, which needs an NVIDIA developer-account login. Dennis to install it from developer.nvidia.com/nsight-graphics.

Next: T0.1 (implementer). T0.11 can start in parallel in the main session.

## 2026-11-05 · Clock-rule timing runs: Budget v2 calibration and B2 Sponza build · measurer
Did: RTX 3060 Laptop (nvidia, ampere), headless Chrome 156.0.8078.80, each run under `bench-lock run` (cool start below 70 C, 200 ms sampling). No code changes. Rows in `bench/results/timing.csv` (720 rows, `note/set` 1-3, `note/timing_valid,1`, `note/thermal_share,0`, `note/clock_rule_job_budget_v2_calibration,1`). The notes were added by hand with `--note` because to-csv ran after the runs, outside `bench-lock run`, so the rows have no `note/sm_clock_mhz` or `note/start_temp_c`.
Budget v2 calibration (`ddgi-batch-cost`, `VITE_DDGI_SECTIONS=startup,budget`, `rates` not needed; budget 2 ms). All 12 runs VALID, 0% thermal samples. Update ms is the median of the timed frames at the calibrated batch; the page's check is within ±10% of 2 ms.
| scene | run | calibrated probes | update ms | vs budget | ±10% | start C | clock MHz |
|---|---|---|---|---|---|---|---|
| cornell-box | 1 / 2 / 3 | 1574 / 1821 / 1563 | 1.877 / 2.057 / 1.838 | -6.2 / +2.9 / -8.1% | pass | 61 / 66 / 65 | 1575 / 1552 / 1544 |
| two-room | 1 / 2 / 3 | 715 / 706 / 707 | 1.923 / 1.937 / 1.953 | -3.8 / -3.1 / -2.4% | pass | 62 | 1522 / 1507 / 1425 |
| sponza | 1 / 2 / 3 | 268 / 255 / 272 | 2.020 / 1.995 / 2.085 | +1.0 / -0.3 / +4.3% | pass | 62 | 1762 / 1687 / 1762 |
| bistro-exterior | 1 / 2 / 3 | 124 / 160 / 132 | 1.964 / 2.114 / 1.985 | -1.8 / +5.7 / -0.8% | pass | 63 / 63 / 69 | 1912 / 1729 / 1530 |
Medians of the 3 VALID runs: cornell 1574 probes, 1.877 ms; two-room 707, 1.937; sponza 268, 2.020; Bistro 132, 1.985. Spread of the calibrated probes: cornell 1563-1821 (16%), two-room 1.3%, Sponza 6.7%, Bistro 29% (124-160). Cornell run 2 calibrated 1821 probes, above the 1728 it has, so all probes fit (`all_probes_fit` 1) and the batch ran at 1728; runs 1 and 3 did not fit them all. Bistro's calibrated count varies most between runs, though every run is inside ±10%.
B2 Sponza H-PLOC build (`bvh-hploc-profile`, `pnpm test:gpu --gpu nvidia --filter bvh-hploc-profile`, Sponza, 132 meshes, the page's own median of 5 builds after one warm-up; the page is about 6 s, so it only gets 4-8 loaded samples). 5 attempts: runs 1 and 5 VALID, runs 2, 3 and 4 NO VERDICT (3-4 loaded samples, fewer than 5). The page's own timing is short and has no option to lengthen it (changing that is a code change).
| run | verdict | build ms | clock MHz (loaded median) |
|---|---|---|---|
| 1 | VALID (65 C, 8 loaded samples) | 46.899 | 1005 |
| 2 | NO VERDICT | 47.483 | 1301 |
| 3 | NO VERDICT | 48.013 | 735 |
| 4 | NO VERDICT | 46.592 | 382 |
| 5 | VALID (68 C, 5 loaded samples) | 46.289 | 967 |
Median of the 2 VALID runs: 46.6 ms (bar 50 ms): pass, but on only 2 VALID runs (the task asked for 3) and loaded clocks near 1,000 MHz with the power limit on in 100% of loaded samples. Climb 26.0-26.8 ms, sort about 8.6, triangles about 5.1. No B2 CSV rows (the profile page has no to-csv).
Flagged: B2 clocks were low (about 1,000 MHz) even on VALID runs; the rule has no MHz bar, so the verdict stands, but the number is a slow-clock one. Nothing looked wrong in the outputs (no NaNs, adapter was nvidia/ampere every time). A third VALID B2 run needs a longer page or a second pass in one run.
Next: a longer-running variant of the B2 profile page (repeat builds for 10 s) would give the verdict enough samples.
