# Split RC plan

## Where we are (2026-11-27)

The native solver passed its five original phases, but the [audit](divergence.md) found it is not the paper's algorithm: it is a dense 0.5 m grid with three levels, and twelve of sixteen parts differ from the paper for no recorded reason. Dennis's call (DECISIONS 2026-11-27): rebuild it the paper's way first, then adapt it to our system, then improve on it. The old phases are kept [below](#earlier-phases-the-dense-prototype) as history.

Three phases. A phase is done when its checks pass on a real GPU and the reviewer has re-run them.

| Phase | Goal | Done when |
| --- | --- | --- |
| 1. The paper's structure (SRC.4) | Probes, cascades, directions, rays, merge and shading as the paper and Chandra have them. Memory and speed are recorded, not limited. | The native gallery looks like the Three.js arm at the same settings, and the analytic checks pass. |
| 2. Fit our system (SRC.5) | Run on the GI platform like DDGI and the radiance cache. Handle moving and added geometry. Work within browser and device limits. | It runs in the viewer on the shared test scenes, and each change from phase 1 has a reason and a measurement in DECISIONS. |
| 3. Better than the paper (SRC.6) | Experiments that improve quality or speed past the source. | Each experiment is kept or dropped on measured results. |

## Phase 1: the paper's structure

A new solver in `packages/ddgi-core/src/techniques/radiance-cascades/split/`, built in the steps below. The dense solver stays selectable in the gallery (`?backend=dense`) until step 9 deletes it, so every step can be compared side by side. The transport interface (`NativeRcTransport`: rays in, radiance and hit distance out) stays as it is until step 8.

Settings are the paper's (section 7) unless noted: 4 cascades, 32 directions at the first (8 × 4), ×4 directions and ×4 ray length per cascade, first ray length 1.6 × probe spacing. All are options, none hard-coded. The gallery runs the Three.js arm's values: 0.10 m probes out to 1.5 m, 10 levels of detail, decay 0.94.

| Step | Build | Check that fails if the step is faked |
| --- | --- | --- |
| 1.1 Layout and math | Storage layout for any cascade count. The equal-area direction mapping (Algorithm 2) and its bin index. Cell keys. Level of detail and blend weights of a position. Ray lengths. The R2 sequence. In TypeScript, unit-tested. The same functions in WGSL follow in step 1.2, where a GPU page checks them against these. The CPU versions of merge and irradiance come with steps 1.5 and 1.6. | Unit tests: decode(encode(d)) = d, every bin has equal solid angle, four child bins lie inside their parent, keys round-trip, ray ends are one probe spacing apart at every cascade. |
| 1.2 Sparse probes | One hash table per cascade, rebuilt each frame, pointing into a pool of probes that keep their slot while alive. Visible pixels insert first-cascade probes; each probe inserts its parent. Free list and lifetimes. | GPU page: every valid pixel finds its probe, a probe keeps its slot across frames, an unseen probe is freed, a full pool drops probes without corrupting others. |
| 1.3 Rays | Algorithm 3: count rays per probe, sum into parents, hand each probe a contiguous run of R2, jitter per frame, flip to the surface's side. Ray start scales with probe spacing. | GPU page: share of last-cascade directions filled in one frame. Swapping R2 for random directions must fail it. |
| 1.4 Deposit and history | Ray splitting into the pool, each ray added straight into its directions' float sums (compare-and-swap, no second buffer). Count-weighted sums with decay, held below 2 rays. Rays seen per probe. | GPU page: exact-split, miss and near-occluder cases from `rc-native-core`, per cascade. |
| 1.5 Merge | Eq. 7 with the 8 surrounding parents that exist, weighted by distance and rays seen. | GPU against the CPU version on a small fixed scene; a merge that reads one parent must fail. |
| 1.6 Shading | 6 × 6 octahedral irradiance map per probe. Pixels blend 8 probes and two levels of detail. | `rc-native-core`'s four analytic cases on the new solver. A tilted-normal case the six-axis cube gets wrong. |
| 1.7 Gallery | The new solver as the gallery's native arm. World positions at full precision (32-bit float or rebuilt from depth in the solver). | Gallery and door pages run. Still receiver view compared with the Three.js arm, second bounce off in both. |
| 1.8 Second bounce | Probes two levels coarser at last frame's hits. The transport returns the hit's normal and albedo so the solver can add the bounce. | Each pass against the CPU version. A closed box whose faces glow and reflect settles at the glow over one minus the albedo, and stays at the glow with the bounce off. A ceiling that glows over a reflecting floor gets back the light the method's 32 directions give. Gallery and door receivers against the Three.js arm, bounce off and on. (The first check named here, a CPU one-bounce integral of the door scene, was dropped: its number, 0.170, has no source we could find. DECISIONS 2026-11-27.) |
| 1.9 Close | Delete the dense solver and its pages' dense paths. Rewrite SPEC. Park `specular.ts` for phase 3. | The reviewer re-runs every RC page on the Mac; Windows run listed in PROGRESS. |

**Built so far (2026-11-27):** steps 1.1 to 1.8. Step 1.8's check is `rc-split-bounce`: every pass of the second bounce against the CPU version (`bounce-rule.ts`), probes at hits outliving their rays by ten frames, the screen's probes getting their slots before the hits' when the pool is short, a closed box whose faces glow and reflect half the light settling at 2.0003 times the glow (exact: 2), and a ceiling lit only by what a floor reflects matching the method's own sums within 5%; 40 broken versions of the bounce fail it. Step 1.9, removing the dense solver, waits for Dennis's go-ahead: the polished scenes' reflections go with it until phase 3. Step 1.1's check is `split/split.test.ts`. Step 1.2's checks are the GPU pages `rc-split-math` (the WGSL math against the CPU functions) and `rc-split-probes` (the probe tables). Step 1.3's check is `rc-split-rays`: one frame fills 77% of a last-cascade probe's directions where random directions fill 61%. Step 1.4's check is `rc-split-deposit`: a stand-in transport gives every ray a known result, and what each direction of each probe stores is compared with the CPU's, with `rc-native-core`'s cases stated for every cascade. Step 1.5's check is `rc-split-merge`: every value the merge stores is compared with the CPU version's, and on a dense floor a sky, an occluder and light that changes across the floor arrive as Eq. 6 and 7 say; a merge that reads one parent fails it. Step 1.6's check is `rc-split-shade`: every map texel and every pixel against the CPU version, `rc-native-core`'s four cases at every pixel of a dense floor, and a sky brighter to one side on four tilted surfaces, which the solver gets within 4% where six axis values would miss by 11 to 14%. Over all normals the maps are up to 10% of such a sky's range off (NOTES). Step 1.7's checks are `rc-split-solver` (the whole solver with the real ray tracer: a glowing box, an open sky, a half-covered sky) and `rc-split-gallery` (the gallery and the door scene on both arms, second bounce off: brightness 0.99 of the Three.js arm's, frame-to-frame change 0.95 to 1.0 of its). Step 1.2 has every pixel ask for its probes, as the paper's Algorithm 1 does. The Three.js port asks from a coarser grid of points to save time; that is a speed option for phase 2.

**Phase 1 targets (proposed, Dennis to confirm):** at matched settings, still camera, the native arm's mean indirect brightness within 10% of the Three.js arm, and its frame-to-frame change no more than 1.5× the Three.js arm's. Door receiver with the bounce off within 10% of the CPU integral (0.170; the dense solver reads 0.135). Sponza against Chandra, memory and GPU time are recorded, not gated.

## Phase 2: fit our system

Starts only after phase 1 closes. Each item is a change from the baseline, so each gets a before and after.

- **Join the GI platform.** Split RC becomes a `GITechnique`: the platform's scene, tracer, sky, sun, lights and textured hit shading replace the stand-alone transport. It then runs in the viewer on Sponza and Bistro and on the Cycles accuracy page, next to DDGI and the radiance cache.
- **Moving and added geometry.** Measure how long stale light lasts when a door closes or an object appears, then use the platform's change events to speed up the probes near a change.
- **Speed.** In the gallery the new solver's whole frame takes 2 to 3.5 times the Three.js arm's (9 to 10 ms against 3 to 5 ms at 640 × 360 on the M5 Pro, one ray per 2 × 2 pixels). Time each pass first. Known candidates: every pixel asks for its probes where the port asks from a coarser grid; every thread of a probe looks its surrounding probes up again in the merge; every ray adds to its probes' ray counts with a retry loop.
- **Browser and device limits.** Storage buffers per stage, buffer sizes, 32-bit keys, memory on phones. Pack radiance into fewer bytes, coarsen levels of detail when the pool fills, and pick ray and probe budgets per device preset.
- **Upscaler.** Probe spacing in render or display pixels, G-buffer at render size, checked with `rc-polished-quality`.
- **Re-measure the three earlier "kept" choices** (rays per block, plain running average, forgetting unseen directions) on the new structure.

## Phase 3: better than the paper

Experiments, each behind a setting and kept only on measured results.

- From the paper's own future work (section 8.1): a fixed ray budget per probe; history that gives new probes more rays and reacts to lighting changes.
- A screen-space near field ("cascade −1", section 7.1) for detail smaller than a probe.
- Rough reflections by the paper's cone lookup (section 7.1), replacing `specular.ts`.
- Less leaking: probes split by surface orientation (the port's `orientations`), or visibility-aware blending.
- A better irradiance map. For light that depends on direction, 32 directions and four texels of the 6 × 6 octahedral map are up to 10% of the light's range off (measured, NOTES): more texels, another layout, or the 32 directions read directly.
- The merge's floor on the total weight of the surrounding probes (the port's 1e-5): where probes' counts of rays seen have faded, the light from beyond fades with them instead of being divided through.
- Which level of detail a pixel's ray is drawn in where it blends two. Phase 1 uses the finer one that has a probe, which is Chandra's choice except exactly on a level's edge; the port uses the one with the larger blend weight.
- Split RC as a denoiser input for `@pmndrs/denoiser` (section 7.1).

## How the work flows

The lead writes each step's design and reviews it. An implementer builds one step at a time. The gpu-tester measures. The reviewer re-runs the checks and reads the diff before a step is marked done. No step is reported as working from a build alone.

---

# Earlier phases (the dense prototype)

## Phase status

All five original phases pass under the web acceptance criteria agreed on November 19. Chandra and S5 are comparison tools for diagnosing artifacts. Browser frame cost, memory, temporal response and visible quality at the intended display resolution drive solver choices. [Decision](../DECISIONS.md#2026-11-19)

| Original phase | Status on the RC branch | Evidence or remaining work |
| --- | --- | --- |
| Reference rail | Passed | S5 Three.js port, fixed rail and lighting cues verified on NVIDIA. |
| Interval seam | Passed | GPU fixtures cover interval boundaries, misses, near occlusion and directional splits. |
| Shared tracer | Passed | The [transport fixture](../../tools/gpu/pages/rc-transport/) checks hit distances, misses, emission and analytical diffuse lighting before and after a blocker moves. The gallery passes the shutter-response and offscreen-light checks. The [Sponza comparison](chandra.md) records remaining visual differences for investigation when they affect the web demos. |
| Dynamic occlusion | Passed | Both backends darken and recover on the moving shutter. The response curves and independent emitter integral are in the [progress log](../../PROGRESS.md). |
| Reconstruction and hardware | Passed | Windows passed the 24-pose polished-rail quality check and three idle RTX reflection pairs. Normal gallery pacing gave pooled medians of 6.29 ms on and 3.61 ms off with 0–1% GPU use before Chrome. Three clock-qualified uncapped pairs gave 2.11 ms on and 1.76 ms off over the extended rail. Intel Gen12LP passed solver, transport and reflection correctness. On an Apple M5 Pro (macOS 26.6.2, Chrome 158) at `d8b9776`, all eight correctness fixtures, the quality check, six idle reflection pairs and the examples smoke test passed. The shutter reached 90% at 2 frames after closure and 12 after reopening. Polished-floor RGB error was 2.137/255 at 1.5× and 2.630/255 at 2×. Uncapped reflections cost 1.30 ms on and 1.14 ms off over 1,440 frames each. The [Apple Metal issue](https://github.com/pmndrs/gi/issues/43) holds the full results. |

The [upstream Chandra build](chandra.md) and three polished-floor experiments now run on Windows. See the [experiment list](../../research/radiance-cascades/reflections.md) for their individual checks.

| Stage | Work | Evidence to advance |
| --- | --- | --- |
| Reference rail | Pin the S5 solver and its notices. Build a small architectural passage with bounced color, a repeatable route and lighting cues. | The built example runs on a hardware adapter. Receiver pixels respond to the lamp. Record resource limits and timing scope. |
| Interval seam | Feed a known triangle fixture and explicit GPU ray records into the pathtracer dispatcher. Classify endpoints, misses, transparent intervals and the unobserved tail. | GPU records agree with analytical expectations at both sides of a seam. |
| Shared tracer | Keep the reference selectable. Implement a GI-owned surface-ray generator, closest-hit and hit shading, then deposit, merge and gather the observed intervals. | Check hit distances, visibility and outgoing light on known geometry. Exercise the native transport on the rail, shutter and Sponza. Use per-ray and image comparisons to investigate visible defects. |
| Dynamic occlusion | Replay a sealed side chamber with an off-screen constant emitter, a rigid sliding shutter, and a fixed receiver. Compare closure and reopening on both solvers. | Measure closed/open indirect luminance, sustained T50/T90 after travel ends, and recovery relative to the original open state. |
| Reconstruction and hardware | Compare native, reduced GI resolution and velocity/depth-aware upscaling. Evaluate a secondary NRC hook only if profiling identifies a bottleneck. | Alternate modes on the same adapter and cue, capture image pairs, then repeat on Apple Metal and Windows D3D12. |

## Reproduction

1. On a fresh checkout, run `pnpm install --frozen-lockfile` and `pnpm examples` from this GI checkout. Open the [architectural rail](http://localhost:5203/11-radiance-cascades/).
2. Replay the rail with `?stride=2` and `?stride=1`. The former schedules one primary ray per 2 × 2 cell and the latter one per pixel, before background rejection. Hold viewport, exposure, secondaries, probe capacity and camera clock constant. Switching to the direct view keeps GI computing, so use it for a lighting comparison.
3. Build with `PAGES_BASE=/gi/` and `pnpm examples:build`, then run `pnpm test:gpu --filter rc-rail`. In PowerShell set `$env:PAGES_BASE='/gi/'` before building. The [standalone interval experiment](../../experiments/rc-intervals/) has its own setup instructions.
4. Run the paired benchmark under the shared GPU lock with `node tools/reference/bench-lock.ts run --what rc-rail-budget -- node tools/gpu/run.ts --filter rc-rail-budget --json rail-budget.json`. This manual page alternates the order of stride 1 and stride 2 across three pairs, uses the demo’s 960 × 540 drawing size by default (set `VITE_RC_BUDGET_SIZE=480x270` for the smaller comparison) and measures the same 60 rail ticks in both arms. Receiver error uses normalized display RGB relative to stride 1. On a thermally limited adapter, set `VITE_RC_BUDGET_PAIR` to 1, 2 and 3 in turn and run each pair under its own cool-start lock. Keep all three clock verdicts.
5. For a performance decision take at least three alternating warmed runs at matched ticks. Record median and p95 frame times, cascade GPU timestamps, ray budget and allocated bytes. Compare post-cue images to stride 1 at the same pose. For radiometric error use a converged path-traced reference with the same materials and lights and compare linear HDR regions before tone mapping.
6. Keep startup, steady motion, a newly visible room and post-cue settling separate. Include indirect-only captures. For the shutter, normalize the fixed receiver to its measured open and closed states. A pass needs both light transfer through the open doorway and attenuation after closure.

The interactive gallery starts with the rebuilt native solver (`?backend=split`) and 1.5× temporal upscaling. `?backend=three` selects the port, and `?backend=interval` the first native version (the dense grid), which the polished scenes still use for their reflections. `bounce=off` turns the second bounce off in the port and in the rebuilt solver. Both support `scene=gallery|door`, `resolve=native|taa|upscale`, `ratio=1.5|2|3`, `sharpness=0..1` and `outputSize=preview|full`. The ratio is display width divided by render width. For a fixed receiver use `camera=receiver&view=indirect`. Use the manual GPU pages `rc-backends`, `rc-door-response` and `rc-reconstruction` for the controlled comparisons. `rc-native-core` verifies the solver contract on raw WebGPU.

For the glossy experiments, open the gallery with `scene=polished`, `scene=roughness` or `scene=reflection-motion`. Select the native interval backend and use `view=specular` to see the reflected contribution alone. Use `specular=off` for a matched composite, or `roughness=0.15` and `roughness=0.85` on a single-finish floor. The reflection-motion preset accepts `motion=left|right|still|sequence`. The GPU fixtures are `rc-native-reflections` and `rc-rough-motion`.

To compare reconstruction on the polished rail, run `pnpm test:gpu --gpu nvidia --filter rc-polished-quality`. The fixture replays the same 24 poses at 960 × 540 using the native interval solver throughout. It compares 1.5× and 2× temporal upscaling with full-resolution TRAA, repeats the full-resolution run to check reproducibility, and measures both spatial error and frame-to-frame changes in display RGB.

On NVIDIA run `node tools/gpu/pages/rc-polished-budget/run.ts` to collect three alternating on/off pairs with GPU and CPU reservations. Each arm replays the same 60 moving rail frames at 640 × 360 internal and 960 × 540 display. The timestamps span the G-buffer through the final canvas blit. The runner saves per-frame timestamps, temperature, clocks, pre-launch GPU utilization and a summary under `bench/screenshots/rc-polished-budget/`. For the independent sustained check run `node tools/gpu/pages/rc-polished-budget/run.ts <new-output-directory> --uncapped`. It replays the same first 60 ticks and continues to tick 607, capturing 480 frame spans per arm.

For the Apple Silicon run, use the [Metal handoff](metal.md). The portable kit includes the pinned tracer dependency. It builds the gallery, checks transport, shutter response and reconstruction, and runs the same three normal and three uncapped reflection pairs. Return the results archive to close the hardware phase.

Set `VITE_RC_AB_SIZE=960x540` to repeat the backend A/B at the capped preview size. The default is 640 × 360.

Reproduce the independent emitter-only numerical check with `node tools/gpu/pages/rc-door-response/emitter-oracle.ts`. It integrates direct transfer from the recessed emitting surface to the fixed receiver patch.

Branch results are in [PROGRESS](../../PROGRESS.md) and the [paired GPU measurements](../../bench/results/radiance-cascades.csv).
