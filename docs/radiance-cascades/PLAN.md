# Split RC plan

## Where we are (2026-11-27)

The first native solver passed its five original phases, but the [audit](divergence.md) found it was not the paper's algorithm: a dense 0.5 m grid with three levels, with twelve of sixteen parts differing from the paper for no recorded reason. Dennis's call (DECISIONS 2026-11-27): rebuild it the paper's way first, then adapt it to our system, then improve on it. Phase 1 is built: the rebuilt solver is in `split/`, and the dense one was removed in step 1.9. Its code, its pages and the polished scenes' reflections are in the repository's history, last at commit `c1ce9b7`.

Three phases. A phase is done when its checks pass on a real GPU and the reviewer has re-run them.

| Phase | Goal | Done when |
| --- | --- | --- |
| 1. The paper's structure (SRC.4) | Probes, cascades, directions, rays, merge and shading as the paper and Chandra have them. Memory and speed are recorded, not limited. | The native gallery looks like the Three.js arm at the same settings, and the analytic checks pass. |
| 2. Fit our system (SRC.5) | Run on the GI platform like DDGI and the radiance cache. Handle moving and added geometry. Work within browser and device limits. | It runs in the viewer on the shared test scenes, and each change from phase 1 has a reason and a measurement in DECISIONS. |
| 3. Better than the paper (SRC.6) | Experiments that improve quality or speed past the source. | Each experiment is kept or dropped on measured results. |

## Phase 1: the paper's structure

A new solver in `packages/ddgi-core/src/techniques/radiance-cascades/split/`, built in the steps below. The dense solver stayed selectable in the gallery until step 1.9 deleted it, so every step could be compared side by side.

Settings are the paper's (section 7) unless noted: 4 cascades, 32 directions at the first (8 × 4), ×4 directions and ×4 ray length per cascade, first ray length 1.6 × probe spacing. All are options, none hard-coded. The gallery runs the Three.js arm's values: 0.10 m probes out to 1.5 m, 10 levels of detail, decay 0.94.

| Step | Build | Check that fails if the step is faked |
| --- | --- | --- |
| 1.1 Layout and math | Storage layout for any cascade count. The equal-area direction mapping (Algorithm 2) and its bin index. Cell keys. Level of detail and blend weights of a position. Ray lengths. The R2 sequence. In TypeScript, unit-tested. The same functions in WGSL follow in step 1.2, where a GPU page checks them against these. The CPU versions of merge and irradiance come with steps 1.5 and 1.6. | Unit tests: decode(encode(d)) = d, every bin has equal solid angle, four child bins lie inside their parent, keys round-trip, ray ends are one probe spacing apart at every cascade. |
| 1.2 Sparse probes | One hash table per cascade, rebuilt each frame, pointing into a pool of probes that keep their slot while alive. Visible pixels insert first-cascade probes; each probe inserts its parent. Free list and lifetimes. | GPU page: every valid pixel finds its probe, a probe keeps its slot across frames, an unseen probe is freed, a full pool drops probes without corrupting others. |
| 1.3 Rays | Algorithm 3: count rays per probe, sum into parents, hand each probe a contiguous run of R2, jitter per frame, flip to the surface's side. Ray start scales with probe spacing. | GPU page: share of last-cascade directions filled in one frame. Swapping R2 for random directions must fail it. |
| 1.4 Deposit and history | Ray splitting into the pool, each ray added straight into its directions' float sums (compare-and-swap, no second buffer). Count-weighted sums with decay, held below 2 rays. Rays seen per probe. | GPU page: the dense solver's exact-split, miss and near-occluder cases (its page `rc-native-core`), per cascade. |
| 1.5 Merge | Eq. 7 with the 8 surrounding parents that exist, weighted by distance and rays seen. | GPU against the CPU version on a small fixed scene; a merge that reads one parent must fail. |
| 1.6 Shading | 6 × 6 octahedral irradiance map per probe. Pixels blend 8 probes and two levels of detail. | The dense solver's four analytic cases (its page `rc-native-core`) on the new solver. A tilted-normal case the six-axis cube gets wrong. |
| 1.7 Gallery | The new solver as the gallery's native arm. World positions at full precision (32-bit float or rebuilt from depth in the solver). | Gallery and door pages run. Still receiver view compared with the Three.js arm, second bounce off in both. |
| 1.8 Second bounce | Probes two levels coarser at last frame's hits. The transport returns the hit's normal and albedo so the solver can add the bounce. | Each pass against the CPU version. A closed box whose faces glow and reflect settles at the glow over one minus the albedo, and stays at the glow with the bounce off. A ceiling that glows over a reflecting floor gets back the light the method's 32 directions give. Gallery and door receivers against the Three.js arm, bounce off and on. (The first check named here, a CPU one-bounce integral of the door scene, was dropped: its number, 0.170, has no source we could find. DECISIONS 2026-11-27.) |
| 1.9 Close | Delete the dense solver, its pages, and the polished scenes that only it could light with reflections. Point the pages that compared it with the port at the rebuilt solver. Rewrite SPEC. `specular.ts` is not kept in the tree: phase 3 starts its reflections from the paper, and the old file is at commit `c1ce9b7`. | The reviewer re-runs every RC page on the Mac; Windows run listed in PROGRESS. |

**Built (2026-11-27):** steps 1.1 to 1.9: phase 1 is complete on the Mac, and waits for a Windows run and Dennis's word on the targets. Step 1.8's check is `rc-split-bounce`: every pass of the second bounce against the CPU version (`bounce-rule.ts`), probes at hits outliving their rays by ten frames, the screen's probes getting their slots before the hits' when the pool is short, a closed box whose faces glow and reflect half the light settling at 2.0003 times the glow (exact: 2), and a ceiling lit only by what a floor reflects matching the method's own sums within 5%; 40 broken versions of the bounce fail it. Step 1.9 removed the dense solver on Dennis's go-ahead (DECISIONS 2026-11-27); the pages that compared it with the port now run the rebuilt solver. Step 1.1's check is `split/split.test.ts`. Step 1.2's checks are the GPU pages `rc-split-math` (the WGSL math against the CPU functions) and `rc-split-probes` (the probe tables). Step 1.3's check is `rc-split-rays`: one frame fills 77% of a last-cascade probe's directions where random directions fill 61%. Step 1.4's check is `rc-split-deposit`: a stand-in transport gives every ray a known result, and what each direction of each probe stores is compared with the CPU's, with the dense solver's analytic cases stated for every cascade. Step 1.5's check is `rc-split-merge`: every value the merge stores is compared with the CPU version's, and on a dense floor a sky, an occluder and light that changes across the floor arrive as Eq. 6 and 7 say; a merge that reads one parent fails it. Step 1.6's check is `rc-split-shade`: every map texel and every pixel against the CPU version, the dense solver's four analytic cases at every pixel of a dense floor, and a sky brighter to one side on four tilted surfaces, which the solver gets within 4% where six axis values would miss by 11 to 14%. Over all normals the maps are up to 10% of such a sky's range off (NOTES). Step 1.7's checks are `rc-split-solver` (the whole solver with the real ray tracer: a glowing box, an open sky, a half-covered sky) and `rc-split-gallery` (the gallery and the door scene on both arms, second bounce off: brightness 0.99 of the Three.js arm's, frame-to-frame change 0.95 to 1.0 of its). Step 1.2 has every pixel ask for its probes, as the paper's Algorithm 1 does. The Three.js port asks from a coarser grid of points to save time; that is a speed option for phase 2.

**Phase 1 targets (proposed, Dennis to confirm):** at matched settings, still camera, the native arm's mean indirect brightness within 10% of the Three.js arm, and its frame-to-frame change no more than 1.5× the Three.js arm's. (A door-receiver target against a CPU integral of 0.170 was dropped: the number has no source we could find. DECISIONS 2026-11-27.) Sponza against Chandra, memory and GPU time are recorded, not gated.

## Phase 2: fit our system

Starts only after phase 1 closes. Each item is a change from the baseline, so each gets a before and after.

- **Join the GI platform.** Split RC becomes a `GITechnique`: the platform's scene, tracer, sky, sun, lights and textured hit shading replace the stand-alone transport. It then runs in the viewer on Sponza and Bistro and on the Cycles accuracy page, next to DDGI and the radiance cache.
- **Moving and added geometry.** Measure how long stale light lasts when a door closes or an object appears, then use the platform's change events to speed up the probes near a change.
- **Speed.** In the gallery the new solver's whole frame takes 2 to 3.5 times the Three.js arm's at 640 × 360 on the M5 Pro, one ray per 2 × 2 pixels: 4.3 to 4.8 ms against 1.8 to 2.4 ms on the moving rail with the second bounce on (`rc-backends`, step 1.9), and 9 to 10 ms against 3 to 5 ms on a busier machine in step 1.7. Time each pass first. Known candidates: every pixel asks for its probes where the port asks from a coarser grid; every thread of a probe looks its surrounding probes up again in the merge; every ray adds to its probes' ray counts with a retry loop.
- **Browser and device limits.** Storage buffers per stage, buffer sizes, 32-bit keys, memory on phones. Pack radiance into fewer bytes, coarsen levels of detail when the pool fills, and pick ray and probe budgets per device preset.
- **Upscaler.** Probe spacing in render or display pixels, G-buffer at render size, checked with `rc-reconstruction` and a moving-rail quality page (the dense solver's, `rc-polished-quality`, went with it).
- **Re-measure the three earlier "kept" choices** (rays per block, plain running average, forgetting unseen directions) on the new structure.

## Phase 3: better than the paper

Experiments, each behind a setting and kept only on measured results.

- From the paper's own future work (section 8.1): a fixed ray budget per probe; history that gives new probes more rays and reacts to lighting changes.
- A screen-space near field ("cascade −1", section 7.1) for detail smaller than a probe.
- Rough reflections by the paper's cone lookup (section 7.1), with the polished gallery scenes brought back to show them. The dense solver's attempt (`specular.ts`, the scenes and their pages) is at commit `c1ce9b7`, and its notes are in `research/radiance-cascades/reflections.md`.
- Less leaking: probes split by surface orientation (the port's `orientations`), or visibility-aware blending.
- A better irradiance map. For light that depends on direction, 32 directions and four texels of the 6 × 6 octahedral map are up to 10% of the light's range off (measured, NOTES): more texels, another layout, or the 32 directions read directly.
- The merge's floor on the total weight of the surrounding probes (the port's 1e-5): where probes' counts of rays seen have faded, the light from beyond fades with them instead of being divided through.
- Which level of detail a pixel's ray is drawn in where it blends two. Phase 1 uses the finer one that has a probe, which is Chandra's choice except exactly on a level's edge; the port uses the one with the larger blend weight.
- Split RC as a denoiser input for `@pmndrs/denoiser` (section 7.1).

## How the work flows

The lead writes each step's design and reviews it. An implementer builds one step at a time. The gpu-tester measures. The reviewer re-runs the checks and reads the diff before a step is marked done. No step is reported as working from a build alone.

## Running it

1. On a fresh checkout, run `pnpm install --frozen-lockfile` and `pnpm examples`, and open the [gallery](http://localhost:5203/11-radiance-cascades/). It starts on the rebuilt solver with 1.5× temporal upscaling. `?backend=three` selects the Three.js port. `bounce=off` turns the second bounce off in both. Both take `scene=gallery|door`, `resolve=native|taa|upscale`, `ratio=1.5|2|3`, `sharpness=0..1`, `outputSize=preview|full` and `stride=1|2` (one ray a pixel, or one per 2 × 2 pixels). For a fixed receiver use `camera=receiver&view=indirect`.
2. The automatic checks: `pnpm test:gpu --filter rc-split` (the solver's eight pages), `--filter rc-transport` (the ray tracer) and, after `PAGES_BASE=/gi/ pnpm examples:build`, `--filter rc-rail` and `--filter examples-site` (the built gallery). In PowerShell set `$env:PAGES_BASE='/gi/'` before building.
3. The manual comparisons with the port, on the built site: `rc-split-gallery` (still receiver, bounce off and on), `rc-backends` (the moving rail), `rc-door-response` (the shutter), `rc-reconstruction` (TAA and the upscaler). `rc-rail-budget` measures the port alone (one ray a pixel against one per 2 × 2); it reads the port's own timestamps and has not been converted. Set `VITE_RC_AB_SIZE=960x540` to repeat `rc-backends` at the capped preview size. `rc-chandra` compares with the authors' own output on Sponza and needs the Windows capture ([chandra.md](chandra.md)).
4. For a timing decision take at least three alternating warmed runs at matched ticks, under the shared GPU lock (`node tools/reference/bench-lock.ts run --what <name> -- node tools/gpu/run.ts --filter <page>`). Record median and p95 frame times, the ray budget and the bytes allocated.

## History: the dense prototype

The first native solver (a dense grid, three levels, cube-face directions, with a rough-reflection cache) passed five phases under the web acceptance criteria of 2026-11-19 before the audit. It was removed in step 1.9. Its code, pages, phase table and reproduction steps are in this file and the tree at commit `c1ce9b7`; its measurements are in [PROGRESS](../../PROGRESS.md), [`bench/results/radiance-cascades.csv`](../../bench/results/radiance-cascades.csv) and, for the Apple run, [issue #43](https://github.com/pmndrs/gi/issues/43). The reflection experiments are written up in [`research/radiance-cascades/reflections.md`](../../research/radiance-cascades/reflections.md).
