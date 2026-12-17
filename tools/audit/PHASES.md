# Rendering lab task board

[Suite roadmap](../../GI-ROADMAP.md) · [Run the lab](README.md) · [Baseline](../../REALTIME.md) · [Reference tools](../reference/README.md)

**First decision.** When a new ball lights the curtains, which stage introduces the visible fluctuations? Preserve a replay that can answer the same question for another scene or another solver. The roadmap sets product goals. This board lists the evidence needed to make each decision.

## Current status

The [Sponza investigation](CURTAINS.md) identified three sources of the curtain artifact. The [directional motion experiment](RECEIVERS.md) reduces it at a fixed ray budget and measures the remaining lighting delay. The [Classroom replay](CLASSROOM.md) works with the cache and Split RC. The inspector now has per-pixel change and reversal maps for displayed crops. The [CPU references](REFERENCES.md) cover the moving room and direct visibility in Sponza. A complete multibounce Sponza reference remains open.

The [second study](ADAPTIVE.md) adds a two-bounce CPU estimate, per-surface visibility, sample-count and exclusion maps, adaptive GI-1 history, and fixed-budget motion guiding. The moving lamp now meets the three-frame target on one M5 Pro. The newly spawned emitter still takes too long to illuminate distant cloth.

**Next parallel assignments**

- **D · Reference** — Compare the CPU samples against a converged path-traced snapshot. Check texture LOD, alpha, normal maps and wall geometry for the exact receiver points. Do this before attributing every difference to GI.
- **C and G · Diagnostics** — Record fresh direct emitter hits with age and material ID at the same coordinates as the CPU points. Split the cloth from the surrounding architecture. Keep GPU timestamps out of readback frames.
- **F · Replay** — Version asset hashes, revisions, solver settings and timing sections. Verify that a changed material or camera invalidates a fixture.
- **I · Solver** — Test using confirmed emitter hits at newly visible receivers beyond the 1 m margin. Preserve history on the blocked cloth point and check light removal. A global residual test caused excessive noise.
- **J and K · GPU operator** — Repeat timing in both orders on another adapter. Track floor reversals and device pacing separately. Continue [native calibration](NATIVE.md).

## Phase 1 — Reproduce and isolate

| Task | Owner | Depends on | Evidence to collect |
| --- | --- | --- | --- |
| A. Reproduce the throw | Replay lead | Existing Sponza lab | Let six balls settle. Record a seventh throw at a fixed step with a fixed camera. Replay quiet, dark throw, glowing throw and stationary switch. Confirm matching transforms for the two throws. Include the interactive exposure. |
| B. Locate the first unstable stage | Capture engineer | A's timeline | Save aligned frames before, during and after the event. Compare raw irradiance, filtered irradiance and displayed color. Record unavailable stages explicitly. Keep readbacks out of timing runs. |
| C. Quantify visible noise | Metrics engineer | Synthetic frames first, then B | Track both curtain folds, nearby floor and a distant surface. Exclude ball pixels and newly revealed surfaces. Report valid sample counts, local brightness and color reversals at one and four frames. Test flashes, gradual changes, masks and dark patches. |
| D. Check the intended lighting | Reference engineer | A's camera and transforms | Use matched path-traced snapshots before the throw, near peak illumination and after passage. Verify light units, materials, camera and direct versus indirect contributions. Compare in linear space. |
| E. Test a causal explanation | Solver engineer | A–C | Toggle one candidate at a time. Record the predicted effect and a result that would disprove it. Repeat each comparison in reverse order. Use D to check retained light. |

**Read the controls before editing shaders.** If the dark throw also produces the artifact, inspect geometry changes, occlusion and invalidation. If only the glowing throw changes raw irradiance, inspect emitter hits, probe age and world-cache updates. If the filtered image introduces the instability, inspect reprojection and history rejection. If only displayed color changes, test direct lighting, shadows, decals and composition. Check several patches since multiple causes can coexist.

**Exit.** Save a clip at normal speed, a frame-by-frame comparison, the run settings and the first stage with repeatable excess noise. If the scripted throw misses the defect, capture the user's camera and aim before tuning. Keep a hypothesis open if only a correlation is available.

## Phase 2 — Make the diagnosis reusable

- [ ] **F. Replay format** — The replay lead owns a versioned record of asset hashes, revisions, GPU, browser, effective settings, frame IDs, camera, events, transforms, resolutions and stage units. Round-trip one run and reject mismatched frames or fixtures.
- [ ] **G. Inspector** — The UI engineer consumes a saved capture from B and F. Scrub linked views, select a patch, overlay the history reset mask and plot light against event time. Test with synthetic data while the GPU is busy.
- [x] **H. Second consumer** — An adapter engineer reuses F and G on the Classroom lamp with Split RC and the cache. Keep scene coordinates and solver-specific inputs outside the metrics. A missing filter pass must remain visibly unavailable.

**Exit.** A clean checkout reproduces one reported defect from the saved record and local assets. Both scenes work in the same inspector. Move shared code to the rendering project only after the second consumer establishes what is common.

## Phase 3 — Fix, measure and compare

- [ ] **I. Candidate fix** — After E, change the implicated stage at fixed work. Aim to halve excess reversals over the quiet control in the original worst patch. Verify the other patches, retain nearby brightness within 5% of D and review the motion clip. If the baseline is indistinguishable from quiet, report the test as inconclusive.
- [ ] **J. Independent verification** — Run [existing regression checks](regression.mjs) and the new replay. Report step response, swing lag, still noise, leaks, memory and frame pacing separately. Compare with the [roadmap targets](../../GI-ROADMAP.md#three-milestones). A slower or dimmer solution can hide flicker.
- [ ] **K. Performance limits** — At equal measured cost compare both solvers across ray budgets. Separate traversal, shading, history and filtering. Compare native and WebGPU with matched inputs and label hardware RT separately. Preserve slow runs.

## Phase 4 — Expand coverage

- [ ] **L. Portability** — Add a closing door, moving camera, skinned occluder, foliage and unfamiliar GLB. Exercise the denoiser, upscaler and reflections independently and together. Repeat on Apple, discrete and integrated GPUs before proposing new defaults.

## Parallel work and handoff

Start with one lead on A and B, one subagent on C with synthetic fixtures and one on D for reference setup. A separate researcher can inspect cache and denoiser changes and propose falsifiable tests for E. After A, the lead can publish the replay fields for F. After F, G and H can proceed independently. Native workload matching for K can start as a desk study at any time.

Use one GPU operator per machine. Queue browser, reference and native runs under the same schedule. The [benchmark lock](../reference/bench-lock.ts) only coordinates participating tools. Keep shader edits separate from baseline captures. Each owner hands back a revision, reproducer, evidence, uncertainty and next decision. Close a task only when its evidence is linked.
