# A production target for pmndrs lighting

Proposal for discussion · December 17, 2026 · Baseline [d1975e8f](REALTIME.md) · [51 measurements](tools/audit/realtime-m5.csv)

**A developer can bring an ordinary Three.js scene, give lighting a frame budget, and get believable moving light without writing a renderer.** They can tell what it costs, see when it cuts corners, and take control of any individual stage. The same pieces should serve a WebGPU engine, a React Three Fiber game and a path-traced editor.

Start with one public demonstration. Walk from a sunny Sponza courtyard into shade, throw an emissive object past the curtains, turn away from it, close a door on its light, then turn back. Freeze time and compare the last view to a converged path trace with the same materials and exposure. Replace Sponza with an unfamiliar scene without touching the shaders. That second scene is the test of the framework.

## Where we are today

The [original audit](GI-AUDIT.md) and [real-time results](REALTIME.md) cover the first WebGPU tests on the M5 Pro. The following numbers are observations from the 1080p lab. Both real-time presets are opt-in. Neither sustained 60 fps across all runs.

| Measured result | Real-time cache | Real-time Split RC |
| --- | ---: | ---: |
| Sponza, fixed camera, full run / repeat | 30.3 / 59.2 fps | 37.7 / 60.0 fps |
| Sponza, moving camera, full run / repeat | 35.9 / 42.0 fps | 48.8 / 60.0 fps |
| Classroom, full run / repeat | 43.7 / 60.0 fps | 60.0 / 60.0 fps |
| Lamp rise / fall | 10 / 9 frames | 6 / 9 frames |
| Moving lamp delay | 9.64 frames | 3.10 frames |

The reported boiling on Sponza's curtains after throwing another glowing ball remains unresolved. The previous quality replay started with six balls and sampled after a hold. It missed the interaction of adding a new emitter to a settled scene. Shortening history around moving emitters may expose noise. The throw test below separates that hypothesis from slow updates and other causes.

## Three milestones

These are proposed engineering budgets. Keep the [existing spec](SPEC.md#how-well-judge-it) and its hardware-specific release criteria. Report each rung separately.

| | First credible live preset | Production target | Research goal |
| --- | --- | --- | --- |
| Whole application | Native 1080p60 on M5 Pro across all replay views | Repeat on RTX 3060 laptop, add a labeled 720p30 integrated GPU tier | Native 1440p60 or 1080p120 on a named high-end device |
| Incremental GPU cost of diffuse GI | ≤10 ms median, ≤12 ms p95 | ≤6 ms median, ≤8 ms p95 | ≤3 ms median at 1440p, the original spec's ambition |
| Moving lamp phase lag at 60 Hz | ≤6 frames (100 ms) | ≤3 frames (50 ms) | ≤1 frame for the first bounce |
| Step to 90% on and 10% off | ≤10 frames each | ≤6 each | ≤3 each |
| Sponza GI allocations | ≤360 MiB | ≤256 MiB | ≤128 MiB, test streamed worlds |
| Integration | One example switches techniques with the same host inputs | One supported Three.js setup and R3F example, diagnostics included | Share scene, tracing and temporal inputs across GI, reflections and progressive rendering |

For the first rung, use the [lab's pacing test](tools/audit/regression.mjs) on a 60 Hz host. Every 300-frame view must average at least 59 fps, with p95 ≤18 ms and no interval above 20 ms. Publish three independent runs, including failures. Follow with a ten-minute mixed replay before changing defaults. Measure longer-run misses separately. At 120 Hz recalibrate pacing against the 8.33 ms interval. Include a direct-only control. When the host alone misses, show that fact and keep the result inconclusive.

Measure incremental GPU time under load, paired with direct-only rendering. Include scene updates, additional render targets, tracing, cache maintenance, filtering and composite. Keep per-pass sums for diagnosis. Record CPU sync, shader compilation, cold time to first light, peak bytes, internal and display resolution separately. The old 51 runs measure subsets of this cost. They cannot certify these budgets. At 60 Hz a 6 ms GI budget leaves about 10.7 ms for the rest of a serial GPU frame.

**Image quality applies at every rung.** Keep the spec's ≤1% leak test, ±10% mean indirect error and FLIP ≤0.15 on its matched references. Preserve the [cache's 0.21% still-camera requirement](docs/decisions/2026-12-06-issue-109-radiance-cache-flicker-bar.md) on its original fixture. The audit's 0.35% sparse irradiance screen is a different measurement. Keep room plateau within 5% of the reference and residual light below 7.5% after 30 frames. Review motion clips at normal speed and stepped. A visible boiling patch, ghost, leak or brightness pop fails review even if the average passes. An emitter that disappears from the solution also fails.

## What each project should own

| Project | First deliverable | Evidence that it worked |
| --- | --- | --- |
| GI core and Three.js | One setup for all three methods. Accept a target cost and memory ceiling. Expose the effective method, actual resolution, tracing load, capacity misses and reasons for any downgrade. | A fresh app gets bounce light in ≤15 GI-specific lines after renderer setup. An unsupported device gets an actionable explanation. Manual settings still work. |
| BVH and scene adapters | Count scene copies, builds, refits, uploads and rays by class. Share immutable geometry and compatible traversal buffers where profiling finds duplication. | A static room plus one moving object requires no static tree rebuild. Adding reflections to GI shows exactly what gets reused and what still costs extra. |
| Radiance cache | Lead candidate for fine local detail and unconstrained cameras. Prioritize fresh samples where an emitter's contribution changed. Preserve history on unaffected directions. | Meet the throw, door, room and rail checks together at fixed work. Beat the current preset on response without increasing visible noise. |
| Split RC | Independent contender for dynamic lighting. Preserve fast response while improving fine occlusion, coverage and transitions between levels. | Match the reference on thin walls and furnishings, track moving lights, and show zero missing cells through the complete camera path. |
| DDGI | Stable comparison and explicitly selected low-cost option for bounded spaces. Keep its saved probe data useful. | Report the price and benefit of each more expensive solver against it. Never silently count a fallback run as a cache or RC win. |
| Denoiser and upscaler | Agree on motion units, depth, normals, jitter, exposure, camera cuts, history validity and changing light. Expose timings on a shared encoder. | A fast pan, resize and light switch survive with each stage independently enabled and combined. Measure lag after the final image. Label reconstructed output separately. |
| Pathtracer and reflections | Reuse the reference harness for matched cameras and materials. Separate diffuse indirect, emission, direct and specular outputs. | Pause a replay and compare a selected surface to a converged reference. Detect light counted twice or lost at the diffuse/specular boundary. |
| Examples and tooling | Ship a small inspector, replay export and integration tests against published packages and linked siblings. | One bug report captures settings, revisions, adapter, camera, light events and timings. A clean checkout can replay it without the original app's private assets using a reduced fixture. |

## What using the suite could feel like

The proposed React Three Fiber interface below illustrates the goal. It is not a published API. In this example the developer assigns six GPU milliseconds to the enabled lighting effects combined. The milestone table above measures diffuse GI separately.

```tsx
<Lighting budget={6} quality="high" dynamic reflections />
```

The inspector should explain how the renderer divides that budget, what it had to reduce, and how to override those choices. Each library should remain usable independently.

## Shared rendering laboratory

Use the rendering project for shared fixtures, assets and repeatable scene descriptions. Keep technique-specific measurements in the owning packages. Carry the same scene, camera, lighting and exposure through every comparison.

| Fixture | What it should reveal |
| --- | --- |
| Ultra-light Sponza with a new ball thrown after settling | Curtain noise, history rejection and localized lighting response |
| Blender Classroom | Interior daylight, contact detail and indirect brightness |
| Two rooms with a closing door | Leaks, occlusion and stale light |
| Dark room with a swinging lantern | Tracking delay, energy loss and trails |
| Forest with animated foliage | Alpha-tested geometry, moving shadows and BVH updates |
| Animated character indoors | Skinned geometry and moving occlusion |
| Large outdoor environment | Streaming, memory limits and continuity across regions |
| Unfamiliar user-provided GLB | Setup friction and dependence on scene-specific tuning |

A developer should be able to pause on a problem surface, switch techniques, inspect cache age and invalidated regions, view a temporal error heatmap, and compare the result to a path-traced reference. Save the camera and event sequence alongside frame timings and memory so a future build can replay the same failure.

## Project priorities

- [ ] Build the shared diagnostics, starting with the curtain reproduction and matched reference images.
- [ ] Establish the cost of equivalent work on native Metal and WebGPU. Separate traversal, shading, cache updates and filtering.
- [ ] Push both live solvers toward the 6 ms production goal, subject to the quality criteria above.
- [ ] Measure duplicated work across the libraries and share the expensive parts where the measurements justify it.
- [ ] Publish one integrated showcase and repeat the exercise on an unfamiliar scene without custom shaders.

## Rendering lab progress

The [phased task board](tools/audit/PHASES.md) tracks dependencies, work that can run in parallel, and evidence required to finish each task. The [first curtain study](tools/audit/CURTAINS.md) reproduces the seventh throw, distinguishes two reset mechanisms and measures an experimental mitigation. The moving-light tradeoff is still open.

## First build sequence

1. **Make motion failures reproducible.** Extend the existing [lab](tools/audit/README.md) with a timed seventh ball after the original six settle. Log exact transforms. Replay no throw, dark throw, lit throw and stationary light switch. Use identical camera, exposure, physics steps and material settings. Include the ordinary interactive tone mapping. Measure left and right curtain folds, a distant static surface and the nearby floor separately. Mask out the emitter and disocclusions. Capture raw irradiance, denoised irradiance and displayed color. Keep readback out of timing runs.
2. **Separate instability from lag.** Compare local luminance and color reversals at one- and four-frame spacing to the same surface before the throw. Check against a reference sequence for legitimate changes. Inspect history rejection, sample age and receiver masks. First goal is to halve excess reversals over the quiet control in the worst affected patch while preserving nearby brightness within 5% of the matched reference and meeting the response limits. Require a visible improvement on the clip. Calibrate absolute limits from repeated captures before making this a release test.
3. **Find the attainable performance range.** Sweep four caps around 65k, 84k, 131k and 200k primary rays or lanes. Record actual traced paths, secondary work and shading. Repeat in alternating order, with the same screen and output resolution. Plot cost against accuracy, lag and local instability. Keep all settings that improve one outcome without worsening another. Compare the solvers at equal measured cost as well as equal image quality.
4. **Buy back headroom.** First test receiver-specific updates versus broad resets at the same work budget. Then test reprojection bandwidth, filter resolution and selective evaluation separately. Keep the change only if it improves the measured tradeoff. Add an adaptive controller after finding useful fixed settings. Use smoothing, separate increase/decrease thresholds and no per-frame CPU readback. Check that the controller itself causes no pumping.
5. **Prove portability.** Add the door and thin wall, an off-screen light, a moving skinned occluder, foliage, a camera cut and an unfamiliar application. Include a cold start, tab resume, repeated scene disposal and a device recovery test. Repeat on Apple, discrete and integrated hardware. Adapt quality per device only with a visible explanation.

## Bigger bets

- **One lighting model from live to reference.** During interaction render live. While paused progressively refine using the pathtracer. Resume instantly without carrying invalid samples forward. Test exposure, energy conservation and continuity at both transitions.
- **Different representations by distance.** Compare short triangle rays plus a coarse voxel or cascade far field to pure cache and pure Split RC. Charge voxelization, updates, memory and leakage. Advance only for a repeatable ≥25% reduction in total GI cost at matched quality on two scenes, or a clear quality improvement at equal cost. Keep the fully live path as the control.
- **Near-native efficiency.** Replay the same scene on the Mac with the native solvers. First compare matched software traversal where available, then native hardware RT. Match ray counts, material work, bounces, denoising and resolution. Aim within 1.5× of matched native software GPU time. Report hardware RT as a separate comparison. Leave parity unclaimed when work cannot be matched.
- **Optional static starting data.** Test precomputed visibility or warm-started probes only after the live baseline works. A changed room must converge to the same result as the live solve without double counting. Ship it only if it improves startup or steady cost enough to pay for downloads and invalidation.

## How to triage the backlog

Prioritize a failure visible in a normal application, then a missing measurement that blocks several projects, then a change that improves multiple backends. Give every optimization a scene, a failing number or clip, an equal-cost baseline and a reason to abandon it. Keep one experimental technique active at a time alongside production work. Promote a new default only after the whole application passes on more than one GPU family.
