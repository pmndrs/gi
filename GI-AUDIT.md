# Live GI on the M5 Pro

December 17, 2026 · [pmndrs/gi 1f05d5dc](https://github.com/pmndrs/gi/commit/1f05d5dc21c6294c942d0856490b8575136ddf5a) · Apple M5 Pro, 20 GPU cores · Chrome 159 headless, WebGPU on Metal · three r187

**Keep DDGI for Shadow Tree. Try the lab's Split RC motion settings for scenes with moving emitters.** The standalone cache has a useful fast path for architecture, but its response to small emissive objects is still slow. The most expensive work is tracing rays through the scene. The largest visible tradeoff is how much old light survives a change.

[Reproduction and commands](tools/audit/README.md) · [Measurements](tools/audit/m5-pro.csv) · [Raw runs and captures](bench/results/incoming/audit/) · [Sponza](http://127.0.0.1:5196/audit/?method=motion&film&map&merged&h=1080) · [Classroom](http://127.0.0.1:5196/audit/?scene=classroom&method=motion&map&merged&h=1080) · [Light step](http://127.0.0.1:5196/audit/?scene=room&method=motion)

## Where the time goes

The [world-space budget](packages/core/src/platform/gi-platform.ts) limits DDGI probe updates. Both the [cache](packages/cache/src/radiance-cache-technique.ts) and [Split RC](packages/radiance-cascades/src/technique.ts) do their ray tracing later in the screen stage. Giving ThreeGI a 2 ms budget leaves both free to spend most of a frame. Each table reports measured frame cadence and the sum of timed GI passes separately. CPU and GPU overlap. GI time excludes raster, composition, copies, presentation and, except for rows explicitly marked, the GI-1 denoiser.

Ultra-light Sponza plus curtains, six bouncing emissive meshes, 1280×720 internal, same initial conditions, camera and sun. These are baseline runs without the shadow-map shortcut. DDGI uses 256 probe updates here. Memory is the GI platform's allocation estimate, excluding the host renderer.

| Method | fps | p95 frame ms | GI passes ms | GI MiB |
|---|---:|---:|---:|---:|
| Direct only | 60.0 | 17.3 | — | 0 |
| DDGI | 60.0 | 17.6 | 1.59 | 153 |
| Standalone cache | 58.1 | 17.9 | 12.94 | 315 |
| Standalone, grouped static meshes | 60.0 | 17.4 | 9.32 | 315 |
| GI-1.2 over DDGI | 60.0 | 17.6 | 10.34 | 1,352 |
| Budgeted cells over DDGI | 60.0 | 17.6 | 9.71 | 1,355 |
| Split RC, library defaults | 15.0 | 68.6 | 63.83 | 403 |
| Split RC, only ray stride changed to 4 | 60.0 | 17.3 | 6.82 | 347 |
| Split RC, low memory | 60.0 | 17.3 | 5.16 | 171 |

### Radiance cache

- [Automatic backend selection](packages/cache/src/settings.ts) uses SHaRC alone, or GI-1.2 with a world-space fallback. Recording only “cache” conceals large differences in memory and work. The stacked variants saved a few ms here at about **1 GiB** of additional GI allocations.
- At 720p the screen has 3,600 spawn tiles and up to 230,400 probe rays. One run spent 4.89 ms on the initial trace and 5.90 ms on two SHaRC bounces and lighting. The table resolve took 0.14 ms. SHaRC updates a quarter of the paths by default. Cutting its fraction to ⅛ and tracing just one bounce saved time (9.14 ms total), but at 360p the room got darker and switch-off still took 93 frames. This is a weak first choice for quality.
- The baseline rose from 4.96 ms at 360p to 12.94 ms at 720p and 27.38 ms at 1080p (29.5 fps). The lab's [extra timestamps](examples/audit/timed-cache.ts) found 0.91 ms of denoising at 720p and 1.72 ms at 1080p in separate runs. The existing panel misses these because denoiser 2.1.0 only times its own dispatch path.
- The new opt-in `createGI(device, { mergeStaticInstances: true })` exposes the existing BVH grouping path. Mark fixed architecture with `mesh.userData.giStatic = true` before the first update. Keep movers separate. Sponza went from 237 GPU mesh trees to 53. Probe tracing alone fell from 4.89 to 3.16 ms. In repeated runs the cache averaged 9.3–10.1 ms excluding denoising, with very close held mean irradiance (0.05743 vs 0.05740 in the paired run). Classroom showed no comparable speedup. Group rebuild cost, memory at load and Windows behavior still need testing under [#244](https://github.com/pmndrs/gi/issues/244). No automatic grouping or change to solver defaults.
- Grouping alone still yielded only 32.5 fps at 1080p. Even grouping, reusing the shadow map and trimming SHaRC work together reached only 40.2. A 720p internal target is a more practical starting point for 1080p presentation.

### Split radiance cascades

At 720p the default can issue **1,843,200 ray lanes** including the second bounce. The two fused trace/deposit passes alone took 30.57 and 29.67 ms. Stride 4 gives 115,200 lanes and the same passes cost about 2.25 ms each. The viewer already uses a coarser stride. Check the host setting before attributing the default cost to a particular renderer. At stride 4, merging alone changed little in the paired Sponza run (6.94 to 6.93 ms). Adding the sun shadow map brought it to 4.72 ms. Map sampling can soften or misplace shadow edges.

The low-memory layout responded quickly, but a Sponza run ended with **895 unassigned cells** in the first cascade. Even a fine 6.25 cm layout with 32,768 probes left 73 unassigned in another run. Missing cells are a risk for coverage and changing light. Their count alone cannot identify flickering pixels.

The [motion experiment](examples/audit/main.ts) uses 12.5 cm spacing and float16 storage from `SPLIT_RC_LOW_MEMORY`, 16,384 base probes, stride 3 through 720p and 4 at 1080p, and `changeKeptRays: 0.25`. This gives old samples in a changed direction little weight against new evidence while keeping the normal decay on quiet surfaces. It trades some contact detail for coverage. The following lab runs used grouping and the sun map, with AgX for the Sponza preview. No missing cells were reported in any final sample here.

| Live scene | Internal size | fps | p95 frame ms | GI passes ms | Held frame delta |
|---|---|---:|---:|---:|---:|
| Sponza, balls | 1280×720 | 60.0 | 17.1 | 5.11 | 0.306% |
| Sponza, balls and moving camera, 300 frames | 1280×720 | 60.0 | 17.1 | 5.52 | 0.306% |
| Sponza, balls | 1920×1080 | 60.0 | 16.8 | 6.42 | 0.275% |
| Classroom, moving lamp | 1280×720 | 60.0 | 17.2 | 5.85 | 0.222% |
| Classroom, moving lamp | 1920×1080 | 60.0 | 17.5 | 8.28 | 0.194% |

Frame delta compares sampled pixels of linear irradiance over 60 frames after 120 stationary frames, normalized by the mean. The grouped cache measured 0.276% in Sponza and 0.149% in Classroom at 720p. The motion preset looks competitive in this metric, but **zero visible flicker is unproven**. Final samples can miss earlier overflow. The average can hide local flashes and trails, and the stationary test excludes motion. Default Split RC in Classroom ran at 33.7 fps at 720p, while the standalone cache reached 60 there. Content matters.

## Light response and accuracy

The emitter steps from zero to 10 and back in a closed diffuse room. The receiver patch excludes the emitter. Rise and fall count frames to sustain 90% and 10% of each run's 30-frame plateau for five frames. The [CPU reference](tools/audit/room-reference.mjs) estimates **1.586** mean irradiance with a 0.00091 sampling standard error for an idealized diffuse model. Material, geometry and sampling differences are larger than that statistical error. These are 720p results, with an additional 1080p confirmation.

| Settings | Rise | Fall | Plateau | Light left after 30 off frames |
|---|---:|---:|---:|---:|
| Cache default | 55 | 86 | 1.314 | 25.8% |
| Cache, SHaRC history 6 | 42 | 43 | 1.449 | 18.5% |
| Cache, history 6, probe cap 3, clamp width 1 | 31 | 26 | 1.473 | 6.3% |
| Cache, history 2, cap 1, width 0.8 | 22 | 18 | 1.446 | 0.7% |
| Split RC, stride 4 | 16 | 33 | 1.509 | 10.5% |
| Split RC, low memory, changed history cleared | 4 | 8 | 1.571 | 6.0% |
| Split RC, motion | 5 | 9 | 1.578 | 6.2% |
| Split RC, motion at 1080p | 9 | 9 | 1.581 | 6.2% |

At 60 fps, 86 frames is 1.43 seconds and 9 frames is 150 ms. SHaRC's 32-frame history, probe accumulation and denoiser history compound. Shortening SHaRC alone cut the measured fall time in half. Shortening all three globally raised settled Sponza frame delta from 0.276% to 0.846% in the 6/3/1 trial. Keep the long history where nothing changed. The room plateau is measured after two seconds of illumination at 60 fps. It mixes remaining lag with steady-state bias.

## Shadow Tree

[The game](https://github.com/DennisSmolek/shadow-tree/blob/c46e1fd11508ce9103dfc0166d54448bbde0c04b/src/main.tsx) pins an older GI checkout and ships DDGI. I found no committed cache implementation or recorded rejection benchmark there. I rebuilt it with the same current GI revision for every method and a [local test patch](tools/audit/shadow-tree.patch). The patch preserves the world, lighting, GTAO, bloom and temporal reconstruction. It bypasses the menu, uses a fixed time step, and either holds the entrance or moves the first puzzle's lantern. DDGI retains its 1.35 intensity, 11×6×24 m box and 9×5×18 grid with a 96-probe budget. The screen methods share the scene pass with more outputs and use the same requested intensity. Their motion settings use stride 3 here. No sun map shortcut was enabled in this game.

Quality reconstruction renders 1280×720 for a 1920×1080 display, and 1706×960 for 2560×1440. The display cap can hide the difference in work. Each cell below gives fps and timed GI milliseconds. Each run has 180 measured frames. The game's cache figures omit the GI-1 denoiser.

| Shot and output | DDGI | Standalone cache | Cache, grouped | Split motion, grouped |
|---|---:|---:|---:|---:|
| Entrance, 1080p | 60 / 0.92 | 60 / 10.05 | 60 / 7.20 | 60 / 6.15 |
| Puzzle, 1080p | 60 / 1.41 | 60 / 9.62 | 60 / 7.30 | 60 / 10.93 |
| Entrance, 1440p | 60 / 1.12 | — | 54 / 12.16 | 60 / 8.28 |
| Puzzle, 1440p | 60 / 0.85 | 33.3 / 20.56 | 50.9 / 12.03 | 51.7 / 13.99 |
| Puzzle, 1440p Performance | — | — | 60 / 6.99 | 54.4 / 10.72 |

Switching the upscaler from Quality to Performance at 1440p drops the source to 1280×720. The grouped cache reached 60 fps with a 17.5 ms p95 and no intervals over 20 ms. Split motion had a 26.3 ms p95 and 32 intervals over 20 ms. Reducing source detail can affect edges and temporal stability. These runs establish a timing option, with image quality still to verify.

At 1080p, DDGI used about 73 MiB, the standalone cache 300 MiB and Split motion 208 MiB. DDGI's last measured puzzle frame traced 11,136 rays. The cache allowed up to 230,400 initial rays before its update paths. The building was already marked static by Shadow Tree. The opt-in flag reduced the game's GPU mesh trees from 761 to 598. This explains why a 60 fps opening shot says little about headroom on a high-DPI display or a different view. The game caps DPR at 1.5. Its G shortcut hides GI while the probes keep running, so the direct control used a separate reload.

## How to use the comparison

The [TypeGPU Kit Classroom source](https://docs.swmansion.com/typegpu-kit/source/classroom/) stores indirect daylight and lamp lighting in Cycles lightmaps and computes direct sun and shadows live. Its temporal filtering, bloom, grading and atmospheric effects also contribute to the look. It is a useful art reference. No timing comparison against it was made. A pmndrs equivalent could combine baked static lighting with a separate dynamic light term, with tests that detect double counting. That would be a distinct workload from the fully live cases here.

## Next changes and acceptance tests

1. **Make the cost visible.** Report render size, resolved backend, ray limits, current probe occupancy and missing cells next to frame p95. Label the DDGI budget as world-space only. Add shared-encoder timing support to the denoiser so the lab's optional timestamp adapter can go away.
2. **Control work where it starts.** Offer a screen-ray budget alongside the world budget. Let Split RC choose stride from internal resolution and an explicit lane limit, with hysteresis on changes. Keep the motion variant experimental until cuts, foliage and moving occluders are covered. Allocate probe capacity from observed occupancy, including the largest view in a camera path. See [#154](https://github.com/pmndrs/gi/issues/154).
3. **Shorten history selectively.** Track which changed emitters contribute to which receiver cells. Test shortening just those SHaRC histories and reusing stable directions elsewhere. Compare against the 6/3/1 trial on the step and quiet scenes. Retain response curves in both directions. A global reset on every moving object risks increasing shimmer.
4. **Gate quality as well as speed.** Suggested starting gates for this machine are roughly 60 fps with p95 under 18 ms, no frames over 20 ms on a 300-frame replay, rise and fall within 10 frames at 60 Hz, plateau within 5% of the room reference and under 0.35% normalized mean change after settling. These are proposed screens. Add per-tile outliers, motion-compensated differences, path-traced matched views and human checks on moving footage before signing off on flicker or leaks. Repeat in alternating order on the RTX laptop, Intel integrated GPU and a phone before changing library defaults.

## Scope and provenance

All rendering here ran on a single Mac under the GI benchmark lock, with no other audit GPU work scheduled concurrently. There is no NVIDIA clock verdict on Metal. Background activity, warm shader caches and thermals can vary. These exploratory runs do not establish confidence intervals. Initial runs sampled the latest available GPU timestamps, which can include a few warm-up frames. The final profiled runs filter by frame number. Callback intervals include pacing and are not a physical display capture. The lab uses the repository lockfile, @pmndrs/bvh 0.1.3, denoiser 2.1.0 and @pmndrs/sponza 0.2.0. Shadow Tree retains @pmndrs/upscaler 0.6.1. The Classroom GLB was read from the existing pathtracer export, SHA-256 `80b2f7b74d5b2c6c6e93bc8388af988d9ac8eef5ea2a17d15ffae54a4d716add`. No existing worktree was updated.
