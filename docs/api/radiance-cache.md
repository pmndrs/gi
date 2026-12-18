---
title: The radiance cache
description: "The second technique, `@pmndrs/gi/radiance-cache`: screen probes over a world cache, with three.js or without, its settings and its limits."
nav: 3
sourcecode: packages/cache/src
---

# The radiance cache

The radiance cache is the second GI technique, next to DDGI. Instead of a grid of probes in a box you place, it lights what the camera sees:

- **Screen probes.** Each frame, one probe per 16 × 16 pixel tile is placed on a visible surface. Each probe shoots 64 rays, keeps its light from frame to frame and follows the camera.
- **A world cache.** The probes' rays end in a hash grid of light at their hits. Cells get bigger with distance from the camera. A second layer of cells carries the next bounce.
- **A denoiser.** The irradiance for each pixel goes through AMD's GI-1.0 denoiser before it is shown.

It gives indirect diffuse light only. three.js still draws direct light, emission and reflections.

There is no volume to place. In exchange it needs three things:

- your scene pass's depth, normals and motion, every frame;
- GPU memory: about 0.2 GiB on its own at 1280 × 720, or about 1.1 GiB with a DDGI volume stacked under it (which switches its world cache to the large GI-1.2 hash grid);
- a device with more than WebGPU's default limits.

It follows AMD's GI-1.0, in the form of GI-1.2 that [Capsaicin](https://github.com/GPUOpen-LibrariesAndSDKs/Capsaicin) v1.3 ships (MIT licence). It isn't a copy. Capsaicin has a few errors, and they are fixed here:

- The SH projection's weight and the backup for empty probe cells. Together they make Capsaicin read a constant sky 1.30 times too bright on the first frame and 0.87 times at steady state.
- The second bounce's 1 / (1 − p) weight, and its misses, which counted no sample.
- Bypass paths that added light to the wrong probe ray.

Many settings below exist to switch one of those changes back to Capsaicin's behaviour, so you can compare the two. The settings tables say which ones.

The code is in [`packages/cache/src/`](../../packages/cache/src/). [Every export](#every-export-of-pmndrsgiradiance-cache) is listed at the end. [The guide](../guides/ddgi-or-radiance-cache.md) says which of the two techniques to use and how they stack. The working example is [`examples/cache/c1-no-volume`](../../examples/cache/c1-no-volume/).

## Getting started

The cache runs on a platform you make yourself (`createGI` from `/core`). three.js reaches it through `/three`, with the same pieces as for DDGI:

- `ThreeGI` mirrors the scene;
- `screenInputs` hands the scene pass's depth, normals and motion to the cache;
- `ddgi()` adds the result once per pixel.

```ts
import * as THREE from 'three/webgpu';
import { mrt, normalView, output, packNormalToRGB, pass } from 'three/tsl';
import { createGI } from '@pmndrs/gi/core';
import { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';
import { createGIRenderer, ddgi, giAlbedo, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT, screenInputs, ThreeGI } from '@pmndrs/gi/three';

// A device with the platform's limits; no multisampling (the screen inputs need a single-sampled pass).
const { renderer, device } = await createGIRenderer({ renderer: { antialias: false } });

const gi = createGI(device);
const cache = gi.addTechnique(new RadianceCacheTechnique());
gi.setOutput(cache);
const preparing = gi.prepare();
const threeGI = new ThreeGI(gi, scene, { preparing }); // copies the scene in while the kernels compile
await preparing;

const pipeline = new THREE.RenderPipeline(renderer);
const scenePass = pass(scene, camera);
const screen = screenInputs(scenePass, threeGI);
scenePass.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView), ...screen.outputs }));
pipeline.outputNode = screen.encodeBefore(ddgi(scenePass, threeGI));

renderer.setAnimationLoop(() => {
    threeGI.update(camera); // the frame's GI work
    pipeline.render(); // the scene pass, then the cache's screen stage, then the composite
});
```

What each step does:

- **`createGIRenderer`** makes three's renderer on a device with the adapter's full limits. three's own device (`new WebGPURenderer()`) allows 8 storage buffers per shader stage and a 128 MiB storage binding. The cache needs 10 and about 1 GiB, so it can't run there (see "What it needs from the device").
- **`ThreeGI`** mirrors the scene into the platform, as for DDGI ([three.md, "`ThreeGI`"](three.md#threegi)). The cache ignores the frame budget: all of its work runs every frame.
- **`screenInputs`** adds the outputs the cache reads to your MRT pass: a world-space normal and three's `velocity`. Depth is the pass's own. `screen.encodeBefore(node)` runs the cache's screen stage once a frame, after the pass draws and before `node` reads the result ([three.md, "Screen inputs"](three.md#screen-inputs-screeninputsscenepass-threegi-options)).
- **`ddgi()`** is the composite. Despite its name it isn't DDGI-only: it adds `giAlbedo × E / π` from whichever technique is the platform's output. With the cache, E is read by screen position from the denoised irradiance.
- **`threeGI.update(camera)`** runs before the pipeline each frame. Alternatively, set `updateOnRender` on the `ThreeGI`.

Things to know:

- **Full resolution only, for now.** The cache hasn't been run under `@pmndrs/upscaler` yet. The screen stage and the composite would need the upscaler's jitter (`ThreeGI`'s `jitter` option) and its reduced pass.
- **Surfaces the composite doesn't take** (transparent ones, and Physical materials with clearcoat, sheen and the like; [three.md, "`ddgi()`"](three.md#ddgiscenepass-volume-options-and-gialbedo)) get GI from the GI light that `ThreeGI` adds. That light reads the cache's image at the fragment's screen position, so a transparent surface gets the GI of the opaque surface behind it.
- **Let the screen stage run before the pass first draws.** It sets the pass's MRT blend modes on its first run, and a pass drawn earlier keeps pipelines without them (three.md, "Screen inputs").

### Stacking DDGI under the cache

By default the world cache traces one bounce beyond the probes' hits (GI-1.2's second bounce). If you stack a DDGI volume under the cache, each of those hits reads DDGI's irradiance instead of tracing a ray. That gives you every later bounce and the light of emissive surfaces, and it costs the world cache about half its work.

This is the `secondBounce: 'auto'` setting, the default. It uses DDGI when one is stacked and GI-1.2's own rays when not. Against Cycles, the closed test rooms go from 22–56% too dark to within −1.3% and +5.2% ([the guide](../guides/ddgi-or-radiance-cache.md) has the numbers).

```ts
import { createGI } from '@pmndrs/gi/core';
import { DDGITechnique } from '@pmndrs/gi/ddgi';
import { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';
import { ThreeGI } from '@pmndrs/gi/three';

const gi = createGI(device);
const cache = gi.addTechnique(new RadianceCacheTechnique());
gi.setOutput(cache);
const under = gi.addTechnique(new DDGITechnique({ volume: { center: [0, 2.5, 0], size: [6, 5, 6], spacing: 1 } }));
gi.setFallback(cache, under); // before prepare: the cache builds its DDGI lookup then
const preparing = gi.prepare();
const threeGI = new ThreeGI(gi, scene, { preparing, budget: { units: 256 } }); // DDGI's probes a frame
await preparing;

// DDGI's own warm-up first, so the cache's later bounces don't start from a black field.
while (under.warmingUp) {
    threeGI.update(camera, 0);
    await device.queue.onSubmittedWorkDone();
}
```

Then build the pipeline as above.

- **Call `setFallback` before `prepare`.** The cache compiles its DDGI lookup at `prepare`. A fallback set later is picked up too, but the cache traces rays until the lookup is built.
- **The budget is DDGI's.** A `units` budget gives DDGI that many probe updates a frame, and the cache ignores it. A millisecond budget (`gpuMs`) is split evenly between the two techniques, so half of it goes unused.
- **Outside the volume** DDGI's coverage is 0, so a hit there gets no later bounce rather than a wrong one. Make the volume cover what the camera sees. A volume that follows the camera hasn't been tried under the cache yet.
- **The sky is counted once.** With DDGI under it, the cache leaves the sky out of its own light choice, because DDGI's field already holds it.
- **`neuralCache: 'tail'` turns off,** with a warning, when DDGI supplies the second bounce: DDGI's field already carries the later bounces.
- **Memory:** DDGI adds its own, 55 MB on Sponza with 19,425 probes.

## Without three.js: `/core`

The cache doesn't depend on any engine. On your own `GPUDevice` it is a technique like DDGI ([platform.md](platform.md), [the adapter guide](../guides/adapter.md)):

```ts
import { createGI, requiredLimits } from '@pmndrs/gi/core';
import { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';

const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter) });
const gi = createGI(device);
const cache = gi.addTechnique(new RadianceCacheTechnique());
gi.setOutput(cache);
await gi.prepare(); // throws GILimitError naming the limit on a device that is too small
// ...describe the scene through gi.scene, as in the adapter guide...

// Every frame: the world-space work, your depth and normal pass, then the screen stage.
gi.encode(encoder, { deltaTime, budget: { units: 0 }, camera: frameCamera });
// ...draw depth, world-space normals and motion into your own textures...
gi.encodeScreen(encoder, { width, height, depth, normal, normalEncoding: 'snorm-float', velocity });
// ...then shade, reading gi.shading (the cache answers by screen position)...
```

- **`gi.screenNeeds`** says which screen channels to draw. The cache always reads `depth`, `normal` and `velocity`. Velocity is motion in NDC, current minus previous, y up, free of any jitter, and zero on a first frame. That is the contract of `@pmndrs/motion-vectors`, which three's `velocity` follows. With `ssgi: true` the cache also reads `albedo` (base colour × (1 − metalness)) and `lighting` (your lit colour before GI). The textures must be the screen's size and single-sampled.
- **No velocity?** By default the cache needs it, and `encodeScreen` throws for a screen without one. The error names `motionFromDepth`. Make the cache with `new RadianceCacheTechnique({ motionFromDepth: true })` and velocity becomes optional (`gi.screenNeeds.velocity === 'preferred'`): give it when you have it, leave it out when you don't. Without it, the cache works out camera motion from your depth (`@pmndrs/motion-vectors`' `MotionFromDepth`, one compute pass in your encoder, no readback) and reprojects with that. Still geometry is exact. A moving object's own motion is missing, so its history is treated as if it stood still (the setting's row below says what that costs). If you do give velocity, the cache always uses yours.
- **`camera`** is the unjittered camera. If your depth is drawn with a jittered projection, pass the jitter as `camera.jitter` in NDC. The cache rebuilds positions from depth with it.
- **Reading the result.** `gi.shading` is the cache's shading module, the same shape every technique publishes (adapter guide, step 9). Its irradiance entry point (`shading.entryPoints.irradiance`, `rcShadingIrradiance`) reads the denoised irradiance (the raw one with `denoiser: false`) at `screenUV`. It ignores position and normal, so it answers only for the pixel being shaded on this screen. Its coverage is 1 everywhere. You can also read `cache.probes.denoisedIrradiance` (an `rgba16float` texture with E in rgb) in a full-screen pass of your own. That is what three's composite does.

## What it needs from the device

| Need | Why | Without it |
| --- | --- | --- |
| `maxStorageBuffersPerShaderStage` ≥ 10 | The largest passes bind 10 storage buffers, including the platform's 5. Chrome on Apple GPUs allows exactly 10, the RTX 3060 and Intel UHD allow 16, and three's own device gets WebGPU's default of 8. The technique declares it in `requirements.limits`, so `gi.limitNeeds` lists it. | `prepare` throws `GILimitError` naming the limit. |
| A storage binding and buffer far above 128 MiB | The world cache's hash grid is about 1 GiB at Capsaicin's capacity, in two buffers. | `prepare` throws `GILimitError` naming `maxStorageBufferBindingSize`. |
| `maxColorAttachmentBytesPerSample` above 32 | three's MRT pass with the composite's outputs and the screen inputs needs up to 56 bytes a pixel. | The screen stage throws `GILimitError` at its first run. |
| `shader-f16` and the adapter's `maxComputeWorkgroupStorageSize` | Only for `neuralCache: 'tail'`. f32 and smaller tiles are the fallback. | The tail runs in f32, or turns off with a warning if its network doesn't fit. |

`requiredLimits(adapter)` and `optionalFeatures(adapter)` from `/core` ask for all of these. `createGIRenderer` and `requestGIDevice` from `/three` pass them on.

From the host it needs rays through the platform's tracer (the scene copy every technique shares) and, every frame, the screen channels above.

## Memory

The default world cache follows the stack (`worldCache: 'auto'`). Over a DDGI volume it is the GI-1.2 hash grid, and the cache holds about **1.1 GiB** of GPU memory at 1280 × 720 (1,124 MiB, of which the world cache is 1,053 MiB). That is Capsaicin's own hash-grid capacity (2^14 buckets × 16 tiles × 85 cells), kept on purpose. With nothing stacked it is SHaRC, which takes 56 MiB in place of the grid. The screen probes' share grows with the screen size, and the world cache's doesn't.

- `cache.memoryBytes` gives the technique's bytes, and `gi.stats.memory` the platform's total.
- The world cache's capacity comes from `hashGridCacheNumBuckets`, `hashGridCacheNumTilesPerBucket` and `hashGridCacheTileCellRatio`, read at `prepare`. Only Capsaicin's values and the compact size are checked.
- `hashGridCacheSize: 'compact'` halves the hash grid: 513 MiB instead of 1,025 (131,072 tiles in 2^11 buckets of 64, instead of 262,144 in 2^14 buckets of 16). It holds a 1280 × 720 view. At 1920 × 1080 keep `'capsaicin'` (the numbers are under "Known limits").
- `worldCache: 'sharc'` uses 56 MiB instead (see "Variants").
- Each cell's last-reset frame takes 32 MiB. It is made the first time `cellChangeReset` (on by default) or `cellShading: 'budgeted'` is used. The budgeted lists add 5.5 MB at 1280 × 720.
- `useMultibounce` (on by default) adds 535 MB of second-bounce buffers to the hash grid. Prepared with it off, they aren't made.
- `neuralCache: 'tail'` adds 26 MiB at 1280 × 720.

## Settings

`new RadianceCacheTechnique(settings)` takes any of the settings below. The rest keep their defaults (`DEFAULT_RADIANCE_CACHE_SETTINGS`). `cache.settings` is the live object.

- Almost every setting is **read every frame**: change it on `cache.settings` and the next frame uses it.
- Some are **read at `prepare`**: `worldCache`, `ssgi`, `neuralCache` and `neural`, `cutDetection`, `motionFromDepth` and `motionFromDepthAlways`, `useTemporalFeedback`, the hash grid's capacity (`hashGridCacheSize`, `hashGridCacheNumBuckets`, `hashGridCacheNumTilesPerBucket`, `hashGridCacheTileCellRatio`) and three of SHaRC's keys. To change one, make the technique again. `useMultibounce` is partly like these: turning it off stops the second bounce at once and frees its memory at the next `prepare`. Turning it on only takes effect at the next `prepare`, and until then the cache runs one bounce and warns once.
- `ssgi`, `useTemporalFeedback`, `motionFromDepth` and `motionFromDepthAlways` are also fixed when you construct the technique, because they decide which screen channels it asks for.

```ts
import { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';

const cache = new RadianceCacheTechnique({ denoiserHistoryClip: 3 });
cache.settings.cellShading = 'budgeted'; // live, from the next frame
```

The costs below were measured on an RTX 3060 laptop at 1280 × 720. The runs were thermally limited, so read the timings as relative.

### The defaults that matter

| Setting | Default | What it does, and what it costs |
| --- | --- | --- |
| `secondBounce` | `'auto'` | Where the world cache's second bounce comes from. `'auto'`: from a technique stacked under the cache (`gi.setFallback(cache, ddgi)`) whose shading module answers anywhere in the world, otherwise GI-1.2's own rays. `'gi1-rays'`: always the rays (Capsaicin's way). `'fallback'`: always the stacked technique, with a warning when there is none. `'shared-cell'`: an experiment that lights cells on the `cellShadingBudget` and traces one diffuse continuation per lit cell, shared by every hit in the cell (a probe ray shorter than its cell keeps its own). The neural tail doesn't run with it. With DDGI you get every later bounce, about half the world cache's work, and a faster reaction to changes. Changing what runs empties the world cache. |
| `useMultibounce` | `true` | GI-1.2's second bounce. Off: only one bounce beyond the probes' hits. Read at `prepare`, because it sizes the world cache: the second-bounce buffers (535 MB) aren't made when it is off. |
| `denoiser` | `true` | The image-space GI denoiser (`Gi1Denoiser` from `denoiser`, below). Off shows the raw interpolation, which flickers. |
| `worldCache` | `'auto'` | The world cache's backend. `'auto'` picks at `prepare`: the GI-1.2 grid (`'gi1-hash-grid'`) when a DDGI volume is stacked under the cache (`gi.setFallback(cache, ddgi)`), SHaRC (`'sharc'`, see "Variants") when nothing is. Name either one to get it whatever is stacked. The `hashGridCache*`, `cellShading`, `secondBounce`, `cacheFeedback` and `neuralCache` settings belong to the grid and do nothing under SHaRC. Stack before `prepare`: a change after it keeps the cache that was made and warns once. `cache.worldCacheInUse` says which one runs. Read at `prepare`. |
| `cellShading` | `'per-hit'` | How cells are lit. `'per-hit'`: every hit draws a light and traces a shadow ray (GI-1.2). `'budgeted'` is a variant (see "Variants"). |
| `neuralCache` | `'off'` | `'tail'` is a variant (see "Variants"). Read at `prepare`. |
| `ssgi` | `false` | Capsaicin's near-field screen-space GI and bent-normal occlusion. Off because its noise outweighed what it added (Sponza changed 21–27% a frame with one slice). On, the cache also asks for `albedo` and `lighting`, which are six more screen-sized textures, and it lags `ssgiHistoryFrames` frames after an occluder moves. Read at `prepare` and fixed at construction. |
| `cellChangeReset` | `true` | Where the scene changed, a hit's cell drops its 16-sample history once per change, so a doubled sun is followed in 2 frames instead of 37. It costs a short rise in noise after a change (Sponza 3.40% → 4.08% frame to frame) and 32 MiB for each cell's last-reset frame. |
| `environmentLightEnable` | `true` | The sky is one of the lights a cache hit samples, as in Capsaicin. Off: cache hits get no sky light, and the sky reaches the probes only through rays that miss. With DDGI under the cache the sky is left out of the cache's lights either way, because DDGI's field holds it. |

### Screen probes

| Setting | Default | What it does, and what it costs |
| --- | --- | --- |
| `interpolationJitter` | `true` | Each pixel's probe lookup is jittered by up to a spawn tile, for the denoiser to average away. Turn it off only to measure it. |
| `probeFilter` | `true` | Each probe's cells are averaged with up to three neighbours each way before the SH projection (Capsaicin always runs it). |
| `probeFilterHistory` | `false` | `true` keeps the filtered probes as next frame's history (Capsaicin's way). It compounds the blur under the running mean (Cornell's mean E +3.6%). |
| `probeBlend` | `'running-mean'` | How a probe cell carries its past: a running mean over up to `historySampleCap` frames. `'capsaicin-hysteresis'` is Capsaicin's, which reads dark on noisy cells. Changing it starts the probes' history over. |
| `historySampleCap` | `8` | Frames a cell's running mean counts. Higher is steadier and slower to follow a change. 1 makes each frame stand alone. |
| `emptyCellFill` | `'keep-previous'` | A cell no ray reached keeps its value. `'capsaicin'` refills it with Capsaicin's divided backup, which makes GI-1.2 drift dark over time. Changing it starts the history over. |
| `backupFillsAsHistory` | `false` | `true` keeps those fills as history (Capsaicin's way). Changing it starts the history over. |
| `rayGuidingUniformShare` | `0.125` | The share of each probe's rays that sample their own cell instead of being drawn by the probe's light (ray guiding). Without it a cell that went dark is never sampled again (0 is Capsaicin's rule). |
| `rayGuidingCorrection` | `true` | Weights each cell's step by the rays it got over the rays it expected, so ray guiding doesn't bias the running mean dark. |
| `probeChangeReset` | `true` | Where the scene changed, a cell whose ray crosses the change forgets its count, so its next ray replaces it. |
| `probeChangeResetAll` | `true` | With `probeChangeReset`: on the frame a change starts or stops, the reset also reaches cells no ray hit that frame and the off-screen probes' history, so a light switched off doesn't linger for hundreds of frames. A change that goes on (a turning sun) keeps the basic reset. |
| `probeHistory` | `true` | `false` drops the probes' history before every frame. Use it for comparisons, not in a product. |

Each probe has 64 angular cells. The default sampling mode spawns one probe per 16 × 16 screen pixels. A ray budget increases the spatial distance between probes. The world-space update budget does not limit this work.

### Real-time preset

```ts
import { createGI } from '@pmndrs/gi/core';
import { RADIANCE_CACHE_REALTIME, RadianceCacheTechnique, screenProbeLayout } from '@pmndrs/gi/radiance-cache';

const gi = createGI(device);
const cache = gi.addTechnique(new RadianceCacheTechnique(RADIANCE_CACHE_REALTIME));
gi.setOutput(cache);
const layout = screenProbeLayout(1920, 1080, cache.settings.maxProbeRays);
```

The experimental preset uses SHaRC with two bounce rays, 32-pixel world cells, a 50% uniform sampling share and no retained world-cell weight on a hard reset. It requires no fallback volume. Keep the depth, normals, velocity and lighting output at full resolution. For fixed architecture set `mesh.userData.giStatic = true` before the first update and enable `mergeStaticInstances` at platform creation. Leave dynamic emitters out of that group. Report changes to both their material and position through the host adapter.

| Setting | Default | Real-time preset | Effect |
| --- | --- | --- | --- |
| `maxProbeRays` | Uncapped | 131,072 | Upper bound on primary probe rays per frame. Use zero or an integer ≥64. A change to the resolved pitch rebuilds screen buffers. Bounce and shadow rays are additional. |
| `receiverRadius` | 0 | 5 | SHaRC receiver margin in world units for material or emitter changes. Moving emitters use up to three times their largest bounding-box extent, capped by this setting. Adjust for the scene scale. |
| `geometryReceiverRadius` | Inherit `receiverRadius` | Inherit | Optional additional cap in world units for emissive geometry edits and movement. Material switches keep their original margin. |
| `directionalMotion` | Off | Off | Experimental. With SHaRC, a positive receiver radius and probe change resets, limit screen probe history by emitter angle and previous hit distance. Nearby affected directions skip neighbor filtering. The geometry margin still controls world cache and denoiser changes. See [measurements and limitations](../../tools/audit/RECEIVERS.md). |
| `emitterLighting` | Off | Off | Experimental SHaRC path for dedicated spheres and opaque triangle meshes. Choose this or `sphereLighting` before prepare. Reprepare when changing options. See [the emitter lab](../../tools/audit/MULTI.md). |
| `separateEmitterMotion` | Off | Off | With a positive `receiverRadius`, send explicitly sampled instances’ motion bounds to SHaRC while retaining screen history. Other geometry and materials keep normal handling. |
| `sphereLighting` | Off | Off | Experimental SHaRC path for one uniformly emissive sphere. Configure before prepare. Samples visibility separately and adds the first segment after GI-1. See [the experiment](../../tools/audit/SPHERES.md). |
| `motionGuiding` | Off | Off | With directional motion, ray-guiding correction and a uniform share between zero and one, redistribute up to 37.5% of guided draws toward the moving light. Leaves the primary budget unchanged. |
| `adaptiveHistory` | 0 | 0 | GI-1 local lighting response strength from 0 to 1. A fresh sample and the previous residual must agree before increasing responsiveness. Requires the [updated denoiser](../../tools/audit/ADAPTIVE.md). |
| `historyInAlpha` | Off | Off | Diagnostic. Expose effective GI-1 sample count in filtered output alpha. Requires the same denoiser update. |
| `compactDenoiserResets` | Off | Off | Merge excess changed regions over the full eight-frame GI-1 history to stay within its 16-box limit. Actual global changes still affect all receivers. |
| `hemisphereCosine` | Off | On | Use the first spherical harmonic band on aligned surfaces. Fade back to the full clamped lobe as normals diverge. SSGI keeps its cone. |

At 1920 × 1080 the preset places an 8 × 8 directional probe in each 16 × 16 pixel tile and spawns up to 2,040 probes per frame. This saves tracing work and can soften fine indirect shadows. A changed light can illuminate receivers beyond the chosen margin, particularly after several bounces. Those cells retain their normal history. See [Split RC and regression commands](../../tools/audit/README.md) for the companion preset and tests.

### World cache (GI-1.2's hash grid)

| Setting | Default | What it does, and what it costs |
| --- | --- | --- |
| `hashGridCacheCellSize` | `32` | A cell's size in projected pixels. Smaller cells follow detail better and you need more of them. |
| `hashGridCacheMinCellSize` | `0.1` | The smallest cell, in scene units (metres). |
| `hashGridCacheTileCellRatio` | `8` | Cells across a tile (8 × 8). Read at `prepare`. |
| `hashGridCacheNumBuckets` | `14` | log2 of the bucket count (16,384). Together with the next setting it sets the capacity, and so the memory. Read at `prepare`. Only Capsaicin's values are checked. |
| `hashGridCacheNumTilesPerBucket` | `4` | log2 of the tiles per bucket (16). Read at `prepare`. |
| `hashGridCacheSize` | `'capsaicin'` | `'capsaicin'`: the capacity the two settings above give (262,144 tiles, about 1 GiB). `'compact'`: 131,072 tiles in 2^11 buckets of 64, about 0.5 GiB, whatever the two settings say. Read at `prepare`. |
| `hashGridCacheMaxSampleCount` | `16` | A cell's temporal sample cap. Higher is steadier and slower to follow light changes. |
| `hashGridCacheDiscardMultibounceRayProbability` | `0.7` | The share of first-bounce hits that trace no second-bounce ray. |
| `hashGridCacheMaxMultibounceSampleCount` | `16` | The second bounce's sample cap with GI-1.2's rays. |
| `fallbackIndirectSampleCount` | `4` | The second bounce's sample cap when it comes from a stacked technique. Its value carries no ray noise, so a lower cap follows changes sooner. |
| `cellChangeResetHistory` | `0` | With `cellChangeReset`: how many samples of a changed cell's history stay beside the new ones (0 to 15). 3 trades a little lag for less noise. |
| `cellChangeResetIndirect` | `'replace'` | With `cellChangeReset`: what a changed cell's second-bounce value does. `'replace'`: the next frame's samples replace it. `'one-sample'`: it is cut to one sample and averaged with later ones, so a light switched off fades out of the second bounce over about 46 frames. |
| `useDirectLighting` | `true` | Probe rays that miss read the sky, and rays that hit an emissive surface take its emission. |
| `useTemporalFeedback` | `false` | Opt-in. A probe ray whose hit was on last frame's screen reads last frame's lit image there. The cache then asks your host for its lit image and albedo, so changing it means making the technique again. Capsaicin's version also adds that light into the cell, which counts later bounces twice. Ours doesn't. It brings the host's own image errors back in as light, and it was worse than DDGI underneath on every view we measured. Hash grid only. |
| `useResampling` | `false` | Capsaicin's world-space ReSTIR of light samples. Not built: nothing reads it. |
| `reservoirCacheCellSize` | `16` | ReSTIR's cell size, with `useResampling`. Nothing reads it. |
| `disableAlphaTesting` | `false` | Capsaicin's option. Nothing reads it: the platform's tracer always honours cut-outs. |
| `countCellsInUse` | `false` | Reads the number of world cache cells in use back from the GPU into `cache.counters` (`world cache cells in use`), a few frames late and never waited on: one 4-byte copy and one map a frame. Off, nothing is read back, as the platform promises by default. It changes no picture, so use it for readouts. |

### Denoiser

| Setting | Default | What it does, and what it costs |
| --- | --- | --- |
| `denoiserHistoryClamp` | `'neighbourhood'` | Clips the long history to a short one (about 4 frames) ± `denoiserHistoryClip` standard errors, so a lighting change shows within a few frames. `'none'` is Capsaicin's unclipped history, which takes 45–160 frames to follow a step change. |
| `denoiserHistoryClip` | `2` | The clamp's half width. Smaller follows changes sooner and flickers more. |
| `denoiserChangeReset` | `true` | Uses a short history for 8 frames where the scene changed. |
| `cutDetection` | `false` | Detects a camera cut from the screen's depth and starts the screen history over (the screen probes, the denoiser, SSGI) one or two frames later. The world cache keeps its light. Without it, call `resetHistory()` at a cut yourself. It reads a few words back from the GPU every frame, which is why it is off by default. It reads depth in a depth format (three's scene pass gives one) or in `r32float` / `r16float`. Read at `prepare`. |
| `motionFromDepth` | `false` | For a host with no velocity. The cache then asks for velocity as optional and, on a screen without it, reprojects the screen probes and the denoiser by camera motion made from the depth. A host with velocity always uses its own. It costs one compute pass a frame on a screen without velocity (shared with `cutDetection`'s) and an `rgba16float` and two `r32float` textures at the screen's size. There is no readback. **Quality:** exact on still geometry (on a camera-moving test scene it keeps 95-102% of what real velocity gains over no motion, and the motion itself is within 0.005 px of the exact one). A moving object's own motion is missing, so its history is reprojected as if it stood still. On one sliding box (4.7 px a frame), the per-pixel plane and normal tests threw most of that wrong history away. It showed as a fresher, noisier box rather than a ghost, and the wall it uncovered settled slightly more slowly. Not measured: an object moving within its own plane, where the tests would keep the wrong history. Off, the cache needs velocity. Read when the cache is made and at `prepare`. |
| `motionFromDepthAlways` | `false` | For comparing only: camera motion from depth even when the host gives velocity, to show what a host without velocity would see. Read when the cache is made and at `prepare`. |

### SSGI (with `ssgi: true`)

| Setting | Default | What it does |
| --- | --- | --- |
| `ssgiSliceCount` | `1` | Slices a pixel traces a frame. |
| `ssgiStepCount` | `2` | Steps along each slice. |
| `ssgiViewRadius` | `0.2` | The search radius, in scene units. |
| `ssgiFalloffRange` | `0.05` | The falloff, as a share of the radius. |
| `ssgiHistoryFrames` | `16` | Frames the slice sums are averaged over. More is steadier, and an occluder that moves takes up to this many frames to show. |

### Variants

These backends and levers sit beside GI-1.2's. All are off by default, and "Variants compared" below says how they did.

| Setting | Default | What it does, and what it costs |
| --- | --- | --- |
| `worldCache: 'sharc'` | | A SHaRC-style hash cache (ported from pmndrs/pathtracer) in the world-cache slot. It follows each probe hit with short update paths, so its cells carry every bounce without DDGI. It takes 56 MiB instead of about 1 GiB. A quarter of the probes update a frame. On Sponza its update paths took 7.8 ms, where GI-1.2's whole world cache took 12.9 ms. |
| `sharc` | `{}` | SHaRC's settings, over its defaults: `log2Entries` 20 (1M slots), `minCell` 0.02, `cellPixels` 16, `normalBins` true, `historyFrames` 32, `staleFrames` 64, `fallbackLevels` 3, `pyramid` true, `minSamples` 16, `bounceRays` 2, `cacheTail` true, `updateFraction` 0.25, `changeReset` true, `changeKeepSamples` 4. `log2Entries`, `fallbackLevels` and `pyramid` are read at `prepare`. |
| `cellShading: 'budgeted'` | | "Shade cells, not hits" (as in id Tech 8). Hits only find their cells, and at most `cellShadingBudget` cells a frame are lit, by priority (new or changed first). You trace fewer shadow rays, and each cell is noisier and older. World cache time on Sponza was 12.3 ms per hit and 11.8 ms at 20,000 cells. |
| `cellShadingBudget` | `20000` | Cells lit a frame with `'budgeted'` (a whole number, 0 or more). More reacts faster: a doubled sun takes 24 / 8 / 6 frames at 5k / 20k / 80k. |
| `neuralCache: 'tail'` | | A small neural network (pmndrs/pathtracer's `@pathtracer/mlp`) answers the end of GI-1.2's second bounce, so the cells carry every bounce. It runs only with the GI-1.2 grid and its own second-bounce rays. It takes about 2.8 ms on Sponza and 26 MiB, and needs the optional package (below). |
| `cacheFeedback` | `false` | Opt-in. With GI-1.2's own second-bounce rays, a second hit also brings its cell's indirect value, so the cells carry every bounce. It costs no memory or extra rays. It roughly halves the grid alone's error in rooms lit by lamps, but cells only hold an indirect value where a probe ray hit them first, so closed rooms stay 20–40% dark, and it doubles the lag. It does nothing when DDGI supplies the second bounce or the neural tail is on. |
| `neural` | `{}` | The tail's settings, over its defaults: `network` `'compact'` (64 → 3 × 32 → 3), `precision` `'auto'`, `positionBands` 12, `batch` 16384, `stepsPerFrame` 2, `warmupStepsPerFrame` 16, `warmupSteps` 256, `cellRecords` 16384, `screenStride` 8, `screenRecords` 16384, `changeBoostFrames` 16, `learningRate` 0.002, `ema` `'off'`, `seed` 1, `bounds` null, `boundsHalfSize` 64. Read at `prepare`. |

### The denoiser and its package

The denoiser is `Gi1Denoiser` from the sibling library [`denoiser`](https://www.npmjs.com/package/denoiser) (pmndrs/denoiser, imported from `denoiser/ffx`), a port of AMD's MIT-licensed code. `@pmndrs/gi` depends on `denoiser@2.1.0`, pinned, so it installs with the package. You never make or pass one: the cache makes its own. It reads the cache's irradiance and the screen's depth, normals and motion, and the composite reads its output.

### The neural tail and `@pathtracer/mlp`

`neuralCache: 'tail'` loads `@pathtracer/mlp` at run time with a dynamic `import()`. That package isn't on npm yet (pmndrs/pathtracer#65) and isn't a dependency of `@pmndrs/gi`. Where it can't be loaded, the tail turns off with one warning and the cache runs as GI-1.2. Nothing fails, and your bundler doesn't try to resolve it. In this repository, `node tools/linked-siblings.ts --fetch` clones it next to the checkout at its pinned commit.

The tail also turns off, with a warning, with `worldCache: 'sharc'`, with the second bounce from a stacked technique, or when its network doesn't fit the device's workgroup memory.

## Variants compared

We compared ten variants on ten views against Cycles. The default is the GI-1.2 hash grid with DDGI's bounces when a volume is stacked: it has the smallest bias on every view (3.1% averaged). With no volume the default is SHaRC (`worldCache: 'auto'`): the grid alone reads 23-59% dark in closed rooms, and SHaRC 0-12%. Budgeted cells (3.4%), the neural tail (11.3%), `cacheFeedback` and `useTemporalFeedback` stay opt-in. Don't stack DDGI under SHaRC, because SHaRC ignores it. A smaller grid is `hashGridCacheSize: 'compact'`. `RADIANCE_CACHE_VARIANT_PRESETS` sets every toggle of one variant at once.

## Reading results and debug views

| Member | What it is |
| --- | --- |
| `cache.debugViews` | The technique's debug views. Three `screen` views: the probe atlas, the probe mask and the probes' SH. A host draws them through the shading module's debug colour (`shading.entryPoints.debugColor`) by id (`RADIANCE_CACHE_DEBUG_VIEW`). One `image` view, `World-cache cells` (`worldCacheCells`): the running world cache's cells (the hash grid's or SHaRC's) where they sit on the surfaces, coloured by their samples (blue few, green half, red full, grey no cell) with their edges. The cells are in storage buffers, so this view has no debug colour. Its entry's `encode(encoder, target)` draws it, and the host shows the texture full screen. |
| `cache.encodeDebugView(encoder, view, target, exposure?)` | Draws any of the debug views into your own `rgba8unorm` storage texture (at least the screen's size), in display colours. No engine needed. |
| `cache.invalidateEmitterVisibility()` | Force fresh shadow samples next frame without clearing filtering. Call before the scene update for occluder changes outside the scene log. |
| `cache.readEmitterWork()` | Optional async GPU readback for the last dispatch with visibility reuse enabled. Reports inactive pairs, fresh traces, stationary and staggered reuse, stochastic tests and approximate tile list occupancy when enabled. Read outside timing. |
| `cache.emitterOutputs` | Same outputs as `sphereOutputs`, including the combined direct contribution of all sampled sources. Use `diagnostics` for isolated `direct` and combined `raw`. |
| `cache.sphereOutputs` | Null until the explicit path runs. `filtered` is the displayed irradiance including direct sphere lighting. With sphere diagnostics enabled, `raw` is the total before denoising the cache component and `direct` is the separate contribution. The underlying probe textures exclude this contribution. |
| `cache.probes` | The latest screen's GPU resources (`RadianceCacheProbes`): the layout, the probe atlas and mask, the SH, the irradiance and `denoisedIrradiance`, and more. Null before the first screen stage. For tests, debug views and your own composites. |
| `cache.counters` | What the CPU knows without a readback: the spawn tiles, the most probe rays, and the world cache's capacity and memory. With `countCellsInUse` on, also `world cache cells in use` (and the hash grid's `world cache tiles in use`), read back from the GPU a few frames late without waiting. They are absent until the first count lands. |
| `cache.memoryBytes` | GPU bytes the technique holds. |
| `cache.waitingForTrees` | True after `prepare` until the platform's first mesh trees are built. Until then the screens trace nothing and the shading module reads no irradiance. |
| `cache.resetHistory()` | Forgets the world cache and the probes' history at the next frame (a scene swap). |
| `cache.resetScreenHistory()` | Forgets the probes' history only (a camera cut). The world cache keeps its cells. |
| `cache.worldCacheInUse` | `'gi1-hash-grid'`, `'sharc'`, or `null` before `prepare`: the world cache that was made, so what `worldCache: 'auto'` picked. |
| `cache.surfaceLight` | The world cache's indirect light for another technique (the platform's `SurfaceLightLookup`), which reads it after `gi.setSurfaceLightSource(technique, cache)`. Only the GI-1.2 grid prepared with `useMultibounce` (the default) offers one. It is null before `prepare`, without the multibounce, and with SHaRC, whose cells don't keep their indirect light apart. `worldCache: 'auto'` picks SHaRC when no DDGI volume is stacked under the cache, so name `'gi1-hash-grid'` to offer it. The cells are updated in the cache's screen stage, so call `encodeScreen` even when another technique is the output. |
| `cache.worldCache`, `cache.worldCacheBackend`, `cache.neuralTail` | The world cache (GI-1.2's grid, or whichever backend fills the slot) and the neural tail, once prepared. For tests and pages. Their types aren't exported. |

**GPU time:** with `gpuTiming`, `gi.stats.passes` holds the cache's passes, one per Capsaicin section, named `radiance-cache/<section>` (`radiance-cache/ReprojectScreenProbes`, `radiance-cache/SampleScreenProbes` and so on). The world cache, SHaRC and the neural tail name theirs the same way. The cache's work runs in `encodeScreen`, after `encode`, so the platform resolves the frame's timestamps again at the end of the screen stage.

## Known limits

- **Indirect diffuse only.** There are no glossy reflections, and hits are Lambert.
- **Textures at hits** are sampled at the hit, as for DDGI's rays. Probe-ray hits go through the platform's `giSurfaceAt`, which reads each texture at the mip of the ray's footprint (a ray cone of the platform's default spread). `gi.hitShadingSettings.sampleTextures = false` reads each texture's mean colour instead, for comparisons (see [platform.md](platform.md)). The pixel itself uses its real texture through `giAlbedo`.
- **Emissive surfaces aren't lights** for the cache. Their light reaches a probe only when its ray hits them, and it doesn't reach the cells near them. DDGI underneath fills this in.
- **Not under the upscaler yet**, and full resolution only.
- **About 1.1 GiB of GPU memory** at the default capacity, whatever the scene's size. Integrated and mobile GPUs may not have it. The Intel UHD runs it for correctness only. `hashGridCacheSize: 'compact'` takes about 0.6 GiB in total at 1280 × 720.
- **The hash grid can run out of room while the camera moves.** A hit whose bucket is full isn't cached and reads black for that ray that frame. How many tiles a view needs follows the screen's size, not the scene's. We flew a full turn on Sponza and Bistro exterior (RTX 3060). At 1280 × 720, 0.0000-0.0014% of the hits were lost at Capsaicin's size and 0.0006-0.05% at `'compact'`. At 1920 × 1080 it was 0.08-0.4% at Capsaicin's size and 1.0-2.7% at `'compact'`. With the camera still, at most 0.0007% and 0.035%.
- **GPU time is not tuned yet.** The world cache alone took about 12 ms on Sponza at 1280 × 720 (RTX 3060 laptop, thermally limited runs). Native Capsaicin's whole diffuse GI takes 7.95 ms there with hardware ray tracing.
- **A degenerate camera throws.** A canvas of 0 × 0 pixels (a hidden iframe) gives three a camera whose projection can't be inverted, and the screen stage throws inside three's render.
- **Moving objects:** cells and probes near a change forget their history (`cellChangeReset`, `probeChangeReset`, `denoiserChangeReset`), but no cache entry moves with its object yet.
- **three.js r187 only**, through `screenInputs`, which reads one field of three's WebGPU backend to reach its render targets.
- **Not checked on the Apple M5 Pro in this form yet**, beyond the storage-buffer fit.

## Every export of `@pmndrs/gi/radiance-cache`

Every name `@pmndrs/gi/radiance-cache` exports. A unit test (`tools/docs/docs-cover-exports.test.ts`) fails when the package exports a name this section doesn't mention. Its three.js pieces (`screenInputs`, `GILight`, `ddgi()`, `giAlbedo`, `GI_ALBEDO_OUTPUT`, `GI_NORMAL_OUTPUT`) are `@pmndrs/gi/three`'s, and the platform (`createGI`, `requiredLimits`) is `@pmndrs/gi/core`'s.

### The technique

| Name | What it is |
| --- | --- |
| `RadianceCacheTechnique` | The technique: `new RadianceCacheTechnique(settings?)`, then `gi.addTechnique` and `gi.setOutput`. Its members are above. |
| `RadianceCacheProbes` | What `cache.probes` returns. |
| `RadianceCacheShadingModule` | Its shading module (`cache.shading`): reads the irradiance by `screenUV`, coverage 1. |
| `RADIANCE_CACHE_DEBUG_VIEW`, `RadianceCacheDebugViewId` | The debug views' ids: `probeAtlas` 0, `probeMask` 1, `sphericalHarmonics` 2, `worldCacheCells` 3. |

### Settings

| Name | What it is |
| --- | --- |
| `DirectEmitter` | Either a `SphereEmitter` or a `MeshEmitter`. Each must correspond to one entire scene instance. |
| `MeshEmitter` | One opaque, front-emitting instance. Supply its zero-based scene instance index, uniform linear RGB radiance, flat world-space xyz positions in front-face order and optional triangle indices. |
| `EmitterLightingOptions` | `sources()` returns a stable ordered list after scene sync. Capacity defaults to 8 (1–32) and `maxShadowRays` to 96,000 total. Extra instances stay on the hit path. `geometricNormals` defaults on, `adaptiveVisibility` and `diagnostics` off, `visibilityHistory` to 0.68 per stage. Optional `surfaceWeights` interleaves sample positions and stabilizes mesh visibility, `tileLists` skips unsupported lights during resolve. `visibilityPeriod` defaults to 0 (always trace), 1 reuses unchanged visibility, 2–4 additionally stagger distant moving spheres (approximate). Choose reuse or adaptive visibility. With a positive period, optional `stableVisibility` fades poorly supported mesh taps, prefilters visibility and falls back to the shading normal at uncertain folds. Strict period 1 tests changed blockers against the stored shadow ray. See [stability measurements](../../tools/audit/VISIBILITY.md) and [validation and limits](../../tools/audit/SELECTIVE.md). |
| `SphereEmitter` | One dedicated opaque sphere. Supply its zero-based scene instance index, world center, world radius and linear radiance. |
| `SphereLightingOptions` | Experimental SHaRC setting. `source()` supplies the same sphere each frame, or null while absent. `pitch` defaults to 6 pixels and `visibilityHistory` to 0.68 per smoothing stage. `diagnostics` enables two extra full-size outputs. |
| `RadianceCacheSettings` | Every setting ("Settings" above). |
| `DEFAULT_RADIANCE_CACHE_SETTINGS` | Their defaults, frozen. |
| `RADIANCE_CACHE_REALTIME` | Experimental budgeted SHaRC settings for dynamic scenes. |
| `WorldCacheKind` | `'gi1-hash-grid' \| 'sharc'`. |
| `WorldCacheSetting` | `WorldCacheKind \| 'auto'`: what `worldCache` takes. `resolveWorldCache(setting, stacked)` gives the backend a setting means. |
| `SCREEN_HISTORY_SETTINGS` | The settings whose change starts the probes' history over: `probeBlend`, `emptyCellFill`, `backupFillsAsHistory`. |
| `PROBE_SIZE`, `PROBE_CELLS`, `PROBE_SPAWN_TILE_SIZE`, `SAMPLING_MODE` | The screen probes' default sizes: 8 × 8 cells, 64 rays, one probe per 16 × 16 pixels a frame, `'QuarterSpp'`. |
| `screenProbeLayout(width, height, maxProbeRays?)`, `ScreenProbeLayout` | The probe counts, atlas size and most rays for a screen. |

### Compare toggles

Every change from Capsaicin's behaviour has a setting whose other value brings Capsaicin's way back. These exports list them, for a panel that switches them live (the viewer's "Radiance cache · compare" section).

| Name | What it is |
| --- | --- |
| `RADIANCE_CACHE_COMPARE_TOGGLES`, `CompareToggle` | The list. Each toggle has its setting, group, label, URL name, a one-line help text, its default, Capsaicin's value (where Capsaicin has one), and whether changing it restarts the history or the technique. |
| `COMPARE_GROUPS`, `COMPARE_GROUP_LABELS`, `CompareGroup` | The groups: screen probes, world cache, denoiser, experiments. |
| `compareToggle(setting)`, `compareTogglesIn(group)` | One toggle by setting, or a group's toggles. |
| `CompareValues`, `capsaicinCompareValues()` | A set of toggle values, and Capsaicin's for every toggle. |
| `applyCompareValues(settings, values)` | Puts values into a technique's live settings. |
| `readCompareValues(params)`, `writeCompareValues(values, params)`, `COMPARE_URL_NAMES`, `compareValuesFromText(text)` | The values to and from a page's URL parameters, and from text. |
| `RADIANCE_CACHE_VARIANT_PRESETS`, `RadianceCacheVariantPreset`, `VariantNeeds`, `variantPreset(id)`, `variantOfValues(values)` | The ten compared variants as sets of compare values (`gi12-ddgi`, `sharc`, `budgeted`, `neural-tail`, …), each with what it needs from the host. Get one by id, or find the variant a set of values matches. |
| `HOST_COMPARE_DEFAULTS`, `hostCompareValue(values, setting)` | The host's own choices in a compare set (whether to stack DDGI), which never go into the technique's settings. |
