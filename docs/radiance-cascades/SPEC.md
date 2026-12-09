# Split Radiance Cascades in GI

## What it is

Diffuse global illumination from sparse probes, after Freeman and Sannikov, *Split Radiance Cascades: Real-Time Global Illumination via Sparse Radiance Probes*. Probes exist only where the screen shows a surface. They sit in four cascades: each cascade has probes twice as far apart, four times the directions, and rays four times as long as the one before. One ray a pixel is traced each frame; its hit distance decides which cascade's probes it lights, and the cascades are then merged from the farthest in. Farther from the camera everything is coarser, in levels of detail.

It runs one way: as a technique on the GI platform, `SplitRcTechnique`, exported from `@pmndrs/gi/radiance-cascades`, like DDGI and the radiance cache (phase 2 of [the plan](PLAN.md)). The platform's tracer, sky, lights and textured hit shading trace its rays. The solver inside it is `SplitRadianceCascades`, in [`packages/radiance-cascades/src/`](../../packages/radiance-cascades/src/), plain WebGPU and WGSL with no engine; since pmndrs/gi#129 it is not exported, and the stand-alone transport it once ran with (`createRcTransport`, on `@pmndrs/raytracer`) is gone. It has no reflections (phase 3).

It replaced a first native version, a dense grid that did not follow the paper. [The audit](divergence.md) says why; that version was removed on 2026-11-27 and is in the repository's history at commit `c1ce9b7`.

## Using it

```ts
import { SplitRcTechnique } from '@pmndrs/gi/radiance-cascades';

const technique = gi.addTechnique(new SplitRcTechnique({ spacing: 0.1, levelDistance: 1.5, levels: 10, maxProbes: 4096 }));
gi.setOutput(technique);
await gi.prepare();
// Each frame: gi.encode(encoder, frame), draw depth and normals, gi.encodeScreen(encoder, screen).
// Renderers read the irradiance through gi.shading (giIrradiance by screenUV).
// With three.js, ThreeGI copies the scene in and screenInputs() hands over the screen (docs/api/three.md).
```

The host owns the device, the encoder and the queue. Call `technique.resetHistory()` to forget every probe, `technique.readStats()` for how full each cascade is (a readback, for tools), `technique.memoryBytes` for the bytes held, and `technique.irradiance` for the texture the shading module reads: `SHADED_FORMAT`, whose rgb is each pixel's irradiance E (a diffuse surface reflects albedo × E / π) and whose alpha is 1 where the solver has light for the pixel and 0 where it has none yet.

At the default settings the history is 157 MiB in one buffer. A device that binds that much at once (one made with the platform's `requiredLimits`) gets it as one binding; a device with WebGPU's default limits (128 MiB a binding, 256 MiB a buffer) gets the same buffer as two ranges, and runs too (see Memory below). It needs depth and normals only (`screen: true`). Its whole frame runs in `encodeScreen`: world positions are rebuilt from the depth (`positions.ts`), and the platform's tracer, sky, lights and textured hit shading trace and shade each ray, in one kernel that also deposits it (`platform-fused-trace.ts`) where the device allows it and in a trace kernel before the separate passes (`platform-transport.ts`) where it does not.

World positions need 32-bit floats. At 16 bits they step by 7.8 mm between 8 and 16 m from the origin, which moves surfaces across the probes' cells.

## How a frame runs

Each stage is one file in `packages/radiance-cascades/src/`, with its WGSL in `packages/radiance-cascades/src/wgsl/` and, for the rules that can be worked out by hand, a CPU version the tests compare the GPU with.

1. **Probes** (`probes.ts`, paper section 4). Every pixel asks for the first-cascade probe of its cell, in the one or two levels of detail it uses; every probe asks for the probe around it in the next cascade. Probes live in one hash table per cascade and keep their slot from frame to frame.
2. **Rays** (`rays.ts`, section 5.1). One ray a pixel (or one per block of pixels). Each probe's rays take a run of a low-discrepancy sequence, and the runs of the probes inside a coarser probe follow each other, so the coarser probe's directions fill evenly too.
3. **Trace.** The platform's tracer traces the rays and its hit shading says what each hit shows.
4. **Deposit** (`deposits.ts`, sections 5 and 5.2). A ray lights the cascade its hit falls in, tells the nearer cascades it passed through them, and tells the farther ones nothing. Each direction keeps sums over the frames, which shrink by `decay` a frame.
5. **Merge** (`merge.ts`, section 3.2). From the last cascade in: a direction's light is its own interval's, plus what lies beyond it wherever its rays passed, read from the eight probes around it in the next cascade.
6. **Shading** (`shading.ts`, section 6). Each first-cascade probe gets a small map of its light by surface normal; each pixel reads the eight probes around it, in each level of detail it uses.

With `secondBounce` on (`bounce.ts`, section 6), last frame's hits get probes of their own, two levels of detail coarser, and rays of their own; every ray that hits a surface then also brings the light that surface reflects. It uses no extra buffer and doubles the rays traced.

## Settings

All are optional. The defaults are the paper's (section 7), and Chandra's where the paper gives none.

| Setting | Default | What it is |
| --- | --- | --- |
| `spacing` | 0.0625 | Distance between first-cascade probes near the camera, in world units |
| `cascades` | 4 | Cascades |
| `directions` | 4 | Directions of the first cascade along one axis; 4 gives 8 × 4 = 32 |
| `lengthScale` | 4 | How much longer each cascade's rays are |
| `intervalLength` | 1 | Length of every cascade's interval as a multiple of the paper's. More keeps a surface's nearby light in a finer cascade for longer, which loses less of it; far small lights are resolved worse. Not in the paper (`docs/notes/2026-12-09-split-rc-dark-rooms-how-we-got-here.md`) |
| `levelDistance` | 4 | How far from the camera the finest level of detail reaches. Each level doubles it |
| `levels` | 16 | Levels of detail. Surfaces beyond the last get no light |
| `blendingRadius` | 1.1 | How much two neighbouring levels overlap, to hide the seam |
| `maxProbes` | 32,768 | Most first-cascade probes. The further cascades hold 13,654, 4,552 and 1,518 at this setting: each about a third of the one before, with a quarter spare |
| `decay` | 0.97 | What a direction's history keeps each frame: about 33 frames of rays |
| `heldRays` | 2 | Directions with this many rays or fewer keep them without shrinking |
| `rayStride` | 1 | Pixels along each side of the block that traces one ray. The viewer's default is 4 (DECISIONS 2026-11-30) |
| `secondBounce` | false | Whether light that bounced more than once is added. The platform technique (`SplitRcTechnique`) turns it on by default |
| `changeKeptRays` | null | After a scene change, the rays' worth of old light a direction that looks towards the change keeps; null is no response. The platform technique's default is 1 (DECISIONS 2026-11-30) |
| `lightStorage` | `'float32'` | How the merged light and the irradiance maps are stored. `'float16'` halves both (four 16-bit floats in the same buffers, no buffer or binding added): light above 65,504 is stored as 65,504, and light below about 6e-5 loses precision (pmndrs/gi#148, `light-storage.ts`). The history stays 32-bit |

**A low-memory preset**, `SPLIT_RC_LOW_MEMORY` (pmndrs/gi#148, [the decision](../decisions/2026-12-09-split-rc-low-memory-preset.md)), sets four of these for a device with little memory to spare: `spacing: 0.125`, `maxProbes: 8192`, `rayStride: 4` and `lightStorage: 'float16'`. Spread it into the settings, `new SplitRcTechnique({ ...SPLIT_RC_LOW_MEMORY })`; anything after the spread overrides it. It holds 52 MiB at 1280 × 720 where the defaults hold 228 MiB at the same stride (284 MiB at a ray a pixel), and every buffer fits one binding on a device with WebGPU's default limits. On the M5 Pro its GPU time was 13 to 22% lower; its light was within 1.5 points of the defaults' bias against the path tracer on 8 of 15 views, and 6 to 7 points darker on Bistro's street, which needs more probes than it holds. The defaults do not change. In the viewer it is the "Low memory" box in Split RC's settings, or `splitpreset=low-memory` in a link.

## What the host provides

As for any screen technique on the platform: the scene, through `gi.scene` (or `ThreeGI`), and each frame the camera (`gi.encode`) and the screen's depth and world normals (`gi.encodeScreen`). Normals are signed floats, or `n × 0.5 + 0.5` with `normalEncoding: 'unorm'`.

Inside the package, the solver asks of whatever traces its rays what [`transport.ts`](../../packages/radiance-cascades/src/transport.ts) states: for every ray, 32 bytes of result, the radiance leaving the hit towards the ray's start (what the surface emits plus the direct light it reflects, or the sky's for a miss), the hit distance (−1 for a miss), and the hit's normal and albedo for the second bounce. The platform's trace kernel and the fused kernel are the two that do.

## Memory

The history is the largest part: five floats for every direction of every probe. At the default settings it is 157 MiB, in one buffer: under the 256 MiB WebGPU lets a buffer be by default, over the 128 MiB a device binds at once unless it was created with a higher `maxStorageBufferBindingSize`. On such a device the passes bind the buffer as two ranges of 79 MiB (`binSumsRanges()`; DECISIONS 2026-11-30). That costs each pass that uses the history one binding, so the fused trace-and-deposit kernel needs 9 storage buffers a stage there (10 with the second bounce), and on a device with the default 8 the technique takes the separate passes. The values are the same either way. The merged light is 43 MiB and the irradiance maps 18 MiB, or 22 and 9 MiB with `lightStorage: 'float16'` (pmndrs/gi#148). At the gallery's settings (4,096 probes) the solver holds 32 MiB in all. Everything but the rays scales with `maxProbes`: at 8,192 the history is 39 MiB and the solver about 56 MiB, at 4,096 20 and 28 MiB. The history cannot be stored in 16 bits: a running sum that every ray adds to and every frame shrinks loses percents in 16-bit floats (`light-storage.test.ts`).

## The gallery

[`examples/cascades/11-radiance-cascades`](../../examples/cascades/11-radiance-cascades/) runs Split RC in three.js on a lamp-lit passage with a camera rail, and on a chamber whose shutter closes over a lamp. three.js draws the direct light and the surfaces; [`split-adapter.ts`](../../examples/cascades/11-radiance-cascades/split-adapter.ts) runs `SplitRcTechnique` on a GI platform, with the three.js adapter's `ThreeGI` copying the scene in, hands the platform the G-buffer's depth and normals, and composites the technique's irradiance with the port's weight (`diffuseColor`), so the two arms compare like for like. Since pmndrs/gi#129 the platform holds the scene as the adapter copies it, a tree a mesh geometry under a top level of every object, where the stand-alone transport held one tree of all the fixed meshes: timings from before then need taking again. `?backend=three` runs the Three.js port of the authors' code on the same scene, for comparison; the port was converted by an agent and is a comparison, not a reference for what is right. Its panel has the solver's settings as controls (probe spacing, probe budget, how far the finest level reaches, pixels per ray, the second bounce) and shows the rays a frame, the probes alive in each cascade and the GPU time of the solver's passes. [The plan](PLAN.md#running-it) lists the URL parameters.

At 640 × 360, one ray per 2 × 2 pixels, the same pose and cue, second bounce on, native presentation:

| Rail tick | Rebuilt solver | Three.js port |
| --- | --- | --- |
| 183 · amber | ![Rebuilt solver, amber gallery](images/rail-183-split.png) | ![Three.js port, amber gallery](images/rail-183-three.png) |
| 359 · blue | ![Rebuilt solver, blue gallery](images/rail-359-split.png) | ![Three.js port, blue gallery](images/rail-359-three.png) |

## What is measured

On an Apple M5 Pro (Chrome, Metal), 2026-11-27. Windows is not run yet. The numbers and how they were taken are in [PROGRESS](../../PROGRESS.md).

- **Against exact answers** (`rc-split-solver`, `rc-split-bounce`, with the real ray tracer: then the stand-alone transport's, since pmndrs/gi#129 the platform's, whose results are in PROGRESS). Inside a box that glows the same everywhere: within 0.06%. Under an open sky: within 0.01%. Under a ceiling over half the sky: the worst pixel within 8% (3.9 to 6.3% over 21 runs), the mean within 1%. In a box whose faces glow and reflect half the light, with the second bounce: 2.0003 times the glow, where 2.002 is exact (the albedo is held in 10 bits).
- **Against the Three.js port** (`rc-split-gallery`, `rc-backends`, `rc-door-response`). Still receiver: brightness within 2%, frame-to-frame change 0.91 to 1.04 of the port's. Moving rail: the two images differ by 0.4 of 255 a pixel. Shutter: 9.2% of the open light is left when it closes, against the port's 9.5%, and both take 59 and 58 frames to fall 90% of the way.
- **Every stage against its CPU version**, and its page against deliberate breakages: of 136 broken versions of the deposit, merge, shading, solver and bounce code (88, 8 and 40), two pass their page, and neither changes anything that can be seen today (the output clamp, which Apple's Metal applies by itself, and a mask that every caller's own shift repeats).

Known limits:

- **Light from a narrow part of the sky reads low**, about 19% in the test scene. A probe's 32 directions each hold the average light over a patch of the sphere, weighed by the cosine of the patch's middle. This is the paper's method, not a fault in this build; more first-cascade directions would shrink it.
- **Light flattens at the edge of what the screen shows**, where a pixel has coarser probes on one side only.
- **Speed.** Timed back to back on the gallery's moving rail, the solver's passes take 1.05 ms against 0.72 ms for the port's whole solver, and 1.9 against 1.2 with the second bounce on (`rc-split-timing`, 2026-11-28, on the stand-alone transport, which pmndrs/gi#129 removed: to be taken again on the platform). Over half of ours is tracing the rays. [The plan](PLAN.md#phase-2-fit-our-system) has what comes next.
- **Thin walls leak**, as the paper says, where a wall is thinner than a probe's cell.

## Where it departs from the paper

[divergence.md, section 7](divergence.md#7-where-the-rebuild-departs-from-the-papers-text) lists every departure with its reason, and section 7.1 says where each choice the paper leaves open comes from: the paper, Chandra's source, or the port alone.

## Checks

- **A locked install runs the gallery** without downloading anything, and a real WebGPU run of the rebuilt solver shows indirect light on a receiver that follows the lamps (`rc-rail`, `examples-site`).
- **Every stage has a GPU page** that compares it with a CPU version and with answers stated directly, and that fails when the stage is broken on purpose: `rc-split-math`, `-probes`, `-rays`, `-deposit`, `-merge`, `-shade`, `-solver`, `-bounce`; the last two trace with the platform's tracer. `rc-split-technique` runs the solver as a technique on the platform: the known-answer scenes again, with normals and depth stored every way, the platform's trace ray by ray against numbers worked out in the test (a lit and a shadowed point, the shadowed point lit once its occluder moves away, emitters, a miss) on the GPU's trees, tinybvh's and a device without subgroups, the second bounce in the reflecting box, and a floor lit only by reflected lamp light; it also times the trace kernel and both paths' frames. `rc-split-timing` times every pass (`?passes=1` on the gallery does the same).
- **Timing claims** need paired runs on the same adapter, with the GPU, browser, size, ray budget and probe budget recorded.
- **Moving geometry** is judged on the shutter: every ray and raster pass must see the same transform, and the indirect light must fall on closing and return on opening.

Proposed targets for phase 1, for Dennis to confirm: at matched settings and a still camera, mean indirect brightness within 10% of the Three.js port and frame-to-frame change no more than 1.5 times the port's. Both are met with room to spare.

See [the plan](PLAN.md) for what comes next and [PROGRESS](../../PROGRESS.md) for verified results.
