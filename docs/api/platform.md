---
title: The platform API
description: "The engine-free platform (`@pmndrs/gi/core`) and DDGI (`@pmndrs/gi/ddgi`) on a bare `GPUDevice`, with every export of both."
nav: 2
sourcecode: packages/core/src/platform/contract
---

# The platform API

`@pmndrs/gi/core` is the GI platform. It takes a WebGPU device and a description of your scene, and it keeps its own copy of that scene on the GPU. Techniques run on top of it and write global illumination (GI) into textures that your renderer reads while it shades.

`@pmndrs/gi/ddgi` is DDGI, the first technique: a grid of light probes that updates every frame.

Neither package needs three.js or any other engine. `/core` has no DDGI code in it, so a technique of your own needs only `/core`.

Use this page when you:

- use the library without three.js (plain WebGPU or another engine);
- write an adapter for an engine (see also [the adapter guide](../guides/adapter.md));
- need a setting that [the three.js adapter](three.md) passes through.

The contract's TypeScript is in [`packages/core/src/platform/contract/`](../../packages/core/src/platform/contract/) (types, plus two error classes). DDGI's is in [`packages/ddgi/src/`](../../packages/ddgi/src/). The end of this page lists every export of [`/core`](#every-export-of-pmndrsgicore) and of [`/ddgi`](#every-export-of-pmndrsgiddgi).

## Getting started

The host (your app or your adapter) owns the device, the scene and the frame. The platform records its GPU work into your command encoder.

1. **Make the device and the platform.** Ask the adapter for the device with `requiredLimits(adapter)` and `optionalFeatures(adapter)`, then call `createGI(device)`. The platform never creates, configures or destroys a device. It watches `device.lost`. After a loss, `isReady` turns false and calls throw `GINotReadyError('device-lost')`. Make a new platform on the new device.
2. **Describe the scene.** Call `gi.scene.createMesh(...)`, `createMaterial(...)`, `createInstance(...)`, `createLight(...)` and `setEnvironment(...)`. After that, send only what changed (`setTransform`, `updateLight`, ...). The calls are cheap: changes are queued and uploaded inside the next `encode`. To move many objects at once, call `setTransforms(instances, matrices)` with 16 numbers per instance. 10,000 objects sliding cost 1.4 ms of CPU (Chrome, RTX 3060 laptop).
3. **Add a technique.** `gi.addTechnique(new DDGITechnique(settings))`, then `gi.setOutput(ddgi)`, then `await gi.prepare()`, which compiles everything asynchronously.
4. **Encode every frame.** `gi.encode(encoder, { deltaTime, budget, camera })` goes before your own passes, in the same encoder. There are no extra submits and no readbacks frame after frame, with these exceptions:
   - A frame that uploads meshes (the scene at load, and meshes added or replaced later) submits the GPU build of those meshes' first ray-tracing trees. It reads back a few words of stats per mesh.
   - While a deforming mesh is being posed, its tree's stats are read back at most once every 15 frames. A rebuild of a drifted tree submits its own build and reads back that tree's stats.
   - If your renderer has screen-space techniques, also call `gi.encodeScreen(encoder, screen)` after your depth and normal pass. It does nothing when no technique needs it.
5. **Shade with GI.** Inject `gi.shading` into your renderer once, and rebuild only when `shading.version` changes. See [the adapter guide, step 9](../guides/adapter.md#step-9-sampling-gi-in-your-shaders).

The names follow the other pmndrs libraries: `prepare()`, `isReady`, `encode()`, `resetHistory()`, `dispose()`, `gpuTiming`, and settings as live objects you can change at any time. The per-frame call is `encode(encoder, frame)`, and the budget is a field of `frame`.

### When rays see the scene

Each mesh's ray-tracing tree is built off the frame, on the GPU (or by a fallback builder in a worker). The build starts at the `encode` that sends the mesh. Until the tree is in, rays miss a new mesh and see a reshaped mesh's old shape, so GI starts without it.

`gi.whenTreesBuilt()` resolves once every mesh sent so far has its tree. The next `encode` puts the trees in front of rays. Wait for it when you want a frame with everything traced, for a screenshot or before you hide a loading screen:

```ts
gi.encode(encoder, { deltaTime, budget: { gpuMs: 2 }, camera }); // sends the scene and starts its trees
device.queue.submit([encoder.finish()]);
await gi.whenTreesBuilt();
// From the next encode on, rays see every mesh.
```

Before the first `encode` that sends meshes, it resolves at once, since nothing is building yet. In a frame loop that is already running, you can await it at any time. In three, `DDGIVolume.start` waits for it before its warm-up.

## The frame budget

`encode` takes a `budget`, which says how much GI work a frame may do:

| Field | What it does |
| --- | --- |
| `gpuMs` | GPU time for all GI updates per frame, measured with the GPU's clocks up. It needs `createGI(device, { gpuTiming: true })` on a device with the `timestamp-query` feature. Without timings, the hand-out is `units`, or 512 per technique. |
| `units` | Work units per frame when there are no timings, or a hard cap when `gpuMs` is also set. The technique defines its unit (DDGI: probes). |
| `targetFps` | The frame rate you aim for. Optional. Without it, the platform uses the rate it sees from `deltaTime` when frames are on time. If that rate isn't a display refresh rate (up to 165 Hz), it treats the host as uncapped. It also sets the frame rate for floors given in seconds (DDGI sweeps every probe within about 4 s). |
| `paused` | Skip all update work this frame. Shading keeps using the last result. |

The platform measures how much work fits in `gpuMs` by itself after `prepare`. It splits the budget evenly between techniques. A change in the scene only marks the measurement as stale (see `stats.counters['<technique> budget']`), because a burst of change during play makes frames heavier for a moment. Call `gi.recalibrate()` to measure again at the next millisecond frame, for example after a big scene change.

## Quality presets

You can pick one word instead of thirty settings. `ddgiPreset(name)` returns plain data, a new object each call, so you can change single fields:

```ts
import { createGI } from '@pmndrs/gi/core';
import { DDGITechnique, ddgiPreset, recommendPreset } from '@pmndrs/gi/ddgi';

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error('No WebGPU adapter');
const preset = ddgiPreset(recommendPreset(adapter.info, adapter.limits));   // 'low', 'medium' or 'high'
const gi = createGI(device, { textureLayerSize: preset.textureLayerSize });
const ddgi = gi.addTechnique(new DDGITechnique({ ...preset.ddgi, volume }));
// ... prepare, then every frame:
gi.encode(encoder, { deltaTime, budget: preset.budget, camera });
```

A preset has four parts:

| Part | What it is |
| --- | --- |
| `ddgi` | The DDGI settings it changes: rays per probe, the two tile sizes and the warm-up batch. Every other setting keeps its default. Spread it before your own settings, so yours win. |
| `budget` | The per-frame budget to pass as `frame.budget`. |
| `textureLayerSize` | `createGI`'s option for the texture store, the platform's own copy of every material texture that rays read. |
| `probeSpacing` | Metres between probes, for hosts that don't set a spacing themselves (three: a `DDGIVolume` made without probe counts). A host that sets one keeps it. |

What each preset sets, and what going down costs in look:

| | `low` | `medium` | `high` (the defaults) | What going down costs in look |
| --- | --- | --- | --- | --- |
| Rays per probe (`raysPerProbe`) | 128 | 192 | 256 | Each update is noisier, so GI flickers a little more and takes a little longer to settle. The first 32 rays never blend, so 128 still leaves 96. |
| Distance tile (`distanceTexels`) | 8² | 10² | 14² | What each probe can see is coarser: thin walls and small gaps blur a little and leak sooner. This tile is most of a probe's memory and blend work. |
| Irradiance tile (`irradianceTexels`) | 6² | 6² | 6² | Not lowered: it is already small, and 4² would make the light's direction visibly blocky. |
| Budget (`budget.gpuMs`) | 1 ms | 1.5 ms | 2 ms | Fewer probes updated a frame, so light follows changes more slowly. The platform's floor still sweeps every probe within a few seconds. |
| Texture store (`textureLayerSize`) | 128² | 256² | 256² | Only rays hitting a texture up close see fewer texels, because GI rays mostly read coarse mips. A quarter of the memory. |
| Spacing when the host sets none (`probeSpacing`) | 2 m | 1.5 m | 1 m | Light that changes over less than the spacing (a doorway, a corner) blurs. 2 m has an eighth of 1 m's probes. |
| Warm-up batch (`maxProbesPerFrame`) | 1,024 | 4,096 | 4,096 | The warm-up takes a little longer, in shorter frames. On an Intel UHD with 25,194 probes, 4,096 gave 47 to 70 ms frames for 3.6 s, and 1,024 gave about 20 ms frames for 4.6 s. It is also the most probes any frame may update. |

`high` is exactly the defaults, and a unit test holds it to that. `low` is for devices where correctness matters more than looks (an Intel UHD, an iPad, older iOS). The values come from the settings' own ranges and are not tuned for a particular scene.

**What they cost, measured** (Apple M5 Pro, Chrome headless, the manifest's own probe spacing, every probe updated every frame for 600 frames; the indirect mean is read at fixed views):

| Scene | Preset | Probes | Rays a frame | DDGI memory | Update, GPU | Indirect mean against `high` |
| --- | --- | --- | --- | --- | --- | --- |
| Cornell | low | 1,728 | 221,184 | 8.9 MB | 0.65 ms | −0.50% |
| Cornell | medium | 1,728 | 331,776 | 12.1 MB | 1.06 ms | +0.13% |
| Cornell | high | 1,728 | 442,368 | 16.5 MB | 1.97 ms | 0 |
| Two-room | low | 1,071 | 137,088 | 7.5 MB | 0.88 ms | −0.56% |
| Two-room | medium | 1,071 | 205,632 | 9.9 MB | 1.22 ms | −0.14% |
| Two-room | high | 1,071 | 274,176 | 13.0 MB | 1.65 ms | 0 |

With each preset's own spacing instead, Cornell would have 27, 64 and 216 probes, and two-room 30, 54 and 180.

Every preset passes the repository's accuracy checks on that machine. The furnace test (a closed box that should stay evenly lit) is off by 0.31%, 0.26% and 0.22% at `low`, `medium` and `high` (2% allowed). The one place the cheaper tiles show is a thin wall: its dark side gets 3.2% of the lit side's light at `low`, 2.1% at `medium` and 0.6% at `high`.

**Changing presets needs a new `prepare`.** Rays and tile sizes size DDGI's buffers and atlases. To switch a running technique to another preset, make new settings and `prepare` again (or make a new technique). The texture store's size is fixed for the platform's life.

**`recommendPreset(adapterInfo, limits, hints?)`** says which preset to start from: `low` for integrated and mobile GPUs, `medium` for a Mac that may have a base M chip, `high` otherwise. It is advice only: nothing applies it unless you do. Browsers say little about the GPU (Chrome gives a vendor and an architecture, and usually no chip name), so its rules are guesses from what they do say, tried in this order:

1. A software adapter, a phone or tablet (`hints.mobile`, or read from `navigator`), or a mobile GPU maker (Qualcomm, ARM, Imagination, Samsung, MediaTek): `low`.
2. An adapter whose buffers are capped under 1 GiB: `low`.
3. Intel: `low`, unless the architecture is an Arc card's.
4. Apple on a Mac: a description that names the chip decides (a base M chip gives `low`, a Pro, Max or Ultra gives `high`). Browsers don't name it, so the CPU core count stands in (`hints.cpuCores`, or `navigator.hardwareConcurrency`): more than 10 cores gives `high`, anything else `medium`. Base M chips have 8 to 10 cores and the Pro chips start at 12. Safari reports at most 8 cores, so every Mac gets `medium` there.
5. AMD: `low` when the description names integrated Radeon graphics, otherwise `high`. NVIDIA and anything else: `high`.

## Lights and light groups

Lights are directional, point or spot, in three.js's physical units (see [What techniques see](#what-techniques-see)). `range` is required for point and spot lights. `range: 0` means no limit, so such a light reaches, and costs, every probe.

```ts
const lamp = gi.scene.createLight({ type: 'point', position: [0, 2.5, 0], color: [1, 0.85, 0.7], intensity: 25, range: 10, group: 1 });
const spot = gi.scene.createLight({
    type: 'spot',
    position: [3, 4, 0],
    direction: [0, -1, 0],
    color: [1, 1, 1],
    intensity: 60,
    range: 0, // no limit
    innerConeAngle: 0.3, // radians, where the falloff starts
    outerConeAngle: 0.5, // where the light reaches zero
    castsShadows: false, // cheaper, but its light leaks through walls into GI
});
gi.scene.updateLight(lamp, { intensity: 5 }); // any field but its type
gi.scene.destroyLight(spot);
```

A light change re-traces only the probes the light reaches, nearest the camera first. A light reaches the probes inside its influence radius: the distance where its light falls below 1/1,000 of the scene's brightest. Hundreds of lights are fine. Past 8 point and spot lights, rays pick from a grid of nearby lights instead of testing every one (`HitShadingSettings`, below).

**Emissive surfaces aren't light sources to hit shading.** Their light reaches GI only when a probe's ray happens to hit them, so a small, bright emitter is noisy in the probes. Sampling emitters directly (next-event estimation) isn't built. Area lights, which would cover it, are [issue #29](https://github.com/pmndrs/gi/issues/29).

**Light groups** let you dim or recolour a whole group of lights in GI in the same frame, with no rays traced again and no noise. A light's group (0 to 3) is scene data, set on the light. The weights belong to DDGI, and you turn them on in its settings:

```ts
import { DDGITechnique } from '@pmndrs/gi/ddgi';

const ddgi = gi.addTechnique(
    new DDGITechnique({
        volume,
        lightGroups: { count: 2, weights: [[1, 1, 1], [1, 1, 1]], environmentWeight: [1, 1, 1] },
    }),
);
gi.setOutput(ddgi);
await gi.prepare();

ddgi.setGroupWeight(1, [0.25, 0.2, 0.15]); // group 1 at a quarter, a little warmer
ddgi.setEnvironmentWeight([0.5, 0.5, 0.5]); // the sky and emissive surfaces at half
```

- A weight is a linear RGB multiplier on top of the lights' own colour and intensity, in GI only. Adapters reach it through `gi.outputTechnique` (three: `ThreeGI.setGroupWeight`).
- Lights in a group at or past `count` share the last group's layer. Changing `count` needs a new `prepare`. The weights are read every frame.
- Each group costs a layer of the field: on Sponza about 25 MB and 5% of each probe update. Off by default.

## Time of day: the sky and the sun layer

A `procedural` sky (Preetham's clear sky, calibrated against open ground) is made on the GPU, so it can follow the sun every frame. It is made again when the sun has turned more than 0.05° since the last time, or when `turbidity`, `intensity` or `sunIlluminance` change. The sun itself is a directional light. Keeping the two in step is the host's job:

```ts
// Each frame: the sun from 6 am to 6 pm, and the sky with it.
const angle = ((timeOfDay - 6) / 12) * Math.PI;
const towardSun: [number, number, number] = [Math.cos(angle), Math.sin(angle), 0.3];
gi.scene.updateLight(sun, { direction: [-towardSun[0], -towardSun[1], -towardSun[2]] }); // the way its light travels
gi.scene.setEnvironment({ type: 'procedural', sunDirection: towardSun, turbidity: 2, sunIlluminance: 3 });
```

A turning sun moves the sunlit patches, so the probes are traced again, nearest the camera first.

**The sun layer** makes a change of the sun's *colour or brightness* exact in the frame it happens, with nothing traced again. DDGI traces the sun in a layer of its own at a white reference, and weighs that layer by the sun's colour times its intensity:

```ts
import { DDGITechnique } from '@pmndrs/gi/ddgi';

const ddgi = gi.addTechnique(new DDGITechnique({ volume, sunLayer: true }));
gi.setOutput(ddgi);
await gi.prepare();
gi.scene.updateLight(sun, { color: [1, 0.55, 0.3], intensity: 1.5 }); // an evening sun: GI follows in the same frame
```

- The sun is the scene's first directional light. Dim it to 0 rather than destroying it. A destroyed sun makes another directional light the sun, and every probe is traced again.
- Off by default. It costs a layer (Sponza: 58 MB of GI becomes 93 MB) and its share of every probe update. It works with light groups. 4 groups, the environment and the sun are the most one technique holds.

## Moving, adding and removing objects

Every change is a cheap call that is queued and uploaded in the next `encode`. Calls between two frames are merged. Tables grow by reallocating buffers, never by changing shader code, so adding objects compiles nothing (`gi.stats.recompiles` stays 0).

```ts
const crate = gi.scene.createInstance({ mesh: meshes[0], materials: [materials[0]], transform: matrix });
gi.scene.setTransform(crate, nextMatrix); // it moved
gi.scene.setTransforms(movedInstances, movedMatrices); // many at once: handles in a Uint32Array, 16 numbers each
gi.scene.setVisible(crate, false);
gi.scene.destroyInstance(crate);

// A character: it receives GI through the renderer, but GI's rays ignore it.
gi.scene.createInstance({ mesh: meshes[1], materials: [materials[1]], transform: matrix, contributesToGI: false });
```

- `setTransforms` is for many moves a frame: 10,000 objects sliding cost 1.4 ms of CPU (Chrome, RTX 3060 laptop).
- A mesh you add or replace (`createMesh`, `updateMesh`) gets its ray-tracing tree soon after it is uploaded. The tree is built on the GPU in that frame on a device with subgroups, and a better tree from a worker replaces it later. Rays miss a new mesh until its first tree arrives ([When rays see the scene](#when-rays-see-the-scene)).
- `gi.scene.instanceIndex(instance)` gives an instance's index on the GPU: what rays report as `GiHit.instance`, and what a `FrameScreen.instance` texel holds, plus 1. It is fixed for the instance's life.

### What techniques see of the changes

Techniques receive the change feed, `SceneChanges`, each frame (`TechniqueFrame.changes`). Hosts never read it. It is what lets DDGI update "probes near a change first":

```ts
import type { SceneChanges } from '@pmndrs/gi/core';

function describeChanges(changes: SceneChanges): void {
    for (const region of changes.regions) {
        // A world box whose lighting is out of date, and why: 'geometry', 'material' or 'light'.
        // A move gives two regions, where the object was and where it is.
        if (region.reason === 'geometry' && region.moved !== undefined) {
            const glows = region.emits ? ', and it gives off light' : '';
            console.log(`instance ${region.instance} moved ${region.moved.toFixed(2)} m${glows}`);
        }
    }
    for (const box of changes.receivers) console.log('something that only receives GI is now in', box.min, box.max);
    for (const light of changes.lights) console.log(`light ${light.index} reached ${light.influenceRadius.before} m, now ${light.influenceRadius.after} m`);
    if (changes.global.length > 0) console.log('changed everywhere:', changes.global.join(', '));
}
```

- `DirtyRegion.moved`: how far the object went, in metres (the farthest any corner of its box travelled), so a technique can size the change. For a deforming mesh it is the largest vertex travel since the pose before, times the instance's largest axis scale. For a pose on the GPU, which the platform can't read, it is the `deformBounds` box's diagonal. `instance` is the object's slot, to follow it across frames.
- `DirtyRegion.emits`: the object gives off light (an emissive material). An emitter that moves changes the light also where it can't be seen, through the surfaces it lights. DDGI treats such a change more like a light's.
- `receivers`: boxes around visible objects that don't contribute to GI and were created, shown, moved or deformed (up to 256 a frame, then one merged box). DDGI wakes the probes in empty air around them, so a character walking through a room is lit.
- `lights`: each changed light, before and after (`null` for created or destroyed), its index in the light table, and its influence radius on both sides. Up to 1,024 a frame. Past that the list is empty, `lightsOverflowed` is true and the frame counts as global (`'lights'`). Several edits of a light in one frame arrive as one change, and a light that ends where it began is left out.
- `global` lists changes with no useful box: the sun, the environment, or too many lights in one frame.

## Deforming meshes

A mesh made with `deforming: true` keeps its triangles and takes new vertex positions every frame (cloth, foliage in the wind, skinned meshes that block light):

```ts
const flag = gi.scene.createMesh({
    positions: restPositions,
    indices: flagIndices,
    deforming: true,
    deformBounds: { min: [-1, 0, -0.5], max: [1, 2, 0.5] }, // in the mesh's own space: every pose stays inside
});

gi.scene.setDeformedPositions(flag, posedPositions); // a Float32Array: copied at the call
gi.scene.setDeformedPositions(flag, { buffer: skinnedVertices, offset: 0, stride: 32 }); // a GPU buffer: copied in the next encode
gi.scene.setDeformedPositions(flag, { texture: posedPositionTexture }); // an rgba32float texture: vertex i at (i mod width, i / width)
```

- Rays see a pose in the next frame. The platform copies it into its scene copy and refits the mesh's tree on the GPU, in your encoder, with no wait. A tree that has drifted too far from a good shape is rebuilt now and then (once its cost passes 1.1 times what it was built at, for about 60 frames).
- **`deformBounds`** is logged as the mesh's changed region each time a pose arrives, and kept in the top-level tree, so a pose never changes the tree's shape. It is required for positions on the GPU, which the platform can't read. A CPU pose outside it still traces correctly: the box grows, with one warning.
- A GPU buffer needs `STORAGE` usage (xyz as floats at the start of each vertex, and a `stride` of at least 12). A texture needs `COPY_SRC` usage and a width that is a multiple of 16. This is the form a three.js TSL compute writes.
- A deforming mesh's normals are ignored. Hits use each posed triangle's own normal.
- Without the `subgroups` feature the refit can't run. The mesh stays in its rest pose, with one warning.

## Several volumes and the camera-following volume

One DDGI technique can hold up to 8 boxes of probes (`volumes`). They share one set of textures. Where they overlap, the one with the higher `priority` answers, and it fades into the next across its edge. A volume with `follow: 'camera'` is a window of probes that moves with the camera:

```ts
import { DDGITechnique } from '@pmndrs/gi/ddgi';

const ddgi = gi.addTechnique(
    new DDGITechnique({
        volumes: [
            // 32 × 12 × 32 probes 1.5 m apart around the camera: answers first wherever it covers.
            { center: [0, 8, 0], size: [46.5, 16.5, 46.5], spacing: 1.5, follow: 'camera', priority: 1 },
            // The whole street, coarser, for everything the window doesn't cover.
            { center: [0, 10, 0], size: [240, 20, 120], spacing: 3 },
        ],
    }),
);
gi.setOutput(ddgi);
await gi.prepare();
```

- **How the window moves.** Its probes sit on a lattice fixed in the world. When the camera is more than 0.75 of a spacing from the window's middle, the window moves by a whole plane of probes, and the plane it leaves behind is reused ahead. New planes are updated first. The covered area grows into them by a fifteenth of a spacing a frame, and only over planes that have finished warming up. Its edge fades out over 10 spacings, so nothing pops.
- It needs at least 4 probes on every axis, and the camera every frame (`FrameInput.camera`). A jump of more than half the window (a teleport) starts the window's probes over.
- Memory: the 32 × 12 × 32 window above is 12,288 probes, about 19 MB.
- A point outside every volume reads the nearest one. Each volume takes one texture layer per probe row in y. Past the device's `maxTextureArrayLayers`, `prepare` throws a `GILimitError`.
- `ddgi.field.volumes` lists the volumes as built, highest priority first.

### A turned volume

A fixed volume can be turned to fit a building that isn't aligned with the world's axes. `rotation` is a unit quaternion `[x, y, z, w]` that turns the box about its `center`. `size` and `spacing` are along the box's own turned axes:

```ts
import { DDGITechnique } from '@pmndrs/gi/ddgi';

// A hall turned 30° about +y: the quaternion of that turn is [0, sin 15°, 0, cos 15°].
const half = (30 * Math.PI) / 360;
const hall = gi.addTechnique(
    new DDGITechnique({
        volume: { center: [12, 4, -6], size: [40, 8, 18], spacing: 1, rotation: [0, Math.sin(half), 0, Math.cos(half)] },
    }),
);
```

- Every probe, ray, tile and offset lives in the volume's own frame, and the lookup turns the surface into it. A turned volume gives the same light as the same building built along the axes (checked to 0.1%).
- **Fixed volumes only.** A camera-following volume moves along the world's axes, so giving it a `rotation` throws.
- A rotation that isn't unit length is normalised. `[0, 0, 0, 1]`, or none, is the axis-aligned volume.
- Several volumes may each have their own turn. Where they overlap, priority and the fade at each volume's edge work along that volume's own axes.
- The `points` debug view and the spherical-harmonics export (`exportIrradianceSH`) give world-space places and light. The three.js `LightProbeGrid` export is axis-aligned, so it refuses a turned volume.
- A saved field of a turned volume is format version 3, and loads only into a volume turned the same way ([Saved bakes](#saved-bakes-ddgi)).

## Materials and textures

The material model, and how an engine's materials map onto it, are walked through in [the adapter guide, step 4](../guides/adapter.md#step-4-materials-and-textures). In short, a ray's hit sees these things:

- the albedo: `albedo` × the albedo texture × (1 − `metalness` × the metalness texture);
- the emission;
- the alpha (`opacity` × the albedo texture's alpha), acting as `alphaMode` says.

```ts
const baseColor = gi.scene.createTexture({ source: await createImageBitmap(imageBlob), srgb: true, label: 'leaves' });
const metalRough = gi.scene.createTexture({ source: { format: 'bc7-rgba-unorm', levels: compressedLevels }, srgb: false });

const leaves = gi.scene.createMaterial({
    albedo: [1, 1, 1],
    albedoTexture: baseColor,
    albedoUv: { channel: 0, matrix: [4, 0, 0, 4, 0, 0], wrapU: 'repeat', wrapV: 'mirror' }, // four times across
    alphaMode: 'cutout', // holes where alpha is below the cutoff
    alphaCutoff: 0.5,
});
const paintedMetal = gi.scene.createMaterial({
    albedo: [0.7, 0.7, 0.7],
    metalness: 1,
    metalnessTexture: { texture: metalRough, channel: 'b' }, // glTF keeps metalness in the blue channel
});
const tintedDecal = gi.scene.createMaterial({ albedo: [0.4, 0.3, 0.2], opacity: 0.5, alphaMode: 'stochastic' }); // blocks half the light
```

- **Alpha modes.** `'opaque'` ignores alpha. `'cutout'` lets rays pass where alpha is below `alphaCutoff` (0.5 if you give none). `'stochastic'` lets a ray pass with probability 1 − alpha, so many rays see the right average. The stochastic choice uses a hash of the frame number, the instance, the triangle and the hit point, so rays that repeat exactly from frame to frame (shadow rays from a still camera, say) average out instead of freezing into one pattern. An `alphaCutoff` above 0 with no mode means `'cutout'`. Alpha is read from the texture at a fixed mip (1) whatever `sampleTextures` says, since a hole is geometry.
- **Metals bounce no diffuse light.** The albedo a hit sees already has metalness folded in. If your engine has a metalness map, pass it as `metalnessTexture` and the platform samples it at the hit. Don't bake it into the albedo. Roughness stays out: DDGI bounces diffuse light only.
- **Sources:** `ImageBitmap`, image, canvas and `OffscreenCanvas` elements, `ImageData`, `PixelData` (8-bit RGBA bytes), a same-device `GPUTexture`, or `CompressedPixelData` (`{ format, levels }`, what three's `CompressedTexture.mipmaps` holds). The platform keeps its own copy of each: one layer of its texture store, 256 × 256 by default (`createGI`'s `textureLayerSize`: 256, 128 or 64), with mips. The copy is made in the first `encode` after `createTexture`. You can free the source after that. Until the copy exists, materials shade with their flat colour. When it lands, the platform logs a `material` change over the instances that use it.
- A texture source that throws when read (a closed `ImageBitmap`, transferred `PixelData`) fails alone, with a warning. A `GPUTexture` source is checked for this device first, so another device's texture is refused with a warning instead of invalidating your frame.
- **Compressed textures** need the format's device feature (`texture-compression-bc`, `-etc2` or `-astc`; `optionalFeatures` asks for them). Only one mip level is uploaded: the smallest one that is still at least the store's layer size. Without the feature the platform warns once and the materials keep their flat colour.
- **Where a texture is sampled** (`UvMapping`): the uv set, a 3 × 2 matrix, and `'repeat'`, `'clamp'` or `'mirror'` on each axis. Texture coordinate (0, 0) is the source's first texel, the top-left of an image, as in WebGPU.
- Textures are read at the mip a ray's footprint covers, so GI's rays mostly read coarse mips. The texture store's memory is in `gi.stats.memory.textures` (about 0.35 MB a texture at 256²). The store grows by copying layers and rebuilding bind groups, never by recompiling. `requiredLimits` asks for the adapter's `maxTextureArrayLayers`, since the default (256) would cap a scene at 256 textures.
- **Textures off, for comparisons:** `gi.hitShadingSettings.sampleTextures = false` makes ray hits read each texture's mean colour (its last mip), the same over the whole surface, instead of the texel they hit. That covers albedo, emissive and metalness alike. A metalness map that is still loading counts as metalness 0, so a material doesn't go black while it loads. The setting is live (no recompile) and defaults to `true`. Alpha cut-outs still read their texture. Changing it logs no scene change, so the probes blend towards the new look over their usual updates. `gi.resetHistory()` shows it at once. Through three, `volume.platform` is the same object once the volume has started.

## Exporting the field as spherical harmonics

`exportIrradianceSH` projects each probe of one volume onto L2 spherical harmonics (9 coefficients per colour) on the GPU, with one readback. The result is engine-free data: the grid's counts, origin and spacing, and the coefficients in three.js's convention. The three.js adapter turns it into a `LightProbeGrid` for a static fallback ([three.md, "Exporting a `LightProbeGrid`"](three.md#exporting-a-lightprobegrid)).

```ts
import { exportIrradianceSH, L2_SH_FLOATS_PER_PROBE } from '@pmndrs/gi/ddgi';

const grid = await exportIrradianceSH(ddgi, { volume: 0 }); // the highest-priority volume
console.log(grid.counts, grid.origin, grid.spacing);
const firstProbe = grid.coefficients.subarray(0, L2_SH_FLOATS_PER_PROBE); // 9 coefficients, each as r, g, b
```

- Probes go x fastest, then y, then z. Within a probe come the 9 coefficients in three's order, each as r, g, b.
- With light groups or the sun layer, the export is the field you see: every layer times its weight as of the last frame.
- Probes that live GI doesn't read (inside walls, in empty air, not updated yet) get the mean of their nearest active neighbours (`filledProbes` counts them), because a grid without visibility blends every probe. `fillInactiveProbes: false` keeps their raw values.
- It is an explicit call, so its readback is allowed. The no-readback rule is about the frame loop.
- The pieces it is made of are exported for checks and other formats: `shProjectionDirections` (directions spread evenly over the sphere), `l2ShBasis` (the 9 basis functions at a direction), `l2CosineLobe` (the factor between radiance and irradiance coefficients per band), `projectIrradianceToSH` (the projection on the CPU), and `fillInactiveProbes`.

## Saved bakes (DDGI)

You can save a DDGI field and load it later, so a page starts with finished GI and keeps updating from there. This is DDGI's feature, not the platform's: `DDGITechnique.saveField()` and `loadField(bytes, options?)`.

```ts
const bytes = await ddgi.saveField();               // Uint8Array, a .ddgibake file
// a fresh platform, the same scene and DDGI settings:
await gi.prepare();
const loaded = ddgi.loadField(bytes);               // before the first frame: no warm-up passes
if (loaded.stale) console.log('the scene changed since:', loaded.changedParts);
```

- **Saving** copies the atlases and histories out and reads them back once, in a submit of its own. It is an explicit host call. Nothing reads back in the frame loop.
- **Loading** writes the sections with `queue.writeTexture` and `writeBuffer`, which land before your next submit. It compiles nothing and makes no new GPU objects (`stats.recompiles` doesn't move). The technique waits for the ray-tracing trees, as its warm-up does, and then carries on updating with no warm-up passes. The counters `saved fields loaded` and `saved field stale` say what happened.
- **Refused** with `SavedFieldError` and a plain message. Its `problem` is one of `not a saved field`, `format version`, `layout` or `scene changed`. A `layout` problem means the layout doesn't match, and the message names the field: tile texels, the irradiance layers of light groups and the sun layer, or a volume's counts, spacing, rotation, place, priority or `follow`. A field saved on a device with `rg16float` distances loads on one without (and back): the texels are converted.
- **A changed scene** (its fingerprint differs) loads as stale unless you pass `ifSceneChanged: 'refuse'`. The first frame that updates probes marks every probe as a whole change, so the field updates from the loaded values at priority instead of from black.
- **Scene changes made after the load aren't marked.** The fingerprint was checked against the scene with them. On a fresh platform they are the scene's creation (every object and light added), and marking them would cut every loaded history. So load after the scene is described and before the first frame. A change made between `loadField` and the next frame goes unmarked.
- **A camera-following volume's window is saved** (where it was on the lattice, and its valid extent) and put back at load. It moves on with the camera from there. A camera far from it counts as a teleport, which starts that volume over.

**The file (`.ddgibake`), little-endian:** `DDGB`, a `u32` format version, a `u32` header length, the header as UTF-8 JSON, then the sections, each starting on a 256-byte boundary.

- The format version is the oldest one that holds the field, so older libraries keep loading what they can. Version 1 is half-float irradiance and no turned volume. Version 2 is `rgb10a2unorm` irradiance (the layout's `irradianceFormat` says so). Version 3 is a turned volume (its layout carries `rotation`). Files of versions 1 and 2 have no rotation, and load as unturned volumes.
- The header holds `formatVersion`, `library` (the package and version), `createdAt`, `layout` (what has to match: tile texels, irradiance layers, the distance format, and each volume's counts, spacing, rotation, first probe, priority and `follow`), `sections` (name, format, byte offset and length, and a texture's width, height and layers), `fingerprint`, `clockSeconds` (the technique's clock, which the histories' last-update times are on) and `cameraWindows`.
- The sections are `irradiance` (every irradiance layer side by side, `rgba16float`), `distance`, `probeData` (relocation offsets and states), and `probeHistory/<volume>` for each volume (64 bytes a probe). Texture rows are packed with no padding. The composed atlas isn't saved: the first frame after a load composes it.
- The probe history is settled before it is written. It keeps each probe's sample count, update count, last-update time, mean and noise, and drops what only meant something in the frames it was saved in (owed updates, marks, wakes, frame stamps, the change clock).

**The scene fingerprint** is `SceneCopy.fingerprint()`: a 64-bit hash per part.

| Part | What is hashed |
| --- | --- |
| `geometry` | Each GI instance's mesh content (positions, indices, normals, uv sets, groups, triangle count, deform box), transform and visibility. A deforming mesh counts with its rest pose. |
| `materials` | Each GI instance's material list: every number of each material, and its textures by content hash. Labels are left out. |
| `textures` | The content of every texture those materials use: the bytes of `PixelData`, `ImageData` and compressed levels (over 1 MB, an even 1 MB sample plus the length). `ImageBitmap`, canvases and `GPUTexture`s count by size, format and colour space only. Image elements count by URL and size. |
| `lights` | Every light's numbers and shadow parameters (`castsShadows`), and its group. |
| `sky` | The environment's settings. A texture environment counts by its texture's size and format, not its texels. |

Each part is order-free, so two loads that create objects in another order agree.

## Resetting offsets and states (DDGI)

`resetHistory()` forgets everything: every probe starts again from its grid point, unlit, and the warm-up runs again. DDGI also has a lighter reset for the two things that relocation and classification decide. Use it when the geometry around the probes changed in a way they won't undo by themselves. It is DDGI's feature, not the platform's: `DDGITechnique.resetProbes(what)`. The probes keep their irradiance, distances and history, and there is no warm-up.

```ts
ddgi.resetProbes({ offsets: true });                // every probe back to its grid point
ddgi.resetProbes({ states: true });                 // every probe that was switched off comes back on
ddgi.resetProbes({ offsets: true, states: true });  // both
ddgi.resetProbes({});                               // nothing: each flag is false unless given
```

- **Offsets:** each probe's relocation offset goes back to 0, and its state stays. Relocation moves it again over its usual updates. A probe that relocation had moved out of geometry is inside it again until its next update, is switched off for that update (as at the start), and comes back on from where relocation moves it. A probe that is off for being inside geometry stays put, since relocation has had its go at it. Reset the states too to give it another.
- **States:** each probe that classification switched off ("inside geometry" or "no surface nearby") becomes "not updated yet", which is how an off probe always comes back on. Its next update traces all its rays and classification decides again. If it stays on, it starts its light from nothing, and shading uses it after two blended updates. Active probes and probes not updated yet keep their state, since classification looks at them at every update anyway. Offsets stay. (RTXGI's reset makes every probe active instead. This one goes through "not updated yet" so shading never reads an off probe's stale tiles or a tile that was never blended. So in the frame of a states-only reset, nothing renderers see changes.)
- **When:** in the next `encode`, before any update, as one small GPU pass (`ddgi/reset-probes`). The offset and the state share each probe's probe-data texel, and the CPU knows neither, so the pass reads a copy of that texture and writes it back with the `points` debug view. The copy (8 bytes a probe) is made at the first reset and kept until the next `prepare`. Calls before a frame add up (`{ offsets }` then `{ states }` is both). A `resetHistory` or `loadField` after the call, before the frame, replaces it. Before `prepare` it does nothing.
- **A camera-following volume:** its planes count as warm only when few of their probes are "not updated yet". After a states reset, the valid extent waits for those probes' next update before it grows over them.

Through three, use `volume.resetProbes(what)` ([three.md](three.md)).

## Resting probes (DDGI)

Resting probes are **on by default**; `ddgi.settings.probeResting = false` turns them off. It is live. Once the scene has been still for 20 s, probes whose light has settled are passed over and only re-checked every 4 s. A probe has settled when its stored light moved by at most 0.5% over at least 5 s, so after a change, probes whose light is still building stay awake for as long as that takes. A still scene then costs a fraction of the update budget (about a quarter on two-room). It takes effect on the next frame.

- Any change the host reports that can alter light (`SceneChanges` regions, global changes, lights) wakes every probe.
- **The trade:** light that builds up through bounces more slowly than the settle test can see stops where it is when the probes rest. On two-room that is a few tenths of a percent, up to about 1% a minute after a big change (resting on against off, the picture's mean). A change the host doesn't report (an emissive texture animated on the GPU, a mesh moved without telling GI) reaches probes away from it only at their re-checks.
- Nothing rests while `feedback` or `adaptiveHysteresis` is off.
- The counters "probes listed" and "probes resting" show it working.
- Turn it off if your app changes light without reporting it (an emissive texture animated on the GPU, a mesh moved without telling GI), or to compare by eye. The platform tells a technique when it is measuring the budget (`TechniqueFrame.calibrating`), and DDGI lets no probe rest then.

## The sun from the host's shadow map

By default a GI ray's hit traces a shadow ray to the sun, which is exact. `createGI(device, { sunShadowMap: true })` compiles in a second way: where the host's own shadow map of the sun covers the hit, the platform reads the sun's visibility from the map and traces no ray. Hand the map over with `gi.setSunShadowMap(map)` whenever it changes, and take it away with `gi.setSunShadowMap(null)`; without a map every hit traces as before. It costs one more texture binding in every tracing kernel and no buffer.

`map` is `{ texture, worldToMap, direction, normalOffset, reversedDepth?, edges? }`: the depth texture, the matrix from world space to the map (x and y from 0 to 1 across it, z the stored depth), the unit direction towards the light the map was drawn for, how far a hit is moved off its surface before the lookup (about one texel of the map, in world units), and what decides near a shadow's edge.

It is faster and a little less exact: on the Three.js demo's Sponza it saves about 1.1 ms of a 6.2 ms frame and brightens the picture by less than one level in 255. The numbers and how to compare the two are in [the note](../notes/2026-12-11-tracing-sun-shadow-map.md).

**`edges`** is the trade within the trade. `'blend'` (the default) blends the four nearest texels. It costs no ray, and puts sunlight up to a texel or two on the wrong side of every shadow edge, however thick the wall: a closed 6 x 3 x 6 m room gets about 0.9% of an open window's sun for every centimetre of texel. `'trace'` sends a shadow ray within about a texel and a half of an edge. With texels of up to 5 cm it gives the traced answer to within 0.1%, and keeps half to three quarters of the time the map saves ([measured](../notes/2026-12-15-tracing-sun-shadow-map-edges.md)).

**When not to use the map:**

- **Coarse texels:** one texel is the map's width in metres over its size in texels. Above about 2 cm use `edges: 'trace'`; above about 10 cm trace the sun, since thin walls and narrow gaps then go missing from the map.
- **Something shades the scene from beyond the near side of the map's camera** (a tower, a hill): it is not in the map, so the sun shines through it, with either kind of edge. Move the camera's near side back. Beyond the map's other sides the platform traces, so nothing is wrong there.
- **A sun much larger than the real one** (`angularRadius` of 2 degrees or more): the bounce light gets a hard edge where it should be soft. The total light stays right to within 1%, and the real sun's 0.27 degrees does not show.
- **The radiance cache:** it traces its own shadow rays (`giDirectLightRay`) and never reads the map, so the option gains it nothing. Split RC and DDGI read it.

A moving sun is safe: a map drawn for another direction than the sun's (by more than about a quarter of a degree) is not read, and the sun is traced until the host hands a fresh one over.

## Known limits

- **Emissive surfaces** light GI only where a probe's ray hits them, so a small bright emitter is noisy ([Lights and light groups](#lights-and-light-groups)). Area lights are [issue #29](https://github.com/pmndrs/gi/issues/29).
- **DDGI bounces diffuse light only.** It doesn't provide `giRadiance` (a rough-only fallback is only right at roughness 1; anything smoother needs a blend with the host's environment specular). That is [issue #31](https://github.com/pmndrs/gi/issues/31).
- **Light groups:** 4 groups at most, plus the environment and the sun layer.
- **Deforming meshes** need the `subgroups` feature. Without it they stay in their rest pose, with one warning.
- **Compressed textures** upload one mip level, and need the format's device feature.
- **A saved bake** loads only into a volume with the same layout, and changes made between `loadField` and the next frame go unmarked.
- **Shading modules** should use at most 6 textures, because engines already spend many texture slots and WebGPU's default is 16 per stage. DDGI uses about 4: irradiance, distance, probe data and the volume table.

## Every export of `@pmndrs/gi/core`

Every name `@pmndrs/gi/core` exports, in one place: the platform, with no technique in it. DDGI's names are in [the next section](#every-export-of-pmndrsgiddgi). A unit test (`tools/docs/docs-cover-exports.test.ts`) fails when the package exports a name this page doesn't mention, so these lists stay complete.

### Making the platform

| Name | What it is |
| --- | --- |
| `createGI(device, options?)` | Makes the platform on your device. |
| `GIPlatform` | The platform: `scene`, `addTechnique`, `removeTechnique`, `setOutput`, `outputTechnique`, `setFallback`, `setSurfaceLightSource`, `prepare`, `encode`, `encodeScreen`, `whenTreesBuilt` ([When rays see the scene](#when-rays-see-the-scene)), `recalibrate`, `resetHistory`, `shading`, `stats`, `hitShadingSettings`, `dispose`... |
| `HostHitShadingSettings` | The hit-shading settings a host may change live, `gi.hitShadingSettings`: `sampleTextures` ([Materials and textures](#materials-and-textures)). It is the same object hit shading reads, so a change lands at the next `encode`. |
| `SunShadowMap` | The host's shadow map of the sun, as `gi.setSunShadowMap` takes it: `texture`, `worldToMap`, `direction`, `normalOffset`, `reversedDepth` ([The sun from the host's shadow map](#the-sun-from-the-hosts-shadow-map)). |
| `GIPlatformOptions` | `createGI`'s options: `gpuTiming`, `label`, `buildIn` (`'worker'`, the default, or `'main'` where module workers don't exist), `textureLayerSize` (64, 128 or 256), `sunShadowMap` and `mergeStaticInstances`. |
| `mergeStaticInstances` | Off by default. Set `static: true` on fixed instances when creating them. Grouping unshared meshes into world-space trees can reduce ray traversal through overlapping bounds. Measure startup and memory too. Moving a grouped object can force a rebuild. |
| `GIPlatformModule` | The contract's declaration of `createGI` and the three helpers below. |
| `ScreenNeeds` | `gi.screenNeeds`: which screen channels the attached techniques read (`screen`, `velocity`, `albedo`, `instance`, `lighting`), so a host renders only those. Each optional channel is `true` (some technique can't run without it), `'preferred'` (every technique reading it runs without it, with something worse in its place) or `false`. Render every channel that isn't `false`. Leave out a `'preferred'` one only if you can't render it. Compare with `!== false`, not `=== true`. |
| `gi.limitNeeds` | The device limits the attached techniques declare above WebGPU's defaults (`TechniqueRequirements.limits`), the largest of each. `prepare` throws a `GILimitError` naming the first one the device is below, before it compiles anything. |
| `requiredLimits(adapter)` | The device limits to ask for: the adapter's largest bindings and buffers, 256 invocations per compute workgroup (compatibility-mode devices default to 128), `maxTextureArrayLayers`, `maxComputeWorkgroupStorageSize`, `maxColorAttachmentBytesPerSample` (a scene pass that writes the screen inputs beside its own outputs needs 48 to 56 bytes a pixel, past WebGPU's 32), and as many storage buffers per stage as the adapter allows. Small scenes run at default limits. Large ones (Sponza with its curtains, Bistro exterior) need the raised limits. |
| `RequiredLimits` | The type `requiredLimits` returns: limit names to numbers. |
| `optionalFeatures(adapter)` | Features worth asking for, where the adapter has them: `subgroups` (kernels are written for them first), `timestamp-query` (per-pass GPU times in `stats.passes`), `float32-filterable` (shading modules can filter `rgba32float` textures), `texture-formats-tier1` (DDGI's distance atlas in `rg16float`, half the memory), `texture-compression-bc`, `-etc2` and `-astc` (compressed texture sources), and `shader-f16` (f32 is the fallback). |
| `isSupported(device)` | Whether a device can run the platform at all. |
| `GINotReadyError` | Thrown by calls made before `prepare` finished (`reason: 'preparing'`) or after the device was lost (`'device-lost'`). |
| `GILimitError` | Thrown when the scene or settings need more than the device allows. It names the limit, what was needed and what the device has. |

### Describing the scene

| Name | What it is |
| --- | --- |
| `SceneApi` | `gi.scene`: create, update and destroy meshes, textures, materials, instances and lights. Set the sky. `instanceIndex`, `bounds`. |
| `Handle` | A number tagged with what it refers to, so a mesh handle can't be passed as a material. |
| `MeshHandle`, `MaterialHandle`, `TextureHandle`, `InstanceHandle`, `LightHandle` | The five kinds of handle. |
| `Vec3`, `ColorRGB`, `Mat4`, `Aabb` | Plain data: `[x, y, z]`, linear `[r, g, b]`, a column-major 4 × 4 matrix, a box with `min` and `max`. |
| `MeshDescriptor` | A mesh: positions, indices, optional normals (smooth normals at hits, when given), `uvs`, `uvs1` (a second uv set), `groups`, `deforming`, `deformBounds`. |
| `MeshGroup` | A run of triangles using one material slot: `start`, `count`, `materialSlot`. |
| `DeformedPositions` | Positions on the GPU for `setDeformedPositions`: a buffer or a texture. |
| `DeformedPositionsBuffer` | Positions in a `STORAGE` buffer: `buffer`, `offset`, `stride`. |
| `DeformedPositionsTexture` | Positions in an `rgba32float` texture: `texture`. |
| `TextureDescriptor` | A texture: `source`, `srgb`, `label`. |
| `TextureSource` | Anything a texture can be read from (images, canvases, pixels, a `GPUTexture`, compressed pixels). |
| `PixelData` | 8-bit RGBA bytes with a width and height. |
| `CompressedPixelData` | A compressed image: its `format` and its mip `levels`, largest first. |
| `CompressedPixelLevel` | One compressed mip level: `data`, `width`, `height`. |
| `UvMapping` | Where a texture is sampled: `channel`, `matrix`, `wrapU`, `wrapV`. Materials take it as `albedoUv` and `emissiveUv`. |
| `UvWrap` | `'repeat'`, `'clamp'` or `'mirror'`. |
| `TextureChannel` | `'r'`, `'g'`, `'b'` or `'a'`. |
| `MetalnessTexture` | A metalness map: a texture, the channel holding metalness, and its `uv`. |
| `AlphaMode` | `'opaque'`, `'cutout'` or `'stochastic'`. |
| `MaterialDescriptor` | The material model: albedo, metalness, opacity, alpha, emission, `blocksLight`, `doubleSided`, and their textures. |
| `InstanceDescriptor` | A placement: `mesh`, `materials` (one per slot), `transform`, `contributesToGI`, `visible`. |
| `LightDescriptor` | Any light: one of the three below. |
| `DirectionalLightDescriptor`, `PointLightDescriptor`, `SpotLightDescriptor` | The three kinds of light, with their units. |
| `LightChanges` | What `updateLight` takes: any fields of the light's own kind except `type`. |
| `LIGHT_GROUP_COUNT` | How many light groups there are (4): `LightDescriptor.group` is 0 to 3. |
| `EnvironmentDescriptor` | The sky: `'none'`, `'color'`, `'texture'` (cube or equirect) or `'procedural'`. A procedural sky takes an optional `sunIlluminance` (default 1), the illuminance of the sun the sky is calibrated to. `intensity` stays a plain multiplier, as for `'color'` and `'texture'`. |

### The frame

| Name | What it is |
| --- | --- |
| `FrameInput` | What `encode` takes each frame: `deltaTime`, `budget`, `camera`, and `screen` for screen-space techniques. |
| `FrameBudget` | How much GI work a frame may do: `gpuMs`, `units`, `targetFps`, `paused` ([The frame budget](#the-frame-budget)). |
| `FrameCamera` | The camera as plain data: position, view and projection matrices, near and far. `projection` is the unjittered one. If you draw your screen buffers with a jittered projection (a temporal upscaler, TAA), also give `jitter`: this frame's sub-pixel offset in NDC (x right, y up), so the jittered projection is `translate(jitter, 0) × projection`. Screen techniques use it to rebuild positions from the depth. World-space techniques ignore it. |
| `FrameScreen` | Screen buffers for screen-space techniques: `depth` (a depth format, or a one-channel float colour format), `normal`, and optional `velocity`, `albedo` (diffuse albedo, linear rgb: base colour × (1 − metalness)) and `instance`. Every channel describes the opaque surface under the depth sample. A blended surface that writes no depth leaves the channels as the surface behind it. DDGI ignores all of it. |
| `OptionalScreenChannel` | The `FrameScreen` channels a technique asks for by name: `'velocity'`, `'albedo'`, `'instance'`, `'lighting'` (the host's own lit colour before GI, linear HDR). |
| `ScreenChannel`, `SCREEN_CHANNELS` | Every screen channel by name (`'depth'`, `'normal'`, `'velocity'`, `'albedo'`, `'instance'`), and the list of them. |
| `ScreenInputsView` | An engine-free debug view: one `FrameScreen` channel drawn into an `rgba8unorm` texture of display values, for a host to show. |
| `ScreenInputsViewSettings`, `DEFAULT_SCREEN_INPUTS_VIEW_SETTINGS`, `SCREEN_INPUTS_VIEW_FORMAT` | Its settings (velocity scale, depth range), their defaults, and its texture format. |
| `instanceDebugColor`, `instanceDebugHash` | The colour `ScreenInputsView` gives an instance id, and the hash behind it. |

### Reading GI while shading

| Name | What it is |
| --- | --- |
| `ShadingModule` | `gi.shading`: the WGSL, its `parameters`, `globalsCode(group)`, `writeUniforms`, `version` ([the adapter guide, step 9](../guides/adapter.md#step-9-sampling-gi-in-your-shaders)). |
| `ShadingParameter` | One resource the module's functions take: a texture, a sampler or a `vec4f`. |
| `ShadingEntryPoints` | The WGSL names a module gives the contract's entry points (`ShadingModule.entryPoints`): `irradiance`, `coverage`, `debugColor`, and `radiance` when it has one. |
| `DebugView` | A debug view a technique offers. It is a screen view by id; or points (probes) in a texture, optionally with the shading-module function that gives each point's own light (`irradianceFunction`); or an image the technique draws itself (`encode(encoder, target)` into an `rgba8unorm` storage texture at least the screen's size, in display colours), for views of data the shading module can't bind, such as storage buffers. |

### Stats and GPU timing

| Name | What it is |
| --- | --- |
| `GIStats` | `gi.stats`: frame number, pass timings, memory, counters, CPU time of `encode`, and `recompiles` (the compute pipelines made while the platform is ready, so you can check that it stays 0). Counters include `'platform mesh trees'` (meshes on GPU and fallback trees, meshes waiting, builds running), `'platform top level'` and `'platform deforming meshes'`. |
| `MemoryReport` | GPU memory by part: scene copy, acceleration structures, textures, each technique, total. |
| `PassTiming` | One timed GPU pass in `stats.passes`: `name`, `gpuMs`, `frame`. |
| `GpuTimer` | The timestamp-query timer the platform uses. You can use it on its own. Results arrive a few frames late. |
| `GpuTimerOptions`, `GpuTimerSample`, `GpuTimerStatus` | Its options, one frame's results, and its state (`'unsupported'`, `'pending'`, `'ready'`, `'failed'`). |
| `GpuTimerScope` | The part of the timer a technique sees: `computePass(name)`. |
| `TimestampRing`, `TimestampSlot`, `TimestampSlotState`, `PassQueryIndices` | The timer's ring of query slots, so frames don't overwrite results not yet read. |
| `timestampsToPasses`, `totalByName`, `TimedPass` | Turning raw timestamps into pass times, and adding up passes with the same name. |

### For writing a technique

A technique gets the platform's services when it is attached, and never sees the host. These are described under [Writing a technique](#writing-a-technique) below.

| Name | What it is |
| --- | --- |
| `GITechnique` | What a technique implements: `attach`, `prepare`, `encode`, its `shading` module, `settings`, `debugViews`, `dispose`, and optionally `setGroupWeight`, `setEnvironmentWeight`, `minUnitsPerFrame` and `surfaceLight`. `encode` may return the number of units it actually used, so a budget bigger than the work doesn't inflate the next frame's hand-out. |
| `TechniqueRequirements` | What it needs: query kinds, ray batches, screen buffers, a fallback, device limits above the defaults. |
| `ScreenChannelRequest`, `ScreenChannelNeed` | `TechniqueRequirements.screen` in its long form: which optional screen channels it reads. Each is `true` (needed: `encodeScreen` throws without it), `'preferred'` (read when the screen has it; the technique checks `FrameScreen` itself) or `false`. `TechniqueRequirements.missingScreenChannelHelp` is one sentence the throw adds, such as the setting that lets the technique run without the channel. |
| `TechniqueContext` | What it gets when attached: the device, the scene copy, queries, hit shading, the kernel builder, the timer, a fallback's shading module and a surface light source's lookup (each when the host stacked one under it). |
| `TechniqueFrame`, `TechniqueScreenFrame` | What its `encode` (and screen stage) gets each frame: the camera (the one of the frame's `encode`, so a screen technique can turn the host's depth back into world positions with `projection × view`), the changes, its share of the budget, and `calibrating` (true while the platform measures the budget, so the technique keeps its work at full size). |
| `WorkFloorRate` | What its fewest units per frame may depend on: the frame rate and the calibrated batch. |
| `SceneCopy` | The scene as techniques read it: WGSL accessors, counts, memory, and `firstDirectionalLight` (the sun, as it is now). |
| `SceneFingerprint` | `SceneCopy.fingerprint()`: content hashes of the scene by part (geometry, materials, textures, lights, sky), which saved bakes match against. |
| `fingerprintDifferences(saved, current)` | Which parts (geometry, materials, textures, lights, sky) of two `SceneFingerprint`s differ. Every part, when their versions differ. For saved bakes. |
| `halfToFloat(bits)` | A binary16 value's 16 bits to a number. Reads saved bakes' half-float fields. |
| `floatToHalf(value)` | A number to binary16 bits, rounded to the nearest. Saved bakes convert 10-bit irradiance into half floats with it. |
| `SceneChanges`, `DirtyRegion`, `ChangeReason`, `LightChange` | The change feed ([What techniques see of the changes](#what-techniques-see-of-the-changes)). |
| `ChangeEventTracker`, `ChangeEvent`, `ChangeEventOptions` | The change feed as events over time. One event per source, with a box grown to cover it. Epochs start with it, repeat every `rearmFrames` while it goes on, and end once when it stops. A technique can then forget history once per epoch, rather than on every frame of a change that goes on. |
| `SceneQueries`, `QueryKind`, `RayQueries` | Scene queries. There is one backend, `rays` (`giTraceClosest`, `giTraceAny`, batches). |
| `HitShading`, `HitShadingSettings` | Shared hit shading: the surface at a hit, direct light with shadows, the sky. And its settings. With more point and spot lights than `exactLightLimit` (default 8), hit shading draws them from a grid of nearby lights (`lightGridMaxCells`, default 2,048, and `lightGridShadowedLightsPerHit`, default 1). Only `sampleTextures` is for hosts. |
| `DIRECT_SKY_LIGHT_BIT`, `DIRECT_SKY_LIGHT` | The sky as a light in hit shading's one-light choice: the group-mask bit that makes `giDirectChooseLight` weigh the sky (`1 << LIGHT_GROUP_COUNT`, so group bits alone never set it), and the light index it returns for the sky. |
| `DirectLightFrame`, `DeferredDirectLight`, `DirectWorkList`, `RayScratch` | Direct light deferred to one platform pass (`gi/direct`), and its scratch buffer. |
| `BounceSource` | Another technique's shading module, used for bounce light. |
| `SurfaceLightLookup` | Another technique's "surface light lookup", `TechniqueContext.surfaceLight`: WGSL defining `giSurfaceLight(position, normal, direction) -> vec4f` (the indirect light a surface reflects toward the ray, albedo included, and a weight where 0 means "I don't know"), the bind group layout entries it declares, `createBindGroup(layout)`, and the device `limits` its buffers need. A technique offers one as `GITechnique.surfaceLight`. The host names whose a technique reads with `gi.setSurfaceLightSource`. |
| `WgslModule`, `BindingSlot`, `ModuleBindingEntry` | A piece of WGSL and the resources it binds. |
| `KernelBuilder`, `ComputeKernel`, `ComputeKernelOptions` | How WGSL modules become compute pipelines, within the binding limits. |
| `RAY_BYTES`, `HIT_RECORD_BYTES`, `HIT_RECORD_WORD` | Sizes and layout of the buffers `encodeBatch` reads and writes. |
| `GpuComputeUtilities` | `TechniqueContext.compute`: the platform's GPU utilities for work whose size only the GPU knows. |
| `GpuPrefixScan`, `PrefixScanOptions` | An exclusive prefix sum of `u32`s, recorded into the caller's pass, and its options. |
| `GpuCompaction`, `CompactionOptions` | Stream compaction: the kept items' indices, in order, and their count on the GPU. And its options. |
| `GpuIndirectArgs`, `IndirectArgsOptions` | Indirect dispatch arguments made from a count the GPU computed. And its options. |
| `GpuWord` | One `u32` a pass wrote on the GPU (a total, a count) for later passes to read. |
| `GpuScreenHistory`, `ScreenHistoryOptions`, `ScreenHistoryTextures` | `compute.createScreenHistory`: the previous frame's depth (`r32float`) and normals (decoded, `rgba16float`), copied by one compute pass at the end of a frame, for techniques that reproject. And its options and textures. |
| `GpuScreenSpaceGI`, `ScreenSpaceGIOptions`, `ScreenSpaceGIInputs`, `ScreenSpaceGISettings`, `ScreenSpaceGITextures`, `DEFAULT_SCREEN_SPACE_GI_SETTINGS` | `compute.createScreenSpaceGI` (`gi/ssgi`): Capsaicin's screen-space GI from the depth buffer, one compute pass a frame. It gives the ambient visibility and bent normal (`rgba16float`, world space, signed) and the near-field irradiance from a lighting image the caller gives. The radiance cache reads it. DDGI could. |
| `ComputeReduction` | How a workgroup combines its threads' values: `'subgroups'` or the `'workgroup'` memory fallback. |

## Every export of `@pmndrs/gi/ddgi`

Every name `@pmndrs/gi/ddgi` exports: DDGI, the first technique on the platform. It runs on a platform from `@pmndrs/gi/core` (`gi.addTechnique(new DDGITechnique(settings))`).

### DDGI

| Name | What it is |
| --- | --- |
| `DDGITechnique` | DDGI. `new DDGITechnique(settings)`, then `settings` (live), `field`, `counters`, `debugViews`, `shading`, `setGroupWeight`, `setEnvironmentWeight`, `resetHistory`, `resetProbes`, `saveField`, `loadField`. |
| `ProbeResetRequest` | What `DDGITechnique.resetProbes` takes: `{ offsets?: boolean; states?: boolean }`, each false unless given ([Resetting offsets and states](#resetting-offsets-and-states-ddgi)). |
| `DDGISettings` | Every DDGI setting. Most are read every frame. The volumes, tile sizes, `irradianceStorage`, `atlasPacking`, `maxProbesPerFrame`, `lightGroups.count` and `sunLayer` need a new `prepare`. |
| `DDGISettings.atlasPacking`, `AtlasPacking` | How several volumes share the atlases' tiles. It is an experiment, **off by default**. `'layer-per-row'` (the default): each probe row of a volume is one atlas layer, as large as the largest volume's footprint, so a smaller volume leaves part of every layer empty. `'tile-pool'`: every probe takes the next tile in probe order, so only the last layer can be partly empty. Each shading read then finds its probe's tile with a few more operations and one more volume-table read per volume. DDGI's shaders are built for the packing at `prepare`, so the default pays nothing for the pool. A `prepare` that changes it changes `ddgi.shading.version` (4 for a layer per row, 5 for the pool), and hosts rebuild their shaders. With one volume, or volumes of the same footprint, the two are the same layout. At most 2^20 probes with `'tile-pool'`. |
| `DDGISettings.probeResting` | Resting probes, live, **on by default** ([Resting probes](#resting-probes-ddgi)). |
| `DDGISettingsInput` | What the constructor takes: a `volume` or `volumes`, and any other settings. |
| `DDGILightGroups` | The type of `DDGISettings.lightGroups`: how many groups get a layer of their own (a new `prepare` when it changes), and their live weights. |
| `DDGIVolumeSettings` | One box of probes: `center`, `size`, `spacing`, `priority`, `follow`, and `rotation` ([A turned volume](#a-turned-volume)). |
| `Quaternion`, `IDENTITY_ROTATION` | A volume's `rotation`: a unit quaternion `[x, y, z, w]`, and the no-turn one `[0, 0, 0, 1]`. |
| `rotateVector(rotation, v)`, `inverseRotateVector(rotation, v)`, `isIdentityRotation(rotation)` | Turn a vector from a volume's own frame into world space and back (the shaders' `ddgiRotate`, in double precision), and tell whether a rotation is no turn at all. |
| `DEFAULT_DDGI_SETTINGS` | The defaults (the `high` preset). |
| `DEFAULT_WARM_UP_PASSES`, `DEFAULT_WARM_UP_MAX_SECONDS`, `DEFAULT_WARM_UP_MIN_PASSES` | The warm-up's defaults: 16 passes over every probe, stopping after 8 s, but not before 2. |
| `DDGIField` | What `ddgi.field` gives test tools: the textures, the volume table, and each volume's grid. |
| `probeGrid(volume)`, `ProbeGrid` | The probe grid a volume setting describes: counts, origin, spacing. |
| `PROBE_STATE`, `PROBE_STATE_LABELS` | Probe states (active, off inside geometry, off with no surface nearby, not updated yet) and their names. |
| `PROBE_HISTORY_WORD`, `PROBE_HISTORY_WORDS` | The layout of each probe's history record, for tools that read it. |
| `DistanceFormat` | The distance texture's format: `'rg16float'` with `texture-formats-tier1`, otherwise `'rgba16float'`. |
| `IrradianceFormat` | The irradiance texture's format (`DDGISettings.irradianceStorage`): `'rgba16float'` (the default), or `'rgb10a2unorm'`, which is half the memory. The second needs `texture-formats-tier1`, and otherwise falls back to `'rgba16float'` with a warning. `field.layout.irradianceFormat` says which one a field has. |
| `encodeIrradiance10Bit(E)`, `decodeIrradiance10Bit(stored)`, `IRRADIANCE_10BIT_RANGE`, `IRRADIANCE_ENCODING_GAMMA` | The `'rgb10a2unorm'` atlas's encoding, (E / 64)^(1 / 5), for tools that read its texels. Light above 64 clips. Decode each texel before filtering: the decode is curved, so filtering encoded values reads low. |

### Reading DDGI while shading

| Name | What it is |
| --- | --- |
| `DDGIShadingModule` | DDGI's shading module (`ddgi.shading`). |
| `DDGI_SHADING_PARAMETER_NAMES` | The names of DDGI's shading parameters. |
| `DDGI_SHADING_ENTRY_POINTS` | The names of the contract's entry points in DDGI's WGSL (`ddgiShadingIrradiance`, `ddgiShadingCoverage`, `ddgiShadingDebugColor`). `ddgi.shading.entryPoints` is this object. |
| `ddgiSampleWgsl(atlasPacking)`, `DDGI_SAMPLE_WGSL` | The one WGSL function that samples DDGI's field, for engine-free test views. It is built for one atlas packing (pass `ddgi.field.atlasPacking`). `DDGI_SAMPLE_WGSL` is the default packing's. |
| `DDGI_DEBUG_VIEW` | DDGI's debug view ids: `points`, `giOnly`, `coverage`, `probeStates`. |
| `DDGI_PROBE_IRRADIANCE_FUNCTION` | `'ddgiShadingProbeIrradiance'`, the shading-module function the `points` view names for each probe's own light. |
| `DDGI_DEBUG_COLORS` | The colours its debug views use, for checks. |

### Quality presets

| Name | What it is |
| --- | --- |
| `ddgiPreset(name)` | A preset as plain data: `ddgi` settings, `budget`, `textureLayerSize`, `probeSpacing` ([Quality presets](#quality-presets)). |
| `recommendPreset(adapterInfo, limits, hints?)` | Which preset to start from on this GPU. Advice only. |
| `DDGI_PRESET_NAMES`, `isDDGIPresetName(value)` | The names, and a check that a string is one. |
| `DDGIPreset`, `DDGIPresetName`, `DDGIPresetSettings` | A preset, its name, and the DDGI settings it sets. |
| `PresetAdapterInfo`, `PresetAdapterLimits`, `RecommendPresetHints` | What `recommendPreset` reads: the adapter's info and limits, and optional hints (`mobile`, `cpuCores`). |

### The spherical-harmonics export

| Name | What it is |
| --- | --- |
| `exportIrradianceSH(technique, options?)` | One volume of the field as L2 spherical harmonics ([Exporting the field](#exporting-the-field-as-spherical-harmonics)). |
| `ExportIrradianceSHOptions`, `IrradianceSHGrid` | Its options (`volume`, `fillInactiveProbes`) and its result. |
| `projectIrradianceToSH`, `fillInactiveProbes`, `l2ShBasis`, `l2CosineLobe`, `shProjectionDirections` | Its pieces, on the CPU. |
| `EXPORT_SH_DIRECTIONS`, `L2_SH_COEFFICIENTS`, `L2_SH_FLOATS_PER_PROBE` | 1,024 directions per probe, 9 coefficients, 27 floats per probe. |

### Saved bakes

| Name | What it is |
| --- | --- |
| `LoadFieldOptions`, `LoadedField` | `DDGITechnique.loadField`'s options (`ifSceneChanged`: `load stale` or `refuse`) and what it returns (`stale`, `changedParts`, `savedAt`, `library`) ([Saved bakes](#saved-bakes-ddgi)). |
| `SavedFieldError`, `SavedFieldProblem` | The error a refused file throws, and its `problem`: `not a saved field`, `format version`, `layout` or `scene changed`. |
| `SAVED_FIELD_FORMAT_VERSION` | The newest `.ddgibake` format version this code writes and reads (3). It reads versions 1 to 3, and writes the oldest one that holds the field. |
| `decodeSavedField`, `SavedFieldHeader`, `SavedFieldLayout` | Reads a file's header and sections without a GPU (to show what a bake holds), and the header's types: the layout that must match, the fingerprint, the camera windows. |

## Design notes

How the platform is built, and why. You don't need this to use the library. It matters if you write an adapter or a technique.

### The picture

```
 host app / engine                      platform (engine-free)                   techniques
 ─────────────────                      ──────────────────────                   ──────────
 GPUDevice ───────────────────────────▶ createGI(device)
 adapter mirrors scene ── handles ────▶ scene: meshes, materials, instances,
                                        lights, environment  ──▶ GPU scene copy ─┐
                                        queries: rays (BVH)  ◀────────────────────┤ DDGI
 each frame: encode(encoder, frame) ──▶ uploads, BVH top level, refits ──────────▶│ (later: voxels,
                                        budget → work units                       │  surfels, ...)
 renderer shades with ◀── shading module (WGSL + textures + vec4 uniforms) ◀──────┘
```

The host owns the device, the scene and the frame. The platform keeps its own simplified copy of the scene and records its GPU work into the host's command encoder. Techniques see only the platform. They never see the host.

### The files

| File | What it defines |
| --- | --- |
| `platform.ts` | `GIPlatform`, the object a host talks to, and its options. `GIPlatformModule` declares `createGI`, `requiredLimits`, `optionalFeatures` and `isSupported`, which `gi-platform.ts` and `device-requirements.ts` implement. |
| `scene.ts` | `SceneApi`: create, update and destroy meshes, textures, materials, instances and lights, and set the environment. Light units. |
| `handles.ts`, `math.ts` | Opaque handles. Plain vectors, colors, matrices and boxes. |
| `frame.ts` | The per-frame input: time, the budget, the camera and, optionally, the screen buffers. |
| `scene-copy.ts` | What techniques can read about the scene, and `SceneChanges` (what moved since the last frame). |
| `queries.ts` | Scene queries. There is one backend, `rays`, which offers closest-hit and any-hit in WGSL. |
| `shade.ts` | Hit shading: the surface at a hit, direct light with shadows, and sky. Also the "bounce source" idea. |
| `technique.ts` | `GITechnique`, the contract a GI method implements, and the `TechniqueContext` it receives. |
| `shading-module.ts` | `ShadingModule`, what a renderer reads while shading pixels. |
| `wgsl.ts` | How WGSL pieces and their bindings are combined into compute kernels. |
| `stats.ts`, `timing.ts` | Stats, memory, GPU pass timings and debug views. |
| `errors.ts` | `GINotReadyError` and `GILimitError`. |

### Design choices, and why

- **Four material ideas.** These are albedo (colour and/or texture), emission, alpha, and whether the surface blocks light. Metalness scales the albedo, and opacity and an alpha mode shape the alpha. `doubleSided` is there too, because back-face hits are how probes learn they sit inside a wall. Everything else about an engine material is ignored. That keeps adapters small.
- **The platform always makes its own downsized copy of a texture** (a layer with mips in its texture store), so the host can free the source.
- **`contributesToGI`** is set per instance. Characters and small props still *receive* GI through the shading module, but rays ignore them, which is what shipping engines do.
- **Deforming meshes** keep their triangles. The host hands over new positions each frame (on the CPU or the GPU), and the BVH is refit on the GPU from them.
- **Lights use three.js's physical units.** Directional intensity is irradiance. Point and spot intensity is radiant intensity. Emission and sky are radiance. So the three adapter passes values straight through. `range` is required for point and spot lights. `range: 0` means "no limit", as in three.js (`distance = 0`): such a light is never culled, so it costs every probe. Light **group** membership (0 to 3) is scene data, so it lives on the light. Group *weights* belong to the technique.
- **Nothing recompiles.** Every table (meshes, instances, materials, lights) has a fixed capacity and grows by reallocating, never by changing shader code. `gi.stats.recompiles` counts the compute pipelines made while the platform is ready, so a host can see that it stays 0. The light table starts with room for 64 lights and doubles as it fills. Growing rebuilds bind groups, never pipelines.
- **Moves say how far they went.** A moved instance's two dirty regions (where it was, where it is) carry `moved` and its slot (`instance`), so a technique can size the change and follow the object.

### What techniques see

- **The scene copy** is read through WGSL accessor functions (`giInstanceTransform`, `giInstanceTriangle`, ...), so the table layouts can change without breaking techniques.
- **`SceneChanges`** lists the dirty world-space boxes since the last frame, with a reason: geometry, material or light. A moved object gives two boxes, where it was and where it is now. Changes with no useful box (the sun, the environment) are flagged as global. It also lists every changed light, with its **influence radius** on each side: where its irradiance, without three's range window, falls below 1/1,000 of the scene's reference (the brightest directional light's, or the brightest local light's at 1 m), capped by `range`. A light's box is that radius, so a light with `range: 0` is local, not global.
- **Scene queries are a backend, not a BVH.** The `rays` backend has `giTraceClosest(ray) -> GiHit` and `giTraceAny(ray) -> bool`. Techniques can call them inside their own kernels, or run a batch from buffers. A host could swap in another tracer that keeps the same WGSL signatures. Inline tracing is the default: DDGI traces, shades and accumulates in one kernel, so rays and hits never go to memory. `encodeBatch` is for techniques that want separate passes, and costs 2 more storage buffers. Its two kernels are compiled in `prepare`, only when an attached technique sets `requirements.rayBatches`. Otherwise `encodeBatch` throws. It never compiles on first use, so `stats.recompiles` stays 0.
- **Rays see materials.** `giTraceClosest` and `giTraceAny` let rays through see-through materials (`blocksLight: false`) and the back faces of single-sided ones, triangle by triangle, in every instance. They also pass a cutout where its alpha is below `alphaCutoff`, and a stochastic material with probability 1 − alpha.
- **Trees.** Each mesh has its own tree. The platform builds a top-level tree over the instances each frame. Trees come from `@pmndrs/bvh`. `RayQueries.building` is true until every mesh has its first tree: the GPU's (H-PLOC), or where the GPU gives none, the fallback builder's (tinybvh). The tree a mesh first gets is final. There is no second, refining phase. A deforming mesh's drift rebuild doesn't count.
- **Hit shading** is shared: `giSurfaceAt(ray, hit)`, `giSurfaceAtCone(ray, hit, spread)`, `giDirectIrradiance(surface, groupMask, random)`, `giSkyRadiance(direction)`. Direct light caps the number of shadowed lights per hit and picks the rest stochastically, so hit cost stays flat as the light count rises. `bounceAlbedoCap` exists so you can match native RTXGI (0.9) when comparing. Like native's, it caps the albedo of the bounce term only (`giBounceAlbedo`), not of direct light.
  - **Textures are read at the mip a ray cone's footprint covers.** `giSurfaceAtCone` takes the ray's `spread`, `sqrt(4π / rays per sphere)`. DDGI passes it from `raysPerProbe`. `giSurfaceAt` uses 0.22 (256 rays).
  - **Direct light can be deferred to one platform pass.** A tracing kernel keeps its rays' results in a `RayScratch` from `direct.createScratch` and puts each hit a light can reach on a work list. `direct.encode` then runs `gi/direct` over the list in one pass, timed as `<technique>/gi-direct`, so it counts towards that technique's budget. The list is filled with subgroups first, and one atomic per hit is the declared fallback. `gi/direct` adds `albedo / π × direct` to the radiance.
  - **Light groups and the sun layer** reach direct light as result layers (`createScratch` takes `layers`, 1 to 8). `DirectLightFrame.groupLayers` names the layer each group goes into, and `DirectLightFrame.sunLayer` names one for the sun at a white reference.
- **The sky** is baked into a 256 × 128 radiance map for rays that miss. The sky's harmonics are integrated over that map: irradiance SH (bands 0, 1, 2, 4) for `giSkyIrradiance`, and radiance SH (bands 0 to 2) for techniques that follow the sky's shape. A `procedural` sky is evaluated on the GPU (see [Time of day](#time-of-day-the-sky-and-the-sun-layer)). Other sources are baked again on every `setEnvironment`. `HitShading.skyChange` gives kernels the radiance SH now and when the techniques were last handed an environment change, so a technique can size a sky change on the GPU. The `equirect` layout has the nadir at memory row 0 and u = 0 at −X, as three's `equirectUV`. A cube map uses WebGPU's faces with the direction unchanged. (three r187 looks cubes up at (−x, y, z), so the three adapter mirrors them.)
- **Bounce light comes from a bounce source,** which is any technique's shading module. For DDGI it's its own previous field (unlimited bounces). For a stacked technique it's the fallback technique below it (`setFallback(technique, fallback)`). The fallback is encoded first.
- **Or from another technique's surface light lookup.** A technique that traces rays and lights their hits directly can ask a world-space cache for the rest: "what indirect light does the surface I hit reflect toward me?". The host names the cache with `gi.setSurfaceLightSource(technique, cache)`. The platform prepares and encodes the cache first, and the technique reads `context.surfaceLight` (null when the cache offers none). Loops through either kind of stacking are refused, and a technique that is another's source can't be removed until it is unnamed. Unlike a shading module, a lookup is compute-only and binds the provider's storage buffers directly, which the technique counts against its storage-buffer limit. A lookup is a new object whenever its provider is prepared again, so rebuild what was made from the old one. The radiance cache offers its hash grid's indirect light when prepared with `useMultibounce` (the default). With SHaRC, or without the multibounce, it offers none.
- **The budget** is split evenly between stacked techniques. Each share becomes units using that technique's measured `msPerUnit`. A technique may add `minUnitsPerFrame(rate)`, the fewest units it wants per frame given the host's frame rate and the calibrated batch (`WorkFloorRate`). It wins over the millisecond ceiling, and `budget.units` caps it.

### Building kernels, and the binding budget

WGSL has no imports, so every service hands over a `WgslModule`: some source text plus a list of the resources it binds.

**Why the platform's modules share one bind group.** A default WebGPU device allows only **4 bind groups** per pipeline. A DDGI trace kernel uses the scene copy, the ray queries, hit shading, a bounce source and its own data. That's five sources. So the kernel builder packs every platform module into group 0, numbering the bindings consecutively, and the technique gets groups 1 to 3. Modules also report how many storage buffers they use, because a default device allows only **8 per shader stage**. The builder throws a clear `GILimitError` instead of letting the pipeline fail to compile. A technique's `requirements.limits` can ask for more than the default. Then `prepare` throws a `GILimitError` naming the first declared limit the device is below, before it compiles anything.

What the platform's pieces cost, in storage buffers: inline ray tracing binds 3 (top level, nodes, triangles), and the scene copy adds 2, because the tracer reads its material tables. A batch kernel binds 7 of 8. Hit shading binds none: it reads the texture store, the sky map and the light grid's picks as textures. That leaves a DDGI trace kernel about 3 storage buffers of its own, though DDGI mostly needs textures. If it is too tight, `requiredLimits` asks for more where the adapter has them (most desktop adapters allow 10 or more).

Every platform WGSL name starts with `gi` or `Gi`, so modules don't collide.

### The shading module (the engine seam)

The shading module is what an engine reads while it shades pixels. Two engine facts shape it:

1. **Only textures, samplers and a few `vec4f` uniforms.** three r187 can bind our `GPUTexture` (`ExternalTexture`) but not our buffers, and compatibility-mode devices may allow no storage buffers in fragment shaders. So anything a pixel reads is a texture. Lookup tables, such as the list of probe volumes, are stored as small `rgba32float` textures. That keeps the uniform count fixed however many volumes there are.
2. **Resources are function parameters, not globals.** three's `wgslFn` and Babylon's material plugins each declare resources their own way. So the core's WGSL functions take every resource as an argument, in the order the module lists them. Each adapter declares the resources its own way and calls through. A plain WebGPU renderer that wants globals gets them from `globalsCode(group)`, which writes the `@group/@binding` lines and wrapper functions.

The functions are:

- **Names.** `giIrradiance`, `giCoverage` and `giDebugColor` below are the contract's names for the entry points. In its WGSL, each technique gives them names of its own, listed in `entryPoints` (`{ irradiance, coverage, debugColor }`; DDGI: `ddgiShadingIrradiance`, `ddgiShadingCoverage`, `ddgiShadingDebugColor`; the radiance cache: `rcShading…`). A host calls `shading.entryPoints.irradiance`, never a fixed name. Two rules make several modules fit in one shader (two GI lights in one scene pass, two composites in one node graph):
  - Every module-scope name in `code` starts with the technique's own prefix.
  - Two modules of one technique with the same `version` publish the same `code` string. A host with two platforms of that technique declares it once and calls it with each platform's resources.
  - `globalsCode`'s wrappers keep the contract's names in every technique (`giIrradianceAt`, ...), so a shader that binds globals holds one module.
- `giIrradiance(position, normal, viewDirection, screenUV, ...)` returns irradiance E. The renderer applies albedo/π.
- `giCoverage(position, normal, ...)` returns 0 to 1. Renderers fade to their environment light where this is low. Both engines we tested add their environment's diffuse on top of ours unless told not to, so an adapter scales the environment's diffuse by `1 − coverage`.
- `provides.worldSpaceIrradiance` says `giIrradiance` answers at any world point from the position and normal alone, with `screenUV` unused (DDGI: true; the radiance cache: false). A technique that reads another as its bounce source in compute (the radiance cache's `secondBounce`) requires it.
- `giRadiance(position, direction, roughness, ...)` is optional. DDGI doesn't provide it (`provides.radiance` is false). See [Known limits](#known-limits).
- `giDebugColor(position, normal, view, screenUV, ...)` drives the debug views. It takes the pixel's screen position (0 to 1, top left 0), so a screen-space technique can draw its views by the pixel's place. `globalsCode` writes `giDebugColorAt(position, normal, view, screenUV)`. DDGI's module takes the argument and ignores it.
- A technique may add its own functions. DDGI's `ddgiShadingProbeIrradiance(point, direction, ...)` (`giProbeIrradianceAt` among the globals) returns the irradiance one probe holds for a surface facing `direction`, from that probe's tile alone (`point` is its index in the `points` debug view). The `points` view names it in `irradianceFunction`, so an adapter can shade each probe's sphere by its own light, RTXGI's standard probe view.

`screenUV` is there for screen-space techniques. DDGI ignores it.

**Notes for adapter authors:**

- A `sampler` parameter names the texture it belongs to and is called `<texture>Sampler`. three's `wgslFn` feeds a sampler from a texture node, using that texture's filter and wrap settings. Babylon automatically binds a sampler named `<texture>Sampler` to that texture.
- Toggle GI by setting its light's intensity to 0. Removing the light recompiles materials (in three, 1 to 2 new render pipelines per material, and the same again when you add it back).
- three's 3D `ExternalTexture` needs `is3DTexture = true`. Babylon is left-handed, so its adapter flips z in the call. `screenUV` needs a viewport uniform from the adapter.
- The host owns the device, even when the engine insists on making it. three takes yours (`new WebGPURenderer({ device })`) with raised limits. Babylon always makes its own device, so an adapter for it passes the platform's limits through `deviceDescriptor` and hands `engine._device` to the core. Babylon also destroys its device on `dispose()` and makes a new one after device loss. That fits the same rule: on device loss, make the platform again on the new device.
- **Metals bounce no diffuse light.** GI albedo is base colour × (1 − metalness). Every adapter needs this rule. Without it, a metal bounces light like paint.

### Checking the contract against other techniques

To check that the contract isn't shaped only for DDGI, two other GI techniques were walked through it on paper.

**A voxel GI technique** (like three's VXGI: voxelize the scene, inject direct light into the voxels, cone-trace for indirect light):

| Step | What it uses | Fits? |
| --- | --- | --- |
| Voxelize the scene | Loops over `giInstanceTriangle` from the scene copy in a compute kernel. No rasterizer and no engine involved. | Yes |
| Re-voxelize after changes | `SceneChanges.regions` with reason `geometry`: re-voxelize only the bricks those boxes touch. | Yes. This is cheaper than three's VXGI, which re-voxelizes everything. |
| Inject direct light | Builds a `GiSurface` per surface voxel and calls `giDirectIrradiance`. Shadow rays come from `giTraceAny`. No engine shadow maps needed. | Yes |
| Multiple bounces | Uses its own previous voxel radiance as its bounce source. | Yes |
| Light groups | Passes `groupMask` to direct light, one voxel radiance layer per group. | Yes, if memory allows |
| Show it | The shading module samples 3D textures (`dimension: '3d'`) at chosen mip levels for cone tracing. | Yes |
| Cheaper gather at half resolution | Cone-traces in `encodeScreen` into a screen texture, then the shading module reads it by `screenUV`. | Yes (`encodeScreen`, `FrameScreen` and `screenUV`) |

Two limits came out of it. Anisotropic voxels want 6 3D textures, which is why a shading module should use at most 6 textures. And if a second technique wants voxels, voxelization should move into a `voxels` query backend (`QueryKind` already reserves the name).

**A surfel GI technique** (like EA's GIBS: spawn surfels on visible surfaces, trace rays from them, gather per pixel from nearby surfels):

| Step | What it uses | Fits? |
| --- | --- | --- |
| Spawn surfels where the screen lacks coverage | Needs depth and normals every frame: `FrameScreen` plus the `encodeScreen` stage, with `requirements.screen`. | Yes |
| Attach surfels to objects so they move along | Needs to know which instance covers each pixel: the optional `FrameScreen.instance` (`r32uint`). It stores instance plus local position and uses `giInstanceTransform`. Only techniques that need it ask, because it is extra adapter work. | Yes |
| Trace rays from surfels | `giTraceClosest`, `giSurfaceAt`, `giDirectIrradiance`. | Yes |
| Bounces, and rays that leave surfel coverage | Uses DDGI as the fallback (`setFallback(surfels, ddgi)`), and DDGI is encoded first. | Yes |
| Per-pixel gather | Surfels live in buffers with a hash grid, and fragments can't read buffers in three. So the gather happens in `encodeScreen` into a screen texture, which the shading module reads by `screenUV`. | Yes |
| Upscaler | The screen pass runs at render resolution and can reuse the upscaler's motion vectors (`FrameScreen.velocity`). | Yes |

The screen buffers come out of three through `screenInputs(scenePass, threeGI)`. It adds the outputs to the host's own MRT scene pass and runs `encodeScreen` after that pass and before the node that reads the result ([three.md, "Screen inputs"](three.md#screen-inputs-screeninputsscenepass-threegi-options)). No pre-pass is needed, and three's targets are handed over without a copy through one version-pinned backend read.

### Writing a technique

A technique implements `GITechnique`. The platform gives it a `TechniqueContext` when it is attached (the device, the scene copy, queries, hit shading, the kernel builder, the timer, and a fallback or surface light source when the host stacked one under it). A technique never sees the host.

- A technique declares what it needs in `requirements`: query kinds, ray batches, screen channels, a fallback, and device limits above the defaults.
- A technique that reads a screen channel the host doesn't draw fails clearly: `encodeScreen` throws, naming the technique and the channel, unless the channel is only `'preferred'`.
- Each frame, `encode` receives the camera, the scene changes and its share of the budget. It may return the units it really used.
- It exposes a `shading` module (`ShadingModule`) for renderers, plus `settings` and `debugViews`.
