# @pmndrs/gi

[![npm](https://img.shields.io/npm/v/@pmndrs/gi?color=cb3837&label=npm)](https://www.npmjs.com/package/@pmndrs/gi) [![examples](https://img.shields.io/badge/examples-live-7dd3fc)](https://pmndrs.github.io/gi/) [![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Light that bounces, in real time, on the web.**

`@pmndrs/gi` adds diffuse global illumination to WebGPU scenes. Light from your lamps, the sun and the sky bounces off walls and floors, so a red wall tints the floor beside it and a room lit through a door is lit, not black. It keeps up as lights, objects and the sun move, within a few frames.

For three.js, it takes the place of three's `LightProbeGrid` in as many lines:

```ts
await volume.start(renderer, scene); // like probes.bake(renderer, scene), but it keeps updating
```

**▶ [See it live](https://pmndrs.github.io/gi/)**: small pages, each showing one feature, running in your browser.

![Cornell box lit by DDGI: the red and green walls bleed colour onto the floor, ceiling and boxes](docs/images/cornell-gi.jpg)

### What's in it

- **DDGI** (Dynamic Diffuse Global Illumination): a grid of probes that trace rays every frame. Each probe also keeps how far it can see, so light leaks far less through walls.
- **A radiance cache**, from AMD's GI-1.0: probes on the screen over a cache in world space. No volume to place; detail follows the camera. [Which to use](docs/guides/ddgi-or-radiance-cache.md).
- **Your scene as it is:** meshes (instanced, morphed, skinned), three's materials and textures, point, spot and directional lights, the sky. Changes are picked up on their own.
- **Quality presets** for slower GPUs, saved bakes, and an export to three's `LightProbeGrid`.

### Where it runs

Underneath it's plain WebGPU and WGSL with no engine in the shaders, plus a thin adapter per engine. One package, an import path per layer:

| Import | For |
| --- | --- |
| `@pmndrs/gi` (or `/three`) | three.js `WebGPURenderer` (r187): `DDGIVolume`, the `ddgi()` composite, the radiance cache's three.js inputs |
| `@pmndrs/gi/core` | The GI platform on your own `GPUDevice`: plain WebGPU, or an adapter for another engine |
| `@pmndrs/gi/ddgi` | DDGI, engine-free, on the platform from `/core` |
| `@pmndrs/gi/radiance-cache` | The radiance cache, engine-free, on the platform from `/core` |
| `@pmndrs/gi/radiance-cascades` | Split radiance cascades, an experiment ([live](https://pmndrs.github.io/gi/cascades/11-radiance-cascades/)) |

It needs a browser with WebGPU: Chrome and Edge 113 and later, Safari 26 and later. There is no WebGL fallback.

## Install

```bash
npm install @pmndrs/gi three
```

`three` is an optional peer dependency (`~0.187.0`), so a project that only imports `/core` and an engine-free technique doesn't install it. With TypeScript, add `@webgpu/types`.

The ray tracing comes from [`@pmndrs/bvh`](https://www.npmjs.com/package/@pmndrs/bvh), which installs with the package and builds its trees in web workers. Vite and webpack 5 production builds need no setup. Vite's dev server needs it left out of pre-bundling, or the trees are built more slowly on the main thread:

```js
// vite.config.js
export default { optimizeDeps: { exclude: ['@pmndrs/bvh'] } };
```

## Getting started with three.js

A room with a red and a green wall and one lamp, lit by GI. This is the whole page:

```ts
import * as THREE from 'three/webgpu';
import { createGIRenderer, DDGIVolume } from '@pmndrs/gi/three';

const { renderer } = await createGIRenderer(); // a WebGPURenderer on a device with the limits GI needs
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 100);
camera.position.set(0, 2.5, 8);

// A 6 × 5 × 6 m room, open at the front, and a lamp under the ceiling.
const scene = new THREE.Scene();
const addWall = (color: number, position: [number, number, number], rotation: [number, number, number]) => {
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshStandardMaterial({ color }));
    wall.position.set(...position);
    wall.rotation.set(...rotation);
    scene.add(wall);
};
addWall(0xcccccc, [0, 0, 0], [-Math.PI / 2, 0, 0]); // floor
addWall(0xcccccc, [0, 5, 0], [Math.PI / 2, 0, 0]); // ceiling
addWall(0xcccccc, [0, 2.5, -3], [0, 0, 0]); // back
addWall(0xff0000, [-3, 2.5, 0], [0, Math.PI / 2, 0]); // left, red
addWall(0x00ff00, [3, 2.5, 0], [0, -Math.PI / 2, 0]); // right, green
const lamp = new THREE.PointLight(0xffffff, 20);
lamp.position.set(0, 4.5, 0);
scene.add(lamp);

// The GI: a 6 × 5 × 6 m box of probes, 6 a side, like new LightProbeGrid(6, 5, 6, 6, 6, 6).
const volume = new DDGIVolume(6, 5, 6, 6, 6, 6);
volume.position.set(0, 2.5, 0);
scene.add(volume);
await volume.start(renderer, scene); // copies the scene and warms the probes up

renderer.setAnimationLoop(() => renderer.render(scene, camera)); // GI updates itself inside render
```

From here, move the lamp or change a wall's colour and the GI follows within a few frames; there is no per-frame GI call. For slower GPUs, one word sets the quality: `volume.start(renderer, scene, { preset: 'low' })`. If you make the renderer yourself, give it a device with `requiredLimits(adapter)` from `@pmndrs/gi/core`: three's default device caps storage buffers at 128 MiB, which large scenes outgrow.

| Integration | When |
| --- | --- |
| `new DDGIVolume(…)` and `start` | Any lit material takes GI per fragment, as with `LightProbeGrid`. ([example](examples/ddgi/01-hello/)) |
| `ddgi(scenePass, volume)` | On three's `RenderPipeline`: GI once per pixel, for dense scenes, with or without `@pmndrs/upscaler`. ([example](examples/ddgi/02-composite/)) |
| `RadianceCacheTechnique` with `ThreeGI` and `screenInputs` | The radiance cache, with no volume to place. ([example](examples/cache/c1-no-volume/)) |
| `createGI` from `@pmndrs/gi/core` | Your own `GPUDevice`, or another engine. ([example](examples/webgpu/hello/)) |

## Documentation

- [The three.js adapter](docs/api/three.md): `DDGIVolume`, the composite, every option, and what it does with your scene.
- [The platform API](docs/api/platform.md): `@pmndrs/gi/core` and `@pmndrs/gi/ddgi` on a bare `GPUDevice`.
- [The radiance cache](docs/api/radiance-cache.md): `@pmndrs/gi/radiance-cache` with three.js or without, every setting and its limits.
- [DDGI or the radiance cache](docs/guides/ddgi-or-radiance-cache.md): how the two differ, which to use, and how to stack them.
- [Writing an adapter](docs/guides/adapter.md): GI from plain WebGPU, or for another engine, step by step.
- [The examples](https://pmndrs.github.io/gi/) and [their source](examples/).
- [CHANGELOG.md](CHANGELOG.md): what each release contains.

## Status

A working prototype, not published to npm yet. Every feature in the [changelog](CHANGELOG.md) works end to end and passes a check on a real GPU; tuning is still to come.

- **Checked on:** an RTX 3060 Laptop GPU (Windows, Chrome), an Apple M5 Pro (macOS, Chrome) and an Intel UHD integrated GPU (Windows, Chrome). Safari and iOS haven't been run yet.
- **Slower GPUs:** pick a lower preset, or let `recommendPreset` (from `@pmndrs/gi/ddgi`) pick one from the adapter.
- **Not planned:** a WebGL fallback. GI gives indirect diffuse light only; three.js draws direct light, emission and reflections.

## Contributing

Bug reports, examples and pull requests are welcome. [Working on this repository](#working-on-this-repository) covers the dev loop, the GPU checks and how a release is cut.

## Credits

Built by [Dennis Smolek](https://github.com/DennisSmolek), to be maintained under the [Poimandres](https://github.com/pmndrs) collective.

- **DDGI** is implemented from the published papers: Majercik, Guertin, Nowrouzezahrai and McGuire, ["Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields"](https://jcgt.org/published/0008/02/01/) (JCGT, 2019), and Majercik, Marrs, Spjut and McGuire, ["Scaling Probe-Based Real-Time Dynamic Global Illumination for Production"](https://jcgt.org/published/0010/02/01/) (JCGT, 2021). NVIDIA's RTXGI-DDGI was the comparison it was checked against; none of its code is used.
- **The radiance cache** follows AMD's GI-1.0 and GI-1.2 (as in [Capsaicin](https://github.com/GPUOpen-LibrariesAndSDKs/Capsaicin)); [THIRD_PARTY.md](THIRD_PARTY.md) says what it takes.
- **Ray tracing** builds its trees with [tinybvh](https://github.com/jbikker/tinybvh) by Jacco Bikker (compiled to WebAssembly, and its H-PLOC builder ported to the GPU) and a GPU LBVH ported from AMD's [HIPRT](https://github.com/GPUOpen-LibrariesAndSDKs/HIPRT). Both MIT; their licence texts ship in the package.
- **[three.js](https://threejs.org)**: the adapter is shaped like its `LightProbeGrid`, and GI renders through its `WebGPURenderer` and TSL.
- **[@pmndrs/upscaler](https://github.com/pmndrs/upscaler)**: the sibling package this one's tooling and examples follow.

## License

MIT, see [LICENSE](LICENSE). The bundled tinybvh, Emscripten runtime and HIPRT code keep their own licences; the package's `THIRD_PARTY.md` lists them, with their texts in `licenses/`.

<!-- The npm package README ends here. Below: working on this repository. -->

## Working on this repository

Optional, once: `node tools/linked-siblings.ts --fetch` clones the sibling pmndrs/pathtracer next to this repository for the radiance cache's neural tail (`@pathtracer/mlp`, not on npm). Without it everything else works and the tail stays off ([docs/internal/HANDOFF-radiance-cache.md](docs/internal/HANDOFF-radiance-cache.md), "The GI denoiser and linked siblings").

```bash
pnpm install
pnpm dev             # the viewer: every test scene with GI, its debug views and settings
pnpm examples        # the examples site, at http://localhost:5203
pnpm lint && pnpm typecheck && pnpm test
pnpm build           # the package, into packages/gi/dist
pnpm verify:packed   # packs it and checks it as a user would get it
pnpm test:release    # runs the publish workflow's steps against throwaway repositories
pnpm test:gpu        # the GPU checks, in headless Chrome on a real GPU
```

The published package, `@pmndrs/gi`, is `packages/gi`; each of its subpaths re-exports private workspace packages, all bundled in: `core` (the engine-free platform, `/core`), `ddgi` (DDGI, `/ddgi`), `cache` (the radiance cache, `/radiance-cache`), `radiance-cascades` (Split RC, `/radiance-cascades`), `three` (the three.js layer every technique shares) and `ddgi-three` (DDGI's volume and LightProbeGrid export; with `three`, `.` and `/three`), plus `bvh`. Each folder under `packages/` is one package, named `@pmndrs/gi-<folder>` ([docs/DECISIONS.md](docs/DECISIONS.md), 2026-11-27 and 2026-11-28). [docs/internal/releasing.md](docs/internal/releasing.md) says how a release is cut, and what CI checks and doesn't.

The Split Radiance Cascades experiment has its own [spec](docs/radiance-cascades/SPEC.md), [plan](docs/radiance-cascades/PLAN.md) and [research notes](research/radiance-cascades/README.md); its example is `/cascades/11-radiance-cascades/` under `pnpm examples`.

How the work is run:

- [SPEC.md](SPEC.md): what v1 is, how it's built, how we judge it, and the milestones.
- [PLAN.md](PLAN.md): build order, how agents work, and what "done" means for a task.
- [TASKS.md](TASKS.md) and [progress/](progress/README.md): the live task board and the running log, one file per entry ([PROGRESS.md](PROGRESS.md) holds the entries up to 2026-12-05).
- [docs/internal/](docs/internal/README.md): the maintainers' documents: one note per milestone, the design write-ups, plans, hand-offs and the release guide.
- [CLAUDE.md](CLAUDE.md): orientation for agents; [docs/notes/](docs/notes/README.md) and [docs/decisions/](docs/decisions/README.md): learned facts and settled choices, one file each (up to 2026-12-05: [docs/NOTES.md](docs/NOTES.md) and [docs/DECISIONS.md](docs/DECISIONS.md)).
- [docs/internal/AUDIT-2026-10-30.md](docs/internal/AUDIT-2026-10-30.md): why this is a fresh start. It reviews the earlier experiment in [DennisSmolek/ddgi](https://github.com/DennisSmolek/ddgi).
- [research/](research/): background notes carried over from that experiment.
- `native/rtxgi-ddgi`: NVIDIA's RTXGI-DDGI test harness (a fork), used only as an external comparison and timing tool. Its code is not part of this library.
