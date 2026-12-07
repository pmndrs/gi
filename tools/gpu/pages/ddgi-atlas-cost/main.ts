/**
 * Issue #10's owed timing (PR #233, the probe atlas as a tile pool): what a
 * probe's tile lookup costs DDGI's own passes and a renderer's shading.
 *
 * #233 sends every pass's tile lookup through one WGSL function,
 * `ddgiAtlasTile` (packages/ddgi/src/wgsl/sample.ts). The default
 * (`atlasPacking: 'layer-per-row'`) gained one uniform branch there; the pool
 * (`'tile-pool'`) adds about ten integer and float operations per lookup. So
 * two comparisons, both run by hand (bench/results/README.md says how):
 * - the default path before and after #233: this page on aba82a45 and on
 *   59216091, `VITE_DDGI_ATLAS_PACKING` unset;
 * - the pool against the default on the same commit:
 *   `VITE_DDGI_ATLAS_PACKING=tile-pool` against unset.
 * The page itself only measures; it judges nothing.
 *
 * Two setups (`VITE_DDGI_ATLAS_SETUPS`, default both), each its own load of
 * Sponza through the three adapter, as the viewer loads it (`startViewerScene`):
 * - `sponza`: the manifest's 1 m volume alone (19,425 probes). With one
 *   volume the pool's slots are the default's, so this shows the lookup's
 *   arithmetic alone;
 * - `curtains`: X3's setup, the curtains' finer volume (curtain-volume.ts,
 *   35,280 probes) nested in the 1 m one: where the pool saves 50 MB.
 *
 * Per setup:
 * 1. **The update.** A short fill (WARM_PASSES passes over every probe at
 *    WARM_BATCH a frame), then UPDATE_FRAMES frames at each batch in
 *    UPDATE_BATCHES, GPU-bound (two frames in flight), through the
 *    platform's timer: the median GPU ms of every `ddgi/*` pass, and of
 *    their sum per frame. Kept short: the RTX 3060 Laptop throttles after
 *    about 20 s of load, and only a VALID run counts (NOTES).
 * 2. **The shading.** Each manifest bookmark's surfaces at 2560 × 1440,
 *    traced once through the platform's rays, then shaded by a compute
 *    kernel making a renderer's per-pixel calls through the module's
 *    globals (`giIrradianceAt` and `giCoverageAt`, as three's per-fragment
 *    path asks for both; the same kernel `ddgi-volumes` times). Beside it the
 *    same kernel returning a constant, interleaved pass by pass in one
 *    submit so clock drift hits both alike (`ddgi-shading-timing`'s
 *    BatchTimer): the lookup's own cost is the difference of the medians.
 *
 * Manual (needs the Sponza download). Run it under the bench lock, with the
 * variants interleaved in one hold:
 *   node tools/reference/bench-lock.ts run --what "atlas cost" -- pnpm test:gpu --gpu nvidia --filter ddgi-atlas-cost --json <file>
 */

import { CURTAIN_VOLUME } from '../../../../examples/together/x3-courtyard-balls/curtain-volume.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import type { ShadingModule } from '../../../../packages/core/src/platform/contract/shading-module.ts';
import type { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { DDGISettingsInput, DDGIVolumeSettings } from '../../../../packages/ddgi/src/settings.ts';
import type { CameraBookmark } from '../../../../scenes/src/manifest.ts';
import { assert } from '../../client.ts';
import { startViewerScene, yieldToCallbacks, type ViewerScene } from '../ddgi-shared/viewer-scene.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';

const env = import.meta.env as Record<string, unknown>;

type SetupName = 'sponza' | 'curtains';
const SETUP_NAMES: readonly SetupName[] = ['sponza', 'curtains'];
const SETUPS: SetupName[] =
    typeof env.VITE_DDGI_ATLAS_SETUPS === 'string' && env.VITE_DDGI_ATLAS_SETUPS.trim() !== ''
        ? env.VITE_DDGI_ATLAS_SETUPS.split(',').map((name) => {
              const trimmed = name.trim();
              if (!SETUP_NAMES.includes(trimmed as SetupName)) throw new Error(`VITE_DDGI_ATLAS_SETUPS: '${trimmed}' is neither sponza nor curtains`);
              return trimmed as SetupName;
          })
        : [...SETUP_NAMES];

/**
 * The packing asked for. Unset: no `atlasPacking` key at all, so the page
 * also runs on commits from before the setting (#233's base), where the key
 * would mean nothing.
 */
const PACKING = typeof env.VITE_DDGI_ATLAS_PACKING === 'string' && env.VITE_DDGI_ATLAS_PACKING !== '' ? env.VITE_DDGI_ATLAS_PACKING : null;
if (PACKING !== null && PACKING !== 'layer-per-row' && PACKING !== 'tile-pool') throw new Error(`VITE_DDGI_ATLAS_PACKING is "${PACKING}"; use layer-per-row or tile-pool`);

const SCENE_ID = 'sponza';

/** The fill before timing: passes over every probe, so the trace's bounce reads a lit field. */
const WARM_BATCH = 4096;
const WARM_PASSES = 2;
/** Fixed batches timed; frames each. */
const UPDATE_BATCHES = [512, 2048] as const;
/**
 * Kept short: in the RTX 3060 Laptop's high clock state (1,500-1,600 MHz under load) a run with 90
 * frames a batch and 8 shading submits took the card from 54 C to 87 C and throttled (issue #10's
 * quiet runs, 2026-12-07); 60 frames and 4 submits load it for about half as long.
 */
const UPDATE_FRAMES = 60;
const FRAMES_IN_FLIGHT = 2;
const UPDATE_PASS_PREFIX = 'ddgi/';

/** The shading view: the size ddgi-shading-timing and ddgi-volumes time at. */
const SHADE_WIDTH = 2560;
const SHADE_HEIGHT = 1440;
/** Passes of each kernel per submit, and submits (the first SHADE_WARM_BATCHES untimed). */
const SHADE_PASSES_PER_BATCH = 16;
const SHADE_WARM_BATCHES = 1;
const SHADE_BATCHES = 4;

const NANOSECONDS_PER_MILLISECOND = 1e6;
const COMPUTE = GPUShaderStage.COMPUTE;
/** Two vec4s a pixel: the hit point (w: 1 on a hit) and the shading normal. */
const GBUFFER_VEC4S = 2;

type ComputeKernel = Awaited<ReturnType<GIPlatformImpl['kernels']['computeKernel']>>;

function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length === 0 ? Number.NaN : sorted[Math.floor(sorted.length / 2)];
}
function percentile(values: readonly number[], share: number): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length === 0 ? Number.NaN : sorted[Math.min(sorted.length - 1, Math.floor(share * sorted.length))];
}
const round = (value: number, digits = 4) => Number(value.toFixed(digits));

/** Every pass timing seen, by platform frame (the platform keeps only the newest timed frame's). */
class FrameTimings {
    readonly byFrame = new Map<number, Map<string, number>>();
    note(scene: ViewerScene): void {
        for (const pass of scene.platform.stats.passes) {
            if (pass.gpuMs === undefined || !(pass.gpuMs >= 0)) continue;
            let passes = this.byFrame.get(pass.frame);
            if (!passes) {
                passes = new Map();
                this.byFrame.set(pass.frame, passes);
            }
            passes.set(pass.name, pass.gpuMs);
        }
    }
    /** Each pass's times over frames [first, last], and the per-frame sum of the passes `select` picks. */
    collect(first: number, last: number, select: (name: string) => boolean): { byPass: Map<string, number[]>; sums: number[] } {
        const byPass = new Map<string, number[]>();
        const sums: number[] = [];
        for (let frame = first; frame <= last; frame++) {
            const passes = this.byFrame.get(frame);
            if (!passes) continue;
            let sum = 0;
            let any = false;
            for (const [name, ms] of passes) {
                if (!select(name)) continue;
                let list = byPass.get(name);
                if (!list) {
                    list = [];
                    byPass.set(name, list);
                }
                list.push(ms);
                sum += ms;
                any = true;
            }
            if (any) sums.push(sum);
        }
        return { byPass, sums };
    }
}

/** The camera as an explicit basis for the surfaces kernel, 80 bytes (as ddgi-volumes builds it). */
function cameraData(camera: CameraBookmark, width: number, height: number): ArrayBuffer {
    const subtract = (a: readonly number[], b: readonly number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const normalize = (v: readonly number[]) => {
        const length = Math.hypot(v[0], v[1], v[2]);
        return [v[0] / length, v[1] / length, v[2] / length];
    };
    const cross = (a: readonly number[], b: readonly number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const forward = normalize(subtract(camera.target, camera.position));
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    const data = new ArrayBuffer(80);
    new Float32Array(data).set([...camera.position, 0, ...forward, Math.tan((camera.fovYDeg * Math.PI) / 360), ...right, width / height, ...up, 0]);
    new Uint32Array(data, 64, 2).set([width, height]);
    return data;
}

/** The view's surfaces, traced once through the platform's rays (nothing moves). */
const SURFACES_WGSL = /* wgsl */ `
struct CostCamera {
    position: vec4f,
    forward: vec4f,   // xyz: unit forward; w: tan(fovY / 2)
    right: vec4f,     // xyz: unit right; w: width / height
    up: vec4f,
    size: vec4u,
}
@group(1) @binding(0) var<storage, read> costCamera: CostCamera;
@group(1) @binding(1) var<storage, read_write> costSurfaces: array<vec4f>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = costCamera.size.xy;
    if (any(id.xy >= size)) {
        return;
    }
    let ndc = vec2f((f32(id.x) + 0.5) / f32(size.x) * 2.0 - 1.0, 1.0 - (f32(id.y) + 0.5) / f32(size.y) * 2.0);
    let tanHalfFov = costCamera.forward.w;
    let direction = normalize(costCamera.forward.xyz + costCamera.right.xyz * ndc.x * tanHalfFov * costCamera.right.w + costCamera.up.xyz * ndc.y * tanHalfFov);
    let ray = GiRay(costCamera.position.xyz, 0.0, direction, 1.0e27);
    let hit = giTraceClosest(ray);
    let pixel = (id.y * size.x + id.x) * ${GBUFFER_VEC4S}u;
    if (hit.t < 0.0) {
        costSurfaces[pixel] = vec4f(0.0);
        costSurfaces[pixel + 1u] = vec4f(0.0);
        return;
    }
    let surface = giSurfaceAt(ray, hit);
    costSurfaces[pixel] = vec4f(surface.position, 1.0);
    costSurfaces[pixel + 1u] = vec4f(surface.normal, 0.0);
}
`;

/**
 * Two kernels with the same reads and writes: `shadeModule` makes the
 * renderer's per-pixel calls through the module's globals; `shadeFlat`
 * writes a constant in their place. The difference is the lookup.
 */
function shadingWgsl(shading: ShadingModule): string {
    return /* wgsl */ `
${shading.globalsCode(1)}
struct CostCamera {
    position: vec4f,
    forward: vec4f,
    right: vec4f,
    up: vec4f,
    size: vec4u,
}
@group(2) @binding(0) var<storage, read> costCamera: CostCamera;
@group(2) @binding(1) var<storage, read> costSurfaces: array<vec4f>;
@group(2) @binding(2) var<storage, read_write> costShaded: array<vec4f>;

@compute @workgroup_size(8, 8)
fn shadeModule(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= costCamera.size.xy)) {
        return;
    }
    let pixel = id.y * costCamera.size.x + id.x;
    let positionAndHit = costSurfaces[pixel * ${GBUFFER_VEC4S}u];
    var result = vec4f(0.0);
    if (positionAndHit.w > 0.5) {
        let normal = costSurfaces[pixel * ${GBUFFER_VEC4S}u + 1u].xyz;
        let viewDirection = normalize(positionAndHit.xyz - costCamera.position.xyz);
        let screenUV = (vec2f(id.xy) + 0.5) / vec2f(costCamera.size.xy);
        result = vec4f(giIrradianceAt(positionAndHit.xyz, normal, viewDirection, screenUV), giCoverageAt(positionAndHit.xyz, normal));
    }
    costShaded[pixel] = result;
}

@compute @workgroup_size(8, 8)
fn shadeFlat(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= costCamera.size.xy)) {
        return;
    }
    let pixel = id.y * costCamera.size.x + id.x;
    let positionAndHit = costSurfaces[pixel * ${GBUFFER_VEC4S}u];
    var result = vec4f(0.0);
    if (positionAndHit.w > 0.5) {
        let normal = costSurfaces[pixel * ${GBUFFER_VEC4S}u + 1u].xyz;
        // Reads what shadeModule reads, so only the lookup differs.
        result = vec4f(vec3f(0.5, 0.4, 0.2) + normal * 1.0e-9, 1.0);
    }
    costShaded[pixel] = result;
}
`;
}

/** The module's resources as globals at group 1, in parameter order (globalsCode's bindings). */
function moduleGroupLayout(shading: ShadingModule): GPUBindGroupLayoutDescriptor {
    const entries: GPUBindGroupLayoutEntry[] = [];
    for (const parameter of shading.parameters) {
        if (parameter.kind === 'texture') entries.push({ binding: entries.length, visibility: COMPUTE, texture: { sampleType: parameter.sampleType, viewDimension: parameter.dimension } });
        else if (parameter.kind === 'sampler') entries.push({ binding: entries.length, visibility: COMPUTE, sampler: { type: parameter.filtering === 'linear' ? 'filtering' : 'non-filtering' } });
    }
    assert(!shading.parameters.some((parameter) => parameter.kind === 'vec4f'), 'the DDGI module has vec4f parameters; this page binds textures and samplers only');
    return { label: 'ddgi-atlas-cost module', entries };
}

function moduleGroup(device: GPUDevice, layout: GPUBindGroupLayout, shading: ShadingModule): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = [];
    for (const parameter of shading.parameters) {
        if (parameter.kind === 'texture') {
            entries.push({ binding: entries.length, resource: parameter.texture().createView({ dimension: parameter.dimension }) });
        } else if (parameter.kind === 'sampler') {
            entries.push({
                binding: entries.length,
                resource: device.createSampler({ magFilter: parameter.filtering, minFilter: parameter.filtering, addressModeU: parameter.addressMode, addressModeV: parameter.addressMode }),
            });
        }
    }
    return device.createBindGroup({ layout, entries });
}

/** The shading kernels and one view's buffers. */
class ShadingCost {
    private constructor(
        private readonly device: GPUDevice,
        private readonly shading: ShadingModule,
        private readonly surfacesKernel: ComputeKernel,
        private readonly moduleKernel: ComputeKernel,
        private readonly flatKernel: ComputeKernel,
    ) {}

    static async create(device: GPUDevice, platform: GIPlatformImpl): Promise<ShadingCost> {
        const shading = platform.shading;
        assert(shading, 'the platform has no shading module');
        const surfacesKernel = await platform.kernels.computeKernel({
            label: 'ddgi-atlas-cost surfaces',
            modules: [platform.shade.module],
            code: SURFACES_WGSL,
            entryPoint: 'main',
            ownGroups: [
                {
                    label: 'ddgi-atlas-cost surfaces io',
                    entries: [
                        { binding: 0, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
                        { binding: 1, visibility: COMPUTE, buffer: { type: 'storage' } },
                    ],
                },
            ],
        });
        const code = shadingWgsl(shading);
        const ownGroups: GPUBindGroupLayoutDescriptor[] = [
            moduleGroupLayout(shading),
            {
                label: 'ddgi-atlas-cost shading io',
                entries: [
                    { binding: 0, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
                    { binding: 1, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
                    { binding: 2, visibility: COMPUTE, buffer: { type: 'storage' } },
                ],
            },
        ];
        const moduleKernel = await platform.kernels.computeKernel({ label: 'ddgi-atlas-cost shade module', modules: [], code, entryPoint: 'shadeModule', ownGroups });
        const flatKernel = await platform.kernels.computeKernel({ label: 'ddgi-atlas-cost shade flat', modules: [], code, entryPoint: 'shadeFlat', ownGroups });
        return new ShadingCost(device, shading, surfacesKernel, moduleKernel, flatKernel);
    }

    /**
     * One bookmark's surfaces, then both kernels timed: SHADE_BATCHES submits
     * of SHADE_PASSES_PER_BATCH passes of each, interleaved, so the GPU stays
     * busy and a clock change hits both alike. Returns each kernel's median
     * and the share of pixels that hit something.
     */
    async time(camera: CameraBookmark): Promise<{ moduleMs: number; flatMs: number; moduleP90Ms: number; flatP90Ms: number; passes: number; hitShare: number }> {
        const device = this.device;
        const width = SHADE_WIDTH;
        const height = SHADE_HEIGHT;
        const cameraBuffer = device.createBuffer({ label: 'ddgi-atlas-cost camera', size: 80, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(cameraBuffer, 0, cameraData(camera, width, height));
        const surfaces = device.createBuffer({ label: 'ddgi-atlas-cost surfaces', size: width * height * GBUFFER_VEC4S * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const shaded = device.createBuffer({ label: 'ddgi-atlas-cost shaded', size: width * height * 16, usage: GPUBufferUsage.STORAGE });
        const queries = SHADE_PASSES_PER_BATCH * 4;
        const querySet = device.createQuerySet({ type: 'timestamp', count: queries });
        const resolved = device.createBuffer({ size: queries * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        const readback = device.createBuffer({ size: queries * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        try {
            const groups = { x: Math.ceil(width / 8), y: Math.ceil(height / 8) };
            {
                const encoder = device.createCommandEncoder({ label: 'ddgi-atlas-cost surfaces' });
                const pass = encoder.beginComputePass();
                this.surfacesKernel.bind(pass);
                pass.setBindGroup(
                    1,
                    device.createBindGroup({
                        layout: this.surfacesKernel.ownLayouts[0],
                        entries: [
                            { binding: 0, resource: { buffer: cameraBuffer } },
                            { binding: 1, resource: { buffer: surfaces } },
                        ],
                    }),
                );
                pass.dispatchWorkgroups(groups.x, groups.y);
                pass.end();
                device.queue.submit([encoder.finish()]);
            }
            const hitShare = await this.hitShare(surfaces, width * height);
            const ioGroup = (kernel: ComputeKernel) =>
                device.createBindGroup({
                    layout: kernel.ownLayouts[1],
                    entries: [
                        { binding: 0, resource: { buffer: cameraBuffer } },
                        { binding: 1, resource: { buffer: surfaces } },
                        { binding: 2, resource: { buffer: shaded } },
                    ],
                });
            const bound = [this.moduleKernel, this.flatKernel].map((kernel) => ({ kernel, module: moduleGroup(device, kernel.ownLayouts[0], this.shading), io: ioGroup(kernel) }));
            const moduleMs: number[] = [];
            const flatMs: number[] = [];
            for (let batch = 0; batch < SHADE_WARM_BATCHES + SHADE_BATCHES; batch++) {
                const encoder = device.createCommandEncoder({ label: 'ddgi-atlas-cost shading' });
                for (let index = 0; index < SHADE_PASSES_PER_BATCH; index++) {
                    bound.forEach((entry, which) => {
                        const base = index * 4 + which * 2;
                        const pass = encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: base, endOfPassWriteIndex: base + 1 } });
                        entry.kernel.bind(pass);
                        pass.setBindGroup(1, entry.module);
                        pass.setBindGroup(2, entry.io);
                        pass.dispatchWorkgroups(groups.x, groups.y);
                        pass.end();
                    });
                }
                encoder.resolveQuerySet(querySet, 0, queries, resolved, 0);
                encoder.copyBufferToBuffer(resolved, 0, readback, 0, queries * 8);
                device.queue.submit([encoder.finish()]);
                await readback.mapAsync(GPUMapMode.READ);
                const stamps = new BigUint64Array(readback.getMappedRange().slice(0));
                readback.unmap();
                if (batch < SHADE_WARM_BATCHES) continue;
                for (let index = 0; index < SHADE_PASSES_PER_BATCH; index++) {
                    const base = index * 4;
                    // An end before its start (seen on Intel, NOTES) would wrap: keep only sane intervals.
                    if (stamps[base + 1] > stamps[base]) moduleMs.push(Number(stamps[base + 1] - stamps[base]) / NANOSECONDS_PER_MILLISECOND);
                    if (stamps[base + 3] > stamps[base + 2]) flatMs.push(Number(stamps[base + 3] - stamps[base + 2]) / NANOSECONDS_PER_MILLISECOND);
                }
            }
            return { moduleMs: median(moduleMs), flatMs: median(flatMs), moduleP90Ms: percentile(moduleMs, 0.9), flatP90Ms: percentile(flatMs, 0.9), passes: moduleMs.length, hitShare };
        } finally {
            cameraBuffer.destroy();
            surfaces.destroy();
            shaded.destroy();
            querySet.destroy();
            resolved.destroy();
            readback.destroy();
        }
    }

    /** The share of the view's pixels that hit a surface (read back once; sky pixels skip the lookup). */
    private async hitShare(surfaces: GPUBuffer, pixels: number): Promise<number> {
        const device = this.device;
        const bytes = pixels * GBUFFER_VEC4S * 16;
        const readback = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const encoder = device.createCommandEncoder({ label: 'ddgi-atlas-cost hits' });
        encoder.copyBufferToBuffer(surfaces, 0, readback, 0, bytes);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const values = new Float32Array(readback.getMappedRange());
        let hits = 0;
        for (let pixel = 0; pixel < pixels; pixel++) if (values[pixel * GBUFFER_VEC4S * 4 + 3] > 0.5) hits++;
        readback.unmap();
        readback.destroy();
        return hits / pixels;
    }
}

await runThreePage(async ({ device, data, log: logLine }) => {
    const log = (line: string): void => {
        logLine(line);
        console.log(line);
    };
    assert(device.features.has('timestamp-query'), 'this page times passes and needs timestamp-query');
    const manifest = loadAllManifests().find((entry) => entry.id === SCENE_ID);
    assert(manifest, `no manifest ${SCENE_ID}`);
    data.packingAsked = PACKING ?? 'unset (the default)';
    data.userAgent = navigator.userAgent;
    data.browserVersion = await fullBrowserVersion();
    const sceneVolume: DDGIVolumeSettings = { center: manifest.volume.center, size: manifest.volume.size, spacing: manifest.volume.probeSpacing };
    const results: Record<string, unknown> = {};
    data.setups = results;

    for (const setup of SETUPS) {
        const volumes: DDGIVolumeSettings[] = setup === 'curtains' ? [CURTAIN_VOLUME, sceneVolume] : [sceneVolume];
        // `volumes` wins over the `volume` startViewerScene sets (settings.ts); the packing only when asked for (PACKING says why).
        const settings = { volumes, ...(PACKING !== null ? { atlasPacking: PACKING } : {}) } as Omit<DDGISettingsInput, 'volume'>;
        const scene = await startViewerScene(device, manifest, { gpuTiming: true, label: `${SCENE_ID} ${setup}`, settings });
        try {
            const field = scene.ddgi.field;
            assert(field, 'DDGI has no field after prepare');
            // On commits before #233 the setting doesn't exist: report the packing as the default's.
            const packing = (scene.ddgi.settings as { atlasPacking?: string }).atlasPacking ?? 'layer-per-row (no setting)';
            if (PACKING !== null) assert(packing === PACKING, `asked for ${PACKING}, the technique has ${packing}`);
            const timings = new FrameTimings();
            const pending: Promise<void>[] = [];
            const run = async (frames: number, units: number): Promise<{ first: number; last: number }> => {
                const first = scene.platform.stats.frame + 1;
                for (let index = 0; index < frames; index++) {
                    scene.frame({ units }, 1 / 60);
                    timings.note(scene);
                    pending.push(device.queue.onSubmittedWorkDone());
                    if (pending.length >= FRAMES_IN_FLIGHT) await pending.shift();
                    await yieldToCallbacks();
                }
                await Promise.all(pending.splice(0));
                // Timings arrive a few frames late: frames with no work let the last ones land.
                for (let extra = 0; extra < 6; extra++) {
                    scene.frame({ paused: true }, 0);
                    timings.note(scene);
                    await device.queue.onSubmittedWorkDone();
                    await yieldToCallbacks();
                }
                return { first, last: first + frames - 1 };
            };

            // Every volume's probes (`scene.probeCount` is the first volume's grid alone).
            const probes = field.volumes.reduce((sum, volume) => sum + volume.grid.probeCount, 0);
            const warmFrames = Math.ceil((WARM_PASSES * probes) / WARM_BATCH);
            await run(warmFrames, WARM_BATCH);

            const update: Record<string, unknown> = {};
            for (const batch of UPDATE_BATCHES) {
                const range = await run(UPDATE_FRAMES, batch);
                const { byPass, sums } = timings.collect(range.first, range.last, (name) => name.startsWith(UPDATE_PASS_PREFIX));
                const passes: Record<string, number> = {};
                for (const [name, times] of [...byPass].sort(([a], [b]) => a.localeCompare(b))) passes[name] = round(median(times));
                update[String(batch)] = { updateMsMedian: round(median(sums)), updateMsP90: round(percentile(sums, 0.9)), timedFrames: sums.length, passes };
                log(
                    `${setup} (${packing}), ${batch} probes a frame: ddgi/* sum ${round(median(sums))} ms (p90 ${round(percentile(sums, 0.9))}, ${sums.length} frames); ` +
                        Object.entries(passes)
                            .map(([name, ms]) => `${name} ${ms}`)
                            .join(', '),
                );
            }

            const shadingCost = await ShadingCost.create(device, scene.platform);
            const shading: Record<string, unknown> = {};
            for (const camera of manifest.cameras) {
                const timed = await shadingCost.time(camera);
                const lookupMs = timed.moduleMs - timed.flatMs;
                shading[camera.name] = {
                    moduleMsMedian: round(timed.moduleMs),
                    moduleMsP90: round(timed.moduleP90Ms),
                    flatMsMedian: round(timed.flatMs),
                    flatMsP90: round(timed.flatP90Ms),
                    lookupMs: round(lookupMs),
                    passes: timed.passes,
                    hitShare: round(timed.hitShare, 3),
                };
                log(
                    `${setup} (${packing}), ${camera.name} at ${SHADE_WIDTH}x${SHADE_HEIGHT}: giIrradianceAt + giCoverageAt ${round(timed.moduleMs)} ms, constant ${round(timed.flatMs)} ms, ` +
                        `lookup ${round(lookupMs)} ms (${timed.passes} passes each, ${Math.round(timed.hitShare * 100)}% of pixels on a surface)`,
                );
            }

            results[setup] = {
                packing,
                probes,
                volumes: field.volumes.length,
                ddgiMemoryBytes: scene.ddgi.memoryBytes,
                warmFrames,
                update,
                shading,
            };
        } finally {
            scene.dispose();
        }
    }
});
