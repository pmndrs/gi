/**
 * DDGI's shared probe atlas as a tile pool (`DDGISettings.atlasPacking:
 * 'tile-pool'`, an experiment, off by default; volumes.ts, and
 * docs/internal/design/ddgi-atlas-packing.md, option 2), against the default
 * layer per row, on a real GPU.
 *
 * Two cases on two-room, each with the manifest's coarse volume (17 x 7 x 9
 * probes at 0.5 m) and a denser one of another footprint, so the two
 * packings put tiles in different places:
 * - **fixed volumes:** ddgi-volumes' "band across the room" (9 x 12 x 15 at
 *   0.25 m, priority 1), whose layers are 44% padding a layer per row;
 * - **a camera-following window** (9 x 6 x 9 at 0.25 m, priority 1) that the
 *   camera drags 2 m (8 planes) across the lit room in MOVE_FRAMES frames,
 *   so `ddgi/scroll` resets entering planes and reads probe states through
 *   the lookup too.
 *
 * Each case runs three times from scratch with the same frames (fixed
 * budget, 60 Hz clock, no timed warm-up): a layer per row, the tile pool,
 * and a layer per row again (how closely two runs of one packing agree).
 * Then:
 *
 * 1. **The lookup** (deterministic). The pool run's own atlases, read through
 *    the volume table by the pool's code (the shading module's), against the
 *    same texels copied tile by tile to where a layer per row keeps them (the
 *    CPU's `probeTile`) and read through a layer-per-row table by that
 *    packing's code (DDGI's shaders are built for one packing,
 *    `ddgiAtlasTileWgsl`). Two reads: the view shaded by `ddgiSampleVolumes`
 *    (irradiance, whose weights include the visibility test on the distance
 *    moments, and coverage), and every probe's own irradiance, distance
 *    moments and state in 7 directions (`ddgiProbeTile`, as sample, trace
 *    and blend find tiles), plus `giProbeIrradianceAt` (the points view's
 *    read). Equal within float tolerance (REPACK_*): only the bilinear
 *    lookups' coordinates round differently. A wrong tile reads another
 *    probe's light.
 * 2. **The update** (the passes that write: blend, write with its borders,
 *    scroll, compose and the rest). The pool run's view and probe reads
 *    against the first layer-per-row run's must be as close as the two
 *    layer-per-row runs are to each other, plus RUN_SLACK. For the window,
 *    the probe states right after the move too (read back through
 *    `probeDataTexelIndex`): a reset written to the wrong tile changes them.
 * 3. **Memory** (bytes from DDGI's own buffers, `memoryBytes`, after
 *    `prepare`) on the proposal's setups: X3's Sponza volume alone and with
 *    the curtains' volume (as shipped, and at 0.25 m on every axis), X2's
 *    default town and window, ddgi-camera-volume's Bistro volumes and the
 *    two ddgi-volumes cases. Only the boxes matter for memory, so each is
 *    prepared on two-room's scene. The pool must save exactly the atlas
 *    bytes its plan saves (`fieldBytes`), and leave under one layer of
 *    padding.
 *
 * Panels per case: the layer-per-row GI, the pool's, and their difference
 * 50x brighter.
 *
 *   VITE_DDGI_SETTLE=300 (frames after the move)
 */

import { assert, runGpuTest } from '../../client.ts';
import type { ShadingModule, ShadingParameter } from '../../../../packages/core/src/platform/contract/shading-module.ts';
import type { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { DDGIField } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { fieldBytes } from '../../../../packages/ddgi/src/layout.ts';
import type { DDGIVolumeSettings } from '../../../../packages/ddgi/src/settings.ts';
import { DDGI_SHADING_PARAMETER_NAMES, DDGIShadingModule } from '../../../../packages/ddgi/src/shading.ts';
import {
    planVolumes,
    probeDataTexelIndex,
    probeTile,
    volumeSettingsList,
    VOLUME_TABLE_FORMAT,
    VOLUME_TABLE_ROW_FLOATS,
    VOLUME_TABLE_TEXEL,
    VOLUME_TABLE_TEXELS,
    type AtlasPacking,
    type VolumePlan,
} from '../../../../packages/ddgi/src/volumes.ts';
import { CURTAIN_VOLUME } from '../../../../examples/together/x3-courtyard-balls/curtain-volume.ts';
import type { CameraBookmark } from '../../../../scenes/src/manifest.ts';
import { createDdgiScene, frameInput, halfToFloat, loadManifest, readBuffer, readTextureBytes, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';

const env = import.meta.env as Record<string, unknown>;
function countFromEnv(value: unknown, fallback: number): number {
    const parsed = typeof value === 'string' ? Number(value) : NaN;
    return Number.isInteger(parsed) && parsed > 0 ? parsed : fallback;
}

type Vec3 = readonly [number, number, number];

const SCENE = 'two-room';
/** The manifest's volume: both rooms at 0.5 m, 17 x 7 x 9 probes. */
const COARSE: DDGIVolumeSettings = { center: [4.1, 1.4, 2.0], size: [8.4, 3.0, 4.2], spacing: 0.5 };
/** ddgi-volumes' dense volumes: the lit room's west half (9 x 12 x 15), and the whole lit room (15 x 12 x 15). */
const BAND_DENSE: DDGIVolumeSettings = { center: [1.3125, 1.4, 2.0625], size: [2.0, 2.75, 3.5], spacing: 0.25, priority: 1 };
const WALLS_DENSE: DDGIVolumeSettings = { center: [2.0625, 1.4, 2.0625], size: [3.5, 2.75, 3.5], spacing: 0.25, priority: 1 };
/** Where the camera-following window starts and where the camera drags it: 2 m, 8 planes at 0.25 m. */
const WINDOW_START: Vec3 = [1.0, 1.4, 2.0];
const WINDOW_END: Vec3 = [3.0, 1.4, 2.0];
/** A camera-following window of 9 x 6 x 9 probes at 0.25 m, centred on the camera. */
const WINDOW: DDGIVolumeSettings = { center: WINDOW_START, size: [2.0, 1.25, 2.0], spacing: 0.25, follow: 'camera', priority: 1 };
/** From the west wall down the room towards the partition (ddgi-volumes' second view). */
const VIEW: CameraBookmark = { name: 'down the room', position: [0.3, 1.7, 1.2], target: [4.0, 0.9, 2.2], fovYDeg: 75 };

/** Two-room's calibrated batch on the RTX at 2 ms (T1.9b), shared between the volumes by their probe counts. */
const UNITS = 707;
const SETTLE_FRAMES = countFromEnv(env.VITE_DDGI_SETTLE, 300);
/** Frames the camera takes to drag the window from WINDOW_START to WINDOW_END. */
const MOVE_FRAMES = 60;
const WIDTH = 480;
const HEIGHT = 270;

/**
 * Check 1's tolerances: the same texels through the pool and a layer per
 * row. Point reads (probe data, states) must be equal. Filtered reads may
 * not be: a tile at another place in the atlas puts a sample at another
 * normalized coordinate, and the sampler's bilinear weights are fixed point
 * (8 fractional bits on these GPUs), so they round differently, by up to
 * 1/512 of the step between neighbouring texels, and a step next to a
 * bright window can be 20 times the mean. Measured on Intel UHD: at most
 * 1e-4 of the sum, and 4e-2 of the mean at the worst single probe read. A
 * wrong tile reads another probe's light, percents off on average. The
 * bounds: the sum of |difference| over the sum of values (the check), and
 * any one value relative to the mean (a looser guard).
 */
const REPACK_MEAN = 5e-4;
const REPACK_MAX = 0.1;
/** Check 2: the pool against a layer per row may differ by what two layer-per-row runs differ by, twice, plus this (sum of |difference| over sum of values). */
const RUN_SLACK = 0.005;
/** ...and in at most this share of the probes' states beyond the two layer-per-row runs'. */
const STATE_SLACK = 0.005;

const COMPUTE = GPUShaderStage.COMPUTE;
const GBUFFER_VEC4S = 2;
/** Directions each probe is read in (check 1 and 2): the six axes and one diagonal. */
const READ_DIRECTIONS = 7;
/** vec4f results a probe read writes: irradiance and state; distance moments; giProbeIrradianceAt. */
const READ_VEC4S = 3;
type ComputeKernel = Awaited<ReturnType<GIPlatformImpl['kernels']['computeKernel']>>;

/** One case: its volumes, and where the camera is on frame `frame`. */
interface Case {
    readonly name: string;
    readonly volumes: readonly DDGIVolumeSettings[];
    readonly moveFrames: number;
    cameraAt(frame: number): Vec3;
}

const CASES: readonly Case[] = [
    { name: 'fixed volumes', volumes: [COARSE, BAND_DENSE], moveFrames: 0, cameraAt: () => VIEW.position },
    {
        name: 'camera-following window',
        volumes: [COARSE, WINDOW],
        moveFrames: MOVE_FRAMES,
        cameraAt: (frame) => {
            const share = Math.min(1, frame / MOVE_FRAMES);
            return [0, 1, 2].map((axis) => WINDOW_START[axis] + share * (WINDOW_END[axis] - WINDOW_START[axis])) as unknown as Vec3;
        },
    },
];

/** The four textures a reading of the field binds. */
interface FieldTextures {
    readonly irradiance: GPUTexture;
    readonly distance: GPUTexture;
    readonly probeData: GPUTexture;
    readonly volumeTable: GPUTexture;
}

function fieldTextures(field: DDGIField): FieldTextures {
    return { irradiance: field.irradiance, distance: field.distance, probeData: field.probeData, volumeTable: field.volumeTable };
}

/** The camera as the engine-free test view builds it: an explicit basis, 80 bytes. */
function cameraData(camera: CameraBookmark, width: number, height: number): ArrayBuffer {
    const forward = normalize(subtract(camera.target, camera.position));
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    const data = new ArrayBuffer(80);
    new Float32Array(data).set([...camera.position, 0, ...forward, Math.tan((camera.fovYDeg * Math.PI) / 360), ...right, width / height, ...up, 0]);
    new Uint32Array(data, 64, 2).set([width, height]);
    return data;
}

/** The view's surfaces, once: per pixel the hit point (w: 1 on a hit) and the normal (w: the albedo, pack4x8unorm). */
const GBUFFER_WGSL = /* wgsl */ `
struct TestCamera {
    position: vec4f,
    forward: vec4f,   // xyz: unit forward; w: tan(fovY / 2)
    right: vec4f,     // xyz: unit right; w: width / height
    up: vec4f,
    size: vec4u,
}
@group(1) @binding(0) var<storage, read> testCamera: TestCamera;
@group(1) @binding(1) var<storage, read_write> testSurfaces: array<vec4f>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = testCamera.size.xy;
    if (any(id.xy >= size)) {
        return;
    }
    let ndc = vec2f((f32(id.x) + 0.5) / f32(size.x) * 2.0 - 1.0, 1.0 - (f32(id.y) + 0.5) / f32(size.y) * 2.0);
    let tanHalfFov = testCamera.forward.w;
    let direction = normalize(testCamera.forward.xyz + testCamera.right.xyz * ndc.x * tanHalfFov * testCamera.right.w + testCamera.up.xyz * ndc.y * tanHalfFov);
    let ray = GiRay(testCamera.position.xyz, 0.0, direction, 1.0e27);
    let hit = giTraceClosest(ray);
    let pixel = (id.y * size.x + id.x) * ${GBUFFER_VEC4S}u;
    if (hit.t < 0.0) {
        testSurfaces[pixel] = vec4f(0.0);
        testSurfaces[pixel + 1u] = vec4f(0.0);
        return;
    }
    let surface = giSurfaceAt(ray, hit);
    testSurfaces[pixel] = vec4f(surface.position, 1.0);
    testSurfaces[pixel + 1u] = vec4f(surface.normal, bitcast<f32>(pack4x8unorm(vec4f(surface.albedo, 0.0))));
}
`;

/** The view shaded through the module's globals: albedo / π × E from `ddgiSampleVolumes`, and its coverage. */
function imageWgsl(shading: ShadingModule): string {
    return /* wgsl */ `
${shading.globalsCode(1)}
struct TestCamera {
    position: vec4f,
    forward: vec4f,
    right: vec4f,
    up: vec4f,
    size: vec4u,
}
@group(2) @binding(0) var<storage, read> testCamera: TestCamera;
@group(2) @binding(1) var<storage, read> testSurfaces: array<vec4f>;
@group(2) @binding(2) var<storage, read_write> testShaded: array<vec4f>;

const TEST_INV_PI: f32 = 0.318309886183791;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= testCamera.size.xy)) {
        return;
    }
    let pixel = (id.y * testCamera.size.x + id.x) * ${GBUFFER_VEC4S}u;
    let positionAndHit = testSurfaces[pixel];
    let normalAndAlbedo = testSurfaces[pixel + 1u];
    var result = vec4f(0.0);
    if (positionAndHit.w > 0.5) {
        let viewDirection = normalize(positionAndHit.xyz - testCamera.position.xyz);
        let albedo = unpack4x8unorm(bitcast<u32>(normalAndAlbedo.w)).rgb;
        let field = ddgiSampleVolumes(
            positionAndHit.xyz, normalAndAlbedo.xyz, viewDirection,
            ddgiIrradiance, ddgiIrradianceSampler, ddgiDistance, ddgiDistanceSampler, ddgiProbeData, ddgiVolumeTable,
        );
        result = vec4f(albedo * TEST_INV_PI * field.irradiance, field.coverage);
    }
    testShaded[id.y * testCamera.size.x + id.x] = result;
}
`;
}

/**
 * Every probe's own tiles, read as the passes read them: per query (volume,
 * probe index, direction) the irradiance where the direction lands in its
 * tile and its state, the distance moments there, and the points view's
 * `giProbeIrradianceAt`. All through `ddgiProbeTile` on the table's volume.
 */
function probeReadsWgsl(shading: ShadingModule): string {
    return /* wgsl */ `
${shading.globalsCode(1)}
// Per query: x the volume (table row), y the probe index (x + nx (z + nz y)), z the direction,
// w the probe's technique-wide point index (the CPU plan's probeBase + y). It comes from the plan
// rather than the table because a layer-per-row build doesn't read probeBase from the table.
@group(2) @binding(0) var<storage, read> testQueries: array<vec4u>;
@group(2) @binding(1) var<storage, read_write> testReads: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&testQueries)) {
        return;
    }
    let query = testQueries[id.x];
    let volume = ddgiTableVolume(ddgiVolumeTable, query.x);
    let counts = volume.counts;
    let index = i32(query.y);
    let slot = vec3i(index % counts.x, index / (counts.x * counts.z), (index / counts.x) % counts.z);
    var directions = array<vec3f, ${READ_DIRECTIONS}>(
        vec3f(1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, -1.0, 0.0),
        vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, -1.0), vec3f(0.57735027, 0.57735027, 0.57735027),
    );
    let direction = directions[query.z];
    let tile = ddgiProbeTile(volume, slot);
    let state = ddgiReadTileProbeData(ddgiProbeData, tile).state;
    let irradianceUv = ddgiTileUv(ddgiTileTexel(direction, volume.irradianceTexels), tile, ddgiAtlasScale(volume, volume.irradianceTexels));
    let irradiance = ddgiReadIrradiance(ddgiIrradiance, ddgiIrradianceSampler, irradianceUv, tile.layer, volume.irradianceRange);
    let distanceUv = ddgiTileUv(ddgiTileTexel(direction, volume.distanceTexels), tile, ddgiAtlasScale(volume, volume.distanceTexels));
    let moments = textureSampleLevel(ddgiDistance, ddgiDistanceSampler, distanceUv, tile.layer, 0.0).xy;
    let base = id.x * ${READ_VEC4S}u;
    testReads[base] = vec4f(irradiance, f32(state));
    testReads[base + 1u] = vec4f(moments, 0.0, 0.0);
    testReads[base + 2u] = vec4f(giProbeIrradianceAt(query.w, direction), 0.0);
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
    assert(!shading.parameters.some((parameter) => parameter.kind === 'vec4f'), 'the DDGI module should have no vec4f parameters');
    return { label: 'ddgi-atlas-pool module', entries };
}

/** The module's resources bound, with `textures` standing in for the field's own. */
function moduleGroup(device: GPUDevice, layout: GPUBindGroupLayout, shading: ShadingModule, textures: FieldTextures): GPUBindGroup {
    const names = DDGI_SHADING_PARAMETER_NAMES;
    const byName = new Map<string, GPUTexture>([
        [names.irradiance, textures.irradiance],
        [names.distance, textures.distance],
        [names.probeData, textures.probeData],
        [names.volumeTable, textures.volumeTable],
    ]);
    const entries: GPUBindGroupEntry[] = [];
    for (const parameter of shading.parameters as readonly ShadingParameter[]) {
        if (parameter.kind === 'texture') {
            const texture = byName.get(parameter.name);
            assert(texture, `no stand-in for the module's texture ${parameter.name}`);
            entries.push({ binding: entries.length, resource: texture.createView({ dimension: parameter.dimension }) });
        } else if (parameter.kind === 'sampler') {
            entries.push({
                binding: entries.length,
                resource: device.createSampler({ magFilter: parameter.filtering, minFilter: parameter.filtering, addressModeU: parameter.addressMode, addressModeV: parameter.addressMode }),
            });
        }
    }
    return device.createBindGroup({ layout, entries });
}

/** The view's surfaces and the buffer its shading writes into. */
interface View {
    readonly camera: GPUBuffer;
    readonly surfaces: GPUBuffer;
    readonly shaded: GPUBuffer;
}

/**
 * The page's kernels on one platform: the view's surfaces, its shading, and
 * the probe reads, through `shading`'s code (the platform's module unless
 * given: its code is built for the field's packing).
 */
class Reader {
    private constructor(
        private readonly device: GPUDevice,
        private readonly shading: ShadingModule,
        private readonly gbufferKernel: ComputeKernel,
        private readonly imageKernel: ComputeKernel,
        private readonly readsKernel: ComputeKernel,
    ) {}

    static async create(device: GPUDevice, platform: GIPlatformImpl, shading: ShadingModule = platform.shading): Promise<Reader> {
        assert(shading, 'the platform has no shading module');
        const storage = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({ binding, visibility: COMPUTE, buffer: { type } });
        const gbufferKernel = await platform.kernels.computeKernel({
            label: 'ddgi-atlas-pool surfaces',
            modules: [platform.shade.module],
            code: GBUFFER_WGSL,
            entryPoint: 'main',
            ownGroups: [{ label: 'ddgi-atlas-pool surfaces io', entries: [storage(0, 'read-only-storage'), storage(1, 'storage')] }],
        });
        const imageKernel = await platform.kernels.computeKernel({
            label: 'ddgi-atlas-pool image',
            modules: [],
            code: imageWgsl(shading),
            entryPoint: 'main',
            ownGroups: [moduleGroupLayout(shading), { label: 'ddgi-atlas-pool image io', entries: [storage(0, 'read-only-storage'), storage(1, 'read-only-storage'), storage(2, 'storage')] }],
        });
        const readsKernel = await platform.kernels.computeKernel({
            label: 'ddgi-atlas-pool probe reads',
            modules: [],
            code: probeReadsWgsl(shading),
            entryPoint: 'main',
            ownGroups: [moduleGroupLayout(shading), { label: 'ddgi-atlas-pool probe reads io', entries: [storage(0, 'read-only-storage'), storage(1, 'storage')] }],
        });
        return new Reader(device, shading, gbufferKernel, imageKernel, readsKernel);
    }

    /** The view's surfaces (traced once; nothing in two-room moves). */
    async view(camera: CameraBookmark): Promise<View> {
        const device = this.device;
        const cameraBuffer = device.createBuffer({ size: 80, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(cameraBuffer, 0, cameraData(camera, WIDTH, HEIGHT));
        const surfaces = device.createBuffer({ size: WIDTH * HEIGHT * GBUFFER_VEC4S * 16, usage: GPUBufferUsage.STORAGE });
        const shaded = device.createBuffer({ size: WIDTH * HEIGHT * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const encoder = device.createCommandEncoder({ label: 'ddgi-atlas-pool surfaces' });
        const pass = encoder.beginComputePass();
        this.gbufferKernel.bind(pass);
        pass.setBindGroup(
            1,
            device.createBindGroup({
                layout: this.gbufferKernel.ownLayouts[0],
                entries: [
                    { binding: 0, resource: { buffer: cameraBuffer } },
                    { binding: 1, resource: { buffer: surfaces } },
                ],
            }),
        );
        pass.dispatchWorkgroups(Math.ceil(WIDTH / 8), Math.ceil(HEIGHT / 8));
        pass.end();
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        return { camera: cameraBuffer, surfaces, shaded };
    }

    /** albedo / π × E and the coverage per pixel (rgba), reading `textures`. */
    async image(view: View, textures: FieldTextures): Promise<Float32Array> {
        const device = this.device;
        const encoder = device.createCommandEncoder({ label: 'ddgi-atlas-pool image' });
        const pass = encoder.beginComputePass();
        this.imageKernel.bind(pass);
        pass.setBindGroup(1, moduleGroup(device, this.imageKernel.ownLayouts[0], this.shading, textures));
        pass.setBindGroup(
            2,
            device.createBindGroup({
                layout: this.imageKernel.ownLayouts[1],
                entries: [
                    { binding: 0, resource: { buffer: view.camera } },
                    { binding: 1, resource: { buffer: view.surfaces } },
                    { binding: 2, resource: { buffer: view.shaded } },
                ],
            }),
        );
        pass.dispatchWorkgroups(Math.ceil(WIDTH / 8), Math.ceil(HEIGHT / 8));
        pass.end();
        device.queue.submit([encoder.finish()]);
        return new Float32Array(await readBuffer(device, view.shaded, WIDTH * HEIGHT * 16));
    }

    /** Every probe of every volume in READ_DIRECTIONS directions (READ_VEC4S vec4fs a read), reading `textures`. */
    async probeReads(plan: VolumePlan, textures: FieldTextures): Promise<Float32Array> {
        const device = this.device;
        const queries = new Uint32Array(plan.probeCount * READ_DIRECTIONS * 4);
        let query = 0;
        plan.volumes.forEach((volume, row) => {
            for (let probe = 0; probe < volume.grid.probeCount; probe++) {
                for (let direction = 0; direction < READ_DIRECTIONS; direction++) queries.set([row, probe, direction, volume.probeBase + probe], 4 * query++);
            }
        });
        const queryBuffer = device.createBuffer({ size: queries.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(queryBuffer, 0, queries);
        const resultBytes = query * READ_VEC4S * 16;
        const results = device.createBuffer({ size: resultBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const encoder = device.createCommandEncoder({ label: 'ddgi-atlas-pool probe reads' });
        const pass = encoder.beginComputePass();
        this.readsKernel.bind(pass);
        pass.setBindGroup(1, moduleGroup(device, this.readsKernel.ownLayouts[0], this.shading, textures));
        pass.setBindGroup(
            2,
            device.createBindGroup({
                layout: this.readsKernel.ownLayouts[1],
                entries: [
                    { binding: 0, resource: { buffer: queryBuffer } },
                    { binding: 1, resource: { buffer: results } },
                ],
            }),
        );
        pass.dispatchWorkgroups(Math.ceil(query / 64));
        pass.end();
        device.queue.submit([encoder.finish()]);
        const reads = new Float32Array(await readBuffer(device, results, resultBytes));
        queryBuffer.destroy();
        results.destroy();
        return reads;
    }
}

/** The technique's plan, made again from its settings, checked against the field's textures. */
function fieldPlan(device: GPUDevice, settings: Parameters<typeof volumeSettingsList>[0], field: DDGIField, packing: AtlasPacking): VolumePlan {
    const plan = planVolumes(volumeSettingsList(settings), device.limits.maxTextureArrayLayers, packing);
    const { probeData } = field.layout;
    assert(
        plan.atlasCounts.join() === [probeData.width, probeData.layers, probeData.height].join(),
        `the plan's atlas ${plan.atlasCounts.join(' x ')} isn't the field's ${probeData.width} x ${probeData.layers} x ${probeData.height}`,
    );
    return plan;
}

/** Every probe's state (probe index order, volume after volume), read back through the CPU's tile lookup. */
async function probeStates(device: GPUDevice, field: DDGIField, plan: VolumePlan): Promise<Uint8Array> {
    const bytes = await readTextureBytes(device, field.probeData, 8);
    const halves = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const states = new Uint8Array(plan.probeCount);
    for (const volume of plan.volumes) {
        const [nx, , nz] = volume.grid.counts;
        for (let probe = 0; probe < volume.grid.probeCount; probe++) {
            const slot: [number, number, number] = [probe % nx, Math.floor(probe / (nx * nz)), Math.floor(probe / nx) % nz];
            states[volume.probeBase + probe] = Math.round(halfToFloat(halves[probeDataTexelIndex(plan, volume, slot) * 4 + 3]));
        }
    }
    return states;
}

/**
 * The pool's atlases copied tile by tile to where a layer per row keeps each
 * probe's tiles (the CPU's `probeTile` for both plans), and its volume table
 * with every row saying "a layer per row" and that packing's layer base.
 */
async function repackedAsRows(device: GPUDevice, field: DDGIField, pool: VolumePlan, rows: VolumePlan): Promise<FieldTextures> {
    const layers = rows.atlasCounts[1];
    const like = (texture: GPUTexture, label: string): GPUTexture =>
        device.createTexture({
            label: `ddgi-atlas-pool repacked ${label}`,
            size: { width: texture.width, height: texture.height, depthOrArrayLayers: layers },
            format: texture.format,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
    const repacked = { irradiance: like(field.irradiance, 'irradiance'), distance: like(field.distance, 'distance'), probeData: like(field.probeData, 'probe data') };
    const atlases = [
        { from: field.irradiance, to: repacked.irradiance, tile: field.layout.irradiance.tile },
        { from: field.distance, to: repacked.distance, tile: field.layout.distance.tile },
        { from: field.probeData, to: repacked.probeData, tile: field.layout.probeData.tile },
    ];
    const encoder = device.createCommandEncoder({ label: 'ddgi-atlas-pool repack' });
    pool.volumes.forEach((poolVolume, index) => {
        const rowsVolume = rows.volumes[index];
        const [nx, , nz] = poolVolume.grid.counts;
        for (let probe = 0; probe < poolVolume.grid.probeCount; probe++) {
            const slot: [number, number, number] = [probe % nx, Math.floor(probe / (nx * nz)), Math.floor(probe / nx) % nz];
            const from = probeTile(pool, poolVolume, slot);
            const to = probeTile(rows, rowsVolume, slot);
            for (const atlas of atlases) {
                encoder.copyTextureToTexture(
                    { texture: atlas.from, origin: { x: from.x * atlas.tile, y: from.z * atlas.tile, z: from.layer } },
                    { texture: atlas.to, origin: { x: to.x * atlas.tile, y: to.z * atlas.tile, z: to.layer } },
                    { width: atlas.tile, height: atlas.tile, depthOrArrayLayers: 1 },
                );
            }
        }
    });
    device.queue.submit([encoder.finish()]);

    // The table: each row's packing texel to "a layer per row", and the sampling counts' w to that packing's layer base.
    const table = new Float32Array((await readTextureBytes(device, field.volumeTable, 16)).slice().buffer);
    const countsTexel = VOLUME_TABLE_TEXEL.sampling + 2;
    rows.volumes.forEach((volume, row) => {
        table[row * VOLUME_TABLE_ROW_FLOATS + VOLUME_TABLE_TEXEL.atlas * 4] = 0;
        table[row * VOLUME_TABLE_ROW_FLOATS + countsTexel * 4 + 3] = volume.layerBase;
    });
    const volumeTable = device.createTexture({
        label: 'ddgi-atlas-pool repacked table',
        size: { width: VOLUME_TABLE_TEXELS, height: rows.volumes.length },
        format: VOLUME_TABLE_FORMAT,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: volumeTable }, table, { bytesPerRow: VOLUME_TABLE_TEXELS * 16, rowsPerImage: rows.volumes.length }, { width: VOLUME_TABLE_TEXELS, height: rows.volumes.length });
    await device.queue.onSubmittedWorkDone();
    return { ...repacked, volumeTable };
}

/** How far `values` are from `reference`: the sum of |difference| over the sum of |reference|, and the largest |difference| over the mean |reference|. */
function difference(values: Float32Array, reference: Float32Array, pick: (index: number) => boolean): { mean: number; max: number } {
    let differenceSum = 0;
    let referenceSum = 0;
    let largest = 0;
    let count = 0;
    for (let index = 0; index < reference.length; index++) {
        if (!pick(index)) continue;
        const gap = Math.abs(values[index] - reference[index]);
        differenceSum += gap;
        referenceSum += Math.abs(reference[index]);
        largest = Math.max(largest, gap);
        count++;
    }
    const meanReference = referenceSum / Math.max(1, count);
    return { mean: differenceSum / Math.max(referenceSum, 1e-30), max: largest / Math.max(meanReference, 1e-30) };
}

/** Which floats of the reads are which (READ_VEC4S vec4fs a read). */
const READ_PART = {
    irradiance: (index: number) => index % (READ_VEC4S * 4) < 3,
    state: (index: number) => index % (READ_VEC4S * 4) === 3,
    moments: (index: number) => index % (READ_VEC4S * 4) >= 4 && index % (READ_VEC4S * 4) < 6,
    pointIrradiance: (index: number) => index % (READ_VEC4S * 4) >= 8 && index % (READ_VEC4S * 4) < 11,
} as const;
const IMAGE_PART = {
    irradiance: (index: number) => index % 4 < 3,
    coverage: (index: number) => index % 4 === 3,
} as const;

/** States that differ between two runs, as a share of the probes. */
function stateMismatch(a: Uint8Array, b: Uint8Array): number {
    let differ = 0;
    for (let index = 0; index < a.length; index++) if (a[index] !== b[index]) differ++;
    return differ / a.length;
}

/** What one run measured. */
interface Run {
    readonly packing: AtlasPacking;
    readonly memoryBytes: number;
    readonly atlasLayers: number;
    readonly image: Float32Array;
    readonly reads: Float32Array;
    /** Camera case: every probe's state right after the move. */
    readonly statesAfterMove: Uint8Array | null;
    /** The pool run only: its own reads against the same texels repacked a layer per row (check 1). */
    readonly repacked: { readonly image: Float32Array; readonly reads: Float32Array } | null;
}

/** One run of a case from scratch with one packing (the file comment). */
async function runCase(device: GPUDevice, testCase: Case, packing: AtlasPacking, log: (line: string) => void): Promise<Run> {
    const scene = await createDdgiScene(device, SCENE, { volumes: [...testCase.volumes], atlasPacking: packing }, { gpuTiming: false });
    const { platform, ddgi } = scene;
    try {
        const field = ddgi.field;
        assert(field, 'DDGI has no field after prepare');
        const plan = fieldPlan(device, ddgi.settings, field, packing);
        const reader = await Reader.create(device, platform);
        const view = await reader.view(VIEW);

        // The same frames every run: a fixed budget and clock, the camera on its path.
        let statesAfterMove: Uint8Array | null = null;
        const frames = testCase.moveFrames + SETTLE_FRAMES;
        for (let frame = 0; frame < frames; frame++) {
            const input = frameInput(UNITS);
            const encoder = device.createCommandEncoder({ label: 'ddgi-atlas-pool frame' });
            platform.encode(encoder, { ...input, camera: { ...input.camera, position: testCase.cameraAt(frame) } });
            device.queue.submit([encoder.finish()]);
            if (frame % 8 === 7) await device.queue.onSubmittedWorkDone();
            if (testCase.moveFrames > 0 && frame === testCase.moveFrames - 1) {
                await device.queue.onSubmittedWorkDone();
                statesAfterMove = await probeStates(device, field, plan);
            }
        }
        await device.queue.onSubmittedWorkDone();
        if (testCase.moveFrames > 0) {
            const counters = ddgi.counters as Record<string, number>;
            log(`${testCase.name}, ${packing}: planes cleared over the move ${counters['planes cleared (total)'] ?? '?'}`);
        }

        const textures = fieldTextures(field);
        const image = await reader.image(view, textures);
        const reads = await reader.probeReads(plan, textures);
        let repacked: Run['repacked'] = null;
        if (packing === 'tile-pool') {
            const rows = planVolumes(volumeSettingsList(ddgi.settings), device.limits.maxTextureArrayLayers, 'layer-per-row');
            const asRows = await repackedAsRows(device, field, plan, rows);
            // The platform's module is built for the pool: read the repacked texels with a layer-per-row module's code.
            const rowsShading = new DDGIShadingModule({ fieldTextures: () => asRows, atlasPacking: () => 'layer-per-row' });
            const rowsReader = await Reader.create(device, platform, rowsShading);
            repacked = { image: await rowsReader.image(view, asRows), reads: await rowsReader.probeReads(rows, asRows) };
            for (const texture of Object.values(asRows)) texture.destroy();
        }
        return { packing, memoryBytes: ddgi.memoryBytes, atlasLayers: field.layout.probeData.layers, image, reads, statesAfterMove, repacked };
    } finally {
        platform.dispose();
    }
}

/** One setup of the packing proposal, for check 3: its volumes. */
interface MemoryCase {
    readonly name: string;
    readonly volumes: readonly DDGIVolumeSettings[];
}

function memoryCases(): MemoryCase[] {
    const sponzaVolume = loadManifest('sponza').volume;
    const sponza: DDGIVolumeSettings = { center: sponzaVolume.center, size: sponzaVolume.size, spacing: sponzaVolume.probeSpacing };
    const bistroVolume = loadManifest('bistro-exterior').volume;
    const bistro: DDGIVolumeSettings = { center: bistroVolume.center, size: bistroVolume.size, spacing: bistroVolume.probeSpacing };
    // X2's default: the town at 8 m and a 32 x 8 x 32 window at 1.5 m (examples/together/x2-scale).
    const town: DDGIVolumeSettings = { center: [0, 16, 0], size: [192, 32, 192], spacing: 8 };
    const nearWindow: DDGIVolumeSettings = { center: [0, 2, 0], size: [31 * 1.5, 7 * 1.5, 31 * 1.5], spacing: 1.5, follow: 'camera', priority: 2 };
    // ddgi-camera-volume: Bistro's 4 m volume and a 32 x 12 x 32 window at 1.5 m.
    const bistroWindow: DDGIVolumeSettings = { center: bistroVolume.center, size: [31 * 1.5, 11 * 1.5, 31 * 1.5], spacing: 1.5, follow: 'camera', priority: 1 };
    return [
        { name: 'X3 Sponza alone', volumes: [sponza] },
        { name: 'X3 Sponza + curtains (shipped)', volumes: [CURTAIN_VOLUME, sponza] },
        { name: 'X3 Sponza + curtains at 0.25 m everywhere', volumes: [{ ...CURTAIN_VOLUME, spacing: 0.25 }, sponza] },
        { name: 'X2 default', volumes: [town, nearWindow] },
        { name: 'ddgi-camera-volume (Bistro)', volumes: [bistro, bistroWindow] },
        { name: 'ddgi-volumes, walls in the band', volumes: [COARSE, WALLS_DENSE] },
        { name: 'ddgi-volumes, band across the room', volumes: [COARSE, BAND_DENSE] },
    ];
}

/** Check 3 for one setup: DDGI's bytes after `prepare` with each packing. */
async function measureMemory(device: GPUDevice, memoryCase: MemoryCase): Promise<Record<string, number | string>> {
    const measured: Partial<Record<AtlasPacking, { memory: number; atlas: number; layers: number; plan: VolumePlan }>> = {};
    for (const packing of ['layer-per-row', 'tile-pool'] as const) {
        const scene = await createDdgiScene(device, SCENE, { volumes: [...memoryCase.volumes], atlasPacking: packing }, { gpuTiming: false });
        try {
            const field = scene.ddgi.field;
            assert(field, 'DDGI has no field after prepare');
            const plan = fieldPlan(device, scene.ddgi.settings, field, packing);
            measured[packing] = { memory: scene.ddgi.memoryBytes, atlas: fieldBytes(field.layout), layers: field.layout.probeData.layers, plan };
        } finally {
            scene.platform.dispose();
        }
    }
    const rows = measured['layer-per-row'];
    const pool = measured['tile-pool'];
    assert(rows && pool, 'both packings measured');
    const saved = rows.memory - pool.memory;
    // Nothing but the atlases depends on the packing, so the pool saves exactly the atlas bytes its plan does.
    assert(saved === rows.atlas - pool.atlas, `${memoryCase.name}: the pool saved ${saved} B of DDGI's memory, its atlases ${rows.atlas - pool.atlas} B`);
    const [tilesAcross, , tilesDown] = pool.plan.atlasCounts;
    const poolPadding = tilesAcross * tilesDown * pool.layers - pool.plan.probeCount;
    assert(poolPadding < tilesAcross * tilesDown, `${memoryCase.name}: the pool leaves ${poolPadding} empty tiles, a layer or more`);
    return {
        setup: memoryCase.name,
        probes: pool.plan.probeCount,
        layerPerRowBytes: rows.memory,
        tilePoolBytes: pool.memory,
        savedBytes: saved,
        layerPerRowLayers: rows.layers,
        tilePoolLayers: pool.layers,
        tilePoolPaddingTiles: poolPadding,
    };
}

await runGpuTest(
    async ({ device, log }) => {
        releaseDeviceOnPageHide(device);
        const report: Record<string, unknown> = {};
        const panels: PanelImages[] = [];

        for (const testCase of CASES) {
            const say = (line: string): void => log(`${testCase.name}: ${line}`);
            const rows = await runCase(device, testCase, 'layer-per-row', log);
            const pool = await runCase(device, testCase, 'tile-pool', log);
            const rowsAgain = await runCase(device, testCase, 'layer-per-row', log);
            say(`atlas layers: ${rows.atlasLayers} a layer per row, ${pool.atlasLayers} as a pool; DDGI ${(rows.memoryBytes / 1e6).toFixed(2)} MB against ${(pool.memoryBytes / 1e6).toFixed(2)} MB`);
            assert(pool.atlasLayers < rows.atlasLayers, `${testCase.name}: the pool should need fewer layers (${pool.atlasLayers} against ${rows.atlasLayers})`);

            // 1. The lookup: the pool's tiles against the same texels a layer per row.
            const repacked = pool.repacked;
            assert(repacked, 'the pool run repacked its atlases');
            const lookup = {
                imageIrradiance: difference(pool.image, repacked.image, IMAGE_PART.irradiance),
                imageCoverage: difference(pool.image, repacked.image, IMAGE_PART.coverage),
                probeIrradiance: difference(pool.reads, repacked.reads, READ_PART.irradiance),
                probeMoments: difference(pool.reads, repacked.reads, READ_PART.moments),
                pointIrradiance: difference(pool.reads, repacked.reads, READ_PART.pointIrradiance),
                probeStates: difference(pool.reads, repacked.reads, READ_PART.state),
            };
            for (const [what, value] of Object.entries(lookup)) say(`1. lookup, ${what}: pool against the same texels a layer per row, mean ${value.mean.toExponential(2)}, largest ${value.max.toExponential(2)}`);
            assert(lookup.probeStates.max === 0, `${testCase.name}: a probe's state reads differently through the pool's lookup`);
            for (const [what, value] of Object.entries(lookup)) {
                assert(value.mean <= REPACK_MEAN && value.max <= REPACK_MAX, `${testCase.name}: through the pool's lookup, ${what} differs from the same texels a layer per row (mean ${value.mean}, largest ${value.max})`);
            }

            // 2. The update: the pool's run against a layer per row, beside two layer-per-row runs.
            const update = {
                imageIrradiance: [difference(pool.image, rows.image, IMAGE_PART.irradiance), difference(rowsAgain.image, rows.image, IMAGE_PART.irradiance)],
                imageCoverage: [difference(pool.image, rows.image, IMAGE_PART.coverage), difference(rowsAgain.image, rows.image, IMAGE_PART.coverage)],
                probeIrradiance: [difference(pool.reads, rows.reads, READ_PART.irradiance), difference(rowsAgain.reads, rows.reads, READ_PART.irradiance)],
                probeMoments: [difference(pool.reads, rows.reads, READ_PART.moments), difference(rowsAgain.reads, rows.reads, READ_PART.moments)],
            };
            for (const [what, [poolGap, runGap]] of Object.entries(update)) {
                say(`2. update, ${what}: pool against a layer per row ${(100 * poolGap.mean).toFixed(4)}% (two layer-per-row runs ${(100 * runGap.mean).toFixed(4)}%)`);
                assert(poolGap.mean <= 2 * runGap.mean + RUN_SLACK, `${testCase.name}: the pool's ${what} is ${(100 * poolGap.mean).toFixed(3)}% from a layer per row's, two layer-per-row runs ${(100 * runGap.mean).toFixed(3)}%`);
            }
            const finalStates = [difference(pool.reads, rows.reads, READ_PART.state).mean, difference(rowsAgain.reads, rows.reads, READ_PART.state).mean];
            say(`2. update, final states: pool against a layer per row ${(100 * finalStates[0]).toFixed(3)}% (sum of |difference|; two layer-per-row runs ${(100 * finalStates[1]).toFixed(3)}%)`);
            assert(finalStates[0] <= 2 * finalStates[1] + STATE_SLACK, `${testCase.name}: the pool's final probe states differ from a layer per row's by ${finalStates[0]}`);
            let afterMove: number[] | null = null;
            if (rows.statesAfterMove && pool.statesAfterMove && rowsAgain.statesAfterMove) {
                afterMove = [stateMismatch(pool.statesAfterMove, rows.statesAfterMove), stateMismatch(rowsAgain.statesAfterMove, rows.statesAfterMove)];
                say(`2. update, states right after the move: ${(100 * afterMove[0]).toFixed(3)}% of probes differ from a layer per row (two layer-per-row runs ${(100 * afterMove[1]).toFixed(3)}%)`);
                assert(afterMove[0] <= 2 * afterMove[1] + STATE_SLACK, `${testCase.name}: right after the move ${(100 * afterMove[0]).toFixed(2)}% of the pool's probe states differ from a layer per row's`);
            }
            report[testCase.name] = {
                atlasLayers: { layerPerRow: rows.atlasLayers, tilePool: pool.atlasLayers },
                memoryBytes: { layerPerRow: rows.memoryBytes, tilePool: pool.memoryBytes },
                lookup,
                update: Object.fromEntries(Object.entries(update).map(([what, [poolGap, runGap]]) => [what, { poolAgainstRows: poolGap.mean, rowsAgainstRows: runGap.mean }])),
                finalStates,
                statesAfterMove: afterMove,
            };
            panels.push({ title: testCase.name, rows: rows.image, pool: pool.image });
        }

        // 3. Memory on the proposal's setups.
        const memory: Record<string, number | string>[] = [];
        for (const memoryCase of memoryCases()) {
            const measured = await measureMemory(device, memoryCase);
            memory.push(measured);
            log(
                `3. memory, ${memoryCase.name}: ${measured.probes} probes; DDGI ${(Number(measured.layerPerRowBytes) / 1e6).toFixed(1)} MB a layer per row (${measured.layerPerRowLayers} layers), ` +
                    `${(Number(measured.tilePoolBytes) / 1e6).toFixed(1)} MB as a pool (${measured.tilePoolLayers} layers, ${measured.tilePoolPaddingTiles} empty tiles); saved ${(Number(measured.savedBytes) / 1e6).toFixed(1)} MB`,
            );
        }
        report.memory = memory;
        drawPanels(panels);
        return report;
    },
    { optionalFeatures: ['texture-formats-tier1', 'subgroups', 'timestamp-query'] },
);

/** One case's images: a layer per row's and the pool's GI. */
interface PanelImages {
    readonly title: string;
    readonly rows: Float32Array;
    readonly pool: Float32Array;
}

/** Display value for a linear GI value: the image mean maps to 0.25, then sRGB. */
function display(value: number, scale: number): number {
    const linear = Math.min(1, Math.max(0, value * scale));
    const srgb = linear <= 0.0031308 ? 12.92 * linear : 1.055 * linear ** (1 / 2.4) - 0.055;
    return Math.round(255 * srgb);
}

/** Per case: a layer per row's GI, the pool's, and |pool − layer per row| 50x brighter. */
function drawPanels(rows: readonly PanelImages[]): void {
    const caption = 22;
    const canvas = document.createElement('canvas');
    canvas.width = 3 * WIDTH;
    canvas.height = rows.length * (HEIGHT + caption);
    canvas.style.width = '1240px';
    const context = canvas.getContext('2d');
    if (!context) return;
    context.fillStyle = '#111';
    context.fillRect(0, 0, canvas.width, canvas.height);
    rows.forEach((images, row) => {
        let sum = 0;
        for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) sum += images.rows[pixel * 4] + images.rows[pixel * 4 + 1] + images.rows[pixel * 4 + 2];
        const mean = sum / (3 * WIDTH * HEIGHT);
        const scale = 0.25 / mean;
        const shown = (image: Float32Array) => (pixel: number) => [0, 1, 2].map((channel) => display(image[pixel * 4 + channel], scale)) as [number, number, number];
        const panels: { title: string; pixel: (pixel: number) => [number, number, number] }[] = [
            { title: `${images.title}: a layer per row`, pixel: shown(images.rows) },
            { title: 'the tile pool', pixel: shown(images.pool) },
            {
                title: '|pool - layer per row|, 50x',
                pixel: (pixel) => {
                    let gap = 0;
                    for (let channel = 0; channel < 3; channel++) gap += Math.abs(images.pool[pixel * 4 + channel] - images.rows[pixel * 4 + channel]);
                    const grey = Math.round(255 * Math.min(1, (gap / 3) * (50 / mean)));
                    return [grey, grey, grey];
                },
            },
        ];
        panels.forEach((panel, column) => {
            const image = context.createImageData(WIDTH, HEIGHT);
            for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) image.data.set([...panel.pixel(pixel), 255], pixel * 4);
            const x = column * WIDTH;
            const y = row * (HEIGHT + caption);
            context.putImageData(image, x, y + caption);
            context.fillStyle = '#eee';
            context.font = '18px sans-serif';
            context.fillText(panel.title, x + 6, y + 17);
        });
    });
    document.body.prepend(canvas);
}

function subtract(a: Vec3, b: Vec3): [number, number, number] {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function cross(a: Vec3, b: Vec3): [number, number, number] {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function normalize(a: Vec3): [number, number, number] {
    const length = Math.hypot(a[0], a[1], a[2]);
    return [a[0] / length, a[1] / length, a[2] / length];
}
