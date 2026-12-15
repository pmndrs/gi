/**
 * The camera-following volume with DDGI's shared atlas as a tile pool
 * (`DDGISettings.atlasPacking: 'tile-pool'`, an experiment, off by default),
 * against the default layer per row, on a real GPU.
 *
 * ddgi-camera-volume's set-up, the one whose memory the pool cuts most
 * (19.2 MB of 121.7, PR #233): a 32 x 12 x 32 window at 1.5 m that follows
 * the camera (priority 1, so the table's first row and the atlas's first
 * tiles) in front of a fixed volume with Bistro exterior's box (174.5 x 52 x
 * 185 m at 4 m: 44 x 14 x 47 probes). The fixed volume's footprint is wider
 * than the window's, so the pool fills each layer 44 tiles across and the
 * window's tiles land elsewhere than a layer per row puts them: every
 * `ddgi/scroll` reset goes through the pool's own tile arithmetic. The scene
 * is block-world (procedural, about 200 m across, no download), so the page
 * runs anywhere; only the boxes matter for memory.
 *
 * The camera flies FLIGHT at SPEED_M_S: down a street (-z), then along a
 * cross street (+x) while climbing 6 m, so planes enter on x, y and z, from
 * both sides of the window. Before it SETTLE_FRAMES frames at the start;
 * after it END_FRAMES at the end. Fixed budget and a 60 Hz clock.
 *
 * Three phases on one scene and one technique, the packing switched at run
 * time between them (`settings.atlasPacking`, then `prepare` again, which
 * rebuilds every kernel and the shading module's code for the new packing):
 * a layer per row, the tile pool, and a layer per row again. Each phase
 * replays the same frames from a new field.
 *
 * Checks:
 * 1. **No stale tile after a scroll.** Every frame of the flight the probe
 *    data atlas is read back and each window slot found through the CPU's
 *    tile lookup for the phase's packing (`probeDataTexelIndex`), with the
 *    window's history records. A slot whose plane entered this frame must be
 *    fresh: state 3 with at most one update since its reset, or switched off
 *    by that update. No window slot may be active with fewer than 2 blended
 *    updates since its reset. A reset written to the wrong tile leaves the
 *    entering slot's tile holding the plane that left (active, its history
 *    cleared), which fails both.
 * 2. **The same light.** After the flight, a view of the street shaded
 *    through the shading module (`ddgiSampleVolumes`): the pool's against
 *    the first layer-per-row phase's must be as close as the two
 *    layer-per-row phases are to each other, twice, plus RUN_SLACK
 *    (temporal DDGI is stochastic, so two runs never match exactly).
 * 3. **The switch at run time.** After each `prepare` the field and the
 *    shading module are built for the new packing (`field.atlasPacking`,
 *    `shading.atlasPacking` and its version: 4, 5, then 4 again), the atlas
 *    has the plan's size, the windows cleared the same planes in every
 *    phase's flight, and the frames compiled nothing.
 * 4. **Memory.** DDGI's bytes stay fixed from the flight's start to the
 *    phase's end; the pool saves
 *    exactly the atlas bytes its plan saves (`fieldBytes`); the second layer
 *    per row takes the first's bytes again.
 *
 * Panels: each phase's view after the flight, and |pool - layer per row|
 * DIFFERENCE_GAIN times brighter (two runs differ by about 1% of the mean
 * here, so a bigger gain shows only that noise).
 *
 *   VITE_DDGI_UNITS=1024 (probes a frame over both volumes), VITE_DDGI_SETTLE=240
 */

import { assert, runGpuTest } from '../../client.ts';
import type { ShadingModule, ShadingParameter } from '../../../../packages/core/src/platform/contract/shading-module.ts';
import type { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { DDGIField, DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { fieldBytes, PROBE_HISTORY_FLAG, PROBE_HISTORY_UPDATES, PROBE_HISTORY_WORD, PROBE_HISTORY_WORDS, PROBE_STATE } from '../../../../packages/ddgi/src/layout.ts';
import { windowProbeOf } from '../../../../packages/ddgi/src/scroll.ts';
import type { DDGIVolumeSettings } from '../../../../packages/ddgi/src/settings.ts';
import { DDGI_SHADING_VERSIONS, DDGIShadingModule } from '../../../../packages/ddgi/src/shading.ts';
import { planVolumes, probeDataTexelIndex, volumeSettingsList, type AtlasPacking, type VolumePlan } from '../../../../packages/ddgi/src/volumes.ts';
import type { CameraBookmark } from '../../../../scenes/src/manifest.ts';
import { createDdgiScene, frameInput, halfToFloat, readBuffer, readTextureBytes, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';

const env = import.meta.env as Record<string, unknown>;
function countFromEnv(value: unknown, fallback: number): number {
    const parsed = typeof value === 'string' ? Number(value) : NaN;
    return Number.isInteger(parsed) && parsed > 0 ? parsed : fallback;
}

type Vec3 = readonly [number, number, number];

const SCENE = 'block-world';
/** ddgi-camera-volume's window: 32 x 12 x 32 probes at 1.5 m (n probes span n - 1 spacings). */
const WINDOW_SPACING = 1.5;
const WINDOW_SIZE: Vec3 = [31 * WINDOW_SPACING, 11 * WINDOW_SPACING, 31 * WINDOW_SPACING];
/** Bistro exterior's fixed volume box (its manifest), over block-world's town: 44 x 14 x 47 probes. */
const FIXED_VOLUME: DDGIVolumeSettings = { center: [0, 18, 0], size: [174.5, 52, 185], spacing: 4 };

/**
 * The flight's corners. Block-world's streets run along x = 24 k and z = 24 k
 * (BLOCK_WORLD_LOT_M), 6 m wide: down the street at x = 0, then along the
 * one at z = 24, climbing 6 m (four planes up).
 */
const FLIGHT: readonly Vec3[] = [
    [0, 1.7, 54],
    [0, 1.7, 24],
    [18, 7.7, 24],
];
/** ddgi-camera-volume's speed (m3-moving.md: 5 m/s at 1.5 m). */
const SPEED_M_S = 5;
const FRAMES_PER_SECOND = 60;
/** Probes a frame over both volumes (each gets its share by probe count, volumes.ts). */
const UNITS = countFromEnv(env.VITE_DDGI_UNITS, 1024);
const SETTLE_FRAMES = countFromEnv(env.VITE_DDGI_SETTLE, 240);
/** Frames at the end of the flight before the view is shaded. */
const END_FRAMES = 120;
/** Back down the cross street from just past the flight's end, inside the window there. */
const VIEW: CameraBookmark = { name: 'back down the cross street', position: [26, 9, 24], target: [0, 0, 24], fovYDeg: 70 };
const WIDTH = 480;
const HEIGHT = 270;
/** The difference panel's gain: white at 1 / DIFFERENCE_GAIN of the image mean. */
const DIFFERENCE_GAIN = 10;

/** The phases, in order: the packing switched at run time between them. */
const PHASES: readonly AtlasPacking[] = ['layer-per-row', 'tile-pool', 'layer-per-row'];
/** Check 2: the pool against a layer per row may differ by twice what two layer-per-row runs differ by, plus this (sum of |difference| over sum of values). */
const RUN_SLACK = 0.005;

const COMPUTE = GPUShaderStage.COMPUTE;
const GBUFFER_VEC4S = 2;
type ComputeKernel = Awaited<ReturnType<GIPlatformImpl['kernels']['computeKernel']>>;

/** The camera on the flight at `frame` (60 Hz at SPEED_M_S), and the number of frames it takes. */
function flightAt(frame: number): Vec3 {
    let left = (frame / FRAMES_PER_SECOND) * SPEED_M_S;
    for (let leg = 0; leg < FLIGHT.length - 1; leg++) {
        const from = FLIGHT[leg];
        const to = FLIGHT[leg + 1];
        const length = Math.hypot(to[0] - from[0], to[1] - from[1], to[2] - from[2]);
        if (left <= length) {
            const share = left / length;
            return [from[0] + share * (to[0] - from[0]), from[1] + share * (to[1] - from[1]), from[2] + share * (to[2] - from[2])];
        }
        left -= length;
    }
    return FLIGHT[FLIGHT.length - 1];
}
function flightFrames(): number {
    let metres = 0;
    for (let leg = 0; leg < FLIGHT.length - 1; leg++) metres += Math.hypot(...([0, 1, 2].map((axis) => FLIGHT[leg + 1][axis] - FLIGHT[leg][axis]) as [number, number, number]));
    return Math.ceil((metres / SPEED_M_S) * FRAMES_PER_SECOND);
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

/** The view's surfaces: per pixel the hit point (w: 1 on a hit) and the normal (w: the albedo, pack4x8unorm). */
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

/** The view shaded through the module's globals, as a renderer reads the field: albedo / π × E from `ddgiSampleVolumes`, and its coverage. */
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

/** The module's resources as globals at group 1, in parameter order (globalsCode's bindings). */
function moduleGroupLayout(shading: ShadingModule): GPUBindGroupLayoutDescriptor {
    const entries: GPUBindGroupLayoutEntry[] = [];
    for (const parameter of shading.parameters) {
        if (parameter.kind === 'texture') entries.push({ binding: entries.length, visibility: COMPUTE, texture: { sampleType: parameter.sampleType, viewDimension: parameter.dimension } });
        else if (parameter.kind === 'sampler') entries.push({ binding: entries.length, visibility: COMPUTE, sampler: { type: parameter.filtering === 'linear' ? 'filtering' : 'non-filtering' } });
    }
    assert(!shading.parameters.some((parameter) => parameter.kind === 'vec4f'), 'the DDGI module should have no vec4f parameters');
    return { label: 'ddgi-camera-volume-pool module', entries };
}

/** The module's resources bound as the module gives them now (its textures follow `prepare`). */
function moduleGroup(device: GPUDevice, layout: GPUBindGroupLayout, shading: ShadingModule): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = [];
    for (const parameter of shading.parameters as readonly ShadingParameter[]) {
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

/** The view, shaded through the platform's shading module: built per phase, since the module's code follows the packing. */
class ViewShader {
    private constructor(
        private readonly device: GPUDevice,
        private readonly shading: ShadingModule,
        private readonly gbufferKernel: ComputeKernel,
        private readonly imageKernel: ComputeKernel,
    ) {}

    static async create(device: GPUDevice, platform: GIPlatformImpl): Promise<ViewShader> {
        const shading = platform.shading;
        assert(shading, 'the platform has no shading module');
        const storage = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({ binding, visibility: COMPUTE, buffer: { type } });
        const gbufferKernel = await platform.kernels.computeKernel({
            label: 'ddgi-camera-volume-pool surfaces',
            modules: [platform.shade.module],
            code: GBUFFER_WGSL,
            entryPoint: 'main',
            ownGroups: [{ label: 'ddgi-camera-volume-pool surfaces io', entries: [storage(0, 'read-only-storage'), storage(1, 'storage')] }],
        });
        const imageKernel = await platform.kernels.computeKernel({
            label: 'ddgi-camera-volume-pool image',
            modules: [],
            code: imageWgsl(shading),
            entryPoint: 'main',
            ownGroups: [moduleGroupLayout(shading), { label: 'ddgi-camera-volume-pool image io', entries: [storage(0, 'read-only-storage'), storage(1, 'read-only-storage'), storage(2, 'storage')] }],
        });
        return new ViewShader(device, shading, gbufferKernel, imageKernel);
    }

    /** albedo / π × E and the coverage per pixel (rgba) of `camera`, reading the field as it is now. */
    async shade(camera: CameraBookmark): Promise<Float32Array> {
        const device = this.device;
        const cameraBuffer = device.createBuffer({ size: 80, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(cameraBuffer, 0, cameraData(camera, WIDTH, HEIGHT));
        const surfaces = device.createBuffer({ size: WIDTH * HEIGHT * GBUFFER_VEC4S * 16, usage: GPUBufferUsage.STORAGE });
        const shaded = device.createBuffer({ size: WIDTH * HEIGHT * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const encoder = device.createCommandEncoder({ label: 'ddgi-camera-volume-pool view' });
        const surfacesPass = encoder.beginComputePass();
        this.gbufferKernel.bind(surfacesPass);
        surfacesPass.setBindGroup(
            1,
            device.createBindGroup({
                layout: this.gbufferKernel.ownLayouts[0],
                entries: [
                    { binding: 0, resource: { buffer: cameraBuffer } },
                    { binding: 1, resource: { buffer: surfaces } },
                ],
            }),
        );
        surfacesPass.dispatchWorkgroups(Math.ceil(WIDTH / 8), Math.ceil(HEIGHT / 8));
        surfacesPass.end();
        const imagePass = encoder.beginComputePass();
        this.imageKernel.bind(imagePass);
        imagePass.setBindGroup(1, moduleGroup(device, this.imageKernel.ownLayouts[0], this.shading));
        imagePass.setBindGroup(
            2,
            device.createBindGroup({
                layout: this.imageKernel.ownLayouts[1],
                entries: [
                    { binding: 0, resource: { buffer: cameraBuffer } },
                    { binding: 1, resource: { buffer: surfaces } },
                    { binding: 2, resource: { buffer: shaded } },
                ],
            }),
        );
        imagePass.dispatchWorkgroups(Math.ceil(WIDTH / 8), Math.ceil(HEIGHT / 8));
        imagePass.end();
        device.queue.submit([encoder.finish()]);
        const image = new Float32Array(await readBuffer(device, shaded, WIDTH * HEIGHT * 16));
        for (const buffer of [cameraBuffer, surfaces, shaded]) buffer.destroy();
        return image;
    }
}

/** The window's slots read back: per slot (probe index order) its state, through the CPU's tile lookup, and its history's update count and warmed-once flag. */
interface WindowSlots {
    readonly state: Uint8Array;
    readonly updates: Uint16Array;
    readonly warmedOnce: Uint8Array;
}

/** Reads the window's probe states from the whole probe-data atlas, finding each slot's tile for the plan's packing (`probeDataTexelIndex`). */
async function readWindowSlots(device: GPUDevice, field: DDGIField, plan: VolumePlan): Promise<WindowSlots> {
    const placed = plan.volumes[0];
    const fieldVolume = field.volumes[0];
    const bytes = await readTextureBytes(device, field.probeData, 8);
    const halves = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const count = placed.grid.probeCount;
    const history = new Uint32Array(await readBuffer(device, fieldVolume.probeHistory, count * PROBE_HISTORY_WORDS * 4));
    const [nx, , nz] = placed.grid.counts;
    const state = new Uint8Array(count);
    const updates = new Uint16Array(count);
    const warmedOnce = new Uint8Array(count);
    for (let index = 0; index < count; index++) {
        const slot: [number, number, number] = [index % nx, Math.floor(index / (nx * nz)), Math.floor(index / nx) % nz];
        // rgba16float: the state is the fourth half of the probe's texel.
        state[index] = Math.round(halfToFloat(halves[probeDataTexelIndex(plan, placed, slot) * 4 + 3]));
        const base = index * PROBE_HISTORY_WORDS;
        updates[index] = history[base + PROBE_HISTORY_WORD.updates] & PROBE_HISTORY_UPDATES.countMask;
        warmedOnce[index] = (history[base + PROBE_HISTORY_WORD.scheduleAndFlags] & PROBE_HISTORY_FLAG.warmedOnce) !== 0 ? 1 : 0;
    }
    return { state, updates, warmedOnce };
}

/** The slots whose window probes entered after the window moved from `before` to `after` (scroll.ts's rule; ddgi-camera-volume's twin). */
function enteredSlots(counts: Vec3, before: Vec3, after: Vec3): number[] {
    const moved = [0, 1, 2].map((axis) => after[axis] - before[axis]);
    if (moved.every((planes) => planes === 0)) return [];
    const [nx, , nz] = counts;
    const slots: number[] = [];
    const total = counts[0] * counts[1] * counts[2];
    for (let index = 0; index < total; index++) {
        const slot = [index % nx, Math.floor(index / (nx * nz)), Math.floor(index / nx) % nz];
        const entered = slot.some((value, axis) => {
            const windowProbe = windowProbeOf(value, after[axis], counts[axis]);
            return (moved[axis] > 0 && windowProbe >= counts[axis] - moved[axis]) || (moved[axis] < 0 && windowProbe < -moved[axis]);
        });
        if (entered) slots.push(index);
    }
    return slots;
}

/** Check 1's tally over one phase's flight. */
class ScrollTally {
    framesChecked = 0;
    movedFrames = 0;
    enteringChecked = 0;
    /** Entering slots whose tile still says the plane that left: not reset (a stale tile). */
    enteringStale = 0;
    /** Entering slots whose first update this frame switched them off (inside geometry, or no surface nearby). */
    enteringSwitchedOff = 0;
    activeTooEarly = 0;
    firstProblem = '';

    checkFrame(slots: WindowSlots, entered: readonly number[], frame: number): void {
        this.framesChecked++;
        if (entered.length > 0) this.movedFrames++;
        for (const slot of entered) {
            this.enteringChecked++;
            // Reset this frame and updated at most once since: still warming (state 3 ends only after the second
            // update), or switched off by that first update (off probes are never sampled either).
            const state = slots.state[slot];
            const updates = slots.updates[slot];
            const warmingStill = state === PROBE_STATE.notUpdatedYet && updates <= 1 && (updates === 0 || slots.warmedOnce[slot] === 1);
            const switchedOff = state === PROBE_STATE.offInsideGeometry || state === PROBE_STATE.offNoSurfaceNearby;
            if (switchedOff) this.enteringSwitchedOff++;
            if (!warmingStill && !switchedOff) {
                this.enteringStale++;
                this.firstProblem ||= `frame ${frame}: entering slot ${slot} reads state ${state} with ${updates} updates since its reset (a stale tile)`;
            }
        }
        for (let slot = 0; slot < slots.state.length; slot++) {
            if (slots.state[slot] === PROBE_STATE.active && slots.updates[slot] < 2) {
                this.activeTooEarly++;
                this.firstProblem ||= `frame ${frame}: slot ${slot} is active after ${slots.updates[slot]} blended updates`;
            }
        }
    }

    summary(): Record<string, number | string> {
        return {
            framesChecked: this.framesChecked,
            movedFrames: this.movedFrames,
            enteringChecked: this.enteringChecked,
            enteringStale: this.enteringStale,
            enteringSwitchedOff: this.enteringSwitchedOff,
            activeTooEarly: this.activeTooEarly,
            firstProblem: this.firstProblem,
        };
    }
}

/** What one phase measured. */
interface Phase {
    readonly packing: AtlasPacking;
    readonly moduleVersion: number;
    readonly atlasLayers: number;
    readonly atlasBytes: number;
    readonly memoryBytes: number;
    readonly memoryFixed: boolean;
    readonly recompiles: number;
    readonly planesCleared: number;
    readonly scroll: ScrollTally;
    readonly image: Float32Array;
}

function planesCleared(ddgi: DDGITechnique): number {
    return (ddgi.counters as Record<string, number>)['planes cleared (total)'] ?? 0;
}

/** One phase: the packing set (and prepared again unless it's the scene's first), then the frames, the checks' readings and the view. */
async function runPhase(device: GPUDevice, platform: GIPlatformImpl, ddgi: DDGITechnique, packing: AtlasPacking, first: boolean, log: (line: string) => void): Promise<Phase> {
    if (!first) {
        // The switch at run time: the setting, then prepare, which rebuilds every kernel and the module's code.
        ddgi.settings.atlasPacking = packing;
        await ddgi.prepare();
    }
    const field = ddgi.field;
    assert(field, 'DDGI has no field after prepare');
    assert(field.atlasPacking === packing, `the field is packed ${field.atlasPacking}, the setting says ${packing}`);
    const shading = platform.shading;
    assert(shading instanceof DDGIShadingModule, "the platform's shading module isn't DDGI's");
    assert(shading.atlasPacking === packing, `the shading module is built for ${shading.atlasPacking}, the field is ${packing}`);
    assert(shading.version === DDGI_SHADING_VERSIONS[packing], `the shading module's version is ${shading.version}, ${packing} is ${DDGI_SHADING_VERSIONS[packing]}`);
    assert(field.volumes.length === 2 && field.volumes[0].followsCamera, 'the camera-following volume should come first (priority 1)');
    const plan = planVolumes(volumeSettingsList(ddgi.settings), device.limits.maxTextureArrayLayers, packing);
    const { probeData } = field.layout;
    assert(
        plan.atlasCounts.join() === [probeData.width, probeData.layers, probeData.height].join(),
        `the plan's atlas ${plan.atlasCounts.join(' x ')} isn't the field's ${probeData.width} x ${probeData.layers} x ${probeData.height}`,
    );
    plan.volumes.forEach((placed, index) => {
        assert(placed.probeBase === field.volumes[index].probeBase && placed.layerBase === field.volumes[index].layerBase, `volume ${index}: the plan places it elsewhere than the field`);
    });
    const shader = await ViewShader.create(device, platform);

    const recompilesBefore = platform.stats.recompiles;
    const frame = (position: Vec3): void => {
        const input = frameInput(UNITS);
        const encoder = device.createCommandEncoder({ label: 'ddgi-camera-volume-pool frame' });
        platform.encode(encoder, { ...input, camera: { ...input.camera, position: [...position] } });
        device.queue.submit([encoder.finish()]);
    };
    const cameraWindow = (): Vec3 => {
        const volumes = ddgi.field?.volumes;
        assert(volumes, 'no field');
        return volumes[0].window;
    };

    // At rest at the start: the window jumps to the camera on the first frame, then the field fills in.
    for (let index = 0; index < SETTLE_FRAMES; index++) {
        frame(FLIGHT[0]);
        if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
    }
    await device.queue.onSubmittedWorkDone();
    // Measured from here: the first frames may make buffers that wait for their first use (the probe reset's), and
    // the scene's first frame jumps the window from wherever the set-up frames' camera put it.
    const memoryBefore = ddgi.memoryBytes;
    const planesBefore = planesCleared(ddgi);

    // The flight: every frame, the window's slots read back and checked (check 1).
    const scroll = new ScrollTally();
    const counts = field.volumes[0].grid.counts;
    const frames = flightFrames();
    for (let index = 1; index <= frames; index++) {
        const before = cameraWindow();
        frame(flightAt(index));
        const after = cameraWindow();
        await device.queue.onSubmittedWorkDone();
        scroll.checkFrame(await readWindowSlots(device, field, plan), enteredSlots(counts, before, after), index);
    }
    const memoryAfterFlight = ddgi.memoryBytes;

    // At rest at the end, then the view (check 2).
    for (let index = 0; index < END_FRAMES; index++) {
        frame(FLIGHT[FLIGHT.length - 1]);
        if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
    }
    await device.queue.onSubmittedWorkDone();
    const recompiles = platform.stats.recompiles - recompilesBefore;
    const image = await shader.shade(VIEW);
    const phase: Phase = {
        packing,
        moduleVersion: shading.version,
        atlasLayers: probeData.layers,
        atlasBytes: fieldBytes(field.layout),
        memoryBytes: memoryBefore,
        memoryFixed: memoryAfterFlight === memoryBefore && ddgi.memoryBytes === memoryBefore,
        recompiles,
        planesCleared: planesCleared(ddgi) - planesBefore,
        scroll,
        image,
    };
    const tally = scroll;
    log(
        `${packing}: module version ${phase.moduleVersion}, ${phase.atlasLayers} atlas layers, DDGI ${(phase.memoryBytes / 1e6).toFixed(2)} MB (atlases ${(phase.atlasBytes / 1e6).toFixed(2)} MB); ` +
            `flight ${frames} frames, the window moved in ${tally.movedFrames}, ${phase.planesCleared} planes cleared; ` +
            `${tally.enteringChecked} entering slots checked, ${tally.enteringStale} stale, ${tally.enteringSwitchedOff} switched off by their first update; ` +
            `${tally.activeTooEarly} slot-frames active before 2 updates; ${recompiles} recompiles${tally.firstProblem ? ` (first problem: ${tally.firstProblem})` : ''}`,
    );
    return phase;
}

/** How far `values` are from `reference` over the picked floats: the sum of |difference| over the sum of |reference|. */
function difference(values: Float32Array, reference: Float32Array, pick: (index: number) => boolean): number {
    let differenceSum = 0;
    let referenceSum = 0;
    for (let index = 0; index < reference.length; index++) {
        if (!pick(index)) continue;
        differenceSum += Math.abs(values[index] - reference[index]);
        referenceSum += Math.abs(reference[index]);
    }
    return differenceSum / Math.max(referenceSum, 1e-30);
}
const IMAGE_PART = {
    irradiance: (index: number) => index % 4 < 3,
    coverage: (index: number) => index % 4 === 3,
} as const;

await runGpuTest(
    async ({ device, log }) => {
        releaseDeviceOnPageHide(device);
        const cameraVolume: DDGIVolumeSettings = { center: FLIGHT[0], size: WINDOW_SIZE, spacing: WINDOW_SPACING, follow: 'camera', priority: 1 };
        const scene = await createDdgiScene(device, SCENE, { volumes: [cameraVolume, FIXED_VOLUME], atlasPacking: PHASES[0] }, { gpuTiming: false });
        const { platform, ddgi } = scene;
        const phases: Phase[] = [];
        try {
            for (const [index, packing] of PHASES.entries()) phases.push(await runPhase(device, platform, ddgi, packing, index === 0, log));
        } finally {
            platform.dispose();
        }
        const [rows, pool, rowsAgain] = phases;

        // 2. The same light: the pool against a layer per row, beside two layer-per-row runs.
        const light = {
            irradiance: { pool: difference(pool.image, rows.image, IMAGE_PART.irradiance), rowsAgain: difference(rowsAgain.image, rows.image, IMAGE_PART.irradiance) },
            coverage: { pool: difference(pool.image, rows.image, IMAGE_PART.coverage), rowsAgain: difference(rowsAgain.image, rows.image, IMAGE_PART.coverage) },
        };
        for (const [what, gaps] of Object.entries(light)) {
            log(`2. the view's ${what}: the pool ${(100 * gaps.pool).toFixed(4)}% from a layer per row (two layer-per-row runs ${(100 * gaps.rowsAgain).toFixed(4)}%)`);
        }
        const savedBytes = rows.memoryBytes - pool.memoryBytes;
        log(`4. memory: DDGI ${(rows.memoryBytes / 1e6).toFixed(2)} MB a layer per row, ${(pool.memoryBytes / 1e6).toFixed(2)} MB as a pool (saved ${(savedBytes / 1e6).toFixed(2)} MB), ${(rowsAgain.memoryBytes / 1e6).toFixed(2)} MB after switching back`);

        const report = {
            scene: SCENE,
            units: UNITS,
            phases: phases.map((phase) => ({
                packing: phase.packing,
                moduleVersion: phase.moduleVersion,
                atlasLayers: phase.atlasLayers,
                atlasBytes: phase.atlasBytes,
                memoryBytes: phase.memoryBytes,
                memoryFixed: phase.memoryFixed,
                recompiles: phase.recompiles,
                planesCleared: phase.planesCleared,
                scroll: phase.scroll.summary(),
            })),
            light,
            savedBytes,
        };
        drawPanels(phases);

        // The checks, after everything is logged, so a failed run can still be read.
        const failures: string[] = [];
        for (const phase of phases) {
            const tally = phase.scroll;
            if (tally.movedFrames === 0) failures.push(`${phase.packing}: the window never moved`);
            if (tally.enteringStale > 0 || tally.activeTooEarly > 0) failures.push(`1. ${phase.packing}: ${tally.enteringStale} stale entering slots, ${tally.activeTooEarly} slot-frames active too early (${tally.firstProblem})`);
            if (phase.recompiles !== 0) failures.push(`3. ${phase.packing}: ${phase.recompiles} kernels compiled during the frames`);
            if (phase.planesCleared !== rows.planesCleared) failures.push(`3. ${phase.packing}: the window cleared ${phase.planesCleared} planes, the first phase ${rows.planesCleared}`);
            if (!phase.memoryFixed) failures.push(`4. ${phase.packing}: DDGI's memory changed during the frames`);
        }
        for (const [what, gaps] of Object.entries(light)) {
            if (gaps.pool > 2 * gaps.rowsAgain + RUN_SLACK) failures.push(`2. the pool's ${what} is ${(100 * gaps.pool).toFixed(3)}% from a layer per row's, two layer-per-row runs ${(100 * gaps.rowsAgain).toFixed(3)}%`);
        }
        if (rowsAgain.moduleVersion !== rows.moduleVersion || pool.moduleVersion === rows.moduleVersion) failures.push(`3. module versions ${phases.map((phase) => phase.moduleVersion).join(', ')}: should change with the packing and come back`);
        if (!(pool.atlasLayers < rows.atlasLayers)) failures.push(`4. the pool needs ${pool.atlasLayers} layers, a layer per row ${rows.atlasLayers}`);
        // Nothing but the atlases depends on the packing, so the pool saves exactly the atlas bytes its plan does.
        if (savedBytes !== rows.atlasBytes - pool.atlasBytes) failures.push(`4. the pool saved ${savedBytes} B of DDGI's memory, its atlases ${rows.atlasBytes - pool.atlasBytes} B`);
        if (rowsAgain.memoryBytes !== rows.memoryBytes) failures.push(`4. after switching back DDGI takes ${rowsAgain.memoryBytes} B, before ${rows.memoryBytes} B`);
        if (failures.length > 0) throw new Error(`${failures.join('; ')}. Every check: ${JSON.stringify(report)}`);
        return report;
    },
    { optionalFeatures: ['texture-formats-tier1', 'subgroups', 'timestamp-query'] },
);

/** Display value for a linear GI value: `scale` maps the image mean to 0.25, then sRGB. */
function display(value: number, scale: number): number {
    const linear = Math.min(1, Math.max(0, value * scale));
    const srgb = linear <= 0.0031308 ? 12.92 * linear : 1.055 * linear ** (1 / 2.4) - 0.055;
    return Math.round(255 * srgb);
}

/** Each phase's view after the flight, and |pool - layer per row| DIFFERENCE_GAIN times brighter, in one row. */
function drawPanels(phases: readonly Phase[]): void {
    const caption = 22;
    const [rows, pool] = phases;
    let sum = 0;
    for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) sum += rows.image[pixel * 4] + rows.image[pixel * 4 + 1] + rows.image[pixel * 4 + 2];
    const mean = Math.max(1e-9, sum / (3 * WIDTH * HEIGHT));
    const scale = 0.25 / mean;
    const panels: { title: string; pixel: (pixel: number) => [number, number, number] }[] = phases.map((phase, index) => ({
        title: `${index + 1}. ${phase.packing}`,
        pixel: (pixel: number) => [0, 1, 2].map((channel) => display(phase.image[pixel * 4 + channel], scale)) as [number, number, number],
    }));
    panels.push({
        title: `|pool - layer per row|, ${DIFFERENCE_GAIN}x`,
        pixel: (pixel) => {
            let gap = 0;
            for (let channel = 0; channel < 3; channel++) gap += Math.abs(pool.image[pixel * 4 + channel] - rows.image[pixel * 4 + channel]);
            const grey = Math.round(255 * Math.min(1, (gap / 3) * (DIFFERENCE_GAIN / mean)));
            return [grey, grey, grey];
        },
    });
    const columns = panels.length;
    const canvas = document.createElement('canvas');
    canvas.width = columns * WIDTH;
    canvas.height = Math.ceil(panels.length / columns) * (HEIGHT + caption);
    canvas.style.width = '1240px';
    const context = canvas.getContext('2d');
    if (!context) return;
    context.fillStyle = '#111';
    context.fillRect(0, 0, canvas.width, canvas.height);
    panels.forEach((panel, index) => {
        const image = context.createImageData(WIDTH, HEIGHT);
        for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) image.data.set([...panel.pixel(pixel), 255], pixel * 4);
        const x = (index % columns) * WIDTH;
        const y = Math.floor(index / columns) * (HEIGHT + caption);
        context.putImageData(image, x, y + caption);
        context.fillStyle = '#eee';
        context.font = '18px sans-serif';
        context.fillText(panel.title, x + 6, y + 17);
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
