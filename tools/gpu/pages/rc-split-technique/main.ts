/**
 * SRC.5b: Split RC as a technique on the GI platform (`SplitRcTechnique`,
 * `packages/ddgi-core/src/techniques/radiance-cascades/split/technique.ts`),
 * engine-free, set up as `radiance-cache-probes` is: a `GIPlatformImpl`, the
 * technique attached as its output, and a screen drawn by primary rays
 * through the platform's tracer (`screen.ts`).
 *
 * The platform's tracer and hit shading trace the solver's rays in one
 * kernel (`platform-transport.ts`), and the world positions are rebuilt
 * from the screen's depth (`positions.ts`). The scenes and limits are
 * `rc-split-solver`'s, whose answers are worked out by hand:
 *
 * 1. **A closed box that glows the same everywhere,** three heights, so
 *    hits land in every cascade: every pixel gets the glow.
 * 2. **A glowing ceiling over half the sky:** each pixel gets the share
 *    `(1 - sin θ) / 2` of the ceiling's light and the rest of the sky's.
 * 3. **An open sky** (the ceiling moved 1 km away, the history reset): the
 *    first frame shows only the sky's colour, and after that every pixel
 *    gets the sky.
 *
 * Every scene runs twice: with signed-float normals and depth in a float
 * texture, and with 0..1 normals and a reversed depth buffer. Also checked:
 * the world positions against the floor points the camera sees, and the
 * shading module's `giIrradiance` against the irradiance texture it reads.
 *
 * Then the one-kernel trace is timed against the stand-alone transport's
 * four passes (nearest hit, shade, shadow rays, add the direct light) on the
 * same rays, back to back, alternating, on the half-covered sky with a
 * point light, at 512 × 512.
 *
 * `pnpm test:gpu --filter rc-split-technique`
 */

import type { FrameCamera, FrameInput } from '../../../../packages/ddgi-core/src/platform/contract/frame.ts';
import type { InstanceHandle, MaterialHandle } from '../../../../packages/ddgi-core/src/platform/contract/handles.ts';
import type { SceneApi } from '../../../../packages/ddgi-core/src/platform/contract/scene.ts';
import type { GpuTimerScope } from '../../../../packages/ddgi-core/src/platform/contract/timing.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/ddgi-core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/ddgi-core/src/platform/gi-platform.ts';
import { GpuTimer } from '../../../../packages/ddgi-core/src/platform/timing/gpu-timer.ts';
import { cascadeOfDistance } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/cells.ts';
import type { SplitRcOptions } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/solver.ts';
import { SplitRcTechnique } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/technique.ts';
import { SPLIT_RC_SHADING_PARAMETER } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/technique-shading.ts';
import { RESULT_BYTES, RESULT_FLOAT } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
import { NO_RAY } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/rays.ts';
import { createRcTransport, type RcRGB } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/transport.ts';
import { assert, drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { readBuffer } from '../rc-split-shared/util.ts';
import { downCamera, PageScreen, pixelPoint, type DownView, type ScreenStorage, type Vector } from './screen.ts';

// ---------------------------------------------------------------------------
// rc-split-solver's settings and limits (see that page for why each is what it is)
// ---------------------------------------------------------------------------

/** Frames of rays before the box is checked. */
const FRAMES = 10;
/** A pixel's largest error where the light is the same from every direction: only rounding is in the way. */
const FLAT_TOLERANCE = 2e-3;
/** The half-covered sky's largest and mean pixel error, as a share of the ceiling's light. */
const CEILING_TOLERANCE = 0.08;
const CEILING_MEAN_TOLERANCE = 0.015;
/** Frames before the half-covered and open skies are checked. */
const CEILING_FRAMES = 60;
const SETTINGS: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 1024 };

/** Pixels along each side of the screen. */
const SIDE = 48;
/** How far a rebuilt world position may be from the floor point its pixel shows: depth's rounding, well under a millimetre. */
const POSITION_TOLERANCE = 1e-4;

/** The two ways of storing the screen each scene runs with. */
const STORAGES: readonly ScreenStorage[] = [
    { name: 'float depth, signed-float normals', normalEncoding: 'snorm-float', depth: 'r32float' },
    { name: 'reversed depth buffer, 0..1 normals', normalEncoding: 'unorm', depth: 'depth32float' },
];

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** Two triangles for a rectangle given by a corner and its two edges, as a triangle soup. */
function rectangle(corner: Vector, edgeA: Vector, edgeB: Vector): number[] {
    const at = (a: number, b: number) => [corner[0] + edgeA[0] * a + edgeB[0] * b, corner[1] + edgeA[1] * a + edgeB[1] * b, corner[2] + edgeA[2] * a + edgeB[2] * b];
    return [...at(0, 0), ...at(1, 0), ...at(1, 1), ...at(0, 0), ...at(1, 1), ...at(0, 1)];
}

/** A mesh of the platform from a triangle soup: every corner its own vertex. */
function soupMesh(scene: SceneApi, positions: number[], label: string) {
    const vertices = positions.length / 3;
    return scene.createMesh({ positions: Float32Array.from(positions), indices: Uint32Array.from({ length: vertices }, (_, index) => index), label });
}

// ---------------------------------------------------------------------------
// A run: one platform, the technique, a screen
// ---------------------------------------------------------------------------

interface Run {
    readonly platform: GIPlatformImpl;
    readonly technique: SplitRcTechnique;
    readonly screen: PageScreen;
    /** Runs frames at the view: the host's encode, the page's screen, the platform's screen stage. */
    frames(view: DownView, count: number): Promise<void>;
    /** Frames of the platform alone until its trees are built, so the technique's next frame sees the scene as it is now. */
    settle(view: DownView): Promise<void>;
    dispose(): void;
}

async function startRun(device: GPUDevice, storage: ScreenStorage, settings: SplitRcOptions, side: number, describe: (scene: SceneApi) => void): Promise<Run> {
    const platform = new GIPlatformImpl(device, { label: `rc-split-technique ${storage.name}` });
    const technique = platform.addTechnique(new SplitRcTechnique(settings));
    platform.setOutput(technique);
    await platform.prepare();
    describe(platform.scene);
    const screen = await PageScreen.create(platform, device, storage, side);
    const reversed = storage.depth === 'depth32float';
    const input = (camera: FrameCamera): FrameInput => ({ deltaTime: 1 / 60, budget: { units: 0 }, camera });
    const run: Run = {
        platform,
        technique,
        screen,
        async frames(view, count) {
            const camera = downCamera(view, reversed);
            for (let frame = 0; frame < count; frame++) {
                const encoder = device.createCommandEncoder({ label: 'rc-split-technique frame' });
                platform.encode(encoder, input(camera));
                screen.encode(encoder, camera, view);
                platform.encodeScreen(encoder, screen.screen);
                device.queue.submit([encoder.finish()]);
            }
            await device.queue.onSubmittedWorkDone();
        },
        async settle(view) {
            const camera = downCamera(view, reversed);
            for (let round = 0; round < 2; round++) {
                const encoder = device.createCommandEncoder({ label: 'rc-split-technique settle' });
                platform.encode(encoder, input(camera));
                device.queue.submit([encoder.finish()]);
                await platform.rays.whenBuilt();
            }
            await device.queue.onSubmittedWorkDone();
            assert(!platform.rays.building, 'the platform still reports trees building');
        },
        dispose() {
            screen.dispose();
            platform.dispose();
        },
    };
    return run;
}

// ---------------------------------------------------------------------------
// Readbacks and comparisons
// ---------------------------------------------------------------------------

/** The technique's irradiance: four floats a pixel. */
async function readIrradiance(device: GPUDevice, run: Run, side: number): Promise<Float32Array> {
    const texture = run.technique.irradiance;
    assert(texture && texture.width === side && texture.height === side, `the irradiance texture should be ${side} x ${side}`);
    return halves(await readTexture(device, texture, 8, side, side));
}

/** The largest difference of any pixel from its answer (irradiance over π), as a share of `scale`, and the mean. */
function errors(what: string, shaded: Float32Array, view: DownView, answerAt: (point: Vector) => readonly number[], scale: number) {
    let largest = 0;
    let sum = 0;
    let count = 0;
    for (let y = 0; y < view.side; y++) {
        for (let x = 0; x < view.side; x++) {
            const index = y * view.side + x;
            assert(shaded[index * 4 + 3] === 1, `${what}: pixel ${index} has no known irradiance`);
            const answer = answerAt(pixelPoint(view, x, y));
            for (let channel = 0; channel < 3; channel++) {
                const error = Math.abs(shaded[index * 4 + channel] / Math.PI - answer[channel]) / scale;
                assert(Number.isFinite(error), `${what}: pixel ${index} is not a finite number`);
                largest = Math.max(largest, error);
                sum += error;
                count += 1;
            }
        }
    }
    return { largest, mean: sum / count };
}

/** The world positions the technique rebuilt from depth, against the floor points the pixels show. */
async function checkPositions(device: GPUDevice, run: Run, view: DownView, what: string): Promise<number> {
    const texture = run.technique.worldPositions;
    assert(texture, `${what}: no world positions`);
    const bytes = await readTexture(device, texture, 16, view.side, view.side);
    const positions = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    let largest = 0;
    for (let y = 0; y < view.side; y++) {
        for (let x = 0; x < view.side; x++) {
            const index = (y * view.side + x) * 4;
            assert(positions[index + 3] === 1, `${what}: pixel (${x}, ${y}) has no surface in the world positions`);
            const point = pixelPoint(view, x, y);
            largest = Math.max(largest, ...[0, 1, 2].map((axis) => Math.abs(positions[index + axis] - point[axis])));
        }
    }
    assert(largest < POSITION_TOLERANCE, `${what}: a world position is ${(largest * 1000).toFixed(3)} mm from the floor point its pixel shows`);
    return largest;
}

/**
 * The shading module's `giIrradiance` at every pixel's `screenUV`, through
 * its `globalsCode`, against the texture it reads: the texture's rgb where
 * alpha is 1 and nothing where it is 0. Also `giCoverage`, which is 1.
 * Returns how many pixels had no light known.
 */
async function checkShadingModule(device: GPUDevice, run: Run, side: number, what: string): Promise<number> {
    const module = run.technique.shading;
    const texture = module.parameters[0].kind === 'texture' ? module.parameters[0].texture() : null;
    assert(texture && texture === run.technique.irradiance, `${what}: the shading module should read the irradiance texture`);
    const code = /* wgsl */ `
${module.globalsCode(0)}
@group(1) @binding(0) var<storage, read_write> pageOut: array<vec4f>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(${SPLIT_RC_SHADING_PARAMETER});
    if (any(id.xy >= size)) {
        return;
    }
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let up = vec3f(0.0, 1.0, 0.0);
    pageOut[id.y * size.x + id.x] = vec4f(giIrradianceAt(vec3f(0.0), up, -up, uv), giCoverageAt(vec3f(0.0), up));
}
`;
    const textureLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } }] });
    const outputLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
    const pipeline = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [textureLayout, outputLayout] }),
        compute: { module: device.createShaderModule({ label: 'rc-split-technique shading module', code }), entryPoint: 'main' },
    });
    const output = device.createBuffer({ size: side * side * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    try {
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: textureLayout, entries: [{ binding: 0, resource: texture.createView() }] }));
        pass.setBindGroup(1, device.createBindGroup({ layout: outputLayout, entries: [{ binding: 0, resource: { buffer: output } }] }));
        pass.dispatchWorkgroups(Math.ceil(side / 8), Math.ceil(side / 8));
        pass.end();
        device.queue.submit([encoder.finish()]);
        const read = new Float32Array(await readBuffer(device, output));
        const stored = await readIrradiance(device, run, side);
        let unknown = 0;
        for (let pixel = 0; pixel < side * side; pixel++) {
            const known = stored[pixel * 4 + 3] > 0;
            if (!known) unknown += 1;
            for (let channel = 0; channel < 3; channel++) {
                const expected = known ? stored[pixel * 4 + channel] : 0;
                assert(read[pixel * 4 + channel] === expected, `${what}: giIrradiance gives ${read[pixel * 4 + channel]} at pixel ${pixel}, channel ${channel}; the texture holds ${expected}`);
            }
            assert(read[pixel * 4 + 3] === 1, `${what}: giCoverage gives ${read[pixel * 4 + 3]} at pixel ${pixel}`);
        }
        return unknown;
    } finally {
        output.destroy();
    }
}

// ---------------------------------------------------------------------------
// 1. A closed box that glows the same everywhere
// ---------------------------------------------------------------------------

async function furnaceChecks(device: GPUDevice, storage: ScreenStorage) {
    const glow: RcRGB = [0.4, 0.2, 0.1];
    const low: Vector = [-1.5, 0, -1.5];
    // rc-split-solver's three boxes, 3 m wide: under a ceiling 5 cm up most hits are in the first
    // cascade, under one 25 cm up in the second, in a room 2 m high in the third and the last.
    const boxes = [
        { height: 0.05, expectedCascades: [0] },
        { height: 0.25, expectedCascades: [1] },
        { height: 2, expectedCascades: [2, 3] },
    ] as const;
    const instances: InstanceHandle[] = [];
    const run = await startRun(device, storage, SETTINGS, SIDE, (scene) => {
        const material = scene.createMaterial({ albedo: [0, 0, 0], emissive: glow, emissiveIntensity: 1, doubleSided: true, label: 'glow' });
        for (const { height } of boxes) {
            const size: Vector = [3, height, 3];
            const positions = [
                ...rectangle(low, [size[0], 0, 0], [0, 0, size[2]]),
                ...rectangle([low[0], size[1], low[2]], [size[0], 0, 0], [0, 0, size[2]]),
                ...rectangle(low, [size[0], 0, 0], [0, size[1], 0]),
                ...rectangle([low[0], 0, low[2] + size[2]], [size[0], 0, 0], [0, size[1], 0]),
                ...rectangle(low, [0, 0, size[2]], [0, size[1], 0]),
                ...rectangle([low[0] + size[0], 0, low[2]], [0, 0, size[2]], [0, size[1], 0]),
            ];
            const mesh = soupMesh(scene, positions, `box ${height} m`);
            instances.push(scene.createInstance({ mesh, materials: [material], transform: IDENTITY, visible: false, label: `box ${height} m` }));
        }
    });
    try {
        const results: Record<string, unknown> = {};
        for (const [index, { height, expectedCascades }] of boxes.entries()) {
            const what = `${storage.name}: a glowing box ${height} m high`;
            instances.forEach((instance, other) => run.platform.scene.setVisible(instance, other === index));
            // The camera inside the box, under its ceiling; the pixels on its floor, 0.75 m across.
            const view: DownView = { centre: [0.03, 0, 0.02], height: Math.min(0.4, height * 0.8), pitch: 0.0156, side: SIDE };
            await run.settle(view);
            run.technique.resetHistory();
            await run.frames(view, FRAMES);
            const shaded = await readIrradiance(device, run, SIDE);
            const result = errors(what, shaded, view, () => glow, Math.max(...glow));
            assert(result.largest < FLAT_TOLERANCE, `${what}: a pixel is ${(result.largest * 100).toFixed(2)}% off the box's light`);
            const positionError = await checkPositions(device, run, view, what);

            // Where the last frame's hits landed, from what the platform's trace wrote: every ray must
            // hit the box, and the cascades this height is here for must get hits.
            const solver = run.technique.solver;
            assert(solver?.deposits.results && solver.rays.buffers, `${what}: the solver should have traced rays`);
            const traced = new Float32Array(await readBuffer(device, solver.deposits.results));
            const sources = new Uint32Array(await readBuffer(device, solver.rays.buffers.raySources));
            const hitsPerCascade = new Array<number>(solver.settings.cascades).fill(0);
            sources.forEach((source, lane) => {
                if (source === NO_RAY) return;
                const distance = traced[lane * (RESULT_BYTES / 4) + RESULT_FLOAT.distance];
                assert(distance > 0, `${what}: a ray left the closed box (distance ${distance})`);
                hitsPerCascade[cascadeOfDistance(solver.settings, 0, distance)] += 1;
            });
            for (const cascade of expectedCascades) {
                assert(hitsPerCascade[cascade] > SIDE * SIDE * 0.1, `${what}: only ${hitsPerCascade[cascade]} hits landed in cascade ${cascade} (${hitsPerCascade})`);
            }
            const stats = await run.technique.readStats();
            assert(stats.cascades.every(({ probes }) => probes > 0), `${what}: every cascade should have probes: ${stats.cascades.map(({ probes }) => probes)}`);
            results[`${height} m high`] = { largestError: result.largest, positionErrorMetres: positionError, hitsPerCascade, probes: stats.cascades.map(({ probes }) => probes) };
        }
        return results;
    } finally {
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// 2 and 3. A floor under the sky, half covered and open
// ---------------------------------------------------------------------------

const SKY: RcRGB = [0.1, 0.3, 0.6];
const CEILING: RcRGB = [0.9, 0.5, 0.2];
const CEILING_HEIGHT = 1;

/** The floor, 400 m wide, and a ceiling as wide that starts at x = 0 and covers x > 0. */
function describeSkyScene(scene: SceneApi): { ceiling: InstanceHandle; floorMaterial: MaterialHandle } {
    // Front faces up for the floor and down for the ceiling; both double-sided all the same.
    const floor = soupMesh(scene, rectangle([-200, 0, -200], [0, 0, 400], [400, 0, 0]), 'floor');
    const cover = soupMesh(scene, rectangle([0, CEILING_HEIGHT, -200], [400, 0, 0], [0, 0, 400]), 'ceiling');
    const floorMaterial = scene.createMaterial({ albedo: [0.5, 0.5, 0.5], doubleSided: true, label: 'floor' });
    const ceilingMaterial = scene.createMaterial({ albedo: [0, 0, 0], emissive: CEILING, emissiveIntensity: 1, doubleSided: true, label: 'ceiling' });
    scene.createInstance({ mesh: floor, materials: [floorMaterial], transform: IDENTITY, label: 'floor' });
    const ceiling = scene.createInstance({ mesh: cover, materials: [ceilingMaterial], transform: IDENTITY, label: 'ceiling' });
    scene.setEnvironment({ type: 'color', color: SKY, intensity: 1 });
    return { ceiling, floorMaterial };
}

/** The share of the cosine-weighted sky the ceiling covers from a floor point at x: the edge is at x = 0. */
function shareOfCeiling(x: number): number {
    return (1 - -x / Math.hypot(x, CEILING_HEIGHT)) / 2;
}

async function skyChecks(device: GPUDevice, storage: ScreenStorage) {
    let ceiling: InstanceHandle | null = null;
    const run = await startRun(device, storage, { ...SETTINGS, maxProbes: 4096 }, SIDE, (scene) => {
        ceiling = describeSkyScene(scene).ceiling;
    });
    try {
        // rc-split-solver's patch: 3 m across the ceiling's edge, a pixel a first-cascade cell.
        const view: DownView = { centre: [0.03, 0, 0.02], height: 0.4, pitch: 0.0625, side: SIDE };
        await run.settle(view);
        run.technique.resetHistory();
        await run.frames(view, CEILING_FRAMES);
        const covered = await readIrradiance(device, run, SIDE);
        const what = `${storage.name}: a half-covered sky`;
        const halfCovered = errors(
            what,
            covered,
            view,
            (point) => {
                const share = shareOfCeiling(point[0]);
                return [0, 1, 2].map((channel) => share * CEILING[channel] + (1 - share) * SKY[channel]);
            },
            Math.max(...CEILING),
        );
        assert(halfCovered.largest < CEILING_TOLERANCE, `${what}: a pixel is ${(halfCovered.largest * 100).toFixed(1)}% of the ceiling's light off`);
        assert(halfCovered.mean < CEILING_MEAN_TOLERANCE, `${what}: the pixels are ${(halfCovered.mean * 100).toFixed(2)}% of the ceiling's light off on average`);
        // Across the patch the ceiling's share goes from 9% to 91%: the pixels must follow it.
        const red = (index: number) => covered[index * 4] / Math.PI;
        const farLeft = red(24 * SIDE);
        const farRight = red(24 * SIDE + SIDE - 1);
        assert(farRight - farLeft > 0.5, `${what}: the ceiling's light should grow across the patch: ${farLeft} at one side, ${farRight} at the other`);
        const positionError = await checkPositions(device, run, view, what);
        await checkShadingModule(device, run, SIDE, what);

        // The ceiling 1 km away: an open sky. The probes are reset, as they hold the ceiling's light.
        assert(ceiling, 'the scene should have a ceiling');
        const away = [...IDENTITY];
        away[12] = 1000;
        run.platform.scene.setTransform(ceiling, away);
        await run.settle(view);
        run.technique.resetHistory();
        await run.frames(view, 1);
        const first = await readIrradiance(device, run, SIDE);
        let lit = 0;
        for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
            if (first[pixel * 4 + 3] === 0) continue;
            const share = first[pixel * 4 + 2] / Math.PI / SKY[2];
            if (share > 0) lit += 1;
            for (let channel = 0; channel < 3; channel++) {
                const value = first[pixel * 4 + channel] / Math.PI;
                assert(share <= 1.003 && Math.abs(value - share * SKY[channel]) < 2e-3, `${storage.name}: the first frame after a reset: pixel ${pixel} is not a share of the sky`);
            }
        }
        assert(lit > (SIDE * SIDE) / 2, `${storage.name}: the first frame after a reset lit only ${lit} pixels`);
        const unknownAfterReset = await checkShadingModule(device, run, SIDE, `${storage.name}: the first frame after a reset`);

        await run.frames(view, CEILING_FRAMES - 1);
        const open = await readIrradiance(device, run, SIDE);
        const openSky = errors(`${storage.name}: an open sky`, open, view, () => SKY, Math.max(...SKY));
        assert(openSky.largest < FLAT_TOLERANCE, `${storage.name}: an open sky: a pixel is ${(openSky.largest * 100).toFixed(2)}% off the sky`);

        // What the technique reports without a readback, and its memory as the sum of what it holds.
        const technique = run.technique;
        const solver = technique.solver;
        assert(solver, 'the technique should have a solver');
        const counters = technique.counters;
        assert(counters['rays a frame at most'] === SIDE * SIDE && counters['screen width'] === SIDE, `the counters are ${JSON.stringify(counters)}`);
        const expectedMemory = solver.memory.total + SIDE * SIDE * (16 + 8) + 80;
        assert(technique.memoryBytes === expectedMemory, `the technique reports ${technique.memoryBytes} bytes, its parts hold ${expectedMemory}`);
        return {
            halfCovered: { ...halfCovered, redAtTheSides: [farLeft, farRight], frames: CEILING_FRAMES },
            openSky,
            positionErrorMetres: positionError,
            pixelsWithoutLightAfterReset: unknownAfterReset,
            memoryMegabytes: technique.memoryBytes / 2 ** 20,
        };
    } finally {
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// 4. The one-kernel trace against the stand-alone transport's four passes
// ---------------------------------------------------------------------------

const TIMING_SIDE = 512;
const TIMING_WARM_ROUNDS = 5;
const TIMING_ROUNDS = 30;
const LIGHT_POSITION: Vector = [0.03, 0.7, 0.02];
const LIGHT_INTENSITY = 2;

function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

async function timeTraces(device: GPUDevice) {
    if (!device.features.has('timestamp-query')) return { skipped: 'the device has no timestamp-query' };
    const view: DownView = { centre: [0.03, 0, 0.02], height: 0.4, pitch: 3 / TIMING_SIDE, side: TIMING_SIDE };
    const run = await startRun(device, STORAGES[0], { ...SETTINGS, maxProbes: 4096 }, TIMING_SIDE, (scene) => {
        describeSkyScene(scene);
        scene.createLight({ type: 'point', position: LIGHT_POSITION, color: [1, 1, 1], intensity: LIGHT_INTENSITY, range: 0, label: 'lamp' });
    });
    // The same triangles, materials, light and sky for the stand-alone transport.
    const standAlone = await createRcTransport(device, {
        meshes: [{ positions: Float32Array.from(rectangle([-200, 0, -200], [0, 0, 400], [400, 0, 0])) }, { positions: Float32Array.from(rectangle([0, CEILING_HEIGHT, -200], [400, 0, 0], [0, 0, 400])) }],
        instances: [
            { meshIndex: 0, instanceIndex: 0, objectToWorld: IDENTITY },
            { meshIndex: 1, instanceIndex: 1, objectToWorld: IDENTITY, material: 1 },
        ],
        materials: [
            { albedo: [0.5, 0.5, 0.5], emission: [0, 0, 0], side: 'double' },
            { albedo: [0, 0, 0], emission: CEILING, side: 'double' },
        ],
        lights: [{ position: LIGHT_POSITION, intensity: [LIGHT_INTENSITY, LIGHT_INTENSITY, LIGHT_INTENSITY], distance: 0, decay: 2 }],
        sky: SKY,
    });
    const timer = new GpuTimer(device);
    try {
        await timer.ready;
        if (!timer.enabled) return { skipped: 'the GPU timer is not available' };
        await run.settle(view);
        run.technique.resetHistory();
        await run.frames(view, FRAMES);
        const solver = run.technique.solver;
        const platformTransport = run.technique.transport;
        assert(solver && platformTransport, 'the technique should be prepared');
        // The frame's rays as the solver made them; both transports trace exactly these.
        const job = solver.deposits.rayJob();
        const scoped = (prefix: string): GpuTimerScope => ({ computePass: (name) => timer.computePass(prefix + name) });
        for (let round = 0; round < TIMING_WARM_ROUNDS + TIMING_ROUNDS; round++) {
            await timer.waitForFreeSlot();
            standAlone.beginFrame();
            timer.beginFrame(round);
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique trace timing' });
            // Alternating which goes first, so neither always meets a GPU the other has warmed.
            const order = round % 2 === 0 ? ['platform', 'stand-alone'] : ['stand-alone', 'platform'];
            for (const which of order) {
                if (which === 'platform') platformTransport.encode(encoder, { ...job, timer: scoped('platform/') });
                else standAlone.encode(encoder, { ...job, timer: scoped('stand-alone/') });
            }
            timer.resolve(encoder);
            device.queue.submit([encoder.finish()]);
            timer.readback();
        }
        await timer.drain();
        const samples = timer.takeSamples().filter((sample) => sample.frame >= TIMING_WARM_ROUNDS);
        const total = (passes: readonly { name: string; gpuMs: number }[], prefix: string) => passes.filter(({ name }) => name.startsWith(prefix)).reduce((sum, { gpuMs }) => sum + gpuMs, 0);
        const platformMs = samples.map((sample) => total(sample.passes, 'platform/'));
        const standAloneMs = samples.map((sample) => total(sample.passes, 'stand-alone/'));
        assert(samples.length >= TIMING_ROUNDS / 2, `only ${samples.length} of ${TIMING_ROUNDS} timing rounds came back`);
        const passNames = [...new Set(samples.flatMap((sample) => sample.passes.map(({ name }) => name)))];
        return {
            rays: job.count,
            rounds: samples.length,
            passes: passNames,
            oneKernelMedianMs: median(platformMs),
            fourPassMedianMs: median(standAloneMs),
            oneKernelMs: platformMs,
            fourPassMs: standAloneMs,
        };
    } finally {
        timer.dispose();
        standAlone.dispose();
        run.dispose();
    }
}

// ---------------------------------------------------------------------------

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    // As a host would ask (requestGIDevice): the adapter's storage limits, and subgroups and timestamps when it has them.
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    window.addEventListener('pagehide', () => device.destroy(), { once: true });
    deviceErrors = watchDevice(device);
    const results: Record<string, unknown> = {};
    for (const storage of STORAGES) {
        results[storage.name] = { furnace: await furnaceChecks(device, storage), sky: await skyChecks(device, storage) };
        await drainDevice(device);
        assert(deviceErrors.length === 0, `GPU errors: ${deviceErrors.join(' | ')}`);
    }
    const timing = await timeTraces(device);
    await drainDevice(device);
    reportGpuTest({
        status: 'pass',
        data: { results, timing, side: SIDE, tolerances: { flat: FLAT_TOLERANCE, ceiling: CEILING_TOLERANCE, ceilingMean: CEILING_MEAN_TOLERANCE, positionMetres: POSITION_TOLERANCE } },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
