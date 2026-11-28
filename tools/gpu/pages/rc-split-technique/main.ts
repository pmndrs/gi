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
 * Every scene runs eight times: normals as signed floats and as 0..1, each
 * with depth 0 near and reversed, each in a float texture and in a depth
 * buffer. Also checked: the world positions against the floor points the
 * camera sees, and the shading module's `giIrradiance` against the
 * irradiance texture it reads.
 *
 * In each of the eight (`screen-checks.ts`): the world positions under a
 * perspective camera, unjittered and jittered, against the points of a
 * tilted rectangle the pixels' rays meet, and the shading module where the
 * sky's pixels have no light; and once, the module on a texture filled by
 * hand.
 *
 * Then light on the platform (`light-checks.ts`): the platform transport
 * ray by ray against worked-out results, rc-split-bounce's glowing and
 * reflecting box with the second bounce on and off, and a lamp-lit floor
 * under a black sky, bare and under a white panel; the box with the bounce
 * and the lamp-lit floor again with 0..1 normals and a reversed depth
 * buffer.
 *
 * Then the technique's life (`life-checks.ts`): a resize to a larger and a
 * smaller screen, a reset, a second `prepare` with fewer probes, and use
 * after `dispose`.
 *
 * Then the one-kernel trace is timed against the stand-alone transport's
 * four passes (nearest hit, shade, shadow rays, add the direct light) on the
 * same rays, back to back, alternating, on the half-covered sky with a
 * point light, at 512 × 512.
 *
 * `pnpm test:gpu --filter rc-split-technique`
 */

import type { InstanceHandle } from '../../../../packages/ddgi-core/src/platform/contract/handles.ts';
import type { GpuTimerScope } from '../../../../packages/ddgi-core/src/platform/contract/timing.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/ddgi-core/src/platform/device-requirements.ts';
import { GpuTimer } from '../../../../packages/ddgi-core/src/platform/timing/gpu-timer.ts';
import { cascadeOfDistance } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/cells.ts';
import type { SplitRcOptions } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/solver.ts';
import { SplitRcTechnique } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/technique.ts';
import { RESULT_BYTES, RESULT_FLOAT } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
import { NO_RAY } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/rays.ts';
import { createRcTransport, type RcRGB } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/transport.ts';
import { assert, drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { readBuffer } from '../rc-split-shared/util.ts';
import { lifeChecks } from './life-checks.ts';
import { bounceChecks, directLightChecks, transportChecks } from './light-checks.ts';
import {
    CEILING,
    CEILING_FRAMES,
    CEILING_HEIGHT,
    CEILING_MEAN_TOLERANCE,
    CEILING_TOLERANCE,
    describeSkyScene,
    errors,
    FLAT_TOLERANCE,
    halfCoveredAnswer,
    IDENTITY,
    readIrradiance,
    rectangle,
    SKY,
    soupMesh,
    startRun,
} from './run.ts';
import { checkDownPositions, checkShadingModule, perspectiveChecks, shadingModuleByHand } from './screen-checks.ts';
import type { DownView, ScreenStorage, Vector } from './screen.ts';

// ---------------------------------------------------------------------------
// rc-split-solver's settings (its limits are in run.ts)
// ---------------------------------------------------------------------------

/** Frames of rays before the box is checked. */
const FRAMES = 10;
const SETTINGS: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 1024 };

/** Pixels along each side of the screen. */
const SIDE = 48;

/**
 * Every way `FrameScreen` allows the page to store its screen: normals as
 * signed floats or 0..1, depth 0 near or reversed, in a float texture or a
 * depth buffer.
 */
const STORAGES: readonly ScreenStorage[] = (['snorm-float', 'unorm'] as const).flatMap((normalEncoding) =>
    [false, true].flatMap((reversedDepth) =>
        (['r32float', 'depth32float'] as const).map((depth) => ({
            name: `${normalEncoding === 'unorm' ? '0..1' : 'signed-float'} normals, ${reversedDepth ? 'reversed' : '0-near'} depth in ${depth === 'r32float' ? 'a float texture' : 'a depth buffer'}`,
            normalEncoding,
            depth,
            reversedDepth,
        })),
    ),
);
/** The first: signed-float normals, 0-near depth in a float texture, as the light checks have always run. */
const FIRST_STORAGE = STORAGES[0];
/** Different from the first in all three: 0..1 normals, reversed depth in a depth buffer. */
const OTHER_STORAGE = STORAGES[STORAGES.length - 1];
/** The life checks' storage, unlike either above: 0..1 normals, 0-near depth in a depth buffer. */
const LIFE_STORAGE = STORAGES[5];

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
            const positionError = (await checkDownPositions(device, run, view, storage, what)).largestMetres;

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
        const halfCovered = errors(what, covered, view, halfCoveredAnswer, Math.max(...CEILING));
        assert(halfCovered.largest < CEILING_TOLERANCE, `${what}: a pixel is ${(halfCovered.largest * 100).toFixed(1)}% of the ceiling's light off`);
        assert(halfCovered.mean < CEILING_MEAN_TOLERANCE, `${what}: the pixels are ${(halfCovered.mean * 100).toFixed(2)}% of the ceiling's light off on average`);
        // Across the patch the ceiling's share goes from 9% to 91%: the pixels must follow it.
        const red = (index: number) => covered[index * 4] / Math.PI;
        const farLeft = red(24 * SIDE);
        const farRight = red(24 * SIDE + SIDE - 1);
        assert(farRight - farLeft > 0.5, `${what}: the ceiling's light should grow across the patch: ${farLeft} at one side, ${farRight} at the other`);
        const positionError = (await checkDownPositions(device, run, view, storage, what)).largestMetres;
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
    const run = await startRun(device, FIRST_STORAGE, { ...SETTINGS, maxProbes: 4096 }, TIMING_SIDE, (scene) => {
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
        results[storage.name] = { furnace: await furnaceChecks(device, storage), sky: await skyChecks(device, storage), perspective: await perspectiveChecks(device, storage) };
        await drainDevice(device);
        assert(deviceErrors.length === 0, `GPU errors: ${deviceErrors.join(' | ')}`);
    }
    // The shading module's WGSL on a texture filled by hand: its code needs no prepared technique.
    const shadingByHand = await shadingModuleByHand(device, new SplitRcTechnique().shading);
    // Light on the platform, against answers worked out in light-checks.ts.
    const light = {
        transport: await transportChecks(device, FIRST_STORAGE),
        boxWithBounce: await bounceChecks(device, FIRST_STORAGE, true),
        boxWithoutBounce: await bounceChecks(device, FIRST_STORAGE, false),
        directLight: await directLightChecks(device, FIRST_STORAGE),
        otherStorage: { name: OTHER_STORAGE.name, boxWithBounce: await bounceChecks(device, OTHER_STORAGE, true), directLight: await directLightChecks(device, OTHER_STORAGE) },
    };
    await drainDevice(device);
    assert(deviceErrors.length === 0, `GPU errors: ${deviceErrors.join(' | ')}`);
    const life = await lifeChecks(device, LIFE_STORAGE);
    await drainDevice(device);
    assert(deviceErrors.length === 0, `GPU errors: ${deviceErrors.join(' | ')}`);
    const timing = await timeTraces(device);
    await drainDevice(device);
    reportGpuTest({
        status: 'pass',
        data: { results, shadingByHand, light, life, timing, side: SIDE, tolerances: { flat: FLAT_TOLERANCE, ceiling: CEILING_TOLERANCE, ceilingMean: CEILING_MEAN_TOLERANCE, positionMetres: 'per pixel, from f32 rounding (screen-checks.ts, positionTolerance)' } },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
