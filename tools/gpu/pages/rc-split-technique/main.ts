/**
 * SRC.5b: Split RC as a technique on the GI platform (`SplitRcTechnique`,
 * `packages/radiance-cascades/src/technique.ts`),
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
 * after `dispose`; and no solver frame while a mesh of the scene still waits
 * for its first tree, then the exact answer in the first frame after it.
 *
 * The technique has two paths (SRC.5e.3): one fused kernel that traces,
 * shades, adds the bounce's light and deposits each ray, and the separate
 * passes. Every check above runs the path the technique picks, which on a
 * device made with `requiredLimits` that allows 9 storage buffers a stage
 * (the Mac's 10) is the fused one; every run asserts which path it took
 * (`expectedTracePath`). The platform transport's checks ray by ray and the
 * trace timing below run the separate passes, the only path with a
 * transport. Then:
 * - the furnace, the reflecting box with the bounce and the lamp-lit floor
 *   again on the separate passes, so that path cannot rot;
 * - the two paths against each other on the same rays (`path-checks.ts`);
 * - a second device with WebGPU's default limits (8 storage buffers a
 *   stage): the separate passes with the bounce, the fused kernel without,
 *   the fused kernel forced with the bounce refused with a `GILimitError`,
 *   and the furnace both ways.
 *
 * The platform transport's ray-by-ray checks run three times: on the
 * platform's default trees, on tinybvh's, and on a third device made
 * without subgroups, where the platform's default is tinybvh's. They took
 * over `rc-transport`'s checks when the stand-alone transport was removed
 * (pmndrs/gi#129).
 *
 * Then the separate passes' trace kernel is timed on a settled frame's rays,
 * on the half-covered sky with a point light, at 512 × 512; and whole
 * solver frames on both paths with the bounce on, pass by pass, back to
 * back and alternating. The timings measure and never fail.
 *
 * **Quick and full forms** (2026-12-12, `tools/gpu/page-form.ts`): by default the page runs every
 * check above and leaves out the timings (the trace kernel, whole frames on both paths at 4,096 and
 * at the paper's 32,768 probes, the light storage's four swapped runs, and the frames over the cut
 * history), which never fail and took the page past its timeout on the Intel UHD (520 s).
 * `VITE_RC_SPLIT_TECHNIQUE_FULL=1` (or `VITE_GPU_FULL=1`) runs them too, with `--timeout 1800000`.
 *
 * `pnpm test:gpu --filter rc-split-technique`
 */

import type { InstanceHandle, MaterialHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { GpuTimerScope } from '../../../../packages/core/src/platform/contract/timing.ts';
import { GILimitError } from '../../../../packages/core/src/platform/contract/errors.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { GpuTimer } from '../../../../packages/core/src/platform/timing/gpu-timer.ts';
import { cascadeOfDistance } from '../../../../packages/radiance-cascades/src/cells.ts';
import { splitRcHistoryCutBin, splitRcLargestBufferBytes, type SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { SplitRcTechnique } from '../../../../packages/radiance-cascades/src/technique.ts';
import { RESULT_BYTES, RESULT_FLOAT } from '../../../../packages/radiance-cascades/src/transport.ts';
import { NO_RAY } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { assert, drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { pageForm } from '../../page-form.ts';
import { readLanes } from '../rc-split-shared/lanes.ts';
import { lifeChecks, treesBuildingChecks } from './life-checks.ts';
import { bounceChecks, BOX_FROM_ABOVE_AS_THE_PAPER, BOX_FROM_ABOVE_SETTLED, BOX_VIEW_FROM_ABOVE, directLightChecks, transportChecks } from './light-checks.ts';
import { pathChecks } from './path-checks.ts';
import {
    CEILING,
    CEILING_FRAMES,
    CEILING_MEAN_TOLERANCE,
    CEILING_TOLERANCE,
    describeSkyScene,
    DrivenSolver,
    errors,
    FUSED_STORAGE_BUFFERS,
    FLAT_TOLERANCE,
    FLOOR_THE_SKYS_LIGHT,
    halfCoveredAnswer,
    IDENTITY,
    readIrradiance,
    rectangle,
    SKY,
    soupMesh,
    startPairRun,
    startRun,
    startTwoTechniqueRun,
} from './run.ts';
import { checkDownPositions, checkShadingModule, perspectiveChecks, shadingModuleByHand } from './screen-checks.ts';
import { downPageView, type DownView, type ScreenStorage, type Vector } from './screen.ts';

// ---------------------------------------------------------------------------
// rc-split-solver's settings (its limits are in run.ts)
// ---------------------------------------------------------------------------

/** Frames of rays before the box is checked. */
const FRAMES = 10;
/** Quick (no timings) or full (see the file's comment). */
const FORM = pageForm('VITE_RC_SPLIT_TECHNIQUE_FULL');
/** What a timing the quick form leaves out reports. */
const NOT_TIMED = { skipped: 'quick form: VITE_RC_SPLIT_TECHNIQUE_FULL=1 times it' } as const;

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

/** @param extra Settings on top of the furnace's: the second bounce, or a forced path (`fusedTrace`). */
async function furnaceChecks(device: GPUDevice, storage: ScreenStorage, extra: SplitRcOptions = {}) {
    const glow: Vector = [0.4, 0.2, 0.1];
    const low: Vector = [-1.5, 0, -1.5];
    // rc-split-solver's three boxes, 3 m wide: under a ceiling 5 cm up most hits are in the first
    // cascade, under one 25 cm up in the second, in a room 2 m high in the third and the last.
    const boxes = [
        { height: 0.05, expectedCascades: [0] },
        { height: 0.25, expectedCascades: [1] },
        { height: 2, expectedCascades: [2, 3] },
    ] as const;
    const instances: InstanceHandle[] = [];
    const run = await startRun(device, storage, { ...SETTINGS, ...extra }, SIDE, (scene) => {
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
        const results: Record<string, unknown> = { tracePath: run.technique.tracePath };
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
            assert(solver?.rays.buffers, `${what}: the solver should have traced rays`);
            const { results: traced, sources } = await readLanes(device, solver.rays.buffers.lanes, solver.rays.placement);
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
    let floorMaterial: MaterialHandle | null = null;
    const run = await startRun(device, storage, { ...SETTINGS, maxProbes: 4096 }, SIDE, (scene) => {
        ({ ceiling, floorMaterial } = describeSkyScene(scene));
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

        // The ceiling 1 km away: an open sky. The probes are reset, as they hold the ceiling's light. The floor
        // takes the sky's light, so rays that 0..1 normals send below its plane find the sky's light too
        // (FLOOR_THE_SKYS_LIGHT).
        assert(ceiling && floorMaterial, 'the scene should have a ceiling and a floor');
        const away = [...IDENTITY];
        away[12] = 1000;
        run.platform.scene.setTransform(ceiling, away);
        run.platform.scene.updateMaterial(floorMaterial, FLOOR_THE_SKYS_LIGHT);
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
// 4. The separate passes' trace kernel, timed on the frame's rays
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

/**
 * The separate passes' trace kernel (`SplitRcPlatformTransport`), which
 * traces and shades a ray in one kernel, on the rays of a settled frame of
 * the half-covered sky with a point light, at 512 x 512. Until pmndrs/gi#129
 * it was timed against the stand-alone transport's four passes on the same
 * rays; that transport is gone, so this times the kernel alone, for the
 * record beside `timeFrames`. It measures and never fails on a time.
 */
async function timeTraces(device: GPUDevice) {
    if (!device.features.has('timestamp-query')) return { skipped: 'the device has no timestamp-query' };
    const view: DownView = { centre: [0.03, 0, 0.02], height: 0.4, pitch: 3 / TIMING_SIDE, side: TIMING_SIDE };
    // The separate passes: the platform transport is theirs.
    const run = await startRun(device, FIRST_STORAGE, { ...SETTINGS, maxProbes: 4096, fusedTrace: false }, TIMING_SIDE, describeTimingScene);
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
        // The frame's rays as the solver made them.
        const job = solver.deposits.rayJob();
        const scoped = (prefix: string): GpuTimerScope => ({ computePass: (name) => timer.computePass(prefix + name) });
        for (let round = 0; round < TIMING_WARM_ROUNDS + TIMING_ROUNDS; round++) {
            await timer.waitForFreeSlot();
            timer.beginFrame(round);
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique trace timing' });
            platformTransport.encode(encoder, { ...job, timer: scoped('platform/') });
            timer.resolve(encoder);
            device.queue.submit([encoder.finish()]);
            timer.readback();
        }
        await timer.drain();
        const samples = timer.takeSamples().filter((sample) => sample.frame >= TIMING_WARM_ROUNDS);
        const total = (passes: readonly { name: string; gpuMs: number }[], prefix: string) => passes.filter(({ name }) => name.startsWith(prefix)).reduce((sum, { gpuMs }) => sum + gpuMs, 0);
        const platformMs = samples.map((sample) => total(sample.passes, 'platform/'));
        assert(samples.length >= TIMING_ROUNDS / 2, `only ${samples.length} of ${TIMING_ROUNDS} timing rounds came back`);
        const passNames = [...new Set(samples.flatMap((sample) => sample.passes.map(({ name }) => name)))];
        return {
            rays: job.count,
            rounds: samples.length,
            passes: passNames,
            oneKernelMedianMs: median(platformMs),
            oneKernelMs: platformMs,
        };
    } finally {
        timer.dispose();
        run.dispose();
    }
}

/** The half-covered sky with a point light: the timings' scene. */
function describeTimingScene(scene: Parameters<typeof describeSkyScene>[0]): void {
    describeSkyScene(scene);
    scene.createLight({ type: 'point', position: LIGHT_POSITION, color: [1, 1, 1], intensity: LIGHT_INTENSITY, range: 0, label: 'lamp' });
}

/** A pass's time per round, by name, summed where a name comes up more than once in a round. */
function timesByPass(samples: readonly { passes: readonly { name: string; gpuMs: number }[] }[]): Map<string, number[]> {
    const byName = new Map<string, number[]>();
    samples.forEach((sample, round) => {
        for (const { name, gpuMs } of sample.passes) {
            const times = byName.get(name) ?? [];
            times[round] = (times[round] ?? 0) + gpuMs;
            byName.set(name, times);
        }
    });
    return byName;
}

/**
 * Whole solver frames on both paths, with the second bounce, timed pass by
 * pass: the same scene, size and probes as `timeTraces`, both techniques on
 * one platform and screen, each frame run by the page (`DrivenSolver`) with
 * the page's own timer, the two paths back to back in each round and in
 * turns first. The fused path's `trace-deposit` (and `hits/trace-deposit`)
 * does what the separate path's `trace`, `bounce-light` and `deposit` (and
 * their `hits/`) do; the passes neither path changed (probe tables, history,
 * rays, merge, shading) are the control. It measures and never fails on a
 * time.
 *
 * @param settings The technique's settings; the paper's probe count times
 * the history at its default size, one binding or two ranges as the device
 * binds it (pmndrs/gi#62).
 */
async function timeFrames(device: GPUDevice, settings: SplitRcOptions = { ...SETTINGS, maxProbes: 4096, secondBounce: true }) {
    if (!device.features.has('timestamp-query')) return { skipped: 'the device has no timestamp-query' };
    const view = downPageView({ centre: [0.03, 0, 0.02], height: 0.4, pitch: 3 / TIMING_SIDE, side: TIMING_SIDE });
    const run = await startPairRun(device, FIRST_STORAGE, settings, TIMING_SIDE, describeTimingScene);
    const timer = new GpuTimer(device);
    try {
        await timer.ready;
        if (!timer.enabled) return { skipped: 'the GPU timer is not available' };
        await run.settle(view);
        await run.frameThroughPlatform(view);
        const paths = { fused: new DrivenSolver(run.fused, run.screen), separate: new DrivenSolver(run.separate, run.screen) } as const;
        const camera = view.frameCamera(FIRST_STORAGE.reversedDepth);
        // The history fills as in timeTraces, which times after FRAMES frames.
        for (let frame = 0; frame < FRAMES; frame++) {
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique frame timing, filling' });
            paths.fused.encode(encoder, camera);
            paths.separate.encode(encoder, camera);
            device.queue.submit([encoder.finish()]);
        }
        await device.queue.onSubmittedWorkDone();
        const scoped = (prefix: string): GpuTimerScope => ({ computePass: (name) => timer.computePass(prefix + name) });
        for (let round = 0; round < TIMING_WARM_ROUNDS + TIMING_ROUNDS; round++) {
            await timer.waitForFreeSlot();
            timer.beginFrame(round);
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique frame timing' });
            // Alternating which goes first, so neither always meets a GPU the other has warmed.
            const order = round % 2 === 0 ? (['fused', 'separate'] as const) : (['separate', 'fused'] as const);
            for (const which of order) paths[which].encode(encoder, camera, { timer: scoped(`${which}/`) });
            timer.resolve(encoder);
            device.queue.submit([encoder.finish()]);
            timer.readback();
        }
        await timer.drain();
        const samples = timer.takeSamples().filter((sample) => sample.frame >= TIMING_WARM_ROUNDS);
        assert(samples.length >= TIMING_ROUNDS / 2, `only ${samples.length} of ${TIMING_ROUNDS} timing rounds came back`);
        const byName = timesByPass(samples);
        const medianOf = (name: string) => {
            const times = byName.get(name);
            return times ? median(times.map((time) => time ?? 0)) : 0;
        };
        const passesOf = (path: 'fused' | 'separate') => {
            const prefix = `${path}/split-rc/`;
            const passes: Record<string, number> = {};
            for (const name of byName.keys()) if (name.startsWith(prefix)) passes[name.slice(prefix.length)] = medianOf(name);
            return passes;
        };
        const fused = passesOf('fused');
        const separate = passesOf('separate');
        const sumOf = (passes: Record<string, number>, names: readonly string[]) => names.reduce((sum, name) => sum + (passes[name] ?? 0), 0);
        const total = (path: 'fused' | 'separate') =>
            median(samples.map((sample) => sample.passes.filter(({ name }) => name.startsWith(`${path}/`)).reduce((sum, { gpuMs }) => sum + gpuMs, 0)));
        const changed = { fused: ['trace-deposit', 'hits/trace-deposit'], separate: ['trace', 'bounce-light', 'deposit', 'hits/trace', 'hits/bounce-light', 'hits/deposit'] } as const;
        const control = ['probes', 'history', 'hits/rays', 'rays', 'merge', 'shading'] as const;
        return {
            rays: run.fused.solver?.rays.grid?.lanes,
            rounds: samples.length,
            medianMsByPass: { fused, separate },
            changedPassesMs: { fused: sumOf(fused, changed.fused), separate: sumOf(separate, changed.separate) },
            controlPassesMs: { fused: sumOf(fused, control), separate: sumOf(separate, control) },
            wholeFrameMedianMs: { fused: total('fused'), separate: total('separate') },
        };
    } finally {
        timer.dispose();
        run.dispose();
    }
}

/** Times the light storage timing runs, the two techniques' places swapped each time. */
const LIGHT_STORAGE_TIMING_RUNS = 4;

type LightStorageArm = 'float32' | 'float16';

/**
 * Whole solver frames with the merged light and the maps in 32-bit and in
 * 16-bit floats (`lightStorage`, pmndrs/gi#148), timed pass by pass as
 * `timeFrames` times the two paths: both techniques on one platform and
 * screen, on the path the device picks, the paper's probe count, the second
 * bounce on, back to back in each round and in turns first. The passes that
 * read or write the light are the merge, the shading and the trace (whose
 * bounce reads last frame's merged light); the probe tables, the history
 * and the rays are the control.
 *
 * Two techniques on one platform do not time alike even where they do the
 * same work (the control passes of `timeFrames` differ by a third between
 * its two techniques), so this runs `LIGHT_STORAGE_TIMING_RUNS` times with
 * the two storages' places swapped each time, and reports each run's
 * medians. It measures and never fails on a time.
 */
async function timeLightStorage(device: GPUDevice) {
    if (!device.features.has('timestamp-query')) return { skipped: 'the device has no timestamp-query' };
    const runs: ({ firstOnThePlatform: LightStorageArm } & Awaited<ReturnType<typeof timeLightStorageOnce>>)[] = [];
    for (let index = 0; index < LIGHT_STORAGE_TIMING_RUNS; index++) {
        const order: readonly [LightStorageArm, LightStorageArm] = index % 2 === 0 ? ['float32', 'float16'] : ['float16', 'float32'];
        runs.push({ firstOnThePlatform: order[0], ...(await timeLightStorageOnce(device, order)) });
        await drainDevice(device);
    }
    const passNames = Object.keys(runs[0].medianMsByPass.float32);
    const acrossRuns = (arm: LightStorageArm) => Object.fromEntries(passNames.map((name) => [name, median(runs.map((run) => run.medianMsByPass[arm][name] ?? 0))]));
    return {
        path: runs[0].path,
        probesAlive: runs[0].probesAlive,
        memoryMegabytes: runs[0].memoryMegabytes,
        medianOfRunsMsByPass: { float32: acrossRuns('float32'), float16: acrossRuns('float16') },
        wholeFrameMedianOfRunsMs: { float32: median(runs.map((run) => run.wholeFrameMedianMs.float32)), float16: median(runs.map((run) => run.wholeFrameMedianMs.float16)) },
        runs: runs.map(({ firstOnThePlatform, rounds, medianMsByPass, wholeFrameMedianMs }) => ({ firstOnThePlatform, rounds, medianMsByPass, wholeFrameMedianMs })),
    };
}

/** One timing run of {@link timeLightStorage}, the techniques made in `order`. */
async function timeLightStorageOnce(device: GPUDevice, order: readonly [LightStorageArm, LightStorageArm]) {
    const view = downPageView({ centre: [0.03, 0, 0.02], height: 0.4, pitch: 3 / TIMING_SIDE, side: TIMING_SIDE });
    const settings: SplitRcOptions = { ...PAPER_PROBES, secondBounce: true };
    const run = await startTwoTechniqueRun(
        device,
        FIRST_STORAGE,
        'light storage timing',
        [
            { ...settings, lightStorage: order[0] },
            { ...settings, lightStorage: order[1] },
        ],
        TIMING_SIDE,
        describeTimingScene,
    );
    const timer = new GpuTimer(device);
    try {
        await timer.ready;
        assert(timer.enabled, 'the GPU timer is not available');
        await run.settle(view);
        await run.frameThroughPlatform(view);
        assert(run.first.tracePath === run.second.tracePath, `the two techniques took the ${run.first.tracePath} and ${run.second.tracePath} paths`);
        const techniques = { [order[0]]: run.first, [order[1]]: run.second } as Record<LightStorageArm, SplitRcTechnique>;
        const arms = { float32: new DrivenSolver(techniques.float32, run.screen), float16: new DrivenSolver(techniques.float16, run.screen) } as const;
        const camera = view.frameCamera(FIRST_STORAGE.reversedDepth);
        for (let frame = 0; frame < FRAMES; frame++) {
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique light storage timing, filling' });
            arms.float32.encode(encoder, camera);
            arms.float16.encode(encoder, camera);
            device.queue.submit([encoder.finish()]);
        }
        await device.queue.onSubmittedWorkDone();
        const scoped = (prefix: string): GpuTimerScope => ({ computePass: (name) => timer.computePass(prefix + name) });
        for (let round = 0; round < TIMING_WARM_ROUNDS + TIMING_ROUNDS; round++) {
            await timer.waitForFreeSlot();
            timer.beginFrame(round);
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique light storage timing' });
            const turn = round % 2 === 0 ? (['float32', 'float16'] as const) : (['float16', 'float32'] as const);
            for (const which of turn) arms[which].encode(encoder, camera, { timer: scoped(`${which}/`) });
            timer.resolve(encoder);
            device.queue.submit([encoder.finish()]);
            timer.readback();
        }
        await timer.drain();
        const samples = timer.takeSamples().filter((sample) => sample.frame >= TIMING_WARM_ROUNDS);
        assert(samples.length >= TIMING_ROUNDS / 2, `only ${samples.length} of ${TIMING_ROUNDS} timing rounds came back`);
        const byName = timesByPass(samples);
        const passesOf = (arm: LightStorageArm) => {
            const prefix = `${arm}/split-rc/`;
            const passes: Record<string, number> = {};
            for (const [name, times] of byName) if (name.startsWith(prefix)) passes[name.slice(prefix.length)] = median(times.map((time) => time ?? 0));
            return passes;
        };
        const total = (arm: LightStorageArm) => median(samples.map((sample) => sample.passes.filter(({ name }) => name.startsWith(`${arm}/`)).reduce((sum, { gpuMs }) => sum + gpuMs, 0)));
        const memory = (technique: SplitRcTechnique) => {
            const parts = technique.solver!.memory;
            return { merged: parts.merged / 2 ** 20, irradiance: parts.irradiance / 2 ** 20, total: parts.total / 2 ** 20 };
        };
        return {
            path: run.first.tracePath,
            probesAlive: (await techniques.float32.solver!.readStats()).cascades.map((cascade) => cascade.probes),
            rounds: samples.length,
            medianMsByPass: { float32: passesOf('float32'), float16: passesOf('float16') },
            wholeFrameMedianMs: { float32: total('float32'), float16: total('float16') },
            memoryMegabytes: { float32: memory(techniques.float32), float16: memory(techniques.float16) },
        };
    } finally {
        timer.dispose();
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// A device with WebGPU's default limits
// ---------------------------------------------------------------------------

/**
 * On a device made without `requiredLimits`, which allows 8 storage buffers
 * a stage: with the second bounce the fused kernel needs 9, so the
 * technique takes the separate passes; without it, 8, so the fused kernel;
 * forced onto the fused kernel with the bounce, `prepare` refuses with a
 * `GILimitError` for `maxStorageBuffersPerShaderStage` that says 9 were
 * needed. The furnace's settings keep the history far under the default
 * 128 MiB binding size. The furnace then runs both ways, and again at the
 * paper's probe count, whose history is bound as two ranges here.
 */
async function defaultLimitsChecks() {
    // An adapter makes one device: a second device needs an adapter of its own.
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'a second adapter should be available for the device with default limits');
    const device = await adapter.requestDevice({ requiredFeatures: optionalFeatures(adapter) });
    const errorsOnThisDevice = watchDevice(device);
    try {
        const allowed = device.limits.maxStorageBuffersPerShaderStage;
        assert(allowed === 8, `a device with default limits should allow 8 storage buffers a stage, this one allows ${allowed}`);

        let refusal: GILimitError | null = null;
        const platform = new GIPlatformImpl(device, { label: 'rc-split-technique default limits, fused forced' });
        try {
            const technique = platform.addTechnique(new SplitRcTechnique({ ...SETTINGS, secondBounce: true, fusedTrace: true }));
            platform.setOutput(technique);
            await platform.prepare();
        } catch (error) {
            if (!(error instanceof GILimitError)) throw error;
            refusal = error;
        } finally {
            platform.dispose();
        }
        assert(refusal, 'forcing the fused kernel with the bounce on a device of 8 storage buffers a stage should throw a GILimitError');
        assert(
            refusal.limit === 'maxStorageBuffersPerShaderStage' && refusal.needed === FUSED_STORAGE_BUFFERS.withBounce && refusal.available === 8,
            `the refusal names ${refusal.limit}, ${refusal.needed} needed and ${refusal.available} allowed: ${refusal.message}`,
        );

        // startRun asserts the path each takes (expectedTracePath): separate with the bounce, fused without.
        const withBounce = await furnaceChecks(device, FIRST_STORAGE, { secondBounce: true });
        const withoutBounce = await furnaceChecks(device, FIRST_STORAGE, { secondBounce: false });

        // The paper's probe count (pmndrs/gi#62): the history is 157 MiB in one buffer, more than this device
        // binds at once, so it is bound as two ranges. That costs the fused kernel a ninth binding, so the
        // technique takes the separate passes here, bounce or not, and the furnace must still be right.
        const paperHistory = splitRcLargestBufferBytes(PAPER_PROBES);
        assert(paperHistory > device.limits.maxStorageBufferBindingSize, `the paper's history (${paperHistory} bytes) should be more than a default device binds at once (${device.limits.maxStorageBufferBindingSize})`);
        assert(paperHistory <= device.limits.maxBufferSize, `the paper's history (${paperHistory} bytes) should fit a default device's largest buffer (${device.limits.maxBufferSize})`);
        assert(splitRcHistoryCutBin(PAPER_PROBES, device.limits.maxStorageBufferBindingSize) !== null, 'the history should be cut on this device');
        const paperProbes = await furnaceChecks(device, FIRST_STORAGE, { ...PAPER_PROBES, secondBounce: false });
        assert(paperProbes.tracePath === 'separate', `with the history as two ranges a device of 8 storage buffers should take the separate passes, it took ${String(paperProbes.tracePath)}`);
        const paperProbesWithBounce = await furnaceChecks(device, FIRST_STORAGE, { ...PAPER_PROBES, secondBounce: true });
        await drainDevice(device);
        assert(errorsOnThisDevice.length === 0, `GPU errors on the device with default limits: ${errorsOnThisDevice.join(' | ')}`);
        return {
            storageBuffersAllowed: allowed,
            refusal: refusal.message,
            furnaceWithBounce: withBounce,
            furnaceWithoutBounce: withoutBounce,
            paperProbes: { historyBytes: paperHistory, bindingBytesAllowed: device.limits.maxStorageBufferBindingSize, furnace: paperProbes, furnaceWithBounce: paperProbesWithBounce },
        };
    } finally {
        device.destroy();
    }
}

/**
 * The platform transport's ray-by-ray checks on a device made without
 * subgroups, as a browser without the feature makes one: the platform then
 * builds every tree with tinybvh and keeps the top level on the CPU, and
 * the answers must be the same.
 */
async function noSubgroupsTransportChecks() {
    // An adapter makes one device: this device needs an adapter of its own.
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'another adapter should be available for the device without subgroups');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter) });
    const errorsOnThisDevice = watchDevice(device);
    try {
        assert(!device.features.has('subgroups' as GPUFeatureName), 'the device made without features has subgroups');
        const transport = await transportChecks(device, FIRST_STORAGE);
        await drainDevice(device);
        assert(errorsOnThisDevice.length === 0, `GPU errors on the device without subgroups: ${errorsOnThisDevice.join(' | ')}`);
        return transport;
    } finally {
        device.destroy();
    }
}

/** The furnace's settings at the paper's 32,768 probes: the history at its default size, 157 MiB. */
const PAPER_PROBES: SplitRcOptions = { ...SETTINGS, maxProbes: 32768 };

/**
 * The fused kernel over a history bound as two ranges: a device with the
 * default binding size (128 MiB) but the adapter's storage buffers a stage,
 * where that is enough for the kernel's extra binding (9 without the second
 * bounce, 10 with it; the Mac allows 10, WebGPU's default 8).
 */
async function cutHistoryFusedChecks() {
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'a third adapter should be available for the device with the default binding size');
    const storageBuffers = adapter.limits.maxStorageBuffersPerShaderStage;
    if (storageBuffers < FUSED_STORAGE_BUFFERS.withoutBounce + 1) return { skipped: `this adapter allows ${storageBuffers} storage buffers a stage` };
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: storageBuffers }, requiredFeatures: optionalFeatures(adapter) });
    const errorsOnThisDevice = watchDevice(device);
    try {
        assert(splitRcHistoryCutBin(PAPER_PROBES, device.limits.maxStorageBufferBindingSize) !== null, 'the history should be cut on a device with the default binding size');
        // startRun asserts the path (expectedTracePath counts the extra binding).
        const withoutBounce = await furnaceChecks(device, FIRST_STORAGE, { ...PAPER_PROBES, secondBounce: false });
        assert(withoutBounce.tracePath === 'fused', `the fused kernel should fit ${storageBuffers} storage buffers a stage with the history cut, the technique took ${String(withoutBounce.tracePath)}`);
        const withBounce = await furnaceChecks(device, FIRST_STORAGE, { ...PAPER_PROBES, secondBounce: true });
        await drainDevice(device);
        assert(errorsOnThisDevice.length === 0, `GPU errors on the device with the default binding size: ${errorsOnThisDevice.join(' | ')}`);
        // Both paths' passes over the cut history, to set beside the same on the whole binding (frameTimingPaperProbes). Needs 10 storage buffers for the fused kernel with the bounce.
        const fitsWithBounce = storageBuffers >= FUSED_STORAGE_BUFFERS.withBounce + 1;
        let frameTiming: Awaited<ReturnType<typeof timeFrames>> | { skipped: string } = NOT_TIMED;
        if (FORM === 'full') {
            frameTiming = fitsWithBounce
                ? await timeFrames(device, { ...PAPER_PROBES, secondBounce: true })
                : { skipped: `the fused kernel with the bounce and the cut needs ${FUSED_STORAGE_BUFFERS.withBounce + 1} storage buffers a stage` };
        }
        await drainDevice(device);
        assert(errorsOnThisDevice.length === 0, `GPU errors on the device with the default binding size, timing: ${errorsOnThisDevice.join(' | ')}`);
        return { storageBuffersAllowed: storageBuffers, furnaceWithoutBounce: withoutBounce, furnaceWithBounce: withBounce, frameTiming };
    } finally {
        device.destroy();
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
    // On this device every check but those that force a path runs the fused kernel where it fits: the Mac's 10 allow it with the bounce.
    const storageBuffersAllowed = device.limits.maxStorageBuffersPerShaderStage;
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
        transportOnTinybvhTrees: await transportChecks(device, FIRST_STORAGE, 'tinybvh'),
        transportWithoutSubgroups: await noSubgroupsTransportChecks(),
        boxWithBounce: await bounceChecks(device, FIRST_STORAGE, true),
        boxWithoutBounce: await bounceChecks(device, FIRST_STORAGE, false),
        // pmndrs/gi#157: looking straight down, the floor has no second-bounce probe.
        boxFromAbove: await bounceChecks(device, FIRST_STORAGE, true, {}, { name: 'from above', view: BOX_VIEW_FROM_ABOVE, ...BOX_FROM_ABOVE_AS_THE_PAPER }),
        boxFromAboveScreenProbes: await bounceChecks(device, FIRST_STORAGE, true, { bounceFromScreenProbes: true }, { name: 'from above, reading the screen\'s probes', view: BOX_VIEW_FROM_ABOVE, ...BOX_FROM_ABOVE_SETTLED }),
        boxFromAboveScreenProbesSeparate: await bounceChecks(device, FIRST_STORAGE, true, { bounceFromScreenProbes: true, fusedTrace: false }, { name: 'from above, reading the screen\'s probes, separate passes', view: BOX_VIEW_FROM_ABOVE, ...BOX_FROM_ABOVE_SETTLED }),
        boxScreenProbes: await bounceChecks(device, FIRST_STORAGE, true, { bounceFromScreenProbes: true }),
        directLight: await directLightChecks(device, FIRST_STORAGE),
        otherStorage: { name: OTHER_STORAGE.name, boxWithBounce: await bounceChecks(device, OTHER_STORAGE, true), directLight: await directLightChecks(device, OTHER_STORAGE) },
    };
    await drainDevice(device);
    assert(deviceErrors.length === 0, `GPU errors: ${deviceErrors.join(' | ')}`);
    const life = { ...(await lifeChecks(device, LIFE_STORAGE)), treesBuilding: await treesBuildingChecks(device, LIFE_STORAGE) };
    await drainDevice(device);
    assert(deviceErrors.length === 0, `GPU errors: ${deviceErrors.join(' | ')}`);
    // The separate passes on known answers, so the fallback cannot rot.
    const separatePasses = {
        furnace: await furnaceChecks(device, FIRST_STORAGE, { fusedTrace: false }),
        boxWithBounce: await bounceChecks(device, FIRST_STORAGE, true, { fusedTrace: false }),
        directLight: await directLightChecks(device, FIRST_STORAGE, { fusedTrace: false }),
    };
    // The two paths against each other, ray by ray.
    const paths = await pathChecks(device, FIRST_STORAGE);
    await drainDevice(device);
    assert(deviceErrors.length === 0, `GPU errors: ${deviceErrors.join(' | ')}`);
    const defaultLimits = await defaultLimitsChecks();
    const cutHistoryFused = await cutHistoryFusedChecks();
    const timing = FORM === 'full' ? await timeTraces(device) : NOT_TIMED;
    await drainDevice(device);
    const frameTiming = FORM === 'full' ? await timeFrames(device) : NOT_TIMED;
    await drainDevice(device);
    // The same at the paper's probe count: the history at 157 MiB, in one binding on this device.
    const frameTimingPaperProbes = FORM === 'full' ? await timeFrames(device, { ...PAPER_PROBES, secondBounce: true }) : NOT_TIMED;
    await drainDevice(device);
    const lightStorageTiming = FORM === 'full' ? await timeLightStorage(device) : NOT_TIMED;
    await drainDevice(device);
    assert(deviceErrors.length === 0, `GPU errors: ${deviceErrors.join(' | ')}`);
    reportGpuTest({
        status: 'pass',
        data: {
            form: FORM,
            storageBuffersAllowed,
            results,
            shadingByHand,
            light,
            life,
            separatePasses,
            paths,
            defaultLimits,
            cutHistoryFused,
            timing,
            frameTiming,
            frameTimingPaperProbes,
            lightStorageTiming,
            side: SIDE,
            tolerances: { flat: FLAT_TOLERANCE, ceiling: CEILING_TOLERANCE, ceilingMean: CEILING_MEAN_TOLERANCE, positionMetres: 'per pixel, from f32 rounding (screen-checks.ts, positionTolerance)' },
        },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
