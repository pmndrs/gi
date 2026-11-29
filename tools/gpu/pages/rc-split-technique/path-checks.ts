/**
 * `rc-split-technique`'s check of the technique's two paths against each
 * other (SRC.5e.3): the fused trace-and-deposit kernel and the separate
 * passes (the trace kernel, the bounce light, the deposit), on the same
 * scene, view and rays.
 *
 * The same rays: the solver hands out ray directions with atomic counters
 * (a probe's run of the R2 sequence, and each ray's place in it), so two
 * solvers given the same screen give the same rays to their probes in an
 * order that changes from run to run. To compare ray by ray, both paths run
 * on one platform and screen, the separate one's frame runs first, and its
 * rays and lane sources are copied into the fused solver's lanes after its
 * own ray pass (`SameRays`, a `SplitRcFusedTrace` of the page's that copies
 * with a compute pass of its own, the lanes being storage only, and then
 * runs the technique's kernel). Everything after that is each path's own:
 * the trace, the shading, the bounce light, the deposit.
 *
 * Scene: rc-split-bounce's glowing, reflecting box with a lamp inside, so the
 * results carry emission, the lamp's light through its shadow rays, and (on
 * the third frame with the bounce) the bounce light.
 *
 * 1. **Bounce off, one frame after a reset:** every direction's `rays` and
 *    `passed` sums and every probe's count of the frame's rays exactly equal,
 *    probe by probe (by key: the two solvers' slots differ); the radiance
 *    sums within `historyBound`; each lane's result within the per-ray
 *    limits; and the fused solver's rays and sources still the separate
 *    one's.
 * 2. **Bounce on, three frames after a reset:** each lane's result within
 *    `BOUNCE_RESULT_TOLERANCE`, and the histories as in 1, the radiance sums
 *    with that tolerance a ray. The rays from last frame's hits are each
 *    path's own, made from its own lanes and deposited by its own code for
 *    such rays; last frame's results being the same on both paths, so are
 *    those rays, and so are the counts they leave. Three frames, because
 *    the third is the first whose rays bring bounce light: a ray reads the
 *    second-bounce probe at its hit, and on the first two frames every such
 *    probe is new (made that frame from last frame's hits, or with no last
 *    frame at all), so it gives no light (`secondaryLight` in
 *    `wgsl/bounce.ts`). Checked: the third frame's rays carry at least
 *    `MIN_BOUNCE_GAIN` more light on average than the first's.
 */

import type { SceneApi } from '../../../../packages/ddgi-core/src/platform/contract/scene.ts';
import type { SplitRcPlatformFusedTrace } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/platform-fused-trace.ts';
import type { SplitRadianceCascades } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/solver.ts';
import type { SplitRcTechnique } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/technique.ts';
import {
    LANE_WITH_RAY_BYTES,
    LANE_WITH_RAY_WORD,
    RESULT_BYTES,
    RESULT_FLOAT,
    STORED_RAY_BYTES,
    type SplitRcFusedTrace,
    type SplitRcFusedTraceJob,
} from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
import { BIN_SUMS_BYTES, BIN_SUMS_FLOAT } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/deposits.ts';
import { NO_RAY } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/rays.ts';
import { assert } from '../../client.ts';
import { readLanes, type LaneData } from '../rc-split-shared/lanes.ts';
import { readState, slotsByKey, type StoreState } from '../rc-split-shared/probes.ts';
import { Mismatches, readBuffer } from '../rc-split-shared/util.ts';
import { BOX_SETTINGS, BOX_VIEW, describeReflectingBox } from './light-checks.ts';
import { DrivenSolver, startPairRun } from './run.ts';
import type { ScreenStorage, Vector } from './screen.ts';

const SIDE = 48;

/** Threads a workgroup of the page's copy of the same rays: one a word. */
const COPY_WORKGROUP_SIZE = 64;

/** A lamp inside the box, above the floor in front of the corner the camera looks at. */
const LAMP: Vector = [-0.6, 1.2, -0.6];
const LAMP_INTENSITY = 2;

/** A float's unit roundoff: half a step of its 24-bit significand. */
const UNIT_ROUNDOFF = 2 ** -24;

/**
 * How far one ray's result may be from the other path's, relative to the
 * value (radiance, distance) or absolute (the unit normal). Both paths run
 * the same WGSL function (`splitRcTraceAndShade`), compiled into two kernels:
 * a compiler may contract a multiply and an add into one fused step in one
 * kernel and not in the other, which moves a result by a rounding step or so
 * at each such step. 1e-5 is over 80 steps of a float's 2^-24; the measured
 * largest is reported.
 */
const RAY_RESULT_TOLERANCE = 1e-5;
const NORMAL_TOLERANCE = 1e-6;

/**
 * How far a lane's result may be from the other path's on the third frame
 * with the bounce, relative to its radiance. On top of the per-ray limit,
 * the bounce light reads last frame's merged light, which comes from sums
 * whose rays were added in another order on each path (each sum within
 * `historyBound` of the other's) and goes through the merge's products and
 * the cosine average over 32 directions. 1e-4 leaves room for a few such
 * relative errors on sums of up to a few hundred rays; the measured largest
 * is reported.
 */
const BOUNCE_RESULT_TOLERANCE = 1e-4;
/**
 * The least share by which the bounce must raise the rays' mean radiance on
 * the third frame with it over the first, which has none (see the file's
 * comment): proof that the results compared carry bounce light. The box
 * reflects half the light that reaches it, and the light its probes hold is
 * about what its rays bring, so the bounce should add about half (measured:
 * 0.360 on the first frame, 0.359 on the second, 0.527 on the third, +46%).
 * Between frames without bounce light the mean moves by well under 1%, the
 * rays taking other directions.
 */
const MIN_BOUNCE_GAIN = 0.2;
/** A floor under the relative limits, for radiances near 0: well below any light in the scene. */
const ABSOLUTE_FLOOR = 1e-7;

/**
 * How far a direction's radiance sum may be from the other path's. The sum
 * adds up to `rays` positive radiances, in whatever order the threads'
 * atomic adds land, which differs between runs. Each order's sum is within
 * (n - 1) unit roundoffs of the exact sum, relative to it, so two orders'
 * are within twice that of each other; each ray's own radiance may differ
 * by `rayTolerance` besides (the per-ray limit of the case compared). After
 * a second frame the sum also holds the first frame's, shrunk by the decay:
 * the same factor on both paths, so the bound carries over.
 */
function historyBound(rays: number, sum: number, rayTolerance: number): number {
    return (2 * Math.max(rays - 1, 0) * UNIT_ROUNDOFF + rayTolerance) * sum + ABSOLUTE_FLOOR;
}

function describeScene(scene: SceneApi): void {
    describeReflectingBox(scene);
    scene.createLight({ type: 'point', position: LAMP, color: [1, 1, 1], intensity: LAMP_INTENSITY, range: 0, label: 'lamp' });
}

// ---------------------------------------------------------------------------
// The same rays on the fused path
// ---------------------------------------------------------------------------

/**
 * The fused technique's kernel, run after the separate path's rays and
 * sources are copied into the fused solver's lanes. Only the rays from the
 * pixels are replaced: the rays from last frame's hits are made by each
 * path from its own lanes.
 */
class SameRays implements SplitRcFusedTrace {
    private staging: GPUBuffer | null = null;
    private copyGroup: { staging: GPUBuffer; lanes: GPUBuffer; group: GPUBindGroup } | null = null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly kernel: SplitRcPlatformFusedTrace,
        private readonly solver: SplitRadianceCascades,
        private readonly copy: GPUComputePipeline,
    ) {}

    static async create(device: GPUDevice, kernel: SplitRcPlatformFusedTrace, solver: SplitRadianceCascades): Promise<SameRays> {
        const code = /* wgsl */ `
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> lanes: array<u32>;

@compute @workgroup_size(${COPY_WORKGROUP_SIZE})
fn copyWords(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < arrayLength(&source)) {
        lanes[id.x] = source[id.x];
    }
}
`;
        const copy = await device.createComputePipelineAsync({ label: 'rc-split-technique copy the same rays', layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'copyWords' } });
        return new SameRays(device, kernel, solver, copy);
    }

    /** Takes the separate path's lanes and rays, read back after its frame, for the next frame's rays from the pixels. */
    load(lanes: LaneData, rays: Float32Array): void {
        const count = lanes.sources.length;
        this.staging?.destroy();
        const staging = this.device.createBuffer({ label: 'rc-split-technique the same rays', size: count * LANE_WITH_RAY_BYTES, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
        const words = new Uint32Array(staging.getMappedRange());
        const rayWords = new Uint32Array(rays.buffer, rays.byteOffset, rays.length);
        const recordWords = LANE_WITH_RAY_BYTES / 4;
        const resultWords = RESULT_BYTES / 4;
        const storedRayWords = STORED_RAY_BYTES / 4;
        for (let lane = 0; lane < count; lane++) {
            const record = lane * recordWords;
            // The result too, so that a lane the kernel skips (no ray) holds the same as the separate path's.
            words.set(lanes.resultWords.subarray(lane * resultWords, (lane + 1) * resultWords), record + LANE_WITH_RAY_WORD.result);
            words[record + LANE_WITH_RAY_WORD.source] = lanes.sources[lane];
            words.set(rayWords.subarray(lane * storedRayWords, (lane + 1) * storedRayWords), record + LANE_WITH_RAY_WORD.ray);
        }
        staging.unmap();
        this.staging = staging;
    }

    beginFrame(): void {
        this.kernel.beginFrame();
    }

    encode(encoder: GPUCommandEncoder, job: SplitRcFusedTraceJob): void {
        if (!job.fromHits) {
            const lanes = this.solver.rays.buffers?.lanes;
            const staging = this.staging;
            assert(lanes && staging, 'the same rays need the fused solver\'s lanes and a load() first');
            assert(staging.size === lanes.size, `the separate path's lanes make ${staging.size} bytes, the fused solver's lanes hold ${lanes.size}`);
            if (!this.copyGroup || this.copyGroup.staging !== staging || this.copyGroup.lanes !== lanes) {
                const group = this.device.createBindGroup({
                    layout: this.copy.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: staging } },
                        { binding: 1, resource: { buffer: lanes } },
                    ],
                });
                this.copyGroup = { staging, lanes, group };
            }
            // After the fused solver's own ray pass, in the same encoder: its rays are replaced before the kernel reads them.
            const pass = encoder.beginComputePass({ label: 'rc-split-technique copy the same rays' });
            pass.setPipeline(this.copy);
            pass.setBindGroup(0, this.copyGroup.group);
            pass.dispatchWorkgroups(Math.ceil(staging.size / 4 / COPY_WORKGROUP_SIZE));
            pass.end();
        }
        this.kernel.encode(encoder, job);
    }

    dispose(): void {
        this.staging?.destroy();
    }
}

// ---------------------------------------------------------------------------
// The comparisons
// ---------------------------------------------------------------------------

/** The largest relative difference of two lanes' results, over the lanes with a ray, after checking each against its limits. */
function compareResults(what: string, separate: LaneData, fused: LaneData, radianceTolerance: number) {
    assert(separate.sources.length === fused.sources.length, `${what}: ${separate.sources.length} lanes against ${fused.sources.length}`);
    const mismatches = new Mismatches();
    const words = RESULT_BYTES / 4;
    let lanesWithRays = 0;
    let largestRadiance = 0;
    let largestDistance = 0;
    let largestNormal = 0;
    for (let lane = 0; lane < separate.sources.length; lane++) {
        if (separate.sources[lane] === NO_RAY) continue;
        lanesWithRays += 1;
        const first = lane * words;
        const a = (field: number) => separate.results[first + field];
        const b = (field: number) => fused.results[first + field];
        for (let channel = 0; channel < 3; channel++) {
            const left = a(RESULT_FLOAT.radiance + channel);
            const right = b(RESULT_FLOAT.radiance + channel);
            const difference = Math.abs(left - right);
            const scale = Math.max(Math.abs(left), Math.abs(right));
            if (scale > 0) largestRadiance = Math.max(largestRadiance, difference / scale);
            mismatches.expect(difference <= radianceTolerance * scale + ABSOLUTE_FLOOR, () => `lane ${lane} radiance ${channel}: ${left} against ${right}`);
        }
        const distance = Math.abs(a(RESULT_FLOAT.distance) - b(RESULT_FLOAT.distance));
        const distanceScale = Math.abs(a(RESULT_FLOAT.distance));
        largestDistance = Math.max(largestDistance, distance / distanceScale);
        mismatches.expect(distance <= RAY_RESULT_TOLERANCE * distanceScale, () => `lane ${lane} distance: ${a(RESULT_FLOAT.distance)} against ${b(RESULT_FLOAT.distance)}`);
        for (let axis = 0; axis < 3; axis++) {
            const difference = Math.abs(a(RESULT_FLOAT.normal + axis) - b(RESULT_FLOAT.normal + axis));
            largestNormal = Math.max(largestNormal, difference);
            mismatches.expect(difference <= NORMAL_TOLERANCE, () => `lane ${lane} normal ${axis}: ${a(RESULT_FLOAT.normal + axis)} against ${b(RESULT_FLOAT.normal + axis)}`);
        }
        // The packed albedo is a material's, rounded once into 10 bits a channel: the same word on both paths.
        const albedoA = separate.resultWords[first + RESULT_FLOAT.albedo];
        const albedoB = fused.resultWords[first + RESULT_FLOAT.albedo];
        mismatches.expect(albedoA === albedoB, () => `lane ${lane} albedo word: ${albedoA.toString(16)} against ${albedoB.toString(16)}`);
    }
    mismatches.assertNone(`${what}: the two paths' results`);
    assert(lanesWithRays > (SIDE * SIDE) / 2, `${what}: only ${lanesWithRays} lanes have rays`);
    return { lanesWithRays, largestRadianceRelative: largestRadiance, largestDistanceRelative: largestDistance, largestNormal };
}

/**
 * The two solvers' probes and histories, probe by probe by key: the same
 * probes in every cascade, every probe's count of the frame's rays and every
 * direction's `rays` and `passed` exactly equal, and every radiance sum
 * within `historyBound` for `rayTolerance`. The counts are whole numbers of
 * adds of 1, shrunk by the same decay on both paths, so they are equal
 * exactly after any number of frames.
 */
function compareHistories(what: string, solvers: { separate: SplitRadianceCascades; fused: SplitRadianceCascades }, states: { separate: StoreState; fused: StoreState }, sums: { separate: Float32Array; fused: Float32Array }, rayTolerance: number) {
    const { layout } = solvers.separate.probes;
    const mismatches = new Mismatches();
    const sumFloats = BIN_SUMS_BYTES / 4;
    let probes = 0;
    let probesOnOnePathOnly = 0;
    let probesWithRays = 0;
    let directionsWithRays = 0;
    let countDifferences = 0;
    let largestRadianceExcess = 0;
    let largestRadianceRelative = 0;
    for (const [cascade, { bins, binOffset }] of layout.cascades.entries()) {
        const slotsA = slotsByKey(states.separate.cascades[cascade]);
        const slotsB = slotsByKey(states.fused.cascades[cascade]);
        const sameKeys = slotsA.size === slotsB.size && [...slotsA.keys()].every((key) => slotsB.has(key));
        assert(sameKeys, `${what}: cascade ${cascade} has ${slotsA.size} probes on the separate path and ${slotsB.size} on the fused, not all the same keys`);
        probesOnOnePathOnly += [...slotsA.keys()].filter((key) => !slotsB.has(key)).length + [...slotsB.keys()].filter((key) => !slotsA.has(key)).length;
        for (const [key, slotA] of slotsA) {
            const slotB = slotsB.get(key);
            if (slotB === undefined) continue;
            probes += 1;
            const frameRaysA = states.separate.cascades[cascade].record(slotA).frameRays;
            const frameRaysB = states.fused.cascades[cascade].record(slotB).frameRays;
            if (frameRaysA > 0) probesWithRays += 1;
            if (frameRaysA !== frameRaysB) countDifferences += 1;
            mismatches.expect(frameRaysA === frameRaysB, () => `cascade ${cascade} probe ${key}: ${frameRaysA} rays this frame against ${frameRaysB}`);
            for (let bin = 0; bin < bins; bin++) {
                const a = (binOffset + slotA * bins + bin) * sumFloats;
                const b = (binOffset + slotB * bins + bin) * sumFloats;
                const raysA = sums.separate[a + BIN_SUMS_FLOAT.rays];
                const raysB = sums.fused[b + BIN_SUMS_FLOAT.rays];
                const passedA = sums.separate[a + BIN_SUMS_FLOAT.passed];
                const passedB = sums.fused[b + BIN_SUMS_FLOAT.passed];
                if (raysA > 0) directionsWithRays += 1;
                if (raysA !== raysB || passedA !== passedB) countDifferences += 1;
                mismatches.expect(raysA === raysB, () => `cascade ${cascade} probe ${key} direction ${bin}: rays ${raysA} against ${raysB}`);
                mismatches.expect(passedA === passedB, () => `cascade ${cascade} probe ${key} direction ${bin}: passed ${passedA} against ${passedB}`);
                for (let channel = 0; channel < 3; channel++) {
                    const radianceA = sums.separate[a + BIN_SUMS_FLOAT.radiance + channel];
                    const radianceB = sums.fused[b + BIN_SUMS_FLOAT.radiance + channel];
                    const difference = Math.abs(radianceA - radianceB);
                    const scale = Math.max(radianceA, radianceB);
                    const bound = historyBound(Math.max(raysA, raysB), scale, rayTolerance);
                    largestRadianceExcess = Math.max(largestRadianceExcess, difference / bound);
                    if (scale > 0) largestRadianceRelative = Math.max(largestRadianceRelative, difference / scale);
                    mismatches.expect(difference <= bound, () => `cascade ${cascade} probe ${key} direction ${bin} radiance ${channel}: ${radianceA} against ${radianceB} (bound ${bound})`);
                }
            }
        }
    }
    mismatches.assertNone(`${what}: the two paths' histories`);
    assert(directionsWithRays > SIDE * SIDE, `${what}: only ${directionsWithRays} directions got rays`);
    return { probes, probesOnOnePathOnly, probesWithRays, directionsWithRays, countDifferences, largestRadianceRelative, largestRadianceShareOfBound: largestRadianceExcess };
}

/** The mean radiance of the lanes' results, over the lanes with a ray and the three channels. */
function meanRadiance(lanes: LaneData): number {
    const words = RESULT_BYTES / 4;
    let sum = 0;
    let count = 0;
    lanes.sources.forEach((source, lane) => {
        if (source === NO_RAY) return;
        for (let channel = 0; channel < 3; channel++) sum += lanes.results[lane * words + RESULT_FLOAT.radiance + channel];
        count += 3;
    });
    return count > 0 ? sum / count : 0;
}

/** A solver's lanes, and for the separate path its rays, read back. */
async function readTraced(device: GPUDevice, technique: SplitRcTechnique) {
    const solver = technique.solver;
    assert(solver?.rays.buffers, 'the solver should have traced rays');
    const { lanes, rays } = solver.rays.buffers;
    const laneData = await readLanes(device, lanes, solver.rays.placement);
    const rayData = rays ? new Float32Array(await readBuffer(device, rays)) : laneData.rays;
    assert(rayData, 'the rays should be in their buffer or in the lanes');
    return { lanes: laneData, rays: rayData };
}

/**
 * Runs `frames` frames on both paths from a reset, the fused path on the
 * separate path's rays, and compares what the last frame left.
 */
async function compareFrames(device: GPUDevice, storage: ScreenStorage, secondBounce: boolean, frames: number) {
    const what = `${storage.name}: the fused path against the separate passes, the bounce ${secondBounce ? 'on' : 'off'}, ${frames} frame${frames > 1 ? 's' : ''} after a reset`;
    const run = await startPairRun(device, storage, { ...BOX_SETTINGS, secondBounce }, SIDE, describeScene);
    const fusedKernel = run.fused.fusedTrace;
    const fusedSolver = run.fused.solver;
    const separateSolver = run.separate.solver;
    assert(fusedKernel && fusedSolver && separateSolver, `${what}: both techniques should be prepared`);
    const sameRays = await SameRays.create(device, fusedKernel, fusedSolver);
    try {
        const view = BOX_VIEW;
        await run.settle(view);
        // Each technique's world positions for the view; then both start again from nothing.
        await run.frameThroughPlatform(view);
        const separate = new DrivenSolver(run.separate, run.screen);
        const fused = new DrivenSolver(run.fused, run.screen);
        run.separate.resetHistory();
        run.fused.resetHistory();
        const camera = view.frameCamera(storage.reversedDepth);
        let separateTraced: Awaited<ReturnType<typeof readTraced>> | null = null;
        const meanRayRadiance: number[] = [];
        for (let frame = 0; frame < frames; frame++) {
            let encoder = device.createCommandEncoder({ label: 'rc-split-technique separate path' });
            separate.encode(encoder, camera);
            device.queue.submit([encoder.finish()]);
            separateTraced = await readTraced(device, run.separate);
            meanRayRadiance.push(meanRadiance(separateTraced.lanes));
            sameRays.load(separateTraced.lanes, separateTraced.rays);
            encoder = device.createCommandEncoder({ label: 'rc-split-technique fused path' });
            fused.encode(encoder, camera, { fusedTrace: sameRays });
            device.queue.submit([encoder.finish()]);
        }
        assert(separateTraced, `${what}: no frame ran`);
        if (secondBounce) {
            const gain = meanRayRadiance[meanRayRadiance.length - 1] / meanRayRadiance[0] - 1;
            assert(gain >= MIN_BOUNCE_GAIN, `${what}: the last frame's rays carry ${(gain * 100).toFixed(1)}% more light on average than the first's, so little bounce light that the comparison would not show it (means ${meanRayRadiance})`);
        }
        const fusedTraced = await readTraced(device, run.fused);

        // The kernel writes only the results: the rays and sources are still the separate path's.
        const sourcesKept = fusedTraced.lanes.sources.every((source, lane) => source === separateTraced.lanes.sources[lane]);
        const raysKept = fusedTraced.rays.every((value, index) => Object.is(value, separateTraced.rays[index]));
        assert(sourcesKept && raysKept, `${what}: the fused kernel changed a lane's ${sourcesKept ? 'ray' : 'source'}`);

        const rayTolerance = secondBounce ? BOUNCE_RESULT_TOLERANCE : RAY_RESULT_TOLERANCE;
        const results = compareResults(what, separateTraced.lanes, fusedTraced.lanes, rayTolerance);
        const [stateA, stateB, sumsA, sumsB] = await Promise.all([
            readState(device, separateSolver.probes),
            readState(device, fusedSolver.probes),
            readBuffer(device, separateSolver.deposits.binSums),
            readBuffer(device, fusedSolver.deposits.binSums),
        ]);
        const histories = compareHistories(
            what,
            { separate: separateSolver, fused: fusedSolver },
            { separate: stateA, fused: stateB },
            { separate: new Float32Array(sumsA), fused: new Float32Array(sumsB) },
            rayTolerance,
        );
        return { results, histories, lanes: separateTraced.lanes.sources.length, meanRayRadiance };
    } finally {
        sameRays.dispose();
        run.dispose();
    }
}

/** The two paths against each other: one frame without the bounce, and three with it. */
export async function pathChecks(device: GPUDevice, storage: ScreenStorage) {
    return {
        bounceOffOneFrame: await compareFrames(device, storage, false, 1),
        bounceOnThreeFrames: await compareFrames(device, storage, true, 3),
        tolerances: { rayResultRelative: RAY_RESULT_TOLERANCE, normal: NORMAL_TOLERANCE, bounceResultRelative: BOUNCE_RESULT_TOLERANCE, history: '2 (rays - 1) 2^-24 + the case\'s per-ray limit, of the sum' },
    };
}
