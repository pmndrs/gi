/**
 * Step E's trace levers on the RTX 3060 (pmndrs/gi#99, sibling migration
 * step E; DECISIONS 2026-12-01): each lever against the default, timed as an
 * interleaved A/B (off and on alternating within every round, the order
 * reversed every other round, so the hot laptop GPU's drift falls on both
 * sides of each ratio), on two scenes, on rays from points in the air and
 * rays leaving surfaces, closest and any hit.
 *
 * The comparisons:
 *
 * - `quantized-nodes` and `ray-masks`: the platform itself, made twice (every
 *   lever off, and the one lever on), traced through `rays.encodeBatch`, the
 *   production batch kernel. The walk's work per ray comes from the
 *   package's own counted walk (`TraceBatchKernel` with `counters: true`)
 *   over each platform's buffers: it is the production walk with counters
 *   added, so the counts are each side's. Node bytes from `rays.memory`.
 * - `finish-skipped` (bench only, not a lever): gi's closest-hit batch over the
 *   default platform's trees, against the same kernel with the walk's
 *   `bvhFinishClosest` call (the hit's material and normal, worked out once
 *   after the walk) taken out of the package's walk text. gi drops both, so
 *   this is what a `hitNormal: false` on the trace module would be worth;
 *   `@pmndrs/bvh` 0.1.2 has `hitNormal` on its batch kernel's records only
 *   (DECISIONS 2026-12-01). Shadow rays (any hit) never compute either.
 * - `merged-statics` (bench only, the package directly): `SceneTrees` without
 *   gi's platform, once as gi makes it (f32 nodes, no merge) and once with
 *   `mergeStaticInstances` and every instance whose mesh no other instance
 *   uses marked `static: true` (#53: non-instanced geometry in one merged
 *   tree, instancing kept for what repeats). gi can't turn this on: the
 *   package refuses to merge with an `instanceSource` (DECISIONS 2026-12-01).
 *
 * Every side's answers are compared with its partner's (the same hits are
 * expected: quantized boxes only grow, masks are all ones, a merged
 * triangle is tested in world space so a few edge-grazing rays may differ).
 * The oracles (`trace-oracle`, `tlas-oracle` with `VITE_GI_TRACE_LEVERS`)
 * are the correctness check; the agreement here only catches a broken
 * comparison.
 */

import { SceneTrees, TraceBatchKernel as BvhTraceBatchKernel, WALK_COUNTS_BYTES, WALK_COUNTS_WORD, type TraceSceneBuffers as BvhTraceSceneBuffers } from '@pmndrs/bvh';
import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { NO_MATERIALS_WGSL } from '../../../../packages/core/src/platform/trace/material-test-wgsl.ts';
import { batchEntryWgsl, HIT_RECORD_BYTES, HIT_RECORD_WORD, RAY_BYTES, RAY_FLOATS, traceModuleWgsl, type TraceLevers } from '../../../../packages/core/src/platform/trace/index.ts';
import { createRandom } from '../../../../packages/core/src/platform/trace/oracle-fixtures.ts';
import type { AdapterSummary } from '../../contract.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { RAY_DIRECTION_SEED, RC_HALTON_FIRST_INDEX, RC_LOADED_DISPATCHES, RC_RAYS_PER_PROBE, RC_SEED, RC_TILE_SIZE, RC_VIEW } from './config.ts';
import { createDispatchTimer, measureDispatches, type DispatchTimer } from './dispatch-timer.ts';
import { readBuffer, timePassesBackToBack, uploadRays, yieldToBrowser } from './ours-bench.ts';
import { makePlacementRays, rayProblems, tileGrid } from './rc-rays.ts';
import { makeProbeGrid, makeProbeRays as makeGridRays, makeSphereDirections } from './rays.ts';
import { fullBrowserVersion, requestBenchDevice } from './run.ts';
import { findManifest, loadBenchScene, type BenchScene } from './scene-source.ts';
import { median } from './statistics.ts';
import { makeVariantProbeRays, probeOrigins, surfaceProbes } from './surface-ray-variants.ts';

/** The comparisons this page can run, in the order it runs them. */
export const LEVER_COMPARISONS = ['quantized-nodes', 'ray-masks', 'finish-skipped', 'merged-statics'] as const;
export type LeverComparison = (typeof LEVER_COMPARISONS)[number];

/** Rounds of the interleaved A/B: each round times every set on both sides, adjacent; the order flips every round. */
const ROUNDS = 8;
/** Per side, set and round: warm-ups, single dispatches waited for one by one, then back to back for about `loadedMs`. */
const TIMING = { warmups: 2, timed: 5, loadedMs: 250 } as const;
/** A broken comparison, not a lever's error: the oracles are the correctness check (see the file comment). */
const MIN_AGREEMENT = 0.999;

/** The text the `finish-skipped` walk takes out of the package's closest-hit walk (twice: the loop's exit and the end). */
const FINISH_CALL = 'bvhFinishClosest(result, hitRecord, hitSlot)';
const FINISH_CALLS = 2;

interface RaySet {
    readonly name: 'surface' | 'surface-any' | 'air-grid' | 'air-grid-any';
    readonly mode: 'closest' | 'any';
    readonly rays: GPUBuffer;
    readonly count: number;
}

/** One side of an A/B: how it records a dispatch of a set, and what it writes per ray. */
interface Side {
    readonly name: string;
    resultBytes(mode: 'closest' | 'any'): number;
    encode(encoder: GPUCommandEncoder, set: RaySet, results: GPUBuffer, timestampWrites: GPUComputePassTimestampWrites | undefined): void;
}

/** The walk's mean work per ray, from the package's counted walk. */
export interface WalkCounts {
    readonly steps: number;
    readonly meshNodes: number;
    readonly topLevelNodes: number;
    readonly instanceEntries: number;
    readonly triangleTests: number;
    /** Share of rays where the counted walk found the side's own production answer. */
    readonly agreementWithProduction: number;
}

export interface LeverSetResult {
    readonly set: RaySet['name'];
    readonly mode: 'closest' | 'any';
    readonly rays: number;
    /** Loaded Mrays/s per round, off (A) and on (B). */
    readonly offMraysPerRound: number[];
    readonly onMraysPerRound: number[];
    /** On over off, per round (above 1: the lever is faster), and its median, min and max. */
    readonly ratioPerRound: number[];
    readonly ratioMedian: number;
    readonly ratioMin: number;
    readonly ratioMax: number;
    /** Share of rays with the same answer on both sides (closest: hit and miss alike, `t` within 1e-4 relative). */
    readonly agreement: number;
    readonly offCounts: WalkCounts | null;
    readonly onCounts: WalkCounts | null;
}

export interface LeverComparisonResult {
    readonly comparison: LeverComparison;
    readonly off: string;
    readonly on: string;
    readonly sets: LeverSetResult[];
    /** Node bytes (allocated and in use) each side holds, where the comparison changes them. */
    readonly memory: { readonly off: { nodes: number; nodesInUse: number }; readonly on: { nodes: number; nodesInUse: number } } | null;
    /** `merged-statics`: instances marked static and merged, and the groups the package made. */
    readonly merged?: { readonly staticInstances: number; readonly instances: number; readonly groups: number };
}

export interface LeversSceneResult {
    readonly scene: string;
    readonly meshes: number;
    readonly instances: number;
    readonly instancedTriangles: number;
    readonly camera: string;
    readonly probes: number;
    readonly comparisons: LeverComparisonResult[];
}

export interface LeversBenchData {
    readonly benchmark: 'trace-levers';
    readonly rounds: number;
    readonly timing: typeof TIMING;
    readonly userAgent: string;
    readonly browserVersion: string | null;
    readonly scenes: LeversSceneResult[];
}

/** A frame with nothing for techniques to do: the platform only uploads and builds. */
const IDLE_FRAME: FrameInput = {
    deltaTime: 0,
    budget: { units: 0 },
    camera: { position: [0, 0, 0], view: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], projection: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], near: 0.1, far: 100 },
};

interface OpenPlatform {
    readonly platform: GIPlatformImpl;
    readonly buffers: BvhTraceSceneBuffers;
    readonly levers: TraceLevers;
}

/** Describes the scene through the platform with these levers, waits until every tree and the top level are placed. */
async function openPlatform(device: GPUDevice, scene: BenchScene, levers: TraceLevers, label: string): Promise<OpenPlatform> {
    const platform = new GIPlatformImpl(device, { label, rayBatches: true, traceLevers: levers });
    const material = platform.scene.createMaterial({ albedo: [0.8, 0.8, 0.8] });
    const meshes = scene.meshes.map((mesh) => platform.scene.createMesh({ positions: mesh.positions, indices: mesh.indices }));
    scene.instances.forEach((instance, index) => {
        const handle = platform.scene.createInstance({ mesh: meshes[instance.meshIndex], materials: [material], transform: instance.objectToWorld });
        // The surface probes name instances by position; the hit records name scene-copy slots.
        if (platform.sceneCopy.instanceSlot(handle) !== index) throw new Error(`${label}: instance ${index} has slot ${platform.sceneCopy.instanceSlot(handle)}`);
    });
    await platform.prepare();
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: `${label} frame` });
        platform.encode(encoder, IDLE_FRAME);
        device.queue.submit([encoder.finish()]);
    };
    frame(); // uploads the scene; the trees start building
    await platform.rays.whenBuilt();
    frame(); // places the trees, builds the top level's shape
    await platform.rays.whenBuilt();
    frame(); // places a shape that came after the trees
    await device.queue.onSubmittedWorkDone();
    if (platform.rays.building) throw new Error(`${label}: trees still building`);
    if (platform.rays.topLevelInstanceCount !== scene.instances.length) throw new Error(`${label}: the top level holds ${platform.rays.topLevelInstanceCount} of ${scene.instances.length} instances`);
    const [nodes, triangles, topLevel] = platform.rays.module.resources().map((resource) => (resource as GPUBufferBinding).buffer);
    const buffers: BvhTraceSceneBuffers = {
        nodes,
        triangles,
        topLevel,
        triangleLeaves: 'records',
        positionLayout: 'vec4',
        nodeFormat: levers.quantizedNodes === true ? 'quantized' : 'f32',
        // The platform owns them: nothing here frees them.
        byteLength: nodes.size + triangles.size + topLevel.size,
        destroy: () => {},
    };
    return { platform, buffers, levers };
}

/** The platform's own batch kernel (`rays.encodeBatch`): gi's 24-byte closest records, one word per any-hit ray. */
function platformSide(name: string, open: OpenPlatform): Side {
    return {
        name,
        resultBytes: (mode) => (mode === 'closest' ? HIT_RECORD_BYTES : 4),
        encode: (encoder, set, results, timestampWrites) =>
            open.platform.rays.encodeBatch(encoder, { mode: set.mode, rays: set.rays, hits: results, count: set.count }, timestampWrites),
    };
}

/** gi's closest-hit batch (no materials: the bench's are opaque) over a scene's buffers, the walk as compiled, or with its finish taken out. */
async function finishSide(device: GPUDevice, name: string, buffers: BvhTraceSceneBuffers, skipFinish: boolean): Promise<Side> {
    const module = traceModuleWgsl({ group: 0, firstBinding: 0 });
    const calls = module.split(FINISH_CALL).length - 1;
    if (calls !== FINISH_CALLS) throw new Error(`the package's walk calls ${FINISH_CALL} ${calls} times, not ${FINISH_CALLS}: the finish-skipped walk is out of date`);
    const walk = skipFinish ? module.split(FINISH_CALL).join('result') : module;
    const code = `${walk}\n${NO_MATERIALS_WGSL}\n${batchEntryWgsl('closest', 1)}`;
    const pipeline = await device.createComputePipelineAsync({
        label: name,
        layout: 'auto',
        compute: { module: device.createShaderModule({ label: name, code }), entryPoint: 'giBatch' },
    });
    const sceneGroup = device.createBindGroup({
        label: `${name} scene`,
        layout: pipeline.getBindGroupLayout(0),
        entries: [buffers.nodes, buffers.triangles, buffers.topLevel].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return {
        name,
        resultBytes: () => HIT_RECORD_BYTES,
        encode: (encoder, set, results, timestampWrites) => {
            if (set.mode !== 'closest') throw new Error('the finish-skipped comparison traces closest-hit rays only');
            const batchGroup = device.createBindGroup({
                label: `${name} batch`,
                layout: pipeline.getBindGroupLayout(1),
                entries: [
                    { binding: 0, resource: { buffer: set.rays, offset: 0, size: set.count * RAY_BYTES } },
                    { binding: 1, resource: { buffer: results, offset: 0, size: set.count * HIT_RECORD_BYTES } },
                ],
            });
            dispatch2d(device, encoder, name, pipeline, [sceneGroup, batchGroup], set.count, timestampWrites);
        },
    };
}

/** The package's batch kernel over `SceneTrees` buffers: compact 24-byte records (`hitNormal: false`), gi's layout. */
function packageSide(name: string, kernel: BvhTraceBatchKernel, buffers: BvhTraceSceneBuffers): Side {
    return {
        name,
        resultBytes: (mode) => (mode === 'closest' ? HIT_RECORD_BYTES : 4),
        encode: (encoder, set, results, timestampWrites) => kernel.encode(encoder, buffers, { mode: set.mode, rays: set.rays, results, count: set.count, ...(timestampWrites ? { timestampWrites } : {}) }),
    };
}

/** A 2D dispatch of a 64-wide batch kernel, as the platform's `encodeBatch` records it. */
function dispatch2d(
    device: GPUDevice,
    encoder: GPUCommandEncoder,
    label: string,
    pipeline: GPUComputePipeline,
    groups: readonly GPUBindGroup[],
    count: number,
    timestampWrites: GPUComputePassTimestampWrites | undefined,
): void {
    const workgroups = Math.ceil(count / 64);
    const x = Math.min(workgroups, device.limits.maxComputeWorkgroupsPerDimension);
    const y = Math.ceil(workgroups / x);
    const pass = encoder.beginComputePass({ label, ...(timestampWrites ? { timestampWrites } : {}) });
    pass.setPipeline(pipeline);
    groups.forEach((group, index) => pass.setBindGroup(index, group));
    pass.dispatchWorkgroups(x, y);
    pass.end();
}

/** One side on one set: single dispatches, then back to back for about `loadedMs`; the loaded median's rate and the answers. */
async function timeSide(device: GPUDevice, timer: DispatchTimer, side: Side, set: RaySet): Promise<{ mrays: number; results: ArrayBuffer }> {
    const bytes = set.count * side.resultBytes(set.mode);
    const results = device.createBuffer({ label: `${side.name} ${set.name} results`, size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    try {
        const single = await measureDispatches(() => timer.time((encoder, writes) => side.encode(encoder, set, results, writes)), TIMING.warmups, TIMING.timed);
        const dispatches = Math.min(RC_LOADED_DISPATCHES.max, Math.max(RC_LOADED_DISPATCHES.min, Math.round(TIMING.loadedMs / Math.max(single.medianMs, 1e-3))));
        const samples = await timePassesBackToBack(device, (encoder, writes) => side.encode(encoder, set, results, writes), dispatches);
        const loadedMs = median(samples);
        return { mrays: set.count / loadedMs / 1000, results: await readBuffer(device, results, bytes) };
    } finally {
        results.destroy();
    }
}

/** Share of rays with the same answer: closest records (`t` within 1e-4 relative, misses alike), or blocked words. */
function answerAgreement(mode: 'closest' | 'any', a: ArrayBuffer, b: ArrayBuffer, count: number): number {
    let agree = 0;
    if (mode === 'any') {
        const wordsA = new Uint32Array(a);
        const wordsB = new Uint32Array(b);
        for (let ray = 0; ray < count; ray++) if (wordsA[ray] === wordsB[ray]) agree++;
        return count > 0 ? agree / count : 1;
    }
    const recordWords = HIT_RECORD_BYTES / 4;
    const floatsA = new Float32Array(a);
    const floatsB = new Float32Array(b);
    for (let ray = 0; ray < count; ray++) {
        const tA = floatsA[ray * recordWords + HIT_RECORD_WORD.t];
        const tB = floatsB[ray * recordWords + HIT_RECORD_WORD.t];
        if ((tA < 0 && tB < 0) || (tA >= 0 && tB >= 0 && Math.abs(tA - tB) <= 1e-4 * Math.max(1, tA))) agree++;
    }
    return count > 0 ? agree / count : 1;
}

/** The package's counted walk over `buffers`, compiled as the side's walk is: the mean work per ray, and its agreement with the side's answers. */
async function countWalk(device: GPUDevice, buffers: BvhTraceSceneBuffers, rayMasks: boolean, set: RaySet, production: ArrayBuffer): Promise<WalkCounts> {
    const kernel = await BvhTraceBatchKernel.create(device, { label: 'levers counted', counters: true, nodeFormat: buffers.nodeFormat, rayMasks, triangleLeaves: 'records', hitNormal: false });
    const bytes = set.count * WALK_COUNTS_BYTES;
    const results = device.createBuffer({ label: 'levers counted results', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    try {
        const encoder = device.createCommandEncoder({ label: 'levers counted' });
        kernel.encode(encoder, buffers, { mode: set.mode, rays: set.rays, results, count: set.count });
        device.queue.submit([encoder.finish()]);
        const counted = await readBuffer(device, results, bytes);
        const words = new Uint32Array(counted);
        const floats = new Float32Array(counted);
        const recordWords = WALK_COUNTS_BYTES / 4;
        const sums = { steps: 0, meshNodes: 0, topLevelNodes: 0, instanceEntries: 0, triangleTests: 0 };
        let agree = 0;
        const productionFloats = new Float32Array(production);
        const productionWords = new Uint32Array(production);
        for (let ray = 0; ray < set.count; ray++) {
            const base = ray * recordWords;
            sums.steps += words[base + WALK_COUNTS_WORD.steps];
            sums.meshNodes += words[base + WALK_COUNTS_WORD.meshNodes];
            sums.topLevelNodes += words[base + WALK_COUNTS_WORD.topLevelNodes];
            sums.instanceEntries += words[base + WALK_COUNTS_WORD.instanceEntries];
            sums.triangleTests += words[base + WALK_COUNTS_WORD.triangleTests];
            const countedT = floats[base + WALK_COUNTS_WORD.t];
            if (set.mode === 'any') {
                if ((countedT > 0) === (productionWords[ray] !== 0)) agree++;
            } else {
                const t = productionFloats[ray * (HIT_RECORD_BYTES / 4) + HIT_RECORD_WORD.t];
                if ((t < 0 && countedT < 0) || (t >= 0 && countedT >= 0 && Math.abs(t - countedT) <= 1e-4 * Math.max(1, t))) agree++;
            }
        }
        const mean = (value: number) => value / Math.max(1, set.count);
        return {
            steps: mean(sums.steps),
            meshNodes: mean(sums.meshNodes),
            topLevelNodes: mean(sums.topLevelNodes),
            instanceEntries: mean(sums.instanceEntries),
            triangleTests: mean(sums.triangleTests),
            agreementWithProduction: set.count > 0 ? agree / set.count : 1,
        };
    } finally {
        results.destroy();
        kernel.destroy();
    }
}

interface MeasureContext {
    readonly device: GPUDevice;
    readonly timer: DispatchTimer;
    readonly progress: (message: string) => void;
    readonly sceneId: string;
}

/**
 * The interleaved A/B: every round times every set on both sides back to
 * back, off first in even rounds and on first in odd ones. Ratios are on
 * over off within a round.
 */
async function interleaved(
    context: MeasureContext,
    comparison: LeverComparison,
    off: Side,
    on: Side,
    sets: readonly RaySet[],
    count: ((side: 'off' | 'on', set: RaySet, production: ArrayBuffer) => Promise<WalkCounts>) | null,
): Promise<LeverSetResult[]> {
    const { device, timer, progress, sceneId } = context;
    const rates = sets.map(() => ({ off: [] as number[], on: [] as number[] }));
    const firstAnswers = sets.map(() => ({ off: null as ArrayBuffer | null, on: null as ArrayBuffer | null }));
    for (let round = 0; round < ROUNDS; round++) {
        for (const [index, set] of sets.entries()) {
            const order: ['off' | 'on', Side][] = round % 2 === 0 ? [['off', off], ['on', on]] : [['on', on], ['off', off]];
            for (const [which, side] of order) {
                const run = await timeSide(device, timer, side, set);
                rates[index][which].push(run.mrays);
                if (round === 0) firstAnswers[index][which] = run.results;
            }
            await yieldToBrowser();
        }
        progress(`${sceneId} ${comparison}: round ${round + 1} of ${ROUNDS}: ${sets.map((set, index) => `${set.name} ${(rates[index].on[round] / rates[index].off[round]).toFixed(3)}`).join(', ')}`);
    }
    const results: LeverSetResult[] = [];
    for (const [index, set] of sets.entries()) {
        const ratios = rates[index].on.map((rate, round) => rate / rates[index].off[round]);
        const sorted = [...ratios].sort((a, b) => a - b);
        const answers = firstAnswers[index];
        if (!answers.off || !answers.on) throw new Error('no answers from round 1');
        results.push({
            set: set.name,
            mode: set.mode,
            rays: set.count,
            offMraysPerRound: rates[index].off,
            onMraysPerRound: rates[index].on,
            ratioPerRound: ratios,
            ratioMedian: median(ratios),
            ratioMin: sorted[0],
            ratioMax: sorted[sorted.length - 1],
            agreement: answerAgreement(set.mode, answers.off, answers.on, set.count),
            offCounts: count ? await count('off', set, answers.off) : null,
            onCounts: count ? await count('on', set, answers.on) : null,
        });
    }
    return results;
}

interface OpenTrees {
    readonly trees: SceneTrees;
    readonly buffers: BvhTraceSceneBuffers;
    readonly staticInstances: number;
    /** The package's instance handles, in the scene's order. */
    readonly instances: number[];
}

/** `SceneTrees` straight from the package, as gi makes it (f32, records, no swap, one batch), merged or not (see the file comment). */
async function openSceneTrees(device: GPUDevice, scene: BenchScene, merge: boolean): Promise<OpenTrees> {
    const trees = await SceneTrees.create(device, {
        label: merge ? 'levers merged statics' : 'levers unmerged',
        nodeFormat: 'f32',
        triangleLeaves: 'records',
        refine: false,
        mergeStaticInstances: merge,
        gpuMaxBatchBytes: Infinity,
    });
    const meshes = scene.meshes.map((mesh) => trees.addMesh({ positions: mesh.positions, indices: mesh.indices }));
    const uses = new Array<number>(scene.meshes.length).fill(0);
    for (const instance of scene.instances) uses[instance.meshIndex]++;
    let staticInstances = 0;
    const instances = scene.instances.map((instance, index) => {
        const isStatic = merge && uses[instance.meshIndex] === 1;
        if (isStatic) staticInstances++;
        return trees.addInstance({ mesh: meshes[instance.meshIndex], objectToWorld: instance.objectToWorld, instanceIndex: index, static: isStatic });
    });
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: 'levers trees frame' });
        trees.update(encoder);
        device.queue.submit([encoder.finish()]);
    };
    for (let pass = 0; pass < 3; pass++) {
        frame();
        await trees.whenBuilt();
    }
    frame();
    await device.queue.onSubmittedWorkDone();
    if (trees.building) throw new Error('the package trees are still building');
    return { trees, buffers: trees.traceBuffers, staticInstances, instances };
}

/** Builds the four ray sets: RC1.5's screen-probe rays leaving surfaces, and a probe grid's rays from points in the air of the same size, closest and any. */
async function makeRaySets(device: GPUDevice, scene: BenchScene, sceneId: string, off: OpenPlatform, owned: GPUBuffer[]): Promise<{ sets: RaySet[]; probes: number; camera: string }> {
    const manifest = findManifest(sceneId);
    const camera = manifest.cameras[0];
    const view = { width: RC_VIEW.width, height: RC_VIEW.height, tileSize: RC_TILE_SIZE };
    const placementRays = makePlacementRays({ position: camera.position, target: camera.target, fovYDeg: camera.fovYDeg }, view, RC_HALTON_FIRST_INDEX);
    const placementCount = tileGrid(view).count;
    const placement = uploadRays(device, 'levers placement', placementRays);
    owned.push(placement);
    const hits = device.createBuffer({ label: 'levers placement hits', size: placementCount * HIT_RECORD_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const encoder = device.createCommandEncoder({ label: 'levers placement' });
    off.platform.rays.encodeBatch(encoder, { mode: 'closest', rays: placement, hits, count: placementCount });
    device.queue.submit([encoder.finish()]);
    const placementHits = await readBuffer(device, hits, placementCount * HIT_RECORD_BYTES);
    hits.destroy();
    const probes = surfaceProbes(placementRays, placementHits, scene.meshes, scene.instances);
    const surface = makeVariantProbeRays({
        origins: probeOrigins(probes, 'platform'),
        normals: probes.normals,
        count: probes.count,
        raysPerProbe: RC_RAYS_PER_PROBE,
        kind: 'cosine-stratified',
        random: createRandom(RC_SEED),
    });
    const airGrid = makeGridRays(makeProbeGrid(scene.probeBox, probes.count), makeSphereDirections(RC_RAYS_PER_PROBE, RAY_DIRECTION_SEED));
    const problems = [...rayProblems('surface', surface), ...rayProblems('air-grid', airGrid)];
    if (problems.length > 0) throw new Error(`bad rays: ${problems.join('; ')}`);
    const surfaceBuffer = uploadRays(device, 'levers surface', surface);
    const airBuffer = uploadRays(device, 'levers air-grid', airGrid);
    owned.push(surfaceBuffer, airBuffer);
    const surfaceCount = surface.length / RAY_FLOATS;
    const airCount = airGrid.length / RAY_FLOATS;
    return {
        sets: [
            { name: 'surface', mode: 'closest', rays: surfaceBuffer, count: surfaceCount },
            { name: 'surface-any', mode: 'any', rays: surfaceBuffer, count: surfaceCount },
            { name: 'air-grid', mode: 'closest', rays: airBuffer, count: airCount },
            { name: 'air-grid-any', mode: 'any', rays: airBuffer, count: airCount },
        ],
        probes: probes.count,
        camera: camera.name,
    };
}

function nodeMemory(memory: { nodes: number; nodesInUse: number }): { nodes: number; nodesInUse: number } {
    return { nodes: memory.nodes, nodesInUse: memory.nodesInUse };
}

/** Every comparison asked for, on one scene, over the ray sets of the modes asked for. */
async function runScene(context: MeasureContext, comparisons: readonly LeverComparison[], modes: readonly RaySet['mode'][]): Promise<LeversSceneResult> {
    const { device, progress, sceneId } = context;
    progress(`${sceneId}: loading geometry`);
    const scene = await loadBenchScene(sceneId, 'manifest');
    progress(`${sceneId}: ${scene.meshes.length} meshes, ${scene.instances.length} instances, ${scene.instancedTriangles} triangles`);
    const owned: GPUBuffer[] = [];
    const off = await openPlatform(device, scene, {}, `levers ${sceneId} off`);
    try {
        const { sets: allSets, probes, camera } = await makeRaySets(device, scene, sceneId, off, owned);
        progress(`${sceneId}: ${probes} screen probes from camera "${camera}"; ${allSets[0].count} surface rays, ${allSets[2].count} air rays`);
        const sets = allSets.filter((set) => modes.includes(set.mode));
        const results: LeverComparisonResult[] = [];
        const offCount = (production: ArrayBuffer, set: RaySet) => countWalk(device, off.buffers, false, set, production);

        for (const comparison of comparisons) {
            if (comparison === 'quantized-nodes' || comparison === 'ray-masks') {
                const levers: TraceLevers = comparison === 'quantized-nodes' ? { quantizedNodes: true } : { rayMasks: true };
                const on = await openPlatform(device, scene, levers, `levers ${sceneId} ${comparison}`);
                try {
                    progress(`${sceneId} ${comparison}: platform ready, nodes ${off.platform.rays.memory.nodesInUse} bytes off, ${on.platform.rays.memory.nodesInUse} on`);
                    const setResults = await interleaved(context, comparison, platformSide('off', off), platformSide(comparison, on), sets, (side, set, production) =>
                        side === 'off' ? offCount(production, set) : countWalk(device, on.buffers, levers.rayMasks === true, set, production),
                    );
                    results.push({ comparison, off: 'every lever off', on: comparison, sets: setResults, memory: { off: nodeMemory(off.platform.rays.memory), on: nodeMemory(on.platform.rays.memory) } });
                } finally {
                    on.platform.dispose();
                }
            } else if (comparison === 'finish-skipped') {
                const plain = await finishSide(device, 'walk as compiled', off.buffers, false);
                const skipped = await finishSide(device, 'walk without its finish', off.buffers, true);
                const setResults = await interleaved(context, comparison, plain, skipped, sets.filter((set) => set.mode === 'closest'), null);
                results.push({ comparison, off: 'gi batch kernel, the walk as compiled', on: 'the same with bvhFinishClosest taken out (bench only)', sets: setResults, memory: null });
            } else {
                const unmerged = await openSceneTrees(device, scene, false);
                let merged: OpenTrees | null = null;
                const kernel = await BvhTraceBatchKernel.create(device, { label: 'levers package', nodeFormat: 'f32', rayMasks: false, triangleLeaves: 'records', hitNormal: false });
                try {
                    merged = await openSceneTrees(device, scene, true);
                    const groups = countMergedGroups(merged);
                    progress(`${sceneId} merged-statics: ${merged.staticInstances} of ${scene.instances.length} instances static, ${groups} merged group(s); nodes ${unmerged.trees.memory.nodesInUse} bytes unmerged, ${merged.trees.memory.nodesInUse} merged`);
                    const mergedTrees = merged;
                    const setResults = await interleaved(context, comparison, packageSide('unmerged', kernel, unmerged.buffers), packageSide('merged', kernel, mergedTrees.buffers), sets, (side, set, production) =>
                        countWalk(device, side === 'off' ? unmerged.buffers : mergedTrees.buffers, false, set, production),
                    );
                    results.push({
                        comparison,
                        off: 'SceneTrees as gi makes it (no merge), package batch kernel',
                        on: 'mergeStaticInstances, instances of single-use meshes static (bench only)',
                        sets: setResults,
                        memory: { off: nodeMemory(unmerged.trees.memory), on: nodeMemory(merged.trees.memory) },
                        merged: { staticInstances: merged.staticInstances, instances: scene.instances.length, groups },
                    });
                } finally {
                    kernel.destroy();
                    unmerged.trees.dispose();
                    merged?.trees.dispose();
                }
            }
            for (const result of results[results.length - 1].sets) {
                progress(
                    `${sceneId} ${comparison} ${result.set}: on/off median ${result.ratioMedian.toFixed(3)} (${result.ratioMin.toFixed(3)}-${result.ratioMax.toFixed(3)}), ` +
                        `agreement ${(result.agreement * 100).toFixed(3)}%` +
                        (result.offCounts && result.onCounts ? `, steps ${result.offCounts.steps.toFixed(1)} -> ${result.onCounts.steps.toFixed(1)}` : ''),
                );
            }
            await yieldToBrowser();
        }
        return { scene: sceneId, meshes: scene.meshes.length, instances: scene.instances.length, instancedTriangles: scene.instancedTriangles, camera, probes, comparisons: results };
    } finally {
        off.platform.dispose();
        for (const buffer of owned) buffer.destroy();
    }
}

/** Merged groups the package made: the groups its instances report being merged into. */
function countMergedGroups(open: OpenTrees): number {
    const groups = new Set<number>();
    for (const instance of open.instances) {
        const group = open.trees.instanceStatus(instance).mergedInto;
        if (group !== null) groups.add(group);
    }
    return groups.size;
}

/**
 * The page: every comparison on every scene, then the report. Fails only on a broken comparison (agreement under {@link MIN_AGREEMENT}).
 * `modes` narrows the ray sets (default both): half the sets is half the load, which a laptop GPU needs to stay inside the clock rule.
 */
export async function runLeversPage(sceneIds: readonly string[], comparisons: readonly LeverComparison[], modes: readonly RaySet['mode'][] = ['closest', 'any']): Promise<void> {
    const startTime = performance.now();
    const lines: string[] = [];
    const progress = (message: string): void => {
        lines.push(message);
        console.info(`[trace-levers] ${message}`);
    };
    let deviceErrors: string[] = [];
    let adapterSummary: AdapterSummary | null = null;
    let data: LeversBenchData | null = null;
    let status: 'pass' | 'fail' = 'pass';
    let message: string | undefined;
    try {
        const { device } = await requestBenchDevice();
        deviceErrors = watchDevice(device);
        adapterSummary = summarizeAdapterInfo(device.adapterInfo, device.features);
        if (!device.features.has('subgroups')) throw new Error('the levers are measured on the GPU trees and top level, which need subgroups');
        const timer = await createDispatchTimer(device);
        const scenes: LeversSceneResult[] = [];
        try {
            for (const sceneId of sceneIds) scenes.push(await runScene({ device, timer, progress, sceneId }, comparisons, modes));
        } finally {
            timer.dispose();
        }
        data = { benchmark: 'trace-levers', rounds: ROUNDS, timing: TIMING, userAgent: navigator.userAgent, browserVersion: await fullBrowserVersion(), scenes };
        const failures = scenes.flatMap((scene) =>
            scene.comparisons.flatMap((comparison) =>
                comparison.sets.flatMap((set) => {
                    const problems: string[] = [];
                    if (set.agreement < MIN_AGREEMENT) problems.push(`${scene.scene} ${comparison.comparison} ${set.set}: the two sides agree on ${(set.agreement * 100).toFixed(3)}% of rays`);
                    for (const counts of [set.offCounts, set.onCounts]) {
                        if (counts && counts.agreementWithProduction < MIN_AGREEMENT) problems.push(`${scene.scene} ${comparison.comparison} ${set.set}: the counted walk agrees with its side on ${(counts.agreementWithProduction * 100).toFixed(3)}%`);
                    }
                    return problems;
                }),
            ),
        );
        if (failures.length > 0) {
            status = 'fail';
            message = failures.join(' | ');
        }
        await drainDevice(device);
    } catch (error) {
        status = 'fail';
        message = error instanceof Error ? error.message : String(error);
    }
    reportGpuTest({
        status,
        message,
        data: (data ?? { benchmark: 'trace-levers' }) as unknown as Record<string, unknown>,
        adapter: adapterSummary,
        deviceErrors,
        startTime,
        logLines: lines,
    });
}
