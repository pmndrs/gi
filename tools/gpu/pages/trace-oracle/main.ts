/**
 * Trace oracle: runs every oracle case through the real WGSL tracer on this
 * GPU and compares with the CPU reference (and with answers worked out by hand).
 *
 * Cases: thin walls, mirrored and non-uniform transforms, instancing, a closed
 * thin box no interior ray may escape, random scenes, and about two million
 * rays aimed at the seams of a tessellated quad (they must not slip through).
 * Everything runs once per variant (see VARIANTS), always with the watertight
 * test of Woop et al. (the tracer's only triangle test):
 * - `platform`: through the platform object (T1.3): the scene API, `prepare`,
 *   frames, then the `rays` backend's `encodeBatch`. Hits report scene-copy
 *   instance slots, which the page maps back to the case's instance indices.
 *   The page reaches platform internals directly (it constructs
 *   `GIPlatformImpl` for `rays.whenBuilt()` and `sceneCopy.instanceSlot()`);
 *   inline tracing from a technique's own kernel, the way DDGI traces, is
 *   checked by `trace-inline`. It traces the trees hosts get: every mesh on
 *   its GPU (H-PLOC) tree with subgroups, on tinybvh's (the fallback)
 *   without (#26). Two more variants check the fallback:
 *   - `platform-tinybvh`: every mesh on tinybvh's tree (`gpuFirst: false`,
 *     M1's path), on any device;
 *   - `platform-refused`: GPU trees deeper than 3 levels refused, so those
 *     meshes fall back to tinybvh's while the rest keep their GPU trees
 *     (needs subgroups; skipped without);
 *   `platform` copies the case's scene in while the platform prepares, as a
 *   host does: the scene copy stages the meshes for the GPU, and H-PLOC reads
 *   them from its staging buffers (#23; checked: exactly each staged mesh's
 *   bytes read from staging, none uploaded from arrays). The `indices-16bit`
 *   case adds 16-bit indices, and one mesh made before `prepare`, so one
 *   batch holds staged and array meshes. The other two create theirs before `prepare`, so those meshes are
 *   packed on the CPU and the builders get the arrays;
 * - `watertight-tinybvh`: the same trees assembled and traced directly;
 * - `watertight-tmbuild`: trees built by three-mesh-bvh and converted;
 * - `watertight-lbvh`: trees built on the GPU by the LBVH builder (B1,
 *   `@pmndrs/bvh`'s `createMeshLayoutBuilder`), read back and assembled the
 *   same way. It runs only when the device has subgroups; without them the
 *   builder would fall back to tinybvh, which the variants above already cover;
 * - `watertight-hploc`: the same with the GPU H-PLOC builder (B2).
 * The default device limits are used on purpose: the oracle scenes are tiny and
 * the core has to work there.
 *
 * URL option: `?sharedRays=100000` shrinks the shared-edge scenes for a quick look.
 *
 * Step E's levers (pmndrs/gi#99): `VITE_GI_TRACE_LEVERS` (../trace-bench/trace-levers-env.ts)
 * turns levers on for the `platform*` variants, which then check the trees and walk
 * the levers make; the other variants trace gi's own f32 scenes and don't change.
 * With `merged-statics` (#53) the platform variants give every instance its own
 * copy of its mesh and mark it static, so every visible GI instance merges into a
 * world-space group (mirrored and instanced ones included); the page then also
 * requires that some case merged.
 */

import { createMeshBvhBuilder, type MeshBvhBuilder } from '@pmndrs/bvh/worker';
import {
    assembleTraceScene,
    createCpuTracer,
    HIT_RECORD_BYTES,
    newTraceStats,
    RAY_BYTES,
    TRACE_MODULE_ENTRIES,
    TraceBatchKernel,
    uploadTraceScene,
    type TraceSceneData,
} from '../../../../packages/core/src/platform/trace/index.ts';
import { type TracedHit } from '../../../../packages/core/src/platform/trace/oracle-compare.ts';
import { createMeshLayoutBuilder, createTinyBvhBuilder, type MeshLayoutBuilder } from '@pmndrs/bvh';
import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import type { MeshHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { MergedStaticCounts, MeshTreeCounts } from '../../../../packages/core/src/platform/trace/ray-queries.ts';
import { buildMeshBvhWithTinyBvh } from '../../../../packages/core/src/platform/trace/mesh-bvh-topology.ts';
import { assert, runGpuTest } from '../../client.ts';
import {
    buildOracleCases,
    FULL_SIZES,
    sharedEdgeCase,
    unpackRay,
    type OracleCase,
    type SharedEdgeCase,
} from './cases.ts';
import { IDENTITY_MATRIX } from '../trace-bench/gltf-geometry.ts';
import { buildMeshBvhWithTmbvh } from '../trace-bench/tmbvh-convert.ts';
import { pageTraceLevers, traceLeverNames } from '../trace-bench/trace-levers-env.ts';
import {
    computeReferenceAnswersYielding,
    evaluateCase,
    evaluateSharedEdgeCase,
    sharedEdgeFailures,
    type CaseResult,
    type SharedEdgeReport,
    type TracerAnswers,
} from './check.ts';

/**
 * What each pass of the oracle traces: the triangle test, and who built the
 * per-mesh trees. `three-mesh-bvh` trees are built by that library and
 * converted to our layout (../trace-bench/tmbvh-convert.ts), the T0.10 part C
 * experiment; they are traced by the same WGSL walk.
 */
interface OracleVariant {
    name: string;
    treeSource: 'platform' | 'tinybvh' | 'three-mesh-bvh' | 'gpu-lbvh' | 'gpu-hploc';
    /** For `platform`: which trees the platform's meshes are on when the rays are traced (T2.12, #26). Default `host`. */
    platformTrees?: PlatformTrees;
}

/** The states of the platform's mesh trees the oracle checks (see the file comment). */
type PlatformTrees = 'host' | 'tinybvh' | 'refused';

/** `platform-refused` refuses GPU trees deeper than this, so the oracle's bigger meshes fall back to tinybvh. */
const REFUSED_DEPTH = 3;

const VARIANTS: OracleVariant[] = [
    { name: 'platform', treeSource: 'platform', platformTrees: 'host' },
    { name: 'platform-tinybvh', treeSource: 'platform', platformTrees: 'tinybvh' },
    { name: 'platform-refused', treeSource: 'platform', platformTrees: 'refused' },
    { name: 'watertight-tinybvh', treeSource: 'tinybvh' },
    { name: 'watertight-tmbuild', treeSource: 'three-mesh-bvh' },
    { name: 'watertight-lbvh', treeSource: 'gpu-lbvh' },
    { name: 'watertight-hploc', treeSource: 'gpu-hploc' },
];

/** Step E's levers for the platform variants (`VITE_GI_TRACE_LEVERS`; every lever off when unset). */
const TRACE_LEVERS = pageTraceLevers();

/** Each platform variant's mesh tree counts per case, for the report. */
const platformTreeLog: Record<string, Record<string, MeshTreeCounts>> = {};

/** Each platform variant's merged static counts per case (#53; all 0 without the `merged-statics` lever), for the report. */
const platformMergedLog: Record<string, Record<string, MergedStaticCounts>> = {};

/** Each platform variant's GPU build geometry bytes, summed over the cases (#23), for the report. */
const platformGeometryLog: Record<string, { fromStaging: number; uploadedFromArrays: number }> = {};

/** The GPU builders (B1 LBVH, B2 H-PLOC), made once the device is known. */
const gpuBuilders = new Map<'gpu-lbvh' | 'gpu-hploc', MeshLayoutBuilder>();

/** three-mesh-bvh target leaf size for the converted trees, as in the benchmark's default. */
const TMBUILD_LEAF_SIZE = 4;

/** Rays per shared-edge scene. Two scenes, so 2 million in total for each triangle test. */
const DEFAULT_SHARED_EDGE_RAYS = 1_000_000;

/** Rays the CPU port of the walk traces per case, to report the stack depth it needs. */
const STACK_PROBE_RAYS = 2000;

/** Rays of each shared-edge scene also checked against the brute-force reference. */
const SHARED_EDGE_REFERENCE_RAYS = 20000;

const HIT_RECORD_WORDS = HIT_RECORD_BYTES / 4;

interface GpuAnswers {
    closest: Float32Array;
    closestWords: Uint32Array;
    blocked: Uint32Array;
}

async function readBuffer(device: GPUDevice, source: GPUBuffer, byteLength: number): Promise<ArrayBuffer> {
    const readback = device.createBuffer({
        label: 'oracle readback',
        size: byteLength,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = device.createCommandEncoder({ label: 'oracle readback' });
    encoder.copyBufferToBuffer(source, 0, readback, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const copy = readback.getMappedRange().slice(0);
    readback.unmap();
    readback.destroy();
    return copy;
}

/** Records one batch: the low-level kernel or the platform's `encodeBatch`. */
type EncodeBatch = (encoder: GPUCommandEncoder, batch: { mode: 'closest' | 'any'; rays: GPUBuffer; results: GPUBuffer; count: number }) => void;

/** Traces the packed rays on the GPU in both modes and reads the results back. */
async function traceOnGpu(device: GPUDevice, encodeBatch: EncodeBatch, packedRays: Float32Array): Promise<GpuAnswers> {
    const count = packedRays.length / 8;
    const rays = device.createBuffer({ label: 'oracle rays', size: count * RAY_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(rays, 0, packedRays as Float32Array<ArrayBuffer>);
    const hitBytes = count * HIT_RECORD_BYTES;
    const anyBytes = count * 4;
    const hits = device.createBuffer({ label: 'oracle hits', size: hitBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const occlusion = device.createBuffer({ label: 'oracle occlusion', size: anyBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

    const encoder = device.createCommandEncoder({ label: 'oracle trace' });
    encodeBatch(encoder, { mode: 'closest', rays, results: hits, count });
    encodeBatch(encoder, { mode: 'any', rays, results: occlusion, count });
    device.queue.submit([encoder.finish()]);

    const hitData = await readBuffer(device, hits, hitBytes);
    const anyData = await readBuffer(device, occlusion, anyBytes);
    rays.destroy();
    hits.destroy();
    occlusion.destroy();
    return {
        closest: new Float32Array(hitData),
        closestWords: new Uint32Array(hitData),
        blocked: new Uint32Array(anyData),
    };
}


/** One ray's closest-hit record as the comparison code wants it. */
function hitAt(answers: GpuAnswers, index: number): TracedHit | null {
    const base = index * HIT_RECORD_WORDS;
    const t = answers.closest[base];
    if (!(t >= 0)) return null;
    return {
        hit: true,
        t,
        instanceIndex: answers.closestWords[base + 1],
        triangleIndex: answers.closestWords[base + 2],
        frontFace: answers.closestWords[base + 3] !== 0,
        u: answers.closest[base + 4],
        v: answers.closest[base + 5],
    };
}

/** The read-back results in the form the checks (check.ts) take. */
function tracerAnswers(answers: GpuAnswers): TracerAnswers {
    return {
        closest: (index) => hitAt(answers, index),
        any: (index) => answers.blocked[index] !== 0,
    };
}

interface BuiltScene {
    data: TraceSceneData;
    buildMs: number;
}

async function buildScene(builder: MeshBvhBuilder, oracleCase: OracleCase, variant: OracleVariant): Promise<BuiltScene> {
    const start = performance.now();
    let bvhs;
    if (variant.treeSource === 'three-mesh-bvh') {
        bvhs = oracleCase.meshes.map((mesh) => buildMeshBvhWithTmbvh(mesh, TMBUILD_LEAF_SIZE).bvh);
    } else if (variant.treeSource === 'gpu-lbvh' || variant.treeSource === 'gpu-hploc') {
        const gpuBuilder = gpuBuilders.get(variant.treeSource);
        assert(gpuBuilder, `the ${variant.treeSource} builder was not made`);
        const results = await gpuBuilder.buildLayouts(oracleCase.meshes);
        for (const result of results) assert(result.builtBy === variant.treeSource, `a mesh fell back to ${result.builtBy}: ${result.fallbackReason}`);
        bvhs = results.map((result) => result.layout);
    } else {
        bvhs = await Promise.all(oracleCase.meshes.map((mesh) => builder.build(mesh)));
    }
    const data = assembleTraceScene(bvhs, oracleCase.instances);
    return { data, buildMs: performance.now() - start };
}

/** Deepest stack the CPU port of the walk used over the first rays of a case. */
function probeStackDepth(scene: TraceSceneData, oracleCase: OracleCase): number {
    const tracer = createCpuTracer(scene);
    const stats = newTraceStats();
    const rayCount = Math.min(STACK_PROBE_RAYS, oracleCase.rays.length / 8);
    for (let index = 0; index < rayCount; index++) {
        const ray = unpackRay(oracleCase.rays, index);
        tracer.closest(ray, stats);
        tracer.any(ray, stats);
    }
    return stats.maxStackSize;
}

/** A frame with no technique work: the platform only uploads the scene and places trees. */
const IDLE_FRAME: FrameInput = {
    deltaTime: 0,
    budget: { units: 0 },
    camera: { position: [0, 0, 0], view: IDENTITY_MATRIX, projection: IDENTITY_MATRIX, near: 0.1, far: 100 },
};

/**
 * Traces a case through the platform object: the scene API, `prepare`, frames
 * until the mesh trees are in the state `trees` asks for (see the file
 * comment), then the `rays` backend's `encodeBatch`. Uses internals a host
 * doesn't have: `rays.whenBuilt()`, `rays.meshTreeCounts` and
 * `sceneCopy.instanceSlot()`. Hits report scene-copy instance slots; they
 * are mapped back to the case's own instance indices for the checks.
 */
async function traceThroughPlatform(
    device: GPUDevice,
    oracleCase: OracleCase,
    trees: PlatformTrees,
    treeLog: Record<string, MeshTreeCounts>,
    mergedLog: Record<string, MergedStaticCounts>,
    geometryLog: { fromStaging: number; uploadedFromArrays: number },
): Promise<GpuAnswers> {
    const platform = new GIPlatformImpl(device, {
        label: `oracle ${oracleCase.name}`,
        rayBatches: true,
        meshTrees: trees === 'host' ? {} : trees === 'tinybvh' ? { gpuFirst: false } : { gpuMaxDepth: REFUSED_DEPTH },
        traceLevers: TRACE_LEVERS,
    });
    // `host` copies the scene in while preparing (staged for the GPU), but for the case's meshes packed on the CPU;
    // the fallbacks copy it all in before (packed on the CPU).
    const descriptors = oracleCase.meshes.map((mesh) => ({
        positions: mesh.positions,
        indices: mesh.indices ?? Uint32Array.from({ length: mesh.positions.length / 3 }, (_, index) => index),
    }));
    const packedOnCpu = new Set(trees === 'host' ? (oracleCase.platformMeshesPackedOnCpu ?? []) : []);
    let preparing: Promise<void> | null = null;
    try {
        const madeBeforePrepare = descriptors.map((descriptor, meshIndex) => (packedOnCpu.has(meshIndex) ? platform.scene.createMesh(descriptor) : null));
        preparing = trees === 'host' ? platform.prepare() : null;
        // Awaited below; handled here too, so a throw before then (createMesh, say) doesn't leave it rejected unhandled.
        preparing?.catch(() => {});
        const material = platform.scene.createMaterial({ albedo: [1, 1, 1] });
        // With the merged-statics lever (#53) every instance gets a mesh of its own (the same geometry, so the
        // same reference) and is marked static, so every one the trees can merge does: the trees merge only
        // single-use meshes, and the cases' shared meshes (instancing, the mirrored box) are the ones to check.
        // Hidden and non-GI instances stay instanced (the package's rule).
        const merging = TRACE_LEVERS.mergedStatics === true;
        // Every mesh the scene holds, and whether the scene copy packed it on the CPU (made before `prepare`):
        // the H-PLOC byte check below counts them.
        const made: { meshIndex: number; packedOnCpu: boolean }[] = [];
        const unclaimed = [...madeBeforePrepare];
        const meshFor = (meshIndex: number): MeshHandle => {
            const before = unclaimed[meshIndex];
            if (before) {
                unclaimed[meshIndex] = null;
                made.push({ meshIndex, packedOnCpu: true });
                return before;
            }
            made.push({ meshIndex, packedOnCpu: false });
            return platform.scene.createMesh(descriptors[meshIndex]);
        };
        const shared = merging ? [] : descriptors.map((_, meshIndex) => meshFor(meshIndex));
        const caseIndexBySlot = new Map<number, number>();
        for (const instance of oracleCase.instances) {
            const handle = platform.scene.createInstance({
                mesh: merging ? meshFor(instance.meshIndex) : shared[instance.meshIndex],
                materials: [material],
                transform: instance.objectToWorld,
                visible: instance.visible,
                contributesToGI: instance.contributesToGi,
                static: merging,
            });
            caseIndexBySlot.set(platform.sceneCopy.instanceSlot(handle), instance.instanceIndex);
        }
        // A mesh made before `prepare` that no instance used is still in the scene.
        unclaimed.forEach((mesh, meshIndex) => {
            if (mesh) made.push({ meshIndex, packedOnCpu: true });
        });
        await (preparing ?? platform.prepare());
        const frame = (): void => {
            const encoder = device.createCommandEncoder({ label: 'oracle platform frame' });
            platform.encode(encoder, IDLE_FRAME);
            device.queue.submit([encoder.finish()]);
        };
        frame(); // uploads the scene; the GPU (or the worker, the fallback) starts building
        await platform.rays.whenBuilt();
        frame(); // places the trees and builds the top level
        await platform.rays.whenBuilt();
        frame(); // places the top level's shape if it came after the trees
        assert(!platform.rays.building, 'the platform still reports trees building');
        const counts = platform.rays.meshTreeCounts;
        treeLog[oracleCase.name] = counts;
        // A merged-away mesh has no tree of its own; each merged group has one, built as any mesh's (#53).
        const merged = platform.rays.mergedStaticCounts;
        mergedLog[oracleCase.name] = merged;
        const meshCount = (merging ? oracleCase.instances.length : oracleCase.meshes.length) - merged.meshesMergedAway + merged.groups;
        assert(counts.onGpuTrees + counts.onTinybvhTrees === meshCount, `${oracleCase.name}: ${counts.onGpuTrees} + ${counts.onTinybvhTrees} meshes have trees, not ${meshCount}`);
        const hostOnGpu = trees === 'host' && device.features.has('subgroups');
        if (hostOnGpu) assert(counts.onGpuTrees === meshCount, `${oracleCase.name}: only ${counts.onGpuTrees} of ${meshCount} meshes are on GPU trees`);
        if (trees === 'tinybvh' || (trees === 'host' && !hostOnGpu)) {
            assert(counts.onTinybvhTrees === meshCount, `${oracleCase.name}: only ${counts.onTinybvhTrees} of ${meshCount} meshes are on tinybvh trees`);
        }
        if (trees === 'refused') {
            assert(counts.onTinybvhTrees === counts.gpuTreesRefused, `${oracleCase.name}: ${counts.gpuTreesRefused} GPU trees were refused but ${counts.onTinybvhTrees} meshes are on tinybvh trees`);
        }
        // #23: staged meshes reach H-PLOC from the scene copy's staging buffers, never uploaded a second time.
        const geometry = platform.rays.treeBuildGeometryBytes;
        geometryLog.fromStaging += geometry.fromStaging;
        geometryLog.uploadedFromArrays += geometry.uploadedFromArrays;
        // Exactly each mesh's bytes, by where the scene copy put it: staged, or packed on the CPU (one batch may hold
        // both). A merged group's world-space geometry is the trees' own, never staged: it is uploaded from arrays,
        // so the exact count holds only when nothing merged (#53).
        if (hostOnGpu && merged.groups === 0) {
            const expected = { fromStaging: 0, uploadedFromArrays: 0 };
            for (const { meshIndex, packedOnCpu: onCpu } of made) {
                if (onCpu) expected.uploadedFromArrays += builderGeometryBytes(descriptors[meshIndex]);
                else expected.fromStaging += builderGeometryBytes(descriptors[meshIndex]);
            }
            assert(
                geometry.fromStaging === expected.fromStaging && geometry.uploadedFromArrays === expected.uploadedFromArrays,
                `${oracleCase.name}: H-PLOC read ${geometry.fromStaging} bytes from staging and was given ${geometry.uploadedFromArrays} bytes of arrays; expected ${expected.fromStaging} and ${expected.uploadedFromArrays}`,
            );
        }

        const answers = await traceOnGpu(device, (encoder, batch) => {
            platform.rays.encodeBatch(encoder, { mode: batch.mode, rays: batch.rays, hits: batch.results, count: batch.count });
        }, oracleCase.rays);
        // GiHit.instance is the scene-copy slot; the checks know the case's instance indices.
        for (let ray = 0; ray < answers.blocked.length; ray++) {
            const base = ray * HIT_RECORD_WORDS;
            if (!(answers.closest[base] >= 0)) continue;
            const caseIndex = caseIndexBySlot.get(answers.closestWords[base + 1]);
            answers.closestWords[base + 1] = caseIndex ?? UNKNOWN_SLOT;
        }
        return answers;
    } finally {
        platform.dispose();
    }
}

/** Bytes a GPU tree builder reads for a mesh's indices and positions: whole words, so an odd count of 16-bit indices takes one more. */
function builderGeometryBytes(mesh: { readonly positions: Float32Array; readonly indices: Uint16Array | Uint32Array }): number {
    const indexBytes = mesh.indices instanceof Uint16Array ? Math.ceil(mesh.indices.length / 2) * 4 : mesh.indices.byteLength;
    return mesh.positions.byteLength + indexBytes;
}

/** Reported for a hit on a slot that holds none of the case's instances, so the checks fail it. */
const UNKNOWN_SLOT = 0xffffffff;

/** Traces a case in a variant and returns the answers plus the trees (for the stack and size report). */
async function traceCase(
    device: GPUDevice,
    kernel: TraceBatchKernel,
    builder: MeshBvhBuilder,
    oracleCase: OracleCase,
    variant: OracleVariant,
): Promise<{ answers: GpuAnswers; built: BuiltScene }> {
    const built = await buildScene(builder, oracleCase, variant);
    if (variant.treeSource === 'platform') {
        const treeLog = (platformTreeLog[variant.name] ??= {});
        const mergedLog = (platformMergedLog[variant.name] ??= {});
        const geometryLog = (platformGeometryLog[variant.name] ??= { fromStaging: 0, uploadedFromArrays: 0 });
        return { answers: await traceThroughPlatform(device, oracleCase, variant.platformTrees ?? 'host', treeLog, mergedLog, geometryLog), built };
    }
    const buffers = uploadTraceScene(device, built.data, oracleCase.name);
    try {
        return { answers: await traceOnGpu(device, (encoder, batch) => kernel.encode(encoder, buffers, batch), oracleCase.rays), built };
    } finally {
        buffers.destroy();
    }
}

async function runSharedEdgeCase(
    device: GPUDevice,
    kernel: TraceBatchKernel,
    builder: MeshBvhBuilder,
    oracleCase: SharedEdgeCase,
    variant: OracleVariant,
): Promise<SharedEdgeReport> {
    const { answers } = await traceCase(device, kernel, builder, oracleCase, variant);
    return evaluateSharedEdgeCase(oracleCase, tracerAnswers(answers), SHARED_EDGE_REFERENCE_RAYS);
}

function summarize(result: CaseResult, stackUsed: number, scene: TraceSceneData, buildMs: number) {
    return {
        rays: result.rays,
        closest: {
            matches: result.closest.matches,
            ambiguous: result.closest.ambiguous,
            mismatches: result.closest.mismatches,
            maxTError: Number(result.closest.maxTError.toExponential(2)),
        },
        any: { matches: result.any.matches, ambiguous: result.any.ambiguous, mismatches: result.any.mismatches },
        closestEscapes: result.closestEscapes,
        anyEscapes: result.anyEscapes,
        referenceEscapes: result.referenceEscapes,
        expectationFailures: result.expectationFailures.length,
        topLevelDepth: scene.topLevel.maxDepth,
        maxMeshDepth: scene.maxMeshDepth,
        requiredStack: scene.requiredStackSize,
        stackUsedByCpuPort: stackUsed,
        sceneBytes: scene.byteLength,
        buildMs: Math.round(buildMs),
    };
}

const sharedRays = Number(new URLSearchParams(location.search).get('sharedRays')) || DEFAULT_SHARED_EDGE_RAYS;

await runGpuTest(async ({ device, log }) => {
    log(`trace levers on the platform variants: ${traceLeverNames(TRACE_LEVERS).join(', ') || 'none (the default)'}`);
    const builder = createMeshBvhBuilder({ worker: 'auto' });
    assert(builder.usesWorker, 'the BVH builder did not start its worker');

    // The worker must give the same tree as building on this thread.
    {
        const sample = buildOracleCases(FULL_SIZES).find((entry) => entry.name === 'random-soup');
        assert(sample !== undefined, 'random-soup case missing');
        const fromWorker = await builder.build(sample.meshes[0]);
        const inline = buildMeshBvhWithTinyBvh(sample.meshes[0], await createTinyBvhBuilder());
        const inlineNodes = new Uint8Array(inline.nodes);
        assert(
            fromWorker.nodeCount === inline.nodeCount &&
                fromWorker.maxDepth === inline.maxDepth &&
                new Uint8Array(fromWorker.nodes).every((byte, position) => byte === inlineNodes[position]),
            'the worker built a different tree than the main thread',
        );
        log(`worker build matches the inline build (${inline.nodeCount} nodes, depth ${inline.maxDepth})`);
    }

    const failures: string[] = [];
    const byTest: Record<string, { cases: Record<string, unknown>; sharedEdges: SharedEdgeReport[] }> = {};
    let deepestStackUsed = 0;
    let deepestRequired = 0;

    // The brute-force answers are the slow part of the page, so compute them once per case.
    const cases = buildOracleCases(FULL_SIZES);
    const references = [];
    for (const oracleCase of cases) references.push(await computeReferenceAnswersYielding(oracleCase));

    for (const kind of ['gpu-lbvh', 'gpu-hploc'] as const) gpuBuilders.set(kind, await createMeshLayoutBuilder(device, { prefer: kind, label: `oracle ${kind}` }));
    const skipped: string[] = [];
    for (const variant of VARIANTS) {
        const gpuBuilder = variant.treeSource === 'gpu-lbvh' || variant.treeSource === 'gpu-hploc' ? gpuBuilders.get(variant.treeSource) : undefined;
        if (gpuBuilder && gpuBuilder.kind === 'tinybvh') {
            skipped.push(`${variant.name}: ${gpuBuilder.fallbackReason}`);
            log(`[${variant.name}] skipped: ${gpuBuilder.fallbackReason}`);
            continue;
        }
        // The platform builds trees on the GPU only with subgroups (T2.12), so without them nothing is refused.
        if (variant.treeSource === 'platform' && variant.platformTrees === 'refused' && !device.features.has('subgroups')) {
            skipped.push(`${variant.name}: the device has no "subgroups" feature, so the platform builds no GPU trees`);
            log(`[${variant.name}] skipped: no subgroups`);
            continue;
        }
        const kernel = await TraceBatchKernel.create(device);
        const results = { cases: {} as Record<string, unknown>, sharedEdges: [] as SharedEdgeReport[] };
        byTest[variant.name] = results;

        for (const [caseIndex, oracleCase] of cases.entries()) {
            const { answers, built } = await traceCase(device, kernel, builder, oracleCase, variant);

            const result = evaluateCase(oracleCase, tracerAnswers(answers), references[caseIndex]);
            const stackUsed = probeStackDepth(built.data, oracleCase);
            deepestStackUsed = Math.max(deepestStackUsed, stackUsed);
            deepestRequired = Math.max(deepestRequired, built.data.requiredStackSize);
            results.cases[oracleCase.name] = summarize(result, stackUsed, built.data, built.buildMs);
            log(
                `[${variant.name}] ${oracleCase.name}: ${result.rays} rays, closest ${result.closest.mismatches} mismatches / ${result.closest.ambiguous} ambiguous, ` +
                    `any ${result.any.mismatches} / ${result.any.ambiguous}, ` +
                    `escapes closest ${result.closestEscapes.ordinary} + ${result.closestEscapes.edgeAimed} at corners, ` +
                    `any ${result.anyEscapes.ordinary} + ${result.anyEscapes.edgeAimed} at corners`,
            );
            for (const failure of result.failures) failures.push(`[${variant.name}] ${oracleCase.name}: ${failure}`);
        }

        for (const transformed of [false, true]) {
            const report = await runSharedEdgeCase(device, kernel, builder, sharedEdgeCase(sharedRays, transformed), variant);
            results.sharedEdges.push(report);
            log(
                `[${variant.name}] ${report.name}: ${report.slipped} of ${report.rays} rays slipped between triangles ` +
                    `(${report.slippedAny} any-hit)`,
            );
            for (const failure of sharedEdgeFailures(report)) failures.push(`[${variant.name}] ${report.name}: ${failure}`);
        }
    }
    builder.dispose();

    const limits = device.limits;
    assert(failures.length === 0, failures.slice(0, 12).join('\n'));
    const slippedTotals: Record<string, number> = {};
    for (const variant of VARIANTS) {
        if (!byTest[variant.name]) continue;
        slippedTotals[variant.name] = byTest[variant.name].sharedEdges.reduce((sum, report) => sum + report.slipped, 0);
    }
    // platform-refused must have refused some GPU trees, and kept others, somewhere in the cases.
    const refusedLog = platformTreeLog['platform-refused'];
    if (refusedLog) {
        const counts = Object.values(refusedLog);
        assert(counts.some((count) => count.gpuTreesRefused > 0), 'platform-refused: no GPU tree was refused');
        assert(counts.some((count) => count.onGpuTrees > 0), 'platform-refused: every GPU tree was refused');
    }
    // merged-statics (#53): every platform variant that ran must have merged somewhere, or the lever checked nothing.
    if (TRACE_LEVERS.mergedStatics === true) {
        for (const [variant, log] of Object.entries(platformMergedLog)) {
            const groups = Object.values(log).reduce((sum, merged) => sum + merged.groups, 0);
            assert(groups > 0, `${variant}: the merged-statics lever is on, but no case merged an instance`);
        }
    }
    return {
        traceLevers: traceLeverNames(TRACE_LEVERS),
        skipped,
        platformMeshTrees: platformTreeLog,
        platformMergedStatics: platformMergedLog,
        platformGpuBuildGeometryBytes: platformGeometryLog,
        sharedEdgeRaysPerTest: byTest[VARIANTS[0].name].sharedEdges.reduce((sum, report) => sum + report.rays, 0),
        slippedTotals,
        byTest,
        traceStorageBuffers: TRACE_MODULE_ENTRIES.length,
        batchKernelStorageBuffers: TRACE_MODULE_ENTRIES.length + 2,
        maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
        maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
        deepestStackUsedByCpuPort: deepestStackUsed,
        deepestStackRequired: deepestRequired,
    };
}, {
    // As a host asking optionalFeatures(adapter): the platform then keeps its top level on the GPU (B1a).
    optionalFeatures: ['subgroups'],
});
