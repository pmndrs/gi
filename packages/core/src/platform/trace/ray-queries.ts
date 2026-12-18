/**
 * The `rays` query backend over the platform's scene copy: what techniques
 * get as `context.queries.rays`.
 *
 * Since the sibling migration's step D (docs/internal/plans/sibling-migration.md) the
 * trees are `@pmndrs/bvh`'s `SceneTrees`, driven from the scene copy. This
 * file keeps gi's side of it:
 *
 * - **Meshes are the scene copy's mesh slots.** Each upload adds the mesh to
 *   the trees under its own slot (`addMesh(geometry, { handle: slot })`), or,
 *   for a slot uploaded again (`updateMesh`), gives it the new geometry
 *   (`replaceMesh`): rays keep its old tree until the new one is placed.
 *   Removals go first, since a slot may be removed and reused in one frame.
 *   A mesh the scene copy staged for the GPU is read by the GPU builder from
 *   its staging buffer, not uploaded again (staged-tree-geometry.ts, #23).
 * - **Instances are the scene copy's own table** (`instanceSource`). The GPU
 *   top level's gather reads each instance straight from the scene module's
 *   records ({@link INSTANCE_SOURCE_WGSL}), so a moved instance is written
 *   once, by the scene copy, and costs no CPU work here. The CPU sees the
 *   instances only when a top-level shape is built or checked
 *   (`packGiInstances`). `GiHit.instance` is the scene copy's instance slot,
 *   so a hit reads its surface through the scene module
 *   (`giInstanceTriangle(hit.instance, hit.triangle)`), and `GiHit.triangle`
 *   is the triangle's index in the mesh as the host gave it.
 * - **gi's rules for the trees** (DECISIONS 2026-11-28 and 2026-11-30): the
 *   GPU's H-PLOC tree is final (`refine: false`), tinybvh builds only what the
 *   GPU can't (no subgroups, the builder off or not compiled, a tree refused),
 *   64-byte f32 nodes and 48-byte triangle records (the walk in wgsl.ts is
 *   compiled for those; step E's `quantizedNodes` lever switches both to 32-byte
 *   quantized nodes), one GPU batch per update. Merged static instances
 *   only with the `mergedStatics` lever (see below).
 * - **Deforming meshes.** Each pose the scene copy takes is handed on as the
 *   scene copy's vertex buffer at the mesh's offsets (`setPose`); the trees
 *   refit the mesh's tree from it in the same frame and rebuild it when the
 *   refit drifts. Its top-level box is the mesh's `deformBounds` box.
 * - **Materials in the walk** (T4.2). The walk consults a triangle's material
 *   only where the triangle's flag bit 0 says so (material-test-wgsl.ts), and
 *   `gi/triangle-flags` (triangle-flags.ts) keeps that bit right: on every
 *   mesh whose triangle records an update wrote (`onTrianglesWritten`, in that
 *   update's encoder), and on the meshes of instances whose materials changed.
 *   So the `rays` module depends on the scene module, whose material tables
 *   the walk reads.
 * - **Merged static instances** (#53; the `mergedStatics` trace lever, off
 *   by default). The trees merge the instances the scene copy marks static
 *   (`InstanceDescriptor.static`, kept until the instance moves, is hidden
 *   or shown, or goes) into world-space groups, one tree each, when the
 *   instance's mesh has no other instance. The snapshot carries the marks,
 *   and every upload's `staticChanged` reaches `trees.update`, so a merged
 *   instance that moves leaves its group. A hit on a merged triangle names
 *   its source instance (the record's word 11) and the triangle's index in
 *   that instance's mesh, so techniques see the same `GiHit` as unmerged.
 *   `gi/triangle-flags` rewrites a group's records by their source
 *   instances' meshes (triangle-flags.ts).
 *
 * Nothing here recompiles: the WGSL is fixed, and buffers that grow bump
 * `module.version` so kernels rebuild their bind group only.
 */

import {
    GPU_TREE_MAX_DEPTH,
    GpuFirstTrees,
    GpuMeshRefit,
    GpuTopLevel,
    INSTANCE_FLAG as RECORD_FLAG,
    INSTANCE_MASK_ALL,
    INSTANCE_MASK_SHIFT,
    SceneTrees,
    type FirstTreeBuilder,
    type GpuTopLevelInstanceSnapshot,
    type GpuTreeBatchResult,
    type GpuTopLevelInstanceSource,
    type MeshRefitVertices,
    type SceneTreesOptions,
    type SceneTreesUpdateResult,
    type SceneTrianglesWrittenEvent,
} from '@pmndrs/bvh';
import { createBvhWorkerPool, type BvhWorkerPool } from '@pmndrs/bvh/worker';
import { GILimitError, GINotReadyError } from '../contract/errors.ts';
import type { InstanceHandle } from '../contract/handles.ts';
import type { RayQueries } from '../contract/queries.ts';
import type { SceneChanges } from '../contract/scene-copy.ts';
import type { BindingSlot, ComputeKernel, KernelBuilder, WgslModule } from '../contract/wgsl.ts';
import { SHADER_STAGE_COMPUTE } from '../kernel-builder.ts';
import { SettleCounter, trimmedCapacity } from '../scene/buffer-trim.ts';
import type { MeshLayout } from '../scene/mesh-packing.ts';
import { MATERIAL_FLAG, MATERIAL_WORD, NONE } from '../scene/layout.ts';
import type { PlatformScene, SceneUpload } from '../scene/platform-scene.ts';
import type { GpuTimer } from '../timing/gpu-timer.ts';
import { createMaterialTestModule, MATERIAL_TEST_UNIFORM_BYTES } from './material-test-wgsl.ts';
import { StagedTreeGeometry, type TreeBuildGeometryBytes } from './staged-tree-geometry.ts';
import { RAY_BYTES } from './trace-gpu.ts';
import { MERGED_GROUP_RANGE, TriangleFlagsKernels, type MeshTriangleRange } from './triangle-flags.ts';
import { BATCH_WORKGROUP_SIZE, batchEntryWgsl, HIT_RECORD_BYTES, TRACE_MODULE_ENTRIES, traceModuleWgsl, type TraceLevers } from './wgsl.ts';

export interface PlatformRayQueriesOptions {
    /** Prefix for GPU object labels. */
    readonly label?: string;
    /** `worker` (default) builds mesh trees and top-level shapes in module workers; `main` on this thread. */
    readonly buildIn?: 'worker' | 'main';
    /**
     * Read the GPU top level's refit stats back, for counters and warnings.
     * Off by default (hosts are promised no readbacks frame after frame); the platform turns it
     * on with `gpuTiming`.
     */
    readonly diagnostics?: boolean;
    /** Where the trees report a refit they had to repair, and a GPU tree build that failed (once each). Defaults to `console.warn`. */
    readonly warn?: (message: string) => void;
    /** How mesh trees are made (T2.12); the defaults are what hosts get. */
    readonly meshTrees?: MeshTreeOptions;
    /**
     * Step E's measured levers (wgsl.ts, {@link TraceLevers}), each off by
     * default. Read here, once: they set the trees' node format and the
     * walk's text for the backend's life.
     */
    readonly traceLevers?: TraceLevers;
}

/**
 * How mesh trees are made. Not host-facing: the platform passes these through
 * from its implementation options, for the repository's tools and tests.
 */
export interface MeshTreeOptions {
    /**
     * Mesh trees from the GPU (H-PLOC) for every uploaded mesh (at load, and added or replaced
     * later), on a device with subgroups. Default true; false forces the fallback, tinybvh only
     * (M1's path), so tools can test it on a device that has subgroups.
     */
    readonly gpuFirst?: boolean;
    /** GPU trees deeper than this are refused, and the mesh falls back to tinybvh. Default `GPU_TREE_MAX_DEPTH` (47, `@pmndrs/bvh`). */
    readonly gpuMaxDepth?: number;
    /**
     * Builds the trees instead of the GPU H-PLOC. For unit tests, which
     * run in Node without a GPU; it is used whatever the device's features.
     */
    readonly firstTreeBuilder?: FirstTreeBuilder;
}

/** Where the top level is kept up to date: refit on the GPU, or the CPU fallback without subgroups. */
export type TopLevelPath = 'gpu-refit' | 'cpu';

/** The timed pass names (`stats.passes`); pages and examples read them. */
export const TOP_LEVEL_REFIT_PASS = 'platform/top-level refit';
export const MESH_REFIT_PASS = 'platform/mesh refit';

/** What `update` needs of the GPU timer: writes for a pass, and taking them back when the pass didn't run. */
export type RayQueriesTimer = Pick<GpuTimer, 'computePass' | 'dropPass'>;

/** Counts of the mesh trees, for `stats.counters` and the tools. */
export interface MeshTreeCounts {
    /** Meshes whose rays see a GPU-built tree now. */
    readonly onGpuTrees: number;
    /** Meshes whose rays see tinybvh's tree now (the fallback). */
    readonly onTinybvhTrees: number;
    /** Meshes with no tree yet, and one to come (rays miss them meanwhile). */
    readonly waitingForFirstTree: number;
    /** tinybvh builds still running. */
    readonly tinybvhBuilding: number;
    /** GPU trees built and usable, since the platform was made (drift rebuilds included). */
    readonly gpuTreesBuilt: number;
    /** GPU trees refused (the builder's checks, too deep, too big, a failed build), since the platform was made. Each such mesh falls back to tinybvh. */
    readonly gpuTreesRefused: number;
    /** Milliseconds from the latest GPU batch's submit to its stats on the CPU; 0 before any. */
    readonly lastGpuBuildMs: number;
}

/** Merged static instances (#53), for tools and tests: see `PlatformRayQueries.mergedStaticCounts`. */
export interface MergedStaticCounts {
    /** Merged groups, each one world-space tree. */
    readonly groups: number;
    /** Instances merged into a group (or waiting for its first tree), leaving ones included. */
    readonly instances: number;
    /** Meshes with no tree of their own: their only instance is merged. */
    readonly meshesMergedAway: number;
    /** Instances that left a group (moved, hidden, shown or destroyed), counted when the group's tree without them was placed. */
    readonly unmerged: number;
    /** Group trees placed after a group's first: versions without the instances that left. */
    readonly regroups: number;
}

/** GPU bytes the tracer holds, by buffer. */
export interface AccelerationMemory {
    readonly nodes: number;
    /** Of `nodes`, the bytes holding placed trees (the rest is free room). */
    readonly nodesInUse: number;
    readonly triangles: number;
    /** Of `triangles`, the bytes holding placed trees' triangle records. */
    readonly trianglesInUse: number;
    readonly topLevel: number;
    /** GPU-built trees in their batches' own buffers, until they are copied into `nodes` and `triangles` (a few frames at load). */
    readonly gpuBuildOutputs: number;
    /** Deforming meshes' refits: their topology, scratch and stats (the trees are in `nodes` and `triangles`). */
    readonly meshRefits: number;
    /** The five above. (`SceneTrees.memory.total` also counts batches still building and buffers retired this frame.) */
    readonly total: number;
}

/** Bindings of a batch kernel's own group (group 1): rays in, results out. */
const BATCH_GROUP = 1;

/** The gather's group for the scene module (group 0 is the gather's own). */
const SCENE_SOURCE_GROUP = 1;

/**
 * The GPU top level's instance reads (`GpuTopLevelInstanceSource`): the
 * scene copy's instance records through the scene module's functions, as
 * gi's own gather read them before step D. The gather compiles this after
 * its own declarations (`BvhGatherInstance`, `BvhGatherTransform`,
 * `BVH_GATHER_*`), with the scene module in group 1 before it.
 */
export const INSTANCE_SOURCE_WGSL = /* wgsl */ `
// Rays see an instance when it is live, visible, contributes to GI and has an
// invertible transform (giInstanceContributesToGI). Any other slot is not
// live, which gives it an empty box: the same record as hidden, since the
// gather writes nothing else for an instance it doesn't trace.
fn bvhGatherSourceInstance(slot: u32) -> BvhGatherInstance {
    if (!giInstanceContributesToGI(slot)) {
        return BvhGatherInstance(0u, slot, 0u, false);
    }
    // The scene copy's mirrored bit (a negative determinant) is the walk's: front faces stay on the authored side.
    let mirrored = (giSceneInstanceFlags(slot) & GI_SCENE_INSTANCE_MIRRORED) != 0u;
    let flags = BVH_GATHER_FLAG_TRACED | BVH_GATHER_MASK_ALL | select(0u, BVH_GATHER_FLAG_MIRRORED, mirrored);
    return BvhGatherInstance(giInstanceMesh(slot), slot, flags, true);
}

fn bvhGatherSourceTransform(slot: u32) -> BvhGatherTransform {
    // The scene stores object-to-world as three rows; transposing the matrix it
    // builds from them gives the rows back as columns.
    let rows = transpose(giInstanceTransform(slot));
    let translation = vec3f(rows[0].w, rows[1].w, rows[2].w);
    // The scene also stores the rows of inverse(L), the linear part's inverse,
    // computed in doubles on the CPU; they are the normal matrix's columns.
    let inverseRows = giInstanceNormalMatrix(slot);
    // p_object = inverse(L) * (p_world - t), so the inverse's translation is -inverse(L) * t.
    let worldToObject0 = vec4f(inverseRows[0], -dot(inverseRows[0], translation));
    let worldToObject1 = vec4f(inverseRows[1], -dot(inverseRows[1], translation));
    let worldToObject2 = vec4f(inverseRows[2], -dot(inverseRows[2], translation));
    return BvhGatherTransform(rows[0], rows[1], rows[2], bitcast<vec4u>(worldToObject0), bitcast<vec4u>(worldToObject1), bitcast<vec4u>(worldToObject2));
}
`;

/** The record flags of an instance the snapshot lists: it contributes (packGiInstances lists no other), its visibility, every ray's mask. */
const SNAPSHOT_CONTRIBUTES = (RECORD_FLAG.contributesToGi | (INSTANCE_MASK_ALL << INSTANCE_MASK_SHIFT)) >>> 0;

/** A pose handed to the trees, kept so it can be handed again when the scene copy's vertex buffer is replaced. */
interface GivenPose {
    readonly layout: MeshLayout;
    readonly vertexOffset: number;
    buffer: GPUBuffer;
}

export class PlatformRayQueries implements RayQueries {
    readonly kind = 'rays';
    readonly capabilities = { alphaCutouts: true, stochasticAlphaFeedback: true, shadowTransmission: true, perTriangleMaterials: true, backFaceHits: true } as const;
    readonly module: WgslModule;

    /** `gpu-refit` on a device with subgroups; `cpu` otherwise. Fixed for the backend's life. */
    readonly topLevelPath: TopLevelPath;

    /** Step E's levers this backend was made with (all off unless a tool asked). Fixed for the backend's life. */
    readonly traceLevers: Readonly<TraceLevers>;

    private readonly device: GPUDevice;
    private readonly scene: PlatformScene;
    private readonly label: string;
    private readonly warn: (message: string) => void;
    private readonly options: PlatformRayQueriesOptions;
    /** The tinybvh pool: one worker, or this thread with `buildIn: 'main'`, as gi's builder was. Ours, so `usesWorker` is known before `prepare`. */
    private readonly pool: BvhWorkerPool;
    /** Whether the device can refit deforming meshes' trees (subgroups); the scene copy keeps poses only then (`posesTraced`). */
    private readonly refitsPoses: boolean;

    /** The trees, made in `prepare` (`SceneTrees.create` is async; the platform never encodes before `prepare`). */
    private trees: SceneTrees | null = null;
    private creating: Promise<SceneTrees> | null = null;
    /** Scene uploads that came before the trees existed: handed on at the first update that has them. */
    private queuedUploads: SceneUpload[] = [];
    /** Mesh slots the trees hold. */
    private readonly meshSlots = new Set<number>();
    /** Mesh slots added as deforming, and the box the top level holds for each. */
    private readonly deformBoxes = new Map<number, Float32Array>();
    /** The latest pose handed to the trees, per deforming mesh. */
    private readonly poses = new Map<number, GivenPose>();
    /** The scene copy's vertex buffer at the end of the last update (valid until the scene's next encode). */
    private lastVertexBuffer: GPUBuffer | null = null;
    /** Frames since a mesh was handed to the trees or removed: the node and triangle buffers are trimmed once they settle (#21). */
    private readonly treeSettle = new SettleCounter();
    /** This update's staged meshes, which the GPU builder reads from the scene copy's staging buffers (#23). */
    private readonly stagedGeometry = new StagedTreeGeometry();

    /** The instance source's bind group layout (the scene module's entries) and its group, made again when the scene's buffers change. */
    private readonly sceneSourceLayout: GPUBindGroupLayout;
    private sceneSourceGroup: { readonly version: number; readonly group: GPUBindGroup } | null = null;
    private readonly instanceSource: GpuTopLevelInstanceSource;

    /** `gi/triangle-flags`: keeps triangle flag bit 0 ("consult the material") right (T4.2). */
    private readonly triangleFlags: TriangleFlagsKernels;
    /** Mesh slots whose triangle flags are rewritten at the next chance (an update's `onTrianglesWritten`, or after it). */
    private readonly flagRequests = new Set<number>();
    /** Merged static groups whose triangle flags are rewritten at the next chance (#53; `onTrianglesWritten` names them with `mesh: null`). */
    private readonly groupFlagRequests = new Set<number>();
    private flagRewrites = 0;
    /**
     * Per instance handle, what the flags last saw of it: its mesh slot and the
     * record words the walk's rules read (`walkKey`). A material change that
     * leaves these alone (a colour, an emissive, a uv transform) rewrites nothing.
     */
    private readonly walkKeys = new Map<number, string>();
    /** The walk's frame number for the stochastic hash (material-test-wgsl.ts), one more each `update`. */
    private readonly walkFrameUniform: GPUBuffer;
    private walkFrame = 0;


    private closestKernel: ComputeKernel | null = null;
    private anyKernel: ComputeKernel | null = null;
    /** A `prepare` has finished, so missing batch kernels mean nobody asked for them. */
    private preparedOnce = false;
    private disposed = false;

    constructor(device: GPUDevice, scene: PlatformScene, options: PlatformRayQueriesOptions = {}) {
        this.device = device;
        this.scene = scene;
        this.options = options;
        this.label = options.label ?? 'gi';
        this.warn = options.warn ?? ((message) => console.warn(message));
        this.topLevelPath = GpuTopLevel.isSupported(device) ? 'gpu-refit' : 'cpu';
        this.traceLevers = {
            quantizedNodes: options.traceLevers?.quantizedNodes === true,
            rayMasks: options.traceLevers?.rayMasks === true,
            mergedStatics: options.traceLevers?.mergedStatics === true,
        };
        const traceLevers = this.traceLevers;
        this.refitsPoses = GpuMeshRefit.isSupported(device);
        // One worker, kept for the platform's life, as gi's tinybvh builder was (levers are step E).
        this.pool = createBvhWorkerPool({ size: 1, worker: options.buildIn === 'main' ? 'never' : 'auto' });

        // The walk reads materials from the scene copy (T4.2), through the binding-free material test
        // module, and cutout alpha from the texture store through its sampling module: the same
        // object hit shading lists, so a kernel with both binds the store once.
        this.walkFrameUniform = device.createBuffer({
            label: `${this.label} trace walk frame`,
            size: MATERIAL_TEST_UNIFORM_BYTES,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const materialTest = createMaterialTestModule(scene.module, scene.textureStore.samplingModule(scene.module), this.walkFrameUniform);
        this.triangleFlags = new TriangleFlagsKernels(device, materialTest, this.label);

        this.sceneSourceLayout = device.createBindGroupLayout({
            label: `${this.label} top level instance source`,
            entries: scene.module.entries.map((entry, binding) => ({ ...entry, binding })),
        });
        this.instanceSource = {
            wgsl: `${scene.module.code({ group: SCENE_SOURCE_GROUP, firstBinding: 0 })}\n${INSTANCE_SOURCE_WGSL}`,
            bindGroupLayouts: [this.sceneSourceLayout],
            bindGroups: () => [this.sceneSourceBindGroup()],
            snapshot: () => this.instanceSnapshot(),
        };

        // `version` must move whenever the trees' does: they replace a buffer when it grows.
        const currentVersion = (): number => (this.trees ? this.trees.version + 1 : 0);
        this.module = {
            name: 'gi-trace',
            dependencies: [materialTest],
            // The walk's text follows the levers (the trees' node format with it, treeOptions).
            code: (slot: BindingSlot) => traceModuleWgsl(slot, traceLevers),
            entries: TRACE_MODULE_ENTRIES,
            resources: () => {
                // Kernels bind only after prepare, which makes the trees.
                if (!this.trees) throw new GINotReadyError('preparing');
                const buffers = this.trees.buffers;
                return [{ buffer: buffers.nodes }, { buffer: buffers.triangles }, { buffer: buffers.topLevel }];
            },
            get version() {
                return currentVersion();
            },
            storageBufferCount: TRACE_MODULE_ENTRIES.length,
        };
    }

    /**
     * True while a mesh waits for its tree (from the GPU, or the tinybvh
     * fallback) or a top-level shape is still being built. Rays meanwhile see
     * a mesh's previous shape, or miss it if it is new, and miss instances
     * created (or shown) since the current top-level shape. A deforming
     * mesh's drift rebuild doesn't count: the mesh traces on its refit tree.
     */
    get building(): boolean {
        if (!this.trees) return this.queuedUploads.some((upload) => upload.meshesUploaded.length > 0);
        return this.trees.building;
    }

    /** Which builders the meshes' trees come from now, and what the GPU builds gave. */
    get meshTreeCounts(): MeshTreeCounts {
        const counts = this.trees?.counts;
        if (!counts) return { onGpuTrees: 0, onTinybvhTrees: 0, waitingForFirstTree: 0, tinybvhBuilding: 0, gpuTreesBuilt: 0, gpuTreesRefused: 0, lastGpuBuildMs: 0 };
        return {
            onGpuTrees: counts.onGpuTrees,
            // gi never places trees of its own (`placeTree`), so `onAppTrees` stays 0.
            onTinybvhTrees: counts.onTinybvhTrees,
            waitingForFirstTree: counts.waitingForFirstTree,
            tinybvhBuilding: counts.tinybvhBuilding,
            gpuTreesBuilt: counts.gpuTreesBuilt,
            gpuTreesRefused: counts.gpuTreesRefused,
            lastGpuBuildMs: counts.lastGpuBuildMs,
        };
    }

    /** `meshTreeCounts` in plain words, for `stats.counters`. */
    get meshTreeCounters(): Readonly<Record<string, number>> {
        const counts = this.meshTreeCounts;
        return {
            'meshes on GPU trees': counts.onGpuTrees,
            'meshes on tinybvh trees': counts.onTinybvhTrees,
            'meshes waiting for a first tree': counts.waitingForFirstTree,
            'tinybvh builds running': counts.tinybvhBuilding,
            'GPU trees built': counts.gpuTreesBuilt,
            'GPU trees refused': counts.gpuTreesRefused,
            'last GPU build ms (submit to stats)': counts.lastGpuBuildMs,
            'GPU build geometry bytes read from staging': this.treeBuildGeometryBytes.fromStaging,
            'GPU build geometry bytes uploaded from arrays': this.treeBuildGeometryBytes.uploadedFromArrays,
        };
    }

    /** Geometry bytes the GPU tree builder read from the scene copy's staging buffers, and uploaded from CPU arrays, since the tracer was made (#23). */
    get treeBuildGeometryBytes(): TreeBuildGeometryBytes {
        return this.stagedGeometry.bytes;
    }

    /** Deforming meshes' refits and drift rebuilds, or null without subgroups. */
    get deformingTreeCounts(): { readonly refitting: number; readonly refits: number; readonly driftRebuilds: number } | null {
        if (!this.refitsPoses) return null;
        const counts = this.trees?.deformingCounts;
        return { refitting: counts?.refitting ?? 0, refits: counts?.refits ?? 0, driftRebuilds: counts?.driftRebuilds ?? 0 };
    }

    /** `deformingTreeCounts` in plain words, for `stats.counters`; null without subgroups. */
    get deformingTreeCounters(): Readonly<Record<string, number>> | null {
        const counts = this.deformingTreeCounts;
        if (!counts) return null;
        return {
            'deforming meshes refit': counts.refitting,
            'mesh refits': counts.refits,
            'deforming trees rebuilt after drift': counts.driftRebuilds,
        };
    }

    /**
     * Merged static instances (#53, the `mergedStatics` lever): the groups the
     * trees hold, the instances merged into them (leaving ones included), the
     * meshes whose only tree is a group's, and how many instances have left
     * a group and how many group trees were rebuilt without them. All 0 with
     * the lever off.
     */
    get mergedStaticCounts(): MergedStaticCounts {
        const trees = this.trees;
        if (!trees || !this.traceLevers.mergedStatics) return { groups: 0, instances: 0, meshesMergedAway: 0, unmerged: 0, regroups: 0 };
        const counts = trees.counts;
        let meshesMergedAway = 0;
        for (const slot of this.meshSlots) if (trees.meshStatus(slot).mergedInto !== null) meshesMergedAway++;
        return { groups: counts.mergedGroups, instances: counts.mergedInstances, meshesMergedAway, unmerged: counts.unmerged, regroups: counts.regroups };
    }

    /** Instances in the current top level (with the GPU top level, hidden ones in its shape too); for stats and tests. */
    get topLevelInstanceCount(): number {
        return this.trees?.topLevelInstanceCount ?? 0;
    }

    /** The GPU top level's counters in plain words, for `stats.counters`; null on the CPU path. */
    get topLevelCounters(): Readonly<Record<string, number>> | null {
        const counters = this.trees?.topLevelCounters;
        if (this.topLevelPath !== 'gpu-refit') return null;
        return {
            'refit passes': counters?.refits ?? 0,
            'shapes built': counters?.shapesBuilt ?? 0,
            'quality checks': counters?.qualityChecks ?? 0,
            'quality rebuilds': counters?.qualityRebuilds ?? 0,
            'last shape build ms (worker)': counters?.lastBuildMs ?? 0,
            'last snapshot ms (main thread)': counters?.lastSnapshotMs ?? 0,
            'refit reads that gave up (diagnostics)': counters?.refitGaveUp ?? 0,
            'refit repairs (diagnostics)': counters?.refitRepairs ?? 0,
        };
    }

    /**
     * The GPU top level's relative SAH cost as last measured (a quality check, or the
     * diagnostics' readback), for tools; 0 before any; null on the CPU path.
     */
    get topLevelRelativeCost(): number | null {
        if (this.topLevelPath !== 'gpu-refit') return null;
        return this.trees?.topLevelCounters?.latestRelativeCost ?? 0;
    }

    get memoryBytes(): number {
        return this.memory.total;
    }

    get memory(): AccelerationMemory {
        const memory = this.trees?.memory;
        if (!memory) return { nodes: 0, nodesInUse: 0, triangles: 0, trianglesInUse: 0, topLevel: 0, gpuBuildOutputs: 0, meshRefits: 0, total: 0 };
        const { nodes, nodesInUse, triangles, trianglesInUse, topLevel, gpuBuildOutputs, meshRefits } = memory;
        return { nodes, nodesInUse, triangles, trianglesInUse, topLevel, gpuBuildOutputs, meshRefits, total: nodes + triangles + topLevel + gpuBuildOutputs + meshRefits };
    }

    /** Times the node buffer gave back the room a doubling left, once the scene settled (askForNodeTrim, #21). */
    get nodeTrims(): number {
        return this.trees?.trimCount ?? 0;
    }

    /** Times the triangle buffer gave back the room a doubling left, once the scene settled (askForNodeTrim, #21). */
    get triangleTrims(): number {
        return this.trees?.triangleTrimCount ?? 0;
    }

    /** Whether builds run in a worker. */
    get usesWorker(): boolean {
        return this.pool.usesWorkers;
    }

    /** Whether meshes' trees are built on the GPU (a device with subgroups, `gpuFirst` not turned off, and the kernels compiled). */
    get gpuFirstTrees(): boolean {
        if (this.trees) return this.trees.gpuFirstTrees.enabled;
        // Before prepare: what the trees will start with (a builder that then fails to compile turns it off).
        const meshTrees = this.options.meshTrees ?? {};
        return meshTrees.gpuFirst !== false && (meshTrees.firstTreeBuilder !== undefined || GpuFirstTrees.isSupported(this.device));
    }

    /**
     * Resolves once every mesh has its tree (or none is coming), the tinybvh
     * fallback's included, and no top-level shape is building. They still
     * reach the GPU only at the next `update` (the platform's next `encode`).
     */
    async whenBuilt(): Promise<void> {
        // Before the first update with trees, nothing was asked for: as with an empty scene.
        await this.trees?.whenBuilt();
    }

    /** Meshes whose triangle flags `gi/triangle-flags` has rewritten, since the platform was made (a mesh rewritten twice counts twice). */
    get triangleFlagRewrites(): number {
        return this.flagRewrites;
    }

    /**
     * Makes the trees (the GPU builder's kernels first, the top level's, the
     * deforming refit's), compiles `gi/triangle-flags`, and the batch kernels
     * when `batches` is true (a technique asked for `encodeBatch`, or a tool
     * that calls it itself). Called by the platform's `prepare`, maybe more
     * than once. Everything is asked for at once, so no kernel waits for
     * another to finish compiling. If the GPU builder fails to compile, meshes
     * wait for tinybvh instead (the fallback always stays, DECISIONS
     * 2026-11-05): GI starts later, but it starts.
     */
    async prepare(kernels: KernelBuilder, options: { readonly batches: boolean }): Promise<void> {
        await Promise.all([this.createTrees(), this.triangleFlags.prepare(kernels), options.batches ? this.prepareBatches(kernels) : undefined]);
        this.preparedOnce = true;
    }

    private createTrees(): Promise<SceneTrees> {
        this.creating ??= SceneTrees.create(this.device, this.treeOptions()).then(
            (trees) => {
                if (this.disposed) trees.dispose();
                else this.trees = trees;
                return trees;
            },
            (error: unknown) => {
                // A later prepare tries again.
                this.creating = null;
                throw error;
            },
        );
        return this.creating;
    }

    /**
     * gi's choices (DECISIONS 2026-11-30): what gi did before step D, option
     * by option. Step E's levers (DECISIONS 2026-12-01): the node format
     * follows `traceLevers.quantizedNodes`, and merging static instances
     * `traceLevers.mergedStatics` (#53, possible since `@pmndrs/bvh` 0.1.3
     * merges through an instance source); the build-peak cap and a bigger
     * pool were not measured.
     */
    private treeOptions(): SceneTreesOptions {
        const meshTrees = this.options.meshTrees ?? {};
        const firstTreeBuilder = this.firstTreeBuilder();
        return {
            label: this.label,
            warn: this.warn,
            diagnostics: this.options.diagnostics ?? false,
            // The walk (wgsl.ts, TRACE_WALK_OPTIONS) reads 64-byte f32 nodes and 48-byte triangle records;
            // with the quantizedNodes lever (step E), 32-byte quantized nodes, compiled into the walk too.
            nodeFormat: this.traceLevers.quantizedNodes ? 'quantized' : 'f32',
            // Must agree with the H-PLOC builder made in firstTreeBuilder (also 'records').
            triangleLeaves: 'records',
            // The GPU's tree is final; tinybvh builds only what the GPU can't (DECISIONS 2026-11-28).
            refine: false,
            // Off by default: every instance is its own record. With the lever, the instances the
            // snapshot marks static merge (single-use meshes only, the package's rule).
            mergeStaticInstances: this.traceLevers.mergedStatics,
            // A merged-away mesh keeps the scene copy's arrays by reference until its instance
            // leaves: they are the upload's own copies, handed over once and never reused
            // (transferGeometry below), so the package's copy of them would only cost memory.
            copyMergedGeometry: false,
            // One GPU batch per update, as gi built it; the cap is a step E lever.
            gpuMaxBatchBytes: Infinity,
            gpuTreeOutputs: 'copy',
            // The top level reads the scene copy's own table.
            instanceSource: this.instanceSource,
            topLevel: 'auto',
            gpuFirstTrees: meshTrees.gpuFirst !== false,
            ...(firstTreeBuilder ? { firstTreeBuilder } : {}),
            // The trace stack's bound, for every tree; gi's own lower `gpuMaxDepth` is the builder's (gpuTreesNoDeeperThan).
            gpuMaxDepth: GPU_TREE_MAX_DEPTH,
            workers: this.pool,
            // The scene's geometry copies are handed over once (UploadedMesh.geometry): they move into the worker.
            transferGeometry: true,
            // A refit's boxes per deforming mesh, and parents in every tree, as gi had them (memory levers, step E).
            refitBoxes: 'per-mesh',
            parents: 'always',
            onTrianglesWritten: (event) => this.trianglesWritten(event),
        };
    }

    /**
     * The GPU builder the trees get: H-PLOC's where the device has subgroups
     * (as the trees would make it themselves), or the tests' stand-in, or
     * none. It reads staged meshes from the scene copy's staging buffers
     * (staged-tree-geometry.ts). With the tools' `gpuMaxDepth`, GPU trees
     * deeper than it are refused, so their meshes fall back to tinybvh:
     * `SceneTrees`' own `gpuMaxDepth` refuses tinybvh's trees too, so it keeps
     * the trace stack's bound and the lower one is applied to the GPU's trees here.
     */
    private firstTreeBuilder(): FirstTreeBuilder | undefined {
        const meshTrees = this.options.meshTrees ?? {};
        if (meshTrees.gpuFirst === false) return undefined;
        // `triangleLeaves` must agree with treeOptions' (both 'records'): the trees no longer make this builder themselves.
        const builder = meshTrees.firstTreeBuilder ?? (GpuFirstTrees.isSupported(this.device) ? new GpuFirstTrees(this.device, { label: this.label, triangleLeaves: 'records' }) : undefined);
        if (!builder) return undefined;
        return this.stagedGeometry.wrap(meshTrees.gpuMaxDepth === undefined ? builder : gpuTreesNoDeeperThan(builder, meshTrees.gpuMaxDepth));
    }

    /** Whether `encodeBatch` can run: its kernels were compiled by a `prepare` that asked for them. */
    get batchesReady(): boolean {
        return this.closestKernel !== null && this.anyKernel !== null;
    }

    private async prepareBatches(kernels: KernelBuilder): Promise<void> {
        if (this.batchesReady) return;
        const batchGroup: GPUBindGroupLayoutDescriptor = {
            label: `${this.label} trace batch`,
            entries: [
                { binding: 0, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'storage' } },
            ],
        };
        const kernelFor = (mode: 'closest' | 'any') =>
            kernels.computeKernel({
                label: `trace batch ${mode}`,
                modules: [this.module],
                code: batchEntryWgsl(mode, BATCH_GROUP),
                entryPoint: 'giBatch',
                ownGroups: [batchGroup],
            });
        [this.closestKernel, this.anyKernel] = await Promise.all([kernelFor('closest'), kernelFor('any')]);
    }

    /**
     * Brings the tracer's buffers up to date with this frame's scene upload.
     * Called by the platform right after the scene copy's own `encode`, in the
     * same encoder, before any technique runs. `timer` times the top-level
     * refit pass (`platform/top-level refit`) and the deforming meshes' refit
     * pass (`platform/mesh refit`), each only in a frame that records it.
     *
     * A buffer over a device limit throws a `GILimitError` naming the limit. A mesh the
     * trees refuse (takeMeshes) is thrown after the update has recorded everything else.
     */
    update(encoder: GPUCommandEncoder, upload: SceneUpload, timer?: RayQueriesTimer): void {
        this.checkLive();
        // Offers last one update. An update that threw before its `finally` (below) leaves its offers
        // behind, and their staging buffers were destroyed at this frame's scene encode: drop them first.
        this.stagedGeometry.clear();
        // A new frame number for the stochastic hash: rays that repeat exactly get new answers each frame.
        this.walkFrame = (this.walkFrame + 1) >>> 0;
        this.device.queue.writeBuffer(this.walkFrameUniform, 0, new Uint32Array([this.walkFrame, 0, 0, 0]));
        // Material changes can flip a mesh's slots between "consult" and not.
        this.requestTriangleFlagsForChanges(upload.changes);

        const trees = this.trees;
        if (!trees) {
            this.queuedUploads.push(upload);
            return;
        }
        // This upload's staged meshes only: a queued upload's staging buffers may be gone (destroyed at the scene's next encode).
        for (const mesh of upload.meshesUploaded) if (mesh.staged) this.stagedGeometry.offer(mesh.geometry, mesh.staged, mesh.layout);
        let instancesChanged = upload.instancesChanged;
        let instanceSetChanged = upload.instanceSetChanged;
        let meshesChanged = upload.meshesUploaded.length > 0 || upload.meshesRemoved.length > 0;
        // Slots that lost their static mark in any upload handed over now: merged ones leave their
        // groups. A slot named in two uploads is named once.
        const staticChanged = new Set<number>(upload.staticChanged);
        // Every upload is handed over in full, queued ones first: a mesh the trees refuse is reported after
        // the update (below), and never stops the meshes behind it.
        const refused: unknown[] = [];
        for (const queued of this.queuedUploads.splice(0)) {
            this.takeMeshes(trees, queued, refused);
            instancesChanged ||= queued.instancesChanged;
            instanceSetChanged ||= queued.instanceSetChanged;
            for (const slot of queued.staticChanged) staticChanged.add(slot);
            meshesChanged ||= queued.meshesUploaded.length > 0 || queued.meshesRemoved.length > 0;
        }
        this.takeMeshes(trees, upload, refused);
        this.treeSettle.frame(meshesChanged);
        this.askForNodeTrim(trees, upload.reallocated);

        // Writes for the two passes, reserved in the order the update records them (stats.passes lists
        // passes in reservation order, and examples/shared/pass-timing.ts shows them in that order);
        // given back below for a pass the update didn't record.
        const meshRefitWrites = timer?.computePass(MESH_REFIT_PASS);
        const topLevelWrites = timer?.computePass(TOP_LEVEL_REFIT_PASS);
        let recorded: SceneTreesUpdateResult = { topLevelPass: false, meshRefitPass: false };
        try {
            recorded = trees.update(encoder, {
                instancesChanged,
                instanceSetChanged,
                // Only a scene that merges has groups to leave; without the lever the marks mean nothing.
                ...(this.traceLevers.mergedStatics && staticChanged.size > 0 ? { staticChanged: [...staticChanged] } : {}),
                ...(topLevelWrites ? { topLevelTimestampWrites: topLevelWrites } : {}),
                ...(meshRefitWrites ? { meshRefitTimestampWrites: meshRefitWrites } : {}),
            });
        } catch (error) {
            // A mesh the trees refused above is the first thing that went wrong this frame.
            throw limitError(refused[0] ?? error, this.device);
        } finally {
            // The later reservation first, so both come off the end of the frame's passes when neither ran.
            // An update that throws has recorded the rest of its frame first (the package's rule), but
            // says nothing of which passes: both are given back, so a frame that fails never reports a
            // pass that didn't run (one that did goes untimed).
            if (topLevelWrites && !recorded.topLevelPass) timer?.dropPass(topLevelWrites);
            if (meshRefitWrites && !recorded.meshRefitPass) timer?.dropPass(meshRefitWrites);
            this.lastVertexBuffer = this.scene.vertexStorage;
            // The builds that read them started (and were submitted) in this update.
            this.stagedGeometry.clear();
        }
        // Flags asked for by material changes alone (no tree placed this update): after every write, before anything traces.
        this.encodeTriangleFlags(encoder, trees.buffers.triangles);
        if (refused.length > 0) throw limitError(refused[0], this.device);
    }

    /**
     * Once the scene has settled with nothing building, asks the trees to
     * give back the node and triangle buffers' spare room, each when its
     * trees fill less than the share buffer-trim.ts sets. `SceneTrees.trim`
     * and `SceneTrees.trimTriangles` pack the trees into buffers of their
     * exact size in this frame's update (trees move; the trees' version
     * changes, so kernels make their bind groups again). The triangle records
     * keep their flags through the move, so `gi/triangle-flags` has nothing
     * to rewrite (#21).
     *
     * One new buffer a frame (buffer-trim.ts, "One trim a frame"): a frame
     * whose scene upload made a new buffer (`sceneReallocated`, the vertex
     * buffer's own trim lands on the same settled frame) asks for nothing,
     * and the triangle buffer waits while the node buffer still has room to
     * give back. So the three trims land on three frames in a row, and no
     * frame pays for more than one buffer's allocation.
     */
    private askForNodeTrim(trees: SceneTrees, sceneReallocated: boolean): void {
        if (!this.treeSettle.settled || trees.building || sceneReallocated) return;
        const { nodes, nodesInUse, triangles, trianglesInUse } = trees.memory;
        if (trimmedCapacity(nodes, nodesInUse, 0) !== null) {
            trees.trim();
            return;
        }
        if (trimmedCapacity(triangles, trianglesInUse, 0) !== null) trees.trimTriangles();
    }

    /**
     * Traces `count` rays from `rays` (packed `GiRay`, 32 bytes each) into
     * `hits`: `GiHitRecord`s (24 bytes) for `closest`, or one u32 per ray
     * (1 = blocked) for `any`. `timestampWrites` is for benchmarks.
     */
    encodeBatch(
        encoder: GPUCommandEncoder,
        batch: { readonly mode: 'closest' | 'any'; readonly rays: GPUBuffer; readonly hits: GPUBuffer; readonly count: number },
        timestampWrites?: GPUComputePassTimestampWrites,
    ): void {
        this.checkLive();
        const kernel = batch.mode === 'closest' ? this.closestKernel : this.anyKernel;
        // Never compiled here on first use: that would be a compile while the platform is
        // ready, which `stats.recompiles` exists to catch (docs/internal/design/m3-moving.md §1).
        if (!kernel) {
            if (!this.preparedOnce) throw new GINotReadyError('preparing');
            throw new Error(
                '@pmndrs/gi: rays.encodeBatch needs its kernels compiled in prepare: give the technique that calls it `requirements.rayBatches: true` (tools: the platform option `rayBatches`), then prepare',
            );
        }
        if (batch.count <= 0) return;
        const resultBytes = batch.mode === 'closest' ? HIT_RECORD_BYTES : 4;
        if (batch.rays.size < batch.count * RAY_BYTES) throw new RangeError(`the ray buffer holds fewer than ${batch.count} rays`);
        if (batch.hits.size < batch.count * resultBytes) throw new RangeError(`the hit buffer holds fewer than ${batch.count} results`);

        // The kernel takes the ray count from the size of the bound range, so no uniform is needed.
        const group = this.device.createBindGroup({
            label: `${this.label} trace batch ${batch.mode}`,
            layout: kernel.ownLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: batch.rays, offset: 0, size: batch.count * RAY_BYTES } },
                { binding: 1, resource: { buffer: batch.hits, offset: 0, size: batch.count * resultBytes } },
            ],
        });
        // Dispatches are 2D so a very large batch stays under the per-dimension workgroup limit.
        const workgroups = Math.ceil(batch.count / BATCH_WORKGROUP_SIZE);
        const x = Math.min(workgroups, this.device.limits.maxComputeWorkgroupsPerDimension);
        const y = Math.ceil(workgroups / x);
        const pass = encoder.beginComputePass({ label: `${this.label} trace batch ${batch.mode}`, timestampWrites });
        kernel.bind(pass);
        pass.setBindGroup(BATCH_GROUP, group);
        pass.dispatchWorkgroups(x, y);
        pass.end();
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.trees?.dispose();
        this.trees = null;
        // The settled promise holds the trees too: a host that keeps its disposed platform
        // object (a field it never clears) would otherwise keep every tree's arrays (#252).
        // A build still in flight disposes its trees when they arrive (createTrees).
        this.creating = null;
        this.pool.dispose();
        this.triangleFlags.dispose();
        this.walkFrameUniform.destroy();
        this.queuedUploads = [];
    }

    // -----------------------------------------------------------------------
    // Meshes
    // -----------------------------------------------------------------------

    /**
     * Hands one upload's meshes to the trees: removals first (a slot may be
     * removed and reused by a new mesh in the same frame), then new and
     * reshaped meshes, then poses. The trees start the builds in this frame's
     * `update`.
     */
    private takeMeshes(trees: SceneTrees, upload: SceneUpload, refused: unknown[]): void {
        // The scene copy checks each mesh before it uploads it (at least one triangle, finite bounds, a
        // valid deform box), so the trees should refuse nothing here; a mesh slot past what the top
        // level's mesh table can bind could still be. Each call stands alone: one that throws is
        // collected and leaves that mesh as it was (no tree for a new one, the old tree for a reshaped
        // one, its last pose), and the rest of the upload goes on.
        const attempt = (call: () => void): boolean => {
            try {
                call();
                return true;
            } catch (error) {
                refused.push(error);
                return false;
            }
        };
        for (const slot of upload.meshesRemoved) {
            if (!this.meshSlots.has(slot) || !attempt(() => trees.removeMesh(slot))) continue;
            this.meshSlots.delete(slot);
            this.deformBoxes.delete(slot);
            this.poses.delete(slot);
        }
        for (const mesh of upload.meshesUploaded) {
            // The upload's own object: the GPU builder finds a staged mesh's buffers by it (StagedTreeGeometry.offer).
            const geometry = mesh.geometry;
            // Without the GPU refit the scene copy keeps the rest pose (posesTraced), so the mesh is traced as a plain one.
            const deforming = mesh.layout.deforming && this.refitsPoses;
            const meshOptions = { deforming: deforming ? { bounds: mesh.layout.bounds } : false };
            const known = this.meshSlots.has(mesh.slot);
            // Rays see the old tree until the new geometry's is placed; the old geometry's poses don't apply to it.
            const taken = known ? attempt(() => trees.replaceMesh(mesh.slot, geometry, meshOptions)) : attempt(() => trees.addMesh(geometry, { ...meshOptions, handle: mesh.slot }));
            if (!taken) continue;
            this.meshSlots.add(mesh.slot);
            this.poses.delete(mesh.slot);
            if (deforming) this.deformBoxes.set(mesh.slot, Float32Array.from(mesh.layout.bounds));
            else this.deformBoxes.delete(mesh.slot);
        }
        this.takePoses(trees, upload, attempt);
    }

    /**
     * Hands each pose to the trees as the scene copy's vertex buffer at the
     * mesh's offsets. The trees keep that buffer, and the scene copy replaces
     * it when it grows (destroying the old one at its next encode), so every
     * pose given before is handed again with the buffer that holds it now.
     *
     * In a frame whose upload replaced the vertex buffer, poses go out with
     * the old buffer: it holds this frame's poses too (the scene writes poses
     * before it grows), and lives until the next encode, while the new one
     * is empty until the host submits this frame's growth copies. A drift
     * rebuild that starts in this update reads its positions in a submit of
     * its own, ahead of the host's (DECISIONS 2026-11-30).
     */
    private takePoses(trees: SceneTrees, upload: SceneUpload, attempt: (call: () => void) => boolean): void {
        if (!this.refitsPoses) return;
        const buffer = upload.reallocated && this.lastVertexBuffer ? this.lastVertexBuffer : this.scene.vertexStorage;
        for (const posed of upload.meshesPosed) {
            const box = this.deformBoxes.get(posed.slot);
            if (!box || !this.meshSlots.has(posed.slot)) continue;
            if (!attempt(() => trees.setPose(posed.slot, sceneCopyVertices(buffer, posed.layout, posed.vertexOffset)))) continue;
            this.poses.set(posed.slot, { layout: posed.layout, vertexOffset: posed.vertexOffset, buffer });
            // A CPU pose that left the mesh's deformBounds grows its box (it only grows): rays find the whole pose.
            if (!sameBox(box, posed.layout.bounds) && attempt(() => trees.setDeformBounds(posed.slot, posed.layout.bounds))) {
                this.deformBoxes.set(posed.slot, Float32Array.from(posed.layout.bounds));
            }
        }
        for (const [slot, pose] of this.poses) {
            if (pose.buffer === buffer) continue;
            // The same positions in the buffer that holds them now (the refit runs again, with nothing moved).
            if (attempt(() => trees.setPose(slot, sceneCopyVertices(buffer, pose.layout, pose.vertexOffset)))) pose.buffer = buffer;
        }
    }

    // -----------------------------------------------------------------------
    // Instances: the scene copy as the top level's instance source
    // -----------------------------------------------------------------------

    /** The scene module's resources as the gather's group 1, made again when the scene replaced a buffer. */
    private sceneSourceBindGroup(): GPUBindGroup {
        const version = this.scene.module.version;
        if (this.sceneSourceGroup?.version !== version) {
            const group = this.device.createBindGroup({
                label: `${this.label} top level instance source`,
                layout: this.sceneSourceLayout,
                entries: this.scene.module.resources().map((resource, binding) => ({ binding, resource })),
            });
            this.sceneSourceGroup = { version, group };
        }
        return this.sceneSourceGroup.group;
    }

    /**
     * Every instance that contributes to GI, hidden ones included (their boxes
     * are empty while hidden, so hiding and showing need no new shape), for a
     * top-level shape build or quality check, never per frame. Mirrored
     * transforms are worked out from the transform by the trees.
     */
    private instanceSnapshot(): GpuTopLevelInstanceSnapshot {
        const packed = this.scene.packGiInstances();
        const flags = new Uint32Array(packed.slots.length);
        for (let index = 0; index < flags.length; index++) flags[index] = (SNAPSHOT_CONTRIBUTES | (packed.visible[index] ? RECORD_FLAG.visible : 0)) >>> 0;
        // A hit's instance is the scene copy's slot (a merged triangle's word 11 holds it too).
        const snapshot = { slots: packed.slots, meshSlots: packed.meshSlots, objectToWorld: packed.objectToWorld, flags, instanceIndices: packed.slots };
        // The static marks matter only to a scene that merges (#53).
        return this.traceLevers.mergedStatics ? { ...snapshot, static: packed.static } : snapshot;
    }

    // -----------------------------------------------------------------------
    // Triangle flags (T4.2)
    // -----------------------------------------------------------------------

    /**
     * Asks for the flags of the meshes whose instances' materials may have
     * changed in a way the walk sees this frame: a material edited or an
     * instance given other materials (`material` regions, also when a
     * texture's layer lands), and an instance created, shown or given another
     * mesh (`geometry` regions that are not moves; the masks count hidden
     * instances, but one created hidden made no region then). For each such
     * instance, its mesh is rewritten only when the words the rules read
     * changed since the flags last saw it (`walkKey`), so an edit of a colour
     * or an emissive rewrites nothing (T4.2's review). Moves change no
     * material, so they never ask. Destroying or hiding an instance can only
     * leave a flag that is no longer needed, which costs an extra lookup until
     * the mesh's next rewrite. Regions merged in a busy frame name no
     * instance: then every mesh is rewritten.
     */
    private requestTriangleFlagsForChanges(changes: SceneChanges): void {
        for (const region of changes.regions) {
            const mayFlipSlots = region.reason === 'material' || (region.reason === 'geometry' && region.moved === undefined);
            if (!mayFlipSlots) continue;
            if (region.source === undefined) {
                for (const slot of this.meshSlots) this.flagRequests.add(slot);
                this.walkKeys.clear();
                return;
            }
            const handle = region.source as number;
            const state = this.scene.instanceMaterialRecords(region.source as InstanceHandle);
            if (!state) {
                // Destroyed: nothing to ask (see above); forget it.
                this.walkKeys.delete(handle);
                continue;
            }
            const key = walkKey(state.meshSlot, state.records);
            if (this.walkKeys.get(handle) === key) continue;
            this.walkKeys.set(handle, key);
            this.flagRequests.add(state.meshSlot);
        }
    }

    /**
     * `onTrianglesWritten`: an update wrote these meshes' (and merged static
     * groups', `mesh: null`) triangle records (placed trees), with the flags
     * the builders leave (bit 0 clear). Their flags come from the scene
     * copy's materials, written in the update's own encoder after every write
     * of the update and before anything traces, together with the meshes
     * material changes asked for.
     */
    private trianglesWritten(event: SceneTrianglesWrittenEvent): void {
        for (const range of event.written) {
            if (range.mesh !== null) this.flagRequests.add(range.mesh);
            else if (range.group !== null) this.groupFlagRequests.add(range.group);
        }
        this.encodeTriangleFlags(event.encoder, event.triangles);
    }

    /**
     * Records `gi/triangle-flags` over the asked-for meshes that have a placed
     * tree, and the asked-for merged groups. A mesh merged away into a group
     * has its triangles in the group's tree, so asking for the mesh (a
     * material change of its instance) rewrites its group.
     */
    private encodeTriangleFlags(encoder: GPUCommandEncoder, triangles: GPUBuffer): void {
        const trees = this.trees;
        // Before prepare the kernels don't exist and the requests wait (the platform never encodes before prepare).
        if (!trees || (this.flagRequests.size === 0 && this.groupFlagRequests.size === 0) || !this.triangleFlags.ready) return;
        const ranges: MeshTriangleRange[] = [];
        for (const slot of this.flagRequests) {
            if (!this.meshSlots.has(slot)) continue;
            const status = trees.meshStatus(slot);
            // A mesh with no tree yet is skipped: its placement asks again.
            if (status.placement) ranges.push({ meshSlot: slot, triangleOffset: status.placement.triangleOffset, triangleCount: status.placement.triangleCount });
            if (status.mergedInto !== null) this.groupFlagRequests.add(status.mergedInto);
        }
        this.flagRequests.clear();
        let meshSlotBound = 0;
        if (this.groupFlagRequests.size > 0) {
            // Group numbers are never reused; a group combined into another, or gone, is skipped.
            const groups = new Set(trees.mergedGroups);
            for (const group of this.groupFlagRequests) {
                const placement = groups.has(group) ? trees.groupStatus(group).placement : null;
                // A group with no tree yet is skipped: its placement asks again.
                if (placement) ranges.push({ meshSlot: MERGED_GROUP_RANGE, triangleOffset: placement.triangleOffset, triangleCount: placement.triangleCount });
            }
            this.groupFlagRequests.clear();
            // Masks for every mesh a group's source instances can name.
            for (const slot of this.meshSlots) meshSlotBound = Math.max(meshSlotBound, slot + 1);
        }
        if (ranges.length === 0) return;
        this.triangleFlags.encode(encoder, triangles, ranges, this.scene.counts.instances, meshSlotBound);
        this.flagRewrites += ranges.length;
    }

    private checkLive(): void {
        if (this.disposed) throw new Error('@pmndrs/gi: the ray queries were disposed');
    }
}

/**
 * What the walk's rules read of an instance, as a string to compare: its mesh
 * slot, and per material slot the record words `giMaterialNeedsLookup` and
 * `giMaterialPasses` decide on (the blocks-light and double-sided flags, the
 * cutoff, the opacity, the alpha mode, and whether there is an albedo
 * texture). Coarser than "the mask changed" (a new opacity of a stochastic
 * material asks again), never finer: whatever can flip a slot changes it.
 */
function walkKey(meshSlot: number, records: readonly Uint32Array[]): string {
    const parts: number[] = [meshSlot];
    for (const record of records) {
        parts.push(
            record[MATERIAL_WORD.flags] & (MATERIAL_FLAG.blocksLight | MATERIAL_FLAG.doubleSided),
            record[MATERIAL_WORD.alphaCutoff],
            record[MATERIAL_WORD.opacity],
            record[MATERIAL_WORD.alphaMode],
            record[MATERIAL_WORD.albedoTexture] === NONE ? 0 : 1,
        );
    }
    return parts.join(',');
}

/**
 * `builder`, with every tree deeper than `maxDepth` turned into a refusal (its
 * batch's buffers let go of at once, as the trees do for a tree they refuse),
 * so its mesh falls back to tinybvh. For the tools' `gpuMaxDepth`
 * (`MeshTreeOptions`), which refuses GPU trees only.
 */
function gpuTreesNoDeeperThan(builder: FirstTreeBuilder, maxDepth: number): FirstTreeBuilder {
    return {
        prepare: () => builder.prepare(),
        build: (requests, options) => {
            const builds = builder.build(requests, options);
            const batches = builds.batches.map((batch) =>
                batch.then((result): GpuTreeBatchResult => {
                    const built = result.built.filter((tree) => tree.tree.maxDepth <= maxDepth);
                    const tooDeep = result.built.filter((tree) => tree.tree.maxDepth > maxDepth);
                    for (const tree of tooDeep) tree.outputs.release();
                    const refused = tooDeep.map(({ slot, generation, tree }) => ({ slot, generation, reason: `the GPU tree is ${tree.maxDepth} levels deep, more than gpuMaxDepth (${maxDepth})` }));
                    return { ...result, built, refused: [...result.refused, ...refused] };
                }),
            );
            return {
                notBuilt: builds.notBuilt,
                batches,
                // Read again as the batches finish.
                get buildingBytes() {
                    return builds.buildingBytes;
                },
                ...(builds.readsGeometryLater ? { readsGeometryLater: builds.readsGeometryLater } : {}),
            };
        },
    };
}

function sameBox(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
    for (let index = 0; index < 6; index++) if (a[index] !== b[index]) return false;
    return true;
}

/**
 * A mesh's positions and indices in the scene copy's vertex buffer, as the
 * refit and the GPU builders take them: positions 3 floats a vertex at
 * `vertexOffset + offsets.positions` words; indices 16-bit two to a word
 * (counted in indices, so twice the word offset) or 32-bit.
 */
function sceneCopyVertices(vertices: GPUBuffer, layout: MeshLayout, vertexOffset: number): MeshRefitVertices {
    const indexWord = vertexOffset + layout.offsets.indices;
    return {
        positionBuffer: vertices,
        vertexCount: layout.vertexCount,
        positionStrideFloats: 3,
        positionOffsetFloats: vertexOffset + layout.offsets.positions,
        indexBuffer: vertices,
        indexFormat: layout.indices16 ? 'uint16' : 'uint32',
        indexOffset: layout.indices16 ? indexWord * 2 : indexWord,
    };
}

/**
 * gi's contract for a buffer over a device limit is a `GILimitError` naming
 * the limit (volume start turns it into three's fix). `@pmndrs/bvh` throws
 * `RangeError`s that say the same: the node or triangle buffer or the GPU
 * top level ("needs <limit> >= <bytes> bytes, the device allows <bytes>"),
 * or the CPU top level ("needs <bytes> bytes in one binding, ..."; the
 * limit is the smaller of the two that bind it). Anything else passes as it is.
 */
function limitError(error: unknown, device: GPUDevice): unknown {
    if (!(error instanceof RangeError)) return error;
    const named = /needs (maxStorageBufferBindingSize|maxBufferSize) >= (\d+)(?: bytes)?, the device allows (\d+)/.exec(error.message);
    if (named) return new GILimitError(named[1] as 'maxStorageBufferBindingSize' | 'maxBufferSize', Number(named[2]), Number(named[3]));
    const oneBinding = /needs (\d+) bytes in one binding, the device allows (\d+)/.exec(error.message);
    if (oneBinding) {
        const limits = device.limits;
        const limit = limits.maxStorageBufferBindingSize <= limits.maxBufferSize ? 'maxStorageBufferBindingSize' : 'maxBufferSize';
        return new GILimitError(limit, Number(oneBinding[1]), Number(oneBinding[2]));
    }
    return error;
}
