/**
 * Mesh trees from the GPU, with tinybvh as the declared fallback (T2.12,
 * T3.2, #26): which tree a mesh gets, when, and that rays hit the same
 * triangles whichever builder made it. Node has no GPU, so a stand-in builder
 * makes the "GPU" trees: tinybvh trees with one triangle per leaf (a
 * different shape from the worker's, as H-PLOC's is), written into fake
 * buffers in the tracer's layout. The GPU's own builds are checked on real
 * GPUs (tools/gpu/pages/trace-oracle).
 */

import { SceneTrees, GpuTreeOutputs, isGpuMeshBuffers, type FirstTreeBuilder, type GpuMeshBuffers, type GpuTopLevelInstanceSource, type GpuMeshTreeRange, type GpuTreeBatchResult, type GpuTreeBuilds, type GpuTreeRequest } from '@pmndrs/bvh';
import { createBvhWorkerPool } from '@pmndrs/bvh/worker';
import { describe, expect, it } from 'vitest';
import { PlatformKernelBuilder } from '../kernel-builder.ts';
import { BUFFER_TRIM } from '../scene/buffer-trim.ts';
import type { MeshLayout } from '../scene/mesh-packing.ts';
import { PACK_MESH_ENTRY_POINT } from '../scene/pack-mesh-wgsl.ts';
import { PlatformScene } from '../scene/platform-scene.ts';
import { createFakeGpu, type FakeBinding, type FakeBuffer, type FakeGpu } from '../scene/testing/fake-gpu.ts';
import { runPackMeshDispatch } from '../scene/testing/pack-mesh-cpu.ts';
import { createCpuTracer } from './cpu-traversal.ts';
import { TOP_HEADER_WORD } from './layout.ts';
import { buildMeshBvhAsync } from './mesh-bvh-build.ts';
import type { MeshGeometry } from './mesh-bvh.ts';
import { PlatformRayQueries, type MeshTreeOptions, type RayQueriesTimer } from './ray-queries.ts';
import { StagedTreeGeometry } from './staged-tree-geometry.ts';
import type { TraceSceneData } from './scene-assembly.ts';
import type { TopLevelBvh } from './top-level.ts';
import { traceModuleWgsl, type TraceLevers } from './wgsl.ts';

function wordsOf(binding: FakeBinding): Uint32Array {
    return new Uint32Array(binding.buffer.bytes.buffer, binding.offset, binding.size / 4);
}

/**
 * The fake GPU plus what the tracer needs: features (none, so the top level is the CPU fallback) and layouts.
 * It runs the scene copy's packing kernel on the CPU, for scenes that pack on the GPU (`gpuPacking`).
 */
function createGpu(): FakeGpu {
    const fake = createFakeGpu(
        {},
        {
            kernels: {
                [PACK_MESH_ENTRY_POINT]: (bindings, workgroupsX, workgroupsY) => {
                    runPackMeshDispatch(wordsOf(bindings.get(0)!), wordsOf(bindings.get(1)!), wordsOf(bindings.get(2)!), workgroupsX, workgroupsY);
                },
            },
        },
    );
    Object.assign(fake.device as unknown as Record<string, unknown>, {
        features: new Set<string>(),
        createBindGroupLayout: (descriptor: GPUBindGroupLayoutDescriptor) => ({ descriptor }),
        createPipelineLayout: (descriptor: GPUPipelineLayoutDescriptor) => ({ descriptor }),
    });
    return fake;
}

/**
 * A GPU tree builder that answers when the test says so. Each `build` call
 * is one batch; `finishBatch` resolves the oldest, building its trees then
 * (one triangle per leaf, so their shape differs from tinybvh's in the worker).
 */
class StandInGpuBuilder implements FirstTreeBuilder {
    readonly requests: GpuTreeRequest[][] = [];
    private readonly pending: {
        members: { slot: number; generation: number; positions: Float32Array; indices: Uint32Array }[];
        fail: boolean;
        resolve: (result: GpuTreeBatchResult) => void;
    }[] = [];
    private readonly device: GPUDevice;
    /** Slots whose tree the builder's own checks refuse. */
    readonly refuse = new Set<number>();
    /** Slots too big to start a build for: `build` reports them itself, as `planGpuHplocBatches` makes the real one do. */
    readonly tooBig = new Set<number>();
    /** Whether the next batch fails as a whole (as a failed stats readback does). */
    failNextBatch = false;
    outputs: GpuTreeOutputs[] = [];

    constructor(device: GPUDevice) {
        this.device = device;
    }

    /** Loads tinybvh's WASM now, so `finishBatch` answers within the task that calls it, ahead of the worker's later tasks. */
    async prepare(): Promise<void> {
        await buildMeshBvhAsync({ positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]) });
    }

    build(requests: readonly GpuTreeRequest[]): GpuTreeBuilds {
        this.requests.push([...requests]);
        const notBuilt = requests.filter(({ slot }) => this.tooBig.has(slot)).map(({ slot, generation }) => ({ slot, generation, reason: 'too big for the test' }));
        // The geometry is read when the build starts, as the real builder writes it to its buffers.
        const members = requests
            .filter(({ slot }) => !this.tooBig.has(slot))
            .map(({ slot, generation, geometry }) => {
                // Buffers on the GPU (a mesh the scene copy staged) are read from the fake device's bytes, as H-PLOC copies them.
                if (isGpuMeshBuffers(geometry)) return { slot, generation, ...readGpuMeshBuffers(geometry) };
                const cpu = geometry as MeshGeometry;
                return { slot, generation, positions: cpu.positions.slice(), indices: Uint32Array.from(cpu.indices ?? []) };
            });
        const fail = this.failNextBatch;
        this.failNextBatch = false;
        if (members.length === 0) return { notBuilt, batches: [], buildingBytes: 0 };
        const batch = new Promise<GpuTreeBatchResult>((resolve) => this.pending.push({ members, fail, resolve }));
        return { notBuilt, batches: [batch], buildingBytes: 1000 };
    }

    get waiting(): number {
        return this.pending.length;
    }

    /** Builds and reports the oldest batch (or fails it whole, after `failNextBatch`). */
    async finishBatch(): Promise<void> {
        const batch = this.pending.shift();
        if (!batch) throw new Error('no batch is waiting');
        if (batch.fail) {
            const failure = 'the test failed the batch';
            batch.resolve({ built: [], refused: batch.members.map(({ slot, generation }) => ({ slot, generation, reason: failure })), buildMs: 1, failure });
        } else {
            batch.resolve(await this.buildBatch(batch.members));
        }
        // Let the platform's `then` run.
        await Promise.resolve();
        await Promise.resolve();
    }

    private async buildBatch(members: readonly { slot: number; generation: number; positions: Float32Array; indices: Uint32Array }[]): Promise<GpuTreeBatchResult> {
        const trees = await Promise.all(members.map((member) => buildMeshBvhAsync({ positions: member.positions, indices: member.indices }, { maxLeafPrimitives: 1 })));
        const nodeBytes = trees.reduce((sum, tree) => sum + tree.nodes.byteLength, 0);
        const triangleBytes = trees.reduce((sum, tree) => sum + tree.triangles.byteLength, 0);
        const nodes = this.device.createBuffer({ label: 'stand-in nodes', size: nodeBytes, usage: 0 });
        const triangles = this.device.createBuffer({ label: 'stand-in triangles', size: triangleBytes, usage: 0 });
        const parents = this.device.createBuffer({ label: 'stand-in parents', size: 4, usage: 0 });
        const meshes: GpuMeshTreeRange[] = [];
        let nodeOffset = 0;
        let triangleOffset = 0;
        trees.forEach((tree, index) => {
            this.device.queue.writeBuffer(nodes, nodeOffset * 64, tree.nodes);
            this.device.queue.writeBuffer(triangles, triangleOffset * 48, tree.triangles);
            const refused = this.refuse.has(members[index].slot);
            meshes.push({ ...tree, nodeOffset, triangleOffset, problem: refused ? 'refused by the test' : null });
            nodeOffset += tree.nodeCount;
            triangleOffset += tree.triangleCount;
        });
        const usable = meshes.filter((mesh) => mesh.problem === null).length;
        const outputs = new GpuTreeOutputs({ nodes, triangles, parents, meshes, destroy: () => [nodes, triangles, parents].forEach((buffer) => buffer.destroy()) }, usable);
        this.outputs.push(outputs);
        return {
            built: meshes.flatMap((tree, index) => (tree.problem ? [] : [{ slot: members[index].slot, generation: members[index].generation, outputs, tree, layout: trees[index] }])),
            refused: meshes.flatMap((tree, index) => (tree.problem ? [{ slot: members[index].slot, generation: members[index].generation, reason: tree.problem }] : [])),
            buildMs: 1,
            failure: null,
        };
    }
}

/**
 * What a GPU builder copies out of `GpuMeshBuffers` on the fake device, when it records the build:
 * the buffers must be alive and copyable (`COPY_SRC`), as on a real device.
 */
function readGpuMeshBuffers(geometry: GpuMeshBuffers): { positions: Float32Array; indices: Uint32Array } {
    const positionBuffer = geometry.positionBuffer as unknown as FakeBuffer;
    const indexBuffer = geometry.indexBuffer as unknown as FakeBuffer | null | undefined;
    for (const buffer of [positionBuffer, indexBuffer]) {
        if (buffer?.destroyed) throw new Error(`the GPU build read the destroyed buffer "${buffer.label}"`);
        if (buffer && (buffer.usage & GPUBufferUsage.COPY_SRC) === 0) throw new Error(`the GPU build copies from "${buffer.label}", which is not COPY_SRC`);
    }
    const stride = geometry.positionStrideFloats ?? 3;
    const floats = new Float32Array(positionBuffer.bytes.buffer);
    const positions = new Float32Array(geometry.vertexCount * 3);
    for (let vertex = 0; vertex < geometry.vertexCount; vertex++) {
        for (let axis = 0; axis < 3; axis++) positions[vertex * 3 + axis] = floats[(geometry.positionOffsetFloats ?? 0) + vertex * stride + axis];
    }
    const indexCount = geometry.triangleCount * 3;
    let indices: Uint32Array;
    if (!indexBuffer) indices = Uint32Array.from({ length: indexCount }, (_, index) => index);
    else if (geometry.indexFormat === 'uint16') indices = Uint32Array.from(new Uint16Array(indexBuffer.bytes.buffer).subarray(geometry.indexOffset ?? 0, (geometry.indexOffset ?? 0) + indexCount));
    else indices = new Uint32Array(indexBuffer.bytes.buffer).slice(geometry.indexOffset ?? 0, (geometry.indexOffset ?? 0) + indexCount);
    return { positions, indices };
}

/** A square of `size` metres in the z = 0 plane at x = `x`, cut into a grid of triangles (so trees have a few levels). */
function grid(x: number, size = 1, cells = 4): { positions: Float32Array; indices: Uint32Array } {
    const positions: number[] = [];
    const indices: number[] = [];
    for (let row = 0; row <= cells; row++) {
        for (let column = 0; column <= cells; column++) positions.push(x + (column / cells - 0.5) * size, (row / cells - 0.5) * size, 0);
    }
    for (let row = 0; row < cells; row++) {
        for (let column = 0; column < cells; column++) {
            const corner = row * (cells + 1) + column;
            indices.push(corner, corner + 1, corner + cells + 2, corner, corner + cells + 2, corner + cells + 1);
        }
    }
    return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
}

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

async function setUp(options: { meshes?: number; meshTrees?: MeshTreeOptions; cells?: number; gpuPacking?: boolean } = {}) {
    const gpu = createGpu();
    const scene = new PlatformScene(gpu.device);
    // As the platform's prepare does: meshes created from now on are staged and packed on the GPU.
    if (options.gpuPacking) await scene.prepareGpuPacking();
    const gpuBuilder = new StandInGpuBuilder(gpu.device);
    const warnings: string[] = [];
    const rays = new PlatformRayQueries(gpu.device, scene, {
        buildIn: 'main',
        warn: (message) => warnings.push(message),
        meshTrees: { firstTreeBuilder: gpuBuilder, ...options.meshTrees },
    });
    await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
    const frame = () => {
        const encoder = gpu.createEncoder();
        rays.update(encoder, scene.encode(encoder));
        gpu.submit(encoder);
    };
    const material = scene.createMaterial({});
    const meshes = Array.from({ length: options.meshes ?? 3 }, (_, index) => scene.createMesh(grid(index * 3, 1, options.cells)));
    const instances = meshes.map((mesh) => scene.createInstance({ mesh, materials: [material], transform: IDENTITY }));
    return { gpu, scene, rays, gpuBuilder, frame, material, meshes, instances, warnings };
}

/** The tracer's buffers as the fake GPU holds them, for the CPU walk. */
function traceScene(rays: PlatformRayQueries): TraceSceneData {
    const [nodes, triangles, topLevel] = rays.module.resources().map((resource) => (resource as GPUBufferBinding).buffer as unknown as FakeBuffer);
    const topWords = new Uint32Array(topLevel.bytes.slice().buffer);
    return {
        nodes: nodes.bytes.slice().buffer,
        triangles: triangles.bytes.slice().buffer,
        topLevel: { buffer: topWords.buffer, instanceCount: topWords[TOP_HEADER_WORD.instanceCount], nodeCount: topWords[TOP_HEADER_WORD.nodeCount] } as TopLevelBvh,
        meshes: [],
        maxMeshDepth: 0,
        requiredStackSize: 0,
        byteLength: 0,
    };
}

/** Rays straight down onto every mesh: which instance and triangle each hits (or -1). The CPU walk reads the trees as the levers made them. */
function hitsDown(rays: PlatformRayQueries, meshes: number): string[] {
    const tracer = createCpuTracer(traceScene(rays), { levers: rays.traceLevers });
    const hits: string[] = [];
    for (let mesh = 0; mesh < meshes; mesh++) {
        for (const [dx, dy] of [[0.1, 0.2], [-0.3, 0.37], [0.41, -0.13]]) {
            const hit = tracer.closest({ origin: [mesh * 3 + dx, dy, 5], direction: [0, 0, -1], tMin: 0, tMax: 100 });
            hits.push(hit ? `${hit.instanceIndex}/${hit.triangleIndex}/${hit.t.toFixed(5)}` : '-1');
        }
    }
    return hits;
}

/** Waits until no tinybvh build runs (a removed mesh's running build ends by itself, after `whenBuilt`). */
async function tinybvhIdle(rays: PlatformRayQueries): Promise<void> {
    while (rays.meshTreeCounts.tinybvhBuilding > 0) await new Promise((resolve) => setTimeout(resolve, 1));
}

/** The trees in and settled: every batch answered, the trees placed and the batches' buffers let go of. */
async function gpuTreesIn(setup: Awaited<ReturnType<typeof setUp>>): Promise<void> {
    setup.frame();
    while (setup.gpuBuilder.waiting > 0) await setup.gpuBuilder.finishBatch();
    await setup.rays.whenBuilt();
    setup.frame();
    setup.frame();
}

describe('mesh trees from the GPU, tinybvh only as the fallback (T2.12, #26)', () => {
    it("gives every mesh the GPU's tree, builds nothing in the worker, and hits what tinybvh's trees hit", async () => {
        const setup = await setUp();
        const { rays, gpuBuilder, frame, gpu } = setup;
        frame();
        // One batch for all meshes, and no tinybvh build beside it.
        expect(gpuBuilder.requests).toHaveLength(1);
        expect(gpuBuilder.requests[0].map((request) => request.slot)).toEqual([0, 1, 2]);
        expect(rays.meshTreeCounts).toMatchObject({ waitingForFirstTree: 3, tinybvhBuilding: 0 });
        expect(rays.building).toBe(true);

        await gpuBuilder.finishBatch();
        await rays.whenBuilt();
        frame();
        expect(rays.building).toBe(false);
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 3, onTinybvhTrees: 0, tinybvhBuilding: 0, gpuTreesBuilt: 3, gpuTreesRefused: 0 });
        const onGpuTrees = hitsDown(rays, 3);
        expect(onGpuTrees.filter((hit) => hit === '-1')).toHaveLength(0);

        // The fallback's trees (tinybvh, another shape) hit the same triangles.
        const tinybvhOnly = await setUp({ meshTrees: { gpuFirst: false } });
        await gpuTreesIn(tinybvhOnly);
        expect(tinybvhOnly.rays.meshTreeCounts).toMatchObject({ onGpuTrees: 0, onTinybvhTrees: 3 });
        expect(hitsDown(tinybvhOnly.rays, 3)).toEqual(onGpuTrees);
        tinybvhOnly.rays.dispose();

        // The batch's buffers go one update after the copy, and nothing replaces the GPU's trees later.
        frame();
        expect(gpuBuilder.outputs[0].isDestroyed).toBe(true);
        expect(rays.memory.gpuBuildOutputs).toBe(0);
        expect(gpu.buffers.filter((buffer) => buffer.label.startsWith('stand-in') && !buffer.destroyed)).toHaveLength(0);
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 3, onTinybvhTrees: 0 });
        rays.dispose();
    });

    it("places every big mesh's GPU tree when the trees outgrow the starting buffers, with no node headroom, keeping the hits", async () => {
        // Meshes big enough that their trees outgrow the starting buffer several times over.
        const setup = await setUp({ cells: 48 });
        await gpuTreesIn(setup);
        expect(setup.rays.meshTreeCounts).toMatchObject({ onGpuTrees: 3, onTinybvhTrees: 0, waitingForFirstTree: 0 });
        const memory = setup.rays.memory;
        expect(memory.nodesInUse).toBeGreaterThan(0);
        // No headroom: the GPU's trees are final, so no swap needs room (#26).
        expect(memory.nodes).toBe(memory.nodesInUse);
        expect(hitsDown(setup.rays, 3).filter((hit) => hit === '-1')).toHaveLength(0);
        setup.rays.dispose();
    });

    it('gives back the node and triangle room a mesh added after load doubled, once the scene settles, keeping the hits (#21)', async () => {
        const setup = await setUp({ cells: 48 });
        await gpuTreesIn(setup);
        const loaded = setup.rays.memory;
        expect(loaded.nodes).toBe(loaded.nodesInUse);
        expect(loaded.triangles).toBe(loaded.trianglesInUse);

        // One more mesh after load: its tree doesn't fit, so the node and triangle buffers double.
        const extra = setup.scene.createMesh(grid(3 * 3, 1, 48));
        setup.scene.createInstance({ mesh: extra, materials: [setup.material], transform: IDENTITY });
        await gpuTreesIn(setup);
        const grown = setup.rays.memory;
        expect(grown.nodes).toBe(loaded.nodes * 2);
        expect(grown.nodesInUse).toBeLessThan(grown.nodes * BUFFER_TRIM.trimBelowShare);
        expect(grown.triangles).toBe(loaded.triangles * 2);
        expect(grown.trianglesInUse).toBeLessThan(grown.triangles * BUFFER_TRIM.trimBelowShare);
        const hitsBefore = hitsDown(setup.rays, 4);
        expect(hitsBefore.filter((hit) => hit === '-1')).toHaveLength(0);

        // gpuTreesIn ran three frames since the mesh came in; the trim waits for the rest of the settling.
        for (let frame = 3; frame < BUFFER_TRIM.settledFrames; frame++) setup.frame();
        expect(setup.rays.nodeTrims).toBe(0);
        expect(setup.rays.triangleTrims).toBe(0);
        const versionBefore = setup.rays.module.version;
        // One new buffer a frame (buffer-trim.ts). The settled frame's scene upload made a new buffer (as the
        // scene's own vertex trim does on that frame in a real scene; this one has no vertex room to give), so
        // the trees ask for nothing yet.
        const settledFrame = setup.gpu.createEncoder();
        setup.rays.update(settledFrame, { ...setup.scene.encode(settledFrame), reallocated: true });
        setup.gpu.submit(settledFrame);
        expect(setup.rays.nodeTrims).toBe(0);
        expect(setup.rays.triangleTrims).toBe(0);
        // Then the node buffer on the next frame, and the triangle buffer on the frame after.
        setup.frame();
        expect(setup.rays.nodeTrims).toBe(1);
        expect(setup.rays.triangleTrims).toBe(0);
        setup.frame();
        expect(setup.rays.nodeTrims).toBe(1);
        expect(setup.rays.triangleTrims).toBe(1);
        expect(setup.rays.module.version).not.toBe(versionBefore);
        const trimmed = setup.rays.memory;
        expect(trimmed.nodes).toBe(grown.nodesInUse);
        expect(trimmed.nodesInUse).toBe(grown.nodesInUse);
        expect(trimmed.triangles).toBe(grown.trianglesInUse);
        expect(trimmed.trianglesInUse).toBe(grown.trianglesInUse);
        expect(hitsDown(setup.rays, 4)).toEqual(hitsBefore);

        // Trimmed and still: no second trim, no growth.
        for (let frame = 0; frame < BUFFER_TRIM.settledFrames * 2; frame++) setup.frame();
        expect(setup.rays.nodeTrims).toBe(1);
        expect(setup.rays.triangleTrims).toBe(1);
        expect(setup.rays.memory.nodes).toBe(trimmed.nodes);
        expect(setup.rays.memory.triangles).toBe(trimmed.triangles);
        setup.rays.dispose();
    });

    it('falls back to tinybvh for a GPU tree the builder refuses, and for trees deeper than gpuMaxDepth', async () => {
        const { rays, gpuBuilder, frame } = await setUp();
        gpuBuilder.refuse.add(1);
        frame();
        // Nothing starts in the worker until the GPU has answered.
        expect(rays.meshTreeCounts.tinybvhBuilding).toBe(0);
        await gpuBuilder.finishBatch();
        expect(rays.meshTreeCounts).toMatchObject({ tinybvhBuilding: 1, gpuTreesRefused: 1, waitingForFirstTree: 1 });
        expect(rays.building).toBe(true);
        await rays.whenBuilt();
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 2, onTinybvhTrees: 1, gpuTreesRefused: 1, tinybvhBuilding: 0 });
        expect(hitsDown(rays, 3).filter((hit) => hit === '-1')).toHaveLength(0);
        rays.dispose();

        const deep = await setUp({ meshTrees: { gpuMaxDepth: 1 } });
        deep.frame();
        await deep.gpuBuilder.finishBatch();
        await deep.rays.whenBuilt();
        deep.frame();
        expect(deep.rays.meshTreeCounts).toMatchObject({ onGpuTrees: 0, onTinybvhTrees: 3, gpuTreesRefused: 3 });
        // Too deep: the outputs are let go of at once.
        deep.frame();
        expect(deep.gpuBuilder.outputs[0].isDestroyed).toBe(true);
        deep.rays.dispose();
    });

    it("falls back to tinybvh for a mesh the GPU can't start (too big) and for a batch that fails, with one warning", async () => {
        const { rays, gpuBuilder, frame, warnings } = await setUp();
        // Refused inside build() itself: the fallback starts in the same update.
        gpuBuilder.tooBig.add(2);
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ tinybvhBuilding: 1, gpuTreesRefused: 1 });
        await gpuBuilder.finishBatch();
        await rays.whenBuilt();
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 2, onTinybvhTrees: 1 });
        expect(hitsDown(rays, 3).filter((hit) => hit === '-1')).toHaveLength(0);
        expect(warnings).toEqual([]);
        rays.dispose();

        const failing = await setUp();
        failing.gpuBuilder.failNextBatch = true;
        failing.frame();
        await failing.gpuBuilder.finishBatch();
        expect(failing.rays.meshTreeCounts).toMatchObject({ tinybvhBuilding: 3, gpuTreesRefused: 3 });
        await failing.rays.whenBuilt();
        failing.frame();
        expect(failing.rays.meshTreeCounts).toMatchObject({ onGpuTrees: 0, onTinybvhTrees: 3 });
        expect(failing.warnings).toEqual([expect.stringContaining('wait for tinybvh')]);
        failing.rays.dispose();
    });

    it('drops a GPU tree whose mesh changed while it was building', async () => {
        const { rays, gpuBuilder, frame, scene, meshes } = await setUp();
        frame();
        // Mesh 2 is lowered 1 m while its GPU build runs: that tree is for an old version.
        const lowered = grid(6, 2);
        for (let at = 2; at < lowered.positions.length; at += 3) lowered.positions[at] = -1;
        scene.updateMesh(meshes[2], lowered);
        frame();
        expect(gpuBuilder.requests).toHaveLength(2);
        await gpuBuilder.finishBatch();
        await gpuBuilder.finishBatch();
        await rays.whenBuilt();
        frame();
        frame();
        // Mesh 2's first build was for its old version: not counted, and its tree never placed.
        expect(rays.meshTreeCounts).toMatchObject({ gpuTreesBuilt: 3, onGpuTrees: 3, onTinybvhTrees: 0, tinybvhBuilding: 0 });
        for (const hit of hitsDown(rays, 3).slice(6)) expect(hit).toMatch(/\/6\.00000$/);
        rays.dispose();
    });
});

/**
 * A unit square at x = `x` in the z = 0 plane as three triangles fanned from one corner: 9 16-bit
 * indices, an odd count, so the staged indices end in half a word.
 */
function oddFan(x: number): { positions: Float32Array; indices: Uint16Array } {
    const positions = new Float32Array([x - 0.5, -0.5, 0, x + 0.5, -0.5, 0, x + 0.5, 0.5, 0, x - 0.5, 0.5, 0, x, 0.5, 0]);
    return { positions, indices: new Uint16Array([0, 1, 2, 0, 2, 4, 0, 4, 3]) };
}

/** Bytes of a mesh's indices and positions as a builder uploads them (whole words). */
function geometryBytes(mesh: { positions: Float32Array; indices: Uint16Array | Uint32Array }): number {
    return mesh.positions.byteLength + Math.ceil(mesh.indices.byteLength / 4) * 4;
}

describe("the GPU builder reads staged meshes from the scene copy's staging buffers (#23)", () => {
    it('hands H-PLOC the staging buffers instead of the arrays, uploading nothing twice, with the same hits', async () => {
        const setup = await setUp({ gpuPacking: true });
        const { rays, gpuBuilder, frame, scene, material, gpu } = setup;
        // A 16-bit mesh with an odd index count beside the three 32-bit grids.
        const fan = oddFan(9);
        scene.createInstance({ mesh: scene.createMesh(fan), materials: [material], transform: IDENTITY });
        frame();
        const requests = gpuBuilder.requests[0];
        expect(requests).toHaveLength(4);
        for (const request of requests) expect(isGpuMeshBuffers(request.geometry)).toBe(true);
        expect(requests[3].geometry).toMatchObject({ indexFormat: 'uint16', vertexCount: 5, triangleCount: 3 });
        const staged = [grid(0), grid(3), grid(6), fan].reduce((sum, mesh) => sum + geometryBytes(mesh), 0);
        expect(rays.treeBuildGeometryBytes).toEqual({ fromStaging: staged, uploadedFromArrays: 0 });

        await gpuBuilder.finishBatch();
        await rays.whenBuilt();
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 4, onTinybvhTrees: 0 });
        const fromStaging = hitsDown(rays, 4);
        expect(fromStaging.filter((hit) => hit === '-1')).toHaveLength(0);

        // The same scene packed on the CPU (created before GPU packing): the builder gets the arrays, and hits the same.
        const fromArrays = await setUp();
        fromArrays.scene.createInstance({ mesh: fromArrays.scene.createMesh(oddFan(9)), materials: [fromArrays.material], transform: IDENTITY });
        await gpuTreesIn(fromArrays);
        for (const request of fromArrays.gpuBuilder.requests[0]) expect(isGpuMeshBuffers(request.geometry)).toBe(false);
        expect(fromArrays.rays.treeBuildGeometryBytes).toEqual({ fromStaging: 0, uploadedFromArrays: staged });
        expect(hitsDown(fromArrays.rays, 4)).toEqual(fromStaging);
        fromArrays.rays.dispose();

        // A mesh added at runtime is read from staging too; and the staging buffers still go afterwards.
        scene.createInstance({ mesh: scene.createMesh(grid(12)), materials: [material], transform: IDENTITY });
        frame();
        expect(isGpuMeshBuffers(gpuBuilder.requests[1][0].geometry)).toBe(true);
        expect(rays.treeBuildGeometryBytes.uploadedFromArrays).toBe(0);
        await gpuBuilder.finishBatch();
        frame();
        frame();
        expect(hitsDown(rays, 5).filter((hit) => hit === '-1')).toHaveLength(0);
        expect(scene.memory.stagingBuffers).toBe(0);
        expect(gpu.buffers.filter((buffer) => buffer.label.endsWith('mesh staging') && !buffer.destroyed)).toHaveLength(0);
        rays.dispose();
    });

    it('gives the arrays for uploads queued before the trees existed', async () => {
        const gpu = createGpu();
        const scene = new PlatformScene(gpu.device);
        await scene.prepareGpuPacking();
        const gpuBuilder = new StandInGpuBuilder(gpu.device);
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main', meshTrees: { firstTreeBuilder: gpuBuilder } });
        const material = scene.createMaterial({});
        scene.createInstance({ mesh: scene.createMesh(grid(0)), materials: [material], transform: IDENTITY });
        const frame = (): void => {
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder));
            gpu.submit(encoder);
        };
        // An update before prepare queues the upload; its staging buffer is destroyed at the next encode.
        frame();
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        frame();
        expect(isGpuMeshBuffers(gpuBuilder.requests[0][0].geometry)).toBe(false);
        expect(rays.treeBuildGeometryBytes).toEqual({ fromStaging: 0, uploadedFromArrays: geometryBytes(grid(0)) });
        rays.dispose();
    });

    it("drops an update's offers when it throws before its builds start: their staging buffers are gone by the next update", async () => {
        const { rays, gpuBuilder, scene, material, gpu, frame } = await setUp({ gpuPacking: true, meshes: 0 });
        const fan = oddFan(0);
        scene.createInstance({ mesh: scene.createMesh(fan), materials: [material], transform: IDENTITY });
        // A timer that throws once the mesh is offered and handed to the trees, before the trees' update starts its build.
        const brokenTimer: RayQueriesTimer = {
            computePass: () => {
                throw new Error('the timer broke');
            },
            dropPass: () => {},
        };
        const encoder = gpu.createEncoder();
        expect(() => rays.update(encoder, scene.encode(encoder), brokenTimer)).toThrow('the timer broke');
        gpu.submit(encoder);
        expect(gpuBuilder.requests).toHaveLength(0);

        // This frame's scene encode destroys the staging buffer: the build must take the arrays, not the stale offer.
        frame();
        expect(gpu.buffers.filter((buffer) => buffer.label.endsWith('mesh staging') && !buffer.destroyed)).toHaveLength(0);
        expect(isGpuMeshBuffers(gpuBuilder.requests[0][0].geometry)).toBe(false);
        expect(rays.treeBuildGeometryBytes).toEqual({ fromStaging: 0, uploadedFromArrays: geometryBytes(fan) });
        await gpuBuilder.finishBatch();
        await rays.whenBuilt();
        frame();
        expect(hitsDown(rays, 1).filter((hit) => hit === '-1')).toHaveLength(0);
        rays.dispose();
    });

    it('gives the arrays to a capped build, which may read a batch frames later', () => {
        const gpu = createGpu();
        const staging = new StagedTreeGeometry();
        const seen: boolean[] = [];
        const builder = staging.wrap({
            prepare: () => Promise.resolve(),
            build: (requests) => {
                for (const request of requests) seen.push(isGpuMeshBuffers(request.geometry));
                return { notBuilt: [], batches: [], buildingBytes: 0 };
            },
        });
        const mesh = grid(0);
        const layout = { vertexCount: mesh.positions.length / 3, triangleCount: mesh.indices.length / 3 } as MeshLayout;
        const buffer = gpu.device.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        staging.offer(mesh, { buffer, indicesWord: 0, indices16: false, positionsWord: mesh.indices.length }, layout);
        builder.build([{ slot: 0, generation: 1, geometry: mesh }], { maxBatchBytes: 1024 });
        builder.build([{ slot: 0, generation: 1, geometry: mesh }], { maxBatchBytes: Infinity });
        // Once cleared (after the update), nothing is offered.
        staging.clear();
        builder.build([{ slot: 0, generation: 1, geometry: mesh }], {});
        expect(seen).toEqual([false, true, false]);
    });

    it('counts no bytes for a mesh the builder did not start, or a build that threw', () => {
        const gpu = createGpu();
        const staging = new StagedTreeGeometry();
        let tooBig = false;
        let throws = false;
        const builder = staging.wrap({
            prepare: () => Promise.resolve(),
            build: (requests) => {
                if (throws) throw new Error('the build failed to start');
                return { notBuilt: tooBig ? requests.map(({ slot, generation }) => ({ slot, generation, reason: 'too big' })) : [], batches: [], buildingBytes: 0 };
            },
        });
        const mesh = grid(0);
        const layout = { vertexCount: mesh.positions.length / 3, triangleCount: mesh.indices.length / 3 } as MeshLayout;
        const buffer = gpu.device.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        staging.offer(mesh, { buffer, indicesWord: 0, indices16: false, positionsWord: mesh.indices.length }, layout);
        const request = { slot: 0, generation: 1, geometry: mesh };
        tooBig = true;
        builder.build([request], {});
        tooBig = false;
        throws = true;
        expect(() => builder.build([request], {})).toThrow('the build failed to start');
        expect(staging.bytes).toEqual({ fromStaging: 0, uploadedFromArrays: 0 });
        throws = false;
        builder.build([request], {});
        expect(staging.bytes).toEqual({ fromStaging: geometryBytes(mesh), uploadedFromArrays: 0 });
    });
});

describe('runtime mesh trees: meshes added or replaced while the scene runs (T3.2)', () => {
    /** A scene whose trees are all in (the GPU's, or the fallback's with `gpuFirst: false`), with the builders idle. */
    async function settledScene(options: { meshes?: number; meshTrees?: MeshTreeOptions } = {}) {
        const setup = await setUp(options);
        await gpuTreesIn(setup);
        expect(setup.rays.meshTreeCounts).toMatchObject({ waitingForFirstTree: 0, tinybvhBuilding: 0 });
        expect(setup.gpuBuilder.waiting).toBe(0);
        return setup;
    }

    it('builds a mesh added at runtime on the GPU and traces it on that tree, with no tinybvh build', async () => {
        const { rays, gpuBuilder, frame, scene, material, gpu } = await settledScene();
        const nodesBefore = rays.memory.nodesInUse;
        const added = scene.createMesh(grid(9));
        scene.createInstance({ mesh: added, materials: [material], transform: IDENTITY });
        frame();
        // One GPU batch with only the new mesh.
        expect(gpuBuilder.requests).toHaveLength(2);
        expect(gpuBuilder.requests[1].map((request) => request.slot)).toEqual([3]);
        expect(rays.building).toBe(true);
        expect(rays.meshTreeCounts.tinybvhBuilding).toBe(0);

        await gpuBuilder.finishBatch();
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 4, onTinybvhTrees: 0, waitingForFirstTree: 0, tinybvhBuilding: 0 });
        expect(rays.building).toBe(false);
        expect(hitsDown(rays, 4).filter((hit) => hit === '-1')).toHaveLength(0);
        expect(rays.memory.nodesInUse).toBeGreaterThan(nodesBefore);
        // The batch's own buffers go one update after the copy.
        frame();
        expect(rays.memory.gpuBuildOutputs).toBe(0);
        expect(gpu.buffers.filter((buffer) => buffer.label.startsWith('stand-in') && !buffer.destroyed)).toHaveLength(0);
        rays.dispose();
    });

    it('gives a replaced mesh (updateMesh on an existing instance) a GPU tree of its new shape, while rays see the old tree until then', async () => {
        const { rays, gpuBuilder, frame, scene, meshes } = await settledScene();
        const before = hitsDown(rays, 3);
        // Mesh 1 becomes a bigger, finer square, 1 m lower: rays straight down hit it further away.
        const lowered = grid(3, 1.5, 6);
        for (let at = 2; at < lowered.positions.length; at += 3) lowered.positions[at] = -1;
        scene.updateMesh(meshes[1], lowered);
        frame();
        expect(gpuBuilder.requests[1].map((request) => request.slot)).toEqual([1]);
        // Until its new tree is in, rays see the old one.
        expect(rays.building).toBe(true);
        expect(hitsDown(rays, 3)).toEqual(before);

        await gpuBuilder.finishBatch();
        frame();
        expect(rays.building).toBe(false);
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 3, onTinybvhTrees: 0 });
        const after = hitsDown(rays, 3);
        expect(after.slice(0, 3)).toEqual(before.slice(0, 3));
        expect(after.slice(6)).toEqual(before.slice(6));
        for (const hit of after.slice(3, 6)) expect(hit).toMatch(/\/6\.00000$/);
        rays.dispose();
    });

    it('gives a mesh replaced every frame the fallback tree of its newest version only', async () => {
        const { rays, gpuBuilder, frame, scene, meshes } = await settledScene({ meshTrees: { gpuFirst: false } });
        // Five new shapes in five frames, with no await between them, so the first build is still running.
        // Each reshape cancels the previous version's tinybvh build (SceneTrees.replaceMesh; how many run
        // at once is @pmndrs/bvh's to keep, checked by its scene-trees-replace-mesh test).
        let last = grid(3);
        for (let version = 1; version <= 5; version++) {
            last = grid(3, 1 + version * 0.1);
            for (let at = 2; at < last.positions.length; at += 3) last.positions[at] = -version * 0.25;
            scene.updateMesh(meshes[1], last);
            frame();
        }
        expect(gpuBuilder.requests).toHaveLength(0);
        await rays.whenBuilt();
        await tinybvhIdle(rays);
        frame();
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 0, onTinybvhTrees: 3, tinybvhBuilding: 0 });
        // The last shape is what rays see: 1.25 m below the plane the rays start 5 m above.
        for (const hit of hitsDown(rays, 3).slice(3, 6)) expect(hit).toMatch(/\/6\.25000$/);
        rays.dispose();
    });

    it('drops the fallback builds of a mesh removed while they run', async () => {
        const { rays, frame, scene, meshes, instances } = await settledScene({ meshTrees: { gpuFirst: false } });
        scene.updateMesh(meshes[2], grid(6, 1.2));
        frame();
        scene.updateMesh(meshes[2], grid(6, 1.4));
        frame();
        expect(rays.meshTreeCounts.tinybvhBuilding).toBeGreaterThan(0);
        scene.destroyInstance(instances[2]);
        scene.destroyMesh(meshes[2]);
        frame();
        // Its builds are cancelled (or end by themselves and are ignored): nothing waits for them.
        expect(rays.meshTreeCounts.waitingForFirstTree).toBe(0);
        expect(rays.building).toBe(false);
        await tinybvhIdle(rays);
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onTinybvhTrees: 2, waitingForFirstTree: 0, tinybvhBuilding: 0 });
        rays.dispose();
    });

    it('uses tinybvh alone without subgroups, when the GPU builder fails to compile, or with gpuFirst off', async () => {
        const gpu = createGpu();
        const scene = new PlatformScene(gpu.device);
        // No stand-in builder: the device's features decide, and it has no subgroups.
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main' });
        expect(rays.gpuFirstTrees).toBe(false);
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        const material = scene.createMaterial({});
        const firstMesh = scene.createMesh(grid(0));
        scene.createInstance({ mesh: firstMesh, materials: [material], transform: IDENTITY });
        const frame = () => {
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder));
            gpu.submit(encoder);
        };
        frame();
        await rays.whenBuilt();
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 0, onTinybvhTrees: 1, gpuTreesBuilt: 0 });
        expect(hitsDown(rays, 1).filter((hit) => hit === '-1')).toHaveLength(0);

        // At runtime too (T3.2): a mesh added and a mesh replaced while the scene runs get tinybvh trees.
        const added = scene.createMesh(grid(3));
        scene.createInstance({ mesh: added, materials: [material], transform: IDENTITY });
        const reshaped = grid(0, 1.5);
        for (let at = 2; at < reshaped.positions.length; at += 3) reshaped.positions[at] = -1;
        scene.updateMesh(firstMesh, reshaped);
        frame();
        expect(rays.building).toBe(true);
        await rays.whenBuilt();
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onGpuTrees: 0, onTinybvhTrees: 2, gpuTreesBuilt: 0, waitingForFirstTree: 0 });
        const runtimeHits = hitsDown(rays, 2);
        for (const hit of runtimeHits.slice(0, 3)) expect(hit).toMatch(/\/6\.00000$/);
        for (const hit of runtimeHits.slice(3)) expect(hit).toMatch(/\/5\.00000$/);
        rays.dispose();

        // A GPU builder whose kernels fail to compile: tinybvh alone, with one warning, and prepare still succeeds.
        const broken = createGpu();
        const brokenScene = new PlatformScene(broken.device);
        const warnings: string[] = [];
        const failing: FirstTreeBuilder = { prepare: () => Promise.reject(new Error('no compile')), build: () => ({ notBuilt: [], batches: [], buildingBytes: 0 }) };
        const brokenRays = new PlatformRayQueries(broken.device, brokenScene, { buildIn: 'main', warn: (message) => warnings.push(message), meshTrees: { firstTreeBuilder: failing } });
        await brokenRays.prepare(new PlatformKernelBuilder(broken.device, 'test'), { batches: false });
        expect(brokenRays.gpuFirstTrees).toBe(false);
        expect(warnings).toEqual([expect.stringContaining('no compile')]);
        brokenScene.createInstance({ mesh: brokenScene.createMesh(grid(0)), materials: [brokenScene.createMaterial({})], transform: IDENTITY });
        const brokenFrame = () => {
            const encoder = broken.createEncoder();
            brokenRays.update(encoder, brokenScene.encode(encoder));
            broken.submit(encoder);
        };
        brokenFrame();
        await brokenRays.whenBuilt();
        brokenFrame();
        expect(brokenRays.meshTreeCounts.onTinybvhTrees).toBe(1);
        brokenRays.dispose();

        const off = await setUp({ meshTrees: { gpuFirst: false } });
        expect(off.rays.gpuFirstTrees).toBe(false);
        off.frame();
        expect(off.gpuBuilder.requests).toHaveLength(0);
        await off.rays.whenBuilt();
        off.frame();
        expect(off.rays.meshTreeCounts.onTinybvhTrees).toBe(3);
        off.rays.dispose();
    });
});

describe("step E's trace levers on the platform's trees (pmndrs/gi#99)", () => {
    /** The tinybvh path on the fake GPU (no subgroups: CPU top level), with these levers. */
    async function hitsWith(traceLevers: TraceLevers | undefined): Promise<{ rays: PlatformRayQueries; hits: string[]; nodes: number }> {
        const gpu = createGpu();
        const scene = new PlatformScene(gpu.device);
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main', ...(traceLevers ? { traceLevers } : {}) });
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        const material = scene.createMaterial({});
        for (let index = 0; index < 3; index++) scene.createInstance({ mesh: scene.createMesh(grid(index * 3, 1, 6)), materials: [material], transform: IDENTITY });
        const frame = () => {
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder));
            gpu.submit(encoder);
        };
        frame();
        await rays.whenBuilt();
        frame();
        return { rays, hits: hitsDown(rays, 3), nodes: rays.memory.nodesInUse };
    }

    it('are off by default, and the walk the module compiles is the one it was before step E', async () => {
        const { rays } = await hitsWith(undefined);
        expect(rays.traceLevers).toEqual({ quantizedNodes: false, rayMasks: false, mergedStatics: false });
        const slot = { group: 0, firstBinding: 0 };
        expect(rays.module.code(slot)).toBe(traceModuleWgsl(slot));
        rays.dispose();
    });

    it('quantized nodes: the trees and the walk switch together, half the node bytes, the same hits', async () => {
        const plain = await hitsWith(undefined);
        const quantized = await hitsWith({ quantizedNodes: true });
        const slot = { group: 0, firstBinding: 0 };
        expect(quantized.rays.module.code(slot)).toBe(traceModuleWgsl(slot, { quantizedNodes: true }));
        expect(quantized.hits.filter((hit) => hit === '-1')).toHaveLength(0);
        expect(quantized.hits).toEqual(plain.hits);
        expect(quantized.nodes).toBeLessThan(plain.nodes);
        plain.rays.dispose();
        quantized.rays.dispose();
    });

    it('ray masks: compiled in, every record carries every mask, the same hits', async () => {
        const plain = await hitsWith(undefined);
        const masked = await hitsWith({ rayMasks: true });
        const slot = { group: 0, firstBinding: 0 };
        expect(masked.rays.module.code(slot)).toBe(traceModuleWgsl(slot, { rayMasks: true }));
        expect(masked.hits.filter((hit) => hit === '-1')).toHaveLength(0);
        expect(masked.hits).toEqual(plain.hits);
        plain.rays.dispose();
        masked.rays.dispose();
    });
});

/**
 * What `@pmndrs/bvh` does with merged static instances since pmndrs/bvh#15
 * (#53), pinned so the wiring in ray-queries.ts can lean on it: merging works
 * with an instance source, which gi has used since step D, and a merged
 * instance that changes leaves its group instead of throwing. 0.1.2 refused
 * both (DECISIONS 2026-12-01).
 */
describe("#53: @pmndrs/bvh's merged static instances with gi's instance source", () => {
    async function trees(options: { merge: boolean; instanceSource?: boolean }) {
        const gpu = createGpu();
        // gi's instance source, as ray-queries.ts gives it (only its presence matters here).
        const instanceSource: GpuTopLevelInstanceSource | undefined = options.instanceSource ? { wgsl: '', bindGroupLayouts: [], bindGroups: () => [], snapshot: () => ({ slots: new Uint32Array(0), meshSlots: new Uint32Array(0), objectToWorld: new Float64Array(0), flags: new Uint32Array(0), instanceIndices: new Uint32Array(0), static: new Uint8Array(0) }) } : undefined;
        const created = SceneTrees.create(gpu.device, {
            nodeFormat: 'f32',
            refine: false,
            gpuFirstTrees: false,
            mergeStaticInstances: options.merge,
            workers: createBvhWorkerPool({ size: 1, worker: 'never' }),
            ...(instanceSource ? { instanceSource } : {}),
        });
        return { gpu, created };
    }

    it('merges with an instance source', async () => {
        const { created } = await trees({ merge: true, instanceSource: true });
        const sceneTrees = await created;
        expect(sceneTrees).toBeInstanceOf(SceneTrees);
        sceneTrees.dispose();
    });

    it('merges an instance marked static at the first update, and lets it leave when it moves, hides or goes', async () => {
        const { gpu, created } = await trees({ merge: true });
        const sceneTrees = await created;
        // One mesh each: a mesh with more than one instance stays instanced.
        const [moved, hidden, removed] = [0, 1, 2].map((index) => sceneTrees.addInstance({ mesh: sceneTrees.addMesh(grid(index, 1, 2)), objectToWorld: IDENTITY, instanceIndex: index, static: true }));
        const encoder = gpu.createEncoder();
        sceneTrees.update(encoder);
        gpu.submit(encoder);
        for (const instance of [moved, hidden, removed]) expect(sceneTrees.instanceStatus(instance).mergedInto).not.toBeNull();
        // A "static" object the host later moves: it leaves its group (a rebuild of the group), no throw.
        expect(() => sceneTrees.setTransform(moved, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1])).not.toThrow();
        expect(() => sceneTrees.setInstance(hidden, { visible: false })).not.toThrow();
        expect(() => sceneTrees.removeInstance(removed)).not.toThrow();
        sceneTrees.dispose();
    });
});

describe('#53: the mergedStatics lever on the platform', () => {
    /**
     * Four meshes in a row at x = 0, 3, 6, 9: the first three used once each
     * (marked static), the fourth by two instances (one at x = 9, one far off
     * at x = 30), so it stays instanced whatever the marks say. The tinybvh
     * path on the fake GPU (no subgroups: the CPU top level).
     */
    async function setUpRow(mergedStatics: boolean) {
        const gpu = createGpu();
        const scene = new PlatformScene(gpu.device);
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main', traceLevers: { mergedStatics } });
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        const material = scene.createMaterial({});
        const single = [0, 1, 2].map((index) => scene.createInstance({ mesh: scene.createMesh(grid(index * 3, 1, 6)), materials: [material], transform: IDENTITY, static: true }));
        const shared = scene.createMesh(grid(9, 1, 6));
        scene.createInstance({ mesh: shared, materials: [material], transform: IDENTITY, static: true });
        scene.createInstance({ mesh: shared, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 21, 0, 0, 1], static: true });
        const frame = () => {
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder));
            gpu.submit(encoder);
        };
        /** Frames until nothing builds: a group's new version, then the moved instance's own tree, may take a few. */
        const settle = async () => {
            for (let pass = 0; pass < 4; pass++) {
                frame();
                await rays.whenBuilt();
            }
            frame();
        };
        await settle();
        return { scene, rays, single, frame, settle };
    }

    it('is off by default: the static marks merge nothing', async () => {
        const { rays } = await setUpRow(false);
        expect(rays.traceLevers.mergedStatics).toBe(false);
        expect(rays.mergedStaticCounts).toEqual({ groups: 0, instances: 0, meshesMergedAway: 0, unmerged: 0, regroups: 0 });
        expect(rays.meshTreeCounts.onTinybvhTrees).toBe(4);
        rays.dispose();
    });

    it("merges the single-use meshes' static instances into one group, with the same hits and the same walk", async () => {
        const instanced = await setUpRow(false);
        const merged = await setUpRow(true);
        const slot = { group: 0, firstBinding: 0 };
        // The walk always reads merged records: the lever changes the trees, not the module.
        expect(merged.rays.module.code(slot)).toBe(instanced.rays.module.code(slot));
        const counts = merged.rays.mergedStaticCounts;
        expect(counts.groups).toBe(1);
        expect(counts.instances).toBe(3);
        expect(counts.meshesMergedAway).toBe(3);
        // The shared mesh keeps its own tree; the group has one.
        expect(merged.rays.meshTreeCounts.onTinybvhTrees).toBe(2);
        // A merged hit names its source instance (the scene-copy slot, word 11) and its triangle in that instance's mesh.
        const hits = hitsDown(merged.rays, 4);
        expect(hits.filter((hit) => hit === '-1')).toHaveLength(0);
        expect(hits).toEqual(hitsDown(instanced.rays, 4));
        instanced.rays.dispose();
        merged.rays.dispose();
    });

    it("rewrites a group's triangle flags when it is placed, and when a merged instance's materials change", async () => {
        const { scene, rays, single, frame } = await setUpRow(true);
        // Placed: the shared mesh's tree and the group's range, once each.
        expect(rays.triangleFlagRewrites).toBe(2);
        // A see-through material on a merged instance: its mesh has no tree of its own, so its group's range is rewritten.
        scene.setMaterials(single[1], [scene.createMaterial({ blocksLight: false })]);
        frame();
        expect(rays.triangleFlagRewrites).toBe(3);
        rays.dispose();
    });

    it('takes a merged instance that moves out of its group: it is then traced where it moved to, on its own tree', async () => {
        const instanced = await setUpRow(false);
        const merged = await setUpRow(true);
        // The middle one moves 0.25 along z in both scenes.
        const moved = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.25, 1];
        for (const setup of [instanced, merged]) {
            setup.scene.setTransform(setup.single[1], moved);
            await setup.settle();
        }
        const counts = merged.rays.mergedStaticCounts;
        expect(counts.unmerged).toBe(1);
        expect(counts.regroups).toBe(1);
        expect(counts.instances).toBe(2);
        expect(counts.meshesMergedAway).toBe(2);
        const hits = hitsDown(merged.rays, 4);
        expect(hits).toEqual(hitsDown(instanced.rays, 4));
        // The moved one is hit where it moved to: 5 - 0.25 away, not 5.
        expect(hits.slice(3, 6).every((hit) => hit.endsWith('/4.75000'))).toBe(true);
        instanced.rays.dispose();
        merged.rays.dispose();
    });
});
