/**
 * The rays backend's top level since the sibling migration's step D: the
 * scene copy is the instance source of `@pmndrs/bvh`'s `SceneTrees`, whose
 * GPU top level is refit from the scene copy's own table (ray-queries.ts,
 * `INSTANCE_SOURCE_WGSL`), with the CPU top level as the fallback without
 * subgroups. What gets written, when a pass runs and when a new shape is
 * asked for. The fake device runs no compute, so the gather and refit
 * themselves are checked on real GPUs (tools/gpu/pages/tlas-oracle). The
 * top level's own internals are the package's (its top-level-gpu and
 * scene-trees-instance-source tests).
 */

import { BVH_REFIT_STAT, BVH_REFIT_STATS_BYTES, topLevelGatherWgsl } from '@pmndrs/bvh';
import { describe, expect, it } from 'vitest';
import { GILimitError } from '../contract/errors.ts';
import { PlatformKernelBuilder } from '../kernel-builder.ts';
import { DROPPED_PASS, TimestampRing } from '../timing/timestamp-ring.ts';
import { PlatformScene } from '../scene/platform-scene.ts';
import { createFakeGpu, type FakeBuffer, type FakeGpu } from '../scene/testing/fake-gpu.ts';
import { INSTANCE_RECORD_WORDS, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS } from './layout.ts';
import { INSTANCE_SOURCE_WGSL, MESH_REFIT_PASS, PlatformRayQueries, TOP_LEVEL_REFIT_PASS, type RayQueriesTimer } from './ray-queries.ts';

/** The fake GPU plus what the tracer's top level needs: layouts, features, compute passes and a mappable buffer. */
function createGpu(features: string[], limits: Partial<GPUSupportedLimits> = {}): FakeGpu & { compute: { passes: number; mapAsyncCalls: number } } {
    const fake = createFakeGpu(limits);
    const state = { passes: 0, mapAsyncCalls: 0 };
    const device = fake.device as unknown as Record<string, unknown>;
    const createBuffer = device.createBuffer as (descriptor: GPUBufferDescriptor) => FakeBuffer;
    Object.assign(device, {
        features: new Set(features),
        createBindGroupLayout: (descriptor: GPUBindGroupLayoutDescriptor) => ({ descriptor }),
        createPipelineLayout: (descriptor: GPUPipelineLayoutDescriptor) => ({ descriptor }),
        // Readbacks are counted, and never resolve here: the fake device has no GPU to wait for.
        createBuffer: (descriptor: GPUBufferDescriptor) =>
            Object.assign(createBuffer(descriptor), {
                mapAsync: () => {
                    state.mapAsyncCalls++;
                    return new Promise(() => {});
                },
            }),
    });
    Object.assign(device.limits as object, { maxComputeWorkgroupsPerDimension: 65535, maxBindGroups: 4 });
    const pass = { setBindGroup() {}, setPipeline() {}, dispatchWorkgroups() {}, end() {} };
    const createEncoder = fake.createEncoder;
    return Object.assign(fake, {
        createEncoder: () =>
            Object.assign(createEncoder(), {
                beginComputePass: () => {
                    state.passes++;
                    return pass;
                },
            }),
        compute: state,
    });
}

function cube(): { positions: Float32Array; indices: Uint32Array } {
    const positions = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1]);
    return { positions, indices: new Uint32Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]) };
}

/** The top level's header as the fake GPU holds it: the trace module's third buffer. */
function topLevelHeader(rays: PlatformRayQueries): Uint32Array {
    const buffer = (rays.module.resources()[2] as GPUBufferBinding).buffer as unknown as FakeBuffer;
    return new Uint32Array(buffer.bytes.buffer, 0, 4);
}

describe('the instance source', () => {
    it("reads the scene copy's records through the scene module, in the gather the package compiles", () => {
        expect(INSTANCE_SOURCE_WGSL).toContain('fn bvhGatherSourceInstance(slot: u32) -> BvhGatherInstance');
        expect(INSTANCE_SOURCE_WGSL).toContain('fn bvhGatherSourceTransform(slot: u32) -> BvhGatherTransform');
        // gi's rule for a traced instance, and the record's mask and mirrored bits.
        expect(INSTANCE_SOURCE_WGSL).toContain('giInstanceContributesToGI(slot)');
        expect(INSTANCE_SOURCE_WGSL).toContain('BVH_GATHER_MASK_ALL');
        expect(INSTANCE_SOURCE_WGSL).toContain('GI_SCENE_INSTANCE_MIRRORED');
        // The rows of inverse(L) from the scene copy, as gi's own gather took them.
        expect(INSTANCE_SOURCE_WGSL).toContain('giInstanceNormalMatrix(slot)');
        // It names only the package's two functions: everything else it uses is the scene module's.
        const declared = [...INSTANCE_SOURCE_WGSL.matchAll(/\bfn (\w+)/g)].map((match) => match[1]);
        expect(declared).toEqual(['bvhGatherSourceInstance', 'bvhGatherSourceTransform']);
        expect(topLevelGatherWgsl(INSTANCE_SOURCE_WGSL)).toContain('fn bvhTopLevelGather(');
    });
});

describe('the rays backend’s top level', () => {
    async function setUp(features: string[], options: { diagnostics?: boolean; limits?: Partial<GPUSupportedLimits> } = {}) {
        const gpu = createGpu(features, options.limits);
        const scene = new PlatformScene(gpu.device);
        // The top level is under test: mesh trees come from tinybvh alone (the fake device can't run the GPU's builds).
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main', diagnostics: options.diagnostics, meshTrees: { gpuFirst: false } });
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        const frame = () => {
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder));
            gpu.submit(encoder);
        };
        return { gpu, scene, rays, frame };
    }

    it('takes the CPU fallback on a device without subgroups', async () => {
        const { rays } = await setUp([]);
        expect(rays.topLevelPath).toBe('cpu');
        expect(rays.topLevelCounters).toBeNull();
        rays.dispose();
    });

    it('refits on the GPU when instances move, and builds a new shape only when one is created', async () => {
        const { gpu, scene, rays, frame } = await setUp(['subgroups']);
        expect(rays.topLevelPath).toBe('gpu-refit');
        const mesh = scene.createMesh(cube());
        const material = scene.createMaterial({});
        const translation = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];
        const first = scene.createInstance({ mesh, materials: [material], transform: translation(0) });
        scene.createInstance({ mesh, materials: [material], transform: translation(3) });
        frame();
        expect(rays.building).toBe(true);
        await rays.whenBuilt();
        frame();
        expect(rays.building).toBe(false);
        expect(rays.topLevelCounters?.['shapes built']).toBe(1);
        expect(rays.topLevelInstanceCount).toBe(2);
        const header = topLevelHeader(rays);
        expect(header[TOP_HEADER_WORD.instanceCount]).toBe(2);
        expect(header[TOP_HEADER_WORD.nodeCount]).toBe(1);

        // Moving: one refit pass, no new shape.
        const passesBefore = gpu.compute.passes;
        const refitsBefore = rays.topLevelCounters?.['refit passes'] ?? 0;
        scene.setTransform(first, translation(-2));
        frame();
        expect(gpu.compute.passes).toBe(passesBefore + 1);
        expect(rays.topLevelCounters?.['refit passes']).toBe(refitsBefore + 1);
        expect(rays.building).toBe(false);
        expect(rays.topLevelCounters?.['shapes built']).toBe(1);

        // Hiding and showing: refits only, since the shape keeps hidden instances.
        scene.setVisible(first, false);
        frame();
        scene.setVisible(first, true);
        frame();
        expect(rays.building).toBe(false);

        // A new instance needs a new shape; it arrives off the frame.
        scene.createInstance({ mesh, materials: [material], transform: translation(6) });
        frame();
        expect(rays.building).toBe(true);
        await rays.whenBuilt();
        frame();
        expect(rays.topLevelCounters?.['shapes built']).toBe(2);
        expect(rays.topLevelInstanceCount).toBe(3);
        expect(topLevelHeader(rays)[TOP_HEADER_WORD.instanceCount]).toBe(3);

        // Nothing changed: no pass at all.
        const idleBefore = gpu.compute.passes;
        frame();
        expect(gpu.compute.passes).toBe(idleBefore);
        // And no readback ever, without diagnostics: hosts are promised none.
        expect(gpu.compute.mapAsyncCalls).toBe(0);
        rays.dispose();
        expect(gpu.buffers.filter((buffer) => buffer.label.includes('top level')).every((buffer) => buffer.destroyed)).toBe(true);
    });

    it('reads the refit stats back only with diagnostics on', async () => {
        const { gpu, scene, rays, frame } = await setUp(['subgroups'], { diagnostics: true });
        const mesh = scene.createMesh(cube());
        const instance = scene.createInstance({ mesh, materials: [scene.createMaterial({})], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] });
        frame();
        await rays.whenBuilt();
        frame();
        scene.setTransform(instance, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1]);
        frame();
        expect(gpu.compute.mapAsyncCalls).toBeGreaterThan(0);
        rays.dispose();
    });

    it('keeps the old shape when a new one cannot be swapped in, reports it once, and goes on refitting', async () => {
        const { gpu, scene, rays, frame } = await setUp(['subgroups']);
        const mesh = scene.createMesh(cube());
        const material = scene.createMaterial({});
        const at = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];
        const first = scene.createInstance({ mesh, materials: [material], transform: at(0) });
        frame();
        await rays.whenBuilt();
        frame();
        expect(rays.topLevelInstanceCount).toBe(1);

        // 300 more instances: the scene copy grows its buffers in this frame, under the normal limit...
        for (let index = 1; index <= 300; index++) scene.createInstance({ mesh, materials: [material], transform: at(index * 2) });
        frame();
        await rays.whenBuilt();
        // ...then the limit drops below what the new shape needs (about 38 KB), so swapping it in fails.
        Object.assign(gpu.device.limits as object, { maxStorageBufferBindingSize: 20_000 });
        expect(() => frame()).toThrow(GILimitError);
        expect(rays.building).toBe(false);
        expect(rays.topLevelInstanceCount).toBe(1);
        expect(topLevelHeader(rays)[TOP_HEADER_WORD.instanceCount]).toBe(1);

        // Later frames don't throw, and moves are still refit on the old shape.
        const passesBefore = gpu.compute.passes;
        scene.setTransform(first, at(-3));
        expect(() => frame()).not.toThrow();
        expect(gpu.compute.passes).toBe(passesBefore + 1);
        expect(() => frame()).not.toThrow();

        // With room again, the next change of the instance set swaps in a shape that covers everything.
        Object.assign(gpu.device.limits as object, { maxStorageBufferBindingSize: 128 * 1024 * 1024 });
        scene.createInstance({ mesh, materials: [material], transform: at(-10) });
        frame();
        await rays.whenBuilt();
        frame();
        expect(rays.topLevelInstanceCount).toBe(302);
        rays.dispose();
    });

    it('warns once about refits that gave up, however often the stats say so, and counts every one', async () => {
        const gpu = createGpu(['subgroups']);
        // Every stats readback reports 3 reads that gave up and one repair.
        const device = gpu.device as unknown as Record<string, unknown>;
        const createBuffer = device.createBuffer as (descriptor: GPUBufferDescriptor) => FakeBuffer;
        device.createBuffer = (descriptor: GPUBufferDescriptor) => {
            const buffer = createBuffer(descriptor);
            if (!(descriptor.label ?? '').endsWith('stats readback')) return buffer;
            const words = new Uint32Array(BVH_REFIT_STATS_BYTES / 4);
            words[BVH_REFIT_STAT.incomplete] = 3;
            words[BVH_REFIT_STAT.repairs] = 1;
            return Object.assign(buffer, { mapAsync: () => Promise.resolve(), getMappedRange: () => words.buffer, unmap: () => {} });
        };
        const warnings: string[] = [];
        const scene = new PlatformScene(gpu.device);
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main', diagnostics: true, warn: (message) => warnings.push(message), meshTrees: { gpuFirst: false } });
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        const frame = () => {
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder));
            gpu.submit(encoder);
        };
        const instance = scene.createInstance({ mesh: scene.createMesh(cube()), materials: [scene.createMaterial({})], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] });
        frame();
        await rays.whenBuilt();
        for (let step = 0; step < 8; step++) {
            scene.setTransform(instance, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, step, 0, 0, 1]);
            frame();
            await Promise.resolve();
        }
        expect(warnings).toEqual([expect.stringMatching(/gave up/)]);
        expect(rays.topLevelCounters?.['refit reads that gave up (diagnostics)']).toBeGreaterThan(3);
        expect(rays.topLevelCounters?.['refit repairs (diagnostics)']).toBeGreaterThan(1);
        rays.dispose();
    });

    it("gives a shape built while a reshaped mesh's new tree is still coming the new geometry's bigger box", async () => {
        const { scene, rays, frame } = await setUp(['subgroups']);
        const material = scene.createMaterial({});
        const at = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];
        const mesh = scene.createMesh(cube());
        scene.createInstance({ mesh, materials: [material], transform: at(0) });
        frame();
        await rays.whenBuilt();
        frame();
        // The mesh becomes four times as tall, and an instance comes in the same frame, so a new shape is asked
        // for before the reshaped mesh's tree can be placed: its box must already cover the new geometry.
        const tall = cube();
        for (let at1 = 1; at1 < tall.positions.length; at1 += 3) tall.positions[at1] *= 4;
        scene.updateMesh(mesh, tall);
        scene.createInstance({ mesh: scene.createMesh(cube()), materials: [material], transform: at(10) });
        frame();
        await rays.whenBuilt();
        frame();
        expect(rays.topLevelInstanceCount).toBe(2);
        // The fake device runs no refit, so the top-level nodes are the shape as built: its root covers y = 4.
        const buffer = (rays.module.resources()[2] as GPUBufferBinding).buffer as unknown as FakeBuffer;
        const words = new Uint32Array(buffer.bytes.buffer);
        const floats = new Float32Array(buffer.bytes.buffer);
        const root = TOP_LEVEL_HEADER_WORDS + words[TOP_HEADER_WORD.instanceCount] * INSTANCE_RECORD_WORDS;
        // Child slot boxes: (min.xyz, index, max.xyz, count) per side, eight words each (layout.ts NODE_WORD).
        const maxY = Math.max(floats[root + 5], floats[root + 8 + 5]);
        expect(maxY).toBeGreaterThanOrEqual(4);
        rays.dispose();
    });

    it('marks a removed mesh absent in the mesh table even when placing another tree fails that frame', async () => {
        // Room for small trees, but not for 48-byte triangle records of the big mesh.
        const { gpu, scene, rays, frame } = await setUp(['subgroups'], { limits: { maxStorageBufferBindingSize: 400_000 } });
        const material = scene.createMaterial({});
        const small = scene.createMesh(cube());
        const instance = scene.createInstance({ mesh: small, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] });
        frame();
        await rays.whenBuilt();
        frame();
        const meshTable = gpu.buffers.filter((buffer) => buffer.label.includes('top level mesh table') && !buffer.destroyed).at(-1);
        const smallSlot = scene.meshSlot(small);
        const rootWord = (table: FakeBuffer) => new Uint32Array(table.bytes.buffer)[smallSlot * 8 + 3];
        if (!meshTable) throw new Error('no mesh table');
        expect(rootWord(meshTable)).not.toBe(0xffffffff);

        // A big mesh whose tree can't be placed, uploaded and built first...
        const triangles = 9000;
        const positions = new Float32Array(triangles * 9).map((_, index) => (index % 97) / 10);
        const big = scene.createMesh({ positions, indices: Uint32Array.from({ length: triangles * 3 }, (_, index) => index) });
        scene.createInstance({ mesh: big, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1] });
        frame();
        await rays.whenBuilt();
        // ...then, in the frame where placing it fails, the small mesh goes away. The trees bring the top level
        // up to date on the trees that are placed, then throw (a GILimitError through the backend).
        scene.destroyInstance(instance);
        scene.destroyMesh(small);
        expect(() => frame()).toThrow(GILimitError);
        const tableAfter = gpu.buffers.filter((buffer) => buffer.label.includes('top level mesh table') && !buffer.destroyed).at(-1);
        if (!tableAfter) throw new Error('no mesh table');
        expect(rootWord(tableAfter)).toBe(0xffffffff);
        rays.dispose();
    });
});

/** The trees inside the backend, for tests that watch or break one call (`SceneTrees` from `@pmndrs/bvh`). */
function treesOf(rays: PlatformRayQueries): Record<'addMesh' | 'setPose', (...args: never[]) => unknown> {
    const trees = (rays as unknown as { trees: Record<'addMesh' | 'setPose', (...args: never[]) => unknown> | null }).trees;
    if (!trees) throw new Error('no trees before prepare');
    return trees;
}

/** A timer on one TimestampRing slot, handing out and taking back queries as GpuTimer does (gpu-timer.ts `computePass`, `dropPass`). */
function ringTimer(): { timer: RayQueriesTimer; passNames: () => readonly string[]; nextFrame: () => void } {
    const ring = new TimestampRing(1, 8);
    const querySet = {} as GPUQuerySet;
    let slot = ring.acquire()!;
    return {
        timer: {
            computePass: (name: string) => {
                const indices = ring.addPass(slot, name);
                return indices && { querySet, beginningOfPassWriteIndex: indices.beginIndex, endOfPassWriteIndex: indices.endIndex };
            },
            dropPass: (writes: GPUComputePassTimestampWrites) => ring.dropPass(slot, (writes.beginningOfPassWriteIndex ?? 0) / 2),
        },
        passNames: () => slot.passNames,
        nextFrame: () => {
            ring.release(slot);
            slot = ring.acquire()!;
        },
    };
}

describe('the rays backend’s frame: timed passes, poses, refused meshes', () => {
    const translation = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];

    it('reserves both platform passes in the order they run, and gives back the ones a frame did not record', async () => {
        const gpu = createGpu(['subgroups']);
        const scene = new PlatformScene(gpu.device);
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main', meshTrees: { gpuFirst: false } });
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        const { timer, passNames, nextFrame } = ringTimer();
        const frame = () => {
            nextFrame();
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder), timer);
            gpu.submit(encoder);
        };
        const instance = scene.createInstance({ mesh: scene.createMesh(cube()), materials: [scene.createMaterial({})], transform: translation(0) });
        frame();
        await rays.whenBuilt();
        frame();
        frame();
        // Nothing moved: both reservations come off the end, so the slot holds nothing.
        expect(passNames()).toEqual([]);
        // A move: the top-level refit is reported; the mesh refit, which no deforming mesh needed, is left out
        // (reserved first, as the GPU runs it first, its two queries stay unused in this frame).
        scene.setTransform(instance, translation(2));
        frame();
        expect(passNames().filter((name) => name !== DROPPED_PASS)).toEqual([TOP_LEVEL_REFIT_PASS]);
        expect(passNames()).not.toContain(MESH_REFIT_PASS);
        frame();
        expect(passNames()).toEqual([]);
        rays.dispose();
    });

    it("hands a deforming mesh's pose again with the scene copy's new vertex buffer, keeping the old one in the frame it grew", async () => {
        const gpu = createGpu(['subgroups']);
        // The deforming refit's pipelines are asked for their layouts (gpu-mesh-refit): give the fake's some.
        const device = gpu.device as unknown as Record<string, (descriptor: GPUComputePipelineDescriptor) => unknown>;
        for (const name of ['createComputePipeline', 'createComputePipelineAsync'] as const) {
            const create = device[name];
            device[name] = (descriptor) => {
                const made = create(descriptor);
                const withLayouts = (pipeline: object) => Object.assign(pipeline, { getBindGroupLayout: () => ({}) });
                return made instanceof Promise ? made.then(withLayouts) : withLayouts(made as object);
            };
        }
        // A small vertex buffer, so one more mesh makes the scene copy replace it.
        const scene = new PlatformScene(gpu.device, { initialCapacities: { vertexWords: 1024 } });
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main', meshTrees: { gpuFirst: false } });
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        const frame = () => {
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder));
            gpu.submit(encoder);
        };
        const material = scene.createMaterial({});
        const sheet = cube();
        const mesh = scene.createMesh({ ...sheet, deforming: true, deformBounds: { min: [-1, -1, -1], max: [2, 2, 2] } });
        scene.createInstance({ mesh, materials: [material], transform: translation(0) });
        frame();
        await rays.whenBuilt();
        frame();
        const trees = treesOf(rays);
        const given: GPUBuffer[] = [];
        const setPose = trees.setPose.bind(trees) as (slot: number, vertices: { positionBuffer: GPUBuffer }) => unknown;
        trees.setPose = ((slot: number, vertices: { positionBuffer: GPUBuffer }) => {
            given.push(vertices.positionBuffer);
            return setPose(slot, vertices);
        }) as never;

        // A pose, and in the same frame a mesh big enough that the vertex buffer grows.
        const before = scene.vertexStorage;
        scene.setDeformedPositions(mesh, sheet.positions.map((value) => value * 1.5));
        const big = new Float32Array(3 * 3 * 400).map((_, index) => (index % 97) / 10);
        scene.createInstance({ mesh: scene.createMesh({ positions: big, indices: Uint32Array.from({ length: 3 * 400 }, (_, index) => index) }), materials: [material], transform: translation(9) });
        frame();
        expect(scene.vertexStorage).not.toBe(before);
        // The frame of the growth: the old buffer, which holds this frame's pose and lives until the next encode.
        expect(given).toEqual([before]);
        // The next frame hands the same pose again with the buffer that holds it now, and then no more.
        frame();
        expect(given).toEqual([before, scene.vertexStorage]);
        frame();
        expect(given).toHaveLength(2);
        rays.dispose();
    });

    it('hands over every queued upload when the trees refuse one mesh, and reports that mesh after the frame', async () => {
        const gpu = createGpu([]);
        const scene = new PlatformScene(gpu.device);
        const rays = new PlatformRayQueries(gpu.device, scene, { buildIn: 'main' });
        const frame = () => {
            const encoder = gpu.createEncoder();
            rays.update(encoder, scene.encode(encoder));
            gpu.submit(encoder);
        };
        const material = scene.createMaterial({});
        // Two uploads before prepare: they wait for the trees.
        const refusedMesh = scene.createMesh(cube());
        scene.createInstance({ mesh: refusedMesh, materials: [material], transform: translation(0) });
        frame();
        scene.createInstance({ mesh: scene.createMesh(cube()), materials: [material], transform: translation(3) });
        frame();
        await rays.prepare(new PlatformKernelBuilder(gpu.device, 'test'), { batches: false });
        const trees = treesOf(rays);
        const addMesh = trees.addMesh.bind(trees) as (geometry: unknown, options: { handle: number }) => unknown;
        const refusedSlot = scene.meshSlot(refusedMesh);
        trees.addMesh = ((geometry: unknown, options: { handle: number }) => {
            if (options.handle === refusedSlot) throw new RangeError('refused by the test');
            return addMesh(geometry, options);
        }) as never;

        expect(() => frame()).toThrow('refused by the test');
        // The other mesh, from the later upload, was handed over and builds.
        await rays.whenBuilt();
        frame();
        expect(rays.meshTreeCounts).toMatchObject({ onTinybvhTrees: 1, waitingForFirstTree: 0 });
        expect(rays.building).toBe(false);
        expect(rays.topLevelInstanceCount).toBe(1);
        rays.dispose();
    });
});

describe('the scene copy’s instanceSetChanged flag', () => {
    it('is set when an instance that contributes to GI is created or destroyed, not when one moves or is hidden', () => {
        const gpu = createGpu(['subgroups']);
        const scene = new PlatformScene(gpu.device);
        const encode = () => scene.encode(gpu.createEncoder()).instanceSetChanged;
        const mesh = scene.createMesh(cube());
        const material = scene.createMaterial({});
        const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
        const instance = scene.createInstance({ mesh, materials: [material], transform: identity });
        expect(encode()).toBe(true);
        scene.setTransform(instance, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1]);
        expect(encode()).toBe(false);
        scene.setVisible(instance, false);
        expect(encode()).toBe(false);
        // An instance that never contributes to GI is never in a shape.
        scene.createInstance({ mesh, materials: [material], transform: identity, contributesToGI: false });
        expect(encode()).toBe(false);
        scene.destroyInstance(instance);
        expect(encode()).toBe(true);
        expect(scene.packGiInstances().slots.length).toBe(0);
        scene.dispose();
    });
});
