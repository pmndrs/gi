/**
 * pmndrs/gi#151, the provider half: the radiance cache's surface light lookup
 * (the platform contract's `SurfaceLightLookup`), read by another technique's
 * kernel on a scene the cache has filled.
 *
 * **The scene** (radiance-cache-bounces' furnace, looking level): a floor
 * (y = 0, facing up) and a ceiling (y = 3, facing down), 400 m wide, albedo
 * ρ = 0.5, a black sky, a sun straight down (E = 4) casting no shadow. The
 * camera at y = 1.5 looks along −z, so probes stand on both surfaces and both
 * hold indirect values. With GI-1.2's own second-bounce rays and no cache
 * feedback, a ceiling cell's indirect light is ρ × the floor's direct light,
 * ρ² E / π = 0.3183, and a floor cell's is ρ × the ceiling's direct light, 0;
 * the floor's direct light is ρ E / π = 0.6366.
 *
 * **The reader** is a small technique of this page's (`SurfaceLightReader`),
 * stacked on the cache with `gi.setSurfaceLightSource`. In its `prepare`
 * (after the cache's, as the platform orders them) it takes
 * `context.surfaceLight` and builds its own kernel through the platform's
 * kernel builder: `code(2)` in its WGSL, `{ entries }` as its group 2, the
 * bind group from `createBindGroup`. Its kernel calls `giSurfaceLight` per
 * point and writes the answers. It is never the cache's own pass.
 *
 * After 300 frames, with no frame in between, the page:
 * 1. picks known surface points: the hits of the cache's latest probe rays
 *    (cells the cache made), up to 512 on the ceiling and 512 on the floor,
 *    each with its ray's direction, longer than its tile (the lookup's key is
 *    a long ray's, register D24); plus three points no cell can hold (in the
 *    air at y = 50; the ceiling and the floor reached from the side no ray
 *    comes from);
 * 2. sets the decay stamps of 16 of the ceiling points' tiles 20 frames back;
 * 3. runs the reader's kernel, then reads the answers, those 16 stamps, the
 *    hash slots, the constants and every cell value the points need;
 * 4. runs the cache's own full lookup (`worldCacheLookup`, direct plus
 *    indirect) over the same points, for contrast.
 *
 * Checks (written before the first run):
 * - **The cache's own indirect values:** for each point the CPU finds its
 *   cell in the read-back hash slots (the CPU port's descriptor), takes the
 *   filtered indirect value as `HashGridCache_FilteredRadianceIndirect` does
 *   (`hashGridCacheFilteredRadiance`) and expects weight 1 and that value
 *   divided by its count where the count is above 0, weight 0 and 0 where the
 *   tile is missing or holds no indirect sample. Every point agrees within
 *   1e-4 (relative, 1e-6 absolute), allowing at most 1% that disagree (the
 *   CPU's f64 descriptor and the GPU's f32 one can key a point on a rounding
 *   boundary differently; radiance-cache-hash-grid's section 2); at least 200
 *   ceiling and 200 floor points have weight 1.
 * - **No cell, weight 0:** the three points answer exactly (0, 0, 0, 0).
 * - **Indirect only:** the floor points' mean is under 5% of the full
 *   lookup's there (which carries the direct 0.6366); the ceiling points'
 *   mean is within 10% of 0.3183.
 * - **The lookup keeps the cells it reads:** the 16 stamps read the frame
 *   index of the cache's constants afterwards.
 * - **The limits:** the lookup's `maxStorageBufferBindingSize` is within the
 *   device's (the cache bound the same buffers).
 * - No device errors.
 *
 * Correctness only, nothing timed. Through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "151 radiance-cache-surface-light" -- node tools/gpu/run.ts --filter radiance-cache-surface-light`.
 */

import type { LightDescriptor } from '../../../../packages/core/src/platform/contract/scene.ts';
import type { Vec3 } from '../../../../packages/core/src/platform/contract/math.ts';
import type { SurfaceLightLookup } from '../../../../packages/core/src/platform/contract/surface-light.ts';
import type { GITechnique, TechniqueContext, TechniqueFrame } from '../../../../packages/core/src/platform/contract/technique.ts';
import type { ComputeKernel } from '../../../../packages/core/src/platform/contract/wgsl.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { halfBitsToFloat, unpackHalf3 } from '../../../../packages/cache/src/capsaicin-math.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import type { HashGridCacheCapacity } from '../../../../packages/cache/src/world-cache/capacity.ts';
import { hashGridCacheCellIndex, hashGridCacheFilteredRadiance, hashGridCacheGetDesc, type CellValue } from '../../../../packages/cache/src/world-cache/hash-grid-cpu.ts';
import { HASH_GRID_CACHE_GROUP_ENTRIES, HASH_GRID_CONSTANTS_BYTES, HASH_GRID_CONSTANTS_WORD } from '../../../../packages/cache/src/world-cache/hash-grid-wgsl.ts';
import { WORLD_CACHE_PROBE_RAY_BYTES, WORLD_CACHE_PROBE_RAYS_HEADER_BYTES } from '../../../../packages/cache/src/world-cache/world-cache.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

const WIDTH = 1280;
const HEIGHT = 720;
const FRAMES = 300;
const FURNACE = { halfWidth: 200, ceilingY: 3, albedo: 0.5, sunIntensity: 4 } as const;
const CAMERA: PageCamera = { position: [0, 1.5, 0], target: [0, 1.5, -10], fovYDeg: 60, near: 0.05, far: 1000 };
const FURNACE_SUN: LightDescriptor = { type: 'directional', direction: [0, -1, 0], color: [1, 1, 1], intensity: FURNACE.sunIntensity, castsShadows: false, label: 'furnace sun' };

const FLOOR_DIRECT = (FURNACE.albedo * FURNACE.sunIntensity) / Math.PI;
/** ρ × the floor's direct light: a ceiling cell's indirect light with GI-1.2's two bounces. */
const CEILING_INDIRECT = FURNACE.albedo * FLOOR_DIRECT;

/** Points per surface, at most. */
const POINTS_PER_SURFACE = 512;
/** Points with weight 1 each surface needs for the check to mean something. */
const MIN_KNOWN_POINTS = 200;
/** Tiles whose decay stamp is set back before the lookup, and how far. */
const STAMPED_TILES = 16;
const STAMP_SET_BACK = 20;
/** Agreement with the CPU's reading of the cells. */
const RELATIVE_TOLERANCE = 1e-4;
const ABSOLUTE_TOLERANCE = 1e-6;
const MAX_DISAGREEING_SHARE = 0.01;
/** The floor's indirect light under this share of its full lookup; the ceiling's within this of ρ² E / π. */
const FLOOR_INDIRECT_SHARE = 0.05;
const CEILING_TOLERANCE = 0.1;
/** No ray runs longer: the lookup's key is a long ray's (HASHGRIDCACHE_LOOKUP_HIT_DISTANCE). */
const LOOKUP_HIT_DISTANCE = 3.0e38;

const f32 = Math.fround;
const round = (value: number, digits = 4): number => Number(value.toFixed(digits));

/** One point to look up: where, the surface's normal there, and the arriving ray's direction. */
interface SurfacePoint {
    readonly surface: 'ceiling' | 'floor' | 'no cell';
    readonly position: Vec3;
    readonly normal: Vec3;
    readonly direction: Vec3;
}

/** Floats per point in the reader's input: position, normal, direction, each a vec4f. */
const POINT_FLOATS = 12;

/** The reader's group 1: its points and answers. */
const READER_IO_GROUP: GPUBindGroupLayoutDescriptor = {
    label: 'radiance-cache-surface-light reader io',
    entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
};
const READER_WORKGROUP_SIZE = 64;
/** The group the reader binds the lookup in (its second own group). */
const LOOKUP_GROUP = 2;

/** A kernel calling `lookupFunction` once per point, the lookup's code (declaring group 2) before it. */
function readerWgsl(lookupCode: string, lookupFunction: 'giSurfaceLight' | 'worldCacheLookup'): string {
    return /* wgsl */ `
${lookupCode}

struct PageSurfacePoint {
    position: vec4f,
    normal: vec4f,
    direction: vec4f,
}
@group(1) @binding(0) var<storage, read> page_points: array<PageSurfacePoint>;
@group(1) @binding(1) var<storage, read_write> page_answers: array<vec4f>;

@compute @workgroup_size(${READER_WORKGROUP_SIZE})
fn pageReadSurfaceLight(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&page_answers)) {
        return;
    }
    let point = page_points[id.x];
    page_answers[id.x] = ${lookupFunction}(point.position.xyz, point.normal.xyz, point.direction.xyz);
}
`;
}

/** A built reader kernel and the lookup group it binds. */
interface ReaderPass {
    readonly kernel: ComputeKernel;
    readonly lookupGroup: GPUBindGroup;
}

/**
 * The consumer: a technique stacked on the cache with `setSurfaceLightSource`
 * that builds its kernel from `context.surfaceLight` in `prepare`, as a real
 * consumer does. It records no frame work; the page dispatches its kernel.
 */
class SurfaceLightReader implements GITechnique {
    readonly id = 'surface-light-reader';
    readonly requirements = { queries: [] };
    readonly settings = {};
    readonly debugViews = [];
    readonly counters = {};
    readonly memoryBytes = 0;
    readonly msPerUnit = undefined;
    private context: TechniqueContext | null = null;
    /** The lookup the kernel was built from, compared with the context's on use. */
    private builtFrom: SurfaceLightLookup | null = null;
    private pass: ReaderPass | null = null;

    get shading(): never {
        throw new Error('the surface light reader has no shading module');
    }

    attach(context: TechniqueContext): void {
        this.context = context;
    }

    async prepare(): Promise<void> {
        const context = this.require();
        const lookup = context.surfaceLight;
        if (!lookup) throw new Error('context.surfaceLight is null after the radiance cache prepared (it should offer the hash grid with useMultibounce)');
        const kernel = await context.kernels.computeKernel({
            label: 'radiance-cache-surface-light reader',
            modules: [],
            code: readerWgsl(lookup.code(LOOKUP_GROUP), 'giSurfaceLight'),
            entryPoint: 'pageReadSurfaceLight',
            // The lookup's entries as the reader's group 2: the builder counts its storage buffers with the reader's.
            ownGroups: [READER_IO_GROUP, { label: 'radiance-cache-surface-light lookup', entries: lookup.entries }],
        });
        this.pass = { kernel, lookupGroup: lookup.createBindGroup(kernel.ownLayouts[LOOKUP_GROUP - 1]) };
        this.builtFrom = lookup;
    }

    encode(_encoder: GPUCommandEncoder, _frame: TechniqueFrame): number {
        return 0;
    }

    /** Records the reader's kernel over `points` into `answers` (one vec4f each). */
    dispatch(encoder: GPUCommandEncoder, points: GPUBuffer, answers: GPUBuffer, count: number): void {
        const context = this.require();
        const pass = this.pass;
        if (!pass || context.surfaceLight !== this.builtFrom) throw new Error('the surface light lookup changed since the reader was prepared');
        runReader(context.device, encoder, pass, points, answers, count);
    }

    resetHistory(): void {}

    dispose(): void {
        this.pass = null;
    }

    private require(): TechniqueContext {
        if (!this.context) throw new Error('attach the reader first');
        return this.context;
    }
}

function runReader(device: GPUDevice, encoder: GPUCommandEncoder, reader: ReaderPass, points: GPUBuffer, answers: GPUBuffer, count: number): void {
    const ioGroup = device.createBindGroup({
        label: 'radiance-cache-surface-light reader io',
        layout: reader.kernel.ownLayouts[0],
        entries: [
            { binding: 0, resource: { buffer: points } },
            { binding: 1, resource: { buffer: answers } },
        ],
    });
    const pass = encoder.beginComputePass({ label: 'radiance-cache-surface-light reader' });
    reader.kernel.bind(pass);
    pass.setBindGroup(1, ioGroup);
    pass.setBindGroup(LOOKUP_GROUP, reader.lookupGroup);
    pass.dispatchWorkgroups(Math.ceil(count / READER_WORKGROUP_SIZE));
    pass.end();
}

function quad(platform: GIPlatformImpl, label: string, corners: readonly Vec3[], normal: Vec3): void {
    const scene = platform.scene;
    const mesh = scene.createMesh({ positions: new Float32Array(corners.flat()), normals: new Float32Array([...normal, ...normal, ...normal, ...normal]), indices: new Uint32Array([0, 1, 2, 0, 2, 3]), label });
    const material = scene.createMaterial({ albedo: [FURNACE.albedo, FURNACE.albedo, FURNACE.albedo], label });
    scene.createInstance({ mesh, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], label });
}

async function readRange(device: GPUDevice, source: GPUBuffer, offset: number, byteLength: number): Promise<ArrayBuffer> {
    const size = Math.max(4, Math.ceil(byteLength / 4) * 4);
    const staging = device.createBuffer({ label: 'radiance-cache-surface-light readback', size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder({ label: 'radiance-cache-surface-light readback' });
    encoder.copyBufferToBuffer(source, offset, staging, 0, size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return copy;
}

/** Reads `byteLength` bytes at each of `offsets` of `source`, in one submit: their bytes one after another. */
async function readPieces(device: GPUDevice, source: GPUBuffer, offsets: readonly number[], byteLength: number): Promise<ArrayBuffer> {
    const staging = device.createBuffer({ label: 'radiance-cache-surface-light pieces', size: Math.max(4, offsets.length * byteLength), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder({ label: 'radiance-cache-surface-light pieces' });
    offsets.forEach((offset, index) => encoder.copyBufferToBuffer(source, offset, staging, index * byteLength, byteLength));
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return copy;
}

/** A cell value as the cache stores it: four halves, rgb times the sample count, then the count. */
function unpackCellValue(low: number, high: number): CellValue {
    return [halfBitsToFloat(low & 0xffff), halfBitsToFloat(low >>> 16), halfBitsToFloat(high & 0xffff), halfBitsToFloat(high >>> 16)];
}

/** The cache's constants the CPU's descriptor and filtered readback read. */
interface CacheConstants {
    readonly eyePosition: Vec3;
    readonly frameIndex: number;
    readonly cellSize: number;
    readonly minCellSize: number;
    readonly tileCellRatio: number;
    readonly numBuckets: number;
    readonly numTilesPerBucket: number;
    readonly maxMultibounceSampleCount: number;
    readonly useMultibounce: number;
}

function readConstants(bytes: ArrayBuffer): CacheConstants {
    const words = new Uint32Array(bytes);
    const floats = new Float32Array(bytes);
    const word = HASH_GRID_CONSTANTS_WORD;
    return {
        eyePosition: [floats[word.eyePosition], floats[word.eyePosition + 1], floats[word.eyePosition + 2]],
        frameIndex: words[word.frameIndex],
        cellSize: floats[word.cellSize],
        minCellSize: floats[word.minCellSize],
        tileCellRatio: floats[word.tileCellRatio],
        numBuckets: words[word.numBuckets],
        numTilesPerBucket: words[word.numTilesPerBucket],
        maxMultibounceSampleCount: floats[word.maxMultibounceSampleCount],
        useMultibounce: words[word.useMultibounce],
    };
}

/** Where the CPU finds a point's cell: its tile and finest cell, or null when the tile isn't in the cache. */
interface CpuCell {
    readonly tileIndex: number;
    /** The finest cell, then its coarser levels' (null where a level has no cells). */
    readonly levels: readonly (number | null)[];
}

/** `HashGridCache_FindCell` on the CPU over the read-back hash slots: stops at the bucket's first empty slot. */
function findCell(point: SurfacePoint, constants: CacheConstants, hashSlots: Uint32Array, capacity: HashGridCacheCapacity): CpuCell | null {
    const desc = hashGridCacheGetDesc({ eyePosition: constants.eyePosition, hitPosition: point.position, direction: point.direction, hitDistance: LOOKUP_HIT_DISTANCE }, constants);
    for (let slot = 0; slot < constants.numTilesPerBucket; slot++) {
        const tileIndex = slot + desc.bucketIndex * constants.numTilesPerBucket;
        const hash = hashSlots[tileIndex];
        if (hash === 0) return null;
        if (hash === desc.tileHash) {
            const levels = [0, 1, 2, 3].map((level) => (level === 0 || capacity.sizeTileMip[level] > 0 ? hashGridCacheCellIndex(desc.cellOffset, tileIndex, level, capacity) : null));
            return { tileIndex, levels };
        }
    }
    return null;
}

/** Picks `count` items spread evenly over `items`. */
function spread<T>(items: readonly T[], count: number): T[] {
    if (items.length <= count) return [...items];
    return Array.from({ length: count }, (_, index) => items[Math.floor((index * items.length) / count)]);
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const failures: string[] = [];
    const data: Record<string, unknown> = { frames: FRAMES, expected: { ceilingIndirect: round(CEILING_INDIRECT), floorDirect: round(FLOOR_DIRECT) } };

    // ---- The scene, the cache and the reader stacked on it ----
    const platform = new GIPlatformImpl(device, { label: 'radiance-cache-surface-light' });
    const cache = platform.addTechnique(new RadianceCacheTechnique({ worldCache: 'gi1-hash-grid', useMultibounce: true, secondBounce: 'gi1-rays', cacheFeedback: false }));
    const reader = platform.addTechnique(new SurfaceLightReader());
    platform.setSurfaceLightSource(reader, cache);
    platform.setOutput(cache);
    await platform.prepare();
    const half = FURNACE.halfWidth;
    quad(platform, 'floor', [[-half, 0, half], [half, 0, half], [half, 0, -half], [-half, 0, -half]], [0, 1, 0]);
    quad(platform, 'ceiling', [[-half, FURNACE.ceilingY, -half], [half, FURNACE.ceilingY, -half], [half, FURNACE.ceilingY, half], [-half, FURNACE.ceilingY, half]], [0, -1, 0]);
    platform.scene.createLight(FURNACE_SUN);
    platform.scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: 'radiance-cache-surface-light frame' });
        platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(CAMERA, WIDTH, HEIGHT) });
        screen.encode(encoder, CAMERA);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    frame();
    await platform.rays.whenBuilt();
    frame();
    await device.queue.onSubmittedWorkDone();
    cache.resetHistory();
    for (let index = 0; index < FRAMES; index++) {
        frame();
        if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
    }
    await device.queue.onSubmittedWorkDone();

    const lookup = cache.surfaceLight;
    const grid = cache.worldCache;
    const probes = cache.probes;
    if (!lookup || !grid || !probes) throw new Error(`expected the hash grid's lookup, the grid and the probes after ${FRAMES} frames`);
    const bindingNeed = lookup.limits.maxStorageBufferBindingSize ?? 0;
    if (!(bindingNeed > 0 && bindingNeed <= device.limits.maxStorageBufferBindingSize)) {
        failures.push(`the lookup says it needs maxStorageBufferBindingSize ${bindingNeed}; the device has ${device.limits.maxStorageBufferBindingSize}`);
    }
    data.lookupBindingBytes = bindingNeed;

    // ---- 1. Known surface points: the latest probe rays' hits, longer than their tiles ----
    const { capacity, layout, buffers } = grid;
    const constants = readConstants(await readRange(device, buffers.constants, 0, HASH_GRID_CONSTANTS_BYTES));
    if (constants.useMultibounce !== 1) failures.push(`the cache's use_multibounce is ${constants.useMultibounce}, expected 1`);
    const rayCount = new Uint32Array(await readRange(device, probes.probeRays, 0, 4))[0];
    const rayBytes = await readRange(device, probes.probeRays, 0, WORLD_CACHE_PROBE_RAYS_HEADER_BYTES + rayCount * WORLD_CACHE_PROBE_RAY_BYTES);
    const rayWords = new Uint32Array(rayBytes);
    const rayFloats = new Float32Array(rayBytes);
    const candidates: Record<'ceiling' | 'floor', SurfacePoint[]> = { ceiling: [], floor: [] };
    for (let ray = 0; ray < rayCount; ray++) {
        const base = (WORLD_CACHE_PROBE_RAYS_HEADER_BYTES + ray * WORLD_CACHE_PROBE_RAY_BYTES) / 4;
        const hitT = rayFloats[base + 6];
        if (!(hitT >= 0)) continue;
        // The direction as the cache reads it (halves), the hit as PopulateScreenProbes forms it (in f32).
        const direction = unpackHalf3([rayWords[base + 4], rayWords[base + 5]]);
        const position: Vec3 = [0, 1, 2].map((axis) => f32(rayFloats[base + axis] + f32(hitT * direction[axis]))) as unknown as Vec3;
        const desc = hashGridCacheGetDesc({ eyePosition: constants.eyePosition, hitPosition: position, direction, hitDistance: hitT }, constants);
        // A ray shorter than its tile files its hit under the short-ray key, which the lookup never asks for (register D24).
        if (desc.shortRay !== 0) continue;
        if (Math.abs(position[1] - FURNACE.ceilingY) <= 1e-3) candidates.ceiling.push({ surface: 'ceiling', position, normal: [0, -1, 0], direction });
        else if (Math.abs(position[1]) <= 1e-3) candidates.floor.push({ surface: 'floor', position, normal: [0, 1, 0], direction });
    }
    const noCellPoints: SurfacePoint[] = [
        { surface: 'no cell', position: [0, 50, 0], normal: [0, 1, 0], direction: [0, -1, 0] },
        // The ceiling's top and the floor's underside: no ray arrives from those sides, so no tile has their key.
        { surface: 'no cell', position: [0.3, FURNACE.ceilingY, -5.2], normal: [0, 1, 0], direction: [0, -1, 0] },
        { surface: 'no cell', position: [0.3, 0, -5.2], normal: [0, -1, 0], direction: [0, 1, 0] },
    ];
    const points = [...spread(candidates.ceiling, POINTS_PER_SURFACE), ...spread(candidates.floor, POINTS_PER_SURFACE), ...noCellPoints];
    data.points = { ceiling: Math.min(candidates.ceiling.length, POINTS_PER_SURFACE), floor: Math.min(candidates.floor.length, POINTS_PER_SURFACE), noCell: noCellPoints.length, probeRays: rayCount };

    // ---- The CPU's reading of the cells, from the read-back hash slots ----
    const hashSlots = new Uint32Array(await readRange(device, buffers.tileWords, layout.tileWords.hashBuffer * 4, capacity.numTiles * 4));
    const cells = points.map((point) => findCell(point, constants, hashSlots, capacity));
    const valueIndirect = layout.cellValues.valueIndirectBuffer;
    if (valueIndirect === null) throw new Error('the grid was prepared without its indirect values');
    // Every level of every found cell: the indirect value (8 bytes each), in point order, four levels a point.
    const CELL_VALUE_BYTES = 8;
    const pieceOffsets: number[] = [];
    for (const cell of cells) {
        for (let level = 0; level < 4; level++) {
            const index = cell?.levels[level] ?? null;
            // A level that isn't there reads cell 0, and is ignored below.
            pieceOffsets.push((valueIndirect + (index ?? 0)) * CELL_VALUE_BYTES);
        }
    }
    const pieceWords = new Uint32Array(await readPieces(device, buffers.cellValues, pieceOffsets, CELL_VALUE_BYTES));
    const expected = cells.map((cell, pointIndex): [number, number, number, number] => {
        if (!cell) return [0, 0, 0, 0];
        const levels = [0, 1, 2, 3].map((level) => {
            const word = (pointIndex * 4 + level) * 2;
            return cell.levels[level] === null ? null : unpackCellValue(pieceWords[word], pieceWords[word + 1]);
        });
        const filtered = hashGridCacheFilteredRadiance(levels, constants.maxMultibounceSampleCount).value;
        if (!(filtered[3] > 0)) return [0, 0, 0, 0];
        const count = Math.max(filtered[3], 1);
        return [filtered[0] / count, filtered[1] / count, filtered[2] / count, 1];
    });

    // ---- 2. Stamps set back on some tiles the ceiling points read ----
    const stampedTiles = [...new Set(cells.filter((cell, index) => cell !== null && points[index].surface === 'ceiling').map((cell) => (cell as CpuCell).tileIndex))].slice(0, STAMPED_TILES);
    const setBack = (constants.frameIndex - STAMP_SET_BACK) >>> 0;
    for (const tile of stampedTiles) device.queue.writeBuffer(buffers.tileWords, (layout.tileWords.decayTileBuffer + tile) * 4, Uint32Array.of(setBack));

    // ---- 3. The reader's kernel over the points ----
    const pointData = new Float32Array(points.length * POINT_FLOATS);
    points.forEach((point, index) => {
        pointData.set([...point.position, 0, ...point.normal, 0, ...point.direction, 0], index * POINT_FLOATS);
    });
    const pointBuffer = device.createBuffer({ label: 'radiance-cache-surface-light points', size: pointData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(pointBuffer, 0, pointData);
    const answerBytes = points.length * 16;
    const surfaceAnswers = device.createBuffer({ label: 'radiance-cache-surface-light answers', size: answerBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readerEncoder = device.createCommandEncoder({ label: 'radiance-cache-surface-light reader' });
    reader.dispatch(readerEncoder, pointBuffer, surfaceAnswers, points.length);
    device.queue.submit([readerEncoder.finish()]);
    const surface = new Float32Array(await readRange(device, surfaceAnswers, 0, answerBytes));
    const stamps = new Uint32Array(await readPieces(device, buffers.tileWords, stampedTiles.map((tile) => (layout.tileWords.decayTileBuffer + tile) * 4), 4));

    // ---- 4. The cache's own full lookup (direct plus indirect) over the same points, for contrast ----
    const fullKernel = await platform.kernels.computeKernel({
        label: 'radiance-cache-surface-light full lookup',
        modules: [],
        code: readerWgsl(grid.lookup.code(LOOKUP_GROUP), 'worldCacheLookup'),
        entryPoint: 'pageReadSurfaceLight',
        ownGroups: [READER_IO_GROUP, { entries: HASH_GRID_CACHE_GROUP_ENTRIES }],
    });
    const fullAnswers = device.createBuffer({ label: 'radiance-cache-surface-light full answers', size: answerBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const fullEncoder = device.createCommandEncoder({ label: 'radiance-cache-surface-light full lookup' });
    runReader(device, fullEncoder, { kernel: fullKernel, lookupGroup: grid.lookup.createBindGroup(fullKernel.ownLayouts[LOOKUP_GROUP - 1]) }, pointBuffer, fullAnswers, points.length);
    device.queue.submit([fullEncoder.finish()]);
    const full = new Float32Array(await readRange(device, fullAnswers, 0, answerBytes));

    // ---- Checks ----
    const close = (gpu: number, cpu: number): boolean => Math.abs(gpu - cpu) <= Math.max(ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE * Math.abs(cpu));
    let disagreeing = 0;
    const disagreements: unknown[] = [];
    const known = { ceiling: 0, floor: 0 };
    const sums = { ceiling: 0, floor: 0, floorFull: 0, ceilingFull: 0 };
    points.forEach((point, index) => {
        const answer = Array.from(surface.subarray(index * 4, index * 4 + 4));
        const want = expected[index];
        if (point.surface === 'no cell') {
            if (cells[index] !== null) failures.push(`the CPU found a cell for the no-cell point at ${JSON.stringify(point.position)}`);
            if (answer.some((value) => value !== 0)) failures.push(`the no-cell point at ${JSON.stringify(point.position)} answered ${JSON.stringify(answer)}, expected exactly (0, 0, 0, 0)`);
            return;
        }
        if (!answer.every((value, channel) => close(value, want[channel]))) {
            disagreeing++;
            if (disagreements.length < 5) disagreements.push({ surface: point.surface, position: point.position, gpu: answer.map((value) => round(value, 6)), cpu: want.map((value) => round(value, 6)), cpuFoundTile: cells[index] !== null });
        }
        if (answer[3] === 1) {
            const mean = (answer[0] + answer[1] + answer[2]) / 3;
            const fullMean = (full[index * 4] + full[index * 4 + 1] + full[index * 4 + 2]) / 3;
            known[point.surface]++;
            sums[point.surface] += mean;
            if (point.surface === 'floor') sums.floorFull += fullMean;
            else sums.ceilingFull += fullMean;
        }
    });
    const surfacePoints = points.length - noCellPoints.length;
    if (disagreeing > MAX_DISAGREEING_SHARE * surfacePoints) {
        failures.push(`${disagreeing} of ${surfacePoints} points disagree with the CPU's reading of the cache's indirect values (at most ${MAX_DISAGREEING_SHARE * 100}%): ${JSON.stringify(disagreements)}`);
    }
    for (const name of ['ceiling', 'floor'] as const) {
        if (known[name] < MIN_KNOWN_POINTS) failures.push(`only ${known[name]} ${name} points have weight 1 (at least ${MIN_KNOWN_POINTS})`);
    }
    const ceilingMean = sums.ceiling / Math.max(known.ceiling, 1);
    const floorMean = sums.floor / Math.max(known.floor, 1);
    const floorFullMean = sums.floorFull / Math.max(known.floor, 1);
    const ceilingFullMean = sums.ceilingFull / Math.max(known.ceiling, 1);
    if (!(floorMean < FLOOR_INDIRECT_SHARE * floorFullMean)) {
        failures.push(`the floor points read ${round(floorMean)}, not under ${FLOOR_INDIRECT_SHARE * 100}% of the full lookup's ${round(floorFullMean)} (the direct light in the answer?)`);
    }
    if (!(Math.abs(ceilingMean / CEILING_INDIRECT - 1) <= CEILING_TOLERANCE)) {
        failures.push(`the ceiling points read ${round(ceilingMean)}, expected ${round(CEILING_INDIRECT)} within ${CEILING_TOLERANCE * 100}%`);
    }
    const unstamped = stampedTiles.filter((_, index) => stamps[index] !== constants.frameIndex);
    if (stampedTiles.length < STAMPED_TILES) failures.push(`only ${stampedTiles.length} ceiling tiles to set stamps on`);
    if (unstamped.length > 0) failures.push(`${unstamped.length} of ${stampedTiles.length} tiles the lookup read kept their set-back stamp (expected the frame index ${constants.frameIndex})`);
    data.cells = {
        disagreeing,
        surfacePoints,
        known,
        ceilingMean: round(ceilingMean),
        ceilingOverExpected: round(ceilingMean / CEILING_INDIRECT),
        ceilingFullLookupMean: round(ceilingFullMean),
        floorMean: round(floorMean, 6),
        floorFullLookupMean: round(floorFullMean),
        stampedTiles: stampedTiles.length,
        stampsRefreshed: stampedTiles.length - unstamped.length,
        frameIndex: constants.frameIndex,
    };
    console.log(JSON.stringify(data));

    pointBuffer.destroy();
    surfaceAnswers.destroy();
    fullAnswers.destroy();
    screen.dispose();
    platform.dispose();
    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 && deviceErrors.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data,
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
