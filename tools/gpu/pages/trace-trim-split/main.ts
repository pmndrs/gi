/**
 * Where the trim frame's time goes (pmndrs/gi#21, PR #225): #235 timed the
 * frame where the doubled buffers are trimmed at 27 ms of submit-to-done
 * against 3-4 ms for a normal frame, while one GPU copy of the same bytes
 * takes about 2 ms. This page splits that frame.
 *
 * Same setup as `trace-trim-cost`: Sponza loaded as the viewer loads it, one
 * 960-triangle ball added, frames one at a time until the trims have run.
 * For every frame the page records, by wrapping the device from outside (no
 * production code changes):
 * - **CPU:** the adapter's `update` wall ms, and the calls it made that can
 *   cost: buffers created (count, bytes), bind groups, pipelines, shader
 *   modules, `writeBuffer` bytes, `mapAsync` calls, buffers destroyed, and
 *   copies (count, bytes);
 * - **GPU, by timestamps:** each submit gets an empty timestamped compute
 *   pass in a command buffer before and after its own, so the GPU's time
 *   from the start of the frame's first command buffer to the end of its
 *   last is known; each copy of 8 MB or more is bracketed the same way
 *   inside its encoder, so the trim copies' own GPU time is known;
 * - **wall:** submit to `onSubmittedWorkDone`, as `trace-trim-cost` reads it.
 *   What the wall has beyond the GPU's own span is time the GPU process (or
 *   the driver, or the OS) spent outside the command buffers.
 *
 * Then four small experiments on buffers of the triangle records' in-use
 * size, each a fresh buffer per repeat unless said, wall and timestamps:
 * - `create`: createBuffer, then an empty timestamped submit;
 * - `create + one whole copy`: as a trim of one contiguous run;
 * - `create + two half copies`: a destination not covered by one copy, which
 *   WebGPU must zero before the first copy (lazy clear);
 * - `reused + one whole copy`: the reference copy (the buffer cleared before).
 *
 * Manual (needs the Sponza download). Under the bench lock:
 *   node tools/reference/bench-lock.ts run --cpu-timed --what "trim split" -- pnpm test:gpu --gpu nvidia --filter trace-trim-split --json <file>
 */

import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { BUFFER_TRIM } from '../../../../packages/core/src/platform/scene/buffer-trim.ts';
import { assert } from '../../client.ts';
import { startViewerScene, yieldToCallbacks, type ViewerScene } from '../ddgi-shared/viewer-scene.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';

const env = import.meta.env as Record<string, unknown>;
const SCENE_ID = typeof env.VITE_DDGI_SCENES === 'string' && env.VITE_DDGI_SCENES !== '' ? env.VITE_DDGI_SCENES.split(',')[0].trim() : 'sponza';

/** Probes a frame, as trace-trim-cost. */
const UNITS = 64;
const FRAMES_AFTER_SETTLE = 20;
const MAX_FRAMES = 1200;
/** Copies at least this big are bracketed by timestamps (the trims' copies are hundreds of MB; a frame's small copies are not). */
const BRACKETED_COPY_BYTES = 8 * 1024 * 1024;
/** Timestamps a frame can hold: two per submit, two per bracketed copy. */
const QUERY_CAPACITY = 256;
const EXPERIMENT_REPEATS = 5;
const NANOSECONDS_PER_MILLISECOND = 1e6;
const MEGABYTE = 1_000_000;

type TrimKind = 'vertex' | 'node' | 'triangle';

/** What one frame did, as the wrappers saw it. */
interface FrameCalls {
    buffersCreated: number;
    bytesCreated: number;
    bigBuffersCreated: number[];
    createBufferCpuMs: number;
    bindGroups: number;
    pipelines: number;
    shaderModules: number;
    writeBufferBytes: number;
    mapAsyncs: number;
    buffersDestroyed: number;
    bytesDestroyed: number;
    copies: number;
    copyBytes: number;
    bigCopies: number[];
    submits: number;
}

interface FrameRecord {
    readonly index: number;
    readonly cpuMs: number;
    readonly wallMs: number;
    /** GPU ms from the first submit's start stamp to the last submit's end stamp. */
    readonly gpuSpanMs: number;
    /** Sum over submits of each submit's own stamped GPU ms. */
    readonly gpuSubmitsMs: number;
    /** GPU ms of each bracketed copy, in order. */
    readonly bigCopyGpuMs: number[];
    readonly calls: FrameCalls;
    readonly building: boolean;
    readonly trims: Record<TrimKind, number | null>;
}

function emptyCalls(): FrameCalls {
    return {
        buffersCreated: 0,
        bytesCreated: 0,
        bigBuffersCreated: [],
        createBufferCpuMs: 0,
        bindGroups: 0,
        pipelines: 0,
        shaderModules: 0,
        writeBufferBytes: 0,
        mapAsyncs: 0,
        buffersDestroyed: 0,
        bytesDestroyed: 0,
        copies: 0,
        copyBytes: 0,
        bigCopies: [],
        submits: 0,
    };
}

/** A UV sphere with three's default `SphereGeometry` segments (32 by 16): 960 triangles (as trace-trim-cost builds it). */
function ball(radius: number): { positions: Float32Array; indices: Uint32Array } {
    const widthSegments = 32;
    const heightSegments = 16;
    const positions: number[] = [];
    for (let row = 0; row <= heightSegments; row++) {
        const polar = (row / heightSegments) * Math.PI;
        for (let column = 0; column <= widthSegments; column++) {
            const azimuth = (column / widthSegments) * 2 * Math.PI;
            positions.push(-radius * Math.cos(azimuth) * Math.sin(polar), radius * Math.cos(polar), radius * Math.sin(azimuth) * Math.sin(polar));
        }
    }
    const indices: number[] = [];
    const vertex = (row: number, column: number) => row * (widthSegments + 1) + column;
    for (let row = 0; row < heightSegments; row++) {
        for (let column = 0; column < widthSegments; column++) {
            if (row !== 0) indices.push(vertex(row, column + 1), vertex(row, column), vertex(row + 1, column + 1));
            if (row !== heightSegments - 1) indices.push(vertex(row, column), vertex(row + 1, column), vertex(row + 1, column + 1));
        }
    }
    return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
}

function trimCounts(scene: ViewerScene): Record<TrimKind, number | null> {
    const rays = scene.platform.rays as unknown as { nodeTrims: number; triangleTrims?: number };
    return { vertex: scene.platform.sceneCopy.vertexTrims, node: rays.nodeTrims, triangle: rays.triangleTrims ?? null };
}

const round = (value: number, digits = 3) => Number(value.toFixed(digits));
const megabytes = (bytes: number) => round(bytes / MEGABYTE, 2);
function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length === 0 ? Number.NaN : sorted[Math.floor(sorted.length / 2)];
}

/**
 * Wraps the device so each frame's costly calls are counted and its GPU work
 * stamped. One instance per page; `beginFrame` / `endFrame` around a frame.
 */
class FrameProbe {
    private calls = emptyCalls();
    private readonly querySet: GPUQuerySet;
    private readonly resolveBuffer: GPUBuffer;
    private readonly readback: GPUBuffer;
    private nextQuery = 0;
    /** Query index pairs: [start, end] for each submit, and for each bracketed copy. */
    private submitPairs: [number, number][] = [];
    private copyPairs: [number, number][] = [];
    /** Off while the probe submits its own resolve. */
    private active = false;

    constructor(private readonly device: GPUDevice) {
        this.querySet = device.createQuerySet({ label: 'trim-split stamps', type: 'timestamp', count: QUERY_CAPACITY });
        this.resolveBuffer = device.createBuffer({ label: 'trim-split resolve', size: QUERY_CAPACITY * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.readback = device.createBuffer({ label: 'trim-split readback', size: QUERY_CAPACITY * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        FrameProbe.install(this);
    }

    private takeQueries(): [number, number] | null {
        if (this.nextQuery + 2 > QUERY_CAPACITY) return null;
        const pair: [number, number] = [this.nextQuery, this.nextQuery + 1];
        this.nextQuery += 2;
        return pair;
    }

    /** A command buffer holding one empty compute pass that writes `index` at its start. */
    private stampBuffer(index: number): GPUCommandBuffer {
        const encoder = this.device.createCommandEncoder({ label: 'trim-split stamp' });
        encoder.beginComputePass({ timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: index } }).end();
        return encoder.finish();
    }

    /**
     * Wraps the prototypes, not the device object: the harness has already
     * put its own pipeline counters on the device object, and code that
     * reaches the device another way still lands on the prototype.
     */
    private static install(probe: FrameProbe): void {
        const device = probe.device;
        const devicePrototype = GPUDevice.prototype as unknown as Record<string, (...args: unknown[]) => unknown>;
        const createBuffer = devicePrototype.createBuffer;
        devicePrototype.createBuffer = function (this: GPUDevice, ...args: unknown[]) {
            const started = performance.now();
            const buffer = createBuffer.apply(this, args);
            if (probe.active) {
                const size = (args[0] as GPUBufferDescriptor).size;
                probe.calls.createBufferCpuMs += performance.now() - started;
                probe.calls.buffersCreated++;
                probe.calls.bytesCreated += size;
                if (size >= BRACKETED_COPY_BYTES) probe.calls.bigBuffersCreated.push(megabytes(size));
            }
            return buffer;
        };
        const countOn = (name: string, count: () => void) => {
            const original = devicePrototype[name];
            devicePrototype[name] = function (this: GPUDevice, ...args: unknown[]) {
                if (probe.active) count();
                return original.apply(this, args);
            };
        };
        countOn('createBindGroup', () => probe.calls.bindGroups++);
        for (const name of ['createComputePipeline', 'createComputePipelineAsync', 'createRenderPipeline', 'createRenderPipelineAsync']) countOn(name, () => probe.calls.pipelines++);
        countOn('createShaderModule', () => probe.calls.shaderModules++);
        const queue = device.queue;
        const writeBuffer = queue.writeBuffer.bind(queue) as (...args: unknown[]) => void;
        (queue as unknown as Record<string, unknown>).writeBuffer = (...args: unknown[]) => {
            if (probe.active) {
                const data = args[2] as ArrayBufferView | ArrayBuffer;
                const size = args[4] as number | undefined;
                const elementBytes = ArrayBuffer.isView(data) && 'BYTES_PER_ELEMENT' in data ? (data as unknown as { BYTES_PER_ELEMENT: number }).BYTES_PER_ELEMENT : 1;
                probe.calls.writeBufferBytes += size !== undefined ? size * elementBytes : data.byteLength;
            }
            writeBuffer(...args);
        };
        const submit = queue.submit.bind(queue);
        queue.submit = (commandBuffers: Iterable<GPUCommandBuffer>) => {
            if (!probe.active) return submit(commandBuffers);
            probe.calls.submits++;
            const pair = probe.takeQueries();
            if (!pair) return submit(commandBuffers);
            probe.submitPairs.push(pair);
            return submit([probe.stampBuffer(pair[0]), ...commandBuffers, probe.stampBuffer(pair[1])]);
        };
        const bufferPrototype = GPUBuffer.prototype;
        const mapAsync = bufferPrototype.mapAsync;
        bufferPrototype.mapAsync = function (this: GPUBuffer, ...args: Parameters<GPUBuffer['mapAsync']>) {
            if (probe.active) probe.calls.mapAsyncs++;
            return mapAsync.apply(this, args);
        };
        const destroy = bufferPrototype.destroy;
        bufferPrototype.destroy = function (this: GPUBuffer) {
            if (probe.active) {
                probe.calls.buffersDestroyed++;
                probe.calls.bytesDestroyed += this.size;
            }
            return destroy.apply(this);
        };
        const encoderPrototype = GPUCommandEncoder.prototype;
        const copyBufferToBuffer = encoderPrototype.copyBufferToBuffer as (this: GPUCommandEncoder, ...args: unknown[]) => void;
        (encoderPrototype as unknown as Record<string, unknown>).copyBufferToBuffer = function (this: GPUCommandEncoder, ...args: unknown[]) {
            // Both overloads end with the size (5 arguments: offsets and size; 3: whole buffers, size optional).
            const size = args.length >= 5 ? (args[4] as number | undefined) : (args[2] as number | undefined);
            const bytes = size ?? (args[0] as GPUBuffer).size;
            if (!probe.active) return copyBufferToBuffer.apply(this, args);
            probe.calls.copies++;
            probe.calls.copyBytes += bytes;
            const pair = bytes >= BRACKETED_COPY_BYTES ? probe.takeQueries() : null;
            if (!pair) return copyBufferToBuffer.apply(this, args);
            probe.calls.bigCopies.push(megabytes(bytes));
            probe.copyPairs.push(pair);
            this.beginComputePass({ timestampWrites: { querySet: probe.querySet, endOfPassWriteIndex: pair[0] } }).end();
            copyBufferToBuffer.apply(this, args);
            this.beginComputePass({ timestampWrites: { querySet: probe.querySet, beginningOfPassWriteIndex: pair[1] } }).end();
        };
    }

    beginFrame(): void {
        this.calls = emptyCalls();
        this.nextQuery = 0;
        this.submitPairs = [];
        this.copyPairs = [];
        this.active = true;
    }

    /** Call after the frame's work is done: reads its stamps back. */
    async endFrame(): Promise<{ calls: FrameCalls; gpuSpanMs: number; gpuSubmitsMs: number; bigCopyGpuMs: number[] }> {
        this.active = false;
        const calls = this.calls;
        if (this.nextQuery === 0) return { calls, gpuSpanMs: 0, gpuSubmitsMs: 0, bigCopyGpuMs: [] };
        const encoder = this.device.createCommandEncoder({ label: 'trim-split resolve' });
        encoder.resolveQuerySet(this.querySet, 0, this.nextQuery, this.resolveBuffer, 0);
        encoder.copyBufferToBuffer(this.resolveBuffer, 0, this.readback, 0, this.nextQuery * 8);
        this.device.queue.submit([encoder.finish()]);
        await this.readback.mapAsync(GPUMapMode.READ, 0, this.nextQuery * 8);
        const stamps = new BigUint64Array(this.readback.getMappedRange(0, this.nextQuery * 8).slice(0));
        this.readback.unmap();
        const ms = (from: number, to: number) => (stamps[to] > stamps[from] ? Number(stamps[to] - stamps[from]) / NANOSECONDS_PER_MILLISECOND : 0);
        const first = this.submitPairs[0];
        const last = this.submitPairs[this.submitPairs.length - 1];
        return {
            calls,
            gpuSpanMs: first && last ? ms(first[0], last[1]) : 0,
            gpuSubmitsMs: this.submitPairs.reduce((total, [start, end]) => total + ms(start, end), 0),
            bigCopyGpuMs: this.copyPairs.map(([start, end]) => round(ms(start, end))),
        };
    }
}

/** One experiment: `encode` records its work into a fresh encoder; returns wall (submit to done) and stamped GPU ms, medians of the repeats. */
async function experiment(device: GPUDevice, label: string, prepare: () => { encode: (encoder: GPUCommandEncoder, querySet: GPUQuerySet) => void; done: () => void }) {
    const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    const resolved = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const walls: number[] = [];
    const gpus: number[] = [];
    const cpus: number[] = [];
    try {
        for (let repeat = 0; repeat < EXPERIMENT_REPEATS + 1; repeat++) {
            await device.queue.onSubmittedWorkDone();
            const started = performance.now();
            const { encode, done } = prepare();
            const encoder = device.createCommandEncoder({ label });
            encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 0 } }).end();
            encode(encoder, querySet);
            encoder.beginComputePass({ timestampWrites: { querySet, endOfPassWriteIndex: 1 } }).end();
            encoder.resolveQuerySet(querySet, 0, 2, resolved, 0);
            encoder.copyBufferToBuffer(resolved, 0, readback, 0, 16);
            const submitted = performance.now();
            device.queue.submit([encoder.finish()]);
            await device.queue.onSubmittedWorkDone();
            const finished = performance.now();
            await readback.mapAsync(GPUMapMode.READ);
            const stamps = new BigUint64Array(readback.getMappedRange().slice(0));
            readback.unmap();
            done();
            // The first repeat warms up (pipelines, the queue); it isn't counted.
            if (repeat === 0) continue;
            cpus.push(submitted - started);
            walls.push(finished - submitted);
            gpus.push(stamps[1] > stamps[0] ? Number(stamps[1] - stamps[0]) / NANOSECONDS_PER_MILLISECOND : Number.NaN);
        }
    } finally {
        querySet.destroy();
        resolved.destroy();
        readback.destroy();
    }
    return { cpuMs: round(median(cpus)), wallMs: round(median(walls)), gpuMs: round(median(gpus)), walls: walls.map((value) => round(value)), gpus: gpus.map((value) => round(value)) };
}

await runThreePage(async ({ device, data, pipelines, log: logLine }) => {
    const log = (line: string): void => {
        logLine(line);
        console.log(line);
    };
    assert(device.features.has('timestamp-query'), 'this page needs timestamp-query');
    const manifest = loadAllManifests().find((entry) => entry.id === SCENE_ID);
    assert(manifest, `no manifest ${SCENE_ID}`);
    data.scene = SCENE_ID;
    data.browserVersion = await fullBrowserVersion();
    // Before the scene: the platform's device view (compile-counter.ts) binds each method at its first use, so a later wrap would miss its calls.
    const probe = new FrameProbe(device);
    const scene = await startViewerScene(device, manifest, { gpuTiming: false, label: `${SCENE_ID} trim split` });
    try {
        const platform = scene.platform;
        for (let frame = 0; frame < 10; frame++) {
            scene.frame({ units: UNITS });
            await device.queue.onSubmittedWorkDone();
        }
        const material = platform.scene.createMaterial({ albedo: [0.8, 0.2, 0.2], label: 'trim-split ball' });
        const mesh = platform.scene.createMesh({ ...ball(0.2), label: 'trim-split ball' });
        platform.scene.createInstance({ mesh, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1000, 0, 1] });

        const frames: FrameRecord[] = [];
        let lastBuilding = 0;
        for (let index = 0; index < MAX_FRAMES; index++) {
            probe.beginFrame();
            const pipelinesBefore = pipelines.compute + pipelines.render;
            const started = performance.now();
            scene.frame({ units: UNITS });
            const submitted = performance.now();
            await device.queue.onSubmittedWorkDone();
            const done = performance.now();
            const stamped = await probe.endFrame();
            // The harness counts pipelines made through the device object itself.
            stamped.calls.pipelines += pipelines.compute + pipelines.render - pipelinesBefore;
            const building = platform.rays.building;
            if (building) lastBuilding = index;
            frames.push({ index, cpuMs: submitted - started, wallMs: done - submitted, ...stamped, building, trims: trimCounts(scene) });
            await yieldToCallbacks();
            if (!building && index - lastBuilding > BUFFER_TRIM.settledFrames + FRAMES_AFTER_SETTLE) break;
        }

        // The trim frames, and three ordinary frames before the first, for scale.
        const kinds: TrimKind[] = ['vertex', 'node', 'triangle'];
        const trimFrames = frames.filter((frame, index) => index > 0 && kinds.some((kind) => (frame.trims[kind] ?? 0) > (frames[index - 1].trims[kind] ?? 0)));
        assert(trimFrames.length > 0, 'no trim ran');
        const firstTrim = trimFrames[0].index;
        const shown = [...frames.slice(Math.max(0, firstTrim - 3), firstTrim), ...trimFrames, frames[trimFrames[trimFrames.length - 1].index + 1]].filter((frame) => frame !== undefined);
        const describe = (frame: FrameRecord) => ({
            frame: frame.index,
            trims: kinds.filter((kind) => frame.index > 0 && (frame.trims[kind] ?? 0) > (frames[frame.index - 1].trims[kind] ?? 0)),
            cpuMs: round(frame.cpuMs),
            wallMs: round(frame.wallMs),
            gpuSpanMs: round(frame.gpuSpanMs),
            gpuSubmitsMs: round(frame.gpuSubmitsMs),
            bigCopyGpuMs: frame.bigCopyGpuMs,
            calls: { ...frame.calls, createBufferCpuMs: round(frame.calls.createBufferCpuMs), copyMb: megabytes(frame.calls.copyBytes), bytesCreatedMb: megabytes(frame.calls.bytesCreated), bytesDestroyedMb: megabytes(frame.calls.bytesDestroyed) },
        });
        data.frames = shown.map(describe);
        for (const frame of shown) log(JSON.stringify(describe(frame)));

        // The experiments, on the triangle records' in-use size.
        const bytes = Math.ceil(platform.rays.memory.trianglesInUse / 4) * 4;
        const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const source = device.createBuffer({ label: 'trim-split source', size: bytes, usage });
        const reused = device.createBuffer({ label: 'trim-split reused', size: bytes, usage });
        const clear = device.createCommandEncoder();
        clear.copyBufferToBuffer(source, 0, reused, 0, bytes);
        device.queue.submit([clear.finish()]);
        const half = Math.floor(bytes / 8) * 4;
        const fresh = () => device.createBuffer({ label: 'trim-split fresh', size: bytes, usage });
        const experiments = {
            create: await experiment(device, 'create', () => {
                const target = fresh();
                return { encode: () => undefined, done: () => target.destroy() };
            }),
            createOneWholeCopy: await experiment(device, 'create + one whole copy', () => {
                const target = fresh();
                return { encode: (encoder) => encoder.copyBufferToBuffer(source, 0, target, 0, bytes), done: () => target.destroy() };
            }),
            createTwoHalfCopies: await experiment(device, 'create + two half copies', () => {
                const target = fresh();
                return {
                    encode: (encoder) => {
                        encoder.copyBufferToBuffer(source, 0, target, 0, half);
                        encoder.copyBufferToBuffer(source, half, target, half, bytes - half);
                    },
                    done: () => target.destroy(),
                };
            }),
            reusedOneWholeCopy: await experiment(device, 'reused + one whole copy', () => ({ encode: (encoder) => encoder.copyBufferToBuffer(source, 0, reused, 0, bytes), done: () => undefined })),
            reusedTwoHalfCopies: await experiment(device, 'reused + two half copies', () => ({
                encode: (encoder) => {
                    encoder.copyBufferToBuffer(source, 0, reused, 0, half);
                    encoder.copyBufferToBuffer(source, half, reused, half, bytes - half);
                },
                done: () => undefined,
            })),
        };
        source.destroy();
        reused.destroy();
        data.experimentMb = megabytes(bytes);
        data.experiments = experiments;
        for (const [name, result] of Object.entries(experiments)) log(`${name} (${megabytes(bytes)} MB): CPU ${result.cpuMs} ms, wall ${result.wallMs} ms, GPU ${result.gpuMs} ms; walls ${result.walls.join(' ')}; gpus ${result.gpus.join(' ')}`);
    } finally {
        scene.dispose();
    }
});
