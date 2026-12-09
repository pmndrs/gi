/**
 * A frame's costs, seen from outside the production code (pmndrs/gi#21,
 * PR #225; reused for #244): wraps the device's prototypes so each frame's
 * costly calls are counted and its GPU work is stamped, with no change to
 * the code under test.
 *
 * - **Calls:** buffers created (count, bytes, the CPU ms `createBuffer` took),
 *   bind groups, pipelines, shader modules, `writeBuffer` bytes, `mapAsync`
 *   calls, buffers destroyed, copies (count, bytes) and submits.
 * - **GPU, by timestamps:** each submit gets an empty timestamped compute
 *   pass in a command buffer before and after its own, so the GPU's time
 *   from the start of the frame's first command buffer to the end of its
 *   last is known (`gpuSpanMs`); each copy of `BRACKETED_COPY_BYTES` or more
 *   is bracketed the same way inside its encoder (`bigCopyGpuMs`).
 *
 * Install it before anything else touches the device: the platform's device
 * view (compile-counter.ts) binds each method at its first use, so a later
 * wrap would miss its calls. One probe per page; `beginFrame` / `endFrame`
 * around each frame.
 *
 * Not a page itself (no index.html). Used by `trace-trim-split` and
 * `trace-merged-statics-cost`.
 */

/** Copies at least this big are bracketed by timestamps (a trim's copies are hundreds of MB; a frame's small copies are not). */
export const BRACKETED_COPY_BYTES = 8 * 1024 * 1024;
/** Timestamps a frame can hold: two per submit, two per bracketed copy. */
const QUERY_CAPACITY = 256;
const NANOSECONDS_PER_MILLISECOND = 1e6;
const MEGABYTE = 1_000_000;

const round = (value: number, digits = 3) => Number(value.toFixed(digits));
const megabytes = (bytes: number) => round(bytes / MEGABYTE, 2);

/** What one frame did, as the wrappers saw it. */
export interface FrameCalls {
    buffersCreated: number;
    bytesCreated: number;
    /** Sizes (MB) of the buffers of `BRACKETED_COPY_BYTES` or more created. */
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
    /** Sizes (MB) of the bracketed copies, in order. */
    bigCopies: number[];
    submits: number;
}

export interface FrameStamps {
    readonly calls: FrameCalls;
    /** GPU ms from the first submit's start stamp to the last submit's end stamp. */
    readonly gpuSpanMs: number;
    /** Sum over submits of each submit's own stamped GPU ms. */
    readonly gpuSubmitsMs: number;
    /** GPU ms of each bracketed copy, in order. */
    readonly bigCopyGpuMs: number[];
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

export class FrameProbe {
    private calls = emptyCalls();
    private readonly querySet: GPUQuerySet;
    private readonly resolveBuffer: GPUBuffer;
    private readonly readback: GPUBuffer;
    private nextQuery = 0;
    /** Query index pairs: [start, end] for each submit, and for each bracketed copy. */
    private submitPairs: [number, number][] = [];
    private copyPairs: [number, number][] = [];
    /** Off while the probe submits its own resolve, and between frames. */
    private active = false;

    constructor(private readonly device: GPUDevice) {
        this.querySet = device.createQuerySet({ label: 'frame probe stamps', type: 'timestamp', count: QUERY_CAPACITY });
        this.resolveBuffer = device.createBuffer({ label: 'frame probe resolve', size: QUERY_CAPACITY * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.readback = device.createBuffer({ label: 'frame probe readback', size: QUERY_CAPACITY * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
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
        const encoder = this.device.createCommandEncoder({ label: 'frame probe stamp' });
        encoder.beginComputePass({ timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: index } }).end();
        return encoder.finish();
    }

    /**
     * Wraps the prototypes, not the device object: the three harness has
     * already put its own pipeline counters on the device object, and code
     * that reaches the device another way still lands on the prototype.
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
    async endFrame(): Promise<FrameStamps> {
        this.active = false;
        const calls = this.calls;
        if (this.nextQuery === 0) return { calls, gpuSpanMs: 0, gpuSubmitsMs: 0, bigCopyGpuMs: [] };
        const encoder = this.device.createCommandEncoder({ label: 'frame probe resolve' });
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
