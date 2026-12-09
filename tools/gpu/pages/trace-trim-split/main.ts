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
import { FrameProbe, type FrameCalls } from '../trace-bench/frame-probe.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';

const env = import.meta.env as Record<string, unknown>;
const SCENE_ID = typeof env.VITE_DDGI_SCENES === 'string' && env.VITE_DDGI_SCENES !== '' ? env.VITE_DDGI_SCENES.split(',')[0].trim() : 'sponza';

/** Probes a frame, as trace-trim-cost. */
const UNITS = 64;
const FRAMES_AFTER_SETTLE = 20;
const MAX_FRAMES = 1200;
const EXPERIMENT_REPEATS = 5;
const NANOSECONDS_PER_MILLISECOND = 1e6;
const MEGABYTE = 1_000_000;

type TrimKind = 'vertex' | 'node' | 'triangle';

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
