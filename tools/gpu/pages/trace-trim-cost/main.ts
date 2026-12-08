/**
 * Issue #21's owed timing (PR #225, the triangle buffer's trim): what the
 * buffer trims cost in the frame they land on, and which frame that is.
 *
 * A mesh added after a load makes the doubling buffers grow (the scene
 * copy's vertex buffer, the trees' node and triangle buffers); once the
 * scene has settled (`BUFFER_TRIM.settledFrames` frames with no mesh placed
 * or removed, buffer-trim.ts) each is packed into a buffer of its exact size
 * by one GPU copy in that frame's encoder, and the old buffer is freed at
 * the update after. On Sponza with one of X3's balls that is about 114 MB of
 * vertices, 193 MB of nodes and 276 MB of triangle records (#225's table).
 *
 * The page loads the scene as the viewer does (`startViewerScene`), adds one
 * ball as `ddgi-memory`'s `VITE_DDGI_MEMORY_ADD_BALL` does (960 triangles,
 * out of every probe's reach), then runs frames one at a time at a small
 * fixed batch (UNITS), each waited for, until the trims have run. Per frame:
 * - **CPU:** the adapter's `update` (its sync, the platform's encode and the
 *   submit), wall ms on the main thread;
 * - **GPU:** submit to `onSubmittedWorkDone`, wall ms. The copies run
 *   between passes, outside every timed pass, so this is the closest per
 *   frame number; it includes the frame's other work and the callback's
 *   delay, so compare a trim frame with the frames before it.
 * Reported: each trim's frame (counted from the ball, and from the last
 * frame that was still building), that frame's and the next frame's CPU and
 * GPU ms, and the median and p90 of the BASELINE_FRAMES frames before.
 *
 * Then a reference: one `copyBufferToBuffer` of each trimmed buffer's
 * in-use bytes, between two empty timed compute passes (the end of the
 * first to the start of the second), COPY_REPEATS times; the median.
 *
 * On commits without the triangle trim (before #225) the triangle rows are
 * absent and its buffer keeps its room.
 *
 * Manual (needs the Sponza download). Run it under the bench lock:
 *   node tools/reference/bench-lock.ts run --cpu-timed --what "trim cost" -- pnpm test:gpu --gpu nvidia --filter trace-trim-cost --json <file>
 */

import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { BUFFER_TRIM } from '../../../../packages/core/src/platform/scene/buffer-trim.ts';
import { assert } from '../../client.ts';
import { startViewerScene, yieldToCallbacks, type ViewerScene } from '../ddgi-shared/viewer-scene.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';

const env = import.meta.env as Record<string, unknown>;
const SCENE_ID = typeof env.VITE_DDGI_SCENES === 'string' && env.VITE_DDGI_SCENES !== '' ? env.VITE_DDGI_SCENES.split(',')[0].trim() : 'sponza';

/** Probes a frame: small, so a frame's own GPU work is short beside a copy of hundreds of MB. */
const UNITS = 64;
/** Frames run after the last building frame: past the settle count, with room for a trim that waits a frame. */
const FRAMES_AFTER_SETTLE = 60;
const MAX_FRAMES = 1200;
/** Frames before a trim that make its baseline. */
const BASELINE_FRAMES = 30;
const COPY_REPEATS = 7;
const COPY_WARM_UP = 2;
const NANOSECONDS_PER_MILLISECOND = 1e6;
const MEGABYTE = 1_000_000;

type TrimKind = 'vertex' | 'node' | 'triangle';

interface FrameRecord {
    readonly cpuMs: number;
    readonly gpuWallMs: number;
    readonly building: boolean;
    readonly trims: Record<TrimKind, number | null>;
}

/** A UV sphere with three's default `SphereGeometry` segments (32 by 16): 960 triangles, X3's balls (as ddgi-memory builds it). */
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
            // The pole rows' quads collapse to one triangle each, as three's do.
            if (row !== 0) indices.push(vertex(row, column + 1), vertex(row, column), vertex(row + 1, column + 1));
            if (row !== heightSegments - 1) indices.push(vertex(row, column), vertex(row + 1, column), vertex(row + 1, column + 1));
        }
    }
    return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
}

/** The trim counters now; the triangle trim's is null on commits without it. */
function trimCounts(scene: ViewerScene): Record<TrimKind, number | null> {
    const rays = scene.platform.rays as unknown as { nodeTrims: number; triangleTrims?: number };
    return { vertex: scene.platform.sceneCopy.vertexTrims, node: rays.nodeTrims, triangle: rays.triangleTrims ?? null };
}

/** The buffers that trim, and what they hold, in bytes. */
function bufferSizes(scene: ViewerScene): Record<TrimKind, { buffer: number; inUse: number }> {
    const sceneMemory = scene.platform.sceneCopy.memory;
    const treeMemory = scene.platform.rays.memory;
    return {
        vertex: { buffer: sceneMemory.vertexBuffer, inUse: sceneMemory.vertexBytesUsed },
        node: { buffer: treeMemory.nodes, inUse: treeMemory.nodesInUse },
        triangle: { buffer: treeMemory.triangles, inUse: treeMemory.trianglesInUse },
    };
}

function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length === 0 ? Number.NaN : sorted[Math.floor(sorted.length / 2)];
}
function percentile(values: readonly number[], share: number): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length === 0 ? Number.NaN : sorted[Math.min(sorted.length - 1, Math.floor(share * sorted.length))];
}
const round = (value: number, digits = 3) => Number(value.toFixed(digits));
const megabytes = (bytes: number) => round(bytes / MEGABYTE, 2);

/** One copy of `bytes` between two buffers, timed from the end of an empty timed pass to the start of the next; the median of COPY_REPEATS. */
async function referenceCopyMs(device: GPUDevice, bytes: number): Promise<number> {
    const size = Math.ceil(bytes / 4) * 4;
    const source = device.createBuffer({ label: 'trace-trim-cost copy source', size, usage: GPUBufferUsage.COPY_SRC });
    const target = device.createBuffer({ label: 'trace-trim-cost copy target', size, usage: GPUBufferUsage.COPY_DST });
    const querySet = device.createQuerySet({ type: 'timestamp', count: 4 });
    const resolved = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const times: number[] = [];
    try {
        // New buffers are cleared lazily at their first use; do it before timing so no timed copy pays for it.
        const clear = device.createCommandEncoder({ label: 'trace-trim-cost copy clear' });
        clear.copyBufferToBuffer(source, 0, target, 0, size);
        device.queue.submit([clear.finish()]);
        await device.queue.onSubmittedWorkDone();
        for (let repeat = 0; repeat < COPY_WARM_UP + COPY_REPEATS; repeat++) {
            const encoder = device.createCommandEncoder({ label: 'trace-trim-cost copy' });
            encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } }).end();
            encoder.copyBufferToBuffer(source, 0, target, 0, size);
            encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } }).end();
            encoder.resolveQuerySet(querySet, 0, 4, resolved, 0);
            encoder.copyBufferToBuffer(resolved, 0, readback, 0, 32);
            device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            const stamps = new BigUint64Array(readback.getMappedRange().slice(0));
            readback.unmap();
            if (repeat >= COPY_WARM_UP && stamps[2] > stamps[1]) times.push(Number(stamps[2] - stamps[1]) / NANOSECONDS_PER_MILLISECOND);
        }
    } finally {
        source.destroy();
        target.destroy();
        querySet.destroy();
        resolved.destroy();
        readback.destroy();
    }
    return median(times);
}

await runThreePage(async ({ device, data, log: logLine }) => {
    const log = (line: string): void => {
        logLine(line);
        console.log(line);
    };
    assert(device.features.has('timestamp-query'), 'this page times copies and needs timestamp-query');
    const manifest = loadAllManifests().find((entry) => entry.id === SCENE_ID);
    assert(manifest, `no manifest ${SCENE_ID}`);
    data.scene = SCENE_ID;
    data.userAgent = navigator.userAgent;
    data.browserVersion = await fullBrowserVersion();
    const scene = await startViewerScene(device, manifest, { gpuTiming: false, label: `${SCENE_ID} trim cost` });
    try {
        const platform = scene.platform;
        // A few quiet frames first, so the load's own work is behind us.
        for (let frame = 0; frame < 10; frame++) {
            scene.frame({ units: UNITS });
            await device.queue.onSubmittedWorkDone();
        }
        const loaded = bufferSizes(scene);
        const material = platform.scene.createMaterial({ albedo: [0.8, 0.2, 0.2], label: 'trim-cost ball' });
        const mesh = platform.scene.createMesh({ ...ball(0.2), label: 'trim-cost ball' });
        platform.scene.createInstance({ mesh, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1000, 0, 1] });

        const frames: FrameRecord[] = [];
        let lastBuilding = 0;
        let grown: ReturnType<typeof bufferSizes> | null = null;
        for (let index = 0; index < MAX_FRAMES; index++) {
            const started = performance.now();
            scene.frame({ units: UNITS });
            const submitted = performance.now();
            await device.queue.onSubmittedWorkDone();
            const done = performance.now();
            const building = platform.rays.building;
            if (building) lastBuilding = index;
            frames.push({ cpuMs: submitted - started, gpuWallMs: done - submitted, building, trims: trimCounts(scene) });
            if (!building && grown === null) grown = bufferSizes(scene);
            await yieldToCallbacks();
            if (!building && index - lastBuilding > BUFFER_TRIM.settledFrames + FRAMES_AFTER_SETTLE) break;
        }
        const settled = bufferSizes(scene);

        const kinds: TrimKind[] = ['vertex', 'node', 'triangle'];
        const trimFrames = new Set<number>();
        const firstTrim = new Map<TrimKind, number>();
        for (const kind of kinds) {
            for (let index = 1; index < frames.length; index++) {
                const now = frames[index].trims[kind];
                const before = frames[index - 1].trims[kind];
                if (now !== null && before !== null && now > before) {
                    trimFrames.add(index);
                    if (!firstTrim.has(kind)) firstTrim.set(kind, index);
                }
            }
        }
        const trims: Record<string, unknown> = {};
        for (const kind of kinds) {
            const index = firstTrim.get(kind);
            if (index === undefined) {
                trims[kind] = null;
                continue;
            }
            // The frames just before, leaving out any other trim's frame.
            const baseline: FrameRecord[] = [];
            for (let before = Math.max(0, index - BASELINE_FRAMES); before < index; before++) if (!trimFrames.has(before)) baseline.push(frames[before]);
            const next = frames[index + 1];
            const entry = {
                frameFromBall: index,
                frameFromLastBuilding: index - lastBuilding,
                sameFrameAs: kinds.filter((other) => other !== kind && firstTrim.get(other) === index),
                cpuMs: round(frames[index].cpuMs),
                gpuWallMs: round(frames[index].gpuWallMs),
                nextFrameCpuMs: next ? round(next.cpuMs) : null,
                nextFrameGpuWallMs: next ? round(next.gpuWallMs) : null,
                baselineCpuMsMedian: round(median(baseline.map((frame) => frame.cpuMs))),
                baselineCpuMsP90: round(percentile(baseline.map((frame) => frame.cpuMs), 0.9)),
                baselineGpuWallMsMedian: round(median(baseline.map((frame) => frame.gpuWallMs))),
                baselineGpuWallMsP90: round(percentile(baseline.map((frame) => frame.gpuWallMs), 0.9)),
            };
            trims[kind] = entry;
            log(
                `${kind} trim at frame ${entry.frameFromBall} after the ball (${entry.frameFromLastBuilding} after the last building frame${entry.sameFrameAs.length > 0 ? `; same frame as ${entry.sameFrameAs.join(', ')}` : ''}): ` +
                    `CPU ${entry.cpuMs} ms, GPU (submit to done) ${entry.gpuWallMs} ms; next frame ${entry.nextFrameCpuMs} / ${entry.nextFrameGpuWallMs} ms; ` +
                    `the ${baseline.length} frames before: CPU median ${entry.baselineCpuMsMedian} (p90 ${entry.baselineCpuMsP90}), GPU median ${entry.baselineGpuWallMsMedian} (p90 ${entry.baselineGpuWallMsP90})`,
            );
        }

        const copies: Record<string, unknown> = {};
        // Two rounds over the kinds, the first discarded: on the Intel UHD the first kind timed read up to 6x slow, whichever it was.
        const firstRound = new Map<TrimKind, number>();
        for (const kind of kinds) firstRound.set(kind, await referenceCopyMs(device, settled[kind].inUse));
        data.copiesFirstRoundMs = Object.fromEntries([...firstRound].map(([kind, ms]) => [kind, round(ms)]));
        for (const kind of kinds) {
            const bytes = settled[kind].inUse;
            const ms = await referenceCopyMs(device, bytes);
            copies[kind] = { megabytes: megabytes(bytes), ms: round(ms), gigabytesPerSecond: round(bytes / MEGABYTE / 1000 / (ms / 1000), 1) };
            log(`reference copy of the ${kind} buffer's ${megabytes(bytes)} MB in use: ${round(ms)} ms (timestamps, median of ${COPY_REPEATS})`);
        }

        const sizes = (sizesNow: ReturnType<typeof bufferSizes> | null) =>
            sizesNow ? Object.fromEntries(kinds.map((kind) => [kind, { bufferMb: megabytes(sizesNow[kind].buffer), inUseMb: megabytes(sizesNow[kind].inUse) }])) : null;
        Object.assign(data, {
            units: UNITS,
            framesRun: frames.length,
            lastBuildingFrame: lastBuilding,
            settledFramesRule: BUFFER_TRIM.settledFrames,
            hasTriangleTrim: frames[0]?.trims.triangle !== null,
            sizes: { loaded: sizes(loaded), grown: sizes(grown), settled: sizes(settled) },
            trims,
            copies,
            allFramesCpuMsMedian: round(median(frames.map((frame) => frame.cpuMs))),
            allFramesGpuWallMsMedian: round(median(frames.map((frame) => frame.gpuWallMs))),
        });
        for (const kind of kinds) {
            if (kind === 'triangle' && frames[0]?.trims.triangle === null) continue;
            assert(firstTrim.has(kind), `no ${kind} trim within ${frames.length} frames`);
        }
    } finally {
        scene.dispose();
    }
});
