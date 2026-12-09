/**
 * EX.2 (pmndrs/gi#107): the world cache's cells in use, as `cache.counters`
 * reports them (read back from the GPU a few frames late, never waited on),
 * against a count of the cache's own table on the CPU, for both backends: the
 * GI-1.2 hash grid and SHaRC. The readback is opt-in (`countCellsInUse`, off
 * by default: pmndrs/gi#169), so the page turns it on.
 *
 * The scene is `two-room` (procedural, no downloads) at 640 × 360. From an
 * empty cache the camera stays `STILL_FRAMES` frames in the lit room (its
 * first bookmark), then moves into the dark room (its third bookmark) for as
 * many frames again. The probe rays of the first view reach little of the
 * second room, so moving there reveals surfaces the cache has no cells for;
 * the first room's cells stay alive meanwhile (the hash grid frees a tile 50
 * frames after its last hit, SHaRC a slot after 64). Then the camera stays in
 * the dark room `EVICTION_FRAMES` frames more, past both limits, so the cells
 * only the lit room's rays reached are freed: the count must fall, and the
 * late count must still match (the frees are counted, not only the inserts).
 *
 * At the end of each view (a checkpoint):
 *
 * 1. **It matches a full count.** The page waits for the GPU and for the
 *    maps already asked for, renders one frame F (which takes a copy of its
 *    count, a buffer of the pool being free by then), reads the whole table
 *    back and counts it on the CPU: the hash grid's occupied hash slots (live
 *    tiles) times its cells per tile, SHaRC's non-zero keys. Frame F + 1 then
 *    maps F's copy, and `cellsInUse` must land with frame F's number and that
 *    count exactly, and `cache.counters['world cache cells in use']` with it.
 * 2. **It rises with what the camera reveals.** The second view's count
 *    (the full one and the late one) is at least `RISE_FACTOR` times the
 *    first's.
 * 3. **It is live and late, not stalled.** Between checkpoints the page
 *    records frames in bursts of `BURST_FRAMES` and waits for the GPU after
 *    each burst, as a host's frames would leave the event loop room between
 *    them (a map can only land then). After every frame it notes the count
 *    when a newer frame's has landed: at least half the bursts must bring
 *    one, each at most `MAX_LAG_FRAMES` behind the frame just recorded and
 *    no larger than the cache's capacity.
 *
 * Correctness only, no timing. On the RTX:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "ex.2 cells in use" -- pnpm test:gpu --filter radiance-cache-cells-in-use --gpu nvidia`.
 */

import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import type { WorldCacheKind } from '../../../../packages/cache/src/settings.ts';
import { HashGridCache } from '../../../../packages/cache/src/world-cache/hash-grid-cache.ts';
import type { LateCount } from '../../../../packages/cache/src/world-cache/late-count-readback.ts';
import { SharcCache } from '../../../../packages/cache/src/world-cache/sharc/sharc-cache.ts';
import type { WorldCache } from '../../../../packages/cache/src/world-cache/world-cache.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { describeScene, loadManifest, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

const WIDTH = 640;
const HEIGHT = 360;
const SCENE = 'two-room';
/** Frames at each view before its checkpoint: under the 50 frames a hash-grid tile lives unhit, so the first room's cells are still there at the second checkpoint. */
const STILL_FRAMES = 30;
/** The second view's count over the first's, at least. */
const RISE_FACTOR = 1.2;
/** Further frames in the dark room: past the 50 frames a hash-grid tile and the 64 a SHaRC slot lives unhit. */
const EVICTION_FRAMES = 72;
/** Frames recorded between waits for the GPU. */
const BURST_FRAMES = 4;
/** The share of the bursts between checkpoints that must bring a newer late count. */
const MIN_LANDED_SHARE = 0.5;
/** How far behind the frame just recorded a landed count may be. */
const MAX_LAG_FRAMES = 8;
/** How long a map of finished GPU work may take to land before the page gives up on it. */
const LANDING_TIMEOUT_MS = 5000;
const BACKENDS: readonly WorldCacheKind[] = ['gi1-hash-grid', 'sharc'];

/** Copies `byteLength` bytes from `offset` of `source` and waits for them (the page's full count; the cache's own readback never waits). */
async function readRange(device: GPUDevice, source: GPUBuffer, offset: number, byteLength: number): Promise<ArrayBuffer> {
    const readback = device.createBuffer({ label: 'cells-in-use full readback', size: byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder({ label: 'cells-in-use full readback' });
    encoder.copyBufferToBuffer(source, offset, readback, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const copy = readback.getMappedRange().slice(0);
    readback.unmap();
    readback.destroy();
    return copy;
}

/** The cells the cache holds right now, counted on the CPU from its whole table (the GPU idle). */
async function countOnCpu(device: GPUDevice, cache: WorldCache): Promise<number> {
    let occupied = 0;
    if (cache instanceof HashGridCache) {
        // A tile is alive while its hash slot holds its checksum (PurgeTiles zeroes it when it frees the tile).
        const slots = new Uint32Array(await readRange(device, cache.buffers.tileWords, cache.layout.tileWords.hashBuffer * 4, cache.capacity.numTiles * 4));
        for (const checksum of slots) if (checksum !== 0) occupied++;
        return occupied * cache.capacity.numCellsPerTile;
    }
    if (cache instanceof SharcCache) {
        // A slot holds a cell while its key is not 0 (SharcResolve zeroes it when it evicts the cell).
        const keys = new Uint32Array(await readRange(device, cache.keys.buffer, cache.keys.offset, cache.entries * 4));
        for (const key of keys) if (key !== 0) occupied++;
        return occupied;
    }
    throw new Error(`no CPU count for world cache ${cache.id}`);
}

/** The cache's room: the hash grid's cells, SHaRC's slots. */
function capacityOf(cache: WorldCache): number {
    if (cache instanceof HashGridCache) return cache.capacity.numCells;
    if (cache instanceof SharcCache) return cache.entries;
    throw new Error(`no capacity for world cache ${cache.id}`);
}

/** Resolves when `ready()` holds, checking every few milliseconds; rejects with `what` after `LANDING_TIMEOUT_MS`. */
async function waitFor(ready: () => boolean, what: string): Promise<void> {
    const start = performance.now();
    while (!ready()) {
        if (performance.now() - start > LANDING_TIMEOUT_MS) throw new Error(`timed out waiting for ${what}`);
        await new Promise((resolve) => setTimeout(resolve, 5));
    }
}

function camera(bookmark: { position: readonly number[]; target: readonly number[]; fovYDeg: number }): PageCamera {
    const vector = (values: readonly number[]): [number, number, number] => [values[0], values[1], values[2]];
    return { position: vector(bookmark.position), target: vector(bookmark.target), fovYDeg: bookmark.fovYDeg, near: 0.05, far: 100 };
}

interface Checkpoint {
    /** The platform frame whose count is compared. */
    readonly frame: number;
    /** The full count on the CPU at the end of that frame. */
    readonly cpuCells: number;
    /** What landed through the late readback for that frame, and what `cache.counters` said then. */
    readonly lateCells: number | null;
    readonly lateFrame: number | null;
    readonly counterCells: number | null;
}

interface BackendReport {
    readonly capacity: number;
    readonly firstView: Checkpoint;
    readonly secondView: Checkpoint;
    /** In the dark room again, after the lit room's own cells went unhit long enough to be freed. */
    readonly afterEvictions: Checkpoint;
    /** The second view's full count over the first's. */
    readonly rise: number;
    /** Newer late counts that landed between checkpoints, over the bursts of frames there. */
    readonly landed: number;
    readonly bursts: number;
    /** The most frames a landed count was behind the frame just recorded. */
    readonly mostLagFrames: number;
    /** A few of the landed counts in order (frame and cells), for the record. */
    readonly samples: readonly LateCount[];
}

async function runBackend(device: GPUDevice, backend: WorldCacheKind, fail: (message: string) => void): Promise<BackendReport> {
    const manifest = loadManifest(SCENE);
    const views = [camera(manifest.cameras[0]), camera(manifest.cameras[2])];
    const platform = new GIPlatformImpl(device, { label: `cells-in-use ${backend}` });
    // The count is an opt-in readback (off by default: SPEC's no readback frame after frame).
    const technique = platform.addTechnique(new RadianceCacheTechnique({ worldCache: backend, countCellsInUse: true }));
    platform.setOutput(technique);
    await platform.prepare();
    describeScene(platform, manifest);
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    const label = `${backend}`;

    /** Renders and submits one frame from `view`; returns the platform's frame number. */
    const frame = (view: PageCamera): number => {
        const input: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(view, WIDTH, HEIGHT) };
        const encoder = device.createCommandEncoder({ label: `cells-in-use ${backend}` });
        platform.encode(encoder, input);
        screen.encode(encoder, view);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
        return platform.stats.frame;
    };
    const cache = (): WorldCache => {
        const current = technique.worldCacheBackend;
        if (!current) throw new Error(`${label}: no world cache after prepare`);
        return current;
    };

    let landed = 0;
    let bursts = 0;
    let mostLagFrames = 0;
    const samples: LateCount[] = [];
    /** The frame of the newest count seen so far (frame numbers only grow within a run). */
    let lastSeenFrame = -1;
    /** After frame `recorded` between checkpoints: notes a count from a newer frame than the last one seen. */
    const observe = (recorded: number): void => {
        const latest = cache().cellsInUse ?? null;
        if (!latest || latest.frame <= lastSeenFrame) return;
        lastSeenFrame = latest.frame;
        landed++;
        mostLagFrames = Math.max(mostLagFrames, recorded - latest.frame);
        if (samples.length < 12) samples.push(latest);
        if (recorded - latest.frame > MAX_LAG_FRAMES) fail(`${label}: the count of frame ${latest.frame} landed only at frame ${recorded}`);
        if (latest.value > capacityOf(cache())) fail(`${label}: frame ${latest.frame} reports ${latest.value} cells in use, more than the cache's ${capacityOf(cache())}`);
    };

    /** The checkpoint of the text above (1). */
    const checkpoint = async (view: PageCamera, name: string): Promise<Checkpoint> => {
        // Every map asked for so far lands (their frames are done), so a buffer of the pool is free for frame F.
        await device.queue.onSubmittedWorkDone();
        await new Promise((resolve) => setTimeout(resolve, 50));
        const counted = frame(view);
        await device.queue.onSubmittedWorkDone();
        const cpuCells = await countOnCpu(device, cache());
        // Frame F + 1 maps F's copy.
        frame(view);
        await device.queue.onSubmittedWorkDone();
        try {
            await waitFor(() => (cache().cellsInUse?.frame ?? -1) === counted, `${label} ${name}: the late count of frame ${counted}`);
        } catch (error) {
            fail(error instanceof Error ? error.message : String(error));
        }
        const late = cache().cellsInUse ?? null;
        const counterCells = technique.counters['world cache cells in use'] ?? null;
        if (late && late.frame === counted) {
            if (late.value !== cpuCells) fail(`${label} ${name}: the late count of frame ${counted} is ${late.value} cells, the full count ${cpuCells}`);
            if (counterCells !== late.value) fail(`${label} ${name}: cache.counters says ${String(counterCells)} cells in use, cellsInUse ${late.value}`);
        }
        console.info(`${label} ${name}: frame ${counted}, ${cpuCells} cells on the CPU, ${String(late?.value)} late (frame ${String(late?.frame)})`);
        lastSeenFrame = Math.max(lastSeenFrame, late?.frame ?? -1);
        return { frame: counted, cpuCells, lateCells: late?.value ?? null, lateFrame: late?.frame ?? null, counterCells };
    };

    try {
        // A frame places the scene; then the mesh trees, and the counted frames with them, from an empty cache.
        frame(views[0]);
        await platform.rays.whenBuilt();
        technique.resetHistory();
        const run = async (view: PageCamera, frames: number): Promise<void> => {
            for (let index = 0; index < frames; index++) {
                const recorded = frame(view);
                // The readback's maps can land only while the page waits, as between a host's frames.
                if (index % BURST_FRAMES === BURST_FRAMES - 1) {
                    await device.queue.onSubmittedWorkDone();
                    bursts++;
                }
                observe(recorded);
            }
        };
        await run(views[0], STILL_FRAMES);
        const firstView = await checkpoint(views[0], 'lit room');
        await run(views[1], STILL_FRAMES);
        const secondView = await checkpoint(views[1], 'dark room');
        await run(views[1], EVICTION_FRAMES);
        const afterEvictions = await checkpoint(views[1], 'after evictions');

        const rise = secondView.cpuCells / Math.max(firstView.cpuCells, 1);
        if (firstView.cpuCells === 0) fail(`${label}: no cells in use after ${STILL_FRAMES} frames in the lit room`);
        if (rise < RISE_FACTOR) fail(`${label}: moving into the dark room took the cells in use from ${firstView.cpuCells} to ${secondView.cpuCells}, under ${RISE_FACTOR} times`);
        if (firstView.lateCells !== null && secondView.lateCells !== null && secondView.lateCells < RISE_FACTOR * firstView.lateCells) {
            fail(`${label}: the late count went from ${firstView.lateCells} to ${secondView.lateCells}, under ${RISE_FACTOR} times`);
        }
        if (afterEvictions.cpuCells >= secondView.cpuCells) fail(`${label}: ${EVICTION_FRAMES} more frames in the dark room left ${afterEvictions.cpuCells} cells in use, not fewer than ${secondView.cpuCells}: nothing was freed`);
        if (landed < MIN_LANDED_SHARE * bursts) fail(`${label}: only ${landed} newer late counts landed over ${bursts} bursts of frames`);
        return { capacity: capacityOf(cache()), firstView, secondView, afterEvictions, rise: Number(rise.toFixed(3)), landed, bursts, mostLagFrames, samples };
    } finally {
        screen.dispose();
        platform.dispose();
        await device.queue.onSubmittedWorkDone();
    }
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
    const fail = (message: string): void => {
        failures.push(message);
    };
    const backends: Record<string, BackendReport> = {};
    for (const backend of BACKENDS) backends[backend] = await runBackend(device, backend, fail);
    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 ? 'pass' : 'fail',
        message: failures.join('; '),
        data: { scene: SCENE, width: WIDTH, height: HEIGHT, stillFrames: STILL_FRAMES, riseFactor: RISE_FACTOR, backends },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
