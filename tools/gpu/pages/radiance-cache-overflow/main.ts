/**
 * RC3.2: the world cache's bucket overflow, counted (not timed), on `sponza`
 * (with curtains) and `bistro-exterior` at 1280 × 720 from each scene's first
 * bookmark, the camera still, for 300 frames of the radiance cache.
 *
 * Each frame the hash grid counts the inserts it refused because every slot
 * of their bucket held another tile (register D23), and the page copies that
 * count, the live tiles and the frame's hits (the visibility list) into a
 * buffer it reads once at the end. The page reports the totals; it fails only
 * on errors (a device error, a scene that doesn't load), as the numbers are
 * information for PROGRESS.
 *
 * P6.8 (pmndrs/gi#104) adds the capacity runs: each scene again at smaller
 * capacities (`ALL_CAPACITIES`: the tile slots halved and quartered, as fewer
 * buckets or as deeper ones; picked with `VITE_RC_OVERFLOW_CAPACITIES`) and at 1920 × 1080, where a cell is smaller in
 * the world and the same view needs more tiles. After the 300 still frames
 * the camera turns once on the spot and flies to the scene's other bookmarks
 * (`cameraAt`), which is when a cache takes on the most new tiles while the
 * old ones wait out their 50 frames. Each run reports the refused inserts
 * and live tiles of the still and the moving part, and the cache's bytes.
 *
 * Correctness and counting only, no timing (DECISIONS 2026-11-09). Scenes
 * load through the viewer's loader and the three adapter's scene sync (as a
 * loader only), as `radiance-cache-probes` loads Sponza; its `PageScreen`
 * draws the screen. Bistro's textures fit the 6 GB card beside the 1 GiB cache
 * with `VITE_DDGI_MAX_TEXTURE_SIZE=1024` (T2.17's cap; GI reads only their
 * averages).
 *
 * **Quick and full forms** (2026-12-12, `tools/gpu/page-form.ts`): the full form, RC3.2's 300 still
 * frames, a 180-frame turn and 120-frame flights, took 5 minutes on the RTX 3060 Laptop. The page
 * gates only on errors, so by default it runs a quick form on both scenes with the same path in
 * fewer frames: 60 still, a 60-frame turn and 60-frame flights. The camera then moves 3 times as
 * fast, so more tiles arrive while the old ones wait out their 50 frames and the moving counts are
 * not RC3.2's or P6.8's: quote the full form's (`VITE_RC_OVERFLOW_FULL=1`, or `VITE_GPU_FULL=1`,
 * with `--timeout 3600000`). The `VITE_RC_OVERFLOW_*` subsets work in both forms.
 *
 * Through the lock, on the RTX:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "rc3.2 overflow" -- pnpm test:gpu --filter radiance-cache-overflow --gpu nvidia`.
 */

import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import { HASH_GRID_COUNTER } from '../../../../packages/cache/src/world-cache/capacity.ts';
import { WORLD_CACHE_PROBE_RAY_BYTES, WORLD_CACHE_PROBE_RAYS_HEADER_BYTES } from '../../../../packages/cache/src/world-cache/world-cache.ts';
import { SceneSync } from '../../../../packages/three/src/scene-sync.ts';
import { loadScene } from '../../../../apps/viewer/src/scene/load-scene.ts';
import type { SceneManifest } from '../../../../scenes/src/manifest.ts';
import { platformSkyEnvironment } from '../../../../scenes/src/sky/sky-image.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { pageForm } from '../../page-form.ts';
import { loadManifest, readBuffer, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

const env = import.meta.env as Record<string, unknown>;
const WIDTH = 1280;
const HEIGHT = 720;
/** Quick or full (see the file's comment). */
const FORM = pageForm('VITE_RC_OVERFLOW_FULL');
/** Still frames from the first bookmark (RC3.2's count; quick: 60). */
const FRAMES = FORM === 'full' ? 300 : 60;
/** Frames of the turn on the spot, and of each flight to the next bookmark (P6.8; quick: 60 each). */
const TURN_FRAMES = FORM === 'full' ? 180 : 60;
const FLIGHT_FRAMES = FORM === 'full' ? 120 : 60;

/** A capacity to count at: log2 of the buckets and of the tile slots in each (`hashGridCacheNumBuckets`, `hashGridCacheNumTilesPerBucket`). */
interface Capacity {
    readonly buckets: number;
    readonly slots: number;
}

/**
 * Capsaicin's 2^14 × 16 (262,144 tile slots, about 1 GiB) first, then half and a quarter of its
 * slots, each as fewer buckets of 16 and as the same slots in deeper buckets (a deeper bucket
 * overflows later at the same fill, and costs a longer scan).
 */
const ALL_CAPACITIES: readonly Capacity[] = [
    { buckets: 14, slots: 4 },
    { buckets: 13, slots: 4 },
    { buckets: 12, slots: 5 },
    { buckets: 11, slots: 6 },
    { buckets: 12, slots: 4 },
    { buckets: 11, slots: 5 },
    { buckets: 10, slots: 6 },
];
const ALL_SIZES: readonly (readonly [number, number])[] = [
    [WIDTH, HEIGHT],
    [1920, 1080],
];
const ALL_SCENES = ['sponza', 'bistro-exterior'];

/** A comma-separated list from the environment, or null when it isn't set. */
function listFromEnv(name: string): string[] | null {
    const value = env[name];
    return typeof value === 'string' && value.trim() !== '' ? value.split(',').map((item) => item.trim()) : null;
}

/**
 * Subsets, since every capacity at both sizes on both scenes is over 16,000 frames (more than
 * one run of the page on the RTX laptop): `VITE_RC_OVERFLOW_SCENES=sponza`,
 * `VITE_RC_OVERFLOW_SIZES=720` (the screen's height) and `VITE_RC_OVERFLOW_CAPACITIES=14x4,12x5`
 * (log2 buckets x log2 slots). Unset, the page counts RC3.2's run alone: Capsaicin's capacity at
 * 1280 × 720 on both scenes.
 */
const SCENES = listFromEnv('VITE_RC_OVERFLOW_SCENES') ?? ALL_SCENES;
const sizeNames = listFromEnv('VITE_RC_OVERFLOW_SIZES');
const SIZES = sizeNames ? ALL_SIZES.filter(([, height]) => sizeNames.includes(String(height))) : ALL_SIZES.slice(0, 1);
const capacityNames = listFromEnv('VITE_RC_OVERFLOW_CAPACITIES');
const CAPACITIES = capacityNames ? ALL_CAPACITIES.filter((capacity) => capacityNames.includes(`${capacity.buckets}x${capacity.slots}`)) : ALL_CAPACITIES.slice(0, 1);
/** T2.17: scale model textures down to this side at load; undefined keeps them. */
const MAX_TEXTURE_SIZE = typeof env.VITE_DDGI_MAX_TEXTURE_SIZE === 'string' ? Number(env.VITE_DDGI_MAX_TEXTURE_SIZE) : undefined;

/** Words copied per frame: refused inserts, live tiles, hits inserted. */
const WORDS_PER_FRAME = 3;

interface SceneCounts {
    readonly frames: number;
    readonly refusedInserts: number;
    readonly framesWithOverflow: number;
    readonly mostRefusedInAFrame: number;
    readonly firstFrameWithOverflow: number | null;
    readonly liveTilesAtEnd: number;
    readonly mostLiveTiles: number;
    readonly tileSlots: number;
    readonly meanHitsInserted: number;
    /**
     * The last frame's probe rays that hit a back face within 2 cm (RC3.5 review): the sign of a
     * ray whose origin, rebuilt from the screen's depth, sits under thin geometry at a grazing
     * view (register D17). Some can be real (a thin double-sided leaf); information only.
     */
    readonly probeRays: number;
    readonly backFaceHitsWithin2cm: number;
    readonly backFaceHitsWithin2cmShare: number;
}

/** Refused inserts and live tiles over a span of frames. */
interface SpanCounts {
    readonly frames: number;
    readonly refusedInserts: number;
    readonly framesWithOverflow: number;
    readonly mostRefusedInAFrame: number;
    /** Refused inserts over the hits inserted in the span: the share of hits that got no cell. */
    readonly refusedShare: number;
    readonly mostLiveTiles: number;
    readonly meanHitsInserted: number;
}

/** One capacity at one screen size (P6.8): the still frames, then the turn and the flights. */
interface CapacityRun {
    readonly width: number;
    readonly height: number;
    readonly log2Buckets: number;
    readonly log2SlotsPerBucket: number;
    readonly tileSlots: number;
    /** The hash grid's two buffers (`HashGridCacheBufferLayout.totalBytes`), and the world cache's total with its per-ray lists. */
    readonly hashGridBytes: number;
    readonly worldCacheBytes: number;
    readonly still: SpanCounts;
    readonly moving: SpanCounts;
    /** The most live tiles of the whole run over the tile slots. */
    readonly mostFill: number;
}

interface SceneReport extends SceneCounts {
    readonly runs: readonly CapacityRun[];
}

/** Counts over frames [first, first + frames) of the per-frame words. */
function spanCounts(words: Uint32Array, first: number, frames: number): SpanCounts {
    let refusedInserts = 0;
    let framesWithOverflow = 0;
    let mostRefusedInAFrame = 0;
    let mostLiveTiles = 0;
    let hits = 0;
    for (let index = first; index < first + frames; index++) {
        const refused = words[index * WORDS_PER_FRAME];
        refusedInserts += refused;
        if (refused > 0) framesWithOverflow++;
        mostRefusedInAFrame = Math.max(mostRefusedInAFrame, refused);
        mostLiveTiles = Math.max(mostLiveTiles, words[index * WORDS_PER_FRAME + 1]);
        hits += words[index * WORDS_PER_FRAME + 2];
    }
    return { frames, refusedInserts, framesWithOverflow, mostRefusedInAFrame, refusedShare: refusedInserts / Math.max(hits, 1), mostLiveTiles, meanHitsInserted: hits / Math.max(frames, 1) };
}

/**
 * The camera of frame `index`: still at the first bookmark for `FRAMES`, then one turn on the
 * spot (the target circling the eye at its own height and distance), then a straight flight to
 * each further bookmark, eye and target together.
 */
function cameraAt(manifest: SceneManifest, index: number): PageCamera {
    const bookmarks = manifest.cameras;
    const first = bookmarks[0];
    const base = { fovYDeg: first.fovYDeg, near: 0.05, far: 2000 };
    const moving = index - FRAMES;
    if (moving < 0 || (moving >= TURN_FRAMES && bookmarks.length < 2)) return { ...base, position: [...first.position], target: [...first.target] };
    if (moving < TURN_FRAMES) {
        const angle = ((moving + 1) / TURN_FRAMES) * 2 * Math.PI;
        const dx = first.target[0] - first.position[0];
        const dz = first.target[2] - first.position[2];
        const cos = Math.cos(angle);
        const sin = Math.sin(angle);
        return { ...base, position: [...first.position], target: [first.position[0] + dx * cos - dz * sin, first.target[1], first.position[2] + dx * sin + dz * cos] };
    }
    const flight = moving - TURN_FRAMES;
    const leg = Math.min(Math.floor(flight / FLIGHT_FRAMES), bookmarks.length - 2);
    const t = Math.min((flight - leg * FLIGHT_FRAMES + 1) / FLIGHT_FRAMES, 1);
    const from = bookmarks[leg];
    const to = bookmarks[leg + 1];
    const mix = (a: readonly number[], b: readonly number[]): [number, number, number] => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    return { ...base, position: mix(from.position, to.position), target: mix(from.target, to.target) };
}

/** The frames of a run: the still ones, the turn, and a flight per further bookmark. */
function runFrames(manifest: SceneManifest): number {
    return FRAMES + TURN_FRAMES + Math.max(manifest.cameras.length - 1, 0) * FLIGHT_FRAMES;
}

/** The last frame's probe rays, and those that hit a back face within 2 cm (`WorldCacheProbeRay`: hitT word 6, front face word 9). */
async function countBackFaceHits(device: GPUDevice, technique: RadianceCacheTechnique): Promise<{ probeRays: number; backFaceHitsWithin2cm: number; backFaceHitsWithin2cmShare: number }> {
    const probes = technique.probes;
    if (!probes) return { probeRays: 0, backFaceHitsWithin2cm: 0, backFaceHitsWithin2cmShare: 0 };
    const count = new Uint32Array(await readBuffer(device, probes.probeRays, 4))[0];
    const words = new Uint32Array(await readBuffer(device, probes.probeRays, WORLD_CACHE_PROBE_RAYS_HEADER_BYTES + count * WORLD_CACHE_PROBE_RAY_BYTES));
    const floats = new Float32Array(words.buffer);
    let backFace = 0;
    for (let ray = 0; ray < count; ray++) {
        const base = (WORLD_CACHE_PROBE_RAYS_HEADER_BYTES + ray * WORLD_CACHE_PROBE_RAY_BYTES) / 4;
        const hitT = floats[base + 6];
        if (hitT >= 0 && hitT < 0.02 && words[base + 9] === 0) backFace++;
    }
    return { probeRays: count, backFaceHitsWithin2cm: backFace, backFaceHitsWithin2cmShare: backFace / Math.max(count, 1) };
}

type LoadedScene = Awaited<ReturnType<typeof loadScene>>;
type Grazing = Awaited<ReturnType<typeof countBackFaceHits>>;

/**
 * One capacity at one screen size, from an empty cache: the still frames, then the turn and the
 * flights. With `grazing`, the probe rays of the last still frame are read too (RC3.5).
 */
async function countRun(
    device: GPUDevice,
    manifest: SceneManifest,
    loaded: LoadedScene,
    width: number,
    height: number,
    capacity: Capacity,
    grazing: boolean,
): Promise<{ run: CapacityRun; words: Uint32Array; grazing: Grazing | null }> {
    const frames = runFrames(manifest);
    const platform = new GIPlatformImpl(device, { label: `radiance-cache-overflow ${manifest.id}` });
    const technique = platform.addTechnique(new RadianceCacheTechnique({ worldCache: 'gi1-hash-grid', hashGridCacheNumBuckets: capacity.buckets, hashGridCacheNumTilesPerBucket: capacity.slots }));
    platform.setOutput(technique);
    await platform.prepare();
    const sync = new SceneSync(platform.scene, { device, warn: () => {} });
    sync.environment = platformSkyEnvironment(manifest);

    const screen = await PageScreen.create(platform, device, width, height);
    const counts = device.createBuffer({ label: 'radiance-cache-overflow counts', size: frames * WORDS_PER_FRAME * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    try {
        const frame = (record: number | null): void => {
            const camera = cameraAt(manifest, record ?? 0);
            const frameInput: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(camera, width, height) };
            sync.update(loaded.scene);
            const encoder = device.createCommandEncoder({ label: 'radiance-cache-overflow frame' });
            platform.encode(encoder, frameInput);
            screen.encode(encoder, camera);
            platform.encodeScreen(encoder, screen.screen);
            const cache = technique.worldCache;
            if (record !== null && cache) {
                const base = record * WORDS_PER_FRAME * 4;
                const tileWords = cache.buffers.tileWords;
                encoder.copyBufferToBuffer(tileWords, HASH_GRID_COUNTER.bucketOverflowCount * 4, counts, base, 4);
                encoder.copyBufferToBuffer(cache.packedTiles.count.buffer, cache.packedTiles.count.offset, counts, base + 4, 4);
                encoder.copyBufferToBuffer(tileWords, HASH_GRID_COUNTER.visibilityCount0 * 4, counts, base + 8, 4);
            }
            device.queue.submit([encoder.finish()]);
        };
        // A frame places the scene; then the mesh trees, and the counted frames with them, from an empty cache.
        frame(null);
        await platform.rays.whenBuilt();
        technique.resetHistory();
        let grazingCounts: Grazing | null = null;
        for (let index = 0; index < frames; index++) {
            frame(index);
            // Keep the queue short: a few frames in flight at most.
            if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
            if (grazing && index === FRAMES - 1) {
                await device.queue.onSubmittedWorkDone();
                grazingCounts = await countBackFaceHits(device, technique);
            }
        }
        await device.queue.onSubmittedWorkDone();
        const words = new Uint32Array(await readBuffer(device, counts, frames * WORDS_PER_FRAME * 4));
        const cache = technique.worldCache;
        if (!cache) throw new Error('the radiance cache has no hash grid');
        const still = spanCounts(words, 0, FRAMES);
        const moving = spanCounts(words, FRAMES, frames - FRAMES);
        return {
            words,
            grazing: grazingCounts,
            run: {
                width,
                height,
                log2Buckets: capacity.buckets,
                log2SlotsPerBucket: capacity.slots,
                tileSlots: cache.capacity.numTiles,
                hashGridBytes: cache.layout.totalBytes,
                worldCacheBytes: cache.memoryBytes,
                still,
                moving,
                mostFill: Math.max(still.mostLiveTiles, moving.mostLiveTiles) / cache.capacity.numTiles,
            },
        };
    } finally {
        counts.destroy();
        screen.dispose();
        platform.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

async function countScene(device: GPUDevice, manifest: SceneManifest): Promise<SceneReport> {
    // The model only is GI geometry; the sky dome is the viewer's background (GI gets the sky as its environment).
    const loaded = await loadScene(manifest, () => {}, MAX_TEXTURE_SIZE === undefined ? {} : { maxTextureSize: MAX_TEXTURE_SIZE });
    const content = new Set<object>();
    loaded.content.traverse((object) => content.add(object));
    loaded.scene.traverse((object) => {
        if ((object as { isMesh?: boolean }).isMesh && !content.has(object)) object.userData.giContributes = false;
    });
    loaded.scene.updateMatrixWorld();

    const runs: CapacityRun[] = [];
    let baseline: SceneCounts | null = null;
    for (const [width, height] of SIZES) {
        for (const capacity of CAPACITIES) {
            // RC3.2's report is the first run: Capsaicin's capacity at 1280 × 720, its still frames.
            const first = baseline === null;
            const { run, words, grazing } = await countRun(device, manifest, loaded, width, height, capacity, first);
            runs.push(run);
            console.info(`${manifest.id} ${width}x${height} 2^${capacity.buckets} x 2^${capacity.slots}: still ${run.still.refusedInserts} refused, ${run.still.mostLiveTiles} live; moving ${run.moving.refusedInserts} refused, ${run.moving.mostLiveTiles} live`);
            if (first) {
                let firstFrameWithOverflow: number | null = null;
                for (let index = 0; index < FRAMES && firstFrameWithOverflow === null; index++) {
                    if (words[index * WORDS_PER_FRAME] > 0) firstFrameWithOverflow = index;
                }
                baseline = {
                    frames: FRAMES,
                    refusedInserts: run.still.refusedInserts,
                    framesWithOverflow: run.still.framesWithOverflow,
                    mostRefusedInAFrame: run.still.mostRefusedInAFrame,
                    firstFrameWithOverflow,
                    liveTilesAtEnd: words[(FRAMES - 1) * WORDS_PER_FRAME + 1],
                    mostLiveTiles: run.still.mostLiveTiles,
                    tileSlots: run.tileSlots,
                    meanHitsInserted: run.still.meanHitsInserted,
                    ...(grazing ?? { probeRays: 0, backFaceHitsWithin2cm: 0, backFaceHitsWithin2cmShare: 0 }),
                };
            }
        }
    }
    if (baseline === null) throw new Error('no capacity was counted');
    return { ...baseline, runs };
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const scenes: Record<string, SceneReport> = {};
    /** Wall-clock seconds a scene took (loading included), to see where the page's time goes. */
    const seconds: Record<string, number> = {};
    for (const id of SCENES) {
        const sceneStart = performance.now();
        scenes[id] = await countScene(device, loadManifest(id));
        seconds[id] = Number(((performance.now() - sceneStart) / 1000).toFixed(1));
    }
    await drainDevice(device);
    reportGpuTest({
        status: 'pass',
        data: { form: FORM, stillFrames: FRAMES, turnFrames: TURN_FRAMES, flightFrames: FLIGHT_FRAMES, seconds, width: WIDTH, height: HEIGHT, maxTextureSize: MAX_TEXTURE_SIZE ?? null, scenes },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
