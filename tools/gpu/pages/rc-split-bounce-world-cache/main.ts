/**
 * pmndrs/gi#151, the consumer half: Split RC's second bounce from the
 * radiance cache's hash grid (`bounceSource: 'world-cache'`) against its own
 * (`'cascades'`), on two scenes whose light is known exactly.
 *
 * **1. rc-split-bounce's closed box** (its section 4): 3 m × 2 m × 3 m, every
 * face glowing (`glow`) and reflecting half the light that reaches it, under
 * a black sky, no lamps. Light bounces without end, each bounce half as
 * bright, so every point settles at `glow / (1 - albedo)`, twice the glow.
 * Split RC's own bounce reads the albedo the platform packs into a ray's
 * result, 512 / 1023, so it settles at 2.002 (rc-split-bounce measured
 * 2.0003 at its face middles).
 *
 * The hash grid cannot answer this box: its cells hold only the light of the
 * cache's own light choice (lamps and the sky). An emissive surface gives its
 * light to a screen probe's ray directly and bypasses the cells (Capsaicin's
 * `GenerateReservoirs`, `hash-grid-population-wgsl.ts`), and is not one of
 * the cache's lights (register D21). Every cell's indirect value is 0 here,
 * so Split RC gets the glow alone. The page records that, as it is.
 *
 * **2. radiance-cache-surface-light's furnace, lit by a lamp:** a floor
 * (y = 0, facing up) and a ceiling (y = 3, facing down), 400 m wide, albedo
 * ρ = 0.5, a black sky, a sun straight down (E = 4) that casts no shadow, so
 * it lights the floor and never the ceiling's underside. Between two such
 * planes every bounce goes floor, ceiling, floor: with the floor's direct
 * light `Ld = ρ E / π`, the floor settles at `Ld / (1 − ρ²)` and the ceiling
 * at `ρ Ld / (1 − ρ²)`. A pixel's irradiance over π is what it sees: the
 * ceiling's light for a floor pixel and the floor's for a ceiling pixel.
 * The hash grid with GI-1.2's own second bounce holds one bounce beyond a
 * cell's direct light (its indirect value is ρ × the direct light its
 * second-bounce rays find), so Split RC gets two bounces: a floor pixel
 * `ρ Ld`, a ceiling pixel `Ld`, both `1 − ρ²` = 0.75 of the settled light.
 * With the cache's experiment E12 (`cacheFeedback`), a second hit brings its
 * cell's indirect value too, and the cells carry every bounce. Both runs.
 *
 * **How each runs.** One platform per run, as a host runs it: the screen
 * (depth, normals, motion; `radiance-cache-probes/screen.ts`) is drawn by
 * primary rays through the platform's tracer, then `platform.encode` and
 * `platform.encodeScreen` every frame, which runs every attached technique's
 * screen stage: the cache's first (a surface light source runs before the
 * technique that reads it), then Split RC's. With `'world-cache'` the cache
 * is a `RadianceCacheTechnique` with `worldCache: 'gi1-hash-grid'` and
 * `useMultibounce` on (its `'auto'` picks SHaRC with no DDGI under it, and
 * SHaRC offers no lookup), named with `setSurfaceLightSource`; Split RC is
 * the output. Split RC's settings are the box's in rc-split-bounce (spacing
 * 6.25 cm, 4 levels, decay 0.7), no response to changes, with room for the
 * furnace's probes (32,768).
 *
 * **Recorded, for each run:** the light at the compared pixels (the box's
 * pixels half a metre or more from every other face, as rc-split-technique
 * compares them; the furnace's floor and ceiling within 6 m of the camera),
 * its mean, least and most against the settled answer, and its mean every 40
 * frames; the rays Split RC traced in the last frame (the screen's, and with
 * `'cascades'` the ones from last frame's hits: the hits that found a probe,
 * which is every hit while no cascade ran out of room); with `'world-cache'`
 * the hits the cache knew and did not (`readStats().surfaceLight`), in the
 * last frame and every 40. Then a platform that asks for the world cache
 * with no source named must warn and prepare `'cascades'`.
 *
 * Nothing is tuned to the answers: the light is recorded, not judged. It
 * fails only on real faults: device errors, irradiance that is not a finite
 * number, a compared pixel with no light known, the world cache asked for
 * and not used (no `'world-cache'` solver, or a frame in which no hit was
 * looked up), and no warning on the fallback. Correctness only, nothing
 * timed. Through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "151 rc-split-bounce-world-cache" -- node tools/gpu/run.ts --filter rc-split-bounce-world-cache`.
 */

import type { LightDescriptor, SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import type { SplitRcBounceSource, SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { SplitRcTechnique } from '../../../../packages/radiance-cascades/src/technique.ts';
import { packAlbedo, RESULT_FLOAT, unpackAlbedo } from '../../../../packages/radiance-cascades/src/transport.ts';
import { NO_RAY } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { readLanes } from '../rc-split-shared/lanes.ts';
import { IDENTITY, rectangle, soupMesh } from '../rc-split-shared/platform.ts';

type Vector = [number, number, number];

/** Both scenes' surfaces reflect half the light. */
const ALBEDO = 0.5;
/** The albedo Split RC's own bounce reads: as the platform packs it into a ray's result, 10 bits (512 / 1023). */
const PACKED_ALBEDO = unpackAlbedo(packAlbedo([ALBEDO, ALBEDO, ALBEDO]))[0];

/** Split RC's settings: rc-split-bounce's box's (its short history settles each bounce within a few frames), with room for the furnace's probes. */
const SPLIT_SETTINGS: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 32768, decay: 0.7, secondBounce: true, changeKeptRays: null };
/** A square screen: large enough that the cache has some hundreds of screen probes to trace from. */
const SIDE = 256;
/** rc-split-bounce's frames: its box measured no change from frame 320 on. */
const FRAMES = 480;
/** How often the light and the cache's answers are sampled on the way. */
const SAMPLE_EVERY = 40;

const round = (value: number, digits = 4): number => Number(value.toFixed(digits));

// ---------------------------------------------------------------------------
// The scenes
// ---------------------------------------------------------------------------

/** Which run of a scene: the bounce source, and for the world cache whether its cells carry every bounce (`cacheFeedback`). */
interface RunKind {
    readonly name: string;
    readonly bounceSource: SplitRcBounceSource;
    readonly cacheFeedback?: boolean;
}

/** A scene whose light is known: how to build it, where to look from, which pixels to compare and their answers. */
interface PageScene {
    readonly name: string;
    describe(scene: SceneApi): void;
    readonly camera: PageCamera;
    /** What the compared light is divided by, a channel each: the box's glow; 1 for the furnace. */
    readonly scale: Vector;
    /** The group a pixel's surface belongs to, from its world position, or null to leave it out. */
    groupOf(position: ArrayLike<number>): string | null;
    /** A group's settled light (all bounces), and what the run is expected to give where it differs (the hash grid's two bounces). */
    answers(group: string, run: RunKind): { settled: number; expected: number };
}

const BOX_GLOW: Vector = [0.4, 0.2, 0.1];
const BOX_LOW: Vector = [-1.5, 0, -1.5];
const BOX_SIZE: Vector = [3, 2, 3];
/** The box's compared pixels: half a metre or more from every other face (rc-split-technique's BOX_EDGE_MARGIN). */
const BOX_EDGE_MARGIN = 0.5;

/** The distance from a point on the box to the nearest face other than its own. */
function distanceToAnotherFace(point: ArrayLike<number>): number {
    const planes: number[] = [];
    for (let axis = 0; axis < 3; axis++) planes.push(point[axis] - BOX_LOW[axis], BOX_LOW[axis] + BOX_SIZE[axis] - point[axis]);
    // The smallest is the point's own face.
    return planes.sort((a, b) => a - b)[1];
}

const BOX: PageScene = {
    name: 'glowing box',
    describe(scene) {
        const [x, y, z] = BOX_SIZE;
        const positions = [
            ...rectangle(BOX_LOW, [x, 0, 0], [0, 0, z]),
            ...rectangle([BOX_LOW[0], y, BOX_LOW[2]], [x, 0, 0], [0, 0, z]),
            ...rectangle(BOX_LOW, [x, 0, 0], [0, y, 0]),
            ...rectangle([BOX_LOW[0], 0, BOX_LOW[2] + z], [x, 0, 0], [0, y, 0]),
            ...rectangle(BOX_LOW, [0, 0, z], [0, y, 0]),
            ...rectangle([BOX_LOW[0] + x, 0, BOX_LOW[2]], [0, 0, z], [0, y, 0]),
        ];
        const material = scene.createMaterial({ albedo: [ALBEDO, ALBEDO, ALBEDO], emissive: BOX_GLOW, emissiveIntensity: 1, doubleSided: true, label: 'box' });
        scene.createInstance({ mesh: soupMesh(scene, positions, 'box'), materials: [material], transform: IDENTITY, label: 'box' });
        scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
    },
    // rc-split-technique's camera in the box, looking at a lower corner: the floor and two walls, whose rays hit every face.
    camera: { position: [0.02, 1.03, 0.04], target: [-1.5, 0, -1.5], fovYDeg: 90, near: 0.01, far: 4 },
    scale: BOX_GLOW,
    groupOf: (position) => (distanceToAnotherFace(position) >= BOX_EDGE_MARGIN ? 'face middles' : null),
    answers(_group, run) {
        const settled = 1 / (1 - (run.bounceSource === 'cascades' ? PACKED_ALBEDO : ALBEDO));
        // The hash grid holds no emitted light (the file's comment): the glow alone.
        return { settled, expected: run.bounceSource === 'cascades' ? settled : 1 };
    },
};

const FURNACE_HALF_WIDTH = 200;
const FURNACE_CEILING_Y = 3;
const FURNACE_SUN_INTENSITY = 4;
/** The furnace's compared pixels: within this many metres of the camera across the floor, where the probes are fine and the planes look endless. */
const FURNACE_REACH = 6;
const FURNACE_SUN: LightDescriptor = { type: 'directional', direction: [0, -1, 0], color: [1, 1, 1], intensity: FURNACE_SUN_INTENSITY, castsShadows: false, label: 'furnace sun' };

/** One single-sided quad of the furnace, its normal given. */
function furnaceQuad(scene: SceneApi, label: string, corners: readonly Vector[], normal: Vector): void {
    const mesh = scene.createMesh({ positions: new Float32Array(corners.flat()), normals: new Float32Array([...normal, ...normal, ...normal, ...normal]), indices: new Uint32Array([0, 1, 2, 0, 2, 3]), label });
    const material = scene.createMaterial({ albedo: [ALBEDO, ALBEDO, ALBEDO], label });
    scene.createInstance({ mesh, materials: [material], transform: IDENTITY, label });
}

const FURNACE: PageScene = {
    name: 'sunlit furnace',
    describe(scene) {
        const half = FURNACE_HALF_WIDTH;
        furnaceQuad(scene, 'floor', [[-half, 0, half], [half, 0, half], [half, 0, -half], [-half, 0, -half]], [0, 1, 0]);
        furnaceQuad(scene, 'ceiling', [[-half, FURNACE_CEILING_Y, -half], [half, FURNACE_CEILING_Y, -half], [half, FURNACE_CEILING_Y, half], [-half, FURNACE_CEILING_Y, half]], [0, -1, 0]);
        scene.createLight(FURNACE_SUN);
        scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
    },
    // Level, halfway up: the floor fills the lower half of the screen and the ceiling the upper.
    camera: { position: [0, 1.5, 0], target: [0, 1.5, -10], fovYDeg: 90, near: 0.01, far: 1000 },
    scale: [1, 1, 1],
    groupOf(position) {
        if (Math.hypot(position[0], position[2]) > FURNACE_REACH) return null;
        if (Math.abs(position[1]) < 1e-3) return 'floor';
        if (Math.abs(position[1] - FURNACE_CEILING_Y) < 1e-3) return 'ceiling';
        return null;
    },
    answers(group, run) {
        // The floor's direct light, the transport's (the material's albedo, not packed).
        const direct = (ALBEDO * FURNACE_SUN_INTENSITY) / Math.PI;
        // Every bounce: the floor's light is its direct light plus what it reflects of the ceiling's, the
        // ceiling's what it reflects of the floor's. A floor pixel sees the ceiling, a ceiling pixel the floor.
        const reflects = run.bounceSource === 'cascades' ? PACKED_ALBEDO : ALBEDO;
        const floor = direct / (1 - reflects * reflects);
        const settled = group === 'floor' ? reflects * floor : floor;
        if (run.bounceSource === 'cascades' || run.cacheFeedback) return { settled, expected: settled };
        // GI-1.2's two bounces: the cache's indirect value is ρ × its second-bounce rays' direct light.
        return { settled, expected: group === 'floor' ? ALBEDO * direct : direct };
    },
};

// ---------------------------------------------------------------------------
// A run
// ---------------------------------------------------------------------------

/** The light at a group of compared pixels, over the scene's scale: mean, least and most over every channel. */
interface GroupLight {
    pixels: number;
    mean: number;
    least: number;
    most: number;
    settled: number;
    expected: number;
    meanOverSettled: number;
    meanOverExpected: number;
}

/** What one run records. */
interface RunRecord {
    bounceSource: SplitRcBounceSource | null;
    tracePath: string | null;
    groups: Record<string, GroupLight>;
    /** The mean of every group every 40 frames. */
    meanEvery40Frames: Record<string, number[]>;
    /** Rays Split RC traced in the last frame: the screen's, and the ones from last frame's hits. */
    raysTraced: { fromPixels: number; fromHits: number; total: number; atMost: number | undefined };
    /** With the world cache: the last frame's hits the cache knew and did not, and the share it did not every 40 frames. */
    surfaceLight: { answered: number; missed: number; missedShare: number; missedShareEvery40Frames: number[] } | null;
    unassignedFirstCascade: number;
}

async function runScene(device: GPUDevice, failures: string[], page: PageScene, run: RunKind): Promise<RunRecord> {
    const what = `${page.name}, ${run.name}`;
    const platform = new GIPlatformImpl(device, { label: `rc-split-bounce-world-cache ${what}` });
    try {
        // The world cache: GI-1.2's hash grid with its multibounce, the only configuration that offers a lookup.
        const cache =
            run.bounceSource === 'world-cache' ? platform.addTechnique(new RadianceCacheTechnique({ worldCache: 'gi1-hash-grid', useMultibounce: true, cacheFeedback: run.cacheFeedback ?? false })) : null;
        const split = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_SETTINGS, bounceSource: run.bounceSource }));
        if (cache) platform.setSurfaceLightSource(split, cache);
        platform.setOutput(split);
        await platform.prepare();
        page.describe(platform.scene);
        const screen = await PageScreen.create(platform, device, SIDE, SIDE);
        try {
            const frame = (): void => {
                const encoder = device.createCommandEncoder({ label: `rc-split-bounce-world-cache frame (${what})` });
                platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(page.camera, SIDE, SIDE) });
                screen.encode(encoder, page.camera);
                platform.encodeScreen(encoder, screen.screen);
                device.queue.submit([encoder.finish()]);
            };
            // The scene's trees first, then both techniques start over on the whole scene.
            frame();
            await platform.rays.whenBuilt();
            frame();
            await device.queue.onSubmittedWorkDone();
            cache?.resetHistory();
            split.resetHistory();

            // The compared pixels by group, from the world positions Split RC rebuilt (the camera stands still).
            let groups: Map<string, number[]> | null = null;
            const comparedGroups = async (): Promise<Map<string, number[]>> => {
                if (groups) return groups;
                const texture = split.worldPositions;
                if (!texture) throw new Error(`${what}: no world positions`);
                const bytes = await readTexture(device, texture, 16, SIDE, SIDE);
                const positions = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
                const found = new Map<string, number[]>();
                for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
                    // A pixel with no surface has alpha 0 in the world positions.
                    if (positions[pixel * 4 + 3] <= 0) continue;
                    const group = page.groupOf(positions.subarray(pixel * 4, pixel * 4 + 3));
                    if (group === null) continue;
                    const members = found.get(group) ?? [];
                    members.push(pixel);
                    found.set(group, members);
                }
                groups = found;
                return found;
            };
            const measure = async (): Promise<Record<string, GroupLight>> => {
                const texture = split.irradiance;
                if (!texture || texture.width !== SIDE) throw new Error(`${what}: Split RC has no irradiance texture of the screen's size`);
                const shaded = halves(await readTexture(device, texture, 8, SIDE, SIDE));
                const notFinite = shaded.filter((value) => !Number.isFinite(value)).length;
                if (notFinite > 0) failures.push(`${what}: ${notFinite} irradiance values are not finite numbers`);
                const measured: Record<string, GroupLight> = {};
                for (const [group, pixels] of await comparedGroups()) {
                    let sum = 0;
                    let least = Infinity;
                    let most = -Infinity;
                    let unknown = 0;
                    for (const pixel of pixels) {
                        if (shaded[pixel * 4 + 3] !== 1) unknown += 1;
                        for (let channel = 0; channel < 3; channel++) {
                            const light = shaded[pixel * 4 + channel] / Math.PI / page.scale[channel];
                            sum += light;
                            least = Math.min(least, light);
                            most = Math.max(most, light);
                        }
                    }
                    if (unknown > 0) failures.push(`${what}: ${unknown} of the ${group}'s compared pixels have no light known`);
                    const mean = sum / (pixels.length * 3);
                    const { settled, expected } = page.answers(group, run);
                    measured[group] = {
                        pixels: pixels.length,
                        mean: round(mean, 5),
                        least: round(least, 5),
                        most: round(most, 5),
                        settled: round(settled, 5),
                        expected: round(expected, 5),
                        meanOverSettled: round(mean / settled, 4),
                        meanOverExpected: round(mean / expected, 4),
                    };
                }
                return measured;
            };

            const meanEvery40Frames: Record<string, number[]> = {};
            const missedShareEvery40Frames: number[] = [];
            let lastSurfaceLight: { answered: number; missed: number } | null = null;
            for (let index = 1; index <= FRAMES; index++) {
                frame();
                if (index % SAMPLE_EVERY !== 0) continue;
                // readStats copies this frame's counts at once, before the next frame is encoded.
                const stats = await split.readStats();
                if (run.bounceSource === 'world-cache') {
                    const counts = stats.surfaceLight;
                    if (!counts || counts.answered + counts.missed === 0) {
                        failures.push(`${what}: frame ${index} looked up no hit in the cache (${JSON.stringify(counts)})`);
                    } else {
                        lastSurfaceLight = counts;
                        missedShareEvery40Frames.push(round(counts.missed / (counts.answered + counts.missed)));
                    }
                }
                for (const [group, light] of Object.entries(await measure())) (meanEvery40Frames[group] ??= []).push(round(light.mean));
            }
            await device.queue.onSubmittedWorkDone();
            const measured = await measure();
            const stats = await split.readStats();

            // The last frame's rays: the screen's lanes with a ray, and their hits with a surface. With the
            // cascades' own bounce the next frame traces one ray from each such hit that finds a probe:
            // every one of them while the first cascade had room for all (unassigned 0).
            const solver = split.solver;
            const lanes = solver?.rays.buffers?.lanes;
            if (!solver || !lanes) throw new Error(`${what}: no solver or rays after ${FRAMES} frames`);
            const records = await readLanes(device, lanes, solver.rays.placement);
            let fromPixels = 0;
            let hitsWithASurface = 0;
            const resultFloats = records.results.length / records.sources.length;
            for (let lane = 0; lane < records.sources.length; lane++) {
                if (records.sources[lane] === NO_RAY) continue;
                fromPixels += 1;
                const base = lane * resultFloats;
                const distance = records.results[base + RESULT_FLOAT.distance];
                const normal = [0, 1, 2].map((axis) => records.results[base + RESULT_FLOAT.normal + axis]);
                if (distance >= 0 && normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2 >= 0.5) hitsWithASurface += 1;
            }
            const fromHits = split.bounceSource === 'cascades' ? hitsWithASurface : 0;

            if (run.bounceSource === 'world-cache' && split.bounceSource !== 'world-cache') {
                failures.push(`${what}: the world cache was asked for and Split RC prepared '${split.bounceSource}'`);
            }
            return {
                bounceSource: split.bounceSource,
                tracePath: split.tracePath,
                groups: measured,
                meanEvery40Frames,
                raysTraced: { fromPixels, fromHits, total: fromPixels + fromHits, atMost: split.counters['rays a frame at most'] },
                surfaceLight: lastSurfaceLight
                    ? { ...lastSurfaceLight, missedShare: round(lastSurfaceLight.missed / (lastSurfaceLight.answered + lastSurfaceLight.missed)), missedShareEvery40Frames }
                    : null,
                unassignedFirstCascade: stats.cascades[0].unassigned,
            };
        } finally {
            screen.dispose();
        }
    } finally {
        platform.dispose();
    }
}

/** The world cache asked for with no source named: the technique must say so and prepare its own bounce. */
async function fallbackCheck(device: GPUDevice, failures: string[]): Promise<{ bounceSource: SplitRcBounceSource | null; warnings: string[] }> {
    const platform = new GIPlatformImpl(device, { label: 'rc-split-bounce-world-cache fallback' });
    const warnings: string[] = [];
    const consoleWarn = console.warn;
    console.warn = (...args: unknown[]) => {
        warnings.push(args.map(String).join(' '));
        consoleWarn.apply(console, args);
    };
    try {
        const split = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_SETTINGS, bounceSource: 'world-cache' }));
        platform.setOutput(split);
        await platform.prepare();
        const ours = warnings.filter((message) => message.includes("bounceSource 'world-cache'"));
        if (split.bounceSource !== 'cascades') failures.push(`fallback: with no source named Split RC prepared '${split.bounceSource}', expected 'cascades'`);
        if (ours.length !== 1) failures.push(`fallback: expected one warning about the missing source, got ${ours.length}: ${JSON.stringify(warnings)}`);
        return { bounceSource: split.bounceSource, warnings: ours };
    } finally {
        console.warn = consoleWarn;
        platform.dispose();
    }
}

const CASCADES: RunKind = { name: "'cascades'", bounceSource: 'cascades' };
const WORLD_CACHE: RunKind = { name: "'world-cache'", bounceSource: 'world-cache' };
const WORLD_CACHE_FEEDBACK: RunKind = { name: "'world-cache', cacheFeedback on", bounceSource: 'world-cache', cacheFeedback: true };

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    // The adapter's limits, as a host sizing a device for the radiance cache does (its 10 storage buffers a stage).
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const failures: string[] = [];
    const box = { cascades: await runScene(device, failures, BOX, CASCADES), worldCache: await runScene(device, failures, BOX, WORLD_CACHE) };
    const furnace = {
        cascades: await runScene(device, failures, FURNACE, CASCADES),
        worldCache: await runScene(device, failures, FURNACE, WORLD_CACHE),
        worldCacheWithFeedback: await runScene(device, failures, FURNACE, WORLD_CACHE_FEEDBACK),
    };
    const fallback = await fallbackCheck(device, failures);
    const data = {
        side: SIDE,
        frames: FRAMES,
        settings: SPLIT_SETTINGS,
        box,
        furnace,
        raysWorldCacheOverCascades: { box: round(box.worldCache.raysTraced.total / box.cascades.raysTraced.total), furnace: round(furnace.worldCache.raysTraced.total / furnace.cascades.raysTraced.total) },
        fallback,
    };
    console.log(JSON.stringify(data));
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
