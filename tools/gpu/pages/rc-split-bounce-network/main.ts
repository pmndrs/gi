/**
 * pmndrs/gi#152: Split RC's second bounce from a small neural network
 * (`bounceSource: 'network'`, `@pathtracer/mlp`) against its own
 * (`'cascades'`), on rc-split-bounce-world-cache's two scenes, whose light is
 * known exactly.
 *
 * **1. The closed box:** 3 m × 2 m × 3 m, every face glowing and reflecting
 * half the light that reaches it, under a black sky. Every point settles at
 * `glow / (1 − albedo)`. Both sources read the albedo the platform packs
 * into a ray's result, 512 / 1023, so both settle at 2.002 times the glow.
 * The network can learn this one: its targets are Split RC's own picture,
 * and the box's faces are all on screen or like the ones that are.
 *
 * **2. The sunlit furnace:** a floor and a ceiling 3 m apart, 400 m wide,
 * albedo 0.5, a sun straight down (E = 4) with no shadows, a black sky. The
 * floor settles at `Ld / (1 − ρ²)` with `Ld = ρ E / π`, the ceiling at
 * `ρ` times that; a floor pixel's irradiance over π is the ceiling's light,
 * a ceiling pixel's the floor's. ρ is the packed albedo for both sources
 * (Split RC's own bounce and the network's both multiply by it at a hit).
 *
 * **What the network does here** (`platform-network-bounce.ts`): it learns
 * the indirect irradiance at random screen pixels from what Split RC shaded
 * there, and is asked about the rays' hits, adding albedo / π times its
 * answer. For its first 16 frames (256 training steps) it adds nothing (the
 * warm-up gate). Bounces arrive a frame apart, through the picture it
 * learns from, so its light rises over frames.
 *
 * **Recorded, for each run** (one platform a run, the screen drawn by
 * primary rays through the platform's tracer, as rc-split-bounce-world-cache
 * does): the light at the compared pixels over the settled answer at frames
 * 30, 60, 120, 240, 480 and 960; with the network, its training loss at the
 * same frames (the engine's relative L2, averaged over the last step's
 * records), its training steps and whether the gate is open; at the end,
 * the mean, least and most against the settled answer, the rays Split RC
 * traced in the last frame (the screen's, and with `'cascades'` the ones
 * from last frame's hits) and, with the network, the share of the ray lanes
 * it ran on that asked nothing (no ray, a miss, or a surface that reflects
 * nothing: the engine runs a dense range of lanes, and those answers are
 * dropped), the bytes of the engine's buffers, and the light it added at the
 * last frame's hits over the exact settled bounce there, by the face the hit
 * is on: the faces the camera sees are the ones it trained on, the others
 * are what the experiment bets on.
 *
 * Nothing is tuned to the answers: the light is recorded, not judged. It
 * fails only on real faults: device errors, irradiance that is not a finite
 * number, a compared pixel with no light known at the end, and the network
 * asked for and not used (no `'network'` solver, or a gate that never
 * opened). Correctness only, nothing timed. Needs the optional sibling
 * `@pathtracer/mlp` (test.json). Through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "152 rc-split-bounce-network" -- node tools/gpu/run.ts --filter rc-split-bounce-network`.
 */

import type { LightDescriptor, SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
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
/** The albedo both sources multiply a hit's light by: as the platform packs it into a ray's result, 10 bits (512 / 1023). */
const PACKED_ALBEDO = unpackAlbedo(packAlbedo([ALBEDO, ALBEDO, ALBEDO]))[0];

/** rc-split-bounce-world-cache's Split RC settings: rc-split-bounce's box's, with room for the furnace's probes. */
const SPLIT_SETTINGS: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 32768, decay: 0.7, secondBounce: true, changeKeptRays: null };
const SIDE = 256;
/** The frames the light (and the network's loss) is recorded at; the last is the run's end. */
const RECORD_AT = [30, 60, 120, 240, 480, 960] as const;
const FRAMES = RECORD_AT[RECORD_AT.length - 1];

const round = (value: number, digits = 4): number => Number(value.toFixed(digits));

// ---------------------------------------------------------------------------
// The scenes (rc-split-bounce-world-cache's)
// ---------------------------------------------------------------------------

interface PageScene {
    readonly name: string;
    describe(scene: SceneApi): void;
    readonly camera: PageCamera;
    /** What the compared light is divided by, a channel each: the box's glow; 1 for the furnace. */
    readonly scale: Vector;
    /** The group a pixel's surface belongs to, from its world position, or null to leave it out. */
    groupOf(position: ArrayLike<number>): string | null;
    /** A group's settled light, every bounce, over the scale. */
    settled(group: string): number;
    /**
     * For a ray's hit with this normal, the light it sends back by itself
     * (emission and the lamps' light the transport adds) and the light the
     * bounce adds there once everything has settled, a channel each: so the
     * light the network added at a hit can be compared with the exact answer.
     */
    hitLight(normal: Vector): { own: Vector; settledBounce: Vector };
}

const BOX_GLOW: Vector = [0.4, 0.2, 0.1];
const BOX_LOW: Vector = [-1.5, 0, -1.5];
const BOX_SIZE: Vector = [3, 2, 3];
const BOX_EDGE_MARGIN = 0.5;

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
    camera: { position: [0.02, 1.03, 0.04], target: [-1.5, 0, -1.5], fovYDeg: 90, near: 0.01, far: 4 },
    scale: BOX_GLOW,
    groupOf: (position) => (distanceToAnotherFace(position) >= BOX_EDGE_MARGIN ? 'face middles' : null),
    settled: () => 1 / (1 - PACKED_ALBEDO),
    // Every face glows and settles at glow / (1 - ρ): the bounce adds ρ times that.
    hitLight: () => ({ own: BOX_GLOW, settledBounce: BOX_GLOW.map((glow) => (PACKED_ALBEDO * glow) / (1 - PACKED_ALBEDO)) as Vector }),
};

const FURNACE_HALF_WIDTH = 200;
const FURNACE_CEILING_Y = 3;
const FURNACE_SUN_INTENSITY = 4;
const FURNACE_REACH = 6;
const FURNACE_SUN: LightDescriptor = { type: 'directional', direction: [0, -1, 0], color: [1, 1, 1], intensity: FURNACE_SUN_INTENSITY, castsShadows: false, label: 'furnace sun' };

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
    camera: { position: [0, 1.5, 0], target: [0, 1.5, -10], fovYDeg: 90, near: 0.01, far: 1000 },
    scale: [1, 1, 1],
    groupOf(position) {
        if (Math.hypot(position[0], position[2]) > FURNACE_REACH) return null;
        if (Math.abs(position[1]) < 1e-3) return 'floor';
        if (Math.abs(position[1] - FURNACE_CEILING_Y) < 1e-3) return 'ceiling';
        return null;
    },
    settled(group) {
        // The floor's direct light is the transport's (the material's albedo, not packed); every bounce after it
        // goes through a hit's packed albedo. A floor pixel sees the ceiling, a ceiling pixel the floor.
        const direct = (ALBEDO * FURNACE_SUN_INTENSITY) / Math.PI;
        const floor = direct / (1 - PACKED_ALBEDO * PACKED_ALBEDO);
        return group === 'floor' ? PACKED_ALBEDO * floor : floor;
    },
    hitLight(normal) {
        const direct = (ALBEDO * FURNACE_SUN_INTENSITY) / Math.PI;
        const floor = direct / (1 - PACKED_ALBEDO * PACKED_ALBEDO);
        // A floor hit (facing up) has the sun's light and reflects the ceiling's; a ceiling hit reflects the floor's.
        const facesUp = normal[1] > 0;
        const own = facesUp ? direct : 0;
        const bounce = facesUp ? PACKED_ALBEDO * PACKED_ALBEDO * floor : PACKED_ALBEDO * floor;
        return { own: [own, own, own], settledBounce: [bounce, bounce, bounce] };
    },
};

// ---------------------------------------------------------------------------
// A run
// ---------------------------------------------------------------------------

interface GroupLight {
    pixels: number;
    unknown: number;
    mean: number;
    least: number;
    most: number;
    settled: number;
    meanOverSettled: number;
}

/** What one recording frame holds. */
interface Sample {
    frame: number;
    meanOverSettled: Record<string, number>;
    /** With the network: the last training step's mean loss, its steps so far, and whether its answers were added (the gate). */
    loss?: number | null;
    trainingSteps?: number;
    bounceOn?: boolean;
}

interface RunRecord {
    bounceSource: SplitRcBounceSource | null;
    tracePath: string | null;
    samples: Sample[];
    groups: Record<string, GroupLight>;
    raysTraced: { fromPixels: number; fromHits: number; total: number; atMost: number | undefined };
    /**
     * The light the bounce added at the last frame's hits over the exact settled bounce there, by
     * the face the hit is on (its normal's main axis). With the network, the faces the camera sees
     * are what it trained on.
     */
    addedOverSettledByFace: Record<string, { hits: number; mean: number }>;
    /** With the network: its lanes and how many asked it something, its buffers' bytes, its precision. */
    network: {
        lanes: number;
        askedLanes: number;
        wastedShare: number;
        bufferBytes: number;
        precision: string;
        weights: number;
        firstFrameOn: number | null;
    } | null;
}

async function runScene(device: GPUDevice, failures: string[], page: PageScene, bounceSource: SplitRcBounceSource): Promise<RunRecord> {
    const what = `${page.name}, '${bounceSource}'`;
    const platform = new GIPlatformImpl(device, { label: `rc-split-bounce-network ${what}` });
    try {
        const split = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_SETTINGS, bounceSource }));
        platform.setOutput(split);
        await platform.prepare();
        if (split.bounceSource !== bounceSource) failures.push(`${what}: asked for '${bounceSource}', and Split RC prepared '${split.bounceSource}'`);
        page.describe(platform.scene);
        const screen = await PageScreen.create(platform, device, SIDE, SIDE);
        try {
            const frame = (): void => {
                const encoder = device.createCommandEncoder({ label: `rc-split-bounce-network frame (${what})` });
                platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(page.camera, SIDE, SIDE) });
                screen.encode(encoder, page.camera);
                platform.encodeScreen(encoder, screen.screen);
                device.queue.submit([encoder.finish()]);
            };
            // The scene's trees first, then Split RC (and its network) start over on the whole scene.
            frame();
            await platform.rays.whenBuilt();
            frame();
            await device.queue.onSubmittedWorkDone();
            split.resetHistory();

            let groups: Map<string, number[]> | null = null;
            const comparedGroups = async (): Promise<Map<string, number[]>> => {
                if (groups) return groups;
                const texture = split.worldPositions;
                if (!texture) throw new Error(`${what}: no world positions`);
                const bytes = await readTexture(device, texture, 16, SIDE, SIDE);
                const positions = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
                const found = new Map<string, number[]>();
                for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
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
                    const mean = sum / (pixels.length * 3);
                    const settled = page.settled(group);
                    measured[group] = { pixels: pixels.length, unknown, mean: round(mean, 5), least: round(least, 5), most: round(most, 5), settled: round(settled, 5), meanOverSettled: round(mean / settled, 4) };
                }
                return measured;
            };

            const samples: Sample[] = [];
            let firstFrameOn: number | null = null;
            for (let index = 1; index <= FRAMES; index++) {
                frame();
                if (firstFrameOn === null && split.counters['network bounce on'] === 1) firstFrameOn = index;
                if (!(RECORD_AT as readonly number[]).includes(index)) continue;
                const sample: Sample = { frame: index, meanOverSettled: {} };
                if (split.network) {
                    // Read before the next frame is encoded: the loss is this frame's last step's.
                    const loss = await split.readNetworkLoss();
                    sample.loss = loss ? round(loss.mean, 5) : null;
                    sample.trainingSteps = split.counters['network training steps'];
                    sample.bounceOn = split.counters['network bounce on'] === 1;
                    if (loss && !Number.isFinite(loss.mean)) failures.push(`${what}: frame ${index}: the network's training loss is not a finite number`);
                }
                for (const [group, light] of Object.entries(await measure())) sample.meanOverSettled[group] = light.meanOverSettled;
                samples.push(sample);
            }
            await device.queue.onSubmittedWorkDone();
            const measured = await measure();
            for (const [group, light] of Object.entries(measured)) {
                if (light.unknown > 0) failures.push(`${what}: ${light.unknown} of the ${group}'s compared pixels have no light known after ${FRAMES} frames`);
            }

            // The last frame's rays, and with the network the lanes it ran on that asked it something:
            // a ray that hit a surface reflecting some light (`splitRcNetworkHitOf` in wgsl/network.ts).
            const solver = split.solver;
            const lanes = solver?.rays.buffers?.lanes;
            if (!solver || !lanes) throw new Error(`${what}: no solver or rays after ${FRAMES} frames`);
            const records = await readLanes(device, lanes, solver.rays.placement);
            let fromPixels = 0;
            let hitsWithASurface = 0;
            let askedLanes = 0;
            const byFace = new Map<string, { hits: number; sum: number }>();
            const resultFloats = records.results.length / records.sources.length;
            for (let lane = 0; lane < records.sources.length; lane++) {
                if (records.sources[lane] === NO_RAY) continue;
                fromPixels += 1;
                const base = lane * resultFloats;
                const distance = records.results[base + RESULT_FLOAT.distance];
                const normal = [0, 1, 2].map((axis) => records.results[base + RESULT_FLOAT.normal + axis]);
                if (!(distance >= 0 && normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2 >= 0.5)) continue;
                hitsWithASurface += 1;
                if (records.resultWords[base + RESULT_FLOAT.albedo] === 0) continue;
                askedLanes += 1;
                // What the bounce added at this hit (with the network, its answer times albedo / π), over the exact settled bounce there.
                const { own, settledBounce } = page.hitLight(normal as Vector);
                let ratio = 0;
                for (let channel = 0; channel < 3; channel++) ratio += (records.results[base + RESULT_FLOAT.radiance + channel] - own[channel]) / settledBounce[channel] / 3;
                const axis = [0, 1, 2].reduce((best, candidate) => (Math.abs(normal[candidate]) > Math.abs(normal[best]) ? candidate : best), 0);
                const face = `${normal[axis] > 0 ? '+' : '-'}${'xyz'[axis]}`;
                const entry = byFace.get(face) ?? { hits: 0, sum: 0 };
                entry.hits += 1;
                entry.sum += ratio;
                byFace.set(face, entry);
            }
            const fromHits = split.bounceSource === 'cascades' ? hitsWithASurface : 0;
            const network = split.network;
            if (bounceSource === 'network') {
                if (!network) failures.push(`${what}: the network was asked for and Split RC has none`);
                else if (firstFrameOn === null) failures.push(`${what}: the network's gate never opened in ${FRAMES} frames, so its answers were never added`);
            }
            const laneCount = records.sources.length;
            return {
                bounceSource: split.bounceSource,
                tracePath: split.tracePath,
                samples,
                groups: measured,
                raysTraced: { fromPixels, fromHits, total: fromPixels + fromHits, atMost: split.counters['rays a frame at most'] },
                addedOverSettledByFace: Object.fromEntries([...byFace].sort().map(([face, { hits, sum }]) => [face, { hits, mean: round(sum / hits) }])),
                network: network
                    ? {
                          lanes: laneCount,
                          askedLanes,
                          wastedShare: round(1 - askedLanes / laneCount),
                          bufferBytes: network.bytes,
                          precision: network.precision,
                          weights: network.weightCount,
                          firstFrameOn,
                      }
                    : null,
            };
        } finally {
            screen.dispose();
        }
    } finally {
        platform.dispose();
    }
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    // The adapter's limits and features, as a host does (shader-f16 lets the network run in f16).
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const failures: string[] = [];
    const box = { cascades: await runScene(device, failures, BOX, 'cascades'), network: await runScene(device, failures, BOX, 'network') };
    const furnace = { cascades: await runScene(device, failures, FURNACE, 'cascades'), network: await runScene(device, failures, FURNACE, 'network') };
    const data = {
        side: SIDE,
        frames: FRAMES,
        settings: SPLIT_SETTINGS,
        box,
        furnace,
        raysNetworkOverCascades: { box: round(box.network.raysTraced.total / box.cascades.raysTraced.total), furnace: round(furnace.network.raysTraced.total / furnace.cascades.raysTraced.total) },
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
