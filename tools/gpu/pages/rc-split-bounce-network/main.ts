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
 * **3. Training on the rays' own hits** (`hitSamples`, the arm
 * `network + hits`, 4,096 rays a frame): the same two scenes again. Each
 * frame that many rays start at hits of last frame's rays, in the tail of
 * the ray lanes behind the screen's, and the network also trains on what
 * they bring back. Recorded for the tail at the end: how many of its lanes
 * got a ray, how many hit, and its targets (π × each ray's light) over the
 * exact settled light those rays should bring, the furnace check of the
 * estimator on the GPU.
 *
 * Nothing is tuned to the answers: the light is recorded, and judged only
 * where #152's design makes a claim. It fails on real faults: device errors,
 * irradiance that is not a finite number, a compared pixel with no light
 * known at the end, the network asked for and not used (no `'network'`
 * solver, or a gate that never opened), the network's training rays asked
 * for and not traced, or traced with no rays at all (`hitSamples: 0`
 * must leave the lanes as they were), and a training ray whose packed
 * normal is not its start's face's (`HIT_NORMAL_TOLERANCE`). And on the
 * claims (`HIT_CHECKS`), in the closed box:
 * - the faces the camera never sees get, at the hits, a bounce closer to
 *   the exact one with the training rays than without;
 * - the faces it sees are not further from it than without, by more than
 *   `seenFacesSlack`;
 * - the box's light is still the exact answer, within `boxLightTolerance`.
 *
 * Correctness only, nothing timed. Needs the optional sibling
 * `@pathtracer/mlp` (test.json). Through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "152 rc-split-bounce-network" -- node tools/gpu/run.ts --filter rc-split-bounce-network`.
 */

import type { LightDescriptor, SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { SplitRcBounceSource, SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { SplitRcTechnique } from '../../../../packages/radiance-cascades/src/technique.ts';
import { packAlbedo, RESULT_FLOAT, unpackAlbedo } from '../../../../packages/radiance-cascades/src/transport.ts';
import { unpackHitNormal } from '../../../../packages/radiance-cascades/src/wgsl/hit-samples.ts';
import { NO_RAY, RAY_BYTES, RAY_FLOAT } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { readLanes } from '../rc-split-shared/lanes.ts';
import { IDENTITY, rectangle, soupMesh } from '../rc-split-shared/platform.ts';
import { readBuffer } from '../rc-split-shared/util.ts';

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

/** The network's training rays from hits a frame in the arm that has them: #152's experiment's count. */
const HIT_SAMPLES = 4096;

/** One run's Split RC: where its bounce comes from and, with the network, the training rays from hits a frame. */
interface Arm {
    readonly name: string;
    readonly bounceSource: SplitRcBounceSource;
    readonly hitSamples: number;
}

const ARMS = {
    cascades: { name: 'cascades', bounceSource: 'cascades', hitSamples: 0 },
    network: { name: 'network', bounceSource: 'network', hitSamples: 0 },
    networkHits: { name: 'network + hits', bounceSource: 'network', hitSamples: HIT_SAMPLES },
} as const satisfies Record<string, Arm>;

/**
 * How far a training ray's packed normal may be from its start's face's, as 1 − their dot product: the
 * packing's steps are about 3e-5 radians apart (`NORMAL_STEPS`), and the transport's normal is the
 * face's to float precision. A wrong normal is off by far more.
 */
const HIT_NORMAL_TOLERANCE = 1e-6;

/**
 * How far off its face a training ray may start, in metres: rays are lifted off their surface by a
 * twentieth of the probe spacing there (`RAY_ORIGIN_OFFSET`), 3 mm at these settings' finest level and
 * 2.5 cm at their coarsest; 5 cm leaves room and is still far less than any face's size.
 */
const RAY_START_LIFT = 0.05;

/**
 * The limits of #152's claims about the training rays, in the closed box, at the run's last frame. Set
 * by the lead's design (pmndrs/gi#152), not fitted to a run:
 * - `seenFacesSlack`: the faces the camera sees may come out this much further from their exact
 *   bounce with the training rays (a share of the bounce): a quarter of the batch then trains on
 *   rays, not pixels, and the network's own frame-to-frame wander is a point or two;
 * - `boxLightTolerance`: the box's light over its exact answer, within this of 1.
 */
const HIT_CHECKS = { seenFacesSlack: 0.02, boxLightTolerance: 0.03 } as const;

/**
 * The training rays' targets (π × each ray's light) over π × the exact settled light those rays should
 * bring, summed, at the run's last frame: within this of 1, in the box and in the furnace. A target
 * holds the network's bounce at the ray's hit, so it is exact only once the network is. Chosen from
 * the runs of 2026-12-01 on the M5 Pro (box 0.997, furnace 0.988 before the training samples were
 * moved to the surface; box 0.986 to 0.996 and furnace 0.985 to 0.987 over four runs after); a new
 * limit, for the lead to keep or change.
 */
const TAIL_TARGET_TOLERANCE = 0.03;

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
    /**
     * The face a surface point lies on, named as a hit's normal there is (the side the rays come
     * from: `+y` for a floor), or null off every face. With its unit normal.
     */
    faceOf(position: ArrayLike<number>): { face: string; normal: Vector } | null;
    /** How far a point is from the plane of the face with this unit normal (`faceName`), or null for a normal no face of the scene has. */
    distanceToFace(position: ArrayLike<number>, normal: Vector): number | null;
}

/** A face's name from its unit normal along an axis, as the hits are grouped: `+x`, `-y` and so on. */
function faceName(normal: ArrayLike<number>): string {
    const axis = [0, 1, 2].reduce((best, candidate) => (Math.abs(normal[candidate]) > Math.abs(normal[best]) ? candidate : best), 0);
    return `${normal[axis] > 0 ? '+' : '-'}${'xyz'[axis]}`;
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
    faceOf(position) {
        // The nearest of the six planes, its normal pointing into the box (where every ray comes from).
        let best: { distance: number; normal: Vector } | null = null;
        for (let axis = 0; axis < 3; axis++) {
            for (const [plane, inward] of [
                [BOX_LOW[axis], 1],
                [BOX_LOW[axis] + BOX_SIZE[axis], -1],
            ] as const) {
                const distance = Math.abs(position[axis] - plane);
                if (!best || distance < best.distance) {
                    const normal: Vector = [0, 0, 0];
                    normal[axis] = inward;
                    best = { distance, normal };
                }
            }
        }
        // Rays start a few millimetres off their face (the lift); a point farther than this is on none.
        if (!best || best.distance > 0.05) return null;
        return { face: faceName(best.normal), normal: best.normal };
    },
    distanceToFace(position, normal) {
        // An inward normal +axis is the face at the box's low side on that axis, -axis the high side's.
        const axis = [0, 1, 2].reduce((best, candidate) => (Math.abs(normal[candidate]) > Math.abs(normal[best]) ? candidate : best), 0);
        const plane = normal[axis] > 0 ? BOX_LOW[axis] : BOX_LOW[axis] + BOX_SIZE[axis];
        return Math.abs(position[axis] - plane);
    },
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
    faceOf(position) {
        if (Math.abs(position[1]) < 0.05) return { face: '+y', normal: [0, 1, 0] };
        if (Math.abs(position[1] - FURNACE_CEILING_Y) < 0.05) return { face: '-y', normal: [0, -1, 0] };
        return null;
    },
    distanceToFace(position, normal) {
        if (Math.abs(normal[1]) < 0.5) return null;
        return Math.abs(position[1] - (normal[1] > 0 ? 0 : FURNACE_CEILING_Y));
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

/** The training rays from hits of a run's last frame (the tail of the lanes behind the screen's). */
interface TailRecord {
    /** Tail lanes, and those that got a ray (a hit of the frame before to start from). */
    lanes: number;
    withRay: number;
    /** Rays that hit a surface; the rest left the scene. */
    hits: number;
    /** Rays whose start is not on the face their packed normal names (within `RAY_START_LIFT`): a fault. */
    offFace: number;
    /** Rays whose packed normal is not the normal of a face of the scene (`HIT_NORMAL_TOLERANCE`): a fault. */
    wrongNormal: number;
    /** The tail's targets (π × each ray's light) over π × the exact settled light those rays should bring, summed over the rays and channels. */
    targetOverExact: number;
    /** How many tail rays started on each face. */
    startsByFace: Record<string, number>;
}

interface RunRecord {
    arm: string;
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
    /** The faces with pixels on screen: the ones the network trains on from the screen. */
    seenFaces: string[];
    /** With training rays from hits: the last frame's (`TailRecord`). Null without. */
    tail: TailRecord | null;
    /** The solver's ray lanes: the screen's, and every traced one (more by the training rays), and the lanes' buffer's bytes. */
    lanes: { screen: number; traced: number; bufferBytes: number };
}

async function runScene(device: GPUDevice, failures: string[], page: PageScene, arm: Arm): Promise<RunRecord> {
    const { bounceSource, hitSamples } = arm;
    const what = `${page.name}, '${arm.name}'`;
    const platform = new GIPlatformImpl(device, { label: `rc-split-bounce-network ${what}` });
    try {
        const split = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_SETTINGS, bounceSource, hitSamples }));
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
            const seenFaces = new Set<string>();
            const comparedGroups = async (): Promise<Map<string, number[]>> => {
                if (groups) return groups;
                const texture = split.worldPositions;
                if (!texture) throw new Error(`${what}: no world positions`);
                const bytes = await readTexture(device, texture, 16, SIDE, SIDE);
                const positions = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
                const found = new Map<string, number[]>();
                for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
                    if (positions[pixel * 4 + 3] <= 0) continue;
                    const position = positions.subarray(pixel * 4, pixel * 4 + 3);
                    const face = page.faceOf(position);
                    if (face) seenFaces.add(face.face);
                    const group = page.groupOf(position);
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
            const screenLanes = solver?.rays.grid?.lanes;
            if (!solver || !lanes || screenLanes === undefined) throw new Error(`${what}: no solver or rays after ${FRAMES} frames`);
            const records = await readLanes(device, lanes, solver.rays.placement);
            // The training rays are asked for with the network only, and nothing else may grow the lanes.
            const expectedHitSamples = split.bounceSource === 'network' ? hitSamples : 0;
            if (solver.rays.hitSamples !== expectedHitSamples || records.sources.length !== screenLanes + expectedHitSamples) {
                failures.push(`${what}: ${expectedHitSamples} training rays a frame asked for; the solver traces ${solver.rays.hitSamples}, its lanes' buffer holds ${records.sources.length} lanes for ${screenLanes} on screen`);
            }
            let fromPixels = 0;
            let hitsWithASurface = 0;
            let askedLanes = 0;
            const byFace = new Map<string, { hits: number; sum: number }>();
            const resultFloats = records.results.length / records.sources.length;
            // The screen's lanes only: the training rays' tail behind them is read below.
            for (let lane = 0; lane < screenLanes; lane++) {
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
                const face = faceName(normal);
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
            const laneCount = screenLanes;
            const tail = expectedHitSamples > 0 ? await readTail(device, solver.rays.buffers!.rays!, records, screenLanes, page, what, failures) : null;
            return {
                arm: arm.name,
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
                seenFaces: [...seenFaces].sort(),
                tail,
                lanes: { screen: screenLanes, traced: solver.rays.tracedLanes, bufferBytes: lanes.size },
            };
        } finally {
            screen.dispose();
        }
    } finally {
        platform.dispose();
    }
}

/**
 * The last frame's training rays from hits: the tail of the lanes behind the screen's
 * (`wgsl/hit-samples.ts`). Each ray's start is read from the rays' buffer and its normal from the
 * lane's source word; its result says what it hit and the light it brought back.
 */
async function readTail(
    device: GPUDevice,
    rays: GPUBuffer,
    records: Awaited<ReturnType<typeof readLanes>>,
    screenLanes: number,
    page: PageScene,
    what: string,
    failures: string[],
): Promise<TailRecord> {
    const rayFloats = new Float32Array(await readBuffer(device, rays));
    const rayStride = RAY_BYTES / 4;
    const resultFloats = records.results.length / records.sources.length;
    const tail: TailRecord = { lanes: records.sources.length - screenLanes, withRay: 0, hits: 0, offFace: 0, wrongNormal: 0, targetOverExact: 0, startsByFace: {} };
    let targetSum = 0;
    let exactSum = 0;
    for (let lane = screenLanes; lane < records.sources.length; lane++) {
        const packed = records.sources[lane];
        if (packed === NO_RAY) continue;
        tail.withRay += 1;
        const origin = [0, 1, 2].map((axis) => rayFloats[lane * rayStride + RAY_FLOAT.origin + axis]);
        const normal = unpackHitNormal(packed);
        // Every face of both scenes is square to an axis: the packed normal must be that axis, and the
        // start must lie on the face it names, lifted off it by no more than RAY_START_LIFT.
        const face = faceName(normal);
        const axisNormal: Vector = [0, 0, 0];
        axisNormal['xyz'.indexOf(face[1])] = face[0] === '+' ? 1 : -1;
        const alignment = normal[0] * axisNormal[0] + normal[1] * axisNormal[1] + normal[2] * axisNormal[2];
        const startDistance = page.distanceToFace(origin, axisNormal);
        if (!(1 - alignment <= HIT_NORMAL_TOLERANCE) || startDistance === null) tail.wrongNormal += 1;
        else if (!(startDistance <= RAY_START_LIFT)) tail.offFace += 1;
        else tail.startsByFace[face] = (tail.startsByFace[face] ?? 0) + 1;
        const base = lane * resultFloats;
        const distance = records.results[base + RESULT_FLOAT.distance];
        const hitNormal = [0, 1, 2].map((axis) => records.results[base + RESULT_FLOAT.normal + axis]) as Vector;
        if (!(distance >= 0) || hitNormal[0] ** 2 + hitNormal[1] ** 2 + hitNormal[2] ** 2 < 0.5) continue;
        tail.hits += 1;
        // The target is π × the ray's light; the exact one π × the settled light of what it hit. π cancels.
        const { own, settledBounce } = page.hitLight(hitNormal);
        for (let channel = 0; channel < 3; channel++) {
            targetSum += records.results[base + RESULT_FLOAT.radiance + channel];
            exactSum += own[channel] + settledBounce[channel];
        }
    }
    tail.targetOverExact = round(exactSum > 0 ? targetSum / exactSum : 0);
    if (tail.withRay === 0) failures.push(`${what}: none of the ${tail.lanes} training rays from hits got a ray in the last frame`);
    if (tail.offFace > 0) failures.push(`${what}: ${tail.offFace} training rays start off the face their normal names`);
    if (tail.wrongNormal > 0) failures.push(`${what}: ${tail.wrongNormal} training rays carry a normal no face of the scene has`);
    return tail;
}

/** A run's bounce at the hits, over the exact settled bounce, its error averaged over a set of faces (weighted by their hits). */
function facesError(run: RunRecord, faces: readonly string[]): { error: number; hits: number } {
    let error = 0;
    let hits = 0;
    for (const face of faces) {
        const entry = run.addedOverSettledByFace[face];
        if (!entry) continue;
        error += Math.abs(entry.mean - 1) * entry.hits;
        hits += entry.hits;
    }
    return { error: hits > 0 ? round(error / hits) : 0, hits };
}

/**
 * #152's claims about the training rays, in the closed box (`HIT_CHECKS`): the faces the camera never
 * sees closer to their exact bounce, the faces it sees no further, the box's light still exact.
 */
function judgeHits(failures: string[], without: RunRecord, withHits: RunRecord): Record<string, unknown> {
    const faces = Object.keys(withHits.addedOverSettledByFace);
    const seen = faces.filter((face) => without.seenFaces.includes(face));
    const unseen = faces.filter((face) => !without.seenFaces.includes(face));
    const unseenWithout = facesError(without, unseen);
    const unseenWith = facesError(withHits, unseen);
    const seenWithout = facesError(without, seen);
    const seenWith = facesError(withHits, seen);
    if (unseen.length === 0) failures.push('glowing box: the camera sees every face, so the training rays have nothing to show');
    else if (!(unseenWith.error < unseenWithout.error)) {
        failures.push(`glowing box: the faces the camera never sees (${unseen.join(' ')}) are ${unseenWith.error} off their exact bounce with the training rays, ${unseenWithout.error} without`);
    }
    if (!(seenWith.error <= seenWithout.error + HIT_CHECKS.seenFacesSlack)) {
        failures.push(`glowing box: the faces the camera sees (${seen.join(' ')}) are ${seenWith.error} off their exact bounce with the training rays, ${seenWithout.error} without (slack ${HIT_CHECKS.seenFacesSlack})`);
    }
    const boxLight = withHits.groups['face middles']?.meanOverSettled ?? Number.NaN;
    if (!(Math.abs(boxLight - 1) <= HIT_CHECKS.boxLightTolerance)) {
        failures.push(`glowing box: with the training rays its light is ${boxLight} of the exact answer (within ${HIT_CHECKS.boxLightTolerance} of 1 expected)`);
    }
    return {
        seenFaces: seen,
        unseenFaces: unseen,
        unseenError: { without: unseenWithout.error, withHits: unseenWith.error, hits: unseenWith.hits },
        seenError: { without: seenWithout.error, withHits: seenWith.error, hits: seenWith.hits },
        boxLightOverExact: { without: without.groups['face middles']?.meanOverSettled ?? null, withHits: boxLight },
        checks: HIT_CHECKS,
    };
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
    const runArms = async (page: PageScene) => ({
        cascades: await runScene(device, failures, page, ARMS.cascades),
        network: await runScene(device, failures, page, ARMS.network),
        networkHits: await runScene(device, failures, page, ARMS.networkHits),
    });
    const box = await runArms(BOX);
    const furnace = await runArms(FURNACE);
    const hitChecks = judgeHits(failures, box.network, box.networkHits);
    for (const [scene, run] of [['glowing box', box.networkHits], ['sunlit furnace', furnace.networkHits]] as const) {
        const targetOverExact = run.tail?.targetOverExact ?? Number.NaN;
        if (!(Math.abs(targetOverExact - 1) <= TAIL_TARGET_TOLERANCE)) {
            failures.push(`${scene}: the training rays' targets are ${targetOverExact} of the exact light they should bring (within ${TAIL_TARGET_TOLERANCE} of 1 expected)`);
        }
    }
    const data = {
        side: SIDE,
        frames: FRAMES,
        settings: SPLIT_SETTINGS,
        hitSamples: HIT_SAMPLES,
        box,
        furnace,
        hitChecks,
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
