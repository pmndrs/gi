/**
 * Split RC's second bounce from its own hash grid (`bounceSource:
 * 'hit-grid'`, `packages/radiance-cascades/src/hit-grid.ts`) against its own
 * cascades (`'cascades'`), on scenes whose light is known exactly.
 *
 * **1. The closed glowing box** (rc-split-bounce-network's and
 * rc-split-bounce-world-cache's): 3 m × 2 m × 3 m, every face glowing and
 * reflecting half the light, a black sky. Every point settles at
 * `glow / (1 − ρ)`, ρ the albedo the platform packs into a ray's result
 * (512 / 1023): 2.002 times the glow. Three arms: the cascades, the hit grid
 * filled from the screen alone, and the hit grid with 4,096 training rays a
 * frame from the rays' own hits (`hitSamples`). Recorded: the light over
 * exact at the compared pixels (face middles), at frames 30 to 480; the
 * bounce added at the last frame's hits over the exact settled bounce there,
 * by face, split into the faces the camera sees and those it never sees; the
 * hits the grid knew and missed (`readStats().surfaceLight`); the grid's
 * cells, born, freed and dropped samples.
 *
 * **2. The sunlit furnace** (the same pages'): a floor and a ceiling 3 m
 * apart, 400 m wide, ρ = 0.5, a sun straight down, a black sky. The floor
 * settles at `Ld / (1 − ρ²)`, the ceiling at `ρ` times that. The same arms.
 *
 * **3. A thin wall:** a closed room 4 m × 2 m × 3 m split by a wall 2 cm
 * thick at x = 0.10 to 0.12, inside one of the grid's 25 cm cubes. The west
 * half's ceiling glows; the east half has nothing that glows, so its exact
 * light is 0. The camera looks at the wall from the lit half for 240 frames
 * (the grid fills there), then from the dark half for 300 more. The wall's
 * two faces point opposite ways, so the grid keeps them in separate cells:
 * a hit on the dark face must get no light from the grid. The floor, the
 * ceiling and the side walls on both sides of the wall do share cubes of the
 * same direction (the key cannot tell them apart); that leak, one cube wide,
 * is measured: the dark half's light over the lit half's, at its pixels and
 * at its hits within and beyond the shared cubes. The cascades run the same
 * for comparison (their second-bounce probes are 25 cm cubes too). In the
 * dark half's frames the lit half's cells get no samples, so after the grid's
 * `maxAge` (240 frames) they are freed: counted.
 *
 * **4. A full table:** the box with a table of 64 cells, far fewer than its
 * faces need. Samples must be dropped (counted), the light never comes out
 * above exact, nothing may be not a number. In the box every cell has the
 * same answer, so it cannot show one key's light read from another's cell;
 * the glowing panel below (6) can: there each floor cell's irradiance is the
 * panel's at that place, known exactly and fed by no bounce, so a hit that
 * reads a cell gives that cell's irradiance back (`π × light / albedo`),
 * which is compared with the exact one at the hit. With 64 cells that error,
 * over the hits that found a cell, may be at most `LIMITS.fullTableOwnCells`
 * above the default table's.
 *
 * **5. The buffers:** prepared with the hit grid, the technique makes the
 * buffers it makes with the cascades on the separate passes and one more,
 * `Split RC hit grid`.
 *
 * **6. The training rays' directions:** the box above glows alike in every
 * direction, so it cannot tell a cosine-distributed ray from any other. Here
 * a floor (albedo 0.5) is lit by one glowing panel 1.5 m above it that
 * reflects nothing, under a black sky: a training ray from the floor brings
 * the panel's glow or nothing, and its target, π × that, has as its expected
 * value the panel's irradiance at the ray's start, which Lambert's polygon
 * formula gives exactly. The targets of every training ray over 56 read
 * frames, summed, over the exact irradiance at their starts, summed, must be
 * 1 within `LIMITS.wallTargets`. Rays drawn evenly over the half sphere would
 * bring `½ × glow × the panel's solid angle` instead, about half as much for
 * a panel overhead; the page records what that would come to on the same
 * starts, to show the check would see it. Rays start at the hits of the
 * screen's rays on the floor (the panel, reflecting nothing, is never a
 * start).
 *
 * **7. The response to scene changes** (`hitGrid.changeKeptSamples`): the
 * glowing panel's floor with a small lamp above the panel, its reach 0.5 m,
 * so its change box lies in front of the floor's cells and behind some of
 * the panel's. After 100 frames (the cells at the cap of 64) the lamp gets
 * brighter. Every cell that held the cap before that frame is judged against
 * the CPU's rule (`hitGridCellTouchedByChanges`, on the cell's place read
 * back and the boxes the frame constants held): with the response on (1
 * sample kept), a cell the rule says the box touches must be below the cap
 * after the frame and every other cell at it, within `LIMITS.changeMismatch`
 * of the compared cells; some of each are required. With the response off,
 * no cell may drop below the cap.
 *
 * **8. Seeding new probes** (`hitGrid.newProbeSeedRays`, pmndrs/gi#153): the
 * box at one ray per 4 × 4 pixels, the camera turned half a turn after 240
 * frames, to the box's other corner, which no probe covered. The faces' light
 * over exact in the turn's frame and the few after it, seeding (half a ray's
 * worth) and not. Seeding must give the turn's own frame its exact light
 * within `LIMITS.seededFirstFrame`. The box's light is as right without
 * seeding (a new probe's empty directions are left out of its light), so the
 * light cannot show that the seed works; the history can. After the turn's
 * frame the directions of every probe born in it (first three cascades) are
 * read back: with seeding at least `LIMITS.seededShare` of them must hold the
 * seed's half ray (rays of their own count whole), and those holding the seed
 * alone the box's exact light within `LIMITS.seedLight`; without seeding,
 * none may hold half a ray.
 *
 * Fails on real faults (device errors, light that is not a finite number, a
 * compared pixel with no light known at the end, the hit grid asked for and
 * not used, no hit looked up) and on the limits in `LIMITS`, each said there
 * with what it was chosen from. Correctness only, nothing timed. Through the
 * lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "151 rc-split-bounce-hit-grid" -- node tools/gpu/run.ts --filter rc-split-bounce-hit-grid`.
 */

import type { LightHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { Aabb } from '../../../../packages/core/src/platform/contract/math.ts';
import type { LightDescriptor, SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { SplitRcChanges } from '../../../../packages/radiance-cascades/src/history.ts';
import { HIT_GRID_CELL_WORD, HIT_GRID_CELL_WORDS, HIT_GRID_HEADER_WORDS, hitGridCellTouchedByChanges, hitGridUnpackPlace, type SplitRcHitGridSettings } from '../../../../packages/radiance-cascades/src/hit-grid-rule.ts';
import type { SplitRcHitGridStats } from '../../../../packages/radiance-cascades/src/hit-grid.ts';
import { BIN_SUMS_BYTES, BIN_SUMS_FLOAT } from '../../../../packages/radiance-cascades/src/wgsl/deposits.ts';
import { CHANGE_BOX_BYTES, CHANGE_BOX_OFFSET, FRAME_OFFSET, SPLIT_RC_MAX_CHANGE_BOXES } from '../../../../packages/radiance-cascades/src/wgsl/probes.ts';
import { readState } from '../rc-split-shared/probes.ts';
import type { SplitRcBounceSource, SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { SplitRcTechnique } from '../../../../packages/radiance-cascades/src/technique.ts';
import { packAlbedo, RESULT_FLOAT, unpackAlbedo } from '../../../../packages/radiance-cascades/src/transport.ts';
import { unpackHitNormal } from '../../../../packages/radiance-cascades/src/wgsl/hit-samples.ts';
import { NO_RAY, RAY_BYTES, RAY_FLOAT } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { readLanes, type LaneData } from '../rc-split-shared/lanes.ts';
import { IDENTITY, rectangle, soupMesh } from '../rc-split-shared/platform.ts';
import { readBuffer } from '../rc-split-shared/util.ts';

type Vector = [number, number, number];

/** Every scene's surfaces reflect half the light. */
const ALBEDO = 0.5;
/** The albedo every bounce multiplies a hit's light by: as the platform packs it into a ray's result, 10 bits (512 / 1023). */
const PACKED_ALBEDO = unpackAlbedo(packAlbedo([ALBEDO, ALBEDO, ALBEDO]))[0];

/** rc-split-bounce-network's Split RC settings: rc-split-bounce's box's, with room for the furnace's probes. */
const SPLIT_SETTINGS: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 32768, decay: 0.7, secondBounce: true, changeKeptRays: null };
const SIDE = 256;
/** The frames the light is recorded at; the last is the run's end. */
const RECORD_AT = [30, 60, 120, 240, 480] as const;
const FRAMES = RECORD_AT[RECORD_AT.length - 1];
/** The training rays from hits a frame in the arm that has them: #152's count. */
const HIT_SAMPLES = 4096;

const round = (value: number, digits = 4): number => Number(value.toFixed(digits));

interface Arm {
    readonly name: string;
    readonly bounceSource: SplitRcBounceSource;
    readonly hitSamples: number;
    readonly hitGrid?: Partial<SplitRcHitGridSettings>;
}

const ARMS = {
    cascades: { name: 'cascades', bounceSource: 'cascades', hitSamples: 0 },
    grid: { name: 'hit grid', bounceSource: 'hit-grid', hitSamples: 0 },
    gridHits: { name: 'hit grid + hits', bounceSource: 'hit-grid', hitSamples: HIT_SAMPLES },
    fullTable: { name: 'hit grid + hits, 64 cells', bounceSource: 'hit-grid', hitSamples: HIT_SAMPLES, hitGrid: { cells: 64 } },
} as const satisfies Record<string, Arm>;

/**
 * The limits this page judges, chosen from what the page measured on an
 * Apple M5 Pro (the run in PROGRESS, 2026-12-01), each with the margin it
 * leaves; they are new and for the lead to keep or change (DECISIONS):
 */
const LIMITS = {
    /** The box's light with the hit grid and its training rays, over exact: within this of 1 at the last frame (measured 0.9992). */
    boxLightTolerance: 0.01,
    /** The furnace's floor and ceiling with the hit grid and its training rays, over exact: within this of 1. */
    furnaceLightTolerance: 0.05,
    /** At the box's hits, the faces the camera never sees: the bounce added over the exact one, within this of 1 on average (with the training rays; measured 0.0001). */
    unseenFacesError: 0.01,
    /** A full table: the box's light and every face's bounce at hits may come out at most this much above exact (no cell holds another key's light). */
    fullTableAboveExact: 0.03,
    /**
     * The glowing panel: the training rays' targets over the exact irradiance at their starts, summed,
     * within this of 1 (measured 0.982 to 1.035 over ten runs of about 62,000 rays each; rays evenly
     * over the half sphere would give 0.655, the data's `uniformOverExact`).
     */
    wallTargets: 0.06,
    /**
     * The glowing panel with a table of 64 cells: the mean error of the irradiance the hits read from
     * their cells, against the exact one at each hit (weighted by the light), may be this much above
     * the default table's (measured 0.116 to 0.136 with 64 cells, 0.125 to 0.139 with the default;
     * another key's cell would put a floor point's irradiance at another distance from the panel,
     * tens of percent off).
     */
    fullTableOwnCells: 0.05,
    /**
     * The thin wall, the first frame from the dark half, before any of its samples reached the grid:
     * the light at hits on the wall's dark face and beyond the shared cubes, over the lit half's.
     * Separate cells (the face) and cubes the lit half never reached: none at all.
     */
    darkFirstFrame: 0,
    /**
     * The thin wall, every recorded frame after: the dark half's pixel light over the lit half's may
     * be at most this much more with the grid than with the cascades. Light reaches the dark half
     * through Split RC's own probes, which span the wall too (the cascades' arm measured 0.125 of the
     * lit half's light at the first frame and 0.06 at the tenth), and the grid then learns it from
     * the screen; the grid's own leak must not add to that. The grid measured 0.001 to 0.024 less.
     */
    darkOverCascades: 0.01,
    /**
     * The response to changes (7): the share of the compared cells whose cut on the GPU may differ from
     * the CPU's rule. The GPU tests in f32 and the CPU in f64, so a cell right on the edge of the cone
     * may go either way; a broken test or a missing cut differs on many.
     */
    changeMismatch: 0.005,
    /**
     * Seeding new probes (8): the box's faces in the turn's own frame, with seeding, over exact, within
     * this of 1 (measured 0.9976; 0.9987 without seeding: the box cannot show a dark start).
     */
    seededFirstFrame: 0.05,
    /**
     * Seeding new probes (8): the share of the directions of the turn's new probes (first three cascades)
     * that hold a seed. The grid knows every face of the box, so nearly all should; a probe whose
     * three tries all miss (`hitGridSeedPoints`) keeps empty directions.
     */
    seededShare: 0.9,
    /** Seeding new probes (8): a direction with the seed alone holds E / π of its cell, which in the box is its exact light, within this. */
    seedLight: 0.03,
} as const;

// ---------------------------------------------------------------------------
// The scenes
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
    /** For a ray's hit with this normal: the light it sends back by itself, and the bounce's settled light there, a channel each. */
    hitLight(normal: Vector): { own: Vector; settledBounce: Vector };
}

/** A face's name from its unit normal along an axis: `+x`, `-y` and so on. */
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
};

const FURNACE_HALF_WIDTH = 200;
const FURNACE_CEILING_Y = 3;
const FURNACE_SUN_INTENSITY = 4;
const FURNACE_REACH = 6;
const FURNACE_SUN: LightDescriptor = { type: 'directional', direction: [0, -1, 0], color: [1, 1, 1], intensity: FURNACE_SUN_INTENSITY, castsShadows: false, label: 'furnace sun' };

function quad(scene: SceneApi, label: string, corners: readonly Vector[], normal: Vector, material: ReturnType<SceneApi['createMaterial']>): void {
    const mesh = scene.createMesh({ positions: new Float32Array(corners.flat()), normals: new Float32Array([...normal, ...normal, ...normal, ...normal]), indices: new Uint32Array([0, 1, 2, 0, 2, 3]), label });
    scene.createInstance({ mesh, materials: [material], transform: IDENTITY, label });
}

const FURNACE: PageScene = {
    name: 'sunlit furnace',
    describe(scene) {
        const half = FURNACE_HALF_WIDTH;
        const material = (label: string) => scene.createMaterial({ albedo: [ALBEDO, ALBEDO, ALBEDO], label });
        quad(scene, 'floor', [[-half, 0, half], [half, 0, half], [half, 0, -half], [-half, 0, -half]], [0, 1, 0], material('floor'));
        quad(scene, 'ceiling', [[-half, FURNACE_CEILING_Y, -half], [half, FURNACE_CEILING_Y, -half], [half, FURNACE_CEILING_Y, half], [-half, FURNACE_CEILING_Y, half]], [0, -1, 0], material('ceiling'));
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
        // The floor's direct light is the transport's (the material's albedo, not packed); every bounce after it goes
        // through a hit's packed albedo. A floor pixel sees the ceiling, a ceiling pixel the floor.
        const direct = (ALBEDO * FURNACE_SUN_INTENSITY) / Math.PI;
        const floor = direct / (1 - PACKED_ALBEDO * PACKED_ALBEDO);
        return group === 'floor' ? PACKED_ALBEDO * floor : floor;
    },
    hitLight(normal) {
        const direct = (ALBEDO * FURNACE_SUN_INTENSITY) / Math.PI;
        const floor = direct / (1 - PACKED_ALBEDO * PACKED_ALBEDO);
        const facesUp = normal[1] > 0;
        const own = facesUp ? direct : 0;
        const bounce = facesUp ? PACKED_ALBEDO * PACKED_ALBEDO * floor : PACKED_ALBEDO * floor;
        return { own: [own, own, own], settledBounce: [bounce, bounce, bounce] };
    },
};

// The thin wall's room: x from -2 to 2, y from 0 to 2, z from -1.5 to 1.5; the wall from x = 0.10 to 0.12.
const ROOM_LOW: Vector = [-2, 0, -1.5];
const ROOM_HIGH: Vector = [2, 2, 1.5];
const WALL_LIT_X = 0.1;
const WALL_DARK_X = 0.12;
/** The end of the grid's cube that holds the wall (25 cm cubes from x = 0): the dark half's surfaces short of it share cubes with the lit half's. */
const SHARED_CUBE_END_X = 0.25;
const WALL_GLOW: Vector = [1, 1, 1];
const LIT_CAMERA: PageCamera = { position: [-1, 1.2, 0.3], target: [WALL_LIT_X, 0.4, 0], fovYDeg: 90, near: 0.01, far: 8 };
const DARK_CAMERA: PageCamera = { position: [1.2, 1.2, 0.3], target: [WALL_DARK_X, 0.4, 0], fovYDeg: 90, near: 0.01, far: 8 };
const THIN_WALL_LIT_FRAMES = 240;
const THIN_WALL_DARK_FRAMES = 300;
/** Frames after the switch to the dark half at which its light is recorded. */
const THIN_WALL_RECORD_AT = [1, 10, 30, 120, 300] as const;

function describeThinWall(scene: SceneApi): void {
    const plain = scene.createMaterial({ albedo: [ALBEDO, ALBEDO, ALBEDO], doubleSided: true, label: 'room' });
    const glowing = scene.createMaterial({ albedo: [ALBEDO, ALBEDO, ALBEDO], emissive: WALL_GLOW, emissiveIntensity: 1, doubleSided: true, label: 'lit ceiling' });
    const [x0, y0, z0] = ROOM_LOW;
    const [x1, y1, z1] = ROOM_HIGH;
    const add = (label: string, positions: number[], material: ReturnType<SceneApi['createMaterial']>) =>
        scene.createInstance({ mesh: soupMesh(scene, positions, label), materials: [material], transform: IDENTITY, label });
    add('floor and walls', [
        ...rectangle([x0, y0, z0], [x1 - x0, 0, 0], [0, 0, z1 - z0]),
        ...rectangle([x0, y0, z0], [x1 - x0, 0, 0], [0, y1 - y0, 0]),
        ...rectangle([x0, y0, z1], [x1 - x0, 0, 0], [0, y1 - y0, 0]),
        ...rectangle([x0, y0, z0], [0, 0, z1 - z0], [0, y1 - y0, 0]),
        ...rectangle([x1, y0, z0], [0, 0, z1 - z0], [0, y1 - y0, 0]),
        // The dark half's ceiling.
        ...rectangle([WALL_LIT_X, y1, z0], [x1 - WALL_LIT_X, 0, 0], [0, 0, z1 - z0]),
    ], plain);
    add('lit ceiling', rectangle([x0, y1, z0], [WALL_LIT_X - x0, 0, 0], [0, 0, z1 - z0]), glowing);
    // The wall: a closed slab from floor to ceiling and side to side, a little into each, so no ray slips past an edge.
    const margin = 0.01;
    const low: Vector = [WALL_LIT_X, y0 - margin, z0 - margin];
    const size: Vector = [WALL_DARK_X - WALL_LIT_X, y1 - y0 + 2 * margin, z1 - z0 + 2 * margin];
    add('wall', [
        ...rectangle(low, [0, 0, size[2]], [0, size[1], 0]),
        ...rectangle([low[0] + size[0], low[1], low[2]], [0, 0, size[2]], [0, size[1], 0]),
        ...rectangle(low, [size[0], 0, 0], [0, 0, size[2]]),
        ...rectangle([low[0], low[1] + size[1], low[2]], [size[0], 0, 0], [0, 0, size[2]]),
        ...rectangle(low, [size[0], 0, 0], [0, size[1], 0]),
        ...rectangle([low[0], low[1], low[2] + size[2]], [size[0], 0, 0], [0, size[1], 0]),
    ], plain);
    scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
}

// ---------------------------------------------------------------------------
// A run
// ---------------------------------------------------------------------------

/** One platform with Split RC as the output, a page screen, and a frame function. */
interface Running {
    readonly platform: GIPlatformImpl;
    readonly split: SplitRcTechnique;
    readonly screen: PageScreen;
    frame(camera: PageCamera): void;
    dispose(): void;
}

/** Labels of every buffer made while `run` runs, in order. */
async function buffersMade(device: GPUDevice, run: () => Promise<void>): Promise<string[]> {
    const labels: string[] = [];
    const createBuffer = device.createBuffer.bind(device);
    device.createBuffer = (descriptor: GPUBufferDescriptor) => {
        labels.push(descriptor.label ?? '');
        return createBuffer(descriptor);
    };
    try {
        await run();
    } finally {
        device.createBuffer = createBuffer;
    }
    return labels;
}

async function startRun(device: GPUDevice, what: string, arm: Arm, describe: (scene: SceneApi) => void, firstCamera: PageCamera, extra: SplitRcOptions = {}): Promise<Running> {
    const platform = new GIPlatformImpl(device, { label: `rc-split-bounce-hit-grid ${what}` });
    const split = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_SETTINGS, bounceSource: arm.bounceSource, hitSamples: arm.hitSamples, hitGrid: arm.hitGrid, ...extra }));
    platform.setOutput(split);
    await platform.prepare();
    describe(platform.scene);
    const screen = await PageScreen.create(platform, device, SIDE, SIDE);
    const frame = (camera: PageCamera): void => {
        const encoder = device.createCommandEncoder({ label: `rc-split-bounce-hit-grid frame (${what})` });
        platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(camera, SIDE, SIDE) });
        screen.encode(encoder, camera);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    // The scene's trees first, then Split RC (and its grid) start over on the whole scene.
    frame(firstCamera);
    await platform.rays.whenBuilt();
    frame(firstCamera);
    await device.queue.onSubmittedWorkDone();
    split.resetHistory();
    return {
        platform,
        split,
        screen,
        frame,
        dispose: () => {
            screen.dispose();
            platform.dispose();
        },
    };
}

/** The irradiance over π at every pixel, and the world positions, of the last frame. */
async function readScreen(device: GPUDevice, split: SplitRcTechnique, what: string, failures: string[]): Promise<{ shaded: Float32Array; positions: Float32Array }> {
    const irradiance = split.irradiance;
    const positionsTexture = split.worldPositions;
    if (!irradiance || irradiance.width !== SIDE || !positionsTexture) throw new Error(`${what}: Split RC has no irradiance or positions of the screen's size`);
    const shaded = halves(await readTexture(device, irradiance, 8, SIDE, SIDE));
    const notFinite = shaded.filter((value) => !Number.isFinite(value)).length;
    if (notFinite > 0) failures.push(`${what}: ${notFinite} irradiance values are not finite numbers`);
    const bytes = await readTexture(device, positionsTexture, 16, SIDE, SIDE);
    return { shaded, positions: new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4) };
}

/** The hit grid's counts and the look-ups' answered and missed in the last frame, or null without the grid. */
async function gridCounts(split: SplitRcTechnique): Promise<{ grid: SplitRcHitGridStats; answered: number; missed: number } | null> {
    const hitGrid = split.solver?.hitGrid;
    if (!hitGrid) return null;
    const grid = await hitGrid.readStats();
    const surfaceLight = (await split.readStats()).surfaceLight;
    return { grid, answered: surfaceLight?.answered ?? 0, missed: surfaceLight?.missed ?? 0 };
}

interface GroupLight {
    pixels: number;
    unknown: number;
    mean: number;
    settled: number;
    meanOverSettled: number;
}

interface RunRecord {
    arm: string;
    bounceSource: SplitRcBounceSource | null;
    tracePath: string | null;
    /** The compared groups' light over exact at each recorded frame. */
    samples: { frame: number; meanOverSettled: Record<string, number> }[];
    groups: Record<string, GroupLight>;
    /** The bounce added at the last frame's screen lanes' hits over the exact settled bounce, by face; the largest one hit's too. */
    addedOverSettledByFace: Record<string, { hits: number; mean: number; most: number }>;
    /** The faces with pixels on screen. */
    seenFaces: string[];
    /** With the hit grid: its counts and the look-ups in the last frame, and its buffer's bytes. */
    grid: { counts: SplitRcHitGridStats; answered: number; missed: number; bytes: number; settings: SplitRcHitGridSettings } | null;
    /** The first recorded frame whose every group is within 2% of exact, or null. */
    settledBy: number | null;
}

async function runScene(device: GPUDevice, failures: string[], page: PageScene, arm: Arm): Promise<RunRecord> {
    const what = `${page.name}, '${arm.name}'`;
    const run = await startRun(device, what, arm, (scene) => page.describe(scene), page.camera);
    try {
        const { split } = run;
        if (split.bounceSource !== arm.bounceSource) failures.push(`${what}: asked for '${arm.bounceSource}', and Split RC prepared '${split.bounceSource}'`);
        let groups: Map<string, number[]> | null = null;
        const seenFaces = new Set<string>();
        const measure = async (): Promise<Record<string, GroupLight>> => {
            const { shaded, positions } = await readScreen(device, split, what, failures);
            if (!groups) {
                groups = new Map();
                for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
                    if (positions[pixel * 4 + 3] <= 0) continue;
                    const position = positions.subarray(pixel * 4, pixel * 4 + 3);
                    const group = page.groupOf(position);
                    if (group === null) continue;
                    groups.set(group, [...(groups.get(group) ?? []), pixel]);
                }
            }
            const measured: Record<string, GroupLight> = {};
            for (const [group, pixels] of groups) {
                let sum = 0;
                let unknown = 0;
                for (const pixel of pixels) {
                    if (shaded[pixel * 4 + 3] !== 1) unknown += 1;
                    for (let channel = 0; channel < 3; channel++) sum += shaded[pixel * 4 + channel] / Math.PI / page.scale[channel];
                }
                const mean = sum / (pixels.length * 3);
                const settled = page.settled(group);
                measured[group] = { pixels: pixels.length, unknown, mean: round(mean, 5), settled: round(settled, 5), meanOverSettled: round(mean / settled) };
            }
            return measured;
        };

        const samples: RunRecord['samples'] = [];
        let settledBy: number | null = null;
        for (let index = 1; index <= FRAMES; index++) {
            run.frame(page.camera);
            if (!(RECORD_AT as readonly number[]).includes(index)) continue;
            const measured = await measure();
            const meanOverSettled = Object.fromEntries(Object.entries(measured).map(([group, light]) => [group, light.meanOverSettled]));
            samples.push({ frame: index, meanOverSettled });
            if (settledBy === null && Object.values(meanOverSettled).every((ratio) => Math.abs(ratio - 1) <= 0.02)) settledBy = index;
        }
        await device.queue.onSubmittedWorkDone();
        const measured = await measure();
        for (const [group, light] of Object.entries(measured)) {
            if (light.unknown > 0) failures.push(`${what}: ${light.unknown} of the ${group}'s compared pixels have no light known after ${FRAMES} frames`);
        }

        const solver = split.solver;
        const lanesBuffer = solver?.rays.buffers?.lanes;
        const screenLanes = solver?.rays.grid?.lanes;
        if (!solver || !lanesBuffer || screenLanes === undefined) throw new Error(`${what}: no solver or rays after ${FRAMES} frames`);
        const records = await readLanes(device, lanesBuffer, solver.rays.placement);
        const byFace = new Map<string, { hits: number; sum: number; most: number }>();
        const resultFloats = records.results.length / records.sources.length;
        for (let lane = 0; lane < screenLanes; lane++) {
            if (records.sources[lane] === NO_RAY) continue;
            const base = lane * resultFloats;
            const distance = records.results[base + RESULT_FLOAT.distance];
            const normal = [0, 1, 2].map((axis) => records.results[base + RESULT_FLOAT.normal + axis]) as Vector;
            if (!(distance >= 0 && normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2 >= 0.5) || records.resultWords[base + RESULT_FLOAT.albedo] === 0) continue;
            const { own, settledBounce } = page.hitLight(normal);
            let ratio = 0;
            for (let channel = 0; channel < 3; channel++) ratio += (records.results[base + RESULT_FLOAT.radiance + channel] - own[channel]) / settledBounce[channel] / 3;
            const face = faceName(normal);
            const entry = byFace.get(face) ?? { hits: 0, sum: 0, most: -Infinity };
            entry.hits += 1;
            entry.sum += ratio;
            entry.most = Math.max(entry.most, ratio);
            byFace.set(face, entry);
        }
        // The faces the screen shows: a screen pixel's normal is the face's, which the screen's primary rays found.
        const normals = halves(await readTexture(device, run.screen.screen.normal, 8, SIDE, SIDE));
        for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
            const normal = [normals[pixel * 4], normals[pixel * 4 + 1], normals[pixel * 4 + 2]];
            if (normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2 > 0.5) seenFaces.add(faceName(normal));
        }
        const counts = await gridCounts(split);
        if (arm.bounceSource === 'hit-grid') {
            if (!solver.hitGrid || !counts) failures.push(`${what}: the hit grid was asked for and Split RC has none`);
            else if (counts.answered + counts.missed === 0) failures.push(`${what}: no hit was looked up in the grid in the last frame`);
            if (solver.rays.hitSamples !== arm.hitSamples) failures.push(`${what}: ${arm.hitSamples} training rays asked for, ${solver.rays.hitSamples} traced`);
        }
        return {
            arm: arm.name,
            bounceSource: split.bounceSource,
            tracePath: split.tracePath,
            samples,
            groups: measured,
            addedOverSettledByFace: Object.fromEntries([...byFace].sort().map(([face, { hits, sum, most }]) => [face, { hits, mean: round(sum / hits), most: round(most) }])),
            seenFaces: [...seenFaces].sort(),
            grid: counts && solver.hitGrid ? { counts: counts.grid, answered: counts.answered, missed: counts.missed, bytes: solver.hitGrid.bytes, settings: solver.hitGrid.settings } : null,
            settledBy,
        };
    } finally {
        run.dispose();
    }
}

/** A run's bounce at the hits over the exact settled bounce, its error averaged over a set of faces (weighted by their hits). */
function facesError(run: RunRecord, faces: readonly string[]): { error: number; mean: number; hits: number } {
    let error = 0;
    let mean = 0;
    let hits = 0;
    for (const face of faces) {
        const entry = run.addedOverSettledByFace[face];
        if (!entry) continue;
        error += Math.abs(entry.mean - 1) * entry.hits;
        mean += entry.mean * entry.hits;
        hits += entry.hits;
    }
    return { error: hits > 0 ? round(error / hits) : 0, mean: hits > 0 ? round(mean / hits) : 0, hits };
}

// ---------------------------------------------------------------------------
// The thin wall
// ---------------------------------------------------------------------------

interface DarkSideLight {
    frame: number;
    /** The dark half's pixels: mean irradiance over π, over the lit half's at the switch. */
    pixelsOverLit: number;
    /** The bounce added at the dark half's hits, mean over the lit half's mean pixel light: on the wall's dark face, within the shared cubes, beyond them. */
    hitsOverLit: { wallFace: number; sharedCubes: number; beyond: number };
    hits: { wallFace: number; sharedCubes: number; beyond: number };
    grid: SplitRcHitGridStats | null;
}

/** The bounce added at the dark half's hits of the screen's lanes (no emission or lamp there, so all of a hit's light is the bounce's). */
function darkHits(records: LaneData, rays: Float32Array, screenLanes: number): { sums: DarkSideLight['hits']; counts: DarkSideLight['hits'] } {
    const sums = { wallFace: 0, sharedCubes: 0, beyond: 0 };
    const counts = { wallFace: 0, sharedCubes: 0, beyond: 0 };
    const resultFloats = records.results.length / records.sources.length;
    const rayFloats = RAY_BYTES / 4;
    for (let lane = 0; lane < screenLanes; lane++) {
        if (records.sources[lane] === NO_RAY) continue;
        const base = lane * resultFloats;
        const distance = records.results[base + RESULT_FLOAT.distance];
        if (!(distance >= 0)) continue;
        const hit = [0, 1, 2].map((axis) => rays[lane * rayFloats + RAY_FLOAT.origin + axis] + rays[lane * rayFloats + RAY_FLOAT.direction + axis] * distance);
        if (hit[0] < WALL_DARK_X - 1e-3) continue;
        const normalX = records.results[base + RESULT_FLOAT.normal];
        const light = (records.results[base + RESULT_FLOAT.radiance] + records.results[base + RESULT_FLOAT.radiance + 1] + records.results[base + RESULT_FLOAT.radiance + 2]) / 3;
        const place = Math.abs(hit[0] - WALL_DARK_X) < 1e-3 && normalX > 0.5 ? 'wallFace' : hit[0] < SHARED_CUBE_END_X ? 'sharedCubes' : 'beyond';
        sums[place] += light;
        counts[place] += 1;
    }
    return { sums, counts };
}

interface ThinWallRecord {
    arm: string;
    /** The lit half's mean pixel light (irradiance over π) at the switch. */
    litLight: number;
    dark: DarkSideLight[];
    /** With the hit grid: its live cells at the switch and at the end, and the cells freed over the dark half's frames. */
    cells: { atSwitch: number; atEnd: number; freed: number; firstFreedAfter: number | null } | null;
}

async function runThinWall(device: GPUDevice, failures: string[], arm: Arm): Promise<ThinWallRecord> {
    const what = `thin wall, '${arm.name}'`;
    // The separate passes for both arms: the hits are read from the rays' own buffer.
    const run = await startRun(device, what, arm, describeThinWall, LIT_CAMERA, { fusedTrace: false });
    try {
        const { split } = run;
        if (split.bounceSource !== arm.bounceSource) failures.push(`${what}: asked for '${arm.bounceSource}', and Split RC prepared '${split.bounceSource}'`);
        const meanLight = async (keep: (x: number) => boolean): Promise<number> => {
            const { shaded, positions } = await readScreen(device, split, what, failures);
            let sum = 0;
            let pixels = 0;
            for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
                if (positions[pixel * 4 + 3] <= 0 || !keep(positions[pixel * 4])) continue;
                sum += (shaded[pixel * 4] + shaded[pixel * 4 + 1] + shaded[pixel * 4 + 2]) / 3 / Math.PI;
                pixels += 1;
            }
            return pixels > 0 ? sum / pixels : 0;
        };
        for (let index = 0; index < THIN_WALL_LIT_FRAMES; index++) run.frame(LIT_CAMERA);
        await device.queue.onSubmittedWorkDone();
        const litLight = await meanLight((x) => x < WALL_LIT_X);
        if (!(litLight > 0)) failures.push(`${what}: the lit half has no light after ${THIN_WALL_LIT_FRAMES} frames`);
        const atSwitch = (await gridCounts(split))?.grid.live ?? null;

        const dark: DarkSideLight[] = [];
        let freed = 0;
        let firstFreedAfter: number | null = null;
        let lastGrid: SplitRcHitGridStats | null = null;
        for (let index = 1; index <= THIN_WALL_DARK_FRAMES; index++) {
            run.frame(DARK_CAMERA);
            if (split.solver?.hitGrid) {
                lastGrid = await split.solver.hitGrid.readStats();
                freed += lastGrid.freed;
                if (firstFreedAfter === null && lastGrid.freed > 0) firstFreedAfter = index;
            }
            if (!(THIN_WALL_RECORD_AT as readonly number[]).includes(index)) continue;
            await device.queue.onSubmittedWorkDone();
            const solver = split.solver!;
            const records = await readLanes(device, solver.rays.buffers!.lanes, solver.rays.placement);
            const rays = new Float32Array(await readBuffer(device, solver.rays.buffers!.rays!));
            const { sums, counts } = darkHits(records, rays, solver.rays.grid!.lanes);
            const over = (place: keyof typeof sums) => (counts[place] > 0 ? round(sums[place] / counts[place] / litLight, 5) : 0);
            dark.push({
                frame: index,
                pixelsOverLit: round((await meanLight((x) => x > WALL_DARK_X)) / litLight, 5),
                hitsOverLit: { wallFace: over('wallFace'), sharedCubes: over('sharedCubes'), beyond: over('beyond') },
                hits: counts,
                grid: lastGrid,
            });
        }
        return {
            arm: arm.name,
            litLight: round(litLight, 5),
            dark,
            cells: atSwitch !== null && lastGrid ? { atSwitch, atEnd: lastGrid.live, freed, firstFreedAfter } : null,
        };
    } finally {
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// The training rays' directions: a floor lit by one glowing panel
// ---------------------------------------------------------------------------

const WALL_FLOOR_HALF = 10;
const WALL_GLOW_RADIANCE = 2;
const WALL_PANEL_HEIGHT = 1.5;
/** The glowing panel's corners, in order around it: x and z from -1 to 1, 1.5 m above the floor. */
const WALL_CORNERS: readonly Vector[] = [
    [-1, WALL_PANEL_HEIGHT, -1],
    [1, WALL_PANEL_HEIGHT, -1],
    [1, WALL_PANEL_HEIGHT, 1],
    [-1, WALL_PANEL_HEIGHT, 1],
];
const WALL_CAMERA: PageCamera = { position: [0.2, 0.5, 2.6], target: [0, 1.1, 0], fovYDeg: 80, near: 0.01, far: 30 };
const WALL_FRAMES = 120;
/** Read every this many frames, from the tenth: 56 reads. */
const WALL_READ_EVERY = 2;
/** How far from the panel's middle, along x and z, the floor's hits are compared: where its light is not faint. */
const WALL_READ_REACH = 2;

function describeGlowingWall(scene: SceneApi): void {
    const half = WALL_FLOOR_HALF;
    const floor = scene.createMaterial({ albedo: [ALBEDO, ALBEDO, ALBEDO], label: 'floor' });
    // Black: it sends back its glow and nothing it receives, so a ray that hits it brings exactly the glow.
    const panel = scene.createMaterial({ albedo: [0, 0, 0], emissive: [1, 1, 1], emissiveIntensity: WALL_GLOW_RADIANCE, doubleSided: true, label: 'glowing panel' });
    quad(scene, 'floor', [[-half, 0, half], [half, 0, half], [half, 0, -half], [-half, 0, -half]], [0, 1, 0], floor);
    scene.createInstance({ mesh: soupMesh(scene, rectangle(WALL_CORNERS[0], [2, 0, 0], [0, 0, 2]), 'glowing panel'), materials: [panel], transform: IDENTITY, label: 'glowing panel' });
    scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
}

const sub3 = (a: Vector, b: ArrayLike<number>): Vector => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot3 = (a: Vector, b: Vector): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a: Vector, b: Vector): Vector => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit3 = (a: Vector): Vector => {
    const length = Math.hypot(a[0], a[1], a[2]);
    return [a[0] / length, a[1] / length, a[2] / length];
};

/**
 * The irradiance at a point with a normal from a polygon of uniform radiance (Lambert's formula):
 * E = L / 2 × |Σ θᵢ (n · γᵢ)|, θᵢ the angle edge i subtends at the point, γᵢ the unit normal of the
 * plane through the point and the edge. Exact for a polygon wholly above the point's horizon, as the
 * panel is for every point of the floor.
 */
function polygonIrradiance(point: ArrayLike<number>, normal: Vector, corners: readonly Vector[], radiance: number): number {
    let sum = 0;
    for (let index = 0; index < corners.length; index++) {
        const a = unit3(sub3(corners[index], point));
        const b = unit3(sub3(corners[(index + 1) % corners.length], point));
        const angle = Math.acos(Math.min(1, Math.max(-1, dot3(a, b))));
        sum += angle * dot3(normal, unit3(cross3(a, b)));
    }
    return (radiance / 2) * Math.abs(sum);
}

/** The solid angle a polygon (a fan of triangles from its first corner) subtends at a point (Van Oosterom and Strackee). */
function polygonSolidAngle(point: ArrayLike<number>, corners: readonly Vector[]): number {
    let total = 0;
    for (let index = 1; index + 1 < corners.length; index++) {
        const [a, b, c] = [sub3(corners[0], point), sub3(corners[index], point), sub3(corners[index + 1], point)];
        const [la, lb, lc] = [Math.hypot(...a), Math.hypot(...b), Math.hypot(...c)];
        total += 2 * Math.abs(Math.atan2(Math.abs(dot3(a, cross3(b, c))), la * lb * lc + dot3(a, b) * lc + dot3(a, c) * lb + dot3(b, c) * la));
    }
    return total;
}

/** A brute-force check of the formula at one point: the cosine-weighted integral over the panel, by its cells. */
function irradianceByQuadrature(point: Vector, normal: Vector, radiance: number): number {
    const steps = 400;
    let sum = 0;
    const cellArea = (2 / steps) * (2 / steps);
    for (let i = 0; i < steps; i++) {
        for (let j = 0; j < steps; j++) {
            const on: Vector = [-1 + ((i + 0.5) * 2) / steps, WALL_PANEL_HEIGHT, -1 + ((j + 0.5) * 2) / steps];
            const toPanel = sub3(on, point);
            const distance = Math.hypot(...toPanel);
            const direction: Vector = [toPanel[0] / distance, toPanel[1] / distance, toPanel[2] / distance];
            // The panel faces straight down: its cosine is the direction's height.
            sum += (radiance * Math.max(dot3(direction, normal), 0) * Math.abs(direction[1]) * cellArea) / (distance * distance);
        }
    }
    return sum;
}

interface WallRecord {
    arm: string;
    /** Training rays read, and those that started on the floor. */
    rays: number;
    floorStarts: number;
    /** Their targets summed over the exact irradiance at their starts summed. */
    targetOverExact: number;
    /** What rays drawn evenly over the half sphere would bring, over the same exact sum. */
    uniformOverExact: number;
    /** The formula against brute force at one point, as a check of the page's own arithmetic. */
    formulaOverQuadrature: number;
    /**
     * The last frame's screen rays that hit the floor within `WALL_READ_REACH` of the panel's middle
     * and read a cell: how many; the error of what they read, Σ |read − exact| / Σ exact, and its
     * bias, Σ read / Σ exact (both weighted by the light, so the dim floor far off does not swamp
     * them); and the hits that found none.
     */
    cellReads: { answered: number; missed: number; meanError: number; readOverExact: number };
}

/**
 * The last frame's screen rays that hit the floor: the irradiance each read from its cell, `π ×` the
 * light the hit sent back over its packed albedo (the floor neither glows nor has a lamp, so all of
 * its light is the grid's), against the exact irradiance at the hit.
 */
function cellReads(records: LaneData, rays: Float32Array, screenLanes: number): WallRecord['cellReads'] {
    const resultFloats = records.results.length / records.sources.length;
    const rayFloats = RAY_BYTES / 4;
    let answered = 0;
    let missed = 0;
    let error = 0;
    let readSum = 0;
    let exactSum = 0;
    for (let lane = 0; lane < screenLanes; lane++) {
        if (records.sources[lane] === NO_RAY) continue;
        const base = lane * resultFloats;
        const distance = records.results[base + RESULT_FLOAT.distance];
        if (!(distance >= 0) || !(records.results[base + RESULT_FLOAT.normal + 1] > 0.999)) continue;
        const hit = [0, 1, 2].map((axis) => rays[lane * rayFloats + RAY_FLOAT.origin + axis] + rays[lane * rayFloats + RAY_FLOAT.direction + axis] * distance);
        if (Math.abs(hit[0]) > WALL_READ_REACH || Math.abs(hit[2]) > WALL_READ_REACH) continue;
        const light = (records.results[base + RESULT_FLOAT.radiance] + records.results[base + RESULT_FLOAT.radiance + 1] + records.results[base + RESULT_FLOAT.radiance + 2]) / 3;
        if (!(light > 0)) {
            missed += 1;
            continue;
        }
        answered += 1;
        const read = (Math.PI * light) / PACKED_ALBEDO;
        const exact = polygonIrradiance([hit[0], 0, hit[2]], [0, 1, 0], WALL_CORNERS, WALL_GLOW_RADIANCE);
        error += Math.abs(read - exact);
        readSum += read;
        exactSum += exact;
    }
    return { answered, missed, meanError: exactSum > 0 ? round(error / exactSum) : 0, readOverExact: exactSum > 0 ? round(readSum / exactSum) : 0 };
}

async function runGlowingWall(device: GPUDevice, failures: string[], arm: Arm): Promise<WallRecord> {
    const what = `glowing panel, '${arm.name}'`;
    const run = await startRun(device, what, arm, describeGlowingWall, WALL_CAMERA);
    try {
        let rays = 0;
        let floorStarts = 0;
        let targets = 0;
        let exact = 0;
        let uniform = 0;
        let reads: WallRecord['cellReads'] = { answered: 0, missed: 0, meanError: 0, readOverExact: 0 };
        for (let index = 1; index <= WALL_FRAMES; index++) {
            run.frame(WALL_CAMERA);
            if (index < 10 || index % WALL_READ_EVERY !== 0) continue;
            await device.queue.onSubmittedWorkDone();
            const solver = run.split.solver!;
            const records = await readLanes(device, solver.rays.buffers!.lanes, solver.rays.placement);
            const rayFloats = new Float32Array(await readBuffer(device, solver.rays.buffers!.rays!));
            const resultFloats = records.results.length / records.sources.length;
            const rayStride = RAY_BYTES / 4;
            reads = cellReads(records, rayFloats, solver.rays.grid!.lanes);
            for (let lane = solver.rays.grid!.lanes; lane < records.sources.length; lane++) {
                const packed = records.sources[lane];
                if (packed === NO_RAY) continue;
                rays += 1;
                const origin = [0, 1, 2].map((axis) => rayFloats[lane * rayStride + RAY_FLOAT.origin + axis]);
                const normal = unpackHitNormal(packed);
                // Only the floor reflects light, so only it starts rays: facing up, a few millimetres above it.
                if (!(normal[1] > 0.999 && origin[1] >= 0 && origin[1] < 0.05)) continue;
                floorStarts += 1;
                const start = [origin[0], 0, origin[2]];
                const base = lane * resultFloats;
                const light = (records.results[base + RESULT_FLOAT.radiance] + records.results[base + RESULT_FLOAT.radiance + 1] + records.results[base + RESULT_FLOAT.radiance + 2]) / 3;
                targets += Math.PI * light;
                exact += polygonIrradiance(start, [0, 1, 0], WALL_CORNERS, WALL_GLOW_RADIANCE);
                uniform += (WALL_GLOW_RADIANCE / 2) * polygonSolidAngle(start, WALL_CORNERS);
            }
        }
        const checkPoint: Vector = [0.7, 0, -0.9];
        const formulaOverQuadrature = polygonIrradiance(checkPoint, [0, 1, 0], WALL_CORNERS, WALL_GLOW_RADIANCE) / irradianceByQuadrature(checkPoint, [0, 1, 0], WALL_GLOW_RADIANCE);
        if (!(Math.abs(formulaOverQuadrature - 1) < 1e-3)) failures.push(`${what}: the page's irradiance formula is ${formulaOverQuadrature} of brute force at one point (its own arithmetic is wrong)`);
        if (floorStarts < 10_000) failures.push(`${what}: only ${floorStarts} training rays started on the floor in ${WALL_FRAMES} frames`);
        if (floorStarts < rays) failures.push(`${what}: ${rays - floorStarts} training rays started off the floor, where nothing else reflects light`);
        const targetOverExact = targets / exact;
        if (!(Math.abs(targetOverExact - 1) <= LIMITS.wallTargets)) {
            failures.push(`${what}: the training rays' targets are ${round(targetOverExact)} of the exact irradiance at their starts (within ${LIMITS.wallTargets} of 1 expected)`);
        }
        if (!(reads.answered > 0)) failures.push(`${what}: no screen ray that hit the floor read a cell in the last frame`);
        return { arm: arm.name, rays, floorStarts, targetOverExact: round(targetOverExact), uniformOverExact: round(uniform / exact), formulaOverQuadrature: round(formulaOverQuadrature, 6), cellReads: reads };
    } finally {
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// 7. The response to scene changes: which cells a change cuts
// ---------------------------------------------------------------------------

/** A lamp above the glowing panel, with a short reach, so its change box is small: some cells see it, some have it behind them. */
const CHANGE_LAMP: LightDescriptor = { type: 'point', position: [0, 4, 0], color: [1, 1, 1], intensity: 1, range: 0.5, label: 'change lamp' };
/** Frames before the lamp changes: enough for the floor's cells to hold the cap. */
const CHANGE_WARM_FRAMES = 100;
/** The cap of the arms here: the default. A cell holding it before the change and less after it was cut. */
const CHANGE_CAP = 64;
/** The samples a cut cell keeps in the arm that reacts. */
const CHANGE_KEPT = 1;

/** The grid's cells as read back: per cell its checksum, held samples and place (`HIT_GRID_CELL_WORD`). */
interface GridCells {
    checksum: Uint32Array;
    held: Float32Array;
    place: Uint32Array;
}

async function readGridCells(device: GPUDevice, buffer: GPUBuffer, cells: number): Promise<GridCells> {
    const words = new Uint32Array(await readBuffer(device, buffer));
    const floats = new Float32Array(words.buffer);
    const checksum = new Uint32Array(cells);
    const held = new Float32Array(cells);
    const place = new Uint32Array(cells * 2);
    for (let cell = 0; cell < cells; cell++) {
        const base = HIT_GRID_HEADER_WORDS + cell * HIT_GRID_CELL_WORDS;
        checksum[cell] = words[base + HIT_GRID_CELL_WORD.checksum];
        held[cell] = floats[base + HIT_GRID_CELL_WORD.heldSamples];
        place[cell * 2] = words[base + HIT_GRID_CELL_WORD.place];
        place[cell * 2 + 1] = words[base + HIT_GRID_CELL_WORD.place + 1];
    }
    return { checksum, held, place };
}

/** The frame's change boxes as the solver's frame constants hold them (`SplitRcFrame`). */
async function readFrameChanges(device: GPUDevice, frameBuffer: GPUBuffer): Promise<SplitRcChanges> {
    const bytes = await readBuffer(device, frameBuffer);
    const count = new Uint32Array(bytes, FRAME_OFFSET.changeCount, 1)[0];
    const everywhere = new Uint32Array(bytes, FRAME_OFFSET.changeEverywhere, 1)[0] !== 0;
    const boxes: Aabb[] = [];
    for (let index = 0; index < Math.min(count, SPLIT_RC_MAX_CHANGE_BOXES); index++) {
        const start = FRAME_OFFSET.changeBoxes + index * CHANGE_BOX_BYTES;
        const min = new Float32Array(bytes, start + CHANGE_BOX_OFFSET.min, 3);
        const max = new Float32Array(bytes, start + CHANGE_BOX_OFFSET.max, 3);
        boxes.push({ min: [min[0], min[1], min[2]], max: [max[0], max[1], max[2]] });
    }
    return { boxes, everywhere };
}

interface ChangeResponseRecord {
    arm: string;
    changeKeptSamples: number | null;
    /** The change the frame constants held in the lamp's frame. */
    changes: SplitRcChanges;
    /** Cells holding the cap before the change and the same key after it. */
    compared: number;
    /** Of those, the ones the CPU's rule says a change box touches, and the ones it says it does not. */
    touched: number;
    untouched: number;
    /** Cells whose held samples fell below the cap in the lamp's frame: touched, and untouched. */
    cutTouched: number;
    cutUntouched: number;
}

/**
 * The glowing panel's floor with a lamp above the panel: after CHANGE_WARM_FRAMES
 * the lamp gets brighter. Read back before and after that frame, every cell
 * that held the cap and kept its key is compared with the CPU's rule
 * (`hitGridCellTouchedByChanges` on its place, with the boxes the frame
 * constants held): with the response on a touched cell must have been cut
 * below the cap and an untouched one not; with it off, none.
 */
async function runChangeResponse(device: GPUDevice, failures: string[], keptSamples: number | null): Promise<ChangeResponseRecord> {
    const arm: Arm = { ...ARMS.gridHits, name: keptSamples === null ? 'hit grid + hits, no response' : `hit grid + hits, keeping ${keptSamples}`, hitGrid: { maxSamples: CHANGE_CAP, changeKeptSamples: keptSamples } };
    const what = `change response, '${arm.name}'`;
    // Made inside the scene's description, which the run calls.
    const made: { lamp: LightHandle | null } = { lamp: null };
    const run = await startRun(device, what, arm, (scene) => {
        describeGlowingWall(scene);
        made.lamp = scene.createLight(CHANGE_LAMP);
    }, WALL_CAMERA);
    try {
        const solver = run.split.solver;
        const hitGrid = solver?.hitGrid;
        const lamp = made.lamp;
        if (!solver || !hitGrid || !lamp) throw new Error(`${what}: no solver, hit grid or lamp`);
        for (let index = 0; index < CHANGE_WARM_FRAMES; index++) run.frame(WALL_CAMERA);
        await device.queue.onSubmittedWorkDone();
        const cells = hitGrid.settings.cells;
        const before = await readGridCells(device, hitGrid.cells, cells);
        run.platform.scene.updateLight(lamp, { intensity: 3 });
        run.frame(WALL_CAMERA);
        await device.queue.onSubmittedWorkDone();
        const changes = await readFrameChanges(device, solver.probes.buffers.frame);
        const after = await readGridCells(device, hitGrid.cells, cells);
        const record: ChangeResponseRecord = { arm: arm.name, changeKeptSamples: keptSamples, changes, compared: 0, touched: 0, untouched: 0, cutTouched: 0, cutUntouched: 0 };
        const camera = WALL_CAMERA.position;
        for (let cell = 0; cell < cells; cell++) {
            if (before.checksum[cell] === 0 || before.checksum[cell] !== after.checksum[cell] || !(before.held[cell] >= CHANGE_CAP)) continue;
            record.compared += 1;
            const key = hitGridUnpackPlace([after.place[cell * 2], after.place[cell * 2 + 1]], hitGrid.settings, camera);
            const touched = hitGridCellTouchedByChanges(key, hitGrid.settings, changes);
            const cut = after.held[cell] < CHANGE_CAP;
            if (touched) {
                record.touched += 1;
                if (cut) record.cutTouched += 1;
            } else {
                record.untouched += 1;
                if (cut) record.cutUntouched += 1;
            }
        }
        if (record.compared === 0) failures.push(`${what}: no cell held the cap of ${CHANGE_CAP} after ${CHANGE_WARM_FRAMES} frames`);
        if (keptSamples === null) {
            if (record.cutTouched + record.cutUntouched > 0) failures.push(`${what}: ${record.cutTouched + record.cutUntouched} cells were cut with the response off`);
        } else {
            if (changes.boxes.length === 0 && !changes.everywhere) failures.push(`${what}: the lamp's frame brought no change box into the frame constants`);
            if (record.touched === 0 || record.untouched === 0) failures.push(`${what}: the lamp's box touches ${record.touched} of the compared cells and misses ${record.untouched} (some of each needed to judge the cut)`);
            // f32 on the GPU against f64 here: a cell right on the cone's edge may go either way.
            const allowed = Math.ceil(LIMITS.changeMismatch * record.compared);
            const mismatched = record.touched - record.cutTouched + record.cutUntouched;
            if (mismatched > allowed) {
                failures.push(`${what}: ${record.touched - record.cutTouched} of ${record.touched} touched cells were not cut and ${record.cutUntouched} of ${record.untouched} untouched ones were (at most ${allowed} in all)`);
            }
        }
        return record;
    } finally {
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// 8. Seeding new probes: the box, the camera turned
// ---------------------------------------------------------------------------

/** The box's camera turned half a turn about the vertical: the box's other corner, faces no probe covered. */
const TURNED_BOX_CAMERA: PageCamera = { ...BOX.camera, target: [1.54, 0, 1.58] };
/** Frames before the turn: the grid knows every face by then, from the training rays. */
const TURN_WARM_FRAMES = 240;
/** Frames after the turn at which the light is read (1 is the turn's own). */
const TURN_RECORD_AT = [1, 2, 4, 8, 16, 32] as const;
/** One ray per 4 × 4 pixels, the viewer's default: a new probe gets few rays a frame, so it starts from what it is given. */
const TURN_RAY_STRIDE = 4;
/**
 * The rays' worth a seed counts as in the arm that seeds: half a ray, so a seeded direction's count of
 * rays (half and the whole rays added to it) can be told from one that only got rays.
 */
const TURN_SEED_RAYS = 0.5;
/** The cascades whose new probes are read back after the turn: those whose cells are no larger than the grid's cubes. */
const TURN_READ_CASCADES = 3;

/** What the turn's own frame left in the directions of the probes it made, in TURN_READ_CASCADES. */
interface NewProbeSums {
    /** Probes born in the turn's frame, and their directions. */
    probes: number;
    directions: number;
    /** Directions whose count of rays holds a seed's half ray. */
    seeded: number;
    /** Of those, the ones with the seed alone (no ray of their own yet): their light over the box's exact light. */
    seedOnly: number;
    seedOnlyOverExact: number;
}

interface TurnRecord {
    arm: string;
    newProbeSeedRays: number | null;
    /** The face middles' light over exact at each recorded frame after the turn. */
    afterTurn: { frame: number; lightOverExact: number }[];
    newProbes: NewProbeSums;
}

/** The sums of the probes born in the solver's last frame, in the first TURN_READ_CASCADES cascades (see `NewProbeSums`). */
async function newProbeSums(device: GPUDevice, solver: NonNullable<SplitRcTechnique['solver']>): Promise<NewProbeSums> {
    const state = await readState(device, solver.probes);
    const sums: NewProbeSums = { probes: 0, directions: 0, seeded: 0, seedOnly: 0, seedOnlyOverExact: 0 };
    const exact = BOX.hitLight([0, 1, 0]);
    let ratioSum = 0;
    for (let cascade = 0; cascade < TURN_READ_CASCADES; cascade++) {
        const { capacity, bins, binOffset } = solver.probes.layout.cascades[cascade];
        const floats = new Float32Array(await readBuffer(device, solver.deposits.binSums, capacity * bins * BIN_SUMS_BYTES, binOffset * BIN_SUMS_BYTES));
        const sumFloats = BIN_SUMS_BYTES / 4;
        for (let slot = 0; slot < capacity; slot++) {
            const record = state.cascades[cascade].record(slot);
            if (record.alive !== state.frame || record.born !== state.frame) continue;
            sums.probes += 1;
            for (let bin = 0; bin < bins; bin++) {
                const base = (slot * bins + bin) * sumFloats;
                const rays = floats[base + BIN_SUMS_FLOAT.rays];
                sums.directions += 1;
                if (Math.abs(rays - Math.floor(rays) - TURN_SEED_RAYS) > 1e-3) continue;
                sums.seeded += 1;
                if (Math.abs(rays - TURN_SEED_RAYS) > 1e-3) continue;
                sums.seedOnly += 1;
                for (let channel = 0; channel < 3; channel++) {
                    const light = floats[base + BIN_SUMS_FLOAT.radiance + channel] / rays;
                    ratioSum += light / (exact.own[channel] + exact.settledBounce[channel]) / 3;
                }
            }
        }
    }
    sums.seedOnlyOverExact = sums.seedOnly > 0 ? round(ratioSum / sums.seedOnly) : 0;
    return sums;
}

/**
 * The glowing box, the camera turned to the box's other corner after
 * TURN_WARM_FRAMES: every probe there is new. With seeding, a new probe
 * starts from the grid's light, which the training rays have learnt on the
 * faces the camera never saw (section 1 judges it), so the turn's own frame
 * is lit as it settles; without, it starts empty.
 */
async function runTurn(device: GPUDevice, failures: string[], seedRays: number | null): Promise<TurnRecord> {
    const arm: Arm = { ...ARMS.gridHits, name: seedRays === null ? 'hit grid + hits, not seeding' : `hit grid + hits, seeding ${seedRays}`, hitGrid: { newProbeSeedRays: seedRays } };
    const what = `camera turn, '${arm.name}'`;
    const run = await startRun(device, what, arm, (scene) => BOX.describe(scene), BOX.camera, { rayStride: TURN_RAY_STRIDE });
    try {
        const { split } = run;
        if (split.solver?.hitGrid?.seedsNewProbes !== (seedRays !== null)) failures.push(`${what}: the grid ${seedRays === null ? 'seeds' : 'does not seed'} new probes`);
        for (let index = 0; index < TURN_WARM_FRAMES; index++) run.frame(BOX.camera);
        const afterTurn: TurnRecord['afterTurn'] = [];
        let newProbes: NewProbeSums | null = null;
        for (let index = 1; index <= TURN_RECORD_AT[TURN_RECORD_AT.length - 1]; index++) {
            run.frame(TURNED_BOX_CAMERA);
            if (index === 1) {
                await device.queue.onSubmittedWorkDone();
                newProbes = await newProbeSums(device, split.solver!);
            }
            if (!(TURN_RECORD_AT as readonly number[]).includes(index)) continue;
            await device.queue.onSubmittedWorkDone();
            const { shaded, positions } = await readScreen(device, split, what, failures);
            let sum = 0;
            let pixels = 0;
            for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
                if (positions[pixel * 4 + 3] <= 0 || BOX.groupOf(positions.subarray(pixel * 4, pixel * 4 + 3)) === null) continue;
                for (let channel = 0; channel < 3; channel++) sum += shaded[pixel * 4 + channel] / Math.PI / BOX.scale[channel] / 3;
                pixels += 1;
            }
            afterTurn.push({ frame: index, lightOverExact: round(pixels > 0 ? sum / pixels / BOX.settled('face middles') : 0) });
        }
        if (!newProbes || newProbes.probes === 0) throw new Error(`${what}: the turn made no new probe`);
        return { arm: arm.name, newProbeSeedRays: seedRays, afterTurn, newProbes };
    } finally {
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// The page
// ---------------------------------------------------------------------------

/** The buffers the technique makes with the cascades on the separate passes, and with the hit grid: prepare and two frames each. */
async function bufferLists(device: GPUDevice): Promise<{ cascades: string[]; hitGrid: string[] }> {
    const made = (arm: Arm, extra: SplitRcOptions) =>
        buffersMade(device, async () => {
            // One name for both runs: the platform's buffers are labelled with it.
            const run = await startRun(device, 'buffers', arm, (scene) => BOX.describe(scene), BOX.camera, extra);
            run.frame(BOX.camera);
            await device.queue.onSubmittedWorkDone();
            run.dispose();
        });
    return { cascades: await made(ARMS.cascades, { fusedTrace: false }), hitGrid: await made(ARMS.grid, {}) };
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

    // 1 and 2: the box and the furnace, three arms each.
    const runArms = async (page: PageScene) => ({
        cascades: await runScene(device, failures, page, ARMS.cascades),
        grid: await runScene(device, failures, page, ARMS.grid),
        gridHits: await runScene(device, failures, page, ARMS.gridHits),
    });
    const box = await runArms(BOX);
    const furnace = await runArms(FURNACE);

    const judged: Record<string, unknown> = {};
    const boxLight = box.gridHits.groups['face middles']?.meanOverSettled ?? Number.NaN;
    if (!(Math.abs(boxLight - 1) <= LIMITS.boxLightTolerance)) failures.push(`glowing box: with the hit grid and its training rays the light is ${boxLight} of exact (within ${LIMITS.boxLightTolerance} of 1 expected)`);
    for (const group of ['floor', 'ceiling']) {
        const light = furnace.gridHits.groups[group]?.meanOverSettled ?? Number.NaN;
        if (!(Math.abs(light - 1) <= LIMITS.furnaceLightTolerance)) failures.push(`sunlit furnace: with the hit grid and its training rays the ${group}'s light is ${light} of exact (within ${LIMITS.furnaceLightTolerance} of 1 expected)`);
    }
    const faces = Object.keys(box.gridHits.addedOverSettledByFace);
    const unseen = faces.filter((face) => !box.gridHits.seenFaces.includes(face));
    const seen = faces.filter((face) => box.gridHits.seenFaces.includes(face));
    const unseenError = facesError(box.gridHits, unseen);
    if (unseen.length === 0) failures.push('glowing box: the camera sees every face, so the faces it never sees cannot be judged');
    else if (!(unseenError.error <= LIMITS.unseenFacesError)) failures.push(`glowing box: the faces the camera never sees (${unseen.join(' ')}) are ${unseenError.error} off their exact bounce at hits (at most ${LIMITS.unseenFacesError})`);
    judged.box = {
        seenFaces: seen,
        unseenFaces: unseen,
        seen: { cascades: facesError(box.cascades, seen), grid: facesError(box.grid, seen), gridHits: facesError(box.gridHits, seen) },
        unseen: { cascades: facesError(box.cascades, unseen), grid: facesError(box.grid, unseen), gridHits: unseenError },
        lightOverExact: { cascades: box.cascades.groups['face middles']?.meanOverSettled, grid: box.grid.groups['face middles']?.meanOverSettled, gridHits: boxLight },
    };

    // 4: a full table.
    const fullTable = await runScene(device, failures, BOX, ARMS.fullTable);
    const fullLight = fullTable.groups['face middles']?.meanOverSettled ?? Number.NaN;
    if (!fullTable.grid || !(fullTable.grid.counts.dropped > 0)) failures.push(`full table: a table of ${ARMS.fullTable.hitGrid.cells} cells dropped no sample in the box's last frame`);
    if (fullTable.grid && fullTable.grid.counts.live > ARMS.fullTable.hitGrid.cells) failures.push(`full table: ${fullTable.grid.counts.live} cells live in a table of ${ARMS.fullTable.hitGrid.cells}`);
    if (!(fullLight <= 1 + LIMITS.fullTableAboveExact)) failures.push(`full table: the box's light is ${fullLight} of exact, above it by more than ${LIMITS.fullTableAboveExact}`);
    for (const [face, { most }] of Object.entries(fullTable.addedOverSettledByFace)) {
        if (!(most <= 1 + LIMITS.fullTableAboveExact)) failures.push(`full table: a hit on face ${face} got ${most} of its exact bounce, above it by more than ${LIMITS.fullTableAboveExact}`);
    }

    // 3: the thin wall.
    const thinWall = { cascades: await runThinWall(device, failures, ARMS.cascades), gridHits: await runThinWall(device, failures, ARMS.gridHits) };
    const firstDark = thinWall.gridHits.dark[0];
    // A share of no hits is 0 too: the check means something only where there were hits.
    if (!(firstDark.hits.wallFace > 0) || !(firstDark.hits.beyond > 0)) {
        failures.push(`thin wall: the first frame from the dark half had ${firstDark.hits.wallFace} hits on the wall's dark face and ${firstDark.hits.beyond} beyond the shared cubes (some of each needed)`);
    }
    if (!(firstDark.hitsOverLit.wallFace <= LIMITS.darkFirstFrame) || !(firstDark.hitsOverLit.beyond <= LIMITS.darkFirstFrame)) {
        failures.push(`thin wall: the first frame from the dark half, the grid gave its hits ${JSON.stringify(firstDark.hitsOverLit)} of the lit half's light (none on the wall's face and beyond the shared cubes expected)`);
    }
    for (const [index, record] of thinWall.gridHits.dark.entries()) {
        const cascades = thinWall.cascades.dark[index].pixelsOverLit;
        if (!(record.pixelsOverLit <= cascades + LIMITS.darkOverCascades)) {
            failures.push(`thin wall: ${record.frame} frames after the switch the dark half has ${record.pixelsOverLit} of the lit half's light with the grid, ${cascades} with the cascades (at most ${LIMITS.darkOverCascades} more)`);
        }
    }
    const cells = thinWall.gridHits.cells;
    if (!cells || !(cells.freed > 0) || !(cells.atEnd < cells.atSwitch)) failures.push(`thin wall: the lit half's cells were not freed in the dark half's ${THIN_WALL_DARK_FRAMES} frames (${JSON.stringify(cells)})`);

    // 6: the training rays' directions, and (4) a full table where each cell has its own answer.
    const glowingWall = { gridHits: await runGlowingWall(device, failures, ARMS.gridHits), fullTable: await runGlowingWall(device, failures, ARMS.fullTable) };
    if (!(glowingWall.fullTable.cellReads.meanError <= glowingWall.gridHits.cellReads.meanError + LIMITS.fullTableOwnCells)) {
        failures.push(
            `full table: on the glowing panel the hits read irradiance ${glowingWall.fullTable.cellReads.meanError} off the exact one from 64 cells, ${glowingWall.gridHits.cellReads.meanError} from the default table (at most ${LIMITS.fullTableOwnCells} more)`,
        );
    }

    // 7: the response to scene changes, on and off.
    const changeResponse = { reacting: await runChangeResponse(device, failures, CHANGE_KEPT), still: await runChangeResponse(device, failures, null) };

    // 8: seeding new probes, on and off.
    const turn = { seeded: await runTurn(device, failures, TURN_SEED_RAYS), unseeded: await runTurn(device, failures, null) };
    const seededFirst = turn.seeded.afterTurn[0].lightOverExact;
    if (!(Math.abs(seededFirst - 1) <= LIMITS.seededFirstFrame)) {
        failures.push(`camera turn: with seeding the turn's own frame has ${seededFirst} of the exact light on the box's faces (within ${LIMITS.seededFirstFrame} of 1 expected; ${turn.unseeded.afterTurn[0].lightOverExact} without seeding)`);
    }
    // The box's light is right in the turn's frame without seeding too, so the light alone cannot show the
    // seed works: the new probes' sums do.
    const seededShare = turn.seeded.newProbes.seeded / turn.seeded.newProbes.directions;
    if (!(seededShare >= LIMITS.seededShare)) failures.push(`camera turn: ${round(seededShare)} of the new probes' directions hold a seed (at least ${LIMITS.seededShare} expected)`);
    if (turn.unseeded.newProbes.seeded > 0) failures.push(`camera turn: without seeding ${turn.unseeded.newProbes.seeded} of the new probes' directions hold half a ray`);
    if (!(turn.seeded.newProbes.seedOnly > 0) || !(Math.abs(turn.seeded.newProbes.seedOnlyOverExact - 1) <= LIMITS.seedLight)) {
        failures.push(`camera turn: the ${turn.seeded.newProbes.seedOnly} directions with the seed alone hold ${turn.seeded.newProbes.seedOnlyOverExact} of the box's exact light (within ${LIMITS.seedLight} of 1 expected)`);
    }

    // 5: the buffers.
    const buffers = await bufferLists(device);
    const added = buffers.hitGrid.filter((label) => !buffers.cascades.includes(label));
    const missing = buffers.cascades.filter((label) => !buffers.hitGrid.includes(label));
    if (added.join() !== 'Split RC hit grid' || missing.length > 0 || buffers.hitGrid.length !== buffers.cascades.length + 1) {
        failures.push(`buffers: with the hit grid the technique made ${JSON.stringify(added)} more and ${JSON.stringify(missing)} fewer than with the cascades (one more, the grid, expected)`);
    }

    const data = {
        side: SIDE,
        frames: FRAMES,
        settings: SPLIT_SETTINGS,
        hitSamples: HIT_SAMPLES,
        limits: LIMITS,
        box,
        furnace,
        judged,
        fullTable,
        thinWall,
        buffers: { cascades: buffers.cascades.length, hitGrid: buffers.hitGrid.length, added },
        glowingWall,
        changeResponse,
        turn,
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
