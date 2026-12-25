/**
 * P6.2, lever E8: the world cache's cells lit on a budget (`cellShading:
 * 'budgeted'`, cell-shading-wgsl.ts) against GI-1.2's per-hit lighting, on
 * the world-cache page's analytic scenes (radiance-cache-world-cache), at
 * 1280 × 720, through the technique.
 *
 * The scenes, as there: the **corner** (a 400 m floor and a 40 × 10 m wall,
 * albedo 0.5, black sky, camera at (0, 2, 6) looking at the wall's foot), lit
 * by a sun along (0, -1, -1) of intensity 8, so floor and wall both leave
 * albedo / π × 8 cos 45° toward any probe; the **furnace** (floor and ceiling
 * 3 m apart, albedo 0.5, a shadowless sun of 4 straight down), whose ceiling
 * reads only the second bounce ρ² E / π; and the furnace over **strips**
 * (half the floor gone), whose ceiling reads half that.
 *
 * 1. **The lit plane converges** (single bounce), for each budget (5k, 20k,
 *    80k) and per hit, from an empty cache: the frame from which every probe
 *    ray that hit reads albedo / π × E within 2% (a single sun: every sample
 *    is exact, so a ray is off only while no level of its cell has a sample),
 *    then every lit finest cell's mean within 2%. Every frame, the lit count
 *    is min(candidates, budget). Gate: converged by `LIT_PLANE_FRAMES`.
 * 2. **The queue** (the lit plane at 5k, 12 frames from an empty cache, read
 *    back every frame): the candidates are the distinct cells of the
 *    frame's visibility entries, each listed once; the lit cells are distinct
 *    candidates, as many as min(candidates, budget); every lit candidate's
 *    priority bin is no worse than any unlit one's (the counting sort); new
 *    cells come first (frame 1: every candidate is new); and the sample is
 *    drawn uniformly from the cell's entries: over every lit cell with two or
 *    more entries, the winner's rank among them (0 the first, 1 the last)
 *    averages 1/2 within 0.03 (about 3 standard errors).
 * 3. **The furnace** (multibounce, 20k and per hit): the frame from which the
 *    near ceiling rays (tiles under 2 m, which can't hold floor hits) average
 *    ρ² E / π within 1%; gate by `FURNACE_FRAMES`. Then the analytic gate
 *    (RC3.4, the world-cache page's): the second bounces from near ceiling
 *    cells that land on the floor in tiles under 2 m read ρ L_f = ρ² E / π
 *    within 1%, in every mode (`second-bounce-landings.ts`). How many near
 *    ceiling rays are more than 2% off is recorded, not gated: since register
 *    D63 a ray reads its cell's mean over landings in floor cells of
 *    different floor shares (a far floor cell is a column holding ceiling
 *    hits too), so single rays aren't ρ² E / π.
 * 4. **Strips** (multibounce, 20k): after `FURNACE_FRAMES`, the near ceiling
 *    rays average ρ² E / π × 1/2 within 2%, and the landings on strips in
 *    floor tiles under 2 m read ρ L_f within 1%.
 * 5. **Lag after a light change** (single bounce, per hit and each budget):
 *    converged for 60 frames, then (a) the sun's intensity doubled (a change
 *    with no bounds, `global: ['sun']`) or (b) the corner lit by a point
 *    light at (0, 1.5, 2) whose intensity doubles (a dirty region, its
 *    reach); per frame the mean radiance of the rays that hit, against the
 *    mean the same setting settles at 150 to 200 frames after the change:
 *    the frames until it stays within 5%. Gate: the budgets at 20k and 80k
 *    follow the sun no slower than per hit (their changed cells start over).
 *    Recorded: every lag.
 * 6. **A light switched off** (multibounce, the corner's sun to 0): the frames
 *    until the hit rays' mean is under 5% of what it was; E9 and the budget
 *    at 20k (its hits with no light are samples of 0, register D63) must get
 *    there faster than per hit. And the furnace's second bounce after its sun
 *    doubles (E9 faster than per hit).
 *
 * P6.2b (experiment E9, `cellChangeReset`): every section also runs per hit
 * with E9 on, which must converge as per hit does and follow both changes
 * in fewer frames than per hit without it.
 *
 * 7. **The shared-cell bounce** (pmndrs/gi#54, `secondBounce: 'shared-cell'`,
 *    `cellShading` left per hit, which the mode overrides; multibounce on),
 *    run first. Known answers:
 *    a. cold cache: the furnace's first frame from an empty cache, every lit
 *       (ceiling) cell's one indirect sample is exact: ρ² E / π, one sample;
 *    b. indirect miss: the ceiling alone under a white sky (the world-cache
 *       page's scene), every lit cell's indirect value is exactly 0 with a
 *       count (no sky counted twice, misses counted);
 *    c. short-ray bypass: cells from 8 m at a budget of 0, the near ceiling rays
 *       shorter than their cell average ρ² E / π within 1.5% (ShortRayBounce's
 *       roulette and its 1 / (1 - p)); rays through their cell read 0;
 *    d. at 20k, the furnace (ρ² E / π within 1% by `FURNACE_FRAMES`) and the
 *       strips (half that within 2%: misses count as samples), seen from above:
 *       the probes are all on the floor, so no floor cell is lit and every
 *       continuation lands cold; and the furnace seen level from halfway up,
 *       where probes on the ceiling light the floor cells, so continuations read
 *       warm landing cells (ρ² E / π within 1%);
 *    e. zero budget: nothing lit, every ray through its cell reads exactly 0;
 *    and the furnace's lag after its sun doubles (recorded).
 *    `VITE_RC_CELL_SHADING_ONLY=shared` runs section 7 alone.
 *
 * **Issue 268, a diagnosis (recorded, not gated):** `VITE_RC_CELL_SHADING_ONLY=lit-plane` runs the
 * lit plane (1) alone on `VITE_RC_CELL_SHADING_SCREEN` (WIDTHxHEIGHT, default 1280x720), then
 * `wallFootRun` under each of `wallFootVariants`: per low cell at the corner's wall foot, its key
 * and size in metres, its levels and the one its rays read, and its samples that can bring less
 * than the lit radiance (no light to draw, a dark bypassing ray, a back face, a shadow), with the
 * frames they came. A/B by settings and scene only: a shadowless sun, the other screen's cell
 * metres, a sample cap of 64, budgeted. See the section's comment.
 *
 * **Quick and full forms** (2026-12-12, `tools/gpu/page-form.ts`): the full form took 6 minutes
 * on the RTX 3060 Laptop, nearly all of it in frames: about 35 scenes of 150-260 frames each at
 * 1280 × 720, every one a gate, and a radiance cache frame there costs 40-55 ms on that card. By
 * default the page runs a quick form with every section, gate, threshold and frame count, which
 * reads the rays back on fewer frames (`readsRays`; it saved little, 354 s to 339 s on a hot card)
 * and leaves out the lags no gate reads. The lit plane reads the rays every frame up to
 * `QUICK_DENSE_FRAMES` (it converged by frame 14 at worst) and every 5th frame after, as the
 * furnace section always has; the lit-count check still reads the counters every frame. The lags
 * read the rays every frame up to `QUICK_DENSE_FRAMES` (the slowest gated lag, per hit, was 37) and
 * every 5th frame of the settled window (150-200), as the multibounce lag already skipped frames
 * 60-149; a lag past `QUICK_DENSE_FRAMES` reads as 151 or more (the first frame read after the
 * gap), longer than any lag the full form saw, which fails the gates on E9 and the budgets rather
 * than passing them. The lags left out are budgeted 5k after either light and the budgets after
 * the point light. A quick form near a minute needs fewer or cheaper scenes, which is a design
 * call (PROGRESS 2026-12-12, quick page defaults). `VITE_RC_CELL_SHADING_FULL=1`
 * (or `VITE_GPU_FULL=1`) reads every frame and runs every lag, with `--timeout 3600000`.
 *
 * Since 2026-12-15 (issue 169) the quick form also runs some sections on a 640 × 360 screen
 * (`QUICK_SCREEN`, a quarter of the pixels; a frame costs about a quarter as much), with the cell
 * size left at 32 projected pixels, so each cell gets as many probe rays a frame as at 1280 × 720:
 * the queue (2), the lags (5, 6), and the shared-cell bounce's cold cache, miss, zero budget and lag
 * (7a, 7b, 7e). Their answers matched the full screen's (lag frames within a few, the queue's rank
 * 0.495-0.502 either way). The rest keeps 1280 × 720 (`FULL_SCREEN`) because its answer moved on the
 * smaller screen (RTX 3060, 2026-12-12): the furnace per hit read 0.989 of ρ² E / π with 32-pixel
 * cells (twice as wide in metres, so far floor columns reach the ceiling sooner) and 0.974 with
 * 16-pixel ones (a quarter of the samples per cell), against 0.992 and a 1% gate; the landings in
 * tiles under 2 m fell under the 1,000 the gate needs; on the lit plane a few floor cells at the
 * wall's foot read 3-8% low from about frame 20 (per hit converged at frame 60-70, not 1; 5k at 150,
 * not 14); the shared-cell furnace, strips and bypass moved by about 0.3%. So the lit plane (1), the
 * furnace and strips (3, 4) and the shared-cell furnaces and bypass (7c, 7d) stay at 1280 × 720.
 *
 * Correctness and measurement, no timing (the cost is
 * radiance-cache-cell-shading-cost). Through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --filter radiance-cache-cell-shading --gpu nvidia`.
 */

import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import type { LightHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { Vec3 } from '../../../../packages/core/src/platform/contract/math.ts';
import type { LightDescriptor } from '../../../../packages/core/src/platform/contract/scene.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { halfBitsToFloat, unpackHalf3 } from '../../../../packages/cache/src/capsaicin-math.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import { DEFAULT_RADIANCE_CACHE_SETTINGS, type RadianceCacheSettings } from '../../../../packages/cache/src/settings.ts';
import { CELL_SHADING_BINS, CELL_SHADING_SUB_BINS, HASH_GRID_COUNTER } from '../../../../packages/cache/src/world-cache/capacity.ts';
import { CELL_SHADING_SALT } from '../../../../packages/cache/src/world-cache/cell-shading-common.ts';
import { CELL_CANDIDATE_CHANGED_BIT, CELL_CANDIDATE_ENTRY_MASK, CELL_PRIORITY_CLASS } from '../../../../packages/cache/src/world-cache/cell-shading-wgsl.ts';
import type { HashGridCache } from '../../../../packages/cache/src/world-cache/hash-grid-cache.ts';
import {
    type CellValue,
    hashGridCacheCellIndex,
    hashGridCacheCellOffsetMip0,
    hashGridCacheCellSizeConstant,
    hashGridCacheFilteredRadiance,
    hashGridCacheGetCellSize,
    hashGridCacheGetDesc,
    pcgHash,
    verticalFieldOfView,
} from '../../../../packages/cache/src/world-cache/hash-grid-cpu.ts';
import { BYPASS_CACHE_BIT, MULTIBOUNCE_MISS_CELL } from '../../../../packages/cache/src/world-cache/hash-grid-population-wgsl.ts';
import { multibounceSettledIndirect } from '../../../../packages/cache/src/world-cache/multibounce-cpu.ts';
import { WORLD_CACHE_PROBE_RAY_BYTES, WORLD_CACHE_PROBE_RAYS_HEADER_BYTES } from '../../../../packages/cache/src/world-cache/world-cache.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { pageForm } from '../../page-form.ts';
import { releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';
import { readSecondBounceLandings } from '../radiance-cache-world-cache/second-bounce-landings.ts';

/** Quick or full (see the file's comment). */
const FORM = pageForm('VITE_RC_CELL_SHADING_FULL');

interface ScreenSize {
    readonly width: number;
    readonly height: number;
}
/** The full form's screen, and the quick form's for the sections whose answers depend on it (see the file's comment). */
const FULL_SCREEN: ScreenSize = { width: 1280, height: 720 };
/** The quick form's screen for the other sections: a quarter of the pixels. */
const QUICK_SCREEN: ScreenSize = { width: 640, height: 360 };
/** The screen of every scenario in the full form, and in the quick form of the sections that don't keep FULL_SCREEN. */
const PAGE_SCREEN = FORM === 'full' ? FULL_SCREEN : QUICK_SCREEN;
/**
 * The world cache's cell size in projected pixels (`hashGridCacheCellSize`, GI-1.2's default, gi1.h:58),
 * the same on either screen: a cell then gets as many probe rays a frame on 640 × 360 as on 1280 × 720
 * (it is twice as wide in metres), which is what the sections run there judge.
 */
const CELL_SIZE_PIXELS = 32;
const CORNER_CAMERA: PageCamera = { position: [0, 2, 6], target: [0, 1, 0], fovYDeg: 60, near: 0.05, far: 1000 };
const ALBEDO = 0.5;
const SUN_INTENSITY = 8;
const SUN_TRAVEL: Vec3 = [0, -1, -1];
/** The corner's wall: the plane z = 0, facing +z, x within ±halfWidth, y from 0 to height. */
const CORNER_WALL = { halfWidth: 20, height: 10 } as const;
const LIT_RADIANCE = (ALBEDO / Math.PI) * SUN_INTENSITY * Math.SQRT1_2;
const TOLERANCE = 0.02;
const FURNACE = {
    camera: { position: [0, 2, 0], target: [0, 0, -2], fovYDeg: 60, near: 0.05, far: 1000 } as PageCamera,
    halfWidth: 200,
    ceilingY: 3,
    albedo: 0.5,
    sunIntensity: 4,
} as const;
const FLOOR_RADIANCE = (FURNACE.albedo * FURNACE.sunIntensity) / Math.PI;
const CEILING_INDIRECT = multibounceSettledIndirect(FURNACE.albedo, FLOOR_RADIANCE);
const STRIPS = { width: 0.05, period: 0.1, halfLength: 100, fill: 0.5 } as const;
const STRIPS_INDIRECT = multibounceSettledIndirect(FURNACE.albedo, FLOOR_RADIANCE, STRIPS.fill);
/** Tiles under this size can't reach from the ceiling to the floor (the world-cache page's NEAR_TILE_SIZE). */
const NEAR_TILE_SIZE = 2;
const TILE_CELLS = 8;

/** The budgets measured, and per hit (null). */
const BUDGETS = [5000, 20000, 80000] as const;
/** Gates: frames to converge on the lit plane and in the furnace, at any budget measured. */
const LIT_PLANE_FRAMES = 150;
const FURNACE_FRAMES = 200;
const QUEUE_FRAMES = 12;
const LAG_CONVERGE_FRAMES = 60;
const LAG_FRAMES = 200;
/** The settled mean after a change: frames LAG_SETTLED_FROM to LAG_FRAMES after it. */
const LAG_SETTLED_FROM = 150;
const LAG_WITHIN = 0.05;
/** Frames past the scene's creation before a check starts: past every change event's epochs (the tracker forgets an event 16 frames after it stops; it re-arms every 8). */
const PAST_CHANGES_FRAMES = 32;
/** E9's lag gate under a single light: a change is followed within this many frames. */
const E9_LAG_FRAMES = 3;

/** The quick form reads the rays on every frame up to this one (after a change, or from an empty cache). */
const QUICK_DENSE_FRAMES = 60;
/**
 * Whether frame `frame` (1-based from the start of a check or the change) reads the probe rays
 * back. Full: every frame. Quick: every frame up to QUICK_DENSE_FRAMES, every 5th frame from
 * `sparseFrom` on (for the lags, the settled window), and the `last`.
 */
function readsRays(frame: number, last: number, sparseFrom = QUICK_DENSE_FRAMES): boolean {
    if (FORM === 'full' || frame <= QUICK_DENSE_FRAMES || frame === last) return true;
    return frame >= sparseFrom && (frame - sparseFrom) % 5 === 0;
}

/** The lit count against the frame's target, min(candidates, budget): the thinned bin can fall a little short. */
function litCountOk(lit: number, target: number): boolean {
    return lit <= target && lit >= target - 4 * Math.sqrt(target) - 1;
}
/**
 * The analytic gate on the second bounce (RC3.4, the lead's ruling of 2026-11-23; the world-cache
 * page's): the landings in near floor tiles read ρ L_f within 1%. It replaced a per-ray gate (at
 * most 0.5% of the near ceiling rays more than 2% off ρ² E / π per hit, 2% budgeted), which the
 * page still records: a far floor tile also holds ceiling hits (a cell is a column through its
 * tile), and since register D63 those count as samples of no light, so a near ceiling ray reads a
 * mean over landings of different floor shares (per hit: 15,599 of 127,454 rays off, mean 0.9919;
 * with D63's samples removed 275 of 110,467). Budgeted cells have D63 since P6.2's fix 3 (a drawn
 * hit with no light is a sample of 0 in ShadeCells), so the same holds for them.
 */
const LANDING_TOLERANCE = 0.01;

/**
 * pmndrs/gi#54: `secondBounce: 'shared-cell'` at a budget of `shared` cells. `cellShading` is left
 * per hit: the mode lights cells on the budget itself. `minCellSize` raises the grid's smallest
 * cell (the bypass check makes every near ray shorter than its cell).
 */
interface SharedMode {
    readonly shared: number;
    readonly minCellSize?: number;
}

/** Per hit (GI-1.2), per hit with experiment E9's change reset (history dropped, or 3 samples kept), budgeted at that many cells (E8), or the shared-cell bounce. */
type Mode = 'per-hit' | 'per-hit+E9' | 'per-hit+E9 keep 3' | number | SharedMode;

function settingsFor(mode: Mode, multibounce: boolean): Partial<RadianceCacheSettings> {
    if (mode === 'per-hit') return { useMultibounce: multibounce, cellShading: 'per-hit', cellChangeReset: false };
    if (mode === 'per-hit+E9') return { useMultibounce: multibounce, cellShading: 'per-hit', cellChangeReset: true, cellChangeResetHistory: 0 };
    if (mode === 'per-hit+E9 keep 3') return { useMultibounce: multibounce, cellShading: 'per-hit', cellChangeReset: true, cellChangeResetHistory: 3 };
    if (typeof mode === 'object') {
        return {
            useMultibounce: multibounce,
            cellShading: 'per-hit',
            secondBounce: 'shared-cell',
            cellShadingBudget: mode.shared,
            cellChangeReset: false,
            ...(mode.minCellSize === undefined ? {} : { hashGridCacheMinCellSize: mode.minCellSize }),
        };
    }
    return { useMultibounce: multibounce, cellShading: 'budgeted', cellShadingBudget: mode, cellChangeReset: false };
}

function modeName(mode: Mode): string {
    if (typeof mode === 'object') return `shared-cell ${mode.shared / 1000}k${mode.minCellSize === undefined ? '' : `, cells from ${mode.minCellSize} m`}`;
    return typeof mode === 'number' ? `budgeted ${mode / 1000}k` : mode;
}

// ---- Scenes (as radiance-cache-world-cache builds them) ----------------------------------------

function quad(platform: GIPlatformImpl, label: string, corners: readonly Vec3[], normal: Vec3, albedo: number): void {
    const scene = platform.scene;
    const mesh = scene.createMesh({
        positions: new Float32Array(corners.flat()),
        normals: new Float32Array([...normal, ...normal, ...normal, ...normal]),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        label,
    });
    const material = scene.createMaterial({ albedo: [albedo, albedo, albedo], label });
    scene.createInstance({ mesh, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], label });
}

/**
 * `'ceiling only'` (the world-cache page's): the furnace's ceiling under a white sky, and a black
 * 1 × 1 m patch on the ground for the probes, the camera 0.3 m over it looking down. The ceiling's
 * continuations go down: nearly all miss, the rest land on the black patch.
 */
type SceneKind = 'corner' | 'furnace' | 'strips' | 'ceiling only' | 'furnace level';
/** The furnace seen level, from halfway up: probes on floor and ceiling, so floor cells are lit too (the shared bounce's warm landings). */
const FURNACE_LEVEL_CAMERA: PageCamera = { position: [0, 1.5, 0], target: [0, 1.5, -2], fovYDeg: 60, near: 0.05, far: 1000 };
const CEILING_ONLY_CAMERA: PageCamera = { position: [0, 0.3, 0], target: [0, 0, 0], fovYDeg: 60, near: 0.05, far: 1000 };

function describe(platform: GIPlatformImpl, kind: SceneKind): void {
    if (kind === 'ceiling only') {
        const half = FURNACE.halfWidth;
        const y = FURNACE.ceilingY;
        quad(platform, 'ceiling', [[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]], [0, -1, 0], FURNACE.albedo);
        quad(platform, 'black probe patch', [[-0.5, 0, 0.5], [0.5, 0, 0.5], [0.5, 0, -0.5], [-0.5, 0, -0.5]], [0, 1, 0], 0);
        platform.scene.setEnvironment({ type: 'color', color: [1, 1, 1], intensity: 1 });
        return;
    }
    if (kind === 'corner') {
        quad(platform, 'floor', [[-200, 0, 200], [200, 0, 200], [200, 0, -200], [-200, 0, -200]], [0, 1, 0], ALBEDO);
        const { halfWidth, height } = CORNER_WALL;
        quad(platform, 'wall', [[-halfWidth, 0, 0], [halfWidth, 0, 0], [halfWidth, height, 0], [-halfWidth, height, 0]], [0, 0, 1], ALBEDO);
    } else {
        const half = FURNACE.halfWidth;
        const y = FURNACE.ceilingY;
        if (kind === 'strips') stripFloor(platform);
        else quad(platform, 'floor', [[-half, 0, half], [half, 0, half], [half, 0, -half], [-half, 0, -half]], [0, 1, 0], FURNACE.albedo);
        quad(platform, 'ceiling', [[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]], [0, -1, 0], FURNACE.albedo);
    }
    platform.scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
}

function stripFloor(platform: GIPlatformImpl): void {
    const { width, period, halfLength } = STRIPS;
    const count = Math.round((2 * halfLength) / period);
    const positions: number[] = [];
    const normals: number[] = [];
    const indices: number[] = [];
    for (let strip = 0; strip < count; strip++) {
        const z0 = -halfLength + strip * period;
        const z1 = z0 + width;
        const base = strip * 4;
        positions.push(-halfLength, 0, z1, halfLength, 0, z1, halfLength, 0, z0, -halfLength, 0, z0);
        normals.push(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0);
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    const scene = platform.scene;
    const mesh = scene.createMesh({ positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices), label: 'strip floor' });
    const material = scene.createMaterial({ albedo: [FURNACE.albedo, FURNACE.albedo, FURNACE.albedo], label: 'strip floor' });
    scene.createInstance({ mesh, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], label: 'strip floor' });
}

const CORNER_SUN: LightDescriptor = { type: 'directional', direction: SUN_TRAVEL, color: [1, 1, 1], intensity: SUN_INTENSITY, label: 'sun' };
const FURNACE_SUN: LightDescriptor = { type: 'directional', direction: [0, -1, 0], color: [1, 1, 1], intensity: FURNACE.sunIntensity, castsShadows: false, label: 'furnace sun' };
const CORNER_POINT: LightDescriptor = { type: 'point', position: [0, 1.5, 2], range: 0, color: [1, 1, 1], intensity: 10, label: 'point' };

interface Scenario {
    readonly platform: GIPlatformImpl;
    readonly technique: RadianceCacheTechnique;
    readonly cache: HashGridCache;
    readonly lights: readonly LightHandle[];
    readonly camera: PageCamera;
    readonly screen: ScreenSize;
    frame(): void;
    dispose(): void;
}

async function startScenario(device: GPUDevice, name: string, kind: SceneKind, lights: readonly LightDescriptor[], settings: Partial<RadianceCacheSettings>, screenSize: ScreenSize): Promise<Scenario> {
    const platform = new GIPlatformImpl(device, { label: `radiance-cache-cell-shading ${name}` });
    const technique = platform.addTechnique(new RadianceCacheTechnique({ worldCache: 'gi1-hash-grid', ...settings }));
    platform.setOutput(technique);
    await platform.prepare();
    describe(platform, kind);
    const handles = lights.map((light) => platform.scene.createLight(light));
    const camera = kind === 'corner' ? CORNER_CAMERA : kind === 'ceiling only' ? CEILING_ONLY_CAMERA : kind === 'furnace level' ? FURNACE_LEVEL_CAMERA : FURNACE.camera;
    const { width, height } = screenSize;
    const screen = await PageScreen.create(platform, device, width, height);
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: `radiance-cache-cell-shading ${name}` });
        const input: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(camera, width, height) };
        platform.encode(encoder, input);
        screen.encode(encoder, camera);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    frame();
    await platform.rays.whenBuilt();
    // Past the window lever E8 remembers scene changes for (the scene's creation is one), so the
    // checks start from an empty cache with no change pending.
    for (let index = 0; index < PAST_CHANGES_FRAMES; index++) frame();
    await device.queue.onSubmittedWorkDone();
    technique.resetHistory();
    const cache = technique.worldCache;
    if (!cache) throw new Error(`${name}: no world cache after prepare`);
    return {
        platform,
        technique,
        cache,
        lights: handles,
        camera,
        screen: screenSize,
        frame,
        dispose() {
            screen.dispose();
            platform.dispose();
        },
    };
}

// ---- Reading back ---------------------------------------------------------------------------------

async function readRange(device: GPUDevice, source: GPUBuffer, offset: number, byteLength: number): Promise<ArrayBuffer> {
    const size = Math.max(4, Math.ceil(byteLength / 4) * 4);
    const readback = device.createBuffer({ label: 'cell-shading readback', size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder({ label: 'cell-shading readback' });
    encoder.copyBufferToBuffer(source, offset, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const copy = readback.getMappedRange().slice(0, byteLength);
    readback.unmap();
    readback.destroy();
    return copy;
}

interface RayState {
    /** Per ray: hit point, or null for a miss (origin + hitT × the stored half-precision direction, the point the cache hashes). */
    readonly hits: (Vec3 | null)[];
    /** Per ray: its origin. */
    readonly origins: Vec3[];
    /** Per ray that hit: its direction (unpacked from halves, as the cache reads it) and its length; null for a miss. */
    readonly directions: (Vec3 | null)[];
    readonly hitDistances: number[];
    /** Per ray: rgb radiance and the hit distance, as halves. */
    readonly radiance: Float32Array;
}

async function readRays(device: GPUDevice, scenario: Scenario): Promise<RayState> {
    const probes = scenario.technique.probes;
    if (!probes) throw new Error('no probes after encodeScreen');
    const count = new Uint32Array(await readRange(device, probes.probeRays, 0, 4))[0];
    const words = new Uint32Array(await readRange(device, probes.probeRays, 0, WORLD_CACHE_PROBE_RAYS_HEADER_BYTES + count * WORLD_CACHE_PROBE_RAY_BYTES));
    const floats = new Float32Array(words.buffer);
    const hits: (Vec3 | null)[] = [];
    const origins: Vec3[] = [];
    const directions: (Vec3 | null)[] = [];
    const hitDistances: number[] = [];
    for (let ray = 0; ray < count; ray++) {
        const base = (WORLD_CACHE_PROBE_RAYS_HEADER_BYTES + ray * WORLD_CACHE_PROBE_RAY_BYTES) / 4;
        origins.push([floats[base], floats[base + 1], floats[base + 2]]);
        const hitT = floats[base + 6];
        hitDistances.push(hitT);
        if (hitT < 0) {
            hits.push(null);
            directions.push(null);
            continue;
        }
        const direction = unpackHalf3([words[base + 4], words[base + 5]]);
        directions.push(direction);
        hits.push([floats[base] + hitT * direction[0], floats[base + 1] + hitT * direction[1], floats[base + 2] + hitT * direction[2]]);
    }
    const results = probes.rayScratch.rayResults;
    const packed = new Uint32Array(await readRange(device, results.buffer, results.offset ?? 0, count * 8));
    const radiance = new Float32Array(count * 4);
    for (let index = 0; index < packed.length; index++) {
        radiance[index * 2] = halfBitsToFloat(packed[index] & 0xffff);
        radiance[index * 2 + 1] = halfBitsToFloat(packed[index] >>> 16);
    }
    return { hits, origins, directions, hitDistances, radiance };
}

async function readCounters(device: GPUDevice, cache: HashGridCache): Promise<Uint32Array> {
    return new Uint32Array(await readRange(device, cache.buffers.tileWords, 0, 64 * 4));
}

/** The mean radiance (rgb averaged) of the rays that hit, and how many are within `TOLERANCE` of `expected`. */
function hitRayStats(state: RayState, expected?: number): { mean: number; hits: number; within: number } {
    let sum = 0;
    let hits = 0;
    let within = 0;
    state.hits.forEach((hit, ray) => {
        if (!hit) return;
        const value = (state.radiance[ray * 4] + state.radiance[ray * 4 + 1] + state.radiance[ray * 4 + 2]) / 3;
        sum += value;
        hits++;
        if (expected !== undefined && Math.abs(value / expected - 1) <= TOLERANCE) within++;
    });
    return { mean: sum / Math.max(hits, 1), hits, within };
}

// ---- 1. The lit plane converges ---------------------------------------------------------------------

async function litPlane(device: GPUDevice, mode: Mode, fail: (message: string) => void, screen: ScreenSize = FULL_SCREEN): Promise<Record<string, number>> {
    const scenario = await startScenario(device, `lit plane ${modeName(mode)}`, 'corner', [CORNER_SUN], settingsFor(mode, false), screen);
    try {
        let convergedAt = -1;
        let candidatesMax = 0;
        let shadowRaysMean = 0;
        for (let frame = 1; frame <= LIT_PLANE_FRAMES; frame++) {
            scenario.frame();
            const counters = await readCounters(device, scenario.cache);
            // The counters every frame; the rays every frame or, in the quick form, on `readsRays`' frames.
            const stats = readsRays(frame, LIT_PLANE_FRAMES) ? hitRayStats(await readRays(device, scenario), LIT_RADIANCE) : null;
            shadowRaysMean += counters[HASH_GRID_COUNTER.visibilityRayCount] / LIT_PLANE_FRAMES;
            if (typeof mode === 'number') {
                const candidates = counters[HASH_GRID_COUNTER.cellCandidateCount];
                candidatesMax = Math.max(candidatesMax, candidates);
                const target = counters[HASH_GRID_COUNTER.cellShadedTarget];
                const lit = Math.min(counters[HASH_GRID_COUNTER.cellShadedCount], target);
                if (target !== Math.min(candidates, mode) || !litCountOk(lit, target)) fail(`lit plane ${modeName(mode)} frame ${frame}: ${lit} cells lit of ${candidates} candidates (target ${target})`);
            }
            if (stats === null) continue;
            if (stats.within === stats.hits) {
                if (convergedAt < 0) convergedAt = frame;
            } else convergedAt = -1;
        }
        if (convergedAt < 0) fail(`lit plane ${modeName(mode)}: not every hit ray within 2% of ${LIT_RADIANCE.toFixed(4)} after ${LIT_PLANE_FRAMES} frames`);
        const final = hitRayStats(await readRays(device, scenario), LIT_RADIANCE);
        return { convergedAtFrame: convergedAt, meanOverExpected: Number((final.mean / LIT_RADIANCE).toFixed(5)), hitRays: final.hits, candidatesMax, shadowRaysPerFrame: Math.round(shadowRaysMean) };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

// ---- 2. The queue ---------------------------------------------------------------------------------------

/** `HashGridCache_CellSampleKey` on the CPU. */
function sampleKey(visibilityIndex: number, frameIndex: number): number {
    return (pcgHash((pcgHash((visibilityIndex ^ CELL_SHADING_SALT.select) >>> 0) + pcgHash(frameIndex >>> 0)) >>> 0) | 1) >>> 0;
}

async function queue(device: GPUDevice, fail: (message: string) => void): Promise<Record<string, number>> {
    const budget = BUDGETS[0];
    const scenario = await startScenario(device, 'queue', 'corner', [CORNER_SUN], settingsFor(budget, false), PAGE_SCREEN);
    const tally = { frames: 0, candidates: 0, lit: 0, rankSum: 0, rankCells: 0, keyMismatches: 0, frameOneNotNew: 0, orderViolations: 0 };
    try {
        for (let frame = 1; frame <= QUEUE_FRAMES; frame++) {
            scenario.frame();
            // The frame number the cache's constants carried (g_FrameIndex), which the keys are drawn with.
            const frameIndex = scenario.platform.stats.frame;
            const counters = await readCounters(device, scenario.cache);
            const lists = scenario.cache.rayLists;
            const cellLists = scenario.cache.cellShadingLists;
            if (!lists || !cellLists) throw new Error('no ray lists or cell lists');
            const words = new Uint32Array(await readRange(device, lists.buffer, 0, lists.buffer.size));
            const cellWords = new Uint32Array(await readRange(device, cellLists.buffer, 0, cellLists.buffer.size));
            const layout = lists.layout;
            const cellLayout = cellLists.layout;
            const entries = counters[HASH_GRID_COUNTER.visibilityCount0] + counters[HASH_GRID_COUNTER.visibilityCount1];
            const candidates = counters[HASH_GRID_COUNTER.cellCandidateCount];
            const target = counters[HASH_GRID_COUNTER.cellShadedTarget];
            const lit = Math.min(counters[HASH_GRID_COUNTER.cellShadedCount], target);
            // The cells' entries, in entry order.
            const entriesOf = new Map<number, number[]>();
            for (let entry = 0; entry < entries; entry++) {
                const cell = words[layout.visibilityCellBuffer + entry];
                if (cell === MULTIBOUNCE_MISS_CELL) continue;
                const list = entriesOf.get(cell);
                if (list) list.push(entry);
                else entriesOf.set(cell, [entry]);
            }
            if (candidates !== entriesOf.size) fail(`queue frame ${frame}: ${candidates} candidates for ${entriesOf.size} distinct cells hit`);
            if (target !== Math.min(candidates, budget) || !litCountOk(lit, target)) fail(`queue frame ${frame}: ${lit} lit of ${candidates} candidates at a budget of ${budget} (target ${target})`);
            const entryMask = CELL_CANDIDATE_ENTRY_MASK;
            const candidateCells = new Map<number, { entry: number; bin: number }>();
            for (let index = 0; index < candidates; index++) {
                const word = cellWords[cellLayout.candidates + 2 * index];
                const bin = cellWords[cellLayout.candidates + 2 * index + 1];
                const entry = word & entryMask;
                const cell = words[layout.visibilityCellBuffer + entry];
                if (candidateCells.has(cell)) fail(`queue frame ${frame}: cell ${cell} listed twice`);
                candidateCells.set(cell, { entry, bin });
                // The claimer is the entry with the cell's largest key (a tie, one in billions, is skipped).
                const keys = (entriesOf.get(cell) ?? []).map((other) => sampleKey(other, frameIndex));
                if (keys.length > 0 && sampleKey(entry, frameIndex) !== Math.max(...keys)) tally.keyMismatches++;
                if (frame === 1 && bin >= CELL_SHADING_SUB_BINS * (CELL_PRIORITY_CLASS.newOrChanged + 1)) tally.frameOneNotNew++;
            }
            const litCells = new Set<number>();
            let worstLitBin = 0;
            for (let slot = 0; slot < lit; slot++) {
                const word = cellWords[cellLayout.lit + slot];
                const entry = word & entryMask;
                if (word & CELL_CANDIDATE_CHANGED_BIT) fail(`queue frame ${frame}: a lit cell marked changed with no change`);
                const cell = words[layout.visibilityCellBuffer + entry];
                const candidate = candidateCells.get(cell);
                if (!candidate || candidate.entry !== entry) fail(`queue frame ${frame}: lit slot ${slot} is not a candidate's entry`);
                if (litCells.has(cell)) fail(`queue frame ${frame}: cell ${cell} lit twice`);
                litCells.add(cell);
                worstLitBin = Math.max(worstLitBin, candidate?.bin ?? 0);
                const cellEntries = entriesOf.get(cell) ?? [];
                if (cellEntries.length >= 2) {
                    tally.rankSum += cellEntries.indexOf(entry) / (cellEntries.length - 1);
                    tally.rankCells++;
                }
            }
            for (const [cell, candidate] of candidateCells) if (!litCells.has(cell) && candidate.bin < worstLitBin) tally.orderViolations++;
            tally.frames++;
            tally.candidates += candidates;
            tally.lit += lit;
        }
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
    const meanRank = tally.rankSum / Math.max(tally.rankCells, 1);
    if (tally.rankCells < 2000) fail(`queue: only ${tally.rankCells} lit cells with two or more entries; the rank check needs 2,000`);
    if (Math.abs(meanRank - 0.5) > 0.01) fail(`queue: the sample's rank among its cell's entries averages ${meanRank.toFixed(4)}, not 1/2: the draw isn't uniform`);
    if (tally.keyMismatches > 0) fail(`queue: ${tally.keyMismatches} candidates are not their cell's largest key`);
    if (tally.frameOneNotNew > 0) fail(`queue: ${tally.frameOneNotNew} candidates of the first frame are not in the new class`);
    if (tally.orderViolations > 0) fail(`queue: ${tally.orderViolations} unlit candidates have a better bin than a lit one`);
    return { ...tally, meanRank: Number(meanRank.toFixed(4)), bins: CELL_SHADING_BINS };
}

// ---- 3 and 4. The furnace and the strips --------------------------------------------------------------

function nearCeilingStats(state: RayState, expected: number, camera: PageCamera, screen: ScreenSize): { mean: number; rays: number; off: number } {
    const cellSize = hashGridCacheCellSizeConstant(verticalFieldOfView(frameCamera(camera, screen.width, screen.height).projection), screen.width, screen.height, CELL_SIZE_PIXELS);
    let sum = 0;
    let rays = 0;
    const values: number[] = [];
    state.hits.forEach((hit, ray) => {
        if (!hit || Math.abs(hit[1] - FURNACE.ceilingY) > 1e-3) return;
        if (hashGridCacheGetCellSize(hit, camera.position, { cellSize, minCellSize: 0.1 }) * TILE_CELLS >= NEAR_TILE_SIZE) return;
        const value = (state.radiance[ray * 4] + state.radiance[ray * 4 + 1] + state.radiance[ray * 4 + 2]) / 3;
        sum += value;
        rays++;
        values.push(value);
    });
    const mean = sum / Math.max(rays, 1);
    return { mean, rays, off: values.filter((value) => Math.abs(value / expected - 1) > TOLERANCE).length };
}

async function furnace(device: GPUDevice, mode: Mode, kind: 'furnace' | 'strips' | 'furnace level', fail: (message: string) => void): Promise<Record<string, number>> {
    const expected = kind === 'strips' ? STRIPS_INDIRECT : CEILING_INDIRECT;
    const scenario = await startScenario(device, `${kind} ${modeName(mode)}`, kind, [FURNACE_SUN], settingsFor(mode, true), FULL_SCREEN);
    try {
        let convergedAt = -1;
        for (let frame = 1; frame <= FURNACE_FRAMES; frame++) {
            scenario.frame();
            // Read every 5th frame (and the last): the furnace converges over tens of frames.
            if (frame % 5 !== 0 && frame !== FURNACE_FRAMES) continue;
            const stats = nearCeilingStats(await readRays(device, scenario), expected, scenario.camera, scenario.screen);
            if (Math.abs(stats.mean / expected - 1) <= 0.01) {
                if (convergedAt < 0) convergedAt = frame;
            } else convergedAt = -1;
        }
        const final = nearCeilingStats(await readRays(device, scenario), expected, scenario.camera, scenario.screen);
        const name = `${kind} ${modeName(mode)}`;
        if (final.rays === 0) fail(`${name}: no near ceiling ray`);
        if (kind !== 'strips') {
            if (convergedAt < 0) fail(`${name}: the near ceiling rays average ${final.mean.toFixed(4)}, not ${expected.toFixed(4)} within 1%, after ${FURNACE_FRAMES} frames`);
        } else if (Math.abs(final.mean / expected - 1) > TOLERANCE) fail(`${name}: the near ceiling rays average ${final.mean.toFixed(4)}, expected ${expected.toFixed(4)} within 2%`);
        // The shared bounce (#54) keeps no second-bounce entries, so there are no landings to read: its
        // known answers are the near ceiling mean above and the cold cache's exact samples (section 7).
        if (typeof mode === 'object') {
            if (scenario.cache.secondBounceInUse !== 'shared-cell') fail(`${name}: the second bounce in use is ${scenario.cache.secondBounceInUse}, not shared-cell`);
            return { convergedWithin1PercentAtFrame: convergedAt, meanOverExpected: Number((final.mean / expected).toFixed(5)), nearRays: final.rays, nearRaysOff: final.off };
        }
        const landings = await readSecondBounceLandings(device, scenario.technique, scenario.cache, { camera: FURNACE.camera, width: scenario.screen.width, height: scenario.screen.height, ceilingY: FURNACE.ceilingY });
        // The analytic gate (LANDING_TOLERANCE); `nearRaysOff` is recorded only (see there).
        const nearLandings = landings.nearFloorLandings;
        if (nearLandings.entries < 1000) fail(`${name}: only ${nearLandings.entries} second bounces land on the floor in tiles under ${NEAR_TILE_SIZE} m`);
        else if (Math.abs(nearLandings.mean / CEILING_INDIRECT - 1) > LANDING_TOLERANCE) {
            fail(`${name}: the second bounces landing on the floor in tiles under ${NEAR_TILE_SIZE} m read ${nearLandings.mean.toFixed(4)}, rho L_f = ${CEILING_INDIRECT.toFixed(4)} within ${LANDING_TOLERANCE * 100}%`);
        }
        return {
            convergedWithin1PercentAtFrame: convergedAt,
            meanOverExpected: Number((final.mean / expected).toFixed(5)),
            nearRays: final.rays,
            nearRaysOff: final.off,
            nearFloorLandingsOverRhoLf: Number((nearLandings.mean / CEILING_INDIRECT).toFixed(5)),
            nearFloorLandings: nearLandings.entries,
            throughCacheOverExpected: Number((landings.throughCache.mean / expected).toFixed(5)),
        };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

// ---- 5. Lag after a light change -----------------------------------------------------------------------

async function lag(device: GPUDevice, mode: Mode, light: 'sun' | 'point'): Promise<Record<string, number>> {
    const descriptor = light === 'sun' ? CORNER_SUN : CORNER_POINT;
    const scenario = await startScenario(device, `lag ${light} ${modeName(mode)}`, 'corner', [descriptor], settingsFor(mode, false), PAGE_SCREEN);
    try {
        for (let frame = 0; frame < LAG_CONVERGE_FRAMES; frame++) scenario.frame();
        const before = hitRayStats(await readRays(device, scenario)).mean;
        scenario.platform.scene.updateLight(scenario.lights[0], { intensity: 2 * descriptor.intensity });
        // NaN marks a frame the quick form doesn't read (`readsRays`).
        const means: number[] = [];
        for (let frame = 0; frame < LAG_FRAMES; frame++) {
            scenario.frame();
            if (readsRays(frame + 1, LAG_FRAMES, LAG_SETTLED_FROM + 1)) means.push(hitRayStats(await readRays(device, scenario)).mean);
            else {
                means.push(NaN);
                if (frame % 8 === 7) await device.queue.onSubmittedWorkDone();
            }
        }
        const settledFrames = means.slice(LAG_SETTLED_FROM).filter((value) => !Number.isNaN(value));
        const settled = settledFrames.reduce((sum, value) => sum + value, 0) / settledFrames.length;
        // The first frame after the change from which every later frame read is within 5% of the settled mean.
        let lagFrames = LAG_FRAMES;
        for (let frame = LAG_FRAMES - 1; frame >= 0; frame--) {
            if (Number.isNaN(means[frame])) continue;
            if (Math.abs(means[frame] / settled - 1) > LAG_WITHIN) break;
            lagFrames = frame + 1;
        }
        return {
            framesToWithin5Percent: lagFrames,
            settledOverBefore: Number((settled / before).toFixed(4)),
            firstFrameOverSettled: Number((means[0] / settled).toFixed(4)),
            ...(light === 'sun' ? { settledOverAnalytic: Number((settled / (2 * LIT_RADIANCE)).toFixed(4)) } : {}),
        };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

// ---- 6. A light switched off, and the second bounce after a change ----------------------------------------

/**
 * The sun switched off (intensity 0): frames until the hit rays' mean is under 5% of what it was.
 * With multibounce on: with it off, a hit with no light isn't resolved at all (register D35), so
 * its ray reads 0 at once whatever the cells hold.
 */
async function lagToZero(device: GPUDevice, mode: Mode): Promise<Record<string, number>> {
    const scenario = await startScenario(device, `off ${modeName(mode)}`, 'corner', [CORNER_SUN], settingsFor(mode, true), PAGE_SCREEN);
    try {
        for (let frame = 0; frame < LAG_CONVERGE_FRAMES; frame++) scenario.frame();
        const before = hitRayStats(await readRays(device, scenario)).mean;
        scenario.platform.scene.updateLight(scenario.lights[0], { intensity: 0 });
        let frames = LAG_FRAMES;
        const means: number[] = [];
        for (let frame = 0; frame < 60; frame++) {
            scenario.frame();
            means.push(hitRayStats(await readRays(device, scenario)).mean / before);
        }
        for (let frame = means.length - 1; frame >= 0; frame--) {
            if (means[frame] > LAG_WITHIN) break;
            frames = frame + 1;
        }
        return { framesToUnder5Percent: frames, firstFrameOverBefore: Number(means[0].toFixed(4)), lastFrameOverBefore: Number(means[means.length - 1].toFixed(4)) };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

/** The furnace's sun doubled: frames until the near ceiling rays (the second bounce alone) stay within 5% of where they settle. */
async function multibounceLag(device: GPUDevice, mode: Mode): Promise<Record<string, number>> {
    const scenario = await startScenario(device, `multibounce lag ${modeName(mode)}`, 'furnace', [FURNACE_SUN], settingsFor(mode, true), PAGE_SCREEN);
    try {
        for (let frame = 0; frame < LAG_CONVERGE_FRAMES; frame++) scenario.frame();
        const before = nearCeilingStats(await readRays(device, scenario), CEILING_INDIRECT, scenario.camera, scenario.screen).mean;
        scenario.platform.scene.updateLight(scenario.lights[0], { intensity: 2 * FURNACE.sunIntensity });
        const means: number[] = [];
        for (let frame = 0; frame < LAG_FRAMES; frame++) {
            scenario.frame();
            if (frame < 60 || (frame >= LAG_SETTLED_FROM && readsRays(frame + 1, LAG_FRAMES, LAG_SETTLED_FROM + 1))) means.push(nearCeilingStats(await readRays(device, scenario), 2 * CEILING_INDIRECT, scenario.camera, scenario.screen).mean);
            else {
                means.push(NaN);
                if (frame % 8 === 7) await device.queue.onSubmittedWorkDone();
            }
        }
        const settledFrames = means.slice(LAG_SETTLED_FROM).filter((value) => !Number.isNaN(value));
        const settled = settledFrames.reduce((sum, value) => sum + value, 0) / settledFrames.length;
        let frames = LAG_FRAMES;
        for (let frame = 59; frame >= 0; frame--) {
            if (Math.abs(means[frame] / settled - 1) > LAG_WITHIN) break;
            frames = frame + 1;
        }
        return { framesToWithin5Percent: frames, settledOverBefore: Number((settled / before).toFixed(4)), settledOverAnalytic: Number((settled / (2 * CEILING_INDIRECT)).toFixed(4)) };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

// ---- 7. The shared-cell bounce (pmndrs/gi#54) ------------------------------------------------------------

const SHARED_BUDGET = 20000;
/** Exact samples (a shadowless sun, one light) differ only by the radiance's quantisation and halves. */
const EXACT_TOLERANCE = 0.005;
/** Section 7's bypass scene: cells from 8 m, so the furnace's 3 m segments are all shorter than their cell. */
const BYPASS_MIN_CELL_SIZE = 8;
const BYPASS_FRAMES = 12;

interface LitCellValue {
    /** The lit cell's sample hit: its probe ray's hit point. */
    readonly hit: Vec3;
    readonly direct: [number, number, number, number];
    readonly indirect: [number, number, number, number];
}

/** A cell value (`vec2u`: four halves), its rgb and count. */
function cellValue(words: Uint32Array, element: number): [number, number, number, number] {
    const xy = words[2 * element];
    const zw = words[2 * element + 1];
    return [halfBitsToFloat(xy & 0xffff), halfBitsToFloat(xy >>> 16), halfBitsToFloat(zw & 0xffff), halfBitsToFloat(zw >>> 16)];
}

/** This frame's lit cells (the shade list), each with its sample hit and its finest direct and indirect values. */
async function readLitCells(device: GPUDevice, scenario: Scenario, state: RayState): Promise<{ lit: number; target: number; cells: LitCellValue[] }> {
    const cache = scenario.cache;
    const counters = await readCounters(device, cache);
    const lists = cache.rayLists;
    const cellLists = cache.cellShadingLists;
    if (!lists || !cellLists) throw new Error('no ray lists or cell lists');
    const words = new Uint32Array(await readRange(device, lists.buffer, 0, lists.buffer.size));
    const cellWords = new Uint32Array(await readRange(device, cellLists.buffer, 0, cellLists.buffer.size));
    const values = new Uint32Array(await readRange(device, cache.buffers.cellValues, 0, cache.buffers.cellValues.size));
    const target = counters[HASH_GRID_COUNTER.cellShadedTarget];
    const lit = Math.min(counters[HASH_GRID_COUNTER.cellShadedCount], target);
    const { valueBuffer, valueIndirectBuffer } = cache.layout.cellValues;
    if (valueIndirectBuffer === null) throw new Error('the shared-cell checks need the multibounce arrays (useMultibounce at prepare, register D67)');
    const cells: LitCellValue[] = [];
    for (let slot = 0; slot < lit; slot++) {
        const entry = cellWords[cellLists.layout.lit + slot] & CELL_CANDIDATE_ENTRY_MASK;
        const cell = words[lists.layout.visibilityCellBuffer + entry];
        const hit = state.hits[words[lists.layout.visibilityQueryBuffer + entry]];
        if (!hit) continue;
        cells.push({ hit, direct: cellValue(values, valueBuffer + cell), indirect: cellValue(values, valueIndirectBuffer + cell) });
    }
    return { lit, target, cells };
}

function onCeiling(hit: Vec3): boolean {
    return Math.abs(hit[1] - FURNACE.ceilingY) <= 1e-3;
}

/**
 * 7a. **Cold cache** (the furnace, the first frame from an empty cache): the probes are on the
 * floor, so every lit cell is a ceiling cell, and every destination is cold (no cell has a direct
 * value before ShadeCells), so each lit cell's one continuation lights its landing on the floor
 * with the sun, as ShadeCells would. Under a shadowless sun that sample is exact: every lit cell
 * holds ρ · ρ E / π, one sample.
 */
async function sharedColdCache(device: GPUDevice, fail: (message: string) => void): Promise<Record<string, number>> {
    const mode: SharedMode = { shared: SHARED_BUDGET };
    const scenario = await startScenario(device, `cold ${modeName(mode)}`, 'furnace', [FURNACE_SUN], settingsFor(mode, true), PAGE_SCREEN);
    try {
        scenario.frame();
        if (scenario.cache.secondBounceInUse !== 'shared-cell') fail(`shared cold cache: the second bounce in use is ${scenario.cache.secondBounceInUse}`);
        const { lit, target, cells } = await readLitCells(device, scenario, await readRays(device, scenario));
        const tally = { lit, target, ceilingCells: 0, ceilingOff: 0, notOneSample: 0, ceilingMean: 0 };
        for (const cell of cells) {
            const [r, g, b, count] = cell.indirect;
            if (count !== 1) tally.notOneSample++;
            if (!onCeiling(cell.hit)) continue;
            const value = (r + g + b) / 3;
            tally.ceilingCells++;
            tally.ceilingMean += value;
            if (Math.abs(value / CEILING_INDIRECT - 1) > EXACT_TOLERANCE) tally.ceilingOff++;
        }
        tally.ceilingMean = Number((tally.ceilingMean / Math.max(tally.ceilingCells, 1) / CEILING_INDIRECT).toFixed(5));
        if (tally.ceilingCells < 1000) fail(`shared cold cache: only ${tally.ceilingCells} lit ceiling cells`);
        if (tally.notOneSample > 0) fail(`shared cold cache: ${tally.notOneSample} lit cells don't hold exactly one indirect sample after the first frame`);
        // A continuation leaving the 400 m floor (about 1 in 5,000 at 3 m) misses: allow 0.5%.
        if (tally.ceilingOff > 0.005 * tally.ceilingCells) fail(`shared cold cache: ${tally.ceilingOff} of ${tally.ceilingCells} lit ceiling cells are not rho^2 E / pi = ${CEILING_INDIRECT.toFixed(4)} within ${EXACT_TOLERANCE * 100}% (mean ${tally.ceilingMean})`);
        return tally;
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

/**
 * 7b. **Indirect miss** (the ceiling only, under a white sky): the lit cells are ceiling cells,
 * whose continuations go down and miss (or land on the black patch). The sky reaches the ceiling
 * through its own light sample (its direct value), so a miss is a sample of no light: every lit
 * cell's indirect value is exactly 0, with a count (a miss is counted, not skipped, which the
 * strips' half in 7d needs too), and its direct value is lit.
 */
async function sharedMiss(device: GPUDevice, fail: (message: string) => void): Promise<Record<string, number>> {
    const mode: SharedMode = { shared: SHARED_BUDGET };
    const scenario = await startScenario(device, `miss ${modeName(mode)}`, 'ceiling only', [], settingsFor(mode, true), PAGE_SCREEN);
    const tally = { ceilingCells: 0, lit: 0, indirectNotZero: 0, uncounted: 0, directLit: 0 };
    try {
        for (let frame = 1; frame <= 5; frame++) {
            scenario.frame();
            const { lit, cells } = await readLitCells(device, scenario, await readRays(device, scenario));
            tally.lit += lit;
            for (const cell of cells) {
                if (!onCeiling(cell.hit)) continue;
                tally.ceilingCells++;
                const [r, g, b, count] = cell.indirect;
                if (r !== 0 || g !== 0 || b !== 0) tally.indirectNotZero++;
                if (!(count >= 1)) tally.uncounted++;
                if (cell.direct[0] > 0) tally.directLit++;
            }
        }
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
    if (tally.ceilingCells < 1000) fail(`shared miss: only ${tally.ceilingCells} lit ceiling cells`);
    if (tally.indirectNotZero > 0) fail(`shared miss: ${tally.indirectNotZero} of ${tally.ceilingCells} lit ceiling cells have indirect light though their continuations miss (the sky counted twice?)`);
    if (tally.uncounted > 0) fail(`shared miss: ${tally.uncounted} lit ceiling cells have no indirect sample: a miss must count as a sample of no light`);
    // The sky lights the ceiling (its direct value): the scene is lit, so a zero indirect means something.
    if (tally.directLit < 0.9 * tally.ceilingCells) fail(`shared miss: only ${tally.directLit} of ${tally.ceilingCells} lit ceiling cells have direct light from the sky`);
    return tally;
}

/**
 * 7c. **Short-ray bypass** (the furnace with cells from 8 m, at a budget of 0): a probe ray shorter
 * than its cell reads no cell, so ShortRayBounce gives it its own continuation, kept with
 * probability 1 - p and weighted 1 / (1 - p). Its 3 m segment to the floor is shorter than its cell
 * too, so it is lit at the landing (exact, as in 7a). Over the frames the near ceiling rays that
 * bypass average ρ² E / π within 1.5%; with no cell lit, every ray that doesn't bypass reads 0.
 */
async function sharedBypass(device: GPUDevice, fail: (message: string) => void): Promise<Record<string, number>> {
    const mode: SharedMode = { shared: 0, minCellSize: BYPASS_MIN_CELL_SIZE };
    const scenario = await startScenario(device, `bypass ${modeName(mode)}`, 'furnace', [FURNACE_SUN], settingsFor(mode, true), FULL_SCREEN);
    const { width, height } = scenario.screen;
    const cellSize = hashGridCacheCellSizeConstant(verticalFieldOfView(frameCamera(FURNACE.camera, width, height).projection), width, height, CELL_SIZE_PIXELS);
    const tally = { bypassRays: 0, bypassSum: 0, kept: 0, throughCellRays: 0, throughCellLit: 0, nonFinite: 0 };
    try {
        for (let frame = 1; frame <= BYPASS_FRAMES; frame++) {
            scenario.frame();
            const state = await readRays(device, scenario);
            state.hits.forEach((hit, ray) => {
                if (!hit || !onCeiling(hit)) return;
                const value = (state.radiance[ray * 4] + state.radiance[ray * 4 + 1] + state.radiance[ray * 4 + 2]) / 3;
                if (!Number.isFinite(value)) {
                    tally.nonFinite++;
                    return;
                }
                const length = Math.hypot(hit[0] - state.origins[ray][0], hit[1] - state.origins[ray][1], hit[2] - state.origins[ray][2]);
                const cell = hashGridCacheGetCellSize(hit, FURNACE.camera.position, { cellSize, minCellSize: BYPASS_MIN_CELL_SIZE });
                // Clear of the threshold either way (the GPU's distance can round across it).
                if (length < 0.99 * cell) {
                    tally.bypassRays++;
                    tally.bypassSum += value;
                    if (value > 0) tally.kept++;
                } else if (length > 1.01 * cell) {
                    tally.throughCellRays++;
                    if (value !== 0) tally.throughCellLit++;
                }
            });
        }
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
    const mean = tally.bypassSum / Math.max(tally.bypassRays, 1);
    if (tally.bypassRays < 10000) fail(`shared bypass: only ${tally.bypassRays} ceiling rays shorter than their cell`);
    else if (Math.abs(mean / CEILING_INDIRECT - 1) > 0.015) fail(`shared bypass: the ceiling rays shorter than their cell average ${mean.toFixed(4)}, rho^2 E / pi = ${CEILING_INDIRECT.toFixed(4)} within 1.5% (kept ${tally.kept} of ${tally.bypassRays})`);
    if (tally.throughCellLit > 0) fail(`shared bypass: ${tally.throughCellLit} of ${tally.throughCellRays} ceiling rays through their cell have light at a budget of 0`);
    if (tally.nonFinite > 0) fail(`shared bypass: ${tally.nonFinite} ray radiances are not finite`);
    return { ...tally, bypassMeanOverExpected: Number((mean / CEILING_INDIRECT).toFixed(5)), keptShare: Number((tally.kept / Math.max(tally.bypassRays, 1)).toFixed(4)) };
}

/**
 * 7e. **Zero budget** (the furnace, budget 0, from an empty cache): nothing is lit (target and lit
 * count 0 every frame), no indirect sample reaches a cell, and so every probe ray (none is shorter
 * than its cell here) reads exactly 0, never NaN.
 */
async function sharedZeroBudget(device: GPUDevice, fail: (message: string) => void): Promise<Record<string, number>> {
    const mode: SharedMode = { shared: 0 };
    const scenario = await startScenario(device, `zero ${modeName(mode)}`, 'furnace', [FURNACE_SUN], settingsFor(mode, true), PAGE_SCREEN);
    const { width, height } = scenario.screen;
    const cellSize = hashGridCacheCellSizeConstant(verticalFieldOfView(frameCamera(FURNACE.camera, width, height).projection), width, height, CELL_SIZE_PIXELS);
    const tally = { frames: 0, hitRays: 0, litRays: 0, nonFinite: 0, litCounts: 0, shortRays: 0 };
    try {
        for (let frame = 1; frame <= 20; frame++) {
            scenario.frame();
            const counters = await readCounters(device, scenario.cache);
            if (counters[HASH_GRID_COUNTER.cellShadedTarget] !== 0 || counters[HASH_GRID_COUNTER.cellShadedCount] !== 0) tally.litCounts++;
            const state = await readRays(device, scenario);
            state.hits.forEach((hit, ray) => {
                if (!hit) return;
                // A ray about as short as its cell or shorter may bypass, and has its own bounce (7c).
                const length = Math.hypot(hit[0] - state.origins[ray][0], hit[1] - state.origins[ray][1], hit[2] - state.origins[ray][2]);
                if (length <= 1.01 * hashGridCacheGetCellSize(hit, FURNACE.camera.position, { cellSize, minCellSize: 0.1 })) {
                    tally.shortRays++;
                    return;
                }
                tally.hitRays++;
                const value = state.radiance[ray * 4] + state.radiance[ray * 4 + 1] + state.radiance[ray * 4 + 2];
                if (!Number.isFinite(value)) tally.nonFinite++;
                else if (value !== 0) tally.litRays++;
            });
            tally.frames++;
        }
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
    if (tally.litCounts > 0) fail(`shared zero budget: ${tally.litCounts} frames lit cells at a budget of 0`);
    if (tally.hitRays === 0) fail('shared zero budget: no ray hit');
    if (tally.litRays > 0) fail(`shared zero budget: ${tally.litRays} of ${tally.hitRays} hit rays have light with no cell lit`);
    if (tally.nonFinite > 0) fail(`shared zero budget: ${tally.nonFinite} ray radiances are not finite`);
    return tally;
}

/** Wall-clock seconds each part of the page took, to see where its time goes. */
const seconds: Record<string, number> = {};
let partStart = performance.now();
/** Ends the part that started at the last call (or the page's start) as `name`. */
function partDone(name: string): void {
    const now = performance.now();
    seconds[name] = Number(((now - partStart) / 1000).toFixed(1));
    partStart = now;
}

// ---- Issue 268: the corner's wall-foot cells (a diagnostic, not a gate) ------------------------------

/**
 * pmndrs/gi#268: at 640 × 360 a few floor cells at the corner's wall foot read 3-8% low from about
 * frame 20. In the corner every lit sample is exactly `LIT_RADIANCE` (one sun, floor and wall both
 * at 45° to it, so the light choice's weight is 1), and a cell's stored mean is a weighted mean of
 * its samples (UpdateTiles' blend keeps the mean on a sample-free frame and only steps the count
 * down). So a cell can read low only by holding samples of less light: a hit with no light to
 * draw (register D63, `HashGridCache_AddSampleOfNoLight`) or a shadow ray that was occluded. The
 * cell's size decides which hits share it, so "cell size alone" still needs such samples from
 * somewhere. This run records, frame by frame, where they come from:
 *
 * - per first-bounce entry (a probe ray's hit and its cell): whether it got a shadow ray (none is a
 *   D63 sample of 0; per hit only, since budgeted cells are lit in ShadeCells, which the lists
 *   don't show), whether it bypassed the cache (its own light then reads in its ray, so an occluded
 *   one shows as a dark ray), and what the CPU says the hit can get: on the floor, the wall's front
 *   or back face, the floor in the wall's shadow, or within `SURFACE_EPSILON` of both planes;
 * - for each cell whose ray reads low (under 98% of `LIT_RADIANCE`, through the cell): its key
 *   (level, cell and tile size in metres, direction bin, short-ray flag), the stored values of its
 *   four levels and the level the ray read (`hashGridCacheFilteredRadiance`), and the tallies
 *   above for the cell and for every finest cell under the level read, with the frames they came.
 *
 * Variants, as A/B switches through settings and the scene only (no shader changes): a shadowless
 * sun (no occluded samples, D63 still on), cells the size in metres of the other screen's, a
 * larger sample cap (a few zero samples dip a cell by about their share / cap and fade; a steady
 * share of zero hits doesn't depend on the cap), and the budgeted mode.
 */
const WALL_FOOT_FRAMES = LIT_PLANE_FRAMES;
/** Frames whose low-ray counts are reported. */
const WALL_FOOT_CHECKPOINTS = [20, 40, 60, 100, 150] as const;
/** From this frame low cells are inspected (before it, the cache is still filling and nearly every ray reads under the target). */
const WALL_FOOT_INSPECT_FROM = 16;
/** At most this many low cells a frame have their tile's values read back. */
const WALL_FOOT_INSPECTED_PER_FRAME = 24;
/** The low cells reported in full, the ones low on the most frames. */
const WALL_FOOT_REPORTED_CELLS = 8;
/** Observations and event frames kept per cell. */
const WALL_FOOT_KEPT_OBSERVATIONS = 6;
const WALL_FOOT_KEPT_EVENT_FRAMES = 24;
/**
 * A hit this close to a plane is on it. The hit point the cache hashes is the origin plus hitT
 * times a half-precision direction, so it is off its plane by up to about 5e-4 × the ray's length.
 */
const SURFACE_EPSILON = 0.01;
/** The larger sample cap of the cap variant (GI-1.2's default is 16, gi1.h:63). */
const WALL_FOOT_LARGE_SAMPLE_CAP = 64;
/** The grid's smallest cell (`hashGridCacheMinCellSize`), which the page leaves at its default. */
const DEFAULT_MIN_CELL_SIZE = DEFAULT_RADIANCE_CACHE_SETTINGS.hashGridCacheMinCellSize;

/** What a corner hit can get from the sun, by where it is. */
type CornerHitClass = 'floor' | 'floor in the wall shadow' | 'wall front' | 'wall back' | 'corner' | 'other';

function classifyCornerHit(hit: Vec3, origin: Vec3): CornerHitClass {
    const onFloor = Math.abs(hit[1]) <= SURFACE_EPSILON;
    const onWall = Math.abs(hit[2]) <= SURFACE_EPSILON && hit[1] >= -SURFACE_EPSILON && hit[1] <= CORNER_WALL.height + SURFACE_EPSILON && Math.abs(hit[0]) <= CORNER_WALL.halfWidth + SURFACE_EPSILON;
    if (onFloor && onWall) return 'corner';
    if (onWall) return origin[2] >= 0 ? 'wall front' : 'wall back';
    if (!onFloor) return 'other';
    // The sun comes down at 45° from +z, so the wall shades the floor behind it as far as its height.
    const inShadow = hit[2] < 0 && hit[2] > -CORNER_WALL.height && Math.abs(hit[0]) <= CORNER_WALL.halfWidth;
    return inShadow ? 'floor in the wall shadow' : 'floor';
}

/** A hit the sun can't light: a back face (no light to draw, D63), or the floor in the wall's shadow while the sun casts shadows. */
function unlitByGeometry(hitClass: CornerHitClass, sunCastsShadows: boolean): boolean {
    return hitClass === 'wall back' || (hitClass === 'floor in the wall shadow' && sunCastsShadows);
}

interface WallFootVariant {
    readonly name: string;
    readonly mode: 'per-hit' | number;
    readonly screen: ScreenSize;
    readonly cellPixels: number;
    readonly maxSampleCount: number;
    readonly sunCastsShadows: boolean;
}

/** The other of the two screens the page uses, and the cell size in pixels that gives a screen the other screen's cells in metres. */
function otherScreen(screen: ScreenSize): ScreenSize {
    return screen.height >= FULL_SCREEN.height ? QUICK_SCREEN : FULL_SCREEN;
}
function cellPixelsForMetresOf(screen: ScreenSize, source: ScreenSize): number {
    return (CELL_SIZE_PIXELS * screen.height) / source.height;
}

function wallFootVariants(screen: ScreenSize): WallFootVariant[] {
    const size = `${screen.width}x${screen.height}`;
    const other = otherScreen(screen);
    const base = { mode: 'per-hit', screen, cellPixels: CELL_SIZE_PIXELS, maxSampleCount: DEFAULT_RADIANCE_CACHE_SETTINGS.hashGridCacheMaxSampleCount, sunCastsShadows: true } as const;
    return [
        { ...base, name: `${size} per hit` },
        { ...base, name: `${size} per hit, shadowless sun`, sunCastsShadows: false },
        { ...base, name: `${size} per hit, cells of ${other.width}x${other.height} in metres (${cellPixelsForMetresOf(screen, other)} px)`, cellPixels: cellPixelsForMetresOf(screen, other) },
        { ...base, name: `${size} per hit, sample cap ${WALL_FOOT_LARGE_SAMPLE_CAP}`, maxSampleCount: WALL_FOOT_LARGE_SAMPLE_CAP },
        { ...base, name: `${size} budgeted 5k`, mode: BUDGETS[0] },
        { ...base, name: `${other.width}x${other.height} per hit, cells of ${size} in metres (${cellPixelsForMetresOf(other, screen)} px)`, screen: other, cellPixels: cellPixelsForMetresOf(other, screen) },
    ];
}

/** Per finest cell, over the run: its entries and the ones that can bring it less than the lit radiance. */
interface CellTally {
    entries: number;
    framesWithEntries: number;
    /** Per hit: entries with no shadow ray, each a sample of 0 (D63). Budgeted: not seen (ShadeCells). */
    noLight: number;
    bypass: number;
    /** Bypassing entries whose ray (lit by the entry's own shadow ray) reads low: an occluded shadow ray. */
    bypassDark: number;
    unlitByGeometry: number;
    corner: number;
    /** Entries whose probe ray started behind the wall (z < 0 within its width and height). */
    originBehindWall: number;
    /** Frames with a noLight, bypassDark, unlit, corner or behind-the-wall entry. */
    eventFrames: number[];
    /** The first frame the cell had an entry (a zero in its first frames weighs most once its count reaches the cap). */
    firstFrame: number;
    lastFrame: number;
}

function emptyTally(): CellTally {
    return { entries: 0, framesWithEntries: 0, noLight: 0, bypass: 0, bypassDark: 0, unlitByGeometry: 0, corner: 0, originBehindWall: 0, eventFrames: [], firstFrame: 0, lastFrame: 0 };
}

function addTallies(tallies: readonly CellTally[]): Omit<CellTally, 'lastFrame'> {
    const sum = emptyTally();
    sum.firstFrame = tallies.length > 0 ? Math.min(...tallies.map((tally) => tally.firstFrame)) : 0;
    const frames = new Set<number>();
    for (const tally of tallies) {
        sum.entries += tally.entries;
        sum.framesWithEntries = Math.max(sum.framesWithEntries, tally.framesWithEntries);
        sum.noLight += tally.noLight;
        sum.bypass += tally.bypass;
        sum.bypassDark += tally.bypassDark;
        sum.unlitByGeometry += tally.unlitByGeometry;
        sum.corner += tally.corner;
        sum.originBehindWall += tally.originBehindWall;
        for (const frame of tally.eventFrames) frames.add(frame);
    }
    const { lastFrame: _lastFrame, ...rest } = sum;
    return { ...rest, eventFrames: [...frames].sort((a, b) => a - b).slice(0, WALL_FOOT_KEPT_EVENT_FRAMES) };
}

/** This frame's first-bounce entries: each one's cell and probe ray, and its shadow ray (0 none, 1 one, 2 one that bypasses the cache). */
interface FirstBounceEntries {
    readonly cells: Uint32Array;
    readonly queries: Uint32Array;
    readonly shadow: Uint8Array;
}

async function readFirstBounceEntries(device: GPUDevice, cache: HashGridCache, counters: Uint32Array): Promise<FirstBounceEntries> {
    const lists = cache.rayLists;
    if (!lists) throw new Error('no ray lists');
    const count = counters[HASH_GRID_COUNTER.visibilityCount0];
    // Single bounce: the shadow-ray list holds first-bounce entries only.
    const shadowRays = Math.min(counters[HASH_GRID_COUNTER.visibilityRayCount], count);
    const cells = new Uint32Array(await readRange(device, lists.buffer, lists.layout.visibilityCellBuffer * 4, count * 4));
    const queries = new Uint32Array(await readRange(device, lists.buffer, lists.layout.visibilityQueryBuffer * 4, count * 4));
    const shadowWords = new Uint32Array(await readRange(device, lists.buffer, lists.layout.visibilityRayBuffer * 4, shadowRays * 4));
    const shadow = new Uint8Array(count);
    for (const word of shadowWords) {
        const entry = (word & ~BYPASS_CACHE_BIT) >>> 0;
        if (entry < count) shadow[entry] = (word & BYPASS_CACHE_BIT) !== 0 ? 2 : 1;
    }
    return { cells, queries, shadow };
}

/** One cell's four levels (finest first; null where the tile has no such level), read back from its tile. */
async function readCellLevels(device: GPUDevice, cache: HashGridCache, cell: number): Promise<{ levels: (CellValue | null)[]; tileIndex: number; cellOffset: readonly [number, number] }> {
    const capacity = cache.capacity;
    const { tileIndex, cellOffset } = hashGridCacheCellOffsetMip0(cell, capacity);
    const firstCell = tileIndex * capacity.numCellsPerTile;
    const element = cache.layout.cellValues.valueBuffer + firstCell;
    const words = new Uint32Array(await readRange(device, cache.buffers.cellValues, element * 8, capacity.numCellsPerTile * 8));
    const levels: (CellValue | null)[] = [];
    for (let mip = 0; mip < 4; mip++) {
        if (mip > 0 && capacity.sizeTileMip[mip] === 0) {
            levels.push(null);
            continue;
        }
        levels.push(cellValue(words, hashGridCacheCellIndex(cellOffset, tileIndex, mip, capacity) - firstCell));
    }
    return { levels, tileIndex, cellOffset };
}

function valueOverLit(value: CellValue): number {
    return Number(((value[0] + value[1] + value[2]) / 3 / Math.max(value[3], 1) / LIT_RADIANCE).toFixed(4));
}

interface LowCellObservation {
    readonly frame: number;
    readonly rayOverLit: number;
    readonly levelRead: number;
    readonly levelReadCellSizeMetres: number;
    readonly levelReadOverLit: number;
    readonly levelReadCount: number;
    readonly finestOverLit: number;
    readonly finestCount: number;
}

interface LowCell {
    framesLow: number;
    firstLowFrame: number;
    lastLowFrame: number;
    minRayOverLit: number;
    hit: Vec3;
    /** The low rays' origins on the observed frames: their heights and surfaces. */
    originHeights: [number, number];
    originSurfaces: Record<string, number>;
    key: Record<string, unknown>;
    cellSizeMetres: number;
    /** The coarsest level a low ray of this cell read, and its block of finest cells. */
    coarsestLevelRead: number;
    tileIndex: number;
    cellOffset: readonly [number, number];
    observations: LowCellObservation[];
}

function originSurface(origin: Vec3): string {
    if (Math.abs(origin[2]) < 0.05 && origin[1] > 0.02) return 'wall';
    if (Math.abs(origin[1]) < 0.05) return 'floor';
    return 'other';
}

function rounded(vector: Vec3, digits = 3): Vec3 {
    return [Number(vector[0].toFixed(digits)), Number(vector[1].toFixed(digits)), Number(vector[2].toFixed(digits))];
}

/** The lit plane from an empty cache under one variant, with the record described above. */
async function wallFootRun(device: GPUDevice, variant: WallFootVariant): Promise<Record<string, unknown>> {
    const budgeted = typeof variant.mode === 'number';
    const settings: Partial<RadianceCacheSettings> = { ...settingsFor(variant.mode, false), hashGridCacheCellSize: variant.cellPixels, hashGridCacheMaxSampleCount: variant.maxSampleCount };
    const sun: LightDescriptor = { ...CORNER_SUN, castsShadows: variant.sunCastsShadows };
    const scenario = await startScenario(device, `wall foot ${variant.name}`, 'corner', [sun], settings, variant.screen);
    const { width, height } = variant.screen;
    // Read before the scenario is disposed (the cache's capacity goes with it).
    const capacity = scenario.cache.capacity;
    const constants = {
        cellSize: hashGridCacheCellSizeConstant(verticalFieldOfView(frameCamera(CORNER_CAMERA, width, height).projection), width, height, variant.cellPixels),
        minCellSize: DEFAULT_MIN_CELL_SIZE,
        tileCellRatio: TILE_CELLS,
        numBuckets: capacity.numBuckets,
    };
    const tallies = new Map<number, CellTally>();
    const lowCells = new Map<number, LowCell>();
    const checkpoints: Record<string, Record<string, number>> = {};
    const totals: Record<string, number> = { entries: 0, noLight: 0, bypass: 0, bypassDark: 0, originBehindWall: 0 };
    const hitClasses: Record<string, number> = {};
    let convergedAt = -1;
    let lastFrameWithLowCellRay = 0;
    try {
        for (let frame = 1; frame <= WALL_FOOT_FRAMES; frame++) {
            scenario.frame();
            const state = await readRays(device, scenario);
            const entries = await readFirstBounceEntries(device, scenario.cache, await readCounters(device, scenario.cache));
            const value = (ray: number): number => (state.radiance[ray * 4] + state.radiance[ray * 4 + 1] + state.radiance[ray * 4 + 2]) / 3;
            const entryOfRay = new Int32Array(state.hits.length).fill(-1);

            // The entries: tallies per cell.
            const touched = new Set<number>();
            for (let entry = 0; entry < entries.cells.length; entry++) {
                const ray = entries.queries[entry];
                const hit = state.hits[ray];
                if (!hit) continue;
                entryOfRay[ray] = entry;
                const cell = entries.cells[entry];
                let tally = tallies.get(cell);
                if (!tally) {
                    tally = emptyTally();
                    tally.firstFrame = frame;
                    tallies.set(cell, tally);
                }
                if (!touched.has(cell)) {
                    touched.add(cell);
                    tally.framesWithEntries++;
                }
                tally.lastFrame = frame;
                tally.entries++;
                totals.entries++;
                const origin = state.origins[ray];
                const hitClass = classifyCornerHit(hit, origin);
                hitClasses[hitClass] = (hitClasses[hitClass] ?? 0) + 1;
                let event = false;
                if (unlitByGeometry(hitClass, variant.sunCastsShadows)) {
                    tally.unlitByGeometry++;
                    event = true;
                }
                if (hitClass === 'corner') {
                    tally.corner++;
                    event = true;
                }
                if (origin[2] < 0 && Math.abs(origin[0]) <= CORNER_WALL.halfWidth && origin[1] <= CORNER_WALL.height) {
                    tally.originBehindWall++;
                    totals.originBehindWall++;
                    event = true;
                }
                if (!budgeted && entries.shadow[entry] === 0) {
                    tally.noLight++;
                    totals.noLight++;
                    event = true;
                }
                if (entries.shadow[entry] === 2) {
                    tally.bypass++;
                    totals.bypass++;
                    if (value(ray) < (1 - TOLERANCE) * LIT_RADIANCE) {
                        tally.bypassDark++;
                        totals.bypassDark++;
                        event = true;
                    }
                }
                if (event && tally.eventFrames.at(-1) !== frame && tally.eventFrames.length < WALL_FOOT_KEPT_EVENT_FRAMES) tally.eventFrames.push(frame);
            }

            // The rays that read low, by why.
            const low = { throughCell: 0, bypass: 0, noLight: 0, noEntry: 0, high: 0 };
            const lowThroughCell = new Map<number, number[]>();
            state.hits.forEach((hit, ray) => {
                if (!hit) return;
                const ratio = value(ray) / LIT_RADIANCE;
                if (ratio > 1 + TOLERANCE) low.high++;
                if (ratio >= 1 - TOLERANCE) return;
                const entry = entryOfRay[ray];
                if (entry < 0) low.noEntry++;
                else if (entries.shadow[entry] === 2) low.bypass++;
                else if (!budgeted && entries.shadow[entry] === 0) low.noLight++;
                else {
                    low.throughCell++;
                    const cell = entries.cells[entry];
                    const rays = lowThroughCell.get(cell);
                    if (rays) rays.push(ray);
                    else lowThroughCell.set(cell, [ray]);
                }
            });
            const anyLow = low.throughCell + low.bypass + low.noLight + low.noEntry > 0;
            if (!anyLow) {
                if (convergedAt < 0) convergedAt = frame;
            } else convergedAt = -1;
            if (low.throughCell > 0) lastFrameWithLowCellRay = frame;
            if ((WALL_FOOT_CHECKPOINTS as readonly number[]).includes(frame)) checkpoints[`frame ${frame}`] = { ...low, lowCells: lowThroughCell.size };

            // The low cells: their keys, levels and the level their rays read.
            if (frame < WALL_FOOT_INSPECT_FROM) continue;
            const inspected = [...lowThroughCell].sort((a, b) => b[1].length - a[1].length).slice(0, WALL_FOOT_INSPECTED_PER_FRAME);
            for (const [cell, rays] of inspected) {
                const ray = rays[0];
                const hit = state.hits[ray];
                const direction = state.directions[ray];
                if (!hit || !direction) continue;
                const rayOverLit = Math.min(...rays.map(value)) / LIT_RADIANCE;
                let record = lowCells.get(cell);
                if (record) {
                    record.framesLow++;
                    record.lastLowFrame = frame;
                    record.minRayOverLit = Math.min(record.minRayOverLit, rayOverLit);
                }
                // The tile's values are read back only while the cell's observations aren't all kept.
                if (record && record.observations.length >= WALL_FOOT_KEPT_OBSERVATIONS) continue;
                const { levels, tileIndex, cellOffset } = await readCellLevels(device, scenario.cache, cell);
                const read = hashGridCacheFilteredRadiance(levels, variant.maxSampleCount);
                if (!record) {
                    const desc = hashGridCacheGetDesc({ eyePosition: CORNER_CAMERA.position, hitPosition: hit, direction, hitDistance: state.hitDistances[ray] }, constants);
                    const absolute = direction.map(Math.abs);
                    const dominantAxis = 'xyz'[absolute.indexOf(Math.max(...absolute))];
                    record = {
                        framesLow: 1,
                        firstLowFrame: frame,
                        lastLowFrame: frame,
                        minRayOverLit: rayOverLit,
                        hit: rounded(hit),
                        originHeights: [Infinity, -Infinity],
                        originSurfaces: {},
                        key: { level: desc.level, tileCoordinate: desc.tileCoordinate, directionBin: desc.directionBin, shortRay: desc.shortRay, dominantAxis, cellOffset: desc.cellOffset },
                        cellSizeMetres: desc.cellSize,
                        coarsestLevelRead: 0,
                        tileIndex,
                        cellOffset,
                        observations: [],
                    };
                    lowCells.set(cell, record);
                }
                record.coarsestLevelRead = Math.max(record.coarsestLevelRead, read.level);
                for (const lowRay of rays) {
                    const origin = state.origins[lowRay];
                    record.originHeights = [Math.min(record.originHeights[0], origin[1]), Math.max(record.originHeights[1], origin[1])];
                    const surface = originSurface(origin);
                    record.originSurfaces[surface] = (record.originSurfaces[surface] ?? 0) + 1;
                }
                const finest = levels[0];
                record.observations.push({
                    frame,
                    rayOverLit: Number(rayOverLit.toFixed(4)),
                    levelRead: read.level,
                    levelReadCellSizeMetres: record.cellSizeMetres * 2 ** read.level,
                    levelReadOverLit: valueOverLit(read.value),
                    levelReadCount: read.value[3],
                    finestOverLit: finest ? valueOverLit(finest) : NaN,
                    finestCount: finest ? finest[3] : NaN,
                });
            }
        }
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }

    // The cells low on the most frames, with their own tallies and their level-read block's.
    const reported = [...lowCells].sort((a, b) => b[1].framesLow - a[1].framesLow).slice(0, WALL_FOOT_REPORTED_CELLS);
    const cells = reported.map(([cell, record]) => {
        const level = record.coarsestLevelRead;
        const side = 1 << level;
        const blockX = (record.cellOffset[0] >> level) << level;
        const blockY = (record.cellOffset[1] >> level) << level;
        const block: CellTally[] = [];
        for (let y = blockY; y < blockY + side; y++) {
            for (let x = blockX; x < blockX + side; x++) {
                const tally = tallies.get(hashGridCacheCellIndex([x, y], record.tileIndex, 0, capacity));
                if (tally) block.push(tally);
            }
        }
        const { lastFrame: _lastFrame, ...own } = tallies.get(cell) ?? emptyTally();
        return {
            cell,
            hit: record.hit,
            originHeights: record.originHeights.map((height) => Number(height.toFixed(3))),
            originSurfaces: record.originSurfaces,
            cellSizeMetres: record.cellSizeMetres,
            key: record.key,
            framesLow: record.framesLow,
            firstLowFrame: record.firstLowFrame,
            lastLowFrame: record.lastLowFrame,
            minRayOverLit: Number(record.minRayOverLit.toFixed(4)),
            coarsestLevelRead: level,
            observations: record.observations,
            cellTally: own,
            levelReadBlockTally: { cells: block.length, ...addTallies(block) },
        };
    });
    return {
        settings: { mode: budgeted ? `budgeted ${variant.mode}` : 'per hit', screen: `${width}x${height}`, cellPixels: variant.cellPixels, maxSampleCount: variant.maxSampleCount, sunCastsShadows: variant.sunCastsShadows },
        cellSizeAtWallFootMetres: hashGridCacheGetCellSize([-0.5, 0, 0.5], CORNER_CAMERA.position, constants),
        convergedAtFrame: convergedAt,
        lastFrameWithLowCellRay,
        lowCellsSeen: lowCells.size,
        checkpoints,
        totals: { ...totals, noLight: budgeted ? 'not seen (budgeted)' : totals.noLight, hitClasses },
        cells,
    };
}

/** `VITE_RC_CELL_SHADING_ONLY=lit-plane`: the lit plane's gates on `screen`, then the wall-foot record under each variant. */
async function litPlaneDiagnosis(device: GPUDevice, screen: ScreenSize, modes: readonly Mode[], data: Record<string, unknown>, fail: (message: string) => void): Promise<void> {
    const lit: Record<string, unknown> = {};
    for (const mode of modes) lit[modeName(mode)] = await litPlane(device, mode, fail, screen);
    data.litPlane = lit;
    partDone('litPlane');
    const wallFoot: Record<string, unknown> = {};
    for (const variant of wallFootVariants(screen)) wallFoot[variant.name] = await wallFootRun(device, variant);
    data.wallFoot = wallFoot;
    partDone('wallFoot');
}

/** Sections 1 to 6 (lever E8 and experiment E9). */
async function sectionsOneToSix(device: GPUDevice, modes: readonly Mode[], data: Record<string, unknown>, fail: (message: string) => void): Promise<void> {
    const lit: Record<string, unknown> = {};
    for (const mode of modes) lit[modeName(mode)] = await litPlane(device, mode, fail);
    data.litPlane = lit;
    partDone('litPlane');

    data.queue = await queue(device, fail);
    partDone('queue');

    const furnaces: Record<string, unknown> = {};
    for (const mode of ['per-hit', 'per-hit+E9', 'per-hit+E9 keep 3', 20000] as const) furnaces[modeName(mode)] = await furnace(device, mode, 'furnace', fail);
    furnaces[`strips ${modeName(20000)}`] = await furnace(device, 20000, 'strips', fail);
    data.furnace = furnaces;
    partDone('furnace');

    const lags: Record<string, Record<string, Record<string, number>>> = { sun: {}, point: {} };
    // The quick form leaves out the lags no gate reads: 5k after either light, the budgets after the point light.
    const lagModes = (light: 'sun' | 'point'): readonly Mode[] => (FORM === 'full' ? modes : modes.filter((mode) => typeof mode !== 'number' || (light === 'sun' && mode !== 5000)));
    for (const light of ['sun', 'point'] as const) for (const mode of lagModes(light)) lags[light][modeName(mode)] = await lag(device, mode, light);
    data.lag = lags;
    partDone('lag');
    const perHitSunLag = lags.sun['per-hit'].framesToWithin5Percent;
    // E9 (the change reset alone, per hit) follows a single light's change within E9_LAG_FRAMES (dropping the
    // history; keeping 3 samples, faster than per hit without it), and a light switched off as quickly.
    for (const light of ['sun', 'point'] as const) {
        const resetLag = lags[light]['per-hit+E9'].framesToWithin5Percent;
        if (light === 'sun' && resetLag > E9_LAG_FRAMES) fail(`lag: per hit with E9 follows the sun in ${resetLag} frames, more than ${E9_LAG_FRAMES}`);
        if (resetLag >= lags[light]['per-hit'].framesToWithin5Percent) fail(`lag: per hit with E9 follows the ${light} in ${resetLag} frames, per hit without it in ${lags[light]['per-hit'].framesToWithin5Percent}`);
        const keepLag = lags[light]['per-hit+E9 keep 3'].framesToWithin5Percent;
        if (keepLag >= lags[light]['per-hit'].framesToWithin5Percent) fail(`lag: per hit with E9 keeping 3 follows the ${light} in ${keepLag} frames, per hit without it in ${lags[light]['per-hit'].framesToWithin5Percent}`);
    }
    const offLags: Record<string, Record<string, number>> = {};
    for (const mode of ['per-hit', 'per-hit+E9', 'per-hit+E9 keep 3', 20000] as const) offLags[modeName(mode)] = await lagToZero(device, mode);
    data.lagToZero = offLags;
    partDone('lagToZero');
    // E9 follows a light switched off faster than per hit (Capsaicin's step-down, 16 frames), and so
    // does E8 at 20k: its changed cells start over from their next sample, which, with no light to
    // draw, is a sample of 0 (register D63, P6.2's fix 3; a cell marked dark instead, as before the
    // fix, held its tile's coarser levels and never got there).
    for (const mode of ['per-hit+E9', 'per-hit+E9 keep 3', 20000] as const) {
        const name = modeName(mode);
        if (offLags[name].framesToUnder5Percent >= offLags['per-hit'].framesToUnder5Percent) fail(`lag: ${name} follows the sun switched off in ${offLags[name].framesToUnder5Percent} frames, per hit in ${offLags['per-hit'].framesToUnder5Percent}`);
    }
    const bounceLags: Record<string, Record<string, number>> = {};
    for (const mode of ['per-hit', 'per-hit+E9', 'per-hit+E9 keep 3'] as const) bounceLags[modeName(mode)] = await multibounceLag(device, mode);
    data.multibounceLag = bounceLags;
    partDone('multibounceLag');
    for (const mode of ['per-hit+E9', 'per-hit+E9 keep 3'] as const) {
        if (bounceLags[mode].framesToWithin5Percent >= bounceLags['per-hit'].framesToWithin5Percent) fail(`lag: the second bounce follows the furnace's sun in ${bounceLags[mode].framesToWithin5Percent} frames with ${mode}, ${bounceLags['per-hit'].framesToWithin5Percent} per hit`);
    }
    for (const budget of [20000, 80000]) {
        const budgetedLag = lags.sun[modeName(budget)].framesToWithin5Percent;
        if (budgetedLag > perHitSunLag) fail(`lag: ${modeName(budget)} follows the sun in ${budgetedLag} frames, per hit in ${perHitSunLag}`);
    }
}

// ---- The page ---------------------------------------------------------------------------------------------

const startTime = performance.now();
/**
 * `VITE_RC_CELL_SHADING_ONLY=shared`: section 7 alone (the shared-cell bounce, #54).
 * `VITE_RC_CELL_SHADING_ONLY=lit-plane`: the lit plane (1) alone and the wall-foot diagnosis (#268).
 */
const only = import.meta.env.VITE_RC_CELL_SHADING_ONLY as string | undefined;

/** `VITE_RC_CELL_SHADING_SCREEN=WIDTHxHEIGHT`: the lit plane's screen with `VITE_RC_CELL_SHADING_ONLY=lit-plane` (default 1280x720). */
function litPlaneScreen(value: string | undefined): ScreenSize {
    if (value === undefined || value === '') return FULL_SCREEN;
    const match = /^(\d+)x(\d+)$/.exec(value.trim());
    if (!match) throw new Error(`VITE_RC_CELL_SHADING_SCREEN is WIDTHxHEIGHT, got '${value}'`);
    return { width: Number(match[1]), height: Number(match[2]) };
}
let deviceErrors: string[] = [];
try {
    if (only !== undefined && only !== '' && only !== 'shared' && only !== 'lit-plane') throw new Error(`VITE_RC_CELL_SHADING_ONLY is 'shared' or 'lit-plane', got '${only}'`);
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const failures: string[] = [];
    const fail = (message: string): void => {
        if (failures.length < 24) failures.push(message);
    };
    const modes: Mode[] = ['per-hit', 'per-hit+E9', 'per-hit+E9 keep 3', ...BUDGETS];
    const data: Record<string, unknown> = { form: FORM, fullScreen: FULL_SCREEN, pageScreen: PAGE_SCREEN, litRadiance: LIT_RADIANCE, ceilingIndirect: CEILING_INDIRECT, stripsIndirect: STRIPS_INDIRECT };

    if (only === 'lit-plane') {
        // Issue 268: the lit plane alone, on VITE_RC_CELL_SHADING_SCREEN, and the wall-foot record.
        const screen = litPlaneScreen(import.meta.env.VITE_RC_CELL_SHADING_SCREEN as string | undefined);
        data.only = 'lit-plane';
        data.litPlaneScreen = screen;
        await litPlaneDiagnosis(device, screen, modes, data, fail);
    } else {
        // 7. The shared-cell bounce (#54), first: VITE_RC_CELL_SHADING_ONLY=shared runs it alone.
        const shared: Record<string, unknown> = {};
        const sharedMode: SharedMode = { shared: SHARED_BUDGET };
        shared.coldCache = await sharedColdCache(device, fail);
        shared.miss = await sharedMiss(device, fail);
        shared.bypass = await sharedBypass(device, fail);
        shared.furnace = await furnace(device, sharedMode, 'furnace', fail);
        shared.strips = await furnace(device, sharedMode, 'strips', fail);
        shared.furnaceLevel = await furnace(device, sharedMode, 'furnace level', fail);
        shared.zeroBudget = await sharedZeroBudget(device, fail);
        shared.multibounceLag = await multibounceLag(device, sharedMode);
        data.sharedCell = shared;
        partDone('sharedCell');
        if (only !== 'shared') await sectionsOneToSix(device, modes, data, fail);
    }
    data.seconds = seconds;

    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data,
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
