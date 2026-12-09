/**
 * Split RC's accuracy against path-traced answers, next to DDGI and the
 * radiance cache, scene by scene, view by view and material by material
 * (pmndrs/gi#139, SRC.5d), in the viewer's own code (`ViewerCore` with its
 * `split-rc`, `ddgi` and `rc` techniques, as a user gets them). Two answers:
 * the page's own path tracer on the platform (every view), and Cycles where
 * the view has a reference (`cycles.ts`).
 *
 * **What is compared.** The irradiance E a technique hands three at a
 * pixel's surface: the light the composite multiplies by `albedo / π`. For
 * both techniques and the reference it is the same quantity: the sky seen
 * from the surface, what glowing surfaces send it, and the light the scene's
 * surfaces reflect onto it (the lights' direct light at those surfaces and
 * all its bounces). It is not the lights' direct light at the pixel's own
 * surface, which three draws with its shadow maps and no technique holds, so
 * this page says nothing about direct light. Nor is it the picture: albedo,
 * specular and tone mapping are left out, so dark and bright materials weigh
 * alike.
 *
 * **The reference** (`reference.ts`) is a path tracer over the platform's own
 * tracer and hit shading, on Split RC's platform: the same scene copy,
 * materials, textures, lights and sky the techniques trace. It runs on every
 * view, with or without a Cycles reference. What that leaves out, and so
 * what this page cannot see without Cycles:
 *
 * - a fault the techniques share with the platform: the reference sees the
 *   scene as GI does (cut-outs at the tracer's mip, GI's diffuse-only
 *   materials, the platform's light falloff and sky), so it cannot show a
 *   mistake in that view of the scene (#139's "what to watch");
 * - light past `BOUNCES` rays a path (no Russian roulette): the report gives
 *   the last ray's share (`lastBounceShare`) to show how much the cut leaves;
 * - pixels where three drew a surface GI does not have at that depth (the
 *   match, `SAMPLE_STATUS`): they are counted, not compared;
 * - three's own lighting: the picture's direct light, specular and shadows.
 *
 * **How.** For each scene (`VITE_SPLIT_RC_ACCURACY_SCENES`) and view (its
 * first bookmark, all with `VITE_SPLIT_RC_ACCURACY_VIEWS=all`, or the views a
 * list names: `lit-room,cornell-box/front`, views.ts), 1280 × 720, GI on, no
 * upscaler:
 *
 * 1. Split RC alone on screen with the settings of `VITE_SPLIT_RC_ACCURACY_LINK`
 *    (a viewer link; empty is the viewer's defaults). Once the scene's trees
 *    are built its history is reset and it runs `WARM_FRAMES` frames.
 * 2. Samples on a grid, one pixel every `STRIDE` pixels each way: Split RC's
 *    world position there (from three's depth) and three's world normal
 *    (normal maps included). Each is matched to GI's own surface on the
 *    camera's ray (`reference.ts`).
 * 3. Split RC's E at the matched samples, through its shading module
 *    (`shading-probe.ts`), averaged over `MEASURE_FRAMES` more frames: the
 *    bias, not one frame's noise.
 * 4. The reference: `PATHS` paths of up to `BOUNCES` rays from each matched
 *    sample, about the same normal. With `VITE_SPLIT_RC_ACCURACY_CAPPED_BOUNCES`
 *    (`1,2,3`), the same paths again cut at each of those ray counts: which
 *    one a technique's light matches says how many bounces it holds (a path
 *    of n rays holds the light of at most n − 1 reflections between the
 *    surfaces it sees and the sample).
 * 5. DDGI alone on screen (the viewer's defaults), past its warm-up, then
 *    `WARM_FRAMES` frames, then its E at the same points and normals through
 *    its shading module, averaged over `MEASURE_FRAMES` frames.
 * 6. The radiance cache alone on screen (the viewer's `rc`: the shipped
 *    default, a DDGI volume stacked under it for the later bounces), past
 *    its DDGI's warm-up, then `WARM_FRAMES` frames, then its E the same way.
 * 7. Where the view has a Cycles reference (`cycles.ts`): its GI composite
 *    under each sample, and every technique's E and the path tracer's
 *    turned into the same quantity with Cycles' albedo (`albedo × E / π`),
 *    so the three techniques and the page's path tracer are each judged
 *    against Cycles on the same samples.
 *
 * **Lights as Cycles lights them.** Cycles has no light range window (three
 * fades a point or spot light to 0 at its `distance`). In a scene with a
 * Cycles reference among the picked views, the page sets every point and
 * spot light's `distance` to 0 after loading, before any technique starts,
 * as the radiance-cache and M4 accuracy pages do, so the techniques, the
 * path tracer and Cycles all see the same lights. In the lamp-lit scenes
 * (Cornell's point light, two-room, Bistro's interior) that makes the
 * light brighter far from a lamp than with the manifest's ranges, so the
 * path-tracer numbers there differ from runs without Cycles. The data
 * records which (`lightRanges`).
 *
 * **Numbers** (numbers.ts), per view and technique, over the matched samples:
 * the bias of the mean, sum(T − R) / sum(R); the mean and 95th-percentile
 * error of blocks of 8 × 8 samples (8 × STRIDE pixels on screen; tools/compare's
 * definitions, as every accuracy page takes them); the share of samples that
 * read no light in some frame. Against Cycles the same three numbers on the
 * albedo-weighted quantity, for each technique and for the path tracer
 * (`cycles.techniques`, `cycles.pathTracer`), the Cycles reference's own
 * noise at the samples from two of its seed parts (`cycles.parts`), and a
 * table per material. With Split RC's bounce from the radiance
 * cache (`splitsource=world-cache` or `world-cache-feedback`) or from its
 * own hit grid (`splitsource=hit-grid`), the hits the
 * source knew and the hits it did not, summed over `STATS_FRAMES` frames after
 * the measured ones (`readStats().surfaceLight`). Per material (GI's material at the hit, named
 * by its three name), with `MIN_MATERIAL_SAMPLES` samples or more: the mean
 * luminance of the reference's and each technique's E, and each technique's
 * bias. The reference's own noise is in `reference.halves`: the even passes'
 * estimate against the odd passes' (the full estimate's block noise is about
 * half of that block error).
 *
 * **Recorded, not judged.** What error is acceptable is a decision
 * (DECISIONS.md), not this page's. It fails only when the run is broken: a
 * device error, an error logged, a technique that failed, irradiance that is
 * not finite or is negative (either technique's or the reference's), or a
 * view with no sample to compare.
 *
 * Other settings: `VITE_SPLIT_RC_ACCURACY_WARM_FRAMES` (512),
 * `_MEASURE_FRAMES` (64), `_PATHS` (256), `_BOUNCES` (12), `_STRIDE` (4),
 * `_DDGI=0` to leave DDGI out, `_RC=0` to leave the radiance cache out,
 * `_CYCLES=0` to leave Cycles out (and keep the manifest's light ranges),
 * `_GAPS=keep` to compare the samples in a gap narrower than Split RC's ray
 * lift as well (`SAMPLE_STATUS.inGap`: left out by default, since the
 * reference sees into the gap and Split RC's rays start beyond it),
 * `_LIGHT_SCALE` (1) a factor on every light and glowing material
 * (`LIGHT_SCALE`; any factor but 1 leaves Cycles out, whose renders are of
 * the unscaled scene). For hand use under the bench lock.
 */

import { reportGpuTest, summarizeAdapterInfo } from '../../client.ts';
import type { GIPlatform } from '../../../../packages/core/src/platform/contract/platform.ts';
import type { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { GI_SCREEN_NORMAL_OUTPUT } from '../../../../packages/three/src/screen-inputs.ts';
import { threeGpuTexture } from '../../../../packages/three/src/three-gpu-texture.ts';
import { ViewerCore, type ViewLayout } from '../../../../apps/viewer/src/core/viewer-core.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { readSplitRcSettings, solverBounceSource } from '../../../../apps/viewer/src/techniques/split-rc-settings.ts';
import { SplitRcViewerTechnique } from '../../../../apps/viewer/src/techniques/split-rc-technique.ts';
import { RadianceCacheViewerTechnique } from '../../../../apps/viewer/src/techniques/radiance-cache-technique.ts';
import type { ShadingModule } from '../../../../packages/core/src/platform/contract/shading-module.ts';
import { HIT_GRID_CELL_WORD, HIT_GRID_HEADER_WORDS, hitGridCellWords } from '../../../../packages/radiance-cascades/src/hit-grid-rule.ts';
import type { CameraBookmark, SceneManifest } from '../../../../scenes/src/manifest.ts';
import type { AccuracyNumbers } from '../radiance-cache-accuracy/accuracy.ts';
import { cyclesAtSamples, sceneHasCyclesReference, type CyclesSamples } from './cycles.ts';
import {
    againstReference,
    badValues,
    blockPixels,
    distanceRings,
    luminance,
    materialRows,
    matchShares,
    normalAxisGroups,
    NORMAL_AXIS_NAMES,
    SAMPLE_STATUS,
    samplePixel,
    weightByAlbedo,
    type MaterialRow,
    type SampleGrid,
} from './numbers.ts';
import { SurfaceReference, type GapClearance, type MatchedSamples, type MatchTolerance, type ReferenceIrradiance } from './reference.ts';
import { RAY_ORIGIN_OFFSET } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { ShadingModuleProbe, type ProbeAverages, type ProbePoint } from './shading-probe.ts';
import { parseCappedBounces, parseViewChoice, pickViews, viewChoiceProblems } from './views.ts';

const WIDTH = 1280;
const HEIGHT = 720;
const env = import.meta.env as Record<string, unknown>;
const textFromEnv = (name: string): string | null => (typeof env[name] === 'string' && (env[name] as string).trim() !== '' ? (env[name] as string).trim() : null);
const numberFromEnv = (name: string, fallback: number): number => {
    const text = textFromEnv(name);
    return text === null ? fallback : Number(text);
};

/** The scenes with Cycles references elsewhere (the shared scenes), in the radiance-cache accuracy page's order. */
const DEFAULT_SCENES = ['cornell-box-point', 'cornell-box', 'two-room', 'sponza', 'bistro-interior', 'bistro-exterior'];
const SCENES = (textFromEnv('VITE_SPLIT_RC_ACCURACY_SCENES') ?? DEFAULT_SCENES.join(',')).split(',').map((name) => name.trim()).filter(Boolean);
const VIEWS = textFromEnv('VITE_SPLIT_RC_ACCURACY_VIEWS') ?? 'first';
const VIEW_CHOICE = parseViewChoice(VIEWS);
const SPLIT_RC_SETTINGS = readSplitRcSettings(new URLSearchParams(textFromEnv('VITE_SPLIT_RC_ACCURACY_LINK') ?? ''));
/**
 * Frames each technique runs before it is measured. Split RC is within 10% of its settled light by frame 64
 * on Sponza, 128 on two-room and 16 on Bistro (PROGRESS 2026-11-30); its second bounce still adds a little
 * after that, so 512.
 */
const WARM_FRAMES = numberFromEnv('VITE_SPLIT_RC_ACCURACY_WARM_FRAMES', 512);
/** Frames a technique's E is averaged over: its frame-to-frame noise averages out, its bias stays. */
const MEASURE_FRAMES = numberFromEnv('VITE_SPLIT_RC_ACCURACY_MEASURE_FRAMES', 64);
/** Reference paths per sample. Blocks of 8 × 8 samples then hold 16,384 paths. */
const PATHS = numberFromEnv('VITE_SPLIT_RC_ACCURACY_PATHS', 256);
/**
 * Rays per reference path, the first included. In two-room, the brightest closed room, the eighth ray still
 * added 1.7% of the light (a smoke run): about 3% would be cut off. Twelve leave well under 1%.
 */
const BOUNCES = numberFromEnv('VITE_SPLIT_RC_ACCURACY_BOUNCES', 12);
/** Shorter references traced besides the full one, as ray counts (views.ts, `parseCappedBounces`); none by default. */
const CAPPED_BOUNCES = parseCappedBounces(textFromEnv('VITE_SPLIT_RC_ACCURACY_CAPPED_BOUNCES'), BOUNCES);
/** Frames whose counts of the hits the radiance cache knew are summed, with Split RC's bounce from it: one frame's are a few thousand rays. */
const STATS_FRAMES = 8;
/** Pixels between samples, each way: 4 gives 320 × 180 = 57,600 samples. */
const STRIDE = numberFromEnv('VITE_SPLIT_RC_ACCURACY_STRIDE', 4);
const WITH_DDGI = textFromEnv('VITE_SPLIT_RC_ACCURACY_DDGI') !== '0';
/**
 * A world point (`x,y,z`) to group the samples around by distance, in rings of
 * `VITE_SPLIT_RC_ACCURACY_RING_WIDTH` metres (1): how the light falls off away
 * from a doorway, say. None by default.
 */
const RINGS_FROM = parsePoint(textFromEnv('VITE_SPLIT_RC_ACCURACY_RINGS_FROM'));
const RING_WIDTH = numberFromEnv('VITE_SPLIT_RC_ACCURACY_RING_WIDTH', 1);
/** Rings kept apart within one normal axis's samples; farther ones share the last. */
const RINGS_PER_AXIS = 64;
/** With a reference capped at one ray: how many of its brightest samples to list (where a surface sees an emitter directly). */
const BRIGHTEST_SAMPLES = numberFromEnv('VITE_SPLIT_RC_ACCURACY_BRIGHTEST', 0);

function parsePoint(text: string | null): [number, number, number] | null {
    if (text === null) return null;
    const values = text.split(',').map((entry) => Number(entry.trim()));
    if (values.length !== 3 || !values.every(Number.isFinite)) throw new Error(`VITE_SPLIT_RC_ACCURACY_RINGS_FROM: '${text}' is not a point x,y,z`);
    return [values[0], values[1], values[2]];
}

/**
 * A factor on every light's intensity and every glowing material's
 * (`VITE_SPLIT_RC_ACCURACY_LIGHT_SCALE`, 1 by default), for light far
 * brighter or dimmer than the scenes' own: how Split RC's 16-bit light
 * storage (`splitlight=float16`, pmndrs/gi#148) does at its clamp (65,504)
 * and below its precision floor (about 6e-5). The sky is left as it is. The
 * reference traces the same scaled scene, so the comparison holds at any
 * factor.
 */
const LIGHT_SCALE = numberFromEnv('VITE_SPLIT_RC_ACCURACY_LIGHT_SCALE', 1);
const WITH_RADIANCE_CACHE = textFromEnv('VITE_SPLIT_RC_ACCURACY_RC') !== '0';
/**
 * Compare with Cycles where a view has a reference (and light the scene as
 * Cycles does); `0` leaves it out, and so does a light scale other than 1:
 * the Cycles renders are of the unscaled scene.
 */
const WITH_CYCLES = textFromEnv('VITE_SPLIT_RC_ACCURACY_CYCLES') !== '0' && LIGHT_SCALE === 1;
/** A material needs this many compared samples for a row of its own: below it the row is mostly the reference's noise. */
const MIN_MATERIAL_SAMPLES = 100;
/** Material rows written to the log per view (the data has all of them). */
const LOGGED_MATERIALS = 12;
/**
 * GI's first surface counts as three's within 0.5% of the distance plus 1 cm: well above the depth
 * buffer's error at these distances, well below the gap between a leaf and the wall behind it.
 */
const MATCH_TOLERANCE: MatchTolerance = { relative: 0.005, absolute: 0.01 };
/**
 * Samples in a gap narrower than Split RC's ray lift are left out (`SAMPLE_STATUS.inGap`, `reference.ts`);
 * `VITE_SPLIT_RC_ACCURACY_GAPS=keep` compares them as well, as the page did before.
 */
const KEEP_GAPS = textFromEnv('VITE_SPLIT_RC_ACCURACY_GAPS') === 'keep';
const GAP_CLEARANCE: GapClearance = {
    firstLevelLift: KEEP_GAPS ? 0 : SPLIT_RC_SETTINGS.spacing * RAY_ORIGIN_OFFSET,
    levelDistance: SPLIT_RC_SETTINGS.levelDistance,
    levels: SPLIT_RC_SETTINGS.levels,
};
/** How long the techniques on screen get to start. */
const START_TIMEOUT_MS = 600000;
/** How long Split RC gets, once started, to find the platform's mesh trees built. */
const TREES_TIMEOUT_MS = 120000;
/** Frames between waits for the GPU while measuring, so the probe dispatches don't pile up. */
const FRAMES_PER_WAIT = 8;
const TECHNIQUE_SPLIT_RC = 'split-rc';
const TECHNIQUE_DDGI = 'ddgi';
const TECHNIQUE_RADIANCE_CACHE = 'rc';
/** The page's own path tracer, as a column of the Cycles comparison. */
const PATH_TRACER = 'path tracer';

const startTime = performance.now();
const logLines: string[] = [];
const log = (message: string): void => {
    logLines.push(message);
};
const consoleErrors: string[] = [];
const originalError = console.error.bind(console);
console.error = (...args: unknown[]) => {
    consoleErrors.push(args.map(String).join(' '));
    originalError(...args);
};

const significant = (value: number, digits = 4): number => (Number.isFinite(value) ? Number(value.toPrecision(digits)) : value);
const round = (value: number, digits = 4): number => (Number.isFinite(value) ? Number(value.toFixed(digits)) : value);
const percent = (value: number): string => `${value >= 0 ? '+' : ''}${(value * 100).toFixed(1)}%`;

async function drawFrames(core: ViewerCore, frames: number): Promise<void> {
    for (let frame = 0; frame < frames; frame++) await core.renderThroughLoop();
    await core.device.queue.onSubmittedWorkDone();
}

/** Sets the layout and draws frames until every technique on screen has started. */
async function showReady(core: ViewerCore, layout: Partial<ViewLayout>): Promise<void> {
    core.setLayout(layout);
    const started = performance.now();
    while (core.preparing) {
        if (performance.now() - started > START_TIMEOUT_MS) throw new Error(`${core.loaded?.manifest.id}: the techniques on screen did not start in ${START_TIMEOUT_MS / 1000} s`);
        await core.pumpPrepare(50);
        await core.renderThroughLoop();
    }
}

function placeCamera(core: ViewerCore, bookmark: CameraBookmark): void {
    core.camera.position.set(...bookmark.position);
    core.camera.fov = bookmark.fovYDeg;
    core.camera.lookAt(...bookmark.target);
    core.camera.updateProjectionMatrix();
    core.camera.updateMatrixWorld(true);
}

/**
 * The platform implementation behind a viewer technique's `GIPlatform`: the reference's kernels need its
 * kernel builder, hit shading and scene copy, which the public interface does not list (the viewer's
 * albedo-at-hits view checks for them the same way).
 */
function platformImplementation(platform: GIPlatform | null, what: string): GIPlatformImpl {
    const candidate = platform as Partial<GIPlatformImpl> | null;
    if (!candidate || typeof candidate.kernels?.computeKernel !== 'function' || !candidate.shade?.module || !candidate.sceneCopy) {
        throw new Error(`${what}: the platform is not the platform implementation, so the reference cannot run on it`);
    }
    return candidate as GIPlatformImpl;
}

/** Where a renderer would ask for E at each matched sample; `order` lists the samples the points stand for. */
function probePoints(
    matched: MatchedSamples,
    grid: SampleGrid,
    screen: { readonly width: number; readonly height: number },
    camera: readonly [number, number, number],
): { points: ProbePoint[]; order: number[] } {
    const points: ProbePoint[] = [];
    const order: number[] = [];
    for (let sample = 0; sample < matched.status.length; sample++) {
        if (matched.status[sample] !== SAMPLE_STATUS.matched) continue;
        const position: [number, number, number] = [matched.positions[sample * 3], matched.positions[sample * 3 + 1], matched.positions[sample * 3 + 2]];
        const toSurface = [position[0] - camera[0], position[1] - camera[1], position[2] - camera[2]];
        const length = Math.hypot(toSurface[0], toSurface[1], toSurface[2]);
        // The sample's pixel centre, as `reference.ts` picks it: the middle pixel of its cell.
        const pixel = samplePixel(grid, sample);
        points.push({
            position,
            normal: [matched.normals[sample * 3], matched.normals[sample * 3 + 1], matched.normals[sample * 3 + 2]],
            viewDirection: [toSurface[0] / length, toSurface[1] / length, toSurface[2] / length],
            screenUV: [(pixel.x + 0.5) / screen.width, (pixel.y + 0.5) / screen.height],
        });
        order.push(sample);
    }
    return { points, order };
}

/** A probe's per-point averages spread back over the whole sample grid (unmatched samples stay 0). */
function onGrid(averages: ProbeAverages, order: readonly number[], sampleCount: number): { rgb: Float32Array; darkSamples: number; lowCoverageSamples: number } {
    const rgb = new Float32Array(sampleCount * 3);
    let darkSamples = 0;
    let lowCoverageSamples = 0;
    order.forEach((sample, point) => {
        for (let channel = 0; channel < 3; channel++) rgb[sample * 3 + channel] = averages.irradiance[point * 3 + channel];
        if (averages.darkFrames[point] > 0) darkSamples++;
        // Coverage below 1 is where a renderer fades GI into its own environment light (a volume's edge).
        if (averages.coverage[point] < 0.99) lowCoverageSamples++;
    });
    return { rgb, darkSamples, lowCoverageSamples };
}

/** Mean luminance of interleaved RGB over the samples `mask` marks. */
function meanLuminance(rgb: Float32Array, mask: Uint8Array): number {
    let sum = 0;
    let count = 0;
    for (let sample = 0; sample < mask.length; sample++) {
        if (!mask[sample]) continue;
        sum += luminance(rgb[sample * 3], rgb[sample * 3 + 1], rgb[sample * 3 + 2]);
        count++;
    }
    return count > 0 ? sum / count : 0;
}

/** Sum of every channel over the samples `mask` marks. */
function maskedSum(rgb: Float32Array, mask: Uint8Array): number {
    let sum = 0;
    for (let sample = 0; sample < mask.length; sample++) if (mask[sample]) sum += rgb[sample * 3] + rgb[sample * 3 + 1] + rgb[sample * 3 + 2];
    return sum;
}

const roundedRow = (row: MaterialRow): Record<string, unknown> => ({
    slot: row.slot,
    name: row.name,
    samples: row.samples,
    share: round(row.share),
    albedo: significant(row.albedo, 3),
    reference: significant(row.reference),
    techniques: Object.fromEntries(Object.entries(row.techniques).map(([name, numbers]) => [name, { mean: significant(numbers.mean), bias: round(numbers.bias) }])),
});

const roundedNumbers = (numbers: AccuracyNumbers): Record<string, number> => ({
    bias: round(numbers.bias),
    meanError8: round(numbers.meanError8),
    p95Error8: round(numbers.p95Error8),
    samples: numbers.pixels,
});

/** The hits Split RC's bounce source knew and missed over `STATS_FRAMES` frames, with its bounce from the radiance cache. */
interface SurfaceLightCounts {
    readonly answered: number;
    readonly missed: number;
    readonly frames: number;
}

/**
 * Sums `readStats().surfaceLight` over `STATS_FRAMES` frames drawn now, or
 * null when Split RC's bounce does not come from another technique. Each read
 * follows its frame's submit, as `readStats` asks.
 */
async function surfaceLightCounts(core: ViewerCore, splitRc: NonNullable<SplitRcViewerTechnique['splitRc']>): Promise<SurfaceLightCounts | null> {
    // The two sources that count what they knew: the radiance cache's grid and Split RC's own.
    if (splitRc.bounceSource !== 'world-cache' && splitRc.bounceSource !== 'hit-grid') return null;
    let answered = 0;
    let missed = 0;
    for (let frame = 0; frame < STATS_FRAMES; frame++) {
        await drawFrames(core, 1);
        const counts = (await splitRc.readStats()).surfaceLight;
        if (!counts) return null;
        answered += counts.answered;
        missed += counts.missed;
    }
    return { answered, missed, frames: STATS_FRAMES };
}

/**
 * With Split RC's bounce from its own hit grid: what its cells hold after the measured frames, read
 * back whole once. Of the cells holding a key: how many, the share whose running mean still holds
 * fewer samples than its cap (a plain mean of every sample since the cell was made, its early
 * samples included), and quantiles of the samples held and of the frames since a cell's last
 * sample. For telling apart why one cell size reads darker than another.
 */
interface HitGridCells {
    readonly live: number;
    readonly cap: number;
    readonly belowCapShare: number;
    readonly heldSamples: { readonly p10: number; readonly p50: number; readonly p90: number };
    readonly framesSinceSample: { readonly p50: number; readonly p90: number };
}

async function hitGridCells(device: GPUDevice, splitRc: NonNullable<SplitRcViewerTechnique['splitRc']>): Promise<HitGridCells | null> {
    const solver = splitRc.solver;
    const grid = solver?.hitGrid;
    if (!solver || !grid) return null;
    const readback = device.createBuffer({ label: 'viewer-split-rc-accuracy hit grid readback', size: grid.cells.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(grid.cells, 0, readback, 0, grid.cells.size);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(readback.getMappedRange());
        const floats = new Float32Array(words.buffer);
        const held: number[] = [];
        const ages: number[] = [];
        for (let cell = 0; cell < grid.settings.cells; cell++) {
            const base = HIT_GRID_HEADER_WORDS + cell * hitGridCellWords(grid.settings);
            if (words[base + HIT_GRID_CELL_WORD.checksum] === 0) continue;
            held.push(floats[base + HIT_GRID_CELL_WORD.heldSamples]);
            ages.push(solver.frame - words[base + HIT_GRID_CELL_WORD.lastSampled]);
        }
        const quantile = (values: number[], share: number) => (values.length > 0 ? [...values].sort((a, b) => a - b)[Math.min(values.length - 1, Math.floor(share * values.length))] : 0);
        const cap = grid.settings.maxSamples;
        return {
            live: held.length,
            cap,
            belowCapShare: round(held.filter((value) => value < cap).length / Math.max(1, held.length)),
            heldSamples: { p10: quantile(held, 0.1), p50: quantile(held, 0.5), p90: quantile(held, 0.9) },
            framesSinceSample: { p50: quantile(ages, 0.5), p90: quantile(ages, 0.9) },
        };
    } finally {
        readback.destroy();
    }
}

interface TechniqueResult {
    readonly numbers: AccuracyNumbers;
    readonly meanIrradiance: number;
    /** Of the compared samples: read no light in at least one measured frame. */
    readonly darkShare: number;
    /** Of the compared samples: coverage under 0.99 (a renderer fades GI there). */
    readonly lowCoverageShare: number;
    readonly frames: number;
    readonly settings: Readonly<Record<string, unknown>>;
    /** Split RC with its bounce from the radiance cache: the hits the cache knew and missed. */
    readonly surfaceLight: SurfaceLightCounts | null;
}

/** Draws `MEASURE_FRAMES` frames of what is on screen, reading E at the points through the technique's shading module after each; the average. */
async function measureTechnique(core: ViewerCore, shading: ShadingModule, points: readonly ProbePoint[], label: string): Promise<ProbeAverages> {
    const probe = await ShadingModuleProbe.create(core.device, shading, points, `viewer-split-rc-accuracy ${label}`);
    try {
        for (let frame = 0; frame < MEASURE_FRAMES; frame++) {
            await core.renderThroughLoop();
            probe.add();
            if (frame % FRAMES_PER_WAIT === FRAMES_PER_WAIT - 1) await core.device.queue.onSubmittedWorkDone();
        }
        await core.device.queue.onSubmittedWorkDone();
        return await probe.read();
    } finally {
        probe.dispose();
    }
}

/** Split RC on screen for one view: warmed from an empty history; returns the technique and its platform. */
async function runSplitRc(core: ViewerCore, label: string): Promise<{ viewer: SplitRcViewerTechnique; platform: GIPlatformImpl }> {
    await showReady(core, { left: TECHNIQUE_SPLIT_RC, right: null, giMode: 'on' });
    const viewer = core.getTechnique(TECHNIQUE_SPLIT_RC);
    if (!(viewer instanceof SplitRcViewerTechnique)) throw new Error('the split-rc technique is not Split RC');
    const splitRc = viewer.splitRc;
    if (viewer.failed || !splitRc) throw new Error(`${label}: Split RC failed: ${viewer.failed ?? 'no core technique'}`);
    // It traces nothing while the platform still builds the scene's first mesh trees (`waitingForTrees`).
    const waitStarted = performance.now();
    while (splitRc.waitingForTrees) {
        if (performance.now() - waitStarted > TREES_TIMEOUT_MS) throw new Error(`${label}: Split RC still waited for the scene's mesh trees after ${TREES_TIMEOUT_MS / 1000} s`);
        await drawFrames(core, 1);
    }
    // Every view from an empty history, so no view starts from another view's light.
    splitRc.resetHistory();
    await drawFrames(core, WARM_FRAMES);
    return { viewer, platform: platformImplementation(viewer.giPlatform, `${label}, Split RC`) };
}

/** DDGI on screen for one view, past its warm-up and `WARM_FRAMES` more; returns its platform. */
async function runDdgi(core: ViewerCore, label: string): Promise<{ platform: GIPlatform; settings: Readonly<Record<string, unknown>> }> {
    await showReady(core, { left: TECHNIQUE_DDGI, right: null, giMode: 'on' });
    const ddgi = core.ddgi;
    if (!ddgi) throw new Error(`${label}: DDGI was not made`);
    const started = performance.now();
    while (!ddgi.running) {
        if (ddgi.failed) throw new Error(`${label}: DDGI failed: ${ddgi.failed}`);
        if (performance.now() - started > START_TIMEOUT_MS) throw new Error(`${label}: DDGI did not finish its warm-up in ${START_TIMEOUT_MS / 1000} s`);
        await core.pumpPrepare(40);
        await core.renderThroughLoop();
    }
    if (ddgi.failed) throw new Error(`${label}: DDGI failed: ${ddgi.failed}`);
    await drawFrames(core, WARM_FRAMES);
    const platform = ddgi.giPlatform;
    if (!platform) throw new Error(`${label}: DDGI runs but has no platform`);
    return { platform, settings: ddgi.describeSettings() };
}

/**
 * Multiplies every light's intensity and every material's emissive
 * intensity in the loaded scene by `factor`, each material once; the GI
 * platform's copy of the scene follows three's lights and materials. Says
 * how many of each it changed.
 */
function scaleSceneLight(core: ViewerCore, factor: number): { lights: number; glowingMaterials: number } {
    const scene = core.loaded?.scene;
    if (!scene) throw new Error('no scene to scale the light of');
    let lights = 0;
    const materials = new Set<object>();
    scene.traverse((object) => {
        const light = object as { isLight?: boolean; intensity?: number };
        if (light.isLight && typeof light.intensity === 'number') {
            light.intensity *= factor;
            lights++;
        }
        const mesh = object as { isMesh?: boolean; material?: unknown };
        if (!mesh.isMesh) return;
        for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
            const glowing = material as { emissiveIntensity?: number; needsUpdate?: boolean } | undefined;
            if (!glowing || typeof glowing.emissiveIntensity !== 'number' || materials.has(glowing)) continue;
            materials.add(glowing);
            glowing.emissiveIntensity *= factor;
            glowing.needsUpdate = true;
        }
    });
    return { lights, glowingMaterials: materials.size };
}

/**
 * The radiance cache on screen for one view (the viewer's `rc`, with its
 * stacked DDGI), past that DDGI's warm-up and `WARM_FRAMES` more; returns its
 * shading module (the platform's, as three binds it: `platform.shading` is
 * the output technique's) and settings.
 */
async function runRadianceCache(core: ViewerCore, label: string): Promise<{ shading: ShadingModule; settings: Readonly<Record<string, unknown>> }> {
    // `showReady` waits through the stacked DDGI's warm-up too (the technique is not ready before it ends).
    await showReady(core, { left: TECHNIQUE_RADIANCE_CACHE, right: null, giMode: 'on' });
    const viewer = core.getTechnique(TECHNIQUE_RADIANCE_CACHE);
    if (!(viewer instanceof RadianceCacheViewerTechnique)) throw new Error('the rc technique is not the radiance cache');
    if (viewer.failed) throw new Error(`${label}: the radiance cache failed: ${viewer.failed}`);
    const technique = viewer.radianceCache;
    if (!technique) throw new Error(`${label}: the radiance cache runs but has no core technique`);
    await drawFrames(core, WARM_FRAMES);
    return { shading: technique.shading, settings: { ...viewer.describeSettings(), ddgiStacked: viewer.stackedDdgi !== null } };
}

/** One view against its Cycles reference, as the report's data holds it (`cycles` of a result). */
interface CyclesComparison {
    readonly reference: {
        readonly prefix: string;
        readonly samples: number;
        readonly size: string;
        readonly device: string;
        readonly commit: string | null;
        /** False when the scene's manifest changed after the render. */
        readonly sameManifest: boolean | null;
        readonly albedoFrom: CyclesSamples['albedoFrom'];
        /** Mean luminance of the GI composite over the compared samples (radiance). */
        readonly meanRadiance: number;
    };
    /** The first two seed parts against each other at the samples (the reference's own noise; its block noise is about half of meanError8), or null. */
    readonly parts: Record<string, number> | null;
    /** Each technique's and the path tracer's `albedo × E / π` (Cycles' albedo) against the GI composite. */
    readonly techniques: Record<string, Record<string, number>>;
    readonly materials: readonly Record<string, unknown>[];
}

/**
 * Every technique's E and the path tracer's (`images`, per sample) against a
 * Cycles reference: each turned into `albedo × E / π` with the reference's
 * albedo and compared with its GI composite over the compared samples, the
 * view as a whole and per material.
 */
function againstCycles(
    cycles: CyclesSamples,
    grid: SampleGrid,
    mask: Uint8Array,
    images: Readonly<Record<string, Float32Array>>,
    slots: Uint32Array,
    name: (slot: number) => string | undefined,
): CyclesComparison {
    const weighted = Object.fromEntries(Object.entries(images).map(([image, irradiance]) => [image, weightByAlbedo(cycles.albedo, irradiance)]));
    const shot = cycles.view.shot;
    const materials = materialRows({ slots, mask, albedo: cycles.albedo, reference: cycles.gi, techniques: weighted, name }, MIN_MATERIAL_SAMPLES);
    return {
        reference: {
            prefix: cycles.view.prefix,
            samples: shot.render.samplesPerPixel,
            size: `${shot.camera.width} × ${shot.camera.height}`,
            device: shot.render.device,
            commit: shot.render.git?.commit ?? null,
            sameManifest: cycles.view.sameManifest,
            albedoFrom: cycles.albedoFrom,
            meanRadiance: significant(meanLuminance(cycles.gi, mask)),
        },
        parts: cycles.parts ? roundedNumbers(againstReference(grid, cycles.parts[0], cycles.parts[1], mask)) : null,
        techniques: Object.fromEntries(Object.entries(weighted).map(([image, radiance]) => [image, roundedNumbers(againstReference(grid, cycles.gi, radiance, mask))])),
        materials: materials.map((row) => ({
            slot: row.slot,
            name: row.name,
            samples: row.samples,
            albedo: significant(row.albedo, 3),
            reference: significant(row.reference),
            techniques: Object.fromEntries(Object.entries(row.techniques).map(([image, numbers]) => [image, { mean: significant(numbers.mean), bias: round(numbers.bias) }])),
        })),
    };
}

/** The Cycles comparison's lines in the page's log. */
function logCycles(comparison: CyclesComparison | { readonly skipped: string }): void {
    if ('skipped' in comparison) {
        log(`  Cycles: ${comparison.skipped}`);
        return;
    }
    const reference = comparison.reference;
    const parts = comparison.parts ? `, its two parts' block error ${(comparison.parts.meanError8 * 100).toFixed(1)}%` : '';
    const columns = Object.entries(comparison.techniques)
        .map(([name, numbers]) => `${name} bias ${percent(numbers.bias)}, block mean ${(numbers.meanError8 * 100).toFixed(1)}% p95 ${(numbers.p95Error8 * 100).toFixed(0)}%`)
        .join('; ');
    log(
        `  against Cycles (${reference.prefix}, ${reference.samples} samples, ${reference.size}, albedo from ${reference.albedoFrom}${reference.sameManifest === false ? ', MANIFEST CHANGED SINCE' : ''}; ` +
            `albedo × E / π ${reference.meanRadiance}${parts}): ${columns}`,
    );
    for (const row of comparison.materials.slice(0, LOGGED_MATERIALS)) {
        const techniques = row.techniques as Record<string, { bias: number }>;
        log(`    ${String(row.name)}: ${String(row.samples)} samples; ${Object.entries(techniques).map(([name, numbers]) => `${name} ${percent(numbers.bias)}`).join(', ')}`);
    }
}

/**
 * Cycles lights point and spot lights with no range window; three fades them
 * to 0 at `distance`. Set before any technique starts, so every platform
 * copies the lights unranged (the radiance-cache and M4 accuracy pages do the
 * same, M1's `ignoreLightRange`). Returns how many lights it changed.
 */
function lightAsCycles(core: ViewerCore): number {
    let changed = 0;
    core.loaded?.scene.traverse((object) => {
        const light = object as typeof object & { isPointLight?: boolean; isSpotLight?: boolean; distance?: number };
        if ((light.isPointLight || light.isSpotLight) && light.distance !== 0) {
            light.distance = 0;
            changed++;
        }
    });
    return changed;
}

const failures: string[] = [];
const data: Record<string, unknown> = {
    width: WIDTH,
    height: HEIGHT,
    scenes: SCENES,
    views: VIEWS,
    splitRcSettings: SPLIT_RC_SETTINGS,
    warmFrames: WARM_FRAMES,
    measureFrames: MEASURE_FRAMES,
    reference: { paths: PATHS, bounces: BOUNCES, cappedBounces: CAPPED_BOUNCES, backFaces: 'shaded', textureMip: 0, matchTolerance: MATCH_TOLERANCE, gapClearance: GAP_CLEARANCE },
    stride: STRIDE,
    withDdgi: WITH_DDGI,
    withRadianceCache: WITH_RADIANCE_CACHE,
    withCycles: WITH_CYCLES,
};
/** Per scene: whether the lights kept the manifest's ranges or were unranged as Cycles lights them. */
const lightRanges: Record<string, string> = {};
data.lightRanges = lightRanges;
let core: ViewerCore | null = null;
try {
    for (const [name, value] of Object.entries({ WARM_FRAMES, MEASURE_FRAMES, PATHS, BOUNCES, STRIDE })) {
        if (!Number.isInteger(value) || value < 1) throw new Error(`VITE_SPLIT_RC_ACCURACY_${name}: '${value}' is not a whole number of 1 or more`);
    }
    const manifests = loadAllManifests();
    const sceneManifests: SceneManifest[] = SCENES.map((id) => {
        const manifest = manifests.find((candidate) => candidate.id === id);
        if (!manifest) throw new Error(`VITE_SPLIT_RC_ACCURACY_SCENES: no manifest '${id}'`);
        return manifest;
    });
    const viewProblems = viewChoiceProblems(
        VIEW_CHOICE,
        sceneManifests.map((manifest) => ({ id: manifest.id, bookmarks: manifest.cameras })),
    );
    if (viewProblems.length > 0) throw new Error(`VITE_SPLIT_RC_ACCURACY_VIEWS: ${viewProblems.join('; ')}`);

    const canvas = document.createElement('canvas');
    canvas.width = WIDTH;
    canvas.height = HEIGHT;
    canvas.style.display = 'block';
    canvas.style.width = `min(100vw, calc(100vh * ${WIDTH} / ${HEIGHT}))`;
    canvas.style.aspectRatio = `${WIDTH} / ${HEIGHT}`;
    document.body.style.margin = '0';
    document.body.style.overflow = 'hidden';
    document.body.append(canvas);
    core = await ViewerCore.create(canvas);
    core.resize(WIDTH, HEIGHT);
    core.configureSplitRc(SPLIT_RC_SETTINGS);

    const results: Record<string, unknown>[] = [];
    data.results = results;
    for (const manifest of sceneManifests) {
        core.layout = { left: TECHNIQUE_SPLIT_RC, right: null, giMode: 'on', split: 0.5 };
        await core.loadScene(manifest, () => {});
        if (LIGHT_SCALE !== 1) data.lightsScaled = { ...(data.lightsScaled as Record<string, unknown>), [manifest.id]: scaleSceneLight(core, LIGHT_SCALE) };
        const bookmarks = pickViews(VIEW_CHOICE, manifest.id, manifest.cameras);
        // Before any technique starts (they copy the lights when they do): unranged where Cycles is the answer.
        if (WITH_CYCLES && (await sceneHasCyclesReference(manifest.id, bookmarks))) {
            const changed = lightAsCycles(core);
            lightRanges[manifest.id] = `none, as Cycles (${changed} light${changed === 1 ? '' : 's'} changed)`;
        } else {
            lightRanges[manifest.id] = 'the manifest’s';
        }
        log(`${manifest.id}: point and spot light ranges ${lightRanges[manifest.id]}`);
        let reference: SurfaceReference | null = null;
        try {
            for (const bookmark of bookmarks) {
                const label = `${manifest.id}/${bookmark.name}`;
                const errorsBefore = core.gpuErrors.length;
                placeCamera(core, bookmark);
                const camera: [number, number, number] = [core.camera.position.x, core.camera.position.y, core.camera.position.z];

                // 1. Split RC, warmed.
                const splitRun = await runSplitRc(core, label);
                const splitRc = splitRun.viewer.splitRc;
                const scenePass = splitRun.viewer.giNodes?.scenePass;
                const positions = splitRc?.worldPositions;
                const normals = scenePass ? threeGpuTexture(core.renderer, scenePass.getTexture(GI_SCREEN_NORMAL_OUTPUT)) : null;
                if (!positions || !normals) throw new Error(`${label}: no world positions or normals from Split RC's frame`);
                if (positions.width !== normals.width || positions.height !== normals.height) throw new Error(`${label}: the positions are ${positions.width} × ${positions.height}, the normals ${normals.width} × ${normals.height}`);

                // 2. The samples, matched to GI's surfaces.
                const grid: SampleGrid = { columns: Math.floor(positions.width / STRIDE), rows: Math.floor(positions.height / STRIDE), stride: STRIDE };
                const sampleCount = grid.columns * grid.rows;
                reference ??= await SurfaceReference.create(splitRun.platform);
                const matched = await reference.match(grid, camera, positions, normals, MATCH_TOLERANCE, GAP_CLEARANCE);
                const mask = new Uint8Array(sampleCount);
                let normalAway = 0;
                for (let sample = 0; sample < sampleCount; sample++) {
                    if (matched.status[sample] !== SAMPLE_STATUS.matched) continue;
                    mask[sample] = 1;
                    normalAway += matched.normalAway[sample];
                }
                const shares = matchShares(matched.status);
                const { points, order } = probePoints(matched, grid, positions, camera);
                if (points.length === 0) throw new Error(`${label}: no sample matched GI's surfaces, so nothing can be compared`);

                // 3. Split RC's E at the samples.
                const splitAverages = await measureTechnique(core, splitRun.platform.shading, points, TECHNIQUE_SPLIT_RC);
                if (splitRun.viewer.failed) failures.push(`${label}: Split RC failed: ${splitRun.viewer.failed}`);
                const splitSettings = splitRun.viewer.describeSettings();
                const splitSurfaceLight = splitRc ? await surfaceLightCounts(core, splitRc) : null;
                const splitGridCells = splitRc ? await hitGridCells(core.device, splitRc) : null;
                // Both hash grid choices are the solver's 'world-cache'; the network and the hit grid are its own sources with no cache under them.
                const askedSource = SPLIT_RC_SETTINGS.secondBounce ? solverBounceSource(SPLIT_RC_SETTINGS.bounceSource) : 'cascades';
                if ((askedSource === 'world-cache' || askedSource === 'hit-grid') && !splitSurfaceLight) {
                    failures.push(`${label}: the link asks for the bounce from '${askedSource}', and Split RC runs '${splitRc?.bounceSource}'`);
                }
                if (askedSource === 'network' && splitRc?.bounceSource !== 'network') {
                    failures.push(`${label}: the link asks for the bounce from the network, and Split RC runs '${splitRc?.bounceSource}'`);
                }
                // The training rays from hits (`splithits`), traced only with the network and the hit grid.
                const askedHitSamples = askedSource === 'network' || askedSource === 'hit-grid' ? SPLIT_RC_SETTINGS.hitSamples : 0;
                if (splitRc?.solver && splitRc.solver.rays.hitSamples !== askedHitSamples) {
                    failures.push(`${label}: the link asks for ${askedHitSamples} training rays from hits a frame, and Split RC traces ${splitRc.solver.rays.hitSamples}`);
                }

                // 4. The reference.
                const traceStarted = performance.now();
                const referenceIrradiance: ReferenceIrradiance = await reference.trace({ paths: PATHS, bounces: BOUNCES, seed: results.length + 1 });
                const traceSeconds = (performance.now() - traceStarted) / 1000;
                // The same paths cut shorter, traced now while Split RC's platform (the reference's) is on screen.
                const cappedReferences: { bounces: number; irradiance: ReferenceIrradiance }[] = [];
                for (const bounces of CAPPED_BOUNCES) {
                    cappedReferences.push({ bounces, irradiance: await reference.trace({ paths: PATHS, bounces, seed: results.length + 1 }) });
                }

                // 5. DDGI's E at the same samples.
                const techniques: Record<string, TechniqueResult> = {};
                const techniqueImages: Record<string, Float32Array> = {};
                const addTechnique = (name: string, averages: ProbeAverages, settings: Readonly<Record<string, unknown>>, surfaceLight: SurfaceLightCounts | null): void => {
                    const spread = onGrid(averages, order, sampleCount);
                    const bad = badValues(spread.rgb);
                    if (bad.nonFinite > 0 || bad.negative > 0) failures.push(`${label}: ${name}'s irradiance had ${bad.nonFinite} values not finite and ${bad.negative} negative`);
                    techniqueImages[name] = spread.rgb;
                    techniques[name] = {
                        numbers: againstReference(grid, referenceIrradiance.total, spread.rgb, mask),
                        meanIrradiance: meanLuminance(spread.rgb, mask),
                        darkShare: spread.darkSamples / points.length,
                        lowCoverageShare: spread.lowCoverageSamples / points.length,
                        frames: averages.frames,
                        settings,
                        surfaceLight,
                    };
                };
                addTechnique(TECHNIQUE_SPLIT_RC, splitAverages, splitSettings, splitSurfaceLight);
                if (WITH_DDGI) {
                    const ddgiRun = await runDdgi(core, label);
                    const ddgiAverages = await measureTechnique(core, ddgiRun.platform.shading, points, TECHNIQUE_DDGI);
                    if (core.ddgi?.failed) failures.push(`${label}: DDGI failed: ${core.ddgi.failed}`);
                    addTechnique(TECHNIQUE_DDGI, ddgiAverages, ddgiRun.settings, null);
                }

                // 6. The radiance cache's E at the same samples.
                if (WITH_RADIANCE_CACHE) {
                    const cacheRun = await runRadianceCache(core, label);
                    const cacheAverages = await measureTechnique(core, cacheRun.shading, points, TECHNIQUE_RADIANCE_CACHE);
                    const cacheViewer = core.getTechnique(TECHNIQUE_RADIANCE_CACHE);
                    if (cacheViewer instanceof RadianceCacheViewerTechnique && cacheViewer.failed) failures.push(`${label}: the radiance cache failed: ${cacheViewer.failed}`);
                    addTechnique(TECHNIQUE_RADIANCE_CACHE, cacheAverages, cacheRun.settings, null);
                }

                // 7. Cycles, where the view has a reference: every technique and the path tracer against it.
                const cycles = WITH_CYCLES ? await cyclesAtSamples(manifest.id, bookmark, grid, positions, matched.albedo) : { reason: 'left out (VITE_SPLIT_RC_ACCURACY_CYCLES=0)' };
                const cyclesResult = 'gi' in cycles ? againstCycles(cycles, grid, mask, { ...techniqueImages, [PATH_TRACER]: referenceIrradiance.total }, matched.slots, (slot) => splitRun.platform.sceneCopy.materialLabelAt(slot)) : { skipped: cycles.reason };

                // The reference's own soundness and noise.
                const referenceBad = badValues(referenceIrradiance.total);
                if (referenceBad.nonFinite > 0 || referenceBad.negative > 0) failures.push(`${label}: the reference had ${referenceBad.nonFinite} values not finite and ${referenceBad.negative} negative`);
                const referenceTotal = maskedSum(referenceIrradiance.total, mask);
                const halves = againstReference(grid, referenceIrradiance.evenHalf, referenceIrradiance.oddHalf, mask);
                const names = (slot: number): string | undefined => splitRun.platform.sceneCopy.materialLabelAt(slot);
                const materials: MaterialRow[] = materialRows({ slots: matched.slots, mask, albedo: matched.albedo, reference: referenceIrradiance.total, techniques: techniqueImages, name: names }, MIN_MATERIAL_SAMPLES);
                // Breakdowns for finding where a technique's light goes missing: the compared samples grouped
                // by material, by the axis their normal faces, and (with a point given) by distance from it,
                // each against the full reference and against every capped one.
                const referenceLevels = [{ bounces: BOUNCES, irradiance: referenceIrradiance }, ...cappedReferences];
                const breakdown = (keys: Uint32Array, name: (key: number) => string | undefined) =>
                    referenceLevels.map(({ bounces, irradiance }) => ({
                        bounces,
                        rows: materialRows({ slots: keys, mask, albedo: matched.albedo, reference: irradiance.total, techniques: techniqueImages, name }, MIN_MATERIAL_SAMPLES),
                    }));
                const axes = normalAxisGroups(matched.normals);
                const rings = RINGS_FROM ? distanceRings(matched.positions, RINGS_FROM, RING_WIDTH) : null;
                const ringName = (ring: number): string => `${ring * RING_WIDTH} to ${(ring + 1) * RING_WIDTH} m`;
                // Both at once: a normal axis's samples split by distance (key = axis × RINGS_PER_AXIS + ring).
                const axisRings = rings ? axes.map((axis, sample) => axis * RINGS_PER_AXIS + Math.min(rings[sample], RINGS_PER_AXIS - 1)) : null;
                const breakdowns = {
                    materials: breakdown(matched.slots, names),
                    normalAxis: breakdown(axes, (key) => NORMAL_AXIS_NAMES[key]),
                    rings: rings ? breakdown(rings, ringName) : null,
                    normalAxisRings: axisRings ? breakdown(axisRings, (key) => `${NORMAL_AXIS_NAMES[Math.floor(key / RINGS_PER_AXIS)]} ${ringName(key % RINGS_PER_AXIS)}`) : null,
                };
                // The samples whose one-ray reference is brightest (VITE_SPLIT_RC_ACCURACY_BRIGHTEST): where a
                // surface sees an emitter directly, for checking that it can.
                const brightest: Record<string, unknown>[] = [];
                const oneRay = cappedReferences.find((capped) => capped.bounces === 1)?.irradiance.total;
                if (BRIGHTEST_SAMPLES > 0 && oneRay) {
                    const order = Array.from(mask.keys())
                        .filter((sample) => mask[sample])
                        .sort((a, b) => luminance(oneRay[b * 3], oneRay[b * 3 + 1], oneRay[b * 3 + 2]) - luminance(oneRay[a * 3], oneRay[a * 3 + 1], oneRay[a * 3 + 2]));
                    for (const sample of order.slice(0, BRIGHTEST_SAMPLES)) {
                        brightest.push({
                            sample,
                            pixel: [(sample % grid.columns) * grid.stride + Math.floor(grid.stride / 2), Math.floor(sample / grid.columns) * grid.stride + Math.floor(grid.stride / 2)],
                            position: Array.from(matched.positions.subarray(sample * 3, sample * 3 + 3), (value) => round(value, 4)),
                            normal: Array.from(matched.normals.subarray(sample * 3, sample * 3 + 3), (value) => round(value, 3)),
                            material: names(matched.slots[sample]),
                            oneRay: round(luminance(oneRay[sample * 3], oneRay[sample * 3 + 1], oneRay[sample * 3 + 2])),
                        });
                    }
                }

                const newErrors = core.gpuErrors.slice(errorsBefore);
                if (newErrors.length > 0) failures.push(`${label}: device errors: ${newErrors.slice(0, 3).join(' | ')}`);

                const result = {
                    scene: manifest.id,
                    view: bookmark.name,
                    hitGridCells: splitGridCells,
                    grid: { ...grid, samples: sampleCount, blockPixels: blockPixels(grid) },
                    match: {
                        skyShare: round(shares.sky),
                        // Of the samples on a surface three drew:
                        matchedShare: round(shares.matched),
                        giNearerShare: round(shares.giNearer),
                        giFartherShare: round(shares.giFarther),
                        // In a gap narrower than Split RC's ray lift, not compared (SAMPLE_STATUS.inGap).
                        inGapShare: round(shares.inGap),
                        compared: points.length,
                        // Of the compared samples: the G-buffer normal faces away from the side the camera sees.
                        normalAwayShare: round(normalAway / points.length),
                    },
                    reference: {
                        paths: referenceIrradiance.paths,
                        bounces: BOUNCES,
                        meanIrradiance: significant(meanLuminance(referenceIrradiance.total, mask)),
                        // What the last ray of the paths added, of the whole: the light a longer path would add is of this order or less.
                        lastBounceShare: round(referenceTotal > 0 ? maskedSum(referenceIrradiance.lastBounce, mask) / referenceTotal : 0, 5),
                        // The even passes' estimate against the odd passes': the reference's own noise (its block noise is about half of meanError8 here).
                        halves: roundedNumbers(halves),
                        traceSeconds: round(traceSeconds, 1),
                    },
                    // Each technique against the paths cut at fewer rays (CAPPED_BOUNCES): its bias is near 0 against the count its light holds.
                    cappedReferences: cappedReferences.map((capped) => ({
                        bounces: capped.bounces,
                        meanIrradiance: significant(meanLuminance(capped.irradiance.total, mask)),
                        techniques: Object.fromEntries(Object.entries(techniqueImages).map(([name, image]) => [name, roundedNumbers(againstReference(grid, capped.irradiance.total, image, mask))])),
                    })),
                    techniques: Object.fromEntries(
                        Object.entries(techniques).map(([name, technique]) => [
                            name,
                            {
                                ...roundedNumbers(technique.numbers),
                                meanIrradiance: significant(technique.meanIrradiance),
                                darkShare: round(technique.darkShare),
                                lowCoverageShare: round(technique.lowCoverageShare),
                                frames: technique.frames,
                                settings: technique.settings,
                                surfaceLight: technique.surfaceLight
                                    ? { ...technique.surfaceLight, missedShare: round(technique.surfaceLight.missed / Math.max(1, technique.surfaceLight.answered + technique.surfaceLight.missed)) }
                                    : null,
                            },
                        ]),
                    ),
                    materials: materials.map(roundedRow),
                    // Each grouping against the full reference (its first entry) and each capped one.
                    breakdowns: Object.fromEntries(
                        Object.entries(breakdowns).map(([grouping, levels]) => [grouping, levels?.map(({ bounces, rows }) => ({ bounces, rows: rows.map(roundedRow) })) ?? null]),
                    ),
                    ringsFrom: RINGS_FROM,
                    brightestOneRay: brightest,
                    cycles: cyclesResult,
                    deviceErrors: newErrors.length,
                };
                results.push(result);

                const techniqueText = Object.entries(techniques)
                    .map(([name, technique]) => `${name} bias ${percent(technique.numbers.bias)}, ${blockPixels(grid)} px blocks mean ${(technique.numbers.meanError8 * 100).toFixed(1)}% p95 ${(technique.numbers.p95Error8 * 100).toFixed(0)}%`)
                    .join('; ');
                log(
                    `${label}: ${points.length} samples compared (${(shares.matched * 100).toFixed(1)}% of surface samples; GI nearer ${(shares.giNearer * 100).toFixed(1)}%, GI farther ${(shares.giFarther * 100).toFixed(1)}%); ` +
                        `reference E ${result.reference.meanIrradiance} (${PATHS} paths, last bounce ${(result.reference.lastBounceShare * 100).toFixed(2)}%, halves' block error ${(halves.meanError8 * 100).toFixed(1)}%, ${result.reference.traceSeconds} s); ${techniqueText}`,
                );
                for (const capped of result.cappedReferences) {
                    const columns = Object.entries(capped.techniques)
                        .map(([name, numbers]) => `${name} bias ${percent(numbers.bias)}, block mean ${(numbers.meanError8 * 100).toFixed(1)}%`)
                        .join('; ');
                    log(`  against paths of ${capped.bounces} ray${capped.bounces === 1 ? '' : 's'} (reference E ${capped.meanIrradiance}): ${columns}`);
                }
                if (splitSurfaceLight) {
                    const share = splitSurfaceLight.missed / Math.max(1, splitSurfaceLight.answered + splitSurfaceLight.missed);
                    log(`  the radiance cache knew ${splitSurfaceLight.answered} of Split RC's hits and missed ${splitSurfaceLight.missed} (${(share * 100).toFixed(1)}%) over ${splitSurfaceLight.frames} frames`);
                }
                for (const row of materials.slice(0, LOGGED_MATERIALS)) {
                    const columns = Object.entries(row.techniques)
                        .map(([name, numbers]) => `${name} ${significant(numbers.mean, 3)} (${percent(numbers.bias)})`)
                        .join(', ');
                    log(`  ${row.name}: ${row.samples} samples, albedo ${significant(row.albedo, 2)}, reference ${significant(row.reference, 3)}; ${columns}`);
                }
                // One line a group: each technique's bias against the full reference, then against each capped one.
                for (const [grouping, levels] of Object.entries(breakdowns)) {
                    if (!levels) continue;
                    for (const row of levels[0].rows) {
                        const columns = Object.keys(row.techniques)
                            .map((name) => {
                                const biases = levels.map(({ bounces, rows }) => {
                                    const bias = rows.find((candidate) => candidate.slot === row.slot)?.techniques[name]?.bias ?? Number.NaN;
                                    return `${bounces}: ${percent(bias)}`;
                                });
                                return `${name} ${biases.join(', ')}`;
                            })
                            .join('; ');
                        log(`  ${grouping} ${row.name}: ${row.samples} samples, reference ${significant(row.reference, 3)}; bias against paths of n rays, ${columns}`);
                    }
                }
                logCycles(cyclesResult);
            }
        } finally {
            reference?.dispose();
        }
    }

    if (consoleErrors.length > 0) failures.push(`logged errors: ${consoleErrors.slice(0, 3).join(' | ')}`);
    reportGpuTest({
        status: failures.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data,
        adapter: summarizeAdapterInfo(core.device.adapterInfo, core.device.features),
        deviceErrors: core.gpuErrors,
        startTime,
        logLines,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), data, deviceErrors: core?.gpuErrors ?? [], startTime, logLines });
}
