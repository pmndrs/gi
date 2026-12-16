/**
 * Split RC's settings as the viewer exposes them: the ones that trade quality
 * for speed and memory (docs/radiance-cascades/SPEC.md, "Settings"), the
 * history's (how long light is remembered, which directions are held, how it
 * reacts to changes), the choices the panel offers, and how a link writes
 * them. The other settings stay at the solver's defaults.
 *
 * No engine imports, so the link's parsing (ui/url-state.ts) stays
 * unit-tested.
 */

// The solver's defaults are not part of the published surface; read by path, as the radiance cache's compare toggles are.
import { DEFAULT_SPLIT_RC_SETTINGS, MAX_LEVEL_SPAN_CELLS, MAX_LEVELS } from '../../../../packages/radiance-cascades/src/settings.ts';
import { DIRECTION_FRAMES, type DirectionFrame } from '../../../../packages/radiance-cascades/src/directions.ts';
import { DEFAULT_SPLIT_RC_HISTORY } from '../../../../packages/radiance-cascades/src/history.ts';
import type { SplitRcBounceSource } from '../../../../packages/radiance-cascades/src/solver.ts';
import { DEFAULT_SPLIT_RC_HIT_GRID } from '../../../../packages/radiance-cascades/src/hit-grid-rule.ts';
import { SPLIT_RC_LIGHT_STORAGES, type SplitRcLightStorage } from '../../../../packages/radiance-cascades/src/light-storage.ts';
import { SPLIT_RC_LOW_MEMORY } from '../../../../packages/radiance-cascades/src/presets.ts';

/**
 * Where the viewer can take Split RC's second bounce from: the solver's
 * four sources (its own cascades, the radiance cache's hash grid, a small
 * neural network, Split RC's own hit grid), and the hash grid again with the radiance cache's
 * `cacheFeedback` on (`'world-cache-feedback'`). Without feedback the grid holds two bounces
 * (GI-1.2's): a cell's bounced light is what its second rays found lit
 * directly by the lamps and the sky. With it, a second ray's cell also hands
 * back the bounced light that cell already holds, so the grid gains a bounce
 * a frame until it holds every one (the cache's register E12). Either way it
 * holds no light from glowing surfaces (register D21). The solver sees
 * `'world-cache'` for both hash grid choices ({@link solverBounceSource}).
 */
export type SplitRcViewerBounceSource = SplitRcBounceSource | 'world-cache-feedback';

/** The solver's bounce source for a viewer choice: both hash grid choices are its `'world-cache'`; the others are the solver's own. */
export function solverBounceSource(source: SplitRcViewerBounceSource): SplitRcBounceSource {
    return source === 'world-cache-feedback' ? 'world-cache' : source;
}

/** Whether the radiance cache run for the bounce has its `cacheFeedback` on. */
export function bounceCacheFeedback(source: SplitRcViewerBounceSource): boolean {
    return source === 'world-cache-feedback';
}

export interface SplitRcViewerSettings {
    /** Distance between first-cascade probes near the camera, in metres. */
    spacing: number;
    /** Most first-cascade probes; each further cascade holds about a third of the one before. */
    maxProbes: number;
    /** How far from the camera the finest level of detail reaches, in metres; each level doubles it. */
    levelDistance: number;
    /** Levels of detail. Surfaces beyond the last get no light. */
    levels: number;
    /** Pixels along each side of the block that traces one ray a frame (1 is one ray a pixel). */
    rayStride: number;
    /** Light that bounced more than once; doubles the rays traced. */
    secondBounce: boolean;
    /**
     * Where that light comes from (the solver's `bounceSource`, pmndrs/gi#151
     * and #152): Split RC's own cascades, the radiance cache's hash grid, which
     * the viewer then runs beside it, with or without the cache's
     * `cacheFeedback`, a small neural network that learns the scene, or a
     * hash grid Split RC fills itself (`'hit-grid'`)
     * ({@link SplitRcViewerBounceSource}). An experiment, off by default.
     */
    bounceSource: SplitRcViewerBounceSource;
    /**
     * Whether Split RC forgets old light where the scene changed: its history
     * (`changeKeptRays` in the solver's history) and, with the bounce from the
     * hit grid, the grid's cells (`hitGridChangeKeptSamples`). On by default.
     */
    reactToChanges: boolean;
    /** With `reactToChanges`, the rays' worth of history a direction crossing a change keeps. */
    changeKeptRays: number;
    /**
     * Factor a direction's history shrinks by each frame (the solver's `decay`), so it
     * averages about 1 / (1 - decay) frames of rays.
     */
    decay: number;
    /** A direction holding this many rays or fewer keeps its history unshrunk (the solver's `heldRays`); 0 lets every direction fade. */
    heldRays: number;
    /**
     * Whether a pixel leaves out the probe requests of the pixel to its left
     * (`skipRepeatedRequests` in the solver): the same probes, a little faster.
     * Set by a link alone (`splitskip=0` turns it off), for timing one against the other.
     */
    skipRepeatedRequests: boolean;
    /**
     * Whether the levels of detail coarsen while a pool of probes is nearly
     * full (`adaptiveLevels` in the solver). Set by a link alone
     * (`splitadaptive=1` turns it on), until it has been looked at in motion.
     */
    adaptiveLevels: boolean;
    /**
     * Whether a ray's hit with no second-bounce probe reads the screen's
     * probes there (the solver's `bounceFromScreenProbes`, pmndrs/gi#157).
     * Set by a link alone (`splitscreenbounce=1` turns it on), until it has
     * been looked at in motion.
     */
    bounceFromScreenProbes: boolean;
    /**
     * How far before a level of detail's end its surfaces start blending into
     * the next (the solver's `blendingRadius`): 1.1 is Chandra's narrow band,
     * 2 blends across the whole level, as the Three.js demo does. Set by a
     * link alone (`splitblend=2`), for measuring.
     */
    blendingRadius: number;
    /**
     * With the bounce from the network or the hit grid: rays a frame from the
     * rays' own hits whose light they also learn from, so they learn surfaces
     * the camera does not see (the solver's `hitSamples`, pmndrs/gi#152).
     * Set by a link alone (`splithits=4096`), for measuring; 0 learns from
     * the screen only.
     */
    hitSamples: number;
    /**
     * With the bounce from the hit grid: the side of its cells near the camera,
     * in metres (the solver's `hitGrid.cellSize`; they double with each level
     * of detail). Set by a link alone (`splitgridcell=0.5`), for measuring.
     */
    hitGridCellSize: number;
    /**
     * With the bounce from the hit grid: the samples a cell's running mean
     * holds at most (the solver's `hitGrid.maxSamples`). Set by a link alone
     * (`splitgridcap=16`), for measuring.
     */
    hitGridMaxSamples: number;
    /**
     * How the directions' layout sits in the world (the solver's
     * `directionFrame`): `'world'`, the paper's, or `'diagonal'`, with its
     * pole on world (1, 1, 1) so a box room's walls, floors and ceilings no
     * longer face a corner of its directions. Set by a link alone
     * (`splitframe=diagonal`), for measuring.
     */
    directionFrame: DirectionFrame;
    /**
     * Levels of detail the second bounce's probes are coarser than the
     * surface they sit on (the solver's `secondaryLevelsCoarser`): 2 is the
     * paper's; 1 makes them smaller and more of them. Set by a link alone
     * (`splitbouncelevel=1`), for measuring.
     */
    secondaryLevelsCoarser: number;
    /**
     * With the bounce from the hit grid and `reactToChanges`: the samples' worth
     * of its running mean a cell a scene change touches keeps (the solver's
     * `hitGrid.changeKeptSamples`, 1 by default), or null for no response in
     * the grid. Set by a link alone (`splitgridkept=2`, `splitgridkept=off`),
     * for measuring.
     */
    hitGridChangeKeptSamples: number | null;
    /**
     * How the merged light and the irradiance maps are stored (the solver's
     * `lightStorage`, pmndrs/gi#148): `'float16'` halves both buffers. Set by
     * a link alone (`splitlight=float16`), for measuring.
     */
    lightStorage: SplitRcLightStorage;
}

export const DEFAULT_SPLIT_RC_VIEWER_SETTINGS: SplitRcViewerSettings = {
    spacing: DEFAULT_SPLIT_RC_SETTINGS.spacing,
    maxProbes: DEFAULT_SPLIT_RC_SETTINGS.maxProbes,
    levelDistance: DEFAULT_SPLIT_RC_SETTINGS.levelDistance,
    levels: DEFAULT_SPLIT_RC_SETTINGS.levels,
    // One ray per 4 x 4 pixels, not the paper's one a pixel: at 1280 x 720 that is 7 to 18 ms a frame on
    // Sponza and Bistro where one a pixel is 69 to 175 ms and lost the device on Bistro's street; the
    // light is the same within 1% and flickers by about 1% of its value (DECISIONS 2026-11-30).
    rayStride: 4,
    // On, as the technique's default is: scenes lit by emitters need it (DECISIONS 2026-11-28).
    secondBounce: true,
    // The technique's own default: the hash grid is an experiment (docs/radiance-cascades/PLAN.md, "Another source for the bounce").
    bounceSource: 'cascades',
    // On, as the technique's default is (Dennis's pick, DECISIONS 2026-11-30); with the bounce from the
    // hit grid it turns the grid's response on too (DECISIONS 2026-12-09).
    reactToChanges: true,
    // The design's start (docs/radiance-cascades/PLAN.md, "Reacting to scene changes").
    changeKeptRays: 1,
    // The solver's own, so a link without `splitdecay` or `splitheld` changes nothing.
    decay: DEFAULT_SPLIT_RC_HISTORY.decay,
    heldRays: DEFAULT_SPLIT_RC_HISTORY.heldRays,
    // On, as the solver's default is since it was timed (DECISIONS 2026-12-01).
    skipRepeatedRequests: true,
    adaptiveLevels: false,
    bounceFromScreenProbes: false,
    // The solver's own: Chandra's narrow band, until the demo's has been looked at in motion.
    blendingRadius: DEFAULT_SPLIT_RC_SETTINGS.blendingRadius,
    // The solver's own: the network and the hit grid learn from the screen alone unless a link asks.
    hitSamples: 0,
    // The solver's own: the cascades' second-bounce probes' size.
    hitGridCellSize: DEFAULT_SPLIT_RC_HIT_GRID.cellSize,
    hitGridMaxSamples: DEFAULT_SPLIT_RC_HIT_GRID.maxSamples,
    // The solver's own: the paper's layout and bounce probes until the measurements pick.
    directionFrame: DEFAULT_SPLIT_RC_SETTINGS.directionFrame,
    secondaryLevelsCoarser: DEFAULT_SPLIT_RC_SETTINGS.secondaryLevelsCoarser,
    // The solver's own: a cell a change touches keeps one sample (DECISIONS 2026-12-09). The link's
    // `splitgridkept=off` turns the grid's response off; the default writes nothing.
    hitGridChangeKeptSamples: DEFAULT_SPLIT_RC_HIT_GRID.changeKeptSamples,
    // The solver's own: 32-bit floats until the low-end device work picks.
    lightStorage: 'float32',
};

/** The panel's choices. Powers of two keep every level's cells on the same grid as the paper's. */
export const SPLIT_RC_SPACING_CHOICES = [0.03125, 0.0625, 0.125, 0.25, 0.5] as const;
export const SPLIT_RC_PROBE_CHOICES = [4096, 8192, 16384, 32768, 65536, 131072] as const;
export const SPLIT_RC_LEVEL_DISTANCE_CHOICES = [1, 2, 4, 8, 16] as const;
export const SPLIT_RC_LEVEL_CHOICES = [4, 8, 12, 16] as const;
export const SPLIT_RC_RAY_STRIDE_CHOICES = [1, 2, 3, 4, 6, 8] as const;
/** The blends between levels of detail a link can ask for (`splitblend`): none, Chandra's, and wider ones up to the whole level. */
export const SPLIT_RC_BLEND_CHOICES = [1, 1.1, 1.25, 1.5, 2] as const;
/** Where the second bounce can come from, as the link writes them (`splitsource`). */
export const SPLIT_RC_BOUNCE_SOURCE_CHOICES: readonly SplitRcViewerBounceSource[] = ['cascades', 'world-cache', 'world-cache-feedback', 'network', 'hit-grid'];
/** Rays' worth of history kept after a change: the values the design measures. */
export const SPLIT_RC_CHANGE_KEPT_RAYS_CHOICES = [0, 1, 2] as const;
/**
 * How fast the history fades, for re-measuring the solver's 0.97 (Chandra's) against the Three.js
 * port's 0.94 and the values either side. They average about 10, 17, 33, 67 and 100 frames.
 */
export const SPLIT_RC_DECAY_CHOICES = [0.9, 0.94, 0.97, 0.985, 0.99] as const;
/** Rays at or below which a direction is not faded: 0 fades every direction; 2 is Chandra's. */
export const SPLIT_RC_HELD_RAYS_CHOICES = [0, 1, 2, 4, 8] as const;
/**
 * The training rays from hits a frame a link can ask for (`splithits`), for the network and the hit grid: 4,096 is
 * #152's experiment. At most half the network's batch (16,384 records a step): a step takes its last records from
 * the rays, so a count of the whole batch would train it on rays alone and on no pixel of the screen.
 */
export const SPLIT_RC_HIT_SAMPLES_CHOICES = [0, 1024, 4096, 8192] as const;
/** The hit grid's cell sizes near the camera a link can ask for (`splitgridcell`), in metres: powers of two about the default 0.25. */
export const SPLIT_RC_HIT_GRID_CELL_CHOICES = [0.125, 0.25, 0.5, 1] as const;
/** The hit grid's sample caps a link can ask for (`splitgridcap`): powers of two about the default 64. */
export const SPLIT_RC_HIT_GRID_CAP_CHOICES = [8, 16, 32, 64, 128, 256] as const;
/** The samples a hit grid cell a change touches keeps that a link can ask for (`splitgridkept`; `off` for none), as the history's rays kept. */
export const SPLIT_RC_HIT_GRID_CHANGE_KEPT_CHOICES = [0, 1, 2, 4] as const;
/** The word a link gives for a setting that can be off (`splitgridkept=off`). */
const OFF = 'off';

/** The direction frames a link can ask for (`splitframe`). */
export const SPLIT_RC_DIRECTION_FRAME_CHOICES: readonly DirectionFrame[] = DIRECTION_FRAMES;
/** Levels coarser the second bounce's probes may be, as a link asks (`splitbouncelevel`): the pixel's own level, the study's 1, the paper's 2. */
export const SPLIT_RC_SECONDARY_LEVELS_COARSER_CHOICES = [0, 1, 2] as const;

/** Whether two settings would make the same solver (every setting is read at `prepare`). */
export function sameSplitRcSettings(a: SplitRcViewerSettings, b: SplitRcViewerSettings): boolean {
    return (
        a.spacing === b.spacing &&
        a.maxProbes === b.maxProbes &&
        a.levelDistance === b.levelDistance &&
        a.levels === b.levels &&
        a.rayStride === b.rayStride &&
        a.secondBounce === b.secondBounce &&
        a.bounceSource === b.bounceSource &&
        a.reactToChanges === b.reactToChanges &&
        a.changeKeptRays === b.changeKeptRays &&
        a.decay === b.decay &&
        a.heldRays === b.heldRays &&
        a.skipRepeatedRequests === b.skipRepeatedRequests &&
        a.adaptiveLevels === b.adaptiveLevels &&
        a.bounceFromScreenProbes === b.bounceFromScreenProbes &&
        a.blendingRadius === b.blendingRadius &&
        a.hitSamples === b.hitSamples &&
        a.hitGridCellSize === b.hitGridCellSize &&
        a.hitGridMaxSamples === b.hitGridMaxSamples &&
        a.directionFrame === b.directionFrame &&
        a.secondaryLevelsCoarser === b.secondaryLevelsCoarser &&
        a.hitGridChangeKeptSamples === b.hitGridChangeKeptSamples &&
        a.lightStorage === b.lightStorage
    );
}

/**
 * Why the solver would refuse these settings, in plain words, or null. Its keys
 * hold 9 bits of cell a level, so a level may span fewer than 510 cells:
 * 2 × levelDistance / spacing (`resolveSplitRcSettings`).
 */
export function splitRcSettingsProblem(settings: SplitRcViewerSettings): string | null {
    const span = (2 * settings.levelDistance) / settings.spacing;
    if (span >= MAX_LEVEL_SPAN_CELLS) {
        return `the finest level reaches ${settings.levelDistance} m, which is ${span} probe spacings across; it must stay under ${MAX_LEVEL_SPAN_CELLS}: use a wider spacing or a shorter reach`;
    }
    return null;
}

/** The link's names, so `url-state.ts` keeps every other name as a scene setting. */
export const SPLIT_RC_URL_NAMES = ['splitspacing', 'splitprobes', 'splitreach', 'splitlevels', 'splitstride', 'splitbounce', 'splitsource', 'splitchanges', 'splitkept', 'splitdecay', 'splitheld', 'splitskip', 'splitadaptive', 'splitscreenbounce', 'splitblend', 'splithits', 'splitgridcell', 'splitgridcap', 'splitgridkept', 'splitframe', 'splitbouncelevel', 'splitlight'] as const;

/** Reads the link's Split RC settings; values outside the choices fall back to the defaults. */
export function readSplitRcSettings(params: URLSearchParams): SplitRcViewerSettings {
    // The preset first, so a setting the link also names itself wins over it.
    const settings = params.get(SPLIT_RC_PRESET_URL_NAME) === SPLIT_RC_LOW_MEMORY_PRESET ? withLowMemoryPreset(DEFAULT_SPLIT_RC_VIEWER_SETTINGS) : { ...DEFAULT_SPLIT_RC_VIEWER_SETTINGS };
    const pick =<T extends number>(name: string, choices: readonly T[]): T | null => {
        const text = params.get(name);
        if (text === null || text.trim() === '') return null;
        const value = Number(text);
        return choices.find((choice) => choice === value) ?? null;
    };
    settings.spacing = pick('splitspacing', SPLIT_RC_SPACING_CHOICES) ?? settings.spacing;
    settings.maxProbes = pick('splitprobes', SPLIT_RC_PROBE_CHOICES) ?? settings.maxProbes;
    settings.levelDistance = pick('splitreach', SPLIT_RC_LEVEL_DISTANCE_CHOICES) ?? settings.levelDistance;
    const levels = pick('splitlevels', SPLIT_RC_LEVEL_CHOICES);
    if (levels !== null && levels <= MAX_LEVELS) settings.levels = levels;
    settings.rayStride = pick('splitstride', SPLIT_RC_RAY_STRIDE_CHOICES) ?? settings.rayStride;
    const bounce = params.get('splitbounce');
    if (bounce === '1') settings.secondBounce = true;
    if (bounce === '0') settings.secondBounce = false;
    const source = params.get('splitsource');
    settings.bounceSource = SPLIT_RC_BOUNCE_SOURCE_CHOICES.find((choice) => choice === source) ?? settings.bounceSource;
    const changes = params.get('splitchanges');
    if (changes === '1') settings.reactToChanges = true;
    if (changes === '0') settings.reactToChanges = false;
    settings.changeKeptRays = pick('splitkept', SPLIT_RC_CHANGE_KEPT_RAYS_CHOICES) ?? settings.changeKeptRays;
    settings.decay = pick('splitdecay', SPLIT_RC_DECAY_CHOICES) ?? settings.decay;
    settings.heldRays = pick('splitheld', SPLIT_RC_HELD_RAYS_CHOICES) ?? settings.heldRays;
    const skip = params.get('splitskip');
    if (skip === '1') settings.skipRepeatedRequests = true;
    if (skip === '0') settings.skipRepeatedRequests = false;
    const adaptive = params.get('splitadaptive');
    if (adaptive === '1') settings.adaptiveLevels = true;
    if (adaptive === '0') settings.adaptiveLevels = false;
    const screenBounce = params.get('splitscreenbounce');
    if (screenBounce === '1') settings.bounceFromScreenProbes = true;
    if (screenBounce === '0') settings.bounceFromScreenProbes = false;
    settings.blendingRadius = pick('splitblend', SPLIT_RC_BLEND_CHOICES) ?? settings.blendingRadius;
    settings.hitSamples = pick('splithits', SPLIT_RC_HIT_SAMPLES_CHOICES) ?? settings.hitSamples;
    settings.hitGridCellSize = pick('splitgridcell', SPLIT_RC_HIT_GRID_CELL_CHOICES) ?? settings.hitGridCellSize;
    settings.hitGridMaxSamples = pick('splitgridcap', SPLIT_RC_HIT_GRID_CAP_CHOICES) ?? settings.hitGridMaxSamples;
    const frame = params.get('splitframe');
    settings.directionFrame = SPLIT_RC_DIRECTION_FRAME_CHOICES.find((choice) => choice === frame) ?? settings.directionFrame;
    settings.secondaryLevelsCoarser = pick('splitbouncelevel', SPLIT_RC_SECONDARY_LEVELS_COARSER_CHOICES) ?? settings.secondaryLevelsCoarser;
    // 'off' turns the grid's response off; a number outside the choices leaves the default.
    const kept = params.get('splitgridkept');
    settings.hitGridChangeKeptSamples = kept === OFF ? null : (pick('splitgridkept', SPLIT_RC_HIT_GRID_CHANGE_KEPT_CHOICES) ?? settings.hitGridChangeKeptSamples);
    const light = params.get('splitlight');
    settings.lightStorage = SPLIT_RC_LIGHT_STORAGES.find((choice) => choice === light) ?? settings.lightStorage;
    return settings;
}

/** Writes only the settings that differ from the defaults, so links stay short. */
export function writeSplitRcSettings(settings: SplitRcViewerSettings, params: URLSearchParams): void {
    const defaults = DEFAULT_SPLIT_RC_VIEWER_SETTINGS;
    if (settings.spacing !== defaults.spacing) params.set('splitspacing', String(settings.spacing));
    if (settings.maxProbes !== defaults.maxProbes) params.set('splitprobes', String(settings.maxProbes));
    if (settings.levelDistance !== defaults.levelDistance) params.set('splitreach', String(settings.levelDistance));
    if (settings.levels !== defaults.levels) params.set('splitlevels', String(settings.levels));
    if (settings.rayStride !== defaults.rayStride) params.set('splitstride', String(settings.rayStride));
    if (settings.secondBounce !== defaults.secondBounce) params.set('splitbounce', settings.secondBounce ? '1' : '0');
    if (settings.bounceSource !== defaults.bounceSource) params.set('splitsource', settings.bounceSource);
    if (settings.reactToChanges !== defaults.reactToChanges) params.set('splitchanges', settings.reactToChanges ? '1' : '0');
    if (settings.changeKeptRays !== defaults.changeKeptRays) params.set('splitkept', String(settings.changeKeptRays));
    if (settings.decay !== defaults.decay) params.set('splitdecay', String(settings.decay));
    if (settings.heldRays !== defaults.heldRays) params.set('splitheld', String(settings.heldRays));
    if (settings.skipRepeatedRequests !== defaults.skipRepeatedRequests) params.set('splitskip', settings.skipRepeatedRequests ? '1' : '0');
    if (settings.adaptiveLevels !== defaults.adaptiveLevels) params.set('splitadaptive', settings.adaptiveLevels ? '1' : '0');
    if (settings.bounceFromScreenProbes !== defaults.bounceFromScreenProbes) params.set('splitscreenbounce', settings.bounceFromScreenProbes ? '1' : '0');
    if (settings.blendingRadius !== defaults.blendingRadius) params.set('splitblend', String(settings.blendingRadius));
    if (settings.hitSamples !== defaults.hitSamples) params.set('splithits', String(settings.hitSamples));
    if (settings.hitGridCellSize !== defaults.hitGridCellSize) params.set('splitgridcell', String(settings.hitGridCellSize));
    if (settings.hitGridMaxSamples !== defaults.hitGridMaxSamples) params.set('splitgridcap', String(settings.hitGridMaxSamples));
    if (settings.directionFrame !== defaults.directionFrame) params.set('splitframe', settings.directionFrame);
    if (settings.secondaryLevelsCoarser !== defaults.secondaryLevelsCoarser) params.set('splitbouncelevel', String(settings.secondaryLevelsCoarser));
    if (settings.hitGridChangeKeptSamples !== defaults.hitGridChangeKeptSamples) params.set('splitgridkept', String(settings.hitGridChangeKeptSamples ?? OFF));
    if (settings.lightStorage !== defaults.lightStorage) params.set('splitlight', settings.lightStorage);
    writeLowMemoryPreset(settings, params);
}

/** The link's name for a preset of Split RC settings (`splitpreset=low-memory`); not in `SPLIT_RC_URL_NAMES`, which lists settings. */
export const SPLIT_RC_PRESET_URL_NAME = 'splitpreset';
/** The low-memory preset's name in a link. */
export const SPLIT_RC_LOW_MEMORY_PRESET = 'low-memory';

/** The link names of the settings the low-memory preset sets, which a link with `splitpreset=low-memory` leaves out. */
const LOW_MEMORY_URL_NAMES = ['splitspacing', 'splitprobes', 'splitstride', 'splitlight'] as const;

/**
 * The settings with the library's low-memory preset applied (`SPLIT_RC_LOW_MEMORY`,
 * pmndrs/gi#148): 12.5 cm spacing, 8,192 probes, one ray per 4 × 4 pixels and
 * the light in 16-bit floats. Every other setting is kept.
 */
export function withLowMemoryPreset(settings: SplitRcViewerSettings): SplitRcViewerSettings {
    const { spacing, maxProbes, rayStride, lightStorage } = SPLIT_RC_LOW_MEMORY;
    return { ...settings, spacing, maxProbes, rayStride, lightStorage };
}

/** Whether every setting the low-memory preset sets has the preset's value. */
export function isLowMemoryPreset(settings: SplitRcViewerSettings): boolean {
    const preset = withLowMemoryPreset(settings);
    return settings.spacing === preset.spacing && settings.maxProbes === preset.maxProbes && settings.rayStride === preset.rayStride && settings.lightStorage === preset.lightStorage;
}

/** Writes `splitpreset=low-memory` in place of the preset's own settings when they all have its values, so the link says what it is. */
function writeLowMemoryPreset(settings: SplitRcViewerSettings, params: URLSearchParams): void {
    if (!isLowMemoryPreset(settings)) return;
    for (const name of LOW_MEMORY_URL_NAMES) params.delete(name);
    params.set(SPLIT_RC_PRESET_URL_NAME, SPLIT_RC_LOW_MEMORY_PRESET);
}

/**
 * About how many frames a decay averages over, 1 / (1 - decay), to the nearest frame: 33 for
 * 0.97 (33.3), 17 for 0.94 (16.7). The panel shows it because a frame count says more than the factor.
 */
export function framesAveraged(decay: number): number {
    return Math.round(1 / (1 - decay));
}

/** A spacing in centimetres below a metre ("6.25 cm"), else in metres. */
export function formatMetres(metres: number): string {
    return metres < 1 ? `${Number((metres * 100).toFixed(2))} cm` : `${Number(metres.toFixed(2))} m`;
}
