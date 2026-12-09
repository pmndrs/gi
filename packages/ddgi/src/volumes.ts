/**
 * Several DDGI volumes in one technique (docs/internal/design/m3-moving.md §4.1):
 * where each volume's probes live in the shared atlases, the volume table
 * renderers read, the order volumes blend in, and how a frame's probe
 * updates are shared between them. Plain numbers, unit-tested without a GPU.
 *
 * - **One atlas set for all volumes.** The irradiance, distance and
 *   probe-data textures stay three 2D arrays, and volume v owns the array
 *   layers `[layerBase_v, layerBase_v + ny_v)`, probe (x, z) owning tile
 *   (x, z) in each. Every layer is as large as the largest footprint (the
 *   largest nx and nz over the volumes). *Why shared:* a shading module may
 *   bind at most 6 textures (docs/api/platform.md, gap 1); a set per volume
 *   would break that at the second volume.
 * - **The tile pool (opt-in, `DDGISettings.atlasPacking: 'tile-pool'`).**
 *   The layout above pads every layer of a volume with a smaller footprint
 *   out to the largest one (in X3 with the curtains' volume, 38% of the
 *   atlas is padding). The pool keeps the same layer size but forgets rows:
 *   probe i of the technique-wide numbering (`probeBase + x + nx × (z + nz × y)`)
 *   takes the i-th tile slot, filling each layer row by row, so only the last
 *   layer can be partly empty (docs/internal/design/ddgi-atlas-packing.md,
 *   option 2). With one volume, or volumes of equal footprint, it is the
 *   default layout exactly. Every reader and writer finds a tile through one
 *   lookup ({@link probeTile}, and its WGSL twin `ddgiAtlasTile` in
 *   wgsl/sample.ts), whichever packing is on.
 * - **The volume table** is a small `rgba32float` texture, one row per
 *   volume in priority order: the volume's four sampling `vec4f`s (origin
 *   and normal bias, spacing and view bias, counts and layer base, texel
 *   sizes and the atlas's tiles), exactly what the update kernels get as
 *   their first four uniforms; then where its window is on the lattice, its
 *   packing in the atlases, and its valid extent (the camera-following volume, scroll.ts; a fixed
 *   volume's window is 0 and its extent every probe). Renderers and the
 *   update's bounce light read every volume through it
 *   (`ddgiSampleVolumes`, wgsl/sample.ts).
 * - **Priority:** higher first; volumes of equal priority keep the order the
 *   settings list them in. A dense volume inside a coarse one sets a higher
 *   priority, so inside it only it is read, and in its fade band the coarse
 *   one fills in what it leaves.
 * - **Each volume is updated by the same kernels** with its own uniforms,
 *   update list, history and scheduler: the kernels see one volume at a time
 *   (`ddgiUniformVolume()`), so nothing in them changes but where a probe's
 *   tiles are. A frame's probe updates are shared in proportion to the
 *   volumes' probe counts (`UnitSharer`), so every volume is swept at the
 *   same rate.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import { minProbesPerFrame, probeGrid, type DDGIVolumeSettings, type ProbeGrid } from './settings.ts';
import { worldToFrame, type Quaternion } from './volume-frame.ts';

/** At most this many volumes in one technique (m3-moving.md §4.1). */
export const MAX_VOLUMES = 8;

/**
 * How a technique's volumes share the atlases' tile slots
 * (`DDGISettings.atlasPacking`; the file comment):
 * - `layer-per-row` (the default): each probe row y of a volume is one array
 *   layer as large as the largest footprint; a smaller volume leaves the
 *   rest of each of its layers empty;
 * - `tile-pool`: every probe takes the next tile slot in probe order, so
 *   only the last layer can be partly empty. An experiment, off by default.
 */
export type AtlasPacking = 'layer-per-row' | 'tile-pool';
export const ATLAS_PACKINGS: readonly AtlasPacking[] = ['layer-per-row', 'tile-pool'];

/**
 * The tile pool holds at most this many probes (2^20). *Why:* the WGSL
 * lookup divides a probe's index by the layer's and the row's tile counts in
 * 32-bit floats (`ddgiAtlasTile`, wgsl/sample.ts). `(i + 0.5) / d` lies at
 * least `0.5 / d` from a whole number, and WGSL's float division is off by
 * at most 2.5 units in the last place, so the quotient truncates to the
 * exact one while `i` is under about 1.6 million. The largest setup
 * measured (X3 with the curtains at 0.25 m everywhere) has 87,465.
 */
export const MAX_TILE_POOL_PROBES = 2 ** 20;

/**
 * Timed passes one volume adds to a frame with one `gi/direct` round (up to
 * 1,024 probes): scroll (a camera-following volume only), mark, schedule,
 * trace, `gi/direct`, blend, write, propagate, compose, census. The
 * platform's GPU timer must have room for MAX_VOLUMES of these
 * (gpu-timer.ts, DEFAULT_MAX_PASSES_PER_FRAME; volumes.test.ts).
 */
export const TIMED_PASSES_PER_VOLUME = 10;

/**
 * Coverage: how far past the outermost probes the field still counts as
 * fully covering a point, and over how much farther it then fades to 0, both
 * in probe spacings.
 *
 * Each probe answers for the half cell around it, so the volume the grid
 * covers is the probe box grown by half a spacing; the settings box always
 * lies inside it (probe counts are `floor(size / spacing) + 1`, centred).
 * Past that, sampling extrapolates the outermost cell, so coverage fades out
 * over the next half cell. A room whose walls sit just outside the outermost
 * probes (Cornell: 3 cm) keeps full coverage on its walls. With several
 * volumes this fade is also the band in which a higher-priority volume hands
 * over to the next one.
 */
export const COVERAGE_FULL_MARGIN_SPACINGS = 0.5;
export const COVERAGE_FADE_SPACINGS = 0.5;

/**
 * Coverage: the summed probe weight (trilinear × direction × visibility,
 * after the crush) at which a point counts as fully seen.
 *
 * Why this value: a probe that sees the point keeps at least the direction
 * floor (0.2) times its trilinear share, while an occluded one keeps at most
 * 1.2 × 0.05 = 0.06 before the crush and about 0.005 after it. So a sum of
 * 0.02 needs a visible probe with at least a 10% trilinear share, and 8
 * occluded probes alone stay below it.
 */
export const COVERAGE_FULL_WEIGHT = 0.02;

/**
 * The volume blend stops once the weight gathered over the volumes read so
 * far reaches this (m3-moving.md §4.1): what the rest could add would change
 * the answer by under 1%.
 */
export const BLEND_COMPLETE_WEIGHT = 0.99;

/** ...or after this many volumes, so no point costs more than two volumes' sampling (m3-moving.md §4.1). */
export const MAX_BLENDED_VOLUMES = 2;

/**
 * The texels of one volume-table row (`ddgiTableVolume` in wgsl/sample.ts):
 * - `sampling` (4 texels): the four sampling `vec4f`s, the update kernels'
 *   first four uniforms. For a camera-following volume the origin is its
 *   window's first probe, so everything that works in window probes is as
 *   for a fixed volume;
 * - `window`: xyz the lattice coordinates of the window's first probe
 *   (whole numbers; 0 for a fixed volume). Slots and key probes follow from
 *   it. w: how the irradiance atlas stores E (`DdgiVolume.irradianceRange`,
 *   layout.ts `irradianceRangeOf`), 0 for half floats holding E;
 * - `fade`: xyz how wide the fade band is on each axis, in spacings
 *   (COVERAGE_FADE_SPACINGS for a fixed volume, scroll.ts's
 *   `cameraFadeSpacings` for a camera-following one); w 1 when the sampling
 *   weights have RTXGI's floors (`samplingWeightFloors`, DV-06), else 0;
 * - `rotation`: the volume's turn from its own frame into world space, a
 *   unit quaternion (x, y, z, w) about its first probe (DV-09,
 *   volume-frame.ts); (0, 0, 0, 1) for an axis-aligned volume, which every
 *   camera-following one is;
 * - `atlas`: how the volume's tiles are packed ({@link probeTile}): x 1 with
 *   the tile pool (`atlasPacking: 'tile-pool'`), 0 with a layer per row; y
 *   its first probe in the technique-wide numbering (`probeBase`, a whole
 *   number under {@link MAX_TILE_POOL_PROBES}, so exact as a float); zw
 *   unused;
 * - `validMin`, `validMax`: xyz the valid extent's low and high sides in
 *   lattice units, where coverage fades (scroll.ts), w unused. For a fixed
 *   volume its first and last probes. **Written by the GPU** for a
 *   camera-following volume (`ddgi/scroll` copies them in every frame), so
 *   the CPU writes them only when the table is new.
 */
export const VOLUME_TABLE_TEXEL = { sampling: 0, window: 4, fade: 5, rotation: 6, atlas: 7, validMin: 8, validMax: 9 } as const;
/** Texels in one row of the volume table. */
export const VOLUME_TABLE_TEXELS = 10;
/** The texels at the start of a row that the CPU keeps up to date every frame: the sampling `vec4f`s, the window, the fade, the rotation and the packing. The rest are the valid extent's. */
export const VOLUME_TABLE_CPU_TEXELS = VOLUME_TABLE_TEXEL.validMin;
export const VOLUME_TABLE_FORMAT: GPUTextureFormat = 'rgba32float';
export const VOLUME_TABLE_TEXEL_BYTES = 16;
/** Floats in one row of the volume table. */
export const VOLUME_TABLE_ROW_FLOATS = VOLUME_TABLE_TEXELS * 4;
/** Floats of the sampling `vec4f`s at the start of a row, the same as the update kernels' first four uniforms. */
export const VOLUME_SAMPLING_FLOATS = 16;

/** One volume of a technique, placed in the shared atlases. */
export interface PlacedVolume {
    /** Its place in the settings' list. */
    readonly settingsIndex: number;
    /** Its probes as the settings place them; for a camera-following volume, its window's first place, whose first probe is lattice 0 (scroll.ts). */
    readonly grid: ProbeGrid;
    readonly priority: number;
    /** It follows the camera (`follow: 'camera'`, scroll.ts). */
    readonly followsCamera: boolean;
    /**
     * With a layer per row, the atlas layer of its probe row y = 0 (it owns
     * `ny` layers from here). With the tile pool, the layer that holds its
     * first probe's tile; its tiles may start part-way into it.
     */
    readonly layerBase: number;
    /**
     * Its first probe in the technique-wide numbering: the `points` debug
     * view lists every volume's probes in table order, this volume's from
     * here on.
     */
    readonly probeBase: number;
}

/** Every volume of a technique, in priority order (its volume-table rows), and the atlas they share. */
export interface VolumePlan {
    /** Row i of the volume table is `volumes[i]`. */
    readonly volumes: readonly PlacedVolume[];
    /**
     * The shared atlas in probe tiles, as `ProbeGrid.counts` orders axes:
     * [tiles across a layer (the largest nx), layers (the sum of ny with a
     * layer per row; the probes over a layer's tiles, rounded up, with the
     * tile pool), tiles down a layer (the largest nz)]. `fieldLayout`
     * (layout.ts) sizes the textures from it.
     */
    readonly atlasCounts: readonly [number, number, number];
    /** How the volumes' tiles share the atlas ({@link probeTile}). */
    readonly atlasPacking: AtlasPacking;
    /** Probes over every volume. */
    readonly probeCount: number;
}

/** The volumes a technique's settings describe: `volumes` when given, else the one `volume`. */
export function volumeSettingsList(settings: { readonly volume: DDGIVolumeSettings; readonly volumes?: readonly DDGIVolumeSettings[] }): readonly DDGIVolumeSettings[] {
    return settings.volumes && settings.volumes.length > 0 ? settings.volumes : [settings.volume];
}

/**
 * Orders the volumes by priority (higher first; equal priorities keep the
 * settings' order), gives each its place in the shared atlas and its first
 * probe, and sizes the atlas for the packing. Throws for more than
 * {@link MAX_VOLUMES} volumes, for a tile pool of more than
 * {@link MAX_TILE_POOL_PROBES} probes, and `GILimitError` past the device's
 * array layers.
 */
export function planVolumes(settings: readonly DDGIVolumeSettings[], maxTextureArrayLayers: number, atlasPacking: AtlasPacking = 'layer-per-row'): VolumePlan {
    if (settings.length === 0) throw new Error('@pmndrs/gi: a DDGI technique needs at least one volume');
    if (settings.length > MAX_VOLUMES) throw new Error(`@pmndrs/gi: a DDGI technique takes at most ${MAX_VOLUMES} volumes, got ${settings.length}`);
    const ordered = settings
        .map((volume, settingsIndex) => ({ settingsIndex, grid: probeGrid(volume), priority: volumePriority(volume), followsCamera: volume.follow === 'camera' }))
        .sort((a, b) => b.priority - a.priority || a.settingsIndex - b.settingsIndex);
    // A layer is as large as the largest footprint, whichever the packing.
    const tilesX = Math.max(...ordered.map((volume) => volume.grid.counts[0]));
    const tilesZ = Math.max(...ordered.map((volume) => volume.grid.counts[2]));
    const layerTiles = tilesX * tilesZ;
    const tilePool = atlasPacking === 'tile-pool';
    let rowLayers = 0;
    let probeBase = 0;
    const volumes = ordered.map((volume): PlacedVolume => {
        // With the tile pool a volume starts where the one before it ended, maybe part-way into a layer.
        const layerBase = tilePool ? Math.floor(probeBase / layerTiles) : rowLayers;
        const placed = { ...volume, layerBase, probeBase };
        rowLayers += volume.grid.counts[1];
        probeBase += volume.grid.probeCount;
        return placed;
    });
    if (tilePool && probeBase > MAX_TILE_POOL_PROBES) {
        throw new Error(`@pmndrs/gi: atlasPacking 'tile-pool' takes at most ${MAX_TILE_POOL_PROBES} probes over every volume, got ${probeBase}; use 'layer-per-row' or fewer probes`);
    }
    // A layer per row: each volume's probe rows are layers of their own, so the layers add up (m3-moving.md §4.1: past 256, prepare throws).
    // The tile pool: only as many layers as the probes fill, never more than that sum.
    const layers = tilePool ? Math.ceil(probeBase / layerTiles) : rowLayers;
    if (layers > maxTextureArrayLayers) throw new GILimitError('maxTextureArrayLayers', layers, maxTextureArrayLayers);
    return { volumes, atlasCounts: [tilesX, layers, tilesZ], probeCount: probeBase, atlasPacking };
}

/** Where one probe's tiles are in the shared atlases: tile (x, z) of array layer `layer`. */
export interface ProbeTile {
    readonly x: number;
    readonly z: number;
    readonly layer: number;
}

/**
 * Where the probe in `slot` (x, y, z) of a volume keeps its tiles, as the
 * plan packs them. The CPU twin of `ddgiAtlasTile` (wgsl/sample.ts), the one
 * lookup every pass that reads or writes a tile goes through.
 * - A layer per row: tile (x, z) of layer `layerBase + y`.
 * - The tile pool: probe `i = probeBase + x + nx × (z + nz × y)` takes tile
 *   slot i, layer by layer and row by row within a layer: layer
 *   `floor(i / (W × H))`, then tile `(r mod W, floor(r / W))` for the
 *   remainder r, where W × H are a layer's tiles across and down.
 */
export function probeTile(plan: VolumePlan, volume: PlacedVolume, slot: readonly [number, number, number]): ProbeTile {
    const [x, y, z] = slot;
    if (plan.atlasPacking === 'layer-per-row') return { x, z, layer: volume.layerBase + y };
    const [tilesAcross, , tilesDown] = plan.atlasCounts;
    const [nx, , nz] = volume.grid.counts;
    const index = volume.probeBase + x + nx * (z + nz * y);
    const layerTiles = tilesAcross * tilesDown;
    const layer = Math.floor(index / layerTiles);
    const inLayer = index - layer * layerTiles;
    return { x: inLayer % tilesAcross, z: Math.floor(inLayer / tilesAcross), layer };
}

/** A probe's texel in the probe-data atlas read back whole (one texel a tile slot, layer by layer, row by row), as an index. */
export function probeDataTexelIndex(plan: VolumePlan, volume: PlacedVolume, slot: readonly [number, number, number]): number {
    const tile = probeTile(plan, volume, slot);
    const [tilesAcross, , tilesDown] = plan.atlasCounts;
    return (tile.layer * tilesDown + tile.z) * tilesAcross + tile.x;
}

/** A valid extent in lattice units (scroll.ts): its low and high sides per axis. */
export interface ValidExtent {
    readonly min: readonly [number, number, number];
    readonly max: readonly [number, number, number];
}

/** A fixed volume's fade on every axis, in spacings. */
export const FIXED_VOLUME_FADE: readonly [number, number, number] = [COVERAGE_FADE_SPACINGS, COVERAGE_FADE_SPACINGS, COVERAGE_FADE_SPACINGS];

/**
 * A volume's edge coverage at a point (the CPU twin of
 * `ddgiVolumeEdgeCoverage`, wgsl/sample.ts): 1 out to
 * {@link COVERAGE_FULL_MARGIN_SPACINGS} past its valid extent, falling to 0
 * over the next `fade` spacings on each axis (half a spacing for a fixed
 * volume), the lowest over the axes. Between 0 and 1 is the volume's fade
 * band, where the next volume in priority order fills in. The valid extent
 * is in lattice units from `grid.origin` (lattice 0); without one, it is the
 * grid's own probes, as for a fixed volume. A turned grid (DV-09) is
 * measured along its own axes.
 */
export function volumeEdgeCoverage(
    grid: ProbeGrid,
    position: readonly [number, number, number],
    extent: ValidExtent = wholeGridExtent(grid),
    fade: readonly [number, number, number] = FIXED_VOLUME_FADE,
): number {
    let coverage = 1;
    // Measured in the grid's frame, where its axes are the world's (as ddgiVolumeOutside measures).
    const inFrame = worldToFrame(grid, position);
    for (let axis = 0; axis < 3; axis++) {
        const first = grid.origin[axis] + extent.min[axis] * grid.spacing[axis];
        const last = grid.origin[axis] + extent.max[axis] * grid.spacing[axis];
        const outside = Math.max(first - inFrame[axis], inFrame[axis] - last, 0) / grid.spacing[axis];
        coverage = Math.min(coverage, Math.min(1, Math.max(0, 1 - (outside - COVERAGE_FULL_MARGIN_SPACINGS) / fade[axis])));
    }
    return coverage;
}

/** A volume's priority: its setting, or 0. Not a number counts as 0. */
export function volumePriority(volume: DDGIVolumeSettings): number {
    return Number.isFinite(volume.priority) ? (volume.priority as number) : 0;
}

/**
 * One volume's four sampling `vec4f`s (`DdgiVolume` in wgsl/sample.ts), into
 * `target` from `offset`: origin and normal bias, spacing and view bias,
 * counts and layer base, texel sizes and the atlas's tiles across and down a
 * layer. The update kernels' first four uniforms and the start of a
 * volume-table row. `origin` is the world position of the first probe (of
 * the window's first, for a camera-following volume); the grid's own by
 * default.
 */
export function writeVolumeParameters(
    target: Float32Array,
    offset: number,
    volume: PlacedVolume,
    plan: VolumePlan,
    texels: { readonly irradiance: number; readonly distance: number },
    bias: { readonly normal: number; readonly view: number },
    origin: readonly [number, number, number] = volume.grid.origin,
): void {
    const { grid, layerBase } = volume;
    target.set([...origin, bias.normal], offset);
    target.set([...grid.spacing, bias.view], offset + 4);
    target.set([...grid.counts, layerBase], offset + 8);
    target.set([texels.irradiance, texels.distance, plan.atlasCounts[0], plan.atlasCounts[2]], offset + 12);
}

/**
 * The rest of a volume-table row after the sampling `vec4f`s, into `target`
 * from `offset` (the row's start): the window's first probe in lattice units
 * and the irradiance atlas's range, the fade's width per axis, whether the
 * sampling weights have RTXGI's floors, and the valid extent
 * (VOLUME_TABLE_TEXEL), and the volume's rotation. A fixed volume: window 0,
 * fade FIXED_VOLUME_FADE, the extent its first and last probes.
 */
export function writeVolumeWindow(
    target: Float32Array,
    offset: number,
    window: readonly [number, number, number],
    fade: readonly [number, number, number],
    extent: ValidExtent,
    samplingWeightFloors: boolean,
    irradianceRange: number,
    rotation: Quaternion,
): void {
    target.set([...window, irradianceRange], offset + VOLUME_TABLE_TEXEL.window * 4);
    target.set([...fade, samplingWeightFloors ? 1 : 0], offset + VOLUME_TABLE_TEXEL.fade * 4);
    target.set(rotation, offset + VOLUME_TABLE_TEXEL.rotation * 4);
    target.set([...extent.min, 0], offset + VOLUME_TABLE_TEXEL.validMin * 4);
    target.set([...extent.max, 0], offset + VOLUME_TABLE_TEXEL.validMax * 4);
}

/** A volume-table row's packing texel (VOLUME_TABLE_TEXEL.atlas), into `target` from `offset` (the row's start). */
export function writeVolumeAtlas(target: Float32Array, offset: number, volume: PlacedVolume, plan: VolumePlan): void {
    target.set([plan.atlasPacking === 'tile-pool' ? 1 : 0, volume.probeBase, 0, 0], offset + VOLUME_TABLE_TEXEL.atlas * 4);
}

/** A fixed volume's valid extent: its first and last probes, in lattice units. */
export function wholeGridExtent(grid: ProbeGrid): ValidExtent {
    return { min: [0, 0, 0], max: [grid.counts[0] - 1, grid.counts[1] - 1, grid.counts[2] - 1] };
}

/**
 * Shares a frame's probe updates between the volumes in proportion to their
 * probe counts, so each is swept at the same rate. A volume's exact share is
 * rarely whole (Sponza-sized coarse volume of 20,000 probes and a dense one
 * of 125 at 154 probes a frame: 0.96 a frame for the small one), so each
 * volume carries the fraction it didn't get to the next frame; over frames
 * every volume gets exactly its share, however small. Each frame the whole
 * probes handed out add up to the hand-out (rounded down), the leftovers
 * going to the volumes owed the most (largest remainder).
 *
 * One volume gets the hand-out exactly as it came (fractions and Infinity
 * included), as the technique always took it. Infinity gives every volume
 * as many as it can take.
 */
export class UnitSharer {
    private readonly probeCounts: readonly number[];
    private readonly totalProbes: number;
    /** What each volume was owed but didn't get, in probes; carried to the next frame (each within ±1). */
    private readonly carried: number[];

    constructor(probeCounts: readonly number[]) {
        this.probeCounts = probeCounts;
        this.totalProbes = probeCounts.reduce((sum, count) => sum + count, 0);
        this.carried = probeCounts.map(() => 0);
    }

    share(units: number): number[] {
        const counts = this.probeCounts;
        if (counts.length === 1) return [units];
        if (units === Number.POSITIVE_INFINITY) return counts.map(() => Number.POSITIVE_INFINITY);
        if (!(units > 0) || !Number.isFinite(units) || this.totalProbes <= 0) return counts.map(() => 0);
        // What each volume is owed this frame: its exact share plus what it was owed before.
        const owed = counts.map((count, index) => (units * count) / this.totalProbes + this.carried[index]);
        const given = owed.map((amount) => Math.max(0, Math.floor(amount)));
        // The probes left over, one each to the volumes owed the largest fraction (ties: list order).
        let left = Math.floor(units) - given.reduce((sum, share) => sum + share, 0);
        const byRemainder = owed.map((amount, index) => ({ remainder: amount - given[index], index })).sort((a, b) => b.remainder - a.remainder || a.index - b.index);
        for (let next = 0; left > 0; next = (next + 1) % byRemainder.length, left--) given[byRemainder[next].index]++;
        // Rounding the owed amounts can give out one more than the hand-out; take it back from the least owed.
        for (let next = byRemainder.length - 1; left < 0; next = (next - 1 + byRemainder.length) % byRemainder.length) {
            const index = byRemainder[next].index;
            if (given[index] > 0) {
                given[index]--;
                left++;
            }
        }
        // Clamped, so a volume that can't take its share (none here; shares never exceed it) can't bank a debt for ever.
        owed.forEach((amount, index) => (this.carried[index] = Math.min(1, Math.max(-1, amount - given[index]))));
        return given;
    }
}

/**
 * Budget v2's floor for one volume of several (settings.ts,
 * `minProbesPerFrame`): every volume gets its own, so each is swept within
 * FLOOR_SWEEP_SECONDS whatever its size, and never 0 probes a frame unless
 * the floor is switched off (`minProbesPerFrame: 0`). An explicit number is
 * shared by probe count, rounded up. The device limit (twice the calibrated
 * batch) is the technique's, as with one volume.
 */
export function volumeFloorUnits(
    setting: number | 'auto',
    volume: { readonly probeCount: number; readonly maxProbesPerFrame: number },
    totalProbes: number,
    rate: { readonly framesPerSecond: number; readonly calibratedUnits: number },
): number {
    if (setting !== 'auto' && !(Number.isFinite(setting) && setting > 0)) return 0;
    const volumeSetting = setting === 'auto' ? 'auto' : Math.ceil((setting * volume.probeCount) / Math.max(1, totalProbes));
    const floor = minProbesPerFrame(volumeSetting, volume.probeCount, volume.maxProbesPerFrame, rate);
    return Math.min(volume.maxProbesPerFrame, Math.max(1, floor));
}
