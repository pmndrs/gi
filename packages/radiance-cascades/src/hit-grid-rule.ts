/**
 * Split RC's own hash grid of surface irradiance (bounce source `'hit-grid'`,
 * an experiment after pmndrs/gi#151 and #152), its rules on the CPU. The GPU
 * passes are `wgsl/hit-grid.ts`, run by `hit-grid.ts`; this file is their
 * twin, which the unit tests check (`hit-grid.test.ts`).
 *
 * **What it holds.** The quantity the network bounce learns: E, the indirect
 * irradiance arriving at a surface point with a given normal (from other
 * surfaces and the sky; not from the lamps, which the transport adds at a hit
 * by itself). At a ray's hit the bounce adds `E × albedo / π`, the light a
 * Lambertian surface sends back along the ray (`wgsl/network.ts` explains the
 * factor). No other technique runs: Split RC fills the grid from its own
 * samples.
 *
 * **Cells and keys.** A cell is a cube of world space and one of six coarse
 * normal directions (the normal's main axis and its sign). The direction is
 * in the key so that the two sides of a thin wall, and a floor and the wall
 * meeting it, never share a cell. The cube's side is `cellSize` within Split
 * RC's first level of detail and doubles with each level, as Split RC's own
 * cells do (`levelOf()` in `cells.ts`): far surfaces get large cells. Beyond
 * the last level the last level's size is kept (`hitGridLevel`). As with
 * Split RC's probes, the cube is picked from a point a quarter of a cell in
 * front of the surface (`KEY_OFFSET`), so a floor lying on a cube's face does
 * not pick the cubes on both sides from one point to the next. The offset
 * only moves where that happens: a plane three quarters of a cell past a
 * cube face (at (k + 0.75) × the size, facing the next face) is lifted onto
 * that face, and its points then split between the two cubes from one to the
 * next by rounding. Both cells are filled and both answer, each with the
 * same surface's light, so the look-up is not wrong there, only spread over
 * two cells with half the samples each.
 *
 * Cells grow with the distance from the camera, so a surface's cell changes
 * when the camera moves across a level's edge: it starts again in a cell of
 * the new size. The default `cellSize`, 0.25 m, is the size of the cascades'
 * own second-bounce probes at the default `secondaryLevelsCoarser` (two
 * levels above Split RC's default spacing of 6.25 cm), so the two bounces
 * blur light over the same distance.
 *
 * **The table.** Open addressing: a key's two hashes give its first slot and
 * a checksum the slot stores (0 means empty). A key walks at most
 * `HIT_GRID_PROBE_STEPS` slots from its first. Adding a sample first looks
 * for its checksum along the whole walk, then claims the first empty slot of
 * the walk; a walk with neither drops the sample and counts it. A full table
 * so drops samples, and never writes into another key's cell. Freed cells
 * leave holes in the walks, which is why the look-up does not stop at an
 * empty slot.
 *
 * **Filling, a frame.** Two kinds of sample, the two the network trains on:
 * - screen samples: `screenSamples` random pixels each give the irradiance
 *   Split RC just shaded there (low noise: a probe's history over many
 *   frames). A cell takes at most one a frame, the first to arrive, so a
 *   large wall does not take thousands of additions of one word a frame
 *   (NOTES 2026-11-28: such additions cost more than the rest of a pass);
 * - hit samples: each training ray from last frame's hits (`hitSamples`,
 *   `wgsl/hit-samples.ts`) gives `π ×` the light it brought back at its
 *   start, the one-ray estimate of E there (`hitSampleIrradiance`).
 *
 * **Resolve, once a frame.** A cell that got samples blends their mean into
 * its E as a running mean of at most `maxSamples` samples (`blendFrameMean`):
 * an equal-weight mean of everything so far until it holds that many, so a
 * still scene settles, then a moving average, so a light change still shows.
 * A cell without a sample for `maxAge` frames is freed.
 *
 * **Bounces.** The training rays' own hits look up the grid too, so their
 * light holds the grid's bounce there, and the samples they give carry it on:
 * a bounce more a frame. Each step multiplies by an albedo below 1, so the
 * light converges and cannot gain energy (`hit-grid.test.ts` iterates a
 * closed glowing box to its exact answer).
 */

import { hashKey, KEY_OFFSET, levelOf } from './cells.ts';
import type { Vec3 } from './directions.ts';
import type { SplitRcSettings } from './settings.ts';

/** The hit grid's settings. */
export interface SplitRcHitGridSettings {
    /** Cells of the table: a power of two. Each is `HIT_GRID_CELL_BYTES` (40) of GPU memory. */
    cells: number;
    /** Side of a cell in metres within Split RC's first level of detail; each further level doubles it. */
    cellSize: number;
    /** Samples the running mean of a cell holds at most: the larger, the steadier and the slower to follow a change. */
    maxSamples: number;
    /** Frames a cell is kept without a sample before it is freed. */
    maxAge: number;
    /** Random screen pixels whose shaded irradiance is sampled a frame. */
    screenSamples: number;
}

/**
 * The defaults. 2^18 cells are 10 MiB. The cell size is the cascades' own
 * second-bounce probes' (see the file's comment). The cap of 64 samples
 * settles a cell that gets one screen sample a frame in about 64 frames, near
 * Split RC's own history (about 33 frames at its default decay), and keeps a
 * cell that only training rays reach within a few percent of its mean. 240
 * frames is four seconds at 60 frames a second: a cell that only training
 * rays reach, at one sample in tens of frames, is not freed between two of
 * them.
 */
export const DEFAULT_SPLIT_RC_HIT_GRID: Readonly<SplitRcHitGridSettings> = Object.freeze({
    cells: 2 ** 18,
    cellSize: 0.25,
    maxSamples: 64,
    maxAge: 240,
    screenSamples: 16384,
});

/** The most cells a table may have: 2^26 cells are 2.5 GiB, more than any device binds. */
const MAX_CELLS_LOG2 = 26;

/**
 * The settings with the defaults filled in, checked.
 *
 * @throws RangeError for a setting outside its range.
 */
export function resolveHitGridSettings(partial: Partial<SplitRcHitGridSettings> = {}): SplitRcHitGridSettings {
    const settings = { ...DEFAULT_SPLIT_RC_HIT_GRID, ...definedOnly(partial) };
    const { cells, cellSize, maxSamples, maxAge, screenSamples } = settings;
    if (!Number.isInteger(cells) || cells < 1 || cells > 2 ** MAX_CELLS_LOG2 || (cells & (cells - 1)) !== 0) {
        throw new RangeError(`Split RC hitGrid.cells must be a power of two up to 2^${MAX_CELLS_LOG2}, got ${cells}`);
    }
    if (!(cellSize > 0) || !Number.isFinite(cellSize)) throw new RangeError(`Split RC hitGrid.cellSize must be a length above 0 in metres, got ${cellSize}`);
    if (!(maxSamples >= 1) || !Number.isFinite(maxSamples)) throw new RangeError(`Split RC hitGrid.maxSamples must be 1 or more, got ${maxSamples}`);
    if (!Number.isInteger(maxAge) || maxAge < 1) throw new RangeError(`Split RC hitGrid.maxAge must be a whole number of frames, 1 or more, got ${maxAge}`);
    if (!Number.isInteger(screenSamples) || screenSamples < 0) throw new RangeError(`Split RC hitGrid.screenSamples must be a whole number, 0 or more, got ${screenSamples}`);
    return settings;
}

/** Slots a key walks from its first before its sample is dropped (or its look-up misses). */
export const HIT_GRID_PROBE_STEPS = 8;

/** The coarse normal directions a key tells apart: ±x, ±y, ±z. */
export const HIT_GRID_NORMAL_BINS = 6;

/** A slot's checksum when it holds no cell. No key's checksum is 0 (`hitGridHashes`). */
export const HIT_GRID_EMPTY = 0;

/**
 * Words at the start of the grid's buffer, before the cells: what the passes
 * count in a frame, zeroed at the frame's start (`readStats()` in
 * `hit-grid.ts` reads them).
 * - `dropped`: samples that found neither their cell nor an empty slot;
 * - `born`: cells claimed this frame;
 * - `live`: cells holding a key after the frame's resolve;
 * - `freed`: cells the resolve freed this frame.
 */
export const HIT_GRID_HEADER = { dropped: 0, born: 1, live: 2, freed: 3 } as const;

export const HIT_GRID_HEADER_WORDS = Object.keys(HIT_GRID_HEADER).length;

/**
 * Words of a cell's record, from its first:
 * - `checksum`: the key's checksum, or `HIT_GRID_EMPTY`;
 * - `lastSampled`: the last frame the cell got a sample (a screen sample
 *   stamps it as it is taken, so a cell takes one a frame; the resolve
 *   stamps it for any);
 * - `frameCount`: this frame's samples;
 * - `heldSamples`: an f32, the samples the running mean holds (at most `maxSamples`);
 * - `frameSum`: three f32, this frame's samples added up;
 * - `irradiance`: three f32, the resolved E.
 */
export const HIT_GRID_CELL_WORD = { checksum: 0, lastSampled: 1, frameCount: 2, heldSamples: 3, frameSum: 4, irradiance: 7 } as const;

export const HIT_GRID_CELL_WORDS = 10;

/** Bytes of a cell: 40. */
export const HIT_GRID_CELL_BYTES = HIT_GRID_CELL_WORDS * 4;

/** Bytes of the grid's buffer for a table of `cells` cells: the header and the cells. 10 MiB at the default 2^18. */
export function hitGridBytes(cells: number): number {
    return (HIT_GRID_HEADER_WORDS + cells * HIT_GRID_CELL_WORDS) * 4;
}

/** Seeds of the two hashes of a key: different starts make them two unrelated functions. */
export const HIT_GRID_INDEX_SEED = 0x9e3779b9;
export const HIT_GRID_CHECKSUM_SEED = 0x7f4a7c15;

/**
 * The coarse direction of a normal: its main axis (the largest component;
 * on a tie the first), times two, plus one where it points the axis's
 * negative way. 0 is +x, 1 is −x, 2 is +y and so on.
 */
export function hitGridNormalBin(normal: Vec3): number {
    const magnitudes = [Math.abs(normal[0]), Math.abs(normal[1]), Math.abs(normal[2])];
    let axis = 0;
    if (magnitudes[1] > magnitudes[axis]) axis = 1;
    if (magnitudes[2] > magnitudes[axis]) axis = 2;
    return axis * 2 + (normal[axis] < 0 ? 1 : 0);
}

/** The level of detail a point's cell is sized by: Split RC's level of the point, or the last one beyond the last. */
export function hitGridLevel(settings: SplitRcSettings, position: Vec3, camera: Vec3): number {
    const level = levelOf(settings, position, camera);
    return level < 0 ? settings.levels - 1 : level;
}

/** A cell's side in metres in a level of detail. */
export function hitGridCellSize(grid: SplitRcHitGridSettings, level: number): number {
    return grid.cellSize * 2 ** level;
}

/** What names a cell: its cube in its level of detail, the level, and the normal's coarse direction. */
export interface HitGridKey {
    cell: [number, number, number];
    level: number;
    bin: number;
}

/** The cell of a surface point with a unit normal, seen from a camera at `camera`. */
export function hitGridKeyOf(settings: SplitRcSettings, grid: SplitRcHitGridSettings, position: Vec3, normal: Vec3, camera: Vec3): HitGridKey {
    const level = hitGridLevel(settings, position, camera);
    const size = hitGridCellSize(grid, level);
    // Picked from a point in front of the surface, as Split RC's cells are (KEY_OFFSET in cells.ts).
    const lifted = [0, 1, 2].map((axis) => position[axis] + normal[axis] * size * KEY_OFFSET);
    const cell = lifted.map((coordinate) => Math.floor(coordinate / size)) as [number, number, number];
    return { cell, level, bin: hitGridNormalBin(normal) };
}

/** One hash of a key: the murmur3 finalizer (`hashKey`) over its words in turn, from a seed. */
function hashChain(seed: number, key: HitGridKey): number {
    // Each coordinate's 32 bits as WGSL's bitcast<u32> gives them; the level and the bin share the last word.
    const words = [key.cell[0] >>> 0, key.cell[1] >>> 0, key.cell[2] >>> 0, ((key.level << 3) | key.bin) >>> 0];
    let hash = seed >>> 0;
    for (const word of words) hash = hashKey((hash + word) >>> 0);
    return hash;
}

/** A key's two hashes: where its walk starts (before the table's mask), and the checksum its slot holds, never 0. */
export function hitGridHashes(key: HitGridKey): { index: number; checksum: number } {
    const checksum = hashChain(HIT_GRID_CHECKSUM_SEED, key);
    return { index: hashChain(HIT_GRID_INDEX_SEED, key), checksum: checksum === HIT_GRID_EMPTY ? 1 : checksum };
}

/**
 * A cell's running mean after a frame's samples: the frame's mean is blended
 * in with the weight of its samples among those the mean then holds, at most
 * `maxSamples`. Until the cell holds that many the result is the plain mean
 * of every sample so far; after, each frame's samples weigh `count /
 * maxSamples`. A frame with more samples than the cap replaces the mean.
 */
export function blendFrameMean(irradiance: Vec3, heldSamples: number, frameSum: Vec3, frameCount: number, maxSamples: number): { irradiance: [number, number, number]; heldSamples: number } {
    if (frameCount <= 0) return { irradiance: [irradiance[0], irradiance[1], irradiance[2]], heldSamples };
    const held = Math.min(heldSamples + frameCount, maxSamples);
    const weight = Math.min(frameCount / held, 1);
    const blended = [0, 1, 2].map((channel) => irradiance[channel] + (frameSum[channel] / frameCount - irradiance[channel]) * weight) as [number, number, number];
    return { irradiance: blended, heldSamples: held };
}

/** Whether a cell last sampled at `lastSampled` is freed at `frame`: `maxAge` frames or more without a sample. Frames are 32-bit, as on the GPU. */
export function hitGridExpired(frame: number, lastSampled: number, maxAge: number): boolean {
    return (frame - lastSampled) >>> 0 >= maxAge;
}

/** What adding a sample did. */
export type HitGridAddResult = 'added' | 'dropped' | 'already sampled';

/**
 * The grid's table on the CPU, with the GPU's rules, one thread at a time:
 * for the unit tests, and for reasoning about the rules.
 */
export class HitGridTable {
    readonly checksums: Uint32Array;
    readonly lastSampled: Uint32Array;
    readonly frameCount: Uint32Array;
    readonly heldSamples: Float32Array;
    readonly frameSum: Float32Array;
    readonly irradiance: Float32Array;
    /** This frame's counts, as the header holds them. */
    readonly counts = { dropped: 0, born: 0, live: 0, freed: 0 };

    constructor(readonly settings: SplitRcHitGridSettings) {
        const cells = settings.cells;
        this.checksums = new Uint32Array(cells);
        this.lastSampled = new Uint32Array(cells);
        this.frameCount = new Uint32Array(cells);
        this.heldSamples = new Float32Array(cells);
        this.frameSum = new Float32Array(cells * 3);
        this.irradiance = new Float32Array(cells * 3);
    }

    /** The slots a key walks, in order. */
    walk(key: HitGridKey): number[] {
        const mask = this.settings.cells - 1;
        const first = hitGridHashes(key).index & mask;
        return Array.from({ length: Math.min(HIT_GRID_PROBE_STEPS, this.settings.cells) }, (_, step) => (first + step) & mask);
    }

    /** The slot holding a key's cell, or -1. Walks every step: a freed cell may have left a hole before it. */
    find(key: HitGridKey): number {
        const { checksum } = hitGridHashes(key);
        return this.walk(key).find((slot) => this.checksums[slot] === checksum) ?? -1;
    }

    /** The slot of a key's cell, claiming the first empty one of its walk when it has none; -1 when the walk is full. */
    findOrClaim(key: HitGridKey): number {
        const found = this.find(key);
        if (found >= 0) return found;
        const { checksum } = hitGridHashes(key);
        const empty = this.walk(key).find((slot) => this.checksums[slot] === HIT_GRID_EMPTY);
        if (empty === undefined) return -1;
        this.checksums[empty] = checksum;
        this.counts.born += 1;
        return empty;
    }

    /**
     * Adds a sample of E to a key's cell. A screen sample is taken only if
     * the cell has none yet this frame (`screen` true); a hit sample always.
     */
    add(key: HitGridKey, sample: Vec3, kind: 'screen' | 'hit', frame: number): HitGridAddResult {
        const slot = this.findOrClaim(key);
        if (slot < 0) {
            this.counts.dropped += 1;
            return 'dropped';
        }
        if (kind === 'screen') {
            // atomicMax on the GPU: the first screen sample of the frame finds an older stamp.
            const before = this.lastSampled[slot];
            this.lastSampled[slot] = Math.max(before, frame);
            if (before === frame) return 'already sampled';
        }
        for (let channel = 0; channel < 3; channel++) this.frameSum[slot * 3 + channel] += sample[channel];
        this.frameCount[slot] += 1;
        return 'added';
    }

    /** The frame's resolve: blends each sampled cell's mean in, frees the cells too long without one. */
    resolve(frame: number): void {
        for (let slot = 0; slot < this.settings.cells; slot++) {
            if (this.checksums[slot] === HIT_GRID_EMPTY) continue;
            const count = this.frameCount[slot];
            if (count > 0) {
                const sum: Vec3 = [this.frameSum[slot * 3], this.frameSum[slot * 3 + 1], this.frameSum[slot * 3 + 2]];
                const before: Vec3 = [this.irradiance[slot * 3], this.irradiance[slot * 3 + 1], this.irradiance[slot * 3 + 2]];
                const blended = blendFrameMean(before, this.heldSamples[slot], sum, count, this.settings.maxSamples);
                this.irradiance.set(blended.irradiance, slot * 3);
                this.heldSamples[slot] = blended.heldSamples;
                this.frameSum.fill(0, slot * 3, slot * 3 + 3);
                this.frameCount[slot] = 0;
                this.lastSampled[slot] = frame;
                this.counts.live += 1;
            } else if (hitGridExpired(frame, this.lastSampled[slot], this.settings.maxAge)) {
                this.checksums[slot] = HIT_GRID_EMPTY;
                this.lastSampled[slot] = 0;
                this.heldSamples[slot] = 0;
                this.irradiance.fill(0, slot * 3, slot * 3 + 3);
                this.counts.freed += 1;
            } else {
                this.counts.live += 1;
            }
        }
    }

    /** A key's resolved E, or null where the grid knows nothing of it (no cell, or a cell with no resolved sample yet). */
    lookup(key: HitGridKey): [number, number, number] | null {
        const slot = this.find(key);
        if (slot < 0 || !(this.heldSamples[slot] > 0)) return null;
        return [this.irradiance[slot * 3], this.irradiance[slot * 3 + 1], this.irradiance[slot * 3 + 2]];
    }

    /** Zeroes the frame's counts, as the frame's start does on the GPU. */
    startFrame(): void {
        this.counts.dropped = 0;
        this.counts.born = 0;
        this.counts.live = 0;
        this.counts.freed = 0;
    }
}

/** An object without its undefined properties, so they don't override defaults when spread. */
function definedOnly<T extends object>(values: T): Partial<T> {
    return Object.fromEntries(Object.entries(values).filter(([, value]) => value !== undefined)) as Partial<T>;
}
