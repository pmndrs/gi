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
 * own second-bounce probes (`SECONDARY_LEVELS_COARSER` levels above Split
 * RC's default spacing of 6.25 cm), so the two bounces blur light over the
 * same distance.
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
 * **Reacting to scene changes** (`changeKeptSamples`, off by default). The cap
 * is the only thing that lets a cell follow a change, and a long cap follows
 * slowly (a lamp step: 186 frames to 90% at 64, PROGRESS 2026-12-01). With
 * the setting on, the resolve of a frame with change events (the boxes the
 * history's response reads, `SplitRcChanges`) cuts the held samples of every
 * cell a box may touch to at most that many: its mean stays what it was but
 * weighs as little as that many samples against the frame's, so the cell
 * follows the new light at once while every other cell keeps its long mean.
 * Which cells a box touches is `hitGridCellTouchedByBox`: a cell holds the
 * light arriving at a surface from the whole half space in front of it, so
 * a box counts wherever it is in front of the cell, at any distance. A
 * light's box is everything it reaches, so the cells that see anything the
 * light lit are cut too, not only those inside its reach. To test a cell the
 * resolve needs its place, which the key's hashes do not give back: the
 * record keeps its cube, level and normal direction (`place`, two words,
 * `hitGridPackPlace`).
 *
 * **Seeding new probes** (`newProbeSeedRays`, off by default, pmndrs/gi#153).
 * A probe exists only where the screen shows a surface, so an area the
 * camera has just turned to has only new probes, whose directions start
 * empty. The grid often knows the light there already: the training rays
 * reach surfaces the camera never saw. With the setting on, a pass after the
 * history's ageing looks the grid up at each new probe's place
 * (`hitGridSeedPoints`) and starts every direction with that many rays'
 * worth of E / π (`seedRadiance`, `seedBin`): even light that gives the
 * surface the grid's irradiance. The shape of the light over the half space
 * is lost; the probe's own rays bring it back as they arrive.
 *
 * **Bounces.** The training rays' own hits look up the grid too, so their
 * light holds the grid's bounce there, and the samples they give carry it on:
 * a bounce more a frame. Each step multiplies by an albedo below 1, so the
 * light converges and cannot gain energy (`hit-grid.test.ts` iterates a
 * closed glowing box to its exact answer).
 */

import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import { hashKey, KEY_OFFSET, levelOf } from './cells.ts';
import type { Vec3 } from './directions.ts';
import { NO_SPLIT_RC_CHANGES, type BinSums, type SplitRcChanges } from './history.ts';
import type { SplitRcSettings } from './settings.ts';

/** The hit grid's settings. */
export interface SplitRcHitGridSettings {
    /** Cells of the table: a power of two. Each is `HIT_GRID_CELL_BYTES` (48) of GPU memory. */
    cells: number;
    /** Side of a cell in metres within Split RC's first level of detail; each further level doubles it. */
    cellSize: number;
    /** Samples the running mean of a cell holds at most: the larger, the steadier and the slower to follow a change. */
    maxSamples: number;
    /** Frames a cell is kept without a sample before it is freed. */
    maxAge: number;
    /** Random screen pixels whose shaded irradiance is sampled a frame. */
    screenSamples: number;
    /**
     * The response to scene changes, or null for none (the default): in a
     * frame with change events, a cell a change box may touch
     * (`hitGridCellTouchedByBox`) keeps at most this many samples' worth of
     * its running mean, so the frame's samples outweigh the old light at
     * once. Its mean is unchanged; only its weight is cut. 0 forgets such a
     * cell outright (the look-up then knows nothing there until its next
     * sample). The grid's twin of the history's `changeKeptRays`.
     */
    changeKeptSamples: number | null;
    /**
     * Seeding a new probe from the grid (pmndrs/gi#153), or null for none (the
     * default): a probe new in its slot starts each direction with this many
     * rays' worth of the grid's light at its place (`seedRadiance`) instead of
     * empty, so an area the camera just turned to does not start dark. Its
     * own rays then outweigh the seed as they arrive.
     */
    newProbeSeedRays: number | null;
}

/**
 * The defaults. 2^18 cells are 12 MiB. The cell size is the cascades' own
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
    changeKeptSamples: null,
    newProbeSeedRays: null,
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
    const { cells, cellSize, maxSamples, maxAge, screenSamples, changeKeptSamples, newProbeSeedRays } = settings;
    if (!Number.isInteger(cells) || cells < 1 || cells > 2 ** MAX_CELLS_LOG2 || (cells & (cells - 1)) !== 0) {
        throw new RangeError(`Split RC hitGrid.cells must be a power of two up to 2^${MAX_CELLS_LOG2}, got ${cells}`);
    }
    if (!(cellSize > 0) || !Number.isFinite(cellSize)) throw new RangeError(`Split RC hitGrid.cellSize must be a length above 0 in metres, got ${cellSize}`);
    if (!(maxSamples >= 1) || !Number.isFinite(maxSamples)) throw new RangeError(`Split RC hitGrid.maxSamples must be 1 or more, got ${maxSamples}`);
    if (!Number.isInteger(maxAge) || maxAge < 1) throw new RangeError(`Split RC hitGrid.maxAge must be a whole number of frames, 1 or more, got ${maxAge}`);
    if (!Number.isInteger(screenSamples) || screenSamples < 0) throw new RangeError(`Split RC hitGrid.screenSamples must be a whole number, 0 or more, got ${screenSamples}`);
    if (changeKeptSamples !== null && !(changeKeptSamples >= 0 && Number.isFinite(changeKeptSamples))) {
        throw new RangeError(`Split RC hitGrid.changeKeptSamples must be null (no response to changes) or 0 or more, got ${changeKeptSamples}`);
    }
    if (newProbeSeedRays !== null && !(newProbeSeedRays > 0 && Number.isFinite(newProbeSeedRays))) {
        throw new RangeError(`Split RC hitGrid.newProbeSeedRays must be null (no seeding) or above 0, got ${newProbeSeedRays}`);
    }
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
 * - `irradiance`: three f32, the resolved E;
 * - `place`: two words, the key's cube, level and normal direction, written
 *   by the sample that claims the cell (`hitGridPackPlace`), so the resolve
 *   can tell which cells a change box touches.
 */
export const HIT_GRID_CELL_WORD = { checksum: 0, lastSampled: 1, frameCount: 2, heldSamples: 3, frameSum: 4, irradiance: 7, place: 10 } as const;

export const HIT_GRID_CELL_WORDS = 12;

/** Bytes of a cell: 48. */
export const HIT_GRID_CELL_BYTES = HIT_GRID_CELL_WORDS * 4;

/** Bytes of the grid's buffer for a table of `cells` cells: the header and the cells. 12 MiB at the default 2^18. */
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

// ---------------------------------------------------------------------------
// A cell's place, and which cells a change touches
// ---------------------------------------------------------------------------

/**
 * Bits of a packed place a cube coordinate keeps: its low 16. A coordinate is
 * read back as the one with those bits nearest the camera's cube in the same
 * level (`hitGridUnpackPlace`), which is right while the cell is within 2^15
 * cubes of the camera: 8 km at 25 cm, more in the coarser levels. A cell is
 * filled only from points in its own level, so near the camera's distance
 * for it, and is freed `maxAge` frames after its last sample: no cell lives
 * that far from the camera.
 */
export const HIT_GRID_PLACE_COORDINATE_BITS = 16;

const PLACE_COORDINATE_MASK = (1 << HIT_GRID_PLACE_COORDINATE_BITS) - 1;
const PLACE_COORDINATE_HALF = 1 << (HIT_GRID_PLACE_COORDINATE_BITS - 1);

/**
 * A key's place in the two `place` words of its cell: the cube's x and y in
 * the first (16 bits each, x low), its z and the key's last hash word
 * (`level << 3 | bin`, as `hashChain` reads it) in the second.
 */
export function hitGridPackPlace(key: HitGridKey): [number, number] {
    const [x, y, z] = key.cell;
    const low = ((x & PLACE_COORDINATE_MASK) | ((y & PLACE_COORDINATE_MASK) << HIT_GRID_PLACE_COORDINATE_BITS)) >>> 0;
    const high = ((z & PLACE_COORDINATE_MASK) | (((key.level << 3) | key.bin) << HIT_GRID_PLACE_COORDINATE_BITS)) >>> 0;
    return [low, high];
}

/** The coordinate whose low 16 bits are `stored`'s, nearest to `near`. */
function unwrapCoordinate(stored: number, near: number): number {
    const difference = (stored - near) & PLACE_COORDINATE_MASK;
    return near + (difference >= PLACE_COORDINATE_HALF ? difference - (PLACE_COORDINATE_MASK + 1) : difference);
}

/** The key a cell's two `place` words hold, its cube read back near the camera's cube in its level ({@link HIT_GRID_PLACE_COORDINATE_BITS}). */
export function hitGridUnpackPlace(place: readonly [number, number], grid: SplitRcHitGridSettings, camera: Vec3): HitGridKey {
    const levelAndBin = place[1] >>> HIT_GRID_PLACE_COORDINATE_BITS;
    const level = levelAndBin >>> 3;
    const size = hitGridCellSize(grid, level);
    const stored = [place[0] & PLACE_COORDINATE_MASK, place[0] >>> HIT_GRID_PLACE_COORDINATE_BITS, place[1] & PLACE_COORDINATE_MASK];
    const cell = [0, 1, 2].map((axis) => unwrapCoordinate(stored[axis], Math.floor(camera[axis] / size))) as [number, number, number];
    return { cell, level, bin: levelAndBin & 7 };
}

/**
 * The widest angle from a normal direction's axis (`hitGridNormalBin`) at
 * which a surface of that cell still gathers light: a right angle from its
 * normal, plus how far the normal can lean from the axis. A normal's main
 * component is the largest of three, so at least 1/√3 of its length, and it
 * leans at most acos(1/√3) = 54.7° from its axis: 144.7° in all. Only a cone
 * of 35.3° straight behind the surface is out of its reach.
 */
export const HIT_GRID_GATHER_HALF_ANGLE = Math.PI / 2 + Math.acos(1 / Math.sqrt(3));

/** The unit axis of a normal direction (`hitGridNormalBin`): +x for 0, −x for 1, +y for 2 and so on. */
export function hitGridBinAxis(bin: number): Vec3 {
    const axis: [number, number, number] = [0, 0, 0];
    axis[bin >> 1] = (bin & 1) === 1 ? -1 : 1;
    return axis;
}

/**
 * Whether a change in a box may change a cell's light, that is whether the
 * box may lie in front of a surface the cell holds. A cell holds the
 * irradiance arriving at its surfaces from their whole half space, at any
 * distance, so that is the test. It is the history's (`spanCrossesBox` in
 * `history.ts`) with one cone for the whole cell, `HIT_GRID_GATHER_HALF_ANGLE`
 * wide, and no interval. Spheres again: the cell's surfaces lie within its
 * cube moved back along their normal by at most the key's lift (`KEY_OFFSET`
 * of the cube's side), so within `(√3/2 + KEY_OFFSET) × side` of the cube's
 * centre, and that radius widens the box's sphere (half its diagonal) as the
 * history widens it by a probe's origin spread. With c the box's centre, R
 * the widened radius, v = c − the cube's centre and d = |v|, the box counts
 * when d ≤ R, or when the angle between v and the bin's axis is at most the
 * gather angle plus asin(R / d).
 *
 * It says yes more often than it must: the spheres are larger than the box
 * and the cube, and the cone takes every normal of the bin at once; in a
 * room, a box inside the room touches every cell of it. What it does not
 * see: a surface outside every box whose light changed because something
 * moved (a shadow that falls far from the object's box). A light's box is
 * everything it reaches (the platform's `influenceRadius`), so what a lamp
 * lit is inside it, and every cell that sees any of that is cut; light the
 * lamp sent on by a bounce past its reach is not.
 */
export function hitGridCellTouchedByBox(key: HitGridKey, grid: SplitRcHitGridSettings, box: Aabb): boolean {
    const size = hitGridCellSize(grid, key.level);
    const cellCentre = key.cell.map((coordinate) => (coordinate + 0.5) * size);
    const boxCentre = [0, 1, 2].map((axis) => (box.min[axis] + box.max[axis]) / 2);
    const radius = Math.hypot(box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]) / 2 + (Math.sqrt(3) / 2 + KEY_OFFSET) * size;
    const towards = [0, 1, 2].map((axis) => boxCentre[axis] - cellCentre[axis]);
    const distance = Math.hypot(towards[0], towards[1], towards[2]);
    if (distance <= radius) return true;
    const widest = HIT_GRID_GATHER_HALF_ANGLE + Math.asin(Math.min(1, radius / distance));
    if (widest >= Math.PI) return true;
    const axis = hitGridBinAxis(key.bin);
    const cosine = (towards[0] * axis[0] + towards[1] * axis[1] + towards[2] * axis[2]) / distance;
    return cosine >= Math.cos(widest);
}

/** Whether a frame's changes may change a cell's light: always with a change that has no bounds. */
export function hitGridCellTouchedByChanges(key: HitGridKey, grid: SplitRcHitGridSettings, changes: SplitRcChanges): boolean {
    return changes.everywhere || changes.boxes.some((box) => hitGridCellTouchedByBox(key, grid, box));
}

/**
 * A cell's held samples after a change touched it: at most `keptSamples`.
 * Its mean is kept; it only weighs less against the samples to come. Within
 * a resolve the cut comes first, then the frame's samples are blended in
 * (`blendFrameMean`), so they count in full, as the history shortens a
 * direction before the frame's rays are added (`shortenBin` in `history.ts`).
 */
export function cutHeldSamples(heldSamples: number, keptSamples: number): number {
    return Math.min(heldSamples, keptSamples);
}

// ---------------------------------------------------------------------------
// Seeding a new probe from the grid (pmndrs/gi#153)
// ---------------------------------------------------------------------------

/**
 * Where a new probe looks for the grid's cell of one normal direction: its
 * centre, then half a cube behind it and half a cube ahead along the
 * direction's axis, the first found wins. A probe's centre is not on the
 * surface that asked for it: it is the centre of the cell holding a point
 * just in front of the surface (`surfaceCell()` in `cells.ts`), up to half
 * the cascade's spacing from it along the normal, while the grid's cube is
 * picked a quarter of a cube in front of the surface (`hitGridKeyOf`). So the
 * surface's cube is the centre's, or the one behind or ahead of it. Within a
 * cascade whose cells are no larger than the grid's cubes (the first three
 * at the defaults) the three tries find it but for a few surfaces on a
 * cube's edge (`hit-grid.test.ts` counts them); a larger cell's centre can
 * be anywhere in it, and its probe mostly finds nothing.
 */
export function hitGridSeedPoints(probe: Vec3, bin: number, cubeSide: number): Vec3[] {
    const axis = hitGridBinAxis(bin);
    const along = (step: number): Vec3 => [probe[0] + axis[0] * step, probe[1] + axis[1] * step, probe[2] + axis[2] * step];
    return [along(0), along(-cubeSide / 2), along(cubeSide / 2)];
}

/**
 * The radiance a new probe's direction starts with, from the irradiance E of
 * the cells it found, one for each normal direction (null where none): E / π
 * of the cell whose normal direction is the probe direction's own, else of
 * the mean of those found; null where it found none.
 *
 * Why E / π: the grid holds irradiance at a surface, and a probe direction
 * needs radiance. Light that arrives evenly from every direction at radiance
 * L gives E = πL, so E / π is the even light that would give the surface's
 * irradiance. Seeding every direction of the probe with it makes the probe
 * shade that surface with exactly the grid's E (`hit-grid.test.ts`), and the
 * shape of the light over its half space is lost: a bright window to one
 * side reads as an even glow. Using the cell of the direction's own normal
 * keeps a little of the shape where a probe holds several surfaces (a floor
 * and a wall meeting it: light from above is the floor's, from the side the
 * wall's).
 */
export function seedRadiance(found: ReadonlyArray<Vec3 | null>, direction: Vec3): [number, number, number] | null {
    const own = found[hitGridNormalBin(direction)];
    if (own) return [own[0] / Math.PI, own[1] / Math.PI, own[2] / Math.PI];
    const known = found.filter((irradiance): irradiance is Vec3 => irradiance !== null);
    if (known.length === 0) return null;
    const mean = [0, 1, 2].map((channel) => known.reduce((sum, irradiance) => sum + irradiance[channel], 0) / known.length);
    return [mean[0] / Math.PI, mean[1] / Math.PI, mean[2] / Math.PI];
}

/**
 * The sums a new probe's direction starts with: `seedRays` rays that ended
 * inside its interval with the seed's radiance, none passed (empty where
 * there is no seed, as without seeding). An interval that stops every ray
 * hides what lies beyond it, so until its own rays arrive the direction
 * reads the seed whatever the cascades above it hold, and a newly shown
 * area does not start dark for want of light from beyond. Its own rays then
 * blend in as rays always do, each counting one against the seed's
 * `seedRays`; with `seedRays` at the history's `heldRays` or below, the seed
 * is held until they arrive (`ageBin` in `history.ts`).
 */
export function seedBin(radiance: Vec3 | null, seedRays: number): BinSums {
    if (!radiance) return { radiance: [0, 0, 0], passed: 0, rays: 0 };
    return { radiance: [radiance[0] * seedRays, radiance[1] * seedRays, radiance[2] * seedRays], passed: 0, rays: seedRays };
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
    /** Two words a cell: its key's place (`hitGridPackPlace`). */
    readonly place: Uint32Array;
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
        this.place = new Uint32Array(cells * 2);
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
        this.place.set(hitGridPackPlace(key), empty * 2);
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

    /** A cell's key, read back from its place near the camera (`hitGridUnpackPlace`). */
    keyAt(slot: number, camera: Vec3): HitGridKey {
        return hitGridUnpackPlace([this.place[slot * 2], this.place[slot * 2 + 1]], this.settings, camera);
    }

    /**
     * The frame's resolve: with the response to changes on and changes this
     * frame, first cuts the held samples of the cells they touch
     * (`cutHeldSamples`); then blends each sampled cell's mean in, and frees
     * the cells too long without one. `camera` places the cells' cubes
     * (`hitGridUnpackPlace`).
     */
    resolve(frame: number, changes: SplitRcChanges = NO_SPLIT_RC_CHANGES, camera: Vec3 = [0, 0, 0]): void {
        const kept = this.settings.changeKeptSamples;
        const frameHasChanges = changes.everywhere || changes.boxes.length > 0;
        for (let slot = 0; slot < this.settings.cells; slot++) {
            if (this.checksums[slot] === HIT_GRID_EMPTY) continue;
            if (kept !== null && frameHasChanges && hitGridCellTouchedByChanges(this.keyAt(slot, camera), this.settings, changes)) {
                this.heldSamples[slot] = cutHeldSamples(this.heldSamples[slot], kept);
            }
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
                this.place.fill(0, slot * 2, slot * 2 + 2);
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
