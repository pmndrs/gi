/**
 * Where a surface point's probes are: its levels of detail, its cell in each
 * cascade, the 32-bit key of a cell, and the cascade a ray's hit lands in.
 * On the CPU; `wgsl/math.ts` does the same on the GPU, and the GPU page
 * `rc-split-math` checks the two against each other.
 *
 * Probes sit at cell centres, Δ(v + ½) for integer v (Eq. 4's offset grid),
 * so the nearest probe to a point is the probe of the cell that holds it
 * (`Nearest`, Algorithm 1), and a cell of cascade n+1 holds exactly eight
 * cells of cascade n.
 */

import { intervalScale, probeSpacing, type SplitRcSettings } from './settings.ts';
import type { Vec3 } from './directions.ts';

/** An empty hash-table entry. No key equals it: its level bits (31) are above the 16 levels a key may hold. */
export const EMPTY_KEY = 0xffffffff;

/** Bits of a cell coordinate in a key. */
const CELL_BITS = 9;
const CELL_MASK = (1 << CELL_BITS) - 1;
const LEVEL_SHIFT = 3 * CELL_BITS;
/** Bits a key has for the level of detail: the ones above the three coordinates. */
export const KEY_LEVEL_BITS = 32 - LEVEL_SHIFT;

/**
 * Surfaces pick their cells from a point this share of the first cascade's
 * spacing in front of them.
 *
 * Not in the paper (Algorithm 3 takes the probe nearest the surface point)
 * nor in Chandra, which quantizes the surface point itself
 * (`cache.rs:356`). The Three.js port added it. We keep it for a reason of
 * our own, measured: a surface lying on a cell face (a floor at y = 0)
 * otherwise picks the cell on either side from one point to the next, and
 * makes probes in both. On `rc-split-solver` with the second bounce on,
 * whose hits land on walls that lie on faces, the light came out as close
 * to the exact answer either way, with 313 and 621 first-cascade probes
 * with the offset against 505 and 1,024 without.
 */
export const KEY_OFFSET = 0.25;

function chebyshevDistance(a: Vec3, b: Vec3): number {
    return Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[2] - b[2]));
}

/**
 * The continuous level of detail of a position: how many times its Chebyshev
 * distance to the camera has doubled past `levelDistance` (section 4.1). The
 * paper uses Chebyshev distance because the probes are grid-aligned.
 * `bias` adds octaves, coarsening every level.
 */
export function levelIndex(settings: SplitRcSettings, position: Vec3, camera: Vec3, bias = 0): number {
    return Math.log2(Math.max(chebyshevDistance(position, camera) / settings.levelDistance, 1e-6)) + bias;
}

/** A cascade's pool counts as nearly full from this share of its probes, and the levels coarsen. */
export const LEVEL_BIAS_FULL = 0.85;
/** The share of a pool the coarsening aims for. */
export const LEVEL_BIAS_TARGET = 0.75;
/** Below this share of every pool the levels move back towards the settings'. */
export const LEVEL_BIAS_ROOMY = 0.7;
/** The least the bias rises in a frame with a nearly full pool, in octaves. */
export const LEVEL_BIAS_LEAST_RISE = 0.05;
/** How much the bias falls in a frame with room, in octaves: slowly, so one burst of probes does not make it swing. */
export const LEVEL_BIAS_FALL = 0.01;

/**
 * The next frame's level-of-detail bias, in octaves, from this frame's and
 * from how full the fullest cascade's pool was (`adaptiveLevels` in
 * `settings.ts`). `fullness` is the probes a cascade wanted, the ones it
 * had and the ones it had no slot for, over its capacity, so it passes 1
 * when probes went missing.
 *
 * A level of detail has about a quarter of the probes of the one before.
 * The bias rises by half of the octaves that would bring the pool down to
 * `LEVEL_BIAS_TARGET`, and at least `LEVEL_BIAS_LEAST_RISE`; half, because
 * the probes that are already alive stay for a while and the count answers
 * late. These are the Three.js port's numbers (`_adaptLOD()`), kept so the
 * two can be compared like for like.
 */
export function nextLevelBias(settings: SplitRcSettings, bias: number, fullness: number): number {
    if (fullness > LEVEL_BIAS_FULL) {
        const rise = Math.max(Math.log2(fullness / LEVEL_BIAS_TARGET) / 4, LEVEL_BIAS_LEAST_RISE);
        // Past the last level nothing has a probe, so the bias stops one level short of it.
        return Math.min(bias + rise, settings.levels - 1);
    }
    if (fullness < LEVEL_BIAS_ROOMY) return Math.max(bias - LEVEL_BIAS_FALL, 0);
    return bias;
}

/**
 * The level of detail of a position, or -1 beyond the last (`estimate_lod()`
 * in Chandra, `cache.rs:297`). Where a position blends two levels, this is
 * the finer one.
 */
export function levelOf(settings: SplitRcSettings, position: Vec3, camera: Vec3, bias = 0): number {
    const level = Math.ceil(Math.max(levelIndex(settings, position, camera, bias), 0));
    return level >= settings.levels ? -1 : level;
}

/**
 * The level of detail of the second-bounce probe at a ray's hit (section 6,
 * "Multibounce"; `estimate_lod_secondary()` in Chandra), or -1 for a hit
 * beyond the last level, which gets none: `secondaryLevelsCoarser` levels
 * coarser than the hit's own (the setting's default 2 is the paper's and
 * Chandra's).
 *
 * Chandra's levels have no end. Ours do, so a hit in the last few takes
 * the last level instead of one that doesn't exist: with few levels,
 * dropping the bounce there would cut the bounced light off at a distance.
 */
export function secondaryLevel(settings: SplitRcSettings, position: Vec3, camera: Vec3, bias = 0): number {
    const own = levelOf(settings, position, camera, bias);
    return own < 0 ? -1 : Math.min(own + settings.secondaryLevelsCoarser, settings.levels - 1);
}

export interface LevelWeight {
    level: number;
    weight: number;
}

/**
 * The one or two levels of detail a position uses, with their blend weights
 * (`iter_lods()` in Chandra, `cache.rs:313`).
 *
 * Level L covers distances from levelDistance·2^(L-1) to levelDistance·2^L.
 * Over the last log2(blendingRadius) octaves of that range the weight of
 * level L falls from 1 to 0 and level L+1 takes the rest, which hides the
 * seam between levels (section 4.1). A weight of 0 means the level is unused.
 */
export function levelsOf(settings: SplitRcSettings, position: Vec3, camera: Vec3, bias = 0): [LevelWeight, LevelWeight] {
    // Chandra clamps at -0.9 so that everything inside the first level's
    // distance resolves to level 0 with full weight.
    const index = Math.max(levelIndex(settings, position, camera, bias), -0.9);
    // Adding 0 turns the -0 that Math.ceil gives for (-1, 0) into 0.
    const lower = Math.ceil(index) + 0;
    const valid = lower >= 0 && lower < settings.levels;
    const octavesToNextLevel = lower - index;
    const blendingOctaves = Math.max(Math.log2(settings.blendingRadius), 1e-3);
    const finer = Math.min(Math.max(octavesToNextLevel / blendingOctaves, 0), 1);
    return [
        { level: lower, weight: valid ? finer : 0 },
        { level: lower + 1, weight: valid && lower + 1 < settings.levels ? 1 - finer : 0 },
    ];
}

/**
 * The level a pixel's ray is counted and drawn in: the finer of the levels
 * the pixel has a probe in, or -1 with none. The ray is deposited into the
 * probes of both.
 *
 * This is Chandra's `estimate_lod()` (`trace.rs:165`) everywhere except
 * exactly on a level's edge. There the finer level's weight is 0, so no
 * probe was asked for in it, and the ray is drawn in the coarser level. An
 * axis-aligned wall at a power-of-two distance from the camera lies on such
 * an edge as a whole; without this it would trace no rays at all.
 */
export function rayLevel(levels: readonly [LevelWeight, LevelWeight]): number {
    const [finer, coarser] = levels;
    if (finer.weight > 0) return finer.level;
    return coarser.weight > 0 ? coarser.level : -1;
}

/** The cell of a position in a cascade and level of detail. */
export function cellOf(settings: SplitRcSettings, position: Vec3, level: number, cascade: number): [number, number, number] {
    const spacing = probeSpacing(settings, level, cascade);
    return [Math.floor(position[0] / spacing), Math.floor(position[1] / spacing), Math.floor(position[2] / spacing)];
}

/** The cell of a surface in a cascade and level of detail, picked from a point in front of it, see `KEY_OFFSET`. */
export function surfaceCell(settings: SplitRcSettings, position: Vec3, normal: Vec3, level: number, cascade: number): [number, number, number] {
    const offset = probeSpacing(settings, level, 0) * KEY_OFFSET;
    return cellOf(settings, [position[0] + normal[0] * offset, position[1] + normal[1] * offset, position[2] + normal[2] * offset], level, cascade);
}

/** The cell of the next cascade that holds a cell: each coordinate halved, rounding down. */
export function parentCell(cell: Vec3): [number, number, number] {
    return [Math.floor(cell[0] / 2), Math.floor(cell[1] / 2), Math.floor(cell[2] / 2)];
}

/** World position of a cell's probe: the cell's centre. */
export function probePosition(settings: SplitRcSettings, cell: Vec3, level: number, cascade: number): [number, number, number] {
    const spacing = probeSpacing(settings, level, cascade);
    return [(cell[0] + 0.5) * spacing, (cell[1] + 0.5) * spacing, (cell[2] + 0.5) * spacing];
}

/**
 * The 32-bit key of a cell in a level of detail: 9 bits per coordinate
 * (the coordinate modulo 512) and the level above them.
 *
 * Chandra packs 18 bits per axis into a 64-bit key (`cache.rs:14`). WGSL
 * atomics are 32-bit, so the key is too, as in the Three.js port. Nine bits
 * are enough because a level only holds cells within its distance of the
 * camera: at most `MAX_LEVEL_SPAN_CELLS` across, checked in `settings.ts`.
 * Each cascade has its own table, so the cascade is not part of the key.
 */
export function keyOf(cell: Vec3, level: number): number {
    const packed = (cell[0] & CELL_MASK) | ((cell[1] & CELL_MASK) << CELL_BITS) | ((cell[2] & CELL_MASK) << (2 * CELL_BITS)) | (level << LEVEL_SHIFT);
    return packed >>> 0;
}

/** The cell and level of a key: of the cells with those coordinates modulo 512, the one nearest the camera's cell. */
export function decodeKey(settings: SplitRcSettings, key: number, camera: Vec3, cascade: number): { cell: [number, number, number]; level: number } {
    const level = key >>> LEVEL_SHIFT;
    const cameraCell = cellOf(settings, camera, level, cascade);
    const half = 1 << (CELL_BITS - 1);
    const nearest = (axis: number) => {
        const wrapped = (key >>> (axis * CELL_BITS)) & CELL_MASK;
        return cameraCell[axis] + (((wrapped - cameraCell[axis] + half) & CELL_MASK) - half);
    };
    return { cell: [nearest(0), nearest(1), nearest(2)], level };
}

/** Bucket hash of a key (the murmur3 finalizer, as in the Three.js port). The table index is this modulo the table size. */
export function hashKey(key: number): number {
    let h = key >>> 0;
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
    return (h ^ (h >>> 16)) >>> 0;
}

/**
 * Far ends of the cascades' intervals in a level of detail: tₙ = t₀·lⁿ with
 * t₀ the first cascade's spacing times `intervalScale()` (Eq. 4). The last
 * cascade has no far end and is left out.
 *
 * Worked out step by step in 32-bit floats, as the shader does, so the CPU
 * and every GPU agree on which side of an end a hit lies. `intervalEnd()` in
 * `settings.ts` gives the same lengths to within a rounding step.
 */
export function intervalEnds(settings: SplitRcSettings, level: number): number[] {
    const ends: number[] = [];
    let end = Math.fround(Math.fround(probeSpacing(settings, level, 0)) * Math.fround(intervalScale(settings)));
    for (let cascade = 0; cascade < settings.cascades - 1; cascade++) {
        ends.push(end);
        end = Math.fround(end * Math.fround(settings.lengthScale));
    }
    return ends;
}

/**
 * The cascade whose interval holds a ray's hit distance, in a level of
 * detail: tₙ₋₁ < distance ≤ tₙ (section 5). The last cascade has no far end,
 * and takes sky misses (a negative distance). `compute_deposit_ray()` in
 * Chandra (`trace.rs:276`).
 *
 * Chandra and the port take a logarithm of the distance and round it up. We
 * compare the distance with the ends themselves: a hit exactly at an end
 * then lands in one known cascade, where a logarithm of an exact power is a
 * rounding step off on some GPUs.
 */
export function cascadeOfDistance(settings: SplitRcSettings, level: number, distance: number): number {
    const last = settings.cascades - 1;
    if (distance < 0) return last;
    let cascade = 0;
    for (const end of intervalEnds(settings, level)) {
        if (distance <= end) break;
        cascade += 1;
    }
    return cascade;
}

/**
 * What a ray adds to a cascade's direction, given the cascade its hit landed
 * in (section 5, `deposit_split()` in Chandra, `rc.rs:419`):
 * - a nearer cascade saw nothing in its interval: no radiance, and the ray passed;
 * - the hit's cascade takes the hit's radiance, and the ray stopped;
 * - a farther cascade learns nothing, since the ray never reached its interval.
 */
export function depositFor(cascade: number, hitCascade: number): 'passed' | 'radiance' | 'nothing' {
    if (cascade < hitCascade) return 'passed';
    return cascade === hitCascade ? 'radiance' : 'nothing';
}
