/**
 * The Split RC math in WGSL: the settings as constants, and the same
 * functions as `settings.ts`, `directions.ts`, `cells.ts` and `sequence.ts`,
 * one for one and under the same names with a `splitRc` prefix.
 *
 * The CPU files carry the explanations and the paper references. The GPU
 * page `rc-split-math` runs every function here on a few thousand inputs and
 * compares it with its CPU twin.
 */

import { KEY_OFFSET } from '../cells.ts';
import { DIAGONAL_FRAME_AXES, type DirectionFrame } from '../directions.ts';
import { R2_INCREMENT } from '../sequence.ts';
import { intervalScale, type SplitRcSettings } from '../settings.ts';

/** A float literal WGSL accepts for any finite number (`50` becomes `50.0`, `1e-3` stays). */
export function wgslFloat(value: number): string {
    if (!Number.isFinite(value)) throw new RangeError(`${value} can't be written as a WGSL float`);
    const text = String(value);
    return /[.e]/.test(text) ? text : `${text}.0`;
}

/**
 * A float literal that is exactly the 32-bit float nearest `value`. The
 * shortest text that gives back that float's own double, so the shader's
 * 32-bit float is exact and no compiler has to round it (WGSL lets a
 * compiler round an inexact literal either way).
 */
export function wgslFloat32(value: number): string {
    return wgslFloat(Math.fround(value));
}

/** A WGSL array constant of unsigned integers. */
export function wgslUintArray(values: readonly number[]): string {
    return `array<u32, ${values.length}>(${values.map((value) => `${value}u`).join(', ')})`;
}

/** The settings as WGSL constants. A change of settings means new shaders. */
export function splitRcSettingsWgsl(settings: SplitRcSettings): string {
    return /* wgsl */ `
const SPLIT_RC_SPACING = ${wgslFloat(settings.spacing)};
const SPLIT_RC_CASCADES = ${settings.cascades}u;
const SPLIT_RC_DIRECTIONS = ${settings.directions}u;
const SPLIT_RC_LENGTH_SCALE = ${wgslFloat(settings.lengthScale)};
const SPLIT_RC_LEVEL_DISTANCE = ${wgslFloat(settings.levelDistance)};
const SPLIT_RC_LEVELS = ${settings.levels};
// log2(blendingRadius): the octaves over which a level of detail blends into the next.
const SPLIT_RC_BLENDING_OCTAVES = ${wgslFloat(Math.max(Math.log2(settings.blendingRadius), 1e-3))};
// The first cascade's ray length over its probe spacing (intervalScale() in settings.ts).
const SPLIT_RC_INTERVAL_SCALE = ${wgslFloat(intervalScale(settings))};
const SPLIT_RC_KEY_OFFSET = ${wgslFloat(KEY_OFFSET)};
// Levels of detail a second-bounce probe is coarser than its surface's own (secondaryLevelsCoarser in settings.ts).
const SPLIT_RC_SECONDARY_LEVELS_COARSER = ${settings.secondaryLevelsCoarser};
// Whether the levels of detail coarsen while a pool of probes is nearly full (adaptiveLevels in settings.ts).
const SPLIT_RC_ADAPTIVE_LEVELS = ${settings.adaptiveLevels};
// Whether a hit with no second-bounce probe reads the screen's probes there (bounceFromScreenProbes in settings.ts).
const SPLIT_RC_BOUNCE_FROM_SCREEN_PROBES = ${settings.bounceFromScreenProbes};
`;
}

/**
 * The direction layout's functions that depend on its frame (`DirectionFrame` in
 * `directions.ts`): encoding a direction, decoding a point, and drawing a ray's
 * line. The world frame's are the paper's, as they always were, so its shaders
 * are the same text as before the frame was a setting. The diagonal frame's
 * turn every direction into the layout's coordinates first, and every point's
 * direction back out of them; nothing else in any shader changes, since every
 * other function reaches the layout through these three.
 */
function directionLayoutWgsl(frame: DirectionFrame): { encodeDecode: string; projectLine: string } {
    if (frame === 'world') {
        return {
            encodeDecode: /* wgsl */ `
fn splitRcEncodeDirection(direction: vec3f) -> vec2f {
    return vec2f(fract(atan2(direction.y, direction.x) / SPLIT_RC_TWO_PI), (direction.z + 1.0) * 0.5);
}

fn splitRcDecodeDirection(point: vec2f) -> vec3f {
    let phi = point.x * SPLIT_RC_TWO_PI;
    let z = 2.0 * point.y - 1.0;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3f(r * cos(phi), r * sin(phi), z);
}
`,
            projectLine: /* wgsl */ `
// A point of the unit square as a line through the origin: its direction in the half sphere y >= 0.
fn splitRcProjectLine(point: vec2f) -> vec3f {
    let phi = point.x * SPLIT_RC_PI;
    let z = 2.0 * point.y - 1.0;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3f(r * cos(phi), r * sin(phi), z);
}
`,
        };
    }
    const axis = (index: number) => `vec3f(${DIAGONAL_FRAME_AXES[index].map(wgslFloat32).join(', ')})`;
    return {
        encodeDecode: /* wgsl */ `
// The layout's axes in world coordinates, as the matrix's columns: its pole on world (1, 1, 1)
// (the 'diagonal' frame, DIAGONAL_FRAME_AXES in directions.ts). The matrix turns the layout's
// coordinates into the world's; its transpose, the other way.
const SPLIT_RC_LAYOUT_AXES = mat3x3f(${axis(0)}, ${axis(1)}, ${axis(2)});

// A world direction in the layout's coordinates (toLayout()): a vector times the matrix is its
// dot product with each column.
fn splitRcToLayout(direction: vec3f) -> vec3f {
    return direction * SPLIT_RC_LAYOUT_AXES;
}

// A direction in the layout's coordinates back in the world's (fromLayout()).
fn splitRcFromLayout(direction: vec3f) -> vec3f {
    return SPLIT_RC_LAYOUT_AXES * direction;
}

fn splitRcEncodeDirection(worldDirection: vec3f) -> vec2f {
    let direction = splitRcToLayout(worldDirection);
    return vec2f(fract(atan2(direction.y, direction.x) / SPLIT_RC_TWO_PI), (direction.z + 1.0) * 0.5);
}

fn splitRcDecodeDirection(point: vec2f) -> vec3f {
    let phi = point.x * SPLIT_RC_TWO_PI;
    let z = 2.0 * point.y - 1.0;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return splitRcFromLayout(vec3f(r * cos(phi), r * sin(phi), z));
}
`,
        projectLine: /* wgsl */ `
// A point of the unit square as a line through the origin: its direction in the half sphere y >= 0
// of the layout's coordinates, so the lines turn with the bins (projectLine() in directions.ts).
fn splitRcProjectLine(point: vec2f) -> vec3f {
    let phi = point.x * SPLIT_RC_PI;
    let z = 2.0 * point.y - 1.0;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return splitRcFromLayout(vec3f(r * cos(phi), r * sin(phi), z));
}
`,
    };
}

/** The functions. They need the constants of {@link splitRcSettingsWgsl} before them. */
function splitRcMathFunctionsWgsl(frame: DirectionFrame): string {
    const layout = directionLayoutWgsl(frame);
    return /* wgsl */ `
const SPLIT_RC_PI = 3.141592653589793;
const SPLIT_RC_TWO_PI = 6.283185307179586;

// ---- settings.ts ----

// Probe spacing of a cascade in a level of detail. ldexp scales by an exact power of two.
fn splitRcProbeSpacing(level: i32, cascade: u32) -> f32 {
    return ldexp(SPLIT_RC_SPACING, level + i32(cascade));
}

// Directions of a cascade along the polar axis.
fn splitRcPolarResolution(cascade: u32) -> u32 {
    return SPLIT_RC_DIRECTIONS << cascade;
}

// ---- directions.ts ----
${layout.encodeDecode}
// Bin of a direction: row × 2Θ + column. A float-to-u32 conversion clamps below at 0, and min()
// clamps above, so a direction a rounding step outside the square still lands in an edge bin.
fn splitRcBinOf(direction: vec3f, theta: u32) -> u32 {
    let point = splitRcEncodeDirection(direction);
    let column = min(u32(point.x * f32(2u * theta)), 2u * theta - 1u);
    let row = min(u32(point.y * f32(theta)), theta - 1u);
    return row * 2u * theta + column;
}

fn splitRcBinDirection(bin: u32, theta: u32) -> vec3f {
    let column = bin % (2u * theta);
    let row = bin / (2u * theta);
    return splitRcDecodeDirection(vec2f((f32(column) + 0.5) / f32(2u * theta), (f32(row) + 0.5) / f32(theta)));
}

// The bin of the cascade below (polar resolution Θ / 2) that holds a bin of a cascade with polar resolution Θ.
fn splitRcParentBin(bin: u32, theta: u32) -> u32 {
    let column = bin % (2u * theta);
    let row = bin / (2u * theta);
    return (row >> 1u) * theta + (column >> 1u);
}

// The four bins of the next cascade (polar resolution 2Θ) inside a bin of a cascade with polar resolution Θ.
fn splitRcChildBins(bin: u32, theta: u32) -> vec4u {
    let column = (bin % (2u * theta)) * 2u;
    let row = (bin / (2u * theta)) * 2u;
    let first = row * 4u * theta + column;
    let below = first + 4u * theta;
    return vec4u(first, first + 1u, below, below + 1u);
}
${layout.projectLine}
// Flips a direction to the side of a surface normal.
fn splitRcFaceForward(direction: vec3f, normal: vec3f) -> vec3f {
    return select(direction, -direction, dot(direction, normal) < 0.0);
}

// ---- cells.ts ----

const SPLIT_RC_EMPTY_KEY = 0xffffffffu;
const SPLIT_RC_CELL_BITS = 9u;
const SPLIT_RC_CELL_MASK = 511u;
const SPLIT_RC_LEVEL_SHIFT = 27u;

// How many times a position's Chebyshev distance to the camera has doubled past the first level's distance.
fn splitRcLevelIndex(position: vec3f, camera: vec3f, bias: f32) -> f32 {
    let offset = abs(position - camera);
    let chebyshev = max(offset.x, max(offset.y, offset.z));
    return log2(max(chebyshev / SPLIT_RC_LEVEL_DISTANCE, 1e-6)) + bias;
}

// The level of detail of a position, or -1 beyond the last. The finer one where a position blends two.
fn splitRcLevelOf(position: vec3f, camera: vec3f, bias: f32) -> i32 {
    let level = i32(ceil(max(splitRcLevelIndex(position, camera, bias), 0.0)));
    return select(level, -1, level >= SPLIT_RC_LEVELS);
}

// The level of detail of the second-bounce probe at a ray's hit: two coarser than the hit's own,
// as far as the levels go. -1 for a hit beyond the last level.
fn splitRcSecondaryLevel(position: vec3f, camera: vec3f, bias: f32) -> i32 {
    let own = splitRcLevelOf(position, camera, bias);
    return select(-1, min(own + SPLIT_RC_SECONDARY_LEVELS_COARSER, SPLIT_RC_LEVELS - 1), own >= 0);
}

// The one or two levels of detail a position uses, with their blend weights. A weight of 0 means unused.
struct SplitRcLevels {
    level: vec2i,
    weight: vec2f,
}

fn splitRcLevelsOf(position: vec3f, camera: vec3f, bias: f32) -> SplitRcLevels {
    let index = max(splitRcLevelIndex(position, camera, bias), -0.9);
    let lower = i32(ceil(index));
    let valid = lower >= 0 && lower < SPLIT_RC_LEVELS;
    let finer = clamp((f32(lower) - index) / SPLIT_RC_BLENDING_OCTAVES, 0.0, 1.0);
    var levels: SplitRcLevels;
    levels.level = vec2i(lower, lower + 1);
    levels.weight = vec2f(select(0.0, finer, valid), select(0.0, 1.0 - finer, valid && lower + 1 < SPLIT_RC_LEVELS));
    return levels;
}

// The level a pixel's ray is counted and drawn in: the finer of the levels the pixel has a probe in,
// or -1 with none. Exactly on a level's edge the finer level has no weight, and so no probe.
fn splitRcRayLevel(levels: SplitRcLevels) -> i32 {
    if (levels.weight.x > 0.0) {
        return levels.level.x;
    }
    return select(-1, levels.level.y, levels.weight.y > 0.0);
}

fn splitRcCellOf(position: vec3f, level: i32, cascade: u32) -> vec3i {
    return vec3i(floor(position / splitRcProbeSpacing(level, cascade)));
}

// The cell of a surface, picked from a point a quarter of the first cascade's spacing in front of it.
fn splitRcSurfaceCell(position: vec3f, normal: vec3f, level: i32, cascade: u32) -> vec3i {
    let offset = splitRcProbeSpacing(level, 0u) * SPLIT_RC_KEY_OFFSET;
    return splitRcCellOf(position + normal * offset, level, cascade);
}

// The cell of the next cascade that holds a cell. A shift of a signed integer rounds down, also below zero.
fn splitRcParentCell(cell: vec3i) -> vec3i {
    return cell >> vec3u(1u);
}

// World position of a cell's probe: the cell's centre.
fn splitRcProbePosition(cell: vec3i, level: i32, cascade: u32) -> vec3f {
    return (vec3f(cell) + 0.5) * splitRcProbeSpacing(level, cascade);
}

// The 32-bit key of a cell in a level of detail: 9 bits per coordinate and the level above them.
fn splitRcKeyOf(cell: vec3i, level: i32) -> u32 {
    let wrapped = bitcast<vec3u>(cell) & vec3u(SPLIT_RC_CELL_MASK);
    return wrapped.x
        | (wrapped.y << SPLIT_RC_CELL_BITS)
        | (wrapped.z << (2u * SPLIT_RC_CELL_BITS))
        | (u32(level) << SPLIT_RC_LEVEL_SHIFT);
}

struct SplitRcCell {
    cell: vec3i,
    level: i32,
}

// The cell and level of a key: of the cells with those coordinates modulo 512, the one nearest the camera's cell.
fn splitRcDecodeKey(key: u32, camera: vec3f, cascade: u32) -> SplitRcCell {
    let level = i32(key >> SPLIT_RC_LEVEL_SHIFT);
    let wrapped = vec3i(vec3u(key, key >> SPLIT_RC_CELL_BITS, key >> (2u * SPLIT_RC_CELL_BITS)) & vec3u(SPLIT_RC_CELL_MASK));
    let cameraCell = splitRcCellOf(camera, level, cascade);
    let half = i32(1u << (SPLIT_RC_CELL_BITS - 1u));
    let offset = ((wrapped - cameraCell + half) & vec3i(i32(SPLIT_RC_CELL_MASK))) - half;
    return SplitRcCell(cameraCell + offset, level);
}

// Bucket hash of a key: the murmur3 finalizer.
fn splitRcHashKey(key: u32) -> u32 {
    var h = key;
    h = (h ^ (h >> 16u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    return h ^ (h >> 16u);
}

// The cascade whose interval holds a ray's hit distance: the first whose far end is not nearer
// than the hit. The last has no far end, and takes sky misses (a negative distance). The ends are
// compared directly, so a hit exactly at one lands in the same cascade on every GPU.
fn splitRcCascadeOfDistance(level: i32, distance: f32) -> u32 {
    let last = SPLIT_RC_CASCADES - 1u;
    if (distance < 0.0) {
        return last;
    }
    var end = splitRcProbeSpacing(level, 0u) * SPLIT_RC_INTERVAL_SCALE;
    var cascade = 0u;
    while (cascade < last) {
        if (distance <= end) {
            break;
        }
        cascade++;
        end *= SPLIT_RC_LENGTH_SCALE;
    }
    return cascade;
}

// The far end of a cascade's interval in a level of detail (intervalEnds() in cells.ts): the first
// cascade's end times the length scale once a cascade, in the same float steps as
// splitRcCascadeOfDistance(), so the two agree on every end to the bit. Only for cascades below the
// last, which has no far end.
fn splitRcIntervalEnd(level: i32, cascade: u32) -> f32 {
    var end = splitRcProbeSpacing(level, 0u) * SPLIT_RC_INTERVAL_SCALE;
    for (var step = 0u; step < cascade; step++) {
        end *= SPLIT_RC_LENGTH_SCALE;
    }
    return end;
}

// ---- sequence.ts ----

const SPLIT_RC_R2_INCREMENT = vec2u(${R2_INCREMENT[0]}u, ${R2_INCREMENT[1]}u);

// 32-bit fractions as numbers in [0, 1), from their top 24 bits: all a 32-bit float holds exactly.
fn splitRcUnitFraction(bits: vec2u) -> vec2f {
    return vec2f(bits >> vec2u(8u)) * ${wgslFloat(2 ** -24)};
}

// Point \`index\` of the R2 sequence. The 32-bit multiply wraps, which is the sequence's modulo 1.
fn splitRcR2Point(index: u32) -> vec2f {
    return splitRcUnitFraction(index * SPLIT_RC_R2_INCREMENT);
}

// The PCG3D hash of three 32-bit integers.
fn splitRcPcg3d(input: vec3u) -> vec3u {
    var v = input * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// The point a ray draws its direction from: its place in its probe's run of R2, shifted by the frame's jitter.
fn splitRcRayPoint(sequenceIndex: u32, jitter: vec2f) -> vec2f {
    return fract(splitRcR2Point(sequenceIndex) + jitter);
}
`;
}

/** Constants and functions together: what every Split RC shader starts with. */
export function splitRcMathWgsl(settings: SplitRcSettings): string {
    return splitRcSettingsWgsl(settings) + splitRcMathFunctionsWgsl(settings.directionFrame);
}
