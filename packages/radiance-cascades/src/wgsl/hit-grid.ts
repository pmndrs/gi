/**
 * Split RC's hit grid in WGSL (bounce source `'hit-grid'`): the GPU side of
 * `hit-grid-rule.ts`, which explains what the grid holds and why, function
 * for function under the same names with a `hitGrid` prefix. `hit-grid.ts`
 * runs the passes, three a frame:
 *
 * 1. `addHitGridLight`, after the trace (where the other sources add their
 *    light): each traced lane whose ray hit a surface that reflects light
 *    looks its cell up and, where the grid knows it, adds `albedo / π × E`
 *    to the lane's radiance. The training rays' tail is covered too, so
 *    their light holds the grid's bounce at their own hits. The screen's
 *    lanes count their hits the grid knew and did not, as the world cache's
 *    pass does, into the same words of the probe storage
 *    (`SURFACE_LIGHT_COUNT`);
 * 2. `fillHitGrid`, after the shading: screen samples and the training
 *    rays' samples are added to their cells (claiming a cell where the key
 *    has none);
 * 3. `resolveHitGrid`: one thread a cell blends the frame's samples into the
 *    running mean, or frees the cell. With the response to changes on
 *    (`changeKeptSamples`), in a frame with change events it first cuts the
 *    held samples of the cells a change box touches, reading the boxes from
 *    the frame constants beside the probe storage: no binding more.
 *
 * Storage buffers a pass binds (WebGPU's default allows 8 a stage): the
 * probe storage (group 0, for the frame constants beside it and the look-up's
 * counts), the rays, the lanes' records and the grid: 4 each. The look-up
 * binds the grid read-only and reads it plainly, not by atomic loads: many
 * rays hit one cell, and an atomic load is a read-modify-write on some
 * backends (NOTES, "An atomic load that every thread does on the same word
 * serialises"). It is a module of its own, since the other two passes bind
 * the same binding as atomics.
 */

import { LINEAR_WORKGROUP_SIZE, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../dispatch.ts';
import { KEY_OFFSET } from '../cells.ts';
import {
    HIT_GRID_CELL_WORD,
    HIT_GRID_CELL_WORDS,
    HIT_GRID_CHECKSUM_SEED,
    HIT_GRID_EMPTY,
    HIT_GRID_GATHER_HALF_ANGLE,
    HIT_GRID_HEADER,
    HIT_GRID_HEADER_WORDS,
    HIT_GRID_INDEX_SEED,
    HIT_GRID_NORMAL_BINS,
    HIT_GRID_PLACE_COORDINATE_BITS,
    HIT_GRID_PROBE_STEPS,
    type SplitRcHitGridSettings,
} from '../hit-grid-rule.ts';
import { SPLIT_RC_RESULT_WGSL } from '../transport.ts';
import { SPLIT_RC_HIT_WGSL } from './bounce.ts';
import { BIN_SUMS_BYTES, BIN_SUMS_FLOAT, MAX_RAY_RADIANCE, splitRcAtomicBinSumsWgsl } from './deposits.ts';
import { SPLIT_RC_HIT_NORMAL_WGSL, SPLIT_RC_HIT_SAMPLE_LIFT_WGSL } from './hit-samples.ts';
import { wgslFloat } from './math.ts';
import { SCREEN_GROUP_BINDING, SURFACE_LIGHT_COUNT, splitRcPassWgsl, splitRcScreenWgsl } from './probes.ts';
import { SPLIT_RC_RAY_GRID_WGSL, SPLIT_RC_RAY_WGSL, splitRcLaneBindingsWgsl } from './rays.ts';

/** The bind groups of the grid's passes. Group 0 is the probe storage in every Split RC pass. */
export const HIT_GRID_GROUP = { probes: 0, grid: 1, screen: 2 } as const;

/** Bindings of the group with the ray grid's constants, the rays, the lanes' records and the grid. */
export const HIT_GRID_BINDING = { rayGrid: 0, rays: 1, lanes: 2, cells: 3 } as const;

/** Bindings of the fill pass's screen group: the screen's positions and normals where every Split RC pass has them, and the shaded irradiance. */
export const HIT_GRID_SCREEN_BINDING = { worldPosition: SCREEN_GROUP_BINDING.worldPosition, worldNormal: SCREEN_GROUP_BINDING.worldNormal, shaded: 2 } as const;

/** Random pixels a screen sample tries before it gives up (the background, or no light known there yet). */
export const HIT_GRID_PIXEL_TRIES = 4;

/** A third word for the hash that picks a screen sample's pixel, so it shares nothing with the rays' other hashes. */
export const HIT_GRID_PIXEL_SALT = 223;

/** The settings, the record's layout and the key's functions: what every grid pass starts with. Needs the store's shader head before it. */
function hitGridCommonWgsl(grid: SplitRcHitGridSettings): string {
    const word = HIT_GRID_CELL_WORD;
    return /* wgsl */ `
const HIT_GRID_CELLS = ${grid.cells}u;
const HIT_GRID_CELL_SIZE = ${wgslFloat(grid.cellSize)};
const HIT_GRID_MAX_SAMPLES = ${wgslFloat(grid.maxSamples)};
const HIT_GRID_MAX_AGE = ${grid.maxAge}u;
const HIT_GRID_PROBE_STEPS = ${HIT_GRID_PROBE_STEPS}u;
const HIT_GRID_KEY_OFFSET = ${wgslFloat(KEY_OFFSET)};
const HIT_GRID_EMPTY = ${HIT_GRID_EMPTY}u;
const HIT_GRID_NO_CELL = 0xffffffffu;
const HIT_GRID_PI = 3.141592653589793;

// The buffer: HIT_GRID_HEADER_WORDS words the passes count into, then HIT_GRID_CELL_WORDS words a
// cell (HIT_GRID_HEADER and HIT_GRID_CELL_WORD in hit-grid-rule.ts).
const HIT_GRID_HEADER_WORDS = ${HIT_GRID_HEADER_WORDS}u;
const HIT_GRID_DROPPED = ${HIT_GRID_HEADER.dropped}u;
const HIT_GRID_BORN = ${HIT_GRID_HEADER.born}u;
const HIT_GRID_LIVE = ${HIT_GRID_HEADER.live}u;
const HIT_GRID_FREED = ${HIT_GRID_HEADER.freed}u;
const HIT_GRID_CELL_WORDS = ${HIT_GRID_CELL_WORDS}u;
const HIT_GRID_CHECKSUM = ${word.checksum}u;
const HIT_GRID_LAST_SAMPLED = ${word.lastSampled}u;
const HIT_GRID_FRAME_COUNT = ${word.frameCount}u;
const HIT_GRID_HELD_SAMPLES = ${word.heldSamples}u;
const HIT_GRID_FRAME_SUM = ${word.frameSum}u;
const HIT_GRID_IRRADIANCE = ${word.irradiance}u;
const HIT_GRID_PLACE = ${word.place}u;

// A cell's place (hitGridPackPlace() in hit-grid-rule.ts): each cube coordinate's low bits, and
// above the z coordinate's the key's last hash word, level << 3 | normal direction.
const HIT_GRID_PLACE_BITS = ${HIT_GRID_PLACE_COORDINATE_BITS}u;
const HIT_GRID_PLACE_MASK = ${(1 << HIT_GRID_PLACE_COORDINATE_BITS) - 1}u;

// The first word of a cell's record.
fn hitGridCellBase(cell: u32) -> u32 {
    return HIT_GRID_HEADER_WORDS + cell * HIT_GRID_CELL_WORDS;
}

// A cell's two hashes: where its walk starts, and the checksum its slot holds (never HIT_GRID_EMPTY);
// and its place, which the sample that claims the cell writes into it.
struct HitGridKey {
    first: u32,
    checksum: u32,
    place: vec2u,
}

// The coarse direction of a normal (hitGridNormalBin() in hit-grid-rule.ts): its main axis, the
// first on a tie, times two, plus one where it points the negative way.
fn hitGridNormalBin(normal: vec3f) -> u32 {
    let magnitude = abs(normal);
    var axis = 0u;
    if (magnitude.y > magnitude[axis]) {
        axis = 1u;
    }
    if (magnitude.z > magnitude[axis]) {
        axis = 2u;
    }
    return axis * 2u + select(0u, 1u, normal[axis] < 0.0);
}

// One hash of a key's words (hashChain() in hit-grid-rule.ts): the murmur3 finalizer over each in turn.
fn hitGridHashChain(seed: u32, cell: vec3i, levelAndBin: u32) -> u32 {
    var hash = splitRcHashKey(seed + bitcast<u32>(cell.x));
    hash = splitRcHashKey(hash + bitcast<u32>(cell.y));
    hash = splitRcHashKey(hash + bitcast<u32>(cell.z));
    return splitRcHashKey(hash + levelAndBin);
}

// The key of a surface point's cell (hitGridKeyOf() and hitGridHashes() in hit-grid-rule.ts). The
// cell's size follows Split RC's level of detail of the point, the last level's beyond it; the cube
// is picked from a point a quarter of a cell in front of the surface.
fn hitGridKeyOf(position: vec3f, normal: vec3f) -> HitGridKey {
    let ownLevel = splitRcLevelOf(position, splitRcFrame.camera, 0.0);
    let level = select(ownLevel, SPLIT_RC_LEVELS - 1, ownLevel < 0);
    let size = ldexp(HIT_GRID_CELL_SIZE, level);
    let cell = vec3i(floor((position + normal * (size * HIT_GRID_KEY_OFFSET)) / size));
    let levelAndBin = (u32(level) << 3u) | hitGridNormalBin(normal);
    let checksum = hitGridHashChain(${HIT_GRID_CHECKSUM_SEED >>> 0}u, cell, levelAndBin);
    let coordinates = bitcast<vec3u>(cell) & vec3u(HIT_GRID_PLACE_MASK);
    let place = vec2u(coordinates.x | (coordinates.y << HIT_GRID_PLACE_BITS), coordinates.z | (levelAndBin << HIT_GRID_PLACE_BITS));
    return HitGridKey(hitGridHashChain(${HIT_GRID_INDEX_SEED >>> 0}u, cell, levelAndBin), select(checksum, 1u, checksum == HIT_GRID_EMPTY), place);
}
`;
}

/**
 * Finding a key's cell in a pass that binds the grid read-only, as
 * `hitGridWords` (the look-up and the seeding of new probes).
 */
const HIT_GRID_FIND_WGSL = /* wgsl */ `
// The cell holding a key, or HIT_GRID_NO_CELL. Walks every step: a freed cell may have left a hole
// in the walk before the key's cell (HitGridTable.find in hit-grid-rule.ts).
fn hitGridFind(key: HitGridKey) -> u32 {
    for (var step = 0u; step < HIT_GRID_PROBE_STEPS; step++) {
        let cell = (key.first + step) & (HIT_GRID_CELLS - 1u);
        if (hitGridWords[hitGridCellBase(cell) + HIT_GRID_CHECKSUM] == key.checksum) {
            return cell;
        }
    }
    return HIT_GRID_NO_CELL;
}
`;

/** What the grid's passes are compiled from. */
export interface HitGridWgslOptions {
    grid: SplitRcHitGridSettings;
    /** The first word of the look-up's two counts within the probe storage (`surfaceLightCounts` of `probeStorageLayout()`). */
    countsStart: number;
}

/**
 * The look-up pass, `addHitGridLight`, a module of its own (the grid bound
 * read-only). Needs the store's shader head (math, layout, probe storage in
 * group 0) before it.
 */
export function splitRcHitGridLookupWgsl(options: HitGridWgslOptions): string {
    return /* wgsl */ `
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${SPLIT_RC_RAY_GRID_WGSL}
${SPLIT_RC_HIT_WGSL}
${hitGridCommonWgsl(options.grid)}

@group(${HIT_GRID_GROUP.grid}) @binding(${HIT_GRID_BINDING.rayGrid}) var<uniform> rayGrid: SplitRcRayGrid;
// Every traced lane: the screen's, then the training rays' tail.
${splitRcLaneBindingsWgsl('own-buffer', { group: HIT_GRID_GROUP.grid, rays: HIT_GRID_BINDING.rays, lanes: HIT_GRID_BINDING.lanes, access: 'read_write' })}
// The grid, read plainly: no pass writes it while this one runs (see wgsl/hit-grid.ts).
@group(${HIT_GRID_GROUP.grid}) @binding(${HIT_GRID_BINDING.cells}) var<storage, read> hitGridWords: array<u32>;

// The look-up's counts within the probe storage (SURFACE_LIGHT_COUNT in wgsl/probes.ts), zeroed before the pass.
const HIT_GRID_ANSWERED_WORD = ${options.countsStart + SURFACE_LIGHT_COUNT.answered}u;
const HIT_GRID_MISSED_WORD = ${options.countsStart + SURFACE_LIGHT_COUNT.missed}u;
${HIT_GRID_FIND_WGSL}
// The workgroup's counts, added to the storage's once at its end. Workgroup memory starts at zero.
var<workgroup> answeredInWorkgroup: atomic<u32>;
var<workgroup> missedInWorkgroup: atomic<u32>;

@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn addHitGridLight(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(num_workgroups) workgroups: vec3u,
    @builtin(local_invocation_index) local: u32,
) {
    let lane = splitRcThreadNumber(id, workgroups);
    // No early return: every thread of the workgroup must reach the barrier below.
    if (lane < rayGrid.tracedLanes && lanes[lane].source != SPLIT_RC_NO_RAY) {
        let result = splitRcResultOf(lanes[lane].result);
        let hit = hitAt(splitRcLaneRay(lane), result);
        // A surface that reflects nothing has no use for the grid's light, and is not counted.
        if (hit.valid && any(hit.albedo > vec3f(0.0))) {
            let cell = hitGridFind(hitGridKeyOf(hit.position, hit.normal));
            let base = hitGridCellBase(cell);
            // A cell knows its light once a resolve has blended a sample into it.
            let known = cell != HIT_GRID_NO_CELL && bitcast<f32>(hitGridWords[base + HIT_GRID_HELD_SAMPLES]) > 0.0;
            if (known) {
                let irradiance = bitcast<vec3f>(vec3u(
                    hitGridWords[base + HIT_GRID_IRRADIANCE],
                    hitGridWords[base + HIT_GRID_IRRADIANCE + 1u],
                    hitGridWords[base + HIT_GRID_IRRADIANCE + 2u],
                ));
                // A Lambertian surface sends albedo / pi of the irradiance back along the ray.
                lanes[lane].result.radiance = splitRcStoredVector(result.radiance + hit.albedo / HIT_GRID_PI * max(irradiance, vec3f(0.0)));
            }
            // Counted for the screen's lanes only, as the world cache's pass counts them.
            if (lane < rayGrid.lanes && known) {
                atomicAdd(&answeredInWorkgroup, 1u);
            } else if (lane < rayGrid.lanes) {
                atomicAdd(&missedInWorkgroup, 1u);
            }
        }
    }
    workgroupBarrier();
    if (local == 0u) {
        let answered = atomicLoad(&answeredInWorkgroup);
        let missed = atomicLoad(&missedInWorkgroup);
        if (answered > 0u) {
            atomicAdd(&splitRcStorage[HIT_GRID_ANSWERED_WORD], answered);
        }
        if (missed > 0u) {
            atomicAdd(&splitRcStorage[HIT_GRID_MISSED_WORD], missed);
        }
    }
}
`;
}

/** The bind groups of the pass that seeds new probes. Groups 0 and 1 are the probe storage and the pass's cascade, as in the history's ageing. */
export const HIT_GRID_SEED_GROUP = { probes: 0, pass: 1, seed: 2 } as const;

/** Bindings of the seeding pass's own group: the history (one binding, or two ranges), and the grid. */
export const HIT_GRID_SEED_BINDING = { binSums: 0, binSumsHigh: 1, cells: 2 } as const;

/** What the seeding pass is compiled from. */
export interface HitGridSeedWgslOptions {
    grid: SplitRcHitGridSettings;
    /** The rays' worth a seed counts as (`newProbeSeedRays`). */
    seedRays: number;
    /** Where the history's second range starts, or null when it is bound whole (`binSumsRanges()` in `deposits.ts`). */
    cutBin: number | null;
}

/**
 * The pass that seeds new probes from the grid, `seedNewProbes`
 * (pmndrs/gi#153; `newProbeSeedRays` in `hit-grid-rule.ts`, which says why
 * and what it approximates). It runs after the history's ageing, which has
 * just emptied every new probe's directions, and before the frame's rays are
 * added. One thread a probe slot of a cascade finds the new probes, and each
 * workgroup then seeds its own, one after another, with all its threads, so
 * a still frame costs a load a slot. (A workgroup a slot, its first build,
 * read 0.27 ms a frame on two-room with nothing to seed.)
 * Needs the store's shader head (math, layout, probe storage in group 0)
 * before it.
 *
 * Storage buffers: the probe storage, the history (two with its ranges) and
 * the grid, read plainly: 3, or 4.
 */
export function splitRcHitGridSeedWgsl(options: HitGridSeedWgslOptions): string {
    return /* wgsl */ `
${splitRcPassWgsl(HIT_GRID_SEED_GROUP.pass)}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${hitGridCommonWgsl(options.grid)}
${splitRcAtomicBinSumsWgsl({ group: HIT_GRID_SEED_GROUP.seed, binding: HIT_GRID_SEED_BINDING.binSums, highBinding: HIT_GRID_SEED_BINDING.binSumsHigh, cutBin: options.cutBin })}
// The grid, read plainly: no pass writes it while this one runs.
@group(${HIT_GRID_SEED_GROUP.seed}) @binding(${HIT_GRID_SEED_BINDING.cells}) var<storage, read> hitGridWords: array<u32>;
${HIT_GRID_FIND_WGSL}

// The rays' worth a seed counts as.
const HIT_GRID_SEED_RAYS = ${wgslFloat(options.seedRays)};
// One thread a probe slot finds the new probes; a workgroup's threads then share each new probe's
// directions, as the ageing's do.
const HIT_GRID_SEED_THREADS = ${LINEAR_WORKGROUP_SIZE}u;
const HIT_GRID_NORMAL_BINS = ${HIT_GRID_NORMAL_BINS}u;
// Where a probe looks for a normal direction's cell, in cubes along its axis (hitGridSeedPoints()).
const HIT_GRID_SEED_TRIES = 3u;
const HIT_GRID_SEED_STEPS = array<f32, HIT_GRID_SEED_TRIES>(0.0, -0.5, 0.5);
// A direction's sums: how many floats, and where each is among them (BIN_SUMS_FLOAT in wgsl/deposits.ts).
const HIT_GRID_SUMS_FLOATS = ${BIN_SUMS_BYTES / 4}u;
const HIT_GRID_SUMS_RADIANCE = ${BIN_SUMS_FLOAT.radiance}u;
const HIT_GRID_SUMS_PASSED = ${BIN_SUMS_FLOAT.passed}u;
const HIT_GRID_SUMS_RAYS = ${BIN_SUMS_FLOAT.rays}u;
// The most a ray adds to a sum (MAX_RAY_RADIANCE in wgsl/deposits.ts): a seed is held to it too.
const HIT_GRID_MAX_SEED_RADIANCE = ${wgslFloat(MAX_RAY_RADIANCE)};

// The workgroup's slots whose probe is new this frame and how many (counted, then copied to a plain
// word to read uniformly); and for the probe being seeded, the irradiance of the cell it found for
// each normal direction (w 1 where it found one).
var<workgroup> seedNewSlots: array<u32, HIT_GRID_SEED_THREADS>;
var<workgroup> seedNewCount: atomic<u32>;
var<workgroup> seedNewProbeCount: u32;
var<workgroup> seedIrradiance: array<vec4f, HIT_GRID_NORMAL_BINS>;

// The unit axis of a normal direction (hitGridBinAxis() in hit-grid-rule.ts).
fn hitGridBinAxis(bin: u32) -> vec3f {
    var axis = vec3f(0.0);
    axis[bin >> 1u] = select(1.0, -1.0, (bin & 1u) == 1u);
    return axis;
}

// The irradiance of the cell of a normal direction that a probe at 'position' finds, w 1 where it
// finds one: its centre first, then half a cube behind and ahead along the axis (hitGridSeedPoints()).
// A cell no resolve has blended a sample into yet knows nothing.
fn hitGridSeedCell(position: vec3f, bin: u32) -> vec4f {
    let axis = hitGridBinAxis(bin);
    let ownLevel = splitRcLevelOf(position, splitRcFrame.camera, 0.0);
    let cubeSide = ldexp(HIT_GRID_CELL_SIZE, select(ownLevel, SPLIT_RC_LEVELS - 1, ownLevel < 0));
    for (var attempt = 0u; attempt < HIT_GRID_SEED_TRIES; attempt++) {
        let cell = hitGridFind(hitGridKeyOf(position + axis * (HIT_GRID_SEED_STEPS[attempt] * cubeSide), axis));
        if (cell == HIT_GRID_NO_CELL) {
            continue;
        }
        let base = hitGridCellBase(cell);
        if (bitcast<f32>(hitGridWords[base + HIT_GRID_HELD_SAMPLES]) > 0.0) {
            let irradiance = bitcast<vec3f>(vec3u(hitGridWords[base + HIT_GRID_IRRADIANCE], hitGridWords[base + HIT_GRID_IRRADIANCE + 1u], hitGridWords[base + HIT_GRID_IRRADIANCE + 2u]));
            return vec4f(max(irradiance, vec3f(0.0)), 1.0);
        }
    }
    return vec4f(0.0);
}

@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn seedNewProbes(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(num_workgroups) workgroups: vec3u,
    @builtin(local_invocation_index) local: u32,
) {
    let cascade = splitRcPass.cascade;
    // 1. One thread a slot: a probe new in its slot this frame (in its cascade's table this frame, its
    // slot taken this frame) goes on the workgroup's list. The ageing pass has just emptied its directions.
    let slot = splitRcThreadNumber(id, workgroups);
    if (slot < SPLIT_RC_CAPACITY[cascade] && splitRcIsAlive(cascade, slot) && splitRcProbeBorn(splitRcProbeIndex(cascade, slot)) == splitRcFrame.frame) {
        seedNewSlots[atomicAdd(&seedNewCount, 1u)] = slot;
    }
    workgroupBarrier();
    if (local == 0u) {
        seedNewProbeCount = atomicLoad(&seedNewCount);
    }
    // Read through workgroupUniformLoad, so the compiler knows every thread of the workgroup loops the
    // same number of times and reaches the barriers in the loop together.
    let newProbes = workgroupUniformLoad(&seedNewProbeCount);

    // 2. The workgroup's new probes one after another, every thread on each. A still frame has none.
    let bins = SPLIT_RC_BINS[cascade];
    let theta = splitRcPolarResolution(cascade);
    for (var index = 0u; index < newProbes; index++) {
        let newSlot = seedNewSlots[index];
        let probe = splitRcProbeIndex(cascade, newSlot);
        if (local < HIT_GRID_NORMAL_BINS) {
            let position = splitRcProbePosition(splitRcProbeCell(probe), splitRcProbeLevel(probe), cascade);
            seedIrradiance[local] = hitGridSeedCell(position, local);
        }
        workgroupBarrier();

        // seedRadiance() in hit-grid-rule.ts: a direction's own normal direction's cell where found, else
        // the mean of those found; a probe that found none keeps its empty directions.
        var found = vec4f(0.0);
        for (var bin = 0u; bin < HIT_GRID_NORMAL_BINS; bin++) {
            found += seedIrradiance[bin];
        }
        if (found.w > 0.0) {
            let mean = found.rgb / found.w;
            let firstBin = SPLIT_RC_BIN_OFFSET[cascade] + newSlot * bins;
            for (var bin = local; bin < bins; bin += HIT_GRID_SEED_THREADS) {
                let own = seedIrradiance[hitGridNormalBin(splitRcBinDirection(bin, theta))];
                let irradiance = select(mean, own.rgb, own.w > 0.0);
                // E / pi: the even radiance that gives the surface the grid's irradiance (seedRadiance()).
                let radiance = min(irradiance / HIT_GRID_PI, vec3f(HIT_GRID_MAX_SEED_RADIANCE));
                // seedBin(): the seed as HIT_GRID_SEED_RAYS rays that ended inside the interval, none passed.
                let first = (firstBin + bin) * HIT_GRID_SUMS_FLOATS;
                for (var channel = 0u; channel < 3u; channel++) {
                    binSumStore(first + HIT_GRID_SUMS_RADIANCE + channel, bitcast<u32>(radiance[channel] * HIT_GRID_SEED_RAYS));
                }
                binSumStore(first + HIT_GRID_SUMS_PASSED, 0u);
                binSumStore(first + HIT_GRID_SUMS_RAYS, bitcast<u32>(HIT_GRID_SEED_RAYS));
            }
        }
        // The next probe's look-ups overwrite seedIrradiance: every thread must be done reading it.
        workgroupBarrier();
    }
}
`;
}

/**
 * The fill and resolve passes, `fillHitGrid` and `resolveHitGrid`, one
 * module (the grid bound as atomics). Needs the store's shader head (math,
 * layout, probe storage in group 0) before it.
 */
export function splitRcHitGridUpdateWgsl(options: Pick<HitGridWgslOptions, 'grid'>): string {
    return /* wgsl */ `
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${SPLIT_RC_RAY_GRID_WGSL}
${SPLIT_RC_HIT_NORMAL_WGSL}
${SPLIT_RC_HIT_SAMPLE_LIFT_WGSL}
${hitGridCommonWgsl(options.grid)}
${splitRcScreenWgsl(HIT_GRID_GROUP.screen)}

const HIT_GRID_SCREEN_SAMPLES = ${options.grid.screenSamples}u;
const HIT_GRID_PIXEL_TRIES = ${HIT_GRID_PIXEL_TRIES}u;

// The response to scene changes (changeKeptSamples in hit-grid-rule.ts): whether the resolve cuts
// the cells a change touches, and the samples they keep at most (0 when there is no response; the
// resolve's change code is then dead code the compiler drops).
const HIT_GRID_CHANGE_RESPONSE = ${options.grid.changeKeptSamples !== null};
const HIT_GRID_CHANGE_KEPT_SAMPLES = ${wgslFloat(options.grid.changeKeptSamples ?? 0)};
// How wide a cell gathers light about its normal direction's axis (HIT_GRID_GATHER_HALF_ANGLE in
// hit-grid-rule.ts), and how far its surfaces may lie from its cube's centre in sides of the cube:
// half the cube's diagonal, plus the key's lift along the normal.
const HIT_GRID_GATHER_HALF_ANGLE = ${wgslFloat(HIT_GRID_GATHER_HALF_ANGLE)};
const HIT_GRID_CELL_SPREAD = ${wgslFloat(Math.sqrt(3) / 2 + KEY_OFFSET)};

@group(${HIT_GRID_GROUP.grid}) @binding(${HIT_GRID_BINDING.rayGrid}) var<uniform> rayGrid: SplitRcRayGrid;
// The training rays' tail is read: their starts, normals and light (wgsl/hit-samples.ts).
${splitRcLaneBindingsWgsl('own-buffer', { group: HIT_GRID_GROUP.grid, rays: HIT_GRID_BINDING.rays, lanes: HIT_GRID_BINDING.lanes, access: 'read' })}
// The grid: added to by many threads at once, so every word is an atomic (as the probe storage's).
@group(${HIT_GRID_GROUP.grid}) @binding(${HIT_GRID_BINDING.cells}) var<storage, read_write> hitGrid: array<atomic<u32>>;
// The irradiance the solver shaded this frame: rgb, and alpha 1 where a probe around the pixel had light.
@group(${HIT_GRID_GROUP.screen}) @binding(${HIT_GRID_SCREEN_BINDING.shaded}) var hitGridShaded: texture_2d<f32>;

// Each workgroup's counts, added to the header once at its end. Workgroup memory starts at zero.
// The fill counts the samples dropped and the cells born; the resolve the cells live and freed.
var<workgroup> droppedInWorkgroup: atomic<u32>;
var<workgroup> bornInWorkgroup: atomic<u32>;
var<workgroup> liveInWorkgroup: atomic<u32>;
var<workgroup> freedInWorkgroup: atomic<u32>;

fn hitGridLoadFloat(word: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&hitGrid[word]));
}

// Adds to an f32 held in an atomic word. WGSL has no float atomics; its compare-exchange is weak
// and may fail with the old value unchanged, which only loops again.
fn hitGridAddFloat(word: u32, value: f32) {
    var old = atomicLoad(&hitGrid[word]);
    loop {
        let exchange = atomicCompareExchangeWeak(&hitGrid[word], old, bitcast<u32>(bitcast<f32>(old) + value));
        if (exchange.exchanged) {
            break;
        }
        old = exchange.old_value;
    }
}

// The cell holding a key, claiming the first empty slot of its walk when there is none
// (HitGridTable.findOrClaim in hit-grid-rule.ts); HIT_GRID_NO_CELL when the walk is full. The whole
// walk is searched first, since a freed cell may have left a hole before the key's cell. Nothing is
// freed during this pass, so two threads with one new key walk the same slots, stop at the same
// empty one, and one claims it while the other finds its checksum there: a key never takes two cells.
fn hitGridFindOrClaim(key: HitGridKey) -> u32 {
    for (var step = 0u; step < HIT_GRID_PROBE_STEPS; step++) {
        let cell = (key.first + step) & (HIT_GRID_CELLS - 1u);
        if (atomicLoad(&hitGrid[hitGridCellBase(cell) + HIT_GRID_CHECKSUM]) == key.checksum) {
            return cell;
        }
    }
    for (var step = 0u; step < HIT_GRID_PROBE_STEPS; step++) {
        let cell = (key.first + step) & (HIT_GRID_CELLS - 1u);
        // Tried again while it fails spuriously: moving on would let another thread put the same
        // key in a later slot (NOTES, "WGSL's only compare-exchange is weak").
        loop {
            let exchange = atomicCompareExchangeWeak(&hitGrid[hitGridCellBase(cell) + HIT_GRID_CHECKSUM], HIT_GRID_EMPTY, key.checksum);
            if (exchange.exchanged) {
                // Counted as born; a freed cell's other words were zeroed by the resolve that freed it.
                // Its place is written once, here: a key never changes its cell's place. No pass reads
                // it before the resolve, so the other threads adding to the cell need not wait for it.
                atomicStore(&hitGrid[hitGridCellBase(cell) + HIT_GRID_PLACE], key.place.x);
                atomicStore(&hitGrid[hitGridCellBase(cell) + HIT_GRID_PLACE + 1u], key.place.y);
                atomicAdd(&bornInWorkgroup, 1u);
                return cell;
            }
            if (exchange.old_value == key.checksum) {
                return cell;
            }
            if (exchange.old_value != HIT_GRID_EMPTY) {
                break;
            }
        }
    }
    return HIT_GRID_NO_CELL;
}

// Adds a sample of E at a surface point to its cell. A screen sample is taken only by the first to
// stamp the cell this frame: atomicMax hands every later one this frame's number back.
fn hitGridAddSample(position: vec3f, normal: vec3f, sample: vec3f, isScreenSample: bool) {
    let cell = hitGridFindOrClaim(hitGridKeyOf(position, normal));
    if (cell == HIT_GRID_NO_CELL) {
        atomicAdd(&droppedInWorkgroup, 1u);
        return;
    }
    let base = hitGridCellBase(cell);
    if (isScreenSample && atomicMax(&hitGrid[base + HIT_GRID_LAST_SAMPLED], splitRcFrame.frame) == splitRcFrame.frame) {
        return;
    }
    hitGridAddFloat(base + HIT_GRID_FRAME_SUM, sample.x);
    hitGridAddFloat(base + HIT_GRID_FRAME_SUM + 1u, sample.y);
    hitGridAddFloat(base + HIT_GRID_FRAME_SUM + 2u, sample.z);
    atomicAdd(&hitGrid[base + HIT_GRID_FRAME_COUNT], 1u);
}

// Whether all three floats are finite numbers (tested on the bits, as splitRcAreFinite does).
fn hitGridIsFinite(value: vec3f) -> bool {
    return all((bitcast<vec3u>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}

// A screen sample: a random pixel with a surface and light known gives the irradiance shaded there.
fn hitGridScreenSample(sample: u32) {
    let size = textureDimensions(hitGridShaded);
    for (var attempt = 0u; attempt < HIT_GRID_PIXEL_TRIES; attempt++) {
        let random = splitRcPcg3d(vec3u(sample * HIT_GRID_PIXEL_TRIES + attempt, splitRcFrame.frame, ${HIT_GRID_PIXEL_SALT}u));
        let pixel = vec2u(random.x % size.x, random.y % size.y);
        let surface = splitRcPixelSurface(pixel);
        let shaded = textureLoad(hitGridShaded, pixel, 0);
        if (surface.valid && shaded.a > 0.0 && hitGridIsFinite(shaded.rgb) && hitGridIsFinite(surface.position)) {
            hitGridAddSample(surface.position, surface.normal, max(shaded.rgb, vec3f(0.0)), true);
            return;
        }
    }
}

// A training ray's sample: pi times the light it brought back is the one-ray estimate of E at its
// start (hitSampleIrradiance() in wgsl/hit-samples.ts). Filed at the surface point it started from,
// the lift taken back off its origin, where the look-ups ask; its normal is packed in the lane's
// source word.
fn hitGridRaySample(lane: u32) {
    let packedNormal = lanes[lane].source;
    if (packedNormal == SPLIT_RC_NO_RAY) {
        return;
    }
    let ray = splitRcLaneRay(lane);
    let radiance = splitRcVectorOf(lanes[lane].result.radiance);
    if (!hitGridIsFinite(radiance) || !hitGridIsFinite(ray.origin)) {
        return;
    }
    let normal = splitRcUnpackHitNormal(packedNormal);
    hitGridAddSample(splitRcHitSampleSurface(ray.origin, normal), normal, HIT_GRID_PI * max(radiance, vec3f(0.0)), false);
}

// One thread a sample: the screen's first, then one a training ray of the tail. Counts the samples
// dropped and the cells born.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn fillHitGrid(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(num_workgroups) workgroups: vec3u,
    @builtin(local_invocation_index) local: u32,
) {
    let thread = splitRcThreadNumber(id, workgroups);
    // No early return: every thread of the workgroup must reach the barrier below.
    if (thread < HIT_GRID_SCREEN_SAMPLES) {
        hitGridScreenSample(thread);
    } else {
        let lane = rayGrid.lanes + (thread - HIT_GRID_SCREEN_SAMPLES);
        if (lane < rayGrid.tracedLanes) {
            hitGridRaySample(lane);
        }
    }
    workgroupBarrier();
    if (local == 0u) {
        let dropped = atomicLoad(&droppedInWorkgroup);
        let born = atomicLoad(&bornInWorkgroup);
        if (dropped > 0u) {
            atomicAdd(&hitGrid[HIT_GRID_DROPPED], dropped);
        }
        if (born > 0u) {
            atomicAdd(&hitGrid[HIT_GRID_BORN], born);
        }
    }
}

// The cell whose record starts at 'base', placed in the world: its cube's centre and side, and the
// axis of its normal direction (hitGridUnpackPlace() and hitGridBinAxis() in hit-grid-rule.ts).
struct HitGridPlace {
    centre: vec3f,
    size: f32,
    axis: vec3f,
}

// The coordinate whose low HIT_GRID_PLACE_BITS bits are 'stored', nearest to 'near' (the camera's
// cube): the difference's low bits, read as a signed number.
fn hitGridUnwrapCoordinate(stored: u32, near: i32) -> i32 {
    let difference = bitcast<u32>(i32(stored) - near) & HIT_GRID_PLACE_MASK;
    let half = 1u << (HIT_GRID_PLACE_BITS - 1u);
    return near + select(i32(difference), i32(difference) - i32(HIT_GRID_PLACE_MASK + 1u), difference >= half);
}

fn hitGridPlaceOf(base: u32) -> HitGridPlace {
    let low = atomicLoad(&hitGrid[base + HIT_GRID_PLACE]);
    let high = atomicLoad(&hitGrid[base + HIT_GRID_PLACE + 1u]);
    let levelAndBin = high >> HIT_GRID_PLACE_BITS;
    let size = ldexp(HIT_GRID_CELL_SIZE, i32(levelAndBin >> 3u));
    let cameraCube = vec3i(floor(splitRcFrame.camera / size));
    let cube = vec3i(
        hitGridUnwrapCoordinate(low & HIT_GRID_PLACE_MASK, cameraCube.x),
        hitGridUnwrapCoordinate(low >> HIT_GRID_PLACE_BITS, cameraCube.y),
        hitGridUnwrapCoordinate(high & HIT_GRID_PLACE_MASK, cameraCube.z),
    );
    // The bin is the normal's main axis times two, plus one where it points the negative way.
    let bin = levelAndBin & 7u;
    var axis = vec3f(0.0);
    axis[bin >> 1u] = select(1.0, -1.0, (bin & 1u) == 1u);
    return HitGridPlace((vec3f(cube) + 0.5) * size, size, axis);
}

// Whether the frame's changes may change a cell's light (hitGridCellTouchedByChanges() in
// hit-grid-rule.ts, which says why): whether a change box's sphere, widened by how far the cell's
// surfaces lie from its cube's centre, comes within the cell's gather angle of its normal's axis.
// A change with no bounds touches every cell.
fn hitGridTouchedByChanges(base: u32) -> bool {
    if (splitRcFrame.changeEverywhere != 0u) {
        return true;
    }
    let place = hitGridPlaceOf(base);
    let spread = HIT_GRID_CELL_SPREAD * place.size;
    let boxes = min(splitRcFrame.changeCount, SPLIT_RC_MAX_CHANGE_BOXES);
    for (var index = 0u; index < boxes; index++) {
        let box = splitRcFrame.changeBoxes[index];
        let towards = (box.min + box.max) * 0.5 - place.centre;
        let radius = length(box.max - box.min) * 0.5 + spread;
        let distance = length(towards);
        if (distance <= radius) {
            return true;
        }
        let widest = HIT_GRID_GATHER_HALF_ANGLE + asin(radius / distance);
        if (widest >= HIT_GRID_PI || dot(towards / distance, place.axis) >= cos(widest)) {
            return true;
        }
    }
    return false;
}

// One thread a cell (HitGridTable.resolve in hit-grid-rule.ts). In a frame with changes, with the
// response on, a cell they touch first keeps at most HIT_GRID_CHANGE_KEPT_SAMPLES of its held samples
// (cutHeldSamples()), sampled this frame or not. Then a cell that got samples blends their mean into
// its running mean (blendFrameMean()); one without a sample for HIT_GRID_MAX_AGE frames is freed,
// every word zeroed. Counts the cells still holding a key and those freed. Nothing else touches the
// grid in this pass, so plain atomic loads and stores do.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn resolveHitGrid(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(num_workgroups) workgroups: vec3u,
    @builtin(local_invocation_index) local: u32,
) {
    let cell = splitRcThreadNumber(id, workgroups);
    // The same for every thread: a still frame, or one with the response off, skips the test.
    let reacts = HIT_GRID_CHANGE_RESPONSE && splitRcFrameHasChanges();
    // No early return: every thread of the workgroup must reach the barrier below.
    if (cell < HIT_GRID_CELLS) {
        let base = hitGridCellBase(cell);
        if (atomicLoad(&hitGrid[base + HIT_GRID_CHECKSUM]) != HIT_GRID_EMPTY) {
            let count = atomicLoad(&hitGrid[base + HIT_GRID_FRAME_COUNT]);
            let frame = splitRcFrame.frame;
            var heldBefore = hitGridLoadFloat(base + HIT_GRID_HELD_SAMPLES);
            if (reacts && heldBefore > HIT_GRID_CHANGE_KEPT_SAMPLES && hitGridTouchedByChanges(base)) {
                // Stored now as well, so a cell with no sample this frame keeps the cut for its next one.
                heldBefore = HIT_GRID_CHANGE_KEPT_SAMPLES;
                atomicStore(&hitGrid[base + HIT_GRID_HELD_SAMPLES], bitcast<u32>(heldBefore));
            }
            if (count > 0u) {
                let sum = vec3f(hitGridLoadFloat(base + HIT_GRID_FRAME_SUM), hitGridLoadFloat(base + HIT_GRID_FRAME_SUM + 1u), hitGridLoadFloat(base + HIT_GRID_FRAME_SUM + 2u));
                let before = vec3f(hitGridLoadFloat(base + HIT_GRID_IRRADIANCE), hitGridLoadFloat(base + HIT_GRID_IRRADIANCE + 1u), hitGridLoadFloat(base + HIT_GRID_IRRADIANCE + 2u));
                let held = min(heldBefore + f32(count), HIT_GRID_MAX_SAMPLES);
                let weight = min(f32(count) / held, 1.0);
                let irradiance = before + (sum / f32(count) - before) * weight;
                for (var channel = 0u; channel < 3u; channel++) {
                    atomicStore(&hitGrid[base + HIT_GRID_IRRADIANCE + channel], bitcast<u32>(irradiance[channel]));
                    atomicStore(&hitGrid[base + HIT_GRID_FRAME_SUM + channel], 0u);
                }
                atomicStore(&hitGrid[base + HIT_GRID_HELD_SAMPLES], bitcast<u32>(held));
                atomicStore(&hitGrid[base + HIT_GRID_FRAME_COUNT], 0u);
                atomicStore(&hitGrid[base + HIT_GRID_LAST_SAMPLED], frame);
                atomicAdd(&liveInWorkgroup, 1u);
            } else if (frame - atomicLoad(&hitGrid[base + HIT_GRID_LAST_SAMPLED]) >= HIT_GRID_MAX_AGE) {
                for (var offset = 1u; offset < HIT_GRID_CELL_WORDS; offset++) {
                    atomicStore(&hitGrid[base + offset], 0u);
                }
                atomicStore(&hitGrid[base + HIT_GRID_CHECKSUM], HIT_GRID_EMPTY);
                atomicAdd(&freedInWorkgroup, 1u);
            } else {
                atomicAdd(&liveInWorkgroup, 1u);
            }
        }
    }
    workgroupBarrier();
    if (local == 0u) {
        let live = atomicLoad(&liveInWorkgroup);
        let freed = atomicLoad(&freedInWorkgroup);
        if (live > 0u) {
            atomicAdd(&hitGrid[HIT_GRID_LIVE], live);
        }
        if (freed > 0u) {
            atomicAdd(&hitGrid[HIT_GRID_FREED], freed);
        }
    }
}
`;
}
