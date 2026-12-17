/**
 * Ray splitting and history in WGSL (sections 5 and 5.2 of the paper).
 *
 * A traced ray says something about every cascade up to the one its hit
 * lands in. For the probes of its surface's cell, in its own direction:
 * - the cascade whose interval holds the hit gets the hit's radiance: the
 *   interval is blocked there, and that is what it shows;
 * - every nearer cascade gets "a ray passed": its interval is clear;
 * - farther cascades get nothing, since the ray never reached them. The
 *   paper weighs extending the hit to them and rejects it as biased.
 * A ray that leaves the scene passes every interval but the last, which has
 * no far end and takes the sky's radiance.
 *
 * The passes, in the order `deposits.ts` runs them:
 * 1. every direction of every living probe ages: its sums shrink by the
 *    decay unless they are held, and a probe new in its slot starts empty
 *    (`history.ts` has the rule and its reasons);
 * 2. every ray adds itself to its directions' sums ("atomically add the
 *    radiance and transmittance contributions, and increment the count",
 *    section 5). With the second bounce on, the rays that start at last
 *    frame's hits add themselves the same way, in a pass of their own.
 *
 * How a ray adds itself is one piece of WGSL, `SPLIT_RC_DEPOSIT_WGSL`, that
 * the passes of step 2 and the platform's fused trace-and-deposit kernel
 * (`platform-fused-trace.ts`) both include: on that path the kernel that
 * traces a ray deposits it, and the passes of step 2 are not compiled.
 *
 * The sums are floats, and many rays add to one sum at once. WGSL has atomic
 * adds for integers only, so a sum is kept as a float's bits in an integer
 * and added to with compare-and-swap: read the bits, add as floats, write
 * back if no other ray wrote in between, else try again. The rays add
 * straight into the history this way, with no second copy of it for the
 * frame. That is cheap while the rays spread over a probe's many sums. A
 * probe's one count of rays seen is another matter: every ray of the probe
 * adds to it, so it is counted as a whole number with a plain atomic add, in
 * the probe's record, and folded into the float once a frame (`addRaySeen`).
 */

import { LINEAR_WORKGROUP_SIZE, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../dispatch.ts';
import type { SplitRcHistorySettings } from '../history.ts';
import { wgslFloat } from './math.ts';
import { splitRcPassWgsl, splitRcScreenWgsl } from './probes.ts';
import { SPLIT_RC_RESULT_WGSL, type SplitRcRayPlacement } from '../transport.ts';
import { splitRcLaneBindingsWgsl, SPLIT_RC_RAY_WGSL } from './rays.ts';

/** The bind groups of the deposit passes. Group 0 is the probe storage in every Split RC pass. */
export const DEPOSIT_GROUP = { probes: 0, pass: 1, light: 2, screen: 3 } as const;

/**
 * Bindings of the group with the deposit passes' own data. The pass that
 * ages the history binds only the sums. `binSumsHigh` is there only when the
 * sums are bound as two ranges (`BinSumsBinding`).
 */
export const LIGHT_GROUP_BINDING = { binSums: 0, rays: 1, lanes: 2, binSumsHigh: 3 } as const;

/** Bytes of a direction's sums: five floats. `BIN_SUMS_FLOAT` gives the float offsets of its fields. */
export const BIN_SUMS_BYTES = 20;
export const BIN_SUMS_FLOAT = { radiance: 0, passed: 3, rays: 4 } as const;

/**
 * Frames a second-bounce probe stays after a ray was last deposited into
 * it. No pixel asks for such a probe, so without this it would be freed the
 * frame after it was made, before it had any light to give. Chandra's
 * number (`rc.rs:52`, `secondary_lifetime`).
 */
export const SECONDARY_PROBE_FRAMES = 10;

/**
 * The most radiance a ray adds to a sum, per colour channel. Not a limit on
 * light: no real radiance comes near it. It keeps a sum finite. Two rays of
 * 2e38 would add up past the largest float to infinity, which never shrinks
 * again and turns the merge's products into not-a-number. A sum stops
 * growing by itself near 2²⁴ times its largest ray (a float has 24 bits), so
 * with this bound it stays under 2e37.
 */
export const MAX_RAY_RADIANCE = 1e30;

/**
 * The most threads that share one probe's directions in the ageing pass. A
 * slot without a probe then costs 64 threads that stop at once, not one
 * thread a direction (the port's arrangement).
 */
export const AGE_THREADS_PER_PROBE = 64;

/**
 * The history settings as WGSL constants. A change of settings means new
 * shaders. With the response to scene changes off, `SPLIT_RC_CHANGE_RESPONSE`
 * is false and the ageing pass's change code is dead code the compiler
 * drops.
 */
export function splitRcHistoryWgsl(history: SplitRcHistorySettings): string {
    return /* wgsl */ `
// Factor a direction's sums, and a probe's rays seen, shrink by each frame.
const SPLIT_RC_DECAY = ${wgslFloat(history.decay)};
// A direction's sums do not shrink while they hold this many rays or fewer.
const SPLIT_RC_HELD_RAYS = ${wgslFloat(history.heldRays)};
// Whether the history responds to scene changes (changeKeptRays in history.ts), and the rays a
// direction whose span crosses a change keeps at most (0 when there is no response).
const SPLIT_RC_CHANGE_RESPONSE = ${history.changeKeptRays !== null};
const SPLIT_RC_CHANGE_KEPT_RAYS = ${wgslFloat(history.changeKeptRays ?? 0)};
`;
}

/**
 * How the ageing pass tells which directions of a probe cross the frame's
 * scene changes: `spanCrossesBox()` in `history.ts`, split into what is
 * worked out once a probe (`splitRcProbeChanges`) and once a direction
 * (`splitRcCrossesChange`). Needs the store's shader head and the history
 * constants before it.
 */
const SPLIT_RC_CHANGE_TEST_WGSL = /* wgsl */ `
// Half the square root of 3: a cube's half-diagonal over its side.
const SPLIT_RC_HALF_SQRT_3 = ${wgslFloat(Math.sqrt(3) / 2)};
// The frame's changes as one probe sees them.
struct SplitRcProbeChanges {
    // Every direction of the probe crosses a change: one with no bounds, or a box the probe is in.
    all: bool,
    // The boxes whose bounding sphere reaches the probe's cascade's interval: in xyz the unit axis
    // from the probe to the sphere's centre, in w the cosine of the widest angle from it at which a
    // direction's cone still touches the sphere. The first 'count' hold one.
    count: u32,
    axes: array<vec4f, SPLIT_RC_MAX_CHANGE_BOXES>,
}

// Half-angle of the cone a direction of a cascade stands for: the cone of the same solid angle,
// 4 pi / directions, so acos(1 - 2 / directions) (coneHalfAngle() in history.ts).
fn splitRcConeHalfAngle(cascade: u32) -> f32 {
    return acos(1.0 - 2.0 / f32(SPLIT_RC_BINS[cascade]));
}

// How far from a probe's centre its rays may start (probeOriginSpread() in history.ts): anywhere in
// its cell, half the cell's diagonal from the centre, and back along the surface's normal by at
// most the key's offset, a share of the first cascade's spacing (splitRcSurfaceCell).
fn splitRcOriginSpread(level: i32, cascade: u32) -> f32 {
    return SPLIT_RC_HALF_SQRT_3 * splitRcProbeSpacing(level, cascade) + SPLIT_RC_KEY_OFFSET * splitRcProbeSpacing(level, 0u);
}

// What the frame's changes mean for a probe of a cascade at 'position', once for all its
// directions. Each box is tested by its bounding sphere, widened by how far the probe's rays may
// start from its centre: centre c, radius R (half its diagonal plus the spread), at distance d
// from the probe. The sphere must reach the cascade's interval [near, far] (d + R >= near,
// d - R <= far). Then a probe inside the sphere (d <= R) has every direction crossing it, and
// otherwise a direction crosses it within the cone's half-angle plus the sphere's angular radius,
// asin(R / d), of the axis to c. spanCrossesBox() in history.ts says why the widening is enough,
// and what is still approximate (a bin's corners reach a little past its cone).
fn splitRcProbeChanges(position: vec3f, level: i32, cascade: u32) -> SplitRcProbeChanges {
    var changes: SplitRcProbeChanges;
    changes.all = splitRcFrame.changeEverywhere != 0u;
    changes.count = 0u;
    if (changes.all) {
        return changes;
    }
    // The interval's near end is the cascade below's far end; the last cascade has no far end.
    var near = 0.0;
    if (cascade > 0u) {
        near = splitRcIntervalEnd(level, cascade - 1u);
    }
    let hasFar = cascade + 1u < SPLIT_RC_CASCADES;
    var far = 0.0;
    if (hasFar) {
        far = splitRcIntervalEnd(level, cascade);
    }
    let halfAngle = splitRcConeHalfAngle(cascade);
    let spread = splitRcOriginSpread(level, cascade);
    let boxes = min(splitRcFrame.changeCount, SPLIT_RC_MAX_CHANGE_BOXES);
    for (var index = 0u; index < boxes; index++) {
        let box = splitRcFrame.changeBoxes[index];
        let towards = (box.min + box.max) * 0.5 - position;
        let radius = length(box.max - box.min) * 0.5 + spread;
        let distance = length(towards);
        if (distance + radius < near || (hasFar && distance - radius > far)) {
            continue;
        }
        if (distance <= radius) {
            changes.all = true;
            return changes;
        }
        // Below pi: the half-angle is at most pi / 2 (two directions) and asin(R / d) below it.
        let widest = min(halfAngle + asin(radius / distance), SPLIT_RC_PI);
        changes.axes[changes.count] = vec4f(towards / distance, cos(widest));
        changes.count++;
    }
    return changes;
}

// Whether a direction (its unit centre) of the probe 'changes' was worked out for crosses a change.
// Within the widest angle of an axis is a cosine at least the widest's.
fn splitRcCrossesChange(changes: SplitRcProbeChanges, direction: vec3f) -> bool {
    if (changes.all) {
        return true;
    }
    for (var index = 0u; index < changes.count; index++) {
        if (dot(direction, changes.axes[index].xyz) >= changes.axes[index].w) {
            return true;
        }
    }
    return false;
}
`;

/**
 * How a pass binds the history. It is one buffer, and normally one binding.
 * A device binds at most `maxStorageBufferBindingSize` bytes of a buffer in
 * one binding (128 MiB unless more was asked for), and the history is 157
 * MiB at the default settings, so on such a device the same buffer is bound
 * as two ranges, cut at `cutBin` (`binSumsRanges()` in `deposits.ts`). That
 * costs a binding, not a buffer, and the values are the same either way.
 */
export interface BinSumsBinding {
    group: number;
    /** The whole buffer, or with a cut the directions before it. */
    binding: number;
    /** The directions from the cut on. Only read with a cut. */
    highBinding: number;
    /** The first direction of the second range, or null for one binding. */
    cutBin: number | null;
}

/** What a compare-and-swap found (WGSL's own result type has no name a function could return). */
const BIN_SUM_EXCHANGE_WGSL = /* wgsl */ `
struct BinSumExchange {
    old: u32,
    exchanged: bool,
}`;

/**
 * The history for the passes that write it (ageing, the deposits, the fused
 * kernel): each float as its bits in an atomic integer, behind three
 * functions, so a pass reads the same whether the buffer is bound whole or
 * as two ranges.
 */
export function splitRcAtomicBinSumsWgsl({ group, binding, highBinding, cutBin }: BinSumsBinding): string {
    if (cutBin === null) {
        return /* wgsl */ `
// The sums of every direction of every probe slot of every cascade, each float as its bits: five
// a direction, and SPLIT_RC_BIN_OFFSET and SPLIT_RC_BINS say where a probe's are.
@group(${group}) @binding(${binding}) var<storage, read_write> binSums: array<atomic<u32>>;
${BIN_SUM_EXCHANGE_WGSL}

fn binSumLoad(sum: u32) -> u32 {
    return atomicLoad(&binSums[sum]);
}

fn binSumStore(sum: u32, bits: u32) {
    atomicStore(&binSums[sum], bits);
}

fn binSumExchange(sum: u32, held: u32, next: u32) -> BinSumExchange {
    let result = atomicCompareExchangeWeak(&binSums[sum], held, next);
    return BinSumExchange(result.old_value, result.exchanged);
}
`;
    }
    return /* wgsl */ `
// The sums of every direction of every probe slot of every cascade, each float as its bits. One
// buffer, larger than this device binds at once, so bound as two ranges: the sums before
// BIN_SUMS_CUT, and those from it on (BinSumsBinding in wgsl/deposits.ts).
@group(${group}) @binding(${binding}) var<storage, read_write> binSumsLow: array<atomic<u32>>;
@group(${group}) @binding(${highBinding}) var<storage, read_write> binSumsHigh: array<atomic<u32>>;
// The first sum of the second range.
const BIN_SUMS_CUT = ${cutBin * (BIN_SUMS_BYTES / 4)}u;
${BIN_SUM_EXCHANGE_WGSL}

fn binSumLoad(sum: u32) -> u32 {
    if (sum < BIN_SUMS_CUT) {
        return atomicLoad(&binSumsLow[sum]);
    }
    return atomicLoad(&binSumsHigh[sum - BIN_SUMS_CUT]);
}

fn binSumStore(sum: u32, bits: u32) {
    if (sum < BIN_SUMS_CUT) {
        atomicStore(&binSumsLow[sum], bits);
    } else {
        atomicStore(&binSumsHigh[sum - BIN_SUMS_CUT], bits);
    }
}

fn binSumExchange(sum: u32, held: u32, next: u32) -> BinSumExchange {
    if (sum < BIN_SUMS_CUT) {
        let low = atomicCompareExchangeWeak(&binSumsLow[sum], held, next);
        return BinSumExchange(low.old_value, low.exchanged);
    }
    let high = atomicCompareExchangeWeak(&binSumsHigh[sum - BIN_SUMS_CUT], held, next);
    return BinSumExchange(high.old_value, high.exchanged);
}
`;
}

/**
 * The history for a pass that only reads it (the merge): `binSumsOf(bin)`
 * gives a direction's sums, whether the buffer is bound whole or as two
 * ranges. Needs `SPLIT_RC_BIN_SUMS_WGSL` before it.
 */
export function splitRcReadBinSumsWgsl({ group, binding, highBinding, cutBin }: BinSumsBinding): string {
    if (cutBin === null) {
        return /* wgsl */ `
// Each direction's history, as the deposit passes left it.
@group(${group}) @binding(${binding}) var<storage, read> binSums: array<SplitRcBinSums>;

fn binSumsOf(bin: u32) -> SplitRcBinSums {
    return binSums[bin];
}
`;
    }
    return /* wgsl */ `
// Each direction's history, as the deposit passes left it. One buffer, larger than this device
// binds at once, so bound as two ranges: the directions before BIN_SUMS_CUT_BIN, and those from it on.
@group(${group}) @binding(${binding}) var<storage, read> binSumsLow: array<SplitRcBinSums>;
@group(${group}) @binding(${highBinding}) var<storage, read> binSumsHigh: array<SplitRcBinSums>;
// The first direction of the second range.
const BIN_SUMS_CUT_BIN = ${cutBin}u;

fn binSumsOf(bin: u32) -> SplitRcBinSums {
    if (bin < BIN_SUMS_CUT_BIN) {
        return binSumsLow[bin];
    }
    return binSumsHigh[bin - BIN_SUMS_CUT_BIN];
}
`;
}

/**
 * A direction's sums as a pass reads them that does not add to them (the
 * merge, the shading). The deposit passes bind the same buffer as bare
 * integers holding these floats' bits, to add to them atomically.
 */
export const SPLIT_RC_BIN_SUMS_WGSL = /* wgsl */ `
// A direction's history: sums over the frames (BinSums in history.ts). Five plain floats, since a
// vec3f would pad the record from 20 bytes to 32.
struct SplitRcBinSums {
    // Radiance of the rays that hit inside the cascade's interval.
    red: f32,
    green: f32,
    blue: f32,
    // Rays that passed the interval. Over 'rays', the interval's transmittance.
    passed: f32,
    // Rays the sums hold. A fraction once the sums have shrunk.
    rays: f32,
}
`;

/**
 * How a traced ray adds itself to the history: the functions the deposit
 * passes and the fused trace-and-deposit kernel share. Whoever includes it
 * declares, before it: the store's shader head (math, layout, probe
 * storage), the screen (`splitRcScreenWgsl`), `SplitRcResult`
 * (`SPLIT_RC_RESULT_WGSL`), and the sums' atomic functions
 * (`splitRcAtomicBinSumsWgsl`).
 */
export const SPLIT_RC_DEPOSIT_WGSL = /* wgsl */ `
// Frames a second-bounce probe stays after a ray was last deposited into it (SECONDARY_PROBE_FRAMES in wgsl/deposits.ts).
const SECONDARY_PROBE_FRAMES = ${SECONDARY_PROBE_FRAMES}u;
// The most a ray adds to a sum, so that sums stay finite (MAX_RAY_RADIANCE in wgsl/deposits.ts).
const MAX_RAY_RADIANCE = ${wgslFloat(MAX_RAY_RADIANCE)};

// Floats a direction's sums take, and where each sum is among them (SplitRcBinSums, as bits).
const BIN_SUMS_FLOATS = ${BIN_SUMS_BYTES / 4}u;
const BIN_RADIANCE = ${BIN_SUMS_FLOAT.radiance}u;
const BIN_PASSED = ${BIN_SUMS_FLOAT.passed}u;
const BIN_RAYS = ${BIN_SUMS_FLOAT.rays}u;

// Adds to one of the sums. Other rays may be adding to it at this moment, so the new bits are
// written only if the sum still holds the bits that were read. A write that loses, or that WGSL's
// weak exchange refuses for no reason, is tried again with the bits now there.
fn addToSum(sum: u32, amount: f32) {
    var held = binSumLoad(sum);
    loop {
        let exchange = binSumExchange(sum, held, bitcast<u32>(bitcast<f32>(held) + amount));
        if (exchange.exchanged) {
            break;
        }
        held = exchange.old;
    }
}

// Counts a ray for its probe: one atomic add to the probe's whole-number count of this frame's
// rays (beside its level, SPLIT_RC_PROBE_LEVEL_AND_FRAME_RAYS), which the next frame's ageHistory folds into its rays seen.
// It is not a compare-and-swap on the float, as the sums' adds are, because every ray of a probe
// adds here: thousands at once in the last cascade, each retry making more retries. When this add
// was a compare-and-swap it took over half of the solver's frame (NOTES, 2026-11-28).
fn addRaySeen(probe: u32) {
    atomicAdd(&splitRcStorage[splitRcProbeWord(probe, SPLIT_RC_PROBE_LEVEL_AND_FRAME_RAYS)], 1u << SPLIT_RC_PROBE_LEVEL_BITS);
}

// Whether a result's radiance and distance are finite numbers.
fn isFiniteResult(result: SplitRcResult) -> bool {
    return splitRcAreFinite(vec4f(result.radiance, result.distance));
}

// Adds a ray to its direction of one probe: its radiance if it hit inside the probe's cascade's
// interval, or that it passed.
fn depositIntoProbe(cascade: u32, slot: u32, direction: vec3f, radiance: vec3f, hitInside: bool) {
    addRaySeen(splitRcProbeIndex(cascade, slot));
    let bin = splitRcBinOf(direction, splitRcPolarResolution(cascade));
    let first = (SPLIT_RC_BIN_OFFSET[cascade] + slot * SPLIT_RC_BINS[cascade] + bin) * BIN_SUMS_FLOATS;
    addToSum(first + BIN_RAYS, 1.0);
    if (!hitInside) {
        addToSum(first + BIN_PASSED, 1.0);
        return;
    }
    for (var channel = 0u; channel < 3u; channel++) {
        // Only light is added. Most rays of a dark scene carry none in some channel, and an add of 0
        // still costs; and a negative value, which a transport should not return, must not take light away.
        if (radiance[channel] > 0.0) {
            addToSum(first + BIN_RADIANCE + channel, min(radiance[channel], MAX_RAY_RADIANCE));
        }
    }
}

// Splits a ray among the cascades, for the probes of one first-cascade cell in one level of detail
// (section 5; compute_deposit_ray() and deposit_split() in Chandra). 'result' is the transport's.
// 'keepFrames' above 0 also tells the first-cascade probe to stay that many frames (splitRcKeepProbe).
fn depositFromCell(firstCell: vec3i, level: i32, direction: vec3f, result: SplitRcResult, keepFrames: u32) {
    let hitCascade = splitRcCascadeOfDistance(level, result.distance);
    // The cell of a cascade's probe is the cell around the one of the cascade below: the same walk
    // the probes took when they asked for each other.
    var cell = firstCell;
    for (var cascade = 0u; cascade <= hitCascade; cascade++) {
        // A cascade whose pool was full may lack the probe. The ray still counts for the others.
        let slot = splitRcLookup(cascade, splitRcKeyOf(cell, level));
        if (slot != SPLIT_RC_NO_SLOT) {
            if (cascade == 0u && keepFrames > 0u) {
                splitRcKeepProbe(slot, keepFrames);
            }
            depositIntoProbe(cascade, slot, direction, result.radiance, cascade == hitCascade);
        }
        cell = splitRcParentCell(cell);
    }
}

// Adds a ray from the screen to the probes of its pixel's surface, in each level of detail the
// surface uses. 'source' is the lane's: the pixel the ray starts at (y x screen width + x).
fn depositPixelRay(source: u32, direction: vec3f, result: SplitRcResult) {
    let width = textureDimensions(splitRcWorldPosition).x;
    let surface = splitRcPixelSurface(vec2u(source % width, source / width));
    if (!surface.valid) {
        return;
    }
    // The transport promises finite results. One that is not would sit in a direction's sums for
    // dozens of frames, so the ray is dropped.
    if (!isFiniteResult(result)) {
        return;
    }
    // The ray was drawn in one level, but a surface that blends two levels has probes in both, and
    // both need its light.
    let levels = splitRcLevelsOf(surface.position, splitRcFrame.camera, splitRcLevelBias());
    for (var i = 0u; i < 2u; i++) {
        if (levels.weight[i] > 0.0) {
            // A probe a pixel asked for lives this frame anyway: no keeping.
            depositFromCell(splitRcSurfaceCell(surface.position, surface.normal, levels.level[i], 0u), levels.level[i], direction, result, 0u);
        }
    }
}

// Adds a ray of the second bounce, which starts at one of last frame's hits, to the second-bounce
// probe there. 'key' is the lane's source: that probe's key. No pixel may ever see such a probe,
// so the ray tells it to stay.
fn depositHitRay(key: u32, direction: vec3f, result: SplitRcResult) {
    if (!isFiniteResult(result)) {
        return;
    }
    let place = splitRcDecodeKey(key, splitRcFrame.camera, 0u);
    depositFromCell(place.cell, place.level, direction, result, SECONDARY_PROBE_FRAMES);
}
`;

/**
 * The deposit passes. Needs the store's shader head (math, layout, probe
 * storage in group 0) before it.
 */
export function splitRcDepositPassesWgsl(history: SplitRcHistorySettings, placement: SplitRcRayPlacement, cutBin: number | null = null): string {
    return /* wgsl */ `
${splitRcPassWgsl(DEPOSIT_GROUP.pass)}
${splitRcScreenWgsl(DEPOSIT_GROUP.screen)}
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${splitRcHistoryWgsl(history)}
${SPLIT_RC_CHANGE_TEST_WGSL}

const AGE_THREADS_PER_PROBE = ${AGE_THREADS_PER_PROBE}u;

${splitRcAtomicBinSumsWgsl({ group: DEPOSIT_GROUP.light, binding: LIGHT_GROUP_BINDING.binSums, highBinding: LIGHT_GROUP_BINDING.binSumsHigh, cutBin })}
// One ray a lane, as the ray passes left them, and one record a lane: where its ray starts from,
// and what the transport found for it.
${splitRcLaneBindingsWgsl(placement, { group: DEPOSIT_GROUP.light, rays: LIGHT_GROUP_BINDING.rays, lanes: LIGHT_GROUP_BINDING.lanes, access: 'read' })}
${SPLIT_RC_DEPOSIT_WGSL}

// 1, for every cascade, before the frame's rays: ages each living probe's directions and its rays
// seen (ageBin() and ageRaysSeen() in history.ts), and in a frame with scene changes shortens the
// directions that cross one (shortenBin()). Up to AGE_THREADS_PER_PROBE threads a slot, each with
// every that-many-th direction. No ray adds while this runs, so plain loads and stores do.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn ageHistory(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let cascade = splitRcPass.cascade;
    let bins = SPLIT_RC_BINS[cascade];
    let threadsPerProbe = min(bins, AGE_THREADS_PER_PROBE);
    let thread = splitRcThreadNumber(id, workgroups);
    let slot = thread / threadsPerProbe;
    if (slot >= SPLIT_RC_CAPACITY[cascade] || !splitRcIsAlive(cascade, slot)) {
        return;
    }
    let probe = splitRcProbeIndex(cascade, slot);
    // A probe that took its slot this frame starts empty: the slot still holds its last probe's sums.
    let isNew = splitRcProbeBorn(probe) == splitRcFrame.frame;
    let firstBin = SPLIT_RC_BIN_OFFSET[cascade] + slot * bins;
    let firstOfThread = thread % threadsPerProbe;

    // The response to scene changes, only in a frame that has some: a still frame skips all of it
    // (the same for every thread). A new probe has no history to shorten. What the changes mean for
    // the probe is worked out once here, not once a direction.
    let reacts = SPLIT_RC_CHANGE_RESPONSE && !isNew && splitRcFrameHasChanges();
    var changes: SplitRcProbeChanges;
    if (reacts) {
        let level = splitRcProbeLevel(probe);
        changes = splitRcProbeChanges(splitRcProbePosition(splitRcProbeCell(probe), level, cascade), level, cascade);
    }

    for (var bin = firstOfThread; bin < bins; bin += threadsPerProbe) {
        let first = (firstBin + bin) * BIN_SUMS_FLOATS;
        let rays = bitcast<f32>(binSumLoad(first + BIN_RAYS));
        // Sums that hold few rays are held: they stay as they are.
        let shrinks = rays > SPLIT_RC_HELD_RAYS;
        let ageFactor = select(1.0, SPLIT_RC_DECAY, shrinks);
        // After ageing, a direction whose span crosses a change keeps at most
        // SPLIT_RC_CHANGE_KEPT_RAYS rays' worth of its sums: held directions too, since holding is
        // about rays too few to fade, not about light that is out of date.
        var keptShare = 1.0;
        if (reacts) {
            let agedRays = rays * ageFactor;
            let kept = select(SPLIT_RC_CHANGE_KEPT_RAYS, splitRcFrame.motionKeptRays, splitRcFrame.motionKeptRays >= 0.0);
            if (agedRays > kept && splitRcCrossesChange(changes, splitRcBinDirection(bin, splitRcPolarResolution(cascade)))) {
                keptShare = kept / agedRays;
            }
        }
        if (!isNew && !shrinks && keptShare == 1.0) {
            continue;
        }
        for (var sum = first; sum < first + BIN_SUMS_FLOATS; sum++) {
            // The bits of 0.0 for a new probe, whatever the slot held.
            var bits = 0u;
            if (!isNew) {
                // Aged first, then shortened, as the CPU's rule does it (a share of 1 changes nothing).
                bits = bitcast<u32>(bitcast<f32>(binSumLoad(sum)) * ageFactor * keptShare);
            }
            binSumStore(sum, bits);
        }
    }

    // One thread of the probe's also folds last frame's count of rays into its rays seen, shrinks
    // the total, and starts this frame's count at 0. A new probe has no rays in either.
    if (firstOfThread == 0u) {
        splitRcSetRaysSeen(probe, splitRcRaysSeen(cascade, slot) * SPLIT_RC_DECAY);
        atomicAnd(&splitRcStorage[splitRcProbeWord(probe, SPLIT_RC_PROBE_LEVEL_AND_FRAME_RAYS)], SPLIT_RC_PROBE_LEVEL_MASK);
    }
}

// 2. Every ray adds itself to the probes of its surface, in each level of detail the surface uses.
// One thread a ray lane.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn depositRays(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&lanes)) {
        return;
    }
    let source = lanes[lane].source;
    if (source == SPLIT_RC_NO_RAY) {
        return;
    }
    let result = splitRcResultOf(lanes[lane].result);
    depositPixelRay(source, splitRcLaneRay(lane).direction, result);
}

// The second bounce's deposit (section 6, "Multibounce"; compute_secondary_rays() in Chandra): the
// lanes hold rays that start at last frame's hits (wgsl/bounce.ts), and each lane's source is the
// key of the second-bounce probe at its hit, not a pixel. No pixel may ever see such a probe, so
// the ray tells it to stay. One thread a ray lane.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn depositHitRays(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&lanes)) {
        return;
    }
    let key = lanes[lane].source;
    if (key == SPLIT_RC_NO_RAY) {
        return;
    }
    let result = splitRcResultOf(lanes[lane].result);
    depositHitRay(key, splitRcLaneRay(lane).direction, result);
}
`;
}
