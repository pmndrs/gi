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
 * Two passes, in the order `deposits.ts` runs them:
 * 1. every ray adds itself to its directions' sums for this frame. WGSL adds
 *    atomically only to integers, so radiance is summed in whole steps
 *    (`radianceSteps()` in `history.ts`);
 * 2. every direction of every living probe folds the frame's sums into its
 *    history, and empties them for the next frame. `history.ts` has the
 *    rule and its reasons.
 */

import { LINEAR_WORKGROUP_SIZE, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../dispatch.ts';
import { MAX_BIN_RAYS, radianceSteps, type SplitRcHistorySettings } from '../history.ts';
import { wgslFloat } from './math.ts';
import { splitRcPassWgsl, splitRcScreenWgsl } from './probes.ts';
import { SPLIT_RC_RAY_WGSL } from './rays.ts';

/** The bind groups of the deposit passes. Group 0 is the probe storage in every Split RC pass. */
export const DEPOSIT_GROUP = { probes: 0, pass: 1, light: 2, screen: 3 } as const;

/**
 * Bindings of the group with the deposit passes' own data. The pass that
 * deposits binds the first five, the pass that accumulates the last three:
 * a pipeline may bind eight storage buffers in all, and group 0 has three.
 */
export const LIGHT_GROUP_BINDING = { rays: 0, raySources: 1, results: 2, binDeposits: 3, probeLight: 4, binSums: 5 } as const;

/** Bytes of what a frame adds to a direction (`SplitRcBinDeposit`), and the word offsets of its fields. */
export const BIN_DEPOSIT_BYTES = 20;
export const BIN_DEPOSIT_WORD = { radiance: 0, passed: 3, rays: 4 } as const;

/** Bytes of a direction's history (`SplitRcBinSums`), and the float offsets of its fields. */
export const BIN_SUMS_BYTES = 20;
export const BIN_SUMS_FLOAT = { radiance: 0, passed: 3, rays: 4 } as const;

/** Bytes of a probe's ray counts (`SplitRcProbeLight`), and the word offsets of its fields. */
export const PROBE_LIGHT_BYTES = 8;
export const PROBE_LIGHT_WORD = { deposited: 0, raysSeen: 1 } as const;

/**
 * The most threads that share one probe's directions in the accumulate
 * pass. A slot without a probe then costs 64 threads that stop at once, not
 * one thread a direction (the port's arrangement).
 */
export const ACCUMULATE_THREADS_PER_PROBE = 64;

/** The history settings as WGSL constants. A change of settings means new shaders. */
export function splitRcHistoryWgsl(history: SplitRcHistorySettings): string {
    return /* wgsl */ `
// Factor a direction's sums, and a probe's rays seen, shrink by each frame.
const SPLIT_RC_DECAY = ${wgslFloat(history.decay)};
// A direction's sums do not shrink while they hold this many rays or fewer.
const SPLIT_RC_HELD_RAYS = ${wgslFloat(history.heldRays)};
// A ray's radiance is clamped to this, and summed in whole steps of 1 / SPLIT_RC_RADIANCE_STEPS.
const SPLIT_RC_MAX_RADIANCE = ${wgslFloat(history.maxRadiance)};
const SPLIT_RC_RADIANCE_STEPS = ${wgslFloat(radianceSteps(history.maxRadiance))};
// The most rays a direction takes in a frame: with the two constants above, as many as a 32-bit sum holds.
const SPLIT_RC_MAX_BIN_RAYS = ${MAX_BIN_RAYS}u;
`;
}

/**
 * The deposit passes. Needs the store's shader head (math, layout, probe
 * storage in group 0) before it.
 */
export function splitRcDepositPassesWgsl(history: SplitRcHistorySettings): string {
    return /* wgsl */ `
${splitRcPassWgsl(DEPOSIT_GROUP.pass)}
${splitRcScreenWgsl(DEPOSIT_GROUP.screen)}
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${splitRcHistoryWgsl(history)}

// What this frame's rays added to one direction of one probe. Whole numbers: WGSL has no atomic
// add for floats.
struct SplitRcBinDeposit {
    // Radiance of the rays that hit inside the cascade's interval, summed in steps, per colour channel.
    radiance: array<atomic<u32>, 3>,
    // Rays that passed the interval without a hit.
    passed: atomic<u32>,
    // All rays that arrived. Those past SPLIT_RC_MAX_BIN_RAYS added to nothing else.
    rays: atomic<u32>,
}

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

struct SplitRcProbeLight {
    // Rays deposited into any of the probe's directions this frame.
    deposited: atomic<u32>,
    // The same over the frames, shrinking by the decay. The merge and the shading weigh a probe by it.
    raysSeen: f32,
}

const ACCUMULATE_THREADS_PER_PROBE = ${ACCUMULATE_THREADS_PER_PROBE}u;

// One ray a lane, as the ray passes left them, and the pixel each starts from.
@group(${DEPOSIT_GROUP.light}) @binding(${LIGHT_GROUP_BINDING.rays}) var<storage, read> rays: array<SplitRcRay>;
@group(${DEPOSIT_GROUP.light}) @binding(${LIGHT_GROUP_BINDING.raySources}) var<storage, read> raySources: array<u32>;
// What the transport found for each ray: radiance in rgb, hit distance in w, -1 for a ray that left the scene.
@group(${DEPOSIT_GROUP.light}) @binding(${LIGHT_GROUP_BINDING.results}) var<storage, read> results: array<vec4f>;
// One record a direction of every probe slot of every cascade: SPLIT_RC_BIN_OFFSET and SPLIT_RC_BINS say where.
@group(${DEPOSIT_GROUP.light}) @binding(${LIGHT_GROUP_BINDING.binDeposits}) var<storage, read_write> binDeposits: array<SplitRcBinDeposit>;
@group(${DEPOSIT_GROUP.light}) @binding(${LIGHT_GROUP_BINDING.binSums}) var<storage, read_write> binSums: array<SplitRcBinSums>;
// One record a probe slot, in the order of the probe records.
@group(${DEPOSIT_GROUP.light}) @binding(${LIGHT_GROUP_BINDING.probeLight}) var<storage, read_write> probeLight: array<SplitRcProbeLight>;

// Whether every component is a finite number. Tested on the bits: a shader compiler may assume
// floats are finite and drop a test like x == x.
fn isFiniteResult(result: vec4f) -> bool {
    let exponent = vec4u(0x7f800000u);
    return all((bitcast<vec4u>(result) & exponent) != exponent);
}

// A ray's radiance as the whole steps a frame sums (radianceToSteps() in history.ts).
fn radianceToSteps(radiance: vec3f) -> vec3u {
    return vec3u(clamp(radiance, vec3f(0.0), vec3f(SPLIT_RC_MAX_RADIANCE)) * SPLIT_RC_RADIANCE_STEPS + 0.5);
}

// Adds a ray to its direction of one probe: its radiance if it hit inside the probe's cascade's
// interval, or that it passed.
fn depositIntoProbe(cascade: u32, slot: u32, direction: vec3f, radiance: vec3u, hitInside: bool) {
    atomicAdd(&probeLight[splitRcProbeIndex(cascade, slot)].deposited, 1u);
    let bin = splitRcBinOf(direction, splitRcPolarResolution(cascade));
    let index = SPLIT_RC_BIN_OFFSET[cascade] + slot * SPLIT_RC_BINS[cascade] + bin;
    // Every thread is told a different count of rays before it, so at most SPLIT_RC_MAX_BIN_RAYS
    // get past here, and the sums below cannot overflow.
    if (atomicAdd(&binDeposits[index].rays, 1u) >= SPLIT_RC_MAX_BIN_RAYS) {
        return;
    }
    if (!hitInside) {
        atomicAdd(&binDeposits[index].passed, 1u);
        return;
    }
    for (var channel = 0u; channel < 3u; channel++) {
        // Most rays of a dark scene carry no light in some channel, and an atomic add of 0 still costs.
        if (radiance[channel] > 0u) {
            atomicAdd(&binDeposits[index].radiance[channel], radiance[channel]);
        }
    }
}

// Splits a ray among the cascades, for the probes of its surface's cell in one level of detail
// (section 5; compute_deposit_ray() and deposit_split() in Chandra). 'result' is the transport's.
fn depositRay(surface: SplitRcSurface, level: i32, direction: vec3f, result: vec4f) {
    let hitCascade = splitRcCascadeOfDistance(level, result.w);
    let radiance = radianceToSteps(result.rgb);
    // The cell of a cascade's probe is the cell around the one of the cascade below: the same walk
    // the probes took when they asked for each other.
    var cell = splitRcSurfaceCell(surface.position, surface.normal, level, 0u);
    for (var cascade = 0u; cascade <= hitCascade; cascade++) {
        // A cascade whose pool was full may lack the probe. The ray still counts for the others.
        let slot = splitRcLookup(cascade, splitRcKeyOf(cell, level));
        if (slot != SPLIT_RC_NO_SLOT) {
            depositIntoProbe(cascade, slot, direction, radiance, cascade == hitCascade);
        }
        cell = splitRcParentCell(cell);
    }
}

// 1. Every ray adds itself to the probes of its surface, in each level of detail the surface uses.
// One thread a ray lane.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn depositRays(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&raySources)) {
        return;
    }
    let source = raySources[lane];
    if (source == SPLIT_RC_NO_RAY) {
        return;
    }
    let width = textureDimensions(splitRcWorldPosition).x;
    let surface = splitRcPixelSurface(vec2u(source % width, source / width));
    if (!surface.valid) {
        return;
    }
    // The transport promises finite results. One that is not would sit in a direction's sums for
    // dozens of frames, so the ray is dropped.
    let result = results[lane];
    if (!isFiniteResult(result)) {
        return;
    }
    // The ray was drawn in one level, but a surface that blends two levels has probes in both, and
    // both need its light.
    let levels = splitRcLevelsOf(surface.position, splitRcFrame.camera, 0.0);
    for (var i = 0u; i < 2u; i++) {
        if (levels.weight[i] > 0.0) {
            depositRay(surface, levels.level[i], rays[lane].direction, result);
        }
    }
}

// 2, for every cascade: folds the frame's sums into the history of each living probe's directions,
// and the frame's ray count into the probe's rays seen (accumulateBin() and accumulateRaysSeen()
// in history.ts). Up to ACCUMULATE_THREADS_PER_PROBE threads a slot, each with every
// that-many-th direction.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn accumulate(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let cascade = splitRcPass.cascade;
    let bins = SPLIT_RC_BINS[cascade];
    let threadsPerProbe = min(bins, ACCUMULATE_THREADS_PER_PROBE);
    let thread = splitRcThreadNumber(id, workgroups);
    let slot = thread / threadsPerProbe;
    if (slot >= SPLIT_RC_CAPACITY[cascade] || !splitRcIsAlive(cascade, slot)) {
        return;
    }
    let probe = splitRcProbeIndex(cascade, slot);
    // A probe that took its slot this frame starts empty: the slot still holds its last probe's sums.
    let isNew = splitRcProbes[probe].born == splitRcFrame.frame;
    let firstBin = SPLIT_RC_BIN_OFFSET[cascade] + slot * bins;
    let firstOfThread = thread % threadsPerProbe;

    for (var bin = firstOfThread; bin < bins; bin += threadsPerProbe) {
        let index = firstBin + bin;
        var sums = SplitRcBinSums(0.0, 0.0, 0.0, 0.0, 0.0);
        if (!isNew) {
            sums = binSums[index];
            if (sums.rays > SPLIT_RC_HELD_RAYS) {
                sums.red *= SPLIT_RC_DECAY;
                sums.green *= SPLIT_RC_DECAY;
                sums.blue *= SPLIT_RC_DECAY;
                sums.passed *= SPLIT_RC_DECAY;
                sums.rays *= SPLIT_RC_DECAY;
            }
        }
        // Reading the count also empties it for the next frame. The other sums are only touched
        // where a ray arrived: most directions of most probes get none in a frame.
        let arrived = min(atomicExchange(&binDeposits[index].rays, 0u), SPLIT_RC_MAX_BIN_RAYS);
        if (arrived > 0u) {
            sums.red += f32(atomicExchange(&binDeposits[index].radiance[0], 0u)) / SPLIT_RC_RADIANCE_STEPS;
            sums.green += f32(atomicExchange(&binDeposits[index].radiance[1], 0u)) / SPLIT_RC_RADIANCE_STEPS;
            sums.blue += f32(atomicExchange(&binDeposits[index].radiance[2], 0u)) / SPLIT_RC_RADIANCE_STEPS;
            sums.passed += f32(atomicExchange(&binDeposits[index].passed, 0u));
            sums.rays += f32(arrived);
        }
        binSums[index] = sums;
    }

    // One thread of the probe's also keeps its count of rays.
    if (firstOfThread == 0u) {
        var seen = 0.0;
        if (!isNew) {
            seen = probeLight[probe].raysSeen * SPLIT_RC_DECAY;
        }
        probeLight[probe].raysSeen = seen + f32(atomicExchange(&probeLight[probe].deposited, 0u));
    }
}
`;
}
