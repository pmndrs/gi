/**
 * The merge of the cascades in WGSL (Eq. 6 and 7 of the paper).
 * `merge-rule.ts` explains the rule and is its CPU twin.
 *
 * One pass, run once a cascade from the last down to the first. For every
 * living probe it works out the light of each direction: what the
 * direction's interval shows, plus what the next cascade's probes around it
 * stored for the light beyond, as far as the interval lets it through. The
 * first cascade stores that per direction. A higher cascade stores the
 * average of each four directions, which is all the cascade below reads
 * (section 6, "pre-averaging").
 */

import { LINEAR_WORKGROUP_SIZE, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../dispatch.ts';
import { MIN_BIN_RAYS, MIN_FAR_WEIGHT } from '../merge-rule.ts';
import { SPLIT_RC_BIN_SUMS_WGSL, splitRcReadBinSumsWgsl } from './deposits.ts';
import type { SplitRcLightStorage } from '../light-storage.ts';
import { lightArrayType, loadMergedWgsl, splitRcLightStorageWgsl, storeMergedWgsl } from './light-storage.ts';
import { wgslFloat } from './math.ts';
import { splitRcPassWgsl } from './probes.ts';

/** The bind groups of the merge pass. Group 0 is the probe storage in every Split RC pass. */
export const MERGE_GROUP = { probes: 0, pass: 1, light: 2 } as const;

/** Bindings of the group with the merge's own data. */
/** `binSumsHigh` is there only when the history is bound as two ranges (`BinSumsBinding` in `wgsl/deposits.ts`). */
export const MERGE_GROUP_BINDING = { binSums: 0, merged: 1, binSumsHigh: 2 } as const;

/**
 * Bytes of a merged value in 32-bit floats: a `vec4f`, the light in rgb and
 * 1 in w, or all 0 where nothing is known. With `lightStorage: 'float16'` a
 * value is half that (`mergedValueBytes()` in `light-storage.ts`).
 */
export const MERGED_BYTES = 16;

/** Float offsets of a merged value's fields. */
export const MERGED_FLOAT = { light: 0, known: 3 } as const;

/**
 * The most threads that share one probe's stored values in the merge pass,
 * as in the pass that ages the history: a slot without a probe costs 64
 * threads that stop at once.
 */
export const MERGE_THREADS_PER_PROBE = 64;

/**
 * The merge pass. Needs the store's shader head (math, layout, probe storage in group 0) before it.
 *
 * @param cutBin Where the history's second range starts when it is bound as two, else null.
 * @param lightStorage How the merged light is stored (`light-storage.ts`).
 */
export function splitRcMergePassWgsl(cutBin: number | null = null, lightStorage: SplitRcLightStorage = 'float32'): string {
    return /* wgsl */ `
${splitRcPassWgsl(MERGE_GROUP.pass)}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${SPLIT_RC_BIN_SUMS_WGSL}
${splitRcLightStorageWgsl(lightStorage)}
const MERGE_THREADS_PER_PROBE = ${MERGE_THREADS_PER_PROBE}u;
// A direction with fewer rays than this has no light to give (MIN_BIN_RAYS in merge-rule.ts).
const MIN_BIN_RAYS = ${wgslFloat(MIN_BIN_RAYS)};
// The least total weight the light from beyond is divided by (MIN_FAR_WEIGHT in merge-rule.ts).
const MIN_FAR_WEIGHT = ${wgslFloat(MIN_FAR_WEIGHT)};

${splitRcReadBinSumsWgsl({ group: MERGE_GROUP.light, binding: MERGE_GROUP_BINDING.binSums, highBinding: MERGE_GROUP_BINDING.binSumsHigh, cutBin })}
// What every probe slot stores after the merge: light in rgb and 1 in w, or all 0 where nothing is
// known. SPLIT_RC_MERGED_OFFSET and SPLIT_RC_MERGED_VALUES say where a cascade's values are.
@group(${MERGE_GROUP.light}) @binding(${MERGE_GROUP_BINDING.merged}) var<storage, read_write> merged: array<${lightArrayType(lightStorage)}>;

// A probe of the next cascade around the one being merged.
struct FarProbe {
    // SPLIT_RC_NO_SLOT when the cell has no probe.
    slot: u32,
    // Its trilinear weight times the rays it has seen.
    weight: f32,
}

fn mergedIndex(cascade: u32, slot: u32, value: u32) -> u32 {
    return SPLIT_RC_MERGED_OFFSET[cascade] + slot * SPLIT_RC_MERGED_VALUES[cascade] + value;
}

// The eight probes of the next cascade around a probe (surroundingCells() in merge-rule.ts). Corner
// i has the upper neighbour along x for bit 0, y for bit 1 and z for bit 2.
fn surroundingProbes(cascade: u32, cell: vec3i, level: i32) -> array<FarProbe, 8> {
    // Halving rounds down, also below zero: the shift keeps the sign.
    let lower = (cell - 1) >> vec3u(1u);
    // An odd cell is the upper half of its parent, so its lower neighbour is the parent itself, the nearer one.
    let lowerWeight = select(vec3f(0.25), vec3f(0.75), (cell & vec3i(1)) == vec3i(1));
    var probes: array<FarProbe, 8>;
    for (var corner = 0u; corner < 8u; corner++) {
        let upper = (vec3u(corner, corner >> 1u, corner >> 2u) & vec3u(1u)) == vec3u(1u);
        let weights = select(lowerWeight, 1.0 - lowerWeight, upper);
        let slot = splitRcLookup(cascade + 1u, splitRcKeyOf(lower + vec3i(upper), level));
        var weight = 0.0;
        if (slot != SPLIT_RC_NO_SLOT) {
            weight = weights.x * weights.y * weights.z * splitRcRaysSeen(cascade + 1u, slot);
        }
        probes[corner] = FarProbe(slot, weight);
    }
    return probes;
}

// The light of one direction of a probe, with 1 in w, or all 0 if the direction has no rays
// (mergeDirection() in merge-rule.ts).
fn mergeDirection(cascade: u32, slot: u32, bin: u32, far: ptr<function, array<FarProbe, 8>>) -> vec4f {
    let sums = binSumsOf(SPLIT_RC_BIN_OFFSET[cascade] + slot * SPLIT_RC_BINS[cascade] + bin);
    if (!(sums.rays >= MIN_BIN_RAYS)) {
        return vec4f(0.0);
    }
    var light = vec3f(sums.red, sums.green, sums.blue) / sums.rays;
    if (cascade + 1u < SPLIT_RC_CASCADES) {
        // The probes around stored one value for each direction of this cascade: the average of
        // their own four directions inside it.
        var sum = vec4f(0.0);
        for (var corner = 0u; corner < 8u; corner++) {
            let probe = (*far)[corner];
            if (probe.slot == SPLIT_RC_NO_SLOT) {
                continue;
            }
            let stored = ${loadMergedWgsl(lightStorage, 'mergedIndex(cascade + 1u, probe.slot, bin)')};
            if (stored.w > 0.0) {
                sum += vec4f(stored.rgb, 1.0) * probe.weight;
            }
        }
        let transmittance = sums.passed / sums.rays;
        light += sum.rgb / max(sum.w, MIN_FAR_WEIGHT) * transmittance;
    }
    return vec4f(light, 1.0);
}

// For every cascade, from the last down to the first: merges each living probe's directions and
// stores the result. Up to MERGE_THREADS_PER_PROBE threads a slot, each with every that-many-th
// stored value.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn mergeCascade(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let cascade = splitRcPass.cascade;
    let values = SPLIT_RC_MERGED_VALUES[cascade];
    let threadsPerProbe = min(values, MERGE_THREADS_PER_PROBE);
    let thread = splitRcThreadNumber(id, workgroups);
    let slot = thread / threadsPerProbe;
    if (slot >= SPLIT_RC_CAPACITY[cascade] || !splitRcIsAlive(cascade, slot)) {
        return;
    }
    let probe = splitRcProbeIndex(cascade, slot);
    var far: array<FarProbe, 8>;
    if (cascade + 1u < SPLIT_RC_CASCADES) {
        far = surroundingProbes(cascade, splitRcProbeCell(probe), splitRcProbeLevel(probe));
    }

    for (var value = thread % threadsPerProbe; value < values; value += threadsPerProbe) {
        var stored: vec4f;
        if (cascade == 0u) {
            // The first cascade keeps every direction, for the shading.
            stored = mergeDirection(cascade, slot, value, &far);
        } else {
            // A higher cascade keeps, for each direction of the cascade below, the average of its
            // four directions inside it that have light (averageMerged() in merge-rule.ts).
            let inside = splitRcChildBins(value, splitRcPolarResolution(cascade - 1u));
            var sum = vec4f(0.0);
            for (var child = 0u; child < 4u; child++) {
                sum += mergeDirection(cascade, slot, inside[child], &far);
            }
            stored = vec4f(0.0);
            if (sum.w > 0.0) {
                stored = vec4f(sum.rgb / sum.w, 1.0);
            }
        }
        ${storeMergedWgsl(lightStorage, 'mergedIndex(cascade, slot, value)', 'stored')};
    }
}
`;
}
