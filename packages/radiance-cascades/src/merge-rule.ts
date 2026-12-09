/**
 * The merge of the cascades, on the CPU (section 3.2 of the paper, Eq. 6 and
 * 7). `wgsl/merge.ts` does the same on the GPU, and the GPU page
 * `rc-split-merge` checks the two against each other.
 *
 * A direction of a probe stores what its cascade's interval shows: the
 * radiance J of hits inside it, and the share β of rays that passed it. The
 * light arriving from that direction is what the interval shows plus what
 * lies beyond, as far as the interval lets it through (Eq. 6):
 *
 *     light = J + β · (light from beyond)
 *
 * "Beyond" is the next cascade's business. It has four directions inside
 * each of this cascade's, and probes twice as far apart, so the light from
 * beyond is the average of those four directions, interpolated between the
 * next cascade's probes around this one (Eq. 7). Merging from the last
 * cascade down to the first leaves every first-cascade direction with the
 * light of its whole ray.
 *
 * Probes are sparse, so the interpolation uses whichever of the eight
 * surrounding probes exist and have light in that direction, and divides by
 * their total weight (section 4, "sparse trilinear"). Chandra also weighs
 * each probe by the rays it has seen, so one that has seen few counts for
 * little.
 */

import { keyOf } from './cells.ts';
import { childBins, type Vec3 } from './directions.ts';
import type { BinSums } from './history.ts';
import { storedMerged, type SplitRcLightStorage } from './light-storage.ts';
import { polarResolution, type SplitRcSettings } from './settings.ts';

/**
 * A direction whose sums hold fewer rays than this has no light to give: it
 * is left out of every average. With the default hold at 2 rays a direction
 * holds either none or at least 1, so this only bites when `heldRays` is
 * set below 1 and sums shrink towards nothing. Chandra's number (`rc.rs:308`).
 */
export const MIN_BIN_RAYS = 1e-4;

/**
 * The least total weight the light from beyond is divided by. Below it
 * (probes whose rays seen have shrunk to almost nothing) the light from
 * beyond fades towards black. Chandra's number (`rc.rs:290`).
 */
export const MIN_FAR_WEIGHT = 1e-5;

/** A cell of the next cascade around a probe, and its share in the interpolation. */
export interface SurroundingCell {
    cell: [number, number, number];
    /** Trilinear weight: the eight add up to 1. */
    weight: number;
}

/**
 * The eight cells of the next cascade whose probes surround the probe of a
 * cell, with their trilinear weights.
 *
 * Probes sit at cell centres (Eq. 4's offset grid). In units of the next
 * cascade's spacing, a cell c of this cascade has its probe at c/2 + 1/4 and
 * the next cascade's probes are at whole numbers plus 1/2. So the probe lies
 * a quarter of the way from one neighbour to the other along each axis: the
 * neighbour whose cell holds it weighs 3/4, the other 1/4.
 *
 * The order is fixed: corner i has the upper neighbour along x for bit 0,
 * y for bit 1 and z for bit 2.
 */
export function surroundingCells(cell: Vec3): SurroundingCell[] {
    const lower = [0, 1, 2].map((axis) => Math.floor((cell[axis] - 1) / 2));
    // An odd cell is the upper half of its parent, so its lower neighbour is the parent itself.
    const lowerWeight = [0, 1, 2].map((axis) => ((cell[axis] & 1) === 1 ? 0.75 : 0.25));
    const corners: SurroundingCell[] = [];
    for (let corner = 0; corner < 8; corner++) {
        const upper = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
        corners.push({
            cell: [lower[0] + upper[0], lower[1] + upper[1], lower[2] + upper[2]],
            weight: [0, 1, 2].reduce((weight, axis) => weight * (upper[axis] ? 1 - lowerWeight[axis] : lowerWeight[axis]), 1),
        });
    }
    return corners;
}

/** What a cascade's interval shows in one direction: Jₙ and βₙ. */
export interface Interval {
    /** Mean radiance of the rays, counting a ray that passed as dark. */
    radiance: [number, number, number];
    /** Share of the rays that passed the interval. */
    transmittance: number;
}

/** A direction's interval from its sums (section 5: "dividing by the number of rays deposited"), or null with no rays. */
export function binInterval(sums: BinSums): Interval | null {
    if (!(sums.rays >= MIN_BIN_RAYS)) return null;
    return {
        radiance: [sums.radiance[0] / sums.rays, sums.radiance[1] / sums.rays, sums.radiance[2] / sums.rays],
        transmittance: sums.passed / sums.rays,
    };
}

/** Merged light from a direction, or null where nothing is known. */
export type Merged = [number, number, number] | null;

/** A probe of the next cascade as the interpolation sees it. */
export interface FarProbe {
    /** Its trilinear weight times the rays it has seen. */
    weight: number;
    /** Its merged light in the direction asked about. */
    merged: Merged;
}

/**
 * The light from beyond an interval: the surrounding probes' merged light,
 * weighted, over the total weight of those that have any ("sparse
 * trilinear", section 4). Black when none has.
 */
export function farLight(probes: readonly FarProbe[]): [number, number, number] {
    const sum = [0, 0, 0];
    let total = 0;
    for (const { weight, merged } of probes) {
        if (!merged) continue;
        for (let channel = 0; channel < 3; channel++) sum[channel] += merged[channel] * weight;
        total += weight;
    }
    const divisor = Math.max(total, MIN_FAR_WEIGHT);
    return [sum[0] / divisor, sum[1] / divisor, sum[2] / divisor];
}

/**
 * Eq. 6 for one direction: what the interval shows, plus the light from
 * beyond it times its transmittance. Null where the direction has no rays.
 * `far` is null for the last cascade, which has nothing beyond it.
 */
export function mergeDirection(interval: Interval | null, far: readonly FarProbe[] | null): Merged {
    if (!interval) return null;
    if (!far) return [...interval.radiance];
    const beyond = farLight(far);
    return [
        interval.radiance[0] + beyond[0] * interval.transmittance,
        interval.radiance[1] + beyond[1] * interval.transmittance,
        interval.radiance[2] + beyond[2] * interval.transmittance,
    ];
}

/**
 * The average Eq. 7 takes over the directions inside one direction of the
 * cascade below, leaving out those with no light. Null when none has.
 */
export function averageMerged(values: readonly Merged[]): Merged {
    const sum: [number, number, number] = [0, 0, 0];
    let count = 0;
    for (const value of values) {
        if (!value) continue;
        for (let channel = 0; channel < 3; channel++) sum[channel] += value[channel];
        count += 1;
    }
    return count === 0 ? null : [sum[0] / count, sum[1] / count, sum[2] / count];
}

/** A probe as the merge reads it. */
export interface MergeProbe {
    cell: Vec3;
    level: number;
    /** The probe's count of rays seen (`ageRaysSeen()` in `history.ts`). */
    raysSeen: number;
    /** The sums of each of its directions. */
    bins: readonly BinSums[];
}

/**
 * Merges every cascade, from the last down to the first.
 *
 * `cascades[n]` holds cascade n's probes by key. The result holds, per
 * cascade and key, what the probe stores after the merge. For the first
 * cascade that is the merged light of each direction. A higher cascade is
 * only ever read by the cascade below, so it stores the average of each
 * four directions directly: one value per direction of the cascade below
 * (section 6, "pre-averaging").
 *
 * Every value is stored as `lightStorage` holds it (`storedMerged()` in
 * `light-storage.ts`): with 16-bit floats each is rounded once, and the
 * cascade below reads the rounded value, as on the GPU.
 */
export function mergeCascades(
    settings: SplitRcSettings,
    cascades: readonly ReadonlyMap<number, MergeProbe>[],
    lightStorage: SplitRcLightStorage = 'float32',
): Map<number, Merged[]>[] {
    const stored: Map<number, Merged[]>[] = cascades.map(() => new Map());
    for (let cascade = cascades.length - 1; cascade >= 0; cascade--) {
        const coarser = cascades[cascade + 1];
        for (const [key, probe] of cascades[cascade]) {
            // The surrounding probes that exist, with what they stored and their weight.
            const around =
                coarser &&
                surroundingCells(probe.cell).flatMap(({ cell, weight }) => {
                    const coarserKey = keyOf(cell, probe.level);
                    const neighbour = coarser.get(coarserKey);
                    return neighbour ? [{ weight: weight * neighbour.raysSeen, stored: stored[cascade + 1].get(coarserKey)! }] : [];
                });
            const merged = probe.bins.map((sums, bin) =>
                mergeDirection(binInterval(sums), around ? around.map(({ weight, stored: values }) => ({ weight, merged: values[bin] })) : null),
            );
            if (cascade === 0) {
                stored[cascade].set(key, merged.map((value) => storedMerged(value, lightStorage)));
                continue;
            }
            const finerTheta = polarResolution(settings, cascade - 1);
            const averages: Merged[] = [];
            for (let output = 0; output < merged.length / 4; output++) {
                averages.push(storedMerged(averageMerged(childBins(output, finerTheta).map((bin) => merged[bin])), lightStorage));
            }
            stored[cascade].set(key, averages);
        }
    }
    return stored;
}
