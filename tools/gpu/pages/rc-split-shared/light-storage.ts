/**
 * What `rc-split-merge` and `rc-split-shade` share for the 16-bit light
 * storage (pmndrs/gi#148, `packages/radiance-cascades/src/light-storage.ts`):
 * the probes the merge reads, from a frame read back; values decoded from
 * the stored words; and how far a value is from another, in steps of a
 * 16-bit float and against the 32-bit answer.
 */

import { keyOf } from '../../../../packages/radiance-cascades/src/cells.ts';
import type { BinSums } from '../../../../packages/radiance-cascades/src/history.ts';
import type { SplitRcLayout } from '../../../../packages/radiance-cascades/src/layout.ts';
import { halfBits, halfValue, SPLIT_RC_LIGHT_STORAGES, unpackMerged, type SplitRcLightStorage } from '../../../../packages/radiance-cascades/src/light-storage.ts';
import type { Merged, MergeProbe } from '../../../../packages/radiance-cascades/src/merge-rule.ts';
import { BIN_SUMS_BYTES, BIN_SUMS_FLOAT } from '../../../../packages/radiance-cascades/src/wgsl/deposits.ts';
import { assert } from '../../client.ts';
import type { StoreState } from './probes.ts';

const sumFloats = BIN_SUMS_BYTES / 4;

/**
 * The light storage the pages that run Split RC as a technique on a
 * platform use (`rc-split-solver`, `rc-split-bounce`'s scenes,
 * `rc-split-technique`): `VITE_SPLIT_RC_LIGHT_STORAGE=float16` runs their
 * known answers on the 16-bit path; left out, 32-bit floats, the solver's
 * default.
 */
export function pageLightStorage(): SplitRcLightStorage {
    const asked = (import.meta.env as Record<string, unknown>).VITE_SPLIT_RC_LIGHT_STORAGE;
    if (asked === undefined || asked === '') return 'float32';
    const storage = SPLIT_RC_LIGHT_STORAGES.find((choice) => choice === asked);
    if (!storage) throw new Error(`VITE_SPLIT_RC_LIGHT_STORAGE: '${String(asked)}' is neither 'float32' nor 'float16'`);
    return storage;
}

/** The living probes of every cascade as the merge reads them, by key, and the slot of each. */
export function readMergeProbes(layout: SplitRcLayout, probes: StoreState, binSums: Float32Array): { probes: Map<number, MergeProbe>[]; slots: Map<number, number>[] } {
    const byCascade: Map<number, MergeProbe>[] = [];
    const slots: Map<number, number>[] = [];
    for (const [cascade, { capacity, binOffset, bins }] of layout.cascades.entries()) {
        const ofCascade = new Map<number, MergeProbe>();
        const slotsOfCascade = new Map<number, number>();
        for (let slot = 0; slot < capacity; slot++) {
            const record = probes.cascades[cascade].record(slot);
            if (record.alive !== probes.frame) continue;
            const sums: BinSums[] = [];
            for (let bin = 0; bin < bins; bin++) {
                const base = (binOffset + slot * bins + bin) * sumFloats;
                sums.push({
                    radiance: [binSums[base + BIN_SUMS_FLOAT.radiance], binSums[base + BIN_SUMS_FLOAT.radiance + 1], binSums[base + BIN_SUMS_FLOAT.radiance + 2]],
                    passed: binSums[base + BIN_SUMS_FLOAT.passed],
                    rays: binSums[base + BIN_SUMS_FLOAT.rays],
                });
            }
            const key = keyOf(record.cell, record.level);
            assert(!ofCascade.has(key), `cascade ${cascade} has two living probes with one key`);
            ofCascade.set(key, { cell: record.cell, level: record.level, raysSeen: record.raysSeen, bins: sums });
            slotsOfCascade.set(key, slot);
        }
        byCascade.push(ofCascade);
        slots.push(slotsOfCascade);
    }
    return { probes: byCascade, slots };
}

/** Merged value `index` of a 16-bit merged buffer read back as words. */
export function storedMergedAt(words: Uint32Array, index: number): Merged {
    return unpackMerged([words[index * 2], words[index * 2 + 1]]);
}

/** The gap between a 16-bit float and the next one up: the size of a rounding step at a value. */
export function halfStepAt(value: number): number {
    const bits = halfBits(Math.min(Math.abs(value), 65504));
    return bits >= 0x7bff ? halfValue(0x7bff) - halfValue(0x7bfe) : halfValue(bits + 1) - halfValue(bits);
}

/**
 * The most of a 16-bit section's values that may be a step or more off the
 * CPU twin with the same rounding. Both round to the nearest half, so only a
 * value whose 32-bit sum lands within the GPU's and the CPU's difference of
 * a halfway point may round the other way: 59 of 355,593 in `rc-split-merge`
 * and 174 of 548,076 in `rc-split-shade` on the M5 Pro (0.02 and 0.03%).
 * Rounding towards zero would put about half of all values a step off, the
 * fault this limit is there to catch, which one step's tolerance alone would
 * not.
 */
export const MOST_SHARE_OFF_TWIN = 0.01;

/** The smallest normal 16-bit float: below it the steps are a fixed 2^-24 and the relative error grows. */
export const SMALLEST_NORMAL_HALF = 2 ** -14;

/**
 * How far values of the 16-bit path are from the same values computed
 * another way: in rounding steps against the 16-bit CPU twin (whole steps:
 * 0 where both rounded alike), and as a share of the value against 32 bits.
 */
export class HalfErrors {
    /** Values compared, and how many were off from the 16-bit twin by 0, 1, 2 and more steps. */
    compared = 0;
    readonly stepsOff = [0, 0, 0, 0];
    /** The largest error against 32 bits as a share of the value, over values a normal 16-bit float holds; and the mean. */
    largestRelative = 0;
    private relativeSum = 0;
    private relativeCount = 0;
    /** The largest absolute error against 32 bits over values below the smallest normal 16-bit float (the precision floor). */
    largestBelowNormal = 0;
    /** Values above the largest 16-bit float in 32 bits: stored as 65,504. */
    clamped = 0;

    /** One channel: the GPU's 16-bit value, the 16-bit CPU twin's, and the 32-bit answer (null to skip that comparison). */
    add(gpu: number, twin: number, exact: number | null): void {
        this.compared += 1;
        const steps = Math.round(Math.abs(gpu - twin) / halfStepAt(twin));
        this.stepsOff[Math.min(steps, 3)] += 1;
        if (exact === null) return;
        if (exact > 65504) {
            this.clamped += 1;
        } else if (Math.abs(exact) >= SMALLEST_NORMAL_HALF) {
            const relative = Math.abs(gpu - exact) / Math.abs(exact);
            this.largestRelative = Math.max(this.largestRelative, relative);
            this.relativeSum += relative;
            this.relativeCount += 1;
        } else {
            this.largestBelowNormal = Math.max(this.largestBelowNormal, Math.abs(gpu - exact));
        }
    }

    /** The share of the values compared that were a step or more off their twin. */
    get shareOffTwin(): number {
        return this.compared === 0 ? 0 : (this.compared - this.stepsOff[0]) / this.compared;
    }

    /** The most steps any value was off its twin by (3 meaning 3 or more). */
    get mostStepsOff(): number {
        return this.stepsOff.reduce((most, count, steps) => (count > 0 ? steps : most), 0);
    }

    get meanRelative(): number {
        return this.relativeCount === 0 ? 0 : this.relativeSum / this.relativeCount;
    }

    summary() {
        return {
            compared: this.compared,
            stepsOffTwin: this.stepsOff,
            shareOffTwin: this.shareOffTwin,
            largestRelativeToFloat32: this.largestRelative,
            meanRelativeToFloat32: this.meanRelative,
            largestAbsoluteBelowNormal: this.largestBelowNormal,
            clampedAt65504: this.clamped,
        };
    }
}
