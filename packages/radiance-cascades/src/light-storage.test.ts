/**
 * The 16-bit light storage's CPU twin (`light-storage.ts`, pmndrs/gi#148):
 * the rounding to 16-bit floats against an independent nearest search, the
 * packing of merged values and irradiance map texels, the merge and the maps
 * with the storage against 32-bit floats, and why the history is not stored
 * so (a running sum in 16 bits, simulated).
 */

import { describe, expect, it } from 'vitest';
import {
    halfBits,
    halfValue,
    MAX_HALF,
    packIrradianceTexel,
    packMerged,
    roundToHalf,
    storedHalfBits,
    storedIrradianceTexel,
    storedMerged,
    unpackIrradianceTexel,
    unpackMerged,
    irradianceTexelBytes,
    mergedValueBytes,
} from './light-storage.ts';
import { mergeCascades, type Merged, type MergeProbe } from './merge-rule.ts';
import { irradianceMap } from './shading-rule.ts';
import { DIRECTION_FRAMES } from './directions.ts';
import { keyOf } from './cells.ts';
import { directionCount, polarResolution, resolveSplitRcSettings } from './settings.ts';
import { splitRcLayout } from './layout.ts';
import { splitRcLargestBindingBytes, splitRcLargestBufferBytes } from './solver.ts';

/** Every finite 16-bit float from 0 up, in order: the reference the rounding is checked against. */
const POSITIVE_HALVES = Array.from({ length: 0x7c00 }, (_, bits) => halfValue(bits));

/** The nearest 16-bit float to a 32-bit float, found by search, a tie to the one with the even bits. */
function nearestHalfBySearch(value: number): number {
    const target = Math.fround(value);
    let low = 0;
    let high = POSITIVE_HALVES.length - 1;
    while (high - low > 1) {
        const middle = (low + high) >> 1;
        if (POSITIVE_HALVES[middle] <= target) low = middle;
        else high = middle;
    }
    const below = target - POSITIVE_HALVES[low];
    const above = POSITIVE_HALVES[high] - target;
    if (below < above) return low;
    if (above < below) return high;
    return low % 2 === 0 ? low : high;
}

/** A small seeded generator, so the numbers below are the same every run. */
function random(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let word = state;
        word = Math.imul(word ^ (word >>> 15), word | 1);
        word ^= word + Math.imul(word ^ (word >>> 7), word | 61);
        return ((word ^ (word >>> 14)) >>> 0) / 4294967296;
    };
}

/** A relative error a step of a 16-bit float can make: half of 2^-10 of the value, with a nearest rounding. */
const HALF_STEP = 2 ** -11;

/** The step between 16-bit floats below the smallest normal one (6.1e-5): a fixed 2^-24, about 6e-8. */
const SUBNORMAL_STEP = 2 ** -24;

describe('16-bit floats on the CPU', () => {
    it('round known numbers as IEEE 754 binary16 does', () => {
        expect(halfBits(0)).toBe(0);
        expect(halfBits(1)).toBe(0x3c00);
        expect(halfBits(-2)).toBe(0xc000);
        expect(halfBits(MAX_HALF)).toBe(0x7bff);
        // Halfway between the largest finite half and the next step: infinity, as nearest-even rounds.
        expect(halfBits(65520)).toBe(0x7c00);
        expect(halfBits(2 ** -14)).toBe(0x0400);
        // The smallest subnormal, and half of it, a tie, to the even one: zero.
        expect(halfBits(2 ** -24)).toBe(1);
        expect(halfBits(2 ** -25)).toBe(0);
        expect(halfBits(3 * 2 ** -25)).toBe(2);
        expect(halfBits(Infinity)).toBe(0x7c00);
        expect(Number.isNaN(halfValue(halfBits(Number.NaN)))).toBe(true);
        // A tie between two normal halves: 1 + 2^-11 lies between 1 and 1 + 2^-10, and 1 is even.
        expect(halfBits(1 + 2 ** -11)).toBe(0x3c00);
        expect(halfBits(1 + 3 * 2 ** -11)).toBe(0x3c02);
    });

    it('round every number to the nearest half, as a search over all of them does', () => {
        const next = random(148);
        for (let index = 0; index < 20000; index++) {
            // From far below the smallest subnormal to the largest half, evenly over the exponents.
            const value = Math.fround(2 ** (next() * 42 - 26));
            if (value > MAX_HALF) continue;
            expect(halfBits(value), `${value}`).toBe(nearestHalfBySearch(value));
        }
    });

    it('turn every one of the 65,536 bit patterns back into the number it stands for, and back', () => {
        for (let bits = 0; bits <= 0xffff; bits++) {
            const value = halfValue(bits);
            // A not-a-number comes back as the one canonical pattern.
            if (Number.isNaN(value)) {
                expect(halfBits(value)).toBe(0x7e00);
                continue;
            }
            if (halfBits(value) !== bits) expect(halfBits(value), `bits ${bits.toString(16)}`).toBe(bits);
        }
        expect(halfValue(0x7c00)).toBe(Infinity);
        expect(halfValue(0xfc00)).toBe(-Infinity);
        expect(Object.is(halfValue(0x8000), -0)).toBe(true);
    });

    it('store -0 as +0, as the GPU does', () => {
        expect(halfBits(-0)).toBe(0x8000);
        expect(storedHalfBits(-0)).toBe(0);
        expect(packMerged([-0, 0, -0])).toEqual([0, 0x3c000000]);
        expect(Object.is(roundToHalf(-0), 0)).toBe(true);
    });

    it('keep stored light between 0 and the largest half', () => {
        expect(roundToHalf(1e6)).toBe(MAX_HALF);
        expect(roundToHalf(-3)).toBe(0);
        expect(roundToHalf(2 ** -26)).toBe(0);
    });
});

describe('merged values in 16 bits', () => {
    it('keep "no light" apart from black light', () => {
        expect(packMerged(null)).toEqual([0, 0]);
        expect(unpackMerged(packMerged(null))).toBeNull();
        expect(unpackMerged(packMerged([0, 0, 0]))).toEqual([0, 0, 0]);
        expect(packMerged([0, 0, 0])[1] >>> 16).toBe(0x3c00);
    });

    it('come back within half a step of each channel, and clamp what 16 bits cannot hold', () => {
        const next = random(7);
        for (let index = 0; index < 2000; index++) {
            const value: [number, number, number] = [next() * 1000, next() * 10, next() * 0.01 + 1e-3];
            const back = unpackMerged(packMerged(value))!;
            value.forEach((channel, at) => expect(Math.abs(back[at] - channel)).toBeLessThanOrEqual(HALF_STEP * Math.fround(channel) * 1.0001));
        }
        expect(unpackMerged(packMerged([1e5, 7e4, 65504]))).toEqual([MAX_HALF, MAX_HALF, MAX_HALF]);
        expect(storedMerged([0.3, 0.2, 0.1], 'float32')).toEqual([0.3, 0.2, 0.1]);
    });

    it('take half the bytes', () => {
        expect(mergedValueBytes('float32')).toBe(16);
        expect(mergedValueBytes('float16')).toBe(8);
        expect(irradianceTexelBytes('float32')).toBe(16);
        expect(irradianceTexelBytes('float16')).toBe(8);
    });
});

describe('irradiance map texels in 16 bits', () => {
    it('store the average, so a texel of 8 directions at the brightest light stays finite', () => {
        // Eight directions of light just under the largest half, each at a cosine of 1: a sum 16 bits can't hold.
        const texel = { light: [8 * 60000, 8 * 30000, 8] as [number, number, number], weight: 8 };
        const back = unpackIrradianceTexel(packIrradianceTexel(texel));
        expect(back.weight).toBe(8);
        expect(back.light.map((channel) => channel / back.weight)).toEqual([roundToHalf(60000), roundToHalf(30000), 1]);
        // As sums the same light would be clamped at 65,504, 7.3 times too dark.
        expect(roundToHalf(texel.light[0]) / texel.light[0]).toBeLessThan(0.14);
    });

    it('come back within a step of the average and of the weight, and all 0 without light', () => {
        expect(packIrradianceTexel({ light: [0, 0, 0], weight: 0 })).toEqual([0, 0]);
        expect(unpackIrradianceTexel([0, 0])).toEqual({ light: [0, 0, 0], weight: 0 });
        const next = random(11);
        for (let index = 0; index < 2000; index++) {
            const weight = next() * 8 + 0.01;
            const texel = { light: [next() * 50 * weight, next() * weight, next() * 1e-2 * weight] as [number, number, number], weight };
            const back = storedIrradianceTexel(texel, 'float16');
            expect(Math.abs(back.weight - weight)).toBeLessThanOrEqual(HALF_STEP * weight * 1.0001);
            // The average and the weight each round once: the sum is off by at most two half steps.
            // Below 6.1e-5 an average is a subnormal: its steps are 2^-24 apart, not relative to it.
            texel.light.forEach((channel, at) => expect(Math.abs(back.light[at] - channel)).toBeLessThanOrEqual(2.0001 * HALF_STEP * channel + SUBNORMAL_STEP * weight));
        }
    });
});

/** A sparse floor of probes in every cascade, with random sums in each direction: the merge's input. */
function randomCascades(seed: number, brightness: number) {
    const settings = resolveSplitRcSettings({ spacing: 0.25, levelDistance: 8, levels: 2, maxProbes: 256 });
    const next = random(seed);
    const cascades: Map<number, MergeProbe>[] = [];
    for (let cascade = 0; cascade < settings.cascades; cascade++) {
        const probes = new Map<number, MergeProbe>();
        const side = Math.max(2, 8 >> cascade);
        for (let x = 0; x < side; x++) {
            for (let z = 0; z < side; z++) {
                if (next() < 0.15) continue;
                const cell: [number, number, number] = [x, 0, z];
                const bins = Array.from({ length: directionCount(settings, cascade) }, () => {
                    const rays = next() < 0.1 ? 0 : 1 + next() * 30;
                    const passed = rays * next();
                    const mean = brightness * (0.2 + next());
                    return { radiance: [mean * (rays - passed), mean * 0.5 * (rays - passed), mean * 0.1 * (rays - passed)] as [number, number, number], passed, rays };
                });
                probes.set(keyOf(cell, 0), { cell, level: 0, raysSeen: 10 + next() * 100, bins });
            }
        }
        cascades.push(probes);
    }
    return { settings, cascades };
}

/**
 * The largest error of a channel of `rounded` against `exact`, in half steps of the channel's size
 * (2^-11 of it), less the share a subnormal's fixed steps explain; where both have light.
 */
function largestError(exact: readonly Merged[], rounded: readonly Merged[], subnormalSteps: number): number {
    let largest = 0;
    exact.forEach((value, index) => {
        const other = rounded[index];
        expect(other === null).toBe(value === null);
        if (!value || !other) return;
        value.forEach((channel, at) => {
            const error = Math.max(Math.abs(other[at] - channel) - subnormalSteps * SUBNORMAL_STEP, 0);
            if (channel > 0) largest = Math.max(largest, error / channel / HALF_STEP);
        });
    });
    return largest;
}

describe('the merge and the maps with 16-bit light', () => {
    it('merge within a few half steps of the 32-bit merge, every cascade rounding once', () => {
        for (const brightness of [1, 1e-3, 1000]) {
            const { settings, cascades } = randomCascades(30, brightness);
            const exact = mergeCascades(settings, cascades);
            const rounded = mergeCascades(settings, cascades, 'float16');
            let largest = 0;
            for (const [cascade, values] of exact.entries()) {
                for (const [key, merged] of values) largest = Math.max(largest, largestError(merged, rounded[cascade].get(key)!, settings.cascades));
            }
            // The first cascade's value rounds once and holds the next cascade's rounded values times
            // their transmittance: a rounding a cascade at most, four here.
            expect(largest, `brightness ${brightness}`).toBeGreaterThan(0);
            expect(largest, `brightness ${brightness}`).toBeLessThanOrEqual(settings.cascades * 1.0001);
        }
    });

    it('clamp light above 65,504, and read dim light by fixed steps of 6e-8', () => {
        const bright = randomCascades(31, 1e5);
        const clamped = mergeCascades(bright.settings, bright.cascades, 'float16');
        for (const values of clamped) for (const merged of values.values()) for (const value of merged) if (value) for (const channel of value) expect(channel).toBeLessThanOrEqual(MAX_HALF);
        // The precision floor, value by value: a relative error of 2^-11 down to 6.1e-5, then
        // 2^-25 / value, then 0 below 3e-8 (black).
        const relativeError = (value: number) => Math.abs(roundToHalf(value) - value) / value;
        expect(relativeError(1e-4)).toBeLessThanOrEqual(HALF_STEP);
        expect(relativeError(1e-5)).toBeLessThan(0.003);
        expect(relativeError(1e-6)).toBeGreaterThan(HALF_STEP);
        expect(relativeError(1e-6)).toBeLessThan(0.03);
        expect(relativeError(1e-7)).toBeGreaterThan(0.03);
        expect(roundToHalf(2e-8)).toBe(0);
    });

    it('make maps within two half steps of the 32-bit maps, with the directions in either frame', () => {
        const { settings, cascades } = randomCascades(33, 1);
        const merged = mergeCascades(settings, cascades);
        const theta = polarResolution(settings, 0);
        // The frame moves the directions the sums are made of, the storage rounds the finished sums: the
        // diagonal frame with 16-bit light must round its own sums, not the world frame's.
        for (const frame of DIRECTION_FRAMES) {
            for (const values of merged[0].values()) {
                const exact = irradianceMap(values, theta, frame);
                const rounded = irradianceMap(values, theta, frame, 'float16');
                exact.forEach((texel, index) => {
                    const other = rounded[index];
                    if (!(texel.weight > 0)) {
                        expect(other).toEqual({ light: [0, 0, 0], weight: 0 });
                        return;
                    }
                    texel.light.forEach((channel, at) => expect(Math.abs(other.light[at] - channel)).toBeLessThanOrEqual(2.0001 * HALF_STEP * channel + SUBNORMAL_STEP * texel.weight));
                });
            }
        }
        // And the frame does change the sums (a check that the test can tell the frames apart).
        const [first] = merged[0].values();
        expect(irradianceMap(first, theta, 'diagonal', 'float16')).not.toEqual(irradianceMap(first, theta, 'world', 'float16'));
    });
});

describe('the solver memory with 16-bit light', () => {
    it('halves the merged light and the maps and leaves the largest buffer, the history, as it is', () => {
        const layout = splitRcLayout(resolveSplitRcSettings());
        const merged = layout.mergedValues * mergedValueBytes('float32');
        const maps = layout.irradianceTexels * irradianceTexelBytes('float32');
        // At the default settings: 43 and 18 MiB (NOTES).
        expect(merged / 2 ** 20).toBeCloseTo(43.42, 2);
        expect(maps / 2 ** 20).toBeCloseTo(18, 2);
        expect(splitRcLargestBufferBytes({ lightStorage: 'float16' })).toBe(splitRcLargestBufferBytes());
        expect(splitRcLargestBindingBytes({ lightStorage: 'float16' })).toBe(splitRcLargestBindingBytes());
        expect(() => splitRcLargestBufferBytes({ lightStorage: 'float8' as never })).toThrow(RangeError);
    });
});

// ---------------------------------------------------------------------------
// Why the history stays 32-bit
// ---------------------------------------------------------------------------

/** A 16-bit float rounded towards zero, as `pack2x16float` does on NVIDIA and Intel (NOTES). */
function towardZeroHalf(value: number): number {
    const nearest = halfValue(halfBits(value));
    if (nearest <= value) return nearest;
    return halfValue(halfBits(value) - 1);
}

interface HistoryRun {
    /** The interval's mean radiance (radiance sum over rays) at the end, over the true mean. */
    meanOverTrue: number;
    /** The rays the sums hold at the end, over what 32-bit floats hold. */
    raysOverExact: number;
}

/**
 * A direction's sums over `frames` frames (`ageBin()` and the deposit's adds,
 * `history.ts`): every frame the sums shrink by the decay, then `raysPerFrame`
 * rays of radiance about 1 are added one by one, each sum rounded by `round`
 * after every step, as a sum held in 16 bits would be.
 */
function runHistory(round: (value: number) => number, raysPerFrame: number, frames = 2000): HistoryRun {
    const decay = 0.97;
    const next = random(raysPerFrame * 7919);
    let radiance = 0;
    let rays = 0;
    let exactRays = 0;
    let trueRadiance = 0;
    let trueRays = 0;
    for (let frame = 0; frame < frames; frame++) {
        radiance = round(radiance * decay);
        rays = round(rays * decay);
        exactRays = Math.fround(exactRays * decay);
        trueRadiance *= decay;
        trueRays *= decay;
        for (let ray = 0; ray < raysPerFrame; ray++) {
            const sample = 0.5 + next();
            radiance = round(radiance + sample);
            rays = round(rays + 1);
            exactRays = Math.fround(exactRays + 1);
            trueRadiance += sample;
            trueRays += 1;
        }
    }
    return { meanOverTrue: radiance / rays / (trueRadiance / trueRays), raysOverExact: rays / exactRays };
}

describe('the history in 16 bits, simulated: why it stays 32-bit', () => {
    it('settles off the true light by percents, and counts rays too few', () => {
        const nearest = (value: number) => roundToHalf(value);
        const towardZero = (value: number) => towardZeroHalf(value);
        // Rays a frame into one direction: 1 for a well-covered direction (about 33 rays held at a
        // decay of 0.97), 30 and 100 for a last-cascade direction near the camera at one ray a pixel.
        const runs = Object.fromEntries(
            [1, 30, 100].flatMap((raysPerFrame) => [
                [`nearest, ${raysPerFrame} a frame`, runHistory(nearest, raysPerFrame)],
                [`towards zero, ${raysPerFrame} a frame`, runHistory(towardZero, raysPerFrame)],
            ]),
        );
        // Even rounded to the nearest, a sum that shrinks and grows by a few steps a frame settles
        // where the two roundings cancel, not where it should: one ray a frame holds 2.3% too few
        // rays and reads its mean 2.4% high. Rounded towards zero (NVIDIA and Intel), 30 rays a frame
        // read 25% low. From about 100 rays a frame adding 1 to the count is below half a step and the
        // count stops growing: 39% too few, the mean 63% high or 19% low. The 32-bit history has none
        // of this (a 32-bit count is exact to 16.7 million, NOTES). Numbers seeded, the same every run.
        expect(runs['nearest, 1 a frame'].raysOverExact).toBeCloseTo(0.977, 2);
        expect(runs['nearest, 1 a frame'].meanOverTrue).toBeCloseTo(1.024, 2);
        expect(runs['towards zero, 30 a frame'].meanOverTrue).toBeCloseTo(0.75, 2);
        expect(runs['nearest, 100 a frame'].raysOverExact).toBeCloseTo(0.614, 2);
        expect(runs['nearest, 100 a frame'].meanOverTrue).toBeCloseTo(1.626, 2);
        expect(runs['towards zero, 100 a frame'].meanOverTrue).toBeCloseTo(0.805, 2);
    });
});
