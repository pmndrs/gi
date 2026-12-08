import { describe, expect, it } from 'vitest';
import { againstReference, badValues, blockPixels, distanceRings, materialRows, matchShares, normalAxisGroups, NORMAL_AXIS_NAMES, SAMPLE_STATUS, type SampleGrid } from './numbers.ts';

/** A 16 × 8 sample grid: two 8 × 8 blocks side by side. */
const GRID: SampleGrid = { columns: 16, rows: 8, stride: 4 };
const SAMPLES = GRID.columns * GRID.rows;

function filled(value: (sample: number) => number): Float32Array {
    const rgb = new Float32Array(SAMPLES * 3);
    for (let sample = 0; sample < SAMPLES; sample++) rgb.fill(value(sample), sample * 3, sample * 3 + 3);
    return rgb;
}

describe('viewer-split-rc-accuracy numbers', () => {
    it('reads a uniform 10% excess as a +10% bias and 10% block error', () => {
        const reference = filled(() => 0.5);
        const test = filled(() => 0.55);
        const numbers = againstReference(GRID, reference, test, new Uint8Array(SAMPLES).fill(1));
        expect(numbers.bias).toBeCloseTo(0.1, 6);
        expect(numbers.meanError8).toBeCloseTo(0.1, 6);
        expect(numbers.pixels).toBe(SAMPLES);
        expect(blockPixels(GRID)).toBe(32);
    });

    it('leaves samples outside the mask out of both images', () => {
        const reference = filled(() => 1);
        // Wrong by 10 times in the left block, right in the right one; only the right block is compared.
        const test = filled((sample) => (sample % GRID.columns < 8 ? 10 : 1));
        const mask = new Uint8Array(SAMPLES);
        for (let sample = 0; sample < SAMPLES; sample++) mask[sample] = sample % GRID.columns >= 8 ? 1 : 0;
        const numbers = againstReference(GRID, reference, test, mask);
        expect(numbers.bias).toBeCloseTo(0, 6);
        expect(numbers.meanError8).toBeCloseTo(0, 6);
        expect(numbers.pixels).toBe(SAMPLES / 2);
    });

    it('groups compared samples by material, largest first, with each technique bias', () => {
        // Slot 7 on the left half, slot 3 on three quarters of the right half, slot 9 on the rest (too few for a row).
        const slots = new Uint32Array(SAMPLES);
        for (let sample = 0; sample < SAMPLES; sample++) {
            const column = sample % GRID.columns;
            slots[sample] = column < 8 ? 7 : column < 14 ? 3 : 9;
        }
        const mask = new Uint8Array(SAMPLES).fill(1);
        const reference = filled(() => 0.2);
        const brighter = filled((sample) => (slots[sample] === 7 ? 0.4 : 0.2));
        const rows = materialRows(
            {
                slots,
                mask,
                albedo: filled(() => 0.5),
                reference,
                techniques: { first: brighter, second: reference },
                name: (slot) => (slot === 7 ? 'hedge' : undefined),
            },
            40,
        );
        expect(rows.map((row) => row.name)).toEqual(['hedge', 'slot 3']);
        expect(rows[0].samples).toBe(64);
        expect(rows[0].share).toBeCloseTo(0.5, 6);
        expect(rows[0].albedo).toBeCloseTo(0.5, 6);
        expect(rows[0].reference).toBeCloseTo(0.2, 6);
        expect(rows[0].techniques.first.bias).toBeCloseTo(1, 6);
        expect(rows[0].techniques.first.mean).toBeCloseTo(0.4, 6);
        expect(rows[0].techniques.second.bias).toBeCloseTo(0, 6);
        expect(rows[1].samples).toBe(48);
        expect(rows[1].techniques.first.bias).toBeCloseTo(0, 6);
    });

    it('counts the match outcomes as shares of all samples and of surface samples', () => {
        const status = new Uint32Array([SAMPLE_STATUS.sky, SAMPLE_STATUS.matched, SAMPLE_STATUS.matched, SAMPLE_STATUS.giNearer, SAMPLE_STATUS.giFarther, SAMPLE_STATUS.inGap]);
        const shares = matchShares(status);
        expect(shares.sky).toBeCloseTo(1 / 6, 6);
        expect(shares.matched).toBeCloseTo(0.4, 6);
        expect(shares.giNearer).toBeCloseTo(0.2, 6);
        expect(shares.giFarther).toBeCloseTo(0.2, 6);
        // A sample in a gap narrower than Split RC's ray lift is a surface sample, not compared.
        expect(shares.inGap).toBeCloseTo(0.2, 6);
    });

    it('finds values irradiance cannot have', () => {
        expect(badValues(new Float32Array([0, 1, Number.NaN, -0.5, Number.POSITIVE_INFINITY]))).toEqual({ nonFinite: 2, negative: 1 });
    });

    it('groups samples by the axis their normal is nearest, with its sign', () => {
        const normals = new Float32Array([0.1, 0.9, 0.2, -0.8, 0.1, 0.3, 0, 0, -1, 0.6, -0.7, 0, 0.5, 0.2, 0.55]);
        const groups = Array.from(normalAxisGroups(normals), (group) => NORMAL_AXIS_NAMES[group]);
        expect(groups).toEqual(['+y', '-x', '-z', '-y', '+z']);
    });

    it('puts samples in rings of a width by their distance from a point', () => {
        const positions = new Float32Array([1, 0, 0, 0, 2.5, 0, 0, 0, 0.99, 3, 4, 0]);
        expect(Array.from(distanceRings(positions, [0, 0, 0], 1))).toEqual([1, 2, 0, 5]);
        expect(Array.from(distanceRings(positions, [0, 0, 0], 2))).toEqual([0, 1, 0, 2]);
    });
});
