import { describe, expect, it } from 'vitest';
import { referenceLights } from './light-pair.ts';

function sources() {
    const a = { intensity: 12, color: { r: 1, g: 0.9, b: 0.8 }, userData: { giLightGroup: 0 } };
    const b = { intensity: 11, color: { r: 0.7, g: 0.8, b: 1 }, userData: { giLightGroup: 1 } };
    return { a, b };
}

describe('two-source reference transport', () => {
    it('mirrors reference power without changing authored spectra or direct lights', () => {
        const { a, b } = sources();
        const pair = referenceLights(a, b);
        const reference = structuredClone([a, b]);
        for (const [x, y, mask] of [
            [1, 1, 0],
            [0, 1, 1],
            [1, 0, 2],
            [0, 0, 3],
            [0.25, 1, 0],
            [1, 0.25, 0],
        ]) {
            a.intensity = 12 * x;
            b.intensity = 11 * y;
            pair.sync(() => expect([a, b]).toEqual(reference));
            expect(pair.dormantMask).toBe(mask);
            expect(pair.powers).toEqual([x, y]);
            expect([a.intensity, b.intensity]).toEqual([12 * x, 11 * y]);
        }
    });

    it('restores direct lighting and retains the last valid ratios after a failed update', () => {
        const { a, b } = sources();
        const pair = referenceLights(a, b);
        a.intensity = 0;
        expect(() =>
            pair.sync(() => {
                throw new Error('sync failed');
            }),
        ).toThrow('sync failed');
        expect(a.intensity).toBe(0);
        expect(pair.powers).toEqual([1, 1]);
    });

    it('rejects changed source identities, colors and invalid intensities', () => {
        const { a, b } = sources();
        expect(() => referenceLights(a, a)).toThrow();
        const pair = referenceLights(a, b);
        for (const value of [-1, Infinity, NaN]) {
            b.intensity = value;
            expect(() => pair.sync(() => {})).toThrow();
        }
        b.intensity = 11;
        b.userData.giLightGroup = 0;
        expect(() => pair.sync(() => {})).toThrow();
        b.userData.giLightGroup = 1;
        b.color.g = 0.01;
        expect(() => pair.sync(() => {})).toThrow();
    });
});
