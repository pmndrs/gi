import { describe, expect, it } from 'vitest';
import { compareImages, movedHitShare } from './compare.ts';

const image = (...pixels: [number, number, number][]) => new Float32Array(pixels.flat());

describe('compareImages', () => {
    it('finds no difference between equal images', () => {
        const a = image([1, 1, 1], [0.5, 0.2, 0.1]);
        const result = compareImages(a, a, 0.05, 0.01);
        expect(result.meanRelative).toBe(0);
        expect(result.differingShare).toBe(0);
        expect(result.worstRelative).toBe(0);
        expect(result.pixels).toBe(2);
    });

    it('counts a pixel off by more than the tolerance, relative to the reference', () => {
        const reference = image([1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]);
        const compared = image([1, 1, 1], [1, 1, 1], [1, 1, 1], [1.2, 1.2, 1.2]);
        const result = compareImages(reference, compared, 0.05, 0.01);
        expect(result.differingShare).toBeCloseTo(0.25);
        expect(result.worstRelative).toBeCloseTo(0.2);
        expect(result.meanRelative).toBeCloseTo(0.05);
    });

    it('measures near-black pixels against the floor, not their own tiny value', () => {
        const reference = image([0, 0, 0.0001], [1, 1, 1]);
        const compared = image([0, 0, 0.0003], [1, 1, 1]);
        // 0.0002 apart: twice the reference pixel, but a fiftieth of the floor.
        expect(compareImages(reference, compared, 0.05, 0.01).differingShare).toBe(0);
    });

    it('throws on images of different sizes', () => {
        expect(() => compareImages(image([1, 1, 1]), image([1, 1, 1], [1, 1, 1]), 0.05, 0.01)).toThrow(/differ in size/);
    });
});

describe('movedHitShare', () => {
    it('counts the pixels whose hit moved further than the distance', () => {
        const reference = image([0, 0, 0], [1, 2, 3], [4, 5, 6]);
        const compared = image([0, 0, 0], [1, 2, 3.0005], [4, 5.5, 6]);
        expect(movedHitShare(reference, compared, 0.001)).toBeCloseTo(1 / 3);
    });
});
