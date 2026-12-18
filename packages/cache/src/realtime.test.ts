import { describe, expect, it } from 'vitest';
import { receiverChanges } from './radiance-cache-technique.ts';
import { historyChangesWords } from './screen-probe-history.ts';
import { screenProbeLayout } from './settings.ts';
import { shGetCoefficients } from './capsaicin-math.ts';

describe('screen probe work budget', () => {
    it('uses the finest spatial pitch that fits and preserves angular resolution', () => {
        for (const [w, h] of [
            [1920, 1080],
            [1280, 720],
            [1931, 1091],
            [1, 1],
            [1, 5999],
            [8192, 17],
        ]) {
            for (const budget of [64, 65, 130, 12345, 110000, 132000, 700000]) {
                const layout = screenProbeLayout(w, h, budget);
                const {
                    probePitch: p,
                    probeCount: [x, y],
                } = layout;
                expect(layout.maxRayCount).toBeLessThanOrEqual(budget);
                expect(layout.maxRayCount).toBe(64 * Math.ceil(w / (p * 2)) * Math.ceil(h / (p * 2)));
                expect(layout.atlasSize).toEqual([x * 8, y * 8]);
                expect(p).toBe(Math.max(8, Math.ceil(w / x), Math.ceil(h / y)));
                if (p > 8) expect(64 * Math.ceil(w / (2 * p - 2)) * Math.ceil(h / (2 * p - 2))).toBeGreaterThan(budget);
            }
        }
    });
    it('preserves the original layout without a cap and rejects unusable caps', () => {
        expect(screenProbeLayout(1920, 1080, 0)).toEqual(screenProbeLayout(1920, 1080));
        for (const n of [-1, 1, 63, 64.5, NaN, Infinity]) expect(() => screenProbeLayout(64, 64, n)).toThrow(RangeError);
    });
    it('recovers the cosine response of an aligned hemisphere from band one', () => {
        for (const z of [0, 0.1, 0.5, 0.7, 1]) {
            const coefficients = shGetCoefficients([Math.sqrt(1 - z * z), 0, z]);
            expect(coefficients[2] * 2.046653415892978).toBeCloseTo(z, 6);
        }
    });
});
describe('receiver history', () => {
    const bounds = { min: [0, 0, 0], max: [1, 1, 1] } as const;
    const changes = {
        regions: [
            { reason: 'geometry', bounds, moved: 0.1, emits: true },
            { reason: 'geometry', bounds, moved: 0.1 },
            { reason: 'material', bounds },
        ],
        global: [],
        receivers: [],
        lights: [],
        lightsOverflowed: false,
    } as const;
    it('keeps moving emitters out of the repeated hard-reset path and leaves ordinary movers alone', () => {
        const { stationary, moving } = receiverChanges(changes, 5);
        expect(moving).toEqual([{ min: [-3, -3, -3], max: [4, 4, 4] }]);
        expect(stationary.regions[0]).toBe(changes.regions[1]);
        expect(stationary.regions[1].bounds.min).toEqual([-5, -5, -5]);
        expect(receiverChanges(changes).stationary).toBe(changes);
        expect(() => receiverChanges(changes, -1)).toThrow();
    });
    it('tags only tight moving emitter bounds and keeps the broad region for SHaRC and GI-1', () => {
        const { moving, emitters } = receiverChanges(changes, 5, 1, true);
        expect(moving).toEqual([{ min: [-1, -1, -1], max: [2, 2, 2] }]);
        expect(emitters).toEqual([bounds]);
        const hard = { everything: false, boxes: [bounds] };
        const words = historyChangesWords(hard, false, moving, emitters);
        expect(Array.from(new Uint32Array(words, 0, 4))).toEqual([1, 0, 0, 2]);
        expect(Array.from(new Float32Array(words, 16, 16))).toEqual([0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0]);
        const regular = receiverChanges(changes, 5, 1);
        expect(regular.emitters).toHaveLength(0);
        expect(Array.from(new Float32Array(historyChangesWords(hard, false, moving), 48, 8))).toEqual([-1, -1, -1, 0, 2, 2, 2, 0]);
        expect(receiverChanges(changes, 0, 1, true).emitters).toHaveLength(0);
    });
    it('limits only the moving emitter margin and preserves the motion endpoints and stationary material', () => {
        const slow = receiverChanges(changes, 5, 1, true, 2);
        expect(slow.moving).toEqual([{ min: [-0.2, -0.2, -0.2], max: [1.2, 1.2, 1.2] }]);
        expect(slow.emitters).toEqual([bounds]);
        expect(slow.stationary).toEqual(receiverChanges(changes, 5, 1).stationary);
        expect(receiverChanges(changes, 5, 1, false, 0).moving).toEqual([bounds]);
        expect(receiverChanges(changes, 5, 1, false, 100).moving).toEqual(receiverChanges(changes, 5, 1).moving);
        for (const value of [-1, NaN, Infinity]) expect(() => receiverChanges(changes, 5, 1, false, value)).toThrow(/denoiserMotionScale/);
    });
    it('keeps both poses, and handles overflow as a soft union without inventing a directional footprint', () => {
        const regions = Array.from({ length: 18 }, (_, i) => ({
            ...changes.regions[0],
            bounds: { min: [i, 0, 0], max: [i + 1, 1, 1] } as const,
        }));
        const { moving, emitters } = receiverChanges({ ...changes, regions }, 5, 1, true);
        expect(emitters).toEqual(regions.slice(0, 15).map((r) => r.bounds));
        expect(moving).toHaveLength(16);
        const words = historyChangesWords({ everything: false, boxes: [] }, false, moving, emitters);
        expect(Array.from(new Float32Array(words, 16 + 15 * 32, 8))).toEqual([14, -1, -1, 0, 19, 2, 2, 0]);
    });
    it('prioritizes hard resets over excess moving regions', () => {
        const words = historyChangesWords({ everything: false, boxes: [bounds] }, true, Array(30).fill(bounds));
        expect(Array.from(new Uint32Array(words, 0, 4))).toEqual([1, 0, 1, 16]);
    });
});
