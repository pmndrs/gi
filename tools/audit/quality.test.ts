import { describe, expect, it } from 'vitest';
import { response, stability } from '../../examples/audit/quality.ts';

describe('GI lab', () => {
    it('counts the first frame of a sustained crossing and rejects spikes', () => {
        expect(response([1, 0, 1, 1, 1, 1, 1], 0.9, true)).toBe(3);
        expect(response([1, 0, 0, 0, 0], 0.1, false)).toBeNull();
        expect(response([1, 0, 0, 0, 0, 0], 0.1, false)).toBe(2);
    });
    it('detects local flicker even with a flat image mean', () => {
        const a = new Float32Array([0, 2]);
        const b = new Float32Array([2, 0]);
        expect(stability([a, b])).toEqual({ mean: 1, relativeRms: 1, relativeDelta: 2 });
        expect(stability([a, a]).relativeRms).toBe(0);
        expect(() => stability([new Float32Array([0])])).toThrow();
    });
});
