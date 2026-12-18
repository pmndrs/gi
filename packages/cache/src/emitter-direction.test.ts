import { describe, expect, it } from 'vitest';
import { historyChangesWords } from './screen-probe-history.ts';
import { BLEND_WGSL, blendWgsl, sampleWgsl } from './wgsl/screen-probes.ts';

describe('emitter direction confidence', () => {
    const box = { min: [0, 1, 2], max: [3, 4, 5] } as const;
    const hard = { boxes: [box], everything: false };

    it('keeps indirect receivers out of ordinary caps, guides and hard resets', () => {
        const data = historyChangesWords(hard, true, [box], [box], true, [box]);
        expect(Array.from(new Uint32Array(data, 0, 4))).toEqual([1, 0, 1, 2]);
        const floats = new Float32Array(data);
        expect([floats[11], floats[19]]).toEqual([1, 3]);
        expect(Array.from(floats.slice(20, 28))).toEqual([0, 1, 2, 0, 3, 4, 5, 0]);
        const empty = historyChangesWords({ everything: false, boxes: [] }, true, [], [], false, [box]);
        expect(new Float32Array(empty)[19]).toBe(1);
        expect(new Uint32Array(empty)[3]).toBe(0);
        expect(new Float32Array(historyChangesWords({ everything: true, boxes: [] }, true, [], [], false, [box]))[19]).toBe(0);
        const full = Array(15).fill(box);
        expect(historyChangesWords(hard, false, full, [], false, [box])).toEqual(historyChangesWords(hard, false, full));
    });

    it('only discounts common energy for selective response, preserving the vote and disagreement floors', () => {
        const gate = { ratio: 3, minVotes: 6 };
        const shader = blendWgsl({ ...gate, selective: true });
        expect(blendWgsl(gate)).toEqual(blendWgsl({ ...gate, selective: false }));
        expect(blendWgsl(gate)).not.toContain('steadyEstimate');
        expect(shader).toContain('steadyEstimate = 0.8 * min(a, b)');
        expect(shader).toContain('a - steadyEstimate');
        expect(shader).toContain('b - steadyEstimate');
        expect(shader).toContain('rising >= 6u && rising >= 4u * falling && 2u * rising >= litBins');
        expect(shader).toContain('falling >= 6u && falling >= 4u * rising && 2u * falling >= litBins');
        expect(shader).toContain('smoothstep(0.5, 0.9, contrast)');
    });

    it('changes the local ray distribution and blend together, keeping ordinary history elsewhere', () => {
        const sample = sampleWgsl(true);
        expect(sampleWgsl()).not.toContain('rcInBounceWindow');
        expect(sample).toContain('rcInBounceWindow(worldPosition)');
        expect(sample.indexOf('uniformShare = 1.0;')).toBeLessThan(sample.indexOf('if (uniformShare <= 0.0)'));
        const shader = blendWgsl({ uniformWeight: 0.5 });
        expect(shader).not.toContain('rcTotalOld');
        expect(shader).toContain('uniformUpdate = rcInBounceWindow(origin)');
        expect(shader).toContain('uniformUpdate && historyCount > 0u && weight < 5e-1');
        expect(shader).toContain('mix(previousRadiance.xyz, frameMean.xyz, 5e-1), radiance.w');
        expect(blendWgsl({ uniformWeight: 0 })).toEqual(blendWgsl({}));
        for (const uniformWeight of [-1, 1.1, NaN]) expect(() => blendWgsl({ uniformWeight })).toThrow(RangeError);
    });

    it('only enables the blend test when requested and validates shader constants', () => {
        expect(BLEND_WGSL).not.toContain('rcInBounceWindow');
        expect(blendWgsl({ voteRatio: 3 })).toEqual(blendWgsl({}));
        expect(blendWgsl({ voteRatio: 1.5 })).toContain('a > 1.5e+0 * b');
        expect(blendWgsl({ voteRatio: 1.5 })).toContain('b > 1.5e+0 * a');
        for (const voteRatio of [1, Infinity, NaN]) expect(() => blendWgsl({ voteRatio })).toThrow(RangeError);
        const shader = blendWgsl({});
        expect(shader).toContain('newEnergy > 4e+0 * oldEnergy && rising >= 8u');
        expect(shader).toContain('falling >= 4u * rising && 3u * falling >= 2u * litBins');
        expect(shader).toContain('radiance = vec4f(frameMean.xyz, radiance.w);');
        const start = shader.indexOf('var eligible = false;');
        const barrier = shader.indexOf('workgroupBarrier();', start);
        expect(start).toBeGreaterThan(0);
        expect(barrier).toBeGreaterThan(start);
        expect(barrier).toBeLessThan(shader.indexOf('if (!isProbe)', start));
        for (const invalid of [{ ratio: 1 }, { ratio: NaN }, { minVotes: 1.5 }, { minVotes: 0 }, { minVotes: 65 }]) {
            expect(() => blendWgsl(invalid)).toThrow(RangeError);
        }
    });
});
