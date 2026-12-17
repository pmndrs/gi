import { describe, expect, it } from 'vitest';
import { cellCdf, expectedRaysPerCell, guidedCell } from './screen-probe-history-cpu.ts';
import { historyChangesWords } from './screen-probe-history.ts';
import { MOTION_WGSL, SAMPLE_GROUP, SAMPLE_WGSL } from './wgsl/screen-probes.ts';

// CPU model of the two scans in SampleScreenProbes. Compare the expected
// counts used by D64 against actual guided draws, including receivers with
// no history that still get their own uniform sample.
function distribution(energy: number[], caps: number[]) {
    const base = cellCdf(energy);
    const motion = cellCdf(caps.map((cap) => (cap === 1 ? 4 : cap === 6 ? 1 : 0)));
    const w = base.total > 0 ? Math.min(motion.total / 16, 0.375) : 0;
    return { total: base.total, cdf: base.cdf.map((v, i) => v * (1 - w) + w * motion.cdf[i]) };
}

describe('directional motion guiding', () => {
    const fill = (v: number) => new Array<number>(64).fill(v);

    it('preserves the header and tight bounds when the first box is a hard reset', () => {
        const hard = { everything: false, boxes: [{ min: [1, 2, 3], max: [4, 5, 6] }] } as const;
        const box = { min: [-1, -2, -3], max: [7, 8, 9] } as const;
        const before = new Float32Array(historyChangesWords(hard, false, [box], [box]));
        const after = new Float32Array(historyChangesWords(hard, false, [box], [box], true));
        expect(before[11]).toBe(0);
        expect(after[11]).toBe(1);
        before[11] = 1;
        expect(after).toEqual(before);
        expect(new Float32Array(historyChangesWords(hard, false, [box], [], true))[11]).toBe(0);
        expect([...SAMPLE_GROUP.entries].find(({ binding }) => binding === 17)?.buffer?.type).toBe('uniform');
        expect(SAMPLE_WGSL).toContain(MOTION_WGSL);
    });

    it('preserves coverage of black probes and ignores broad fallback boxes', () => {
        const energy = fill(1);
        const caps = fill(2);
        expect(distribution(energy, caps)).toEqual(cellCdf(energy));
        caps[23] = 1;
        const black = distribution(fill(0), caps);
        expect(expectedRaysPerCell(fill(1).map(Boolean), black, 0.5)).toEqual(fill(1));
        expect(guidedCell(53, true, black, 0.999, 0.5)).toBe(53);
    });

    it('redirects guided draws without changing the 64-ray budget or their expected counts', () => {
        const caps = fill(0);
        caps[3] = 1;
        caps[63] = 6;
        const energy = fill(0);
        energy[9] = 1;
        const cdf = distribution(energy, caps);
        const history = energy.map((_, i) => i % 2 === 1);
        const expected = expectedRaysPerCell(history, cdf, 0.5);
        expect(expected.reduce((a, b) => a + b)).toBe(64);
        expect(Math.min(...expected)).toBe(0.5);
        expect(expected[3]).toBe(4.5);
        expect(expected[63]).toBe(1.5);
        const observed = fill(0);
        for (let i = 0; i < 64; ++i) {
            for (let j = 0; j < 32; ++j) observed[guidedCell(i, history[i], cdf, (j + 0.5) / 32, 0.5)] += 1 / 32;
        }
        expect(observed).toEqual(expected);
        caps[0] = 1;
        // With 32 history cells and half uniform draws, 16 rays are guided.
        // Even a full motion mask must leave 10 expected draws for the base.
        expect(expectedRaysPerCell(history, distribution(energy, caps), 0.5)[9]).toBe(10.5);
    });
});
