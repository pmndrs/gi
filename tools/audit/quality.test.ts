import { describe, expect, it } from 'vitest';
import { localChanges, measurementWindow, response, stability, tracking } from '../../examples/audit/quality.ts';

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

it('distinguishes an isolated flash from monotone motion in the last partial tile', () => {
    const a = new Float32Array(81).fill(1);
    const b = a.slice();
    b[80] = 3;
    const c = b.slice();
    c[80] = 5;
    expect(localChanges([a, b, c], 9).peakReversal).toBe(0);
    expect(localChanges([a, b, a], 9).peakReversal).toBeGreaterThan(1.9);
});

it('finds the delay and amplitude of a periodic receiver signal', () => {
    const values = Array.from({ length: 160 }, (_, i) => 4 + 2 * Math.cos((2 * Math.PI * (i - 9)) / 80));
    expect(tracking(values, 80).delayFrames).toBeCloseTo(9);
    expect(tracking(values, 80).amplitude).toBeCloseTo(2);
});

it('scores the same two complete swing cycles for brightness and delay', () => {
    const { start, end } = measurementWindow('swing');
    const series = Array.from({ length: 240 }, (_, i) => (i < 80 ? 0 : 2 + Math.cos((i * 2 * Math.PI) / 80)));
    const selected = series.slice(start, end);
    expect(selected.length).toBe(160);
    expect(stability(selected.map((v) => Float32Array.of(v))).mean).toBeCloseTo(2, 6);
    expect(tracking(selected, 80).amplitude).toBeCloseTo(1, 6);
    expect(measurementWindow('step')).toEqual({ start: 60, end: 120 });
    expect(measurementWindow('scene')).toEqual({ start: 0, end: 60 });
});

it('keeps unmasked flashes and excludes whole emitter tiles only in receiver statistics', () => {
    const a = new Float32Array(16).fill(1);
    const b = a.slice();
    b[2] = 10;
    const covered = new Uint8Array(16);
    covered[0] = 1;
    const score = localChanges([a, b, a], 16, covered);
    expect(score.peakReversal).toBeGreaterThan(0);
    expect(score.receiverTileFraction).toBe(0.5);
    expect(score.receiverPeakReversal).toBe(0);
});
