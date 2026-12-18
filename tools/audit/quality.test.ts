import { describe, expect, it } from 'vitest';
import { localChanges, measurementWindow, spikeReport, response, stability, tracking } from '../../examples/audit/quality.ts';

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

describe('moving spike report', () => {
    it('matches localChanges and pairs the same pixel in GI and displayed light', () => {
        const a = new Float32Array(25).fill(1);
        const b = a.slice();
        b[2] = 30;
        b[10] = 5;
        b[16] = 7;
        b[24] = 9;
        const quiet = new Float32Array(a.length).fill(80);
        const flash = quiet.slice();
        flash[2] = 84;
        flash[10] = 180;
        const empty = new Uint8Array(a.length);
        const mask = empty.slice();
        mask[2] = 1;
        const normal = localChanges([a, b, a], 25, mask);
        const { irradiance, display } = spikeReport([a, b, a], [quiet, flash, quiet], 25, 8, 300, [empty, mask, empty]);
        expect(irradiance.all?.peakReversal).toBeCloseTo(normal.peakReversal);
        expect(irradiance.receiver?.p99Reversal).toBeCloseTo(normal.receiverP99Reversal!);
        expect(irradiance.receiver?.peakReversal).toBeCloseTo(normal.receiverPeakReversal!);
        expect(irradiance.emitter?.tiles).toBe(1);
        expect(irradiance.adjacent?.tiles).toBe(1);
        expect(irradiance.distant?.tiles).toBe(2);
        expect(irradiance.all?.worstTile).toMatchObject({ x: 192, y: 0, samples: 1, region: 'distant', frame: 301, irradiance: 8, display: 0 });
        expect(irradiance.all?.worstPixel).toMatchObject({ x: 16, y: 0, projected: [0, 1, 0], irradiance: [1, 30, 1], display: [80, 84, 80], reversal: 29 });
        expect(display.clear?.flashes).toEqual([
            { x: 80, y: 0, frame: 301, irradiance: [1, 5, 1], display: [80, 180, 80], projected: [0, 0, 0] },
        ]);
        expect(irradiance.clear).not.toHaveProperty('flashes');
        expect(display.all?.worstTile).toMatchObject({ x: 64, region: 'adjacent', display: 12.5, irradiance: 0.5, pixel: { x: 80 } });
    });

    it('reports the center frame of the event and preserves row boundaries', () => {
        const frames = Array.from({ length: 60 }, () => new Float32Array(81).fill(2));
        frames[41][80] = 0;
        const masks = frames.map(() => new Uint8Array(81));
        masks[0][8] = 1;
        const { irradiance } = spikeReport(frames, frames, 9, 8, 300, masks);
        expect(irradiance.all?.worstTile).toMatchObject({ x: 64, y: 64, frame: 341, region: 'adjacent' });
        expect(irradiance.distant).toBeNull();
        expect(irradiance.all?.p99).toBe(0);
        expect(irradiance.all?.p999).toBe(2);
        expect(irradiance.all?.p99Reversal).toBeCloseTo(localChanges(frames, 9).p99Reversal);
    });

    it('keeps a receiver beside a moving emitter unless the pixel is covered in the three-frame window', () => {
        const base = Float32Array.of(1, 1, 1, 1);
        const flash = Float32Array.of(10, 8, 7, 3);
        const masks = [Uint8Array.of(1, 0, 0, 0), Uint8Array.of(0, 1, 0, 0), Uint8Array.of(0, 0, 1, 0)];
        const { display } = spikeReport([base, flash, base], [base, flash, base], 4, 8, 300, masks);
        expect(display.receiver).toBeNull();
        expect(display.clear).toMatchObject({ count: 1, peak: 2, worstPixel: { x: 24, y: 0, frame: 301 } });
    });

    it('rejects grid mismatches and avoids inventing untracked emitter regions', () => {
        const frames = [1, 2, 3].map(v => Float32Array.of(v));
        expect(() => spikeReport(frames, frames.slice(1), 1, 8, 0)).toThrow();
        expect(() => spikeReport(frames, frames, 1, 8, 0, [])).toThrow();
        expect(spikeReport(frames, frames, 1, 8, 0).irradiance).not.toHaveProperty('receiver');
    });
});
