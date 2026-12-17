import { describe, expect, it } from 'vitest';
import { TemporalProbe } from '../../examples/audit/temporal.ts';
import { compactRegions, ResetWindow } from '../../packages/cache/src/reset-window.ts';
import { receiverChanges } from '../../packages/cache/src/radiance-cache-technique.ts';

describe('rendering lab temporal probe', () => {
    it('catches opposite changes at individual pixels despite a flat mean', () => {
        const probe = new TemporalProbe();
        const a = new Float32Array([1, 3]),
            b = new Float32Array([3, 1]);
        expect(probe.push(a)).toEqual({ mean: 2, delta: 0, reversal: 0, reversal4: 0 });
        expect(probe.push(b).reversal).toBe(0);
        expect(probe.push(a)).toEqual({ mean: 2, delta: 1, reversal: 1, reversal4: 0 });
        expect(() => probe.push(new Float32Array([2]))).toThrow();
        expect(() => probe.push(new Float32Array([NaN, 2]))).toThrow();
    });
    it('separates a slow reversal from frame-to-frame noise', () => {
        const probe = new TemporalProbe();
        for (const value of [0, 1, 2, 3, 4, 5, 4, 3, 2]) probe.push(new Float32Array([value]));
        expect(probe.push(new Float32Array([1]))).toEqual({ mean: 1, delta: 1, reversal: 0, reversal4: 4 });
    });
});

const box = (x: number) => ({ min: [x, 0, 0], max: [x + 1, 1, 1] }) as const;
const move = { everything: false, boxes: [box(0), box(0.1)] };
const idle = { everything: false, boxes: [] };

describe('GI-1 reset coverage', () => {
    it('prevents a second mover from forcing a global reset, preserving expiry', () => {
        for (const compact of [false, true]) {
            const window = new ResetWindow();
            for (let i = 0; i < 8; i++) expect(window.push(move, compact).everything).toBe(false);
            expect(window.count).toBe(16);
            const collision = window.push({ everything: false, boxes: [...move.boxes, box(4), box(5)] }, compact);
            expect(window.count).toBe(18);
            expect(collision.everything).toBe(!compact);
            if (compact) expect(collision.boxes.some((b) => b.max[0] >= 6)).toBe(true);
            for (let i = 0; i < 7; i++) window.push(idle, compact);
            expect(window.count).toBe(4);
            expect(window.push(idle, compact)).toEqual(idle);
        }
    });
    it('retains true global changes and clears history at a cut', () => {
        const window = new ResetWindow();
        window.push({ everything: true, boxes: [] }, true);
        for (let i = 1; i < 8; i++) expect(window.push(move, true).everything).toBe(true);
        expect(window.push(move, true).everything).toBe(false);
        window.clear();
        expect(window.push(idle, true)).toEqual(idle);
    });
    it('covers every input box within the shader budget', () => {
        const boxes = Array.from({ length: 128 }, (_, i) => box(i * 0.02 + (i % 2) * 16));
        const result = compactRegions(boxes);
        expect(result.length).toBeLessThanOrEqual(16);
        for (const b of boxes) expect(result.some((r) => r.min[0] <= b.min[0] && r.max[0] >= b.max[0])).toBe(true);
        expect(result.every((b) => b.max[0] - b.min[0] < 8)).toBe(true);
    });
    it('bounds geometry updates separately from material changes', () => {
        const bounds = box(0);
        const changes = {
            regions: [
                { reason: 'geometry', bounds, emits: true },
                { reason: 'material', bounds },
                { reason: 'geometry', bounds, moved: 1, emits: true },
            ],
            global: [],
            lights: [],
            lightsOverflowed: false,
            receivers: [],
        } as const;
        const { stationary, moving } = receiverChanges(changes, 5, 1);
        expect(stationary.regions.map((r) => r.bounds.min[0])).toEqual([-1, -5]);
        expect(moving[0].min[0]).toBe(-1);
        expect(() => receiverChanges(changes, 5, NaN)).toThrow();
    });
});
