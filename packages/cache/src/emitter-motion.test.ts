import type { DirtyRegion, SceneChanges } from '@pmndrs/gi-core/platform/contract/scene-copy';
import { describe, expect, it } from 'vitest';
import { EmitterMotionWindow, probeMotionOptions, splitEmitterMotion } from './emitter-motion.ts';

const bounds = { min: [0, 0, 0], max: [1, 0.5, 0.5] } as const;
const spawn: DirtyRegion = { reason: 'geometry', bounds, instance: 0, emits: true };
const move: DirtyRegion = { ...spawn, moved: 1 };
const changes: SceneChanges = { regions: [move], global: ['sun'], receivers: [bounds], lights: [], lightsOverflowed: true };

describe('splitEmitterMotion', () => {
    it('leaves the ordinary path unchanged when disabled or no emitters are active', () => {
        expect(splitEmitterMotion(changes).changes).toBe(changes);
        expect(splitEmitterMotion(changes, new Set()).changes).toBe(changes);
    });

    it('keeps exact creation bounds in the geometry path without emitter expansion', () => {
        const split = splitEmitterMotion({ ...changes, regions: [spawn] }, new Set([0]), 5);
        expect(split.changes.regions).toEqual([{ ...spawn, emits: false }]);
        expect(split.world).toEqual([]);
        expect(spawn.emits).toBe(true);
    });

    it('keeps old and new boxes for reflected response, identically for dark controls', () => {
        const regions: DirtyRegion[] = [move, { ...move, bounds: { min: [1, 0, 0], max: [2, 0.5, 0.5] } }];
        const slots = new Set([0]);
        const lit = splitEmitterMotion({ ...changes, regions }, slots, 5);
        const dark = splitEmitterMotion({ ...changes, regions: regions.map((region) => ({ ...region, emits: false })) }, slots, 5);
        expect(lit).toEqual(dark);
        expect(lit.changes).toEqual({ ...changes, regions: [] });
        expect(lit.world).toEqual([
            { min: [-3, -3, -3], max: [5, 3.5, 3.5] },
        ]);
    });

    it('selects multiple slots, leaving merged, unrelated and material events alone', () => {
        const other: DirtyRegion[] = [
            { ...move, instance: 4 },
            { ...move, instance: 5, emits: false },
            { reason: 'geometry', bounds, emits: true },
            { ...spawn, reason: 'material' },
        ];
        const regions = [move, ...other, { ...move, instance: 7, moved: 0 }];
        const split = splitEmitterMotion({ ...changes, regions }, new Set([0, 7]), 1);
        expect(split.changes.regions).toEqual(other);
        expect(split.world).toEqual(Array(2).fill({ min: [-1, -1, -1], max: [2, 1.5, 1.5] }));
    });

    it('rejects invalid local update radii', () => {
        for (const invalid of [-1, NaN, Infinity]) expect(() => splitEmitterMotion(changes, new Set([0]), invalid)).toThrow(RangeError);
    });
});

describe('EmitterMotionWindow', () => {
    const options = { reach: 5, frames: 3 };
    const far = { min: [30, 0, 0], max: [31, 1, 1] } as const;

    it('expires the probe and world regions independently, including the motion frame', () => {
        for (const frames of [1, 2, 3, 6]) {
            const world = new EmitterMotionWindow();
            const probes = new EmitterMotionWindow();
            const probe = probeMotionOptions(options, { frames });
            for (let i = 0; i < 7; i++) {
                const boxes = i === 0 ? [bounds] : [];
                expect(world.update(boxes, i, options, 2)).toHaveLength(Number(i < 3));
                expect(probes.update(boxes, i, probe, 2)).toHaveLength(Number(i < frames));
            }
        }
        expect(probeMotionOptions(options, {})).toBe(options);
        expect(probeMotionOptions(undefined, { frames: 1 })).toBeUndefined();
        expect(probeMotionOptions(options, undefined)).toBeUndefined();
        for (const frames of [0, -1, 1.5, NaN, Infinity]) expect(() => probeMotionOptions(options, { frames })).toThrow(RangeError);
    });

    it('widens only selected motion and preserves both ends of a teleport', () => {
        const input = { ...changes, regions: [move, { ...move, bounds: far }, { ...move, instance: 2 }] };
        const selected = new Set([0]);
        const result = splitEmitterMotion(input, selected, 1, options.reach);
        expect(result.changes).toEqual(splitEmitterMotion(input, selected, 1).changes);
        expect(result.world).toEqual([
            { min: [-5, -5, -5], max: [6, 5.5, 5.5] },
            { min: [25, -5, -5], max: [36, 6, 6] },
        ]);
    });

    it('bounds probe expansion by actual travel while keeping the SHaRC margin', () => {
        const slots = new Set([0]);
        const small = { ...changes, regions: [{ ...move, moved: 0.125 }] };
        expect(splitEmitterMotion(small, slots, 0, 5, 6).world[0].min[0]).toBe(-0.75);
        expect(splitEmitterMotion(small, slots, 0, 5).world[0].min[0]).toBe(-5);
        expect(splitEmitterMotion(changes, slots, 0, 5, 6).world[0].min[0]).toBe(-5);
    });

    it('expires vacated regions by frame number, including gaps and the frame of motion', () => {
        const window = new EmitterMotionWindow();
        window.update([bounds], 2, options, 4);
        expect(window.update([bounds], 3, options, 4)).toEqual([bounds]);
        expect(window.update([far], 4, options, 4)).toEqual([far, bounds]);
        expect(window.update([], 6, options, 4)).toEqual([far]);
        expect(window.update([], 7, options, 4)).toEqual([]);
    });

    it('forgets old windows on disable, reset, rewind or a footprint change', () => {
        const window = new EmitterMotionWindow();
        for (const setting of [undefined, { ...options, frames: 1 }, { ...options, reach: 1 }]) {
            window.update([bounds], 4, options, 4);
            expect(window.update([], 5, setting, 4)).toEqual([]);
            expect(window.update([], 6, options, 4)).toEqual([]);
        }
        window.update([bounds], 8, options, 4);
        expect(window.update([], 0, options, 4)).toEqual([]);
        window.update([bounds], 1, options, 4);
        window.clear();
        expect(window.update([], 2, options, 4)).toEqual([]);
    });

    it('retains coverage of every new source under pressure with bounded storage', () => {
        const window = new EmitterMotionWindow();
        for (let frame = 0; frame < 20; frame++) {
            const inputs = Array.from({ length: 32 }, (_, i) => {
                const x = frame * 200 + i * 4;
                return { min: [x, 0, 0], max: [x + 1, 1, 1] } as const;
            });
            const output = window.update(inputs, frame, options, 16);
            expect(output.length).toBeLessThanOrEqual(32);
            for (const input of inputs) expect(output.some(b => b.min[0] <= input.min[0] && b.max[0] >= input.max[0])).toBe(true);
        }
    });

    it('validates the window even on still frames', () => {
        for (const invalid of [{ reach: Infinity }, { reach: -1 }, { frames: 0 }, { frames: 1.5 }, { minNewWeight: NaN }, { minNewWeight: 1.1 }, { minNewWeight: 0 }]) {
            expect(() => new EmitterMotionWindow().update([], 0, { ...options, ...invalid }, 16)).toThrow(RangeError);
        }
    });
});
