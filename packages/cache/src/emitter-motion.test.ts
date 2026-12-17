import type { DirtyRegion, SceneChanges } from '@pmndrs/gi-core/platform/contract/scene-copy';
import { describe, expect, it } from 'vitest';
import { splitEmitterMotion } from './emitter-motion.ts';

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
