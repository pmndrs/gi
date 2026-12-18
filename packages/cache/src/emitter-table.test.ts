import { describe, expect, it } from 'vitest';
import { EmitterTable, lightGrid, type MeshEmitter } from './emitter-table.ts';
import { populateWgsl } from './wgsl/screen-probes.ts';

const light = { instance: 0, radiance: [2, 1, 0], center: [-1, 0, 2], radius: 0.25 } as const;
const mesh: MeshEmitter = { instance: 2, radiance: [0, 0, 4], positions: [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 3, 0], indices: [0, 1, 2, 0, 0, 0, 0, 1, 3] };

describe('shared emitter budget', () => {
    it('charges every light, refinement, and partially covered tile against one budget', () => {
        for (const capacity of [1, 3, 8, 32]) for (const adaptive of [false, true]) {
            for (const [width, height] of [[1920, 1080], [3839, 2161], [1, 1], [1, 1080]]) {
                const { pitch, maxRays } = lightGrid(width, height, capacity, 96000, adaptive);
                expect(maxRays).toBeLessThanOrEqual(96000);
                if (pitch > 1) expect(Math.ceil(width / (pitch - 1)) * Math.ceil(height / (pitch - 1)) * capacity * (adaptive ? 2 : 1)).toBeGreaterThan(96000);
            }
        }
        for (const capacity of [0, 1.5, 33]) expect(() => lightGrid(1, 1, capacity, 80, false)).toThrow();
        expect(() => lightGrid(1, 1, 8, 15, true)).toThrow();
    });

    it('packs slot zero, indexed triangles, an area CDF and a second mesh without aliasing', () => {
        const t = new EmitterTable();
        t.pack([light, mesh, { ...mesh, instance: 4, indices: [0, 1, 2] }], 3, 10);
        expect(t.words[0]).toBe(3);
        expect(t.words[4]).toBe(1);
        expect([...t.words.slice(16, 19)]).toEqual([3, 0, 2]);
        expect(t.values[27]).toBe(4);
        expect([...t.words.slice(28, 31)]).toEqual([5, 2, 1]);
        expect([t.triangles[3], t.triangles[15], t.triangles[27]]).toEqual([1, 4, 1]);
        expect(t.values[20]).toBeCloseTo(2 / 3);
        expect(t.values[21]).toBeCloseTo(5 / 6);
        expect(populateWgsl('', 'many')).toContain('rcHasEmitter(hit.instance)');
    });

    it('keeps unsupported, degenerate and overflow sources out of the primary hit exclusion list', () => {
        const t = new EmitterTable();
        t.pack([mesh, light], 2, 1);
        expect([...t.slots]).toEqual([0]);
        expect(t.skipped).toBe(1);
        t.pack([{ ...mesh, indices: [0, 0, 0] }, light, mesh], 1, 4);
        expect([...t.slots]).toEqual([0]);
        expect(t.skipped).toBe(2);
        t.pack([], 1, 1);
        expect(t.words.every(x => !x)).toBe(true);
        expect(t.slots.size).toBe(0);
    });

    it('bounds the uploaded faces, conserves represented area, and packs the next source tightly', () => {
        const t = new EmitterTable();
        const large = { ...mesh, indices: Array(100).fill([0, 1, 2, 0, 1, 3]).flat() };
        t.pack([large, { ...mesh, instance: 3 }], 2, 1000);
        expect(t.triangleCount).toBe(202);
        expect(t.candidateCount).toBe(130);
        expect([...t.words.slice(16, 19)]).toEqual([4, 128, 2]);
        expect(t.values[19]).toBeCloseTo(Math.hypot(2 / 3, 3 - 5 / 6), 4);
        let total = 0;
        for (let i = 0; i < 128; i++) total += t.triangles[12 * i + 7] * t.triangles[12 * i + 11];
        expect(total).toBeCloseTo(400);
    });

    it('bounds the entire shadow sampling geometry, even for a long skinny lamp', () => {
        const t = new EmitterTable();
        t.pack([{ ...mesh, indices: undefined, positions: [-12, 0, 0, 12, 0, 0, 0, 0.01, 0] }], 1, 1);
        const extent = t.values[7];
        expect(extent).toBeGreaterThan(12);
        expect(t.values[11]).toBeLessThan(1);
    });

    it('rejects duplicate identities, malformed indices and invalid uploads', () => {
        const t = new EmitterTable();
        expect(() => t.pack([light, light], 2, 1)).toThrow();
        for (const indices of [[0, 1, 6], [2, 0], [0, -1, 2]]) expect(() => t.pack([{ ...mesh, indices }], 1, 8)).toThrow();
        expect(() => t.pack([{ ...light, radius: NaN }], 1, 2)).toThrow();
    });
});
