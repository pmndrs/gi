import { describe, expect, it } from 'vitest';
import type { SceneChanges } from '@pmndrs/gi-core/platform/contract/scene-copy';
import { emitterTrace } from './wgsl/emitter-lighting.ts';
import { EmitterTable } from './emitter-table.ts';
import { EmitterReuse, REUSE_BYTES } from './emitter-reuse.ts';

const light = { instance: 0, center: [0, 1, 0], radius: 0.4, radiance: [1, 1, 1] } as const;
const clean: SceneChanges = { regions: [], lights: [], global: [], receivers: [], lightsOverflowed: false };
const move = { reason: 'geometry', moved: 1, instance: 0, bounds: { min: [0, 0, 0], max: [1, 1, 1] } } as const;

function setup() {
    const t = new EmitterTable();
    const r = new EmitterReuse();
    t.pack([light], 32, 64);
    r.pack(t, clean, 0);
    return { t, r };
}

describe('emitter visibility reuse', () => {
    it('uses integrated transmission only when enabled for both emitter types', () => {
        const control = emitterTrace(1, true);
        expect(control).not.toContain('giTraceTransmission');
        expect(control).toContain('giTraceAny(ray)');
        const integrated = emitterTrace(1, true, false, false, true);
        expect(integrated).toContain('return giTraceTransmission(ray)');
        expect(integrated.match(/rcShadowVisibility\(GiRay/g)).toHaveLength(2);
        expect(integrated).not.toContain('giTraceAny(');
    });

    it('specializes corner weights without changing shadow sampling', () => {
        for (const period of [0, 1, 2, 3, 4]) {
            const baseline = emitterTrace(period, true);
            const variant = emitterTrace(period, true, true);
            expect(baseline).toEqual(emitterTrace(period, true, false));
            expect(baseline).not.toContain('support * confidence');
            expect(variant).toContain('support * confidence');
            const broad = emitterTrace(period, true, true, true);
            const grazing = emitterTrace(period, true, true, 'grazing');
            expect(variant).toContain('let distanceToEdge = corner;');
            expect(broad).toContain('let distanceToEdge = min(dx, dy);');
            expect(grazing).toContain('dot(n, rcLoadNormal(pixel))');
            expect(grazing).toContain('mix(min(dx, dy), corner, trusted)');
            const retained = 'max(edgeWeight, 0.375), light.info.z == 0u && reuse';
            expect(grazing).toContain(retained);
            expect(variant).not.toContain(retained);
            expect(broad).not.toContain(retained);
            expect(grazing.match(/rc(?:Sphere|Mesh)Sample\(/g)).toEqual(baseline.match(/rc(?:Sphere|Mesh)Sample\(/g));
            expect(variant.match(/rc(?:Sphere|Mesh)Sample\(/g)).toEqual(baseline.match(/rc(?:Sphere|Mesh)Sample\(/g));
        }
    });

    it('marks only newly registered sphere lanes for the current frame, including dark blockers', () => {
        const { t, r } = setup();
        const mesh = { instance: 87, positions: [0, 1, 2, 0, 2, 2, 0, 1, 3], radiance: light.radiance };
        const spheres = Array.from({ length: 31 }, (_, i) =>
            ({ ...light, instance: i * 2, radiance: [0, 0, 0] as const }));
        t.pack([mesh, ...spheres], 32, 64);
        const add = (instance: number) => ({ reason: 'geometry', bounds: move.bounds, instance } as const);
        const changes = { ...clean, regions: [add(87), add(2), add(60), add(100), move] };
        expect(r.pack(t, changes, 1)[3]).toBe(0);
        expect(r.pack(t, changes, 2, true)[3]).toBe(0x80000004);
        expect(r.pack(t, clean, 3, true)[3]).toBe(0);
        expect(r.pack(t, changes, 8, true)[3]).toBe(0);
    });

    it('only clears visibility history for intersecting segments and excludes the sampled light', () => {
        const shader = emitterTrace(1, true, false, false, true, true);
        expect(shader).toContain('rcReuse.flags.w & ~(1u << lane)');
        expect(shader).toContain('saturate(dot(segment, delta) / length2)');
        expect(shader).toContain('rcArrivalShadow(lane, p, sampledTarget)');
        expect(shader).toContain('if (newlyBlocked) { blend = false; }');
        expect(emitterTrace(1, true)).not.toContain('rcArrivalShadow');
    });

    it('compares exact shape and pose per lane independently of radiance', () => {
        const { t, r } = setup();
        expect(r.mask).toBe(0);
        t.pack([{ ...light, radiance: [5, 0, 0] }], 32, 64);
        expect(r.pack(t, clean, 1)[0]).toBe(1);
        t.pack([{ ...light, center: [0, 1.001, 0] }], 32, 64);
        expect([...r.pack(t, clean, 2).slice(0, 3)]).toEqual([0, 0, 1]);
        t.pack([{ ...light, radius: 0.45 }], 32, 64);
        expect([...r.pack(t, clean, 3).slice(0, 3)]).toEqual([0, 0, 0]);
        t.pack([{ ...light, instance: 1, radius: 0.45 }], 32, 64);
        expect(r.pack(t, clean, 4)[2]).toBe(0);
    });

    it('keeps per-lane centers for filtering even on a forced visibility refresh', () => {
        const { t, r } = setup();
        const second = { ...light, instance: 1, center: [2, 3, 4] } as const;
        t.pack([light, second], 32, 64);
        r.pack(t, clean, 1);
        r.reset();
        t.pack([second, light], 32, 64);
        const words = r.pack(t, clean, 2);
        const centers = new Float32Array(words.buffer, REUSE_BYTES - 32 * 16);
        expect(words[0]).toBe(0);
        expect([...centers.slice(0, 3)]).toEqual(light.center);
        expect([...centers.slice(4, 7)]).toEqual(second.center);
    });

    it('detects mesh edits in place at equal area and centroid', () => {
        const { t, r } = setup();
        const positions = [-3, 0, 0, 3, 0, 0, 0, 3, 0];
        const mesh = { positions, instance: 1, radiance: light.radiance };
        t.pack([mesh], 32, 64);
        r.pack(t, clean, 1);
        const words = r.pack(t, clean, 2);
        expect(words.byteLength).toBe(REUSE_BYTES);
        expect(words[0]).toBe(1);
        expect([...new Float32Array(words.buffer, 16, 3)]).toEqual([3, 2, 0]);
        positions[0] = 3;
        positions[3] = -3;
        t.pack([mesh], 32, 64);
        expect(r.pack(t, clean, 3)[2]).toBe(0);
    });

    it('keeps both move endpoints and never exempts material or unattributed changes', () => {
        const { t, r } = setup();
        const end = { ...move, bounds: { min: [2, 0, 0], max: [3, 1, 1] } } as const;
        const regions = [move, end, { ...move, reason: 'material' }, { reason: 'geometry', bounds: move.bounds }] as const;
        const words = r.pack(t, { ...clean, regions }, 1);
        expect(r.boxCount).toBe(3);
        const base = 4 + 32 * 4;
        const data = new Float32Array(words.buffer);
        expect(data[base]).toBeLessThan(0);
        expect(data[base + 4]).toBeGreaterThan(3);
        expect([words[base + 3], words[base + 11], words[base + 19]]).toEqual([1, 0, 0]);
    });

    it('handles 32 simultaneous moves and the high lane bit', () => {
        const { t, r } = setup();
        const sources = Array.from({ length: 32 }, (_, instance) => ({ ...light, instance }));
        t.pack(sources, 32, 64);
        r.pack(t, clean, 1);
        const regions = sources.flatMap(({ instance }) => [{ ...move, instance }, { ...move, instance }]);
        expect(r.pack(t, { ...clean, regions }, 2)[0]).toBe(0xffffffff);
        expect(r.boxCount).toBe(32);
    });

    it('fails closed on frame gaps, resets, unbounded edits and overflow', () => {
        const { t, r } = setup();
        expect(r.pack(t, clean, 2)[2]).toBe(0);
        r.reset();
        expect(r.pack(t, clean, 3)[2]).toBe(0);
        expect(r.pack(t, { ...clean, global: ['sun'] }, 4)[2]).toBe(0);
        expect(r.pack(t, { ...clean, lightsOverflowed: true }, 5)[2]).toBe(0);
        const bad = { ...move, bounds: { min: [-Infinity, 0, 0], max: [0, 0, 0] } } as const;
        expect(r.pack(t, { ...clean, regions: [bad] }, 6)[2]).toBe(0);
        expect(r.pack(t, { ...clean, regions: Array(65).fill({ ...move, reason: 'material' }) }, 7)[2]).toBe(0);
        expect(r.pack(t, clean, 8)[0]).toBe(1);
    });
});
