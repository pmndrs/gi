import { describe, expect, it } from 'vitest';
import { SphereLighting, sphereWords, type SphereEmitter } from './sphere-light.ts';
import { populateWgsl } from './wgsl/screen-probes.ts';
import { sharcBeginWgsl } from './world-cache/sharc/sharc-wgsl.ts';
import { WORLD_CACHE_PROBE_RAY_BYPASS, WORLD_CACHE_SEPARATE_EMISSION } from './world-cache/world-cache.ts';

describe('explicit sphere lighting', () => {
    const lamp: SphereEmitter = { instance: 0, center: [1, 2, 3], radius: 0.5, radiance: [100, 0, 1] };

    it('represents slot zero and a dark sphere separately from absence', () => {
        expect(sphereWords(null)).toEqual(new Float32Array(12));
        const words = sphereWords(lamp);
        expect(new Uint32Array(words.buffer)[0]).toBe(1);
        expect(Array.from(words.slice(4))).toEqual([1, 2, 3, 0.5, 100, 0, 1, 0]);
        expect(new Uint32Array(sphereWords({ ...lamp, instance: 54, radiance: [0, 0, 0] }).buffer)[0]).toBe(55);
    });

    it('rejects invalid uploads and grid sizes before rendering', async () => {
        for (const instance of [-1, 1.5, 0xffffffff]) expect(() => sphereWords({ ...lamp, instance })).toThrow();
        for (const radius of [-1, 0, Infinity, 1e-90]) expect(() => sphereWords({ ...lamp, radius })).toThrow();
        expect(() => sphereWords({ ...lamp, radiance: [1, NaN, 0] })).toThrow();
        expect(() => sphereWords({ ...lamp, center: [Infinity, 2, 3] })).toThrow();
        for (const pitch of [0, 1.5, 65]) await expect(SphereLighting.create({} as never, { source: () => lamp, pitch })).rejects.toThrow('pitch');
    });

    it('excludes only the first emission term and retains the reflected path', () => {
        expect(WORLD_CACHE_PROBE_RAY_BYPASS & WORLD_CACHE_SEPARATE_EMISSION).toBe(0);
        expect(populateWgsl('')).not.toContain('rcEmitter');
        expect(populateWgsl('', true)).toContain('hit.instance == rcEmitter.x - 1u');
        const begin = sharcBeginWgsl({ fallbackLevels: 3, pyramid: true });
        expect(begin).toMatch(/WORLD_CACHE_SEPARATE_EMISSION\) == 0u .*\{\s*sharcAddToProbeRay\(did, surface.emission\);\s*\}/);
    });
});
