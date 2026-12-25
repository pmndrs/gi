import { describe, expect, it } from 'vitest';
import { sampleScreenProbesWgsl, SAMPLE_WGSL } from './wgsl/screen-probes.ts';
import { DEFAULT_HASH_GRID_CACHE_OPTIONS, hashGridCacheBufferLayout, hashGridCacheCapacity } from './world-cache/capacity.ts';
import { generateMultibounceReservoirsWgsl, generateReservoirsWgsl, populateCellsWgsl } from './world-cache/hash-grid-population-wgsl.ts';

describe('lamp pair shader specialization', () => {
    const layout = hashGridCacheBufferLayout(hashGridCacheCapacity(DEFAULT_HASH_GRID_CACHE_OPTIONS), true);

    it('keeps extra CDF barriers and direction weights out of ordinary probe sampling', () => {
        expect(sampleScreenProbesWgsl(false)).toBe(SAMPLE_WGSL);
        expect(SAMPLE_WGSL).not.toContain('packedDirection');
        const paired = sampleScreenProbesWgsl(true);
        const weight = paired.indexOf('packedDirection.y = pack2x16float');
        expect(weight).toBeGreaterThan(0);
        expect(paired.indexOf('return; // out of bounds', weight)).toBeGreaterThan(weight);
        expect(paired.slice(paired.indexOf('var packedDirection'), weight).match(/workgroupBarrier\(\)/g)).toHaveLength(2);
    });

    it('specializes both bounces without altering ordinary light selection', () => {
        for (const generate of [generateReservoirsWgsl, generateMultibounceReservoirsWgsl]) {
            const standard = generate(layout);
            expect(standard).toBe(generate(layout, false));
            expect(standard).toContain('giDirectChooseLight(surface, HashGridCache_LightMask()');
            expect(standard).not.toContain('let dormant');
            const paired = generate(layout, true);
            expect(paired).toContain('giDirectChooseLight(surface, 3u,');
            expect(paired).toContain('reservoir.weight *= 2.0');
        }
    });

    it('only accesses the extra per-probe sums with the lamp pair enabled', () => {
        expect(populateCellsWgsl(layout)).not.toContain('g_HashGridCacheConstants.padding5');
        expect(populateCellsWgsl(layout, true)).toContain('g_HashGridCacheConstants.padding5');
    });
});
