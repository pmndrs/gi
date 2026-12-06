/**
 * pmndrs/gi#60: a cell's update scratch adds up the frame's samples as
 * GI-1.0's fixed-point whole numbers (the default) or as floats by
 * compare-and-swap (`cellSampleSums: 'float'`). The shader text is checked
 * here; the sums themselves are checked on the GPU (the
 * `radiance-cache-cell-sums` page).
 */

import { describe, expect, it } from 'vitest';
import type { ShadingModule } from '@pmndrs/gi-core/platform/contract/shading-module';
import { DEFAULT_RADIANCE_CACHE_SETTINGS, PREPARE_SETTINGS } from '../settings.ts';
import { sampleBounceSourceCellsWgsl } from './bounce-source.ts';
import { DEFAULT_HASH_GRID_CACHE_OPTIONS, hashGridCacheBufferLayout, hashGridCacheCapacity, MAX_CELL_SAMPLE_RADIANCE, type CellSampleSums } from './capacity.ts';
import { shadeCellsWgsl, sharedBounceWgsl } from './cell-shading-wgsl.ts';
import { cellScratchSamples } from './hash-grid-cpu.ts';
import { populateCellsWgsl, updateMultibounceCellsWgsl, updateTilesWgsl } from './hash-grid-population-wgsl.ts';
import { hashGridCacheWgsl } from './hash-grid-wgsl.ts';

const capacity = hashGridCacheCapacity(DEFAULT_HASH_GRID_CACHE_OPTIONS);

/** A world-space shading module with no resources: enough to build the bounce-source kernel's text. */
const bounceSourceModule: ShadingModule = {
    techniqueId: 'fake-field',
    entryPoints: { irradiance: 'fieldIrradiance', coverage: 'fieldCoverage', debugColor: 'fieldDebugColor' },
    code: 'fn fieldIrradiance(p: vec3f, n: vec3f, v: vec3f, uv: vec2f) -> vec3f { return vec3f(1.0); }',
    parameters: [],
    provides: { radiance: false, worldSpaceIrradiance: true },
    globalsCode: (group: number) => `// globals at group ${group}`,
    writeUniforms: () => {},
    version: 1,
};

/** Every kernel that adds, writes or takes a cell's samples, built for one form of the sums. */
function scratchKernels(sampleSums: CellSampleSums): Record<string, string> {
    const layout = hashGridCacheBufferLayout(capacity, true, sampleSums);
    return {
        PopulateCells: populateCellsWgsl(layout),
        UpdateTiles: updateTilesWgsl(layout),
        UpdateMultibounceCells: updateMultibounceCellsWgsl(layout),
        ShadeCells: shadeCellsWgsl(layout),
        SharedCellBounce: sharedBounceWgsl(layout),
        SampleBounceSourceCells: sampleBounceSourceCellsWgsl(layout, bounceSourceModule),
    };
}

describe("a cell's update scratch (pmndrs/gi#60)", () => {
    it("is GI-1.0's fixed-point sums by default, and read at prepare", () => {
        expect(DEFAULT_HASH_GRID_CACHE_OPTIONS.cellSampleSums).toBe('fixed-point');
        expect(DEFAULT_RADIANCE_CACHE_SETTINGS.cellSampleSums).toBe('fixed-point');
        expect(hashGridCacheBufferLayout(capacity, true).updateScratch.sampleSums).toBe('fixed-point');
        expect(PREPARE_SETTINGS).toContain('cellSampleSums');
        expect(() => hashGridCacheBufferLayout(capacity, true, 'half' as CellSampleSums)).toThrow(RangeError);
    });

    it('takes the same memory either way: four words a cell, rgb sums and a count', () => {
        for (const multibounce of [true, false]) {
            const fixed = hashGridCacheBufferLayout(capacity, multibounce, 'fixed-point');
            const float = hashGridCacheBufferLayout(capacity, multibounce, 'float');
            expect(float.words.bytes).toBe(fixed.words.bytes);
            expect(float.cellValues.bytes).toBe(fixed.cellValues.bytes);
            expect(float.updateScratch.bytes).toBe(fixed.updateScratch.bytes);
            expect(float.updateScratch.updateCellValueBuffer).toBe(fixed.updateScratch.updateCellValueBuffer);
        }
    });

    it('declares one add, one write and one take, for the form the layout says', () => {
        for (const sampleSums of ['fixed-point', 'float'] as const) {
            const code = hashGridCacheWgsl(1, hashGridCacheBufferLayout(capacity, true, sampleSums));
            for (const name of ['HashGridCache_AddCellSample', 'HashGridCache_StoreCellSample', 'HashGridCache_TakeCellSamples']) {
                expect(code.match(new RegExp(`\\bfn ${name}\\(`, 'g'))?.length, `${sampleSums}: ${name}`).toBe(1);
            }
            const quantizes = /\bfn HashGridCache_QuantizeRadiance\(/.test(code);
            const swaps = code.includes('atomicCompareExchangeWeak(&g_HashGridCache_TileWords[word], held, bitcast<u32>(bitcast<f32>(held) + value))');
            expect(quantizes, sampleSums).toBe(sampleSums === 'fixed-point');
            expect(swaps, sampleSums).toBe(sampleSums === 'float');
        }
    });

    it('keeps the float sums finite and free of NaN: a channel adds only a positive number, at most 1e30', () => {
        const code = hashGridCacheWgsl(1, hashGridCacheBufferLayout(capacity, true, 'float'));
        expect(code).toContain(`const HASHGRIDCACHE_MAX_SAMPLE_RADIANCE: f32 = ${String(MAX_CELL_SAMPLE_RADIANCE)};`);
        expect(code).toContain('select(vec3f(0.0), min(radiance, vec3f(HASHGRIDCACHE_MAX_SAMPLE_RADIANCE)), radiance > vec3f(0.0))');
        // The count stays a whole number added with atomicAdd: it holds E9's mark, and never retries.
        expect(code).toContain('atomicAdd(&g_HashGridCache_TileWords[scratch + 3u], 1u);');
        // Never the float's bits added as an integer, which does not add the floats.
        expect(code).not.toMatch(/atomicAdd\([^)]*bitcast<u32>/);
    });

    it('is reached only through those functions in every kernel that adds, writes or takes samples', () => {
        for (const sampleSums of ['fixed-point', 'float'] as const) {
            for (const [kernel, code] of Object.entries(scratchKernels(sampleSums))) {
                // The kernel's own code: everything after the shared module's last scratch function.
                const shared = code.indexOf('fn HashGridCache_TakeCellSamples(');
                expect(shared, `${sampleSums} ${kernel}`).toBeGreaterThan(-1);
                const own = code.slice(code.indexOf('\n}\n', shared));
                // No pass touches the sum words itself.
                expect(own, `${sampleSums} ${kernel}`).not.toMatch(/atomic(Add|Store)\(&g_HashGridCache_TileWords\[scratch( \+ [012]u)?\]/);
                expect(own, `${sampleSums} ${kernel}`).not.toContain('HashGridCache_QuantizeRadiance(');
                expect(own, `${sampleSums} ${kernel}`).toMatch(/HashGridCache_(AddCellSample|StoreCellSample|TakeCellSamples)\(/);
            }
        }
    });

    it("reads back as UpdateTiles takes it, without E9's mark in the count", () => {
        expect(cellScratchSamples([1500, 250, 0, 3], 'fixed-point')).toEqual([1.5, 0.25, 0, 3]);
        const bits = new Uint32Array(new Float32Array([1.5, 0.25, 1e-4]).buffer);
        const [red, green, blue, count] = cellScratchSamples([bits[0], bits[1], bits[2], 0x80000003], 'float');
        expect([red, green, count]).toEqual([1.5, 0.25, 3]);
        expect(blue).toBeCloseTo(1e-4, 10);
    });
});
