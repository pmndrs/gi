import { describe, expect, it } from 'vitest';
import { DEFAULT_HASH_GRID_CACHE_OPTIONS, hashGridCacheBufferLayout, hashGridCacheCapacity } from './capacity.ts';

describe('finest-level scratch', () => {
    it('removes exactly two unused 21-cell regions per default tile', () => {
        const cap = hashGridCacheCapacity(DEFAULT_HASH_GRID_CACHE_OPTIONS);
        const layout = hashGridCacheBufferLayout(cap, true);
        const uncompressed = layout.updateScratch.updateCellValueBuffer * 4 + cap.numCells * 48;
        expect(uncompressed - layout.totalBytes).toBe(168 * 2 ** 20);
        expect(layout.cellValues.bytes).toBe(340 * 2 ** 20);
    });

    it('keeps four words for every deposit even on odd-sized tiles and small grids', () => {
        for (let edge = 1; edge <= 15; edge++) {
            const cap = hashGridCacheCapacity({ hashGridCacheTileCellRatio: edge, hashGridCacheNumBuckets: 2, hashGridCacheNumTilesPerBucket: 1 });
            for (const multibounce of [false, true]) {
                const layout = hashGridCacheBufferLayout(cap, multibounce);
                const scratch = layout.updateScratch;
                const count = 8 * edge * edge;
                const arrays = multibounce ? 2 : 1;
                const first = scratch.updateCellValueBuffer;
                expect(scratch.updateCellValueIndirectBuffer).toBe(multibounce ? first + 4 * count : null);
                expect(layout.words.bytes).toBe(4 * first + arrays * 16 * count);
                expect(layout.cellValues.bytes).toBe(arrays * 8 * cap.numCells);
            }
        }
    });
});
