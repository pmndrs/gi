/**
 * `VITE_RC_CELL_SAMPLE_SUMS=float` runs the radiance-cache pages that use it
 * (radiance-cache-world-cache, -cell-shading, -ddgi-bounce) with the world
 * cache's float sums (`cellSampleSums: 'float'`, pmndrs/gi#60); unset or
 * `fixed-point`, with the default. Any other value throws, so a typo never
 * runs the default by accident.
 */

import type { CellSampleSums } from '../../../../packages/cache/src/world-cache/capacity.ts';

function pageCellSampleSums(): CellSampleSums {
    const value = (import.meta.env as Record<string, unknown>).VITE_RC_CELL_SAMPLE_SUMS;
    if (value === undefined || value === '' || value === 'fixed-point') return 'fixed-point';
    if (value === 'float') return 'float';
    throw new Error(`VITE_RC_CELL_SAMPLE_SUMS is 'fixed-point' or 'float', got ${String(value)}`);
}

/** The form of the world cache's sums the page runs. */
export const PAGE_CELL_SAMPLE_SUMS: CellSampleSums = pageCellSampleSums();
