import { describe, expect, it } from 'vitest';
import { parseTraceLevers, singleUseStatic, traceLeverNames } from './trace-levers-env.ts';

describe('VITE_GI_TRACE_LEVERS', () => {
    it('is every lever off when unset or empty', () => {
        expect(parseTraceLevers(undefined)).toEqual({});
        expect(parseTraceLevers('')).toEqual({});
        expect(traceLeverNames(parseTraceLevers(undefined))).toEqual([]);
    });

    it('turns on the named levers', () => {
        expect(parseTraceLevers('quantized-nodes')).toEqual({ quantizedNodes: true });
        expect(parseTraceLevers(' ray-masks , quantized-nodes ')).toEqual({ quantizedNodes: true, rayMasks: true });
        expect(traceLeverNames({ rayMasks: true })).toEqual(['ray-masks']);
    });

    it('refuses a name it does not know', () => {
        expect(() => parseTraceLevers('quantised')).toThrow(/unknown lever "quantised"/);
    });

    it('marks single-use meshes static only with merged-statics (#53)', () => {
        expect(parseTraceLevers('merged-statics')).toEqual({ mergedStatics: true });
        // Meshes 0 and 2 have one instance each; mesh 1 has two.
        expect(singleUseStatic([0, 1, 1, 2], parseTraceLevers('merged-statics'))).toEqual([true, false, false, true]);
        expect(singleUseStatic([0, 1, 1, 2], parseTraceLevers(''))).toEqual([false, false, false, false]);
    });
});
