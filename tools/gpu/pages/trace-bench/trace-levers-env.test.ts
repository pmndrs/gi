import { describe, expect, it } from 'vitest';
import { parseTraceLevers, traceLeverNames } from './trace-levers-env.ts';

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
});
