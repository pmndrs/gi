import { describe, expect, it } from 'vitest';
import { RadianceCacheTechnique } from './radiance-cache-technique.ts';

describe('SSGI allocation accounting', () => {
    it('counts the resident SSGI allocation exactly once even if sampling is paused', () => {
        const technique = new RadianceCacheTechnique({ ssgi: true });
        expect(technique.memoryBytes).toBe(0);
        const prepared = { bytes: 7, compaction: { memoryBytes: 11 }, compactArgs: { memoryBytes: 13 }, history: { memoryBytes: 17 } };
        const screenSpaceGI = { memoryBytes: 8 * 8 * 1920 * 1080 + 400 };
        Object.assign(technique, { prepared, screenSpaceGI });
        expect(technique.memoryBytes).toBe(48 + screenSpaceGI.memoryBytes);
        technique.settings.ssgi = false;
        expect(technique.memoryBytes).toBe(48 + screenSpaceGI.memoryBytes);
        Object.assign(technique, { screenSpaceGI: null });
        expect(technique.memoryBytes).toBe(48);
    });
});
