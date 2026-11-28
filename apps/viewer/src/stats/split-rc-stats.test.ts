import { describe, expect, it } from 'vitest';
import { splitRcStatsLines } from './split-rc-stats.ts';

describe('Split RC stats lines', () => {
    it('shows nothing before Split RC runs', () => {
        expect(splitRcStatsLines(null)).toEqual([]);
    });

    it('shows the rays, each cascade in order and the memory', () => {
        const lines = splitRcStatsLines({
            counters: {
                'rays a frame at most': 921600,
                'cascade 1 probes at most': 13654,
                'cascade 0 probes at most': 32768,
                'cascade 2 probes at most': 4552,
                'cascade 3 probes at most': 1518,
                'screen width': 1280,
                'screen height': 720,
            },
            memoryBytes: 239_000_000,
        }).map((line) => line.text);
        expect(lines[0]).toBe('Split radiance cascades:');
        expect(lines).toContain('  rays a frame    up to 921,600');
        expect(lines).toContain('  probes at most  32,768 / 13,654 / 4,552 / 1,518 (cascades 0 to 3)');
        expect(lines).toContain('  GPU memory      239 MB');
    });
});
