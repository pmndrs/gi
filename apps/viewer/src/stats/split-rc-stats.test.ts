import { describe, expect, it } from 'vitest';
import { splitRcPassTimes, splitRcStatsLines, SplitRcStatsText } from './split-rc-stats.ts';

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
        expect(lines.some((line) => line.startsWith('  rays  '))).toBe(false);
    });

    it('says which path traces the rays', () => {
        const line = (tracePath: 'fused' | 'separate') => splitRcStatsLines({ counters: {}, memoryBytes: 0, tracePath }).find((entry) => entry.text.startsWith('  rays  '))?.text;
        expect(line('fused')).toBe('  rays            one pass traces and adds each ray');
        expect(line('separate')).toBe('  rays            separate passes trace and add each ray');
    });

    it("takes Split RC's passes from a frame's timings and adds the second bounce's run of a pass to the first", () => {
        const times = splitRcPassTimes([
            { name: 'split-rc/trace-deposit', gpuMs: 2 },
            { name: 'split-rc/hits/trace-deposit', gpuMs: 1.5 },
            { name: 'split-rc/merge', gpuMs: 0.25 },
            { name: 'platform/top-level refit', gpuMs: 9 },
            { name: 'split-rc/shading' },
            { name: 'split-rc/probes', gpuMs: Number.NaN },
        ]);
        expect([...times]).toEqual([
            ['trace-deposit', 3.5],
            ['merge', 0.25],
        ]);
    });

    it('shows the GPU time as a sum and each pass, the longest first', () => {
        const passes = new Map([
            ['merge', 0.25],
            ['trace-deposit', 3.5],
        ]);
        const line = splitRcStatsLines({ counters: {}, memoryBytes: 0, passes }).find((entry) => entry.text.startsWith('  solver (GPU)'))?.text;
        expect(line).toBe('  solver (GPU)    3.75 ms  trace-deposit 3.50, merge 0.25');
    });

    it('says why there is no GPU time: still measuring, or no timestamps', () => {
        const line = (timingsPending: boolean) => splitRcStatsLines({ counters: {}, memoryBytes: 0, passes: new Map(), timingsPending }).at(-1)?.text;
        expect(line(true)).toBe('  solver (GPU)    measuring...');
        expect(line(false)).toBe('  solver (GPU)    - (no GPU timestamps)');
    });

    it('averages the passes over frames, keeps the average through a frame with no timings, and drops a pass that stops', () => {
        const text = new SplitRcStatsText();
        const frame = (passes: [string, number][], timingsPending = false) => ({ counters: {}, memoryBytes: 0, passes: new Map(passes), timingsPending });
        const gpuLine = () => text.lines().find((entry) => entry.text.startsWith('  solver (GPU)'))?.text;
        expect(text.lines()).toEqual([]);
        text.add(frame([['merge', 1], ['shading', 2]]));
        expect(gpuLine()).toBe('  solver (GPU)    3.00 ms  shading 2.00, merge 1.00');
        // The average moves towards a new value, it does not jump to it.
        text.add(frame([['merge', 3], ['shading', 2]]));
        const merge = Number(/merge (\d+\.\d+)/.exec(gpuLine() ?? '')?.[1]);
        expect(merge).toBeGreaterThan(1);
        expect(merge).toBeLessThan(3);
        const before = gpuLine();
        text.add(frame([], true));
        expect(gpuLine()).toBe(before);
        text.add(frame([['shading', 2]]));
        expect(gpuLine()).toBe('  solver (GPU)    2.00 ms  shading 2.00');
        text.reset();
        expect(text.lines()).toEqual([]);
    });
});
