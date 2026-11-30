/**
 * Split RC's lines in the stats box, kept free of the DOM and of the library
 * so they can be tested. They show what the technique knows without reading
 * the GPU back: its `counters` (the rays a frame at most, each cascade's
 * capacity), its `memoryBytes`, and which path traces its rays
 * (`tracePath`).
 *
 * Its passes' GPU times come from the platform's timer, which reads the
 * screen stage's passes too (NOTES, "The platform's GPU timer times the
 * screen stage since P6.6"). They change every frame, so they are smoothed
 * (`SplitRcStatsText`), as DDGI's are.
 */

import type { StatsLine } from './ddgi-stats.ts';
import { SmoothedValue } from './format-stats.ts';

/** One Split RC frame as the box needs it (the shape of `SplitRcViewerTechnique.statsSnapshot()`). */
export interface SplitRcFrameStats {
    readonly counters: Readonly<Record<string, number>>;
    readonly memoryBytes: number;
    /** `SplitRcTechnique.tracePath`: one kernel for trace and deposit, or separate passes; null before it is prepared. */
    readonly tracePath?: 'fused' | 'separate' | null;
    /**
     * GPU milliseconds of each of the solver's passes in the newest timed frame, by the pass's name
     * (`splitRcPassTimes`). Empty without GPU timestamps, and while `timingsPending`.
     */
    readonly passes?: ReadonlyMap<string, number>;
    /** The newest timings are not this technique's normal frames yet: keep the averages as they are. */
    readonly timingsPending?: boolean;
}

/** One pass's GPU time as the platform reports it (`GIStats.passes`). */
export interface TimedPass {
    readonly name: string;
    readonly gpuMs?: number;
}

/** What the platform puts before the names of Split RC's passes (`SPLIT_RC_TIMER_PREFIX`). */
const PASS_PREFIX = 'split-rc/';
/** What the solver adds for the second bounce's rays, which run the same passes again from last frame's hits. */
const HITS_PREFIX = 'hits/';

/**
 * Split RC's passes among a frame's timed passes, by name, in milliseconds.
 * The second bounce's rays run the same passes a second time (`hits/<pass>`);
 * their time is added to the pass's, so the box has one number a pass.
 */
export function splitRcPassTimes(passes: readonly TimedPass[], target = new Map<string, number>()): Map<string, number> {
    target.clear();
    for (const pass of passes) {
        if (pass.gpuMs === undefined || !(pass.gpuMs >= 0) || !pass.name.startsWith(PASS_PREFIX)) continue;
        let name = pass.name.slice(PASS_PREFIX.length);
        if (name.startsWith(HITS_PREFIX)) name = name.slice(HITS_PREFIX.length);
        target.set(name, (target.get(name) ?? 0) + pass.gpuMs);
    }
    return target;
}

/** What each path does, in a few words for the box. */
const TRACE_PATH_TEXT = {
    fused: 'one pass traces and adds each ray',
    separate: 'separate passes trace and add each ray',
} as const;

/** The technique's counter names (`SplitRcTechnique.counters`). */
const RAYS_COUNTER = 'rays a frame at most';
const CASCADE_COUNTER = /^cascade (\d+) probes at most$/;

function megabytes(bytes: number): string {
    return `${(bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0)} MB`;
}

/** The GPU time line: the passes' sum, then each pass, the longest first. */
function gpuTimeLine(frame: SplitRcFrameStats, passes: ReadonlyMap<string, number>): string {
    if (passes.size === 0) return frame.timingsPending ? '  solver (GPU)    measuring...' : '  solver (GPU)    - (no GPU timestamps)';
    const sorted = [...passes.entries()].sort((a, b) => b[1] - a[1]);
    const total = sorted.reduce((sum, [, ms]) => sum + ms, 0);
    return `  solver (GPU)    ${total.toFixed(2)} ms  ${sorted.map(([name, ms]) => `${name} ${ms.toFixed(2)}`).join(', ')}`;
}

/** Smooths the passes' times over frames, and turns a frame into the box's lines. */
export class SplitRcStatsText {
    private readonly passes = new Map<string, SmoothedValue>();
    private readonly smoothed = new Map<string, number>();
    private latest: SplitRcFrameStats | null = null;

    /** Call once per frame drawn with Split RC on screen. */
    add(frame: SplitRcFrameStats): void {
        this.latest = frame;
        if (frame.timingsPending || !frame.passes) return;
        // A pass that did not run this frame drops out.
        for (const name of this.passes.keys()) if (!frame.passes.has(name)) this.passes.delete(name);
        for (const [name, ms] of frame.passes) {
            let value = this.passes.get(name);
            if (!value) {
                value = new SmoothedValue();
                this.passes.set(name, value);
            }
            value.add(ms);
        }
    }

    /** Forget everything (a new scene or new settings, or Split RC left the screen). */
    reset(): void {
        this.latest = null;
        this.passes.clear();
    }

    lines(): StatsLine[] {
        this.smoothed.clear();
        for (const [name, value] of this.passes) this.smoothed.set(name, value.value ?? 0);
        return splitRcStatsLines(this.latest, this.smoothed);
    }
}

/** The box's lines for one Split RC frame, with `passes` as its GPU times (the frame's own if left out); none before it runs. */
export function splitRcStatsLines(frame: SplitRcFrameStats | null, passes: ReadonlyMap<string, number> = frame?.passes ?? new Map()): StatsLine[] {
    if (!frame) return [];
    const lines: StatsLine[] = [{ text: 'Split radiance cascades:', help: 'statsSplitRc' }];
    const rays = frame.counters[RAYS_COUNTER];
    if (rays !== undefined) lines.push({ text: `  rays a frame    up to ${rays.toLocaleString('en')}`, help: 'statsSplitRc' });
    const capacities: number[] = [];
    for (const [name, value] of Object.entries(frame.counters)) {
        const match = CASCADE_COUNTER.exec(name);
        if (match) capacities[Number(match[1])] = value;
    }
    if (capacities.length > 0) {
        lines.push({ text: `  probes at most  ${capacities.map((count) => count.toLocaleString('en')).join(' / ')} (cascades 0 to ${capacities.length - 1})`, help: 'statsSplitRc' });
    }
    if (frame.tracePath) lines.push({ text: `  rays            ${TRACE_PATH_TEXT[frame.tracePath]}`, help: 'statsSplitRc' });
    lines.push({ text: `  GPU memory      ${megabytes(frame.memoryBytes)}`, help: 'statsSplitRc' });
    lines.push({ text: gpuTimeLine(frame, passes), help: 'statsSplitRc' });
    return lines;
}
