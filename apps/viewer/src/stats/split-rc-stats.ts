/**
 * Split RC's lines in the stats box, kept free of the DOM and of the library
 * so they can be tested. They show what the technique knows without reading
 * the GPU back: its `counters` (the rays a frame at most, each cascade's
 * capacity), its `memoryBytes`, and which path traces its rays
 * (`tracePath`).
 *
 * Its passes' GPU times are not here: Split RC runs in the screen stage, in
 * an encoder of its own after the platform has resolved its timestamps, so
 * the platform's timer never reads them, and three's timer doesn't see that
 * encoder (NOTES, "The platform's GPU timer doesn't time the screen stage").
 */

import type { StatsLine } from './ddgi-stats.ts';

/** One Split RC frame as the box needs it (the shape of `SplitRcViewerTechnique.statsSnapshot()`). */
export interface SplitRcFrameStats {
    readonly counters: Readonly<Record<string, number>>;
    readonly memoryBytes: number;
    /** `SplitRcTechnique.tracePath`: one kernel for trace and deposit, or separate passes; null before it is prepared. */
    readonly tracePath?: 'fused' | 'separate' | null;
}

/** What each path does, in a few words for the box. */
const TRACE_PATH_TEXT = {
    fused: 'one pass traces and adds each ray',
    separate: 'separate passes (the GPU allows too few buffers for one)',
} as const;

/** The technique's counter names (`SplitRcTechnique.counters`). */
const RAYS_COUNTER = 'rays a frame at most';
const CASCADE_COUNTER = /^cascade (\d+) probes at most$/;

function megabytes(bytes: number): string {
    return `${(bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0)} MB`;
}

/** The box's lines for one Split RC frame; none before it runs. */
export function splitRcStatsLines(frame: SplitRcFrameStats | null): StatsLine[] {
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
    lines.push({ text: '  GPU time        not measured (runs after the GPU timer is read)', help: 'statsSplitRc' });
    return lines;
}
