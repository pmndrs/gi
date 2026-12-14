/**
 * What resting probes (DV-02, issue #16, `probeResting`) save in GI GPU time
 * on a still scene: the timing #212 left owed for a quiet machine.
 *
 * Per variant (resting off, resting on), on a fresh platform with the scene
 * loaded as the viewer loads it (`startViewerScene`):
 *
 * 1. the technique's warm-up, as the viewer runs it;
 * 2. STILL_SECONDS of still frames at a fixed batch of UNITS probes, DDGI's
 *    clock at 1/60 s a frame, paced with a gap so the GPU stays cool. Resting
 *    starts only once the field has been still for RESTING_STILL_SECONDS,
 *    so this runs past it with time for the probes to settle into rest;
 * 3. TIMED_FRAMES more still frames, GPU-bound, timed: the sum of every
 *    GPU pass the platform timed in the frame (DDGI's and the platform's
 *    own), and DDGI's census counters "probes listed" and "probes resting".
 *
 * A fixed batch, not a millisecond budget: with `budget.gpuMs` the platform
 * calibrates first, and nothing rests while it does (`TechniqueFrame.calibrating`).
 *
 * VITE_DDGI_SCENES (default sponza), VITE_DDGI_RESTING_ORDER (default
 * off,on; give on,off to swap, or off,on,on,off to interleave: a variant run
 * again is reported as `<variant>_2`), VITE_DDGI_UNITS (default 512).
 * For hand use under the bench lock; `manual` in test.json.
 */

import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { RESTING_STILL_SECONDS } from '../../../../packages/ddgi/src/settings.ts';
import { assert } from '../../client.ts';
import { startViewerScene, warmUp, yieldToCallbacks, type ViewerScene } from '../ddgi-shared/viewer-scene.ts';
import { runThreePage } from '../three-shared/harness.ts';

const env = import.meta.env as Record<string, unknown>;
const SCENES = String(env.VITE_DDGI_SCENES ?? 'sponza').split(',');
const ORDER = String(env.VITE_DDGI_RESTING_ORDER ?? 'off,on').split(',') as Array<'off' | 'on'>;
const UNITS = Number(env.VITE_DDGI_UNITS ?? 512);
const FRAMES_PER_SECOND = 60;
/**
 * Still time before timing: the resting still time, then 40 s for the probes to come to rest (10 s
 * before the settle test of issue #16: probes now rest only once their light has settled, which on
 * two-room's bounce-lit room takes 30-60 s after the warm-up). VITE_DDGI_RESTING_STILL_SECONDS overrides it.
 */
const STILL_SECONDS = env.VITE_DDGI_RESTING_STILL_SECONDS ? Number(env.VITE_DDGI_RESTING_STILL_SECONDS) : RESTING_STILL_SECONDS + 40;
const TIMED_FRAMES = 600;
/** Frames queued at once, so the GPU never waits for the CPU (as ddgi-batch-cost runs its budget section). */
const FRAMES_IN_FLIGHT = 2;

function median(values: readonly number[]): number {
    if (values.length === 0) return NaN;
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function percentile(values: readonly number[], share: number): number {
    if (values.length === 0) return NaN;
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(share * sorted.length) - 1))];
}

function round(value: number, digits = 4): number {
    return Number.isFinite(value) ? Number(value.toFixed(digits)) : value;
}

/**
 * The still phase's frames wait this long after each other, so the GPU idles most of the time and
 * the laptop GPU isn't already hot when the timed frames start (the clock rule, DECISIONS 2026-11-05).
 * DDGI's clock still advances 1/60 s a frame, so resting sees the same still time.
 */
const STILL_PHASE_GAP_MS = 10;

/**
 * Runs `count` still frames at the batch, keeping FRAMES_IN_FLIGHT queued; `after` sees each frame once
 * it is encoded. `gapMs` > 0 waits for each frame and then that long (the untimed still phase).
 */
async function stillFrames(scene: ViewerScene, count: number, after?: () => void, gapMs = 0): Promise<void> {
    const pending: Promise<void>[] = [];
    for (let index = 0; index < count; index++) {
        scene.frame({ units: UNITS });
        after?.();
        if (gapMs > 0) {
            await scene.device.queue.onSubmittedWorkDone();
            await new Promise((resolve) => setTimeout(resolve, gapMs));
            continue;
        }
        pending.push(scene.device.queue.onSubmittedWorkDone());
        if (pending.length >= FRAMES_IN_FLIGHT) await pending.shift();
        await yieldToCallbacks();
    }
    await Promise.all(pending);
}

await runThreePage(async ({ device, data, log }) => {
    const manifests = loadAllManifests();
    const results: Record<string, unknown> = {};
    data.units = UNITS;
    data.still_seconds = STILL_SECONDS;
    data.timed_frames = TIMED_FRAMES;
    data.order = ORDER.join(',');
    data.scenes = results;

    for (const id of SCENES) {
        const manifest = manifests.find((candidate) => candidate.id === id);
        assert(manifest, `no manifest '${id}'`);
        const byVariant: Record<string, unknown> = {};
        results[id] = byVariant;
        for (const variant of ORDER) {
            const scene = await startViewerScene(device, manifest, { gpuTiming: true, label: `resting cost ${id} ${variant}`, settings: { probeResting: variant === 'on' } });
            const warm = await warmUp(scene);
            await stillFrames(scene, STILL_SECONDS * FRAMES_PER_SECOND, undefined, STILL_PHASE_GAP_MS);

            // Every pass's GPU ms, summed per platform frame, as the timings arrive (a few frames late).
            const gpuMsByFrame = new Map<number, number>();
            const listed: number[] = [];
            const resting: number[] = [];
            const firstFrame = scene.platform.stats.frame + 1;
            const collect = (): void => {
                const sums = new Map<number, number>();
                for (const pass of scene.platform.stats.passes) {
                    if (pass.gpuMs === undefined || !(pass.gpuMs >= 0)) continue;
                    sums.set(pass.frame, (sums.get(pass.frame) ?? 0) + pass.gpuMs);
                }
                for (const [platformFrame, ms] of sums) gpuMsByFrame.set(platformFrame, ms);
                const counters = scene.ddgi.counters;
                if (counters['probes listed'] !== undefined) listed.push(counters['probes listed']);
                if (counters['probes resting'] !== undefined) resting.push(counters['probes resting']);
            };
            await stillFrames(scene, TIMED_FRAMES, collect);
            // A few frames with no updates let the last timings in; they are not counted.
            const lastTimed = firstFrame + TIMED_FRAMES - 1;
            for (let extra = 0; extra < 6; extra++) {
                await device.queue.onSubmittedWorkDone();
                await yieldToCallbacks();
                scene.frame({ paused: true });
                collect();
            }
            const samples = [...gpuMsByFrame].filter(([platformFrame]) => platformFrame >= firstFrame && platformFrame <= lastTimed).map(([, ms]) => ms);
            assert(samples.length >= TIMED_FRAMES / 2, `${id} ${variant}: only ${samples.length} of ${TIMED_FRAMES} frames had timings`);
            assert(samples.every((ms) => Number.isFinite(ms)), `${id} ${variant}: a non-finite GPU time`);
            const result = {
                probes: scene.probeCount,
                warm_up_passes: warm.passes,
                timed_frames: samples.length,
                gi_gpu_ms_median: round(median(samples)),
                gi_gpu_ms_p05: round(percentile(samples, 0.05)),
                gi_gpu_ms_p95: round(percentile(samples, 0.95)),
                gi_gpu_ms_mean: round(samples.reduce((sum, ms) => sum + ms, 0) / samples.length),
                probes_listed_median: median(listed),
                probes_resting_median: median(resting),
            };
            // A variant run again (an interleaved order) keeps both results.
            const key = variant in byVariant ? `${variant}_2` : variant;
            byVariant[key] = result;
            log(`${id} resting ${key}: GI GPU ms median ${result.gi_gpu_ms_median} (p05 ${result.gi_gpu_ms_p05}, p95 ${result.gi_gpu_ms_p95}) over ${samples.length} frames; probes listed ${result.probes_listed_median}, resting ${result.probes_resting_median} of ${scene.probeCount}`);
            scene.dispose();
            await device.queue.onSubmittedWorkDone();
        }
        // The page is a measurement; its one check is that resting did something when on and nothing when off.
        const on = byVariant.on as { probes_resting_median: number } | undefined;
        const off = byVariant.off as { probes_resting_median: number } | undefined;
        if (on) assert(on.probes_resting_median > 0, `${id}: resting on, but no probe rested`);
        if (off) assert(off.probes_resting_median === 0, `${id}: resting off, but ${off.probes_resting_median} probes rested`);
    }
});
