/**
 * Issue #15: the `04-moving-objects` example's GI cost while things move.
 * Its stats line once read 34.6 ms of GI GPU time (2.0 ms on the next run,
 * M5 Pro, PROGRESS 2026-11-10), and nothing had timed that example since.
 *
 * The page rebuilds the example from its own pieces: the closed-door scene
 * through the examples' `loadScene` (camera bookmark 1, exposure -1), the
 * door put in a group at its hinge, a 0.5 m blue box added at the origin,
 * a `DDGIVolume` over the manifest's probe box started with
 * `volume.start(renderer, scene)` (its warm-up and budget calibration at the
 * default 2 ms), and then the example's animation: the door open 4 s, swung
 * shut in 1 s, shut 4 s, swung open in 1 s; the box sliding back and forth
 * in front of the doorway. GI updates inside `renderer.render`, as there.
 *
 * Differences from the example, each for the measurement:
 * - Time is the frame count at 60 Hz (frame / 60 s), not the wall clock, so
 *   every frame moves things as far as a 60 Hz display would, whatever the
 *   GPU's pace.
 * - One frame in flight: each frame waits for the GPU and lets the
 *   timestamp read-backs land before the next. The platform keeps only its
 *   newest timed frame (NOTES), so with two in flight about half the frames'
 *   timings would be lost, and a single spike with them. Every frame's GI
 *   passes are recorded here.
 * - 1280 x 720, not the window's size (GI's own passes don't depend on it).
 *
 * Sections:
 * 1. **start**: `volume.start`, wall ms (information).
 * 2. **moving**: MOVING_CYCLES door cycles (600 frames each, one by default). Per frame, GI's
 *    GPU ms two ways: every timed platform pass (what the example's stats
 *    line shows) and the `ddgi/` passes only (the update Budget v2 counts).
 *    Checked: the update's median within Budget v2's margin (2 ms + 10%,
 *    as `ddgi-key-probes-cost` judges its sun day), and at least
 *    MIN_TIMED_SHARE of the frames timed. Reported: medians, p95 and the
 *    largest by door phase, the frames over twice the budget, and the
 *    WORST_FRAMES slowest frames with their passes and the counters that
 *    changed in them (a tree rebuild, marks, recompiles).
 * 3. **still**: STILL_FRAMES frames with nothing moving, after
 *    STILL_SETTLE_FRAMES frames for the last move's marks to run out: the
 *    same numbers, for comparison.
 *
 * Resting probes (issue #16, `probeResting`): the page always sets the setting itself after `start`
 * and reports the value the technique ended up with (`data.resting.on`), because the library's
 * default changed (off until 2026-12-15, on since) and a run that left it alone said "off" while
 * resting was on. `VITE_MOVING_RESTING=0` runs with resting off, `=1` (or unset, the shipped
 * default) with it on. For the field-light comparison: `VITE_MOVING_STILL_SECONDS` makes the
 * still section that long (default STILL_FRAMES' 3 s; resting needs 20 s of stillness first);
 * `VITE_MOVING_SHIFT_FRAMES` runs that many still frames before the door starts (a second run
 * with other ray noise, for the noise between two runs). With any of them, `data.field_light`
 * holds every probe's stored light (the mean of its mean's r, g and b) at the end of the moving
 * section and at FIELD_LIGHT_STILL_SECONDS into the still one, for comparing runs.
 *
 * `VITE_MOVING_CYCLES=2` runs two door cycles. One is the default: the
 * RTX 3060 Laptop throttles within about 15 s of load after a warm start, and
 * a run of two cycles (19 s with the start) was INVALID that way.
 *
 * Manual, under the bench lock (a timing page; the clock rule decides
 * whether the run is VALID):
 *   node tools/reference/bench-lock.ts run --cool-below 60 --what "04 moving objects" -- node tools/gpu/run.ts --gpu nvidia --filter ddgi-moving-objects-cost --json <file>
 * and turn the JSON into rows with tools/gpu/flatten-to-csv.ts
 * (`--page ddgi-moving-objects-cost --prefix issue15/moving_objects`).
 */

import * as THREE from 'three/webgpu';
import { DDGIVolume } from '@pmndrs/gi/three';
import { loadScene } from '../../../../examples/shared/scene.ts';
import { median, percentile } from '../../../../apps/viewer/src/bench/measurement.ts';
import { assert } from '../../client.ts';
import { yieldToCallbacks } from '../ddgi-shared/viewer-scene.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';
import type { DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { readHistory } from '../ddgi-shared/response.ts';

const env = import.meta.env as Record<string, string | undefined>;

const WIDTH = 1280;
const HEIGHT = 720;
/** The example's budget: `volume.start`'s default. */
const BUDGET_MS = 2;
/** Budget v2's margin (docs/internal/design/ddgi.md, "Defined measurements": at most gpuMs + 10%). */
const BUDGET_MARGIN = 0.1;
/** The example's animation at 60 Hz. */
const FRAMES_PER_SECOND = 60;
/** One door cycle: open 4 s, shut in 1 s, shut 4 s, open in 1 s (the example's `doorOpening`). */
const DOOR_CYCLE_SECONDS = 10;
const MOVING_CYCLES = env.VITE_MOVING_CYCLES ? Number(env.VITE_MOVING_CYCLES) : 1;
const MOVING_FRAMES = Math.round(MOVING_CYCLES * DOOR_CYCLE_SECONDS * FRAMES_PER_SECOND);
const STILL_SETTLE_FRAMES = 60;
/** The resting setting the page asks for (the file comment): on unless `VITE_MOVING_RESTING=0`. */
const RESTING_ASKED = env.VITE_MOVING_RESTING;
const RESTING_ON = RESTING_ASKED !== '0';
const STILL_SECONDS_ASKED = env.VITE_MOVING_STILL_SECONDS ? Number(env.VITE_MOVING_STILL_SECONDS) : null;
const SHIFT_FRAMES = env.VITE_MOVING_SHIFT_FRAMES ? Number(env.VITE_MOVING_SHIFT_FRAMES) : 0;
const RECORD_FIELD_LIGHT = RESTING_ASKED === '1' || STILL_SECONDS_ASKED !== null || SHIFT_FRAMES > 0;
/** When the still section's field light is recorded: #212's 7.7 s and 33 s after the last move. */
const FIELD_LIGHT_STILL_SECONDS = [7.7, 33] as const;
const STILL_FRAMES = STILL_SECONDS_ASKED !== null ? Math.round(STILL_SECONDS_ASKED * 60) : 180;
/** Frames with no timing at the end of a section, so the last frames' read-backs land. */
const TAIL_FRAMES = 4;
/** Below this share of frames timed, the section's numbers can't be trusted to hold a spike. */
const MIN_TIMED_SHARE = 0.9;
/** Frames whose GI (every pass) costs more than this are listed: twice the budget, a reporting line, not a target. */
const SPIKE_REPORT_MS = 2 * BUDGET_MS;
const WORST_FRAMES = 5;
/** Counters that change in a worst frame are listed up to this many. */
const MAX_COUNTER_CHANGES = 24;

/** How far the door is open, 0 (shut) to 1 (open): the example's `doorOpening`. */
function doorOpening(seconds: number): number {
    const time = seconds % DOOR_CYCLE_SECONDS;
    const swing = (share: number) => share * share * (3 - 2 * share);
    if (time < 4) return 1;
    if (time < 5) return 1 - swing(time - 4);
    if (time < 9) return 0;
    return swing(time - 9);
}

type DoorPhase = 'open' | 'closing' | 'shut' | 'opening';

function doorPhase(seconds: number): DoorPhase {
    const time = seconds % DOOR_CYCLE_SECONDS;
    if (time < 4) return 'open';
    if (time < 5) return 'closing';
    if (time < 9) return 'shut';
    return 'opening';
}

/** One rendered frame: what was moving, and (once its timestamps land) its GI passes. */
interface FrameRecord {
    /** Index within its section, 0-based. */
    readonly index: number;
    readonly seconds: number;
    readonly phase: DoorPhase | 'still';
    readonly platformFrame: number;
    /** The platform's CPU ms in `encode` for this frame. */
    readonly encodeCpuMs: number;
    /** Every counter, `<technique>/<name>`, after this frame. */
    readonly counters: Readonly<Record<string, number>>;
    passes: Map<string, number> | null;
}

const round = (value: number, digits = 4) => Number(value.toFixed(digits));

/** Every pass's GPU ms in a frame (passes of one name added up). */
function totalMs(passes: ReadonlyMap<string, number>): number {
    let total = 0;
    for (const ms of passes.values()) total += ms;
    return total;
}

/** The `ddgi/` passes: the update Budget v2 counts. */
function updateMs(passes: ReadonlyMap<string, number>): number {
    let total = 0;
    for (const [name, ms] of passes) if (name.startsWith('ddgi/')) total += ms;
    return total;
}

function flatCounters(counters: Readonly<Record<string, Readonly<Record<string, number>>>>): Record<string, number> {
    const flat: Record<string, number> = {};
    for (const [technique, values] of Object.entries(counters)) for (const [name, value] of Object.entries(values)) flat[`${technique}/${name}`] = value;
    return flat;
}

/** Median, p95 and largest of a list of ms, or nulls when it is empty. */
function spread(values: readonly number[]): { frames: number; median: number | null; p95: number | null; max: number | null } {
    if (values.length === 0) return { frames: 0, median: null, p95: null, max: null };
    return { frames: values.length, median: round(median(values)), p95: round(percentile(values, 0.95)), max: round(Math.max(...values)) };
}

await runThreePage(
    async ({ device, renderer, data, log: logLine }) => {
        const log = (line: string): void => {
            logLine(line);
            console.log(line);
        };
        assert(device.features.has('timestamp-query'), 'timing needs the timestamp-query feature');
        data.userAgent = navigator.userAgent;
        data.browserVersion = await fullBrowserVersion();
        renderer.shadowMap.enabled = true;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;

        // The example, as 04-moving-objects/main.ts builds it.
        const { scene, camera, probes } = loadScene('closed-door', renderer, { cameraBookmark: 1, exposureEv: -1 });
        camera.aspect = WIDTH / HEIGHT;
        camera.updateProjectionMatrix();
        const door = scene.getObjectByName('door-panel');
        assert(door, 'the closed-door scene has no door-panel');
        const hinge = new THREE.Group();
        hinge.position.set(4.08, 0, 1.546);
        scene.add(hinge);
        hinge.attach(door);
        const box = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.5, 0.5), new THREE.MeshStandardMaterial({ color: 0x4f86c6 }));
        box.castShadow = true;
        box.receiveShadow = true;
        scene.add(box);
        const pose = (seconds: number): void => {
            hinge.rotation.y = (-Math.PI / 2) * doorOpening(seconds);
            box.position.set(2.6, 0.25, 2 + 1.1 * Math.sin(seconds * 0.7));
        };

        // 1. Start, as the example does.
        const volume = DDGIVolume.fromSettings(probes);
        scene.add(volume);
        const startedAt = performance.now();
        await volume.start(renderer, scene);
        const startMs = performance.now() - startedAt;
        const platform = volume.platform;
        assert(platform, 'volume.start made no platform');
        const technique = platform.outputTechnique as DDGITechnique | undefined;
        // Set both ways, never left to the default, and read back what took effect.
        assert(technique?.settings, 'no DDGI technique to set resting on');
        technique.settings.probeResting = RESTING_ON;
        const restingEffective = technique.settings.probeResting;
        assert(restingEffective === RESTING_ON, `probeResting is ${restingEffective} after setting it to ${RESTING_ON}`);
        /** Every probe's stored light now (the mean of its mean's r, g and b), 5 digits. */
        const fieldLight = async (): Promise<number[]> => {
            const field = technique?.field;
            assert(field, 'no DDGI field');
            const history = await readHistory(device, field);
            return history.map((record) => Number(((record.mean[0] + record.mean[1] + record.mean[2]) / 3).toPrecision(5)));
        };
        const fieldLightSamples: Record<string, number[]> = {};
        data.resting = { on: restingEffective, asked: RESTING_ASKED ?? 'unset (on)', shift_frames: SHIFT_FRAMES, still_frames: STILL_FRAMES };
        const probeCount = (platform.outputTechnique as { field?: { grid: { probeCount: number } } } | undefined)?.field?.grid.probeCount ?? 0;
        data.start = { ms: round(startMs, 1), probes: probeCount };
        log(`started in ${round(startMs, 1)} ms (warm-up and calibration at ${BUDGET_MS} ms), ${probeCount} probes`);

        /** Runs `count` frames, one in flight, and records each with its GI passes once they land. */
        const runFrames = async (count: number, phaseAt: (index: number) => { seconds: number; phase: FrameRecord['phase'] }, move: boolean): Promise<FrameRecord[]> => {
            const records: FrameRecord[] = [];
            const byPlatformFrame = new Map<number, FrameRecord>();
            const collect = (): void => {
                const sums = new Map<number, Map<string, number>>();
                for (const pass of platform.stats.passes) {
                    if (pass.gpuMs === undefined || !(pass.gpuMs >= 0)) continue;
                    let passes = sums.get(pass.frame);
                    if (!passes) sums.set(pass.frame, (passes = new Map()));
                    passes.set(pass.name, (passes.get(pass.name) ?? 0) + pass.gpuMs);
                }
                for (const [frame, passes] of sums) {
                    const record = byPlatformFrame.get(frame);
                    if (record) record.passes = passes;
                }
            };
            for (let index = 0; index < count + TAIL_FRAMES; index++) {
                const tail = index >= count;
                const { seconds, phase } = phaseAt(Math.min(index, count - 1));
                if (move && !tail) pose(seconds);
                renderer.render(scene, camera);
                if (!tail) {
                    const stats = platform.stats;
                    const record: FrameRecord = { index, seconds, phase, platformFrame: stats.frame, encodeCpuMs: stats.encodeCpuMs, counters: flatCounters(stats.counters), passes: null };
                    records.push(record);
                    byPlatformFrame.set(stats.frame, record);
                }
                await device.queue.onSubmittedWorkDone();
                await yieldToCallbacks();
                collect();
            }
            return records;
        };

        /** A section's numbers: GI's GPU ms (every pass and the update), by door phase too. */
        const summarize = (records: readonly FrameRecord[]) => {
            const timed = records.filter((record) => record.passes !== null);
            const totals = timed.map((record) => totalMs(record.passes!));
            const updates = timed.map((record) => updateMs(record.passes!));
            const byPhase: Record<string, unknown> = {};
            for (const phase of ['open', 'closing', 'shut', 'opening', 'still'] as const) {
                const inPhase = timed.filter((record) => record.phase === phase);
                if (inPhase.length === 0) continue;
                byPhase[phase] = { all_passes_ms: spread(inPhase.map((record) => totalMs(record.passes!))), update_ms: spread(inPhase.map((record) => updateMs(record.passes!))) };
            }
            const passNames = [...new Set(timed.flatMap((record) => [...record.passes!.keys()]))].sort();
            const passMedians = Object.fromEntries(passNames.map((name) => [name, round(median(timed.map((record) => record.passes!.get(name) ?? 0)))]));
            return {
                frames: records.length,
                frames_timed: timed.length,
                timed_share: round(timed.length / Math.max(1, records.length)),
                all_passes_ms: spread(totals),
                update_ms: spread(updates),
                encode_cpu_ms: spread(records.map((record) => record.encodeCpuMs)),
                frames_over_spike_line: totals.filter((ms) => ms > SPIKE_REPORT_MS).length,
                by_phase: byPhase,
                pass_medians_ms: passMedians,
            };
        };

        /** The slowest frames (every pass), with their passes and the counters that changed from the frame before. */
        const worstFrames = (records: readonly FrameRecord[]) => {
            const timed = records.filter((record) => record.passes !== null);
            return [...timed]
                .sort((a, b) => totalMs(b.passes!) - totalMs(a.passes!))
                .slice(0, WORST_FRAMES)
                .map((record) => {
                    const before = records[record.index - 1]?.counters ?? {};
                    const changed = Object.entries(record.counters)
                        .filter(([name, value]) => before[name] !== value)
                        .slice(0, MAX_COUNTER_CHANGES);
                    return {
                        frame: record.index,
                        seconds: round(record.seconds, 3),
                        phase: record.phase,
                        all_passes_ms: round(totalMs(record.passes!)),
                        update_ms: round(updateMs(record.passes!)),
                        encode_cpu_ms: round(record.encodeCpuMs),
                        passes: Object.fromEntries([...record.passes!].sort((a, b) => b[1] - a[1]).map(([name, ms]) => [name, round(ms)])),
                        counters_changed: Object.fromEntries(changed.map(([name, value]) => [name, value])),
                    };
                });
        };

        // A second run with other ray noise: the same frames, later (DDGI's ray directions turn with the frame).
        if (SHIFT_FRAMES > 0) await runFrames(SHIFT_FRAMES, () => ({ seconds: 0, phase: 'still' }), false);

        // 2. Moving: the example's loop from its first frame (the door swings open from shut at once,
        // and the box jumps from the origin to its path, as in the example).
        const recompilesBefore = platform.stats.recompiles;
        const moving = await runFrames(MOVING_FRAMES, (index) => ({ seconds: index / FRAMES_PER_SECOND, phase: doorPhase(index / FRAMES_PER_SECOND) }), true);
        const movingRecompiles = platform.stats.recompiles - recompilesBefore;
        const movingSummary = summarize(moving);
        const movingWorst = worstFrames(moving);
        const firstFrames = moving.slice(0, 10).map((record) => (record.passes ? round(totalMs(record.passes)) : null));
        const movingEndCounters = moving.at(-1)?.counters ?? {};
        data.resting = { ...(data.resting as object), moving_end_listed: movingEndCounters['ddgi/probes listed'], moving_end_resting: movingEndCounters['ddgi/probes resting'] };
        data.moving = { cycles: MOVING_CYCLES, ...movingSummary, recompiles: movingRecompiles, first_frames_all_passes_ms: firstFrames, worst: movingWorst };
        log(
            `moving, ${moving.length} frames (${movingSummary.frames_timed} timed): every GI pass median ${movingSummary.all_passes_ms.median} ms, p95 ${movingSummary.all_passes_ms.p95}, largest ${movingSummary.all_passes_ms.max}; ` +
                `update (ddgi/) median ${movingSummary.update_ms.median} ms, p95 ${movingSummary.update_ms.p95}, largest ${movingSummary.update_ms.max}; ` +
                `${movingSummary.frames_over_spike_line} frames over ${SPIKE_REPORT_MS} ms; recompiles ${movingRecompiles}; first frames ${firstFrames.join(', ')}`,
        );
        for (const frame of movingWorst) {
            log(
                `  frame ${frame.frame} (${frame.seconds} s, door ${frame.phase}): ${frame.all_passes_ms} ms (update ${frame.update_ms}); passes ${Object.entries(frame.passes).map(([name, ms]) => `${name} ${ms}`).join(', ')}; ` +
                    `counters changed ${Object.entries(frame.counters_changed).map(([name, value]) => `${name}=${value}`).join(', ')}`,
            );
        }

        // 3. Still: nothing moves; the last move's marks run out first.
        const lastSeconds = (MOVING_FRAMES - 1) / FRAMES_PER_SECOND;
        if (RECORD_FIELD_LIGHT) fieldLightSamples.moving_end = await fieldLight();
        await runFrames(STILL_SETTLE_FRAMES, () => ({ seconds: lastSeconds, phase: 'still' }), false);
        const still: FrameRecord[] = [];
        let stillDone = 0;
        // In parts, so the field light can be read at FIELD_LIGHT_STILL_SECONDS after the last move.
        for (const seconds of RECORD_FIELD_LIGHT ? FIELD_LIGHT_STILL_SECONDS : []) {
            const until = Math.min(STILL_FRAMES, Math.round(seconds * FRAMES_PER_SECOND) - STILL_SETTLE_FRAMES);
            if (until <= stillDone) continue;
            still.push(...(await runFrames(until - stillDone, () => ({ seconds: lastSeconds, phase: 'still' }), false)));
            stillDone = until;
            fieldLightSamples[`still_${seconds}s`] = await fieldLight();
        }
        if (stillDone < STILL_FRAMES) still.push(...(await runFrames(STILL_FRAMES - stillDone, () => ({ seconds: lastSeconds, phase: 'still' }), false)));
        if (RECORD_FIELD_LIGHT) data.field_light = fieldLightSamples;
        const stillEndCounters = still.at(-1)?.counters ?? {};
        data.resting = { ...(data.resting as object), still_end_listed: stillEndCounters['ddgi/probes listed'], still_end_resting: stillEndCounters['ddgi/probes resting'] };
        log(
            `resting ${restingEffective ? 'on' : 'off'} (asked ${RESTING_ASKED ?? 'unset'}): probes resting at the end of moving ${movingEndCounters['ddgi/probes resting'] ?? 'n/a'}, ` +
                `at the end of still ${stillEndCounters['ddgi/probes resting'] ?? 'n/a'}`,
        );
        const stillSummary = summarize(still);
        data.still = stillSummary;
        log(
            `still, ${still.length} frames (${stillSummary.frames_timed} timed): every GI pass median ${stillSummary.all_passes_ms.median} ms, p95 ${stillSummary.all_passes_ms.p95}, largest ${stillSummary.all_passes_ms.max}; ` +
                `update median ${stillSummary.update_ms.median} ms`,
        );

        // Checks: the update within Budget v2's margin while things move, and enough frames timed to see a spike.
        const bar = BUDGET_MS * (1 + BUDGET_MARGIN);
        const failures: string[] = [];
        const movingMedian = movingSummary.update_ms.median;
        data.checks = { update_median_bar_ms: bar, update_median_within_bar: movingMedian !== null && movingMedian <= bar, min_timed_share: MIN_TIMED_SHARE };
        if (!(movingMedian !== null && movingMedian <= bar)) failures.push(`moving: the update's median is ${movingMedian} ms, over Budget v2's margin (${bar} ms)`);
        if (!(movingSummary.timed_share >= MIN_TIMED_SHARE)) failures.push(`moving: only ${movingSummary.frames_timed} of ${movingSummary.frames} frames were timed (need ${MIN_TIMED_SHARE * 100}%)`);
        volume.dispose();
        assert(failures.length === 0, failures.join('; '));
    },
    { width: WIDTH, height: HEIGHT },
    { antialias: true },
);
