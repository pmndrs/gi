/**
 * DV-02 (issue #16), resting probes: while nothing changes, DDGI stops
 * updating probes that have settled, and re-checks each one every
 * RESTING_RECHECK_SECONDS so a change nobody reported is still found
 * (settings.ts, resting.ts; the scheduler's fill and the blend).
 *
 * On two-room at 64 probes a frame (the round robin sweeps in 20 frames),
 * after the technique's warm-up; DDGI's clock advances 1/60 s a frame:
 *
 * 1. **A still scene rests.** Over STILL_FRAMES still frames the probes the
 *    update list really holds (the census's "probes listed") fall from the
 *    batch to at most MAX_RESTING_LISTED_SHARE of it, and at least
 *    MIN_RESTING_SHARE of the probes rest; yet every probe was listed in the
 *    last FIRST_UPDATE_FRAMES (its re-check).
 * 2. **A reported change wakes every probe.** The lamp is dimmed by half:
 *    from a few frames after it (the census arrives late) until
 *    WAKE_WATCH_FRAMES, no probe rests and the list is full again. Then,
 *    still once more, the scene comes back to rest (at most
 *    MAX_REST_AGAIN_LISTED_SHARE of the batch listed after REST_AGAIN_FRAMES).
 * 3. **A change nobody reported is still found.** The blue crate in the dark
 *    room starts to glow, with the technique's scene changes hidden from it
 *    (the page wraps its `encode`), as on a host that reports nothing. Its
 *    nearest probes (grid points within a spacing of the crate) that rest
 *    at the change (none listed in the RESTING_EVIDENCE_FRAMES before it) are
 *    watched: each of them whose light the glow changed by more than CHANGED
 *    by the end of the watch must be updated within FIRST_UPDATE_FRAMES of
 *    the change (a re-check, then the feedback rule's requests), and then
 *    be awake: at least AWAKE_UPDATES more updates in the AWAKE_FRAMES after
 *    its first. Their stored light at the end of the watch is compared with
 *    a run where the change was reported (which wakes every probe at once):
 *    the mean of their relative differences must be under MAX_UNREPORTED_LAG.
 * 4. **The setting off is the old behaviour.** With `probeResting: false`, the
 *    last JUDGED_FRAMES still frames list the whole batch and rest no probe,
 *    and the hidden crate glow's changed probes end within MAX_OFF_LAG of
 *    the reported run's with the setting off as well.
 *
 * `pnpm test:gpu --filter ddgi-resting --gpu nvidia` (or intel).
 */

import { assert, runGpuTest } from '../../client.ts';
import type { SceneChanges } from '../../../../packages/core/src/platform/contract/scene-copy.ts';
import type { TechniqueFrame } from '../../../../packages/core/src/platform/contract/technique.ts';
import { RESTING_RECHECK_SECONDS, RESTING_STILL_SECONDS } from '../../../../packages/ddgi/src/settings.ts';
import { createDdgiScene, readProbeData, releaseDeviceOnPageHide, runFrames, type DdgiScene } from '../ddgi-shared/harness.ts';
import { probeCoordinates, readHistory } from '../ddgi-shared/response.ts';

const SCENE = 'two-room';
const UNITS = 64;
const FRAMES_PER_SECOND = 60;
/**
 * Check 1: still frames after the warm-up (the still time, then SETTLE_SECONDS more), and how they
 * are judged (the last JUDGED_FRAMES of them). SETTLE_SECONDS is 40, not #212's 10, since the
 * settle test (RESTING_SETTLED_SHARE, issue #16) keeps probes whose bounce light is still
 * building awake: two-room's dark room settles 30-60 s after the warm-up.
 */
const SETTLE_SECONDS = 40;
const STILL_FRAMES = (RESTING_STILL_SECONDS + SETTLE_SECONDS) * FRAMES_PER_SECOND;
const JUDGED_FRAMES = 120;
/** The first frames after the warm-up list (nearly) the whole batch: nothing rests yet. */
const EARLY_FRAMES = 60;
const MIN_EARLY_LISTED_SHARE = 0.9;
const MAX_RESTING_LISTED_SHARE = 0.35;
/**
 * Check 2's bar for resting again after the lamp change: halving the lamp moves the dark room's
 * bounce light for about a minute, and its probes stay awake until it settles (Intel UHD: 23 of
 * 64 listed a frame 60 s after the change; ddgi-resting-picture: 34 at 33 s, 18 at 60 s).
 */
const MAX_REST_AGAIN_LISTED_SHARE = 0.5;
const MIN_RESTING_SHARE = 0.7;
/** Check 2: the census is a few frames late, so the wake is judged from this frame after the change on. */
const CENSUS_LAG_FRAMES = 6;
const WAKE_WATCH_FRAMES = 120;
/** ...and the scene rests again after this many more still frames (the still time, then SETTLE_SECONDS more). */
const REST_AGAIN_FRAMES = (RESTING_STILL_SECONDS + SETTLE_SECONDS) * FRAMES_PER_SECOND;
/** Check 3: the crate (as ddgi-feedback; scenes/src/procedural/two-rooms.ts). */
const CHANGE_MATERIAL = 'crate-blue';
const CRATE_CENTRE: readonly [number, number, number] = [6.4, 0.4, 2.6];
const CRATE_HALF_EXTENT = 0.55;
const GLOW: readonly [number, number, number] = [3, 3, 3];
/** A probe's light changed when its stored mean moved by more than this by the end of the watch. */
const CHANGED = 0.05;
/** A re-check is due within RESTING_RECHECK_SECONDS; the round robin reaches it within one more sweep (20 frames), with a margin. */
const FIRST_UPDATE_FRAMES = RESTING_RECHECK_SECONDS * FRAMES_PER_SECOND + 40;
const AWAKE_FRAMES = 60;
const AWAKE_UPDATES = 3;
const WATCH_FRAMES = FIRST_UPDATE_FRAMES + 180;
/** A nearest probe the list left out for this many frames before the change rests at it (three sweeps). */
const RESTING_EVIDENCE_FRAMES = 60;
const MAX_UNREPORTED_LAG = 0.1;
/** Check 4: with `probeResting` off, the unreported change's lag against the reported run (0.33% before resting existed). */
const MAX_OFF_LAG = 0.02;

const NO_CHANGES: SceneChanges = { regions: [], global: [], receivers: [], lights: [], lightsOverflowed: false };

/** The technique's own warm-up (16 passes), run back to back as volume.start does. */
async function warmUp(scene: DdgiScene): Promise<void> {
    let steps = 0;
    while (scene.ddgi.warmingUp) {
        await runFrames(scene.platform.device, scene.platform, 1, 0);
        steps++;
        assert(steps < 10_000, 'the warm-up did not end');
    }
}

/** Runs `frames` frames, reading the census counters after each. */
async function countersOver(scene: DdgiScene, frames: number): Promise<{ listed: number[]; resting: number[] }> {
    const listed: number[] = [];
    const resting: number[] = [];
    for (let frame = 0; frame < frames; frame++) {
        await runFrames(scene.platform.device, scene.platform, 1, UNITS);
        listed.push(scene.ddgi.counters['probes listed'] ?? Number.NaN);
        resting.push(scene.ddgi.counters['probes resting'] ?? Number.NaN);
    }
    return { listed, resting };
}

const mean = (values: readonly number[]): number => values.reduce((sum, value) => sum + value, 0) / values.length;

/** Hides the scene's changes from the technique while `hidden.on` (a host that reports nothing). */
function hideChanges(scene: DdgiScene): { on: boolean } {
    const hidden = { on: false };
    const technique = scene.ddgi;
    const encode = technique.encode.bind(technique);
    technique.encode = (encoder: GPUCommandEncoder, frame: TechniqueFrame) => encode(encoder, hidden.on ? { ...frame, changes: NO_CHANGES } : frame);
    return hidden;
}

/** Checks 1 and 2 on one scene. */
async function stillAndReported(device: GPUDevice, log: (line: string) => void, failures: string[]) {
    // Resting is off by default (the decision of 2026-12-06): these checks turn it on.
    const scene = await createDdgiScene(device, SCENE, { warmUpPasses: 16, probeResting: true }, { gpuTiming: true });
    await warmUp(scene);
    const probeCount = scene.ddgi.field?.grid.probeCount ?? 0;
    const still = await countersOver(scene, STILL_FRAMES);
    const early = mean(still.listed.slice(CENSUS_LAG_FRAMES, EARLY_FRAMES));
    const late = mean(still.listed.slice(-JUDGED_FRAMES));
    const lateResting = mean(still.resting.slice(-JUDGED_FRAMES));
    log(`still: probes listed ${early.toFixed(1)} a frame at first, ${late.toFixed(1)} at the end (batch ${UNITS}); resting at the end ${lateResting.toFixed(0)} of ${probeCount}`);
    if (!(early >= MIN_EARLY_LISTED_SHARE * UNITS)) failures.push(`still: only ${early.toFixed(1)} probes listed a frame just after the warm-up (bar ${MIN_EARLY_LISTED_SHARE * UNITS})`);
    if (!(late <= MAX_RESTING_LISTED_SHARE * UNITS)) failures.push(`still: ${late.toFixed(1)} probes listed a frame at the end (bar ${MAX_RESTING_LISTED_SHARE * UNITS}): the update count did not fall`);
    if (!(lateResting >= MIN_RESTING_SHARE * probeCount)) failures.push(`still: ${lateResting.toFixed(0)} of ${probeCount} probes resting at the end (bar ${MIN_RESTING_SHARE * 100}%)`);
    // ...and every probe, resting or not, was still listed within the re-check time plus a sweep.
    const field = scene.ddgi.field;
    assert(field, 'no field');
    const history = await readHistory(device, field);
    const stamp = scene.platform.stats.frame & 0xffffff;
    const unchecked = history.filter((record) => ((stamp - record.scheduledFrame) & 0xffffff) > FIRST_UPDATE_FRAMES).length;
    log(`still: ${unchecked} probes not listed in the last ${FIRST_UPDATE_FRAMES} frames`);
    if (unchecked > 0) failures.push(`still: ${unchecked} probes not listed in the last ${FIRST_UPDATE_FRAMES} frames: resting probes are not re-checked`);

    // Check 2: a reported change (the lamp dimmed by half) wakes every probe.
    const lamp = scene.manifest.lights[0];
    scene.platform.scene.updateLight(scene.lights[0], { intensity: lamp.intensity * 0.5 });
    const woken = await countersOver(scene, WAKE_WATCH_FRAMES);
    const wakeResting = Math.max(...woken.resting.slice(CENSUS_LAG_FRAMES));
    const wakeListed = Math.min(...woken.listed.slice(CENSUS_LAG_FRAMES));
    log(`reported change: from frame ${CENSUS_LAG_FRAMES} to ${WAKE_WATCH_FRAMES} after it, at most ${wakeResting} probes resting and at least ${wakeListed} listed a frame`);
    if (wakeResting !== 0) failures.push(`reported change: ${wakeResting} probes still rested after the lamp changed`);
    if (wakeListed !== UNITS) failures.push(`reported change: only ${wakeListed} probes listed in a frame after the lamp changed (batch ${UNITS})`);
    const again = await countersOver(scene, REST_AGAIN_FRAMES);
    const againListed = mean(again.listed.slice(-JUDGED_FRAMES));
    log(`after the change, still again: probes listed ${againListed.toFixed(1)} a frame at the end`);
    if (!(againListed <= MAX_REST_AGAIN_LISTED_SHARE * UNITS)) failures.push(`still after the change: ${againListed.toFixed(1)} probes listed a frame (bar ${MAX_REST_AGAIN_LISTED_SHARE * UNITS}): the scene did not come back to rest`);
    scene.platform.dispose();
    return { probeCount, early, late, lateResting, unchecked, wakeResting, wakeListed, againListed, listed: still.listed.filter((_, frame) => frame % 30 === 0) };
}

/** Check 3, one run: the crate glows at the change, reported or hidden. */
async function crateRun(device: GPUDevice, reported: boolean, probeResting = true) {
    const scene = await createDdgiScene(device, SCENE, { warmUpPasses: 16, probeResting }, { gpuTiming: true });
    const hidden = hideChanges(scene);
    const field = scene.ddgi.field;
    assert(field, 'no field');
    await warmUp(scene);
    const still = await countersOver(scene, STILL_FRAMES);
    // The still scene's last frames: the fewest probes listed in one, and the most resting.
    const stillListed = Math.min(...still.listed.slice(-JUDGED_FRAMES));
    const stillResting = Math.max(...still.resting.slice(-JUDGED_FRAMES));
    const material = scene.materials[scene.data.materials.findIndex((entry) => entry.name === CHANGE_MATERIAL)];
    assert(material, `${SCENE} has no material ${CHANGE_MATERIAL}`);
    const grid = field.grid;
    const probeData = await readProbeData(device, field);
    const nearest: number[] = [];
    for (let probe = 0; probe < grid.probeCount; probe++) {
        const position = probeCoordinates(probe, grid.counts).map((value, axis) => grid.origin[axis] + value * grid.spacing[axis]);
        const outside = position.map((value, axis) => Math.max(0, Math.abs(value - CRATE_CENTRE[axis]) - CRATE_HALF_EXTENT));
        if (Math.hypot(...outside) <= Math.min(...grid.spacing) && probeData[probe].state === 0) nearest.push(probe);
    }
    // Which of them rest at the change: those the list left out for the last RESTING_EVIDENCE_FRAMES
    // frames (the round robin, sweeping in 20 frames, would have listed an awake one three times).
    const updatedBefore = new Set<number>();
    for (let frame = 0; frame < RESTING_EVIDENCE_FRAMES; frame++) {
        await runFrames(device, scene.platform, 1, UNITS);
        const history = await readHistory(device, field);
        const stamp = scene.platform.stats.frame & 0xffffff;
        for (const probe of nearest) if (history[probe].scheduledFrame === stamp) updatedBefore.add(probe);
    }
    const restingNearest = new Set(nearest.filter((probe) => !updatedBefore.has(probe)));
    const restingAtChange = scene.ddgi.counters['probes resting'] ?? 0;
    const before = await readHistory(device, field);
    const startFrame = scene.platform.stats.frame;
    hidden.on = !reported;
    scene.platform.scene.updateMaterial(material, { emissive: [...GLOW] });
    const updatesOf = new Map<number, number[]>(nearest.map((probe) => [probe, []]));
    for (let frame = 1; frame <= WATCH_FRAMES; frame++) {
        await runFrames(device, scene.platform, 1, UNITS);
        const history = await readHistory(device, field);
        const stamp = (startFrame + frame) & 0xffffff;
        for (const probe of nearest) if (history[probe].scheduledFrame === stamp) updatesOf.get(probe)?.push(frame);
    }
    const after = await readHistory(device, field);
    scene.platform.dispose();
    const changeOf = (probe: number) => Math.max(...[0, 1, 2].map((channel) => Math.abs(after[probe].mean[channel] - before[probe].mean[channel]) / Math.max(before[probe].mean[channel], 1e-6)));
    return { nearest, restingNearest, updatesOf, changeOf, means: new Map(nearest.map((probe) => [probe, after[probe].mean])), restingAtChange, stillListed, stillResting };
}

async function unreported(device: GPUDevice, log: (line: string) => void, failures: string[]) {
    const hiddenRun = await crateRun(device, false);
    const reportedRun = await crateRun(device, true);
    // The probes whose light the glow really changed: as the run that was told of it saw them (the
    // same scene and frames, so the same probes; a hidden run that never woke must not shrink the set),
    // of those resting in the hidden run at the change (an awake one is found by the round robin).
    const changed = reportedRun.nearest.filter((probe) => reportedRun.changeOf(probe) > CHANGED && hiddenRun.restingNearest.has(probe));
    const late: string[] = [];
    const sleepy: string[] = [];
    const firstUpdates: number[] = [];
    for (const probe of changed) {
        const updates = hiddenRun.updatesOf.get(probe) ?? [];
        const first = updates[0];
        if (first === undefined || first > FIRST_UPDATE_FRAMES) {
            late.push(`${probe} (${first ?? 'never'})`);
            continue;
        }
        firstUpdates.push(first);
        const awake = updates.filter((frame) => frame > first && frame <= first + AWAKE_FRAMES).length;
        if (awake < AWAKE_UPDATES) sleepy.push(`${probe} (${awake})`);
    }
    // The stored light at the end of the watch against the run where the change was reported.
    type CrateRun = Awaited<ReturnType<typeof crateRun>>;
    const lagFrom = (run: CrateRun, probes: readonly number[], reference: CrateRun = reportedRun): number => {
        const lags = probes.map((probe) => {
            const hidden = run.means.get(probe) ?? [0, 0, 0];
            const reported = reference.means.get(probe) ?? [0, 0, 0];
            return Math.max(...[0, 1, 2].map((channel) => Math.abs(hidden[channel] - reported[channel]) / Math.max(reported[channel], 1e-6)));
        });
        return lags.length > 0 ? mean(lags) : 0;
    };
    const meanLag = lagFrom(hiddenRun, changed);
    firstUpdates.sort((a, b) => a - b);
    log(
        `unreported change: ${hiddenRun.nearest.length} nearest probes, ${hiddenRun.restingNearest.size} of them resting at the change (${hiddenRun.restingAtChange} probes in all); ${changed.length} resting ones changed by more than ${CHANGED * 100}%; ` +
            `first update after the change at frames ${firstUpdates[0] ?? '-'} to ${firstUpdates.at(-1) ?? '-'} (median ${firstUpdates[Math.floor(firstUpdates.length / 2)] ?? '-'}); ` +
            `their light against the reported run's at frame ${WATCH_FRAMES}: ${(meanLag * 100).toFixed(2)}% apart on average`,
    );
    if (changed.length === 0) failures.push('unreported change: no resting nearest probe changed; the check measured nothing');
    if (!(hiddenRun.restingAtChange > 0)) failures.push('unreported change: nothing rested at the change; the check measured nothing');
    if (late.length > 0) failures.push(`unreported change: ${late.length} changed probes not updated within ${FIRST_UPDATE_FRAMES} frames: ${late.join(', ')}`);
    if (sleepy.length > 0) failures.push(`unreported change: ${sleepy.length} changed probes not awake after their first update (fewer than ${AWAKE_UPDATES} updates in ${AWAKE_FRAMES} frames): ${sleepy.join(', ')}`);
    if (!(meanLag <= MAX_UNREPORTED_LAG)) failures.push(`unreported change: the changed probes' light is ${(meanLag * 100).toFixed(2)}% from the reported run's (bar ${MAX_UNREPORTED_LAG * 100}%)`);

    // Check 4: with the setting off, DDGI behaves as before resting: the whole batch listed every
    // frame of a still scene, nothing resting, and the same unreported change taken in about as fast
    // as a reported one with the setting off too (0.33% apart on the RTX 3060 before resting existed).
    const offRun = await crateRun(device, false, false);
    const reportedOffRun = await crateRun(device, true, false);
    const offChanged = reportedOffRun.nearest.filter((probe) => reportedOffRun.changeOf(probe) > CHANGED);
    const offLag = lagFrom(offRun, offChanged, reportedOffRun);
    log(
        `probeResting off: still, at least ${offRun.stillListed} probes listed a frame (batch ${UNITS}) and at most ${offRun.stillResting} resting; ` +
            `the unreported change's ${offChanged.length} changed probes ${(offLag * 100).toFixed(2)}% from the reported run's at frame ${WATCH_FRAMES}`,
    );
    if (offRun.stillListed !== UNITS) failures.push(`probeResting off: only ${offRun.stillListed} probes listed in a still frame (batch ${UNITS})`);
    if (offRun.stillResting !== 0) failures.push(`probeResting off: ${offRun.stillResting} probes rested`);
    if (!(offLag <= MAX_OFF_LAG)) failures.push(`probeResting off: the unreported change's light is ${(offLag * 100).toFixed(2)}% from the reported run's (bar ${MAX_OFF_LAG * 100}%)`);
    const off = { stillListed: offRun.stillListed, stillResting: offRun.stillResting, changed: offChanged.length, meanLag: offLag };
    return { nearest: hiddenRun.nearest.length, restingNearest: hiddenRun.restingNearest.size, changed: changed.length, restingAtChange: hiddenRun.restingAtChange, firstUpdates, late, sleepy, meanLag, off };
}

await runGpuTest(
    async ({ device, log: logLine }) => {
        releaseDeviceOnPageHide(device);
        const log = (line: string): void => {
            logLine(line);
            console.log(line);
        };
        const failures: string[] = [];
        const results: Record<string, unknown> = { scene: SCENE, units: UNITS };
        results.stillAndReported = await stillAndReported(device, log, failures);
        results.unreported = await unreported(device, log, failures);
        assert(failures.length === 0, failures.join('; '));
        return results;
    },
    { optionalFeatures: ['texture-formats-tier1', 'subgroups', 'timestamp-query'] },
);
