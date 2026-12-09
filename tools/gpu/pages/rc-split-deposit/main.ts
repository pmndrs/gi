/**
 * SRC.4 step 1.4: ray splitting and history of Split RC on the GPU, sections
 * 5 and 5.2 of the paper
 * (`packages/radiance-cascades/src/deposits.ts`).
 *
 * A fixture stands in for the transport: it writes a result for every ray
 * from a rule the page sets (every ray the same, split by direction, or
 * mixed per ray). The page reads the rays and the results back and works out
 * on the CPU what each ray should add to which direction of which probe.
 * After the frame it reads back every direction's sums and every probe's
 * count of rays seen, and checks:
 *
 * - a living probe's sums are last frame's (as the GPU held them) aged by
 *   the CPU's rule, plus the frame's rays. Ray counts are whole numbers and
 *   must be exact for a new probe (a count that has shrunk is a fraction,
 *   and is compared to the tolerance); radiance sums are floats added in
 *   whatever order the threads ran, and must match to a tolerance;
 * - a new probe's sums start from nothing, whatever its slot held;
 * - a slot without a probe is untouched.
 *
 * A ray whose direction lies within a thousandth of a bin's edge could land
 * in either bin (the GPU's `atan2` may be a rounding step off). The bins it
 * could reach are left out of that frame's comparison and counted.
 *
 * Scenes:
 * 1. A room on four levels of detail with mixed results, seven frames with
 *    two camera moves, one ray a pixel and one per 3 x 3 pixels: hits in
 *    every cascade, misses, hits exactly at interval ends, very bright and
 *    very dim rays, results that are not finite numbers (dropped), new
 *    probes in slots other probes left, directions held and directions
 *    shrinking.
 * 2. **The step's check.** Four cases with a known answer, in two levels of
 *    detail and for every cascade, against the paper's rule stated directly
 *    (not through the CPU twin): a sky miss, a near occluder, a hit exactly
 *    at each interval's end and one float past it, a far hit, and rays split
 *    by direction between a near and a far surface. Then a floor that blends
 *    two levels: every ray lands in both, in each level's own cascade.
 * 3. 65,536 rays into one probe at once: every ray must be counted, though
 *    thousands of threads add to the same sums.
 * 4. Pools too small: probes missing in the middle of a ray's cascades, and
 *    pixels without a first-cascade probe.
 * 5. One set of deposits through three screen sizes.
 * 6. The default settings, on a device with the larger buffer they need.
 * 7. Passes with more threads than one row of workgroups: every thread gets
 *    its own number. The deposit passes only need rows beyond 4 million
 *    threads, so this scene asks for rows of 7 workgroups.
 * 8. The response to scene changes (`changeKeptRays`, SRC.5g): the room's
 *    history built over eight frames, then a frame with two boxes (one that
 *    some directions of some probes cross and others miss, one around a
 *    first-cascade probe), a frame with a change that has no bounds, and a
 *    still frame. Every stored sum must be the CPU's rule: aged, then
 *    shortened to the kept rays where the direction's span crosses a change
 *    (`spanCrossesChanges()` and `shortenBin()` in `history.ts`). The same
 *    frames with the response off must leave the history as ageing alone
 *    does. A direction within a rounding step of a cone's or an interval's
 *    edge (a float-rounding tie, not where the rays start, which the test
 *    takes in) could go either way on the GPU, and is left out and counted.
 *
 * Correctness only, nothing timed.
 * `pnpm test:gpu --filter rc-split-deposit`
 */

import { cascadeOfDistance, intervalEnds, keyOf, levelsOf, parentCell, probePosition, surfaceCell } from '../../../../packages/radiance-cascades/src/cells.ts';
import { binSumsBytes, SplitRcDeposits } from '../../../../packages/radiance-cascades/src/deposits.ts';
import { binDirection, binOf, type Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';
import { LINEAR_WORKGROUP_SIZE, linearDispatch, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../../../../packages/radiance-cascades/src/dispatch.ts';
import {
    ageBin,
    ageRaysSeen,
    cascadeInterval,
    coneHalfAngle,
    NO_SPLIT_RC_CHANGES,
    probeOriginSpread,
    shortenBin,
    spanCrossesChanges,
    type DirectionSpan,
    type SplitRcChanges,
    type SplitRcHistorySettings,
} from '../../../../packages/radiance-cascades/src/history.ts';
import { splitRcLayout } from '../../../../packages/radiance-cascades/src/layout.ts';
import { SplitRcProbes } from '../../../../packages/radiance-cascades/src/probes.ts';
import { SplitRcRays } from '../../../../packages/radiance-cascades/src/rays.ts';
import { resolveSplitRcSettings, type SplitRcSettings } from '../../../../packages/radiance-cascades/src/settings.ts';
import { LANE_BYTES, RESULT_BYTES, RESULT_FLOAT } from '../../../../packages/radiance-cascades/src/transport.ts';
import { BIN_SUMS_BYTES, BIN_SUMS_FLOAT, MAX_RAY_RADIANCE } from '../../../../packages/radiance-cascades/src/wgsl/deposits.ts';
import { NO_RAY, RAY_BYTES, RAY_FLOAT } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { assert, drainDevice, runGpuTest, watchDevice } from '../../client.ts';
import { BIN_MARGIN, candidateBins } from '../rc-split-shared/bins.ts';
import { pageSettingsSummary, withPageSettings } from '../rc-split-shared/page-settings.ts';
import { FixtureTransport, type FixtureRule, type Result } from '../rc-split-shared/fixture.ts';
import { asFloats, floorCells, pixelProbes, readState, roomSurfaces, seenFrom, slotsByKey, TestScreen, type Pixel, type StoreState } from '../rc-split-shared/probes.ts';
import { readLanes } from '../rc-split-shared/lanes.ts';
import { Mismatches, readBuffer, seededRandom } from '../rc-split-shared/util.ts';

// ---------------------------------------------------------------------------
// A solver up to the deposits, and a frame of it read back
// ---------------------------------------------------------------------------

interface Rig {
    device: GPUDevice;
    store: SplitRcProbes;
    rays: SplitRcRays;
    deposits: SplitRcDeposits;
    fixture: FixtureTransport;
}

async function createRig(device: GPUDevice, settings: Partial<SplitRcSettings>, rayStride = 1, history: Partial<SplitRcHistorySettings> = {}): Promise<Rig> {
    const store = await SplitRcProbes.create(device, withPageSettings(settings));
    const rays = await SplitRcRays.create(device, store, { rayStride });
    const deposits = await SplitRcDeposits.create(device, store, rays, history);
    const fixture = await FixtureTransport.create(device, store.settings);
    return { device, store, rays, deposits, fixture };
}

function disposeRig(rig: Rig): void {
    rig.fixture.dispose();
    rig.deposits.dispose();
    rig.rays.dispose();
    rig.store.dispose();
}

interface FrameState {
    probes: StoreState;
    /** `SplitRcRay` of every lane, as floats. */
    rays: Float32Array;
    /** The source pixel of every lane, or `NO_RAY`. */
    sources: Uint32Array;
    /** The transport's result for every lane. */
    results: Float32Array;
    /** The first direction read back. The default-size scene reads only the last cascade's. */
    firstBin: number;
    /** The sums of the directions read back, after the frame's deposits: as floats and as their bits. */
    binSums: Float32Array;
    binSumBits: Uint32Array;
    /** Every probe slot's rays seen after the frame. */
    raysSeen: Float32Array;
}

const sumFloats = BIN_SUMS_BYTES / 4;
const rayFloats = RAY_BYTES / 4;
const resultFloats = RESULT_BYTES / 4;

/**
 * A frame: rebuilds the probes for a screen, generates and "traces" its
 * rays, ages the history and deposits the rays, then reads everything back.
 * Directions are read from cascade `fromCascade` on.
 */
async function runFrame(rig: Rig, screen: TestScreen, pixels: readonly Pixel[], camera: Vec3, rule: FixtureRule, fromCascade = 0, changes: SplitRcChanges = NO_SPLIT_RC_CHANGES): Promise<FrameState> {
    const { device, store, rays, deposits, fixture } = rig;
    screen.write(pixels);
    fixture.set(rule);
    const encoder = device.createCommandEncoder();
    store.rebuild(encoder, screen.screen, camera, undefined, undefined, changes);
    rays.generate(encoder, screen.screen);
    deposits.startFrame(encoder);
    fixture.beginFrame();
    deposits.trace(encoder, fixture);
    deposits.deposit(encoder, screen.screen);
    device.queue.submit([encoder.finish()]);

    const rayBuffers = rays.buffers;
    assert(rayBuffers && rayBuffers.rays && rays.grid, 'the frame should have made ray and lane buffers');
    assert(fixture.lastJobCount === rays.grid.lanes, `the transport was handed ${fixture.lastJobCount} rays for ${rays.grid.lanes} lanes`);
    assert(rayBuffers.lanes.size === rays.grid.lanes * LANE_BYTES, `the lanes' buffer holds ${rayBuffers.lanes.size} bytes for ${rays.grid.lanes} lanes`);

    const { layout } = store;
    const firstBin = layout.cascades[fromCascade].binOffset;
    const binCount = layout.bins - firstBin;
    const [rayData, lanes, sumsData] = await Promise.all([
        readBuffer(device, rayBuffers.rays),
        readLanes(device, rayBuffers.lanes, rays.placement),
        readBuffer(device, deposits.binSums, binCount * BIN_SUMS_BYTES, firstBin * BIN_SUMS_BYTES),
    ]);
    const probes = await readState(device, store);
    const raysSeen = new Float32Array(layout.slots);
    for (const [cascade, { slotOffset, capacity }] of layout.cascades.entries()) {
        for (let slot = 0; slot < capacity; slot++) raysSeen[slotOffset + slot] = probes.cascades[cascade].record(slot).raysSeen;
    }
    return {
        probes,
        rays: new Float32Array(rayData),
        sources: lanes.sources,
        results: lanes.results,
        firstBin,
        binSums: new Float32Array(sumsData),
        binSumBits: new Uint32Array(sumsData),
        raysSeen,
    };
}

// ---------------------------------------------------------------------------
// The check against the CPU
// ---------------------------------------------------------------------------

/**
 * How far a sum the GPU added up may be from the CPU's, relative to its
 * size. The GPU adds 32-bit floats in whatever order its threads ran; a few
 * dozen additions stay well inside this.
 */
const FLOAT_TOLERANCE = 1e-5;

function isClose(gpu: number, cpu: number, tolerance = FLOAT_TOLERANCE): boolean {
    return Math.abs(gpu - cpu) <= tolerance * Math.abs(cpu) + 1e-12;
}

interface FrameStats {
    rays: number;
    /** Per cascade: rays that deposited their radiance there, and rays that deposited "passed". */
    radianceDeposits: number[];
    passedDeposits: number[];
    /** Rays whose surface blends two levels of detail, deposited into both. */
    raysOnTwoLevels: number;
    /** Per cascade but the last: rays that hit exactly at its interval's far end, in their level. */
    hitsAtIntervalEnds: number[];
    /** Rays brighter than 500, the old cap, and rays dimmer than 1/16,384, the old step: both must be kept whole. */
    veryBrightRays: number;
    veryDimRays: number;
    /** Rays whose result was not a finite number, which deposit nothing. */
    raysDropped: number;
    /** Rays brighter than `MAX_RAY_RADIANCE`, which add only that much. */
    raysAtTheBound: number;
    /** Probes a ray should have deposited into that the cascade's full pool lacked. */
    missingProbes: number;
    /** Rays that skipped a missing probe and still deposited into a cascade above it. */
    depositsAboveAMissingProbe: number;
    /** Directions left out of the comparison because a ray was within `BIN_MARGIN` of their edge. */
    uncertainBins: number;
    /** Directions of living probes compared. */
    binsCompared: number;
    /** New probes whose slot held another probe's rays. */
    newProbesInUsedSlots: number;
    /** Directions with history that was held, and that shrank. */
    heldBins: number;
    shrunkBins: number;
    /** Held directions with exactly as many rays as may be held: one more and they would shrink. */
    binsAtTheHeldLimit: number;
    /** The most rays one direction got this frame. */
    mostRaysInABin: number;
    /** Directions of probes with history whose span crosses the frame's changes, and those that miss them. */
    crossedBins: number;
    missedBins: number;
    /** Of the crossed, those the response shortened (more rays than kept), and of those, the held ones. */
    shortenedBins: number;
    shortenedHeldBins: number;
    /** Directions left out because the GPU's 32-bit test could go either way (`CHANGE_ANGLE_MARGIN`). */
    changeEdgeBins: number;
    /** Probes with history whose every direction crosses a change in a frame without the "everywhere" flag: a box around them. */
    probesInsideAChange: number;
}

/**
 * Within these of a cone's edge (radians) or an interval's end (a share of
 * it), a direction's crossing could come out either way on the GPU, which
 * works in 32-bit floats and compares cosines where the CPU compares angles.
 * Only rounding ties: where the rays start is already in the test itself
 * (`originSpread`), so no direction is left out for that.
 */
const CHANGE_ANGLE_MARGIN = 1e-4;
const CHANGE_DISTANCE_MARGIN = 1e-4;

/** Whether a direction's span crosses the frame's changes, or 'either' within the margins of an edge. */
function changeCrossing(span: DirectionSpan, changes: SplitRcChanges): 'crosses' | 'misses' | 'either' {
    const narrow = { ...span, halfAngle: span.halfAngle - CHANGE_ANGLE_MARGIN, near: span.near * (1 + CHANGE_DISTANCE_MARGIN), far: span.far * (1 - CHANGE_DISTANCE_MARGIN) };
    const wide = { ...span, halfAngle: span.halfAngle + CHANGE_ANGLE_MARGIN, near: span.near * (1 - CHANGE_DISTANCE_MARGIN), far: span.far * (1 + CHANGE_DISTANCE_MARGIN) };
    if (spanCrossesChanges(narrow, changes)) return 'crosses';
    return spanCrossesChanges(wide, changes) ? 'either' : 'misses';
}

/** Floats of what the frame's rays add to a direction, in the order of `SplitRcBinSums`. */
const ADDED_RAYS = BIN_SUMS_FLOAT.rays;
const ADDED_PASSED = BIN_SUMS_FLOAT.passed;
const ADDED_RADIANCE = BIN_SUMS_FLOAT.radiance;

/**
 * Checks a frame against the CPU functions (see the top of the file).
 * `previous` is the frame before, or null for a first frame. `changes` are
 * the scene changes the frame was given.
 */
function checkFrame(
    what: string,
    rig: Rig,
    screen: TestScreen,
    pixels: readonly Pixel[],
    camera: Vec3,
    state: FrameState,
    previous: FrameState | null,
    changes: SplitRcChanges = NO_SPLIT_RC_CHANGES,
): FrameStats {
    const { settings, layout } = rig.store;
    const { history } = rig.deposits;
    const frameNumber = state.probes.frame;
    const cascadeCount = layout.cascades.length;
    const slots = state.probes.cascades.map(slotsByKey);
    const { firstBin } = state;
    const binCount = layout.bins - firstBin;
    const wrong = new Mismatches();
    const stats: FrameStats = {
        rays: 0,
        radianceDeposits: new Array<number>(cascadeCount).fill(0),
        passedDeposits: new Array<number>(cascadeCount).fill(0),
        raysOnTwoLevels: 0,
        hitsAtIntervalEnds: new Array<number>(cascadeCount - 1).fill(0),
        veryBrightRays: 0,
        veryDimRays: 0,
        raysDropped: 0,
        raysAtTheBound: 0,
        missingProbes: 0,
        depositsAboveAMissingProbe: 0,
        uncertainBins: 0,
        binsCompared: 0,
        newProbesInUsedSlots: 0,
        heldBins: 0,
        shrunkBins: 0,
        binsAtTheHeldLimit: 0,
        mostRaysInABin: 0,
        crossedBins: 0,
        missedBins: 0,
        shortenedBins: 0,
        shortenedHeldBins: 0,
        changeEdgeBins: 0,
        probesInsideAChange: 0,
    };
    const hasChanges = changes.everywhere || changes.boxes.length > 0;
    // Null when the solver does not respond to changes: then the changes must change nothing.
    const keptRays = history.changeKeptRays;

    // ---- what the frame's rays should add ----
    const added = new Float64Array(binCount * sumFloats);
    const uncertain = new Uint8Array(binCount);
    const raysOfProbe = new Uint32Array(layout.slots);
    for (let lane = 0; lane < state.sources.length; lane++) {
        const source = state.sources[lane];
        if (source === NO_RAY) continue;
        const surface = pixels[source];
        assert(surface, `${what}: lane ${lane} traces from pixel ${source}, which has no surface`);
        stats.rays += 1;
        const rayBase = lane * rayFloats + RAY_FLOAT.direction;
        const direction: Vec3 = [state.rays[rayBase], state.rays[rayBase + 1], state.rays[rayBase + 2]];
        const resultBase = lane * resultFloats;
        const result = [0, 1, 2].map((channel) => state.results[resultBase + RESULT_FLOAT.radiance + channel]);
        const distance = state.results[resultBase + RESULT_FLOAT.distance];
        if (![...result, distance].every(Number.isFinite)) {
            stats.raysDropped += 1;
            continue;
        }
        // Negative radiance takes no light away, and a ray adds no more than the bound that keeps sums finite.
        const radiance = result.map((channel) => Math.min(Math.max(channel, 0), Math.fround(MAX_RAY_RADIANCE)));
        if (result.some((channel) => channel > MAX_RAY_RADIANCE)) stats.raysAtTheBound += 1;
        if (radiance.some((channel) => channel > 500)) stats.veryBrightRays += 1;
        if (radiance.some((channel) => channel > 0 && channel < 1 / 16384)) stats.veryDimRays += 1;

        const levels = levelsOf(settings, surface.position, camera).filter(({ weight }) => weight > 0);
        if (levels.length === 2) stats.raysOnTwoLevels += 1;
        for (const { level } of levels) {
            const hitCascade = cascadeOfDistance(settings, level, distance);
            intervalEnds(settings, level).forEach((end, cascade) => {
                if (distance === end) stats.hitsAtIntervalEnds[cascade] += 1;
            });
            let cell = surfaceCell(settings, surface.position, surface.normal, level, 0);
            let missedBelow = false;
            for (let cascade = 0; cascade <= hitCascade; cascade++) {
                const { slotOffset, binOffset, bins, theta } = layout.cascades[cascade];
                const slot = slots[cascade].get(keyOf(cell, level));
                cell = parentCell(cell);
                if (slot === undefined) {
                    stats.missingProbes += 1;
                    missedBelow = true;
                    continue;
                }
                if (missedBelow) stats.depositsAboveAMissingProbe += 1;
                raysOfProbe[slotOffset + slot] += 1;
                if (cascade === hitCascade) stats.radianceDeposits[cascade] += 1;
                else stats.passedDeposits[cascade] += 1;
                const firstOfProbe = binOffset + slot * bins - firstBin;
                // The default-size scene reads back only the last cascade's directions.
                if (firstOfProbe < 0) continue;
                const candidates = candidateBins(direction, theta, settings.directionFrame);
                assert(candidates[0] === binOf(direction, theta, settings.directionFrame), 'the first candidate bin should be the direction\'s own');
                if (candidates.length > 1) for (const bin of candidates) uncertain[firstOfProbe + bin] = 1;
                const base = (firstOfProbe + candidates[0]) * sumFloats;
                added[base + ADDED_RAYS] += 1;
                if (cascade === hitCascade) {
                    for (let channel = 0; channel < 3; channel++) added[base + ADDED_RADIANCE + channel] += radiance[channel];
                } else {
                    added[base + ADDED_PASSED] += 1;
                }
            }
        }
    }

    // ---- what every probe slot holds after the frame ----
    for (const [cascade, { slotOffset, capacity, binOffset, bins }] of layout.cascades.entries()) {
        for (let slot = 0; slot < capacity; slot++) {
            const probe = slotOffset + slot;
            const record = state.probes.cascades[cascade].record(slot);
            const alive = record.alive === frameNumber;
            const isNew = record.born === frameNumber;
            // A reset (the frame is 1 again) clears the probe records, and the rays seen with them.
            const seenBefore = previous && frameNumber > 1 ? previous.raysSeen[probe] : 0;
            const seen = state.raysSeen[probe];
            if (!alive) {
                wrong.expect(seen === seenBefore, () => `cascade ${cascade}, slot ${slot} holds no probe, but its rays seen changed from ${seenBefore} to ${seen}`);
            } else if (isNew) {
                // Whole numbers from nothing: exact.
                wrong.expect(seen === raysOfProbe[probe], () => `cascade ${cascade}, slot ${slot} is new and has seen ${seen} rays, CPU ${raysOfProbe[probe]}`);
                if (seenBefore > 0) stats.newProbesInUsedSlots += 1;
            } else {
                const expected = ageRaysSeen(seenBefore, history) + raysOfProbe[probe];
                wrong.expect(isClose(seen, expected), () => `cascade ${cascade}, slot ${slot} has seen ${seen} rays, CPU ${expected} (before: ${seenBefore})`);
            }

            const firstOfProbe = binOffset + slot * bins - firstBin;
            if (firstOfProbe < 0) continue;
            // The frame's changes as this probe sees them: only a probe with history has any to shorten.
            const { theta } = layout.cascades[cascade];
            const probeSpan = alive && !isNew && hasChanges
                ? {
                      probe: probePosition(settings, record.cell, record.level, cascade),
                      originSpread: probeOriginSpread(settings, record.level, cascade),
                      halfAngle: coneHalfAngle(bins),
                      ...cascadeInterval(settings, record.level, cascade),
                  }
                : null;
            let crossedOfProbe = 0;
            for (let bin = firstOfProbe; bin < firstOfProbe + bins; bin++) {
                const base = bin * sumFloats;
                stats.mostRaysInABin = Math.max(stats.mostRaysInABin, added[base + ADDED_RAYS]);
                if (!alive) {
                    for (let float = 0; float < sumFloats; float++) {
                        const before = previous ? previous.binSumBits[base + float] : 0;
                        wrong.expect(state.binSumBits[base + float] === before, () => `direction ${firstBin + bin} belongs to no probe, but its sums changed`);
                    }
                    continue;
                }
                const crossing = probeSpan ? changeCrossing({ ...probeSpan, direction: binDirection(bin - firstOfProbe, theta, settings.directionFrame) }, changes) : 'misses';
                if (crossing === 'crosses') crossedOfProbe += 1;
                if (probeSpan) {
                    if (crossing === 'crosses') stats.crossedBins += 1;
                    else if (crossing === 'misses') stats.missedBins += 1;
                }
                if (uncertain[bin]) {
                    stats.uncertainBins += 1;
                    continue;
                }
                if (crossing === 'either') {
                    stats.changeEdgeBins += 1;
                    continue;
                }
                stats.binsCompared += 1;
                const held = !isNew && previous ? previous.binSums : null;
                const before = held
                    ? {
                          radiance: [held[base + BIN_SUMS_FLOAT.radiance], held[base + BIN_SUMS_FLOAT.radiance + 1], held[base + BIN_SUMS_FLOAT.radiance + 2]] as [number, number, number],
                          passed: held[base + BIN_SUMS_FLOAT.passed],
                          rays: held[base + BIN_SUMS_FLOAT.rays],
                      }
                    : null;
                if (before && before.rays > history.heldRays) stats.shrunkBins += 1;
                else if (before && before.rays > 0) stats.heldBins += 1;
                if (before && before.rays === history.heldRays) stats.binsAtTheHeldLimit += 1;
                let aged = ageBin(before, history);
                // Aged first, then shortened where the direction crosses a change (shortenBin() in history.ts).
                if (crossing === 'crosses' && keptRays !== null && before) {
                    if (aged.rays > keptRays) {
                        stats.shortenedBins += 1;
                        if (before.rays <= history.heldRays) stats.shortenedHeldBins += 1;
                    }
                    aged = shortenBin(aged, keptRays);
                }
                const cpu = [
                    aged.radiance[0] + added[base + ADDED_RADIANCE],
                    aged.radiance[1] + added[base + ADDED_RADIANCE + 1],
                    aged.radiance[2] + added[base + ADDED_RADIANCE + 2],
                    aged.passed + added[base + ADDED_PASSED],
                    aged.rays + added[base + ADDED_RAYS],
                ];
                // The counts of a new probe are whole numbers from nothing: exact.
                const exact = (float: number) => isNew && (float === BIN_SUMS_FLOAT.passed || float === BIN_SUMS_FLOAT.rays);
                [BIN_SUMS_FLOAT.radiance, BIN_SUMS_FLOAT.radiance + 1, BIN_SUMS_FLOAT.radiance + 2, BIN_SUMS_FLOAT.passed, BIN_SUMS_FLOAT.rays].forEach((float, index) => {
                    const gpu = state.binSums[base + float];
                    wrong.expect(exact(float) ? gpu === cpu[index] : isClose(gpu, cpu[index]), () => `cascade ${cascade}, slot ${slot}, direction ${bin - firstOfProbe}, float ${float} of the sums: ${gpu}, CPU ${cpu[index]} (new: ${isNew}, rays before: ${before?.rays}, ${crossing} a change)`);
                });
            }
            if (probeSpan && !changes.everywhere && crossedOfProbe === bins) stats.probesInsideAChange += 1;
        }
    }
    wrong.assertNone(`${what}: the sums after the frame`);
    // The skipped directions must stay a small share, or the checks above cover little.
    assert(stats.uncertainBins < Math.max(binCount * 0.01, 1), `${what}: ${stats.uncertainBins} of ${binCount} directions left out as too close to a bin's edge`);
    assert(stats.changeEdgeBins < Math.max(binCount * 0.01, 1), `${what}: ${stats.changeEdgeBins} of ${binCount} directions left out as too close to the edge of a change`);
    return stats;
}

/** Adds a frame's counts to a running total. */
function addStats(total: FrameStats | null, frame: FrameStats): FrameStats {
    if (!total) return structuredClone(frame);
    const sum = (a: number[], b: number[]) => a.map((value, index) => value + b[index]);
    return {
        rays: total.rays + frame.rays,
        radianceDeposits: sum(total.radianceDeposits, frame.radianceDeposits),
        passedDeposits: sum(total.passedDeposits, frame.passedDeposits),
        raysOnTwoLevels: total.raysOnTwoLevels + frame.raysOnTwoLevels,
        hitsAtIntervalEnds: sum(total.hitsAtIntervalEnds, frame.hitsAtIntervalEnds),
        veryBrightRays: total.veryBrightRays + frame.veryBrightRays,
        veryDimRays: total.veryDimRays + frame.veryDimRays,
        raysDropped: total.raysDropped + frame.raysDropped,
        raysAtTheBound: total.raysAtTheBound + frame.raysAtTheBound,
        missingProbes: total.missingProbes + frame.missingProbes,
        depositsAboveAMissingProbe: total.depositsAboveAMissingProbe + frame.depositsAboveAMissingProbe,
        uncertainBins: total.uncertainBins + frame.uncertainBins,
        binsCompared: total.binsCompared + frame.binsCompared,
        newProbesInUsedSlots: total.newProbesInUsedSlots + frame.newProbesInUsedSlots,
        heldBins: total.heldBins + frame.heldBins,
        shrunkBins: total.shrunkBins + frame.shrunkBins,
        binsAtTheHeldLimit: total.binsAtTheHeldLimit + frame.binsAtTheHeldLimit,
        mostRaysInABin: Math.max(total.mostRaysInABin, frame.mostRaysInABin),
        crossedBins: total.crossedBins + frame.crossedBins,
        missedBins: total.missedBins + frame.missedBins,
        shortenedBins: total.shortenedBins + frame.shortenedBins,
        shortenedHeldBins: total.shortenedHeldBins + frame.shortenedHeldBins,
        changeEdgeBins: total.changeEdgeBins + frame.changeEdgeBins,
        probesInsideAChange: total.probesInsideAChange + frame.probesInsideAChange,
    };
}

// ---------------------------------------------------------------------------
// Scene 1: a room with mixed results, over seven frames
// ---------------------------------------------------------------------------

const ROOM_SETTINGS = { spacing: 0.125, levelDistance: 1, levels: 5, blendingRadius: 1.25 } as const;

async function roomChecks(device: GPUDevice, rayStride: number) {
    // 1,024 first-cascade slots for about 900 probes, so a camera move has to reuse the slots it frees.
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 }, rayStride);
    const screen = new TestScreen(device, 96, 64);
    try {
        const anchor: Vec3 = [400.3, 0, -212.9];
        const surfaces = roomSurfaces(anchor, screen.width, screen.height);
        const home = asFloats([anchor[0], 0.9, anchor[2]]);
        const moved = asFloats([anchor[0] + 0.6, 0.9, anchor[2] + 0.35]);
        let total: FrameStats | null = null;
        let previous: FrameState | null = null;
        for (const [index, camera] of [home, home, home, moved, moved, home, home].entries()) {
            const pixels = seenFrom(rig.store.settings, surfaces, camera);
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 100 * rayStride + index, absurdRays: true });
            total = addStats(total, checkFrame(`room, stride ${rayStride}, frame ${index + 1}`, rig, screen, pixels, camera, state, previous));
            previous = state;
        }
        assert(total, 'the room ran no frames');
        // The scene must reach every case the check is there for.
        const last = total.radianceDeposits.length - 1;
        assert(total.radianceDeposits.every((count) => count > 0), `some cascade got no ray's radiance: ${total.radianceDeposits}`);
        assert(total.passedDeposits.slice(0, last).every((count) => count > 0), `some cascade below the last saw no ray pass: ${total.passedDeposits}`);
        assert(total.passedDeposits[last] === 0, `${total.passedDeposits[last]} rays "passed" the last cascade, which has no far end`);
        assert(total.raysOnTwoLevels > 0, 'no ray was deposited into two levels of detail');
        assert(total.veryBrightRays > 0 && total.veryDimRays > 0, `the rays should include very bright and very dim ones: ${total.veryBrightRays} and ${total.veryDimRays}`);
        assert(total.raysDropped > 0, 'no ray had a result that was not a finite number');
        assert(total.raysAtTheBound > 0, 'no ray was brighter than the bound that keeps sums finite');
        assert(total.newProbesInUsedSlots > 0, 'no new probe took a slot another probe had left');
        assert(total.heldBins > 0 && total.shrunkBins > 0, `the history should hold some directions and shrink others: ${total.heldBins} held, ${total.shrunkBins} shrunk`);
        assert(total.binsAtTheHeldLimit > 0, 'no direction held exactly the rays that may be held');
        if (rayStride === 1) assert(total.hitsAtIntervalEnds.every((count) => count > 0), `no ray hit exactly at some interval's end: ${total.hitsAtIntervalEnds}`);
        return { ...total, megabytes: rig.deposits.bytes / 2 ** 20 };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 2: the paper's rule, case by case
// ---------------------------------------------------------------------------

/** One cascade's sums, added over all the directions of its living probes. */
interface CascadeTotals {
    radiance: [number, number, number];
    passed: number;
    rays: number;
}

function cascadeTotals(rig: Rig, state: FrameState): CascadeTotals[] {
    return rig.store.layout.cascades.map(({ binOffset, capacity, bins }, cascade) => {
        const totals: CascadeTotals = { radiance: [0, 0, 0], passed: 0, rays: 0 };
        for (let slot = 0; slot < capacity; slot++) {
            // A slot without a probe still holds the sums of the probe it last had.
            if (state.probes.cascades[cascade].record(slot).alive !== state.probes.frame) continue;
            for (let bin = 0; bin < bins; bin++) {
                const base = (binOffset + slot * bins + bin - state.firstBin) * sumFloats;
                for (let channel = 0; channel < 3; channel++) totals.radiance[channel] += state.binSums[base + BIN_SUMS_FLOAT.radiance + channel];
                totals.passed += state.binSums[base + BIN_SUMS_FLOAT.passed];
                totals.rays += state.binSums[base + BIN_SUMS_FLOAT.rays];
            }
        }
        return totals;
    });
}

/** What a group of rays with one result must add to the cascades, by the paper's rule (section 5). */
function addGroup(expected: CascadeTotals[], rays: number, result: Result, hitCascade: number): void {
    expected.forEach((totals, cascade) => {
        // A nearer cascade saw the ray pass. The hit's cascade gets its radiance. A farther one learns nothing.
        if (cascade > hitCascade) return;
        totals.rays += rays;
        if (cascade < hitCascade) totals.passed += rays;
        else for (let channel = 0; channel < 3; channel++) totals.radiance[channel] += rays * Math.fround(result[channel]);
    });
}

/** Whether the cascades' sums are what the rule gives: ray counts exactly, radiance to the tolerance. */
function totalsMatch(totals: CascadeTotals[], expected: CascadeTotals[]): boolean {
    return totals.every(
        (cascade, index) =>
            cascade.rays === expected[index].rays &&
            cascade.passed === expected[index].passed &&
            cascade.radiance.every((channel, at) => isClose(channel, expected[index].radiance[at])),
    );
}

/**
 * After a first frame in which every ray had the same result: every
 * direction that got rays holds that result's interval.
 */
function expectUniformHistory(what: string, rig: Rig, state: FrameState, result: Result, hitCascade: number): void {
    const { layout } = rig.store;
    const wrong = new Mismatches();
    for (const [cascade, { slotOffset, capacity, binOffset, bins }] of layout.cascades.entries()) {
        for (let slot = 0; slot < capacity; slot++) {
            if (state.probes.cascades[cascade].record(slot).alive !== state.probes.frame) continue;
            const seen = state.raysSeen[slotOffset + slot];
            let raysOfProbe = 0;
            for (let bin = 0; bin < bins; bin++) {
                const base = (binOffset + slot * bins + bin - state.firstBin) * sumFloats;
                const rays = state.binSums[base + BIN_SUMS_FLOAT.rays];
                raysOfProbe += rays;
                if (rays === 0) continue;
                const radiance = [0, 1, 2].map((channel) => state.binSums[base + BIN_SUMS_FLOAT.radiance + channel] / rays);
                const transmittance = state.binSums[base + BIN_SUMS_FLOAT.passed] / rays;
                const where = `${what}: cascade ${cascade}, slot ${slot}, direction ${bin}`;
                if (cascade < hitCascade) {
                    wrong.expect(transmittance === 1 && radiance.every((channel) => channel === 0), () => `${where} is before the hit: transmittance ${transmittance}, radiance ${radiance}`);
                } else {
                    wrong.expect(transmittance === 0, () => `${where} holds the hit: transmittance ${transmittance}`);
                    wrong.expect(radiance.every((channel, index) => isClose(channel, Math.fround(result[index]))), () => `${where} holds the hit: radiance ${radiance}, expected ${result.slice(0, 3)}`);
                }
            }
            // A probe's rays seen is the rays of all its directions; beyond the hit there are none.
            wrong.expect(seen === raysOfProbe, () => `${what}: cascade ${cascade}, slot ${slot} has seen ${seen} rays, its directions hold ${raysOfProbe}`);
            if (cascade > hitCascade) wrong.expect(seen === 0, () => `${what}: cascade ${cascade}, slot ${slot} is beyond the hit and has seen ${seen} rays`);
        }
    }
    wrong.assertNone(what);
}

async function ruleChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 });
    const screen = new TestScreen(device, 48, 48);
    const { settings, layout } = rig.store;
    const last = settings.cascades - 1;
    try {
        // A floor of 12 x 12 first-cascade cells of the first level, a pixel every quarter cell.
        const corner: Vec3 = [3, 0, -5];
        const surfaces: Pixel[] = [];
        for (let y = 0; y < screen.height; y++) {
            for (let x = 0; x < screen.width; x++) {
                surfaces.push({
                    position: asFloats([corner[0] + (x + 0.5) * settings.spacing * 0.25, settings.spacing * 0.1, corner[2] + (y + 0.5) * settings.spacing * 0.25]),
                    normal: [0, 1, 0],
                });
            }
        }
        const cases: string[] = [];
        let previous: FrameState | null = null;
        const noTotals = (): CascadeTotals[] => layout.cascades.map(() => ({ radiance: [0, 0, 0], passed: 0, rays: 0 }));
        // From 0.3 m above the floor every pixel is in the first level alone; from 2.6 m, in the third.
        for (const [level, height] of [[0, 0.3], [2, 2.6]] as const) {
            const camera = asFloats([corner[0] + 0.75, height, corner[2] + 0.75]);
            const pixels = seenFrom(settings, surfaces, camera);
            assert(pixels.every((pixel) => pixel !== null), 'the floor should have no pixel near a boundary');
            for (const pixel of pixels) {
                const used = levelsOf(settings, pixel!.position, camera).filter(({ weight }) => weight > 0);
                assert(used.length === 1 && used[0].level === level, `the floor should lie in level ${level} alone from ${height} m`);
            }
            const ends = intervalEnds(settings, level);
            const nextFloat = (value: number) => {
                const bits = new Uint32Array(new Float32Array([value]).buffer);
                bits[0] += 1;
                return new Float32Array(bits.buffer)[0];
            };

            const run = async (what: string, rule: FixtureRule) => {
                // Every case starts from nothing: after a reset every probe is new, so its sums are
                // the frame's rays alone. Slots the case leaves empty keep the case before's sums.
                rig.store.reset();
                const state = await runFrame(rig, screen, pixels, camera, rule);
                const stats = checkFrame(`level ${level}, ${what}`, rig, screen, pixels, camera, state, previous);
                previous = state;
                assert(stats.rays === pixels.length && stats.missingProbes === 0, `level ${level}, ${what}: ${stats.rays} rays for ${pixels.length} pixels, ${stats.missingProbes} probes missing`);
                cases.push(`level ${level}, ${what}`);
                return state;
            };
            const expectTotals = (what: string, state: FrameState, expected: CascadeTotals[]) => {
                const totals = cascadeTotals(rig, state);
                assert(totalsMatch(totals, expected), `level ${level}, ${what}: the cascades' sums are ${JSON.stringify(totals)}, the paper's rule gives ${JSON.stringify(expected)}`);
            };

            // Every ray the same: (name, result, the cascade the paper's rule gives the hit to).
            const uniform: [string, Result, number][] = [
                // A uniform sky: a miss passes every interval but the last, which takes the sky.
                ['a sky miss', [0.4, 0.2, 0.1, -1], last],
                // An opaque near surface: the first interval is blocked, the others learn nothing.
                ['a near occluder', [0.05, 0.4, 0.1, ends[0] * 0.25], 0],
                ['a hit far beyond the last interval\'s start', [0.3, 0.3, 0.9, ends[last - 1] * 100], last],
            ];
            // An exact boundary: a hit at an interval's end belongs to that interval and no other.
            ends.forEach((end, cascade) => {
                uniform.push([`a hit exactly at the end of cascade ${cascade}`, [0.1, 0.6, 0.3, end], cascade]);
                uniform.push([`a hit one float past the end of cascade ${cascade}`, [0.1, 0.6, 0.3, nextFloat(end)], cascade + 1]);
            });
            for (const [what, result, hitCascade] of uniform) {
                const state = await run(what, { kind: 'uniform', result });
                const expected = noTotals();
                addGroup(expected, pixels.length, result, hitCascade);
                expectTotals(what, state, expected);
                expectUniformHistory(`level ${level}, ${what}`, rig, state, result, hitCascade);
            }

            // A split by direction: near red towards +x, distant blue the other way.
            const towardsX: Result = [0.6, 0, 0, ends[0] * 0.25];
            const away: Result = [0, 0, 0.4, ends[1] * 3];
            const state = await run('rays split between a near and a far surface', { kind: 'split', towardsX, away });
            let raysTowardsX = 0;
            for (let lane = 0; lane < state.sources.length; lane++) {
                if (state.sources[lane] !== NO_RAY && state.rays[lane * rayFloats + RAY_FLOAT.direction] > 0) raysTowardsX += 1;
            }
            assert(raysTowardsX > pixels.length * 0.3 && raysTowardsX < pixels.length * 0.7, `${raysTowardsX} of ${pixels.length} rays point towards +x`);
            const expected = noTotals();
            addGroup(expected, raysTowardsX, towardsX, 0);
            addGroup(expected, pixels.length - raysTowardsX, away, 2);
            expectTotals('rays split between a near and a far surface', state, expected);
        }

        // From 0.9 m every pixel blends the first two levels, and a ray goes to the probes of both.
        // A hit at 1.5 times the first level's first interval lies in that level's second
        // cascade, and in the second level's first: its intervals are twice as long.
        const camera = asFloats([corner[0] + 0.75, 0.9, corner[2] + 0.75]);
        const pixels = seenFrom(settings, surfaces, camera);
        const blended = pixels.filter((pixel) => pixel !== null);
        assert(blended.length > surfaces.length * 0.9, `only ${blended.length} of ${surfaces.length} pixels are clear of a boundary`);
        for (const pixel of blended) {
            const used = levelsOf(settings, pixel!.position, camera).filter(({ weight }) => weight > 0).map(({ level }) => level);
            assert(used.length === 2 && used[0] === 0 && used[1] === 1, `the floor should blend levels 0 and 1 from 0.9 m, a pixel uses ${used}`);
        }
        const firstEnd = intervalEnds(settings, 0)[0];
        const twoLevelCases: [string, Result, [number, number]][] = [
            ['a sky miss', [0.4, 0.2, 0.1, -1], [last, last]],
            ['a hit in different cascades of the two levels', [0.2, 0.7, 0.1, firstEnd * 1.5], [1, 0]],
        ];
        for (const [what, result, hitCascades] of twoLevelCases) {
            rig.store.reset();
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'uniform', result });
            const stats = checkFrame(`two levels, ${what}`, rig, screen, pixels, camera, state, previous);
            previous = state;
            assert(stats.rays === blended.length && stats.raysOnTwoLevels === blended.length && stats.missingProbes === 0, `two levels, ${what}: ${stats.rays} rays, ${stats.raysOnTwoLevels} on two levels, for ${blended.length} pixels`);
            const expected = noTotals();
            for (const hitCascade of hitCascades) addGroup(expected, blended.length, result, hitCascade);
            const totals = cascadeTotals(rig, state);
            assert(totalsMatch(totals, expected), `two levels, ${what}: the cascades' sums are ${JSON.stringify(totals)}, the paper's rule in both levels gives ${JSON.stringify(expected)}`);
            cases.push(`two levels, ${what}`);
        }
        return { cases: cases.length, raysPerCase: surfaces.length };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 3: 65,536 rays into one probe at once
// ---------------------------------------------------------------------------

/**
 * How far a sum of thousands of additions in any order may be from the count
 * times the value, for a value floats can't add exactly. Most of the scene's
 * values are whole eighths, whose sums are exact and compared exactly.
 */
const FLOOD_TOLERANCE = 1e-3;

async function floodChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 });
    const screen = new TestScreen(device, 256, 256);
    const { settings, layout } = rig.store;
    const last = settings.cascades - 1;
    try {
        const camera = asFloats([0.6, 0.3, -0.9]);
        const random = seededRandom(11);
        const within = (from: number) => from + (0.1 + 0.8 * random()) * settings.spacing;
        const pixels: Pixel[] = Array.from({ length: screen.width * screen.height }, () => ({
            position: asFloats([within(0.5), settings.spacing * 0.1, within(-1)]),
            normal: [0, 1, 0] as const,
        }));
        assert(pixelProbes(settings, pixels, camera).size === 1, 'the pixels should share one first-cascade probe');
        const rayCount = pixels.length;
        const ends = intervalEnds(settings, 0);
        const mostRaysInADirection: Record<string, number[]> = {};

        // A miss, which passes three cascades and lights the last; and a hit in the first interval
        // with one channel far brighter than the old cap of 500 and one far dimmer than its step.
        const cases: [string, Result, number][] = [
            ['sky', [0.5, 0.25, 0.125, -1], last],
            ['bright and dim', [1000, 0.5, 0.00002, ends[0] * 0.25], 0],
        ];
        for (const [what, result, hitCascade] of cases) {
            rig.store.reset();
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'uniform', result });
            const wrong = new Mismatches();
            mostRaysInADirection[what] = [];
            for (const [cascade, { slotOffset, capacity, binOffset, bins }] of layout.cascades.entries()) {
                let probes = 0;
                let most = 0;
                for (let slot = 0; slot < capacity; slot++) {
                    if (state.probes.cascades[cascade].record(slot).alive !== state.probes.frame) continue;
                    probes += 1;
                    let raysOfProbe = 0;
                    for (let bin = 0; bin < bins; bin++) {
                        const base = (binOffset + slot * bins + bin) * sumFloats;
                        const rays = state.binSums[base + BIN_SUMS_FLOAT.rays];
                        const passed = state.binSums[base + BIN_SUMS_FLOAT.passed];
                        raysOfProbe += rays;
                        most = Math.max(most, rays);
                        const where = `${what}: cascade ${cascade}, direction ${bin} with ${rays} rays`;
                        wrong.expect(Number.isInteger(rays), () => `${where}: not a whole number of rays`);
                        // Counts are whole numbers, and adding 1 is exact: no ray may be lost or counted twice.
                        const expectedPassed = cascade < hitCascade ? rays : 0;
                        wrong.expect(passed === expectedPassed, () => `${where}: ${passed} passed, expected ${expectedPassed}`);
                        for (let channel = 0; channel < 3; channel++) {
                            const sum = state.binSums[base + BIN_SUMS_FLOAT.radiance + channel];
                            const expectedSum = cascade === hitCascade ? rays * Math.fround(result[channel]) : 0;
                            // Thousands of whole eighths add up exactly in a float, in any order: a lost add would show.
                            const exact = Number.isInteger(result[channel] * 8);
                            wrong.expect(exact ? sum === expectedSum : isClose(sum, expectedSum, FLOOD_TOLERANCE), () => `${where}: channel ${channel} sums to ${sum}, expected ${expectedSum}`);
                        }
                    }
                    // Every ray is in exactly one direction of the probe, and counted once for the probe.
                    const expectedRays = cascade <= hitCascade ? rayCount : 0;
                    wrong.expect(raysOfProbe === expectedRays, () => `${what}: cascade ${cascade}'s directions count ${raysOfProbe} rays, expected ${expectedRays}`);
                    wrong.expect(state.raysSeen[slotOffset + slot] === expectedRays, () => `${what}: cascade ${cascade}'s probe has seen ${state.raysSeen[slotOffset + slot]} rays, expected ${expectedRays}`);
                }
                wrong.expect(probes === 1, () => `${what}: cascade ${cascade} has ${probes} probes for one cell`);
                mostRaysInADirection[what].push(most);
            }
            wrong.assertNone(`65,536 rays into one probe, ${what}`);
            // The scene must really crowd a sum: thousands of rays on one direction of the first cascade.
            assert(mostRaysInADirection[what][0] > 2000, `${what}: the busiest first-cascade direction got only ${mostRaysInADirection[what][0]} rays`);
        }
        return { rays: rayCount, mostRaysInADirectionPerCascade: mostRaysInADirection };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 4: pools too small
// ---------------------------------------------------------------------------

async function fullPoolChecks(device: GPUDevice) {
    // 560 cells two apart: each has a second-cascade cell of its own, and four share a third-cascade
    // cell. The second cascade holds 427, so 133 rays' probes are missing there, while the third
    // cascade's (140 of 143) are there.
    const rig = await createRig(device, { spacing: 0.25, levelDistance: 63, levels: 2, maxProbes: 1024 });
    const { settings } = rig.store;
    const sparse = new TestScreen(device, 60, 56);
    const crowded = new TestScreen(device, 32, 24);
    try {
        const camera = asFloats([1.3, 1.1, 0.7]);
        const pixels: Pixel[] = [];
        for (let index = 0; index < 560 * 6; index++) {
            const cell = Math.floor(index / 6);
            const within = 0.1 + 0.12 * (index % 6);
            pixels.push({
                position: asFloats([((cell % 28) - 14) * 2 * settings.spacing + within * settings.spacing, 0.025, (Math.floor(cell / 28) - 10) * 2 * settings.spacing + 0.1]),
                normal: [0, 1, 0],
            });
        }
        let total: FrameStats | null = null;
        let previous: FrameState | null = null;
        for (const frame of [1, 2]) {
            const state = await runFrame(rig, sparse, pixels, camera, { kind: 'mixed', seed: 40 + frame });
            total = addStats(total, checkFrame(`a full second cascade, frame ${frame}`, rig, sparse, pixels, camera, state, previous));
            previous = state;
        }
        assert(total && total.missingProbes > 0, 'no ray lacked a probe');
        assert(total.depositsAboveAMissingProbe > 0, 'no ray deposited above a missing probe');

        // A first cascade with 64 slots asked for 150 cells: pixels without a probe trace and deposit nothing.
        const small = await createRig(device, { spacing: 0.25, levelDistance: 32, levels: 2, maxProbes: 64 });
        try {
            const floor = floorCells(small.store.settings, [-3, 0, -2], 15, 10);
            const state = await runFrame(small, crowded, floor, camera, { kind: 'mixed', seed: 50 });
            const stats = checkFrame('a full first cascade', small, crowded, floor, camera, state, null);
            assert(stats.rays === 64, `${stats.rays} rays for 64 probes`);
            return {
                fullSecondCascade: { rays: total.rays, missingProbes: total.missingProbes, depositsAboveAMissingProbe: total.depositsAboveAMissingProbe },
                fullFirstCascade: { pixels: floor.length, rays: stats.rays },
            };
        } finally {
            disposeRig(small);
        }
    } finally {
        sparse.destroy();
        crowded.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 5: one set of deposits through three screen sizes
// ---------------------------------------------------------------------------

async function resizeChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 4096 }, 2);
    const anchor: Vec3 = [400.3, 0, -212.9];
    const camera = asFloats([anchor[0], 0.9, anchor[2]]);
    try {
        const rays: number[] = [];
        let previous: FrameState | null = null;
        for (const [index, [width, height]] of [[96, 64], [61, 37], [130, 70]].entries()) {
            const screen = new TestScreen(device, width, height);
            try {
                const pixels = seenFrom(rig.store.settings, roomSurfaces(anchor, width, height), camera);
                const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 60 + index });
                const stats = checkFrame(`resized to ${width} x ${height}`, rig, screen, pixels, camera, state, previous);
                previous = state;
                rays.push(stats.rays);
            } finally {
                screen.destroy();
            }
        }
        assert(rays.every((count) => count > 200), `too few rays at some size: ${rays}`);
        return { rays };
    } finally {
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 6: the default settings
// ---------------------------------------------------------------------------

/** A dense floor at the default settings, as in `rc-split-rays`: a pixel every 1.5 cm, 1.6 m under the camera. */
function denseFloor(settings: SplitRcSettings, width: number, height: number, camera: Vec3): Pixel[] {
    const surfaces: Pixel[] = [];
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            surfaces.push({ position: asFloats([camera[0] + (x - width / 2 + 0.5) * 0.015, 0.004, camera[2] + (y - height / 2 + 0.5) * 0.015]), normal: [0, 1, 0] });
        }
    }
    return seenFrom(settings, surfaces, camera);
}

/**
 * Two frames of a dense floor at the default settings on `device`, the
 * directions of each of `cascades` compared with the rule in turn (one
 * cascade a run: the whole history is 157 MiB to read back).
 */
async function defaultSizeFrames(device: GPUDevice, what: string, cascades: readonly number[]) {
    const errors = watchDevice(device);
    const rig = await createRig(device, {});
    const { settings } = rig.store;
    const screen = new TestScreen(device, 256, 192);
    try {
        const camera = asFloats([12.3, 1.6, -4.1]);
        const pixels = denseFloor(settings, screen.width, screen.height, camera);
        const perCascade = [];
        for (const cascade of cascades) {
            rig.store.reset();
            let total: FrameStats | null = null;
            let previous: FrameState | null = null;
            for (const frame of [1, 2]) {
                const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 70 + frame }, cascade);
                total = addStats(total, checkFrame(`default settings, ${what}, cascade ${cascade}, frame ${frame}`, rig, screen, pixels, camera, state, previous));
                previous = state;
            }
            assert(total && total.rays > 40000 && total.radianceDeposits[cascade] > 0, `the default-size frames (${what}, cascade ${cascade}) deposited too little`);
            perCascade.push({ cascade, rays: total.rays, directionsCompared: total.binsCompared, uncertainBins: total.uncertainBins });
        }
        await drainDevice(device);
        assert(errors.length === 0, `the default-size device (${what}) reported: ${errors.join(' | ')}`);
        return { historyCutBin: rig.deposits.cutBin, megabytes: rig.deposits.bytes / 2 ** 20, perCascade };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

async function defaultSizeChecks() {
    const settings = resolveSplitRcSettings();
    const needed = binSumsBytes(splitRcLayout(settings));
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'no adapter for the default-size devices');
    const firstAndLast = [0, settings.cascades - 1];

    // A device made with default limits binds 128 MiB of a buffer at once, less than the history's 157 MiB:
    // the one buffer is bound as two ranges (pmndrs/gi#62). The first cascade's directions are in the
    // first range and the last cascade's in the second, so both ranges are compared with the rule.
    const defaultDevice = await adapter.requestDevice();
    let twoRanges;
    try {
        assert(defaultDevice.limits.maxStorageBufferBindingSize < needed, `a device with default limits should bind less than the history's ${needed} bytes at once, it binds ${defaultDevice.limits.maxStorageBufferBindingSize}`);
        twoRanges = await defaultSizeFrames(defaultDevice, 'default limits', firstAndLast);
        const cutBin = twoRanges.historyCutBin;
        assert(cutBin !== null, 'on a device with default limits the history should be bound as two ranges');
        const layout = splitRcLayout(settings);
        assert(cutBin > layout.cascades[0].binOffset + layout.cascades[0].capacity * layout.cascades[0].bins - 1, 'the first cascade should lie before the cut');
        assert(cutBin <= layout.cascades[settings.cascades - 1].binOffset, 'the last cascade should lie after the cut');
    } finally {
        defaultDevice.destroy();
    }

    if (adapter.limits.maxStorageBufferBindingSize < needed || adapter.limits.maxBufferSize < needed) {
        return { binSumsMegabytes: needed / 2 ** 20, twoRanges, oneBinding: { skipped: `this adapter binds at most ${adapter.limits.maxStorageBufferBindingSize} bytes at once` } };
    }
    // A device that binds the whole buffer keeps the one binding. An adapter makes one device, so ask again.
    const secondAdapter = await navigator.gpu.requestAdapter();
    assert(secondAdapter, 'no adapter for the one-binding device');
    const device = await secondAdapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: needed, maxBufferSize: needed } });
    try {
        const oneBinding = await defaultSizeFrames(device, 'one binding', firstAndLast);
        assert(oneBinding.historyCutBin === null, 'on a device that binds the whole history it should be one binding');
        return { binSumsMegabytes: needed / 2 ** 20, twoRanges, oneBinding };
    } finally {
        device.destroy();
    }
}

// ---------------------------------------------------------------------------
// Scene 8: the response to scene changes
// ---------------------------------------------------------------------------

/** The rays' worth of history a crossed direction keeps in this scene: the design's start. */
const CHANGE_KEPT_RAYS = 1;

/** A box of half-size `half` around `centre`. */
function boxAround(centre: Vec3, half: number): { min: Vec3; max: Vec3 } {
    return { min: asFloats([centre[0] - half, centre[1] - half, centre[2] - half]), max: asFloats([centre[0] + half, centre[1] + half, centre[2] + half]) };
}

/**
 * The room's history over eight still frames, then the frames with changes,
 * on a solver that responds to them and on one that does not (see the top
 * of the file).
 */
async function changeChecks(device: GPUDevice) {
    const runs: Record<string, unknown> = {};
    for (const responds of [true, false]) {
        const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 }, 1, responds ? { changeKeptRays: CHANGE_KEPT_RAYS } : {});
        const screen = new TestScreen(device, 96, 64);
        const name = responds ? 'responding' : 'not responding';
        try {
            const { settings } = rig.store;
            const anchor: Vec3 = [400.3, 0, -212.9];
            const camera = asFloats([anchor[0], 0.9, anchor[2]]);
            const pixels = seenFrom(settings, roomSurfaces(anchor, screen.width, screen.height), camera);
            // Half a metre to the camera's side, at its height: seen by some directions of some probes.
            const sideBox = boxAround(asFloats([anchor[0] + 0.5, 0.9, anchor[2] + 0.2]), 0.25);
            let previous: FrameState | null = null;
            const perFrame: Record<string, unknown>[] = [];
            let changeFrame: FrameStats | null = null;
            let everywhereFrame: FrameStats | null = null;
            // Eight still frames first, so that many directions hold more rays than are kept.
            const frames = [...new Array<'still'>(8).fill('still'), 'boxes', 'everywhere', 'still'] as const;
            for (const [index, kind] of frames.entries()) {
                let changes: SplitRcChanges = NO_SPLIT_RC_CHANGES;
                if (kind === 'boxes') {
                    // A small box around a first-cascade probe that lived last frame and lives on (the camera stays).
                    assert(previous, 'the box frame needs a frame before it');
                    const firstCascade = previous.probes.cascades[0];
                    let around: Vec3 | null = null;
                    for (let slot = 0; slot < rig.store.layout.cascades[0].capacity && !around; slot++) {
                        const record = firstCascade.record(slot);
                        if (record.alive === previous.probes.frame) around = probePosition(settings, record.cell, record.level, 0);
                    }
                    assert(around, 'no first-cascade probe to put a box around');
                    // Off the probe's centre, but with the centre inside.
                    const probeBox = boxAround(asFloats([around[0] + 0.01, around[1] - 0.005, around[2]]), 0.03);
                    changes = { boxes: [sideBox, probeBox], everywhere: false };
                } else if (kind === 'everywhere') {
                    changes = { boxes: [], everywhere: true };
                }
                const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 300 + index }, 0, changes);
                const stats = checkFrame(`changes, ${name}, frame ${index + 1} (${kind})`, rig, screen, pixels, camera, state, previous, changes);
                previous = state;
                if (kind === 'boxes') changeFrame = stats;
                if (kind === 'everywhere') everywhereFrame = stats;
                if (kind !== 'still') perFrame.push({ kind, crossed: stats.crossedBins, missed: stats.missedBins, shortened: stats.shortenedBins, shortenedHeld: stats.shortenedHeldBins, edge: stats.changeEdgeBins, probesInside: stats.probesInsideAChange, compared: stats.binsCompared });
            }
            assert(changeFrame && everywhereFrame, 'the change frames did not run');
            // The scene must reach every case the check is there for, whether or not the solver responds.
            assert(changeFrame.crossedBins > 0 && changeFrame.missedBins > 0, `${name}: the boxes should cross some directions and miss others: ${changeFrame.crossedBins} crossed, ${changeFrame.missedBins} missed`);
            assert(changeFrame.probesInsideAChange > 0, `${name}: no probe had every direction crossing the box around it`);
            assert(everywhereFrame.missedBins === 0 && everywhereFrame.crossedBins > 0, `${name}: a change with no bounds should cross every direction: ${everywhereFrame.crossedBins} crossed, ${everywhereFrame.missedBins} missed`);
            if (responds) {
                assert(changeFrame.shortenedBins > 0 && everywhereFrame.shortenedBins > 0, `${name}: nothing was shortened: ${changeFrame.shortenedBins} and ${everywhereFrame.shortenedBins}`);
                assert(changeFrame.shortenedHeldBins + everywhereFrame.shortenedHeldBins > 0, `${name}: no held direction was shortened`);
            }
            runs[name] = { keptRays: rig.deposits.history.changeKeptRays, frames: perFrame };
        } finally {
            screen.destroy();
            disposeRig(rig);
        }
    }
    return runs;
}

// ---------------------------------------------------------------------------
// Scene 7: threads numbered across rows of workgroups
// ---------------------------------------------------------------------------

async function dispatchChecks(device: GPUDevice) {
    const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: {
            module: device.createShaderModule({
                code: /* wgsl */ `
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
@group(0) @binding(0) var<storage, read_write> visits: array<atomic<u32>>;

@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn visit(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let thread = splitRcThreadNumber(id, workgroups);
    if (thread < arrayLength(&visits)) {
        atomicAdd(&visits[thread], 1u);
    }
}
`,
            }),
            entryPoint: 'visit',
        },
    });
    const dispatches: [number, number][] = [];
    // With at most 7 workgroups a row: one row, a row and a bit, and a full grid less one thread.
    for (const threads of [300, 7 * LINEAR_WORKGROUP_SIZE + 1, 2500, 7 * 7 * LINEAR_WORKGROUP_SIZE - 1]) {
        const visits = device.createBuffer({ size: threads * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        try {
            const dispatch = linearDispatch(threads, 7);
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: visits } }] }));
            pass.dispatchWorkgroups(...dispatch);
            pass.end();
            device.queue.submit([encoder.finish()]);
            const counts = new Uint32Array(await readBuffer(device, visits));
            const wrongAt = counts.findIndex((count) => count !== 1);
            assert(wrongAt < 0, `${threads} threads as ${dispatch[0]} x ${dispatch[1]} workgroups: thread ${wrongAt} ran ${counts[wrongAt]} times`);
            dispatches.push(dispatch);
        } finally {
            visits.destroy();
        }
    }
    assert(dispatches.some(([, rows]) => rows > 1), 'no dispatch needed a second row');
    return { workgroups: dispatches };
}

await runGpuTest(async ({ device }) => {
    // Depositing needs the frame's rays.
    const early = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 });
    const earlyScreen = new TestScreen(device, 8, 8);
    try {
        let message = '';
        try {
            early.deposits.deposit(device.createCommandEncoder(), earlyScreen.screen);
        } catch (error) {
            message = String(error);
        }
        assert(message.includes('generate()'), `depositing before the rays exist should say so, got "${message}"`);

        // And a screen of the size the rays were generated for.
        const encoder = device.createCommandEncoder();
        earlyScreen.write([]);
        early.store.rebuild(encoder, earlyScreen.screen, [0, 0, 0]);
        early.rays.generate(encoder, earlyScreen.screen);
        device.queue.submit([encoder.finish()]);
        const otherScreen = new TestScreen(device, 12, 8);
        try {
            let refusal = '';
            try {
                early.deposits.deposit(device.createCommandEncoder(), otherScreen.screen);
            } catch (error) {
                refusal = String(error);
            }
            assert(refusal.includes('another size'), `depositing for a screen of another size should say so, got "${refusal}"`);
        } finally {
            otherScreen.destroy();
        }
    } finally {
        earlyScreen.destroy();
        disposeRig(early);
    }

    const room = await roomChecks(device, 1);
    const roomEveryThirdPixel = await roomChecks(device, 3);
    const rule = await ruleChecks(device);
    const flood = await floodChecks(device);
    const fullPools = await fullPoolChecks(device);
    const resize = await resizeChecks(device);
    const defaultSize = await defaultSizeChecks();
    const dispatch = await dispatchChecks(device);
    const changes = await changeChecks(device);
    return { ranUnder: pageSettingsSummary(), room, roomEveryThirdPixel, rule, flood, fullPools, resize, defaultSize, dispatch, changes, floatTolerance: FLOAT_TOLERANCE, binMargin: BIN_MARGIN, changeMargins: { angle: CHANGE_ANGLE_MARGIN, distance: CHANGE_DISTANCE_MARGIN } };
});
