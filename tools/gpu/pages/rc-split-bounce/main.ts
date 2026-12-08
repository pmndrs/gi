/**
 * SRC.4 step 1.8: Split RC's second bounce
 * (`packages/radiance-cascades/src/bounce.ts`).
 *
 * 1. **Each pass against the CPU version** (`bounce-rule.ts`), with a
 *    stand-in transport whose hits have a normal and an albedo. A frame is
 *    run a pass at a time and read back in between:
 *    - every hit of last frame asks for a probe two levels of detail
 *      coarser (the last level, where none coarser exists), and gets one;
 *    - each lane's ray is replaced by a ray from its hit: lifted off the
 *      surface, into the hit's side, in the direction the CPU draws, and
 *      carrying its probe's key;
 *    - after a trace, a ray that hit a surface has gained the surface's
 *      albedo times the light of its probe's merged directions from the
 *      frame before, and nothing if the probe is new that frame;
 *    - the rays from the hits are added to the probes their keys name, in
 *      their own directions, in every cascade up to their own hit's, and
 *      tell those probes to stay;
 *    - a frame whose rays find no surface (misses, hits without a normal,
 *      distances that are not numbers) leaves nothing to bounce off.
 *    Some of it is also stated without the CPU version, which would share
 *    a mistake made in both: a hit's probe is in the level its distance
 *    from the camera gives and its cell holds the hit; the rays from hits
 *    spread evenly over the hit's side; a probe at a hit stays 10 frames.
 * 2. **Probes at hits outlive their rays by ten frames**, then go. Probes
 *    made afterwards in the slots they leave start without their light.
 * 3. **A pool too small for every hit's probe.** The screen's probes get
 *    their slots first, also when the view moves; the hits without a probe
 *    trace no ray.
 * 4. **A closed box whose every face glows and reflects**, with the real
 *    ray tracer. Each face emits `glow` and has the same albedo. Light then
 *    bounces without end, each bounce an albedo dimmer, and every point
 *    settles at `glow / (1 - albedo)`. The solver gets there a bounce at a
 *    time: the light a hit reflects is what its probe held the frame
 *    before. The screen shows a patch of every face: a hit only has a probe
 *    to reflect from where an earlier ray from the screen hit, and in a box
 *    every face sees the other five. With the bounce off, the same box must
 *    stay at `glow`. After a reset the bounce starts over, and a screen of
 *    another size neither breaks a frame nor ends the bounce.
 * 5. **A glowing ceiling over a reflecting floor, with black walls.** The
 *    ceiling is lit by the bounce alone, and not evenly: its pixels must
 *    match the same light worked out on the CPU through the method's 32
 *    directions, and read nothing with the bounce off. The page also
 *    reports how far that is from the light summed exactly (16 to 19%
 *    low: the method's coarseness in direction, not the bounce's).
 *
 * The real ray tracer of 4 and 5 is the GI platform's, through a
 * `SplitRcTechnique` on a platform of the page's own
 * (`rc-split-shared/platform.ts`), in whichever of its two paths the device
 * allows; the page writes the screen and runs the solver's frames itself.
 * Until pmndrs/gi#129 they traced with the stand-alone transport, which is
 * gone. The albedo the bounce uses is the one the platform packs into a
 * ray's result, 0.5 as 512 / 1023, so the box settles at 2.002 times the
 * glow, inside the limit.
 *
 * Correctness only, nothing timed.
 * `pnpm test:gpu --filter rc-split-bounce`
 */

import { SplitRcBounce } from '../../../../packages/radiance-cascades/src/bounce.ts';
import { hitRay, secondaryLight, secondaryProbeAt } from '../../../../packages/radiance-cascades/src/bounce-rule.ts';
import { cascadeOfDistance, decodeKey, keyOf, KEY_OFFSET, levelIndex, levelOf, parentCell } from '../../../../packages/radiance-cascades/src/cells.ts';
import { SplitRcDeposits } from '../../../../packages/radiance-cascades/src/deposits.ts';
import { binDirection, decodeDirection, type DirectionFrame, type Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';
import { ageRaysSeen } from '../../../../packages/radiance-cascades/src/history.ts';
import { SplitRcMerge } from '../../../../packages/radiance-cascades/src/merge.ts';
import type { Merged } from '../../../../packages/radiance-cascades/src/merge-rule.ts';
import { SplitRcProbes } from '../../../../packages/radiance-cascades/src/probes.ts';
import { SplitRcRays } from '../../../../packages/radiance-cascades/src/rays.ts';
import { polarResolution, probeSpacing } from '../../../../packages/radiance-cascades/src/settings.ts';
import type { SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { RESULT_BYTES, RESULT_FLOAT, unpackAlbedo } from '../../../../packages/radiance-cascades/src/transport.ts';
import { BIN_SUMS_BYTES, BIN_SUMS_FLOAT, MAX_RAY_RADIANCE, SECONDARY_PROBE_FRAMES } from '../../../../packages/radiance-cascades/src/wgsl/deposits.ts';
import { MERGED_BYTES, MERGED_FLOAT } from '../../../../packages/radiance-cascades/src/wgsl/merge.ts';
import { NO_RAY, RAY_BYTES, RAY_FLOAT, RAY_UNBOUNDED } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import type { SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { assert, runGpuTest } from '../../client.ts';
import { candidateBins } from '../rc-split-shared/bins.ts';
import { pageSecondaryLevelsCoarser, pageSettingsSummary, withPageSettings } from '../rc-split-shared/page-settings.ts';
import { FixtureTransport, type FixtureRule } from '../rc-split-shared/fixture.ts';
import { IDENTITY, PlatformSolver, rectangle, soupMesh } from '../rc-split-shared/platform.ts';
import { asFloats, countWhere, pixelProbes, readState, seenFrom, slotsByKey, TestScreen, toInteger, type Pixel, type StoreState } from '../rc-split-shared/probes.ts';
import { ShadedScreen } from '../rc-split-shared/shaded.ts';
import { readLanes } from '../rc-split-shared/lanes.ts';
import { Mismatches, readBuffer } from '../rc-split-shared/util.ts';

/** A colour as the platform takes it: linear RGB. */
type RGB = [number, number, number];

/**
 * One instance of a triangle soup with a material of its own, double-sided
 * as the scenes' answers assume, under a black sky: these boxes are closed.
 */
function addSurface(scene: SceneApi, positions: number[], material: { albedo: RGB; emissive: RGB }, label: string): void {
    const handle = scene.createMaterial({ albedo: material.albedo, emissive: material.emissive, emissiveIntensity: 1, doubleSided: true, label });
    scene.createInstance({ mesh: soupMesh(scene, positions, label), materials: [handle], transform: IDENTITY, label });
    scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
}

// ---------------------------------------------------------------------------
// 1 to 3. Each pass against the CPU version
// ---------------------------------------------------------------------------

interface Rig {
    device: GPUDevice;
    store: SplitRcProbes;
    rays: SplitRcRays;
    deposits: SplitRcDeposits;
    merge: SplitRcMerge;
    bounce: SplitRcBounce;
    fixture: FixtureTransport;
}

/** The frame's rays and what they found. */
interface Traced {
    /** `SplitRcRay` of every lane, as floats. */
    rays: Float32Array;
    /** Each lane's source: a pixel, a probe's key, or `NO_RAY`. */
    sources: Uint32Array;
    /** `SplitRcResult` of every lane, as floats and as words. */
    results: Float32Array;
    resultWords: Uint32Array;
}

/** What a frame leaves for the next one's bounce. */
interface Left {
    traced: Traced;
    /** Every value the merge stored, as floats. */
    merged: Float32Array;
    probes: StoreState;
}

const rayFloats = RAY_BYTES / 4;
const resultFloats = RESULT_BYTES / 4;
const mergedFloats = MERGED_BYTES / 4;
const sumFloats = BIN_SUMS_BYTES / 4;

async function readTraced(rig: Rig): Promise<Traced> {
    const buffers = rig.rays.buffers!;
    assert(buffers.rays, "the rig's rays should be in a buffer of their own");
    const [rays, lanes] = await Promise.all([readBuffer(rig.device, buffers.rays), readLanes(rig.device, buffers.lanes, rig.rays.placement)]);
    // The rays are a buffer of their own here, so the lanes' records hold none (lanes.rays is null).
    return { ...lanes, rays: new Float32Array(rays) };
}

/** A lane's hit, from its ray and result, or null when it has none with a surface. */
function hitOf(traced: Traced, lane: number): { position: Vec3; normal: Vec3; albedo: [number, number, number]; distance: number } | null {
    if (traced.sources[lane] === NO_RAY) return null;
    const result = lane * resultFloats;
    const distance = traced.results[result + RESULT_FLOAT.distance];
    const normal: Vec3 = [traced.results[result + RESULT_FLOAT.normal], traced.results[result + RESULT_FLOAT.normal + 1], traced.results[result + RESULT_FLOAT.normal + 2]];
    if (!(distance >= 0) || normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2 < 0.5) return null;
    const ray = lane * rayFloats;
    const position: Vec3 = [0, 1, 2].map((axis) => traced.rays[ray + RAY_FLOAT.origin + axis] + traced.rays[ray + RAY_FLOAT.direction + axis] * distance) as unknown as Vec3;
    return { position, normal, albedo: unpackAlbedo(traced.resultWords[result + RESULT_FLOAT.albedo]), distance };
}

const closeTo = (gpu: number, cpu: number, tolerance: number) => Math.abs(gpu - cpu) <= tolerance * Math.max(Math.abs(cpu), 1);

interface BounceStats {
    /** Lanes of last frame with a hit that has a surface. */
    hits: number;
    /** Hits left out of the comparison: within a rounding step of a level's edge or a cell face. */
    uncertainHits: number;
    /** Rays generated from hits. */
    hitRays: number;
    /** Rays (from hits and from pixels) that gained light from a second-bounce probe. */
    raysLit: number;
    /** Rays whose hit's probe was new that frame, so they gained nothing. */
    raysAtNewProbes: number;
    /** Of those, rays whose probe's slot still held another probe's merged light. */
    raysAtNewProbesInUsedSlots: number;
    /** First-cascade probes that hit rays were deposited into. */
    probesDepositedInto: number;
    /** The most first-cascade probes alive in a frame. */
    mostProbes: number;
    /** Rays from hits in the last two levels of detail, whose probes are in the last level. */
    hitRaysInTheLastLevel: number;
    /** Hits whose probe found no room in the pool, and so traced no ray. */
    hitsWithoutAProbe: number;
    /** Lanes whose ray of last frame found no surface: a miss, or a hit without a normal. */
    lanesWithoutASurface: number;
    /** Over the rays from hits: the sums of the cosine between ray and surface normal, and of its square. */
    cosineSum: number;
    cosineSquaredSum: number;
    /** Directions whose sums after the rays from hits were compared with the CPU's, and those left out as too close to a bin's edge. */
    binsCompared: number;
    uncertainBins: number;
}

function newStats(): BounceStats {
    return { hits: 0, uncertainHits: 0, hitRays: 0, raysLit: 0, raysAtNewProbes: 0, raysAtNewProbesInUsedSlots: 0, probesDepositedInto: 0, mostProbes: 0, hitRaysInTheLastLevel: 0, hitsWithoutAProbe: 0, lanesWithoutASurface: 0, cosineSum: 0, cosineSquaredSum: 0, binsCompared: 0, uncertainBins: 0 };
}

/**
 * Where a surface point's second-bounce probe is by the CPU, or 'uncertain'
 * when the GPU's 32-bit floats could put it in another level or cell.
 */
function probeOfPoint(rig: Rig, position: Vec3, normal: Vec3, camera: Vec3): { level: number; key: number } | null | 'uncertain' {
    const { settings } = rig.store;
    if (toInteger(levelIndex(settings, position, camera)) < 1e-3) return 'uncertain';
    const probe = secondaryProbeAt(settings, position, normal, camera);
    if (!probe) return null;
    const spacing = probeSpacing(settings, probe.level, 0);
    if (position.some((coordinate, axis) => toInteger((coordinate + normal[axis] * spacing * KEY_OFFSET) / spacing) < 0.002)) return 'uncertain';
    return probe;
}

/** Pass 2: every lane's ray of last frame replaced by a ray from its hit, and last frame's hits' probes present. */
function checkHitRays(what: string, rig: Rig, camera: Vec3, last: Left, rebuilt: StoreState, now: Traced, stats: BounceStats): void {
    const { settings } = rig.store;
    const slots = slotsByKey(rebuilt.cascades[0]);
    const wrong = new Mismatches();
    for (let lane = 0; lane < now.sources.length; lane++) {
        const hit = hitOf(last.traced, lane);
        const ray = lane * rayFloats;
        const reach = now.rays[ray + RAY_FLOAT.tMax];
        if (!hit) {
            if (last.traced.sources[lane] !== NO_RAY) stats.lanesWithoutASurface += 1;
            wrong.expect(now.sources[lane] === NO_RAY && reach === 0, () => `${what}: lane ${lane} had no hit, but got a ray (source ${now.sources[lane]})`);
            continue;
        }
        stats.hits += 1;
        const probe = probeOfPoint(rig, hit.position, hit.normal, camera);
        if (probe === 'uncertain') {
            stats.uncertainHits += 1;
            continue;
        }
        if (!probe) {
            wrong.expect(now.sources[lane] === NO_RAY && reach === 0, () => `${what}: lane ${lane}'s hit lies beyond the levels, but got a ray`);
            continue;
        }
        if (!slots.has(probe.key)) {
            // Only a pool without room may leave a hit without its probe. Its lane then traces nothing.
            stats.hitsWithoutAProbe += 1;
            wrong.expect(rebuilt.cascades[0].counters.unassigned > 0, () => `${what}: lane ${lane}'s hit at [${hit.position}] has no probe (level ${probe.level}, key ${probe.key}), though the pool had room`);
            wrong.expect(now.sources[lane] === NO_RAY && reach === 0, () => `${what}: lane ${lane}'s hit has no probe, but got a ray`);
            continue;
        }
        wrong.expect(now.sources[lane] === probe.key, () => `${what}: lane ${lane} carries ${now.sources[lane]}, its hit's probe has key ${probe.key}`);
        const expected = hitRay(settings, lane, rebuilt.frame, hit.position, hit.normal, levelOf(settings, hit.position, camera));
        const origin = [0, 1, 2].map((axis) => now.rays[ray + RAY_FLOAT.origin + axis]);
        const direction = [0, 1, 2].map((axis) => now.rays[ray + RAY_FLOAT.direction + axis]);
        wrong.expect(origin.every((value, axis) => closeTo(value, expected.origin[axis], 1e-5)), () => `${what}: lane ${lane} starts at [${origin}], expected [${expected.origin}]`);
        // 5e-5: Intel's D3D12 shaders are up to 3.1e-5 off in a component (DECISIONS 2026-12-01, #138).
        wrong.expect(direction.every((value, axis) => closeTo(value, expected.direction[axis], 5e-5)), () => `${what}: lane ${lane} points along [${direction}], expected [${expected.direction}]`);
        wrong.expect(now.rays[ray + RAY_FLOAT.tMin] === 0 && reach === Math.fround(RAY_UNBOUNDED), () => `${what}: lane ${lane} reaches from ${now.rays[ray + RAY_FLOAT.tMin]} to ${reach}`);

        // The same, stated without the CPU version. The probe is secondaryLevelsCoarser levels of detail
        // coarser than the hit's own distance from the camera gives, and its cell holds the point the hit
        // is keyed at.
        const distance = Math.max(...hit.position.map((coordinate, axis) => Math.abs(coordinate - camera[axis])));
        const coarser = settings.secondaryLevelsCoarser;
        const level = Math.min(Math.ceil(Math.max(Math.log2(distance / settings.levelDistance), 0)) + coarser, settings.levels - 1);
        const named = decodeKey(settings, now.sources[lane], camera, 0);
        const width = settings.spacing * 2 ** level;
        wrong.expect(named.level === level, () => `${what}: lane ${lane}'s probe is in level ${named.level}; its hit, ${distance} m from the camera, belongs ${coarser} coarser than its own: ${level}`);
        wrong.expect(
            hit.position.every((coordinate, axis) => Math.abs((named.cell[axis] + 0.5) * width - (coordinate + hit.normal[axis] * width * 0.25)) <= width * 0.501),
            () => `${what}: lane ${lane}'s probe cell [${named.cell}] of level ${named.level} does not hold its hit at [${hit.position}]`,
        );
        // And the ray leaves on the surface's side, a twentieth of the hit's own level's spacing off it.
        const cosine = direction.reduce((sum, value, axis) => sum + value * hit.normal[axis], 0);
        wrong.expect(cosine >= -1e-6, () => `${what}: lane ${lane}'s ray points into its surface (cosine ${cosine})`);
        const lift = origin.reduce((sum, value, axis) => sum + (value - hit.position[axis]) * hit.normal[axis], 0);
        const ownLevel = Math.ceil(Math.max(Math.log2(distance / settings.levelDistance), 0));
        wrong.expect(closeTo(lift, settings.spacing * 2 ** ownLevel * 0.05, 1e-3), () => `${what}: lane ${lane}'s ray starts ${lift} m off its surface`);
        if (level < Math.ceil(Math.max(Math.log2(distance / settings.levelDistance), 0)) + coarser) stats.hitRaysInTheLastLevel += 1;
        stats.cosineSum += cosine;
        stats.cosineSquaredSum += cosine * cosine;
        stats.hitRays += 1;
    }
    wrong.assertNone(`${what}: rays from last frame's hits`);
}

/** Pass 3: what a trace found, before and after the bounce's light was added. */
function checkLight(what: string, rig: Rig, camera: Vec3, before: Traced, after: Traced, mergedBefore: Float32Array, probes: StoreState, stats: BounceStats): void {
    const { settings, layout } = rig.store;
    const first = layout.cascades[0];
    const theta = polarResolution(settings, 0);
    const slots = slotsByKey(probes.cascades[0]);
    const wrong = new Mismatches();
    for (let lane = 0; lane < before.sources.length; lane++) {
        const base = lane * resultFloats;
        const unchanged = () => {
            for (let word = 0; word < resultFloats; word++) {
                wrong.expect(after.resultWords[base + word] === before.resultWords[base + word], () => `${what}: lane ${lane}'s result changed at word ${word}, though it should gain no light`);
            }
        };
        const hit = hitOf(before, lane);
        if (!hit || hit.albedo.every((channel) => channel === 0)) {
            unchanged();
            continue;
        }
        const probe = probeOfPoint(rig, hit.position, hit.normal, camera);
        if (probe === 'uncertain') continue;
        const slot = probe ? slots.get(probe.key) : undefined;
        if (slot === undefined) {
            unchanged();
            continue;
        }
        // The probe's merged light of the frame before: this frame's merge has not run yet.
        const merged: Merged[] = [];
        for (let bin = 0; bin < first.bins; bin++) {
            const value = (first.mergedOffset + slot * first.mergedValues + bin) * mergedFloats;
            merged.push(mergedBefore[value + MERGED_FLOAT.known] > 0 ? [mergedBefore[value], mergedBefore[value + 1], mergedBefore[value + 2]] : null);
        }
        if (probes.cascades[0].record(slot).born === probes.frame) {
            // A probe new this frame gives nothing, whatever its slot still holds.
            stats.raysAtNewProbes += 1;
            if (merged.some((light) => light && light.some((channel) => channel > 0))) stats.raysAtNewProbesInUsedSlots += 1;
            unchanged();
            continue;
        }
        const light = secondaryLight(merged, hit.normal, theta, settings.directionFrame);
        if (light.some((channel) => channel > 0)) stats.raysLit += 1;
        for (let channel = 0; channel < 3; channel++) {
            const expected = before.results[base + channel] + hit.albedo[channel] * light[channel];
            wrong.expect(closeTo(after.results[base + channel], expected, 1e-4), () => `${what}: lane ${lane}, channel ${channel}: ${after.results[base + channel]} after the bounce, expected ${before.results[base + channel]} + ${hit.albedo[channel]} x ${light[channel]}`);
        }
        for (let word = RESULT_FLOAT.distance; word < resultFloats; word++) {
            wrong.expect(after.resultWords[base + word] === before.resultWords[base + word], () => `${what}: lane ${lane}'s distance, normal or albedo changed`);
        }
    }
    wrong.assertNone(`${what}: the light added to rays that hit a surface`);
}

/** The deposit of the rays from hits: counted in the probes their keys name, in every cascade up to their own hit's, and those probes told to stay. */
function checkHitDeposit(what: string, rig: Rig, camera: Vec3, traced: Traced, before: StoreState, after: StoreState, sumsBefore: Float32Array, sumsAfter: Float32Array, stats: BounceStats): void {
    const { settings, layout } = rig.store;
    const { history } = rig.deposits;
    const frame = after.frame;
    const slots = after.cascades.map(slotsByKey);
    // Rays each probe should have got, by cascade and slot.
    const expected = layout.cascades.map(() => new Map<number, number>());
    // What the rays should add to every direction's sums, and the directions a ray was too close to the edge of.
    const added = new Float64Array(layout.bins * sumFloats);
    const uncertain = new Uint8Array(layout.bins);
    for (let lane = 0; lane < traced.sources.length; lane++) {
        const key = traced.sources[lane];
        if (key === NO_RAY) continue;
        const result = lane * resultFloats;
        const finite = [0, 1, 2, 3].every((word) => Number.isFinite(traced.results[result + word]));
        if (!finite) continue;
        const { cell: firstCell, level } = decodeKey(settings, key, camera, 0);
        const hitCascade = cascadeOfDistance(settings, level, traced.results[result + RESULT_FLOAT.distance]);
        const ray = lane * rayFloats + RAY_FLOAT.direction;
        const direction: Vec3 = [traced.rays[ray], traced.rays[ray + 1], traced.rays[ray + 2]];
        let cell = firstCell;
        for (let cascade = 0; cascade <= hitCascade; cascade++) {
            const slot = slots[cascade].get(keyOf(cell, level));
            cell = parentCell(cell);
            if (slot === undefined) continue;
            expected[cascade].set(slot, (expected[cascade].get(slot) ?? 0) + 1);
            const { binOffset, bins, theta } = layout.cascades[cascade];
            const candidates = candidateBins(direction, theta, settings.directionFrame);
            if (candidates.length > 1) for (const bin of candidates) uncertain[binOffset + slot * bins + bin] = 1;
            const sums = (binOffset + slot * bins + candidates[0]) * sumFloats;
            added[sums + BIN_SUMS_FLOAT.rays] += 1;
            if (cascade === hitCascade) {
                // The light the bounce added is part of what the ray carries.
                for (let channel = 0; channel < 3; channel++) added[sums + BIN_SUMS_FLOAT.radiance + channel] += Math.min(Math.max(traced.results[result + channel], 0), Math.fround(MAX_RAY_RADIANCE));
            } else {
                added[sums + BIN_SUMS_FLOAT.passed] += 1;
            }
        }
    }
    const wrong = new Mismatches();
    for (const [cascade, { capacity }] of layout.cascades.entries()) {
        for (let slot = 0; slot < capacity; slot++) {
            const record = after.cascades[cascade].record(slot);
            const earlier = before.cascades[cascade].record(slot);
            const rays = expected[cascade].get(slot) ?? 0;
            if (record.alive !== frame) {
                wrong.expect(rays === 0 && record.raysSeen === earlier.raysSeen, () => `${what}: cascade ${cascade}, slot ${slot} holds no probe, but its rays seen changed`);
                continue;
            }
            // 'before' was read after the history aged, so only the rays are added. A new probe starts at 0.
            const seen = (record.born === frame ? ageRaysSeen(null, history) : earlier.raysSeen) + rays;
            wrong.expect(closeTo(record.raysSeen, seen, 2e-6), () => `${what}: cascade ${cascade}, slot ${slot} has seen ${record.raysSeen} rays, expected ${seen} (${rays} from hits)`);
            if (cascade !== 0) continue;
            // A probe a hit ray was deposited into stays ten frames, counting this one.
            const expiry = rays > 0 ? frame + SECONDARY_PROBE_FRAMES - 1 : earlier.expiry;
            wrong.expect(record.expiry === expiry, () => `${what}: first-cascade slot ${slot} stays until frame ${record.expiry}, expected ${expiry} (${rays} rays from hits)`);
            if (rays > 0) stats.probesDepositedInto += 1;
        }
    }
    // 'sumsBefore' was read after the history aged too: every direction holds what it did, plus its rays.
    for (let bin = 0; bin < layout.bins; bin++) {
        if (uncertain[bin]) {
            stats.uncertainBins += 1;
            continue;
        }
        stats.binsCompared += 1;
        for (let float = 0; float < sumFloats; float++) {
            const value = bin * sumFloats + float;
            const cpu = sumsBefore[value] + added[value];
            wrong.expect(added[value] === 0 ? sumsAfter[value] === sumsBefore[value] : closeTo(sumsAfter[value], cpu, 1e-5), () => `${what}: direction ${bin}, float ${float} of its sums: ${sumsAfter[value]} after the rays from hits, expected ${sumsBefore[value]} + ${added[value]}`);
        }
    }
    wrong.assertNone(`${what}: the deposit of the rays from hits`);
}

/**
 * A frame, a pass at a time, with every pass checked. `last` is what the
 * frame before left, or null when the ray buffers hold no hits to bounce off.
 */
async function stagedFrame(rig: Rig, screen: TestScreen, pixels: readonly Pixel[], camera: Vec3, rule: FixtureRule, last: Left | null, stats: BounceStats): Promise<Left> {
    const { device, store, rays, deposits, merge, bounce, fixture } = rig;
    const submit = (encode: (encoder: GPUCommandEncoder) => void) => {
        const encoder = device.createCommandEncoder();
        encode(encoder);
        device.queue.submit([encoder.finish()]);
    };
    screen.write(pixels);
    fixture.set(rule);
    submit((encoder) => {
        store.rebuild(encoder, screen.screen, camera, last ? (pass) => bounce.requestProbes(pass) : undefined);
        deposits.startFrame(encoder);
        if (last) bounce.generateRays(encoder);
    });
    fixture.beginFrame();
    const rebuilt = await readState(device, store);
    const what = `frame ${rebuilt.frame}`;
    if (last) {
        checkHitRays(what, rig, camera, last, rebuilt, await readTraced(rig), stats);
        submit((encoder) => deposits.trace(encoder, fixture));
        const found = await readTraced(rig);
        submit((encoder) => bounce.addLight(encoder));
        const lit = await readTraced(rig);
        checkLight(`${what}, rays from hits`, rig, camera, found, lit, last.merged, rebuilt, stats);
        const sumsBefore = new Float32Array(await readBuffer(device, deposits.binSums));
        submit((encoder) => deposits.depositHits(encoder));
        checkHitDeposit(what, rig, camera, lit, rebuilt, await readState(device, store), sumsBefore, new Float32Array(await readBuffer(device, deposits.binSums)), stats);
    }
    submit((encoder) => {
        rays.generate(encoder, screen.screen);
        deposits.trace(encoder, fixture);
    });
    const found = await readTraced(rig);
    submit((encoder) => bounce.addLight(encoder));
    const lit = await readTraced(rig);
    checkLight(`${what}, rays from pixels`, rig, camera, found, lit, last ? last.merged : new Float32Array(merge.merged.size / 4), rebuilt, stats);
    submit((encoder) => {
        deposits.deposit(encoder, screen.screen);
        merge.merge(encoder);
    });
    const probes = await readState(device, store);
    stats.mostProbes = Math.max(stats.mostProbes, probes.cascades[0].counters.probes);
    return { traced: lit, merged: new Float32Array(await readBuffer(device, merge.merged)), probes };
}

/** First-cascade probes the floor scene's screen needs. */
const SCREEN_PROBES = 144;
/**
 * First-cascade probes at the floor scene's hits, by how many levels of detail coarser than its hits
 * they are (`VITE_SPLIT_RC_SECONDARY_LEVELS_COARSER`): the most alive in a frame less the screen's,
 * Apple M5 Pro. One level finer, the cells are half as wide and there are eight times as many.
 */
const HIT_PROBES_BY_LEVELS_COARSER: Readonly<Record<number, number>> = { 1: 520, 2: 64 };
const HIT_PROBES = HIT_PROBES_BY_LEVELS_COARSER[pageSecondaryLevelsCoarser()];
if (HIT_PROBES === undefined) throw new Error(`rc-split-bounce knows its scene's probes at hits only for bounce probes 1 or 2 levels coarser, not ${pageSecondaryLevelsCoarser()}`);
/** First-cascade probes the pass checks' pool holds: the scene's, and half as many again as it has at hits (240 at the default). */
const POOL = SCREEN_PROBES + HIT_PROBES + HIT_PROBES / 2;
/** A pool with room for the screen's probes and half of those at its hits (176 at the default). */
const SMALL_POOL = SCREEN_PROBES + HIT_PROBES / 2;

async function createRig(device: GPUDevice, maxProbes: number): Promise<Rig> {
    // One level of detail more than the bounce probes are coarser (three at the default two): a hit more
    // than a metre from the camera is in the second, and has no level that much coarser to put its probe
    // in. It takes the last. So the scene reaches the last level at every coarseness from 1 up.
    const levels = 1 + pageSecondaryLevelsCoarser();
    const store = await SplitRcProbes.create(device, withPageSettings({ spacing: 0.125, levelDistance: 1, levels, blendingRadius: 1.25, maxProbes }));
    const rays = await SplitRcRays.create(device, store);
    const deposits = await SplitRcDeposits.create(device, store, rays);
    const merge = await SplitRcMerge.create(device, store, deposits);
    const bounce = await SplitRcBounce.create(device, store, rays, merge);
    const fixture = await FixtureTransport.create(device, store.settings);
    return { device, store, rays, deposits, merge, bounce, fixture };
}

function disposeRig(rig: Rig): void {
    rig.fixture.dispose();
    rig.bounce.dispose();
    rig.merge.dispose();
    rig.deposits.dispose();
    rig.rays.dispose();
    rig.store.dispose();
}

/**
 * A floor of 12 x 12 first-cascade cells, a pixel every quarter cell, seen
 * from 0.3 m above its middle. `shiftCells` moves floor and camera that many
 * cells along x.
 */
function floorScene(rig: Rig, screen: TestScreen, shiftCells = 0): { pixels: Pixel[]; camera: Vec3 } {
    const { settings } = rig.store;
    const shift = shiftCells * settings.spacing;
    const surfaces: Pixel[] = [];
    for (let index = 0; index < screen.width * screen.height; index++) {
        surfaces.push({ position: asFloats([3 + shift + ((index % screen.width) + 0.5) * settings.spacing * 0.25, settings.spacing * 0.1, -5 + (Math.floor(index / screen.width) + 0.5) * settings.spacing * 0.25]), normal: [0, 1, 0] });
    }
    const camera = asFloats([3.75 + shift, 0.3, -4.25]);
    return { pixels: seenFrom(settings, surfaces, camera), camera };
}

/** Every ray hits a surface 0.9 m away that faces it, lit differently from each direction and each frame. */
function surfacesRule(frame: number, missesUpward = false): FixtureRule {
    return { kind: 'surfaces', base: 1, towards: [0.3 * Math.cos(frame), 0.5, 0.2 * Math.sin(frame)], distance: 0.9, albedo: [0.5, 0.25, 0.75], missesUpward };
}

/** Cells the small-pool scene moves its floor and camera by after the first frame. */
const SHIFT_CELLS = 2;

/**
 * A pool too small for every hit's probe. The hits without one trace no
 * ray, the others bounce as ever, and the screen's own probes come first:
 * when the view moves, its new probes all get slots, and the probes at hits
 * share what is left.
 */
async function smallPoolChecks(device: GPUDevice) {
    const rig = await createRig(device, SMALL_POOL);
    const screen = new TestScreen(device, 48, 48);
    const { settings } = rig.store;
    try {
        const stats = newStats();
        const first = floorScene(rig, screen);
        let last: Left | null = await stagedFrame(rig, screen, first.pixels, first.camera, surfacesRule(1), null, stats);
        const free = SMALL_POOL - last.probes.cascades[0].counters.probes;

        // The view moves by two cells: 24 new probes for the screen, in the same frame as the first
        // frame's hits ask for theirs. There are slots for the screen's and for a few of the hits'.
        const moved = floorScene(rig, screen, SHIFT_CELLS);
        last = await stagedFrame(rig, screen, moved.pixels, moved.camera, surfacesRule(2), last, stats);
        const slots = slotsByKey(last.probes.cascades[0]);
        const wanted = pixelProbes(settings, moved.pixels, moved.camera);
        const withoutASlot = countWhere(wanted.keys(), (key) => !slots.has(key));
        const { unassigned } = last.probes.cascades[0].counters;
        let born = 0;
        for (let slot = 0; slot < SMALL_POOL; slot++) {
            const record = last.probes.cascades[0].record(slot);
            if (record.alive === last.probes.frame && record.born === last.probes.frame) born += 1;
        }
        assert(born === free && unassigned > 0, `the moved frame should use up the ${free} free slots and leave probes without one: ${born} born, ${unassigned} without`);
        assert(wanted.size >= SCREEN_PROBES && withoutASlot === 0, `${withoutASlot} of the screen's ${wanted.size} probes got no slot, while probes at hits did`);
        assert(stats.hitsWithoutAProbe > 0, 'some hits should have been left without a probe in the moved frame');

        for (let frame = 3; frame <= 6; frame++) last = await stagedFrame(rig, screen, moved.pixels, moved.camera, surfacesRule(frame), last, stats);
        assert(stats.hitsWithoutAProbe > 500 && stats.hitRays > 500 && stats.raysLit > 100, `some hits should be left without a probe, and the others bounce: ${JSON.stringify(stats)}`);
        return { pool: SMALL_POOL, freeBeforeTheMove: free, screenProbes: wanted.size, bornInTheMovedFrame: born, hitsWithoutAProbe: stats.hitsWithoutAProbe, hitRays: stats.hitRays, raysLit: stats.raysLit };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

async function passChecks(device: GPUDevice) {
    // The pool is only a little larger than the scene needs (144 probes for the screen and 64 at its
    // hits at the default level, HIT_PROBES_BY_LEVELS_COARSER), so that when the screen comes back after the dark frames, most new probes must take a slot
    // an earlier probe left its merged light in. Which free slot a new probe gets is up to the GPU.
    // Chandra's number (`secondary_lifetime`, rc.rs:52), written out here so that changing ours fails.
    assert(SECONDARY_PROBE_FRAMES === 10, `a probe at a hit should stay 10 frames, the solver says ${SECONDARY_PROBE_FRAMES}`);
    const rig = await createRig(device, POOL);
    const { store } = rig;
    const screen = new TestScreen(device, 48, 48);
    try {
        const { pixels, camera } = floorScene(rig, screen);
        const rule = surfacesRule;

        const stats = newStats();
        let last: Left | null = null;
        let pixelProbes = 0;
        for (let frame = 1; frame <= 5; frame++) {
            last = await stagedFrame(rig, screen, pixels, camera, rule(frame), last, stats);
            // The first frame has no hits to bounce off yet: its probes are the screen's alone.
            if (frame === 1) pixelProbes = last.probes.cascades[0].counters.probes;
        }
        assert(last, 'no frames ran');
        assert(stats.hitsWithoutAProbe === 0 && stats.lanesWithoutASurface === 0, `every ray should have hit a surface whose probe had room: ${JSON.stringify(stats)}`);
        assert(stats.binsCompared > 0 && stats.uncertainBins < stats.binsCompared * 0.01, `${stats.uncertainBins} directions were too close to a bin's edge to compare, ${stats.binsCompared} were compared`);

        // A frame whose rays find no surface: some miss, the others hit something without a normal.
        // The frame after it has nothing to bounce off, and the one after that bounces again.
        last = await stagedFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 7 }, last, stats);
        const hitRaysBefore = stats.hitRays;
        last = await stagedFrame(rig, screen, pixels, camera, rule(6), last, stats);
        assert(stats.hitRays === hitRaysBefore && stats.lanesWithoutASurface > 2000, `a frame without surfaces should leave no ray to bounce: ${JSON.stringify(stats)}`);
        last = await stagedFrame(rig, screen, pixels, camera, rule(7), last, stats);
        assert(stats.hitRays > hitRaysBefore, 'the bounce should start again after a frame without surfaces');

        // A frame in which the rays that point upward miss and the rays along +x come back with a
        // distance that is not a number, though their results carry a normal and an albedo all the
        // same: neither is a surface, whatever else its result says.
        const withoutASurface = stats.lanesWithoutASurface;
        last = await stagedFrame(rig, screen, pixels, camera, rule(8, true), last, stats);
        last = await stagedFrame(rig, screen, pixels, camera, rule(9), last, stats);
        assert(stats.lanesWithoutASurface > withoutASurface + 400, `some rays should have missed, or hit nowhere, with a normal in their result: ${stats.lanesWithoutASurface - withoutASurface} did`);
        // Directions spread evenly over a hemisphere have a mean cosine of 1/2 with the normal, and a mean square of 1/3.
        const meanCosine = stats.cosineSum / stats.hitRays;
        const meanSquare = stats.cosineSquaredSum / stats.hitRays;
        assert(Math.abs(meanCosine - 1 / 2) < 0.02 && Math.abs(meanSquare - 1 / 3) < 0.02, `the rays from hits should spread evenly over the hit's side: mean cosine ${meanCosine}, mean square ${meanSquare}`);
        assert(stats.hitRaysInTheLastLevel > 500 && stats.hitRaysInTheLastLevel < stats.hitRays * 0.9, `some hits, not all, should lie where no level that much coarser exists: ${stats.hitRaysInTheLastLevel} of ${stats.hitRays}`);
        assert(stats.hitRays > 5000 && stats.raysLit > 500 && stats.probesDepositedInto > 100, `the frames should bounce plenty: ${JSON.stringify(stats)}`);
        assert(stats.uncertainHits < stats.hits * 0.03, `${stats.uncertainHits} of ${stats.hits} hits were too close to a boundary to compare`);
        // The probes at the hits are secondaryLevelsCoarser levels coarser than the floor's own, which is in
        // the first level: none lie between.
        const coarser = store.settings.secondaryLevelsCoarser;
        const levels = new Set<number>();
        for (let slot = 0; slot < store.layout.cascades[0].capacity; slot++) {
            const record = last.probes.cascades[0].record(slot);
            if (record.alive === last.probes.frame) levels.add(record.level);
        }
        const between = [...levels].filter((level) => level > 0 && level < coarser);
        assert(levels.has(0) && levels.has(coarser) && between.length === 0, `the first cascade should hold the floor's level 0 and the hits' level ${coarser} and up, it holds levels ${[...levels].sort()}`);

        // ---- 2. the screen goes dark: the probes at the hits outlive their rays ----
        const empty: Pixel[] = [];
        const alive: number[] = [];
        // What the first dark frame leaves: it still bounces off the last lit frame's hits; after it no ray is left.
        let firstDark: StoreState | null = null;
        for (let frame = 0; frame < SECONDARY_PROBE_FRAMES + 2; frame++) {
            last = await stagedFrame(rig, screen, empty, camera, rule(frame), last, stats);
            firstDark ??= last.probes;
            alive.push(last.probes.cascades[0].counters.probes);
        }
        // Each probe stays until the frame its record says, and no longer: ten frames, counting the
        // one of its last ray. Nearly all had rays on the first dark frame; a few had their last a frame before.
        const expiries: number[] = [];
        for (let slot = 0; slot < store.layout.cascades[0].capacity; slot++) {
            const record = firstDark!.cascades[0].record(slot);
            if (record.alive === firstDark!.frame) expiries.push(record.expiry);
        }
        const lastFrameKept = firstDark!.frame + SECONDARY_PROBE_FRAMES - 1;
        const expected = alive.map((_, dark) => expiries.filter((expiry) => expiry >= firstDark!.frame + dark).length);
        // Level 2's cells are half a metre wide, so the hits, all 0.9 m from the floor patch, fall in a few dozen.
        assert(expiries.length >= 30, `only ${expiries.length} probes at hits were alive when the screen went dark`);
        assert(Math.max(...expiries) === lastFrameKept && expiries.filter((expiry) => expiry === lastFrameKept).length > expiries.length * 0.8, `the probes at hits should mostly stay until frame ${lastFrameKept}, they stay until ${expiries}`);
        assert(alive.every((count, dark) => count === expected[dark]) && alive[SECONDARY_PROBE_FRAMES - 1] > 0 && alive[SECONDARY_PROBE_FRAMES] === 0, `probes at hits per dark frame: ${alive}; expected ${expected}`);

        // The screen comes back. New probes take the slots the old ones left, which still hold their
        // merged light, and must reflect none of it in their first frame.
        const beforeReturn = stats.raysAtNewProbesInUsedSlots;
        for (let frame = 1; frame <= 3; frame++) last = await stagedFrame(rig, screen, pixels, camera, rule(frame + 20), last, stats);
        // Twice the probes alive, less the pool, is the least number of them in a slot used before.
        assert(2 * stats.mostProbes - POOL > pixelProbes, `the pool of ${POOL} is too large to force the probes at hits (${stats.mostProbes} probes alive, ${pixelProbes} of them the screen's) into used slots`);
        assert(stats.raysAtNewProbesInUsedSlots > beforeReturn, `no ray hit a new probe whose slot still held old light: ${JSON.stringify(stats)}`);
        return { ...stats, meanCosine, meanSquare, pixelProbes, pool: POOL, probesAtHitsPerDarkFrame: alive };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// 4. A closed box whose every face glows and reflects
// ---------------------------------------------------------------------------

/** The box: 3 m x 2 m x 3 m around the origin's column. */
const LOW: Vec3 = [-1.5, 0, -1.5];
const SIZE: Vec3 = [3, 2, 3];

/** The six faces: a corner, two edges, and the normal that points into the box. */
const FACES: { corner: Vec3; edgeA: Vec3; edgeB: Vec3; normal: Vec3 }[] = [
    { corner: LOW, edgeA: [SIZE[0], 0, 0], edgeB: [0, 0, SIZE[2]], normal: [0, 1, 0] },
    { corner: [LOW[0], SIZE[1], LOW[2]], edgeA: [SIZE[0], 0, 0], edgeB: [0, 0, SIZE[2]], normal: [0, -1, 0] },
    { corner: LOW, edgeA: [SIZE[0], 0, 0], edgeB: [0, SIZE[1], 0], normal: [0, 0, 1] },
    { corner: [LOW[0], 0, LOW[2] + SIZE[2]], edgeA: [SIZE[0], 0, 0], edgeB: [0, SIZE[1], 0], normal: [0, 0, -1] },
    { corner: LOW, edgeA: [0, 0, SIZE[2]], edgeB: [0, SIZE[1], 0], normal: [1, 0, 0] },
    { corner: [LOW[0] + SIZE[0], 0, LOW[2]], edgeA: [0, 0, SIZE[2]], edgeB: [0, SIZE[1], 0], normal: [-1, 0, 0] },
];

/** A screen of 48 x 48 pixels: a patch of 24 x 16 pixels in the middle of each face, 3 cm apart. */
function boxPixels(): Pixel[] {
    const pixels: Pixel[] = [];
    for (const { corner, edgeA, edgeB, normal } of FACES) {
        const lengthA = Math.hypot(...edgeA);
        const lengthB = Math.hypot(...edgeB);
        for (let b = 0; b < 16; b++) {
            for (let a = 0; a < 24; a++) {
                // Off the middle by a little, so no pixel sits on a cell face.
                const alongA = 0.5 + ((a - 11.5) * 0.03 + 0.011) / lengthA;
                const alongB = 0.5 + ((b - 7.5) * 0.03 + 0.007) / lengthB;
                pixels.push({
                    position: asFloats([0, 1, 2].map((axis) => corner[axis] + edgeA[axis] * alongA + edgeB[axis] * alongB)),
                    normal,
                });
            }
        }
    }
    return pixels;
}

/**
 * Frames until the light has bounced often enough: each bounce is half as
 * bright, and arrives some twenty frames after the one before, as the
 * directions of the probes at the hits fill. Measured: 1.70 times the glow
 * after 20 frames, 1.99 after 160, and no further change from frame 320 on.
 */
const FRAMES = 480;

/**
 * How far a pixel may be from the box's settled light, as a share of it.
 * Settled, the pixels read 2.0003 times the glow. An albedo a quarter of a
 * percent off would move that by half a percent.
 */
const BOUNCE_TOLERANCE = 0.005;

/** How far a pixel may be from the glow with the bounce off: only rounding is in the way. */
const FLAT_TOLERANCE = 2e-3;

async function boxChecks(device: GPUDevice, secondBounce: boolean) {
    const glow: RGB = [0.4, 0.2, 0.1];
    const albedo = 0.5;
    // A short history, so each bounce settles within a few frames.
    const settings: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 8192, decay: 0.7, secondBounce };
    const rig = await PlatformSolver.create(device, settings, (scene) => {
        addSurface(scene, FACES.flatMap(({ corner, edgeA, edgeB }) => rectangle(corner, edgeA, edgeB)), { albedo: [albedo, albedo, albedo], emissive: glow }, 'box');
    });
    const solver = rig.solver;
    const screen = new ShadedScreen(device, 48, 48);
    try {
        const pixels = boxPixels();
        const camera = asFloats([0.02, 1.03, 0.04]);
        screen.inputs.write(pixels);
        const settled = secondBounce ? 1 / (1 - albedo) : 1;
        /** The mean and the extremes of every pixel's green over the glow's green: 1 is the glow alone. */
        const measure = (shaded: Float32Array) => {
            let sum = 0;
            let least = Infinity;
            let most = 0;
            pixels.forEach((_, pixel) => {
                assert(shaded[pixel * 4 + 3] === 1, `pixel ${pixel} has no known irradiance`);
                const ratio = shaded[pixel * 4 + 1] / Math.PI / glow[1];
                sum += ratio;
                least = Math.min(least, ratio);
                most = Math.max(most, ratio);
            });
            return { mean: sum / pixels.length, least, most };
        };
        const history: number[] = [];
        const encodeFrame = () => {
            const encoder = device.createCommandEncoder();
            rig.encode(encoder, { screen: screen.inputs.screen, camera, shaded: screen.view });
            device.queue.submit([encoder.finish()]);
        };
        const probeCounts = async () => (await solver.readStats()).cascades.map(({ probes }) => probes);
        encodeFrame();
        // The first frame has no hits to bounce off: its probes are the screen's alone.
        const screenProbes = await probeCounts();
        for (let frame = 2; frame <= FRAMES; frame++) {
            encodeFrame();
            if (frame % 20 === 0) history.push(measure(await screen.read()).mean);
        }
        const shaded = await screen.read();
        const result = measure(shaded);
        const tolerance = secondBounce ? BOUNCE_TOLERANCE : FLAT_TOLERANCE;
        const what = secondBounce ? 'with the second bounce' : 'without the second bounce';
        assert(
            Math.abs(result.least / settled - 1) < tolerance && Math.abs(result.most / settled - 1) < tolerance,
            `${what}: pixels are ${result.least.toFixed(3)} to ${result.most.toFixed(3)} times the glow, expected ${settled.toFixed(3)}`,
        );
        // All three colours settle alike: the bounce has the albedo's colour, here grey.
        for (let pixel = 0; pixel < pixels.length; pixel += 97) {
            for (let channel = 0; channel < 3; channel++) {
                const ratio = shaded[pixel * 4 + channel] / Math.PI / glow[channel];
                assert(Math.abs(ratio / settled - 1) < tolerance, `${what}: pixel ${pixel}, channel ${channel} is ${ratio} times the glow`);
            }
        }
        const stats = await solver.readStats();
        const probes = stats.cascades.map(({ probes }) => probes);
        assert(secondBounce ? probes[0] > screenProbes[0] : probes[0] === screenProbes[0], `${what}: ${probes[0]} first-cascade probes, ${screenProbes[0]} of them the screen's`);

        // A reset forgets last frame's hits too: the frame after it is a first frame again.
        solver.reset();
        encodeFrame();
        const afterReset = await probeCounts();
        assert(afterReset.every((count, cascade) => count === screenProbes[cascade]), `${what}: the frame after a reset holds ${afterReset} probes, a first frame ${screenProbes}`);

        // A screen of another size replaces the ray buffers, and last frame's hits with them: the
        // frame it arrives in must not bounce off buffers that are gone, and the bounce goes on after it.
        encodeFrame();
        const smaller = new ShadedScreen(device, 40, 40);
        try {
            smaller.inputs.write(pixels.slice(0, 40 * 40));
            device.pushErrorScope('validation');
            for (let frame = 0; frame < 40; frame++) {
                const encoder = device.createCommandEncoder();
                rig.encode(encoder, { screen: smaller.inputs.screen, camera, shaded: smaller.view });
                device.queue.submit([encoder.finish()]);
            }
            const shadedSmaller = await smaller.read();
            const error = await device.popErrorScope();
            assert(!error, `${what}: frames on a screen of another size raised: ${error?.message}`);
            // Enough of the bounce is back after 40 frames to tell it from none.
            const ratio = shadedSmaller[1] / Math.PI / glow[1];
            assert(secondBounce ? ratio > 1.5 : Math.abs(ratio - 1) < FLAT_TOLERANCE, `${what}: on the smaller screen the first pixel is ${ratio} times the glow`);
        } finally {
            smaller.destroy();
        }
        return { tracePath: rig.tracePath, settledAt: settled, ...result, meanEvery20Frames: history, probes, screenProbes, unassigned: stats.cascades.map(({ unassigned }) => unassigned) };
    } finally {
        screen.destroy();
        rig.dispose();
    }
}

// ---------------------------------------------------------------------------
// 5. A glowing ceiling over a reflecting floor
// ---------------------------------------------------------------------------

/** The ceiling's glow, the floor's albedo, and the frames the light is given to settle. */
const CEILING_GLOW: RGB = [0.9, 0.6, 0.3];
const FLOOR_ALBEDO = 0.75;
const CEILING_FRAMES = 200;
/**
 * How far the ceiling's pixels may be from the method's answer
 * (`ceilingAnswerOfTheMethod`), as a share of it: the worst pixel, and the
 * mean over all of them.
 *
 * The solver is not expected to match exactly. The floor's probes are 25 cm
 * apart and one is read for a whole hit, their far cascades are metres
 * apart, the floor's light falls by half from its middle to its corners,
 * and the pixel's own light goes through the 6 x 6 map, which the answer
 * leaves out. Over 17 runs on the M5 Pro the worst pixel of the middle was
 * 4.7 to 6.5% off and the mean 2.6 to 3.0%; averaging frames does not
 * change either, so it is a steady offset and not flicker. A hit that
 * reflected what is above some other place, or rays from hits bunched in a
 * cone, would be tens of percent off.
 */
const CEILING_TOLERANCE = 0.08;
const CEILING_MEAN_TOLERANCE = 0.04;

/**
 * Pixels from the patch's edge that are left out of the comparison. A
 * pixel at the edge of what the screen shows has coarser probes on one side
 * only, and its light leans towards the middle's (NOTES, step 1.7).
 */
const CEILING_RIM = 12;

/** Steps along each side of the floor and of the ceiling in the exact answer's sums. */
const QUADRATURE = 60;

/**
 * The light a point of the ceiling gets back from the floor, as a share of
 * the ceiling's glow, summed over the surfaces directly: the floor reflects
 * `albedo` times the cosine-weighted average of what it sees, which is the
 * glow times the share of each floor point's view that the ceiling fills;
 * the walls are black. Between two parallel faces `height` apart, an area
 * `dA` at distance `r` fills `height² / (π r⁴) dA` of a point's
 * cosine-weighted view.
 */
function ceilingAnswer(points: readonly Vec3[]): number[] {
    const height = SIZE[1];
    const step = [SIZE[0] / QUADRATURE, SIZE[2] / QUADRATURE];
    const area = step[0] * step[1];
    const at = (index: number, axis: 0 | 1) => (axis === 0 ? LOW[0] : LOW[2]) + (index + 0.5) * step[axis];
    const viewShare = (dx: number, dz: number) => (height * height) / (Math.PI * (dx * dx + dz * dz + height * height) ** 2) * area;
    // How much of each floor point's view the ceiling fills.
    const floorSees = new Float64Array(QUADRATURE * QUADRATURE);
    for (let fz = 0; fz < QUADRATURE; fz++) {
        for (let fx = 0; fx < QUADRATURE; fx++) {
            let share = 0;
            for (let cz = 0; cz < QUADRATURE; cz++) for (let cx = 0; cx < QUADRATURE; cx++) share += viewShare(at(cx, 0) - at(fx, 0), at(cz, 1) - at(fz, 1));
            floorSees[fz * QUADRATURE + fx] = share;
        }
    }
    return points.map((point) => {
        let light = 0;
        for (let fz = 0; fz < QUADRATURE; fz++) for (let fx = 0; fx < QUADRATURE; fx++) light += viewShare(at(fx, 0) - point[0], at(fz, 1) - point[2]) * FLOOR_ALBEDO * floorSees[fz * QUADRATURE + fx];
        return light;
    });
}

/** Points along each side of the floor where the method's answer works out the floor's light, and steps along each side of a direction's patch of the sphere. */
const FLOOR_POINTS = 31;
const PATCH_STEPS = 10;

/**
 * What a probe with the first cascade's 32 directions makes of the light
 * around a surface: each direction holds the average light over its patch
 * of the sphere, and the patches on the surface's side are averaged with
 * the cosine of their middles (section 6). `lightFrom` is the light arriving
 * from a direction.
 */
function averageOverDirections(normal: Vec3, theta: number, frame: DirectionFrame, lightFrom: (direction: Vec3) => number): number {
    let sum = 0;
    let cosines = 0;
    for (let bin = 0; bin < 2 * theta * theta; bin++) {
        const cosine = binDirection(bin, theta, frame).reduce((total, value, axis) => total + value * normal[axis], 0);
        if (cosine <= 0) continue;
        const column = bin % (2 * theta);
        const row = Math.floor(bin / (2 * theta));
        let light = 0;
        for (let i = 0; i < PATCH_STEPS; i++) {
            for (let j = 0; j < PATCH_STEPS; j++) light += lightFrom(decodeDirection([(column + (i + 0.5) / PATCH_STEPS) / (2 * theta), (row + (j + 0.5) / PATCH_STEPS) / theta], frame));
        }
        sum += (cosine * light) / (PATCH_STEPS * PATCH_STEPS);
        cosines += cosine;
    }
    return sum / cosines;
}

/**
 * The same light as `ceilingAnswer`, as the method sees it: through 32
 * directions at the floor and 32 at the ceiling, with nothing else of the
 * solver in it. Light that comes from a narrow part of the sky, as the
 * ceiling's does at the floor, reads low this way: a patch's light is
 * weighed by the cosine of its middle, wherever in the patch the light is.
 */
function ceilingAnswerOfTheMethod(points: readonly Vec3[], theta: number, frame: DirectionFrame): number[] {
    const height = SIZE[1];
    const inside = (x: number, z: number) => x >= LOW[0] && x <= LOW[0] + SIZE[0] && z >= LOW[2] && z <= LOW[2] + SIZE[2];
    const floorAt = (index: number, axis: 0 | 2) => LOW[axis] + (index / (FLOOR_POINTS - 1)) * SIZE[axis];
    // The share of the glow each floor point reflects.
    const reflected = new Float64Array(FLOOR_POINTS * FLOOR_POINTS);
    for (let iz = 0; iz < FLOOR_POINTS; iz++) {
        for (let ix = 0; ix < FLOOR_POINTS; ix++) {
            const x = floorAt(ix, 0);
            const z = floorAt(iz, 2);
            reflected[iz * FLOOR_POINTS + ix] = FLOOR_ALBEDO * averageOverDirections([0, 1, 0], theta, frame, (direction) => (direction[1] > 0 && inside(x + (direction[0] * height) / direction[1], z + (direction[2] * height) / direction[1]) ? 1 : 0));
        }
    }
    const reflectedAt = (x: number, z: number) => {
        const fx = ((x - LOW[0]) / SIZE[0]) * (FLOOR_POINTS - 1);
        const fz = ((z - LOW[2]) / SIZE[2]) * (FLOOR_POINTS - 1);
        const ix = Math.min(Math.floor(fx), FLOOR_POINTS - 2);
        const iz = Math.min(Math.floor(fz), FLOOR_POINTS - 2);
        const at = (dx: number, dz: number) => reflected[(iz + dz) * FLOOR_POINTS + ix + dx];
        const alongX = fx - ix;
        const alongZ = fz - iz;
        return (at(0, 0) * (1 - alongX) + at(1, 0) * alongX) * (1 - alongZ) + (at(0, 1) * (1 - alongX) + at(1, 1) * alongX) * alongZ;
    };
    return points.map((point) =>
        averageOverDirections([0, -1, 0], theta, frame, (direction) => {
            if (direction[1] >= 0) return 0;
            const x = point[0] - (direction[0] * height) / direction[1];
            const z = point[2] - (direction[2] * height) / direction[1];
            return inside(x, z) ? reflectedAt(x, z) : 0;
        }),
    );
}

/**
 * The same box with only its ceiling glowing and only its floor reflecting:
 * every path of light is ceiling, floor, ceiling, so the ceiling is lit by
 * the bounce alone and the answer can be summed exactly. Unlike the glowing
 * box, this one is not the same everywhere: the floor's light falls off
 * towards its edges, and a hit must reflect what is above it, not what is
 * above somewhere else or in some other direction.
 */
async function ceilingChecks(device: GPUDevice, secondBounce: boolean) {
    const [floor, ceiling, ...walls] = FACES;
    const soup = (faces: typeof FACES) => faces.flatMap(({ corner, edgeA, edgeB }) => rectangle(corner, edgeA, edgeB));
    const settings: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 8192, decay: 0.9, secondBounce };
    const rig = await PlatformSolver.create(device, settings, (scene) => {
        addSurface(scene, soup([floor]), { albedo: [FLOOR_ALBEDO, FLOOR_ALBEDO, FLOOR_ALBEDO], emissive: [0, 0, 0] }, 'floor');
        addSurface(scene, soup([ceiling]), { albedo: [0, 0, 0], emissive: CEILING_GLOW }, 'ceiling');
        addSurface(scene, soup(walls), { albedo: [0, 0, 0], emissive: [0, 0, 0] }, 'walls');
    });
    const solver = rig.solver;
    const screen = new ShadedScreen(device, 48, 48);
    try {
        // The middle 1.44 m of the ceiling, a pixel every 3 cm, seen from the middle of the box.
        const pixels: NonNullable<Pixel>[] = [];
        for (let index = 0; index < screen.width * screen.height; index++) {
            const x = ((index % screen.width) - 23.5) * 0.03 + 0.011;
            const z = (Math.floor(index / screen.width) - 23.5) * 0.03 + 0.007;
            pixels.push({ position: asFloats([x, LOW[1] + SIZE[1], z]), normal: [0, -1, 0] });
        }
        const camera = asFloats([0.02, 1.03, 0.04]);
        screen.inputs.write(pixels);
        for (let frame = 0; frame < CEILING_FRAMES; frame++) {
            const encoder = device.createCommandEncoder();
            rig.encode(encoder, { screen: screen.inputs.screen, camera, shaded: screen.view });
            device.queue.submit([encoder.finish()]);
        }
        const shaded = await screen.read();
        if (!secondBounce) {
            // Without the bounce nothing the ceiling sees gives off light.
            const brightest = Math.max(...pixels.map((_, pixel) => Math.max(shaded[pixel * 4], shaded[pixel * 4 + 1], shaded[pixel * 4 + 2])));
            assert(brightest === 0, `without the second bounce the ceiling should get no light, a pixel reads ${brightest}`);
            return { brightest };
        }
        const positions = pixels.map(({ position }) => position);
        const expected = ceilingAnswerOfTheMethod(positions, polarResolution(solver.settings, 0), solver.settings.directionFrame);
        const exact = ceilingAnswer(positions);
        const read = (pixel: number, channel = 0) => shaded[pixel * 4 + channel] / Math.PI / CEILING_GLOW[channel];
        let largest = 0;
        let largestAtTheRim = 0;
        let sum = 0;
        let fromExact = 0;
        pixels.forEach((_, pixel) => {
            assert(shaded[pixel * 4 + 3] === 1, `ceiling pixel ${pixel} has no known irradiance`);
            const column = pixel % screen.width;
            const row = Math.floor(pixel / screen.width);
            const inTheMiddle = Math.min(column, row, screen.width - 1 - column, screen.height - 1 - row) >= CEILING_RIM;
            for (let channel = 0; channel < 3; channel++) {
                const error = Math.abs(read(pixel, channel) / expected[pixel] - 1);
                if (inTheMiddle) largest = Math.max(largest, error);
                else largestAtTheRim = Math.max(largestAtTheRim, error);
                sum += error / 3;
            }
            fromExact += (read(pixel) / exact[pixel] - 1) / pixels.length;
        });
        const middle = 24 * 48 + 24;
        const numbers = {
            largestError: largest,
            largestErrorAtTheRim: largestAtTheRim,
            meanError: sum / pixels.length,
            // In the middle of the patch and at its corner: what the solver shows, what the method should give, and the exact light.
            shaded: [read(middle), read(0)],
            method: [expected[middle], expected[0]],
            exact: [exact[middle], exact[0]],
            meanShareOfExact: 1 + fromExact,
        };
        // The answer is not flat: a check that passed on a uniform guess would prove little.
        assert(expected[0] < expected[middle] * 0.95, `the answer should fall off towards the patch's corner: ${JSON.stringify(numbers)}`);
        assert(largest < CEILING_TOLERANCE, `the ceiling's pixels are up to ${(largest * 100).toFixed(1)}% from the method's answer: ${JSON.stringify(numbers)}`);
        assert(numbers.meanError < CEILING_MEAN_TOLERANCE, `the ceiling's pixels are ${(numbers.meanError * 100).toFixed(1)}% from the method's answer on average: ${JSON.stringify(numbers)}`);
        return { tracePath: rig.tracePath, ...numbers };
    } finally {
        screen.destroy();
        rig.dispose();
    }
}

await runGpuTest(
    async ({ device }) => {
        const passes = await passChecks(device);
        const smallPool = await smallPoolChecks(device);
        const bounceOff = await boxChecks(device, false);
        const bounceOn = await boxChecks(device, true);
        const ceiling = { bounceOff: await ceilingChecks(device, false), bounceOn: await ceilingChecks(device, true), frames: CEILING_FRAMES };
        return { ranUnder: pageSettingsSummary(), passes, smallPool, box: { bounceOff, bounceOn, frames: FRAMES }, ceiling, tolerances: { bounce: BOUNCE_TOLERANCE, flat: FLAT_TOLERANCE, ceiling: CEILING_TOLERANCE, ceilingMean: CEILING_MEAN_TOLERANCE } };
    },
    // Subgroups when the adapter has them, so the platform builds its trees on the GPU as a host's does.
    { optionalFeatures: ['subgroups' as GPUFeatureName] },
);
