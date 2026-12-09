/**
 * SRC.4 step 1.5: the merge of Split RC's cascades on the GPU, Eq. 6 and 7
 * of the paper
 * (`packages/radiance-cascades/src/merge.ts`).
 *
 * A stand-in transport gives every ray a known result. After each frame the
 * page reads back what the deposits left (every direction's sums, every
 * probe's rays seen) and what the merge stored, and checks the merge two
 * ways:
 *
 * - **Against the CPU version** (`mergeCascades()` in `merge-rule.ts`), fed
 *   with the sums read back: every value every living probe stores must
 *   match, and a slot without a probe must be untouched.
 * - **Against the paper's rule, stated directly**, on a dense floor after
 *   eight frames of rays:
 *   - under a uniform sky every first-cascade direction shows the sky, also
 *     at the floor's edge where surrounding probes are missing (the
 *     interpolation divides by the weight of the probes that exist);
 *   - a near occluder hides everything beyond it;
 *   - a hit in each farther cascade shows through the clear ones before it;
 *   - light that changes steadily across the floor, and across a wall,
 *     seen in the second cascade, arrives at each first-cascade probe as
 *     the value at that probe's own position: the surrounding probes
 *     interpolated by distance. One parent alone would give its own value.
 *
 * Scenes:
 * 1. A room on four levels of detail with mixed results, seven frames with
 *    two camera moves: probes with every number of surrounding probes,
 *    probes that have seen different numbers of rays, directions without
 *    light, new probes in used slots.
 * 2. The paper's rule, case by case (above).
 * 3. Pools too small: probes whose surrounding probes are mostly missing.
 * 4. The rays stop: probes keep their light but their count of rays seen
 *    shrinks, and below a floor the light from beyond fades (the port's
 *    rule).
 * 5. The default settings, on a device with the larger buffers they need.
 * 6. The merged light in 16-bit floats (`lightStorage: 'float16'`,
 *    pmndrs/gi#148): every value against the CPU version with the same
 *    rounding, within `HALF_STEPS_TOLERANCE` steps of a 16-bit float, and
 *    against the 32-bit merge (measured, not judged); rays brighter than 16
 *    bits hold, and a sky too dim for them. At most `MOST_SHARE_OFF_TWIN`
 *    of the values may be a step off the twin.
 * 7. The rounding to the nearest half where `pack2x16float` rounds towards
 *    zero, as on NVIDIA and Intel, on this GPU too: the library's pack
 *    helper compiled with a truncating `pack2x16float` of the page's in place
 *    of the built-in (`rc-split-shared/nearest-rounding.ts`).
 *
 * Correctness only, nothing timed.
 * `pnpm test:gpu --filter rc-split-merge`
 */

import { intervalEnds, keyOf, levelsOf } from '../../../../packages/radiance-cascades/src/cells.ts';
import { binSumsBytes, SplitRcDeposits } from '../../../../packages/radiance-cascades/src/deposits.ts';
import { binDirection, type Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';
import type { SplitRcHistorySettings } from '../../../../packages/radiance-cascades/src/history.ts';
import { splitRcLayout } from '../../../../packages/radiance-cascades/src/layout.ts';
import { MAX_HALF, type SplitRcLightStorage } from '../../../../packages/radiance-cascades/src/light-storage.ts';
import { SplitRcMerge } from '../../../../packages/radiance-cascades/src/merge.ts';
import { mergeCascades, MIN_FAR_WEIGHT, surroundingCells, type MergeProbe } from '../../../../packages/radiance-cascades/src/merge-rule.ts';
import { SplitRcProbes } from '../../../../packages/radiance-cascades/src/probes.ts';
import { SplitRcRays } from '../../../../packages/radiance-cascades/src/rays.ts';
import { probeSpacing, resolveSplitRcSettings, type SplitRcSettings } from '../../../../packages/radiance-cascades/src/settings.ts';
import { pageSettingsSummary, withPageSettings } from '../rc-split-shared/page-settings.ts';
import { MERGED_BYTES, MERGED_FLOAT } from '../../../../packages/radiance-cascades/src/wgsl/merge.ts';
import { assert, drainDevice, runGpuTest, watchDevice } from '../../client.ts';
import { FixtureTransport, type FixtureRule, type Result } from '../rc-split-shared/fixture.ts';
import { HalfErrors, MOST_SHARE_OFF_TWIN, readMergeProbes, storedMergedAt } from '../rc-split-shared/light-storage.ts';
import { nearestRoundingChecks } from '../rc-split-shared/nearest-rounding.ts';
import { asFloats, readState, roomSurfaces, seenFrom, TestScreen, type Pixel, type StoreState } from '../rc-split-shared/probes.ts';
import { Mismatches, readBuffer } from '../rc-split-shared/util.ts';
import { cutBySurface } from '../rc-split-shared/bins.ts';

// ---------------------------------------------------------------------------
// A solver up to the merge, and a frame of it read back
// ---------------------------------------------------------------------------

interface Rig {
    device: GPUDevice;
    store: SplitRcProbes;
    rays: SplitRcRays;
    deposits: SplitRcDeposits;
    merge: SplitRcMerge;
    fixture: FixtureTransport;
}

async function createRig(
    device: GPUDevice,
    settings: Partial<SplitRcSettings>,
    history: Partial<SplitRcHistorySettings> = {},
    lightStorage: SplitRcLightStorage = 'float32',
): Promise<Rig> {
    const store = await SplitRcProbes.create(device, withPageSettings(settings));
    const rays = await SplitRcRays.create(device, store);
    const deposits = await SplitRcDeposits.create(device, store, rays, history);
    const merge = await SplitRcMerge.create(device, store, deposits, { lightStorage });
    const fixture = await FixtureTransport.create(device, store.settings);
    return { device, store, rays, deposits, merge, fixture };
}

function disposeRig(rig: Rig): void {
    rig.fixture.dispose();
    rig.merge.dispose();
    rig.deposits.dispose();
    rig.rays.dispose();
    rig.store.dispose();
}

interface FrameState {
    probes: StoreState;
    /** `SplitRcBinSums` of every direction, as floats. */
    binSums: Float32Array;
    /** Every stored value after the merge, as floats and as their bits. */
    merged: Float32Array;
    mergedBits: Uint32Array;
}

const mergedFloats = MERGED_BYTES / 4;

/** A whole frame: probes, rays, the history's ageing, the stand-in trace, deposit and merge, then everything the merge read and wrote. */
async function runFrame(rig: Rig, screen: TestScreen, pixels: readonly Pixel[], camera: Vec3, rule: FixtureRule): Promise<FrameState> {
    const { device, store, rays, deposits, merge, fixture } = rig;
    screen.write(pixels);
    fixture.set(rule);
    const encoder = device.createCommandEncoder();
    store.rebuild(encoder, screen.screen, camera);
    rays.generate(encoder, screen.screen);
    deposits.startFrame(encoder);
    fixture.beginFrame();
    deposits.trace(encoder, fixture);
    deposits.deposit(encoder, screen.screen);
    merge.merge(encoder);
    device.queue.submit([encoder.finish()]);
    const [sums, merged] = await Promise.all([deposits.binSums, merge.merged].map((buffer) => readBuffer(device, buffer)));
    return {
        probes: await readState(device, store),
        binSums: new Float32Array(sums),
        merged: new Float32Array(merged),
        mergedBits: new Uint32Array(merged),
    };
}

// ---------------------------------------------------------------------------
// The check against the CPU version
// ---------------------------------------------------------------------------

/** How far a merged value the GPU computed may be from the CPU's, relative to its size. Four cascades of 32-bit sums and divisions. */
const FLOAT_TOLERANCE = 2e-5;

function isClose(gpu: number, cpu: number): boolean {
    return Math.abs(gpu - cpu) <= FLOAT_TOLERANCE * Math.abs(cpu) + 1e-7;
}

/** The living probes of every cascade as the merge reads them, by key, and the slot of each. */
function readProbes(rig: Rig, state: FrameState): { probes: Map<number, MergeProbe>[]; slots: Map<number, number>[] } {
    return readMergeProbes(rig.store.layout, state.probes, state.binSums);
}

interface FrameStats {
    /** Living probes per cascade. */
    probes: number[];
    /** Stored values with light and without, over all cascades. */
    known: number;
    unknown: number;
    /** Probes below the last cascade by how many of their eight surrounding probes exist: index 0 to 8. */
    probesBySurroundingProbes: number[];
    /** Probes whose surrounding probes have seen different numbers of rays, so the weight by rays seen matters. */
    probesWithUnevenSurroundings: number;
    /** Slots without a probe, checked to be untouched. */
    emptySlots: number;
}

/** Checks everything the merge stored against `mergeCascades()` run on the sums read back. */
function checkFrame(what: string, rig: Rig, state: FrameState, previous: FrameState | null): FrameStats {
    const { settings, layout } = rig.store;
    const { probes, slots } = readProbes(rig, state);
    const expected = mergeCascades(settings, probes);
    const wrong = new Mismatches();
    const stats: FrameStats = {
        probes: probes.map((ofCascade) => ofCascade.size),
        known: 0,
        unknown: 0,
        probesBySurroundingProbes: new Array<number>(9).fill(0),
        probesWithUnevenSurroundings: 0,
        emptySlots: 0,
    };
    for (const [cascade, { mergedOffset, mergedValues, capacity }] of layout.cascades.entries()) {
        const living = new Set<number>();
        for (const [key, probe] of probes[cascade]) {
            const slot = slots[cascade].get(key)!;
            living.add(slot);
            const values = expected[cascade].get(key)!;
            assert(values.length === mergedValues, `the CPU merge gave cascade ${cascade} ${values.length} values a probe, the layout has ${mergedValues}`);
            values.forEach((cpu, value) => {
                const base = (mergedOffset + slot * mergedValues + value) * mergedFloats;
                const gpu = [state.merged[base], state.merged[base + 1], state.merged[base + 2], state.merged[base + MERGED_FLOAT.known]];
                const where = `${what}: cascade ${cascade}, slot ${slot}, value ${value}`;
                if (!cpu) {
                    stats.unknown += 1;
                    wrong.expect(gpu.every((float) => float === 0), () => `${where} should hold nothing, the GPU stored [${gpu}]`);
                    return;
                }
                stats.known += 1;
                wrong.expect(gpu[3] === 1, () => `${where} should hold light [${cpu}], the GPU marked it ${gpu[3]}`);
                wrong.expect(cpu.every((channel, index) => isClose(gpu[index], channel)), () => `${where}: GPU [${gpu.slice(0, 3)}], CPU [${cpu}]`);
            });

            if (cascade === layout.cascades.length - 1) continue;
            const seen = surroundingCells(probe.cell).flatMap(({ cell }) => {
                const neighbour = probes[cascade + 1].get(keyOf(cell, probe.level));
                return neighbour ? [neighbour.raysSeen] : [];
            });
            stats.probesBySurroundingProbes[seen.length] += 1;
            if (new Set(seen).size > 1) stats.probesWithUnevenSurroundings += 1;
        }
        // A slot without a probe keeps what it held.
        for (let slot = 0; slot < capacity; slot++) {
            if (living.has(slot)) continue;
            stats.emptySlots += 1;
            for (let float = (mergedOffset + slot * mergedValues) * mergedFloats; float < (mergedOffset + (slot + 1) * mergedValues) * mergedFloats; float++) {
                const before = previous ? previous.mergedBits[float] : 0;
                wrong.expect(state.mergedBits[float] === before, () => `${what}: cascade ${cascade}, slot ${slot} holds no probe, but its stored values changed`);
            }
        }
    }
    wrong.assertNone(`${what}: the merge against the CPU version`);
    return stats;
}

function addStats(total: FrameStats | null, frame: FrameStats): FrameStats {
    if (!total) return structuredClone(frame);
    return {
        probes: frame.probes,
        known: total.known + frame.known,
        unknown: total.unknown + frame.unknown,
        probesBySurroundingProbes: total.probesBySurroundingProbes.map((count, index) => count + frame.probesBySurroundingProbes[index]),
        probesWithUnevenSurroundings: total.probesWithUnevenSurroundings + frame.probesWithUnevenSurroundings,
        emptySlots: total.emptySlots + frame.emptySlots,
    };
}

// ---------------------------------------------------------------------------
// Scene 1: a room with mixed results, over seven frames
// ---------------------------------------------------------------------------

const ROOM_SETTINGS = { spacing: 0.125, levelDistance: 1, levels: 5, blendingRadius: 1.25 } as const;

async function roomChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 });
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
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 200 + index });
            total = addStats(total, checkFrame(`room, frame ${index + 1}`, rig, state, previous));
            previous = state;
        }
        assert(total, 'the room ran no frames');
        // One more frame with rays so bright that two would overflow a float sum (the deposit
        // bounds each at 1e30): the merge must still match, and hold no infinity or not-a-number.
        const pixels = seenFrom(rig.store.settings, surfaces, home);
        const flooded = await runFrame(rig, screen, pixels, home, { kind: 'mixed', seed: 299, absurdRays: true });
        checkFrame('room, a frame with absurdly bright rays', rig, flooded, previous);
        assert(flooded.merged.every(Number.isFinite), 'the merge stored a value that is not a finite number');
        assert(flooded.merged.some((value) => value > 1e20), 'no absurdly bright ray reached the merge');
        // The scene must reach the cases the check is there for.
        const bySurrounding = total.probesBySurroundingProbes;
        assert(bySurrounding.filter((count) => count > 0).length >= 4, `probes should have many different numbers of surrounding probes: ${bySurrounding}`);
        assert(bySurrounding[0] === 0, `${bySurrounding[0]} probes have no surrounding probe at all, though every probe asks for the one around it`);
        assert(total.probesWithUnevenSurroundings > 0, 'no probe had surrounding probes with different rays seen');
        assert(total.known > 0 && total.unknown > 0, `the merge should store light for some directions and none for others: ${total.known} and ${total.unknown}`);
        assert(total.emptySlots > 0, 'no slot was without a probe');
        return { ...total, megabytes: rig.merge.bytes / 2 ** 20 };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 2: the paper's rule, case by case
// ---------------------------------------------------------------------------

/** Frames of rays before the rule is checked, so nearly every direction of every cascade has light. */
const RULE_FRAMES = 8;

/**
 * The least share of first-cascade directions with light that must show exactly what the rule says. The rest lack a
 * ray somewhere along the way. Counted over the directions the surface does not cut (`cutBySurface()`): a direction
 * the surface's plane cuts gets rays from part of its patch only, and lacks one more often. In the world frame there
 * are none on these axis-facing planes; in the diagonal frame a few.
 */
const LEAST_EXACT_SHARE = 0.98;

async function ruleChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 });
    const screen = new TestScreen(device, 48, 48);
    const { settings, layout } = rig.store;
    const last = settings.cascades - 1;
    const first = layout.cascades[0];
    try {
        // Where the test surfaces start: on cell faces of every cascade.
        const corner: Vec3 = [3, 0, -5];
        /**
         * 12 x 12 first-cascade cells of a plane, a pixel every quarter cell, seen from 0.3 m in
         * front of its middle, where every pixel is in the first level alone. Axis 1 gives a floor
         * facing up, axis 0 a wall facing +x.
         */
        const plane = (normalAxis: 0 | 1) => {
            const [across, along] = [0, 1, 2].filter((axis) => axis !== normalAxis);
            const origin = [corner[0], 1, corner[2]];
            origin[normalAxis] = corner[normalAxis];
            const normal = [0, 0, 0];
            normal[normalAxis] = 1;
            const surfaces: Pixel[] = [];
            for (let y = 0; y < screen.height; y++) {
                for (let x = 0; x < screen.width; x++) {
                    const position = [0, 0, 0];
                    position[normalAxis] = origin[normalAxis] + settings.spacing * 0.1;
                    position[across] = origin[across] + (x + 0.5) * settings.spacing * 0.25;
                    position[along] = origin[along] + (y + 0.5) * settings.spacing * 0.25;
                    surfaces.push({ position: asFloats(position), normal: normal as unknown as Vec3 });
                }
            }
            const eye = [0, 0, 0];
            eye[normalAxis] = origin[normalAxis] + 0.3;
            eye[across] = origin[across] + 0.75;
            eye[along] = origin[along] + 0.75;
            const camera = asFloats(eye);
            const pixels = seenFrom(settings, surfaces, camera);
            assert(pixels.every((pixel) => pixel !== null), 'the plane should have no pixel near a boundary');
            for (const pixel of pixels) {
                const used = levelsOf(settings, pixel!.position, camera).filter(({ weight }) => weight > 0);
                assert(used.length === 1 && used[0].level === 0, 'the plane should lie in the first level alone');
            }
            return { pixels, camera, across, along, normal: normal as unknown as Vec3 };
        };
        /** Whether a first-cascade direction is cut by a plane's surface (see LEAST_EXACT_SHARE). */
        const cut = (bin: number, scene: ReturnType<typeof plane>) => cutBySurface(bin, first.theta, settings.directionFrame, scene.normal);
        /** How many first-cascade directions lie wholly on a plane's side. */
        const wholeInFront = (scene: ReturnType<typeof plane>) =>
            Array.from({ length: first.mergedValues }, (_, bin) => bin).filter((bin) => !cut(bin, scene) && binDirection(bin, first.theta, settings.directionFrame).reduce((sum, value, axis) => sum + value * scene.normal[axis], 0) > 0).length;
        const floor = plane(1);
        const ends = intervalEnds(settings, 0);
        /** A radiance as the transport's 32-bit result holds it. */
        const stored = (radiance: number) => Math.fround(radiance);

        let previous: FrameState | null = null;
        const run = async (what: string, rule: FixtureRule, scene = floor) => {
            rig.store.reset();
            let state: FrameState | null = null;
            for (let frame = 1; frame <= RULE_FRAMES; frame++) {
                state = await runFrame(rig, screen, scene.pixels, scene.camera, rule);
                checkFrame(`${what}, frame ${frame}`, rig, state, previous);
                previous = state;
            }
            return state!;
        };
        /** Every first-cascade direction with light, of the living probes: its probe's cell and its light. */
        const firstCascadeLight = (state: FrameState) => {
            const light: { cell: Vec3; bin: number; value: [number, number, number] }[] = [];
            for (let slot = 0; slot < first.capacity; slot++) {
                const record = state.probes.cascades[0].record(slot);
                if (record.alive !== state.probes.frame) continue;
                for (let bin = 0; bin < first.mergedValues; bin++) {
                    const base = (first.mergedOffset + slot * first.mergedValues + bin) * mergedFloats;
                    if (state.merged[base + MERGED_FLOAT.known] === 0) continue;
                    light.push({ cell: record.cell, bin, value: [state.merged[base], state.merged[base + 1], state.merged[base + 2]] });
                }
            }
            return light;
        };
        const exactShares: Record<string, number> = {};

        // Every ray the same: whatever cascade the hit lands in, the first cascade must show it.
        const uniform: [string, Result][] = [
            ['a uniform sky', [0.4, 0.2, 0.1, -1]],
            ['a near occluder', [0.05, 0.4, 0.1, ends[0] * 0.25]],
            ['a hit far beyond the last interval\'s start', [0.3, 0.3, 0.9, ends[last - 1] * 100]],
        ];
        for (let cascade = 1; cascade < last; cascade++) uniform.push([`a hit in cascade ${cascade}`, [0.1, 0.6, 0.3, ends[cascade - 1] * 2]]);
        for (const [what, result] of uniform) {
            const state = await run(what, { kind: 'uniform', result });
            const light = firstCascadeLight(state);
            const expected = [stored(result[0]), stored(result[1]), stored(result[2])];
            // 144 probes with 16 directions on the floor's side.
            assert(light.length >= 144 * 14, `${what}: only ${light.length} first-cascade directions have light`);
            let exact = 0;
            let uncut = 0;
            for (const { cell, bin, value } of light) {
                const counted = !cut(bin, floor);
                if (counted) uncut += 1;
                if (value.every((channel, index) => isClose(channel, expected[index]))) {
                    if (counted) exact += 1;
                    continue;
                }
                // A direction that is not exact lacks light somewhere beyond it: darker, in proportion, never brighter or another colour.
                const share = value[1] / expected[1];
                assert(
                    share >= 0 && share < 1 && value.every((channel, index) => Math.abs(channel - expected[index] * share) < 1e-4),
                    `${what}: cell [${cell}], direction ${bin} shows [${value}], expected [${expected}] or a share of it`,
                );
            }
            exactShares[what] = exact / uncut;
            assert(exactShares[what] >= LEAST_EXACT_SHARE, `${what}: only ${(exactShares[what] * 100).toFixed(1)}% of the first cascade's directions show the result exactly`);
            if (result[3] > 0 && result[3] <= ends[0]) {
                // Nothing reached the cascades beyond the occluder, and nothing is missing for it.
                assert(exact === uncut, `${what}: ${uncut - exact} directions don't show the occluder`);
                for (let cascade = 1; cascade <= last; cascade++) {
                    const { mergedOffset, mergedValues, capacity } = layout.cascades[cascade];
                    for (let slot = 0; slot < capacity; slot++) {
                        if (state.probes.cascades[cascade].record(slot).alive !== state.probes.frame) continue;
                        for (let value = 0; value < mergedValues; value++) {
                            assert(state.merged[(mergedOffset + slot * mergedValues + value) * mergedFloats + MERGED_FLOAT.known] === 0, `${what}: cascade ${cascade} holds light, though no ray reached it`);
                        }
                    }
                }
            }
        }

        // Light that changes steadily across a surface, seen by the second cascade. Every ray that
        // starts in one second-cascade cell sees that cell's value, so each second-cascade probe
        // holds its own position's value in every direction. A first-cascade probe must then show
        // the value at its own position: the surrounding probes interpolated by distance. On the
        // floor that tests the weights along x and z, on the wall those along y and z.
        // Large enough that the light stays positive over both surfaces, whose z is below zero.
        const base = 8;
        const parentSpacing = probeSpacing(settings, 0, 1);
        const surfaces: [string, ReturnType<typeof plane>][] = [['the floor', floor], ['a wall', plane(0)]];
        for (const [name, scene] of surfaces) {
            const what = `light that changes across ${name}`;
            const slope: [number, number, number] = [0, 0, 0];
            slope[scene.across] = 1.5;
            slope[scene.along] = 0.75;
            const state = await run(what, { kind: 'gradient', base, slope, cellSize: parentSpacing, distance: ends[0] * 2 }, scene);
            const { probes } = readProbes(rig, state);
            const valueAt = (cell: Vec3, cascade: number) => {
                const spacing = probeSpacing(settings, 0, cascade);
                return stored(base + [0, 1, 2].reduce((sum, axis) => sum + slope[axis] * (cell[axis] + 0.5) * spacing, 0));
            };
            let interior = 0;
            let exact = 0;
            let oneParentWouldDiffer = 0;
            for (const { cell, bin, value } of firstCascadeLight(state)) {
                // The surface's probes are one layer thick, so four of the eight surrounding probes can exist.
                const around = surroundingCells(cell).filter((neighbour) => probes[1].has(keyOf(neighbour.cell, 0)));
                if (around.length !== 4) continue;
                // A direction the surface cuts is checked for its bounds but not counted (LEAST_EXACT_SHARE).
                const counted = !cut(bin, scene);
                if (counted) interior += 1;
                const expected = valueAt(cell, 0);
                // The value its nearest surrounding probe holds: what a merge that reads one parent would show.
                const nearest = around.reduce((best, neighbour) => (neighbour.weight > best.weight ? neighbour : best));
                if (counted && Math.abs(valueAt(nearest.cell, 1) - expected) > 0.01) oneParentWouldDiffer += 1;
                if (value.every((channel) => Math.abs(channel - expected) < 2e-4)) {
                    if (counted) exact += 1;
                    continue;
                }
                // A direction that is not exact has a surrounding probe without light in it, and shows a
                // mix of the others: still between the least and the most of the four.
                const held = around.map((neighbour) => valueAt(neighbour.cell, 1));
                assert(
                    value[0] >= Math.min(...held) - 2e-4 && value[0] <= Math.max(...held) + 2e-4,
                    `${what}: cell [${cell}], direction ${bin} shows ${value[0]}, outside what its surrounding probes hold (${held})`,
                );
            }
            // 10 x 10 of the 12 x 12 probes have all four in-plane neighbours, each with its directions wholly on the
            // surface's side: 16 in the world frame, 9 in the diagonal one. Most of them must have light.
            assert(interior >= 100 * (wholeInFront(scene) - 2), `${what}: only ${interior} directions of probes with all their surrounding probes have light`);
            exactShares[what] = exact / interior;
            assert(exact / interior >= LEAST_EXACT_SHARE, `${what}: only ${((exact / interior) * 100).toFixed(1)}% of interior directions show the value at their own probe's position`);
            assert(oneParentWouldDiffer === interior, `${what}: every interior probe should sit away from its nearest surrounding probe`);
        }
        return { cases: uniform.length + surfaces.length, framesPerCase: RULE_FRAMES, exactShares };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 3: pools too small
// ---------------------------------------------------------------------------

async function fullPoolChecks(device: GPUDevice) {
    // 560 cells two apart (as in rc-split-deposit): the second cascade holds 427 of the 560 probes
    // asked of it, so many first-cascade probes lack the probe around them and read only farther ones.
    const rig = await createRig(device, { spacing: 0.25, levelDistance: 63, levels: 2, maxProbes: 1024 });
    const { settings } = rig.store;
    const screen = new TestScreen(device, 60, 56);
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
        for (const frame of [1, 2, 3]) {
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 240 + frame });
            total = addStats(total, checkFrame(`a full second cascade, frame ${frame}`, rig, state, previous));
            previous = state;
        }
        assert(total && total.probes[1] === rig.store.layout.cascades[1].capacity, `the second cascade should be full, it holds ${total?.probes[1]}`);
        return { probes: total.probes, probesBySurroundingProbes: total.probesBySurroundingProbes };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 4: the rays stop
// ---------------------------------------------------------------------------

async function fadingChecks(device: GPUDevice) {
    // A probe's rays seen shrink to a tenth each frame here, so they pass the floor within a few frames.
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 }, { decay: 0.1 });
    const screen = new TestScreen(device, 48, 48);
    const { settings, layout } = rig.store;
    const first = layout.cascades[0];
    try {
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
        const camera = asFloats([corner[0] + 0.75, 0.3, corner[2] + 0.75]);
        const pixels = seenFrom(settings, surfaces, camera);
        const sky: Result = [0.4, 0.2, 0.1, -1];
        // A result that is not a number: the ray is dropped, so the probes live on without new rays.
        const dropped: Result = [Number.NaN, 0, 0, 1];
        /** The brightest green any first-cascade direction shows, and the least rays seen of a living second-cascade probe. */
        const measure = (state: FrameState) => {
            let brightest = 0;
            for (let slot = 0; slot < first.capacity; slot++) {
                if (state.probes.cascades[0].record(slot).alive !== state.probes.frame) continue;
                for (let bin = 0; bin < first.mergedValues; bin++) {
                    brightest = Math.max(brightest, state.merged[(first.mergedOffset + slot * first.mergedValues + bin) * mergedFloats + 1]);
                }
            }
            let leastSeen = Infinity;
            const second = layout.cascades[1];
            for (let slot = 0; slot < second.capacity; slot++) {
                if (state.probes.cascades[1].record(slot).alive !== state.probes.frame) continue;
                leastSeen = Math.min(leastSeen, state.probes.cascades[1].record(slot).raysSeen);
            }
            return { brightest, leastSeen };
        };
        const brightestPerFrame: number[] = [];
        let previous: FrameState | null = null;
        for (let frame = 1; frame <= 10; frame++) {
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'uniform', result: frame === 1 ? sky : dropped });
            checkFrame(`the rays stop, frame ${frame}`, rig, state, previous);
            previous = state;
            const { brightest, leastSeen } = measure(state);
            brightestPerFrame.push(brightest);
            // While the surrounding probes' rays seen are well above the floor, the sky still arrives whole.
            if (leastSeen > MIN_FAR_WEIGHT * 100) assert(isClose(brightest, Math.fround(sky[1])), `frame ${frame}: the brightest direction shows ${brightest} of the sky's ${sky[1]}, with ${leastSeen} rays seen`);
        }
        const lastFrame = brightestPerFrame[brightestPerFrame.length - 1];
        assert(isClose(brightestPerFrame[1], Math.fround(sky[1])), `one frame after the rays stopped the sky should still arrive whole, the brightest direction shows ${brightestPerFrame[1]}`);
        assert(lastFrame > 0 && lastFrame < sky[1] * 0.5, `nine frames after the rays stopped the light from beyond should have faded, the brightest direction shows ${lastFrame}`);
        return { brightestGreenPerFrame: brightestPerFrame };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 5: the default settings
// ---------------------------------------------------------------------------

async function defaultSizeChecks() {
    const settings = resolveSplitRcSettings();
    const largest = binSumsBytes(splitRcLayout(settings));

    // A device made with default limits binds 128 MiB of a buffer at once, less than the history's 157 MiB:
    // the merge reads the one buffer as two ranges (pmndrs/gi#62).
    const defaultAdapter = await navigator.gpu.requestAdapter();
    assert(defaultAdapter, 'no adapter for the default-limits device');
    const defaultDevice = await defaultAdapter.requestDevice();
    assert(defaultDevice.limits.maxStorageBufferBindingSize < largest, `a device with default limits should bind less than the history's ${largest} bytes at once`);
    const twoRanges = await defaultSizeFrames(defaultDevice, settings, true);

    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'no adapter for the default-size device');
    if (adapter.limits.maxStorageBufferBindingSize < largest || adapter.limits.maxBufferSize < largest) {
        return { twoRanges, oneBinding: { skipped: `this adapter binds at most ${adapter.limits.maxStorageBufferBindingSize} bytes at once; the history is ${largest}` } };
    }
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: largest, maxBufferSize: largest } });
    return { twoRanges, oneBinding: await defaultSizeFrames(device, settings, false) };
}

/** Two frames of a dense floor at the default settings on `device`, which is destroyed afterwards; `cut` says whether its history should be two ranges. */
async function defaultSizeFrames(device: GPUDevice, settings: SplitRcSettings, cut: boolean) {
    const errors = watchDevice(device);
    try {
        const rig = await createRig(device, {});
        assert((rig.deposits.cutBin !== null) === cut, `the history should be bound as ${cut ? 'two ranges' : 'one binding'} on this device`);
        const screen = new TestScreen(device, 256, 192);
        try {
            // A dense floor, as in rc-split-rays: a pixel every 1.5 cm, 1.6 m under the camera.
            const camera = asFloats([12.3, 1.6, -4.1]);
            const surfaces: Pixel[] = [];
            for (let y = 0; y < screen.height; y++) {
                for (let x = 0; x < screen.width; x++) {
                    surfaces.push({ position: asFloats([camera[0] + (x - screen.width / 2 + 0.5) * 0.015, 0.004, camera[2] + (y - screen.height / 2 + 0.5) * 0.015]), normal: [0, 1, 0] });
                }
            }
            const pixels = seenFrom(settings, surfaces, camera);
            let total: FrameStats | null = null;
            let previous: FrameState | null = null;
            for (const frame of [1, 2]) {
                const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 260 + frame });
                total = addStats(total, checkFrame(`default settings, frame ${frame}`, rig, state, previous));
                previous = state;
            }
            // 3.8 m x 2.9 m of floor in 6.25 cm cells.
            assert(total && total.probes[0] > 2500, `the default-size floor should have over 2,500 first-cascade probes, it has ${total?.probes[0]}`);
            await drainDevice(device);
            assert(errors.length === 0, `the default-size device reported: ${errors.join(' | ')}`);
            return { probes: total.probes, valuesWithLight: total.known, valuesWithout: total.unknown, mergedMegabytes: rig.merge.bytes / 2 ** 20 };
        } finally {
            screen.destroy();
            disposeRig(rig);
        }
    } finally {
        device.destroy();
    }
}

// ---------------------------------------------------------------------------
// Scene 6: the merged light in 16-bit floats (pmndrs/gi#148)
// ---------------------------------------------------------------------------

/**
 * The most rounding steps a 16-bit merged value may be off its CPU twin.
 * Both round the same number, but the GPU's comes from 32-bit sums and
 * divisions 2e-5 apart from the CPU's (`FLOAT_TOLERANCE`), which can put it
 * on the other side of a halfway point: one step. A coarser cascade's value
 * that went the other way reaches the cascade below times its
 * transmittance, so two steps can add up. The page reports how many values
 * were off by each number of steps.
 */
const HALF_STEPS_TOLERANCE = 2;

/** One frame of a 16-bit rig against the 16-bit CPU twin (pass or fail) and against the 32-bit merge (measured). */
function checkHalfFrame(what: string, rig: Rig, state: FrameState, errors: HalfErrors): void {
    const { settings, layout } = rig.store;
    const { probes, slots } = readProbes(rig, state);
    const twin = mergeCascades(settings, probes, 'float16');
    const exact = mergeCascades(settings, probes, 'float32');
    const wrong = new Mismatches();
    for (const [cascade, { mergedOffset, mergedValues }] of layout.cascades.entries()) {
        for (const key of probes[cascade].keys()) {
            const slot = slots[cascade].get(key)!;
            const twinValues = twin[cascade].get(key)!;
            const exactValues = exact[cascade].get(key)!;
            twinValues.forEach((expected, value) => {
                const gpu = storedMergedAt(state.mergedBits, mergedOffset + slot * mergedValues + value);
                const where = `${what}: cascade ${cascade}, slot ${slot}, value ${value}`;
                wrong.expect((gpu === null) === (expected === null), () => `${where}: the GPU says ${gpu ? 'light' : 'none'}, the CPU ${expected ? 'light' : 'none'}`);
                if (!gpu || !expected) return;
                const steps = new HalfErrors();
                // The 32-bit answer only for the first cascade's values, the light the shading reads.
                gpu.forEach((channel, at) => {
                    steps.add(channel, expected[at], null);
                    errors.add(channel, expected[at], cascade === 0 ? exactValues[value]![at] : null);
                });
                wrong.expect(steps.mostStepsOff <= HALF_STEPS_TOLERANCE, () => `${where}: GPU [${gpu}], 16-bit CPU [${expected}]: more than ${HALF_STEPS_TOLERANCE} steps apart`);
                wrong.expect(gpu.every((channel) => channel <= MAX_HALF), () => `${where}: GPU [${gpu}] is above the largest 16-bit float`);
            });
        }
    }
    wrong.assertNone(`${what}: the 16-bit merge against the CPU version`);
}

async function halfFloatChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 }, {}, 'float16');
    const screen = new TestScreen(device, 96, 64);
    try {
        assert(rig.merge.bytes * 2 === rig.store.layout.mergedValues * MERGED_BYTES, `16-bit merged light should take half the 32-bit bytes: ${rig.merge.bytes}`);
        const anchor: Vec3 = [400.3, 0, -212.9];
        const surfaces = roomSurfaces(anchor, screen.width, screen.height);
        const home = asFloats([anchor[0], 0.9, anchor[2]]);
        const moved = asFloats([anchor[0] + 0.6, 0.9, anchor[2] + 0.35]);

        // The room as scene 1 has it: mixed results, very bright (2,000) and very dim (6e-5) rays among them.
        const room = new HalfErrors();
        for (const [index, camera] of [home, home, home, moved, moved, home, home].entries()) {
            const state = await runFrame(rig, screen, seenFrom(rig.store.settings, surfaces, camera), camera, { kind: 'mixed', seed: 600 + index });
            checkHalfFrame(`16-bit room, frame ${index + 1}`, rig, state, room);
        }
        assert(room.compared > 100000, `too few values compared: ${room.compared}`);
        // A GPU that rounds towards zero would put about half the values a step off.
        assert(room.shareOffTwin <= MOST_SHARE_OFF_TWIN, `${(room.shareOffTwin * 100).toFixed(2)}% of the 16-bit values are a step off the CPU twin's, more than ${MOST_SHARE_OFF_TWIN * 100}%: is the rounding to the nearest half lost?`);

        // Rays brighter than 16 bits hold (3e38): stored as 65,504, never infinite.
        const bright = new HalfErrors();
        const flooded = await runFrame(rig, screen, seenFrom(rig.store.settings, surfaces, home), home, { kind: 'mixed', seed: 699, absurdRays: true });
        checkHalfFrame('16-bit room, absurdly bright rays', rig, flooded, bright);
        assert(bright.clamped > 0, 'no merged value was above the largest 16-bit float');

        // A dim sky, one colour a decade or two apart, down to below the smallest 16-bit float: what each channel keeps.
        const pixels = seenFrom(rig.store.settings, surfaces, home);
        const dimSky: Result = [1e-4, 1e-6, 1e-8, -1];
        rig.store.reset();
        let dim: FrameState | null = null;
        for (let frame = 0; frame < 4; frame++) dim = await runFrame(rig, screen, pixels, home, { kind: 'uniform', result: dimSky });
        const dimErrors = new HalfErrors();
        checkHalfFrame('16-bit room, a dim sky', rig, dim!, dimErrors);
        const first = rig.store.layout.cascades[0];
        const largestOffByChannel = [0, 0, 0];
        for (let slot = 0; slot < first.capacity; slot++) {
            if (dim!.probes.cascades[0].record(slot).alive !== dim!.probes.frame) continue;
            for (let value = 0; value < first.mergedValues; value++) {
                const light = storedMergedAt(dim!.mergedBits, first.mergedOffset + slot * first.mergedValues + value);
                if (!light) continue;
                light.forEach((channel, at) => {
                    const sky = Math.fround(dimSky[at]);
                    largestOffByChannel[at] = Math.max(largestOffByChannel[at], Math.abs(channel - sky) / sky);
                });
            }
        }
        // 1e-4 is a normal 16-bit float: half a step at most. 1e-8 is below half the smallest one (6e-8): black.
        assert(largestOffByChannel[0] <= 2 ** -11 * 1.001, `a sky of 1e-4 should come back within half a step, it is ${largestOffByChannel[0]} off`);
        assert(largestOffByChannel[2] === 1, `a sky of 1e-8 should come back black in 16 bits, it is ${largestOffByChannel[2]} off`);
        return {
            megabytes: rig.merge.bytes / 2 ** 20,
            room: room.summary(),
            absurdlyBright: bright.summary(),
            dimSky: { sky: dimSky.slice(0, 3), largestRelativeErrorByChannel: largestOffByChannel, againstTwin: dimErrors.summary() },
            stepsTolerance: HALF_STEPS_TOLERANCE,
            mostShareOffTwin: MOST_SHARE_OFF_TWIN,
        };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

await runGpuTest(async ({ device }) => {
    const room = await roomChecks(device);
    const rule = await ruleChecks(device);
    const fullPools = await fullPoolChecks(device);
    const fading = await fadingChecks(device);
    const defaultSize = await defaultSizeChecks();
    const halfFloat = await halfFloatChecks(device);
    const nearestRounding = await nearestRoundingChecks(device);
    return { ranUnder: pageSettingsSummary(), room, rule, fullPools, fading, defaultSize, halfFloat, nearestRounding, floatTolerance: FLOAT_TOLERANCE };
});
