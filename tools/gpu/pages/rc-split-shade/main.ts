/**
 * SRC.4 step 1.6: shading from Split RC's probes on the GPU, section 6 of
 * the paper
 * (`packages/radiance-cascades/src/shading.ts`).
 *
 * A stand-in transport gives every ray a known result. After each frame the
 * page reads back what the merge stored, the irradiance maps and the shaded
 * texture, and checks the shading two ways:
 *
 * - **Against the CPU version** (`shading-rule.ts`): every texel of every
 *   living probe's map is `irradianceMap()` of the merged light read back,
 *   and every pixel is `shade()` of the maps read back. A slot without a
 *   probe is untouched, and a pixel without a surface is all 0.
 * - **Against the answer, stated directly**, on a dense surface after eight
 *   frames of rays. Four cases with a known answer, in units of irradiance
 *   over π:
 *   - a uniform sky gives the sky at every pixel, also at the surface's
 *     edge and where two levels of detail blend;
 *   - an opaque near surface gives its colour;
 *   - a hit exactly at an interval's end gives its colour: one interval
 *     owns it;
 *   - rays split by direction between near red and distant blue give half
 *     of each. With the directions' layout turned (`'diagonal'`) 8
 *     directions straddle the split, and 32 directions read it 0.97% off:
 *     the floor's mean must then be within 1.5% of the answer
 *     (`SPLIT_TURNED_TOLERANCE`), and a single pixel is reported only.
 *   And the case the dense prototype's six axis values get wrong: a sky
 *   brighter to one side lights a tilted surface by the cosine to its
 *   normal, `base + 2/3 · (towards · normal)`.
 *
 * Scenes:
 * 1. A room on four levels of detail with mixed results, five frames with a
 *    camera move.
 * 2. The answers stated directly (above).
 * 3. Every pixel facing its own way, over the whole sphere: the four texels
 *    around a normal cross every edge and corner of a map.
 * 4. A first cascade too small: pixels with no probe near them are marked
 *    unknown.
 * 5. The default settings, on a device with the larger buffer they need.
 * 6. The merged light and the maps in 16-bit floats (`lightStorage:
 *    'float16'`, pmndrs/gi#148): every map texel against the CPU version
 *    with the same rounding, within `HALF_STEPS_TOLERANCE` steps of a 16-bit
 *    float; every pixel against `shade()` of the maps read back, as scene 1;
 *    and every pixel against the whole 32-bit path worked out on the CPU from
 *    the same history (measured, not judged), with very bright rays and a
 *    dim sky.
 *
 * Correctness only, nothing timed.
 * `pnpm test:gpu --filter rc-split-shade`
 */

import { intervalEnds, keyOf, levelsOf } from '../../../../packages/radiance-cascades/src/cells.ts';
import { binSumsBytes, SplitRcDeposits } from '../../../../packages/radiance-cascades/src/deposits.ts';
import { decodeDirection, type Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';
import { IRRADIANCE_SIZE, IRRADIANCE_TEXELS, splitRcLayout } from '../../../../packages/radiance-cascades/src/layout.ts';
import { MAX_HALF, unpackIrradianceTexel, type SplitRcLightStorage } from '../../../../packages/radiance-cascades/src/light-storage.ts';
import { SplitRcMerge } from '../../../../packages/radiance-cascades/src/merge.ts';
import { mergeCascades, type Merged } from '../../../../packages/radiance-cascades/src/merge-rule.ts';
import { SplitRcProbes } from '../../../../packages/radiance-cascades/src/probes.ts';
import { SplitRcRays } from '../../../../packages/radiance-cascades/src/rays.ts';
import { r2Point } from '../../../../packages/radiance-cascades/src/sequence.ts';
import { polarResolution, resolveSplitRcSettings, type SplitRcSettings } from '../../../../packages/radiance-cascades/src/settings.ts';
import { pageSettingsSummary, withPageSettings } from '../rc-split-shared/page-settings.ts';
import { SplitRcShading } from '../../../../packages/radiance-cascades/src/shading.ts';
import { irradianceMap, octahedralEncode, shade, type IrradianceTexel, type ShadingProbe } from '../../../../packages/radiance-cascades/src/shading-rule.ts';
import { MERGED_BYTES, MERGED_FLOAT } from '../../../../packages/radiance-cascades/src/wgsl/merge.ts';
import { IRRADIANCE_TEXEL_BYTES, MAX_SHADED } from '../../../../packages/radiance-cascades/src/wgsl/shading.ts';
import { assert, drainDevice, runGpuTest, watchDevice } from '../../client.ts';
import { FixtureTransport, type FixtureRule, type Result } from '../rc-split-shared/fixture.ts';
import { HalfErrors, MOST_SHARE_OFF_TWIN, readMergeProbes, storedMergedAt } from '../rc-split-shared/light-storage.ts';
import { asFloats, readState, roomSurfaces, seenFrom, type Pixel, type StoreState } from '../rc-split-shared/probes.ts';
import { ShadedScreen } from '../rc-split-shared/shaded.ts';
import { Mismatches, readBuffer } from '../rc-split-shared/util.ts';

// ---------------------------------------------------------------------------
// The whole solver, and a frame of it read back
// ---------------------------------------------------------------------------

interface Rig {
    device: GPUDevice;
    store: SplitRcProbes;
    rays: SplitRcRays;
    deposits: SplitRcDeposits;
    merge: SplitRcMerge;
    shading: SplitRcShading;
    fixture: FixtureTransport;
}

async function createRig(device: GPUDevice, settings: Partial<SplitRcSettings>, lightStorage: SplitRcLightStorage = 'float32'): Promise<Rig> {
    const store = await SplitRcProbes.create(device, withPageSettings(settings));
    const rays = await SplitRcRays.create(device, store);
    const deposits = await SplitRcDeposits.create(device, store, rays);
    const merge = await SplitRcMerge.create(device, store, deposits, { lightStorage });
    const shading = await SplitRcShading.create(device, store, merge);
    const fixture = await FixtureTransport.create(device, store.settings);
    return { device, store, rays, deposits, merge, shading, fixture };
}

function disposeRig(rig: Rig): void {
    rig.fixture.dispose();
    rig.shading.dispose();
    rig.merge.dispose();
    rig.deposits.dispose();
    rig.rays.dispose();
    rig.store.dispose();
}

interface FrameState {
    probes: StoreState;
    /** Every stored value after the merge, as floats. */
    merged: Float32Array;
    /** Every irradiance texel of every first-cascade probe slot, as floats and as their bits. */
    irradiance: Float32Array;
    irradianceBits: Uint32Array;
    /** The shaded texture: four floats a pixel. */
    shaded: Float32Array;
}

const mergedFloats = MERGED_BYTES / 4;
const texelFloats = IRRADIANCE_TEXEL_BYTES / 4;

/** A whole frame, from the probes to the shaded texture, and what the shading read and wrote. */
async function runFrame(rig: Rig, screen: ShadedScreen, pixels: readonly Pixel[], camera: Vec3, rule: FixtureRule): Promise<FrameState> {
    const { device, store, rays, deposits, merge, shading, fixture } = rig;
    screen.inputs.write(pixels);
    fixture.set(rule);
    const encoder = device.createCommandEncoder();
    store.rebuild(encoder, screen.inputs.screen, camera);
    rays.generate(encoder, screen.inputs.screen);
    deposits.startFrame(encoder);
    fixture.beginFrame();
    deposits.trace(encoder, fixture);
    deposits.deposit(encoder, screen.inputs.screen);
    merge.merge(encoder);
    shading.shade(encoder, screen.inputs.screen, screen.view);
    device.queue.submit([encoder.finish()]);
    const [merged, irradiance] = await Promise.all([merge.merged, shading.irradiance].map((buffer) => readBuffer(device, buffer)));
    return {
        probes: await readState(device, store),
        merged: new Float32Array(merged),
        irradiance: new Float32Array(irradiance),
        irradianceBits: new Uint32Array(irradiance),
        shaded: await screen.read(),
    };
}

// ---------------------------------------------------------------------------
// The check against the CPU version
// ---------------------------------------------------------------------------

/** How far a map texel the GPU summed may be from the CPU's, relative to its size: 32 additions of 32-bit floats. */
const MAP_TOLERANCE = 2e-5;

/** How far a shaded pixel may be from the CPU's, relative to its size. The texture holds 16-bit floats, good for 3 digits. */
const PIXEL_TOLERANCE = 2e-3;

function isClose(gpu: number, cpu: number, tolerance: number, floor: number): boolean {
    return Math.abs(gpu - cpu) <= tolerance * Math.abs(cpu) + floor;
}

interface FrameStats {
    /** Living first-cascade probes. */
    probes: number;
    /** Map texels with light, and without. */
    texelsWithLight: number;
    texelsWithout: number;
    /** Pixels with a surface whose irradiance is known, and unknown; and pixels without a surface. */
    known: number;
    unknown: number;
    background: number;
    /** Pixels that blend two levels of detail. */
    onTwoLevels: number;
    /** Of those, pixels where only one of the two levels has a probe with light around the surface, so the other is left out. */
    withALevelLeftOut: number;
    /** Pixels clamped at the most the texture holds. */
    atTheMost: number;
}

/** Checks the maps and the shaded pixels of a frame against `shading-rule.ts`. */
function checkFrame(what: string, rig: Rig, screen: ShadedScreen, pixels: readonly Pixel[], camera: Vec3, state: FrameState, previous: FrameState | null): FrameStats {
    const { settings, layout } = rig.store;
    const first = layout.cascades[0];
    const theta = polarResolution(settings, 0);
    const wrong = new Mismatches();
    const stats: FrameStats = { probes: 0, texelsWithLight: 0, texelsWithout: 0, known: 0, unknown: 0, background: 0, onTwoLevels: 0, withALevelLeftOut: 0, atTheMost: 0 };

    // ---- the irradiance maps, from the merged light read back ----
    const probes = new Map<number, ShadingProbe>();
    for (let slot = 0; slot < first.capacity; slot++) {
        const record = state.probes.cascades[0].record(slot);
        const firstTexel = slot * IRRADIANCE_TEXELS * texelFloats;
        if (record.alive !== state.probes.frame) {
            // A slot without a probe keeps what it held.
            for (let float = firstTexel; float < firstTexel + IRRADIANCE_TEXELS * texelFloats; float++) {
                const before = previous ? previous.irradianceBits[float] : 0;
                wrong.expect(state.irradianceBits[float] === before, () => `${what}: slot ${slot} holds no probe, but its irradiance map changed`);
            }
            continue;
        }
        stats.probes += 1;
        const light: Merged[] = [];
        for (let bin = 0; bin < first.bins; bin++) {
            const base = (first.mergedOffset + slot * first.mergedValues + bin) * mergedFloats;
            light.push(state.merged[base + MERGED_FLOAT.known] > 0 ? [state.merged[base], state.merged[base + 1], state.merged[base + 2]] : null);
        }
        const expected = irradianceMap(light, theta, settings.directionFrame);
        const stored: IrradianceTexel[] = [];
        expected.forEach((cpu, texel) => {
            const base = firstTexel + texel * texelFloats;
            const gpu = [state.irradiance[base], state.irradiance[base + 1], state.irradiance[base + 2], state.irradiance[base + 3]];
            if (cpu.weight > 0) stats.texelsWithLight += 1;
            else stats.texelsWithout += 1;
            // A cosine near 0 leaves a rounding step of the direction math: a tiny floor covers it.
            const scale = Math.max(...cpu.light, 1);
            wrong.expect(
                isClose(gpu[3], cpu.weight, MAP_TOLERANCE, 1e-5) && cpu.light.every((channel, index) => isClose(gpu[index], channel, MAP_TOLERANCE, 1e-5 * scale)),
                () => `${what}: slot ${slot}, texel ${texel}: GPU [${gpu}], CPU [${cpu.light}, ${cpu.weight}]`,
            );
            stored.push({ light: [gpu[0], gpu[1], gpu[2]], weight: gpu[3] });
        });
        // The pixels below are checked against the maps the GPU made.
        probes.set(keyOf(record.cell, record.level), { raysSeen: record.raysSeen, irradiance: stored });
    }
    wrong.assertNone(`${what}: the irradiance maps against the CPU version`);

    // ---- the pixels, from the maps read back ----
    assert(state.shaded.length === screen.width * screen.height * 4, `${what}: the shaded texture has ${state.shaded.length / 4} pixels`);
    for (let pixel = 0; pixel < screen.width * screen.height; pixel++) {
        const gpu = [state.shaded[pixel * 4], state.shaded[pixel * 4 + 1], state.shaded[pixel * 4 + 2], state.shaded[pixel * 4 + 3]];
        const surface = pixels[pixel] ?? null;
        if (!surface) {
            stats.background += 1;
            wrong.expect(gpu.every((float) => float === 0), () => `${what}: pixel ${pixel} has no surface, the GPU wrote [${gpu}]`);
            continue;
        }
        const used = levelsOf(settings, surface.position, camera).filter(({ weight }) => weight > 0);
        if (used.length === 2) {
            stats.onTwoLevels += 1;
            // Shaded from each level alone: known in exactly one means the other was left out of the blend.
            const knownIn = used.filter(({ level: only }) => shade(settings, surface.position, surface.normal, camera, (cell, level) => (level === only ? probes.get(keyOf(cell, level)) : undefined)).known);
            if (knownIn.length === 1) stats.withALevelLeftOut += 1;
        }
        const cpu = shade(settings, surface.position, surface.normal, camera, (cell, level) => probes.get(keyOf(cell, level)));
        if (cpu.known) stats.known += 1;
        else stats.unknown += 1;
        // The texture holds no more than MAX_SHADED.
        const expected = cpu.irradiance.map((channel) => Math.min(channel, MAX_SHADED));
        if (expected.some((channel) => channel === MAX_SHADED)) stats.atTheMost += 1;
        wrong.expect(gpu[3] === (cpu.known ? 1 : 0), () => `${what}: pixel ${pixel} is ${cpu.known ? 'known' : 'unknown'} on the CPU, the GPU wrote alpha ${gpu[3]}`);
        wrong.expect(
            expected.every((channel, index) => isClose(gpu[index], channel, PIXEL_TOLERANCE, 1e-4)),
            () => `${what}: pixel ${pixel}: GPU [${gpu.slice(0, 3)}], CPU [${expected}]`,
        );
    }
    wrong.assertNone(`${what}: the shaded pixels against the CPU version`);
    return stats;
}

// ---------------------------------------------------------------------------
// Scene 1: a room with mixed results
// ---------------------------------------------------------------------------

const ROOM_SETTINGS = { spacing: 0.125, levelDistance: 1, levels: 5, blendingRadius: 1.25 } as const;

async function roomChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 });
    const screen = new ShadedScreen(device, 96, 64);
    try {
        const anchor: Vec3 = [400.3, 0, -212.9];
        const surfaces = roomSurfaces(anchor, screen.width, screen.height);
        const home = asFloats([anchor[0], 0.9, anchor[2]]);
        const moved = asFloats([anchor[0] + 0.6, 0.9, anchor[2] + 0.35]);
        let previous: FrameState | null = null;
        let last: FrameStats | null = null;
        let atTheMost = 0;
        let unknown = 0;
        for (const [index, camera] of [home, home, moved, moved, home].entries()) {
            const pixels = seenFrom(rig.store.settings, surfaces, camera);
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 300 + index });
            last = checkFrame(`room, frame ${index + 1}`, rig, screen, pixels, camera, state, previous);
            atTheMost += last.atTheMost;
            unknown += last.unknown;
            previous = state;
        }
        assert(last, 'the room ran no frames');
        // The scene must reach the cases the check is there for.
        assert(last.known > 4000 && last.background > 0, `the room should have thousands of lit pixels and some background: ${last.known} and ${last.background}`);
        assert(last.onTwoLevels > 0, 'no pixel blended two levels of detail');
        assert(last.texelsWithLight > 0 && last.texelsWithout > 0, `maps should have texels with light and without: ${last.texelsWithLight} and ${last.texelsWithout}`);
        // The pixels must be compared at their own brightness, not all at the texture's most.
        assert(atTheMost < last.known * 0.02, `${atTheMost} pixels were at the most the texture holds`);

        // One more frame with rays far brighter than the texture holds: those pixels are clamped, not infinite.
        const pixels = seenFrom(rig.store.settings, surfaces, home);
        const flooded = await runFrame(rig, screen, pixels, home, { kind: 'mixed', seed: 399, absurdRays: true });
        const floodedStats = checkFrame('room, a frame with absurdly bright rays', rig, screen, pixels, home, flooded, previous);
        assert(floodedStats.atTheMost > 0, 'no pixel was brighter than the texture holds');
        assert(flooded.shaded.every(Number.isFinite), 'a shaded pixel is not a finite number');
        return { ...last, pixelsAtTheMostWithAbsurdRays: floodedStats.atTheMost, pixelsUnknown: unknown, megabytes: rig.shading.bytes / 2 ** 20 };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 2: the answers stated directly
// ---------------------------------------------------------------------------

/** Frames of rays before the answers are checked, so every direction of every cascade has light. */
const RULE_FRAMES = 8;

/** How far a pixel may be from an answer that is the same light from every direction: only rounding is in the way. */
const FLAT_TOLERANCE = 2e-3;

/**
 * How far a pixel may be from an answer that depends on direction, as a
 * share of the answer. 32 directions stand in for the integral over the
 * hemisphere, and four texels of a 6 x 6 map for the normal.
 */
const DIRECTIONAL_TOLERANCE = 0.05;

/**
 * How far the floor's mean may be from the true answer [0.3, 0, 0.2] of
 * rays split by direction, with the `'diagonal'` direction frame, as a share
 * of the brightest channel. With the world frame no direction straddles the
 * split and the answer is exact (`FLAT_TOLERANCE`).
 *
 * Turned, 8 of the 16 first-cascade directions above the floor straddle
 * x = 0. Each holds red and blue mixed in its patch's shares, counted at the
 * cosine of the patch's centre rather than each part's own, so 32
 * directions read this sky 0.97% of the brightest channel off the truth (red
 * 0.2971, blue 0.2020). That is worked out on the CPU at 64 × 64 points a
 * patch (`progress/2026-12-08-src-6-turned-layout-and-bounce-level.md`). On top of
 * it the mean holds the noise of 8 frames of rays, measured at 0.06%
 * (Apple M5 Pro). 1.5% leaves half a percent above the two.
 */
const SPLIT_TURNED_TOLERANCE = 0.015;

function unit(vector: readonly number[]): Vec3 {
    const length = Math.hypot(vector[0], vector[1], vector[2]);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function dot(a: Vec3, b: Vec3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

async function ruleChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 });
    const screen = new ShadedScreen(device, 48, 48);
    const { settings } = rig.store;
    try {
        const corner: Vec3 = [3, 0, -5];
        /** 12 x 12 first-cascade cells of a floor, a pixel every quarter cell, with a normal of the caller's choice. */
        const floor = (normal: Vec3, height: number) => {
            const surfaces: Pixel[] = [];
            for (let y = 0; y < screen.height; y++) {
                for (let x = 0; x < screen.width; x++) {
                    surfaces.push({
                        position: asFloats([corner[0] + (x + 0.5) * settings.spacing * 0.25, settings.spacing * 0.1, corner[2] + (y + 0.5) * settings.spacing * 0.25]),
                        normal: asFloats(normal),
                    });
                }
            }
            const camera = asFloats([corner[0] + 0.75, height, corner[2] + 0.75]);
            return { pixels: seenFrom(settings, surfaces, camera), camera };
        };
        const up: Vec3 = [0, 1, 0];
        // From 0.3 m every pixel is in the first level alone; from 0.9 m every pixel blends the first two.
        const near = floor(up, 0.3);
        const blending = floor(up, 0.9);
        assert(near.pixels.every((pixel) => pixel !== null), 'the floor should have no pixel near a boundary');
        const blended = blending.pixels.filter((pixel) => pixel && levelsOf(settings, pixel.position, blending.camera).every(({ weight }) => weight > 0)).length;
        assert(blended > screen.width * screen.height * 0.9, `only ${blended} pixels blend two levels from 0.9 m`);

        let previous: FrameState | null = null;
        const run = async (what: string, rule: FixtureRule, scene: { pixels: Pixel[]; camera: Vec3 }) => {
            rig.store.reset();
            let state: FrameState | null = null;
            for (let frame = 1; frame <= RULE_FRAMES; frame++) {
                state = await runFrame(rig, screen, scene.pixels, scene.camera, rule);
                checkFrame(`${what}, frame ${frame}`, rig, screen, scene.pixels, scene.camera, state, previous);
                previous = state;
            }
            return state!;
        };
        /** The largest difference of any pixel from an answer, in irradiance over pi, as a share of the answer's brightest channel. */
        const largestError = (what: string, state: FrameState, pixels: readonly Pixel[], answer: readonly number[]) => {
            const scale = Math.max(...answer);
            let largest = 0;
            pixels.forEach((surface, pixel) => {
                if (!surface) return;
                assert(state.shaded[pixel * 4 + 3] === 1, `${what}: pixel ${pixel} has no known irradiance`);
                for (let channel = 0; channel < 3; channel++) largest = Math.max(largest, Math.abs(state.shaded[pixel * 4 + channel] / Math.PI - answer[channel]) / scale);
            });
            return largest;
        };
        const ends = intervalEnds(settings, 0);
        const errors: Record<string, number> = {};

        // The cases where every ray brings the same light: the answer is that light.
        const flat: [string, Result, { pixels: Pixel[]; camera: Vec3 }][] = [
            ['a uniform sky', [0.4, 0.2, 0.1, -1], near],
            ['an opaque near surface', [0.05, 0.4, 0.1, ends[0] * 0.5], near],
            ['a hit exactly at the end of the first interval', [0.1, 0.6, 0.3, ends[0]], near],
            ['a hit exactly at the end of the second interval', [0.1, 0.6, 0.3, ends[1]], near],
            ['a uniform sky where two levels blend', [0.4, 0.2, 0.1, -1], blending],
        ];
        for (const [what, result, scene] of flat) {
            const state = await run(what, { kind: 'uniform', result }, scene);
            errors[what] = largestError(what, state, scene.pixels, result);
            assert(errors[what] < FLAT_TOLERANCE, `${what}: a pixel is ${(errors[what] * 100).toFixed(2)}% off [${result.slice(0, 3)}]`);
        }

        // The split by direction: near red towards +x, distant blue the other way. A floor facing
        // up sees half of each, weighted alike by the cosine.
        const split = await run('rays split between near red and distant blue', { kind: 'split', towardsX: [0.6, 0, 0, ends[0] * 0.5], away: [0, 0, 0.4, ends[1] * 3] }, near);
        if (settings.directionFrame === 'world') {
            errors['rays split between near red and distant blue'] = largestError('rays split by direction', split, near.pixels, [0.3, 0, 0.2]);
            // The two halves mirror each other about the normal, and no direction straddles x = 0, so the cosines
            // cancel exactly: the flat tolerance applies.
            assert(errors['rays split between near red and distant blue'] < FLAT_TOLERANCE, `rays split by direction: a pixel is ${(errors['rays split between near red and distant blue'] * 100).toFixed(1)}% off [0.3, 0, 0.2]`);
        } else {
            // Turned, 8 of the 16 directions above the floor straddle x = 0 (SPLIT_TURNED_TOLERANCE). The floor's
            // mean must reach the true answer within the layout's own error. A pixel alone is not checked against
            // it: it carries the noise of the few rays its probes' straddling directions hold, which says how many
            // rays there are, not whether the rule is right. checkFrame() already holds every probe's map and every
            // pixel to the CPU's for the same rays. The largest pixel's difference is reported.
            const answer = [0.3, 0, 0.2];
            const mean = [0, 0, 0];
            let counted = 0;
            near.pixels.forEach((surface, pixel) => {
                if (!surface) return;
                for (let channel = 0; channel < 3; channel++) mean[channel] += split.shaded[pixel * 4 + channel] / Math.PI;
                counted += 1;
            });
            const meanError = Math.max(...mean.map((sum, channel) => Math.abs(sum / counted - answer[channel]))) / Math.max(...answer);
            errors['rays split between near red and distant blue, the floor\'s mean'] = meanError;
            errors['rays split between near red and distant blue, largest pixel (reported, not checked)'] = largestError('rays split by direction', split, near.pixels, answer);
            assert(meanError < SPLIT_TURNED_TOLERANCE, `rays split by direction: the floor's mean is ${(meanError * 100).toFixed(2)}% off [0.3, 0, 0.2]`);
        }

        // A sky brighter to one side, base + towards · direction. Its cosine-weighted average
        // around a normal is base + 2/3 · (towards · normal). The dense prototype blended six
        // axis values by the squared normal, which gives base + 2/3 · Σ towards·normal·|normal|
        // per axis: right for a normal along an axis, wrong for a tilted one.
        const base = 1;
        const tilted: [string, Vec3, Vec3][] = [
            ['a surface facing up', up, unit([0.2, 0.9, -0.4])],
            ['a surface tilted between two axes', unit([1, 1, 0]), unit([1, 1, 0])],
            ['a surface tilted between three axes', unit([1, 2, 2]), unit([1, 2, 2])],
            ['a tilted surface, lit from the side', unit([1, 2, 2]), unit([0.9, -0.2, 0.4])],
        ];
        const sixAxisErrors: Record<string, number> = {};
        for (const [what, normal, direction] of tilted) {
            const towards: Vec3 = [direction[0] * 0.9, direction[1] * 0.9, direction[2] * 0.9];
            const scene = floor(normal, 0.3);
            const state = await run(what, { kind: 'directional', base, towards }, scene);
            const stored = asFloats(normal);
            const answer = base + (2 / 3) * dot(towards, stored);
            const sixAxes = base + (2 / 3) * [0, 1, 2].reduce((sum, axis) => sum + towards[axis] * stored[axis] * Math.abs(stored[axis]), 0);
            errors[what] = largestError(what, state, scene.pixels, [answer, answer, answer]);
            sixAxisErrors[what] = Math.abs(sixAxes - answer) / answer;
            assert(errors[what] < DIRECTIONAL_TOLERANCE, `${what}: a pixel is ${(errors[what] * 100).toFixed(1)}% off ${answer}`);
        }
        // The tilted cases must be ones the six axis values get wrong by more than the tolerance.
        assert(sixAxisErrors['a surface tilted between two axes'] > DIRECTIONAL_TOLERANCE * 1.5, `six axis values are only ${(sixAxisErrors['a surface tilted between two axes'] * 100).toFixed(1)}% off between two axes`);
        assert(sixAxisErrors['a surface tilted between three axes'] > DIRECTIONAL_TOLERANCE * 1.5, `six axis values are only ${(sixAxisErrors['a surface tilted between three axes'] * 100).toFixed(1)}% off between three axes`);
        return { framesPerCase: RULE_FRAMES, largestErrorAsShare: errors, sixAxisValuesWouldBeOffBy: sixAxisErrors };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 3: every normal
// ---------------------------------------------------------------------------

async function everyNormalChecks(device: GPUDevice) {
    // The other scenes' surfaces face up or one tilted way, which reads the same few texels of a
    // map. Here every pixel faces its own way, spread evenly over the whole sphere, so the four
    // texels around a normal cross every edge and corner of the map, and lie in both halves of it.
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 4096 });
    const screen = new ShadedScreen(device, 48, 48);
    const { settings } = rig.store;
    try {
        const camera = asFloats([3.75, 0.3, -4.25]);
        const surfaces: Pixel[] = [];
        for (let index = 0; index < screen.width * screen.height; index++) {
            const position = asFloats([3 + ((index % screen.width) + 0.5) * settings.spacing * 0.25, settings.spacing * 0.1, -5 + (Math.floor(index / screen.width) + 0.5) * settings.spacing * 0.25]);
            // Normals spread over the sphere; the world frame's decoding is only a way to spread them.
            surfaces.push({ position, normal: asFloats(decodeDirection(r2Point(index), 'world')) });
        }
        const pixels = seenFrom(settings, surfaces, camera);
        // How the normals fall on the map: in which half of the sphere, and how many read a texel beyond an edge.
        let lowerHalf = 0;
        let acrossAnEdge = 0;
        let acrossACorner = 0;
        for (const pixel of pixels) {
            if (!pixel) continue;
            if (pixel.normal[2] < 0) lowerHalf += 1;
            const [u, v] = octahedralEncode(pixel.normal);
            const outside = [u, v].map((coordinate) => coordinate * IRRADIANCE_SIZE < 0.5 || coordinate * IRRADIANCE_SIZE > IRRADIANCE_SIZE - 0.5);
            if (outside[0] && outside[1]) acrossACorner += 1;
            else if (outside[0] || outside[1]) acrossAnEdge += 1;
        }
        assert(lowerHalf > 800 && acrossAnEdge > 300 && acrossACorner > 10, `the normals should cover the map's edges and corners: ${lowerHalf} in the lower half, ${acrossAnEdge} across an edge, ${acrossACorner} across a corner`);
        let previous: FrameState | null = null;
        let stats: FrameStats | null = null;
        for (const frame of [1, 2]) {
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 320 + frame });
            stats = checkFrame(`every normal, frame ${frame}`, rig, screen, pixels, camera, state, previous);
            previous = state;
        }
        // Some pixels are left out as background: tilted the wrong way, their cell is too close to call.
        assert(stats && stats.known > 1500, `only ${stats?.known} pixels have known irradiance`);
        return { pixelsKnown: stats.known, normalsInTheLowerHalf: lowerHalf, normalsAcrossAnEdge: acrossAnEdge, normalsAcrossACorner: acrossACorner };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 4: a first cascade too small
// ---------------------------------------------------------------------------

async function fullPoolChecks(device: GPUDevice) {
    // 150 cells eight apart ask a first cascade of 64 slots. A pixel whose cell got no probe has no
    // probe within reach either, since the next cell with one is eight cells away.
    const rig = await createRig(device, { spacing: 0.25, levelDistance: 63, levels: 2, maxProbes: 64 });
    const { settings } = rig.store;
    const screen = new ShadedScreen(device, 30, 30);
    try {
        const camera = asFloats([1.3, 1.1, 0.7]);
        const pixels: Pixel[] = [];
        for (let index = 0; index < 150 * 6; index++) {
            const cell = Math.floor(index / 6);
            const within = 0.1 + 0.12 * (index % 6);
            pixels.push({
                position: asFloats([((cell % 15) - 7) * 8 * settings.spacing + within * settings.spacing, 0.025, (Math.floor(cell / 15) - 5) * 8 * settings.spacing + 0.1]),
                normal: [0, 1, 0],
            });
        }
        let previous: FrameState | null = null;
        let stats: FrameStats | null = null;
        for (const frame of [1, 2]) {
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'uniform', result: [0.4, 0.2, 0.1, -1] });
            stats = checkFrame(`a full first cascade, frame ${frame}`, rig, screen, pixels, camera, state, previous);
            previous = state;
        }
        assert(stats && stats.probes === 64, `the first cascade should hold 64 probes, it holds ${stats?.probes}`);
        assert(stats.known === 64 * 6 && stats.unknown === (150 - 64) * 6, `64 cells of 6 pixels should be known and 86 unknown: ${stats.known} and ${stats.unknown}`);

        // A floor that blends two levels asks for 180 probes (144 cells of the first level, 36 of
        // the second) and gets 64. Where all the probes of one level around a pixel are missing,
        // the pixel is shaded from the other level alone.
        const blendRig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 64 });
        const blendScreen = new ShadedScreen(device, 48, 48);
        try {
            const blendCamera = asFloats([3.75, 0.9, -4.25]);
            const surfaces: Pixel[] = [];
            for (let index = 0; index < blendScreen.width * blendScreen.height; index++) {
                const spacing = blendRig.store.settings.spacing;
                surfaces.push({ position: asFloats([3 + ((index % blendScreen.width) + 0.5) * spacing * 0.25, spacing * 0.1, -5 + (Math.floor(index / blendScreen.width) + 0.5) * spacing * 0.25]), normal: [0, 1, 0] });
            }
            const blendPixels = seenFrom(blendRig.store.settings, surfaces, blendCamera);
            const state = await runFrame(blendRig, blendScreen, blendPixels, blendCamera, { kind: 'mixed', seed: 340 });
            const blendStats = checkFrame('two levels with too few probes', blendRig, blendScreen, blendPixels, blendCamera, state, null);
            assert(blendStats.onTwoLevels > 2000 && blendStats.withALevelLeftOut > 0, `some pixels should be shaded from one of their two levels alone: ${blendStats.withALevelLeftOut} of ${blendStats.onTwoLevels}`);
            return { cells: 150, probes: stats.probes, pixelsKnown: stats.known, pixelsUnknown: stats.unknown, pixelsShadedFromOneOfTwoLevels: blendStats.withALevelLeftOut };
        } finally {
            blendScreen.destroy();
            disposeRig(blendRig);
        }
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
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'no adapter for the default-size device');
    if (adapter.limits.maxStorageBufferBindingSize < largest || adapter.limits.maxBufferSize < largest) {
        return { skipped: `this adapter binds at most ${adapter.limits.maxStorageBufferBindingSize} bytes; the default settings need ${largest}` };
    }
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: largest, maxBufferSize: largest } });
    const errors = watchDevice(device);
    try {
        const rig = await createRig(device, {});
        const screen = new ShadedScreen(device, 256, 192);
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
            let previous: FrameState | null = null;
            let stats: FrameStats | null = null;
            for (const frame of [1, 2]) {
                const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 360 + frame });
                stats = checkFrame(`default settings, frame ${frame}`, rig, screen, pixels, camera, state, previous);
                previous = state;
            }
            assert(stats && stats.probes > 2500 && stats.known > 40000, `the default-size floor should have over 2,500 probes and 40,000 lit pixels: ${stats?.probes} and ${stats?.known}`);
            await drainDevice(device);
            assert(errors.length === 0, `the default-size device reported: ${errors.join(' | ')}`);
            return { probes: stats.probes, pixelsKnown: stats.known, irradianceMegabytes: rig.shading.bytes / 2 ** 20 };
        } finally {
            screen.destroy();
            disposeRig(rig);
        }
    } finally {
        device.destroy();
    }
}

// ---------------------------------------------------------------------------
// Scene 6: the merged light and the maps in 16-bit floats (pmndrs/gi#148)
// ---------------------------------------------------------------------------

/**
 * The most rounding steps a 16-bit map texel's average light or weight may
 * be off the CPU's. Both round the same sum, but the GPU's is summed in
 * 32-bit floats with weights from a 32-bit table (`MAP_TOLERANCE`), which
 * can put it on the other side of a halfway point: one step.
 */
const HALF_STEPS_TOLERANCE = 1;

/** Every pixel's irradiance by the 32-bit path, on the CPU, from the history the frame read back. */
function float32Pixels(rig: Rig, pixels: readonly Pixel[], camera: Vec3, state: FrameState, binSums: Float32Array): ([number, number, number] | null)[] {
    const { settings, layout } = rig.store;
    const { probes } = readMergeProbes(layout, state.probes, binSums);
    const merged = mergeCascades(settings, probes);
    const theta = polarResolution(settings, 0);
    const shading = new Map<number, ShadingProbe>();
    for (const [key, probe] of probes[0]) shading.set(key, { raysSeen: probe.raysSeen, irradiance: irradianceMap(merged[0].get(key)!, theta, settings.directionFrame) });
    return pixels.map((surface) => {
        if (!surface) return null;
        const shaded = shade(settings, surface.position, surface.normal, camera, (cell, level) => shading.get(keyOf(cell, level)));
        return shaded.known ? shaded.irradiance : null;
    });
}

interface HalfFrameErrors {
    /** Map texels' average light and weight against the 16-bit CPU twin, in steps. */
    maps: HalfErrors;
    /** Pixels against the 32-bit path: the largest and mean error as a share of the pixel's brightest channel, over pixels a normal 16-bit float holds. */
    largestPixelError: number;
    pixelErrorSum: number;
    pixelsCompared: number;
}

/** One frame of a 16-bit rig: the maps against the 16-bit twin and the pixels against the maps read back (pass or fail), and the pixels against the 32-bit path (measured). */
async function checkHalfFrame(what: string, rig: Rig, screen: ShadedScreen, pixels: readonly Pixel[], camera: Vec3, state: FrameState, errors: HalfFrameErrors): Promise<void> {
    const { settings, layout } = rig.store;
    const first = layout.cascades[0];
    const theta = polarResolution(settings, 0);
    const mergedWords = new Uint32Array(state.merged.buffer);
    const wrong = new Mismatches();
    const probes = new Map<number, ShadingProbe>();
    for (let slot = 0; slot < first.capacity; slot++) {
        const record = state.probes.cascades[0].record(slot);
        if (record.alive !== state.probes.frame) continue;
        const light: Merged[] = [];
        for (let bin = 0; bin < first.bins; bin++) light.push(storedMergedAt(mergedWords, first.mergedOffset + slot * first.mergedValues + bin));
        const twin = irradianceMap(light, theta, settings.directionFrame, 'float16');
        const stored: IrradianceTexel[] = [];
        twin.forEach((expected, texel) => {
            const index = (slot * IRRADIANCE_TEXELS + texel) * 2;
            const gpu = unpackIrradianceTexel([state.irradianceBits[index], state.irradianceBits[index + 1]]);
            const steps = new HalfErrors();
            steps.add(gpu.weight, expected.weight, null);
            if (expected.weight > 0 && gpu.weight > 0) {
                for (let channel = 0; channel < 3; channel++) steps.add(gpu.light[channel] / gpu.weight, expected.light[channel] / expected.weight, null);
            }
            for (let at = 0; at < 4; at++) errors.maps.stepsOff[at] += steps.stepsOff[at];
            errors.maps.compared += steps.compared;
            wrong.expect(steps.mostStepsOff <= HALF_STEPS_TOLERANCE, () => `${what}: slot ${slot}, texel ${texel}: GPU [${gpu.light}, ${gpu.weight}], 16-bit CPU [${expected.light}, ${expected.weight}]`);
            stored.push(gpu);
        });
        probes.set(keyOf(record.cell, record.level), { raysSeen: record.raysSeen, irradiance: stored });
    }
    wrong.assertNone(`${what}: the 16-bit maps against the CPU version`);

    const exact = float32Pixels(rig, pixels, camera, state, new Float32Array(await readBuffer(rig.device, rig.deposits.binSums)));
    for (let pixel = 0; pixel < screen.width * screen.height; pixel++) {
        const surface = pixels[pixel] ?? null;
        const gpu = [state.shaded[pixel * 4], state.shaded[pixel * 4 + 1], state.shaded[pixel * 4 + 2], state.shaded[pixel * 4 + 3]];
        if (!surface) {
            wrong.expect(gpu.every((float) => float === 0), () => `${what}: pixel ${pixel} has no surface, the GPU wrote [${gpu}]`);
            continue;
        }
        const cpu = shade(settings, surface.position, surface.normal, camera, (cell, level) => probes.get(keyOf(cell, level)));
        const expected = cpu.irradiance.map((channel) => Math.min(channel, MAX_SHADED));
        wrong.expect(gpu[3] === (cpu.known ? 1 : 0), () => `${what}: pixel ${pixel} is ${cpu.known ? 'known' : 'unknown'} on the CPU, the GPU wrote alpha ${gpu[3]}`);
        wrong.expect(
            expected.every((channel, index) => isClose(gpu[index], channel, PIXEL_TOLERANCE, 1e-4)),
            () => `${what}: pixel ${pixel}: GPU [${gpu.slice(0, 3)}], CPU [${expected}]`,
        );
        // Against the 32-bit path: as a share of the pixel's brightest channel, where 16 bits hold that channel at full precision.
        const answer = exact[pixel];
        if (!answer || !cpu.known) continue;
        const scale = Math.max(...answer);
        if (!(scale >= 2 ** -14 * Math.PI && scale <= MAX_HALF)) continue;
        const error = Math.max(...answer.map((channel, index) => Math.abs(gpu[index] - Math.min(channel, MAX_SHADED)))) / scale;
        errors.largestPixelError = Math.max(errors.largestPixelError, error);
        errors.pixelErrorSum += error;
        errors.pixelsCompared += 1;
    }
    wrong.assertNone(`${what}: the 16-bit shaded pixels against the CPU version`);
}

function halfFrameErrors(): HalfFrameErrors {
    return { maps: new HalfErrors(), largestPixelError: 0, pixelErrorSum: 0, pixelsCompared: 0 };
}

function summarizeHalfFrames(errors: HalfFrameErrors) {
    return {
        mapValuesCompared: errors.maps.compared,
        mapStepsOffTwin: errors.maps.stepsOff,
        mapShareOffTwin: errors.maps.shareOffTwin,
        pixelsCompared: errors.pixelsCompared,
        largestPixelErrorAgainstFloat32: errors.largestPixelError,
        meanPixelErrorAgainstFloat32: errors.pixelsCompared === 0 ? 0 : errors.pixelErrorSum / errors.pixelsCompared,
    };
}

async function halfFloatChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 }, 'float16');
    const screen = new ShadedScreen(device, 96, 64);
    try {
        assert(rig.shading.bytes * 2 === rig.store.layout.irradianceTexels * IRRADIANCE_TEXEL_BYTES, `16-bit maps should take half the 32-bit bytes: ${rig.shading.bytes}`);
        const anchor: Vec3 = [400.3, 0, -212.9];
        const surfaces = roomSurfaces(anchor, screen.width, screen.height);
        const home = asFloats([anchor[0], 0.9, anchor[2]]);
        const moved = asFloats([anchor[0] + 0.6, 0.9, anchor[2] + 0.35]);

        // The room as scene 1 has it: mixed results, very bright (2,000) and very dim (6e-5) rays among them.
        const room = halfFrameErrors();
        for (const [index, camera] of [home, home, moved, moved, home].entries()) {
            const pixels = seenFrom(rig.store.settings, surfaces, camera);
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 700 + index });
            await checkHalfFrame(`16-bit room, frame ${index + 1}`, rig, screen, pixels, camera, state, room);
        }
        assert(room.pixelsCompared > 4000, `too few pixels compared with the 32-bit path: ${room.pixelsCompared}`);
        // A GPU that rounds towards zero would put about half the map values a step off.
        assert(room.maps.shareOffTwin <= MOST_SHARE_OFF_TWIN, `${(room.maps.shareOffTwin * 100).toFixed(2)}% of the 16-bit map values are a step off the CPU twin's, more than ${MOST_SHARE_OFF_TWIN * 100}%: is the rounding to the nearest half lost?`);

        // Rays brighter than 16 bits hold (3e38): maps and pixels are clamped, never infinite.
        const pixels = seenFrom(rig.store.settings, surfaces, home);
        const bright = halfFrameErrors();
        const flooded = await runFrame(rig, screen, pixels, home, { kind: 'mixed', seed: 799, absurdRays: true });
        await checkHalfFrame('16-bit room, absurdly bright rays', rig, screen, pixels, home, flooded, bright);
        assert(flooded.shaded.every(Number.isFinite), 'a shaded pixel is not a finite number');
        // In 32 bits a direction of such rays is brighter than the texture holds, and so is a pixel that
        // sees it (scene 1). In 16 bits the direction is clamped at 65,504 before the maps average it
        // with the rest, so the pixel is darker: counted here, the clamp's cost.
        const brightestPixel = Math.max(...flooded.shaded);

        // A dim sky: the pixels' irradiance is pi times it, read through 16-bit maps and a 16-bit texture.
        const dimSky: Result = [1e-3, 1e-5, 1e-7, -1];
        rig.store.reset();
        const dim = halfFrameErrors();
        let state: FrameState | null = null;
        for (let frame = 0; frame < RULE_FRAMES; frame++) {
            state = await runFrame(rig, screen, pixels, home, { kind: 'uniform', result: dimSky });
            await checkHalfFrame(`16-bit room, a dim sky, frame ${frame + 1}`, rig, screen, pixels, home, state, dim);
        }
        const largestOffByChannel = [0, 0, 0];
        pixels.forEach((surface, pixel) => {
            if (!surface || state!.shaded[pixel * 4 + 3] !== 1) return;
            for (let channel = 0; channel < 3; channel++) {
                const answer = Math.fround(dimSky[channel]) * Math.PI;
                largestOffByChannel[channel] = Math.max(largestOffByChannel[channel], Math.abs(state!.shaded[pixel * 4 + channel] - answer) / answer);
            }
        });
        return {
            megabytes: rig.shading.bytes / 2 ** 20,
            room: summarizeHalfFrames(room),
            absurdlyBright: { ...summarizeHalfFrames(bright), brightestPixel },
            dimSky: { sky: dimSky.slice(0, 3), largestRelativeErrorByChannel: largestOffByChannel, ...summarizeHalfFrames(dim) },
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
    const everyNormal = await everyNormalChecks(device);
    const fullPool = await fullPoolChecks(device);
    const defaultSize = await defaultSizeChecks();
    const halfFloat = await halfFloatChecks(device);
    return { ranUnder: pageSettingsSummary(), room, rule, everyNormal, fullPool, defaultSize, halfFloat, tolerances: { map: MAP_TOLERANCE, pixel: PIXEL_TOLERANCE, flat: FLAT_TOLERANCE, directional: DIRECTIONAL_TOLERANCE, splitTurned: SPLIT_TURNED_TOLERANCE } };
});
