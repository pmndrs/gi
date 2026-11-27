/**
 * SRC.4 step 1.4: ray splitting and history of Split RC on the GPU, sections
 * 5 and 5.2 of the paper
 * (`packages/ddgi-core/src/techniques/radiance-cascades/split/deposits.ts`).
 *
 * A fixture stands in for the transport: it writes a result for every ray
 * from a rule the page sets (every ray the same, split by direction, or
 * mixed per ray). The page reads the rays and the results back and works out
 * on the CPU what each ray should add to which direction of which probe. It
 * then reads back what the GPU stored, twice a frame:
 *
 * - **After the deposit**: the frame's sums of every direction of every
 *   probe slot, as whole numbers, and every probe's ray count. All must
 *   equal the CPU's.
 * - **After accumulating**: every direction's history must be last frame's
 *   (as the GPU held it) shrunk by the CPU's rule plus the frame's sums; a
 *   new probe's must start from nothing; a slot without a probe must be
 *   untouched; and the frame's sums must be empty again.
 *
 * A ray whose direction lies within a thousandth of a bin's edge could land
 * in either bin (the GPU's `atan2` may be a rounding step off). The bins it
 * could reach are left out of that frame's comparison and counted.
 *
 * Scenes:
 * 1. A room on four levels of detail with mixed results, seven frames with
 *    two camera moves, one ray a pixel and one per 3 x 3 pixels: hits in
 *    every cascade, misses, hits exactly at interval ends, rays brighter
 *    than the cap, results that are not finite numbers (dropped), new
 *    probes in slots other probes left, directions held and directions
 *    shrinking.
 * 2. **The step's check.** The cases of `rc-native-core`, in two levels of
 *    detail and for every cascade, against the paper's rule stated directly
 *    (not through the CPU twin): a sky miss, a near occluder, a hit exactly
 *    at each interval's end and one float past it, a far hit, and rays split
 *    by direction between a near and a far surface. Then a floor that blends
 *    two levels: every ray lands in both, in each level's own cascade.
 * 3. 65,536 rays into one probe: more than a direction's sums can hold.
 * 4. Pools too small: probes missing in the middle of a ray's cascades, and
 *    pixels without a first-cascade probe.
 * 5. One set of deposits through three screen sizes.
 * 6. The default settings, on a device with the larger buffers they need.
 * 7. Passes with more threads than one row of workgroups: every thread gets
 *    its own number. The deposit passes only need rows beyond 4 million
 *    threads, so this scene asks for rows of 7 workgroups.
 *
 * Correctness only, nothing timed.
 * `pnpm test:gpu --filter rc-split-deposit`
 */

import { GILimitError } from '../../../../packages/ddgi-core/src/platform/contract/errors.ts';
import { cascadeOfDistance, intervalEnds, keyOf, levelsOf, parentCell, surfaceCell } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/cells.ts';
import { depositBufferBytes, SplitRcDeposits } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/deposits.ts';
import { binOf, encodeDirection, type Vec3 } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/directions.ts';
import { LINEAR_WORKGROUP_SIZE, linearDispatch, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/dispatch.ts';
import {
    accumulateBin,
    accumulateRaysSeen,
    MAX_BIN_RAYS,
    radianceSteps,
    radianceToSteps,
    type SplitRcHistorySettings,
} from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/history.ts';
import { splitRcLayout } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/layout.ts';
import { SplitRcProbes } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/probes.ts';
import { SplitRcRays } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/rays.ts';
import { resolveSplitRcSettings, type SplitRcSettings } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/settings.ts';
import { RESULT_BYTES, RESULT_FLOAT, type SplitRcRayJob, type SplitRcTransport } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
import {
    BIN_DEPOSIT_BYTES,
    BIN_DEPOSIT_WORD,
    BIN_SUMS_BYTES,
    BIN_SUMS_FLOAT,
    PROBE_LIGHT_BYTES,
    PROBE_LIGHT_WORD,
} from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/deposits.ts';
import { splitRcMathWgsl } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/math.ts';
import { NO_RAY, RAY_BYTES, RAY_FLOAT } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/wgsl/rays.ts';
import { assert, drainDevice, runGpuTest, watchDevice } from '../../client.ts';
import { asFloats, floorCells, pixelProbes, readState, roomSurfaces, seenFrom, slotsByKey, TestScreen, type Pixel, type StoreState } from '../rc-split-shared/probes.ts';
import { Mismatches, readBuffer, seededRandom } from '../rc-split-shared/util.ts';

// ---------------------------------------------------------------------------
// The fixture transport
// ---------------------------------------------------------------------------

/** A ray's result as the transport writes it: radiance in rgb, hit distance (-1 for a miss). */
type Result = readonly [number, number, number, number];

/** The rule the fixture makes its results by. */
type FixtureRule =
    /** Every ray gets the same result. */
    | { kind: 'uniform'; result: Result }
    /** Rays that point towards +x get one result, the others another. */
    | { kind: 'split'; towardsX: Result; away: Result }
    /** Each ray gets its own: a miss, a hit anywhere from 1 mm to 100 m, or a hit at an interval's end; dark, bright, far past the cap, or not a finite number. */
    | { kind: 'mixed'; seed: number };

const FIXTURE_KIND = { uniform: 0, split: 1, mixed: 2 } as const;
const FIXTURE_BYTES = 48;
const FIXTURE_WORKGROUP_SIZE = 64;

function fixtureWgsl(settings: SplitRcSettings): string {
    return /* wgsl */ `
${splitRcMathWgsl(settings)}

struct Ray { origin: vec3f, tMin: f32, direction: vec3f, tMax: f32 }
struct Fixture { kind: u32, seed: u32, first: vec4f, second: vec4f }
@group(0) @binding(0) var<storage, read> rays: array<Ray>;
@group(0) @binding(1) var<storage, read_write> results: array<vec4f>;
@group(0) @binding(2) var<uniform> fixture: Fixture;

fn unit(bits: u32) -> f32 {
    return f32(bits >> 8u) / 16777216.0;
}

fn mixedResult(lane: u32) -> vec4f {
    let a = splitRcPcg3d(vec3u(lane, fixture.seed, 77u));
    let b = splitRcPcg3d(vec3u(lane, fixture.seed, 78u));

    // A hit from 1 mm to 100 m, spread evenly over the decades.
    var distance = pow(10.0, unit(a.x) * 5.0 - 3.0);
    let place = a.y % 8u;
    if (place == 0u) {
        distance = -1.0;
    } else if (place <= 2u) {
        // Exactly at the far end of a cascade's interval in one of the first four levels of
        // detail, or one float step to either side of it.
        var end = splitRcProbeSpacing(i32(a.z % 4u), 0u) * SPLIT_RC_INTERVAL_SCALE;
        for (var cascade = 0u; cascade < (a.z >> 8u) % (SPLIT_RC_CASCADES - 1u); cascade++) {
            end *= SPLIT_RC_LENGTH_SCALE;
        }
        distance = bitcast<f32>(bitcast<u32>(end) + (a.z >> 16u) % 3u - 1u);
    }

    var radiance = vec3f(unit(b.x), unit(b.y), unit(b.z)) * 2.0;
    let brightness = (a.y >> 8u) % 16u;
    if (brightness == 0u) {
        // Far past the cap of 500.
        radiance *= 1000.0;
    } else if (brightness == 1u) {
        radiance = vec3f(0.0);
    } else if (brightness == 2u) {
        // Nothing a transport should return, but the deposit must not wrap on it.
        radiance.y = -radiance.y;
    } else if (brightness == 3u) {
        // Around half a step of the sums: some channels round to one step, some to none.
        radiance *= 0.00003;
    } else if (brightness == 4u) {
        // Not a number, as a broken transport might return. Built from a runtime value: WGSL
        // refuses a constant that is not finite.
        radiance.z = bitcast<f32>(0x7fc00000u | (b.x & 1u));
    } else if (brightness == 5u) {
        // An infinite distance.
        distance = bitcast<f32>(0x7f800000u | (b.x & 0u));
    }
    return vec4f(radiance, distance);
}

@compute @workgroup_size(${FIXTURE_WORKGROUP_SIZE})
fn trace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = id.y * workgroups.x * ${FIXTURE_WORKGROUP_SIZE}u + id.x;
    if (lane >= arrayLength(&results)) {
        return;
    }
    if (fixture.kind == ${FIXTURE_KIND.uniform}u) {
        results[lane] = fixture.first;
    } else if (fixture.kind == ${FIXTURE_KIND.split}u) {
        results[lane] = select(fixture.second, fixture.first, rays[lane].direction.x > 0.0);
    } else {
        results[lane] = mixedResult(lane);
    }
}
`;
}

/** A transport that traces nothing: it writes each ray's result from the rule last set. */
class FixtureTransport implements SplitRcTransport {
    /** Rays passed to the last `encode`, to check the job the solver hands over. */
    lastJobCount = 0;

    private constructor(
        private readonly device: GPUDevice,
        private readonly pipeline: GPUComputePipeline,
        private readonly constants: GPUBuffer,
    ) {}

    static async create(device: GPUDevice, settings: SplitRcSettings): Promise<FixtureTransport> {
        const pipeline = await device.createComputePipelineAsync({
            layout: 'auto',
            compute: { module: device.createShaderModule({ code: fixtureWgsl(settings) }), entryPoint: 'trace' },
        });
        const constants = device.createBuffer({ size: FIXTURE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        return new FixtureTransport(device, pipeline, constants);
    }

    set(rule: FixtureRule): void {
        const data = new ArrayBuffer(FIXTURE_BYTES);
        const words = new Uint32Array(data);
        const floats = new Float32Array(data);
        words[0] = FIXTURE_KIND[rule.kind];
        if (rule.kind === 'uniform') floats.set(rule.result, 4);
        if (rule.kind === 'split') {
            floats.set(rule.towardsX, 4);
            floats.set(rule.away, 8);
        }
        if (rule.kind === 'mixed') words[1] = rule.seed;
        this.device.queue.writeBuffer(this.constants, 0, data);
    }

    beginFrame(): void {}

    encode(encoder: GPUCommandEncoder, job: SplitRcRayJob): void {
        this.lastJobCount = job.count;
        const group = this.device.createBindGroup({
            layout: this.pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: job.rays } },
                { binding: 1, resource: { buffer: job.results } },
                { binding: 2, resource: { buffer: this.constants } },
            ],
        });
        const pass = encoder.beginComputePass({ label: 'fixture transport' });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(...linearDispatch(job.count, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    dispose(): void {
        this.constants.destroy();
    }
}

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
    const store = await SplitRcProbes.create(device, settings);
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

/** What the probes hold after a frame is accumulated. The next frame's history starts from it. */
interface LightState {
    /** `SplitRcBinSums` of the directions read back (see `FrameState.firstBin`), as floats and as their bits. */
    binSums: Float32Array;
    binSumBits: Uint32Array;
    /** `SplitRcProbeLight` of every probe slot, as words and as floats. */
    probeLightWords: Uint32Array;
    probeLightFloats: Float32Array;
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
    /** `SplitRcBinDeposit` of the directions read back, after the deposit and before accumulating. */
    binDeposits: Uint32Array;
    /** `SplitRcProbeLight` of every probe slot at that point. */
    probeLightAtDeposit: Uint32Array;
    /** The frame's sums again, after accumulating. */
    binDepositsAfter: Uint32Array;
    after: LightState;
}

const depositWords = BIN_DEPOSIT_BYTES / 4;
const sumFloats = BIN_SUMS_BYTES / 4;
const lightWords = PROBE_LIGHT_BYTES / 4;
const rayFloats = RAY_BYTES / 4;
const resultFloats = RESULT_BYTES / 4;

/**
 * A frame: rebuilds the probes for a screen, generates and "traces" its
 * rays, deposits them and reads the frame's sums back; then accumulates and
 * reads the history back. Directions are read from cascade `fromCascade` on.
 */
async function runFrame(rig: Rig, screen: TestScreen, pixels: readonly Pixel[], camera: Vec3, rule: FixtureRule, fromCascade = 0): Promise<FrameState> {
    const { device, store, rays, deposits, fixture } = rig;
    screen.write(pixels);
    fixture.set(rule);
    const encoder = device.createCommandEncoder();
    store.rebuild(encoder, screen.screen, camera);
    rays.generate(encoder, screen.screen);
    fixture.beginFrame();
    deposits.deposit(encoder, screen.screen, fixture);
    device.queue.submit([encoder.finish()]);

    const rayBuffers = rays.buffers;
    const results = deposits.results;
    assert(rayBuffers && results && rays.grid, 'the frame should have made ray and result buffers');
    assert(fixture.lastJobCount === rays.grid.lanes, `the transport was handed ${fixture.lastJobCount} rays for ${rays.grid.lanes} lanes`);
    assert(results.size === rays.grid.lanes * RESULT_BYTES, `the results buffer holds ${results.size} bytes for ${rays.grid.lanes} lanes`);

    const firstBin = store.layout.cascades[fromCascade].binOffset;
    const binCount = store.layout.bins - firstBin;
    const readDeposits = () => readBuffer(device, deposits.buffers.binDeposits, binCount * BIN_DEPOSIT_BYTES, firstBin * BIN_DEPOSIT_BYTES);
    const [rayData, sourceData, resultData, depositData, lightData] = await Promise.all([
        readBuffer(device, rayBuffers.rays),
        readBuffer(device, rayBuffers.raySources),
        readBuffer(device, results),
        readDeposits(),
        readBuffer(device, deposits.buffers.probeLight),
    ]);
    const probes = await readState(device, store);

    const second = device.createCommandEncoder();
    deposits.accumulate(second);
    device.queue.submit([second.finish()]);
    const [sumsData, lightAfter, depositsAfter] = await Promise.all([
        readBuffer(device, deposits.buffers.binSums, binCount * BIN_SUMS_BYTES, firstBin * BIN_SUMS_BYTES),
        readBuffer(device, deposits.buffers.probeLight),
        readDeposits(),
    ]);
    return {
        probes,
        rays: new Float32Array(rayData),
        sources: new Uint32Array(sourceData),
        results: new Float32Array(resultData),
        firstBin,
        binDeposits: new Uint32Array(depositData),
        probeLightAtDeposit: new Uint32Array(lightData),
        binDepositsAfter: new Uint32Array(depositsAfter),
        after: {
            binSums: new Float32Array(sumsData),
            binSumBits: new Uint32Array(sumsData),
            probeLightWords: new Uint32Array(lightAfter),
            probeLightFloats: new Float32Array(lightAfter),
        },
    };
}

// ---------------------------------------------------------------------------
// The check against the CPU
// ---------------------------------------------------------------------------

/** How close, in bins, a direction may be to a bin's edge before the bins on both sides count as possible. */
const BIN_MARGIN = 1e-3;

/** How far a float the GPU computed in a few steps may be from the CPU's, relative to its size. */
const FLOAT_TOLERANCE = 2e-6;

/**
 * The bins of a cascade a direction could land in: its bin by the CPU, first,
 * and the neighbours whose edge it is within `BIN_MARGIN` of.
 */
function candidateBins(direction: Vec3, theta: number): number[] {
    const [u, v] = encodeDirection(direction);
    const columnCount = 2 * theta;
    const column = Math.min(Math.floor(u * columnCount), columnCount - 1);
    const row = Math.min(Math.floor(v * theta), theta - 1);
    const columns = [column];
    if (direction[0] === 0 && direction[1] === 0) {
        // Straight along the pole: the angle around it is anyone's guess.
        for (let other = 0; other < columnCount; other++) if (other !== column) columns.push(other);
    } else {
        const along = u * columnCount - column;
        if (along < BIN_MARGIN) columns.push((column + columnCount - 1) % columnCount);
        if (along > 1 - BIN_MARGIN) columns.push((column + 1) % columnCount);
    }
    const rows = [row];
    const up = v * theta - row;
    if (up < BIN_MARGIN && row > 0) rows.push(row - 1);
    if (up > 1 - BIN_MARGIN && row < theta - 1) rows.push(row + 1);
    return rows.flatMap((r) => columns.map((c) => r * columnCount + c));
}

function isClose(gpu: number, cpu: number): boolean {
    return Math.abs(gpu - cpu) <= FLOAT_TOLERANCE * Math.abs(cpu) + 1e-12;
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
    /** Rays clamped at the cap. */
    raysPastTheCap: number;
    /** Rays whose result was not a finite number, which deposit nothing. */
    raysDropped: number;
    /** Probes a ray should have deposited into that the cascade's full pool lacked. */
    missingProbes: number;
    /** Rays that skipped a missing probe and still deposited into a cascade above it. */
    depositsAboveAMissingProbe: number;
    /** Directions left out of the comparison because a ray was within `BIN_MARGIN` of their edge. */
    uncertainBins: number;
    /** Directions of living probes compared after accumulating. */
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
}

/**
 * Checks a frame against the CPU functions (see the top of the file).
 * `previous` is what the probes held after the frame before, or null for a
 * first frame.
 */
function checkFrame(what: string, rig: Rig, screen: TestScreen, pixels: readonly Pixel[], camera: Vec3, state: FrameState, previous: LightState | null): FrameStats {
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
        raysPastTheCap: 0,
        raysDropped: 0,
        missingProbes: 0,
        depositsAboveAMissingProbe: 0,
        uncertainBins: 0,
        binsCompared: 0,
        newProbesInUsedSlots: 0,
        heldBins: 0,
        shrunkBins: 0,
        binsAtTheHeldLimit: 0,
        mostRaysInABin: 0,
    };

    // ---- what the frame's rays should add ----
    const expected = new Float64Array(binCount * depositWords);
    const uncertain = new Uint8Array(binCount);
    const expectedDeposited = new Uint32Array(layout.slots);
    for (let lane = 0; lane < state.sources.length; lane++) {
        const source = state.sources[lane];
        if (source === NO_RAY) continue;
        const surface = pixels[source];
        assert(surface, `${what}: lane ${lane} traces from pixel ${source}, which has no surface`);
        stats.rays += 1;
        const rayBase = lane * rayFloats + RAY_FLOAT.direction;
        const direction: Vec3 = [state.rays[rayBase], state.rays[rayBase + 1], state.rays[rayBase + 2]];
        const resultBase = lane * resultFloats;
        const radiance = [0, 1, 2].map((channel) => state.results[resultBase + RESULT_FLOAT.radiance + channel]);
        const distance = state.results[resultBase + RESULT_FLOAT.distance];
        if (![...radiance, distance].every(Number.isFinite)) {
            stats.raysDropped += 1;
            continue;
        }
        const steps = radiance.map((channel) => radianceToSteps(channel, history));
        if (radiance.some((channel) => channel > history.maxRadiance)) stats.raysPastTheCap += 1;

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
                expectedDeposited[slotOffset + slot] += 1;
                if (cascade === hitCascade) stats.radianceDeposits[cascade] += 1;
                else stats.passedDeposits[cascade] += 1;
                const firstOfProbe = binOffset + slot * bins - firstBin;
                // The default-size scene reads back only the last cascade's directions.
                if (firstOfProbe < 0) continue;
                const candidates = candidateBins(direction, theta);
                assert(candidates[0] === binOf(direction, theta), 'the first candidate bin should be the direction\'s own');
                if (candidates.length > 1) for (const bin of candidates) uncertain[firstOfProbe + bin] = 1;
                const base = (firstOfProbe + candidates[0]) * depositWords;
                expected[base + BIN_DEPOSIT_WORD.rays] += 1;
                if (cascade === hitCascade) {
                    for (let channel = 0; channel < 3; channel++) expected[base + BIN_DEPOSIT_WORD.radiance + channel] += steps[channel];
                } else {
                    expected[base + BIN_DEPOSIT_WORD.passed] += 1;
                }
            }
        }
    }

    // ---- after the deposit: the frame's sums, and each probe's ray count ----
    for (let bin = 0; bin < binCount; bin++) {
        const base = bin * depositWords;
        stats.mostRaysInABin = Math.max(stats.mostRaysInABin, expected[base + BIN_DEPOSIT_WORD.rays]);
        if (uncertain[bin]) {
            stats.uncertainBins += 1;
            continue;
        }
        for (let word = 0; word < depositWords; word++) {
            wrong.expect(state.binDeposits[base + word] === expected[base + word], () => `direction ${firstBin + bin}, word ${word} of the frame's sums: ${state.binDeposits[base + word]}, CPU ${expected[base + word]}`);
        }
    }
    // The model above adds every ray; the GPU stops at the cap. These scenes must stay below it.
    assert(stats.mostRaysInABin <= MAX_BIN_RAYS, `${what}: a direction got ${stats.mostRaysInABin} rays, more than the ${MAX_BIN_RAYS} this check can model`);
    for (let probe = 0; probe < layout.slots; probe++) {
        const deposited = state.probeLightAtDeposit[probe * lightWords + PROBE_LIGHT_WORD.deposited];
        wrong.expect(deposited === expectedDeposited[probe], () => `probe slot ${probe} counts ${deposited} rays deposited, CPU ${expectedDeposited[probe]}`);
    }
    wrong.assertNone(`${what}: the frame's sums after the deposit`);

    // ---- after accumulating: the history ----
    wrong.expect(state.binDepositsAfter.every((word) => word === 0), () => 'the frame\'s sums are not empty after accumulating');
    const { after } = state;
    for (const [cascade, { slotOffset, capacity, binOffset, bins }] of layout.cascades.entries()) {
        for (let slot = 0; slot < capacity; slot++) {
            const probe = slotOffset + slot;
            const record = state.probes.cascades[cascade].record(slot);
            const alive = record.alive === frameNumber;
            const isNew = record.born === frameNumber;
            const seenAt = probe * lightWords + PROBE_LIGHT_WORD.raysSeen;
            const seenBefore = previous ? previous.probeLightFloats[seenAt] : 0;
            wrong.expect(after.probeLightWords[probe * lightWords + PROBE_LIGHT_WORD.deposited] === 0, () => `probe slot ${probe}'s frame count is not empty after accumulating`);
            if (alive) {
                const seen = accumulateRaysSeen(isNew ? null : seenBefore, expectedDeposited[probe], history);
                wrong.expect(isClose(after.probeLightFloats[seenAt], seen), () => `cascade ${cascade}, slot ${slot} has seen ${after.probeLightFloats[seenAt]} rays, CPU ${seen} (new: ${isNew}, before: ${seenBefore})`);
                if (isNew && seenBefore > 0) stats.newProbesInUsedSlots += 1;
            } else {
                wrong.expect(after.probeLightFloats[seenAt] === seenBefore, () => `cascade ${cascade}, slot ${slot} holds no probe, but its rays seen changed from ${seenBefore} to ${after.probeLightFloats[seenAt]}`);
            }

            const firstOfProbe = binOffset + slot * bins - firstBin;
            if (firstOfProbe < 0) continue;
            for (let bin = firstOfProbe; bin < firstOfProbe + bins; bin++) {
                const base = bin * sumFloats;
                if (!alive) {
                    for (let float = 0; float < sumFloats; float++) {
                        const before = previous ? previous.binSumBits[base + float] : 0;
                        wrong.expect(after.binSumBits[base + float] === before, () => `direction ${firstBin + bin} belongs to no probe, but its history changed`);
                    }
                    continue;
                }
                if (uncertain[bin]) continue;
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
                const depositBase = bin * depositWords;
                const sums = accumulateBin(
                    before,
                    {
                        radiance: [expected[depositBase + BIN_DEPOSIT_WORD.radiance], expected[depositBase + BIN_DEPOSIT_WORD.radiance + 1], expected[depositBase + BIN_DEPOSIT_WORD.radiance + 2]],
                        passed: expected[depositBase + BIN_DEPOSIT_WORD.passed],
                        rays: expected[depositBase + BIN_DEPOSIT_WORD.rays],
                    },
                    history,
                );
                const cpu = [sums.radiance[0], sums.radiance[1], sums.radiance[2], sums.passed, sums.rays];
                const order = [BIN_SUMS_FLOAT.radiance, BIN_SUMS_FLOAT.radiance + 1, BIN_SUMS_FLOAT.radiance + 2, BIN_SUMS_FLOAT.passed, BIN_SUMS_FLOAT.rays];
                order.forEach((float, index) => {
                    wrong.expect(isClose(after.binSums[base + float], cpu[index]), () => `cascade ${cascade}, slot ${slot}, direction ${bin - firstOfProbe}, float ${float} of the history: ${after.binSums[base + float]}, CPU ${cpu[index]} (new: ${isNew}, rays before: ${before?.rays})`);
                });
            }
        }
    }
    wrong.assertNone(`${what}: the history after accumulating`);
    // The skipped directions must stay a small share, or the checks above cover little.
    assert(stats.uncertainBins < Math.max(binCount * 0.01, 1), `${what}: ${stats.uncertainBins} of ${binCount} directions left out as too close to a bin's edge`);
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
        raysPastTheCap: total.raysPastTheCap + frame.raysPastTheCap,
        raysDropped: total.raysDropped + frame.raysDropped,
        missingProbes: total.missingProbes + frame.missingProbes,
        depositsAboveAMissingProbe: total.depositsAboveAMissingProbe + frame.depositsAboveAMissingProbe,
        uncertainBins: total.uncertainBins + frame.uncertainBins,
        binsCompared: total.binsCompared + frame.binsCompared,
        newProbesInUsedSlots: total.newProbesInUsedSlots + frame.newProbesInUsedSlots,
        heldBins: total.heldBins + frame.heldBins,
        shrunkBins: total.shrunkBins + frame.shrunkBins,
        binsAtTheHeldLimit: total.binsAtTheHeldLimit + frame.binsAtTheHeldLimit,
        mostRaysInABin: Math.max(total.mostRaysInABin, frame.mostRaysInABin),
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
        let previous: LightState | null = null;
        for (const [index, camera] of [home, home, home, moved, moved, home, home].entries()) {
            const pixels = seenFrom(rig.store.settings, surfaces, camera);
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 100 * rayStride + index });
            total = addStats(total, checkFrame(`room, stride ${rayStride}, frame ${index + 1}`, rig, screen, pixels, camera, state, previous));
            previous = state.after;
        }
        assert(total, 'the room ran no frames');
        // The scene must reach every case the check is there for.
        const last = total.radianceDeposits.length - 1;
        assert(total.radianceDeposits.every((count) => count > 0), `some cascade got no ray's radiance: ${total.radianceDeposits}`);
        assert(total.passedDeposits.slice(0, last).every((count) => count > 0), `some cascade below the last saw no ray pass: ${total.passedDeposits}`);
        assert(total.passedDeposits[last] === 0, `${total.passedDeposits[last]} rays "passed" the last cascade, which has no far end`);
        assert(total.raysOnTwoLevels > 0, 'no ray was deposited into two levels of detail');
        assert(total.raysPastTheCap > 0, 'no ray was brighter than the cap');
        assert(total.raysDropped > 0, 'no ray had a result that was not a finite number');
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

/** The frame's sums of one cascade, added over all its directions. */
interface CascadeTotals {
    radiance: [number, number, number];
    passed: number;
    rays: number;
}

function cascadeTotals(rig: Rig, state: FrameState): CascadeTotals[] {
    return rig.store.layout.cascades.map(({ binOffset, capacity, bins }) => {
        const totals: CascadeTotals = { radiance: [0, 0, 0], passed: 0, rays: 0 };
        for (let bin = binOffset; bin < binOffset + capacity * bins; bin++) {
            const base = (bin - state.firstBin) * depositWords;
            for (let channel = 0; channel < 3; channel++) totals.radiance[channel] += state.binDeposits[base + BIN_DEPOSIT_WORD.radiance + channel];
            totals.passed += state.binDeposits[base + BIN_DEPOSIT_WORD.passed];
            totals.rays += state.binDeposits[base + BIN_DEPOSIT_WORD.rays];
        }
        return totals;
    });
}

/** What a group of rays with one result must add to the cascades, by the paper's rule (section 5). */
function addGroup(expected: CascadeTotals[], rays: number, result: Result, hitCascade: number, history: SplitRcHistorySettings): void {
    expected.forEach((totals, cascade) => {
        // A nearer cascade saw the ray pass. The hit's cascade gets its radiance. A farther one learns nothing.
        if (cascade > hitCascade) return;
        totals.rays += rays;
        if (cascade < hitCascade) totals.passed += rays;
        else for (let channel = 0; channel < 3; channel++) totals.radiance[channel] += rays * radianceToSteps(result[channel], history);
    });
}

/**
 * After a first frame in which every ray had the same result: every
 * direction that got rays holds that result's interval, exactly.
 */
function expectUniformHistory(what: string, rig: Rig, state: FrameState, result: Result, hitCascade: number): void {
    const { layout } = rig.store;
    const { history } = rig.deposits;
    const steps = radianceSteps(history.maxRadiance);
    const stored = [0, 1, 2].map((channel) => radianceToSteps(result[channel], history) / steps);
    const wrong = new Mismatches();
    for (const [cascade, { slotOffset, capacity, binOffset, bins }] of layout.cascades.entries()) {
        for (let slot = 0; slot < capacity; slot++) {
            if (state.probes.cascades[cascade].record(slot).alive !== state.probes.frame) continue;
            const seen = state.after.probeLightFloats[(slotOffset + slot) * lightWords + PROBE_LIGHT_WORD.raysSeen];
            let raysOfProbe = 0;
            for (let bin = 0; bin < bins; bin++) {
                const base = (binOffset + slot * bins + bin - state.firstBin) * sumFloats;
                const rays = state.after.binSums[base + BIN_SUMS_FLOAT.rays];
                raysOfProbe += rays;
                if (rays === 0) continue;
                const radiance = [0, 1, 2].map((channel) => state.after.binSums[base + BIN_SUMS_FLOAT.radiance + channel] / rays);
                const transmittance = state.after.binSums[base + BIN_SUMS_FLOAT.passed] / rays;
                const where = `${what}: cascade ${cascade}, slot ${slot}, direction ${bin}`;
                if (cascade < hitCascade) {
                    wrong.expect(transmittance === 1 && radiance.every((channel) => channel === 0), () => `${where} is before the hit: transmittance ${transmittance}, radiance ${radiance}`);
                } else {
                    wrong.expect(transmittance === 0, () => `${where} holds the hit: transmittance ${transmittance}`);
                    wrong.expect(radiance.every((channel, index) => isClose(channel, stored[index])), () => `${where} holds the hit: radiance ${radiance}, expected ${stored}`);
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
    const { history } = rig.deposits;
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
        let previous: LightState | null = null;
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
                // Every case starts from nothing: after a reset every probe is new, so its history
                // is the frame's rays alone. Slots the case leaves empty keep the case before's sums.
                rig.store.reset();
                const state = await runFrame(rig, screen, pixels, camera, rule);
                const stats = checkFrame(`level ${level}, ${what}`, rig, screen, pixels, camera, state, previous);
                previous = state.after;
                assert(stats.rays === pixels.length && stats.missingProbes === 0, `level ${level}, ${what}: ${stats.rays} rays for ${pixels.length} pixels, ${stats.missingProbes} probes missing`);
                cases.push(`level ${level}, ${what}`);
                return state;
            };
            const expectTotals = (what: string, state: FrameState, expected: CascadeTotals[]) => {
                const totals = cascadeTotals(rig, state);
                assert(JSON.stringify(totals) === JSON.stringify(expected), `level ${level}, ${what}: the cascades' sums are ${JSON.stringify(totals)}, the paper's rule gives ${JSON.stringify(expected)}`);
            };
            const noTotals = (): CascadeTotals[] => layout.cascades.map(() => ({ radiance: [0, 0, 0], passed: 0, rays: 0 }));

            // Every ray the same: (name, result, the cascade the paper's rule gives the hit to).
            const uniform: [string, Result, number][] = [
                // rc-native-core's uniform sky: a miss passes every interval but the last, which takes the sky.
                ['a sky miss', [0.4, 0.2, 0.1, -1], last],
                // rc-native-core's opaque near surface: the first interval is blocked, the others learn nothing.
                ['a near occluder', [0.05, 0.4, 0.1, ends[0] * 0.25], 0],
                ['a hit far beyond the last interval\'s start', [0.3, 0.3, 0.9, ends[last - 1] * 100], last],
            ];
            // rc-native-core's exact boundary: a hit at an interval's end belongs to that interval and no other.
            ends.forEach((end, cascade) => {
                uniform.push([`a hit exactly at the end of cascade ${cascade}`, [0.1, 0.6, 0.3, end], cascade]);
                uniform.push([`a hit one float past the end of cascade ${cascade}`, [0.1, 0.6, 0.3, nextFloat(end)], cascade + 1]);
            });
            for (const [what, result, hitCascade] of uniform) {
                const state = await run(what, { kind: 'uniform', result });
                const expected = noTotals();
                addGroup(expected, pixels.length, result, hitCascade, history);
                expectTotals(what, state, expected);
                expectUniformHistory(`level ${level}, ${what}`, rig, state, result, hitCascade);
            }

            // rc-native-core's split: near red towards +x, distant blue the other way.
            const towardsX: Result = [0.6, 0, 0, ends[0] * 0.25];
            const away: Result = [0, 0, 0.4, ends[1] * 3];
            const state = await run('rays split between a near and a far surface', { kind: 'split', towardsX, away });
            let raysTowardsX = 0;
            for (let lane = 0; lane < state.sources.length; lane++) {
                if (state.sources[lane] !== NO_RAY && state.rays[lane * rayFloats + RAY_FLOAT.direction] > 0) raysTowardsX += 1;
            }
            assert(raysTowardsX > pixels.length * 0.3 && raysTowardsX < pixels.length * 0.7, `${raysTowardsX} of ${pixels.length} rays point towards +x`);
            const expected = noTotals();
            addGroup(expected, raysTowardsX, towardsX, 0, history);
            addGroup(expected, pixels.length - raysTowardsX, away, 2, history);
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
            previous = state.after;
            assert(stats.rays === blended.length && stats.raysOnTwoLevels === blended.length && stats.missingProbes === 0, `two levels, ${what}: ${stats.rays} rays, ${stats.raysOnTwoLevels} on two levels, for ${blended.length} pixels`);
            const expected: CascadeTotals[] = layout.cascades.map(() => ({ radiance: [0, 0, 0], passed: 0, rays: 0 }));
            for (const hitCascade of hitCascades) addGroup(expected, blended.length, result, hitCascade, history);
            const totals = cascadeTotals(rig, state);
            assert(JSON.stringify(totals) === JSON.stringify(expected), `two levels, ${what}: the cascades' sums are ${JSON.stringify(totals)}, the paper's rule in both levels gives ${JSON.stringify(expected)}`);
            cases.push(`two levels, ${what}`);
        }
        return { cases: cases.length, raysPerCase: surfaces.length };
    } finally {
        screen.destroy();
        disposeRig(rig);
    }
}

// ---------------------------------------------------------------------------
// Scene 3: more rays than a direction's sums can hold
// ---------------------------------------------------------------------------

async function capChecks(device: GPUDevice) {
    const rig = await createRig(device, { ...ROOM_SETTINGS, maxProbes: 1024 });
    const screen = new TestScreen(device, 256, 256);
    const { settings, layout } = rig.store;
    const { history } = rig.deposits;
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
        const flooded: Record<string, number[]> = {};

        // A miss, which passes three cascades and lights the last; and a hit in the first interval
        // twice as bright as the cap, with one channel below half a step.
        const cases: [string, Result, number][] = [
            ['sky', [0.4, 0.2, 0.1, -1], last],
            ['bright', [1000, 0.5, 0.00002, ends[0] * 0.25], 0],
        ];
        for (const [what, result, hitCascade] of cases) {
            rig.store.reset();
            const state = await runFrame(rig, screen, pixels, camera, { kind: 'uniform', result });
            const steps = [0, 1, 2].map((channel) => radianceToSteps(result[channel], history));
            const wrong = new Mismatches();
            flooded[what] = [];
            for (const [cascade, { slotOffset, capacity, binOffset, bins }] of layout.cascades.entries()) {
                let probes = 0;
                let directionsPastTheCap = 0;
                for (let slot = 0; slot < capacity; slot++) {
                    if (state.probes.cascades[cascade].record(slot).alive !== state.probes.frame) continue;
                    probes += 1;
                    const light = (slotOffset + slot) * lightWords;
                    const reached = cascade <= hitCascade;
                    let raysOfProbe = 0;
                    for (let bin = 0; bin < bins; bin++) {
                        const index = binOffset + slot * bins + bin;
                        const word = (offset: number) => state.binDeposits[index * depositWords + offset];
                        const rays = word(BIN_DEPOSIT_WORD.rays);
                        raysOfProbe += rays;
                        if (rays > MAX_BIN_RAYS) directionsPastTheCap += 1;
                        // Only the first MAX_BIN_RAYS rays count, in the frame's sums and in the history.
                        const counted = Math.min(rays, MAX_BIN_RAYS);
                        const where = `${what}: cascade ${cascade}, direction ${bin} with ${rays} rays`;
                        const expectedPassed = cascade < hitCascade ? counted : 0;
                        wrong.expect(word(BIN_DEPOSIT_WORD.passed) === expectedPassed, () => `${where}: ${word(BIN_DEPOSIT_WORD.passed)} passed, expected ${expectedPassed}`);
                        for (let channel = 0; channel < 3; channel++) {
                            const expectedSum = cascade === hitCascade ? counted * steps[channel] : 0;
                            wrong.expect(word(BIN_DEPOSIT_WORD.radiance + channel) === expectedSum, () => `${where}: channel ${channel} sums to ${word(BIN_DEPOSIT_WORD.radiance + channel)}, expected ${expectedSum}`);
                        }
                        const sums = index * sumFloats;
                        wrong.expect(state.after.binSums[sums + BIN_SUMS_FLOAT.rays] === counted, () => `${where}: the history holds ${state.after.binSums[sums + BIN_SUMS_FLOAT.rays]} rays, expected ${counted}`);
                        if (counted > 0 && cascade === hitCascade) {
                            const red = state.after.binSums[sums + BIN_SUMS_FLOAT.radiance] / counted;
                            const stored = steps[0] / radianceSteps(history.maxRadiance);
                            wrong.expect(isClose(red, stored), () => `${where}: the history's mean red is ${red}, expected ${stored}`);
                        }
                    }
                    // Every ray is counted for its probe, also those past a direction's cap.
                    const expectedRays = reached ? rayCount : 0;
                    wrong.expect(raysOfProbe === expectedRays, () => `${what}: cascade ${cascade}'s directions count ${raysOfProbe} rays, expected ${expectedRays}`);
                    wrong.expect(state.probeLightAtDeposit[light + PROBE_LIGHT_WORD.deposited] === expectedRays, () => `${what}: cascade ${cascade}'s probe counts ${state.probeLightAtDeposit[light + PROBE_LIGHT_WORD.deposited]} rays, expected ${expectedRays}`);
                    wrong.expect(state.after.probeLightFloats[light + PROBE_LIGHT_WORD.raysSeen] === expectedRays, () => `${what}: cascade ${cascade}'s probe has seen ${state.after.probeLightFloats[light + PROBE_LIGHT_WORD.raysSeen]} rays, expected ${expectedRays}`);
                }
                wrong.expect(probes === 1, () => `${what}: cascade ${cascade} has ${probes} probes for one cell`);
                flooded[what].push(directionsPastTheCap);
            }
            wrong.expect(state.binDepositsAfter.every((word) => word === 0), () => `${what}: the frame's sums are not empty after accumulating`);
            wrong.assertNone(`more rays than a direction holds, ${what}`);
            assert(flooded[what][0] > 0, `${what}: no direction of the first cascade got more than ${MAX_BIN_RAYS} rays`);
        }
        // The largest sum the cap allows: MAX_BIN_RAYS rays at the cap.
        const largestSum = MAX_BIN_RAYS * radianceToSteps(history.maxRadiance, history);
        assert(largestSum <= 2 ** 32 - 1 && largestSum > 2 ** 31, `the largest sum is ${largestSum}`);
        return { rays: rayCount, directionsPastTheCapPerCascade: flooded, largestSum };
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
        let previous: LightState | null = null;
        for (const frame of [1, 2]) {
            const state = await runFrame(rig, sparse, pixels, camera, { kind: 'mixed', seed: 40 + frame });
            total = addStats(total, checkFrame(`a full second cascade, frame ${frame}`, rig, sparse, pixels, camera, state, previous));
            previous = state.after;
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
        let previous: LightState | null = null;
        for (const [index, [width, height]] of [[96, 64], [61, 37], [130, 70]].entries()) {
            const screen = new TestScreen(device, width, height);
            try {
                const pixels = seenFrom(rig.store.settings, roomSurfaces(anchor, width, height), camera);
                const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 60 + index });
                const stats = checkFrame(`resized to ${width} x ${height}`, rig, screen, pixels, camera, state, previous);
                previous = state.after;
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

async function defaultSizeChecks(defaultDevice: GPUDevice) {
    const settings = resolveSplitRcSettings();
    const layout = splitRcLayout(settings);
    const bytes = depositBufferBytes(layout);
    const largest = Math.max(...Object.values(bytes));

    // On a device with the standard limits the storage doesn't fit, and creating it must say so.
    let refusal = 'not tried: the test device already binds buffers this large';
    if (defaultDevice.limits.maxStorageBufferBindingSize < largest) {
        const store = await SplitRcProbes.create(defaultDevice);
        const rays = await SplitRcRays.create(defaultDevice, store);
        try {
            const error = await SplitRcDeposits.create(defaultDevice, store, rays).then(
                () => null,
                (thrown: unknown) => thrown,
            );
            assert(error instanceof GILimitError, `creating the default deposits on a device with standard limits should throw a GILimitError, got ${String(error)}`);
            assert(error.limit === 'maxStorageBufferBindingSize' && error.needed === largest, `the error asks for ${error.limit} = ${error.needed}, expected maxStorageBufferBindingSize = ${largest}`);
            refusal = error.message;
        } finally {
            rays.dispose();
            store.dispose();
        }
    }

    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'no adapter for the default-size device');
    if (adapter.limits.maxStorageBufferBindingSize < largest || adapter.limits.maxBufferSize < largest) {
        return { refusal, skipped: `this adapter binds at most ${adapter.limits.maxStorageBufferBindingSize} bytes; the default settings need ${largest}` };
    }
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: largest, maxBufferSize: largest } });
    const errors = watchDevice(device);
    try {
        const rig = await createRig(device, {});
        const screen = new TestScreen(device, 256, 192);
        try {
            const camera = asFloats([12.3, 1.6, -4.1]);
            const pixels = denseFloor(settings, screen.width, screen.height, camera);
            // Only the last cascade's directions are read back (62 MB of each buffer's 165): they sit at the buffers' far end.
            const lastCascade = settings.cascades - 1;
            let total: FrameStats | null = null;
            let previous: LightState | null = null;
            for (const frame of [1, 2]) {
                const state = await runFrame(rig, screen, pixels, camera, { kind: 'mixed', seed: 70 + frame }, lastCascade);
                total = addStats(total, checkFrame(`default settings, frame ${frame}`, rig, screen, pixels, camera, state, previous));
                previous = state.after;
            }
            assert(total && total.rays > 40000 && total.radianceDeposits[lastCascade] > 0, 'the default-size frames deposited too little');
            await drainDevice(device);
            assert(errors.length === 0, `the default-size device reported: ${errors.join(' | ')}`);
            return {
                refusal,
                megabytesPerBuffer: Object.fromEntries(Object.entries(bytes).map(([name, size]) => [name, size / 2 ** 20])),
                megabytes: rig.deposits.bytes / 2 ** 20,
                rays: total.rays,
                lastCascadeDirectionsCompared: total.binsCompared,
                uncertainBins: total.uncertainBins,
            };
        } finally {
            screen.destroy();
            disposeRig(rig);
        }
    } finally {
        device.destroy();
    }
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
            early.deposits.deposit(device.createCommandEncoder(), earlyScreen.screen, early.fixture);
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
                early.deposits.deposit(device.createCommandEncoder(), otherScreen.screen, early.fixture);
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
    const cap = await capChecks(device);
    const fullPools = await fullPoolChecks(device);
    const resize = await resizeChecks(device);
    const defaultSize = await defaultSizeChecks(device);
    const dispatch = await dispatchChecks(device);
    return { room, roomEveryThirdPixel, rule, cap, fullPools, resize, defaultSize, dispatch, floatTolerance: FLOAT_TOLERANCE, binMargin: BIN_MARGIN };
});
