/**
 * The Three.js port's Split RC kernels, timed one by one, beside the rebuilt
 * solver's passes.
 *
 * three times the port's frame as one group: the port hands it all of its
 * kernels in one `renderer.compute(array)` call, which becomes one compute
 * pass with one timestamp. The gallery's `portKernels=1` (test mode only)
 * hands three the same kernels one call at a time, so each gets a pass and a
 * timestamp of its own. The port's file is not changed. Splitting the group
 * costs something itself (a pass and a submit a kernel), so the port also
 * runs grouped, and the page reports both: the sum of the kernels against the
 * group's one timestamp says what the split costs.
 *
 * Every arm runs the gallery's moving rail in a fresh copy of the gallery,
 * back to back (each frame drawn as soon as the GPU finished the one before:
 * NOTES, "The M5 Pro lowers its clock on a light frame"), several rounds
 * over, in an order that changes every round. Besides the plain arms:
 * - `lights=off` removes the scene's point lights, so neither solver traces a
 *   shadow ray or samples a light: the difference is what those cost;
 * - the rebuilt solver once without its per-pass timestamps, whose whole
 *   frame against the timed one says what timing every pass costs.
 *
 * After the measured frames each lit arm's image is captured, and the port's
 * images, grouped and by kernel, are compared with the rebuilt solver's, as
 * `rc-backends` does: splitting the port's group must not change what it
 * draws.
 *
 * This page measures. It fails only if a frame or a kernel went untimed or an
 * arm ran something other than what was asked.
 */

import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import { EXAMPLES_SITE_BASE, type AdapterSummary } from '../../contract.ts';
import { waitForRailControl, type RailCapture } from '../rc-rail/frame.ts';

const WIDTH = 640;
const HEIGHT = 360;
/** Pixels along each side of the block that traces one ray. */
const STRIDE = 2;
/** Rail tick the camera starts from, as in `rc-split-timing`. */
const FIRST_TICK = 112;
/** Frames drawn back to back before the measured ones: the probes fill, the pipelines are warm, and the GPU's clock is up. */
const WARM_FRAMES = 240;
/** The gallery's timestamp window holds 120 frames. */
const MEASURED_FRAMES = 120;
const ROUNDS = 3;

interface Arm {
    name: string;
    backend: 'split' | 'three';
    bounce: boolean;
    /** The port only: each kernel in a pass of its own, timed. */
    byKernel?: boolean;
    /** False removes the scene's point lights. */
    lights?: boolean;
    /** The rebuilt solver only: false leaves its passes untimed, for the whole frame alone. */
    timePasses?: boolean;
}

const ARMS: Arm[] = [
    { name: 'ours, bounce off', backend: 'split', bounce: false },
    { name: 'ours, bounce on', backend: 'split', bounce: true },
    { name: 'port grouped, bounce off', backend: 'three', bounce: false },
    { name: 'port grouped, bounce on', backend: 'three', bounce: true },
    { name: 'port by kernel, bounce off', backend: 'three', bounce: false, byKernel: true },
    { name: 'port by kernel, bounce on', backend: 'three', bounce: true, byKernel: true },
    { name: 'ours, bounce off, no lights', backend: 'split', bounce: false, lights: false },
    { name: 'ours, bounce on, no lights', backend: 'split', bounce: true, lights: false },
    { name: 'port by kernel, bounce off, no lights', backend: 'three', bounce: false, byKernel: true, lights: false },
    { name: 'port by kernel, bounce on, no lights', backend: 'three', bounce: true, byKernel: true, lights: false },
    { name: 'ours, bounce off, passes untimed', backend: 'split', bounce: false, timePasses: false },
];

/** Kernels the port runs a frame: 33, and the two of the second bounce. */
const PORT_KERNELS = { bounceOff: 33, bounceOn: 35 };

interface Spread {
    samples: number;
    medianMs: number | null;
}

function median(values: number[]): number | null {
    const sorted = values.filter((value) => Number.isFinite(value) && value >= 0).sort((a, b) => a - b);
    const count = sorted.length;
    return count ? (sorted[(count - 1) >> 1] + sorted[count >> 1]) / 2 : null;
}

function spread(values: number[]): Spread {
    return { samples: values.filter((value) => Number.isFinite(value) && value >= 0).length, medianMs: median(values) };
}

/** The measurement the gallery returns, with the port's kernel times `portKernels=1` adds. */
type Measurement = NonNullable<RailCapture['measurement']> & { portKernelMs: Record<string, number>[]; untimedPortKernels: number };

interface ArmRun {
    arm: string;
    round: number;
    /** From before the frame's first submit to after its last, the raster passes included. */
    wholeFrame: Spread;
    /** The solver's GPU time a frame: ours, its passes added up; the port grouped, three's one timestamp; by kernel, the kernels added up. */
    solver: Spread;
    /** Each pass of ours, or each kernel of the port's. */
    parts: Record<string, Spread>;
    probes: number[];
    capacities: number[];
}

function difference(a: RailCapture, b: RailCapture) {
    assert(a.frame === b.frame && a.width === b.width && a.height === b.height, 'image comparison does not have matching ticks and dimensions');
    let sum = 0;
    for (let i = 0; i < a.pixels.length; i += 4) {
        for (let c = i; c < i + 3; c++) sum += Math.abs(a.pixels[c] - b.pixels[c]);
    }
    return sum / (a.width * a.height * 3);
}

/** The lit and indirect images of the lit arms, by arm and round, for the comparison at the end. */
const images = new Map<string, { lit: RailCapture; indirect: RailCapture }>();

async function runArm(arm: Arm, round: number): Promise<ArmRun> {
    const frame = document.createElement('iframe');
    frame.style.cssText = `width:${WIDTH}px;height:${HEIGHT}px;border:0;display:block;`;
    const query = new URLSearchParams({
        verify: '1', scene: 'gallery', backend: arm.backend, resolve: 'native', stride: String(STRIDE),
        bounce: arm.bounce ? 'on' : 'off', passes: arm.timePasses === false ? '0' : '1',
    });
    if (arm.byKernel) query.set('portKernels', '1');
    if (arm.lights === false) query.set('lights', 'off');
    frame.src = new URL(`${EXAMPLES_SITE_BASE}11-radiance-cascades/?${query}`, location.origin).href;
    document.body.append(frame);
    try {
        const control = await waitForRailControl(frame);
        const pose = { camera: 'rail', cue: 'sequence', view: 'lit' } as const;
        await control.render({ ...pose, frame: FIRST_TICK, frames: WARM_FRAMES, advance: true, backToBack: true });
        const run = await control.render({ ...pose, frames: MEASURED_FRAMES, advance: true, measure: true, backToBack: true });
        assert(run.backend === arm.backend, `asked for ${arm.backend}, the gallery ran ${run.backend}`);
        const measured = run.measurement as Measurement | undefined;
        assert(measured, `${arm.name} returned no measurement`);
        assert(measured.timestampSupported, 'this adapter has no timestamp-query: nothing can be timed');
        assert(measured.renderWidth === WIDTH && measured.renderHeight === HEIGHT, `${arm.name} ran at ${measured.renderWidth} x ${measured.renderHeight}`);

        let frames: Record<string, number>[] = [];
        let solver = spread([]);
        if (arm.backend === 'split' && arm.timePasses !== false) {
            assert(measured.untimedFrames === 0 && measured.passMs.length === MEASURED_FRAMES,
                `${arm.name}: ${measured.passMs.length} of ${MEASURED_FRAMES} frames were timed, ${measured.untimedFrames} had no room in the timer`);
            frames = measured.passMs;
        } else if (arm.backend === 'three' && arm.byKernel) {
            const kernels = arm.bounce ? PORT_KERNELS.bounceOn : PORT_KERNELS.bounceOff;
            assert(measured.untimedPortKernels === 0 && measured.portKernelMs.length === MEASURED_FRAMES,
                `${arm.name}: ${measured.portKernelMs.length} of ${MEASURED_FRAMES} frames had kernel times, ${measured.untimedPortKernels} kernels went untimed`);
            for (const byName of measured.portKernelMs) {
                assert(Object.keys(byName).length === kernels, `${arm.name}: a frame timed ${Object.keys(byName).length} kernels, the port runs ${kernels}`);
            }
            frames = measured.portKernelMs;
        } else if (arm.backend === 'three') {
            assert(measured.gpuComputeMs.length === MEASURED_FRAMES, `${arm.name}: ${measured.gpuComputeMs.length} of ${MEASURED_FRAMES} frames had the group's time`);
            solver = spread(measured.gpuComputeMs);
        }
        const parts: Record<string, Spread> = {};
        if (frames.length) {
            const names = new Set(frames.flatMap((byName) => Object.keys(byName)));
            for (const name of [...names].sort()) parts[name] = spread(frames.map((byName) => byName[name] ?? 0));
            solver = spread(frames.map((byName) => Object.values(byName).reduce((sum, ms) => sum + ms, 0)));
        }

        if (arm.lights !== false && arm.timePasses !== false) {
            const capture = { ...pose, frames: 1, advance: false, captureSize: 'display' } as const;
            const lit = await control.render({ ...capture, view: 'lit' });
            const indirect = await control.render({ ...capture, view: 'indirect' });
            images.set(`${arm.name}|${round}`, { lit, indirect });
        }
        // Reading the probe counts back waits on the GPU, so it comes after the timed frames.
        const after = await control.render({ ...pose, frames: 1, advance: false, occupancy: true });
        return {
            arm: arm.name, round, wholeFrame: spread(measured.gpuFrameMs), solver, parts,
            probes: after.occupancy?.peakProbes ?? [], capacities: after.occupancy?.capacities ?? [],
        };
    } finally {
        const unloaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }));
        frame.src = 'about:blank';
        await unloaded;
        frame.remove();
    }
}

/** Per arm: the median over rounds of each round's median, with the lowest and highest round. */
function summarize(runs: ArmRun[]) {
    const ofRounds = (values: (number | null)[]) => {
        const known = values.filter((value): value is number => value !== null);
        return known.length ? { medianMs: median(known), lowMs: Math.min(...known), highMs: Math.max(...known) } : null;
    };
    return ARMS.map((arm) => {
        const mine = runs.filter((run) => run.arm === arm.name);
        const names = [...new Set(mine.flatMap((run) => Object.keys(run.parts)))].sort();
        return {
            arm: arm.name,
            wholeFrame: ofRounds(mine.map((run) => run.wholeFrame.medianMs)),
            solver: ofRounds(mine.map((run) => run.solver.medianMs)),
            parts: Object.fromEntries(names.map((name) => [name, ofRounds(mine.map((run) => run.parts[name]?.medianMs ?? null))])),
        };
    });
}

const startTime = performance.now();
const runs: ArmRun[] = [];
const data: Record<string, unknown> = {
    width: WIDTH, height: HEIGHT, stride: STRIDE, rayLanes: Math.ceil(WIDTH / STRIDE) * Math.ceil(HEIGHT / STRIDE),
    firstTick: FIRST_TICK, warmFrames: WARM_FRAMES, measuredFrames: MEASURED_FRAMES, rounds: ROUNDS, backToBack: true,
};
let adapter: AdapterSummary | null = null;

try {
    const gpuAdapter = await navigator.gpu?.requestAdapter();
    if (gpuAdapter) adapter = summarizeAdapter(gpuAdapter);
    for (let round = 0; round < ROUNDS; round++) {
        for (let turn = 0; turn < ARMS.length; turn++) runs.push(await runArm(ARMS[(turn + round) % ARMS.length], round));
    }
    data.summary = summarize(runs);
    // Mean absolute difference a colour channel, of 255, at the same tick: the port, grouped and
    // by kernel, against ours, and the two ways of running the port against each other.
    const comparisons = [];
    for (let round = 0; round < ROUNDS; round++) {
        for (const bounce of ['off', 'on']) {
            const ours = images.get(`ours, bounce ${bounce}|${round}`)!;
            const grouped = images.get(`port grouped, bounce ${bounce}|${round}`)!;
            const byKernel = images.get(`port by kernel, bounce ${bounce}|${round}`)!;
            comparisons.push({
                round, bounce, tick: ours.lit.frame,
                litGroupedVsOurs: difference(grouped.lit, ours.lit), litByKernelVsOurs: difference(byKernel.lit, ours.lit),
                litByKernelVsGrouped: difference(byKernel.lit, grouped.lit),
                indirectGroupedVsOurs: difference(grouped.indirect, ours.indirect), indirectByKernelVsOurs: difference(byKernel.indirect, ours.indirect),
                indirectByKernelVsGrouped: difference(byKernel.indirect, grouped.indirect),
            });
        }
    }
    data.imageDifferences = comparisons;
    data.runs = runs;
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    data.runs = runs;
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
