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
 * each frame drawn as soon as the GPU finished the one before (back to back,
 * as `rc-split-timing` does). Besides the plain arms:
 * - `lights=off` removes the scene's point lights, so neither solver traces a
 *   shadow ray or samples a light: the difference is what those cost;
 * - every arm once more with no timestamps but the whole frame's
 *   (`passes=0`, for the port too): the port gathers each pixel's light in
 *   the composite's fragment shader (`getIrradianceNode`), outside the
 *   compute passes three times, where ours does it in its `shading` pass, so
 *   only the whole frames say which frame is shorter; and against the timed
 *   arm, what timing every pass costs;
 * - the rebuilt solver on its separate passes (`trace=separate`) beside its
 *   default path: on the Mac that is one fused kernel that traces, shades
 *   and deposits each ray (`split-rc/trace-deposit`); the separate passes
 *   time the platform's trace (nearest hit, shading the hit and its shadow
 *   rays, one kernel: `split-rc/trace`) apart from the deposit. What the
 *   shadow rays and the light sampling cost, the arms without lights say.
 *
 * Why the arms are interleaved. Drawing back to back is not enough on the
 * M5 Pro: the page that ran each arm's 120 frames in one go (until
 * 2026-12-02) saw the same arm's solver 0.8 ms in one round and 1.5 to
 * 1.9 ms in the next, in stretches of several arms (NOTES, "two speed
 * states"). So the arms that are compared are loaded at once, warmed, and
 * then measured in short blocks taken in turn, the order rotating every
 * block: whatever state the GPU is in, each of them spends about the same
 * share of its frames in it, and arms are compared only inside one group of
 * one round. Each block starts with one unmeasured frame after switching
 * arms, so the first frame on a GPU that just ran another arm's work is not
 * counted.
 *
 * Why groups, and not every arm at once: on the M5 Pro, Chrome's Metal
 * backend could not allocate the timestamp queries of 8 galleries open
 * together, nor of 4 of ours (`CreateQuerySet`: "Cannot allocate sample
 * buffer"). Every gallery's queries live in Chrome's one GPU process; each
 * of ours holds the platform timer's ring, a query set a slot, where a port
 * gallery holds three's two pools, and groups of two of ours and two of the
 * port's always had room. So a round runs groups of at most 4 arms, at most
 * 2 of them ours with timed passes (`GROUPS`), each holding the arms its
 * comparisons need; an arm in two groups is measured in both, and a group
 * that needs no port arm takes one along as a check on the speed state. Each group of each round is reported on its
 * own, with its comparisons (ours against the port's matching kernels, the
 * bounce, the lights, the split, the timestamps) as differences and ratios
 * inside it.
 *
 * After the measured frames each lit arm's image is captured, and the port's
 * images, grouped and by kernel, are compared with the rebuilt solver's, as
 * `rc-backends` does: splitting the port's group must not change what it
 * draws.
 *
 * This page measures. It fails only if a frame or a kernel went untimed or an
 * arm ran something other than what was asked.
 *
 * `VITE_RC_PORT_KERNELS_ROUNDS` sets the rounds and
 * `VITE_RC_PORT_KERNELS_BLOCK` the measured frames a block (default 12; 120
 * runs every arm's frames in one block, as the page did before).
 *
 * **Quick and full forms** (2026-12-12, `tools/gpu/page-form.ts`): three
 * rounds took over 25 minutes on the Intel UHD. By default the page runs one
 * round: every group and every comparison once, each arm warmed and
 * measured as before, so its numbers are one round's, with no spread across
 * rounds. `VITE_RC_PORT_KERNELS_FULL=1` (or `VITE_GPU_FULL=1`) runs the three
 * rounds whose spread a timing that goes into PROGRESS needs; an explicit
 * `VITE_RC_PORT_KERNELS_ROUNDS` wins over both.
 */

import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import { pageForm } from '../../page-form.ts';
import { EXAMPLES_SITE_BASE, type AdapterSummary } from '../../contract.ts';
import { waitForRailControl, type RailCapture, type RailControl } from '../rc-rail/frame.ts';

const WIDTH = 640;
const HEIGHT = 360;
/** Pixels along each side of the block that traces one ray. */
const STRIDE = 2;
/** Rail tick the camera starts from, as in `rc-split-timing`. */
const FIRST_TICK = 112;
/** Frames drawn back to back before the measured ones: the probes fill, the pipelines are warm, and the GPU's clock is up. */
const WARM_FRAMES = 240;
/** Measured frames an arm a round: what `rc-split-timing` measures in one go. */
const MEASURED_FRAMES = 120;
/** Measured frames a block, between switches to the next arm. Must divide {@link MEASURED_FRAMES}. */
const BLOCK_FRAMES = Number(import.meta.env.VITE_RC_PORT_KERNELS_BLOCK ?? 12);
const BLOCKS = MEASURED_FRAMES / BLOCK_FRAMES;
/** Quick (one round) or full (three; see the file's comment). */
const FORM = pageForm('VITE_RC_PORT_KERNELS_FULL');
const ROUNDS = Number(import.meta.env.VITE_RC_PORT_KERNELS_ROUNDS ?? (FORM === 'full' ? 3 : 1));

interface Arm {
    name: string;
    backend: 'split' | 'three';
    bounce: boolean;
    /** The port only: each kernel in a pass of its own, timed. */
    byKernel?: boolean;
    /** False removes the scene's point lights. */
    lights?: boolean;
    /** False leaves the solver's passes untimed (for the port: three writes no timestamps), for the whole frame alone. */
    timePasses?: boolean;
    /** The rebuilt solver only: forces its trace path; left out, the technique takes the one the device allows. */
    trace?: 'fused' | 'separate';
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
    { name: 'ours, bounce on, passes untimed', backend: 'split', bounce: true, timePasses: false },
    { name: 'port, bounce off, passes untimed', backend: 'three', bounce: false, timePasses: false },
    { name: 'port, bounce on, passes untimed', backend: 'three', bounce: true, timePasses: false },
    { name: 'ours on the separate passes, bounce off', backend: 'split', bounce: false, trace: 'separate' },
    { name: 'ours on the separate passes, bounce on', backend: 'split', bounce: true, trace: 'separate' },
    { name: 'ours on the separate passes, bounce off, no lights', backend: 'split', bounce: false, trace: 'separate', lights: false },
];

/**
 * The groups a round runs, one after the other, by arm name. Every
 * comparison the page makes is between arms of one group (see the file's
 * comment for why there are groups).
 */
const GROUPS: { name: string; arms: string[] }[] = [
    { name: 'ours against the port grouped', arms: ['ours, bounce off', 'ours, bounce on', 'port grouped, bounce off', 'port grouped, bounce on'] },
    { name: "ours against the port's kernels", arms: ['ours, bounce off', 'ours, bounce on', 'port by kernel, bounce off', 'port by kernel, bounce on'] },
    { name: 'the lights, bounce off', arms: ['ours, bounce off', 'ours, bounce off, no lights', 'port by kernel, bounce off', 'port by kernel, bounce off, no lights'] },
    { name: 'the lights, bounce on', arms: ['ours, bounce on', 'ours, bounce on, no lights', 'port by kernel, bounce on', 'port by kernel, bounce on, no lights'] },
    {
        name: 'whole frames, untimed',
        arms: ['ours, bounce off, passes untimed', 'ours, bounce on, passes untimed', 'port, bounce off, passes untimed', 'port, bounce on, passes untimed'],
    },
    { name: 'the timestamps', arms: ['ours, bounce off', 'ours, bounce off, passes untimed', 'port grouped, bounce off', 'port, bounce off, passes untimed'] },
    { name: 'our trace paths, bounce off', arms: ['ours, bounce off', 'ours on the separate passes, bounce off', 'port by kernel, bounce off'] },
    { name: 'our trace paths, bounce on', arms: ['ours, bounce on', 'ours on the separate passes, bounce on', 'port by kernel, bounce on'] },
    {
        name: 'the lights on the separate passes',
        arms: ['ours on the separate passes, bounce off', 'ours on the separate passes, bounce off, no lights', 'port by kernel, bounce off'],
    },
];

/** Kernels the port runs a frame: 33, and the two of the second bounce. */
const PORT_KERNELS = { bounceOff: 33, bounceOn: 35 };

/**
 * The stages of a frame, and which of our passes and which of the port's
 * kernels do each, so the two can be set side by side. The two solvers cut
 * the frame differently, so a stage is the smallest set where both sides do
 * the same work:
 * - `probes`: the probes the screen needs in every cascade, and where their
 *   slots are. The port's `Gather` inserts the pixels' probes; ours does that
 *   in `probes` too.
 * - `rays and trace`: which probe each ray belongs to, its direction, the
 *   trace (nearest hit, shading the hit, the shadow rays to the lights) and
 *   the ray's light added to its probes. The port does direction, trace,
 *   shading, shadows and the per-ray deposit in one kernel (`Trace`), with
 *   the rays counted and placed before it (`Count`, `CountUp`, `Offsets`)
 *   and the bins decayed and summed after it (`Accumulate`). Ours ages the
 *   history (`history`), gives each ray its direction (`rays`), then traces,
 *   shades and deposits in one fused kernel (`trace-deposit`), or on the
 *   separate passes in `trace` and `deposit`.
 * - `merge`: the cascades merged from the coarsest down.
 * - `shading`: each probe's irradiance and each pixel's.
 * - `bounce`: everything the second bounce adds. Ours: rays from last
 *   frame's hits, their trace and deposit, and the light the hits read from
 *   the cascades; the probes the hits need are inside ours `probes`. The
 *   port's: the hits' probes (`GatherSecondary`) and their trace and deposit
 *   (`TraceSecondary`). So `bounce` is best read as (bounce on) minus (bounce
 *   off) of the whole solver, which the comparisons below also give.
 * - `positions`: ours rebuilds each pixel's world position from the depth;
 *   the port reads its G-buffer's.
 * Names are matched by prefix (`RC.Assign` takes `RC.Assign0` to 3).
 */
const STAGES: { stage: string; ours: string[]; port: string[] }[] = [
    { stage: 'probes', ours: ['split-rc/probes'], port: ['RC.Clear', 'RC.Gather', 'RC.Keep', 'RC.Assign', 'RC.Fill', 'RC.Free'] },
    {
        stage: 'rays and trace',
        ours: ['split-rc/rays', 'split-rc/trace', 'split-rc/trace-deposit', 'split-rc/deposit', 'split-rc/history'],
        port: ['RC.Count', 'RC.CountUp', 'RC.Offsets', 'RC.Trace', 'RC.Accumulate'],
    },
    { stage: 'merge', ours: ['split-rc/merge'], port: ['RC.Merge'] },
    { stage: 'shading', ours: ['split-rc/shading'], port: ['RC.Irradiance', 'RC.Shade'] },
    { stage: 'bounce', ours: ['split-rc/hits/', 'split-rc/bounce-light'], port: ['RC.GatherSecondary', 'RC.TraceSecondary'] },
    { stage: 'positions', ours: ['split-rc/positions'], port: [] },
];

/** The stage a pass or kernel belongs to; the longest matching prefix wins (`RC.CountUp` before `RC.Count`). */
function stageOf(name: string, side: 'ours' | 'port'): string {
    let best: { stage: string; length: number } | null = null;
    for (const entry of STAGES) {
        for (const prefix of entry[side]) {
            // `RC.Gather` must not take `RC.GatherSecondary`, nor `RC.Trace` take `RC.TraceSecondary`.
            const matches = name === prefix || (name.startsWith(prefix) && (prefix.endsWith('/') || /^\d+$/.test(name.slice(prefix.length))));
            if (matches && (!best || prefix.length > best.length)) best = { stage: entry.stage, length: prefix.length };
        }
    }
    // A pass in no stage (a path this page was not written for, such as the fused trace) is
    // counted under `other`, which the report shows, rather than failing the measurement.
    return best?.stage ?? 'other';
}

function quantile(values: number[], q: number): number | null {
    const sorted = values.filter((value) => Number.isFinite(value) && value >= 0).sort((a, b) => a - b);
    if (!sorted.length) return null;
    const position = (sorted.length - 1) * q;
    const low = Math.floor(position);
    const high = Math.ceil(position);
    return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}
const median = (values: number[]) => quantile(values, 0.5);

interface Spread {
    samples: number;
    medianMs: number | null;
    /** The 10th and 90th percentile of the frames: how far apart the frames of a round are. */
    p10Ms: number | null;
    p90Ms: number | null;
}

function spread(values: number[]): Spread {
    return {
        samples: values.filter((value) => Number.isFinite(value) && value >= 0).length,
        medianMs: median(values), p10Ms: quantile(values, 0.1), p90Ms: quantile(values, 0.9),
    };
}

/** The measurement the gallery returns, with the port's kernel times `portKernels=1` adds. */
type Measurement = NonNullable<RailCapture['measurement']> & { portKernelMs: Record<string, number>[]; untimedPortKernels: number };

/** An arm's gallery, open for a whole round, and the frames measured on it so far. */
interface OpenArm {
    arm: Arm;
    frame: HTMLIFrameElement;
    control: RailControl;
    /** Each measured frame: from before its first submit to after its last, the raster passes included. */
    wholeFrameMs: number[];
    /** Each measured frame: the time between the starts of two frames on the CPU. */
    intervalMs: number[];
    /** Each measured frame: the solver's GPU time (ours: its passes added up; the port grouped: three's one timestamp; by kernel: the kernels added up). */
    solverMs: number[];
    /** Each measured frame's time by pass (ours) or kernel (the port's). */
    partMs: Record<string, number>[];
    /** The solver's median in each block, in the order the blocks ran: a change of the GPU's state shows here. */
    blockSolverMs: (number | null)[];
    /** The whole frame's median in each block. */
    blockWholeFrameMs: (number | null)[];
    probeBytes?: number;
    hitScratchBytes?: number;
    rayBytes?: number | null;
}

async function openArm(arm: Arm): Promise<OpenArm> {
    const frame = document.createElement('iframe');
    // All of a round's galleries sit on top of each other in the viewport, so none is off-screen
    // (a browser may stop drawing what is), and each renders at the page's size.
    frame.style.cssText = `position:absolute;left:0;top:0;width:${WIDTH}px;height:${HEIGHT}px;border:0;`;
    const query = new URLSearchParams({
        verify: '1', scene: 'gallery', backend: arm.backend, resolve: 'native', stride: String(STRIDE),
        bounce: arm.bounce ? 'on' : 'off', passes: arm.timePasses === false ? '0' : '1',
    });
    if (arm.byKernel) query.set('portKernels', '1');
    if (arm.lights === false) query.set('lights', 'off');
    if (arm.trace) query.set('trace', arm.trace);
    frame.src = new URL(`${EXAMPLES_SITE_BASE}11-radiance-cascades/?${query}`, location.origin).href;
    document.body.append(frame);
    const control = await waitForRailControl(frame);
    return { arm, frame, control, wholeFrameMs: [], intervalMs: [], solverMs: [], partMs: [], blockSolverMs: [], blockWholeFrameMs: [] };
}

async function closeArm(open: OpenArm): Promise<void> {
    const unloaded = new Promise((resolve) => open.frame.addEventListener('load', resolve, { once: true }));
    open.frame.src = 'about:blank';
    await unloaded;
    open.frame.remove();
}

const pose = { camera: 'rail', cue: 'sequence', view: 'lit' } as const;

/** Draws one block: a frame after the switch that is not measured, then the measured ones, back to back. */
async function measureBlock(open: OpenArm): Promise<void> {
    const { arm, control } = open;
    await control.render({ ...pose, frames: 1, advance: true, backToBack: true });
    const run = await control.render({ ...pose, frames: BLOCK_FRAMES, advance: true, measure: true, backToBack: true });
    assert(run.backend === arm.backend, `asked for ${arm.backend}, the gallery ran ${run.backend}`);
    const measured = run.measurement as Measurement | undefined;
    assert(measured, `${arm.name} returned no measurement`);
    assert(measured.timestampSupported, 'this adapter has no timestamp-query: nothing can be timed');
    assert(measured.renderWidth === WIDTH && measured.renderHeight === HEIGHT, `${arm.name} ran at ${measured.renderWidth} x ${measured.renderHeight}`);
    assert(measured.gpuFrameMs.length === BLOCK_FRAMES, `${arm.name}: ${measured.gpuFrameMs.length} of ${BLOCK_FRAMES} frames had a whole-frame time`);

    let frames: Record<string, number>[] = [];
    let solver: number[] = [];
    if (arm.backend === 'split' && arm.timePasses !== false) {
        assert(measured.untimedFrames === 0 && measured.passMs.length === BLOCK_FRAMES,
            `${arm.name}: ${measured.passMs.length} of ${BLOCK_FRAMES} frames were timed, ${measured.untimedFrames} had no room in the timer`);
        frames = measured.passMs;
    } else if (arm.backend === 'three' && arm.byKernel) {
        const kernels = arm.bounce ? PORT_KERNELS.bounceOn : PORT_KERNELS.bounceOff;
        assert(measured.untimedPortKernels === 0 && measured.portKernelMs.length === BLOCK_FRAMES,
            `${arm.name}: ${measured.portKernelMs.length} of ${BLOCK_FRAMES} frames had kernel times, ${measured.untimedPortKernels} kernels went untimed`);
        for (const byName of measured.portKernelMs) {
            assert(Object.keys(byName).length === kernels, `${arm.name}: a frame timed ${Object.keys(byName).length} kernels, the port runs ${kernels}`);
        }
        frames = measured.portKernelMs;
    } else if (arm.backend === 'three' && arm.timePasses !== false) {
        assert(measured.gpuComputeMs.length === BLOCK_FRAMES, `${arm.name}: ${measured.gpuComputeMs.length} of ${BLOCK_FRAMES} frames had the group's time`);
        solver = measured.gpuComputeMs;
    }
    if (frames.length) solver = frames.map((byName) => Object.values(byName).reduce((sum, ms) => sum + ms, 0));
    open.wholeFrameMs.push(...measured.gpuFrameMs);
    // The gallery leaves out the first frame's interval (it has no frame before it in the block).
    open.intervalMs.push(...measured.frameIntervalsMs);
    open.solverMs.push(...solver);
    open.partMs.push(...frames);
    open.blockSolverMs.push(solver.length ? median(solver) : null);
    open.blockWholeFrameMs.push(median(measured.gpuFrameMs));
    open.probeBytes = measured.probeBytes;
    open.hitScratchBytes = measured.hitScratchBytes;
    open.rayBytes = measured.rayBytes;
}

interface ArmRound {
    arm: string;
    wholeFrame: Spread;
    /** The CPU's time between frames; the whole frame over it is how busy the GPU was kept. */
    interval: Spread;
    solver: Spread;
    /** Each pass of ours, or each kernel of the port's: the median over the round's frames. */
    partsMs: Record<string, number | null>;
    /** The parts added up by stage, a frame at a time, then the median over the round's frames. */
    stagesMs: Record<string, number | null>;
    blockSolverMs: (number | null)[];
    blockWholeFrameMs: (number | null)[];
    probes: number[];
    capacities: number[];
    tracePath?: string | null;
    treesBuiltBy?: Record<string, number>;
    probeBytes?: number;
    hitScratchBytes?: number;
    rayBytes?: number | null;
}

function summarizeArm(open: OpenArm, after: RailCapture): ArmRound {
    const names = [...new Set(open.partMs.flatMap((byName) => Object.keys(byName)))].sort();
    const partsMs = Object.fromEntries(names.map((name) => [name, median(open.partMs.map((byName) => byName[name] ?? 0))]));
    const side = open.arm.backend === 'split' ? 'ours' : 'port';
    const stagesMs: Record<string, number | null> = {};
    if (open.partMs.length) {
        for (const stage of [...STAGES.map((entry) => entry.stage), 'other']) {
            const perFrame = open.partMs.map((byName) => Object.entries(byName)
                .filter(([name]) => stageOf(name, side) === stage)
                .reduce((sum, [, ms]) => sum + ms, 0));
            stagesMs[stage] = median(perFrame);
        }
    }
    return {
        arm: open.arm.name, wholeFrame: spread(open.wholeFrameMs), interval: spread(open.intervalMs), solver: spread(open.solverMs),
        partsMs, stagesMs, blockSolverMs: open.blockSolverMs, blockWholeFrameMs: open.blockWholeFrameMs,
        probes: after.occupancy?.peakProbes ?? [], capacities: after.occupancy?.capacities ?? [],
        tracePath: after.occupancy?.tracePath, treesBuiltBy: after.occupancy?.treesBuiltBy,
        probeBytes: open.probeBytes, hitScratchBytes: open.hitScratchBytes, rayBytes: open.rayBytes,
    };
}

/**
 * The comparisons inside one group of a round: differences in ms of the arms' medians over the round's
 * frames, and ratios taken block by block. The blocks of one turn run within a fraction of a second of
 * each other, so two arms' blocks of the same turn are almost always in the same speed state; the median
 * over the turns of their ratio is what the page reports as "block by block" (the ratio of the round's
 * medians mixes the states whenever the share of slow frames differs a little between the arms).
 */
function compareInGroup(arms: ArmRound[]) {
    const find = (name: string) => arms.find((arm) => arm.arm === name);
    const solver = (name: string) => find(name)?.solver.medianMs ?? null;
    const whole = (name: string) => find(name)?.wholeFrame.medianMs ?? null;
    const minus = (a: number | null, b: number | null) => (a === null || b === null ? null : a - b);
    const over = (a: number | null, b: number | null) => (a === null || b === null || b === 0 ? null : a / b);
    const blockByBlock = (a: string, b: string, of: 'blockSolverMs' | 'blockWholeFrameMs') => {
        const first = find(a)?.[of];
        const second = find(b)?.[of];
        if (!first || !second) return null;
        const ratios = first.flatMap((value, turn) => (value !== null && second[turn] ? [value / second[turn]!] : []));
        return ratios.length ? median(ratios) : null;
    };
    const result: Record<string, number | null> = {};
    for (const bounce of ['off', 'on']) {
        result[`bounce ${bounce}: ours over the port grouped, block by block`] = blockByBlock(`ours, bounce ${bounce}`, `port grouped, bounce ${bounce}`, 'blockSolverMs');
        result[`bounce ${bounce}: ours over the port by kernel, block by block`] = blockByBlock(`ours, bounce ${bounce}`, `port by kernel, bounce ${bounce}`, 'blockSolverMs');
        result[`bounce ${bounce}: the port by kernel over grouped, block by block`] = blockByBlock(`port by kernel, bounce ${bounce}`, `port grouped, bounce ${bounce}`, 'blockSolverMs');
        result[`bounce ${bounce}, no lights: ours over the port by kernel, block by block`] = blockByBlock(`ours, bounce ${bounce}, no lights`, `port by kernel, bounce ${bounce}, no lights`, 'blockSolverMs');
        result[`bounce ${bounce}: ours with lights over without, block by block`] = blockByBlock(`ours, bounce ${bounce}`, `ours, bounce ${bounce}, no lights`, 'blockSolverMs');
        result[`bounce ${bounce}: the port by kernel with lights over without, block by block`] = blockByBlock(`port by kernel, bounce ${bounce}`, `port by kernel, bounce ${bounce}, no lights`, 'blockSolverMs');
        result[`bounce ${bounce}: ours on the separate passes over the fused kernel, block by block`] = blockByBlock(`ours on the separate passes, bounce ${bounce}`, `ours, bounce ${bounce}`, 'blockSolverMs');
        result[`bounce ${bounce}, untimed: our whole frame over the port's, block by block`] = blockByBlock(`ours, bounce ${bounce}, passes untimed`, `port, bounce ${bounce}, passes untimed`, 'blockWholeFrameMs');
    }
    for (const bounce of ['off', 'on']) {
        const ours = solver(`ours, bounce ${bounce}`);
        const grouped = solver(`port grouped, bounce ${bounce}`);
        const byKernel = solver(`port by kernel, bounce ${bounce}`);
        result[`bounce ${bounce}: ours over the port grouped`] = over(ours, grouped);
        result[`bounce ${bounce}: ours minus the port grouped, ms`] = minus(ours, grouped);
        result[`bounce ${bounce}: ours minus the port by kernel, ms`] = minus(ours, byKernel);
        result[`bounce ${bounce}: the port by kernel minus grouped (what the split costs), ms`] = minus(byKernel, grouped);
        result[`bounce ${bounce}: the lights in ours (on minus off), ms`] = minus(ours, solver(`ours, bounce ${bounce}, no lights`));
        result[`bounce ${bounce}: the lights in the port by kernel (on minus off), ms`] = minus(byKernel, solver(`port by kernel, bounce ${bounce}, no lights`));
        result[`bounce ${bounce}, no lights: ours minus the port by kernel, ms`] = minus(solver(`ours, bounce ${bounce}, no lights`), solver(`port by kernel, bounce ${bounce}, no lights`));
        const oursArm = arms.find((arm) => arm.arm === `ours, bounce ${bounce}`);
        const portArm = arms.find((arm) => arm.arm === `port by kernel, bounce ${bounce}`);
        for (const { stage } of STAGES) {
            if (!oursArm || !portArm || !(stage in oursArm.stagesMs)) continue;
            result[`bounce ${bounce}: stage ${stage}, ours minus the port by kernel, ms`] = minus(oursArm.stagesMs[stage], portArm.stagesMs[stage] ?? 0);
        }
    }
    result['the bounce in ours (on minus off), ms'] = minus(solver('ours, bounce on'), solver('ours, bounce off'));
    result['the bounce in the port grouped (on minus off), ms'] = minus(solver('port grouped, bounce on'), solver('port grouped, bounce off'));
    result['our pass timestamps (whole frame timed minus untimed), ms'] = minus(whole('ours, bounce off'), whole('ours, bounce off, passes untimed'));
    result["the port's timestamps (whole frame timed minus untimed), ms"] = minus(whole('port grouped, bounce off'), whole('port, bounce off, passes untimed'));
    for (const bounce of ['off', 'on']) {
        const ours = whole(`ours, bounce ${bounce}, passes untimed`);
        const port = whole(`port, bounce ${bounce}, passes untimed`);
        result[`bounce ${bounce}, untimed: our whole frame over the port's`] = over(ours, port);
        result[`bounce ${bounce}, untimed: our whole frame minus the port's, ms`] = minus(ours, port);
    }
    for (const bounce of ['off', 'on']) {
        result[`bounce ${bounce}: ours on the separate passes minus the fused kernel, ms`] = minus(solver(`ours on the separate passes, bounce ${bounce}`), solver(`ours, bounce ${bounce}`));
        result[`bounce ${bounce}: the lights in ours on the separate passes (on minus off), ms`] = minus(solver(`ours on the separate passes, bounce ${bounce}`), solver(`ours on the separate passes, bounce ${bounce}, no lights`));
    }
    // A group holds only some arms: keep the comparisons it can make.
    return Object.fromEntries(Object.entries(result).filter(([, value]) => value !== null));
}

function difference(a: RailCapture, b: RailCapture) {
    assert(a.frame === b.frame && a.width === b.width && a.height === b.height, 'image comparison does not have matching ticks and dimensions');
    let sum = 0;
    for (let i = 0; i < a.pixels.length; i += 4) {
        for (let c = i; c < i + 3; c++) sum += Math.abs(a.pixels[c] - b.pixels[c]);
    }
    return sum / (a.width * a.height * 3);
}

/** Each lit arm's last pictures, lit and indirect, by arm name: the first group of a round to run the arm captures it. */
type RoundImages = Map<string, { lit: RailCapture; indirect: RailCapture }>;

/** One group of a round: its arms open at once, warmed, measured in interleaved blocks, captured, closed. */
async function runGroup(group: (typeof GROUPS)[number], round: number, images: RoundImages) {
    const arms = group.arms.map((name) => {
        const arm = ARMS.find((candidate) => candidate.name === name);
        assert(arm, `group ${group.name} names an arm that does not exist: ${name}`);
        return arm;
    });
    const order = arms.map((_, turn) => arms[(turn + round) % arms.length]);
    const opened: OpenArm[] = [];
    try {
        for (const arm of order) {
            const open = await openArm(arm);
            opened.push(open);
            await open.control.render({ ...pose, frame: FIRST_TICK, frames: WARM_FRAMES, advance: true, backToBack: true });
        }
        for (let block = 0; block < BLOCKS; block++) {
            for (let turn = 0; turn < opened.length; turn++) await measureBlock(opened[(turn + block) % opened.length]);
        }
        const armRounds: ArmRound[] = [];
        for (const open of opened) {
            const { arm, control } = open;
            if (arm.lights !== false && arm.timePasses !== false && !images.has(arm.name)) {
                const capture = { ...pose, frames: 1, advance: false, captureSize: 'display' } as const;
                const lit = await control.render({ ...capture, view: 'lit' });
                const indirect = await control.render({ ...capture, view: 'indirect' });
                images.set(arm.name, { lit, indirect });
            }
            // Reading the probe counts back waits on the GPU, so it comes after every measured frame.
            const after = await control.render({ ...pose, frames: 1, advance: false, occupancy: true });
            if (arm.trace) assert(after.occupancy?.tracePath === arm.trace, `${arm.name}: asked for the ${arm.trace} trace path, the technique took ${after.occupancy?.tracePath}`);
            armRounds.push(summarizeArm(open, after));
        }
        armRounds.sort((a, b) => ARMS.findIndex((arm) => arm.name === a.arm) - ARMS.findIndex((arm) => arm.name === b.arm));
        return { group: group.name, order: order.map((arm) => arm.name), arms: armRounds, comparisons: compareInGroup(armRounds) };
    } finally {
        for (const open of opened) await closeArm(open);
    }
}

/**
 * One round: every group in turn, the order of the groups rotating with the round. Every arm draws
 * the same ticks in whichever group, so the pictures of arms from different groups are of the same
 * moment and are compared after the round.
 */
async function runRound(round: number) {
    const groups = [];
    const images: RoundImages = new Map();
    for (let turn = 0; turn < GROUPS.length; turn++) groups.push(await runGroup(GROUPS[(turn + round) % GROUPS.length], round, images));
    // Mean absolute difference a colour channel, of 255, at the same tick: the port, grouped and
    // by kernel, against ours, and the two ways of running the port against each other.
    const imageDifferences = ['off', 'on'].map((bounce) => {
        const ours = images.get(`ours, bounce ${bounce}`)!;
        const grouped = images.get(`port grouped, bounce ${bounce}`)!;
        const byKernel = images.get(`port by kernel, bounce ${bounce}`)!;
        return {
            bounce, tick: ours.lit.frame,
            litGroupedVsOurs: difference(grouped.lit, ours.lit), litByKernelVsOurs: difference(byKernel.lit, ours.lit),
            litByKernelVsGrouped: difference(byKernel.lit, grouped.lit),
            indirectGroupedVsOurs: difference(grouped.indirect, ours.indirect), indirectByKernelVsOurs: difference(byKernel.indirect, ours.indirect),
            indirectByKernelVsGrouped: difference(byKernel.indirect, grouped.indirect),
        };
    });
    return { round, groups, imageDifferences };
}

const startTime = performance.now();
const rounds: Awaited<ReturnType<typeof runRound>>[] = [];
const data: Record<string, unknown> = {
    form: FORM, width: WIDTH, height: HEIGHT, stride: STRIDE, rayLanes: Math.ceil(WIDTH / STRIDE) * Math.ceil(HEIGHT / STRIDE),
    firstTick: FIRST_TICK, warmFrames: WARM_FRAMES, measuredFrames: MEASURED_FRAMES, blockFrames: BLOCK_FRAMES, rounds: ROUNDS,
    backToBack: true, interleaved: BLOCKS > 1, groups: GROUPS, stages: STAGES,
};
let adapter: AdapterSummary | null = null;

try {
    assert(Number.isInteger(BLOCKS) && BLOCKS >= 1, `VITE_RC_PORT_KERNELS_BLOCK must divide ${MEASURED_FRAMES}`);
    assert(Number.isInteger(ROUNDS) && ROUNDS >= 1, 'VITE_RC_PORT_KERNELS_ROUNDS must be a positive whole number');
    const gpuAdapter = await navigator.gpu?.requestAdapter();
    if (gpuAdapter) adapter = summarizeAdapter(gpuAdapter);
    for (let round = 0; round < ROUNDS; round++) rounds.push(await runRound(round));
    data.byRound = rounds;
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    data.byRound = rounds;
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
