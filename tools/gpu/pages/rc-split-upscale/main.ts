/**
 * What a temporal upscaler buys the rebuilt Split RC solver, in numbers.
 *
 * The solver's probes sit in world space, so rendering fewer pixels should
 * leave the number of probes alone while cutting the rays traced (one per
 * 2 x 2 rendered pixels) and the pixels shaded. This page runs the gallery's
 * moving rail at one display size, 960 x 540, natively and through the
 * temporal upscaler at display / render ratios 1.5, 2 and 3, with the second
 * bounce on and off, and times every pass of the solver on the GPU.
 *
 * Each arm runs in a fresh copy of the gallery, three rounds over, in an order
 * that changes every round so no arm always runs first or last. Frames are
 * drawn back to back, each as soon as the GPU finished the one before: at the
 * display's rate a light frame lets the GPU lower its clock, and the lighter
 * the frame the more (NOTES, "The M5 Pro lowers its clock on a light frame"),
 * which would hide exactly the saving this page measures. In the first round
 * each arm is also timed once at the display's rate, reported separately.
 *
 * This page measures. It fails only if a frame went untimed, an arm ran at a
 * render size other than its ratio implies, or the probes alive at ratio 3
 * differ from native by more than a quarter in some cascade (that would be a
 * finding about the solver, not a limit to loosen).
 */

import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import { EXAMPLES_SITE_BASE, type AdapterSummary } from '../../contract.ts';
import { waitForRailControl, type RailCapture, type RailControl } from '../rc-rail/frame.ts';

/**
 * The display size. The gallery's "preview" output size draws at most
 * 960 x 540, so an iframe of exactly that size displays at exactly that size.
 */
const DISPLAY_WIDTH = 960;
const DISPLAY_HEIGHT = 540;
/** Pixels along each side of the block that traces one ray. */
const STRIDE = 2;
/** Rail tick the camera starts from, as in `rc-split-timing`. */
const FIRST_TICK = 112;
/** Frames drawn back to back before the measured ones: the probes fill, the pipelines are warm, and the GPU's clock is up. */
const WARM_FRAMES = 240;
/** The gallery's timestamp window holds 120 frames. */
const MEASURED_FRAMES = 120;
const ROUNDS = 3;
/** How far the probes alive at the largest ratio may stray from native, as a share of native, in any cascade. */
const PROBE_TOLERANCE = 0.25;
/** Every pass of the solver itself is named under this prefix; the gallery's own passes are not. */
const SOLVER_PREFIX = 'split-rc/';

interface Arm {
    name: string;
    resolve: 'native' | 'upscale';
    /** Display size over render size. 1 for native. */
    ratio: number;
    bounce: boolean;
}

const RATIOS = [1, 1.5, 2, 3] as const;
const ARMS: Arm[] = [true, false].flatMap((bounce) => RATIOS.map((ratio): Arm => ({
    name: `${ratio === 1 ? 'native' : `upscale ${ratio}`}, bounce ${bounce ? 'on' : 'off'}`,
    resolve: ratio === 1 ? 'native' : 'upscale',
    ratio,
    bounce,
})));

/**
 * The solver's passes in the groups the gallery's panel shows
 * (`examples/11-radiance-cascades/main.ts`, `PASS_GROUPS`). A solver pass in
 * none of them counts as "other". Copied rather than imported, because the
 * gallery's module starts the gallery when it loads.
 */
const PASS_GROUPS: [label: string, has: (pass: string) => boolean][] = [
    ['trace', (pass) => pass.includes('/trace/')],
    ['deposit', (pass) => pass.endsWith('/deposit')],
    ['probes and rays', (pass) => pass.endsWith('/probes') || pass.endsWith('/rays')],
    ['history and merge', (pass) => pass.endsWith('/history') || pass.endsWith('/merge')],
    ['shading', (pass) => pass.endsWith('/shading')],
];
const GROUPS: [label: string, has: (pass: string) => boolean][] = [
    ...PASS_GROUPS,
    ['other', (pass) => !PASS_GROUPS.some(([, has]) => has(pass))],
];

function median(values: number[]): number | null {
    const sorted = values.filter((value) => Number.isFinite(value)).sort((a, b) => a - b);
    if (!sorted.length) return null;
    return (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2;
}

/** The render size the gallery's reconstruction derives from the display size (`reconstruction.ts`, `configure`). */
function renderSizeOf(arm: Arm): { width: number; height: number } {
    return { width: Math.max(1, Math.floor(DISPLAY_WIDTH / arm.ratio)), height: Math.max(1, Math.floor(DISPLAY_HEIGHT / arm.ratio)) };
}

/** Rays a frame: one per STRIDE x STRIDE block of rendered pixels, and as many again from the hits when the bounce is on. */
function raysOf(arm: Arm): number {
    const { width, height } = renderSizeOf(arm);
    return Math.ceil(width / STRIDE) * Math.ceil(height / STRIDE) * (arm.bounce ? 2 : 1);
}

/** Medians over the measured frames of one run, GPU milliseconds. */
interface Timed {
    /** From before the frame's first submit to after its last: G-buffer, solver, composite and upscaler. */
    wholeFrame: number | null;
    /** The solver's passes added up a frame at a time (names under `split-rc/`). */
    solver: number | null;
    /** Each group's passes added up a frame at a time. */
    groups: Record<string, number | null>;
    /** Each pass, the gallery's own world-position pass included. */
    passes: Record<string, number | null>;
    /** Median time between frames on the CPU: shows whether a run went at the display's rate. */
    frameIntervalMs: number | null;
    /** Times the gallery updated the solver during the measured frames: one a frame when the frame clock ticks. */
    solverUpdates?: number;
}

interface ArmRun {
    arm: string;
    round: number;
    renderWidth: number;
    renderHeight: number;
    backToBack: Timed;
    /** Only in the first round. */
    atDisplayRate: Timed | null;
    /** Probes alive in each cascade after the measured frames, and what each cascade can hold. */
    probes: number[];
    capacities: number[];
}

/** The verification interface also exposes the upscaler's pipeline compile, which `frame.ts` does not type. */
type UpscaleControl = RailControl & { prepare?: () => Promise<void> };

function summarizeFrames(measured: NonNullable<RailCapture['measurement']>): Timed {
    const passNames = [...new Set(measured.passMs.flatMap((byName) => Object.keys(byName)))].sort();
    const solverNames = passNames.filter((name) => name.startsWith(SOLVER_PREFIX));
    // A pass missing from a frame took no time in it, so sums and medians count it as 0.
    const sumOf = (byName: Record<string, number>, names: string[]) => names.reduce((sum, name) => sum + (byName[name] ?? 0), 0);
    const passes: Record<string, number | null> = {};
    for (const name of passNames) passes[name] = median(measured.passMs.map((byName) => byName[name] ?? 0));
    const groups: Record<string, number | null> = {};
    for (const [label, has] of GROUPS) {
        const members = solverNames.filter(has);
        groups[label] = median(measured.passMs.map((byName) => sumOf(byName, members)));
    }
    return {
        wholeFrame: median(measured.gpuFrameMs),
        solver: median(measured.passMs.map((byName) => sumOf(byName, solverNames))),
        groups,
        passes,
        frameIntervalMs: median(measured.frameIntervalsMs),
    };
}

/**
 * Ticks three's frame clock once for every back-to-back frame.
 *
 * Why: three advances its node frame (`nodeFrame.frameId`) only from its
 * animation loop, which runs on `requestAnimationFrame`. Under the temporal
 * upscaler the gallery updates the solver from inside the render-to-texture
 * that feeds the upscaler, and that texture is redrawn once per three frame.
 * Back to back, the gallery draws many frames between two display refreshes,
 * so measured on the M5 Pro the solver ran 1 or 2 times in 120 upscaled
 * frames (native, which updates the solver directly, ran 120 of 120).
 *
 * The gallery's back-to-back loop calls `queue.onSubmittedWorkDone()` once
 * before each frame. While ticking by hand, the iframe's animation-frame
 * callbacks are held back and run there instead, so three sees one frame per
 * drawn frame, as it would at the display's rate. Other callers of
 * `onSubmittedWorkDone` (the pass timer's readbacks) only add ticks between
 * frames, which change nothing a frame draws. The page cannot change the
 * gallery, so the fix lives here; the gallery itself should tick three's
 * frame in its back-to-back loop.
 */
function installFrameClock(view: Window): { setTickedByHand(byHand: boolean): void } {
    const scope = view as Window & typeof globalThis;
    const displayRequest = scope.requestAnimationFrame.bind(scope);
    const displayCancel = scope.cancelAnimationFrame.bind(scope);
    /** Callbacks waiting for the next hand tick, by the (negative, so never a browser id) id handed out for them. */
    const held = new Map<number, FrameRequestCallback>();
    let nextHeldId = -1;
    let byHand = false;

    scope.requestAnimationFrame = (callback: FrameRequestCallback): number => {
        if (!byHand) return displayRequest(callback);
        const id = nextHeldId--;
        held.set(id, callback);
        return id;
    };
    scope.cancelAnimationFrame = (id: number): void => {
        if (!held.delete(id)) displayCancel(id);
    };

    function tick() {
        const callbacks = [...held.values()];
        held.clear();
        const now = scope.performance.now();
        for (const callback of callbacks) {
            try {
                callback(now);
            } catch (error) {
                // As the browser would: report it as uncaught (the runner fails the page) and run the rest.
                scope.reportError(error);
            }
        }
    }

    // The gallery's device lives in the iframe's realm, so its queue's methods come from the iframe's prototype.
    const queuePrototype = scope.GPUQueue.prototype;
    const submittedWorkDone = queuePrototype.onSubmittedWorkDone;
    queuePrototype.onSubmittedWorkDone = function (this: GPUQueue) {
        if (byHand) tick();
        return submittedWorkDone.call(this);
    };

    return {
        setTickedByHand(next: boolean) {
            if (byHand && !next) {
                // Hand the held callbacks back to the display, so nothing waits forever.
                for (const callback of held.values()) displayRequest(callback);
                held.clear();
            }
            byHand = next;
        },
    };
}

async function runArm(arm: Arm, round: number): Promise<ArmRun> {
    const expected = renderSizeOf(arm);
    const frame = document.createElement('iframe');
    frame.style.cssText = `width:${DISPLAY_WIDTH}px;height:${DISPLAY_HEIGHT}px;border:0;display:block;`;
    const query = new URLSearchParams({
        verify: '1', scene: 'gallery', backend: 'split', resolve: arm.resolve, outputSize: 'preview',
        stride: String(STRIDE), bounce: arm.bounce ? 'on' : 'off', passes: '1',
    });
    // The gallery ignores a ratio its menu does not offer, and ignores the ratio entirely when not upscaling.
    if (arm.resolve === 'upscale') query.set('ratio', String(arm.ratio));
    frame.src = new URL(`${EXAMPLES_SITE_BASE}11-radiance-cascades/?${query}`, location.origin).href;
    document.body.append(frame);
    try {
        const control: UpscaleControl = await waitForRailControl(frame);
        const clock = installFrameClock(frame.contentWindow!);
        const pose = { camera: 'rail', cue: 'sequence', view: 'lit' } as const;
        // The solver-update count of the last request, so each measured run can say how often the solver ran.
        let lastUpdates = 0;
        const render = async (request: Parameters<RailControl['render']>[0]) => {
            // Back-to-back frames never wait for the display, so three's frame clock has to be ticked by hand.
            clock.setTickedByHand(request.backToBack === true);
            const capture = await control.render(request);
            lastUpdates = capture.reconstruction.updates;
            return capture;
        };

        // The upscaler compiles its pipelines asynchronously and passes the image through until they are
        // ready. Wait for it before the warm-up, so every arm warms and measures the same stretch of rail.
        if (arm.resolve === 'upscale') {
            let state = (await render({ ...pose, frame: FIRST_TICK, frames: 2, advance: false })).reconstruction;
            await control.prepare?.();
            const deadline = performance.now() + 120_000;
            while (!state.ready && performance.now() < deadline) {
                state = (await render({ ...pose, frame: FIRST_TICK, frames: 2, advance: false })).reconstruction;
            }
            assert(state.ready, `${arm.name}: the temporal upscaler never became ready`);
        }

        const timed = async (backToBack: boolean): Promise<{ timed: Timed; capture: RailCapture }> => {
            const updatesBefore = lastUpdates;
            const capture = await render({ ...pose, frames: MEASURED_FRAMES, advance: true, measure: true, backToBack });
            const measured = capture.measurement;
            const label = `${arm.name} (${backToBack ? 'back to back' : 'at the display rate'})`;
            assert(capture.backend === 'split', `${label}: asked for the rebuilt solver, the gallery ran ${capture.backend}`);
            assert(measured, `${label} returned no measurement`);
            assert(measured.timestampSupported, 'this adapter has no timestamp-query: nothing can be timed');
            const state = capture.reconstruction;
            assert(state.mode === arm.resolve && state.ready, `${label}: the gallery presented with ${state.mode}${state.ready ? '' : ', not ready'}`);
            assert(state.displayWidth === DISPLAY_WIDTH && state.displayHeight === DISPLAY_HEIGHT,
                `${label}: displayed at ${state.displayWidth} x ${state.displayHeight}, not ${DISPLAY_WIDTH} x ${DISPLAY_HEIGHT}`);
            assert(measured.renderWidth === expected.width && measured.renderHeight === expected.height,
                `${label}: rendered at ${measured.renderWidth} x ${measured.renderHeight}, the ratio implies ${expected.width} x ${expected.height}`);
            assert(measured.untimedFrames === 0 && measured.passMs.length === MEASURED_FRAMES,
                `${label}: ${measured.passMs.length} of ${MEASURED_FRAMES} frames had their passes timed, ${measured.untimedFrames} had no room in the timer`);
            assert(measured.gpuFrameMs.length === MEASURED_FRAMES && measured.gpuFrameMs.every((ms) => Number.isFinite(ms) && ms > 0),
                `${label}: ${measured.gpuFrameMs.length} of ${MEASURED_FRAMES} whole frames were timed, or one read no time`);
            assert(measured.passMs.every((byName) => Object.keys(byName).some((name) => name.startsWith(SOLVER_PREFIX))),
                `${label}: a measured frame had no solver pass timed`);
            return { timed: { ...summarizeFrames(measured), solverUpdates: capture.reconstruction.updates - updatesBefore }, capture };
        };

        await render({ ...pose, frame: FIRST_TICK, frames: WARM_FRAMES, advance: true, backToBack: true });
        const backToBack = await timed(true);
        // Reading the probe counts back waits on the GPU, so it comes after the timed frames.
        const after = await render({ ...pose, frames: 1, advance: false, occupancy: true });
        const atDisplayRate = round === 0 ? (await timed(false)).timed : null;
        return {
            arm: arm.name, round,
            renderWidth: backToBack.capture.measurement!.renderWidth, renderHeight: backToBack.capture.measurement!.renderHeight,
            backToBack: backToBack.timed, atDisplayRate,
            probes: after.occupancy?.peakProbes ?? [], capacities: after.occupancy?.capacities ?? [],
        };
    } finally {
        const unloaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }));
        frame.src = 'about:blank';
        await unloaded;
        frame.remove();
    }
}

/** A value from three rounds: the median of the rounds' medians, and the lowest and highest of them. */
interface OverRounds {
    median: number | null;
    low: number | null;
    high: number | null;
}

function overRounds(values: (number | null)[]): OverRounds {
    const present = values.filter((value): value is number => value !== null);
    const round3 = (value: number | null) => (value === null ? null : Math.round(value * 1000) / 1000);
    return {
        median: round3(median(present)),
        low: round3(present.length ? Math.min(...present) : null),
        high: round3(present.length ? Math.max(...present) : null),
    };
}

/** One line per arm with the round-to-round spread: what the report reads. */
function summarizeArm(arm: Arm, armRuns: ArmRun[]) {
    const size = renderSizeOf(arm);
    const passNames = [...new Set(armRuns.flatMap((run) => Object.keys(run.backToBack.passes)))].sort();
    const cascades = Math.max(0, ...armRuns.map((run) => run.probes.length));
    const displayRate = armRuns.find((run) => run.atDisplayRate)?.atDisplayRate ?? null;
    return {
        arm: arm.name,
        renderSize: `${size.width} x ${size.height}`,
        rays: raysOf(arm),
        // Probes alive per cascade, median over the rounds.
        probes: Array.from({ length: cascades }, (_, cascade) => median(armRuns.map((run) => run.probes[cascade] ?? Number.NaN))),
        probesByRound: armRuns.map((run) => run.probes),
        capacities: armRuns[0]?.capacities ?? [],
        backToBack: {
            solverUpdatesByRound: armRuns.map((run) => run.backToBack.solverUpdates),
            solver: overRounds(armRuns.map((run) => run.backToBack.solver)),
            wholeFrame: overRounds(armRuns.map((run) => run.backToBack.wholeFrame)),
            groups: Object.fromEntries(GROUPS.map(([label]) => [label, overRounds(armRuns.map((run) => run.backToBack.groups[label] ?? null))])),
            passes: Object.fromEntries(passNames.map((name) => [name, overRounds(armRuns.map((run) => run.backToBack.passes[name] ?? null))])),
        },
        // One run only, so no range.
        atDisplayRate: displayRate && {
            solver: overRounds([displayRate.solver]).median,
            wholeFrame: overRounds([displayRate.wholeFrame]).median,
            groups: Object.fromEntries(GROUPS.map(([label]) => [label, overRounds([displayRate.groups[label] ?? null]).median])),
            frameIntervalMs: overRounds([displayRate.frameIntervalMs]).median,
            solverUpdates: displayRate.solverUpdates,
        },
    };
}

const startTime = performance.now();
const runs: ArmRun[] = [];
const summary: ReturnType<typeof summarizeArm>[] = [];
const probeChecks: Record<string, unknown>[] = [];
const data: Record<string, unknown> = {
    displayWidth: DISPLAY_WIDTH, displayHeight: DISPLAY_HEIGHT, stride: STRIDE, firstTick: FIRST_TICK,
    warmFrames: WARM_FRAMES, measuredFrames: MEASURED_FRAMES, rounds: ROUNDS, summary, probeChecks, runs,
};
let adapter: AdapterSummary | null = null;

try {
    const gpuAdapter = await navigator.gpu?.requestAdapter();
    if (gpuAdapter) adapter = summarizeAdapter(gpuAdapter);
    for (let round = 0; round < ROUNDS; round++) {
        for (let turn = 0; turn < ARMS.length; turn++) runs.push(await runArm(ARMS[(turn + round) % ARMS.length], round));
    }
    for (const arm of ARMS) summary.push(summarizeArm(arm, runs.filter((run) => run.arm === arm.name)));

    // World-space probes should not care how many pixels are rendered. Compare the largest ratio with
    // native, bounce on and off, cascade by cascade. Every comparison is recorded before any is asserted,
    // so a failure still reports all the numbers.
    const largestRatio = RATIOS[RATIOS.length - 1];
    for (const bounce of [true, false]) {
        const native = summary[ARMS.findIndex((arm) => arm.bounce === bounce && arm.ratio === 1)];
        const upscaled = summary[ARMS.findIndex((arm) => arm.bounce === bounce && arm.ratio === largestRatio)];
        const shares = native.probes.map((count, cascade) => {
            const other = upscaled.probes[cascade];
            return count !== null && other !== null && count > 0 ? Math.round(((other - count) / count) * 1000) / 1000 : null;
        });
        probeChecks.push({ bounce: bounce ? 'on' : 'off', native: native.probes, [`ratio ${largestRatio}`]: upscaled.probes, change: shares });
    }
    for (const check of probeChecks) {
        const change = check.change as (number | null)[];
        assert(change.length > 0 && change.every((share) => share !== null && Math.abs(share) <= PROBE_TOLERANCE),
            `bounce ${String(check.bounce)}: the probes alive at ratio ${largestRatio} differ from native by more than ${PROBE_TOLERANCE * 100}% in some cascade (${JSON.stringify(check)})`);
    }
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
