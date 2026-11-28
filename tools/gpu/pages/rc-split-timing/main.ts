/**
 * Where the rebuilt Split RC solver's frame goes, pass by pass.
 *
 * Runs the gallery's moving rail on the rebuilt solver with every compute
 * pass timed on the GPU, with the second bounce on and off, and on the
 * Three.js port, whose solver three times as one group. Each arm runs in a
 * fresh copy of the gallery, several rounds over, in an order that changes
 * every round so no arm always runs first or last.
 *
 * Each arm is timed twice: back to back, every frame drawn as soon as the GPU
 * finished the one before, and at the display's rate. Back to back is the
 * comparison: at the display's rate these frames leave the GPU idle most of
 * the time, it lowers its clock, and by how much depends on the arm's own
 * load, so the lighter arm is slowed more (NOTES, "at 60 Hz with a light
 * load").
 *
 * This page measures. It fails only if a frame went untimed or an arm ran
 * something other than what was asked.
 */

import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import { EXAMPLES_SITE_BASE, type AdapterSummary } from '../../contract.ts';
import { waitForRailControl } from '../rc-rail/frame.ts';

const WIDTH = 640;
const HEIGHT = 360;
/** Pixels along each side of the block that traces one ray. */
const STRIDE = 2;
/** Rail tick the camera starts from. */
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
}

const ARMS: Arm[] = [
    { name: 'rebuilt, bounce on', backend: 'split', bounce: true },
    { name: 'rebuilt, bounce off', backend: 'split', bounce: false },
    { name: 'port, bounce on', backend: 'three', bounce: true },
    { name: 'port, bounce off', backend: 'three', bounce: false },
];

interface Spread {
    samples: number;
    medianMs: number | null;
    p95Ms: number | null;
}

function spread(values: number[]): Spread {
    const sorted = values.filter((value) => Number.isFinite(value) && value >= 0).sort((a, b) => a - b);
    const count = sorted.length;
    if (!count) return { samples: 0, medianMs: null, p95Ms: null };
    return { samples: count, medianMs: (sorted[(count - 1) >> 1] + sorted[count >> 1]) / 2, p95Ms: sorted[Math.ceil(0.95 * count) - 1] };
}

/** The times of one run of measured frames. */
interface Timed {
    /** From before the frame's first submit to after its last, the raster passes included. */
    wholeFrame: Spread;
    /** The port's solver as three times it: all of its kernels as one group. Empty for the rebuilt solver. */
    portSolver: Spread;
    /** The rebuilt solver's passes added up, a frame at a time. Empty for the port. */
    solverPasses: Spread;
    /** Each pass of the rebuilt solver. */
    passes: Record<string, Spread>;
}

interface ArmRun {
    arm: string;
    round: number;
    backToBack: Timed;
    atDisplayRate: Timed;
    /** Probes alive in each cascade after the measured frames, and what each cascade can hold. */
    probes: number[];
    capacities: number[];
}

async function runArm(arm: Arm, round: number): Promise<ArmRun> {
    const frame = document.createElement('iframe');
    frame.style.cssText = `width:${WIDTH}px;height:${HEIGHT}px;border:0;display:block;`;
    const query = new URLSearchParams({
        verify: '1', scene: 'gallery', backend: arm.backend, resolve: 'native', stride: String(STRIDE),
        bounce: arm.bounce ? 'on' : 'off', passes: '1',
    });
    frame.src = new URL(`${EXAMPLES_SITE_BASE}11-radiance-cascades/?${query}`, location.origin).href;
    document.body.append(frame);
    try {
        const control = await waitForRailControl(frame);
        const pose = { camera: 'rail', cue: 'sequence', view: 'lit' } as const;
        const timed = async (backToBack: boolean): Promise<Timed> => {
            const run = await control.render({ ...pose, frames: MEASURED_FRAMES, advance: true, measure: true, backToBack });
            const measured = run.measurement;
            assert(run.backend === arm.backend, `asked for ${arm.backend}, the gallery ran ${run.backend}`);
            assert(measured, `${arm.name} returned no measurement`);
            assert(measured.timestampSupported, 'this adapter has no timestamp-query: nothing can be timed');
            assert(measured.renderWidth === WIDTH && measured.renderHeight === HEIGHT, `${arm.name} ran at ${measured.renderWidth} x ${measured.renderHeight}`);
            const passes: Record<string, Spread> = {};
            let solverPasses = spread([]);
            if (arm.backend === 'split') {
                assert(measured.untimedFrames === 0 && measured.passMs.length === MEASURED_FRAMES,
                    `${arm.name}: ${measured.passMs.length} of ${MEASURED_FRAMES} frames were timed, ${measured.untimedFrames} had no room in the timer`);
                const names = new Set(measured.passMs.flatMap((byName) => Object.keys(byName)));
                for (const name of [...names].sort()) passes[name] = spread(measured.passMs.map((byName) => byName[name] ?? 0));
                solverPasses = spread(measured.passMs.map((byName) => Object.values(byName).reduce((sum, ms) => sum + ms, 0)));
            }
            return { wholeFrame: spread(measured.gpuFrameMs), portSolver: spread(measured.gpuComputeMs), solverPasses, passes };
        };
        await control.render({ ...pose, frame: FIRST_TICK, frames: WARM_FRAMES, advance: true, backToBack: true });
        const backToBack = await timed(true);
        const atDisplayRate = await timed(false);
        // Reading the probe counts back waits on the GPU, so it comes after the timed frames.
        const after = await control.render({ ...pose, frames: 1, advance: false, occupancy: true });
        return { arm: arm.name, round, backToBack, atDisplayRate, probes: after.occupancy?.peakProbes ?? [], capacities: after.occupancy?.capacities ?? [] };
    } finally {
        const unloaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }));
        frame.src = 'about:blank';
        await unloaded;
        frame.remove();
    }
}

const startTime = performance.now();
const runs: ArmRun[] = [];
const data: Record<string, unknown> = {
    width: WIDTH, height: HEIGHT, stride: STRIDE, rayLanes: Math.ceil(WIDTH / STRIDE) * Math.ceil(HEIGHT / STRIDE),
    firstTick: FIRST_TICK, warmFrames: WARM_FRAMES, measuredFrames: MEASURED_FRAMES, rounds: ROUNDS, runs,
};
let adapter: AdapterSummary | null = null;

try {
    const gpuAdapter = await navigator.gpu?.requestAdapter();
    if (gpuAdapter) adapter = summarizeAdapter(gpuAdapter);
    for (let round = 0; round < ROUNDS; round++) {
        for (let turn = 0; turn < ARMS.length; turn++) runs.push(await runArm(ARMS[(turn + round) % ARMS.length], round));
    }
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
