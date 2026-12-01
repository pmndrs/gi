/**
 * Where the rebuilt Split RC solver's frame goes, pass by pass.
 *
 * Runs the gallery's moving rail on the rebuilt solver with every compute
 * pass timed on the GPU, with the second bounce on and off, and on the
 * Three.js port, whose solver three times as one group. The rebuilt solver
 * also runs on tinybvh's trees (`trees` below), the GI platform's fallback
 * builder. Each arm runs in a fresh copy of the gallery, several rounds
 * over, in an order that changes every round so no arm always runs first or
 * last.
 *
 * Since pmndrs/gi#129 the rebuilt solver runs as a technique on the GI
 * platform, which holds the gallery as the three.js adapter copies it in: a
 * tree a mesh geometry (the blocks share one) under a top level of every
 * object. Until then it ran on the stand-alone transport, over one tree of
 * all the fixed meshes, and this page also timed a tree an object; neither
 * form exists on the platform, so the rows from before then are not
 * comparable with these.
 *
 * Each arm is timed twice: back to back, every frame drawn as soon as the GPU
 * finished the one before, and at the display's rate. Back to back is the
 * comparison: at the display's rate these frames leave the GPU idle most of
 * the time, it lowers its clock, and by how much depends on the arm's own
 * load, so the lighter arm is slowed more (NOTES, "at 60 Hz with a light
 * load").
 *
 * This page measures. It fails only if a frame went untimed or an arm ran
 * something other than what was asked: another backend or size, trees from
 * another builder, or a picture unlike the default trees' (the trees hold the
 * same triangles, so the light must be the same).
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

/**
 * Which builder makes the platform's trees of the gallery (the gallery's `trees` parameter):
 * - `default`: the platform's own, the GPU's H-PLOC on a device with subgroups (#26);
 * - `tinybvh`: tinybvh's default builder in the platform's worker, its fallback.
 */
type Trees = 'default' | 'tinybvh';

interface Arm {
    name: string;
    backend: 'split' | 'three';
    bounce: boolean;
    /** The rebuilt solver only; the port builds its own tree. */
    trees?: Trees;
}

// The first four names are the ones earlier runs recorded. Rows from before pmndrs/gi#129 ran on the
// stand-alone transport's one merged tree (see the file comment); those from before 2026-11-29 on
// tinybvh's.
const ARMS: Arm[] = [
    { name: 'rebuilt, bounce on', backend: 'split', bounce: true, trees: 'default' },
    { name: 'rebuilt, bounce off', backend: 'split', bounce: false, trees: 'default' },
    { name: 'port, bounce on', backend: 'three', bounce: true },
    { name: 'port, bounce off', backend: 'three', bounce: false },
    { name: 'rebuilt, tinybvh trees, bounce on', backend: 'split', bounce: true, trees: 'tinybvh' },
    { name: 'rebuilt, tinybvh trees, bounce off', backend: 'split', bounce: false, trees: 'tinybvh' },
];

/** The builder every tree of an arm must come from, as the gallery names it (`treesBuiltBy`). */
const TREE_BUILDER: Record<Trees, string> = { default: 'gpu-hploc', tinybvh: 'tinybvh' };

/**
 * How far an arm's last picture may be from the default trees' at the same tick, as a mean over
 * the pixels' channels out of 255. The trees hold the same triangles, so the light is the same,
 * but two runs of one arm are not the same picture: they are 0.04 to 0.10 apart with the bounce
 * off and 0.10 to 0.19 with it on (`pictureRepeat`, 2026-11-29), and the other trees' pictures
 * measured the same distance from the default's. The limit is well above that and at what two
 * different solvers are apart on this rail (`rc-backends`: 0.3 to 0.45).
 */
const MAX_PICTURE_DIFFERENCE = 0.5;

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
    /** The rebuilt solver's ray tracing trees by builder. */
    treesBuiltBy?: Record<string, number>;
    /** Which of the technique's paths traced the rebuilt solver's rays: one fused kernel, or the separate passes. */
    tracePath?: string | null;
}

/** Each run's picture after its measured frames, kept out of the report: only compared between arms. */
const pictures = new Map<ArmRun, Uint8ClampedArray>();

async function runArm(arm: Arm, round: number): Promise<ArmRun> {
    const frame = document.createElement('iframe');
    frame.style.cssText = `width:${WIDTH}px;height:${HEIGHT}px;border:0;display:block;`;
    const query = new URLSearchParams({
        verify: '1', scene: 'gallery', backend: arm.backend, resolve: 'native', stride: String(STRIDE),
        bounce: arm.bounce ? 'on' : 'off', passes: '1',
        ...(arm.trees && arm.trees !== 'default' ? { trees: arm.trees } : {}),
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
        const treesBuiltBy = after.occupancy?.treesBuiltBy;
        if (arm.trees) {
            const builders = Object.keys(treesBuiltBy ?? {});
            assert(builders.length === 1 && builders[0] === TREE_BUILDER[arm.trees],
                `${arm.name}: its trees should all come from ${TREE_BUILDER[arm.trees]}, the gallery built ${JSON.stringify(treesBuiltBy)}`);
            const trees = Object.values(treesBuiltBy!)[0];
            assert(trees > 0, `${arm.name}: the gallery built no trees`);
        }
        const run: ArmRun = {
            arm: arm.name, round, backToBack, atDisplayRate, probes: after.occupancy?.peakProbes ?? [], capacities: after.occupancy?.capacities ?? [],
            treesBuiltBy, tracePath: after.occupancy?.tracePath,
        };
        pictures.set(run, after.pixels);
        return run;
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
    // Every arm drew the same number of frames from the same tick, so its last picture is of the same
    // moment: on other trees it must be the default trees' picture.
    const apart = (a: ArmRun, b: ArmRun): number => {
        const picture = pictures.get(a)!;
        const other = pictures.get(b)!;
        assert(picture.length === other.length, `${a.arm} and ${b.arm} drew pictures of different sizes`);
        let sum = 0;
        for (let index = 0; index < picture.length; index++) sum += Math.abs(picture[index] - other[index]);
        return sum / picture.length;
    };
    const pictureDifference: Record<string, number> = {};
    // The same arm again in a later round, against its first: how far two runs of one thing are apart.
    const pictureRepeat: Record<string, number> = {};
    for (const run of runs) {
        const arm = ARMS.find((candidate) => candidate.name === run.arm)!;
        if (arm.backend !== 'split') continue;
        if (run.round > 0) pictureRepeat[`${run.arm}, round ${run.round}`] = apart(run, runs.find((other) => other.arm === run.arm && other.round === 0)!);
        if (arm.trees === 'default') continue;
        const reference = runs.find((other) => other.round === run.round && ARMS.some((candidate) =>
            candidate.name === other.arm && candidate.trees === 'default' && candidate.bounce === arm.bounce))!;
        const difference = apart(run, reference);
        pictureDifference[`${run.arm}, round ${run.round}`] = difference;
        assert(difference <= MAX_PICTURE_DIFFERENCE,
            `${run.arm}, round ${run.round}: its picture is ${difference.toFixed(3)} of 255 from the default trees', more than ${MAX_PICTURE_DIFFERENCE}`);
    }
    data.pictureDifference = pictureDifference;
    data.pictureRepeat = pictureRepeat;
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
