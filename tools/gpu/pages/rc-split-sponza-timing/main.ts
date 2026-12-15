/**
 * Example 11's Sponza on the rebuilt Split RC solver and on the Three.js port,
 * timed the same way on both.
 *
 * The example's panel shows the rebuilt solver's whole frame and the port's
 * solver alone, which are not the same work. This page reads both numbers for
 * both arms:
 *
 * - **Whole frame**: from before the frame's first submit to after its last,
 *   so the G-buffer, the sun's shadow map, the solver and the upscaler.
 * - **Solver alone**: the rebuilt solver's passes added up, and the port's
 *   kernels as three times them, as one group.
 *
 * Each arm runs the demo's settings (the page's defaults on Sponza: temporal
 * upscale at display / render 2, 12 px probes, one ray per 4 pixels, second
 * bounce on, adaptive level of detail on), on the demo's opening view held
 * still and on the scripted walk. Each is timed back to back (the comparison:
 * see `rc-split-timing`) and at the display's rate (what the panel shows).
 *
 * `PAGES_BASE=/gi/ pnpm examples:build`, then
 * `pnpm test:gpu --filter rc-split-sponza-timing`
 */

import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import { EXAMPLES_SITE_BASE, type AdapterSummary } from '../../contract.ts';
import { waitForRailControl } from '../rc-rail/frame.ts';

/** The display's size; the picture is rendered at half of it each way. */
const WIDTH = 1920;
const HEIGHT = 1080;
/** Frames drawn back to back before the measured ones: the probes fill, the pipelines are warm, and the GPU's clock is up. */
const WARM_FRAMES = 240;
/** The example's timestamp window holds 120 frames. */
const MEASURED_FRAMES = 120;
const ROUNDS = 2;

type Backend = 'split' | 'three';
/**
 * `mergedStatics`: the rebuilt solver with the scene's fixed meshes in one tree (the example's
 * `statics=merged`, the platform's merged-statics trace lever), as the port's scene is.
 */
const ARMS: { name: string; backend: Backend; mergedStatics?: boolean; portKernels?: boolean; separateTrace?: boolean; extra?: Record<string, string> }[] = [
    { name: 'rebuilt', backend: 'split' },
    { name: 'port', backend: 'three' },
    // The demo's Sponza is three meshes, so one tree changes little here (2026-12-11); kept to show it.
    { name: 'rebuilt, one tree', backend: 'split', mergedStatics: true },
    // The port's kernels timed one by one (the example's `portKernels=1`), to set its tracing beside ours.
    // Its solver's total is the kernels added up, and its frame is split into more submits than the port's own.
    { name: 'port, kernel by kernel', backend: 'three', portKernels: true },
    // The rebuilt solver's rays traced, lit and deposited by separate passes (the example's `trace=separate`),
    // to see what each part of the fused kernel costs. Slower in total than the fused kernel.
    { name: 'rebuilt, separate passes', backend: 'split', separateTrace: true },
    // Without the scene's point lights (the example's `lights=off`): what their shadow rays and sampling cost each arm.
    { name: 'rebuilt, no point lights', backend: 'split', extra: { lights: 'off' } },
    { name: 'port, no point lights', backend: 'three', extra: { lights: 'off' } },
    // The platform's trees from tinybvh, its fallback builder, in place of the GPU's H-PLOC.
    { name: 'rebuilt, tinybvh trees', backend: 'split', extra: { trees: 'tinybvh' } },
    // The suspects inside the trace, each taken away from both arms where it can be (2026-12-11):
    // the sun's shadow ray from every hit, and the materials' textures and cut-outs.
    { name: 'rebuilt, no sun', backend: 'split', extra: { sun: 'off' } },
    { name: 'port, no sun', backend: 'three', extra: { sun: 'off' } },
    { name: 'rebuilt, no textures', backend: 'split', extra: { textures: 'off' } },
    { name: 'port, no textures', backend: 'three', extra: { textures: 'off' } },
    { name: 'rebuilt, no sun or textures', backend: 'split', extra: { sun: 'off', textures: 'off' } },
    { name: 'port, no sun or textures', backend: 'three', extra: { sun: 'off', textures: 'off' } },
    // The port tracing a shadow ray to the sun from every hit, as the rebuilt solver does, in place of
    // reading the sun's shadow map there (its `useShadowMap`, on in the demo).
    { name: 'port, sun by shadow rays', backend: 'three', extra: { sunAtHits: 'traced' } },
    { name: 'rebuilt, sun by shadow map', backend: 'split', extra: { sunAtHits: 'shadowMap' } },
    { name: 'rebuilt, shadow map with traced edges', backend: 'split', extra: { sunAtHits: 'shadowMapTracedEdges' } },
    // pmndrs/gi#157: a hit with no second-bounce probe reads the screen's probes there.
    { name: 'rebuilt, bounce from screen probes', backend: 'split', extra: { screenBounce: 'on' } },
    // The platform's quantized tree nodes (32 bytes a node in place of 64).
    { name: 'rebuilt, quantized nodes', backend: 'split', extra: { nodes: 'quantized' } },
];
/** `VITE_RC_SPONZA_ARMS`: arm names separated by | to run, in place of all of them. */
const WANTED = (import.meta.env.VITE_RC_SPONZA_ARMS as string | undefined)?.split('|').map((name) => name.trim()).filter(Boolean);
const RUN_ARMS = WANTED ? ARMS.filter((arm) => WANTED.includes(arm.name)) : ARMS;
/** The demo's opening view held still, and the scripted walk of the atrium. */
const VIEWS = [
    { name: 'still', camera: 'receiver', advance: false },
    { name: 'walk', camera: 'rail', advance: true },
] as const;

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
    /** The solver alone: the rebuilt solver's passes added up a frame at a time, or the port's kernels as one group. */
    solver: Spread;
    /** Each pass of the rebuilt solver, or each kernel of the port where they are timed one by one. Otherwise empty. */
    passes: Record<string, Spread>;
    /** Time between the frames' starts on the page. */
    frameInterval: Spread;
}

interface ArmRun {
    arm: string;
    view: string;
    round: number;
    renderSize: [number, number];
    backToBack: Timed;
    atDisplayRate: Timed;
    /** Probes alive in each cascade after the measured frames, and what each cascade can hold. */
    probes: number[];
    capacities: number[];
    tracePath?: string | null;
    /** With `mergedStatics`: how many of the scene's meshes share a tree. */
    mergedStatics?: unknown;
    /** Whether the rebuilt solver's rays read the sun from the renderer's shadow map in the measured frames. */
    sunShadowMapInUse?: boolean;
}

const progress = document.querySelector('output')!;

async function runArm(arm: (typeof ARMS)[number], view: (typeof VIEWS)[number], round: number): Promise<ArmRun> {
    progress.textContent = `Round ${round + 1}: Sponza on the ${arm.name} solver, ${view.name}…`;
    const frame = document.createElement('iframe');
    frame.style.cssText = `width:${WIDTH}px;height:${HEIGHT}px;border:0;display:block;`;
    const query = new URLSearchParams({ verify: '1', scene: 'sponza', backend: arm.backend, resolve: 'upscale', camera: view.camera, passes: '1', ...(arm.mergedStatics ? { statics: 'merged' } : {}), ...(arm.portKernels ? { portKernels: '1' } : {}), ...(arm.separateTrace ? { trace: 'separate' } : {}), ...arm.extra });
    frame.src = new URL(`${EXAMPLES_SITE_BASE}11-radiance-cascades/?${query}`, location.origin).href;
    document.body.append(frame);
    try {
        const control = await waitForRailControl(frame);
        const pose = { camera: view.camera, view: 'lit', advance: view.advance } as const;
        let renderSize: [number, number] = [0, 0];
        const timed = async (backToBack: boolean): Promise<Timed> => {
            const run = await control.render({ ...pose, frames: MEASURED_FRAMES, measure: true, backToBack });
            const measured = run.measurement;
            assert(run.backend === arm.backend, `asked for ${arm.backend}, the example ran ${run.backend}`);
            assert(measured, `${arm.name} returned no measurement`);
            assert(measured.timestampSupported, 'this adapter has no timestamp-query: nothing can be timed');
            renderSize = [measured.renderWidth, measured.renderHeight];
            const passes: Record<string, Spread> = {};
            let solver: Spread;
            if (arm.backend === 'split') {
                assert(measured.untimedFrames === 0 && measured.passMs.length === MEASURED_FRAMES,
                    `${arm.name}: ${measured.passMs.length} of ${MEASURED_FRAMES} frames were timed, ${measured.untimedFrames} had no room in the timer`);
                const names = new Set(measured.passMs.flatMap((byName) => Object.keys(byName)));
                for (const name of [...names].sort()) passes[name] = spread(measured.passMs.map((byName) => byName[name] ?? 0));
                solver = spread(measured.passMs.map((byName) => Object.values(byName).reduce((sum, ms) => sum + ms, 0)));
            } else if (arm.portKernels) {
                const kernelMs = (measured as unknown as { portKernelMs: Record<string, number>[] }).portKernelMs;
                const names = new Set(kernelMs.flatMap((byName) => Object.keys(byName)));
                for (const name of [...names].sort()) passes[name] = spread(kernelMs.map((byName) => byName[name] ?? 0));
                solver = spread(kernelMs.map((byName) => Object.values(byName).reduce((sum, ms) => sum + ms, 0)));
            } else {
                solver = spread(measured.gpuComputeMs);
                assert(solver.samples > 0, `${arm.name}: three timed none of the port's solver`);
            }
            return { wholeFrame: spread(measured.gpuFrameMs), solver, passes, frameInterval: spread(measured.frameIntervalsMs) };
        };
        await control.render({ ...pose, frame: 0, frames: WARM_FRAMES, backToBack: true });
        const backToBack = await timed(true);
        const atDisplayRate = await timed(false);
        // Reading the probe counts back waits on the GPU, so it comes after the timed frames.
        const after = await control.render({ ...pose, frames: 1, advance: false, occupancy: true });
        return {
            arm: arm.name, view: view.name, round, renderSize, backToBack, atDisplayRate,
            probes: after.occupancy?.peakProbes ?? [], capacities: after.occupancy?.capacities ?? [], tracePath: after.occupancy?.tracePath,
            mergedStatics: (after.occupancy as { mergedStatics?: unknown } | undefined)?.mergedStatics,
            sunShadowMapInUse: (after.occupancy as { sunShadowMapInUse?: boolean } | undefined)?.sunShadowMapInUse,
        };
    } finally {
        const unloaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }));
        frame.src = 'about:blank';
        await unloaded;
        frame.remove();
    }
}

const startTime = performance.now();
const runs: ArmRun[] = [];
const data: Record<string, unknown> = { width: WIDTH, height: HEIGHT, warmFrames: WARM_FRAMES, measuredFrames: MEASURED_FRAMES, rounds: ROUNDS, runs };
let adapter: AdapterSummary | null = null;

try {
    const gpuAdapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (gpuAdapter) adapter = summarizeAdapter(gpuAdapter);
    for (let round = 0; round < ROUNDS; round++) {
        for (const view of VIEWS) {
            // The arm that runs first changes every round, so neither always runs on the cooler GPU.
            for (let turn = 0; turn < RUN_ARMS.length; turn++) runs.push(await runArm(RUN_ARMS[(turn + round) % RUN_ARMS.length], view, round));
        }
    }
    progress.remove();
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    progress.remove();
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
