/**
 * How much bounce light the rebuilt Split RC solver and the Three.js port put
 * on example 11's Sponza, in linear light, and which part of the light the two
 * disagree on.
 *
 * Each arm holds four views still and reads the mean of the bounce light
 * (albedo times irradiance, before tone mapping and the upscaler) over the
 * middle third of the picture: the example's own meter. The variants switch
 * one part of the light off at a time on both solvers, so the ratio of port
 * to rebuilt can be read for the sky and glowing curtains alone, the sun
 * alone, and each with and without the second bounce.
 *
 * `PAGES_BASE=/gi/ pnpm examples:build`, then
 * `pnpm test:gpu --filter rc-split-sponza-light`
 */

import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import { EXAMPLES_SITE_BASE, type AdapterSummary } from '../../contract.ts';
import { waitForRailControl } from '../rc-rail/frame.ts';

const WIDTH = 1920;
const HEIGHT = 1080;
/** Frames a view is held before it is read. */
const SETTLE_FRAMES = 300;
/** Frames read after that; their mean is the reading. */
const READ_FRAMES = 16;

const VIEWS = [
    { name: 'opening view', camera: 'receiver', frame: 0 },
    { name: 'walk, frame 90', camera: 'rail', frame: 90 },
    { name: 'walk, frame 270', camera: 'rail', frame: 270 },
    { name: 'walk, frame 450', camera: 'rail', frame: 450 },
] as const;

/** What each variant adds to the example's address. Both solvers trace the sun, so they do the same work. */
const VARIANTS: { name: string; extra: Record<string, string>; only?: 'three' }[] = [
    { name: 'as the demo runs', extra: {} },
    { name: 'no second bounce', extra: { bounce: 'off' } },
    { name: 'no sun', extra: { sun: 'off' } },
    { name: 'no sun, no second bounce', extra: { sun: 'off', bounce: 'off' } },
    { name: 'no adaptive level of detail', extra: { adaptiveLOD: 'off' } },
    { name: 'probes not split by direction', extra: { orientations: 'off' }, only: 'three' },
    { name: 'probes not split by direction, no adaptive level of detail', extra: { orientations: 'off', adaptiveLOD: 'off' }, only: 'three' },
];
/** `VITE_RC_LIGHT_VARIANTS`: variant names separated by | to run, in place of all of them. */
const WANTED = (import.meta.env.VITE_RC_LIGHT_VARIANTS as string | undefined)?.split('|').map((name) => name.trim()).filter(Boolean);
const RUN_VARIANTS = WANTED?.length ? VARIANTS.filter((variant) => WANTED.includes(variant.name)) : VARIANTS;

const progress = document.querySelector('output')!;

interface Reading { backend: string; variant: string; view: string; bounceLight: number; probes: number[] }

async function runArm(backend: 'split' | 'three', variant: (typeof VARIANTS)[number]): Promise<Reading[]> {
    const frame = document.createElement('iframe');
    frame.style.cssText = `width:${WIDTH}px;height:${HEIGHT}px;border:0;display:block;`;
    const query = new URLSearchParams({ verify: '1', scene: 'sponza', backend, resolve: 'upscale', camera: 'receiver', sunAtHits: 'traced', ...variant.extra });
    frame.src = new URL(`${EXAMPLES_SITE_BASE}11-radiance-cascades/?${query}`, location.origin).href;
    document.body.append(frame);
    try {
        const control = await waitForRailControl(frame);
        const readings: Reading[] = [];
        for (const view of VIEWS) {
            progress.textContent = `Sponza on ${backend}, ${variant.name}, ${view.name}…`;
            const pose = { camera: view.camera, frame: view.frame, advance: false, view: 'indirect' } as const;
            await control.render({ ...pose, frames: SETTLE_FRAMES, backToBack: true });
            const run = (await control.render({ ...pose, frames: READ_FRAMES, occupancy: true, linearReceiver: true } as Parameters<typeof control.render>[0])) as
                Awaited<ReturnType<typeof control.render>> & { linearReceiver: { luma: number }[] };
            assert(run.backend === backend, `asked for ${backend}, the example ran ${run.backend}`);
            assert(run.linearReceiver.length === READ_FRAMES, `${run.linearReceiver.length} of ${READ_FRAMES} frames were metered`);
            const bounceLight = run.linearReceiver.reduce((sum, sample) => sum + sample.luma, 0) / READ_FRAMES;
            readings.push({ backend, variant: variant.name, view: view.name, bounceLight, probes: run.occupancy?.peakProbes ?? [] });
        }
        return readings;
    } finally {
        const unloaded = new Promise((resolve) => frame.addEventListener('load', resolve, { once: true }));
        frame.src = 'about:blank';
        await unloaded;
        frame.remove();
    }
}

const startTime = performance.now();
const readings: Reading[] = [];
const data: Record<string, unknown> = { width: WIDTH, height: HEIGHT, settleFrames: SETTLE_FRAMES, readFrames: READ_FRAMES, readings };
let adapter: AdapterSummary | null = null;

try {
    const gpuAdapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (gpuAdapter) adapter = summarizeAdapter(gpuAdapter);
    for (const variant of RUN_VARIANTS) {
        if (!variant.only) readings.push(...(await runArm('split', variant)));
        readings.push(...(await runArm('three', variant)));
    }
    progress.remove();
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    progress.remove();
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
