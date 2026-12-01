/**
 * SRC.5d: Split Radiance Cascades in the viewer, on the viewer's own code
 * (`ViewerCore` and its `split-rc` technique,
 * apps/viewer/src/techniques/split-rc-technique.ts), at each scene's first
 * bookmark, 1280 × 720:
 *
 * - it starts (the platform prepares, the scene is copied) and draws GI on,
 *   GI only, GI off, and the wipe against DDGI;
 * - no device error, nothing logged as an error, the technique never fails
 *   (a `GILimitError` from the device's limits would show here);
 * - its irradiance (what the composite multiplies by `giAlbedo / π`) holds no
 *   NaN, infinite or negative value after frames 1, 30, 60 and 120, and some
 *   light by frame 120;
 * - a resize of the canvas while it runs (smaller, then back) gives an
 *   irradiance texture of the new size and no device error. Split RC
 *   replaces its texture at its first screen and at every resize, and the
 *   three adapter must stop binding the old one (`ThreeGI` replaces its
 *   light): the device errors counted from frame 1 on cover the first
 *   screen, this covers the resize.
 *
 * Recorded, not judged:
 * - how full each cascade is (`readStats`: probes alive, capacity, cells
 *   that got no probe because the cascade was full), the technique's
 *   counters and memory, and the share of pixels the solver has light for;
 * - what the GI costs, the same way for Split RC and DDGI: the wall time of
 *   a frame drawn and waited for, GI on minus GI off, in alternating rounds.
 *   This is not GPU time alone: the CPU's recording of the frame is in it;
 * - the GPU time of each of Split RC's passes, as the stats box gets them
 *   (the technique's `statsSnapshot`): the median of TIMED_FRAMES frames.
 *
 * Judged where the device has timestamps: the stats snapshot has pass times,
 * their sum is above zero, and the rays' pass is among them. The platform's
 * timer reads the screen stage's passes (NOTES, "The platform's GPU timer
 * times the screen stage since P6.6"); a viewer that stopped passing them on
 * would show "measuring..." for ever.
 *
 * With `VITE_SPLIT_RC_VIEWER_IMAGES=1` each view's picture (as the canvas
 * shows it: at the scene's own exposure, tone mapped) is returned as a JPEG
 * data URL (quality 0.92) in the report's data, under `images`. JPEG, not
 * PNG: the runner reads the report over DevTools, and five textured PNGs of
 * Sponza were too big for one message ("DevTools connection closed").
 * `VITE_SPLIT_RC_VIEWER_SCENES` picks the scenes (comma-separated, default
 * `cornell-box,two-room`; Sponza and Bistro need the downloads; one scene a
 * run when the pictures are returned). `VITE_SPLIT_RC_VIEWER_LINK` sets Split RC's settings the way
 * a viewer link does (`splitspacing=0.125&splitbounce=1`, see
 * techniques/split-rc-settings.ts). With `splitsource=world-cache` or
 * `world-cache-feedback` each scan also records the hits the radiance cache
 * knew and did not (`readStats().surfaceLight`), and a scan whose Split RC
 * does not run that bounce, or has no radiance cache beside it, or has the
 * cache's feedback other than the link asks, fails. With the default
 * (`cascades`) or `network`, a scan with a radiance cache beside Split RC
 * fails: the cache runs only to feed the hash grid choices. With
 * `splitsource=network` (needs the private `@pathtracer/mlp`) each scan
 * records the network's training steps and whether its answers are added
 * yet, and a scan whose Split RC does not run the network fails.
 */

import { reportGpuTest, summarizeAdapterInfo } from '../../client.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { ViewerCore, type ViewLayout } from '../../../../apps/viewer/src/core/viewer-core.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { defaultExposureEv } from '../../../../scenes/src/manifest.ts';
import type { GiMode } from '../../../../apps/viewer/src/scene/layers.ts';
import { bounceCacheFeedback, readSplitRcSettings, solverBounceSource } from '../../../../apps/viewer/src/techniques/split-rc-settings.ts';
import { SplitRcViewerTechnique } from '../../../../apps/viewer/src/techniques/split-rc-technique.ts';
import type { TechniqueId } from '../../../../apps/viewer/src/techniques/types.ts';

const WIDTH = 1280;
const HEIGHT = 720;
const env = import.meta.env as Record<string, unknown>;
const textFromEnv = (name: string): string | null => (typeof env[name] === 'string' && (env[name] as string).trim() !== '' ? (env[name] as string).trim() : null);
const SCENES = textFromEnv('VITE_SPLIT_RC_VIEWER_SCENES')?.split(',').map((id) => id.trim()) ?? ['cornell-box', 'two-room'];
const SETTINGS = readSplitRcSettings(new URLSearchParams(textFromEnv('VITE_SPLIT_RC_VIEWER_LINK') ?? ''));
const IMAGES = textFromEnv('VITE_SPLIT_RC_VIEWER_IMAGES') === '1';
/** The radiance cache's technique id: its counters under this name on Split RC's platform say it runs there. */
const RADIANCE_CACHE_ID = 'radiance-cache';
/** Frames after the start, GI on, at which the irradiance is scanned. */
const SCAN_FRAMES = [1, 30, 60, 120];
/** Frames drawn for each view before it is kept. */
const FRAMES_PER_VIEW = 8;
/** The resize step: this size, then back to WIDTH x HEIGHT. */
const RESIZED_WIDTH = 960;
const RESIZED_HEIGHT = 540;
/** How long the techniques get to start, per scene (DDGI's warm-up on Sponza is the longest). */
const START_TIMEOUT_MS = 600000;
/** The cost measurement: rounds of GI off and GI on, alternating, each this many frames. */
const COST_ROUNDS = 4;
const COST_FRAMES = 20;
/** Frames whose pass times are read for the median. */
const TIMED_FRAMES = 40;

const startTime = performance.now();
const logLines: string[] = [];
const log = (message: string): void => {
    logLines.push(message);
};
const consoleErrors: string[] = [];
const originalError = console.error.bind(console);
console.error = (...args: unknown[]) => {
    consoleErrors.push(args.map(String).join(' '));
    originalError(...args);
};

const round = (value: number, digits = 3): number => Number(value.toFixed(digits));

function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = sorted.length >> 1;
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

async function drawFrames(core: ViewerCore, frames: number): Promise<void> {
    for (let frame = 0; frame < frames; frame++) await core.renderThroughLoop();
    await core.device.queue.onSubmittedWorkDone();
}

/** Sets the layout and runs set-up steps (DDGI's warm-up) until every technique on screen is ready. */
async function showReady(core: ViewerCore, layout: Partial<ViewLayout>): Promise<void> {
    core.setLayout(layout);
    const started = performance.now();
    while (core.preparing) {
        if (performance.now() - started > START_TIMEOUT_MS) throw new Error(`${core.loaded?.manifest.id}: the techniques on screen did not start in ${START_TIMEOUT_MS / 1000} s`);
        await core.pumpPrepare(50);
        await core.renderThroughLoop();
    }
}

/**
 * The canvas as drawn, as a JPEG data URL. Read in the same task as the frame
 * that drew it (the continuation of `renderThroughLoop` runs before the
 * browser presents), so the canvas still holds that frame.
 */
async function capture(core: ViewerCore, canvas: HTMLCanvasElement): Promise<string> {
    await core.renderThroughLoop();
    return canvas.toDataURL('image/jpeg', 0.92);
}

/** NaN, infinite and negative values in Split RC's irradiance, its mean, and the share of pixels it has light for (alpha 1). */
async function scanIrradiance(device: GPUDevice, texture: GPUTexture): Promise<{ nonFinite: number; negative: number; meanRgb: number; litShare: number }> {
    const values = halves(await readTexture(device, texture, 8, texture.width, texture.height));
    let nonFinite = 0;
    let negative = 0;
    let sum = 0;
    let lit = 0;
    for (let index = 0; index < values.length; index++) {
        const value = values[index];
        if (!Number.isFinite(value)) nonFinite++;
        else if (index % 4 === 3) {
            if (value > 0.5) lit++;
        } else {
            if (value < 0) negative++;
            sum += value;
        }
    }
    const pixels = values.length / 4;
    return { nonFinite, negative, meanRgb: round(sum / (pixels * 3), 5), litShare: round(lit / pixels, 4) };
}

/**
 * The GI's wall-clock cost on this view: frames drawn and waited for, GI off
 * and GI on in alternating rounds (off-on, on-off, ...) so clock drift
 * cancels; per round the median of each, then on minus off.
 */
async function giCost(core: ViewerCore, technique: TechniqueId): Promise<{ onMs: number; offMs: number; giMs: number; perRound: number[] }> {
    const timed = async (mode: GiMode): Promise<number> => {
        core.setLayout({ left: technique, right: null, giMode: mode });
        await drawFrames(core, 4);
        const times: number[] = [];
        for (let frame = 0; frame < COST_FRAMES; frame++) {
            const startedAt = await core.renderThroughLoop();
            await core.device.queue.onSubmittedWorkDone();
            times.push(performance.now() - startedAt);
        }
        return median(times);
    };
    const on: number[] = [];
    const off: number[] = [];
    for (let index = 0; index < COST_ROUNDS; index++) {
        const order: GiMode[] = index % 2 === 0 ? ['off', 'on'] : ['on', 'off'];
        for (const mode of order) (mode === 'on' ? on : off).push(await timed(mode));
    }
    const perRound = on.map((value, index) => round(value - off[index]));
    return { onMs: round(median(on)), offMs: round(median(off)), giMs: round(perRound.reduce((sum, value) => sum + value, 0) / perRound.length), perRound };
}

/**
 * The GPU time of each of Split RC's passes as the viewer's stats box gets
 * them: the median over `frames` frames, in milliseconds, and their sum.
 * Timings arrive a few frames late, so a frame may repeat the one before.
 */
async function passTimes(core: ViewerCore, technique: SplitRcViewerTechnique, frames: number): Promise<{ passes: Record<string, number>; totalMs: number; framesTimed: number }> {
    const samples = new Map<string, number[]>();
    let framesTimed = 0;
    for (let frame = 0; frame < frames; frame++) {
        await drawFrames(core, 1);
        const snapshot = technique.statsSnapshot();
        if (!snapshot || snapshot.passes.size === 0) continue;
        framesTimed++;
        for (const [name, ms] of snapshot.passes) {
            const list = samples.get(name) ?? [];
            list.push(ms);
            samples.set(name, list);
        }
    }
    const passes: Record<string, number> = {};
    let totalMs = 0;
    for (const [name, list] of samples) {
        passes[name] = round(median(list));
        totalMs += median(list);
    }
    return { passes, totalMs: round(totalMs), framesTimed };
}

const failures: string[] = [];
const data: Record<string, unknown> = { settings: SETTINGS, width: WIDTH, height: HEIGHT };
const images: Record<string, Record<string, string>> = {};
let core: ViewerCore | null = null;
try {
    const canvas = document.createElement('canvas');
    canvas.width = WIDTH;
    canvas.height = HEIGHT;
    canvas.style.display = 'block';
    canvas.style.width = `min(100vw, calc(100vh * ${WIDTH} / ${HEIGHT}))`;
    canvas.style.aspectRatio = `${WIDTH} / ${HEIGHT}`;
    document.body.style.margin = '0';
    document.body.style.overflow = 'hidden';
    document.body.append(canvas);
    core = await ViewerCore.create(canvas);
    core.resize(WIDTH, HEIGHT);
    core.configureSplitRc(SETTINGS);
    const manifests = loadAllManifests();
    data.maxStorageBufferBindingSize = core.device.limits.maxStorageBufferBindingSize;
    data.maxStorageBuffersPerShaderStage = core.device.limits.maxStorageBuffersPerShaderStage;

    for (const sceneId of SCENES) {
        const manifest = manifests.find((candidate) => candidate.id === sceneId);
        if (!manifest) throw new Error(`no manifest '${sceneId}'`);
        core.layout = { left: 'split-rc', right: null, giMode: 'on', split: 0.5 };
        const loadStarted = performance.now();
        await core.loadScene(manifest, () => {});
        const loadMs = performance.now() - loadStarted;
        // The scene's own exposure, as the viewer opens it (Sponza +2: its sun is weak and most of it is in shade).
        core.setExposureEv(defaultExposureEv(manifest));
        const bookmark = manifest.cameras[0];
        core.camera.position.set(...bookmark.position);
        core.camera.fov = bookmark.fovYDeg;
        core.camera.lookAt(...bookmark.target);
        core.camera.updateProjectionMatrix();
        core.camera.updateMatrixWorld(true);
        const errorsBefore = core.gpuErrors.length;
        const sceneImages: Record<string, string> = {};
        images[sceneId] = sceneImages;

        const startStarted = performance.now();
        await showReady(core, { left: 'split-rc', right: null, giMode: 'on' });
        const startMs = performance.now() - startStarted;
        const technique = core.getTechnique('split-rc');
        if (!(technique instanceof SplitRcViewerTechnique)) throw new Error('the split-rc technique is not Split RC');
        if (technique.failed) {
            failures.push(`${sceneId}: Split RC failed: ${technique.failed}`);
            data[sceneId] = { failed: technique.failed };
            log(`${sceneId}: Split RC failed: ${technique.failed}`);
            core.unloadScene();
            continue;
        }

        // The scan: frames 1, 30, 60 and 120 after the start, GI on, with each frame's probe counts.
        const scans: Record<string, unknown>[] = [];
        let drawn = 0;
        for (const frame of SCAN_FRAMES) {
            await drawFrames(core, frame - drawn);
            drawn = frame;
            const splitRc = technique.splitRc;
            const irradianceTexture = splitRc?.irradiance;
            if (!splitRc || !irradianceTexture) {
                failures.push(`${sceneId}: no irradiance after frame ${frame}`);
                continue;
            }
            const irradiance = await scanIrradiance(core.device, irradianceTexture);
            const stats = await splitRc.readStats();
            scans.push({
                frame,
                deviceErrorsSoFar: core.gpuErrors.length - errorsBefore,
                irradiance,
                probes: stats.cascades.map((cascade) => ({ alive: cascade.probes, capacity: cascade.capacity, born: cascade.born, unassigned: cascade.unassigned })),
                // With "Bounce from" the radiance cache (splitsource=world-cache): the hits the cache knew and did not.
                bounceSource: splitRc.bounceSource,
                surfaceLight: stats.surfaceLight,
                // Whether the radiance cache runs beside Split RC (only for the two hash grid choices), and with its feedback on.
                cacheStacked: RADIANCE_CACHE_ID in (technique.giPlatform?.stats.counters ?? {}),
                cacheFeedback: technique.describeSettings().cache_feedback === 1,
                // With "Bounce from" the network (splitsource=network): its training steps and whether its answers are added yet.
                network: splitRc.network ? { trainingSteps: splitRc.counters['network training steps'], bounceOn: splitRc.counters['network bounce on'] === 1 } : null,
            });
            // The radiance cache stacked on Split RC's platform shows its counters there, under its id.
            const cacheStacked = RADIANCE_CACHE_ID in (technique.giPlatform?.stats.counters ?? {});
            const askedSource = SETTINGS.secondBounce ? solverBounceSource(SETTINGS.bounceSource) : 'cascades';
            if (askedSource === 'network' && splitRc.bounceSource !== 'network') {
                failures.push(`${sceneId} frame ${frame}: the link asks for the bounce from the network, and Split RC runs '${splitRc.bounceSource}'`);
            }
            if (askedSource === 'world-cache' && !cacheStacked) failures.push(`${sceneId} frame ${frame}: the link asks for the bounce from the radiance cache, and no radiance cache runs`);
            if (askedSource !== 'world-cache' && cacheStacked) failures.push(`${sceneId} frame ${frame}: the link asks for the bounce from '${SETTINGS.bounceSource}', and a radiance cache runs beside Split RC`);
            const cacheFeedbackOn = technique.describeSettings().cache_feedback === 1;
            if (cacheFeedbackOn !== (cacheStacked && bounceCacheFeedback(SETTINGS.bounceSource))) {
                failures.push(`${sceneId} frame ${frame}: the link asks for '${SETTINGS.bounceSource}', and the radiance cache's feedback is ${cacheFeedbackOn ? 'on' : 'off'}`);
            }
            if (askedSource === 'world-cache' && (splitRc.bounceSource !== 'world-cache' || !stats.surfaceLight)) {
                failures.push(`${sceneId} frame ${frame}: the link asks for the bounce from the radiance cache, and Split RC runs '${splitRc.bounceSource}'`);
            }
            if (irradiance.nonFinite > 0 || irradiance.negative > 0) failures.push(`${sceneId} frame ${frame}: the irradiance has ${irradiance.nonFinite} values not finite and ${irradiance.negative} negative`);
            if (frame === SCAN_FRAMES[SCAN_FRAMES.length - 1] && !(irradiance.meanRgb > 0)) failures.push(`${sceneId} frame ${frame}: no irradiance anywhere`);
        }
        const splitRcCore = technique.splitRc!;
        const memory = splitRcCore.solver?.memory ?? null;
        const counters = { ...splitRcCore.counters };
        const memoryBytes = splitRcCore.memoryBytes;
        if (IMAGES) sceneImages['split-rc on'] = await capture(core, canvas);

        // The passes' GPU times, as the stats box shows them.
        const gpuPasses = await passTimes(core, technique, TIMED_FRAMES);
        if (core.device.features.has('timestamp-query')) {
            const names = Object.keys(gpuPasses.passes);
            if (gpuPasses.framesTimed === 0) failures.push(`${sceneId}: the stats snapshot had no pass times in ${TIMED_FRAMES} frames`);
            else if (!(gpuPasses.totalMs > 0)) failures.push(`${sceneId}: the passes' GPU times add up to ${gpuPasses.totalMs} ms`);
            else if (!names.some((name) => name.startsWith('trace'))) failures.push(`${sceneId}: no pass that traces rays among the timed passes: ${names.join(', ')}`);
        }

        const views: string[] = [];
        for (const mode of ['only', 'off', 'on'] as GiMode[]) {
            core.setLayout({ giMode: mode });
            await drawFrames(core, FRAMES_PER_VIEW);
            if (IMAGES && mode === 'only') sceneImages['split-rc gi-only'] = await capture(core, canvas);
            views.push(`split-rc gi ${mode} (device errors so far ${core.gpuErrors.length - errorsBefore})`);
        }

        // The resize: smaller, then back, GI on. The irradiance follows the drawing buffer's size.
        core.setLayout({ giMode: 'on' });
        for (const [width, height] of [
            [RESIZED_WIDTH, RESIZED_HEIGHT],
            [WIDTH, HEIGHT],
        ]) {
            core.resize(width, height);
            await drawFrames(core, FRAMES_PER_VIEW);
            const pixelRatio = core.renderer.getPixelRatio();
            const expected = [Math.floor(width * pixelRatio), Math.floor(height * pixelRatio)];
            const irradiance = technique.splitRc?.irradiance;
            const size = irradiance ? [irradiance.width, irradiance.height] : null;
            if (!size || size[0] !== expected[0] || size[1] !== expected[1]) failures.push(`${sceneId}: after a resize to ${width} x ${height} the irradiance is ${size ? size.join(' x ') : 'missing'}, not ${expected.join(' x ')}`);
            views.push(`split-rc resized to ${width} x ${height}, irradiance ${size ? size.join(' x ') : 'missing'} (device errors so far ${core.gpuErrors.length - errorsBefore})`);
        }
        const splitRcCost = await giCost(core, 'split-rc');

        // GI off is the same picture for every technique: the plain scene pass.
        await showReady(core, { left: 'none', right: null, giMode: 'on' });
        await drawFrames(core, FRAMES_PER_VIEW);
        if (IMAGES) sceneImages['gi off'] = await capture(core, canvas);

        // DDGI, warmed up the viewer's way, for comparison.
        const ddgiStarted = performance.now();
        await showReady(core, { left: 'ddgi', right: null, giMode: 'on' });
        const ddgiStartMs = performance.now() - ddgiStarted;
        await drawFrames(core, 60);
        if (IMAGES) sceneImages['ddgi on'] = await capture(core, canvas);
        core.setLayout({ giMode: 'only' });
        await drawFrames(core, FRAMES_PER_VIEW);
        if (IMAGES) sceneImages['ddgi gi-only'] = await capture(core, canvas);
        const ddgiCost = await giCost(core, 'ddgi');

        await showReady(core, { left: 'split-rc', right: 'ddgi', giMode: 'on', split: 0.5 });
        await drawFrames(core, FRAMES_PER_VIEW);
        views.push('wipe split-rc | ddgi');

        const newErrors = core.gpuErrors.slice(errorsBefore);
        if (newErrors.length > 0) failures.push(`${sceneId}: device errors: ${newErrors.slice(0, 3).join(' | ')}`);
        if (technique.failed) failures.push(`${sceneId}: Split RC failed: ${technique.failed}`);
        const status = core.statusLines();
        data[sceneId] = {
            loadMs: Math.round(loadMs),
            splitRcStartMs: Math.round(startMs),
            ddgiStartMs: Math.round(ddgiStartMs),
            views,
            scans,
            counters,
            memoryBytes,
            memory,
            splitRcCost,
            gpuPasses,
            ddgiCost,
            status,
            gpuErrors: newErrors.length,
        };
        log(`${sceneId}: Split RC passes ${gpuPasses.totalMs} ms on the GPU (${Object.entries(gpuPasses.passes).map(([name, ms]) => `${name} ${ms}`).join(', ')})`);
        log(`${sceneId}: Split RC GI ${splitRcCost.giMs} ms (wall, on - off), DDGI ${ddgiCost.giMs} ms; ${(memoryBytes / 2 ** 20).toFixed(1)} MiB; ${status.join(' / ')}`);
        if (sceneId !== SCENES[SCENES.length - 1]) core.unloadScene();
        else {
            // Split RC alone, GI on, for the runner's screenshot.
            core.setLayout({ left: 'split-rc', right: null, giMode: 'on' });
            await drawFrames(core, FRAMES_PER_VIEW);
        }
    }
    if (IMAGES) data.images = images;
    if (consoleErrors.length > 0) failures.push(`logged errors: ${consoleErrors.slice(0, 3).join(' | ')}`);
    reportGpuTest({
        status: failures.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data,
        adapter: summarizeAdapterInfo(core.device.adapterInfo, core.device.features),
        deviceErrors: core.gpuErrors,
        startTime,
        logLines,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), data, deviceErrors: core?.gpuErrors ?? [], startTime, logLines });
}
