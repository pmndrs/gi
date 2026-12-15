/**
 * SRC.5d: what Split RC's ray stride costs and what it does to the light, in
 * the viewer's own code (`ViewerCore` and its `split-rc` technique), so the
 * viewer's default can be chosen. The stride is the side of the pixel block
 * that traces one ray a frame: 1 is one ray a pixel, 2 a quarter as many.
 *
 * One scene (`VITE_SPLIT_RC_BUDGET_SCENE`, default `two-room`) at its first
 * bookmark and default exposure, 1280 × 720, Split RC alone, GI on. For each
 * stride in `VITE_SPLIT_RC_BUDGET_STRIDES` (default `1,2,3,4`; the first is
 * the reference the others are compared with), with the other settings from
 * `VITE_SPLIT_RC_BUDGET_LINK` (a viewer link, `splitspacing=0.125&...`; the
 * link's own stride is not used). Or, to compare settings in one run, with
 * `VITE_SPLIT_RC_BUDGET_ARMS`: viewer links separated by `|`, each run at
 * every stride in turn (`splitprobes=32768|splitprobes=8192`, or
 * `splitlight=float32|splitlight=float16|splitlight=float32`); the first arm's
 * first stride is then the reference (pmndrs/gi#148):
 *
 * 1. Settling: a new technique (its history empty), the irradiance read back
 *    after frames 1, 2, 4, ... 512: its mean over the pixels it has light for
 *    (alpha above 0.5, "lit"), and the lit share; at frame 1 also the probes
 *    alive per cascade (whether the first frame already has its probes).
 *    The technique traces nothing until the platform's mesh trees are built
 *    (`SplitRcTechnique.waitingForTrees`), so frames are drawn until it
 *    traces; frame 1 is then the solver's first either way. With
 *    `VITE_SPLIT_RC_BUDGET_RESET=1` (the default) the solver's history is
 *    reset after that and frame 1 is the first after the reset; with `0`
 *    frame 1 is the first frame the solver traced (counted by the solver, so
 *    a frame the start already traced counts too).
 * 2. Flicker: 64 more frames, each read back, giving every pixel's luminance
 *    a temporal mean, a standard deviation, and the spread around its
 *    least-squares straight line over those frames (see `flicker`).
 * 3. GPU time: each pass's median over those 64 frames, as the stats box
 *    gets them, and their sum; beside them, the medians of the platform's
 *    other timed passes in the same frames (`otherGpuMs`: with "Bounce from"
 *    the radiance cache, the stacked cache's own passes).
 * 4. Probes alive per cascade after the run, the cells each cascade had no
 *    room for (`unassigned`), the solver's memory by part, and the
 *    technique's counters (the rays a frame at most among them).
 *
 * Recorded, not judged: which stride is good enough is the viewer's default,
 * a decision (DECISIONS.md) made from these numbers on several scenes, not a
 * threshold one page can hold. The page fails only when the run itself is
 * broken: a device error, an error logged, the technique failing, irradiance
 * that is not finite or negative, or no pass times on a device that has
 * timestamps.
 *
 * A stride changes how many rays there are, not what they estimate, so the
 * 64-frame mean image should stay within a few percent of the reference's on
 * average (`againstReference.bias`); what grows is the per-pixel difference
 * (`againstReference.meanAbsoluteDifference`: blur and leftover noise) and the
 * flicker. A bias well beyond a few percent would point at a bug, not a
 * budget.
 */

import { reportGpuTest, summarizeAdapterInfo } from '../../client.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { ViewerCore, type ViewLayout } from '../../../../apps/viewer/src/core/viewer-core.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { defaultExposureEv } from '../../../../scenes/src/manifest.ts';
import { readSplitRcSettings, sameSplitRcSettings, type SplitRcViewerSettings } from '../../../../apps/viewer/src/techniques/split-rc-settings.ts';
import { SplitRcViewerTechnique } from '../../../../apps/viewer/src/techniques/split-rc-technique.ts';

const WIDTH = 1280;
const HEIGHT = 720;
const env = import.meta.env as Record<string, unknown>;
const textFromEnv = (name: string): string | null => (typeof env[name] === 'string' && (env[name] as string).trim() !== '' ? (env[name] as string).trim() : null);
const SCENE_ID = textFromEnv('VITE_SPLIT_RC_BUDGET_SCENE') ?? 'two-room';
const STRIDES = (textFromEnv('VITE_SPLIT_RC_BUDGET_STRIDES') ?? '1,2,3,4').split(',').map((text) => Number(text.trim()));
const BASE_LINK = textFromEnv('VITE_SPLIT_RC_BUDGET_LINK') ?? '';
/** The settings compared: the arms' links, or the one link. */
const ARMS: { link: string; settings: SplitRcViewerSettings }[] = (textFromEnv('VITE_SPLIT_RC_BUDGET_ARMS') ?? BASE_LINK)
    .split('|')
    .map((link) => ({ link: link.trim(), settings: readSplitRcSettings(new URLSearchParams(link.trim())) }));
const RESET_TEXT = textFromEnv('VITE_SPLIT_RC_BUDGET_RESET') ?? '1';
/** Whether the solver's history is reset once the technique has started, so the settling curve counts from its first frame. */
const RESET_HISTORY = RESET_TEXT === '1';

/** Frames after the start at which the irradiance is read for the settling curve; the last is "settled". */
const SETTLING_FRAMES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
/** Frames after settling, each read back, for the flicker and the mean image; their pass times give the GPU cost. */
const FLICKER_FRAMES = 64;
/** The irradiance's alpha is 1 where the solver has light for the pixel, 0 where it has none. */
const LIT_ALPHA = 0.5;
/** "Settled" for `framesTo90`: within this fraction of the last settling frame's mean. */
const SETTLED_TOLERANCE = 0.1;
/** Flicker ignores pixels darker than this fraction of the image's average: their relative noise is noise over almost nothing. */
const FLICKER_FLOOR = 0.01;
/** Bytes per texel of the irradiance texture (rgba16float). */
const IRRADIANCE_TEXEL_BYTES = 8;
/** What the platform's timer puts before Split RC's pass names (`splitRcPassTimes` reads the same). */
const SPLIT_RC_PASS_PREFIX = 'split-rc/';
/** How long the technique gets to start, per stride. */
const START_TIMEOUT_MS = 600000;
/** How long the technique gets, once started, to find the platform's mesh trees built and trace its first frame. */
const TREES_TIMEOUT_MS = 120000;

const startTime = performance.now();
const logLines: string[] = [];
const log = (message: string): void => {
    logLines.push(message);
    // Also to the console, which the runner prints for a page that fails or times out: how far it got.
    console.info(`${((performance.now() - startTime) / 1000).toFixed(0)} s: ${message}`);
};
const consoleErrors: string[] = [];
const originalError = console.error.bind(console);
console.error = (...args: unknown[]) => {
    consoleErrors.push(args.map(String).join(' '));
    originalError(...args);
};

/** Four significant digits: the means span orders of magnitude between scenes. */
const significant = (value: number, digits = 4): number => (Number.isFinite(value) ? Number(value.toPrecision(digits)) : value);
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

/** Sets the layout and draws frames until every technique on screen has started. */
async function showReady(core: ViewerCore, layout: Partial<ViewLayout>): Promise<void> {
    core.setLayout(layout);
    const started = performance.now();
    while (core.preparing) {
        if (performance.now() - started > START_TIMEOUT_MS) throw new Error(`${core.loaded?.manifest.id}: the techniques on screen did not start in ${START_TIMEOUT_MS / 1000} s`);
        await core.pumpPrepare(50);
        await core.renderThroughLoop();
    }
}

/** Irradiance values that should never be there, over every readback of one stride. */
interface BadValues {
    nonFinite: number;
    negative: number;
}

/** The irradiance as RGBA numbers, counting values that are not finite or are negative into `bad`. */
async function readIrradiance(device: GPUDevice, texture: GPUTexture, bad: BadValues): Promise<Float32Array> {
    const values = halves(await readTexture(device, texture, IRRADIANCE_TEXEL_BYTES, texture.width, texture.height));
    for (let index = 0; index < values.length; index++) {
        const value = values[index];
        if (!Number.isFinite(value)) bad.nonFinite++;
        else if (value < 0 && index % 4 !== 3) bad.negative++;
    }
    return values;
}

/** One point of the settling curve: the mean of (R + G + B) / 3 over lit pixels, and the share of pixels lit. */
function settlingPoint(frame: number, values: Float32Array): { frame: number; mean: number; litShare: number } {
    let sum = 0;
    let lit = 0;
    const pixels = values.length / 4;
    for (let pixel = 0; pixel < pixels; pixel++) {
        const base = pixel * 4;
        if (!(values[base + 3] > LIT_ALPHA)) continue;
        lit++;
        sum += (values[base] + values[base + 1] + values[base + 2]) / 3;
    }
    return { frame, mean: lit > 0 ? sum / lit : 0, litShare: lit / pixels };
}

/**
 * Per-pixel luminance over a run of frames: sums, sums of squares and sums of
 * frame × luminance in doubles (64 frames of values near 1 add up without
 * losing the variance to rounding), and how many frames each pixel was lit
 * in. No frame is kept.
 *
 * The frame number t counts 0, 1, ... within the run. Its sums (Σt, Σt²) are
 * the same for every pixel lit in every frame, the only pixels the flicker
 * uses, so they are kept once rather than per pixel.
 */
class TemporalLuminance {
    readonly sum: Float64Array;
    readonly sumOfSquares: Float64Array;
    readonly sumOfFrameTimesLuminance: Float64Array;
    readonly litFrames: Uint16Array;
    frames = 0;
    sumOfFrames = 0;
    sumOfFrameSquares = 0;

    constructor(readonly pixels: number) {
        this.sum = new Float64Array(pixels);
        this.sumOfSquares = new Float64Array(pixels);
        this.sumOfFrameTimesLuminance = new Float64Array(pixels);
        this.litFrames = new Uint16Array(pixels);
    }

    add(values: Float32Array): void {
        const frame = this.frames;
        this.frames++;
        this.sumOfFrames += frame;
        this.sumOfFrameSquares += frame * frame;
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            const base = pixel * 4;
            if (!(values[base + 3] > LIT_ALPHA)) continue;
            // Rec. 709 luminance: flicker in green shows far more than in blue.
            const luminance = 0.2126 * values[base] + 0.7152 * values[base + 1] + 0.0722 * values[base + 2];
            this.sum[pixel] += luminance;
            this.sumOfSquares[pixel] += luminance * luminance;
            this.sumOfFrameTimesLuminance[pixel] += frame * luminance;
            this.litFrames[pixel]++;
        }
    }

    /**
     * Each pixel's mean luminance over the run, for pixels lit in every frame
     * of it; NaN for the rest. A pixel that loses its light in some frames
     * (a probe that came and went) would read as flicker that is not the
     * rays' noise, so it is left out and counted instead (`partlyLitShare`).
     */
    meanImage(): Float32Array {
        const image = new Float32Array(this.pixels);
        for (let pixel = 0; pixel < this.pixels; pixel++) image[pixel] = this.litFrames[pixel] === this.frames ? this.sum[pixel] / this.frames : Number.NaN;
        return image;
    }

    /** The share of pixels lit in some frames of the run but not all. */
    partlyLitShare(): number {
        let partly = 0;
        for (let pixel = 0; pixel < this.pixels; pixel++) if (this.litFrames[pixel] > 0 && this.litFrames[pixel] < this.frames) partly++;
        return partly / this.pixels;
    }

    /** A pixel's population standard deviation over the run (only for pixels lit in every frame). */
    standardDeviation(pixel: number): number {
        const mean = this.sum[pixel] / this.frames;
        return Math.sqrt(Math.max(0, this.sumOfSquares[pixel] / this.frames - mean * mean));
    }

    /**
     * A pixel's standard deviation around its least-squares straight line
     * L ≈ a + b·t over the run (only for pixels lit in every frame): the
     * spread left once a steady rise or fall is taken out.
     *
     * With n frames, Sxx = Σt² − (Σt)²/n, Sxy = Σt·L − Σt·ΣL/n and
     * Syy = ΣL² − (ΣL)²/n, the slope is Sxy / Sxx and the residuals' sum of
     * squares is Syy − Sxy² / Sxx; over n it is the residuals' variance,
     * population-style like `standardDeviation`.
     */
    detrendedStandardDeviation(pixel: number): number {
        const n = this.frames;
        const frameSpread = this.sumOfFrameSquares - (this.sumOfFrames * this.sumOfFrames) / n;
        const luminanceSpread = this.sumOfSquares[pixel] - (this.sum[pixel] * this.sum[pixel]) / n;
        if (!(frameSpread > 0)) return Math.sqrt(Math.max(0, luminanceSpread / n));
        const together = this.sumOfFrameTimesLuminance[pixel] - (this.sumOfFrames * this.sum[pixel]) / n;
        return Math.sqrt(Math.max(0, (luminanceSpread - (together * together) / frameSpread) / n));
    }
}

/** One flicker figure two ways (see `flicker`). */
interface FlickerFigures {
    perPixel: number;
    brightWeighted: number;
}

/**
 * How much the irradiance changes from frame to frame at a still camera, as
 * a standard deviation over the temporal mean, over pixels lit in every frame
 * and brighter than FLICKER_FLOOR of the image's average. Two spreads:
 *
 * - `raw`: the plain temporal standard deviation. It also counts the light
 *   still climbing slowly (the second bounce settles over hundreds of
 *   frames), which at these noise levels can be most of it.
 * - `detrended`: the spread around each pixel's least-squares straight line
 *   over the frames: the frame-to-frame noise with the slow climb taken out.
 *   This is the flicker the eye sees; the raw figure is kept to show how
 *   much of it was the climb.
 *
 * Each two ways:
 * - `perPixel`: the average of each pixel's std / mean. Every pixel counts
 *   the same, so dim corners weigh as much as bright walls.
 * - `brightWeighted`: the sum of the stds over the sum of the means, a ratio
 *   of sums, which bright pixels dominate (closer to what the eye sees on
 *   the lit parts of the picture).
 *
 * The half-float texture rounds each value to about 1 part in 2,000; a value
 * that wobbles picks up rounding noise of about a quarter of that, below the
 * flicker measured here.
 */
function flicker(temporal: TemporalLuminance, meanImage: Float32Array): { raw: FlickerFigures; detrended: FlickerFigures; pixelShare: number } {
    let imageSum = 0;
    let imagePixels = 0;
    for (const mean of meanImage) {
        if (Number.isNaN(mean)) continue;
        imageSum += mean;
        imagePixels++;
    }
    const floor = imagePixels > 0 ? FLICKER_FLOOR * (imageSum / imagePixels) : 0;
    let rawRelativeSum = 0;
    let rawStdSum = 0;
    let detrendedRelativeSum = 0;
    let detrendedStdSum = 0;
    let meanSum = 0;
    let counted = 0;
    for (let pixel = 0; pixel < meanImage.length; pixel++) {
        const mean = meanImage[pixel];
        if (Number.isNaN(mean) || !(mean > floor)) continue;
        const rawStd = temporal.standardDeviation(pixel);
        const detrendedStd = temporal.detrendedStandardDeviation(pixel);
        rawRelativeSum += rawStd / mean;
        rawStdSum += rawStd;
        detrendedRelativeSum += detrendedStd / mean;
        detrendedStdSum += detrendedStd;
        meanSum += mean;
        counted++;
    }
    const figures = (relativeSum: number, stdSum: number): FlickerFigures => ({
        perPixel: counted > 0 ? relativeSum / counted : 0,
        brightWeighted: meanSum > 0 ? stdSum / meanSum : 0,
    });
    return {
        raw: figures(rawRelativeSum, rawStdSum),
        detrended: figures(detrendedRelativeSum, detrendedStdSum),
        pixelShare: counted / meanImage.length,
    };
}

/**
 * One stride's mean image against the reference's, over pixels lit (in every
 * frame) in both:
 *
 * - `bias`: (mean − reference mean) / reference mean of the two images'
 *   averages. Fewer rays should not change what they estimate, so this
 *   should stay small.
 * - `meanAbsoluteDifference`: the average |pixel − reference pixel| over the
 *   reference's average: blur from fewer rays and noise the 64 frames did
 *   not average away, which a zero bias can hide.
 */
function againstReference(image: Float32Array, reference: Float32Array): { bias: number; meanAbsoluteDifference: number; pixelShare: number } {
    let sum = 0;
    let referenceSum = 0;
    let absoluteDifferenceSum = 0;
    let counted = 0;
    for (let pixel = 0; pixel < image.length; pixel++) {
        const value = image[pixel];
        const referenceValue = reference[pixel];
        if (Number.isNaN(value) || Number.isNaN(referenceValue)) continue;
        sum += value;
        referenceSum += referenceValue;
        absoluteDifferenceSum += Math.abs(value - referenceValue);
        counted++;
    }
    // Both averages are over the same pixels, so the ratios of sums are the ratios of means.
    return {
        bias: referenceSum > 0 ? (sum - referenceSum) / referenceSum : Number.NaN,
        meanAbsoluteDifference: referenceSum > 0 ? absoluteDifferenceSum / referenceSum : Number.NaN,
        pixelShare: counted / image.length,
    };
}

const failures: string[] = [];
const data: Record<string, unknown> = { scene: SCENE_ID, strides: STRIDES, arms: ARMS, resetHistory: RESET_HISTORY, width: WIDTH, height: HEIGHT };
let core: ViewerCore | null = null;
try {
    if (RESET_TEXT !== '0' && RESET_TEXT !== '1') throw new Error(`VITE_SPLIT_RC_BUDGET_RESET: '${RESET_TEXT}' is neither 0 nor 1`);
    for (const stride of STRIDES) if (!Number.isInteger(stride) || stride < 1) throw new Error(`VITE_SPLIT_RC_BUDGET_STRIDES: '${stride}' is not a whole number of pixels of 1 or more`);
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
    const device = core.device;
    const hasTimestamps = device.features.has('timestamp-query');
    data.timestampQuery = hasTimestamps;

    const manifest = loadAllManifests().find((candidate) => candidate.id === SCENE_ID);
    if (!manifest) throw new Error(`no manifest '${SCENE_ID}'`);
    // Every arm at every stride, in that order; the first run is the reference.
    const runs = ARMS.flatMap((arm) => STRIDES.map((rayStride) => ({ arm, rayStride })));
    // The first run's settings before the scene loads, so the technique the load makes is already the first one.
    core.configureSplitRc({ ...runs[0].arm.settings, rayStride: runs[0].rayStride });
    core.layout = { left: 'split-rc', right: null, giMode: 'on', split: 0.5 };
    await core.loadScene(manifest, () => {});
    core.setExposureEv(defaultExposureEv(manifest));
    const bookmark = manifest.cameras[0];
    core.camera.position.set(...bookmark.position);
    core.camera.fov = bookmark.fovYDeg;
    core.camera.lookAt(...bookmark.target);
    core.camera.updateProjectionMatrix();
    core.camera.updateMatrixWorld(true);

    let reference: { stride: number; arm: string; image: Float32Array } | null = null;
    const results: Record<string, unknown>[] = [];
    for (const { arm, rayStride } of runs) {
        const settings: SplitRcViewerSettings = { ...arm.settings, rayStride };
        const what = ARMS.length > 1 ? `'${arm.link}', stride ${rayStride}` : `stride ${rayStride}`;
        log(`${what}: starting`);
        const errorsBefore = core.gpuErrors.length;
        // Other settings dispose the running technique and make a new one, whose history starts empty.
        core.configureSplitRc(settings);
        await showReady(core, { left: 'split-rc', right: null, giMode: 'on' });
        // Asked for after `showReady`, so this is the technique made for this stride, not the one it replaced.
        const technique = core.getTechnique('split-rc');
        if (!(technique instanceof SplitRcViewerTechnique)) throw new Error('the split-rc technique is not Split RC');
        if (!sameSplitRcSettings(technique.currentSettings, settings)) throw new Error(`${what}: the technique on screen has other settings: ${JSON.stringify(technique.currentSettings)}`);
        const splitRc = technique.splitRc;
        if (technique.failed || !splitRc) {
            failures.push(`${what}: Split RC failed: ${technique.failed ?? 'no core technique'}`);
            results.push({ arm: arm.link, rayStride, failed: technique.failed });
            continue;
        }
        // The technique traces nothing while the platform still builds the scene's first mesh trees (rays
        // would miss those meshes and see the sky). Frames are drawn until it traces, so the curve below
        // starts at the solver's first frame, not at frames that drew no Split RC light.
        const treesWaitStarted = performance.now();
        while (splitRc.waitingForTrees) {
            if (performance.now() - treesWaitStarted > TREES_TIMEOUT_MS) {
                throw new Error(`${what}: Split RC still waited for the scene's mesh trees ${TREES_TIMEOUT_MS / 1000} s after it started`);
            }
            await drawFrames(core, 1);
        }
        // Frames the solver has traced so far: the one that found the trees built, and any `showReady` drew after them.
        const tracedBeforeCurve = splitRc.solver?.frame ?? 0;
        // With the reset the next frame is the solver's first again; without it the curve counts the frames
        // already traced, so frame n is the solver's frame n.
        if (RESET_HISTORY) splitRc.resetHistory();

        const bad: BadValues = { nonFinite: 0, negative: 0 };
        const irradianceTexture = (): GPUTexture => {
            const texture = splitRc.irradiance;
            if (!texture) throw new Error(`${what}: no irradiance texture`);
            return texture;
        };

        // 1. The settling curve.
        const settling: { frame: number; mean: number; litShare: number }[] = [];
        let firstFrameProbes: { solverFrame: number; probesAlive: number[] } | null = null;
        let drawn = RESET_HISTORY ? 0 : tracedBeforeCurve;
        for (const frame of SETTLING_FRAMES) {
            // Without the reset, a point the start already traced past is not on the curve.
            if (frame < drawn) continue;
            await drawFrames(core, frame - drawn);
            drawn = frame;
            settling.push(settlingPoint(frame, await readIrradiance(device, irradianceTexture(), bad)));
            if (settling.length === 1) {
                // Whether the first frame already has its probes, or only gets them a frame later.
                const firstStats = await splitRc.readStats();
                firstFrameProbes = { solverFrame: firstStats.frame, probesAlive: firstStats.cascades.map((cascade) => cascade.probes) };
            }
        }
        const settledMean = settling[settling.length - 1].mean;
        const framesTo90 = settledMean > 0 ? (settling.find((point) => Math.abs(point.mean - settledMean) <= SETTLED_TOLERANCE * settledMean)?.frame ?? null) : null;
        const firstFrameOverSettled = settledMean > 0 ? settling[0].mean / settledMean : null;

        // 2 and 3. The flicker frames, each read back, and the pass times of the same frames.
        const firstTexture = irradianceTexture();
        const temporal = new TemporalLuminance(firstTexture.width * firstTexture.height);
        const passSamples = new Map<string, number[]>();
        // The platform's other timed passes: with "Bounce from" the radiance cache, the cache's own (pmndrs/gi#151).
        const otherPassSamples = new Map<string, number[]>();
        const addSample = (samples: Map<string, number[]>, name: string, ms: number): void => {
            const list = samples.get(name) ?? [];
            list.push(ms);
            samples.set(name, list);
        };
        let framesTimed = 0;
        for (let frame = 0; frame < FLICKER_FRAMES; frame++) {
            await drawFrames(core, 1);
            // Timings arrive a few frames late, so a frame may repeat the one before; the median does not mind.
            const snapshot = technique.statsSnapshot();
            if (snapshot && snapshot.passes.size > 0) {
                framesTimed++;
                for (const [name, ms] of snapshot.passes) addSample(passSamples, name, ms);
                for (const pass of technique.giPlatform?.stats.passes ?? []) {
                    if (pass.gpuMs !== undefined && pass.gpuMs >= 0 && !pass.name.startsWith(SPLIT_RC_PASS_PREFIX)) addSample(otherPassSamples, pass.name, pass.gpuMs);
                }
            }
            const texture = irradianceTexture();
            if (texture.width * texture.height !== temporal.pixels) throw new Error(`${what}: the irradiance changed size during the flicker frames`);
            temporal.add(await readIrradiance(device, texture, bad));
        }
        const meanImage = temporal.meanImage();
        const flickerResult = flicker(temporal, meanImage);
        const passes: Record<string, number> = {};
        let totalMs = 0;
        for (const [name, list] of passSamples) {
            passes[name] = round(median(list));
            totalMs += median(list);
        }
        const otherPasses: Record<string, number> = {};
        let otherTotalMs = 0;
        for (const [name, list] of otherPassSamples) {
            otherPasses[name] = round(median(list));
            otherTotalMs += median(list);
        }

        // 4. Probes and counters after the run.
        const stats = await splitRc.readStats();
        const counters = { ...splitRc.counters };

        let comparison: ReturnType<typeof againstReference> | null = null;
        if (!reference) reference = { stride: rayStride, arm: arm.link, image: meanImage };
        else if (reference.image.length === meanImage.length) comparison = againstReference(meanImage, reference.image);
        else failures.push(`${what}: the irradiance is not the reference's size, so it cannot be compared`);

        const newErrors = core.gpuErrors.slice(errorsBefore);
        if (newErrors.length > 0) failures.push(`${what}: device errors: ${newErrors.slice(0, 3).join(' | ')}`);
        if (technique.failed) failures.push(`${what}: Split RC failed: ${technique.failed}`);
        if (bad.nonFinite > 0 || bad.negative > 0) failures.push(`${what}: the irradiance had ${bad.nonFinite} values not finite and ${bad.negative} negative over its readbacks`);
        if (hasTimestamps && framesTimed === 0) failures.push(`${what}: the stats snapshot had no pass times in ${FLICKER_FRAMES} frames`);

        // The solver's memory by part, in MiB (the rays' part follows the screen).
        const memory = splitRc.solver ? Object.fromEntries(Object.entries(splitRc.solver.memory).map(([part, bytes]) => [part, round(bytes / 2 ** 20)])) : null;
        const result = {
            arm: arm.link,
            rayStride,
            settling: settling.map((point) => ({ frame: point.frame, mean: significant(point.mean), litShare: round(point.litShare, 4) })),
            firstFrameProbes,
            tracedBeforeCurve,
            framesTo90,
            firstFrameOverSettled: firstFrameOverSettled === null ? null : round(firstFrameOverSettled),
            // Raw includes the light still climbing; detrended is the frame-to-frame noise alone (`flicker`).
            flicker: {
                rawPerPixel: round(flickerResult.raw.perPixel, 5),
                rawBrightWeighted: round(flickerResult.raw.brightWeighted, 5),
                detrendedPerPixel: round(flickerResult.detrended.perPixel, 5),
                detrendedBrightWeighted: round(flickerResult.detrended.brightWeighted, 5),
                pixelShare: round(flickerResult.pixelShare, 4),
                partlyLitShare: round(temporal.partlyLitShare(), 4),
            },
            againstReference: comparison
                ? {
                      referenceStride: reference.stride,
                      referenceArm: reference.arm,
                      bias: round(comparison.bias, 4),
                      meanAbsoluteDifference: round(comparison.meanAbsoluteDifference, 4),
                      pixelShare: round(comparison.pixelShare, 4),
                  }
                : null,
            gpuMs: { total: round(totalMs), passes, framesTimed },
            // The same frames' other timed passes on Split RC's platform (the stacked radiance cache's, with its bounce from it), by name.
            otherGpuMs: { total: round(otherTotalMs), passes: otherPasses },
            rays: counters['rays a frame at most'] ?? null,
            probesAlive: stats.cascades.map((cascade) => cascade.probes),
            probesUnassigned: stats.cascades.map((cascade) => cascade.unassigned),
            // Octaves the levels of detail were coarser, with the link's splitadaptive=1; 0 without.
            levelBias: round(stats.levelBias),
            probeCapacity: stats.cascades.map((cascade) => cascade.capacity),
            memoryMegabytes: memory,
            solverFrame: stats.frame,
            counters,
            deviceErrors: newErrors.length,
            badValues: bad,
        };
        results.push(result);
        const bias = comparison ? `bias ${(comparison.bias * 100).toFixed(1)}%, mean |diff| ${(comparison.meanAbsoluteDifference * 100).toFixed(1)}%` : 'reference';
        log(
            `${what}: ${result.gpuMs.total} ms GPU, ${result.rays ?? '?'} rays; flicker detrended ${result.flicker.detrendedPerPixel} per pixel, ${result.flicker.detrendedBrightWeighted} bright-weighted (raw ${result.flicker.rawPerPixel}, ${result.flicker.rawBrightWeighted}); ${bias}; within 10% by frame ${framesTo90 ?? 'never'}, frame 1 at ${result.firstFrameOverSettled ?? '?'} of settled`,
        );
    }
    data.results = results;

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
