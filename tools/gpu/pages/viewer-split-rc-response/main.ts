/**
 * SRC.5, "moving and added geometry": how long old light stays in Split RC
 * after something in the scene jumps, in the viewer's own code (`ViewerCore`
 * and its `split-rc` technique). By default Split RC does not hear about
 * scene changes: the light it saw before the step fades from its history by
 * the solver's decay a frame (0.97 by default, the link's `splitdecay`;
 * directions holding two rays or fewer do not fade at all, `heldRays`, the
 * link's `splitheld`), and its second bounce reads last frame's light. With
 * the link's `splitchanges=1` (SRC.5g) it shortens the history of the
 * directions that look towards a changed box to `changeKeptRays` rays
 * (`splitkept`, 1 by default). Each case records the history its solver was
 * made with (`decay`, `heldRays`, and `changeKeptRays`, null for none).
 *
 * Each case (`VITE_SPLIT_RC_RESPONSE_CASES`, a comma list of
 * `scene:motion:jump`; jump n is the motion's keyframe n to keyframe n + 1,
 * as the response meter's) runs on a freshly loaded scene, 1280 × 720, the
 * camera still, GI on, Split RC alone, with the settings of
 * `VITE_SPLIT_RC_RESPONSE_LINK` (a viewer link, `splitstride=4&...`; empty
 * is the viewer's defaults). The view is the one the viewer's scenario for
 * that step motion uses (`scenarios.ts`, `stepMotion`), else the scene's
 * first bookmark; the data says which.
 *
 * 1. **Before:** the motion's target at the jump's first keyframe, then
 *    SETTLE_FRAMES frames (counted once Split RC traces: it waits for the
 *    platform's first mesh trees); `before` is the mean of the last
 *    AVERAGED_FRAMES.
 * 2. **Record:** the target jumps to the next keyframe before the frame's GI
 *    update (frame 1 is the jump's own frame, as the meter's), then
 *    RECORD_FRAMES frames, each read back.
 * 3. **After:** AFTER_FRAMES more frames; `settled` is the mean of the last
 *    AVERAGED_FRAMES.
 *
 * The value read each frame is the mean irradiance, (R + G + B) / 3, over the
 * pixels Split RC has light for (alpha above LIT_ALPHA) of its irradiance
 * texture: the light the composite multiplies by the albedo, without the
 * albedo, so dark and bright materials weigh alike. It is taken twice:
 *
 * - over the whole picture;
 * - over the **changed region**, picked after the run: the REGION_SHARE of
 *   pixels (of those lit in every averaged frame) whose mean over the last
 *   frames of phase 3 differs most from their mean over the last frames of
 *   phase 1. A lamp leaving a room changes the whole view, but a door or a
 *   cabinet changes a patch, which the whole picture's mean dilutes.
 *
 * Only the averaged frames of phases 1 and 3 are read back, so readbacks
 * stay affordable; every record frame is, and kept per pixel (as half floats:
 * 553 MB for 300 frames, see `RecordedFrames`) until the region is known.
 *
 * Reported per case: before, settled, the step's size as a share of the
 * larger (`stepShare`; under TOO_SMALL_STEP it is flagged too small to time:
 * the frame-to-frame noise is then a large part of it), "the share of the
 * step still to go", (value − settled) / (before − settled), at
 * REPORTED_FRAMES beside the pure-decay prediction decay^frame, the response
 * meter's marks (`stepMarks`: the first frame within 5% of settled, and the
 * frame from which it stays there), the full curves, the median GPU time of
 * Split RC's passes over the record frames (`statsSnapshot().passes`), and
 * whether the jump's own frame raised a device error.
 *
 * Recorded, not judged: how fast Split RC must follow a change is a
 * decision for DECISIONS.md once these numbers exist, not a threshold this
 * page can hold. The page fails only when the run itself is broken: a device
 * error, an error logged, the technique failing or being replaced, or
 * irradiance that is not finite or negative.
 *
 * **A camera turn** (pmndrs/gi#153, a newly shown area): a case
 * `scene:turn:degrees` turns the camera at the jump instead of moving
 * anything, by that many degrees about the vertical through its place, from
 * the scene's first bookmark. Every pixel then shows surfaces the probes did
 * not cover a frame before (at 180°), and the question is how long their
 * light takes to arrive. `before` is then another view's light and means
 * nothing; the case reports instead the picture's light over settled at
 * REPORTED_FRAMES (`shareOfSettled`), and the first frame from which it stays
 * within 10% of settled (`framesToNinetyPercent`). The changed region is not
 * picked for a turn (every pixel changed).
 *
 * For every case, `framesToNinetyPercent` of a step is the first frame from
 * which the share still to go stays within 10% (of the whole picture's step).
 *
 * DDGI is not offered as a comparison row (`VITE_SPLIT_RC_RESPONSE_TECHNIQUES`
 * takes `split-rc`; `ddgi` is recorded as left out): what DDGI offers to read
 * is `DdgiTechnique.readRegionMean`, one mean of its GI-only picture (albedo
 * times light, every pixel), not irradiance with a lit mask, and no
 * per-pixel image, so neither the same value nor the changed region could be
 * read without new code in DDGI. Its own meter (the viewer-lighting page's
 * meter section) measures DDGI's steps.
 */

import { drainDevice, reportGpuTest, summarizeAdapterInfo } from '../../client.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { floatToHalfBits, halfBitsToFloat } from '../../../../packages/cache/src/capsaicin-math.ts';
import { ViewerCore, type ViewLayout } from '../../../../apps/viewer/src/core/viewer-core.ts';
import { MotionPlayer } from '../../../../apps/viewer/src/lighting/motion-player.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { SCENARIOS } from '../../../../apps/viewer/src/scene/scenarios.ts';
import { stepMarks, type ResponseSample, type StepMarks } from '../../../../apps/viewer/src/stats/response-curve.ts';
import { readSplitRcSettings } from '../../../../apps/viewer/src/techniques/split-rc-settings.ts';
import { SplitRcViewerTechnique } from '../../../../apps/viewer/src/techniques/split-rc-technique.ts';
import { defaultExposureEv, motionState, type CameraBookmark, type SceneManifest } from '../../../../scenes/src/manifest.ts';

const WIDTH = 1280;
const HEIGHT = 720;
const env = import.meta.env as Record<string, unknown>;
const textFromEnv = (name: string): string | null => (typeof env[name] === 'string' && (env[name] as string).trim() !== '' ? (env[name] as string).trim() : null);
const DEFAULT_CASES = 'two-room:light-step:0,two-room:light-step:1,closed-door:door-step:0,closed-door:door-step:1';
const CASES_TEXT = textFromEnv('VITE_SPLIT_RC_RESPONSE_CASES') ?? DEFAULT_CASES;
const SETTINGS = readSplitRcSettings(new URLSearchParams(textFromEnv('VITE_SPLIT_RC_RESPONSE_LINK') ?? ''));
const TECHNIQUES = (textFromEnv('VITE_SPLIT_RC_RESPONSE_TECHNIQUES') ?? 'split-rc').split(',').map((text) => text.trim());

/** Frames drawn at the jump's first keyframe before the step, once Split RC traces. */
const SETTLE_FRAMES = 600;
/** Frames after the step, each read back: the curves. */
const RECORD_FRAMES = 300;
/** Frames after the record, for the settled picture. */
const AFTER_FRAMES = 600;
/** `before` and `settled` are means over the last this many frames of their phase, to average out Split RC's frame-to-frame noise. */
const AVERAGED_FRAMES = 30;
/** Frames after the step at which the share still to go is reported (frame 1 is the jump's own). */
const REPORTED_FRAMES = [1, 2, 4, 8, 10, 16, 30, 32, 64, 100, 150, 200, 300];
/** "Most of the way": a curve within this share of its step (of settled, for a turn) counts as arrived, for `framesToNinetyPercent`. */
const NINETY_PERCENT_TOLERANCE = 0.1;
/** The motion name of a camera turn case, `scene:turn:degrees`. */
const TURN = 'turn';
/** The changed region: this share of the pixels lit in every averaged frame, those whose light changed most. */
const REGION_SHARE = 0.1;
/** A step smaller than this share of the larger of before and settled is flagged too small to time. */
const TOO_SMALL_STEP = 0.02;
/** The irradiance's alpha is 1 where the solver has light for the pixel, 0 where it has none. */
const LIT_ALPHA = 0.5;
/** Bytes per texel of the irradiance texture (rgba16float). */
const IRRADIANCE_TEXEL_BYTES = 8;
/** Half-float NaN: a pixel without light in a recorded frame. */
const UNLIT_HALF = 0x7e00;
/** How long the technique gets to start. */
const START_TIMEOUT_MS = 600000;
/** How long the technique gets, once started, to find the platform's mesh trees built and trace its first frame. */
const TREES_TIMEOUT_MS = 120000;

const startTime = performance.now();
const logLines: string[] = [];
const log = (message: string): void => {
    logLines.push(message);
    console.log(message);
};
const consoleErrors: string[] = [];
const originalError = console.error.bind(console);
console.error = (...args: unknown[]) => {
    consoleErrors.push(args.map(String).join(' '));
    originalError(...args);
};
window.addEventListener('error', (event) => consoleErrors.push(`page error: ${event.message}`));
window.addEventListener('unhandledrejection', (event) => consoleErrors.push(`unhandled rejection: ${String(event.reason)}`));

/** Four significant digits: the means span orders of magnitude between scenes. */
const significant = (value: number, digits = 4): number | null => (Number.isFinite(value) ? Number(value.toPrecision(digits)) : null);
const round = (value: number, digits = 3): number | null => (Number.isFinite(value) ? Number(value.toFixed(digits)) : null);
const mean = (values: readonly number[]): number => (values.length > 0 ? values.reduce((sum, value) => sum + value, 0) / values.length : Number.NaN);

function median(values: readonly number[]): number {
    if (values.length === 0) return Number.NaN;
    const sorted = [...values].sort((a, b) => a - b);
    const middle = sorted.length >> 1;
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

interface ResponseCase {
    readonly text: string;
    readonly scene: string;
    /** A motion of the scene, or `turn` for a camera turn. */
    readonly motion: string;
    /** From keyframe `jump` to keyframe `jump + 1`; for a turn, the degrees it turns. */
    readonly jump: number;
}

/** The first frame (1-based) from which every value of `shares` is within NINETY_PERCENT_TOLERANCE of 0, or null if the last is not. */
function framesToNinetyPercent(shares: readonly number[]): number | null {
    let last = -1;
    for (let index = 0; index < shares.length; index++) if (!(Math.abs(shares[index]) <= NINETY_PERCENT_TOLERANCE)) last = index;
    return last + 1 < shares.length ? last + 2 : null;
}

/** A turn's curve: the picture's light over settled at the reported frames, and the frame from which it stays within 10% of settled. */
function describeTurn(curve: readonly number[], settled: number): { shareOfSettled: Record<number, number | null>; framesToNinetyPercent: number | null; curve: Array<number | null> } {
    const shareOfSettled: Record<number, number | null> = {};
    for (const frame of REPORTED_FRAMES) if (frame <= curve.length) shareOfSettled[frame] = round(curve[frame - 1] / settled, 4);
    return { shareOfSettled, framesToNinetyPercent: framesToNinetyPercent(curve.map((value) => value / settled - 1)), curve: curve.map((value) => significant(value)) };
}

/** The camera turned by `degrees` about the vertical through its place. */
function turnCamera(core: ViewerCore, bookmark: CameraBookmark, degrees: number): void {
    const [x, y, z] = bookmark.position;
    const forward = [bookmark.target[0] - x, bookmark.target[1] - y, bookmark.target[2] - z];
    const angle = (degrees * Math.PI) / 180;
    // Turned about +y: x' = x cos + z sin, z' = -x sin + z cos.
    const turned = [forward[0] * Math.cos(angle) + forward[2] * Math.sin(angle), forward[1], -forward[0] * Math.sin(angle) + forward[2] * Math.cos(angle)];
    core.camera.lookAt(x + turned[0], y + turned[1], z + turned[2]);
    core.camera.updateMatrixWorld(true);
}

function parseCases(text: string): ResponseCase[] {
    return text.split(',').map((entry) => {
        const parts = entry.trim().split(':');
        const jump = Number(parts[2]);
        if (parts.length !== 3 || !Number.isInteger(jump) || jump < 0) throw new Error(`VITE_SPLIT_RC_RESPONSE_CASES: '${entry}' is not scene:motion:jump with a whole jump of 0 or more`);
        return { text: entry.trim(), scene: parts[0], motion: parts[1], jump };
    });
}

/** The view the viewer shows this step from: its scenario's camera when a scenario measures this motion in this scene, else the first bookmark. */
function viewFor(manifest: SceneManifest, motionId: string): { bookmark: CameraBookmark; chosenBy: string } {
    const scenario = SCENARIOS.find((candidate) => candidate.scene === manifest.id && candidate.stepMotion === motionId);
    if (scenario) {
        const bookmark = manifest.cameras.find((camera) => camera.name === scenario.camera);
        if (!bookmark) throw new Error(`${manifest.id}: scenario '${scenario.id}' names camera '${scenario.camera}', which the manifest does not have`);
        return { bookmark, chosenBy: `scenario '${scenario.id}'` };
    }
    return { bookmark: manifest.cameras[0], chosenBy: 'first bookmark (no scenario measures this step)' };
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

/** Irradiance values that should never be there, over every readback of one case. */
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

/** One frame's value: the mean of (R + G + B) / 3 over lit pixels, and the share of pixels lit. */
function pictureValue(values: Float32Array): { mean: number; litShare: number } {
    let sum = 0;
    let lit = 0;
    const pixels = values.length / 4;
    for (let pixel = 0; pixel < pixels; pixel++) {
        const base = pixel * 4;
        if (!(values[base + 3] > LIT_ALPHA)) continue;
        lit++;
        sum += (values[base] + values[base + 1] + values[base + 2]) / 3;
    }
    return { mean: lit > 0 ? sum / lit : Number.NaN, litShare: lit / pixels };
}

/**
 * The averaged frames of one phase: each frame's whole-picture value, and per
 * pixel the sum of its light and the frames it was lit in (doubles: 30
 * frames add up without rounding). No frame is kept.
 */
class PictureWindow {
    readonly sum: Float64Array;
    readonly litFrames: Uint16Array;
    readonly wholeMeans: number[] = [];
    readonly litShares: number[] = [];

    constructor(readonly pixels: number) {
        this.sum = new Float64Array(pixels);
        this.litFrames = new Uint16Array(pixels);
    }

    get frames(): number {
        return this.wholeMeans.length;
    }

    add(values: Float32Array): void {
        if (values.length !== this.pixels * 4) throw new Error('the irradiance changed size between frames');
        const value = pictureValue(values);
        this.wholeMeans.push(value.mean);
        this.litShares.push(value.litShare);
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            const base = pixel * 4;
            if (!(values[base + 3] > LIT_ALPHA)) continue;
            this.sum[pixel] += (values[base] + values[base + 1] + values[base + 2]) / 3;
            this.litFrames[pixel]++;
        }
    }

    /** A pixel's mean over the window if it was lit in every frame of it; NaN otherwise (a pixel that came and went has no clean mean). */
    pixelMean(pixel: number): number {
        return this.litFrames[pixel] === this.frames ? this.sum[pixel] / this.frames : Number.NaN;
    }
}

/**
 * Every record frame's per-pixel value, kept until the changed region is
 * known (it is picked from phase 3, which comes after). Kept as half floats,
 * 2 bytes a pixel a frame (553 MB for 300 frames at 1280 × 720; four-byte
 * floats would be twice that): the value is a mean of three half floats,
 * so storing it as a half again rounds it by at most 1 part in 2,000, far
 * below anything a region's mean over thousands of pixels can show. A pixel
 * without light in a frame is stored as NaN and left out of that frame's
 * mean.
 */
class RecordedFrames {
    private readonly halfValues: Uint16Array;

    constructor(
        readonly pixels: number,
        readonly frames: number,
    ) {
        this.halfValues = new Uint16Array(pixels * frames);
    }

    store(frameIndex: number, values: Float32Array): void {
        if (values.length !== this.pixels * 4) throw new Error('the irradiance changed size between frames');
        const offset = frameIndex * this.pixels;
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            const base = pixel * 4;
            this.halfValues[offset + pixel] = values[base + 3] > LIT_ALPHA ? floatToHalfBits((values[base] + values[base + 1] + values[base + 2]) / 3) : UNLIT_HALF;
        }
    }

    /** The mean over the region's pixels lit in that frame; NaN when none was. */
    regionMean(frameIndex: number, region: Uint32Array): number {
        const offset = frameIndex * this.pixels;
        let sum = 0;
        let lit = 0;
        for (const pixel of region) {
            const value = halfBitsToFloat(this.halfValues[offset + pixel]);
            if (Number.isNaN(value)) continue;
            sum += value;
            lit++;
        }
        return lit > 0 ? sum / lit : Number.NaN;
    }
}

/**
 * The changed region: of the pixels lit in every averaged frame of both
 * phases, the REGION_SHARE whose mean changed most between them, with its
 * mean before and settled (the means of its pixels' means, which equal the
 * means of the region's per-frame means since every pixel was lit in every
 * frame).
 */
function changedRegion(before: PictureWindow, settled: PictureWindow): { pixels: Uint32Array; eligible: number; before: number; settled: number; smallestChange: number } {
    const candidates: number[] = [];
    const changes: number[] = [];
    for (let pixel = 0; pixel < before.pixels; pixel++) {
        const beforeMean = before.pixelMean(pixel);
        const settledMean = settled.pixelMean(pixel);
        if (Number.isNaN(beforeMean) || Number.isNaN(settledMean)) continue;
        candidates.push(pixel);
        changes.push(Math.abs(settledMean - beforeMean));
    }
    if (candidates.length === 0) return { pixels: new Uint32Array(0), eligible: 0, before: Number.NaN, settled: Number.NaN, smallestChange: Number.NaN };
    const count = Math.max(1, Math.round(REGION_SHARE * candidates.length));
    const order = Uint32Array.from(candidates.keys()).sort((a, b) => changes[b] - changes[a]);
    const pixels = new Uint32Array(count);
    let beforeSum = 0;
    let settledSum = 0;
    for (let index = 0; index < count; index++) {
        const pixel = candidates[order[index]];
        pixels[index] = pixel;
        beforeSum += before.pixelMean(pixel);
        settledSum += settled.pixelMean(pixel);
    }
    return { pixels, eligible: candidates.length, before: beforeSum / count, settled: settledSum / count, smallestChange: changes[order[count - 1]] };
}

/** One curve's summary: before, settled, the step, the share still to go at the reported frames, and the meter's marks. */
interface CurveSummary {
    before: number | null;
    settled: number | null;
    stepShare: number | null;
    tooSmallToTime: boolean;
    /** (value − settled) / (before − settled) at each of REPORTED_FRAMES: 1 is none of the step done, 0 all of it. */
    stillToGo: Record<number, number | null>;
    /** The first frame from which the share still to go stays within 10%. */
    framesToNinetyPercent: number | null;
    marks: StepMarks;
    enteredFrame: number | null;
    settledFrame: number | null;
    curve: Array<number | null>;
}

function describeCurve(curve: readonly number[], frameMs: readonly number[], before: number, settled: number): CurveSummary {
    const samples: ResponseSample[] = curve.map((value, index) => ({ frame: index + 1, timeMs: frameMs[index], mean: value, probesUpdated: 0 }));
    const marks = stepMarks(before, settled, samples);
    const stillToGo: Record<number, number | null> = {};
    for (const frame of REPORTED_FRAMES) if (frame <= curve.length) stillToGo[frame] = round((curve[frame - 1] - settled) / (before - settled), 4);
    return {
        before: significant(before),
        settled: significant(settled),
        stepShare: round(marks.stepShare, 4),
        tooSmallToTime: !(marks.stepShare >= TOO_SMALL_STEP),
        stillToGo,
        framesToNinetyPercent: framesToNinetyPercent(curve.map((value) => (value - settled) / (before - settled))),
        marks,
        enteredFrame: marks.enteredFrame,
        settledFrame: marks.settledFrame,
        curve: curve.map((value) => significant(value)),
    };
}

/** Plain words for a curve, for the log line. */
function curveWords(label: string, summary: CurveSummary): string {
    const shares = [1, 8, 32, 100, 300].map((frame) => `f${frame} ${summary.stillToGo[frame] ?? '?'}`).join(' ');
    const small = summary.tooSmallToTime ? ' TOO SMALL TO TIME' : '';
    return `${label} ${summary.before ?? '?'} -> ${summary.settled ?? '?'} (step ${(summary.marks.stepShare * 100).toFixed(1)}%${small}), to go ${shares}; within 5% from ${summary.enteredFrame ?? 'never'}, for good from ${summary.settledFrame ?? 'never'}`;
}

const failures: string[] = [];
const data: Record<string, unknown> = {
    cases: CASES_TEXT,
    settings: SETTINGS,
    width: WIDTH,
    height: HEIGHT,
    frames: { settle: SETTLE_FRAMES, record: RECORD_FRAMES, after: AFTER_FRAMES, averaged: AVERAGED_FRAMES },
    regionShare: REGION_SHARE,
};
let core: ViewerCore | null = null;
try {
    const leftOut: Array<{ technique: string; why: string }> = [];
    for (const technique of TECHNIQUES) {
        if (technique === 'split-rc') continue;
        if (technique === 'ddgi') {
            leftOut.push({ technique, why: 'DDGI offers only readRegionMean, one mean of its GI-only picture (albedo times light), not irradiance per pixel with a lit mask: neither the same value nor the changed region can be read (the file comment).' });
            continue;
        }
        throw new Error(`VITE_SPLIT_RC_RESPONSE_TECHNIQUES: '${technique}' is not split-rc or ddgi`);
    }
    data.leftOut = leftOut;
    for (const entry of leftOut) log(`${entry.technique} left out: ${entry.why}`);
    const measureSplitRc = TECHNIQUES.includes('split-rc');
    const cases = parseCases(CASES_TEXT);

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
    data.timestampQuery = device.features.has('timestamp-query');
    // Before any scene loads, so the technique each load makes already has these settings.
    core.configureSplitRc(SETTINGS);

    const manifests = loadAllManifests();
    const results: Record<string, unknown>[] = [];
    let recorded: RecordedFrames | null = null;
    for (const responseCase of measureSplitRc ? cases : []) {
        const manifest = manifests.find((candidate) => candidate.id === responseCase.scene);
        if (!manifest) throw new Error(`no manifest '${responseCase.scene}'`);
        const errorsBefore = core.gpuErrors.length;
        const consoleErrorsBefore = consoleErrors.length;
        // A fresh scene, and with it a fresh Split RC whose history starts empty, for every case.
        core.layout = { left: 'split-rc', right: null, giMode: 'on', split: 0.5 };
        await core.loadScene(manifest, () => {});
        core.setExposureEv(defaultExposureEv(manifest));
        const isTurn = responseCase.motion === TURN;
        const view = isTurn ? { bookmark: manifest.cameras[0], chosenBy: 'first bookmark (a camera turn)' } : viewFor(manifest, responseCase.motion);
        core.camera.position.set(...view.bookmark.position);
        core.camera.fov = view.bookmark.fovYDeg;
        core.camera.lookAt(...view.bookmark.target);
        core.camera.updateProjectionMatrix();
        core.camera.updateMatrixWorld(true);

        const player = new MotionPlayer(core.loaded!);
        // A turn moves nothing in the scene: no motion is played.
        const motion = isTurn ? null : player.motions.find((candidate) => candidate.id === responseCase.motion);
        if (motion === undefined) throw new Error(`${responseCase.text}: ${manifest.id} has no motion '${responseCase.motion}' this viewer can play`);
        if (motion && responseCase.jump > motion.keyframes.length - 2) throw new Error(`${responseCase.text}: '${motion.id}' has ${motion.keyframes.length} keyframes, so jumps 0 to ${motion.keyframes.length - 2}`);
        const fromSeconds = motion ? motion.keyframes[responseCase.jump].t : 0;
        const toSeconds = motion ? motion.keyframes[responseCase.jump + 1].t : 0;
        // The drivers bring world matrices up to date at once (motion-drivers.ts), and the adapter checks the
        // scene's first 64 lights every frame and hears moved meshes and added props through three's hooks and
        // events, so Split RC's platform gets each pose in the next frame's update without a `markChanged`.
        const savedTarget = motion ? player.save(motion) : null;
        if (motion) player.pose(motion, fromSeconds);
        const restore = (): void => {
            if (motion && savedTarget !== null) player.restore(motion, savedTarget);
            player.dispose();
        };

        await showReady(core, { left: 'split-rc', right: null, giMode: 'on' });
        const technique = core.getTechnique('split-rc');
        if (!(technique instanceof SplitRcViewerTechnique)) throw new Error('the split-rc technique is not Split RC');
        const splitRc = technique.splitRc;
        if (technique.failed || !splitRc) {
            failures.push(`${responseCase.text}: Split RC failed: ${technique.failed ?? 'no core technique'}`);
            results.push({ case: responseCase.text, failed: technique.failed });
            restore();
            continue;
        }
        // Nothing is traced while the platform builds the scene's first mesh trees; the settle frames count from the first traced one.
        const treesWaitStarted = performance.now();
        while (splitRc.waitingForTrees) {
            if (performance.now() - treesWaitStarted > TREES_TIMEOUT_MS) throw new Error(`${responseCase.text}: Split RC still waited for the scene's mesh trees ${TREES_TIMEOUT_MS / 1000} s after it started`);
            await drawFrames(core, 1);
        }

        const bad: BadValues = { nonFinite: 0, negative: 0 };
        const irradianceTexture = (): GPUTexture => {
            const texture = splitRc.irradiance;
            if (!texture) throw new Error(`${responseCase.text}: no irradiance texture`);
            return texture;
        };
        const pixels = irradianceTexture().width * irradianceTexture().height;
        if (!recorded || recorded.pixels !== pixels) recorded = new RecordedFrames(pixels, RECORD_FRAMES);

        // 1. Before.
        await drawFrames(core, SETTLE_FRAMES - AVERAGED_FRAMES);
        const beforeWindow = new PictureWindow(pixels);
        for (let frame = 0; frame < AVERAGED_FRAMES; frame++) {
            await drawFrames(core, 1);
            beforeWindow.add(await readIrradiance(device, irradianceTexture(), bad));
        }
        const solverFrameAtJump = splitRc.solver?.frame ?? null;

        // 2. The jump, then the record frames.
        const errorsBeforeJump = core.gpuErrors.length;
        const wholeCurve: number[] = [];
        const litShareCurve: number[] = [];
        const frameMs: number[] = [];
        const totalsMs: number[] = [];
        const passSamples = new Map<string, number[]>();
        const jumpedAt = performance.now();
        if (motion) player.pose(motion, toSeconds);
        else turnCamera(core, view.bookmark, responseCase.jump);
        let jumpFrameDeviceErrors: string[] = [];
        for (let frame = 0; frame < RECORD_FRAMES; frame++) {
            frameMs.push((await core.renderThroughLoop()) - jumpedAt);
            if (frame === 0) {
                // Whether the jump's own frame raised anything: wait for the queue and a turn for late error events.
                await drainDevice(device);
                jumpFrameDeviceErrors = core.gpuErrors.slice(errorsBeforeJump);
            } else {
                await device.queue.onSubmittedWorkDone();
            }
            // Timings arrive a few frames late, so a frame may repeat the one before; the median does not mind.
            const snapshot = technique.statsSnapshot();
            if (snapshot && snapshot.passes.size > 0) {
                let total = 0;
                for (const [name, ms] of snapshot.passes) {
                    total += ms;
                    const list = passSamples.get(name) ?? [];
                    list.push(ms);
                    passSamples.set(name, list);
                }
                totalsMs.push(total);
            }
            const values = await readIrradiance(device, irradianceTexture(), bad);
            const value = pictureValue(values);
            wholeCurve.push(value.mean);
            litShareCurve.push(value.litShare);
            recorded.store(frame, values);
        }

        // 3. After.
        await drawFrames(core, AFTER_FRAMES - AVERAGED_FRAMES);
        const settledWindow = new PictureWindow(pixels);
        for (let frame = 0; frame < AVERAGED_FRAMES; frame++) {
            await drawFrames(core, 1);
            settledWindow.add(await readIrradiance(device, irradianceTexture(), bad));
        }

        // Not for a turn: its pixels show other surfaces than before, so none has a step of its own.
        const region = isTurn ? { pixels: new Uint32Array(0), eligible: 0, before: Number.NaN, settled: Number.NaN, smallestChange: Number.NaN } : changedRegion(beforeWindow, settledWindow);
        const regionCurve: number[] = [];
        for (let frame = 0; frame < RECORD_FRAMES; frame++) regionCurve.push(region.pixels.length > 0 ? recorded.regionMean(frame, region.pixels) : Number.NaN);

        const wholeBefore = mean(beforeWindow.wholeMeans);
        const wholeSettled = mean(settledWindow.wholeMeans);
        const whole = describeCurve(wholeCurve, frameMs, wholeBefore, wholeSettled);
        const changed = describeCurve(regionCurve, frameMs, region.before, region.settled);
        const decay = splitRc.solver?.history.decay ?? Number.NaN;
        const decayPrediction: Record<number, number | null> = {};
        for (const frame of REPORTED_FRAMES) decayPrediction[frame] = round(decay ** frame, 4);
        // The before frames' spread against the step: how much of the share still to go is noise.
        const beforeSpread = Math.sqrt(mean(beforeWindow.wholeMeans.map((value) => (value - wholeBefore) ** 2)));
        const passes: Record<string, number | null> = {};
        for (const [name, list] of passSamples) passes[name] = round(median(list));
        // The slowest frame of each pass: the step's or the turn's own frame shows here (a turn seeds every new probe in one frame).
        const slowest: Record<string, number | null> = {};
        for (const [name, list] of passSamples) slowest[name] = round(Math.max(...list));

        // The target back as the scene had it (a model's nodes may outlive the scene in a loader's cache), and any prop let go.
        restore();
        const sameTechnique = core.getTechnique('split-rc') === technique;
        const newErrors = core.gpuErrors.slice(errorsBefore);
        if (newErrors.length > 0) failures.push(`${responseCase.text}: device errors: ${newErrors.slice(0, 3).join(' | ')}`);
        if (technique.failed) failures.push(`${responseCase.text}: Split RC failed: ${technique.failed}`);
        if (!sameTechnique) failures.push(`${responseCase.text}: the Split RC technique was replaced during the run`);
        if (bad.nonFinite > 0 || bad.negative > 0) failures.push(`${responseCase.text}: the irradiance had ${bad.nonFinite} values not finite and ${bad.negative} negative over its readbacks`);
        if (consoleErrors.length > consoleErrorsBefore) failures.push(`${responseCase.text}: logged errors: ${consoleErrors.slice(consoleErrorsBefore, consoleErrorsBefore + 3).join(' | ')}`);

        const result = {
            case: responseCase.text,
            scene: manifest.id,
            motion: motion?.id ?? TURN,
            jump: responseCase.jump,
            step: motion ? { from: motionState(motion, fromSeconds), to: motionState(motion, toSeconds), target: motion.target } : { turnDegrees: responseCase.jump },
            turn: isTurn ? describeTurn(wholeCurve, wholeSettled) : null,
            view: { bookmark: view.bookmark.name, chosenBy: view.chosenBy },
            solverFrameAtJump,
            decay,
            heldRays: splitRc.solver?.history.heldRays ?? null,
            changeKeptRays: splitRc.solver?.history.changeKeptRays ?? null,
            hitGrid: splitRc.solver?.hitGrid?.settings ?? null,
            decayPrediction,
            whole: {
                ...whole,
                beforeNoiseShareOfStep: round(beforeSpread / Math.abs(wholeSettled - wholeBefore), 4),
                litShareBefore: round(mean(beforeWindow.litShares), 4),
                litShareSettled: round(mean(settledWindow.litShares), 4),
                litShareCurve: litShareCurve.map((share) => round(share, 4)),
            },
            changedRegion: {
                ...changed,
                pixels: region.pixels.length,
                shareOfPicture: round(region.pixels.length / pixels, 4),
                eligiblePixels: region.eligible,
                smallestChange: significant(region.smallestChange),
            },
            gpuMs: { medianTotal: round(median(totalsMs)), passes, slowest, framesTimed: totalsMs.length },
            jumpFrameDeviceErrors,
            deviceErrors: newErrors.length,
            badValues: bad,
        };
        results.push(result);
        log(
            `${responseCase.text} (view ${view.bookmark.name}, ${view.chosenBy}): ${curveWords('whole', whole)}; ${curveWords('region', changed)}; ${decay}^n f1 ${decayPrediction[1]} f8 ${decayPrediction[8]} f32 ${decayPrediction[32]} f100 ${decayPrediction[100]} f300 ${decayPrediction[300]}; ${result.gpuMs.medianTotal ?? '?'} ms GPU; jump-frame device errors ${jumpFrameDeviceErrors.length}`,
        );
    }
    data.results = results;
    // The runner keeps `data`, not the on-screen log, so the one line per case goes in it too.
    data.summary = [...logLines];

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
