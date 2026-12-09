/**
 * Split RC in motion (pmndrs/gi#141, and the moving-object part of #144):
 * how far Split Radiance Cascades' light is from its settled answer WHILE
 * something moves, in the viewer's own code (`ViewerCore` and its
 * `split-rc` technique). The response page (viewer-split-rc-response) times
 * a single jump; this one plays a whole motion (a door swinging, a lamp
 * gliding, the camera flying down a street) and asks, at a few moments of
 * it, how wrong the light on screen is then.
 *
 * Each case (`VITE_SPLIT_RC_MOTION_CASES`, a comma list of `scene:motion`,
 * or `scene:motion:seconds` to play a motion for a time other than its
 * length) runs on a freshly loaded scene, 1280 × 720, GI on, Split RC
 * alone, with the settings of `VITE_SPLIT_RC_MOTION_LINK` (a viewer link,
 * `splitstride=2&splitchanges=0...`; empty is the viewer's defaults) and,
 * when `VITE_SPLIT_RC_MOTION_UPSCALE` names one of the viewer's upscaler
 * presets, under the upscaler (then the irradiance is the upscaler's render
 * size, smaller than the canvas). The view is the one the viewer's scenario
 * for that motion uses (`scenarios.ts`), else the scene's first bookmark;
 * the data says which. A camera motion (the fly-through) moves the camera
 * itself from that view on.
 *
 * Time is the page's own: frame k of the motion poses it at k / 60 s, so a
 * run repeats whatever the machine's frame rate. At each of
 * `VITE_SPLIT_RC_MOTION_SAMPLES` sample times (6 by default, evenly spaced,
 * the last at the motion's end) the page takes two pictures of the same pose:
 *
 * - **moving:** the irradiance of the sample's own frame, as the motion left
 *   Split RC's history;
 * - **settled:** the same pose held still for HOLD_FRAMES more frames,
 *   without resetting the history, then averaged over AVERAGED_FRAMES frames:
 *   what Split RC shows for that pose once it has caught up.
 *
 * Each sample gets a run of its own from the start: the history is reset,
 * the motion's start pose is held for SETTLE_FRAMES, the motion plays to the
 * sample's frame, the moving picture is read, then the pose is held for the
 * settled one. A single run reading every sample on the way would hold the
 * motion still at each sample for HOLD_FRAMES, so every later sample would
 * start from a settled history instead of from having moved there. Separate
 * runs cost frames (every run plays the motion again up to its sample), but
 * each sample has the true history of the motion up to that moment.
 *
 * The value compared is a pixel's irradiance, (R + G + B) / 3, where Split RC
 * has light for it (alpha above LIT_ALPHA): the light the composite multiplies
 * by the albedo, without the albedo, so dark and bright materials weigh alike.
 * A pixel counts as lit in the settled picture when it is lit in every one of
 * its averaged frames. Reported per sample:
 *
 * - over the pixels lit in both pictures, the relative error of the mean,
 *   (moving mean − settled mean) / settled mean (signed: negative is light
 *   still missing), and the mean absolute per-pixel difference over the
 *   settled mean (errors of both signs that the mean lets cancel);
 * - **newly shown:** of the pixels lit in the settled picture (the screen's
 *   surfaces), the share with no light in the moving one: surfaces the motion
 *   has just brought into view that Split RC has not reached yet;
 * - the same two errors over the **changed region:** of the pixels lit in
 *   both the settled picture and the start pose's settled picture (the last
 *   AVERAGED_FRAMES of the settle), the REGION_SHARE whose light differs
 *   most between the two: the part of the picture the motion changed, which
 *   a door or a cabinet keeps small and the whole picture's mean dilutes.
 *   With the region the change itself, (settled − start) / start over it, so
 *   a sample at a pose like the start one (a looping motion's end) shows its
 *   region is noise. Left out when the camera moves: the start picture is
 *   then of another view;
 * - the **still noise floor:** the same comparison between one frame read
 *   just before the start picture and the start picture itself, the camera
 *   and scene still and settled. Split RC is stochastic, so a single frame
 *   never matches an average; the per-pixel error in motion means something
 *   only above this. Under the upscaler it includes the jitter, which moves
 *   every frame's pixels by a fraction of a pixel.
 *
 * - **after it stops:** the moving picture's comparisons again AFTER_STOP_FRAMES
 *   frames into the hold (the pose kept still from the sample's frame): what
 *   is left of the error that long after the motion stopped there;
 * - for an object's motion (camera still), the changed region split into the
 *   pixels **near** the object (their world position, from Split RC's own
 *   positions texture, within FAR_METRES of the boxes the object swept up to
 *   the sample) and those **far** from it. The response to scene changes
 *   (`splitchanges=1`) shortens the history of directions that cross the
 *   object's boxes; a surface far away whose light changed because of the
 *   object (its shadow on something another surface sees) is not in those
 *   directions, so the far pixels show what the response does not catch.
 *
 * Also per case: the median GPU time of each of Split RC's passes over every
 * played frame (`statsSnapshot().passes`, the stats box's; timings arrive a
 * few frames late and may repeat, which the median does not mind), the rays
 * a frame at most, and the irradiance's size.
 *
 * And the frames that carried scene changes to Split RC (its `encode` is
 * wrapped to count the frames whose `changes` list a region or a global
 * change), by phase: the still start, the motion, the hold. A still scene
 * hands none, so with the response on it must run as with it off; the still
 * noise floor and the start picture's mean say whether it does.
 *
 * Moving objects the scene manifests don't have are defined here
 * (`PAGE_MOTIONS`): a case naming one runs on a copy of the scene's manifest
 * with the page's props and motions added, as the viewer adds a manifest's
 * own props (the furnished room's cabinet). On Sponza: `box-slide`, a pale
 * box sliding 3 m across the courtyard floor in view, and `awning-slide`, a
 * dark slab 9.5 m up, out of view, sliding 6 m through the sunlight, whose
 * shadow moves over the floor the camera sees: a change far from its box.
 *
 * **Flicker while it moves** (`VITE_SPLIT_RC_MOTION_FLICKER=1`, the hit
 * grid's response to changes, SRC.6c): instead of the samples, one run per
 * case reads every frame: FLICKER_STILL_FRAMES held still at the start pose
 * after the settle (the floor), every frame of the motion, and
 * FLICKER_STILL_FRAMES held at the last pose once it stops. Each stretch
 * gets the frame-to-frame flicker two ways, per pixel and bright-weighted:
 * `WindowedFlicker` (the budget page's detrended measure over 16-frame
 * windows, which takes out the picture's own change where it is nearly a
 * line, and counts as flicker where it bends, as a sweeping shadow does) and
 * `SecondDifferenceNoise` (each frame against the mean of its two
 * neighbours, which takes out any change smooth over three frames, so what
 * is left is noise); and the moving figures over the still ones (`flicker`
 * in each case's result). A moving light makes
 * change events every 8 frames while it goes on, so this is where a
 * response that cuts history shows its noise.
 *
 * Recorded, not judged: what is good enough in motion is a decision for
 * DECISIONS.md once these numbers exist, not a threshold this page can hold.
 * The page fails only when the run itself is broken: a device error, an
 * error logged, the technique failing or being replaced, or irradiance that
 * is not finite or negative.
 */

import { Box3, type PerspectiveCamera } from 'three';
import { reportGpuTest, summarizeAdapterInfo } from '../../client.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { ViewerCore, type ViewLayout } from '../../../../apps/viewer/src/core/viewer-core.ts';
import type { CameraControl } from '../../../../apps/viewer/src/lighting/motion-drivers.ts';
import { MotionPlayer } from '../../../../apps/viewer/src/lighting/motion-player.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { SCENARIOS } from '../../../../apps/viewer/src/scene/scenarios.ts';
import { readSplitRcSettings } from '../../../../apps/viewer/src/techniques/split-rc-settings.ts';
import { SplitRcViewerTechnique, type SplitRcStatsSnapshot } from '../../../../apps/viewer/src/techniques/split-rc-technique.ts';
import type { UpscaleQuality } from '../../../../apps/viewer/src/techniques/types.ts';
import { defaultExposureEv, motionState, motionTarget, type CameraBookmark, type ManifestMotion, type ManifestProp, type SceneManifest, type Vec3 } from '../../../../scenes/src/manifest.ts';

const WIDTH = 1280;
const HEIGHT = 720;
const env = import.meta.env as Record<string, unknown>;
const textFromEnv = (name: string): string | null => (typeof env[name] === 'string' && (env[name] as string).trim() !== '' ? (env[name] as string).trim() : null);
const DEFAULT_CASES = 'closed-door:door-swing,two-room:light-sweep';
const CASES_TEXT = textFromEnv('VITE_SPLIT_RC_MOTION_CASES') ?? DEFAULT_CASES;
const SETTINGS = readSplitRcSettings(new URLSearchParams(textFromEnv('VITE_SPLIT_RC_MOTION_LINK') ?? ''));
const UPSCALE_TEXT = textFromEnv('VITE_SPLIT_RC_MOTION_UPSCALE');
const SAMPLES_TEXT = textFromEnv('VITE_SPLIT_RC_MOTION_SAMPLES');

/** The viewer's upscaler presets (the link's `upscale=`). */
const UPSCALE_PRESETS: readonly UpscaleQuality[] = ['native-aa', 'quality', 'balanced', 'performance', 'ultra-performance'];
/** Sample times a case reads when `VITE_SPLIT_RC_MOTION_SAMPLES` is not set. */
const DEFAULT_SAMPLES = 6;
/** The motion's time step: one frame is 1/60 s of motion, whatever the frame rate. */
const FRAME_SECONDS = 1 / 60;
/** Frames at the motion's start pose, after the history is reset, before anything is read. */
const SETTLE_FRAMES = 300;
/** Frames the sample's pose is held after the moving picture, before the settled one is read. */
const HOLD_FRAMES = 300;
/** Settled pictures (the start pose's and each sample's) are means over this many frames, to average out Split RC's frame-to-frame noise. */
const AVERAGED_FRAMES = 16;
/** The changed region: this share of the pixels lit in both settled pictures, those whose light the motion changed most. */
const REGION_SHARE = 0.1;
/** The irradiance's alpha is 1 where the solver has light for the pixel, 0 where it has none. */
const LIT_ALPHA = 0.5;
/** Bytes per texel of the irradiance texture (rgba16float). */
const IRRADIANCE_TEXEL_BYTES = 8;
/** Bytes per texel of Split RC's world positions (rgba32float). */
const POSITION_TEXEL_BYTES = 16;
/** Frames into the hold at which what is left after the motion stopped is read. Under HOLD_FRAMES. */
const AFTER_STOP_FRAMES = [8, 32, 100];
/** A changed-region pixel further than this from every box the moved object swept counts as far from it. */
const FAR_METRES = 1;

/**
 * Moving objects for the big scenes, which their manifests don't have (they
 * move only lights or the camera): props and motions added to a copy of the
 * scene's manifest when a case names one. Positions in Sponza's metres: the
 * camera `colonnade-from-the-floor` stands at x -1.5 looking along +x down
 * the courtyard; the sun comes from above at (0.3, -0.9, 0.1), so a shadow
 * falls about a third of the height towards +x.
 */
const PAGE_MOTIONS: Record<string, { props: ManifestProp[]; motions: ManifestMotion[] }> = {
    sponza: {
        props: [
            // Pale, so it sends light as well as casting a shadow; in view, on the courtyard floor.
            { name: 'page-box', shape: 'box', size: [1, 2, 1], position: [4, 1, -1.5], color: [0.6, 0.6, 0.6] },
            // Dark (it sends almost nothing) and above the camera's view: what changes on screen is its shadow.
            { name: 'page-awning', shape: 'box', size: [4, 0.2, 4], position: [0, 9.5, 0], color: [0.03, 0.03, 0.03] },
        ],
        motions: [
            {
                id: 'box-slide', label: 'A pale box slides 3 m across the courtyard floor', target: 'object:page-box', interpolation: 'smooth', loop: false,
                keyframes: [{ t: 0, position: [0, 0, 0] }, { t: 3, position: [0, 0, 3] }],
            },
            {
                id: 'awning-slide', label: 'A dark slab 9.5 m up slides 6 m through the sunlight', target: 'object:page-awning', interpolation: 'smooth', loop: false,
                keyframes: [{ t: 0, position: [0, 0, 0] }, { t: 4, position: [6, 0, 0] }],
            },
        ],
    },
};

/** The scene's manifest, with the page's props and motions added when the case names one of the page's motions. */
function manifestForCase(manifest: SceneManifest, motionId: string): SceneManifest {
    const extra = PAGE_MOTIONS[manifest.id];
    if (!extra || !extra.motions.some((motion) => motion.id === motionId)) return manifest;
    return { ...manifest, props: [...(manifest.props ?? []), ...extra.props], motions: [...(manifest.motions ?? []), ...extra.motions] };
}
/** `VITE_SPLIT_RC_MOTION_FLICKER=1`: measure the flicker while the motion plays instead of the samples (see `WindowedFlicker`). */
const FLICKER_MODE = textFromEnv('VITE_SPLIT_RC_MOTION_FLICKER') === '1';
/**
 * Frames of one flicker window. Short, so that within it the light a moving
 * thing changes moves nearly along a straight line, which the measure takes
 * out: a lamp at 1 m/s moves 27 cm in it.
 */
const FLICKER_WINDOW_FRAMES = 16;
/** Frames the flicker mode reads still, before the motion (the floor) and after it stops: ten windows. */
const FLICKER_STILL_FRAMES = 160;
/** As the budget page: pixels darker than this share of the window's average are left out, their relative noise is noise over almost nothing. */
const FLICKER_FLOOR = 0.01;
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
/** A share as a signed percentage with one decimal, for the summary line. */
const percent = (share: number | null): string => (share === null ? '?' : `${share >= 0 ? '+' : ''}${(share * 100).toFixed(1)}%`);

function median(values: readonly number[]): number {
    if (values.length === 0) return Number.NaN;
    const sorted = [...values].sort((a, b) => a - b);
    const middle = sorted.length >> 1;
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

interface MotionCase {
    readonly text: string;
    readonly scene: string;
    readonly motion: string;
    /** Seconds of motion to play; null for the motion's own length (its last keyframe). */
    readonly seconds: number | null;
}

function parseCases(text: string): MotionCase[] {
    return text.split(',').map((entry) => {
        const parts = entry.trim().split(':');
        const seconds = parts.length === 3 ? Number(parts[2]) : null;
        if (parts.length < 2 || parts.length > 3 || (seconds !== null && !(seconds > 0))) {
            throw new Error(`VITE_SPLIT_RC_MOTION_CASES: '${entry}' is not scene:motion or scene:motion:seconds with seconds above 0`);
        }
        return { text: entry.trim(), scene: parts[0], motion: parts[1], seconds };
    });
}

/** A flicker figure: per pixel (each pixel's spread over its mean, averaged) and bright-weighted (the spreads' sum over the means' sum), as the budget page has them. */
interface FlickerFigure {
    perPixel: number;
    brightWeighted: number;
    windows: number;
    /** The share of the pixels counted, averaged over the windows. */
    pixelShare: number;
}

/**
 * Frame-to-frame flicker while the picture itself may be changing: the
 * budget page's detrended measure (`viewer-split-rc-budget`, `flicker`),
 * taken over short windows of FLICKER_WINDOW_FRAMES consecutive frames.
 * The value is this page's, (R + G + B) / 3 (the budget page's is Rec. 709
 * luminance), so the figures compare between this page's arms, not with the
 * budget page's to the last digit.
 * In each window every pixel lit in all its frames, and brighter than
 * FLICKER_FLOOR of the window's average, gets the standard deviation of its
 * luminance around its own least-squares straight line over the window; a
 * window's figure averages those over the pixels, and the figures average
 * over the windows. A light that moves changes a pixel smoothly, nearly
 * along a straight line over a quarter of a second, so the line takes the
 * change out and what is left is the noise from one frame to the next. What
 * it cannot take out is light that bends within a window (a shadow edge
 * sweeping across a pixel): that counts as flicker for every arm alike.
 */
class WindowedFlicker {
    private readonly sum: Float64Array;
    private readonly sumOfSquares: Float64Array;
    private readonly sumOfFrameTimesLuminance: Float64Array;
    private readonly litFrames: Uint16Array;
    private frames = 0;
    private readonly figures: { perPixel: number; brightWeighted: number; pixelShare: number }[] = [];

    constructor(readonly pixels: number) {
        this.sum = new Float64Array(pixels);
        this.sumOfSquares = new Float64Array(pixels);
        this.sumOfFrameTimesLuminance = new Float64Array(pixels);
        this.litFrames = new Uint16Array(pixels);
    }

    /** One frame's picture as `readPicture` gives it: a value a pixel, NaN where it has no light. */
    add(picture: Float32Array): void {
        if (picture.length !== this.pixels) throw new Error('the irradiance changed size between frames');
        const frame = this.frames;
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            const luminance = picture[pixel];
            if (Number.isNaN(luminance)) continue;
            this.sum[pixel] += luminance;
            this.sumOfSquares[pixel] += luminance * luminance;
            this.sumOfFrameTimesLuminance[pixel] += frame * luminance;
            this.litFrames[pixel]++;
        }
        this.frames++;
        if (this.frames === FLICKER_WINDOW_FRAMES) this.closeWindow();
    }

    /** The window's figure, then every sum back to zero for the next window. */
    private closeWindow(): void {
        const n = this.frames;
        // Σt and Σt² over frames 0 .. n − 1.
        const sumOfFrames = (n * (n - 1)) / 2;
        const sumOfFrameSquares = ((n - 1) * n * (2 * n - 1)) / 6;
        const frameSpread = sumOfFrameSquares - (sumOfFrames * sumOfFrames) / n;
        let imageSum = 0;
        let imagePixels = 0;
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            if (this.litFrames[pixel] !== n) continue;
            imageSum += this.sum[pixel] / n;
            imagePixels++;
        }
        const floor = imagePixels > 0 ? FLICKER_FLOOR * (imageSum / imagePixels) : 0;
        let relativeSum = 0;
        let stdSum = 0;
        let meanSum = 0;
        let counted = 0;
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            if (this.litFrames[pixel] !== n) continue;
            const mean = this.sum[pixel] / n;
            if (!(mean > floor)) continue;
            // The residuals of the least-squares line L ≈ a + b·t (TemporalLuminance on the budget page says how).
            const luminanceSpread = this.sumOfSquares[pixel] - (this.sum[pixel] * this.sum[pixel]) / n;
            const together = this.sumOfFrameTimesLuminance[pixel] - (sumOfFrames * this.sum[pixel]) / n;
            const std = Math.sqrt(Math.max(0, (luminanceSpread - (together * together) / frameSpread) / n));
            relativeSum += std / mean;
            stdSum += std;
            meanSum += mean;
            counted++;
        }
        if (counted > 0) this.figures.push({ perPixel: relativeSum / counted, brightWeighted: stdSum / meanSum, pixelShare: counted / this.pixels });
        this.sum.fill(0);
        this.sumOfSquares.fill(0);
        this.sumOfFrameTimesLuminance.fill(0);
        this.litFrames.fill(0);
        this.frames = 0;
    }

    /** The windows' figures averaged; frames past the last whole window are left out. */
    figure(): FlickerFigure {
        const average = (pick: (figure: { perPixel: number; brightWeighted: number; pixelShare: number }) => number) =>
            this.figures.length > 0 ? this.figures.reduce((sum, figure) => sum + pick(figure), 0) / this.figures.length : Number.NaN;
        return {
            perPixel: Number(average((figure) => figure.perPixel).toPrecision(4)),
            brightWeighted: Number(average((figure) => figure.brightWeighted).toPrecision(4)),
            windows: this.figures.length,
            pixelShare: Number(average((figure) => figure.pixelShare).toFixed(4)),
        };
    }
}

/**
 * Frame-to-frame noise with any smooth change taken out, over a whole
 * stretch: for each pixel and each three consecutive frames it is lit in,
 * the second difference L(t) − (L(t − 1) + L(t + 1)) / 2. A change that is
 * smooth over three frames (1/20 s) cancels in it almost wholly, also one
 * that bends within a 16-frame window (a shadow edge sweeping by), which
 * `WindowedFlicker` counts. For noise of standard deviation σ, independent
 * from frame to frame, its mean square is 1.5 σ², so σ is read back as the
 * root of the mean square over 1.5. Noise that is correlated from frame to
 * frame (a history's slow drift) reads low: it measures the quick part. A
 * pixel's σ over its mean is averaged over the pixels lit in most of the
 * stretch's frames and brighter than FLICKER_FLOOR of the average.
 */
class SecondDifferenceNoise {
    private readonly before: Float32Array;
    private readonly last: Float32Array;
    private readonly sumOfSquares: Float64Array;
    private readonly sum: Float64Array;
    private readonly counts: Uint32Array;
    private frames = 0;

    constructor(readonly pixels: number) {
        this.before = new Float32Array(pixels).fill(Number.NaN);
        this.last = new Float32Array(pixels).fill(Number.NaN);
        this.sumOfSquares = new Float64Array(pixels);
        this.sum = new Float64Array(pixels);
        this.counts = new Uint32Array(pixels);
    }

    /** One frame's picture as `readPicture` gives it: a value a pixel, NaN where it has no light. */
    add(picture: Float32Array): void {
        if (picture.length !== this.pixels) throw new Error('the irradiance changed size between frames');
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            const now = picture[pixel];
            const middle = this.last[pixel];
            const first = this.before[pixel];
            // NaN in any of the three leaves the triple out.
            if (!Number.isNaN(now) && !Number.isNaN(middle) && !Number.isNaN(first)) {
                const second = middle - (first + now) / 2;
                this.sumOfSquares[pixel] += second * second;
                this.sum[pixel] += middle;
                this.counts[pixel]++;
            }
            this.before[pixel] = middle;
            this.last[pixel] = now;
        }
        this.frames++;
    }

    /** σ over the mean, per pixel averaged and bright-weighted, over pixels with a triple in at least nine tenths of the frames. */
    figure(): { perPixel: number; brightWeighted: number; pixelShare: number } {
        const enough = Math.max(1, Math.floor(0.9 * (this.frames - 2)));
        let imageSum = 0;
        let imagePixels = 0;
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            if (this.counts[pixel] < enough) continue;
            imageSum += this.sum[pixel] / this.counts[pixel];
            imagePixels++;
        }
        const floor = imagePixels > 0 ? FLICKER_FLOOR * (imageSum / imagePixels) : 0;
        let relativeSum = 0;
        let sigmaSum = 0;
        let meanSum = 0;
        let counted = 0;
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            if (this.counts[pixel] < enough) continue;
            const mean = this.sum[pixel] / this.counts[pixel];
            if (!(mean > floor)) continue;
            const sigma = Math.sqrt(this.sumOfSquares[pixel] / this.counts[pixel] / 1.5);
            relativeSum += sigma / mean;
            sigmaSum += sigma;
            meanSum += mean;
            counted++;
        }
        return {
            perPixel: counted > 0 ? Number((relativeSum / counted).toPrecision(4)) : Number.NaN,
            brightWeighted: meanSum > 0 ? Number((sigmaSum / meanSum).toPrecision(4)) : Number.NaN,
            pixelShare: Number((counted / this.pixels).toFixed(4)),
        };
    }
}

function parseSamples(text: string | null): number {
    if (text === null) return DEFAULT_SAMPLES;
    const samples = Number(text);
    if (!Number.isInteger(samples) || samples < 1) throw new Error(`VITE_SPLIT_RC_MOTION_SAMPLES: '${text}' is not a whole number of 1 or more`);
    return samples;
}

function parseUpscale(text: string | null): UpscaleQuality | null {
    if (text === null) return null;
    const preset = UPSCALE_PRESETS.find((candidate) => candidate === text);
    if (!preset) throw new Error(`VITE_SPLIT_RC_MOTION_UPSCALE: '${text}' is not one of the viewer's presets (${UPSCALE_PRESETS.join(', ')})`);
    return preset;
}

/** The view the viewer shows this motion from: its scenario's camera when a scenario plays (or steps) this motion in this scene, else the first bookmark. */
function viewFor(manifest: SceneManifest, motionId: string): { bookmark: CameraBookmark; chosenBy: string } {
    const scenario = SCENARIOS.find((candidate) => candidate.scene === manifest.id && (candidate.motion === motionId || candidate.stepMotion === motionId));
    if (scenario) {
        const bookmark = manifest.cameras.find((camera) => camera.name === scenario.camera);
        if (!bookmark) throw new Error(`${manifest.id}: scenario '${scenario.id}' names camera '${scenario.camera}', which the manifest does not have`);
        return { bookmark, chosenBy: `scenario '${scenario.id}'` };
    }
    return { bookmark: manifest.cameras[0], chosenBy: 'first bookmark (no scenario plays this motion)' };
}

/**
 * The viewer's camera as a camera motion moves it. The viewer hands the
 * player its camera rig, whose `goTo` places the camera at once; this places
 * `ViewerCore.camera` the same way, without the rig's orbit controls, which
 * the page has no use for. The technique copies the camera each frame
 * (`ViewerCore.renderFrame`), so a pose set before a frame is that frame's.
 */
class PageCamera implements CameraControl {
    private target: Vec3;

    constructor(
        private readonly camera: PerspectiveCamera,
        target: Vec3,
    ) {
        this.target = [...target];
    }

    pose(): { position: Vec3; target: Vec3 } {
        const position = this.camera.position;
        return { position: [position.x, position.y, position.z], target: [...this.target] };
    }

    place(position: Vec3, target: Vec3): void {
        this.camera.position.set(...position);
        this.camera.lookAt(...target);
        this.camera.updateMatrixWorld(true);
        this.target = [...target];
    }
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

/**
 * The irradiance as one value a pixel, (R + G + B) / 3, NaN where Split RC
 * has no light for the pixel; values not finite or negative are counted into
 * `bad` on the way.
 */
async function readPicture(device: GPUDevice, texture: GPUTexture, bad: BadValues): Promise<Float32Array> {
    const rgba = halves(await readTexture(device, texture, IRRADIANCE_TEXEL_BYTES, texture.width, texture.height));
    for (let index = 0; index < rgba.length; index++) {
        const value = rgba[index];
        if (!Number.isFinite(value)) bad.nonFinite++;
        else if (value < 0 && index % 4 !== 3) bad.negative++;
    }
    const picture = new Float32Array(rgba.length / 4);
    for (let pixel = 0; pixel < picture.length; pixel++) {
        const base = pixel * 4;
        picture[pixel] = rgba[base + 3] > LIT_ALPHA ? (rgba[base] + rgba[base + 1] + rgba[base + 2]) / 3 : Number.NaN;
    }
    return picture;
}

/**
 * A picture averaged over frames: per pixel the sum of its light and the
 * frames it was lit in (doubles: 16 frames add up without rounding). A pixel
 * has a mean only if it was lit in every frame; one that came and went has
 * no clean mean and counts as unlit.
 */
class AveragedPicture {
    private readonly sum: Float64Array;
    private readonly litFrames: Uint16Array;
    private frames = 0;

    constructor(readonly pixels: number) {
        this.sum = new Float64Array(pixels);
        this.litFrames = new Uint16Array(pixels);
    }

    add(picture: Float32Array): void {
        if (picture.length !== this.pixels) throw new Error('the irradiance changed size between frames');
        this.frames++;
        for (let pixel = 0; pixel < this.pixels; pixel++) {
            const value = picture[pixel];
            if (Number.isNaN(value)) continue;
            this.sum[pixel] += value;
            this.litFrames[pixel]++;
        }
    }

    /** The pixel's mean over the frames, or NaN unless it was lit in all of them. */
    mean(pixel: number): number {
        return this.frames > 0 && this.litFrames[pixel] === this.frames ? this.sum[pixel] / this.frames : Number.NaN;
    }

    /** The share of the picture's pixels that have a mean. */
    litShare(): number {
        let lit = 0;
        for (let pixel = 0; pixel < this.pixels; pixel++) if (!Number.isNaN(this.mean(pixel))) lit++;
        return lit / this.pixels;
    }
}

/** One frame's picture against a settled one (the file comment's measures). */
interface Comparison {
    /** Pixels lit in both pictures: what the errors are over. */
    readonly pixels: number;
    /** The mean over those pixels of each picture. */
    readonly movingMean: number | null;
    readonly settledMean: number | null;
    /** (moving mean − settled mean) / settled mean. */
    readonly meanError: number | null;
    /** The mean of |moving − settled| per pixel, over the settled mean. */
    readonly pixelError: number | null;
    /** Of the pixels lit in the settled picture, the share with no light in the moving one. */
    readonly newlyShown: number | null;
}

/** The comparison over the changed region, with the region itself. */
interface RegionComparison extends Comparison {
    /** Pixels in the region (REGION_SHARE of the eligible ones). */
    readonly regionPixels: number;
    /** Pixels lit in both settled pictures, the region's candidates. */
    readonly eligiblePixels: number;
    /** (settled − start) / start over the region: how much the motion changed it. Near 0 when the sample's pose is like the start's. */
    readonly changeFromStart: number | null;
}

/** Compares `moving` with `settled` over `pixels` (every pixel when null). */
function compare(moving: Float32Array, settled: AveragedPicture, pixels: Uint32Array | null): Comparison {
    let surface = 0;
    let unlitInMoving = 0;
    let both = 0;
    let movingSum = 0;
    let settledSum = 0;
    let differenceSum = 0;
    const count = pixels ? pixels.length : settled.pixels;
    for (let index = 0; index < count; index++) {
        const pixel = pixels ? pixels[index] : index;
        const settledValue = settled.mean(pixel);
        if (Number.isNaN(settledValue)) continue;
        surface++;
        const movingValue = moving[pixel];
        if (Number.isNaN(movingValue)) {
            unlitInMoving++;
            continue;
        }
        both++;
        movingSum += movingValue;
        settledSum += settledValue;
        differenceSum += Math.abs(movingValue - settledValue);
    }
    const movingMean = movingSum / both;
    const settledMean = settledSum / both;
    return {
        pixels: both,
        movingMean: significant(movingMean),
        settledMean: significant(settledMean),
        meanError: round((movingMean - settledMean) / settledMean, 4),
        pixelError: round(differenceSum / both / settledMean, 4),
        newlyShown: round(unlitInMoving / surface, 4),
    };
}

/**
 * The changed region: of the pixels lit in both settled pictures, the
 * REGION_SHARE whose light differs most between the start pose and the
 * sample's pose, with how much the region's mean changed between them.
 */
function changedRegion(start: AveragedPicture, settled: AveragedPicture): { pixels: Uint32Array; eligible: number; change: number | null } {
    const candidates: number[] = [];
    const differences: number[] = [];
    for (let pixel = 0; pixel < settled.pixels; pixel++) {
        const startMean = start.mean(pixel);
        const settledMean = settled.mean(pixel);
        if (Number.isNaN(startMean) || Number.isNaN(settledMean)) continue;
        candidates.push(pixel);
        differences.push(Math.abs(settledMean - startMean));
    }
    if (candidates.length === 0) return { pixels: new Uint32Array(0), eligible: 0, change: null };
    const count = Math.max(1, Math.round(REGION_SHARE * candidates.length));
    const order = Uint32Array.from(candidates.keys()).sort((a, b) => differences[b] - differences[a]);
    const pixels = new Uint32Array(count);
    let startSum = 0;
    let settledSum = 0;
    for (let index = 0; index < count; index++) {
        const pixel = candidates[order[index]];
        pixels[index] = pixel;
        startSum += start.mean(pixel);
        settledSum += settled.mean(pixel);
    }
    return { pixels, eligible: candidates.length, change: round((settledSum - startSum) / startSum, 4) };
}

/** Splits `pixels` by their world position's distance from `boxes`: within FAR_METRES of one of them, or further from all. */
function splitByDistance(pixels: Uint32Array, positions: Float32Array, boxes: readonly Box3[]): { near: Uint32Array; far: Uint32Array } {
    const near: number[] = [];
    const far: number[] = [];
    for (const pixel of pixels) {
        const x = positions[pixel * 4];
        const y = positions[pixel * 4 + 1];
        const z = positions[pixel * 4 + 2];
        let closest = Number.POSITIVE_INFINITY;
        for (const box of boxes) {
            // Distance from a point to a box: per axis, how far outside the box's range it is.
            const dx = Math.max(box.min.x - x, 0, x - box.max.x);
            const dy = Math.max(box.min.y - y, 0, y - box.max.y);
            const dz = Math.max(box.min.z - z, 0, z - box.max.z);
            closest = Math.min(closest, Math.hypot(dx, dy, dz));
        }
        (closest > FAR_METRES ? far : near).push(pixel);
    }
    return { near: Uint32Array.from(near), far: Uint32Array.from(far) };
}

/** Each pass's GPU time over the played frames, as the stats box gets it. */
class PassTimes {
    private readonly samples = new Map<string, number[]>();
    private readonly totals: number[] = [];

    add(snapshot: SplitRcStatsSnapshot | null): void {
        if (!snapshot || snapshot.passes.size === 0) return;
        let total = 0;
        for (const [name, ms] of snapshot.passes) {
            total += ms;
            const list = this.samples.get(name) ?? [];
            list.push(ms);
            this.samples.set(name, list);
        }
        this.totals.push(total);
    }

    summary(): { medianTotal: number | null; passes: Record<string, number | null>; framesTimed: number } {
        const passes: Record<string, number | null> = {};
        for (const [name, list] of this.samples) passes[name] = round(median(list));
        return { medianTotal: round(median(this.totals)), passes, framesTimed: this.totals.length };
    }
}

/** The motion frames at which samples are read: `samples` evenly spaced, the last at `totalFrames`, each at least frame 1. */
function sampleFrames(totalFrames: number, samples: number): number[] {
    const frames: number[] = [];
    for (let sample = 1; sample <= samples; sample++) {
        const frame = Math.max(1, Math.round((totalFrames * sample) / samples));
        if (!frames.includes(frame)) frames.push(frame);
    }
    return frames;
}

const failures: string[] = [];
const data: Record<string, unknown> = {
    cases: CASES_TEXT,
    settings: SETTINGS,
    width: WIDTH,
    height: HEIGHT,
    frameSeconds: FRAME_SECONDS,
    frames: { settle: SETTLE_FRAMES, hold: HOLD_FRAMES, averaged: AVERAGED_FRAMES },
    regionShare: REGION_SHARE,
};
let core: ViewerCore | null = null;
try {
    const cases = parseCases(CASES_TEXT);
    const samples = parseSamples(SAMPLES_TEXT);
    const upscale = parseUpscale(UPSCALE_TEXT);
    data.samples = samples;
    data.upscale = upscale;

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
    // Before any scene loads, so the technique each load makes already has these settings and the upscaler preset.
    core.configureSplitRc(SETTINGS);
    core.setUpscale(upscale ? { quality: upscale } : null);

    const manifests = loadAllManifests();
    const results: Record<string, unknown>[] = [];
    const summary: string[] = [];
    for (const motionCase of cases) {
        const sceneManifest = manifests.find((candidate) => candidate.id === motionCase.scene);
        if (!sceneManifest) throw new Error(`no manifest '${motionCase.scene}'`);
        const manifest = manifestForCase(sceneManifest, motionCase.motion);
        const errorsBefore = core.gpuErrors.length;
        const consoleErrorsBefore = consoleErrors.length;
        // A fresh scene, and with it a fresh Split RC, for every case.
        core.layout = { left: 'split-rc', right: null, giMode: 'on', split: 0.5 };
        await core.loadScene(manifest, () => {});
        core.setExposureEv(defaultExposureEv(manifest));
        const view = viewFor(manifest, motionCase.motion);
        core.camera.position.set(...view.bookmark.position);
        core.camera.fov = view.bookmark.fovYDeg;
        core.camera.lookAt(...view.bookmark.target);
        core.camera.updateProjectionMatrix();
        core.camera.updateMatrixWorld(true);

        // The camera is handed over so camera motions are offered; the others never touch it.
        const player = new MotionPlayer(core.loaded!, { camera: new PageCamera(core.camera, view.bookmark.target) });
        const motion = player.motions.find((candidate) => candidate.id === motionCase.motion);
        if (!motion) throw new Error(`${motionCase.text}: ${manifest.id} has no motion '${motionCase.motion}' this viewer can play`);
        const cameraMoves = motionTarget(motion)?.kind === 'camera';
        const motionSeconds = motionCase.seconds ?? motion.keyframes[motion.keyframes.length - 1].t;
        const totalFrames = Math.max(1, Math.round(motionSeconds / FRAME_SECONDS));
        const frames = sampleFrames(totalFrames, samples);
        // The drivers bring world matrices up to date at once (motion-drivers.ts), and the adapter checks the
        // scene's first 64 lights every frame and hears moved meshes and added props through three's hooks and
        // events, so Split RC's platform gets each pose in the next frame's update without a `markChanged`.
        // Posed before the technique starts, so a prop the motion moves is in the scene when GI first copies it.
        const savedTarget = player.save(motion);
        player.pose(motion, 0);

        await showReady(core, { left: 'split-rc', right: null, giMode: 'on' });
        const technique = core.getTechnique('split-rc');
        if (!(technique instanceof SplitRcViewerTechnique)) throw new Error('the split-rc technique is not Split RC');
        const splitRc = technique.splitRc;
        if (technique.failed || !splitRc) {
            failures.push(`${motionCase.text}: Split RC failed: ${technique.failed ?? 'no core technique'}`);
            results.push({ case: motionCase.text, failed: technique.failed });
            player.restore(motion, savedTarget);
            player.dispose();
            continue;
        }
        // Nothing is traced while the platform builds the scene's first mesh trees; the runs start once it traces.
        const treesWaitStarted = performance.now();
        while (splitRc.waitingForTrees) {
            if (performance.now() - treesWaitStarted > TREES_TIMEOUT_MS) throw new Error(`${motionCase.text}: Split RC still waited for the scene's mesh trees ${TREES_TIMEOUT_MS / 1000} s after it started`);
            await drawFrames(core, 1);
        }

        // Frames whose scene changes reached Split RC, by phase (the file comment says why).
        const changeFrames = { still: 0, moving: 0, held: 0 };
        const phaseFrames = { still: 0, moving: 0, held: 0 };
        let phase: keyof typeof changeFrames = 'still';
        const encodeTechnique = splitRc.encode.bind(splitRc);
        splitRc.encode = (encoder, frame) => {
            phaseFrames[phase]++;
            if (frame.changes.regions.length > 0 || frame.changes.global.length > 0) changeFrames[phase]++;
            return encodeTechnique(encoder, frame);
        };
        // The moved object, for the near and far split of an object's motion with the camera still.
        const target = motionTarget(motion);
        const objectName = target?.kind === 'object' && !cameraMoves ? target.name : null;
        const objectBox = (): Box3 | null => {
            const object = objectName ? core!.loaded!.content.getObjectByName(objectName) : undefined;
            return object ? new Box3().setFromObject(object) : null;
        };

        const bad: BadValues = { nonFinite: 0, negative: 0 };
        // Asked for at every read: the solver makes the texture again if the screen's size changes.
        const irradianceTexture = (): GPUTexture => {
            const texture = splitRc.irradiance;
            if (!texture) throw new Error(`${motionCase.text}: no irradiance texture`);
            return texture;
        };
        const readNow = (): Promise<Float32Array> => readPicture(device, irradianceTexture(), bad);
        const readAveraged = async (): Promise<AveragedPicture> => {
            const pixels = irradianceTexture().width * irradianceTexture().height;
            const picture = new AveragedPicture(pixels);
            for (let frame = 0; frame < AVERAGED_FRAMES; frame++) {
                await drawFrames(core!, 1);
                picture.add(await readNow());
            }
            return picture;
        };
        const passTimes = new PassTimes();
        const sampleResults: Record<string, unknown>[] = [];
        const sampleWords: string[] = [];
        let floorWords = '';

        // The flicker mode (VITE_SPLIT_RC_MOTION_FLICKER=1): one run, every frame read, no samples.
        let flicker: Record<string, unknown> | null = null;
        if (FLICKER_MODE) {
            splitRc.resetHistory();
            player.pose(motion, 0);
            await drawFrames(core, SETTLE_FRAMES);
            // Sized after the settle: the irradiance texture follows the screen once frames have run.
            const pixels = irradianceTexture().width * irradianceTexture().height;
            // Each stretch measured both ways: over 16-frame windows, and by the second difference.
            const stretch = () => ({ windows: new WindowedFlicker(pixels), quick: new SecondDifferenceNoise(pixels) });
            const addTo = (measures: ReturnType<typeof stretch>, picture: Float32Array): void => {
                measures.windows.add(picture);
                measures.quick.add(picture);
            };
            // Still, at the start pose: the floor the motion's figures compare with.
            const still = stretch();
            for (let frame = 0; frame < FLICKER_STILL_FRAMES; frame++) {
                await drawFrames(core, 1);
                addTo(still, await readNow());
            }
            // Moving, every frame of the motion.
            const moving = stretch();
            for (let frame = 1; frame <= totalFrames; frame++) {
                player.pose(motion, frame * FRAME_SECONDS);
                await core.renderThroughLoop();
                passTimes.add(technique.statsSnapshot());
                await device.queue.onSubmittedWorkDone();
                addTo(moving, await readNow());
            }
            // Held at the last pose: the frames right after the motion stops.
            const after = stretch();
            for (let frame = 0; frame < FLICKER_STILL_FRAMES; frame++) {
                await drawFrames(core, 1);
                addTo(after, await readNow());
            }
            const figures = (measures: ReturnType<typeof stretch>) => ({ windows: measures.windows.figure(), secondDifference: measures.quick.figure() });
            const [stillFigures, movingFigures, afterFigures] = [figures(still), figures(moving), figures(after)];
            flicker = {
                windowFrames: FLICKER_WINDOW_FRAMES,
                still: stillFigures,
                moving: movingFigures,
                afterStop: afterFigures,
                movingOverStill: round(movingFigures.windows.perPixel / stillFigures.windows.perPixel, 3),
                movingOverStillSecondDifference: round(movingFigures.secondDifference.perPixel / stillFigures.secondDifference.perPixel, 3),
            };
            sampleWords.push(
                `flicker (windows / second difference, per pixel) still ${percent(stillFigures.windows.perPixel)} / ${percent(stillFigures.secondDifference.perPixel)}, moving ${percent(movingFigures.windows.perPixel)} / ${percent(movingFigures.secondDifference.perPixel)}, after ${percent(afterFigures.windows.perPixel)} / ${percent(afterFigures.secondDifference.perPixel)}`,
            );
            log(`${motionCase.text}: ${sampleWords[sampleWords.length - 1]}`);
        }

        for (const sampleFrame of FLICKER_MODE ? [] : frames) {
            const sampleSeconds = sampleFrame * FRAME_SECONDS;
            // 1. The start: history forgotten, the start pose held until settled. Then one frame for the noise
            //    floor and the start pose's settled picture, for the changed region.
            phase = 'still';
            splitRc.resetHistory();
            player.pose(motion, 0);
            const swept: Box3[] = [];
            const startBox = objectBox();
            if (startBox) swept.push(startBox);
            await drawFrames(core, SETTLE_FRAMES);
            await drawFrames(core, 1);
            const stillFrame = await readNow();
            const startPicture = await readAveraged();
            const floor = compare(stillFrame, startPicture, null);

            // 2. The motion, on the page's clock: frame k poses it at k / 60 s before the frame's GI update.
            //    Nothing is read back until the sample's frame; the pass times are on the CPU already.
            phase = 'moving';
            for (let frame = 1; frame <= sampleFrame; frame++) {
                player.pose(motion, frame * FRAME_SECONDS);
                const box = objectBox();
                if (box) swept.push(box);
                await core.renderThroughLoop();
                passTimes.add(technique.statsSnapshot());
            }
            await device.queue.onSubmittedWorkDone();
            const moving = await readNow();

            // 3. The same pose held, the history kept, until settled; then its averaged picture. On the way,
            //    the pictures AFTER_STOP_FRAMES into the hold: what is left that long after the motion stopped.
            phase = 'held';
            const afterStop: { frames: number; picture: Float32Array }[] = [];
            let held = 0;
            for (const frames of AFTER_STOP_FRAMES) {
                await drawFrames(core, frames - held);
                held = frames;
                afterStop.push({ frames, picture: await readNow() });
            }
            await drawFrames(core, HOLD_FRAMES - held);
            const settled = await readAveraged();

            const whole = compare(moving, settled, null);
            let changed: RegionComparison | null = null;
            let regionPixels: Uint32Array | null = null;
            if (!cameraMoves) {
                const region = changedRegion(startPicture, settled);
                regionPixels = region.pixels;
                changed = { ...compare(moving, settled, region.pixels), regionPixels: region.pixels.length, eligiblePixels: region.eligible, changeFromStart: region.change };
            }
            // The changed region near the moved object and far from it, by the pixels' world positions (the pose is
            // held, so the positions texture is the settled picture's).
            let nearAndFar: Record<string, unknown> | null = null;
            const positionsTexture = splitRc.worldPositions;
            if (regionPixels && swept.length > 0 && positionsTexture) {
                const irradiance = irradianceTexture();
                if (positionsTexture.width === irradiance.width && positionsTexture.height === irradiance.height) {
                    const bytes = await readTexture(device, positionsTexture, POSITION_TEXEL_BYTES, positionsTexture.width, positionsTexture.height);
                    const positions = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
                    const { near, far } = splitByDistance(regionPixels, positions, swept);
                    const part = (pixels: Uint32Array) => ({
                        regionPixels: pixels.length,
                        moving: compare(moving, settled, pixels),
                        afterStop: afterStop.map(({ frames, picture }) => ({ frames, ...compare(picture, settled, pixels) })),
                    });
                    nearAndFar = { farMetres: FAR_METRES, near: part(near), far: part(far) };
                }
            }
            sampleResults.push({
                frame: sampleFrame,
                seconds: round(sampleSeconds, 4),
                pose: motionState(motion, sampleSeconds),
                whole,
                changedRegion: changed ?? { skipped: 'the camera moves, so the start pose shows another view' },
                afterStop: afterStop.map(({ frames, picture }) => ({
                    frames,
                    whole: compare(picture, settled, null),
                    changedRegion: regionPixels ? compare(picture, settled, regionPixels) : null,
                })),
                changedRegionNearAndFar: nearAndFar,
                settledLitShare: round(settled.litShare(), 4),
                stillNoiseFloor: floor,
            });
            const regionWords = changed ? ` region ${percent(changed.meanError)} px ${percent(changed.pixelError)} (changed ${percent(changed.changeFromStart)})` : '';
            sampleWords.push(`t${sampleSeconds.toFixed(2)} mean ${percent(whole.meanError)} px ${percent(whole.pixelError)} new ${percent(whole.newlyShown)}${regionWords}`);
            if (floorWords === '') floorWords = `floor mean ${percent(floor.meanError)} px ${percent(floor.pixelError)} new ${percent(floor.newlyShown)}`;
            log(`${motionCase.text} sample at ${sampleSeconds.toFixed(3)} s (frame ${sampleFrame}): ${sampleWords[sampleWords.length - 1]}`);
        }

        const irradiance = splitRc.irradiance;
        const upscaler = technique.giUpscaler;
        const gpuMs = passTimes.summary();
        const raysAFrame = splitRc.counters['rays a frame at most'] ?? null;

        splitRc.encode = encodeTechnique;
        // The target back as the scene had it (a model's nodes may outlive the scene in a loader's cache), and any prop let go.
        player.restore(motion, savedTarget);
        player.dispose();
        const sameTechnique = core.getTechnique('split-rc') === technique;
        const newErrors = core.gpuErrors.slice(errorsBefore);
        if (newErrors.length > 0) failures.push(`${motionCase.text}: device errors: ${newErrors.slice(0, 3).join(' | ')}`);
        if (technique.failed) failures.push(`${motionCase.text}: Split RC failed: ${technique.failed}`);
        if (!sameTechnique) failures.push(`${motionCase.text}: the Split RC technique was replaced during the run`);
        if (bad.nonFinite > 0 || bad.negative > 0) failures.push(`${motionCase.text}: the irradiance had ${bad.nonFinite} values not finite and ${bad.negative} negative over its readbacks`);
        if (consoleErrors.length > consoleErrorsBefore) failures.push(`${motionCase.text}: logged errors: ${consoleErrors.slice(consoleErrorsBefore, consoleErrorsBefore + 3).join(' | ')}`);

        results.push({
            case: motionCase.text,
            scene: manifest.id,
            motion: motion.id,
            target: motion.target,
            cameraMoves,
            seconds: round(motionSeconds, 4),
            motionFrames: totalFrames,
            // A camera motion places the camera itself from its first keyframe on; the bookmark then gives only the field of view.
            view: { bookmark: view.bookmark.name, chosenBy: view.chosenBy, placedByMotion: cameraMoves },
            irradianceSize: irradiance ? [irradiance.width, irradiance.height] : null,
            upscaler: upscale ? { preset: upscale, renderSize: upscaler ? [upscaler.renderWidth, upscaler.renderHeight] : null } : null,
            raysAFrame,
            decay: splitRc.solver?.history.decay ?? null,
            changeKeptRays: splitRc.solver?.history.changeKeptRays ?? null,
            // Over every sample's run: frames drawn in each phase, and those whose scene changes reached Split RC.
            framesByPhase: phaseFrames,
            framesWithChanges: changeFrames,
            hitGrid: splitRc.solver?.hitGrid?.settings ?? null,
            samples: sampleResults,
            flicker,
            gpuMs,
            deviceErrors: newErrors.length,
            badValues: bad,
        });
        const size = irradiance ? `${irradiance.width}x${irradiance.height}` : '?';
        summary.push(
            `${motionCase.text} (${motionSeconds} s, view ${view.bookmark.name} by ${view.chosenBy}, ${size}${upscale ? ` ${upscale}` : ''}): ${sampleWords.join('; ')}; ${floorWords}; ${gpuMs.medianTotal ?? '?'} ms GPU, ${raysAFrame ?? '?'} rays a frame`,
        );
        log(summary[summary.length - 1]);
    }
    data.results = results;
    // The runner keeps `data`, not the on-screen log, so the one line per case goes in it.
    data.summary = summary;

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
