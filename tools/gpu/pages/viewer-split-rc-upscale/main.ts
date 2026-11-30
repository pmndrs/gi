/**
 * SRC.5d: Split Radiance Cascades in the viewer under `@pmndrs/upscaler`, on
 * the viewer's own code (`ViewerCore` and its `split-rc` technique,
 * apps/viewer/src/techniques/split-rc-technique.ts), at each scene's first
 * bookmark, 1280 × 720. A page of its own, so viewer-split-rc stays quick.
 *
 * Per scene, Split RC runs natively first, then under each preset in turn,
 * then natively again. Judged:
 *
 * - no device error and nothing logged as an error from the first frame on,
 *   the technique never fails, and none of the warnings that say the wiring
 *   is wrong: the adapter's "the screen stage ran with no GI frame encoded"
 *   (the GI frame must run before the stage, every frame) and the
 *   upscaler's "cannot jitter" or "another node already jitters";
 * - under the upscaler the irradiance (what the composite reads) is the
 *   render size the upscaler reports, not the canvas size, and holds no NaN,
 *   infinite or negative value; natively, and after the upscaler is turned
 *   off again, it is the canvas size;
 * - the jitter that reaches the technique (`FrameCamera.jitter`, read where
 *   the platform hands the frame to `SplitRcTechnique.encodeScreen`) is set
 *   and non-zero on most frames and changes from frame to frame;
 * - **the world positions land where the depth was drawn.** For a few
 *   frames, Split RC's world-position texture is read back and every 8th
 *   pixel's position is projected with the camera's projection × view as
 *   they were when the screen stage ran: the projection that drew the depth,
 *   with the upscaler's jitter in it (three's view offset; the stage draws
 *   the pass just before, inside the same pipeline render). A position built
 *   with the right jitter lands on its pixel's centre whatever its depth
 *   (projection × its inverse); one built with no jitter misses by the
 *   jitter, one with the jitter's sign wrong by twice it, and one with last
 *   frame's jitter by the step between the two. Judged: the mean miss under
 *   MAX_MEAN_MISS_PX render pixels; the mean jitter in render pixels is
 *   recorded beside it, as what leaving it out would miss by. (Breaking it
 *   on purpose: the jitter's sign flipped, the jitter left out, or the GI
 *   frame run before `pipeline.render()` so it hands on last frame's jitter,
 *   each fails here. The picture against native below barely moves for a
 *   jitter left out, so it is no check of this.);
 * - GI on, GI only and GI off draw under the upscaler.
 *
 * Recorded, not judged:
 * - the picture as the canvas shows it, averaged over PICTURE_FRAMES frames,
 *   upscaled against native: the mean absolute difference of the display
 *   values (0 to 255) over every pixel and channel. Natively against itself
 *   (two runs of frames) is the floor that Split RC's own noise sets;
 * - each of Split RC's passes' GPU time (the stats box's, the median of
 *   TIMED_FRAMES frames) and its rays a frame at most, natively and at each
 *   preset; and the technique's status line.
 *
 * `VITE_SPLIT_RC_UPSCALE_SCENES` picks the scenes (default
 * `cornell-box,two-room`), `VITE_SPLIT_RC_UPSCALE_PRESETS` the presets
 * (default `quality,balanced,performance`).
 */

import { Matrix4, type PerspectiveCamera } from 'three';
import { reportGpuTest, summarizeAdapterInfo } from '../../client.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { ViewerCore, type ViewLayout } from '../../../../apps/viewer/src/core/viewer-core.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { defaultExposureEv } from '../../../../scenes/src/manifest.ts';
import type { GiMode } from '../../../../apps/viewer/src/scene/layers.ts';
import { SplitRcViewerTechnique } from '../../../../apps/viewer/src/techniques/split-rc-technique.ts';
import type { UpscaleQuality } from '../../../../apps/viewer/src/techniques/types.ts';
import type { SplitRcTechnique } from '../../../../packages/gi/src/radiance-cascades';

const WIDTH = 1280;
const HEIGHT = 720;
const env = import.meta.env as Record<string, unknown>;
const textFromEnv = (name: string): string | null => (typeof env[name] === 'string' && (env[name] as string).trim() !== '' ? (env[name] as string).trim() : null);
const SCENES = textFromEnv('VITE_SPLIT_RC_UPSCALE_SCENES')?.split(',').map((id) => id.trim()) ?? ['cornell-box', 'two-room'];
const PRESETS = (textFromEnv('VITE_SPLIT_RC_UPSCALE_PRESETS')?.split(',').map((id) => id.trim()) ?? ['quality', 'balanced', 'performance']) as UpscaleQuality[];
/** Frames Split RC runs natively before anything is measured: its light settles. */
const NATIVE_WARM_FRAMES = 120;
/** Frames under a new preset before it is measured: the upscaler's history fills and the solver's per-screen buffers are made again. */
const PRESET_WARM_FRAMES = 60;
/** Frames whose jitter is looked at. */
const JITTER_FRAMES = 16;
/** Frames whose world positions are read back and projected. */
const POSITION_FRAMES = 4;
/** Every this many pixels along each axis a world position is projected. */
const POSITION_STEP = 8;
/**
 * The largest mean miss, in render pixels, of a projected world position from
 * its pixel's centre. Float rounding gives about 1e-4; the upscaler's jitter
 * is about 0.35 pixels on average, so a missing or wrong jitter is far above.
 */
const MAX_MEAN_MISS_PX = 0.02;
/** Frames the picture is averaged over. */
const PICTURE_FRAMES = 32;
/** Frames whose pass times are read for the median. */
const TIMED_FRAMES = 40;
/** Frames drawn for each GI mode. */
const FRAMES_PER_VIEW = 8;
const START_TIMEOUT_MS = 600000;
/** Warnings that mean the wiring is wrong (see the file comment). */
const WIRING_WARNINGS = [/no GI frame encoded/, /cannot jitter the camera/, /already jitters the camera/];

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
const wiringWarnings: string[] = [];
const originalWarn = console.warn.bind(console);
console.warn = (...args: unknown[]) => {
    const message = args.map(String).join(' ');
    if (WIRING_WARNINGS.some((pattern) => pattern.test(message))) wiringWarnings.push(message);
    originalWarn(...args);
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

/** Sets the layout and draws until every technique on screen is ready. */
async function showReady(core: ViewerCore, layout: Partial<ViewLayout>): Promise<void> {
    core.setLayout(layout);
    const started = performance.now();
    while (core.preparing) {
        if (performance.now() - started > START_TIMEOUT_MS) throw new Error(`${core.loaded?.manifest.id}: the techniques on screen did not start in ${START_TIMEOUT_MS / 1000} s`);
        await core.pumpPrepare(50);
        await core.renderThroughLoop();
    }
}

/** What the platform handed Split RC in one screen stage, and the camera's matrices then. */
interface ScreenRecord {
    /** `FrameCamera.jitter` (NDC), or null for none. */
    readonly jitter: readonly [number, number] | null;
    readonly width: number;
    readonly height: number;
    /** The camera's projection × view while the stage ran: the projection that drew the depth, jitter included. */
    readonly viewProjection: readonly number[];
}

/**
 * Records every frame the platform hands Split RC (`encodeScreen`), on the
 * page's side only: the core technique is wrapped, nothing in the viewer
 * is changed for the check.
 */
function watchScreens(splitRc: SplitRcTechnique, camera: PerspectiveCamera): ScreenRecord[] {
    const records: ScreenRecord[] = [];
    const encodeScreen = splitRc.encodeScreen.bind(splitRc);
    splitRc.encodeScreen = (encoder, frame) => {
        const viewProjection = new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        const jitter = frame.camera.jitter;
        records.push({ jitter: jitter ? [jitter[0], jitter[1]] : null, width: frame.screen.width, height: frame.screen.height, viewProjection: [...viewProjection.elements] });
        encodeScreen(encoder, frame);
    };
    return records;
}

/** A jitter in NDC as render pixels (its length), at the screen's size. */
function jitterPixels(record: ScreenRecord): number {
    if (!record.jitter) return 0;
    return Math.hypot((record.jitter[0] * record.width) / 2, (record.jitter[1] * record.height) / 2);
}

/** The jitter over `frames` frames: how many had one that was not zero, how many differed from the frame before, and its mean size. */
async function jitterSeen(core: ViewerCore, records: ScreenRecord[], frames: number): Promise<{ frames: number; nonZero: number; changed: number; meanPx: number; firstNdc: (readonly [number, number] | null)[] }> {
    const start = records.length;
    await drawFrames(core, frames);
    const seen = records.slice(start);
    let nonZero = 0;
    let changed = 0;
    let sumPx = 0;
    seen.forEach((record, index) => {
        if (record.jitter && (record.jitter[0] !== 0 || record.jitter[1] !== 0)) nonZero++;
        const before = index > 0 ? seen[index - 1].jitter : null;
        if (index > 0 && JSON.stringify(before) !== JSON.stringify(record.jitter)) changed++;
        sumPx += jitterPixels(record);
    });
    return { frames: seen.length, nonZero, changed, meanPx: round(sumPx / Math.max(1, seen.length), 4), firstNdc: seen.slice(0, 4).map((record) => record.jitter) };
}

/**
 * How far Split RC's world positions, projected with the frame's camera, land
 * from their pixels' centres, in render pixels (file comment). Each frame is
 * drawn, then its positions are copied before the next frame can write them.
 */
async function positionMiss(core: ViewerCore, splitRc: SplitRcTechnique, records: ScreenRecord[], frames: number): Promise<{ meanPx: number; maxPx: number; jitterMeanPx: number; pixels: number; problems: string[] }> {
    let sum = 0;
    let max = 0;
    let pixels = 0;
    let jitterSum = 0;
    const problems: string[] = [];
    for (let frame = 0; frame < frames; frame++) {
        const before = records.length;
        await core.renderThroughLoop();
        if (records.length !== before + 1) problems.push(`the screen stage ran ${records.length - before} times in one frame`);
        const record = records[records.length - 1];
        const texture = splitRc.worldPositions;
        if (!texture || texture.width !== record.width || texture.height !== record.height) {
            problems.push(`no world positions of the screen's size ${record.width} x ${record.height}`);
            continue;
        }
        const bytes = await readTexture(core.device, texture, 16, texture.width, texture.height);
        const positions = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
        const m = record.viewProjection;
        jitterSum += jitterPixels(record);
        for (let y = POSITION_STEP >> 1; y < texture.height; y += POSITION_STEP) {
            for (let x = POSITION_STEP >> 1; x < texture.width; x += POSITION_STEP) {
                const index = (y * texture.width + x) * 4;
                // Alpha 0: nothing drawn there (the far plane).
                if (positions[index + 3] < 0.5) continue;
                const [px, py, pz] = [positions[index], positions[index + 1], positions[index + 2]];
                // Column-major projection × view times (px, py, pz, 1).
                const clipX = m[0] * px + m[4] * py + m[8] * pz + m[12];
                const clipY = m[1] * px + m[5] * py + m[9] * pz + m[13];
                const clipW = m[3] * px + m[7] * py + m[11] * pz + m[15];
                // NDC to pixels: x right, y up in NDC; row 0 at the top.
                const screenX = ((clipX / clipW + 1) / 2) * texture.width;
                const screenY = ((1 - clipY / clipW) / 2) * texture.height;
                const miss = Math.hypot(screenX - (x + 0.5), screenY - (y + 0.5));
                sum += miss;
                max = Math.max(max, miss);
                pixels++;
            }
        }
    }
    return { meanPx: round(sum / Math.max(1, pixels), 5), maxPx: round(max, 5), jitterMeanPx: round(jitterSum / frames, 4), pixels, problems };
}

/** The canvas as shown (display values, 0 to 255), averaged over `frames` frames, RGB. Read in the frame's own task, before the browser presents. */
async function averagePicture(core: ViewerCore, canvas: HTMLCanvasElement, frames: number): Promise<Float32Array> {
    const reader = document.createElement('canvas');
    reader.width = canvas.width;
    reader.height = canvas.height;
    const context = reader.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('no 2D context to read the canvas with');
    const sum = new Float32Array(canvas.width * canvas.height * 3);
    for (let frame = 0; frame < frames; frame++) {
        await core.renderThroughLoop();
        context.drawImage(canvas, 0, 0);
        const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
        for (let pixel = 0, out = 0; pixel < rgba.length; pixel += 4, out += 3) {
            sum[out] += rgba[pixel];
            sum[out + 1] += rgba[pixel + 1];
            sum[out + 2] += rgba[pixel + 2];
        }
    }
    for (let index = 0; index < sum.length; index++) sum[index] /= frames;
    return sum;
}

function meanAbsoluteDifference(a: Float32Array, b: Float32Array): number {
    let sum = 0;
    for (let index = 0; index < a.length; index++) sum += Math.abs(a[index] - b[index]);
    return round(sum / a.length, 3);
}

/** NaN, infinite and negative values in Split RC's irradiance, and its mean. */
async function scanIrradiance(device: GPUDevice, texture: GPUTexture): Promise<{ nonFinite: number; negative: number; meanRgb: number }> {
    const values = halves(await readTexture(device, texture, 8, texture.width, texture.height));
    let nonFinite = 0;
    let negative = 0;
    let sum = 0;
    for (let index = 0; index < values.length; index++) {
        const value = values[index];
        if (!Number.isFinite(value)) nonFinite++;
        else if (index % 4 !== 3) {
            if (value < 0) negative++;
            sum += value;
        }
    }
    return { nonFinite, negative, meanRgb: round(sum / ((values.length / 4) * 3), 5) };
}

/** Each of Split RC's passes' GPU time as the stats box gets it: the median over `frames` frames, and their sum. */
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
const data: Record<string, unknown> = { width: WIDTH, height: HEIGHT, presets: PRESETS };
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
    const manifests = loadAllManifests();
    const pixelRatio = core.renderer.getPixelRatio();
    const canvasSize = [Math.floor(WIDTH * pixelRatio), Math.floor(HEIGHT * pixelRatio)];

    for (const sceneId of SCENES) {
        const manifest = manifests.find((candidate) => candidate.id === sceneId);
        if (!manifest) throw new Error(`no manifest '${sceneId}'`);
        core.setUpscale(null);
        core.layout = { left: 'split-rc', right: null, giMode: 'on', split: 0.5 };
        await core.loadScene(manifest, () => {});
        core.setExposureEv(defaultExposureEv(manifest));
        const bookmark = manifest.cameras[0];
        core.camera.position.set(...bookmark.position);
        core.camera.fov = bookmark.fovYDeg;
        core.camera.lookAt(...bookmark.target);
        core.camera.updateProjectionMatrix();
        core.camera.updateMatrixWorld(true);
        const errorsBefore = core.gpuErrors.length;
        const deviceErrorsSoFar = (): number => core!.gpuErrors.length - errorsBefore;

        await showReady(core, { left: 'split-rc', right: null, giMode: 'on' });
        const technique = core.getTechnique('split-rc');
        if (!(technique instanceof SplitRcViewerTechnique)) throw new Error('the split-rc technique is not Split RC');
        const splitRc = technique.splitRc;
        if (technique.failed || !splitRc) {
            failures.push(`${sceneId}: Split RC failed: ${technique.failed}`);
            data[sceneId] = { failed: technique.failed };
            core.unloadScene();
            continue;
        }
        const records = watchScreens(splitRc, technique.camera);
        const irradianceSize = (): number[] | null => (splitRc.irradiance ? [splitRc.irradiance.width, splitRc.irradiance.height] : null);
        const raysAFrame = (): number => splitRc.counters['rays a frame at most'] ?? 0;

        // Natively: the picture, twice (the second is the noise floor), the positions and the pass times.
        await drawFrames(core, NATIVE_WARM_FRAMES);
        const nativeSize = irradianceSize();
        if (!nativeSize || nativeSize[0] !== canvasSize[0] || nativeSize[1] !== canvasSize[1]) failures.push(`${sceneId}: natively the irradiance is ${nativeSize?.join(' x ') ?? 'missing'}, not the canvas's ${canvasSize.join(' x ')}`);
        const nativePicture = await averagePicture(core, canvas, PICTURE_FRAMES);
        const nativeAgain = await averagePicture(core, canvas, PICTURE_FRAMES);
        const nativePositions = await positionMiss(core, splitRc, records, POSITION_FRAMES);
        const native = {
            irradiance: nativeSize,
            raysAFrame: raysAFrame(),
            noiseFloor: meanAbsoluteDifference(nativePicture, nativeAgain),
            positions: nativePositions,
            gpuPasses: await passTimes(core, technique, TIMED_FRAMES),
            status: core.statusLines(),
        };
        if (nativePositions.problems.length > 0 || !(nativePositions.meanPx < MAX_MEAN_MISS_PX)) failures.push(`${sceneId} native: world positions miss their pixels by ${nativePositions.meanPx} px on average (${nativePositions.problems.join('; ')})`);
        log(`${sceneId} native: irradiance ${nativeSize?.join(' x ')}, ${native.raysAFrame} rays a frame, passes ${native.gpuPasses.totalMs} ms, picture noise floor ${native.noiseFloor}, positions miss ${nativePositions.meanPx} px`);

        const presets: Record<string, unknown> = {};
        for (const preset of PRESETS) {
            const what = `${sceneId} ${preset}`;
            core.setUpscale({ quality: preset });
            await drawFrames(core, PRESET_WARM_FRAMES);
            const upscaler = technique.giUpscaler;
            const renderSize = upscaler ? [upscaler.renderWidth, upscaler.renderHeight] : null;
            const size = irradianceSize();
            if (!renderSize) failures.push(`${what}: no upscaler on the pipeline with GI`);
            else if (!size || size[0] !== renderSize[0] || size[1] !== renderSize[1]) failures.push(`${what}: the irradiance is ${size?.join(' x ') ?? 'missing'}, not the upscaler's render size ${renderSize.join(' x ')}`);
            else if (preset !== 'native-aa' && size[0] === canvasSize[0] && size[1] === canvasSize[1]) failures.push(`${what}: the irradiance is the canvas's size`);
            if (splitRc.irradiance) {
                const scan = await scanIrradiance(core.device, splitRc.irradiance);
                if (scan.nonFinite > 0 || scan.negative > 0) failures.push(`${what}: the irradiance has ${scan.nonFinite} values not finite and ${scan.negative} negative`);
                if (!(scan.meanRgb > 0)) failures.push(`${what}: no irradiance anywhere`);
            }

            const jitter = await jitterSeen(core, records, JITTER_FRAMES);
            // Most frames: the Halton sequence can put one axis at 0, never both for long.
            if (jitter.frames !== JITTER_FRAMES) failures.push(`${what}: ${jitter.frames} screen stages in ${JITTER_FRAMES} frames`);
            if (jitter.nonZero < JITTER_FRAMES - 2) failures.push(`${what}: the jitter reaching Split RC was set and not zero in only ${jitter.nonZero} of ${jitter.frames} frames`);
            if (jitter.changed < jitter.frames - 2) failures.push(`${what}: the jitter changed in only ${jitter.changed} of ${jitter.frames - 1} frames`);

            const positions = await positionMiss(core, splitRc, records, POSITION_FRAMES);
            if (positions.problems.length > 0) failures.push(`${what}: ${positions.problems.join('; ')}`);
            if (!(positions.meanPx < MAX_MEAN_MISS_PX)) failures.push(`${what}: world positions miss their pixels by ${positions.meanPx} render px on average (most ${positions.maxPx}; the jitter is ${positions.jitterMeanPx} px on average): they are not where the depth was drawn`);

            const picture = await averagePicture(core, canvas, PICTURE_FRAMES);
            const againstNative = meanAbsoluteDifference(picture, nativePicture);
            const gpuPasses = await passTimes(core, technique, TIMED_FRAMES);
            const status = core.statusLines();

            const views: string[] = [];
            for (const mode of ['only', 'off', 'on'] as GiMode[]) {
                core.setLayout({ giMode: mode });
                await drawFrames(core, FRAMES_PER_VIEW);
                views.push(`gi ${mode} (device errors so far ${deviceErrorsSoFar()})`);
            }
            presets[preset] = { renderSize, irradiance: size, raysAFrame: raysAFrame(), jitter, positions, againstNative, gpuPasses, status, views };
            log(`${what}: render ${renderSize?.join(' x ')}, irradiance ${size?.join(' x ')}, ${raysAFrame()} rays a frame, passes ${gpuPasses.totalMs} ms, jitter ${jitter.meanPx} px (${jitter.nonZero}/${jitter.frames} set), positions miss ${positions.meanPx} px, picture against native ${againstNative}`);
        }

        // The upscaler off again: back to the canvas's size.
        core.setUpscale(null);
        await drawFrames(core, FRAMES_PER_VIEW);
        const offAgain = irradianceSize();
        if (!offAgain || offAgain[0] !== canvasSize[0] || offAgain[1] !== canvasSize[1]) failures.push(`${sceneId}: with the upscaler off again the irradiance is ${offAgain?.join(' x ') ?? 'missing'}, not the canvas's ${canvasSize.join(' x ')}`);
        const offPositions = await positionMiss(core, splitRc, records, 1);
        if (!(offPositions.meanPx < MAX_MEAN_MISS_PX)) failures.push(`${sceneId}: with the upscaler off again world positions miss their pixels by ${offPositions.meanPx} px`);

        const newErrors = core.gpuErrors.slice(errorsBefore);
        if (newErrors.length > 0) failures.push(`${sceneId}: device errors: ${newErrors.slice(0, 3).join(' | ')}`);
        if (technique.failed) failures.push(`${sceneId}: Split RC failed: ${technique.failed}`);
        data[sceneId] = { native, presets, offAgain: { irradiance: offAgain, positions: offPositions }, gpuErrors: newErrors.length };
        core.unloadScene();
    }
    data.wiringWarnings = wiringWarnings;
    if (wiringWarnings.length > 0) failures.push(`wiring warnings: ${wiringWarnings.slice(0, 3).join(' | ')}`);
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
