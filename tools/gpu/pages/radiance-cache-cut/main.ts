/**
 * pmndrs/gi#100 (sibling migration step F): the radiance cache's camera-cut detection
 * (`settings.cutDetection`, packages/cache/src/cut-detection.ts) on a real GPU.
 *
 * Two-room (from its manifest) at 640 × 360, for the detection on and off:
 *
 * 1. converge at the lit room's view;
 * 2. **a slow pan** (`PAN_FRAMES` frames, the target sliding a few centimetres a frame): a
 *    moving camera is not a cut;
 * 3. **a jump** to the dark room's view (another room, nothing in common on screen), then
 *    `AFTER_FRAMES` frames there. The reference is the raw interpolated irradiance averaged
 *    over the last `REFERENCE_FRAMES` (the new view, converged); per frame after the jump, the
 *    mean relative error of the denoised irradiance against it.
 *
 * Gates, with the detection on: no cut read during the pan; exactly one after the jump, acted
 * on (the screen history restarted) within `CUT_FRAMES_GATE` frames; no second one in the
 * frames after (the reset itself must not read as a cut); no NaN or negative values; no
 * device errors. Then queue the last dark frame and two lit frames without yielding.
 * The cut must still reset exactly once by frame three. With detection off: no detector runs (its counters are absent).
 *
 * Not gated, reported for both: the error curve after the jump. It is the measure of what the
 * old view's history leaves in the new one. Whether the picture is better is judged by eye in
 * the viewer (the compare panel's "Camera cuts" toggle, `rccut`).
 *
 * The page's screen (radiance-cache-probes/screen.ts) writes its depth into an `r32float`
 * texture, and the cache gets it as it is: since `@pmndrs/motion-vectors` 0.1.1 the detector
 * reads a float colour depth as well as a depth format (motion-vectors#17), so the cut must be
 * read from this depth. (Until 0.1.1 this page copied the depth into a `depth32float` texture
 * each frame, and a third run checked that an `r32float` depth was skipped.) The depth-format
 * path is what three's scene pass gives; the package checks the two give the same motion bit
 * for bit (its `check:depth-formats`).
 *
 * `node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --filter radiance-cache-cut --gpu nvidia`
 */

import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { halfBitsToFloat } from '../../../../packages/cache/src/capsaicin-math.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { describeScene, loadManifest, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { PAGE_COMPARE_VALUES, pageRadianceCache } from '../radiance-cache-probes/compare-env.ts';
import { readTexture } from '../radiance-cache-probes/readback.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

const WIDTH = 640;
const HEIGHT = 360;
const WARM_FRAMES = 60;
const CONVERGE_FRAMES = 60;
const PAN_FRAMES = 60;
/** How far the pan slides the camera's target each frame, in metres (about 0.5° a frame at this view). */
const PAN_STEP = 0.03;
const AFTER_FRAMES = 120;
const REFERENCE_FRAMES = 40;
/** The cut must be acted on within this many frames of the jump (the verdict is read back; cut-detection.ts says why it is late). */
const CUT_FRAMES_GATE = 3;
const DARK_FLOOR = 0.05;

const HALF_TABLE = Float32Array.from({ length: 65536 }, (_, bits) => halfBitsToFloat(bits));
async function readE(device: GPUDevice, texture: GPUTexture): Promise<Float32Array> {
    const bytes = await readTexture(device, texture, 8, WIDTH, HEIGHT);
    const words = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const e = new Float32Array(WIDTH * HEIGHT);
    for (let pixel = 0; pixel < e.length; pixel++) e[pixel] = (HALF_TABLE[words[pixel * 4]] + HALF_TABLE[words[pixel * 4 + 1]] + HALF_TABLE[words[pixel * 4 + 2]]) / 3;
    return e;
}

interface Run {
    /** Cuts the detector had read by the end of the pan (null with the detection off). */
    readonly cutsDuringPan: number | null;
    /** Frames after the jump at which the cut was acted on (resetScreenHistory ran); null if never, or with the detection off. */
    readonly cutActedAtFrame: number | null;
    /** Frames when the reverse cut actually reset history, with two frames in flight. */
    readonly queuedResets: number[];
    /** Cuts read by the end of the run, the jump's included (null with the detection off). */
    readonly cutsAtEnd: number | null;
    /** The detector's inconsistent share at the verdict that was the cut (null without one). */
    readonly cutShare: number | null;
    /** Mean relative error of the denoised irradiance against the new view's converged value, at frames after the jump. */
    readonly errorAtFrame: Record<number, number>;
    /** The same for the raw interpolated irradiance the denoiser reads. */
    readonly rawErrorAtFrame: Record<number, number>;
    readonly bad: number;
}

async function measure(device: GPUDevice, cutDetection: boolean): Promise<Run> {
    const manifest = loadManifest('two-room');
    const lit = manifest.cameras.find((entry) => entry.name === 'lit-room') ?? manifest.cameras[0];
    const dark = manifest.cameras.find((entry) => entry.name === 'dark-room-leak-view') ?? manifest.cameras[manifest.cameras.length - 1];
    let camera: PageCamera = { position: [...lit.position], target: [...lit.target], fovYDeg: lit.fovYDeg, near: 0.05, far: 1000 };
    const platform = new GIPlatformImpl(device, { label: 'radiance-cache-cut' });
    // The run's compare values (if any) over the defaults, then this run's detection (read at prepare).
    const technique = platform.addTechnique(pageRadianceCache({ cutDetection }));
    technique.settings.cutDetection = cutDetection;
    platform.setOutput(technique);
    await platform.prepare();
    describeScene(platform, manifest, {}, []);
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: 'radiance-cache-cut' });
        const input: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(camera, WIDTH, HEIGHT) };
        platform.encode(encoder, input);
        screen.encode(encoder, camera);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    const cuts = (): number | null => (cutDetection ? (technique.counters['camera cuts'] ?? 0) : null);
    try {
        frame();
        await platform.rays.whenBuilt();
        technique.resetHistory();
        for (let index = 0; index < WARM_FRAMES + CONVERGE_FRAMES; index++) {
            frame();
            if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
        }

        // 2: the pan. Every frame is awaited, so each verdict is back before the next frame asks.
        for (let index = 0; index < PAN_FRAMES; index++) {
            camera = { ...camera, target: [camera.target[0], camera.target[1], camera.target[2] + PAN_STEP] };
            frame();
            await device.queue.onSubmittedWorkDone();
        }
        // Two still frames, so the pan's last verdicts are read before the count is taken.
        for (let index = 0; index < 2; index++) {
            frame();
            await device.queue.onSubmittedWorkDone();
        }
        const cutsDuringPan = cuts();

        // 3: the jump.
        camera = { position: [...dark.position], target: [...dark.target], fovYDeg: dark.fovYDeg, near: 0.05, far: 1000 };
        // A counter goes up in the readback callback. The host consumes it only at the
        // start of an encode, possibly a frame later. Measure the reset itself.
        let step = 0;
        let resets: number[] = [];
        const reset = technique.resetScreenHistory.bind(technique);
        technique.resetScreenHistory = () => {
            resets.push(step);
            reset();
        };
        const denoisedFrames: Float32Array[] = [];
        const rawFrames: Float32Array[] = [];
        const rawSum = new Float64Array(WIDTH * HEIGHT);
        let cutShare: number | null = null;
        let bad = 0;
        let depth: Float32Array | null = null;
        for (let index = 0; index < AFTER_FRAMES; index++) {
            step = index + 1;
            frame();
            await device.queue.onSubmittedWorkDone();
            // The new view's surface mask, from its first frame's depth (the camera stays put from here).
            depth ??= new Float32Array((await readTexture(device, screen.screen.depth, 4, WIDTH, HEIGHT)).buffer);
            const read = cuts();
            if (cutShare === null && read !== null && cutsDuringPan !== null && read > cutsDuringPan) {
                cutShare = Number((technique.counters['cut inconsistent share (latest)'] ?? 0).toFixed(3));
            }
            const probes = technique.probes!;
            const denoised = await readE(device, probes.denoisedIrradiance!);
            const raw = await readE(device, probes.irradiance);
            denoisedFrames.push(denoised);
            rawFrames.push(raw);
            if (index >= AFTER_FRAMES - REFERENCE_FRAMES) for (let pixel = 0; pixel < raw.length; pixel++) rawSum[pixel] += raw[pixel];
            for (let pixel = 0; pixel < denoised.length; pixel++) if (depth[pixel] !== 1 && !(Number.isFinite(denoised[pixel]) && denoised[pixel] >= 0)) bad++;
        }
        const surfaceDepth = depth as Float32Array;
        const surface = (pixel: number): boolean => surfaceDepth[pixel] !== 1;
        const reference = Float64Array.from(rawSum, (sum) => sum / REFERENCE_FRAMES);
        let referenceSum = 0;
        let surfaceCount = 0;
        for (let pixel = 0; pixel < reference.length; pixel++) {
            if (!surface(pixel)) continue;
            referenceSum += reference[pixel];
            surfaceCount++;
        }
        const floor = (DARK_FLOOR * referenceSum) / Math.max(surfaceCount, 1);
        const errorsAt = (frames: Float32Array[]): Record<number, number> => {
            const at: Record<number, number> = {};
            for (const index of [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]) {
                const e = frames[index - 1];
                let sum = 0;
                for (let pixel = 0; pixel < e.length; pixel++) if (surface(pixel)) sum += Math.abs(e[pixel] - reference[pixel]) / Math.max(reference[pixel], floor);
                at[index] = Number((sum / Math.max(surfaceCount, 1)).toFixed(4));
            }
            return at;
        };
        const cutActedAtFrame = resets[0] ?? null;
        const cutsAtEnd = cuts();
        resets = [];
        if (cutDetection) {
            // Ask for the previous verdict, then queue a cut and a non-cut in the
            // same task. A single shared result would overwrite the cut here.
            step = 0;
            frame();
            camera = { position: [...lit.position], target: [...lit.target], fovYDeg: lit.fovYDeg, near: 0.05, far: 1000 };
            for (step = 1; step <= 8; step++) {
                frame();
                if (step >= 2) await device.queue.onSubmittedWorkDone();
            }
        }
        return { cutsDuringPan, cutActedAtFrame, cutsAtEnd, queuedResets: resets, cutShare, errorAtFrame: errorsAt(denoisedFrames), rawErrorAtFrame: errorsAt(rawFrames), bad };
    } finally {
        screen.dispose();
        platform.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const on = await measure(device, true);
    const off = await measure(device, false);
    const failures: string[] = [];
    if (on.cutsDuringPan !== 0) failures.push(`detection on: ${on.cutsDuringPan} cut(s) read during the slow pan, expected 0`);
    if (on.cutActedAtFrame === null) failures.push('detection on: the jump to the other room was never read as a cut');
    else if (on.cutActedAtFrame > CUT_FRAMES_GATE) failures.push(`detection on: the cut was acted on ${on.cutActedAtFrame} frames after the jump, gate ${CUT_FRAMES_GATE}`);
    if (on.cutsAtEnd !== null && on.cutsDuringPan !== null && on.cutsAtEnd - on.cutsDuringPan > 1) failures.push(`detection on: ${on.cutsAtEnd - on.cutsDuringPan} cuts after one jump (the reset read as a cut)`);
    if (on.queuedResets.length !== 1 || on.queuedResets[0] < 1 || on.queuedResets[0] > CUT_FRAMES_GATE) {
        failures.push(`queued jump: expected one reset by frame ${CUT_FRAMES_GATE}, got ${JSON.stringify(on.queuedResets)}`);
    }
    if (off.cutsAtEnd !== null) failures.push('detection off: the detector still ran');
    for (const [name, run] of [['detection on', on], ['detection off', off]] as const) if (run.bad > 0) failures.push(`${name}: ${run.bad} bad values`);
    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 && deviceErrors.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data: { width: WIDTH, height: HEIGHT, compare: PAGE_COMPARE_VALUES, cutFramesGate: CUT_FRAMES_GATE, depthFormat: 'r32float', runs: { 'detection on': on, 'detection off': off } },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
