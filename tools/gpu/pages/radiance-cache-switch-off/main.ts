/**
 * The radiance cache's lag after a light is switched off (TASKS: "the lag every variant shares",
 * P6.5). Dark-room (from its manifest) at 640 × 360 from its first bookmark, camera still,
 * the flashlight on where the camera stands; the ceiling lamp is switched off
 * (`SceneApi.updateLight`, intensity 0, as the three adapter does for `visible = false`), then
 * on again.
 *
 * Each frame after a switch it reads back every stage that keeps history and takes its mean
 * luminance:
 *
 * - `rays`: this frame's probe rays' radiance (the world cache's values at the hits, and short
 *   rays' own light): the input the screen probes blend, so the world cache's pace;
 * - `atlas`: the probe atlas after the blend (the screen probes' running means, register D46);
 * - `filtered`: the probe filter's output (RC4.2; spatial, history only with `probeFilterHistory`);
 * - `raw`: the interpolated irradiance (the SH projection and interpolation, no history);
 * - `denoised`: the GI denoiser's output (RC4.3), what the composite reads.
 *
 * Runs: both of P6.5b's toggles off (the defaults before 2026-11-29); each alone (`probeChangeResetAll`, the screen probes'
 * change reset reaching the reprojected and cached history; `cellChangeResetIndirect: 'replace'`,
 * the world cache's second bounce replaced after a change); both (the defaults); and the world cache's own pace
 * (`probeHistory` off, the screen probes keeping nothing, with the second bounce replaced).
 * `VITE_RC_COMPARE` sets every run's other settings (each run sets both toggles itself).
 *
 * Per stage and switch: frames to settle by C4's rule (within 5% of the final value, here the
 * mean of the last `FINAL_FRAMES`, held to the end), frames to come within 5% of the step, the
 * share of the step left at a few frames, and the noise of the final frames (its standard
 * deviation over the final value: above 5%, C4's rule can't settle at all). C4's rule is about
 * 15 times stricter on a switch-off than on a switch-on here (the flashlight's light left is
 * about 6% of the lamp's), so the lag is read on the step.
 *
 * What it found (DECISIONS 2026-11-29): with both off the world cache follows in a few frames
 * and the screen probes hold the light (the atlas still has 69% of the step at frame 8, 28% at
 * 32): about one probe tile in four blends a frame and the others are only reprojected, which
 * D46's change reset never reached. Gates: with both toggles on, the denoised irradiance comes
 * within 5% of the step after the switch-off within `SWITCH_OFF_GATE` frames (the world cache's
 * own pace is about 17, both off 87), and no slower than both off after the switch-on;
 * every mean finite; no device errors.
 *
 * **Quick and full forms** (2026-12-12, `tools/gpu/page-form.ts`): the five runs took 3 minutes
 * on the RTX 3060 Laptop. By default the page runs the two the gates read (both toggles on, both
 * off), each with its full converge and after-switch frames; `VITE_RC_SWITCH_OFF_FULL=1` (or
 * `VITE_GPU_FULL=1`) adds each toggle alone and the world cache alone, which are recorded only.
 *
 * `node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --filter radiance-cache-switch-off --gpu nvidia`
 */

import type { LightHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { halfBitsToFloat } from '../../../../packages/cache/src/capsaicin-math.ts';
import type { RadianceCacheSettings } from '../../../../packages/cache/src/settings.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { pageForm } from '../../page-form.ts';
import { describeScene, loadManifest, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { PAGE_COMPARE_VALUES, pageRadianceCache } from '../radiance-cache-probes/compare-env.ts';
import { readTexture } from '../radiance-cache-probes/readback.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

const WIDTH = 640;
const HEIGHT = 360;
const CONVERGE_FRAMES = 240;
const AFTER_FRAMES = 360;
const FINAL_FRAMES = 60;
const TOLERANCE = 0.05;
const AT_FRAMES = [1, 2, 4, 8, 16, 32, 64, 128, 256] as const;
/** Frames the denoised irradiance may take to come within 5% of the step after the switch-off, both toggles on (measured 35). */
const SWITCH_OFF_GATE = 40;
/** The run the gates read, and the run they compare it with. */
const GATED_RUN = 'both toggles';
const BASELINE_RUN = 'both off';
let badValues = 0;

const HALF_TABLE = Float32Array.from({ length: 65536 }, (_, bits) => halfBitsToFloat(bits));

/** Mean luminance of an rgba16float texture's finite texels (a negative alpha, a backup fill, counts too). */
async function meanLuminance(device: GPUDevice, texture: GPUTexture): Promise<number> {
    const bytes = await readTexture(device, texture, 8, texture.width, texture.height);
    const words = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    let sum = 0;
    let count = 0;
    for (let texel = 0; texel < words.length; texel += 4) {
        const y = 0.2126 * HALF_TABLE[words[texel]] + 0.7152 * HALF_TABLE[words[texel + 1]] + 0.0722 * HALF_TABLE[words[texel + 2]];
        if (!Number.isFinite(y)) continue;
        sum += y;
        count++;
    }
    return sum / Math.max(count, 1);
}

/** Mean luminance of this frame's probe rays' radiance (the first `count` × 64 results, four halves each). */
async function meanRayLuminance(device: GPUDevice, probeSpawn: GPUBuffer, results: GPUBufferBinding): Promise<number> {
    const read = async (buffer: GPUBuffer, offset: number, size: number): Promise<ArrayBuffer> => {
        const staging = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, offset, staging, 0, size);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const copy = staging.getMappedRange().slice(0);
        staging.unmap();
        staging.destroy();
        return copy;
    };
    const probes = new Uint32Array(await read(probeSpawn, 0, 4))[0];
    const rays = Math.min(probes * 64, Math.floor((results.size ?? 0) / 8));
    if (rays === 0) return 0;
    const words = new Uint16Array(await read(results.buffer, results.offset ?? 0, rays * 8));
    let sum = 0;
    let count = 0;
    for (let ray = 0; ray < rays; ray++) {
        const y = 0.2126 * HALF_TABLE[words[ray * 4]] + 0.7152 * HALF_TABLE[words[ray * 4 + 1]] + 0.0722 * HALF_TABLE[words[ray * 4 + 2]];
        if (!Number.isFinite(y)) continue;
        sum += y;
        count++;
    }
    return sum / Math.max(count, 1);
}

const STAGES = ['rays', 'atlas', 'filtered', 'raw', 'denoised'] as const;
type Stage = (typeof STAGES)[number];

interface Settle {
    readonly before: number;
    readonly final: number;
    /** C4's rule: frames until within 5% of the final value, held to the end (null: never). */
    readonly framesRel: number | null;
    /** Frames until within 5% of the step (before − final), held to the end. */
    readonly framesStep: number | null;
    /** (value − final) / (before − final) at a few frames after the switch. */
    readonly leftAt: Record<number, number>;
    /** The final frames' standard deviation over the final value. */
    readonly finalNoise: number;
}

function settle(before: number, values: readonly number[]): Settle {
    const tail = values.slice(-FINAL_FRAMES);
    const final = tail.reduce((a, b) => a + b, 0) / tail.length;
    const noise = Math.sqrt(tail.reduce((a, b) => a + (b - final) ** 2, 0) / tail.length) / Math.max(Math.abs(final), 1e-9);
    const step = before - final;
    const held = (band: number): number | null => {
        let first = values.length;
        for (let index = values.length - 1; index >= 0; index--) {
            if (Math.abs(values[index] - final) > band) break;
            first = index;
        }
        return first < values.length - FINAL_FRAMES ? first + 1 : null;
    };
    const leftAt: Record<number, number> = {};
    for (const at of AT_FRAMES) leftAt[at] = Number(((values[at - 1] - final) / step).toFixed(3));
    return {
        before: Number(before.toPrecision(4)),
        final: Number(final.toPrecision(4)),
        framesRel: held(TOLERANCE * Math.abs(final)),
        framesStep: held(TOLERANCE * Math.abs(step)),
        leftAt,
        finalNoise: Number(noise.toFixed(4)),
    };
}

type Run = Record<'off' | 'on', Partial<Record<Stage, Settle>>>;

async function measure(device: GPUDevice, settings: Partial<RadianceCacheSettings>): Promise<Run> {
    const manifest = loadManifest('dark-room');
    const bookmark = manifest.cameras[0];
    const camera: PageCamera = { position: [...bookmark.position], target: [...bookmark.target], fovYDeg: bookmark.fovYDeg, near: 0.05, far: 1000 };
    const platform = new GIPlatformImpl(device, { label: 'radiance-cache-switch-off' });
    const technique = platform.addTechnique(pageRadianceCache());
    Object.assign(technique.settings, settings);
    platform.setOutput(technique);
    await platform.prepare();
    const lights: LightHandle[] = [];
    describeScene(platform, manifest, {}, lights);
    const lamp = lights[0];
    const lampIntensity = manifest.lights[0].intensity;
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: 'radiance-cache-switch-off' });
        const input: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(camera, WIDTH, HEIGHT) };
        platform.encode(encoder, input);
        screen.encode(encoder, camera);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    const read = async (): Promise<Partial<Record<Stage, number>>> => {
        const probes = technique.probes!;
        const textures: Record<Exclude<Stage, 'rays'>, GPUTexture | null> = { atlas: probes.probeAtlas, filtered: probes.filteredAtlas, raw: probes.irradiance, denoised: probes.denoisedIrradiance };
        const out: Partial<Record<Stage, number>> = { rays: await meanRayLuminance(device, probes.probeSpawn, probes.rayScratch.rayResults) };
        for (const stage of STAGES) {
            if (stage === 'rays') continue;
            const texture = textures[stage];
            if (texture) out[stage] = await meanLuminance(device, texture);
        }
        return out;
    };
    const after = async (): Promise<Partial<Record<Stage, Settle>>> => {
        const before = await read();
        const series: Partial<Record<Stage, number[]>> = {};
        for (let index = 0; index < AFTER_FRAMES; index++) {
            frame();
            await device.queue.onSubmittedWorkDone();
            const values = await read();
            for (const stage of STAGES) {
                const value = values[stage];
                if (value === undefined) continue;
                if (!Number.isFinite(value) || value < 0) badValues++;
                (series[stage] ??= []).push(value);
            }
        }
        const out: Partial<Record<Stage, Settle>> = {};
        for (const stage of STAGES) if (series[stage] && before[stage] !== undefined) out[stage] = settle(before[stage], series[stage]);
        return out;
    };
    try {
        frame();
        await platform.rays.whenBuilt();
        technique.resetHistory();
        for (let index = 0; index < CONVERGE_FRAMES; index++) {
            frame();
            if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
        }
        await device.queue.onSubmittedWorkDone();
        platform.scene.updateLight(lamp, { intensity: 0 });
        const off = await after();
        platform.scene.updateLight(lamp, { intensity: lampIntensity });
        const on = await after();
        return { off, on };
    } finally {
        screen.dispose();
        platform.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

/** The runs: both toggles off, each, both (the defaults), then with stages taken out. */
const RUNS: Record<string, Partial<RadianceCacheSettings>> = {
    // Both toggles off, set here so `VITE_RC_COMPARE` can't turn them on in the run the gate
    // compares with.
    [BASELINE_RUN]: { probeChangeResetAll: false, cellChangeResetIndirect: 'one-sample' },
    'probe reset all': { probeChangeResetAll: true, cellChangeResetIndirect: 'one-sample' },
    'indirect replace': { probeChangeResetAll: false, cellChangeResetIndirect: 'replace' },
    [GATED_RUN]: { probeChangeResetAll: true, cellChangeResetIndirect: 'replace' },
    // The world cache's own pace: the screen probes keep no history.
    'world cache alone': { probeHistory: false, cellChangeResetIndirect: 'replace' },
};

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const runs: Record<string, Run> = {};
    // The quick form runs only the two runs the gates read (see the file's comment).
    const form = pageForm('VITE_RC_SWITCH_OFF_FULL');
    for (const [name, settings] of Object.entries(RUNS)) {
        if (form === 'full' || name === GATED_RUN || name === BASELINE_RUN) runs[name] = await measure(device, settings);
    }
    await drainDevice(device);
    const failures: string[] = [];
    if (badValues > 0) failures.push(`${badValues} stage means not finite or negative`);
    const gatedOff = runs[GATED_RUN].off.denoised?.framesStep ?? null;
    if (gatedOff === null || gatedOff > SWITCH_OFF_GATE) failures.push(`${GATED_RUN}: the denoised irradiance took ${gatedOff ?? 'more than the window'} frames to come within 5% of the step after the switch-off, gate ${SWITCH_OFF_GATE}`);
    const gatedOn = runs[GATED_RUN].on.denoised?.framesStep ?? null;
    const baselineOn = runs[BASELINE_RUN].on.denoised?.framesStep ?? null;
    if (gatedOn === null || (baselineOn !== null && gatedOn > baselineOn)) failures.push(`${GATED_RUN}: ${gatedOn ?? 'never'} frames after the switch-on, ${BASELINE_RUN} ${baselineOn ?? 'never'}`);
    reportGpuTest({
        status: failures.length === 0 && deviceErrors.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data: { form, width: WIDTH, height: HEIGHT, compare: PAGE_COMPARE_VALUES, gate: { run: GATED_RUN, switchOffFrames: SWITCH_OFF_GATE }, runs },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
