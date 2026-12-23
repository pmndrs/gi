import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { halfBitsToFloat } from '../../../../packages/cache/src/capsaicin-math.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { describeScene, loadManifest, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { pageRadianceCache } from '../radiance-cache-probes/compare-env.ts';
import { readTexture } from '../radiance-cache-probes/readback.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

const WIDTH = 640;
const HEIGHT = 360;

const HALF_TABLE = Float32Array.from({ length: 65536 }, (_, bits) => halfBitsToFloat(bits));
async function readE(device: GPUDevice, texture: GPUTexture): Promise<Float32Array> {
    const bytes = await readTexture(device, texture, 8, WIDTH, HEIGHT);
    const words = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const e = new Float32Array(WIDTH * HEIGHT);
    for (let pixel = 0; pixel < e.length; pixel++)
        e[pixel] = (HALF_TABLE[words[pixel * 4]] + HALF_TABLE[words[pixel * 4 + 1]] + HALF_TABLE[words[pixel * 4 + 2]]) / 3;
    return e;
}

// Identical depth and normals on both sides of each transition. Black albedo
// makes the combined image equal to the host light, independent of probe noise.
async function measure(device: GPUDevice) {
    const manifest = loadManifest('two-room');
    const lit = manifest.cameras.find((entry) => entry.name === 'lit-room') ?? manifest.cameras[0];
    const camera: PageCamera = { position: [...lit.position], target: [...lit.target], fovYDeg: lit.fovYDeg, near: 0.05, far: 1000 };
    const platform = new GIPlatformImpl(device, { label: 'light-history' });
    const technique = platform.addTechnique(
        pageRadianceCache({ ssgi: true, ssgiViewRadius: 3, ssgiSliceCount: 2, ssgiStepCount: 6, worldCache: 'gi1-hash-grid' }),
    );
    platform.setOutput(technique);
    await platform.prepare();
    describeScene(platform, manifest, {}, []);
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    const constant = (value: number) => {
        const texture = device.createTexture({
            size: [WIDTH, HEIGHT],
            format: 'rgba16float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        const encoder = device.createCommandEncoder();
        encoder
            .beginRenderPass({
                colorAttachments: [{ view: texture.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [value, value, value, 1] }],
            })
            .end();
        device.queue.submit([encoder.finish()]);
        return texture;
    };
    const dark = constant(0),
        bright = constant(4);
    const frame = async (light: GPUTexture | null, skip = false, warmup = false) => {
        const encoder = device.createCommandEncoder();
        const input: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(camera, WIDTH, HEIGHT) };
        platform.encode(encoder, input);
        if (!skip) {
            screen.encode(encoder, camera);
            const host = { ...screen.screen, albedo: dark, lighting: light ?? undefined };
            platform.encodeScreen(encoder, host);
        }
        device.queue.submit([encoder.finish()]);
        if (skip || warmup) return 0;
        const field = technique.probes?.occlusion?.nearField;
        if (!field) throw new Error('Expected near-field texture');
        const values = await readE(device, field);
        let energy = 0;
        for (const x of values) {
            if (!Number.isFinite(x)) throw new Error('Nonfinite near-field light');
            energy += Math.abs(x);
        }
        return energy / values.length;
    };
    try {
        await frame(dark, false, true);
        await platform.rays.whenBuilt();
        technique.resetHistory();
        const cold = await frame(bright);
        const warm = await frame(bright);
        technique.resetHistory();
        const reset = await frame(dark);
        await frame(bright);
        await frame(bright);
        await frame(null, true);
        const gap = await frame(dark);
        await frame(bright);
        await frame(bright);
        technique.resetHistory();
        let rejectedMissingHost = false;
        try {
            await frame(null);
        } catch (error) {
            if (!(error instanceof Error && error.message.includes("reads the screen's lighting"))) throw error;
            rejectedMissingHost = true;
        }
        return { cold, warm, reset, gap, rejectedMissingHost };
    } finally {
        await device.queue.onSubmittedWorkDone();
        bright.destroy();
        dark.destroy();
        screen.dispose();
        platform.dispose();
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
    const data = await measure(device);
    const failures: string[] = [];
    if (!(data.cold > 0.001 && data.warm > 0.001)) failures.push('Cold or warm light missing');
    if (data.reset !== 0 || data.gap !== 0) failures.push('Stale light after reset or gap');
    if (!data.rejectedMissingHost) failures.push('Required host lighting was absent and accepted');
    await drainDevice(device);
    reportGpuTest({
        status: failures.length || deviceErrors.length ? 'fail' : 'pass',
        message: failures.length ? failures.join(' | ') : undefined,
        data,
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
