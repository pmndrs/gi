import { DataUtils, type WebGPURenderer } from 'three/webgpu';

export interface QualityRun {
    device: GPUDevice;
    renderer: WebGPURenderer;
    render(): void;
    power(value: number): void;
    texture(): GPUTexture | null | undefined;
    id: string;
}

const average = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

/** Five consecutive frames over the threshold. A miss is reported as null. */
export function response(values: number[], threshold: number, rising: boolean) {
    for (let i = 0; i + 5 <= values.length; i++) {
        if (values.slice(i, i + 5).every((v) => (rising ? v >= threshold : v <= threshold))) return i + 1;
    }
    return null;
}

/** Pixelwise temporal noise in linear irradiance, normalized by mean light. */
export function stability(frames: Float32Array[]) {
    const n = frames.length;
    const size = frames[0].length;
    let sum = 0,
        variance = 0,
        delta = 0;
    for (let p = 0; p < size; p++) {
        let level = 0;
        for (const frame of frames) level += frame[p] / n;
        sum += level;
        for (let f = 0; f < n; f++) {
            variance += (frames[f][p] - level) ** 2 / n;
            if (f) delta += Math.abs(frames[f][p] - frames[f - 1][p]) / (n - 1);
        }
    }
    if (!Number.isFinite(sum) || sum <= 0) throw new Error('Non-finite or dark irradiance sample');
    return { mean: sum / size, relativeRms: Math.sqrt(variance / size) / (sum / size), relativeDelta: delta / sum };
}

/** Run only after timing. In the box the center patch is entirely back wall, away from the lamp. */
export async function sampleQuality({ id, texture, device, renderer, power, render }: QualityRun, settle = false) {
    const source = texture()!;
    const step = id === 'room';
    const w = step ? Math.round(source.width / 10) : source.width;
    const h = step ? Math.round(source.height / 6) : source.height;
    const x = Math.floor((source.width - w) / 2),
        y = Math.floor((source.height - h) / 2);
    const bytesPerRow = Math.ceil((w * 8) / 256) * 256;
    const read = device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const stride = step ? 2 : 8;
    const series: number[] = [];
    const frames: Float32Array[] = [];
    const count = step ? 240 : 60;
    // Let motion history age out before testing a stationary image.
    let remaining = settle && !step ? 120 : 0;
    let busy = false;
    try {
        await new Promise<void>((resolve, reject) => {
            async function draw() {
                if (busy) return;
                if (remaining > 0) {
                    remaining--;
                    render();
                    return;
                }
                busy = true;
                const index = series.length;
                if (step && index === 0) power(10);
                if (step && index === 120) power(0);
                render();
                const target = texture()!;
                if (target.format !== 'rgba16float') throw new Error(target.format);
                const enc = device.createCommandEncoder();
                enc.copyTextureToBuffer({ texture: target, origin: [x, y] }, { buffer: read, bytesPerRow }, [w, h]);
                device.queue.submit([enc.finish()]);
                await read.mapAsync(GPUMapMode.READ);
                const data = new Uint16Array(read.getMappedRange());
                const luma = new Float32Array(Math.ceil(w / stride) * Math.ceil(h / stride));
                let k = 0,
                    sum = 0;
                const half = DataUtils.fromHalfFloat;
                for (let j = 0; j < h; j += stride)
                    for (let i = 0; i < w; i += stride) {
                        const at = (j * bytesPerRow) / 2 + i * 4;
                        const v = 0.2126 * half(data[at]) + 0.7152 * half(data[at + 1]) + 0.0722 * half(data[at + 2]);
                        luma[k++] = v;
                        sum += v;
                    }
                read.unmap();
                if (!Number.isFinite(sum)) throw new Error('Non-finite irradiance');
                series.push(sum / k);
                if (!step || (index >= 60 && index < 120)) frames.push(luma);
                if (series.length === count) resolve();
                busy = false;
            }
            renderer.setAnimationLoop(() => {
                void draw().catch(reject);
            });
        });
    } finally {
        renderer.setAnimationLoop(null);
        read.destroy();
    }
    const high = step ? average(series.slice(90, 120)) : 0;
    const summary = {
        ...stability(frames),
        ...(step
            ? {
                  plateau: high,
                  rise90: response(series.slice(0, 120), 0.9 * high, true),
                  fall10: response(series.slice(120), 0.1 * high, false),
                  tail30: series[149] / high,
              }
            : {}),
    };
    return { summary, series };
}
