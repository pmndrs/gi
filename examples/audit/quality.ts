import { DataUtils, type WebGPURenderer } from 'three/webgpu';

import { sphereProjection, type ReceiverInputs } from './receivers.ts';

export interface QualityRun {
    occluders?: ReceiverInputs;
    device: GPUDevice;
    renderer: WebGPURenderer;
    render(): void;
    move(frame: number, delta: number): void;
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

export const SWING_PERIOD = 80;

/** Use the same complete cycles for level, local changes and phase. */
export function measurementWindow(mode: 'step' | 'swing' | 'scene') {
    if (mode === 'swing') return { start: SWING_PERIOD, end: 3 * SWING_PERIOD };
    return mode === 'step' ? { start: 60, end: 120 } : { start: 0, end: 60 };
}

/** Run only after timing. In the box the center patch is entirely back wall, away from the lamp. */
export async function sampleQuality({ occluders, id, texture, device, renderer, power, render, move }: QualityRun, settle = false, movingFrom?: number) {
    const source = texture()!;
    const step = id === 'room';
    const swing = step && movingFrom !== undefined;
    const w = step ? Math.round(source.width / 10) : source.width;
    const h = step ? Math.round(source.height / 6) : source.height;
    const x = Math.floor((source.width - w) / 2),
        y = Math.floor((source.height - h) / 2);
    const bytesPerRow = Math.ceil((w * 8) / 256) * 256;
    const read = device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const stride = step ? 2 : 8;
    // A single union for the entire window keeps the same tile population
    // across frames, including when a light moves over a previously dark tile.
    const columns = Math.ceil(w / stride);
    const covered = occluders ? new Uint8Array(columns * Math.ceil(h / stride)) : undefined;
    const series: number[] = [];
    const frames: Float32Array[] = [];
    const { start, end } = measurementWindow(swing ? 'swing' : step ? 'step' : 'scene');
    const count = swing ? end : step ? 240 : 60;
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
                if (movingFrom !== undefined) move(movingFrom + index, 1 / 60);
                if (step && index === 0) power(10);
                if (step && !swing && index === 120) power(0);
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
                const projected = occluders && sphereProjection(occluders, w, h);
                const half = DataUtils.fromHalfFloat;
                for (let j = 0; j < h; j += stride)
                    for (let i = 0; i < w; i += stride) {
                        const at = (j * bytesPerRow) / 2 + i * 4;
                        const v = 0.2126 * half(data[at]) + 0.7152 * half(data[at + 1]) + 0.0722 * half(data[at + 2]);
                        if (covered && projected?.(i, j)) covered[k] = 1;
                        luma[k++] = v;
                        sum += v;
                    }
                read.unmap();
                if (!Number.isFinite(sum)) throw new Error('Non-finite irradiance');
                series.push(sum / k);
                if (index >= start && index < end) frames.push(luma);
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
        ...localChanges(frames, columns, covered),
        ...(swing
            ? tracking(series.slice(start, end), SWING_PERIOD)
            : step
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

/** Look for isolated flashes hidden by the whole-frame mean. A reversal
 * counts the smaller of two opposite changes in the same sample. Motion
 * can cause reversals too. Use matched trajectories when comparing runs. */
export function localChanges(frames: Float32Array[], columns: number, covered?: Uint8Array) {
    const block = 8;
    const across = Math.ceil(columns / block);
    const rows = Math.ceil(frames[0].length / columns);
    const tiles = new Float64Array(across * Math.ceil(rows / block));
    const counts = new Uint32Array(tiles.length);
    const changes: number[] = [];
    const reversals: number[] = [];
    const excluded = new Uint8Array(tiles.length);
    const receivers: number[] = [];
    let total = 0;
    for (let f = 1; f < frames.length - 1; f++) {
        const prev = frames[f - 1],
            cur = frames[f],
            next = frames[f + 1];
        tiles.fill(0);
        let diff = 0;
        for (let i = 0; i < cur.length; i++) {
            const a = cur[i] - prev[i],
                b = next[i] - cur[i];
            const tile = Math.floor(i / (columns * block)) * across + Math.floor((i % columns) / block);
            if (f === 1) {
                counts[tile]++;
                if (covered?.[i]) excluded[tile] = 1;
            }
            total += cur[i];
            diff += Math.abs(a);
            if (a * b < 0) tiles[tile] += Math.min(Math.abs(a), Math.abs(b));
        }
        changes.push(diff / cur.length);
        for (let t = 0; t < tiles.length; t++) {
            const reversal = tiles[t] / counts[t];
            reversals.push(reversal);
            if (covered && !excluded[t]) receivers.push(reversal);
        }
    }
    const mean = total / ((frames.length - 2) * frames[0].length);
    reversals.sort((a, b) => a - b);
    receivers.sort((a, b) => a - b);
    return {
        peakDelta: Math.max(...changes) / mean,
        p99Reversal: reversals[Math.ceil(reversals.length * 0.99) - 1] / mean,
        peakReversal: reversals[reversals.length - 1] / mean,
        ...(receivers.length ? {
            receiverTileFraction: receivers.length / reversals.length,
            receiverP99Reversal: receivers[Math.ceil(receivers.length * 0.99) - 1] / mean,
            receiverPeakReversal: receivers[receivers.length - 1] / mean,
        } : {}),
    };
}

/** Delay of the first harmonic. A symmetric trajectory places the
 * closest approach (brightest point) at phase zero. Skip the first cycle. */
export function tracking(series: number[], period: number) {
    let re = 0,
        im = 0;
    series.forEach((value, i) => {
        const angle = (2 * Math.PI * i) / period;
        re += value * Math.cos(angle);
        im += value * Math.sin(angle);
    });
    return { delayFrames: (Math.atan2(im, re) * period) / (2 * Math.PI), amplitude: (2 * Math.hypot(re, im)) / series.length };
}
