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
    comparison?: () => GPUTexture | undefined;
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
export async function sampleQuality({ occluders, id, texture, comparison, device, renderer, power, render, move }: QualityRun, settle = false, movingFrom?: number, spikes = false, digest = false) {
    const source = texture()!;
    const step = id === 'room';
    const swing = step && movingFrom !== undefined;
    const w = step ? Math.round(source.width / 10) : source.width;
    const h = step ? Math.round(source.height / 6) : source.height;
    const x = Math.floor((source.width - w) / 2),
        y = Math.floor((source.height - h) / 2);
    const bytesPerRow = Math.ceil((w * 8) / 256) * 256;
    // Optional display readback belongs exclusively to the post-timing motion pass.
    // Copy the current canvas before yielding, while the WebGPU frame is still available.
    const screen = spikes ? document.createElement('canvas') : null;
    if (screen) {
        screen.width = w;
        screen.height = h;
    }
    const context = screen?.getContext('2d', { willReadFrequently: true });
    if (spikes && (!context || step || movingFrom === undefined || renderer.domElement.width !== w || renderer.domElement.height !== h))
        throw new Error('Spike capture needs a moving full-size scene with a matching canvas');
    // Keep color at known trouble spots. On colored cloth, luma alone
    // can hide an abrupt change in one channel of incoming light.
    const traces = spikes && w === 1920 && h === 1080
        ? [[1128, 400], [784, 464], [784, 488], [1072, 688], [1224, 792], [1096, 768], [1096, 776], [1056, 656], [1184, 408]].map(([x, y]) => ({
            x, y, linear: [] as number[][], display: [] as number[][],
        }))
        : [];
    const display: Float32Array[] = [];
    const hashes: string[] = [];
    const masks: Uint8Array[] = [];
    const check = comparison ? { pixels: 0, different: 0, first: null as null | { frame: number; x: number; y: number } } : undefined;
    const bytes = bytesPerRow * h;
    const read = device.createBuffer({ size: comparison ? 2 * bytes : bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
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
                if (comparison) {
                    const other = comparison();
                    if (!other || other.format !== target.format || other.width !== target.width || other.height !== target.height)
                        throw new Error('Expected paired emitter outputs with the same format and dimensions');
                    enc.copyTextureToBuffer({ texture: other, origin: [x, y] }, { buffer: read, offset: bytes, bytesPerRow }, [w, h]);
                }
                device.queue.submit([enc.finish()]);
                context?.drawImage(renderer.domElement, 0, 0);
                const rgb = context?.getImageData(0, 0, w, h).data;
                await read.mapAsync(GPUMapMode.READ);
                const mapped = read.getMappedRange();
                const data = new Uint16Array(mapped, 0, bytes / 2);
                if (check) {
                    const words = new Uint32Array(mapped);
                    const offset = bytes / 4;
                    for (let row = 0; row < h; row++) for (let col = 0; col < w; col++) {
                        const i = row * bytesPerRow / 4 + col * 2;
                        if (words[i] !== words[i + offset] || words[i + 1] !== words[i + 1 + offset]) {
                            check.first ??= { frame: (movingFrom ?? 0) + index, x: x + col, y: y + row };
                            check.different++;
                        }
                    }
                    check.pixels += w * h;
                }
                const luma = new Float32Array(Math.ceil(w / stride) * Math.ceil(h / stride));
                let k = 0,
                    sum = 0;
                const displayed = rgb && new Float32Array(luma.length);
                const mask = spikes && covered ? new Uint8Array(luma.length) : undefined;
                const projected = occluders && sphereProjection(occluders, w, h);
                const half = DataUtils.fromHalfFloat;
                for (let j = 0; j < h; j += stride)
                    for (let i = 0; i < w; i += stride) {
                        const at = (j * bytesPerRow) / 2 + i * 4;
                        const v = 0.2126 * half(data[at]) + 0.7152 * half(data[at + 1]) + 0.0722 * half(data[at + 2]);
                        if (covered && projected?.(i, j)) {
                            covered[k] = 1;
                            if (mask) mask[k] = 1;
                        }
                        if (displayed && rgb) {
                            const pixel = (j * w + i) * 4;
                            displayed[k] = 0.2126 * rgb[pixel] + 0.7152 * rgb[pixel + 1] + 0.0722 * rgb[pixel + 2];
                        }
                        luma[k++] = v;
                        sum += v;
                    }
                if (rgb) for (const trace of traces) {
                    const texel = trace.y * bytesPerRow / 2 + trace.x * 4;
                    const pixel = (trace.y * w + trace.x) * 4;
                    trace.linear.push([half(data[texel]), half(data[texel + 1]), half(data[texel + 2])]);
                    trace.display.push([rgb[pixel], rgb[pixel + 1], rgb[pixel + 2]]);
                }
                // Restrict the hash to valid texels, excluding any row padding.
                if (digest) {
                    const packed = new Uint16Array(w * h * 4);
                    for (let row = 0; row < h; row++) {
                        const offset = row * bytesPerRow / 2;
                        packed.set(data.subarray(offset, offset + w * 4), row * w * 4);
                    }
                    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', packed));
                    hashes.push(Array.from(hash, b => b.toString(16).padStart(2, '0')).join(''));
                }
                read.unmap();
                if (!Number.isFinite(sum)) throw new Error('Non-finite irradiance');
                series.push(sum / k);
                if (index >= start && index < end) {
                    frames.push(luma);
                    if (displayed) display.push(displayed);
                    if (mask) masks.push(mask);
                }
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
    return {
        summary, series, check,
        ...(digest ? { hashes } : {}),
        ...(spikes ? { traces, spikes: spikeReport(frames, display, columns, stride, movingFrom!, masks.length ? masks : undefined) } : {}),
    };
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

/**
 * Locate spikes on the same grid and with the same normalization as localChanges.
 * A reversal is centered on the extremum, so frame numbers exclude the two
 * endpoints. Each selected sample reports both signals in [before, peak, after]
 * order. Display luma uses 8-bit sRGB code units, with no local gain.
 */
export function spikeReport(
    frames: Float32Array[], display: Float32Array[], columns: number, stride: number,
    firstFrame: number, masks?: Uint8Array[],
) {
    const size = frames[0]?.length;
    if (frames.length < 3 || !size || columns < 1 || size % columns || display.length !== frames.length ||
        (masks && masks.length !== frames.length) || [...frames, ...display, ...(masks ?? [])].some(row => row.length !== size))
        throw new Error('Spike inputs must be aligned grids of at least three frames');
    const block = 8;
    const across = Math.ceil(columns / block);
    const down = Math.ceil(size / columns / block);
    const tiles = Array.from({ length: across * down }, () => [] as number[]);
    for (let i = 0; i < size; i++) tiles[Math.floor(i / (columns * block)) * across + Math.floor(i % columns / block)].push(i);
    // Classify over the whole window to reproduce localChanges' receiver
    // exclusion. Keep the immediate neighbors separate from more distant tiles.
    const touched = tiles.map(tile => !!masks && masks.some(m => tile.some(i => m[i])));
    const region = tiles.map((_, t) => {
        if (!masks) return 'unclassified';
        if (touched[t]) return 'emitter';
        const x = t % across, y = Math.floor(t / across);
        for (let j = Math.max(0, y - 1); j <= Math.min(down - 1, y + 1); j++)
            for (let i = Math.max(0, x - 1); i <= Math.min(across - 1, x + 1); i++)
                if (touched[j * across + i]) return 'adjacent';
        return 'distant';
    });
    const point = (i: number) => ({ x: (i % columns) * stride, y: Math.floor(i / columns) * stride });
    function inspect(f: number, i: number) {
        const triplet = (signal: Float32Array[] | Uint8Array[]) => [signal[f - 1][i], signal[f][i], signal[f + 1][i]];
        return { ...point(i), frame: firstFrame + f, irradiance: triplet(frames), display: triplet(display), projected: masks && triplet(masks) };
    }
    function analyze(signal: Float32Array[], captureFlashes = false) {
        const scores: { tile: number; f: number; mean: number; max: number; pixel: number }[] = [];
        const exposed: number[] = [];
        const flashes: ReturnType<typeof inspect>[] = [];
        let worst = { peak: -1, f: 0, i: 0 };
        let sum = 0;
        for (let f = 1; f < signal.length - 1; f++) {
            const prev = signal[f - 1], cur = signal[f], next = signal[f + 1];
            for (let tile = 0; tile < tiles.length; tile++) {
                const indices = tiles[tile];
                let total = 0, max = -1, pixel = 0;
                for (const i of indices) {
                    sum += cur[i];
                    const a = cur[i] - prev[i], b = next[i] - cur[i];
                    const reversal = a * b < 0 ? Math.min(Math.abs(a), Math.abs(b)) : 0;
                    total += reversal;
                    // A neighboring silhouette need not invalidate the whole tile.
                    // Require this pixel to be outside all projected bounds on
                    // each of the three frames that enter the reversal.
                    if (masks && !masks[f - 1][i] && !masks[f][i] && !masks[f + 1][i]) {
                        exposed.push(reversal);
                        // Same-pixel evidence for large display changes. Preserve
                        // both signals so a display flash can be compared to GI.
                        if (captureFlashes && reversal > 5 && flashes.length < 128) flashes.push(inspect(f, i));
                        if (reversal > worst.peak) worst = { peak: reversal, f, i };
                    }
                    if (reversal > max) {
                        max = reversal;
                        pixel = i;
                    }
                }
                scores.push({ tile, f, mean: total / indices.length, max, pixel });
            }
        }
        const mean = sum / ((signal.length - 2) * size);
        if (!Number.isFinite(mean) || mean <= 0) throw new Error('Missing or dark spike signal');
        scores.sort((a, b) => a.mean - b.mean);
        function group(rows: typeof scores) {
            if (!rows.length) return null;
            const percentile = (q: number) => rows[Math.ceil(q * rows.length) - 1].mean;
            const worst = rows[rows.length - 1];
            const single = rows.reduce((best, row) => row.max > best.max ? row : best);
            const indices = tiles[worst.tile];
            const pairedMean = (other: Float32Array[]) => {
                const f = worst.f;
                let total = 0;
                for (const i of indices) {
                    const a = other[f][i] - other[f - 1][i], b = other[f + 1][i] - other[f][i];
                    if (a * b < 0) total += Math.min(Math.abs(a), Math.abs(b));
                }
                return total / indices.length;
            };
            return {
                tiles: rows.length / (signal.length - 2),
                p95: percentile(0.95), p99: percentile(0.99), p999: percentile(0.999),
                p99Reversal: percentile(0.99) / mean, peakReversal: worst.mean / mean,
                worstTile: {
                    ...point(indices[0]), samples: indices.length, frame: firstFrame + worst.f, region: region[worst.tile],
                    irradiance: pairedMean(frames), display: pairedMean(display),
                    pixel: inspect(worst.f, worst.pixel),
                },
                worstPixel: { ...inspect(single.f, single.pixel), region: region[single.tile], reversal: single.max },
            };
        }
        return {
            mean, all: group(scores),
            ...(exposed.length && masks ? { clear: {
                count: exposed.length, peak: worst.peak, worstPixel: inspect(worst.f, worst.i),
                p999: exposed.sort((a, b) => a - b)[Math.ceil(0.999 * exposed.length) - 1],
                ...(captureFlashes ? { flashes } : {}),
                above5: exposed.filter(value => value > 5).length,
                above005: exposed.filter(value => value > 0.05).length,
            } } : {}),
            ...(masks && {
                emitter: group(scores.filter(row => touched[row.tile])),
                receiver: group(scores.filter(row => !touched[row.tile])),
                adjacent: group(scores.filter(row => region[row.tile] === 'adjacent')),
                distant: group(scores.filter(row => region[row.tile] === 'distant')),
            }),
        };
    }
    return {
        firstFrame, frames: frames.length, stride, tilePixels: block * stride,
        irradiance: analyze(frames), display: analyze(display, true),
        // Freeze regression points even when a different tile becomes the worst.
        ...(firstFrame === 300 && stride === 8 && columns === 240 && frames.length === 60 && size === 240 * 135 ? {
            sentinels: [[1128,400,314],[784,464,329],[704,608,308],[696,640,308],[824,624,326],[496,488,357],[536,608,358],[424,464,350],[544,616,358],[504,536,356],[968,744,323],[352,400,351],[1272,840,335],[1048,560,346],[1072,688,330]]
                .map(([x, y, frame]) => inspect(frame - firstFrame, y / stride * columns + x / stride)),
        } : {}),
    };
}
