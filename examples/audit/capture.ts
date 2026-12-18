import { DataUtils } from 'three/webgpu';
import { diagnosticBytes, historyStats, ReceiverWindow, sphereProjection, type AreaDiagnostics, type ReceiverInputs } from './receivers.ts';
import { TemporalProbe } from './temporal.ts';

export const curtains = [
    { name: 'Left curtain', x: 0.185, y: 0.24, w: 0.12, h: 0.15 },
    { name: 'Right curtain', x: 0.69, y: 0.24, w: 0.12, h: 0.15 },
    { name: 'Far wall', x: 0.45, y: 0.12, w: 0.1, h: 0.1 },
    { name: 'Floor', x: 0.39, y: 0.81, w: 0.22, h: 0.12 },
];

// Normalized rectangles in the pathtracer Classroom camera. The 0.22 m lamp
// projects within x=[0.260, 0.814], y=[0.297, 0.472] across its entire swing.
export const classroomPatches = [
    { name: 'Left desk', x: 0.04, y: 0.767, w: 0.1, h: 0.052 },
    { name: 'Right desk', x: 0.604, y: 0.84, w: 0.15, h: 0.068 },
    { name: 'Chalkboard', x: 0.436, y: 0.5, w: 0.065, h: 0.042 },
    { name: 'Left wall', x: 0.205, y: 0.305, w: 0.039, h: 0.155 },
];

export function notifyLab(message: object) {
    if (window.parent !== window) window.parent.postMessage(message, location.origin);
}

interface Capture {
    device: GPUDevice;
    canvas: HTMLCanvasElement;
    patches: typeof curtains;
    record?: string[];
    /** Match the 48 × 32 stationary CPU grid. Reuse the indirect readback. */
    materialGrid?: boolean;
    /** Exact screen pixels, in texels from the top left, independent of the patch sample stride. */
    points?: readonly (readonly [number, number])[];
    diagnostics?: ReceiverInputs;
    stages: () => Record<string, GPUTexture | null | undefined>;
    draw: (frame: number) => object;
    lookup?: { sample(frame: number): Promise<void>; dispose(): void };
    before: number;
    after: number;
}

// Diagnostic readback only. All stages come from the same render, with a fixed simulation step.
export async function capture({ device, canvas, patches, record = [], materialGrid, points, diagnostics, stages, draw, lookup, before, after }: Capture) {
    const { width, height } = canvas;
    const copy = document.createElement('canvas');
    copy.width = width;
    copy.height = height;
    const context = copy.getContext('2d', { willReadFrequently: true })!;
    const probes = new Map<string, TemporalProbe>();
    const frames = [];
    const shots = [];
    const crops = new Map<string, CanvasRenderingContext2D>();
    const thumb = document.createElement('canvas');
    thumb.width = 640;
    thumb.height = 360;
    const thumbnail = thumb.getContext('2d')!;
    let bytes = 0;
    const areas = patches.map(({ name, x, y, w, h }) => {
        const size = [Math.round(w * width), Math.round(h * height)];
        const bytesPerRow = Math.ceil(size[0] / 32) * 256;
        const offset = bytes;
        bytes += bytesPerRow * size[1];
        return { name, origin: [Math.round(x * width), Math.round(y * height)], size, bytesPerRow, offset };
    });
    // Reuse any patch that already contains a point. Pixels outside the patches
    // need one additional texel in the same staging buffer and command encoder.
    const copies = [...areas];
    const pointOffsets = new Map<string, number>();
    for (const [x, y] of points ?? []) {
        if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || x >= width || y < 0 || y >= height)
            throw new RangeError(`Capture point (${x}, ${y}) outside ${width} × ${height}`);
        const name = `${x},${y}`;
        if (pointOffsets.has(name)) continue;
        const area = areas.find(({ origin: [ox, oy], size: [w, h] }) => x >= ox && x < ox + w && y >= oy && y < oy + h);
        if (area) {
            pointOffsets.set(name, area.offset + (y - area.origin[1]) * area.bytesPerRow + (x - area.origin[0]) * 8);
        } else {
            pointOffsets.set(name, bytes);
            copies.push({ name, origin: [x, y], size: [1, 1], offset: bytes, bytesPerRow: 256 });
            bytes += 256;
        }
    }
    const textures = () => Object.entries(stages()).filter((v): v is [string, GPUTexture] => !!v[1]);
    const count = textures().length;
    const read = count ? device.createBuffer({ size: bytes * count, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
    const stride = 3;
    const grid: Record<string, Record<string, number[]>> = {};
    const rawGrid: typeof grid = {};
    const windows = new Map<string, ReceiverWindow>();
    const maps = new Map<string, CanvasRenderingContext2D>();
    try {
        for (let frame = -before; frame < after; frame++) {
            await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
            const info = draw(frame);
            const projected = diagnostics && sphereProjection(diagnostics, width, height);
            const diagnosticAreas: Record<string, AreaDiagnostics> = {};
            const sources = textures();
            if (sources.length !== count) throw new Error('Stage count changed during capture');
            if (read) {
                const enc = device.createCommandEncoder();
                sources.forEach(([, texture], layer) => {
                    if (texture.width !== width || texture.height !== height || texture.format !== 'rgba16float') throw new Error('Expected full-size RGBA16F');
                    for (const { origin, offset, bytesPerRow, size } of copies)
                        enc.copyTextureToBuffer({ texture, origin }, { buffer: read, bytesPerRow, offset: offset + layer * bytes }, size);
                });
                device.queue.submit([enc.finish()]);
            }
            // Snapshot before yielding, while this frame's canvas is still available.
            context.drawImage(canvas, 0, 0);
            if (frame % 3 === 0 || Math.abs(frame) < 3 || frame === after - 1) {
                thumbnail.drawImage(copy, 0, 0, thumb.width, thumb.height);
                shots.push({ frame, src: thumb.toDataURL('image/jpeg', 0.8) });
            }
            if (read) await read.mapAsync(GPUMapMode.READ);
            const raw = read ? new Uint16Array(read.getMappedRange()) : null;
            const layers: Record<string, Record<string, ReturnType<TemporalProbe['push']>>> = {};
            const images: Record<string, string> = {};
            const half = DataUtils.fromHalfFloat;
            const samplesByPoint: Record<string, { raw?: number; filtered?: number; direct?: number }> = {};
            if (raw && points) {
                for (const [name, offset] of pointOffsets) {
                    const value: (typeof samplesByPoint)[string] = {};
                    samplesByPoint[name] = value;
                    for (const [layer, [stage]] of sources.entries()) {
                        const field = stage === 'Raw GI' ? 'raw' : stage === 'Filtered GI' ? 'filtered' : stage === 'Sphere direct' ? 'direct' : undefined;
                        if (!field) continue;
                        const at = (layer * bytes + offset) / 2;
                        const luma = 0.2126 * half(raw[at]) + 0.7152 * half(raw[at + 1]) + 0.0722 * half(raw[at + 2]);
                        if (!Number.isFinite(luma)) throw new Error(`Non-finite ${stage} at ${name}`);
                        value[field] = luma;
                    }
                }
            }
            for (const {
                name,
                size: [w, h],
                origin: [x, y],
                bytesPerRow,
                offset,
            } of areas) {
                // Window ends are capture indices. The scorer checks the actual
                // rendered frame offsets for the decimated part of the hold.
                if (raw && materialGrid) {
                    const end = [0, 120, 160, 200, 240].find(end => frame >= end - 20 && frame < end);
                    if (end !== undefined) for (const stage of ['Raw indirect', 'Filtered indirect']) {
                        const layer = sources.findIndex(([key]) => key === stage);
                        if (layer < 0) throw new Error('Missing ' + stage);
                        const destination = stage === 'Raw indirect' ? rawGrid : grid;
                        const patch = destination[name] ??= {};
                        const means = patch[end] ??= new Array<number>(48 * 32).fill(0);
                        for (let j = 0; j < 32; j++) for (let i = 0; i < 48; i++) {
                            const row = Math.floor((j + 0.5) * h / 32);
                            const column = Math.floor((i + 0.5) * w / 48);
                            const at = (layer * bytes + offset + row * bytesPerRow) / 2 + column * 4;
                            means[j * 48 + i] += (0.2126 * half(raw[at]) + 0.7152 * half(raw[at + 1]) + 0.0722 * half(raw[at + 2])) / 20;
                        }
                    }
                }
                const pixels = context.getImageData(x, y, w, h);
                const rgb = pixels.data;
                if (record.includes(name)) {
                    let crop = crops.get(name);
                    if (!crop) {
                        const area = document.createElement('canvas');
                        area.width = w;
                        area.height = h;
                        crop = area.getContext('2d')!;
                        crops.set(name, crop);
                    }
                    crop.putImageData(pixels, 0, 0);
                    images[name] = crop.canvas.toDataURL('image/png');
                }
                const cols = Math.ceil(w / stride), rows = Math.ceil(h / stride);
                const samples = cols * rows;
                const covered = new Uint8Array(samples);
                let mask: ReturnType<ReceiverWindow['push']> | undefined;
                if (projected) {
                    let k = 0;
                    for (let j = 0; j < h; j += stride)
                        for (let i = 0; i < w; i += stride) covered[k++] = Number(projected(x + i, y + j));
                    const win = windows.get(name) ?? new ReceiverWindow(samples);
                    windows.set(name, win);
                    mask = win.push(covered);
                }
                let counts: Float32Array | undefined;
                const receivers: AreaDiagnostics['receivers'] = {};
                for (let layer = 0; layer <= count; layer++) {
                    const key = sources[layer]?.[0] ?? 'Display';
                    const id = key + '/' + name;
                    const probe = probes.get(id) ?? new TemporalProbe();
                    probes.set(id, probe);
                    const values = new Float32Array(samples);
                    if (mask && key === 'Filtered GI') counts = new Float32Array(samples);
                    let k = 0;
                    for (let j = 0; j < h; j += stride)
                        for (let i = 0; i < w; i += stride) {
                            if (raw && layer < count) {
                                const at = (layer * bytes + offset + j * bytesPerRow) / 2 + i * 4;
                                if (counts && key === 'Filtered GI') counts[k] = half(raw[at + 3]);
                                values[k++] = 0.2126 * half(raw[at]) + 0.7152 * half(raw[at + 1]) + 0.0722 * half(raw[at + 2]);
                            } else {
                                const at = (j * w + i) * 4;
                                values[k++] = (0.2126 * rgb[at] + 0.7152 * rgb[at + 1] + 0.0722 * rgb[at + 2]) / 255;
                            }
                        }
                    (layers[key] ??= {})[name] = probe.push(values);
                    if (mask) {
                        const masked = probes.get('masked/' + id) ?? new TemporalProbe();
                        probes.set('masked/' + id, masked);
                        // Keep the entire time series aligned even on fully occluded frames.
                        const stats = masked.push(values, mask.eligible);
                        if (mask.fraction > 0) receivers[key] = stats;
                    }
                }
                if (mask) {
                    let context = maps.get(name);
                    if (!context) {
                        const canvas = document.createElement('canvas');
                        canvas.width = cols;
                        canvas.height = rows;
                        context = canvas.getContext('2d')!;
                        maps.set(name, context);
                    }
                    const packed = context.createImageData(cols, rows);
                    diagnosticBytes(packed.data, counts, covered, mask.eligible);
                    context.putImageData(packed, 0, 0);
                    diagnosticAreas[name] = {
                        width: cols, height: rows, coverage: mask.coverage, fraction: mask.fraction,
                        map: context.canvas.toDataURL('image/png'),
                        history: counts && historyStats(counts, mask.eligible),
                        receivers,
                    };
                }
            }
            read?.unmap();
            await lookup?.sample(frame);
            frames.push({ frame, ...info, stages: layers, images, diagnostics: diagnostics ? diagnosticAreas : undefined, ...(points ? { points: samplesByPoint } : {}) });
            if (frame % 5 === 0)
                notifyLab({
                    type: 'labProgress',
                    label: frame < 0 ? 'Quiet control' : 'Recording event',
                    progress: 0.6 + (0.4 * (frame + before)) / (before + after),
                });
        }
    } finally {
        read?.destroy();
        lookup?.dispose();
    }
    return { frames, shots, grid: materialGrid ? grid : undefined, rawGrid: materialGrid ? rawGrid : undefined, preview: copy.toDataURL('image/jpeg', 0.86) };
}
