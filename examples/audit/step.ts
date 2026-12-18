// Diagnostic readbacks only. Run timing passes separately.
import type { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';
import { DataUtils } from 'three/webgpu';

export async function stepResponse(device: GPUDevice, cache: RadianceCacheTechnique, render: () => void, power: (p: number) => void) {
    const ticks = 180;
    // Left wall behind the divider and a smaller, directly illuminated witness on the right.
    const images = [
        ['raw', 320, 420, 400, 240],
        ['filtered', 320, 420, 400, 240],
        ['direct', 320, 420, 400, 240],
        ['witness', 1680, 510, 64, 60],
    ] as const;
    let size = 0;
    const tiles = images.map(([name, x, y, w, h]) => {
        const stride = Math.ceil((w * 8) / 256) * 256;
        const at = size;
        size += stride * h;
        return { name, x, y, w, h, stride, at };
    });
    const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rows = [];
    const half = DataUtils.fromHalfFloat;
    try {
        for (let frame = -12; frame < 2 * ticks; frame++) {
            // Three updates the scene pass once per animation frame. A map can finish sooner.
            await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
            const before = cache.probes!.frameIndex;
            if (frame === 0) power(12);
            if (frame === ticks) power(0);
            render();
            const probes = cache.probes!;
            if (probes.frameIndex !== before + 1) throw new Error('Stale GI frame ' + frame);
            const direct = cache.emitterOutputs!.direct!;
            const tex = { raw: probes.irradiance, filtered: probes.denoisedIrradiance!, direct, witness: direct };
            const enc = device.createCommandEncoder();
            for (const { name, x, y, w, h, stride, at } of tiles) {
                if (tex[name].format !== 'rgba16float') throw new Error('Unexpected format for ' + name);
                enc.copyTextureToBuffer({ texture: tex[name], origin: [x, y] }, { buffer: read, offset: at, bytesPerRow: stride }, [w, h]);
            }
            device.queue.submit([enc.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const u = new Uint16Array(read.getMappedRange());
            const row: Record<string, number> = {
                frame,
                encoded: probes.frameIndex,
                regions: cache.counters['indirect receiver regions'] ?? 0,
            };
            for (const { name, w, h, stride, at } of tiles) {
                const step = name === 'raw' || name === 'filtered' ? 3 : 1;
                let n = 0,
                    sum = 0,
                    peak = 0;
                for (let y = 0; y < h; y += step) {
                    for (let x = 0; x < w; x += step) {
                        const i = (at + y * stride) / 2 + x * 4;
                        const value = 0.2126 * half(u[i]) + 0.7152 * half(u[i + 1]) + 0.0722 * half(u[i + 2]);
                        sum += value;
                        peak = Math.max(peak, value);
                        n++;
                    }
                }
                row[name] = sum / n;
                if (name === 'direct') row.directPeak = peak;
            }
            read.unmap();
            if (row.directPeak !== 0 || Object.values(row).some((v) => !Number.isFinite(v))) throw new Error('Invalid bounce measurement ' + frame);
            rows.push(row);
        }
    } finally {
        read.destroy();
    }
    return rows;
}
