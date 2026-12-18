// Replay SHaRC's lookup against the resolved buffers, before the next GI
// frame. No renderer writes. Diagnostic frames are unsuitable for timing.
import type { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';
import { DataUtils } from 'three/webgpu';
import { WORLD_CACHE_PROBE_RAYS_WGSL } from '../../packages/cache/src/world-cache/world-cache.ts';
import { SHARC_COUNTER, SHARC_COUNTER_WORDS, SHARC_RAY, SHARC_RAY_SAMPLE_WORDS } from '../../packages/cache/src/world-cache/sharc/sharc-wgsl.ts';
import type { curtains } from './capture.ts';

const probeWgsl = /* wgsl */ `
${WORLD_CACHE_PROBE_RAYS_WGSL}
@group(1) @binding(0) var<storage, read> rays: WorldCacheProbeRays;
@group(1) @binding(1) var<storage, read> words: array<u32>;
@group(1) @binding(2) var<storage, read_write> results: array<vec4f>;

@compute @workgroup_size(64)
fn inspect(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= rays.count) { return; }
    let k = i * ${SHARC_RAY_SAMPLE_WORDS}u;
    let luma = vec3f(0.2126, 0.7152, 0.0722);
    let flag = bitcast<f32>(words[k+3u]);
    var fresh = -1.0;
    if (flag == ${SHARC_RAY.own}.0 || flag == ${SHARC_RAY.lookupWithEstimate}.0) {
        fresh = dot(bitcast<vec3f>(vec3u(words[k],words[k+1u],words[k+2u])), luma);
    }
    // x: age or -1 for own estimate / -2 for no contribution.
    // y: fallback offset or -1 for own / missing.
    // z: predicted luminance, w: own estimate (-1 if unsampled).
    results[i] = vec4f(-2.0, -1.0, 0.0, fresh);
    if (flag == ${SHARC_RAY.none}.0) { return; }
    if (flag == ${SHARC_RAY.own}.0) {
        results[i] = vec4f(-1.0, -1.0, fresh, fresh);
        return;
    }
    let p = bitcast<vec3f>(vec3u(words[k+4u],words[k+5u],words[k+6u]));
    let bin = sharcSavedBin(words[k+7u]);
    let level = sharcProbeLevel(p, rays.rays[i].hitT);
    let cell = sharcReadAt(p, bin, rays.rays[i].hitT, level, false);
    if (cell.weight <= 0.0) {
        if (fresh >= 0.0) { results[i] = vec4f(-1.0, -1.0, fresh, fresh); }
        return;
    }
    let lod = min(level + cell.levelOffset, 31u);
    let slot = sharcFind(sharcKey(p, bin, lod));
    if (slot < 0) { results[i].x = -3.0; return; }
    let stamp = g_SharcAccum[SHARC_COUNTER_WORDS + u32(slot) * SHARC_SLOT_WORDS + 4u];
    results[i] = vec4f(f32(g_Sharc.frame - stamp), f32(cell.levelOffset), dot(cell.radiance,luma), fresh);
}
`;

function patchData() {
    return {
        rays: 0,
        delivered: 0,
        predicted: 0,
        absoluteError: 0,
        selected: 0,
        fresh: 0,
        // Older than this transition. A recent update may itself carry old radiance.
        preChange: 0,
        preChangeRays: 0,
        byLevelAndAge: {} as Record<string, { rays: number; energy: number }>,
    };
}
function interval() {
    return { frames: 0, counters: {} as Record<string, number>, patches: {} as Record<string, ReturnType<typeof patchData>> };
}

export async function lookupAges(device: GPUDevice, cache: RadianceCacheTechnique, patches: typeof curtains) {
    const backend = cache.worldCacheBackend;
    const probes = cache.probes;
    if (cache.worldCacheInUse !== 'sharc' || !backend?.lookup || !('rayWords' in backend) || !probes) throw new Error('lookupAges requires SHaRC');
    const source = backend as unknown as { rayWords: GPUBuffer; buffers: { accum: GPUBuffer } };
    const module = device.createShaderModule({ code: backend.lookup.code(0) + probeWgsl });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'inspect' } });
    const cacheGroup = backend.lookup.createBindGroup(pipeline.getBindGroupLayout(0));
    const { width, height, maxRayCount } = probes.layout;
    const boxes = patches.map(({ name, x, y, w, h }) => ({
        name,
        x: Math.round(x * width),
        y: Math.round(y * height),
        w: Math.round(w * width),
        h: Math.round(h * height),
    }));
    const bytes = maxRayCount * 16,
        counterBytes = SHARC_COUNTER_WORDS * 4;
    const seedBytes = (1 + maxRayCount / 64) * 4;
    const output = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({
        size: bytes + maxRayCount * 8 + counterBytes + seedBytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const windows: Record<number, ReturnType<typeof interval>> = {};
    return {
        windows,
        dispose() {
            output.destroy();
            readback.destroy();
        },
        async sample(frame: number) {
            if (frame < 0) return;
            const current = cache.probes!;
            const group = device.createBindGroup({
                layout: pipeline.getBindGroupLayout(1),
                entries: [current.probeRays, source.rayWords, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
            });
            const enc = device.createCommandEncoder();
            const pass = enc.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, cacheGroup);
            pass.setBindGroup(1, group);
            pass.dispatchWorkgroups(maxRayCount / 64);
            pass.end();
            const incoming = current.rayScratch.rayResults;
            enc.copyBufferToBuffer(output, 0, readback, 0, bytes);
            enc.copyBufferToBuffer(incoming.buffer, incoming.offset ?? 0, readback, bytes, maxRayCount * 8);
            enc.copyBufferToBuffer(source.buffers.accum, 0, readback, bytes + maxRayCount * 8, counterBytes);
            enc.copyBufferToBuffer(
                current.probeSpawn,
                0,
                readback,
                bytes + maxRayCount * 8 + counterBytes,
                Math.min(current.probeSpawn.size, seedBytes),
            );
            device.queue.submit([enc.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            try {
                const memory = readback.getMappedRange();
                const elements = new Float32Array(memory, 0, maxRayCount * 4);
                const values = new Uint16Array(memory, bytes, maxRayCount * 4);
                const counts = new Uint32Array(memory, bytes + maxRayCount * 8, SHARC_COUNTER_WORDS);
                const seeds = new Uint32Array(memory, bytes + maxRayCount * 8 + counterBytes);
                if (!seeds[0] || seeds[0] * 64 !== counts[SHARC_COUNTER.rayCount] || seeds[0] * 64 > maxRayCount)
                    throw new Error('Invalid SHaRC ray count');
                const window = (windows[frame - (frame % 10)] ??= interval());
                window.frames++;
                for (const [name, i] of Object.entries(SHARC_COUNTER)) window.counters[name] = (window.counters[name] ?? 0) + counts[i];
                const half = DataUtils.fromHalfFloat;
                for (let j = 0; j < seeds[0]; j++) {
                    const px = seeds[j + 1] >>> 16,
                        py = seeds[j + 1] & 65535;
                    const box = boxes.find((b) => px >= b.x && px < b.x + b.w && py >= b.y && py < b.y + b.h);
                    if (!box) continue;
                    const a = (window.patches[box.name] ??= patchData());
                    for (let i = j * 256; i < (j + 1) * 256; i += 4) {
                        const age = elements[i],
                            offset = elements[i + 1],
                            energy = elements[i + 2],
                            fresh = elements[i + 3];
                        const delivered = 0.2126 * half(values[i]) + 0.7152 * half(values[i + 1]) + 0.0722 * half(values[i + 2]);
                        if (age < -2 || !Number.isFinite(delivered + energy + fresh)) throw new Error('Invalid cache lookup');
                        a.rays++;
                        a.delivered += delivered;
                        a.predicted += energy;
                        a.absoluteError += Math.abs(energy - delivered);
                        if (fresh >= 0) {
                            a.selected++;
                            a.fresh += fresh;
                        }
                        if (age > frame % 120) {
                            a.preChangeRays++;
                            a.preChange += energy;
                        }
                        const bin =
                            age === -2 ? 'none' : age === -1 ? 'own' : offset + '/' + (age === 0 ? '0' : age < 5 ? '1-4' : age < 20 ? '5-19' : '20+');
                        const stat = (a.byLevelAndAge[bin] ??= { rays: 0, energy: 0 });
                        stat.rays++;
                        stat.energy += energy;
                    }
                }
            } finally {
                readback.unmap();
            }
        },
    };
}
