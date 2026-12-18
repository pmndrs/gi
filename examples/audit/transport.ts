// A read-only replay after rendering. The uniform sampler is essential:
// every direction bin must have its own ray, with no importance duplicates.
import { probeSums } from '../../packages/cache/src/wgsl/capsaicin.ts';
import type { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';
import { WORLD_CACHE_PROBE_RAYS_WGSL } from '../../packages/cache/src/world-cache/world-cache.ts';
import { SHARC_RAY, SHARC_RAY_SAMPLE_WORDS } from '../../packages/cache/src/world-cache/sharc/sharc-wgsl.ts';
import { INTERPOLATE_GROUP, INTERPOLATION_INPUTS_WGSL, PROBE_LOOKUP_WGSL, probeSelectionWgsl, WEIGHTED_SH_WGSL } from '../../packages/cache/src/wgsl/screen-irradiance.ts';
import { shIrradianceWgsl } from '../../packages/cache/src/wgsl/spherical-harmonics.ts';
import type { curtains } from './capture.ts';

const fields = ['fresh', 'delivered', 'rounded', 'center', 'blended', 'filtered', 'sh', 'raw', 'backup', 'alignment', 'offset', 'atSeed', 'support', 'updatedSH', 'unavailable', 'raw20'];
const code = /* wgsl */ `
${INTERPOLATION_INPUTS_WGSL}
${PROBE_LOOKUP_WGSL}
${shIrradianceWgsl('rcCalculateSHIrradianceBentCone', 'probeSH')}
${WORLD_CACHE_PROBE_RAYS_WGSL}
@group(0) @binding(0) var<storage, read> points: array<vec2u>;
@group(0) @binding(1) var<storage, read> spawn: array<u32>;
@group(0) @binding(2) var<storage, read_write> tiles: array<u32>;
@group(0) @binding(3) var<storage, read> rays: WorldCacheProbeRays;
@group(0) @binding(4) var<storage, read> words: array<u32>;
@group(0) @binding(5) var<storage, read> incoming: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> result: array<vec4f>;
@group(0) @binding(7) var blended: texture_2d<f32>;
@group(0) @binding(8) var filtered: texture_2d<f32>;
@group(0) @binding(9) var raw: texture_2d<f32>;

fn slot(seed: vec2u) -> u32 {
    let tile = seed / rcFrame.probePitch;
    return tile.x + tile.y * rcFrame.probeCount.x;
}

@compute @workgroup_size(64)
fn indexSeeds(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < spawn[0]) { tiles[slot(rcUnpackSeed(spawn[id.x+1u]))] = id.x + 1u; }
}

@compute @workgroup_size(64)
fn inspect(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&points)) { return; }
    let did = points[id.x];
    let base = id.x * 4u;
    let lum = vec3f(0.2126, 0.7152, 0.0722);
    let stored = dot(textureLoad(raw, did, 0).xyz, lum);
    result[base] = vec4f(0);
    result[base+1u] = vec4f(0, 0, 0, stored);
    result[base+2u] = vec4f(0);
    result[base+3u] = vec4f(0, 0, 1, stored);
    if (rcScreenProbes.hasOcclusion != 0u || rcFrame.rayGuidingUniformShare != 1.0) { result[base] = vec4f(-1); return; }
    if (rcIsSkyPixel(did)) { return; }
    let normal = rcLoadNormal(did);
    ${probeSelectionWgsl('')}
    var irradiance = vec3f(0);
    let ao = 1.0;
    ${WEIGHTED_SH_WGSL}
    let full = dot(irradiance, lum);
    let alignment = dot(w, aligned);
    var path = vec4f(0);
    var atlas = vec2f(0);
    var atSeed = 0.0;
    var distancePx = 0.0;
    for (var j = 0u; j < 4u; j++) {
        if (w[j] == 0.0) { continue; }
        let source = rcUnpackSeed(probes[j]);
        let n = rcLoadNormal(source);
        let key = tiles[slot(source)];
        distancePx += w[j] * distance(vec2f(source), vec2f(did));
        // Reprojected neighbors have SH but no corresponding rays this frame.
        // Keep their contribution in full, then compare only the updated set.
        if (key == 0u || spawn[key] != probes[j]) { w[j] = 0.0; continue; }
        for (var i = 0u; i < 64u; i++) {
            let ray = (key - 1u) * 64u + i;
            let k = ray * ${SHARC_RAY_SAMPLE_WORDS}u;
            let flag = bitcast<f32>(words[k + 3u]);
            // A miss or an explicit emitter has no additional SHaRC estimate.
            // Preserve the incoming term on paths the screen stage owns.
            if (flag == ${SHARC_RAY.lookup}.0) { result[base] = vec4f(-4, f32(ray), f32(key), flag); return; }
            let value = rcUnpackRadiance(incoming[ray]).xyz;
            let estimate = bitcast<vec3f>(vec3u(words[k], words[k+1u], words[k+2u]));
            let fresh = select(estimate, value, flag == ${SHARC_RAY.none}.0);
            let rounded = rcRecoverRadiance(rcQuantizeRadiance(vec4f(value, 0))).xyz;
            let dir = worldCacheProbeRayDirection(rays.rays[ray]);
            let cell = vec2u(i % 8u, i / 8u);
            let texel = (source / rcFrame.probePitch) * 8u + cell;
            let middle = rcFromProbeFrame(rcMapToHemiOctahedron((vec2f(cell) + 0.5) / 8.0), n);
            let weight = w[j] * (6.283185307 / 64.0);
            let actual = weight * max(dot(dir, normal), 0.0);
            let center = weight * max(dot(middle, normal), 0.0);
            atSeed += weight * max(dot(dir, n), 0.0) * dot(fresh, lum);
            path += vec4f(actual * dot(fresh, lum), actual * dot(value, lum),
                          actual * dot(rounded, lum), center * dot(rounded, lum));
            atlas += center * vec2f(dot(textureLoad(blended, texel, 0).xyz, lum),
                                   dot(textureLoad(filtered, texel, 0).xyz, lum));
        }
    }
    irradiance = vec3f(0);
    ${WEIGHTED_SH_WGSL}
    result[base] = path;
    result[base+1u] = vec4f(atlas, full, stored);
    result[base+2u] = vec4f(f32(useBackup), alignment, distancePx, atSeed);
    result[base+3u] = vec4f(dot(w, vec4f(1)), dot(irradiance, lum), 0, stored);
}
`;

export async function traceTransport(device: GPUDevice, cache: RadianceCacheTechnique, patches: typeof curtains) {
    const backend = cache.worldCacheBackend;
    if (!backend || cache.worldCacheInUse !== 'sharc' || !('rayWords' in backend) || !cache.probes)
        throw Error('Transport requires a prepared SHaRC cache');
    const { width, height, probeCount, maxRayCount } = cache.probes.layout;
    const xy: number[] = [];
    for (const p of patches) for (let j = 0; j < 32; j++) for (let i = 0; i < 48; i++)
        xy.push(Math.round(p.x * width) + Math.floor((i + 0.5) * Math.round(p.w * width) / 48),
            Math.round(p.y * height) + Math.floor((j + 0.5) * Math.round(p.h * height) / 32));
    const count = xy.length / 2, bytes = count * fields.length * 4;
    const dataLayout = device.createBindGroupLayout({ entries: Array.from({ length: 10 }, (_, binding) => ({
        binding, visibility: GPUShaderStage.COMPUTE,
        ...(binding >= 7 ? { texture: { sampleType: 'unfilterable-float' as const } }
            : { buffer: { type: (binding === 2 || binding === 6 ? 'storage' : 'read-only-storage') as GPUBufferBindingType } }),
    })) });
    const screenLayout = device.createBindGroupLayout({ entries: Array.from(INTERPOLATE_GROUP.entries).slice(0, 6) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [dataLayout, screenLayout] });
    const module = device.createShaderModule({ code: probeSums(code, cache.settings.fineProbeSums) });
    const pipelines = await Promise.all(['indexSeeds', 'inspect'].map(entryPoint =>
        device.createComputePipelineAsync({ layout, compute: { module, entryPoint } })));
    const buffer = (size: number, usage: number) => device.createBuffer({ size, usage });
    const positions = buffer(xy.length * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const tiles = buffer(probeCount[0] * probeCount[1] * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const output = buffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const read = buffer(bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    device.queue.writeBuffer(positions, 0, new Uint32Array(xy));
    const windows: Record<number, Record<string, number[]>> = {};
    return {
        windows,
        dispose() { for (const b of [positions, tiles, output, read]) b.destroy(); },
        async sample(frame: number) {
            // Keep the final 20 dark frames and two windows of 120 lit captures.
            if (frame < -20) return;
            const end = frame < 0 ? 0 : frame < 120 ? 120 : 240;
            const p = cache.probes!, screen = cache.interpolationInputs!;
            const bind = (layout: GPUBindGroupLayout, entries: GPUBindingResource[]) => device.createBindGroup({
                layout, entries: entries.map((resource, binding) => ({ binding, resource })),
            });
            const inputs = bind(screenLayout, [{ buffer: screen.frame }, { buffer: screen.constants },
                screen.depth, screen.normal, p.probeMask.createView(), p.probeSH.createView()]);
            const data = bind(dataLayout, [{ buffer: positions }, { buffer: p.probeSpawn }, { buffer: tiles },
                { buffer: p.probeRays }, { buffer: backend.rayWords as GPUBuffer }, p.rayScratch.rayResults,
                { buffer: output }, p.probeAtlas.createView(), p.filteredAtlas.createView(), p.irradiance.createView()]);
            const encoder = device.createCommandEncoder();
            encoder.clearBuffer(tiles);
            const pass = encoder.beginComputePass();
            pass.setBindGroup(0, data);
            pass.setBindGroup(1, inputs);
            pass.setPipeline(pipelines[0]);
            pass.dispatchWorkgroups(Math.ceil(maxRayCount / 4096));
            pass.setPipeline(pipelines[1]);
            pass.dispatchWorkgroups(Math.ceil(count / 64));
            pass.end();
            encoder.copyBufferToBuffer(output, 0, read, 0, bytes);
            device.queue.submit([encoder.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            try {
                const values = new Float32Array(read.getMappedRange());
                const means = windows[end] ??= Object.fromEntries(fields.map(k => [k, new Array<number>(count).fill(0)]));
                for (let i = 0; i < count; i++) {
                    const index = i * fields.length;
                    if (values[index] < 0) {
                        const reason = values[index] === -4 ? 'Missing fresh path' : 'Unsupported sampler or occlusion';
                        throw Error(reason + ' at point ' + i + ' frame ' + frame);
                    }
                    for (let k = 0; k < fields.length; k++) {
                        const v = values[index + k];
                        if (!Number.isFinite(v)) throw Error('Nonfinite ' + fields[k]);
                        const n = end === 0 || fields[k] === 'raw20' ? 20 : 120;
                        if (frame >= end - n) means[fields[k]][i] += v / n;
                    }
                }
            } finally { read.unmap(); }
        },
    };
}
