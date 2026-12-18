import { EmitterTable, TABLE_BYTES, TRIANGLE_BYTES, lightGrid, type EmitterLightingOptions } from './emitter-table.ts';
import { emitterCommon, emitterTrace, emitterResolve, emitterLists } from './wgsl/emitter-lighting.ts';
import { EmitterReuse, REUSE_BYTES } from './emitter-reuse.ts';
import type { TechniqueContext, TechniqueFrame } from '@pmndrs/gi-core/platform/contract/technique';
import type { ComputeKernel } from '@pmndrs/gi-core/platform/contract/wgsl';
import { CAPSAICIN_WGSL } from './wgsl/capsaicin.ts';
import { FRAME_WGSL, RAY_ORIGIN_WGSL, screenDepthWgsl, screenNormalWgsl, UNIFORM_ENTRY } from './wgsl/screen-probes.ts';
import { beginTimedPass } from './timed-pass.ts';

/** A dedicated opaque instance with uniform, outward emission in linear radiance. */
export interface SphereEmitter {
    instance: number;
    center: readonly [number, number, number];
    radius: number;
    radiance: readonly [number, number, number];
}

export interface SphereLightingOptions {
    /** Return the same source each frame, or null while absent. Read after scene sync. */
    source: () => SphereEmitter | null;
    /** One visibility ray per square of this many pixels. */
    pitch?: number;
    /** Also write full-size raw total and isolated direct textures for readback. */
    diagnostics?: boolean;
    /** Weight of the last visibility estimate on stable surfaces. Zero disables reuse. */
    visibilityHistory?: number;
}

export function sphereWords(light: SphereEmitter | null) {
    const data = new Float32Array(12);
    if (light) {
        const { instance, center, radius, radiance } = light;
        if (!Number.isInteger(instance) || instance < 0 || instance >= 0xffffffff || !(radius > 0) || radiance.some(x => x < 0)) throw new RangeError('Invalid sphere emitter');
        data.set(center, 4);
        data[7] = radius;
        data.set(radiance, 8);
        if (!data.every(Number.isFinite) || !data[7]) throw new RangeError('Invalid sphere parameters');
        new Uint32Array(data.buffer)[0] = instance + 1;
    }
    return data;
}

const common = /* wgsl */ `
${CAPSAICIN_WGSL}
${FRAME_WGSL}
${screenDepthWgsl(1)}
${screenNormalWgsl(2)}
`;
const sphereUniform = /* wgsl */ `
struct RcSphere {
    id: vec4u,
    center: vec3f,
    radius: f32,
    radiance: vec3f,
}
@group(1) @binding(3) var<uniform> sphere: RcSphere;
`;

const trace = /* wgsl */ `
${RAY_ORIGIN_WGSL}
@group(1) @binding(4) var visibility: texture_storage_2d<rgba16float, write>;

struct SphereHistory {
    receiver: vec3f,
    stages: u32,
    emitter: vec3f,
    id: u32,
}
@group(1) @binding(5) var<storage, read_write> history: array<SphereHistory>;

fn rcVisibility(tile: vec2u, index: u32) -> vec4f {
    if (sphere.id.x == 0u || !any(sphere.radiance > vec3f(0))) { return vec4f(0); }
    let pixel = min(tile * PITCH + PITCH / 2u, rcFrame.bufferDimensions - 1u);
    if (rcIsSkyPixel(pixel)) { return vec4f(0); }
    let n = rcLoadNormal(pixel);
    let p = rcRayOrigin(pixel, n);
    let delta = sphere.center - p;
    let d = length(delta);
    if (d <= sphere.radius || dot(n, delta) <= -sphere.radius) { return vec4f(0); }
    let axis = delta / d;
    let ratio = sphere.radius / d;
    let sin2 = ratio * ratio;
    // Uniform in solid angle. Use 1-cos(thetaMax) = sin²/(1+cos) at small angles.
    let span = sin2 / (1.0 + sqrt(max(0.0, 1.0 - sin2)));
    // Fixed random numbers avoid resampling a stationary penumbra every frame.
    let hash = rcPcgHash(tile.x + tile.y * 65536u);
    let uv = (vec2f(vec2u(hash & 65535u, hash >> 16u)) + 0.5) / 65536.0;
    let phi = 6.283185307 * uv.x;
    let h = uv.y * span;
    let tangent = sqrt(h * (2.0 - h)) * vec2f(cos(phi), sin(phi));
    let dir = rcFromProbeFrame(vec3f(tangent, 1.0 - h), axis);
    // Stop just before the analytic near intersection. Requiring the rotating
    // polygonal proxy to cover the silhouette would flicker at grazing hits.
    let chord = sqrt(max(0.0, sphere.radius * sphere.radius - d * d * h * (2.0 - h)));
    let tMax = max(0.0, d * (1.0 - h) - chord - 0.0001);
    let visible = !giTraceAny(GiRay(p, 0.0, dir, tMax));
    // Single source, p(select)=1. Inverse directional PDF = 2*pi*span.
    let cosine = max(0.0, dot(n, dir));
    var coverage = select(0.0, 1.0, visible);
    // Accumulate only visibility, never color or irradiance. The source can
    // change brightness instantly. Drop samples from another surface or light.
    let prev = history[index];
    var first = coverage;
    if (prev.id == sphere.id.x && distance(prev.receiver, p) < 0.001 * distance(p, rcFrame.eye)
        && distance(prev.emitter, sphere.center) < 0.5 * sphere.radius) {
        // Two short averages suppress alternating occlusion with a shorter
        // tail than one long average. Both start at the first actual sample.
        let old = unpack2x16float(prev.stages);
        first = mix(coverage, old.x, RETAIN);
        coverage = mix(first, old.y, RETAIN);
    }
    history[index] = SphereHistory(p, pack2x16float(vec2f(first, coverage)), sphere.center, sphere.id.x);
    return vec4f(coverage, cosine * 6.283185307 * span, distance(p, rcFrame.eye), 1.0);
}

@compute @workgroup_size(8, 8)
fn rcTraceSphere(@builtin(global_invocation_id) id: vec3u) {
    if (all(id.xy < textureDimensions(visibility))) {
        let index = id.x + id.y * textureDimensions(visibility).x;
        let value = rcVisibility(id.xy, index);
        if (value.w == 0.0) { history[index].id = 0u; }
        textureStore(visibility, id.xy, value);
    }
}
`;

function resolve(diagnostics: boolean, many: boolean, listBinding: number, depthTiles = false, parallel = false) {
    return /* wgsl */ `
${many ? emitterResolve(listBinding, depthTiles, parallel) : '@group(1) @binding(4) var visibility: texture_2d<f32>;'}
@group(1) @binding(5) var base: texture_2d<f32>;
@group(1) @binding(6) var result: texture_storage_2d<rgba16float, write>;
${diagnostics ? `
@group(1) @binding(7) var raw: texture_2d<f32>;
@group(1) @binding(8) var total: texture_storage_2d<rgba16float, write>;
@group(1) @binding(9) var isolated: texture_storage_2d<rgba16float, write>;` : ''}

${many ? '' : `fn rcDirectSphere(pixel: vec2u) -> vec3f {
    if (sphere.id.x == 0u || rcIsSkyPixel(pixel)) { return vec3f(0); }
    let p = rcTransformPointProjection((vec2f(pixel) + 0.5) / vec2f(rcFrame.bufferDimensions), rcLoadDepth(pixel));
    let delta = sphere.center - p;
    let d = length(delta);
    let facing = dot(rcLoadNormal(pixel), delta);
    if (d <= sphere.radius || facing <= -sphere.radius) { return vec3f(0); }
    let eye = distance(p, rcFrame.eye);
    let grid = (vec2f(pixel) - f32(PITCH / 2u)) / f32(PITCH);
    let f = fract(grid);
    var sum = vec3f(0);
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2u(i & 1u, i >> 1u);
        let tile = clamp(vec2i(floor(grid)) + vec2i(corner), vec2i(0), vec2i(textureDimensions(visibility)) - 1);
        let s = textureLoad(visibility, tile, 0);
        let w = select(1.0 - f, f, corner == vec2u(1));
        let depth = saturate(1.0 - abs(eye - s.z) / max(0.01, eye * 0.035));
        sum += w.x * w.y * depth * s.w * vec3f(s.x, s.x * s.y, 1);
    }
    // For a cone above the horizon integrate the cosine exactly and reconstruct
    // visibility. Their product approximates the integral at partial occlusion.
    // A clipped cone keeps the sampled positive cosine and its solid angle.
    let ratio = sphere.radius / d;
    let projected = 3.141592654 * ratio * ratio * (facing / d);
    return sphere.radiance * select(sum.y, sum.x * projected, facing >= sphere.radius) / max(sum.z, 1e-5);
}`}

@compute @workgroup_size(8, 8)
fn rcResolveSphere(@builtin(global_invocation_id) id: vec3u${depthTiles ? ', @builtin(local_invocation_index) lane: u32' : ''}) {
    ${depthTiles ? 'let mask = rcDepthMask(id.xy, lane);' : ''}
    if (any(id.xy >= rcFrame.bufferDimensions)) { return; }
    let add = vec4f(${many ? 'rcDirectEmitters' : 'rcDirectSphere'}(id.xy${depthTiles ? ', mask' : ''}), 0);
    textureStore(result, id.xy, textureLoad(base, id.xy, 0) + add);
    ${diagnostics ? `textureStore(total, id.xy, textureLoad(raw, id.xy, 0) + add);
    textureStore(isolated, id.xy, add);` : ''}
}
`;
}

export class SphereLighting {
    readonly uniform: GPUBuffer;
    outputs: { filtered: GPUTexture; raw?: GPUTexture; direct?: GPUTexture; comparison?: GPUTexture } | null = null;
    private visibility?: GPUTexture;
    private history?: GPUBuffer;
    private lists?: GPUTexture;
    private invalidation?: GPUBuffer;
    private reuse?: EmitterReuse;
    private activePairs = 0;
    private previousCount = 0;
    private depthFirst = false;
    private pendingReset = false;
    private triangles?: GPUBuffer;
    private table?: EmitterTable;
    private readonly singleSlot = new Set<number>();
    private maxRays = 0;
    bytes = 48;

    get stats() {
        return {
            'explicit emitters': this.table?.slots.size ?? this.singleSlot.size,
            'emitter candidates': this.table?.candidateCount ?? 0,
            'emitter triangles': this.table?.triangleCount ?? 0,
            'hit-only overflow': this.table?.skipped ?? 0,
            'shadow rays at most': this.maxRays,
            'blocker boxes': this.reuse?.boxCount ?? 0,
        };
    }

    static async create(context: TechniqueContext, options: SphereLightingOptions | EmitterLightingOptions) {
        const many = 'sources' in options;
        const period = many ? options.visibilityPeriod ?? 0 : 0;
        if (!Number.isInteger(period) || period < 0 || period > 4) throw new RangeError('Expected visibility period from 0 to 4');
        if (period && many && options.adaptiveVisibility) throw new Error('Choose either adaptive visibility or visibility reuse');
        if (many && (options.cornerWeights || options.edgeWeights) && !options.surfaceWeights) throw new Error('Corner weights require surface weights');
        if (many && options.arrivalShadows && period !== 1)
            throw new Error('Arrival shadows require visibilityPeriod=1');
        if (many && options.shadowTransmission && !context.queries.rays.capabilities.shadowTransmission)
            throw new Error('Shadow transmission requires backend support');
        if (many && options.stableVisibility && !period) throw new Error('Stable visibility requires visibilityPeriod >= 1');
        const pitch = many ? 6 : options.pitch ?? 6;
        if (many) lightGrid(1, 1, options.capacity ?? 8, options.maxShadowRays ?? 96000, !!options.adaptiveVisibility);
        if (!Number.isInteger(pitch) || pitch < 1 || pitch > 64) throw new RangeError('Sphere pitch must be an integer between 1 and 64');
        const diagnostics = !!options.diagnostics;
        const retain = options.visibilityHistory ?? 0.68;
        if (!(retain >= 0 && retain < 1)) throw new RangeError('Visibility history must be in [0, 1)');
        const viewDimension = many ? '2d-array' : '2d';
        const read = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: 4, texture: { sampleType: 'unfilterable-float', viewDimension: binding === 4 ? viewDimension : '2d' } });
        const write = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: 4, storageTexture: { format: 'rgba16float', viewDimension: binding === 4 ? viewDimension : '2d' } });
        const compile = (entryPoint: string, body: string, entries: GPUBindGroupLayoutEntry[]) => context.kernels.computeKernel({
            label: 'radiance-cache/' + entryPoint, code: common + (many ? `const STABLE_VISIBILITY = ${!!options.stableVisibility};\n` + emitterCommon(options.geometricNormals !== false, !!options.surfaceWeights) : sphereUniform) + `\nconst PITCH = ${pitch}u;\n` + body, entryPoint,
            modules: entryPoint.startsWith('rcTrace') ? [context.shade.module] : [],
            ownGroups: [{ entries: [UNIFORM_ENTRY, read(1), read(2), { binding: 3, visibility: 4, buffer: { type: 'uniform' } }, ...entries] }],
        });
        const paired = many && !!options.compareResolve;
        if (paired && diagnostics) throw new Error('Compare filtered emitter outputs without isolated diagnostics');
        const depthTiles = many && !!options.depthTiles;
        const parallel = depthTiles && !!options.parallelTaps;
        const listBinding = many && (!depthTiles || (paired && !parallel)) && options.tileLists ? (diagnostics ? 10 : 7) : 0;
        const compileResolve = (binding: number, depth: boolean, unroll = false) => compile('rcResolveSphere', resolve(diagnostics, many, binding, depth, unroll), [
            read(4), read(5), write(6), ...(diagnostics ? [read(7), write(8), write(9)] : []),
            ...(binding ? [{ binding, visibility: 4, texture: { sampleType: 'uint' as const } }] : []),
        ]);
        const [a, b, comparison, lists] = await Promise.all([
            compile(many ? 'rcTraceEmitters' : 'rcTraceSphere', `const RETAIN: f32 = ${retain}f;\nconst ADAPTIVE = ${many && !!options.adaptiveVisibility};\n` + (many ? emitterTrace(period, !!context.queries.rays.capabilities.stochasticAlphaFeedback, options.cornerWeights || !!options.edgeWeights, options.edgeWeights, options.shadowTransmission, options.arrivalShadows) : trace), [
                write(4), { binding: 5, visibility: 4, buffer: { type: 'storage' } },
                ...(many ? [{ binding: 6, visibility: 4, buffer: { type: 'read-only-storage' as const } }] : []),
                ...(period ? [{ binding: 7, visibility: 4, buffer: { type: 'uniform' as const } }] : []),
            ]),
            compileResolve(listBinding, depthTiles && (!paired || parallel), parallel && !paired),
            paired && depthTiles ? compileResolve(0, true, parallel) : undefined,
            listBinding ? context.kernels.computeKernel({
                label: 'radiance-cache/rcBuildLightLists', code: emitterLists(many && !!options.surfaceWeights), entryPoint: 'rcBuildLightLists', modules: [],
                ownGroups: [{ entries: [
                    { ...read(4), binding: 0 },
                    { binding: 1, visibility: 4, storageTexture: { access: 'write-only', format: 'r32uint' } },
                    { binding: 2, visibility: 4, buffer: { type: 'uniform' } },
                ] }],
            }) : undefined,
        ]);
        return new SphereLighting(context, { ...options }, pitch, diagnostics, a, b, lists, paired ? comparison ?? b : undefined);
    }

    private constructor(private context: TechniqueContext, private options: SphereLightingOptions | EmitterLightingOptions, private pitch: number, private diagnostics: boolean, private traceKernel: ComputeKernel, private resolveKernel: ComputeKernel, private listKernel?: ComputeKernel, private comparisonKernel?: ComputeKernel) {
        if ('sources' in options) {
            this.table = new EmitterTable();
            this.bytes = TABLE_BYTES;
        }
        if ('sources' in options && options.visibilityPeriod) {
            this.reuse = new EmitterReuse();
            this.invalidation = context.device.createBuffer({ size: REUSE_BYTES, usage: 0x48, label: 'radiance-cache/emitter changes' });
            this.bytes += REUSE_BYTES;
        }
        this.uniform = context.device.createBuffer({ size: this.table ? TABLE_BYTES : 48, usage: 0x48, label: 'radiance-cache/sphere' });
    }

    get needsSceneChanges() { return !!this.reuse; }

    update(enabled: boolean, frame?: TechniqueFrame) {
        const { device } = this.context;
        if ('sources' in this.options && this.table) {
            const table = this.table;
            const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
            table.pack(enabled ? this.options.sources() : [], this.options.capacity ?? 8, Math.floor(limit / TRIANGLE_BYTES));
            if (this.invalidation && this.reuse && frame) {
                device.queue.writeBuffer(this.invalidation, 0, this.reuse.pack(table, frame.changes, frame.frame, this.options.arrivalShadows));
            }
            const size = Math.max(1, table.candidateCount) * TRIANGLE_BYTES;
            if (!this.triangles || this.triangles.size < size) {
                this.bytes -= this.triangles?.size ?? 0;
                this.triangles?.destroy();
                this.triangles = device.createBuffer({ size, usage: 0x88, label: 'radiance-cache/emitter triangles' });
                this.bytes += size;
            }
            if (table.triangleCount) device.queue.writeBuffer(this.triangles, 0, table.triangles, 0, size / 4);
            // Grid dimensions are filled in encode once the screen size is known.
            return table.slots;
        }
        const source = enabled && 'source' in this.options ? this.options.source() : null;
        this.singleSlot.clear();
        if (source) this.singleSlot.add(source.instance);
        device.queue.writeBuffer(this.uniform, 0, sphereWords(source));
        return this.singleSlot;
    }

    encode(encoder: GPUCommandEncoder, frame: GPUBuffer, depth: GPUTextureView, normal: GPUTextureView, raw: GPUTexture, filtered: GPUTexture) {
        const { device, timer } = this.context;
        const { width, height } = filtered;
        const many = 'sources' in this.options ? this.options : null;
        const layers = many ? (many.capacity ?? 8) : 1;
        const grid = many ? lightGrid(width, height, layers, many.maxShadowRays ?? 96000, !!many.adaptiveVisibility) : null;
        const w = grid?.w ?? Math.ceil(width / this.pitch), h = grid?.h ?? Math.ceil(height / this.pitch);
        const active = this.table?.slots.size ?? 1;
        this.activePairs = w * h * active;
        const stride = this.reuse ? 64 : 32;
        this.maxRays = w * h * active * (many?.adaptiveVisibility ? 2 : 1);
        if (grid && this.table) {
            this.table.words.set([grid.pitch, w, h], 1);
            device.queue.writeBuffer(this.uniform, 0, this.table.words);
        }
        if (!this.visibility || !this.history || this.outputs?.filtered.width !== width || this.outputs.filtered.height !== height) {
            this.clear();
            const texture = (label: string, x = width, y = height, z = 1) => {
                this.bytes += x * y * z * 8;
                return device.createTexture({ label: 'radiance-cache/sphere ' + label, size: [x, y, z], format: 'rgba16float', usage: 0x0d });
            };
            const size = w * h * layers * stride;
            if (size > Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)) {
                throw new RangeError('Sphere history exceeds device limits. Increase the visibility grid pitch.');
            }
            this.history = device.createBuffer({ label: 'radiance-cache/sphere history', size, usage: this.reuse ? 0x8c : 0x88 });
            if (this.listKernel) {
                this.lists = device.createTexture({ label: 'radiance-cache/light lists', size: [w + 1, h + 1], format: 'r32uint', usage: 0x0d });
                this.bytes += (w + 1) * (h + 1) * 4;
            }
            this.bytes += this.history.size;
            this.visibility = texture('visibility', w, h, layers);
            this.outputs = {
                filtered: texture('filtered'),
                ...(this.comparisonKernel ? { comparison: texture('comparison') } : {}),
                ...(this.diagnostics ? { raw: texture('raw'), direct: texture('direct') } : {}),
            };
        }
        const run = (name: string, kernel: ComputeKernel, x: number, y: number, textures: GPUTexture[], history?: GPUBuffer) => {
            const resources = [{ buffer: frame }, depth, normal, { buffer: this.uniform }, ...textures.map(t => t.createView(many && t === this.visibility ? { dimension: '2d-array' } : {})),
                ...(history ? [{ buffer: history }] : []), ...(history && this.triangles ? [{ buffer: this.triangles }] : []),
                ...(history && this.invalidation ? [{ buffer: this.invalidation }] : []),
                ...(!history && this.lists && kernel === this.resolveKernel ? [this.lists.createView()] : [])];
            const group = device.createBindGroup({ layout: kernel.ownLayouts[0], entries: resources.map((resource, binding) => ({ resource, binding })) });
            const pass = beginTimedPass(encoder, timer, name);
            kernel.bind(pass);
            pass.setBindGroup(1, group);
            pass.dispatchWorkgroups(Math.ceil(x / 8), Math.ceil(y / 8), history ? active : 1);
            pass.end();
        };
        if (this.pendingReset) {
            encoder.clearBuffer(this.history);
            this.pendingReset = false;
        }
        if (active < this.previousCount) {
            // An absent slot must not resurrect old visibility on reentry.
            encoder.clearBuffer(this.history, w * h * active * stride);
        }
        this.previousCount = active;
        if (active) run(many ? 'TraceEmitters' : 'TraceSphere', this.traceKernel, w, h, [this.visibility], this.history);
        if (this.lists && this.listKernel && active) {
            const group = device.createBindGroup({ layout: this.listKernel.ownLayouts[0], entries: [
                { binding: 0, resource: this.visibility.createView({ dimension: '2d-array' }) },
                { binding: 1, resource: this.lists.createView() },
                { binding: 2, resource: { buffer: this.uniform } },
            ] });
            const pass = beginTimedPass(encoder, timer, 'BuildLightLists');
            this.listKernel.bind(pass);
            pass.setBindGroup(1, group);
            pass.dispatchWorkgroups(Math.ceil((w + 1) / 8), Math.ceil((h + 1) / 8));
            pass.end();
        }
        const out = this.outputs;
        const visibility = this.visibility;
        const dispatch = (name: string, kernel: ComputeKernel, target: GPUTexture) =>
            run(name, kernel, width, height, [visibility, filtered, target, ...(out.raw && out.direct ? [raw, out.raw, out.direct] : [])]);
        // Same visibility, camera, geometry and indirect input. Flip order
        // each frame to expose cache and scheduling effects in the timings.
        if (this.comparisonKernel && out.comparison && this.depthFirst)
            dispatch('ResolveDepthFirst', this.comparisonKernel, out.comparison);
        dispatch(many ? 'ResolveEmitters' : 'ResolveSphere', this.resolveKernel, out.filtered);
        if (this.comparisonKernel && out.comparison && !this.depthFirst)
            dispatch('ResolveDepthLast', this.comparisonKernel, out.comparison);
        if (this.comparisonKernel) this.depthFirst = !this.depthFirst;
    }

    /** Optional single-frame audit. Never map history during a timed run. */
    async readWork() {
        if (!this.reuse || !this.history || !this.activePairs) return null;
        const { device } = this.context;
        const pairs = this.activePairs;
        const list = this.lists;
        const stride = list ? Math.ceil(list.width / 64) * 64 : 0;
        const size = pairs * 64;
        const layers = this.previousCount;
        const copy = device.createBuffer({ size: size + stride * (list?.height ?? 0) * 4, usage: 0x09 });
        try {
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(this.history, 0, copy, 0, size);
            if (list) encoder.copyTextureToBuffer({ texture: list }, { buffer: copy, offset: size, bytesPerRow: stride * 4 }, [list.width, list.height]);
            device.queue.submit([encoder.finish()]);
            await copy.mapAsync(1);
            const words = new Uint32Array(copy.getMappedRange());
            const counts = [0, 0, 0, 0];
            let stochastic = 0;
            for (let i = 0; i < pairs; i++) {
                const valid = words[i * 16 + 7] !== 0;
                counts[valid ? words[i * 16 + 11] : 0]++;
                if (valid) stochastic += words[i * 16 + 15];
            }
            let listFraction: number | undefined;
            if (list && layers) {
                let kept = 0;
                for (let y = 0; y < list.height; y++) for (let x = 0; x < list.width; x++) {
                    let mask = words[size / 4 + y * stride + x];
                    while (mask) {
                        kept++;
                        mask &= mask - 1;
                    }
                }
                listFraction = kept / (layers * list.width * list.height);
            }
            return { pairs, stochastic, listFraction, inactive: counts[0], traced: counts[1], stationary: counts[2], staggered: counts[3] };
        } finally { copy.destroy(); }
    }

    invalidateVisibility() {
        this.reuse?.reset();
    }

    reset() {
        this.invalidateVisibility();
        this.pendingReset = true;
    }

    private clear() {
        this.previousCount = 0;
        this.lists?.destroy();
        this.lists = undefined;
        this.history?.destroy();
        this.history = undefined;
        this.visibility?.destroy();
        this.outputs?.comparison?.destroy();
        this.outputs?.filtered.destroy();
        this.outputs?.raw?.destroy();
        this.outputs?.direct?.destroy();
        this.outputs = null;
        this.visibility = undefined;
        this.bytes = this.uniform.size + (this.invalidation?.size ?? 0) + (this.triangles?.size ?? 0);
    }

    dispose() {
        this.clear();
        this.triangles?.destroy();
        this.invalidation?.destroy();
        this.uniform.destroy();
    }
}
