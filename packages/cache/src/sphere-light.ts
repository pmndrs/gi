import { EmitterTable, TABLE_BYTES, TRIANGLE_BYTES, lightGrid, type EmitterLightingOptions } from './emitter-table.ts';
import { emitterCommon, EMITTER_TRACE, EMITTER_RESOLVE } from './wgsl/emitter-lighting.ts';
import type { TechniqueContext } from '@pmndrs/gi-core/platform/contract/technique';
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

function resolve(diagnostics: boolean, many: boolean) {
    return /* wgsl */ `
${many ? EMITTER_RESOLVE : '@group(1) @binding(4) var visibility: texture_2d<f32>;'}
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
fn rcResolveSphere(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= rcFrame.bufferDimensions)) { return; }
    let add = vec4f(${many ? 'rcDirectEmitters' : 'rcDirectSphere'}(id.xy), 0);
    textureStore(result, id.xy, textureLoad(base, id.xy, 0) + add);
    ${diagnostics ? `textureStore(total, id.xy, textureLoad(raw, id.xy, 0) + add);
    textureStore(isolated, id.xy, add);` : ''}
}
`;
}

export class SphereLighting {
    readonly uniform: GPUBuffer;
    outputs: { filtered: GPUTexture; raw?: GPUTexture; direct?: GPUTexture } | null = null;
    private visibility?: GPUTexture;
    private history?: GPUBuffer;
    private previousCount = 0;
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
        };
    }

    static async create(context: TechniqueContext, options: SphereLightingOptions | EmitterLightingOptions) {
        const many = 'sources' in options;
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
            label: 'radiance-cache/' + entryPoint, code: common + (many ? emitterCommon(options.geometricNormals !== false) : sphereUniform) + `\nconst PITCH = ${pitch}u;\n` + body, entryPoint,
            modules: entryPoint.startsWith('rcTrace') ? [context.shade.module] : [],
            ownGroups: [{ entries: [UNIFORM_ENTRY, read(1), read(2), { binding: 3, visibility: 4, buffer: { type: 'uniform' } }, ...entries] }],
        });
        const [a, b] = await Promise.all([
            compile(many ? 'rcTraceEmitters' : 'rcTraceSphere', `const RETAIN: f32 = ${retain}f;\nconst ADAPTIVE = ${many && !!options.adaptiveVisibility};\n` + (many ? EMITTER_TRACE : trace), [
                write(4), { binding: 5, visibility: 4, buffer: { type: 'storage' } },
                ...(many ? [{ binding: 6, visibility: 4, buffer: { type: 'read-only-storage' as const } }] : []),
            ]),
            compile('rcResolveSphere', resolve(diagnostics, many), [read(4), read(5), write(6), ...(diagnostics ? [read(7), write(8), write(9)] : [])]),
        ]);
        return new SphereLighting(context, { ...options }, pitch, diagnostics, a, b);
    }

    private constructor(private context: TechniqueContext, private options: SphereLightingOptions | EmitterLightingOptions, private pitch: number, private diagnostics: boolean, private traceKernel: ComputeKernel, private resolveKernel: ComputeKernel) {
        if ('sources' in options) {
            this.table = new EmitterTable();
            this.bytes = TABLE_BYTES;
        }
        this.uniform = context.device.createBuffer({ size: this.bytes, usage: 0x48, label: 'radiance-cache/sphere' });
    }

    update(enabled: boolean) {
        const { device } = this.context;
        if ('sources' in this.options && this.table) {
            const table = this.table;
            const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
            table.pack(enabled ? this.options.sources() : [], this.options.capacity ?? 8, Math.floor(limit / TRIANGLE_BYTES));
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
            const size = w * h * layers * 32;
            if (size > Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)) {
                throw new RangeError('Sphere history exceeds device limits. Increase the visibility grid pitch.');
            }
            this.history = device.createBuffer({ label: 'radiance-cache/sphere history', size, usage: 0x88 });
            this.bytes += this.history.size;
            this.visibility = texture('visibility', w, h, layers);
            this.outputs = { filtered: texture('filtered'), ...(this.diagnostics ? { raw: texture('raw'), direct: texture('direct') } : {}) };
        }
        const run = (name: string, kernel: ComputeKernel, x: number, y: number, textures: GPUTexture[], history?: GPUBuffer) => {
            const resources = [{ buffer: frame }, depth, normal, { buffer: this.uniform }, ...textures.map(t => t.createView(many && t === this.visibility ? { dimension: '2d-array' } : {})),
                ...(history ? [{ buffer: history }] : []), ...(history && this.triangles ? [{ buffer: this.triangles }] : [])];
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
            encoder.clearBuffer(this.history, w * h * active * 32);
        }
        this.previousCount = active;
        if (active) run(many ? 'TraceEmitters' : 'TraceSphere', this.traceKernel, w, h, [this.visibility], this.history);
        const out = this.outputs;
        run(many ? 'ResolveEmitters' : 'ResolveSphere', this.resolveKernel, width, height, [this.visibility, filtered, out.filtered, ...(out.raw && out.direct ? [raw, out.raw, out.direct] : [])]);
    }

    reset() {
        this.pendingReset = true;
    }

    private clear() {
        this.previousCount = 0;
        this.history?.destroy();
        this.history = undefined;
        this.visibility?.destroy();
        this.outputs?.filtered.destroy();
        this.outputs?.raw?.destroy();
        this.outputs?.direct?.destroy();
        this.outputs = null;
        this.visibility = undefined;
        this.bytes = this.uniform.size + (this.triangles?.size ?? 0);
    }

    dispose() {
        this.clear();
        this.triangles?.destroy();
        this.uniform.destroy();
    }
}
