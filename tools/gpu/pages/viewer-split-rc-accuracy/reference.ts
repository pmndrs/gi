/**
 * The path-traced answer `viewer-split-rc-accuracy` compares the techniques
 * with, over a platform's own tracer and hit shading: the irradiance E at
 * the surface a pixel shows, about the normal the renderer hands GI there.
 *
 * Two kernels, on the platform the techniques run on (so the reference sees
 * the very scene copy, materials, lights and sky they see):
 *
 * 1. **Match** (once a view). For each sample pixel, the position Split RC
 *    rebuilt from three's depth (`SplitRcTechnique.worldPositions`) and
 *    three's world normal there (the screen inputs' `giNormal`, normal maps
 *    included) are read, and a ray from the camera towards the position
 *    finds GI's own first surface on that line. If it is the surface three
 *    drew (within a depth tolerance) the sample is kept, with GI's exact hit
 *    point, its material slot and albedo; if GI's first surface is nearer
 *    (a cut-out GI reads as solid) or missing (a mesh GI leaves out) the
 *    sample is not compared, and counted (`SAMPLE_STATUS`). Nor is a sample
 *    with another surface in front of it nearer than Split RC lifts its
 *    rays' starts ({@link GapClearance}): the glowing Cornell panel hangs
 *    2 mm under the ceiling, and a sample on the ceiling's sliver behind it
 *    sees the panel's back face to the reference and nothing to Split RC,
 *    whose rays start 12.5 mm down, below the panel.
 * 2. **Paths** (many passes). From each kept sample, cosine-weighted paths
 *    about the G-buffer normal: E = π × the mean radiance they bring back.
 *    The paths start at GI's hit point, pushed off the surface to the side
 *    the G-buffer normal points to (on a leaf card whose bent normal faces
 *    away from the camera, that is the card's far side), so a path never
 *    starts behind the surface it integrates over.
 *
 * What a path brings back is the same quantity the techniques store: the
 * sky on a miss, and at each hit what the surface emits plus the direct
 * light of every light group it reflects (`giDirectIrradiance`, shadow rays
 * included), carried on by the hit's albedo for the next bounce. Back faces
 * are shaded like front faces (Split RC's rays do the same; Cycles shades
 * both sides). Textures are read at mip 0 (cone spread 0). No light's direct
 * light at the sample itself: three draws that, and no technique's E holds
 * it. Paths stop after `bounces` rays with no Russian roulette, so light
 * that needs more bounces is missing; the kernel keeps the last ray's share
 * apart (`lastBounce`) to show how much the cut leaves out.
 *
 * The estimator is `ddgi-shared/path-tracer.ts`'s (checked against Cycles on
 * Sponza, NOTES), with the start point and the last-bounce split added; its
 * per-point lanes are dropped for one path a sample a pass, so a pass stays
 * short on any scene (the Metal watchdog ends a long submit).
 *
 * Each pass adds into one of two halves (even and odd passes), so the
 * reference's own noise can be read from how far the halves differ.
 */

import type { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { LIGHT_GROUP_COUNT } from '../../../../packages/core/src/platform/contract/scene.ts';
import { readBuffer } from '../ddgi-shared/harness.ts';
import { SAMPLE_STATUS, type SampleGrid } from './numbers.ts';

/** Bytes of one `AccuracySample`: five vec4s (origin, normal, albedo, surface, info). */
const SAMPLE_BYTES = 80;
/** Per sample: the even passes' sum, the odd passes' sum, the last bounce's sum (each a vec4f). */
const SUMS_PER_SAMPLE = 3;
/** Passes submitted before waiting for the GPU: keeps the queue short without a wait after every pass. */
const PASSES_PER_WAIT = 4;

/**
 * How far in front of a sample another surface may lie before the sample is
 * left out as in a gap (`SAMPLE_STATUS.inGap`): Split RC's ray lift there,
 * `RAY_ORIGIN_OFFSET` of the first cascade's spacing in the sample's level
 * of detail (`hitRay()` in `bounce-rule.ts`; the screen's rays are lifted
 * alike). Levels as `levelOf()` in `cells.ts` works them out: the finer
 * level where two blend, the last past it.
 *
 * A limit of this way of measuring: the clearance doubles with every level,
 * as the lift does. It is 5% of the level's spacing. With a 6.25 cm first
 * spacing that is 3 mm in the first level and 5 cm in the fifth (level 4).
 * With a 25 cm spacing it is 12.5 mm and 20 cm. Far from the camera it
 * leaves out samples in gaps that are ordinary detail to the path tracer,
 * such as the floor under a low cabinet. So the bias the page reports
 * leaves out what Split RC gets wrong there. The share left out is
 * reported for each view (`inGapShare`): 0.1% of the glowing Cornell
 * panel's samples, 0.2 to 0.9% on Sponza and Bistro, and none in Cornell
 * point or two-room (Apple M5 Pro).
 */
export interface GapClearance {
    /** The lift in the first level of detail, in metres: the first spacing times `RAY_ORIGIN_OFFSET`. */
    readonly firstLevelLift: number;
    /** The Chebyshev distance from the camera the first level covers; each further level doubles it. */
    readonly levelDistance: number;
    readonly levels: number;
}

/** Within how far of three's depth GI's first surface counts as the same surface. */
export interface MatchTolerance {
    /** A share of the distance from the camera. */
    readonly relative: number;
    /** Metres. */
    readonly absolute: number;
}

export interface PathOptions {
    /** Paths per sample. */
    readonly paths: number;
    /** Rays per path, the first included. */
    readonly bounces: number;
    /** Varies the random numbers between runs. */
    readonly seed: number;
}

/** The match's result for every sample, read back. */
export interface MatchedSamples {
    /** `SAMPLE_STATUS` per sample. */
    readonly status: Uint32Array;
    /** Material slot per sample (matched samples only; 0 elsewhere). */
    readonly slots: Uint32Array;
    /** GI's albedo per sample, interleaved RGB. */
    readonly albedo: Float32Array;
    /** Three's surface point per sample (from depth), interleaved xyz: where a renderer asks a technique for E. */
    readonly positions: Float32Array;
    /** The G-buffer normal per sample, interleaved xyz. */
    readonly normals: Float32Array;
    /** 1 where the G-buffer normal faces away from the side of the surface the camera sees. */
    readonly normalAway: Uint8Array;
}

/** The reference's irradiance per sample, interleaved RGB (E, not radiance). */
export interface ReferenceIrradiance {
    readonly total: Float32Array;
    /** From the even passes alone, and from the odd ones: two independent half estimates. */
    readonly evenHalf: Float32Array;
    readonly oddHalf: Float32Array;
    /** What the last ray of the paths added: light that took `bounces − 1` reflections to arrive. */
    readonly lastBounce: Float32Array;
    readonly paths: number;
}

const SAMPLE_WGSL = /* wgsl */ `
struct AccuracySample {
    origin: vec4f,  // xyz: where paths start (GI's hit, pushed to the normal's side); w: GI's hit distance from the camera
    normal: vec4f,  // xyz: the G-buffer normal paths are cosine-weighted about; w: three's distance from the camera
    albedo: vec4f,  // xyz: GI's albedo at the hit
    surface: vec4f, // xyz: three's surface point (from depth)
    info: vec4u,    // x: status; y: material slot; z: 1 when the normal faces away from the camera's side; w: unused
}
const ACCURACY_SKY: u32 = ${SAMPLE_STATUS.sky}u;
const ACCURACY_MATCHED: u32 = ${SAMPLE_STATUS.matched}u;
const ACCURACY_GI_NEARER: u32 = ${SAMPLE_STATUS.giNearer}u;
const ACCURACY_GI_FARTHER: u32 = ${SAMPLE_STATUS.giFarther}u;
const ACCURACY_IN_GAP: u32 = ${SAMPLE_STATUS.inGap}u;
`;

const MATCH_WGSL = /* wgsl */ `
${SAMPLE_WGSL}
struct MatchSettings {
    camera: vec4f,  // xyz: the camera's world position
    grid: vec4u,    // x, y: sample columns and rows; z: stride in pixels
    tolerance: vec4f, // x: relative to the distance; y: metres
    gap: vec4f,       // x: Split RC's ray lift in the first level of detail; y: the first level's reach; z: levels
}

// Split RC's ray lift at a point: the first level's, doubled with each level of detail the point is in
// (GapClearance in reference.ts).
fn gapClearance(position: vec3f) -> f32 {
    let offset = abs(position - matchSettings.camera.xyz);
    let chebyshev = max(offset.x, max(offset.y, offset.z));
    let level = clamp(ceil(log2(max(chebyshev / matchSettings.gap.y, 1.0e-6))), 0.0, matchSettings.gap.z - 1.0);
    return matchSettings.gap.x * exp2(level);
}
@group(1) @binding(0) var<uniform> matchSettings: MatchSettings;
@group(1) @binding(1) var matchPositions: texture_2d<f32>;
@group(1) @binding(2) var matchNormals: texture_2d<f32>;
@group(1) @binding(3) var<storage, read_write> matchSamples: array<AccuracySample>;

@compute @workgroup_size(64)
fn matchSurfaces(@builtin(global_invocation_id) id: vec3u) {
    let columns = matchSettings.grid.x;
    let index = id.x;
    if (index >= columns * matchSettings.grid.y) {
        return;
    }
    let stride = matchSettings.grid.z;
    // The middle pixel of the sample's stride x stride cell.
    let pixel = vec2u(index % columns, index / columns) * stride + vec2u(stride / 2u);
    var record: AccuracySample;
    record.info = vec4u(ACCURACY_SKY, 0u, 0u, 0u);
    let position = textureLoad(matchPositions, pixel, 0);
    let normal = textureLoad(matchNormals, pixel, 0).xyz;
    // Alpha 0: nothing drawn (Split RC's positions say so at the far plane).
    if (position.w < 0.5 || dot(normal, normal) < 1.0e-6) {
        matchSamples[index] = record;
        return;
    }
    let gbufferNormal = normalize(normal);
    let toSurface = position.xyz - matchSettings.camera.xyz;
    let rasterDistance = length(toSurface);
    let direction = toSurface / rasterDistance;
    let tolerance = rasterDistance * matchSettings.tolerance.x + matchSettings.tolerance.y;
    record.normal = vec4f(gbufferNormal, rasterDistance);
    record.surface = vec4f(position.xyz, 1.0);
    // GI's first surface along the same line, a little past three's.
    let ray = GiRay(matchSettings.camera.xyz, 0.0, direction, rasterDistance + tolerance);
    let hit = giTraceClosest(ray);
    if (hit.t < 0.0) {
        record.info.x = ACCURACY_GI_FARTHER;
        matchSamples[index] = record;
        return;
    }
    if (hit.t < rasterDistance - tolerance) {
        record.info.x = ACCURACY_GI_NEARER;
        matchSamples[index] = record;
        return;
    }
    // Mip 0: the albedo as authored, not a ray cone's blur of it.
    let surface = giSurfaceAtCone(ray, hit, 0.0);
    // The side of the surface the camera sees; paths start on the side the G-buffer normal points to.
    let cameraSide = giShadeRaySide(surface);
    let away = dot(gbufferNormal, cameraSide) < 0.0;
    let startSide = select(cameraSide, -cameraSide, away);
    record.origin = vec4f(giShadeOffsetRayOrigin(surface.position, startSide), hit.t);
    record.albedo = vec4f(surface.albedo, 0.0);
    record.info = vec4u(ACCURACY_MATCHED, surface.material, select(0u, 1u, away), 0u);
    // Another surface in front of the sample, nearer than Split RC's rays start: a gap (SAMPLE_STATUS.inGap).
    // A lift of 0 keeps every sample (VITE_SPLIT_RC_ACCURACY_GAPS=keep).
    if (matchSettings.gap.x > 0.0) {
        let gapRay = GiRay(record.origin.xyz, 0.0, startSide, gapClearance(surface.position));
        if (giTraceClosest(gapRay).t >= 0.0) {
            record.info.x = ACCURACY_IN_GAP;
        }
    }
    matchSamples[index] = record;
}
`;

const PATH_WGSL = /* wgsl */ `
${SAMPLE_WGSL}
struct PathSettings {
    sampleCount: u32,
    bounces: u32,
    seed: u32,
    passIndex: u32,
}
@group(1) @binding(0) var<uniform> paths: PathSettings;
@group(1) @binding(1) var<storage, read> pathSamples: array<AccuracySample>;
// Per sample: the even passes' rgb sum and path count, the odd passes', and the last ray's rgb sum.
@group(1) @binding(2) var<storage, read_write> pathSums: array<vec4f>;

const PATH_INV_PI: f32 = 0.318309886183791;
const PATH_TWO_PI: f32 = 6.28318530717959;
// Every light group's direct light; the sky reaches a path through its misses only.
const PATH_ALL_LIGHT_GROUPS: u32 = ${(1 << LIGHT_GROUP_COUNT) - 1}u;
// Cone spread 0: textures at mip 0, so the reference's albedo is the authored one.
const PATH_CONE_SPREAD: f32 = 0.0;

// PCG hash (Jarzynski and Olano 2020).
fn pathHash(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
var<private> pathRandomState: u32;
fn pathRandom() -> f32 {
    pathRandomState = pathHash(pathRandomState);
    return f32(pathRandomState >> 8u) * (1.0 / 16777216.0);
}

// Cosine-weighted direction about a unit normal (Malley's method): with this
// density, E = pi x the mean radiance of the directions.
fn pathCosineDirection(normal: vec3f) -> vec3f {
    let u = pathRandom();
    let v = pathRandom();
    let radius = sqrt(u);
    let angle = PATH_TWO_PI * v;
    let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(normal.x) > 0.9);
    let tangent = normalize(cross(helper, normal));
    let bitangent = cross(normal, tangent);
    return normalize(tangent * (radius * cos(angle)) + bitangent * (radius * sin(angle)) + normal * sqrt(max(0.0, 1.0 - u)));
}

struct PathLight {
    total: vec3f,
    // What the path's last ray added (zero when the path ended sooner).
    lastBounce: vec3f,
}

// Radiance arriving at 'origin' from 'direction''s way: the sky on a miss, or
// the first surface's emission and reflected direct light, plus its bounces.
fn pathIncoming(origin: vec3f, direction: vec3f) -> PathLight {
    var rayOrigin = origin;
    var rayDirection = direction;
    var throughput = vec3f(1.0);
    var light = PathLight(vec3f(0.0), vec3f(0.0));
    for (var bounce = 0u; bounce < paths.bounces; bounce++) {
        let ray = GiRay(rayOrigin, 0.0, rayDirection, 1.0e27);
        let hit = giTraceClosest(ray);
        var added: vec3f;
        var ends = false;
        if (hit.t < 0.0) {
            added = throughput * giSkyRadiance(rayDirection);
            ends = true;
        } else {
            // Both sides shaded: giSurfaceAt turns the normal to the ray's side.
            let surface = giSurfaceAtCone(ray, hit, PATH_CONE_SPREAD);
            let direct = giDirectIrradiance(surface, PATH_ALL_LIGHT_GROUPS, vec2f(pathRandom(), pathRandom()));
            added = throughput * (surface.emission + surface.albedo * PATH_INV_PI * direct);
            throughput *= surface.albedo;
            ends = all(throughput == vec3f(0.0));
            rayOrigin = giShadeOffsetRayOrigin(surface.position, giShadeRaySide(surface));
            rayDirection = pathCosineDirection(surface.normal);
        }
        light.total += added;
        if (bounce + 1u == paths.bounces) {
            light.lastBounce = added;
        }
        if (ends) {
            break;
        }
    }
    return light;
}

@compute @workgroup_size(64)
fn tracePaths(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    if (index >= paths.sampleCount) {
        return;
    }
    let record = pathSamples[index];
    if (record.info.x != ACCURACY_MATCHED) {
        return;
    }
    // A different random sequence for every sample and pass.
    pathRandomState = pathHash(index + pathHash(paths.passIndex * 2654435761u + paths.seed));
    let light = pathIncoming(record.origin.xyz, pathCosineDirection(record.normal.xyz));
    let halfSlot = index * ${SUMS_PER_SAMPLE}u + (paths.passIndex & 1u);
    pathSums[halfSlot] += vec4f(light.total, 1.0);
    pathSums[index * ${SUMS_PER_SAMPLE}u + 2u] += vec4f(light.lastBounce, 0.0);
}
`;

type ComputeKernel = Awaited<ReturnType<GIPlatformImpl['kernels']['computeKernel']>>;

const COMPUTE = GPUShaderStage.COMPUTE;

const MATCH_GROUP: GPUBindGroupLayoutDescriptor = {
    label: 'viewer-split-rc-accuracy match',
    entries: [
        { binding: 0, visibility: COMPUTE, buffer: { type: 'uniform' } },
        // Read with textureLoad: rgba32float positions are not filterable.
        { binding: 1, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: COMPUTE, buffer: { type: 'storage' } },
    ],
};

const PATH_GROUP: GPUBindGroupLayoutDescriptor = {
    label: 'viewer-split-rc-accuracy paths',
    entries: [
        { binding: 0, visibility: COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: COMPUTE, buffer: { type: 'storage' } },
    ],
};

/** The match and the paths for one view: `match` first, then `trace`, then `dispose`. */
export class SurfaceReference {
    private samples: GPUBuffer | null = null;
    private sampleCount = 0;

    private constructor(
        private readonly device: GPUDevice,
        private readonly matchKernel: ComputeKernel,
        private readonly pathKernel: ComputeKernel,
    ) {}

    static async create(platform: GIPlatformImpl): Promise<SurfaceReference> {
        const make = (entryPoint: string, code: string, group: GPUBindGroupLayoutDescriptor) =>
            platform.kernels.computeKernel({ label: `viewer-split-rc-accuracy ${entryPoint}`, modules: [platform.shade.module], code, entryPoint, ownGroups: [group] });
        const [matchKernel, pathKernel] = await Promise.all([make('matchSurfaces', MATCH_WGSL, MATCH_GROUP), make('tracePaths', PATH_WGSL, PATH_GROUP)]);
        return new SurfaceReference(platform.device, matchKernel, pathKernel);
    }

    /**
     * Finds GI's surface at every sample of `grid` from three's positions and
     * normals (two screen-sized textures), as the camera at `camera` sees them.
     */
    async match(grid: SampleGrid, camera: readonly [number, number, number], positions: GPUTexture, normals: GPUTexture, tolerance: MatchTolerance, gap: GapClearance): Promise<MatchedSamples> {
        const device = this.device;
        this.samples?.destroy();
        this.sampleCount = grid.columns * grid.rows;
        const bytes = this.sampleCount * SAMPLE_BYTES;
        this.samples = device.createBuffer({ label: 'viewer-split-rc-accuracy samples', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const settings = new ArrayBuffer(64);
        new Float32Array(settings, 0, 4).set([camera[0], camera[1], camera[2], 0]);
        new Uint32Array(settings, 16, 4).set([grid.columns, grid.rows, grid.stride, 0]);
        new Float32Array(settings, 32, 4).set([tolerance.relative, tolerance.absolute, 0, 0]);
        new Float32Array(settings, 48, 4).set([gap.firstLevelLift, gap.levelDistance, gap.levels, 0]);
        const settingsBuffer = device.createBuffer({ label: 'viewer-split-rc-accuracy match settings', size: settings.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(settingsBuffer, 0, settings);
        const group = device.createBindGroup({
            layout: this.matchKernel.ownLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: settingsBuffer } },
                { binding: 1, resource: positions.createView() },
                { binding: 2, resource: normals.createView() },
                { binding: 3, resource: { buffer: this.samples } },
            ],
        });
        const encoder = device.createCommandEncoder({ label: 'viewer-split-rc-accuracy match' });
        const pass = encoder.beginComputePass();
        this.matchKernel.bind(pass);
        pass.setBindGroup(1, group);
        pass.dispatchWorkgroups(Math.ceil(this.sampleCount / 64));
        pass.end();
        device.queue.submit([encoder.finish()]);
        const raw = await readBuffer(device, this.samples, bytes);
        settingsBuffer.destroy();
        const floats = new Float32Array(raw);
        const words = new Uint32Array(raw);
        const count = this.sampleCount;
        const result: MatchedSamples = {
            status: new Uint32Array(count),
            slots: new Uint32Array(count),
            albedo: new Float32Array(count * 3),
            positions: new Float32Array(count * 3),
            normals: new Float32Array(count * 3),
            normalAway: new Uint8Array(count),
        };
        const floatsPerSample = SAMPLE_BYTES / 4;
        for (let sample = 0; sample < count; sample++) {
            const base = sample * floatsPerSample;
            // Fields in AccuracySample order: origin, normal, albedo, surface, info.
            const info = base + 16;
            // A status outside the five means the record layout here and in the WGSL disagree.
            if (words[info] > SAMPLE_STATUS.inGap) throw new Error(`viewer-split-rc-accuracy: sample ${sample} has status ${words[info]}; the sample record's layout is out of step with its WGSL`);
            result.status[sample] = words[info];
            if (words[info] !== SAMPLE_STATUS.matched) continue;
            result.slots[sample] = words[info + 1];
            result.normalAway[sample] = words[info + 2];
            for (let axis = 0; axis < 3; axis++) {
                result.normals[sample * 3 + axis] = floats[base + 4 + axis];
                result.albedo[sample * 3 + axis] = floats[base + 8 + axis];
                result.positions[sample * 3 + axis] = floats[base + 12 + axis];
            }
        }
        return result;
    }

    /** Paths from every matched sample of the last `match`; `onPass` hears after each wait (for a log line). */
    async trace(options: PathOptions, onPass?: (pass: number) => void): Promise<ReferenceIrradiance> {
        const device = this.device;
        const samples = this.samples;
        if (!samples) throw new Error('viewer-split-rc-accuracy: match the samples before tracing paths');
        const count = this.sampleCount;
        const sumBytes = count * SUMS_PER_SAMPLE * 16;
        const sums = device.createBuffer({ label: 'viewer-split-rc-accuracy path sums', size: sumBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        // One settings buffer per pass in flight: a pass's settings are written before its submit and must not change under it.
        const settingsBuffers = Array.from({ length: PASSES_PER_WAIT }, () =>
            device.createBuffer({ label: 'viewer-split-rc-accuracy path settings', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
        );
        const groups = settingsBuffers.map((settingsBuffer) =>
            device.createBindGroup({
                layout: this.pathKernel.ownLayouts[0],
                entries: [
                    { binding: 0, resource: { buffer: settingsBuffer } },
                    { binding: 1, resource: { buffer: samples } },
                    { binding: 2, resource: { buffer: sums } },
                ],
            }),
        );
        for (let pass = 0; pass < options.paths; pass++) {
            const slot = pass % PASSES_PER_WAIT;
            device.queue.writeBuffer(settingsBuffers[slot], 0, new Uint32Array([count, options.bounces, options.seed, pass]));
            const encoder = device.createCommandEncoder({ label: 'viewer-split-rc-accuracy paths' });
            const computePass = encoder.beginComputePass();
            this.pathKernel.bind(computePass);
            computePass.setBindGroup(1, groups[slot]);
            computePass.dispatchWorkgroups(Math.ceil(count / 64));
            computePass.end();
            device.queue.submit([encoder.finish()]);
            if (slot === PASSES_PER_WAIT - 1 || pass === options.paths - 1) {
                await device.queue.onSubmittedWorkDone();
                onPass?.(pass + 1);
            }
        }
        const values = new Float32Array(await readBuffer(device, sums, sumBytes));
        sums.destroy();
        for (const buffer of settingsBuffers) buffer.destroy();

        const total = new Float32Array(count * 3);
        const evenHalf = new Float32Array(count * 3);
        const oddHalf = new Float32Array(count * 3);
        const lastBounce = new Float32Array(count * 3);
        for (let sample = 0; sample < count; sample++) {
            const even = sample * SUMS_PER_SAMPLE * 4;
            const odd = even + 4;
            const last = even + 8;
            const evenPaths = values[even + 3];
            const oddPaths = values[odd + 3];
            const allPaths = evenPaths + oddPaths;
            if (allPaths === 0) continue;
            for (let channel = 0; channel < 3; channel++) {
                // Cosine-weighted directions: E = pi x the mean radiance.
                total[sample * 3 + channel] = (Math.PI * (values[even + channel] + values[odd + channel])) / allPaths;
                evenHalf[sample * 3 + channel] = evenPaths > 0 ? (Math.PI * values[even + channel]) / evenPaths : 0;
                oddHalf[sample * 3 + channel] = oddPaths > 0 ? (Math.PI * values[odd + channel]) / oddPaths : 0;
                lastBounce[sample * 3 + channel] = (Math.PI * values[last + channel]) / allPaths;
            }
        }
        return { total, evenHalf, oddHalf, lastBounce, paths: options.paths };
    }

    dispose(): void {
        this.samples?.destroy();
        this.samples = null;
    }
}
