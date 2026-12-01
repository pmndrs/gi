/**
 * A `SplitRcTransport` (`transport.ts`) on the GI platform: the platform's
 * tracer, sky, lights and textured hit shading. Until pmndrs/gi#129 there was
 * also a stand-alone transport, on `@pmndrs/raytracer`; this is the only one
 * now.
 *
 * One kernel a trace, as DDGI traces: each thread takes a ray, finds its
 * nearest hit with `giTraceClosest`, and shades the hit in the same kernel.
 *
 * - A miss sees the sky (`giSkyRadiance`) and has a distance of -1.
 * - A hit sends back `emission + albedo / pi × direct`, the direct light of
 *   every light group with its shadow rays (`giDirectIrradiance`): emission
 *   plus the lights' reflected light, no bounce. The solver adds the bounce
 *   itself (`bounce.ts`). A hit whose albedo is zero gets no direct light
 *   worked out at all: it would be multiplied by zero.
 * - The result also carries the hit's shading normal, on the ray's side, and
 *   its bounce albedo (`giBounceAlbedo`, capped by the platform's
 *   `bounceAlbedoCap`, which is at most 1), for the second bounce; the cap
 *   keeps it inside the 10 bits a channel the result packs it in.
 * - A ray with no reach (the solver's lane without a ray) is skipped: the
 *   solver marks its lane and never reads its result.
 * - It writes only the result of a lane's record (`SplitRcLane`), never its
 *   source, which is the solver's.
 *
 * Textures are read at the mip a ray's cone covers (`giSurfaceAtCone`). A ray
 * that lands in the last cascade stands for one of that cascade's
 * directions, 4 pi over their number steradians, which is the narrowest
 * cone any ray is used for.
 *
 * The direct light's random numbers follow the ray's lane and the solver's
 * frame (`giDirectRandom`), read from the solver's own frame constants: the
 * kernel adds no buffer of its own.
 *
 * Tracing and shading a ray is one WGSL function, `splitRcTraceAndShade`
 * (`splitRcPlatformTraceWgsl`), which this kernel and the fused
 * trace-and-deposit kernel (`platform-fused-trace.ts`) both call. A
 * technique uses this transport only where the device cannot bind the fused
 * kernel, or when told to (`SplitRcTechnique`).
 */

import { LIGHT_GROUP_COUNT } from '@pmndrs/gi-core/platform/contract/scene';
import type { TechniqueContext } from '@pmndrs/gi-core/platform/contract/technique';
import type { ComputeKernel } from '@pmndrs/gi-core/platform/contract/wgsl';
import { LINEAR_WORKGROUP_SIZE, linearDispatch, SPLIT_RC_LINEAR_DISPATCH_WGSL } from './dispatch.ts';
import { LANE_BYTES, SPLIT_RC_RESULT_WGSL, type SplitRcRayJob, type SplitRcTransport } from './transport.ts';
import { wgslFloat } from './wgsl/math.ts';
import { FRAME_BYTES, SPLIT_RC_FRAME_WGSL } from './wgsl/probes.ts';
import { RAY_BYTES, SPLIT_RC_RAY_WGSL } from './wgsl/rays.ts';
import { GPU_SHADER_STAGE } from './gpu-constants.ts';

/** The kernel's own bindings, in its group 1 (the platform's modules are group 0). */
const TRACE_BINDING = { rays: 0, lanes: 1, frame: 2 } as const;

const COMPUTE = GPU_SHADER_STAGE.COMPUTE;

const TRACE_GROUP: GPUBindGroupLayoutDescriptor = {
    label: 'split-rc/trace group 1',
    entries: [
        { binding: TRACE_BINDING.rays, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: TRACE_BINDING.lanes, visibility: COMPUTE, buffer: { type: 'storage' } },
        { binding: TRACE_BINDING.frame, visibility: COMPUTE, buffer: { type: 'uniform', minBindingSize: FRAME_BYTES } },
    ],
};

/** Every light group's bit: every light reaches the probes. */
const ALL_LIGHT_GROUPS = (1 << LIGHT_GROUP_COUNT) - 1;

const ENTRY_POINT = 'splitRcPlatformTrace';

/** The cone one ray stands for, in radians: sqrt(4 pi / the last cascade's directions). */
export function rayConeSpread(lastCascadeDirections: number): number {
    return Math.sqrt((4 * Math.PI) / lastCascadeDirections);
}

/**
 * Tracing and shading one ray on the platform: `splitRcTraceAndShade(ray,
 * lane) -> SplitRcResult`, which this transport's kernel and the fused
 * kernel share. Whoever includes it declares, before it: the platform's hit
 * shading module (with the scene and the tracer), `SplitRcRay`,
 * `SplitRcResult`, and the solver's frame constants as `splitRcFrame`.
 *
 * @param coneSpread The cone one ray stands for (`rayConeSpread`).
 */
export function splitRcPlatformTraceWgsl(coneSpread: number): string {
    return /* wgsl */ `
const SPLIT_RC_ALL_LIGHT_GROUPS: u32 = ${ALL_LIGHT_GROUPS}u;
const SPLIT_RC_INV_PI: f32 = 0.318309886183791;
// The distance a ray that leaves the scene reports.
const SPLIT_RC_MISS_DISTANCE: f32 = -1.0;
// The cone one ray stands for, in radians: sqrt(4 pi / the last cascade's directions).
const SPLIT_RC_RAY_CONE_SPREAD: f32 = ${wgslFloat(coneSpread)};

// What a ray brings back: the sky for a miss; for a hit, what the surface emits and the lights'
// light it reflects, with the hit's shading normal and bounce albedo. 'lane' seeds the direct
// light's random numbers.
fn splitRcTraceAndShade(stored: SplitRcRay, lane: u32) -> SplitRcResult {
    let ray = GiRay(stored.origin, stored.tMin, stored.direction, stored.tMax);
    let hit = giTraceClosest(ray);
    if (hit.t < 0.0) {
        return SplitRcResult(giSkyRadiance(ray.direction), SPLIT_RC_MISS_DISTANCE, vec3f(0.0), 0u);
    }
    let surface = giSurfaceAtCone(ray, hit, SPLIT_RC_RAY_CONE_SPREAD);
    var radiance = surface.emission;
    // A surface that reflects no diffuse light (black, or a metal) sends back only what it emits: its
    // direct light, the light choice and the shadow rays behind it, would be multiplied by an albedo
    // of zero, so they are skipped (pmndrs/gi#148). The result is the same number: 0 times a finite
    // light is 0, and the emission plus 0 is the emission. The second bounce's light is skipped for
    // such a hit in the same way, by its albedo (wgsl/bounce.ts).
    if (any(surface.albedo > vec3f(0.0))) {
        let direct = giDirectIrradiance(surface, SPLIT_RC_ALL_LIGHT_GROUPS, giDirectRandom(lane, splitRcFrame.frame));
        radiance += surface.albedo * SPLIT_RC_INV_PI * direct;
    }
    return SplitRcResult(radiance, hit.t, surface.normal, splitRcPackAlbedo(giBounceAlbedo(surface)));
}
`;
}

function traceWgsl(coneSpread: number): string {
    return /* wgsl */ `
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${SPLIT_RC_FRAME_WGSL}

@group(1) @binding(${TRACE_BINDING.rays}) var<storage, read> splitRcRays: array<SplitRcRay>;
// The lanes' records: the kernel writes each traced lane's result and leaves its source alone.
@group(1) @binding(${TRACE_BINDING.lanes}) var<storage, read_write> splitRcLanes: array<SplitRcLane>;
// The solver's frame constants: the frame number the direct light's random numbers follow.
@group(1) @binding(${TRACE_BINDING.frame}) var<uniform> splitRcFrame: SplitRcFrame;
${splitRcPlatformTraceWgsl(coneSpread)}

@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn ${ENTRY_POINT}(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&splitRcRays)) {
        return;
    }
    let stored = splitRcRays[lane];
    // A lane without a ray this frame: no reach, nothing to trace, and its result is never read.
    if (stored.tMax <= 0.0) {
        return;
    }
    splitRcLanes[lane].result = splitRcStoredResult(splitRcTraceAndShade(stored, lane));
}
`;
}

export interface SplitRcPlatformTransportOptions {
    /** The solver's frame constants (`SplitRcFrame`, `SplitRcProbes.buffers.frame`). */
    readonly frameConstants: GPUBuffer;
    /** Directions of a probe of the solver's last cascade: each ray's cone for texture mips. */
    readonly lastCascadeDirections: number;
}

export class SplitRcPlatformTransport implements SplitRcTransport {
    /** The bind group of the latest job's buffers: a job's buffers change only with the screen's size. */
    private bound: { rays: GPUBuffer; results: GPUBuffer; count: number; group: GPUBindGroup } | null = null;

    private constructor(
        private readonly device: GPUDevice,
        /** The trace kernel, for tests that compile it and for timing. */
        readonly kernel: ComputeKernel,
        private readonly frameConstants: GPUBuffer,
    ) {}

    /**
     * Compiles the trace kernel with the platform's hit shading (which brings
     * the scene copy and the tracer with it).
     *
     * @throws GILimitError when the platform's modules and the kernel's own
     * buffers need more storage buffers than the device allows.
     */
    static async create(context: TechniqueContext, options: SplitRcPlatformTransportOptions): Promise<SplitRcPlatformTransport> {
        const coneSpread = rayConeSpread(options.lastCascadeDirections);
        const kernel = await context.kernels.computeKernel({
            label: 'split-rc/trace',
            modules: [context.shade.module],
            code: traceWgsl(coneSpread),
            entryPoint: ENTRY_POINT,
            ownGroups: [TRACE_GROUP],
        });
        return new SplitRcPlatformTransport(context.device, kernel, options.frameConstants);
    }

    /** Nothing to do: the platform updates its scene copy and tracer in its own `encode`. */
    beginFrame(): void {}

    encode(encoder: GPUCommandEncoder, job: SplitRcRayJob): void {
        if (job.count === 0) return;
        const pass = encoder.beginComputePass({ label: 'split-rc/trace', timestampWrites: job.timer?.computePass('trace') });
        this.kernel.bind(pass);
        pass.setBindGroup(1, this.groupFor(job));
        pass.dispatchWorkgroups(...linearDispatch(job.count, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    private groupFor(job: SplitRcRayJob): GPUBindGroup {
        const bound = this.bound;
        if (bound && bound.rays === job.rays && bound.results === job.results && bound.count === job.count) return bound.group;
        if (job.count * RAY_BYTES > job.rays.size || job.count * LANE_BYTES > job.results.size) {
            throw new RangeError(`Split RC: a job of ${job.count} rays is larger than its buffers`);
        }
        const group = this.device.createBindGroup({
            label: 'split-rc/trace',
            layout: this.kernel.ownLayouts[0],
            entries: [
                // Bound to the job's rays exactly: arrayLength() is the ray count.
                { binding: TRACE_BINDING.rays, resource: { buffer: job.rays, size: job.count * RAY_BYTES } },
                { binding: TRACE_BINDING.lanes, resource: { buffer: job.results, size: job.count * LANE_BYTES } },
                { binding: TRACE_BINDING.frame, resource: { buffer: this.frameConstants } },
            ],
        });
        this.bound = { rays: job.rays, results: job.results, count: job.count, group };
        return group;
    }
}
