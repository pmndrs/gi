/**
 * A `SplitRcFusedTrace` on the GI platform: one kernel that, for each ray
 * lane, does what the platform transport and the solver's next two passes do
 * one after another (docs/radiance-cascades/PLAN.md, "The fused kernel").
 *
 * A thread takes a lane's ray and
 * 1. traces and shades it with the platform's tracer, sky, lights and hit
 *    shading: `splitRcTraceAndShade`, the platform transport's own function
 *    (`platform-transport.ts`);
 * 2. with the second bounce, adds the light its hit reflects from its
 *    second-bounce probe: `bounceLightOf`, the bounce pass's own function
 *    (`wgsl/bounce.ts`);
 * 3. stores the result in the lane's record, where next frame's bounce and
 *    the tools read it;
 * 4. adds the ray to its probes' history: `depositPixelRay` or
 *    `depositHitRay`, the deposit passes' own functions (`wgsl/deposits.ts`),
 *    which drop a result that is not finite.
 *
 * One pipeline serves both kinds of lane, the frame's rays from the pixels
 * and the second bounce's rays from last frame's hits: a uniform says which
 * the lanes hold. A second pipeline would compile the solver's largest
 * shader twice.
 *
 * It works on a solver made with `fusedTrace` (its lanes hold their rays) and
 * binds the solver's own buffers: the probe storage, the lanes' records, the
 * history and, with the second bounce, last frame's merged light. With the
 * platform's five that is 9 storage buffers with the second bounce and 8
 * without (DECISIONS 2026-11-29); {@link SplitRcPlatformFusedTrace.storageBuffersNeeded}
 * counts them from the platform's modules.
 */

import type { TechniqueContext } from '@pmndrs/gi-core/platform/contract/technique';
import type { ComputeKernel, WgslModule } from '@pmndrs/gi-core/platform/contract/wgsl';
import { binSumsEntries, binSumsLayoutEntries, checkScreenOfRays } from './deposits.ts';
import { LINEAR_WORKGROUP_SIZE, linearDispatch, SPLIT_RC_LINEAR_DISPATCH_WGSL } from './dispatch.ts';
import { rayConeSpread, splitRcPlatformTraceWgsl } from './platform-transport.ts';
import { PROBE_GROUP_LAYOUT, SCREEN_GROUP_LAYOUT, type SplitRcProbes } from './probes.ts';
import type { SplitRcRays } from './rays.ts';
import type { SplitRadianceCascades } from './solver.ts';
import { beginPass } from './timing.ts';
import { SPLIT_RC_RESULT_WGSL, type SplitRcFusedTrace, type SplitRcFusedTraceJob } from './transport.ts';
import { splitRcBounceLightWgsl } from './wgsl/bounce.ts';
import type { SplitRcLightStorage } from './light-storage.ts';
import { lightArrayType } from './wgsl/light-storage.ts';
import { SPLIT_RC_DEPOSIT_WGSL, splitRcAtomicBinSumsWgsl } from './wgsl/deposits.ts';
import { splitRcScreenWgsl } from './wgsl/probes.ts';
import { splitRcLaneBindingsWgsl, SPLIT_RC_RAY_WGSL } from './wgsl/rays.ts';
import { GPU_BUFFER_USAGE, GPU_SHADER_STAGE } from './gpu-constants.ts';

/** The kernel's bind groups. Group 0 is the platform's modules (the kernel builder's). */
export const FUSED_GROUP = { probes: 1, lanes: 2, screen: 3 } as const;

/**
 * Bindings of the kernel's group of lanes and light. `merged` and `laneKind`
 * only with the second bounce; `binSumsHigh` only where the history is bound
 * as two ranges (`binSumsRanges()` in `deposits.ts`), which costs the kernel
 * one more storage buffer binding.
 */
export const FUSED_LANES_BINDING = { lanes: 0, binSums: 1, merged: 2, laneKind: 3, binSumsHigh: 4 } as const;

const FUSED_SUMS_BINDINGS = { binding: FUSED_LANES_BINDING.binSums, highBinding: FUSED_LANES_BINDING.binSumsHigh };

const COMPUTE = GPU_SHADER_STAGE.COMPUTE;

/** Bytes of the lane kind's uniform (`SplitRcLaneKind`): one word, in the 16 bytes a uniform binding takes at least. */
const LANE_KIND_BYTES = 16;

/** `SplitRcLaneKind.fromHits` for each kind of lane. */
const LANE_KIND = { pixels: 0, hits: 1 } as const;

const ENTRY_POINT = 'splitRcTraceAndDeposit';

/**
 * Storage buffers a kernel binds that lists these platform modules and these
 * own groups, counted as the platform's kernel builder counts them before it
 * compiles: each module once with its dependencies, plus every storage
 * buffer entry of the own groups. Counted here because a technique may not
 * import the builder itself, only the contract.
 */
function kernelStorageBuffers(modules: readonly WgslModule[], ownGroups: readonly GPUBindGroupLayoutDescriptor[]): number {
    const seen = new Set<WgslModule>();
    const visit = (module: WgslModule): number => {
        if (seen.has(module)) return 0;
        seen.add(module);
        return module.storageBufferCount + module.dependencies.reduce((sum, dependency) => sum + visit(dependency), 0);
    };
    const fromModules = modules.reduce((sum, module) => sum + visit(module), 0);
    const isStorage = (entry: GPUBindGroupLayoutEntry) => entry.buffer?.type === 'storage' || entry.buffer?.type === 'read-only-storage';
    const fromGroups = ownGroups.reduce((sum, group) => sum + [...group.entries].filter(isStorage).length, 0);
    return fromModules + fromGroups;
}

/**
 * The kernel's own groups 1 to 3, as layout descriptors for the kernel
 * builder, which counts their storage buffers with the platform's. Groups 1
 * and 3 are the probe store's own layouts, so the store's bind groups bind
 * to them.
 */
export function fusedTraceGroups(secondBounce: boolean, historyCutBin: number | null = null): GPUBindGroupLayoutDescriptor[] {
    const lanes: GPUBindGroupLayoutEntry[] = [
        { binding: FUSED_LANES_BINDING.lanes, visibility: COMPUTE, buffer: { type: 'storage' } },
        ...binSumsLayoutEntries(historyCutBin, FUSED_SUMS_BINDINGS, 'storage'),
    ];
    if (secondBounce) {
        lanes.push(
            { binding: FUSED_LANES_BINDING.merged, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: FUSED_LANES_BINDING.laneKind, visibility: COMPUTE, buffer: { type: 'uniform' } },
        );
    }
    return [PROBE_GROUP_LAYOUT, { label: 'split-rc/trace-deposit lanes', entries: lanes }, SCREEN_GROUP_LAYOUT];
}

/** What the kernel's WGSL depends on. */
export interface FusedTraceWgslOptions {
    /** The probe store's shader head with the probe group at `FUSED_GROUP.probes` (`SplitRcProbes.shaderHeadAt`). */
    shaderHead: string;
    /** The cone one ray stands for (`rayConeSpread`). */
    coneSpread: number;
    secondBounce: boolean;
    /** Where the history's second range starts when it is bound as two, else null or left out. */
    historyCutBin?: number | null;
    /** How the merged light the bounce reads is stored (`light-storage.ts`); 32-bit floats when left out. */
    lightStorage?: SplitRcLightStorage;
}

/** The kernel's own WGSL, after the platform's modules (which the kernel builder puts first). */
export function fusedTraceWgsl({ shaderHead, coneSpread, secondBounce, historyCutBin = null, lightStorage = 'float32' }: FusedTraceWgslOptions): string {
    // Only with the second bounce: last frame's merged light, the uniform that tells the two kinds of
    // lane apart, and what a hit reflects of that light.
    const bounceBindings = secondBounce
        ? /* wgsl */ `
// What the merge stored last frame: this frame's merge runs after the deposits.
@group(${FUSED_GROUP.lanes}) @binding(${FUSED_LANES_BINDING.merged}) var<storage, read> merged: array<${lightArrayType(lightStorage)}>;

// Which rays the lanes hold in this dispatch.
struct SplitRcLaneKind {
    // 0: the frame's rays from the pixels, whose sources are pixels. 1: the second bounce's rays from
    // last frame's hits, whose sources are the keys of the probes at those hits.
    fromHits: u32,
}
@group(${FUSED_GROUP.lanes}) @binding(${FUSED_LANES_BINDING.laneKind}) var<uniform> splitRcLaneKind: SplitRcLaneKind;
${splitRcBounceLightWgsl(lightStorage)}`
        : '';
    const addBounceLight = secondBounce
        ? /* wgsl */ `
    // What the hit reflects of the light its second-bounce probe held last frame.
    result.radiance += bounceLightOf(ray, result);`
        : '';
    const depositFromHit = secondBounce
        ? /* wgsl */ `
    if (splitRcLaneKind.fromHits != 0u) {
        depositHitRay(source, ray.direction, result);
        return;
    }`
        : '';
    return /* wgsl */ `
${shaderHead}
${splitRcScreenWgsl(FUSED_GROUP.screen)}
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}

// One record a lane, its ray inside: the ray passes wrote the ray and the source; this kernel writes
// the result.
${splitRcLaneBindingsWgsl('in-lanes', { group: FUSED_GROUP.lanes, lanes: FUSED_LANES_BINDING.lanes, access: 'read_write' })}
// The history the rays add to (SplitRcBinSums, each float as its bits).
${splitRcAtomicBinSumsWgsl({ group: FUSED_GROUP.lanes, ...FUSED_SUMS_BINDINGS, cutBin: historyCutBin })}
${bounceBindings}
${SPLIT_RC_DEPOSIT_WGSL}
${splitRcPlatformTraceWgsl(coneSpread)}

// One thread a ray lane: trace, shade, add the bounce's light, store, deposit.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn ${ENTRY_POINT}(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&lanes)) {
        return;
    }
    let ray = splitRcLaneRay(lane);
    // A lane without a ray this frame (the ray passes give it no reach and SPLIT_RC_NO_RAY as its
    // source together): nothing to trace or deposit, and its result is never read.
    if (ray.tMax <= 0.0) {
        return;
    }
    var result = splitRcTraceAndShade(ray, lane);${addBounceLight}
    // Kept in the lane's record: next frame's bounce starts from these hits, and tools read them.
    lanes[lane].result = splitRcStoredResult(result);
    let source = lanes[lane].source;${depositFromHit}
    depositPixelRay(source, ray.direction, result);
}
`;
}

/** The kernel's bind groups of lanes and light for one lanes buffer, made again when a new screen size replaces it. */
interface LaneGroups {
    lanes: GPUBuffer;
    pixels: GPUBindGroup;
    /** Null without the second bounce. */
    hits: GPUBindGroup | null;
}

export class SplitRcPlatformFusedTrace implements SplitRcFusedTrace {
    private groups: LaneGroups | null = null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly kernel: ComputeKernel,
        private readonly probes: SplitRcProbes,
        private readonly rays: SplitRcRays,
        private readonly binSums: GPUBuffer,
        /** Where the history's second range starts, or null when it is bound whole. */
        private readonly historyCutBin: number | null,
        /** Last frame's merged light; null without the second bounce. */
        private readonly merged: GPUBuffer | null,
        /**
         * The lane kind's two values, the pixels' at offset 0 and the hits'
         * one uniform alignment further on; null without the second bounce.
         * Both kinds of lane are dispatched in one encoder, so the uniform
         * cannot be rewritten between them (a queue write lands before the
         * whole submit): each value is fixed, and each kind has a bind group
         * of its own. One buffer rather than two keeps the buffer count down.
         */
        private readonly laneKind: GPUBuffer | null,
    ) {}

    /**
     * Storage buffers the kernel binds, the platform's modules' and its own:
     * what a device's `maxStorageBuffersPerShaderStage` must allow.
     */
    static storageBuffersNeeded(context: TechniqueContext, secondBounce: boolean, historyCutBin: number | null = null): number {
        return kernelStorageBuffers([context.shade.module], fusedTraceGroups(secondBounce, historyCutBin));
    }

    /**
     * Whether the context's device can bind the kernel. `historyCutBin` is
     * the history's cut on that device (`binSumsRanges`): bound as two
     * ranges, the kernel binds one storage buffer more.
     */
    static fits(context: TechniqueContext, secondBounce: boolean, historyCutBin: number | null = null): boolean {
        return SplitRcPlatformFusedTrace.storageBuffersNeeded(context, secondBounce, historyCutBin) <= context.device.limits.maxStorageBuffersPerShaderStage;
    }

    /**
     * Compiles the kernel for a solver made with `fusedTrace`, with the
     * platform's hit shading (which brings the scene copy and the tracer
     * with it).
     *
     * @throws Error for a solver made for a transport.
     * @throws GILimitError when the device allows fewer storage buffers a
     * stage than the kernel binds ({@link storageBuffersNeeded}).
     */
    static async create(context: TechniqueContext, solver: SplitRadianceCascades): Promise<SplitRcPlatformFusedTrace> {
        if (!solver.fusedTrace) throw new Error('Split RC: the fused trace needs a solver made with fusedTrace, whose lanes hold their rays');
        const { probes } = solver;
        const secondBounce = solver.bounce !== null;
        const { cascades } = probes.layout;
        const historyCutBin = solver.deposits.cutBin;
        const kernel = await context.kernels.computeKernel({
            label: 'split-rc/trace-deposit',
            modules: [context.shade.module],
            code: fusedTraceWgsl({
                shaderHead: probes.shaderHeadAt(FUSED_GROUP.probes),
                coneSpread: rayConeSpread(cascades[cascades.length - 1].bins),
                secondBounce,
                historyCutBin,
                lightStorage: solver.merge.lightStorage,
            }),
            entryPoint: ENTRY_POINT,
            ownGroups: fusedTraceGroups(secondBounce, historyCutBin),
        });
        const device = context.device;
        let laneKind: GPUBuffer | null = null;
        if (secondBounce) {
            const hitsOffset = device.limits.minUniformBufferOffsetAlignment;
            laneKind = device.createBuffer({
                label: 'split-rc/trace-deposit lane kind',
                size: hitsOffset + LANE_KIND_BYTES,
                usage: GPU_BUFFER_USAGE.UNIFORM,
                mappedAtCreation: true,
            });
            const words = new Uint32Array(laneKind.getMappedRange());
            words[0] = LANE_KIND.pixels;
            words[hitsOffset / 4] = LANE_KIND.hits;
            laneKind.unmap();
        }
        return new SplitRcPlatformFusedTrace(device, kernel, probes, solver.rays, solver.deposits.binSums, historyCutBin, secondBounce ? solver.merge.merged : null, laneKind);
    }

    /** Bytes of GPU memory it holds: the lane kind's uniform. */
    get bytes(): number {
        return this.laneKind?.size ?? 0;
    }

    /** Nothing to do: the platform updates its scene copy and tracer in its own `encode`. */
    beginFrame(): void {}

    /**
     * Traces, shades and deposits every lane of the solver's current rays.
     *
     * @throws Error before the solver generated rays, for rays from hits
     * without the second bounce, or for a screen of another size than the
     * rays were generated for.
     */
    encode(encoder: GPUCommandEncoder, job: SplitRcFusedTraceJob): void {
        const buffers = this.rays.buffers;
        const grid = this.rays.grid;
        if (!buffers || !grid) throw new Error("Split RC has no rays yet: call the rays' generate() first");
        // Rays from hits name their probe themselves: only the pixels' rays depend on the screen's size.
        if (!job.fromHits) checkScreenOfRays(this.rays, job.screen, 'trace-deposit');
        const groups = this.groupsFor(buffers.lanes);
        const lanesGroup = job.fromHits ? groups.hits : groups.pixels;
        if (!lanesGroup) throw new Error('Split RC: this fused trace was made without the second bounce, so it has no rays from hits');

        const pass = beginPass(encoder, 'split-rc/trace-deposit', job.timer, 'trace-deposit');
        this.kernel.bind(pass);
        pass.setBindGroup(FUSED_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(FUSED_GROUP.lanes, lanesGroup);
        // The rays from hits read no screen, but the pipeline's layout has the group.
        pass.setBindGroup(FUSED_GROUP.screen, this.probes.screenGroup(job.screen));
        pass.dispatchWorkgroups(...linearDispatch(grid.lanes, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    dispose(): void {
        this.laneKind?.destroy();
        this.groups = null;
    }

    private groupsFor(lanes: GPUBuffer): LaneGroups {
        if (this.groups && this.groups.lanes === lanes) return this.groups;
        const layout = this.kernel.ownLayouts[FUSED_GROUP.lanes - 1];
        const group = (kind: keyof typeof LANE_KIND): GPUBindGroup => {
            const entries: GPUBindGroupEntry[] = [
                // Bound whole: the buffer holds exactly the lanes, so arrayLength() is the lane count.
                { binding: FUSED_LANES_BINDING.lanes, resource: { buffer: lanes } },
                ...binSumsEntries(this.binSums, this.historyCutBin, FUSED_SUMS_BINDINGS),
            ];
            if (this.merged && this.laneKind) {
                const offset = kind === 'hits' ? this.device.limits.minUniformBufferOffsetAlignment : 0;
                entries.push(
                    { binding: FUSED_LANES_BINDING.merged, resource: { buffer: this.merged } },
                    { binding: FUSED_LANES_BINDING.laneKind, resource: { buffer: this.laneKind, offset, size: LANE_KIND_BYTES } },
                );
            }
            return this.device.createBindGroup({ label: `split-rc/trace-deposit lanes (${kind})`, layout, entries });
        };
        this.groups = { lanes, pixels: group('pixels'), hits: this.laneKind ? group('hits') : null };
        return this.groups;
    }
}
