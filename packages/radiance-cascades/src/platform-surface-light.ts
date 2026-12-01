/**
 * A `SplitRcSurfaceLight` (`transport.ts`) on the GI platform: the pass that
 * adds another technique's surface light to Split RC's rays, for the bounce
 * source `'world-cache'` (pmndrs/gi#151).
 *
 * The other technique is the one the host named with
 * `GIPlatform.setSurfaceLightSource(splitRc, source)`; its lookup reaches
 * Split RC as `TechniqueContext.surfaceLight` (the platform contract's
 * `SurfaceLightLookup`, `contract/surface-light.ts`). The radiance cache's
 * hash grid is the first to offer one. Split RC never imports the source:
 * the lookup is WGSL and bind group entries, which this pass compiles into a
 * kernel of its own through the platform's kernel builder, as the contract
 * asks (its entries as one of the kernel's groups, so the builder counts
 * their storage buffers with the rest and refuses before compiling a kernel
 * the device cannot bind).
 *
 * The kernel (`addSurfaceLight` in `wgsl/bounce.ts`) binds the probe storage
 * (for its two counts), the frame's rays and their lanes' records, and the
 * lookup's buffers: 3 storage buffers of Split RC's and the lookup's own (2
 * for the hash grid). It runs on the separate passes only: the fused
 * trace-and-deposit kernel has no storage buffer to spare.
 *
 * A lookup belongs to one `prepare` of its source. The pass keeps the lookup
 * it was built from (`lookup`), so the technique can tell when the
 * context's lookup is another one and build the pass again.
 */

import type { SurfaceLightLookup } from '@pmndrs/gi-core/platform/contract/surface-light';
import type { TechniqueContext } from '@pmndrs/gi-core/platform/contract/technique';
import type { ComputeKernel } from '@pmndrs/gi-core/platform/contract/wgsl';
import { linearDispatch } from './dispatch.ts';
import { PROBE_GROUP_LAYOUT, type SplitRcProbes } from './probes.ts';
import type { SplitRcRays } from './rays.ts';
import type { SplitRadianceCascades } from './solver.ts';
import { beginPass } from './timing.ts';
import type { SplitRcSurfaceLight, SplitRcSurfaceLightJob } from './transport.ts';
import { splitRcSurfaceLightPassWgsl, SURFACE_LIGHT_GROUP, SURFACE_LIGHT_RAYS_BINDING } from './wgsl/bounce.ts';
import { GPU_SHADER_STAGE } from './gpu-constants.ts';

const COMPUTE = GPU_SHADER_STAGE.COMPUTE;

const ENTRY_POINT = 'addSurfaceLight';

/**
 * The kernel's group of rays: the rays' own buffer and the lanes' records
 * (the separate passes' placement). Both read-write, as the WGSL declares
 * them (`splitRcLaneBindingsWgsl` gives a group one access), though only the
 * records are written.
 */
const RAYS_GROUP: GPUBindGroupLayoutDescriptor = {
    label: 'split-rc/surface-light rays',
    entries: [
        { binding: SURFACE_LIGHT_RAYS_BINDING.rays, visibility: COMPUTE, buffer: { type: 'storage' } },
        { binding: SURFACE_LIGHT_RAYS_BINDING.lanes, visibility: COMPUTE, buffer: { type: 'storage' } },
    ],
};

/**
 * The kernel's own groups 1 to 3, as layout descriptors for the kernel
 * builder: the probe store's own layout (so the store's bind group binds to
 * it), the rays, and the lookup's entries as the contract hands them over.
 */
export function surfaceLightGroups(lookup: SurfaceLightLookup): GPUBindGroupLayoutDescriptor[] {
    return [PROBE_GROUP_LAYOUT, RAYS_GROUP, { label: 'split-rc/surface-light lookup', entries: lookup.entries }];
}

export class SplitRcPlatformSurfaceLight implements SplitRcSurfaceLight {
    /** The bind group of the current ray buffers, made again when a new screen size replaces them. */
    private raysGroup: { lanes: GPUBuffer; group: GPUBindGroup } | null = null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly kernel: ComputeKernel,
        private readonly probes: SplitRcProbes,
        private readonly rays: SplitRcRays,
        /** The lookup's bind group, made once: its buffers are the source's for this lookup's life. */
        private readonly lookupGroup: GPUBindGroup,
        /** The two counts' first byte within the probe storage. */
        private readonly countsOffset: number,
        private readonly countsBytes: number,
        /** The lookup the pass was built from: a technique compares it with its context's to know when to build again. */
        readonly lookup: SurfaceLightLookup,
    ) {}

    /**
     * Compiles the pass for a solver made with `bounceSource: 'world-cache'`.
     *
     * @throws Error for a solver made otherwise.
     * @throws GILimitError when the device allows fewer storage buffers a
     * stage than the kernel binds (the kernel builder's check).
     */
    static async create(context: TechniqueContext, solver: SplitRadianceCascades, lookup: SurfaceLightLookup): Promise<SplitRcPlatformSurfaceLight> {
        const counts = solver.probes.storageLayout.surfaceLightCounts;
        if (solver.bounceSource !== 'world-cache' || !counts) {
            throw new Error("Split RC: the surface light pass needs a solver made with bounceSource 'world-cache' and the second bounce on");
        }
        const kernel = await context.kernels.computeKernel({
            label: 'split-rc/surface-light',
            modules: [],
            code: splitRcSurfaceLightPassWgsl({
                shaderHead: solver.probes.shaderHeadAt(SURFACE_LIGHT_GROUP.probes),
                lookupCode: lookup.code(SURFACE_LIGHT_GROUP.lookup),
                placement: solver.rays.placement,
                countsStart: counts.start,
            }),
            entryPoint: ENTRY_POINT,
            ownGroups: surfaceLightGroups(lookup),
        });
        const lookupGroup = lookup.createBindGroup(kernel.ownLayouts[SURFACE_LIGHT_GROUP.lookup - 1]);
        return new SplitRcPlatformSurfaceLight(context.device, kernel, solver.probes, solver.rays, lookupGroup, counts.start * 4, counts.words * 4, lookup);
    }

    /**
     * Zeroes the frame's counts, then adds the source's light to every lane
     * whose ray hit a surface and counts what the source knew.
     *
     * @throws Error before the solver generated rays.
     */
    encode(encoder: GPUCommandEncoder, job: SplitRcSurfaceLightJob): void {
        const buffers = this.rays.buffers;
        const grid = this.rays.grid;
        if (!buffers || !grid) throw new Error("Split RC has no rays yet: call the rays' generate() first");
        // A command, not a buffer: the counts are words of the probe storage, read only by readStats().
        encoder.clearBuffer(this.probes.buffers.storage, this.countsOffset, this.countsBytes);
        const pass = beginPass(encoder, 'split-rc/surface-light', job.timer, 'bounce-light');
        this.kernel.bind(pass);
        pass.setBindGroup(SURFACE_LIGHT_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(SURFACE_LIGHT_GROUP.rays, this.raysGroupFor(buffers));
        pass.setBindGroup(SURFACE_LIGHT_GROUP.lookup, this.lookupGroup);
        pass.dispatchWorkgroups(...linearDispatch(grid.lanes, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    private raysGroupFor(buffers: NonNullable<SplitRcRays['buffers']>): GPUBindGroup {
        if (this.raysGroup && this.raysGroup.lanes === buffers.lanes) return this.raysGroup.group;
        if (!buffers.rays) throw new Error('Split RC: the surface light pass reads the rays from a buffer of their own (the separate passes)');
        const group = this.device.createBindGroup({
            label: 'split-rc/surface-light rays',
            layout: this.kernel.ownLayouts[SURFACE_LIGHT_GROUP.rays - 1],
            entries: [
                // Bound whole: the buffers hold exactly the lanes, so arrayLength() is the lane count.
                { binding: SURFACE_LIGHT_RAYS_BINDING.rays, resource: { buffer: buffers.rays } },
                { binding: SURFACE_LIGHT_RAYS_BINDING.lanes, resource: { buffer: buffers.lanes } },
            ],
        });
        this.raysGroup = { lanes: buffers.lanes, group };
        return group;
    }
}
