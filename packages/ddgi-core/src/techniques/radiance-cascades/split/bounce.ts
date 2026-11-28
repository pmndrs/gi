/**
 * The second bounce on the GPU: probes at last frame's hits, rays from
 * them, and their light added to every ray that hits a surface.
 * `wgsl/bounce.ts` explains the scheme and holds the shaders.
 *
 * It owns no buffer. It works on the frame's ray buffers in place: between
 * two frames they still hold the last frame's rays and results, which is
 * where the hits are.
 */

import type { SplitRcDeposits } from './deposits.ts';
import { linearDispatch } from './dispatch.ts';
import type { SplitRcMerge } from './merge.ts';
import type { SplitRcProbes } from './probes.ts';
import type { SplitRcRays } from './rays.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import { BOUNCE_GROUP, BOUNCE_GROUP_BINDING, SPLIT_RC_BOUNCE_PASSES_WGSL } from './wgsl/bounce.ts';

interface BouncePipelines {
    requestHitProbes: GPUComputePipeline;
    generateHitRays: GPUComputePipeline;
    addBounceLight: GPUComputePipeline;
}

export class SplitRcBounce {
    /** The bind group of the current ray buffers, made again when a new screen size replaces them. */
    private group: { rays: GPUBuffer; bindings: GPUBindGroup } | null = null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly probes: SplitRcProbes,
        private readonly rays: SplitRcRays,
        private readonly deposits: SplitRcDeposits,
        private readonly merge: SplitRcMerge,
        private readonly groupLayout: GPUBindGroupLayout,
        private readonly pipelines: BouncePipelines,
    ) {}

    /** Compiles the bounce passes for a solver's stages. */
    static async create(device: GPUDevice, probes: SplitRcProbes, rays: SplitRcRays, deposits: SplitRcDeposits, merge: SplitRcMerge): Promise<SplitRcBounce> {
        const compute = GPUShaderStage.COMPUTE;
        // One layout for the three passes. Each writes one of the first three buffers and reads the others.
        const groupLayout = device.createBindGroupLayout({
            label: 'Split RC bounce',
            entries: [
                { binding: BOUNCE_GROUP_BINDING.rays, visibility: compute, buffer: { type: 'storage' } },
                { binding: BOUNCE_GROUP_BINDING.raySources, visibility: compute, buffer: { type: 'storage' } },
                { binding: BOUNCE_GROUP_BINDING.results, visibility: compute, buffer: { type: 'storage' } },
                { binding: BOUNCE_GROUP_BINDING.merged, visibility: compute, buffer: { type: 'read-only-storage' } },
            ],
        });
        const groupLayouts: GPUBindGroupLayout[] = [];
        groupLayouts[BOUNCE_GROUP.probes] = probes.probeGroupLayout;
        groupLayouts[BOUNCE_GROUP.rays] = groupLayout;
        const layout = device.createPipelineLayout({ label: 'Split RC bounce', bindGroupLayouts: groupLayouts });
        const module = device.createShaderModule({ label: 'Split RC bounce passes', code: probes.shaderHead + SPLIT_RC_BOUNCE_PASSES_WGSL });
        const pipeline = (entryPoint: keyof BouncePipelines) =>
            device.createComputePipelineAsync({ label: `Split RC ${entryPoint}`, layout, compute: { module, entryPoint } });
        const [requestHitProbes, generateHitRays, addBounceLight] = await Promise.all([
            pipeline('requestHitProbes'),
            pipeline('generateHitRays'),
            pipeline('addBounceLight'),
        ]);
        return new SplitRcBounce(device, probes, rays, deposits, merge, groupLayout, { requestHitProbes, generateHitRays, addBounceLight });
    }

    /**
     * Has last frame's hits ask for their probes. Pass it to the probe
     * store's `rebuild` as `requestMore`; it runs inside that compute pass.
     * Only when the ray buffers still hold last frame's rays and results:
     * not on a first frame, after a reset, or after the screen changed size.
     */
    requestProbes(pass: GPUComputePassEncoder): void {
        this.run(pass, this.pipelines.requestHitProbes);
    }

    /**
     * Replaces last frame's rays, in place, by rays from their hits. Call it
     * under the same condition as {@link requestProbes}, after the rebuild
     * and before the frame's rays from the pixels are generated. Then have
     * the transport trace them, {@link addLight}, and deposit them with the
     * deposits' `depositHits`.
     */
    generateRays(encoder: GPUCommandEncoder, timer?: GpuTimerScope): void {
        const pass = beginPass(encoder, 'Split RC bounce rays', timer, 'rays');
        this.run(pass, this.pipelines.generateHitRays);
        pass.end();
    }

    /**
     * Adds, to every traced ray that hit a surface, the light that surface
     * reflects from its second-bounce probe. Call it after each trace of a
     * frame and before that trace's deposit.
     */
    addLight(encoder: GPUCommandEncoder, timer?: GpuTimerScope): void {
        const pass = beginPass(encoder, 'Split RC bounce light', timer, 'bounce-light');
        this.run(pass, this.pipelines.addBounceLight);
        pass.end();
    }

    /** One thread a ray lane of a pass over the current ray buffers. */
    private run(pass: GPUComputePassEncoder, pipeline: GPUComputePipeline): void {
        const job = this.deposits.rayJob();
        if (!this.group || this.group.rays !== job.rays) {
            this.group = {
                rays: job.rays,
                bindings: this.device.createBindGroup({
                    label: 'Split RC bounce',
                    layout: this.groupLayout,
                    entries: [
                        { binding: BOUNCE_GROUP_BINDING.rays, resource: { buffer: job.rays } },
                        { binding: BOUNCE_GROUP_BINDING.raySources, resource: { buffer: this.rays.buffers!.raySources } },
                        { binding: BOUNCE_GROUP_BINDING.results, resource: { buffer: job.results } },
                        { binding: BOUNCE_GROUP_BINDING.merged, resource: { buffer: this.merge.merged } },
                    ],
                }),
            };
        }
        pass.setPipeline(pipeline);
        pass.setBindGroup(BOUNCE_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(BOUNCE_GROUP.rays, this.group.bindings);
        pass.dispatchWorkgroups(...linearDispatch(job.count, this.device.limits.maxComputeWorkgroupsPerDimension));
    }

    /** The bounce holds no buffers; there is nothing to free. Here so every stage can be disposed alike. */
    dispose(): void {
        this.group = null;
    }
}
