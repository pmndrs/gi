/**
 * What the rays bring back, on the GPU: the frame's rays are traced by the
 * host's transport and added to the history of their probes' directions.
 * `wgsl/deposits.ts` explains the scheme and holds the shaders; `history.ts`
 * has the history's rule.
 *
 * It always owns the history and ages it. For a solver made with
 * `fusedTrace` it has no deposit passes: the fused kernel adds each ray as
 * it traces it (`platform-fused-trace.ts`), with the same WGSL.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import { linearDispatch } from './dispatch.ts';
import { resolveSplitRcHistory, type SplitRcHistorySettings } from './history.ts';
import type { SplitRcLayout } from './layout.ts';
import type { SplitRcProbes, SplitRcScreen } from './probes.ts';
import { rayGrid } from './ray-grid.ts';
import type { SplitRcRays } from './rays.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import type { SplitRcRayJob, SplitRcTransport } from './transport.ts';
import { AGE_THREADS_PER_PROBE, BIN_SUMS_BYTES, DEPOSIT_GROUP, LIGHT_GROUP_BINDING, splitRcDepositPassesWgsl } from './wgsl/deposits.ts';
import { GPU_BUFFER_USAGE, GPU_SHADER_STAGE } from './gpu-constants.ts';

/**
 * Bytes of the buffer that holds every direction's sums for a layout. It is
 * the solver's largest: 157 MiB at the default settings, above the 128 MiB a
 * device binds unless more is asked for. Use this to request
 * `maxStorageBufferBindingSize` and `maxBufferSize` when creating the device.
 */
export function binSumsBytes(layout: SplitRcLayout): number {
    return layout.bins * BIN_SUMS_BYTES;
}

/** Threads of a cascade's ageing pass: up to `AGE_THREADS_PER_PROBE` a probe slot. */
function ageThreads(cascade: SplitRcLayout['cascades'][number]): number {
    return cascade.capacity * Math.min(cascade.bins, AGE_THREADS_PER_PROBE);
}

/** The deposit passes, which a solver made for the fused kernel does without. */
interface RayDepositPipelines {
    depositRays: GPUComputePipeline;
    depositHitRays: GPUComputePipeline;
    groupLayout: GPUBindGroupLayout;
}

export interface SplitRcDepositOptions {
    /**
     * Whether a fused kernel deposits the rays (`SplitRcFusedTrace`): then
     * only the history's ageing pass is compiled, and {@link
     * SplitRcDeposits.trace}, `deposit` and `depositHits` throw.
     */
    fusedTrace?: boolean;
}

/** What follows the ray buffers, which are replaced when the screen size changes. */
interface SizedForRays {
    rays: GPUBuffer;
    group: GPUBindGroup;
}

export class SplitRcDeposits {
    private sized: SizedForRays | null = null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly probes: SplitRcProbes,
        private readonly rays: SplitRcRays,
        readonly history: SplitRcHistorySettings,
        /**
         * Every direction's sums (`SplitRcBinSums` in `wgsl/deposits.ts`):
         * the history, which the frame's rays add to and the merge reads.
         * Can be copied from. A probe's count of rays seen is in its record
         * in the probe store.
         */
        readonly binSums: GPUBuffer,
        private readonly ageGroup: GPUBindGroup,
        private readonly ageHistory: GPUComputePipeline,
        /** Null for a solver made for the fused kernel. */
        private readonly rayDeposits: RayDepositPipelines | null,
    ) {}

    /**
     * Creates the storage and compiles the passes for a probe store and its rays.
     *
     * @throws RangeError for history settings that make no history.
     * @throws GILimitError when the storage needs more than the device allows.
     */
    static async create(
        device: GPUDevice,
        probes: SplitRcProbes,
        rays: SplitRcRays,
        partialHistory: Partial<SplitRcHistorySettings> = {},
        options: SplitRcDepositOptions = {},
    ): Promise<SplitRcDeposits> {
        const history = resolveSplitRcHistory(partialHistory);
        const { layout } = probes;
        const { limits } = device;
        const bytes = binSumsBytes(layout);
        if (bytes > limits.maxStorageBufferBindingSize) throw new GILimitError('maxStorageBufferBindingSize', bytes, limits.maxStorageBufferBindingSize);
        if (bytes > limits.maxBufferSize) throw new GILimitError('maxBufferSize', bytes, limits.maxBufferSize);
        // Throws if a cascade's ageing pass has more threads than a full grid of workgroups.
        for (const cascade of layout.cascades) linearDispatch(ageThreads(cascade), limits.maxComputeWorkgroupsPerDimension);

        // No clearing needed: a probe's first frame empties its directions.
        const binSums = device.createBuffer({ label: 'Split RC bin sums', size: bytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC });

        const compute = GPU_SHADER_STAGE.COMPUTE;
        const readOnly = { type: 'read-only-storage' } as const;
        const readWrite = { type: 'storage' } as const;
        const ageGroupLayout = device.createBindGroupLayout({
            label: 'Split RC history',
            entries: [{ binding: LIGHT_GROUP_BINDING.binSums, visibility: compute, buffer: readWrite }],
        });
        const ageGroup = device.createBindGroup({
            label: 'Split RC history',
            layout: ageGroupLayout,
            entries: [{ binding: LIGHT_GROUP_BINDING.binSums, resource: { buffer: binSums } }],
        });

        // Ageing reads no screen, so its layout ends before the screen's group, the last.
        const ageGroups: GPUBindGroupLayout[] = [];
        ageGroups[DEPOSIT_GROUP.probes] = probes.probeGroupLayout;
        ageGroups[DEPOSIT_GROUP.pass] = probes.passGroupLayout;
        ageGroups[DEPOSIT_GROUP.light] = ageGroupLayout;

        const module = device.createShaderModule({
            label: 'Split RC deposit passes',
            code: probes.shaderHead + splitRcDepositPassesWgsl(history, rays.placement),
        });
        const ageHistory = device.createComputePipelineAsync({
            label: 'Split RC ageHistory',
            layout: device.createPipelineLayout({ label: 'Split RC history', bindGroupLayouts: ageGroups }),
            compute: { module, entryPoint: 'ageHistory' },
        });
        if (options.fusedTrace) {
            return new SplitRcDeposits(device, probes, rays, history, binSums, ageGroup, await ageHistory, null);
        }

        const depositGroupLayout = device.createBindGroupLayout({
            label: 'Split RC deposit',
            entries: [
                { binding: LIGHT_GROUP_BINDING.binSums, visibility: compute, buffer: readWrite },
                // No ray buffer when the lanes' records hold the rays.
                ...(rays.placement === 'own-buffer' ? [{ binding: LIGHT_GROUP_BINDING.rays, visibility: compute, buffer: readOnly }] : []),
                { binding: LIGHT_GROUP_BINDING.lanes, visibility: compute, buffer: readOnly },
            ],
        });
        const depositGroups: GPUBindGroupLayout[] = [];
        depositGroups[DEPOSIT_GROUP.probes] = probes.probeGroupLayout;
        depositGroups[DEPOSIT_GROUP.pass] = probes.passGroupLayout;
        depositGroups[DEPOSIT_GROUP.light] = depositGroupLayout;
        depositGroups[DEPOSIT_GROUP.screen] = probes.screenGroupLayout;
        // Rays from hits name their probe themselves, so that pass reads no screen either.
        const hitGroups = depositGroups.slice(0, DEPOSIT_GROUP.screen);
        const [depositRays, depositHitRays] = await Promise.all([
            device.createComputePipelineAsync({
                label: 'Split RC depositRays',
                layout: device.createPipelineLayout({ label: 'Split RC deposit', bindGroupLayouts: depositGroups }),
                compute: { module, entryPoint: 'depositRays' },
            }),
            device.createComputePipelineAsync({
                label: 'Split RC depositHitRays',
                layout: device.createPipelineLayout({ label: 'Split RC deposit, from hits', bindGroupLayouts: hitGroups }),
                compute: { module, entryPoint: 'depositHitRays' },
            }),
        ]);
        return new SplitRcDeposits(device, probes, rays, history, binSums, ageGroup, await ageHistory, { depositRays, depositHitRays, groupLayout: depositGroupLayout });
    }

    /** Bytes of GPU memory the deposits hold. The rays' results are in the lanes' records, which the rays hold. */
    get bytes(): number {
        return this.binSums.size;
    }

    /**
     * Starts a frame's history: every living probe's sums and its rays seen
     * shrink by the decay (unless held), and a probe new in its slot starts
     * empty. Call it once every frame, after the probe store's `rebuild` and
     * before the frame's deposits: a new probe in a frame that skips this
     * would keep the sums of the probe its slot held before.
     */
    startFrame(encoder: GPUCommandEncoder, timer?: GpuTimerScope): void {
        const pass = beginPass(encoder, 'Split RC history', timer, 'history');
        pass.setPipeline(this.ageHistory);
        pass.setBindGroup(DEPOSIT_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(DEPOSIT_GROUP.light, this.ageGroup);
        for (const [index, cascade] of this.probes.layout.cascades.entries()) {
            pass.setBindGroup(DEPOSIT_GROUP.pass, this.probes.passGroups[index]);
            pass.dispatchWorkgroups(...linearDispatch(ageThreads(cascade), this.device.limits.maxComputeWorkgroupsPerDimension));
        }
        pass.end();
    }

    /**
     * The frame's rays and where their results go, for a transport's
     * `encode`: the rays, and the lanes' records (`SplitRcLane`). Both are
     * the rays' buffers, which are replaced when the screen size changes.
     *
     * @throws Error when no rays were generated yet, or for a solver made
     * for the fused kernel, whose lanes hold their rays and need no transport.
     */
    rayJob(): SplitRcRayJob {
        const rayBuffers = this.rays.buffers;
        const grid = this.rays.grid;
        if (!rayBuffers || !grid) throw new Error("Split RC has no rays yet: call the rays' generate() first");
        if (!rayBuffers.rays) throw new Error('Split RC was made for the fused trace (its lanes hold their rays): it has no ray job for a transport');
        return { rays: rayBuffers.rays, results: rayBuffers.lanes, count: grid.lanes };
    }

    /**
     * Has the transport trace the frame's rays: afterwards the result of
     * each lane's record holds what its ray found. Call the transport's
     * `beginFrame` before the frame's first trace.
     */
    trace(encoder: GPUCommandEncoder, transport: SplitRcTransport, timer?: GpuTimerScope): void {
        if (!this.rayDeposits) throw new Error('Split RC was made for the fused trace: its rays are not for a transport');
        transport.encode(encoder, { ...this.rayJob(), timer });
    }

    /**
     * Adds each traced ray to the sums of its surface's probes. Call it
     * after {@link startFrame}, after the rays' `generate` for the same
     * screen, and after {@link trace}.
     *
     * @throws Error when the rays were not generated yet, or for a screen of another size.
     */
    deposit(encoder: GPUCommandEncoder, screen: SplitRcScreen, timer?: GpuTimerScope): void {
        const { pipelines, group, lanes } = this.forRays();
        checkScreenOfRays(this.rays, screen, 'deposit');
        const pass = beginPass(encoder, 'Split RC deposit', timer, 'deposit');
        pass.setPipeline(pipelines.depositRays);
        pass.setBindGroup(DEPOSIT_GROUP.probes, this.probes.probeGroup);
        // The pass works on every cascade at once and reads no cascade number; the layout still wants the group.
        pass.setBindGroup(DEPOSIT_GROUP.pass, this.probes.passGroups[0]);
        pass.setBindGroup(DEPOSIT_GROUP.light, group);
        pass.setBindGroup(DEPOSIT_GROUP.screen, this.probes.screenGroup(screen));
        pass.dispatchWorkgroups(...linearDispatch(lanes, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    /**
     * Adds each traced ray to the sums of the probe its lane names, for the
     * second bounce's rays (`bounce.ts`), which start at last frame's hits
     * and carry their probe's key where a pixel's ray carries its pixel.
     * Call it after {@link startFrame} and after those rays are traced.
     */
    depositHits(encoder: GPUCommandEncoder, timer?: GpuTimerScope): void {
        const { pipelines, group, lanes } = this.forRays();
        const pass = beginPass(encoder, 'Split RC deposit, from hits', timer, 'deposit');
        pass.setPipeline(pipelines.depositHitRays);
        pass.setBindGroup(DEPOSIT_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(DEPOSIT_GROUP.pass, this.probes.passGroups[0]);
        pass.setBindGroup(DEPOSIT_GROUP.light, group);
        pass.dispatchWorkgroups(...linearDispatch(lanes, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    dispose(): void {
        this.binSums.destroy();
        this.sized = null;
    }

    /**
     * The deposit passes and their bind group for the current ray buffers,
     * the group made again only when the buffers are (a new screen size).
     *
     * @throws Error for a solver made for the fused kernel, or before the rays were generated.
     */
    private forRays(): { pipelines: RayDepositPipelines; group: GPUBindGroup; lanes: number } {
        const pipelines = this.rayDeposits;
        if (!pipelines) throw new Error('Split RC was made for the fused trace, which deposits the rays itself: it has no deposit passes');
        const { rays, results: lanes, count } = this.rayJob();
        if (!this.sized || this.sized.rays !== rays) {
            const group = this.device.createBindGroup({
                label: 'Split RC deposit',
                layout: pipelines.groupLayout,
                entries: [
                    { binding: LIGHT_GROUP_BINDING.binSums, resource: { buffer: this.binSums } },
                    { binding: LIGHT_GROUP_BINDING.rays, resource: { buffer: rays } },
                    { binding: LIGHT_GROUP_BINDING.lanes, resource: { buffer: lanes } },
                ],
            });
            this.sized = { rays, group };
        }
        return { pipelines, group: this.sized.group, lanes: count };
    }
}

/**
 * Throws unless the frame's rays were generated for a screen of this size:
 * a ray names its pixel by number, which means another pixel on a screen of
 * another width.
 *
 * @param what The pass that asks, for the message.
 */
export function checkScreenOfRays(rays: SplitRcRays, screen: SplitRcScreen, what: string): void {
    const grid = rays.grid;
    if (!grid) throw new Error("Split RC has no rays yet: call the rays' generate() first");
    const forScreen = rayGrid(screen.width, screen.height, grid.stride);
    if (forScreen.columns !== grid.columns || forScreen.rows !== grid.rows) {
        throw new Error(`Split RC ${what} got a ${screen.width} x ${screen.height} screen, but the frame's rays were generated for another size`);
    }
}
