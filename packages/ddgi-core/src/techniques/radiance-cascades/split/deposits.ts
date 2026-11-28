/**
 * What the rays bring back, on the GPU: the frame's rays are traced by the
 * host's transport and added to the history of their probes' directions.
 * `wgsl/deposits.ts` explains the scheme and holds the shaders; `history.ts`
 * has the history's rule.
 */

import { GILimitError } from '../../../platform/contract/errors.ts';
import { linearDispatch } from './dispatch.ts';
import { resolveSplitRcHistory, type SplitRcHistorySettings } from './history.ts';
import type { SplitRcLayout } from './layout.ts';
import type { SplitRcProbes, SplitRcScreen } from './probes.ts';
import { rayGrid } from './ray-grid.ts';
import type { SplitRcRays } from './rays.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import { RESULT_BYTES, type SplitRcRayJob, type SplitRcTransport } from './transport.ts';
import { AGE_THREADS_PER_PROBE, BIN_SUMS_BYTES, DEPOSIT_GROUP, LIGHT_GROUP_BINDING, splitRcDepositPassesWgsl } from './wgsl/deposits.ts';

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

interface DepositPipelines {
    ageHistory: GPUComputePipeline;
    depositRays: GPUComputePipeline;
    depositHitRays: GPUComputePipeline;
}

/** What follows the ray buffers, which are replaced when the screen size changes. */
interface SizedForRays {
    rays: GPUBuffer;
    results: GPUBuffer;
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
        private readonly depositGroupLayout: GPUBindGroupLayout,
        private readonly ageGroup: GPUBindGroup,
        private readonly pipelines: DepositPipelines,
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
        const binSums = device.createBuffer({ label: 'Split RC bin sums', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

        const compute = GPUShaderStage.COMPUTE;
        const readOnly = { type: 'read-only-storage' } as const;
        const readWrite = { type: 'storage' } as const;
        const depositGroupLayout = device.createBindGroupLayout({
            label: 'Split RC deposit',
            entries: [
                { binding: LIGHT_GROUP_BINDING.binSums, visibility: compute, buffer: readWrite },
                { binding: LIGHT_GROUP_BINDING.rays, visibility: compute, buffer: readOnly },
                { binding: LIGHT_GROUP_BINDING.raySources, visibility: compute, buffer: readOnly },
                { binding: LIGHT_GROUP_BINDING.results, visibility: compute, buffer: readOnly },
            ],
        });
        const ageGroupLayout = device.createBindGroupLayout({
            label: 'Split RC history',
            entries: [{ binding: LIGHT_GROUP_BINDING.binSums, visibility: compute, buffer: readWrite }],
        });
        const ageGroup = device.createBindGroup({
            label: 'Split RC history',
            layout: ageGroupLayout,
            entries: [{ binding: LIGHT_GROUP_BINDING.binSums, resource: { buffer: binSums } }],
        });

        const depositGroups: GPUBindGroupLayout[] = [];
        depositGroups[DEPOSIT_GROUP.probes] = probes.probeGroupLayout;
        depositGroups[DEPOSIT_GROUP.pass] = probes.passGroupLayout;
        depositGroups[DEPOSIT_GROUP.light] = depositGroupLayout;
        depositGroups[DEPOSIT_GROUP.screen] = probes.screenGroupLayout;
        // Ageing reads no screen, so its layout ends before the screen's group, the last.
        const ageGroups = depositGroups.slice(0, DEPOSIT_GROUP.screen);
        ageGroups[DEPOSIT_GROUP.light] = ageGroupLayout;

        const module = device.createShaderModule({ label: 'Split RC deposit passes', code: probes.shaderHead + splitRcDepositPassesWgsl(history) });
        // Rays from hits name their probe themselves, so that pass reads no screen either.
        const hitGroups = depositGroups.slice(0, DEPOSIT_GROUP.screen);
        const [ageHistory, depositRays, depositHitRays] = await Promise.all([
            device.createComputePipelineAsync({
                label: 'Split RC ageHistory',
                layout: device.createPipelineLayout({ label: 'Split RC history', bindGroupLayouts: ageGroups }),
                compute: { module, entryPoint: 'ageHistory' },
            }),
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
        return new SplitRcDeposits(device, probes, rays, history, binSums, depositGroupLayout, ageGroup, { ageHistory, depositRays, depositHitRays });
    }

    /** The transport's results for the frame's rays: a `SplitRcResult` a lane. Null before the first {@link rayJob}. */
    get results(): GPUBuffer | null {
        return this.sized?.results ?? null;
    }

    /** Bytes of GPU memory the deposits hold at the current screen size. */
    get bytes(): number {
        return this.binSums.size + (this.sized?.results.size ?? 0);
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
        pass.setPipeline(this.pipelines.ageHistory);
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
     * `encode`. The results buffer follows the ray buffers, which are
     * replaced when the screen size changes.
     *
     * @throws Error when no rays were generated yet.
     */
    rayJob(): SplitRcRayJob {
        const rayBuffers = this.rays.buffers;
        const grid = this.rays.grid;
        if (!rayBuffers || !grid) throw new Error("Split RC has no rays yet: call the rays' generate() first");
        const sized = this.sizeFor(rayBuffers.rays, rayBuffers.raySources, grid.lanes);
        return { rays: rayBuffers.rays, results: sized.results, count: grid.lanes };
    }

    /**
     * Has the transport trace the frame's rays: afterwards {@link results}
     * holds what each ray found. Call the transport's `beginFrame` before
     * the frame's first trace.
     */
    trace(encoder: GPUCommandEncoder, transport: SplitRcTransport, timer?: GpuTimerScope): void {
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
        const { count: lanes } = this.rayJob();
        const grid = this.rays.grid!;
        // A ray names its pixel by number, which means another pixel on a screen of another width.
        const forScreen = rayGrid(screen.width, screen.height, grid.stride);
        if (forScreen.columns !== grid.columns || forScreen.rows !== grid.rows) {
            throw new Error(`Split RC deposit got a ${screen.width} x ${screen.height} screen, but the frame's rays were generated for another size`);
        }
        const pass = beginPass(encoder, 'Split RC deposit', timer, 'deposit');
        pass.setPipeline(this.pipelines.depositRays);
        pass.setBindGroup(DEPOSIT_GROUP.probes, this.probes.probeGroup);
        // The pass works on every cascade at once and reads no cascade number; the layout still wants the group.
        pass.setBindGroup(DEPOSIT_GROUP.pass, this.probes.passGroups[0]);
        pass.setBindGroup(DEPOSIT_GROUP.light, this.sized!.group);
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
        const { count: lanes } = this.rayJob();
        const pass = beginPass(encoder, 'Split RC deposit, from hits', timer, 'deposit');
        pass.setPipeline(this.pipelines.depositHitRays);
        pass.setBindGroup(DEPOSIT_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(DEPOSIT_GROUP.pass, this.probes.passGroups[0]);
        pass.setBindGroup(DEPOSIT_GROUP.light, this.sized!.group);
        pass.dispatchWorkgroups(...linearDispatch(lanes, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    dispose(): void {
        this.binSums.destroy();
        this.sized?.results.destroy();
        this.sized = null;
    }

    /**
     * The results buffer and bind group for the current ray buffers, made
     * again only when the rays' are (a new screen size). Like the ray
     * buffers, the old results buffer is destroyed at once: passes encoded
     * for the old size must be submitted first.
     */
    private sizeFor(rays: GPUBuffer, raySources: GPUBuffer, lanes: number): SizedForRays {
        if (this.sized && this.sized.rays === rays) return this.sized;
        this.sized?.results.destroy();
        // As many results as rays, and the rays' buffer passed the device's limits at twice the size.
        const results = this.device.createBuffer({
            label: 'Split RC ray results',
            size: lanes * RESULT_BYTES,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        const group = this.device.createBindGroup({
            label: 'Split RC deposit',
            layout: this.depositGroupLayout,
            entries: [
                { binding: LIGHT_GROUP_BINDING.binSums, resource: { buffer: this.binSums } },
                { binding: LIGHT_GROUP_BINDING.rays, resource: { buffer: rays } },
                { binding: LIGHT_GROUP_BINDING.raySources, resource: { buffer: raySources } },
                { binding: LIGHT_GROUP_BINDING.results, resource: { buffer: results } },
            ],
        });
        this.sized = { rays, results, group };
        return this.sized;
    }
}
