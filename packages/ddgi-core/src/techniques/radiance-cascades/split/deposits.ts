/**
 * What the rays bring back, on the GPU: the frame's rays are traced by the
 * host's transport, split among the cascades of their probes, and folded
 * into each direction's history. `wgsl/deposits.ts` explains the scheme and
 * holds the shaders; `history.ts` has the history's rule.
 */

import { GILimitError } from '../../../platform/contract/errors.ts';
import { linearDispatch } from './dispatch.ts';
import { resolveSplitRcHistory, type SplitRcHistorySettings } from './history.ts';
import type { SplitRcLayout } from './layout.ts';
import type { SplitRcProbes, SplitRcScreen } from './probes.ts';
import { rayGrid } from './ray-grid.ts';
import type { SplitRcRays } from './rays.ts';
import { RESULT_BYTES, type SplitRcTransport } from './transport.ts';
import {
    ACCUMULATE_THREADS_PER_PROBE,
    BIN_DEPOSIT_BYTES,
    BIN_SUMS_BYTES,
    DEPOSIT_GROUP,
    LIGHT_GROUP_BINDING,
    PROBE_LIGHT_BYTES,
    splitRcDepositPassesWgsl,
} from './wgsl/deposits.ts';

/** The buffers that hold the probes' light. All can be copied from, for the merge's checks and debug views. */
export interface SplitRcDepositBuffers {
    /** `SplitRcBinDeposit` a direction: what this frame's rays added. Empty again once the frame is accumulated. */
    binDeposits: GPUBuffer;
    /** `SplitRcBinSums` a direction: its history. What the merge reads. */
    binSums: GPUBuffer;
    /** `SplitRcProbeLight` a probe slot: the rays it has seen. */
    probeLight: GPUBuffer;
}

/**
 * Bytes of each deposit buffer for a layout. The two with a record a
 * direction are large: 165 MB each at the default settings, above the 128 MB
 * a device binds unless more is asked for. Use this to request
 * `maxStorageBufferBindingSize` and `maxBufferSize` when creating the device.
 */
export function depositBufferBytes(layout: SplitRcLayout): Record<keyof SplitRcDepositBuffers, number> {
    return {
        binDeposits: layout.bins * BIN_DEPOSIT_BYTES,
        binSums: layout.bins * BIN_SUMS_BYTES,
        probeLight: layout.slots * PROBE_LIGHT_BYTES,
    };
}

interface DepositPipelines {
    depositRays: GPUComputePipeline;
    accumulate: GPUComputePipeline;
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
        readonly buffers: SplitRcDepositBuffers,
        private readonly depositGroupLayout: GPUBindGroupLayout,
        private readonly accumulateGroup: GPUBindGroup,
        private readonly pipelines: DepositPipelines,
    ) {}

    /**
     * Creates the storage and compiles the passes for a probe store and its rays.
     *
     * @throws RangeError for history settings the sums can't hold.
     * @throws GILimitError when the storage needs more than the device allows.
     */
    static async create(
        device: GPUDevice,
        probes: SplitRcProbes,
        rays: SplitRcRays,
        partialHistory: Partial<SplitRcHistorySettings> = {},
    ): Promise<SplitRcDeposits> {
        const history = resolveSplitRcHistory(partialHistory);
        const bytes = depositBufferBytes(probes.layout);
        checkLimits(device, probes.layout, bytes);

        // Zero: no direction has rays. A probe's first frame overwrites its history, so that needs no clearing.
        const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
        const buffers: SplitRcDepositBuffers = {
            binDeposits: device.createBuffer({ label: 'Split RC bin deposits', size: bytes.binDeposits, usage: storage }),
            binSums: device.createBuffer({ label: 'Split RC bin sums', size: bytes.binSums, usage: storage }),
            probeLight: device.createBuffer({ label: 'Split RC probe light', size: bytes.probeLight, usage: storage }),
        };

        const compute = GPUShaderStage.COMPUTE;
        const readOnly = { type: 'read-only-storage' } as const;
        const readWrite = { type: 'storage' } as const;
        const depositGroupLayout = device.createBindGroupLayout({
            label: 'Split RC deposit',
            entries: [
                { binding: LIGHT_GROUP_BINDING.rays, visibility: compute, buffer: readOnly },
                { binding: LIGHT_GROUP_BINDING.raySources, visibility: compute, buffer: readOnly },
                { binding: LIGHT_GROUP_BINDING.results, visibility: compute, buffer: readOnly },
                { binding: LIGHT_GROUP_BINDING.binDeposits, visibility: compute, buffer: readWrite },
                { binding: LIGHT_GROUP_BINDING.probeLight, visibility: compute, buffer: readWrite },
            ],
        });
        const accumulateGroupLayout = device.createBindGroupLayout({
            label: 'Split RC accumulate',
            entries: [
                { binding: LIGHT_GROUP_BINDING.binDeposits, visibility: compute, buffer: readWrite },
                { binding: LIGHT_GROUP_BINDING.probeLight, visibility: compute, buffer: readWrite },
                { binding: LIGHT_GROUP_BINDING.binSums, visibility: compute, buffer: readWrite },
            ],
        });
        const accumulateGroup = device.createBindGroup({
            label: 'Split RC accumulate',
            layout: accumulateGroupLayout,
            entries: [
                { binding: LIGHT_GROUP_BINDING.binDeposits, resource: { buffer: buffers.binDeposits } },
                { binding: LIGHT_GROUP_BINDING.probeLight, resource: { buffer: buffers.probeLight } },
                { binding: LIGHT_GROUP_BINDING.binSums, resource: { buffer: buffers.binSums } },
            ],
        });

        const depositGroups: GPUBindGroupLayout[] = [];
        depositGroups[DEPOSIT_GROUP.probes] = probes.probeGroupLayout;
        depositGroups[DEPOSIT_GROUP.pass] = probes.passGroupLayout;
        depositGroups[DEPOSIT_GROUP.light] = depositGroupLayout;
        depositGroups[DEPOSIT_GROUP.screen] = probes.screenGroupLayout;
        // Accumulating reads no screen, so its layout ends before the screen's group, the last.
        const accumulateGroups = depositGroups.slice(0, DEPOSIT_GROUP.screen);
        accumulateGroups[DEPOSIT_GROUP.light] = accumulateGroupLayout;

        const module = device.createShaderModule({ label: 'Split RC deposit passes', code: probes.shaderHead + splitRcDepositPassesWgsl(history) });
        const [depositRays, accumulate] = await Promise.all([
            device.createComputePipelineAsync({
                label: 'Split RC depositRays',
                layout: device.createPipelineLayout({ label: 'Split RC deposit', bindGroupLayouts: depositGroups }),
                compute: { module, entryPoint: 'depositRays' },
            }),
            device.createComputePipelineAsync({
                label: 'Split RC accumulate',
                layout: device.createPipelineLayout({ label: 'Split RC accumulate', bindGroupLayouts: accumulateGroups }),
                compute: { module, entryPoint: 'accumulate' },
            }),
        ]);
        return new SplitRcDeposits(device, probes, rays, history, buffers, depositGroupLayout, accumulateGroup, { depositRays, accumulate });
    }

    /** The transport's results for the rays last passed to {@link deposit}: a `vec4f` a lane. Null before the first call. */
    get results(): GPUBuffer | null {
        return this.sized?.results ?? null;
    }

    /** Bytes of GPU memory the deposits hold at the current screen size. */
    get bytes(): number {
        return Object.values(this.buffers).reduce((total, buffer) => total + buffer.size, 0) + (this.sized?.results.size ?? 0);
    }

    /**
     * Traces the frame's rays through the transport and adds each to its
     * probes' sums for this frame. Call it after the rays' `generate` for the
     * same screen, and call the transport's `beginFrame` before it.
     *
     * The sums it adds to are this frame's only. {@link accumulate} folds
     * them into the history, and must run before the next frame's deposits
     * and before the probe store is reset: only accumulating empties them.
     *
     * @throws Error when the rays were not generated yet, or for a screen of another size.
     */
    deposit(encoder: GPUCommandEncoder, screen: SplitRcScreen, transport: SplitRcTransport): void {
        const rayBuffers = this.rays.buffers;
        const grid = this.rays.grid;
        if (!rayBuffers || !grid) throw new Error("Split RC deposit needs the frame's rays: call the rays' generate() first");
        // A ray names its pixel by number, which means another pixel on a screen of another width.
        const forScreen = rayGrid(screen.width, screen.height, grid.stride);
        if (forScreen.columns !== grid.columns || forScreen.rows !== grid.rows) {
            throw new Error(`Split RC deposit got a ${screen.width} x ${screen.height} screen, but the frame's rays were generated for another size`);
        }
        const sized = this.sizeFor(rayBuffers.rays, rayBuffers.raySources, grid.lanes);
        transport.encode(encoder, { rays: rayBuffers.rays, results: sized.results, count: grid.lanes });

        const pass = encoder.beginComputePass({ label: 'Split RC deposit' });
        pass.setPipeline(this.pipelines.depositRays);
        pass.setBindGroup(DEPOSIT_GROUP.probes, this.probes.probeGroup);
        // The pass works on every cascade at once and reads no cascade number; the layout still wants the group.
        pass.setBindGroup(DEPOSIT_GROUP.pass, this.probes.passGroups[0]);
        pass.setBindGroup(DEPOSIT_GROUP.light, sized.group);
        pass.setBindGroup(DEPOSIT_GROUP.screen, this.probes.screenGroup(screen));
        pass.dispatchWorkgroups(...linearDispatch(grid.lanes, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    /**
     * Folds the frame's deposits into every living probe's history, and
     * empties them for the next frame. Call it once a frame, after all of
     * the frame's deposits: a probe born in a frame that is never
     * accumulated would keep the sums of the probe its slot held before.
     */
    accumulate(encoder: GPUCommandEncoder): void {
        const pass = encoder.beginComputePass({ label: 'Split RC accumulate' });
        pass.setPipeline(this.pipelines.accumulate);
        pass.setBindGroup(DEPOSIT_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(DEPOSIT_GROUP.light, this.accumulateGroup);
        for (const [cascade, { capacity, bins }] of this.probes.layout.cascades.entries()) {
            pass.setBindGroup(DEPOSIT_GROUP.pass, this.probes.passGroups[cascade]);
            const threads = capacity * Math.min(bins, ACCUMULATE_THREADS_PER_PROBE);
            pass.dispatchWorkgroups(...linearDispatch(threads, this.device.limits.maxComputeWorkgroupsPerDimension));
        }
        pass.end();
    }

    dispose(): void {
        for (const buffer of Object.values(this.buffers)) buffer.destroy();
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
                { binding: LIGHT_GROUP_BINDING.rays, resource: { buffer: rays } },
                { binding: LIGHT_GROUP_BINDING.raySources, resource: { buffer: raySources } },
                { binding: LIGHT_GROUP_BINDING.results, resource: { buffer: results } },
                { binding: LIGHT_GROUP_BINDING.binDeposits, resource: { buffer: this.buffers.binDeposits } },
                { binding: LIGHT_GROUP_BINDING.probeLight, resource: { buffer: this.buffers.probeLight } },
            ],
        });
        this.sized = { rays, results, group };
        return this.sized;
    }
}

/** Throws when the storage or a pass's dispatch needs more than the device allows. */
function checkLimits(device: GPUDevice, layout: SplitRcLayout, bytes: Record<keyof SplitRcDepositBuffers, number>): void {
    const { limits } = device;
    const largestBuffer = Math.max(...Object.values(bytes));
    if (largestBuffer > limits.maxStorageBufferBindingSize) {
        throw new GILimitError('maxStorageBufferBindingSize', largestBuffer, limits.maxStorageBufferBindingSize);
    }
    if (largestBuffer > limits.maxBufferSize) throw new GILimitError('maxBufferSize', largestBuffer, limits.maxBufferSize);
    // Throws if a cascade's accumulate pass has more threads than a full grid of workgroups.
    for (const { capacity, bins } of layout.cascades) {
        linearDispatch(capacity * Math.min(bins, ACCUMULATE_THREADS_PER_PROBE), limits.maxComputeWorkgroupsPerDimension);
    }
}
