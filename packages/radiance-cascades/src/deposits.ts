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
import { laneBytes, type SplitRcRayJob, type SplitRcTransport } from './transport.ts';
import { AGE_THREADS_PER_PROBE, BIN_SUMS_BYTES, DEPOSIT_GROUP, LIGHT_GROUP_BINDING, splitRcDepositPassesWgsl } from './wgsl/deposits.ts';
import { GPU_BUFFER_USAGE, GPU_SHADER_STAGE } from './gpu-constants.ts';
import { RAY_BYTES } from './wgsl/rays.ts';

/**
 * Bytes of the buffer that holds every direction's sums for a layout. It is
 * the solver's largest: 157 MiB at the default settings. A device's
 * `maxBufferSize` must allow it (256 MiB by default). It is above the 128 MiB
 * a device binds at once unless more is asked for, so there it is bound as
 * two ranges ({@link binSumsRanges}).
 */
export function binSumsBytes(layout: SplitRcLayout): number {
    return layout.bins * BIN_SUMS_BYTES;
}

/**
 * Directions a cut between the history's two ranges is a multiple of. A
 * binding's offset must be a multiple of `minStorageBufferOffsetAlignment`
 * (256 bytes on every device we know), and 64 directions are 1,280 bytes.
 */
const CUT_BIN_STEP = 64;

/** How the history's one buffer is bound on a device. */
export interface BinSumsRanges {
    /** The first direction of the second range, or null when one binding holds the whole buffer. */
    cutBin: number | null;
    /** Bytes of the largest binding. */
    largestBindingBytes: number;
}

/**
 * How the history is bound where a binding may hold `maxBindingBytes`: whole
 * if it fits, and otherwise as two ranges of the same buffer, cut in the
 * middle (rounded down to {@link CUT_BIN_STEP} directions). The cut is by
 * direction, not by cascade: no pass needs a cascade to itself, and the
 * middle leaves the most room under the limit (79 MiB a range at the default
 * settings, where the last cascade alone is 59 MiB).
 *
 * Two ranges, not a second buffer: extra buffers are a hard limit (DECISIONS
 * 2026-11-27), and the values are the same either way. A third range is not
 * offered; settings that large also pass the default `maxBufferSize`, so the
 * device needs higher limits anyway.
 *
 * @throws GILimitError when half the history is more than a binding holds.
 */
export function binSumsRanges(layout: SplitRcLayout, maxBindingBytes: number): BinSumsRanges {
    const bytes = binSumsBytes(layout);
    if (bytes <= maxBindingBytes) return { cutBin: null, largestBindingBytes: bytes };
    const cutBin = Math.floor(layout.bins / 2 / CUT_BIN_STEP) * CUT_BIN_STEP;
    const largestBindingBytes = (layout.bins - cutBin) * BIN_SUMS_BYTES;
    if (cutBin === 0 || largestBindingBytes > maxBindingBytes) throw new GILimitError('maxStorageBufferBindingSize', largestBindingBytes, maxBindingBytes);
    return { cutBin, largestBindingBytes };
}

/**
 * The smallest `maxStorageBufferBindingSize` the history runs with: the
 * larger of its two ranges, or all of it when it is too small to cut.
 */
export function binSumsSmallestBindingBytes(layout: SplitRcLayout): number {
    const cutBin = Math.floor(layout.bins / 2 / CUT_BIN_STEP) * CUT_BIN_STEP;
    return cutBin === 0 ? binSumsBytes(layout) : (layout.bins - cutBin) * BIN_SUMS_BYTES;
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
         * in the probe store. Bind it through {@link binSumsLayoutEntries}
         * and {@link binSumsEntries}: on a device that binds less than its
         * size at once it is two ranges ({@link cutBin}).
         */
        readonly binSums: GPUBuffer,
        /** The first direction of the history's second range, or null when it is bound whole (`binSumsRanges`). */
        readonly cutBin: number | null,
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
        if (bytes > limits.maxBufferSize) throw new GILimitError('maxBufferSize', bytes, limits.maxBufferSize);
        // One binding where the device binds that much, else two ranges of the one buffer.
        const { cutBin } = binSumsRanges(layout, limits.maxStorageBufferBindingSize);
        if (cutBin !== null && (cutBin * BIN_SUMS_BYTES) % limits.minStorageBufferOffsetAlignment !== 0) {
            // No device we know asks for more than 256; one that did would need the whole buffer in one binding.
            throw new GILimitError('maxStorageBufferBindingSize', bytes, limits.maxStorageBufferBindingSize);
        }
        // Throws if a cascade's ageing pass has more threads than a full grid of workgroups.
        for (const cascade of layout.cascades) linearDispatch(ageThreads(cascade), limits.maxComputeWorkgroupsPerDimension);

        // No clearing needed: a probe's first frame empties its directions.
        const binSums = device.createBuffer({ label: 'Split RC bin sums', size: bytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC });

        const compute = GPU_SHADER_STAGE.COMPUTE;
        const readOnly = { type: 'read-only-storage' } as const;
        const sumsBindings = { binding: LIGHT_GROUP_BINDING.binSums, highBinding: LIGHT_GROUP_BINDING.binSumsHigh };
        const ageGroupLayout = device.createBindGroupLayout({
            label: 'Split RC history',
            entries: binSumsLayoutEntries(cutBin, sumsBindings, 'storage'),
        });
        const ageGroup = device.createBindGroup({
            label: 'Split RC history',
            layout: ageGroupLayout,
            entries: binSumsEntries(binSums, cutBin, sumsBindings),
        });

        // Ageing reads no screen, so its layout ends before the screen's group, the last.
        const ageGroups: GPUBindGroupLayout[] = [];
        ageGroups[DEPOSIT_GROUP.probes] = probes.probeGroupLayout;
        ageGroups[DEPOSIT_GROUP.pass] = probes.passGroupLayout;
        ageGroups[DEPOSIT_GROUP.light] = ageGroupLayout;

        const module = device.createShaderModule({
            label: 'Split RC deposit passes',
            code: probes.shaderHead + splitRcDepositPassesWgsl(history, rays.placement, cutBin),
        });
        const ageHistory = device.createComputePipelineAsync({
            label: 'Split RC ageHistory',
            layout: device.createPipelineLayout({ label: 'Split RC history', bindGroupLayouts: ageGroups }),
            compute: { module, entryPoint: 'ageHistory' },
        });
        if (options.fusedTrace) {
            return new SplitRcDeposits(device, probes, rays, history, binSums, cutBin, ageGroup, await ageHistory, null);
        }

        const depositGroupLayout = device.createBindGroupLayout({
            label: 'Split RC deposit',
            entries: [
                ...binSumsLayoutEntries(cutBin, sumsBindings, 'storage'),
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
        return new SplitRcDeposits(device, probes, rays, history, binSums, cutBin, ageGroup, await ageHistory, { depositRays, depositHitRays, groupLayout: depositGroupLayout });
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
     * The count is every traced lane: the screen's, and the network's
     * training rays behind them where there are some (`SplitRcRays.tracedLanes`).
     *
     * @throws Error when no rays were generated yet, or for a solver made
     * for the fused kernel, whose lanes hold their rays and need no transport.
     */
    rayJob(): SplitRcRayJob {
        const rayBuffers = this.rays.buffers;
        const grid = this.rays.grid;
        if (!rayBuffers || !grid) throw new Error("Split RC has no rays yet: call the rays' generate() first");
        if (!rayBuffers.rays) throw new Error('Split RC was made for the fused trace (its lanes hold their rays): it has no ray job for a transport');
        return { rays: rayBuffers.rays, results: rayBuffers.lanes, count: this.rays.tracedLanes };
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
        const { rays, results: lanes } = this.rayJob();
        // Only the screen's lanes are deposited: the network's training rays behind them are not light
        // for any probe, and their source word holds a normal, not a pixel (wgsl/hit-samples.ts).
        const screenLanes = this.rays.grid?.lanes ?? 0;
        if (!this.sized || this.sized.rays !== rays) {
            const group = this.device.createBindGroup({
                label: 'Split RC deposit',
                layout: pipelines.groupLayout,
                entries: [
                    ...binSumsEntries(this.binSums, this.cutBin, { binding: LIGHT_GROUP_BINDING.binSums, highBinding: LIGHT_GROUP_BINDING.binSumsHigh }),
                    // Bound to the screen's lanes exactly: arrayLength() in the deposit passes is their count.
                    { binding: LIGHT_GROUP_BINDING.rays, resource: { buffer: rays, offset: 0, size: screenLanes * RAY_BYTES } },
                    { binding: LIGHT_GROUP_BINDING.lanes, resource: { buffer: lanes, offset: 0, size: screenLanes * laneBytes(this.rays.placement) } },
                ],
            });
            this.sized = { rays, group };
        }
        return { pipelines, group: this.sized.group, lanes: screenLanes };
    }
}

/** Where a group binds the history: its binding, and the second range's when the buffer is cut. */
export interface BinSumsBindingNumbers {
    binding: number;
    highBinding: number;
}

/** The layout entries of the history in a compute pass's group: one, or two when the buffer is bound as two ranges. */
export function binSumsLayoutEntries(cutBin: number | null, { binding, highBinding }: BinSumsBindingNumbers, type: 'storage' | 'read-only-storage'): GPUBindGroupLayoutEntry[] {
    const entry = (number: number): GPUBindGroupLayoutEntry => ({ binding: number, visibility: GPU_SHADER_STAGE.COMPUTE, buffer: { type } });
    return cutBin === null ? [entry(binding)] : [entry(binding), entry(highBinding)];
}

/** The history's bind group entries for {@link binSumsLayoutEntries}: the whole buffer, or its two ranges. */
export function binSumsEntries(binSums: GPUBuffer, cutBin: number | null, { binding, highBinding }: BinSumsBindingNumbers): GPUBindGroupEntry[] {
    if (cutBin === null) return [{ binding, resource: { buffer: binSums } }];
    const cutByte = cutBin * BIN_SUMS_BYTES;
    return [
        { binding, resource: { buffer: binSums, offset: 0, size: cutByte } },
        { binding: highBinding, resource: { buffer: binSums, offset: cutByte, size: binSums.size - cutByte } },
    ];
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
