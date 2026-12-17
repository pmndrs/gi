/**
 * The frame's rays on the GPU: which pixels trace, which part of the R2
 * sequence each probe draws from, and the rays themselves, ready for the
 * transport. `wgsl/rays.ts` explains the scheme and holds the shaders.
 *
 * It also holds the lanes' records (`SplitRcLane` in `transport.ts`): the
 * ray passes write each lane's source there, and the transport its result.
 * A solver made for the fused kernel keeps each lane's ray in its record too
 * (`SplitRcRayPlacement` 'in-lanes'), and then there is no ray buffer.
 *
 * With training rays from hits (`hitSamples`, for the network bounce,
 * pmndrs/gi#152, and the hit grid) both buffers hold that many lanes more,
 * behind the screen's: the tail (`wgsl/hit-samples.ts`). The transport and
 * the source's pass that adds the bounce cover every lane (`tracedLanes`);
 * the deposit and the other passes that run a thread a screen lane stop at
 * `grid.lanes`.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import type { SplitRcProbes, SplitRcScreen } from './probes.ts';
import { rayGrid, type RayGrid } from './ray-grid.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import { laneBytes, type SplitRcRayPlacement } from './transport.ts';
import { linearDispatch } from './dispatch.ts';
import { checkHitSamples, splitRcHitSampleRaysWgsl } from './wgsl/hit-samples.ts';
import {
    LANE_WORKGROUP_SIDE,
    PROBE_RAYS_BYTES,
    RAY_BYTES,
    RAY_GRID_BYTES,
    RAY_GRID_OFFSET,
    RAY_GROUP,
    RAY_GROUP_BINDING,
    RAY_SLOT_WORKGROUP_SIZE,
    splitRcRayPassesWgsl,
} from './wgsl/rays.ts';
import { GPU_BUFFER_USAGE, GPU_SHADER_STAGE } from './gpu-constants.ts';

export interface SplitRcRayOptions {
    /**
     * Pixels along each side of the block of pixels that traces one ray a
     * frame. 1, the default, is the paper's one ray a pixel. 2 traces a
     * quarter as many.
     */
    rayStride?: number;
    maxRayLanes?: number;
    /**
     * Where each lane's ray is kept (`transport.ts`): 'own-buffer', the
     * default, for a transport; 'in-lanes' for the fused kernel.
     */
    placement?: SplitRcRayPlacement;
    /**
     * Training rays a frame from last frame's hits, for the network bounce
     * or the hit grid (`hitSamples`, `wgsl/hit-samples.ts`): lanes behind the
     * screen's, traced with them and never deposited. 0, the default, adds
     * none. Only on the 'own-buffer' placement.
     */
    hitSamples?: number;
}

/** The buffers of a screen size's rays. Replaced when the screen size changes. */
export interface SplitRcRayBuffers {
    /**
     * `SplitRcRay` a lane: origin and nearest distance, direction and
     * farthest distance. What the transport traces. Null on the 'in-lanes'
     * placement, where the rays are in the lanes' records.
     */
    rays: GPUBuffer | null;
    /**
     * A record a lane (`transport.ts`): the transport's result for the
     * lane's ray, and the lane's source, the pixel its ray starts from
     * (y × width + x) or `NO_RAY`. The transport's `results`. On the
     * 'in-lanes' placement the record also holds the ray
     * (`SplitRcLaneWithRay`, `laneBytes('in-lanes')` a record).
     */
    lanes: GPUBuffer;
}

interface RayPipelines {
    clearProbeRays: GPUComputePipeline;
    countRays: GPUComputePipeline;
    sumRaysIntoParents: GPUComputePipeline;
    assignRuns: GPUComputePipeline;
    generateRays: GPUComputePipeline;
    /** Null without training rays. */
    generateHitSampleRays: GPUComputePipeline | null;
}

interface SizedForScreen {
    width: number;
    height: number;
    grid: RayGrid;
    buffers: SplitRcRayBuffers;
    group: GPUBindGroup;
}

export class SplitRcRays {
    private sized: SizedForScreen | null = null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly probes: SplitRcProbes,
        /** Pixels along each side of the block that traces one ray a frame. */
        readonly rayStride: number,
        readonly maxRayLanes: number,
        /** Where each lane's ray is kept: its own buffer, or the lane's record. */
        readonly placement: SplitRcRayPlacement,
        /** The training rays from hits a frame, in the tail behind the screen's lanes (0 for none). */
        readonly hitSamples: number,
        /** `SplitRcRayGrid`: the blocks of the current screen size. */
        private readonly gridConstants: GPUBuffer,
        /** `SplitRcProbeRays` a probe slot: its rays this frame and its run of the R2 sequence. Can be copied from. */
        readonly probeRays: GPUBuffer,
        /** The places of the R2 sequence handed out this frame: the rays that found a probe. Can be copied from. */
        readonly runCursor: GPUBuffer,
        private readonly groupLayout: GPUBindGroupLayout,
        private readonly pipelines: RayPipelines,
    ) {}

    /** Compiles the ray passes for a probe store. */
    static async create(device: GPUDevice, probes: SplitRcProbes, options: SplitRcRayOptions = {}): Promise<SplitRcRays> {
        const rayStride = options.rayStride ?? 1;
        const placement = options.placement ?? 'own-buffer';
        const hitSamples = options.hitSamples ?? 0;
        // Checks the stride and the training rays before anything is created.
        rayGrid(1, 1, rayStride, options.maxRayLanes);
        checkHitSamples(hitSamples);
        if (hitSamples > 0 && placement !== 'own-buffer') throw new Error('Split RC: the training rays from hits run on the separate passes only, where the rays are a buffer of their own');

        const storage = GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC;
        // Also bound as storage, read only, by the network bounce (pmndrs/gi#152): `@pathtracer/mlp`
        // reads its record count from a storage buffer, and the lane count here is that count. A
        // usage flag, not another buffer (`laneCount`).
        const gridConstants = device.createBuffer({
            label: 'Split RC ray grid',
            size: RAY_GRID_BYTES,
            usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
        });
        const probeRays = device.createBuffer({ label: 'Split RC probe rays', size: probes.layout.slots * PROBE_RAYS_BYTES, usage: storage });
        const runCursor = device.createBuffer({ label: 'Split RC run cursor', size: 4, usage: storage });

        const compute = GPU_SHADER_STAGE.COMPUTE;
        const groupLayout = device.createBindGroupLayout({
            label: 'Split RC rays',
            entries: [
                { binding: RAY_GROUP_BINDING.grid, visibility: compute, buffer: { type: 'uniform' } },
                { binding: RAY_GROUP_BINDING.probeRays, visibility: compute, buffer: { type: 'storage' } },
                { binding: RAY_GROUP_BINDING.runCursor, visibility: compute, buffer: { type: 'storage' } },
                // No ray buffer when the lanes' records hold the rays.
                ...(placement === 'own-buffer' ? [{ binding: RAY_GROUP_BINDING.rays, visibility: compute, buffer: { type: 'storage' } } as const] : []),
                { binding: RAY_GROUP_BINDING.lanes, visibility: compute, buffer: { type: 'storage' } },
            ],
        });
        const groupLayouts: GPUBindGroupLayout[] = [];
        groupLayouts[RAY_GROUP.probes] = probes.probeGroupLayout;
        groupLayouts[RAY_GROUP.pass] = probes.passGroupLayout;
        groupLayouts[RAY_GROUP.rays] = groupLayout;
        groupLayouts[RAY_GROUP.screen] = probes.screenGroupLayout;
        const layout = device.createPipelineLayout({ label: 'Split RC rays', bindGroupLayouts: groupLayouts });
        const module = device.createShaderModule({ label: 'Split RC ray passes', code: probes.readingShaderHead + splitRcRayPassesWgsl(placement) });
        const pipeline = (entryPoint: keyof RayPipelines) =>
            device.createComputePipelineAsync({ label: `Split RC ${entryPoint}`, layout, compute: { module, entryPoint } });
        // Its own module, compiled only when asked for: without training rays the ray passes are as they were.
        const hitSampleRays = () =>
            device.createComputePipelineAsync({
                label: 'Split RC generateHitSampleRays',
                layout,
                compute: { module: device.createShaderModule({ label: 'Split RC training rays from hits', code: probes.readingShaderHead + splitRcHitSampleRaysWgsl() }), entryPoint: 'generateHitSampleRays' },
            });
        const [clearProbeRays, countRays, sumRaysIntoParents, assignRuns, generateRays, generateHitSampleRays] = await Promise.all([
            pipeline('clearProbeRays'),
            pipeline('countRays'),
            pipeline('sumRaysIntoParents'),
            pipeline('assignRuns'),
            pipeline('generateRays'),
            hitSamples > 0 ? hitSampleRays() : null,
        ]);
        return new SplitRcRays(device, probes, rayStride, options.maxRayLanes ?? 0, placement, hitSamples, gridConstants, probeRays, runCursor, groupLayout, {
            clearProbeRays,
            countRays,
            sumRaysIntoParents,
            assignRuns,
            generateRays,
            generateHitSampleRays,
        });
    }

    /**
     * Where the GPU holds the current screen's traced lane count, the
     * screen's lanes and the training rays' tail ({@link tracedLanes}): a
     * word of the ray grid's constants, a buffer with the `STORAGE` usage,
     * for a pass that takes its record count from a buffer rather than from
     * the CPU (the network bounce's inference and training,
     * `platform-network-bounce.ts`).
     */
    get tracedLaneCount(): { readonly buffer: GPUBuffer; readonly word: number } {
        return { buffer: this.gridConstants, word: RAY_GRID_OFFSET.tracedLanes / 4 };
    }

    /**
     * The ray grid's constants (`SplitRcRayGrid` in `wgsl/rays.ts`): the
     * screen's lanes and the traced lanes, for a pass that binds them as a
     * uniform (the hit grid's, `hit-grid.ts`).
     */
    get gridBuffer(): GPUBuffer {
        return this.gridConstants;
    }

    /** The blocks of the screen size last passed to {@link generate}, or null before the first call. */
    get grid(): RayGrid | null {
        return this.sized?.grid ?? null;
    }

    /**
     * The lanes the transport traces: the screen's (`grid.lanes`), then the
     * training rays' tail ({@link hitSamples}). 0 before the first
     * {@link generate}.
     */
    get tracedLanes(): number {
        return this.sized ? this.sized.grid.lanes + this.hitSamples : 0;
    }

    /** The ray buffers of the screen size last passed to {@link generate}, or null before the first call. */
    get buffers(): SplitRcRayBuffers | null {
        return this.sized?.buffers ?? null;
    }

    /** Bytes of GPU memory the rays hold at the current screen size. */
    get bytes(): number {
        const perScreen = this.sized ? (this.sized.buffers.rays?.size ?? 0) + this.sized.buffers.lanes.size : 0;
        return this.gridConstants.size + this.probeRays.size + this.runCursor.size + perScreen;
    }

    /**
     * Generates the frame's rays. Call it after the probe store's `rebuild`
     * for the same screen, in the same encoder: the rays are drawn from the
     * probes that rebuild set up.
     *
     * Afterwards {@link buffers} holds a ray for every lane whose pixel has a
     * probe, and a ray of no reach for the others; with training rays, the
     * tail behind them holds a ray from a hit of the frame before for every
     * tail lane that found one (`wgsl/hit-samples.ts`).
     *
     * One screen size per submit: a new size replaces the buffers and the
     * grid constants at once, so passes encoded for the old size, or a bind
     * group that still holds the old buffers, must be submitted or dropped
     * first.
     *
     * @throws GILimitError when the screen needs more rays than the device's buffers can hold.
     */
    generate(encoder: GPUCommandEncoder, screen: SplitRcScreen, timer?: GpuTimerScope): void {
        const sized = this.sizeFor(screen.width, screen.height);
        const { cascades, slots } = this.probes.layout;
        const pass = beginPass(encoder, 'Split RC rays', timer, 'rays');
        pass.setBindGroup(RAY_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(RAY_GROUP.pass, this.probes.passGroups[0]);
        pass.setBindGroup(RAY_GROUP.rays, sized.group);
        pass.setBindGroup(RAY_GROUP.screen, this.probes.screenGroup(screen));
        // The training rays first: they start at last frame's hits, which the screen's rays below
        // overwrite. A dispatch's writes are seen by the next one in the same pass.
        const hitSampleRays = this.pipelines.generateHitSampleRays;
        if (hitSampleRays) {
            pass.setPipeline(hitSampleRays);
            pass.dispatchWorkgroups(...linearDispatch(this.hitSamples, this.device.limits.maxComputeWorkgroupsPerDimension));
        }
        const perSlot = (pipeline: GPUComputePipeline, slotCount: number) => {
            pass.setPipeline(pipeline);
            pass.dispatchWorkgroups(Math.ceil(slotCount / RAY_SLOT_WORKGROUP_SIZE));
        };
        const perLane = (pipeline: GPUComputePipeline) => {
            pass.setPipeline(pipeline);
            pass.dispatchWorkgroups(Math.ceil(sized.grid.columns / LANE_WORKGROUP_SIDE), Math.ceil(sized.grid.rows / LANE_WORKGROUP_SIDE));
        };

        // The longest of these dispatches is shorter than the store's clear of its tables, which the store checked against the device.
        perSlot(this.pipelines.clearProbeRays, slots);
        perLane(this.pipelines.countRays);
        // Bottom up: a cascade's counts must be whole before they are added into the next.
        for (let cascade = 1; cascade < cascades.length; cascade++) {
            pass.setBindGroup(RAY_GROUP.pass, this.probes.passGroups[cascade]);
            perSlot(this.pipelines.sumRaysIntoParents, cascades[cascade - 1].capacity);
        }
        // Top down: a probe must have its run before it splits it among the probes inside it.
        for (let cascade = cascades.length - 1; cascade >= 0; cascade--) {
            pass.setBindGroup(RAY_GROUP.pass, this.probes.passGroups[cascade]);
            perSlot(this.pipelines.assignRuns, cascades[cascade].capacity);
        }
        perLane(this.pipelines.generateRays);
        pass.end();
    }

    dispose(): void {
        this.gridConstants.destroy();
        this.probeRays.destroy();
        this.runCursor.destroy();
        this.destroySized();
    }

    private destroySized(): void {
        this.sized?.buffers.rays?.destroy();
        this.sized?.buffers.lanes.destroy();
        this.sized = null;
    }

    /** The lanes and buffers for a screen size, made again only when the size changes. */
    private sizeFor(width: number, height: number): SizedForScreen {
        if (this.sized && this.sized.width === width && this.sized.height === height) return this.sized;
        const grid = rayGrid(width, height, this.rayStride, this.maxRayLanes, this.sized?.grid.stride);
        const { limits } = this.device;
        // The training rays' tail is behind the screen's lanes in both buffers.
        const tracedLanes = grid.lanes + this.hitSamples;
        const rayBytes = tracedLanes * RAY_BYTES;
        const recordBytes = tracedLanes * laneBytes(this.placement);
        // The lanes' records are the larger of the two buffers: if they fit, so do the rays.
        if (recordBytes > limits.maxStorageBufferBindingSize) {
            throw new GILimitError('maxStorageBufferBindingSize', recordBytes, limits.maxStorageBufferBindingSize);
        }
        if (recordBytes > limits.maxBufferSize) throw new GILimitError('maxBufferSize', recordBytes, limits.maxBufferSize);

        this.destroySized();
        const constants = new Uint32Array(RAY_GRID_BYTES / 4);
        constants[RAY_GRID_OFFSET.stride / 4] = grid.stride;
        constants[RAY_GRID_OFFSET.columns / 4] = grid.columns;
        constants[RAY_GRID_OFFSET.lanes / 4] = grid.lanes;
        constants[RAY_GRID_OFFSET.tracedLanes / 4] = tracedLanes;
        this.device.queue.writeBuffer(this.gridConstants, 0, constants);

        const storage = GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC;
        const rays = this.placement === 'own-buffer' ? this.device.createBuffer({ label: 'Split RC rays', size: rayBytes, usage: storage }) : null;
        const buffers: SplitRcRayBuffers = {
            rays,
            lanes: this.device.createBuffer({ label: 'Split RC ray lanes', size: recordBytes, usage: storage }),
        };
        const group = this.device.createBindGroup({
            label: 'Split RC rays',
            layout: this.groupLayout,
            entries: [
                { binding: RAY_GROUP_BINDING.grid, resource: { buffer: this.gridConstants } },
                { binding: RAY_GROUP_BINDING.probeRays, resource: { buffer: this.probeRays } },
                { binding: RAY_GROUP_BINDING.runCursor, resource: { buffer: this.runCursor } },
                ...(rays ? [{ binding: RAY_GROUP_BINDING.rays, resource: { buffer: rays } }] : []),
                { binding: RAY_GROUP_BINDING.lanes, resource: { buffer: buffers.lanes } },
            ],
        });
        this.sized = { width, height, grid, buffers, group };
        return this.sized;
    }
}
