/**
 * The sparse probes on the GPU: the buffers, and the passes that rebuild the
 * hash tables every frame. `wgsl/probes.ts` explains the scheme and holds
 * the shaders.
 *
 * Later passes (rays, deposits, merge, shading) find probes through
 * {@link SplitRcProbes.shaderHead} and {@link SplitRcProbes.probeGroup}, and
 * read the screen through {@link SplitRcProbes.screenGroup}.
 */

import { GILimitError } from '../../../platform/contract/errors.ts';
import { EMPTY_KEY } from './cells.ts';
import type { Vec3 } from './directions.ts';
import { splitRcLayout, type SplitRcLayout } from './layout.ts';
import { frameJitter } from './sequence.ts';
import { resolveSplitRcSettings, type SplitRcSettings } from './settings.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import { splitRcMathWgsl } from './wgsl/math.ts';
import {
    ALLOCATION_GROUP_BINDING,
    COUNTER,
    countersPerFrame,
    FRAME_BYTES,
    FRAME_OFFSET,
    NO_SLOT,
    NORMAL_ENCODING,
    PASS_GROUP_BINDING,
    PROBE_BYTES,
    PROBE_GROUP_BINDING,
    PROBE_WORKGROUP_SIZE,
    REBUILD_GROUP,
    SCREEN_GROUP_BINDING,
    splitRcLayoutWgsl,
    splitRcProbePassesWgsl,
    splitRcProbeStorageWgsl,
} from './wgsl/probes.ts';

/** Threads along each side of a workgroup of the pass that runs once a pixel. */
const PIXEL_WORKGROUP_SIDE = 8;

/** The screen textures the visible probes come from. */
export interface SplitRcScreen {
    /**
     * World position of each pixel's surface in rgb. Alpha is above 0 where
     * there is a surface and 0 on the background. Use 32-bit floats
     * (`rgba32float`): 16-bit floats step by 7.8 mm between 8 and 16 m, which
     * moves surfaces across cell faces.
     */
    worldPosition: GPUTextureView;
    /** World normal of each pixel's surface in rgb, stored as {@link normalEncoding} says. */
    worldNormal: GPUTextureView;
    width: number;
    height: number;
    /**
     * How `worldNormal` stores a normal, the two ways the GI platform's
     * `FrameScreen` allows: `'snorm-float'` (the default), signed floats of
     * unit length, used as they are; or `'unorm'`, `n × 0.5 + 0.5` in 0..1
     * (an 8-bit colour target, say), which the solver maps back and makes
     * unit length again.
     */
    normalEncoding?: 'snorm-float' | 'unorm';
}

/** What one cascade held in a frame. */
export interface SplitRcCascadeStats {
    /** Probes alive. */
    probes: number;
    /** The most it can hold. */
    capacity: number;
    /** Probes that were new this frame. */
    born: number;
    /** Cells that needed a probe and got none, because the cascade was full. Raise `maxProbes` if this stays above 0. */
    unassigned: number;
    /** Requests the hash table had no room for. Only happens far past `maxProbes`. */
    refusedRequests: number;
}

export interface SplitRcProbeStats {
    /** The frame the numbers are from. */
    frame: number;
    cascades: SplitRcCascadeStats[];
}

/** The buffers of the probe storage. All can be copied from, for statistics and debug views. */
export interface SplitRcProbeBuffers {
    /** `SplitRcFrame`: what changes every frame. */
    frame: GPUBuffer;
    /** Keys of both frames' hash tables. */
    tableKeys: GPUBuffer;
    /** The slot of each table entry's probe. */
    tableSlots: GPUBuffer;
    /** `SplitRcProbe` records of all cascades. */
    probes: GPUBuffer;
    /** Per cascade, the slots that held no probe last frame. */
    freeList: GPUBuffer;
    /** Two frames of counters, see `COUNTER`. */
    counters: GPUBuffer;
}

interface ProbePipelines {
    clearTables: GPUComputePipeline;
    requestKeptProbes: GPUComputePipeline;
    requestPixelProbes: GPUComputePipeline;
    requestParentProbes: GPUComputePipeline;
    assignSlots: GPUComputePipeline;
    listFreeSlots: GPUComputePipeline;
}

export class SplitRcProbes {
    /**
     * The start of every shader that finds probes: the settings and layout as
     * constants, the math, and the probe storage bound in group 0.
     */
    readonly shaderHead: string;
    /** Layout and bind group of group 0: the frame constants, the tables and the probe records. */
    readonly probeGroupLayout: GPUBindGroupLayout;
    readonly probeGroup: GPUBindGroup;
    /** Layout of the group with a per-cascade pass's cascade, and one bind group per cascade. */
    readonly passGroupLayout: GPUBindGroupLayout;
    readonly passGroups: readonly GPUBindGroup[];
    /** Layout of the group with the screen textures (`splitRcScreenWgsl`). */
    readonly screenGroupLayout: GPUBindGroupLayout;

    private frameNumber = 0;
    private cachedScreenGroup: GPUBindGroup | null = null;
    private screenViews: [GPUTextureView, GPUTextureView] | null = null;

    private constructor(
        private readonly device: GPUDevice,
        readonly settings: SplitRcSettings,
        readonly layout: SplitRcLayout,
        readonly buffers: SplitRcProbeBuffers,
        private readonly passConstants: readonly GPUBuffer[],
        private readonly allocationGroup: GPUBindGroup,
        private readonly pipelines: ProbePipelines,
        groups: Pick<SplitRcProbes, 'shaderHead' | 'probeGroupLayout' | 'probeGroup' | 'passGroupLayout' | 'passGroups' | 'screenGroupLayout'>,
    ) {
        this.shaderHead = groups.shaderHead;
        this.probeGroupLayout = groups.probeGroupLayout;
        this.probeGroup = groups.probeGroup;
        this.passGroupLayout = groups.passGroupLayout;
        this.passGroups = groups.passGroups;
        this.screenGroupLayout = groups.screenGroupLayout;
    }

    /**
     * Creates the storage and compiles the passes.
     *
     * @throws RangeError for settings the storage can't represent.
     * @throws GILimitError when the settings need more than the device allows.
     */
    static async create(device: GPUDevice, partialSettings: Partial<SplitRcSettings> = {}): Promise<SplitRcProbes> {
        const settings = resolveSplitRcSettings(partialSettings);
        const layout = splitRcLayout(settings);
        checkLimits(device, layout);

        const contents = initialContents(layout);
        const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const createStorage = (label: string, bytes: number, initial?: Uint32Array) => {
            const buffer = device.createBuffer({ label, size: bytes, usage: storage, mappedAtCreation: initial !== undefined });
            if (initial) {
                new Uint32Array(buffer.getMappedRange()).set(initial);
                buffer.unmap();
            }
            return buffer;
        };
        const buffers: SplitRcProbeBuffers = {
            frame: device.createBuffer({
                label: 'Split RC frame constants',
                size: FRAME_BYTES,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            }),
            tableKeys: createStorage('Split RC table keys', contents.tableKeys.byteLength, contents.tableKeys),
            tableSlots: createStorage('Split RC table slots', contents.tableSlots.byteLength, contents.tableSlots),
            // Zero: no probe is alive, since frames count from 1.
            probes: createStorage('Split RC probes', layout.slots * PROBE_BYTES),
            freeList: createStorage('Split RC free list', contents.freeList.byteLength, contents.freeList),
            counters: createStorage('Split RC counters', contents.counters.byteLength, contents.counters),
        };

        // One small constant buffer per cascade, written once: a per-cascade pass binds its cascade's.
        const passConstants = layout.cascades.map((_, cascade) => {
            const buffer = device.createBuffer({
                label: `Split RC pass constants, cascade ${cascade}`,
                size: 16,
                usage: GPUBufferUsage.UNIFORM,
                mappedAtCreation: true,
            });
            new Uint32Array(buffer.getMappedRange())[0] = cascade;
            buffer.unmap();
            return buffer;
        });

        const compute = GPUShaderStage.COMPUTE;
        const probeGroupLayout = device.createBindGroupLayout({
            label: 'Split RC probes',
            entries: [
                { binding: PROBE_GROUP_BINDING.frame, visibility: compute, buffer: { type: 'uniform' } },
                { binding: PROBE_GROUP_BINDING.tableKeys, visibility: compute, buffer: { type: 'storage' } },
                { binding: PROBE_GROUP_BINDING.tableSlots, visibility: compute, buffer: { type: 'storage' } },
                { binding: PROBE_GROUP_BINDING.probes, visibility: compute, buffer: { type: 'storage' } },
            ],
        });
        const passGroupLayout = device.createBindGroupLayout({
            label: 'Split RC pass',
            entries: [{ binding: PASS_GROUP_BINDING.pass, visibility: compute, buffer: { type: 'uniform' } }],
        });
        const allocationGroupLayout = device.createBindGroupLayout({
            label: 'Split RC allocation',
            entries: [
                { binding: ALLOCATION_GROUP_BINDING.freeList, visibility: compute, buffer: { type: 'storage' } },
                { binding: ALLOCATION_GROUP_BINDING.counters, visibility: compute, buffer: { type: 'storage' } },
            ],
        });
        // 'unfilterable-float' takes 32-bit and 16-bit float textures alike; the passes only load texels.
        const screenGroupLayout = device.createBindGroupLayout({
            label: 'Split RC screen',
            entries: [
                { binding: SCREEN_GROUP_BINDING.worldPosition, visibility: compute, texture: { sampleType: 'unfilterable-float' } },
                { binding: SCREEN_GROUP_BINDING.worldNormal, visibility: compute, texture: { sampleType: 'unfilterable-float' } },
            ],
        });

        const probeGroup = device.createBindGroup({
            label: 'Split RC probes',
            layout: probeGroupLayout,
            entries: [
                { binding: PROBE_GROUP_BINDING.frame, resource: { buffer: buffers.frame } },
                { binding: PROBE_GROUP_BINDING.tableKeys, resource: { buffer: buffers.tableKeys } },
                { binding: PROBE_GROUP_BINDING.tableSlots, resource: { buffer: buffers.tableSlots } },
                { binding: PROBE_GROUP_BINDING.probes, resource: { buffer: buffers.probes } },
            ],
        });
        const passGroups = passConstants.map((buffer, cascade) =>
            device.createBindGroup({
                label: `Split RC pass, cascade ${cascade}`,
                layout: passGroupLayout,
                entries: [{ binding: PASS_GROUP_BINDING.pass, resource: { buffer } }],
            }),
        );
        const allocationGroup = device.createBindGroup({
            label: 'Split RC allocation',
            layout: allocationGroupLayout,
            entries: [
                { binding: ALLOCATION_GROUP_BINDING.freeList, resource: { buffer: buffers.freeList } },
                { binding: ALLOCATION_GROUP_BINDING.counters, resource: { buffer: buffers.counters } },
            ],
        });

        const shaderHead = splitRcMathWgsl(settings) + splitRcLayoutWgsl(layout) + splitRcProbeStorageWgsl(REBUILD_GROUP.probes);
        const module = device.createShaderModule({
            label: 'Split RC probe passes',
            code: shaderHead + splitRcProbePassesWgsl(layout),
        });
        // Only the pixel pass reads the screen, so only its pipeline layout has the screen's group, the last.
        const groupLayouts: GPUBindGroupLayout[] = [];
        groupLayouts[REBUILD_GROUP.probes] = probeGroupLayout;
        groupLayouts[REBUILD_GROUP.pass] = passGroupLayout;
        groupLayouts[REBUILD_GROUP.allocation] = allocationGroupLayout;
        groupLayouts[REBUILD_GROUP.screen] = screenGroupLayout;
        const withoutScreen = device.createPipelineLayout({
            label: 'Split RC rebuild',
            bindGroupLayouts: groupLayouts.slice(0, REBUILD_GROUP.screen),
        });
        const withScreen = device.createPipelineLayout({ label: 'Split RC rebuild, with the screen', bindGroupLayouts: groupLayouts });
        const pipeline = (entryPoint: keyof ProbePipelines) =>
            device.createComputePipelineAsync({
                label: `Split RC ${entryPoint}`,
                layout: entryPoint === 'requestPixelProbes' ? withScreen : withoutScreen,
                compute: { module, entryPoint },
            });
        const [clearTables, requestKeptProbes, requestPixelProbes, requestParentProbes, assignSlots, listFreeSlots] = await Promise.all([
            pipeline('clearTables'),
            pipeline('requestKeptProbes'),
            pipeline('requestPixelProbes'),
            pipeline('requestParentProbes'),
            pipeline('assignSlots'),
            pipeline('listFreeSlots'),
        ]);

        return new SplitRcProbes(
            device,
            settings,
            layout,
            buffers,
            passConstants,
            allocationGroup,
            { clearTables, requestKeptProbes, requestPixelProbes, requestParentProbes, assignSlots, listFreeSlots },
            { shaderHead, probeGroupLayout, probeGroup, passGroupLayout, passGroups, screenGroupLayout },
        );
    }

    /** The frame the last {@link rebuild} was for. Counts from 1; 0 before the first. */
    get frame(): number {
        return this.frameNumber;
    }

    /** Bytes of GPU memory the probe storage holds. */
    get bytes(): number {
        return Object.values(this.buffers).reduce((total, buffer) => total + buffer.size, 0);
    }

    /**
     * Starts a frame: rebuilds the tables for what the screen shows.
     *
     * Afterwards every pixel with a surface has a probe in every cascade
     * (unless a cascade is full), probes that were there last frame have kept
     * their slots, and slots nobody asked for are free for next frame.
     *
     * Submit the encoder before calling this again: the frame constants are
     * written to the queue here, and a second call would overwrite them for
     * the first frame's passes too.
     *
     * @param camera World position of the camera, the centre of the levels of detail.
     * @param requestMore Runs passes of the caller's that ask for more
     * first-cascade probes (the second bounce asks for the probes at last
     * frame's hits). It is called inside the rebuild's compute pass, after
     * the probes the screen asked for have their slots, so that a pool
     * with little room runs out for the caller's probes and not for the
     * screen's (Chandra gives the screen's probes their slots first too,
     * `main.rs:410`). It may set its own pipelines and bind groups. Its
     * shader asks with `splitRcInsert(0u, key)` from the store's shader
     * head; a key the table has no room for is dropped without being
     * counted in `refusedRequests`.
     */
    rebuild(encoder: GPUCommandEncoder, screen: SplitRcScreen, camera: Vec3, requestMore?: (pass: GPUComputePassEncoder) => void, timer?: GpuTimerScope): void {
        this.frameNumber += 1;
        const frameConstants = new ArrayBuffer(FRAME_BYTES);
        new Float32Array(frameConstants, FRAME_OFFSET.camera, 3).set(camera);
        new Uint32Array(frameConstants, FRAME_OFFSET.frame, 1)[0] = this.frameNumber;
        new Float32Array(frameConstants, FRAME_OFFSET.jitter, 2).set(frameJitter(this.frameNumber));
        new Uint32Array(frameConstants, FRAME_OFFSET.normalEncoding, 1)[0] = screen.normalEncoding === 'unorm' ? NORMAL_ENCODING.unorm : NORMAL_ENCODING.snormFloat;
        this.device.queue.writeBuffer(this.buffers.frame, 0, frameConstants);

        const { cascades, tableEntries } = this.layout;
        const pass = beginPass(encoder, 'Split RC probe tables', timer, 'probes');
        const run = (pipeline: GPUComputePipeline, threads: number) => {
            pass.setPipeline(pipeline);
            pass.dispatchWorkgroups(Math.ceil(threads / PROBE_WORKGROUP_SIZE));
        };
        pass.setBindGroup(REBUILD_GROUP.probes, this.probeGroup);
        pass.setBindGroup(REBUILD_GROUP.pass, this.passGroups[0]);
        pass.setBindGroup(REBUILD_GROUP.allocation, this.allocationGroup);

        run(this.pipelines.clearTables, tableEntries);
        run(this.pipelines.requestKeptProbes, cascades[0].capacity);
        pass.setBindGroup(REBUILD_GROUP.screen, this.screenGroup(screen));
        pass.setPipeline(this.pipelines.requestPixelProbes);
        pass.dispatchWorkgroups(Math.ceil(screen.width / PIXEL_WORKGROUP_SIDE), Math.ceil(screen.height / PIXEL_WORKGROUP_SIDE));
        if (requestMore) {
            // The screen's probes take their slots before the caller asks for more.
            run(this.pipelines.assignSlots, cascades[0].tableSize);
            requestMore(pass);
            // The caller's passes may have set other bind groups.
            pass.setBindGroup(REBUILD_GROUP.probes, this.probeGroup);
            pass.setBindGroup(REBUILD_GROUP.allocation, this.allocationGroup);
        }

        // Bottom up: a cascade's probes must have their slots before they ask for the next cascade's.
        for (const [cascade, { capacity, tableSize }] of cascades.entries()) {
            pass.setBindGroup(REBUILD_GROUP.pass, this.passGroups[cascade]);
            if (cascade > 0) run(this.pipelines.requestParentProbes, cascades[cascade - 1].capacity);
            run(this.pipelines.assignSlots, tableSize);
            run(this.pipelines.listFreeSlots, capacity);
        }
        pass.end();
    }

    /** Forgets every probe. The next {@link rebuild} is frame 1 again. */
    reset(): void {
        const contents = initialContents(this.layout);
        const { queue } = this.device;
        queue.writeBuffer(this.buffers.tableKeys, 0, contents.tableKeys);
        queue.writeBuffer(this.buffers.tableSlots, 0, contents.tableSlots);
        queue.writeBuffer(this.buffers.probes, 0, new Uint32Array(this.buffers.probes.size / 4));
        queue.writeBuffer(this.buffers.freeList, 0, contents.freeList);
        queue.writeBuffer(this.buffers.counters, 0, contents.counters);
        this.frameNumber = 0;
    }

    /**
     * Reads back how full each cascade was in the last frame passed to
     * {@link rebuild}. Call it after that frame's encoder is submitted: the
     * copy made here is queued at once, and would run before a rebuild that
     * is still waiting in an encoder. Takes a frame or two to arrive.
     */
    async readStats(): Promise<SplitRcProbeStats> {
        const frame = this.frameNumber;
        const { counters } = this.buffers;
        const readback = this.device.createBuffer({
            label: 'Split RC counters readback',
            size: counters.size,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        try {
            const encoder = this.device.createCommandEncoder({ label: 'Split RC counters readback' });
            encoder.copyBufferToBuffer(counters, 0, readback, 0, counters.size);
            this.device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            const words = new Uint32Array(readback.getMappedRange());
            const cascadeCount = this.layout.cascades.length;
            // The counters of a frame are at the half its number's lowest bit names, like its tables.
            const base = (frame & 1) * countersPerFrame(this.layout);
            const counter = (kind: number, cascade: number) => words[base + kind * cascadeCount + cascade];
            return {
                frame,
                cascades: this.layout.cascades.map(({ capacity }, cascade) => ({
                    probes: counter(COUNTER.probes, cascade),
                    capacity,
                    born: counter(COUNTER.requested, cascade) - counter(COUNTER.unassigned, cascade),
                    unassigned: counter(COUNTER.unassigned, cascade),
                    refusedRequests: counter(COUNTER.refused, cascade),
                })),
            };
        } finally {
            readback.destroy();
        }
    }

    dispose(): void {
        for (const buffer of Object.values(this.buffers)) buffer.destroy();
        for (const buffer of this.passConstants) buffer.destroy();
    }

    /** The bind group of a screen's textures, made again only when the textures change. */
    screenGroup(screen: SplitRcScreen): GPUBindGroup {
        const views = this.screenViews;
        if (this.cachedScreenGroup && views && views[0] === screen.worldPosition && views[1] === screen.worldNormal) {
            return this.cachedScreenGroup;
        }
        this.screenViews = [screen.worldPosition, screen.worldNormal];
        this.cachedScreenGroup = this.device.createBindGroup({
            label: 'Split RC screen',
            layout: this.screenGroupLayout,
            entries: [
                { binding: SCREEN_GROUP_BINDING.worldPosition, resource: screen.worldPosition },
                { binding: SCREEN_GROUP_BINDING.worldNormal, resource: screen.worldNormal },
            ],
        });
        return this.cachedScreenGroup;
    }
}

/** What the buffers hold before the first frame: empty tables, and every slot free. */
function initialContents(layout: SplitRcLayout): Record<'tableKeys' | 'tableSlots' | 'freeList' | 'counters', Uint32Array<ArrayBuffer>> {
    const tableKeys = new Uint32Array(layout.tableEntries * 2).fill(EMPTY_KEY);
    const tableSlots = new Uint32Array(layout.tableEntries * 2).fill(NO_SLOT);
    const freeList = new Uint32Array(layout.slots);
    const perFrame = countersPerFrame(layout);
    const counters = new Uint32Array(perFrame * 2);
    for (const [cascade, { capacity, slotOffset }] of layout.cascades.entries()) {
        for (let slot = 0; slot < capacity; slot++) freeList[slotOffset + slot] = slot;
        // Both halves say every slot is free, so whichever half "last frame" names first is right.
        const free = COUNTER.free * layout.cascades.length + cascade;
        counters[free] = capacity;
        counters[perFrame + free] = capacity;
    }
    return { tableKeys, tableSlots, freeList, counters };
}

/** Throws when the storage or a pass's dispatch needs more than the device allows. */
function checkLimits(device: GPUDevice, layout: SplitRcLayout): void {
    const { limits } = device;
    const largestBuffer = Math.max(layout.tableEntries * 2 * 4, layout.slots * PROBE_BYTES);
    if (largestBuffer > limits.maxStorageBufferBindingSize) {
        throw new GILimitError('maxStorageBufferBindingSize', largestBuffer, limits.maxStorageBufferBindingSize);
    }
    if (largestBuffer > limits.maxBufferSize) {
        throw new GILimitError('maxBufferSize', largestBuffer, limits.maxBufferSize);
    }
    // The longest dispatch clears one frame's tables, a thread an entry.
    const workgroups = Math.ceil(layout.tableEntries / PROBE_WORKGROUP_SIZE);
    if (workgroups > limits.maxComputeWorkgroupsPerDimension) {
        throw new GILimitError('maxComputeWorkgroupsPerDimension', workgroups, limits.maxComputeWorkgroupsPerDimension);
    }
}
