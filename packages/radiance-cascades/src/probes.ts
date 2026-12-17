/**
 * The sparse probes on the GPU: the buffers, and the passes that rebuild the
 * hash tables every frame. `wgsl/probes.ts` explains the scheme and holds
 * the shaders.
 *
 * Later passes (rays, deposits, merge, shading) find probes through
 * {@link SplitRcProbes.shaderHead} and {@link SplitRcProbes.probeGroup}, and
 * read the screen through {@link SplitRcProbes.screenGroup}.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import { EMPTY_KEY } from './cells.ts';
import type { Vec3 } from './directions.ts';
import { NO_SPLIT_RC_CHANGES, type SplitRcChanges } from './history.ts';
import { splitRcLayout, type SplitRcLayout } from './layout.ts';
import { frameJitter } from './sequence.ts';
import { resolveSplitRcSettings, type SplitRcSettings } from './settings.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import { splitRcMathWgsl } from './wgsl/math.ts';
import {
    CHANGE_BOX_BYTES,
    CHANGE_BOX_OFFSET,
    COUNTER,
    FRAME_BYTES,
    FRAME_OFFSET,
    NO_SLOT,
    NORMAL_ENCODING,
    PASS_GROUP_BINDING,
    PROBE_GROUP_BINDING,
    PROBE_WORKGROUP_SIZE,
    probeStorageLayout,
    REBUILD_GROUP,
    SCREEN_GROUP_BINDING,
    splitRcLayoutWgsl,
    splitRcProbePassesWgsl,
    splitRcProbeStorageWgsl,
    SPLIT_RC_MAX_CHANGE_BOXES,
    SURFACE_LIGHT_COUNT,
    type SplitRcProbeStorageLayout,
    type SplitRcStorageAccess,
    type SplitRcStorageRange,
} from './wgsl/probes.ts';
import { GPU_BUFFER_USAGE, GPU_MAP_MODE, GPU_SHADER_STAGE } from './gpu-constants.ts';

/** Threads along each side of a workgroup of the pass that runs once a pixel. */
const PIXEL_WORKGROUP_SIDE = 8;

const COMPUTE = GPU_SHADER_STAGE.COMPUTE;

/**
 * The probe group's layout (`SplitRcProbes.probeGroupLayout`): the frame
 * constants and the probe storage. A kernel built by the platform's kernel
 * builder, which takes layout descriptors, lists this one among its own
 * groups, and `SplitRcProbes.probeGroup` binds to it: layouts with the same
 * entries are interchangeable in WebGPU.
 */
export const PROBE_GROUP_LAYOUT: GPUBindGroupLayoutDescriptor = {
    label: 'Split RC probes',
    entries: [
        { binding: PROBE_GROUP_BINDING.frame, visibility: COMPUTE, buffer: { type: 'uniform', minBindingSize: FRAME_BYTES } },
        { binding: PROBE_GROUP_BINDING.storage, visibility: COMPUTE, buffer: { type: 'storage' } },
    ],
};

/**
 * The screen group's layout (`SplitRcProbes.screenGroupLayout`), for
 * `SplitRcProbes.screenGroup` in the same way. 'unfilterable-float' takes
 * 32-bit and 16-bit float textures alike; the passes only load texels.
 */
export const SCREEN_GROUP_LAYOUT: GPUBindGroupLayoutDescriptor = {
    label: 'Split RC screen',
    entries: [
        { binding: SCREEN_GROUP_BINDING.worldPosition, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: SCREEN_GROUP_BINDING.worldNormal, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' } },
    ],
};

/**
 * The start of every shader that finds probes, with the probe group bound
 * at `group`: the settings and layout as constants, the math, the frame
 * constants and the probe storage, used as `access` says.
 */
export function splitRcShaderHead(settings: SplitRcSettings, layout: SplitRcLayout, group: number, access: SplitRcStorageAccess = 'atomic'): string {
    return splitRcMathWgsl(settings) + splitRcLayoutWgsl(layout) + splitRcProbeStorageWgsl(group, access);
}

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

/** How the rebuild passes are compiled. None of it changes what the tables hold. */
export interface SplitRcProbeOptions {
    /**
     * Whether a pixel leaves out the probe requests the pixel to its left
     * makes too. Off by default.
     *
     * Every pixel with a surface puts its probes' keys into the frame's hash
     * table (the paper's Algorithm 1). Near the camera probes are 6.25 cm
     * apart at the default spacing, so neighbouring pixels mostly ask for
     * the same probe, and most
     * of those inserts find their key already there. An insert of a key that
     * is in the table changes nothing, so leaving them out leaves the table
     * as it was: in each row, the first pixel of every run that asks for a
     * key still inserts it (`keysToInsert()` in `requests.ts`). It costs a
     * second read of the screen a pixel, the neighbour's surface, to save
     * those atomic inserts. On by default since it was timed (DECISIONS
     * 2026-12-01): the probes pass takes 0.27 ms on Sponza where it took
     * 0.32, and 0.50 on two-room where it took 0.62. False is the paper's
     * every pixel inserts, kept for comparing.
     */
    skipRepeatedRequests?: boolean;
    /**
     * Whether the storage holds the counts of the world cache's pass
     * (`SURFACE_LIGHT_COUNT` in `wgsl/probes.ts`), for a solver whose bounce
     * comes from another technique (`bounceSource: 'world-cache'`). Off by
     * default: the storage is then word for word what it was before them.
     */
    surfaceLightCounts?: boolean;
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

/**
 * What the world cache's pass found in a frame (bounce source
 * `'world-cache'`): of the frame's rays that hit a surface, how many the
 * source knew the light of, and how many it did not. A ray that left the
 * scene is neither.
 */
export interface SplitRcSurfaceLightStats {
    answered: number;
    missed: number;
}

export interface SplitRcProbeStats {
    /** The frame the numbers are from. */
    frame: number;
    /** Octaves the levels of detail were coarser in that frame (`adaptiveLevels`); 0 with it off. */
    levelBias: number;
    cascades: SplitRcCascadeStats[];
    /** Null unless the store was made with `surfaceLightCounts` (the bounce source `'world-cache'`). */
    surfaceLight: SplitRcSurfaceLightStats | null;
}

/** The buffers of the probe store. Both can be copied from, for statistics and debug views. */
export interface SplitRcProbeBuffers {
    /** `SplitRcFrame`: what changes every frame. */
    frame: GPUBuffer;
    /**
     * The probe storage: both frames' table keys and slots, the probe
     * records, the free lists and both frames' counters, as ranges of one
     * buffer of 32-bit words. {@link SplitRcProbes.storageLayout} says where
     * each range starts.
     */
    storage: GPUBuffer;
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
     * constants, the math, and the probe storage bound in group 0. A shader
     * that needs group 0 for something else (a platform kernel) takes
     * {@link shaderHeadAt}.
     */
    readonly shaderHead: string;
    /** Layout and bind group of group 0: the frame constants and the probe storage. */
    readonly probeGroupLayout: GPUBindGroupLayout;
    readonly probeGroup: GPUBindGroup;
    /** Layout of the group with a per-cascade pass's cascade, and one bind group per cascade. */
    readonly passGroupLayout: GPUBindGroupLayout;
    readonly passGroups: readonly GPUBindGroup[];
    /** Layout of the group with the screen textures (`splitRcScreenWgsl`). */
    readonly screenGroupLayout: GPUBindGroupLayout;
    /** Where each range of {@link SplitRcProbeBuffers.storage} starts, in words. */
    readonly storageLayout: SplitRcProbeStorageLayout;

    private frameNumber = 0;
    private cachedScreenGroup: GPUBindGroup | null = null;
    private screenViews: [GPUTextureView, GPUTextureView] | null = null;

    private constructor(
        private readonly device: GPUDevice,
        readonly settings: SplitRcSettings,
        /** Whether the pixels' requests skip their left neighbour's (`SplitRcProbeOptions.skipRepeatedRequests`). */
        readonly skipRepeatedRequests: boolean,
        readonly layout: SplitRcLayout,
        storageLayout: SplitRcProbeStorageLayout,
        readonly buffers: SplitRcProbeBuffers,
        private readonly passConstants: readonly GPUBuffer[],
        private readonly pipelines: ProbePipelines,
        groups: Pick<SplitRcProbes, 'shaderHead' | 'probeGroupLayout' | 'probeGroup' | 'passGroupLayout' | 'passGroups' | 'screenGroupLayout'>,
    ) {
        this.shaderHead = groups.shaderHead;
        this.probeGroupLayout = groups.probeGroupLayout;
        this.probeGroup = groups.probeGroup;
        this.passGroupLayout = groups.passGroupLayout;
        this.passGroups = groups.passGroups;
        this.screenGroupLayout = groups.screenGroupLayout;
        this.storageLayout = storageLayout;
    }

    /**
     * Creates the storage and compiles the passes.
     *
     * @throws RangeError for settings the storage can't represent.
     * @throws GILimitError when the settings need more than the device allows.
     */
    static async create(device: GPUDevice, partialSettings: Partial<SplitRcSettings> = {}, options: SplitRcProbeOptions = {}): Promise<SplitRcProbes> {
        const settings = resolveSplitRcSettings(partialSettings);
        const skipRepeatedRequests = options.skipRepeatedRequests ?? true;
        const layout = splitRcLayout(settings);
        const storageLayout = probeStorageLayout(layout, { surfaceLightCounts: options.surfaceLightCounts ?? false });
        checkLimits(device, layout, storageLayout);

        const contents = initialContents(layout, storageLayout);
        const storage = device.createBuffer({
            label: 'Split RC probe storage',
            size: contents.byteLength,
            usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST,
            mappedAtCreation: true,
        });
        new Uint32Array(storage.getMappedRange()).set(contents);
        storage.unmap();
        const buffers: SplitRcProbeBuffers = {
            frame: device.createBuffer({
                label: 'Split RC frame constants',
                size: FRAME_BYTES,
                usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST,
            }),
            storage,
        };

        // One small constant buffer per cascade, written once: a per-cascade pass binds its cascade's.
        const passConstants = layout.cascades.map((_, cascade) => {
            const buffer = device.createBuffer({
                label: `Split RC pass constants, cascade ${cascade}`,
                size: 16,
                usage: GPU_BUFFER_USAGE.UNIFORM,
                mappedAtCreation: true,
            });
            new Uint32Array(buffer.getMappedRange())[0] = cascade;
            buffer.unmap();
            return buffer;
        });

        const probeGroupLayout = device.createBindGroupLayout(PROBE_GROUP_LAYOUT);
        const passGroupLayout = device.createBindGroupLayout({
            label: 'Split RC pass',
            entries: [{ binding: PASS_GROUP_BINDING.pass, visibility: GPU_SHADER_STAGE.COMPUTE, buffer: { type: 'uniform' } }],
        });
        const screenGroupLayout = device.createBindGroupLayout(SCREEN_GROUP_LAYOUT);

        const probeGroup = device.createBindGroup({
            label: 'Split RC probes',
            layout: probeGroupLayout,
            entries: [
                { binding: PROBE_GROUP_BINDING.frame, resource: { buffer: buffers.frame } },
                { binding: PROBE_GROUP_BINDING.storage, resource: { buffer: buffers.storage } },
            ],
        });
        const passGroups = passConstants.map((buffer, cascade) =>
            device.createBindGroup({
                label: `Split RC pass, cascade ${cascade}`,
                layout: passGroupLayout,
                entries: [{ binding: PASS_GROUP_BINDING.pass, resource: { buffer } }],
            }),
        );

        const shaderHead = splitRcShaderHead(settings, layout, REBUILD_GROUP.probes);
        const module = device.createShaderModule({
            label: 'Split RC probe passes',
            code: shaderHead + splitRcProbePassesWgsl(layout, { skipRepeatedRequests }),
        });
        // Only the pixel pass reads the screen, so only its pipeline layout has the screen's group, the last.
        const groupLayouts: GPUBindGroupLayout[] = [];
        groupLayouts[REBUILD_GROUP.probes] = probeGroupLayout;
        groupLayouts[REBUILD_GROUP.pass] = passGroupLayout;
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
            skipRepeatedRequests,
            layout,
            storageLayout,
            buffers,
            passConstants,
            { clearTables, requestKeptProbes, requestPixelProbes, requestParentProbes, assignSlots, listFreeSlots },
            { shaderHead, probeGroupLayout, probeGroup, passGroupLayout, passGroups, screenGroupLayout },
        );
    }

    /** {@link shaderHead} with the probe group bound at `group` instead of 0: its layout is {@link PROBE_GROUP_LAYOUT} there. */
    shaderHeadAt(group: number): string {
        return splitRcShaderHead(this.settings, this.layout, group);
    }

    /**
     * {@link shaderHead} for a pass that only reads the probe storage, while no
     * other pass writes it: its words are plain, not atomics, which is faster on
     * D3D12 ({@link SplitRcStorageAccess}). The bind group and its layout are the
     * same. The functions that write the storage are left out, so a pass that
     * calls one does not compile.
     */
    get readingShaderHead(): string {
        return splitRcShaderHead(this.settings, this.layout, REBUILD_GROUP.probes, 'read');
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
     * @param changes The frame's scene changes, which the history's ageing
     * reads (`changeKeptRays` in `history.ts`). None by default. More than
     * {@link SPLIT_RC_MAX_CHANGE_BOXES} boxes are merged down to that many
     * ({@link fitChangeBoxes}).
     */
    rebuild(
        encoder: GPUCommandEncoder,
        screen: SplitRcScreen,
        camera: Vec3,
        requestMore?: (pass: GPUComputePassEncoder) => void,
        timer?: GpuTimerScope,
        changes: SplitRcChanges = NO_SPLIT_RC_CHANGES,
    ): void {
        this.frameNumber += 1;
        const frameConstants = new ArrayBuffer(FRAME_BYTES);
        new Float32Array(frameConstants, FRAME_OFFSET.camera, 3).set(camera);
        new Uint32Array(frameConstants, FRAME_OFFSET.frame, 1)[0] = this.frameNumber;
        new Float32Array(frameConstants, FRAME_OFFSET.jitter, 2).set(frameJitter(this.frameNumber));
        new Uint32Array(frameConstants, FRAME_OFFSET.normalEncoding, 1)[0] = screen.normalEncoding === 'unorm' ? NORMAL_ENCODING.unorm : NORMAL_ENCODING.snormFloat;
        writeFrameChanges(frameConstants, changes);
        this.device.queue.writeBuffer(this.buffers.frame, 0, frameConstants);

        const { cascades, tableEntries } = this.layout;
        const pass = beginPass(encoder, 'Split RC probe tables', timer, 'probes');
        const run = (pipeline: GPUComputePipeline, threads: number) => {
            pass.setPipeline(pipeline);
            pass.dispatchWorkgroups(Math.ceil(threads / PROBE_WORKGROUP_SIZE));
        };
        pass.setBindGroup(REBUILD_GROUP.probes, this.probeGroup);
        pass.setBindGroup(REBUILD_GROUP.pass, this.passGroups[0]);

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
        this.device.queue.writeBuffer(this.buffers.storage, 0, initialContents(this.layout, this.storageLayout));
        this.frameNumber = 0;
    }

    /**
     * Reads back how full each cascade was in the last frame passed to
     * {@link rebuild}, and in a store made with `surfaceLightCounts` what the
     * world cache's pass counted in it. Call it after that frame's encoder is
     * submitted: the copy made here is queued at once, and would run before
     * a rebuild that is still waiting in an encoder. Takes a frame or two to
     * arrive.
     */
    async readStats(): Promise<SplitRcProbeStats> {
        const frame = this.frameNumber;
        const { counters, levelBias, surfaceLightCounts } = this.storageLayout;
        // The level bias and the surface light's counts come straight after the counters, so one copy reads all three.
        const copiedWords = counters.words + levelBias.words + (surfaceLightCounts?.words ?? 0);
        const readback = this.device.createBuffer({
            label: 'Split RC counters readback',
            size: copiedWords * 4,
            usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
        });
        try {
            const encoder = this.device.createCommandEncoder({ label: 'Split RC counters readback' });
            encoder.copyBufferToBuffer(this.buffers.storage, counters.start * 4, readback, 0, copiedWords * 4);
            this.device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPU_MAP_MODE.READ);
            const words = new Uint32Array(readback.getMappedRange());
            const cascadeCount = this.layout.cascades.length;
            // The counters of a frame are at the half its number's lowest bit names, like its tables.
            const base = (frame & 1) * (counters.words / 2);
            const counter = (kind: number, cascade: number) => words[base + kind * cascadeCount + cascade];
            const countsBase = counters.words + levelBias.words;
            return {
                frame,
                levelBias: new Float32Array(words.buffer, words.byteOffset + counters.words * 4, 1)[0],
                cascades: this.layout.cascades.map(({ capacity }, cascade) => ({
                    probes: counter(COUNTER.probes, cascade),
                    capacity,
                    born: counter(COUNTER.requested, cascade) - counter(COUNTER.unassigned, cascade),
                    unassigned: counter(COUNTER.unassigned, cascade),
                    refusedRequests: counter(COUNTER.refused, cascade),
                })),
                surfaceLight: surfaceLightCounts
                    ? { answered: words[countsBase + SURFACE_LIGHT_COUNT.answered], missed: words[countsBase + SURFACE_LIGHT_COUNT.missed] }
                    : null,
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

/**
 * What the probe storage holds before the first frame: empty tables, no
 * probe, and every slot free.
 */
function initialContents(layout: SplitRcLayout, storage: SplitRcProbeStorageLayout): Uint32Array<ArrayBuffer> {
    const words = new Uint32Array(storage.words);
    const range = ({ start, words: length }: SplitRcStorageRange) => words.subarray(start, start + length);
    range(storage.tableKeys).fill(EMPTY_KEY);
    range(storage.tableSlots).fill(NO_SLOT);
    // The records stay zero: no probe is alive, since frames count from 1.
    const freeList = range(storage.freeList);
    const counters = range(storage.counters);
    const perFrame = storage.counters.words / 2;
    for (const [cascade, { capacity, slotOffset }] of layout.cascades.entries()) {
        for (let slot = 0; slot < capacity; slot++) freeList[slotOffset + slot] = slot;
        // Both halves say every slot is free, so whichever half "last frame" names first is right.
        const free = COUNTER.free * layout.cascades.length + cascade;
        counters[free] = capacity;
        counters[perFrame + free] = capacity;
    }
    return words;
}

/**
 * Writes a frame's scene changes into its constants (`SplitRcFrame`): the
 * count of boxes, the flag for a change with no bounds, and the boxes. A
 * frame without changes writes a count and a flag of 0, which the history's
 * ageing reads as "nothing to do".
 */
function writeFrameChanges(frameConstants: ArrayBuffer, changes: SplitRcChanges): void {
    const boxes = fitChangeBoxes(changes.boxes, SPLIT_RC_MAX_CHANGE_BOXES);
    new Uint32Array(frameConstants, FRAME_OFFSET.changeCount, 1)[0] = boxes.length;
    new Float32Array(frameConstants, FRAME_OFFSET.motionKeptRays, 1)[0] = changes.motionKeptRays ?? -1;
    new Uint32Array(frameConstants, FRAME_OFFSET.changeEverywhere, 1)[0] = changes.everywhere ? 1 : 0;
    boxes.forEach((box, index) => {
        const boxStart = FRAME_OFFSET.changeBoxes + index * CHANGE_BOX_BYTES;
        new Float32Array(frameConstants, boxStart + CHANGE_BOX_OFFSET.min, 3).set(box.min);
        new Float32Array(frameConstants, boxStart + CHANGE_BOX_OFFSET.max, 3).set(box.max);
    });
}

/** Half the diagonal of a box: the radius of the sphere around it, which is what the history tests a direction against. */
function halfDiagonal(box: Aabb): number {
    return Math.hypot(box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]) / 2;
}

function unionOf(a: Aabb, b: Aabb): Aabb {
    return {
        min: [Math.min(a.min[0], b.min[0]), Math.min(a.min[1], b.min[1]), Math.min(a.min[2], b.min[2])],
        max: [Math.max(a.max[0], b.max[0]), Math.max(a.max[1], b.max[1]), Math.max(a.max[2], b.max[2])],
    };
}

/**
 * Boxes merged down to at most `most`: while there are too many, the two
 * whose union's bounding sphere grows least past the larger of their own
 * are replaced by their union. No box is dropped: a merged box covers both,
 * so the history forgets a little more than it had to, never less. The
 * growth is measured on the sphere because the history tests a direction
 * against the sphere around a box (`spanCrossesBox()` in `history.ts`).
 * Fewer boxes than `most` come back as they are.
 */
export function fitChangeBoxes(boxes: readonly Aabb[], most: number): Aabb[] {
    const fitted = [...boxes];
    while (fitted.length > most) {
        let best: [number, number] = [0, 1];
        let bestGrowth = Infinity;
        for (let i = 0; i < fitted.length; i++) {
            for (let j = i + 1; j < fitted.length; j++) {
                const growth = halfDiagonal(unionOf(fitted[i], fitted[j])) - Math.max(halfDiagonal(fitted[i]), halfDiagonal(fitted[j]));
                if (growth < bestGrowth) {
                    bestGrowth = growth;
                    best = [i, j];
                }
            }
        }
        const [keep, drop] = best;
        fitted[keep] = unionOf(fitted[keep], fitted[drop]);
        fitted.splice(drop, 1);
    }
    return fitted;
}

/** Throws when the storage or a pass's dispatch needs more than the device allows. */
function checkLimits(device: GPUDevice, layout: SplitRcLayout, storage: SplitRcProbeStorageLayout): void {
    const { limits } = device;
    // The storage is the store's one storage buffer, bound whole.
    const storageBytes = storage.words * 4;
    if (storageBytes > limits.maxStorageBufferBindingSize) {
        throw new GILimitError('maxStorageBufferBindingSize', storageBytes, limits.maxStorageBufferBindingSize);
    }
    if (storageBytes > limits.maxBufferSize) {
        throw new GILimitError('maxBufferSize', storageBytes, limits.maxBufferSize);
    }
    // The longest dispatch clears one frame's tables, a thread an entry.
    const workgroups = Math.ceil(layout.tableEntries / PROBE_WORKGROUP_SIZE);
    if (workgroups > limits.maxComputeWorkgroupsPerDimension) {
        throw new GILimitError('maxComputeWorkgroupsPerDimension', workgroups, limits.maxComputeWorkgroupsPerDimension);
    }
}
