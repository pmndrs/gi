/**
 * A SHaRC-style spatial hash cache behind the radiance cache's world-cache
 * slot (`worldCache: 'sharc'`; phase 6 experiment P6.1, register E1-E7).
 * Capsaicin's hash grid (`HashGridCache`) stays the default.
 *
 * Ported from the pmndrs/pathtracer project's hash-grid radiance cache
 * (`bench/nrc/hash-grid.ts` at dd771c8, MIT; design in its
 * `docs/design/nrc-hash-cache.md`), itself written from the published
 * descriptions of SHaRC and of Binder et al. 2019 (no NVIDIA SDK code; see
 * `sharc-wgsl.ts` and THIRD_PARTY.md).
 *
 * Its per-frame work (`encodeFrame`): the update path from the probe rays'
 * hits, one pass per ray type as GI-1.2's world cache splits its population
 * (`SharcBegin` per probe ray, `SharcBounce1` per path, `SharcBounce2` per
 * second-bounce entry, `SharcLight` per light entry, `SharcCombine` per path;
 * `sharc-wgsl.ts`, `PATH_WGSL`), then `SharcResolve` per slot (running means,
 * ages, evictions) and `SharcLookup` per probe ray (the cell's radiance, or
 * the ray's own estimate when it is shorter than its cell, into its radiance
 * slot). Each list is appended through a counter and each pass sized on the
 * GPU from it, through the platform's indirect-dispatch arguments.
 */

import type { GpuIndirectArgs, GpuWord } from '@pmndrs/gi-core/platform/contract/compute';
import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import type { ComputeKernel } from '@pmndrs/gi-core/platform/contract/wgsl';
import { verticalFieldOfView } from '../hash-grid-cpu.ts';
import type { WorldCache, WorldCacheChanges, WorldCacheContext, WorldCacheFrame, WorldCacheLookup, WorldCacheProbeRays } from '../world-cache.ts';
import { sharcDebugCellsWgsl } from '../debug-cells-wgsl.ts';
import { createLateCountReadback, type LateCount, type LateCountReadback } from '../late-count-readback.ts';
import { sharcCellSizePerMetre } from './sharc-cpu.ts';
import { resolveSharcSettings, type SharcSettings } from './sharc-settings.ts';
import {
    SHARC_CACHE_BINDING,
    SHARC_CACHE_GROUP,
    SHARC_CACHE_GROUP_ENTRIES,
    SHARC_COUNTER,
    SHARC_COUNTER_WORDS,
    SHARC_ENTRY_POINT,
    SHARC_LIGHT_GROUPS,
    SHARC_LIGHTS_PER_PATH,
    SHARC_LOOKUP_GROUP_ENTRIES,
    SHARC_MAX_CHANGE_BOXES,
    SHARC_PARAMS_BYTES,
    SHARC_PARAMS_WORD,
    SHARC_PATH_WORDS,
    SHARC_RAY_BINDING,
    SHARC_RAY_GROUP,
    SHARC_RAY_GROUP_ENTRIES,
    SHARC_RAY_SAMPLE_WORDS,
    SHARC_RESOLVE_WORKGROUP_SIZE,
    SHARC_SKY_LIGHT_BIT,
    SHARC_SLOT_WORDS,
    SHARC_WORKGROUP_SIZE,
    sharcBeginWgsl,
    sharcBounce1Wgsl,
    sharcBounce2Wgsl,
    sharcCombineWgsl,
    sharcLightWgsl,
    sharcLookupFunctionWgsl,
    sharcLookupWgsl,
    sharcResolveWgsl,
    type SharcCompileOptions,
} from './sharc-wgsl.ts';

/** `GPUBufferUsage` bits (the global doesn't exist in Node, where the tests import this file). */
const BUFFER_USAGE = { copySrc: 0x4, copyDst: 0x8, uniform: 0x40, storage: 0x80 } as const;
const WORD_BYTES = 4;
/** Timed as `radiance-cache/<pass>`, beside the hash grid's sections. */
const TIMER_PREFIX = 'radiance-cache';

/** What the cache reads from its owner's settings, live: the technique passes its own settings object. */
export interface SharcCacheOptions {
    /** Overrides of the defaults (`DEFAULT_SHARC_SETTINGS`). */
    readonly sharc?: Partial<SharcSettings>;
    /** `RadianceCacheSettings.useDirectLighting`: emissive hits add their emission to the probe ray. */
    readonly useDirectLighting: boolean;
    /**
     * RC3.4's `environmentLightEnable`: the sky is one of the lights a hit
     * draws from (`GI_DIRECT_SKY_LIGHT_BIT` in the light mask). Then a bounce
     * ray that misses brings nothing, otherwise the sky's radiance, so the sky
     * is counted once either way (register E4). The technique's settings
     * carry it (default true); absent, no sky light, and the misses bring it.
     */
    readonly environmentLightEnable?: boolean;
}

/** The light mask for a hit's light sample: the four groups, and the sky when it is a light (then the misses bring none). */
export function sharcLightMask(options: Pick<SharcCacheOptions, 'environmentLightEnable'>): number {
    return SHARC_LIGHT_GROUPS | (options.environmentLightEnable ? SHARC_SKY_LIGHT_BIT : 0);
}

/**
 * The share of probe rays the path lists hold beyond `updateFraction`: rays in
 * probes not updating this frame that still need their own estimate (shorter
 * than their cell, or no cell with samples; register E7b). Measured on Sponza
 * and Bistro exterior (PROGRESS, P6.1); a ray past the lists is refused and
 * counted (`refusedPaths`).
 */
export const SHARC_EXTRA_PATH_SHARE = 0.2;

/** Path records the lists hold for `rayCapacity` probe rays at `updateFraction`: its share with a quarter's margin, plus the extra share. */
export function sharcPathCapacity(rayCapacity: number, updateFraction: number, motionRetraceStride = 0): number {
    const share = Math.min(1, updateFraction * 1.25 + SHARC_EXTRA_PATH_SHARE);
    // Reserve the entire extra quota in addition to the normal list, capped at one record per ray.
    const ordinary = Math.ceil((rayCapacity * share) / 64);
    const priority = motionRetraceStride ? Math.ceil(rayCapacity / (64 * motionRetraceStride)) : 0;
    return Math.max(64, Math.min(Math.ceil(rayCapacity / 64), ordinary + priority) * 64);
}

/** Bytes of the per-ray buffer: each ray's sample, then the path records, the second-bounce list and the light list. */
export function sharcRayWordsBytes(rayCapacity: number, pathCapacity: number): number {
    return (Math.max(rayCapacity, 1) * SHARC_RAY_SAMPLE_WORDS + pathCapacity * (SHARC_PATH_WORDS + 1 + SHARC_LIGHTS_PER_PATH)) * WORD_BYTES;
}

/** The cache's buffers, for tests and debug readbacks. */
export interface SharcCacheBuffers {
    /** `SharcParams`, written every frame. */
    readonly params: GPUBuffer;
    /**
     * The counters (`SHARC_COUNTER`, `SHARC_COUNTER_WORDS` words), then
     * `SHARC_SLOT_WORDS` words per slot, then per slot the cell's checksum
     * (0 = empty; register D6).
     */
    readonly accum: GPUBuffer;
    /** Per slot: the resolved radiance and its sample weight (vec4f). */
    readonly resolved: GPUBuffer;
}

/** The update path's passes, in their order. */
const UPDATE_PASSES = ['begin', 'bounce1', 'bounce2', 'light', 'combine'] as const;
type UpdatePass = (typeof UPDATE_PASSES)[number];

/** Each update pass's items: the probe rays, the paths, the second-bounce entries, the light entries. */
const UPDATE_PASS_COUNT: Readonly<Record<UpdatePass, number>> = {
    begin: SHARC_COUNTER.rayCount,
    bounce1: SHARC_COUNTER.paths,
    bounce2: SHARC_COUNTER.secondBounces,
    light: SHARC_COUNTER.lightEntries,
    combine: SHARC_COUNTER.paths,
};

const UPDATE_PASS_CODE: Readonly<Record<UpdatePass, (options: SharcCompileOptions) => string>> = {
    begin: sharcBeginWgsl,
    bounce1: sharcBounce1Wgsl,
    bounce2: sharcBounce2Wgsl,
    light: sharcLightWgsl,
    combine: sharcCombineWgsl,
};

interface UpdatePassKernel {
    readonly kernel: ComputeKernel;
    readonly cacheGroup: GPUBindGroup;
    readonly args: GpuIndirectArgs;
}

interface Prepared {
    readonly device: GPUDevice;
    readonly settings: SharcSettings;
    readonly compile: SharcCompileOptions;
    readonly entries: number;
    readonly buffers: SharcCacheBuffers;
    readonly update: Readonly<Record<UpdatePass, UpdatePassKernel>>;
    readonly resolve: ComputeKernel;
    readonly lookup: ComputeKernel;
    readonly resolveCacheGroup: GPUBindGroup;
    readonly lookupCacheGroup: GPUBindGroup;
    /** The lookup's arguments, on the probe-ray count. */
    readonly rayArgs: GpuIndirectArgs;
    readonly timer: WorldCacheContext['timer'];
    /** EX.2: `SHARC_COUNTER.liveSlots`, read back a few frames late. */
    readonly liveSlotsReadback: LateCountReadback<GPUBuffer>;
    readonly memoryBytes: number;
}

/** The per-ray buffer, made for a screen (`prepareScreen`). */
interface RayStorage {
    readonly rayCapacity: number;
    readonly pathCapacity: number;
    readonly rayWords: GPUBuffer;
}

interface RayData {
    readonly rays: WorldCacheProbeRays;
    /** `SHARC_WORDS_PER_RAY` words per probe ray: the rays' samples, then the path records and the lists. */
    readonly rayWords: GPUBuffer;
    readonly updateGroups: Readonly<Record<UpdatePass, GPUBindGroup>>;
    readonly lookupGroup: GPUBindGroup;
}

export class SharcCache implements WorldCache {
    readonly id = 'sharc';
    /** Read live: `sharc` every frame (its table size, fallback levels and pyramid at `prepare`). */
    readonly options: SharcCacheOptions;

    private prepared: Prepared | null = null;
    private rayStorage: RayStorage | null = null;
    private rayData: RayData | null = null;
    private readonly paramWords = new ArrayBuffer(SHARC_PARAMS_BYTES);

    constructor(options: SharcCacheOptions = { useDirectLighting: true }) {
        this.options = options;
    }

    /** The settings `prepare` built the cache with (live fields may have changed since). */
    get settings(): SharcSettings {
        return this.require().settings;
    }

    /** Slots in the table. */
    get entries(): number {
        return this.require().entries;
    }

    get buffers(): SharcCacheBuffers {
        return this.require().buffers;
    }

    /** Where the slots' keys are, for tests and debug readbacks: `entries` words from `offset` of the accumulators (register D6). */
    get keys(): { readonly buffer: GPUBuffer; readonly offset: number } {
        const prepared = this.require();
        return { buffer: prepared.buffers.accum, offset: (SHARC_COUNTER_WORDS + SHARC_SLOT_WORDS * prepared.entries) * WORD_BYTES };
    }

    /** The latest screen's per-ray words (each ray's sample first, `SHARC_RAY_SAMPLE_WORDS` a ray), or null before the first `encodeFrame`. */
    get rayWords(): GPUBuffer | null {
        return this.rayData?.rayWords ?? null;
    }

    /** Path records the per-ray buffer holds (`sharcPathCapacity`), or 0 before a screen. */
    get pathCapacity(): number {
        return this.rayStorage?.pathCapacity ?? 0;
    }

    /** One of the counter words (`SHARC_COUNTER`), cleared at the start of each frame (but the ray count). */
    counter(name: keyof typeof SHARC_COUNTER): GpuWord {
        return { buffer: this.require().buffers.accum, offset: SHARC_COUNTER[name] * WORD_BYTES };
    }

    get memoryBytes(): number {
        return (this.prepared?.memoryBytes ?? 0) + (this.rayStorage?.rayWords.size ?? 0);
    }

    get stats(): Readonly<Record<string, number>> {
        const prepared = this.prepared;
        if (!prepared) return {};
        return {
            slots: prepared.entries,
            'per-ray words (bytes)': this.rayStorage?.rayWords.size ?? 0,
            'path records': this.rayStorage?.pathCapacity ?? 0,
            'GPU memory (bytes)': this.memoryBytes,
            // EX.2: read back a few frames late, so absent until the first count lands.
            ...(this.cellsInUse ? { 'cells in use': this.cellsInUse.value } : {}),
        };
    }

    /**
     * EX.2 (pmndrs/gi#107): the slots holding a cell at the end of a recent
     * frame (after `SharcResolve`'s evictions), read back a few frames late;
     * null before the first lands.
     */
    get cellsInUse(): LateCount | null {
        return this.prepared?.liveSlotsReadback.latest ?? null;
    }

    /**
     * No surface light lookup (pmndrs/gi#151): a SHaRC cell holds one
     * resolved value, the light its update paths carried back (the vertex's
     * light sample plus what its bounces brought), with no indirect half kept
     * apart. A consumer that lights its hits directly itself would count the
     * direct light twice reading it, and nothing here can take it out, so
     * SHaRC offers none rather than a lookup that answers wrongly.
     */
    readonly surfaceLight = null;

    readonly lookup: WorldCacheLookup = {
        code: (group: number) => sharcLookupFunctionWgsl(group, this.require().compile),
        entries: SHARC_LOOKUP_GROUP_ENTRIES,
        createBindGroup: (layout: GPUBindGroupLayout) => this.createReadOnlyGroup(layout, 'radiance-cache/sharc lookup'),
    };

    /** The cells debug view's read (EX.1, debug-cells-wgsl.ts): the point's own cell, read only. */
    readonly debugCells: WorldCacheLookup = {
        code: (group: number) => sharcDebugCellsWgsl(group, this.require().compile),
        entries: SHARC_LOOKUP_GROUP_ENTRIES,
        createBindGroup: (layout: GPUBindGroupLayout) => this.createReadOnlyGroup(layout, 'radiance-cache/sharc debug cells'),
    };

    /** The cache's buffers for a layout made from `SHARC_LOOKUP_GROUP_ENTRIES` (outside readers). */
    private createReadOnlyGroup(layout: GPUBindGroupLayout, label: string): GPUBindGroup {
        const { device, buffers } = this.require();
        return device.createBindGroup({
            label,
            layout,
            entries: [
                { binding: SHARC_CACHE_BINDING.params, resource: { buffer: buffers.params } },
                { binding: SHARC_CACHE_BINDING.accum, resource: { buffer: buffers.accum } },
                { binding: SHARC_CACHE_BINDING.resolved, resource: { buffer: buffers.resolved } },
            ],
        });
    }

    async prepare(context: WorldCacheContext): Promise<void> {
        const { device, kernels, compute, shade } = context;
        const settings = resolveSharcSettings(this.options.sharc);
        const entries = 2 ** settings.log2Entries;
        // The keys follow the slots' accumulators in one buffer (register D6, pmndrs/gi#49).
        const bytes = {
            accum: (SHARC_COUNTER_WORDS + SHARC_SLOT_WORDS * entries + entries) * WORD_BYTES,
            resolved: entries * 16,
        };
        // Name the limit before anything is made (register D14's rule).
        const largest = Math.max(bytes.accum, bytes.resolved);
        if (largest > device.limits.maxStorageBufferBindingSize) throw new GILimitError('maxStorageBufferBindingSize', largest, device.limits.maxStorageBufferBindingSize);
        if (largest > device.limits.maxBufferSize) throw new GILimitError('maxBufferSize', largest, device.limits.maxBufferSize);
        const compile: SharcCompileOptions = {
            fallbackLevels: settings.fallbackLevels,
            pyramid: settings.pyramid,
            motionRetraceStride: settings.motionRetraceStride,
            freshLookup: settings.freshLookup,
            shortLevels: settings.shortLevels,
            lookupGuard: settings.lookupGuard,
        };
        this.dispose();

        const storageUsage = BUFFER_USAGE.storage | BUFFER_USAGE.copySrc | BUFFER_USAGE.copyDst;
        device.pushErrorScope('out-of-memory');
        // Made zeroed (WebGPU clears new buffers): every key 0, the empty table.
        const buffers: SharcCacheBuffers = {
            params: device.createBuffer({ label: 'radiance-cache/sharc params', size: SHARC_PARAMS_BYTES, usage: BUFFER_USAGE.uniform | BUFFER_USAGE.copyDst }),
            accum: device.createBuffer({ label: 'radiance-cache/sharc accumulators and keys', size: bytes.accum, usage: storageUsage }),
            resolved: device.createBuffer({ label: 'radiance-cache/sharc resolved', size: bytes.resolved, usage: storageUsage }),
        };
        const outOfMemory = await device.popErrorScope();
        if (outOfMemory) {
            for (const buffer of Object.values(buffers)) buffer.destroy();
            throw new Error(`@pmndrs/gi: the GPU ran out of memory making the SHaRC cache's ${bytes.accum + bytes.resolved} bytes: ${outOfMemory.message}`);
        }

        const cacheGroup = { label: 'radiance-cache/sharc group', entries: SHARC_CACHE_GROUP_ENTRIES };
        const rayGroup = { label: 'radiance-cache/sharc rays', entries: SHARC_RAY_GROUP_ENTRIES };
        const argsFor = (label: string, counter: number): Promise<GpuIndirectArgs> =>
            compute.createIndirectArgs({ label: `radiance-cache/sharc ${label} args`, count: { buffer: buffers.accum, offset: counter * WORD_BYTES }, itemsPerWorkgroup: SHARC_WORKGROUP_SIZE });
        // Every update pass lights or traces through the platform's hit shading (group 0).
        const updateKernel = (pass: UpdatePass): Promise<ComputeKernel> =>
            kernels.computeKernel({ label: `radiance-cache/${SHARC_ENTRY_POINT[pass]}`, modules: [shade.module], code: UPDATE_PASS_CODE[pass](compile), entryPoint: SHARC_ENTRY_POINT[pass], ownGroups: [cacheGroup, rayGroup] });
        const [updateKernels, updateArgs, resolve, lookup, rayArgs] = await Promise.all([
            Promise.all(UPDATE_PASSES.map(updateKernel)),
            Promise.all(UPDATE_PASSES.map((pass) => argsFor(pass, UPDATE_PASS_COUNT[pass]))),
            kernels.computeKernel({ label: 'radiance-cache/SharcResolve', modules: [], code: sharcResolveWgsl(compile), entryPoint: SHARC_ENTRY_POINT.resolve, ownGroups: [cacheGroup] }),
            kernels.computeKernel({ label: 'radiance-cache/SharcLookup', modules: [], code: sharcLookupWgsl(compile), entryPoint: SHARC_ENTRY_POINT.lookup, ownGroups: [cacheGroup, rayGroup] }),
            argsFor('lookup', SHARC_COUNTER.rayCount),
        ]);
        const cacheEntries: GPUBindGroupEntry[] = [
            { binding: SHARC_CACHE_BINDING.params, resource: { buffer: buffers.params } },
            { binding: SHARC_CACHE_BINDING.accum, resource: { buffer: buffers.accum } },
            { binding: SHARC_CACHE_BINDING.resolved, resource: { buffer: buffers.resolved } },
        ];
        const group = (kernel: ComputeKernel): GPUBindGroup => device.createBindGroup({ label: `${kernel.pipeline.label} cache`, layout: kernel.ownLayouts[0], entries: cacheEntries });
        const update = Object.fromEntries(
            UPDATE_PASSES.map((pass, index) => [pass, { kernel: updateKernels[index], cacheGroup: group(updateKernels[index]), args: updateArgs[index] }]),
        ) as Record<UpdatePass, UpdatePassKernel>;
        const argsBytes = [rayArgs, ...updateArgs].reduce((sum, args) => sum + args.memoryBytes, 0);
        const liveSlotsReadback = createLateCountReadback(device, 'radiance-cache/sharc live slots readback');
        this.prepared = {
            device,
            settings,
            compile,
            entries,
            buffers,
            update,
            resolve,
            lookup,
            resolveCacheGroup: group(resolve),
            lookupCacheGroup: group(lookup),
            rayArgs,
            timer: context.timer,
            liveSlotsReadback,
            memoryBytes: SHARC_PARAMS_BYTES + bytes.accum + bytes.resolved + argsBytes + liveSlotsReadback.memoryBytes,
        };
    }

    /**
     * Makes the per-ray buffer for a screen of up to `maxRayCount` probe rays:
     * each ray's sample, and path records for `sharcPathCapacity` of them.
     * Throws `GILimitError` naming the limit when the device can't hold it;
     * the technique calls this where it makes its screen resources, so a
     * resize never throws inside `encodeFrame`.
     */
    prepareScreen(maxRayCount: number): void {
        const prepared = this.require();
        const pathCapacity = sharcPathCapacity(maxRayCount, resolveSharcSettings(this.options.sharc).updateFraction, prepared.compile.motionRetraceStride);
        const current = this.rayStorage;
        if (current && current.rayCapacity === maxRayCount && current.pathCapacity === pathCapacity) return;
        const bytes = sharcRayWordsBytes(maxRayCount, pathCapacity);
        const { limits } = prepared.device;
        if (bytes > limits.maxStorageBufferBindingSize) throw new GILimitError('maxStorageBufferBindingSize', bytes, limits.maxStorageBufferBindingSize);
        if (bytes > limits.maxBufferSize) throw new GILimitError('maxBufferSize', bytes, limits.maxBufferSize);
        this.releaseRayData();
        const rayWords = prepared.device.createBuffer({ label: 'radiance-cache/sharc per-ray words', size: bytes, usage: BUFFER_USAGE.storage | BUFFER_USAGE.copySrc });
        this.rayStorage = { rayCapacity: maxRayCount, pathCapacity, rayWords };
    }

    /** Empties the table: keys, accumulators, counters and resolved values back to zero, as `prepare` leaves them. */
    reset(encoder: GPUCommandEncoder): void {
        const { buffers } = this.require();
        encoder.clearBuffer(buffers.accum);
        encoder.clearBuffer(buffers.resolved);
    }

    encodeFrame(encoder: GPUCommandEncoder, frame: WorldCacheFrame, rays: WorldCacheProbeRays): void {
        const prepared = this.require();
        // EX.2: last frame was submitted by now, so its count's copy can be mapped. Maps
        // nothing when no copy was taken (countCellsInUse off: no readback, as SPEC asks).
        prepared.liveSlotsReadback.poll();
        const rayData = this.rayDataFor(prepared, rays);
        const storage = this.rayStorage as RayStorage;
        this.writeParams(prepared, frame, storage);
        const { buffers } = prepared;

        // This frame's counters from zero; the ray count where the indirect arguments read it.
        encoder.clearBuffer(buffers.accum, WORD_BYTES, (SHARC_COUNTER_WORDS - 1) * WORD_BYTES);
        encoder.copyBufferToBuffer(rays.count.buffer, rays.count.offset, buffers.accum, SHARC_COUNTER.rayCount * WORD_BYTES, WORD_BYTES);

        // The update path, one pass per ray type, each sized from the count the passes before it wrote.
        for (const name of UPDATE_PASSES) {
            const { kernel, cacheGroup, args } = prepared.update[name];
            const pass = this.beginPass(encoder, prepared, SHARC_ENTRY_POINT[name]);
            args.encode(pass);
            kernel.bind(pass);
            pass.setBindGroup(SHARC_CACHE_GROUP, cacheGroup);
            pass.setBindGroup(SHARC_RAY_GROUP, rayData.updateGroups[name]);
            pass.dispatchWorkgroupsIndirect(args.buffer, 0);
            pass.end();
        }

        const resolve = this.beginPass(encoder, prepared, 'SharcResolve');
        prepared.resolve.bind(resolve);
        resolve.setBindGroup(SHARC_CACHE_GROUP, prepared.resolveCacheGroup);
        const groups = prepared.entries / SHARC_RESOLVE_WORKGROUP_SIZE;
        const maxPerDimension = prepared.device.limits.maxComputeWorkgroupsPerDimension;
        // Split in rows past the per-dimension limit (2^24 slots and more); the kernel counts in rows.
        const width = Math.min(groups, maxPerDimension);
        resolve.dispatchWorkgroups(width, Math.ceil(groups / width));
        resolve.end();

        const lookup = this.beginPass(encoder, prepared, 'SharcLookup');
        prepared.rayArgs.encode(lookup);
        prepared.lookup.bind(lookup);
        lookup.setBindGroup(SHARC_CACHE_GROUP, prepared.lookupCacheGroup);
        lookup.setBindGroup(SHARC_RAY_GROUP, rayData.lookupGroup);
        lookup.dispatchWorkgroupsIndirect(prepared.rayArgs.buffer, 0);
        lookup.end();

        // EX.2: the resolve counted the slots it left holding a cell; copied for a late readback
        // when the frame asks for it and a buffer of the pool is free.
        const liveSlots = frame.countCellsInUse ? prepared.liveSlotsReadback.claim(frame.frame) : null;
        if (liveSlots) encoder.copyBufferToBuffer(buffers.accum, SHARC_COUNTER.liveSlots * WORD_BYTES, liveSlots, 0, WORD_BYTES);
    }

    dispose(): void {
        this.releaseRayData();
        const prepared = this.prepared;
        if (!prepared) return;
        for (const buffer of Object.values(prepared.buffers)) buffer.destroy();
        prepared.liveSlotsReadback.dispose();
        prepared.rayArgs.dispose();
        for (const pass of Object.values(prepared.update)) pass.args.dispose();
        this.prepared = null;
    }

    private beginPass(encoder: GPUCommandEncoder, prepared: Prepared, section: string): GPUComputePassEncoder {
        const name = `${TIMER_PREFIX}/${section}`;
        return encoder.beginComputePass({ label: name, timestampWrites: prepared.timer.computePass(name) });
    }

    /** The per-ray buffer and the ray groups for these probe rays, made again when the screen's buffers change. */
    private rayDataFor(prepared: Prepared, rays: WorldCacheProbeRays): RayData {
        // A screen the technique didn't prepare (or a bigger updateFraction since): make the storage now.
        // The technique's prepareScreen makes it where it makes its screen resources instead.
        const wantedPaths = sharcPathCapacity(rays.capacity, resolveSharcSettings(this.options.sharc).updateFraction, prepared.compile.motionRetraceStride);
        const storage = this.rayStorage;
        if (!storage || storage.rayCapacity !== rays.capacity) {
            this.prepareScreen(rays.capacity);
        } else if (storage.pathCapacity < wantedPaths) {
            // updateFraction went up since: grow the lists if the device holds them, else keep the old
            // ones (rays past them are refused and counted); never throw inside a frame for it.
            try {
                this.prepareScreen(rays.capacity);
            } catch (error) {
                if (!(error instanceof GILimitError)) throw error;
            }
        }
        const current = this.rayData;
        if (current && sameRays(current.rays, rays)) return current;
        this.rayData = null;
        const { device } = prepared;
        const rayWords = (this.rayStorage as RayStorage).rayWords;
        const entries: GPUBindGroupEntry[] = [
            { binding: SHARC_RAY_BINDING.probeRays, resource: { buffer: rays.buffer } },
            { binding: SHARC_RAY_BINDING.radiance, resource: rays.radiance },
            { binding: SHARC_RAY_BINDING.rayWords, resource: { buffer: rayWords } },
        ];
        const group = (kernel: ComputeKernel): GPUBindGroup => device.createBindGroup({ label: `${kernel.pipeline.label} rays`, layout: kernel.ownLayouts[1], entries });
        const updateGroups = Object.fromEntries(UPDATE_PASSES.map((pass) => [pass, group(prepared.update[pass].kernel)])) as Record<UpdatePass, GPUBindGroup>;
        const rayData: RayData = { rays, rayWords, updateGroups, lookupGroup: group(prepared.lookup) };
        this.rayData = rayData;
        return rayData;
    }

    private releaseRayData(): void {
        this.rayStorage?.rayWords.destroy();
        this.rayStorage = null;
        this.rayData = null;
    }

    /** `SharcParams` for this frame, from the settings as they are now (the compiled ones aside). */
    private writeParams(prepared: Prepared, frame: WorldCacheFrame, storage: RayStorage): void {
        const live = { ...resolveSharcSettings(this.options.sharc), log2Entries: prepared.settings.log2Entries };
        const floats = new Float32Array(this.paramWords);
        const words = new Uint32Array(this.paramWords);
        const word = SHARC_PARAMS_WORD;
        floats.set(frame.camera.position, word.camera);
        floats[word.cellSizePerMetre] = sharcCellSizePerMetre(verticalFieldOfView(frame.camera.projection), frame.height, live.cellPixels);
        floats[word.minCell] = live.minCell;
        floats[word.decay] = 1 - 1 / Math.max(1, live.historyFrames);
        floats[word.minSamples] = live.minSamples;
        words[word.frame] = frame.frame >>> 0;
        words[word.mask] = prepared.entries - 1;
        words[word.staleFrames] = live.staleFrames;
        words[word.normalBins] = live.normalBins ? 1 : 0;
        words[word.bounceRays] = live.bounceRays;
        words[word.cacheTail] = !live.cacheTail ? 0 : live.tailBypass === 'all' ? 3 : live.tailBypass === 'local' ? 2 : 1;
        words[word.useDirectLighting] = this.options.useDirectLighting ? 1 : 0;
        words[word.lightMask] = sharcLightMask(this.options);
        floats[word.updateFraction] = live.updateFraction;
        // The per-ray words: the rays' samples, then the path records, the second-bounce list and the light list.
        words[word.pathBase] = Math.max(storage.rayCapacity, 1) * SHARC_RAY_SAMPLE_WORDS;
        words[word.bounceListBase] = words[word.pathBase] + storage.pathCapacity * SHARC_PATH_WORDS;
        words[word.lightListBase] = words[word.bounceListBase] + storage.pathCapacity;
        words[word.pathCapacity] = storage.pathCapacity;
        writeChanges(floats, words, frame.changes, live.changeReset, live.changeKeepSamples);
        prepared.device.queue.writeBuffer(prepared.buffers.params, 0, this.paramWords);
    }

    private require(): Prepared {
        if (!this.prepared) throw new Error('@pmndrs/gi: the SHaRC world cache is used before prepare()');
        return this.prepared;
    }
}

/** The same probe-ray buffers as before (a new screen size or new buffers need a new per-ray buffer and groups). */
function sameRays(a: WorldCacheProbeRays, b: WorldCacheProbeRays): boolean {
    return (
        a.buffer === b.buffer &&
        a.capacity === b.capacity &&
        a.radiance.buffer === b.radiance.buffer &&
        (a.radiance.offset ?? 0) === (b.radiance.offset ?? 0) &&
        a.radiance.size === b.radiance.size
    );
}

/** The change words of `SharcParams` (register E7a): more boxes than it holds count as everything. */
export function writeChanges(floats: Float32Array, words: Uint32Array, changes: WorldCacheChanges | undefined, reset: boolean, keepSamples: number): void {
    const word = SHARC_PARAMS_WORD;
    const armed = changes?.boxes ?? [];
    const everything = (changes?.everything ?? false) || armed.length > SHARC_MAX_CHANGE_BOXES;
    const boxes = [...armed, ...(changes?.movingReceivers ?? [])].slice(0, SHARC_MAX_CHANGE_BOXES);
    words[word.changeReset] = reset ? 1 : 0;
    floats[word.changeKeepSamples] = keepSamples;
    words[word.changeEverything] = everything ? 1 : 0;
    words[word.changeBoxCount] = everything ? 0 : boxes.length;
    floats.fill(0, word.changeBoxes, word.changeBoxes + 8 * SHARC_MAX_CHANGE_BOXES);
    if (everything) return;
    boxes.forEach((box, index) => {
        const indirect = index - armed.length >= (changes?.indirectStart ?? Infinity);
        const kind = indirect ? 2 : Number(index >= armed.length);
        floats.set([box.min[0], box.min[1], box.min[2], kind], word.changeBoxes + index * 8);
        const weight = indirect ? changes?.indirectMinWeight ?? 0.25 : 0.25;
        const historyRatio = index < armed.length ? 0 : 1 / weight - 1;
        floats.set([box.max[0], box.max[1], box.max[2], historyRatio], word.changeBoxes + index * 8 + 4);
    });
}
