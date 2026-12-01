/**
 * pmndrs/gi#151: the radiance cache's surface light lookup (the platform
 * contract's `SurfaceLightLookup`). The hash grid offers one only when it
 * was prepared with `useMultibounce`, the only time it holds indirect
 * values; its `giSurfaceLight` reads the indirect half alone and touches the
 * tile; it exposes the cache's own buffers (nothing new is made); SHaRC
 * offers none. The GPU check is `radiance-cache-surface-light`.
 */

import { describe, expect, it } from 'vitest';
import type { GpuIndirectArgs } from '@pmndrs/gi-core/platform/contract/compute';
import type { ComputeKernel, ComputeKernelOptions } from '@pmndrs/gi-core/platform/contract/wgsl';
import { DEFAULT_HASH_GRID_CACHE_OPTIONS, hashGridCacheBufferLayout, hashGridCacheCapacity } from './capacity.ts';
import { HashGridCache } from './hash-grid-cache.ts';
import { HASH_GRID_CACHE_BINDING, HASH_GRID_CACHE_GROUP_ENTRIES, hashGridSurfaceLightWgsl } from './hash-grid-wgsl.ts';
import { SharcCache } from './sharc/sharc-cache.ts';
import type { WorldCacheContext } from './world-cache.ts';

/** The contract's signature, word for word. */
const SIGNATURE = 'fn giSurfaceLight(position: vec3f, normal: vec3f, direction: vec3f) -> vec4f';

/** What the fake device made: buffers by label, and the bind groups' descriptors. */
interface Made {
    readonly buffers: Map<string, GPUBuffer>;
    readonly bindGroups: GPUBindGroupDescriptor[];
}

/** A context whose device only records what `prepare` asks for (no GPU in Node). */
function recordingContext(): { context: WorldCacheContext; made: Made } {
    const made: Made = { buffers: new Map(), bindGroups: [] };
    const device = {
        limits: { maxStorageBufferBindingSize: 2 ** 31 - 4, maxBufferSize: 2 ** 31 },
        createBuffer: (descriptor: GPUBufferDescriptor) => {
            const buffer = { label: descriptor.label, size: descriptor.size, destroy: () => {} } as unknown as GPUBuffer;
            made.buffers.set(descriptor.label ?? '', buffer);
            return buffer;
        },
        createBindGroup: (descriptor: GPUBindGroupDescriptor) => {
            made.bindGroups.push(descriptor);
            return { label: descriptor.label };
        },
        createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
        createSampler: () => ({}),
        pushErrorScope: () => {},
        popErrorScope: () => Promise.resolve(null),
        queue: { writeBuffer: () => {} },
    } as unknown as GPUDevice;
    const kernels = {
        computeKernel: (options: ComputeKernelOptions): Promise<ComputeKernel> =>
            Promise.resolve({ pipeline: { label: options.label } as GPUComputePipeline, ownLayouts: [{}, {}] as GPUBindGroupLayout[], bind: () => {} }),
    };
    const compute = {
        indirectModule: {},
        createIndirectArgs: (): Promise<GpuIndirectArgs> => Promise.resolve({ buffer: {} as GPUBuffer, memoryBytes: 12, encode: () => {}, dispose: () => {} } as unknown as GpuIndirectArgs),
    };
    const context = { device, kernels, compute, shade: { module: {} }, timer: { computePass: () => undefined }, warn: () => {} } as unknown as WorldCacheContext;
    return { context, made };
}

/** The text of `giSurfaceLight`'s body: from its signature to the end of the code. */
function surfaceLightBody(code: string): string {
    const start = code.indexOf(SIGNATURE);
    expect(start).toBeGreaterThanOrEqual(0);
    return code.slice(start);
}

describe("the radiance cache's surface light lookup (pmndrs/gi#151)", () => {
    const capacity = hashGridCacheCapacity(DEFAULT_HASH_GRID_CACHE_OPTIONS);

    it('is null before prepare, and after dispose', async () => {
        const cache = new HashGridCache({ ...DEFAULT_HASH_GRID_CACHE_OPTIONS });
        expect(cache.surfaceLight).toBeNull();
        await cache.prepare(recordingContext().context);
        expect(cache.surfaceLight).not.toBeNull();
        cache.dispose();
        expect(cache.surfaceLight).toBeNull();
    });

    it('is null in a cache prepared without useMultibounce (no indirect values), and its WGSL refuses that layout', async () => {
        const cache = new HashGridCache({ ...DEFAULT_HASH_GRID_CACHE_OPTIONS, useMultibounce: false });
        await cache.prepare(recordingContext().context);
        expect(cache.preparedWithMultibounce).toBe(false);
        expect(cache.surfaceLight).toBeNull();
        expect(() => hashGridSurfaceLightWgsl(1, hashGridCacheBufferLayout(capacity, false))).toThrow(/useMultibounce/);
    });

    it("exposes the cache's own three buffers through the hash grid's entries, and says how large a binding they need", async () => {
        const { context, made } = recordingContext();
        const cache = new HashGridCache({ ...DEFAULT_HASH_GRID_CACHE_OPTIONS });
        await cache.prepare(context);
        const lookup = cache.surfaceLight;
        if (!lookup) throw new Error('expected a lookup');
        expect(lookup.entries).toBe(HASH_GRID_CACHE_GROUP_ENTRIES);
        // Two storage buffers for the consumer to count, both read-write: the lookup stamps tiles.
        expect(lookup.entries.filter((entry) => entry.buffer?.type === 'storage')).toHaveLength(2);

        const buffersBefore = made.buffers.size;
        const layout = {} as GPUBindGroupLayout;
        lookup.createBindGroup(layout);
        expect(made.buffers.size).toBe(buffersBefore);
        const descriptor = made.bindGroups[made.bindGroups.length - 1];
        expect(descriptor.layout).toBe(layout);
        const bound = new Map([...descriptor.entries].map((entry) => [entry.binding, (entry.resource as GPUBufferBinding).buffer]));
        expect(bound.get(HASH_GRID_CACHE_BINDING.constants)).toBe(cache.buffers.constants);
        expect(bound.get(HASH_GRID_CACHE_BINDING.tileWords)).toBe(cache.buffers.tileWords);
        expect(bound.get(HASH_GRID_CACHE_BINDING.cellValues)).toBe(cache.buffers.cellValues);

        const bufferLayout = hashGridCacheBufferLayout(capacity, true);
        expect(lookup.limits).toEqual({ maxStorageBufferBindingSize: Math.max(bufferLayout.words.bytes, bufferLayout.cellValues.bytes) });
        // Capsaicin's default capacity needs far more than WebGPU's default 128 MiB binding.
        expect(lookup.limits.maxStorageBufferBindingSize).toBeGreaterThan(128 * 2 ** 20);
    });

    it('declares giSurfaceLight with the bindings in the group asked for, reading only the indirect half and touching the tile', async () => {
        const cache = new HashGridCache({ ...DEFAULT_HASH_GRID_CACHE_OPTIONS });
        await cache.prepare(recordingContext().context);
        const code = cache.surfaceLight?.code(2) ?? '';
        expect(code).toContain('@group(2) @binding(0) var<uniform> g_HashGridCacheConstants');
        expect(code).not.toContain('@group(1)');
        expect(code.split(SIGNATURE)).toHaveLength(2);
        const body = surfaceLightBody(code);
        expect(body).toContain('HashGridCache_FilteredRadianceIndirect(found.cell_index)');
        // The direct half is the consumer's own light: reading it would count it twice.
        expect(body).not.toContain('FilteredRadianceDirect');
        expect(body).toContain('HashGridCache_TouchTile(found.tile_index)');
        expect(body).toContain('use_multibounce');
    });

    it('is a new object after each prepare (new buffers), so a consumer knows to rebuild', async () => {
        const { context } = recordingContext();
        const cache = new HashGridCache({ ...DEFAULT_HASH_GRID_CACHE_OPTIONS });
        await cache.prepare(context);
        const first = cache.surfaceLight;
        expect(cache.surfaceLight).toBe(first);
        await cache.prepare(context);
        expect(cache.surfaceLight).not.toBeNull();
        expect(cache.surfaceLight).not.toBe(first);
    });

    it('SHaRC offers none: its cells keep no indirect half apart from the direct light', () => {
        expect(new SharcCache().surfaceLight).toBeNull();
    });
});
