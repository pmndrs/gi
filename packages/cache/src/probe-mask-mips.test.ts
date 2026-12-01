/**
 * pmndrs/gi#101: the probe mask's mips on `@pmndrs/downsampler` are
 * `FilterProbeMask`'s, texel for texel, and take one pipeline, compiled at
 * `prepare`, for every mask size.
 *
 * 1. gi's CPU twin of the kernel (`probeMaskMipChain`) against the package's own
 *    CPU oracle of an ordered fold with floor footprints (`intReference` with
 *    `floor: true`, which its GPU kernels are tested against), level by level,
 *    on adversarial masks (empty, full, a single probe in each corner and in a
 *    dropped odd row or column, distinct seeds everywhere, random densities,
 *    the seeds next to the invalid id) at every size from 1 × 1 to 40 × 40 and
 *    at screen-sized grids. The GPU page `radiance-cache-probe-mask` runs the two
 *    kernels themselves.
 * 2. With a fake device: `ProbeMaskMips.create` compiles one pipeline,
 *    asynchronously, and recording a chain at any size afterwards compiles
 *    nothing and dispatches once per level with that pipeline.
 */

import { describe, expect, it } from 'vitest';
import { intReference } from '@pmndrs/downsampler';
import { createInventoryGpu } from '@pmndrs/gi-core/platform/testing/storage-inventory';
import { INVALID_ID, probeMaskMipChain } from './capsaicin-math.ts';
import { PROBE_MASK_REDUCTION, ProbeMaskMips } from './probe-mask-mips.ts';
import { screenProbeLayout } from './settings.ts';

/** The package's flags, which a browser defines and Node doesn't; the values are WebGPU's. */
const TEXTURE_USAGE_FLAGS = { COPY_SRC: 0x1, COPY_DST: 0x2, TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8, RENDER_ATTACHMENT: 0x10 };
if (!('GPUTextureUsage' in globalThis)) Object.defineProperty(globalThis, 'GPUTextureUsage', { value: TEXTURE_USAGE_FLAGS, configurable: true });

/** A full chain's level count, as the cache sizes it (settings.ts). */
const mipCountFor = (width: number, height: number): number => Math.floor(Math.log2(Math.max(width, height))) + 1;

/** The fold `PROBE_MASK_REDUCTION` states in WGSL, per channel for the package's CPU oracle: `a` unless `a` is empty. */
const firstValid = (a: number, b: number): number => (a !== INVALID_ID ? a : b);

/** The package's oracle, level after level: each step from the previous level's output, as the GPU chain runs. */
function packageChain(level0: Uint32Array, width: number, height: number, mipCount: number): Uint32Array[] {
    const levels = [level0];
    let size = [width, height];
    // The GPU kernel splats the one channel it loads (`.xxxx`) before folding; the oracle folds RGBA.
    let rgba: ArrayLike<number> = Float64Array.from({ length: level0.length * 4 }, (_, index) => level0[index >> 2]);
    for (let level = 1; level < mipCount; level++) {
        const next = intReference(rgba, size[0], size[1], 1, 'uint32', firstValid, { floor: true });
        levels.push(Uint32Array.from({ length: next.width * next.height }, (_, index) => next.values[index * 4]));
        rgba = next.values;
        size = [next.width, next.height];
    }
    return levels;
}

/** A seeded generator, so a failure repeats. */
function random(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 2 ** 32;
    };
}

/** Masks a grid of `width` × `height` probe tiles may hold, each named. Seeds are distinct per texel, so "which child" shows. */
function adversarialMasks(width: number, height: number): Array<[string, Uint32Array]> {
    const count = width * height;
    const empty = (): Uint32Array => new Uint32Array(count).fill(INVALID_ID);
    const masks: Array<[string, Uint32Array]> = [];
    masks.push(['empty', empty()]);
    masks.push(['full', Uint32Array.from({ length: count }, (_, index) => index)]);
    const single = (name: string, x: number, y: number): void => {
        const mask = empty();
        mask[y * width + x] = 0x10000 * x + y;
        masks.push([name, mask]);
    };
    single('top left', 0, 0);
    single('top right', width - 1, 0);
    single('bottom left', 0, height - 1);
    single('bottom right', width - 1, height - 1);
    single('middle', width >> 1, height >> 1);
    // Seeds next to the empty id, and 0 (the pixel at 0, 0): a fold that compared more than the first channel, or by value, would show.
    masks.push(['edge values', Uint32Array.from({ length: count }, (_, index) => [0, 0xfffffffe, INVALID_ID, 1][index % 4])]);
    masks.push(['checkerboard', Uint32Array.from({ length: count }, (_, index) => ((index % width) + Math.floor(index / width)) % 2 === 0 ? index : INVALID_ID)]);
    masks.push(['last child only', Uint32Array.from({ length: count }, (_, index) => ((index % width) % 2 === 1 && Math.floor(index / width) % 2 === 1 ? index : INVALID_ID))]);
    for (const density of [0.02, 0.25, 0.75]) {
        const next = random(width * 7919 + height * 104729 + Math.round(density * 100));
        masks.push([`random ${density}`, Uint32Array.from({ length: count }, (_, index) => (next() < density ? index * 3 + 1 : INVALID_ID))]);
    }
    return masks;
}

/** Grids from screens: the cache's probe counts at common and awkward sizes (odd, non-square, portrait). */
const SCREEN_GRIDS: Array<[number, number]> = [
    [640, 360],
    [1280, 720],
    [1366, 768],
    [1919, 1079],
    [1920, 1080],
    [2560, 1440],
    [3840, 2160],
    [1001, 563],
    [720, 1280],
    [8, 8],
    [9, 4000],
].map(([width, height]) => screenProbeLayout(width, height).probeCount as [number, number]);

describe("FilterProbeMask's CPU twin against the downsampler's oracle (ordered fold, floor footprints)", () => {
    it('agrees at every level on every adversarial mask, every grid from 1 × 1 to 40 × 40 and screen-sized grids', () => {
        const grids: Array<[number, number]> = [...SCREEN_GRIDS];
        for (let height = 1; height <= 40; height++) for (let width = 1; width <= 40; width++) grids.push([width, height]);
        let compared = 0;
        const mismatches: string[] = [];
        for (const [width, height] of grids) {
            const mipCount = mipCountFor(width, height);
            for (const [name, mask] of adversarialMasks(width, height)) {
                const ours = probeMaskMipChain(mask, width, height, mipCount);
                const theirs = packageChain(mask, width, height, mipCount);
                expect(theirs.length).toBe(ours.length);
                for (let level = 1; level < mipCount; level++) {
                    expect(theirs[level].length, `${width} × ${height} ${name} level ${level}`).toBe(ours[level].texels.length);
                    for (let texel = 0; texel < ours[level].texels.length; texel++) {
                        compared++;
                        if (ours[level].texels[texel] !== theirs[level][texel] && mismatches.length < 10) {
                            mismatches.push(`${width} × ${height} ${name}, level ${level} texel ${texel % ours[level].width}, ${Math.floor(texel / ours[level].width)}: gi ${ours[level].texels[texel]}, package ${theirs[level][texel]}`);
                        }
                    }
                }
            }
        }
        expect(mismatches).toEqual([]);
        // Every grid of 1-40 squared and the screens, 14 masks each: well over a million texels of levels 1 and up.
        expect(compared).toBeGreaterThan(1_000_000);
    });

    it('drops the last row and column of an odd level, as Capsaicin does', () => {
        // 3 × 3 with a probe only in the last column and row: level 1 (1 × 1) reads children 0..1 only.
        const mask = new Uint32Array(9).fill(INVALID_ID);
        mask[2] = 7;
        mask[6] = 8;
        mask[8] = 9;
        expect(Array.from(probeMaskMipChain(mask, 3, 3, 2)[1].texels)).toEqual([INVALID_ID]);
        expect(Array.from(packageChain(mask, 3, 3, 2)[1])).toEqual([INVALID_ID]);
        // The first valid in raster order: top right before bottom left.
        const order = Uint32Array.from([INVALID_ID, 5, 6, 4]);
        expect(Array.from(probeMaskMipChain(order, 2, 2, 2)[1].texels)).toEqual([5]);
        expect(Array.from(packageChain(order, 2, 2, 2)[1])).toEqual([5]);
    });

    it('states the same fold in WGSL as the oracle above', () => {
        expect(PROBE_MASK_REDUCTION.kind).toBe('ordered');
        expect(PROBE_MASK_REDUCTION.wgsl).toBe('fn reduce(a: vec4u, b: vec4u) -> vec4u { return select(b, a, a.x != 0xffffffffu); }');
    });
});

describe('ProbeMaskMips compiles one pipeline, at create, for every mask size', () => {
    it('makes it asynchronously and records any chain afterwards without compiling', async () => {
        const fake = createInventoryGpu();
        const device = fake.device as unknown as GPUDevice;
        const target = device as unknown as Record<string, unknown>;
        const made = { sync: [] as string[], async: [] as string[] };
        const createSync = (target.createComputePipeline as (descriptor: GPUComputePipelineDescriptor) => unknown).bind(device);
        const createAsync = (target.createComputePipelineAsync as (descriptor: GPUComputePipelineDescriptor) => Promise<unknown>).bind(device);
        target.createComputePipeline = (descriptor: GPUComputePipelineDescriptor) => {
            made.sync.push(descriptor.label ?? '');
            return createSync(descriptor);
        };
        target.createComputePipelineAsync = (descriptor: GPUComputePipelineDescriptor) => {
            made.async.push(descriptor.label ?? '');
            return createAsync(descriptor);
        };

        const mips = await ProbeMaskMips.create(device);
        expect(made.sync).toEqual([]);
        expect(made.async).toHaveLength(1);
        expect(made.async[0]).toMatch(/^downsampler exact:r32uint:2d:1:load:r32uint:custom:storage$/);

        const grids: Array<[number, number]> = [...SCREEN_GRIDS];
        for (let height = 1; height <= 33; height++) for (let width = 1; width <= 33; width++) grids.push([width, height]);
        for (const [width, height] of grids) {
            const mipCount = mipCountFor(width, height);
            const texture = device.createTexture({ size: [width, height], format: 'r32uint', mipLevelCount: mipCount, usage: TEXTURE_USAGE_FLAGS.TEXTURE_BINDING | TEXTURE_USAGE_FLAGS.STORAGE_BINDING });
            const pipelines: unknown[] = [];
            let dispatches = 0;
            const pass = {
                setPipeline: (pipeline: unknown) => pipelines.push(pipeline),
                setBindGroup: () => {},
                dispatchWorkgroups: () => dispatches++,
            } as unknown as GPUComputePassEncoder;
            mips.encodePass(pass, texture, mipCount);
            expect(dispatches, `${width} × ${height}`).toBe(mipCount - 1);
            expect(new Set(pipelines).size, `${width} × ${height}`).toBeLessThanOrEqual(1);
        }
        expect(made.sync).toEqual([]);
        expect(made.async).toHaveLength(1);
    });
});
