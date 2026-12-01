/**
 * The probe mask's mip chain, Capsaicin's `FilterProbeMask` (gi1.comp:248-284,
 * run once per level from 1, gi1.cpp:2572-2584), on `@pmndrs/downsampler`
 * (pmndrs/gi#101; DECISIONS 2026-12-01).
 *
 * Each texel of level i holds the first probe, in raster order (top left, top
 * right, bottom left, bottom right), of its 2 × 2 children `2x`, `2x + 1` at
 * level i − 1, or no probe (`kGI1_InvalidId`) when none has one. A level is
 * ⌊n / 2⌋ (at least 1) of the one above, so an odd size's last row or column
 * reaches no parent, as in Capsaicin. That is the package's ordered fold
 * (`kind: 'ordered'`) with floor footprints (`oddSizes: 'floor'`): a child past
 * a unit size is clamped onto its neighbour, which under "first valid" is the
 * same as Capsaicin's out-of-range child (no probe). The result is gi's own
 * kernel's (`FILTER_PROBE_MASK_WGSL`) texel for texel: `probe-mask-mips.test.ts`
 * against the CPU twin, and the `radiance-cache-probe-mask` GPU page against
 * the kernel on real and adversarial masks.
 *
 * One pipeline, compiled at `prepare` and never at a resize: the downsampler
 * plans its dispatches from the texture's size, and with more than one level a
 * dispatch, or its tail kernel, the pipelines a chain needs would depend on the
 * screen's size (the batch length and tile). With one level a dispatch and no
 * tail, every batch at every size is the same kernel, so warming it on a 2 × 1
 * texture covers every probe mask. That is one dispatch per level, as gi's own
 * kernel did; the passes are recorded into the frame's compute pass, with no
 * submit and no readback.
 */

import { Downsampler, type CustomReduction, type DownsamplerOptions, type EncodeOptions } from '@pmndrs/downsampler/webgpu';
import { INVALID_ID } from './capsaicin-math.ts';

const TEXTURE_USAGE = { textureBinding: 0x04, storageBinding: 0x08 } as const;

/**
 * "The first child with a probe": `reduce(a, b)` gets `a` before `b` in raster
 * order, so it keeps `a` unless `a` is empty. Associative and idempotent, not
 * commutative, hence `'ordered'`.
 */
export const PROBE_MASK_REDUCTION: CustomReduction = {
    wgsl: /* wgsl */ `fn reduce(a: vec4u, b: vec4u) -> vec4u { return select(b, a, a.x != 0x${INVALID_ID.toString(16)}u); }`,
    kind: 'ordered',
};

/** One level a dispatch and no tail kernel: one pipeline for every mask size (see the file's comment). */
export const PROBE_MASK_DOWNSAMPLER_OPTIONS: DownsamplerOptions = { levelsPerDispatch: 1, tail: false };

/** The chain's options for a mask of `mipLevelCount` levels: level 0 read, every other level written. */
export function probeMaskChainOptions(mipLevelCount: number): EncodeOptions {
    return { baseMipLevel: 0, mipLevelCount, oddSizes: 'floor', reduction: PROBE_MASK_REDUCTION };
}

export class ProbeMaskMips {
    /** Options per mip count, so a frame allocates none. */
    private readonly options = new Map<number, EncodeOptions>();

    private constructor(private readonly downsampler: Downsampler) {}

    /** Makes the downsampler and compiles its one pipeline (asynchronously, the package's `warmup`). */
    static async create(device: GPUDevice): Promise<ProbeMaskMips> {
        const downsampler = new Downsampler(device, PROBE_MASK_DOWNSAMPLER_OPTIONS);
        // The smallest chain with a written level: its batch is the kernel every mask size runs.
        const warm = device.createTexture({
            label: 'radiance-cache probe mask mips (warm-up)',
            size: [2, 1],
            format: 'r32uint',
            mipLevelCount: 2,
            usage: TEXTURE_USAGE.textureBinding | TEXTURE_USAGE.storageBinding,
        });
        try {
            await downsampler.warmup(warm, probeMaskChainOptions(2));
        } finally {
            warm.destroy();
        }
        return new ProbeMaskMips(downsampler);
    }

    /**
     * Records levels 1 to `mipLevelCount − 1` of `probeMask` (`r32uint`, level 0
     * written) into `pass`, one dispatch a level; each reads the level the one
     * before wrote. Nothing for a one-level mask.
     */
    encodePass(pass: GPUComputePassEncoder, probeMask: GPUTexture, mipLevelCount: number): void {
        if (mipLevelCount < 2) return;
        let options = this.options.get(mipLevelCount);
        if (!options) {
            options = probeMaskChainOptions(mipLevelCount);
            this.options.set(mipLevelCount, options);
        }
        this.downsampler.encodePass(pass, probeMask, options);
    }
}
