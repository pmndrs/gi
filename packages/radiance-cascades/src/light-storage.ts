/**
 * How the merged light and the irradiance maps are stored, on the CPU
 * (pmndrs/gi#148). `wgsl/light-storage.ts` does the same on the GPU, and the
 * GPU pages `rc-split-merge` and `rc-split-shade` check the two against each
 * other.
 *
 * Two of the solver's buffers hold light that is worked out again every
 * frame from the history: the merged light (`merge.ts`, a value per
 * direction of every probe) and the irradiance maps (`shading.ts`, 36 texels
 * a first-cascade probe). At the default settings they are 43 and 18 MiB of
 * 32-bit floats. With `lightStorage: 'float16'` the same buffers hold each
 * value as four 16-bit floats in two words, half the bytes, and nothing else
 * changes: no buffer or binding is added.
 *
 * Why these two and not the history: neither is ever added to. Each value is
 * rounded once when it is stored, and the next stage reads it and rounds
 * nothing more of its own, so the error is one rounding step of a 16-bit
 * float (at most 1/2048 of the value), not a sum of steps. One path does
 * carry it from frame to frame: with the second bounce a hit reflects last
 * frame's rounded merged light, which goes back into the history and the
 * next merge. Each pass through a surface of albedo a carries a times the
 * error, so the steady error can reach a / (1 - a) of half a step: about
 * 0.44% of the light at a = 0.9, 0.05% at 0.5. Rounding to the nearest
 * keeps it unbiased on average; rounding towards zero would make it a bias,
 * which is why the stores round to the nearest (below). The
 * pixels' irradiance is written to a 16-bit texture anyway (`SHADED_FORMAT`).
 * The history is a running sum that every ray adds to and every frame
 * shrinks; in 16 bits each of those steps rounds, and the losses add up
 * (`light-storage.test.ts` measures how much). It stays 32-bit.
 *
 * What 16 bits cannot hold:
 * - **Bright light.** The largest 16-bit float is 65,504. A value above it
 *   is stored as 65,504: light brighter than that is clamped, not infinite.
 *   Scenes in the platform's test units stay far below it; a scene lit in
 *   physical units (a sun of 100,000 lux reflects about 16,000 off a white
 *   floor) comes close, and the sun's own disc in the sky can be above it.
 * - **Dim light.** Below 6.1e-5 a 16-bit float has fewer than 10 bits of
 *   fraction, and below 6e-8 it is 0: light that dim loses its precision,
 *   then rounds to black.
 *
 * Rounding is to the nearest 16-bit float on every GPU. WGSL's
 * `pack2x16float` leaves the rounding to the implementation, and NVIDIA's and
 * Intel's D3D12 shaders round towards zero (NOTES), which would make every
 * stored value a little low, and the bounce, which reads last frame's merged
 * light, a little lower each bounce.
 */

import type { Merged } from './merge-rule.ts';
import type { IrradianceTexel } from './shading-rule.ts';

/**
 * How the merged light and the irradiance maps are stored:
 * - `'float32'`, the default: four 32-bit floats a value, 16 bytes;
 * - `'float16'`: four 16-bit floats a value, 8 bytes, clamped at
 *   {@link MAX_HALF} and rounded to the nearest 16-bit float.
 */
export type SplitRcLightStorage = 'float32' | 'float16';

export const SPLIT_RC_LIGHT_STORAGES: readonly SplitRcLightStorage[] = ['float32', 'float16'];

/** The largest finite 16-bit float. A brighter value is stored as this. */
export const MAX_HALF = 65504;

/** Bytes of a merged value: a `vec4f` (light in rgb, 1 or 0 in w), or the same as four 16-bit floats in a `vec2u`. */
export function mergedValueBytes(storage: SplitRcLightStorage): number {
    return storage === 'float16' ? 8 : 16;
}

/** Bytes of an irradiance map texel: a `vec4f`, or four 16-bit floats in a `vec2u`. */
export function irradianceTexelBytes(storage: SplitRcLightStorage): number {
    return storage === 'float16' ? 8 : 16;
}

/** The 32-bit float a number rounds to, as its bits. */
const float32Scratch = new Float32Array(1);
const float32Bits = new Uint32Array(float32Scratch.buffer);

/**
 * The 16-bit float nearest a number, as its 16 bits (IEEE 754 binary16,
 * ties to the even one). The GPU's `splitRcNearestHalves` gives the same
 * but at an exact tie, where a GPU whose `pack2x16float` rounds towards
 * zero keeps the lower of the two: one step apart. The
 * number is first rounded to a 32-bit float, as a shader holds it. Too large
 * for 16 bits gives infinity: callers clamp first.
 */
export function halfBits(value: number): number {
    float32Scratch[0] = value;
    const bits = float32Bits[0];
    const sign = (bits >>> 16) & 0x8000;
    const exponent = (bits >>> 23) & 0xff;
    const fraction = bits & 0x7fffff;
    if (exponent === 0xff) return sign | 0x7c00 | (fraction !== 0 ? 0x200 : 0);
    // The exponent with a 16-bit float's bias (15) in place of a 32-bit float's (127).
    const halfExponent = exponent - 127 + 15;
    if (halfExponent >= 0x1f) return sign | 0x7c00;
    if (halfExponent <= 0) {
        // Below the smallest normal 16-bit float: a subnormal, the leading 1 among the fraction bits.
        if (halfExponent < -10) return sign;
        const significand = fraction | 0x800000;
        const shift = 14 - halfExponent;
        return sign | roundShifted(significand, shift);
    }
    // Rounding up may carry into the exponent, which is still the right number (up to infinity).
    return sign | ((halfExponent << 10) + roundShifted(fraction, 13));
}

/** `value >> shift`, rounded to the nearest whole number, a tie to the even one. */
function roundShifted(value: number, shift: number): number {
    const kept = value >>> shift;
    const remainder = value - kept * 2 ** shift;
    const half = 2 ** (shift - 1);
    return remainder > half || (remainder === half && (kept & 1) === 1) ? kept + 1 : kept;
}

/** The number a 16-bit float's bits stand for. */
export function halfValue(bits: number): number {
    const sign = bits & 0x8000 ? -1 : 1;
    const exponent = (bits >>> 10) & 0x1f;
    const fraction = bits & 0x3ff;
    if (exponent === 0x1f) return fraction !== 0 ? Number.NaN : sign * Infinity;
    if (exponent === 0) return sign * fraction * 2 ** -24;
    return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

/**
 * A light value as it is stored: kept between 0 and {@link MAX_HALF}, as its
 * 16 bits, with no sign: -0 is stored as +0, as the GPU stores it.
 */
export function storedHalfBits(value: number): number {
    return halfBits(Math.min(Math.max(value, 0), MAX_HALF)) & 0x7fff;
}

/** A light value after a store and a read in 16 bits. */
export function roundToHalf(value: number): number {
    return halfValue(storedHalfBits(value));
}

/** Two 16-bit floats' bits as one word, the first in the low half: `pack2x16float`'s order. */
function pairWord(low: number, high: number): number {
    return (low | (high << 16)) >>> 0;
}

/**
 * A merged value in 16 bits, as the GPU stores it: `[red | green << 16,
 * blue | known << 16]`, `known` 1 where the direction has light and 0 where
 * it has none (then everything is 0, as in 32 bits).
 */
export function packMerged(value: Merged): [number, number] {
    if (!value) return [0, 0];
    return [pairWord(storedHalfBits(value[0]), storedHalfBits(value[1])), pairWord(storedHalfBits(value[2]), storedHalfBits(1))];
}

export function unpackMerged(words: readonly [number, number]): Merged {
    const known = halfValue(words[1] >>> 16);
    if (!(known > 0)) return null;
    return [halfValue(words[0] & 0xffff), halfValue(words[0] >>> 16), halfValue(words[1] & 0xffff)];
}

/** A merged value as the stage after the merge reads it back from storage. */
export function storedMerged(value: Merged, storage: SplitRcLightStorage): Merged {
    return storage === 'float16' ? unpackMerged(packMerged(value)) : value;
}

/**
 * An irradiance map texel in 16 bits, as the GPU stores it: the average
 * light over the texel's cosine lobe (the summed light over the summed
 * cosines) in place of the summed light, and the summed cosines. Stored so,
 * a texel is never brighter than the brightest merged value around it,
 * which 16 bits hold; the sum is up to about 8 times that (the cosines of
 * 32 directions add up to about 8), which they may not. `[red | green << 16,
 * blue | weight << 16]`; all 0 for a texel with no light.
 */
export function packIrradianceTexel(texel: IrradianceTexel): [number, number] {
    if (!(texel.weight > 0)) return [0, 0];
    const [red, green, blue] = texel.light.map((channel) => channel / texel.weight);
    return [pairWord(storedHalfBits(red), storedHalfBits(green)), pairWord(storedHalfBits(blue), storedHalfBits(texel.weight))];
}

/** A texel read back from 16 bits: the stored average times the stored weight, as the GPU multiplies them in 32-bit floats. */
export function unpackIrradianceTexel(words: readonly [number, number]): IrradianceTexel {
    const weight = halfValue(words[1] >>> 16);
    const average = [halfValue(words[0] & 0xffff), halfValue(words[0] >>> 16), halfValue(words[1] & 0xffff)];
    return { light: [Math.fround(average[0] * weight), Math.fround(average[1] * weight), Math.fround(average[2] * weight)], weight };
}

/** An irradiance map texel as the shading of pixels reads it back from storage. */
export function storedIrradianceTexel(texel: IrradianceTexel, storage: SplitRcLightStorage): IrradianceTexel {
    return storage === 'float16' ? unpackIrradianceTexel(packIrradianceTexel(texel)) : texel;
}
