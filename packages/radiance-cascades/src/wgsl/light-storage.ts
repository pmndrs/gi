/**
 * How the merged light and the irradiance maps are stored, in WGSL
 * (pmndrs/gi#148). `light-storage.ts` explains the choice and is the CPU
 * twin.
 *
 * The shaders that read or write those two buffers (the merge, the shading,
 * the second bounce and the fused trace) don't index them directly: they get
 * the WGSL for a load and a store from the functions below, for the
 * solver's `lightStorage`. With `'float32'` that WGSL is the plain array
 * access it always was, so the shaders are the same text as before the
 * setting existed. With `'float16'` the buffers are `array<vec2u>` and every
 * access goes through the named pack and unpack functions of
 * {@link splitRcLightStorageWgsl}, which such a shader includes.
 */

import { MAX_HALF, type SplitRcLightStorage } from '../light-storage.ts';
import { wgslFloat } from './math.ts';

/** The WGSL element type of the merged light's and the irradiance maps' arrays. */
export function lightArrayType(storage: SplitRcLightStorage): string {
    return storage === 'float16' ? 'vec2u' : 'vec4f';
}

/**
 * The pack and unpack functions the 16-bit storage needs, or nothing for
 * 32-bit floats. Include it once in a shader, after nothing in particular:
 * it depends on no other Split RC WGSL.
 */
export function splitRcLightStorageWgsl(storage: SplitRcLightStorage): string {
    if (storage !== 'float16') return '';
    return /* wgsl */ `
// The largest finite 16-bit float (MAX_HALF in light-storage.ts): brighter light is stored as this.
const SPLIT_RC_MAX_HALF = ${wgslFloat(MAX_HALF)};
const SPLIT_RC_MAX_HALF_BITS = 0x7bffu;

// Two numbers from 0 to SPLIT_RC_MAX_HALF as the nearest 16-bit floats, packed as pack2x16float
// packs them (the first in the low 16 bits; halfBits() in light-storage.ts). pack2x16float itself may
// round either way (NVIDIA and Intel round towards zero, Apple to the nearest: NOTES), so where the
// next 16-bit float up is nearer, that one is taken. Values are not negative, so "up" is the next
// bit pattern, never past the largest finite one. A tie keeps the lower one, where the CPU's twin
// takes the even one: one step apart. The sign bits are cleared first: a -0 that came through the
// clamp would pack as 0x8000, and the "next half up" from it would be a negative one.
fn splitRcNearestHalves(values: vec2f) -> u32 {
    let packed = pack2x16float(values) & 0x7fff7fffu;
    let lower = vec2u(packed & 0xffffu, packed >> 16u);
    let upper = min(lower + 1u, vec2u(SPLIT_RC_MAX_HALF_BITS));
    let lowerValues = unpack2x16float(packed);
    let upperValues = unpack2x16float(upper.x | (upper.y << 16u));
    let halves = select(lower, upper, upperValues - values < values - lowerValues);
    return halves.x | (halves.y << 16u);
}

// Four numbers as four 16-bit floats in two words, each kept between 0 and SPLIT_RC_MAX_HALF.
fn splitRcPackHalf4(values: vec4f) -> vec2u {
    let kept = clamp(values, vec4f(0.0), vec4f(SPLIT_RC_MAX_HALF));
    return vec2u(splitRcNearestHalves(kept.xy), splitRcNearestHalves(kept.zw));
}

fn splitRcUnpackHalf4(packed: vec2u) -> vec4f {
    return vec4f(unpack2x16float(packed.x), unpack2x16float(packed.y));
}

// A merged value (light in rgb, 1 in w where the direction has light, all 0 where not) in 16 bits
// (packMerged() in light-storage.ts). The 1 and the 0 are exact.
fn splitRcPackMerged(value: vec4f) -> vec2u {
    return splitRcPackHalf4(value);
}

fn splitRcUnpackMerged(packed: vec2u) -> vec4f {
    return splitRcUnpackHalf4(packed);
}

// An irradiance map texel (summed light in rgb, summed cosines in w) in 16 bits
// (packIrradianceTexel() in light-storage.ts): the average light, sum / cosines, in place of the sum.
// An average is never brighter than the merged light it averages, so 16 bits hold whatever the merge
// stored; the sum can be about 8 times that. All 0 for a texel without light.
fn splitRcPackIrradianceTexel(sum: vec4f) -> vec2u {
    if (!(sum.w > 0.0)) {
        return vec2u(0u);
    }
    return splitRcPackHalf4(vec4f(sum.rgb / sum.w, sum.w));
}

// The texel's sum again: the average times the cosines. Both have 11 bits of precision, so their
// product is exact in a 32-bit float.
fn splitRcUnpackIrradianceTexel(packed: vec2u) -> vec4f {
    let stored = splitRcUnpackHalf4(packed);
    return vec4f(stored.rgb * stored.w, stored.w);
}
`;
}

/** WGSL for merged value `index` of the array `merged`, as a `vec4f`. */
export function loadMergedWgsl(storage: SplitRcLightStorage, index: string): string {
    return storage === 'float16' ? `splitRcUnpackMerged(merged[${index}])` : `merged[${index}]`;
}

/** WGSL that stores the `vec4f` expression `value` as merged value `index` of the array `merged`. */
export function storeMergedWgsl(storage: SplitRcLightStorage, index: string, value: string): string {
    return storage === 'float16' ? `merged[${index}] = splitRcPackMerged(${value})` : `merged[${index}] = ${value}`;
}

/** WGSL for texel `index` of the array `irradiance`, as a `vec4f` (summed light in rgb, summed cosines in w). */
export function loadIrradianceTexelWgsl(storage: SplitRcLightStorage, index: string): string {
    return storage === 'float16' ? `splitRcUnpackIrradianceTexel(irradiance[${index}])` : `irradiance[${index}]`;
}

/** WGSL that stores the `vec4f` expression `sum` as texel `index` of the array `irradiance`. */
export function storeIrradianceTexelWgsl(storage: SplitRcLightStorage, index: string, sum: string): string {
    return storage === 'float16' ? `irradiance[${index}] = splitRcPackIrradianceTexel(${sum})` : `irradiance[${index}] = ${sum}`;
}
