/**
 * Quantizes the texture coordinates gltf-transform's `quantize` leaves as
 * floats because some lie outside [0, 1] (issue #192).
 *
 * `quantize` stores texture coordinates as unsigned normalized integers, so
 * it can only take a set whose values all lie in [0, 1]; any other set stays
 * 32-bit float. In X3's Sponza copy that is a quarter of the texture
 * coordinates. Float coordinates take about 5 bytes a vertex after `meshopt`,
 * quantized ones about 2.8.
 *
 * glTF's `KHR_mesh_quantization` also allows *signed* normalized 16-bit
 * texture coordinates, which cover [−1, 1]. So:
 * 1. A set whose values all lie in [−1, 1] is stored that way as it is.
 * 2. Otherwise, per axis, it may be moved by a whole number of texture
 *    repeats into [−1, 1], when every texture its material reads through
 *    this set repeats on that axis (`REPEAT` wrap): a repeating texture reads
 *    the same at u and u + 1, and derivatives (so mip levels) don't change.
 *    `MIRRORED_REPEAT` repeats only every 2, so it takes only even moves.
 * 3. A set that still doesn't fit stays float: a tiled wall spans 20
 *    repeats, and Sponza's biggest float set, the curtains' `curtain_01`
 *    (575,932 vertices), runs from −0.027 to 1.003, a little over one
 *    repeat wide but touching both ends, so no whole move fits it. Only a
 *    texture transform (`KHR_texture_transform`) could take that one.
 *
 * Precision: `bits` counts the sign, as gltf-transform's `quantize` does.
 * At 16 the step is 1/32,767 (0.03 of a texel on a 1024 texture); at 13 it
 * is 1/4095, the copy's other coordinates' step. Values are rounded to that
 * grid and stored with gltf-transform's own bit layout (the grid's bits
 * repeated into the unused low bits).
 */

import { Accessor, type Document, type Primitive, TextureInfo } from '@gltf-transform/core';
import { KHRMeshQuantization } from '@gltf-transform/extensions';
import { listTextureInfoByMaterial } from '@gltf-transform/functions';

/** What the step did, for the build log and the tests. */
export interface WideTexcoordReport {
    /** Texture-coordinate sets stored as signed 16-bit, and their vertices. */
    readonly quantizedSets: number;
    readonly quantizedVertices: number;
    /** Of those, sets moved by whole repeats on at least one axis. */
    readonly shiftedSets: number;
    /** Float sets left as they were (wider than two repeats, or not repeating). */
    readonly keptSets: number;
    readonly keptVertices: number;
}

/** The wrap modes of every texture `primitive`'s material reads through texture-coordinate set `set`: [S (u), T (v)] each. */
function wrapModesThroughSet(primitive: Primitive, set: number): Array<[number, number]> {
    const material = primitive.getMaterial();
    if (!material) return [];
    return listTextureInfoByMaterial(material)
        .filter((info) => info.getTexCoord() === set)
        .map((info) => [info.getWrapS(), info.getWrapT()]);
}

/**
 * The whole number of repeats to subtract on one axis so [min, max] lands
 * in [−1, 1], or null if none does or the textures don't allow it. Zero
 * when it already fits, so nothing moves without need.
 */
function shiftIntoSignedRange(min: number, max: number, wraps: number[]): number | null {
    if (min >= -1 && max <= 1) return 0;
    // Need max − k ≤ 1 and min − k ≥ −1: k in [max − 1, min + 1]. Take the smallest such integer.
    const smallest = Math.ceil(max - 1);
    if (smallest > Math.floor(min + 1)) return null;
    const candidates = [smallest, smallest + 1].filter((shift) => shift <= Math.floor(min + 1));
    for (const shift of candidates) {
        const allowed = wraps.every((wrap) => wrap === TextureInfo.WrapMode.REPEAT || (wrap === TextureInfo.WrapMode.MIRRORED_REPEAT && shift % 2 === 0));
        if (allowed) return shift;
    }
    return null;
}

/** gltf-transform's `quantizeAttribute` for a signed 16-bit target: round to `bits` (sign included), repeat the grid's bits into the low ones. */
function toSignedNormalized(value: number, bits: number): number {
    const quantBits = bits - 1;
    const storageBits = 15;
    const scale = 2 ** quantBits - 1;
    const low = storageBits - quantBits;
    const high = 2 * quantBits - storageBits;
    let magnitude = Math.round(Math.min(1, Math.abs(value)) * scale);
    magnitude = (magnitude << low) | (magnitude >> high);
    return magnitude * Math.sign(value);
}

/**
 * Stores every float texture-coordinate set that fits [−1, 1] (after moving
 * by whole repeats where allowed) as signed normalized 16-bit. Run it after
 * `quantize`, on primitives whose accessors aren't shared with others (after
 * `join`, every primitive has its own).
 */
export function quantizeWideTexcoords(document: Document, options: { bits: number }): WideTexcoordReport {
    if (options.bits < 9 || options.bits > 16) throw new Error('quantizeWideTexcoords: bits must be 9-16 (sign included)');
    const report = { quantizedSets: 0, quantizedVertices: 0, shiftedSets: 0, keptSets: 0, keptVertices: 0 };
    for (const mesh of document.getRoot().listMeshes()) {
        for (const primitive of mesh.listPrimitives()) {
            for (const semantic of primitive.listSemantics()) {
                if (!semantic.startsWith('TEXCOORD_')) continue;
                const source = primitive.getAttribute(semantic)!;
                if (source.getComponentType() !== Accessor.ComponentType.FLOAT) continue;
                const set = Number(semantic.slice('TEXCOORD_'.length));
                const wraps = wrapModesThroughSet(primitive, set);
                const min = source.getMin([]);
                const max = source.getMax([]);
                const shift = [0, 1].map((axis) =>
                    shiftIntoSignedRange(
                        min[axis],
                        max[axis],
                        wraps.map((wrap) => wrap[axis]),
                    ),
                );
                if (shift.some((axisShift) => axisShift === null)) {
                    report.keptSets++;
                    report.keptVertices += source.getCount();
                    continue;
                }
                const values = source.getArray()!;
                const quantized = new Int16Array(values.length);
                for (let index = 0; index < values.length; index++) quantized[index] = toSignedNormalized(values[index] - shift[index % 2]!, options.bits);
                // A clone, so a set some other primitive still reads (none after join, but cheap to be safe) stays as it was.
                const target = source.clone().setArray(quantized).setNormalized(true).setSparse(false);
                primitive.setAttribute(semantic, target);
                report.quantizedSets++;
                report.quantizedVertices += source.getCount();
                if (shift.some((axisShift) => axisShift !== 0)) report.shiftedSets++;
            }
        }
    }
    // Signed texture coordinates are only valid glTF with the quantization extension.
    if (report.quantizedSets > 0) document.createExtension(KHRMeshQuantization).setRequired(true);
    return report;
}
