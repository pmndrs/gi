import { Document, type Primitive, TextureInfo } from '@gltf-transform/core';
import { describe, expect, it } from 'vitest';
import { quantizeWideTexcoords } from './quantize-wide-texcoords.ts';

/** One triangle with these texture coordinates (u, v per vertex), and a material whose one texture wraps as given. */
type WrapMode = (typeof TextureInfo.WrapMode)[keyof typeof TextureInfo.WrapMode];

function triangle(uvs: number[], wrap: { s: WrapMode; t: WrapMode } ={ s: TextureInfo.WrapMode.REPEAT, t: TextureInfo.WrapMode.REPEAT }) {
    const document = new Document();
    const buffer = document.createBuffer();
    const material = document.createMaterial().setBaseColorTexture(document.createTexture().setMimeType('image/png').setImage(new Uint8Array(4)));
    material.getBaseColorTextureInfo()!.setWrapS(wrap.s).setWrapT(wrap.t);
    const primitive = document
        .createPrimitive()
        .setMaterial(material)
        .setAttribute('POSITION', document.createAccessor().setType('VEC3').setBuffer(buffer).setArray(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])))
        .setAttribute('TEXCOORD_0', document.createAccessor().setType('VEC2').setBuffer(buffer).setArray(new Float32Array(uvs)));
    document.createMesh().addPrimitive(primitive);
    return { document, primitive };
}

/** The texture coordinates as a loader reads them: signed normalized 16-bit is value / 32767. */
function readUvs(primitive: Primitive): number[] {
    const attribute = primitive.getAttribute('TEXCOORD_0')!;
    const values = Array.from(attribute.getArray()!);
    return attribute.getNormalized() ? values.map((value) => Math.max(value / 32767, -1)) : values;
}

/** The grid of 13 bits with the sign: a 4096th of the unit interval. */
const STEP_13_BITS = 1 / 4095;

describe('quantizeWideTexcoords', () => {
    it('stores coordinates a little outside [0, 1] as signed 16-bit, within half a grid step', () => {
        const uvs = [-0.0267, 0.5, 0.9968, 0.25, 0.5, 1.0];
        const { document, primitive } = triangle(uvs);
        const report = quantizeWideTexcoords(document, { bits: 13 });
        expect(report).toEqual({ quantizedSets: 1, quantizedVertices: 3, shiftedSets: 0, keptSets: 0, keptVertices: 0 });
        const attribute = primitive.getAttribute('TEXCOORD_0')!;
        expect(attribute.getArray()).toBeInstanceOf(Int16Array);
        expect(attribute.getNormalized()).toBe(true);
        readUvs(primitive).forEach((value, index) => expect(Math.abs(value - uvs[index])).toBeLessThanOrEqual(STEP_13_BITS / 2 + 1e-4));
        expect(document.getRoot().listExtensionsUsed().map((extension) => extension.extensionName)).toContain('KHR_mesh_quantization');
    });

    it('moves a set by whole repeats when every texture it reads repeats', () => {
        // u spans 0.08 to 1.86: one repeat down lands it in [−0.92, 0.86]. v already fits.
        const uvs = [0.08, 0.1, 1.86, 0.2, 1.0, 0.9];
        const { document, primitive } = triangle(uvs);
        expect(quantizeWideTexcoords(document, { bits: 13 }).shiftedSets).toBe(1);
        const read = readUvs(primitive);
        [0, 2, 4].forEach((index) => expect(read[index]).toBeCloseTo(uvs[index] - 1, 3));
        [1, 3, 5].forEach((index) => expect(read[index]).toBeCloseTo(uvs[index], 3));
    });

    it('keeps a set float when a texture it reads clamps, or when it spans more than two repeats', () => {
        const clamped = triangle([0.08, 0.1, 1.86, 0.2, 1.0, 0.9], { s: TextureInfo.WrapMode.CLAMP_TO_EDGE, t: TextureInfo.WrapMode.REPEAT });
        expect(quantizeWideTexcoords(clamped.document, { bits: 13 })).toMatchObject({ quantizedSets: 0, keptSets: 1, keptVertices: 3 });
        expect(clamped.primitive.getAttribute('TEXCOORD_0')!.getArray()).toBeInstanceOf(Float32Array);

        const tiled = triangle([-2.7, 0, 10.5, 0, 0, 1]);
        expect(quantizeWideTexcoords(tiled.document, { bits: 13 })).toMatchObject({ quantizedSets: 0, keptSets: 1 });
    });

    it('takes only even moves on a mirrored axis', () => {
        // u spans 1.2 to 2.8: a move of 2 fits ([−0.8, 0.8]), a move of 1 wouldn't ([0.2, 1.8]).
        const mirrored = triangle([1.2, 0.5, 2.8, 0.5, 2.0, 0.5], { s: TextureInfo.WrapMode.MIRRORED_REPEAT, t: TextureInfo.WrapMode.REPEAT });
        expect(quantizeWideTexcoords(mirrored.document, { bits: 13 }).shiftedSets).toBe(1);
        expect(readUvs(mirrored.primitive)[0]).toBeCloseTo(-0.8, 3);
        // u spans 0.5 to 1.9: only a move of 1 fits, which a mirrored texture doesn't allow.
        const odd = triangle([0.5, 0.5, 1.9, 0.5, 1.0, 0.5], { s: TextureInfo.WrapMode.MIRRORED_REPEAT, t: TextureInfo.WrapMode.REPEAT });
        expect(quantizeWideTexcoords(odd.document, { bits: 13 }).keptSets).toBe(1);
    });

    it('leaves sets that are already integers alone', () => {
        const { document, primitive } = triangle([0, 0, 1, 0, 0, 1]);
        const quantized = primitive.getAttribute('TEXCOORD_0')!.clone().setArray(new Uint16Array([0, 0, 65535, 0, 0, 65535])).setNormalized(true);
        primitive.setAttribute('TEXCOORD_0', quantized);
        expect(quantizeWideTexcoords(document, { bits: 13 }).quantizedSets).toBe(0);
        expect(primitive.getAttribute('TEXCOORD_0')).toBe(quantized);
    });
});
