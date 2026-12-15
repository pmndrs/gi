import { Document, NodeIO } from '@gltf-transform/core';
import { EXTMeshoptCompression, KHRMeshQuantization } from '@gltf-transform/extensions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';
import { describe, expect, it } from 'vitest';
import { reencodeMeshoptWithCodecV1 } from './meshopt-codec-v1.ts';

interface ViewJson {
    buffer: number;
    byteOffset?: number;
    byteLength: number;
    extensions?: Record<string, { buffer: number; byteOffset?: number; byteLength: number; byteStride: number; count: number; mode: string; filter?: string }>;
}

/** The JSON and binary chunk of a .glb. */
function parse(glb: Uint8Array) {
    const view = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
    const jsonLength = view.getUint32(12, true);
    const json = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + jsonLength)));
    const binLength = view.getUint32(20 + jsonLength, true);
    const bin = glb.subarray(28 + jsonLength, 28 + jsonLength + binLength);
    return { json, bin, view };
}

/** Every buffer view's data as a loader gets it: decoded (filters applied) when compressed, the bytes as stored otherwise. */
function decodedViews(glb: Uint8Array, extensionName: string): Uint8Array[] {
    const { json, bin } = parse(glb);
    return (json.bufferViews as ViewJson[]).map((bufferView) => {
        const meshopt = bufferView.extensions?.[extensionName];
        if (!meshopt) return bin.slice(bufferView.byteOffset ?? 0, (bufferView.byteOffset ?? 0) + bufferView.byteLength);
        const target = new Uint8Array(meshopt.count * meshopt.byteStride);
        const source = bin.subarray(meshopt.byteOffset ?? 0, (meshopt.byteOffset ?? 0) + meshopt.byteLength);
        MeshoptDecoder.decodeGltfBuffer(target, meshopt.count, meshopt.byteStride, source, meshopt.mode, meshopt.filter);
        return target;
    });
}

/** A small grid mesh with normals, tangents and texture coordinates, and one embedded image, written with EXT_meshopt_compression. */
async function meshoptGlb(): Promise<Uint8Array> {
    await MeshoptEncoder.ready;
    const document = new Document();
    const buffer = document.createBuffer();
    const side = 24;
    const positions: number[] = [];
    const normals: number[] = [];
    const tangents: number[] = [];
    const uvs: number[] = [];
    for (let y = 0; y < side; y++) {
        for (let x = 0; x < side; x++) {
            const height = 0.1 * Math.sin(x * 0.7) * Math.cos(y * 0.5);
            positions.push(x / side, height, y / side);
            const normal = [-0.07 * Math.cos(x * 0.7), 1, 0.05 * Math.sin(y * 0.5)];
            const length = Math.hypot(...normal);
            normals.push(...normal.map((value) => value / length));
            tangents.push(1, 0, 0, x % 2 === 0 ? 1 : -1);
            uvs.push(x / (side - 1), y / (side - 1));
        }
    }
    const indices: number[] = [];
    for (let y = 0; y + 1 < side; y++) {
        for (let x = 0; x + 1 < side; x++) {
            const corner = y * side + x;
            indices.push(corner, corner + side, corner + 1, corner + 1, corner + side, corner + side + 1);
        }
    }
    const accessor = (type: 'VEC2' | 'VEC3' | 'VEC4', values: number[]) => document.createAccessor().setType(type).setBuffer(buffer).setArray(new Float32Array(values));
    const material = document
        .createMaterial('textured')
        .setBaseColorTexture(document.createTexture('pixels').setMimeType('image/png').setImage(new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4, 5])));
    const primitive = document
        .createPrimitive()
        .setMaterial(material)
        .setIndices(document.createAccessor().setType('SCALAR').setBuffer(buffer).setArray(new Uint32Array(indices)))
        .setAttribute('POSITION', accessor('VEC3', positions))
        .setAttribute('NORMAL', accessor('VEC3', normals))
        .setAttribute('TANGENT', accessor('VEC4', tangents))
        .setAttribute('TEXCOORD_0', accessor('VEC2', uvs));
    document.createScene().addChild(document.createNode('grid').setMesh(document.createMesh().addPrimitive(primitive)));
    document.createExtension(KHRMeshQuantization).setRequired(true);
    // FILTER, as `meshopt`'s default level writes them: the octahedral filter on normals and tangents.
    document.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
    const io = new NodeIO().registerExtensions([EXTMeshoptCompression, KHRMeshQuantization]).registerDependencies({ 'meshopt.encoder': MeshoptEncoder });
    return io.writeBinary(document);
}

describe('reencodeMeshoptWithCodecV1', () => {
    it('decodes to exactly the same data under KHR_meshopt_compression', async () => {
        const before = await meshoptGlb();
        const { glb: after, report } = await reencodeMeshoptWithCodecV1(before);
        const { json } = parse(after);
        expect(json.extensionsUsed).toContain('KHR_meshopt_compression');
        expect(json.extensionsUsed).not.toContain('EXT_meshopt_compression');
        expect(json.extensionsRequired).toContain('KHR_meshopt_compression');
        expect(report.vertexStreams).toBeGreaterThan(0);
        // Every view (vertex streams with their filters, the index stream, the image) reads back the same.
        expect(decodedViews(after, 'KHR_meshopt_compression')).toEqual(decodedViews(before, 'EXT_meshopt_compression'));
    });

    it('writes vertex streams in codec version 1 and leaves index streams and filters as they were', async () => {
        const before = parse(await meshoptGlb());
        const { glb } = await reencodeMeshoptWithCodecV1(await meshoptGlb());
        const after = parse(glb);
        const views = after.json.bufferViews as ViewJson[];
        const compressed = views.map((view) => view.extensions?.KHR_meshopt_compression).filter((meshopt) => meshopt !== undefined);
        expect(compressed.length).toBe((before.json.bufferViews as ViewJson[]).filter((view) => view.extensions?.EXT_meshopt_compression).length);
        for (const meshopt of compressed) {
            const header = after.bin[meshopt.byteOffset ?? 0];
            // meshoptimizer's stream headers: 0xa1 is vertex codec version 1; the index codecs keep their own.
            if (meshopt.mode === 'ATTRIBUTES') expect(header).toBe(0xa1);
            else expect(header).not.toBe(0xa1);
            expect((meshopt.byteOffset ?? 0) % 4).toBe(0);
        }
        expect(compressed.some((meshopt) => meshopt.filter === 'OCTAHEDRAL')).toBe(true);
        // The fallback buffer keeps its size and takes the new name.
        const fallback = after.json.buffers.find((buffer: { extensions?: Record<string, { fallback?: boolean }> }) => buffer.extensions?.KHR_meshopt_compression?.fallback);
        const oldFallback = before.json.buffers.find((buffer: { extensions?: Record<string, { fallback?: boolean }> }) => buffer.extensions?.EXT_meshopt_compression?.fallback);
        expect(fallback.byteLength).toBe(oldFallback.byteLength);
        // The GLB's own lengths agree with its chunks.
        expect(after.view.getUint32(8, true)).toBe(glb.byteLength);
        expect(after.json.buffers[0].byteLength).toBeLessThanOrEqual(after.bin.length);
    });

    it('returns a file without EXT_meshopt_compression unchanged', async () => {
        const document = new Document();
        document.createBuffer();
        document.createScene().addChild(document.createNode('empty'));
        const plain = await new NodeIO().writeBinary(document);
        const { glb, report } = await reencodeMeshoptWithCodecV1(plain);
        expect(glb).toBe(plain);
        expect(report.vertexStreams).toBe(0);
    });
});
