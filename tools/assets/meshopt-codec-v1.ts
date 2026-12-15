/**
 * Re-encodes a `.glb`'s `EXT_meshopt_compression` vertex streams with
 * meshoptimizer's version 1 vertex codec and relabels them
 * `KHR_meshopt_compression` (issue #192).
 *
 * Why: gltf-transform 4.5.1's `meshopt` writes only the EXT extension, whose
 * vertex streams must use codec version 0. The KHR extension (a Khronos
 * release candidate, read by three r187's GLTFLoader with the MeshoptDecoder
 * it ships) allows version 1, which packs the same bytes tighter. The data a
 * decoder returns is byte-for-byte what it returned before, so nothing about
 * the mesh changes: positions, normals, tangents, texture coordinates and
 * indices all decode to the same values.
 *
 * What changes and what doesn't:
 * - Each `ATTRIBUTES` stream is decoded without its filter (the filter is a
 *   decode-time step, so the stored, filtered form is what gets re-encoded)
 *   and encoded again with version 1 at the encoder's highest level. Its
 *   filter name stays on the buffer view, so the loader applies it as before.
 * - `TRIANGLES` and `INDICES` streams are copied as they are: the index
 *   codecs have no version 1.
 * - Every other byte range in the binary chunk (the images) is copied as is.
 *   Ranges are laid out again in their original order, each at a 4-byte
 *   boundary.
 * - The fallback buffer (the one with no data, sized for the uncompressed
 *   views) keeps its size; only its extension's name changes.
 */

import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';

const EXT_NAME = 'EXT_meshopt_compression';
const KHR_NAME = 'KHR_meshopt_compression';
/** meshoptimizer's highest encoding level: slower to encode, same decoder. */
const VERTEX_CODEC_LEVEL = 3;
const VERTEX_CODEC_VERSION = 1;

const GLB_MAGIC = 0x46546c67; // 'glTF'
const CHUNK_JSON = 0x4e4f534a; // 'JSON'
const CHUNK_BIN = 0x004e4942; // 'BIN\0'

interface MeshoptView {
    buffer: number;
    byteOffset?: number;
    byteLength: number;
    byteStride: number;
    count: number;
    mode: 'ATTRIBUTES' | 'TRIANGLES' | 'INDICES';
    filter?: string;
}
interface BufferViewJson {
    buffer: number;
    byteOffset?: number;
    byteLength: number;
    extensions?: Record<string, unknown>;
}
interface GltfJson {
    buffers: Array<{ byteLength: number; uri?: string; extensions?: Record<string, unknown> }>;
    bufferViews: BufferViewJson[];
    extensionsUsed?: string[];
    extensionsRequired?: string[];
}

/** What the re-encode did, for the build log. */
export interface CodecV1Report {
    /** Vertex streams re-encoded. */
    readonly vertexStreams: number;
    /** Their compressed size before and after, in bytes. */
    readonly vertexBytesBefore: number;
    readonly vertexBytesAfter: number;
}

/** The GLB's JSON and binary chunk (empty when it has none). */
function readGlb(glb: Uint8Array): { json: GltfJson; bin: Uint8Array } {
    const view = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
    if (view.getUint32(0, true) !== GLB_MAGIC || view.getUint32(4, true) !== 2) throw new Error('not a glTF 2.0 .glb');
    const jsonLength = view.getUint32(12, true);
    if (view.getUint32(16, true) !== CHUNK_JSON) throw new Error('.glb: the first chunk is not JSON');
    const json = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + jsonLength))) as GltfJson;
    const binHeader = 20 + jsonLength;
    if (binHeader >= glb.byteLength) return { json, bin: new Uint8Array(0) };
    const binLength = view.getUint32(binHeader, true);
    if (view.getUint32(binHeader + 4, true) !== CHUNK_BIN) throw new Error('.glb: the second chunk is not BIN');
    return { json, bin: glb.subarray(binHeader + 8, binHeader + 8 + binLength) };
}

const alignTo4 = (length: number): number => (length + 3) & ~3;

/** Packs JSON and a binary chunk into a `.glb`, padding the JSON with spaces and the binary with zeros, as the format asks. */
function writeGlb(json: GltfJson, bin: Uint8Array): Uint8Array {
    const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
    const jsonLength = alignTo4(jsonBytes.length);
    const binLength = alignTo4(bin.length);
    const glb = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
    const view = new DataView(glb.buffer);
    view.setUint32(0, GLB_MAGIC, true);
    view.setUint32(4, 2, true);
    view.setUint32(8, glb.length, true);
    view.setUint32(12, jsonLength, true);
    view.setUint32(16, CHUNK_JSON, true);
    glb.set(jsonBytes, 20);
    glb.fill(0x20, 20 + jsonBytes.length, 20 + jsonLength);
    view.setUint32(20 + jsonLength, binLength, true);
    view.setUint32(24 + jsonLength, CHUNK_BIN, true);
    glb.set(bin, 28 + jsonLength);
    return glb;
}

/** Re-encodes one stored stream: vertex streams with codec version 1, index streams as they were. */
function reencode(stored: Uint8Array, meshopt: MeshoptView): Uint8Array {
    if (meshopt.mode !== 'ATTRIBUTES') return stored;
    const decoded = new Uint8Array(meshopt.count * meshopt.byteStride);
    // No filter here: the filtered values are what's stored, and the loader still applies the filter.
    MeshoptDecoder.decodeGltfBuffer(decoded, meshopt.count, meshopt.byteStride, stored, meshopt.mode);
    return MeshoptEncoder.encodeVertexBufferLevel(decoded, meshopt.count, meshopt.byteStride, VERTEX_CODEC_LEVEL, VERTEX_CODEC_VERSION);
}

/**
 * Returns the `.glb` with its meshopt vertex streams in codec version 1 under
 * `KHR_meshopt_compression`. A file without `EXT_meshopt_compression` comes
 * back unchanged. Throws on layouts it doesn't expect (data in an external
 * buffer), rather than writing a file that might not load.
 */
export async function reencodeMeshoptWithCodecV1(glb: Uint8Array): Promise<{ glb: Uint8Array; report: CodecV1Report }> {
    await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
    const { json, bin } = readGlb(glb);
    const report = { vertexStreams: 0, vertexBytesBefore: 0, vertexBytesAfter: 0 };
    if (!json.extensionsUsed?.includes(EXT_NAME)) return { glb, report };
    if (json.extensionsUsed.includes(KHR_NAME)) throw new Error(`.glb already uses ${KHR_NAME}`);

    // Every byte range of the binary chunk (buffer 0): the plain views (the images) and the compressed streams.
    // Each gets a slot that receives its new offset, so ranges can be laid out again in their original order.
    interface Range {
        start: number;
        bytes: Uint8Array;
        setOffset: (offset: number) => void;
    }
    const ranges: Range[] = [];
    for (const bufferView of json.bufferViews) {
        const meshopt = bufferView.extensions?.[EXT_NAME] as MeshoptView | undefined;
        if (meshopt) {
            if (meshopt.buffer !== 0 || json.buffers[0].uri !== undefined) throw new Error('meshopt data outside the .glb binary chunk');
            const start = meshopt.byteOffset ?? 0;
            const stored = bin.subarray(start, start + meshopt.byteLength);
            const bytes = reencode(stored, meshopt);
            if (meshopt.mode === 'ATTRIBUTES') {
                report.vertexStreams++;
                report.vertexBytesBefore += stored.length;
                report.vertexBytesAfter += bytes.length;
            }
            const relabelled: MeshoptView = { ...meshopt, byteLength: bytes.length };
            delete bufferView.extensions![EXT_NAME];
            bufferView.extensions![KHR_NAME] = relabelled;
            ranges.push({ start, bytes, setOffset: (offset) => (relabelled.byteOffset = offset) });
        } else if (bufferView.buffer === 0) {
            const start = bufferView.byteOffset ?? 0;
            ranges.push({ start, bytes: bin.subarray(start, start + bufferView.byteLength), setOffset: (offset) => (bufferView.byteOffset = offset) });
        }
    }

    ranges.sort((a, b) => a.start - b.start);
    let length = 0;
    for (const range of ranges) length = alignTo4(length) + range.bytes.length;
    const newBin = new Uint8Array(alignTo4(length));
    let offset = 0;
    for (const range of ranges) {
        offset = alignTo4(offset);
        newBin.set(range.bytes, offset);
        range.setOffset(offset);
        offset += range.bytes.length;
    }
    json.buffers[0].byteLength = newBin.length;

    // The fallback buffer and the lists of extensions take the new name.
    for (const buffer of json.buffers) {
        if (buffer.extensions?.[EXT_NAME] === undefined) continue;
        buffer.extensions[KHR_NAME] = buffer.extensions[EXT_NAME];
        delete buffer.extensions[EXT_NAME];
    }
    const rename = (names: string[] | undefined): string[] | undefined => names?.map((name) => (name === EXT_NAME ? KHR_NAME : name));
    json.extensionsUsed = rename(json.extensionsUsed);
    if (json.extensionsRequired) json.extensionsRequired = rename(json.extensionsRequired);
    return { glb: writeGlb(json, newBin), report };
}
