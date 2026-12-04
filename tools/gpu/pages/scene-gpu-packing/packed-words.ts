/**
 * Helpers the two packing pages share (`scene-gpu-packing`,
 * `scene-gpu-packing-fallbacks`): reading a mesh's packed words back from the
 * scene copy's vertex buffer, and comparing two packings of one mesh.
 *
 * Every packed word is an integer, but the octahedral normals come from
 * floats: the GPU kernel encodes them in f32 and the CPU packer in f64, so
 * the two may round a component to neighbouring snorm16 steps. Everything
 * else (indices, positions and uvs copied bit for bit, material slots) must
 * match exactly.
 */

import { NONE } from '../../../../packages/core/src/platform/scene/layout.ts';
import type { MeshLayout } from '../../../../packages/core/src/platform/scene/mesh-packing.ts';

/** The signed snorm16 halves of an octahedral word. */
function halves(word: number): [number, number] {
    const toSigned = (bits: number) => (bits >= 0x8000 ? bits - 0x10000 : bits);
    return [toSigned(word & 0xffff), toSigned(word >>> 16)];
}

/** Steps between two octahedral words: the larger difference of their two components. */
export function octahedralSteps(a: number, b: number): number {
    const [au, av] = halves(a);
    const [bu, bv] = halves(b);
    return Math.max(Math.abs(au - bu), Math.abs(av - bv));
}

/** `words` words of a buffer from word `firstWord`, copied to a mappable buffer and read. */
export async function readWords(device: GPUDevice, buffer: GPUBuffer, words: number, firstWord = 0): Promise<Uint32Array> {
    const readable = device.createBuffer({ label: 'packed words readback', size: words * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, firstWord * 4, readable, 0, words * 4);
    device.queue.submit([encoder.finish()]);
    await readable.mapAsync(GPUMapMode.READ);
    const result = new Uint32Array(readable.getMappedRange().slice(0));
    readable.destroy();
    return result;
}

export interface PackedComparison {
    /** Words other than normals that differ. */
    readonly wrongWords: number;
    /** The first of them, described, or null. */
    readonly firstWrong: string | null;
    readonly normals: number;
    /** Normals not equal in both packings (within the tolerance or not). */
    readonly normalsDiffering: number;
    readonly worstNormalSteps: number;
}

/**
 * Compares one mesh's packed words from two packings with the same layout:
 * every word exactly, except the normals, which are only counted here (the
 * caller judges `worstNormalSteps` against its tolerance).
 */
export function comparePackedWords(layout: MeshLayout, actual: Uint32Array, expected: Uint32Array): PackedComparison {
    const normalsStart = layout.offsets.normals;
    const normalsEnd = normalsStart === NONE ? NONE : normalsStart + layout.vertexCount;
    let wrongWords = actual.length === expected.length ? 0 : Math.abs(actual.length - expected.length);
    let firstWrong: string | null = wrongWords === 0 ? null : `${actual.length} words against ${expected.length}`;
    let normalsDiffering = 0;
    let worstNormalSteps = 0;
    const words = Math.min(actual.length, expected.length);
    for (let word = 0; word < words; word++) {
        if (normalsStart !== NONE && word >= normalsStart && word < normalsEnd) {
            const steps = octahedralSteps(actual[word], expected[word]);
            if (steps > 0) normalsDiffering++;
            worstNormalSteps = Math.max(worstNormalSteps, steps);
        } else if (actual[word] !== expected[word]) {
            wrongWords++;
            firstWrong ??= `word ${word} of ${expected.length}: ${actual[word].toString(16)} against ${expected[word].toString(16)}`;
        }
    }
    return { wrongWords, firstWrong, normals: normalsStart === NONE ? 0 : layout.vertexCount, normalsDiffering, worstNormalSteps };
}
