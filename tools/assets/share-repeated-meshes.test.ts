import { Document, type mat4 } from '@gltf-transform/core';
import { describe, expect, it } from 'vitest';
import { fitSimilarity, shareRepeatedMeshes } from './share-repeated-meshes.ts';

const TOLERANCE = { maxPositionError: 1e-4, maxDirectionErrorDegrees: 1 };
/** A small non-planar shape (a tetrahedron's corners), so the fit is determined. */
const SHAPE = [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3];
const NORMALS = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
const TANGENTS = [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1];

/** Quarter turn about y, then a move: x → −z, z → x. */
function turnAndMove(points: number[], move: number[]): number[] {
    const out: number[] = [];
    for (let index = 0; index < points.length; index += 3) out.push(points[index + 2] + move[0], points[index + 1] + move[1], -points[index] + move[2]);
    return out;
}

/** Each copy is its own node and mesh, at the identity, with its vertices already placed (as Sponza's source stores them). */
function sceneOfCopies(copies: { positions: number[]; normals: number[]; tangents: number[] }[]) {
    const document = new Document();
    const buffer = document.createBuffer();
    const material = document.createMaterial('stone');
    const scene = document.createScene();
    const accessor = (type: 'VEC3' | 'VEC4' | 'VEC2' | 'SCALAR', values: number[], kind: 'float' | 'uint' = 'float') =>
        document
            .createAccessor()
            .setType(type)
            .setBuffer(buffer)
            .setArray(kind === 'uint' ? new Uint16Array(values) : new Float32Array(values));
    copies.forEach((copy, index) => {
        const primitive = document
            .createPrimitive()
            .setMaterial(material)
            .setIndices(accessor('SCALAR', [0, 1, 2, 0, 2, 3], 'uint'))
            .setAttribute('POSITION', accessor('VEC3', copy.positions))
            .setAttribute('NORMAL', accessor('VEC3', copy.normals))
            .setAttribute('TANGENT', accessor('VEC4', copy.tangents))
            .setAttribute('TEXCOORD_0', accessor('VEC2', [0, 0, 1, 0, 1, 1, 0, 1]));
        scene.addChild(document.createNode(`copy_${index}`).setMesh(document.createMesh().addPrimitive(primitive)));
    });
    return { document, scene };
}

const turnedNormals = turnAndMove(NORMALS, [0, 0, 0]);
const turnedTangents = [0, 0, -1, 1, 0, 0, -1, 1, 0, 0, -1, 1, 0, 0, -1, 1];

describe('fitSimilarity', () => {
    it('recovers a turn, a uniform scale and a move', () => {
        const from = new Float64Array(SHAPE);
        const to = new Float64Array(turnAndMove(SHAPE, [5, 6, 7]).map((value, index) => value * 2 + [1, 2, 3][index % 3]));
        const fit = fitSimilarity(from, to)!;
        expect(fit.scale).toBeCloseTo(2, 9);
        // The rotation's first column is where x goes: −z.
        [0, 0, -1].forEach((value, axis) => expect(fit.rotation[axis]).toBeCloseTo(value, 9));
    });
});

describe('shareRepeatedMeshes', () => {
    it('keeps one copy of a turned and moved repeat and places a node where each copy was', () => {
        const { document } = sceneOfCopies([
            { positions: SHAPE, normals: NORMALS, tangents: TANGENTS },
            { positions: turnAndMove(SHAPE, [10, 0, 0]), normals: turnedNormals, tangents: turnedTangents },
        ]);
        const result = shareRepeatedMeshes(document, TOLERANCE);
        expect(result.shapes).toEqual([{ material: 'stone', nodes: ['copy_0', 'copy_1'], vertexCount: 4 }]);
        expect(result.removedPrimitives).toBe(1);
        const sharing = document.getRoot().listNodes().filter((node) => node.getName().endsWith('/stone'));
        expect(sharing).toHaveLength(2);
        expect(sharing[0].getMesh()).toBe(sharing[1].getMesh());
        // The second node's matrix puts the kept vertex (1, 0, 0) where the copy had it: (0, 0, −1) + (10, 0, 0).
        const matrix: mat4 = sharing[1].getMatrix();
        const placed = [0, 1, 2].map((axis) => matrix[axis] * 1 + matrix[12 + axis]);
        placed.forEach((value, axis) => expect(value).toBeCloseTo([10, 0, -1][axis], 6));
    });

    it('leaves a copy whose tangents differ from the turned first (the source tangents must stay as they are)', () => {
        const { document } = sceneOfCopies([
            { positions: SHAPE, normals: NORMALS, tangents: TANGENTS },
            // The same shape turned, but with its tangents left unturned, as some of Sponza's lamps have.
            { positions: turnAndMove(SHAPE, [10, 0, 0]), normals: turnedNormals, tangents: TANGENTS },
        ]);
        expect(shareRepeatedMeshes(document, TOLERANCE).shapes).toEqual([]);
    });

    it('leaves a mirrored copy', () => {
        const mirrored = SHAPE.map((value, index) => (index % 3 === 0 ? -value : value));
        const { document } = sceneOfCopies([
            { positions: SHAPE, normals: NORMALS, tangents: TANGENTS },
            { positions: mirrored, normals: NORMALS, tangents: TANGENTS },
        ]);
        expect(shareRepeatedMeshes(document, TOLERANCE).shapes).toEqual([]);
    });
});
