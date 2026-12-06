import { Document, type Primitive } from '@gltf-transform/core';
import { MeshoptSimplifier } from 'meshoptimizer';
import { beforeAll, describe, expect, it } from 'vitest';
import { type AttributeAwareSimplifyOptions, seamVertices, simplifyWithAttributes } from './simplify-with-attributes.ts';
import { removedVertexDeviations, type SurfaceVertices } from './surface-deviation.ts';

beforeAll(async () => {
    await MeshoptSimplifier.ready;
});

const OPTIONS: AttributeAwareSimplifyOptions = {
    maxDistance: 0.001,
    normalToleranceDegrees: 1,
    tangentToleranceDegrees: 1,
    texcoordToleranceTexels: 1,
    textureSize: 1024,
    colorTolerance: 0.01,
    maxPasses: 8,
    attributeWeightScale: 1,
};

/**
 * A square grid of `cells` × `cells` quads, 1 m a side, in the xy plane,
 * with texture coordinates running 0-1 across it, raised by `height(x, y)`
 * along z (normals follow the raised surface). With `seamAtColumn`, the
 * vertices of that column are doubled and the right half's texture
 * coordinates are shifted by 0.5, as at a UV seam.
 */
function grid(cells: number, height: (x: number, y: number) => number = () => 0, seamAtColumn?: number) {
    const positions: number[] = [];
    const normals: number[] = [];
    const tangents: number[] = [];
    const texcoords: number[] = [];
    const indices: number[] = [];
    const vertexAt = new Map<string, number>();
    const addVertex = (column: number, row: number, rightOfSeam: boolean): number => {
        const key = `${column},${row},${rightOfSeam}`;
        if (vertexAt.has(key)) return vertexAt.get(key)!;
        const x = column / cells;
        const y = row / cells;
        const step = 1e-4;
        const slopeX = (height(x + step, y) - height(x - step, y)) / (2 * step);
        const slopeY = (height(x, y + step) - height(x, y - step)) / (2 * step);
        const normalLength = Math.hypot(slopeX, slopeY, 1);
        const tangentLength = Math.hypot(1, slopeX);
        positions.push(x, y, height(x, y));
        normals.push(-slopeX / normalLength, -slopeY / normalLength, 1 / normalLength);
        tangents.push(1 / tangentLength, 0, slopeX / tangentLength, 1);
        texcoords.push(rightOfSeam ? x + 0.5 : x, y);
        vertexAt.set(key, positions.length / 3 - 1);
        return positions.length / 3 - 1;
    };
    for (let row = 0; row < cells; row++) {
        for (let column = 0; column < cells; column++) {
            // A quad right of the seam column takes that column's right-hand copies.
            const right = seamAtColumn !== undefined && column >= seamAtColumn;
            const corner = (c: number, r: number) => addVertex(c, r, right && c >= seamAtColumn!);
            const a = corner(column, row);
            const b = corner(column + 1, row);
            const c = corner(column + 1, row + 1);
            const d = corner(column, row + 1);
            indices.push(a, b, c, a, c, d);
        }
    }
    const document = new Document();
    const buffer = document.createBuffer();
    const accessor = (type: 'VEC2' | 'VEC3' | 'VEC4', array: Float32Array<ArrayBuffer>) => document.createAccessor().setType(type).setBuffer(buffer).setArray(array);
    const primitive = document
        .createPrimitive()
        .setAttribute('POSITION', accessor('VEC3', new Float32Array(positions)))
        .setAttribute('NORMAL', accessor('VEC3', new Float32Array(normals)))
        .setAttribute('TANGENT', accessor('VEC4', new Float32Array(tangents)))
        .setAttribute('TEXCOORD_0', accessor('VEC2', new Float32Array(texcoords)))
        .setIndices(document.createAccessor().setType('SCALAR').setBuffer(buffer).setArray(new Uint32Array(indices)));
    const node = document.createNode('grid').setMesh(document.createMesh().addPrimitive(primitive));
    document.createScene().addChild(node);
    return { document, node, primitive };
}

const triangleCount = (primitive: Primitive): number => primitive.getIndices()!.getCount() / 3;
const vertexKeys = (primitive: Primitive): Set<string> => {
    const keys = new Set<string>();
    const position = primitive.getAttribute('POSITION')!;
    const texcoord = primitive.getAttribute('TEXCOORD_0')!;
    for (let vertex = 0; vertex < position.getCount(); vertex++) {
        const values: number[] = [...position.getElement(vertex, []), ...texcoord.getElement(vertex, [])];
        keys.add(values.map((value) => value.toFixed(5)).join(','));
    }
    return keys;
};

describe('simplifyWithAttributes', () => {
    it('removes every inner vertex of a flat, evenly mapped grid and keeps its border', () => {
        const { document, primitive } = grid(8);
        const result = simplifyWithAttributes(document, OPTIONS);
        expect(result).toMatchObject({ simplifiedPrimitives: 1, skippedPrimitives: 0, trianglesBefore: 128, verticesBefore: 81, overTolerance: 0 });
        // Only the 32 border vertices are left: nothing inside the square needs a vertex.
        expect(result.verticesAfter).toBe(32);
        expect(triangleCount(primitive)).toBe(result.trianglesAfter);
        expect(result.trianglesAfter).toBeLessThan(128);
    });

    it('keeps the vertices a curved surface needs, where position-only simplification bends its normals', () => {
        // A bump 5 cm high over the 1 m grid: its normals lean by up to 9°.
        const bump = (x: number, y: number) => 0.05 * Math.sin(Math.PI * x) * Math.sin(Math.PI * y);
        const { document } = grid(24, bump);
        const result = simplifyWithAttributes(document, OPTIONS);
        expect(result.overTolerance).toBe(0);
        expect(result.trianglesAfter).toBeLessThan(result.trianglesBefore);

        // meshoptimizer's plain `simplify` (what gltf-transform's `simplify` runs) at the same 1 mm cap goes further,
        // and leaves removed vertices whose normals are over 1° off on the surface it makes.
        const source = grid(24, bump).primitive;
        const sourceIndices = source.getIndices()!.getArray() as Uint32Array;
        const sourceSurface: SurfaceVertices = {
            positions: source.getAttribute('POSITION')!.getArray() as Float32Array,
            normals: source.getAttribute('NORMAL')!.getArray() as Float32Array,
            tangents: source.getAttribute('TANGENT')!.getArray() as Float32Array,
            texcoords: [source.getAttribute('TEXCOORD_0')!.getArray() as Float32Array],
            colors: null,
            colorSize: 0,
        };
        const [positionOnly] = MeshoptSimplifier.simplify(sourceIndices, sourceSurface.positions, 3, 0, OPTIONS.maxDistance, ['LockBorder', 'ErrorAbsolute']);
        expect(positionOnly.length / 3).toBeLessThan(result.trianglesAfter);
        const { shares } = removedVertexDeviations(sourceSurface, sourceIndices, positionOnly, OPTIONS);
        expect(Math.max(...shares)).toBeGreaterThan(1);
    });

    it('keeps both sides of a UV seam where they were', () => {
        const { document, primitive } = grid(8, () => 0, 4);
        const before = vertexKeys(primitive);
        simplifyWithAttributes(document, OPTIONS);
        const after = vertexKeys(primitive);
        // Each of the seam column's 9 points exists twice, once per side, before and after.
        for (let row = 0; row <= 8; row++) {
            for (const u of [0.5, 1.0]) {
                const key = [0.5, row / 8, 0, u, row / 8].map((value) => value.toFixed(5)).join(',');
                expect(before.has(key)).toBe(true);
                expect(after.has(key)).toBe(true);
            }
        }
    });

    it('leaves meshes under a node that is not at the identity alone', () => {
        const { document, node, primitive } = grid(8);
        node.setTranslation([1, 0, 0]);
        const result = simplifyWithAttributes(document, OPTIONS);
        expect(result).toMatchObject({ simplifiedPrimitives: 0, skippedPrimitives: 1 });
        expect(triangleCount(primitive)).toBe(128);
    });

    it('refuses a primitive with an attribute it cannot weigh', () => {
        const { document, primitive } = grid(2);
        primitive.setAttribute('_CUSTOM', document.createAccessor().setType('SCALAR').setArray(new Float32Array(9)));
        expect(() => simplifyWithAttributes(document, OPTIONS)).toThrow(/_CUSTOM/);
    });
});

describe('seamVertices', () => {
    it('locks exactly the vertices that share a position', () => {
        const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0]);
        expect(Array.from(seamVertices(positions))).toEqual([1, 0, 1, 0]);
    });
});

describe('removedVertexDeviations', () => {
    /** A square of 4 triangles around a centre vertex raised by `height`, all with an upward normal and an even mapping. */
    function tent(height: number): SurfaceVertices {
        return {
            positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.5, 0.5, height]),
            normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
            tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
            texcoords: [new Float32Array([0, 0, 1, 0, 1, 1, 0, 1, 0.5, 0.5])],
            colors: null,
            colorSize: 0,
        };
    }
    const fan = new Uint32Array([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4]);
    const twoTriangles = new Uint32Array([0, 1, 2, 0, 2, 3]);

    it('scores a removed vertex by its distance from the simplified surface', () => {
        const { vertices, shares } = removedVertexDeviations(tent(0.0005), fan, twoTriangles, OPTIONS);
        expect(Array.from(vertices)).toEqual([4]);
        expect(shares[0]).toBeCloseTo(0.5, 3);
    });

    it('scores a vertex beyond the distance tolerance as off the surface', () => {
        const { shares } = removedVertexDeviations(tent(0.01), fan, twoTriangles, OPTIONS);
        expect(shares[0]).toBe(Infinity);
    });

    it('scores a removed vertex by its texture coordinate, in texels', () => {
        const surface = tent(0);
        // The centre's coordinate is 2 texels off the even mapping the two triangles give it.
        surface.texcoords[0][8] += 2 / 1024;
        const { shares } = removedVertexDeviations(surface, fan, twoTriangles, OPTIONS);
        expect(shares[0]).toBeCloseTo(2, 3);
    });

    it('scores a flipped tangent handedness as never allowed', () => {
        const surface = tent(0);
        surface.tangents![4 * 4 + 3] = -1;
        const { shares } = removedVertexDeviations(surface, fan, twoTriangles, OPTIONS);
        expect(shares[0]).toBe(Infinity);
    });
});
