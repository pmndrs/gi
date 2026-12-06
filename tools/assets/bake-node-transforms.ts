/**
 * Bakes mesh nodes' transforms into their vertices, so that gltf-transform's
 * `join` can merge meshes without touching their tangents (issue #192).
 *
 * Why: `join` moves every primitive into one node's space, and to do that it
 * transforms vertices with `transformPrimitive`. In @gltf-transform/functions
 * 4.5.1 that function rotates tangents wrongly: `applyTangentMatrix` writes
 * the new x before it computes y and z from the old ones. Every node in
 * Intel's Sponza is rotated, so 62% of the curtains' tangents came out more
 * than 1° off (median 32°) and the normal maps lit the fabric from the wrong
 * side (#92, #188). Positions and normals come out right.
 *
 * A node at the identity gives `join` the identity matrix, and then the bug
 * can't change anything: the new x is the old x, and y and z don't read x.
 * So this bakes the transforms correctly first (positions by the full
 * matrix, normals by its inverse transpose, tangents by its upper 3 × 3, all
 * renormalized), and `join` is told to merge only nodes at the identity
 * (`isAtIdentity` as its filter).
 *
 * Only nodes whose geometry is their own are baked and joined; the others
 * keep their transforms and their own draws, because joining them would
 * store data again that is stored once now:
 * - vertex streams shared between primitives: a mesh `dedup` shares between
 *   nodes, or one stream drawn with two materials (`join` groups by
 *   material);
 * - triangle lists another node repeats (`repeatedTopologyNodes`). The
 *   source has copies of some ornaments and lamps, and curtains that share
 *   one layout (the same triangles and texture coordinates, hung in
 *   different shapes), each placed by its node's transform. The final
 *   `meshopt` step quantizes each mesh in its own box, after which its
 *   `dedup` stores their indices, texture coordinates and (for exact copies)
 *   positions once. Joined, every copy is stored again: joining every node
 *   made Sponza's copy 6.5 MB (9%) bigger; leaving these out costs 0.1 MB.
 *
 * It refuses, loudly, what Sponza doesn't need and a bake could get wrong:
 * run `flatten` first (so every mesh node hangs from the scene), and it
 * throws on mirrored nodes, instancing, skins, morph targets, animated nodes
 * and quantized positions, normals or tangents.
 */

import { createHash } from 'node:crypto';
import { Accessor, type Document, type mat4, type Node, type Property, PropertyType, type vec3 } from '@gltf-transform/core';

const IDENTITY: mat4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
/** The vertex attributes a transform moves. */
const MOVED_ATTRIBUTES = ['POSITION', 'NORMAL', 'TANGENT'];

export interface BakeResult {
    /** Mesh nodes whose transform went into their vertices. */
    bakedNodes: number;
    /** Mesh nodes that were already at the identity. */
    identityNodes: number;
    /** Mesh nodes left with their transform and out of the join: shared streams or repeated triangle lists (see the top). */
    keptNodes: number;
}

/** True when the node's transform is exactly the identity: the nodes `join` may merge after the bake. */
export function isAtIdentity(node: Node): boolean {
    return node.getMatrix().every((value, index) => value === IDENTITY[index]);
}

/** Bakes the transform of every mesh node whose geometry is its own into its vertices, and resets those nodes to the identity. */
export function bakeMeshNodeTransforms(document: Document): BakeResult {
    const result: BakeResult = { bakedNodes: 0, identityNodes: 0, keptNodes: 0 };
    const repeated = repeatedTopologyNodes(document);
    for (const node of document.getRoot().listNodes()) {
        if (!node.getMesh()) continue;
        if (isAtIdentity(node)) {
            result.identityNodes++;
            continue;
        }
        if (!hasOwnGeometry(node) || repeated.has(node)) {
            result.keptNodes++;
            continue;
        }
        checkBakeable(node);
        const matrix = node.getMatrix();
        for (const primitive of node.getMesh()!.listPrimitives()) {
            transformPositions(primitive.getAttribute('POSITION'), matrix);
            transformNormals(primitive.getAttribute('NORMAL'), matrix);
            transformTangents(primitive.getAttribute('TANGENT'), matrix);
        }
        node.setMatrix(IDENTITY);
        result.bakedNodes++;
    }
    return result;
}

/** How many properties of one type use this one. */
const usersOfType = (property: Property, type: PropertyType): number => property.listParents().filter((parent) => parent.propertyType === type).length;

/**
 * True when nothing else uses the node's mesh, its primitives, or their
 * positions, normals and tangents: neither another node nor another
 * primitive of the same mesh.
 */
function hasOwnGeometry(node: Node): boolean {
    const mesh = node.getMesh()!;
    if (usersOfType(mesh, PropertyType.NODE) > 1) return false;
    return mesh.listPrimitives().every((primitive) => {
        if (usersOfType(primitive, PropertyType.MESH) > 1) return false;
        return MOVED_ATTRIBUTES.every((semantic) => {
            const attribute = primitive.getAttribute(semantic);
            return !attribute || attribute.listParents().every((parent) => parent === primitive || parent.propertyType === PropertyType.ROOT);
        });
    });
}

/**
 * Mesh nodes whose triangle lists another mesh node repeats: the same
 * vertex count and indices in every primitive, whatever the positions.
 */
export function repeatedTopologyNodes(document: Document): Set<Node> {
    const nodesByTopology = new Map<string, Node[]>();
    for (const node of document.getRoot().listNodes()) {
        const mesh = node.getMesh();
        if (!mesh) continue;
        const hash = createHash('sha256');
        for (const primitive of mesh.listPrimitives()) {
            const indices = primitive.getIndices();
            hash.update(`primitive: ${primitive.getAttribute('POSITION')?.getCount() ?? 0} vertices, ${indices?.getCount() ?? 0} indices|`);
            hash.update(Uint32Array.from(indices?.getArray() ?? []));
        }
        const key = hash.digest('hex');
        nodesByTopology.set(key, [...(nodesByTopology.get(key) ?? []), node]);
    }
    return new Set([...nodesByTopology.values()].filter((nodes) => nodes.length > 1).flat());
}

/** Throws if baking this node's transform into its mesh would be wrong or would change something else. */
function checkBakeable(node: Node): void {
    const name = `node "${node.getName()}"`;
    // Its local matrix is only its world matrix when it hangs from the scene: run `flatten` first.
    if (node.getParentNode()) throw new Error(`${name} has a parent node; flatten the scene first`);
    // Child nodes would move with the reset.
    if (node.listChildren().length > 0) throw new Error(`${name} has children`);
    if (node.getSkin()) throw new Error(`${name} is skinned`);
    if (node.getExtension('EXT_mesh_gpu_instancing')) throw new Error(`${name} is instanced`);
    if (node.listParents().some((parent) => parent.propertyType === PropertyType.ANIMATION_CHANNEL)) throw new Error(`${name} is animated`);
    // A mirroring matrix would also need the tangents' handedness (w) flipped and the winding reversed.
    if (determinant3(node.getMatrix()) <= 0) throw new Error(`${name} mirrors or flattens its mesh`);
    for (const primitive of node.getMesh()!.listPrimitives()) {
        if (primitive.listTargets().length > 0) throw new Error(`${name} has morph targets`);
        for (const semantic of MOVED_ATTRIBUTES) {
            const attribute = primitive.getAttribute(semantic);
            if (attribute && attribute.getComponentType() !== Accessor.ComponentType.FLOAT) throw new Error(`${name}'s ${semantic} is quantized`);
        }
    }
}

/** Columns of the matrix's upper 3 × 3 (glTF matrices are column-major). */
function axes(matrix: mat4): [vec3, vec3, vec3] {
    return [
        [matrix[0], matrix[1], matrix[2]],
        [matrix[4], matrix[5], matrix[6]],
        [matrix[8], matrix[9], matrix[10]],
    ];
}

function cross(a: vec3, b: vec3): vec3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function determinant3(matrix: mat4): number {
    const [x, y, z] = axes(matrix);
    const yz = cross(y, z);
    return x[0] * yz[0] + x[1] * yz[1] + x[2] * yz[2];
}

/**
 * Overwrites the three floats at `start` with `a·u + b·v + c·w + offset`,
 * where (a, b, c) are those three floats (all read before any is written)
 * and u, v, w are `columns`; normalized to unit length if asked.
 */
function writeCombination(array: Float32Array, start: number, columns: [vec3, vec3, vec3], offset: vec3, normalize: boolean): void {
    const [a, b, c] = [array[start], array[start + 1], array[start + 2]];
    const result: vec3 = [0, 0, 0];
    for (let axis = 0; axis < 3; axis++) {
        result[axis] = a * columns[0][axis] + b * columns[1][axis] + c * columns[2][axis] + offset[axis];
    }
    const length = normalize ? Math.hypot(result[0], result[1], result[2]) : 1;
    // A zero-length normal or tangent stays zero rather than becoming NaN.
    const scale = length > 0 ? 1 / length : 0;
    array[start] = result[0] * scale;
    array[start + 1] = result[1] * scale;
    array[start + 2] = result[2] * scale;
}

/** p' = M · (p, 1). */
function transformPositions(attribute: Accessor | null, matrix: mat4): void {
    if (!attribute) return;
    const array = attribute.getArray() as Float32Array<ArrayBuffer>;
    const columns = axes(matrix);
    const translation: vec3 = [matrix[12], matrix[13], matrix[14]];
    for (let start = 0; start < array.length; start += 3) writeCombination(array, start, columns, translation, false);
    // Bounds (min/max) are recomputed by gltf-transform when the file is written.
    attribute.setArray(array);
}

/**
 * n' = normalize(A⁻ᵀ · n), so normals stay perpendicular to the surface under
 * non-uniform scale. For the upper 3 × 3 A with columns x, y, z, the inverse
 * is the rows (y × z, z × x, x × y) over det A, so A⁻ᵀ has those cross
 * products as its columns. The positive 1 / det drops out in the normalize.
 */
function transformNormals(attribute: Accessor | null, matrix: mat4): void {
    if (!attribute) return;
    const array = attribute.getArray() as Float32Array<ArrayBuffer>;
    const [x, y, z] = axes(matrix);
    const inverseTransposeColumns: [vec3, vec3, vec3] = [cross(y, z), cross(z, x), cross(x, y)];
    for (let start = 0; start < array.length; start += 3) writeCombination(array, start, inverseTransposeColumns, [0, 0, 0], true);
    attribute.setArray(array);
}

/**
 * t' = normalize(A · t.xyz), with w kept. A tangent runs along the surface,
 * like an edge, so it takes the matrix itself. w (the bitangent's sign, ±1)
 * keeps its value because a matrix with a positive determinant doesn't
 * mirror the tangent frame. The old x, y and z are all read before any is
 * written, which is the step 4.5.1's `applyTangentMatrix` gets wrong.
 */
function transformTangents(attribute: Accessor | null, matrix: mat4): void {
    if (!attribute) return;
    const array = attribute.getArray() as Float32Array<ArrayBuffer>;
    const columns = axes(matrix);
    for (let start = 0; start < array.length; start += 4) writeCombination(array, start, columns, [0, 0, 0], true);
    attribute.setArray(array);
}
