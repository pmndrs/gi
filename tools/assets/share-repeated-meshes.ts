/**
 * Finds primitives that repeat one shape under different transforms and
 * stores each shape once, drawn by one node per copy (issue #192).
 *
 * Why: Sponza's source stores its repeated doors, lamps, column heads and
 * curtain rods as separate copies, each with its own vertices, already
 * placed (moved and turned) in their node's space. `dedup` can't see that
 * they are the same, since their numbers differ, and joining them stores
 * every copy again. Here each group of copies keeps one primitive (the
 * first's), in a mesh of its own, and every copy becomes a node with that
 * mesh and the transform that puts it where the copy was. three's
 * GLTFLoader gives each such node its own `Mesh` sharing one
 * `BufferGeometry`, and gi's three adapter keeps one platform mesh per
 * geometry with one instance per `Mesh`, so the copies are stored once on
 * disk, on the GPU and in GI's scene.
 *
 * Why separate nodes and not `EXT_mesh_gpu_instancing`: three r187's
 * WebGPU renderer turns an `InstancedMesh`'s positions and normals by the
 * instance matrix but not its tangents (`transformInstance` in
 * nodes/accessors/Instance.js), so a normal-mapped copy that is turned
 * relative to the first would be lit from the wrong side.
 *
 * Two primitives count as copies when they have the same material, mode,
 * triangle list and every attribute except positions, normals and tangents
 * bit for bit, and one similarity transform (turn, uniform scale and move,
 * never a mirror) takes the first's world-space positions onto the other's
 * within `maxPositionError`, and its normals and tangents within
 * `maxDirectionErrorDegrees`, with the same handedness. The transform is
 * fitted to every vertex (Horn's quaternion method), so a copy is only
 * replaced when the whole of it matches.
 *
 * Not used by sponza-web.ts: on Sponza, the copies that match this closely
 * save 1.34 MB for 155 more draws, under #192's 3 MiB stop line (most
 * repeats' source tangents differ copy to copy; the numbers are in
 * progress/2026-12-07-issue-192-instancing-rejected.md). It stays on this
 * branch for reference.
 *
 * Run it after `flatten` and before the join: the new nodes hang from the
 * scene, and since their mesh is shared, bakeMeshNodeTransforms keeps them
 * out of the join. Primitives left without a mesh's other primitives leave
 * an empty mesh behind; `prune` removes it.
 */

import { type Accessor, type Document, type Node, type Primitive, PropertyType, type Scene, type mat4 } from '@gltf-transform/core';

export interface RepeatTolerance {
    /** Largest distance, in the scene's units (metres), between a copy's vertex and the shared shape's. */
    maxPositionError: number;
    /** Largest angle between a copy's normal or tangent and the shared shape's, in degrees. */
    maxDirectionErrorDegrees: number;
}

export interface SharedShape {
    /** The material's name. */
    material: string;
    /** The nodes of the copies, the first one's (whose vertices are kept) first. */
    nodes: string[];
    vertexCount: number;
}

export interface ShareResult {
    shapes: SharedShape[];
    /** Primitives removed because another copy's vertices now draw them. */
    removedPrimitives: number;
    /** Worst fit among the copies taken, for the log. */
    worstPositionError: number;
    worstDirectionErrorDegrees: number;
}

/** Attributes a transform moves: compared after the fit, not bit for bit. */
const MOVED_ATTRIBUTES = new Set(['POSITION', 'NORMAL', 'TANGENT']);

interface Candidate {
    node: Node;
    primitive: Primitive;
    /** World-space positions, normals and tangents (xyz, with w kept apart), in double precision. */
    positions: Float64Array;
    normals: Float64Array | null;
    tangents: Float64Array | null;
    handedness: Float32Array | null;
}

/** A similarity transform: p' = scale · R · p + translation, R a unit quaternion's rotation, as a column-major 3 × 3. */
interface Similarity {
    rotation: Float64Array;
    scale: number;
    translation: [number, number, number];
}

/** Shares every group of repeated primitives found in the document's mesh nodes (see the top). */
export function shareRepeatedMeshes(document: Document, tolerance: RepeatTolerance): ShareResult {
    const result: ShareResult = { shapes: [], removedPrimitives: 0, worstPositionError: 0, worstDirectionErrorDegrees: 0 };
    const scene = document.getRoot().listScenes()[0];
    const groups = groupByUnmovedData(listCandidates(document));
    for (const group of groups.values()) {
        let unmatched = group;
        while (unmatched.length > 1) {
            const [first, ...rest] = unmatched;
            const copies: { candidate: Candidate; fit: Similarity }[] = [];
            const left: Candidate[] = [];
            for (const candidate of rest) {
                const fit = fitSimilarity(first.positions, candidate.positions);
                const error = fit && measureFit(first, candidate, fit);
                if (fit && error && error.position <= tolerance.maxPositionError && error.directionDegrees <= tolerance.maxDirectionErrorDegrees) {
                    copies.push({ candidate, fit });
                    result.worstPositionError = Math.max(result.worstPositionError, error.position);
                    result.worstDirectionErrorDegrees = Math.max(result.worstDirectionErrorDegrees, error.directionDegrees);
                } else {
                    left.push(candidate);
                }
            }
            if (copies.length > 0) {
                result.shapes.push(shareShape(document, scene, first, copies));
                result.removedPrimitives += copies.length;
            }
            unmatched = left;
        }
    }
    return result;
}

/** One candidate per primitive of a mesh node, when the node and the primitive are its mesh's only users (shared ones stay as they are). */
function listCandidates(document: Document): Candidate[] {
    const candidates: Candidate[] = [];
    for (const node of document.getRoot().listNodes()) {
        const mesh = node.getMesh();
        if (!mesh || usersOfType(mesh, PropertyType.NODE) > 1) continue;
        // Instancing, skins and morph targets would all need more than one matrix to describe the copy.
        if (node.getExtension('EXT_mesh_gpu_instancing') || node.getSkin()) continue;
        const matrix = node.getWorldMatrix();
        if (determinant3(matrix) <= 0) continue;
        for (const primitive of mesh.listPrimitives()) {
            if (usersOfType(primitive, PropertyType.MESH) > 1 || primitive.listTargets().length > 0) continue;
            const position = primitive.getAttribute('POSITION');
            if (!position) continue;
            const normal = primitive.getAttribute('NORMAL');
            const tangent = primitive.getAttribute('TANGENT');
            candidates.push({
                node,
                primitive,
                positions: transformPoints(position, matrix),
                normals: normal && transformNormals(normal, matrix),
                tangents: tangent && transformTangents(tangent, matrix),
                handedness: tangent && handednessOf(tangent),
            });
        }
    }
    return candidates;
}

/** Groups candidates whose material, mode, indices and unmoved attributes are the same, bit for bit. */
function groupByUnmovedData(candidates: Candidate[]): Map<string, Candidate[]> {
    const groups = new Map<string, Candidate[]>();
    for (const candidate of candidates) {
        const { primitive } = candidate;
        const material = primitive.getMaterial();
        const parts = [
            material ? String(objectNumber(material)) : 'none',
            primitive.getMode(),
            primitive.getAttribute('POSITION')!.getCount(),
            accessorKey(primitive.getIndices()),
            ...[...primitive.listSemantics()].sort().map((semantic) => `${semantic}:${MOVED_ATTRIBUTES.has(semantic) ? primitive.getAttribute(semantic)!.getType() : accessorKey(primitive.getAttribute(semantic))}`),
        ];
        const key = parts.join('|');
        groups.set(key, [...(groups.get(key) ?? []), candidate]);
    }
    return groups;
}

// Materials are compared by identity; a number per material object makes them part of a string key.
const objectNumbers = new Map<object, number>();
function objectNumber(object: object): number {
    if (!objectNumbers.has(object)) objectNumbers.set(object, objectNumbers.size);
    return objectNumbers.get(object)!;
}

/** The accessor's type, component type, normalization and bytes, as a string. */
function accessorKey(accessor: Accessor | null): string {
    if (!accessor) return 'none';
    const array = accessor.getArray()!;
    const bytes = Buffer.from(array.buffer, array.byteOffset, array.byteLength).toString('base64');
    return `${accessor.getType()}/${accessor.getComponentType()}/${accessor.getNormalized()}/${bytes}`;
}

const usersOfType = (property: { listParents(): { propertyType: string }[] }, type: PropertyType): number => property.listParents().filter((parent) => parent.propertyType === type).length;

/**
 * Moves the first candidate's primitive into a mesh of its own and gives it
 * one node per copy, each placed where that copy was; the copies' own
 * primitives are removed.
 */
function shareShape(document: Document, scene: Scene, first: Candidate, copies: { candidate: Candidate; fit: Similarity }[]): SharedShape {
    const materialName = first.primitive.getMaterial()?.getName() ?? '';
    const mesh = document.createMesh(`${first.node.getName()}/${materialName}`);
    first.node.getMesh()!.removePrimitive(first.primitive);
    mesh.addPrimitive(first.primitive);
    const firstMatrix = first.node.getWorldMatrix();
    scene.addChild(document.createNode(`${first.node.getName()}/${materialName}`).setMesh(mesh).setMatrix(firstMatrix));
    for (const { candidate, fit } of copies) {
        scene.addChild(document.createNode(`${candidate.node.getName()}/${materialName}`).setMesh(mesh).setMatrix(multiply(similarityMatrix(fit), firstMatrix)));
        candidate.node.getMesh()!.removePrimitive(candidate.primitive);
        candidate.primitive.dispose();
    }
    return { material: materialName, nodes: [first, ...copies.map((copy) => copy.candidate)].map((entry) => entry.node.getName()), vertexCount: first.primitive.getAttribute('POSITION')!.getCount() };
}

// ---------------------------------------------------------------------------
// World-space vertex data

function transformPoints(accessor: Accessor, matrix: mat4): Float64Array {
    const count = accessor.getCount();
    const out = new Float64Array(count * 3);
    const element = [0, 0, 0];
    for (let index = 0; index < count; index++) {
        accessor.getElement(index, element);
        for (let axis = 0; axis < 3; axis++) out[3 * index + axis] = matrix[axis] * element[0] + matrix[4 + axis] * element[1] + matrix[8 + axis] * element[2] + matrix[12 + axis];
    }
    return out;
}

/** Normals by the inverse transpose of the upper 3 × 3 (its cofactors; the positive 1 / det drops out in the normalize). */
function transformNormals(accessor: Accessor, matrix: mat4): Float64Array {
    const [x, y, z] = axes(matrix);
    return transformDirections(accessor, [cross(y, z), cross(z, x), cross(x, y)]);
}

/** Tangents by the upper 3 × 3 itself: they run along the surface, like an edge. */
function transformTangents(accessor: Accessor, matrix: mat4): Float64Array {
    return transformDirections(accessor, axes(matrix));
}

function transformDirections(accessor: Accessor, columns: number[][]): Float64Array {
    const count = accessor.getCount();
    const out = new Float64Array(count * 3);
    const element = new Array<number>(accessor.getElementSize()).fill(0);
    for (let index = 0; index < count; index++) {
        accessor.getElement(index, element);
        const direction = [0, 1, 2].map((axis) => columns[0][axis] * element[0] + columns[1][axis] * element[1] + columns[2][axis] * element[2]);
        const length = Math.hypot(direction[0], direction[1], direction[2]) || 1;
        for (let axis = 0; axis < 3; axis++) out[3 * index + axis] = direction[axis] / length;
    }
    return out;
}

function handednessOf(tangent: Accessor): Float32Array {
    const count = tangent.getCount();
    const out = new Float32Array(count);
    const element = [0, 0, 0, 0];
    for (let index = 0; index < count; index++) out[index] = tangent.getElement(index, element)[3];
    return out;
}

function axes(matrix: mat4): number[][] {
    return [
        [matrix[0], matrix[1], matrix[2]],
        [matrix[4], matrix[5], matrix[6]],
        [matrix[8], matrix[9], matrix[10]],
    ];
}

function cross(a: number[], b: number[]): number[] {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function determinant3(matrix: mat4): number {
    const [x, y, z] = axes(matrix);
    const yz = cross(y, z);
    return x[0] * yz[0] + x[1] * yz[1] + x[2] * yz[2];
}

// ---------------------------------------------------------------------------
// Fitting and checking the transform

/**
 * The similarity transform that best takes points `from` onto `to` (same
 * order), by Horn's closed form: the rotation is the eigenvector of the
 * largest eigenvalue of a 4 × 4 matrix built from the cross-covariance,
 * read as a unit quaternion, so it is always a proper rotation (no mirror).
 * The scale is the ratio of the two point sets' spreads about their
 * centroids. Returns null for fewer than three points or a degenerate set.
 */
export function fitSimilarity(from: Float64Array, to: Float64Array): Similarity | null {
    const count = from.length / 3;
    if (count < 3 || to.length !== from.length) return null;
    const fromCentre = centroid(from);
    const toCentre = centroid(to);
    // Cross-covariance S[i][j] = Σ a_i b_j, and the spreads, about the centroids.
    const s = [new Float64Array(3), new Float64Array(3), new Float64Array(3)];
    let fromSpread = 0;
    let toSpread = 0;
    for (let index = 0; index < count; index++) {
        const a = [0, 1, 2].map((axis) => from[3 * index + axis] - fromCentre[axis]);
        const b = [0, 1, 2].map((axis) => to[3 * index + axis] - toCentre[axis]);
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s[i][j] += a[i] * b[j];
        fromSpread += a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
        toSpread += b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    }
    if (fromSpread === 0 || toSpread === 0) return null;
    const [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    // Horn (1987), eq. for N: its top eigenvector is the quaternion (w, x, y, z) of the best rotation.
    const n = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    const [w, x, y, z] = topEigenvector(n);
    const rotation = new Float64Array([
        // Column-major rotation matrix of the unit quaternion (w, x, y, z).
        1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
        2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
        2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
    ]);
    const scale = Math.sqrt(toSpread / fromSpread);
    const turned = rotate(rotation, fromCentre);
    const translation: [number, number, number] = [0, 1, 2].map((axis) => toCentre[axis] - scale * turned[axis]) as [number, number, number];
    return { rotation, scale, translation };
}

/** How far the fit leaves `candidate` from `first`: the largest vertex distance and the largest normal or tangent angle (Infinity if handedness differs). */
function measureFit(first: Candidate, candidate: Candidate, fit: Similarity): { position: number; directionDegrees: number } {
    let position = 0;
    let smallestCosine = 1;
    const count = first.positions.length / 3;
    for (let index = 0; index < count; index++) {
        const moved = rotate(fit.rotation, [first.positions[3 * index], first.positions[3 * index + 1], first.positions[3 * index + 2]]);
        const distance = Math.hypot(...[0, 1, 2].map((axis) => fit.scale * moved[axis] + fit.translation[axis] - candidate.positions[3 * index + axis]));
        position = Math.max(position, distance);
        // A similarity turns normals and tangents by its rotation alone.
        for (const [mine, theirs] of [
            [first.normals, candidate.normals],
            [first.tangents, candidate.tangents],
        ] as const) {
            if (!mine || !theirs) continue;
            const turned = rotate(fit.rotation, [mine[3 * index], mine[3 * index + 1], mine[3 * index + 2]]);
            smallestCosine = Math.min(smallestCosine, turned[0] * theirs[3 * index] + turned[1] * theirs[3 * index + 1] + turned[2] * theirs[3 * index + 2]);
        }
        if (first.handedness && candidate.handedness && first.handedness[index] !== candidate.handedness[index]) return { position, directionDegrees: Infinity };
    }
    return { position, directionDegrees: (Math.acos(Math.min(1, Math.max(-1, smallestCosine))) * 180) / Math.PI };
}

function centroid(points: Float64Array): number[] {
    const sum = [0, 0, 0];
    for (let index = 0; index < points.length; index += 3) for (let axis = 0; axis < 3; axis++) sum[axis] += points[index + axis];
    return sum.map((value) => value / (points.length / 3));
}

function rotate(rotation: Float64Array, vector: number[]): number[] {
    return [0, 1, 2].map((axis) => rotation[axis] * vector[0] + rotation[3 + axis] * vector[1] + rotation[6 + axis] * vector[2]);
}

/** The similarity as a column-major 4 × 4 matrix. */
function similarityMatrix(fit: Similarity): mat4 {
    const r = fit.rotation;
    const k = fit.scale;
    return [k * r[0], k * r[1], k * r[2], 0, k * r[3], k * r[4], k * r[5], 0, k * r[6], k * r[7], k * r[8], 0, fit.translation[0], fit.translation[1], fit.translation[2], 1];
}

/** a · b for column-major 4 × 4 matrices. */
function multiply(a: mat4, b: mat4): mat4 {
    const out = new Array<number>(16).fill(0);
    for (let column = 0; column < 4; column++) for (let row = 0; row < 4; row++) for (let k = 0; k < 4; k++) out[4 * column + row] += a[4 * k + row] * b[4 * column + k];
    return out as unknown as mat4;
}

/**
 * The eigenvector of a symmetric 4 × 4 matrix's largest eigenvalue, by
 * Jacobi rotations (exact enough in a few sweeps for a matrix this small).
 */
function topEigenvector(matrix: number[][]): number[] {
    const a = matrix.map((row) => [...row]);
    const v = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j): number => (i === j ? 1 : 0)));
    for (let sweep = 0; sweep < 50; sweep++) {
        let offDiagonal = 0;
        for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) offDiagonal += a[p][q] * a[p][q];
        if (offDiagonal < 1e-30) break;
        for (let p = 0; p < 4; p++) {
            for (let q = p + 1; q < 4; q++) {
                if (a[p][q] === 0) continue;
                const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
                const c = 1 / Math.sqrt(t * t + 1);
                const sn = t * c;
                for (let k = 0; k < 4; k++) {
                    const akp = a[k][p];
                    const akq = a[k][q];
                    a[k][p] = c * akp - sn * akq;
                    a[k][q] = sn * akp + c * akq;
                }
                for (let k = 0; k < 4; k++) {
                    const apk = a[p][k];
                    const aqk = a[q][k];
                    a[p][k] = c * apk - sn * aqk;
                    a[q][k] = sn * apk + c * aqk;
                }
                for (let k = 0; k < 4; k++) {
                    const vkp = v[k][p];
                    const vkq = v[k][q];
                    v[k][p] = c * vkp - sn * vkq;
                    v[k][q] = sn * vkp + c * vkq;
                }
            }
        }
    }
    let best = 0;
    for (let i = 1; i < 4; i++) if (a[i][i] > a[best][best]) best = i;
    const vector = v.map((row) => row[best]);
    const length = Math.hypot(...vector);
    return vector.map((value) => value / length);
}
