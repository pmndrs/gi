/**
 * Measures how far a simplified mesh's surface is from the source at each
 * vertex the simplification removed: the distance, and how much the normal,
 * the tangent, the texture coordinates and the vertex colour differ there
 * (issue #192).
 *
 * Why it exists: meshoptimizer's simplifier scores each collapse by an error
 * averaged over the area a vertex has gathered, so after a vertex has taken
 * in a large flat region it can absorb a small curved one whose own error is
 * far over the limit. On Sponza's curtains, a limit of 0.05 mm still let
 * folds move by up to 7 mm and their normals by over 5° (measured on the
 * curtains package). This check is exact instead: it finds the closest point
 * of the simplified surface to each removed vertex and compares the
 * attributes interpolated there with the vertex's own.
 *
 * Kept vertices need no check: they keep their position and attributes, so
 * the simplified surface passes through them unchanged.
 */

import { BufferAttribute, BufferGeometry, Triangle, Vector3 } from 'three';
import { MeshBVH } from 'three-mesh-bvh';

/** A primitive's vertices, decoded to floats: what the simplified surface must keep. */
export interface SurfaceVertices {
    positions: Float32Array;
    /** Unit normals, 3 per vertex. */
    normals: Float32Array | null;
    /** Tangents, 4 per vertex: the direction and the handedness (w = ±1). */
    tangents: Float32Array | null;
    /** One array of 2 per vertex for each texture coordinate set. */
    texcoords: Float32Array[];
    /** Vertex colours with `colorSize` channels per vertex, 0-1. */
    colors: Float32Array | null;
    colorSize: number;
}

/** How far each quantity may move. The simplifier's weights are derived from the same numbers (./simplify-with-attributes.ts). */
export interface SurfaceTolerances {
    /** How far, in the mesh's units, the surface may move. */
    maxDistance: number;
    /** How many degrees a normal may turn. */
    normalToleranceDegrees: number;
    /** How many degrees a tangent may turn. Its handedness may never change. */
    tangentToleranceDegrees: number;
    /** How many texels a texture coordinate may move. */
    texcoordToleranceTexels: number;
    /** Texels per unit of texture coordinate: the size of the largest texture the coordinates sample. */
    textureSize: number;
    /** How much (0-1) a vertex colour channel may change. */
    colorTolerance: number;
}

/**
 * Two candidate triangles whose closest points are this close (in the
 * mesh's units) are tied: they meet at that point, on a shared edge or
 * vertex. A tie is settled by the better-matching attributes, since at a
 * seam the closest point belongs to the triangles on both sides.
 */
const TIE_DISTANCE = 1e-5;

/**
 * For each vertex that the source indices use and the simplified ones don't,
 * the largest share of a tolerance it uses: 1 means one quantity is exactly
 * at its tolerance, Infinity that no simplified triangle is within
 * `maxDistance` or the tangent's handedness flipped. Returns the removed
 * vertices and their shares, in the same order.
 */
export function removedVertexDeviations(
    source: SurfaceVertices,
    sourceIndices: Uint32Array,
    simplifiedIndices: Uint32Array,
    tolerances: SurfaceTolerances,
): { vertices: Uint32Array; shares: Float32Array } {
    const vertexCount = source.positions.length / 3;
    const used = new Uint8Array(vertexCount);
    for (const vertex of sourceIndices) used[vertex] = 1;
    for (const vertex of simplifiedIndices) used[vertex] = 0;
    const removed: number[] = [];
    for (let vertex = 0; vertex < vertexCount; vertex++) if (used[vertex]) removed.push(vertex);
    const shares = new Float32Array(removed.length);
    if (removed.length === 0) return { vertices: new Uint32Array(0), shares };

    // The BVH reorders the index array it is given, so it gets a copy, and triangles are read back from it.
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(source.positions, 3));
    geometry.setIndex(new BufferAttribute(simplifiedIndices.slice(), 1));
    const bvh = new MeshBVH(geometry);
    const triangleVertices = geometry.index!.array;

    const point = new Vector3();
    const closest = new Vector3();
    const barycentric = new Vector3();
    const triangle = new Triangle();
    for (let index = 0; index < removed.length; index++) {
        const vertex = removed[index];
        point.fromArray(source.positions, 3 * vertex);
        let nearest = Infinity;
        let bestShare = Infinity;
        const reach = (): number => Math.min(tolerances.maxDistance, nearest + TIE_DISTANCE);
        bvh.shapecast({
            intersectsBounds: (box) => box.distanceToPoint(point) <= reach(),
            intersectsTriangle: (candidate, triangleIndex) => {
                candidate.closestPointToPoint(point, closest);
                const distance = closest.distanceTo(point);
                if (distance > reach()) return false;
                // A clearly closer triangle replaces any tie found so far.
                if (distance < nearest - TIE_DISTANCE) bestShare = Infinity;
                nearest = Math.min(nearest, distance);
                triangle.copy(candidate);
                triangle.getBarycoord(closest, barycentric);
                const corners = [triangleVertices[3 * triangleIndex], triangleVertices[3 * triangleIndex + 1], triangleVertices[3 * triangleIndex + 2]];
                const share = Math.max(distance / tolerances.maxDistance, attributeShare(source, vertex, corners, barycentric, tolerances));
                bestShare = Math.min(bestShare, share);
                return false;
            },
        });
        shares[index] = bestShare;
    }
    return { vertices: Uint32Array.from(removed), shares };
}

/** The largest share of its tolerance that any attribute uses, interpolated at `weights` in the triangle `corners`, against `vertex`'s own. */
function attributeShare(source: SurfaceVertices, vertex: number, corners: number[], weights: Vector3, tolerances: SurfaceTolerances): number {
    const interpolate = (data: Float32Array, size: number, component: number): number =>
        weights.x * data[size * corners[0] + component] + weights.y * data[size * corners[1] + component] + weights.z * data[size * corners[2] + component];
    let share = 0;
    if (source.normals) {
        share = Math.max(share, angleDegrees(source.normals, 3, vertex, interpolate) / tolerances.normalToleranceDegrees);
    }
    if (source.tangents) {
        // Interpolating across a change of handedness would mirror the normal map: never allowed.
        if (Math.sign(interpolate(source.tangents, 4, 3)) !== Math.sign(source.tangents[4 * vertex + 3])) return Infinity;
        share = Math.max(share, angleDegrees(source.tangents, 4, vertex, interpolate) / tolerances.tangentToleranceDegrees);
    }
    for (const texcoords of source.texcoords) {
        const texels = Math.hypot(interpolate(texcoords, 2, 0) - texcoords[2 * vertex], interpolate(texcoords, 2, 1) - texcoords[2 * vertex + 1]) * tolerances.textureSize;
        share = Math.max(share, texels / tolerances.texcoordToleranceTexels);
    }
    if (source.colors) {
        for (let channel = 0; channel < source.colorSize; channel++) {
            const change = Math.abs(interpolate(source.colors, source.colorSize, channel) - source.colors[source.colorSize * vertex + channel]);
            share = Math.max(share, change / tolerances.colorTolerance);
        }
    }
    return share;
}

/** The angle in degrees between the interpolated direction (the first 3 components of `size`) and the vertex's own. */
function angleDegrees(data: Float32Array, size: number, vertex: number, interpolate: (data: Float32Array, size: number, component: number) => number): number {
    const x = interpolate(data, size, 0);
    const y = interpolate(data, size, 1);
    const z = interpolate(data, size, 2);
    const length = Math.hypot(x, y, z);
    // Opposite directions averaging to nothing: as far off as it gets.
    if (length === 0) return 180;
    const own = size * vertex;
    const cosine = (x * data[own] + y * data[own + 1] + z * data[own + 2]) / (length * Math.hypot(data[own], data[own + 1], data[own + 2]));
    return (Math.acos(Math.min(1, Math.max(-1, cosine))) * 180) / Math.PI;
}
