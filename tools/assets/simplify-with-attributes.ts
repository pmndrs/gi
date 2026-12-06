/**
 * Simplifies triangle meshes with meshoptimizer's attribute-aware simplifier
 * (`simplifyWithAttributes`), so that a removed vertex has to be explained by
 * its neighbours' normals, tangents, texture coordinates and colours as well
 * as by their positions, and then checks every removed vertex exactly
 * (issue #192).
 *
 * Why not gltf-transform's `simplify`: in 4.5.1 it calls meshoptimizer's
 * plain `simplify`, which only looks at positions. On Sponza it moved
 * interpolated normals by 32° and texture coordinates by 3.5 texels at the
 * 95th percentile, and the normal-mapped stone and fabric lit wrongly (#92,
 * #188).
 *
 * How the tolerances steer the simplifier. meshoptimizer scores a collapse
 * by one number: how far the surface moves plus, for each attribute, how far
 * the attribute moves times that attribute's weight. Every weight here is
 * set so that an attribute moving by its tolerance (a normal turned by
 * `normalToleranceDegrees`, a texture coordinate moved by
 * `texcoordToleranceTexels`, ...) costs as much as the surface moving by
 * `maxDistance`, and the score is capped at `maxDistance`. (The simplifier
 * measures distances after scaling the mesh into a unit box, so each weight
 * is also divided by the mesh's extent.)
 *
 * Why it then checks, and simplifies again. meshoptimizer's score is an
 * average over the area a vertex has gathered, not a maximum: a vertex that
 * has taken in a large flat region can then absorb a small curved one whose
 * own error is far over the cap (on Sponza's curtains, folds moved by up to
 * 7 mm under a 0.05 mm cap). So after each pass, ./surface-deviation.ts
 * measures every removed vertex against the simplified surface, the vertices
 * over any tolerance are locked, and the source is simplified again, until
 * no removed vertex is over (or `maxPasses` is reached, which the result
 * reports).
 *
 * What is never moved:
 * - Seams: vertices that share a position with another vertex (where the
 *   texture coordinates, the normals or the tangents' handedness split).
 *   They are locked, so a UV island's edge and a hard edge stay exactly
 *   where they were.
 * - Borders: edges with one triangle (`LockBorder`), so pieces that a join
 *   put into one mesh can't open cracks between them.
 * - Every kept vertex keeps its own attribute values: simplification only
 *   chooses which vertices remain and rewrites the indices.
 *
 * The distance is in the mesh's own units. Only meshes whose every node is at
 * the identity are simplified, so for Sponza after `join` it is metres in the
 * world; the others are counted and left alone.
 */

import { type Accessor, type Document, type mat4, type Mesh, Node, type Primitive } from '@gltf-transform/core';
import { compactPrimitive } from '@gltf-transform/functions';
import { MeshoptSimplifier, type Flags } from 'meshoptimizer';
import { removedVertexDeviations, type SurfaceTolerances, type SurfaceVertices } from './surface-deviation.ts';

/** glTF's TRIANGLES draw mode. */
const TRIANGLES = 4;
const IDENTITY: mat4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

export interface AttributeAwareSimplifyOptions extends SurfaceTolerances {
    /** How many simplify-and-check passes a primitive gets before it is left with vertices over a tolerance. */
    maxPasses: number;
    /**
     * How much harder than the tolerances the simplifier weighs the attributes
     * (1: an attribute at its tolerance costs `maxDistance`). Higher values
     * make its own choices closer to what the check accepts, so fewer
     * vertices get locked between passes.
     */
    attributeWeightScale: number;
}

export interface SimplifyResult {
    /** Primitives the simplifier ran on. */
    simplifiedPrimitives: number;
    /** Primitives left as they were: not triangles, not indexed, without normals, with morph targets, or under a node that isn't at the identity. */
    skippedPrimitives: number;
    trianglesBefore: number;
    trianglesAfter: number;
    verticesBefore: number;
    verticesAfter: number;
    /** Vertices locked because a pass removed them and the check found them over a tolerance. */
    lockedByCheck: number;
    /** Removed vertices still over a tolerance after the last pass (0 unless a primitive ran out of passes). */
    overTolerance: number;
    /** The most passes any primitive needed. */
    passes: number;
}

/** The attributes the simplifier weighs; any other attribute on a primitive makes it refuse that primitive (see `checkAttributes`). */
const WEIGHED = /^(POSITION|NORMAL|TANGENT|TEXCOORD_\d+|COLOR_0)$/;

/** Simplifies every eligible triangle primitive in the document, in place. Call `await MeshoptSimplifier.ready` first. */
export function simplifyWithAttributes(document: Document, options: AttributeAwareSimplifyOptions): SimplifyResult {
    const result: SimplifyResult = {
        simplifiedPrimitives: 0,
        skippedPrimitives: 0,
        trianglesBefore: 0,
        trianglesAfter: 0,
        verticesBefore: 0,
        verticesAfter: 0,
        lockedByCheck: 0,
        overTolerance: 0,
        passes: 0,
    };
    for (const mesh of document.getRoot().listMeshes()) {
        const inWorldSpace = isOnlyAtIdentity(mesh);
        for (const primitive of mesh.listPrimitives()) {
            const indices = primitive.getIndices();
            // Without normals three shades each triangle flat, and there would be nothing to weigh but positions.
            const eligible = inWorldSpace && indices !== null && primitive.getMode() === TRIANGLES && primitive.listTargets().length === 0 && primitive.getAttribute('NORMAL') !== null;
            if (!eligible) {
                result.skippedPrimitives++;
                continue;
            }
            checkAttributes(primitive);
            result.trianglesBefore += indices.getCount() / 3;
            result.verticesBefore += primitive.getAttribute('POSITION')!.getCount();
            const outcome = simplifyPrimitive(document, primitive, indices, options);
            result.trianglesAfter += primitive.getIndices()!.getCount() / 3;
            result.verticesAfter += primitive.getAttribute('POSITION')!.getCount();
            result.lockedByCheck += outcome.lockedByCheck;
            result.overTolerance += outcome.overTolerance;
            result.passes = Math.max(result.passes, outcome.passes);
            result.simplifiedPrimitives++;
        }
    }
    return result;
}

/** Simplifies one primitive (simplify, check, lock the vertices over a tolerance, again) and drops the vertices no triangle uses any more. */
function simplifyPrimitive(document: Document, primitive: Primitive, indices: Accessor, options: AttributeAwareSimplifyOptions): { lockedByCheck: number; overTolerance: number; passes: number } {
    const surface = readSurface(primitive);
    const sourceIndices = new Uint32Array(indices.getArray()!);
    const { values, stride, weights } = packAttributes(surface, options, MeshoptSimplifier.getScale(surface.positions, 3));
    const locked = seamVertices(surface.positions);
    const flags: Flags[] = ['LockBorder', 'ErrorAbsolute'];

    let simplified: Uint32Array<ArrayBuffer> = sourceIndices;
    let lockedByCheck = 0;
    let overTolerance = 0;
    let passes = 0;
    while (passes < options.maxPasses) {
        passes++;
        // A target of zero triangles: simplify as far as the error cap allows, and no further.
        // meshoptimizer's typings say ArrayBufferLike; it always returns a fresh Uint32Array on an ArrayBuffer.
        [simplified] = MeshoptSimplifier.simplifyWithAttributes(sourceIndices, surface.positions, 3, values, stride, weights, locked, 0, options.maxDistance, flags) as [Uint32Array<ArrayBuffer>, number];
        const { vertices, shares } = removedVertexDeviations(surface, sourceIndices, simplified, options);
        overTolerance = 0;
        for (let index = 0; index < vertices.length; index++) {
            if (shares[index] <= 1) continue;
            locked[vertices[index]] = 1;
            overTolerance++;
        }
        lockedByCheck += overTolerance;
        if (overTolerance === 0) break;
    }
    if (overTolerance > 0) {
        // Out of passes with removed vertices still over: keep the source rather than ship them.
        simplified = sourceIndices;
    }

    const newIndices = document.createAccessor().setType('SCALAR').setBuffer(indices.getBuffer()).setArray(simplified);
    primitive.setIndices(newIndices);
    if (indices.listParents().length === 1) indices.dispose();
    // Copies the attributes (they may be shared with another primitive), keeping only the vertices the new indices use.
    compactPrimitive(primitive);
    const vertexCount = primitive.getAttribute('POSITION')!.getCount();
    if (vertexCount <= 65535) primitive.getIndices()!.setArray(new Uint16Array(primitive.getIndices()!.getArray()!));
    return { lockedByCheck, overTolerance, passes };
}

/** The primitive's vertices as floats, with normals and tangents' directions made unit length. */
function readSurface(primitive: Primitive): SurfaceVertices {
    const normal = primitive.getAttribute('NORMAL');
    const tangent = primitive.getAttribute('TANGENT');
    const color = primitive.getAttribute('COLOR_0');
    const texcoordSemantics = primitive
        .listSemantics()
        .filter((name) => name.startsWith('TEXCOORD_'))
        .sort();
    return {
        positions: readFloats(primitive.getAttribute('POSITION')!, 3),
        normals: normal ? normalizeDirections(readFloats(normal, 3), 3) : null,
        tangents: tangent ? normalizeDirections(readFloats(tangent, 4), 4) : null,
        texcoords: texcoordSemantics.map((semantic) => readFloats(primitive.getAttribute(semantic)!, 2)),
        colors: color ? readFloats(color, color.getElementSize()) : null,
        colorSize: color ? color.getElementSize() : 0,
    };
}

/**
 * Packs the weighed attributes into one interleaved float array, and gives
 * each component the weight that makes its tolerance cost the whole cap.
 *
 * The simplifier compares an attribute's change, times its weight, with
 * distances measured after scaling the mesh into a unit box. A change equal
 * to the tolerance should cost `maxDistance`, which is `maxDistance / extent`
 * in that box, so the weight is that divided by the tolerance.
 */
function packAttributes(surface: SurfaceVertices, tolerances: AttributeAwareSimplifyOptions, extent: number): { values: Float32Array; stride: number; weights: number[] } {
    const cap = (tolerances.attributeWeightScale * tolerances.maxDistance) / extent;
    // Two unit vectors at angle θ are 2·sin(θ/2) apart.
    const chord = (degrees: number): number => 2 * Math.sin((degrees * Math.PI) / 360);
    const streams: { data: Float32Array; size: number; components: number; weight: number }[] = [];
    if (surface.normals) streams.push({ data: surface.normals, size: 3, components: 3, weight: cap / chord(tolerances.normalToleranceDegrees) });
    // Only the tangent's direction: a change of handedness (w) is a seam, which stays locked.
    if (surface.tangents) streams.push({ data: surface.tangents, size: 4, components: 3, weight: cap / chord(tolerances.tangentToleranceDegrees) });
    for (const texcoords of surface.texcoords) {
        streams.push({ data: texcoords, size: 2, components: 2, weight: cap / (tolerances.texcoordToleranceTexels / tolerances.textureSize) });
    }
    if (surface.colors) streams.push({ data: surface.colors, size: surface.colorSize, components: surface.colorSize, weight: cap / tolerances.colorTolerance });

    const stride = streams.reduce((total, stream) => total + stream.components, 0);
    const vertexCount = surface.positions.length / 3;
    const values = new Float32Array(stride * vertexCount);
    const weights: number[] = [];
    let offset = 0;
    for (const stream of streams) {
        for (let vertex = 0; vertex < vertexCount; vertex++) {
            for (let component = 0; component < stream.components; component++) {
                values[vertex * stride + offset + component] = stream.data[vertex * stream.size + component];
            }
        }
        for (let component = 0; component < stream.components; component++) weights.push(stream.weight);
        offset += stream.components;
    }
    return { values, stride, weights };
}

/**
 * Marks for locking every vertex that shares its position with another one:
 * after `weld`, those are exactly the vertices on a seam (texture coordinates,
 * normals or tangent handedness differ on either side), plus places where two
 * separate pieces touch. Call `await MeshoptSimplifier.ready` first.
 */
export function seamVertices(positions: Float32Array): Uint8Array {
    const firstAtPosition = MeshoptSimplifier.generatePositionRemap(positions, 3);
    const vertexCount = firstAtPosition.length;
    const sharers = new Uint32Array(vertexCount);
    for (let vertex = 0; vertex < vertexCount; vertex++) sharers[firstAtPosition[vertex]]++;
    const locked = new Uint8Array(vertexCount);
    for (let vertex = 0; vertex < vertexCount; vertex++) locked[vertex] = sharers[firstAtPosition[vertex]] > 1 ? 1 : 0;
    return locked;
}

/** The first `components` components of each element, as floats (quantized and normalized accessors decoded). */
function readFloats(accessor: Accessor, components: number): Float32Array {
    const count = accessor.getCount();
    const out = new Float32Array(count * components);
    const element: number[] = [];
    for (let index = 0; index < count; index++) {
        accessor.getElement(index, element);
        for (let component = 0; component < components; component++) out[index * components + component] = element[component];
    }
    return out;
}

/** Scales the first 3 components of each `size`-long element to unit length (a quantized normal is only nearly unit). */
function normalizeDirections(data: Float32Array, size: number): Float32Array {
    for (let offset = 0; offset < data.length; offset += size) {
        const length = Math.hypot(data[offset], data[offset + 1], data[offset + 2]);
        if (length === 0) continue;
        for (let component = 0; component < 3; component++) data[offset + component] /= length;
    }
    return data;
}

/** True when every node that draws the mesh is at the identity, so its units are the world's. */
function isOnlyAtIdentity(mesh: Mesh): boolean {
    const nodes = mesh.listParents().filter((parent): parent is Node => parent instanceof Node);
    return nodes.every((node) => node.getWorldMatrix().every((value, index) => value === IDENTITY[index]));
}

/** Refuses a primitive with an attribute the simplifier doesn't weigh, since its values would be dropped with the vertices unchecked. */
function checkAttributes(primitive: Primitive): void {
    const unweighed = primitive.listSemantics().filter((semantic) => !WEIGHED.test(semantic));
    if (unweighed.length > 0) throw new Error(`simplifyWithAttributes: a primitive has attributes it can't weigh: ${unweighed.join(', ')}`);
}
