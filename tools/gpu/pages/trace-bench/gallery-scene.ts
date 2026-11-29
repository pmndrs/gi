/**
 * The Split RC gallery (`examples/cascades/11-radiance-cascades/scene.ts`) as a
 * benchmark scene, so tree builders can be compared on it with the same walk
 * and the same kind of rays as on the model scenes.
 *
 * The gallery is where our nearest-hit walk read slower than the Three.js
 * port's, and the cause was the tree, not the walk (NOTES, "Our tree for the
 * gallery is deeper than three-mesh-bvh's"). It is mostly large boxes with
 * three dense knots among them: 10,632 triangles.
 *
 * Two forms of the same triangles (config.ts, `GENERATED_SCENE_IDS`), because
 * they give a tree builder very different work:
 *
 * - merged: one mesh of world-space triangles, as the gallery's own transport
 *   and the port hold the scene. One builder decides the whole scene's tree.
 * - objects: one mesh per geometry and an instance per object, as the
 *   platform's three.js adapter describes a scene. Most objects are one box of
 *   12 triangles, so a builder only matters inside the knots, the plinths and
 *   the vaults, and the top level does the rest.
 */

import { Vector3, type BufferGeometry, type Mesh } from 'three/webgpu';
import { makePassage } from '../../../../examples/cascades/11-radiance-cascades/scene.ts';
import type { GeneratedSceneId } from './config.ts';
import type { BenchInstance, BenchMeshGeometry } from './gltf-geometry.ts';
import { IDENTITY_MATRIX } from './gltf-geometry.ts';
import type { Box } from './rays.ts';

/**
 * The air inside the gallery, for the probe grid: between the outer chapel
 * walls (x), from just above the floor to the crown of the vault (y), and
 * between the end walls (z). The geometry's own bounds would also put probes
 * inside the floor slab and the walls' thickness.
 */
export const GALLERY_PROBE_BOX: Box = { min: [-4.6, 0.05, -10.8], max: [4.6, 5.2, 10.8] };

/** A geometry's vertices and triangles as the bench holds them; a geometry without an index gets one that counts up. */
function benchGeometry(geometry: BufferGeometry): BenchMeshGeometry {
    const position = geometry.getAttribute('position');
    const positions = new Float32Array(position.count * 3);
    for (let vertex = 0; vertex < position.count; vertex++) {
        positions[vertex * 3] = position.getX(vertex);
        positions[vertex * 3 + 1] = position.getY(vertex);
        positions[vertex * 3 + 2] = position.getZ(vertex);
    }
    const index = geometry.getIndex();
    const indices = index ? Uint32Array.from(index.array) : Uint32Array.from({ length: position.count }, (_, vertex) => vertex);
    return { positions, indices };
}

/** Every visible mesh of the gallery, with its world matrix up to date. */
function galleryObjects(): Mesh[] {
    const { scene } = makePassage();
    scene.updateMatrixWorld(true);
    const objects: Mesh[] = [];
    scene.traverseVisible((object) => {
        if ((object as Mesh).isMesh) objects.push(object as Mesh);
    });
    return objects;
}

export function galleryGeometry(form: GeneratedSceneId): { meshes: BenchMeshGeometry[]; instances: BenchInstance[] } {
    const objects = galleryObjects();

    if (form === 'rc-gallery-objects') {
        // The blocks share one unit box and the ribs, plinths and knots a geometry each: one mesh per geometry.
        const meshIndexOf = new Map<BufferGeometry, number>();
        const meshes: BenchMeshGeometry[] = [];
        const instances: BenchInstance[] = [];
        for (const object of objects) {
            let meshIndex = meshIndexOf.get(object.geometry);
            if (meshIndex === undefined) {
                meshIndex = meshes.length;
                meshes.push(benchGeometry(object.geometry));
                meshIndexOf.set(object.geometry, meshIndex);
            }
            instances.push({ meshIndex, objectToWorld: Array.from(object.matrixWorld.elements) });
        }
        return { meshes, instances };
    }

    // Merged: three corners a triangle in world space, in the scene's order, with no shared vertices
    // (what the gallery's transport and the port's `_collect` build their one tree from).
    const corners: number[] = [];
    const corner = new Vector3();
    for (const object of objects) {
        const { positions, indices } = benchGeometry(object.geometry);
        for (const vertex of indices) {
            corner.fromArray(positions, vertex * 3).applyMatrix4(object.matrixWorld);
            corners.push(corner.x, corner.y, corner.z);
        }
    }
    const positions = Float32Array.from(corners);
    const indices = Uint32Array.from({ length: positions.length / 3 }, (_, vertex) => vertex);
    return { meshes: [{ positions, indices }], instances: [{ meshIndex: 0, objectToWorld: [...IDENTITY_MATRIX] }] };
}
