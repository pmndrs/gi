import { Document, type Node } from '@gltf-transform/core';
import { describe, expect, it } from 'vitest';
import { bakeMeshNodeTransforms, isAtIdentity, repeatedTopologyNodes } from './bake-node-transforms.ts';

/** One triangle with a normal and a tangent on every vertex, under a node with the given transform. */
function oneTriangleScene(transform: { translation: [number, number, number]; rotation: [number, number, number, number]; scale: [number, number, number] }) {
    const document = new Document();
    const buffer = document.createBuffer();
    const normal = [1, 1, 0].map((value) => value / Math.SQRT2);
    // In the triangle's plane and perpendicular to the normal, as a tangent is; w = −1 is a mirrored UV layout.
    const tangent = [1 / Math.SQRT2, -1 / Math.SQRT2, 0, -1];
    const primitive = document
        .createPrimitive()
        .setAttribute('POSITION', document.createAccessor().setType('VEC3').setBuffer(buffer).setArray(new Float32Array([1, 0, 0, 0, 0, 1, -1, 1, 0])))
        .setAttribute('NORMAL', document.createAccessor().setType('VEC3').setBuffer(buffer).setArray(new Float32Array([...normal, ...normal, ...normal])))
        .setAttribute('TANGENT', document.createAccessor().setType('VEC4').setBuffer(buffer).setArray(new Float32Array([...tangent, ...tangent, ...tangent])));
    const node = document.createNode('triangle').setMesh(document.createMesh().addPrimitive(primitive)).setTranslation(transform.translation).setRotation(transform.rotation).setScale(transform.scale);
    document.createScene().addChild(node);
    return { document, node, primitive };
}

const firstVertex = (node: Node, semantic: string, size: number): number[] => Array.from(node.getMesh()!.listPrimitives()[0].getAttribute(semantic)!.getArray()!.slice(0, size));
const normalize = (vector: number[]): number[] => vector.map((value) => value / Math.hypot(...vector));
const QUARTER_TURN_ABOUT_Y: [number, number, number, number] = [0, Math.SQRT1_2, 0, Math.SQRT1_2];

describe('bakeMeshNodeTransforms', () => {
    // Scale x by 2, then turn 90° about y (x goes to −z, z to +x), then move.
    const transform = { translation: [1, 2, 3] as [number, number, number], rotation: QUARTER_TURN_ABOUT_Y, scale: [2, 1, 1] as [number, number, number] };

    it('moves positions by the whole transform and leaves the node at the identity', () => {
        const { document, node } = oneTriangleScene(transform);
        expect(bakeMeshNodeTransforms(document)).toEqual({ bakedNodes: 1, identityNodes: 0, keptNodes: 0 });
        // (1, 0, 0) → scaled (2, 0, 0) → turned (0, 0, −2) → moved (1, 2, 1).
        firstVertex(node, 'POSITION', 3).forEach((value, axis) => expect(value).toBeCloseTo([1, 2, 1][axis], 6));
        expect(node.getMatrix()).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    });

    it('keeps normals perpendicular under non-uniform scale (inverse transpose)', () => {
        const { document, node } = oneTriangleScene(transform);
        bakeMeshNodeTransforms(document);
        // The plane x + y = 0, stretched 2× along x, is x/2 + y = 0: normal (0.5, 1, 0), then turned to (0, 1, −0.5).
        const expected = normalize([0, 1, -0.5]);
        firstVertex(node, 'NORMAL', 3).forEach((value, axis) => expect(value).toBeCloseTo(expected[axis], 6));
    });

    it('turns tangents with the matrix and keeps their handedness', () => {
        const { document, node } = oneTriangleScene(transform);
        bakeMeshNodeTransforms(document);
        // (1, −1, 0) → scaled (2, −1, 0) → turned (0, −1, −2). @gltf-transform/functions 4.5.1's
        // applyTangentMatrix gives (0, −1, 0) here: it overwrites x before computing y and z from it.
        const expected = [...normalize([0, -1, -2]), -1];
        const tangent = firstVertex(node, 'TANGENT', 4);
        tangent.forEach((value, axis) => expect(value).toBeCloseTo(expected[axis], 6));
        // Still perpendicular to the baked normal.
        const normal = firstVertex(node, 'NORMAL', 3);
        expect(tangent[0] * normal[0] + tangent[1] * normal[1] + tangent[2] * normal[2]).toBeCloseTo(0, 6);
    });

    it('leaves a mesh that dedup shares between nodes with its transforms, so join skips it', () => {
        const { document, node } = oneTriangleScene(transform);
        const sharer = document.createNode('sharer').setMesh(node.getMesh()).setTranslation([0, 10, 0]);
        document.getRoot().listScenes()[0].addChild(sharer);
        expect(bakeMeshNodeTransforms(document)).toEqual({ bakedNodes: 0, identityNodes: 0, keptNodes: 2 });
        expect(firstVertex(node, 'POSITION', 3)).toEqual([1, 0, 0]);
        expect(isAtIdentity(node) || isAtIdentity(sharer)).toBe(false);
    });

    it('leaves a vertex stream that two primitives of one mesh share (two materials) with its transform', () => {
        const { document, node, primitive } = oneTriangleScene(transform);
        node.getMesh()!.addPrimitive(primitive.clone());
        expect(bakeMeshNodeTransforms(document)).toEqual({ bakedNodes: 0, identityNodes: 0, keptNodes: 1 });
        expect(firstVertex(node, 'POSITION', 3)).toEqual([1, 0, 0]);
        expect(isAtIdentity(node)).toBe(false);
    });

    it('leaves meshes whose triangle list another node repeats out of the bake, whatever their shape', () => {
        const { document, node } = oneTriangleScene(transform);
        // The same triangle list hung in another shape, as Sponza's curtains share one layout.
        const copyPrimitive = node.getMesh()!.listPrimitives()[0].clone();
        copyPrimitive.setAttribute('POSITION', document.createAccessor().setType('VEC3').setArray(new Float32Array([2, 0, 0, 0, 0, 3, -1, 2, 0])));
        const copy = document.createNode('copy').setMesh(document.createMesh().addPrimitive(copyPrimitive)).setTranslation([0, 10, 0]);
        document.getRoot().listScenes()[0].addChild(copy);
        expect(repeatedTopologyNodes(document)).toEqual(new Set([node, copy]));
        expect(bakeMeshNodeTransforms(document)).toEqual({ bakedNodes: 0, identityNodes: 0, keptNodes: 2 });
    });

    it('leaves identity nodes alone', () => {
        const { document, node } = oneTriangleScene({ translation: [0, 0, 0], rotation: [0, 0, 0, 1], scale: [1, 1, 1] });
        expect(bakeMeshNodeTransforms(document)).toEqual({ bakedNodes: 0, identityNodes: 1, keptNodes: 0 });
        expect(firstVertex(node, 'POSITION', 3)).toEqual([1, 0, 0]);
    });

    it('refuses a mirroring node rather than baking it with the wrong handedness', () => {
        const { document } = oneTriangleScene({ ...transform, scale: [-1, 1, 1] });
        expect(() => bakeMeshNodeTransforms(document)).toThrow(/mirrors/);
    });

    it('refuses a node under another node, whose local matrix is not its world matrix', () => {
        const { document, node } = oneTriangleScene(transform);
        const parent = document.createNode('parent').addChild(node);
        document.getRoot().listScenes()[0].addChild(parent);
        expect(() => bakeMeshNodeTransforms(document)).toThrow(/flatten/);
    });
});
