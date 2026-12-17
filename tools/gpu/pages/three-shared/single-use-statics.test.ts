import { BoxGeometry, Group, InstancedMesh, Mesh, MeshStandardMaterial, PlaneGeometry, SphereGeometry } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { markSingleUseStatics, pickBySize, triangleCount } from './single-use-statics.ts';

describe('markSingleUseStatics', () => {
    it('marks only meshes whose geometry nothing else uses, and lists the shown ones by size', () => {
        const material = new MeshStandardMaterial();
        const shared = new BoxGeometry();
        const root = new Group();
        const sharedA = new Mesh(shared, material);
        const sharedB = new Mesh(shared, material);
        const plane = new Mesh(new PlaneGeometry(), material);
        const sphere = new Mesh(new SphereGeometry(1, 8, 6), material);
        const hiddenParent = new Group();
        hiddenParent.visible = false;
        const hidden = new Mesh(new PlaneGeometry(), material);
        hiddenParent.add(hidden);
        const instanced = new InstancedMesh(new PlaneGeometry(), material, 1);
        root.add(sharedA, sharedB, plane, sphere, hiddenParent, instanced);

        const statics = markSingleUseStatics(root);

        expect(statics.meshes).toBe(6);
        expect(new Set(statics.marked)).toEqual(new Set([plane, sphere, hidden]));
        for (const mesh of [plane, sphere, hidden]) expect(mesh.userData.giStatic).toBe(true);
        for (const mesh of [sharedA, sharedB, instanced]) expect(mesh.userData.giStatic).toBeUndefined();
        // The hidden one is marked (the hint is the host's) but never moved: a hidden instance never merges.
        expect(statics.movable).toEqual([plane, sphere]);
        expect(triangleCount(plane.geometry)).toBe(2);
    });
});

describe('pickBySize', () => {
    it('picks different meshes even when the shares land on the same one', () => {
        const material = new MeshStandardMaterial();
        const meshes = [new Mesh(new PlaneGeometry(), material), new Mesh(new PlaneGeometry(), material)];
        const picked = pickBySize(meshes, [0.5, 0.9]);
        expect(picked).toHaveLength(2);
        expect(new Set(picked).size).toBe(2);
    });

    it('throws when there are fewer meshes than shares', () => {
        expect(() => pickBySize([], [0.5])).toThrow(/only 0/);
    });
});
