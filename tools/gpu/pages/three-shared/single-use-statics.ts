/**
 * Marks a loaded three scene's statics the way a host would for merged
 * static trees (pmndrs/gi#53, #244): every mesh whose geometry no other mesh
 * uses gets `userData.giStatic`. `@pmndrs/bvh` merges only such single-use
 * meshes (docs/notes/2026-12-07-tracing-bvh-merges-only-single-use-statics.md),
 * so marking more would change nothing. The mark means nothing with the
 * `mergedStatics` lever off, so pages mark in both modes and the lever is the
 * only difference between them.
 *
 * Used by `trace-merged-statics-cost` and `ddgi-merged-statics`.
 * Not a page itself (no index.html).
 */

import type { BufferGeometry, Mesh, Object3D } from 'three/webgpu';

export interface SingleUseStatics {
    /** Meshes in the scene (skinned meshes left out: they deform, so they are never static). */
    readonly meshes: number;
    /** The meshes now marked `giStatic`: their geometry is used by them alone. */
    readonly marked: readonly Mesh[];
    /** Of those, the ones shown (a hidden instance never merges), by triangle count, smallest first. */
    readonly movable: readonly Mesh[];
}

export function triangleCount(geometry: BufferGeometry): number {
    const index = geometry.getIndex();
    return Math.floor((index ? index.count : geometry.getAttribute('position').count) / 3);
}

/** Whether the object and all its parents are visible. */
export function shownInScene(object: Object3D): boolean {
    for (let node: Object3D | null = object; node; node = node.parent) if (!node.visible) return false;
    return true;
}

/** Marks every single-use mesh under `root` static, and lists the shown ones by size. */
export function markSingleUseStatics(root: Object3D): SingleUseStatics {
    const meshes: Mesh[] = [];
    root.traverse((object) => {
        const mesh = object as Mesh & { isSkinnedMesh?: boolean };
        if (mesh.isMesh === true && mesh.isSkinnedMesh !== true) meshes.push(mesh);
    });
    // An InstancedMesh is many instances of one geometry: it counts as two users, so it is never single use.
    const users = new Map<BufferGeometry, number>();
    for (const mesh of meshes) {
        const instances = (mesh as Mesh & { isInstancedMesh?: boolean }).isInstancedMesh === true ? 2 : 1;
        users.set(mesh.geometry, (users.get(mesh.geometry) ?? 0) + instances);
    }
    const marked = meshes.filter((mesh) => users.get(mesh.geometry) === 1);
    for (const mesh of marked) mesh.userData.giStatic = true;
    const movable = marked.filter(shownInScene).sort((a, b) => triangleCount(a.geometry) - triangleCount(b.geometry));
    return { meshes: meshes.length, marked, movable };
}

/**
 * Picks one mesh per share of the size-sorted list (0.5: the median-sized, 0.9: the 90th percentile),
 * always different meshes, even in a small scene. Throws when there are fewer meshes than shares.
 */
export function pickBySize(movable: readonly Mesh[], shares: readonly number[]): Mesh[] {
    if (movable.length < shares.length) throw new Error(`only ${movable.length} shown single-use meshes, ${shares.length} wanted`);
    const picked = new Set<Mesh>();
    for (const share of shares) {
        let index = Math.min(movable.length - 1, Math.floor(share * movable.length));
        while (picked.has(movable[index])) index = (index + 1) % movable.length;
        picked.add(movable[index]);
    }
    return [...picked];
}
