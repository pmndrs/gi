import * as T from 'three/webgpu';
import type { ThreeGI } from '@pmndrs/gi/three';
import type { DirectEmitter } from '@pmndrs/gi/radiance-cache';
import type { GIPlatform } from '@pmndrs/gi/core';

type Source = T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>;

/** Simple adapter for dedicated, rigid, uniformly emissive meshes in the lab.
 * Leave unsupported geometry on its ordinary hit path. */
export function emitterReader() {
    let version = -1;
    const slots = new Map<T.Object3D, number>();
    const positions = new WeakMap<Source, Float32Array>();
    const vertex = new T.Vector3();
    return (adapter: ThreeGI, gi: GIPlatform, sources: readonly Source[], sphere: T.BufferGeometry) => {
        if (version !== adapter.sync.instanceVersion) {
            version = adapter.sync.instanceVersion;
            slots.clear();
            for (const [object, instances] of adapter.sync.mirroredInstances()) {
                if (instances.length === 1) slots.set(object, gi.scene.instanceIndex(instances[0]));
            }
        }
        const result: DirectEmitter[] = [];
        for (const mesh of sources) {
            const instance = slots.get(mesh);
            const { material, geometry, matrixWorld } = mesh;
            if (instance === undefined || !mesh.visible || !material.visible || material.emissiveMap || mesh.userData.giStatic) continue;
            const color = material.emissive;
            const power = material.emissiveIntensity;
            const radiance = [color.r * power, color.g * power, color.b * power] as const;
            if (geometry === sphere) {
                result.push({ instance, radiance, center: vertex.setFromMatrixPosition(matrixWorld).toArray(), radius: matrixWorld.getMaxScaleOnAxis() });
                continue;
            }
            const attribute = geometry.getAttribute('position');
            if (!attribute || geometry.drawRange.start || geometry.drawRange.count !== Infinity) continue;
            let xyz = positions.get(mesh);
            if (xyz?.length !== attribute.count * 3) {
                xyz = new Float32Array(attribute.count * 3);
                positions.set(mesh, xyz);
            }
            for (let i = 0; i < attribute.count; i++) vertex.fromBufferAttribute(attribute, i).applyMatrix4(matrixWorld).toArray(xyz, i * 3);
            result.push({ instance, radiance, positions: xyz, indices: geometry.index?.array });
        }
        return result;
    };
}
