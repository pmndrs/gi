import * as T from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { orbitCamera } from '../shared/renderer.ts';
import { loadSponza } from '../together/x3-courtyard-balls/place.ts';
import type { Box } from '../together/x3-courtyard-balls/physics.ts';
import type { DDGIVolumeSettings } from '@pmndrs/gi/ddgi';

export async function stage(renderer: T.WebGPURenderer, id: string) {
    if (id === 'sponza') {
        const place = await loadSponza(renderer, () => {}, ['./local/ultra-light/sponza.gltf', './local/curtains/curtains.gltf']);
        place.camera.position.set(-7, 2.3, 0.25);
        place.controls.target.set(4, 2.1, 0);
        place.controls.update();
        return place;
    }
    const scene = new T.Scene();
    const camera = new T.PerspectiveCamera(48, 16 / 9, 0.05, 80);
    const target = new T.Vector3(0, 1.5, 0);
    const probes: DDGIVolumeSettings = { center: [0, 2, 0], size: [12, 4, 12], spacing: 0.5 };
    const boxes: Box[] = [{ min: [-8, -1, -8], max: [8, 0, 8] }];
    if (id === 'classroom') {
        const model = await new GLTFLoader().loadAsync('./local/classroom.glb');
        const { camera: shot } = await (await fetch('./local/classroom-camera.json')).json();
        camera.position.fromArray(shot.position);
        target.fromArray(shot.target);
        camera.fov = shot.yFovDeg;
        const portals: T.Mesh[] = [];
        model.scene.traverse((o) => {
            if (!(o instanceof T.Mesh)) return;
            if (/daylight_portal/i.test(o.material.name)) portals.push(o);
            o.castShadow = o.receiveShadow = true;
        });
        for (const o of portals) o.removeFromParent();
        const sun = new T.DirectionalLight(new T.Color(1, 0.85, 0.65), 12);
        sun.position.set(6.94, 3.75, 6.15);
        sun.castShadow = true;
        sun.shadow.mapSize.set(2048, 2048);
        Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, far: 24 });
        sun.shadow.camera.updateProjectionMatrix();
        sun.shadow.normalBias = 0.01;
        scene.background = new T.Color(0.11, 0.23, 0.55);
        scene.add(model.scene, sun, sun.target);
        renderer.toneMappingExposure = 2.5;
    } else if (id === 'room') {
        camera.position.set(0, 1.5, 4);
        const shell = new T.MeshStandardMaterial({ color: 0xbcbcbc });
        for (const [x, y, z, w, h, d] of [
            [0, 1.5, -0.05, 7, 3, 0.1],
            [0, -0.05, 2.5, 7, 0.1, 5],
            [0, 3.05, 2.5, 7, 0.1, 5],
            [-3.5, 1.5, 2.5, 0.1, 3, 5],
            [3.5, 1.5, 2.5, 0.1, 3, 5],
            [0, 1.5, 5, 7, 3, 0.1],
        ]) {
            const mesh = new T.Mesh(new T.BoxGeometry(w, h, d), shell);
            mesh.position.set(x, y, z);
            scene.add(mesh);
        }
    } else throw new Error('Unknown scene ' + id);
    return { scene, camera, probes, boxes, controls: orbitCamera(renderer, camera, target) };
}
