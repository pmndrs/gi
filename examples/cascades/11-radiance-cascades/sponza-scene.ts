import * as THREE from 'three/webgpu';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { REPLAY_FRAMES, type CameraPose } from './scene.ts';

/**
 * The Sponza of the Three.js demo this work started from
 * (`pmndrs/upscaler`, `examples/s5-radiance-cascades`, which took it from the
 * Three.js pull request's example): the paper authors' flat-colour Sponza
 * with a red and a cyan curtain that glow, under a sun and a sky picture.
 * Everything here is that demo's, so the Three.js arm on this scene is the
 * demo, and the rebuilt solver beside it gets the same scene object.
 *
 * The files are read from the same pinned public addresses the demo reads
 * them from; nothing of Sponza is in this repository.
 */
const SPONZA_URL = 'https://raw.githubusercontent.com/zalo/three.js/54250617f2724d034909080e576cfe3c6ab1a8b3/examples/models/gltf/Sponza.glb';
const SKY_URL = 'https://raw.githubusercontent.com/mrdoob/three.js/r186/examples/textures/equirectangular/blouberg_sunrise_2_1k.hdr';
const DRACO_DECODER_URL = 'https://www.gstatic.com/draco/versioned/decoders/1.5.7/';

/** The demo's camera, vertical field of view and exposure for Sponza. */
export const SPONZA_FOV_DEGREES = THREE.MathUtils.radToDeg(1.15);
export const SPONZA_EXPOSURE = 0.3;
/**
 * The demo's distance for Sponza, of which the finest level of detail
 * reaches an eighth (`probeLayout()` in the demo).
 */
export const SPONZA_LEVEL_DISTANCE = 8;

const DEMO_CAMERA = new THREE.Vector3(-9.372, 6.134, -0.945);
const DEMO_TARGET = new THREE.Vector3(0.879, -0.457, 0.136).multiplyScalar(6).add(DEMO_CAMERA);
/** Eye height of the walk, above the model's lowest point. */
const EYE_HEIGHT = 1.7;

export async function makeSponza() {
    const [gltf, sky] = await Promise.all([
        new GLTFLoader().setDRACOLoader(new DRACOLoader().setDecoderPath(DRACO_DECODER_URL)).loadAsync(SPONZA_URL),
        new HDRLoader().loadAsync(SKY_URL),
    ]);
    sky.mapping = THREE.EquirectangularReflectionMapping;
    const model = gltf.scene;
    model.traverse(object => {
        const mesh = object as THREE.Mesh;
        if (!mesh.isMesh) return;
        mesh.castShadow = mesh.receiveShadow = true;
        const material = mesh.material as THREE.MeshStandardMaterial;
        // The authors' emitters times their albedo of 0.7, as the demo sets them.
        if (material.name === 'emitter_red') material.emissive.setRGB(1, 0, 0).multiplyScalar(10 * 0.7);
        if (material.name === 'emitter_cyan') material.emissive.setRGB(0, 1, 1).multiplyScalar(7 * 0.7);
    });
    const scene = new THREE.Scene();
    scene.background = sky;
    scene.add(model);

    const box = new THREE.Box3().setFromObject(model);
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const sun = new THREE.DirectionalLight(0xffffff, 10 * Math.PI);
    sun.castShadow = true;
    sun.shadow.mapSize.setScalar(4096);
    const shadowCamera = sun.shadow.camera;
    shadowCamera.left = shadowCamera.bottom = -sphere.radius;
    shadowCamera.right = shadowCamera.top = sphere.radius;
    shadowCamera.near = 0.5;
    shadowCamera.far = sphere.radius * 2 + 1;
    sun.shadow.bias = -0.0002;
    sun.shadow.normalBias = 0.02;
    sun.position.copy(new THREE.Vector3(0.5, 1, 0.1).normalize().multiplyScalar(sphere.radius + 0.5).add(sphere.center));
    sun.target.position.copy(sphere.center);
    // Nothing moves, so the shadow map is drawn once.
    sun.shadow.autoUpdate = false;
    sun.shadow.needsUpdate = true;
    scene.add(sun, sun.target);

    const centre = box.getCenter(new THREE.Vector3());
    const half = box.getSize(new THREE.Vector3()).multiplyScalar(0.5);
    // The atrium runs along the model's longer horizontal side.
    const alongX = half.x >= half.z;
    const eye = new THREE.Vector3(), ahead = new THREE.Vector3();
    /** Where the walk is at an angle of its loop: up and down the middle of the ground floor, clear of the vases at its sides. */
    function walk(angle: number, into: THREE.Vector3) {
        const long = 0.62 * (alongX ? half.x : half.z) * Math.cos(angle);
        const short = 0.02 * (alongX ? half.z : half.x) * Math.sin(angle);
        return into.set(centre.x + (alongX ? long : short), box.min.y + EYE_HEIGHT, centre.z + (alongX ? short : long));
    }

    /**
     * `'receiver'` is the demo's opening view, from the upper gallery. `'rail'`
     * walks the ground floor's length and back in one replay, looking where
     * it goes with a slow swing from side to side and up, so the picture both
     * moves and turns: the case a still view cannot judge.
     */
    function pose(camera: THREE.PerspectiveCamera, frame: number, view: CameraPose) {
        if (view === 'receiver') {
            camera.position.copy(DEMO_CAMERA);
            camera.lookAt(DEMO_TARGET);
            return;
        }
        const angle = (frame / REPLAY_FRAMES) * 2 * Math.PI;
        camera.position.copy(walk(angle, eye));
        walk(angle + 0.35, ahead);
        const swing = Math.sin(angle * 3);
        ahead.y += 1.2 + 1.5 * Math.sin(angle * 2);
        if (alongX) ahead.z += 2.5 * swing;
        else ahead.x += 2.5 * swing;
        camera.lookAt(ahead);
    }

    /** Sponza's light does not change over the replay. */
    function light(): string {
        return 'sun and curtains';
    }
    return { scene, pose, light };
}
