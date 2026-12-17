/**
 * Where the balls land: Sponza's atrium, served by the site, or the repo's
 * small procedural `courtyard` when it can't be loaded (or with
 * `?place=courtyard`).
 *
 * Each place gives the three scene, its camera, the DDGI box around it, the
 * boxes the physics collides with, and where a thrown ball comes from and
 * may land.
 *
 * **Sponza** is Intel's New Sponza with its curtains add-on, as
 * scenes/manifests/sponza.json combines them (both at the origin, in
 * metres), from the `@pmndrs/sponza` package's web copy (its `standard`
 * base and `curtains` add-on, sponza-files.ts), which the site serves under
 * `assets/sponza/` (tools/examples/sponza-package.ts; issue #192). Its sun,
 * sky, probe box and exposure are the manifest's.
 *
 * Its collision boxes were measured from the 1k conversion of Intel's
 * packages (the package's `standard` base keeps that geometry; its curtains
 * are simplified, but fill the same bounds): its
 * triangles that cross the band 0.3 to 2.4 m above the floor, mapped on a
 * 0.1 m grid of the floor plan, give the walls and piers; the lowest
 * triangle above the floor, per 0.1 m along each colonnade, gives the
 * curtains' openings; the lowest triangle over each cell gives the vaults.
 * The ground floor, long axis along x, floor at y = 0:
 * - The atrium, open to the sky over x −7.5 to +7.75, is the strip between
 *   the two colonnades (z −3.75 to −2.6 and +2.5 to +3.65, x −8.65 to
 *   +8.9). Each colonnade is five piers, a column with a curtain drawn to
 *   the floor on each side, and four bays between them. In each bay the
 *   curtains hang open: about 1.0 m above the floor at the bay's sides, up
 *   to about 2.9 m in its middle. A ball that fits rolls through into the
 *   arcade behind.
 * - The ground-floor arcade runs along both long sides (to the outer walls'
 *   faces at z −6.0 and +5.85) and across both ends, under vaults whose
 *   lowest point is about 3.8 to 4.8 m (taken as 4.2 m).
 * - The west end: the arcade's end wall at x −11.0, with an opening
 *   (z −2.55 to +2.5) into a bay that ends at x −15.7, where the lion-head
 *   fountain stands (x −15.7 to −14.9, z −1.1 to +1.05, 3.55 m high).
 * - The east end: curtains drawn across both sides of the atrium's end
 *   (x 7.6 to 8.15, z −2.75 to −1.15 and +1.25 to +2.6), the middle open
 *   into a hall that runs to x 19.0. Past x 14.6 on the south side and
 *   past x 11.6 on the north are rooms: the balls stop there.
 * - Above: the first-floor gallery's floor is at about 6 m, its railing
 *   about 7 m; the roof's edge is at about 16 to 17 m. The colonnades'
 *   boxes run up to 18 m, so a ball can't leave the atrium.
 */

import * as THREE from 'three/webgpu';
import { SkyMesh } from 'three/addons/objects/SkyMesh.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import type { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { DDGIVolumeSettings } from '@pmndrs/gi/ddgi';
import { manifestLightToSceneLight, type SceneManifest } from '../../../scenes/src/manifest.ts';
import { lightToThree } from '../../../scenes/src/three-scene.ts';
import sponzaManifest from '../../../scenes/manifests/sponza.json';
import { COURTYARD_HALF_SIZE_M, COURTYARD_WALL_HEIGHT_M, COURTYARD_WALL_THICKNESS_M, GATEWAY_CENTRE_X_M, GATEWAY_HEIGHT_M, GATEWAY_WIDTH_M } from '../../../scenes/src/procedural/courtyard.ts';
import { orbitCamera } from '../../shared/renderer.ts';
import { loadScene } from '../../shared/scene.ts';
import type { Box } from './physics.ts';
import { SPONZA_PARTS, SPONZA_SITE_FOLDER } from './sponza-files.ts';

/** The package's files the site serves (sponza-files.ts), and the credit the licence asks for (the package's README). */
const SPONZA_FILES = SPONZA_PARTS.map((part) => `${import.meta.env.BASE_URL}${SPONZA_SITE_FOLDER}/${part}`);
export const SPONZA_CREDIT = {
    text: 'Sponza: Intel Sponza (2022), Intel Corporation, with its curtains add-on by the Sponza Addon Package Crew. Commissioned by Frank Meinl, sponsored by Anton Kaplanyan. CC BY 4.0 with Intel\'s preface ("For personal use and educational use. Limited commercial use for marketing and print purposes."). Optimised for the web by pmndrs (@pmndrs/sponza).',
    href: 'https://www.npmjs.com/package/@pmndrs/sponza',
};

export interface Place {
    readonly name: 'sponza' | 'courtyard';
    readonly scene: THREE.Scene;
    readonly camera: THREE.PerspectiveCamera;
    readonly controls: OrbitControls;
    /** The DDGI box: around the courtyard and what the camera sees of it. */
    readonly probes: DDGIVolumeSettings;
    /** What the balls collide with. */
    readonly boxes: readonly Box[];
    /** A thrown ball's start, where it lands and its flight time, for a ball of `radius`; `aim` is a floor point to aim near, if any. */
    throwPath(radius: number, aim: THREE.Vector3 | null): { from: THREE.Vector3; to: THREE.Vector3; seconds: number };
    /** The floor's height, for aiming. */
    readonly floorY: number;
    /** Camera views to pick from in the panel, the first the one the page opens on. */
    readonly views: readonly PlaceView[];
}

/** A camera view: where the camera stands and what it orbits round. */
export interface PlaceView {
    readonly label: string;
    readonly position: readonly [number, number, number];
    readonly target: readonly [number, number, number];
}

const box = (min: [number, number, number], max: [number, number, number]): Box => ({ min, max });
const random = THREE.MathUtils.randFloat;

/** Sponza's ground floor (see the comment at the top). */
const TOP = 18;
const VAULT = 4.2;
const OPEN_X: readonly [number, number] = [-7.5, 7.75];
/** The colonnades' faces on the atrium side. */
const ATRIUM_Z: readonly [number, number] = [-2.6, 2.5];
/** Each colonnade: its z extent, and its piers along x (a column and its drawn curtains, floor to top); the bays are the gaps. */
const COLONNADES: ReadonlyArray<{ z: readonly [number, number]; piers: ReadonlyArray<readonly [number, number]> }> = [
    {
        z: [-3.75, -2.6],
        piers: [
            [-8.65, -6.85],
            [-5.1, -3.3],
            [-0.85, 1.25],
            [3.1, 5.25],
            [7.0, 8.9],
        ],
    },
    {
        z: [2.5, 3.65],
        piers: [
            [-8.65, -6.75],
            [-5.05, -2.85],
            [-1.05, 1.05],
            [3.35, 5.35],
            [7.05, 8.9],
        ],
    },
];
/** A bay's curtains: their lowest edge at a share t of the way from the bay's side (0) to its middle (1), measured 1.0 m to 2.9 m. */
const curtainEdge = (t: number): number => 1.0 + 1.9 * t * t;
const BAY_STEP = 0.2;

/** A colonnade's boxes: its piers whole, and each bay's curtains as 0.2 m steps from their edge up. */
function colonnadeBoxes({ z, piers }: (typeof COLONNADES)[number]): Box[] {
    const boxes = piers.map(([x0, x1]) => box([x0, 0, z[0]], [x1, TOP, z[1]]));
    for (let pier = 0; pier + 1 < piers.length; pier++) {
        const [start, end] = [piers[pier][1], piers[pier + 1][0]];
        const [middle, half] = [(start + end) / 2, (end - start) / 2];
        for (let x = start; x < end - 1e-6; x += BAY_STEP) {
            const right = Math.min(end, x + BAY_STEP);
            const t = 1 - Math.abs((x + right) / 2 - middle) / half;
            boxes.push(box([x, curtainEdge(t), z[0]], [right, TOP, z[1]]));
        }
    }
    return boxes;
}

const SPONZA_BOXES: readonly Box[] = [
    box([-17, -2, -7], [21, 0, 7]), // the floor
    // The outer walls, and the west end's wall with its opening.
    box([-17, 0, -7], [21, TOP, -6.0]),
    box([-17, 0, 5.85], [21, TOP, 7]),
    box([-17, 0, -7], [-11.0, TOP, ATRIUM_Z[0] + 0.05]),
    box([-17, 0, ATRIUM_Z[1]], [-11.0, TOP, 7]),
    box([-17, 0, -7], [-15.7, TOP, 7]),
    box([-15.7, 0, -1.1], [-14.9, 3.55, 1.05]), // the lion-head fountain
    // The east end: the curtains across the atrium's end, and the rooms past the hall.
    box([7.6, 0, -2.75], [8.15, VAULT, -1.15]),
    box([7.6, 0, 1.25], [8.15, VAULT, 2.6]),
    box([14.6, 0, -7], [21, TOP, -4.0]),
    box([19.0, 0, -7], [21, TOP, 1.4]),
    box([11.6, 0, 1.4], [21, TOP, 7]),
    ...COLONNADES.flatMap(colonnadeBoxes),
    // The vaults: everywhere but the open atrium.
    box([-17, VAULT, -7], [OPEN_X[0], TOP, 7]),
    box([OPEN_X[1], VAULT, -7], [21, TOP, 7]),
    box([OPEN_X[0], VAULT, -7], [OPEN_X[1], TOP, ATRIUM_Z[0]]),
    box([OPEN_X[0], VAULT, ATRIUM_Z[1]], [OPEN_X[1], TOP, 7]),
];

/**
 * Sponza from the site's copy, lit as its manifest says. Throws if it can't be loaded.
 * `files` are the copy's two parts (SPONZA_PARTS); the page loads the site's own, and the
 * `x3-frame-time` GPU page passes the package's files, or another build laid out like it, to time them.
 */
export async function loadSponza(renderer: THREE.WebGPURenderer, onProgress: (share: number) => void, files: readonly string[] = SPONZA_FILES): Promise<Place> {
    const manifest = sponzaManifest as unknown as SceneManifest;
    // Each part is a `.gltf` that names its `.bin` and textures, fetched after it. The loader's own progress
    // covers only the small `.gltf`, so progress counts the files the manager has finished out of those it has
    // been asked for so far (the count grows as each `.gltf` is read).
    const manager = new THREE.LoadingManager();
    manager.onProgress = (_url, loaded, total) => onProgress(loaded / total);
    const loader = new GLTFLoader(manager).setMeshoptDecoder(MeshoptDecoder);
    const parts = await Promise.all(files.map((url) => loader.loadAsync(url)));
    const scene = new THREE.Scene();
    for (const part of parts) {
        part.scene.traverse((object) => {
            if (object instanceof THREE.Mesh) {
                object.castShadow = true;
                object.receiveShadow = true;
            }
        });
        scene.add(part.scene);
    }
    // The manifest's sun (its arcade lamp is off) and procedural sky, and its exposure.
    const sunLight = manifest.lights.find((light) => light.type === 'directional');
    if (sunLight) {
        const sun = lightToThree(manifestLightToSceneLight(sunLight), { center: [1.88, 8.81, 2.48], radius: 24 }) as THREE.DirectionalLight;
        scene.add(sun, sun.target);
    }
    if (manifest.environment.type === 'procedural') {
        const sky = new SkyMesh();
        sky.scale.setScalar(1000);
        sky.turbidity.value = manifest.environment.turbidity ?? 3;
        sky.sunPosition.value.set(...manifest.environment.sunDirection).normalize();
        scene.add(sky);
    }
    renderer.toneMappingExposure = 2 ** (manifest.exposureEv ?? 0);

    // The manifest's two bookmarks, the views its Cycles references were rendered from (bench/references/sponza).
    // `upper-gallery`: at the first-floor gallery's height over the atrium's west end, looking down the atrium; aimed
    // lower than the bookmark, at the floor the balls land on. `colonnade-from-the-floor`: standing in the atrium,
    // looking along it at the curtains in both colonnades, aimed as the bookmark is.
    const bookmark = (name: string) => manifest.cameras.find((entry) => entry.name === name) ?? manifest.cameras[0];
    const gallery = bookmark('upper-gallery');
    const floor = bookmark('colonnade-from-the-floor');
    const views: PlaceView[] = [
        { label: 'from the upper gallery', position: gallery.position, target: [8, 1, 0] },
        { label: 'from the floor, at the curtains', position: floor.position, target: floor.target },
    ];
    const camera = new THREE.PerspectiveCamera(gallery.fovYDeg, window.innerWidth / window.innerHeight, 0.05, 2000);
    camera.position.set(...views[0].position);
    const controls = orbitCamera(renderer, camera, new THREE.Vector3(...views[0].target));
    const { center, size, probeSpacing } = manifest.volume;
    return {
        name: 'sponza',
        scene,
        camera,
        controls,
        // The manifest's probe box: the whole building, a probe every metre.
        probes: { center, size, spacing: probeSpacing },
        boxes: SPONZA_BOXES,
        floorY: 0,
        views,
        throwPath(radius, aim) {
            // Over the first-floor gallery's railing (about 7 m) or the roof's edge (about 17 m), on either side, down into the atrium.
            const z = Math.random() < 0.5 ? ATRIUM_Z[0] + radius + 0.05 : ATRIUM_Z[1] - radius - 0.05;
            const height = (Math.random() < 0.6 ? 7.2 : 17.2) + radius;
            const inside = (x: number): number => THREE.MathUtils.clamp(x, OPEN_X[0] + radius, OPEN_X[1] - radius);
            const to = new THREE.Vector3(inside(aim?.x ?? random(-6.5, 6.5)), radius, THREE.MathUtils.clamp(aim?.z ?? random(-2, 2), ATRIUM_Z[0] + radius, ATRIUM_Z[1] - radius));
            // Thrown across and along the atrium, so it lands rolling: some roll on through the curtains or under the end arcades.
            const from = new THREE.Vector3(inside(to.x + (Math.random() < 0.5 ? -1 : 1) * random(1, 4)), height, z);
            return { from, to, seconds: Math.sqrt((2 * (height - to.y)) / 9.81) + 0.25 };
        },
    };
}

/** The repo's procedural courtyard (scenes/src/procedural/courtyard.ts): 10 m square, 2.6 m walls, one gateway. */
export function proceduralCourtyard(renderer: THREE.WebGPURenderer): Place {
    const { scene, camera, controls, probes, lights, sky } = loadScene('courtyard-tree', renderer);
    // Dusk: a low sun on the wall tops and a dim blue sky (GI reads a background colour as a uniform sky), so the glowing balls' light shows.
    const sun = lights[0] as THREE.DirectionalLight;
    const toSun = new THREE.Vector3(-0.9, 0.22, 0.38).normalize();
    sun.position.copy(sun.target.position).addScaledVector(toSun, sun.position.distanceTo(sun.target.position));
    sun.color.setRGB(1, 0.7, 0.45);
    sky?.removeFromParent();
    scene.background = new THREE.Color(0.03, 0.05, 0.1);
    // Above the south-east corner, looking down into the yard.
    const overTheYard: PlaceView = { label: 'over the yard', position: [5.5, 8.5, 9], target: [-0.5, 0, -0.5] };
    camera.position.set(...overTheYard.position);
    controls.target.set(...overTheYard.target);
    controls.update();
    const half = COURTYARD_HALF_SIZE_M;
    const outer = half + COURTYARD_WALL_THICKNESS_M;
    const top = COURTYARD_WALL_HEIGHT_M;
    const gateway = [GATEWAY_CENTRE_X_M - GATEWAY_WIDTH_M / 2, GATEWAY_CENTRE_X_M + GATEWAY_WIDTH_M / 2];
    // The builder's own boxes: the paving, three walls, the south wall either side of the gateway and its lintel, the bench.
    const boxes: Box[] = [
        box([-outer, -0.3, -outer], [outer, 0, outer]),
        box([-outer, -0.3, -outer], [-half, top, outer]),
        box([half, -0.3, -outer], [outer, top, outer]),
        box([-outer, -0.3, -outer], [outer, top, -half]),
        box([-outer, -0.3, half], [gateway[0], top, outer]),
        box([gateway[1], -0.3, half], [outer, top, outer]),
        box([gateway[0], GATEWAY_HEIGHT_M, half], [gateway[1], top, outer]),
        box([-4.4, 0, -half], [-2.6, 0.48, -4.5]),
    ];
    return {
        name: 'courtyard',
        scene,
        camera,
        controls,
        // The scene's suggested box: the yard and its walls, a probe every 0.5 m.
        probes,
        boxes,
        floorY: 0,
        views: [overTheYard],
        throwPath(radius, aim) {
            const inside = half - radius - 0.1;
            const to = new THREE.Vector3(THREE.MathUtils.clamp(aim?.x ?? random(-3.5, 3.5), -inside, inside), radius, THREE.MathUtils.clamp(aim?.z ?? random(-3.5, 3.5), -inside, inside));
            // From 2.5 m outside the west or north wall, 4.5 m up: the walls across from the camera, so a ball is seen coming over.
            const along = random(-3, 3);
            const from = Math.random() < 0.5 ? new THREE.Vector3(-outer - 2.5, 4.5, along) : new THREE.Vector3(along, 4.5, -outer - 2.5);
            return { from, to, seconds: 1.3 };
        },
    };
}
