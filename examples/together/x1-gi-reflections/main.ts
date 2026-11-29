/**
 * GI and reflections, each light path counted once. GI here is diffuse
 * light; the reflections are a separate layer from pmndrs's own
 * `@pmndrs/reflections`: box-projected probes, screen-space reflections and
 * a ray-traced fallback, denoised by `denoiser/ffx`.
 *
 * One frame is one `reflections.render(camera)`, in place of
 * `renderer.render(scene, camera)`:
 * 1. the reflections' G-buffer draws the scene, lit by three. GI is per
 *    fragment (`DDGIVolume.start`), so GI's frame runs inside that render
 *    (its render-time update, once per frame) and the G-buffer's lit image
 *    holds GI's diffuse light;
 * 2. the screen-space trace, and rays for its misses through the BVH;
 * 3. the denoiser;
 * 4. the composite: the lit image, minus the environment specular three put
 *    in (read back exactly from the G-buffer), plus the reflection with the
 *    same weight.
 *
 * gi's own composite (`ddgi()`) isn't used: it needs its own scene pass,
 * and the reflections draw the scene through theirs.
 *
 * The probes are this page's: one box-projected probe on the room's walls,
 * baked once GI is warm, so the capture sees the room lit by GI. The scene
 * has no roughness, so the page polishes the floor and the mirror.
 */

import * as THREE from 'three/webgpu';
import GUI from 'three/addons/libs/lil-gui.module.min.js';
import { select, uniform, vec3, vec4 } from 'three/tsl';
import { DDGIVolume } from '@pmndrs/gi/three';
import { installCubeArraySupport, ReflectionProbe, ReflectionProbes, Reflections } from '@pmndrs/reflections/three';
import { FfxReflectionDenoiser } from 'denoiser/ffx';
import { GLOSS_ROOM_MATERIALS, GLOSS_ROOM_SIZE_M } from '../../../scenes/src/procedural/gloss-room.ts';
import { createRendererAndDevice } from '../../shared/renderer.ts';
import { loadScene } from '../../shared/scene.ts';
import { showStats } from '../../shared/stats.ts';
import { createWipe, type Wipe } from '../../shared/wipe.ts';

// The reflections' passes are their own anti-aliasing-free full-screen work, so the canvas has no multisampling.
const { renderer, device } = await createRendererAndDevice({ antialias: false });
const { scene, camera, controls, probes: probeBox } = loadScene('gloss-room', renderer);

// Polish the floor and the mirror (scene data has no roughness).
const material = (name: string): THREE.MeshStandardMaterial => {
    let found: THREE.MeshStandardMaterial | undefined;
    scene.traverse((object) => {
        if (object instanceof THREE.Mesh && object.material.name === name) found = object.material;
    });
    return found!;
};
const floor = material(GLOSS_ROOM_MATERIALS.floor);
floor.roughness = 0.08;
material(GLOSS_ROOM_MATERIALS.mirror).roughness = 0.02;

// GI: diffuse light per fragment, in every lit render, the reflections' own included.
const volume = DDGIVolume.fromSettings(probeBox);
scene.add(volume);
await volume.start(renderer, scene, { camera });

// One probe for the room: reflections box-projected onto its walls. Its influence reaches past them, so the walls
// and floor sit well inside it. Baked now, with GI warm.
await installCubeArraySupport(renderer);
const [width, height, depth] = GLOSS_ROOM_SIZE_M;
const probe = new ReflectionProbe(width + 1, height + 1, depth + 1);
probe.position.set(width / 2, height / 2, depth / 2);
probe.projectionSize = new THREE.Vector3(width, height, depth);
const probes = new ReflectionProbes();
probes.add(probe);
scene.add(probes);
probes.bake(renderer, scene);

const reflections = await Reflections.create(renderer, scene, {
    probes,
    rayTracing: true,
    denoiser: (gpu, { roughnessThreshold }) => new FfxReflectionDenoiser(gpu, { roughnessThreshold: roughnessThreshold ** 2 }),
    timestamps: device.features.has('timestamp-query'),
});

// The pictures, from the composite's own terms (all linear HDR; the pipeline tone-maps):
// - with reflections: the composite (`final`), or with probes only, three's own lit image (it lights with the probes);
// - GI only: the lit image without the environment specular three put in (`weight` × `probeSpecular`);
// - reflections only: the specular layer, `weight` × the reflection.
// GI only + reflections only = with reflections: no light is in both.
const parts = reflections.hybrid.composite();
const SOURCES = { probes: 0, 'probes + screen space': 1, 'probes + screen space + traced': 2 } as const;
const source = uniform(2);
const probesOnly = source.equal(0);
const withReflections = select(probesOnly, parts.lit, parts.final.rgb);
const reflectionLayer = parts.weight.mul(select(probesOnly, parts.probeSpecular, parts.specular));
const giOnly = parts.lit.sub(parts.weight.mul(parts.probeSpecular)).max(0);
const SHOWS = { 'wipe: GI only | GI + reflections': 3, 'GI + reflections': 0, 'GI only': 1, 'reflections only': 2 } as const;
const show = uniform(3);
const picture = select(show.equal(1), giOnly, select(show.equal(2), reflectionLayer, withReflections));

let wipe: Wipe | null = null;
function setShow(value: number): void {
    show.value = value;
    const wiping = value === SHOWS['wipe: GI only | GI + reflections'];
    if (wiping && !wipe) wipe = createWipe(renderer.domElement, { labels: ['GI only', 'GI + reflections'], controls });
    if (!wiping && wipe) {
        wipe.dispose();
        wipe = null;
    }
    reflections.pipeline.outputNode = wipe ? wipe.node(vec4(vec3(giOnly), 1), vec4(vec3(withReflections), 1)) : vec4(vec3(picture), 1);
    reflections.pipeline.needsUpdate = true;
}

const settings = { show: 3, source: 2, denoise: true, roughness: floor.roughness };
const gui = new GUI({ title: 'GI and reflections' });
gui.add(settings, 'show', SHOWS).name('show').onChange(setShow);
gui.add(settings, 'source', SOURCES)
    .name('reflections from')
    .onChange((value: number) => {
        source.value = value;
        reflections.ssr.rayTracing = value === SOURCES['probes + screen space + traced'];
    });
gui.add(settings, 'denoise').name('denoiser (temporal)').onChange((on: boolean) => (reflections.hybrid.denoise = on));
gui.add(settings, 'roughness', 0, 1, 0.01).name('floor roughness').onChange((value: number) => (floor.roughness = value));
setShow(settings.show);

// The stats line: GI's own numbers, and the reflections' trace time.
let traceNote = '';
if (device.features.has('timestamp-query')) {
    setInterval(() => {
        void reflections.ssr.readTimings().then((timings) => {
            const total = timings.get('total');
            traceNote = total === undefined ? '' : `reflection trace ${total.toFixed(2)} ms GPU`;
        });
    }, 1000);
}
showStats(volume, { note: () => traceNote });

renderer.setAnimationLoop(() => reflections.render(camera));
