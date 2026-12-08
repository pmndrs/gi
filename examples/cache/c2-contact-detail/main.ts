/**
 * Contact detail: the radiance cache and DDGI on one view, a wipe between
 * them. The scene is the cabinet row with an open shelf on legs and small
 * boxes where light meets a contact (`cabinet-row-objects`).
 *
 * - Left: the radiance cache on a platform made by hand (`createGI`), with
 *   SHaRC as its world cache, so it needs no volume at all (P6.5's choice
 *   when there is none; docs/internal/design/radiance-cache-variants.md).
 * - Right: DDGI, a `DDGIVolume` over the room with its probes 0.25 m or
 *   0.5 m apart. A new spacing is a new volume: `start` it, swap it in,
 *   dispose the old one.
 * - One scene pass feeds both. Its depth, normals and motion go to the
 *   cache (`screenInputs`); each technique's `ddgi()` composite adds its own
 *   GI to the same pass colour, and `wipe.node` picks a side per pixel (or
 *   shows their difference). three's tone mapping applies to both alike.
 *
 * Two platforms share the scene pass as they are: both GI lights are in the
 * scene, and both composites are in the pipeline's one output node. The
 * composites light every surface here (all opaque Standard materials), so
 * neither light adds GI of its own in the pass.
 *
 * The pass is single-sampled (`antialias: false`): the screen inputs need it.
 */

import * as THREE from 'three/webgpu';
import GUI from 'three/addons/libs/lil-gui.module.min.js';
import { mrt, normalView, output, packNormalToRGB, pass } from 'three/tsl';
import { createGI } from '@pmndrs/gi/core';
import { RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';
import { DDGIVolume, ddgi, giAlbedo, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT, screenInputs, ThreeGI } from '@pmndrs/gi/three';
import { createRendererAndDevice } from '../../shared/renderer.ts';
import { loadScene } from '../../shared/scene.ts';
import { createWipe } from '../../shared/wipe.ts';
import { showCacheStats } from '../../shared/cache-stats.ts';

const { renderer, device } = await createRendererAndDevice({ antialias: false });
const { scene, camera, controls, probes } = loadScene('cabinet-row-objects', renderer);

// Left: the radiance cache. SHaRC carries every bounce on its own, so there is no volume to place.
const gi = createGI(device);
const cache = gi.addTechnique(new RadianceCacheTechnique({ worldCache: 'sharc' }));
gi.setOutput(cache);
const preparing = gi.prepare();
const cacheGI = new ThreeGI(gi, scene, { preparing });
await preparing;

// Right: DDGI, a probe grid over the room, `spacing` metres apart.
async function startDDGI(spacing: number): Promise<DDGIVolume> {
    const next = DDGIVolume.fromSettings({ ...probes, spacing });
    scene.add(next);
    await next.start(renderer, scene);
    return next;
}
const settings = { spacing: 0.25 }; // the scene's own spacing; the panel offers 0.5 m too
let volume = await startDDGI(settings.spacing);

// One scene pass for both pictures. The cache reads its screen inputs; both composites read its colour, albedo and normal.
const pipeline = new THREE.RenderPipeline(renderer);
const scenePass = pass(scene, camera);
const screen = screenInputs(scenePass, cacheGI);
scenePass.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView), ...screen.outputs }));
const cachePicture = screen.encodeBefore(ddgi(scenePass, cacheGI));
const wipe = createWipe(renderer.domElement, { labels: ['radiance cache', 'DDGI'], controls });
function showPictures(): void {
    pipeline.outputNode = wipe.node(cachePicture, ddgi(scenePass, volume));
    pipeline.needsUpdate = true;
}
showPictures();

const gui = new GUI({ title: 'Contact detail' });
gui.add(wipe, 'position', 0.02, 0.98, 0.01).name('wipe position').listen();
gui.add(wipe, 'difference').name('difference |cache − DDGI|');
const spacing = gui.add(settings, 'spacing', { '0.25 m': 0.25, '0.5 m': 0.5 }).name('DDGI probe spacing');
spacing.onChange(async (metres: number) => {
    spacing.disable(); // one new volume at a time
    // The old field keeps showing while the new one warms up.
    const old = volume;
    volume = await startDDGI(metres);
    showPictures();
    scene.remove(old);
    old.dispose();
    spacing.enable();
});

showCacheStats(device, gi, cache, () => `left: radiance cache (SHaRC) · right: DDGI, probes ${(volume.width / volume.resolution.x).toFixed(2)} m apart`);
renderer.setAnimationLoop(() => {
    cacheGI.update(camera); // the cache's world-space work; DDGI updates itself inside the scene pass
    pipeline.render();
});
