/**
 * Issue #96: a rough metal inside GI's volume gets the light its specular
 * lobe scatters more than once.
 *
 * The furnace room (every surface emits 0.25 and reflects 0.5, so the
 * radiance is 0.5 from every direction, everywhere) through the three
 * adapter, with DDGI on the room's volume and a `scene.environment` of the
 * same flat 0.5, which is what three reflects. Two white metal spheres stand
 * in it, at roughness 1 and 0.5.
 *
 * **The known answer.** A white metal reflects all the light that reaches
 * it, however rough, so in a furnace it shows the furnace's radiance: 0.5. A
 * path tracer converges to that. three gets there in two parts (r187
 * `PhysicalLightingModel.indirectSpecular`): `radiance × F_ss` from the
 * environment map, and `F_ms × irradiance / π` for the light scattered more
 * than once, with `F_ss + F_ms = 1` for a white metal. Inside GI's volume
 * the environment's irradiance is faded out (GI replaces its diffuse light),
 * so the second part must come from GI's irradiance instead. Before #96 it
 * didn't, and the sphere read `0.5 × F_ss`: about 0.6 of the answer at
 * roughness 1.
 *
 * Checked on each sphere's pixels: the mean radiance against 0.5, with GI
 * per fragment and through the composite (`ddgi()`), within `TOLERANCE`.
 * Reported: the walls' mean, which says how far the field has converged.
 */

import { DataTexture, EquirectangularReflectionMapping, FloatType, Mesh, MeshStandardMaterial, RGBAFormat, SphereGeometry, type Node } from 'three/webgpu';
import { assert } from '../../client.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { CompositeRoutes, HdrReader, loadCompositeScene, luminanceAt } from '../three-composite-shared/composite-check.ts';

const SIZE = { width: 960, height: 540 } as const;
/** The furnace's radiance: emission 0.25 / (1 − albedo 0.5). */
const FURNACE_RADIANCE = 0.5;
/** GI frames, every probe each frame: DDGI's adaptive hysteresis needs about 30 s of its clock to settle (the furnace pages). */
const GI_FRAMES = 1800;
const PROBES_PER_FRAME = 4096;
/** How far a sphere's mean may be from the furnace's radiance. */
const TOLERANCE = 0.03;
const ROUGHNESSES = [1, 0.5] as const;

await runThreePage(async (context) => {
    const { renderer, data, log } = context;
    const scene = await loadCompositeScene(context.device, 'furnace-room', { ...SIZE, giFrames: GI_FRAMES, probesPerFrame: PROBES_PER_FRAME, log });

    // What three reflects: the same flat radiance as the room's.
    const environment = new DataTexture(new Float32Array(16).fill(FURNACE_RADIANCE), 2, 2, RGBAFormat, FloatType);
    environment.mapping = EquirectangularReflectionMapping;
    environment.needsUpdate = true;
    scene.scene.environment = environment;

    const spheres = ROUGHNESSES.map((roughness, index) => {
        const sphere = new Mesh(new SphereGeometry(0.45, 64, 32), new MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness }));
        sphere.name = `white metal, roughness ${roughness}`;
        sphere.position.set(2.2 + index * 1.1, 0.95, 1.9 - index * 0.5);
        // Added after the field froze, and kept out of GI so the room stays a furnace.
        sphere.userData.giContributes = false;
        scene.scene.add(sphere);
        return sphere;
    });
    // A paused GI frame: ThreeGI sees the environment and turns coverage on, without touching the field.
    scene.threeGI.update(scene.camera, 0);
    assert(scene.threeGI.light.computeCoverage, 'GI computes no coverage with scene.environment set');

    const routes = new CompositeRoutes(scene);
    for (const scenePass of [routes.perFragmentPass, routes.compositePass]) await scenePass.compileAsync(renderer);
    const reader = new HdrReader(renderer, SIZE.width, SIZE.height);
    const perFragmentNode = routes.perFragmentPass as unknown as Node;
    const compositeNode = routes.composite as unknown as Node;
    await reader.warm(perFragmentNode);
    await reader.warm(compositeNode);
    const perFragment = await reader.read(perFragmentNode);
    const composite = await reader.read(compositeNode);

    /** Pixels whose colour changes when `object` is hidden: what it covers. */
    const coveredBy = async (object: Mesh): Promise<Uint8Array> => {
        object.visible = false;
        const without = await reader.read(perFragmentNode);
        object.visible = true;
        const mask = new Uint8Array(without.length / 4);
        for (let pixel = 0; pixel < mask.length; pixel++) mask[pixel] = Math.abs(luminanceAt(perFragment, pixel) - luminanceAt(without, pixel)) > 1e-5 ? 1 : 0;
        return mask;
    };
    const meanOver = (image: Float32Array, mask: Uint8Array): { mean: number; pixels: number } => {
        let sum = 0;
        let pixels = 0;
        for (let pixel = 0; pixel < mask.length; pixel++) {
            if (!mask[pixel]) continue;
            sum += luminanceAt(image, pixel);
            pixels++;
        }
        return { mean: pixels > 0 ? sum / pixels : NaN, pixels };
    };

    // The room itself, for the record: every pixel no sphere covers.
    const masks: Uint8Array[] = [];
    for (const sphere of spheres) masks.push(await coveredBy(sphere));
    const walls = new Uint8Array(masks[0].length);
    for (let pixel = 0; pixel < walls.length; pixel++) walls[pixel] = masks.some((mask) => mask[pixel]) ? 0 : 1;
    const wallMean = meanOver(perFragment, walls).mean;
    data.wallsAgainstFurnace = wallMean / FURNACE_RADIANCE;
    log(`the room's walls read ${(wallMean / FURNACE_RADIANCE).toFixed(4)} of the furnace's radiance (${FURNACE_RADIANCE})`);

    const results: Record<string, { perFragment: number; composite: number; pixels: number }> = {};
    spheres.forEach((sphere, index) => {
        const perFragmentMean = meanOver(perFragment, masks[index]);
        const compositeMean = meanOver(composite, masks[index]);
        results[sphere.name] = { perFragment: perFragmentMean.mean / FURNACE_RADIANCE, composite: compositeMean.mean / FURNACE_RADIANCE, pixels: perFragmentMean.pixels };
        log(
            `${sphere.name}: ${(results[sphere.name].perFragment).toFixed(4)} of the furnace's radiance with GI per fragment, ${(results[sphere.name].composite).toFixed(4)} through the composite (${perFragmentMean.pixels} pixels)`,
        );
    });
    data.spheres = results;

    reader.dispose();
    scene.threeGI.dispose();
    scene.platform.dispose();

    for (const [name, result] of Object.entries(results)) {
        assert(result.pixels > 1000, `${name} covers only ${result.pixels} pixels`);
        assert(Math.abs(result.perFragment - 1) <= TOLERANCE, `${name}, GI per fragment: ${result.perFragment.toFixed(4)} of the furnace's radiance, more than ${TOLERANCE * 100}% from 1`);
        assert(Math.abs(result.composite - 1) <= TOLERANCE, `${name}, through the composite: ${result.composite.toFixed(4)} of the furnace's radiance, more than ${TOLERANCE * 100}% from 1`);
    }
}, SIZE);
