import { mrt, normalView, output, packNormalToRGB, pass } from 'three/tsl';
import { NodeMaterial, QuadMesh, type PointLight, type Mesh, type Node, type Object3D } from 'three/webgpu';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import { ddgi, giAlbedo, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT } from '../../../../packages/three/src/composite.ts';
import { screenInputs } from '../../../../packages/three/src/screen-inputs.ts';
import { ThreeGI } from '../../../../packages/three/src/three-gi.ts';
import { loadScene } from '../../../../apps/viewer/src/scene/load-scene.ts';
import { assert } from '../../client.ts';
import { HdrReader, advanceThreeFrame, findManifest, shotCamera } from '../three-composite-shared/composite-check.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { HASH_GRID_COUNTER } from '../../../../packages/cache/src/world-cache/capacity.ts';

const SIZE = { width: 1280, height: 720 };

// Independent, two-bounce, scene-linear RGB means. See README for the reference and tolerances.
const A = [0.478243, 0.393569, 0.302835];
const B = [0.307358, 0.319468, 0.305401];

async function readWork(device: GPUDevice, source: GPUBuffer) {
    const size = 64;
    const page = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(source, 0, page, 0, size);
        device.queue.submit([encoder.finish()]);
        await page.mapAsync(GPUMapMode.READ);
        const counts = new Uint32Array(page.getMappedRange());
        const c = HASH_GRID_COUNTER;
        return {
            first: counts[c.visibilityCount0],
            second: counts[c.visibilityCount1],
            resolved: counts[c.resolveCount],
            overflow: counts[c.bucketOverflowCount],
        };
    } finally {
        page.destroy();
    }
}

await runThreePage(async ({ device, renderer, data }) => {
    const manifest = findManifest('two-room');
    assert(manifest.environment.type === 'none', 'The reference assumes no sky');
    const loaded = await loadScene(manifest, () => {}, { maxTextureSize: 1024 });
    const active = loaded.manifestLights.filter((lamp) => lamp.intensity > 0);
    const a = active[0] as PointLight;
    assert(active.length === 1 && a.isPointLight && a.distance === 14 && a.intensity === 12, 'Unexpected lamp A');
    assert(a.position.x === 2 && a.position.y === 2.45 && a.position.z === 2, 'Check the reference lamp position');
    assert(a.color.r === 1 && a.color.g === 0.96 && a.color.b === 0.88, 'Check the reference spectrum');
    a.distance = 0;
    const b = a.clone();
    b.position.set(3.38, 1.75, 0.72);
    b.color.setRGB(0.74, 0.88, 1);
    loaded.scene.add(b);
    const content = new Set<Object3D>();
    loaded.content.traverse((object) => content.add(object));
    loaded.scene.traverse((object) => {
        if ((object as Mesh).isMesh && !content.has(object)) object.userData.giContributes = false;
    });
    const camera = shotCamera(manifest, SIZE.width, SIZE.height);
    const platform = new GIPlatformImpl(device, { label: 'Two-room response' });
    const field = platform.addTechnique(new RadianceCacheTechnique({
        useMultibounce: true,
        secondBounce: 'gi1-rays',
        cellShading: 'per-hit',
        worldCache: 'gi1-hash-grid',
        ssgi: false,
        hashGridCacheNumBuckets: 12,
        hashGridCacheNumTilesPerBucket: 6,
    }));
    platform.setOutput(field);
    const preparing = platform.prepare();
    await new Promise((resolve) => setTimeout(resolve, 0));
    const gi = new ThreeGI(platform, loaded.scene, { preparing, budget: { units: 0 }, environment: { type: 'none' } });
    gi.update(camera, 0);
    await preparing;
    gi.update(camera, 0);
    await platform.rays.whenBuilt();

    const scene = pass(loaded.scene, camera);
    const stage = screenInputs(scene, gi);
    scene.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView), ...stage.outputs }));
    const lit = ddgi(scene, gi, { occlusion: false });
    const direct = scene.getTextureNode('output');
    const material = new NodeMaterial();
    material.fragmentNode = stage.encodeBefore(lit as unknown as Node);
    const quad = new QuadMesh(material);
    const reader = new HdrReader(renderer, SIZE.width, SIZE.height);
    const records = [];
    try {
        for (const [name, u, v, count] of [
            ['warm', 1, 1, 132], ['onlyB', 0, 1, 32], ['both', 1, 1, 32],
            ['onlyA', 1, 0, 32], ['quarterB', 1, 0.25, 32], ['off', 0, 0, 32], ['restore', 1, 1, 96],
        ] as const) {
            a.intensity = 12 * u;
            b.intensity = 11 * v;
            const target = A.map((value, i) => value * u + B[i] * v);
            for (let draw = 1; draw <= count; draw++) {
                gi.update(camera, 1 / 60);
                advanceThreeFrame(renderer);
                renderer.setRenderTarget(null);
                quad.render(renderer);
                await device.queue.onSubmittedWorkDone();
                if (draw !== count && (name === 'warm' || ![1, 6, 32].includes(draw))) continue;

                const cache = field.worldCache!;
                const frame = platform.stats.frame;
                assert(cache.secondBounceInUse === 'gi1-rays' && field.probes?.frameIndex === frame, 'Wrong route or frame');
                const work = await readWork(device, cache.buffers.tileWords);
                assert(work.first > 0 && work.second > 0 && work.resolved > 0 && !work.overflow, JSON.stringify(work));
                // Read the same Three frame twice. Neither read may tick GI.
                const base = await reader.read(direct as unknown as Node, false);
                const result = await reader.read(lit as unknown as Node, false);
                assert(platform.stats.frame === frame, 'Readback advanced GI');
                const mean = [0, 0, 0];
                for (let i = 0; i < result.length; i += 4) {
                    for (let c = 0; c < 3; c++) mean[c] += result[i + c] - base[i + c];
                }
                for (let c = 0; c < 3; c++) {
                    mean[c] /= SIZE.width * SIZE.height;
                    assert(Number.isFinite(mean[c]), 'Nonfinite indirect light');
                    // Bound late error without baking the current lag into the test.
                    if (draw === count || draw === 32) {
                        const limit = name === 'off' ? 0.1 * (A[c] + B[c]) : 0.25 * target[c];
                        assert(Math.abs(mean[c] - target[c]) < limit, name + ' draw ' + draw + ' RGB ' + mean.join(','));
                    }
                }
                records.push({ name, draw, frame, mean, target, work });
            }
        }
        data.response = records;
    } finally {
        reader.dispose();
        lit.dispose();
        material.dispose();
        stage.dispose();
        scene.dispose();
        gi.dispose();
        platform.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}, SIZE);
