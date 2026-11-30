/**
 * Issues #38 and #39: what the GI composite does behind and on glTF BLEND
 * surfaces, measured on `sponza-full`'s cypress view (its first bookmark:
 * blended leaf cards in front of walls and curtains). A manual page:
 *
 *   node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --gpu nvidia --filter three-blend-foliage
 *
 * GLTFLoader gives BLEND materials `transparent = true` and
 * `depthWrite = false`. In the composite's scene pass such a card:
 * - writes `giAlbedo` (0, 0, 0, alpha) with the material's blending, so the
 *   weight of the surface behind keeps its `1 - alpha` share;
 * - writes no depth, so the depth target keeps the surface behind;
 * - writes the pass's `normal` output like any other surface.
 *
 * **#38, the normal behind a card.** Per pixel a blended surface covers:
 * - the `normal` target with the cards against the same pass drawn without
 *   transparent objects (the surface behind), and the depth of both (equal
 *   where the card wrote none);
 * - the composite's own term (composite minus the pass's colour) as it is,
 *   against what it should be: the term of the pass without transparent
 *   objects (the surface behind, with its own normal and depth) times the
 *   share of its weight the cards leave, `giAlbedo with / giAlbedo without`.
 * Reported by the cards' alpha (1 - that share): the gaps between leaves
 * (alpha under 0.1), the edges, and the leaves (over 0.9, where the weight
 * behind is nearly 0 and the normal can't matter).
 *
 * **#39, the blended leaves through the upscaler.** Everything GI adds (the
 * composite minus a pass drawn without the GI light, issue #6) on the leaf
 * pixels (alpha over 0.5), each against the full-resolution image:
 * - through `@pmndrs/upscaler` at Performance (the shipping path);
 * - at the upscaler's render scale with no upscaler (drawn at half
 *   resolution and stretched): what the reduced pass alone loses;
 * - through the upscaler with the leaves' `depthWrite` on, and as cutouts
 *   (`alphaTest` 0.5, opaque): the issue's two tests of "they write no depth";
 * - at full and half resolution without mipmaps on the blended materials'
 *   textures: whether the loss is the coarser mip level a reduced pass reads.
 *
 * Nothing here judges: the page passes if it measured. The numbers go in the
 * issues and PROGRESS.
 */

import {
    FloatType,
    HalfFloatType,
    Layers,
    LinearFilter,
    PerspectiveCamera,
    RenderPipeline,
    RenderTarget,
    type Material,
    type Mesh,
    type Node,
    type Object3D,
    type PassNode,
    type Texture,
} from 'three/webgpu';
import { pass, rtt, vec4 } from 'three/tsl';
import { assert } from '../../client.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { ThreeGI } from '../../../../packages/three/src/three-gi.ts';
import { DDGICompositeNode, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT } from '../../../../packages/three/src/composite.ts';
import { loadScene } from '../../../../apps/viewer/src/scene/load-scene.ts';
import { platformSkyEnvironment } from '../../../../scenes/src/sky/sky-image.ts';
import { runSteps, runThreePage, type ThreePageContext } from '../three-shared/harness.ts';
import { advanceThreeFrame, findManifest, SHOT_FAR, SHOT_NEAR } from '../three-composite-shared/composite-check.ts';
import { compositePassAt, renderScale, upscaledComposite } from '../three-composite-shared/variants.ts';

const SCENE = 'sponza-full';
const WIDTH = 1920;
const HEIGHT = 1080;
const PIXELS = WIDTH * HEIGHT;
/** Whole DDGI passes with a running average, then at the normal hysteresis. Fewer than the accuracy page's: every number here is a ratio on one frozen field. */
const WARMUP_PASSES = 8;
const PASSES = 24;
const MAX_PROBES_PER_FRAME = 4096;
/** Frames on a still camera through the upscaler before the read-back (the accuracy page's). */
const UPSCALE_FRAMES = 32;
/** The camera layer the GI light is on while the GI term is measured (issue #6); nothing else in the scene uses it. */
const GI_LIGHT_LAYER = 31;
/** A normal differs when it is further than this from the one behind, degrees. */
const NORMAL_DIFFERS_DEG = 5;
/** A blended surface covers a pixel when it leaves less than this share of the weight behind. */
const COVERED_SHARE = 0.999;

function luminance(pixels: Float32Array, pixel: number): number {
    return 0.2126 * pixels[pixel * 4] + 0.7152 * pixels[pixel * 4 + 1] + 0.0722 * pixels[pixel * 4 + 2];
}

/** Sum of luminance over `mask` (every pixel without one). */
function sumOver(pixels: Float32Array, mask: Uint8Array | null): number {
    let sum = 0;
    for (let pixel = 0; pixel < PIXELS; pixel++) if (!mask || mask[pixel]) sum += luminance(pixels, pixel);
    return sum;
}

function count(mask: Uint8Array): number {
    let total = 0;
    for (let pixel = 0; pixel < PIXELS; pixel++) total += mask[pixel];
    return total;
}

await runThreePage(
    async (context: ThreePageContext) => {
        const { device, renderer, data, log } = context;
        const manifest = findManifest(SCENE);
        const loaded = await loadScene(manifest, () => {});
        const scene = loaded.scene;
        // Cycles lights point and spot lights with no range window, and the sky dome is for viewing (the accuracy page's setup).
        const content = new Set<Object3D>();
        loaded.content.traverse((object) => content.add(object));
        scene.traverse((object) => {
            const light = object as Object3D & { isPointLight?: boolean; isSpotLight?: boolean; distance?: number };
            if (light.isPointLight || light.isSpotLight) light.distance = 0;
            if ((object as Mesh).isMesh && !content.has(object)) object.userData.giContributes = false;
        });
        const bookmark = manifest.cameras[0];
        const camera = new PerspectiveCamera(bookmark.fovYDeg, WIDTH / HEIGHT, SHOT_NEAR, SHOT_FAR);
        camera.position.set(...bookmark.position);
        camera.lookAt(...bookmark.target);
        camera.updateProjectionMatrix();
        camera.updateMatrixWorld(true);

        // The blended materials (glTF BLEND as GLTFLoader makes it), as loaded.
        const blended = new Set<Material>();
        scene.traverse((object) => {
            const mesh = object as Mesh;
            if (!mesh.isMesh) return;
            for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) if (material.transparent && !(material.alphaTest > 0)) blended.add(material);
        });
        data.blendedMaterials = [...blended].map((material) => ({ name: material.name, depthWrite: material.depthWrite }));
        log(`${SCENE}, ${bookmark.name}: ${blended.size} blended materials: ${[...blended].map((material) => `${material.name} (depthWrite ${material.depthWrite})`).join(', ')}`);
        assert(blended.size > 0, 'the scene has no blended material');

        const platform = new GIPlatformImpl(device, { label: 'three blend foliage' });
        const volume = manifest.volume;
        const ddgi = platform.addTechnique(new DDGITechnique({ volume: { center: volume.center, size: volume.size, spacing: volume.probeSpacing }, warmUpPasses: 0 }));
        platform.setOutput(ddgi);
        await platform.prepare();
        const environment = manifest.environment.type === 'procedural' ? platformSkyEnvironment(manifest) : null;
        const threeGI = new ThreeGI(platform, scene, { budget: { units: 0 }, environment });
        threeGI.update(camera);
        await platform.rays.whenBuilt();
        threeGI.update(camera);
        const field = ddgi.field;
        assert(field, 'DDGI has no field');
        const probeCount = field.grid.probeCount;
        const framesPerPass = Math.ceil(probeCount / MAX_PROBES_PER_FRAME);
        threeGI.budget = { units: Math.ceil(probeCount / framesPerPass) };
        const normalHysteresis = ddgi.settings.hysteresis;
        const runPasses = (passes: number) => runSteps(device, passes * framesPerPass, () => threeGI.update(camera, 1 / 60));
        for (let index = 0; index < WARMUP_PASSES; index++) {
            ddgi.settings.hysteresis = Math.min(normalHysteresis, index / (index + 1));
            await runPasses(1);
        }
        ddgi.settings.hysteresis = normalHysteresis;
        await runPasses(PASSES);
        threeGI.budget = { paused: true };
        log(`${probeCount} probes, ${WARMUP_PASSES} + ${PASSES} passes, then frozen`);

        renderer.setSize(WIDTH, HEIGHT, false);
        const target = new RenderTarget(WIDTH, HEIGHT, { type: FloatType, depthBuffer: false });
        /** `frames` frames of `node` on a still camera, the last one read back as linear HDR rgba. */
        const read = async (node: Node, frames = 2): Promise<Float32Array> => {
            const pipeline = new RenderPipeline(renderer, node);
            pipeline.outputColorTransform = false;
            for (let frame = 0; frame < frames; frame++) {
                advanceThreeFrame(renderer);
                renderer.setRenderTarget(target);
                pipeline.render();
                renderer.setRenderTarget(null);
                if (frame % 4 === 3) await device.queue.onSubmittedWorkDone();
            }
            const pixels = new Float32Array((await renderer.readRenderTargetPixelsAsync(target, 0, 0, WIDTH, HEIGHT)) as Float32Array);
            pipeline.dispose();
            return pixels;
        };
        const rgbOf = (node: unknown): Node => vec4((node as ReturnType<typeof vec4>).rgb, 1) as unknown as Node;

        // ---- #38: the targets with the cards, and without transparent objects ------------------------
        const targetsOf = async (scenePass: PassNode) => {
            const composite = new DDGICompositeNode(scenePass, threeGI);
            const color = scenePass.getTextureNode('output');
            return {
                normal: await read(rgbOf(scenePass.getTextureNode(GI_NORMAL_OUTPUT))),
                weight: await read(rgbOf(scenePass.getTextureNode(GI_ALBEDO_OUTPUT))),
                depth: await read(rgbOf(scenePass.getTextureNode('depth'))),
                term: await read(vec4((composite as unknown as ReturnType<typeof vec4>).rgb.sub(color.rgb), 1) as unknown as Node),
            };
        };
        const withCards = await targetsOf(compositePassAt(scene, camera, 1, false));
        const opaquePass = compositePassAt(scene, camera, 1, false);
        opaquePass.transparent = false;
        const behind = await targetsOf(opaquePass);

        // Per pixel: the share of the weight behind that the cards leave (1 - alpha for normal blending), and the masks by alpha.
        const covered = new Uint8Array(PIXELS);
        const gaps = new Uint8Array(PIXELS);
        const edges = new Uint8Array(PIXELS);
        const leaves = new Uint8Array(PIXELS);
        const expectedTerm = new Float32Array(PIXELS * 4);
        let normalDiffers = 0;
        let angleSum = 0;
        let depthDiffers = 0;
        const cosLimit = Math.cos((NORMAL_DIFFERS_DEG * Math.PI) / 180);
        for (let pixel = 0; pixel < PIXELS; pixel++) {
            const weightBehind = luminance(behind.weight, pixel);
            if (weightBehind <= 1e-4) continue; // background, or a surface behind that the composite doesn't light
            const share = Math.min(1, luminance(withCards.weight, pixel) / weightBehind);
            for (let channel = 0; channel < 3; channel++) expectedTerm[pixel * 4 + channel] = behind.term[pixel * 4 + channel] * share;
            if (share >= COVERED_SHARE) continue;
            covered[pixel] = 1;
            const alpha = 1 - share;
            (alpha < 0.1 ? gaps : alpha > 0.9 ? leaves : edges)[pixel] = 1;
            // Packed view-space normals: n = rgb × 2 − 1.
            let dot = 0;
            let lengthA = 0;
            let lengthB = 0;
            for (let channel = 0; channel < 3; channel++) {
                const a = withCards.normal[pixel * 4 + channel] * 2 - 1;
                const b = behind.normal[pixel * 4 + channel] * 2 - 1;
                dot += a * b;
                lengthA += a * a;
                lengthB += b * b;
            }
            const cosine = Math.max(-1, Math.min(1, dot / Math.sqrt(Math.max(lengthA * lengthB, 1e-12))));
            angleSum += (Math.acos(cosine) * 180) / Math.PI;
            if (cosine < cosLimit) normalDiffers++;
            if (Math.abs(withCards.depth[pixel * 4] - behind.depth[pixel * 4]) > 1e-6) depthDiffers++;
        }
        const coveredCount = count(covered);
        assert(coveredCount > 1000, `blended surfaces cover only ${coveredCount} pixels of the view`);
        const termRatio = (mask: Uint8Array | null) => sumOver(withCards.term, mask) / sumOver(expectedTerm, mask);
        const compositeTermTotal = sumOver(expectedTerm, null);
        const issue38 = {
            coveredShareOfView: coveredCount / PIXELS,
            pixels: { gaps: count(gaps), edges: count(edges), leaves: count(leaves) },
            normalDiffersShare: normalDiffers / coveredCount,
            meanNormalAngleDeg: angleSum / coveredCount,
            depthDiffersShare: depthDiffers / coveredCount,
            // The composite's term as it is over what it should be (the surface behind with its own normal, times the share the cards leave).
            termRatio: { covered: termRatio(covered), gaps: termRatio(gaps), edges: termRatio(edges), leaves: termRatio(leaves), wholeView: termRatio(null) },
            // How much of the whole view's composite term the covered pixels hold, and the error as a share of it.
            coveredShareOfTerm: sumOver(expectedTerm, covered) / compositeTermTotal,
            errorShareOfWholeTerm: (sumOver(withCards.term, covered) - sumOver(expectedTerm, covered)) / compositeTermTotal,
        };
        data.issue38 = issue38;
        log(
            `#38: blended surfaces cover ${(issue38.coveredShareOfView * 100).toFixed(2)}% of the view (gaps ${issue38.pixels.gaps}, edges ${issue38.pixels.edges}, leaves ${issue38.pixels.leaves} pixels); ` +
                `the normal target differs from the surface behind (> ${NORMAL_DIFFERS_DEG} deg) on ${(issue38.normalDiffersShare * 100).toFixed(1)}% of them, mean angle ${issue38.meanNormalAngleDeg.toFixed(1)} deg; ` +
                `depth differs on ${(issue38.depthDiffersShare * 100).toFixed(2)}%`,
        );
        log(
            `#38: the composite's term as it is / as it should be: covered ${issue38.termRatio.covered.toFixed(3)}, gaps ${issue38.termRatio.gaps.toFixed(3)}, edges ${issue38.termRatio.edges.toFixed(3)}, ` +
                `leaves ${issue38.termRatio.leaves.toFixed(3)}, whole view ${issue38.termRatio.wholeView.toFixed(4)}; covered pixels hold ${(issue38.coveredShareOfTerm * 100).toFixed(2)}% of the view's term, ` +
                `the error is ${(issue38.errorShareOfWholeTerm * 100).toFixed(2)}% of it`,
        );

        // ---- #39: everything GI adds, at full resolution and through reduced passes ---------------------
        const light = threeGI.light;
        const baselineLayers = new Layers();
        baselineLayers.mask = camera.layers.mask & ~(1 << GI_LIGHT_LAYER);
        light.layers.set(GI_LIGHT_LAYER);
        camera.layers.enable(GI_LIGHT_LAYER);
        const scale = renderScale('performance');
        /** Everything GI adds, drawn at `passScale` of the output and stretched (no upscaler). */
        const plainTerm = (passScale: number): Node => {
            const scenePass = compositePassAt(scene, camera, passScale, false);
            const composite = new DDGICompositeNode(scenePass, threeGI);
            const baseline = pass(scene, camera);
            baseline.setLayers(baselineLayers);
            if (passScale !== 1) baseline.setResolutionScale(passScale);
            const term = vec4((composite as unknown as ReturnType<typeof vec4>).rgb.sub(baseline.getTextureNode('output').rgb), 1);
            return (passScale === 1 ? term : rtt(term as never, null, null, { type: HalfFloatType, resolutionScale: passScale } as never)) as unknown as Node;
        };
        const upscaledTerm = (): Node => upscaledComposite(scene, camera, threeGI, 'performance', { occlusion: false, giTermOnly: true, giTermBaselineLayers: baselineLayers }).node as unknown as Node;
        const outside = new Uint8Array(PIXELS);
        const leafPixels = new Uint8Array(PIXELS);
        for (let pixel = 0; pixel < PIXELS; pixel++) {
            const weightBehind = luminance(behind.weight, pixel);
            const alpha = weightBehind > 1e-4 ? 1 - Math.min(1, luminance(withCards.weight, pixel) / weightBehind) : 0;
            if (alpha > 0.5) leafPixels[pixel] = 1;
            else if (!covered[pixel]) outside[pixel] = 1;
        }
        const full = await read(plainTerm(1));
        const against = (image: Float32Array, reference: Float32Array) => ({
            leaves: sumOver(image, leafPixels) / sumOver(reference, leafPixels),
            covered: sumOver(image, covered) / sumOver(reference, covered),
            outside: sumOver(image, outside) / sumOver(reference, outside),
            wholeView: sumOver(image, null) / sumOver(reference, null),
        });
        const issue39: Record<string, unknown> = { renderScale: scale, leafPixels: count(leafPixels), leafShareOfFullTerm: sumOver(full, leafPixels) / sumOver(full, null) };
        const report = (name: string, ratios: ReturnType<typeof against>) => {
            issue39[name] = ratios;
            data.issue39 = issue39;
            log(`#39: ${name}: leaves ${ratios.leaves.toFixed(3)}, every covered pixel ${ratios.covered.toFixed(3)}, outside the cards ${ratios.outside.toFixed(3)}, whole view ${ratios.wholeView.toFixed(3)}`);
        };
        report('upscaler (Performance) / full resolution', against(await read(upscaledTerm(), UPSCALE_FRAMES), full));
        report('half resolution, no upscaler / full resolution', against(await read(plainTerm(scale)), full));

        // Without mipmaps on the blended materials' textures: full and reduced passes then read the same texels.
        const filters = new Map<Texture, Texture['minFilter']>();
        for (const material of blended) {
            for (const value of Object.values(material)) {
                const texture = value as Texture | null;
                if (!texture || !(texture as Texture).isTexture || filters.has(texture)) continue;
                filters.set(texture, texture.minFilter);
                texture.minFilter = LinearFilter;
                texture.needsUpdate = true;
            }
        }
        const fullNoMips = await read(plainTerm(1), 3);
        report('no mipmaps on blended textures: full resolution / full resolution with mipmaps', against(fullNoMips, full));
        report('no mipmaps on blended textures: half resolution, no upscaler / full resolution', against(await read(plainTerm(scale), 3), fullNoMips));
        report('no mipmaps on blended textures: upscaler / full resolution', against(await read(upscaledTerm(), UPSCALE_FRAMES), fullNoMips));
        for (const [texture, filter] of filters) {
            texture.minFilter = filter;
            texture.needsUpdate = true;
        }

        // The issue's two tests of "they write no depth".
        for (const material of blended) {
            material.depthWrite = true;
            material.needsUpdate = true;
        }
        report('upscaler, blended materials with depthWrite on / full resolution as loaded', against(await read(upscaledTerm(), UPSCALE_FRAMES), full));
        const fullDepthWrite = await read(plainTerm(1), 3);
        report('full resolution, depthWrite on / full resolution as loaded', against(fullDepthWrite, full));
        for (const material of blended) {
            material.transparent = false;
            material.alphaTest = 0.5;
            material.needsUpdate = true;
        }
        const fullCutout = await read(plainTerm(1), 3);
        report('full resolution, cutout / full resolution as loaded', against(fullCutout, full));
        report('upscaler, cutout / full resolution cutout', against(await read(upscaledTerm(), UPSCALE_FRAMES), fullCutout));

        light.layers.enableAll();
        camera.layers.disable(GI_LIGHT_LAYER);
        target.dispose();
        threeGI.dispose();
        platform.dispose();
        log('done');
    },
    { width: WIDTH, height: HEIGHT },
);
