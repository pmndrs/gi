/**
 * Issue #12: GI behind glass in the composite (`ddgi()`'s `giBehindGlass`,
 * packages/three/src/composite-glass.ts).
 *
 * Scene: `glass-wall`, two rooms whose shared wall has a clear glass pane
 * (transmission 1). Room A has a lamp; room B gets light only through the
 * glass. Its two stored views look through the pane: `lit-room` from room A
 * into the dark room B (whose light behind the glass is nearly all GI), and
 * `dark-room` from room B into the lit room A. The GI field is frozen
 * first, so every image shades the same field.
 *
 * 1. **Through the glass.** On each view, the composite's HDR image (before
 *    tone mapping) against the per-fragment path's, on the pixels the pane
 *    covers (where the per-fragment image with the pane differs from it
 *    without). Per fragment, three lights the room behind before it copies
 *    the colour for the glass, so it is the right answer. Bars:
 *    - `'split-pass'` (the default): mean ≤ {@link SPLIT_MEAN_BAR}, p95 ≤
 *      {@link SPLIT_P95_BAR}: the glass shows the same composited scene the
 *      per-fragment glass shows, so it gets the composite's own match bar
 *      (DECISIONS 2026-11-05) with room for the refraction's bicubic filter;
 *    - `'same-pass'`: mean ≤ {@link SAME_MEAN_BAR}, p95 ≤ {@link SAME_P95_BAR},
 *      mean bias within ±{@link SAME_MAX_ABS_BIAS}: an approximation, so a
 *      looser bar. The pane has no `thickness`, so three doesn't bend the view
 *      either, but the mode adds GI at the glass pixel rather than through
 *      three's bicubic, roughness-blurred sample (the p95), and counts the
 *      double-sided pane as one surface where three draws its back face too
 *      (a few percent light on the GI behind);
 *    - `'off'`, the composite before issue #12, must miss the split-pass bar
 *      by a wide margin (mean bias below {@link OFF_MAX_BIAS}), or the check
 *      says nothing.
 * 2. **Everywhere else**, each mode on the pixels the pane doesn't cover:
 *    the composite's match bar (mean ≤ 0.5%, p95 ≤ 2%).
 * 3. **No glass, no change.** The pane's material swapped for an opaque one,
 *    fresh passes: `'split-pass'` must draw the same image as `'off'`, bit
 *    for bit, with the same number of renders per frame, and leave the pass
 *    drawing its transparent objects itself (`scenePass.transparent`).
 * 4. **No shader rebuilds frame to frame.** A per-fragment pass and two
 *    `'split-pass'` composites on two cameras, drawn in turn: after the
 *    first frames, no new render pipelines. (three shares render objects
 *    between plain passes with alike targets, and the split's glass draw
 *    once shared the per-fragment pass's, rebuilding the glass's shaders
 *    every frame: about 9 ms of CPU per frame; composite-glass.ts
 *    `drawOutputs`.)
 * 5. **Cost**, glass in view, each mode and GI per fragment interleaved
 *    frame by frame (composite-check.ts `timeInterleaved`), 1920 × 1080.
 *    Relative numbers on whatever clock the GPU is at; no gate.
 *
 * The page shows the `lit-room` view four ways for a screenshot: per
 * fragment, off, split-pass, same-pass.
 */

import { MeshStandardMaterial, PerspectiveCamera, RenderPipeline, type Material, type Mesh, type Node, type PassNode } from 'three/webgpu';
import { isBackgroundDepth, mrt, normalView, output, packNormalToRGB, pass, uv, vec4 } from 'three/tsl';
import { assert } from '../../client.ts';
import { ddgi, giAlbedo, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT, type DDGICompositeNode } from '../../../../packages/three/src/composite.ts';
import type { GIBehindGlass } from '../../../../packages/three/src/composite-glass.ts';
import { runThreePage, type ThreePageContext } from '../three-shared/harness.ts';
import {
    HdrReader,
    PassClock,
    SHOT_FAR,
    SHOT_NEAR,
    advanceThreeFrame,
    formatMatch,
    loadCompositeScene,
    luminanceAt,
    matchStatistics,
    shadowCameras,
    timeInterleaved,
    type CompositeScene,
    type FrameVariant,
    type MatchStatistics,
} from '../three-composite-shared/composite-check.ts';

const env = import.meta.env as Record<string, unknown>;
const SCENE_ID = 'glass-wall';
const SIZE = { width: 1280, height: 720 } as const;
const TIMING_SIZE = { width: 1920, height: 1080 } as const;
/** GI frames before freezing, every probe each frame (glass-wall has about 1,100). */
const GI_FRAMES = 120;
const PROBES_PER_FRAME = 4096;
/** The composite's own match bar (DECISIONS 2026-11-05, T1.14), on the pixels without glass. */
const MEAN_BAR = 0.005;
const P95_BAR = 0.02;
/** Through the glass (file comment; docs/decisions/2026-12-06-issue-12-glass-page-limits.md). */
const SPLIT_MEAN_BAR = 0.01;
const SPLIT_P95_BAR = 0.03;
const SAME_MEAN_BAR = 0.08;
const SAME_P95_BAR = 0.25;
/** Same-pass mean signed error through the glass: it must not lean light or dark overall. */
const SAME_MAX_ABS_BIAS = 0.05;
/** 'off' must read at least this much darker than per fragment through the glass. */
const OFF_MAX_BIAS = -0.05;
const MODES: readonly GIBehindGlass[] = ['off', 'split-pass', 'same-pass'];

function numberFromEnv(value: unknown, fallback: number): number {
    const parsed = typeof value === 'string' && value.trim() !== '' ? Number(value) : NaN;
    return Number.isFinite(parsed) && parsed >= 0 ? parsed : fallback;
}

/** A stored view of the scene, at the page's size. */
function bookmarkCamera(scene: CompositeScene, index: number, size: { width: number; height: number }): PerspectiveCamera {
    const bookmark = scene.manifest.cameras[index];
    const camera = new PerspectiveCamera(bookmark.fovYDeg, size.width / size.height, SHOT_NEAR, SHOT_FAR);
    camera.position.set(...bookmark.position);
    camera.lookAt(...bookmark.target);
    camera.updateMatrixWorld(true);
    return camera;
}

/** A composite pass as a user builds it, and `ddgi()` on it with `mode`. */
function compositeRoute(scene: CompositeScene, camera: PerspectiveCamera, mode: GIBehindGlass): { scenePass: PassNode; composite: DDGICompositeNode } {
    const scenePass = pass(scene.scene, camera);
    scenePass.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView) }));
    return { scenePass, composite: ddgi(scenePass, scene.threeGI, { giBehindGlass: mode }) };
}

/** three's count of render() calls so far (`info.render.calls`; the pages' frames don't reset it). */
function renderCalls(context: ThreePageContext): number {
    return (context.renderer.info.render as unknown as { calls: number }).calls;
}

interface ViewReport {
    readonly view: string;
    readonly glassPixels: number;
    /** GI's share of the per-fragment light through the glass. */
    readonly giShareThroughGlass: number;
    readonly throughGlass: Record<string, MatchStatistics>;
    readonly elsewhere: Record<string, MatchStatistics>;
    /** render() calls per frame, per mode (the reader's own quad included). */
    readonly renders: Record<string, number>;
}

/** Images of one view: per fragment (with and without the pane, and with GI off) and each mode's composite. */
async function checkView(context: ThreePageContext, scene: CompositeScene, cameraIndex: number, shots: Map<string, Float32Array>): Promise<ViewReport> {
    const view = scene.manifest.cameras[cameraIndex].name;
    const camera = bookmarkCamera(scene, cameraIndex, SIZE);
    const perFragmentPass = pass(scene.scene, camera);
    const opaquePass = pass(scene.scene, camera);
    opaquePass.transparent = false;
    const routes = MODES.map((mode) => ({ mode, ...compositeRoute(scene, camera, mode) }));
    // Where a surface is, from the 'off' pass's depth (every mode's pass draws the same surfaces in front).
    const offPass = routes[0].scenePass;
    const surface = vec4(isBackgroundDepth(offPass.getTextureNode('depth').sample(uv()).r).select(0, 1), 0, 0, 1) as unknown as Node;

    const reader = new HdrReader(context.renderer, SIZE.width, SIZE.height);
    const nodes = [perFragmentPass, opaquePass, ...routes.map((route) => route.composite)] as unknown as Node[];
    for (const node of nodes) await reader.warm(node);
    const perFragment = await reader.read(perFragmentPass as unknown as Node);
    const opaqueOnly = await reader.read(opaquePass as unknown as Node);
    const composites: Record<string, Float32Array> = {};
    const renders: Record<string, number> = {};
    let coverage: Float32Array | null = null;
    for (const route of routes) {
        const before = renderCalls(context);
        composites[route.mode] = await reader.read(route.composite as unknown as Node);
        renders[route.mode] = renderCalls(context) - before;
        // The same three frame: the 'off' pass's depth as its composite just read it.
        if (route.mode === 'off') coverage = await reader.read(surface, false);
    }
    const light = scene.threeGI.light;
    const intensity = light.intensity;
    light.intensity = 0;
    const giOff = await reader.read(perFragmentPass as unknown as Node);
    light.intensity = intensity;
    reader.dispose();
    if (!coverage) throw new Error('no coverage image');

    // The pane's pixels: a surface, and the per-fragment image changes when the see-through objects are left out.
    const pixels = SIZE.width * SIZE.height;
    const glass = new Uint8Array(pixels);
    const elsewhere = new Uint8Array(pixels);
    for (let pixel = 0; pixel < pixels; pixel++) {
        if (coverage[pixel * 4] < 0.5) continue;
        const full = luminanceAt(perFragment, pixel);
        const opaque = luminanceAt(opaqueOnly, pixel);
        if (Math.abs(full - opaque) > 1e-6 * Math.max(full, 1e-3)) glass[pixel] = 1;
        else elsewhere[pixel] = 1;
    }
    const throughGlass: Record<string, MatchStatistics> = {};
    const outside: Record<string, MatchStatistics> = {};
    for (const route of routes) {
        throughGlass[route.mode] = matchStatistics(perFragment, composites[route.mode], giOff, glass);
        outside[route.mode] = matchStatistics(perFragment, composites[route.mode], giOff, elsewhere);
        context.log(formatMatch(`${view}, ${route.mode}, through the glass`, throughGlass[route.mode]));
        context.log(formatMatch(`${view}, ${route.mode}, elsewhere`, outside[route.mode]));
    }
    context.log(`${view}: render() calls per frame (the reader's quad included): ${MODES.map((mode) => `${mode} ${renders[mode]}`).join(', ')}`);
    if (cameraIndex === 0) {
        shots.set('per fragment', perFragment);
        for (const mode of MODES) shots.set(mode, composites[mode]);
    }
    for (const route of routes) route.composite.dispose();
    return {
        view,
        glassPixels: throughGlass['split-pass'].pixels,
        giShareThroughGlass: throughGlass['split-pass'].giShare,
        throughGlass,
        elsewhere: outside,
        renders,
    };
}

/** The pane's mesh and its glass material's slot. */
function findPane(scene: CompositeScene): { mesh: Mesh; slot: number } {
    let found: { mesh: Mesh; slot: number } | null = null;
    scene.scene.traverse((object) => {
        const mesh = object as Mesh;
        if (!mesh.isMesh || found) return;
        const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        const slot = materials.findIndex((material) => ((material as Material & { transmission?: number }).transmission ?? 0) > 0);
        if (slot >= 0) found = { mesh, slot };
    });
    if (!found) throw new Error('glass-wall has no glass material');
    return found;
}

/** Section 3: the pane made opaque, then 'split-pass' against 'off' on fresh passes. */
async function checkNoGlass(context: ThreePageContext, scene: CompositeScene): Promise<{ identical: boolean; renders: Record<string, number>; passDrawsTransparent: boolean }> {
    const { mesh, slot } = findPane(scene);
    const materials = mesh.material as Material[];
    const glassMaterial = materials[slot];
    materials[slot] = new MeshStandardMaterial({ color: 0xffffff, roughness: 0.5 });
    try {
        const camera = bookmarkCamera(scene, 0, SIZE);
        const off = compositeRoute(scene, camera, 'off');
        const split = compositeRoute(scene, camera, 'split-pass');
        const reader = new HdrReader(context.renderer, SIZE.width, SIZE.height);
        for (const route of [off, split]) await reader.warm(route.composite as unknown as Node);
        let before = renderCalls(context);
        const offImage = await reader.read(off.composite as unknown as Node);
        const offRenders = renderCalls(context) - before;
        before = renderCalls(context);
        const splitImage = await reader.read(split.composite as unknown as Node);
        const splitRenders = renderCalls(context) - before;
        reader.dispose();
        let differing = 0;
        for (let index = 0; index < offImage.length; index++) if (offImage[index] !== splitImage[index]) differing++;
        const result = { identical: differing === 0, renders: { off: offRenders, 'split-pass': splitRenders }, passDrawsTransparent: split.scenePass.transparent };
        context.log(`no glass: 'split-pass' against 'off': ${differing} differing values; render() calls ${offRenders} and ${splitRenders}; the split pass still draws its transparent objects: ${split.scenePass.transparent}`);
        off.composite.dispose();
        split.composite.dispose();
        return result;
    } finally {
        materials[slot] = glassMaterial;
    }
}

/** Section 4: render pipelines made while a per-fragment pass and two split-pass composites are drawn in turn, after warming up. */
async function checkNoRebuilds(context: ThreePageContext, scene: CompositeScene): Promise<{ pipelinesMade: number; frames: number }> {
    const { renderer, device } = context;
    const pipelines: RenderPipeline[] = [];
    const perFragment = new RenderPipeline(renderer, pass(scene.scene, bookmarkCamera(scene, 0, SIZE)) as unknown as Node);
    pipelines.push(perFragment);
    const composites: DDGICompositeNode[] = [];
    for (const cameraIndex of [0, 1]) {
        const route = compositeRoute(scene, bookmarkCamera(scene, cameraIndex, SIZE), 'split-pass');
        composites.push(route.composite);
        pipelines.push(new RenderPipeline(renderer, route.composite as unknown as Node));
    }
    const drawTurns = async (turns: number) => {
        for (let turn = 0; turn < turns; turn++) {
            for (const pipeline of pipelines) {
                advanceThreeFrame(renderer);
                pipeline.render();
            }
            await device.queue.onSubmittedWorkDone();
        }
    };
    // The split starts once glass is seen, a frame in; give it a few.
    await drawTurns(4);
    const before = context.pipelines.render;
    const frames = 10;
    await drawTurns(frames);
    const pipelinesMade = context.pipelines.render - before;
    context.log(`per fragment and two split-pass composites in turn: ${pipelinesMade} render pipelines made over ${frames} turns after warming up`);
    for (const composite of composites) composite.dispose();
    for (const pipeline of pipelines) pipeline.dispose();
    return { pipelinesMade, frames };
}

/** Section 5: each mode's frame and GI per fragment, interleaved (relative numbers; no gate). */
async function timeModes(context: ThreePageContext, scene: CompositeScene): Promise<unknown> {
    const { renderer, device, log } = context;
    renderer.setSize(TIMING_SIZE.width, TIMING_SIZE.height, false);
    const camera = bookmarkCamera(scene, 0, TIMING_SIZE);
    const pipelines: RenderPipeline[] = [];
    const pipelineOf = (node: unknown) => {
        const pipeline = new RenderPipeline(renderer, node as Node);
        pipelines.push(pipeline);
        return pipeline;
    };
    const perFragment = pipelineOf(pass(scene.scene, bookmarkCamera(scene, 0, TIMING_SIZE)));
    const variants: FrameVariant[] = [{ id: 'per fragment', apply: () => {}, draw: () => perFragment.render() }];
    const composites: DDGICompositeNode[] = [];
    for (const mode of MODES) {
        // Each mode its own camera and pass, so no frame changes renderer state (timeInterleaved).
        const route = compositeRoute(scene, mode === 'off' ? camera : bookmarkCamera(scene, 0, TIMING_SIZE), mode);
        composites.push(route.composite);
        const pipeline = pipelineOf(route.composite);
        variants.push({ id: mode, apply: () => {}, draw: () => pipeline.render() });
    }
    for (const variant of variants) {
        for (let frame = 0; frame < 4; frame++) {
            advanceThreeFrame(renderer);
            variant.draw();
            await device.queue.onSubmittedWorkDone();
        }
    }
    const clock = new PassClock(renderer, shadowCameras(scene));
    const timing = await timeInterleaved(
        renderer,
        device,
        clock,
        variants,
        [
            { name: 'split-pass minus off', minuend: 'split-pass', subtrahend: 'off', part: 'total' },
            { name: 'same-pass minus off', minuend: 'same-pass', subtrahend: 'off', part: 'total' },
            { name: 'off minus per fragment', minuend: 'off', subtrahend: 'per fragment', part: 'total' },
        ],
        {
            label: `glass-wall lit-room, ${TIMING_SIZE.width} x ${TIMING_SIZE.height}, relative (whatever clock the GPU is at)`,
            seconds: numberFromEnv(env.VITE_DDGI_SECONDS, 6),
            cyclesPerBatch: 8,
            rampSeconds: numberFromEnv(env.VITE_DDGI_RAMP, 2),
            log,
        },
    );
    for (const composite of composites) composite.dispose();
    for (const pipeline of pipelines) pipeline.dispose();
    renderer.setSize(SIZE.width, SIZE.height, false);
    return timing;
}

/** Tone maps an HDR image (exposure from its mean, Reinhard, sRGB) into a canvas at half size, for the screenshot. */
function drawShot(target: CanvasRenderingContext2D, pixels: Float32Array, x: number, y: number, exposure: number, label: string): void {
    const width = SIZE.width / 2;
    const height = SIZE.height / 2;
    const image = target.createImageData(width, height);
    const encode = (value: number) => {
        const mapped = (value * exposure) / (1 + value * exposure);
        const srgb = mapped <= 0.0031308 ? 12.92 * mapped : 1.055 * Math.pow(mapped, 1 / 2.4) - 0.055;
        return Math.max(0, Math.min(255, Math.round(srgb * 255)));
    };
    for (let row = 0; row < height; row++) {
        for (let column = 0; column < width; column++) {
            const source = ((row * 2) * SIZE.width + column * 2) * 4;
            const destination = (row * width + column) * 4;
            image.data[destination] = encode(pixels[source]);
            image.data[destination + 1] = encode(pixels[source + 1]);
            image.data[destination + 2] = encode(pixels[source + 2]);
            image.data[destination + 3] = 255;
        }
    }
    target.putImageData(image, x, y);
    target.fillStyle = 'rgba(0, 0, 0, 0.6)';
    target.fillRect(x, y, 300, 28);
    target.fillStyle = '#fff';
    target.font = '18px sans-serif';
    target.fillText(label, x + 8, y + 20);
}

function showShots(shots: Map<string, Float32Array>): void {
    const canvas = document.createElement('canvas');
    canvas.width = SIZE.width;
    canvas.height = SIZE.height;
    // Scaled down to fit the window, so the screenshot shows all four images.
    canvas.style.cssText = 'position: fixed; left: 0; top: 0; z-index: 10; max-width: 100vw; max-height: 100vh;';
    document.body.append(canvas);
    const target = canvas.getContext('2d')!;
    const reference = shots.get('per fragment')!;
    let sum = 0;
    for (let pixel = 0; pixel < reference.length / 4; pixel++) sum += luminanceAt(reference, pixel);
    const exposure = 0.18 / Math.max(sum / (reference.length / 4), 1e-6);
    const cells: Array<[string, string, number, number]> = [
        ['per fragment', 'GI per fragment (reference)', 0, 0],
        ['off', "composite, giBehindGlass 'off'", SIZE.width / 2, 0],
        ['split-pass', "composite, 'split-pass' (default)", 0, SIZE.height / 2],
        ['same-pass', "composite, 'same-pass'", SIZE.width / 2, SIZE.height / 2],
    ];
    for (const [key, label, x, y] of cells) drawShot(target, shots.get(key)!, x, y, exposure, label);
}

await runThreePage(
    async (context) => {
        const { device, data, log } = context;
        const scene = await loadCompositeScene(device, SCENE_ID, { ...SIZE, giFrames: GI_FRAMES, probesPerFrame: PROBES_PER_FRAME, log });
        const shots = new Map<string, Float32Array>();
        const views: ViewReport[] = [];
        for (const cameraIndex of [0, 1]) views.push(await checkView(context, scene, cameraIndex, shots));
        data.views = views;
        showShots(shots);

        const noGlass = await checkNoGlass(context, scene);
        data.noGlass = noGlass;

        const rebuilds = await checkNoRebuilds(context, scene);
        data.rebuilds = rebuilds;

        if (numberFromEnv(env.VITE_DDGI_SECONDS, 6) > 0) data.timing = await timeModes(context, scene);

        const percent = (value: number) => `${(value * 100).toFixed(2)}%`;
        for (const report of views) {
            const split = report.throughGlass['split-pass'];
            const same = report.throughGlass['same-pass'];
            const off = report.throughGlass.off;
            assert(report.glassPixels > 1000, `${report.view}: only ${report.glassPixels} pixels through the glass`);
            assert(split.meanRelative <= SPLIT_MEAN_BAR && split.p95Relative <= SPLIT_P95_BAR, `${report.view}, split-pass through the glass: mean ${percent(split.meanRelative)}, p95 ${percent(split.p95Relative)}`);
            assert(
                same.meanRelative <= SAME_MEAN_BAR && same.p95Relative <= SAME_P95_BAR && Math.abs(same.meanBias) <= SAME_MAX_ABS_BIAS,
                `${report.view}, same-pass through the glass: mean ${percent(same.meanRelative)}, p95 ${percent(same.p95Relative)}, mean bias ${percent(same.meanBias)}`,
            );
            assert(off.meanBias < OFF_MAX_BIAS && off.meanRelative > SPLIT_MEAN_BAR, `${report.view}, 'off' through the glass should miss: mean bias ${percent(off.meanBias)}, mean ${percent(off.meanRelative)}`);
            for (const mode of MODES) {
                const stats = report.elsewhere[mode];
                assert(stats.meanRelative <= MEAN_BAR && stats.p95Relative <= P95_BAR, `${report.view}, ${mode} without glass in front: mean ${percent(stats.meanRelative)}, p95 ${percent(stats.p95Relative)}`);
            }
        }
        assert(noGlass.identical, "no glass: 'split-pass' drew a different image from 'off'");
        assert(noGlass.renders.off === noGlass.renders['split-pass'], `no glass: 'split-pass' made ${noGlass.renders['split-pass']} render() calls, 'off' ${noGlass.renders.off}`);
        assert(noGlass.passDrawsTransparent, "no glass: 'split-pass' took the transparent objects out of the pass");
        assert(rebuilds.pipelinesMade === 0, `per fragment and split-pass drawn in turn made ${rebuilds.pipelinesMade} render pipelines over ${rebuilds.frames} turns: shaders are rebuilt every frame`);
        log('done');
    },
    SIZE,
    { trackTimestamp: true },
);
