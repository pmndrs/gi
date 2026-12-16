/**
 * Split Radiance Cascades (`SplitRcTechnique`, docs/radiance-cascades/SPEC.md)
 * through the three.js adapter, built the way the radiance cache is
 * (radiance-cache-technique.ts), since both are screen-space techniques:
 *
 *   pass(scene, camera) with mrt({ output, giAlbedo, normal, ...screenInputs.outputs })
 *   -> the GI frame (`ThreeGI.update`): the scene sync and the platform's
 *      `encode`, which for Split RC does nothing but hand the camera to the
 *      screen stage
 *   -> the screen stage (`screenInputs(...).encodeBefore`): the platform's
 *      `encodeScreen` on the pass's depth and normals, where Split RC runs its
 *      whole frame (positions from depth, probes, rays, merge, shading)
 *   -> the composite (`ddgi(pass, threeGI)`): the pass's colour plus
 *      `giAlbedo × E / π`, E read by screen position from Split RC's
 *      irradiance texture.
 *
 * GI off draws a scene pass without the GI frame, the stage and the
 * composite, so no GI work runs; GI only hides the direct lights from the
 * camera. Its GI light (for surfaces the composite doesn't take, such as
 * transparent ones) lives on its own layer, so the other techniques in a wipe
 * don't see it.
 *
 * **The upscaler** (`@pmndrs/upscaler`, the viewer's quality presets). Its
 * composable path, as docs/api/three.md shows it: the scene pass is drawn at
 * the upscaler's render resolution (`setResolutionScale`), so the screen
 * stage and Split RC's whole frame run at that size too (the screen's size is
 * the pass's targets' size, screen-inputs.ts), and so does the composite:
 * `upscale()` draws a colour that isn't a texture into a target of the depth
 * pass's size. The upscaler then rebuilds the display-size picture from it,
 * the pass's depth and its `velocity` (the screen inputs' velocity channel,
 * three's own `velocity`, which the upscaler keeps free of its jitter). What
 * any screen-space technique needs beyond that (the radiance cache too):
 *
 * - **the jitter.** The upscaler moves the camera by a fraction of a render
 *   pixel each frame (three's view offset), so the pass's depth is drawn with
 *   a jittered projection. A technique that rebuilds world positions from
 *   depth must use the same projection, or every position slides by up to
 *   half a pixel. `ThreeGI.jitter` hands the platform the unjittered
 *   projection plus the jitter (`FrameCamera.projection` and `.jitter`);
 *   `upscaleJitter` below makes that source from the upscaler.
 * - **when the GI frame runs.** The upscaler applies the jitter when the
 *   render pipeline starts (its `OnBeforeRenderPipeline` hook), after
 *   anything the viewer does before `pipeline.render()`. A GI frame run
 *   there would hand the platform the previous frame's jitter (the
 *   projection too is read later than it looks: the platform keeps the
 *   frame's camera, and the adapter's `frameCamera` hands it three's matrix
 *   arrays themselves, so the stage reads them as they are when it runs;
 *   the jitter is copied at the GI frame). So the GI
 *   frame runs inside the graph instead, as a once-per-frame event built
 *   just ahead of the screen stage (`withGiFrameFirst`): three runs a
 *   material's update-befores in the order their nodes finished building,
 *   so it runs after the jitter is on the camera and before the stage. The
 *   same holds without the upscaler, so there is one path for both.
 * - **the history.** Nothing is reset when the render size changes: the
 *   probes and their light are in world space, and the solver makes its
 *   per-screen buffers again for a new size, as it does for a resize of the
 *   canvas (the rays from last frame's hits are skipped for that one frame).
 *
 * GI off under the upscaler is upscaled the same way (a plain pass at the
 * render resolution into its own upscaler, what `upscaleScene` builds), so a
 * wipe against the other techniques compares like with like.
 *
 * Every setting shapes the solver's buffers, so a change makes a new
 * technique (`ViewerCore.configureSplitRc`), as the radiance cache's restart
 * toggles do: its history starts over.
 *
 * **Bounce from the radiance cache** (the setting "Bounce from", link
 * `splitsource=world-cache`, or `world-cache-feedback` for the cache with its
 * `cacheFeedback` on; pmndrs/gi#151, an experiment): a
 * `RadianceCacheTechnique` with GI-1.2's hash grid runs on the same
 * platform, named as Split RC's surface light source, and Split RC adds the
 * cache's light at its rays' hits instead of tracing a second bounce. The
 * cache is never the output: the platform's `encodeScreen` runs every
 * attached technique's screen stage, the cache's before Split RC's, and the
 * cache's need for the screen's motion reaches the screen inputs through
 * `screenNeeds`. Its cost is the whole cache's (its rays and its memory).
 *
 * **Bounce from a small neural network** (link `splitsource=network`;
 * pmndrs/gi#152, an experiment): Split RC's own setting, nothing beside it.
 * It needs the private `@pathtracer/mlp`; without it Split RC warns once and
 * uses its own probes.
 *
 * **Bounce from Split RC's own hit grid** (link `splitsource=hit-grid`, an
 * experiment): a hash grid of surface irradiance Split RC fills from its
 * own samples, nothing beside it and nothing to load.
 *
 * With either of those two, `splithits` adds that many rays a frame from
 * the rays' own hits whose light they learn from too.
 *
 * Not yet: debug views.
 *
 * The stats box shows the GPU time of each pass from the platform's timer,
 * which reads the screen stage's passes (NOTES, "The platform's GPU timer
 * times the screen stage since P6.6").
 */

import type { PerspectiveCamera } from 'three';
import { Fn, mrt, normalView, OnBeforeFrameUpdate, output, packNormalToRGB, pass, velocity } from 'three/tsl';
import type { Node, PassNode } from 'three/webgpu';
import { getQualityModeRatio, upscale, type Upscaler, type UpscalerNode } from '@pmndrs/upscaler';
import {
    createGI,
    ddgi,
    giAlbedo,
    GI_ALBEDO_OUTPUT,
    GI_NORMAL_OUTPUT,
    GI_SCREEN_VELOCITY_OUTPUT,
    screenInputs,
    ThreeGI,
    upscalerJitter,
    type GIPlatform,
    type ScreenInputsNode,
    type ThreeGIJitter,
} from '../ddgi/library';
import { SplitRcTechnique, type SplitRcBounceSource, type SplitRcTechniqueSettings } from '../../../../packages/gi/src/radiance-cascades';
// `@pmndrs/gi/radiance-cache`, read from source by path as radiance-cache-technique.ts does: only for "Bounce from" the hash grid.
import { RadianceCacheTechnique } from '../../../../packages/gi/src/radiance-cache';
import { splitRcPassTimes } from '../stats/split-rc-stats';
import { applyViewLayers, LAYER_SPLIT_RC, type GiMode } from '../scene/layers';
import { environmentFor } from './radiance-cache-technique';
import { UPSCALER_QUALITY } from './scene-pass-technique';
import { bounceCacheFeedback, DEFAULT_SPLIT_RC_VIEWER_SETTINGS, formatMetres, solverBounceSource, splitRcSettingsProblem, type SplitRcViewerBounceSource, type SplitRcViewerSettings } from './split-rc-settings';
import type { GiTechnique, TechniqueContext, TechniqueId, UpscaleSettings } from './types';
import { copyViewerCamera, createViewCamera } from './view-camera';

/** What the stats box shows for Split RC: what the technique knows without reading the GPU back. */
export interface SplitRcStatsSnapshot {
    readonly counters: Readonly<Record<string, number>>;
    readonly memoryBytes: number;
    readonly tracePath: 'fused' | 'separate' | null;
    readonly settings: SplitRcViewerSettings;
    /** GPU milliseconds of each pass in the newest timed frame, by name; empty without timestamps. */
    readonly passes: ReadonlyMap<string, number>;
    /** The newest timings are from frames before the technique's first screen: nothing to show yet. */
    readonly timingsPending: boolean;
}

type Phase = 'preparing' | 'ready' | 'failed';

/** A picture for `outputNode`: its scene pass and, under the upscaler, the upscaler's node. */
interface Graph {
    readonly scenePass: PassNode;
    /** The upscaler that rebuilds the display-size picture, or null at full resolution. */
    readonly upscaler: UpscalerNode | null;
    readonly output: Node;
}

/** The pipeline with GI: the scene pass, its screen stage and the composite (file comment). */
interface GiGraph extends Graph {
    readonly stage: ScreenInputsNode;
}

export class SplitRcViewerTechnique implements GiTechnique {
    readonly id: TechniqueId = 'split-rc';
    readonly label = 'Split radiance cascades';
    readonly camera = createViewCamera();
    readonly supportsUpscale = true;

    private giMode: GiMode = 'on';
    private readonly settings: SplitRcViewerSettings;
    private upscale: UpscaleSettings | null = null;
    private platform: GIPlatform | null = null;
    private technique: SplitRcTechnique | null = null;
    /** The radiance cache whose hash grid gives Split RC its bounce, with "Bounce from" set to it; null otherwise. */
    private bounceCache: RadianceCacheTechnique | null = null;
    private threeGI: ThreeGI | null = null;
    private phase: Phase = 'preparing';
    private failure: string | null = null;
    private disposed = false;
    /** The scene pass alone: GI off, and the picture while the platform prepares. */
    private plainGraph: Graph;
    private giGraph: GiGraph | null = null;
    private readonly warnings = new Set<string>();
    /** The stats snapshot's pass times, the same map every call. */
    private readonly passTimes = new Map<string, number>();

    constructor(
        private readonly context: TechniqueContext,
        settings: SplitRcViewerSettings = DEFAULT_SPLIT_RC_VIEWER_SETTINGS,
    ) {
        this.settings = { ...settings };
        this.applyLayers();
        this.plainGraph = this.buildPlainGraph();
        void this.start().catch((error: unknown) => this.fail(error));
    }

    /**
     * The platform with Split RC as its output, prepared while the scene is
     * copied in (`ThreeGI`'s `preparing`), then the pipeline with GI.
     */
    private async start(): Promise<void> {
        const { device, loaded, hasTimestamps } = this.context;
        const problem = splitRcSettingsProblem(this.settings);
        if (problem) throw new Error(`these settings don't fit: ${problem}`);
        const platform = createGI(device, { gpuTiming: hasTimestamps, label: `viewer split rc ${loaded.manifest.id}` });
        this.platform = platform;
        // The bounce from the radiance cache's hash grid (pmndrs/gi#151, an experiment): the cache runs
        // beside Split RC on the same platform, attached first, and is named as its surface light source,
        // which also has the platform run the cache's screen stage before Split RC's every frame
        // (`encodeScreen` runs every attached technique, the output or not). Configured for the one
        // world cache that offers a lookup: GI-1.2's hash grid with its multibounce (the cache's
        // `worldCache: 'auto'` picks SHaRC with no DDGI under it, and SHaRC offers none).
        // `cacheFeedback` for the third choice: a second ray's cell also hands back the bounced light
        // it holds, so the grid carries every bounce rather than two (split-rc-settings.ts).
        const cacheFeedback = bounceCacheFeedback(this.settings.bounceSource);
        const wantsCache = this.settings.secondBounce && solverBounceSource(this.settings.bounceSource) === 'world-cache';
        const cache = wantsCache ? platform.addTechnique(new RadianceCacheTechnique({ worldCache: 'gi1-hash-grid', useMultibounce: true, cacheFeedback })) : null;
        this.bounceCache = cache;
        const technique = platform.addTechnique(new SplitRcTechnique(techniqueSettings(this.settings)));
        this.technique = technique;
        if (cache) platform.setSurfaceLightSource(technique, cache);
        platform.setOutput(technique);
        // A GILimitError (the history needs a bigger storage binding than the device has) arrives here.
        const preparing = platform.prepare();
        // Chrome sends the compile requests when this JavaScript task ends (ThreeGI's file comment).
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (this.disposed) return;
        // Split RC spends no world-space budget: its whole frame is the screen stage.
        const threeGI = new ThreeGI(platform, loaded.scene, { preparing, budget: { units: 0 }, environment: environmentFor(loaded.manifest), warn: (message) => this.warn(message) });
        this.threeGI = threeGI;
        // Only this technique's camera sees its GI light; the adapter keeps the layers when it replaces the light.
        threeGI.light.layers.set(LAYER_SPLIT_RC);
        threeGI.update(this.camera, 0);
        await preparing;
        if (this.disposed) return;
        this.giGraph = this.buildGiGraph(threeGI);
        this.phase = 'ready';
    }

    /**
     * The scene pass with the GI frame, the screen stage and the composite;
     * under the upscaler at its render resolution, with the upscaler after
     * the composite (file comment, "The upscaler").
     */
    private buildGiGraph(threeGI: ThreeGI): GiGraph {
        const scenePass = pass(this.context.loaded.scene, this.camera);
        // The upscaler reads the pass's motion: the screen inputs draw three's `velocity` under the name it reads.
        const stage = screenInputs(scenePass, threeGI, { channels: { velocity: this.upscale !== null } });
        scenePass.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView), ...stage.outputs }));
        // No short-range occlusion, at either resolution (the composite's default).
        const composite = ddgi(scenePass, threeGI, { occlusion: false });
        const picture = withGiFrameFirst(() => threeGI.update(this.camera), stage.encodeBefore(composite as unknown as Node));
        if (!this.upscale) {
            threeGI.jitter = null;
            return { scenePass, stage, upscaler: null, output: picture };
        }
        const upscaler = this.upscaled(scenePass, picture, GI_SCREEN_VELOCITY_OUTPUT, this.upscale);
        threeGI.jitter = upscaleJitter(this.camera, upscaler);
        return { scenePass, stage, upscaler, output: upscaler as unknown as Node };
    }

    /**
     * The scene pass alone; under the upscaler at its render resolution into
     * an upscaler of its own, as `upscaleScene` builds it (built here so its
     * pass can be disposed).
     */
    private buildPlainGraph(): Graph {
        const scenePass = pass(this.context.loaded.scene, this.camera);
        if (!this.upscale) return { scenePass, upscaler: null, output: scenePass as unknown as Node };
        scenePass.setMRT(mrt({ output, velocity }));
        const upscaler = this.upscaled(scenePass, scenePass.getTextureNode('output') as unknown as Node, 'velocity', this.upscale);
        return { scenePass, upscaler, output: upscaler as unknown as Node };
    }

    /** `color` from `scenePass` upscaled to the display: the pass is drawn at the preset's render resolution. */
    private upscaled(scenePass: PassNode, color: Node, velocityOutput: string, settings: UpscaleSettings): UpscalerNode {
        const quality = UPSCALER_QUALITY[settings.quality];
        scenePass.setResolutionScale(1 / getQualityModeRatio(quality));
        return upscale(color, scenePass.getTextureNode('depth'), scenePass.getTextureNode(velocityOutput), this.camera, { quality });
    }

    private fail(error: unknown): void {
        if (this.disposed) return;
        this.phase = 'failed';
        this.failure = error instanceof Error ? error.message : String(error);
        console.error(`Split radiance cascades could not start: ${this.failure}`);
    }

    private warn(message: string): void {
        if (this.warnings.has(message) || message.includes('RectAreaLight is not mirrored into GI')) return;
        this.warnings.add(message);
        console.warn(`Split RC: ${message}`);
    }

    /** The graph on screen: with GI once started, unless GI is off. */
    private get shownGraph(): Graph {
        const graph = this.giGraph;
        if (!graph || this.giMode === 'off' || this.phase !== 'ready') return this.plainGraph;
        return graph;
    }

    get outputNode(): Node {
        return this.shownGraph.output;
    }

    get ready(): boolean {
        return this.phase !== 'preparing';
    }

    get progress(): number {
        return this.ready ? 1 : 0;
    }

    get prepareGeneration(): number {
        return 0;
    }

    get failed(): string | null {
        return this.failure;
    }

    /** The GI pipeline's scene pass and composite once started (for checks that read them back), or null. */
    get giNodes(): { readonly scenePass: PassNode; readonly output: Node } | null {
        const graph = this.giGraph;
        return graph ? { scenePass: graph.scenePass, output: graph.output } : null;
    }

    /** The upscaler of the pipeline with GI, while upscaled and once it has been built (its render and display sizes), or null. */
    get giUpscaler(): Upscaler | null {
        return this.giGraph?.upscaler?.upscaler ?? null;
    }

    /** The core technique once started (its solver and irradiance, for checks and readbacks), or null. */
    get splitRc(): SplitRcTechnique | null {
        return this.technique;
    }

    /** The platform Split RC runs on once started (its scene, tracer and shading module, for tools), or null. */
    get giPlatform(): GIPlatform | null {
        return this.platform;
    }

    get currentSettings(): Readonly<SplitRcViewerSettings> {
        return this.settings;
    }

    /** The numbers for the stats box, or null until it runs. */
    statsSnapshot(): SplitRcStatsSnapshot | null {
        const technique = this.technique;
        if (!technique || this.phase !== 'ready') return null;
        const stats = this.platform?.stats;
        // Timings arrive a few frames late: until the first timed frame of the solver is read there is none of its passes.
        const passes = splitRcPassTimes(stats?.passes ?? [], this.passTimes);
        const timingsPending = this.context.hasTimestamps && passes.size === 0;
        return { counters: technique.counters, memoryBytes: technique.memoryBytes, tracePath: technique.tracePath, settings: this.settings, passes, timingsPending };
    }

    setGiMode(mode: GiMode): void {
        const shownBefore = this.shownGraph;
        this.giMode = mode;
        this.applyLayers();
        // GI off and on are separate upscalers: the one coming back on screen last drew some
        // frames ago, maybe from elsewhere, so it starts its history again rather than blend it in.
        const shown = this.shownGraph;
        if (shown !== shownBefore) shown.upscaler?.upscaler?.resetHistory();
    }

    /**
     * Turns the upscaler on or off: both pictures are built again, with or
     * without it. Split RC itself goes on (file comment, "the history").
     */
    setUpscale(settings: UpscaleSettings | null): void {
        this.upscale = settings ? { ...settings } : null;
        // The viewer asks for the new `outputNode` before it draws again, so the old graphs are no longer drawn.
        const oldPlain = this.plainGraph;
        this.plainGraph = this.buildPlainGraph();
        disposeGraph(oldPlain);
        const oldGi = this.giGraph;
        if (oldGi && this.threeGI) {
            this.giGraph = this.buildGiGraph(this.threeGI);
            oldGi.stage.dispose();
            disposeGraph(oldGi);
        }
    }

    syncCamera(viewerCamera: ReturnType<typeof createViewCamera>): void {
        copyViewerCamera(viewerCamera, this.camera);
    }
    describe(): string {
        switch (this.phase) {
            case 'preparing':
                return 'Starting: compiling the GPU programs and copying the scene';
            case 'failed':
                return `Could not start: ${this.failure}`;
            case 'ready': {
                const { spacing, rayStride, maxProbes, secondBounce } = this.settings;
                const rays = rayStride === 1 ? 'one ray a pixel' : `one ray per ${rayStride} × ${rayStride} pixels`;
                const bounce = secondBounce ? bounceSourceWords(this.technique?.bounceSource ?? 'cascades', this.settings.bounceSource) : '';
                const memory = ((this.technique?.memoryBytes ?? 0) / 2 ** 20).toFixed(0);
                // The cache runs whole to feed the bounce: its memory is part of what this costs.
                const cacheMemory = this.bounceCache ? ` (and ${(this.bounceCache.memoryBytes / 2 ** 20).toFixed(0)} MiB for the radiance cache)` : '';
                return `Probes where the picture shows a surface, ${formatMetres(spacing)} apart near the camera, up to ${maxProbes.toLocaleString('en')} in the finest cascade; ${rays}${bounce}; ${memory} MiB${cacheMemory}${this.describeUpscale()}`;
            }
        }
    }

    /** The render size under the upscaler, as a clause for `describe` (empty at full resolution). */
    private describeUpscale(): string {
        if (!this.upscale) return '';
        const upscaler = this.giUpscaler;
        if (!upscaler) return `; upscaled (${this.upscale.quality})`;
        return `; drawn at ${upscaler.renderWidth} × ${upscaler.renderHeight} and upscaled to ${upscaler.displayWidth} × ${upscaler.displayHeight} (${this.upscale.quality})`;
    }

    encodePrepareStep(): boolean {
        return this.ready;
    }

    restartPrepare(): void {}

    notePrepareFinished(): void {}

    describeSettings(): Record<string, number | string> {
        return {
            spacing_m: this.settings.spacing,
            max_probes: this.settings.maxProbes,
            level_distance_m: this.settings.levelDistance,
            levels: this.settings.levels,
            ray_stride_px: this.settings.rayStride,
            second_bounce: this.settings.secondBounce ? 1 : 0,
            bounce_source: this.technique?.bounceSource ?? solverBounceSource(this.settings.bounceSource),
            // The stacked radiance cache's `cacheFeedback` (the choice 'world-cache-feedback'); 0 without the cache.
            cache_feedback: this.bounceCache && bounceCacheFeedback(this.settings.bounceSource) ? 1 : 0,
            react_to_changes: this.settings.reactToChanges ? 1 : 0,
            change_kept_rays: this.settings.changeKeptRays,
            decay: this.settings.decay,
            held_rays: this.settings.heldRays,
            skip_repeated_requests: this.settings.skipRepeatedRequests ? 1 : 0,
            adaptive_levels: this.settings.adaptiveLevels ? 1 : 0,
            bounce_from_screen_probes: this.settings.bounceFromScreenProbes ? 1 : 0,
            blending_radius: this.settings.blendingRadius,
            hit_samples: this.settings.hitSamples,
            hit_grid_cell_m: this.settings.hitGridCellSize,
            hit_grid_max_samples: this.settings.hitGridMaxSamples,
            direction_frame: this.settings.directionFrame,
            secondary_levels_coarser: this.settings.secondaryLevelsCoarser,
            // 'off' for none, as the link writes it.
            hit_grid_change_kept_samples: this.settings.hitGridChangeKeptSamples ?? 'off',
            light_storage: this.settings.lightStorage,
        };
    }

    async warmUp(): Promise<void> {
        await this.context.device.queue.onSubmittedWorkDone();
    }

    dispose(): void {
        this.disposed = true;
        this.giGraph?.stage.dispose();
        if (this.giGraph) disposeGraph(this.giGraph);
        disposeGraph(this.plainGraph);
        this.threeGI?.dispose();
        this.platform?.dispose();
    }

    private applyLayers(): void {
        applyViewLayers(this.camera.layers, this.giMode, [LAYER_SPLIT_RC]);
    }
}

function disposeGraph(graph: Graph): void {
    graph.upscaler?.dispose();
    graph.scenePass.dispose();
}

/**
 * `picture`, with `giFrame` run once per frame before anything else in it
 * (file comment, "when the GI frame runs"). The event is built first, in the
 * function's stack ahead of its result, so its update-before comes ahead of
 * the screen stage's in `picture`. The gallery's reconstruction does the same
 * (examples/cascades/11-radiance-cascades/reconstruction.ts).
 */
function withGiFrameFirst(giFrame: () => void, picture: Node): Node {
    return Fn(() => {
        OnBeforeFrameUpdate(giFrame);
        return picture;
    })() as unknown as Node;
}

/**
 * The upscaler's jitter for `ThreeGI.jitter` (file comment, "the jitter"):
 * `upscalerJitter` at the upscaler's current render size, read only while
 * the jitter is on the camera. The upscaler puts it there as a view offset
 * between its `beginFrame` and `endFrame`, and the viewer sets no view offset
 * of its own, so a camera without one drew this frame unjittered: the first
 * frame after the pipeline is built (its hooks are registered while that
 * frame builds), before the upscaler is ready, or when another node in the
 * pipeline owns the view offset (a wipe of two upscaled techniques). The
 * platform then gets no jitter and the camera's own projection.
 */
function upscaleJitter(camera: PerspectiveCamera, node: UpscalerNode): ThreeGIJitter {
    const applied = (): ThreeGIJitter | null => {
        const upscaler = node.upscaler;
        if (!upscaler || camera.view?.enabled !== true) return null;
        return upscalerJitter(upscaler, upscaler.renderWidth, upscaler.renderHeight);
    };
    return {
        ndc: () => applied()?.ndc() ?? null,
        unjitteredProjection: () => applied()?.unjitteredProjection() ?? camera.projectionMatrix.elements,
    };
}

/** The viewer's settings as the core technique takes them; the rest are the solver's defaults. */
/** How the description names the second bounce's source, for each viewer choice. */
const BOUNCE_SOURCE_WORDS: Record<SplitRcViewerBounceSource, string> = {
    cascades: ', second bounce on',
    'world-cache': ", second bounce from the radiance cache's hash grid",
    'world-cache-feedback': ", second bounce from the radiance cache's hash grid, every bounce (cache feedback)",
    // Until its warm-up gate opens (some seconds) the network adds nothing; the stats say when ("network bounce on").
    network: ', second bounce from a small neural network (an experiment; it adds nothing while it learns the scene)',
    'hit-grid': ", second bounce from Split RC's own hash grid of surface light (an experiment)",
};

/**
 * The words for the bounce the technique prepared, which is the viewer's
 * choice unless the technique fell back to its own cascades (no technique
 * offered the hash grid, or the network's private package is missing).
 * The solver's `'world-cache'` is either hash grid choice; the setting says which.
 */
function bounceSourceWords(prepared: SplitRcBounceSource, chosen: SplitRcViewerBounceSource): string {
    if (prepared === 'world-cache') return BOUNCE_SOURCE_WORDS[bounceCacheFeedback(chosen) ? 'world-cache-feedback' : 'world-cache'];
    return BOUNCE_SOURCE_WORDS[prepared];
}

function techniqueSettings(settings: SplitRcViewerSettings): Partial<SplitRcTechniqueSettings> {
    return {
        spacing: settings.spacing,
        maxProbes: settings.maxProbes,
        levelDistance: settings.levelDistance,
        levels: settings.levels,
        rayStride: settings.rayStride,
        secondBounce: settings.secondBounce,
        bounceSource: solverBounceSource(settings.bounceSource),
        // Null is the solver's "no response to changes".
        changeKeptRays: settings.reactToChanges ? settings.changeKeptRays : null,
        decay: settings.decay,
        heldRays: settings.heldRays,
        skipRepeatedRequests: settings.skipRepeatedRequests,
        adaptiveLevels: settings.adaptiveLevels,
        bounceFromScreenProbes: settings.bounceFromScreenProbes,
        blendingRadius: settings.blendingRadius,
        hitSamples: settings.hitSamples,
        // Read only with the bounce from the hit grid. Its response to changes goes with the history's:
        // "react to changes" off turns both off.
        hitGrid: {
            cellSize: settings.hitGridCellSize,
            maxSamples: settings.hitGridMaxSamples,
            changeKeptSamples: settings.reactToChanges ? settings.hitGridChangeKeptSamples : null,
        },
        directionFrame: settings.directionFrame,
        secondaryLevelsCoarser: settings.secondaryLevelsCoarser,
        lightStorage: settings.lightStorage,
    };
}
