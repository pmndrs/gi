/**
 * Split Radiance Cascades (`SplitRcTechnique`, docs/radiance-cascades/SPEC.md)
 * through the three.js adapter, built the way the radiance cache is
 * (radiance-cache-technique.ts), since both are screen-space techniques:
 *
 *   pass(scene, camera) with mrt({ output, giAlbedo, normal, ...screenInputs.outputs })
 *   -> the screen stage (`screenInputs(...).encodeBefore`): the platform's
 *      `encodeScreen` on the pass's depth and normals, where Split RC runs its
 *      whole frame (positions from depth, probes, rays, merge, shading)
 *   -> the composite (`ddgi(pass, threeGI)`): the pass's colour plus
 *      `giAlbedo × E / π`, E read by screen position from Split RC's
 *      irradiance texture.
 *
 * Each frame `ThreeGI.update` runs before the pipeline (the frame's `encode`,
 * which for Split RC does nothing but hand the camera to the screen stage).
 * GI off draws the same scene pass without the stage and the composite, so no
 * GI work runs; GI only hides the direct lights from the camera. Its GI light
 * (for surfaces the composite doesn't take, such as transparent ones) lives on
 * its own layer, so the other techniques in a wipe don't see it.
 *
 * Every setting shapes the solver's buffers, so a change makes a new
 * technique (`ViewerCore.configureSplitRc`), as the radiance cache's restart
 * toggles do: its history starts over.
 *
 * Not yet: the upscaler (as for the radiance cache, the screen stage would
 * need the upscaler's jitter) and debug views.
 *
 * The stats box shows the GPU time of each pass from the platform's timer,
 * which reads the screen stage's passes (NOTES, "The platform's GPU timer
 * times the screen stage since P6.6").
 */

import { mrt, normalView, output, packNormalToRGB, pass } from 'three/tsl';
import type { Node, PassNode } from 'three/webgpu';
import { createGI, ddgi, giAlbedo, GI_ALBEDO_OUTPUT, GI_NORMAL_OUTPUT, screenInputs, ThreeGI, type GIPlatform, type ScreenInputsNode } from '../ddgi/library';
import { SplitRcTechnique, type SplitRcTechniqueSettings } from '../../../../packages/gi/src/radiance-cascades';
import { splitRcPassTimes } from '../stats/split-rc-stats';
import { applyViewLayers, LAYER_SPLIT_RC, type GiMode } from '../scene/layers';
import { environmentFor } from './radiance-cache-technique';
import { DEFAULT_SPLIT_RC_VIEWER_SETTINGS, formatMetres, splitRcSettingsProblem, type SplitRcViewerSettings } from './split-rc-settings';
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

/** The pipeline with GI: the scene pass, its screen stage and the composite. */
interface GiGraph {
    readonly scenePass: PassNode;
    readonly stage: ScreenInputsNode;
    readonly output: Node;
}

export class SplitRcViewerTechnique implements GiTechnique {
    readonly id: TechniqueId = 'split-rc';
    readonly label = 'Split radiance cascades';
    readonly camera = createViewCamera();
    readonly supportsUpscale = false;

    private giMode: GiMode = 'on';
    private readonly settings: SplitRcViewerSettings;
    private platform: GIPlatform | null = null;
    private technique: SplitRcTechnique | null = null;
    private threeGI: ThreeGI | null = null;
    private phase: Phase = 'preparing';
    private failure: string | null = null;
    private disposed = false;
    /** The scene pass alone: GI off, and the picture while the platform prepares. */
    private readonly plainPass: PassNode;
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
        this.plainPass = pass(context.loaded.scene, this.camera);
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
        const technique = platform.addTechnique(new SplitRcTechnique(techniqueSettings(this.settings)));
        this.technique = technique;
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

    private buildGiGraph(threeGI: ThreeGI): GiGraph {
        const scenePass = pass(this.context.loaded.scene, this.camera);
        const stage = screenInputs(scenePass, threeGI);
        scenePass.setMRT(mrt({ output, [GI_ALBEDO_OUTPUT]: giAlbedo, [GI_NORMAL_OUTPUT]: packNormalToRGB(normalView), ...stage.outputs }));
        // No short-range occlusion: the pass is full resolution (the composite's default there too).
        const composite = ddgi(scenePass, threeGI, { occlusion: false });
        return { scenePass, stage, output: stage.encodeBefore(composite as unknown as Node) };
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

    get outputNode(): Node {
        const graph = this.giGraph;
        if (!graph || this.giMode === 'off' || this.phase !== 'ready') return this.plainPass as unknown as Node;
        return graph.output;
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

    /** The core technique once started (its solver and irradiance, for checks and readbacks), or null. */
    get splitRc(): SplitRcTechnique | null {
        return this.technique;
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
        this.giMode = mode;
        this.applyLayers();
    }

    /** Not upscaled yet (file comment). */
    setUpscale(_settings: UpscaleSettings | null): void {}

    syncCamera(viewerCamera: ReturnType<typeof createViewCamera>): void {
        copyViewerCamera(viewerCamera, this.camera);
    }

    /** The frame's `encode` (the camera the screen stage rebuilds positions with), before the pipeline draws. */
    renderBeforePipeline(): void {
        const threeGI = this.threeGI;
        if (!threeGI || this.phase !== 'ready' || this.giMode === 'off') return;
        threeGI.update(this.camera);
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
                const bounce = secondBounce ? ', second bounce on' : '';
                const memory = ((this.technique?.memoryBytes ?? 0) / 2 ** 20).toFixed(0);
                return `Probes where the picture shows a surface, ${formatMetres(spacing)} apart near the camera, up to ${maxProbes.toLocaleString('en')} in the finest cascade; ${rays}${bounce}; ${memory} MiB`;
            }
        }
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
            react_to_changes: this.settings.reactToChanges ? 1 : 0,
            change_kept_rays: this.settings.changeKeptRays,
        };
    }

    async warmUp(): Promise<void> {
        await this.context.device.queue.onSubmittedWorkDone();
    }

    dispose(): void {
        this.disposed = true;
        this.giGraph?.stage.dispose();
        this.giGraph?.scenePass.dispose();
        this.plainPass.dispose();
        this.threeGI?.dispose();
        this.platform?.dispose();
    }

    private applyLayers(): void {
        applyViewLayers(this.camera.layers, this.giMode, [LAYER_SPLIT_RC]);
    }
}

/** The viewer's settings as the core technique takes them; the rest are the solver's defaults. */
function techniqueSettings(settings: SplitRcViewerSettings): Partial<SplitRcTechniqueSettings> {
    return {
        spacing: settings.spacing,
        maxProbes: settings.maxProbes,
        levelDistance: settings.levelDistance,
        levels: settings.levels,
        rayStride: settings.rayStride,
        secondBounce: settings.secondBounce,
        // Null is the solver's "no response to changes".
        changeKeptRays: settings.reactToChanges ? settings.changeKeptRays : null,
    };
}
