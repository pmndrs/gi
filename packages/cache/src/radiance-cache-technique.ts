/**
 * The radiance cache: a faithful WebGPU port of AMD's GI-1.0/1.2 as Capsaicin
 * v1.3 builds it (docs/internal/design/radiance-cache.md). The screen probes,
 * traced and blended into the probe atlas every frame (RC2.1), then
 * projected to SH and interpolated per pixel into irradiance the shading
 * module reads by screen position (RC2.2, screen-irradiance.ts), with their
 * debug views. The world cache (phase 3, RC3.2) lights the probe rays' hits;
 * the probes carry over from frame to frame (RC4.1, screen-probe-history.ts).
 *
 * Per frame, in `encodeScreen` (after the host's `encode` and its depth and
 * normal pass), the passes Capsaicin runs for the screen probes
 * (`GI1::render`, gi1.cpp:2250-2557):
 *
 * 1. `ClearCounters` (gi1.comp:163);
 * 2. `ReprojectScreenProbes` (gi1.comp:292), then the off-screen cache's
 *    lookup: `CountScreenProbes` (gi1.comp:502), the platform's scan and
 *    `ScatterScreenProbes` (gi1.comp:542);
 * 3. `SpawnScreenProbes` (gi1.comp:555), the platform's stream compaction
 *    (Capsaicin's `gfxCommandScanSum`, gi1.cpp:2305) and `CompactScreenProbes`
 *    (gi1.comp:581), dispatched indirectly on the kept count, then
 *    `PatchScreenProbes` (gi1.comp:616) on the empty tiles;
 * 4. `SampleScreenProbes` (gi1.comp:646) and `PopulateScreenProbesMain`
 *    (gi1.comp:1160);
 * 5. the world cache (`world-cache/`, RC3.2): Capsaicin's hash grid inserts
 *    the hits' cells, lights one light sample per hit, updates its tiles and
 *    resolves its radiance into the probe rays (gi1.cpp:2238-2253 and
 *    2335-2528, here after the trace: `encodeWorldCache`);
 * 6. `BlendScreenProbes` (gi1.comp:1167) into the probe atlas, the mask and
 *    the cache, then `ReorderScreenProbes` (gi1.comp:1334) of the cache's LRU;
 * 7. the platform's SSGI (`gi/ssgi`, Capsaicin's SSGI technique, RC4.2), then
 *    `FilterProbeMask` (gi1.comp:249), `FilterScreenProbes` twice
 *    (gi1.comp:1357, RC4.2), `ProjectScreenProbes` (gi1.comp:1446) and
 *    `InterpolateScreenProbes` (gi1.comp:1515): screen-irradiance.ts (RC2.2);
 *    then the GI denoiser, `ReprojectGI` (gi1.comp:3997) and `FilterGI` × 2
 *    (gi1.comp:4105), on by default as in Capsaicin (gi1.cpp:2881-2926;
 *    gi-denoiser.ts, RC4.3): the composite reads its output;
 * 8. the screen's depth and normals copied for the next frame's reprojection.
 *
 * Capsaicin dispatches the per-ray passes over every possible ray
 * (`max_ray_count`, gi1.cpp:2323-2542) with an early return past the probe
 * count, and so do we: they are not sized on the GPU in Capsaicin.
 *
 * After each `prepare` it traces nothing until the platform's first mesh
 * trees are built (`waitingForTrees`, pmndrs/gi#159): rays miss a mesh that
 * has no tree yet, so a frame traced then sees the sky where the scene is,
 * and the screen probes' history, the world cache and the denoiser carry it
 * for dozens of frames (Sponza opened at 6.4 times its settled light).
 *
 * Resources that depend on the screen's size are made when the size changes,
 * as Capsaicin's `ensureMemoryIsAllocated` does (gi1.cpp:113); that makes
 * buffers and textures, never pipelines. Everything the spawn tiles need is
 * made in `prepare`, for the largest screen the device can draw.
 */

import { probeSums } from './wgsl/capsaicin.ts';
import type { GpuCompaction, GpuIndirectArgs, GpuScreenSpaceGI, ScreenSpaceGITextures } from '@pmndrs/gi-core/platform/contract/compute';
import { ChangeEventTracker } from '@pmndrs/gi-core/platform/contract/change-events';
import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import type { FrameCamera, FrameScreen } from '@pmndrs/gi-core/platform/contract/frame';
import type { RayScratch } from '@pmndrs/gi-core/platform/contract/shade';
import type { DebugView } from '@pmndrs/gi-core/platform/contract/stats';
import type { SurfaceLightLookup } from '@pmndrs/gi-core/platform/contract/surface-light';
import type { GITechnique, TechniqueContext, TechniqueFrame, TechniqueRequirements, TechniqueScreenFrame } from '@pmndrs/gi-core/platform/contract/technique';
import type { ComputeKernel, WgslModule } from '@pmndrs/gi-core/platform/contract/wgsl';
import { cameraRelativeInverseViewProjection, cameraRelativeViewProjection } from './camera.ts';
import { compactReceivers } from './compact-receivers.ts';
import { SHARC_MAX_CHANGE_BOXES } from './world-cache/sharc/sharc-wgsl.ts';
import { EmitterMotionWindow, probeMotionOptions, splitEmitterMotion } from './emitter-motion.ts';
import { SphereLighting } from './sphere-light.ts';
import { RadianceCacheDenoiser } from './gi-denoiser.ts';
import { ScreenIrradiance, screenProbeCellSize } from './screen-irradiance.ts';
import { armedAtChangeEdge, historyChangesFromEvents, historyChangesWords, ScreenProbeHistory, type HistoryChanges, type HistoryResources } from './screen-probe-history.ts';
import { ScreenCutDetection } from './cut-detection.ts';
import { depthMotionWanted, screenMotionSource, ScreenDepthMotion } from './depth-motion.ts';
import { DEFAULT_RADIANCE_CACHE_SETTINGS, PROBE_SIZE, PROBE_SPAWN_TILE_SIZE, SCREEN_HISTORY_SETTINGS, resolveWorldCache, screenProbeLayout, type RadianceCacheSettings, type ScreenProbeLayout, type WorldCacheKind } from './settings.ts';
import { RadianceCacheShadingModule } from './shading.ts';
import { HashGridCache } from './world-cache/hash-grid-cache.ts';
import { SharcCache } from './world-cache/sharc/sharc-cache.ts';
import { beginTimedPass, POPULATE_TRACE_SECTION, SSGI_SECTION, timedPassName } from './timed-pass.ts';
import { loadMlp } from './neural-cache/mlp-loader.ts';
import { NeuralTail } from './neural-cache/neural-tail.ts';
import type { WorldCache, WorldCacheChanges, WorldCacheFrame, WorldCacheProbeRays } from './world-cache/world-cache.ts';
import type { WorldCacheTemporalFeedback } from './world-cache/temporal-feedback.ts';
import { WorldCacheCellsView } from './world-cache-cells-view.ts';
import { DEBUG_ENTRY_POINT, DEBUG_GROUP, DEBUG_UNIFORM_BYTES, DEBUG_UNIFORM_OFFSETS, DEBUG_WGSL, RADIANCE_CACHE_DEBUG_VIEW, type RadianceCacheDebugViewId } from './wgsl/debug.ts';
import {
    BLEND_GROUP,
    blendWgsl,
    CLEAR_COUNTERS_GROUP,
    CLEAR_COUNTERS_WGSL,
    COMPACT_GROUP,
    COMPACT_WGSL,
    COUNTERS_BYTES,
    ENTRY_POINT,
    FRAME_UNIFORM_BYTES,
    FRAME_UNIFORM_OFFSETS,
    HISTORY_CHANGES_BYTES,
    MAX_HISTORY_CHANGE_BOXES,
    historyWordsLayout,
    POPULATE_GROUP,
    populateWgsl,
    PROBE_RAY_BYTES,
    PROBE_RAYS_HEADER_BYTES,
    PROBE_SPAWN_SEEDS_OFFSET,
    SAMPLE_GROUP,
    sampleWgsl,
    SPAWN_GROUP,
    SPAWN_WGSL,
    WORKGROUP_SIZE,
} from './wgsl/screen-probes.ts';

const BUFFER_USAGE = { storage: 0x80, copySrc: 0x04, copyDst: 0x08, uniform: 0x40 } as const;
const TEXTURE_USAGE = { copySrc: 0x01, textureBinding: 0x04, storageBinding: 0x08 } as const;
const WORD_BYTES = 4;
/** A backup fill's hit distance, never history (D47), and the largest half (Capsaicin's MAX_HIT_DISTANCE as stored, D19). */
const FILL_HIT_DISTANCE = -1;
const LARGEST_HALF = 65504;

/** The technique's id: its passes are timed as `radiance-cache/<pass>`. */
const TECHNIQUE_ID = 'radiance-cache';

/**
 * The most storage buffers any of the radiance cache's compute passes binds in
 * one shader stage, the platform's modules included, in every configuration
 * (worldCache, cellShading, secondBounce, neuralCache, ssgi, denoiser; with
 * and without subgroups). Chrome on Apple GPUs allows 10 per stage (the M5
 * Pro), so the cache's buffers are packed to fit (register D6,
 * pmndrs/gi#49); a device three.js makes itself allows 8, which the cache
 * doesn't fit. Declared in `requirements.limits`, so `GIPlatform.limitNeeds`
 * reports it and `prepare` names the limit on a device below it. A unit test
 * (storage-buffers.test.ts) counts every pass and holds this to the largest.
 */
export const RADIANCE_CACHE_STORAGE_BUFFERS_PER_STAGE = 10;

/** The GPU resources of the probes for one screen size: what tests and debug views read. */
export interface RadianceCacheProbes {
    readonly layout: ScreenProbeLayout;
    /** The frame index the latest `encodeScreen` spawned with (the Halton jitter's index). */
    readonly frameIndex: number;
    /** `g_ScreenProbes_ProbeBuffer`: `rgba16float`, the atlas (8 × 8 cells per probe tile): radiance, hit distance. */
    readonly probeAtlas: GPUTexture;
    /** `g_ScreenProbes_ProbeMaskBuffer`: `r32uint` with a mip chain; level 0 holds each tile's packed seed or 0xffffffff. */
    readonly probeMask: GPUTexture;
    /** One `u32` per spawn tile: 1 when the tile spawned a probe (`g_ScreenProbes_ProbeSpawnScanBuffer`). */
    readonly spawnFlags: GPUBuffer;
    /** One packed seed per spawn tile (`g_ScreenProbes_PreviousProbeSpawnBuffer`); written for spawned tiles only. */
    readonly spawnSeeds: GPUBuffer;
    /** The compacted probes: word 0 the count, then one packed seed each from byte `PROBE_SPAWN_SEEDS_OFFSET`. */
    readonly probeSpawn: GPUBuffer;
    /**
     * The probe rays (`RcProbeRays`, wgsl/screen-probes.ts): the ray count in word 0, then from byte
     * `PROBE_RAYS_HEADER_BYTES` one `PROBE_RAY_BYTES` record per ray: origin, flags, direction as three
     * halves (`g_ScreenProbes_ProbeSpawnSampleBuffer`) and the hit record. Shaped for phase 3's world cache.
     */
    readonly probeRays: GPUBuffer;
    /** The ray results (radiance and hit distance as four halves): `rayScratch.rayResults`. */
    readonly rayScratch: RayScratch;
    /** Each probe tile's nine SH coefficients (`packHalf4`), in a 3 × 3 block of this `rg32uint` texture (register D26). */
    readonly probeSH: GPUTexture;
    /** The interpolated irradiance, screen-sized `rgba16float`: rgb E, alpha Capsaicin's denoiser hint. */
    readonly irradiance: GPUTexture;
    /** The GI denoiser's output (`rgba16float`, rgb E): what the composite reads; null with `settings.denoiser` off. */
    readonly denoisedIrradiance: GPUTexture | null;
    /** The probe filter's first pass output (filtered across only; RC4.2), the atlas' size; after the second pass the atlas holds the filtered probes. */
    readonly filterScratch: GPUTexture;
    /** Both filter passes' output, which the projection reads; `probeAtlas` stays the blended probes, next frame's history (register D59). */
    readonly filteredAtlas: GPUTexture;
    /** The platform's SSGI images of the latest frame (RC4.2), or null with `settings.ssgi` off. */
    readonly occlusion: ScreenSpaceGITextures | null;
    /** The lit image the latest frame wrote for the next frame's SSGI (register D51); zeros without SSGI. */
    readonly combined: GPUTexture;
    /** Capsaicin's append counters (`COUNTER_NAMES`' order), one word each. */
    readonly counters: GPUBuffer;
    /** The history's buffers (RC4.1): last frame's probes, the off-screen cache, the empty and override tiles. */
    readonly history: HistoryResources;
    /** The cache's per-tile list counts and the LRU flags (the scans' inputs, sized for the largest screen). */
    readonly cachedTileListCount: GPUBuffer;
    readonly cachedTileLRUFlags: GPUBuffer;
}

/** Kernels compiled in `prepare`. */
interface Kernels {
    readonly clearCounters: ComputeKernel;
    readonly spawn: ComputeKernel;
    readonly compact: ComputeKernel;
    readonly sample: ComputeKernel;
    readonly populate: ComputeKernel;
    readonly blend: ComputeKernel;
    readonly debug: ComputeKernel;
}

/** What `prepare` makes: everything that doesn't depend on the screen's size. */
interface Prepared {
    readonly kernels: Kernels;
    /** Spawn tiles the buffers below hold: enough for the largest screen the device can draw. */
    readonly spawnTileCapacity: number;
    readonly frameUniforms: GPUBuffer;
    readonly counters: GPUBuffer;
    readonly spawnFlags: GPUBuffer;
    readonly spawnSeeds: GPUBuffer;
    readonly probeSpawn: GPUBuffer;
    readonly compaction: GpuCompaction;
    readonly compactArgs: GpuIndirectArgs;
    readonly clearCountersGroup: GPUBindGroup;
    readonly debugUniforms: GPUBuffer;
    /** `RcHistoryChanges`: this frame's changed boxes for the blend's running mean (D46). */
    readonly historyChanges: GPUBuffer;
    /** The probes' history: reprojection, the off-screen cache, the patch, the reorder (RC4.1). */
    readonly history: ScreenProbeHistory;
    readonly bytes: number;
}

/** What one screen size needs. */
interface ScreenResources {
    readonly layout: ScreenProbeLayout;
    readonly probeAtlas: GPUTexture;
    readonly probeMask: GPUTexture;
    readonly probeMaskLevel0: GPUTextureView;
    readonly probeRays: GPUBuffer;
    readonly rayScratch: RayScratch;
    readonly history: HistoryResources;
    readonly probeSH: GPUTexture;
    readonly compactGroup: GPUBindGroup;
    readonly bytes: number;
}

/** The previous frame's camera, for the reprojection (`g_PreviousViewProjectionInverse`, `g_PreviousEye`). */
interface PreviousCamera {
    readonly inverseViewProjection: number[];
    readonly eye: readonly [number, number, number];
}

/** Bind groups over the host's screen textures, rebuilt when the host hands over other textures. */
interface ScreenInputGroups {
    readonly depth: GPUTexture;
    readonly normal: GPUTexture;
    /** `FrameScreen.normalEncoding` was `unorm` (the SH debug view decodes the normals as the probes do). */
    readonly normalUnorm: boolean;
    readonly resources: ScreenResources;
    readonly spawn: GPUBindGroup;
    readonly sample: GPUBindGroup;
    readonly populate: GPUBindGroup;
    readonly blend: GPUBindGroup;
}

/**
 * What the platform's throw adds when a host's screen has no velocity and the cache needs it
 * (`TechniqueRequirements.missingScreenChannelHelp`).
 */
export const MOTION_FROM_DEPTH_HELP =
    "A host without velocity can make the radiance cache with `motionFromDepth: true`: it then reprojects by camera motion from the screen's depth, which ghosts on moving objects (DECISIONS 2026-12-01).";

export class RadianceCacheTechnique implements GITechnique<RadianceCacheSettings> {
    readonly id = TECHNIQUE_ID;
    /**
     * Rays through the platform's tracer; the host's depth, normals and
     * motion every frame (`encodeScreen`): the probes are reprojected by
     * `FrameScreen.velocity` (RC4.1), needed, or only preferred with
     * `settings.motionFromDepth` (camera motion from depth where the host has
     * none; depth-motion.ts). With `settings.ssgi` also the host's
     * lit image and albedo, which make the lit image SSGI reads (RC4.2,
     * register D51).
     */
    readonly requirements: TechniqueRequirements;
    readonly settings: RadianceCacheSettings;
    /** Reads the interpolated irradiance by screen position (shading.ts). */
    readonly shading: RadianceCacheShadingModule;
    /**
     * Drawn per pixel through the shading module's `giDebugColor` by screen
     * position; {@link encodeDebugView} draws the same views engine-free.
     */
    readonly debugViews: readonly DebugView[] = [
        {
            kind: 'screen',
            id: RADIANCE_CACHE_DEBUG_VIEW.probeAtlas,
            label: 'Probe atlas',
            description: "Each probe's 8 × 8 cells of incoming light, drawn in its own 8 × 8 pixel tile; tiles without a probe this frame are a dark checkerboard.",
        },
        { kind: 'screen', id: RADIANCE_CACHE_DEBUG_VIEW.probeMask, label: 'Probe mask', description: 'Which 8 × 8 tiles hold a probe this frame: a colour per probe, its seed pixel white.' },
        {
            kind: 'screen',
            id: RADIANCE_CACHE_DEBUG_VIEW.sphericalHarmonics,
            label: 'Probe SH',
            description: "The light of each tile's probe as its nine SH coefficients hold it, along the pixel's normal, as a white surface would reflect it.",
        },
        {
            // EX.1: an image the technique draws (world-cache-cells-view.ts), not a `giDebugColor` view.
            kind: 'image',
            id: RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells,
            label: 'World-cache cells',
            description:
                "The world cache's cells where they sit in the scene (the hash grid's or SHaRC's, whichever runs), coloured by their samples: blue few, green half, red full; grey where there is no cell; dark lines at the cell edges, so the cells' growth with distance shows.",
            encode: (encoder, target) => this.encodeDebugView(encoder, RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells, target),
        },
    ];
    readonly msPerUnit: number | undefined = undefined;

    private context: TechniqueContext | null = null;
    private prepared: Prepared | null = null;
    /** The world-cache slot's backend, made in `prepare`: Capsaicin's hash grid (RC3.2) or, with `worldCache: 'sharc'`, the SHaRC cache (P6.1). */
    private cache: WorldCache | null = null;
    /** EX.1's cells view, compiled in `prepare` for that prepare's world cache. */
    private cellsView: WorldCacheCellsView | null = null;
    /** `resetHistory` empties the cache at the next `encodeScreen` (it has no encoder of its own). */
    private worldCacheResetPending = false;
    /** `worldCache: 'auto'` now means another backend than the one `prepare` made, and that was said once (P6.7). */
    private worldCacheStaleWarned = false;
    /** P6.4's neural tail (register E11), with `neuralCache: 'tail'`; null otherwise. */
    private tail: NeuralTail | null = null;
    private screenResources: ScreenResources | null = null;
    private inputGroups: ScreenInputGroups | null = null;
    /** SH projection and per-pixel interpolation (RC2.2): made in `prepare`. */
    private irradiance: ScreenIrradiance | null = null;
    /** The image-space GI denoiser (RC4.3): made in `prepare`. */
    private denoiser: RadianceCacheDenoiser | null = null;
    /** The platform's SSGI (RC4.2), made in `prepare` when `settings.ssgi` is on. */
    private screenSpaceGI: GpuScreenSpaceGI | null = null;
    private latestFrameIndex = 0;
    /** The camera of the latest `encodeScreen`, which the next one reprojects from. */
    private previousCamera: PreviousCamera | null = null;
    /**
     * RC3.6 (register D68): the lit image the last frame wrote (its size and camera), which this
     * frame's temporal feedback reads; null when the last frame wrote none (or after a reset).
     */
    private litImage: { readonly width: number; readonly height: number; readonly camera: Pick<FrameCamera, 'position' | 'view' | 'projection' | 'jitter'> } | null = null;
    private readonly frameWords = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    /**
     * The scene's changes as events (platform contract): the world cache's
     * cells (E8, E9) and the screen probes' running means (D46) forget their
     * history once per epoch of an event, not on every frame of a change that
     * goes on. Fed in `encode`, read in `encodeScreen`. 15 events with a box
     * at most, plus one with none: the world cache's uniform holds 16.
     */
    private readonly changeEvents = new ChangeEventTracker({ maxEvents: 15 });
    private emitterBounds: HistoryChanges['boxes'] = [];
    private readonly probeWindow = new EmitterMotionWindow();
    private probeReceivers: HistoryChanges['boxes'] = [];
    private readonly emitterWindow = new EmitterMotionWindow();
    private indirectReceivers: HistoryChanges['boxes'] = [];
    private movingReceivers: HistoryChanges['boxes'] = [];
    private denoiserMoving: HistoryChanges['boxes'] = [];
    /** Camera-cut detection (cut-detection.ts), made in `prepare` when `settings.cutDetection` is on. */
    private cutDetection: ScreenCutDetection | null = null;
    /**
     * Camera motion from the host's depth (depth-motion.ts), made in `prepare` when cut detection
     * or a depth-motion setting is on: the cut detector reads it, and with `motionFromDepth` the
     * reprojection and the denoiser take it where the host's screen has no velocity.
     */
    private depthMotion: ScreenDepthMotion | null = null;
    /** The depth motion was encoded last frame, so its previous frame is last frame's (encodeMotion). */
    private depthMotionCurrent = false;
    /** Frames whose screen motion was camera motion from depth, for `stats.counters` and the GPU page. */
    private framesMovedByDepth = 0;
    /**
     * Set by `prepare`, cleared at the first `encodeScreen` that finds the platform's mesh trees
     * built (see `waitingForTrees`).
     */
    private treesPending = true;
    /** The SCREEN_HISTORY_SETTINGS values the history was made under (null before the first frame). */
    private historyRules: string | null = null;
    private disposed = false;
    private sphere: SphereLighting | null = null;

    /** The GI-1 short mean and variance for post-frame diagnostics. */
    get denoiserShortHistory() {
        return this.denoiser?.shortHistory;
    }

    /** Read-only, current-frame bindings for replaying screen probe interpolation in diagnostics. */
    get interpolationInputs() {
        return this.irradiance?.replayInputs;
    }

    /** Totals with the explicit term and its isolated diagnostic output. */
    get emitterOutputs() {
        return this.sphere?.outputs ?? null;
    }

    /** Force new shadow samples after an external occluder change, keeping temporal filtering. */
    invalidateEmitterVisibility() {
        this.sphere?.invalidateVisibility();
    }

    /** Read the last visibility dispatch for diagnostics, outside timed rendering. */
    async readEmitterWork() {
        return this.sphere?.readWork() ?? null;
    }

    get sphereOutputs() {
        return this.sphere?.outputs ?? null;
    }

    constructor(settings: Partial<RadianceCacheSettings> = {}) {
        // The SHaRC overrides are copied too, so changing them never touches the frozen defaults.
        this.settings = { ...DEFAULT_RADIANCE_CACHE_SETTINGS, ...settings, sharc: { ...settings.sharc } };
        const ssgi = this.settings.ssgi;
        // The host's lit colour and albedo make the lit image SSGI (D51) and the temporal feedback (D68) read.
        const litImage = ssgi || this.settings.useTemporalFeedback;
        // With motionFromDepth the host's velocity is only preferred: a screen without it runs on
        // camera motion from depth (depth-motion.ts). Off, it is needed, and the platform's throw
        // for a screen without it names the setting.
        const velocityPreferred = this.settings.motionFromDepth || this.settings.motionFromDepthAlways;
        this.requirements = {
            queries: ['rays'],
            screen: { velocity: velocityPreferred ? 'preferred' : true, albedo: litImage, lighting: litImage },
            limits: { maxStorageBuffersPerShaderStage: RADIANCE_CACHE_STORAGE_BUFFERS_PER_STAGE },
            ...(velocityPreferred ? {} : { missingScreenChannelHelp: MOTION_FROM_DEPTH_HELP }),
        };
        this.shading = new RadianceCacheShadingModule({ shadingTextures: () => this.shadingTextures() }, ssgi);
    }

    attach(context: TechniqueContext): void {
        this.context = context;
    }

    async prepare(): Promise<void> {
        const context = this.context;
        if (!context) throw new Error('@pmndrs/gi: attach the radiance cache (gi.addTechnique) before prepare');
        if (this.disposed) throw new Error('@pmndrs/gi: this radiance cache was disposed');
        const device = context.device;

        // The world cache first: a device that can't hold it gets GILimitError before anything else is made.
        const many = this.settings.emitterLighting;
        if (many && this.settings.sphereLighting) throw new Error('Choose one explicit lighting mode');
        const sphere = many ?? this.settings.sphereLighting;
        if (sphere && this.wantedWorldCache(context) !== 'sharc') throw new Error('Explicit emitter lighting requires SHaRC');
        const cache = await this.prepareWorldCache(context);

        // gi/direct first: the populate kernel includes its side of the ray scratch (the probe
        // rays' radiance slots; since RC3.2 nothing goes on its work list).
        await context.shade.direct.prepare();
        const workList = context.shade.direct.defaultWorkList;
        const kernel = (label: string, code: string, entryPoint: string, group: GPUBindGroupLayoutDescriptor, modules: readonly WgslModule[] = []) =>
            context.kernels.computeKernel({ label: `${TECHNIQUE_ID}/${label}`, modules, code, entryPoint, ownGroups: [group] });
        // The cells view (EX.1) compiles alongside the kernels below. Both are awaited together, so a
        // failure in either rejects `prepare` once and nothing is left unhandled.
        const compiling = Promise.all([
            kernel('ClearCounters', CLEAR_COUNTERS_WGSL, ENTRY_POINT.clearCounters, CLEAR_COUNTERS_GROUP),
            kernel('SpawnScreenProbes', SPAWN_WGSL, ENTRY_POINT.spawn, SPAWN_GROUP),
            // The platform's GiIndirectArgs and giIndirectItemIndex (code only, nothing bound).
            kernel('CompactScreenProbes', COMPACT_WGSL, ENTRY_POINT.compact, COMPACT_GROUP, [context.compute.indirectModule]),
            kernel('SampleScreenProbes', probeSums(sampleWgsl(!!this.settings.emitterDirectionGate?.uniformWeight), this.settings.fineProbeSums), ENTRY_POINT.sample, SAMPLE_GROUP),
            // Hit shading brings the scene copy and the rays in as its dependencies.
            kernel(`PopulateScreenProbes (${workList})`, populateWgsl(context.shade.direct.traceWgsl('rcRayScratch', workList), many ? 'many' : !!sphere), ENTRY_POINT.populate, sphere ? { entries: [...POPULATE_GROUP.entries, { binding: 6, visibility: 4, buffer: { type: 'uniform' } }] } : POPULATE_GROUP, [context.shade.module]),
            kernel('BlendScreenProbes', probeSums(blendWgsl(this.settings.emitterDirectionGate), this.settings.fineProbeSums), ENTRY_POINT.blend, BLEND_GROUP),
            kernel('debug-view', DEBUG_WGSL, DEBUG_ENTRY_POINT, DEBUG_GROUP),
        ]);
        const [[clearCounters, spawn, compact, sample, populate, blend, debug], cellsView] = await Promise.all([compiling, WorldCacheCellsView.create(context, cache)]);
        const kernels: Kernels = { clearCounters, spawn, compact, sample, populate, blend, debug };
        const irradiance = await ScreenIrradiance.create(context);
        this.screenSpaceGI = this.settings.ssgi ? await context.compute.createScreenSpaceGI({ label: TECHNIQUE_ID }) : null;
        const cutDetection = this.settings.cutDetection ? await ScreenCutDetection.create(device) : null;
        const depthMotion = depthMotionWanted(this.settings) ? await ScreenDepthMotion.create(device) : null;

        // The spawn tiles of the largest screen the device can draw: a few MB at most, so a
        // resize never has to wait for new utilities (their creation is asynchronous).
        const largestScreen = device.limits.maxTextureDimension2D;
        const spawnTileCapacity = Math.ceil(largestScreen / PROBE_SPAWN_TILE_SIZE) ** 2;
        const storage = (label: string, bytes: number, extraUsage = 0): GPUBuffer =>
            device.createBuffer({ label: `${TECHNIQUE_ID} ${label}`, size: bytes, usage: BUFFER_USAGE.storage | BUFFER_USAGE.copySrc | extraUsage });
        const spawnFlags = storage('spawn flags', spawnTileCapacity * WORD_BYTES);
        const spawnSeeds = storage('spawn seeds', spawnTileCapacity * WORD_BYTES);
        const probeSpawn = storage('probe spawn', PROBE_SPAWN_SEEDS_OFFSET + spawnTileCapacity * WORD_BYTES, BUFFER_USAGE.copyDst);
        const counters = storage('counters', COUNTERS_BYTES);
        const frameUniforms = device.createBuffer({ label: `${TECHNIQUE_ID} frame`, size: FRAME_UNIFORM_BYTES, usage: BUFFER_USAGE.uniform | BUFFER_USAGE.copyDst });
        const debugUniforms = device.createBuffer({ label: `${TECHNIQUE_ID} debug view`, size: DEBUG_UNIFORM_BYTES, usage: BUFFER_USAGE.uniform | BUFFER_USAGE.copyDst });
        const historyChanges = device.createBuffer({ label: `${TECHNIQUE_ID} history changes`, size: HISTORY_CHANGES_BYTES, usage: BUFFER_USAGE.uniform | BUFFER_USAGE.copyDst });
        const compaction = await context.compute.createCompaction({ label: `${TECHNIQUE_ID} spawn compaction`, flags: spawnFlags, capacity: spawnTileCapacity });
        const compactArgs = await context.compute.createIndirectArgs({
            label: `${TECHNIQUE_ID} CompactScreenProbes args`,
            count: compaction.count,
            itemsPerWorkgroup: WORKGROUP_SIZE.spawn,
        });
        const history = await ScreenProbeHistory.create(context, counters, this.settings.fineProbeSums);

        const direct = sphere ? await SphereLighting.create(context, sphere) : null;
        this.releaseScreen();
        this.releasePrepared();
        this.sphere = direct;
        this.irradiance = irradiance;
        this.denoiser = new RadianceCacheDenoiser(device);
        this.cutDetection = cutDetection;
        this.depthMotion = depthMotion;
        this.depthMotionCurrent = false;
        this.cache = cache;
        this.cellsView = cellsView;
        this.previousCamera = null;
        // A prepared technique has its pipelines, which says nothing about the scene's trees.
        this.treesPending = true;
        this.prepared = {
            kernels,
            spawnTileCapacity,
            frameUniforms,
            counters,
            spawnFlags,
            spawnSeeds,
            probeSpawn,
            compaction,
            compactArgs,
            clearCountersGroup: device.createBindGroup({ label: `${TECHNIQUE_ID}/ClearCounters`, layout: clearCounters.ownLayouts[0], entries: [{ binding: 0, resource: { buffer: counters } }] }),
            debugUniforms,
            historyChanges,
            history,
            bytes: spawnFlags.size + spawnSeeds.size + probeSpawn.size + counters.size + frameUniforms.size + debugUniforms.size,
        };
    }

    /**
     * No world-space work: the world cache runs in `encodeScreen`, where the
     * probe rays are (Capsaicin updates it from the screen probes' hits), so
     * every unit is left unused. The frame's scene changes go into the change
     * events for the screen stage, whose frame carries none: where they are,
     * the world cells (E8, E9) and the probe cells' running means (D46) start
     * over once per epoch.
     */
    encode(encoder: GPUCommandEncoder, frame: TechniqueFrame): number {
        void encoder;
        const radius = this.worldCacheInUse === 'sharc' ? this.settings.receiverRadius ?? 0 : 0;
        const sampled = this.settings.separateEmitterMotion || this.sphere?.needsSceneChanges
            ? this.sphere?.update(this.settings.useDirectLighting, frame) : undefined;
        const slots = this.settings.separateEmitterMotion ? sampled : undefined;
        const window = radius > 0 && this.settings.separateEmitterMotion ? this.settings.emitterMotionWindow : undefined;
        if (frame.changes.global.length) {
            this.emitterWindow.clear();
            this.probeWindow.clear();
        }
        const split = splitEmitterMotion(frame.changes, radius > 0 ? slots : undefined, Math.min(radius, this.settings.geometryReceiverRadius ?? radius), window?.reach);
        this.indirectReceivers = this.emitterWindow.update(split.world, frame.frame, window, SHARC_MAX_CHANGE_BOXES);
        const probeWindow = probeMotionOptions(window, this.settings.emitterDirectionGate);
        const local = probeWindow ? splitEmitterMotion(frame.changes, slots, 0, probeWindow.reach, 6).world : [];
        this.probeReceivers = this.probeWindow.update(local, frame.frame, probeWindow, MAX_HISTORY_CHANGE_BOXES);
        const { stationary, moving, emitters } = receiverChanges(
            split.changes,
            this.worldCacheInUse === 'sharc' ? this.settings.receiverRadius : 0,
            this.settings.geometryReceiverRadius,
            this.settings.directionalMotion,
        );
        this.movingReceivers = moving;
        this.denoiserMoving = this.denoiserMotion(split.changes, moving);
        this.emitterBounds = emitters;
        this.changeEvents.update(frame.frame, stationary);
        return 0;
    }

    // Retain both endpoint boxes, including small occluders. Only the extra
    // GI-1 margin changes. SHaRC and the probe atlas see the usual bounds.
    protected denoiserMotion(changes: TechniqueFrame['changes'], moving: HistoryChanges['boxes']) {
        const scale = this.settings.denoiserMotionScale;
        if (scale === undefined || !moving.length) return moving;
        return receiverChanges(changes, this.settings.receiverRadius, this.settings.geometryReceiverRadius, false, scale).moving;
    }

    encodeScreen(encoder: GPUCommandEncoder, hostFrame: TechniqueScreenFrame): void {
        const context = this.context;
        const prepared = this.prepared;
        if (!context || !prepared) throw new Error('@pmndrs/gi: prepare the radiance cache before encodeScreen');
        // Rays miss a mesh that has no tree yet, so a frame traced while the platform still builds
        // the first trees sees the sky where the scene is (black indoors), and the probes' history,
        // the world cache's cells and the denoiser keep it for dozens of frames. Until the trees are
        // there nothing runs: no screen resources are made, and the shading module reads its
        // placeholders (no irradiance), as before the first frame. DDGI's warm-up and Split RC wait
        // the same way. Only the first trees after `prepare`: a mesh added later never stops the light.
        //
        // Changes heard while it waits concern a history that is still empty: they are dropped when
        // the wait ends, so the first traced frame does not start by forgetting what it has just begun.
        if (this.treesPending) {
            if (context.queries.rays.building) return;
            this.treesPending = false;
            this.changeEvents.clear();
            this.emitterWindow.clear();
            this.probeWindow.clear();
            this.probeReceivers = [];
            this.indirectReceivers = [];
            this.movingReceivers = [];
            this.denoiserMoving = [];
            this.emitterBounds = [];
        }
        // Sized by the host's depth and normals (neither reads velocity).
        const resources = this.resourcesFor(context, prepared, hostFrame.screen);
        const groups = this.inputGroupsFor(context.device, prepared, resources, hostFrame.screen);
        const layout = resources.layout;
        if (layout.maxProbeSpawnCount > prepared.spawnTileCapacity) {
            throw new GILimitError('maxTextureDimension2D', Math.max(hostFrame.screen.width, hostFrame.screen.height), context.device.limits.maxTextureDimension2D);
        }
        this.latestFrameIndex = hostFrame.frame >>> 0;
        this.resetHistoryForSettings();
        // The host's screen, or where the motion comes from depth the host's screen with camera
        // motion from depth as its velocity (depth-motion.ts): everything below reads `frame.screen`.
        const frame = this.encodeMotion(encoder, hostFrame);
        const screen = frame.screen;
        this.writeFrameUniforms(context.device, prepared, layout, frame);
        if (!this.settings.separateEmitterMotion && !this.sphere?.needsSceneChanges) this.sphere?.update(this.settings.useDirectLighting);
        // D46 and the world cache's per-frame view (P6.1: the SHaRC cache lets go of its history
        // there): the events armed this frame. E8 and E9 read every event with its epoch.
        const armedEvents = this.changeEvents.armedEvents(frame.frame);
        const armed = historyChangesFromEvents(armedEvents);
        const reject = this.worldCacheInUse === 'sharc' && !!this.settings.receiverRadius && this.settings.probeChangeReset && armedAtChangeEdge(armedEvents);
        const candidates = this.settings.emitterDirectionGate && this.settings.emitterMotionWindow
            ? compactReceivers([], this.probeReceivers, MAX_HISTORY_CHANGE_BOXES - armed.boxes.length - this.movingReceivers.length)
            : undefined;
        const changesData = historyChangesWords(armed, reject, this.movingReceivers, this.emitterBounds,
            !!this.settings.motionGuiding && !!this.settings.directionalMotion, candidates);
        context.device.queue.writeBuffer(prepared.historyChanges, 0, changesData);
        const changes: WorldCacheChanges = {
            events: this.changeEvents.events(frame.frame),
            everything: armed.everything,
            boxes: armed.boxes,
            movingReceivers: compactReceivers(this.movingReceivers, this.indirectReceivers, SHARC_MAX_CHANGE_BOXES - armed.boxes.length),
            indirectStart: this.settings.emitterMotionWindow ? this.movingReceivers.length : undefined,
            indirectMinWeight: this.settings.emitterMotionWindow?.minNewWeight,
        };
        const { kernels, history } = prepared;
        const timer = context.timer;
        const maxPerDimension = context.device.limits.maxComputeWorkgroupsPerDimension;

        // 1: a fresh frame (ClearCounters, gi1.cpp:2250-2251).
        const clearPass = beginTimedPass(encoder, timer, 'ClearCounters');
        kernels.clearCounters.bind(clearPass);
        clearPass.setBindGroup(1, prepared.clearCountersGroup);
        clearPass.dispatchWorkgroups(1);
        clearPass.end();

        // 2: last frame's probes moved to this frame, and the cache's tiles on the screen (RC4.1).
        history.encodeReprojection(encoder, {
            frameUniforms: prepared.frameUniforms,
            counters: prepared.counters,
            screen,
            probeAtlas: resources.probeAtlas,
            probeMask: resources.probeMask,
            probeSH: resources.probeSH,
            probeSpawn: prepared.probeSpawn,
            historyChanges: prepared.historyChanges,
            forgetCached: this.settings.probeChangeReset && this.settings.probeChangeResetAll && armedAtChangeEdge(armedEvents),
        });

        // 3: the spawn and its compaction (SpawnScreenProbes, gi1.cpp:2294-2310).
        const spawnPass = beginTimedPass(encoder, timer, 'SpawnScreenProbes');
        kernels.spawn.bind(spawnPass);
        spawnPass.setBindGroup(1, groups.spawn);
        spawnPass.dispatchWorkgroups(Math.ceil(layout.maxProbeSpawnCount / WORKGROUP_SIZE.spawn));
        prepared.compaction.encode(spawnPass, layout.maxProbeSpawnCount);
        prepared.compactArgs.encode(spawnPass);
        kernels.compact.bind(spawnPass);
        spawnPass.setBindGroup(1, resources.compactGroup);
        spawnPass.dispatchWorkgroupsIndirect(prepared.compactArgs.buffer, 0);
        spawnPass.end();
        // The probe count in front of the list, where the per-ray kernels read it.
        encoder.copyBufferToBuffer(prepared.compaction.count.buffer, prepared.compaction.count.offset, prepared.probeSpawn, 0, WORD_BYTES);

        // 3-4: the empty tiles take rays from tiles that have history (PatchScreenProbes), then a
        // direction per ray (SampleScreenProbes, gi1.cpp:2322-2330), then the rays: the trace half of
        // Capsaicin's PopulateScreenProbesCells section, whose cache half (the hits' cells) the world
        // cache times under the section's own name.
        const patchPass = beginTimedPass(encoder, timer, 'PatchScreenProbes');
        history.encodePatch(patchPass);
        patchPass.end();
        const samplePass = beginTimedPass(encoder, timer, 'SampleScreenProbes');
        kernels.sample.bind(samplePass);
        samplePass.setBindGroup(1, groups.sample);
        dispatchSplit(samplePass, layout.maxRayCount / WORKGROUP_SIZE.probe, maxPerDimension);
        samplePass.end();
        const tracePass = beginTimedPass(encoder, timer, POPULATE_TRACE_SECTION);
        kernels.populate.bind(tracePass);
        tracePass.setBindGroup(1, groups.populate);
        dispatchSplit(tracePass, layout.maxRayCount / WORKGROUP_SIZE.populate, maxPerDimension);
        tracePass.end();

        // 5: the world cache lights the rays' hits.
        this.encodeWorldCache(encoder, frame, resources, changes);

        // 6: the rays into the probe atlas, the mask and the off-screen cache.
        const blendPass = beginTimedPass(encoder, timer, 'BlendScreenProbes');
        kernels.blend.bind(blendPass);
        blendPass.setBindGroup(1, groups.blend);
        dispatchSplit(blendPass, layout.maxRayCount / WORKGROUP_SIZE.probe, maxPerDimension);
        blendPass.end();

        // 7: the mask's mips, the SH and the irradiance per pixel (RC2.2), then the GI denoiser (RC4.3),
        // before step 8 copies this frame's depth and normals over the previous ones it reads.
        const wroteLitImage = this.encodeIrradiance(encoder, frame, prepared, resources);
        // The GI-1 reset is a short blend. Restrict it to the same local
        // moving receivers as the probes, without overflowing to a global reset.
        const denoiserChanges = !armed.everything && this.denoiserMoving.length
            ? { everything: false, boxes: [...armed.boxes, ...this.denoiserMoving].slice(0, this.settings.compactDenoiserResets ? undefined : MAX_HISTORY_CHANGE_BOXES) }
            : armed;
        this.encodeDenoiser(encoder, frame, prepared, resources, denoiserChanges);
        if (this.sphere && this.irradiance?.irradiance) {
            const raw = this.irradiance.irradiance;
            this.sphere.encode(encoder, prepared.frameUniforms, screenTextureView(screen.depth), screenTextureView(screen.normal), raw, (this.settings.denoiser && this.denoiser?.output) || raw);
        }
        const camera = frame.camera;
        this.litImage = wroteLitImage
            ? { width: layout.width, height: layout.height, camera: { position: [camera.position[0], camera.position[1], camera.position[2]], view: Array.from(camera.view), projection: Array.from(camera.projection), jitter: camera.jitter ? [camera.jitter[0], camera.jitter[1]] : undefined } }
            : null;

        // 6 and 8: the cache's LRU order for the next frame, and this frame's depth and normals kept.
        history.encodeReorder(encoder, screen);
        this.previousCamera = { inverseViewProjection: cameraRelativeInverseViewProjection(frame.camera), eye: [frame.camera.position[0], frame.camera.position[1], frame.camera.position[2]] };
    }

    /**
     * Cut detection and camera motion from depth, recorded before anything reprojects. Returns
     * the frame the rest of `encodeScreen` reads: the host's, or, where the motion comes from
     * depth (`screenMotionSource`), the host's with that motion as `screen.velocity`, the one
     * binding the probe reprojection and the GI denoiser read it through (their shaders are the
     * same either way). With every setting at its default it does nothing and returns `frame`.
     */
    private encodeMotion(encoder: GPUCommandEncoder, frame: TechniqueScreenFrame): TechniqueScreenFrame {
        const screen = frame.screen;
        // A cut the detector read back since the last frame (cut-detection.ts): the screen history
        // starts over, as after the host's own resetHistory(), and the world cache keeps its cells.
        // Made in prepare when settings.cutDetection was on; turning it off later stops it.
        const cutDetection = this.settings.cutDetection ? this.cutDetection : null;
        if (cutDetection?.takeCut()) this.resetScreenHistory();
        // Made in prepare when a setting wanted it; a setting turned on later finds none and keeps the host's.
        const fromDepth = this.depthMotion !== null && screenMotionSource(this.settings, screen.velocity !== undefined) === 'depth';
        const depthMotion = cutDetection !== null || fromDepth ? this.depthMotion : null;
        if (!depthMotion) {
            this.depthMotionCurrent = false;
            return frame;
        }
        // Its previous frame is the last one it encoded: after frames it skipped (a host whose
        // velocity came and went) that is older than last frame, and its motion would be wrong.
        // Start the screen history over instead (ghosting is worse than latency); its motion is
        // zero this frame, as on a first frame.
        if (fromDepth && !this.depthMotionCurrent) this.resetScreenHistory();
        const motion = depthMotion.encode(encoder, screen, frame.camera);
        cutDetection?.encode(encoder, depthMotion, screen);
        depthMotion.endFrame();
        this.depthMotionCurrent = true;
        if (!fromDepth) return frame;
        this.framesMovedByDepth++;
        return { ...frame, screen: { ...screen, velocity: motion } };
    }

    /**
     * The settings are read every frame (RC4.5): a change of a rule in
     * SCREEN_HISTORY_SETTINGS starts the screen probes' history over, so cells
     * made under the old rule don't linger; `probeHistory` off drops the
     * history before every frame.
     */
    private resetHistoryForSettings(): void {
        const settings = this.settings;
        const rules = JSON.stringify(SCREEN_HISTORY_SETTINGS.map((name) => settings[name]));
        if (this.historyRules !== null && rules !== this.historyRules) this.resetScreenHistory();
        this.historyRules = rules;
        if (!settings.probeHistory) this.resetScreenHistory();
    }

    /**
     * The passes after the blend (screen-irradiance.ts), on this frame's
     * probes and screen; first the platform's SSGI (Capsaicin runs its SSGI
     * technique before GI-1, gi1_renderer.cpp:61), lit by the image the
     * previous frame's interpolation wrote (register D51). Returns whether the
     * interpolation wrote this frame's lit image (for SSGI or the temporal
     * feedback, D68, the next frame).
     */
    private encodeIrradiance(encoder: GPUCommandEncoder, frame: TechniqueScreenFrame, prepared: Prepared, resources: ScreenResources): boolean {
        const irradiance = this.irradiance;
        if (!irradiance) throw new Error('@pmndrs/gi: prepare the radiance cache before encodeScreen');
        const settings = this.settings;
        const screen = frame.screen;
        // Made in prepare when settings.ssgi was on at construction; turning it off later stops it.
        const screenSpaceGI = settings.ssgi ? this.screenSpaceGI : null;
        const occlusion =
            screenSpaceGI?.encode(encoder, {
                screen,
                camera: frame.camera,
                frame: frame.frame,
                lighting: irradiance.combinedFor(resources.layout),
                settings: { sliceCount: settings.ssgiSliceCount, stepCount: settings.ssgiStepCount, viewRadius: settings.ssgiViewRadius, falloffRange: settings.ssgiFalloffRange, historyFrames: settings.ssgiHistoryFrames },
                // Last frame's depth and normals (the probes' history copy, made at the end of the frame).
                history: prepared.history.screenTexturesFor(resources.layout),
                timestampWrites: this.context?.timer.computePass(timedPassName(SSGI_SECTION)),
            }) ?? null;
        // The lit image for next frame's SSGI (D51) or temporal feedback (D68), from the host's lit colour and albedo.
        const writeLitImage = (occlusion !== null || settings.useTemporalFeedback) && screen.lighting !== undefined && screen.albedo !== undefined;
        irradiance.encode(
            encoder,
            {
                layout: resources.layout,
                frameUniforms: prepared.frameUniforms,
                probeSpawn: prepared.probeSpawn,
                historyChanges: prepared.historyChanges,
                probeAtlas: resources.probeAtlas,
                probeMask: resources.probeMask,
                depth: screen.depth,
                normal: screen.normal,
                occlusion,
                lighting: writeLitImage ? (screen.lighting ?? null) : null,
                albedo: writeLitImage ? (screen.albedo ?? null) : null,
            },
            frame.camera,
            { hemisphereCosine: settings.hemisphereCosine, interpolationJitter: settings.interpolationJitter, probeFilter: settings.probeFilter, probeFilterHistory: settings.probeFilterHistory },
        );
        return writeLitImage;
    }

    /**
     * `ReprojectGI` and `FilterGI` × 2 on this frame's irradiance (gi-denoiser.ts). Off, the
     * denoiser forgets its history, so turning it on again starts clean.
     */
    private encodeDenoiser(encoder: GPUCommandEncoder, frame: TechniqueScreenFrame, prepared: Prepared, resources: ScreenResources, changes: HistoryChanges): void {
        const denoiser = this.denoiser;
        const irradiance = this.irradiance?.irradiance;
        if (!denoiser || !irradiance) return;
        if (!this.settings.denoiser) {
            denoiser.reset();
            return;
        }
        denoiser.encode(encoder, irradiance, frame.screen, prepared.history.screenTexturesFor(resources.layout), frame.camera, changes, {
            historyClamp: this.settings.denoiserHistoryClamp,
            historyClip: this.settings.denoiserHistoryClip,
            changeReset: this.settings.denoiserChangeReset,
            compact: this.settings.compactDenoiserResets,
            adaptiveHistory: this.settings.adaptiveHistory,
            historyInAlpha: this.settings.historyInAlpha,
        });
    }

    /** What the shading module binds: the latest frame's textures, or 1 × 1 placeholders before the first. */
    private shadingTextures(): { irradiance: GPUTexture; probeAtlas: GPUTexture; probeMask: GPUTexture; probeSH: GPUTexture } {
        const irradiance = this.irradiance;
        if (!irradiance) throw new Error('@pmndrs/gi: the radiance cache has no shading textures before prepare');
        const placeholders = irradiance.placeholders;
        return {
            // The denoised irradiance when the denoiser runs (Capsaicin's ResolveGI1 reads g_IrradianceBuffer).
            irradiance: this.sphereOutputs?.filtered ?? (this.settings.denoiser ? this.denoiser?.output : null) ?? irradiance.irradiance ?? placeholders.irradiance,
            probeAtlas: this.screenResources?.probeAtlas ?? placeholders.probeAtlas,
            probeMask: this.screenResources?.probeMask ?? placeholders.probeMask,
            probeSH: irradiance.probeSH ?? placeholders.probeSH,
        };
    }

    /**
     * Draws a debug view (wgsl/debug.ts; the world-cache cells view, EX.1,
     * world-cache-cells-view.ts) of the latest frame into
     * `target`: an `rgba8unorm` texture with `STORAGE_BINDING` usage, at least
     * the screen's size. Engine-free: the host shows the image as it likes.
     * `exposure` multiplies radiance before tone mapping (the atlas and SH views).
     */
    encodeDebugView(encoder: GPUCommandEncoder, view: RadianceCacheDebugViewId, target: GPUTexture, exposure = 1): void {
        const context = this.context;
        const prepared = this.prepared;
        const resources = this.screenResources;
        const inputs = this.inputGroups;
        const probeSH = this.irradiance?.probeSH;
        if (!context || !prepared || !resources || !inputs || !probeSH) throw new Error('@pmndrs/gi: the radiance cache has no probes to show before its first encodeScreen');
        const { width, height } = resources.layout;
        if (target.width < width || target.height < height) throw new RangeError(`@pmndrs/gi: the debug view needs a target of at least ${width} × ${height}`);
        if (view === RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells) {
            if (!this.cellsView) throw new Error(`@pmndrs/gi: the world cache ${this.cache?.id ?? '(none)'} has no cells view`);
            this.cellsView.encode(encoder, { frameUniforms: prepared.frameUniforms, depth: inputs.depth, normal: inputs.normal, width, height }, target);
            return;
        }
        const words = new ArrayBuffer(DEBUG_UNIFORM_BYTES);
        const uints = new Uint32Array(words);
        const offsets = DEBUG_UNIFORM_OFFSETS;
        uints.set([width, height], offsets.size / WORD_BYTES);
        uints[offsets.view / WORD_BYTES] = view;
        new Float32Array(words)[offsets.exposure / WORD_BYTES] = exposure;
        uints[offsets.normalUnorm / WORD_BYTES] = inputs.normalUnorm ? 1 : 0;
        context.device.queue.writeBuffer(prepared.debugUniforms, 0, words);
        const group = context.device.createBindGroup({
            label: `${TECHNIQUE_ID}/debug-view`,
            layout: prepared.kernels.debug.ownLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: prepared.debugUniforms } },
                { binding: 1, resource: resources.probeAtlas.createView() },
                // The whole mip chain: the SH view finds the nearest probe up it (FindClosestProbe).
                { binding: 2, resource: resources.probeMask.createView({ baseMipLevel: 0, mipLevelCount: resources.layout.probeMaskMipCount }) },
                { binding: 3, resource: target.createView({ baseMipLevel: 0, mipLevelCount: 1 }) },
                { binding: 4, resource: probeSH.createView() },
                { binding: 5, resource: screenTextureView(inputs.normal) },
            ],
        });
        const pass = encoder.beginComputePass({ label: `${TECHNIQUE_ID}/debug-view` });
        prepared.kernels.debug.bind(pass);
        pass.setBindGroup(1, group);
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
        pass.end();
    }

    /**
     * Whether the technique is still waiting for the platform's first mesh
     * trees since its last `prepare`, so its screens trace nothing and the
     * shading module reads no irradiance. For tools and tests.
     */
    get waitingForTrees(): boolean {
        return this.treesPending;
    }

    /** The latest screen's probe resources, for debug views and tests; null before the first `encodeScreen` that traced. */
    get probes(): RadianceCacheProbes | null {
        const prepared = this.prepared;
        const resources = this.screenResources;
        const irradiance = this.irradiance;
        if (!prepared || !resources || !irradiance?.probeSH || !irradiance.irradiance || !irradiance.filterScratch || !irradiance.filteredAtlas) return null;
        return {
            layout: resources.layout,
            frameIndex: this.latestFrameIndex,
            probeAtlas: resources.probeAtlas,
            probeMask: resources.probeMask,
            spawnFlags: prepared.spawnFlags,
            spawnSeeds: prepared.spawnSeeds,
            probeSpawn: prepared.probeSpawn,
            probeRays: resources.probeRays,
            rayScratch: resources.rayScratch,
            probeSH: irradiance.probeSH,
            irradiance: irradiance.irradiance,
            denoisedIrradiance: this.settings.denoiser ? (this.denoiser?.output ?? null) : null,
            filterScratch: irradiance.filterScratch,
            filteredAtlas: irradiance.filteredAtlas,
            occlusion: this.screenSpaceGI?.texturesFor(resources.layout.width, resources.layout.height) ?? null,
            combined: irradiance.combinedFor(resources.layout),
            counters: prepared.counters,
            history: resources.history,
            cachedTileListCount: resources.history.scanBuffers.cachedTileListCount,
            cachedTileLRUFlags: resources.history.scanBuffers.cachedTileLRUFlags,
        };
    }

    /** P6.4's neural tail once prepared (`neuralCache: 'tail'` with the hash grid), for tests and pages; null otherwise. */
    get neuralTail(): NeuralTail | null {
        return this.tail;
    }

    /**
     * Capsaicin's hash grid once prepared, for tests and debug views; null
     * before `prepare` or when another backend fills the slot (P6.1: see
     * {@link worldCacheBackend}).
     */
    get worldCache(): HashGridCache | null {
        return this.cache instanceof HashGridCache ? this.cache : null;
    }

    /**
     * The surface light lookup the radiance cache offers a technique stacked
     * on it with `GIPlatform.setSurfaceLightSource` (pmndrs/gi#151): the
     * hash grid's indirect light, prepared with `useMultibounce` (the
     * default). Null before `prepare`, without `useMultibounce` (no indirect
     * values) and with SHaRC (no indirect half): see `WorldCache.surfaceLight`.
     * The cells are updated in this technique's screen stage, so the host
     * runs `encodeScreen` even when another technique is the output.
     */
    get surfaceLight(): SurfaceLightLookup | null {
        return this.cache?.surfaceLight ?? null;
    }

    /** Whichever backend fills the world-cache slot (`settings.worldCache`) once prepared; null before `prepare`. */
    get worldCacheBackend(): WorldCache | null {
        return this.cache;
    }

    /**
     * The backend `prepare` made, by its setting's name: what `worldCache: 'auto'`
     * picked (P6.7), or the one named. Null before `prepare`.
     */
    get worldCacheInUse(): WorldCacheKind | null {
        if (!this.cache) return null;
        return this.cache instanceof SharcCache ? 'sharc' : 'gi1-hash-grid';
    }

    /**
     * The backend the settings mean now: `worldCache`, with `'auto'` picked by
     * whether a technique with a world-space field is stacked under this one
     * (`resolveWorldCache`, settings.ts).
     */
    private wantedWorldCache(context: TechniqueContext): WorldCacheKind {
        return resolveWorldCache(this.settings.worldCache, context.fallback?.shading?.provides.worldSpaceIrradiance === true);
    }

    get counters(): Readonly<Record<string, number>> {
        const layout = this.screenResources?.layout;
        // What the CPU knows without a readback: the spawned count stays on the GPU. The world
        // cache adds its capacity and memory, and with `countCellsInUse` its cells in use read
        // back a few frames late (EX.2: 'world cache cells in use', absent until the first count
        // lands).
        const screen: Record<string, number> = layout
            ? {
                  'SHaRC backend': Number(this.worldCacheInUse === 'sharc'),
                  'screen width': layout.width,
                  'screen height': layout.height,
                  'probe pitch': layout.probePitch,
                  'GI1 recent regions': this.denoiser?.resets.count ?? 0,
                  'GI1 global reset': Number(this.denoiser?.resets.global ?? false),
                  'moving receiver regions': this.movingReceivers.length + this.indirectReceivers.length,
                  'indirect receiver regions': this.indirectReceivers.length,
                  'probe receiver regions': this.probeReceivers.length,
                  ...this.sphere?.stats,
                  'spawn tiles': layout.maxProbeSpawnCount,
                  'probe rays at most': layout.maxRayCount,
              }
            : {};
        const tail: Record<string, number> = {};
        for (const [name, value] of Object.entries(this.tail?.stats ?? {})) tail[`neural tail ${name}`] = value;
        // Only with a depth-motion setting on, so the default counters are as they were.
        const motion: Record<string, number> =
            this.settings.motionFromDepth || this.settings.motionFromDepthAlways ? { 'frames moved by depth motion': this.framesMovedByDepth } : {};
        const cuts = this.cutDetection?.counts;
        const cut: Record<string, number> = cuts
            ? {
                  'cut detection frames': cuts.frames,
                  'cut verdicts read': cuts.verdicts,
                  'camera cuts': cuts.cuts,
                  'cut inconsistent share (latest)': cuts.lastInconsistentShare,
              }
            : {};
        return { ...screen, ...worldCacheCounters(this.cache), ...tail, ...cut, ...motion };
    }

    /** GPU bytes: the screen probes' buffers and the world cache's (about 1 GiB at Capsaicin's default capacity). */
    get memoryBytes(): number {
        const prepared = this.prepared;
        if (!prepared) return 0;
        const screenProbes = prepared.bytes + prepared.compaction.memoryBytes + prepared.compactArgs.memoryBytes + prepared.history.memoryBytes + (this.screenResources?.bytes ?? 0);
        const screenIrradiance = (this.irradiance?.memoryBytes ?? 0) + (this.denoiser?.memoryBytes ?? 0);
        return screenProbes + screenIrradiance + (this.sphere?.bytes ?? 0) + (this.cache?.memoryBytes ?? 0) + (this.tail?.memoryBytes ?? 0);
    }

    /**
     * Forgets everything kept between frames, at the next `encodeScreen`: the
     * world cache's cells and the screen probes' history.
     */
    resetHistory(): void {
        this.emitterWindow.clear();
        this.probeWindow.clear();
        this.probeReceivers = [];
        this.indirectReceivers = [];
        this.worldCacheResetPending = true;
        this.resetScreenHistory();
    }

    /**
     * Forgets the screen probes' history at the next `encodeScreen` (a cut):
     * no probe is reprojected and the off-screen cache is emptied, so the
     * frame runs as the first one does. The world cache keeps its cells.
     */
    resetScreenHistory(): void {
        this.prepared?.history.reset();
        this.sphere?.reset();
        this.denoiser?.reset();
        this.screenSpaceGI?.reset();
        // Frames after a reset are not compared with the ones before it, and their motion starts at zero.
        this.cutDetection?.reset();
        this.depthMotion?.reset();
        this.previousCamera = null;
        this.litImage = null;
    }

    dispose(): void {
        this.releaseScreen();
        this.releasePrepared();
        this.tail?.dispose();
        this.tail = null;
        this.cache?.dispose();
        this.cache = null;
        this.cellsView = null;
        this.disposed = true;
    }

    /**
     * Makes the world cache at the technique's settings (they carry the hash
     * grid's options under the same names) and prepares it: Capsaicin's
     * default capacity, about 1 GiB, or `GILimitError` naming the limit on a
     * device that can't hold it (register D14). With `worldCache: 'sharc'`,
     * the SHaRC cache at its settings (`settings.sharc`, P6.1) instead; with
     * `'auto'` (P6.7), whichever the stack under this technique means.
     */
    private async prepareWorldCache(context: TechniqueContext): Promise<WorldCache> {
        // The backend the settings name (P6.1); a change of backend disposes the other one.
        const wanted = this.wantedWorldCache(context);
        if (this.cache && this.worldCacheInUse !== wanted) {
            this.cache.dispose();
            this.cache = null;
        }
        const cache = this.cache ?? (wanted === 'sharc' ? new SharcCache(this.settings) : new HashGridCache(this.settings));
        await cache.prepare(context);
        this.worldCacheStaleWarned = false;
        // P6.4 (register E11): the neural tail runs inside the grid's frame, so it is made after the grid.
        this.tail?.dispose();
        this.tail = null;
        // It extends the GI-1.2 grid only: SHaRC's paths already end in their own cache (register E3).
        // The network's package is an optional sibling, loaded here only (mlp-loader.ts): missing, at
        // another commit than its pin, or too big for the device, the tail is off with one warning.
        // It answers GI-1.2's second hits and reads the cells' indirect values, so it needs the grid
        // prepared with multibounce (the indirect arrays exist only then, register D67).
        if (this.settings.neuralCache === 'tail' && cache instanceof HashGridCache && cache.preparedWithMultibounce === false) {
            context.warn("@pmndrs/gi: the radiance cache's neuralCache 'tail' extends GI-1.2's second bounce, and the radiance cache was prepared with useMultibounce off, so it is off until a prepare with useMultibounce on");
        } else if (this.settings.neuralCache === 'tail' && cache instanceof HashGridCache) {
            const tail = new NeuralTail(this.settings.neural);
            try {
                await tail.prepare(context, cache, await loadMlp());
                this.tail = tail;
            } catch (error) {
                tail.dispose();
                const reason = error instanceof Error ? error.message : String(error);
                context.warn(`@pmndrs/gi: the radiance cache's neuralCache 'tail' is unavailable, so it is off (GI-1.2's two bounces): ${reason}`);
            }
        } else if (this.settings.neuralCache === 'tail') {
            context.warn("@pmndrs/gi: the radiance cache's neuralCache 'tail' extends the GI-1.2 hash grid only; with worldCache 'sharc' it is off");
        }
        if (cache instanceof HashGridCache) cache.tail = this.tail;
        this.worldCacheResetPending = false;
        return cache;
    }

    /**
     * The world cache's work for this frame, after the probe rays are traced
     * and before they are blended: the slot's `encodeFrame` with the rays and
     * their radiance slots (docs/internal/design/radiance-cache.md, "The world-cache
     * interface"), and first, after `resetHistory`, its `reset`.
     */
    private encodeWorldCache(encoder: GPUCommandEncoder, frame: TechniqueScreenFrame, resources: ScreenResources, changes: WorldCacheChanges): void {
        const cache: WorldCache | null = this.cache;
        if (!cache) throw new Error('@pmndrs/gi: prepare the radiance cache before encodeScreen');
        // P6.7: the backend is made at prepare. A setting changed or, under 'auto', a technique stacked
        // or unstacked since then means another one; the one made keeps running, and that is said once.
        const context = this.context;
        if (context && !this.worldCacheStaleWarned) {
            const wanted = this.wantedWorldCache(context);
            const inUse = this.worldCacheInUse;
            if (inUse !== null && wanted !== inUse) {
                this.worldCacheStaleWarned = true;
                const why = this.settings.worldCache === 'auto' ? `'auto' now means '${wanted}' (a technique was stacked or unstacked under the radiance cache after prepare)` : `is now '${wanted}'`;
                context.warn(`@pmndrs/gi: the radiance cache's worldCache ${why}, and it was prepared with '${inUse}', which keeps running until the next prepare (GIPlatform.prepare())`);
            }
        }
        if (this.worldCacheResetPending) {
            cache.reset(encoder);
            this.tail?.reset();
            this.worldCacheResetPending = false;
        }
        const rays: WorldCacheProbeRays = {
            buffer: resources.probeRays,
            count: { buffer: resources.probeRays, offset: 0 },
            capacity: resources.layout.maxRayCount,
            radiance: resources.rayScratch.rayResults,
        };
        const temporalFeedback = this.temporalFeedbackFor(resources);
        const worldCacheFrame: WorldCacheFrame = {
            frame: frame.frame,
            camera: frame.camera,
            width: resources.layout.width,
            height: resources.layout.height,
            changes,
            ...(temporalFeedback ? { temporalFeedback } : {}),
            // EX.2: the cells-in-use readback only when asked for (off by default: SPEC's no readback).
            countCellsInUse: this.settings.countCellsInUse,
        };
        cache.encodeFrame(encoder, worldCacheFrame, rays);
    }

    /**
     * RC3.6 (register D68): last frame's screen for `useTemporalFeedback`, when the last frame wrote
     * its lit image at this size and the platform kept its depth and normals; otherwise none.
     */
    private temporalFeedbackFor(resources: ScreenResources): WorldCacheTemporalFeedback | null {
        const litImage = this.litImage;
        const prepared = this.prepared;
        const irradiance = this.irradiance;
        const { layout } = resources;
        if (!this.settings.useTemporalFeedback || !litImage || !prepared || !irradiance) return null;
        if (litImage.width !== layout.width || litImage.height !== layout.height) return null;
        const history = prepared.history.screenTexturesFor(layout);
        if (!history.valid) return null;
        return { camera: litImage.camera, lighting: irradiance.combinedFor(layout), depth: history.depth, normal: history.normal, width: layout.width, height: layout.height };
    }

    private resourcesFor(context: TechniqueContext, prepared: Prepared, screen: FrameScreen): ScreenResources {
        const current = this.screenResources;
        const layout = screenProbeLayout(screen.width, screen.height, this.settings.maxProbeRays);
        if (current && current.layout.width === screen.width && current.layout.height === screen.height && current.layout.probePitch === layout.probePitch) return current;
        const device = context.device;
        // The world cache's per-ray data first: a device that can't hold it throws here, before
        // anything for the new size is made (P6.1).
        this.cache?.prepareScreen?.(layout.maxRayCount);
        this.releaseScreen();
        // g_ScreenProbes_ProbeBuffer (gi1.cpp:131-144): read by RC2.2's projection, SampleScreenProbes' taps and
        // the debug view; copied by tests and, as last frame's, by the history.
        const probeAtlas = device.createTexture({
            label: `${TECHNIQUE_ID} probe atlas`,
            size: [layout.atlasSize[0], layout.atlasSize[1]],
            format: 'rgba16float',
            usage: TEXTURE_USAGE.storageBinding | TEXTURE_USAGE.textureBinding | TEXTURE_USAGE.copySrc,
        });
        // g_ScreenProbes_ProbeMaskBuffer (gi1.cpp:146-180): with its mip chain, which RC2.2's FilterProbeMask fills.
        const probeMask = device.createTexture({
            label: `${TECHNIQUE_ID} probe mask`,
            size: [layout.probeCount[0], layout.probeCount[1]],
            format: 'r32uint',
            mipLevelCount: layout.probeMaskMipCount,
            usage: TEXTURE_USAGE.storageBinding | TEXTURE_USAGE.textureBinding | TEXTURE_USAGE.copySrc,
        });
        const probeMaskLevel0 = probeMask.createView({ label: `${TECHNIQUE_ID} probe mask level 0`, baseMipLevel: 0, mipLevelCount: 1 });
        const probeRays = device.createBuffer({
            label: `${TECHNIQUE_ID} probe rays`,
            size: PROBE_RAYS_HEADER_BYTES + layout.maxRayCount * PROBE_RAY_BYTES,
            usage: BUFFER_USAGE.storage | BUFFER_USAGE.copySrc,
        });
        // The rays' radiance slots. Nothing goes on gi/direct's work list since RC3.2 (the world
        // cache lights the hits), so it has no room.
        const rayScratch = context.shade.direct.createScratch({ label: `${TECHNIQUE_ID} probe rays`, rays: layout.maxRayCount, workItems: 0 });
        const maskBytes = mipChainTexels(layout.probeCount[0], layout.probeCount[1], layout.probeMaskMipCount) * WORD_BYTES;
        // The history of this size (empty: the first frame runs without one), and the SH the
        // reprojection copies into.
        const history = prepared.history.resourcesFor(layout);
        const probeSH = this.irradiance?.probeSHFor(layout);
        if (!probeSH) throw new Error('@pmndrs/gi: prepare the radiance cache before encodeScreen');
        const resources: ScreenResources = {
            layout,
            probeAtlas,
            probeMask,
            probeMaskLevel0,
            probeRays,
            rayScratch,
            history,
            probeSH,
            compactGroup: device.createBindGroup({
                label: `${TECHNIQUE_ID}/CompactScreenProbes`,
                layout: prepared.kernels.compact.ownLayouts[0],
                entries: [
                    { binding: 0, resource: { buffer: prepared.compactArgs.buffer } },
                    { binding: 1, resource: { buffer: prepared.compaction.indices } },
                    { binding: 2, resource: { buffer: prepared.spawnSeeds } },
                    { binding: 3, resource: { buffer: prepared.probeSpawn } },
                    { binding: 4, resource: probeMaskLevel0 },
                    { binding: 5, resource: { buffer: prepared.counters } },
                    { binding: 6, resource: { buffer: history.overrideTiles } },
                    { binding: 7, resource: { buffer: prepared.frameUniforms } },
                ],
            }),
            bytes: layout.atlasSize[0] * layout.atlasSize[1] * 8 + maskBytes + probeRays.size + rayScratch.bytes,
        };
        this.screenResources = resources;
        return resources;
    }

    private inputGroupsFor(device: GPUDevice, prepared: Prepared, resources: ScreenResources, screen: FrameScreen): ScreenInputGroups {
        const current = this.inputGroups;
        const normalUnorm = screen.normalEncoding === 'unorm';
        if (current && current.resources === resources && current.depth === screen.depth && current.normal === screen.normal && current.normalUnorm === normalUnorm) return current;
        checkScreenTexture(screen.depth, 'depth');
        checkScreenTexture(screen.normal, 'normal');
        const depth = screenTextureView(screen.depth);
        const normal = screenTextureView(screen.normal);
        const uniforms = { buffer: prepared.frameUniforms };
        const { kernels } = prepared;
        const { history } = resources;
        const { scanBuffers } = history;
        const counters = { buffer: prepared.counters };
        const group = (label: string, kernel: ComputeKernel, entries: GPUBindingResource[]): GPUBindGroup =>
            device.createBindGroup({ label: `${TECHNIQUE_ID}/${label}`, layout: kernel.ownLayouts[0], entries: entries.map((resource, binding) => ({ binding, resource })) });
        const sparseGroup = (label: string, kernel: ComputeKernel, entries: readonly (readonly [number, GPUBindingResource])[]): GPUBindGroup =>
            device.createBindGroup({ label: `${TECHNIQUE_ID}/${label}`, layout: kernel.ownLayouts[0], entries: entries.map(([binding, resource]) => ({ binding, resource })) });
        const groups: ScreenInputGroups = {
            depth: screen.depth,
            normal: screen.normal,
            normalUnorm,
            resources,
            spawn: group('SpawnScreenProbes', kernels.spawn, [uniforms, depth, normal, { buffer: prepared.spawnSeeds }, { buffer: prepared.spawnFlags }]),
            // The history words (register D6) at 10; 11, 16-18, 20 and 21 are gone with them.
            sample: sparseGroup('SampleScreenProbes', kernels.sample, [
                [0, uniforms],
                [1, normal],
                [2, { buffer: prepared.probeSpawn }],
                [3, { buffer: resources.probeRays }],
                [4, depth],
                [5, resources.probeAtlas.createView()],
                [6, resources.probeMaskLevel0],
                [7, history.previousProbeAtlas.createView()],
                [8, { buffer: scanBuffers.cachedTileListCount }],
                [9, { buffer: scanBuffers.cachedTileListIndex }],
                [10, { buffer: history.words }],
                [12, { buffer: history.cachedTileIndex }],
                [13, history.cachedTileAtlas.createView()],
                [14, { buffer: scanBuffers.cachedTileLRUFlags }],
                [15, counters],
                [17, { buffer: prepared.historyChanges }],
                [19, { buffer: history.previousCellCounts }],
            ]),
            populate: group('PopulateScreenProbes', kernels.populate, [
                uniforms,
                depth,
                normal,
                { buffer: prepared.probeSpawn },
                { buffer: resources.probeRays },
                { buffer: resources.rayScratch.buffer },
                ...(this.sphere ? [{ buffer: this.sphere.uniform }] : []),
            ]),
            // The history words (register D6) at 9; 10, 12, 14, 18, 20 and 21 are gone with them.
            blend: sparseGroup('BlendScreenProbes', kernels.blend, [
                [0, uniforms],
                [1, normal],
                [2, { buffer: prepared.probeSpawn }],
                [3, { buffer: resources.probeRays }],
                [4, resources.rayScratch.rayResults],
                [5, resources.probeAtlas.createView()],
                [6, resources.probeMaskLevel0],
                [7, depth],
                [8, history.previousProbeAtlas.createView()],
                [9, { buffer: history.words }],
                [11, counters],
                [13, { buffer: scanBuffers.cachedTileLRUFlags }],
                [15, { buffer: history.cachedTileIndex }],
                [16, history.cachedTileAtlas.createView()],
                [17, { buffer: prepared.historyChanges }],
                [19, { buffer: history.previousCellCounts }],
            ]),
        };
        this.inputGroups = groups;
        return groups;
    }

    private writeFrameUniforms(device: GPUDevice, prepared: Prepared, layout: ScreenProbeLayout, frame: TechniqueScreenFrame): void {
        const words = this.frameWords;
        const floats = new Float32Array(words);
        const uints = new Uint32Array(words);
        // RcFrame's fields by name (FRAME_UNIFORM_OFFSETS are bytes; the arrays index words).
        const word = (field: keyof typeof FRAME_UNIFORM_OFFSETS): number => FRAME_UNIFORM_OFFSETS[field] / WORD_BYTES;
        // With the camera's jitter when the host drew its depth with one (FrameCamera.jitter, camera.ts).
        floats.set(cameraRelativeInverseViewProjection(frame.camera), word('inverseViewProjection'));
        floats.set(frame.camera.position, word('eye'));
        uints[word('frameIndex')] = this.latestFrameIndex;
        uints.set([layout.width, layout.height], word('bufferDimensions'));
        uints.set([layout.probeCount[0], layout.probeCount[1]], word('probeCount'));
        uints[word('probePitch')] = layout.probePitch;
        uints[word('maxProbeSpawnCount')] = layout.maxProbeSpawnCount;
        uints[word('normalUnorm')] = frame.screen.normalEncoding === 'unorm' ? 1 : 0;
        uints[word('reversedDepth')] = frame.screen.reversedDepth === true ? 1 : 0;
        uints[word('useDirectLighting')] = this.settings.useDirectLighting ? 1 : 0;
        // The camera the history was made with; with none (the first frame), this one.
        const previous = this.previousCamera;
        floats.set(previous?.inverseViewProjection ?? cameraRelativeInverseViewProjection(frame.camera), word('previousInverseViewProjection'));
        floats.set(cameraRelativeViewProjection(frame.camera), word('viewProjection'));
        floats.set(previous?.eye ?? frame.camera.position, word('previousEye'));
        floats[word('cellSize')] = screenProbeCellSize(frame.camera, layout.width, layout.height) * (layout.probePitch / PROBE_SIZE);
        // The temporal rules, each with Capsaicin's way as a value (settings.ts, RC4.5).
        const rules = temporalRuleUniforms(this.settings);
        uints[word('historySampleCap')] = rules.historySampleCap;
        floats[word('rayGuidingUniformShare')] = rules.rayGuidingUniformShare;
        uints[word('capsaicinHysteresis')] = rules.capsaicinHysteresis;
        uints[word('capsaicinEmptyCells')] = rules.capsaicinEmptyCells;
        floats[word('fillHitDistance')] = rules.fillHitDistance;
        uints[word('probeChangeReset')] = rules.probeChangeReset;
        uints[word('rayGuidingCorrection')] = rules.rayGuidingCorrection;
        // Only where a change starts or stops (armedAtChangeEdge); its re-arms keep D46's reset.
        uints[word('probeChangeResetAll')] = rules.probeChangeResetAll !== 0 && armedAtChangeEdge(this.changeEvents.armedEvents(frame.frame)) ? 1 : 0;
        // Where each array is in the history words (register D6).
        const history = historyWordsLayout({ probeTileCount: layout.probeCount[0] * layout.probeCount[1], atlasTexels: layout.atlasSize[0] * layout.atlasSize[1], maxRayCount: layout.maxRayCount, maxProbeSpawnCount: layout.maxProbeSpawnCount });
        uints[word('historyCachedTileLRU')] = history.cachedTileLRU;
        uints[word('historyCachedTileMRU')] = history.cachedTileMRU;
        uints[word('historyCellCounts')] = history.cellCounts;
        uints[word('historyCachedCellCounts')] = history.cachedCellCounts;
        uints[word('historyExpectedRays')] = history.expectedRays;
        uints[word('historyProbeSpawnProbes')] = history.probeSpawnProbes;
        uints[word('historyEvictedRadiance')] = history.evictedRadiance;
        device.queue.writeBuffer(prepared.frameUniforms, 0, words);
    }

    private releaseScreen(): void {
        const resources = this.screenResources;
        if (!resources) return;
        resources.probeAtlas.destroy();
        resources.probeMask.destroy();
        resources.probeRays.destroy();
        resources.rayScratch.destroy();
        this.screenResources = null;
        this.inputGroups = null;
    }

    private releasePrepared(): void {
        this.emitterWindow.clear();
        this.probeWindow.clear();
        this.probeReceivers = [];
        this.indirectReceivers = [];
        const prepared = this.prepared;
        if (!prepared) return;
        for (const buffer of [prepared.frameUniforms, prepared.counters, prepared.spawnFlags, prepared.spawnSeeds, prepared.probeSpawn, prepared.debugUniforms, prepared.historyChanges]) buffer.destroy();
        prepared.compaction.dispose();
        prepared.compactArgs.dispose();
        prepared.history.dispose();
        this.sphere?.dispose();
        this.sphere = null;
        this.irradiance?.dispose();
        this.irradiance = null;
        this.denoiser?.dispose();
        this.denoiser = null;
        this.screenSpaceGI?.dispose();
        this.screenSpaceGI = null;
        this.cutDetection?.dispose();
        this.cutDetection = null;
        this.depthMotion?.dispose();
        this.depthMotion = null;
        this.prepared = null;
    }
}

/** The temporal rules as `RcFrame` holds them (wgsl/screen-probes.ts), from the settings (RC4.5). */
export function temporalRuleUniforms(settings: Readonly<RadianceCacheSettings>): {
    historySampleCap: number;
    rayGuidingUniformShare: number;
    capsaicinHysteresis: number;
    capsaicinEmptyCells: number;
    fillHitDistance: number;
    probeChangeReset: number;
    rayGuidingCorrection: number;
    probeChangeResetAll: number;
} {
    return {
        historySampleCap: Math.max(1, Math.round(settings.historySampleCap)),
        rayGuidingUniformShare: Math.min(Math.max(settings.rayGuidingUniformShare, 0), 1),
        capsaicinHysteresis: settings.probeBlend === 'capsaicin-hysteresis' ? 1 : 0,
        capsaicinEmptyCells: settings.emptyCellFill === 'capsaicin' ? 1 : 0,
        fillHitDistance: settings.backupFillsAsHistory ? LARGEST_HALF : FILL_HIT_DISTANCE,
        probeChangeReset: settings.probeChangeReset ? 1 : 0,
        rayGuidingCorrection: settings.rayGuidingCorrection ? 1 : 0,
        probeChangeResetAll: settings.probeChangeReset && settings.probeChangeResetAll ? 1 : 0,
    };
}

/**
 * `workgroups` workgroups of a 1D kernel as `[x, y]`, so neither passes the
 * device's limit; the kernels count workgroups in rows (`rcWorkgroupIndex`),
 * and those past the last probe return early.
 */
function dispatchSplit(pass: GPUComputePassEncoder, workgroups: number, maxPerDimension: number): void {
    const x = Math.max(1, Math.min(workgroups, maxPerDimension));
    pass.dispatchWorkgroups(x, Math.ceil(workgroups / x));
}

function mipChainTexels(width: number, height: number, levels: number): number {
    let texels = 0;
    for (let level = 0; level < levels; level++) texels += Math.max(1, width >> level) * Math.max(1, height >> level);
    return texels;
}

function checkScreenTexture(texture: GPUTexture, name: string): void {
    if ((texture.usage & TEXTURE_USAGE.textureBinding) === 0) {
        throw new Error(`@pmndrs/gi: the radiance cache reads FrameScreen.${name} in compute, so it needs TEXTURE_BINDING usage`);
    }
}

/** A depth texture is read through its depth aspect (as `unfilterable-float`); anything else whole. */
function screenTextureView(texture: GPUTexture): GPUTextureView {
    const isDepth = texture.format.startsWith('depth');
    return texture.createView({ aspect: isDepth ? 'depth-only' : 'all', baseMipLevel: 0, mipLevelCount: 1 });
}

/** The world cache's figures for the technique's counters, each prefixed so they read apart from the screen probes'. */
function worldCacheCounters(cache: WorldCache | null): Record<string, number> {
    const counters: Record<string, number> = {};
    if (!cache) return counters;
    for (const [name, value] of Object.entries(cache.stats)) counters[`world cache ${name}`] = value;
    return counters;
}

/** Use the local movement bounds for continuous motion. Accumulating the
 * whole trajectory into a hard reset every eight frames causes pulsing.
 * Material edits include switching off an emitter, when emits is false. */
export function receiverChanges(changes: TechniqueFrame['changes'], radius = 0, geometryRadius = radius, directional = false, motionScale?: number) {
    if (motionScale !== undefined && (!Number.isFinite(motionScale) || motionScale < 0)) throw new RangeError('@pmndrs/gi: denoiserMotionScale must be finite and nonnegative');
    if (!Number.isFinite(geometryRadius) || geometryRadius < 0) throw new RangeError('@pmndrs/gi: geometryReceiverRadius must be finite and nonnegative');
    if (!Number.isFinite(radius) || radius < 0) throw new RangeError('@pmndrs/gi: receiverRadius must be finite and nonnegative');
    const moving: HistoryChanges['boxes'][number][] = [];
    const emitters: typeof moving = [];
    if (!radius || !changes.regions.length) return { stationary: changes, moving, emitters };
    const regions: TechniqueFrame['changes']['regions'][number][] = [];
    for (const region of changes.regions) {
        if (!region.emits && region.reason !== 'material') {
            regions.push(region);
            continue;
        }
        const { min, max } = region.bounds;
        const animated = region.reason === 'geometry' && region.moved !== undefined;
        const margin = region.reason === 'geometry' ? Math.min(radius, geometryRadius) : radius;
        const travel = motionScale === undefined || region.moved === undefined ? Infinity : Math.max(0, region.moved) * motionScale;
        const r = animated ? Math.min(margin, travel, Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]) * 3) : margin;
        const bounds = { min: [min[0] - r, min[1] - r, min[2] - r], max: [max[0] + r, max[1] + r, max[2] + r] } as const;
        if (animated) {
            // Bound the work even at the lab's 30-ball limit. Overflow
            // only broadens a soft update, never a hard history reset.
            if (moving.length < MAX_HISTORY_CHANGE_BOXES) {
                moving.push(bounds);
                if (directional) emitters.push(region.bounds);
            } else {
                // An expanded union has no single emitter footprint.
                if (directional) emitters.length = MAX_HISTORY_CHANGE_BOXES - 1;
                const old = moving[MAX_HISTORY_CHANGE_BOXES - 1];
                const lo = (i: number) => Math.min(old.min[i], bounds.min[i]);
                const hi = (i: number) => Math.max(old.max[i], bounds.max[i]);
                moving[MAX_HISTORY_CHANGE_BOXES - 1] = { min: [lo(0), lo(1), lo(2)], max: [hi(0), hi(1), hi(2)] };
            }
        } else regions.push({ ...region, bounds });
    }
    return { stationary: { ...changes, regions }, moving, emitters };
}
