/**
 * The radiance cache's settings: Capsaicin v1.3's defaults for GI-1
 * (`GI1::RenderOptions`, `src/core/src/render_techniques/gi1/gi1.h:48-89`),
 * named after its options, plus the screen probes' compile-time constants
 * (`GI1::ScreenProbes`, gi1.h:191-198), which Capsaicin can't change at run
 * time either.
 *
 * Phase 2 (RC2.1) reads `useDirectLighting` only; the rest are listed now so
 * the defaults are in one place, with the phase that reads each. Glossy
 * reflections' options are left out until the platform has roughness and
 * metalness (register D8); `gi1_disable_specular_materials` and
 * `gi1_disable_albedo_textures` are left out because the platform has neither
 * specular materials (D8, D16) nor textures at hits (D2); the debug and DXR 1.0
 * options are left out for good (docs/internal/design/radiance-cache.md, "The baseline is Capsaicin's default
 * configuration").
 */

import { DEFAULT_SCREEN_SPACE_GI_SETTINGS } from '@pmndrs/gi-core/platform/contract/compute';
import type { HashGridCacheSize, SecondBounceSource } from './world-cache/capacity.ts';
import type { EmitterLightingOptions } from './emitter-table.ts';
import type { SphereLightingOptions } from './sphere-light.ts';
import type { SharcSettings } from './world-cache/sharc/sharc-settings.ts';

/**
 * Which backend fills the world-cache slot (docs/internal/design/radiance-cache.md,
 * "World cache as a slot"): Capsaicin's GI-1.2 hash grid, or
 * the SHaRC-style hash cache ported from pmndrs/pathtracer (phase 6
 * experiment P6.1, register E1-E7).
 */
export type WorldCacheKind = 'gi1-hash-grid' | 'sharc';

/**
 * What `RadianceCacheSettings.worldCache` takes: a backend by name, or
 * `'auto'` (TASKS P6.7, pmndrs/gi#103), which picks by what the host stacked
 * under the radiance cache ({@link resolveWorldCache}).
 */
export type WorldCacheSetting = WorldCacheKind | 'auto';

/**
 * The backend a `worldCache` setting means. `'auto'` is the GI-1.2 hash grid
 * when a technique with a world-space field (DDGI) is stacked under the
 * radiance cache, which then gives the grid its later bounces
 * (`secondBounce: 'auto'`, E10), and SHaRC when nothing is: P6.5 measured the
 * grid alone 25-62% dark in closed rooms, and SHaRC alone 2-5 points behind
 * the grid over DDGI at under a third of the memory
 * (docs/internal/design/radiance-cache-variants.md). SHaRC doesn't read a stacked
 * field, so over DDGI it would pay for the volume and not use it.
 */
export function resolveWorldCache(setting: WorldCacheSetting, worldSpaceFallbackStacked: boolean): WorldCacheKind {
    if (setting === 'auto') return worldSpaceFallbackStacked ? 'gi1-hash-grid' : 'sharc';
    if (setting !== 'gi1-hash-grid' && setting !== 'sharc') throw new RangeError(`@pmndrs/gi: worldCache is 'gi1-hash-grid', 'sharc' or 'auto', got ${String(setting)}`);
    return setting;
}
import type { NeuralCacheMode, NeuralTailSettings } from './neural-cache/neural-tail-settings.ts';

/** One probe is `PROBE_SIZE` × `PROBE_SIZE` cells and by default covers a tile of that many pixels (`probe_size_`, gi1.h:191). */
export const PROBE_SIZE = 8;

/** Rays per probe: one per cell. */
export const PROBE_CELLS = PROBE_SIZE * PROBE_SIZE;

/**
 * Capsaicin's spawn rates (`ScreenProbes::SamplingMode`, gi1.h:177-185). Its
 * default and only compiled mode is `QuarterSpp` (`sampling_mode_`,
 * gi1.h:192): one probe per 16 × 16 pixel tile per frame, a quarter of a ray
 * per pixel.
 */
export const SAMPLING_MODE = 'QuarterSpp';

/** Pixels across one spawn tile: `probe_size_ << 1` in `QuarterSpp` (`probe_spawn_tile_size_`, gi1.h:195-198). */
export const PROBE_SPAWN_TILE_SIZE = PROBE_SIZE << 1;

/** GI-1's options, as Capsaicin names them without the `gi1_` prefix. */
export interface RadianceCacheSettings {
    /** Maximum initial rays per frame, in whole 64-ray probes. Zero preserves QuarterSpp. Excludes secondary and shadow rays. */
    maxProbeRays?: number;
    /** Integrate the linear cosine with the first SH band on aligned surfaces. */
    hemisphereCosine?: boolean;
    /** Expand changed material and emitter bounds by this many world units to include nearby receivers. */
    receiverRadius?: number;
    /** Optional cap on the receiver margin for emissive geometry edits and motion only. */
    geometryReceiverRadius?: number;
    /** Experimental SHaRC motion response. Screen probes test the emitter cone and
     * previous hit distance instead of the geometry margin. Nearby affected cells
     * skip neighbor filtering. The world cache and denoiser still use the margin. */
    directionalMotion?: boolean;
    /** Allocate a share of guided probe rays to moving emitter directions. Requires directionalMotion. */
    motionGuiding?: boolean;
    /** Experimental single-source direct lighting, fixed at prepare time. Requires SHaRC. */
    sphereLighting?: SphereLightingOptions;
    /** Experimental budgeted sphere and triangle lighting for SHaRC. Reprepare when changing options. */
    emitterLighting?: EmitterLightingOptions;
    /** Keep explicit emitters' motion in the world cache only. */
    separateEmitterMotion?: boolean;
    /**
     * Experimental SHaRC response to explicit emitter motion. Requires separateEmitterMotion
     * and a positive receiverRadius. Expand both endpoints by reach (world units) and
     * soften visited cells for frames including the move. The minimum new estimate
     * weight defaults to 0.25 (range 0.25 to 1). Older footprints are best effort
     * under region pressure. Omit for the original one-frame geometry margin.
     */
    emitterMotionWindow?: { reach: number; frames: number; minNewWeight?: number };
    /**
     * Experimental screen-probe response within emitterMotionWindow. Set before prepare.
     * Within six times the displacement (bounded by reach), use the current RGB in
     * agreeing directions when sampled luminance changes by more than ratio
     * (default 4) and at least minVotes angular bins agree (default 8).
     * Require two thirds of lit bins to agree by a factor of
     * three by default, with at most one quarter as many opposing votes. Unreached
     * directions retain history. Omit to leave screen history independent of this window.
     */
    emitterDirectionGate?: {
        /** Frames of probe eligibility including motion. Defaults to the SHaRC
         * window duration. An explicit positive integer can be shorter or longer. */
        frames?: number;
        ratio?: number;
        minVotes?: number;
        /** Minimum per-bin ratio, separate from the whole-probe ratio. Defaults to three. */
        voteRatio?: number;
        /** Experimental. Within the window sample each direction once and
         * use at least this fraction of fresh RGB for sampled cells. A positive
         * value (up to 1) replaces the vote settings. Omit or use 0 for votes. */
        uniformWeight?: number;
        /** Discount 80% of the shared signal and require half the lit bins to agree
         * instead of two thirds. Ease in faster updates only for large angular changes. */
        selective?: boolean;
    };
    /** Opt-in GI-1 sustained change response, from zero (off) to one. Requires a supporting denoiser. */
    adaptiveHistory?: number;
    /** Diagnostic only. Output GI-1 sample count in filtered irradiance alpha. */
    historyInAlpha?: boolean;
    /** Bound the GI-1 reset region count across its entire eight-frame history. */
    compactDenoiserResets?: boolean;
    /** Experimental. Limit each moving emitter's GI-1 reset margin to this
     * multiple of its displacement. Omit to use the full geometry radius. */
    denoiserMotionScale?: number;
    /**
     * `gi1_use_direct_lighting` (gi1.h:53, default true). Probe rays that miss
     * read the sky, and rays that hit an emissive front face take its emission
     * and stop there (`PopulateScreenProbesHandleMiss`, gi1.comp:1078-1084;
     * `GenerateReservoirs`, gi1.comp:2439-2452). Read since phase 2.
     */
    useDirectLighting: boolean;
    /**
     * `gi1_use_temporal_feedback` (gi1.h:54, default false, as Capsaicin; RC3.6,
     * register D68): a probe ray whose hit was on last frame's screen (on the
     * same plane, facing the same way) reads last frame's lit image there, the
     * host's lit colour plus albedo / π × E, every bounce the image holds,
     * instead of its world-cache cell; the cell keeps its own light sample.
     * Capsaicin also adds that image into the cell, where it is counted again
     * with the cell's indirect value: fixed here (D68). On, the technique asks
     * the host for `FrameScreen.lighting` and `.albedo` (fixed at construction,
     * as for `ssgi`); turned on later without them it has no lit image and does
     * nothing. GI-1.2 hash grid only. Read every frame.
     */
    useTemporalFeedback: boolean;
    /**
     * `gi1_use_multibounce` (gi1.h:55, default true): GI-1.2's second-bounce
     * cells. Phase 3. Like Capsaicin's `USE_MULTI_BOUNCE` define it sizes the
     * world cache at `prepare` (register D67): prepared with it off, the 535 MB
     * of indirect values and scratch aren't made. Turning it on takes effect
     * at the next `prepare` (call `GIPlatform.prepare()` again; until then the
     * cache runs one bounce and warns once); turning it off stops the second
     * bounce at once and frees the memory at the next `prepare`.
     */
    useMultibounce: boolean;
    /**
     * `LightBuilder`'s `environment_light_enable` (light_builder.h:63, default
     * true; light_builder.cpp:131-134): the sky is one of the lights a world-cache
     * hit draws its one light sample from (first and second bounce), with a
     * shadow ray, through the platform's light choice (`GI_DIRECT_SKY_LIGHT_BIT`).
     * Off, a cache hit gets no sky light (register D33's old behaviour; the
     * sky then reaches the probes only through rays that miss). RC3.4.
     */
    environmentLightEnable: boolean;
    /** `gi1_use_resampling` (gi1.h:51, default false): world-space ReSTIR of the light samples. Off in the baseline. */
    useResampling: boolean;
    /** `gi1_disable_alpha_testing` (gi1.h:52, default false). The platform's tracer honours cutouts (register D1). */
    disableAlphaTesting: boolean;
    /** `gi1_hash_grid_cache_cell_size` (gi1.h:58, default 32): a world-cache cell's size in projected pixels. Phase 3. */
    hashGridCacheCellSize: number;
    /** `gi1_hash_grid_cache_min_cell_size` (gi1.h:59, default 0.1): the smallest cell, in scene units. Phase 3. */
    hashGridCacheMinCellSize: number;
    /** `gi1_hash_grid_cache_tile_cell_ratio` (gi1.h:60, default 8): cells across a tile (8 × 8). Phase 3. */
    hashGridCacheTileCellRatio: number;
    /** `gi1_hash_grid_cache_num_buckets` (gi1.h:61, default 14): log2 of the bucket count (16,384). Phase 3. */
    hashGridCacheNumBuckets: number;
    /** `gi1_hash_grid_cache_num_tiles_per_bucket` (gi1.h:62, default 4): log2 of the tiles per bucket (16). Phase 3. */
    hashGridCacheNumTilesPerBucket: number;
    /**
     * P6.8 (pmndrs/gi#104): the GI-1.2 hash grid's capacity. `'capsaicin'` (the default): what the two
     * settings above give, Capsaicin's 262,144 tile slots, about 1 GiB. `'compact'`: 131,072 slots in
     * deeper buckets (`COMPACT_HASH_GRID_CACHE_SIZE`, 2^11 × 2^6), about 0.5 GiB, whatever the two
     * settings say; measured to hold a 1280 × 720 view, not a 1920 × 1080 one (docs/DECISIONS.md).
     * Read at `prepare`.
     */
    hashGridCacheSize: HashGridCacheSize;
    /** `gi1_hash_grid_cache_max_sample_count` (gi1.h:63, default 16): a cell's temporal sample cap. Phase 3. */
    hashGridCacheMaxSampleCount: number;
    /** `gi1_hash_grid_cache_discard_multibounce_ray_probability` (gi1.h:64, default 0.7). Phase 3. */
    hashGridCacheDiscardMultibounceRayProbability: number;
    /** `gi1_hash_grid_cache_max_multibounce_sample_count` (gi1.h:65, default 16). Phase 3. */
    hashGridCacheMaxMultibounceSampleCount: number;
    /** `gi1_reservoir_cache_cell_size` (gi1.h:71, default 16): world-space ReSTIR's cell, with `useResampling`. */
    reservoirCacheCellSize: number;
    /**
     * `InterpolateScreenProbes` jitters each pixel's lookup position by up to a
     * spawn tile (gi1.comp:1540-1551; default true, as Capsaicin). The jitter is
     * meant for the GI denoiser (RC4.3) to average away; without the denoiser it
     * is part of the frame-to-frame change. Off only to measure that (RC4.1 review).
     * Read every frame.
     */
    interpolationJitter: boolean;
    /**
     * The image-space GI denoiser (`ReprojectGI`, `FilterGI` × 2; RC4.3, gi-denoiser.ts) runs
     * on the interpolated irradiance and the composite reads its output. On by default: Capsaicin
     * always runs it (gi1.cpp:2881-2926). Off shows the raw interpolation. Read every frame.
     */
    denoiser: boolean;
    /**
     * The denoiser's history clamp (register D66): `'neighbourhood'` clips the long history to
     * a short one (about 4 frames) ± a few standard deviations, spatial or temporal, so a
     * lighting change is followed within a few frames; `'none'` is Capsaicin's unclipped
     * history (45-160 frames to follow a step change). Default `'neighbourhood'`. Read every frame.
     */
    denoiserHistoryClamp: 'neighbourhood' | 'none';
    /**
     * The clamp's box half width, in standard errors of the short history's mean
     * (`Gi1Denoiser.historyClip`). Smaller follows changes sooner and flickers more. Default 2
     * (lead decision 2026-11-19). Read every frame.
     */
    denoiserHistoryClip: number;
    /**
     * The denoiser's soft reset where the frame's scene changes are (`SceneChanges`, the boxes
     * D46 uses, or everywhere for a global change; register D66): a short history there for
     * 8 frames. Default true. Read every frame.
     */
    denoiserChangeReset: boolean;
    /**
     * Camera-cut detection (`@pmndrs/motion-vectors`, cut-detection.ts; sibling migration step F,
     * pmndrs/gi#100): each frame's depth is compared with the last one's, and a frame whose
     * surfaces mostly match nothing there (a new shot, a teleport) starts the screen history
     * over (the screen probes, the denoiser, SSGI), one or two frames later. The world cache
     * keeps its cells. Default false: without it only the host's `resetHistory()` does that.
     * Reads any depth `FrameScreen` allows: a depth format (three's) or `r32float` / `r16float`.
     * It reads a few words back from the GPU every frame, which SPEC's "no CPU readback, frame
     * after frame" allows an opt-in setting but not a default (DECISIONS 2026-11-30).
     * Read at `prepare` (it compiles two pipelines).
     */
    cutDetection: boolean;
    /**
     * EX.2 (pmndrs/gi#107): reads the world cache's cells in use back from the GPU, a few
     * frames late and never waited on, into `counters` ('world cache cells in use') and
     * `worldCacheBackend.cellsInUse`. On, each frame copies one count word into a small pool
     * of mappable buffers and maps the last frame's copy: one 4-byte readback a frame, which
     * SPEC's "no CPU readback, frame after frame" allows an opt-in setting but not a default
     * (DECISIONS 2026-11-30, as `cutDetection`; pmndrs/gi#169 found it on by default).
     * Default false: no copy and no map, and the count is absent. For readouts (the viewer's
     * status line, C6); it changes no picture. Read every frame; turned off, the last count
     * read stays, with its frame number.
     */
    countCellsInUse: boolean;
    /**
     * Camera motion from depth for a host that gives no velocity (`@pmndrs/motion-vectors`'
     * `MotionFromDepth`, depth-motion.ts; sibling migration step F, pmndrs/gi#100; DECISIONS
     * 2026-12-01). On, the cache asks for `FrameScreen.velocity` as `'preferred'`, not needed: a
     * screen without velocity runs, and the probe reprojection and the GI denoiser read camera
     * motion made from the host's depth in its place. It knows only the camera, so a moving
     * object's history is reprojected as if it stood still and **ghosts** until the per-pixel
     * plane and normal tests reject it; still geometry is exact. A host with velocity always
     * uses its own, whatever this says. Default false: the cache needs the host's velocity, and
     * `encodeScreen` throws without it (naming this setting). One compute pass a frame on a
     * screen without velocity, shared with `cutDetection`'s; no readback. Read when the
     * technique is made (it decides what the cache asks the host for) and at `prepare`.
     */
    motionFromDepth: boolean;
    /**
     * Compare only (`rcdepthmotion`, register E14): camera motion from depth even when the host
     * gives velocity, so the viewer can show on a three scene what a host without velocity
     * would see (the moving objects' ghosting). Implies `motionFromDepth`. Default false. Read
     * when the technique is made and at `prepare` (the viewer makes the technique again).
     */
    motionFromDepthAlways: boolean;
    /**
     * `FilterScreenProbes` (gi1.comp:1356-1442; RC4.2): each probe's cells
     * averaged with up to three neighbour probes on each side, across then
     * down, before the SH projection. Capsaicin always runs it (default true);
     * off only to measure it. Read every frame.
     */
    probeFilter: boolean;
    /**
     * Whether the filtered probes become next frame's history (register D59).
     * False (ours): the projection reads a filtered copy and the blended probes
     * stay the history. True (Capsaicin): the filter writes back into the atlas,
     * which under the running mean (D46) compounds frame after frame. Read every
     * frame.
     */
    probeFilterHistory: boolean;
    /**
     * Capsaicin's SSGI technique feeding `InterpolateScreenProbes` (its
     * `HAS_OCCLUSION` branch; RC4.2), through the platform's `gi/ssgi`: the
     * probes' SH read through the cone around the bent normal that the
     * ambient visibility leaves open, plus the near-field light from the
     * occluding pixels. Capsaicin's GI-1 renderer always runs it; ours is
     * off by default (Dennis, 2026-11-19: its noise outweighs it; register
     * D61), on to opt in. On, the technique asks the host for `FrameScreen.lighting` and
     * `FrameScreen.albedo` (the lit image SSGI reads, register D51). Fixed at
     * construction for the screen channels it asks for; turned off later,
     * SSGI stops (to measure it). Read every frame.
     */
    ssgi: boolean;
    /** `ssgi_slice_count_` (ssgi.h:47, default 1). Read every frame. */
    ssgiSliceCount: number;
    /** `ssgi_step_count_` (ssgi.h:48, default 2). Read every frame. */
    ssgiStepCount: number;
    /** `ssgi_view_radius_` (ssgi.h:49, default 0.2 scene units). Read every frame. */
    ssgiViewRadius: number;
    /** `ssgi_falloff_range_` (ssgi.h:50, default 0.05 of the radius). Read every frame. */
    ssgiFalloffRange: number;
    /**
     * Frames SSGI's slice sums are kept over, as running means reprojected with the screen
     * history (register D60; 1 is Capsaicin's one frame). Default 16. Read every frame.
     */
    ssgiHistoryFrames: number;
    /**
     * How the world cache lights its cells (lever E8, TASKS P6.2; id Tech 8's
     * "shade cells, not hits"). `'per-hit'` (default) is GI-1.2's: every probe
     * and second-bounce hit draws a light and traces a shadow ray into its
     * cell. `'budgeted'`: hits only find their cells, and at most
     * `cellShadingBudget` cells a frame are lit, one light sample each, by
     * priority (new or changed cells, then cells still converging, then each
     * cell's turn, then the rest at random); a cell not lit this frame keeps
     * its value. Rays shorter than their cell are still lit per hit (they read
     * no cell). Read every frame (docs/internal/design/radiance-cache.md, "Lever E8").
     */
    cellShading: 'per-hit' | 'budgeted';
    /** Cells lit a frame with `cellShading: 'budgeted'` (id Tech 8 lights about 20,000). A whole number, 0 or more. Read every frame. */
    cellShadingBudget: number;
    /**
     * Experiment E9 (TASKS P6.2b): with cells lit per hit, a cell hit near a
     * scene change (`SceneChanges.regions`, or anywhere for a change with no
     * bounds) forgets its 16-sample history once per epoch of the change
     * (`ChangeEventTracker`: its start, every 8 frames while it goes on, once
     * when it stops), keeping `cellChangeResetHistory` samples of it beside
     * that frame's, and its second-bounce history is cut to one sample. E8's
     * change marking on its own. On by default, dropping the history (lead,
     * 2026-11-20: fast reaction and no ghosting first). Read every frame.
     */
    cellChangeReset: boolean;
    /**
     * With `cellChangeReset`: how many samples of a marked cell's history it
     * keeps (default 0: the frame's samples replace the
     * value; 1 to 15 keep the mean as that many samples beside the frame's).
     * A setting for tuning between following a change at once (a doubled sun
     * in 2 frames at 0, 19 at 3) and the noise of one-frame means. Read every
     * frame.
     */
    cellChangeResetHistory: number;
    /**
     * With `cellChangeReset`: what a marked cell's second-bounce (indirect) value does
     * (TASKS P6.5b, the switch-off lag). `'one-sample'` (E9's): cut to one sample
     * of its mean, then averaged with that frame's samples (made the frame before, so before the
     * change) and later ones; once a frame's samples fill the count again the blend's step is
     * 1/16, and a light switched off fades out of the indirect values over about 46 frames to
     * 5% of the step. `'replace'` (the default since 2026-11-29, P6.5b): that frame's samples are dropped and the next frame's replace
     * the value (the old mean is read until they come). Read every frame.
     */
    cellChangeResetIndirect: 'one-sample' | 'replace';
    /**
     * Experiment E10 (P6.3; not Capsaicin's): where the world cache's second
     * bounce comes from with `useMultibounce` on. `'auto'` (default; lead
     * decision 2026-11-19): from the technique stacked under this one
     * (`gi.setFallback(radianceCache, ddgi)`) when its shading module answers
     * in world space, else GI-1.2's rays. `'fallback'` asks for the stacked
     * technique (and warns when it can't have it); `'gi1-rays'` is GI-1.2's
     * rays, the faithful baseline. `'shared-cell'` (pmndrs/gi#54, an
     * experiment, not GI-1.2) lights cells on the budget whatever
     * `cellShading` says and traces one diffuse continuation per lit cell, which
     * every hit in the cell shares; a probe ray shorter than its cell keeps its
     * own, roulette-weighted continuation. The neural tail doesn't run with it.
     * Details on `HashGridCacheOptions.secondBounce`
     * and register E10. Changing what runs empties the world cache. Read every
     * frame.
     */
    secondBounce: SecondBounceSource;
    /** The cells' indirect sample cap with the second bounce from a fallback (E10; default 4). Read every frame. */
    fallbackIndirectSampleCount: number;
    /**
     * Experiment E12 (RC3.6; not Capsaicin's): with GI-1.2's own second-bounce
     * rays, a second hit brings its cell's indirect value as well as its direct
     * one, so the world cache carries every bounce, one more each frame. Off
     * (the default) is GI-1.2's two bounces. No effect with the second bounce
     * from a stacked technique (E10, which holds every bounce already) or with
     * the neural tail (P6.4, which is the same estimate). Details on
     * `HashGridCacheOptions.cacheFeedback`. Read every frame.
     */
    cacheFeedback: boolean;
    /**
     * The world-cache backend (P6.1): `gi1-hash-grid` (Capsaicin's; the
     * `hashGridCache*` and multibounce options above are its), `sharc`, or
     * `auto` (P6.7, the default since Dennis's pick of 2026-11-30): the grid
     * when a technique with a world-space field is stacked under this one
     * (`gi.setFallback(radianceCache, ddgi)`), SHaRC when none is
     * ({@link resolveWorldCache}). Read at `prepare`:
     * changing it makes the other cache there, and so does stacking or
     * unstacking a technique under `auto` (stack before `prepare`; a change
     * after it keeps the cache that was made and warns once).
     * `RadianceCacheTechnique.worldCacheInUse` says which one runs.
     */
    worldCache: WorldCacheSetting;
    /** The SHaRC backend's settings over its defaults (`DEFAULT_SHARC_SETTINGS`), with `worldCache: 'sharc'`. Read every frame, but the table size, fallback levels and pyramid at `prepare`. */
    sharc: Partial<SharcSettings>;

    // ---- The screen probes' temporal rules (RC4.1's changes to Capsaicin, register D41-D47) ----
    // Each has a value that brings Capsaicin's behaviour back (RC4.5, compare-toggles.ts), read
    // every frame: no page reload. Changing one listed in SCREEN_HISTORY_SETTINGS starts the
    // screen probes' history over at the next frame, so the old rule's cells don't linger.

    /**
     * How a probe cell carries its past (register D46). `running-mean` (ours): a cell
     * with history moves to this frame's mean of its rays by k / n, n capped at
     * `historySampleCap`. `capsaicin-hysteresis`: this frame's mean, then Capsaicin's
     * biased hysteresis, which keeps the past only against a brightening of over 2×
     * (gi1.comp:1258-1269).
     */
    probeBlend: 'running-mean' | 'capsaicin-hysteresis';
    /** The most samples a cell's running mean counts (D46; 8). 1 makes every cell a one-frame estimate. */
    historySampleCap: number;
    /** Experimental. Keep dim indirect light through repeated fixed-point reprojection. Set before prepare.
     * true uses 16 fractional bits. 'wide' uses 24, preserving half subnormals. */
    fineProbeSums?: boolean | 'wide';
    /**
     * A probe cell no ray reached this frame (register D41). `keep-previous` (ours): it
     * keeps its previous value; only a cell with no history takes the backup, the mean of
     * the reached cells' means. `capsaicin`: every such cell takes Capsaicin's backup, the
     * reached cells' summed samples over their number divided again by the number of empty
     * cells (gi1.comp:407-429, 1212-1256), which darkens the probes over time.
     */
    emptyCellFill: 'keep-previous' | 'capsaicin';
    /**
     * Whether a backup fill counts as history (register D47). False (ours): a fill is
     * stored with a negative hit distance and the reprojection and the taps skip it.
     * True (Capsaicin): it is stored with the largest hit distance (65,504, D19) and read
     * later as if measured (gi1.comp:427, 1232).
     */
    backupFillsAsHistory: boolean;
    /**
     * The share of a probe's rays that sample their own cell under ray guiding
     * (register D42; 1/8). 0 is Capsaicin's rule: every ray of a cell with history is
     * guided by the luminance CDF, and a probe whose cells all read black sends every
     * ray to its last cell (gi1.comp:969-973; the CDF over max(total, 1e-5)).
     */
    rayGuidingUniformShare: number;
    /**
     * Ray guiding draws a cell by its own estimate, so under the running mean a cell
     * that read low gets fewer rays and stays low longer, and the mean reads dark
     * (register D64). True (ours): each frame's step is weighted by the rays the cell
     * got over the rays it expected, so its expected step doesn't depend on what it
     * reads. False: the step is its rays over its sample count (RC4.1's). Capsaicin
     * has no running mean. Read every frame.
     */
    rayGuidingCorrection: boolean;
    /**
     * Where the platform reports a scene change, a probe cell whose last ray crosses a
     * changed box forgets its sample count, so its next ray replaces it (D46; ours).
     * Capsaicin has no such reset (false).
     */
    probeChangeReset: boolean;
    /**
     * With `probeChangeReset` (TASKS P6.5b, the switch-off lag): the reset reaches the whole of the
     * screen probes' history, not only the cells a ray reaches this frame. Where it fires, a cell
     * no ray reached takes this frame's fill (never kept as history) instead of keeping its old
     * light, and the off-screen probe cache's cells whose last ray crosses the change are dropped
     * from the history gather (`ForgetCachedProbes`). Only on the frame a change starts or stops:
     * a change that goes on (a turning sun) re-arms every 8 frames, and resetting every probe there
     * doubled its noise, so the re-arms keep D46's reset. On by default (2026-11-29). Off (D46 alone): those keep the light
     * from before the change and the gather averages it back in every frame; in dark-room a light
     * switched off then lingers for 200-400 frames. Read every frame.
     */
    probeChangeResetAll: boolean;
    /**
     * The screen probes keep their history from frame to frame (true, as Capsaicin).
     * False drops it before every frame, so each frame runs as the first does: for
     * comparing, not a product setting. The world cache keeps its cells either way.
     */
    probeHistory: boolean;
    /**
     * Phase 6 experiment P6.4 (register E11): `tail` adds a neural network
     * (pmndrs/pathtracer's `@pathtracer/mlp`) as the second bounce's tail, so
     * GI-1.2's multibounce carries every bounce; the hash grid stays the near
     * cache. `off` (the default) is GI-1.2. Applies only with the GI-1.2 grid
     * (`worldCache: 'gi1-hash-grid'`) and its own second-bounce rays
     * (`useMultibounce` on and `secondBounce` resolved to `'gi1-rays'`; a
     * fallback's field already carries the later bounces, register E11). With
     * `worldCache: 'sharc'`, a second bounce from a fallback, or the optional
     * package missing or off its pin, it is off with one warning; with
     * `useMultibounce` off there is no second bounce for it to extend. Read at
     * `prepare` (a compare toggle, `rcneural`, restarts the technique).
     */
    neuralCache: NeuralCacheMode;
    /** The neural tail's settings over its defaults (`DEFAULT_NEURAL_TAIL_SETTINGS`), with `neuralCache: 'tail'`. Read at `prepare`. */
    neural: Partial<NeuralTailSettings>;
}

/**
 * Settings whose change starts the screen probes' history over at the next frame:
 * cells made under the old rule (darkened backups, fills kept as history) would
 * otherwise linger under the new one, and the picture would show a mix of both.
 */
export const SCREEN_HISTORY_SETTINGS: readonly (keyof RadianceCacheSettings)[] = ['probeBlend', 'emptyCellFill', 'backupFillsAsHistory'];

/** Settings read at `prepare` only: changing one makes the technique again (the viewer restarts it; compare-toggles.ts). */
export const PREPARE_SETTINGS: readonly (keyof RadianceCacheSettings)[] = [
    'fineProbeSums',
    'worldCache',
    'hashGridCacheSize',
    'ssgi',
    'neuralCache',
    'useTemporalFeedback',
    'cutDetection',
    'motionFromDepth',
    'motionFromDepthAlways',
];

/** Capsaicin's defaults (gi1.h:48-71, and SSGI's, ssgi.h:47-50). */
export const DEFAULT_RADIANCE_CACHE_SETTINGS: Readonly<RadianceCacheSettings> = Object.freeze({
    useDirectLighting: true,
    useTemporalFeedback: false,
    useMultibounce: true,
    environmentLightEnable: true,
    useResampling: false,
    disableAlphaTesting: false,
    hashGridCacheCellSize: 32,
    hashGridCacheMinCellSize: 0.1,
    hashGridCacheTileCellRatio: 8,
    hashGridCacheNumBuckets: 14,
    hashGridCacheNumTilesPerBucket: 4,
    hashGridCacheSize: 'capsaicin',
    hashGridCacheMaxSampleCount: 16,
    hashGridCacheDiscardMultibounceRayProbability: 0.7,
    hashGridCacheMaxMultibounceSampleCount: 16,
    reservoirCacheCellSize: 16,
    interpolationJitter: true,
    denoiser: true,
    denoiserHistoryClamp: 'neighbourhood',
    denoiserHistoryClip: 2,
    denoiserChangeReset: true,
    cutDetection: false,
    countCellsInUse: false,
    motionFromDepth: false,
    motionFromDepthAlways: false,
    probeFilter: true,
    probeFilterHistory: false,
    ssgi: false,
    ssgiSliceCount: DEFAULT_SCREEN_SPACE_GI_SETTINGS.sliceCount,
    ssgiStepCount: DEFAULT_SCREEN_SPACE_GI_SETTINGS.stepCount,
    ssgiViewRadius: DEFAULT_SCREEN_SPACE_GI_SETTINGS.viewRadius,
    ssgiFalloffRange: DEFAULT_SCREEN_SPACE_GI_SETTINGS.falloffRange,
    ssgiHistoryFrames: DEFAULT_SCREEN_SPACE_GI_SETTINGS.historyFrames,
    cellShading: 'per-hit',
    cellShadingBudget: 20000,
    cellChangeReset: true,
    cellChangeResetHistory: 0,
    cellChangeResetIndirect: 'replace',
    secondBounce: 'auto',
    fallbackIndirectSampleCount: 4,
    cacheFeedback: false,
    worldCache: 'auto',
    sharc: Object.freeze({}),
    // Ours (RC4.1, decided: DECISIONS 2026-11-19); compare-toggles.ts lists Capsaicin's values.
    probeBlend: 'running-mean',
    historySampleCap: 8,
    emptyCellFill: 'keep-previous',
    backupFillsAsHistory: false,
    rayGuidingUniformShare: 0.125,
    rayGuidingCorrection: true,
    probeChangeReset: true,
    probeChangeResetAll: true,
    probeHistory: true,
    neuralCache: 'off',
    neural: Object.freeze({}),
});

/** Live diffuse GI for meter-scale scenes. A separate world-space
 * fallback is unnecessary. Keep the two update bounces and denoiser. */
export const RADIANCE_CACHE_REALTIME = Object.freeze({
    worldCache: 'sharc',
    maxProbeRays: 131072,
    receiverRadius: 5,
    hemisphereCosine: true,
    rayGuidingUniformShare: 0.5,
    sharc: Object.freeze({ cellPixels: 32, changeKeepSamples: 0 }),
} as const satisfies Partial<RadianceCacheSettings>);

/** The sizes Capsaicin derives from the render size (`GI1::ScreenProbes::ensureMemoryIsAllocated`, gi1.cpp:113-129). */
export interface ScreenProbeLayout {
    readonly width: number;
    readonly height: number;
    /** Probe tiles across and down: the probe mask's size (`probe_count`, gi1.cpp:117-118). */
    readonly probeCount: readonly [number, number];
    /** The probe atlas: `probeCount` × 8 texels each way (`probe_buffer_width/height`, gi1.cpp:120-121). */
    readonly atlasSize: readonly [number, number];
    /** Levels of the probe mask's mip chain (`probe_mask_mip_count`, gi1.cpp:123; filled by RC2.2's `FilterProbeMask`). */
    readonly probeMaskMipCount: number;
    /** Screen pixels along one edge of a probe. Each probe still has 64 directions. */
    readonly probePitch: number;
    /** At most one new probe per two by two block of tiles. */
    readonly maxProbeSpawnCount: number;
    /** One ray per cell of every spawn tile (`max_ray_count`, gi1.cpp:129). */
    readonly maxRayCount: number;
}

/** The layout for a `width` × `height` screen. */
export function screenProbeLayout(width: number, height: number, maxProbeRays = 0): ScreenProbeLayout {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
        throw new RangeError(`@pmndrs/gi: the radiance cache needs a screen of at least 1 × 1 whole pixels, got ${width} × ${height}`);
    }
    if (maxProbeRays !== 0 && (!Number.isSafeInteger(maxProbeRays) || maxProbeRays < PROBE_CELLS))
        throw new RangeError('@pmndrs/gi: maxProbeRays must be zero or an integer of at least 64');
    // Grow spatial pitch, never reduce angular resolution or the per-pixel final gather.
    // Binary search handles partial tiles and extreme aspect ratios exactly.
    let probePitch = PROBE_SIZE;
    if (maxProbeRays) {
        let high = Math.max(width, height, PROBE_SIZE);
        while (probePitch < high) {
            const mid = Math.floor((probePitch + high) / 2);
            if (Math.ceil(width / (2 * mid)) * Math.ceil(height / (2 * mid)) * PROBE_CELLS <= maxProbeRays) high = mid;
            else probePitch = mid + 1;
        }
    }
    const probeCount: [number, number] = [Math.ceil(width / probePitch), Math.ceil(height / probePitch)];
    const maxProbeSpawnCount = Math.ceil(probeCount[0] / 2) * Math.ceil(probeCount[1] / 2);
    return {
        width,
        height,
        probeCount,
        atlasSize: [probeCount[0] * PROBE_SIZE, probeCount[1] * PROBE_SIZE],
        // gfxCalculateMipCount: down to 1 × 1 along the longer side.
        probeMaskMipCount: Math.floor(Math.log2(Math.max(probeCount[0], probeCount[1]))) + 1,
        probePitch,
        maxProbeSpawnCount,
        maxRayCount: maxProbeSpawnCount * PROBE_CELLS,
    };
}
