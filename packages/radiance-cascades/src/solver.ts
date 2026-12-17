/**
 * Split Radiance Cascades: the whole solver, one frame at a time.
 *
 * Paper: Freeman and Sannikov, "Split Radiance Cascades: Real-Time Global
 * Illumination via Sparse Radiance Probes". A frame runs the paper's stages
 * in order, each in its own file of this folder:
 *
 * 1. `probes.ts`: the probes the screen needs, in every cascade (section 4);
 * 2. `rays.ts`: one ray a pixel, in directions that fill every probe evenly
 *    (section 5.1);
 * 3. the host's transport traces the rays and says what each hit shows;
 * 4. `deposits.ts`: each ray is split among the cascades of its probes and
 *    added to their history (sections 5 and 5.2);
 * 5. `merge.ts`: the cascades are merged, from the last down (section 3.2);
 * 6. `shading.ts`: each probe's irradiance map, and each pixel's irradiance
 *    (section 6).
 *
 * With the second bounce on (`bounce.ts`, section 6 "Multibounce"), last
 * frame's hits get probes and rays of their own between stages 1 and 2, and
 * every ray that hits a surface also brings the light those probes hold.
 * With `bounceSource: 'world-cache'` that light comes from another technique
 * instead (pmndrs/gi#151): no probes at hits, no second trace, and a pass the
 * host hands each frame adds the light after the trace (`SplitRcSurfaceLight`
 * in `transport.ts`). With `bounceSource: 'network'` (pmndrs/gi#152) the
 * pass the host hands is a small neural network's answer instead, on the same
 * seam (`platform-network-bounce.ts`); with `networkHitSamples` the rays'
 * buffers hold that many training rays more, from last frame's hits, which
 * are traced with the frame's and never deposited (`wgsl/hit-samples.ts`).
 * With `bounceSource: 'hit-grid'` the light comes from a hash grid of surface
 * irradiance the solver owns and fills itself (`hit-grid.ts`), from the
 * screen's shaded irradiance and the same training rays: no other technique
 * and no host pass; its look-up runs where the other sources' passes do, its
 * fill and resolve after the shading.
 *
 * The host gives it the screen's world positions and normals, the camera's
 * position, a transport, and a texture to write the irradiance to.
 *
 * Or, for a solver made with `fusedTrace`, a fused trace in place of the
 * transport (`SplitRcFusedTrace`, the GI platform's in
 * `platform-fused-trace.ts`): one kernel that traces each ray, shades its
 * hit, adds the bounce's light and does stage 4 for it. Such a solver keeps
 * each ray in its lane's record and compiles neither the deposit passes nor
 * the pass that adds the bounce's light.
 */

import { SplitRcBounce } from './bounce.ts';
import { SplitRcHitGrid } from './hit-grid.ts';
import { hitGridBytes, hitGridCellWords, resolveHitGridSettings, type SplitRcHitGridSettings } from './hit-grid-rule.ts';
import type { Vec3 } from './directions.ts';
import { binSumsBytes, binSumsRanges, binSumsSmallestBindingBytes, SplitRcDeposits } from './deposits.ts';
import { NO_SPLIT_RC_CHANGES, type SplitRcChanges, type SplitRcHistorySettings } from './history.ts';
import { splitRcLayout, type SplitRcLayout } from './layout.ts';
import { irradianceTexelBytes, mergedValueBytes, SPLIT_RC_LIGHT_STORAGES, type SplitRcLightStorage } from './light-storage.ts';
import { SplitRcMerge } from './merge.ts';
import { SplitRcProbes, type SplitRcProbeStats, type SplitRcScreen } from './probes.ts';
import { SplitRcRays } from './rays.ts';
import { DEFAULT_SPLIT_RC_SETTINGS, resolveSplitRcSettings, type SplitRcSettings } from './settings.ts';
import { prefixedTimer, SPLIT_RC_TIMER_PREFIX, type GpuTimerScope } from './timing.ts';
import { SplitRcShading } from './shading.ts';
import type { SplitRcFusedTrace, SplitRcSurfaceLight, SplitRcTransport } from './transport.ts';
import { probeStorageLayout } from './wgsl/probes.ts';

/** Where the second bounce's light comes from: see `SplitRcOptions.bounceSource`. */
export type SplitRcBounceSource = 'cascades' | 'world-cache' | 'network' | 'hit-grid';

/** The bounce sources whose light a pass of the host's adds after the trace (`SplitRcFrameInput.surfaceLight`), with no second trace. */
const HOST_PASS_SOURCES: readonly SplitRcBounceSource[] = ['world-cache', 'network'];

/** Whether a bounce source is one the host's pass adds (see {@link HOST_PASS_SOURCES}). */
export function isHostPassBounceSource(source: SplitRcBounceSource | null): boolean {
    return source !== null && HOST_PASS_SOURCES.includes(source);
}

/**
 * Whether a bounce source runs on the separate passes only: every source but
 * the cascades. The fused kernel has no form that adds another source's
 * light, and binds all the storage buffers the Mac allows already
 * (`platform-fused-trace.ts`).
 */
export function isSeparatePassBounceSource(source: SplitRcBounceSource | null): boolean {
    return source !== null && source !== 'cascades';
}

/** The sources that trace the training rays from hits (`SplitRcOptions.hitSamples`): the two that learn from samples. */
const HIT_SAMPLE_SOURCES: readonly SplitRcBounceSource[] = ['network', 'hit-grid'];

/** Every setting of the solver. All are optional; the defaults are the paper's. */
export interface SplitRcOptions extends Partial<SplitRcSettings>, Partial<SplitRcHistorySettings> {
    /**
     * Pixels along each side of the block of pixels that traces one ray a
     * frame. 1, the default, is the paper's one ray a pixel.
     */
    rayStride?: number;
    /** Limit primary screen lanes. A cascade bounce can trace this many again. */
    maxRayLanes?: number;
    /**
     * Whether light that has bounced more than once is added (section 6,
     * "Multibounce"). Off by default: the paper presents it as an extension,
     * and Chandra starts with it off. It needs a transport that reports the
     * hit's normal and albedo, and costs a second trace of as many rays a
     * frame. Off, a surface is lit only by what the transport's hits send
     * back themselves: emission and direct light.
     */
    secondBounce?: boolean;
    /**
     * Where the light a hit reflects comes from, with `secondBounce` on
     * (pmndrs/gi#151; ignored with it off):
     * - `'cascades'`, the default: the paper's, the solver's own
     *   second-bounce probes at last frame's hits, fed by a second trace of
     *   as many rays from those hits (`bounce.ts`);
     * - `'world-cache'`: another technique's surface light, added by a pass
     *   the host hands every frame (`SplitRcFrameInput.surfaceLight`; the GI
     *   platform's reads the contract's surface light lookup). No probes at
     *   hits and no second trace: only the screen's rays are traced. Only on
     *   the separate passes, not with `fusedTrace`;
     * - `'network'` (pmndrs/gi#152, an experiment): the same, the pass being
     *   a small neural network's answer (`@pathtracer/mlp`), trained on the
     *   irradiance the solver itself shades (`platform-network-bounce.ts`);
     * - `'hit-grid'` (an experiment after #151 and #152): the same quantity
     *   the network learns, kept in a world-space hash grid the solver owns
     *   and fills from its own samples (`hit-grid.ts`, `hit-grid-rule.ts`).
     *   No host pass, no other technique; one buffer more, the grid. Only on
     *   the separate passes.
     */
    bounceSource?: SplitRcBounceSource;
    /**
     * With `bounceSource: 'network'` or `'hit-grid'` (ignored with any other
     * source): rays a frame that sample the light at surfaces the camera does
     * not see (pmndrs/gi#152, #151; an experiment). Each starts at a hit of
     * last frame's rays, in a cosine-distributed direction about its normal,
     * and is traced with the frame's rays in lanes behind theirs
     * (`wgsl/hit-samples.ts`). It is never deposited. What it brings back is
     * an irradiance sample at its start: the network trains on it, the hit
     * grid adds it to the start's cell (`hit-grid.ts`), each as well as the
     * screen's pixels. 0, the default, traces none: the source learns from
     * the screen alone.
     */
    hitSamples?: number;
    /**
     * With `bounceSource: 'hit-grid'` (ignored with any other source): the
     * hit grid's settings (`SplitRcHitGridSettings`, `hit-grid-rule.ts`);
     * any left out take `DEFAULT_SPLIT_RC_HIT_GRID`'s.
     */
    hitGrid?: Partial<SplitRcHitGridSettings>;
    /**
     * Whether the frames will be traced by a fused trace
     * (`SplitRcFusedTrace`) rather than a transport. Off by default. On, each
     * lane's ray is kept in its record (no ray buffer: the 'in-lanes'
     * placement in `transport.ts`), and the deposit passes and the pass that
     * adds the bounce's light are not compiled, since the fused kernel does
     * both. Only a host that has such a kernel turns it on: the GI platform's
     * technique does where the device allows it (`SplitRcTechnique`).
     */
    fusedTrace?: boolean;
    /**
     * Whether a pixel leaves out the probe requests the pixel to its left
     * makes too, when the probe tables are rebuilt. On by default. The
     * tables hold the same probes either way; on trades a second read of the
     * screen a pixel for fewer atomic inserts, and measured faster
     * (`SplitRcProbeOptions.skipRepeatedRequests` in `probes.ts`).
     */
    skipRepeatedRequests?: boolean;
    /**
     * How the merged light and the irradiance maps are stored
     * (pmndrs/gi#148, `light-storage.ts`): `'float32'`, the default, or
     * `'float16'`, which halves both buffers (43 and 18 MiB at the default
     * settings) for one rounding of each value to a 16-bit float, light
     * above 65,504 clamped there, and light below about 6e-5 losing
     * precision. The history stays in 32-bit floats either way. Off by
     * default until the low-end device work picks.
     */
    lightStorage?: SplitRcLightStorage;
}

/** What traces a frame's rays: a transport, or for a solver made with `fusedTrace`, a fused trace. */
export type SplitRcFrameTracer = { transport: SplitRcTransport; fusedTrace?: undefined } | { fusedTrace: SplitRcFusedTrace; transport?: undefined };

/** What a frame needs from the host. */
export type SplitRcFrameInput = SplitRcFrameTracer & {
    /** The screen's surfaces: world positions and normals. */
    screen: SplitRcScreen;
    /** World position of the camera: the centre of the levels of detail. */
    camera: Vec3;
    /**
     * Where the pixels' irradiance goes: a view of a texture of the screen's
     * size and of format `SHADED_FORMAT`, with the `STORAGE_BINDING` usage,
     * and for a solver made with `bounceSource: 'hit-grid'` the
     * `TEXTURE_BINDING` usage too: the grid samples it after the shading.
     * See `SplitRcShading.shade` for what it holds.
     */
    shaded: GPUTextureView;
    /**
     * Times every pass of the frame, the transport's included, under names
     * that start with `split-rc/` (`timing.ts`). The passes of the second
     * bounce's rays start with `split-rc/hits/`.
     */
    timer?: GpuTimerScope;
    /**
     * For a solver made with `bounceSource: 'world-cache'` or `'network'`, the
     * pass that adds the other source's light to the rays that hit a surface,
     * run after the trace. Null when the source has no answer this frame (the host
     * says why, as the GI platform's technique does while it rebuilds the
     * pass for a new lookup): the rays then get no bounce. Must be left out
     * for any other solver.
     */
    surfaceLight?: SplitRcSurfaceLight | null;
    /**
     * Where the scene changed this frame, for a solver made with
     * `changeKeptRays` (`history.ts`): the directions whose span crosses a
     * box, or every direction with `everywhere`, keep at most that many rays
     * of their history. Up to `SPLIT_RC_MAX_CHANGE_BOXES` (8) boxes go to the
     * GPU as they are; more are merged into 8 on the CPU
     * (`fitChangeBoxes()` in `probes.ts`), none dropped. With the hit grid's
     * `changeKeptSamples` the grid's cells a box touches are cut the same way
     * (`hit-grid-rule.ts`). Ignored by a solver that responds to neither
     * ({@link SplitRadianceCascades.respondsToChanges}). None when left out.
     */
    changes?: SplitRcChanges;
};

/** Bytes of GPU memory the solver holds, by what holds them. */
export interface SplitRcMemory {
    /** The probe tables and records. */
    probes: number;
    /** The rays, their per-probe counts, and the lanes' records with the rays' results. Grows with the screen. */
    rays: number;
    /** The hit grid (`bounceSource: 'hit-grid'`); 0 with any other source. */
    hitGrid: number;
    /** Every direction's sums over the frames: the largest part. */
    history: number;
    /** What the merge stores (half with `lightStorage: 'float16'`). */
    merged: number;
    /** The irradiance maps (half with `lightStorage: 'float16'`). */
    irradiance: number;
    total: number;
}

/** The probes' settings of a solver made with these options, defaults filled in (what its shaders' math is compiled from). */
export function splitRcSettingsOf(options: SplitRcOptions): SplitRcSettings {
    const picked = Object.fromEntries(Object.keys(DEFAULT_SPLIT_RC_SETTINGS).map((name) => [name, options[name as keyof SplitRcSettings]]));
    return resolveSplitRcSettings(definedOnly(picked) as Partial<SplitRcSettings>);
}

/**
 * Bytes of the largest storage buffer the solver makes for these settings,
 * whatever the screen: the probe storage, the history, the merged light or
 * the irradiance maps. At the default settings it is the history, 157 MiB. A
 * device's `maxBufferSize` must allow it (256 MiB by default), or `create`
 * throws. What one binding must hold is less:
 * {@link splitRcLargestBindingBytes}.
 *
 * The rays' buffers are not counted: they follow the screen's size, which is
 * not known before a frame, and are checked when a frame needs them
 * (`SplitRcRays`).
 *
 * @throws RangeError for settings the storage can't represent.
 */
export function splitRcLargestBufferBytes(options: SplitRcOptions = {}): number {
    // Only the probes' settings shape the storage: the other options ride along unread.
    const layout = splitRcLayout(resolveSplitRcSettings(definedOnly(options)));
    // Each stage's own size, as it checks it against the device when it is created.
    return Math.max(
        probeStorageBytes(layout, options),
        binSumsBytes(layout),
        ...lightBufferBytes(layout, options),
        hitGridBufferBytes(options),
    );
}

/** Bytes of the merged light's and the irradiance maps' buffers, as `lightStorage` stores them. */
function lightBufferBytes(layout: SplitRcLayout, options: SplitRcOptions): [number, number] {
    const storage = resolveLightStorage(options.lightStorage);
    return [layout.mergedValues * mergedValueBytes(storage), layout.irradianceTexels * irradianceTexelBytes(storage)];
}

/** The light storage asked for, 32-bit floats when left out; anything else is refused. */
function resolveLightStorage(storage: SplitRcLightStorage | undefined): SplitRcLightStorage {
    if (storage === undefined) return 'float32';
    if (!SPLIT_RC_LIGHT_STORAGES.includes(storage)) throw new RangeError(`Split RC lightStorage is 'float32' or 'float16', got ${String(storage)}`);
    return storage;
}

/** Bytes of the probe storage, with the surface light's counts where the bounce comes from another technique. */
function probeStorageBytes(layout: SplitRcLayout, options: SplitRcOptions): number {
    return probeStorageLayout(layout, { surfaceLightCounts: countsSurfaceLight(bounceSourceOf(options)) }).words * 4;
}

/** The bounce source a solver made with these options has: null with the second bounce off. */
function bounceSourceOf(options: SplitRcOptions): SplitRcBounceSource | null {
    return (options.secondBounce ?? false) ? (options.bounceSource ?? 'cascades') : null;
}

/** Whether the probe storage holds the counts of the hits a source knew and missed: the world cache's and the hit grid's. */
function countsSurfaceLight(source: SplitRcBounceSource | null): boolean {
    return source === 'world-cache' || source === 'hit-grid';
}

/** Bytes of the hit grid's buffer for these options, or 0 without the hit grid. */
function hitGridBufferBytes(options: SplitRcOptions): number {
    if (bounceSourceOf(options) !== 'hit-grid') return 0;
    const grid = resolveHitGridSettings(options.hitGrid);
    return hitGridBytes(grid.cells, hitGridCellWords(grid));
}

/**
 * Bytes of the largest storage buffer binding the solver needs for these
 * settings, whatever the screen: what a device's
 * `maxStorageBufferBindingSize` must allow, or `create` throws. Every buffer
 * is bound whole but the history, which is bound as two ranges where it is
 * larger than the device binds at once (`binSumsRanges()` in `deposits.ts`).
 * At the default settings that is 79 MiB, under the 128 MiB of a device made
 * with default limits.
 *
 * @throws RangeError for settings the storage can't represent.
 */
export function splitRcLargestBindingBytes(options: SplitRcOptions = {}): number {
    const layout = splitRcLayout(resolveSplitRcSettings(definedOnly(options)));
    return Math.max(
        probeStorageBytes(layout, options),
        binSumsSmallestBindingBytes(layout),
        ...lightBufferBytes(layout, options),
        hitGridBufferBytes(options),
    );
}

/**
 * Where the history's second range starts on a device that binds
 * `maxBindingBytes` at once, or null where it is bound whole. For a host or
 * technique that must know before the solver exists (the fused kernel binds
 * one storage buffer more with a cut).
 *
 * @throws GILimitError when half the history is more than a binding holds.
 */
export function splitRcHistoryCutBin(options: SplitRcOptions, maxBindingBytes: number): number | null {
    return binSumsRanges(splitRcLayout(resolveSplitRcSettings(definedOnly(options))), maxBindingBytes).cutBin;
}

export class SplitRadianceCascades {
    private constructor(
        readonly settings: SplitRcSettings,
        readonly history: SplitRcHistorySettings,
        /** The stages, for statistics and debug views of what each holds. */
        readonly probes: SplitRcProbes,
        readonly rays: SplitRcRays,
        readonly deposits: SplitRcDeposits,
        readonly merge: SplitRcMerge,
        readonly shading: SplitRcShading,
        /** The cascades' own second bounce: null with the second bounce off, and with the bounce from another technique. */
        readonly bounce: SplitRcBounce | null,
        /** Whether it was made for a fused trace (`SplitRcOptions.fusedTrace`). */
        readonly fusedTrace: boolean,
        /** Where the second bounce comes from (`SplitRcOptions.bounceSource`), or null with the second bounce off. */
        readonly bounceSource: SplitRcBounceSource | null,
        /** The hit grid, with `bounceSource: 'hit-grid'`; null otherwise. */
        readonly hitGrid: SplitRcHitGrid | null,
    ) {}

    /** The size of the screen whose rays the ray buffers hold, or null when they hold none worth a bounce. */
    private tracedScreen: { width: number; height: number } | null = null;

    /**
     * Creates the storage and compiles every pass.
     *
     * @throws RangeError for settings the storage can't represent.
     * @throws GILimitError when the settings need more than the device allows.
     * At the default settings the history is 157 MiB in one buffer, above
     * the 128 MiB a device binds at once unless it was created with a
     * higher `maxStorageBufferBindingSize`. There the buffer is bound as two
     * ranges, so a device with default limits runs the default settings
     * ({@link splitRcLargestBindingBytes} gives the binding size any
     * settings need).
     */
    static async create(device: GPUDevice, options: SplitRcOptions = {}): Promise<SplitRadianceCascades> {
        const {
            rayStride,
            maxRayLanes,
            decay,
            heldRays,
            changeKeptRays,
            secondBounce = false,
            bounceSource: requestedSource = 'cascades',
            hitSamples: requestedHitSamples = 0,
            hitGrid: hitGridOptions = {},
            fusedTrace = false,
            skipRepeatedRequests = true,
            lightStorage: requestedLightStorage,
            ...settings
        } = options;
        const lightStorage = resolveLightStorage(requestedLightStorage);
        const bounceSource = secondBounce ? requestedSource : null;
        if (bounceSource !== null && bounceSource !== 'cascades' && bounceSource !== 'hit-grid' && !isHostPassBounceSource(bounceSource)) {
            throw new RangeError(`Split RC bounceSource is 'cascades', 'world-cache', 'network' or 'hit-grid', got ${String(bounceSource)}`);
        }
        // The fused kernel has no form that reads another source's light: it binds all the storage
        // buffers the Mac allows already (platform-fused-trace.ts).
        if (isSeparatePassBounceSource(bounceSource) && fusedTrace) {
            throw new Error(`Split RC: the bounce from another source (bounceSource '${String(bounceSource)}') runs on the separate passes only, not with fusedTrace`);
        }
        // Checked before anything is made: a setting out of its range is the caller's mistake.
        if (bounceSource === 'hit-grid') resolveHitGridSettings(hitGridOptions);
        // A later stage may refuse (most likely a device limit): the earlier stages' buffers must not be left behind.
        const made: { dispose(): void }[] = [];
        const keep = <T extends { dispose(): void }>(stage: T): T => {
            made.push(stage);
            return stage;
        };
        try {
            const probes = keep(await SplitRcProbes.create(device, definedOnly(settings), { skipRepeatedRequests, surfaceLightCounts: countsSurfaceLight(bounceSource) }));
            // The training rays only with the sources that learn from them: no other reads them.
            const hitSamples = bounceSource !== null && HIT_SAMPLE_SOURCES.includes(bounceSource) ? requestedHitSamples : 0;
            const rays = keep(await SplitRcRays.create(device, probes, { rayStride, maxRayLanes, placement: fusedTrace ? 'in-lanes' : 'own-buffer', hitSamples }));
            const deposits = keep(await SplitRcDeposits.create(device, probes, rays, definedOnly({ decay, heldRays, changeKeptRays }), { fusedTrace }));
            const merge = keep(await SplitRcMerge.create(device, probes, deposits, { lightStorage }));
            const shading = keep(await SplitRcShading.create(device, probes, merge));
            // Only the cascades' own bounce has passes of the solver's: the other source's pass is the host's.
            const bounce = bounceSource === 'cascades' ? keep(await SplitRcBounce.create(device, probes, rays, merge, { fusedTrace })) : null;
            const hitGrid = bounceSource === 'hit-grid' ? keep(await SplitRcHitGrid.create(device, probes, rays, hitGridOptions)) : null;
            return new SplitRadianceCascades(probes.settings, deposits.history, probes, rays, deposits, merge, shading, bounce, fusedTrace, bounceSource, hitGrid);
        } catch (error) {
            for (const stage of made) stage.dispose();
            throw error;
        }
    }

    /**
     * Whether anything in the solver responds to scene changes: the history
     * (`changeKeptRays`) or the hit grid (`hitGrid.changeKeptSamples`). Only
     * then do a frame's changes reach the frame constants.
     */
    get respondsToChanges(): boolean {
        return this.history.changeKeptRays !== null || (this.hitGrid?.settings.changeKeptSamples ?? null) !== null;
    }

    /** The frame the last {@link encode} was for. Counts from 1; 0 before the first and after a reset. */
    get frame(): number {
        return this.probes.frame;
    }

    /** Bytes of GPU memory the solver holds at the current screen size. */
    get memory(): SplitRcMemory {
        const parts = {
            probes: this.probes.bytes,
            rays: this.rays.bytes,
            hitGrid: this.hitGrid?.bytes ?? 0,
            history: this.deposits.binSums.size,
            merged: this.merge.bytes,
            irradiance: this.shading.bytes,
        };
        return { ...parts, total: Object.values(parts).reduce((sum, bytes) => sum + bytes, 0) };
    }

    /**
     * Encodes a frame: afterwards `input.shaded` holds every pixel's
     * irradiance.
     *
     * Submit the encoder before calling this again: the frame's constants
     * are written to the queue here, and a second call would overwrite them
     * for the first frame's passes too.
     *
     * @throws Error when given a transport and made for a fused trace, or
     * the other way round.
     */
    encode(encoder: GPUCommandEncoder, input: SplitRcFrameInput): void {
        const { screen, camera, shaded } = input;
        const { bounce } = this;
        const tracer = this.tracerOf(input);
        const surfaceLight = this.surfaceLightOf(input);
        const timer = prefixedTimer(input.timer, SPLIT_RC_TIMER_PREFIX);
        // The rays from last frame's hits run the same passes as the rays from the pixels: told apart by name.
        const hitsTimer = prefixedTimer(timer, 'hits/');
        // The ray buffers hold last frame's hits only if that frame was for a screen of this size:
        // a new size replaces the buffers, and a first frame or a reset leaves nothing to bounce off.
        const hasLastHits = bounce !== null && this.tracedScreen?.width === screen.width && this.tracedScreen.height === screen.height;

        // Without a response to changes the frame's constants say none, so the ageing (and the grid's
        // resolve) do what they always did.
        const changes = this.respondsToChanges ? (input.changes ?? NO_SPLIT_RC_CHANGES) : NO_SPLIT_RC_CHANGES;
        this.probes.rebuild(encoder, screen, camera, hasLastHits ? (pass) => bounce.requestProbes(pass) : undefined, timer, changes);
        this.deposits.startFrame(encoder, timer);
        ('fused' in tracer ? tracer.fused : tracer.transport).beginFrame();
        if (hasLastHits) {
            // The lanes still hold last frame's rays: they become the rays from its hits, in place.
            bounce.generateRays(encoder, hitsTimer);
            if ('fused' in tracer) {
                tracer.fused.encode(encoder, { fromHits: true, screen, timer: hitsTimer });
            } else {
                this.deposits.trace(encoder, tracer.transport, hitsTimer);
                bounce.addLight(encoder, hitsTimer);
                this.deposits.depositHits(encoder, hitsTimer);
            }
        }
        this.rays.generate(encoder, screen, timer);
        if ('fused' in tracer) {
            tracer.fused.encode(encoder, { fromHits: false, screen, timer });
        } else {
            this.deposits.trace(encoder, tracer.transport, timer);
            // One source of the bounce or the other: a solver has the cascades' own pass or takes another's.
            bounce?.addLight(encoder, timer);
            surfaceLight?.encode(encoder, { timer });
            this.hitGrid?.addLight(encoder, timer);
            this.deposits.deposit(encoder, screen, timer);
        }
        this.tracedScreen = { width: screen.width, height: screen.height };
        this.merge.merge(encoder, timer);
        this.shading.shade(encoder, screen, shaded, timer);
        // The grid learns from the irradiance just shaded, and from the training rays traced above.
        this.hitGrid?.update(encoder, screen, shaded, timer);
    }

    /** The frame's tracer, checked against how the solver was made. */
    private tracerOf(input: SplitRcFrameInput): { fused: SplitRcFusedTrace } | { transport: SplitRcTransport } {
        if (input.transport && input.fusedTrace) throw new Error('Split RC: a frame takes a transport or a fused trace, not both');
        if (this.fusedTrace) {
            if (!input.fusedTrace) {
                throw new Error('Split RC: this solver was made for a fused trace (fusedTrace: true), so its frames need a fusedTrace, not a transport');
            }
            return { fused: input.fusedTrace };
        }
        if (!input.transport) {
            throw new Error('Split RC: this solver was made for a transport (fusedTrace off), so its frames need a transport, not a fused trace');
        }
        return { transport: input.transport };
    }

    /**
     * The frame's surface light pass, checked against how the solver was
     * made: given (or null, for a frame the source has no answer in) exactly
     * when the bounce comes from another technique.
     */
    private surfaceLightOf(input: SplitRcFrameInput): SplitRcSurfaceLight | null {
        if (isHostPassBounceSource(this.bounceSource)) {
            if (input.surfaceLight === undefined) {
                throw new Error(`Split RC: this solver takes its bounce from another source (bounceSource '${String(this.bounceSource)}'), so its frames need a surfaceLight pass (or null)`);
            }
            return input.surfaceLight;
        }
        if (input.surfaceLight) throw new Error("Split RC: a surfaceLight pass is for a solver made with bounceSource 'world-cache' or 'network' and the second bounce on");
        return null;
    }

    /** Forgets every probe and its light. The next {@link encode} is frame 1 again. */
    reset(): void {
        this.probes.reset();
        this.hitGrid?.reset();
        this.tracedScreen = null;
    }

    /** How full each cascade was in the last frame encoded. Call it after that frame's encoder is submitted. */
    readStats(): Promise<SplitRcProbeStats> {
        return this.probes.readStats();
    }

    dispose(): void {
        this.hitGrid?.dispose();
        this.bounce?.dispose();
        this.shading.dispose();
        this.merge.dispose();
        this.deposits.dispose();
        this.rays.dispose();
        this.probes.dispose();
    }
}

/** An object without its undefined properties, so they don't override defaults when spread. */
function definedOnly<T extends object>(values: T): Partial<T> {
    return Object.fromEntries(Object.entries(values).filter(([, value]) => value !== undefined)) as Partial<T>;
}
