/**
 * Split Radiance Cascades as a technique on the GI platform
 * (`platform/contract/technique.ts`).
 *
 * This wraps the solver (`SplitRadianceCascades`, `solver.ts`): the
 * platform's tracer, sky, lights and textured hit shading trace its rays,
 * the host's depth becomes the world positions it reads (`positions.ts`),
 * and its irradiance is handed to renderers through a shading module
 * (`technique-shading.ts`).
 *
 * The rays are traced on one of two paths, the same light either way:
 * - **fused** (`platform-fused-trace.ts`): one kernel traces each ray,
 *   shades its hit, adds the bounce's light and adds the ray to its probes'
 *   history. It binds 9 storage buffers with the second bounce and 8
 *   without (the platform's 5 among them);
 * - **separate passes** (`platform-transport.ts`): a trace kernel of 7
 *   storage buffers, then the solver's own passes add the bounce's light and
 *   deposit the rays.
 * `prepare` takes the fused path where the device's
 * `maxStorageBuffersPerShaderStage` allows it, and the separate passes
 * elsewhere; the setting `fusedTrace` forces either. `tracePath` says which.
 *
 * The second bounce's light comes from the cascades' own probes at last
 * frame's hits (`bounceSource: 'cascades'`, the default), or from another
 * technique's surface light (`'world-cache'`, pmndrs/gi#151): the one the
 * host names with `gi.setSurfaceLightSource(splitRc, source)`, read through
 * `TechniqueContext.surfaceLight` (`platform-surface-light.ts`). That needs
 * no second trace, and runs on the separate passes only. Asked for with no
 * source offering a lookup, the technique says so once and runs
 * `'cascades'`; `bounceSource` says which it prepared.
 *
 * Or, as an experiment, from a small neural network (`'network'`,
 * pmndrs/gi#152, `platform-network-bounce.ts`): `@pathtracer/mlp` learns the
 * irradiance Split RC shades on screen and answers it at the rays' hits. The
 * same separate passes and no second trace. The package is private and not
 * published, so it is loaded at run time only (`mlp-loader.ts`); where it is
 * missing, or the network can't be made on the device, the technique says so
 * once and runs `'cascades'`.
 *
 * Or, as another experiment, from a hash grid of surface irradiance Split RC
 * owns and fills from its own samples (`'hit-grid'`, `hit-grid.ts`): the
 * quantity the network learns, kept per world cell and coarse normal
 * direction. Nothing runs beside Split RC and nothing is loaded; the same
 * separate passes and no second trace, and one buffer more (the grid).
 *
 * Split RC is a screen-space technique: its probes are where the screen
 * shows a surface, so its whole frame needs this frame's depth and normals.
 * It runs in `encodeScreen`, which the host calls after drawing them, and
 * does nothing in `encode`. The radiance cache is the other screen technique
 * and the pattern this follows (NOTES, 2026-11-28).
 *
 * After each `prepare` it traces nothing until the platform's mesh trees are
 * built (`waitingForTrees`): a frame traced before then misses the scene and
 * would leave sky in the history for dozens of frames.
 *
 * The scene's changes shorten the history where they are (the setting
 * `changeKeptRays`, 1 here, null for no response; the solver's own default
 * is null), and with the bounce from the hit grid its cells too
 * (`hitGrid.changeKeptSamples`, 1 by default): `encode`, where the platform hands
 * them over, feeds them to a `ChangeEventTracker`, and `encodeScreen` hands
 * the solver the events that arm this frame (once at a change's start,
 * every 8 frames while it goes on, once when it stops).
 *
 * The technique owns two textures beside the solver's buffers: the world
 * positions and the irradiance (`shaded`). The contract forbids reading back
 * within a frame, so `counters` holds only what the CPU knows; the solver's
 * asynchronous `readStats()` is kept for tools.
 *
 * Device limits: at the default settings (32,768 probes) the solver's history
 * is 157 MiB in one buffer, above the 128 MiB a WebGPU device binds at once
 * by default but under the 256 MiB it allows a buffer. On a device made with
 * the platform's `requiredLimits`, which ask for the adapter's maximum, the
 * buffer is one binding. On one that binds less it is two ranges of the same
 * buffer (DECISIONS 2026-11-30), so the default settings run on default
 * limits. The technique declares what its settings need in its
 * `requirements` (the largest binding and the largest buffer), so a host can
 * read them from `gi.limitNeeds` before making the device. The
 * fused path needs `maxStorageBuffersPerShaderStage` of 9 with the second
 * bounce, one over WebGPU's default of 8 (DECISIONS 2026-11-29), and one
 * more where the history is two ranges: a device made with `requiredLimits`
 * gets the adapter's maximum (10 on Apple silicon); on one with default
 * limits and the default settings the technique takes the separate passes.
 */

import { ChangeEventTracker } from '@pmndrs/gi-core/platform/contract/change-events';
import type { FrameScreen } from '@pmndrs/gi-core/platform/contract/frame';
import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import type { RequiredLimits } from '@pmndrs/gi-core/platform/contract/platform';
import type { DebugView } from '@pmndrs/gi-core/platform/contract/stats';
import type { SurfaceLightLookup } from '@pmndrs/gi-core/platform/contract/surface-light';
import type { GITechnique, TechniqueContext, TechniqueFrame, TechniqueRequirements, TechniqueScreenFrame } from '@pmndrs/gi-core/platform/contract/technique';
import { loadMlp } from './mlp-loader.ts';
import { createSplitRcNetworkEngine, splitRcNetworkBox, SplitRcPlatformNetworkBounce, type SplitRcNetworkEngine, type SplitRcNetworkLoss } from './platform-network-bounce.ts';
import { SplitRcPlatformFusedTrace } from './platform-fused-trace.ts';
import { SplitRcPlatformSurfaceLight } from './platform-surface-light.ts';
import { SplitRcPlatformTransport } from './platform-transport.ts';
import { SplitRcPositions } from './positions.ts';
import { fitChangeBoxes, type SplitRcProbeStats } from './probes.ts';
import {
    isSeparatePassBounceSource,
    SplitRadianceCascades,
    splitRcHistoryCutBin,
    splitRcLargestBindingBytes,
    splitRcLargestBufferBytes,
    splitRcSettingsOf,
    type SplitRcBounceSource,
    type SplitRcOptions,
} from './solver.ts';
import { SplitRcShadingModule } from './technique-shading.ts';
import type { SplitRcChanges } from './history.ts';
import { SPLIT_RC_MAX_CHANGE_BOXES } from './wgsl/probes.ts';
import { checkHitSamples } from './wgsl/hit-samples.ts';
import { prefixedTimer, SPLIT_RC_TIMER_PREFIX } from './timing.ts';
import { SHADED_FORMAT } from './wgsl/shading.ts';
import { GPU_TEXTURE_USAGE } from './gpu-constants.ts';

/** The technique's id: the platform times its passes as `split-rc/<pass>`, as the solver names them. */
export const SPLIT_RC_TECHNIQUE_ID = 'split-rc';

/** Bytes of a texel of `SHADED_FORMAT` (four 16-bit floats). */
const SHADED_TEXEL_BYTES = 8;

/**
 * The technique's settings: the solver's (`SplitRcOptions`). All take effect
 * at the next `prepare`, since each one shapes the solver's buffers or
 * pipelines. Two defaults differ from the solver's: `secondBounce` is on, and
 * `changeKeptRays` is 1 (the history is shortened where the scene changed).
 * `fusedTrace` means something a little different here: left out, the
 * technique picks the path the device allows (see the file's comment); true
 * or false forces the fused kernel or the separate passes, except that the
 * bounce from another source (`bounceSource: 'world-cache'`, `'network'` or
 * `'hit-grid'`) always takes the separate passes. One setting is the technique's own:
 * `networkBounds`.
 */
export interface SplitRcTechniqueSettings extends SplitRcOptions {
    /**
     * With `bounceSource: 'network'`: the box the network's position input
     * spans (a host that knows its scene's bounds passes them; positions
     * outside are clamped to it). Left out or null: a cube 64 m each way
     * around the world's origin (`SPLIT_RC_NETWORK_SETTINGS.boundsHalfSize`),
     * as the radiance cache's tail's default box is.
     */
    networkBounds?: Aabb | null;
    /** Use a rolling local response for moving emitters. A switch still uses changeKeptRays. */
    motionKeptRays?: number;
}

export type { SplitRcBounceSource };

/** How a technique traces its rays: one fused kernel, or the trace kernel and the solver's separate passes. */
export type SplitRcTracePath = 'fused' | 'separate';

/** What traces the rays: one of the two paths. */
type PreparedTracer = { readonly path: 'fused'; readonly fused: SplitRcPlatformFusedTrace } | { readonly path: 'separate'; readonly transport: SplitRcPlatformTransport };

/** What `prepare` makes. */
interface Prepared {
    readonly solver: SplitRadianceCascades;
    readonly tracer: PreparedTracer;
    readonly positions: SplitRcPositions;
    /**
     * The pass that adds the surface light source's light, with the bounce
     * source `'world-cache'`; null otherwise (the hit grid's passes are the
     * solver's own). Replaced when the context's
     * lookup changes (`surfaceLightFor`).
     */
    surfaceLight: SplitRcPlatformSurfaceLight | null;
    /** The network bounce, with the bounce source `'network'`; null otherwise. */
    readonly network: SplitRcPlatformNetworkBounce | null;
}

export class SplitRcTechnique implements GITechnique<SplitRcTechniqueSettings> {
    readonly id = SPLIT_RC_TECHNIQUE_ID;
    /**
     * Rays through the platform's tracer, the host's depth and normals every
     * frame, and a device that can hold the solver's largest buffer and
     * bind its largest binding at the current settings (`gi.limitNeeds`
     * reports both; 157 MiB and 79 MiB at the defaults, which a device with
     * default limits allows: the history is two ranges of one buffer there).
     *
     * No storage-buffer count is declared: every pass fits WebGPU's default
     * of 8 on the separate passes, and the fused kernel's 9 is taken only
     * where the device allows it (DECISIONS 2026-11-29). A declared 9 would
     * make `prepare` throw on a device where the technique runs.
     *
     * With the bounce from another technique (`bounceSource: 'world-cache'`),
     * the limits also hold the surface light lookup's (`limits`, the largest
     * binding of the source's buffers), once a source offers one: the pass
     * that reads it binds them. The source's own `prepare` has checked the
     * device for them already.
     *
     * Read again at every use, since the settings may change before the next
     * `prepare`.
     */
    get requirements(): TechniqueRequirements {
        // The history is one buffer but may be bound as two ranges, so a binding needs less than the buffer (pmndrs/gi#62).
        const own: RequiredLimits = { maxStorageBufferBindingSize: splitRcLargestBindingBytes(this.settings), maxBufferSize: splitRcLargestBufferBytes(this.settings) };
        // With the bounce from another technique, the pass that reads its lookup binds the lookup's buffers too.
        const lookup = this.wantsWorldCache ? this.context?.surfaceLight : null;
        return { queries: ['rays'], screen: true, limits: lookup ? largestOfEach(own, lookup.limits) : own };
    }
    readonly settings: SplitRcTechniqueSettings;
    /** Reads the irradiance texture by screen position. */
    readonly shading: SplitRcShadingModule;
    readonly debugViews: readonly DebugView[] = [];
    /** No units: Split RC spends nothing of the platform's world-space budget. */
    readonly msPerUnit: number | undefined = undefined;

    private context: TechniqueContext | null = null;
    private prepared: Prepared | null = null;
    /** The irradiance the solver writes and the shading module reads: 1 × 1 with no light until the first screen. */
    private shaded: { texture: GPUTexture; view: GPUTextureView } | null = null;
    /**
     * The irradiance texture the latest screen replaced (the first screen's
     * size, or a resize), destroyed at the next screen rather than at once.
     * A renderer learns of the new texture only when it next reads the
     * shading module's `texture()`, and may draw with the old one until then:
     * the three adapter rebinds at its next update, which can run inside the
     * next render (`updateOnRender`). That render is submitted before the
     * next screen, as the texture store retires its replaced arrays
     * (texture-store.ts).
     */
    private retiredShaded: GPUTexture | null = null;
    /** A view of the host's normals, made again only when the host hands over another texture. */
    private normal: { texture: GPUTexture; view: GPUTextureView } | null = null;
    private disposed = false;
    /**
     * Whether the scene's mesh trees were not all built when this technique
     * last looked: set by `prepare`, cleared for good at the first screen
     * that finds them built (see `encodeScreen`).
     */
    private treesPending = true;
    /**
     * The scene's changes as events (platform contract), for the history's
     * response to them (`changeKeptRays`) and the hit grid's
     * (`hitGrid.changeKeptSamples`). Fed in `encode`, where the
     * platform hands over the frame's changes (the screen stage gets none),
     * read in `encodeScreen`. At most `SPLIT_RC_MAX_CHANGE_BOXES` events with
     * a box, the most the solver's frame constants hold: past that the
     * tracker merges the two whose union grows least.
     */
    private readonly changeEvents = new ChangeEventTracker({ maxEvents: SPLIT_RC_MAX_CHANGE_BOXES });
    private movingBoxes: Aabb[] = [];
    private motionKeptRays?: number;
    /** The last lookup a rebuild of the surface light pass was started for between frames (`surfaceLightFor`). */
    private rebuiltFor: SurfaceLightLookup | null = null;
    /** The warnings given, each said once by this technique whatever the host's `warn` does with repeats. */
    private readonly warned = new Set<string>();

    constructor(settings: Partial<SplitRcTechniqueSettings> = {}) {
        // The second bounce is on unless the host turns it off (DECISIONS 2026-11-28). The solver's
        // own default stays off, as the paper's and Chandra's is. A technique lights whole scenes:
        // without the bounce a hit sends back only its own emission and the lamps' light it
        // reflects, so what an emitter lights second-hand (a ceiling above a lit floor) stays black.
        //
        // The response to scene changes is on too, keeping one ray's worth of old light (Dennis,
        // DECISIONS 2026-11-30): after a lamp or door step two-room has 12% of the old light left
        // after 100 frames where it had 36%, and a still scene is unchanged. The solver's default
        // stays without it, as the paper has no such step; `changeKeptRays: null` turns it off here.
        // The hit grid's response (`hitGrid.changeKeptSamples`, one sample kept) is the grid's own
        // default, the solver's too (DECISIONS 2026-12-09); `hitGrid: { changeKeptSamples: null }`
        // turns it off.
        this.settings = { secondBounce: true, changeKeptRays: 1, ...settings };
        this.shading = new SplitRcShadingModule(SPLIT_RC_TECHNIQUE_ID, () => {
            if (!this.shaded) throw new Error('@pmndrs/gi: Split RC has no irradiance texture before prepare');
            return this.shaded.texture;
        });
    }

    attach(context: TechniqueContext): void {
        this.context = context;
    }

    /**
     * Makes the solver at the current settings and compiles the trace
     * kernel, fused or not (see the file's comment), and the positions
     * pass. Called again after a change of settings: everything is made
     * anew, and the history starts over.
     *
     * @throws GILimitError when the settings need more than the device
     * allows (the default settings fit a device with default limits, the
     * history bound as two ranges there). With `fusedTrace`
     * forced on, also when the device allows fewer storage buffers a stage
     * than the fused kernel binds.
     */
    async prepare(): Promise<void> {
        const context = this.context;
        if (!context) throw new Error('@pmndrs/gi: attach Split RC (gi.addTechnique) before prepare');
        if (this.disposed) throw new Error('@pmndrs/gi: this Split RC technique was disposed');
        const device = context.device;

        const secondBounce = this.settings.secondBounce ?? false;
        // Checked before the network is compiled for it: a count it can't take is the host's mistake, not a reason to fall back.
        checkHitSamples(this.settings.hitSamples ?? 0);
        // The source's lookup as its own prepare left it: the platform prepares a surface light source first.
        const lookup = context.surfaceLight;
        // The network is made first, so a missing package or a device that can't hold it falls back to
        // the cascades' own bounce before the solver is made for the network.
        const networkEngine = this.wantsNetwork ? await this.networkEngine(context) : null;
        const bounceSource = this.preparedBounceSource(context, lookup, networkEngine);
        // Where the device binds less than the history's size at once, the fused kernel binds one buffer more.
        const historyCutBin = splitRcHistoryCutBin(this.settings, device.limits.maxStorageBufferBindingSize);
        // The bounce from another source runs on the separate passes only. The fused kernel binds 9
        // storage buffers already with the cascades' own bounce (10 where the history is two ranges),
        // and the radiance cache's lookup would add 2 more, past the Mac's 10 (PLAN, "Another source
        // for the bounce"); the pass that adds the source's light binds 3 of Split RC's and the lookup's.
        // The network's inference is a pass of the engine's own, reading the rays' buffers; the hit
        // grid's look-up is a pass of the solver's, binding 4.
        const fusedTrace = isSeparatePassBounceSource(bounceSource)
            ? false
            : (this.settings.fusedTrace ?? SplitRcPlatformFusedTrace.fits(context, secondBounce, historyCutBin));
        // `networkBounds` is the technique's alone: the solver doesn't see it.
        const { networkBounds: _networkBounds, motionKeptRays, ...solverSettings } = this.settings;
        if (motionKeptRays !== undefined && (!Number.isFinite(motionKeptRays) || motionKeptRays < 0))
            throw new RangeError('Split RC motionKeptRays must be finite and nonnegative');
        this.motionKeptRays = motionKeptRays;
        let solver: SplitRadianceCascades;
        try {
            solver = await SplitRadianceCascades.create(device, { ...solverSettings, bounceSource, fusedTrace });
        } catch (error) {
            networkEngine?.engine.destroy();
            throw error;
        }
        let fused: SplitRcPlatformFusedTrace | null = null;
        try {
            let tracer: PreparedTracer;
            if (fusedTrace) {
                fused = await SplitRcPlatformFusedTrace.create(context, solver);
                tracer = { path: 'fused', fused };
            } else {
                const { cascades } = solver.probes.layout;
                const transport = await SplitRcPlatformTransport.create(context, {
                    frameConstants: solver.probes.buffers.frame,
                    lastCascadeDirections: cascades[cascades.length - 1].bins,
                });
                tracer = { path: 'separate', transport };
            }
            const surfaceLight = bounceSource === 'world-cache' && lookup ? await SplitRcPlatformSurfaceLight.create(context, solver, lookup) : null;
            const network = bounceSource === 'network' && networkEngine ? new SplitRcPlatformNetworkBounce(device, networkEngine, solver) : null;
            const positions = await SplitRcPositions.create(device);
            this.release();
            this.prepared = { solver, tracer, positions, surfaceLight, network };
            this.rebuiltFor = null;
            this.shaded = createShaded(device, 1, 1);
            // A new solver starts its history empty, so it waits for the trees again (`encodeScreen`),
            // and the changes heard so far concern a history that is gone.
            this.treesPending = true;
            this.changeEvents.clear();
            this.movingBoxes = [];
        } catch (error) {
            fused?.dispose();
            solver.dispose();
            networkEngine?.engine.destroy();
            throw error;
        }
    }

    private warnOnce(context: TechniqueContext, message: string): void {
        if (this.warned.has(message)) return;
        this.warned.add(message);
        context.warn(message);
    }

    /** Whether the settings ask for the bounce from another technique: the second bounce on, and `bounceSource: 'world-cache'`. */
    private get wantsWorldCache(): boolean {
        return (this.settings.secondBounce ?? false) && this.settings.bounceSource === 'world-cache';
    }

    /** Whether the settings ask for the bounce from the network: the second bounce on, and `bounceSource: 'network'`. */
    private get wantsNetwork(): boolean {
        return (this.settings.secondBounce ?? false) && this.settings.bounceSource === 'network';
    }

    /** Whether the settings ask for the bounce from Split RC's own hit grid: the second bounce on, and `bounceSource: 'hit-grid'`. */
    private get wantsHitGrid(): boolean {
        return (this.settings.secondBounce ?? false) && this.settings.bounceSource === 'hit-grid';
    }

    /**
     * Loads `@pathtracer/mlp` and makes the network, or says once in plain
     * words why it can't (the package missing, at another commit than its
     * pin, or the network too big for the device) and returns null, so
     * `prepare` runs the cascades' own bounce.
     */
    private async networkEngine(context: TechniqueContext): Promise<SplitRcNetworkEngine | null> {
        try {
            const mlp = await loadMlp();
            // The training hooks read the solver's training rays, so they are compiled for their count.
            return await createSplitRcNetworkEngine(context.device, mlp, splitRcNetworkBox(this.settings.networkBounds), undefined, this.settings.hitSamples ?? 0, splitRcSettingsOf(this.settings));
        } catch (error) {
            const reason = error instanceof Error ? error.message : String(error);
            this.warnOnce(
                context,
                "@pmndrs/gi: Split RC was asked to take its bounce from a small neural network (bounceSource 'network', an experiment), but the network could not be made: " +
                    `${reason} It needs the private package @pathtracer/mlp, which is not published. Split RC traces its own bounce instead (bounceSource 'cascades').`,
            );
            return null;
        }
    }

    /**
     * The bounce source `prepare` makes the solver with: the settings', but
     * `'cascades'` when they ask for the world cache and no source offers a
     * lookup, said once in plain words, so the picture never goes without
     * the bounce unsaid; the same for the network when it couldn't be made
     * (`networkEngine` warned). The hit grid needs nothing from outside, so it
     * is always what its settings ask. Also says when `fusedTrace: true` is
     * overruled.
     */
    private preparedBounceSource(context: TechniqueContext, lookup: SurfaceLightLookup | null, networkEngine: SplitRcNetworkEngine | null): SplitRcBounceSource {
        if (this.wantsHitGrid) {
            if (this.settings.fusedTrace === true) {
                this.warnOnce(context, "@pmndrs/gi: Split RC's bounce from its hit grid (bounceSource 'hit-grid') runs on the separate passes only, so fusedTrace: true is ignored");
            }
            return 'hit-grid';
        }
        if (this.wantsNetwork) {
            if (!networkEngine) return 'cascades';
            if (this.settings.fusedTrace === true) {
                this.warnOnce(context, "@pmndrs/gi: Split RC's bounce from the network (bounceSource 'network') runs on the separate passes only, so fusedTrace: true is ignored");
            }
            return 'network';
        }
        if (!this.wantsWorldCache) return 'cascades';
        if (!lookup) {
            this.warnOnce(
                context,
                "@pmndrs/gi: Split RC was asked to take its bounce from another technique (bounceSource 'world-cache'), but no technique offers it one: " +
                    'name a source with gi.setSurfaceLightSource(splitRc, source) before prepare (the radiance cache offers one with its hash grid and useMultibounce on). ' +
                    "Until then Split RC traces its own bounce (bounceSource 'cascades').",
            );
            return 'cascades';
        }
        if (this.settings.fusedTrace === true) {
            this.warnOnce(context, "@pmndrs/gi: Split RC's bounce from another technique (bounceSource 'world-cache') runs on the separate passes only, so fusedTrace: true is ignored");
        }
        return 'world-cache';
    }

    /**
     * The frame's pass that adds the source's light, for a solver made with
     * the bounce source `'world-cache'`; undefined for any other.
     *
     * The source makes a new lookup at each of its own `prepare`s, and the
     * host may name another source. Within the platform's `prepare` this
     * technique is prepared after its source and builds the pass for the new
     * lookup there; a lookup that changes between frames (another source
     * named after `prepare`, or the source prepared alone) is found here: the
     * pass is built again in the background, and until it is ready, or for
     * good if the context has no lookup any more, the frames get no bounce,
     * which is said once.
     */
    private surfaceLightFor(context: TechniqueContext, prepared: Prepared): SplitRcPlatformSurfaceLight | SplitRcPlatformNetworkBounce | null | undefined {
        // The network's pass is made with the solver and never changes; it adds nothing until its gate opens.
        if (prepared.solver.bounceSource === 'network') return prepared.network;
        if (prepared.solver.bounceSource !== 'world-cache') return undefined;
        const lookup = context.surfaceLight;
        const current = prepared.surfaceLight;
        if (current && current.lookup === lookup) return current;
        if (!lookup) {
            this.warnOnce(
                context,
                "@pmndrs/gi: Split RC's surface light source no longer offers a lookup, so Split RC adds no bounce from now on; " +
                    "prepare again and it traces its own bounce (bounceSource 'cascades') or reads the new source's.",
            );
            return null;
        }
        // Once per lookup: a build that failed is not tried again every frame.
        if (this.rebuiltFor !== lookup) {
            this.rebuiltFor = lookup;
            this.warnOnce(context, "@pmndrs/gi: Split RC's surface light source changed between frames: Split RC rebuilds the pass that reads it, and adds no bounce for the frames that takes");
            SplitRcPlatformSurfaceLight.create(context, prepared.solver, lookup).then(
                (pass) => {
                    // Kept only if nothing replaced the solver or the lookup meanwhile.
                    if (this.prepared === prepared && context.surfaceLight === lookup) prepared.surfaceLight = pass;
                },
                (error: unknown) => {
                    this.warnOnce(context, `@pmndrs/gi: Split RC could not build the pass that reads its new surface light source, so it adds no bounce: ${error instanceof Error ? error.message : String(error)}`);
                },
            );
        }
        return null;
    }

    /**
     * No world-space work: the probes follow the screen, so the whole frame
     * runs in `encodeScreen`, where this frame's depth is. No units used.
     * With the response to scene changes on, the frame's changes go into the
     * change events for `encodeScreen`, whose frame carries none.
     */
    encode(encoder: GPUCommandEncoder, frame: TechniqueFrame): number {
        void encoder;
        if (this.reactsToChanges) {
            const changes = frame.changes;
            this.movingBoxes = [];
            if (this.motionKeptRays === undefined) this.changeEvents.update(frame.frame, changes);
            else {
                // A long swept box includes every surface the light passed.
                // The current pair of bounds already covers its old and new positions.
                const regions = changes.regions.filter((region) => {
                    if (!region.emits || region.moved === undefined) return true;
                    this.movingBoxes.push(region.bounds);
                    // Keep the greedy pair search bounded on particle-heavy scenes.
                    if (this.movingBoxes.length === 2 * SPLIT_RC_MAX_CHANGE_BOXES) this.movingBoxes = fitChangeBoxes(this.movingBoxes, SPLIT_RC_MAX_CHANGE_BOXES);
                    return false;
                });
                this.changeEvents.update(frame.frame, { global: changes.global, regions });
            }
        }
        return 0;
    }

    /**
     * The whole frame: the textures follow the screen's size, the world
     * positions are rebuilt from the host's depth, and the solver runs with
     * the platform's tracer and timer. Afterwards the shading module's
     * texture holds every pixel's irradiance.
     */
    encodeScreen(encoder: GPUCommandEncoder, frame: TechniqueScreenFrame): void {
        const context = this.context;
        const prepared = this.prepared;
        // Checked first: a disposed technique has nothing prepared, and "prepare first" would send the host to a prepare that throws.
        if (this.disposed) throw new Error('@pmndrs/gi: this Split RC technique was disposed');
        if (!context || !prepared) throw new Error('@pmndrs/gi: prepare Split RC before encodeScreen');
        const { screen, camera } = frame;
        // The renders that could still bind it have been submitted by now (see `retiredShaded`).
        this.retiredShaded?.destroy();
        this.retiredShaded = null;
        const shaded = this.shadedFor(context.device, screen.width, screen.height);
        // Rays miss a mesh that has no tree yet, so a frame traced while the platform still builds the
        // first trees sees mostly sky (or black indoors), and its sums sit in the history for dozens
        // of frames. Until the trees are there the solver does not run, and the irradiance texture,
        // already the screen's size, says no light is known (alpha 0). DDGI waits the same way. Only
        // the first trees after `prepare`: once built, a mesh added later never stops the light.
        //
        // Changes heard while it waits concern a history that is still empty: they are dropped when
        // the wait ends, so the first traced frame does not shorten directions it has just begun.
        if (this.treesPending) {
            if (context.queries.rays.building) return;
            this.treesPending = false;
            this.changeEvents.clear();
            this.movingBoxes = [];
        }
        const worldPosition = prepared.positions.encode(encoder, {
            depth: screen.depth,
            reversedDepth: screen.reversedDepth,
            camera,
            width: screen.width,
            height: screen.height,
            timestampWrites: context.timer.computePass(`${SPLIT_RC_TECHNIQUE_ID}/positions`),
        });
        const tracer = prepared.tracer;
        const surfaceLight = this.surfaceLightFor(context, prepared);
        const worldNormal = this.normalView(screen);
        prepared.solver.encode(encoder, {
            screen: { worldPosition, worldNormal, width: screen.width, height: screen.height, normalEncoding: screen.normalEncoding },
            camera: [camera.position[0], camera.position[1], camera.position[2]],
            ...(tracer.path === 'fused' ? { fusedTrace: tracer.fused } : { transport: tracer.transport }),
            ...(surfaceLight !== undefined ? { surfaceLight } : {}),
            shaded: shaded.view,
            timer: context.timer,
            changes: this.reactsToChanges ? this.armedChanges(frame.frame) : undefined,
        });
        // The network learns from the irradiance just shaded: after the solver's frame.
        prepared.network?.train(encoder, { worldPosition, worldNormal, shaded: shaded.view, timer: prefixedTimer(context.timer, SPLIT_RC_TIMER_PREFIX) });
    }

    /**
     * Whether the prepared solver responds to scene changes (the history's
     * `changeKeptRays` or the hit grid's `changeKeptSamples`): read from the
     * solver, since settings take effect at `prepare`.
     */
    private get reactsToChanges(): boolean {
        return this.prepared?.solver.respondsToChanges ?? false;
    }

    /**
     * The change events that arm at `frame`, as the solver takes them: their
     * boxes, and `everywhere` for an event with no box (the sun, the sky).
     */
    private armedChanges(frame: number): SplitRcChanges {
        const armed = this.changeEvents.armedEvents(frame);
        const boxes = armed.map((event) => event.box).filter((box): box is Aabb => box !== null);
        if (!armed.length && this.movingBoxes.length) return { boxes: this.movingBoxes, everywhere: false, motionKeptRays: this.motionKeptRays };
        return { boxes: boxes.concat(this.movingBoxes), everywhere: boxes.length < armed.length };
    }

    /**
     * Whether the technique is still waiting for the platform's first mesh
     * trees since its last `prepare`, so its screens trace nothing and its
     * irradiance says no light is known. For tools and tests.
     */
    get waitingForTrees(): boolean {
        return this.treesPending;
    }

    /** The solver, for tools and tests; null before `prepare`. */
    get solver(): SplitRadianceCascades | null {
        return this.prepared?.solver ?? null;
    }

    /**
     * Where the prepared solver's second bounce comes from: `'cascades'`,
     * `'world-cache'`, `'network'`, `'hit-grid'`, or null with the second bounce off or
     * before `prepare`. `'cascades'` where the settings asked for
     * `'world-cache'` and no source offered a lookup, or for `'network'` and
     * the network couldn't be made (which `prepare` warned about).
     */
    get bounceSource(): SplitRcBounceSource | null {
        return this.prepared?.solver.bounceSource ?? null;
    }

    /** How `prepare` set the rays to be traced: 'fused' or 'separate' (see the file's comment); null before `prepare`. */
    get tracePath(): SplitRcTracePath | null {
        return this.prepared?.tracer.path ?? null;
    }

    /** The platform transport, for tools that time it; null before `prepare` and on the fused path. */
    get transport(): SplitRcPlatformTransport | null {
        const tracer = this.prepared?.tracer;
        return tracer?.path === 'separate' ? tracer.transport : null;
    }

    /** The fused trace-and-deposit kernel, for tools that drive the solver; null before `prepare` and on the separate passes. */
    get fusedTrace(): SplitRcPlatformFusedTrace | null {
        const tracer = this.prepared?.tracer;
        return tracer?.path === 'fused' ? tracer.fused : null;
    }

    /** The network bounce, for tools: null before `prepare` and with any other bounce source. */
    get network(): SplitRcPlatformNetworkBounce | null {
        return this.prepared?.network ?? null;
    }

    /**
     * The network's last training step's loss, a readback for tools: call it
     * after that frame's encoder is submitted. Null without the network or
     * before its first step.
     */
    readNetworkLoss(): Promise<SplitRcNetworkLoss | null> {
        return this.prepared?.network?.readLoss() ?? Promise.resolve(null);
    }

    /** The latest frame's world positions (`rgba32float`, with `COPY_SRC`); null before the first screen. */
    get worldPositions(): GPUTexture | null {
        return this.prepared?.positions.texture ?? null;
    }

    /** The latest frame's irradiance (`SHADED_FORMAT`, with `COPY_SRC`): what the shading module reads; null before `prepare`. */
    get irradiance(): GPUTexture | null {
        return this.shaded?.texture ?? null;
    }

    /**
     * How full each cascade was in the latest frame and, with the bounce
     * source `'world-cache'` or `'hit-grid'`, how many of its rays' hits the
     * source knew (`surfaceLight`: answered and missed). The hit grid's own
     * counts are `solver.hitGrid.readStats()`. A readback, for tools: call it
     * after that frame's encoder is submitted.
     */
    readStats(): Promise<SplitRcProbeStats> {
        const solver = this.prepared?.solver;
        if (!solver) return Promise.reject(new Error('@pmndrs/gi: Split RC has no solver before prepare'));
        return solver.readStats();
    }

    /** What the CPU knows without a readback: the ray lanes, each cascade's capacity and the screen's size. */
    get counters(): Readonly<Record<string, number>> {
        const solver = this.prepared?.solver;
        if (!solver) return {};
        const counters: Record<string, number> = {};
        const grid = solver.rays.grid;
        if (grid) {
            // One lane a pixel block; with the cascades' own bounce, as many lanes again from last frame's
            // hits. The bounce from another technique traces none of its own; the training rays from hits
            // of the network and the hit grid (`hitSamples`) are traced with the screen's.
            counters['ray stride'] = grid.stride;
            counters['screen ray lanes'] = grid.lanes;
            counters['rays a frame at most'] = grid.lanes * (solver.bounce ? 2 : 1) + solver.rays.hitSamples;
        }
        const network = this.prepared?.network;
        if (network) {
            counters['network training steps'] = network.trainingSteps;
            // Until the warm-up gate opens the network's answers are not used: the bounce adds nothing.
            counters['network bounce on'] = network.gateOpen ? 1 : 0;
            counters['network weights'] = network.weightCount;
            counters['network GPU memory (bytes)'] = network.bytes;
        }
        const hitGrid = solver.hitGrid;
        if (hitGrid) {
            counters['hit grid cells'] = hitGrid.settings.cells;
            counters['hit grid GPU memory (bytes)'] = hitGrid.bytes;
        }
        solver.probes.layout.cascades.forEach(({ capacity }, cascade) => {
            counters[`cascade ${cascade} probes at most`] = capacity;
        });
        const shaded = this.shaded?.texture;
        if (shaded && grid) {
            counters['screen width'] = shaded.width;
            counters['screen height'] = shaded.height;
        }
        return counters;
    }

    /** GPU bytes: the solver's buffers, the world positions, the irradiance texture, the fused kernel's uniform and the network's buffers. */
    get memoryBytes(): number {
        const prepared = this.prepared;
        if (!prepared) return 0;
        const shaded = this.shaded?.texture;
        const shadedBytes = shaded ? shaded.width * shaded.height * SHADED_TEXEL_BYTES : 0;
        const tracerBytes = prepared.tracer.path === 'fused' ? prepared.tracer.fused.bytes : 0;
        const networkBytes = prepared.network?.bytes ?? 0;
        return prepared.solver.memory.total + prepared.positions.bytes + shadedBytes + tracerBytes + networkBytes;
    }

    /**
     * Forgets every probe and its light, and what the network learned; the
     * next frame is the solver's first again. It does not wait for the trees
     * again: built trees stay built.
     */
    resetHistory(): void {
        this.prepared?.solver.reset();
        this.prepared?.network?.reset();
        this.changeEvents.clear();
        this.movingBoxes = [];
    }

    dispose(): void {
        this.release();
        this.disposed = true;
    }

    private release(): void {
        const prepared = this.prepared;
        if (prepared) {
            if (prepared.tracer.path === 'fused') prepared.tracer.fused.dispose();
            prepared.network?.dispose();
            prepared.solver.dispose();
            prepared.positions.dispose();
        }
        this.prepared = null;
        this.shaded?.texture.destroy();
        this.shaded = null;
        this.retiredShaded?.destroy();
        this.retiredShaded = null;
        this.normal = null;
    }

    /** The irradiance texture at the screen's size, made again only when the size changes; the old one is retired (see `retiredShaded`). */
    private shadedFor(device: GPUDevice, width: number, height: number): { texture: GPUTexture; view: GPUTextureView } {
        const current = this.shaded;
        if (current && current.texture.width === width && current.texture.height === height) return current;
        if (current) this.retiredShaded = current.texture;
        this.shaded = createShaded(device, width, height);
        return this.shaded;
    }

    /** A view of the host's normals, kept while the host hands over the same texture (the solver caches its bind group by view). */
    private normalView(screen: FrameScreen): GPUTextureView {
        const current = this.normal;
        if (current && current.texture === screen.normal) return current.view;
        if ((screen.normal.usage & GPU_TEXTURE_USAGE.TEXTURE_BINDING) === 0) {
            throw new Error('@pmndrs/gi: Split RC reads FrameScreen.normal in compute, so it needs TEXTURE_BINDING usage');
        }
        const view = screen.normal.createView({ baseMipLevel: 0, mipLevelCount: 1 });
        this.normal = { texture: screen.normal, view };
        return view;
    }
}

/** Each limit of either, at the larger of the two where both have it. */
function largestOfEach(a: RequiredLimits, b: RequiredLimits): RequiredLimits {
    const merged: RequiredLimits = { ...a };
    for (const [name, value] of Object.entries(b) as [keyof RequiredLimits, number | undefined][]) {
        if (value !== undefined) merged[name] = Math.max(merged[name] ?? 0, value);
    }
    return merged;
}

/** The irradiance texture: written by the solver, read by the shading module, copied by tests. */
function createShaded(device: GPUDevice, width: number, height: number): { texture: GPUTexture; view: GPUTextureView } {
    const texture = device.createTexture({
        label: `${SPLIT_RC_TECHNIQUE_ID} irradiance`,
        size: [width, height],
        format: SHADED_FORMAT,
        usage: GPU_TEXTURE_USAGE.STORAGE_BINDING | GPU_TEXTURE_USAGE.TEXTURE_BINDING | GPU_TEXTURE_USAGE.COPY_SRC,
    });
    return { texture, view: texture.createView({ baseMipLevel: 0, mipLevelCount: 1 }) };
}
