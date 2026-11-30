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
import type { Vec3 } from './directions.ts';
import { binSumsBytes, binSumsRanges, binSumsSmallestBindingBytes, SplitRcDeposits } from './deposits.ts';
import { NO_SPLIT_RC_CHANGES, type SplitRcChanges, type SplitRcHistorySettings } from './history.ts';
import { splitRcLayout } from './layout.ts';
import { SplitRcMerge } from './merge.ts';
import { SplitRcProbes, type SplitRcProbeStats, type SplitRcScreen } from './probes.ts';
import { SplitRcRays } from './rays.ts';
import { resolveSplitRcSettings, type SplitRcSettings } from './settings.ts';
import { prefixedTimer, SPLIT_RC_TIMER_PREFIX, type GpuTimerScope } from './timing.ts';
import { SplitRcShading } from './shading.ts';
import type { SplitRcFusedTrace, SplitRcTransport } from './transport.ts';
import { MERGED_BYTES } from './wgsl/merge.ts';
import { probeStorageLayout } from './wgsl/probes.ts';
import { IRRADIANCE_TEXEL_BYTES } from './wgsl/shading.ts';

/** Every setting of the solver. All are optional; the defaults are the paper's. */
export interface SplitRcOptions extends Partial<SplitRcSettings>, Partial<SplitRcHistorySettings> {
    /**
     * Pixels along each side of the block of pixels that traces one ray a
     * frame. 1, the default, is the paper's one ray a pixel.
     */
    rayStride?: number;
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
     * makes too, when the probe tables are rebuilt. Off by default. The
     * tables hold the same probes either way; on trades a second read of the
     * screen a pixel for fewer atomic inserts, and which is faster is for a
     * GPU timing to say (`SplitRcProbeOptions.skipRepeatedRequests` in
     * `probes.ts`).
     */
    skipRepeatedRequests?: boolean;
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
     * size and of format `SHADED_FORMAT`, with the `STORAGE_BINDING` usage.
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
     * Where the scene changed this frame, for a solver made with
     * `changeKeptRays` (`history.ts`): the directions whose span crosses a
     * box, or every direction with `everywhere`, keep at most that many rays
     * of their history. Up to `SPLIT_RC_MAX_CHANGE_BOXES` (8) boxes go to the
     * GPU as they are; more are merged into 8 on the CPU
     * (`fitChangeBoxes()` in `probes.ts`), none dropped. Ignored by a solver
     * made without `changeKeptRays`. None when left out.
     */
    changes?: SplitRcChanges;
};

/** Bytes of GPU memory the solver holds, by what holds them. */
export interface SplitRcMemory {
    /** The probe tables and records. */
    probes: number;
    /** The rays, their per-probe counts, and the lanes' records with the rays' results. Grows with the screen. */
    rays: number;
    /** Every direction's sums over the frames: the largest part. */
    history: number;
    /** What the merge stores. */
    merged: number;
    /** The irradiance maps. */
    irradiance: number;
    total: number;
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
    return Math.max(probeStorageLayout(layout).words * 4, binSumsBytes(layout), layout.mergedValues * MERGED_BYTES, layout.irradianceTexels * IRRADIANCE_TEXEL_BYTES);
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
    return Math.max(probeStorageLayout(layout).words * 4, binSumsSmallestBindingBytes(layout), layout.mergedValues * MERGED_BYTES, layout.irradianceTexels * IRRADIANCE_TEXEL_BYTES);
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
        /** Null with the second bounce off. */
        readonly bounce: SplitRcBounce | null,
        /** Whether it was made for a fused trace (`SplitRcOptions.fusedTrace`). */
        readonly fusedTrace: boolean,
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
        const { rayStride, decay, heldRays, changeKeptRays, secondBounce = false, fusedTrace = false, skipRepeatedRequests = false, ...settings } = options;
        // A later stage may refuse (most likely a device limit): the earlier stages' buffers must not be left behind.
        const made: { dispose(): void }[] = [];
        const keep = <T extends { dispose(): void }>(stage: T): T => {
            made.push(stage);
            return stage;
        };
        try {
            const probes = keep(await SplitRcProbes.create(device, definedOnly(settings), { skipRepeatedRequests }));
            const rays = keep(await SplitRcRays.create(device, probes, { rayStride, placement: fusedTrace ? 'in-lanes' : 'own-buffer' }));
            const deposits = keep(await SplitRcDeposits.create(device, probes, rays, definedOnly({ decay, heldRays, changeKeptRays }), { fusedTrace }));
            const merge = keep(await SplitRcMerge.create(device, probes, deposits));
            const shading = keep(await SplitRcShading.create(device, probes, merge));
            const bounce = secondBounce ? keep(await SplitRcBounce.create(device, probes, rays, merge, { fusedTrace })) : null;
            return new SplitRadianceCascades(probes.settings, deposits.history, probes, rays, deposits, merge, shading, bounce, fusedTrace);
        } catch (error) {
            for (const stage of made) stage.dispose();
            throw error;
        }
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
        const timer = prefixedTimer(input.timer, SPLIT_RC_TIMER_PREFIX);
        // The rays from last frame's hits run the same passes as the rays from the pixels: told apart by name.
        const hitsTimer = prefixedTimer(timer, 'hits/');
        // The ray buffers hold last frame's hits only if that frame was for a screen of this size:
        // a new size replaces the buffers, and a first frame or a reset leaves nothing to bounce off.
        const hasLastHits = bounce !== null && this.tracedScreen?.width === screen.width && this.tracedScreen.height === screen.height;

        // Without the response to changes the frame's constants say none, so the ageing does what it always did.
        const changes = this.history.changeKeptRays !== null ? (input.changes ?? NO_SPLIT_RC_CHANGES) : NO_SPLIT_RC_CHANGES;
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
            bounce?.addLight(encoder, timer);
            this.deposits.deposit(encoder, screen, timer);
        }
        this.tracedScreen = { width: screen.width, height: screen.height };
        this.merge.merge(encoder, timer);
        this.shading.shade(encoder, screen, shaded, timer);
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

    /** Forgets every probe and its light. The next {@link encode} is frame 1 again. */
    reset(): void {
        this.probes.reset();
        this.tracedScreen = null;
    }

    /** How full each cascade was in the last frame encoded. Call it after that frame's encoder is submitted. */
    readStats(): Promise<SplitRcProbeStats> {
        return this.probes.readStats();
    }

    dispose(): void {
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
