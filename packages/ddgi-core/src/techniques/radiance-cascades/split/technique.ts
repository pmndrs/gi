/**
 * Split Radiance Cascades as a technique on the GI platform
 * (`platform/contract/technique.ts`).
 *
 * The solver (`SplitRadianceCascades`, `solver.ts`) is unchanged. This wraps
 * it: the platform's tracer, sky, lights and textured hit shading trace its
 * rays (`platform-transport.ts`), the host's depth becomes the world
 * positions it reads (`positions.ts`), and its irradiance is handed to
 * renderers through a shading module (`technique-shading.ts`).
 *
 * Split RC is a screen-space technique: its probes are where the screen
 * shows a surface, so its whole frame needs this frame's depth and normals.
 * It runs in `encodeScreen`, which the host calls after drawing them, and
 * does nothing in `encode`. The radiance cache is the other screen technique
 * and the pattern this follows (NOTES, 2026-11-28).
 *
 * The technique owns two textures beside the solver's buffers: the world
 * positions and the irradiance (`shaded`). The contract forbids reading back
 * within a frame, so `counters` holds only what the CPU knows; the solver's
 * asynchronous `readStats()` is kept for tools.
 *
 * Device limits: at the default settings (32,768 probes) the solver's history
 * is 157 MiB in one buffer, above the 128 MiB a WebGPU device binds by
 * default. Create the device with the platform's `requiredLimits`, which ask
 * for the adapter's maximum, or lower `maxProbes`; otherwise `prepare` throws
 * a `GILimitError` that says what was needed (DECISIONS 2026-11-28).
 */

import type { FrameScreen } from '../../../platform/contract/frame.ts';
import type { DebugView } from '../../../platform/contract/stats.ts';
import type { GITechnique, TechniqueContext, TechniqueFrame, TechniqueRequirements, TechniqueScreenFrame } from '../../../platform/contract/technique.ts';
import { SplitRcPlatformTransport } from './platform-transport.ts';
import { SplitRcPositions } from './positions.ts';
import type { SplitRcProbeStats } from './probes.ts';
import { SplitRadianceCascades, type SplitRcOptions } from './solver.ts';
import { SplitRcShadingModule } from './technique-shading.ts';
import { SHADED_FORMAT } from './wgsl/shading.ts';

/** The technique's id: the platform times its passes as `split-rc/<pass>`, as the solver names them. */
export const SPLIT_RC_TECHNIQUE_ID = 'split-rc';

/** Bytes of a texel of `SHADED_FORMAT` (four 16-bit floats). */
const SHADED_TEXEL_BYTES = 8;

/**
 * The technique's settings: the solver's (`SplitRcOptions`). All take effect
 * at the next `prepare`, since each one shapes the solver's buffers or
 * pipelines. One default differs from the solver's: `secondBounce` is on.
 */
export type SplitRcTechniqueSettings = SplitRcOptions;

/** What `prepare` makes. */
interface Prepared {
    readonly solver: SplitRadianceCascades;
    readonly transport: SplitRcPlatformTransport;
    readonly positions: SplitRcPositions;
}

export class SplitRcTechnique implements GITechnique<SplitRcTechniqueSettings> {
    readonly id = SPLIT_RC_TECHNIQUE_ID;
    /** Rays through the platform's tracer, and the host's depth and normals every frame. */
    readonly requirements: TechniqueRequirements = { queries: ['rays'], screen: true };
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

    constructor(settings: Partial<SplitRcTechniqueSettings> = {}) {
        // The second bounce is on unless the host turns it off (DECISIONS 2026-11-28). The solver's
        // own default stays off, as the paper's and Chandra's is. A technique lights whole scenes:
        // without the bounce a hit sends back only its own emission and the lamps' light it
        // reflects, so what an emitter lights second-hand (a ceiling above a lit floor) stays black.
        this.settings = { secondBounce: true, ...settings };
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
     * kernel and the positions pass. Called again after a change of
     * settings: everything is made anew, and the history starts over.
     *
     * @throws GILimitError when the settings need more than the device
     * allows. At the default settings the history is 157 MiB, above the
     * 128 MiB a WebGPU device binds by default: the device must be created
     * with a higher `maxStorageBufferBindingSize`, which the platform's
     * `requiredLimits` asks for (DECISIONS 2026-11-28).
     */
    async prepare(): Promise<void> {
        const context = this.context;
        if (!context) throw new Error('@pmndrs/gi: attach Split RC (gi.addTechnique) before prepare');
        if (this.disposed) throw new Error('@pmndrs/gi: this Split RC technique was disposed');
        const device = context.device;

        const solver = await SplitRadianceCascades.create(device, this.settings);
        let transport: SplitRcPlatformTransport | null = null;
        try {
            const { cascades } = solver.probes.layout;
            transport = await SplitRcPlatformTransport.create(context, {
                frameConstants: solver.probes.buffers.frame,
                lastCascadeDirections: cascades[cascades.length - 1].bins,
            });
            const positions = await SplitRcPositions.create(device);
            this.release();
            this.prepared = { solver, transport, positions };
            this.shaded = createShaded(device, 1, 1);
        } catch (error) {
            solver.dispose();
            throw error;
        }
    }

    /**
     * No world-space work: the probes follow the screen, so the whole frame
     * runs in `encodeScreen`, where this frame's depth is. No units used.
     */
    encode(encoder: GPUCommandEncoder, frame: TechniqueFrame): number {
        void encoder;
        void frame;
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
        const worldPosition = prepared.positions.encode(encoder, {
            depth: screen.depth,
            reversedDepth: screen.reversedDepth,
            camera,
            width: screen.width,
            height: screen.height,
            timestampWrites: context.timer.computePass(`${SPLIT_RC_TECHNIQUE_ID}/positions`),
        });
        prepared.solver.encode(encoder, {
            screen: { worldPosition, worldNormal: this.normalView(screen), width: screen.width, height: screen.height, normalEncoding: screen.normalEncoding },
            camera: [camera.position[0], camera.position[1], camera.position[2]],
            transport: prepared.transport,
            shaded: shaded.view,
            timer: context.timer,
        });
    }

    /** The solver, for tools and tests; null before `prepare`. */
    get solver(): SplitRadianceCascades | null {
        return this.prepared?.solver ?? null;
    }

    /** The platform transport, for tools that time it; null before `prepare`. */
    get transport(): SplitRcPlatformTransport | null {
        return this.prepared?.transport ?? null;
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
     * How full each cascade was in the latest frame. A readback, for tools:
     * call it after that frame's encoder is submitted.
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
            // One lane a pixel block; with the second bounce, as many lanes again from last frame's hits.
            counters['rays a frame at most'] = grid.lanes * (solver.bounce ? 2 : 1);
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

    /** GPU bytes: the solver's buffers, the world positions and the irradiance texture. */
    get memoryBytes(): number {
        const prepared = this.prepared;
        if (!prepared) return 0;
        const shaded = this.shaded?.texture;
        const shadedBytes = shaded ? shaded.width * shaded.height * SHADED_TEXEL_BYTES : 0;
        return prepared.solver.memory.total + prepared.positions.bytes + shadedBytes;
    }

    /** Forgets every probe and its light; the next frame is the solver's first again. */
    resetHistory(): void {
        this.prepared?.solver.reset();
    }

    dispose(): void {
        this.release();
        this.disposed = true;
    }

    private release(): void {
        const prepared = this.prepared;
        if (prepared) {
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
        if ((screen.normal.usage & GPUTextureUsage.TEXTURE_BINDING) === 0) {
            throw new Error('@pmndrs/gi: Split RC reads FrameScreen.normal in compute, so it needs TEXTURE_BINDING usage');
        }
        const view = screen.normal.createView({ baseMipLevel: 0, mipLevelCount: 1 });
        this.normal = { texture: screen.normal, view };
        return view;
    }
}

/** The irradiance texture: written by the solver, read by the shading module, copied by tests. */
function createShaded(device: GPUDevice, width: number, height: number): { texture: GPUTexture; view: GPUTextureView } {
    const texture = device.createTexture({
        label: `${SPLIT_RC_TECHNIQUE_ID} irradiance`,
        size: [width, height],
        format: SHADED_FORMAT,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    return { texture, view: texture.createView({ baseMipLevel: 0, mipLevelCount: 1 }) };
}
