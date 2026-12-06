/**
 * The technique contract: what a GI method implements to plug into the
 * platform. DDGI is the first; voxel, surfel, SDF and cascade techniques are
 * meant to fit the same shape (see docs/api/platform.md for the walk-throughs).
 *
 * Techniques never talk to the host. Everything they know about the scene
 * comes through {@link TechniqueContext}.
 */

import type { GpuComputeUtilities } from './compute';
import type { FrameCamera, FrameScreen, OptionalScreenChannel } from './frame';
import type { ColorRGB } from './math';
import type { QueryKind, SceneQueries } from './queries';
import type { SceneChanges, SceneCopy } from './scene-copy';
import type { BounceSource, HitShading } from './shade';
import type { ShadingModule } from './shading-module';
import type { DebugView } from './stats';
import type { SurfaceLightLookup } from './surface-light';
import type { GpuTimerScope } from './timing';
import type { RequiredLimits } from './platform';
import type { KernelBuilder } from './wgsl';

/**
 * How much a technique needs one optional screen channel:
 * - `true`: it reads the channel and can't run without it; `encodeScreen`
 *   throws when the host's screen lacks it;
 * - `'preferred'`: it reads the channel when the host's screen has it and
 *   runs without it otherwise, with something worse in its place (the radiance
 *   cache's camera motion from depth where there is no velocity). A host that
 *   can render the channel should, so asking this way never makes a host stop
 *   drawing it; one that can't leaves it out, and `encodeScreen` doesn't throw;
 * - `false` (or absent): it doesn't read the channel.
 */
export type ScreenChannelNeed = boolean | 'preferred';

/**
 * The screen channels a technique reads beyond depth and normals. Each costs
 * the host an extra render target, so a technique asks only for what it uses.
 */
export type ScreenChannelRequest = { readonly [Channel in OptionalScreenChannel]?: ScreenChannelNeed };

/** What a technique needs from the platform, checked before `prepare`. */
export interface TechniqueRequirements {
    readonly queries: readonly QueryKind[];
    /**
     * Calls `queries.rays.encodeBatch` (rays and hits in buffers, traced in
     * passes of their own). The platform compiles the batch kernels in
     * `prepare` only when an attached technique says so: they are two more
     * cold compiles of the whole tracer (T1.9a: about 0.3 s each on the RTX
     * 3060), and DDGI traces inline. Without it `encodeBatch` throws; it never
     * compiles on first use.
     */
    readonly rayBatches?: boolean;
    /**
     * Needs {@link FrameScreen} every frame (screen-space techniques): `true`
     * for depth and normals, or the optional channels it reads as well. The
     * host learns the union from `GIPlatform.screenNeeds`, and
     * `encodeScreen` refuses a screen without a channel a technique asked for
     * with `true` (one asked for with `'preferred'` may be missing).
     */
    readonly screen?: boolean | ScreenChannelRequest;
    /**
     * One sentence `encodeScreen`'s error adds when the host's screen lacks a
     * channel this technique asked for with `true`: what the developer can do
     * about it, such as a setting that lets the technique run without it.
     */
    readonly missingScreenChannelHelp?: string;
    /** Needs another technique as a bounce source or fallback. */
    readonly fallback?: boolean;
    /**
     * Device limits the technique's kernels need above WebGPU's defaults,
     * such as `maxStorageBuffersPerShaderStage` for a kernel that binds more
     * than 8 storage buffers. The host learns the largest of each from
     * `GIPlatform.limitNeeds`, and `prepare` throws a `GILimitError` naming
     * the first one the device is below, before compiling anything.
     */
    readonly limits?: RequiredLimits;
}

/** Services the platform gives a technique when it is attached. */
export interface TechniqueContext {
    readonly device: GPUDevice;
    readonly scene: SceneCopy;
    readonly queries: SceneQueries;
    readonly shade: HitShading;
    readonly kernels: KernelBuilder;
    /** GPU utilities: prefix scan, stream compaction, indirect dispatch arguments (RC1.3). */
    readonly compute: GpuComputeUtilities;
    /** Another technique's output, when the host stacked one under this one. */
    readonly fallback: BounceSource | undefined;
    /**
     * The surface light lookup of the technique the host named as this one's
     * surface light source (`GIPlatform.setSurfaceLightSource`), or null:
     * none named, or the one named offers none (`GITechnique.surfaceLight`
     * absent or null; the radiance cache without `useMultibounce`, say).
     * Read when used: it changes when the host names another source or the
     * source is prepared again (see {@link SurfaceLightLookup}).
     */
    readonly surfaceLight: SurfaceLightLookup | null;
    /** Timestamps for this technique's passes; does nothing without `timestamp-query`. */
    readonly timer: GpuTimerScope;
    /** Warnings meant for the developer (shown once per message). */
    warn(message: string): void;
}

/** Per-frame inputs a technique sees. */
export interface TechniqueFrame {
    readonly frame: number;
    readonly deltaTime: number;
    readonly camera: FrameCamera;
    readonly changes: SceneChanges;
    /**
     * Work units this technique may spend this frame (DDGI: probes), already
     * converted from the host's millisecond budget and shared between techniques.
     */
    readonly units: number;
    /**
     * True while the platform measures this technique's cost per unit: a
     * calibration burst, and the frames that confirm it (Budget v2,
     * work-budget.ts). A technique that can skip part of its units when
     * there is nothing to do (DDGI's resting probes, DV-02) uses all of them
     * then, so the measured cost is that of real work; otherwise a still
     * scene would calibrate a batch far too large for the first change.
     * Absent means false.
     */
    readonly calibrating?: boolean;
}

/** What a technique's floor (`GITechnique.minUnitsPerFrame`) depends on. */
export interface WorkFloorRate {
    /** The frame rate the host runs at: `budget.targetFps`, else the rate observed from `deltaTime` (60 until known). */
    readonly framesPerSecond: number;
    /** The batch the host's `gpuMs` buys with the GPU's clocks up (the platform's calibration). */
    readonly calibratedUnits: number;
}

/**
 * Per-frame inputs for the optional screen stage. `frame`, `deltaTime` and
 * `camera` are those of the frame's `encode`, which the host calls before
 * `encodeScreen` (RC2.1): a screen technique reconstructs world positions
 * from `screen.depth` with `camera.projection × camera.view`, so `projection`
 * must be the one the depth was drawn with (WebGPU's 0..1 depth range).
 * `changes` is empty and `units` 0: the budget belongs to `encode`.
 */
export interface TechniqueScreenFrame extends TechniqueFrame {
    readonly screen: FrameScreen;
}

/**
 * A GI technique. `Settings` is a live object: the host changes fields and the
 * technique reads them every frame, with no apply step. Settings that need new
 * GPU resources or pipelines (probe counts, texture sizes) take effect at the
 * next `prepare`.
 */
export interface GITechnique<Settings extends object = object> {
    /** Short stable id: `ddgi`, `voxel`, `surfels`. */
    readonly id: string;
    readonly requirements: TechniqueRequirements;
    readonly settings: Settings;

    /** Called once when added to a platform. Allocate nothing on the GPU yet. */
    attach(context: TechniqueContext): void;
    /**
     * Allocate resources and compile kernels asynchronously. Called by
     * `GIPlatform.prepare`, and again after settings that need new resources.
     */
    prepare(): Promise<void>;
    /**
     * World-space work: record this frame's updates into the host's encoder.
     * No queue submits and no CPU readbacks.
     *
     * May return the units it actually used (at most `frame.units`; DDGI: the
     * probes it updated, which can be fewer when the volume has fewer). The
     * platform measures cost per unit against that, so a budget bigger than
     * the work can't make units look cheaper than they are. Returning nothing
     * means all of `frame.units` were used.
     */
    encode(encoder: GPUCommandEncoder, frame: TechniqueFrame): number | void;
    /**
     * Optional screen-space work, run after the host has rendered its depth and
     * normals and before it shades (see `GIPlatform.encodeScreen`).
     */
    encodeScreen?(encoder: GPUCommandEncoder, frame: TechniqueScreenFrame): void;

    /** The technique's output for renderers and for other techniques' bounces. */
    readonly shading: ShadingModule;
    /**
     * Optional: the technique's surface light lookup, for a technique the
     * host stacks on it with `GIPlatform.setSurfaceLightSource` (pmndrs/gi#151;
     * the radiance cache's hash grid). Null before `prepare`, and whenever
     * the technique can't answer in its current configuration: never a lookup
     * that always says weight 0. Absent means the technique never offers one.
     */
    readonly surfaceLight?: SurfaceLightLookup | null;
    readonly debugViews: readonly DebugView[];
    /** Counters for the latest frame, plain-language names. */
    readonly counters: Readonly<Record<string, number>>;
    /** GPU bytes this technique allocated. */
    readonly memoryBytes: number;
    /**
     * Estimated GPU ms per work unit, from timings when available. The
     * platform uses it to turn the host's ms budget into units.
     */
    readonly msPerUnit: number | undefined;
    /**
     * Optional: the fewest units the technique should get per frame under a
     * millisecond budget, so its work keeps converging on every device
     * (budget v2's floor; DDGI: `minProbesPerFrame`). It wins over the
     * millisecond ceiling; `budget.units` still caps it. Without it there is
     * no floor.
     */
    minUnitsPerFrame?(rate: WorkFloorRate): number;
    /**
     * Optional: true while the technique runs its own start-up work, which
     * ignores the frame's units (DDGI's warm-up: full passes over every
     * probe behind the host's loading screen, docs/internal/design/ddgi.md). The
     * platform then hands it no budget and leaves those frames out of the
     * budget's calibration and cost measurements; the calibration starts at
     * the first frame after it. Absent means never.
     */
    readonly warmingUp?: boolean;

    /**
     * Optional (light groups, T2.5): re-weight light group `group` (a light's
     * `group`, 0..3) by a linear RGB multiplier on top of its lights' own
     * colour and intensity, at once: no update lag, no noise, nothing traced
     * again (DDGI: `settings.lightGroups` must be on). Group membership is
     * scene data; the weights are the technique's.
     */
    setGroupWeight?(group: number, weight: ColorRGB): void;
    /** Optional, with `setGroupWeight`: the same for the sky and emissive surfaces. */
    setEnvironmentWeight?(weight: ColorRGB): void;

    /** Forget accumulated history (a camera cut or a scene swap). */
    resetHistory(): void;
    /** Free what the technique allocated. Never touches host resources. */
    dispose(): void;
}
