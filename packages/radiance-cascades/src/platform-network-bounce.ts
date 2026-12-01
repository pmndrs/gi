/**
 * Split RC's bounce from a small neural network (bounce source `'network'`,
 * pmndrs/gi#152, an experiment): `@pathtracer/mlp`, pmndrs/pathtracer's
 * fully fused network with online training, learns the indirect irradiance
 * Split RC itself shades on screen and answers it at the rays' hits, in
 * place of the cascades' own second-bounce probes and their second trace.
 * The WGSL that reads the questions and writes the answers is in
 * `wgsl/network.ts`, with what is learned and why.
 *
 * Each frame, on the separate passes (as with `'world-cache'`):
 * 1. after the trace of the screen's rays, inference over every ray lane
 *    adds `albedo / π × the network's irradiance` to each hit's radiance
 *    (`encode`, the solver's bounce seam, `SplitRcSurfaceLight`), once the
 *    network has trained past its warm-up gate; before that it adds nothing;
 * 2. after the shading, a few training steps on random screen pixels:
 *    position and normal in, the irradiance just shaded there as the target
 *    (`train`, which the technique calls after the solver's frame).
 * The light a hit gets this frame is in next frame's targets, so bounces add
 * up over frames, as the cascades' own do.
 *
 * With `hitSamples` the solver also traces that many rays a frame from
 * last frame's hits, in a tail of its own ray lanes (`wgsl/hit-samples.ts`):
 * the inference covers them too, and each training step's last records are
 * those rays, so the network also learns surfaces the camera does not see.
 *
 * Buffers: Split RC adds none. The engine's record count is the traced lane
 * count (the screen's lanes and the tail), a word of the ray grid's
 * constants (`SplitRcRays.tracedLaneCount`); for training the engine caps it
 * at the batch. The engine's own buffers (its
 * weights, Adam's state and its training scratch) are the only new ones:
 * `bytes` is their total, about 17 MiB at the compact network in f16 and
 * 33 MiB in f32. Nearly all of that is the training scratch (activations and
 * deltas, `batch × 4 layers × 64` values each), which grows with the batch:
 * the batch is the lever on the memory, not the network's size.
 *
 * The network's settings are the radiance cache's neural tail's defaults
 * (`neural-tail-settings.ts`, the pathtracer's), so the two compare.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import type { MlpShape } from '@pathtracer/mlp';
import { GPU_BUFFER_USAGE, GPU_MAP_MODE } from './gpu-constants.ts';
import type { MlpModule } from './mlp-loader.ts';
import type { SplitRcSettings } from './settings.ts';
import type { SplitRadianceCascades } from './solver.ts';
import type { GpuTimerScope } from './timing.ts';
import type { SplitRcSurfaceLight, SplitRcSurfaceLightJob } from './transport.ts';
import { networkTrainingBatch } from './wgsl/hit-samples.ts';
import { NETWORK_INFER_BINDING, NETWORK_TRAIN_BINDING, splitRcNetworkInferHooksWgsl, splitRcNetworkTrainHooksWgsl, type NetworkBox } from './wgsl/network.ts';

/**
 * The part of `@pathtracer/mlp`'s `MlpEngine` this file uses, as its own
 * shape: Split RC's public types (`SplitRcTechnique.network`) then name
 * nothing of the private package, so the published declarations of
 * `@pmndrs/gi/radiance-cascades` carry none of its types (the package's
 * `MlpEngine` fits this shape).
 */
export interface SplitRcMlpEngine {
    readonly weightCount: number;
    readonly precision: 'f16' | 'f32';
    readonly bufferBytes: number;
    readonly inferLayout: GPUBindGroupLayout;
    readonly trainLayout: GPUBindGroupLayout;
    /** Per-record loss of the last training step (f32 × capacity). */
    readonly loss: GPUBuffer;
    uploadWeights(weights: Float32Array): void;
    encodeTrainStep(encoder: GPUCommandEncoder, counts: GPUBuffer, countWord: number, hooks: GPUBindGroup, timestampWrites?: GPUComputePassTimestampWrites): void;
    encodeInfer(encoder: GPUCommandEncoder, counts: GPUBuffer, countWord: number, hooks: GPUBindGroup, timestampWrites?: GPUComputePassTimestampWrites): void;
    destroy(): void;
}

/** The network's settings: the radiance cache's neural tail's defaults (`DEFAULT_NEURAL_TAIL_SETTINGS`), the ones that apply here. */
export interface SplitRcNetworkSettings {
    /** The network's shape (the package's `MLP_SHAPES`): `compact` is 64 → 3 × 32 → 3, `default` 64 → 5 × 64 → 3. */
    readonly network: 'compact' | 'default';
    /** `auto`: f16 where the device has `shader-f16`, else f32. */
    readonly precision: 'auto' | 'f16' | 'f32';
    /** Triangle-wave bands per position axis (1 to 12; `nrcEncodingWgsl`'s `positionBands`). */
    readonly positionBands: number;
    /**
     * Records per training step at most: the engine's capacity, which sizes
     * its training scratch (the memory's lever). A step takes the smaller of
     * this and the traced ray lanes (the screen's, and the training rays from
     * hits with `hitSamples`; `networkTrainingBatch`).
     */
    readonly batch: number;
    /** Training steps a frame once the gate is open. */
    readonly stepsPerFrame: number;
    /** Training steps a frame while the gate is closed. */
    readonly warmupStepsPerFrame: number;
    /** The gate: the network's answers are added once it has taken this many training steps since it was (re)started. */
    readonly warmupSteps: number;
    /** Adam's learning rate. */
    readonly learningRate: number;
    /** Seed of the network's first weights. */
    readonly seed: number;
    /** Half the side, in metres, of the box the position input spans when the host gives none (`networkBounds`): a cube around the world's origin. */
    readonly boundsHalfSize: number;
}

export const SPLIT_RC_NETWORK_SETTINGS: Readonly<SplitRcNetworkSettings> = Object.freeze({
    network: 'compact',
    precision: 'auto',
    positionBands: 12,
    batch: 16384,
    stepsPerFrame: 2,
    warmupStepsPerFrame: 16,
    warmupSteps: 256,
    learningRate: 0.002,
    seed: 1,
    boundsHalfSize: 64,
});

/** Inference records per call at most: the engine sizes nothing by it, the lane count bounds the work (as the tail's). */
const INFER_CAPACITY = 1 << 26;

/** The box the network's position input spans: the host's bounds, or the default cube around the origin. */
export function splitRcNetworkBox(bounds: Aabb | null | undefined, settings: SplitRcNetworkSettings = SPLIT_RC_NETWORK_SETTINGS): NetworkBox {
    if (bounds) {
        for (let axis = 0; axis < 3; axis++) {
            if (!(bounds.max[axis] > bounds.min[axis])) throw new RangeError('@pmndrs/gi: Split RC networkBounds must have max above min on every axis');
        }
        return { min: [bounds.min[0], bounds.min[1], bounds.min[2]], max: [bounds.max[0], bounds.max[1], bounds.max[2]] };
    }
    const half = settings.boundsHalfSize;
    return { min: [-half, -half, -half], max: [half, half, half] };
}

/**
 * Records per workgroup of the engine's tiled kernels: the pathtracer's
 * default (64 at f16, 48 at f32) or the largest multiple of 16 below it that
 * fits the device's workgroup memory (as the tail picks them).
 */
function tiledRecords(mlp: MlpModule, precision: 'f16' | 'f32', limit: number, bytes: (records: number) => number): number {
    for (let records = mlp.defaultForwardRecords(precision); records >= 16; records -= 16) {
        if (bytes(records) <= limit) return records;
    }
    throw new GILimitError('maxComputeWorkgroupStorageSize', bytes(16), limit);
}

/** Fresh weights: He-initialised layers and a zero output layer (the pathtracer's and the tail's), so a fresh network answers 0. */
function freshWeights(mlp: MlpModule, shape: MlpShape, seed: number): Float32Array {
    const weights = mlp.initWeights(shape, seed);
    weights.fill(0, mlp.layerOffset(shape, shape.hidden));
    return weights;
}

/** The engine with the hooks compiled in, made before the solver so a failure can fall back to the cascades' own bounce. */
export interface SplitRcNetworkEngine {
    readonly engine: SplitRcMlpEngine;
    readonly weights: Float32Array;
    readonly settings: SplitRcNetworkSettings;
    /** The training rays from hits a frame its training hooks were compiled for (`hitSamples`); the solver must trace as many. */
    readonly hitSamples: number;
}

/**
 * Compiles the network with Split RC's hooks and uploads fresh weights.
 *
 * @throws GILimitError when the device's workgroup memory can't hold the
 * network's tiles; Error when a kernel fails to compile.
 */
export async function createSplitRcNetworkEngine(
    device: GPUDevice,
    mlp: MlpModule,
    box: NetworkBox,
    settings: SplitRcNetworkSettings = SPLIT_RC_NETWORK_SETTINGS,
    hitSamples = 0,
    /** The solver's settings: needed with training rays (the training takes their lift back off). */
    splitRc?: SplitRcSettings,
): Promise<SplitRcNetworkEngine> {
    const shape = mlp.MLP_SHAPES[settings.network];
    const precision = settings.precision === 'auto' ? (device.features.has('shader-f16') ? 'f16' : 'f32') : settings.precision;
    const limit = device.limits.maxComputeWorkgroupStorageSize;
    const inferRecords = tiledRecords(mlp, precision, limit, (records) => mlp.inferTiledWorkgroupBytes({ shape, precision }, { records }));
    const forwardRecords = tiledRecords(mlp, precision, limit, (records) => mlp.forwardWorkgroupBytes({ shape, precision }, { records }));
    // The tiled weight gradient stages `chunk` records of deltas and activations (f32 vec4 rows each).
    const rowBytes = Math.max(shape.inputs, shape.width) * 4;
    const gradientChunk = 2 * 32 * rowBytes + 16 <= limit ? 32 : 16;
    const encoding = mlp.nrcEncodingWgsl(settings.positionBands);
    const engine = await mlp.MlpEngine.create(device, {
        shape,
        precision,
        capacity: settings.batch,
        inferCapacity: INFER_CAPACITY,
        infer: 'tiled',
        inferOptions: { records: inferRecords },
        forwardOptions: { records: forwardRecords },
        gradientOptions: { chunk: gradientChunk },
        // The trained weights answer, not an average of them: the tail's choice (the same flicker, less lag).
        useEma: false,
        train: { ...mlp.DEFAULT_TRAIN, learningRate: settings.learningRate },
        trainHooks: splitRcNetworkTrainHooksWgsl({ encoding, box, hitSamples, splitRc }),
        inferHooks: splitRcNetworkInferHooksWgsl({ encoding, box }),
    });
    const weights = freshWeights(mlp, shape, settings.seed);
    engine.uploadWeights(weights);
    return { engine, weights, settings, hitSamples };
}

/** The screen textures one frame's training reads. */
export interface SplitRcNetworkTrainJob {
    /** The world positions the solver read this frame (`SplitRcPositions`). */
    worldPosition: GPUTextureView;
    /** The host's normals, as the solver read them (how they are stored is in the solver's frame constants). */
    worldNormal: GPUTextureView;
    /** The irradiance the solver shaded this frame (`SHADED_FORMAT`). */
    shaded: GPUTextureView;
    timer?: GpuTimerScope;
}

/** What the last training step's records lost, read back for tools. */
export interface SplitRcNetworkLoss {
    /** The engine's relative L2 loss (`|p − t|² / (lum(p)² + 0.01)`), averaged over the step's records; all-zero records count as 0. */
    mean: number;
    /** Records the step took: the smaller of the batch and the traced ray lanes (the screen's and the training rays'). */
    records: number;
    /** Of those, the training rays from hits: the step's last records (`networkTrainingBatch`). */
    hitRecords: number;
}

export class SplitRcPlatformNetworkBounce implements SplitRcSurfaceLight {
    /** Training steps encoded since the network was (re)started. */
    private steps = 0;
    private inferGroup: { lanes: GPUBuffer; group: GPUBindGroup } | null = null;
    private trainGroup: { views: readonly GPUTextureView[]; lanes: GPUBuffer | null; group: GPUBindGroup } | null = null;

    constructor(
        private readonly device: GPUDevice,
        private readonly network: SplitRcNetworkEngine,
        private readonly solver: SplitRadianceCascades,
    ) {
        if (solver.bounceSource !== 'network') throw new Error("Split RC: the network bounce needs a solver made with bounceSource 'network' and the second bounce on");
        if (solver.rays.hitSamples !== network.hitSamples) {
            throw new Error(`Split RC: the network was made for ${network.hitSamples} training rays a frame and the solver traces ${solver.rays.hitSamples}`);
        }
    }

    get settings(): SplitRcNetworkSettings {
        return this.network.settings;
    }

    /** Training steps taken since the network was (re)started. */
    get trainingSteps(): number {
        return this.steps;
    }

    /** Whether the network has passed its warm-up gate, so its answers are added. Until then the bounce adds nothing. */
    get gateOpen(): boolean {
        return this.steps >= this.settings.warmupSteps;
    }

    /** Weights in the network. */
    get weightCount(): number {
        return this.network.engine.weightCount;
    }

    /** The engine's precision: f16 where the device has `shader-f16`. */
    get precision(): 'f16' | 'f32' {
        return this.network.engine.precision;
    }

    /** GPU bytes of the engine's buffers: weights, Adam's state, the training scratch. */
    get bytes(): number {
        return this.network.engine.bufferBytes;
    }

    /**
     * Inference over the frame's ray lanes, after their trace: each hit gets
     * the network's light added (`wgsl/network.ts`). Encodes nothing until
     * the gate is open.
     */
    encode(encoder: GPUCommandEncoder, job: SplitRcSurfaceLightJob): void {
        if (!this.gateOpen) return;
        const buffers = this.solver.rays.buffers;
        if (!buffers?.rays) throw new Error("Split RC has no rays in a buffer of their own yet: call the rays' generate() first (the network bounce runs on the separate passes)");
        // Every traced lane, the training rays' tail too: their light then holds the bounce at their own hits.
        const count = this.solver.rays.tracedLaneCount;
        // Timed as `bounce-light`, as the other sources' passes are.
        this.network.engine.encodeInfer(encoder, count.buffer, count.word, this.inferGroupFor(buffers.rays, buffers.lanes), job.timer?.computePass('bounce-light'));
    }

    /**
     * This frame's training steps on random screen pixels, and on the
     * training rays from hits where the solver traces some, after the solver
     * shaded them: `warmupStepsPerFrame` until the gate opens, then
     * `stepsPerFrame`.
     */
    train(encoder: GPUCommandEncoder, job: SplitRcNetworkTrainJob): void {
        const steps = this.gateOpen ? this.settings.stepsPerFrame : this.settings.warmupStepsPerFrame;
        if (steps === 0) return;
        const count = this.solver.rays.tracedLaneCount;
        const group = this.trainGroupFor(job);
        for (let step = 0; step < steps; step++) {
            this.network.engine.encodeTrainStep(encoder, count.buffer, count.word, group, job.timer?.computePass('network-train'));
        }
        this.steps += steps;
    }

    /** Starts the network over from its first weights, with the gate closed. */
    reset(): void {
        this.network.engine.uploadWeights(this.network.weights);
        this.steps = 0;
    }

    /**
     * Reads back the last training step's loss, for tools: call it after
     * the frame's encoder is submitted. Null before any step.
     */
    async readLoss(): Promise<SplitRcNetworkLoss | null> {
        const grid = this.solver.rays.grid;
        if (this.steps === 0 || !grid) return null;
        const { records, hitRecords } = networkTrainingBatch(grid.lanes, this.network.hitSamples, this.settings.batch);
        const bytes = records * 4;
        const readback = this.device.createBuffer({ label: 'Split RC network loss readback', size: bytes, usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST });
        try {
            const encoder = this.device.createCommandEncoder({ label: 'Split RC network loss readback' });
            encoder.copyBufferToBuffer(this.network.engine.loss, 0, readback, 0, bytes);
            this.device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPU_MAP_MODE.READ);
            const losses = new Float32Array(readback.getMappedRange());
            let sum = 0;
            for (const loss of losses) sum += loss;
            return { mean: sum / records, records, hitRecords };
        } finally {
            readback.destroy();
        }
    }

    dispose(): void {
        this.network.engine.destroy();
        this.inferGroup = null;
        this.trainGroup = null;
    }

    /** The inference hooks' group over the current ray buffers, made again when a new screen size replaces them. */
    private inferGroupFor(rays: GPUBuffer, lanes: GPUBuffer): GPUBindGroup {
        if (this.inferGroup && this.inferGroup.lanes === lanes) return this.inferGroup.group;
        const group = this.device.createBindGroup({
            label: 'split-rc/network infer hooks',
            layout: this.network.engine.inferLayout,
            entries: [
                // Bound whole: the buffers hold exactly the traced lanes, so arrayLength() is their count.
                { binding: NETWORK_INFER_BINDING.rays, resource: { buffer: rays } },
                { binding: NETWORK_INFER_BINDING.lanes, resource: { buffer: lanes } },
            ],
        });
        this.inferGroup = { lanes, group };
        return group;
    }

    /**
     * The training hooks' group over this frame's textures, and with training
     * rays over the current ray buffers, made again when any of them is
     * another one.
     */
    private trainGroupFor(job: SplitRcNetworkTrainJob): GPUBindGroup {
        const views = [job.worldPosition, job.worldNormal, job.shaded];
        const rayBuffers = this.network.hitSamples > 0 ? this.solver.rays.buffers : null;
        if (this.network.hitSamples > 0 && !rayBuffers?.rays) {
            throw new Error("Split RC has no rays in a buffer of their own yet: call the rays' generate() first (the network bounce runs on the separate passes)");
        }
        const lanes = rayBuffers?.lanes ?? null;
        if (this.trainGroup && this.trainGroup.lanes === lanes && this.trainGroup.views.every((view, index) => view === views[index])) return this.trainGroup.group;
        const group = this.device.createBindGroup({
            label: 'split-rc/network train hooks',
            layout: this.network.engine.trainLayout,
            entries: [
                { binding: NETWORK_TRAIN_BINDING.worldPosition, resource: job.worldPosition },
                { binding: NETWORK_TRAIN_BINDING.worldNormal, resource: job.worldNormal },
                { binding: NETWORK_TRAIN_BINDING.frame, resource: { buffer: this.solver.probes.buffers.frame } },
                { binding: NETWORK_TRAIN_BINDING.shaded, resource: job.shaded },
                // Bound whole: the tail is the buffers' last lanes (wgsl/network.ts).
                ...(rayBuffers?.rays
                    ? [
                          { binding: NETWORK_TRAIN_BINDING.rays, resource: { buffer: rayBuffers.rays } },
                          { binding: NETWORK_TRAIN_BINDING.lanes, resource: { buffer: rayBuffers.lanes } },
                      ]
                    : []),
            ],
        });
        this.trainGroup = { views, lanes, group };
        return group;
    }
}
