/**
 * The bounce source setting (pmndrs/gi#151, #152's `'network'` and the hit
 * grid's `'hit-grid'`) without a GPU: what the technique prepares for each source, the fallbacks when no
 * source offers a lookup or the network's package is missing, and which
 * passes a frame encodes with each source. The light itself is checked on
 * the GPU (`rc-split-bounce-world-cache`, `rc-split-bounce-network`).
 *
 * `@pathtracer/mlp` is private, so the network's package is a fake here (the
 * loader is mocked): an engine that records what it is asked to make and
 * encode, its hooks' WGSL among it.
 *
 * A recording device stands in for WebGPU: it makes objects that only carry
 * their label, and the frame's passes are read from the names the
 * technique's timer is asked for, the names the platform's timer reports.
 */

import { createHash } from 'node:crypto';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { MlpEngineOptions } from '@pathtracer/mlp';
import type { SurfaceLightLookup } from '@pmndrs/gi-core/platform/contract/surface-light';
import type { TechniqueContext, TechniqueScreenFrame } from '@pmndrs/gi-core/platform/contract/technique';
import type { ComputeKernelOptions } from '@pmndrs/gi-core/platform/contract/wgsl';
import { surfaceLightGroups } from './platform-surface-light.ts';
import { SplitRadianceCascades, splitRcLargestBindingBytes, splitRcLargestBufferBytes, type SplitRcOptions } from './solver.ts';
import { DEFAULT_SPLIT_RC_HIT_GRID, hitGridBytes, hitGridCellWords } from './hit-grid-rule.ts';
import { GPU_BUFFER_USAGE } from './gpu-constants.ts';
import { SplitRcTechnique } from './technique.ts';
import { splitRcBounceLightWgsl, SPLIT_RC_HIT_WGSL } from './wgsl/bounce.ts';
import { probeStorageLayout, SURFACE_LIGHT_COUNT_WORDS } from './wgsl/probes.ts';
import { splitRcLayout } from './layout.ts';
import { resolveSplitRcSettings } from './settings.ts';
import { loadMlp, type MlpModule } from './mlp-loader.ts';
import { SPLIT_RC_NETWORK_SETTINGS } from './platform-network-bounce.ts';
import { RAY_BYTES, RAY_GRID_OFFSET } from './wgsl/rays.ts';
import { LANE_BYTES } from './transport.ts';
import { LIGHT_GROUP_BINDING } from './wgsl/deposits.ts';

vi.mock('./mlp-loader.ts', () => ({ loadMlp: vi.fn() }));

/** A WebGPU object that is only its label. */
function labelled(descriptor?: { label?: string }): { label: string } {
    return { label: descriptor?.label ?? '' };
}

/** What the recording device made that the tests look into: its buffers, shaders, bind groups' descriptors and dispatches. */
interface DeviceRecord {
    /** Every buffer made, by its label, in order. */
    buffers: string[];
    /** Every buffer made, as its label, size and usage, in order. */
    bufferShapes: string[];
    /** Every shader module made, as its label and code, in order. */
    shaders: string[];
    bindGroups: GPUBindGroupDescriptor[];
    dispatches: { pipeline: string; workgroups: number[] }[];
}

/** The record of a device made by {@link recordingDevice}. */
const deviceRecords = new WeakMap<GPUDevice, DeviceRecord>();

/** A device whose objects carry nothing but labels and sizes, enough for the solver and the technique to make and encode. */
function recordingDevice(limits: Partial<GPUSupportedLimits> = {}): GPUDevice {
    const record: DeviceRecord = { buffers: [], bufferShapes: [], shaders: [], bindGroups: [], dispatches: [] };
    const buffer = (descriptor: GPUBufferDescriptor) => {
        record.buffers.push(descriptor.label ?? '');
        record.bufferShapes.push(`${descriptor.label ?? ''} ${descriptor.size} ${descriptor.usage}`);
        return {
            ...labelled(descriptor),
            size: descriptor.size,
            usage: descriptor.usage,
            getMappedRange: () => new ArrayBuffer(descriptor.size),
            unmap: () => {},
            destroy: () => {},
        };
    };
    const texture = (descriptor: GPUTextureDescriptor) => {
        const [width, height] = descriptor.size as [number, number];
        return { ...labelled(descriptor), width, height, format: descriptor.format, usage: descriptor.usage, createView: () => labelled(), destroy: () => {} };
    };
    let pipeline = '';
    const pass = {
        setPipeline: (set: { label: string }) => {
            pipeline = set.label;
        },
        setBindGroup: () => {},
        dispatchWorkgroups: (...workgroups: number[]) => record.dispatches.push({ pipeline, workgroups }),
        end: () => {},
    };
    const encoder = { beginComputePass: () => pass, clearBuffer: () => {}, copyBufferToBuffer: () => {}, finish: () => labelled() };
    const device = {
        features: new Set<string>(),
        limits: {
            maxComputeWorkgroupStorageSize: 32768,
            maxStorageBufferBindingSize: 2 ** 31 - 4,
            maxBufferSize: 2 ** 32,
            maxComputeWorkgroupsPerDimension: 65535,
            maxStorageBuffersPerShaderStage: 10,
            minUniformBufferOffsetAlignment: 256,
            ...limits,
        },
        createBuffer: buffer,
        createTexture: texture,
        createBindGroupLayout: labelled,
        createBindGroup: (descriptor: GPUBindGroupDescriptor) => {
            record.bindGroups.push(descriptor);
            return labelled(descriptor);
        },
        createPipelineLayout: labelled,
        createShaderModule: (descriptor: GPUShaderModuleDescriptor) => {
            record.shaders.push(`${descriptor.label ?? ''}\n${descriptor.code}`);
            return labelled(descriptor);
        },
        createComputePipelineAsync: (descriptor: GPUComputePipelineDescriptor) => Promise.resolve(labelled(descriptor)),
        createCommandEncoder: () => encoder,
        queue: { writeBuffer: () => {}, submit: () => {} },
    } as unknown as GPUDevice;
    deviceRecords.set(device, record);
    return device;
}

/** A lookup of the contract's shape, with one storage buffer and a large binding. */
function fakeLookup(name: string): SurfaceLightLookup {
    return {
        code: (group) => `@group(${group}) @binding(0) var<storage, read_write> ${name}Cells: array<u32>;\nfn giSurfaceLight(position: vec3f, normal: vec3f, direction: vec3f) -> vec4f { return vec4f(0.0); }\n`,
        entries: [{ binding: 0, visibility: 4, buffer: { type: 'storage' } }],
        createBindGroup: () => labelled({ label: `${name} lookup group` }) as unknown as GPUBindGroup,
        limits: { maxStorageBufferBindingSize: 600 * 2 ** 20 },
    };
}

/** What the fake platform recorded: the kernels it was asked for, the warnings, and the timer's pass names a frame. */
interface Recorded {
    kernels: ComputeKernelOptions[];
    warnings: string[];
    passes: string[];
}

/** A technique context on the recording device, the surface light lookup settable as the host's naming of a source would set it. */
function fakeContext(device: GPUDevice, lookup: { current: SurfaceLightLookup | null }): { context: TechniqueContext; recorded: Recorded } {
    const recorded: Recorded = { kernels: [], warnings: [], passes: [] };
    // The platform's hit shading module: 5 storage buffers, as the tracer and scene bind (DECISIONS 2026-11-29).
    const shadeModule = { name: 'shade', dependencies: [], storageBufferCount: 5, entries: [], code: () => '', resources: () => [], version: 0 };
    const context = {
        device,
        shade: { module: shadeModule },
        queries: { rays: { building: false } },
        kernels: {
            computeKernel: (options: ComputeKernelOptions) => {
                recorded.kernels.push(options);
                return Promise.resolve({
                    pipeline: labelled(options),
                    ownLayouts: (options.ownGroups ?? []).map((group) => labelled(group)),
                    bind: () => {},
                });
            },
        },
        timer: {
            computePass: (name: string) => {
                recorded.passes.push(name);
                return undefined;
            },
        },
        warn: (message: string) => recorded.warnings.push(message),
        get surfaceLight() {
            return lookup.current;
        },
    } as unknown as TechniqueContext;
    return { context, recorded };
}

const SIDE = 16;
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** A screen frame of the fake textures: its passes record their names, not their work. */
function screenFrame(device: GPUDevice, frame: number): TechniqueScreenFrame {
    const textures = (label: string) => device.createTexture({ label, size: [SIDE, SIDE], format: 'rgba16float', usage: 0x04 | 0x08 });
    return {
        frame,
        deltaTime: 1 / 60,
        camera: { position: [0, 1, 0], view: IDENTITY, projection: IDENTITY, near: 0.1, far: 100 },
        changes: { regions: [], global: [], receivers: [], lights: [], lightsOverflowed: false },
        units: 0,
        screen: { width: SIDE, height: SIDE, depth: textures('depth'), normal: textures('normal') },
    } as unknown as TechniqueScreenFrame;
}

/** The technique prepared on the fake platform, and a way to run a frame and read its pass names. */
async function preparedTechnique(settings: SplitRcOptions, lookup: { current: SurfaceLightLookup | null }) {
    const device = recordingDevice();
    const { context, recorded } = fakeContext(device, lookup);
    const technique = new SplitRcTechnique({ changeKeptRays: null, ...settings });
    technique.attach(context);
    await technique.prepare();
    let frame = 0;
    const runFrame = (): string[] => {
        recorded.passes.length = 0;
        frame += 1;
        technique.encodeScreen(device.createCommandEncoder(), screenFrame(device, frame));
        return [...recorded.passes];
    };
    return { technique, recorded, runFrame, device: deviceRecords.get(device)! };
}

describe('Split RC bounce source', () => {
    it("defaults to the cascades' own bounce", async () => {
        const { technique } = await preparedTechnique({}, { current: fakeLookup('unused') });
        expect(technique.settings.bounceSource).toBeUndefined();
        expect(technique.bounceSource).toBe('cascades');
    });

    it('is null with the second bounce off, whatever the setting', async () => {
        const { technique } = await preparedTechnique({ secondBounce: false, bounceSource: 'world-cache' }, { current: fakeLookup('cache') });
        expect(technique.bounceSource).toBeNull();
    });

    it('refuses the world cache on the fused trace in the solver, and rejects an unknown source', async () => {
        const device = recordingDevice();
        await expect(SplitRadianceCascades.create(device, { secondBounce: true, bounceSource: 'world-cache', fusedTrace: true })).rejects.toThrow(/separate passes only/);
        await expect(SplitRadianceCascades.create(device, { secondBounce: true, bounceSource: 'network', fusedTrace: true })).rejects.toThrow(/separate passes only/);
        await expect(SplitRadianceCascades.create(device, { secondBounce: true, bounceSource: 'hash-grid' as never })).rejects.toThrow(RangeError);
    });

    it('keeps the probe storage word for word without the world cache, and adds its two counts at the end with it', () => {
        const layout = splitRcLayout(resolveSplitRcSettings());
        const without = probeStorageLayout(layout);
        const withCounts = probeStorageLayout(layout, { surfaceLightCounts: true });
        expect(without.surfaceLightCounts).toBeNull();
        expect(withCounts.surfaceLightCounts).toEqual({ start: without.words, words: SURFACE_LIGHT_COUNT_WORDS });
        expect({ ...withCounts, surfaceLightCounts: null, words: without.words }).toEqual(without);
    });

    it('shares the hit WGSL between the two sources, the cascades\' as it was', () => {
        expect(splitRcBounceLightWgsl()).toContain(SPLIT_RC_HIT_WGSL);
        expect(splitRcBounceLightWgsl()).toContain('fn bounceLightOf');
    });

    it("traces last frame's hits with the cascades' bounce, and their passes run before the frame's own", async () => {
        const { technique, runFrame } = await preparedTechnique({ fusedTrace: false }, { current: null });
        expect(technique.tracePath).toBe('separate');
        // The first frame has no hits to bounce off yet.
        expect(runFrame().filter((name) => name.includes('hits/'))).toEqual([]);
        const second = runFrame();
        expect(second).toEqual(expect.arrayContaining(['split-rc/hits/rays', 'split-rc/hits/trace', 'split-rc/hits/bounce-light', 'split-rc/trace', 'split-rc/bounce-light']));
        expect(second.filter((name) => name.endsWith('/trace'))).toHaveLength(2);
        expect(technique.counters['rays a frame at most']).toBe(2 * technique.solver!.rays.grid!.lanes);
    });

    it('traces only the screen\'s rays with the world cache, and adds its light after the trace, before the deposit', async () => {
        const lookup = { current: fakeLookup('cache') };
        const { technique, recorded, runFrame } = await preparedTechnique({ bounceSource: 'world-cache' }, lookup);
        expect(technique.bounceSource).toBe('world-cache');
        // The device allows the fused kernel's 9 storage buffers, but the world cache takes the separate passes.
        expect(technique.tracePath).toBe('separate');
        expect(recorded.warnings).toEqual([]);
        for (let frame = 0; frame < 3; frame++) {
            const passes = runFrame();
            expect(passes.filter((name) => name.includes('hits/'))).toEqual([]);
            expect(passes.filter((name) => name.endsWith('/trace'))).toEqual(['split-rc/trace']);
            const order = ['split-rc/trace', 'split-rc/bounce-light', 'split-rc/deposit'].map((name) => passes.indexOf(name));
            expect(order.every((place) => place >= 0)).toBe(true);
            expect([...order].sort((a, b) => a - b)).toEqual(order);
        }
        expect(technique.counters['rays a frame at most']).toBe(technique.solver!.rays.grid!.lanes);
        // No bounce passes of the cascades' own were compiled.
        expect(technique.solver!.bounce).toBeNull();
    });

    it("builds the world cache's pass from the lookup as the contract asks, adding its answer as it is", async () => {
        const lookup = { current: fakeLookup('cache') };
        const { technique, recorded } = await preparedTechnique({ bounceSource: 'world-cache' }, lookup);
        const kernel = recorded.kernels.find((options) => options.label === 'split-rc/surface-light');
        expect(kernel).toBeDefined();
        expect(kernel!.code).toContain(lookup.current.code(3));
        expect(kernel!.code).toContain('giSurfaceLight(hit.position, hit.normal, ray.direction)');
        // The answer already holds the surface's colour: no albedo in the world cache's pass.
        expect(kernel!.code.slice(kernel!.code.indexOf('fn addSurfaceLight'))).not.toContain('albedo');
        // The lookup's entries are the kernel's group 3, so the builder counts them: the probes, the rays and the lanes, and the lookup's one.
        expect(kernel!.ownGroups![2].entries).toBe(lookup.current.entries);
        const storage = surfaceLightGroups(lookup.current).flatMap((group) => [...group.entries]).filter((entry) => entry.buffer?.type === 'storage' || entry.buffer?.type === 'read-only-storage');
        expect(storage).toHaveLength(4);
        // The device must bind the lookup's buffers too.
        expect(technique.requirements.limits?.maxStorageBufferBindingSize).toBe(600 * 2 ** 20);
    });

    it('says once that no source offers a lookup, and runs its own bounce', async () => {
        const { technique, recorded, runFrame } = await preparedTechnique({ bounceSource: 'world-cache' }, { current: null });
        expect(technique.bounceSource).toBe('cascades');
        expect(recorded.warnings).toHaveLength(1);
        expect(recorded.warnings[0]).toMatch(/setSurfaceLightSource/);
        runFrame();
        // Last frame's hits traced, on whichever path the device allows (here the fused one).
        expect(runFrame().some((name) => name.startsWith('split-rc/hits/trace'))).toBe(true);
        expect(recorded.warnings).toHaveLength(1);
        // Without a lookup the requirements are Split RC's own.
        expect(technique.requirements.limits?.maxStorageBufferBindingSize).toBeLessThan(600 * 2 ** 20);
    });

    it('builds the pass again when the lookup changes between frames, with no bounce until it is ready', async () => {
        const lookup = { current: fakeLookup('first') as SurfaceLightLookup | null };
        const { recorded, runFrame } = await preparedTechnique({ bounceSource: 'world-cache' }, lookup);
        expect(runFrame()).toContain('split-rc/bounce-light');
        lookup.current = fakeLookup('second');
        const builds = recorded.kernels.length;
        expect(runFrame()).not.toContain('split-rc/bounce-light');
        expect(recorded.warnings.filter((message) => message.includes('changed between frames'))).toHaveLength(1);
        expect(recorded.kernels).toHaveLength(builds + 1);
        expect(recorded.kernels[builds].code).toContain('secondCells');
        // The fake builder's promise resolves at once: the next frame has the new pass.
        await Promise.resolve();
        await Promise.resolve();
        expect(runFrame()).toContain('split-rc/bounce-light');
        expect(recorded.kernels).toHaveLength(builds + 1);
        // A source that stops offering a lookup leaves the frames without the bounce, said once.
        lookup.current = null;
        expect(runFrame()).not.toContain('split-rc/bounce-light');
        runFrame();
        expect(recorded.warnings.filter((message) => message.includes('no longer offers'))).toHaveLength(1);
    });
});

/** What the fake network engine was asked: its options, and each encoded call with the count buffer it read. */
interface EngineCalls {
    options: MlpEngineOptions | null;
    infer: { counts: { label: string; usage: number }; countWord: number }[];
    trainSteps: number;
    uploads: number;
}

/** A stand-in for `@pathtracer/mlp`: the few values the network bounce reads, and an engine that records. */
function fakeMlp(calls: EngineCalls): MlpModule {
    const shapes = { default: { inputs: 64, width: 64, hidden: 5, outputs: 3 }, compact: { inputs: 64, width: 32, hidden: 3, outputs: 3 } };
    const engine = {
        weightCount: 4192,
        precision: 'f32',
        bufferBytes: 1234,
        inferLayout: labelled({ label: 'infer layout' }),
        trainLayout: labelled({ label: 'train layout' }),
        loss: labelled({ label: 'loss' }),
        uploadWeights: () => {
            calls.uploads += 1;
        },
        encodeInfer: (_encoder: GPUCommandEncoder, counts: GPUBuffer, countWord: number, _hooks: GPUBindGroup, timestampWrites?: GPUComputePassTimestampWrites) => {
            void timestampWrites;
            calls.infer.push({ counts: counts as unknown as { label: string; usage: number }, countWord });
        },
        encodeTrainStep: () => {
            calls.trainSteps += 1;
        },
        destroy: () => {},
    };
    return {
        MLP_SHAPES: shapes,
        DEFAULT_TRAIN: { learningRate: 0.002, beta1: 0.9, beta2: 0.999, epsilon: 1e-8, emaDecay: 0.99, lossEpsilon: 0.01 },
        defaultForwardRecords: (precision: string) => (precision === 'f16' ? 64 : 48),
        inferTiledWorkgroupBytes: () => 1024,
        forwardWorkgroupBytes: () => 1024,
        nrcEncodingWgsl: () => '// the package encoding\n',
        initWeights: () => new Float32Array(4192).fill(0.5),
        layerOffset: () => 4096,
        MlpEngine: {
            create: (_device: GPUDevice, options: MlpEngineOptions) => {
                calls.options = options;
                return Promise.resolve(engine);
            },
        },
    } as unknown as MlpModule;
}

describe('Split RC bounce source: the network (pmndrs/gi#152)', () => {
    let calls: EngineCalls;
    beforeEach(() => {
        calls = { options: null, infer: [], trainSteps: 0, uploads: 0 };
        vi.mocked(loadMlp).mockReset();
        vi.mocked(loadMlp).mockResolvedValue(fakeMlp(calls));
    });

    const warmupFrames = SPLIT_RC_NETWORK_SETTINGS.warmupSteps / SPLIT_RC_NETWORK_SETTINGS.warmupStepsPerFrame;

    it('traces only the screen\'s rays, trains after the shading, and adds nothing until its warm-up gate opens', async () => {
        const { technique, recorded, runFrame } = await preparedTechnique({ bounceSource: 'network' }, { current: null });
        expect(technique.bounceSource).toBe('network');
        // The device allows the fused kernel's 9 storage buffers, but the network takes the separate passes.
        expect(technique.tracePath).toBe('separate');
        expect(technique.solver!.bounce).toBeNull();
        expect(recorded.warnings).toEqual([]);
        // The tail's defaults: the compact network, a batch of 16,384, the trained weights answering.
        expect(calls.options).toMatchObject({ shape: { width: 32, hidden: 3 }, capacity: 16384, useEma: false, infer: 'tiled' });
        expect(calls.uploads).toBe(1);
        for (let frame = 1; frame <= warmupFrames; frame++) {
            expect(technique.counters['network bounce on']).toBe(0);
            const passes = runFrame();
            expect(passes.filter((name) => name.includes('hits/'))).toEqual([]);
            expect(passes.filter((name) => name.endsWith('/trace'))).toEqual(['split-rc/trace']);
            expect(passes).not.toContain('split-rc/bounce-light');
            expect(passes.filter((name) => name === 'split-rc/network-train')).toHaveLength(SPLIT_RC_NETWORK_SETTINGS.warmupStepsPerFrame);
            expect(passes.indexOf('split-rc/network-train')).toBeGreaterThan(passes.indexOf('split-rc/shading'));
        }
        expect(calls.infer).toEqual([]);
        expect(technique.counters['network training steps']).toBe(SPLIT_RC_NETWORK_SETTINGS.warmupSteps);
        expect(technique.counters['network bounce on']).toBe(1);

        const passes = runFrame();
        const order = ['split-rc/trace', 'split-rc/bounce-light', 'split-rc/deposit', 'split-rc/shading', 'split-rc/network-train'].map((name) => passes.indexOf(name));
        expect(order.every((place) => place >= 0)).toBe(true);
        expect([...order].sort((a, b) => a - b)).toEqual(order);
        expect(passes.filter((name) => name === 'split-rc/network-train')).toHaveLength(SPLIT_RC_NETWORK_SETTINGS.stepsPerFrame);
        expect(technique.counters['rays a frame at most']).toBe(technique.solver!.rays.grid!.lanes);
        // The record count is the lane count in the ray grid's own constants, bound as storage: no buffer of the network's.
        expect(calls.infer).toHaveLength(1);
        expect(calls.infer[0].counts.label).toBe('Split RC ray grid');
        expect(calls.infer[0].counts.usage & 0x80).toBe(0x80);
        // The traced lanes' word: the screen's lanes, with no training rays behind them by default.
        expect(calls.infer[0].countWord).toBe(RAY_GRID_OFFSET.tracedLanes / 4);
        expect(technique.solver!.rays.hitSamples).toBe(0);
        expect(technique.solver!.rays.tracedLanes).toBe(technique.solver!.rays.grid!.lanes);
        expect(technique.memoryBytes).toBeGreaterThan(1234);

        // A reset starts the network over: first weights again, the gate closed.
        technique.resetHistory();
        expect(calls.uploads).toBe(2);
        expect(technique.counters['network bounce on']).toBe(0);
        expect(runFrame()).not.toContain('split-rc/bounce-light');
    });

    it('asks the network about each hit and adds albedo / π times its answer, with no buffer of questions or answers', async () => {
        await preparedTechnique({ bounceSource: 'network' }, { current: null });
        const infer = calls.options!.inferHooks;
        const train = calls.options!.trainHooks;
        expect(infer).toContain('fn nnInferLoad');
        expect(infer).toContain('fn nnInferStore');
        expect(infer).toContain('hitAt(splitRcLaneRay(r), splitRcResultOf(lanes[r].result))');
        expect(infer).toContain('hit.albedo / SPLIT_RC_NETWORK_PI * irradiance');
        expect(train).toContain('fn nnTrainLoad');
        expect(train).toContain('textureLoad(splitRcNetworkShaded, pixel, 0)');
        expect(train).toContain('shaded.a > 0.0');
        // The hooks bind only Split RC's rays and records, and its textures and frame constants.
        const bindings = (code: string) => [...code.matchAll(/@group\(1\) @binding\(\d+\) var(<[^>]*>)? (\w+)/g)].map((match) => match[2]);
        expect(bindings(infer).sort()).toEqual(['lanes', 'rays']);
        expect(bindings(train).sort()).toEqual(['splitRcFrame', 'splitRcNetworkShaded', 'splitRcWorldNormal', 'splitRcWorldPosition']);
        expect(train).not.toMatch(/var<storage/);
    });

    it("traces the training rays from hits behind the screen's lanes, answers and trains on them, and never deposits them", async () => {
        const hitSamples = 4096;
        const { technique, recorded, runFrame, device } = await preparedTechnique({ bounceSource: 'network', hitSamples }, { current: null });
        expect(technique.bounceSource).toBe('network');
        expect(recorded.warnings).toEqual([]);
        const solver = technique.solver!;
        expect(solver.rays.hitSamples).toBe(hitSamples);
        // The training hooks were compiled for the same count.
        expect(calls.options!.trainHooks).toContain(`const SPLIT_RC_NETWORK_HIT_SAMPLES = ${hitSamples}u;`);
        for (let frame = 1; frame <= warmupFrames + 1; frame++) runFrame();
        const lanes = solver.rays.grid!.lanes;
        const buffers = solver.rays.buffers!;
        // No buffer of their own: the rays' and lanes' buffers hold the tail behind the screen's lanes.
        expect(solver.rays.tracedLanes).toBe(lanes + hitSamples);
        expect(buffers.rays!.size).toBe((lanes + hitSamples) * RAY_BYTES);
        expect(buffers.lanes.size).toBe((lanes + hitSamples) * LANE_BYTES);
        expect(technique.counters['rays a frame at most']).toBe(lanes + hitSamples);
        // One trace over every lane; the deposit bound to the screen's lanes alone.
        expect(solver.deposits.rayJob().count).toBe(lanes + hitSamples);
        const depositGroup = device.bindGroups.filter((group) => group.label === 'Split RC deposit').at(-1)!;
        const bound = (binding: number) => (depositGroup.entries as GPUBindGroupEntry[]).find((entry) => entry.binding === binding)!.resource as GPUBufferBinding;
        expect(bound(LIGHT_GROUP_BINDING.rays).size).toBe(lanes * RAY_BYTES);
        expect(bound(LIGHT_GROUP_BINDING.lanes).size).toBe(lanes * LANE_BYTES);
        // The rays are made before the screen's in the ray pass, one thread a training ray.
        device.dispatches.length = 0;
        const passes = runFrame();
        const rayDispatches = device.dispatches.map((dispatch) => dispatch.pipeline);
        expect(rayDispatches.indexOf('Split RC generateHitSampleRays')).toBeGreaterThanOrEqual(0);
        expect(rayDispatches.indexOf('Split RC generateHitSampleRays')).toBeLessThan(rayDispatches.indexOf('Split RC generateRays'));
        expect(device.dispatches.find((dispatch) => dispatch.pipeline === 'Split RC generateHitSampleRays')!.workgroups).toEqual([hitSamples / 64, 1]);
        expect(passes.filter((name) => name.endsWith('/trace'))).toEqual(['split-rc/trace']);
        // The inference and the training both count every traced lane.
        expect(calls.infer.at(-1)!.countWord).toBe(RAY_GRID_OFFSET.tracedLanes / 4);
        // The training hooks' group binds the same two buffers, and nothing new.
        const trainGroup = device.bindGroups.filter((group) => group.label === 'split-rc/network train hooks').at(-1)!;
        const trainBuffers = (trainGroup.entries as GPUBindGroupEntry[]).filter((entry) => 'buffer' in (entry.resource as object)).map((entry) => (entry.resource as GPUBufferBinding).buffer);
        expect(trainBuffers).toEqual([solver.probes.buffers.frame, buffers.rays, buffers.lanes]);
    });

    it("compiles the training hooks with the solver's own settings, so the rays' lift is taken back off as it was put on", async () => {
        const { technique } = await preparedTechnique({ bounceSource: 'network', hitSamples: 4096, spacing: 0.125, levelDistance: 8, levels: 6 }, { current: null });
        const train = calls.options!.trainHooks;
        expect(train).toContain('splitRcHitSampleSurface(ray.origin, normal)');
        // The same settings lines as the solver's own shaders begin with.
        const settingsLines = technique.solver!.probes.shaderHead.split('\n').filter((line) => /^const SPLIT_RC_(SPACING|LEVEL_DISTANCE|LEVELS) =/.test(line));
        expect(settingsLines).toEqual(['const SPLIT_RC_SPACING = 0.125;', 'const SPLIT_RC_LEVEL_DISTANCE = 8.0;', 'const SPLIT_RC_LEVELS = 6;']);
        for (const line of settingsLines) expect(train).toContain(line);
    });

    it('makes the same buffers with the training rays as without: only the rays\' and lanes\' grow', async () => {
        const run = async (hitSamples: number) => {
            const prepared = await preparedTechnique({ bounceSource: 'network', hitSamples }, { current: null });
            for (let frame = 1; frame <= warmupFrames + 2; frame++) prepared.runFrame();
            return prepared.device.buffers;
        };
        expect(await run(4096)).toEqual(await run(0));
    });

    it('ignores the training rays with any other bounce source, and refuses a count that is not whole', async () => {
        const { technique } = await preparedTechnique({ bounceSource: 'cascades', hitSamples: 4096, fusedTrace: false }, { current: null });
        expect(technique.solver!.rays.hitSamples).toBe(0);
        await expect(preparedTechnique({ bounceSource: 'network', hitSamples: -5 }, { current: null })).rejects.toThrow(RangeError);
        await expect(SplitRadianceCascades.create(recordingDevice(), { secondBounce: true, bounceSource: 'network', hitSamples: 2.5 })).rejects.toThrow(RangeError);
    });

    it('says once, in plain words, that the package is missing, and runs its own bounce', async () => {
        vi.mocked(loadMlp).mockRejectedValue(new Error('@pathtracer/mlp is not cloned next to this repository.'));
        const { technique, recorded, runFrame } = await preparedTechnique({ bounceSource: 'network', fusedTrace: false }, { current: null });
        expect(technique.bounceSource).toBe('cascades');
        expect(technique.network).toBeNull();
        expect(recorded.warnings).toHaveLength(1);
        expect(recorded.warnings[0]).toMatch(/@pathtracer\/mlp/);
        expect(recorded.warnings[0]).toMatch(/bounceSource 'cascades'/);
        runFrame();
        expect(runFrame()).toContain('split-rc/hits/trace');
        await technique.prepare();
        expect(recorded.warnings).toHaveLength(1);
        expect(technique.counters['network bounce on']).toBeUndefined();
    });
});

describe("Split RC bounce source: its own hit grid ('hit-grid')", () => {
    beforeEach(() => {
        vi.mocked(loadMlp).mockReset();
        vi.mocked(loadMlp).mockResolvedValue(fakeMlp({ options: null, infer: [], trainSteps: 0, uploads: 0 }));
    });

    it('traces only the screen\'s rays and its training rays, adds its light after the trace, and fills and resolves the grid after the shading', async () => {
        const hitSamples = 4096;
        const { technique, recorded, runFrame, device } = await preparedTechnique({ bounceSource: 'hit-grid', hitSamples }, { current: null });
        expect(technique.bounceSource).toBe('hit-grid');
        // The device allows the fused kernel's 9 storage buffers, but the hit grid takes the separate passes.
        expect(technique.tracePath).toBe('separate');
        expect(recorded.warnings).toEqual([]);
        const solver = technique.solver!;
        expect(solver.bounce).toBeNull();
        expect(solver.hitGrid).not.toBeNull();
        expect(solver.rays.hitSamples).toBe(hitSamples);
        for (let frame = 0; frame < 3; frame++) {
            device.dispatches.length = 0;
            const passes = runFrame();
            expect(passes.filter((name) => name.includes('hits/'))).toEqual([]);
            expect(passes.filter((name) => name.endsWith('/trace'))).toEqual(['split-rc/trace']);
            const order = ['split-rc/trace', 'split-rc/bounce-light', 'split-rc/deposit', 'split-rc/shading', 'split-rc/hit-grid-fill', 'split-rc/hit-grid-resolve'].map((name) => passes.indexOf(name));
            expect(order.every((place) => place >= 0)).toBe(true);
            expect([...order].sort((a, b) => a - b)).toEqual(order);
            // One thread a traced lane for the look-up, a sample for the fill, a cell for the resolve.
            const workgroups = (pipeline: string) => device.dispatches.find((dispatch) => dispatch.pipeline === pipeline)!.workgroups;
            expect(workgroups('Split RC addHitGridLight')).toEqual([Math.ceil(solver.rays.tracedLanes / 64), 1]);
            expect(workgroups('Split RC fillHitGrid')).toEqual([(solver.hitGrid!.settings.screenSamples + hitSamples) / 64, 1]);
            expect(workgroups('Split RC resolveHitGrid')).toEqual([solver.hitGrid!.settings.cells / 64, 1]);
        }
        expect(technique.counters['rays a frame at most']).toBe(solver.rays.grid!.lanes + hitSamples);
        expect(technique.counters['hit grid cells']).toBe(2 ** 18);
        // The default grid responds to changes, so its cells keep their place: 12 MiB.
        expect(solver.hitGrid!.settings.changeKeptSamples).toBe(1);
        expect(solver.respondsToChanges).toBe(true);
        const defaultGridBytes = hitGridBytes(2 ** 18, hitGridCellWords(DEFAULT_SPLIT_RC_HIT_GRID));
        expect(technique.counters['hit grid GPU memory (bytes)']).toBe(defaultGridBytes);
        expect(solver.memory.hitGrid).toBe(defaultGridBytes);
        // Its counts are the world cache's two words at the probe storage's end.
        const layout = splitRcLayout(resolveSplitRcSettings());
        expect(solver.probes.storageLayout.surfaceLightCounts).toEqual({ start: probeStorageLayout(layout).words, words: SURFACE_LIGHT_COUNT_WORDS });
        // Its passes bind the ray grid's constants, the rays and the lanes, and its own grid.
        const lookup = device.bindGroups.filter((group) => group.label === 'Split RC hit grid look-up').at(-1)!;
        const bound = (lookup.entries as GPUBindGroupEntry[]).map((entry) => (entry.resource as GPUBufferBinding).buffer);
        expect(bound).toEqual([solver.rays.gridBuffer, solver.rays.buffers!.rays, solver.rays.buffers!.lanes, solver.hitGrid!.cells]);
    });

    it("reacting to changes adds no buffer and no pass, and changes only the grid's own: its size and its two modules", async () => {
        const run = async (hitGrid: SplitRcOptions['hitGrid']) => {
            const prepared = await preparedTechnique({ bounceSource: 'hit-grid', hitSamples: 4096, hitGrid }, { current: null });
            const passes: string[][] = [];
            for (let frame = 0; frame < 3; frame++) passes.push(prepared.runFrame());
            return { prepared, passes, buffers: prepared.device.bufferShapes, shaders: prepared.device.shaders };
        };
        // Without the response, and with it as the default has it (one sample kept).
        const plain = await run({ changeKeptSamples: null });
        const reacting = await run({});
        expect(reacting.prepared.technique.solver!.hitGrid!.settings.changeKeptSamples).toBe(1);
        // The same buffers, but the grid is larger by its cells' place words.
        const gridShape = (cells: number, cellWords: number) => `Split RC hit grid ${hitGridBytes(cells, cellWords)} ${GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST}`;
        const cells = DEFAULT_SPLIT_RC_HIT_GRID.cells;
        expect(plain.buffers.filter((shape) => shape.startsWith('Split RC hit grid'))).toEqual([gridShape(cells, 10)]);
        expect(reacting.buffers.filter((shape) => shape.startsWith('Split RC hit grid'))).toEqual([gridShape(cells, 12)]);
        expect(reacting.buffers.filter((shape) => !shape.startsWith('Split RC hit grid'))).toEqual(plain.buffers.filter((shape) => !shape.startsWith('Split RC hit grid')));
        expect(reacting.passes).toEqual(plain.passes);
        // Every shader module the plain grid made is made again as it was, but the grid's two: their cells are
        // longer, and the update's claim and resolve keep and read the place.
        const label = (shader: string) => shader.split('\n', 1)[0];
        const gridModules = ['Split RC hit grid look-up', 'Split RC hit grid update'];
        expect(reacting.shaders.filter((shader) => !plain.shaders.includes(shader)).map(label).sort()).toEqual(gridModules);
        expect(plain.shaders.filter((shader) => !reacting.shaders.includes(shader)).map(label).sort()).toEqual(gridModules);
        // The frame's changes reach the frame constants for the grid alone too: the history does not respond here.
        const solver = reacting.prepared.technique.solver!;
        expect(solver.history.changeKeptRays).toBeNull();
        expect(solver.respondsToChanges).toBe(true);
        expect(plain.prepared.technique.solver!.respondsToChanges).toBe(false);
    });

    it('makes one buffer more than the cascades\' own bounce, the grid, at the size its settings ask', async () => {
        const run = async (settings: SplitRcOptions) => {
            const prepared = await preparedTechnique({ fusedTrace: false, ...settings }, { current: null });
            for (let frame = 0; frame < 3; frame++) prepared.runFrame();
            return prepared.device.buffers;
        };
        const cascades = await run({});
        const grid = await run({ bounceSource: 'hit-grid', hitGrid: { cells: 4096 } });
        expect(grid.filter((label) => !cascades.includes(label))).toEqual(['Split RC hit grid']);
        expect([...grid].sort()).toEqual([...cascades, 'Split RC hit grid'].sort());
        const device = recordingDevice();
        const solver = await SplitRadianceCascades.create(device, { secondBounce: true, bounceSource: 'hit-grid', hitGrid: { cells: 4096 } });
        expect(solver.hitGrid!.cells.size).toBe(hitGridBytes(4096, hitGridCellWords(DEFAULT_SPLIT_RC_HIT_GRID)));
        expect(solver.hitGrid!.settings.cells).toBe(4096);
    });

    it("changes nothing for any other source: the same buffers and the same shader texts with the hit grid's settings given as without", async () => {
        const sources: SplitRcOptions[] = [
            { secondBounce: false },
            {},
            { fusedTrace: false },
            { bounceSource: 'world-cache' },
            { bounceSource: 'network' },
            { bounceSource: 'network', hitSamples: 4096 },
            { bounceSource: 'hit-grid', secondBounce: false },
        ];
        for (const settings of sources) {
            const run = async (extra: SplitRcOptions) => {
                const lookup = { current: settings.bounceSource === 'world-cache' ? fakeLookup('cache') : null };
                const prepared = await preparedTechnique({ ...settings, ...extra }, lookup);
                for (let frame = 0; frame < 20; frame++) prepared.runFrame();
                return { buffers: prepared.device.bufferShapes, shaders: prepared.device.shaders, kernels: prepared.recorded.kernels.map((kernel) => kernel.code) };
            };
            const without = await run({});
            const withGridSettings = await run({ hitGrid: { cells: 1024, cellSize: 0.5, maxSamples: 16, maxAge: 30, screenSamples: 100 } });
            expect(withGridSettings, JSON.stringify(settings)).toEqual(without);
            expect(without.buffers.some((shape) => shape.startsWith('Split RC hit grid'))).toBe(false);
            expect(without.shaders.some((code) => code.includes('hitGrid'))).toBe(false);
        }
    });

    it('refuses the fused trace in the solver, says once that the technique overrules it, and checks its settings before anything is made', async () => {
        await expect(SplitRadianceCascades.create(recordingDevice(), { secondBounce: true, bounceSource: 'hit-grid', fusedTrace: true })).rejects.toThrow(/separate passes only/);
        const { technique, recorded } = await preparedTechnique({ bounceSource: 'hit-grid', fusedTrace: true }, { current: null });
        expect(technique.tracePath).toBe('separate');
        expect(recorded.warnings).toHaveLength(1);
        expect(recorded.warnings[0]).toMatch(/fusedTrace: true is ignored/);
        const device = recordingDevice();
        await expect(SplitRadianceCascades.create(device, { secondBounce: true, bounceSource: 'hit-grid', hitGrid: { cells: 1000 } })).rejects.toThrow(RangeError);
        expect(deviceRecords.get(device)!.buffers).toEqual([]);
        // Ignored, and so not checked, with any other source.
        await expect(SplitRadianceCascades.create(recordingDevice(), { secondBounce: true, hitGrid: { cells: 1000 } })).resolves.toBeDefined();
    });

    it('declares the grid in its largest binding when the grid is the largest buffer', () => {
        const small = { maxProbes: 1024, secondBounce: true, bounceSource: 'hit-grid', hitGrid: { cells: 2 ** 22 } } as const;
        const gridBytes = hitGridBytes(2 ** 22, hitGridCellWords(DEFAULT_SPLIT_RC_HIT_GRID));
        expect(splitRcLargestBindingBytes(small)).toBe(gridBytes);
        expect(splitRcLargestBufferBytes(small)).toBe(gridBytes);
        expect(splitRcLargestBindingBytes({ ...small, bounceSource: 'cascades' })).toBeLessThan(gridBytes);
        // Without the response the grid is smaller by its cells' place words, and so is the binding.
        const withoutResponse = { ...small, hitGrid: { ...small.hitGrid, changeKeptSamples: null } };
        expect(splitRcLargestBindingBytes(withoutResponse)).toBe(hitGridBytes(2 ** 22, hitGridCellWords({ changeKeptSamples: null })));
    });
});

/**
 * What every source but the hit grid compiles and makes, as a fingerprint: a SHA-256 of its shader
 * modules (label and code), the platform kernels it asks for, the network's hooks and its buffers
 * (label, size and usage), over 20 frames of the fake device. The hit grid was added without
 * touching any of them; this keeps it so. The test above compares one build with another and would
 * not see a change both share; this one would.
 *
 * When one of these sources changes on purpose (a shader of the cascades, a buffer of the network),
 * this test fails and prints the new fingerprint: check that the change is the one meant, then put
 * the printed value in `FINGERPRINTS`, in the same commit.
 *
 * Updated 2026-12-17 for the shared motionKeptRays frame word in padding and the motion
 * branches in history aging and projection. The buffers are unchanged.
 * Previously moved 2026-12-17 for plain reads of the probe storage (pmndrs/gi#263): the shading, merge and
 * ray passes, which only read it, now take `SplitRcProbes.readingShaderHead` (the storage as plain
 * `u32`, without the functions that write). Every other module's text is unchanged; what a thread
 * reads is the same. Moved before on 2026-12-14 for `bounceFromScreenProbes` (pmndrs/gi#157).
 */
const FINGERPRINTS: Record<string, string> = {
    'second bounce off': '3c908ff10b83c5a644ca7543cc103c7bd1325ea1e1406c2e22bc90e90d19c022',
    'cascades, fused': '574a708d91d87ed2bc9499a2c0761009a56fc30fe9b394ba5cd55cc90ce020c2',
    'cascades, separate passes': '6daa2a6b739fdfb010f0a43968ba36e62a9579ee0d11d6c1c93a562053f3f6da',
    'world cache': 'a4cb490ee347d9d2f88b08e84efcae858601a85f60ef4eb0522acf663aecbc2f',
    network: '68ae61821ae6f3159101038f007ba5aa9f6e7edf25dfb2eef5c91beae42864e5',
    'network with 4,096 training rays': '8334e962a61b054ceaea3964923f374c96c5e20f571c7e8e8b3d34ad2c2e37cc',
};

/**
 * The hit grid's own shader modules (label and code) and buffer (label, size and usage), with the response
 * to changes turned off (`changeKeptSamples: null`; the default keeps one sample since DECISIONS
 * 2026-12-09), over 20 frames of the fake device. The response's cells keep their place in two more
 * words and its passes read and write them; a grid without it must be what it was before the response
 * existed, so that turning the response off takes all of its cost away. The value was computed from the
 * code of c695b7aa, main before the response (`packages/radiance-cascades` has not changed on main
 * since), with this test run on it; the branch's code with the response off gives the same. It moved
 * once since, for one comment line in the shaders' shared math (`wgsl/math.ts`: the bounce probes'
 * level names the `secondaryLevelsCoarser` setting), as `FINGERPRINTS` did; with that line as it was,
 * the old value e4d00564… still comes out. It moved again, with `FINGERPRINTS`, for the level-of-detail
 * bias (`adaptiveLevels`, 2026-12-11): the shared head gained the bias's word, constant and function, and
 * the probe storage one word; the value before was ef832bbe…. And once more, with `FINGERPRINTS`, for
 * `bounceFromScreenProbes` (pmndrs/gi#157, 2026-12-14): the shared head gained the setting's constant; the
 * value before was 45606eea…. On 2026-12-17 the shared frame struct gained motionKeptRays
 * in its padding. The grid itself is unchanged from 2f4e0039….
 */
const HIT_GRID_WITHOUT_RESPONSE_FINGERPRINT = 'c060c4185ff42c97547ba5dc027dcda2c9ec03b2a69ec8b8bb598990e37cc4e6';

describe("Split RC's hit grid without the response to changes: as before the response existed", () => {
    it('compiles and makes what the grid compiled and made before the response', async () => {
        const prepared = await preparedTechnique({ bounceSource: 'hit-grid', hitSamples: 4096, hitGrid: { changeKeptSamples: null } }, { current: null });
        for (let frame = 0; frame < 20; frame++) prepared.runFrame();
        const isGrid = (text: string) => text.startsWith('Split RC hit grid');
        const made = { shaders: prepared.device.shaders.filter(isGrid), buffers: prepared.device.bufferShapes.filter(isGrid) };
        expect(made.shaders).toHaveLength(2);
        expect(made.buffers).toHaveLength(1);
        // Line ends as \n whatever the checkout's: the code is read from source files.
        const found = createHash('sha256').update(JSON.stringify(made).replaceAll('\\r\\n', '\\n')).digest('hex');
        expect(found).toBe(HIT_GRID_WITHOUT_RESPONSE_FINGERPRINT);
    });
});

describe('Split RC with the 16-bit light storage (pmndrs/gi#148)', () => {
    it('makes the same buffers, the merged light and the maps at half the bytes, on both paths', async () => {
        for (const fusedTrace of [true, false]) {
            const shapes = async (lightStorage: 'float32' | 'float16') => {
                const prepared = await preparedTechnique({ fusedTrace, lightStorage }, { current: null });
                for (let frame = 0; frame < 3; frame++) prepared.runFrame();
                // Each shape is the label, the size and the usage, split by spaces; labels hold spaces too.
                return prepared.device.bufferShapes.map((shape) => {
                    const words = shape.split(' ');
                    const usage = Number(words.pop());
                    const size = Number(words.pop());
                    return { label: words.join(' '), size, usage };
                });
            };
            const full = await shapes('float32');
            const half = await shapes('float16');
            expect(half.map(({ label, usage }) => `${label} ${usage}`)).toEqual(full.map(({ label, usage }) => `${label} ${usage}`));
            half.forEach(({ label, size }, index) => {
                const halved = label === 'Split RC merged light' || label === 'Split RC irradiance maps';
                expect(size, label).toBe(halved ? full[index].size / 2 : full[index].size);
            });
            expect(half.some(({ label }) => label === 'Split RC merged light')).toBe(true);
        }
    });
});

describe("Split RC bounce source: the other sources' shaders and buffers, fingerprinted", () => {
    const configurations: Record<string, SplitRcOptions> = {
        'second bounce off': { secondBounce: false },
        'cascades, fused': {},
        'cascades, separate passes': { fusedTrace: false },
        'world cache': { bounceSource: 'world-cache' },
        network: { bounceSource: 'network' },
        'network with 4,096 training rays': { bounceSource: 'network', hitSamples: 4096 },
    };

    it('compiles and makes what it made when the fingerprints were taken', async () => {
        const found: Record<string, string> = {};
        for (const [name, settings] of Object.entries(configurations)) {
            const calls: EngineCalls = { options: null, infer: [], trainSteps: 0, uploads: 0 };
            vi.mocked(loadMlp).mockReset();
            vi.mocked(loadMlp).mockResolvedValue(fakeMlp(calls));
            const lookup = { current: settings.bounceSource === 'world-cache' ? fakeLookup('cache') : null };
            const prepared = await preparedTechnique(settings, lookup);
            for (let frame = 0; frame < 20; frame++) prepared.runFrame();
            const made = {
                shaders: prepared.device.shaders,
                kernels: prepared.recorded.kernels.map((kernel) => kernel.code),
                hooks: [calls.options?.trainHooks ?? null, calls.options?.inferHooks ?? null],
                buffers: prepared.device.bufferShapes,
            };
            // Line ends as \n whatever the checkout's: the code is read from source files.
            found[name] = createHash('sha256').update(JSON.stringify(made).replaceAll('\\r\\n', '\\n')).digest('hex');
        }
        expect(found).toEqual(FINGERPRINTS);
    });
});
