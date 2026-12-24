/**
 * Storage buffers per shader stage in every pipeline gi builds
 * (pmndrs/gi#49). Chrome on Apple GPUs allows 10 (the M5 Pro), so no
 * pipeline any technique or the platform can make may bind more.
 *
 * Every pipeline is made on a fake device in Node and counted
 * (packages/core/src/platform/testing/storage-inventory.ts), with and without subgroups (the
 * kernels' two paths):
 *
 * - the radiance cache in every combination of the settings that change what
 *   its pipelines bind. Those are found by trying every discrete setting
 *   (`worldCache`, `cellShading`, `secondBounce`, `neuralCache` with the
 *   network's own pipelines, SSGI, the denoiser and the probe filter among
 *   them) from several starting points, and must be the ones listed in
 *   CACHE_BINDING_AXES, which are crossed;
 * - DDGI the same way; the platform's pipelines made after `prepare` (mesh
 *   packing, ray batches, the SH export);
 * - Split RC with and without its second bounce, as a technique on each of
 *   its two trace paths (one fused kernel, or separate passes), and with its
 *   own hit grid as the bounce's source and training rays from hits; since
 *   pmndrs/gi#129 it has no stand-alone transport to count. Everything
 *   fits WebGPU's default of 8 but the fused kernel with the second bounce,
 *   which binds 9 (DECISIONS 2026-11-29). The technique takes that kernel
 *   only where the device allows it, so it declares no count; what it does
 *   declare is the size of its largest buffer;
 * - a guard: every source file in packages/ that makes a pipeline is listed
 *   here, as counted (its pipelines must turn up in an inventory) or as
 *   binding no storage buffers (its source must declare none). A new file
 *   that makes pipelines fails until it is added.
 *
 * `GI_STORAGE_INVENTORY=1 pnpm vitest run storage-buffers` prints the
 * inventory: per configuration the worst pipeline and every pipeline over 8
 * (three's own device), and the settings found to change bindings.
 */

import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { GIPlatformImpl } from '@pmndrs/gi-core/platform/gi-platform';
import { GpuMeshPacker } from '@pmndrs/gi-core/platform/scene/gpu-mesh-packing';
import { createInventoryGpu, describeOver, recordComputePipelines, worstPipeline, type InventoryPipeline } from '@pmndrs/gi-core/platform/testing/storage-inventory';
import { TraceBatchKernel } from '@pmndrs/gi-core/platform/trace/trace-gpu';
import { DDGITechnique, type DDGITechniqueOptions } from '@pmndrs/gi-ddgi/ddgi-technique';
import { exportIrradianceSH } from '@pmndrs/gi-ddgi/irradiance-sh';
import { DEFAULT_DDGI_SETTINGS, type DDGISettingsInput } from '@pmndrs/gi-ddgi/settings';
import { createLightPair } from '@pmndrs/gi-cache/light-pair';
import { loadMlp } from '@pmndrs/gi-cache/neural-cache/mlp-loader';
import { RADIANCE_CACHE_STORAGE_BUFFERS_PER_STAGE, RadianceCacheTechnique } from '@pmndrs/gi-cache/radiance-cache-technique';
import { DEFAULT_RADIANCE_CACHE_SETTINGS, type RadianceCacheSettings } from '@pmndrs/gi-cache/settings';
import { SplitRadianceCascades, splitRcHistoryCutBin, splitRcLargestBindingBytes, splitRcLargestBufferBytes } from '@pmndrs/gi-radiance-cascades/solver';
import { SplitRcTechnique } from '@pmndrs/gi-radiance-cascades/technique';
import { SPLIT_RC_LOW_MEMORY } from '@pmndrs/gi-radiance-cascades/presets';

/**
 * WebGPU's flag objects, which a browser defines as globals and Node doesn't. gi's own code never
 * reads them (its files import in Node), but `@pmndrs/motion-vectors` does when its passes are
 * made (the cache's cut detection), so the inventory device needs them. The values are the
 * WebGPU specification's.
 */
const WEBGPU_FLAG_GLOBALS = {
    GPUBufferUsage: { MAP_READ: 0x1, MAP_WRITE: 0x2, COPY_SRC: 0x4, COPY_DST: 0x8, INDEX: 0x10, VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200 },
    GPUTextureUsage: { COPY_SRC: 0x1, COPY_DST: 0x2, TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8, RENDER_ATTACHMENT: 0x10 },
    GPUShaderStage: { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 },
    GPUMapMode: { READ: 0x1, WRITE: 0x2 },
} as const;
for (const [name, flags] of Object.entries(WEBGPU_FLAG_GLOBALS)) {
    if (!(name in globalThis)) Object.defineProperty(globalThis, name, { value: flags, configurable: true });
}

/** The most storage buffers per stage Chrome gives on Apple GPUs (M5 Pro, 2026-11-26). */
const APPLE_STORAGE_BUFFERS_PER_STAGE = 10;
/** What a device three.js makes itself has (WebGPU's default; NOTES). DDGI fits it, and so does Split RC on its separate passes. */
const DEFAULT_STORAGE_BUFFERS_PER_STAGE = 8;

/** The optional sibling the neural tail runs on, where this checkout has it at its pin; null otherwise. */
const mlp = await loadMlp().catch(() => null);

const FEATURE_SETS = [
    { name: 'subgroups', features: ['subgroups', 'shader-f16', 'timestamp-query'] },
    { name: 'no subgroups', features: ['timestamp-query'] },
] as const;

const DDGI_VOLUME = { center: [0, 1.5, 0] as [number, number, number], size: [4, 3, 4] as [number, number, number], spacing: 1 };

const printing = process.env.GI_STORAGE_INVENTORY === '1';

/** Every pipeline label any inventory in this file recorded, for the guard at the end. */
const seenLabels = new Set<string>();

/** Every compute pipeline `build` makes on a fresh inventory device. */
async function inventory(features: readonly string[], build: (device: GPUDevice) => Promise<void>): Promise<InventoryPipeline[]> {
    const gpu = createInventoryGpu(features);
    const pipelines = recordComputePipelines(gpu.device);
    await build(gpu.device);
    for (const pipeline of pipelines) seenLabels.add(pipeline.label);
    return pipelines;
}

/** What two runs compare to tell whether a setting changed bindings: each pipeline and its storage buffers. */
function bindingSignature(pipelines: readonly InventoryPipeline[]): string {
    return pipelines
        .map((pipeline) => `${pipeline.label}|${pipeline.buffers.map((buffer) => buffer.name).join(',')}`)
        .sort()
        .join('\n');
}

function print(title: string, pipelines: readonly InventoryPipeline[]): void {
    if (!printing) return;
    const worst = worstPipeline(pipelines);
    const over8 = describeOver(pipelines, DEFAULT_STORAGE_BUFFERS_PER_STAGE);
    console.log([`== ${title}: ${pipelines.length} pipelines, worst ${worst?.storageBuffers ?? 0} (${worst?.label ?? 'none'})`, ...over8.map((line) => `   ${line}`)].join('\n'));
}

/** A discrete setting: its values, the default first. */
interface Axis<C> {
    readonly name: string;
    readonly values: readonly unknown[];
    readonly apply: (configuration: C, value: unknown) => C;
}

/** Every combination of the axes' values. */
function crossProduct<C>(start: C, axes: readonly Axis<C>[]): C[] {
    let configurations = [start];
    for (const axis of axes) configurations = configurations.flatMap((configuration) => axis.values.map((value) => axis.apply(configuration, value)));
    return configurations;
}

/**
 * The axes whose values change what some pipeline binds, from any of
 * `bases`: each value of each axis is tried on each base and compared with it.
 */
async function bindingAxes<C>(
    bases: readonly C[],
    axes: readonly Axis<C>[],
    run: (configuration: C) => Promise<InventoryPipeline[]>,
    allowed: (configuration: C) => boolean = () => true,
): Promise<Set<string>> {
    const found = new Set<string>();
    for (const base of bases) {
        const reference = bindingSignature(await run(base));
        for (const axis of axes) {
            if (found.has(axis.name)) continue;
            for (const value of axis.values) {
                const configuration = axis.apply(base, value);
                if (allowed(configuration) && bindingSignature(await run(configuration)) !== reference) {
                    found.add(axis.name);
                    break;
                }
            }
        }
    }
    return found;
}

/** An axis per boolean of `defaults`, named after its key. */
function booleanAxes<C>(defaults: object, set: (configuration: C, key: string, value: unknown) => C): Axis<C>[] {
    return Object.entries(defaults)
        .filter(([, value]) => typeof value === 'boolean')
        .map(([key, value]) => ({ name: key, values: [value, !value], apply: (configuration: C, next: unknown) => set(configuration, key, next) }));
}

// ---------------------------------------------------------------- the radiance cache

interface CacheConfiguration {
    readonly settings: Partial<RadianceCacheSettings>;
    /** DDGI stacked under the cache (what `secondBounce: 'auto'` and `'fallback'` read). */
    readonly ddgiBelow: boolean;
}

function cacheSetting(configuration: CacheConfiguration, key: string, value: unknown): CacheConfiguration {
    return { ...configuration, settings: { ...configuration.settings, [key]: value } };
}

function cacheSubSetting(group: 'sharc' | 'neural', key: string) {
    return (configuration: CacheConfiguration, value: unknown): CacheConfiguration => ({
        ...configuration,
        settings: { ...configuration.settings, [group]: { ...configuration.settings[group], [key]: value } },
    });
}

function cacheAxes(entries: readonly (readonly [string, readonly unknown[]])[], apply: (name: string) => Axis<CacheConfiguration>['apply'], prefix = ''): Axis<CacheConfiguration>[] {
    return entries.map(([name, values]) => ({ name: `${prefix}${name}`, values, apply: apply(name) }));
}

/** Every discrete setting of the cache, of its SHaRC world cache and of its neural tail, and DDGI below it. */
const CACHE_AXES: readonly Axis<CacheConfiguration>[] = [
    ...booleanAxes<CacheConfiguration>(DEFAULT_RADIANCE_CACHE_SETTINGS, cacheSetting),
    ...cacheAxes(
        [
            ['worldCache', ['gi1-hash-grid', 'sharc']],
            ['cellShading', ['per-hit', 'budgeted']],
            ['secondBounce', ['auto', 'gi1-rays', 'fallback', 'shared-cell']],
            ['neuralCache', ['off', 'tail']],
            ['denoiserHistoryClamp', ['neighbourhood', 'none']],
            ['probeBlend', ['running-mean', 'capsaicin-hysteresis']],
            ['emptyCellFill', ['keep-previous', 'capsaicin']],
            // Numbers whose 0 turns a part off.
            ['cellChangeResetHistory', [0, 8]],
            ['ssgiHistoryFrames', [DEFAULT_RADIANCE_CACHE_SETTINGS.ssgiHistoryFrames, 0]],
            ['fallbackIndirectSampleCount', [4, 0, 16]],
        ],
        (name) => (configuration, value) => cacheSetting(configuration, name, value),
    ),
    ...cacheAxes(
        [
            ['normalBins', [true, false]],
            ['pyramid', [true, false]],
            ['cacheTail', [true, false]],
            ['changeReset', [true, false]],
            ['fallbackLevels', [3, 0]],
            ['bounceRays', [2, 0, 1]],
        ],
        (name) => cacheSubSetting('sharc', name),
        'sharc.',
    ),
    ...cacheAxes(
        [
            ['network', ['compact', 'default']],
            ['precision', ['auto', 'f16', 'f32']],
            ['ema', ['off', 'warmup', 'plain']],
            ['screenStride', [8, 0]],
        ],
        (name) => cacheSubSetting('neural', name),
        'neural.',
    ),
    { name: 'ddgiBelow', values: [false, true], apply: (configuration, value) => ({ ...configuration, ddgiBelow: value as boolean }) },
];

/**
 * The settings that change the cache's bindings, as found on 2026-11-27.
 * The test finds them again and fails if the set moved, so a new one gets
 * crossed with the others. `useMultibounce` since P6.6 (register D67, merged
 * 2026-11-28): prepared without it, the hash grid's three second-bounce
 * passes, E10's pass and the neural tail aren't made, and the other passes
 * are built without their indirect lines (same bindings, fewer pipelines).
 * `cutDetection` since pmndrs/gi#100: prepared with it, `@pmndrs/motion-vectors`'
 * three pipelines are made too (their own layouts; the cache's are untouched).
 * `motionFromDepth` and `motionFromDepthAlways` since #100's last piece: prepared
 * with either, the same `MotionFromDepth` pipeline (shared with `cutDetection`'s).
 */
const CACHE_BINDING_AXES = ['ssgi', 'worldCache', 'secondBounce', 'neuralCache', 'ddgiBelow', 'useMultibounce', 'cutDetection', 'motionFromDepth', 'motionFromDepthAlways'];

async function cachePipelines(configuration: CacheConfiguration, features: readonly string[]): Promise<InventoryPipeline[]> {
    return inventory(features, async (device) => {
        const platform = new GIPlatformImpl(device);
        const technique = platform.addTechnique(new RadianceCacheTechnique(configuration.settings));
        if (configuration.ddgiBelow) {
            const ddgi = platform.addTechnique(new DDGITechnique({ volume: DDGI_VOLUME }));
            platform.setFallback(technique, ddgi);
        }
        await platform.prepare();
        platform.dispose();
    });
}

function describeCache(configuration: CacheConfiguration): string {
    const settings = Object.entries(configuration.settings).map(([key, value]) => `${key}=${typeof value === 'object' ? JSON.stringify(value) : String(value)}`);
    if (configuration.ddgiBelow) settings.push('DDGI below');
    return settings.length > 0 ? settings.join(', ') : 'defaults';
}

// ---------------------------------------------------------------- DDGI

interface DDGIConfiguration {
    readonly settings: DDGISettingsInput;
    readonly options: DDGITechniqueOptions;
}

function ddgiSetting(configuration: DDGIConfiguration, key: string, value: unknown): DDGIConfiguration {
    return { ...configuration, settings: { ...configuration.settings, [key]: value } as DDGISettingsInput };
}

function ddgiOption(key: keyof DDGITechniqueOptions) {
    return (configuration: DDGIConfiguration, value: unknown): DDGIConfiguration => ({ ...configuration, options: { ...configuration.options, [key]: value } });
}

const LIGHT_GROUPS = { count: 2, weights: [[1, 1, 1], [1, 1, 1]], environmentWeight: [1, 1, 1] };

function ddgiVolumes(configuration: DDGIConfiguration, value: unknown): DDGIConfiguration {
    const settings: Record<string, unknown> = { ...configuration.settings };
    delete settings.volume;
    delete settings.volumes;
    if (value === 'one') settings.volume = DDGI_VOLUME;
    else if (value === 'two') settings.volumes = [DDGI_VOLUME, { ...DDGI_VOLUME, center: [6, 1.5, 0], priority: 1 }];
    else settings.volume = { ...DDGI_VOLUME, follow: 'camera' };
    return { ...configuration, settings: settings as unknown as DDGISettingsInput };
}

/** Every discrete setting and option of DDGI. */
const DDGI_AXES: readonly Axis<DDGIConfiguration>[] = [
    ...booleanAxes<DDGIConfiguration>(DEFAULT_DDGI_SETTINGS, ddgiSetting),
    { name: 'lightGroups', values: [null, LIGHT_GROUPS], apply: (configuration, value) => ddgiSetting(configuration, 'lightGroups', value) },
    { name: 'volumes', values: ['one', 'two', 'camera'], apply: ddgiVolumes },
    { name: 'directLight', values: ['deferred', 'inline'], apply: ddgiOption('directLight') },
    { name: 'reduction', values: [undefined, 'workgroup'], apply: ddgiOption('reduction') },
    { name: 'directWorkList', values: [undefined, 'atomics'], apply: ddgiOption('directWorkList') },
];

/** What DDGI refuses at prepare: light groups and the sun layer need direct light deferred (settings.ts). */
function ddgiAllowed(configuration: DDGIConfiguration): boolean {
    const layers = configuration.settings.lightGroups != null || configuration.settings.sunLayer === true;
    return !(layers && configuration.options.directLight === 'inline');
}

/** The settings that change DDGI's bindings, as found on 2026-11-27 (the test finds them again). */
const DDGI_BINDING_AXES = ['lightGroups', 'sunLayer', 'volumes', 'directLight', 'reduction', 'directWorkList'];

async function ddgiPipelines(configuration: DDGIConfiguration, features: readonly string[]): Promise<InventoryPipeline[]> {
    return inventory(features, async (device) => {
        const platform = new GIPlatformImpl(device);
        platform.addTechnique(new DDGITechnique(configuration.settings, configuration.options));
        await platform.prepare();
        platform.dispose();
    });
}

// ---------------------------------------------------------------- Split RC

/** What a WebGPU device made with default limits binds of a storage buffer at once, and the largest buffer it makes. */
const DEFAULT_BINDING_BYTES = 128 * 1024 * 1024;
const DEFAULT_BUFFER_BYTES = 256 * 1024 * 1024;

/**
 * What Split RC's fused trace-and-deposit kernel binds with the second
 * bounce: the platform's tracer and scene (5), the probe storage, the lanes,
 * the history and last frame's merged light. One over the default
 * (DECISIONS 2026-11-29); without the bounce it binds 8.
 */
const SPLIT_RC_FUSED_WITH_BOUNCE = 9;

/** A small probe store: what a pipeline binds does not depend on how many probes there are. */
const SPLIT_RC_PROBES = { maxProbes: 4096 };

/** Split RC as a technique on the platform: the solver's passes and the platform's tracer, on the trace path asked for. */
async function splitRcTechniquePipelines(secondBounce: boolean, fusedTrace: boolean, features: readonly string[], lightStorage: 'float32' | 'float16' = 'float32'): Promise<InventoryPipeline[]> {
    return inventory(features, async (device) => {
        const platform = new GIPlatformImpl(device);
        const technique = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_RC_PROBES, secondBounce, fusedTrace, lightStorage }));
        await platform.prepare();
        expect(technique.tracePath).toBe(fusedTrace ? 'fused' : 'separate');
        platform.dispose();
    });
}

/** Split RC as a technique with its own hit grid as the bounce's source, training rays from hits and the grid's response to changes, which the grid has by default (separate passes only). */
async function splitRcHitGridPipelines(features: readonly string[]): Promise<InventoryPipeline[]> {
    return inventory(features, async (device) => {
        const platform = new GIPlatformImpl(device);
        const technique = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_RC_PROBES, bounceSource: 'hit-grid', hitSamples: 4096 }));
        await platform.prepare();
        expect(technique.bounceSource).toBe('hit-grid');
        expect(technique.tracePath).toBe('separate');
        platform.dispose();
    });
}

// ---------------------------------------------------------------- the guard

/** packages/, from this file. */
const PACKAGES = fileURLToPath(new URL('../../', import.meta.url));

/** A call that makes a pipeline (a mention in a comment has no `(` after the name). */
const MAKES_PIPELINE = /\bcreate(Compute|Render)Pipeline(Async)?\s*\(/;

/**
 * Every source file that makes pipelines, and how this test covers it: a
 * pattern its pipelines' labels match in some inventory above, or
 * `'no storage buffers'` when its pipelines bind only textures and uniforms
 * (checked: the file declares no storage buffer).
 */
const PIPELINE_SOURCES: Readonly<Record<string, RegExp | 'no storage buffers'>> = {
    'cache/src/light-pair.ts': /^radiance-cache\/light-pair\/(scatter|smooth)$/,
    'core/src/platform/compute/gpu-compute.ts': /gi\/indirect-args|gi\/compaction/,
    'core/src/platform/compute/scan.ts': /gi\/(scan |compaction)/,
    'core/src/platform/kernel-builder.ts': /radiance-cache\/|ddgi\/|split-rc\//,
    'core/src/platform/scene/gpu-mesh-packing.ts': /gi mesh pack/,
    'core/src/platform/scene/gpu-pose-copy.ts': /gi\/pose-copy/,
    'core/src/platform/screen/screen-history.ts': /gi\/screen-history/,
    'core/src/platform/screen/screen-inputs-view.ts': 'no storage buffers',
    'core/src/platform/screen/ssgi.ts': /ssgi/,
    'core/src/platform/sky/platform-sky.ts': /gi sky /,
    'core/src/platform/textures/texture-store.ts': /gi\/texture-store/,
    'core/src/platform/trace/trace-gpu.ts': /batch (closest|any)/,
    'ddgi/src/irradiance-sh.ts': /export-sh/,
    'radiance-cascades/src/bounce.ts': /^Split RC (requestHitProbes|generateHitRays|addBounceLight)$/,
    'radiance-cascades/src/deposits.ts': /^Split RC (ageHistory|depositRays|depositHitRays)$/,
    'radiance-cascades/src/hit-grid.ts': /^Split RC (addHitGridLight|fillHitGrid|resolveHitGrid)$/,
    'radiance-cascades/src/merge.ts': /^Split RC mergeCascade$/,
    'radiance-cascades/src/positions.ts': /^Split RC world positions$/,
    'radiance-cascades/src/probes.ts': /^Split RC (clearTables|request(Kept|Pixel|Parent)Probes|assignSlots|listFreeSlots)$/,
    'radiance-cascades/src/rays.ts': /^Split RC (clearProbeRays|countRays|sumRaysIntoParents|assignRuns|generateRays)$/,
    'radiance-cascades/src/shading.ts': /^Split RC (projectIrradiance|shadePixels)$/,
    'three/src/instance-id-resolve.ts': 'no storage buffers',
};

/** Pipelines from dependencies, made on our device through the files above: the labels they must show up under. */
const DEPENDENCY_PIPELINES: Readonly<Record<string, RegExp>> = {
    // The platform's mesh trees (H-PLOC with its sort and scan), deforming-mesh refits and top-level refit (pmndrs/gi#63).
    '@pmndrs/bvh@0.1.1 (GpuHplocBuilder)': /mesh trees hploc/,
    '@pmndrs/bvh@0.1.1 (GpuHplocBuilder: its radix sort)': /mesh trees sort/,
    '@pmndrs/bvh@0.1.1 (GpuHplocBuilder: its scan)': /mesh trees scan/,
    '@pmndrs/bvh@0.1.1 (GpuMeshRefit)': /^gi mesh refit /,
    '@pmndrs/bvh@0.1.1 (GpuBvhRefit)': /refit bvhRefit/,
    // Since step D the platform's trees are SceneTrees: its GPU top level's gather (reading the scene copy, its
    // instance source, in group 1) and its merged-identity pass (made with the GPU builder; gi merges nothing).
    '@pmndrs/bvh@0.1.1 (SceneTrees: GpuTopLevel gather)': /top level gather/,
    '@pmndrs/bvh@0.1.1 (SceneTrees: GpuMergedIdentity)': /merged identity/,
    'denoiser@2.1.0 (Gi1Denoiser)': /^gi1 /,
    // The cache's camera-cut detection (`cutDetection`, pmndrs/gi#100): camera motion from depth, and the cut count.
    '@pmndrs/motion-vectors@0.1.1 (MotionFromDepth)': /^motion-camera$/,
    '@pmndrs/motion-vectors@0.1.1 (CutDetector)': /^motion-cut-(count|resolve)$/,
    // The cache's probe-mask mips (`FilterProbeMask`, pmndrs/gi#101): one ordered-fold kernel, compiled at prepare.
    '@pmndrs/downsampler@0.1.1 (Downsampler: the probe-mask mips)': /^downsampler exact:r32uint:/,
    ...(mlp ? { '@pathtracer/mlp (the neural tail)': /^nn / } : {}),
};

function sourceFiles(directory: string): string[] {
    return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
        const path = join(directory, entry.name);
        if (entry.isDirectory()) return entry.name === 'node_modules' || entry.name === 'testing' ? [] : sourceFiles(path);
        return entry.name.endsWith('.ts') && !entry.name.endsWith('.test.ts') && !entry.name.endsWith('.d.ts') ? [path] : [];
    });
}

// ---------------------------------------------------------------- tests

describe('storage buffers per shader stage in every pipeline gi builds (pmndrs/gi#49)', () => {
    it(`the radiance cache, every combination of the settings that change its bindings: at most ${APPLE_STORAGE_BUFFERS_PER_STAGE}`, { timeout: 300_000 }, async () => {
        const start: CacheConfiguration = { settings: {}, ddgiBelow: false };
        const bases: CacheConfiguration[] = [
            start,
            cacheSetting(start, 'worldCache', 'sharc'),
            cacheSetting(start, 'cellShading', 'budgeted'),
            { settings: { secondBounce: 'fallback' }, ddgiBelow: true },
            ...(mlp ? [cacheSetting(start, 'neuralCache', 'tail')] : []),
        ];
        const found = await bindingAxes(bases, CACHE_AXES, (configuration) => cachePipelines(configuration, FEATURE_SETS[0].features));
        if (printing) console.log(`radiance cache settings that change bindings: ${[...found].join(', ')}`);
        // Without the optional mlp the tail stays off, so it changes nothing.
        expect([...found].sort()).toEqual(CACHE_BINDING_AXES.filter((name) => mlp || name !== 'neuralCache').sort());

        const crossed = CACHE_AXES.filter((axis) => CACHE_BINDING_AXES.includes(axis.name));
        let worst = 0;
        const over: string[] = [];
        for (const { name: featureName, features } of FEATURE_SETS) {
            for (const configuration of crossProduct(start, crossed)) {
                const pipelines = await cachePipelines(configuration, features);
                const title = `radiance cache, ${describeCache(configuration)}, ${featureName}`;
                print(title, pipelines);
                // The configuration's own passes were made (a pass left out would go uncounted).
                const labels = pipelines.map((pipeline) => pipeline.label).join('\n');
                expect(labels, title).toMatch(configuration.settings.worldCache === 'sharc' ? /Sharc/ : /PopulateCells/);
                expect(labels, title).toMatch(/^gi1 /m);
                if (configuration.settings.ssgi) expect(labels, title).toMatch(/ssgi/i);
                // The tail extends GI-1.2's second bounce, so it is made only with multibounce at prepare (register D67).
                const tailMade = configuration.settings.neuralCache === 'tail' && mlp && configuration.settings.worldCache !== 'sharc' && configuration.settings.useMultibounce !== false;
                if (tailMade) expect(labels, title).toMatch(/^nn /m);
                if (configuration.settings.worldCache !== 'sharc') {
                    if (configuration.settings.useMultibounce === false) expect(labels, title).not.toMatch(/MultibounceCells/);
                    else expect(labels, title).toMatch(/PopulateMultibounceCells/);
                }
                over.push(...describeOver(pipelines, APPLE_STORAGE_BUFFERS_PER_STAGE).map((line) => `${title}: ${line}`));
                worst = Math.max(worst, worstPipeline(pipelines)?.storageBuffers ?? 0);
            }
        }
        expect(over).toEqual([]);
        // What the technique declares is its real need: the most any pass of any configuration binds.
        expect(worst).toBe(RADIANCE_CACHE_STORAGE_BUFFERS_PER_STAGE);
    });

    it('counts the optional lamp pair on its own device before technique preparation', async () => {
        const lamp = (giLightGroup: number) => ({ intensity: 1, color: { r: 1, g: 1, b: 1 }, userData: { giLightGroup } });
        const pipelines = await inventory([], async (device) => {
            const pair = createLightPair(device, 1280, 720, lamp(0), lamp(1));
            pair.dispose();
        });
        expect(pipelines.map(({ label, storageBuffers }) => [label, storageBuffers])).toEqual([
            ['radiance-cache/light-pair/scatter', 3],
            ['radiance-cache/light-pair/smooth', 1],
        ]);
    });

    it(`the radiance cache declares its ${APPLE_STORAGE_BUFFERS_PER_STAGE} in its requirements, so the platform reports it`, () => {
        expect(RADIANCE_CACHE_STORAGE_BUFFERS_PER_STAGE).toBeLessThanOrEqual(APPLE_STORAGE_BUFFERS_PER_STAGE);
        expect(new RadianceCacheTechnique().requirements.limits).toEqual({ maxStorageBuffersPerShaderStage: RADIANCE_CACHE_STORAGE_BUFFERS_PER_STAGE });
        const platform = new GIPlatformImpl(createInventoryGpu().device);
        platform.addTechnique(new RadianceCacheTechnique());
        expect(platform.limitNeeds).toEqual({ maxStorageBuffersPerShaderStage: RADIANCE_CACHE_STORAGE_BUFFERS_PER_STAGE });
        platform.dispose();
    });

    it(`DDGI, every combination of the settings that change its bindings: at most ${DEFAULT_STORAGE_BUFFERS_PER_STAGE}`, { timeout: 300_000 }, async () => {
        const start: DDGIConfiguration = { settings: { volume: DDGI_VOLUME }, options: {} };
        const bases = [start, ddgiSetting(start, 'lightGroups', LIGHT_GROUPS), ddgiOption('directLight')(start, 'inline')];
        const found = await bindingAxes(bases, DDGI_AXES, (configuration) => ddgiPipelines(configuration, FEATURE_SETS[0].features), ddgiAllowed);
        if (printing) console.log(`DDGI settings that change bindings: ${[...found].join(', ')}`);
        expect([...found].sort()).toEqual([...DDGI_BINDING_AXES].sort());

        const crossed = DDGI_AXES.filter((axis) => DDGI_BINDING_AXES.includes(axis.name));
        const over: string[] = [];
        for (const { name: featureName, features } of FEATURE_SETS) {
            for (const configuration of crossProduct(start, crossed).filter(ddgiAllowed)) {
                const title = `DDGI, ${JSON.stringify({ ...configuration.options, lightGroups: configuration.settings.lightGroups ? 2 : 0, sunLayer: configuration.settings.sunLayer ?? false, volumes: configuration.settings.volumes?.length ?? configuration.settings.volume?.follow ?? 1 })}, ${featureName}`;
                const pipelines = await ddgiPipelines(configuration, features);
                print(title, pipelines);
                expect(pipelines.map((pipeline) => pipeline.label).join('\n'), title).toMatch(/ddgi\/trace/);
                over.push(...describeOver(pipelines, DEFAULT_STORAGE_BUFFERS_PER_STAGE).map((line) => `${title}: ${line}`));
            }
        }
        expect(over).toEqual([]);
    });

    it(`Split RC: at most ${DEFAULT_STORAGE_BUFFERS_PER_STAGE}, but the fused kernel with the second bounce, which binds ${SPLIT_RC_FUSED_WITH_BOUNCE}`, async () => {
        for (const { name: featureName, features } of FEATURE_SETS) {
            for (const secondBounce of [false, true]) {
                const bounce = secondBounce ? 'second bounce' : 'no second bounce';

                // Split RC runs only on the platform since pmndrs/gi#129: its stand-alone transport, and the case that counted it, are gone.
                const separate = await splitRcTechniquePipelines(secondBounce, false, features);
                print(`Split RC technique, separate passes, ${bounce}, ${featureName}`, separate);
                const separateLabels = separate.map((pipeline) => pipeline.label).join('\n');
                expect(separateLabels).toMatch(/split-rc\/trace$/m);
                expect(separateLabels).toMatch(/^Split RC depositRays$/m);
                expect(describeOver(separate, DEFAULT_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);

                const fused = await splitRcTechniquePipelines(secondBounce, true, features);
                print(`Split RC technique, fused, ${bounce}, ${featureName}`, fused);
                // The fused kernel deposits, so the separate deposit passes are not made.
                expect(fused.map((pipeline) => pipeline.label).join('\n')).not.toMatch(/^Split RC depositRays$/m);
                const kernel = fused.filter((pipeline) => /split-rc\/trace-deposit$/.test(pipeline.label));
                expect(kernel).toHaveLength(1);
                expect(kernel[0].storageBuffers).toBe(secondBounce ? SPLIT_RC_FUSED_WITH_BOUNCE : DEFAULT_STORAGE_BUFFERS_PER_STAGE);
                // Every other pipeline of the fused path fits the default.
                expect(describeOver(fused.filter((pipeline) => pipeline !== kernel[0]), DEFAULT_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);
                expect(describeOver(fused, APPLE_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);
            }
        }
    });

    it('Split RC with the 16-bit light storage binds what it binds with 32-bit floats, pipeline by pipeline (pmndrs/gi#148)', async () => {
        const { features } = FEATURE_SETS[0];
        for (const fusedTrace of [false, true]) {
            const counts = async (lightStorage: 'float32' | 'float16') =>
                (await splitRcTechniquePipelines(true, fusedTrace, features, lightStorage)).map((pipeline) => `${pipeline.label}: ${pipeline.storageBuffers}`);
            expect(await counts('float16')).toEqual(await counts('float32'));
        }
    });

    it(`Split RC with its own hit grid and training rays from hits: every pass at most ${DEFAULT_STORAGE_BUFFERS_PER_STAGE}`, async () => {
        for (const { name: featureName, features } of FEATURE_SETS) {
            const pipelines = await splitRcHitGridPipelines(features);
            print(`Split RC technique, hit grid, ${featureName}`, pipelines);
            const byLabel = new Map(pipelines.map((pipeline) => [pipeline.label, pipeline.storageBuffers]));
            // The grid's three passes bind the probe storage, the rays, the lanes and the grid; the training
            // rays' pass binds the ray passes' group (probe rays and run cursor too) and the probe storage.
            expect(byLabel.get('Split RC addHitGridLight')).toBe(4);
            expect(byLabel.get('Split RC fillHitGrid')).toBe(4);
            expect(byLabel.get('Split RC resolveHitGrid')).toBe(4);
            expect(byLabel.get('Split RC generateHitSampleRays')).toBe(5);
            expect(describeOver(pipelines, DEFAULT_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);
        }
    });

    it(`Split RC declares no storage-buffer count: a device at ${DEFAULT_STORAGE_BUFFERS_PER_STAGE} runs it, on the separate passes when the second bounce is on`, async () => {
        const pathAt = async (storageBuffersPerStage: number, secondBounce: boolean) => {
            const { device } = createInventoryGpu();
            Object.assign(device.limits, { maxStorageBuffersPerShaderStage: storageBuffersPerStage });
            const platform = new GIPlatformImpl(device);
            const technique = platform.addTechnique(new SplitRcTechnique({ ...SPLIT_RC_PROBES, secondBounce }));
            expect(platform.limitNeeds.maxStorageBuffersPerShaderStage).toBeUndefined();
            await platform.prepare();
            const path = technique.tracePath;
            platform.dispose();
            return path;
        };
        // The fused kernel wherever the device allows what it binds, the separate passes elsewhere.
        expect(await pathAt(DEFAULT_STORAGE_BUFFERS_PER_STAGE, true)).toBe('separate');
        expect(await pathAt(SPLIT_RC_FUSED_WITH_BOUNCE, true)).toBe('fused');
        expect(await pathAt(APPLE_STORAGE_BUFFERS_PER_STAGE, true)).toBe('fused');
        expect(await pathAt(DEFAULT_STORAGE_BUFFERS_PER_STAGE, false)).toBe('fused');
    });

    it('Split RC declares the size of its largest buffer, and it is the largest the solver makes before a screen', async () => {
        for (const settings of [SPLIT_RC_PROBES, {}, { maxProbes: 16384, directions: 2 }]) {
            const { device } = createInventoryGpu();
            const sizes: number[] = [];
            const createBuffer = device.createBuffer.bind(device);
            device.createBuffer = (descriptor: GPUBufferDescriptor) => {
                sizes.push(descriptor.size);
                return createBuffer(descriptor);
            };
            const solver = await SplitRadianceCascades.create(device, settings);
            solver.dispose();
            const declared = splitRcLargestBufferBytes(settings);
            expect(declared).toBe(Math.max(...sizes));
            expect(new SplitRcTechnique(settings).requirements.limits).toEqual({ maxStorageBufferBindingSize: splitRcLargestBindingBytes(settings), maxBufferSize: declared });
        }
        // The paper's default of 32,768 probes: the history is one buffer over the 128 MiB a WebGPU device binds at
        // once by default and under the 256 MiB it allows a buffer, and bound as two ranges it needs less than 128 (pmndrs/gi#62).
        expect(splitRcLargestBufferBytes()).toBeGreaterThan(DEFAULT_BINDING_BYTES);
        expect(splitRcLargestBufferBytes()).toBeLessThan(DEFAULT_BUFFER_BYTES);
        expect(splitRcLargestBindingBytes()).toBeLessThan(DEFAULT_BINDING_BYTES);
    });

    it('Split RC at the default settings on a device with default limits: the history is one buffer bound as two ranges, at the cost of one binding (pmndrs/gi#62)', async () => {
        /** The solver's pipelines and every bind group entry that binds its history, on a device that binds `bindingBytes` at once. */
        const build = async (bindingBytes: number, storageBuffersPerStage: number, settings: { secondBounce: boolean; fusedTrace?: boolean }) => {
            const { device } = createInventoryGpu();
            // Every real device has the offset alignment (256); the inventory device lists only the limits its other tests read.
            Object.assign(device.limits, { maxStorageBufferBindingSize: bindingBytes, maxBufferSize: DEFAULT_BUFFER_BYTES, maxStorageBuffersPerShaderStage: storageBuffersPerStage, minStorageBufferOffsetAlignment: 256 });
            const pipelines = recordComputePipelines(device);
            const buffers: GPUBuffer[] = [];
            const createBuffer = device.createBuffer.bind(device);
            device.createBuffer = (descriptor: GPUBufferDescriptor) => {
                const buffer = createBuffer(descriptor);
                if (descriptor.label === 'Split RC bin sums') buffers.push(buffer);
                return buffer;
            };
            const bindings: GPUBufferBinding[] = [];
            const createBindGroup = device.createBindGroup.bind(device);
            device.createBindGroup = (descriptor: GPUBindGroupDescriptor) => {
                for (const entry of descriptor.entries) {
                    const resource = entry.resource as GPUBufferBinding;
                    if (buffers.includes(resource.buffer as GPUBuffer)) bindings.push(resource);
                }
                return createBindGroup(descriptor);
            };
            const platform = new GIPlatformImpl(device);
            const technique = platform.addTechnique(new SplitRcTechnique(settings));
            const needs = platform.limitNeeds;
            await platform.prepare();
            const path = technique.tracePath;
            platform.dispose();
            return { pipelines, buffers, bindings, path, needs };
        };
        const historyBytes = splitRcLargestBufferBytes();
        const cutBin = splitRcHistoryCutBin({}, DEFAULT_BINDING_BYTES);
        expect(cutBin).not.toBeNull();
        expect(splitRcHistoryCutBin({}, historyBytes)).toBeNull();

        // Default limits: it prepares, on the separate passes, and nothing asks for more than the defaults.
        const atDefaults = await build(DEFAULT_BINDING_BYTES, DEFAULT_STORAGE_BUFFERS_PER_STAGE, { secondBounce: false });
        expect(atDefaults.needs.maxStorageBufferBindingSize).toBeLessThanOrEqual(DEFAULT_BINDING_BYTES);
        expect(atDefaults.needs.maxBufferSize).toBeLessThanOrEqual(DEFAULT_BUFFER_BYTES);
        expect(atDefaults.path).toBe('separate');
        expect(describeOver(atDefaults.pipelines, DEFAULT_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);
        // One history buffer, whole; every binding of it a range under the limit, the two ranges meeting at the cut.
        expect(atDefaults.buffers).toHaveLength(1);
        expect(atDefaults.buffers[0].size).toBe(historyBytes);
        expect(atDefaults.bindings.length).toBeGreaterThan(0);
        const cutByte = cutBin! * 20;
        expect(cutByte % 256).toBe(0);
        for (const binding of atDefaults.bindings) {
            expect(binding.size).toBeLessThanOrEqual(DEFAULT_BINDING_BYTES);
            expect([`0+${cutByte}`, `${cutByte}+${historyBytes - cutByte}`]).toContain(`${binding.offset}+${binding.size}`);
        }
        expect(atDefaults.bindings.filter((binding) => binding.offset === 0)).toHaveLength(atDefaults.bindings.length / 2);

        // With the cut the fused kernel binds one more: 9 without the bounce, 10 with it (the Mac's limit).
        for (const secondBounce of [false, true]) {
            const fused = await build(DEFAULT_BINDING_BYTES, APPLE_STORAGE_BUFFERS_PER_STAGE, { secondBounce });
            expect(fused.path).toBe('fused');
            const kernel = fused.pipelines.filter((pipeline) => /split-rc\/trace-deposit$/.test(pipeline.label));
            expect(kernel).toHaveLength(1);
            expect(kernel[0].storageBuffers).toBe((secondBounce ? SPLIT_RC_FUSED_WITH_BOUNCE : DEFAULT_STORAGE_BUFFERS_PER_STAGE) + 1);
            expect(describeOver(fused.pipelines, APPLE_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);
        }
        // So with the bounce a device at 9 takes the separate passes when the history is cut.
        expect((await build(DEFAULT_BINDING_BYTES, SPLIT_RC_FUSED_WITH_BOUNCE, { secondBounce: true })).path).toBe('separate');

        // A device that binds the whole buffer is as before: one binding, the fused kernel at 8 without the bounce.
        const whole = await build(historyBytes, DEFAULT_STORAGE_BUFFERS_PER_STAGE, { secondBounce: false });
        expect(whole.path).toBe('fused');
        for (const binding of whole.bindings) expect(binding.offset ?? 0).toBe(0);
        expect(describeOver(whole.pipelines, DEFAULT_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);
    });

    it('Split RC with its low-memory preset on a device with default limits: every buffer one whole binding, nothing asked above the defaults (pmndrs/gi#148)', async () => {
        const preset = { ...SPLIT_RC_LOW_MEMORY };
        // Its history (39 MiB) is bound whole on a default device, so the fused kernel needs no extra binding for a cut.
        expect(splitRcLargestBufferBytes(preset)).toBeLessThan(DEFAULT_BINDING_BYTES);
        expect(splitRcHistoryCutBin(preset, DEFAULT_BINDING_BYTES)).toBeNull();

        const prepareAt = async (storageBuffersPerStage: number) => {
            const { device } = createInventoryGpu();
            Object.assign(device.limits, { maxStorageBufferBindingSize: DEFAULT_BINDING_BYTES, maxBufferSize: DEFAULT_BUFFER_BYTES, maxStorageBuffersPerShaderStage: storageBuffersPerStage, minStorageBufferOffsetAlignment: 256 });
            const pipelines = recordComputePipelines(device);
            const platform = new GIPlatformImpl(device);
            // The technique's defaults beside the preset: the second bounce on.
            const technique = platform.addTechnique(new SplitRcTechnique(preset));
            const needs = platform.limitNeeds;
            await platform.prepare();
            const path = technique.tracePath;
            platform.dispose();
            return { pipelines, needs, path };
        };
        const atDefaults = await prepareAt(DEFAULT_STORAGE_BUFFERS_PER_STAGE);
        expect(atDefaults.needs.maxStorageBufferBindingSize).toBeLessThanOrEqual(DEFAULT_BINDING_BYTES);
        expect(atDefaults.needs.maxBufferSize).toBeLessThanOrEqual(DEFAULT_BUFFER_BYTES);
        expect(atDefaults.needs.maxStorageBuffersPerShaderStage).toBeUndefined();
        // With the bounce on, 8 storage buffers a stage take the separate passes, as at the default settings.
        expect(atDefaults.path).toBe('separate');
        expect(describeOver(atDefaults.pipelines, DEFAULT_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);
        // The history uncut, a device at 9 runs the fused kernel (the default settings need 10 on a default binding size).
        expect((await prepareAt(SPLIT_RC_FUSED_WITH_BOUNCE)).path).toBe('fused');
    });

    it(`the platform's pipelines made after prepare (mesh packing, ray batches, the SH export): at most ${APPLE_STORAGE_BUFFERS_PER_STAGE}`, async () => {
        for (const { name: featureName, features } of FEATURE_SETS) {
            const pipelines = await inventory(features, async (device) => {
                await new GpuMeshPacker(device, { label: 'gi mesh pack' }).prepare();
                await TraceBatchKernel.create(device);
                const platform = new GIPlatformImpl(device);
                const ddgi = platform.addTechnique(new DDGITechnique({ volume: DDGI_VOLUME }));
                await platform.prepare();
                await exportIrradianceSH(ddgi);
                platform.dispose();
            });
            print(`platform after prepare, ${featureName}`, pipelines);
            const labels = pipelines.map((pipeline) => pipeline.label).join('\n');
            expect(labels).toMatch(/gi mesh pack/);
            expect(labels).toMatch(/batch closest/);
            expect(labels).toMatch(/export-sh/);
            expect(describeOver(pipelines, APPLE_STORAGE_BUFFERS_PER_STAGE)).toEqual([]);
        }
    });

    // Reads what the tests above counted, so it runs after them (alone, with -t, it reports everything uncounted).
    it('every source file that makes a pipeline is covered above (counted, or declares no storage buffer)', () => {
        const makers = ['core/src', 'ddgi/src', 'cache/src', 'radiance-cascades/src', 'three/src', 'ddgi-three/src']
            .flatMap((directory) => sourceFiles(join(PACKAGES, directory)))
            .filter((path) => MAKES_PIPELINE.test(readFileSync(path, 'utf8')))
            .map((path) => relative(PACKAGES, path).replaceAll('\\', '/'))
            .sort();
        expect(makers).toEqual(Object.keys(PIPELINE_SOURCES).sort());
        const labels = [...seenLabels];
        const uncovered: string[] = [];
        for (const [file, coverage] of Object.entries(PIPELINE_SOURCES)) {
            if (coverage === 'no storage buffers') {
                if (/var<storage|'storage'|'read-only-storage'/.test(readFileSync(join(PACKAGES, file), 'utf8'))) uncovered.push(`${file}: declares a storage buffer`);
            } else if (!labels.some((label) => coverage.test(label))) uncovered.push(`${file}: no pipeline labelled ${String(coverage)} was counted`);
        }
        for (const [dependency, pattern] of Object.entries(DEPENDENCY_PIPELINES)) {
            if (!labels.some((label) => pattern.test(label))) uncovered.push(`${dependency}: no pipeline labelled ${String(pattern)} was counted`);
        }
        expect(uncovered).toEqual([]);
    });
});
