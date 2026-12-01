/**
 * pmndrs/gi#101: the radiance cache's probe-mask mips (`FilterProbeMask`) on
 * `@pmndrs/downsampler` must be gi's own kernel's, texel for texel, at every
 * level: the mask decides which probes exist and which history they find, so
 * one different texel is a different picture.
 *
 * Both run on the same level 0 and every level of both is read back and
 * compared, with the CPU twin (`probeMaskMipChain`) as a third opinion:
 *
 * 1. **Real masks:** the cache's own masks from frames of a floor with a step
 *    and a wall under a sky (radiance-cache-image's scene, so the sky leaves
 *    holes in the mask), at 1280 × 720 (160 × 90 tiles) and at 1366 × 771
 *    (171 × 97, odd both ways), four frames each (the spawn jitter moves the
 *    seeds every frame). The cache's chain, which the downsampler wrote in its
 *    frame, is compared with gi's kernel run on a copy of its level 0.
 * 2. **Adversarial masks** at every grid with sides in {1, 2, 3, 4, 5, 7, 8, 9,
 *    15, 16, 17, 31, 33} and at screen grids (1080p's 240 × 135, 126 × 71,
 *    portrait 90 × 160, 2 × 500): empty, full, one probe in each corner and in
 *    the middle, seeds next to the empty id, a checkerboard, only the last
 *    child of each 2 × 2, three random densities.
 *
 * Also checked: the downsampler compiles nothing synchronously after its
 * `create` (every size runs the one pipeline compiled there), and a frame's
 * `encodeScreen` submits nothing and maps no buffer.
 *
 * Correctness only, no timing. Through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --gpu nvidia --filter radiance-cache-probe-mask`.
 */

import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { INVALID_ID, probeMaskMipChain } from '../../../../packages/cache/src/capsaicin-math.ts';
import { ProbeMaskMips } from '../../../../packages/cache/src/probe-mask-mips.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import { FILTER_PROBE_MASK_GROUP, FILTER_PROBE_MASK_WGSL, SCREEN_IRRADIANCE_ENTRY_POINT, SCREEN_IRRADIANCE_WORKGROUP } from '../../../../packages/cache/src/wgsl/screen-irradiance.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { PageScreen, frameCamera, type PageCamera } from '../radiance-cache-probes/screen.ts';

const MASK_USAGE = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
/** Frames of each real run whose masks are compared. */
const REAL_FRAMES = 4;
const REAL_SCREENS: Array<[number, number]> = [
    [1280, 720],
    [1366, 771],
];
const CAMERA: PageCamera = { position: [0, 3, 0], target: [0, 1, -10], fovYDeg: 60, near: 0.1, far: 1000 };
const SIDES = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33];
const SCREEN_GRIDS: Array<[number, number]> = [
    [240, 135],
    [126, 71],
    [90, 160],
    [2, 500],
];

const mipCountFor = (width: number, height: number): number => Math.floor(Math.log2(Math.max(width, height))) + 1;
const levelSize = (size: number, level: number): number => Math.max(1, size >> level);

/** gi's own kernel, as the cache ran it before #101: one dispatch per level, 8 × 8 workgroups over the level written. */
class ReferenceKernel {
    private constructor(
        private readonly device: GPUDevice,
        private readonly pipeline: GPUComputePipeline,
        private readonly layout: GPUBindGroupLayout,
        private readonly emptyGroup: GPUBindGroup,
    ) {}

    static async create(device: GPUDevice): Promise<ReferenceKernel> {
        const empty = device.createBindGroupLayout({ label: 'FilterProbeMask reference group 0', entries: [] });
        const layout = device.createBindGroupLayout(FILTER_PROBE_MASK_GROUP);
        const pipeline = await device.createComputePipelineAsync({
            label: 'FilterProbeMask reference (gi kernel)',
            layout: device.createPipelineLayout({ bindGroupLayouts: [empty, layout] }),
            compute: { module: device.createShaderModule({ label: 'FilterProbeMask reference', code: FILTER_PROBE_MASK_WGSL }), entryPoint: SCREEN_IRRADIANCE_ENTRY_POINT.filterProbeMask },
        });
        return new ReferenceKernel(device, pipeline, layout, device.createBindGroup({ layout: empty, entries: [] }));
    }

    encodePass(pass: GPUComputePassEncoder, mask: GPUTexture, mipCount: number): void {
        const tile = SCREEN_IRRADIANCE_WORKGROUP.tile;
        const view = (level: number): GPUTextureView => mask.createView({ baseMipLevel: level, mipLevelCount: 1 });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.emptyGroup);
        for (let level = 1; level < mipCount; level++) {
            pass.setBindGroup(1, this.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: view(level - 1) }, { binding: 1, resource: view(level) }] }));
            pass.dispatchWorkgroups(Math.ceil(levelSize(mask.width, level) / tile), Math.ceil(levelSize(mask.height, level) / tile));
        }
    }
}

/** Every level of each texture, in one copy and one map: `result[texture][level]`, row-major. */
async function readChains(device: GPUDevice, textures: readonly GPUTexture[], mipCount: number): Promise<Uint32Array[][]> {
    const regions: Array<{ texture: number; level: number; width: number; height: number; offset: number; paddedRow: number }> = [];
    let size = 0;
    textures.forEach((texture, index) => {
        for (let level = 0; level < mipCount; level++) {
            const width = levelSize(texture.width, level);
            const height = levelSize(texture.height, level);
            const paddedRow = Math.ceil((width * 4) / 256) * 256;
            regions.push({ texture: index, level, width, height, offset: size, paddedRow });
            size += paddedRow * height;
        }
    });
    const buffer = device.createBuffer({ label: 'probe mask readback', size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder({ label: 'probe mask readback' });
    for (const region of regions) {
        encoder.copyTextureToBuffer({ texture: textures[region.texture], mipLevel: region.level }, { buffer, offset: region.offset, bytesPerRow: region.paddedRow }, [region.width, region.height]);
    }
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const mapped = buffer.getMappedRange();
    const result: Uint32Array[][] = textures.map(() => []);
    for (const region of regions) {
        const texels = new Uint32Array(region.width * region.height);
        for (let row = 0; row < region.height; row++) texels.set(new Uint32Array(mapped, region.offset + row * region.paddedRow, region.width), row * region.width);
        result[region.texture][region.level] = texels;
    }
    buffer.unmap();
    buffer.destroy();
    return result;
}

interface Tally {
    cases: number;
    texelsCompared: number;
    /** Texels where the downsampler's chain differs from gi's kernel. */
    mismatches: number;
    /** Texels where gi's kernel differs from the CPU twin (the reference itself). */
    referenceMismatches: number;
    /** Level-1-and-up texels holding a probe in gi's kernel's chain: the comparison saw probes, not only empty texels. */
    texelsWithProbe: number;
    readonly sizes: Set<string>;
    readonly firstMismatches: string[];
}

function newTally(): Tally {
    return { cases: 0, texelsCompared: 0, mismatches: 0, referenceMismatches: 0, texelsWithProbe: 0, sizes: new Set(), firstMismatches: [] };
}

/** Compares levels 1 and up of the downsampler's chain, gi's kernel's chain and the CPU twin's, texel by texel. */
function compareChains(tally: Tally, name: string, width: number, height: number, downsampled: Uint32Array[], reference: Uint32Array[]): void {
    const mipCount = reference.length;
    const twin = probeMaskMipChain(reference[0], width, height, mipCount);
    tally.cases++;
    tally.sizes.add(`${width}x${height}`);
    for (let level = 1; level < mipCount; level++) {
        const levelWidth = levelSize(width, level);
        for (let texel = 0; texel < reference[level].length; texel++) {
            tally.texelsCompared++;
            const ours = reference[level][texel];
            if (ours !== INVALID_ID) tally.texelsWithProbe++;
            if (ours !== twin[level].texels[texel]) tally.referenceMismatches++;
            if (downsampled[level][texel] !== ours) {
                tally.mismatches++;
                if (tally.firstMismatches.length < 20) {
                    tally.firstMismatches.push(`${name} ${width}x${height} level ${level} texel (${texel % levelWidth}, ${Math.floor(texel / levelWidth)}): downsampler 0x${downsampled[level][texel].toString(16)}, gi kernel 0x${ours.toString(16)}, CPU 0x${twin[level].texels[texel].toString(16)}`);
                }
            }
        }
    }
}

/** Runs both kernels on `level0` (two textures with the same level 0) and compares every level. */
async function compareMask(device: GPUDevice, mips: ProbeMaskMips, reference: ReferenceKernel, tally: Tally, name: string, width: number, height: number, level0: Uint32Array<ArrayBuffer>): Promise<void> {
    const mipCount = mipCountFor(width, height);
    const make = (label: string): GPUTexture => {
        const texture = device.createTexture({ label: `${name} ${label}`, size: [width, height], format: 'r32uint', mipLevelCount: mipCount, usage: MASK_USAGE });
        device.queue.writeTexture({ texture }, level0, { bytesPerRow: width * 4 }, [width, height]);
        return texture;
    };
    const downsampled = make('downsampler');
    const referenced = make('gi kernel');
    const encoder = device.createCommandEncoder({ label: `probe mask ${name}` });
    const pass = encoder.beginComputePass({ label: 'FilterProbeMask: downsampler' });
    mips.encodePass(pass, downsampled, mipCount);
    pass.end();
    const referencePass = encoder.beginComputePass({ label: 'FilterProbeMask: gi kernel' });
    reference.encodePass(referencePass, referenced, mipCount);
    referencePass.end();
    device.queue.submit([encoder.finish()]);
    const [ours, theirs] = await readChains(device, [downsampled, referenced], mipCount);
    downsampled.destroy();
    referenced.destroy();
    compareChains(tally, name, width, height, ours, theirs);
}

/** A seeded generator, so a failure repeats. */
function random(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 2 ** 32;
    };
}

/** The same masks as probe-mask-mips.test.ts. Seeds are distinct per texel, so "which child" shows. */
function adversarialMasks(width: number, height: number): Array<[string, Uint32Array<ArrayBuffer>]> {
    const count = width * height;
    const empty = (): Uint32Array<ArrayBuffer> => new Uint32Array(count).fill(INVALID_ID);
    const masks: Array<[string, Uint32Array<ArrayBuffer>]> = [['empty', empty()], ['full', Uint32Array.from({ length: count }, (_, index) => index)]];
    const single = (name: string, x: number, y: number): void => {
        const mask = empty();
        mask[y * width + x] = 0x10000 * x + y;
        masks.push([name, mask]);
    };
    single('top left', 0, 0);
    single('top right', width - 1, 0);
    single('bottom left', 0, height - 1);
    single('bottom right', width - 1, height - 1);
    single('middle', width >> 1, height >> 1);
    masks.push(['edge values', Uint32Array.from({ length: count }, (_, index) => [0, 0xfffffffe, INVALID_ID, 1][index % 4])]);
    masks.push(['checkerboard', Uint32Array.from({ length: count }, (_, index) => ((index % width) + Math.floor(index / width)) % 2 === 0 ? index : INVALID_ID)]);
    masks.push(['last child only', Uint32Array.from({ length: count }, (_, index) => ((index % width) % 2 === 1 && Math.floor(index / width) % 2 === 1 ? index : INVALID_ID))]);
    for (const density of [0.02, 0.25, 0.75]) {
        const next = random(width * 7919 + height * 104729 + Math.round(density * 100));
        masks.push([`random ${density}`, Uint32Array.from({ length: count }, (_, index) => (next() < density ? index * 3 + 1 : INVALID_ID))]);
    }
    return masks;
}

/** Quads as triangle lists (radiance-cache-image's step and wall). */
function quadsMesh(quads: ReadonlyArray<{ corners: ReadonlyArray<readonly [number, number, number]>; normal: readonly [number, number, number] }>): { positions: Float32Array; normals: Float32Array; indices: Uint32Array } {
    const positions: number[] = [];
    const normals: number[] = [];
    const indices: number[] = [];
    for (const quad of quads) {
        const base = positions.length / 3;
        for (const corner of quad.corners) {
            positions.push(...corner);
            normals.push(...quad.normal);
        }
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return { positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices) };
}

/**
 * The cache at its defaults on a floor with a step and a wall under a constant sky, `REAL_FRAMES`
 * frames after the trees are built; after each, its mask chain against gi's kernel on its level 0.
 */
async function compareRealMasks(device: GPUDevice, reference: ReferenceKernel, tally: Tally, width: number, height: number, frameChecks: { submitsInEncodeScreen: number; mapsInEncodeScreen: number }): Promise<void> {
    const platform = new GIPlatformImpl(device, { label: `radiance-cache-probe-mask ${width}x${height}` });
    const technique = platform.addTechnique(new RadianceCacheTechnique());
    platform.setOutput(technique);
    await platform.prepare();
    const scene = platform.scene;
    const half = 200;
    const floor = scene.createMesh({
        positions: new Float32Array([-half, 0, -half, half, 0, -half, half, 0, half, -half, 0, half]),
        normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
        indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
        label: 'floor',
    });
    const material = scene.createMaterial({ albedo: [0.5, 0.5, 0.5], label: 'floor' });
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    scene.createInstance({ mesh: floor, materials: [material], transform: identity, label: 'floor' });
    const stepAndWall = scene.createMesh({
        ...quadsMesh([
            { corners: [[-2, 1, -6], [1, 1, -6], [1, 1, -9], [-2, 1, -9]], normal: [0, 1, 0] },
            { corners: [[-2, 0, -6], [1, 0, -6], [1, 1, -6], [-2, 1, -6]], normal: [0, 0, 1] },
            { corners: [[1, 0, -6], [1, 0, -9], [1, 1, -9], [1, 1, -6]], normal: [1, 0, 0] },
            { corners: [[-2, 0, -9], [-2, 0, -6], [-2, 1, -6], [-2, 1, -9]], normal: [-1, 0, 0] },
            { corners: [[1, 0, -9], [-2, 0, -9], [-2, 1, -9], [1, 1, -9]], normal: [0, 0, -1] },
            { corners: [[-200, 0, -25], [200, 0, -25], [200, 6, -25], [-200, 6, -25]], normal: [0, 0, 1] },
        ]),
        label: 'step and wall',
    });
    scene.createInstance({ mesh: stepAndWall, materials: [material], transform: identity, label: 'step and wall' });
    scene.setEnvironment({ type: 'color', color: [1.5, 1.5, 1.5], intensity: 1 });
    const screen = await PageScreen.create(platform, device, width, height);
    const input = (): FrameInput => ({ deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(CAMERA, width, height) });
    const queue = device.queue;
    const submit = queue.submit.bind(queue);
    const mapAsync = GPUBuffer.prototype.mapAsync;
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: 'radiance-cache-probe-mask frame' });
        platform.encode(encoder, input());
        screen.encode(encoder, CAMERA);
        // encodeScreen records the cache's passes, the mask's mips among them: it must submit and map nothing.
        queue.submit = (buffers) => {
            frameChecks.submitsInEncodeScreen++;
            submit(buffers);
        };
        GPUBuffer.prototype.mapAsync = function (this: GPUBuffer, ...args: Parameters<GPUBuffer['mapAsync']>) {
            frameChecks.mapsInEncodeScreen++;
            return mapAsync.apply(this, args);
        };
        try {
            platform.encodeScreen(encoder, screen.screen);
        } finally {
            queue.submit = submit;
            GPUBuffer.prototype.mapAsync = mapAsync;
        }
        queue.submit([encoder.finish()]);
    };
    try {
        frame();
        await platform.rays.whenBuilt();
        for (let index = 0; index < REAL_FRAMES; index++) {
            frame();
            await queue.onSubmittedWorkDone();
            const probes = technique.probes;
            if (!probes) throw new Error('no probes after encodeScreen');
            const { probeCount, probeMaskMipCount } = probes.layout;
            if (probes.probeMask.mipLevelCount !== probeMaskMipCount) throw new Error(`the mask has ${probes.probeMask.mipLevelCount} levels, the layout ${probeMaskMipCount}`);
            // The cache's chain (the downsampler's, written in the frame), and gi's kernel on a copy of its level 0.
            const [cache] = await readChains(device, [probes.probeMask], probeMaskMipCount);
            const copy = device.createTexture({ label: 'probe mask copy', size: [probeCount[0], probeCount[1]], format: 'r32uint', mipLevelCount: probeMaskMipCount, usage: MASK_USAGE });
            const encoder = device.createCommandEncoder({ label: 'probe mask reference' });
            encoder.copyTextureToTexture({ texture: probes.probeMask, mipLevel: 0 }, { texture: copy, mipLevel: 0 }, [probeCount[0], probeCount[1]]);
            const pass = encoder.beginComputePass({ label: 'FilterProbeMask: gi kernel' });
            reference.encodePass(pass, copy, probeMaskMipCount);
            pass.end();
            queue.submit([encoder.finish()]);
            const [referenced] = await readChains(device, [copy], probeMaskMipCount);
            copy.destroy();
            const level0Probes = cache[0].filter((texel) => texel !== INVALID_ID).length;
            if (level0Probes === 0 || level0Probes === cache[0].length) throw new Error(`frame ${index}: ${level0Probes} of ${cache[0].length} tiles hold a probe; the scene should leave the sky's tiles empty`);
            compareChains(tally, `real frame ${index}`, probeCount[0], probeCount[1], cache, referenced);
        }
    } finally {
        screen.dispose();
        platform.dispose();
        await queue.onSubmittedWorkDone();
    }
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    window.addEventListener('pagehide', () => device.destroy(), { once: true });
    deviceErrors = watchDevice(device);

    // Every pipeline the downsampler makes, by how: after a ProbeMaskMips.create, none may be synchronous.
    const downsamplerPipelines = { sync: 0, async: 0 };
    const createSync = device.createComputePipeline.bind(device);
    const createAsync = device.createComputePipelineAsync.bind(device);
    device.createComputePipeline = (descriptor) => {
        if (descriptor.label?.startsWith('downsampler')) downsamplerPipelines.sync++;
        return createSync(descriptor);
    };
    device.createComputePipelineAsync = (descriptor) => {
        if (descriptor.label?.startsWith('downsampler')) downsamplerPipelines.async++;
        return createAsync(descriptor);
    };

    const failures: string[] = [];
    const [mips, reference] = await Promise.all([ProbeMaskMips.create(device), ReferenceKernel.create(device)]);
    const pipelinesPerCreate = downsamplerPipelines.async;

    // 1. Real masks from the cache's frames (its own ProbeMaskMips, made in its prepare).
    const real = newTally();
    const frameChecks = { submitsInEncodeScreen: 0, mapsInEncodeScreen: 0 };
    for (const [width, height] of REAL_SCREENS) await compareRealMasks(device, reference, real, width, height, frameChecks);

    // 2. Adversarial masks.
    const adversarial = newTally();
    const grids: Array<[number, number]> = [...SCREEN_GRIDS];
    for (const height of SIDES) for (const width of SIDES) grids.push([width, height]);
    for (const [width, height] of grids) {
        for (const [name, mask] of adversarialMasks(width, height)) await compareMask(device, mips, reference, adversarial, name, width, height, mask);
    }

    for (const [label, tally] of [['real', real], ['adversarial', adversarial]] as const) {
        if (tally.mismatches > 0) failures.push(`${label}: ${tally.mismatches} of ${tally.texelsCompared} texels differ between the downsampler and gi's kernel: ${tally.firstMismatches.join('; ')}`);
        if (tally.referenceMismatches > 0) failures.push(`${label}: gi's kernel differs from the CPU twin on ${tally.referenceMismatches} texels`);
        if (tally.texelsWithProbe === 0) failures.push(`${label}: no texel of levels 1 and up held a probe; the comparison saw nothing`);
    }
    if (pipelinesPerCreate !== 1) failures.push(`ProbeMaskMips.create made ${pipelinesPerCreate} pipelines, expected 1`);
    if (downsamplerPipelines.sync > 0) failures.push(`the downsampler compiled ${downsamplerPipelines.sync} pipelines synchronously after create (a size the warm-up didn't cover)`);
    if (frameChecks.submitsInEncodeScreen > 0 || frameChecks.mapsInEncodeScreen > 0) failures.push(`encodeScreen submitted ${frameChecks.submitsInEncodeScreen} times and mapped ${frameChecks.mapsInEncodeScreen} buffers`);

    const summary = (tally: Tally) => ({
        cases: tally.cases,
        sizes: tally.sizes.size,
        texelsCompared: tally.texelsCompared,
        texelsWithProbe: tally.texelsWithProbe,
        mismatches: tally.mismatches,
        referenceMismatches: tally.referenceMismatches,
        firstMismatches: tally.firstMismatches,
    });
    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data: {
            real: { ...summary(real), screens: REAL_SCREENS.map(([width, height]) => `${width}x${height}`), framesEach: REAL_FRAMES, grids: [...real.sizes] },
            adversarial: summary(adversarial),
            downsamplerPipelines: { perCreate: pipelinesPerCreate, asyncTotal: downsamplerPipelines.async, syncTotal: downsamplerPipelines.sync },
            frameChecks,
        },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
