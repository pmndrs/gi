/**
 * The scene copy's packing fallbacks on a real GPU (pmndrs/gi#23, T3.16).
 *
 * `PlatformScene` packs a mesh with the `gi/pack-mesh` kernel (the main path,
 * T2.13) unless one of these applies, each chosen by the scene itself:
 *
 * 1. **Before `prepareGpuPacking`:** a mesh created earlier is packed on the
 *    CPU (`packMeshWords`) and written with `writeBuffer`.
 * 2. **Too large to stage:** a mesh whose raw arrays are larger than one
 *    storage binding (`maxStorageBufferBindingSize`, or `maxBufferSize`) is
 *    packed on the CPU too.
 * 3. **Replaced or destroyed before its upload:** its staged arrays are
 *    forgotten; the replacement is staged again, and the staging buffer must
 *    still be freed.
 *
 * Each case runs here on the real device and is compared, mesh by mesh, with
 * the same mesh packed by the main path. Every packed word is an integer, so
 * the comparison is exact, except octahedral normals packed on the CPU
 * against the kernel's: one step (1/32767) per component is allowed there,
 * because the CPU encodes in f64 and the kernel in f32 (NOTES, T2.13). Two
 * kernel packings of the same arrays must agree exactly, normals included.
 *
 * No test hook picks a path. Case 1 calls `createMesh` before and after
 * `prepareGpuPacking`. Case 2 uses two devices: the page's own, created with
 * WebGPU's default limits (a 128 MiB binding), gets a mesh whose raw arrays
 * pass that binding but whose packed words fit it; a second device from the
 * same GPU, created with a larger binding limit, packs the same mesh on the
 * main path. Which path each mesh took is checked through
 * `scene.memory.stagingBuffers` (staged meshes need staging bytes, CPU-packed
 * ones none).
 */

import type { MeshDescriptor } from '../../../../packages/core/src/platform/contract/scene.ts';
import { PlatformScene, type SceneUpload, type UploadedMesh } from '../../../../packages/core/src/platform/scene/platform-scene.ts';
import { createRandom, randomUnitVector } from '../../../../packages/core/src/platform/trace/oracle-fixtures.ts';
import { assert, drainDevice, runGpuTest, summarizeAdapter, watchDevice } from '../../client.ts';
import type { AdapterSummary } from '../../contract.ts';
import { comparePackedWords, readWords } from '../scene-gpu-packing/packed-words.ts';

/** Normals packed on the CPU may sit this many octahedral steps from the kernel's (f64 against f32). */
const CPU_AGAINST_KERNEL_NORMAL_STEPS = 1;
/** Two kernel packings of the same arrays run the same f32 code: no difference allowed. */
const KERNEL_AGAINST_KERNEL_NORMAL_STEPS = 0;

/** WebGPU's default `maxStorageBufferBindingSize`; case 2 needs the page's device to have it (or another small limit). */
const DEFAULT_BINDING_BYTES = 128 * 1024 * 1024;

/** Triangles of case 2's large mesh: few, so its size is in its vertices (positions and normals). */
const LARGE_MESH_TRIANGLES = 1024;

function randomNormals(seed: number, count: number): Float32Array {
    const random = createRandom(seed);
    const normals = new Float32Array(count * 3);
    for (let vertex = 0; vertex < count; vertex++) normals.set(randomUnitVector(random), vertex * 3);
    return normals;
}

/** A mesh of `vertexCount` vertices and `triangleCount` random triangles, with every optional part (as gpu-mesh-packing.test.ts). */
function testMesh(seed: number, vertexCount: number, triangleCount: number, indexType: 'u16' | 'u32', groups = true): MeshDescriptor {
    const random = createRandom(seed);
    const positions = Float32Array.from({ length: vertexCount * 3 }, () => random() * 10 - 5);
    const indexValues = Array.from({ length: triangleCount * 3 }, () => Math.floor(random() * Math.min(vertexCount, 0x10000)));
    const half = Math.floor(triangleCount / 2) * 3;
    return {
        positions,
        indices: indexType === 'u16' ? Uint16Array.from(indexValues) : Uint32Array.from(indexValues),
        normals: randomNormals(seed + 1, vertexCount),
        uvs: Float32Array.from({ length: vertexCount * 2 }, () => random()),
        uvs1: Float32Array.from({ length: vertexCount * 2 }, () => random()),
        groups: groups ? [{ start: 0, count: half, materialSlot: 1 }, { start: half, count: 3, materialSlot: 2 }] : undefined,
    };
}

/**
 * Every index conversion the kernel has (copy, narrow, widen) and the
 * optional parts present and absent, so case 1 compares each job kind with
 * the CPU packer.
 */
const MESH_VARIETIES: Record<string, MeshDescriptor> = {
    '16-bit indices given as 16-bit, odd index count': testMesh(1, 300, 101, 'u16'),
    '16-bit indices given as 32-bit (narrowed)': testMesh(2, 500, 120, 'u32'),
    '16-bit indices given as 32-bit, odd index count (narrowed)': testMesh(3, 40, 7, 'u32'),
    '32-bit indices given as 32-bit': testMesh(4, 70000, 50, 'u32', false),
    '32-bit indices given as 16-bit (widened)': testMesh(5, 70000, 33, 'u16'),
    'positions and indices only': { positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint16Array([0, 1, 2]) },
};

/**
 * A mesh whose raw arrays (3 position and 3 normal floats per vertex) pass
 * `limitWords`, while its packed words (3 position words and one octahedral
 * normal per vertex) take about two thirds of it, so the scene copy can hold
 * it packed but cannot stage it.
 */
function tooLargeToStage(limitWords: number): MeshDescriptor {
    const vertexCount = Math.ceil(limitWords / 6) + 4096;
    const random = createRandom(77);
    const positions = new Float32Array(vertexCount * 3);
    for (let index = 0; index < positions.length; index++) positions[index] = random() * 10 - 5;
    const indices = Uint32Array.from({ length: LARGE_MESH_TRIANGLES * 3 }, () => Math.floor(random() * vertexCount));
    const half = (LARGE_MESH_TRIANGLES / 2) * 3;
    return {
        positions,
        indices,
        normals: randomNormals(78, vertexCount),
        groups: [{ start: 0, count: half, materialSlot: 0 }, { start: half, count: half, materialSlot: 3 }],
    };
}

function encodeAndSubmit(device: GPUDevice, scene: PlatformScene): SceneUpload {
    const encoder = device.createCommandEncoder();
    const upload = scene.encode(encoder);
    device.queue.submit([encoder.finish()]);
    return upload;
}

/** One uploaded mesh's packed words, read back from the scene copy's vertex buffer. */
function readMeshWords(device: GPUDevice, scene: PlatformScene, uploaded: UploadedMesh): Promise<Uint32Array> {
    const vertexBuffer = (scene.module.resources()[0] as GPUBufferBinding).buffer;
    return readWords(device, vertexBuffer, uploaded.layout.wordCount, uploaded.vertexOffset);
}

function uploadedOf(upload: SceneUpload, handle: number): UploadedMesh {
    const uploaded = upload.meshesUploaded.find((mesh) => mesh.handle === handle);
    assert(uploaded, `mesh ${handle} was not uploaded`);
    return uploaded;
}

interface MeshResult {
    readonly words: number;
    readonly wrongWords: number;
    readonly normalsDiffering: number;
    readonly worstNormalSteps: number;
}

/** Compares a fallback's packing of a mesh with the main path's; adds a failure when they differ past the tolerance. */
function compareMesh(
    what: string,
    fallback: { readonly layout: UploadedMesh['layout']; readonly words: Uint32Array },
    main: { readonly words: Uint32Array },
    allowedNormalSteps: number,
    failures: string[],
): MeshResult {
    const comparison = comparePackedWords(fallback.layout, fallback.words, main.words);
    if (comparison.firstWrong) failures.push(`${what}: ${comparison.wrongWords} words differ from the main path's, first ${comparison.firstWrong}`);
    if (comparison.worstNormalSteps > allowedNormalSteps) {
        failures.push(`${what}: a normal is ${comparison.worstNormalSteps} octahedral steps from the main path's (at most ${allowedNormalSteps} allowed)`);
    }
    return {
        words: fallback.words.length,
        wrongWords: comparison.wrongWords,
        normalsDiffering: comparison.normalsDiffering,
        worstNormalSteps: comparison.worstNormalSteps,
    };
}

/** Case 1: the same meshes created before and after `prepareGpuPacking`, uploaded in one encode. */
async function beforePrepare(device: GPUDevice, failures: string[]): Promise<Record<string, MeshResult>> {
    const scene = new PlatformScene(device, { label: 'packing fallbacks: before prepare' });
    const descriptors = Object.entries(MESH_VARIETIES);
    const cpuHandles = descriptors.map(([, descriptor]) => scene.createMesh(descriptor));
    if (scene.memory.stagingBuffers !== 0) failures.push('before prepare: meshes created before prepareGpuPacking were staged for the kernel');
    await scene.prepareGpuPacking();
    const kernelHandles = descriptors.map(([, descriptor]) => scene.createMesh(descriptor));
    if (scene.memory.stagingBuffers === 0) failures.push('before prepare: meshes created after prepareGpuPacking were not staged (no main path to compare with)');

    const upload = encodeAndSubmit(device, scene);
    const results: Record<string, MeshResult> = {};
    for (const [index, [name]] of descriptors.entries()) {
        const cpu = uploadedOf(upload, cpuHandles[index]);
        const kernel = uploadedOf(upload, kernelHandles[index]);
        results[name] = compareMesh(
            `before prepare, ${name}`,
            { layout: cpu.layout, words: await readMeshWords(device, scene, cpu) },
            { words: await readMeshWords(device, scene, kernel) },
            CPU_AGAINST_KERNEL_NORMAL_STEPS,
            failures,
        );
    }
    scene.dispose();
    return results;
}

/**
 * Case 3: a mesh replaced and another destroyed before their upload. The
 * meshes that are uploaded must match a scene that never had the others, and
 * the staging buffer must be freed (it is only when every mesh staged in it
 * was packed or forgotten).
 */
async function replacedBeforeUpload(device: GPUDevice, failures: string[]): Promise<Record<string, unknown>> {
    const kept = testMesh(20, 1000, 300, 'u16');
    const replaced = testMesh(21, 1000, 300, 'u32');
    const destroyed = testMesh(22, 1000, 300, 'u16');
    const replacement = testMesh(23, 500, 100, 'u32');

    const scene = new PlatformScene(device, { label: 'packing fallbacks: replaced before upload' });
    await scene.prepareGpuPacking();
    const keptHandle = scene.createMesh(kept);
    const replacedHandle = scene.createMesh(replaced);
    const destroyedHandle = scene.createMesh(destroyed);
    scene.updateMesh(replacedHandle, replacement);
    scene.destroyMesh(destroyedHandle);
    const upload = encodeAndSubmit(device, scene);
    const uploadedHandles = upload.meshesUploaded.map((mesh) => mesh.handle as number).sort((a, b) => a - b);
    const expectedHandles = [keptHandle as number, replacedHandle as number].sort((a, b) => a - b);
    if (uploadedHandles.join() !== expectedHandles.join()) failures.push(`replaced before upload: uploaded meshes ${uploadedHandles.join()}, expected ${expectedHandles.join()}`);

    const clean = new PlatformScene(device, { label: 'packing fallbacks: clean twin' });
    await clean.prepareGpuPacking();
    const cleanKept = clean.createMesh(kept);
    const cleanReplacement = clean.createMesh(replacement);
    const cleanUpload = encodeAndSubmit(device, clean);

    const pairs = [
        { name: 'kept', mesh: uploadedOf(upload, keptHandle), twin: uploadedOf(cleanUpload, cleanKept) },
        { name: 'replacement', mesh: uploadedOf(upload, replacedHandle), twin: uploadedOf(cleanUpload, cleanReplacement) },
    ];
    const meshes: Record<string, MeshResult> = {};
    for (const { name, mesh, twin } of pairs) {
        meshes[name] = compareMesh(
            `replaced before upload, ${name}`,
            { layout: mesh.layout, words: await readMeshWords(device, scene, mesh) },
            { words: await readMeshWords(device, clean, twin) },
            KERNEL_AGAINST_KERNEL_NORMAL_STEPS,
            failures,
        );
    }

    // A staging buffer is retired at the encode that packed its last waiting mesh and destroyed
    // at the next one; a forgotten mesh still counted as waiting would keep it alive.
    encodeAndSubmit(device, scene);
    const stagingBytesAfter = scene.memory.stagingBuffers;
    if (stagingBytesAfter !== 0) failures.push(`replaced before upload: ${stagingBytesAfter} staging bytes still alive two encodes later`);
    scene.dispose();
    clean.dispose();
    return { meshes, stagingBytesAfter };
}

/**
 * Case 2: a mesh too large to stage on the page's device (default limits),
 * against the same mesh staged and packed by the kernel on a device with a
 * larger binding limit. A small staged mesh shares each encode, so the CPU
 * fallback's `writeBuffer` and the kernel's dispatch land in one upload.
 */
async function tooLarge(device: GPUDevice, adapterSummary: AdapterSummary, failures: string[], log: (line: string) => void): Promise<Record<string, unknown>> {
    const limitBytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
    assert(limitBytes <= DEFAULT_BINDING_BYTES, `the page's device binds ${limitBytes} bytes; this case expects WebGPU's default ${DEFAULT_BINDING_BYTES} (was a larger limit requested?)`);
    const large = tooLargeToStage(limitBytes / 4);
    const small = testMesh(60, 2000, 700, 'u32');
    const rawBytes = (large.positions.length + large.indices.length + (large.normals?.length ?? 0)) * 4;
    log(`too large to stage: ${large.positions.length / 3} vertices, ${(rawBytes / 2 ** 20).toFixed(1)} MiB raw against a ${(limitBytes / 2 ** 20).toFixed(0)} MiB binding`);

    // The fallback, on the page's device.
    const fallbackScene = new PlatformScene(device, { label: 'packing fallbacks: too large to stage' });
    await fallbackScene.prepareGpuPacking();
    const fallbackSmall = fallbackScene.createMesh(small);
    const stagedSmallBytes = fallbackScene.memory.stagingBuffers;
    const fallbackLarge = fallbackScene.createMesh(large);
    if (stagedSmallBytes === 0) failures.push('too large to stage: the small mesh was not staged');
    if (fallbackScene.memory.stagingBuffers !== stagedSmallBytes) failures.push('too large to stage: the large mesh was staged on a device whose binding cannot hold it');
    const fallbackUpload = encodeAndSubmit(device, fallbackScene);
    const fallbackLargeMesh = uploadedOf(fallbackUpload, fallbackLarge);
    const fallbackSmallMesh = uploadedOf(fallbackUpload, fallbackSmall);
    const fallbackLargeWords = await readMeshWords(device, fallbackScene, fallbackLargeMesh);
    const fallbackSmallWords = await readMeshWords(device, fallbackScene, fallbackSmallMesh);
    fallbackScene.dispose();

    // The main path, on a second device of the same GPU with a larger binding. A GPUAdapter gives one device, so it is requested again.
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'too large to stage: no second adapter');
    const secondSummary = summarizeAdapter(adapter);
    assert(
        secondSummary.vendor === adapterSummary.vendor && secondSummary.architecture === adapterSummary.architecture,
        `too large to stage: the second adapter is ${secondSummary.vendor}/${secondSummary.architecture}, not ${adapterSummary.vendor}/${adapterSummary.architecture}`,
    );
    const largerBinding = Math.min(adapter.limits.maxStorageBufferBindingSize, 2 * limitBytes);
    const largerBuffer = Math.max(Math.min(adapter.limits.maxBufferSize, 2 * limitBytes), largerBinding);
    assert(Math.min(largerBinding, largerBuffer) >= rawBytes, `too large to stage: this GPU binds at most ${adapter.limits.maxStorageBufferBindingSize} bytes, fewer than the mesh's ${rawBytes}`);
    const mainDevice = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: largerBinding, maxBufferSize: largerBuffer } });
    const mainDeviceErrors = watchDevice(mainDevice);
    try {
        const mainScene = new PlatformScene(mainDevice, { label: 'packing fallbacks: too large, main path' });
        await mainScene.prepareGpuPacking();
        const mainSmall = mainScene.createMesh(small);
        const stagedBefore = mainScene.memory.stagingBuffers;
        const mainLarge = mainScene.createMesh(large);
        if (mainScene.memory.stagingBuffers <= stagedBefore) failures.push('too large to stage: the larger device did not stage the large mesh (no main path to compare with)');
        const mainUpload = encodeAndSubmit(mainDevice, mainScene);
        const largeResult = compareMesh(
            'too large to stage, large mesh',
            { layout: fallbackLargeMesh.layout, words: fallbackLargeWords },
            { words: await readMeshWords(mainDevice, mainScene, uploadedOf(mainUpload, mainLarge)) },
            CPU_AGAINST_KERNEL_NORMAL_STEPS,
            failures,
        );
        const smallResult = compareMesh(
            'too large to stage, small mesh beside it',
            { layout: fallbackSmallMesh.layout, words: fallbackSmallWords },
            { words: await readMeshWords(mainDevice, mainScene, uploadedOf(mainUpload, mainSmall)) },
            KERNEL_AGAINST_KERNEL_NORMAL_STEPS,
            failures,
        );
        mainScene.dispose();
        await drainDevice(mainDevice);
        if (mainDeviceErrors.length > 0) failures.push(`too large to stage: the second device reported ${mainDeviceErrors.slice(0, 3).join(' | ')}`);
        return {
            vertices: large.positions.length / 3,
            rawBytes,
            fallbackBindingBytes: limitBytes,
            mainBindingBytes: largerBinding,
            large: largeResult,
            small: smallResult,
        };
    } finally {
        mainDevice.destroy();
    }
}

await runGpuTest(async ({ device, adapterSummary, log }) => {
    const failures: string[] = [];
    const data: Record<string, unknown> = {};
    data.beforePrepare = await beforePrepare(device, failures);
    log(`before prepare: ${JSON.stringify(data.beforePrepare)}`);
    data.tooLargeToStage = await tooLarge(device, adapterSummary, failures, log);
    log(`too large to stage: ${JSON.stringify(data.tooLargeToStage)}`);
    data.replacedBeforeUpload = await replacedBeforeUpload(device, failures);
    log(`replaced before upload: ${JSON.stringify(data.replacedBeforeUpload)}`);
    assert(failures.length === 0, failures.slice(0, 10).join('; '));
    return data;
});
