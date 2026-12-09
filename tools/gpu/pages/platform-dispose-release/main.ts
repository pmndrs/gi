/**
 * pmndrs/gi#252: a disposed platform can be collected while its device lives on.
 *
 * A host that switches scenes on one device makes a platform, disposes it and
 * makes the next. Each old platform must then be garbage: it holds the scene
 * copy's arrays and the trees' bookkeeping (about 90 MB for Sponza with
 * instanced trees, 250 MB more with merged statics, #251). Before the fix the
 * device kept every disposed platform reachable until the device was lost.
 *
 * For merged statics off and on: a platform with a small scene (single-use
 * static meshes, which merge when the lever is on, and one mesh instanced
 * twice) is prepared, framed until its trees are placed, then disposed. Only
 * WeakRefs to the platform and its `SceneTrees` leave the function that made
 * it. After full collections (`gc()`), both must be cleared while the device
 * is still alive and still takes work.
 *
 * A host may also keep its disposed platform object (a field it never
 * clears). The platform's trees must still go: the tracer's settled
 * `creating` promise held them after `dispose` (the heap snapshot's second
 * path), so with the platform kept alive here, its trees' WeakRef must clear.
 *
 * Then on two devices of their own, destroyed on purpose (the runner allows
 * a page's own `device.destroy()`): a live platform still reports the lost
 * device (`isReady` false, calls throw `GINotReadyError('device-lost')`),
 * and a disposed one doesn't react to it (it still says it was disposed).
 *
 * Needs `gc()`: the page's test.json asks the runner for it (`exposeGc`).
 */

import { GINotReadyError } from '../../../../packages/core/src/platform/contract/errors.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { MergedStaticCounts } from '../../../../packages/core/src/platform/trace/ray-queries.ts';
import { createRandom, randomTriangleSoup, tessellatedQuad } from '../../../../packages/core/src/platform/trace/oracle-fixtures.ts';
import { assert, runGpuTest } from '../../client.ts';
import { IDLE_FRAME, ready } from '../hit-shading-shared/harness.ts';

/** Single-use static meshes: with the lever on, these merge into world-space groups. */
const STATIC_MESHES = 6;
const TRIANGLES_PER_SOUP = 256;
/** Full collections after dispose. Two is what #251 measured with; a third costs nothing. */
const COLLECTIONS = 3;

interface DisposedPlatform {
    readonly platform: WeakRef<object>;
    readonly trees: WeakRef<object>;
    readonly merged: MergedStaticCounts;
}

interface ReleaseResult {
    readonly mergedStatics: boolean;
    readonly platformCollected: boolean;
    readonly treesCollected: boolean;
    readonly merged: MergedStaticCounts;
}

function translation(x: number, y: number, z: number): number[] {
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
}

/**
 * A WeakRef to a platform's trees, read through the tracer's private field (a
 * tool's look inside; #251 read it the same way). Only the WeakRef comes back:
 * a local holding the trees in the calling async function would keep them
 * alive itself (a heap snapshot of this page's first draft showed exactly that).
 */
function sceneTreesRef(platform: GIPlatformImpl): WeakRef<object> {
    const trees = (platform.rays as unknown as { trees: object | null }).trees;
    assert(trees, 'the platform has no trees after its first frames');
    return new WeakRef(trees);
}

/** Gives a platform a small scene: single-use static meshes, one mesh instanced twice, and a light. */
function describeScene(platform: GIPlatformImpl): void {
    const scene = platform.scene;
    const random = createRandom(0x252);
    const material = scene.createMaterial({ albedo: [0.6, 0.6, 0.6] });
    for (let index = 0; index < STATIC_MESHES; index++) {
        const soup = randomTriangleSoup(random, TRIANGLES_PER_SOUP, 1, 0.2);
        // The soup is unindexed; the scene copy takes indexed meshes.
        const indices = Uint32Array.from({ length: soup.positions.length / 3 }, (_, vertex) => vertex);
        const mesh = scene.createMesh({ positions: soup.positions, indices, label: `static soup ${index}` });
        scene.createInstance({ mesh, materials: [material], transform: translation(index * 3, 0, 0), static: true });
    }
    const floor = tessellatedQuad(8, 10);
    assert(floor.indices, 'the tessellated quad has no indices');
    const sharedMesh = scene.createMesh({ positions: floor.positions, indices: floor.indices, label: 'shared floor' });
    scene.createInstance({ mesh: sharedMesh, materials: [material], transform: translation(0, -2, 0) });
    scene.createInstance({ mesh: sharedMesh, materials: [material], transform: translation(0, 4, 0) });
    scene.createLight({ type: 'point', color: [1, 1, 1], intensity: 10, position: [0, 1, 2], range: 0, group: 0, castsShadows: true });
}

/**
 * Makes a platform, readies it, disposes it, and returns only WeakRefs, so
 * nothing on this page keeps it: whatever still holds it after this returns
 * is something the platform left behind.
 */
async function makeAndDispose(device: GPUDevice, mergedStatics: boolean): Promise<DisposedPlatform> {
    const platform = new GIPlatformImpl(device, { label: `dispose-release ${mergedStatics ? 'merged' : 'instanced'}`, traceLevers: { mergedStatics } });
    describeScene(platform);
    await ready(device, platform);
    const merged = platform.rays.mergedStaticCounts;
    const disposed: DisposedPlatform = { platform: new WeakRef(platform), trees: sceneTreesRef(platform), merged };
    platform.dispose();
    await device.queue.onSubmittedWorkDone();
    return disposed;
}

/** A task boundary: a WeakRef's target is kept until the task that made or read it ends (ECMAScript's KeepDuringJob). */
function nextTask(): Promise<void> {
    return new Promise((resolve) => setTimeout(resolve, 0));
}

async function collectGarbage(gc: () => void): Promise<void> {
    for (let collection = 0; collection < COLLECTIONS; collection++) {
        await nextTask();
        gc();
    }
    await nextTask();
}

async function checkRelease(device: GPUDevice, gc: () => void, mergedStatics: boolean): Promise<ReleaseResult> {
    const disposed = await makeAndDispose(device, mergedStatics);
    await collectGarbage(gc);
    return {
        mergedStatics,
        platformCollected: disposed.platform.deref() === undefined,
        treesCollected: disposed.trees.deref() === undefined,
        merged: disposed.merged,
    };
}

/**
 * A disposed platform the host still holds lets its trees go. The platform
 * stays a live local here through the collections, and is used after them.
 */
async function checkTreesReleasedWhileHeld(device: GPUDevice, gc: () => void): Promise<boolean> {
    const platform = new GIPlatformImpl(device, { label: 'dispose-release held' });
    describeScene(platform);
    await ready(device, platform);
    const treesRef = sceneTreesRef(platform);
    platform.dispose();
    await device.queue.onSubmittedWorkDone();
    await collectGarbage(gc);
    const collected = treesRef.deref() === undefined;
    assert(!platform.isReady, 'a disposed platform says it is ready');
    return collected;
}

/** That the device the platforms were made on still takes work: the release must not come from a lost device. */
async function checkDeviceAlive(device: GPUDevice): Promise<void> {
    const buffer = device.createBuffer({ label: 'dispose-release alive check', size: 16, usage: GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, new Uint32Array([1, 2, 3, 4]));
    await device.queue.onSubmittedWorkDone();
    buffer.destroy();
}

/** A device of its own, to destroy: a fresh adapter, since an adapter gives only one device. */
async function separateDevice(): Promise<GPUDevice> {
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'no second adapter for the device-loss checks');
    // Subgroups, so the platform takes the same GPU tree path as on the page's own device.
    const features: GPUFeatureName[] = adapter.features.has('subgroups') ? ['subgroups'] : [];
    return adapter.requestDevice({ requiredFeatures: features });
}

function errorOf(call: () => void): unknown {
    try {
        call();
    } catch (error) {
        return error;
    }
    return null;
}

/** A live platform whose device is lost reports it, as before the fix. */
async function checkLiveLoss(): Promise<{ reason: string }> {
    const device = await separateDevice();
    const platform = new GIPlatformImpl(device, { label: 'dispose-release live loss' });
    describeScene(platform);
    await ready(device, platform);
    assert(platform.isReady, 'the live platform is not ready before its device is destroyed');
    await device.queue.onSubmittedWorkDone();
    device.destroy();
    const lost = await device.lost;
    // The platform's own `lost` handler ran before this page's (it subscribed first).
    assert(!platform.isReady, 'a live platform still says it is ready after its device was lost');
    const error = errorOf(() => platform.encode(device.createCommandEncoder(), IDLE_FRAME));
    assert(error instanceof GINotReadyError && error.reason === 'device-lost', `encode on a live platform with a lost device threw ${String(error)}, not GINotReadyError('device-lost')`);
    platform.dispose();
    return { reason: lost.reason };
}

/** A disposed platform doesn't react to its device's loss: it still says it was disposed. */
async function checkDisposedIgnoresLoss(): Promise<void> {
    const device = await separateDevice();
    const platform = new GIPlatformImpl(device, { label: 'dispose-release disposed loss' });
    describeScene(platform);
    await ready(device, platform);
    platform.dispose();
    await device.queue.onSubmittedWorkDone();
    device.destroy();
    await device.lost;
    await nextTask();
    const error = errorOf(() => platform.scene.createMaterial({ albedo: [1, 1, 1] }));
    assert(error instanceof Error && !(error instanceof GINotReadyError), `a disposed platform answered its device's loss: it threw ${String(error)}`);
    assert(error.message.includes('disposed'), `a disposed platform threw '${error.message}', not that it was disposed`);
}

await runGpuTest(
    async ({ device, log }) => {
        const gc = (globalThis as { gc?: () => void }).gc;
        assert(gc, 'gc() is not exposed: the runner starts Chrome with --js-flags=--expose-gc for pages whose test.json says "exposeGc": true');
        // The tree path the release is checked on: the GPU's (subgroups) unless the device has none.
        log(`subgroups: ${device.features.has('subgroups')}`);

        const results: ReleaseResult[] = [];
        for (const mergedStatics of [false, true]) {
            const result = await checkRelease(device, gc, mergedStatics);
            results.push(result);
            log(`merged statics ${mergedStatics ? 'on' : 'off'}: platform collected ${result.platformCollected}, trees collected ${result.treesCollected} (merged ${result.merged.instances} instances into ${result.merged.groups} groups)`);
        }
        const heldTreesCollected = await checkTreesReleasedWhileHeld(device, gc);
        log(`disposed platform still held: trees collected ${heldTreesCollected}`);
        await checkDeviceAlive(device);

        const merging = results.find((result) => result.mergedStatics);
        assert(merging && merging.merged.groups > 0 && merging.merged.meshesMergedAway === STATIC_MESHES, `merged statics on merged ${merging?.merged.meshesMergedAway ?? 0} of ${STATIC_MESHES} single-use meshes away: the merged case didn't run merged`);
        for (const result of results) {
            const lever = `merged statics ${result.mergedStatics ? 'on' : 'off'}`;
            assert(result.platformCollected, `${lever}: the disposed platform was not collected while its device lives (pmndrs/gi#252)`);
            assert(result.treesCollected, `${lever}: the disposed platform's SceneTrees were not collected while its device lives (pmndrs/gi#252)`);
        }
        assert(heldTreesCollected, "a disposed platform the host still holds kept its SceneTrees (PlatformRayQueries' settled promise, pmndrs/gi#252)");

        const liveLoss = await checkLiveLoss();
        log(`live platform on a destroyed device: not ready, encode throws device-lost (lost reason '${liveLoss.reason}')`);
        await checkDisposedIgnoresLoss();
        log('disposed platform on a destroyed device: still says it was disposed');

        return { results, heldTreesCollected, liveLoss };
    },
    { optionalFeatures: ['subgroups'] },
);
