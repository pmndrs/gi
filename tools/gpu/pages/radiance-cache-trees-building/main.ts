/**
 * pmndrs/gi#159: the radiance cache traces nothing before the platform's
 * first mesh trees are built. Rays miss a mesh that has no tree yet
 * (`rays.building`, trace/ray-queries.ts), so a screen traced then sees the
 * sky where the scene is, and the cache keeps that in its screen probes'
 * history, its world cache and its denoiser.
 *
 * The scene: a black floor under a blue sky, its tree built before the
 * technique's first screen; then a box glowing orange over it (four walls and
 * a ceiling, no floor) added just before that screen, so the box's mesh is
 * still waiting for its first tree while the screen runs. The camera looks
 * straight down at the floor from inside the box, so every probe ray from
 * the floor hits the box once its tree is there, and the sky before. The
 * page's screen is drawn through the platform's tracer and finds the floor
 * either way (its tree is built).
 *
 * - The screen while the box's tree is building: the technique says it is
 *   waiting (`waitingForTrees`) and made no screen resources (`probes` is
 *   null: nothing was traced, and the shading module still reads its
 *   "no irradiance" placeholders).
 * - The screen after `rays.whenBuilt()`: the technique traced, and the GI
 *   term the composite reads (the denoised irradiance) on the floor has the
 *   glow's colour: each channel within `FIRST_FRAME_TOLERANCE` of its value
 *   after `SETTLE_FRAMES` frames. A frame traced while the box was missing
 *   would leave the sky's blue in the history.
 *
 * The technique runs with its defaults, as a host gets it. Correctness only,
 * no timing (DECISIONS 2026-11-09). `pnpm test:gpu --filter radiance-cache-trees-building --gpu nvidia`.
 */

import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import { assert, drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

type Vec3 = [number, number, number];

const WIDTH = 320;
const HEIGHT = 180;
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
/** The sky: blue, so a frame that saw it instead of the box leaves blue in the history. */
const SKY: Vec3 = [0.1, 0.3, 1];
/** The box's glow: orange, a tenth of the sky's blue. */
const BOX_GLOW: Vec3 = [0.4, 0.2, 0.1];
/** The box over the floor: 3 m wide, 2 m high, its lower corner here. */
const BOX_LOW: Vec3 = [-1.5, 0, -1.5];
const BOX_SIZE: Vec3 = [3, 2, 3];
/** Straight down at the floor from 0.4 m, well inside the box: every probe ray from the floor meets a wall or the ceiling. */
const CAMERA: PageCamera = { position: [0.03, 0.4, 0.02], target: [0.03, 0, 0.02], fovYDeg: 60, near: 0.05, far: 100 };
/** Frames after the first traced one at which the GI term is taken as settled. */
const SETTLE_FRAMES = 32;
/** How far each channel of the first traced frame may sit from its settled value. */
const FIRST_FRAME_TOLERANCE = 0.1;

/** Two triangles spanning `corner`, `corner + edgeA` and `corner + edgeB`. */
function rectangle(corner: Vec3, edgeA: Vec3, edgeB: Vec3): number[] {
    const at = (a: number, b: number) => [corner[0] + edgeA[0] * a + edgeB[0] * b, corner[1] + edgeA[1] * a + edgeB[1] * b, corner[2] + edgeA[2] * a + edgeB[2] * b];
    return [...at(0, 0), ...at(1, 0), ...at(1, 1), ...at(0, 0), ...at(1, 1), ...at(0, 1)];
}

/** A triangle soup as one mesh and one double-sided instance of `material`. */
function addSoup(platform: GIPlatformImpl, positions: number[], material: Parameters<GIPlatformImpl['scene']['createMaterial']>[0]): void {
    const scene = platform.scene;
    const vertices = positions.length / 3;
    const mesh = scene.createMesh({ positions: Float32Array.from(positions), indices: Uint32Array.from({ length: vertices }, (_, index) => index), label: material.label });
    scene.createInstance({ mesh, materials: [scene.createMaterial(material)], transform: IDENTITY, label: material.label });
}

/** The box's four walls and ceiling. */
function boxWalls(): number[] {
    const low = BOX_LOW;
    const [x, y, z] = BOX_SIZE;
    return [
        ...rectangle([low[0], y, low[2]], [x, 0, 0], [0, 0, z]),
        ...rectangle(low, [x, 0, 0], [0, y, 0]),
        ...rectangle([low[0], 0, low[2] + z], [x, 0, 0], [0, y, 0]),
        ...rectangle(low, [0, 0, z], [0, y, 0]),
        ...rectangle([low[0] + x, 0, low[2]], [0, 0, z], [0, y, 0]),
    ];
}

/** The mean colour of an `rgba16float` texture over the screen (every pixel is floor). */
async function meanColour(device: GPUDevice, texture: GPUTexture): Promise<Vec3> {
    const values = halves(await readTexture(device, texture, 8, WIDTH, HEIGHT));
    const sum: Vec3 = [0, 0, 0];
    for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) {
        for (let channel = 0; channel < 3; channel++) sum[channel] += values[pixel * 4 + channel];
    }
    return sum.map((value) => value / (WIDTH * HEIGHT)) as Vec3;
}

async function run(device: GPUDevice) {
    const platform = new GIPlatformImpl(device, { label: 'radiance-cache-trees-building' });
    const technique = platform.addTechnique(new RadianceCacheTechnique());
    platform.setOutput(technique);
    await platform.prepare();
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    try {
        addSoup(platform, rectangle([-50, 0, -50], [0, 0, 100], [100, 0, 0]), { albedo: [0, 0, 0], doubleSided: true, label: 'black floor' });
        platform.scene.setEnvironment({ type: 'color', color: SKY, intensity: 1 });
        const frameInput: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(CAMERA, WIDTH, HEIGHT) };
        const hostFrame = (withScreen: boolean): void => {
            const encoder = device.createCommandEncoder({ label: 'radiance-cache-trees-building' });
            platform.encode(encoder, frameInput);
            screen.encode(encoder, CAMERA);
            if (withScreen) platform.encodeScreen(encoder, screen.screen);
            device.queue.submit([encoder.finish()]);
        };

        // The floor's tree, built and placed with no screen yet: the technique has not looked at the trees.
        hostFrame(false);
        await platform.rays.whenBuilt();
        hostFrame(false);
        await device.queue.onSubmittedWorkDone();
        assert(!platform.rays.building, 'the floor tree should be built and placed before the box is added');
        assert(technique.waitingForTrees, 'before its first screen the technique should still wait for the trees');

        // The box, added just before the technique's first screen: its tree starts building in this frame's update.
        addSoup(platform, boxWalls(), { albedo: [0, 0, 0], emissive: BOX_GLOW, emissiveIntensity: 1, doubleSided: true, label: 'glowing box' });
        hostFrame(true);
        const buildingDuringFirstScreen = platform.rays.building;
        await device.queue.onSubmittedWorkDone();
        assert(buildingDuringFirstScreen, "the box's tree should still be building during the first screen (the check needs it)");
        assert(technique.waitingForTrees, "with the box's tree still building, the technique should say it is waiting");
        assert(technique.probes === null, "with the box's tree still building, the technique traced a screen (it made its probes)");

        // The tree built; the next frame's update places it, and the technique traces its first screen.
        await platform.rays.whenBuilt();
        hostFrame(true);
        await device.queue.onSubmittedWorkDone();
        assert(!technique.waitingForTrees, 'with every tree built the technique should stop waiting');
        const giTerm = (): GPUTexture => {
            const probes = technique.probes;
            assert(probes !== null, 'the technique should have traced a screen once the trees were built');
            return probes.denoisedIrradiance ?? probes.irradiance;
        };
        const first = await meanColour(device, giTerm());
        for (let index = 1; index < SETTLE_FRAMES; index++) hostFrame(true);
        await device.queue.onSubmittedWorkDone();
        const settled = await meanColour(device, giTerm());
        const offBy = first.map((value, channel) => value / Math.max(settled[channel], 1e-9) - 1) as Vec3;
        const channels = ['red', 'green', 'blue'];
        for (let channel = 0; channel < 3; channel++) {
            assert(
                Math.abs(offBy[channel]) < FIRST_FRAME_TOLERANCE,
                `the first frame after the box's tree was built reads ${channels[channel]} ${first[channel].toPrecision(4)}, ${(offBy[channel] * 100).toFixed(1)}% from its settled ${settled[channel].toPrecision(4)} (the sky left in the history?)`,
            );
        }
        return { worldCache: technique.worldCacheInUse, buildingDuringFirstScreen, first, settled, offByPercent: offBy.map((value) => Number((value * 100).toFixed(2))) };
    } finally {
        screen.dispose();
        platform.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const result = await run(device);
    await drainDevice(device);
    reportGpuTest({ status: deviceErrors.length === 0 ? 'pass' : 'fail', data: result, adapter: summarizeAdapterInfo(device.adapterInfo, device.features), deviceErrors, startTime });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
