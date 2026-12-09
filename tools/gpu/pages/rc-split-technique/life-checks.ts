/**
 * `rc-split-technique`'s checks of the technique's life on one platform, on
 * rc-split-solver's half-covered sky, whose answer is worked out by hand
 * (`halfCoveredAnswer`):
 *
 * 1. **A resize:** frames at 48 × 48 pixels, then at 64 × 64 and at 30 × 30
 *    (no multiple of the 8-pixel workgroups), with no reset between: each
 *    time the irradiance and the world positions take the new size, the
 *    pixels settle to the answer again, and `memoryBytes` follows.
 * 2. **`resetHistory`:** the ceiling turned the sky's colour; one frame
 *    without a reset still shows the ceiling's orange (so the check below
 *    can tell), and one frame after a reset shows none of it.
 * 3. **A second `prepare`** after `maxProbes` changed: a new solver with the
 *    new capacity, and the half-covered sky settles again.
 * 4. **After `dispose`:** the technique's `encodeScreen` and `prepare`, and
 *    the platform's `encodeScreen` after its own `dispose`, throw errors
 *    that say so.
 *
 * And, on a scene of its own (`treesBuildingChecks`): **no frame before the
 * trees.** A technique whose scene still has a mesh waiting for its first
 * tree traces nothing (rays would miss that mesh and see the sky), and its
 * first frame once the tree is placed reads the exact answer.
 */

import type { TechniqueScreenFrame } from '../../../../packages/core/src/platform/contract/technique.ts';
import { assert } from '../../client.ts';
import { checkDownPositions } from './screen-checks.ts';
import {
    CEILING,
    CEILING_FRAMES,
    CEILING_MEAN_TOLERANCE,
    CEILING_TOLERANCE,
    describeSkyScene,
    errors,
    FLAT_TOLERANCE,
    FLOOR_GREY,
    FLOOR_THE_SKYS_LIGHT,
    halfCoveredAnswer,
    IDENTITY,
    readIrradiance,
    rectangle,
    SKY,
    soupMesh,
    startRun,
    type Run,
} from './run.ts';
import { downPageView, type DownView, type ScreenStorage } from './screen.ts';

/**
 * Probes of the first cascade at first: the 64 × 64 screen shows 4 m of
 * floor, a pixel a first-cascade cell (6.25 cm), so it needs 4,096 and more
 * for the cells the probes' lookups touch around it.
 */
const FIRST_MAX_PROBES = 8192;
/** After the second `prepare`: enough for the 30 × 30 screen's 900 cells. */
const SECOND_MAX_PROBES = 2048;
/**
 * The screen's sizes, in order: the first, larger, smaller (and no multiple
 * of the 8-pixel workgroups). The larger stays within the reach the limits
 * were set for: rc-split-solver's 3 m patch at 0.4 m up, where every pixel
 * lies well inside the first level of detail (4 m). At 80 × 80 the corners
 * are 3.6 m away, near where the coarser level blends in, and one run in
 * eleven had a pixel 8.7% off (the limit is 8%; the others 4.9 to 6.7%); at
 * 64 × 64 they are 2.9 m away.
 */
const SIDES = [48, 64, 30] as const;

/** rc-split-solver's patch at any size: a pixel a first-cascade cell, the camera 0.4 m up. */
function skyView(side: number): DownView {
    return { centre: [0.03, 0, 0.02], height: 0.4, pitch: 0.0625, side };
}

/**
 * What the technique should hold for a screen of `side` × `side`: the
 * solver's buffers, plus the world positions (16 bytes a pixel, `rgba32float`)
 * with their 80-byte camera constants and the irradiance (8 bytes a pixel,
 * `rgba16float`). The solver's own total is taken as it reports it: it is
 * checked part by part in rc-split-solver.
 */
function expectedMemory(run: Run, side: number): number {
    const solver = run.technique.solver;
    assert(solver, 'the technique should have a solver');
    return solver.memory.total + side * side * (16 + 8) + 80;
}

async function halfCoveredSettles(device: GPUDevice, run: Run, storage: ScreenStorage, side: number, what: string) {
    const view = skyView(side);
    await run.frames(view, CEILING_FRAMES);
    // readIrradiance asserts the texture's size.
    const shaded = await readIrradiance(device, run, side);
    const result = errors(what, shaded, view, halfCoveredAnswer, Math.max(...CEILING));
    assert(result.largest < CEILING_TOLERANCE, `${what}: a pixel is ${(result.largest * 100).toFixed(1)}% of the ceiling's light off`);
    assert(result.mean < CEILING_MEAN_TOLERANCE, `${what}: the pixels are ${(result.mean * 100).toFixed(2)}% of the ceiling's light off on average`);
    const positions = await checkDownPositions(device, run, view, storage, what);
    const counters = run.technique.counters;
    assert(counters['screen width'] === side && counters['screen height'] === side, `${what}: the counters say the screen is ${counters['screen width']} x ${counters['screen height']}`);
    const memory = run.technique.memoryBytes;
    assert(memory === expectedMemory(run, side), `${what}: the technique reports ${memory} bytes, its parts hold ${expectedMemory(run, side)}`);
    return { largest: result.largest, worstPixel: result.worstPixel, mean: result.mean, positionMetres: positions.largestMetres, memoryBytes: memory };
}

/** Whether a pixel's light is a share (0 to 1) of the sky's colour alone, as rc-split-solver tells after its reset. */
function isShareOfSky(shaded: Float32Array, pixel: number): boolean {
    const share = shaded[pixel * 4 + 2] / Math.PI / SKY[2];
    return share <= 1.003 && [0, 1, 2].every((channel) => Math.abs(shaded[pixel * 4 + channel] / Math.PI - share * SKY[channel]) < 2e-3);
}

export async function lifeChecks(device: GPUDevice, storage: ScreenStorage) {
    let handles: ReturnType<typeof describeSkyScene> | null = null;
    const run = await startRun(device, storage, { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: FIRST_MAX_PROBES }, SIDES[0], (scene) => {
        handles = describeSkyScene(scene);
    });
    try {
        assert(handles, 'the scene should be described');
        const { ceilingMaterial, floorMaterial } = handles;
        const { platform, technique } = run;

        // 1. Three sizes, no reset between.
        await run.settle(skyView(SIDES[0]));
        technique.resetHistory();
        const sizes: Record<string, unknown> = {};
        const memoryBySide: number[] = [];
        for (const [index, side] of SIDES.entries()) {
            if (index > 0) await run.resize(side);
            const result = await halfCoveredSettles(device, run, storage, side, `${storage.name}: a half-covered sky at ${side} x ${side}${index > 0 ? ' after a resize' : ''}`);
            sizes[`${side} x ${side}`] = result;
            memoryBySide.push(result.memoryBytes);
        }
        // The larger screen holds more and the smaller less: at least the two textures' difference.
        const textureBytes = (side: number) => side * side * (16 + 8);
        assert(memoryBySide[1] - memoryBySide[0] >= textureBytes(SIDES[1]) - textureBytes(SIDES[0]), `the memory should grow with the screen: ${memoryBySide}`);
        assert(memoryBySide[0] - memoryBySide[2] >= textureBytes(SIDES[0]) - textureBytes(SIDES[2]), `the memory should shrink with the screen: ${memoryBySide}`);

        // 2. The ceiling turns the sky's colour. Without a reset the probes still hold its orange. The floor
        // takes the sky's light too, so rays that 0..1 normals send below its plane find it (FLOOR_THE_SKYS_LIGHT).
        const side = SIDES[2];
        const view = skyView(side);
        platform.scene.updateMaterial(ceilingMaterial, { emissive: SKY });
        platform.scene.updateMaterial(floorMaterial, FLOOR_THE_SKYS_LIGHT);
        await run.settle(view);
        await run.frames(view, 1);
        const kept = await readIrradiance(device, run, side);
        let keptOrange = 0;
        for (let pixel = 0; pixel < side * side; pixel++) if (!isShareOfSky(kept, pixel)) keptOrange += 1;
        assert(keptOrange > (side * side) / 2, `${storage.name}: without a reset only ${keptOrange} pixels still show the ceiling's old light, so the reset check could not tell`);
        technique.resetHistory();
        // Built trees stay built: a reset does not make the technique wait for them again.
        assert(!technique.waitingForTrees, `${storage.name}: after a reset the technique should not wait for the trees again`);
        await run.frames(view, 1);
        const first = await readIrradiance(device, run, side);
        let lit = 0;
        for (let pixel = 0; pixel < side * side; pixel++) {
            if (first[pixel * 4 + 3] === 0) continue;
            assert(isShareOfSky(first, pixel), `${storage.name}: the first frame after a reset: pixel ${pixel} shows [${[0, 1, 2].map((c) => first[pixel * 4 + c] / Math.PI)}], not a share of the sky`);
            if (first[pixel * 4 + 2] > 0) lit += 1;
        }
        assert(lit > (side * side) / 2, `${storage.name}: the first frame after a reset lit only ${lit} pixels`);
        await run.frames(view, CEILING_FRAMES - 1);
        const allSky = errors(`${storage.name}: a ceiling the sky's colour`, await readIrradiance(device, run, side), view, () => SKY, Math.max(...SKY));
        assert(allSky.largest < FLAT_TOLERANCE, `${storage.name}: a ceiling the sky's colour: a pixel is ${(allSky.largest * 100).toFixed(2)}% off the sky`);
        const reset = { pixelsKeepingOldLightWithoutReset: keptOrange, pixelsLitAfterReset: lit, settled: allSky };

        // 3. The ceiling orange again, the floor grey again, and fewer probes: a second prepare.
        platform.scene.updateMaterial(ceilingMaterial, { emissive: CEILING });
        platform.scene.updateMaterial(floorMaterial, FLOOR_GREY);
        const oldSolver = technique.solver;
        const oldMemory = technique.memoryBytes;
        const firstCapacity = technique.counters['cascade 0 probes at most'];
        assert(firstCapacity === FIRST_MAX_PROBES, `the first cascade holds ${firstCapacity} probes, not maxProbes ${FIRST_MAX_PROBES}`);
        technique.settings.maxProbes = SECOND_MAX_PROBES;
        await platform.prepare();
        assert(technique.solver && technique.solver !== oldSolver, 'the second prepare should make a new solver');
        // maxProbes is "most probes of the first cascade" (settings.ts).
        const secondCapacity = technique.counters['cascade 0 probes at most'];
        assert(secondCapacity === SECOND_MAX_PROBES, `after the second prepare the first cascade holds ${secondCapacity} probes, not ${SECOND_MAX_PROBES}`);
        // Until the next screen the irradiance texture is 1 x 1 with nothing in it (technique-shading.ts).
        assert(technique.irradiance?.width === 1 && technique.irradiance.height === 1, 'after prepare the irradiance should be 1 x 1 until the next screen');
        // A new solver looks at the trees again before its first frame (they are built here, so it goes on at once).
        assert(technique.waitingForTrees, 'a second prepare should make the technique look at the trees again before tracing');
        await run.settle(view);
        const again = await halfCoveredSettles(device, run, storage, side, `${storage.name}: a half-covered sky after a second prepare with maxProbes ${SECOND_MAX_PROBES}`);
        assert(again.memoryBytes < oldMemory, `the technique holds ${again.memoryBytes} bytes with ${SECOND_MAX_PROBES} probes, ${oldMemory} with ${FIRST_MAX_PROBES}`);
        const secondPrepare = { ...again, memoryBytesBefore: oldMemory };

        // 4. Disposed: removeTechnique disposes it, and a host that still holds it gets a clear error.
        const camera = downPageView(view).frameCamera(storage.reversedDepth);
        const frame: TechniqueScreenFrame = {
            frame: 1,
            deltaTime: 1 / 60,
            camera,
            changes: { regions: [], global: [], receivers: [], lights: [], lightsOverflowed: false },
            units: 0,
            screen: run.screen.screen,
        };
        platform.removeTechnique(technique);
        assert(technique.memoryBytes === 0 && technique.irradiance === null && technique.solver === null, 'a disposed technique should hold nothing');
        const encodeError = thrownBy(() => technique.encodeScreen(device.createCommandEncoder(), frame));
        assert(/disposed/.test(encodeError), `encodeScreen after dispose should say the technique was disposed; it ${encodeError ? `says "${encodeError}"` : 'does not throw'}`);
        const prepareError = await technique.prepare().then(
            () => '',
            (error: unknown) => (error instanceof Error ? error.message : String(error)),
        );
        assert(/disposed/.test(prepareError), `prepare after dispose should say the technique was disposed; it ${prepareError ? `says "${prepareError}"` : 'does not throw'}`);
        platform.dispose();
        const platformError = thrownBy(() => platform.encodeScreen(device.createCommandEncoder(), run.screen.screen));
        assert(/disposed/.test(platformError), `the platform's encodeScreen after dispose should say so; it ${platformError ? `says "${platformError}"` : 'does not throw'}`);
        return { sizes, reset, secondPrepare, afterDispose: { encodeScreen: encodeError, prepare: prepareError, platformEncodeScreen: platformError } };
    } finally {
        // The platform's dispose does nothing the second time.
        run.dispose();
    }
}

/** The glow of the box `treesBuildingChecks` adds, and the walls and ceiling it covers the floor with: 3 m wide, 2 m high. */
const LATE_BOX_GLOW: [number, number, number] = [0.4, 0.2, 0.1];
const LATE_BOX_LOW: [number, number, number] = [-1.5, 0, -1.5];
const LATE_BOX_SIZE: [number, number, number] = [3, 2, 3];

/**
 * No frame before the trees. A black floor under the sky, its tree built
 * before the technique's first screen; then a glowing box over it (walls
 * and ceiling, no floor) added just before that screen, so the box's mesh is
 * still waiting for its first tree while the screen runs. The page's screen
 * finds the floor through the platform's tracer, so the screen shows
 * surfaces either way; the solver's rays, traced then, would miss the box
 * and bring the sky.
 *
 * - The screen while the box's tree is building: the technique says it is
 *   waiting, the solver ran no frame (`readStats` says frame 0), and the
 *   irradiance, at the screen's size, says no light is known (alpha 0).
 * - The screen after `whenBuilt`: the solver's frame 1, and every pixel
 *   reads the box's glow within FLAT_TOLERANCE (the furnace's exact answer:
 *   every ray from the floor hits the box). A frame traced while the tree was
 *   missing would have left the sky in the history.
 */
export async function treesBuildingChecks(device: GPUDevice, storage: ScreenStorage) {
    const side = SIDES[0];
    // The furnace's view: 0.75 m of floor in the middle of the box, the camera 0.4 m up.
    const view: DownView = { centre: [0.03, 0, 0.02], height: 0.4, pitch: 0.0156, side };
    const run = await startRun(device, storage, { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 1024 }, side, (scene) => {
        // The floor glows as the box will, and reflects nothing: rays that 0..1 normals send below its plane
        // then bring the box's light too (FLOOR_THE_SKYS_LIGHT in run.ts explains the lean). A black floor read
        // 0.22% dark at a pixel in the diagonal frame, over the 0.2% limit, in 2 of 5 runs (Apple M5 Pro).
        const floor = scene.createMaterial({ albedo: [0, 0, 0], emissive: LATE_BOX_GLOW, emissiveIntensity: 1, doubleSided: true, label: 'floor glowing as the box' });
        scene.createInstance({ mesh: soupMesh(scene, rectangle([-50, 0, -50], [0, 0, 100], [100, 0, 0]), 'floor'), materials: [floor], transform: IDENTITY, label: 'floor' });
        scene.setEnvironment({ type: 'color', color: SKY, intensity: 1 });
    });
    try {
        const { platform, technique } = run;
        // The floor's tree, built and placed with no screen yet: the technique has not looked at the trees.
        await run.settle(view);
        assert(technique.waitingForTrees, `${storage.name}: before its first screen the technique should still wait for the trees`);

        const [x, y, z] = LATE_BOX_SIZE;
        const low = LATE_BOX_LOW;
        const walls = [
            ...rectangle([low[0], y, low[2]], [x, 0, 0], [0, 0, z]),
            ...rectangle(low, [x, 0, 0], [0, y, 0]),
            ...rectangle([low[0], 0, low[2] + z], [x, 0, 0], [0, y, 0]),
            ...rectangle(low, [0, 0, z], [0, y, 0]),
            ...rectangle([low[0] + x, 0, low[2]], [0, 0, z], [0, y, 0]),
        ];
        const glow = platform.scene.createMaterial({ albedo: [0, 0, 0], emissive: LATE_BOX_GLOW, emissiveIntensity: 1, doubleSided: true, label: 'glowing box' });
        platform.scene.createInstance({ mesh: soupMesh(platform.scene, walls, 'glowing box'), materials: [glow], transform: IDENTITY, label: 'glowing box' });

        // A screen while the box's mesh waits for its first tree (its build starts in this frame's update).
        await run.frames(view, 1);
        const buildingAfterFrame = platform.rays.building;
        const statsWhileBuilding = await technique.readStats();
        assert(statsWhileBuilding.frame === 0, `${storage.name}: with the box's tree still building the solver ran frame ${statsWhileBuilding.frame}; it should run none`);
        const whileBuilding = await readIrradiance(device, run, side);
        for (let index = 0; index < whileBuilding.length; index++) {
            assert(whileBuilding[index] === 0, `${storage.name}: with the box's tree still building the irradiance should say no light is known, but value ${index} is ${whileBuilding[index]}`);
        }
        assert(technique.waitingForTrees, `${storage.name}: with the box's tree still building, the technique should say it is waiting`);

        // The tree built; the next frame's update places it, and the technique traces its first frame.
        await platform.rays.whenBuilt();
        await run.frames(view, 1);
        assert(!technique.waitingForTrees, `${storage.name}: with every tree built the technique should stop waiting`);
        const statsAfter = await technique.readStats();
        assert(statsAfter.frame === 1, `${storage.name}: the first screen after the trees should be the solver's frame 1, it was ${statsAfter.frame}`);
        const what = `${storage.name}: the first frame after the box's tree was built`;
        const first = errors(what, await readIrradiance(device, run, side), view, () => LATE_BOX_GLOW, Math.max(...LATE_BOX_GLOW));
        assert(first.largest < FLAT_TOLERANCE, `${what}: a pixel is ${(first.largest * 100).toFixed(2)}% of the glow off (the sky left in the history?)`);
        return { buildingAfterFrame, firstFrame: { largest: first.largest, mean: first.mean } };
    } finally {
        run.dispose();
    }
}

/** The message `run` throws, or '' when it doesn't. */
function thrownBy(run: () => void): string {
    try {
        run();
        return '';
    } catch (error) {
        return error instanceof Error ? error.message : String(error);
    }
}
