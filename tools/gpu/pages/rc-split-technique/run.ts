/**
 * The pieces `rc-split-technique`'s checks share: a run of the technique on
 * its own platform with the page's screen, a run of both of its paths on one
 * platform, a solver's frame driven by the page, the scenes' triangle soups,
 * and the readback and comparison of the technique's irradiance.
 */

import type { FrameCamera, FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import type { InstanceHandle, MaterialHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { MaterialDescriptor, SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import type { GpuTimerScope } from '../../../../packages/core/src/platform/contract/timing.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { MeshTreeOptions } from '../../../../packages/core/src/platform/trace/ray-queries.ts';
import type { SplitRcScreen } from '../../../../packages/radiance-cascades/src/probes.ts';
import { splitRcHistoryCutBin, type SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { SplitRcTechnique, type SplitRcTracePath } from '../../../../packages/radiance-cascades/src/technique.ts';
import type { SplitRcFusedTrace } from '../../../../packages/radiance-cascades/src/transport.ts';
import { assert } from '../../client.ts';
import { withPageSettings } from '../rc-split-shared/page-settings.ts';
import { pageLightStorage } from '../rc-split-shared/light-storage.ts';
import { IDENTITY, rectangle, soupMesh } from '../rc-split-shared/platform.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { downPageView, PageScreen, pixelPoint, type DownView, type PageView, type ScreenStorage, type Vector } from './screen.ts';

// The triangle soups are shared with the solver pages that trace on the platform (rc-split-shared/platform.ts).
export { IDENTITY, rectangle, soupMesh };

// ---------------------------------------------------------------------------
// rc-split-solver's limits (see that page for why each is what it is)
// ---------------------------------------------------------------------------

/** A pixel's largest error where the light is the same from every direction: only rounding is in the way. */
export const FLAT_TOLERANCE = 2e-3;
/** The half-covered sky's largest and mean pixel error, as a share of the ceiling's light. */
export const CEILING_TOLERANCE = 0.08;
export const CEILING_MEAN_TOLERANCE = 0.015;
/** Frames before the half-covered and open skies are checked. */
export const CEILING_FRAMES = 60;

// ---------------------------------------------------------------------------
// rc-split-solver's floor under the sky, half covered by a glowing ceiling
// ---------------------------------------------------------------------------

export const SKY: Vector = [0.1, 0.3, 0.6];
export const CEILING: Vector = [0.9, 0.5, 0.2];
export const CEILING_HEIGHT = 1;

/** The sky scene's floor: a grey that reflects half the light, and sends none of its own. */
export const FLOOR_GREY: Partial<MaterialDescriptor> = { albedo: [0.5, 0.5, 0.5], emissive: [0, 0, 0] };

/**
 * The floor as the checks of light the same from every direction set it: no
 * reflection, and glowing with the sky's own light, so a ray that reaches it
 * brings what a ray to the sky would.
 *
 * Why: the pixels' normals stored as 0..1 bytes can't hold a floor's (0, 1,
 * 0). Its zeros store as 128 / 255 and read back as 1 / 255, so the stored
 * normal leans 0.32 degrees, and some rays turned to its side go that far
 * below the floor's plane and hit the floor. With the directions' layout
 * turned (`directionFrame: 'diagonal'`) those rays land in directions the
 * floor's plane cuts, whose centres stand above it, and a pixel near the
 * screen's edge, whose probes have few rays, read up to 0.48% dark against
 * a grey floor (Apple M5 Pro). How many there are depends on how the ray
 * sequence falls in each probe, so no exact bound follows from the lean. A
 * floor with the sky's light makes them bring the right light, so the answer
 * stays the sky exactly, whatever the normals' storage and the layout.
 */
export const FLOOR_THE_SKYS_LIGHT: Partial<MaterialDescriptor> = { albedo: [0, 0, 0], emissive: SKY, emissiveIntensity: 1 };

/** The floor, 400 m wide, and a ceiling as wide that starts at x = 0 and covers x > 0. */
export function describeSkyScene(scene: SceneApi): { ceiling: InstanceHandle; ceilingMaterial: MaterialHandle; floorMaterial: MaterialHandle } {
    // Front faces up for the floor and down for the ceiling; both double-sided all the same.
    const floor = soupMesh(scene, rectangle([-200, 0, -200], [0, 0, 400], [400, 0, 0]), 'floor');
    const cover = soupMesh(scene, rectangle([0, CEILING_HEIGHT, -200], [400, 0, 0], [0, 0, 400]), 'ceiling');
    const floorMaterial = scene.createMaterial({ ...FLOOR_GREY, doubleSided: true, label: 'floor' });
    const ceilingMaterial = scene.createMaterial({ albedo: [0, 0, 0], emissive: CEILING, emissiveIntensity: 1, doubleSided: true, label: 'ceiling' });
    scene.createInstance({ mesh: floor, materials: [floorMaterial], transform: IDENTITY, label: 'floor' });
    const ceiling = scene.createInstance({ mesh: cover, materials: [ceilingMaterial], transform: IDENTITY, label: 'ceiling' });
    scene.setEnvironment({ type: 'color', color: SKY, intensity: 1 });
    return { ceiling, ceilingMaterial, floorMaterial };
}

/** The share of the cosine-weighted sky the ceiling covers from a floor point at x: the edge is at x = 0. */
export function shareOfCeiling(x: number): number {
    return (1 - -x / Math.hypot(x, CEILING_HEIGHT)) / 2;
}

/** The half-covered sky's answer at a floor point: the ceiling's share of its light, the sky's the rest. */
export function halfCoveredAnswer(point: Vector): number[] {
    const share = shareOfCeiling(point[0]);
    return [0, 1, 2].map((channel) => share * CEILING[channel] + (1 - share) * SKY[channel]);
}

// ---------------------------------------------------------------------------
// Which path a technique takes
// ---------------------------------------------------------------------------

/**
 * Storage buffers the fused kernel binds, by the design (DECISIONS
 * 2026-11-29): the platform's tracer and scene 5, the probe storage, the
 * lanes' records and the history, and with the second bounce last frame's
 * merged light.
 */
export const FUSED_STORAGE_BUFFERS = { withBounce: 9, withoutBounce: 8 } as const;

/**
 * The path a technique with these settings must take on this device: forced
 * by `fusedTrace`, else fused where the device binds enough storage buffers.
 * Where the device binds less than the history's size at once, the history
 * is two ranges and the fused kernel binds one more (pmndrs/gi#62).
 */
export function expectedTracePath(device: GPUDevice, settings: SplitRcOptions): SplitRcTracePath {
    if (settings.fusedTrace !== undefined) return settings.fusedTrace ? 'fused' : 'separate';
    const historyIsCut = splitRcHistoryCutBin(settings, device.limits.maxStorageBufferBindingSize) !== null;
    const needed = (settings.secondBounce ? FUSED_STORAGE_BUFFERS.withBounce : FUSED_STORAGE_BUFFERS.withoutBounce) + (historyIsCut ? 1 : 0);
    return device.limits.maxStorageBuffersPerShaderStage >= needed ? 'fused' : 'separate';
}

// ---------------------------------------------------------------------------
// A run: one platform, the technique, a screen
// ---------------------------------------------------------------------------

export interface Run {
    readonly platform: GIPlatformImpl;
    readonly technique: SplitRcTechnique;
    /** The page's screen: replaced by `resize`, as a host makes new screen textures when its canvas changes size. */
    readonly screen: PageScreen;
    /** A new screen of `side` × `side` pixels in place of the current one. */
    resize(side: number): Promise<void>;
    /** Runs frames at the view: the host's encode, the page's screen, the platform's screen stage. */
    frames(view: DownView | PageView, count: number): Promise<void>;
    /** Frames of the platform alone until its trees are built, so the technique's next frame sees the scene as it is now. */
    settle(view: DownView | PageView): Promise<void>;
    dispose(): void;
}

/**
 * @param meshTrees How the platform builds the scene's trees: left out, as a
 * host's platform does (the GPU's H-PLOC where the device has subgroups,
 * tinybvh where it does not); `{ gpuFirst: false }` for tinybvh's trees on
 * any device, to show an answer does not depend on the tree.
 */
export async function startRun(device: GPUDevice, storage: ScreenStorage, settings: SplitRcOptions, side: number, describe: (scene: SceneApi) => void, meshTrees?: MeshTreeOptions): Promise<Run> {
    const platform = new GIPlatformImpl(device, { label: `rc-split-technique ${storage.name}`, meshTrees });
    // The page's known answers are without the second bounce unless a check asks for it; the technique's own default is on.
    // The environment's light storage, direction frame and bounce level under the page's own (light-storage.ts, page-settings.ts).
    const techniqueSettings: SplitRcOptions = { secondBounce: false, lightStorage: pageLightStorage(), ...withPageSettings(settings) };
    const technique = platform.addTechnique(new SplitRcTechnique(techniqueSettings));
    platform.setOutput(technique);
    await platform.prepare();
    const expectedPath = expectedTracePath(device, techniqueSettings);
    assert(technique.tracePath === expectedPath, `the technique took the ${technique.tracePath} path, expected ${expectedPath} (${device.limits.maxStorageBuffersPerShaderStage} storage buffers a stage allowed)`);
    describe(platform.scene);
    let screen = await PageScreen.create(platform, device, storage, side);
    const reversed = storage.reversedDepth;
    const input = (camera: FrameCamera): FrameInput => ({ deltaTime: 1 / 60, budget: { units: 0 }, camera });
    const run: Run = {
        platform,
        technique,
        get screen() {
            return screen;
        },
        async resize(newSide) {
            await device.queue.onSubmittedWorkDone();
            screen.dispose();
            screen = await PageScreen.create(platform, device, storage, newSide);
        },
        async frames(view, count) {
            const page = asPageView(view);
            assert(page.side === screen.screen.width, `the view is ${page.side} pixels wide, the screen ${screen.screen.width}`);
            const camera = page.frameCamera(reversed);
            for (let frame = 0; frame < count; frame++) {
                const encoder = device.createCommandEncoder({ label: 'rc-split-technique frame' });
                platform.encode(encoder, input(camera));
                screen.encode(encoder, camera, page.rays);
                platform.encodeScreen(encoder, screen.screen);
                device.queue.submit([encoder.finish()]);
            }
            await device.queue.onSubmittedWorkDone();
        },
        async settle(view) {
            const camera = asPageView(view).frameCamera(reversed);
            // An update starts what the scene's changes need (mesh trees, a top-level shape) and
            // places what has arrived, and placing trees can ask for another shape. So: update,
            // and wait, until an update leaves nothing building. `building` is read right after
            // an update and not after a wait: between updates the top level's quality check can
            // bring a better shape, which counts as building until the next update swaps it in,
            // while rays trace the current shape as before. On the Intel adapter that happened in
            // every run, on the RTX 3060 in one of five (pmndrs/gi#138).
            const MOST_ROUNDS = 8;
            let built = false;
            for (let round = 0; round < MOST_ROUNDS && !built; round++) {
                const encoder = device.createCommandEncoder({ label: 'rc-split-technique settle' });
                platform.encode(encoder, input(camera));
                device.queue.submit([encoder.finish()]);
                built = round > 0 && !platform.rays.building;
                if (!built) await platform.rays.whenBuilt();
            }
            await device.queue.onSubmittedWorkDone();
            assert(built, `the platform still reports trees building after ${MOST_ROUNDS} updates: ${JSON.stringify(platform.rays.meshTreeCounts)} ${JSON.stringify(platform.rays.topLevelCounters)}`);
        },
        dispose() {
            screen.dispose();
            platform.dispose();
        },
    };
    return run;
}

// ---------------------------------------------------------------------------
// Both paths on one platform, and a solver's frame driven by the page
// ---------------------------------------------------------------------------

/**
 * One platform with two techniques and one screen: both read the same depth
 * and normals from the same tracer. Their frames are driven by the page
 * (`DrivenSolver`), after a first frame through the platform has made each
 * one's world positions.
 */
export interface TwoTechniqueRun {
    readonly platform: GIPlatformImpl;
    readonly first: SplitRcTechnique;
    readonly second: SplitRcTechnique;
    readonly screen: PageScreen;
    /** One frame of the platform, the page's screen and both techniques: afterwards each holds the view's world positions. */
    frameThroughPlatform(view: PageView): Promise<void>;
    settle(view: PageView): Promise<void>;
    dispose(): void;
}

/** {@link TwoTechniqueRun} with the same settings, one technique forced onto each path. */
export interface PairRun extends TwoTechniqueRun {
    readonly separate: SplitRcTechnique;
    readonly fused: SplitRcTechnique;
}

export async function startPairRun(device: GPUDevice, storage: ScreenStorage, settings: SplitRcOptions, side: number, describe: (scene: SceneApi) => void): Promise<PairRun> {
    const run = await startTwoTechniqueRun(device, storage, `both paths, ${storage.name}`, [{ ...settings, fusedTrace: false }, { ...settings, fusedTrace: true }], side, describe);
    const [separate, fused] = [run.first, run.second];
    assert(separate.tracePath === 'separate' && fused.tracePath === 'fused', `the two techniques took the ${separate.tracePath} and ${fused.tracePath} paths`);
    return { ...run, separate, fused };
}

/**
 * Two techniques of the given settings on one platform and screen, the
 * first one's irradiance the platform's output. Both default to the second
 * bounce off and the page's light storage, direction frame and bounce
 * level, as `startRun` does.
 */
export async function startTwoTechniqueRun(
    device: GPUDevice,
    storage: ScreenStorage,
    label: string,
    settings: readonly [SplitRcOptions, SplitRcOptions],
    side: number,
    describe: (scene: SceneApi) => void,
): Promise<TwoTechniqueRun> {
    const platform = new GIPlatformImpl(device, { label: `rc-split-technique ${label}` });
    const [first, second] = settings.map((own) => platform.addTechnique(new SplitRcTechnique({ secondBounce: false, lightStorage: pageLightStorage(), ...withPageSettings(own) })));
    platform.setOutput(first);
    await platform.prepare();
    describe(platform.scene);
    const screen = await PageScreen.create(platform, device, storage, side);
    const reversed = storage.reversedDepth;
    const input = (camera: FrameCamera): FrameInput => ({ deltaTime: 1 / 60, budget: { units: 0 }, camera });
    return {
        platform,
        first,
        second,
        screen,
        async frameThroughPlatform(view) {
            const camera = view.frameCamera(reversed);
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique frame of both techniques' });
            platform.encode(encoder, input(camera));
            screen.encode(encoder, camera, view.rays);
            platform.encodeScreen(encoder, screen.screen);
            device.queue.submit([encoder.finish()]);
            await device.queue.onSubmittedWorkDone();
        },
        async settle(view) {
            const camera = view.frameCamera(reversed);
            for (let round = 0; round < 2; round++) {
                const encoder = device.createCommandEncoder({ label: 'rc-split-technique settle' });
                platform.encode(encoder, input(camera));
                device.queue.submit([encoder.finish()]);
                await platform.rays.whenBuilt();
            }
            await device.queue.onSubmittedWorkDone();
        },
        dispose() {
            screen.dispose();
            platform.dispose();
        },
    };
}

/**
 * A technique's solver run by the page with `solver.encode`, as the
 * technique's `encodeScreen` runs it, minus the world positions pass: the
 * positions are the ones the technique's last frame through the platform
 * made, so the view must not have changed since. For timing with the page's
 * own timer, and for handing the fused path a fused trace of the page's.
 */
export class DrivenSolver {
    private readonly solverScreen: SplitRcScreen;
    private readonly shaded: GPUTextureView;

    constructor(
        readonly technique: SplitRcTechnique,
        screen: PageScreen,
    ) {
        const positions = technique.worldPositions;
        const irradiance = technique.irradiance;
        assert(positions && irradiance, 'the technique should have run a frame through the platform first');
        const { width, height, normal, normalEncoding } = screen.screen;
        this.solverScreen = { worldPosition: positions.createView(), worldNormal: normal.createView({ baseMipLevel: 0, mipLevelCount: 1 }), width, height, normalEncoding };
        this.shaded = irradiance.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    }

    /**
     * Encodes one frame of the solver. On the fused path `fusedTrace`, if
     * given, stands in for the technique's own (a page's wrapper of it).
     */
    encode(encoder: GPUCommandEncoder, camera: FrameCamera, options: { timer?: GpuTimerScope; fusedTrace?: SplitRcFusedTrace } = {}): void {
        const { technique } = this;
        const solver = technique.solver;
        assert(solver, 'the technique should be prepared');
        const tracer = technique.tracePath === 'fused' ? { fusedTrace: options.fusedTrace ?? technique.fusedTrace! } : { transport: technique.transport! };
        solver.encode(encoder, {
            ...tracer,
            screen: this.solverScreen,
            camera: [camera.position[0], camera.position[1], camera.position[2]],
            shaded: this.shaded,
            timer: options.timer,
        });
    }
}

/** A look-down view as the page's general view. */
export function asPageView(view: DownView | PageView): PageView {
    return 'rays' in view ? view : downPageView(view);
}

// ---------------------------------------------------------------------------
// Readbacks and comparisons
// ---------------------------------------------------------------------------

/** The technique's irradiance: four floats a pixel. */
export async function readIrradiance(device: GPUDevice, run: Run, side: number): Promise<Float32Array> {
    const texture = run.technique.irradiance;
    assert(texture && texture.width === side && texture.height === side, `the irradiance texture should be ${side} x ${side}`);
    return halves(await readTexture(device, texture, 8, side, side));
}

/** The largest difference of any pixel from its answer (irradiance over π), as a share of `scale`, the pixel where it is, and the mean. */
export function errors(what: string, shaded: Float32Array, view: DownView, answerAt: (point: Vector) => readonly number[], scale: number) {
    let largest = 0;
    let worstPixel = [-1, -1];
    let sum = 0;
    let count = 0;
    for (let y = 0; y < view.side; y++) {
        for (let x = 0; x < view.side; x++) {
            const index = y * view.side + x;
            assert(shaded[index * 4 + 3] === 1, `${what}: pixel ${index} has no known irradiance`);
            const answer = answerAt(pixelPoint(view, x, y));
            for (let channel = 0; channel < 3; channel++) {
                const error = Math.abs(shaded[index * 4 + channel] / Math.PI - answer[channel]) / scale;
                assert(Number.isFinite(error), `${what}: pixel ${index} is not a finite number`);
                if (error > largest) worstPixel = [x, y];
                largest = Math.max(largest, error);
                sum += error;
                count += 1;
            }
        }
    }
    return { largest, worstPixel, mean: sum / count };
}

