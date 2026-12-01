/**
 * The pieces `rc-split-technique`'s checks share: a run of the technique on
 * its own platform with the page's screen, a run of both of its paths on one
 * platform, a solver's frame driven by the page, the scenes' triangle soups,
 * and the readback and comparison of the technique's irradiance.
 */

import type { FrameCamera, FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import type { InstanceHandle, MaterialHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import type { GpuTimerScope } from '../../../../packages/core/src/platform/contract/timing.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { SplitRcScreen } from '../../../../packages/radiance-cascades/src/probes.ts';
import { splitRcHistoryCutBin, type SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { SplitRcTechnique, type SplitRcTracePath } from '../../../../packages/radiance-cascades/src/technique.ts';
import type { SplitRcFusedTrace } from '../../../../packages/radiance-cascades/src/transport.ts';
import type { RcRGB } from '../../../../packages/radiance-cascades/src/standalone/transport.ts';
import { assert } from '../../client.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { downPageView, PageScreen, pixelPoint, type DownView, type PageView, type ScreenStorage, type Vector } from './screen.ts';

export const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** Two triangles for a rectangle given by a corner and its two edges, as a triangle soup. */
export function rectangle(corner: Vector, edgeA: Vector, edgeB: Vector): number[] {
    const at = (a: number, b: number) => [corner[0] + edgeA[0] * a + edgeB[0] * b, corner[1] + edgeA[1] * a + edgeB[1] * b, corner[2] + edgeA[2] * a + edgeB[2] * b];
    return [...at(0, 0), ...at(1, 0), ...at(1, 1), ...at(0, 0), ...at(1, 1), ...at(0, 1)];
}

/** A mesh of the platform from a triangle soup: every corner its own vertex. */
export function soupMesh(scene: SceneApi, positions: number[], label: string) {
    const vertices = positions.length / 3;
    return scene.createMesh({ positions: Float32Array.from(positions), indices: Uint32Array.from({ length: vertices }, (_, index) => index), label });
}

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

export const SKY: RcRGB = [0.1, 0.3, 0.6];
export const CEILING: RcRGB = [0.9, 0.5, 0.2];
export const CEILING_HEIGHT = 1;

/** The floor, 400 m wide, and a ceiling as wide that starts at x = 0 and covers x > 0. */
export function describeSkyScene(scene: SceneApi): { ceiling: InstanceHandle; ceilingMaterial: MaterialHandle; floorMaterial: MaterialHandle } {
    // Front faces up for the floor and down for the ceiling; both double-sided all the same.
    const floor = soupMesh(scene, rectangle([-200, 0, -200], [0, 0, 400], [400, 0, 0]), 'floor');
    const cover = soupMesh(scene, rectangle([0, CEILING_HEIGHT, -200], [400, 0, 0], [0, 0, 400]), 'ceiling');
    const floorMaterial = scene.createMaterial({ albedo: [0.5, 0.5, 0.5], doubleSided: true, label: 'floor' });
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

export async function startRun(device: GPUDevice, storage: ScreenStorage, settings: SplitRcOptions, side: number, describe: (scene: SceneApi) => void): Promise<Run> {
    const platform = new GIPlatformImpl(device, { label: `rc-split-technique ${storage.name}` });
    // The page's known answers are without the second bounce unless a check asks for it; the technique's own default is on.
    const techniqueSettings: SplitRcOptions = { secondBounce: false, ...settings };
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
 * One platform with two techniques of the same settings, one forced onto
 * each path, and one screen: both read the same depth and normals from the
 * same tracer. Their frames are driven by the page (`DrivenSolver`), after a
 * first frame through the platform has made each one's world positions.
 */
export interface PairRun {
    readonly platform: GIPlatformImpl;
    readonly separate: SplitRcTechnique;
    readonly fused: SplitRcTechnique;
    readonly screen: PageScreen;
    /** One frame of the platform, the page's screen and both techniques: afterwards each holds the view's world positions. */
    frameThroughPlatform(view: PageView): Promise<void>;
    settle(view: PageView): Promise<void>;
    dispose(): void;
}

export async function startPairRun(device: GPUDevice, storage: ScreenStorage, settings: SplitRcOptions, side: number, describe: (scene: SceneApi) => void): Promise<PairRun> {
    const platform = new GIPlatformImpl(device, { label: `rc-split-technique both paths, ${storage.name}` });
    const separate = platform.addTechnique(new SplitRcTechnique({ secondBounce: false, ...settings, fusedTrace: false }));
    const fused = platform.addTechnique(new SplitRcTechnique({ secondBounce: false, ...settings, fusedTrace: true }));
    platform.setOutput(separate);
    await platform.prepare();
    assert(separate.tracePath === 'separate' && fused.tracePath === 'fused', `the two techniques took the ${separate.tracePath} and ${fused.tracePath} paths`);
    describe(platform.scene);
    const screen = await PageScreen.create(platform, device, storage, side);
    const reversed = storage.reversedDepth;
    const input = (camera: FrameCamera): FrameInput => ({ deltaTime: 1 / 60, budget: { units: 0 }, camera });
    return {
        platform,
        separate,
        fused,
        screen,
        async frameThroughPlatform(view) {
            const camera = view.frameCamera(reversed);
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique frame of both paths' });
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

