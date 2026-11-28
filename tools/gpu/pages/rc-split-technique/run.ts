/**
 * The pieces `rc-split-technique`'s checks share: a run of the technique on
 * its own platform with the page's screen, the scenes' triangle soups, and
 * the readback and comparison of the technique's irradiance.
 */

import type { FrameCamera, FrameInput } from '../../../../packages/ddgi-core/src/platform/contract/frame.ts';
import type { SceneApi } from '../../../../packages/ddgi-core/src/platform/contract/scene.ts';
import { GIPlatformImpl } from '../../../../packages/ddgi-core/src/platform/gi-platform.ts';
import type { SplitRcOptions } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/solver.ts';
import { SplitRcTechnique } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/technique.ts';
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
// A run: one platform, the technique, a screen
// ---------------------------------------------------------------------------

export interface Run {
    readonly platform: GIPlatformImpl;
    readonly technique: SplitRcTechnique;
    readonly screen: PageScreen;
    /** Runs frames at the view: the host's encode, the page's screen, the platform's screen stage. */
    frames(view: DownView | PageView, count: number): Promise<void>;
    /** Frames of the platform alone until its trees are built, so the technique's next frame sees the scene as it is now. */
    settle(view: DownView | PageView): Promise<void>;
    dispose(): void;
}

export async function startRun(device: GPUDevice, storage: ScreenStorage, settings: SplitRcOptions, side: number, describe: (scene: SceneApi) => void): Promise<Run> {
    const platform = new GIPlatformImpl(device, { label: `rc-split-technique ${storage.name}` });
    const technique = platform.addTechnique(new SplitRcTechnique(settings));
    platform.setOutput(technique);
    await platform.prepare();
    describe(platform.scene);
    const screen = await PageScreen.create(platform, device, storage, side);
    const reversed = storage.depth === 'depth32float';
    const input = (camera: FrameCamera): FrameInput => ({ deltaTime: 1 / 60, budget: { units: 0 }, camera });
    const run: Run = {
        platform,
        technique,
        screen,
        async frames(view, count) {
            const page = asPageView(view);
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
            for (let round = 0; round < 2; round++) {
                const encoder = device.createCommandEncoder({ label: 'rc-split-technique settle' });
                platform.encode(encoder, input(camera));
                device.queue.submit([encoder.finish()]);
                await platform.rays.whenBuilt();
            }
            await device.queue.onSubmittedWorkDone();
            assert(!platform.rays.building, 'the platform still reports trees building');
        },
        dispose() {
            screen.dispose();
            platform.dispose();
        },
    };
    return run;
}

/** A look-down view as the page's general view. */
function asPageView(view: DownView | PageView): PageView {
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

/** The largest difference of any pixel from its answer (irradiance over π), as a share of `scale`, and the mean. */
export function errors(what: string, shaded: Float32Array, view: DownView, answerAt: (point: Vector) => readonly number[], scale: number) {
    let largest = 0;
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
                largest = Math.max(largest, error);
                sum += error;
                count += 1;
            }
        }
    }
    return { largest, mean: sum / count };
}

