/**
 * A Split RC solver traced on the GI platform, for the pages that check the
 * solver on screens they write by hand (`rc-split-solver`,
 * `rc-split-bounce`), and the triangle soups their scenes are made of.
 *
 * The solver and its tracer are a `SplitRcTechnique`'s, on a platform of
 * their own: the platform's tracer, sky, lights and hit shading trace the
 * rays, in the fused trace-and-deposit kernel where the device allows it and
 * in the separate passes where it does not, as the technique picks. Since
 * pmndrs/gi#129 that is the only way Split RC traces.
 *
 * The page runs the solver's frames itself (`encode`), with its own screen
 * and camera, so the technique's screen stage (world positions from depth)
 * never runs: these pages check the solver, and `rc-split-technique` checks
 * the technique around it. Two of the technique's defaults differ from the
 * solver's (the second bounce and the response to scene changes, both on);
 * here they are the solver's unless a page asks, so the solver is the one
 * `SplitRadianceCascades.create` makes from the same settings.
 */

import type { FrameCamera } from '../../../../packages/core/src/platform/contract/frame.ts';
import type { SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import type { Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';
import type { SplitRcScreen } from '../../../../packages/radiance-cascades/src/probes.ts';
import type { SplitRadianceCascades, SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { SplitRcTechnique, type SplitRcTracePath } from '../../../../packages/radiance-cascades/src/technique.ts';
import { assert } from '../../client.ts';
import { withPageSettings } from './page-settings.ts';
import { pageLightStorage } from './light-storage.ts';

export const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** Two triangles for a rectangle given by a corner and its two edges, as a triangle soup. */
export function rectangle(corner: Vec3, edgeA: Vec3, edgeB: Vec3): number[] {
    const at = (a: number, b: number) => [corner[0] + edgeA[0] * a + edgeB[0] * b, corner[1] + edgeA[1] * a + edgeB[1] * b, corner[2] + edgeA[2] * a + edgeB[2] * b];
    return [...at(0, 0), ...at(1, 0), ...at(1, 1), ...at(0, 0), ...at(1, 1), ...at(0, 1)];
}

/** A mesh of the platform from a triangle soup: every corner its own vertex. */
export function soupMesh(scene: SceneApi, positions: number[], label: string) {
    const vertices = positions.length / 3;
    return scene.createMesh({ positions: Float32Array.from(positions), indices: Uint32Array.from({ length: vertices }, (_, index) => index), label });
}

/** What a frame of the solver gets from the page. */
export interface PlatformSolverFrame {
    /** The page's world positions and normals. */
    readonly screen: SplitRcScreen;
    /** The camera's position: the centre of the levels of detail. */
    readonly camera: Vec3;
    /** Where the irradiance goes (`ShadedScreen.view`). */
    readonly shaded: GPUTextureView;
}

/**
 * The camera the platform's own frame is given. Nothing of the solver reads
 * it (the page hands the solver its camera's position itself, and the
 * technique's positions pass does not run); the platform keeps it for
 * screen stages, which these pages do not run.
 */
function platformCamera(position: Vec3): FrameCamera {
    const view = [...IDENTITY];
    view[12] = -position[0];
    view[13] = -position[1];
    view[14] = -position[2];
    return { position: [position[0], position[1], position[2]], view, projection: [...IDENTITY], near: 0.01, far: 1000 };
}

export class PlatformSolver {
    private constructor(
        readonly platform: GIPlatformImpl,
        readonly technique: SplitRcTechnique,
    ) {}

    /**
     * Prepares the technique on a platform of its own, then describes the
     * scene and waits for its trees: the first frame sees the scene whole.
     *
     * @param describe Adds the page's meshes, materials, lights and sky.
     */
    static async create(device: GPUDevice, settings: SplitRcOptions, describe: (scene: SceneApi) => void, label = 'rc-split solver'): Promise<PlatformSolver> {
        const platform = new GIPlatformImpl(device, { label });
        try {
            // The environment's light storage, direction frame and bounce level under the page's own (light-storage.ts, page-settings.ts).
            const technique = platform.addTechnique(new SplitRcTechnique({ secondBounce: false, changeKeptRays: null, lightStorage: pageLightStorage(), ...withPageSettings(settings) }));
            platform.setOutput(technique);
            await platform.prepare();
            describe(platform.scene);
            const rig = new PlatformSolver(platform, technique);
            await rig.settle();
            return rig;
        } catch (error) {
            platform.dispose();
            throw error;
        }
    }

    get solver(): SplitRadianceCascades {
        const solver = this.technique.solver;
        assert(solver, 'the technique should have its solver after prepare');
        return solver;
    }

    get scene(): SceneApi {
        return this.platform.scene;
    }

    /** Which of the technique's two paths traces the rays: one fused kernel, or the trace kernel and the separate passes. */
    get tracePath(): SplitRcTracePath {
        const path = this.technique.tracePath;
        assert(path, 'the technique should have a trace path after prepare');
        return path;
    }

    /**
     * One frame: the platform's (scene changes, the top level), then the
     * solver's with the technique's tracer, into the same encoder.
     */
    encode(encoder: GPUCommandEncoder, frame: PlatformSolverFrame): void {
        this.platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: 0 }, camera: platformCamera(frame.camera) });
        const tracer = this.tracePath === 'fused' ? { fusedTrace: this.technique.fusedTrace! } : { transport: this.technique.transport! };
        this.solver.encode(encoder, { ...tracer, screen: frame.screen, camera: frame.camera, shaded: frame.shaded });
    }

    /** Frames of the platform alone until every mesh has its tree, so the next solver frame traces the scene as it is now. */
    async settle(): Promise<void> {
        const device = this.platform.device;
        for (let round = 0; round < 2; round++) {
            const encoder = device.createCommandEncoder({ label: 'rc-split platform settle' });
            this.platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: 0 }, camera: platformCamera([0, 0, 0]) });
            device.queue.submit([encoder.finish()]);
            await this.platform.rays.whenBuilt();
        }
        await device.queue.onSubmittedWorkDone();
        assert(!this.platform.rays.building, 'the platform still reports trees building');
    }

    dispose(): void {
        this.platform.dispose();
    }
}
