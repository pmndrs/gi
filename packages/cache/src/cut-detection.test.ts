import { describe, expect, it } from 'vitest';
import { invertMat4, multiplyMat4 } from './camera.ts';
import { MOTION_DEPTH_FORMATS } from '@pmndrs/motion-vectors/webgpu';
import { depthMotionCameraMatrices } from './depth-motion.ts';

/** A perspective projection, column-major, depth 0 at the near plane and 1 at the far one (WebGPU's). */
function perspective(near: number, far: number): number[] {
    const range = 1 / (near - far);
    return [1.5, 0, 0, 0, 0, 2, 0, 0, 0, 0, far * range, -1, 0, 0, near * far * range, 0];
}

/** A view matrix that only moves the world: the camera sits at `eye`, looking down −z. */
function viewAt(eye: readonly [number, number, number]): number[] {
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -eye[0], -eye[1], -eye[2], 1];
}

function transform(matrix: ArrayLike<number>, point: readonly [number, number, number, number]): number[] {
    const out = [0, 0, 0, 0];
    for (let row = 0; row < 4; row++) for (let column = 0; column < 4; column++) out[row] += matrix[column * 4 + row] * point[column];
    return out;
}

describe('the depth the detection reads', () => {
    it("is every depth FrameScreen allows: the depth formats and the one-channel float colour ones (the package's list, since 0.1.1)", () => {
        // cut-detection.ts hands FrameScreen.depth to MotionFromDepth as it is, with no copy and no
        // skip; a pin of the package that dropped a format from this list would throw at encode.
        const formats: readonly string[] = MOTION_DEPTH_FORMATS;
        for (const format of ['depth16unorm', 'depth24plus', 'depth24plus-stencil8', 'depth32float', 'depth32float-stencil8', 'r32float', 'r16float']) expect(formats, format).toContain(format);
    });
});

describe('depthMotionCameraMatrices', () => {
    const projection = perspective(0.1, 100);
    const view = viewAt([1, 2, 3]);

    it('gives the unjittered view-projection and the view as they are', () => {
        const matrices = depthMotionCameraMatrices({ view, projection, jitter: [0.01, -0.02] }, false);
        expect(Array.from(matrices.viewProjection)).toEqual(multiplyMat4(projection, view));
        expect(matrices.view).toBe(view);
    });

    it('inverts the jittered view-projection, so a point rebuilt from the depth lands where it was drawn', () => {
        const jitter: [number, number] = [0.01, -0.02];
        const matrices = depthMotionCameraMatrices({ view, projection, jitter }, false);
        const world: [number, number, number, number] = [0.5, 2.5, -4, 1];
        // Where the host drew the point: the unjittered clip position, moved by the jitter in NDC.
        const clip = transform(multiplyMat4(projection, view), world);
        const drawn: [number, number, number, number] = [clip[0] / clip[3] + jitter[0], clip[1] / clip[3] + jitter[1], clip[2] / clip[3], 1];
        const back = transform(matrices.inverseViewProjectionJittered, drawn);
        for (let axis = 0; axis < 3; axis++) expect(back[axis] / back[3]).toBeCloseTo(world[axis], 9);
    });

    it('is the plain inverse without jitter', () => {
        const matrices = depthMotionCameraMatrices({ view, projection }, false);
        const plain = invertMat4(multiplyMat4(projection, view));
        expect(plain).not.toBeNull();
        (plain as number[]).forEach((value, index) => expect(matrices.inverseViewProjectionJittered[index]).toBeCloseTo(value, 12));
    });

    it('names the far plane as the background depth: 1, or 0 with reversed depth', () => {
        expect(depthMotionCameraMatrices({ view, projection }, false).backgroundDepth).toBe(1);
        expect(depthMotionCameraMatrices({ view, projection }, true).backgroundDepth).toBe(0);
    });

    it('refuses a camera that cannot be inverted', () => {
        const flat = new Array<number>(16).fill(0);
        expect(() => depthMotionCameraMatrices({ view, projection: flat }, false)).toThrow(/can be inverted/);
    });
});
