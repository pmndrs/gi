import { describe, expect, it } from 'vitest';
import { eyeRelativeClipInverse } from './camera.ts';

/** A look-at view (column-major) from `eye` towards `target`, y up. */
function lookAt(eye: [number, number, number], target: [number, number, number]): number[] {
    const forward = normalize([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return [right[0], up[0], -forward[0], 0, right[1], up[1], -forward[1], 0, right[2], up[2], -forward[2], 0, -dot(right, eye), -dot(up, eye), dot(forward, eye), 1];
}

function cross(a: number[], b: number[]): number[] {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize(a: number[]): number[] {
    const length = Math.hypot(a[0], a[1], a[2]);
    return [a[0] / length, a[1] / length, a[2] / length];
}

/** WebGPU's 0..1-depth perspective, column-major. */
function perspective(fovY: number, aspect: number, near: number, far: number): number[] {
    const f = 1 / Math.tan(fovY / 2);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, (near * far) / (near - far), 0];
}

function transform(matrix: number[], point: number[]): number[] {
    return [0, 1, 2, 3].map((row) => matrix[row] * point[0] + matrix[4 + row] * point[1] + matrix[8 + row] * point[2] + matrix[12 + row] * point[3]);
}

describe('Split RC world positions from depth', () => {
    it('gives back the point the camera drew, jitter included, far from the origin', () => {
        const eye: [number, number, number] = [1000.25, 3.5, -2000.75];
        const view = lookAt(eye, [1004, 2, -2010]);
        const projection = perspective(1, 16 / 9, 0.1, 500);
        const jitter: [number, number] = [0.0013, -0.0021];
        const inverse = eyeRelativeClipInverse({ position: eye, view, projection, jitter });
        for (const point of [
            [1002, 2.25, -2006],
            [1003.5, 0.5, -2030],
            [990, 7, -2100],
        ]) {
            // Projected as the host draws it: jittered projection × view.
            const viewPoint = transform(view, [...point, 1]);
            const clip = transform(projection, viewPoint);
            const ndc = [clip[0] / clip[3] + jitter[0], clip[1] / clip[3] + jitter[1], clip[2] / clip[3], 1];
            const eyeRelative = transform(inverse, ndc);
            const rebuilt = [0, 1, 2].map((axis) => eye[axis] + eyeRelative[axis] / eyeRelative[3]);
            rebuilt.forEach((value, axis) => expect(value).toBeCloseTo(point[axis], 6));
        }
    });

    it('refuses a camera that has no inverse', () => {
        expect(() => eyeRelativeClipInverse({ position: [0, 0, 0], view: new Array(16).fill(0), projection: perspective(1, 1, 0.1, 10) })).toThrow();
    });
});
