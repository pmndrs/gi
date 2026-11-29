/**
 * The matrix the world-position pass rebuilds a pixel's point with
 * (`positions.ts`): the inverse of the jittered projection × view ×
 * translate(eye), in f64.
 *
 * `inverse(P × V)` alone gives a world point too, but in f32 the matrix's
 * translation cancels against a far point's coordinates when the camera is
 * far from the origin. With the eye taken out before the inverse and added
 * after the divide, the large numbers stay apart.
 *
 * The same math as the radiance cache's `camera.ts` and the platform's SSGI:
 * a technique may not import another technique's files, and the contract has
 * no camera helpers yet, so each keeps its own copy.
 */

import type { FrameCamera } from '@pmndrs/gi-core/platform/contract/frame';
import type { Mat4 } from '@pmndrs/gi-core/platform/contract/math';

/** Column-major 4 × 4 product `a × b`. */
function multiply(a: Mat4, b: Mat4): number[] {
    const out = new Array<number>(16).fill(0);
    for (let column = 0; column < 4; column++) {
        for (let row = 0; row < 4; row++) {
            let sum = 0;
            for (let k = 0; k < 4; k++) sum += a[k * 4 + row] * b[column * 4 + k];
            out[column * 4 + row] = sum;
        }
    }
    return out;
}

/** The inverse of a column-major 4 × 4 matrix by Gauss-Jordan elimination with partial pivoting, or null when it has none. */
function invert(matrix: Mat4): number[] | null {
    // Rows of [M | I], read from the column-major input.
    const rows = [0, 1, 2, 3].map((row) => [0, 1, 2, 3].map((column) => matrix[column * 4 + row]).concat([0, 1, 2, 3].map((column) => (column === row ? 1 : 0))));
    for (let column = 0; column < 4; column++) {
        // The largest entry left in this column as the pivot keeps rounding small.
        let pivot = column;
        for (let row = column + 1; row < 4; row++) {
            if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) pivot = row;
        }
        const pivotValue = rows[pivot][column];
        if (!Number.isFinite(pivotValue) || pivotValue === 0) return null;
        [rows[column], rows[pivot]] = [rows[pivot], rows[column]];
        const pivotRow = rows[column].map((value) => value / pivotValue);
        rows[column] = pivotRow;
        for (let row = 0; row < 4; row++) {
            if (row === column) continue;
            const factor = rows[row][column];
            rows[row] = rows[row].map((value, index) => value - factor * pivotRow[index]);
        }
    }
    // The right half is the inverse, back to column-major.
    const inverse = new Array<number>(16);
    for (let row = 0; row < 4; row++) {
        for (let column = 0; column < 4; column++) inverse[column * 4 + row] = rows[row][4 + column];
    }
    return inverse;
}

/**
 * The projection the host drew its depth with: `translate(jitter, 0) ×
 * projection` (`FrameCamera.jitter`, an NDC offset). In clip space that adds
 * `jitter × w` to x and y, so each column gains `jitter ×` its w row.
 */
function jitteredProjection(camera: Pick<FrameCamera, 'projection' | 'jitter'>): number[] {
    const projection = Array.from(camera.projection);
    const [jitterX, jitterY] = camera.jitter ?? [0, 0];
    for (let column = 0; column < 4; column++) {
        const w = projection[column * 4 + 3];
        projection[column * 4 + 0] += jitterX * w;
        projection[column * 4 + 1] += jitterY * w;
    }
    return projection;
}

/**
 * `inverse(jittered projection × view × translate(eye))`, column-major, for
 * `world = eye + (M × clip).xyz / (M × clip).w`.
 *
 * @throws Error for a camera whose projection × view can't be inverted (a zero-size view, say).
 */
export function eyeRelativeClipInverse(camera: Pick<FrameCamera, 'position' | 'view' | 'projection' | 'jitter'>): number[] {
    const [x, y, z] = camera.position;
    const translateToEye = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
    const inverse = invert(multiply(multiply(jitteredProjection(camera), camera.view), translateToEye));
    if (!inverse) throw new Error('Split RC needs a camera whose projection × view can be inverted');
    return inverse;
}
