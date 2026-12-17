/**
 * Which pixels trace a ray in a frame, on the CPU. `wgsl/rays.ts` does the
 * same on the GPU, and the GPU page `rc-split-rays` checks the two against
 * each other.
 *
 * The paper spawns a constant number of rays a pixel (section 5.1): one, at a
 * stride of 1. A larger stride is a budget, as in the Three.js port: the
 * screen is cut into blocks of stride × stride pixels, and one pixel of each
 * block traces a ray each frame. Each block is a "ray lane": an index into
 * the frame's ray buffers.
 */

import { pcg3d, r2Point, unitFraction } from './sequence.ts';

export interface RayGrid {
    /** Pixels along each side of a block. 1 is the paper's one ray a pixel. */
    stride: number;
    /** Blocks across and down the screen. A block at the right or bottom edge may hang over it. */
    columns: number;
    rows: number;
    /** Blocks in all: the most rays a frame. */
    lanes: number;
}

export function rayGrid(width: number, height: number, stride: number, maxRayLanes = 0, previousStride?: number): RayGrid {
    for (const [name, value] of Object.entries({ width, height, stride })) {
        if (!Number.isInteger(value) || value < 1) throw new RangeError(`Split RC ray grid ${name} must be a positive integer`);
    }
    if (!Number.isSafeInteger(maxRayLanes) || maxRayLanes < 0) throw new RangeError('Split RC maxRayLanes must be a nonnegative integer');
    if (maxRayLanes) {
        const lanes = (s: number) => Math.ceil(width / s) * Math.ceil(height / s);
        stride = Math.max(stride, Math.ceil(Math.sqrt((width * height) / maxRayLanes)));
        // A very wide or tall screen may have a single row or column.
        stride = Math.max(stride, Math.ceil(Math.max(width, height) / maxRayLanes));
        while (lanes(stride) > maxRayLanes) stride++;
        // Coarsen immediately. Only undo one step when there is headroom
        // to avoid oscillation during small dynamic resolution changes.
        if (previousStride === stride + 1 && lanes(stride) > 0.95 * maxRayLanes) stride++;
    }
    const columns = Math.ceil(width / stride);
    const rows = Math.ceil(height / stride);
    return { stride, columns, rows, lanes: columns * rows };
}

/** Words hashed with a lane's index into its block's own starting place. Any two constants do. */
export const BLOCK_PLACE_SALT: readonly [number, number] = [0x9e3779b9, 0x7f4a7c15];

/**
 * The pixel a lane's block traces from in a frame. It may lie off the screen
 * for a block that hangs over the edge; then the lane has no ray that frame.
 *
 * Each block starts at its own random place, and all move along the R2
 * sequence from frame to frame, so the pixels of a block take turns and
 * neighbouring blocks don't pick the same corner. The arithmetic is rounded
 * to 32-bit floats step by step (`Math.fround`), as the GPU computes it, so
 * both pick the same pixel.
 */
export function tracedPixel(grid: RayGrid, lane: number, frame: number): [number, number] {
    const block = [lane % grid.columns, Math.floor(lane / grid.columns)];
    const start = pcg3d(lane, BLOCK_PLACE_SALT[0], BLOCK_PLACE_SALT[1]);
    const shift = r2Point(frame);
    const within = (axis: number) => {
        const sum = Math.fround(unitFraction(start[axis]) + shift[axis]);
        const place = sum - Math.floor(sum);
        return Math.min(Math.floor(Math.fround(place * grid.stride)), grid.stride - 1);
    };
    return [block[0] * grid.stride + within(0), block[1] * grid.stride + within(1)];
}
