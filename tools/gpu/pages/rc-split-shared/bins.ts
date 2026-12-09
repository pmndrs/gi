/**
 * Which direction bins a ray could be added to, for the pages that compare
 * a deposit with the CPU's.
 */

import { decodeDirection, encodeDirection, toLayout, type DirectionFrame, type Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';

/** How close, in bins, a direction may be to a bin's edge before the bins on both sides count as possible. */
export const BIN_MARGIN = 1e-3;

/**
 * The bins of a cascade a direction could land in: its bin by the CPU, first,
 * and the neighbours whose edge it is within `BIN_MARGIN` of, with the
 * directions laid out in `frame`.
 */
export function candidateBins(direction: Vec3, theta: number, frame: DirectionFrame): number[] {
    const [u, v] = encodeDirection(direction, frame);
    const inLayout = toLayout(direction, frame);
    const columnCount = 2 * theta;
    const column = Math.min(Math.floor(u * columnCount), columnCount - 1);
    const row = Math.min(Math.floor(v * theta), theta - 1);
    const columns = [column];
    if (inLayout[0] === 0 && inLayout[1] === 0) {
        // Straight along the pole: the angle around it is anyone's guess.
        for (let other = 0; other < columnCount; other++) if (other !== column) columns.push(other);
    } else {
        const along = u * columnCount - column;
        if (along < BIN_MARGIN) columns.push((column + columnCount - 1) % columnCount);
        if (along > 1 - BIN_MARGIN) columns.push((column + 1) % columnCount);
    }
    const rows = [row];
    const up = v * theta - row;
    if (up < BIN_MARGIN && row > 0) rows.push(row - 1);
    if (up > 1 - BIN_MARGIN && row < theta - 1) rows.push(row + 1);
    return rows.flatMap((r) => columns.map((c) => r * columnCount + c));
}

/** Points along each side of a bin's patch when it is checked against a surface. */
const PATCH_POINTS = 9;

/**
 * Whether a surface's plane cuts a bin's patch of the sphere: some of its
 * directions in front of the surface and some behind. Rays reach only the
 * front, so such a bin gets rays from part of its patch alone, and fewer.
 * In the world frame no bin is cut by a surface facing an axis; in the
 * diagonal frame some are (`DirectionFrame` in `directions.ts`).
 */
export function cutBySurface(bin: number, theta: number, frame: DirectionFrame, normal: Vec3): boolean {
    const columns = 2 * theta;
    const column = bin % columns;
    const row = Math.floor(bin / columns);
    let front = false;
    let behind = false;
    // The patch's edges and inside, corners included.
    for (let i = 0; i < PATCH_POINTS; i++) {
        for (let j = 0; j < PATCH_POINTS; j++) {
            const direction = decodeDirection([(column + i / (PATCH_POINTS - 1)) / columns, (row + j / (PATCH_POINTS - 1)) / theta], frame);
            const facing = direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2];
            if (facing > 1e-9) front = true;
            if (facing < -1e-9) behind = true;
        }
    }
    return front && behind;
}
