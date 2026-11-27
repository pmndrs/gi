/**
 * Which direction bins a ray could be added to, for the pages that compare
 * a deposit with the CPU's.
 */

import { encodeDirection, type Vec3 } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/directions.ts';

/** How close, in bins, a direction may be to a bin's edge before the bins on both sides count as possible. */
export const BIN_MARGIN = 1e-3;

/**
 * The bins of a cascade a direction could land in: its bin by the CPU, first,
 * and the neighbours whose edge it is within `BIN_MARGIN` of.
 */
export function candidateBins(direction: Vec3, theta: number): number[] {
    const [u, v] = encodeDirection(direction);
    const columnCount = 2 * theta;
    const column = Math.min(Math.floor(u * columnCount), columnCount - 1);
    const row = Math.min(Math.floor(v * theta), theta - 1);
    const columns = [column];
    if (direction[0] === 0 && direction[1] === 0) {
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
