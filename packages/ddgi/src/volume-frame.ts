/**
 * A volume's own frame (DV-09 in docs/divergence.md, issue #18): a fixed
 * volume may be turned, so a host with a turned building can line its
 * probes up with the walls, as RTXGI's `eulerAngles` allow.
 *
 * - **A unit quaternion, not Euler angles.** It carries no axis order to get
 *   wrong, and each engine's convention stays in its adapter (the three
 *   adapter turns an object's rotation into one). (x, y, z, w), w the real
 *   part; the identity is (0, 0, 0, 1).
 * - **The frame.** The probes sit on an axis-aligned grid in the volume's
 *   frame, and the quaternion turns that frame into world space about the
 *   volume's first probe (`ProbeGrid.origin`, its world position). So probe
 *   (x, y, z) at relocation offset o is at
 *   `origin + R((x, y, z) + o) * spacing`, and a world point p is at
 *   lattice `R⁻¹(p − origin) / spacing`. The settings turn the box about its
 *   centre, which `probeGrid` (settings.ts) turns into that origin.
 * - **Everything a probe stores is in the frame:** its relocation offset (in
 *   spacings along the frame's axes), and its octahedral tiles (a tile texel's
 *   direction is a frame direction). Rays are made in the frame and turned
 *   into world space to be traced, so classification, relocation and the
 *   blend need no change, and a turned room reads exactly as the same room
 *   unturned would. Whatever reads a tile with a world direction turns it
 *   into the frame first (sampling, the probe view, the mark's visibility
 *   tests, the SH export).
 * - **Fixed volumes only** (DECISIONS 2026-12-06): a camera-following
 *   volume's window moves along the world's axes, so `probeGrid` refuses a
 *   turned one.
 *
 * The WGSL twins are in wgsl/sample.ts (`ddgiRotate`, `ddgiPointToVolume`).
 */

import type { Vec3 } from '@pmndrs/gi-core/platform/contract/math';

/** A unit quaternion (x, y, z, w), w the real part: a volume's turn from its own frame into world space. */
export type Quaternion = readonly [number, number, number, number];

/** No turn: an axis-aligned volume. */
export const IDENTITY_ROTATION: Quaternion = [0, 0, 0, 1];

/**
 * Two rotations count as the same when their quaternions' dot product is
 * this close to ±1 (q and −q are the same turn). 1e-9 is about 0.005°:
 * well under anything a host means, well above JSON and f32 noise.
 */
const SAME_ROTATION_TOLERANCE = 1e-9;

/**
 * A volume's `rotation` setting as a unit quaternion: the identity when it
 * is not given, else the four numbers scaled to length 1. Throws for
 * anything that isn't four finite numbers of a usable length.
 */
export function volumeRotation(value: readonly number[] | undefined): Quaternion {
    if (value === undefined) return IDENTITY_ROTATION;
    if (value.length !== 4 || !value.every(Number.isFinite)) {
        throw new Error(`@pmndrs/gi: a volume's rotation must be a quaternion [x, y, z, w] of four finite numbers, got ${JSON.stringify(value)}`);
    }
    const length = Math.hypot(value[0], value[1], value[2], value[3]);
    if (!(length > 1e-6)) throw new Error(`@pmndrs/gi: a volume's rotation must be a unit quaternion [x, y, z, w]; [${value.join(', ')}] has no length`);
    // The identity stays exactly (0, 0, 0, 1), so an unturned volume's numbers are bit for bit what they were before rotations.
    if (value[0] === 0 && value[1] === 0 && value[2] === 0) return IDENTITY_ROTATION;
    return [value[0] / length, value[1] / length, value[2] / length, value[3] / length];
}

/** Whether a rotation is no turn at all: its vector part is exactly zero (as `volumeRotation` leaves the identity). */
export function isIdentityRotation(rotation: Quaternion): boolean {
    return rotation[0] === 0 && rotation[1] === 0 && rotation[2] === 0;
}

/** Whether two rotations are the same turn (q and −q are), within {@link SAME_ROTATION_TOLERANCE}. */
export function sameRotation(a: Quaternion, b: Quaternion): boolean {
    // Divided by the lengths, so a quaternion a little off unit length (f32 or JSON rounding) still compares by its turn alone.
    const dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]) / (Math.hypot(...a) * Math.hypot(...b));
    return Math.abs(dot) >= 1 - SAME_ROTATION_TOLERANCE;
}

/**
 * `vector` turned by `rotation`: v + 2w(q × v) + 2q × (q × v), the usual
 * form for a unit quaternion. With the identity both cross products are 0,
 * so the vector comes back exactly.
 */
export function rotateVector(rotation: Quaternion, vector: readonly [number, number, number]): [number, number, number] {
    const [qx, qy, qz, qw] = rotation;
    const [vx, vy, vz] = vector;
    // t = 2 (q × v)
    const tx = 2 * (qy * vz - qz * vy);
    const ty = 2 * (qz * vx - qx * vz);
    const tz = 2 * (qx * vy - qy * vx);
    // v + w t + q × t
    return [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)];
}

/** `vector` turned back by `rotation` (by its conjugate): world into the volume's frame. */
export function inverseRotateVector(rotation: Quaternion, vector: readonly [number, number, number]): [number, number, number] {
    return rotateVector([-rotation[0], -rotation[1], -rotation[2], rotation[3]], vector);
}

/** What the frame helpers need of a grid (settings.ts `ProbeGrid`). */
export interface GridFrame {
    readonly origin: Vec3;
    readonly spacing: Vec3;
    readonly rotation: Quaternion;
}

/**
 * A world point in the grid's frame: turned back about `origin`, so the grid
 * is axis-aligned around it there (the CPU twin of `ddgiPointToVolume`). An
 * axis-aligned grid's frame is world space, and its points come back as they
 * are.
 */
export function worldToFrame(grid: GridFrame, point: Vec3): [number, number, number] {
    if (isIdentityRotation(grid.rotation)) return [point[0], point[1], point[2]];
    const turned = inverseRotateVector(grid.rotation, [point[0] - grid.origin[0], point[1] - grid.origin[1], point[2] - grid.origin[2]]);
    return [grid.origin[0] + turned[0], grid.origin[1] + turned[1], grid.origin[2] + turned[2]];
}

/** A world point in the grid's lattice units: probe (x, y, z) without offsets is at (x, y, z). */
export function worldToLattice(grid: GridFrame, point: Vec3): [number, number, number] {
    const inFrame = inverseRotateVector(grid.rotation, [point[0] - grid.origin[0], point[1] - grid.origin[1], point[2] - grid.origin[2]]);
    return [inFrame[0] / grid.spacing[0], inFrame[1] / grid.spacing[1], inFrame[2] / grid.spacing[2]];
}

/** The world position of a point in lattice units (a probe's grid point plus its offset, both in spacings). */
export function latticeToWorld(grid: GridFrame, lattice: Vec3): [number, number, number] {
    const turned = rotateVector(grid.rotation, [lattice[0] * grid.spacing[0], lattice[1] * grid.spacing[1], lattice[2] * grid.spacing[2]]);
    return [grid.origin[0] + turned[0], grid.origin[1] + turned[1], grid.origin[2] + turned[2]];
}

/**
 * How far one cell reaches along each world axis: the world box of a cell
 * turned by the grid's rotation (|R| × spacing). The spacing itself for an
 * axis-aligned grid. For margins kept in spacings around a world box (the
 * mark's near and far sets), so a turned grid's margin still holds the cells
 * it meant to.
 */
export function worldCellExtent(grid: Pick<GridFrame, 'spacing' | 'rotation'>): [number, number, number] {
    const extent: [number, number, number] = [0, 0, 0];
    for (let axis = 0; axis < 3; axis++) {
        const edge: [number, number, number] = [0, 0, 0];
        edge[axis] = grid.spacing[axis];
        const turned = rotateVector(grid.rotation, edge);
        for (let world = 0; world < 3; world++) extent[world] += Math.abs(turned[world]);
    }
    return extent;
}

/** A world box in the grid's lattice units: the box around its eight corners there (the box itself for an axis-aligned grid). */
export function worldBoxToLattice(grid: GridFrame, min: Vec3, max: Vec3): { min: [number, number, number]; max: [number, number, number] } {
    const low: [number, number, number] = [Infinity, Infinity, Infinity];
    const high: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (let corner = 0; corner < 8; corner++) {
        const point: Vec3 = [corner & 1 ? max[0] : min[0], corner & 2 ? max[1] : min[1], corner & 4 ? max[2] : min[2]];
        const lattice = worldToLattice(grid, point);
        for (let axis = 0; axis < 3; axis++) {
            low[axis] = Math.min(low[axis], lattice[axis]);
            high[axis] = Math.max(high[axis], lattice[axis]);
        }
    }
    return { min: low, max: high };
}
