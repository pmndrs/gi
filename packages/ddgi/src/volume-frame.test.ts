import { describe, expect, it } from 'vitest';
import { probeGrid } from './settings.ts';
import {
    IDENTITY_ROTATION,
    inverseRotateVector,
    isIdentityRotation,
    latticeToWorld,
    rotateVector,
    sameRotation,
    volumeRotation,
    worldBoxToLattice,
    worldCellExtent,
    worldToFrame,
    worldToLattice,
    type Quaternion,
} from './volume-frame.ts';

/** A turn of `degrees` about +y, as a unit quaternion. */
function aboutY(degrees: number): Quaternion {
    const half = (degrees * Math.PI) / 360;
    return [0, Math.sin(half), 0, Math.cos(half)];
}

// Two-room's volume (17 x 7 x 9 probes at 0.5 m), as the GPU check turns it.
const TWO_ROOM = { center: [4.1, 1.4, 2.0], size: [8.4, 3.0, 4.2], spacing: 0.5 } as const;

describe('a volume turned by a quaternion (DV-09)', () => {
    it('turns vectors as a rotation matrix would, and back', () => {
        // 90° about +y takes +x to -z and +z to +x (right-handed).
        const quarter = aboutY(90);
        const x = rotateVector(quarter, [1, 0, 0]);
        expect(x[0]).toBeCloseTo(0, 12);
        expect(x[2]).toBeCloseTo(-1, 12);
        const z = rotateVector(quarter, [0, 0, 1]);
        expect(z[0]).toBeCloseTo(1, 12);
        const there = rotateVector(aboutY(30), [0.3, -1.2, 2.5]);
        const back = inverseRotateVector(aboutY(30), there);
        back.forEach((value, axis) => expect(value).toBeCloseTo([0.3, -1.2, 2.5][axis], 12));
    });

    it('leaves vectors exactly as they are with no turn', () => {
        for (const vector of [
            [0.1, -3.7, 12.25],
            [-0, 0, 1e-30],
        ] as const) {
            expect(rotateVector(IDENTITY_ROTATION, vector)).toEqual(vector.map((value) => value + 0));
            expect(inverseRotateVector(IDENTITY_ROTATION, vector)).toEqual(vector.map((value) => value + 0));
        }
    });

    it('reads the setting: the identity when absent, unit length, and refuses nonsense', () => {
        expect(volumeRotation(undefined)).toBe(IDENTITY_ROTATION);
        expect(volumeRotation([0, 0, 0, 5])).toEqual([0, 0, 0, 1]);
        expect(isIdentityRotation(volumeRotation([0, 0, 0, -1]))).toBe(true);
        const scaled = volumeRotation([0, 2, 0, 2]);
        expect(Math.hypot(...scaled)).toBeCloseTo(1, 15);
        expect(() => volumeRotation([0, 0, 0])).toThrow(/quaternion/);
        expect(() => volumeRotation([0, Number.NaN, 0, 1])).toThrow(/finite/);
        expect(() => volumeRotation([0, 0, 0, 0])).toThrow(/no length/);
    });

    it('counts q and -q as the same turn', () => {
        const turn = aboutY(30);
        expect(sameRotation(turn, [-turn[0], -turn[1], -turn[2], -turn[3]])).toBe(true);
        expect(sameRotation(turn, aboutY(30.1))).toBe(false);
        expect(sameRotation(IDENTITY_ROTATION, aboutY(0))).toBe(true);
    });

    it('turns the box about its centre, so the probes keep their places in it', () => {
        const straight = probeGrid(TWO_ROOM);
        const turned = probeGrid({ ...TWO_ROOM, rotation: aboutY(30) });
        expect(turned.counts).toEqual(straight.counts);
        // The middle probe of a box with odd counts sits on the centre either way.
        const middle = latticeToWorld(turned, [8, 3, 4]);
        middle.forEach((value, axis) => expect(value).toBeCloseTo(TWO_ROOM.center[axis], 12));
        // Every probe is the unturned one turned about the centre.
        for (const lattice of [
            [0, 0, 0],
            [16, 6, 8],
            [3.25, 1, 7.5],
        ] as const) {
            const expected = rotateVector(aboutY(30), latticeToWorld(straight, lattice).map((value, axis) => value - TWO_ROOM.center[axis]) as [number, number, number]);
            latticeToWorld(turned, lattice).forEach((value, axis) => expect(value).toBeCloseTo(TWO_ROOM.center[axis] + expected[axis], 12));
            worldToLattice(turned, latticeToWorld(turned, lattice)).forEach((value, axis) => expect(value).toBeCloseTo(lattice[axis], 12));
        }
    });

    it('places an unturned grid exactly as before rotations', () => {
        const grid = probeGrid(TWO_ROOM);
        expect(grid.rotation).toBe(IDENTITY_ROTATION);
        expect(grid.origin).toEqual(TWO_ROOM.center.map((centre, axis) => centre - ((grid.counts[axis] - 1) * 0.5) / 2));
        const point = [3.3, 0.7, 1.9] as const;
        expect(worldToFrame(grid, point)).toEqual([...point]);
        expect(worldToLattice(grid, point)).toEqual(point.map((value, axis) => (value - grid.origin[axis]) / 0.5));
        expect(worldCellExtent(grid)).toEqual([0.5, 0.5, 0.5]);
    });

    it('refuses a turned camera-following volume, and takes an unturned one', () => {
        expect(() => probeGrid({ ...TWO_ROOM, follow: 'camera', rotation: aboutY(30) })).toThrow(/camera-following volume .* can't be rotated/);
        expect(probeGrid({ ...TWO_ROOM, follow: 'camera', rotation: [0, 0, 0, 1] }).rotation).toBe(IDENTITY_ROTATION);
    });

    it('measures a turned cell and a world box along the world axes and in lattice units', () => {
        const grid = probeGrid({ ...TWO_ROOM, rotation: aboutY(30) });
        const extent = worldCellExtent(grid);
        // A 0.5 m cell turned 30° about y spans 0.5 (cos 30° + sin 30°) along x and z, and 0.5 along y.
        expect(extent[0]).toBeCloseTo(0.5 * (Math.cos(Math.PI / 6) + 0.5), 12);
        expect(extent[1]).toBeCloseTo(0.5, 12);
        expect(extent[2]).toBeCloseTo(extent[0], 12);
        // The lattice box of a world box holds every corner of it.
        const box = worldBoxToLattice(grid, [2, 0.5, 1], [3, 1.5, 2.5]);
        for (let corner = 0; corner < 8; corner++) {
            const lattice = worldToLattice(grid, [corner & 1 ? 3 : 2, corner & 2 ? 1.5 : 0.5, corner & 4 ? 2.5 : 1]);
            lattice.forEach((value, axis) => {
                expect(value).toBeGreaterThanOrEqual(box.min[axis] - 1e-12);
                expect(value).toBeLessThanOrEqual(box.max[axis] + 1e-12);
            });
        }
    });
});
