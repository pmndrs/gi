import { describe, expect, it } from 'vitest';
import { probeGrid } from '@pmndrs/gi-ddgi';
import { Euler, Group, Quaternion } from 'three/webgpu';
import { DDGIVolume, toDDGIRotation } from './ddgi-volume.ts';

describe('DDGIVolume (LightProbeGrid-shaped)', () => {
    it('puts a DDGI probe at the centre of each cell', () => {
        const volume = new DDGIVolume(4, 2, 6, 4, 2, 3);
        volume.position.set(1, 2, 3);
        volume.updateMatrixWorld();
        const settings = volume.ddgiVolume();
        expect(settings.center).toEqual([1, 2, 3]);
        expect(settings.spacing).toEqual([1, 1, 2]);
        expect(settings.size).toEqual([3, 1, 4]);
        const grid = probeGrid(settings);
        expect(grid.counts).toEqual([4, 2, 3]);
        // The first probe sits half a cell inside the volume's corner.
        expect(grid.origin).toEqual([1 - 2 + 0.5, 2 - 1 + 0.5, 3 - 3 + 1]);
    });

    it('keeps the probe count when the spacing is not a whole number', () => {
        const volume = new DDGIVolume(3.4, 1, 1, 3, 1, 1);
        volume.updateMatrixWorld();
        const settings = volume.ddgiVolume();
        expect((settings.spacing as readonly number[])[0]).toBeCloseTo(3.4 / 3);
        expect(settings.size[0]).toBeCloseTo(3.4 - 3.4 / 3);
        const grid = probeGrid(settings);
        expect(grid.counts).toEqual([3, 1, 1]);
        // Probes at the cell centres: -1.7 + 3.4 / 6, 0, and +1.7 - 3.4 / 6.
        expect(grid.origin[0]).toBeCloseTo(-1.7 + 3.4 / 6);
    });

    it('defaults to one probe per unit of length, like LightProbeGrid', () => {
        const volume = new DDGIVolume(3.4, 0.2, 5);
        expect(volume.resolution.toArray()).toEqual([3, 1, 5]);
    });

    it('takes a preset\'s spacing only where the counts were left to the default', () => {
        const defaulted = new DDGIVolume(8, 4, 6);
        defaulted.useDefaultSpacing(2);
        expect(defaulted.resolution.toArray()).toEqual([4, 2, 3]);
        // Counts the caller gave are kept, axis by axis.
        const partly = new DDGIVolume(8, 4, 6, 16);
        partly.useDefaultSpacing(2);
        expect(partly.resolution.toArray()).toEqual([16, 2, 3]);
        // So are counts set after the constructor.
        const changed = new DDGIVolume(8, 4, 6);
        changed.resolution.set(5, 5, 5);
        changed.useDefaultSpacing(2);
        expect(changed.resolution.toArray()).toEqual([5, 5, 5]);
        // At least one probe, and nonsense spacings change nothing.
        const small = new DDGIVolume(1, 1, 1);
        small.useDefaultSpacing(4);
        expect(small.resolution.toArray()).toEqual([1, 1, 1]);
        small.useDefaultSpacing(Number.NaN);
        expect(small.resolution.toArray()).toEqual([1, 1, 1]);
    });

    it('keeps a bounding box around its world position', () => {
        const volume = new DDGIVolume(2, 4, 6);
        volume.position.set(10, 0, 0);
        volume.updateMatrixWorld();
        const box = volume.updateBoundingBox();
        expect(box.min.toArray()).toEqual([9, -2, -3]);
        expect(box.max.toArray()).toEqual([11, 2, 3]);
    });

    it('turns with the object (DV-09): its settings carry the world rotation, and its bounding box holds the turned box', () => {
        const volume = new DDGIVolume(4, 2, 2, 4, 2, 2);
        volume.position.set(1, 0, 0);
        volume.rotation.set(0, Math.PI / 6, 0);
        volume.updateMatrixWorld();
        const settings = volume.ddgiVolume();
        const expected = toDDGIRotation(new Euler(0, Math.PI / 6, 0));
        expect(settings.rotation).toBeDefined();
        settings.rotation?.forEach((value, index) => expect(value).toBeCloseTo(expected[index], 12));
        expect(expected[1]).toBeCloseTo(Math.sin(Math.PI / 12), 12);
        // The settings round-trip through fromSettings: the same turn on the new object.
        const back = DDGIVolume.fromSettings(settings);
        back.ddgiVolume().rotation?.forEach((value, index) => expect(value).toBeCloseTo(expected[index], 12));
        // The 4 m side turned 30° about y spans 4 cos 30° + 2 sin 30° along x.
        const box = volume.updateBoundingBox();
        expect(box.max.x - box.min.x).toBeCloseTo(4 * Math.cos(Math.PI / 6) + 2 * Math.sin(Math.PI / 6), 12);
        expect(box.max.y - box.min.y).toBeCloseTo(2, 12);
        // An unturned volume's settings have no rotation at all.
        const straight = new DDGIVolume(4, 2, 2);
        straight.updateMatrixWorld();
        expect('rotation' in straight.ddgiVolume()).toBe(false);
        // A parent's turn counts too: it is the world rotation.
        const parent = new Group();
        parent.rotation.set(0, Math.PI / 6, 0);
        const child = new DDGIVolume(4, 2, 2);
        parent.add(child);
        parent.updateMatrixWorld();
        child.ddgiVolume().rotation?.forEach((value, index) => expect(value).toBeCloseTo(expected[index], 12));
    });

    it('turns a quaternion or an Euler of three into DDGI rotation settings', () => {
        const fromQuaternion = toDDGIRotation(new Quaternion(0, 2, 0, 2));
        fromQuaternion.forEach((value, index) => expect(value).toBeCloseTo([0, Math.SQRT1_2, 0, Math.SQRT1_2][index], 12));
        // An Euler keeps its own order: XYZ and ZYX of the same angles are different turns.
        const xyz = toDDGIRotation(new Euler(0.3, 0.5, 0, 'XYZ'));
        const zyx = toDDGIRotation(new Euler(0.3, 0.5, 0, 'ZYX'));
        expect(Math.abs(xyz[0] * zyx[0] + xyz[1] * zyx[1] + xyz[2] * zyx[2] + xyz[3] * zyx[3])).toBeLessThan(0.9999);
    });

    it('has priority and intensity like LightProbeGrid, above its default priority', () => {
        const volume = new DDGIVolume();
        expect(volume.intensity).toBe(1);
        expect(volume.priority).toBeGreaterThan(0);
    });

    it('resets probes only once started, and hands the request to its DDGI technique as given (DV-12)', () => {
        const volume = new DDGIVolume();
        expect(() => volume.resetProbes({ offsets: true })).toThrow(/no GI yet/);
        const requests: unknown[] = [];
        // A started volume's technique, as far as resetProbes reaches.
        Object.assign(volume, { started: { technique: { resetProbes: (what: unknown) => requests.push(what) } } });
        volume.resetProbes({ states: true });
        volume.resetProbes();
        expect(requests).toEqual([{ states: true }, {}]);
    });
});
