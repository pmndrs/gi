import { describe, expect, it } from 'vitest';
import { hitRay, secondaryLight, secondaryProbeAt } from './bounce-rule.ts';
import {
    cascadeOfDistance, cellOf, decodeKey, depositFor, EMPTY_KEY, hashKey, intervalEnds, keyOf, levelOf, levelsOf,
    parentCell, probePosition, rayLevel, secondaryLevel, surfaceCell,
} from './cells.ts';
import {
    binDirection, binOf, childBins, decodeDirection, DIAGONAL_FRAME_AXES, DIRECTION_FRAMES, encodeDirection, faceForward, fromLayout, parentBin, projectLine, toLayout,
    type Vec3,
} from './directions.ts';
import { linearDispatch, LINEAR_WORKGROUP_SIZE } from './dispatch.ts';
import {
    ageBin, ageRaysSeen, cascadeInterval, coneHalfAngle, DEFAULT_SPLIT_RC_HISTORY, probeOriginSpread, resolveSplitRcHistory, shortenBin, spanCrossesBox,
    spanCrossesChanges,
    type BinSums, type DirectionSpan,
} from './history.ts';
import { fitChangeBoxes } from './probes.ts';
import { splitRcHistoryWgsl } from './wgsl/deposits.ts';
import { cascadeCapacity, IRRADIANCE_SIZE, IRRADIANCE_TEXELS, splitRcLayout } from './layout.ts';
import {
    averageMerged, binInterval, farLight, mergeCascades, mergeDirection, MIN_FAR_WEIGHT, surroundingCells, type MergeProbe,
} from './merge-rule.ts';
import { rayGrid, tracedPixel } from './ray-grid.ts';
import { frameJitter, r2Point, rayPoint, unitFraction } from './sequence.ts';
import {
    DEFAULT_SPLIT_RC_SETTINGS, directionCount, intervalEnd, intervalScale, polarResolution, probeSpacing, resolveSplitRcSettings,
} from './settings.ts';
import { splitRcMathWgsl, splitRcSettingsWgsl, wgslFloat, wgslFloat32, wgslUintArray } from './wgsl/math.ts';
import {
    irradianceMap, irradianceWeight, octahedralDecode, octahedralEncode, octahedralTexel, shade, texelDirection, texelsAround, type IrradianceTexel, type ShadingProbe,
} from './shading-rule.ts';
import {
    CHANGE_BOX_BYTES, CHANGE_BOX_OFFSET, SPLIT_RC_MAX_CHANGE_BOXES,
} from './wgsl/probes.ts';
import { COUNTER, COUNTER_KINDS, countersPerFrame, FRAME_BYTES, FRAME_OFFSET, PROBE_BYTES, PROBE_WORD, PROBE_WORDS, probeStorageLayout, splitRcLayoutWgsl, splitRcProbeStorageWgsl } from './wgsl/probes.ts';
import { LANE_BYTES, LANE_WORD, RESULT_BYTES, RESULT_FLOAT, SPLIT_RC_RESULT_WGSL } from './transport.ts';
import { RAY_BYTES, RAY_FLOAT, splitRcRayPassesWgsl } from './wgsl/rays.ts';
import { splitRcMergePassWgsl } from './wgsl/merge.ts';
import { splitRcHitSampleRaysWgsl } from './wgsl/hit-samples.ts';
import { irradianceWeightTable, MAX_IRRADIANCE_WEIGHT_TABLE, splitRcShadingPassesWgsl } from './wgsl/shading.ts';

const settings = resolveSplitRcSettings();
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Evenly spread unit directions (a Fibonacci lattice), so the tests need no random numbers. */
function sphereLattice(count: number): Vec3[] {
    const golden = Math.PI * (3 - Math.sqrt(5));
    return Array.from({ length: count }, (_, i) => {
        const z = 1 - (2 * (i + 0.5)) / count;
        const r = Math.sqrt(1 - z * z);
        return [r * Math.cos(i * golden), r * Math.sin(i * golden), z] as const;
    });
}

/** A small repeatable random generator (mulberry32) for the comparison with random directions. */
function seededRandom(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

describe('Split RC settings', () => {
    it('defaults to the paper’s configuration (section 7)', () => {
        expect(settings.cascades).toBe(4);
        expect(settings.lengthScale).toBe(4);
        expect([0, 1, 2, 3].map(cascade => directionCount(settings, cascade))).toEqual([32, 128, 512, 2048]);
        expect(intervalScale(settings)).toBeCloseTo(1.596, 3);
    });

    it('keeps ray ends one probe spacing apart at every cascade (Eq. 5)', () => {
        for (const level of [0, 3]) {
            for (let cascade = 0; cascade < settings.cascades - 1; cascade++) {
                const gapBetweenRayEnds = intervalEnd(settings, level, cascade) * Math.sqrt((4 * Math.PI) / directionCount(settings, cascade));
                expect(gapBetweenRayEnds).toBeCloseTo(probeSpacing(settings, level, cascade), 10);
            }
        }
    });

    it('doubles spacing and ray length with each level of detail, and gives the last cascade no far end', () => {
        expect(probeSpacing(settings, 2, 1)).toBe(settings.spacing * 8);
        expect(intervalEnd(settings, 1, 0)).toBeCloseTo(2 * intervalEnd(settings, 0, 0), 12);
        expect(intervalEnd(settings, 0, settings.cascades - 1)).toBe(Infinity);
    });

    it('rejects settings the keys or storage cannot hold', () => {
        expect(() => resolveSplitRcSettings({ cascades: 0 })).toThrow(RangeError);
        expect(() => resolveSplitRcSettings({ levels: 17 })).toThrow(RangeError);
        expect(() => resolveSplitRcSettings({ lengthScale: 1 })).toThrow(RangeError);
        expect(() => resolveSplitRcSettings({ blendingRadius: 0.5 })).toThrow(RangeError);
        // 2 × 20 / 0.0625 = 640 cells across a level: more than 9-bit cell coordinates can tell apart.
        expect(() => resolveSplitRcSettings({ levelDistance: 20 })).toThrow(/510/);
        expect(resolveSplitRcSettings({ spacing: 0.1, levelDistance: 1.5, levels: 10 }).levels).toBe(10);
    });
});

describe('Split RC directions (Algorithm 2)', () => {
    // Every rule here holds in both frames: the diagonal one is the same layout, turned.
    it('decodes what it encodes, in either frame', () => {
        for (const frame of DIRECTION_FRAMES) {
            for (const direction of sphereLattice(500)) {
                const back = decodeDirection(encodeDirection(direction, frame), frame);
                expect(dot(back, direction), frame).toBeCloseTo(1, 10);
            }
        }
    });

    it('encodes in the world frame exactly as the paper writes it', () => {
        for (const [x, y, z] of sphereLattice(200)) {
            const [u, v] = encodeDirection([x, y, z], 'world');
            const turns = Math.atan2(y, x) / (2 * Math.PI);
            expect(u).toBe(turns - Math.floor(turns));
            expect(v).toBe((z + 1) / 2);
        }
    });

    it('turns the diagonal frame’s pole onto world (1, 1, 1), with right-handed unit axes', () => {
        const [x, y, z] = DIAGONAL_FRAME_AXES;
        for (const axis of [x, y, z]) expect(dot(axis, axis)).toBeCloseTo(1, 12);
        expect(dot(x, y)).toBeCloseTo(0, 12);
        expect(dot(y, z)).toBeCloseTo(0, 12);
        expect(dot(x, z)).toBeCloseTo(0, 12);
        // x × y = z: a turn, not a mirror.
        const cross: Vec3 = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        expect(dot(cross, z)).toBeCloseTo(1, 12);
        for (const component of z) expect(component).toBeCloseTo(1 / Math.sqrt(3), 12);
        expect(toLayout([1, 1, 1].map((value) => value / Math.sqrt(3)) as unknown as Vec3, 'diagonal')[2]).toBeCloseTo(1, 12);
    });

    it('keeps every world axis inside a bin, off its edges, in the diagonal frame’s first two cascades', () => {
        // The reason for the diagonal frame: in the world frame each axis lies on a bin's corner or a pole.
        const axes: Vec3[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
        const degrees = (radians: number) => (radians * 180) / Math.PI;
        /** Arc from a direction to the nearest edge of its bin, or to a pole, in degrees. */
        const arcToEdge = (direction: Vec3, theta: number, frame: 'world' | 'diagonal') => {
            const [x, y, z] = toLayout(direction, frame);
            const polar = Math.acos(Math.min(1, Math.max(-1, z)));
            let nearest = Infinity;
            for (let row = 0; row <= theta; row++) nearest = Math.min(nearest, Math.abs(polar - Math.acos((2 * row) / theta - 1)));
            const column = Math.PI / theta;
            const around = ((Math.atan2(y, x) % column) + column) % column;
            const turn = Math.min(around, column - around);
            return degrees(Math.min(nearest, Math.asin(Math.sin(polar) * Math.sin(turn))));
        };
        for (const theta of [polarResolution(settings, 0), polarResolution(settings, 1)]) {
            for (const axis of axes) {
                expect(arcToEdge(axis, theta, 'world')).toBeCloseTo(0, 9);
                // 3.75 degrees of turn about the pole at 54.7 degrees from it (DIAGONAL_FRAME_TURN_DEGREES).
                expect(arcToEdge(axis, theta, 'diagonal')).toBeGreaterThan(3);
            }
        }
    });

    it('gives every bin the same solid angle', () => {
        const theta = polarResolution(settings, 1);
        const bins = directionCount(settings, 1);
        for (const frame of DIRECTION_FRAMES) {
            const counts = new Array<number>(bins).fill(0);
            const samples = bins * 400;
            // The lattice turned with the layout, so either frame cuts it the same way: a turn keeps every bin's area.
            for (const direction of sphereLattice(samples)) counts[binOf(fromLayout(direction, frame), theta, frame)]++;
            // 400 lattice points a bin on average. Measured 398 to 402; a cube-face layout's bins differ by several times.
            expect(Math.min(...counts), frame).toBeGreaterThan(400 * 0.98);
            expect(Math.max(...counts), frame).toBeLessThan(400 * 1.02);
        }
    });

    it('lays the diagonal frame’s bins over the world’s sphere: equal solid angle, all of it, the pole on (1, 1, 1), turned 3.75 degrees', () => {
        // Checked on world directions only, never through toLayout() or fromLayout(): an untouched world
        // lattice sorted by binOf(), and the centres decodeDirection() puts in the world.
        const theta = polarResolution(settings, 1);
        const bins = directionCount(settings, 1);
        const counts = new Array<number>(bins).fill(0);
        let outside = 0;
        for (const direction of sphereLattice(bins * 400)) {
            const bin = binOf(direction, theta, 'diagonal');
            if (Number.isInteger(bin) && bin >= 0 && bin < bins) counts[bin]++;
            else outside++;
        }
        // Every world direction lands in a bin, and each bin gets its share of the sphere: 400 lattice
        // points on average. Measured 390 to 407 with the lattice not turned with the layout (398 to 402 turned).
        expect(outside).toBe(0);
        expect(Math.min(...counts)).toBeGreaterThan(400 * 0.97);
        expect(Math.max(...counts)).toBeLessThan(400 * 1.03);

        const pole: Vec3 = [1 / Math.sqrt(3), 1 / Math.sqrt(3), 1 / Math.sqrt(3)];
        const columns = 2 * theta;
        // The pole: (1, 1, 1) is the top of the square (v = 1) and (-1, -1, -1) the bottom, and each row's
        // centres stand at the same height along (1, 1, 1): v = (height + 1) / 2, the layout's equal-area rows.
        expect(Math.floor(binOf(pole, theta, 'diagonal') / columns)).toBe(theta - 1);
        expect(Math.floor(binOf([-pole[0], -pole[1], -pole[2]], theta, 'diagonal') / columns)).toBe(0);
        for (let bin = 0; bin < bins; bin++) {
            const centre = binDirection(bin, theta, 'diagonal');
            const row = Math.floor(bin / columns);
            expect(dot(centre, pole)).toBeCloseTo((2 * (row + 0.5)) / theta - 1, 12);
        }
        // The turn: the square's u = 0 on the equator lies 3.75 degrees from world (1, -1, 0) / √2, towards
        // (1, 1, -2) / √6, about the pole.
        const across: Vec3 = [Math.SQRT1_2, -Math.SQRT1_2, 0];
        const side: Vec3 = [1 / Math.sqrt(6), 1 / Math.sqrt(6), -2 / Math.sqrt(6)];
        const start = decodeDirection([0, 0.5], 'diagonal');
        expect(dot(start, pole)).toBeCloseTo(0, 12);
        expect((Math.atan2(dot(start, side), dot(start, across)) * 180) / Math.PI).toBeCloseTo(3.75, 9);
        // And u grows the right-handed way about the pole: a quarter turn on is pole × start.
        const quarter = decodeDirection([0.25, 0.5], 'diagonal');
        const poleCrossStart: Vec3 = [pole[1] * start[2] - pole[2] * start[1], pole[2] * start[0] - pole[0] * start[2], pole[0] * start[1] - pole[1] * start[0]];
        expect(dot(quarter, poleCrossStart)).toBeCloseTo(1, 12);
    });

    it('puts a bin’s centre direction back in that bin', () => {
        for (const frame of DIRECTION_FRAMES) {
            for (let cascade = 0; cascade < settings.cascades; cascade++) {
                const theta = polarResolution(settings, cascade);
                for (let bin = 0; bin < directionCount(settings, cascade); bin++) {
                    expect(binOf(binDirection(bin, theta, frame), theta, frame)).toBe(bin);
                }
            }
        }
    });

    it('splits each bin into exactly four bins of the next cascade', () => {
        for (const frame of DIRECTION_FRAMES) {
            for (let cascade = 0; cascade < settings.cascades - 1; cascade++) {
                const theta = polarResolution(settings, cascade);
                const seen = new Set<number>();
                for (let bin = 0; bin < directionCount(settings, cascade); bin++) {
                    for (const child of childBins(bin, theta)) {
                        expect(parentBin(child, 2 * theta)).toBe(bin);
                        // The child's direction lies inside the parent's bin.
                        expect(binOf(binDirection(child, 2 * theta, frame), theta, frame)).toBe(bin);
                        seen.add(child);
                    }
                }
                expect(seen.size).toBe(directionCount(settings, cascade + 1));
            }
        }
    });

    it('draws rays as lines and flips them to the surface’s side', () => {
        const normal: Vec3 = [0.6, -0.8, 0];
        for (const frame of DIRECTION_FRAMES) {
            for (let i = 0; i < 200; i++) {
                const line = projectLine(r2Point(i), frame);
                expect(Math.hypot(...line)).toBeCloseTo(1, 10);
                // In the half of the sphere with y >= 0 in the layout's frame.
                expect(toLayout(line, frame)[1]).toBeGreaterThanOrEqual(-1e-12);
                expect(dot(faceForward(line, normal), normal)).toBeGreaterThanOrEqual(0);
            }
        }
    });

    it('draws a line into the bin the point lies over, in either frame', () => {
        // A point of the square and its line share a cell: the half sphere covers the left half of the bins' square.
        const theta = polarResolution(settings, 0);
        for (const frame of DIRECTION_FRAMES) {
            for (let i = 0; i < 400; i++) {
                const [u, v] = r2Point(i);
                const column = Math.floor(u * theta);
                const row = Math.floor(v * theta);
                const bin = binOf(projectLine([u, v], frame), theta, frame);
                // Points within a rounding step of a cell's edge may land on either side.
                const nearEdge = Math.min(u * theta - column, column + 1 - u * theta, v * theta - row, row + 1 - v * theta) < 1e-9;
                if (!nearEdge) expect(bin, frame).toBe(row * 2 * theta + column);
            }
        }
    });
});

describe('Split RC ray sequence (Algorithm 3)', () => {
    it('fills far more directions with a run of R2 than with random points', () => {
        // The last cascade has 2,048 directions. Give it 2,048 rays and count the directions that got one.
        const columns = 64, rows = 32, rays = columns * rows;
        const filled = (points: Array<readonly [number, number]>) =>
            new Set(points.map(([u, v]) => Math.floor(v * rows) * columns + Math.floor(u * columns))).size / rays;
        const random = seededRandom(7);
        const randomShare = filled(Array.from({ length: rays }, () => [random(), random()] as const));
        // Random points fill 1 − 1/e ≈ 63% (the coupon collector's problem the paper cites).
        expect(randomShare).toBeGreaterThan(0.6);
        expect(randomShare).toBeLessThan(0.67);
        for (const start of [0, 12345, 4000000000]) {
            for (const frame of [1, 2, 77]) {
                const jitter = frameJitter(frame);
                const share = filled(Array.from({ length: rays }, (_, i) => rayPoint(start + i, jitter)));
                // Measured 0.807 to 0.810.
                expect(share).toBeGreaterThan(0.78);
            }
        }
    });

    it('keeps points and jitter inside the unit square', () => {
        for (let frame = 0; frame < 50; frame++) {
            const jitter = frameJitter(frame);
            for (const value of [...jitter, ...rayPoint(frame * 977, jitter)]) {
                expect(value).toBeGreaterThanOrEqual(0);
                expect(value).toBeLessThanOrEqual(1);
            }
        }
        expect(frameJitter(3)).not.toEqual(frameJitter(4));
    });
});

describe('Split RC levels of detail (section 4.1)', () => {
    const camera: Vec3 = [10, -3, 5];
    const at = (distance: number): Vec3 => [camera[0], camera[1] + distance, camera[2] - distance / 2];

    it('uses Chebyshev distance and doubles the range per level', () => {
        const d = settings.levelDistance;
        expect(levelOf(settings, at(d * 0.5), camera)).toBe(0);
        expect(levelOf(settings, at(d * 1.5), camera)).toBe(1);
        expect(levelOf(settings, at(d * 3), camera)).toBe(2);
        // (d, d, d) from the camera is still Chebyshev distance d.
        expect(levelOf(settings, [camera[0] + d * 0.99, camera[1] + d * 0.99, camera[2] - d * 0.99], camera)).toBe(0);
        const few = resolveSplitRcSettings({ levels: 2 });
        expect(levelOf(few, at(few.levelDistance * 3), camera)).toBe(-1);
    });

    it('blends two levels only near the far edge of a level, with weights that sum to one', () => {
        const d = settings.levelDistance;
        const near = levelsOf(settings, at(d * 0.2), camera);
        expect(near).toEqual([{ level: 0, weight: 1 }, { level: 1, weight: 0 }]);
        const middle = levelsOf(settings, at(d * 1.5), camera);
        expect(middle[0]).toEqual({ level: 1, weight: 1 });
        // 1.95 d is inside the last 10% of level 1, where level 2 fades in.
        const edge = levelsOf(settings, at(d * 1.95), camera);
        expect(edge[0].level).toBe(1);
        expect(edge[0].weight).toBeGreaterThan(0);
        expect(edge[0].weight).toBeLessThan(1);
        expect(edge[0].weight + edge[1].weight).toBeCloseTo(1, 12);
    });

    it('changes continuously across a level boundary', () => {
        const d = settings.levelDistance;
        const before = levelsOf(settings, at(d * 2 * 0.99999), camera);
        const after = levelsOf(settings, at(d * 2 * 1.00001), camera);
        expect(before[0].level).toBe(1);
        expect(before[1].weight).toBeGreaterThan(0.999);
        expect(after[0].level).toBe(2);
        expect(after[0].weight).toBe(1);
        // A pixel's ray is drawn in the finer of the two levels it blends.
        expect(levelOf(settings, at(d * 2 * 0.99999), camera)).toBe(1);
        expect(levelOf(settings, at(d * 2 * 1.00001), camera)).toBe(2);
    });

    it('draws a pixel\'s ray in the finest level the pixel has a probe in', () => {
        const d = settings.levelDistance;
        // Inside a level and inside a blend: the finer level, Chandra's estimate_lod().
        expect(rayLevel(levelsOf(settings, at(d * 1.5), camera))).toBe(1);
        expect(rayLevel(levelsOf(settings, at(d * 2 * 0.99999), camera))).toBe(1);
        // Exactly on the edge the finer level has no weight, so no probe: the ray goes to the coarser.
        const onEdge = levelsOf(settings, at(d * 2), camera);
        expect(onEdge[0]).toEqual({ level: 1, weight: 0 });
        expect(levelOf(settings, at(d * 2), camera)).toBe(1);
        expect(rayLevel(onEdge)).toBe(2);
        // Beyond the last level there is no probe and no ray.
        const few = resolveSplitRcSettings({ levels: 2 });
        expect(rayLevel(levelsOf(few, at(few.levelDistance * 5), camera))).toBe(-1);
    });

    it('gives no level beyond the last', () => {
        const few = resolveSplitRcSettings({ levels: 2 });
        const beyond = levelsOf(few, at(few.levelDistance * 5), camera);
        expect(beyond[0].weight + beyond[1].weight).toBe(0);
        expect(levelOf(few, at(few.levelDistance * 5), camera)).toBe(-1);
        // Inside the last level's blend band there is no coarser level to blend into.
        const lastEdge = levelsOf(few, at(few.levelDistance * 1.97), camera);
        expect(lastEdge[1].weight).toBe(0);
    });
});

describe('Split RC cells and keys', () => {
    it('nests eight cells of a cascade in one cell of the next', () => {
        const position: Vec3 = [-3.37, 0.012, 7.9];
        for (const level of [0, 2]) {
            for (let cascade = 0; cascade < settings.cascades - 1; cascade++) {
                const cell = cellOf(settings, position, level, cascade);
                expect(parentCell(cell)).toEqual(cellOf(settings, position, level, cascade + 1));
            }
        }
    });

    it('places a probe at its cell’s centre, the nearest probe to any point in the cell', () => {
        const position: Vec3 = [1.234, -0.777, 0.031];
        const cell = cellOf(settings, position, 1, 2);
        const probe = probePosition(settings, cell, 1, 2);
        const spacing = probeSpacing(settings, 1, 2);
        for (let axis = 0; axis < 3; axis++) expect(Math.abs(probe[axis] - position[axis])).toBeLessThanOrEqual(spacing / 2);
    });

    it('keys a floor by the cell above it, whichever side of the cell face depth rounding puts it', () => {
        const up: Vec3 = [0, 1, 0];
        const above = surfaceCell(settings, [0.5, 1e-5, 0.5], up, 0, 0);
        const below = surfaceCell(settings, [0.5, -1e-5, 0.5], up, 0, 0);
        expect(above).toEqual(below);
        expect(above[1]).toBe(0);
    });

    it('round-trips keys for cells near the camera, negative coordinates included', () => {
        const camera: Vec3 = [-1000.3, 2.5, 777.7];
        for (const level of [0, 5, 15]) {
            for (const cascade of [0, 3]) {
                const cameraCell = cellOf(settings, camera, level, cascade);
                for (const offset of [-255, -64, -1, 0, 1, 100, 255]) {
                    const cell: Vec3 = [cameraCell[0] + offset, cameraCell[1] - offset, cameraCell[2] + (offset >> 1)];
                    const key = keyOf(cell, level);
                    expect(key).not.toBe(EMPTY_KEY);
                    expect(decodeKey(settings, key, camera, cascade)).toEqual({ cell: [...cell], level });
                }
            }
        }
    });

    it('never makes the empty key, and tells levels apart', () => {
        expect(keyOf([511, 511, 511], 15)).not.toBe(EMPTY_KEY);
        expect(keyOf([1, 2, 3], 0)).not.toBe(keyOf([1, 2, 3], 1));
    });

    it('spreads neighbouring keys across a table', () => {
        const tableSize = 1 << 12;
        const buckets = new Set<number>();
        for (let x = 0; x < 16; x++) for (let y = 0; y < 16; y++) buckets.add(hashKey(keyOf([x, y, 3], 2)) & (tableSize - 1));
        // 256 neighbouring cells into 4,096 buckets: a good hash loses only a few to collisions.
        expect(buckets.size).toBeGreaterThan(235);
    });
});

describe('Split RC ray splitting (section 5)', () => {
    it('gives a hit to the cascade whose interval holds it: tₙ₋₁ < t ≤ tₙ', () => {
        for (const level of [0, 2]) {
            const ends = [0, 1, 2].map(cascade => intervalEnd(settings, level, cascade));
            expect(cascadeOfDistance(settings, level, ends[0] * 0.01)).toBe(0);
            expect(cascadeOfDistance(settings, level, ends[0] * 0.999)).toBe(0);
            expect(cascadeOfDistance(settings, level, ends[0] * 1.001)).toBe(1);
            expect(cascadeOfDistance(settings, level, ends[1] * 0.999)).toBe(1);
            expect(cascadeOfDistance(settings, level, ends[1] * 1.001)).toBe(2);
            expect(cascadeOfDistance(settings, level, ends[2] * 1.001)).toBe(3);
            // The last cascade has no far end, and takes sky misses.
            expect(cascadeOfDistance(settings, level, ends[2] * 1000)).toBe(3);
            expect(cascadeOfDistance(settings, level, -1)).toBe(3);
        }
    });

    it('puts a hit exactly at an interval\'s end in that interval, and the next float past it in the next', () => {
        const nextFloat = (value: number) => {
            const bits = new Uint32Array(new Float32Array([value]).buffer);
            bits[0] += 1;
            return new Float32Array(bits.buffer)[0];
        };
        for (const custom of [settings, resolveSplitRcSettings({ spacing: 0.1, cascades: 5, lengthScale: 3, levelDistance: 1.5 })]) {
            for (const level of [0, 1, 5]) {
                const ends = intervalEnds(custom, level);
                expect(ends).toHaveLength(custom.cascades - 1);
                ends.forEach((end, cascade) => {
                    // The 32-bit ends are the paper's lengths to within rounding.
                    expect(end / intervalEnd(custom, level, cascade)).toBeCloseTo(1, 5);
                    expect(cascadeOfDistance(custom, level, end)).toBe(cascade);
                    expect(cascadeOfDistance(custom, level, nextFloat(end))).toBe(cascade + 1);
                });
            }
        }
    });

    it('marks nearer cascades as passed and tells farther ones nothing', () => {
        expect([0, 1, 2, 3].map(cascade => depositFor(cascade, 2))).toEqual(['passed', 'passed', 'radiance', 'nothing']);
        expect([0, 1, 2, 3].map(cascade => depositFor(cascade, 0))).toEqual(['radiance', 'nothing', 'nothing', 'nothing']);
    });
});

describe('Split RC storage layout', () => {
    it('lays the default cascades out end to end', () => {
        const layout = splitRcLayout(settings);
        expect(layout.cascades.map(cascade => cascade.theta)).toEqual([4, 8, 16, 32]);
        expect(layout.cascades.map(cascade => cascade.bins)).toEqual([32, 128, 512, 2048]);
        // The first cascade keeps every direction; higher ones keep the four-direction averages the cascade below reads.
        expect(layout.cascades.map(cascade => cascade.mergedValues)).toEqual([32, 32, 128, 512]);
        expect(layout.cascades.map(cascade => cascade.capacity)).toEqual([32768, 13654, 4552, 1518]);
        let slots = 0, bins = 0, merged = 0, tables = 0;
        for (const cascade of layout.cascades) {
            expect(cascade.slotOffset).toBe(slots);
            expect(cascade.binOffset).toBe(bins);
            expect(cascade.mergedOffset).toBe(merged);
            expect(cascade.tableOffset).toBe(tables);
            expect(Number.isInteger(Math.log2(cascade.tableSize))).toBe(true);
            expect(cascade.tableSize).toBeGreaterThanOrEqual(cascade.capacity * 4);
            slots += cascade.capacity;
            bins += cascade.capacity * cascade.bins;
            merged += cascade.capacity * cascade.mergedValues;
            tables += cascade.tableSize;
        }
        expect([layout.slots, layout.bins, layout.mergedValues, layout.tableEntries]).toEqual([slots, bins, merged, tables]);
        expect(layout.irradianceTexels).toBe(32768 * IRRADIANCE_TEXELS);
    });

    it('follows the cascade count and keeps a floor under small cascades', () => {
        expect(splitRcLayout(resolveSplitRcSettings({ cascades: 5 })).cascades).toHaveLength(5);
        expect(cascadeCapacity(64, 3)).toBe(64);
        expect(DEFAULT_SPLIT_RC_SETTINGS.maxProbes).toBe(32768);
    });

    it('rejects a layout whose indices pass 32 bits', () => {
        expect(() => splitRcLayout(resolveSplitRcSettings({ maxProbes: 1 << 22, cascades: 6, directions: 16 }))).toThrow(/32-bit/);
    });
});

describe('Split RC shader text', () => {
    it('keeps sequence points to numbers a 32-bit float holds exactly, below 1', () => {
        // The GPU computes the same points in 32-bit floats; they only agree if nothing is rounded.
        expect(unitFraction(0xffffffff)).toBeLessThan(1);
        expect(unitFraction(0)).toBe(0);
        for (const index of [0, 1, 2, 77, 123456789, 0xffffffff]) {
            for (const coordinate of [...r2Point(index), ...frameJitter(index)]) {
                expect(Math.fround(coordinate)).toBe(coordinate);
                expect(coordinate).toBeGreaterThanOrEqual(0);
                expect(coordinate).toBeLessThan(1);
            }
        }
    });

    it('writes numbers as WGSL literals', () => {
        expect(wgslFloat(50)).toBe('50.0');
        expect(wgslFloat(0.0625)).toBe('0.0625');
        expect(wgslFloat(1e-7)).toBe('1e-7');
        expect(() => wgslFloat(Infinity)).toThrow(RangeError);
        expect(wgslUintArray([4, 8])).toBe('array<u32, 2>(4u, 8u)');
    });

    it('carries the settings and the layout into the constants', () => {
        const settings = resolveSplitRcSettings({ spacing: 0.1, cascades: 5, directions: 2, lengthScale: 2, levelDistance: 1.5, levels: 5, blendingRadius: 2 });
        const constants = splitRcSettingsWgsl(settings);
        for (const line of [
            'SPLIT_RC_SPACING = 0.1;',
            'SPLIT_RC_CASCADES = 5u;',
            'SPLIT_RC_DIRECTIONS = 2u;',
            'SPLIT_RC_LENGTH_SCALE = 2.0;',
            'SPLIT_RC_LEVEL_DISTANCE = 1.5;',
            'SPLIT_RC_LEVELS = 5;',
            'SPLIT_RC_BLENDING_OCTAVES = 1.0;',
            'SPLIT_RC_KEY_OFFSET = 0.25;',
        ]) {
            expect(constants).toContain(line);
        }
        expect(constants).toContain('SPLIT_RC_SECONDARY_LEVELS_COARSER = 2;');
        expect(splitRcSettingsWgsl(resolveSplitRcSettings({ secondaryLevelsCoarser: 1 }))).toContain('SPLIT_RC_SECONDARY_LEVELS_COARSER = 1;');
        const layout = splitRcLayout(settings);
        const layoutConstants = splitRcLayoutWgsl(layout);
        expect(layoutConstants).toContain(`SPLIT_RC_TABLE_ENTRIES = ${layout.tableEntries}u;`);
        expect(layoutConstants).toContain(`SPLIT_RC_CAPACITY = ${wgslUintArray(layout.cascades.map(cascade => cascade.capacity))};`);
        expect(layoutConstants).toContain(`SPLIT_RC_SLOT_OFFSET = ${wgslUintArray(layout.cascades.map(cascade => cascade.slotOffset))};`);
    });

    it('turns the directions in the shaders only in the diagonal frame, by the CPU\'s axes', () => {
        const world = splitRcMathWgsl(resolveSplitRcSettings());
        const diagonal = splitRcMathWgsl(resolveSplitRcSettings({ directionFrame: 'diagonal' }));
        expect(world).not.toContain('SPLIT_RC_LAYOUT_AXES');
        // The axes as the matrix's columns, each the 32-bit float nearest the CPU's.
        const columns = DIAGONAL_FRAME_AXES.map((axis) => `vec3f(${axis.map(wgslFloat32).join(', ')})`);
        expect(diagonal).toContain(`const SPLIT_RC_LAYOUT_AXES = mat3x3f(${columns.join(', ')});`);
        // Every way into and out of the layout goes through the turn: encode, decode and the rays' lines.
        expect(diagonal).toContain('let direction = splitRcToLayout(worldDirection);');
        expect(diagonal.match(/return splitRcFromLayout\(/g)).toHaveLength(2);
        // Apart from the turn the two are the same functions.
        const withoutFunctions = (text: string) => text.replace(/\n(const SPLIT_RC_LAYOUT_AXES|fn splitRc(ToLayout|FromLayout|EncodeDirection|DecodeDirection|ProjectLine))[\s\S]*?\n\}?\n/g, '\n').replace(/\n\/\/[^\n]*/g, '').replace(/\n{2,}/g, '\n');
        expect(withoutFunctions(diagonal)).toBe(withoutFunctions(world));
    });

    it('gives every counter and record field its own place', () => {
        expect(new Set(Object.values(COUNTER)).size).toBe(COUNTER_KINDS);
        expect(countersPerFrame(splitRcLayout(resolveSplitRcSettings()))).toBe(COUNTER_KINDS * 4);
        // A probe record keeps the words of the struct it was: a vec3i and five words, 32 bytes.
        expect(PROBE_WORD).toEqual({ cell: 0, levelAndFrameRays: 3, born: 4, alive: 5, expiry: 6, raysSeen: 7 });
        expect(PROBE_BYTES).toBe(32);
        // SplitRcFrame: a vec3f, a word in its padding, a vec2f and two words; then the change flag,
        // and the change boxes from the next 16 bytes, each two vec3f aligned to 16.
        expect(FRAME_OFFSET).toEqual({ camera: 0, frame: 12, jitter: 16, normalEncoding: 24, changeCount: 28, changeEverywhere: 32, motionKeptRays: 36, changeBoxes: 48 });
        expect(CHANGE_BOX_OFFSET).toEqual({ min: 0, max: 16 });
        expect(CHANGE_BOX_BYTES).toBe(32);
        expect(SPLIT_RC_MAX_CHANGE_BOXES).toBe(8);
        expect(FRAME_BYTES).toBe(304);
    });

    it('lays a ray lane out as a packed ray and a record of its result and its source', () => {
        // The ray stays two vec4f, 32 bytes apart: the separate passes' platform transport reads them so.
        expect(RAY_FLOAT).toEqual({ origin: 0, tMin: 3, direction: 4, tMax: 7 });
        expect(RAY_BYTES).toBe(32);
        // The record: the result's eight words (SplitRcStoredResult, all 4-byte fields), then the source.
        expect(RESULT_FLOAT).toEqual({ radiance: 0, distance: 3, normal: 4, albedo: 7 });
        expect(RESULT_BYTES).toBe(32);
        expect(LANE_WORD).toEqual({ result: 0, source: RESULT_BYTES / 4 });
        expect(LANE_BYTES).toBe(RESULT_BYTES + 4);
        // No vec3f in the stored forms: one would align the record to 16 bytes and pad it to 48.
        const stored = (name: string) => SPLIT_RC_RESULT_WGSL.slice(SPLIT_RC_RESULT_WGSL.indexOf(`struct ${name} {`)).split('}')[0];
        expect(stored('SplitRcStoredResult')).not.toContain('vec');
        expect(stored('SplitRcLane')).not.toContain('vec');
        expect(stored('SplitRcLane').indexOf('result: SplitRcStoredResult')).toBeLessThan(stored('SplitRcLane').indexOf('source: u32'));
    });

    it('lays the probe storage out as ranges one after another', () => {
        const layout = splitRcLayout(resolveSplitRcSettings());
        const storage = probeStorageLayout(layout);
        const ranges = [storage.tableKeys, storage.tableSlots, storage.probes, storage.freeList, storage.counters, storage.levelBias];
        expect(ranges.map(range => range.words)).toEqual([
            layout.tableEntries * 2,
            layout.tableEntries * 2,
            layout.slots * PROBE_WORDS,
            layout.slots,
            countersPerFrame(layout) * 2,
            1,
        ]);
        expect(storage.tableKeys.start).toBe(0);
        for (let index = 1; index < ranges.length; index++) {
            expect(ranges[index].start).toBe(ranges[index - 1].start + ranges[index - 1].words);
        }
        expect(storage.words).toBe(storage.levelBias.start + storage.levelBias.words);
        const constants = splitRcLayoutWgsl(layout);
        expect(constants).toContain(`SPLIT_RC_PROBES_START = ${storage.probes.start}u;`);
        expect(constants).toContain(`SPLIT_RC_COUNTERS_START = ${storage.counters.start}u;`);
    });
});

describe('Split RC ray grid', () => {
    it('gives every pixel a lane at a stride of 1, the paper\'s one ray a pixel', () => {
        const grid = rayGrid(7, 5, 1);
        expect(grid).toEqual({ stride: 1, columns: 7, rows: 5, lanes: 35 });
        for (const frame of [1, 2, 99]) {
            for (let lane = 0; lane < grid.lanes; lane++) {
                expect(tracedPixel(grid, lane, frame)).toEqual([lane % 7, Math.floor(lane / 7)]);
            }
        }
    });

    it('covers the screen with blocks, also where the size is no multiple of the stride', () => {
        expect(rayGrid(96, 64, 3)).toEqual({ stride: 3, columns: 32, rows: 22, lanes: 704 });
        expect(() => rayGrid(96, 64, 0)).toThrow(RangeError);
        expect(() => rayGrid(96, 64, 1.5)).toThrow(RangeError);
    });

    it('keeps a lane\'s pixel inside its block, and gives every pixel of the block its turn', () => {
        const grid = rayGrid(64, 48, 4);
        for (const lane of [0, 1, 17, grid.lanes - 1]) {
            const block = [lane % grid.columns, Math.floor(lane / grid.columns)];
            const seen = new Set<number>();
            for (let frame = 1; frame <= 200; frame++) {
                const [x, y] = tracedPixel(grid, lane, frame);
                expect(Math.floor(x / 4)).toBe(block[0]);
                expect(Math.floor(y / 4)).toBe(block[1]);
                seen.add((y % 4) * 4 + (x % 4));
            }
            expect(seen.size).toBe(16);
        }
    });

    it('starts neighbouring blocks at different pixels', () => {
        const grid = rayGrid(64, 48, 4);
        const starts = new Set<number>();
        for (let lane = 0; lane < 64; lane++) {
            const [x, y] = tracedPixel(grid, lane, 1);
            starts.add((y % 4) * 4 + (x % 4));
        }
        // 64 blocks over 16 places: random starts leave about one place unused, a shared start would use one.
        expect(starts.size).toBeGreaterThan(10);
    });
});

describe('Split RC history (section 5.2)', () => {
    const history = DEFAULT_SPLIT_RC_HISTORY;
    const sumsOf = (radiance: number, passed: number, rays: number): BinSums => ({ radiance: [radiance, radiance, radiance], passed, rays });
    /** A frame: the sums age, then the frame's rays add to them. */
    const frame = (previous: BinSums | null, added: BinSums): BinSums => {
        const aged = ageBin(previous, history);
        return {
            radiance: [aged.radiance[0] + added.radiance[0], aged.radiance[1] + added.radiance[1], aged.radiance[2] + added.radiance[2]],
            passed: aged.passed + added.passed,
            rays: aged.rays + added.rays,
        };
    };
    const nothing = sumsOf(0, 0, 0);

    it('rejects settings that make no history', () => {
        expect(() => resolveSplitRcHistory({ decay: 1 })).toThrow(RangeError);
        expect(() => resolveSplitRcHistory({ decay: -0.1 })).toThrow(RangeError);
        expect(() => resolveSplitRcHistory({ heldRays: -1 })).toThrow(RangeError);
        expect(() => resolveSplitRcHistory({ changeKeptRays: -1 })).toThrow(RangeError);
        expect(() => resolveSplitRcHistory({ changeKeptRays: Infinity })).toThrow(RangeError);
        expect(resolveSplitRcHistory({ decay: 0.94 })).toEqual({ ...history, decay: 0.94 });
        expect(resolveSplitRcHistory({ changeKeptRays: 0 }).changeKeptRays).toBe(0);
    });

    it('responds to no scene change unless asked to', () => {
        expect(history.changeKeptRays).toBeNull();
        expect(splitRcHistoryWgsl(history)).toContain('SPLIT_RC_CHANGE_RESPONSE = false;');
        const responding = splitRcHistoryWgsl({ ...history, changeKeptRays: 1 });
        expect(responding).toContain('SPLIT_RC_CHANGE_RESPONSE = true;');
        expect(responding).toContain('SPLIT_RC_CHANGE_KEPT_RAYS = 1.0;');
    });

    it('starts a new probe from nothing, whatever its slot held', () => {
        expect(ageBin(null, history)).toEqual(nothing);
        expect(ageRaysSeen(null, history)).toBe(0);
    });

    it('holds a direction with two rays or fewer, and shrinks one with more', () => {
        const few = sumsOf(1, 1, 2);
        expect(ageBin(few, history)).toEqual(few);
        const later = ageBin(sumsOf(6, 1, 4), history);
        expect(later.rays).toBeCloseTo(4 * history.decay, 12);
        expect(later.passed).toBeCloseTo(history.decay, 12);
        expect(later.radiance[0]).toBeCloseTo(6 * history.decay, 12);
    });

    it('stops shrinking a direction once it is down to the held rays', () => {
        let sums = sumsOf(3, 0, 3);
        for (let frames = 0; frames < 200; frames++) sums = ageBin(sums, history);
        expect(sums.rays).toBeLessThanOrEqual(history.heldRays);
        expect(sums.rays).toBeGreaterThan(history.heldRays * history.decay);
        // The mean radiance of its rays is unchanged by the shrinking.
        expect(sums.radiance[1] / sums.rays).toBeCloseTo(1, 12);
    });

    it('settles at 1 / (1 - decay) frames of rays, with the mean of what arrives', () => {
        let sums: BinSums | null = null;
        // Each frame: three rays hit with radiance 2, one passes.
        for (let frames = 0; frames < 600; frames++) sums = frame(sums, { radiance: [6, 0, 0], passed: 1, rays: 4 });
        expect(sums!.rays).toBeCloseTo(4 / (1 - history.decay), 3);
        expect(sums!.radiance[0] / sums!.rays).toBeCloseTo(1.5, 9);
        expect(sums!.passed / sums!.rays).toBeCloseTo(0.25, 9);
    });

    it('shrinks a probe\'s rays seen every frame, held or not', () => {
        expect(ageRaysSeen(1, history)).toBeCloseTo(history.decay, 12);
        expect(ageRaysSeen(ageRaysSeen(1, history) + 10, history)).toBeCloseTo((history.decay + 10) * history.decay, 12);
    });
});

describe('Split RC history after scene changes', () => {
    const history = DEFAULT_SPLIT_RC_HISTORY;
    // A probe at the origin looking along +x with the first cascade's cone, over an interval of 1 to 4 m,
    // its rays starting at its centre (no spread) unless a case says otherwise.
    const probe: Vec3 = [0, 0, 0];
    const halfAngle = coneHalfAngle(32);
    const span: DirectionSpan = { probe, originSpread: 0, direction: [1, 0, 0], halfAngle, near: 1, far: 4 };
    /** A cube of side `size` centred at `centre`. */
    const cube = (centre: Vec3, size: number) => ({
        min: [centre[0] - size / 2, centre[1] - size / 2, centre[2] - size / 2] as const,
        max: [centre[0] + size / 2, centre[1] + size / 2, centre[2] + size / 2] as const,
    });

    it('gives a direction the cone of its solid angle', () => {
        // 32 directions: 4 pi / 32 steradians, a cone of 20.4 degrees.
        expect((halfAngle * 180) / Math.PI).toBeCloseTo(20.36, 2);
        expect(2 * Math.PI * (1 - Math.cos(halfAngle))).toBeCloseTo((4 * Math.PI) / 32, 12);
        // Two directions are two half spheres.
        expect(coneHalfAngle(2)).toBeCloseTo(Math.PI / 2, 12);
    });

    it("takes a cascade's interval from the ends the shader works out", () => {
        const ends = intervalEnds(settings, 1);
        expect(cascadeInterval(settings, 1, 0)).toEqual({ near: 0, far: ends[0] });
        expect(cascadeInterval(settings, 1, 2)).toEqual({ near: ends[1], far: ends[2] });
        expect(cascadeInterval(settings, 1, settings.cascades - 1)).toEqual({ near: ends[settings.cascades - 2], far: Infinity });
        expect(cascadeInterval(settings, 1, 1).far / intervalEnd(settings, 1, 1)).toBeCloseTo(1, 6);
    });

    it('crosses a box straight ahead inside the interval', () => {
        expect(spanCrossesBox(span, cube([2, 0, 0], 0.2))).toBe(true);
    });

    it('misses a box behind the probe', () => {
        expect(spanCrossesBox(span, cube([-2, 0, 0], 0.2))).toBe(false);
    });

    it('misses a box ahead but beyond the far end, or nearer than the near end', () => {
        expect(spanCrossesBox(span, cube([5, 0, 0], 0.2))).toBe(false);
        expect(spanCrossesBox(span, cube([0.5, 0, 0], 0.2))).toBe(false);
        // A sphere that reaches over an end counts: centre 4.1, radius 0.17.
        expect(spanCrossesBox(span, cube([4.1, 0, 0], 0.2))).toBe(true);
    });

    it('crosses every direction of a probe inside the box', () => {
        const around = cube([0.1, 0, 0], 1);
        const backwards: DirectionSpan = { ...span, direction: [-1, 0, 0], near: 0 };
        expect(spanCrossesBox(backwards, around)).toBe(true);
        expect(spanCrossesBox({ ...backwards, direction: [0, 0, 1] }, around)).toBe(true);
        // Inside the sphere but the whole sphere nearer than the interval: nothing of it is seen there.
        expect(spanCrossesBox({ ...span, near: 2 }, around)).toBe(false);
    });

    it('misses a box off the axis by more than the cone and the box together', () => {
        // At 2 m the box's sphere spans asin(0.173 / 2) = 5 degrees. The cone is 20.4 degrees wide.
        const at = (degrees: number): Vec3 => [2 * Math.cos((degrees * Math.PI) / 180), 2 * Math.sin((degrees * Math.PI) / 180), 0];
        expect(spanCrossesBox(span, cube(at(24), 0.2))).toBe(true);
        expect(spanCrossesBox(span, cube(at(27), 0.2))).toBe(false);
        // The test is the sphere's, so a box just outside the cone may still count (at 25.3 degrees the
        // box's nearest edge is 22 degrees off the axis), never the other way.
        expect(spanCrossesBox(span, cube(at(25.3), 0.2))).toBe(true);
    });

    it("spreads a probe's ray origins over its cell and the key's offset behind it", () => {
        // First cascade of the first level: half the 6.25 cm cell's diagonal and a quarter of its side.
        expect(probeOriginSpread(settings, 0, 0)).toBeCloseTo(0.0625 * (Math.sqrt(3) / 2 + 0.25), 12);
        // The cell doubles with the cascade, the offset only with the level.
        expect(probeOriginSpread(settings, 1, 2)).toBeCloseTo(0.125 * 4 * (Math.sqrt(3) / 2) + 0.125 * 0.25, 12);
    });

    it('crosses a box that a ray from elsewhere in the cell can reach', () => {
        // A ray from a corner of a 0.5 m cell, 0.43 m off the centre, along +x passes y = 0.25, z = 0.25 m.
        const corner: Vec3 = [0.25, 0.25, 0.25];
        const box = cube([2, 0.25, 0.25], 0.02);
        // Its own ray meets the box: from the corner the box is straight ahead.
        expect(spanCrossesBox({ ...span, probe: corner, halfAngle: 0.001 }, box)).toBe(true);
        // From the centre, with a narrow cone, the box is 10 degrees off the axis: missed without the spread...
        const narrow: DirectionSpan = { ...span, halfAngle: 0.001 };
        expect(spanCrossesBox(narrow, box)).toBe(false);
        // ...and crossed with the spread of a 0.5 m cell.
        expect(spanCrossesBox({ ...narrow, originSpread: (Math.sqrt(3) / 2) * 0.5 }, box)).toBe(true);
    });

    it('crosses at any distance ahead in the last cascade, which has no far end', () => {
        const last: DirectionSpan = { ...span, far: Infinity };
        for (const distance of [2, 100, 1e6]) expect(spanCrossesBox(last, cube([distance, 0, 0], 0.2))).toBe(true);
        expect(spanCrossesBox(last, cube([-100, 0, 0], 0.2))).toBe(false);
    });

    it('crosses a change with no bounds everywhere, and any box of a list', () => {
        expect(spanCrossesChanges({ ...span, direction: [0, -1, 0] }, { boxes: [], everywhere: true })).toBe(true);
        expect(spanCrossesChanges(span, { boxes: [], everywhere: false })).toBe(false);
        expect(spanCrossesChanges(span, { boxes: [cube([-2, 0, 0], 0.2), cube([2, 0, 0], 0.2)], everywhere: false })).toBe(true);
    });

    it('shortens sums to the kept rays, keeping their mean radiance and transmittance', () => {
        const long: BinSums = { radiance: [60, 30, 15], passed: 6, rays: 30 };
        const short = shortenBin(long, 1);
        expect(short.rays).toBeCloseTo(1, 12);
        expect(short.radiance.map((channel) => channel / short.rays)).toEqual(long.radiance.map((channel) => channel / long.rays).map((mean) => expect.closeTo(mean, 12)));
        expect(short.passed / short.rays).toBeCloseTo(long.passed / long.rays, 12);
        // Fewer rays than kept: untouched.
        const few: BinSums = { radiance: [1, 1, 1], passed: 0.25, rays: 0.5 };
        expect(shortenBin(few, 1)).toEqual(few);
        // None kept: empty.
        expect(shortenBin(long, 0)).toEqual({ radiance: [0, 0, 0], passed: 0, rays: 0 });
    });

    it('lets the next rays outweigh the old light at once', () => {
        // A direction settled on radiance 2 sees radiance 0 from the change on.
        let sums: BinSums = { radiance: [60, 60, 60], passed: 0, rays: 30 };
        sums = shortenBin(ageBin(sums, history), 1);
        sums = { radiance: [sums.radiance[0], sums.radiance[1], sums.radiance[2]], passed: sums.passed, rays: sums.rays + 1 };
        // One old ray's worth against one new: half the old light, where the decay alone would leave
        // 58.2 / 30.1 = 1.93 of the old 2.
        expect(sums.radiance[0] / sums.rays).toBeCloseTo(1, 12);
    });

    it('shortens a held direction too, after ageing', () => {
        // 1.5 rays are held (2 or fewer), so ageing leaves them; the change then keeps one.
        const held: BinSums = { radiance: [3, 3, 3], passed: 0.5, rays: 1.5 };
        expect(ageBin(held, history)).toEqual(held);
        const shortened = shortenBin(ageBin(held, history), 1);
        expect(shortened.rays).toBeCloseTo(1, 12);
        expect(shortened.radiance[0]).toBeCloseTo(2, 12);
    });

    it('merges more boxes than the frame holds into that many, dropping none', () => {
        // Ten unit boxes in a row two metres apart, and one far off: two neighbours merge first.
        const boxes = Array.from({ length: 10 }, (_, index) => cube([index * 2, 0, 0], 1));
        boxes.push(cube([0, 100, 0], 1));
        const fitted = fitChangeBoxes(boxes, SPLIT_RC_MAX_CHANGE_BOXES);
        expect(fitted).toHaveLength(SPLIT_RC_MAX_CHANGE_BOXES);
        // Every box is inside one of the fitted ones.
        const inside = (box: (typeof boxes)[number], outer: (typeof fitted)[number]) => [0, 1, 2].every((axis) => outer.min[axis] <= box.min[axis] && box.max[axis] <= outer.max[axis]);
        for (const box of boxes) expect(fitted.some((outer) => inside(box, outer))).toBe(true);
        // The far box stays as it was.
        expect(fitted).toContainEqual(cube([0, 100, 0], 1));
        // Few enough: as they are.
        expect(fitChangeBoxes(boxes.slice(0, 3), SPLIT_RC_MAX_CHANGE_BOXES)).toEqual(boxes.slice(0, 3));
    });
});

describe('Split RC dispatch', () => {
    it('gives at least the threads asked for, within the device\'s workgroups per dimension', () => {
        expect(linearDispatch(1, 65535)).toEqual([1, 1]);
        expect(linearDispatch(0, 65535)).toEqual([1, 1]);
        expect(linearDispatch(64 * 65535, 65535)).toEqual([65535, 1]);
        for (const [threads, limit] of [[64 * 65535 + 1, 65535], [8_294_400, 65535], [1e9, 65535], [3000, 7], [64 * 49, 7]] as const) {
            const [x, y] = linearDispatch(threads, limit);
            expect(x).toBeLessThanOrEqual(limit);
            expect(y).toBeLessThanOrEqual(limit);
            expect(x * y * LINEAR_WORKGROUP_SIZE).toBeGreaterThanOrEqual(threads);
            // Less than one row of workgroups to spare.
            expect((x * y - Math.ceil(threads / LINEAR_WORKGROUP_SIZE))).toBeLessThan(y);
        }
        expect(() => linearDispatch(64 * 50, 7)).toThrow(/maxComputeWorkgroupsPerDimension/);
    });
});

describe('Split RC merge (Eq. 6 and 7)', () => {
    const sums = (radiance: number, passed: number, rays: number): BinSums => ({ radiance: [radiance, radiance / 2, 0], passed, rays });

    it('surrounds a probe with the eight probes of the next cascade around it, weighted by distance', () => {
        for (const cell of [[0, 0, 0], [1, 0, 1], [5, -3, 8], [-7, -8, 2], [-1, 6, -4]] as const) {
            const corners = surroundingCells(cell);
            expect(corners).toHaveLength(8);
            expect(corners.reduce((total, { weight }) => total + weight, 0)).toBeCloseTo(1, 12);
            // Trilinear weights give back any straight-line function exactly: weighted by them, the
            // surrounding probes' positions add up to the probe's own.
            const own = probePosition(settings, cell, 2, 1);
            for (let axis = 0; axis < 3; axis++) {
                const interpolated = corners.reduce((total, corner) => total + corner.weight * probePosition(settings, corner.cell, 2, 2)[axis], 0);
                expect(interpolated).toBeCloseTo(own[axis], 9);
            }
            // The probe of the cell that holds it is the nearest: 3/4 along each axis.
            const nearest = corners.reduce((best, corner) => (corner.weight > best.weight ? corner : best));
            expect(nearest.cell).toEqual(parentCell(cell));
            expect(nearest.weight).toBeCloseTo(27 / 64, 12);
            // The eight are a 2 x 2 x 2 block, each once.
            expect(new Set(corners.map(({ cell: corner }) => corner.join())).size).toBe(8);
        }
    });

    it('reads a direction\'s interval from its sums, and nothing from a direction without rays', () => {
        // Four rays: three hit with radiance summing to 6, one passed.
        expect(binInterval(sums(6, 1, 4))).toEqual({ radiance: [1.5, 0.75, 0], transmittance: 0.25 });
        expect(binInterval(sums(0, 0, 0))).toBeNull();
    });

    it('adds the light from beyond an interval as far as the interval lets it through (Eq. 6)', () => {
        const far = [{ weight: 1, merged: [4, 2, 1] as [number, number, number] }];
        expect(mergeDirection({ radiance: [1, 1, 1], transmittance: 0.25 }, far)).toEqual([2, 1.5, 1.25]);
        // A blocked interval shows only itself; a clear one shows only what is beyond.
        expect(mergeDirection({ radiance: [1, 1, 1], transmittance: 0 }, far)).toEqual([1, 1, 1]);
        expect(mergeDirection({ radiance: [0, 0, 0], transmittance: 1 }, far)).toEqual([4, 2, 1]);
        // The last cascade has nothing beyond it, and a direction without rays has no light at all.
        expect(mergeDirection({ radiance: [1, 2, 3], transmittance: 1 }, null)).toEqual([1, 2, 3]);
        expect(mergeDirection(null, far)).toBeNull();
    });

    it('interpolates between the surrounding probes that have light, and renormalises', () => {
        const bright: [number, number, number] = [8, 8, 8];
        const dim: [number, number, number] = [2, 2, 2];
        expect(farLight([{ weight: 0.75, merged: bright }, { weight: 0.25, merged: dim }])).toEqual([6.5, 6.5, 6.5]);
        // A probe without light in the direction is left out, and the rest still add up to a whole.
        expect(farLight([{ weight: 0.75, merged: null }, { weight: 0.25, merged: dim }])).toEqual([2, 2, 2]);
        expect(farLight([{ weight: 0.1, merged: bright }])).toEqual([8, 8, 8]);
        // A probe that has seen twice the rays counts twice.
        expect(farLight([{ weight: 0.5 * 2, merged: bright }, { weight: 0.5 * 1, merged: dim }])).toEqual([6, 6, 6]);
        // No probe with light: black. And a total weight under the floor fades towards black.
        expect(farLight([{ weight: 1, merged: null }])).toEqual([0, 0, 0]);
        expect(farLight([{ weight: MIN_FAR_WEIGHT / 2, merged: bright }])).toEqual([4, 4, 4]);
    });

    it('averages the directions inside a coarser direction that have light', () => {
        expect(averageMerged([[4, 0, 0], null, [2, 2, 0], null])).toEqual([3, 1, 0]);
        expect(averageMerged([null, null, null, null])).toBeNull();
    });

    it('carries the sky down through clear intervals, and stops at a blocked one', () => {
        const sky = [0.4, 0.2, 0.1];
        // One probe a cascade, each around the one below, every direction with one ray.
        const chain = (blockedCascade: number): Map<number, MergeProbe>[] =>
            [0, 1, 2, 3].map((cascade) => {
                const directions = directionCount(settings, cascade);
                const bins: BinSums[] = Array.from({ length: directions }, () => {
                    if (cascade === blockedCascade) return { radiance: [1, 0, 0], passed: 0, rays: 1 };
                    if (cascade === 3) return { radiance: [sky[0], sky[1], sky[2]], passed: 0, rays: 1 };
                    return { radiance: [0, 0, 0], passed: 1, rays: 1 };
                });
                return new Map([[keyOf([0, 0, 0], 0), { cell: [0, 0, 0] as const, level: 0, raysSeen: directions, bins }]]);
            });
        const key = keyOf([0, 0, 0], 0);
        const open = mergeCascades(settings, chain(-1));
        expect(open.map((cascade) => cascade.get(key)!.length)).toEqual([32, 32, 128, 512]);
        for (const value of open[0].get(key)!) {
            expect(value).not.toBeNull();
            value!.forEach((channel, index) => expect(channel).toBeCloseTo(sky[index], 12));
        }
        // A red wall in the second cascade's interval hides the sky from the first cascade's view.
        const blocked = mergeCascades(settings, chain(1));
        for (const value of blocked[0].get(key)!) expect(value).toEqual([1, 0, 0]);
    });

    it('leaves a direction dark beyond its interval when no surrounding probe has light there', () => {
        const key = keyOf([0, 0, 0], 0);
        const empty: BinSums = { radiance: [0, 0, 0], passed: 0, rays: 0 };
        const passed: BinSums = { radiance: [0, 0, 0], passed: 1, rays: 1 };
        const two = resolveSplitRcSettings({ cascades: 2 });
        const cascades: Map<number, MergeProbe>[] = [
            new Map([[key, { cell: [0, 0, 0], level: 0, raysSeen: 32, bins: Array.from({ length: 32 }, () => passed) }]]),
            // The next cascade's probe has light in the four directions inside direction 0 only.
            new Map([[key, { cell: [0, 0, 0], level: 0, raysSeen: 4, bins: Array.from({ length: 128 }, (_, bin) => (childBins(0, 4).includes(bin) ? { radiance: [3, 3, 3], passed: 0, rays: 1 } : empty)) }]]),
        ];
        const merged = mergeCascades(two, cascades);
        expect(merged[1].get(key)![0]).toEqual([3, 3, 3]);
        expect(merged[1].get(key)![1]).toBeNull();
        expect(merged[0].get(key)![0]).toEqual([3, 3, 3]);
        expect(merged[0].get(key)![1]).toEqual([0, 0, 0]);
    });

});

describe('Split RC shading (section 6)', () => {
    const unit = (v: Vec3): Vec3 => {
        const length = Math.hypot(v[0], v[1], v[2]);
        return [v[0] / length, v[1] / length, v[2] / length];
    };
    /** Directions spread over the whole sphere, the poles and the axes among them. */
    const directions: Vec3[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
    for (let index = 0; index < 400; index++) {
        const [u, v] = r2Point(index);
        directions.push(decodeDirection([u, v], 'world'));
    }

    it('maps directions to the unit square and back by the octahedral map', () => {
        for (const direction of directions) {
            const [u, v] = octahedralEncode(direction);
            expect(u).toBeGreaterThanOrEqual(0);
            expect(u).toBeLessThanOrEqual(1);
            expect(v).toBeGreaterThanOrEqual(0);
            expect(v).toBeLessThanOrEqual(1);
            const back = octahedralDecode([u, v]);
            for (let axis = 0; axis < 3; axis++) expect(back[axis]).toBeCloseTo(direction[axis], 9);
        }
        // The upper half of the sphere is the diamond in the middle of the square, the lower half its corners.
        expect(octahedralEncode([0, 0, 1])).toEqual([0.5, 0.5]);
        expect(octahedralDecode([0, 0])[2]).toBeCloseTo(-1, 12);
    });

    it('folds a texel beyond the map\'s edge back to the texel the sphere continues at', () => {
        const last = IRRADIANCE_SIZE - 1;
        // Inside, nothing changes.
        expect(octahedralTexel(2, 3)).toBe(3 * IRRADIANCE_SIZE + 2);
        // Across the left or right edge: mirrored along the edge. Across a corner: the opposite corner.
        expect(octahedralTexel(-1, 1)).toBe((last - 1) * IRRADIANCE_SIZE);
        expect(octahedralTexel(last + 1, 0)).toBe(last * IRRADIANCE_SIZE + last);
        expect(octahedralTexel(4, -1)).toBe(last - 4);
        expect(octahedralTexel(-1, -1)).toBe(last * IRRADIANCE_SIZE + last);
        // The folded texel is the neighbour on the sphere: it lies as close as a neighbour inside the map does.
        const angleBetween = (a: Vec3, b: Vec3) => Math.acos(Math.min(dot(a, b), 1));
        const insideStep = angleBetween(texelDirection(0), texelDirection(1));
        for (let along = 0; along < IRRADIANCE_SIZE; along++) {
            const edge = texelDirection(along * IRRADIANCE_SIZE);
            const beyond = texelDirection(octahedralTexel(-1, along));
            expect(angleBetween(edge, beyond)).toBeLessThan(insideStep * 1.5);
        }
    });

    it('gives the four texels around a normal weights that add up to 1', () => {
        for (const direction of directions) {
            const around = texelsAround(direction);
            expect(around).toHaveLength(4);
            expect(around.reduce((total, { weight }) => total + weight, 0)).toBeCloseTo(1, 12);
            for (const { texel, weight } of around) {
                expect(texel).toBeGreaterThanOrEqual(0);
                expect(texel).toBeLessThan(IRRADIANCE_TEXELS);
                expect(weight).toBeGreaterThanOrEqual(0);
            }
        }
    });

    it('reads a smooth function back from the map at any normal, also across the map\'s edges', () => {
        // A map holding, at each texel, a function that changes steadily over the sphere.
        const towards = unit([0.3, -0.8, 0.5]);
        const stored = Array.from({ length: IRRADIANCE_TEXELS }, (_, texel) => 1 + dot(texelDirection(texel), towards));
        let largest = 0;
        for (const direction of directions) {
            const read = texelsAround(direction).reduce((total, { texel, weight }) => total + stored[texel] * weight, 0);
            largest = Math.max(largest, Math.abs(read - (1 + dot(direction, towards))));
        }
        // Measured: 0.157 of the function's range of 2, at the creases inside the map where the
        // octahedron folds, which four texels can't follow. Clamping at the edges where the map
        // should fold reads 0.317 here.
        expect(largest).toBeLessThan(0.2);
    });

    const theta = polarResolution(settings, 0);
    const bins = directionCount(settings, 0);

    it('turns uniform light into the same light at every texel, with or without gaps', () => {
      for (const frame of DIRECTION_FRAMES) {
        const everywhere = irradianceMap(Array.from({ length: bins }, () => [0.4, 0.2, 0.1] as [number, number, number]), theta, frame);
        // Light from the upper half only, as a probe on a floor has it.
        const upperHalf = irradianceMap(Array.from({ length: bins }, (_, bin) => (binDirection(bin, theta, frame)[1] > 0 ? [0.4, 0.2, 0.1] as [number, number, number] : null)), theta, frame);
        for (const map of [everywhere, upperHalf]) {
            expect(map).toHaveLength(IRRADIANCE_TEXELS);
            for (const texel of map) {
                if (texel.weight === 0) continue;
                expect(texel.light[0] / texel.weight).toBeCloseTo(0.4, 12);
                expect(texel.light[2] / texel.weight).toBeCloseTo(0.1, 12);
            }
        }
        // A texel facing straight down sees none of the upper half's light.
        const down = upperHalf.find((_, texel) => texelDirection(texel)[1] < -0.9);
        expect(down?.weight ?? 0).toBeLessThan(0.3);
        expect(irradianceMap(Array.from({ length: bins }, () => null), theta, frame).every((texel) => texel.weight === 0)).toBe(true);
      }
    });

    it('weighs light by the cosine to the normal: a sky brighter to one side', () => {
        // Light 1 + a·d from direction d. Its cosine-weighted average around a normal n is 1 + (2/3) a·n.
        const side = unit([0.6, 0.5, -0.4]);
        for (const frame of DIRECTION_FRAMES) {
            const map = irradianceMap(Array.from({ length: bins }, (_, bin) => {
                const value = 1 + dot(binDirection(bin, theta, frame), side);
                return [value, value, value] as [number, number, number];
            }), theta, frame);
            let largest = 0;
            map.forEach((texel, index) => {
                const expected = 1 + (2 / 3) * dot(texelDirection(index), side);
                largest = Math.max(largest, Math.abs(texel.light[0] / texel.weight - expected));
            });
            // 32 directions stand in for the integral: within 3% of the range.
            expect(largest, frame).toBeLessThan(0.05);
        }
    });

    const map = (value: number): IrradianceTexel[] => Array.from({ length: IRRADIANCE_TEXELS }, () => ({ light: [value * 2, value, 0], weight: 2 }));
    const camera: Vec3 = [0, 1, 0];
    const up: Vec3 = [0, 1, 0];

    it('interpolates between the probes around a surface, by distance and by rays seen', () => {
        const spacing = settings.spacing;
        // A point a quarter of the way from the probe of cell 0 to the probe of cell 1 along x. The
        // surface picks its cell from a point in front of it, so the point is given for that.
        const keyed: Vec3 = [(0.5 + 0.25) * spacing, 0.5 * spacing, 0.5 * spacing];
        const surface: Vec3 = [keyed[0], keyed[1] - spacing * 0.25, keyed[2]];
        const probes = new Map<string, ShadingProbe>([
            ['0,0,0', { raysSeen: 1, irradiance: map(1) }],
            ['1,0,0', { raysSeen: 1, irradiance: map(5) }],
        ]);
        const probeAt = (cell: Vec3) => probes.get(cell.join());
        const shaded = shade(settings, surface, up, camera, probeAt);
        expect(shaded.known).toBe(true);
        // 3/4 of the near probe and 1/4 of the far one; irradiance is pi times the average.
        expect(shaded.irradiance[0] / Math.PI).toBeCloseTo(0.75 * 1 + 0.25 * 5, 9);
        expect(shaded.irradiance[1] / Math.PI).toBeCloseTo((0.75 * 1 + 0.25 * 5) / 2, 9);
        // The far probe has seen three times the rays: it counts three times.
        probes.get('1,0,0')!.raysSeen = 3;
        expect(shade(settings, surface, up, camera, probeAt).irradiance[0] / Math.PI).toBeCloseTo((0.75 * 1 + 0.25 * 3 * 5) / (0.75 + 0.75), 9);
        // One probe alone gives its own light, whatever its distance.
        probes.delete('1,0,0');
        expect(shade(settings, surface, up, camera, probeAt).irradiance[0] / Math.PI).toBeCloseTo(1, 9);
        // No probe: nothing known.
        expect(shade(settings, surface, up, camera, () => undefined)).toEqual({ irradiance: [0, 0, 0], known: false });
    });

    it('finds the probes around the point a quarter of a cell in front of the surface', () => {
        const spacing = settings.spacing;
        // A floor a tenth of a cell above a cell face, between a layer of probes below the face
        // and one above. From the surface itself the lower layer would be nearer (0.6 to 0.4);
        // from the point in front of it, the upper one by far (0.85 to 0.15).
        const surface: Vec3 = [0.5 * spacing, 0.1 * spacing, 0.5 * spacing];
        const probeAt = (cell: Vec3): ShadingProbe | undefined => {
            if (cell[0] !== 0 || cell[2] !== 0) return undefined;
            if (cell[1] === 0) return { raysSeen: 1, irradiance: map(10) };
            return cell[1] === -1 ? { raysSeen: 1, irradiance: map(2) } : undefined;
        };
        expect(shade(settings, surface, up, camera, probeAt).irradiance[0] / Math.PI).toBeCloseTo(0.85 * 10 + 0.15 * 2, 9);
    });

    it('blends two levels of detail by their weights, and uses one alone where the other has no probe', () => {
        // Just inside the first level's edge, where the second level has started to blend in.
        const surface: Vec3 = [settings.levelDistance * 0.95, 1, 0];
        const [finer, coarser] = levelsOf(settings, surface, camera);
        expect(finer.weight).toBeGreaterThan(0);
        expect(coarser.weight).toBeGreaterThan(0);
        const light = (level: number) => ({ raysSeen: 1, irradiance: map(level === finer.level ? 2 : 10) });
        const both = shade(settings, surface, up, camera, (_, level) => light(level));
        expect(both.irradiance[0] / Math.PI).toBeCloseTo(finer.weight * 2 + coarser.weight * 10, 9);
        const finerOnly = shade(settings, surface, up, camera, (_, level) => (level === finer.level ? light(level) : undefined));
        expect(finerOnly.irradiance[0] / Math.PI).toBeCloseTo(2, 9);
        expect(finerOnly.known).toBe(true);
    });

    /** The weights the shader's table holds, read back from its text. */
    function weightsInShader(shader: string): { length: number; literals: string[] } | null {
        const table = /const IRRADIANCE_WEIGHTS = array<f32, (\d+)>\(([^)]*)\);/.exec(shader);
        return table ? { length: Number(table[1]), literals: table[2].split(', ') } : null;
    }

    it('gives the shader a table of the weights the irradiance maps use, the CPU rule\'s rounded to 32 bits', () => {
        // The default settings and one other with a table, in either frame.
        for (const [directions, directionFrame] of [[settings.directions, 'world'], [5, 'world'], [settings.directions, 'diagonal']] as const) {
            const ofSettings = resolveSplitRcSettings({ directions, directionFrame });
            const theta = polarResolution(ofSettings, 0);
            const bins = splitRcLayout(ofSettings).cascades[0].bins;
            const table = weightsInShader(splitRcShadingPassesWgsl(ofSettings));
            expect(table, `${directions} directions`).not.toBeNull();
            // One weight for each texel and each first-cascade direction.
            expect(table!.length).toBe(IRRADIANCE_TEXELS * bins);
            expect(table!.literals).toHaveLength(IRRADIANCE_TEXELS * bins);
            for (let bin = 0; bin < bins; bin++) {
                for (let texel = 0; texel < IRRADIANCE_TEXELS; texel++) {
                    const literal = Number(table!.literals[bin * IRRADIANCE_TEXELS + texel]);
                    // Exactly a 32-bit float, so no compiler rounds it, and the one nearest the CPU's weight.
                    expect(Math.fround(literal)).toBe(literal);
                    expect(literal).toBe(Math.fround(irradianceWeight(texel, bin, theta, directionFrame)));
                }
            }
        }
        expect(IRRADIANCE_TEXELS * directionCount(settings, 0)).toBe(1152);
    });

    it('weights a direction in a texel by the same number the CPU\'s irradiance map does', () => {
        const theta = polarResolution(settings, 0);
        const bins = directionCount(settings, 0);
        for (const frame of DIRECTION_FRAMES) {
            for (const bin of [0, 5, bins - 1]) {
                // One direction with light 1: each texel's sums are that direction's weight.
                const texels = irradianceMap(Array.from({ length: bins }, (_, other) => (other === bin ? [1, 1, 1] : null)), theta, frame);
                texels.forEach((texel, index) => {
                    expect(texel.weight).toBe(irradianceWeight(index, bin, theta, frame));
                    expect(texel.light).toEqual([texel.weight, texel.weight, texel.weight]);
                });
            }
        }
    });

    it('works the weights out in the shader where a table would be too large for WGSL', () => {
        for (let directions = 1; directions <= 16; directions++) {
            const ofSettings = resolveSplitRcSettings({ directions });
            const weights = IRRADIANCE_TEXELS * directionCount(ofSettings, 0);
            const shader = splitRcShadingPassesWgsl(ofSettings);
            const fits = weights <= MAX_IRRADIANCE_WEIGHT_TABLE;
            expect(irradianceWeightTable(ofSettings)?.length ?? null, `${directions} directions`).toBe(fits ? weights : null);
            expect(weightsInShader(shader) !== null, `${directions} directions`).toBe(fits);
            expect(shader.includes('splitRcBinDirection(bin, weights.theta)'), `${directions} directions`).toBe(!fits);
        }
        // The largest that fits: 5 directions along the polar axis, 50 in all.
        expect(irradianceWeightTable(resolveSplitRcSettings({ directions: 5 }))).toHaveLength(1800);
        expect(irradianceWeightTable(resolveSplitRcSettings({ directions: 6 }))).toBeNull();
    });
});

describe('Split RC second bounce (section 6, Multibounce)', () => {
    const camera: Vec3 = [0, 0, 0];
    const up: Vec3 = [0, 1, 0];

    it('puts a hit\'s probe two levels of detail coarser, as far as the levels go', () => {
        for (const distance of [0.5, 3, 5, 9, 40]) {
            const position: Vec3 = [distance, 0.3, 0];
            const own = levelOf(settings, position, camera);
            expect(secondaryLevel(settings, position, camera)).toBe(own + 2);
            const probe = secondaryProbeAt(settings, position, up, camera)!;
            expect(probe.level).toBe(own + 2);
            expect(probe.key).toBe(keyOf(surfaceCell(settings, position, up, own + 2, 0), own + 2));
        }
        // The last two levels have no level two coarser: their hits take the last level.
        const few = resolveSplitRcSettings({ levels: 4 });
        expect(secondaryLevel(few, [few.levelDistance * 1.5, 0, 0], camera)).toBe(3);
        expect(secondaryLevel(few, [few.levelDistance * 3, 0, 0], camera)).toBe(3);
        expect(secondaryLevel(few, [few.levelDistance * 7, 0, 0], camera)).toBe(3);
        // Beyond the last level there is no probe at all.
        expect(levelOf(few, [few.levelDistance * 9, 0, 0], camera)).toBe(-1);
        expect(secondaryLevel(few, [few.levelDistance * 9, 0, 0], camera)).toBe(-1);
        expect(secondaryProbeAt(few, [few.levelDistance * 9, 0, 0], up, camera)).toBeNull();
    });

    it('puts a hit\'s probe as many levels coarser as secondaryLevelsCoarser says', () => {
        for (const secondaryLevelsCoarser of [0, 1, 3]) {
            const coarser = resolveSplitRcSettings({ secondaryLevelsCoarser });
            for (const distance of [0.5, 3, 9]) {
                const position: Vec3 = [distance, 0.3, 0];
                const own = levelOf(coarser, position, camera);
                expect(secondaryLevel(coarser, position, camera)).toBe(own + secondaryLevelsCoarser);
                expect(secondaryProbeAt(coarser, position, up, camera)!.level).toBe(own + secondaryLevelsCoarser);
            }
        }
        // Still no further than the last level.
        const few = resolveSplitRcSettings({ levels: 4, secondaryLevelsCoarser: 1 });
        expect(secondaryLevel(few, [few.levelDistance * 3, 0, 0], camera)).toBe(3);
        expect(secondaryLevel(few, [few.levelDistance * 7, 0, 0], camera)).toBe(3);
        expect(() => resolveSplitRcSettings({ secondaryLevelsCoarser: -1 })).toThrow(RangeError);
        expect(() => resolveSplitRcSettings({ secondaryLevelsCoarser: 1.5 })).toThrow(RangeError);
        expect(() => resolveSplitRcSettings({ secondaryLevelsCoarser: 5 })).toThrow(RangeError);
    });

    it('keeps the storage the same whatever the bounce probes\' level and the directions\' frame: the pools are shared and fixed', () => {
        const changed = resolveSplitRcSettings({ secondaryLevelsCoarser: 1, directionFrame: 'diagonal' });
        expect(splitRcLayout(changed)).toEqual(splitRcLayout(settings));
    });

    it('sends a hit\'s ray into the hit\'s side, a different way each lane and frame', () => {
        const normal: Vec3 = [0, 0, -1];
        const seen = new Set<string>();
        for (let lane = 0; lane < 200; lane++) {
            const { origin, direction } = hitRay(settings, lane, 7, [1, 2, 3], normal, 0);
            expect(Math.hypot(...direction)).toBeCloseTo(1, 9);
            expect(dot(direction, normal)).toBeGreaterThanOrEqual(0);
            // Lifted by a twentieth of the spacing a pixel there would have: level 0's.
            expect(origin[2]).toBeCloseTo(3 - settings.spacing * 0.05, 12);
            seen.add(direction.map((value) => value.toFixed(6)).join());
        }
        expect(seen.size).toBe(200);
        expect(hitRay(settings, 5, 7, [1, 2, 3], normal, 0).direction).not.toEqual(hitRay(settings, 5, 8, [1, 2, 3], normal, 0).direction);
        // A hit two levels out is lifted four times as far.
        expect(hitRay(settings, 5, 7, [1, 2, 3], normal, 2).origin[2]).toBeCloseTo(3 - settings.spacing * 4 * 0.05, 12);
    });

    const theta = polarResolution(settings, 0);
    const bins = directionCount(settings, 0);

    it('reflects the cosine-weighted average of the light on the hit\'s side', () => {
        for (const frame of DIRECTION_FRAMES) {
            // The same light from everywhere comes back as itself, with or without gaps.
            const flat = Array.from({ length: bins }, (_, bin) => (bin % 3 === 0 ? null : ([0.4, 0.2, 0.1] as [number, number, number])));
            secondaryLight(flat, up, theta, frame).forEach((channel, index) => expect(channel).toBeCloseTo([0.4, 0.2, 0.1][index], 12));
            // Light on the far side of the surface does not count.
            const behind = Array.from({ length: bins }, (_, bin) => (binDirection(bin, theta, frame)[1] < 0 ? ([9, 9, 9] as [number, number, number]) : null));
            expect(secondaryLight(behind, up, theta, frame)).toEqual([0, 0, 0]);
            // A sky brighter to one side: 1 + a.d averages to about 1 + (2/3) a.n over the cosine lobe.
            const side: Vec3 = [0.3, 0.6, -0.2];
            const sky = Array.from({ length: bins }, (_, bin) => {
                const value = 1 + dot(binDirection(bin, theta, frame), side);
                return [value, value, value] as [number, number, number];
            });
            expect(secondaryLight(sky, up, theta, frame)[0], frame).toBeCloseTo(1 + (2 / 3) * dot(side, up), 1);
            // No light at all: black, not a division by zero.
            expect(secondaryLight(Array.from({ length: bins }, () => null), up, theta, frame)).toEqual([0, 0, 0]);
        }
    });
});

describe('Split RC probe storage read without atomics', () => {
    const atomic = splitRcProbeStorageWgsl(0);
    const read = splitRcProbeStorageWgsl(0, 'read');
    const writers = ['splitRcInsert', 'splitRcSetProbeCell', 'splitRcSetProbeBorn', 'splitRcSetProbeAlive', 'splitRcSetProbeExpiry', 'splitRcSetRaysSeen', 'splitRcKeepProbe'];

    it('declares the storage as plain words and has no atomic operation', () => {
        expect(read).toContain('splitRcStorage: array<u32>;');
        expect(read).not.toMatch(/\batomic[A-Z]\w*\(|array<atomic/);
        expect(atomic).toContain('splitRcStorage: array<atomic<u32>>;');
    });

    it('leaves out the functions that write and keeps every function that reads', () => {
        const functions = (code: string) => [...code.matchAll(/^fn (\w+)\(/gm)].map((match) => match[1]);
        expect(functions(read)).toEqual(functions(atomic).filter((name) => !writers.includes(name)));
        for (const name of writers) expect(functions(atomic)).toContain(name);
    });

    it('is enough for every pass that takes it: none calls a function that writes', () => {
        const passes = [
            splitRcShadingPassesWgsl(settings),
            splitRcMergePassWgsl(null),
            splitRcRayPassesWgsl('own-buffer'),
            splitRcRayPassesWgsl('in-lanes'),
            splitRcHitSampleRaysWgsl(),
        ];
        for (const code of passes) {
            for (const name of writers) expect(code).not.toContain(`${name}(`);
            expect(code).not.toContain('splitRcStorage');
        }
    });
});
