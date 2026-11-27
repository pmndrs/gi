import { describe, expect, it } from 'vitest';
import {
    cascadeOfDistance, cellOf, decodeKey, depositFor, EMPTY_KEY, hashKey, intervalEnds, keyOf, levelOf, levelsOf,
    parentCell, probePosition, rayLevel, surfaceCell,
} from './cells.ts';
import { binDirection, binOf, childBins, decodeDirection, encodeDirection, faceForward, parentBin, projectLine, type Vec3 } from './directions.ts';
import { linearDispatch, LINEAR_WORKGROUP_SIZE } from './dispatch.ts';
import {
    accumulateBin, accumulateRaysSeen, DEFAULT_SPLIT_RC_HISTORY, MAX_BIN_RAYS, radianceSteps, radianceToSteps, resolveSplitRcHistory,
    type BinDeposit, type BinSums,
} from './history.ts';
import { cascadeCapacity, IRRADIANCE_TEXELS, splitRcLayout } from './layout.ts';
import { rayGrid, tracedPixel } from './ray-grid.ts';
import { frameJitter, r2Point, rayPoint, unitFraction } from './sequence.ts';
import {
    DEFAULT_SPLIT_RC_SETTINGS, directionCount, intervalEnd, intervalScale, polarResolution, probeSpacing, resolveSplitRcSettings,
} from './settings.ts';
import { splitRcSettingsWgsl, wgslFloat, wgslUintArray } from './wgsl/math.ts';
import { COUNTER, COUNTER_KINDS, countersPerFrame, FRAME_BYTES, FRAME_OFFSET, PROBE_BYTES, PROBE_WORD, splitRcLayoutWgsl } from './wgsl/probes.ts';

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
    it('decodes what it encodes', () => {
        for (const direction of sphereLattice(500)) {
            const back = decodeDirection(encodeDirection(direction));
            expect(dot(back, direction)).toBeCloseTo(1, 10);
        }
    });

    it('gives every bin the same solid angle', () => {
        const theta = polarResolution(settings, 1);
        const bins = directionCount(settings, 1);
        const counts = new Array<number>(bins).fill(0);
        const samples = bins * 400;
        for (const direction of sphereLattice(samples)) counts[binOf(direction, theta)]++;
        // 400 lattice points a bin on average. Measured 398 to 402; a cube-face layout's bins differ by several times.
        expect(Math.min(...counts)).toBeGreaterThan(400 * 0.98);
        expect(Math.max(...counts)).toBeLessThan(400 * 1.02);
    });

    it('puts a bin’s centre direction back in that bin', () => {
        for (let cascade = 0; cascade < settings.cascades; cascade++) {
            const theta = polarResolution(settings, cascade);
            for (let bin = 0; bin < directionCount(settings, cascade); bin++) {
                expect(binOf(binDirection(bin, theta), theta)).toBe(bin);
            }
        }
    });

    it('splits each bin into exactly four bins of the next cascade', () => {
        for (let cascade = 0; cascade < settings.cascades - 1; cascade++) {
            const theta = polarResolution(settings, cascade);
            const seen = new Set<number>();
            for (let bin = 0; bin < directionCount(settings, cascade); bin++) {
                for (const child of childBins(bin, theta)) {
                    expect(parentBin(child, 2 * theta)).toBe(bin);
                    // The child's direction lies inside the parent's bin.
                    expect(binOf(binDirection(child, 2 * theta), theta)).toBe(bin);
                    seen.add(child);
                }
            }
            expect(seen.size).toBe(directionCount(settings, cascade + 1));
        }
    });

    it('draws rays as lines and flips them to the surface’s side', () => {
        const normal: Vec3 = [0.6, -0.8, 0];
        for (let i = 0; i < 200; i++) {
            const line = projectLine(r2Point(i));
            expect(Math.hypot(...line)).toBeCloseTo(1, 10);
            expect(line[1]).toBeGreaterThanOrEqual(-1e-12);
            expect(dot(faceForward(line, normal), normal)).toBeGreaterThanOrEqual(0);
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
        const layout = splitRcLayout(settings);
        const layoutConstants = splitRcLayoutWgsl(layout);
        expect(layoutConstants).toContain(`SPLIT_RC_TABLE_ENTRIES = ${layout.tableEntries}u;`);
        expect(layoutConstants).toContain(`SPLIT_RC_CAPACITY = ${wgslUintArray(layout.cascades.map(cascade => cascade.capacity))};`);
        expect(layoutConstants).toContain(`SPLIT_RC_SLOT_OFFSET = ${wgslUintArray(layout.cascades.map(cascade => cascade.slotOffset))};`);
    });

    it('gives every counter and record field its own place', () => {
        expect(new Set(Object.values(COUNTER)).size).toBe(COUNTER_KINDS);
        expect(countersPerFrame(splitRcLayout(resolveSplitRcSettings()))).toBe(COUNTER_KINDS * 4);
        // SplitRcProbe: a vec3i and four words, rounded up to the vec3i's 16-byte alignment.
        expect(PROBE_WORD).toEqual({ cell: 0, level: 3, born: 4, alive: 5, expiry: 6 });
        expect(PROBE_BYTES).toBe(32);
        // SplitRcFrame: a vec3f, a word in its padding, and a vec2f, rounded up to 16 bytes.
        expect(FRAME_OFFSET).toEqual({ camera: 0, frame: 12, jitter: 16 });
        expect(FRAME_BYTES).toBe(32);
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
    const steps = radianceSteps(history.maxRadiance);
    /** A frame's deposit whose radiance sums are `radianceSum` in every channel. */
    const deposit = (radianceSum: number, passed: number, rays: number): BinDeposit => ({
        radiance: [radianceSum * steps, radianceSum * steps, radianceSum * steps],
        passed,
        rays,
    });
    const nothing = deposit(0, 0, 0);

    it('stores radiance in the finest power-of-two steps whose sums fit 32 bits', () => {
        // The port's fixed numbers at its default cap.
        expect(steps).toBe(2 ** 14);
        for (const maxRadiance of [1e-3, 0.3, 1, 64, 500, 513, 1e4, 8388606]) {
            const custom = resolveSplitRcHistory({ maxRadiance });
            const perUnit = radianceSteps(maxRadiance);
            expect(Number.isInteger(Math.log2(perUnit))).toBe(true);
            // The most a frame can add to one sum: every ray at the cap.
            const largestSum = MAX_BIN_RAYS * radianceToSteps(maxRadiance, custom);
            expect(largestSum).toBeLessThanOrEqual(2 ** 32 - 1);
            // Twice as fine would no longer fit.
            expect(MAX_BIN_RAYS * maxRadiance * perUnit * 2).toBeGreaterThan(2 ** 32 - 1 - MAX_BIN_RAYS * 2);
        }
    });

    it('rounds a ray\'s radiance to the nearest step and clamps it to the cap', () => {
        expect(radianceToSteps(0, history)).toBe(0);
        expect(radianceToSteps(1, history)).toBe(steps);
        expect(radianceToSteps(0.25, history)).toBe(steps / 4);
        expect(radianceToSteps(-3, history)).toBe(0);
        expect(radianceToSteps(1e9, history)).toBe(history.maxRadiance * steps);
        // Half a step rounds up, less than half is lost.
        expect(radianceToSteps(0.5 / steps, history)).toBe(1);
        expect(radianceToSteps(0.49 / steps, history)).toBe(0);
        // The float just under half a step: in the shader's 32-bit floats, adding the half rounds up to 1.
        const justUnderHalf = (0.5 / steps) * (1 - 2 ** -24);
        expect(Math.fround(justUnderHalf)).toBe(justUnderHalf);
        expect(radianceToSteps(justUnderHalf, history)).toBe(1);
    });

    it('rejects settings the sums cannot hold', () => {
        expect(() => resolveSplitRcHistory({ decay: 1 })).toThrow(RangeError);
        expect(() => resolveSplitRcHistory({ decay: -0.1 })).toThrow(RangeError);
        expect(() => resolveSplitRcHistory({ heldRays: -1 })).toThrow(RangeError);
        expect(() => resolveSplitRcHistory({ maxRadiance: 0 })).toThrow(RangeError);
        expect(() => resolveSplitRcHistory({ maxRadiance: 1e9 })).toThrow(RangeError);
        expect(resolveSplitRcHistory({ decay: 0.94 })).toEqual({ ...history, decay: 0.94 });
    });

    it('starts a new probe from nothing, whatever its slot held', () => {
        const first = accumulateBin(null, { radiance: [3 * steps, 0, steps / 2], passed: 2, rays: 5 }, history);
        expect(first).toEqual({ radiance: [3, 0, 0.5], passed: 2, rays: 5 });
        expect(accumulateRaysSeen(null, 7, history)).toBe(7);
    });

    it('holds a direction with two rays or fewer, and shrinks one with more', () => {
        const few = accumulateBin(null, deposit(1, 1, 2), history);
        expect(accumulateBin(few, nothing, history)).toEqual(few);
        const many = accumulateBin(null, deposit(6, 1, 4), history);
        const later = accumulateBin(many, nothing, history);
        expect(later.rays).toBeCloseTo(4 * history.decay, 12);
        expect(later.passed).toBeCloseTo(history.decay, 12);
        expect(later.radiance[0]).toBeCloseTo(6 * history.decay, 12);
    });

    it('stops shrinking a direction once it is down to the held rays', () => {
        let sums: BinSums = accumulateBin(null, deposit(3, 0, 3), history);
        for (let frame = 0; frame < 200; frame++) sums = accumulateBin(sums, nothing, history);
        expect(sums.rays).toBeLessThanOrEqual(history.heldRays);
        expect(sums.rays).toBeGreaterThan(history.heldRays * history.decay);
        // The mean radiance of its rays is unchanged by the shrinking.
        expect(sums.radiance[1] / sums.rays).toBeCloseTo(1, 12);
    });

    it('settles at 1 / (1 - decay) frames of rays, with the mean of what arrives', () => {
        let sums: BinSums | null = null;
        for (let frame = 0; frame < 600; frame++) sums = accumulateBin(sums, { radiance: [6 * steps, 0, 0], passed: 1, rays: 4 }, history);
        expect(sums!.rays).toBeCloseTo(4 / (1 - history.decay), 3);
        // Three of four rays hit with radiance 2, one passed: mean radiance 1.5, transmittance 0.25.
        expect(sums!.radiance[0] / sums!.rays).toBeCloseTo(1.5, 9);
        expect(sums!.passed / sums!.rays).toBeCloseTo(0.25, 9);
    });

    it('counts no more rays in a direction than its sums can hold', () => {
        const flooded = accumulateBin(null, { radiance: [MAX_BIN_RAYS * steps, 0, 0], passed: 0, rays: 5000 }, history);
        expect(flooded.rays).toBe(MAX_BIN_RAYS);
        expect(flooded.radiance[0] / flooded.rays).toBe(1);
    });

    it('shrinks a probe\'s rays seen every frame, held or not', () => {
        let seen = accumulateRaysSeen(null, 1, history);
        seen = accumulateRaysSeen(seen, 0, history);
        expect(seen).toBeCloseTo(history.decay, 12);
        seen = accumulateRaysSeen(seen, 10, history);
        expect(seen).toBeCloseTo(history.decay ** 2 + 10, 12);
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
