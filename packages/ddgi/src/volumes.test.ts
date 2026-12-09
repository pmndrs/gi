import { describe, expect, it } from 'vitest';
import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import { IRRADIANCE_10BIT_RANGE, irradianceRangeOf } from './layout.ts';
import { probeGrid, withDefaults, type DDGIVolumeSettings } from './settings.ts';
import { IDENTITY_ROTATION, latticeToWorld } from './volume-frame.ts';
import { DEFAULT_MAX_PASSES_PER_FRAME } from '@pmndrs/gi-core/platform/timing/gpu-timer';
import {
    MAX_TILE_POOL_PROBES,
    MAX_VOLUMES,
    planVolumes,
    probeDataTexelIndex,
    probeTile,
    TIMED_PASSES_PER_VOLUME,
    UnitSharer,
    VOLUME_TABLE_CPU_TEXELS,
    VOLUME_TABLE_ROW_FLOATS,
    VOLUME_TABLE_TEXEL,
    volumeEdgeCoverage,
    volumeFloorUnits,
    volumeSettingsList,
    writeVolumeAtlas,
    writeVolumeParameters,
    writeVolumeWindow,
    type PlacedVolume,
    type VolumePlan,
} from './volumes.ts';

// Two-room's volume (17 x 7 x 9 probes at 0.5 m) and a dense one inside it (13 x 12 x 13 at 0.25 m).
const COARSE = { center: [4.1, 1.4, 2.0], size: [8.4, 3.0, 4.2], spacing: 0.5 } as const;
const DENSE = { center: [2.0, 1.4, 2.0], size: [3.0, 2.75, 3.0], spacing: 0.25, priority: 1 } as const;

describe('several DDGI volumes (m3-moving.md §4.1)', () => {
    it('reads one volume as the one-element case, and a list as the volumes', () => {
        const one = withDefaults({ volume: COARSE });
        expect(volumeSettingsList(one)).toEqual([COARSE]);
        const two = withDefaults({ volumes: [COARSE, DENSE] });
        expect(volumeSettingsList(two)).toEqual([COARSE, DENSE]);
        // Hosts that read one volume see the first.
        expect(two.volume).toBe(COARSE);
        expect(() => withDefaults({ volumes: [] })).toThrow(/at least|non-empty/);
    });

    it('puts higher priority first, gives each volume its own layers and probes, and sizes the atlas for the largest footprint', () => {
        const plan = planVolumes([COARSE, DENSE], 256);
        expect(plan.volumes.map((volume) => volume.settingsIndex)).toEqual([1, 0]);
        const [dense, coarse] = plan.volumes;
        expect(dense.grid.counts).toEqual([13, 12, 13]);
        expect(coarse.grid.counts).toEqual([17, 7, 9]);
        expect(dense.layerBase).toBe(0);
        expect(coarse.layerBase).toBe(12);
        expect(dense.probeBase).toBe(0);
        expect(coarse.probeBase).toBe(13 * 12 * 13);
        expect(plan.probeCount).toBe(13 * 12 * 13 + 17 * 7 * 9);
        // Tiles across: the largest nx; layers: the sum of ny; tiles down: the largest nz.
        expect(plan.atlasCounts).toEqual([17, 19, 13]);
    });

    it('keeps the settings order between equal priorities', () => {
        const plan = planVolumes([COARSE, { ...COARSE, center: [0, 0, 0] }, DENSE], 256);
        expect(plan.volumes.map((volume) => volume.settingsIndex)).toEqual([2, 0, 1]);
    });

    it('lays one volume out exactly as before volumes: layer base 0, the atlas its own grid', () => {
        const plan = planVolumes([COARSE], 256);
        expect(plan.volumes[0].layerBase).toBe(0);
        expect(plan.atlasCounts).toEqual(plan.volumes[0].grid.counts);
    });

    it('refuses more than 8 volumes, and more array layers than the device has', () => {
        expect(() => planVolumes(Array.from({ length: MAX_VOLUMES + 1 }, () => COARSE), 256)).toThrow(/at most 8/);
        expect(() => planVolumes([COARSE, DENSE], 18)).toThrow(GILimitError);
        expect(() => planVolumes([COARSE, DENSE], 18)).toThrow(/maxTextureArrayLayers = 19/);
    });

    it('writes a volume-table row as the four sampling vec4s, with the layer base and the shared atlas size', () => {
        const plan = planVolumes([COARSE, DENSE], 256);
        const row = new Float32Array(VOLUME_TABLE_ROW_FLOATS);
        writeVolumeParameters(row, 0, plan.volumes[1], plan, { irradiance: 6, distance: 14 }, { normal: 0.05, view: 0.04 });
        const coarse = plan.volumes[1].grid;
        expect([...row.subarray(0, 4)]).toEqual([...coarse.origin, 0.05].map(Math.fround));
        expect([...row.subarray(4, 8)]).toEqual([...coarse.spacing, 0.04].map(Math.fround));
        expect([...row.subarray(8, 12)]).toEqual([17, 7, 9, 12]);
        expect([...row.subarray(12, 16)]).toEqual([6, 14, 17, 13]);
    });

    it('writes the window with the irradiance range (DV-05) in its w, the fade with the weight-floors flag (DV-06) in its w, and the valid extent', () => {
        const row = new Float32Array(VOLUME_TABLE_ROW_FLOATS);
        const extent = { min: [0, 1, 2], max: [16, 6, 8] } as const;
        writeVolumeWindow(row, 0, [3, 0, -2], [0.5, 0.5, 0.5], extent, true, 0, IDENTITY_ROTATION);
        const texel = (index: number): number[] => [...row.subarray(index * 4, index * 4 + 4)];
        expect(texel(VOLUME_TABLE_TEXEL.window)).toEqual([3, 0, -2, 0]);
        expect(texel(VOLUME_TABLE_TEXEL.fade)).toEqual([0.5, 0.5, 0.5, 1]);
        expect(texel(VOLUME_TABLE_TEXEL.rotation)).toEqual([0, 0, 0, 1]);
        expect(texel(VOLUME_TABLE_TEXEL.validMin)).toEqual([0, 1, 2, 0]);
        expect(texel(VOLUME_TABLE_TEXEL.validMax)).toEqual([16, 6, 8, 0]);
        writeVolumeWindow(row, 0, [3, 0, -2], [0.5, 0.5, 0.5], extent, false, irradianceRangeOf('rgb10a2unorm'), [0, Math.SQRT1_2, 0, Math.SQRT1_2]);
        expect(texel(VOLUME_TABLE_TEXEL.fade)).toEqual([0.5, 0.5, 0.5, 0]);
        expect(texel(VOLUME_TABLE_TEXEL.window)).toEqual([3, 0, -2, IRRADIANCE_10BIT_RANGE]);
        expect(texel(VOLUME_TABLE_TEXEL.rotation)).toEqual([0, Math.SQRT1_2, 0, Math.SQRT1_2].map(Math.fround));
        // The rotation is a CPU texel; only the valid extent after it is the GPU's (ddgi/scroll writes it).
        expect(VOLUME_TABLE_TEXEL.rotation).toBeLessThan(VOLUME_TABLE_TEXEL.validMin);
    });

    it('fades a turned volume along its own axes (DV-09)', () => {
        const turn = 30 * (Math.PI / 180);
        const rotation = [0, Math.sin(turn / 2), 0, Math.cos(turn / 2)] as const;
        const turned = probeGrid({ ...DENSE, rotation });
        const straight = probeGrid(DENSE);
        // The same point of each box, in its own lattice units, has the same coverage: inside, at the fade's middle, and past it.
        for (const lattice of [
            [6, 5, 6],
            [12 + 0.75, 5, 6],
            [6, 5, -1.5],
            [13.5, 5, 6],
        ] as const) {
            expect(volumeEdgeCoverage(turned, latticeToWorld(turned, lattice))).toBeCloseTo(volumeEdgeCoverage(straight, latticeToWorld(straight, lattice)), 6);
        }
        expect(volumeEdgeCoverage(turned, latticeToWorld(turned, [12 + 0.75, 5, 6]))).toBeCloseTo(0.5, 5);
    });

    it('shares a frame’s probe updates in proportion to the volumes’ probes, each frame adding up to the hand-out', () => {
        expect(new UnitSharer([3000, 1000]).share(100)).toEqual([75, 25]);
        const shares = new UnitSharer([2028, 1071]).share(101);
        expect(shares.reduce((sum, share) => sum + share, 0)).toBe(101);
        expect(shares[0]).toBeGreaterThan(shares[1]);
        expect(new UnitSharer([10, 10]).share(0)).toEqual([0, 0]);
        expect(new UnitSharer([10, 10]).share(Number.POSITIVE_INFINITY)).toEqual([Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY]);
    });

    it('never starves a small volume beside a big one: its fraction carries over frames (the T3.5 review cases)', () => {
        for (const [units, counts] of [
            [154, [20000, 125]],
            [30, [4840, 125]],
        ] as const) {
            const sharer = new UnitSharer(counts);
            const frames = 1000;
            const given = [0, 0];
            for (let frame = 0; frame < frames; frame++) {
                const shares = sharer.share(units);
                expect(shares[0] + shares[1]).toBe(units);
                given[0] += shares[0];
                given[1] += shares[1];
            }
            // Over the frames each volume gets its exact share, within one probe.
            const exactSmall = (frames * units * counts[1]) / (counts[0] + counts[1]);
            expect(given[1]).toBeGreaterThan(0);
            expect(Math.abs(given[1] - exactSmall)).toBeLessThanOrEqual(1);
            expect(given[0] + given[1]).toBe(frames * units);
        }
    });

    it('adds up to the hand-out over a long run with changing hand-outs and three volumes', () => {
        const counts = [19425, 2700, 64];
        const sharer = new UnitSharer(counts);
        const total = counts.reduce((sum, count) => sum + count, 0);
        const given = [0, 0, 0];
        let handedOut = 0;
        for (let frame = 0; frame < 5000; frame++) {
            const units = 40 + ((frame * 37) % 300);
            const shares = sharer.share(units);
            expect(shares.reduce((sum, share) => sum + share, 0)).toBe(units);
            shares.forEach((share, index) => (given[index] += share));
            handedOut += units;
        }
        expect(given.reduce((sum, share) => sum + share, 0)).toBe(handedOut);
        counts.forEach((count, index) => expect(Math.abs(given[index] - (handedOut * count) / total)).toBeLessThanOrEqual(1));
    });

    it('gives every volume its own floor: a sweep within 4 s and never 0 probes a frame', () => {
        const rate = { framesPerSecond: 60, calibratedUnits: 154 };
        const small = volumeFloorUnits('auto', { probeCount: 125, maxProbesPerFrame: 125 }, 20125, rate);
        expect(small).toBeGreaterThanOrEqual(1);
        // 125 probes at 1 a frame: swept in 125 frames, about 2 s at 60 Hz.
        expect(Math.ceil(125 / small) / 60).toBeLessThanOrEqual(4);
        const big = volumeFloorUnits('auto', { probeCount: 20000, maxProbesPerFrame: 4096 }, 20125, rate);
        expect(Math.ceil(20000 / big) / 60).toBeLessThanOrEqual(4);
        // An explicit floor is shared by probe count (rounded up, never 0); 0 switches it off.
        expect(volumeFloorUnits(30, { probeCount: 125, maxProbesPerFrame: 125 }, 4965, rate)).toBe(1);
        expect(volumeFloorUnits(0, { probeCount: 125, maxProbesPerFrame: 125 }, 4965, rate)).toBe(0);
    });

    it('fades a volume out over the half spacing past its margin', () => {
        const [dense] = planVolumes([DENSE], 256).volumes;
        const lastX = dense.grid.origin[0] + (dense.grid.counts[0] - 1) * dense.grid.spacing[0];
        const at = (x: number): number => volumeEdgeCoverage(dense.grid, [x, 1.4, 2.0]);
        expect(at(2.0)).toBe(1);
        // Full out to half a spacing past the last probe, then a straight fade over the next half spacing.
        expect(at(lastX + 0.5 * 0.25)).toBe(1);
        expect(at(lastX + 0.75 * 0.25)).toBeCloseTo(0.5, 6);
        expect(at(lastX + 0.25)).toBe(0);
        expect(at(lastX + 1)).toBe(0);
    });

    it('fits every volume’s passes in the GPU timer’s frame, with room for the platform’s and extra direct rounds', () => {
        // The platform's own timed passes in a frame: top-level refit, light grid, sky bake, mesh packing; 8 is generous.
        const platformPasses = 8;
        expect(MAX_VOLUMES * TIMED_PASSES_PER_VOLUME + platformPasses).toBeLessThanOrEqual(DEFAULT_MAX_PASSES_PER_FRAME);
    });

    it('hands one volume the hand-out exactly as it came', () => {
        const sharer = new UnitSharer([1071]);
        expect(sharer.share(100.7)).toEqual([100.7]);
        expect(sharer.share(Number.POSITIVE_INFINITY)).toEqual([Number.POSITIVE_INFINITY]);
    });
});

/** A volume with exactly these probe counts (n probes span n − 1 spacings of 1 m), and a priority. */
function volumeWithCounts(counts: readonly [number, number, number], priority = 0): DDGIVolumeSettings {
    return { center: [0, 0, 0], size: [counts[0] - 1, counts[1] - 1, counts[2] - 1], spacing: 1, priority };
}

/**
 * The setups of the packing proposal (docs/internal/design/ddgi-atlas-packing.md,
 * "Measured padding"), by probe counts, highest priority first: the name,
 * the volumes, and the padding slots with a layer per row and with the tile
 * pool. (The saved-bake setup's pool padding isn't in the proposal; 61 is
 * 9 layers of 153 tiles less 1,316 probes.)
 */
const PACKING_CASES: readonly (readonly [string, readonly (readonly [number, number, number])[], number, number])[] = [
    ['X3 Sponza alone', [[37, 21, 25]], 0, 0],
    ['X3 Sponza + curtains (shipped)', [[72, 14, 35], [37, 21, 25]], 33_495, 735],
    ['X3 Sponza + curtains at 0.25 m everywhere', [[72, 27, 35], [37, 21, 25]], 33_495, 735],
    ['X2 default', [[32, 8, 32], [25, 5, 25]], 1_995, 971],
    ['X2, 3.5 m and 1.5 m windows', [[32, 8, 32], [32, 8, 32], [25, 5, 25]], 1_995, 971],
    ['X2, town at 4 m', [[32, 8, 32], [49, 9, 49]], 11_016, 1_412],
    ['X2, town at 12 m + 1 m window', [[32, 8, 32], [17, 3, 17]], 2_205, 157],
    ['ddgi-camera-volume (Bistro)', [[32, 12, 32], [44, 14, 47]], 12_528, 120],
    ['ddgi-volumes, walls in the band', [[15, 12, 15], [17, 7, 9]], 1_074, 54],
    ['ddgi-volumes, band across the room', [[9, 12, 15], [17, 7, 9]], 2_154, 114],
    ['ddgi-saved-bake', [[7, 5, 7], [17, 7, 9]], 520, 61],
    ['ddgi-wake-air-probes (Cornell in two halves)', [[8, 12, 12], [8, 12, 12]], 0, 0],
];

/** The volume settings of a case: the first listed gets the highest priority. */
function caseVolumes(counts: readonly (readonly [number, number, number])[]): DDGIVolumeSettings[] {
    return counts.map((volumeCounts, index) => volumeWithCounts(volumeCounts, counts.length - index));
}

/** Every probe of every volume, as (volume, slot). */
function* everyProbe(plan: VolumePlan): Generator<[PlacedVolume, [number, number, number]]> {
    for (const volume of plan.volumes) {
        const [nx, ny, nz] = volume.grid.counts;
        for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++) yield [volume, [x, y, z]];
    }
}

/** Tile slots in a plan's atlas. */
function atlasSlots(plan: VolumePlan): number {
    return plan.atlasCounts[0] * plan.atlasCounts[1] * plan.atlasCounts[2];
}

describe('the tile pool (DDGISettings.atlasPacking, docs/internal/design/ddgi-atlas-packing.md option 2)', () => {
    for (const [name, counts, rowPadding, poolPadding] of PACKING_CASES) {
        it(`${name}: pads ${rowPadding} slots with a layer per row and ${poolPadding} as a pool, under one layer`, () => {
            const rows = planVolumes(caseVolumes(counts), 256, 'layer-per-row');
            const pool = planVolumes(caseVolumes(counts), 256, 'tile-pool');
            expect(atlasSlots(rows) - rows.probeCount).toBe(rowPadding);
            expect(atlasSlots(pool) - pool.probeCount).toBe(poolPadding);
            // The same layer size; only the last layer can be partly empty, and there are never more layers.
            expect([pool.atlasCounts[0], pool.atlasCounts[2]]).toEqual([rows.atlasCounts[0], rows.atlasCounts[2]]);
            expect(poolPadding).toBeLessThan(pool.atlasCounts[0] * pool.atlasCounts[2]);
            expect(pool.atlasCounts[1]).toBeLessThanOrEqual(rows.atlasCounts[1]);
        });
    }

    it('is a layer per row exactly for one volume and for volumes of one footprint: every probe keeps its tile', () => {
        for (const settings of [[COARSE], [DENSE], caseVolumes([[8, 12, 12], [8, 12, 12]]), caseVolumes([[37, 21, 25]])]) {
            const rows = planVolumes(settings, 256, 'layer-per-row');
            const pool = planVolumes(settings, 256, 'tile-pool');
            expect(pool.atlasCounts).toEqual(rows.atlasCounts);
            expect(pool.volumes.map((volume) => volume.layerBase)).toEqual(rows.volumes.map((volume) => volume.layerBase));
            for (const [volume, slot] of everyProbe(pool)) {
                const index = pool.volumes.indexOf(volume);
                expect(probeTile(pool, volume, slot)).toEqual(probeTile(rows, rows.volumes[index], slot));
            }
        }
    });

    it('gives probe i of the technique-wide numbering tile slot i, layer by layer and row by row (against a brute-force count)', () => {
        for (const [, counts] of PACKING_CASES.filter(([name]) => /ddgi-volumes|saved-bake|X2 default/.test(name))) {
            const pool = planVolumes(caseVolumes(counts), 256, 'tile-pool');
            const [tilesAcross, layers, tilesDown] = pool.atlasCounts;
            // Brute force: walk the volumes' probes in index order (x fastest, then z, then y) and hand out the slots in order.
            let next = 0;
            const taken = new Set<number>();
            for (const volume of pool.volumes) {
                const [nx, ny, nz] = volume.grid.counts;
                expect(volume.probeBase).toBe(next);
                for (let y = 0; y < ny; y++) {
                    for (let z = 0; z < nz; z++) {
                        for (let x = 0; x < nx; x++) {
                            const expected = { x: next % tilesAcross, z: Math.floor(next / tilesAcross) % tilesDown, layer: Math.floor(next / (tilesAcross * tilesDown)) };
                            const tile = probeTile(pool, volume, [x, y, z]);
                            expect(tile).toEqual(expected);
                            expect(tile.layer).toBeLessThan(layers);
                            taken.add((tile.layer * tilesDown + tile.z) * tilesAcross + tile.x);
                            expect(probeDataTexelIndex(pool, volume, [x, y, z])).toBe(next);
                            next++;
                        }
                    }
                }
            }
            expect(taken.size).toBe(pool.probeCount);
        }
    });

    it('starts each volume in the layer of its first probe, and lets a nested volume use fewer layers than a layer per row', () => {
        const curtains = caseVolumes([[72, 14, 35], [37, 21, 25]]);
        const pool = planVolumes(curtains, 256, 'tile-pool');
        expect(pool.volumes.map((volume) => volume.probeBase)).toEqual([0, 72 * 14 * 35]);
        expect(pool.volumes.map((volume) => volume.layerBase)).toEqual([0, 14]);
        expect(pool.atlasCounts).toEqual([72, 22, 35]);
        expect(planVolumes(curtains, 256, 'layer-per-row').atlasCounts).toEqual([72, 35, 35]);
        // 22 layers fit a device that a layer per row (35) is too big for.
        expect(() => planVolumes(curtains, 30, 'layer-per-row')).toThrow(GILimitError);
        expect(planVolumes(curtains, 30, 'tile-pool').atlasCounts[1]).toBe(22);
    });

    it('refuses more than 2^20 probes, where the float division could round wrong (MAX_TILE_POOL_PROBES)', () => {
        // 1,048,576 probes fit; one plane more doesn't. A layer per row has no such limit.
        expect(planVolumes([volumeWithCounts([128, 64, 128])], 2048, 'tile-pool').probeCount).toBe(MAX_TILE_POOL_PROBES);
        const past = [volumeWithCounts([128, 65, 128])];
        expect(() => planVolumes(past, 2048, 'tile-pool')).toThrow(/at most 1048576 probes/);
        expect(planVolumes(past, 2048, 'layer-per-row').probeCount).toBe(128 * 65 * 128);
    });

    it("writes the packing texel: x 1 for the tile pool, y the volume's first probe", () => {
        const row = new Float32Array(VOLUME_TABLE_ROW_FLOATS);
        const texel = (): number[] => [...row.subarray(VOLUME_TABLE_TEXEL.atlas * 4, VOLUME_TABLE_TEXEL.atlas * 4 + 4)];
        const pool = planVolumes([COARSE, DENSE], 256, 'tile-pool');
        writeVolumeAtlas(row, 0, pool.volumes[1], pool);
        expect(texel()).toEqual([1, 13 * 12 * 13, 0, 0]);
        const rows = planVolumes([COARSE, DENSE], 256);
        writeVolumeAtlas(row, 0, rows.volumes[1], rows);
        expect(texel()).toEqual([0, 13 * 12 * 13, 0, 0]);
        // A CPU texel, before the valid extent the GPU writes.
        expect(VOLUME_TABLE_TEXEL.atlas).toBeLessThan(VOLUME_TABLE_CPU_TEXELS);
    });
});

/**
 * The WGSL lookup's division (`ddgiExactQuotient`, wgsl/sample.ts):
 * `trunc((value + 0.5) / divisor)` in 32-bit floats. WGSL lets a float
 * division be off by 2.5 units in the last place, so this moves each
 * quotient that far up and down and checks that truncation still gives the
 * exact quotient, for every value under 2^20 and the divisors the proposal's
 * setups use (a layer's tiles, and a layer's tiles across).
 */
describe("the tile lookup's float division", () => {
    /** The quotient as f32 division gives it, moved by `ulps` units in the last place, truncated. */
    function floatQuotient(value: number, divisor: number, ulps: number): number {
        const rounded = Math.fround(Math.fround(value + 0.5) / Math.fround(divisor));
        const ulp = 2 ** (Math.floor(Math.log2(rounded)) - 23);
        return Math.trunc(rounded + ulps * ulp);
    }

    it('truncates to the exact quotient for every value under 2^20, even 2.5 ulps off', () => {
        const divisors = new Set<number>();
        for (const [, counts] of PACKING_CASES) {
            const across = Math.max(...counts.map((volumeCounts) => volumeCounts[0]));
            const down = Math.max(...counts.map((volumeCounts) => volumeCounts[2]));
            divisors.add(across).add(across * down);
        }
        for (const divisor of divisors) {
            for (let value = 0; value < MAX_TILE_POOL_PROBES; value++) {
                const exact = Math.floor(value / divisor);
                if (floatQuotient(value, divisor, 2.5) !== exact || floatQuotient(value, divisor, -2.5) !== exact) {
                    throw new Error(`${value} / ${divisor}: the float quotient isn't ${exact}`);
                }
            }
        }
    });
});
