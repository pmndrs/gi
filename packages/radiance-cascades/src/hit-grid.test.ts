/**
 * Split RC's hit grid (bounce source `'hit-grid'`) on the CPU: the key and
 * its normal's coarse direction, the table's insert and probe rule, the
 * capped running mean, the ageing, and the bounces it carries through its
 * own samples. `hit-grid-rule.ts` is the GPU passes' twin; the passes
 * themselves are checked on `rc-split-bounce-hit-grid`, and what the grid
 * changes for the other sources (nothing) in `bounce-source.test.ts`.
 */

import { describe, expect, it } from 'vitest';
import { KEY_OFFSET } from './cells.ts';
import type { Vec3 } from './directions.ts';
import {
    blendFrameMean,
    DEFAULT_SPLIT_RC_HIT_GRID,
    HIT_GRID_CELL_BYTES,
    HIT_GRID_CELL_WORD,
    HIT_GRID_CELL_WORDS,
    HIT_GRID_CHECKSUM_SEED,
    HIT_GRID_HEADER_WORDS,
    HIT_GRID_INDEX_SEED,
    HIT_GRID_PROBE_STEPS,
    hitGridBytes,
    hitGridCellSize,
    hitGridExpired,
    hitGridHashes,
    hitGridKeyOf,
    hitGridLevel,
    hitGridNormalBin,
    HitGridTable,
    resolveHitGridSettings,
    type HitGridKey,
    type SplitRcHitGridSettings,
} from './hit-grid-rule.ts';
import { resolveSplitRcSettings } from './settings.ts';
import { packAlbedo, unpackAlbedo } from './transport.ts';
import { splitRcHitGridLookupWgsl, splitRcHitGridUpdateWgsl } from './wgsl/hit-grid.ts';

const settings = resolveSplitRcSettings();
const grid = resolveHitGridSettings();
const CAMERA: Vec3 = [0, 1.5, 0];

const key = (position: Vec3, normal: Vec3, camera: Vec3 = CAMERA): HitGridKey => hitGridKeyOf(settings, grid, position, normal, camera);
const sameCell = (a: HitGridKey, b: HitGridKey): boolean => hitGridHashes(a).checksum === hitGridHashes(b).checksum && hitGridHashes(a).index === hitGridHashes(b).index;

/** A small table with these settings over the defaults. */
const table = (overrides: Partial<SplitRcHitGridSettings> = {}): HitGridTable => new HitGridTable(resolveHitGridSettings(overrides));

describe("Split RC's hit grid: keys", () => {
    it('sorts a normal into one of six coarse directions by its main axis and sign, the first axis on a tie', () => {
        expect(hitGridNormalBin([1, 0, 0])).toBe(0);
        expect(hitGridNormalBin([-1, 0, 0])).toBe(1);
        expect(hitGridNormalBin([0, 1, 0])).toBe(2);
        expect(hitGridNormalBin([0, -1, 0])).toBe(3);
        expect(hitGridNormalBin([0, 0, 1])).toBe(4);
        expect(hitGridNormalBin([0, 0, -1])).toBe(5);
        // Tilted a little, still its axis; exactly between two, the first.
        expect(hitGridNormalBin([0.3, 0.9, 0.1])).toBe(2);
        expect(hitGridNormalBin([Math.SQRT1_2, -Math.SQRT1_2, 0])).toBe(0);
        expect(hitGridNormalBin([0, -Math.SQRT1_2, -Math.SQRT1_2])).toBe(3);
    });

    it("sizes a cell by Split RC's level of detail of its point: the setting near the camera, doubled a level, the last level's beyond the last", () => {
        expect(hitGridLevel(settings, [1, 0, 1], CAMERA)).toBe(0);
        expect(hitGridCellSize(grid, 0)).toBe(DEFAULT_SPLIT_RC_HIT_GRID.cellSize);
        // Twice levelDistance away is level 1, four times level 2.
        expect(hitGridLevel(settings, [2 * settings.levelDistance - 0.5, 1.5, 0], CAMERA)).toBe(1);
        expect(hitGridCellSize(grid, 3)).toBe(DEFAULT_SPLIT_RC_HIT_GRID.cellSize * 8);
        // Far beyond the last level the last level's size is kept, so a far hit still has a cell.
        const far: Vec3 = [settings.levelDistance * 2 ** (settings.levels + 2), 0, 0];
        expect(hitGridLevel(settings, far, CAMERA)).toBe(settings.levels - 1);
        expect(key(far, [0, 1, 0]).level).toBe(settings.levels - 1);
    });

    it('picks the cube a quarter of a cell in front of the surface: a floor on a cube face stays in one cube', () => {
        const size = grid.cellSize;
        expect(KEY_OFFSET).toBe(0.25);
        // A floor at y = 0 lies on a cube face: without the lift, rounding would put points in the cubes on both sides.
        for (const y of [0, 1e-7, -1e-7]) expect(key([0.3, y, 0.4], [0, 1, 0]).cell[1]).toBe(0);
        // A ceiling at y = 2 facing down picks the cube below it.
        expect(key([0.3, 2, 0.4], [0, -1, 0]).cell[1]).toBe(Math.floor((2 - size * KEY_OFFSET) / size));
        // Points of one face within a cube share its cell; the next cube along is another.
        expect(sameCell(key([0.01, 0, 0.01], [0, 1, 0]), key([0.24, 0, 0.24], [0, 1, 0]))).toBe(true);
        expect(sameCell(key([0.01, 0, 0.01], [0, 1, 0]), key([0.26, 0, 0.01], [0, 1, 0]))).toBe(false);
        // What the offset cannot help: a plane three quarters of a cell past a cube face, facing up, is
        // lifted onto the next face, and rounding splits its points between the two cubes. Both cells are
        // the same surface's, so both hold its light (the file's comment); only the samples are shared out.
        const onFace = (1 + 0.75) * size;
        const cubes = new Set([onFace - 1e-6, onFace, onFace + 1e-6].map((y) => key([0.3, y, 0.4], [0, 1, 0]).cell[1]));
        expect([...cubes].sort()).toEqual([1, 2]);
    });

    it('never shares a cell between the two sides of a thin wall, nor between a floor and the wall meeting it', () => {
        // A wall 2 cm thick inside one cube: its faces point opposite ways, so their keys differ.
        const litFace = key([0.1, 1, 0.5], [-1, 0, 0]);
        const darkFace = key([0.12, 1, 0.5], [1, 0, 0]);
        expect(litFace.cell).toEqual(darkFace.cell);
        expect(litFace.bin).not.toBe(darkFace.bin);
        expect(sameCell(litFace, darkFace)).toBe(false);
        // A floor and a wall meeting at a corner, in the same cube.
        expect(sameCell(key([0.05, 0, 0.5], [0, 1, 0]), key([0, 0.05, 0.5], [1, 0, 0]))).toBe(false);
        // What a key can't tell apart: the floor on both sides of the thin wall, within one cube, faces the same way.
        expect(sameCell(key([0.05, 0, 0.5], [0, 1, 0]), key([0.2, 0, 0.5], [0, 1, 0]))).toBe(true);
    });

    it('hashes neighbouring cells, levels and directions apart: no checksum of 0, no two keys alike among 3 levels × 6 directions × 24³ cubes', () => {
        const seen = new Set<string>();
        let keys = 0;
        for (let level = 0; level < 3; level++) {
            for (let bin = 0; bin < 6; bin++) {
                for (let x = -12; x < 12; x++) {
                    for (let y = -12; y < 12; y++) {
                        for (let z = -12; z < 12; z++) {
                            const { index, checksum } = hitGridHashes({ cell: [x, y, z], level, bin });
                            expect(checksum).not.toBe(0);
                            seen.add(`${index}:${checksum}`);
                            keys += 1;
                        }
                    }
                }
            }
        }
        expect(seen.size).toBe(keys);
    });
});

describe("Split RC's hit grid: the table", () => {
    it('finds a claimed key along its walk, and adds every sample of it to the same cell', () => {
        const cells = table({ cells: 64 });
        const floor = key([0.3, 0, 0.4], [0, 1, 0]);
        expect(cells.find(floor)).toBe(-1);
        expect(cells.add(floor, [1, 2, 3], 'hit', 1)).toBe('added');
        expect(cells.add(floor, [3, 2, 1], 'hit', 1)).toBe('added');
        const slot = cells.find(floor);
        expect(slot).toBeGreaterThanOrEqual(0);
        expect(cells.walk(floor)).toContain(slot);
        expect(cells.frameCount[slot]).toBe(2);
        expect(Array.from(cells.frameSum.subarray(slot * 3, slot * 3 + 3))).toEqual([4, 4, 4]);
        expect(cells.counts.born).toBe(1);
    });

    it('drops the samples a full table has no slot for, counted, and leaves every other cell as it was', () => {
        const cells = table({ cells: 16 });
        // More keys than cells, each its own cube of the floor near the camera: the first take every slot, the rest find their walks full.
        const keys = Array.from({ length: 64 }, (_, index) => key([(index % 8) * 0.3 + 0.1, 0, Math.floor(index / 8) * 0.3 + 0.1], [0, 1, 0]));
        for (const [index, each] of keys.entries()) cells.add(each, [index, index, index], 'hit', 1);
        expect(cells.counts.born).toBe(16);
        expect(cells.counts.dropped).toBe(64 - 16);
        expect(Array.from(cells.checksums).every((checksum) => checksum !== 0)).toBe(true);
        // Each held cell has exactly its own key's one sample: no dropped sample went into another's.
        for (const [index, each] of keys.entries()) {
            const slot = cells.find(each);
            if (slot < 0) continue;
            expect(cells.frameCount[slot]).toBe(1);
            expect(cells.frameSum[slot * 3]).toBe(index);
        }
        cells.resolve(1);
        expect(cells.counts.live).toBe(16);
    });

    it('takes at most one screen sample a cell a frame, and every hit sample', () => {
        const cells = table({ cells: 64 });
        const wall = key([1, 1, 1], [1, 0, 0]);
        expect(cells.add(wall, [1, 1, 1], 'screen', 5)).toBe('added');
        expect(cells.add(wall, [9, 9, 9], 'screen', 5)).toBe('already sampled');
        expect(cells.add(wall, [2, 2, 2], 'hit', 5)).toBe('added');
        expect(cells.add(wall, [3, 3, 3], 'hit', 5)).toBe('added');
        expect(cells.frameCount[cells.find(wall)]).toBe(3);
        cells.resolve(5);
        // The next frame takes a screen sample again.
        expect(cells.add(wall, [1, 1, 1], 'screen', 6)).toBe('added');
    });

    it('finds a key behind a freed cell in its walk, and never gives it a second cell', () => {
        const cells = table({ cells: 8, maxAge: 2 });
        // Keys whose walks start at the same slot: the second sits one step behind the first.
        const keys: HitGridKey[] = [];
        for (let x = 0; keys.length < 2 && x < 10_000; x++) {
            const candidate = key([x * 0.25 + 0.1, 0, 0.1], [0, 1, 0]);
            if (keys.length === 0 || (hitGridHashes(candidate).index & 7) === (hitGridHashes(keys[0]).index & 7)) keys.push(candidate);
        }
        const [first, second] = keys;
        cells.add(first, [1, 1, 1], 'hit', 1);
        cells.add(second, [2, 2, 2], 'hit', 1);
        cells.resolve(1);
        const secondSlot = cells.find(second);
        // Only the second key is sampled on; the first ages out and leaves a hole before it.
        for (let frame = 2; frame <= 4; frame++) {
            cells.startFrame();
            cells.add(second, [2, 2, 2], 'hit', frame);
            cells.resolve(frame);
        }
        expect(cells.find(first)).toBe(-1);
        expect(cells.checksums.filter((checksum) => checksum !== 0)).toHaveLength(1);
        // The second key is still found where it was, and a sample does not claim the hole for it.
        expect(cells.find(second)).toBe(secondSlot);
        cells.add(second, [2, 2, 2], 'hit', 5);
        expect(cells.checksums.filter((checksum) => checksum !== 0)).toHaveLength(1);
        expect(cells.lookup(second)).toEqual([2, 2, 2]);
    });

    it('walks HIT_GRID_PROBE_STEPS slots, wrapping at the end of the table', () => {
        const cells = table({ cells: 16 });
        const walk = cells.walk(key([0.3, 0, 0.4], [0, 1, 0]));
        expect(walk).toHaveLength(HIT_GRID_PROBE_STEPS);
        for (let step = 1; step < walk.length; step++) expect(walk[step]).toBe((walk[step - 1] + 1) % 16);
    });
});

describe("Split RC's hit grid: the running mean and the ageing", () => {
    it('is the plain mean of every sample until it holds maxSamples, then a moving average weighing each frame count / maxSamples', () => {
        let state = { irradiance: [0, 0, 0] as [number, number, number], heldSamples: 0 };
        const values = [3, 5, 1, 7];
        for (const value of values) state = blendFrameMean(state.irradiance, state.heldSamples, [value, value, value], 1, 8);
        expect(state.irradiance[0]).toBeCloseTo(4, 12);
        expect(state.heldSamples).toBe(4);
        // Two samples in a frame weigh as two.
        state = blendFrameMean(state.irradiance, state.heldSamples, [20, 20, 20], 2, 8);
        expect(state.irradiance[0]).toBeCloseTo((3 + 5 + 1 + 7 + 20) / 6, 12);
        // At the cap the weight is the frame's share of it.
        const capped = blendFrameMean([4, 4, 4], 8, [12, 12, 12], 1, 8);
        expect(capped.heldSamples).toBe(8);
        expect(capped.irradiance[0]).toBeCloseTo(4 + (12 - 4) / 8, 12);
        // A frame with more samples than the cap replaces the mean; a frame without any leaves it.
        expect(blendFrameMean([4, 4, 4], 8, [100, 100, 100], 20, 8).irradiance[0]).toBeCloseTo(5, 12);
        expect(blendFrameMean([4, 4, 4], 8, [0, 0, 0], 0, 8)).toEqual({ irradiance: [4, 4, 4], heldSamples: 8 });
    });

    it('settles on a still scene and still follows a light change, in about maxSamples samples', () => {
        const cap = DEFAULT_SPLIT_RC_HIT_GRID.maxSamples;
        let state = { irradiance: [0, 0, 0] as [number, number, number], heldSamples: 0 };
        // A noisy still light: samples spread ±50% about 1, the same set every 4 frames.
        const noise = [0.5, 1.5, 1.2, 0.8];
        for (let frame = 0; frame < 4 * cap; frame++) state = blendFrameMean(state.irradiance, state.heldSamples, [noise[frame % 4], 0, 0], 1, cap);
        expect(Math.abs(state.irradiance[0] - 1)).toBeLessThan(0.02);
        // The light doubles: after maxSamples one-sample frames the mean has gone 1 − 1/e of the way, and after 4× nearly all.
        for (let frame = 0; frame < cap; frame++) state = blendFrameMean(state.irradiance, state.heldSamples, [2, 0, 0], 1, cap);
        expect(state.irradiance[0]).toBeGreaterThan(1 + (1 - Math.exp(-1)) - 0.05);
        for (let frame = 0; frame < 3 * cap; frame++) state = blendFrameMean(state.irradiance, state.heldSamples, [2, 0, 0], 1, cap);
        expect(state.irradiance[0]).toBeGreaterThan(1.97);
    });

    it('frees a cell maxAge frames after its last sample, not before, and the frame count may wrap', () => {
        expect(hitGridExpired(100, 100, 240)).toBe(false);
        expect(hitGridExpired(339, 100, 240)).toBe(false);
        expect(hitGridExpired(340, 100, 240)).toBe(true);
        // Frames are 32-bit on the GPU: a stamp just before the wrap is still recent just after it.
        expect(hitGridExpired(5, 0xfffffff0, 240)).toBe(false);
        const cells = table({ cells: 64, maxAge: 3 });
        const floor = key([0.3, 0, 0.4], [0, 1, 0]);
        cells.add(floor, [1, 1, 1], 'hit', 1);
        cells.resolve(1);
        for (const frame of [2, 3]) {
            cells.startFrame();
            cells.resolve(frame);
            expect(cells.lookup(floor)).toEqual([1, 1, 1]);
            expect(cells.counts.live).toBe(1);
        }
        cells.startFrame();
        cells.resolve(4);
        expect(cells.counts.freed).toBe(1);
        expect(cells.counts.live).toBe(0);
        expect(cells.lookup(floor)).toBeNull();
        // Every word of a freed cell is zero again, so the slot starts fresh for the next key.
        expect(cells.checksums.every((word) => word === 0) && cells.irradiance.every((word) => word === 0) && cells.heldSamples.every((word) => word === 0)).toBe(true);
    });

    it('knows nothing of a cell before its first resolve, so a ray there adds no light', () => {
        const cells = table({ cells: 64 });
        const floor = key([0.3, 0, 0.4], [0, 1, 0]);
        cells.add(floor, [1, 1, 1], 'hit', 1);
        expect(cells.lookup(floor)).toBeNull();
        cells.resolve(1);
        expect(cells.lookup(floor)).toEqual([1, 1, 1]);
    });
});

describe("Split RC's hit grid: bounces through its own samples", () => {
    /**
     * A closed box whose faces all glow `glow` and reflect `albedo`, with the GPU's frame order: each
     * frame every training ray's hit adds albedo / π × the grid's E there (the look-up, the
     * feedback), and π × the ray's light is a sample at its start; then the resolve. Every
     * direction from every point sees the same light, so each sample is exact for the frame's grid.
     */
    function boxFrames(frames: number, albedo: number, glow: number): number[] {
        const cells = table({ cells: 1024 });
        const faces: { position: Vec3; normal: Vec3 }[] = [
            { position: [0, 0, 0.5], normal: [0, 1, 0] },
            { position: [0.5, 2, 0.5], normal: [0, -1, 0] },
            { position: [-1.5, 1, 0], normal: [1, 0, 0] },
            { position: [1.5, 1, 0], normal: [-1, 0, 0] },
            { position: [0, 1, -1.5], normal: [0, 0, 1] },
            { position: [0, 1, 1.5], normal: [0, 0, -1] },
        ];
        const history: number[] = [];
        for (let frame = 1; frame <= frames; frame++) {
            cells.startFrame();
            for (const [index, start] of faces.entries()) {
                // The ray from this face lands on the next face; what it brings is that face's glow and its reflected grid light.
                const hit = faces[(index + 1) % faces.length];
                const known = cells.lookup(key(hit.position, hit.normal));
                const light = glow + (albedo / Math.PI) * (known?.[0] ?? 0);
                cells.add(key(start.position, start.normal), [Math.PI * light, 0, 0], 'hit', frame);
            }
            cells.resolve(frame);
            history.push(cells.lookup(key(faces[0].position, faces[0].normal))![0]);
        }
        return history;
    }

    it("converges to a glowing box's exact light, glow / (1 − albedo), from below, and never past it", () => {
        const albedo = unpackAlbedo(packAlbedo([0.5, 0.5, 0.5]))[0];
        const glow = 0.4;
        const exact = (Math.PI * glow) / (1 - albedo);
        const history = boxFrames(1200, albedo, glow);
        for (const [frame, value] of history.entries()) {
            expect(value).toBeLessThanOrEqual(exact * (1 + 1e-6));
            if (frame > 0) expect(value).toBeGreaterThanOrEqual(history[frame - 1] - 1e-6);
        }
        expect(history.at(-1)! / exact).toBeCloseTo(1, 3);
    });

    it('stays at the glow alone in a black box, and gains nothing from an albedo of 0', () => {
        expect(boxFrames(50, 0, 1).at(-1)).toBeCloseTo(Math.PI, 5);
        expect(boxFrames(50, 0.5, 0).at(-1)).toBe(0);
    });
});

describe("Split RC's hit grid: settings and the WGSL twin", () => {
    it('defaults to 2^18 cells of 40 bytes, 10 MiB, and checks every setting', () => {
        expect(DEFAULT_SPLIT_RC_HIT_GRID).toEqual({ cells: 2 ** 18, cellSize: 0.25, maxSamples: 64, maxAge: 240, screenSamples: 16384 });
        expect(HIT_GRID_CELL_BYTES).toBe(40);
        expect(Object.values(HIT_GRID_CELL_WORD).at(-1)! + 3).toBe(HIT_GRID_CELL_WORDS);
        expect(hitGridBytes(2 ** 18)).toBe(HIT_GRID_HEADER_WORDS * 4 + 2 ** 18 * 40);
        expect(hitGridBytes(2 ** 18) / 2 ** 20).toBeCloseTo(10, 3);
        expect(resolveHitGridSettings({ cells: 1024, cellSize: undefined })).toEqual({ ...DEFAULT_SPLIT_RC_HIT_GRID, cells: 1024 });
        expect(() => resolveHitGridSettings({ cells: 1000 })).toThrow(RangeError);
        expect(() => resolveHitGridSettings({ cellSize: 0 })).toThrow(RangeError);
        expect(() => resolveHitGridSettings({ maxSamples: 0.5 })).toThrow(RangeError);
        expect(() => resolveHitGridSettings({ maxAge: 1.5 })).toThrow(RangeError);
        expect(() => resolveHitGridSettings({ screenSamples: -1 })).toThrow(RangeError);
    });

    it('compiles the settings, the seeds and the record layout into the passes as the CPU has them', () => {
        const options = { grid: { ...DEFAULT_SPLIT_RC_HIT_GRID, cells: 4096, cellSize: 0.5, maxSamples: 32, maxAge: 120, screenSamples: 1000 }, countsStart: 77 };
        const lookup = splitRcHitGridLookupWgsl(options);
        const update = splitRcHitGridUpdateWgsl(options);
        for (const code of [lookup, update]) {
            expect(code).toContain('const HIT_GRID_CELLS = 4096u;');
            expect(code).toContain('const HIT_GRID_CELL_SIZE = 0.5;');
            expect(code).toContain(`const HIT_GRID_PROBE_STEPS = ${HIT_GRID_PROBE_STEPS}u;`);
            expect(code).toContain(`hitGridHashChain(${HIT_GRID_CHECKSUM_SEED >>> 0}u`);
            expect(code).toContain(`hitGridHashChain(${HIT_GRID_INDEX_SEED >>> 0}u`);
            expect(code).toContain(`const HIT_GRID_IRRADIANCE = ${HIT_GRID_CELL_WORD.irradiance}u;`);
            expect(code).toContain(`const HIT_GRID_KEY_OFFSET = ${KEY_OFFSET};`);
        }
        expect(update).toContain('const HIT_GRID_MAX_SAMPLES = 32.0;');
        expect(update).toContain('const HIT_GRID_MAX_AGE = 120u;');
        expect(update).toContain('const HIT_GRID_SCREEN_SAMPLES = 1000u;');
        // The look-up counts into the probe storage's two words, and reads the grid plainly.
        expect(lookup).toContain('const HIT_GRID_ANSWERED_WORD = 77u;');
        expect(lookup).toContain('const HIT_GRID_MISSED_WORD = 78u;');
        expect(lookup).toMatch(/var<storage, read> hitGridWords: array<u32>;/);
        expect(lookup).not.toMatch(/atomic<u32>>;/);
        // A hit adds albedo / π of the cell's irradiance; a training ray's sample is π × its light.
        expect(lookup).toContain('hit.albedo / HIT_GRID_PI * max(irradiance, vec3f(0.0))');
        expect(update).toContain('HIT_GRID_PI * max(radiance, vec3f(0.0))');
    });
});
