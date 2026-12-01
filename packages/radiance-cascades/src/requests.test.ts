import { describe, expect, it } from 'vitest';
import { decodeKey, EMPTY_KEY, keyOf, levelsOf, surfaceCell } from './cells.ts';
import type { Vec3 } from './directions.ts';
import { splitRcLayout } from './layout.ts';
import { keysToInsert, NO_REQUESTS, pixelRequests, rowInserts, type PixelRequests, type PixelSurface } from './requests.ts';
import { resolveSplitRcSettings } from './settings.ts';
import { splitRcProbePassesWgsl } from './wgsl/probes.ts';

/** Levels 1 m, 2 m, 4 m ... from the camera, blended over the last quarter octave of each, 12.5 cm cells. */
const settings = resolveSplitRcSettings({ spacing: 0.125, levelDistance: 1, levels: 5, blendingRadius: 1.25 });
// Just above the floor, so a floor point's Chebyshev distance is how far along x it is.
const camera: Vec3 = [0.5, 0.25, -0.25];
const up: Vec3 = [0, 1, 0];

/** A floor point `distance` from the camera along x, which is its Chebyshev distance: the other axes differ less. */
const floorAt = (distance: number): NonNullable<PixelSurface> => ({ position: [camera[0] + distance, 0.01, camera[2] + 0.05], normal: up });

/** A key of a made-up cell in a level of detail: the tests of the skip need only keys that differ. */
const key = (cellX: number, level: number): number => keyOf([cellX, 0, 0], level);

/** Every key a row's pixels request, and every key they insert. */
const requestedIn = (row: readonly PixelRequests[]): Set<number> => new Set(row.flat().filter((requested) => requested !== EMPTY_KEY));
const insertedIn = (inserts: readonly number[][]): Set<number> => new Set(inserts.flat());

/** A small repeatable random generator (mulberry32). */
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

describe('Split RC pixel requests (Algorithm 1, lines 2-4)', () => {
    it('requests nothing for the background', () => {
        expect(pixelRequests(settings, null, camera)).toEqual(NO_REQUESTS);
    });

    it('requests the surface cell of each level a pixel uses, at that level\'s index, and nothing for a level it does not use', () => {
        const near = floorAt(0.5);
        const nearLevels = levelsOf(settings, near.position, camera);
        expect(nearLevels.map(({ weight }) => weight > 0)).toEqual([true, false]);
        expect(pixelRequests(settings, near, camera)).toEqual([keyOf(surfaceCell(settings, near.position, up, 0, 0), 0), EMPTY_KEY]);

        // 1.9 m is within the blend at the far edge of level 1: levels 1 and 2.
        const blended = floorAt(1.9);
        expect(levelsOf(settings, blended.position, camera).map(({ level, weight }) => [level, weight > 0])).toEqual([[1, true], [2, true]]);
        expect(pixelRequests(settings, blended, camera)).toEqual([
            keyOf(surfaceCell(settings, blended.position, up, 1, 0), 1),
            keyOf(surfaceCell(settings, blended.position, up, 2, 0), 2),
        ]);

        // Exactly on level 1's far edge its weight is 0: only level 2, at the second index.
        const edge = floorAt(2);
        expect(levelsOf(settings, edge.position, camera)[0].weight).toBe(0);
        expect(pixelRequests(settings, edge, camera)).toEqual([EMPTY_KEY, keyOf(surfaceCell(settings, edge.position, up, 2, 0), 2)]);
    });
});

describe('Split RC skipping a request the left neighbour makes too', () => {
    const a = key(1, 0);
    const b = key(2, 0);

    it('inserts a key once a run of pixels that request it, at the run\'s first pixel', () => {
        const row: PixelRequests[] = [[a, EMPTY_KEY], [a, EMPTY_KEY], [a, EMPTY_KEY], [b, EMPTY_KEY], [b, EMPTY_KEY], [a, EMPTY_KEY]];
        expect(rowInserts(row, true)).toEqual([[a], [], [], [b], [], [a]]);
    });

    it('inserts at a row\'s first pixel, whatever the row before ends with', () => {
        const rows: PixelRequests[][] = [
            [[a, EMPTY_KEY], [a, EMPTY_KEY]],
            [[a, EMPTY_KEY], [a, EMPTY_KEY]],
        ];
        expect(rows.map((row) => rowInserts(row, true))).toEqual([[[a], []], [[a], []]]);
        expect(keysToInsert([a, b], NO_REQUESTS)).toEqual([a, b]);
    });

    it('inserts again after a background pixel inside a run', () => {
        const row: PixelRequests[] = [[a, EMPTY_KEY], [a, EMPTY_KEY], NO_REQUESTS, [a, EMPTY_KEY], [a, EMPTY_KEY]];
        expect(rowInserts(row, true)).toEqual([[a], [], [], [a], []]);
        // A row that starts with the background inserts at its first surface.
        expect(rowInserts([NO_REQUESTS, [a, EMPTY_KEY]], true)).toEqual([[], [a]]);
    });

    it('compares each key with both of the neighbour\'s levels', () => {
        const level1 = key(5, 1);
        const level2 = key(2, 2);
        const level3 = key(1, 3);
        // Two levels beside one: only the level the neighbour does not use is inserted.
        expect(keysToInsert([level1, level2], [level1, EMPTY_KEY])).toEqual([level2]);
        // One level beside two that include it: nothing to insert.
        expect(keysToInsert([level1, EMPTY_KEY], [level1, level2])).toEqual([]);
        // Levels 2 and 3 beside levels 1 and 2: level 2 is first here and second there, and still skipped.
        expect(keysToInsert([level2, level3], [level1, level2])).toEqual([level3]);
        // On a level's edge the finer level is unused: the coarser one alone, at the second index.
        expect(keysToInsert([EMPTY_KEY, level2], [level1, level2])).toEqual([]);
        expect(keysToInsert([EMPTY_KEY, level2], [level2, level3])).toEqual([]);
        // Another cell in the same level is another key.
        expect(keysToInsert([key(6, 1), level2], [level1, level2])).toEqual([key(6, 1)]);
        // An unused level never matches the neighbour's unused level: there is nothing to insert for it.
        expect(keysToInsert([level1, EMPTY_KEY], [key(6, 1), EMPTY_KEY])).toEqual([level1]);
    });

    it('inserts every request with the skip off', () => {
        const row: PixelRequests[] = [[a, EMPTY_KEY], [a, b], NO_REQUESTS, [EMPTY_KEY, b], [a, EMPTY_KEY]];
        expect(rowInserts(row, false)).toEqual([[a], [a, b], [], [b], [a]]);
    });

    it('inserts the same keys over a row as without the skip, for random rows', () => {
        const random = seededRandom(143);
        const pick = <T>(choices: readonly T[]): T => choices[Math.floor(random() * choices.length)];
        // Few cells and levels, so runs of equal keys are long and keys recur after a gap.
        const keys = [key(0, 0), key(1, 0), key(0, 1), key(1, 1), key(0, 2)];
        let saved = 0;
        let requested = 0;
        for (let trial = 0; trial < 500; trial++) {
            const row: PixelRequests[] = [];
            let current: PixelRequests = [pick(keys), EMPTY_KEY];
            const width = 1 + Math.floor(random() * 40);
            for (let x = 0; x < width; x++) {
                // Mostly the same as the pixel before, as on a screen; sometimes a new pair of keys, an unused level, or the background.
                const roll = random();
                if (roll < 0.1) current = NO_REQUESTS;
                else if (roll < 0.2) current = [pick(keys), EMPTY_KEY];
                else if (roll < 0.3) current = [EMPTY_KEY, pick(keys)];
                else if (roll < 0.4) current = [pick(keys), pick(keys.filter((other) => other !== current[0]))];
                else if (roll < 0.45) current = [current[1], current[0]];
                row.push(current);
            }
            const withSkip = rowInserts(row, true);
            const without = rowInserts(row, false);
            expect(insertedIn(withSkip)).toEqual(requestedIn(row));
            expect(insertedIn(without)).toEqual(requestedIn(row));
            // A pixel inserts only keys it requests.
            withSkip.forEach((inserted, x) => expect(inserted.every((insertedKey) => row[x].includes(insertedKey))).toBe(true));
            saved += without.flat().length - withSkip.flat().length;
            requested += without.flat().length;
        }
        expect(saved).toBeGreaterThan(requested / 3);
    });

    it('inserts the same keys over a row of real surfaces across cells and levels, and far fewer of them', () => {
        // A floor row from 0.2 m to 7 m, a pixel every 1.5 cm: it crosses cells, blends and level edges.
        const row = Array.from({ length: 450 }, (_, x) => pixelRequests(settings, floorAt(0.2 + x * 0.015), camera));
        const levelsUsed = new Set(row.flatMap((requests) => requests.filter((requested) => requested !== EMPTY_KEY).map((requested) => decodeKey(settings, requested, camera, 0).level)));
        expect(levelsUsed.size).toBeGreaterThanOrEqual(3);
        expect(row.some(([first, second]) => first !== EMPTY_KEY && second !== EMPTY_KEY)).toBe(true);
        const withSkip = rowInserts(row, true);
        expect(insertedIn(withSkip)).toEqual(requestedIn(row));
        expect(withSkip.flat().length).toBe(requestedIn(row).size);
        expect(withSkip.flat().length).toBeLessThan(rowInserts(row, false).flat().length / 4);
    });

    it('compiles the choice into the probe passes as a constant', () => {
        const layout = splitRcLayout(settings);
        expect(splitRcProbePassesWgsl(layout, { skipRepeatedRequests: true })).toContain('const SKIP_REPEATED_REQUESTS = true;');
        expect(splitRcProbePassesWgsl(layout, { skipRepeatedRequests: false })).toContain('const SKIP_REPEATED_REQUESTS = false;');
    });
});
