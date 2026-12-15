import { describe, expect, it } from 'vitest';
import { LEVEL_BIAS_FALL, LEVEL_BIAS_LEAST_RISE, levelOf, levelsOf, nextLevelBias } from './cells.ts';
import { resolveSplitRcSettings } from './settings.ts';
import { probeStorageLayout } from './wgsl/probes.ts';
import { splitRcLayout } from './layout.ts';
import type { Vec3 } from './directions.ts';

const settings = resolveSplitRcSettings({ levelDistance: 4, levels: 8 });
const camera: Vec3 = [0, 0, 0];

describe('adaptive levels of detail', () => {
    it('leaves the bias alone while the fullest pool is between roomy and nearly full', () => {
        expect(nextLevelBias(settings, 0.5, 0.75)).toBe(0.5);
        expect(nextLevelBias(settings, 0, 0.8)).toBe(0);
    });

    it('raises the bias while a pool is nearly full, more the further over it is', () => {
        expect(nextLevelBias(settings, 0, 0.9)).toBeCloseTo(Math.log2(0.9 / 0.75) / 4);
        expect(nextLevelBias(settings, 0, 0.86)).toBeCloseTo(LEVEL_BIAS_LEAST_RISE);
        // Twice the probes the pool holds: half of the octave that would quarter them.
        expect(nextLevelBias(settings, 1, 3)).toBeCloseTo(1.5);
    });

    it('lowers the bias slowly once every pool has room, and not below the settings', () => {
        expect(nextLevelBias(settings, 0.5, 0.4)).toBeCloseTo(0.5 - LEVEL_BIAS_FALL);
        expect(nextLevelBias(settings, 0.005, 0.4)).toBe(0);
    });

    it('stops a level short of the last, past which nothing has a probe', () => {
        expect(nextLevelBias(settings, settings.levels - 1.01, 10)).toBe(settings.levels - 1);
    });

    it('a bias of one octave puts every surface one level coarser', () => {
        const near: Vec3 = [3, 0, 0];
        const far: Vec3 = [13, 0, 0];
        expect(levelOf(settings, near, camera, 1)).toBe(levelOf(settings, near, camera) + 1);
        expect(levelOf(settings, far, camera, 1)).toBe(levelOf(settings, far, camera) + 1);
        expect(levelsOf(settings, far, camera, 1)[0].level).toBe(levelsOf(settings, far, camera)[0].level + 1);
    });

    it('keeps its one word of the probe storage straight after the counters', () => {
        const storage = probeStorageLayout(splitRcLayout(settings));
        expect(storage.levelBias).toEqual({ start: storage.counters.start + storage.counters.words, words: 1 });
        expect(storage.words).toBe(storage.levelBias.start + 1);
    });
});
