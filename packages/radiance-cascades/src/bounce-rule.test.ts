/**
 * What a ray's hit reads for its bounced light (`hitLight()` in
 * `bounce-rule.ts`): its second-bounce probe, and with
 * `bounceFromScreenProbes` the screen's probes where it has none
 * (pmndrs/gi#157). The GPU's version is checked on rc-split-technique's
 * reflecting box seen from above.
 */

import { describe, expect, it } from 'vitest';
import { hitLight, screenProbesAt, secondaryProbeAt } from './bounce-rule.ts';
import { levelsOf } from './cells.ts';
import type { Vec3 } from './directions.ts';
import type { Merged } from './merge-rule.ts';
import { directionCount, resolveSplitRcSettings } from './settings.ts';

const CAMERA: Vec3 = [0, 0, 0];
const UP: Vec3 = [0, 1, 0];

/** A probe whose every direction holds the same light. */
function uniformProbe(settings: ReturnType<typeof resolveSplitRcSettings>, light: number): Merged[] {
    return Array.from({ length: directionCount(settings, 0) }, () => [light, light, light] as unknown as Merged);
}

describe("Split RC: a hit's bounced light", () => {
    const paper = resolveSplitRcSettings({ spacing: 0.1, levelDistance: 4 });
    const fromScreen = resolveSplitRcSettings({ spacing: 0.1, levelDistance: 4, bounceFromScreenProbes: true });
    // 5 m out: past the first level's 4 m, where a pixel blends two levels or uses one.
    const point: Vec3 = [5, 0, 0.3];

    it('is off by default, as the paper has it', () => {
        expect(paper.bounceFromScreenProbes).toBe(false);
    });

    it("reads the second-bounce probe where there is one, whatever the screen's probes hold", () => {
        const own = secondaryProbeAt(fromScreen, point, UP, CAMERA);
        expect(own).not.toBeNull();
        const mergedOf = (key: number) => uniformProbe(fromScreen, key === own!.key ? 2 : 7);
        expect(hitLight(fromScreen, point, UP, CAMERA, mergedOf)[0]).toBeCloseTo(2, 6);
        expect(hitLight(paper, point, UP, CAMERA, mergedOf)[0]).toBeCloseTo(2, 6);
    });

    it("without one reads nothing as the paper has it, and the screen's probes with the setting", () => {
        const own = secondaryProbeAt(fromScreen, point, UP, CAMERA)!;
        const screen = screenProbesAt(fromScreen, point, UP, CAMERA);
        expect(screen.length).toBeGreaterThan(0);
        // The screen's probes are in finer levels than the second-bounce probe: other keys.
        for (const probe of screen) expect(probe.key).not.toBe(own.key);
        const mergedOf = (key: number) => (key === own.key ? null : uniformProbe(fromScreen, 3));
        expect(hitLight(paper, point, UP, CAMERA, mergedOf)).toEqual([0, 0, 0]);
        expect(hitLight(fromScreen, point, UP, CAMERA, mergedOf)[0]).toBeCloseTo(3, 6);
    });

    it("blends the screen's two levels by a pixel's weights, over those that have a probe", () => {
        // A point where a pixel uses two levels: inside the blend before a level's end.
        const blended: Vec3 = [7.8, 0, 0.3];
        const [finer, coarser] = levelsOf(fromScreen, blended, CAMERA);
        expect(finer.weight).toBeGreaterThan(0);
        expect(coarser.weight).toBeGreaterThan(0);
        const screen = screenProbesAt(fromScreen, blended, UP, CAMERA);
        expect(screen.map(({ level }) => level)).toEqual([finer.level, coarser.level]);
        const lights = new Map([
            [screen[0].key, 1],
            [screen[1].key, 5],
        ]);
        const both = (key: number) => (lights.has(key) ? uniformProbe(fromScreen, lights.get(key)!) : null);
        expect(hitLight(fromScreen, blended, UP, CAMERA, both)[0]).toBeCloseTo(1 * finer.weight + 5 * coarser.weight, 6);
        // With one of the two missing, the other's light whole: not dimmed by the missing weight.
        const coarserOnly = (key: number) => (key === screen[1].key ? uniformProbe(fromScreen, 5) : null);
        expect(hitLight(fromScreen, blended, UP, CAMERA, coarserOnly)[0]).toBeCloseTo(5, 6);
    });

    it('reads nothing where the screen has no probe either, as off screen', () => {
        expect(hitLight(fromScreen, point, UP, CAMERA, () => null)).toEqual([0, 0, 0]);
    });
});
