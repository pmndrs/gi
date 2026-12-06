import { describe, expect, it } from 'vitest';
import type { SceneChanges } from '@pmndrs/gi-core/platform/contract/scene-copy';
import { changesRestartQuietRuns, restingUniforms } from './resting.ts';
import { RESTING_QUIET_SECONDS, RESTING_RECHECK_SECONDS, RESTING_STILL_SECONDS, restingFrames } from './settings.ts';

const NOTHING: SceneChanges = { regions: [], global: [], receivers: [], lights: [], lightsOverflowed: false };

describe('resting probes (DV-02, resting.ts)', () => {
    it('wakes every probe on a change that can alter light, and not on receivers alone', () => {
        expect(changesRestartQuietRuns(NOTHING)).toBe(false);
        expect(changesRestartQuietRuns({ ...NOTHING, receivers: [{ min: [0, 0, 0], max: [1, 1, 1] }] })).toBe(false);
        expect(changesRestartQuietRuns({ ...NOTHING, global: ['environment'] })).toBe(true);
        expect(changesRestartQuietRuns({ ...NOTHING, lightsOverflowed: true })).toBe(true);
        expect(changesRestartQuietRuns({ ...NOTHING, regions: [{ bounds: { min: [0, 0, 0], max: [1, 1, 1] }, reason: 'material' }] })).toBe(true);
    });

    it('counts its spans in frames at the host frame rate, 60 Hz until it is known', () => {
        expect(restingFrames(60)).toEqual({ quietFrames: RESTING_QUIET_SECONDS * 60, stillFrames: RESTING_STILL_SECONDS * 60, recheckFrames: RESTING_RECHECK_SECONDS * 60 });
        expect(restingFrames(144).recheckFrames).toBe(RESTING_RECHECK_SECONDS * 144);
        expect(restingFrames(Number.NaN)).toEqual(restingFrames(60));
        expect(restingFrames(0)).toEqual(restingFrames(60));
    });

    it('lets no probe rest when not allowed (warming up, calibrating, feedback off), but still restarts the quiet runs', () => {
        const still = RESTING_STILL_SECONDS * 60;
        const off = restingUniforms({ allowed: false, framesStill: still, framesPerSecond: 60, restartQuietRuns: true });
        expect(off.recheckFrames).toBe(0);
        expect(off.restartQuietRuns).toBe(1);
        const on = restingUniforms({ allowed: true, framesStill: still, framesPerSecond: 60, restartQuietRuns: false });
        expect(on.recheckFrames).toBe(RESTING_RECHECK_SECONDS * 60);
        expect(on.restartQuietRuns).toBe(0);
    });

    it('lets no probe rest until the field has been still for RESTING_STILL_SECONDS', () => {
        const still = RESTING_STILL_SECONDS * 60;
        expect(restingUniforms({ allowed: true, framesStill: still - 1, framesPerSecond: 60, restartQuietRuns: false }).recheckFrames).toBe(0);
        expect(restingUniforms({ allowed: true, framesStill: still, framesPerSecond: 60, restartQuietRuns: false }).recheckFrames).toBe(RESTING_RECHECK_SECONDS * 60);
    });

    it('holds a probe the feedback rule woke awake so it rests no sooner than RESTING_STILL_SECONDS after', () => {
        const uniforms = restingUniforms({ allowed: true, framesStill: 0, framesPerSecond: 60, restartQuietRuns: false });
        expect(uniforms.wokenHoldFrames + uniforms.quietFrames).toBe(RESTING_STILL_SECONDS * 60);
    });
});
