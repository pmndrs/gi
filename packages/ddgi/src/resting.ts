/**
 * Resting probes, the CPU's part (DV-02 in docs/divergence.md, issue #16;
 * the rule's numbers are RESTING_* in settings.ts, its GPU side
 * `ddgiProbeRests` in wgsl/common.ts, the scheduler's fill and the blend).
 *
 * The CPU decides three things a frame, per volume, and passes them in the
 * uniforms:
 * - **whether any probe may rest** (`restRecheckFrames` above 0). Not with
 *   the setting `probeResting` off (a host or a person comparing by eye).
 *   Not until
 *   RESTING_STILL_SECONDS after the warm-up ended or the scene last reported
 *   a change that can alter light (`changesRestartQuietRuns`): the field's
 *   bounce light is still building up until then (settings.ts). Not while
 *   the warm-up runs, nor while the platform calibrates the budget or
 *   confirms it (`TechniqueFrame.calibrating`): Budget v2 measures what a
 *   listed probe costs, and a list of resting probes costs nearly nothing,
 *   so a calibration on a resting scene would hand out a batch far too big
 *   for the first change. Not with the feedback rule off either: it is the
 *   only way a re-check that finds a change nobody reported wakes the
 *   probes around it. Nor with the fixed history (`adaptiveHysteresis`
 *   off): there every update moves a probe by the same share of what is
 *   left, so a probe still converging slowly looks as quiet as a settled
 *   one (two-room at 0.97 came to rest 6% dark).
 * - **whether every quiet run starts again** (`restartQuietRuns`): in a frame
 *   whose changes can alter light (`changesRestartQuietRuns`), and carried
 *   to the next frame that runs the scheduler when this one updates no probe.
 *   So nothing rests while the scene changes, and probes come back to rest
 *   only after RESTING_STILL_SECONDS once it stops.
 * - **how long a probe the feedback rule woke stays awake**
 *   (`restWokenHoldFrames`): a change nobody reported was found near it, and
 *   the field there takes it in over passes, as the whole field does after a
 *   reported change, so its next quiet run starts only
 *   RESTING_STILL_SECONDS - RESTING_QUIET_SECONDS later.
 *
 * Which probes rest, once that is allowed, the GPU decides per probe from its
 * own record, with no readback: a quiet run must span RESTING_QUIET_SECONDS
 * and the probe's stored light must have moved by at most
 * RESTING_SETTLED_SHARE over it (the settle test, `ddgiNextQuietRun` in
 * wgsl/blend.ts). The still time alone isn't enough: after a big change in a
 * room lit by bounces, the light there is still building long after 20 s
 * (#212: two-room's dark room 5.4% short at 33 s). A resting probe that the
 * round robin passes over counts as updated for its history's fade
 * (`ddgiPassOverRestingProbe` in wgsl/schedule.ts), so a woken probe takes a
 * change in at the pace it would with resting off.
 */

import type { SceneChanges } from '@pmndrs/gi-core/platform/contract/scene-copy';
import { restingFrames } from './settings.ts';

/**
 * Whether a frame's changes start every probe's quiet run again: any change
 * that can alter the light rays see (a region: geometry, a material or a
 * light; a global change: the sun, the sky, a light group). Receivers alone
 * don't: rays never see them, and `ddgi/mark` wakes the air probes near them
 * (`wakeUntil`), which keeps those from resting.
 */
export function changesRestartQuietRuns(changes: SceneChanges): boolean {
    return changes.regions.length > 0 || changes.global.length > 0 || changes.lights.length > 0 || changes.lightsOverflowed;
}

/** The resting rule's uniforms for one volume's frame. */
export interface RestingUniforms {
    /** Frames between a resting probe's re-checks; 0: no probe rests this frame. */
    readonly recheckFrames: number;
    /** Frames a quiet run must span before its probe rests. */
    readonly quietFrames: number;
    /** 1: every probe's quiet run starts again this frame. */
    readonly restartQuietRuns: 0 | 1;
    /**
     * Frames a probe the feedback rule woke starts no quiet run: so it rests
     * no sooner than RESTING_STILL_SECONDS after the change it found, as the
     * whole field after a reported change.
     */
    readonly wokenHoldFrames: number;
}

export function restingUniforms(input: {
    /** False while warming up or calibrating, or with the feedback rule or the adaptive history off (the file comment). */
    readonly allowed: boolean;
    /** Frames since the warm-up ended or the scene last reported a change that can alter light. */
    readonly framesStill: number;
    /** The host's frame rate (observed, or the floor's assumption). */
    readonly framesPerSecond: number;
    readonly restartQuietRuns: boolean;
}): RestingUniforms {
    const { quietFrames, stillFrames, recheckFrames } = restingFrames(input.framesPerSecond);
    const rests = input.allowed && input.framesStill >= stillFrames;
    return {
        recheckFrames: rests ? recheckFrames : 0,
        quietFrames,
        restartQuietRuns: input.restartQuietRuns ? 1 : 0,
        wokenHoldFrames: Math.max(0, stillFrames - quietFrames),
    };
}
