/**
 * What a direction of a probe keeps of the rays deposited into it, on the
 * CPU. `wgsl/deposits.ts` does the same on the GPU, and the GPU page
 * `rc-split-deposit` checks the two against each other.
 *
 * A direction stores sums, not averages (section 5): the radiance of the
 * rays that hit inside its cascade's interval, the number of rays that
 * passed the interval, and the number of rays in all. The merge divides: the
 * interval's radiance is the radiance sum over the rays, and its
 * transmittance is the passed rays over the rays.
 *
 * Over frames the sums are kept and shrink by a factor at the start of each
 * frame (section 5.2, "blend the previous frame's cascades with the new
 * intervals"), so a direction averages over about 1 / (1 - decay) frames of
 * rays. Chandra holds the sums of a direction with two rays or fewer
 * (`rc.rs`, `min_direction_weight`): a direction that rarely gets a ray
 * would otherwise fade to nothing between two of them.
 *
 * After a scene change the old light would fade only at the decay's pace
 * (and slower with the second bounce, which feeds last frame's light back:
 * PLAN, "Reacting to scene changes"). With `changeKeptRays` set, a frame
 * that brings changes shortens the sums of every direction whose span
 * crosses a changed box to at most that many rays, so the next rays
 * outweigh the old light at once. It is off by default (DECISIONS
 * 2026-11-30: a change to the history stays behind a setting until it is
 * picked).
 */

import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import { intervalEnds, KEY_OFFSET } from './cells.ts';
import type { Vec3 } from './directions.ts';
import { probeSpacing, type SplitRcSettings } from './settings.ts';

export interface SplitRcHistorySettings {
    /**
     * Factor a direction's sums, and a probe's count of rays seen, shrink by
     * each frame. Chandra's default is 0.97 (about 33 frames). The gallery's
     * Three.js arm runs 0.94.
     */
    decay: number;
    /** A direction's sums do not shrink while they hold this many rays or fewer. Chandra's default is 2. */
    heldRays: number;
    /**
     * The response to scene changes, or null for none (the default). After a
     * scene change, a direction whose span crosses the changed box keeps at
     * most this many rays' worth of its sums: its radiance, passed rays and
     * rays all scale down by the same share, so what it says about the light
     * stays the same while it weighs as little as that many rays against the
     * rays to come. 0 forgets such a direction outright; 1 is the start the
     * design picked (PLAN, "Reacting to scene changes").
     */
    changeKeptRays: number | null;
}

export const DEFAULT_SPLIT_RC_HISTORY: SplitRcHistorySettings = {
    decay: 0.97,
    heldRays: 2,
    changeKeptRays: null,
};

/** Fills in defaults and rejects values that make no history. */
export function resolveSplitRcHistory(partial: Partial<SplitRcHistorySettings> = {}): SplitRcHistorySettings {
    const history = { ...DEFAULT_SPLIT_RC_HISTORY, ...partial };
    if (!(history.decay >= 0 && history.decay < 1)) throw new RangeError('Split RC decay must be from 0 to below 1');
    if (!(history.heldRays >= 0 && Number.isFinite(history.heldRays))) throw new RangeError('Split RC heldRays must be 0 or more');
    if (history.changeKeptRays !== null && !(history.changeKeptRays >= 0 && Number.isFinite(history.changeKeptRays))) {
        throw new RangeError('Split RC changeKeptRays must be null (no response to changes) or 0 or more');
    }
    return history;
}

/** A direction's sums over the frames. */
export interface BinSums {
    /** Sum of the radiance of the rays that hit inside the cascade's interval. */
    radiance: [number, number, number];
    /** Sum of the rays that passed the interval. Over `rays`, the interval's transmittance. */
    passed: number;
    /** Rays the sums hold. A fraction once the sums have shrunk. */
    rays: number;
}

/**
 * A direction's sums at the start of a frame, before the frame's rays are
 * added: last frame's, shrunk by the decay unless held. `previous` is null
 * for a probe that is new this frame: it starts empty, whatever its slot
 * held for the probe before it.
 */
export function ageBin(previous: BinSums | null, history: SplitRcHistorySettings): BinSums {
    if (!previous) return { radiance: [0, 0, 0], passed: 0, rays: 0 };
    const factor = previous.rays > history.heldRays ? history.decay : 1;
    return {
        radiance: [previous.radiance[0] * factor, previous.radiance[1] * factor, previous.radiance[2] * factor],
        passed: previous.passed * factor,
        rays: previous.rays * factor,
    };
}

/**
 * A probe's count of rays seen at the start of a frame: last frame's shrunk
 * by the decay. The frame's rays then add one each. The merge and the
 * shading weigh a probe by it, so a probe with few rays counts for little
 * among its neighbours (Chandra's probe "quality"). `previous` is null for a
 * probe that is new this frame.
 */
export function ageRaysSeen(previous: number | null, history: SplitRcHistorySettings): number {
    return (previous ?? 0) * history.decay;
}

// ---------------------------------------------------------------------------
// The response to scene changes
// ---------------------------------------------------------------------------

/** A frame's scene changes as the history reads them. */
export interface SplitRcChanges {
    readonly motionKeptRays?: number;
    /** Boxes where the scene changed this frame. */
    readonly boxes: readonly Aabb[];
    /** A change with no bounds this frame (the sun, the sky): every direction counts as crossing it. */
    readonly everywhere: boolean;
}

/** A frame with no changes. */
export const NO_SPLIT_RC_CHANGES: SplitRcChanges = { boxes: [], everywhere: false };

/**
 * Where a direction of a probe gathers its light: the cone around its
 * direction, between the near and far end of its cascade's interval, from
 * any point its rays may start at. Rays that end inside it bring its
 * radiance; rays that pass it say it is clear.
 */
export interface DirectionSpan {
    /** World position of the probe: its cell's centre (`probePosition()` in `cells.ts`). */
    readonly probe: Vec3;
    /**
     * How far from `probe` the probe's rays may start ({@link probeOriginSpread}):
     * they start at the surfaces of its cell, not at its centre.
     */
    readonly originSpread: number;
    /** The direction's centre, unit length (`binDirection()` in `directions.ts`). */
    readonly direction: Vec3;
    /** Half-angle of the cone the direction stands for, in radians ({@link coneHalfAngle}). */
    readonly halfAngle: number;
    /** Near end of the cascade's interval: 0 for the first cascade. */
    readonly near: number;
    /** Far end of the cascade's interval: Infinity for the last. */
    readonly far: number;
}

/**
 * Half-angle of the cone a direction of a cascade with `directions`
 * directions stands for: the cone with the same solid angle as the
 * direction's bin, 4π / directions. A cone of half-angle α covers
 * 2π (1 − cos α), so α = acos(1 − 2 / directions): 20.4° for the first
 * cascade's 32 directions.
 *
 * A bin of the equal-area mapping is not a cone: its corners reach a little
 * past this angle, so a ray near a corner can cross a box the test below
 * says the direction misses (`spanCrossesBox`): the one part of the test
 * that is not conservative.
 */
export function coneHalfAngle(directions: number): number {
    return Math.acos(1 - 2 / directions);
}

/**
 * How far from a probe's centre its rays may start, in a cascade and level
 * of detail. A ray starts at its pixel's surface (lifted along the normal by
 * `RAY_ORIGIN_OFFSET`, 0.05 of the first cascade's spacing) and goes to the
 * probes whose cells hold the point a quarter of the first cascade's spacing
 * in front of that surface (`KEY_OFFSET`, `surfaceCell()` in `cells.ts`).
 * The same holds for a second-bounce ray from its hit. So an origin lies
 * within the cascade's cell, the cell's half-diagonal (√3 / 2 × its
 * spacing) from the centre, moved back along the normal by at most
 * `KEY_OFFSET` of the first cascade's spacing in the level. The bound is the
 * sum of the two.
 */
export function probeOriginSpread(settings: SplitRcSettings, level: number, cascade: number): number {
    return (Math.sqrt(3) / 2) * probeSpacing(settings, level, cascade) + KEY_OFFSET * probeSpacing(settings, level, 0);
}

/**
 * Near and far end of a cascade's interval in a level of detail: the far
 * end of the cascade below (0 for the first) and its own (Infinity for the
 * last). The ends are `intervalEnds()` in `cells.ts`, worked out in 32-bit
 * floats step by step as the shader does, so the CPU and the GPU test a box
 * against the same interval.
 */
export function cascadeInterval(settings: SplitRcSettings, level: number, cascade: number): { near: number; far: number } {
    const ends = intervalEnds(settings, level);
    return { near: cascade > 0 ? ends[cascade - 1] : 0, far: cascade < ends.length ? ends[cascade] : Infinity };
}

/**
 * Whether a direction's span may cross a box: a test with the box's
 * bounding sphere, widened by how far the probe's rays may start from its
 * centre. With c the box's centre, R its half-diagonal plus the span's
 * `originSpread`, v = c − probe and d = |v|, the span crosses when:
 * - the sphere reaches the interval: d + R ≥ near and d − R ≤ far; and
 * - the probe is inside the sphere (d ≤ R), or the angle between the
 *   direction and v is at most halfAngle + asin(R / d): the cone's edge and
 *   the sphere's edge as seen from the probe.
 *
 * Why the widening suffices: a ray from an origin o within `originSpread`
 * of the probe, at distance t along it, is within `originSpread` of the
 * point at the same t on the parallel ray from the probe. So if the ray
 * meets the box's sphere inside the interval, the probe's ray meets the
 * widened sphere there.
 *
 * It may say yes for a box just outside the span (the sphere is larger than
 * the box, and the angle test treats the interval as a whole), so it
 * forgets somewhat more than it must. What is still approximate: the cone
 * is the one with the bin's solid angle, and a bin of the equal-area
 * mapping is not a cone, so a ray near one of its corners lies a little
 * outside the cone and can cross a box the test says the direction misses.
 */
export function spanCrossesBox(span: DirectionSpan, box: Aabb): boolean {
    const centre = [0, 1, 2].map((axis) => (box.min[axis] + box.max[axis]) / 2);
    const radius = Math.hypot(box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]) / 2 + span.originSpread;
    const towards = [centre[0] - span.probe[0], centre[1] - span.probe[1], centre[2] - span.probe[2]];
    const distance = Math.hypot(towards[0], towards[1], towards[2]);
    if (distance + radius < span.near || distance - radius > span.far) return false;
    if (distance <= radius) return true;
    const cosine = (span.direction[0] * towards[0] + span.direction[1] * towards[1] + span.direction[2] * towards[2]) / distance;
    const angle = Math.acos(Math.min(1, Math.max(-1, cosine)));
    return angle <= span.halfAngle + Math.asin(Math.min(1, radius / distance));
}

/** Whether a direction's span crosses any of a frame's changes: always with a change that has no bounds. */
export function spanCrossesChanges(span: DirectionSpan, changes: SplitRcChanges): boolean {
    return changes.everywhere || changes.boxes.some((box) => spanCrossesBox(span, box));
}

/**
 * A direction's sums shortened to at most `keptRays` rays: radiance, passed
 * rays and rays all scaled by keptRays / rays, so the mean radiance and the
 * transmittance they give stay as they were. Sums with `keptRays` rays or
 * fewer are returned unchanged; `keptRays` 0 empties them.
 *
 * The order within a frame: the sums age first (`ageBin`, decay or hold),
 * then a direction that crosses a change is shortened, both before the
 * frame's rays are added. So a held direction is shortened too, and the
 * frame's new rays count in full. A probe that is new this frame is empty
 * and has nothing to shorten.
 */
export function shortenBin(sums: BinSums, keptRays: number): BinSums {
    if (sums.rays <= keptRays) return sums;
    const share = keptRays / sums.rays;
    return {
        radiance: [sums.radiance[0] * share, sums.radiance[1] * share, sums.radiance[2] * share],
        passed: sums.passed * share,
        rays: sums.rays * share,
    };
}
