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
 */

export interface SplitRcHistorySettings {
    /**
     * Factor a direction's sums, and a probe's count of rays seen, shrink by
     * each frame. Chandra's default is 0.97 (about 33 frames). The gallery's
     * Three.js arm runs 0.94.
     */
    decay: number;
    /** A direction's sums do not shrink while they hold this many rays or fewer. Chandra's default is 2. */
    heldRays: number;
}

export const DEFAULT_SPLIT_RC_HISTORY: SplitRcHistorySettings = {
    decay: 0.97,
    heldRays: 2,
};

/** Fills in defaults and rejects values that make no history. */
export function resolveSplitRcHistory(partial: Partial<SplitRcHistorySettings> = {}): SplitRcHistorySettings {
    const history = { ...DEFAULT_SPLIT_RC_HISTORY, ...partial };
    if (!(history.decay >= 0 && history.decay < 1)) throw new RangeError('Split RC decay must be from 0 to below 1');
    if (!(history.heldRays >= 0 && Number.isFinite(history.heldRays))) throw new RangeError('Split RC heldRays must be 0 or more');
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
