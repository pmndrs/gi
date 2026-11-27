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
 * Over frames the sums are kept and shrink by a factor each frame (section
 * 5.2, "blend the previous frame's cascades with the new intervals"), so a
 * direction averages over about 1 / (1 - decay) frames of rays. Chandra
 * holds the sums of a direction with two rays or fewer (`rc.rs`,
 * `min_direction_weight`): a direction that rarely gets a ray would
 * otherwise fade to nothing between two of them.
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
    /**
     * The radiance a ray may deposit, per colour channel. Brighter rays are
     * clamped to it. The sums of a frame are whole numbers (see
     * {@link radianceSteps}), and the cap is what keeps them from
     * overflowing. The Three.js port's default is 500.
     */
    maxRadiance: number;
}

export const DEFAULT_SPLIT_RC_HISTORY: SplitRcHistorySettings = {
    decay: 0.97,
    heldRays: 2,
    maxRadiance: 500,
};

/**
 * The most rays one direction of one probe takes in a frame. Further rays
 * are counted for the probe but add nothing to the direction. The port's
 * number. A direction gets this many only when the screen shows a handful of
 * cells, as with the camera against a wall.
 */
export const MAX_BIN_RAYS = 512;

/** The largest sum a 32-bit unsigned integer holds. */
const MAX_SUM = 2 ** 32 - 1;

/**
 * The most steps one ray may add to a sum, so that `MAX_BIN_RAYS` rays fit.
 * One less than the quotient, because rounding to the nearest step can add
 * one step to a ray at the cap.
 */
const MAX_STEPS_PER_RAY = Math.floor(MAX_SUM / MAX_BIN_RAYS) - 1;

/** The range of `maxRadiance` for which a step stays a power of two a 32-bit float holds. */
const MAX_RADIANCE_RANGE = [1e-3, MAX_STEPS_PER_RAY] as const;

/** Fills in defaults and rejects values the sums can't hold. */
export function resolveSplitRcHistory(partial: Partial<SplitRcHistorySettings> = {}): SplitRcHistorySettings {
    const history = { ...DEFAULT_SPLIT_RC_HISTORY, ...partial };
    if (!(history.decay >= 0 && history.decay < 1)) throw new RangeError('Split RC decay must be from 0 to below 1');
    if (!(history.heldRays >= 0 && Number.isFinite(history.heldRays))) throw new RangeError('Split RC heldRays must be 0 or more');
    if (!(history.maxRadiance >= MAX_RADIANCE_RANGE[0] && history.maxRadiance <= MAX_RADIANCE_RANGE[1])) {
        throw new RangeError(`Split RC maxRadiance must be from ${MAX_RADIANCE_RANGE[0]} to ${MAX_RADIANCE_RANGE[1]}`);
    }
    return history;
}

/**
 * Steps a unit of radiance is stored in.
 *
 * WGSL adds atomically only to integers, so a frame's radiance sums are
 * whole numbers of 1 / steps. The steps are the finest power of two for
 * which `MAX_BIN_RAYS` rays of `maxRadiance` still fit 32 bits: 16,384 for
 * the default 500, the port's fixed number. A power of two because scaling
 * by one is exact in floats.
 */
export function radianceSteps(maxRadiance: number): number {
    return 2 ** Math.floor(Math.log2(MAX_STEPS_PER_RAY / maxRadiance));
}

/**
 * A colour channel of a ray's radiance as the whole number of steps a frame
 * sums: clamped to 0 and `maxRadiance`, rounded to the nearest step. Light
 * dimmer than half a step is lost (PLAN, phase 3: random rounding).
 */
export function radianceToSteps(radiance: number, history: SplitRcHistorySettings): number {
    // The shader works in 32-bit floats. Scaling by a power of two is exact there, but adding the
    // half can round: just under half a step, the sum rounds up to one. fround() rounds the same way.
    const clamped = Math.min(Math.max(Math.fround(radiance), 0), Math.fround(history.maxRadiance));
    return Math.floor(Math.fround(clamped * radianceSteps(history.maxRadiance) + 0.5));
}

/** What one frame's rays added to a direction of a probe. */
export interface BinDeposit {
    /** Sum of the radiance of the rays that hit inside the cascade's interval, in steps, per channel. */
    radiance: readonly [number, number, number];
    /** Rays that passed the interval without a hit. */
    passed: number;
    /** All rays that arrived, including any past `MAX_BIN_RAYS`, which added nothing else. */
    rays: number;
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
 * A direction's sums after a frame: last frame's, shrunk by the decay unless
 * held, plus the frame's deposit. `previous` is null for a probe that is new
 * this frame, whose slot may still hold another probe's sums.
 */
export function accumulateBin(previous: BinSums | null, deposit: BinDeposit, history: SplitRcHistorySettings): BinSums {
    const sums: BinSums = previous
        ? { radiance: [previous.radiance[0], previous.radiance[1], previous.radiance[2]], passed: previous.passed, rays: previous.rays }
        : { radiance: [0, 0, 0], passed: 0, rays: 0 };
    if (sums.rays > history.heldRays) {
        sums.radiance = [sums.radiance[0] * history.decay, sums.radiance[1] * history.decay, sums.radiance[2] * history.decay];
        sums.passed *= history.decay;
        sums.rays *= history.decay;
    }
    const steps = radianceSteps(history.maxRadiance);
    for (let channel = 0; channel < 3; channel++) sums.radiance[channel] += deposit.radiance[channel] / steps;
    sums.passed += deposit.passed;
    sums.rays += Math.min(deposit.rays, MAX_BIN_RAYS);
    return sums;
}

/**
 * A probe's count of rays seen after a frame: last frame's count shrunk by
 * the decay, plus the rays deposited into any of its directions this frame.
 * The merge and the shading weigh a probe by it, so a probe with few rays
 * counts for little among its neighbours (Chandra's probe "quality").
 * `previous` is null for a probe that is new this frame.
 */
export function accumulateRaysSeen(previous: number | null, deposited: number, history: SplitRcHistorySettings): number {
    return (previous ?? 0) * history.decay + deposited;
}
