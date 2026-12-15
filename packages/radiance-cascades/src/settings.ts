/**
 * Settings of the Split RC solver, with the paper's defaults.
 *
 * Paper: Freeman and Sannikov, "Split Radiance Cascades: Real-Time Global
 * Illumination via Sparse Radiance Probes". Section and equation numbers in
 * this folder are the paper's. Where the paper leaves a value open, the
 * default is Chandra's (the authors' implementation, `entropylost/chandra`,
 * read at commit `9af00e8`). A value that comes only from the Three.js port
 * (`examples/cascades/11-radiance-cascades/RealtimeRadianceCascades.js`) says so.
 */

import { DIRECTION_FRAMES, type DirectionFrame } from './directions.ts';

export interface SplitRcSettings {
    /** Probe spacing of the first cascade in the first level of detail, in world units (Δ₀ˢ, Eq. 4). */
    spacing: number;
    /** Cascades (N). The paper uses 4: with ×4 ray lengths, 4 or 5 span a scene (section 3.2.1). */
    cascades: number;
    /**
     * Directions of the first cascade along the polar axis (Θ₀, section 4).
     * There are twice as many around it, so 4 gives 8 × 4 = 32 directions.
     * Every cascade doubles both, which is the paper's branching factor K = 4.
     */
    directions: number;
    /** Factor of the ray length between cascades (l, Eq. 4). The paper argues for 4 over 2 in appendix A. */
    lengthScale: number;
    /**
     * Chebyshev distance from the camera that the first level of detail
     * covers. Every further level doubles it, and doubles the probe spacing
     * and ray length (section 4.1).
     */
    levelDistance: number;
    /** Levels of detail. Surfaces beyond the last get no light. At most 16. */
    levels: number;
    /**
     * Surfaces within this factor of the next level's distance use both
     * levels and blend them, which hides the seam between levels (section
     * 4.1). Chandra's default is 1.1 (`rc.rs:43`). 1 uses one level, 2 blends
     * across a whole level.
     */
    blendingRadius: number;
    /** Most probes of the first cascade. */
    maxProbes: number;
    /**
     * How the directions' layout sits in the world (`DirectionFrame` in
     * `directions.ts`): `'world'`, the paper's, around world z; or
     * `'diagonal'`, turned so its pole is on world (1, 1, 1), where a box
     * room's walls, floors and ceilings no longer face a bin's corner or a
     * pole. The paper does not discuss it; Chandra's is the paper's.
     */
    directionFrame: DirectionFrame;
    /**
     * Levels of detail a second-bounce probe is coarser than the surface it
     * sits on would be if the camera saw it (section 6, Multibounce: the
     * second bounce "is not directly displayed and so does not need to be as
     * precise"). The paper's and Chandra's is 2 (`cache.rs:304`). Fewer
     * means more, smaller probes at the hits; 0 is the pixel's own level.
     */
    secondaryLevelsCoarser: number;
    /**
     * Whether the levels of detail coarsen while a cascade's pool of probes
     * is nearly full, so that a view needing more probes than `maxProbes`
     * gets larger probes everywhere and not surfaces with none
     * (`nextLevelBias()` in `cells.ts`). Not in the paper, whose levels are
     * fixed; it is the Three.js port's `adaptiveLOD`, which its comment
     * credits to an adaptive bias written for Chandra. Here the bias lives
     * in the probe storage and the rebuild's first pass moves it, so nothing
     * is read back. Off, the bias is a constant 0 and no pass reads or writes
     * its word.
     */
    adaptiveLevels: boolean;
    /**
     * Whether a ray's hit that has no second-bounce probe takes its bounced
     * light from the probes the screen has there. A second-bounce probe
     * exists only where last frame's rays from the pixels landed, so a
     * surface that is on screen but that no pixel's ray lands on (a floor
     * seen from straight above) has none, and the rays from the hits that
     * land on it bring back nothing: every bounce after the second is lost
     * there. Such a surface does have the pixels' own probes, in its own
     * level of detail and the next. Not in the paper or in Chandra, where
     * such a hit reflects nothing (pmndrs/gi#157). It adds no probe, ray or
     * buffer: only the lookups of a hit that found no probe.
     */
    bounceFromScreenProbes: boolean;
}

export const DEFAULT_SPLIT_RC_SETTINGS: SplitRcSettings = {
    spacing: 0.0625,
    cascades: 4,
    directions: 4,
    lengthScale: 4,
    levelDistance: 4,
    levels: 16,
    blendingRadius: 1.1,
    maxProbes: 32768,
    directionFrame: 'world',
    secondaryLevelsCoarser: 2,
    adaptiveLevels: false,
    bounceFromScreenProbes: false,
};

/** The most levels of detail coarser a second-bounce probe may be. */
export const MAX_SECONDARY_LEVELS_COARSER = 4;

/** The most levels of detail a key can hold, see `keyOf()` in `cells.ts`. */
export const MAX_LEVELS = 16;

/** The most cells a level of detail may span along an axis for its 9-bit cell coordinates to stay unique. */
export const MAX_LEVEL_SPAN_CELLS = 510;

/** Fills in defaults and rejects settings the storage or the keys can't represent. */
export function resolveSplitRcSettings(partial: Partial<SplitRcSettings> = {}): SplitRcSettings {
    const settings = { ...DEFAULT_SPLIT_RC_SETTINGS, ...partial };
    type NumberSetting = { [Name in keyof SplitRcSettings]: SplitRcSettings[Name] extends number ? Name : never }[keyof SplitRcSettings];
    const positive = (name: NumberSetting) => {
        if (!(settings[name] > 0 && Number.isFinite(settings[name]))) {
            throw new RangeError(`Split RC ${name} must be a positive finite number`);
        }
    };
    const integer = (name: NumberSetting, min: number, max: number) => {
        if (!Number.isInteger(settings[name]) || settings[name] < min || settings[name] > max) {
            throw new RangeError(`Split RC ${name} must be an integer from ${min} to ${max}`);
        }
    };
    positive('spacing');
    positive('levelDistance');
    integer('cascades', 1, 6);
    integer('directions', 1, 16);
    integer('levels', 1, MAX_LEVELS);
    integer('maxProbes', 64, 1 << 22);
    integer('secondaryLevelsCoarser', 0, MAX_SECONDARY_LEVELS_COARSER);
    if (!DIRECTION_FRAMES.includes(settings.directionFrame)) {
        throw new RangeError(`Split RC directionFrame must be one of ${DIRECTION_FRAMES.join(', ')}`);
    }
    if (!(settings.lengthScale > 1 && Number.isFinite(settings.lengthScale))) {
        throw new RangeError('Split RC lengthScale must be greater than 1');
    }
    if (!(settings.blendingRadius >= 1 && settings.blendingRadius <= 2)) {
        throw new RangeError('Split RC blendingRadius must be from 1 to 2');
    }
    // A level spans 2 × levelDistance × 2^level, in cells of spacing × 2^level,
    // so every level spans the same number of first-cascade cells.
    const span = (2 * settings.levelDistance) / settings.spacing;
    if (span >= MAX_LEVEL_SPAN_CELLS) {
        throw new RangeError(`Split RC 2 × levelDistance / spacing is ${span}; it must stay below ${MAX_LEVEL_SPAN_CELLS}`);
    }
    return settings;
}

/** Probe spacing of cascade `cascade` in level of detail `level` (Δₙˢ, Eq. 4, doubled per level, section 4.1). */
export function probeSpacing(settings: SplitRcSettings, level: number, cascade: number): number {
    return settings.spacing * 2 ** (level + cascade);
}

/** Directions of a cascade along the polar axis (Θₙ). */
export function polarResolution(settings: SplitRcSettings, cascade: number): number {
    return settings.directions * 2 ** cascade;
}

/** Directions of a cascade (|Ωₙ| = 2 Θₙ²). */
export function directionCount(settings: SplitRcSettings, cascade: number): number {
    const theta = polarResolution(settings, cascade);
    return 2 * theta * theta;
}

/**
 * Ray length of the first cascade over its probe spacing (t₀ / Δ₀ˢ).
 *
 * Eq. 3 gives the gap between ray ends at distance t as t·√(4π / |Ω|).
 * Setting that equal to the probe spacing (Δʷ = Δˢ, section 3.2) gives
 * t₀ = Δ₀ˢ·√(|Ω₀| / 4π), which is 1.596 for 32 directions: the paper's
 * "t₀ ≈ 1.6 Δ₀ˢ" (section 7). With ×4 directions and ×4 length per cascade
 * the two stay equal at every cascade (Eq. 5).
 */
export function intervalScale(settings: SplitRcSettings): number {
    return Math.sqrt(directionCount(settings, 0) / (4 * Math.PI));
}

/** Far end of cascade `cascade`'s interval in level `level` (tₙ, Eq. 4). The last cascade has no far end. */
export function intervalEnd(settings: SplitRcSettings, level: number, cascade: number): number {
    if (cascade >= settings.cascades - 1) return Infinity;
    return probeSpacing(settings, level, 0) * intervalScale(settings) * settings.lengthScale ** cascade;
}
