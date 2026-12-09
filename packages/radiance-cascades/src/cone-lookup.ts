/**
 * SRC.6b: rough reflections by a cone lookup into the cascades, studied on
 * the CPU for one probe (PLAN phase 3, "Rough reflections"). Nothing here is
 * used by the solver: `cone-lookup.test.ts` compares the ways of looking a
 * cone up with a brute-force answer, so the GPU design starts from numbers.
 *
 * The paper (section 7.1) suggests reading the cascade whose directions are
 * about as wide as the reflection cone, merged with the farther cascades, and
 * gives no formula. Chandra only does a mirror direction. So the open
 * choices are which cascade for which cone, and how to blend.
 *
 * The study has one probe at one position, in level of detail 0, and no
 * blending between probes. The probe's directions are filled the way the
 * solver's deposit fills them, with very many rays so that noise is not the
 * finding, and merged with `merge-rule.ts`. Scenes are a few spheres and
 * axis-aligned rectangles; emitters have a constant radiance, everything
 * else is black, and so is the sky unless a scene says otherwise.
 */

import { cascadeOfDistance, depositFor, keyOf } from './cells.ts';
import { binOf, decodeDirection, encodeDirection, type Vec3 } from './directions.ts';
import type { BinSums } from './history.ts';
import { binInterval, mergeCascades, mergeDirection, type Interval, type Merged, type MergeProbe } from './merge-rule.ts';
import { directionCount, polarResolution, type SplitRcSettings } from './settings.ts';

export type Rgb = [number, number, number];

const BLACK: Rgb = [0, 0, 0];
const MISS_DISTANCE = -1; // what `cascadeOfDistance()` takes for a ray that hit nothing

/** The level of detail the probe sits in. Interval ends scale with it; one level is enough for one probe. */
export const PROBE_LEVEL = 0;
/** The probe's cell in every cascade. Its position in the world is set apart from this, see `fillProbe()`. */
const PROBE_CELL: Vec3 = [0, 0, 0];

// ---------------------------------------------------------------------------
// Scenes and a tiny ray caster
// ---------------------------------------------------------------------------

export type Axis = 'x' | 'y' | 'z';
const AXIS_INDEX: Record<Axis, number> = { x: 0, y: 1, z: 2 };

/** A rectangle in a plane of constant x, y or z. Seen from both sides. */
export interface Rectangle {
    /** The axis it faces along: it lies where that coordinate equals the centre's. */
    facing: Axis;
    centre: Vec3;
    /** Half its size along the other two axes, the lower-numbered axis first (y before z when facing x). */
    halfSize: [number, number];
    radiance: Rgb;
}

export interface Sphere {
    centre: Vec3;
    radius: number;
    radiance: Rgb;
}

/** A direction the test aims cone axes around, and how wide the thing there looks. */
export interface Aim {
    /** Angle around the polar (z) axis, in degrees, from +x towards +y. */
    azimuth: number;
    /** Angle above the xy plane, in degrees. */
    elevation: number;
    /** Half the angle the thing aimed at covers, in degrees. Axes are spread in steps of it. */
    angularHalfSize: number;
}

export interface Scene {
    name: string;
    rectangles: readonly Rectangle[];
    spheres: readonly Sphere[];
    /** Radiance of rays that hit nothing. */
    sky: Rgb;
    /** Where the cone axes go. */
    aims: readonly Aim[];
    /** The radiance errors are a share of: the brightest channel of the scene's emitters. */
    scale: number;
}

export interface Hit {
    /** Distance to the nearest surface, or `MISS_DISTANCE` for a ray that hit nothing. */
    distance: number;
    radiance: Rgb;
}

/** Nearest positive ray distance to a rectangle, or Infinity. */
function hitRectangle(rectangle: Rectangle, origin: Vec3, direction: Vec3): number {
    const normalAxis = AXIS_INDEX[rectangle.facing];
    // A ray parallel to the plane never crosses it.
    if (Math.abs(direction[normalAxis]) < 1e-12) return Infinity;
    const distance = (rectangle.centre[normalAxis] - origin[normalAxis]) / direction[normalAxis];
    if (!(distance > 0)) return Infinity;
    const inPlaneAxes = [0, 1, 2].filter((axis) => axis !== normalAxis);
    for (const [index, axis] of inPlaneAxes.entries()) {
        const along = origin[axis] + direction[axis] * distance - rectangle.centre[axis];
        if (Math.abs(along) > rectangle.halfSize[index]) return Infinity;
    }
    return distance;
}

/** Nearest positive ray distance to a sphere's surface, or Infinity. A ray starting inside hits the far side. */
function hitSphere(sphere: Sphere, origin: Vec3, direction: Vec3): number {
    const toCentre = [sphere.centre[0] - origin[0], sphere.centre[1] - origin[1], sphere.centre[2] - origin[2]];
    const along = toCentre[0] * direction[0] + toCentre[1] * direction[1] + toCentre[2] * direction[2];
    const centreDistanceSquared = toCentre[0] ** 2 + toCentre[1] ** 2 + toCentre[2] ** 2;
    const discriminant = along * along - (centreDistanceSquared - sphere.radius * sphere.radius);
    if (discriminant < 0) return Infinity;
    const halfChord = Math.sqrt(discriminant);
    if (along - halfChord > 0) return along - halfChord;
    return along + halfChord > 0 ? along + halfChord : Infinity;
}

/** What a ray from `origin` along the unit `direction` sees first. */
export function traceScene(scene: Scene, origin: Vec3, direction: Vec3): Hit {
    let nearest: Hit = { distance: Infinity, radiance: scene.sky };
    for (const rectangle of scene.rectangles) {
        const distance = hitRectangle(rectangle, origin, direction);
        if (distance < nearest.distance) nearest = { distance, radiance: rectangle.radiance };
    }
    for (const sphere of scene.spheres) {
        const distance = hitSphere(sphere, origin, direction);
        if (distance < nearest.distance) nearest = { distance, radiance: sphere.radiance };
    }
    return nearest.distance === Infinity ? { distance: MISS_DISTANCE, radiance: scene.sky } : nearest;
}

export const degrees = (angle: number): number => (angle * Math.PI) / 180;

/** Unit direction at an azimuth and elevation in degrees. */
export function directionAt(azimuth: number, elevation: number): Vec3 {
    const cosElevation = Math.cos(degrees(elevation));
    return [cosElevation * Math.cos(degrees(azimuth)), cosElevation * Math.sin(degrees(azimuth)), Math.sin(degrees(elevation))];
}

/**
 * A rectangle facing x, centred in a direction from the origin at a
 * distance, and as wide as `angularHalfSize` degrees seen square on. Seen
 * at the azimuth it is a little narrower around z, which does not matter
 * here: the reference casts rays against the rectangle itself.
 */
export function rectangleToward(aim: Aim, distance: number, radiance: Rgb): Rectangle {
    const direction = directionAt(aim.azimuth, aim.elevation);
    const half = distance * Math.tan(degrees(aim.angularHalfSize));
    return { facing: 'x', centre: [direction[0] * distance, direction[1] * distance, direction[2] * distance], halfSize: [half, half], radiance };
}

/**
 * Offsets of the cone axes from an aim, in units of its angular half-size,
 * as (azimuth, elevation). Inside the thing (|offset| < 1), on its edge (about
 * 1) and beside it at growing distances, so cones hit, graze and miss it.
 */
const AXIS_OFFSETS: readonly (readonly [number, number])[] = [
    [0, 0], [0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5],
    [0.9, 0], [1, 0], [1.1, 0], [0, 1], [0, -1.1], [1, 1], [-1, -1],
    [1.5, 0], [-1.5, 0.5], [2, 0], [0, 2], [-3, 0], [0, -3], [4, 4], [6, 0], [-6, -2],
];

/** Evenly spread unit directions (a Fibonacci lattice), so the study needs no random numbers. */
export function sphereLattice(count: number): Vec3[] {
    const golden = Math.PI * (3 - Math.sqrt(5));
    return Array.from({ length: count }, (_, index) => {
        const z = 1 - (2 * (index + 0.5)) / count;
        const ringRadius = Math.sqrt(1 - z * z);
        return [ringRadius * Math.cos(index * golden), ringRadius * Math.sin(index * golden), z] as const;
    });
}

/** The cone axes of a scene: `AXIS_OFFSETS` around each aim, and `elsewhere` directions spread over the sphere. */
export function sceneAxes(scene: Scene, elsewhere: number): Vec3[] {
    const aimed = scene.aims.flatMap((aim) =>
        AXIS_OFFSETS.map(([azimuth, elevation]) => directionAt(aim.azimuth + azimuth * aim.angularHalfSize, aim.elevation + elevation * aim.angularHalfSize)),
    );
    return [...aimed, ...sphereLattice(elsewhere)];
}

// ---------------------------------------------------------------------------
// The probe: deposit and merge
// ---------------------------------------------------------------------------

/**
 * Fills one probe's directions in every cascade the way the solver's deposit
 * would, with `raysPerSide`² rays in each direction of the last cascade.
 *
 * Rays go out from `origin` over the whole sphere, on a regular grid in each
 * last-cascade bin of the equal-area square (`directions.ts`): equal area
 * there is equal solid angle, so the grid is uniform over directions and
 * every cascade's bin gets the same number of rays (4× more per cascade
 * nearer). A ray's hit distance picks its cascade (`cascadeOfDistance()`);
 * it adds its radiance there, counts as passed in the nearer cascades and
 * adds nothing farther (`depositFor()`). A ray that hits nothing lands in the
 * last cascade with the sky's radiance, as in the solver.
 *
 * Every cascade's rays start at the same point. In the solver a cascade's
 * probe sits at its own cell's centre; one shared point keeps the study to
 * the lookup alone.
 */
export function fillProbe(settings: SplitRcSettings, scene: Scene, origin: Vec3, raysPerSide: number): BinSums[][] {
    const last = settings.cascades - 1;
    const sums: BinSums[][] = Array.from({ length: settings.cascades }, (_, cascade) =>
        Array.from({ length: directionCount(settings, cascade) }, () => ({ radiance: [0, 0, 0], passed: 0, rays: 0 })),
    );
    const finestTheta = polarResolution(settings, last);
    const columns = 2 * finestTheta;
    for (let row = 0; row < finestTheta; row++) {
        for (let column = 0; column < columns; column++) {
            for (let step = 0; step < raysPerSide * raysPerSide; step++) {
                // Midpoints of a raysPerSide × raysPerSide grid inside the bin.
                const u = (column + ((step % raysPerSide) + 0.5) / raysPerSide) / columns;
                const v = (row + (Math.floor(step / raysPerSide) + 0.5) / raysPerSide) / finestTheta;
                const direction = decodeDirection([u, v], settings.directionFrame);
                const hit = traceScene(scene, origin, direction);
                const hitCascade = cascadeOfDistance(settings, PROBE_LEVEL, hit.distance);
                for (let cascade = 0; cascade < settings.cascades; cascade++) {
                    const deposit = depositFor(cascade, hitCascade);
                    if (deposit === 'nothing') continue;
                    const bin = sums[cascade][binOf(direction, polarResolution(settings, cascade), settings.directionFrame)];
                    bin.rays += 1;
                    if (deposit === 'passed') {
                        bin.passed += 1;
                    } else {
                        for (let channel = 0; channel < 3; channel++) bin.radiance[channel] += hit.radiance[channel];
                    }
                }
            }
        }
    }
    return sums;
}

/** One probe's light after the merge. */
export interface ProbeLight {
    settings: SplitRcSettings;
    /** Each cascade's own interval per direction (Jₙ and βₙ), null for a direction no ray reached. */
    intervals: (Interval | null)[][];
    /**
     * Each cascade's merged light per direction at that cascade's own
     * resolution: the light from beyond the previous cascade's interval end
     * (t₍ₙ₋₁₎) in that direction. Cascade 0's is the light of the whole ray.
     */
    merged: Merged[][];
    /**
     * What `mergeCascades()` stores: cascade 0 at full resolution, every
     * other cascade pre-averaged to the directions of the one before.
     */
    stored: Merged[][];
}

/**
 * Merges one probe's cascades with `mergeCascades()` (Eq. 6 and 7).
 *
 * The merge interpolates between the eight probes of the next cascade around
 * a probe. Here there is one probe a cascade, all in cell (0, 0, 0): that
 * cell is one of the eight around (0, 0, 0) and the others are missing, and
 * the sparse interpolation divides by the weight of those present. So each
 * cascade reads only this probe's next cascade, which is "this probe as all
 * eight of them".
 *
 * `mergeCascades()` keeps only cascade 0 at full resolution. The cone lookup
 * also reads the merged light of the farther cascades at their own
 * resolution, so that is redone here with the same rule: a direction's own
 * interval plus its transmittance times what the merge stored as the light
 * beyond it (`mergeDirection()`).
 */
export function mergeProbe(settings: SplitRcSettings, sums: readonly BinSums[][]): ProbeLight {
    const key = keyOf(PROBE_CELL, PROBE_LEVEL);
    const cascades = sums.map((bins) => {
        // Rays seen only weighs probes against each other; with one probe any positive count gives the same result.
        const probe: MergeProbe = { cell: PROBE_CELL, level: PROBE_LEVEL, raysSeen: 1, bins };
        return new Map([[key, probe]]);
    });
    const stored = mergeCascades(settings, cascades).map((cascade) => cascade.get(key)!);
    const intervals = sums.map((bins) => bins.map(binInterval));
    const last = settings.cascades - 1;
    const merged = intervals.map((bins, cascade) =>
        bins.map((interval, bin) => mergeDirection(interval, cascade === last ? null : [{ weight: 1, merged: stored[cascade + 1][bin] }])),
    );
    return { settings, intervals, merged, stored };
}

// ---------------------------------------------------------------------------
// Looking a cone up
// ---------------------------------------------------------------------------

/** Solid angle of a cone of half-angle `halfAngle` radians: 2π(1 − cos a). */
export function coneSolidAngle(halfAngle: number): number {
    return 2 * Math.PI * (1 - Math.cos(halfAngle));
}

/** Solid angle of one direction (bin) of a cascade: the whole sphere over its directions. */
export function binSolidAngle(settings: SplitRcSettings, cascade: number): number {
    return (4 * Math.PI) / directionCount(settings, cascade);
}

/**
 * Where a cone's solid angle falls among the cascades' bin solid angles, as
 * a continuous cascade number: 0 where it equals a first-cascade bin, 1 where
 * it equals a second-cascade bin, and so on. Each cascade's bins are 4× (the
 * branching factor) smaller, so this is a logarithm in that base. Clamped to
 * the cascades there are: a cone wider than a first-cascade bin gets 0.
 */
export function continuousCascade(settings: SplitRcSettings, halfAngle: number): number {
    const branching = directionCount(settings, 1) / directionCount(settings, 0);
    const index = Math.log(binSolidAngle(settings, 0) / coneSolidAngle(halfAngle)) / Math.log(branching);
    return Math.min(Math.max(index, 0), settings.cascades - 1);
}

/** The cascade whose bin solid angle is closest to the cone's, measured as a ratio (variant B). */
export function closestCascade(settings: SplitRcSettings, halfAngle: number): number {
    return Math.round(continuousCascade(settings, halfAngle));
}

/** The two cascades whose bin solid angles bracket the cone's, with blend weights in the logarithm of solid angle (variant D). */
export function bracketingCascades(settings: SplitRcSettings, halfAngle: number): { cascade: number; weight: number }[] {
    const index = continuousCascade(settings, halfAngle);
    const lower = Math.min(Math.floor(index), settings.cascades - 2);
    const toUpper = index - lower;
    return [
        { cascade: lower, weight: 1 - toUpper },
        { cascade: lower + 1, weight: toUpper },
    ].filter(({ weight }) => weight > 0);
}

const addScaled = (sum: Rgb, value: Rgb, factor: number): void => {
    for (let channel = 0; channel < 3; channel++) sum[channel] += value[channel] * factor;
};

/** A cascade's merged light in the direction of the bin that holds `direction`. A direction no ray reached is black. */
export function nearestMerged(light: ProbeLight, cascade: number, direction: Vec3): Rgb {
    return light.merged[cascade][binOf(direction, polarResolution(light.settings, cascade), light.settings.directionFrame)] ?? [...BLACK];
}

/**
 * A cascade's merged light at `direction`, blended bilinearly between the
 * four bins whose centres surround it in the equal-area square. Columns wrap
 * around the polar axis; rows stop at the poles, where the nearest row is
 * read twice. Bins no ray reached are left out and the rest renormalised,
 * as the merge's sparse interpolation does for probes.
 */
export function bilinearMerged(light: ProbeLight, cascade: number, direction: Vec3): Rgb {
    const theta = polarResolution(light.settings, cascade);
    const columns = 2 * theta;
    const [u, v] = encodeDirection(direction, light.settings.directionFrame);
    // Bin centres sit at half-integers in bin units, so shift by half a bin to blend between centres.
    const x = u * columns - 0.5;
    const y = v * theta - 0.5;
    const leftColumn = Math.floor(x);
    const lowerRow = Math.floor(y);
    const sum: Rgb = [0, 0, 0];
    let total = 0;
    for (const [columnStep, columnWeight] of [[0, 1 - (x - leftColumn)], [1, x - leftColumn]]) {
        for (const [rowStep, rowWeight] of [[0, 1 - (y - lowerRow)], [1, y - lowerRow]]) {
            const column = (((leftColumn + columnStep) % columns) + columns) % columns;
            const row = Math.min(Math.max(lowerRow + rowStep, 0), theta - 1);
            const value = light.merged[cascade][row * columns + column];
            const weight = columnWeight * rowWeight;
            if (!value || weight === 0) continue;
            addScaled(sum, value, weight);
            total += weight;
        }
    }
    return total > 0 ? [sum[0] / total, sum[1] / total, sum[2] / total] : [...BLACK];
}

/**
 * Puts cascade `cascade`'s own interval, in the bin that holds `direction`,
 * in front of `beyond` (the light from past its far end): Jₙ + βₙ · beyond,
 * which is `mergeDirection()` with one far value.
 *
 * A bin no ray reached has no interval. Its rays all stopped nearer, but the
 * nearer cascade's wider bin may still let some light through its other
 * finer directions. That light is what the merge stored for the nearer
 * cascade's bin (the average of the finer directions that have light), so
 * that is what this returns, as the merge would.
 */
export function composeInFront(light: ProbeLight, cascade: number, direction: Vec3, beyond: Rgb): Rgb {
    const { settings } = light;
    const interval = light.intervals[cascade][binOf(direction, polarResolution(settings, cascade), settings.directionFrame)];
    const last = settings.cascades - 1;
    if (interval) return mergeDirection(interval, cascade === last ? null : [{ weight: 1, merged: beyond }])!;
    if (cascade === 0) return [...BLACK];
    return light.stored[cascade][binOf(direction, polarResolution(settings, cascade - 1), settings.directionFrame)] ?? [...BLACK];
}

/** What a variant read for one cone: the light, and the cascades whose merged light it used. */
export interface Lookup {
    light: Rgb;
    cascades: number[];
}

export interface ConeVariant {
    /** One letter, for the table. */
    name: string;
    description: string;
    look(light: ProbeLight, axis: Vec3, halfAngle: number): Lookup;
}

/**
 * The ways of looking a cone up that the study compares. `halfAngle` is in
 * radians; `axis` is a unit direction.
 */
export const CONE_VARIANTS: readonly ConeVariant[] = [
    {
        name: 'A',
        description: "cascade 0's merged light, nearest direction, whatever the cone",
        look: (light, axis) => ({ light: nearestMerged(light, 0, axis), cascades: [0] }),
    },
    {
        name: 'B',
        description: "the cascade whose bin solid angle is closest to the cone's (as a ratio); its merged light, nearest direction",
        look: (light, axis, halfAngle) => {
            const cascade = closestCascade(light.settings, halfAngle);
            return { light: nearestMerged(light, cascade, axis), cascades: [cascade] };
        },
    },
    {
        name: 'C',
        description: 'as B, blending bilinearly between the four nearest directions of that cascade',
        look: (light, axis, halfAngle) => {
            const cascade = closestCascade(light.settings, halfAngle);
            return { light: bilinearMerged(light, cascade, axis), cascades: [cascade] };
        },
    },
    {
        name: 'D',
        description: "as C in the two cascades whose bin solid angles bracket the cone's, blended by where the cone falls between them in log solid angle",
        look: (light, axis, halfAngle) => {
            const sum: Rgb = [0, 0, 0];
            const pair = bracketingCascades(light.settings, halfAngle);
            for (const { cascade, weight } of pair) addScaled(sum, bilinearMerged(light, cascade, axis), weight);
            return { light: sum, cascades: pair.map(({ cascade }) => cascade) };
        },
    },
    {
        name: 'E',
        description:
            "Chandra's mirror lookup: the last cascade's own interval at the axis, then each nearer cascade's own interval composed in front (J + β · beyond), each at its own bin around the axis; no cone",
        look: (light, axis) => {
            let beyond: Rgb = [...BLACK];
            for (let cascade = light.settings.cascades - 1; cascade >= 0; cascade--) beyond = composeInFront(light, cascade, axis, beyond);
            return { light: beyond, cascades: [] };
        },
    },
    {
        name: 'F',
        description:
            "not asked for: C's merged light in B's cascade, with every nearer cascade's own interval composed in front as in E, so what lies nearer than that cascade's interval is not lost",
        look: (light, axis, halfAngle) => {
            const chosen = closestCascade(light.settings, halfAngle);
            let beyond = bilinearMerged(light, chosen, axis);
            for (let cascade = chosen - 1; cascade >= 0; cascade--) beyond = composeInFront(light, cascade, axis, beyond);
            return { light: beyond, cascades: [chosen] };
        },
    },
];

// ---------------------------------------------------------------------------
// The reference
// ---------------------------------------------------------------------------

/** Two unit vectors at right angles to each other and to `axis`. */
function tangentFrame(axis: Vec3): [Vec3, Vec3] {
    // Cross with whichever world axis is least parallel, so the tangent never shrinks to nothing.
    const helper: Vec3 = Math.abs(axis[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const raw = cross(helper, axis);
    const length = Math.hypot(...raw);
    const tangent: Vec3 = [raw[0] / length, raw[1] / length, raw[2] / length];
    return [tangent, cross(axis, tangent)];
}

/**
 * The plain average of the scene's radiance over the directions within a
 * cone (uniform over solid angle), seen from `origin`. Brute force.
 *
 * On a spherical cap the height cos θ is uniform over area (as in
 * `directions.ts`), so a grid of `rings` heights from cos a to 1 by
 * `segments` angles around the axis, at cell midpoints, has equal solid
 * angle per ray. Each ring's angles are shifted by a golden-ratio step so
 * rays don't line up into spokes that could all miss a thin emitter.
 */
export function coneReference(scene: Scene, origin: Vec3, axis: Vec3, halfAngle: number, rings: number, segments: number): Rgb {
    const [tangent, bitangent] = tangentFrame(axis);
    const lowestHeight = Math.cos(halfAngle);
    const goldenStep = (Math.sqrt(5) - 1) / 2;
    const sum: Rgb = [0, 0, 0];
    for (let ring = 0; ring < rings; ring++) {
        const height = 1 - ((ring + 0.5) / rings) * (1 - lowestHeight);
        const radius = Math.sqrt(Math.max(0, 1 - height * height));
        const shift = (ring * goldenStep) % 1;
        for (let segment = 0; segment < segments; segment++) {
            const angle = (2 * Math.PI * (segment + shift)) / segments;
            const across = radius * Math.cos(angle);
            const up = radius * Math.sin(angle);
            const direction: Vec3 = [
                tangent[0] * across + bitangent[0] * up + axis[0] * height,
                tangent[1] * across + bitangent[1] * up + axis[1] * height,
                tangent[2] * across + bitangent[2] * up + axis[2] * height,
            ];
            addScaled(sum, traceScene(scene, origin, direction).radiance, 1);
        }
    }
    const count = rings * segments;
    return [sum[0] / count, sum[1] / count, sum[2] / count];
}

/** The largest channel of the absolute difference, as a share of `scale`. */
export function errorShare(value: Rgb, reference: Rgb, scale: number): number {
    return Math.max(...[0, 1, 2].map((channel) => Math.abs(value[channel] - reference[channel]))) / scale;
}
