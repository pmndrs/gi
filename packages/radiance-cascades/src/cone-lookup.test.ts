/**
 * SRC.6b: rough reflections by a cone lookup into one probe's cascades,
 * compared with a brute-force cone average (see `cone-lookup.ts`).
 *
 * Four small scenes, cone half-angles of 2 to 40 degrees, a few dozen cone
 * axes a scene. For each scene and half-angle the table gives each variant's
 * mean and largest absolute error over the axes, as a percentage of the
 * scene's emitter radiance, and which cascades B, C and D read.
 *
 * The test prints the table and asserts only what holds by construction.
 * Which variant is better is the finding, not an assertion.
 */

import { describe, expect, it } from 'vitest';
import { cascadeOfDistance, intervalEnds } from './cells.ts';
import {
    bracketingCascades, closestCascade, coneReference, coneSolidAngle, CONE_VARIANTS, continuousCascade, binSolidAngle, degrees, directionAt,
    errorShare, fillProbe, mergeProbe, PROBE_LEVEL, rectangleToward, sceneAxes, type Aim, type ProbeLight, type Rgb, type Scene,
} from './cone-lookup.ts';
import { childBins, type Vec3 } from './directions.ts';
import { averageMerged } from './merge-rule.ts';
import { directionCount, polarResolution, resolveSplitRcSettings } from './settings.ts';

const settings = resolveSplitRcSettings();
const LAST = settings.cascades - 1;
const ORIGIN: Vec3 = [0, 0, 0];
/** Far ends of the first three cascades' intervals: about 0.10, 0.40 and 1.60 at the default settings. */
const ENDS = intervalEnds(settings, PROBE_LEVEL);

/** Rays a side in each last-cascade direction: 1,024 rays there, 16,384 in each first-cascade direction. */
const RAYS_PER_SIDE = 32;
/** The reference's grid over a cone: 16,384 rays a cone. */
const REFERENCE_RINGS = 128;
const REFERENCE_SEGMENTS = 128;
/** Directions spread over the whole sphere added to each scene's axes, mostly missing its emitters. */
const ELSEWHERE_AXES = 8;
const HALF_ANGLES_DEGREES = [2, 5, 10, 20, 40];

const BLACK: Rgb = [0, 0, 0];
const WHITE: Rgb = [1, 1, 1];
const RED: Rgb = [1, 0.2, 0.1];
const BLUE: Rgb = [0.1, 0.3, 1];

/** Off the poles and off the bins' edges and centres, so no scene sits on a special direction of the layout. */
const EMITTER_AIM: Aim = { azimuth: 17, elevation: 7, angularHalfSize: 4 };
const OCCLUDER_AIM: Aim = { azimuth: 17, elevation: 7, angularHalfSize: 8 };
const RED_AIM: Aim = { azimuth: 13, elevation: 7, angularHalfSize: 4 };
const BLUE_AIM: Aim = { azimuth: 21, elevation: 7, angularHalfSize: 4 };

/** Distances, each chosen inside one cascade's interval. */
const FAR = 3; // last cascade (beyond about 1.6)
const NEAR = 0.08; // first cascade (up to about 0.10)
const OCCLUDER_DISTANCE = 0.07; // first cascade
const WALL_DISTANCE = 2.5; // last cascade
const RED_DISTANCE = 0.3; // second cascade (about 0.10 to 0.40)
const BLUE_DISTANCE = 2; // last cascade

const scenes: Scene[] = [
    {
        name: 'far emitter',
        rectangles: [rectangleToward(EMITTER_AIM, FAR, WHITE)],
        spheres: [],
        sky: BLACK,
        aims: [EMITTER_AIM],
        scale: 1,
    },
    {
        // The same rectangle as seen from the probe, moved in: scaled down so it covers the same angle.
        name: 'near emitter',
        rectangles: [rectangleToward(EMITTER_AIM, NEAR, WHITE)],
        spheres: [],
        sky: BLACK,
        aims: [EMITTER_AIM],
        scale: 1,
    },
    {
        name: 'near occluder',
        rectangles: [
            rectangleToward(OCCLUDER_AIM, OCCLUDER_DISTANCE, BLACK),
            { ...rectangleToward(OCCLUDER_AIM, WALL_DISTANCE, WHITE), halfSize: [4, 4] },
        ],
        spheres: [],
        sky: BLACK,
        aims: [OCCLUDER_AIM],
        scale: 1,
    },
    {
        name: 'two colours',
        rectangles: [rectangleToward(RED_AIM, RED_DISTANCE, RED), rectangleToward(BLUE_AIM, BLUE_DISTANCE, BLUE)],
        spheres: [],
        sky: BLACK,
        aims: [RED_AIM, BLUE_AIM],
        scale: 1,
    },
];

/** Errors of one variant over a scene's axes at one half-angle. */
interface VariantErrors {
    mean: number;
    largest: number;
    cascades: Set<number>;
}

interface Row {
    scene: string;
    halfAngle: number;
    byVariant: VariantErrors[];
}

function measure(scene: Scene, light: ProbeLight, halfAngleDegrees: number): Row {
    const halfAngle = degrees(halfAngleDegrees);
    const axes = sceneAxes(scene, ELSEWHERE_AXES);
    const byVariant = CONE_VARIANTS.map(() => ({ mean: 0, largest: 0, cascades: new Set<number>() }));
    for (const axis of axes) {
        const reference = coneReference(scene, ORIGIN, axis, halfAngle, REFERENCE_RINGS, REFERENCE_SEGMENTS);
        CONE_VARIANTS.forEach((variant, index) => {
            const lookup = variant.look(light, axis, halfAngle);
            const error = errorShare(lookup.light, reference, scene.scale);
            const errors = byVariant[index];
            errors.mean += error / axes.length;
            errors.largest = Math.max(errors.largest, error);
            lookup.cascades.forEach((cascade) => errors.cascades.add(cascade));
        });
    }
    return { scene: scene.name, halfAngle: halfAngleDegrees, byVariant };
}

const percent = (share: number) => (share * 100).toFixed(1);

function table(rows: readonly Row[]): string {
    const sceneWidth = 15;
    const cellWidth = 12;
    const used = (row: Row, name: string) => [...row.byVariant[CONE_VARIANTS.findIndex((variant) => variant.name === name)].cascades].join('+');
    const header =
        'scene'.padEnd(sceneWidth) + 'cone'.padStart(5) + 'B,C,F'.padStart(7) + 'D'.padStart(5) +
        CONE_VARIANTS.map((variant) => `${variant.name} mean/max`.padStart(cellWidth)).join('');
    const lines = rows.map(
        (row) =>
            row.scene.padEnd(sceneWidth) + `${row.halfAngle}°`.padStart(5) + used(row, 'B').padStart(7) + used(row, 'D').padStart(5) +
            row.byVariant.map(({ mean, largest }) => `${percent(mean)}/${percent(largest)}`.padStart(cellWidth)).join(''),
    );
    const legend = CONE_VARIANTS.map((variant) => `${variant.name}: ${variant.description}`);
    return [header, ...lines, '', 'Errors are % of the emitter radiance, mean/largest over the axes. Columns B,C,F and D: the cascades read.', ...legend].join('\n');
}

const expectRgbCloseTo = (value: Rgb, expected: Rgb, digits: number) => value.forEach((channel, index) => expect(channel).toBeCloseTo(expected[index], digits));

describe('Split RC cone lookup for rough reflections (SRC.6b)', () => {
    it('places every scene\'s surfaces in the cascade it is meant to test', () => {
        expect(cascadeOfDistance(settings, PROBE_LEVEL, FAR)).toBe(LAST);
        expect(cascadeOfDistance(settings, PROBE_LEVEL, WALL_DISTANCE)).toBe(LAST);
        expect(cascadeOfDistance(settings, PROBE_LEVEL, BLUE_DISTANCE)).toBe(LAST);
        expect(cascadeOfDistance(settings, PROBE_LEVEL, RED_DISTANCE)).toBe(1);
        // The nearest and farthest points of the near rectangles are both inside the first interval.
        for (const rectangle of [scenes[1].rectangles[0], scenes[2].rectangles[0]]) {
            const corner = Math.hypot(rectangle.centre[0], Math.abs(rectangle.centre[1]) + rectangle.halfSize[0], Math.abs(rectangle.centre[2]) + rectangle.halfSize[1]);
            expect(corner).toBeLessThan(ENDS[0]);
        }
    });

    it('picks the cascade whose bins are as wide as the cone, and blends the pair around it', () => {
        for (let cascade = 0; cascade < settings.cascades; cascade++) {
            // The half-angle of a cone exactly as large as one of this cascade's bins.
            const halfAngle = Math.acos(1 - binSolidAngle(settings, cascade) / (2 * Math.PI));
            expect(coneSolidAngle(halfAngle)).toBeCloseTo(binSolidAngle(settings, cascade), 12);
            expect(continuousCascade(settings, halfAngle)).toBeCloseTo(cascade, 9);
            expect(closestCascade(settings, halfAngle)).toBe(cascade);
            const pair = bracketingCascades(settings, halfAngle);
            expect(pair.reduce((total, { weight }) => total + weight, 0)).toBeCloseTo(1, 12);
        }
        // Wider than a first-cascade bin, or narrower than a last-cascade one: the end cascade alone.
        expect(bracketingCascades(settings, degrees(60))).toEqual([{ cascade: 0, weight: 1 }]);
        expect(bracketingCascades(settings, degrees(0.5))).toEqual([{ cascade: LAST, weight: 1 }]);
    });

    it('redoes the merge at full resolution consistently with mergeCascades()', () => {
        const light = mergeProbe(settings, fillProbe(settings, scenes[3], ORIGIN, 4));
        expect(light.merged[0]).toEqual(light.stored[0]);
        for (let cascade = 1; cascade < settings.cascades; cascade++) {
            const finerTheta = polarResolution(settings, cascade - 1);
            for (let bin = 0; bin < directionCount(settings, cascade - 1); bin++) {
                expect(averageMerged(childBins(bin, finerTheta).map((child) => light.merged[cascade][child]))).toEqual(light.stored[cascade][bin]);
            }
        }
    });

    it('gives the radiance of a uniform sky back from every variant and every cone', () => {
        const sky: Rgb = [0.7, 0.4, 0.2];
        const uniform: Scene = { name: 'sky', rectangles: [], spheres: [], sky, aims: [EMITTER_AIM], scale: 1 };
        const light = mergeProbe(settings, fillProbe(settings, uniform, ORIGIN, 2));
        for (const axis of sceneAxes(uniform, ELSEWHERE_AXES)) {
            for (const halfAngle of HALF_ANGLES_DEGREES.map(degrees)) {
                expectRgbCloseTo(coneReference(uniform, ORIGIN, axis, halfAngle, 8, 8), sky, 12);
                for (const variant of CONE_VARIANTS) expectRgbCloseTo(variant.look(light, axis, halfAngle).light, sky, 12);
            }
        }
    });

    it('gives a scene of one radiance at every distance back from the variants that compose the nearer cascades', () => {
        // Surfaces in every cascade's interval, all as bright as the sky. A, E and F keep every
        // nearer interval, so they give the one radiance. B, C and D read one cascade's merged
        // light alone, which knows nothing nearer than that cascade's interval: not asserted.
        const glow: Rgb = [0.5, 0.5, 0.5];
        const thirdCascadeDistance = 1; // between about 0.40 and 1.60
        const [x, y, z] = directionAt(-60, 10);
        const uniform: Scene = {
            name: 'one radiance',
            rectangles: [rectangleToward(EMITTER_AIM, NEAR, glow), rectangleToward(RED_AIM, RED_DISTANCE, glow)],
            spheres: [{ centre: [x * thirdCascadeDistance, y * thirdCascadeDistance, z * thirdCascadeDistance], radius: 0.3, radiance: glow }],
            sky: glow,
            aims: [EMITTER_AIM, RED_AIM],
            scale: 1,
        };
        const light = mergeProbe(settings, fillProbe(settings, uniform, ORIGIN, 4));
        for (const axis of sceneAxes(uniform, ELSEWHERE_AXES)) {
            for (const halfAngle of HALF_ANGLES_DEGREES.map(degrees)) {
                for (const variant of CONE_VARIANTS.filter(({ name }) => ['A', 'E', 'F'].includes(name))) {
                    expectRgbCloseTo(variant.look(light, axis, halfAngle).light, glow, 12);
                }
            }
        }
    });

    it('checks the reference against cones whose answer is known', () => {
        // A cone wholly inside an emitter: its radiance.
        const wall: Scene = { name: 'wall', rectangles: [{ facing: 'x', centre: [2, 0, 0], halfSize: [3, 3], radiance: WHITE }], spheres: [], sky: BLACK, aims: [], scale: 1 };
        expectRgbCloseTo(coneReference(wall, ORIGIN, [1, 0, 0], degrees(20), 32, 32), WHITE, 12);
        // A sphere of angular radius ρ centred in a wider cone of half-angle a covers (1 − cos ρ) / (1 − cos a) of it.
        const distance = 2;
        const radius = 0.2;
        const ball: Scene = { name: 'ball', rectangles: [], spheres: [{ centre: [0, distance, 0], radius, radiance: WHITE }], sky: BLACK, aims: [], scale: 1 };
        const cosRho = Math.sqrt(1 - (radius / distance) ** 2);
        for (const halfAngleDegrees of HALF_ANGLES_DEGREES.filter((angle) => degrees(angle) > Math.acos(cosRho))) {
            const halfAngle = degrees(halfAngleDegrees);
            const exact = (1 - cosRho) / (1 - Math.cos(halfAngle));
            const reference = coneReference(ball, ORIGIN, [0, 1, 0], halfAngle, REFERENCE_RINGS, REFERENCE_SEGMENTS);
            // The sphere's edge is a circle round the axis, so it falls inside one ring of the grid, which
            // holds 1 / rings of the cone's rays: at most that much can be counted on the wrong side.
            expect(Math.abs(reference[0] - exact)).toBeLessThanOrEqual(1 / REFERENCE_RINGS);
        }
    });

    it('measures each variant against the brute-force cone average', { timeout: 600_000 }, () => {
        const rows: Row[] = [];
        for (const scene of scenes) {
            const light = mergeProbe(settings, fillProbe(settings, scene, ORIGIN, RAYS_PER_SIDE));
            for (const halfAngle of HALF_ANGLES_DEGREES) rows.push(measure(scene, light, halfAngle));
        }
        for (const row of rows) {
            for (const { mean, largest } of row.byVariant) {
                expect(Number.isFinite(mean)).toBe(true);
                expect(Number.isFinite(largest)).toBe(true);
            }
        }
        // How far the reference itself is from one with four times the rays, on the scenes with the finest edges.
        let referenceGap = 0;
        for (const scene of [scenes[0], scenes[2]]) {
            for (const axis of sceneAxes(scene, 0)) {
                for (const halfAngle of HALF_ANGLES_DEGREES.map(degrees)) {
                    const coarse = coneReference(scene, ORIGIN, axis, halfAngle, REFERENCE_RINGS, REFERENCE_SEGMENTS);
                    const fine = coneReference(scene, ORIGIN, axis, halfAngle, 2 * REFERENCE_RINGS, 2 * REFERENCE_SEGMENTS);
                    referenceGap = Math.max(referenceGap, errorShare(coarse, fine, scene.scale));
                }
            }
        }
        console.log(`\n${table(rows)}\n\nLargest gap between the reference and one with 4x the rays: ${percent(referenceGap)}%\n`);
    });
});
