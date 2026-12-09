/**
 * SRC.6a: ways to store one first-cascade probe's irradiance, compared on
 * the CPU (PLAN phase 3, "A better irradiance map").
 *
 * For one probe alone (no blending between probes, no levels of detail),
 * a set of test lights is sampled into the probe's 32 directions, and each
 * way of storing the irradiance is read at a few thousand normals. Each read
 * is compared with two references:
 *
 * - R1, the exact cosine-weighted sum over the same 32 directions
 *   (`directIrradiance()`). Its gap to a method is the storage's own error.
 * - R2, the true irradiance of the continuous light. Its gap includes the
 *   error of having only 32 directions, which no storage removes.
 *
 * Errors are a share of the light's range: the largest minus the smallest
 * true irradiance over the normals, per colour channel; the table gives the
 * worst channel. The uniform light has no range, so its errors are a share
 * of its irradiance instead.
 *
 * The test prints the table and asserts only what holds by construction.
 * Which method is better is the finding, not an assertion.
 */

import { describe, expect, it } from 'vitest';
import { decodeDirection, binDirection, type Vec3 } from './directions.ts';
import {
    directIrradiance, foldedOctahedralTexel, octahedralIrradianceMap, octahedralTexelDirection, octahedralTexelsAround,
    basisAtPatchCentre, basisOverPatch, projectSphericalHarmonics, readOctahedralIrradiance, sphericalHarmonicBasis, sphericalHarmonicIrradiance, SPHERICAL_HARMONIC_COEFFICIENTS, STUDIED_FRAME, type Rgb,
} from './irradiance-storage.ts';
import { IRRADIANCE_SIZE, IRRADIANCE_TEXELS } from './layout.ts';
import type { Merged } from './merge-rule.ts';
import { directionCount, polarResolution, resolveSplitRcSettings } from './settings.ts';
import { irradianceMap, octahedralTexel, texelDirection, texelsAround } from './shading-rule.ts';

const settings = resolveSplitRcSettings();
const theta = polarResolution(settings, 0);
const bins = directionCount(settings, 0);

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (v: Vec3): Vec3 => {
    const length = Math.hypot(v[0], v[1], v[2]);
    return [v[0] / length, v[1] / length, v[2] / length];
};
const scale = (colour: Vec3, factor: number): Rgb => [colour[0] * factor, colour[1] * factor, colour[2] * factor];
const degrees = (angle: number) => (angle * Math.PI) / 180;

/** Evenly spread unit directions (a Fibonacci lattice), so the comparison needs no random numbers. */
function sphereLattice(count: number): Vec3[] {
    const golden = Math.PI * (3 - Math.sqrt(5));
    return Array.from({ length: count }, (_, index) => {
        const z = 1 - (2 * (index + 0.5)) / count;
        const ringRadius = Math.sqrt(1 - z * z);
        return [ringRadius * Math.cos(index * golden), ringRadius * Math.sin(index * golden), z] as const;
    });
}

/** The surface normals every method is read at. */
const NORMAL_COUNT = 4096;
const normals = sphereLattice(NORMAL_COUNT);

// ---------------------------------------------------------------------------
// Test lights
// ---------------------------------------------------------------------------

/** A light as a function of direction, and its true irradiance for a normal (R2). */
interface TestLight {
    name: string;
    /** Light arriving from a direction. */
    radiance: (direction: Vec3) => Rgb;
    /** ∫ radiance(ω) max(n·ω, 0) dω for a normal n. */
    irradiance: (normal: Vec3) => Rgb;
}

/**
 * Samples per side of a direction's patch when the light is averaged over it.
 * 128 x 128 points a patch: a 15-degree cone covers about 2200 of them.
 */
const PATCH_SAMPLES_PER_SIDE = 128;

/**
 * A light as the solver holds it in the first cascade: each direction holds
 * the average light over its patch of the sphere.
 *
 * The patch of a direction is its cell of the equal-area square of
 * `directions.ts`: columns of width 1 / 2Θ around z (u), rows of height 1 / Θ
 * along z (v). The map from the square to the sphere keeps area, so a
 * regular grid of points in the cell (cell midpoints of a 128 x 128 split) is
 * a regular grid in solid angle, and the plain mean of the light there is
 * the patch's average.
 */
function sampleIntoDirections(light: TestLight): Merged[] {
    const columns = 2 * theta;
    const merged: Merged[] = [];
    for (let bin = 0; bin < bins; bin++) {
        const column = bin % columns;
        const row = Math.floor(bin / columns);
        const sum: Rgb = [0, 0, 0];
        for (let rowSample = 0; rowSample < PATCH_SAMPLES_PER_SIDE; rowSample++) {
            const v = (row + (rowSample + 0.5) / PATCH_SAMPLES_PER_SIDE) / theta;
            for (let columnSample = 0; columnSample < PATCH_SAMPLES_PER_SIDE; columnSample++) {
                const u = (column + (columnSample + 0.5) / PATCH_SAMPLES_PER_SIDE) / columns;
                const radiance = light.radiance(decodeDirection([u, v], STUDIED_FRAME));
                for (let channel = 0; channel < 3; channel++) sum[channel] += radiance[channel];
            }
        }
        merged.push(scale(sum, 1 / PATCH_SAMPLES_PER_SIDE ** 2));
    }
    return merged;
}

/** Two unit vectors at right angles to `axis` and to each other. */
function frameAround(axis: Vec3): [Vec3, Vec3] {
    const helper: Vec3 = Math.abs(axis[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const first = unit([
        helper[1] * axis[2] - helper[2] * axis[1],
        helper[2] * axis[0] - helper[0] * axis[2],
        helper[0] * axis[1] - helper[1] * axis[0],
    ]);
    const second: Vec3 = [
        axis[1] * first[2] - axis[2] * first[1],
        axis[2] * first[0] - axis[0] * first[2],
        axis[0] * first[1] - axis[1] * first[0],
    ];
    return [first, second];
}

/** Rings and steps around them of the quadrature over a cap of the sphere. */
const CAP_RINGS = 64;
const CAP_STEPS_AROUND = 256;

/**
 * ∫ over the cap of half-angle `halfAngle` around `centre` of max(n·ω, 0) dω,
 * by quadrature: the cap split into rings of equal area (even steps in the
 * cosine to the centre) and even steps around, one point at the middle of
 * each piece.
 */
function capCosineIntegralByQuadrature(normal: Vec3, centre: Vec3, halfAngle: number): number {
    const [first, second] = frameAround(centre);
    const lowestCosine = Math.cos(halfAngle);
    const pieceSolidAngle = (2 * Math.PI * (1 - lowestCosine)) / (CAP_RINGS * CAP_STEPS_AROUND);
    const normalAlongCentre = dot(normal, centre);
    const normalAlongFirst = dot(normal, first);
    const normalAlongSecond = dot(normal, second);
    let sum = 0;
    for (let ring = 0; ring < CAP_RINGS; ring++) {
        const cosine = lowestCosine + ((ring + 0.5) / CAP_RINGS) * (1 - lowestCosine);
        const sine = Math.sqrt(1 - cosine * cosine);
        for (let step = 0; step < CAP_STEPS_AROUND; step++) {
            const around = ((step + 0.5) / CAP_STEPS_AROUND) * 2 * Math.PI;
            const facing = cosine * normalAlongCentre + sine * (Math.cos(around) * normalAlongFirst + Math.sin(around) * normalAlongSecond);
            if (facing > 0) sum += facing;
        }
    }
    return sum * pieceSolidAngle;
}

/**
 * ∫ over a cap of max(n·ω, 0) dω. Where the whole cap is above the surface's
 * horizon (n·c ≥ sin α) the cosine is never clamped and the integral is
 * π sin²α (n·c); where it is all below, 0. Only a cap the horizon cuts needs
 * the quadrature.
 */
function capCosineIntegral(normal: Vec3, centre: Vec3, halfAngle: number): number {
    const facing = dot(normal, centre);
    const sine = Math.sin(halfAngle);
    if (facing >= sine) return Math.PI * sine * sine * facing;
    if (facing <= -sine) return 0;
    return capCosineIntegralByQuadrature(normal, centre, halfAngle);
}

function uniformLight(colour: Rgb): TestLight {
    return {
        name: 'uniform',
        radiance: () => colour,
        irradiance: () => scale(colour, Math.PI),
    };
}

/**
 * One colour above a plane through the probe and another below. The plane's
 * normal is tilted from z (the directions' polar axis) towards azimuth 20°,
 * so only the untilted plane lies on a boundary between directions.
 *
 * The part of a cosine lobe above a plane is π (1 + n·p) / 2: the tilted
 * surface's view of the sky.
 */
function halfSkyLight(tiltDegrees: number, above: Rgb, below: Rgb): TestLight {
    const tilt = degrees(tiltDegrees);
    const azimuth = degrees(20);
    const planeNormal: Vec3 = [Math.sin(tilt) * Math.cos(azimuth), Math.sin(tilt) * Math.sin(azimuth), Math.cos(tilt)];
    return {
        name: `half sky, ${tiltDegrees}° tilt`,
        radiance: (direction) => (dot(direction, planeNormal) > 0 ? above : below),
        irradiance: (normal) => {
            const aboveShare = (Math.PI * (1 + dot(normal, planeNormal))) / 2;
            return [0, 1, 2].map((channel) => below[channel] * Math.PI + (above[channel] - below[channel]) * aboveShare) as Rgb;
        },
    };
}

/** Bright cones of light (half-angle in degrees) on black. */
function conesLight(name: string, cones: { centre: Vec3; halfAngleDegrees: number; colour: Rgb }[]): TestLight {
    const resolved = cones.map(({ centre, halfAngleDegrees, colour }) => ({ centre, colour, halfAngle: degrees(halfAngleDegrees), lowestCosine: Math.cos(degrees(halfAngleDegrees)) }));
    return {
        name,
        radiance: (direction) => {
            const sum: Rgb = [0, 0, 0];
            for (const cone of resolved) {
                if (dot(direction, cone.centre) >= cone.lowestCosine) for (let channel = 0; channel < 3; channel++) sum[channel] += cone.colour[channel];
            }
            return sum;
        },
        irradiance: (normal) => {
            const sum: Rgb = [0, 0, 0];
            for (const cone of resolved) {
                const integral = capCosineIntegral(normal, cone.centre, cone.halfAngle);
                for (let channel = 0; channel < 3; channel++) sum[channel] += cone.colour[channel] * integral;
            }
            return sum;
        },
    };
}

/**
 * Light (1 + direction.x) times a colour. The linear part's cosine-weighted
 * integral is (2π/3) n.x, so the irradiance is π (1 + (2/3) n.x) times the colour.
 */
function gradientLight(colour: Rgb): TestLight {
    return {
        name: 'gradient 1 + x',
        radiance: (direction) => scale(colour, 1 + direction[0]),
        irradiance: (normal) => scale(colour, Math.PI * (1 + (2 / 3) * normal[0])),
    };
}

/** The narrow patch is 15° across. */
const NARROW_HALF_ANGLE_DEGREES = 7.5;
const NARROW_COLOUR: Rgb = [20, 18, 15];
const columns = 2 * theta;
/** The square's point of a corner where four directions' patches meet, and of an edge between two. */
const FOUR_PATCH_CORNER = decodeDirection([3 / columns, 3 / theta], STUDIED_FRAME);
const TWO_PATCH_EDGE = decodeDirection([3 / columns, 2.5 / theta], STUDIED_FRAME);
const LAMP_DIRECTION = unit([0.5, -0.3, 0.8]);

const lights: TestLight[] = [
    uniformLight([1, 0.5, 0.25]),
    ...[0, 30, 60, 90].map((tilt) => halfSkyLight(tilt, [0.6, 0.8, 1], [0.3, 0.2, 0.1])),
    conesLight('cone 15° on a direction', [{ centre: binDirection(9, theta, STUDIED_FRAME), halfAngleDegrees: NARROW_HALF_ANGLE_DEGREES, colour: NARROW_COLOUR }]),
    conesLight('cone 15° between 2', [{ centre: TWO_PATCH_EDGE, halfAngleDegrees: NARROW_HALF_ANGLE_DEGREES, colour: NARROW_COLOUR }]),
    conesLight('cone 15° between 4', [{ centre: FOUR_PATCH_CORNER, halfAngleDegrees: NARROW_HALF_ANGLE_DEGREES, colour: NARROW_COLOUR }]),
    conesLight('cone 15° at the pole', [{ centre: [0, 0, 1], halfAngleDegrees: NARROW_HALF_ANGLE_DEGREES, colour: NARROW_COLOUR }]),
    gradientLight([1, 0.7, 0.4]),
    conesLight('two lamps, 30° each', [
        { centre: LAMP_DIRECTION, halfAngleDegrees: 15, colour: [3, 1.5, 0.4] },
        { centre: scale(LAMP_DIRECTION, -1), halfAngleDegrees: 15, colour: [0.4, 1, 3] },
    ]),
];

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

/** A way of storing a probe's irradiance: built once from the 32 directions, read per normal. */
interface StorageMethod {
    name: string;
    build: (merged: readonly Merged[]) => (normal: Vec3) => Rgb;
    /** Colour values a probe stores (RGB only; see `bytesNote`). */
    storedRgbValues: number;
    /** Separate values a pixel fetches from one probe, and the scalars in them. */
    fetchesPerPixel: number;
    scalarsPerPixel: number;
}

function octahedralMethod(size: number): StorageMethod {
    return {
        name: `${size}x${size} map`,
        build: (merged) => {
            const map = octahedralIrradianceMap(merged, theta, size);
            return (normal) => readOctahedralIrradiance(map, normal, size);
        },
        storedRgbValues: size * size,
        fetchesPerPixel: 4,
        scalarsPerPixel: 4 * 3,
    };
}

/** Nine coefficients projected with each patch's exact integrals of the basis functions. */
const PATCH_SPHERICAL_HARMONICS = 'SH9 patch';
/** Nine coefficients projected with the basis functions' values at the patch centres. */
const CENTRE_SPHERICAL_HARMONICS = 'SH9 centre';

function sphericalHarmonicMethod(name: string, basisWeights: (bin: number, theta: number) => number[]): StorageMethod {
    return {
        name,
        build: (merged) => {
            const coefficients = projectSphericalHarmonics(merged, theta, basisWeights);
            return (normal) => sphericalHarmonicIrradiance(coefficients, normal);
        },
        storedRgbValues: SPHERICAL_HARMONIC_COEFFICIENTS,
        fetchesPerPixel: SPHERICAL_HARMONIC_COEFFICIENTS,
        scalarsPerPixel: SPHERICAL_HARMONIC_COEFFICIENTS * 3,
    };
}

const methods: StorageMethod[] = [
    {
        // Today's map, read with `shading-rule.ts` as it is.
        name: '6x6 today',
        build: (merged) => {
            const map = irradianceMap(merged, theta, STUDIED_FRAME);
            return (normal) => {
                const light: Rgb = [0, 0, 0];
                let weight = 0;
                for (const { texel, weight: bilinear } of texelsAround(normal)) {
                    for (let channel = 0; channel < 3; channel++) light[channel] += map[texel].light[channel] * bilinear;
                    weight += map[texel].weight * bilinear;
                }
                return scale(light, Math.PI / weight);
            };
        },
        storedRgbValues: IRRADIANCE_TEXELS,
        fetchesPerPixel: 4,
        scalarsPerPixel: 4 * 3,
    },
    octahedralMethod(8),
    octahedralMethod(12),
    sphericalHarmonicMethod(PATCH_SPHERICAL_HARMONICS, basisOverPatch),
    sphericalHarmonicMethod(CENTRE_SPHERICAL_HARMONICS, basisAtPatchCentre),
    {
        name: '32 direct',
        build: (merged) => (normal) => directIrradiance(merged, theta, normal),
        storedRgbValues: bins,
        fetchesPerPixel: bins,
        scalarsPerPixel: bins * 3,
    },
];

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

interface ErrorShare {
    largest: number;
    mean: number;
}

/**
 * The largest and mean absolute gap between two sets of irradiance over the
 * normals, as a share of `scaleBy` per channel, for the worst channel.
 */
function errorShare(read: readonly Rgb[], reference: readonly Rgb[], scaleBy: Rgb): ErrorShare {
    let largest = 0;
    let mean = 0;
    for (let channel = 0; channel < 3; channel++) {
        let channelLargest = 0;
        let channelSum = 0;
        for (let index = 0; index < read.length; index++) {
            const gap = Math.abs(read[index][channel] - reference[index][channel]) / scaleBy[channel];
            channelLargest = Math.max(channelLargest, gap);
            channelSum += gap;
        }
        largest = Math.max(largest, channelLargest);
        mean = Math.max(mean, channelSum / read.length);
    }
    return { largest, mean };
}

/** Per channel, the range of the true irradiance over the normals, or its value where it has no range (the uniform light). */
function lightScale(trueIrradiance: readonly Rgb[]): Rgb {
    return [0, 1, 2].map((channel) => {
        const values = trueIrradiance.map((value) => value[channel]);
        const largest = Math.max(...values);
        const range = largest - Math.min(...values);
        return range > 1e-9 * Math.abs(largest) ? range : Math.abs(largest);
    }) as Rgb;
}

interface LightResult {
    light: string;
    byMethod: { method: string; againstR1: ErrorShare; againstR2: ErrorShare; lowest: number }[];
}

function compare(): LightResult[] {
    return lights.map((light) => {
        const merged = sampleIntoDirections(light);
        const r1 = normals.map((normal) => directIrradiance(merged, theta, normal));
        const r2 = normals.map((normal) => light.irradiance(normal));
        const scaleBy = lightScale(r2);
        return {
            light: light.name,
            byMethod: methods.map((method) => {
                const read = method.build(merged);
                const values = normals.map(read);
                return {
                    method: method.name,
                    againstR1: errorShare(values, r1, scaleBy),
                    againstR2: errorShare(values, r2, scaleBy),
                    lowest: Math.min(...values.flat()),
                };
            }),
        };
    });
}

const percent = (share: number) => (share * 100).toFixed(1).padStart(5);

function table(results: readonly LightResult[]): string {
    const nameWidth = 26;
    const cellWidth = 13;
    const header = 'light'.padEnd(nameWidth) + methods.map((method) => method.name.padStart(cellWidth)).join('');
    const block = (title: string, pick: (entry: LightResult['byMethod'][number]) => ErrorShare) => [
        title,
        header,
        ...results.map((result) => result.light.padEnd(nameWidth) + result.byMethod.map((entry) => {
            const { largest, mean } = pick(entry);
            return `${percent(largest)}/${percent(mean)}`.padStart(cellWidth);
        }).join('')),
    ];
    const costRow = (label: string, value: (method: StorageMethod) => string) => label.padEnd(nameWidth) + methods.map((method) => value(method).padStart(cellWidth)).join('');
    return [
        `Largest / mean absolute error, % of the light's range (uniform: % of its value); worst colour channel; ${NORMAL_COUNT} normals.`,
        ...block('Against R1 (exact cosine sum over the 32 directions):', (entry) => entry.againstR1),
        ...block('Against R2 (true irradiance of the continuous light):', (entry) => entry.againstR2),
        'Cost per probe:',
        costRow('bytes, RGB f16', (method) => String(method.storedRgbValues * 3 * 2)),
        costRow('bytes, RGB f32', (method) => String(method.storedRgbValues * 3 * 4)),
        costRow('values fetched per pixel', (method) => String(method.fetchesPerPixel)),
        costRow('scalars read per pixel', (method) => String(method.scalarsPerPixel)),
    ].join('\n');
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe('irradiance storage, one probe (SRC.6a)', () => {
    it('uses the first cascade of the default settings: 8 x 4 = 32 directions', () => {
        expect(theta).toBe(4);
        expect(bins).toBe(32);
    });

    it('has a general octahedral map that equals shading-rule.ts at 6 x 6', () => {
        for (let texel = 0; texel < IRRADIANCE_TEXELS; texel++) {
            expect(octahedralTexelDirection(texel, IRRADIANCE_SIZE)).toEqual(texelDirection(texel));
        }
        for (let row = -1; row <= IRRADIANCE_SIZE; row++) {
            for (let column = -1; column <= IRRADIANCE_SIZE; column++) {
                expect(foldedOctahedralTexel(column, row, IRRADIANCE_SIZE)).toBe(octahedralTexel(column, row));
            }
        }
        for (const normal of normals.slice(0, 512)) {
            expect(octahedralTexelsAround(normal, IRRADIANCE_SIZE)).toEqual(texelsAround(normal));
        }
        const merged = sampleIntoDirections(lights[lights.length - 1]);
        expect(octahedralIrradianceMap(merged, theta, IRRADIANCE_SIZE)).toEqual(irradianceMap(merged, theta, STUDIED_FRAME));
    });

    it('reads a map at a texel centre as the exact sum over the 32 directions (R1)', () => {
        const merged = sampleIntoDirections(gradientLight([1, 0.7, 0.4]));
        for (const size of [6, 8, 12]) {
            const map = octahedralIrradianceMap(merged, theta, size);
            for (let texel = 0; texel < size * size; texel++) {
                const centre = octahedralTexelDirection(texel, size);
                const read = readOctahedralIrradiance(map, centre, size);
                const exact = directIrradiance(merged, theta, centre);
                for (let channel = 0; channel < 3; channel++) expect(read[channel]).toBeCloseTo(exact[channel], 9);
            }
        }
    });

    it('integrates the basis functions over each patch exactly', () => {
        // Over all patches: the integrals over the sphere, 4π Y₀₀ = 2√π for the constant and 0 for the rest.
        const total = Array.from({ length: SPHERICAL_HARMONIC_COEFFICIENTS }, () => 0);
        for (let bin = 0; bin < bins; bin++) basisOverPatch(bin, theta).forEach((value, coefficient) => (total[coefficient] += value));
        expect(total[0]).toBeCloseTo(2 * Math.sqrt(Math.PI), 12);
        for (const value of total.slice(1)) expect(Math.abs(value)).toBeLessThan(1e-12);
        // Each patch against a fine regular grid over it, which keeps area (see sampleIntoDirections).
        // The grid's midpoints are off by about 6e-6 next to the poles, where √(1 − z²) turns steeply.
        const samplesPerSide = 256;
        for (let bin = 0; bin < bins; bin++) {
            const column = bin % columns;
            const row = Math.floor(bin / columns);
            const sum = Array.from({ length: SPHERICAL_HARMONIC_COEFFICIENTS }, () => 0);
            for (let rowSample = 0; rowSample < samplesPerSide; rowSample++) {
                for (let columnSample = 0; columnSample < samplesPerSide; columnSample++) {
                    const direction = decodeDirection([(column + (columnSample + 0.5) / samplesPerSide) / columns, (row + (rowSample + 0.5) / samplesPerSide) / theta], STUDIED_FRAME);
                    sphericalHarmonicBasis(direction).forEach((value, coefficient) => (sum[coefficient] += value));
                }
            }
            const patchSolidAngle = (4 * Math.PI) / bins;
            const exact = basisOverPatch(bin, theta);
            sum.forEach((value, coefficient) => expect(exact[coefficient]).toBeCloseTo((value / samplesPerSide ** 2) * patchSolidAngle, 4));
        }
    });

    it('turns constant light into the same irradiance with nine spherical-harmonic coefficients', () => {
        const constant: Merged[] = Array.from({ length: bins }, () => [0.4, 0.2, 0.1]);
        const coefficients = projectSphericalHarmonics(constant, theta, basisOverPatch);
        // Only the constant band holds anything.
        for (const coefficient of coefficients.slice(1)) for (const value of coefficient) expect(Math.abs(value)).toBeLessThan(1e-12);
        for (const normal of normals) {
            const irradiance = sphericalHarmonicIrradiance(coefficients, normal);
            expect(irradiance[0]).toBeCloseTo(0.4 * Math.PI, 12);
            expect(irradiance[2]).toBeCloseTo(0.1 * Math.PI, 12);
        }
        // Projected from the patch centres instead, the constant leaks into the zonal band-2
        // coefficient (index 6, Y₂₀): the centres' mean of z² is 0.3125, not 1/3. Its share of the
        // constant coefficient is Y₂₀'s scale times 3 × 0.3125 − 1, over Y₀₀'s scale.
        const atCentres = projectSphericalHarmonics(constant, theta, basisAtPatchCentre);
        const zonalShare = (Math.sqrt(5 / (16 * Math.PI)) * (3 * 0.3125 - 1)) / (0.5 / Math.sqrt(Math.PI));
        expect(atCentres[6][0] / atCentres[0][0]).toBeCloseTo(zonalShare, 12);
    });

    // Seconds of quadrature on the CPU: over vitest's default of 5 s on a busy machine.
    it('works out a cap\'s irradiance by quadrature the same as the closed forms', { timeout: 120_000 }, () => {
        // A cap entirely above the horizon: π sin²α cos θ.
        const centre = unit([0.2, 0.4, 0.9]);
        for (const normal of normals) {
            const facing = dot(normal, centre);
            if (facing < Math.sin(degrees(15))) continue;
            const closed = Math.PI * Math.sin(degrees(15)) ** 2 * facing;
            expect(Math.abs(capCosineIntegralByQuadrature(normal, centre, degrees(15)) - closed)).toBeLessThan(1e-4 * closed);
        }
        // A hemisphere: the half-sky formula π (1 + n·p) / 2.
        for (const normal of normals.filter((_, index) => index % 64 === 0)) {
            const closed = (Math.PI * (1 + dot(normal, centre))) / 2;
            expect(capCosineIntegralByQuadrature(normal, centre, Math.PI / 2)).toBeCloseTo(closed, 3);
        }
    });

    it('compares the ways of storing irradiance', { timeout: 120_000 }, () => {
        const results = compare();
        console.log(`\n${table(results)}\n`);
        console.log(`Lowest irradiance read, per method and light (below 0 is ringing):\n${results.map((result) => `${result.light.padEnd(26)}${result.byMethod.map((entry) => entry.lowest.toFixed(3).padStart(13)).join('')}`).join('\n')}`);

        for (const result of results) {
            for (const entry of result.byMethod) {
                for (const share of [entry.againstR1, entry.againstR2]) {
                    expect(Number.isFinite(share.largest)).toBe(true);
                    expect(Number.isFinite(share.mean)).toBe(true);
                }
            }
        }
        // Every method returns uniform light exactly, up to rounding: against both references. Not
        // the spherical harmonics projected from the patch centres, which leak (see above).
        const uniform = results.find((result) => result.light === 'uniform')!;
        for (const entry of uniform.byMethod) {
            if (entry.method === CENTRE_SPHERICAL_HARMONICS) continue;
            expect(entry.againstR1.largest).toBeLessThan(1e-9);
            expect(entry.againstR2.largest).toBeLessThan(1e-9);
        }
        // The 32 directions read directly are R1.
        for (const result of results) expect(result.byMethod.find((entry) => entry.method === '32 direct')!.againstR1.largest).toBe(0);
        // On the smooth gradient a finer map follows R1 at least as closely.
        const gradient = results.find((result) => result.light === 'gradient 1 + x')!;
        const largestAgainstR1 = (name: string) => gradient.byMethod.find((entry) => entry.method === name)!.againstR1.largest;
        expect(largestAgainstR1('12x12 map')).toBeLessThanOrEqual(largestAgainstR1('6x6 today'));
    });
});
