/**
 * Ways to store one first-cascade probe's irradiance, on the CPU (task
 * SRC.6a; PLAN phase 3, "A better irradiance map"). Nothing here is used by
 * the solver yet: `irradiance-storage.test.ts` compares the ways, so phase 3
 * can pick which one to build on the GPU.
 *
 * A first-cascade probe knows the light from each of its 32 directions. A
 * surface needs the irradiance for its normal: that light weighted by the
 * cosine to the normal. Three ways to get it:
 *
 * 1. An octahedral irradiance map of any size: `shading-rule.ts` holds the
 *    paper's 6 x 6 one, with the size fixed by `IRRADIANCE_SIZE`. The
 *    functions here take the size as a parameter and are otherwise the same,
 *    and the test checks they equal `shading-rule.ts` at 6 x 6.
 * 2. Nine spherical-harmonic coefficients a colour channel (bands 0 to 2),
 *    turned into irradiance by Ramamoorthi and Hanrahan's cosine-lobe
 *    convolution ("An Efficient Representation for Irradiance Environment
 *    Maps", 2001).
 * 3. The 32 directions summed directly at the surface: the exact
 *    cosine-weighted sum that the other two approximate.
 */

import { binDirection, type DirectionFrame, type Vec3 } from './directions.ts';
import type { Merged } from './merge-rule.ts';
import { octahedralDecode, octahedralEncode, type IrradianceTexel } from './shading-rule.ts';

/**
 * The study is of the paper's layout, in world axes: `basisOverPatch()`
 * integrates over the patches as they sit around world z, so the turned
 * layout (`'diagonal'`) would need its own integrals.
 */
export const STUDIED_FRAME: DirectionFrame = 'world';

export type Rgb = [number, number, number];

const CHANNELS = 3;

// ---------------------------------------------------------------------------
// Octahedral maps of any size
// ---------------------------------------------------------------------------

/** The direction at the centre of a texel of a `size` x `size` octahedral map (`texelDirection()` in `shading-rule.ts`). */
export function octahedralTexelDirection(texel: number, size: number): [number, number, number] {
    const column = texel % size;
    const row = Math.floor(texel / size);
    return octahedralDecode([(column + 0.5) / size, (row + 0.5) / size]);
}

/**
 * The index of the texel at `column`, `row` of a `size` x `size` octahedral
 * map, where either may be one step outside the map (`octahedralTexel()` in
 * `shading-rule.ts`). Across an edge the map continues mirrored along that
 * edge, and across a corner it continues at the opposite corner.
 */
export function foldedOctahedralTexel(column: number, row: number, size: number): number {
    const last = size - 1;
    const outsideColumns = column < 0 || column > last;
    const outsideRows = row < 0 || row > last;
    let foldedColumn = column;
    let foldedRow = row;
    if (outsideColumns && outsideRows) {
        foldedColumn = column < 0 ? last : 0;
        foldedRow = row < 0 ? last : 0;
    } else if (outsideRows) {
        foldedColumn = last - column;
        foldedRow = Math.min(Math.max(row, 0), last);
    } else if (outsideColumns) {
        foldedRow = last - row;
        foldedColumn = Math.min(Math.max(column, 0), last);
    }
    return foldedRow * size + foldedColumn;
}

/**
 * The four texels a bilinear read takes, as steps from the lower-left one,
 * in the order `texelsAround()` in `shading-rule.ts` gives them.
 */
const BILINEAR_CORNERS = [
    { columnStep: 0, rowStep: 0 },
    { columnStep: 1, rowStep: 0 },
    { columnStep: 0, rowStep: 1 },
    { columnStep: 1, rowStep: 1 },
] as const;

/** The four texels of a `size` x `size` octahedral map around a normal, with their bilinear weights (`texelsAround()`). */
export function octahedralTexelsAround(normal: Vec3, size: number): { texel: number; weight: number }[] {
    const [u, v] = octahedralEncode(normal);
    // Texel centres are at whole numbers plus a half.
    const column = u * size - 0.5;
    const row = v * size - 0.5;
    const lowerColumn = Math.floor(column);
    const lowerRow = Math.floor(row);
    const alongColumns = column - lowerColumn;
    const alongRows = row - lowerRow;
    return BILINEAR_CORNERS.map(({ columnStep, rowStep }) => ({
        texel: foldedOctahedralTexel(lowerColumn + columnStep, lowerRow + rowStep, size),
        weight: (columnStep ? alongColumns : 1 - alongColumns) * (rowStep ? alongRows : 1 - alongRows),
    }));
}

/**
 * A probe's `size` x `size` irradiance map from its merged directions
 * (`irradianceMap()` in `shading-rule.ts`): for each texel direction, the
 * light of every direction on its side weighted by the cosine between the
 * two. Directions without light are left out and the cosines that are left
 * are kept, so the read can divide by them and stay an average.
 */
export function octahedralIrradianceMap(merged: readonly Merged[], theta: number, size: number): IrradianceTexel[] {
    const texels: IrradianceTexel[] = [];
    for (let texel = 0; texel < size * size; texel++) {
        const towards = octahedralTexelDirection(texel, size);
        const sum: IrradianceTexel = { light: [0, 0, 0], weight: 0 };
        merged.forEach((light, bin) => {
            if (!light) return;
            const from = binDirection(bin, theta, STUDIED_FRAME);
            const cosine = Math.max(towards[0] * from[0] + towards[1] * from[1] + towards[2] * from[2], 0);
            for (let channel = 0; channel < CHANNELS; channel++) sum.light[channel] += light[channel] * cosine;
            sum.weight += cosine;
        });
        texels.push(sum);
    }
    return texels;
}

/**
 * The irradiance a `size` x `size` map gives a normal, as one probe alone
 * gives it to `shade()`: the four texels' sums interpolated, then the light
 * over the cosines, times π. Zero where no texel around has any light.
 */
export function readOctahedralIrradiance(map: readonly IrradianceTexel[], normal: Vec3, size: number): Rgb {
    const light: Rgb = [0, 0, 0];
    let weight = 0;
    for (const { texel, weight: bilinear } of octahedralTexelsAround(normal, size)) {
        for (let channel = 0; channel < CHANNELS; channel++) light[channel] += map[texel].light[channel] * bilinear;
        weight += map[texel].weight * bilinear;
    }
    if (!(weight > 0)) return [0, 0, 0];
    return [(light[0] / weight) * Math.PI, (light[1] / weight) * Math.PI, (light[2] / weight) * Math.PI];
}

// ---------------------------------------------------------------------------
// The 32 directions read directly
// ---------------------------------------------------------------------------

/**
 * The exact cosine-weighted sum over a probe's directions for a normal, times
 * π: what an octahedral map holds at a texel centre, here for any normal.
 * Directions without light are left out the same way.
 */
export function directIrradiance(merged: readonly Merged[], theta: number, normal: Vec3): Rgb {
    const light: Rgb = [0, 0, 0];
    let weight = 0;
    merged.forEach((radiance, bin) => {
        if (!radiance) return;
        const from = binDirection(bin, theta, STUDIED_FRAME);
        const cosine = Math.max(normal[0] * from[0] + normal[1] * from[1] + normal[2] * from[2], 0);
        for (let channel = 0; channel < CHANNELS; channel++) light[channel] += radiance[channel] * cosine;
        weight += cosine;
    });
    if (!(weight > 0)) return [0, 0, 0];
    return [(light[0] / weight) * Math.PI, (light[1] / weight) * Math.PI, (light[2] / weight) * Math.PI];
}

// ---------------------------------------------------------------------------
// Spherical harmonics, bands 0 to 2
// ---------------------------------------------------------------------------

/** Coefficients a colour channel: one in band 0, three in band 1, five in band 2. */
export const SPHERICAL_HARMONIC_COEFFICIENTS = 9;

// Normalisation of the real spherical harmonics, so each basis function's
// square integrates to 1 over the sphere.
/** Y₀₀ = 1 / (2√π). */
const BAND_0_SCALE = 0.5 / Math.sqrt(Math.PI);
/** Y₁₋₁, Y₁₀, Y₁₁ = √(3 / 4π) times y, z, x. */
const BAND_1_SCALE = Math.sqrt(3 / (4 * Math.PI));
/** Y₂₋₂, Y₂₋₁, Y₂₁ = √(15 / 4π) times xy, yz, xz. */
const BAND_2_PRODUCT_SCALE = Math.sqrt(15 / (4 * Math.PI));
/** Y₂₀ = √(5 / 16π) (3z² − 1). */
const BAND_2_ZONAL_SCALE = Math.sqrt(5 / (16 * Math.PI));
/** Y₂₂ = √(15 / 16π) (x² − y²). */
const BAND_2_DIFFERENCE_SCALE = Math.sqrt(15 / (16 * Math.PI));

/**
 * The band of each coefficient, in the order `sphericalHarmonicBasis()`
 * returns them.
 */
const COEFFICIENT_BAND = [0, 1, 1, 1, 2, 2, 2, 2, 2] as const;

/**
 * What the clamped cosine lobe max(cos, 0) does to each band when light is
 * turned into irradiance (Ramamoorthi and Hanrahan 2001, Eq. 8): Â₀ = π,
 * Â₁ = 2π/3, Â₂ = π/4. Band 3 is 0 and later odd bands are 0 too, and even
 * bands fall as l^-2.5, which is why nine coefficients hold irradiance well
 * for smooth light.
 */
const COSINE_LOBE_BY_BAND = [Math.PI, (2 * Math.PI) / 3, Math.PI / 4] as const;

/** The nine real spherical-harmonic basis functions at a unit direction: Y₀₀, Y₁₋₁, Y₁₀, Y₁₁, Y₂₋₂, Y₂₋₁, Y₂₀, Y₂₁, Y₂₂. */
export function sphericalHarmonicBasis([x, y, z]: Vec3): number[] {
    return [
        BAND_0_SCALE,
        BAND_1_SCALE * y,
        BAND_1_SCALE * z,
        BAND_1_SCALE * x,
        BAND_2_PRODUCT_SCALE * x * y,
        BAND_2_PRODUCT_SCALE * y * z,
        BAND_2_ZONAL_SCALE * (3 * z * z - 1),
        BAND_2_PRODUCT_SCALE * x * z,
        BAND_2_DIFFERENCE_SCALE * (x * x - y * y),
    ];
}

/**
 * Each basis function times the solid angle of a direction's patch, as if it
 * held its centre's value over the whole patch. The patches are equal in
 * area (`directions.ts`), so each is 4π over the count.
 *
 * This is the simple way, and it is not exact even for constant light: over
 * the 32 centres the mean of z² is 0.3125 rather than 1/3, so the zonal
 * band-2 function (3z² − 1) does not sum to zero and a constant light leaks
 * into it.
 */
export function basisAtPatchCentre(bin: number, theta: number): number[] {
    const solidAngle = (4 * Math.PI) / (2 * theta * theta);
    return sphericalHarmonicBasis(binDirection(bin, theta, STUDIED_FRAME)).map((value) => value * solidAngle);
}

/** ∫ √(1 − z²) dz, for the integrals of x and y over a patch. */
function ringRadiusIntegral(z: number): number {
    return (z * Math.sqrt(1 - z * z) + Math.asin(z)) / 2;
}

/** ∫ z √(1 − z²) dz, for the integrals of yz and xz over a patch. */
function ringRadiusTimesHeightIntegral(z: number): number {
    return -((1 - z * z) ** 1.5) / 3;
}

/** ∫ (1 − z²) dz, for the integrals of xy and x² − y² over a patch. */
function ringRadiusSquaredIntegral(z: number): number {
    return z - (z * z * z) / 3;
}

/**
 * Each basis function integrated exactly over a direction's patch.
 *
 * A direction holds the average light over its patch, so the light the probe
 * knows is constant over each patch, and its exact projection is each
 * direction's light times these integrals. Over all patches they add up to
 * the integrals over the sphere: 4π Y₀₀ for the constant and 0 for the rest,
 * so constant light stays in the constant band.
 *
 * A patch is a box in (φ, z): φ around z from column / 2Θ to (column + 1) / 2Θ
 * of a turn, z from 2 row / Θ − 1 to 2 (row + 1) / Θ − 1. On the sphere
 * dω = dφ dz, x = r cos φ and y = r sin φ with r = √(1 − z²), so every basis
 * function's integral splits into one over φ times one over z.
 */
export function basisOverPatch(bin: number, theta: number): number[] {
    const columns = 2 * theta;
    const column = bin % columns;
    const row = Math.floor(bin / columns);
    const phiStart = (2 * Math.PI * column) / columns;
    const phiEnd = (2 * Math.PI * (column + 1)) / columns;
    const zStart = (2 * row) / theta - 1;
    const zEnd = (2 * (row + 1)) / theta - 1;
    const overZ = (integral: (z: number) => number) => integral(zEnd) - integral(zStart);
    const overPhi = (integral: (phi: number) => number) => integral(phiEnd) - integral(phiStart);

    const phiSpan = phiEnd - phiStart;
    const zSpan = zEnd - zStart;
    const cosineOverPhi = overPhi(Math.sin);
    const sineOverPhi = overPhi((phi) => -Math.cos(phi));
    // cos φ sin φ = sin 2φ / 2 and cos² φ − sin² φ = cos 2φ.
    const cosineTimesSineOverPhi = overPhi((phi) => -Math.cos(2 * phi) / 4);
    const cosineOfDoubleOverPhi = overPhi((phi) => Math.sin(2 * phi) / 2);

    return [
        BAND_0_SCALE * phiSpan * zSpan,
        BAND_1_SCALE * sineOverPhi * overZ(ringRadiusIntegral),
        BAND_1_SCALE * phiSpan * overZ((z) => (z * z) / 2),
        BAND_1_SCALE * cosineOverPhi * overZ(ringRadiusIntegral),
        BAND_2_PRODUCT_SCALE * cosineTimesSineOverPhi * overZ(ringRadiusSquaredIntegral),
        BAND_2_PRODUCT_SCALE * sineOverPhi * overZ(ringRadiusTimesHeightIntegral),
        BAND_2_ZONAL_SCALE * phiSpan * overZ((z) => z * z * z - z),
        BAND_2_PRODUCT_SCALE * cosineOverPhi * overZ(ringRadiusTimesHeightIntegral),
        BAND_2_DIFFERENCE_SCALE * cosineOfDoubleOverPhi * overZ(ringRadiusSquaredIntegral),
    ];
}

/**
 * A probe's light projected onto the nine basis functions, a colour each:
 * each direction's light times its weights (`basisOverPatch()` or
 * `basisAtPatchCentre()`), added up. On the GPU the weights would be a
 * constant table of 32 x 9 numbers.
 *
 * A direction without light counts as black. Unlike the octahedral map, the
 * coefficients keep no sum of the cosines to divide by, so a probe that only
 * knows half its directions reads darker on that side rather than as an
 * average of what it knows.
 */
export function projectSphericalHarmonics(
    merged: readonly Merged[],
    theta: number,
    basisWeights: (bin: number, theta: number) => number[] = basisOverPatch,
): Rgb[] {
    const coefficients: Rgb[] = Array.from({ length: SPHERICAL_HARMONIC_COEFFICIENTS }, () => [0, 0, 0]);
    merged.forEach((radiance, bin) => {
        if (!radiance) return;
        const weights = basisWeights(bin, theta);
        for (let coefficient = 0; coefficient < SPHERICAL_HARMONIC_COEFFICIENTS; coefficient++) {
            for (let channel = 0; channel < CHANNELS; channel++) {
                coefficients[coefficient][channel] += radiance[channel] * weights[coefficient];
            }
        }
    });
    return coefficients;
}

/**
 * The irradiance nine coefficients give a normal: each band scaled by the
 * cosine lobe's share of it, then evaluated at the normal. This is the
 * irradiance itself (the integral of light times the cosine), so it needs no
 * π like the averages above. It can go below zero opposite a narrow bright
 * light, where nine coefficients ring.
 */
export function sphericalHarmonicIrradiance(coefficients: readonly Rgb[], normal: Vec3): Rgb {
    const basis = sphericalHarmonicBasis(normal);
    const irradiance: Rgb = [0, 0, 0];
    for (let coefficient = 0; coefficient < SPHERICAL_HARMONIC_COEFFICIENTS; coefficient++) {
        const lobe = COSINE_LOBE_BY_BAND[COEFFICIENT_BAND[coefficient]];
        for (let channel = 0; channel < CHANNELS; channel++) {
            irradiance[channel] += lobe * coefficients[coefficient][channel] * basis[coefficient];
        }
    }
    return irradiance;
}
