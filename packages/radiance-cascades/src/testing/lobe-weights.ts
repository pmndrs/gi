/**
 * Ways of weighting the first cascade's directions in a normal's cosine
 * lobe, for the CPU studies of how Split RC reads light
 * (`gather-response.test.ts`, `gather-rooms.test.ts`,
 * `gather-cornell.test.ts`). Only the studies use this file; the solver
 * weights each direction by the cosine at its centre (`irradianceWeight()`
 * and `irradianceMap()` in `shading-rule.ts`, `secondaryLight()` in
 * `bounce-rule.ts`), as the paper's Eq. 2 and Chandra's irradiance maps do.
 *
 * - `'centre'`: the solver's. The weights over the sphere's 32 patches add
 *   up to 1.065 of the cosine lobe for a normal on ±x or ±y with the layout
 *   around world z, 1.000 on ±z, and 0.968 to 0.981 at the six axes with
 *   the layout turned (`'diagonal'`).
 * - `'integrated'`: the cosine averaged over each direction's patch, with
 *   the part behind the normal counted as 0, so the weights add up to the
 *   lobe exactly at every normal. At a normal between the irradiance map's
 *   texels, blended from the four texels around it as the shading blends
 *   them (what a GPU would read from its table).
 * - `'patches at the normal'`: the same mean cosine worked out at the normal
 *   itself, a yardstick for what the blending costs.
 *
 * Studied on 2026-12-08 and not taken up: on the CPU the integrated weights
 * read rooms no closer to the exact light than the centre's, in either
 * frame (`docs/notes/2026-12-08-split-rc-integrated-cosine-weight.md`).
 */

import { binDirection, decodeDirection, type DirectionFrame, type Vec3 } from '../directions.ts';
import { IRRADIANCE_TEXELS } from '../layout.ts';
import { texelDirection, texelsAround } from '../shading-rule.ts';

export type LobeWeighting = 'centre' | 'integrated' | 'patches at the normal';

/** Points per side of a direction's patch when its cosine is averaged over it: 32 × 32. Against 128 × 128 the default 32 directions' weights at the axis normals agree within 3e-4. */
export const BIN_COSINE_SAMPLES = 32;

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

const patchSampleCache = new Map<string, Vec3[][]>();

/**
 * `samplesPerSide`² directions at the centres of a regular grid over each
 * first-cascade direction's patch. The layout is equal-area
 * (`directions.ts`), so a regular grid on a patch of the square is a regular
 * grid of solid angle on the sphere, and their mean is the patch's mean.
 */
function patchSamples(theta: number, frame: DirectionFrame, samplesPerSide: number): Vec3[][] {
    const key = `${theta}:${frame}:${samplesPerSide}`;
    const cached = patchSampleCache.get(key);
    if (cached) return cached;
    const columns = 2 * theta;
    const samples: Vec3[][] = [];
    for (let bin = 0; bin < columns * theta; bin++) {
        const column = bin % columns;
        const row = Math.floor(bin / columns);
        const points: Vec3[] = [];
        for (let i = 0; i < samplesPerSide; i++) {
            for (let j = 0; j < samplesPerSide; j++) {
                points.push(decodeDirection([(column + (i + 0.5) / samplesPerSide) / columns, (row + (j + 0.5) / samplesPerSide) / theta], frame));
            }
        }
        samples.push(points);
    }
    patchSampleCache.set(key, samples);
    return samples;
}

/**
 * The cosine to `towards` averaged over a first-cascade direction's patch,
 * counting the part behind `towards` as 0. On the scale of a cosine; times
 * the patch's solid angle, these add up to π over the sphere at any normal.
 */
export function binCosine(towards: Vec3, bin: number, theta: number, frame: DirectionFrame, samplesPerSide = BIN_COSINE_SAMPLES): number {
    let sum = 0;
    const points = patchSamples(theta, frame, samplesPerSide)[bin];
    for (const point of points) sum += Math.max(dot(towards, point), 0);
    return sum / points.length;
}

const texelWeightCache = new Map<string, number[][]>();

/** A direction's weight in a texel of the irradiance map, by the texel's direction. */
export function texelWeight(texel: number, bin: number, theta: number, frame: DirectionFrame, weighting: Exclude<LobeWeighting, 'patches at the normal'>): number {
    if (weighting === 'centre') return Math.max(dot(texelDirection(texel), binDirection(bin, theta, frame)), 0);
    const key = `${theta}:${frame}`;
    let table = texelWeightCache.get(key);
    if (!table) {
        const directions = 2 * theta * theta;
        table = Array.from({ length: IRRADIANCE_TEXELS }, (_, index) => Array.from({ length: directions }, (_, direction) => binCosine(texelDirection(index), direction, theta, frame)));
        texelWeightCache.set(key, table);
    }
    return table[texel][bin];
}

/** Each first-cascade direction's weight in the cosine lobe of `normal`. */
export function lobeWeights(normal: Vec3, theta: number, frame: DirectionFrame, weighting: LobeWeighting): number[] {
    const directions = 2 * theta * theta;
    if (weighting === 'centre') return Array.from({ length: directions }, (_, bin) => Math.max(dot(normal, binDirection(bin, theta, frame)), 0));
    if (weighting === 'patches at the normal') return Array.from({ length: directions }, (_, bin) => binCosine(normal, bin, theta, frame));
    const weights = new Array<number>(directions).fill(0);
    for (const { texel, weight: share } of texelsAround(normal)) {
        for (let bin = 0; bin < directions; bin++) weights[bin] += texelWeight(texel, bin, theta, frame, weighting) * share;
    }
    return weights;
}
