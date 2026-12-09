/**
 * A study, on the CPU, of one more value kept per first-cascade direction:
 * where in its patch the light is (pmndrs/gi#158, "more directions where the
 * light is narrow").
 *
 * Today a direction holds the mean light L over its patch, and a surface
 * counts it at the cosine of the patch's centre (`irradianceMap()` in
 * `shading-rule.ts`, `secondaryLight()` in `bounce-rule.ts`). Light inside a
 * patch is not even, so that cosine is wrong for it: narrow light head-on at
 * an axis-facing wall reads at 0.82 (`gather-response.test.ts`). Averaging
 * the cosine over the patch does not help
 * (`docs/notes/2026-12-08-split-rc-integrated-cosine-weight.md`), and 128
 * directions do, at four times the memory.
 *
 * The cosine to a normal n is n · ω, which is linear in the direction ω. So
 * for a patch wholly in front of the surface,
 *
 *     ∫ L(ω) (n · ω) dω  =  n · ∫ L(ω) ω dω
 *
 * exactly, whatever the light does inside the patch. The right-hand integral
 * does not depend on the normal: it is the patch's light times its
 * light-weighted mean direction d (not normalised, a little shorter than 1).
 * A direction that keeps d beside L can be read at max(n · d, 0) in place of
 * the centre's cosine. Only patches the horizon cuts are then inexact.
 *
 * Readings compared, each over the exact integral:
 * - `'centre'`: today's.
 * - `'mean direction'`: L at max(n · d, 0), with d from the light itself.
 * - `'mean direction of four'`: d worked out from the four directions of the
 *   next cascade inside the patch, each at its own centre. This is what a
 *   first-cascade direction can know of light from beyond its interval
 *   without the next cascade storing anything more.
 * - `'128 centre'`: 128 first-cascade directions read today's way.
 *
 * Each at the normal itself (the second bounce at a hit) and through the
 * 6 × 6 irradiance map (the screen's shading). A direction's light is the
 * mean over the part of its patch in front of the surface (rays are flipped
 * to the surface's side), so with a mean direction it counts for that part's
 * share of the patch, and the sum is divided by the patch-averaged cosines
 * of the directions that have light.
 *
 * Found (2026-12-09, `docs/notes/2026-12-09-split-rc-finer-directions-and-interval-length.md`):
 * - At the normal the mean direction is exact for even and for narrow light
 *   at any angle, where the centre's cosine reads head-on light at an axis
 *   normal at 0.82. The mean direction of four reads it at 0.95, as 128
 *   directions do (0.94).
 * - Through the irradiance map the gain is capped by the map: at slanted
 *   normals every reading, 128 directions included, is 8% low on head-on
 *   narrow light, and even light read with a mean direction is up to 7%
 *   off, because a texel reads light that was gathered in front of another
 *   normal.
 * - Not built on the GPU: there, 128 directions at today's interval length
 *   read the dark views only 1 to 3 points closer.
 */

import { describe, expect, it } from 'vitest';
import { binDirection, childBins, decodeDirection, type DirectionFrame, type Vec3 } from './directions.ts';
import { texelDirection, texelsAround } from './shading-rule.ts';
import { binCosine } from './testing/lobe-weights.ts';

const THETA = 4;
const BINS = 2 * THETA * THETA;
/** Points per side of a next-cascade direction's patch when light is averaged over it (so 32 a side of a first-cascade patch). */
const CHILD_SAMPLES = 16;

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const degrees = (value: number) => (value * Math.PI) / 180;

type Reading = 'centre' | 'mean direction' | 'mean direction of four' | '128 centre';
const READINGS: Reading[] = ['centre', 'mean direction', 'mean direction of four', '128 centre'];

/** What one first-cascade direction holds of the light on a surface's side. */
interface Held {
    /** Mean light over the part of the patch in front of the surface, or null with none of it in front. */
    light: number | null;
    /** Light-weighted mean direction, from the light itself. */
    mean: Vec3;
    /** The same from the four next-cascade directions inside, each at its centre. */
    meanOfFour: Vec3;
    /** Mean light of each of the four next-cascade directions inside, or null. */
    four: (number | null)[];
}

function hold(normal: Vec3, radiance: (direction: Vec3) => number, frame: DirectionFrame): { held: Held[]; exact: number } {
    const held: Held[] = [];
    let exact = 0;
    const childTheta = 2 * THETA;
    const sampleSolidAngle = (4 * Math.PI) / (2 * childTheta * childTheta) / (CHILD_SAMPLES * CHILD_SAMPLES);
    for (let bin = 0; bin < BINS; bin++) {
        let sum = 0;
        let count = 0;
        const moment = [0, 0, 0];
        const momentOfFour = [0, 0, 0];
        const four: (number | null)[] = [];
        for (const child of childBins(bin, THETA)) {
            const column = child % (2 * childTheta);
            const row = Math.floor(child / (2 * childTheta));
            let childSum = 0;
            let childCount = 0;
            for (let i = 0; i < CHILD_SAMPLES; i++) {
                for (let j = 0; j < CHILD_SAMPLES; j++) {
                    const direction = decodeDirection([(column + (i + 0.5) / CHILD_SAMPLES) / (2 * childTheta), (row + (j + 0.5) / CHILD_SAMPLES) / childTheta], frame);
                    const cosine = dot(direction, normal);
                    if (cosine <= 0) continue;
                    const light = radiance(direction);
                    childSum += light;
                    childCount++;
                    for (let axis = 0; axis < 3; axis++) moment[axis] += light * direction[axis];
                    exact += light * cosine * sampleSolidAngle;
                }
            }
            four.push(childCount > 0 ? childSum / childCount : null);
            const centre = binDirection(child, childTheta, frame);
            for (let axis = 0; axis < 3; axis++) momentOfFour[axis] += childSum * centre[axis];
            sum += childSum;
            count += childCount;
        }
        const centre = binDirection(bin, THETA, frame);
        const over = (vector: number[]): Vec3 => (sum > 0 ? [vector[0] / sum, vector[1] / sum, vector[2] / sum] : centre);
        held.push({ light: count > 0 ? sum / count : null, mean: over(moment), meanOfFour: over(momentOfFour), four });
    }
    return { held, exact };
}

/** The share of a first-cascade direction's patch that is in front of `towards`. */
function frontShare(towards: Vec3, bin: number, frame: DirectionFrame): number {
    const samples = 32;
    const column = bin % (2 * THETA);
    const row = Math.floor(bin / (2 * THETA));
    let front = 0;
    for (let i = 0; i < samples; i++) {
        for (let j = 0; j < samples; j++) {
            if (dot(towards, decodeDirection([(column + (i + 0.5) / samples) / (2 * THETA), (row + (j + 0.5) / samples) / THETA], frame)) > 0) front++;
        }
    }
    return front / (samples * samples);
}

/** π times the weighted mean of the held light towards `towards`, as its two sums. */
function sums(held: readonly Held[], towards: Vec3, reading: Reading, frame: DirectionFrame): { light: number; weight: number } {
    let light = 0;
    let weight = 0;
    held.forEach((direction, bin) => {
        if (direction.light === null) return;
        if (reading === '128 centre') {
            childBins(bin, THETA).forEach((child, index) => {
                const childLight = direction.four[index];
                if (childLight === null) return;
                const cosine = Math.max(dot(towards, binDirection(child, 2 * THETA, frame)), 0);
                light += childLight * cosine;
                weight += cosine;
            });
            return;
        }
        if (reading === 'centre') {
            const cosine = Math.max(dot(towards, binDirection(bin, THETA, frame)), 0);
            light += direction.light * cosine;
            weight += cosine;
            return;
        }
        // The held light is the mean over the part of the patch in front of the surface, so it counts for that
        // part's share of the patch. The share is a property of the layout and `towards` alone: a table on a GPU.
        const mean = reading === 'mean direction of four' ? direction.meanOfFour : direction.mean;
        light += direction.light * frontShare(towards, bin, frame) * Math.max(dot(towards, mean), 0);
        weight += binCosine(towards, bin, THETA, frame);
    });
    return { light, weight };
}

interface Read {
    atNormal: number;
    throughMap: number;
}

function read(normal: Vec3, radiance: (direction: Vec3) => number, frame: DirectionFrame): { exact: number; readings: Record<Reading, Read> } {
    const { held, exact } = hold(normal, radiance, frame);
    const readings = {} as Record<Reading, Read>;
    for (const reading of READINGS) {
        const direct = sums(held, normal, reading, frame);
        let mapLight = 0;
        let mapWeight = 0;
        for (const { texel, weight: share } of texelsAround(normal)) {
            const texelSums = sums(held, texelDirection(texel), reading, frame);
            mapLight += texelSums.light * share;
            mapWeight += texelSums.weight * share;
        }
        readings[reading] = { atNormal: (Math.PI * direct.light) / direct.weight, throughMap: (Math.PI * mapLight) / mapWeight };
    }
    return { exact, readings };
}

const coneLight =
    (centre: Vec3, halfAngle: number) =>
    (direction: Vec3): number =>
        dot(direction, centre) > Math.cos(halfAngle) ? 1 : 0;

/** A unit direction `angle` from `normal`, turned `around` radians about it. */
function tilted(normal: Vec3, angle: number, around: number): Vec3 {
    const helper: Vec3 = Math.abs(normal[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const first: Vec3 = [normal[1] * helper[2] - normal[2] * helper[1], normal[2] * helper[0] - normal[0] * helper[2], normal[0] * helper[1] - normal[1] * helper[0]];
    const length = Math.hypot(first[0], first[1], first[2]);
    const u: Vec3 = [first[0] / length, first[1] / length, first[2] / length];
    const v: Vec3 = [normal[1] * u[2] - normal[2] * u[1], normal[2] * u[0] - normal[0] * u[2], normal[0] * u[1] - normal[1] * u[0]];
    return [0, 1, 2].map((axis) => normal[axis] * Math.cos(angle) + Math.sin(angle) * (u[axis] * Math.cos(around) + v[axis] * Math.sin(around))) as unknown as Vec3;
}

const AXIS_NORMALS: Vec3[] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];
const SLANTED_NORMALS: Vec3[] = [
    [Math.SQRT1_2, 0, Math.SQRT1_2],
    [0.48, 0.6, 0.64],
    [-0.36, 0.8, -0.48],
    [0.6, -0.64, 0.48],
];

/** Solver over exact for a 12-degree cone light `angle` from each normal, mean of 8 turns about it and of the normals; and the worst single case's distance from 1. */
function coneResponse(normals: readonly Vec3[], angle: number, frame: DirectionFrame): Record<Reading, Read & { worst: number }> {
    const result = {} as Record<Reading, Read & { worst: number }>;
    for (const reading of READINGS) result[reading] = { atNormal: 0, throughMap: 0, worst: 0 };
    const cases = normals.length * 8;
    for (const normal of normals) {
        for (let step = 0; step < 8; step++) {
            const { exact, readings } = read(normal, coneLight(tilted(normal, degrees(angle), (step * Math.PI) / 4), degrees(12)), frame);
            for (const reading of READINGS) {
                result[reading].atNormal += readings[reading].atNormal / exact / cases;
                result[reading].throughMap += readings[reading].throughMap / exact / cases;
                result[reading].worst = Math.max(result[reading].worst, Math.abs(readings[reading].atNormal / exact - 1));
            }
        }
    }
    return result;
}

describe('a light-weighted mean direction per first-cascade direction (study)', () => {
    it('reads even light exactly at the normal, and up to 7% off through the irradiance map', () => {
        const worst = {} as Record<Reading, Read>;
        for (const reading of READINGS) worst[reading] = { atNormal: 0, throughMap: 0 };
        for (const frame of ['world', 'diagonal'] as const) {
            for (const normal of [...AXIS_NORMALS, ...SLANTED_NORMALS]) {
                const { exact, readings } = read(normal, () => 1, frame);
                for (const reading of READINGS) {
                    worst[reading].atNormal = Math.max(worst[reading].atNormal, Math.abs(readings[reading].atNormal / exact - 1));
                    worst[reading].throughMap = Math.max(worst[reading].throughMap, Math.abs(readings[reading].throughMap / exact - 1));
                }
            }
        }
        console.log(`Even light, worst distance from exact (at the normal / through the map):\n  ${READINGS.map((reading) => `${reading}: ${worst[reading].atNormal.toFixed(4)} / ${worst[reading].throughMap.toFixed(4)}`).join('\n  ')}`);
        for (const reading of ['centre', 'mean direction', '128 centre'] as const) expect(worst[reading].atNormal).toBeLessThan(0.001);
        // Today's reading stays exact through the map: it divides by the same weights it sums with.
        expect(worst.centre.throughMap).toBeLessThan(0.001);
        // With a mean direction a texel reads light gathered in front of another normal: the price through the map.
        expect(worst['mean direction'].throughMap).toBeGreaterThan(0.03);
        expect(worst['mean direction'].throughMap).toBeLessThan(0.08);
    });

    it('reads narrow light exactly at the normal at any angle, and no better than the map allows through it', () => {
        const rows: string[] = [];
        const table: Record<string, Record<Reading, Read & { worst: number }>[]> = {};
        for (const frame of ['world', 'diagonal'] as const) {
            for (const [name, normals] of [
                ['axis', AXIS_NORMALS],
                ['slanted', SLANTED_NORMALS],
            ] as const) {
                const byAngle = [0, 30, 60, 78].map((angle) => coneResponse(normals, angle, frame));
                table[`${frame} ${name}`] = byAngle;
                for (const reading of READINGS) {
                    rows.push(
                        `${frame}, ${name} normals, ${reading}: at the normal ${byAngle.map((at) => at[reading].atNormal.toFixed(3)).join(' / ')}` +
                            ` (worst case ${byAngle.map((at) => at[reading].worst.toFixed(3)).join(' / ')}); through the map ${byAngle.map((at) => at[reading].throughMap.toFixed(3)).join(' / ')}`,
                    );
                }
            }
        }
        console.log(`A 12-degree cone light at 0 / 30 / 60 / 78 degrees from the normal, reading over exact:\n  ${rows.join('\n  ')}`);
        const headOnAtAxis = table['world axis'][0];
        // Today's reading of head-on light at an axis normal.
        expect(headOnAtAxis.centre.atNormal).toBeLessThan(0.85);
        // The mean direction is exact in every single case, the cone at the horizon included.
        for (const byAngle of Object.values(table)) {
            for (const at of byAngle) expect(at['mean direction'].worst).toBeLessThan(0.005);
        }
        // Worked out from the four directions inside, it reads head-on light as well as 128 directions do.
        expect(headOnAtAxis['mean direction of four'].atNormal).toBeGreaterThan(0.93);
        expect(headOnAtAxis['mean direction of four'].atNormal).toBeGreaterThan(headOnAtAxis['128 centre'].atNormal - 0.005);
        // Through the map, slanted normals read head-on light about 8% low whatever the directions hold.
        for (const reading of ['mean direction', '128 centre'] as const) {
            expect(table['world slanted'][0][reading].throughMap).toBeLessThan(0.93);
            expect(table['world slanted'][0][reading].throughMap).toBeGreaterThan(0.9);
        }
    });
});
