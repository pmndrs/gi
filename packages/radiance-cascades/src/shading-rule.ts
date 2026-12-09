/**
 * Shading from the probes, on the CPU (section 6 of the paper, "Shading").
 * `wgsl/shading.ts` does the same on the GPU, and the GPU page
 * `rc-split-shade` checks the two against each other.
 *
 * After the merge a first-cascade probe knows the light arriving from each
 * of its 32 directions. A pixel needs the irradiance on its surface: that
 * light weighted by the cosine to its normal. Summing 32 directions of 8
 * probes for every pixel would cost 256 reads a pixel, so the paper works
 * the cosine sum out once a probe, for 36 normals laid out as a 6 x 6
 * octahedral map, and a pixel reads the map at its own normal from the 8
 * probes around it.
 *
 * The paper adds a border of texels around each map so a texture sampler
 * can filter across the map's edges. Our maps are in a buffer and read by
 * index, so a texel beyond an edge is found by folding the index back
 * (`octahedralTexel()`), as the Three.js port does, and no border is stored.
 */

import { KEY_OFFSET, levelsOf } from './cells.ts';
import { binDirection, type DirectionFrame, type Vec2, type Vec3 } from './directions.ts';
import { IRRADIANCE_SIZE, IRRADIANCE_TEXELS } from './layout.ts';
import { storedIrradianceTexel, type SplitRcLightStorage } from './light-storage.ts';
import type { Merged } from './merge-rule.ts';
import { probeSpacing, type SplitRcSettings } from './settings.ts';

/**
 * The least total weight the levels of detail are divided by when they are
 * blended. Only there to keep a division by zero out; the number Chandra
 * divides a pixel's summed weights by at least (`splat.rs:348`).
 */
export const MIN_LEVEL_WEIGHT = 1e-5;

/** A direction as a point of the unit square by the octahedral map [Engelhardt and Dachsbacher 2008]. */
export function octahedralEncode(direction: Vec3): [number, number] {
    const length = Math.abs(direction[0]) + Math.abs(direction[1]) + Math.abs(direction[2]);
    const x = direction[0] / length;
    const y = direction[1] / length;
    if (direction[2] >= 0) return [x * 0.5 + 0.5, y * 0.5 + 0.5];
    // The lower half of the sphere is folded outwards over the square's corners.
    const foldedX = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1);
    const foldedY = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
    return [foldedX * 0.5 + 0.5, foldedY * 0.5 + 0.5];
}

/** The unit direction of a point of the unit square by the octahedral map. */
export function octahedralDecode(point: Vec2): [number, number, number] {
    const x = point[0] * 2 - 1;
    const y = point[1] * 2 - 1;
    const z = 1 - Math.abs(x) - Math.abs(y);
    const unfoldedX = z >= 0 ? x : (1 - Math.abs(y)) * (x >= 0 ? 1 : -1);
    const unfoldedY = z >= 0 ? y : (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
    const length = Math.hypot(unfoldedX, unfoldedY, z);
    return [unfoldedX / length, unfoldedY / length, z / length];
}

/** The direction at the centre of a texel of an irradiance map. */
export function texelDirection(texel: number): [number, number, number] {
    return octahedralDecode([((texel % IRRADIANCE_SIZE) + 0.5) / IRRADIANCE_SIZE, (Math.floor(texel / IRRADIANCE_SIZE) + 0.5) / IRRADIANCE_SIZE]);
}

/**
 * The index of the texel at column `x`, row `y` of an irradiance map, where
 * either may be one step outside the map. Across an edge the octahedral map
 * continues mirrored along that edge, and across a corner it continues at
 * the opposite corner.
 */
export function octahedralTexel(x: number, y: number): number {
    const last = IRRADIANCE_SIZE - 1;
    const outsideX = x < 0 || x > last;
    const outsideY = y < 0 || y > last;
    let column = x;
    let row = y;
    if (outsideX && outsideY) {
        column = x < 0 ? last : 0;
        row = y < 0 ? last : 0;
    } else if (outsideY) {
        column = last - x;
        row = Math.min(Math.max(y, 0), last);
    } else if (outsideX) {
        row = last - y;
        column = Math.min(Math.max(x, 0), last);
    }
    return row * IRRADIANCE_SIZE + column;
}

/** A texel of a probe's irradiance map: sums over the probe's directions that have light. */
export interface IrradianceTexel {
    /** Each direction's light times its cosine to the texel's direction, added up. */
    light: [number, number, number];
    /** The cosines added up. `light` over this is the average light over the cosine lobe. */
    weight: number;
}

/** The cosine between a texel's direction and a probe direction, or 0 for a direction behind the texel's. */
function cosineWeight(towards: Vec3, from: Vec3): number {
    return Math.max(towards[0] * from[0] + towards[1] * from[1] + towards[2] * from[2], 0);
}

/**
 * The weight a first-cascade direction gets in a texel of an irradiance map
 * (`irradianceMap()`). It depends only on the map's layout and the first
 * cascade's polar resolution, so the GPU reads it from a table made when
 * its shader is made (`wgsl/shading.ts`) instead of working it out for
 * every probe.
 *
 * @param theta The first cascade's polar resolution.
 * @param frame How the directions' layout sits in the world (the solver's `directionFrame`).
 */
export function irradianceWeight(texel: number, bin: number, theta: number, frame: DirectionFrame): number {
    return cosineWeight(texelDirection(texel), binDirection(bin, theta, frame));
}

/**
 * A probe's irradiance map from its merged directions: for each of the 36
 * texel directions, the light of every direction on its side weighted by
 * the cosine between the two. Directions without light are left out, and
 * the weights that are left are kept, so the average stays an average.
 *
 * @param merged The probe's merged light per direction (`mergeCascades()`'s first cascade).
 * @param theta The first cascade's polar resolution.
 * @param frame How the directions' layout sits in the world (the solver's `directionFrame`).
 * @param lightStorage How the map is stored: each texel is as the shading of
 * pixels reads it back (`storedIrradianceTexel()` in `light-storage.ts`).
 * The frame only moves the directions the sums are made of; the storage
 * rounds the finished sums, so the two don't interact.
 */
export function irradianceMap(merged: readonly Merged[], theta: number, frame: DirectionFrame, lightStorage: SplitRcLightStorage = 'float32'): IrradianceTexel[] {
    const texels: IrradianceTexel[] = [];
    for (let texel = 0; texel < IRRADIANCE_TEXELS; texel++) {
        const towards = texelDirection(texel);
        const sum: IrradianceTexel = { light: [0, 0, 0], weight: 0 };
        merged.forEach((light, bin) => {
            if (!light) return;
            // The same weight as irradianceWeight(texel, bin, theta, frame), with the texel's direction worked out once.
            const cosine = cosineWeight(towards, binDirection(bin, theta, frame));
            for (let channel = 0; channel < 3; channel++) sum.light[channel] += light[channel] * cosine;
            sum.weight += cosine;
        });
        texels.push(storedIrradianceTexel(sum, lightStorage));
    }
    return texels;
}

/** The four texels of an irradiance map around a normal, with their bilinear weights. */
export function texelsAround(normal: Vec3): { texel: number; weight: number }[] {
    const [u, v] = octahedralEncode(normal);
    // Texel centres are at whole numbers plus a half.
    const x = u * IRRADIANCE_SIZE - 0.5;
    const y = v * IRRADIANCE_SIZE - 0.5;
    const lowerX = Math.floor(x);
    const lowerY = Math.floor(y);
    const alongX = x - lowerX;
    const alongY = y - lowerY;
    return [0, 1, 2, 3].map((corner) => ({
        texel: octahedralTexel(lowerX + (corner & 1), lowerY + (corner >> 1)),
        weight: (corner & 1 ? alongX : 1 - alongX) * (corner >> 1 ? alongY : 1 - alongY),
    }));
}

/** A first-cascade probe as the shading reads it. */
export interface ShadingProbe {
    /** The probe's count of rays seen. */
    raysSeen: number;
    irradiance: readonly IrradianceTexel[];
}

export interface Shaded {
    /** Irradiance on the surface: π times the average light over the cosine lobe of its normal. Times albedo / π, the diffuse light it sends on. */
    irradiance: [number, number, number];
    /** False where no probe around the surface has light: the irradiance is then 0 and means nothing. */
    known: boolean;
}

/**
 * The irradiance on a surface point from the first-cascade probes around it.
 *
 * In each level of detail the surface uses, the 8 probes around it are
 * interpolated, each weighted by distance and by the rays it has seen, over
 * the weight of those that exist (the same "sparse trilinear" as the merge,
 * section 4). The levels are then blended by their weights (section 4.1). A
 * level without any probe is left out.
 *
 * @param probeAt The first-cascade probe of a cell in a level of detail, if there is one.
 */
export function shade(
    settings: SplitRcSettings,
    position: Vec3,
    normal: Vec3,
    camera: Vec3,
    probeAt: (cell: Vec3, level: number) => ShadingProbe | undefined,
): Shaded {
    const texels = texelsAround(normal);
    const blended = [0, 0, 0];
    let levelWeights = 0;
    for (const { level, weight: levelWeight } of levelsOf(settings, position, camera)) {
        if (!(levelWeight > 0)) continue;
        const spacing = probeSpacing(settings, level, 0);
        // The point the surface picked its cell from, in cells, measured from the probes: they sit at cell centres.
        const point = [0, 1, 2].map((axis) => (position[axis] + normal[axis] * spacing * KEY_OFFSET) / spacing - 0.5);
        const lower = point.map(Math.floor);
        const along = point.map((coordinate, axis) => coordinate - lower[axis]);
        const sum: IrradianceTexel = { light: [0, 0, 0], weight: 0 };
        for (let corner = 0; corner < 8; corner++) {
            const upper = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
            const probe = probeAt([lower[0] + upper[0], lower[1] + upper[1], lower[2] + upper[2]], level);
            if (!probe) continue;
            const probeWeight = [0, 1, 2].reduce((weight, axis) => weight * (upper[axis] ? along[axis] : 1 - along[axis]), 1) * probe.raysSeen;
            for (const { texel, weight } of texels) {
                const stored = probe.irradiance[texel];
                for (let channel = 0; channel < 3; channel++) sum.light[channel] += stored.light[channel] * weight * probeWeight;
                sum.weight += stored.weight * weight * probeWeight;
            }
        }
        if (!(sum.weight > 0)) continue;
        for (let channel = 0; channel < 3; channel++) blended[channel] += (sum.light[channel] / sum.weight) * levelWeight;
        levelWeights += levelWeight;
    }
    const divisor = Math.max(levelWeights, MIN_LEVEL_WEIGHT);
    return {
        irradiance: [(blended[0] / divisor) * Math.PI, (blended[1] / divisor) * Math.PI, (blended[2] / divisor) * Math.PI],
        known: levelWeights > 0,
    };
}
