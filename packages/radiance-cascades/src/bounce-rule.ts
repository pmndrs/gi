/**
 * The second bounce's rules, on the CPU (section 6 of the paper,
 * "Multibounce"). `wgsl/bounce.ts` does the same on the GPU and explains
 * the scheme; the GPU page `rc-split-bounce` checks the two against each
 * other.
 */

import { keyOf, levelsOf, secondaryLevel, surfaceCell } from './cells.ts';
import { binDirection, faceForward, projectLine, type DirectionFrame, type Vec3 } from './directions.ts';
import type { Merged } from './merge-rule.ts';
import { pcg3d, unitFraction } from './sequence.ts';
import { polarResolution, probeSpacing, type SplitRcSettings } from './settings.ts';
import { BOUNCE_DIRECTION_SALT, MIN_BOUNCE_WEIGHT } from './wgsl/bounce.ts';
import { RAY_ORIGIN_OFFSET } from './wgsl/rays.ts';

/** Where a surface point's second-bounce probe is, or null where the levels of detail end. */
export function secondaryProbeAt(settings: SplitRcSettings, position: Vec3, normal: Vec3, camera: Vec3): { level: number; key: number } | null {
    const level = secondaryLevel(settings, position, camera);
    if (level < 0) return null;
    return { level, key: keyOf(surfaceCell(settings, position, normal, level, 0), level) };
}

/**
 * The ray a lane traces from a hit: a random direction on the hit's side,
 * from a point lifted off the surface by the share of the spacing a pixel's
 * ray there would be.
 *
 * @param ownLevel The hit's own level of detail (`levelOf()`), not its coarser probe's.
 */
export function hitRay(settings: SplitRcSettings, lane: number, frame: number, position: Vec3, normal: Vec3, ownLevel: number): { origin: Vec3; direction: Vec3 } {
    const [a, b] = pcg3d(lane, frame, BOUNCE_DIRECTION_SALT);
    const direction = faceForward(projectLine([unitFraction(a), unitFraction(b)], settings.directionFrame), normal);
    const lift = probeSpacing(settings, ownLevel, 0) * RAY_ORIGIN_OFFSET;
    return { origin: [position[0] + normal[0] * lift, position[1] + normal[1] * lift, position[2] + normal[2] * lift], direction };
}

/**
 * The average light over the cosine lobe of a normal, from a second-bounce
 * probe's merged directions: what a hit there reflects, times its albedo.
 * Directions without light are left out. Black with none.
 *
 * @param merged The probe's merged light per direction, from the frame before.
 * @param theta The first cascade's polar resolution.
 * @param frame How the directions' layout sits in the world (the solver's `directionFrame`).
 */
export function secondaryLight(merged: readonly Merged[], normal: Vec3, theta: number, frame: DirectionFrame): [number, number, number] {
    const sum = [0, 0, 0];
    let weight = 0;
    merged.forEach((light, bin) => {
        if (!light) return;
        const from = binDirection(bin, theta, frame);
        const cosine = from[0] * normal[0] + from[1] * normal[1] + from[2] * normal[2];
        if (!(cosine > 0)) return;
        for (let channel = 0; channel < 3; channel++) sum[channel] += light[channel] * cosine;
        weight += cosine;
    });
    const divisor = Math.max(weight, MIN_BOUNCE_WEIGHT);
    return [sum[0] / divisor, sum[1] / divisor, sum[2] / divisor];
}

/**
 * Where the screen's probes at a surface point are: the one or two levels of
 * detail a pixel there uses, with the pixel's blend weights. What a hit with
 * no second-bounce probe reads with `bounceFromScreenProbes`.
 */
export function screenProbesAt(settings: SplitRcSettings, position: Vec3, normal: Vec3, camera: Vec3, bias = 0): { level: number; key: number; weight: number }[] {
    return levelsOf(settings, position, camera, bias)
        .filter(({ weight }) => weight > 0)
        .map(({ level, weight }) => ({ level, weight, key: keyOf(surfaceCell(settings, position, normal, level, 0), level) }));
}

/**
 * The average light over the cosine lobe of a hit's normal, as a traced ray
 * finds it (`secondaryLight()` in `wgsl/bounce.ts`): from the hit's
 * second-bounce probe; where it has none, black, or with
 * `bounceFromScreenProbes` the screen's probes there, blended by a pixel's
 * weights over those that exist.
 *
 * @param mergedOf Last frame's merged light of the first-cascade probe with a key, or null where
 *   no probe has it or the probe took its slot this frame.
 */
export function hitLight(
    settings: SplitRcSettings,
    position: Vec3,
    normal: Vec3,
    camera: Vec3,
    mergedOf: (key: number) => readonly Merged[] | null,
    bias = 0,
): [number, number, number] {
    const theta = polarResolution(settings, 0);
    const level = secondaryLevel(settings, position, camera, bias);
    if (level < 0) return [0, 0, 0];
    const own = mergedOf(keyOf(surfaceCell(settings, position, normal, level, 0), level));
    if (own) return secondaryLight(own, normal, theta, settings.directionFrame);
    if (!settings.bounceFromScreenProbes) return [0, 0, 0];
    const sum = [0, 0, 0];
    let weight = 0;
    for (const probe of screenProbesAt(settings, position, normal, camera, bias)) {
        const merged = mergedOf(probe.key);
        if (!merged) continue;
        const light = secondaryLight(merged, normal, theta, settings.directionFrame);
        for (let channel = 0; channel < 3; channel++) sum[channel] += light[channel] * probe.weight;
        weight += probe.weight;
    }
    return weight > 0 ? [sum[0] / weight, sum[1] / weight, sum[2] / weight] : [0, 0, 0];
}
