/**
 * EX.1: the hash grid's cells view looks a surface point up under every key
 * a ray reaching its front side could have made (debug-cells-wgsl.ts). Its
 * claim is that this list covers every real ray: whatever unit direction
 * arrives against the normal, and whatever its length, one of the view's
 * keys gives the same bucket, tile checksum and cell offset through the CPU
 * port of `HashGridCache_GetDesc`. This mirrors the WGSL's enumeration
 * (bins, the reachability and facing tests, the tied dominant axes, the
 * nudge, the two ray lengths) step for step.
 */

import { describe, expect, it } from 'vitest';
import { hashGridCacheGetDesc, type HashGridCacheDescConstants } from './hash-grid-cpu.ts';

type Vec3 = [number, number, number];

const BINS_PER_AXIS = 5;
const BIN_HALF_WIDTH = 0.25;
const DOMINANT_NUDGE = 0.1;
const LONG_RAY = 3.0e38;

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The view's lookups for a point with this normal: each a direction and a hit distance, as the WGSL makes them. */
function viewKeys(normal: Vec3): { direction: Vec3; hitDistance: number }[] {
    const keys: { direction: Vec3; hitDistance: number }[] = [];
    for (let index = 0; index < BINS_PER_AXIS ** 3; index++) {
        const bin: Vec3 = [index % BINS_PER_AXIS, Math.floor(index / BINS_PER_AXIS) % BINS_PER_AXIS, Math.floor(index / BINS_PER_AXIS ** 2)];
        const centre = bin.map((value) => value * 0.5 - 1) as Vec3;
        const low = centre.map((value) => Math.max(value - BIN_HALF_WIDTH, -1)) as Vec3;
        const high = centre.map((value) => Math.min(value + BIN_HALF_WIDTH, 1)) as Vec3;
        const nearest = low.map((value, axis) => Math.min(Math.max(0, value), high[axis])) as Vec3;
        const farthest = low.map((value, axis) => Math.max(Math.abs(value), Math.abs(high[axis]))) as Vec3;
        if (dot(nearest, nearest) > 1 || dot(farthest, farthest) < 1) continue;
        const leastCosine = dot(normal.map((value, axis) => (value > 0 ? low[axis] : high[axis])) as Vec3, normal);
        if (leastCosine >= 0) continue;
        const largest = Math.max(...centre.map(Math.abs));
        for (let axis = 0; axis < 3; axis++) {
            if (Math.abs(centre[axis]) !== largest) continue;
            const direction = [...centre] as Vec3;
            direction[axis] += DOMINANT_NUDGE * Math.sign(centre[axis]);
            keys.push({ direction, hitDistance: LONG_RAY }, { direction, hitDistance: 0 });
        }
    }
    return keys;
}

/** A small deterministic generator, so a failure repeats. */
function random(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 2 ** 32;
    };
}

function unitVector(next: () => number): Vec3 {
    const z = 2 * next() - 1;
    const angle = 2 * Math.PI * next();
    const radius = Math.sqrt(1 - z * z);
    return [radius * Math.cos(angle), radius * Math.sin(angle), z];
}

const CONSTANTS: HashGridCacheDescConstants = { cellSize: 0.01, minCellSize: 0.1, tileCellRatio: 8, numBuckets: 1 << 14 };
const EYE: Vec3 = [0.3, 1.7, 4.2];

describe("the hash grid's cells view", () => {
    it('looks up the key of every ray that can reach a point from its front side', () => {
        const next = random(106);
        let rays = 0;
        for (let trial = 0; trial < 4000; trial++) {
            const normal = unitVector(next);
            const point: Vec3 = [8 * next() - 4, 3 * next(), 8 * next() - 4];
            const direction = unitVector(next);
            if (dot(direction, normal) >= 0) continue; // leaving the surface: no hit on this side
            const hitDistance = next() < 0.5 ? 0.05 * next() : 2 + 20 * next();
            const real = hashGridCacheGetDesc({ eyePosition: EYE, hitPosition: point, direction, hitDistance }, CONSTANTS);
            const found = viewKeys(normal).some((key) => {
                const looked = hashGridCacheGetDesc({ eyePosition: EYE, hitPosition: point, direction: key.direction, hitDistance: key.hitDistance }, CONSTANTS);
                return looked.bucketIndex === real.bucketIndex && looked.tileHash === real.tileHash && looked.cellOffset[0] === real.cellOffset[0] && looked.cellOffset[1] === real.cellOffset[1];
            });
            expect(found, `normal ${normal.join(', ')}, direction ${direction.join(', ')}, hit distance ${hitDistance}`).toBe(true);
            rays++;
        }
        expect(rays).toBeGreaterThan(1500);
    });

    it('asks about a hundred keys a point, not every bin', () => {
        const counts = [[0, 1, 0] as Vec3, [Math.SQRT1_2, Math.SQRT1_2, 0] as Vec3, [0.577, 0.577, 0.577] as Vec3].map((normal) => viewKeys(normal).length);
        for (const count of counts) {
            expect(count).toBeGreaterThan(40);
            expect(count).toBeLessThan(250);
        }
    });
});
