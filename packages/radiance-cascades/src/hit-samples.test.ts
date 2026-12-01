/**
 * The training rays from hits (pmndrs/gi#152, `hitSamples`)
 * on the CPU: the normal packed into a lane's source word, the
 * cosine-distributed directions, the factor that turns one ray's light into
 * an irradiance target, and how a training step's records split between the
 * screen's pixels and the rays. What the GPU does with them is checked on
 * `rc-split-bounce-network`.
 */

import { describe, expect, it } from 'vitest';
import type { Vec3 } from './directions.ts';
import { packAlbedo, unpackAlbedo } from './transport.ts';
import {
    checkHitSamples,
    cosineDirection,
    hitSampleIrradiance,
    hitSampleLift,
    hitSampleSurface,
    NORMAL_STEPS,
    networkTrainingBatch,
    packHitNormal,
    SPLIT_RC_HIT_NORMAL_WGSL,
    unpackHitNormal,
} from './wgsl/hit-samples.ts';
import { NETWORK_TRAIN_BINDING, splitRcNetworkTrainHooksWgsl } from './wgsl/network.ts';
import { NO_RAY, RAY_ORIGIN_OFFSET } from './wgsl/rays.ts';
import { resolveSplitRcSettings } from './settings.ts';
import { splitRcHitSampleRaysWgsl } from './wgsl/hit-samples.ts';

/** Unit normals spread over the sphere (a Fibonacci spiral), and the axes and the octahedron's folds, where packing is easiest to get wrong. */
function testNormals(): Vec3[] {
    const normals: Vec3[] = [];
    const count = 4096;
    for (let index = 0; index < count; index++) {
        const z = 1 - (2 * (index + 0.5)) / count;
        const radius = Math.sqrt(1 - z * z);
        const phi = index * Math.PI * (3 - Math.sqrt(5));
        normals.push([radius * Math.cos(phi), radius * Math.sin(phi), z]);
    }
    const s = Math.SQRT1_2;
    normals.push([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [s, 0, -s], [-s, 0, -s], [0, s, -s], [0, -s, -s], [s, s, 0], [-s, -s, 0]);
    return normals;
}

const angleBetween = (a: Vec3, b: Vec3): number => Math.acos(Math.min(1, Math.max(-1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])));

describe("the network's training rays from hits", () => {
    it('packs a normal into one word and back to within 1e-4 radians, never as NO_RAY', () => {
        let worst = 0;
        for (const normal of testNormals()) {
            const word = packHitNormal(normal);
            expect(word).not.toBe(NO_RAY);
            expect(Number.isInteger(word) && word >= 0 && word <= 0xffffffff).toBe(true);
            worst = Math.max(worst, angleBetween(normal, unpackHitNormal(word)));
        }
        expect(worst).toBeLessThan(1e-4);
        // Each coordinate's top value is left out, so the largest word is 0xfffefffe.
        expect(NORMAL_STEPS).toBe(0xfffe);
        expect(packHitNormal([1, 0, 0])).toBe(((0x7fff << 16) | 0xfffe) >>> 0);
    });

    it('has the WGSL pack with the same steps and the same rounding as the CPU', () => {
        expect(SPLIT_RC_HIT_NORMAL_WGSL).toContain(`const SPLIT_RC_NORMAL_STEPS = ${NORMAL_STEPS}.0;`);
        // floor(x + 0.5), as Math.floor(x + 0.5) on the CPU: WGSL's round() takes halves to even.
        expect(SPLIT_RC_HIT_NORMAL_WGSL).toContain('* SPLIT_RC_NORMAL_STEPS + 0.5))');
        const code = SPLIT_RC_HIT_NORMAL_WGSL.split('\n').filter((line) => !line.trim().startsWith('//'));
        expect(code.some((line) => /\bround\(/.test(line))).toBe(false);
    });

    it('draws unit directions on the normal\'s side, cosine-distributed: E[cos θ] = 2/3', () => {
        const normal: Vec3 = [0.36, -0.48, 0.8];
        const side = 128;
        let sumCosine = 0;
        for (let row = 0; row < side; row++) {
            for (let column = 0; column < side; column++) {
                // A stratified grid of the unit square: the estimate's error is well under the limit below.
                const direction = cosineDirection(normal, [(row + 0.5) / side, (column + 0.5) / side]);
                expect(Math.hypot(...direction)).toBeCloseTo(1, 6);
                const cosine = direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2];
                expect(cosine).toBeGreaterThanOrEqual(-1e-6);
                sumCosine += cosine;
            }
        }
        // With density cos θ / π, the mean cosine is ∫ cos² θ dω / π = (2π / 3) / π.
        expect(sumCosine / (side * side)).toBeCloseTo(2 / 3, 3);
        // Facing straight down too, where the tangent frame takes its other sign.
        const down = cosineDirection([0, 0, -1], [0.25, 0.5]);
        expect(down[2]).toBeLessThan(0);
    });

    it('turns one ray\'s light into the irradiance it estimates, π × L, so a white furnace stays exact', () => {
        // A box where every direction brings L = 1: every ray's target, whatever its direction, is the exact irradiance π.
        expect(hitSampleIrradiance([1, 1, 1])).toEqual([Math.PI, Math.PI, Math.PI]);
        // Split RC shades a pixel's irradiance as π times its cosine-weighted mean light, so the
        // screen's targets in that box are π too: both kinds of record ask for the same answer.
        const screenTarget = Math.PI * 1;
        expect(hitSampleIrradiance([1, 1, 1])[0]).toBeCloseTo(screenTarget, 12);
        // A hit adds albedo / π × the answer: the albedo times the mean light, as the cascades' own
        // bounce adds albedo × its cosine-weighted mean. With the albedo as a result packs it:
        const albedo = unpackAlbedo(packAlbedo([0.5, 0.5, 0.5]))[0];
        expect((albedo / Math.PI) * hitSampleIrradiance([1, 1, 1])[0]).toBeCloseTo(albedo * 1, 12);
        // The light under a sky of L = cos(angle from the normal): exact E = ∫ cos² dω = 2π / 3.
        const side = 128;
        let sum = 0;
        for (let row = 0; row < side; row++) {
            for (let column = 0; column < side; column++) {
                const direction = cosineDirection([0, 1, 0], [(row + 0.5) / side, (column + 0.5) / side]);
                sum += hitSampleIrradiance([direction[1], direction[1], direction[1]])[0];
            }
        }
        expect(sum / (side * side)).toBeCloseTo((2 * Math.PI) / 3, 2);
        // Light is never negative in a target.
        expect(hitSampleIrradiance([-1, 0, 2])).toEqual([0, 0, 2 * Math.PI]);
    });

    it('splits a training step: the pixels first, then the rays; none of them rays by default', () => {
        // The default: today's count, all pixels.
        expect(networkTrainingBatch(57600, 0, 16384)).toEqual({ records: 16384, pixelRecords: 16384, hitRecords: 0 });
        expect(networkTrainingBatch(1000, 0, 16384)).toEqual({ records: 1000, pixelRecords: 1000, hitRecords: 0 });
        // The experiment's 4,096 rays on a screen of more lanes than the batch.
        expect(networkTrainingBatch(57600, 4096, 16384)).toEqual({ records: 16384, pixelRecords: 12288, hitRecords: 4096 });
        // Fewer lanes than the batch: every lane's pixel draw and every ray.
        expect(networkTrainingBatch(1000, 4096, 16384)).toEqual({ records: 5096, pixelRecords: 1000, hitRecords: 4096 });
        // A batch smaller than the rays: all of it rays.
        expect(networkTrainingBatch(57600, 4096, 2048)).toEqual({ records: 2048, pixelRecords: 0, hitRecords: 2048 });
        // No screen yet: only the rays (which then have no hit to start from, and teach nothing).
        expect(networkTrainingBatch(0, 4096, 16384)).toEqual({ records: 4096, pixelRecords: 0, hitRecords: 4096 });
    });

    it('takes only whole counts of 0 or more', () => {
        expect(() => checkHitSamples(0)).not.toThrow();
        expect(() => checkHitSamples(4096)).not.toThrow();
        expect(() => checkHitSamples(-1)).toThrow(RangeError);
        expect(() => checkHitSamples(1.5)).toThrow(RangeError);
        expect(() => checkHitSamples(Number.NaN)).toThrow(RangeError);
    });

    it('leaves the training hooks as they were without rays, and binds the rays read only with them', () => {
        const options = { encoding: '// encoding\n', box: { min: [-1, -1, -1], max: [1, 1, 1] } as const };
        const without = splitRcNetworkTrainHooksWgsl(options);
        expect(splitRcNetworkTrainHooksWgsl({ ...options, hitSamples: 0 })).toBe(without);
        expect(without).not.toContain('splitRcNetworkHitSample');
        expect(without).not.toMatch(/var<storage/);
        expect(() => splitRcNetworkTrainHooksWgsl({ ...options, hitSamples: 4096 })).toThrow(/settings/);
        const withRays = splitRcNetworkTrainHooksWgsl({ ...options, hitSamples: 4096, splitRc: resolveSplitRcSettings() });
        expect(withRays).toContain('const SPLIT_RC_NETWORK_HIT_SAMPLES = 4096u;');
        expect(withRays).toContain(`@group(1) @binding(${NETWORK_TRAIN_BINDING.rays}) var<storage, read> rays: array<SplitRcRay>;`);
        expect(withRays).toContain(`@group(1) @binding(${NETWORK_TRAIN_BINDING.lanes}) var<storage, read> lanes: array<SplitRcLane>;`);
        expect(withRays.match(/var<storage/g)).toHaveLength(2);
        // The last records of the step are the rays, by the engine's own record count.
        expect(withRays).toContain('let firstHitRecord = nnState.count - hitRecords;');
        expect(withRays).toContain('return SPLIT_RC_NETWORK_PI * max(radiance, vec3f(0.0));');
        // The input is the surface point, the ray's lift taken back off, not the lifted origin.
        expect(withRays).toContain('splitRcNetworkInputs(splitRcHitSampleSurface(ray.origin, normal), normal)');
    });

    it('takes the lift back off a training ray\'s origin: the surface point it started from, at every distance', () => {
        const settings = resolveSplitRcSettings();
        const camera: Vec3 = [0.3, 1.5, -0.2];
        let worst = 0;
        for (const distance of [0.5, 3, 7.9, 8.1, 30, 200, 1e5]) {
            for (const normal of [[0, 1, 0], [-1, 0, 0], [0.6, 0, 0.8]] as Vec3[]) {
                const hit: Vec3 = [camera[0] + distance, 0.25, camera[2] - 0.4 * distance];
                const lift = hitSampleLift(settings, hit, camera);
                const origin: Vec3 = [hit[0] + normal[0] * lift, hit[1] + normal[1] * lift, hit[2] + normal[2] * lift];
                const back = hitSampleSurface(settings, origin, normal, camera);
                worst = Math.max(worst, Math.hypot(back[0] - hit[0], back[1] - hit[1], back[2] - hit[2]) / lift);
            }
        }
        // Exact but for rounding: the lift's level is the hit's.
        expect(worst).toBeLessThan(1e-9);
        // 3 mm near the camera at the default spacing, growing with each level.
        expect(hitSampleLift(settings, [camera[0] + 1, 0, camera[2]], camera)).toBeCloseTo(settings.spacing * RAY_ORIGIN_OFFSET, 12);
        // 40 m off is level 4 at the default reach of 4 m: 16 times the spacing.
        expect(hitSampleLift(settings, [camera[0] + 40, 0, camera[2]], camera)).toBeCloseTo(16 * settings.spacing * RAY_ORIGIN_OFFSET, 12);
    });

    it('makes no training ray on the solver\'s first frame, after a reset too, and lifts with the shared function', () => {
        const code = splitRcHitSampleRaysWgsl();
        expect(code).toContain('let hasLastFrame = rayGrid.lanes > 0u && splitRcFrame.frame > 1u;');
        expect(code).toContain('hit.position + normal * splitRcHitSampleLift(hit.position)');
    });
});
