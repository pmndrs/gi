/**
 * What reading light through the first cascade's 32 directions does to the
 * Cornell box's light, bounce after bounce, on the CPU: a model of
 * `scenes/src/procedural/cornell-box.ts` (walls, both turned blocks, the
 * glowing panel or the point light) with an answer worked out from the same
 * rays, read as the accuracy page's `inside-from-red-wall` view sees it.
 * A study for that view: on the GPU the `'diagonal'` direction frame reads it
 * 5% (point light) and 8% (panel) brighter than the path tracer, where
 * today's layout reads it within half a percent (progress
 * 2026-12-08-src-6-turned-layout-and-bounce-level).
 *
 * The same model as `gather-rooms.test.ts`, for rectangles facing any way:
 * each surface is cut into patches about 0.25 m across, each patch casts 256
 * rays evenly over its half of the sphere, and each patch's irradiance is
 * either the exact Monte Carlo estimate or Split RC's reading of the same
 * rays sorted into the 32 directions and weighted in each of the ways of
 * `testing/lobe-weights.ts` (the solver's is `'centre'`).
 * The panel's light reaches the patches through the rays, as it reaches
 * Split RC's probes; the point light's own light is worked out at each patch
 * and left out of its irradiance, as the accuracy page leaves it out. Light
 * is in rgb, compared as luminance.
 *
 * What this leaves out of Split RC on purpose: probes, their spacing and
 * interpolation, the cascades' intervals, the history. So a gap here is the
 * 32 directions' alone.
 */

import { describe, expect, it } from 'vitest';
import { binOf, type DirectionFrame, type Vec3 } from './directions.ts';
import { directionCount, polarResolution, resolveSplitRcSettings } from './settings.ts';
import { lobeWeights, type LobeWeighting } from './testing/lobe-weights.ts';

const settings = resolveSplitRcSettings();
const theta = polarResolution(settings, 0);
const bins = directionCount(settings, 0);

type Rgb = [number, number, number];

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: Vec3, factor: number): Vec3 => [a[0] * factor, a[1] * factor, a[2] * factor];
const luminance = (light: readonly number[]) => 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2];

/** A rectangle: `corner` plus any mix of its two edges, at right angles. Light reaches it from the `normal` side only. */
interface Quad {
    readonly name: string;
    readonly corner: Vec3;
    readonly edgeU: Vec3;
    readonly edgeV: Vec3;
    readonly normal: Vec3;
    readonly albedo: Rgb;
    /** Light it sends out by itself (the panel), on top of what it reflects. */
    readonly emission: Rgb;
}

// scenes/src/procedural/cornell-box.ts
const WIDTH = 5.55;
const HEIGHT = 5.488;
const DEPTH = 5.592;
const WHITE: Rgb = [0.725, 0.71, 0.68];
const RED: Rgb = [0.63, 0.065, 0.05];
const GREEN: Rgb = [0.14, 0.45, 0.091];
const BLACK: Rgb = [0, 0, 0];
const PANEL = { size: [1.3, 1.05], radiance: [17, 12, 4] as Rgb };
const POINT_LIGHT = { position: [WIDTH / 2, HEIGHT - 0.3, DEPTH / 2] as Vec3, color: [1, 0.72, 0.28] as Rgb, intensity: 15, range: 20 };

/** The four upright faces and the top of a box turned `yawDegrees` about y (`composeTransform()` in the scenes package). */
function boxFaces(name: string, centre: Vec3, size: Vec3, yawDegrees: number): Quad[] {
    const angle = (yawDegrees * Math.PI) / 180;
    const x: Vec3 = [Math.cos(angle), 0, -Math.sin(angle)];
    const y: Vec3 = [0, 1, 0];
    const z: Vec3 = [Math.sin(angle), 0, Math.cos(angle)];
    const half = scale(size, 0.5);
    const face = (side: string, normal: Vec3, outward: number, edgeU: Vec3, edgeV: Vec3): Quad => ({
        name: `${name} ${side}`,
        // The face's centre, less half of each edge.
        corner: add(add(add(centre, scale(normal, outward)), scale(edgeU, -0.5)), scale(edgeV, -0.5)),
        edgeU,
        edgeV,
        normal,
        albedo: WHITE,
        emission: BLACK,
    });
    return [
        face('+x', x, half[0], scale(z, size[2]), scale(y, size[1])),
        face('-x', scale(x, -1), half[0], scale(z, size[2]), scale(y, size[1])),
        face('+z', z, half[2], scale(x, size[0]), scale(y, size[1])),
        face('-z', scale(z, -1), half[2], scale(x, size[0]), scale(y, size[1])),
        face('top', y, half[1], scale(x, size[0]), scale(z, size[2])),
    ];
}

function cornellQuads(light: 'panel' | 'point'): Quad[] {
    const wall = (name: string, corner: Vec3, edgeU: Vec3, edgeV: Vec3, normal: Vec3, albedo: Rgb): Quad => ({ name, corner, edgeU, edgeV, normal, albedo, emission: BLACK });
    const quads = [
        wall('floor', [0, 0, 0], [WIDTH, 0, 0], [0, 0, DEPTH], [0, 1, 0], WHITE),
        wall('ceiling', [0, HEIGHT, 0], [WIDTH, 0, 0], [0, 0, DEPTH], [0, -1, 0], WHITE),
        wall('back', [0, 0, 0], [WIDTH, 0, 0], [0, HEIGHT, 0], [0, 0, 1], WHITE),
        wall('red', [0, 0, 0], [0, HEIGHT, 0], [0, 0, DEPTH], [1, 0, 0], RED),
        wall('green', [WIDTH, 0, 0], [0, HEIGHT, 0], [0, 0, DEPTH], [-1, 0, 0], GREEN),
        ...boxFaces('tall block', [1.865, 1.65, 2.08], [1.65, 3.3, 1.65], 17),
        ...boxFaces('short block', [3.7, 0.825, 3.9], [1.65, 1.65, 1.65], -18),
    ];
    if (light === 'panel') {
        const [sizeX, sizeZ] = PANEL.size;
        quads.push({
            name: 'panel',
            corner: [(WIDTH - sizeX) / 2, HEIGHT - 0.002, (DEPTH - sizeZ) / 2],
            edgeU: [sizeX, 0, 0],
            edgeV: [0, 0, sizeZ],
            normal: [0, -1, 0],
            albedo: BLACK,
            emission: PANEL.radiance,
        });
    }
    return quads;
}

/** A point on a quad as fractions along its two edges. */
function onQuad(quad: Quad, point: Vec3): [number, number] {
    const offset: Vec3 = [point[0] - quad.corner[0], point[1] - quad.corner[1], point[2] - quad.corner[2]];
    return [dot(offset, quad.edgeU) / dot(quad.edgeU, quad.edgeU), dot(offset, quad.edgeV) / dot(quad.edgeV, quad.edgeV)];
}

/** The nearest quad a ray meets from its front, or null (out through the open front). */
function trace(quads: readonly Quad[], origin: Vec3, direction: Vec3, maxDistance = Infinity): { quad: number; distance: number } | null {
    let nearest: { quad: number; distance: number } | null = null;
    quads.forEach((quad, index) => {
        const facing = dot(direction, quad.normal);
        if (facing >= 0) return;
        const distance = dot([quad.corner[0] - origin[0], quad.corner[1] - origin[1], quad.corner[2] - origin[2]], quad.normal) / facing;
        if (!(distance > 1e-5) || distance >= maxDistance || (nearest && distance >= nearest.distance)) return;
        const [u, v] = onQuad(quad, add(origin, scale(direction, distance)));
        if (u < 0 || u > 1 || v < 0 || v > 1) return;
        nearest = { quad: index, distance };
    });
    return nearest;
}

const PATCH_SIDE = 0.25;
const RAYS_PER_SIDE = 16;
const RAYS = RAYS_PER_SIDE * RAYS_PER_SIDE;
const BOUNCES = 30;

interface Patch {
    readonly quad: number;
    readonly centre: Vec3;
    readonly area: number;
}

/** A small, repeatable random sequence (a linear congruential generator). */
function randomSequence(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 4294967296;
    };
}

/** The model: patches, the point light's own light at each, and every patch's rays with what they hit and their bin in either frame. */
function buildModel(light: 'panel' | 'point') {
    const quads = cornellQuads(light);
    const patches: Patch[] = [];
    const grids = quads.map((quad, index) => {
        const lengthU = Math.hypot(...quad.edgeU);
        const lengthV = Math.hypot(...quad.edgeV);
        const columns = Math.max(1, Math.round(lengthU / PATCH_SIDE));
        const rows = Math.max(1, Math.round(lengthV / PATCH_SIDE));
        const first = patches.length;
        for (let column = 0; column < columns; column++) {
            for (let row = 0; row < rows; row++) {
                const centre = add(add(quad.corner, scale(quad.edgeU, (column + 0.5) / columns)), scale(quad.edgeV, (row + 0.5) / rows));
                patches.push({ quad: index, centre, area: (lengthU / columns) * (lengthV / rows) });
            }
        }
        return { first, columns, rows };
    });
    const patchAt = (quadIndex: number, point: Vec3): number => {
        const grid = grids[quadIndex];
        const [u, v] = onQuad(quads[quadIndex], point);
        const column = Math.min(grid.columns - 1, Math.max(0, Math.floor(u * grid.columns)));
        const row = Math.min(grid.rows - 1, Math.max(0, Math.floor(v * grid.rows)));
        return grid.first + column * grid.rows + row;
    };
    // three's point light, intensity / max(d², 0.01), windowed at its range, with its shadow.
    const direct: Rgb[] = patches.map((patch) => {
        if (light !== 'point') return [0, 0, 0];
        const normal = quads[patch.quad].normal;
        const towards: Vec3 = [POINT_LIGHT.position[0] - patch.centre[0], POINT_LIGHT.position[1] - patch.centre[1], POINT_LIGHT.position[2] - patch.centre[2]];
        const distance = Math.hypot(...towards);
        const direction = scale(towards, 1 / distance);
        const cosine = dot(direction, normal);
        if (cosine <= 0 || trace(quads, add(patch.centre, scale(normal, 1e-4)), direction, distance - 1e-4)) return [0, 0, 0];
        const window = Math.max(0, Math.min(1, 1 - (distance / POINT_LIGHT.range) ** 4)) ** 2;
        const strength = (POINT_LIGHT.intensity * cosine * window) / Math.max(distance * distance, 0.01);
        return [POINT_LIGHT.color[0] * strength, POINT_LIGHT.color[1] * strength, POINT_LIGHT.color[2] * strength];
    });
    const hit = new Int32Array(patches.length * RAYS).fill(-1);
    const cosine = new Float32Array(patches.length * RAYS);
    const binWorld = new Uint8Array(patches.length * RAYS);
    const binDiagonal = new Uint8Array(patches.length * RAYS);
    const random = randomSequence(2468);
    patches.forEach((patch, index) => {
        const quad = quads[patch.quad];
        const across = scale(quad.edgeU, 1 / Math.hypot(...quad.edgeU));
        const along = scale(quad.edgeV, 1 / Math.hypot(...quad.edgeV));
        const side = Math.sqrt(patch.area);
        for (let ray = 0; ray < RAYS; ray++) {
            // Evenly over the half sphere: the cosine to the normal is uniform in [0, 1].
            const up = ((ray % RAYS_PER_SIDE) + random()) / RAYS_PER_SIDE;
            const turn = 2 * Math.PI * ((Math.floor(ray / RAYS_PER_SIDE) + random()) / RAYS_PER_SIDE);
            const out = Math.sqrt(Math.max(0, 1 - up * up));
            const direction = add(scale(quad.normal, up), add(scale(across, out * Math.cos(turn)), scale(along, out * Math.sin(turn))));
            const origin = add(add(add(patch.centre, scale(across, (random() - 0.5) * side)), scale(along, (random() - 0.5) * side)), scale(quad.normal, 1e-4));
            const slot = index * RAYS + ray;
            cosine[slot] = up;
            binWorld[slot] = binOf(direction, theta, 'world');
            binDiagonal[slot] = binOf(direction, theta, 'diagonal');
            const found = trace(quads, origin, direction);
            if (found) hit[slot] = patchAt(found.quad, add(origin, scale(direction, found.distance)));
        }
    });
    return { quads, patches, direct, hit, cosine, binWorld, binDiagonal };
}

type Model = ReturnType<typeof buildModel>;

/** How a patch reads its rays: exact, or through the 32 directions (as in `gather-rooms.test.ts`). */
type Gather = 'exact' | { frame: DirectionFrame; weighting: LobeWeighting };

const GATHERS: Record<string, Exclude<Gather, 'exact'>> = {
    'today (world, centre)': { frame: 'world', weighting: 'centre' },
    'diagonal, centre': { frame: 'diagonal', weighting: 'centre' },
    'world, integrated': { frame: 'world', weighting: 'integrated' },
    'diagonal, integrated': { frame: 'diagonal', weighting: 'integrated' },
    'world, patches at the normal': { frame: 'world', weighting: 'patches at the normal' },
    'diagonal, patches at the normal': { frame: 'diagonal', weighting: 'patches at the normal' },
};

/** Each patch's irradiance through its rays after `bounces` gathers, in rgb (the point light's own light at the patch left out). */
function solve(model: Model, gather: Gather, bounces: number): Rgb[] {
    const { quads, patches, direct, hit, cosine } = model;
    const weightsByQuad = quads.map((quad) => {
        if (gather === 'exact') return [];
        return lobeWeights(quad.normal, theta, gather.frame, gather.weighting);
    });
    const binOfRay = gather !== 'exact' && gather.frame === 'diagonal' ? model.binDiagonal : model.binWorld;
    let irradiance: Rgb[] = patches.map(() => [0, 0, 0]);
    for (let bounce = 0; bounce < bounces; bounce++) {
        // What each patch sends out: its own light, and its albedo over π times all the light that falls on it.
        const radiance = patches.map((patch, index): Rgb => {
            const quad = quads[patch.quad];
            return [0, 1, 2].map((channel) => quad.emission[channel] + (quad.albedo[channel] / Math.PI) * (direct[index][channel] + irradiance[index][channel])) as Rgb;
        });
        irradiance = patches.map((patch, index): Rgb => {
            if (quads[patch.quad].emission.some((value) => value > 0)) return [0, 0, 0];
            if (gather === 'exact') {
                const sum: Rgb = [0, 0, 0];
                for (let ray = 0; ray < RAYS; ray++) {
                    const target = hit[index * RAYS + ray];
                    if (target < 0) continue;
                    for (let channel = 0; channel < 3; channel++) sum[channel] += radiance[target][channel] * cosine[index * RAYS + ray];
                }
                return scale(sum, (2 * Math.PI) / RAYS) as Rgb;
            }
            const sums = Array.from({ length: bins }, (): Rgb => [0, 0, 0]);
            const counts = new Float64Array(bins);
            for (let ray = 0; ray < RAYS; ray++) {
                const bin = binOfRay[index * RAYS + ray];
                const target = hit[index * RAYS + ray];
                counts[bin] += 1;
                if (target >= 0) for (let channel = 0; channel < 3; channel++) sums[bin][channel] += radiance[target][channel];
            }
            const weights = weightsByQuad[patch.quad];
            const light: Rgb = [0, 0, 0];
            let weight = 0;
            for (let bin = 0; bin < bins; bin++) {
                if (counts[bin] === 0) continue;
                for (let channel = 0; channel < 3; channel++) light[channel] += (sums[bin][channel] / counts[bin]) * weights[bin];
                weight += weights[bin];
            }
            return weight > 0 ? (scale(light, Math.PI / weight) as Rgb) : [0, 0, 0];
        });
    }
    return irradiance;
}

/**
 * Each patch's share of the accuracy page's `inside-from-red-wall` view
 * (`scenes/manifests/cornell-box.json`: from (0.7, 3.0, 5.3) towards
 * (4.0, 1.6, 1.5), 65° tall, 1280 × 720): the pixels it covers, as its solid
 * angle from the camera over the cube of the cosine off the view's axis.
 * 0 for a patch outside the view or behind another surface.
 */
function viewShares(model: Model): number[] {
    const camera: Vec3 = [0.7, 3.0, 5.3];
    const target: Vec3 = [4.0, 1.6, 1.5];
    const forwardRaw: Vec3 = [target[0] - camera[0], target[1] - camera[1], target[2] - camera[2]];
    const forward = scale(forwardRaw, 1 / Math.hypot(...forwardRaw));
    const rightRaw: Vec3 = [forward[1] * 0 - forward[2] * 1, forward[2] * 0 - forward[0] * 0, forward[0] * 1 - forward[1] * 0];
    const right = scale(rightRaw, 1 / Math.hypot(...rightRaw));
    const up: Vec3 = [right[1] * forward[2] - right[2] * forward[1], right[2] * forward[0] - right[0] * forward[2], right[0] * forward[1] - right[1] * forward[0]];
    const halfHeight = Math.tan(((65 / 2) * Math.PI) / 180);
    const halfWidth = (halfHeight * 1280) / 720;
    return model.patches.map((patch) => {
        if (model.quads[patch.quad].emission.some((value) => value > 0)) return 0;
        const offset: Vec3 = [patch.centre[0] - camera[0], patch.centre[1] - camera[1], patch.centre[2] - camera[2]];
        const distance = Math.hypot(...offset);
        const depth = dot(offset, forward);
        if (depth <= 0 || Math.abs(dot(offset, right) / depth) > halfWidth || Math.abs(dot(offset, up) / depth) > halfHeight) return 0;
        const direction = scale(offset, 1 / distance);
        const facing = -dot(direction, model.quads[patch.quad].normal);
        if (facing <= 0) return 0;
        const seen = trace(model.quads, camera, direction);
        if (!seen || seen.quad !== patch.quad || Math.abs(seen.distance - distance) > 1e-3) return 0;
        return (patch.area * facing) / (distance * distance) / (depth / distance) ** 3;
    });
}

describe('the 32 directions in a model of the Cornell box (dark views study)', () => {
    it('reads the inside-from-red-wall view as the page does, for every way of reading', () => {
        const rows: string[] = [];
        const ratios: Record<string, number> = {};
        for (const light of ['point', 'panel'] as const) {
            const model = buildModel(light);
            const shares = viewShares(model);
            const viewMean = (values: readonly Rgb[]) => values.reduce((sum, value, index) => sum + luminance(value) * shares[index], 0);
            const surfaceMean = (values: readonly Rgb[], names: readonly string[]) => {
                let sum = 0;
                let area = 0;
                model.patches.forEach((patch, index) => {
                    if (!names.some((name) => model.quads[patch.quad].name.startsWith(name))) return;
                    sum += luminance(values[index]) * patch.area;
                    area += patch.area;
                });
                return sum / area;
            };
            const exact = solve(model, 'exact', BOUNCES);
            const surfaces = ['floor', 'ceiling', 'back', 'red', 'green', 'tall block', 'short block'];
            for (const [name, gather] of Object.entries(GATHERS)) {
                const read = solve(model, gather, BOUNCES);
                ratios[`${light} ${name}`] = viewMean(read) / viewMean(exact);
                const bySurface = surfaces.map((surface) => `${surface} ${(surfaceMean(read, [surface]) / surfaceMean(exact, [surface])).toFixed(3)}`);
                rows.push(`${light}, ${name}: view ${ratios[`${light} ${name}`].toFixed(3)}; ${bySurface.join(', ')}`);
            }
        }
        console.log(`The Cornell box, ${BOUNCES} bounces, 32 directions over exact, luminance (view: inside-from-red-wall's pixels):\n  ${rows.join('\n  ')}`);
        // The pattern the GPU shows: today's layout within 2% on this view, the turned one several percent bright.
        for (const light of ['point', 'panel']) {
            expect(Math.abs(ratios[`${light} today (world, centre)`] - 1)).toBeLessThan(0.02);
            expect(ratios[`${light} diagonal, centre`]).toBeGreaterThan(1.03);
            // Integrated weights don't bring it back, in either frame.
            for (const frame of ['world', 'diagonal']) expect(ratios[`${light} ${frame}, integrated`]).toBeGreaterThan(1.025);
        }
    });
});
