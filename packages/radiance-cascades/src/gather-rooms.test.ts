/**
 * What reading light through the first cascade's 32 directions does to a
 * closed room's light, bounce after bounce, on the CPU: a model of two-room
 * (scenes/src/procedural/two-rooms.ts, without its furniture) with an answer
 * worked out from the same rays. A study for the accuracy page's dark room
 * (`viewer-split-rc-accuracy`, two-room's `dark-room-leak-view`: 16% low
 * against the path tracer, PROGRESS 2026-12-02).
 *
 * Each surface is cut into square patches, and each patch casts the same set
 * of rays, evenly over its half of the sphere, as Split RC's rays are. Two
 * ways of turning what the rays find into the patch's irradiance:
 *
 * - **exact:** the Monte Carlo estimate, 2π times the mean of light × cosine;
 * - **32 directions:** Split RC's (`irradianceMap()` and `shade()` in
 *   `shading-rule.ts`, `secondaryLight()` at a hit): the rays sorted into the
 *   32 directions, each direction's light the mean of its rays, then π times
 *   the average weighted by the cosine at each direction's centre.
 *
 * The lamp's light at a patch is worked out directly (with its shadow), as
 * the platform's transport does at a hit, and is left out of the patch's own
 * irradiance, as the accuracy page leaves it out. Then every bounce is
 * gathered again from the light the patches send on, 40 times, so the answer
 * holds every bounce. What this leaves out of Split RC on purpose: probes,
 * their spacing and interpolation, the cascades' intervals, the history. So a
 * gap here is the 32 directions' alone.
 *
 * With today's layout (Algorithm 2 around world z) every wall, floor and
 * ceiling of a box room faces a patch corner or a pole of the directions
 * (`gather-response.test.ts`). The solver's `'diagonal'` direction frame
 * turns the layout off them (`directions.ts`): the model sorts the same
 * rays into its bins and weighs them by its bins' centres.
 */

import { describe, expect, it } from 'vitest';
import { binOf, type DirectionFrame, type Vec3 } from './directions.ts';
import { directionCount, polarResolution, resolveSplitRcSettings } from './settings.ts';
import { lobeWeights, type LobeWeighting } from './testing/lobe-weights.ts';

const settings = resolveSplitRcSettings();
const theta = polarResolution(settings, 0);
const bins = directionCount(settings, 0);

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A rectangle facing one way along a world axis; light reaches it from that side only. */
interface Wall {
    readonly axis: 0 | 1 | 2;
    readonly facing: 1 | -1;
    /** Where it sits along its axis. */
    readonly at: number;
    /** Its extent along the other two axes, in order (x, y, z without `axis`). */
    readonly from: readonly [number, number];
    readonly to: readonly [number, number];
    readonly albedo: number;
    readonly room: 'A' | 'B' | 'doorway';
}

/** The two axes other than `axis`, in order. */
const otherAxes = (axis: number): [number, number] => (axis === 0 ? [1, 2] : axis === 1 ? [0, 2] : [0, 1]);

const HEIGHT = 2.8;
const DOORWAY = { z0: 1.55, z1: 2.45, top: 2.1 };
/** Albedos as the luminance of two-room's colours. */
const ALBEDO = { floor: 0.407, ceiling: 0.8, wallA: 0.705, wallB: 0.668, partition: 0.799 };

function twoRoomWalls(): Wall[] {
    const walls: Wall[] = [];
    for (const [room, x0, x1, wall] of [
        ['A', 0, 4, ALBEDO.wallA],
        ['B', 4.2, 8.2, ALBEDO.wallB],
    ] as const) {
        walls.push({ axis: 1, facing: 1, at: 0, from: [x0, 0], to: [x1, 4], albedo: ALBEDO.floor, room });
        walls.push({ axis: 1, facing: -1, at: HEIGHT, from: [x0, 0], to: [x1, 4], albedo: ALBEDO.ceiling, room });
        walls.push({ axis: 2, facing: 1, at: 0, from: [x0, 0], to: [x1, HEIGHT], albedo: wall, room });
        walls.push({ axis: 2, facing: -1, at: 4, from: [x0, 0], to: [x1, HEIGHT], albedo: wall, room });
    }
    walls.push({ axis: 0, facing: 1, at: 0, from: [0, 0], to: [HEIGHT, 4], albedo: ALBEDO.wallA, room: 'A' });
    walls.push({ axis: 0, facing: -1, at: 8.2, from: [0, 0], to: [HEIGHT, 4], albedo: ALBEDO.wallB, room: 'B' });
    // The partition's faces around the doorway (for axis x the other axes are y, then z).
    for (const [facing, at, room] of [
        [-1, 4, 'A'],
        [1, 4.2, 'B'],
    ] as const) {
        walls.push({ axis: 0, facing, at, from: [0, 0], to: [HEIGHT, DOORWAY.z0], albedo: ALBEDO.partition, room });
        walls.push({ axis: 0, facing, at, from: [0, DOORWAY.z1], to: [HEIGHT, 4], albedo: ALBEDO.partition, room });
        walls.push({ axis: 0, facing, at, from: [DOORWAY.top, DOORWAY.z0], to: [HEIGHT, DOORWAY.z1], albedo: ALBEDO.partition, room });
    }
    walls.push({ axis: 2, facing: 1, at: DOORWAY.z0, from: [4, 0], to: [4.2, DOORWAY.top], albedo: ALBEDO.partition, room: 'doorway' });
    walls.push({ axis: 2, facing: -1, at: DOORWAY.z1, from: [4, 0], to: [4.2, DOORWAY.top], albedo: ALBEDO.partition, room: 'doorway' });
    walls.push({ axis: 1, facing: -1, at: DOORWAY.top, from: [4, DOORWAY.z0], to: [4.2, DOORWAY.z1], albedo: ALBEDO.partition, room: 'doorway' });
    walls.push({ axis: 1, facing: 1, at: 0, from: [4, DOORWAY.z0], to: [4.2, DOORWAY.z1], albedo: ALBEDO.floor, room: 'doorway' });
    return walls;
}

/** two-room's lamp: three's point light, 1 / max(d², 0.01), windowed at its range (`giShadeDistanceAttenuation`). */
const LAMP = { position: [2, 2.45, 2] as Vec3, intensity: 12, range: 14 };

const PATCH_SIDE = 0.25;
/** Rays a patch: 16 × 16, stratified. */
const RAYS_PER_SIDE = 16;
const RAYS = RAYS_PER_SIDE * RAYS_PER_SIDE;
const BOUNCES = 40;

interface Patch {
    readonly wall: number;
    readonly centre: Vec3;
    readonly normal: Vec3;
    readonly area: number;
}

/** Splits each wall into patches about `PATCH_SIDE` across. */
function cutIntoPatches(walls: readonly Wall[]): { patches: Patch[]; patchAt: (wall: number, point: Vec3) => number } {
    const patches: Patch[] = [];
    const grids = walls.map((wall, index) => {
        const columns = Math.max(1, Math.round((wall.to[0] - wall.from[0]) / PATCH_SIDE));
        const rows = Math.max(1, Math.round((wall.to[1] - wall.from[1]) / PATCH_SIDE));
        const first = patches.length;
        const [u, v] = otherAxes(wall.axis);
        for (let column = 0; column < columns; column++) {
            for (let row = 0; row < rows; row++) {
                const centre: [number, number, number] = [0, 0, 0];
                centre[wall.axis] = wall.at;
                centre[u] = wall.from[0] + ((column + 0.5) / columns) * (wall.to[0] - wall.from[0]);
                centre[v] = wall.from[1] + ((row + 0.5) / rows) * (wall.to[1] - wall.from[1]);
                const normal: [number, number, number] = [0, 0, 0];
                normal[wall.axis] = wall.facing;
                patches.push({ wall: index, centre, normal, area: ((wall.to[0] - wall.from[0]) / columns) * ((wall.to[1] - wall.from[1]) / rows) });
            }
        }
        return { first, columns, rows };
    });
    const patchAt = (wallIndex: number, point: Vec3): number => {
        const wall = walls[wallIndex];
        const grid = grids[wallIndex];
        const [u, v] = otherAxes(wall.axis);
        const column = Math.min(grid.columns - 1, Math.max(0, Math.floor(((point[u] - wall.from[0]) / (wall.to[0] - wall.from[0])) * grid.columns)));
        const row = Math.min(grid.rows - 1, Math.max(0, Math.floor(((point[v] - wall.from[1]) / (wall.to[1] - wall.from[1])) * grid.rows)));
        return grid.first + column * grid.rows + row;
    };
    return { patches, patchAt };
}

/** The nearest wall a ray meets from its side, or null. */
function trace(walls: readonly Wall[], origin: Vec3, direction: Vec3, maxDistance = Infinity): { wall: number; distance: number } | null {
    let nearest: { wall: number; distance: number } | null = null;
    walls.forEach((wall, index) => {
        if (direction[wall.axis] * wall.facing >= 0) return;
        const distance = (wall.at - origin[wall.axis]) / direction[wall.axis];
        if (!(distance > 1e-5) || distance >= maxDistance || (nearest && distance >= nearest.distance)) return;
        const [u, v] = otherAxes(wall.axis);
        const pu = origin[u] + direction[u] * distance;
        const pv = origin[v] + direction[v] * distance;
        if (pu < wall.from[0] || pu > wall.to[0] || pv < wall.from[1] || pv > wall.to[1]) return;
        nearest = { wall: index, distance };
    });
    return nearest;
}

/** A small, repeatable random sequence (a linear congruential generator). */
function randomSequence(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 4294967296;
    };
}

/** The model: patches, their direct light, and every patch's rays with what they hit and their direction's bin both ways. */
function buildModel() {
    const walls = twoRoomWalls();
    const { patches, patchAt } = cutIntoPatches(walls);
    const direct = patches.map((patch) => {
        const towards: Vec3 = [LAMP.position[0] - patch.centre[0], LAMP.position[1] - patch.centre[1], LAMP.position[2] - patch.centre[2]];
        const distance = Math.hypot(towards[0], towards[1], towards[2]);
        const direction: Vec3 = [towards[0] / distance, towards[1] / distance, towards[2] / distance];
        const cosine = dot(direction, patch.normal);
        if (cosine <= 0) return 0;
        const lifted: Vec3 = [patch.centre[0] + patch.normal[0] * 1e-4, patch.centre[1] + patch.normal[1] * 1e-4, patch.centre[2] + patch.normal[2] * 1e-4];
        if (trace(walls, lifted, direction, distance - 1e-4)) return 0;
        const window = Math.max(0, Math.min(1, 1 - (distance / LAMP.range) ** 4)) ** 2;
        return (LAMP.intensity * cosine * window) / Math.max(distance * distance, 0.01);
    });
    const hit = new Int32Array(patches.length * RAYS).fill(-1);
    const cosine = new Float32Array(patches.length * RAYS);
    const binToday = new Uint8Array(patches.length * RAYS);
    const binTurned = new Uint8Array(patches.length * RAYS);
    const random = randomSequence(12345);
    patches.forEach((patch, index) => {
        const wall = walls[patch.wall];
        const [u, v] = otherAxes(wall.axis);
        // Two directions across the patch, in its plane.
        const across: Vec3 = [0, 0, 0].map((_, axis) => (axis === u ? 1 : 0)) as unknown as Vec3;
        const along: Vec3 = [0, 0, 0].map((_, axis) => (axis === v ? 1 : 0)) as unknown as Vec3;
        const side = Math.sqrt(patch.area);
        for (let ray = 0; ray < RAYS; ray++) {
            // Evenly over the half sphere: the cosine to the normal is uniform in [0, 1].
            const up = ((ray % RAYS_PER_SIDE) + random()) / RAYS_PER_SIDE;
            const turn = 2 * Math.PI * ((Math.floor(ray / RAYS_PER_SIDE) + random()) / RAYS_PER_SIDE);
            const out = Math.sqrt(Math.max(0, 1 - up * up));
            const direction = [0, 1, 2].map((axis) => patch.normal[axis] * up + out * (across[axis] * Math.cos(turn) + along[axis] * Math.sin(turn))) as unknown as Vec3;
            // From anywhere on the patch, lifted off it.
            const origin = [0, 1, 2].map(
                (axis) => patch.centre[axis] + (random() - 0.5) * side * across[axis] + (random() - 0.5) * side * along[axis] + patch.normal[axis] * 1e-4,
            ) as unknown as Vec3;
            const slot = index * RAYS + ray;
            cosine[slot] = up;
            binToday[slot] = binOf(direction, theta, 'world');
            binTurned[slot] = binOf(direction, theta, 'diagonal');
            const found = trace(walls, origin, direction);
            if (found) hit[slot] = patchAt(found.wall, [origin[0] + direction[0] * found.distance, origin[1] + direction[1] * found.distance, origin[2] + direction[2] * found.distance]);
        }
    });
    return { walls, patches, direct, hit, cosine, binToday, binTurned };
}

/**
 * How a patch reads its rays: the exact estimate, or the 32 directions laid
 * out in `frame` and weighted by `weighting` (`testing/lobe-weights.ts`; the
 * solver's is `'centre'`).
 */
type Gather = 'exact' | { frame: DirectionFrame; weighting: LobeWeighting };

const GATHERS: Record<string, Exclude<Gather, 'exact'>> = {
    'today (world, centre)': { frame: 'world', weighting: 'centre' },
    'diagonal, centre': { frame: 'diagonal', weighting: 'centre' },
    'world, integrated': { frame: 'world', weighting: 'integrated' },
    'diagonal, integrated': { frame: 'diagonal', weighting: 'integrated' },
    'world, patches at the normal': { frame: 'world', weighting: 'patches at the normal' },
    'diagonal, patches at the normal': { frame: 'diagonal', weighting: 'patches at the normal' },
};

/** Each patch's indirect irradiance after `bounces` gathers (the lamp's light at the patch itself left out). */
function solve(model: ReturnType<typeof buildModel>, gather: Gather, bounces: number): Float64Array {
    const { walls, patches, direct, hit, cosine } = model;
    // Patches share a handful of normals: each one's weights are worked out once.
    const weightsByNormal = new Map<string, number[]>();
    const directionWeights = patches.map((patch) => {
        if (gather === 'exact') return [];
        const key = patch.normal.join(',');
        if (!weightsByNormal.has(key)) weightsByNormal.set(key, lobeWeights(patch.normal, theta, gather.frame, gather.weighting));
        return weightsByNormal.get(key) as number[];
    });
    const binOfRay = gather !== 'exact' && gather.frame === 'diagonal' ? model.binTurned : model.binToday;
    let irradiance = new Float64Array(patches.length);
    for (let bounce = 0; bounce < bounces; bounce++) {
        // What each patch sends on: its albedo over π times all the light that falls on it.
        const radiance = patches.map((patch, index) => (walls[patch.wall].albedo / Math.PI) * (direct[index] + irradiance[index]));
        const next = new Float64Array(patches.length);
        patches.forEach((_, index) => {
            if (gather === 'exact') {
                let sum = 0;
                for (let ray = 0; ray < RAYS; ray++) {
                    const target = hit[index * RAYS + ray];
                    if (target >= 0) sum += radiance[target] * cosine[index * RAYS + ray];
                }
                next[index] = (2 * Math.PI * sum) / RAYS;
                return;
            }
            const sums = new Float64Array(bins);
            const counts = new Float64Array(bins);
            for (let ray = 0; ray < RAYS; ray++) {
                const bin = binOfRay[index * RAYS + ray];
                const target = hit[index * RAYS + ray];
                counts[bin] += 1;
                if (target >= 0) sums[bin] += radiance[target];
            }
            let light = 0;
            let weight = 0;
            for (let bin = 0; bin < bins; bin++) {
                if (counts[bin] === 0) continue;
                light += (sums[bin] / counts[bin]) * directionWeights[index][bin];
                weight += directionWeights[index][bin];
            }
            next[index] = weight > 0 ? (Math.PI * light) / weight : 0;
        });
        irradiance = next;
    }
    return irradiance;
}

describe('the 32 directions in a model of two-room (dark views study)', () => {
    it('reads the dark room about 9% low over every bounce with today’s layout, and within 2% with the layout turned off the axes', () => {
        const model = buildModel();
        const areaMean = (values: Float64Array, room: 'A' | 'B') => {
            let sum = 0;
            let area = 0;
            model.patches.forEach((patch, index) => {
                if (model.walls[patch.wall].room !== room) return;
                sum += values[index] * patch.area;
                area += patch.area;
            });
            return sum / area;
        };
        const exactOne = solve(model, 'exact', 1);
        const exactAll = solve(model, 'exact', BOUNCES);
        const rows: string[] = [];
        const ratios: Record<string, number> = {};
        for (const [name, gather] of Object.entries(GATHERS)) {
            const one = solve(model, gather, 1);
            const all = solve(model, gather, BOUNCES);
            for (const room of ['A', 'B'] as const) {
                ratios[`${name} ${room}`] = areaMean(all, room) / areaMean(exactAll, room);
                rows.push(
                    `${name}, room ${room}: one bounce ${(areaMean(one, room) / areaMean(exactOne, room)).toFixed(3)}, every bounce ${ratios[`${name} ${room}`].toFixed(3)} ` +
                        `(bounced share of the exact light ${(1 - areaMean(exactOne, room) / areaMean(exactAll, room)).toFixed(2)})`,
                );
            }
        }
        console.log(`two-room without furniture, ${model.patches.length} patches, 32 directions over exact:\n  ${rows.join('\n  ')}`);
        // The lamp-lit room loses little, the room lit only by bounces through the doorway several times more.
        expect(ratios['today (world, centre) B']).toBeLessThan(0.95);
        expect(ratios['today (world, centre) B']).toBeLessThan(ratios['today (world, centre) A']);
        for (const room of ['A', 'B']) expect(Math.abs(ratios[`diagonal, centre ${room}`] - 1)).toBeLessThan(0.02);
        // Integrated weights (testing/lobe-weights.ts) read both rooms low in either frame, even worked out at the
        // normal itself: light inside a patch is brighter where its cosine is higher, and they count it at the mean.
        for (const name of ['world, integrated', 'diagonal, integrated', 'world, patches at the normal', 'diagonal, patches at the normal']) {
            expect(ratios[`${name} B`]).toBeLessThan(0.96);
        }
    });
});
