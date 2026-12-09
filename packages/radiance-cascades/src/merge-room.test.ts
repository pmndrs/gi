/**
 * A study, on the CPU, of what the merge between cascades does to the light
 * in a room, and why the length of the cascades' intervals moves the picture
 * (pmndrs/gi#158; `docs/notes/2026-12-09-split-rc-finer-directions-and-interval-length.md`:
 * on the GPU each interval end pushed outwards makes closed rooms read
 * brighter).
 *
 * The model is the solver's own rules run on an empty Cornell box lit by its
 * panel, direct light only: surface points on the walls stand in for
 * pixels, each traces rays over its side of the sphere, every ray is split
 * over the cascades by its hit distance (`depositFor()`), the cascades are
 * merged (`mergeCascades()`), the first cascade's probes get their
 * irradiance maps (`irradianceMap()`) and the points are shaded
 * (`shade()`). The exact irradiance at each point is the cosine sum of the
 * same rays, so the rays' own noise is in both and cancels in the totals.
 *
 * Found (2026-12-09): the panel's light reads 0.88 of the exact with the
 * solver's intervals and 0.92 with everything in the first cascade; light
 * that depends on direction alone reads the same either way. So the loss is
 * of nearby light on its way through the coarser cascades: their rays-seen
 * weights, their blend between probes and their larger cells each cost 1 to
 * 2 points. On the GPU the rays-seen weights cannot simply go: without them
 * two-room's dark room gains 16 points and its lit room loses 2, a leak
 * through the wall between them.
 *
 * One level of detail holds the whole room, with 25 cm probes: the spacing
 * the accuracy page's Cornell views have at their distance.
 */

import { describe, expect, it } from 'vitest';
import { depositFor, keyOf, surfaceCell } from './cells.ts';
import { binOf, childBins, type Vec3 } from './directions.ts';
import type { BinSums } from './history.ts';
import { averageMerged, binInterval, mergeDirection, surroundingCells, type Merged, type MergeProbe } from './merge-rule.ts';
import { intervalScale, polarResolution, resolveSplitRcSettings } from './settings.ts';
import { irradianceMap, shade, type ShadingProbe } from './shading-rule.ts';

const settings = resolveSplitRcSettings({ spacing: 0.25, levelDistance: 8 });
const ROOM = { width: 5.55, height: 5.488, depth: 5.592, panelX: 0.65, panelZ: 0.525 };
const CAMERA: Vec3 = [ROOM.width / 2, ROOM.height / 2, ROOM.depth / 2];
/** Surface points along a probe spacing, and rays from each. */
const POINTS_PER_SPACING = 3;
const RAYS_PER_POINT = 96;

type WallName = 'floor' | 'ceiling' | 'left' | 'right' | 'back' | 'front';
interface Wall {
    name: WallName;
    normal: Vec3;
    /** The point at (a, b) of the wall, each from 0 to 1. */
    at: (a: number, b: number) => Vec3;
    /** The wall's sides, in metres. */
    size: [number, number];
}

const WALLS: Wall[] = [
    { name: 'floor', normal: [0, 1, 0], at: (a, b) => [a * ROOM.width, 0, b * ROOM.depth], size: [ROOM.width, ROOM.depth] },
    { name: 'ceiling', normal: [0, -1, 0], at: (a, b) => [a * ROOM.width, ROOM.height, b * ROOM.depth], size: [ROOM.width, ROOM.depth] },
    { name: 'left', normal: [1, 0, 0], at: (a, b) => [0, a * ROOM.height, b * ROOM.depth], size: [ROOM.height, ROOM.depth] },
    { name: 'right', normal: [-1, 0, 0], at: (a, b) => [ROOM.width, a * ROOM.height, b * ROOM.depth], size: [ROOM.height, ROOM.depth] },
    { name: 'back', normal: [0, 0, 1], at: (a, b) => [a * ROOM.width, b * ROOM.height, 0], size: [ROOM.width, ROOM.height] },
    { name: 'front', normal: [0, 0, -1], at: (a, b) => [a * ROOM.width, b * ROOM.height, ROOM.depth], size: [ROOM.width, ROOM.height] },
];

/** A small repeatable random generator (mulberry32). */
function seededRandom(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** Where a ray from inside the room meets its walls, and the panel's light there (1 on the panel, 0 elsewhere). */
function trace(origin: Vec3, direction: Vec3): { distance: number; light: number } {
    const extent = [ROOM.width, ROOM.height, ROOM.depth];
    let distance = Infinity;
    let axisHit = 0;
    for (let axis = 0; axis < 3; axis++) {
        if (direction[axis] === 0) continue;
        const wallAt = direction[axis] > 0 ? extent[axis] : 0;
        const along = (wallAt - origin[axis]) / direction[axis];
        if (along > 1e-9 && along < distance) {
            distance = along;
            axisHit = axis;
        }
    }
    let light = 0;
    if (axisHit === 1 && direction[1] > 0) {
        const x = origin[0] + direction[0] * distance - ROOM.width / 2;
        const z = origin[2] + direction[2] * distance - ROOM.depth / 2;
        if (Math.abs(x) <= ROOM.panelX && Math.abs(z) <= ROOM.panelZ) light = 1;
    }
    return { distance, light };
}

interface Point {
    wall: WallName;
    position: Vec3;
    normal: Vec3;
    /** The cosine sum of the point's own rays: its exact irradiance, with the rays' noise. */
    exact: number;
}

interface Solved {
    points: Point[];
    /** First-cascade probes as the shading reads them, by key. */
    probes: Map<number, ShadingProbe>;
}

/**
 * Runs the solver's rules on the room.
 *
 * @param ends The far ends of the first three cascades' intervals, in units
 * of the first cascade's own end at the settings (`intervalScale()` spacings):
 * [1, 4, 16] is the solver's.
 */
type Far = 'solver' | 'solver, rays seen not weighed' | 'own cell, coarse' | 'same size cells';

/**
 * `mergeCascades()` with the choice of which probes of the next cascade a probe reads its far light from:
 * the solver's eight around it, the one whose cell holds it, or (with every cascade's cells the first's size) its own.
 */
function merge(cascades: readonly ReadonlyMap<number, MergeProbe>[], far: Far): Map<number, Merged[]> {
    const stored: Map<number, Merged[]>[] = cascades.map(() => new Map());
    for (let cascade = cascades.length - 1; cascade >= 0; cascade--) {
        const coarser = cascades[cascade + 1];
        for (const [key, probe] of cascades[cascade]) {
            let around: { weight: number; stored: Merged[] }[] | null = null;
            if (coarser) {
                const cells =
                    far === 'solver' || far === 'solver, rays seen not weighed'
                        ? surroundingCells(probe.cell)
                        : [{ cell: far === 'same size cells' ? probe.cell : (probe.cell.map((c) => Math.floor(c / 2)) as unknown as [number, number, number]), weight: 1 }];
                around = cells.flatMap(({ cell, weight }) => {
                    const coarserKey = keyOf(cell, probe.level);
                    const neighbour = coarser.get(coarserKey);
                    return neighbour ? [{ weight: far === 'solver, rays seen not weighed' ? weight : weight * neighbour.raysSeen, stored: stored[cascade + 1].get(coarserKey)! }] : [];
                });
            }
            const merged = probe.bins.map((sums, bin) => mergeDirection(binInterval(sums), around ? around.map(({ weight, stored: values }) => ({ weight, merged: values[bin] })) : null));
            if (cascade === 0) {
                stored[cascade].set(key, merged);
                continue;
            }
            const finerTheta = polarResolution(settings, cascade - 1);
            const averages: Merged[] = [];
            for (let output = 0; output < merged.length / 4; output++) averages.push(averageMerged(childBins(output, finerTheta).map((bin) => merged[bin])));
            stored[cascade].set(key, averages);
        }
    }
    return stored[0];
}

function solve(ends: readonly number[], lightFrom: 'panel' | 'sky' = 'panel', far: Far = 'solver', raysPerPoint = RAYS_PER_POINT): Solved {
    const random = seededRandom(7);
    const firstEnd = settings.spacing * intervalScale(settings);
    const cascades: Map<number, MergeProbe & { bins: BinSums[] }>[] = Array.from({ length: settings.cascades }, () => new Map());
    const points: Point[] = [];
    for (const wall of WALLS) {
        const across = Math.round((wall.size[0] / settings.spacing) * POINTS_PER_SPACING);
        const up = Math.round((wall.size[1] / settings.spacing) * POINTS_PER_SPACING);
        for (let i = 0; i < across; i++) {
            for (let j = 0; j < up; j++) {
                const position = wall.at((i + 0.5) / across, (j + 0.5) / up);
                const cells = cascades.map((_, cascade) => surfaceCell(settings, position, wall.normal, 0, far === 'same size cells' ? 0 : cascade));
                const probes = cells.map((cell, cascade) => {
                    const key = keyOf(cell, 0);
                    let probe = cascades[cascade].get(key);
                    if (!probe) {
                        const bins = 2 * polarResolution(settings, cascade) ** 2;
                        probe = { cell, level: 0, raysSeen: 0, bins: Array.from({ length: bins }, () => ({ radiance: [0, 0, 0], passed: 0, rays: 0 })) };
                        cascades[cascade].set(key, probe);
                    }
                    return probe;
                });
                let exact = 0;
                for (let ray = 0; ray < raysPerPoint; ray++) {
                    // Even over the sphere, flipped to the wall's side.
                    const z = 2 * random() - 1;
                    const around = 2 * Math.PI * random();
                    const r = Math.sqrt(1 - z * z);
                    let direction: Vec3 = [r * Math.cos(around), r * Math.sin(around), z];
                    let cosine = direction[0] * wall.normal[0] + direction[1] * wall.normal[1] + direction[2] * wall.normal[2];
                    if (cosine < 0) {
                        direction = [-direction[0], -direction[1], -direction[2]];
                        cosine = -cosine;
                    }
                    const traced = trace(position, direction);
                    const distance = traced.distance;
                    // 'sky': light by direction alone (a 12-degree cone about straight up), so every point sees the same light.
                    const light = lightFrom === 'panel' ? traced.light : 0.42 * direction[0] + 0.8 * direction[1] + 0.428 * direction[2] > Math.cos((12 * Math.PI) / 180) ? 1 : 0;
                    exact += (light * cosine * 2 * Math.PI) / raysPerPoint;
                    let hitCascade = 0;
                    while (hitCascade < settings.cascades - 1 && distance > firstEnd * ends[hitCascade]) hitCascade++;
                    probes.forEach((probe, cascade) => {
                        const deposit = depositFor(cascade, hitCascade);
                        probe.raysSeen += 1;
                        if (deposit === 'nothing') return;
                        const sums = probe.bins[binOf(direction, polarResolution(settings, cascade), 'world')];
                        sums.rays += 1;
                        if (deposit === 'passed') sums.passed += 1;
                        else sums.radiance = [sums.radiance[0] + light, sums.radiance[1] + light, sums.radiance[2] + light];
                    });
                }
                points.push({ wall: wall.name, position, normal: wall.normal, exact });
            }
        }
    }
    const merged = merge(cascades, far);
    const theta = polarResolution(settings, 0);
    const probes = new Map<number, ShadingProbe>();
    for (const [key, probe] of cascades[0]) probes.set(key, { raysSeen: probe.raysSeen, irradiance: irradianceMap(merged.get(key)!, theta, 'world') });
    return { points, probes };
}

/** The solver's light over the exact, summed over each wall's points and over all of them. */
function ratios({ points, probes }: Solved, shadingWeighsRaysSeen = true): Record<WallName | 'all', number> {
    const probeAt = (cell: Vec3, level: number): ShadingProbe | undefined => {
        const probe = probes.get(keyOf(cell, level));
        return probe && !shadingWeighsRaysSeen ? { ...probe, raysSeen: 1 } : probe;
    };
    const solver: Record<string, number> = { all: 0 };
    const exact: Record<string, number> = { all: 0 };
    for (const point of points) {
        const shaded = shade(settings, point.position, point.normal, CAMERA, probeAt);
        for (const name of [point.wall, 'all']) {
            solver[name] = (solver[name] ?? 0) + shaded.irradiance[0];
            exact[name] = (exact[name] ?? 0) + point.exact;
        }
    }
    const result = {} as Record<WallName | 'all', number>;
    for (const name of Object.keys(solver) as (WallName | 'all')[]) result[name] = exact[name] > 0 ? solver[name] / exact[name] : NaN;
    return result;
}

describe('the merge between cascades in a room lit by a panel (study)', () => {
    it('loses nearby light that goes through the coarser cascades, and loses none of light that depends on direction alone', () => {
        const rows: string[] = [];
        const walls = ['floor', 'left', 'right', 'back', 'front'] as const;
        const row = (name: string, solved: Solved, shadingWeighsRaysSeen = true) => {
            const ratio = ratios(solved, shadingWeighsRaysSeen);
            rows.push(`${name}: all ${ratio.all.toFixed(3)}; ${walls.map((wall) => `${wall} ${ratio[wall].toFixed(3)}`).join(', ')}`);
            return ratio.all;
        };
        const NO_MERGE = [1e9, 1e9, 1e9];
        const panel: Record<string, number> = {};
        for (const ends of [[1, 4, 16], [2, 4, 16], [1, 8, 32], [2, 8, 32]]) panel[ends.join(',')] = row(`panel, ends ${ends.join(', ')}`, solve(ends));
        panel.none = row('panel, everything in the first cascade (no merge)', solve(NO_MERGE));
        const sky: Record<string, number> = {};
        for (const ends of [[1, 4, 16], [1, 8, 32]]) sky[ends.join(',')] = row(`light by direction alone, ends ${ends.join(', ')}`, solve(ends, 'sky'));
        sky.none = row('light by direction alone, no merge', solve(NO_MERGE, 'sky'));
        const unweighed = row('panel, ends 1, 4, 16, the merge without its rays-seen weights', solve([1, 4, 16], 'panel', 'solver, rays seen not weighed'));
        const unweighedShading = row('panel, ends 1, 4, 16, the shading without its rays-seen weights', solve([1, 4, 16]), false);
        const ownCell = row('panel, ends 1, 4, 16, far light from the one cell that holds the probe', solve([1, 4, 16], 'panel', 'own cell, coarse'));
        // 768 rays a point: with 96, most directions of the higher cascades in a first-cascade cell hold no ray.
        const sameSize = row('panel, ends 1, 4, 16, every cascade in first-cascade cells, 768 rays', solve([1, 4, 16], 'panel', 'same size cells', 768));
        console.log(`An empty Cornell box, direct light, solver over exact:\n  ${rows.join('\n  ')}`);

        // With no merge the 32 directions read the panel's light about 8% low. The solver's intervals lose 4 more points.
        expect(panel.none).toBeGreaterThan(0.9);
        expect(panel.none - panel['1,4,16']).toBeGreaterThan(0.03);
        // Here the panel is 2 to 6 m away. Moving the second end from 1.6 to 3.2 m takes much of its light out of
        // the third cascade and gets the loss back; moving the first end (0.4 to 0.8 m) does nothing.
        expect(panel['1,8,32'] - panel['1,4,16']).toBeGreaterThan(0.03);
        expect(Math.abs(panel['2,4,16'] - panel['1,4,16'])).toBeLessThan(0.01);
        // Light that every point sees alike reads the same wherever the ends are, and as with no merge.
        expect(Math.abs(sky['1,8,32'] - sky['1,4,16'])).toBeLessThan(0.015);
        expect(Math.abs(sky.none - sky['1,4,16'])).toBeLessThan(0.015);
        // Parts of the loss: the merge's rays-seen weights, its blend between probes, and the larger cells.
        expect(unweighed - panel['1,4,16']).toBeGreaterThan(0.01);
        expect(ownCell - panel['1,4,16']).toBeGreaterThan(0.015);
        expect(sameSize - panel['1,4,16']).toBeGreaterThan(0.02);
        // The shading's own rays-seen weights do not matter here.
        expect(Math.abs(unweighedShading - panel['1,4,16'])).toBeLessThan(0.01);
    }, 120_000);
});
