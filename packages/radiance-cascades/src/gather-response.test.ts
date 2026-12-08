/**
 * How the first cascade's 32 directions read light by the angle it arrives
 * at, on the CPU, for surfaces that face a world axis (the walls, floors and
 * ceilings of box rooms). A study for the dark views of the accuracy page
 * (`viewer-split-rc-accuracy`: the Cornell box under its glowing panel reads
 * 19% low against the path tracer, PROGRESS 2026-12-02).
 *
 * A probe's irradiance is π times the cosine-weighted average of its
 * directions' light, each direction weighted by the cosine at its centre
 * (`irradianceMap()` and `shade()` in `shading-rule.ts`; the second bounce's
 * `secondaryLight()` does the same at a hit). A direction holds the average
 * light over its patch of the sphere. So light from a small part of the sky
 * is spread over its whole patch and counted at the patch centre's cosine.
 *
 * The directions are laid out around world z (Algorithm 2), with patch
 * edges at every 45 degrees of azimuth. A surface facing ±x or ±y therefore
 * has its normal on a corner of four patches, whose centres are 26.6 degrees
 * away; one facing ±z has its normal at a pole, with the nearest centres 41
 * degrees away. Light near such a normal is counted for less than it is
 * worth, and light near the horizon for more. Uniform light comes out exact,
 * because the weights are divided by their sum.
 *
 * The tests also read with the layout turned so that no world axis lies on
 * a patch corner or a pole: the solver's `'diagonal'` direction frame
 * (`directions.ts`; the irradiance map stays in world axes, as on the GPU). Read
 * from the 32 directions at the normal, as the second bounce reads at a
 * hit, that is then within a few percent; through the 6 × 6 map, whose
 * texels are then off the directions' centres, a little less close.
 *
 * The tests print their numbers and assert what holds by construction, plus
 * the direction of the effect (which is the finding).
 */

import { describe, expect, it } from 'vitest';
import { binDirection, decodeDirection, type DirectionFrame, type Vec3 } from './directions.ts';
import { texelDirection, texelsAround } from './shading-rule.ts';
import { directionCount, polarResolution, resolveSplitRcSettings } from './settings.ts';

const settings = resolveSplitRcSettings();
const theta = polarResolution(settings, 0);
const bins = directionCount(settings, 0);

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Points per side of a patch when light is averaged over it. */
const PATCH_SAMPLES = 48;

/** How a reading is made: through the irradiance map (the screen's shading) or from the 32 directions at the normal (the second bounce at a hit). */
type Reading = 'map' | 'directions';

/**
 * A surface's irradiance from light `radiance` (a function of world
 * direction): the exact integral, and the solver's reading of it through one
 * probe's 32 directions, laid out in `frame`; the irradiance map stays in
 * world axes, as it does on the GPU. Rays reach only
 * the surface's side, so a direction's light is the average over the part of
 * its patch on that side.
 */
function readIrradiance(normal: Vec3, radiance: (direction: Vec3) => number, reading: Reading = 'map', frame: DirectionFrame = 'world'): { exact: number; solver: number } {
    const merged: (number | null)[] = [];
    let exact = 0;
    const patchSolidAngle = (4 * Math.PI) / bins / (PATCH_SAMPLES * PATCH_SAMPLES);
    for (let bin = 0; bin < bins; bin++) {
        const column = bin % (2 * theta);
        const row = Math.floor(bin / (2 * theta));
        let sum = 0;
        let count = 0;
        for (let i = 0; i < PATCH_SAMPLES; i++) {
            for (let j = 0; j < PATCH_SAMPLES; j++) {
                const direction = decodeDirection([(column + (i + 0.5) / PATCH_SAMPLES) / (2 * theta), (row + (j + 0.5) / PATCH_SAMPLES) / theta], frame);
                const cosine = dot(direction, normal);
                if (cosine <= 0) continue;
                const light = radiance(direction);
                sum += light;
                count++;
                exact += light * cosine * patchSolidAngle;
            }
        }
        merged.push(count > 0 ? sum / count : null);
    }
    const centres = merged.map((_, bin) => binDirection(bin, theta, frame));
    /** The cosine-weighted average of the directions with light about `towards` (a texel's direction, or the normal). */
    const average = (towards: Vec3): { light: number; weight: number } => {
        let light = 0;
        let weight = 0;
        merged.forEach((value, bin) => {
            if (value === null) return;
            const cosine = Math.max(dot(towards, centres[bin]), 0);
            light += value * cosine;
            weight += cosine;
        });
        return { light, weight };
    };
    if (reading === 'directions') {
        const { light, weight } = average(normal);
        return { exact, solver: (Math.PI * light) / weight };
    }
    // irradianceMap() and shade() in shading-rule.ts.
    let light = 0;
    let weight = 0;
    for (const { texel, weight: share } of texelsAround(normal)) {
        const sums = average(texelDirection(texel));
        light += sums.light * share;
        weight += sums.weight * share;
    }
    return { exact, solver: (Math.PI * light) / weight };
}

/** Light from a cone of half-angle `halfAngle` around `centre`, 1 inside and 0 outside. */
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

const AXIS_NORMALS: Record<string, Vec3> = { '+x': [1, 0, 0], '-x': [-1, 0, 0], '+y': [0, 1, 0], '-y': [0, -1, 0], '+z': [0, 0, 1], '-z': [0, 0, -1] };
const degrees = (value: number) => (value * Math.PI) / 180;

/** The solver's reading over the exact, for a 12-degree cone light `angle` from the normal, averaged over 8 turns about it. */
function coneResponse(normal: Vec3, angle: number, reading: Reading, frame: DirectionFrame): number {
    let ratio = 0;
    for (let step = 0; step < 8; step++) {
        const read = readIrradiance(normal, coneLight(tilted(normal, degrees(angle), (step * Math.PI) / 4), degrees(12)), reading, frame);
        ratio += read.solver / read.exact;
    }
    return ratio / 8;
}

// The Cornell box (scenes/src/procedural/cornell-box.ts): 5.55 × 5.488 × 5.592 m, a 1.3 × 1.05 m panel 2 mm
// under the middle of the ceiling, facing down. Its direct light only, nothing in the way.
const CORNELL = { width: 5.55, height: 5.488, depth: 5.592, panelX: 0.65, panelZ: 0.525 };
const panelLight =
    (point: Vec3) =>
    (direction: Vec3): number => {
        if (direction[1] <= 0) return 0;
        const distance = (CORNELL.height - 0.002 - point[1]) / direction[1];
        const x = point[0] + direction[0] * distance - CORNELL.width / 2;
        const z = point[2] + direction[2] * distance - CORNELL.depth / 2;
        return Math.abs(x) <= CORNELL.panelX && Math.abs(z) <= CORNELL.panelZ ? 1 : 0;
    };

/** The solver's reading over the exact for the panel's light, summed over a 5 × 5 grid of points on one wall. */
function panelOnWall(wall: 'floor' | 'red' | 'back', reading: Reading, frame: DirectionFrame): number {
    const { width, height, depth } = CORNELL;
    const walls = {
        floor: { normal: [0, 1, 0] as Vec3, at: (a: number, b: number): Vec3 => [a * width, 0, b * depth] },
        red: { normal: [1, 0, 0] as Vec3, at: (a: number, b: number): Vec3 => [0, a * height, b * depth] },
        back: { normal: [0, 0, 1] as Vec3, at: (a: number, b: number): Vec3 => [a * width, b * height, 0] },
    };
    let solver = 0;
    let exact = 0;
    for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 5; j++) {
            const point = walls[wall].at((i + 0.5) / 5, (j + 0.5) / 5);
            const read = readIrradiance(walls[wall].normal, panelLight(point), reading, frame);
            solver += read.solver;
            exact += read.exact;
        }
    }
    return solver / exact;
}

const LAYOUTS: Record<string, DirectionFrame> = { today: 'world', 'pole on (1, 1, 1)': 'diagonal' };
const READINGS: Reading[] = ['map', 'directions'];

describe('the first cascade’s reading of light by angle (dark views study)', () => {
    it('reads light that is the same from every direction exactly, at any normal, either way', () => {
        for (const reading of READINGS) {
            for (const frame of Object.values(LAYOUTS)) {
                for (const normal of [...Object.values(AXIS_NORMALS), [0.48, 0.6, 0.64] as Vec3]) {
                    const read = readIrradiance(normal, () => 1, reading, frame);
                    expect(read.solver / read.exact).toBeCloseTo(1, 3);
                }
            }
        }
    });

    it('reads narrow light near an axis normal low with today’s layout, and close with the layout turned off the axes', () => {
        const rows: string[] = [];
        const headOn: Record<string, number> = {};
        for (const reading of READINGS) {
            for (const [layout, frame] of Object.entries(LAYOUTS)) {
                // Averaged over the six axis normals.
                const responses = [0, 30, 60].map((angle) => Object.values(AXIS_NORMALS).reduce((sum, normal) => sum + coneResponse(normal, angle, reading, frame), 0) / 6);
                headOn[`${reading} ${layout}`] = responses[0];
                rows.push(`${reading}, ${layout}: ${responses.map((value) => value.toFixed(3)).join(' / ')}`);
            }
        }
        console.log(`A 12-degree cone light at 0 / 30 / 60 degrees from an axis normal, solver over exact, mean of the six axes:\n  ${rows.join('\n  ')}`);
        // Head-on light is counted for less than it is worth at today's axis normals, through the map and at a hit alike.
        expect(headOn['map today']).toBeLessThan(0.9);
        expect(headOn['directions today']).toBeLessThan(0.9);
        // Turned, the second bounce's reading (the 32 directions at the normal) is within a few percent.
        expect(Math.abs(headOn['directions pole on (1, 1, 1)'] - 1)).toBeLessThan(0.05);
    });

    it('reads narrow light near a 45-degree wall’s normal a little lower with the layout turned: the turn’s price', () => {
        // Walls at 45 degrees in plan for a y-up scene. With the pole on (1, 1, 1) two of the four face it at
        // right angles, so their normals lie on the layout's equator, a row edge (DIAGONAL_FRAME_AXES).
        const normals: Vec3[] = [[Math.SQRT1_2, 0, Math.SQRT1_2], [Math.SQRT1_2, 0, -Math.SQRT1_2], [-Math.SQRT1_2, 0, Math.SQRT1_2], [-Math.SQRT1_2, 0, -Math.SQRT1_2]];
        const rows: string[] = [];
        const headOn: Record<string, number> = {};
        for (const reading of READINGS) {
            for (const [layout, frame] of Object.entries(LAYOUTS)) {
                const responses = [0, 30, 60].map((angle) => normals.reduce((sum, normal) => sum + coneResponse(normal, angle, reading, frame), 0) / normals.length);
                headOn[`${reading} ${layout}`] = responses[0];
                rows.push(`${reading}, ${layout}: ${responses.map((value) => value.toFixed(3)).join(' / ')}`);
            }
        }
        console.log(`A 12-degree cone light at 0 / 30 / 60 degrees from a 45-degree wall's normal, solver over exact, mean of four walls:\n  ${rows.join('\n  ')}`);
        for (const reading of READINGS) expect(headOn[`${reading} pole on (1, 1, 1)`]).toBeLessThan(headOn[`${reading} today`]);
    });

    it('reads the Cornell panel’s direct light low on the floor and the side walls with today’s layout', () => {
        const rows: string[] = [];
        const ratios: Record<string, Record<'floor' | 'red' | 'back', number>> = {};
        for (const reading of READINGS) {
            for (const [layout, frame] of Object.entries(LAYOUTS)) {
                const walls = { floor: panelOnWall('floor', reading, frame), red: panelOnWall('red', reading, frame), back: panelOnWall('back', reading, frame) };
                ratios[`${reading} ${layout}`] = walls;
                rows.push(`${reading}, ${layout}: ${walls.floor.toFixed(3)} / ${walls.red.toFixed(3)} / ${walls.back.toFixed(3)}`);
            }
        }
        console.log(`The Cornell panel's direct light, solver over exact (floor / red wall / back wall):\n  ${rows.join('\n  ')}`);
        expect(ratios['map today'].floor).toBeLessThan(0.93);
        expect(ratios['map today'].red).toBeLessThan(0.88);
        for (const ratio of Object.values(ratios['directions pole on (1, 1, 1)'])) expect(Math.abs(ratio - 1)).toBeLessThan(0.03);
    });
});
