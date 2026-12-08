/**
 * How the first cascade's 32 directions read light by the angle it arrives
 * at, on the CPU, for surfaces that face a world axis (the walls, floors and
 * ceilings of box rooms). A study for the dark views of the accuracy page
 * (`viewer-split-rc-accuracy`: the Cornell box under its glowing panel reads
 * 19% low against the path tracer, PROGRESS 2026-12-02).
 *
 * A probe's irradiance is π times the weighted average of its directions'
 * light (`irradianceMap()` and `shade()` in `shading-rule.ts`; the second
 * bounce's `secondaryLight()` does the same at a hit). A direction holds the
 * average light over its patch of the sphere. Two ways of weighting it
 * (`testing/lobe-weights.ts`):
 *
 * - `'centre'`, the solver's, as the paper's Eq. 2 and Chandra's irradiance
 *   maps: by the cosine at the patch's centre. Light from
 *   a small part of the sky is spread over its whole patch and counted at
 *   the patch centre's cosine. The directions are laid out around world z
 *   (Algorithm 2), with patch edges at every 45 degrees of azimuth. A surface
 *   facing ±x or ±y therefore has its normal on a corner of four patches,
 *   whose centres are 26.6 degrees away; one facing ±z has its normal at a
 *   pole, with the nearest centres 41 degrees away. Light near such a normal
 *   is counted for less than it is worth, and light near the horizon for
 *   more. The weights over the sphere add up to 1.065 of the cosine lobe at
 *   ±x and ±y, 1.000 at ±z, and 0.968 to 0.981 at the six axes with the
 *   layout turned (the solver's `'diagonal'` direction frame).
 * - `'integrated'`, studied and not taken up: by the cosine averaged over the
 *   patch, which adds up to the lobe exactly at every normal. It reads
 *   narrow light no closer: light within a patch is still counted at the
 *   patch's mean cosine, not its own.
 *
 * Light that is the same from every direction comes out exact either way,
 * because the weights are divided by their sum.
 *
 * Three readings: through the 6 × 6 irradiance map (the screen's shading;
 * the map stays in world axes, as on the GPU), from the 32 directions at the
 * normal (the second bounce at a hit: for `'integrated'` that blends the
 * map's texel weights, `lobeWeights()`, and so reads as the map does), and,
 * for comparison only, from the patches' mean cosine worked out at the
 * normal itself.
 *
 * The tests print their numbers and assert what holds by construction, plus
 * the direction of the effect (which is the finding).
 */

import { describe, expect, it } from 'vitest';
import { decodeDirection, type DirectionFrame, type Vec3 } from './directions.ts';
import { directionCount, polarResolution, resolveSplitRcSettings } from './settings.ts';
import { texelsAround } from './shading-rule.ts';
import { binCosine, lobeWeights, texelWeight } from './testing/lobe-weights.ts';

const settings = resolveSplitRcSettings();
const theta = polarResolution(settings, 0);
const bins = directionCount(settings, 0);

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Points per side of a patch when light is averaged over it. */
const PATCH_SAMPLES = 48;

/**
 * How a reading is made: through the irradiance map (the screen's shading),
 * from the 32 directions at the normal (the second bounce at a hit), or, as
 * a yardstick only, with each patch's mean cosine worked out at the normal.
 */
type Reading = 'map' | 'directions' | 'patches at the normal';

/** How the directions sit (the solver's `directionFrame`) and are weighted. */
interface Arm {
    frame: DirectionFrame;
    weighting: 'centre' | 'integrated';
}

const ARMS: Record<string, Arm> = {
    'today (world, centre)': { frame: 'world', weighting: 'centre' },
    'diagonal, centre': { frame: 'diagonal', weighting: 'centre' },
    'world, integrated': { frame: 'world', weighting: 'integrated' },
    'diagonal, integrated': { frame: 'diagonal', weighting: 'integrated' },
};

/**
 * A surface's irradiance from light `radiance` (a function of world
 * direction): the exact integral, and the solver's reading of it through one
 * probe's 32 directions, laid out in `arm.frame`. Rays reach only the
 * surface's side, so a direction's light is the average over the part of its
 * patch on that side.
 */
function readIrradiance(normal: Vec3, radiance: (direction: Vec3) => number, arm: Arm): { exact: number; solver: Record<Reading, number> } {
    const { frame, weighting } = arm;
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
    /** The weighted average of the directions with light, as light and weight summed. */
    const average = (weights: readonly number[]): { light: number; weight: number } => {
        let light = 0;
        let weight = 0;
        merged.forEach((value, bin) => {
            if (value === null) return;
            light += value * weights[bin];
            weight += weights[bin];
        });
        return { light, weight };
    };
    const atNormal = (weights: readonly number[]) => {
        const { light, weight } = average(weights);
        return (Math.PI * light) / weight;
    };
    // irradianceMap() and shade() in shading-rule.ts: each texel's sums, blended, then divided.
    let mapLight = 0;
    let mapWeight = 0;
    for (const { texel, weight: share } of texelsAround(normal)) {
        const sums = average(Array.from({ length: bins }, (_, bin) => texelWeight(texel, bin, theta, frame, weighting)));
        mapLight += sums.light * share;
        mapWeight += sums.weight * share;
    }
    return {
        exact,
        solver: {
            map: (Math.PI * mapLight) / mapWeight,
            directions: atNormal(lobeWeights(normal, theta, frame, weighting)),
            'patches at the normal': atNormal(lobeWeights(normal, theta, frame, 'patches at the normal')),
        },
    };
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
const READINGS: Reading[] = ['map', 'directions', 'patches at the normal'];

/** The solver's reading over the exact, for a 12-degree cone light `angle` from the normal, averaged over 8 turns about it, per reading. */
function coneResponse(normal: Vec3, angle: number, arm: Arm): Record<Reading, number> {
    const ratios: Record<Reading, number> = { map: 0, directions: 0, 'patches at the normal': 0 };
    for (let step = 0; step < 8; step++) {
        const read = readIrradiance(normal, coneLight(tilted(normal, degrees(angle), (step * Math.PI) / 4), degrees(12)), arm);
        for (const reading of READINGS) ratios[reading] += read.solver[reading] / read.exact / 8;
    }
    return ratios;
}

/** Cone responses at 0 / 30 / 60 degrees averaged over `normals`, per arm and reading, with printed rows. */
function coneTable(normals: readonly Vec3[]): { headOn: Record<string, Record<Reading, number>>; rows: string[] } {
    const headOn: Record<string, Record<Reading, number>> = {};
    const rows: string[] = [];
    for (const [name, arm] of Object.entries(ARMS)) {
        const byAngle = [0, 30, 60].map((angle) => {
            const sums: Record<Reading, number> = { map: 0, directions: 0, 'patches at the normal': 0 };
            for (const normal of normals) {
                const response = coneResponse(normal, angle, arm);
                for (const reading of READINGS) sums[reading] += response[reading] / normals.length;
            }
            return sums;
        });
        headOn[name] = byAngle[0];
        for (const reading of READINGS) rows.push(`${name}, ${reading}: ${byAngle.map((sums) => sums[reading].toFixed(3)).join(' / ')}`);
    }
    return { headOn, rows };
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

type CornellWall = 'floor' | 'red' | 'back';

/** The solver's reading over the exact for the panel's light, summed over a 5 × 5 grid of points on one wall, per reading. */
function panelOnWall(wall: CornellWall, arm: Arm): Record<Reading, number> {
    const { width, height, depth } = CORNELL;
    const walls = {
        floor: { normal: [0, 1, 0] as Vec3, at: (a: number, b: number): Vec3 => [a * width, 0, b * depth] },
        red: { normal: [1, 0, 0] as Vec3, at: (a: number, b: number): Vec3 => [0, a * height, b * depth] },
        back: { normal: [0, 0, 1] as Vec3, at: (a: number, b: number): Vec3 => [a * width, b * height, 0] },
    };
    const solver: Record<Reading, number> = { map: 0, directions: 0, 'patches at the normal': 0 };
    let exact = 0;
    for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 5; j++) {
            const point = walls[wall].at((i + 0.5) / 5, (j + 0.5) / 5);
            const read = readIrradiance(walls[wall].normal, panelLight(point), arm);
            for (const reading of READINGS) solver[reading] += read.solver[reading];
            exact += read.exact;
        }
    }
    return { map: solver.map / exact, directions: solver.directions / exact, 'patches at the normal': solver['patches at the normal'] / exact };
}

describe('the first cascade’s reading of light by angle (dark views study)', () => {
    it('reads light that is the same from every direction exactly, at any normal, in every arm', () => {
        for (const arm of Object.values(ARMS)) {
            for (const normal of [...Object.values(AXIS_NORMALS), [0.48, 0.6, 0.64] as Vec3]) {
                const read = readIrradiance(normal, () => 1, arm);
                for (const reading of READINGS) expect(read.solver[reading] / read.exact).toBeCloseTo(1, 3);
            }
        }
    });

    it('weights each direction by a lobe that adds up to 1.065, 1.000 or 0.97 to 0.98 of the cosine’s with centre weights, and to 1 integrated', () => {
        // Σ weight × patch / π: what light from a small part of the sky is scaled by, beyond its spread over its patch.
        const lobeSum = (normal: Vec3, frame: DirectionFrame, weighting: 'centre' | 'integrated') =>
            lobeWeights(normal, theta, frame, weighting === 'centre' ? 'centre' : 'patches at the normal').reduce((sum, weight) => sum + weight, 0) / (bins / 4);
        const rows = Object.entries(AXIS_NORMALS).map(
            ([name, normal]) =>
                `${name}: world ${lobeSum(normal, 'world', 'centre').toFixed(3)} / ${lobeSum(normal, 'world', 'integrated').toFixed(3)}, ` +
                `diagonal ${lobeSum(normal, 'diagonal', 'centre').toFixed(3)} / ${lobeSum(normal, 'diagonal', 'integrated').toFixed(3)}`,
        );
        console.log(`The directions' weights summed over the sphere, over the cosine lobe's (centre / integrated):\n  ${rows.join('\n  ')}`);
        for (const normal of [AXIS_NORMALS['+x'], AXIS_NORMALS['-y']]) expect(lobeSum(normal, 'world', 'centre')).toBeCloseTo(1.065, 3);
        expect(lobeSum(AXIS_NORMALS['+z'], 'world', 'centre')).toBeCloseTo(1, 6);
        for (const normal of Object.values(AXIS_NORMALS)) {
            const diagonal = lobeSum(normal, 'diagonal', 'centre');
            expect(diagonal).toBeGreaterThan(0.965);
            expect(diagonal).toBeLessThan(0.985);
            for (const frame of ['world', 'diagonal'] as const) expect(lobeSum(normal, frame, 'integrated')).toBeCloseTo(1, 3);
        }
        // The integrated weights' grid of points over a patch is fine enough: four times finer moves no weight by 5e-4.
        for (const frame of ['world', 'diagonal'] as const) {
            for (let bin = 0; bin < bins; bin++) {
                for (const normal of Object.values(AXIS_NORMALS)) expect(Math.abs(binCosine(normal, bin, theta, frame) - binCosine(normal, bin, theta, frame, 128))).toBeLessThan(5e-4);
            }
        }
    });

    it('reads narrow light near an axis normal low with today’s layout, closer turned, and no closer with integrated weights', () => {
        // Each arm's row: a 12-degree cone light at 0 / 30 / 60 degrees from the normal, mean of the six axis normals.
        const { headOn, rows } = coneTable(Object.values(AXIS_NORMALS));
        console.log(`A 12-degree cone light at 0 / 30 / 60 degrees from an axis normal, solver over exact, mean of the six axes:\n  ${rows.join('\n  ')}`);
        // Head-on light is counted for less than it is worth at today's axis normals, through the map and at a hit alike.
        expect(headOn['today (world, centre)'].map).toBeLessThan(0.9);
        expect(headOn['today (world, centre)'].directions).toBeLessThan(0.9);
        // Turned, the second bounce's reading (the 32 directions at the normal) is within a few percent.
        expect(Math.abs(headOn['diagonal, centre'].directions - 1)).toBeLessThan(0.05);
        // Integrated weights don't fix it: light inside a patch is still counted at the patch's mean cosine, so
        // head-on light reads low even with the weights worked out at the normal itself, in either frame.
        for (const arm of ['world, integrated', 'diagonal, integrated']) expect(headOn[arm]['patches at the normal']).toBeLessThan(0.93);
        expect(headOn['diagonal, integrated'].map).toBeLessThan(headOn['diagonal, centre'].map);
    });

    it('reads narrow light near a 45-degree wall’s normal a little lower with the layout turned: the turn’s price', () => {
        // Walls at 45 degrees in plan for a y-up scene. With the pole on (1, 1, 1) two of the four face it at
        // right angles, so their normals lie on the layout's equator, a row edge (DIAGONAL_FRAME_AXES).
        const normals: Vec3[] = [
            [Math.SQRT1_2, 0, Math.SQRT1_2],
            [Math.SQRT1_2, 0, -Math.SQRT1_2],
            [-Math.SQRT1_2, 0, Math.SQRT1_2],
            [-Math.SQRT1_2, 0, -Math.SQRT1_2],
        ];
        const { headOn, rows } = coneTable(normals);
        console.log(`A 12-degree cone light at 0 / 30 / 60 degrees from a 45-degree wall's normal, solver over exact, mean of four walls:\n  ${rows.join('\n  ')}`);
        for (const reading of ['map', 'directions'] as const) expect(headOn['diagonal, centre'][reading]).toBeLessThan(headOn['today (world, centre)'][reading]);
    });

    it('reads the Cornell panel’s direct light low on the floor and the side walls with today’s layout and weights', () => {
        const rows: string[] = [];
        const ratios: Record<string, Record<CornellWall, Record<Reading, number>>> = {};
        for (const [name, arm] of Object.entries(ARMS)) {
            const walls = { floor: panelOnWall('floor', arm), red: panelOnWall('red', arm), back: panelOnWall('back', arm) };
            ratios[name] = walls;
            for (const reading of READINGS) rows.push(`${name}, ${reading}: ${walls.floor[reading].toFixed(3)} / ${walls.red[reading].toFixed(3)} / ${walls.back[reading].toFixed(3)}`);
        }
        console.log(`The Cornell panel's direct light, solver over exact (floor / red wall / back wall):\n  ${rows.join('\n  ')}`);
        expect(ratios['today (world, centre)'].floor.map).toBeLessThan(0.93);
        expect(ratios['today (world, centre)'].red.map).toBeLessThan(0.88);
        for (const wall of Object.values(ratios['diagonal, centre'])) expect(Math.abs(wall.directions - 1)).toBeLessThan(0.03);
        // Integrated weights read the turned layout's panel light lower on every wall, further from the exact light.
        for (const wall of ['floor', 'red', 'back'] as const) expect(ratios['diagonal, integrated'][wall].map).toBeLessThan(ratios['diagonal, centre'][wall].map);
    });
});
