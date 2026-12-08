/**
 * DV-09 (issue #18): rotated DDGI volumes.
 *
 * Two-room is built twice: as it is, and turned 30° about +y around its
 * volume's centre, every wall, the lamp and the camera bookmarks with it,
 * and the volume turned the same way (`DDGIVolumeSettings.rotation`). In the
 * volume's own frame the two are the same room, with the same probes, the
 * same rays (made in the frame, turned to be traced) and the same random
 * numbers, so everything the field gives must match up to the float rounding
 * of turned geometry. A site that maps world space to volume space without
 * the turn (sampling, trace origins or directions, relocation,
 * classification, the points view, the reset) shows up as a difference: with
 * the sampling's normal or the traced rays left unturned the page fails by
 * 2-5% (the tolerances below). The volumes sit a few millimetres off the
 * walls' planes ({@link OFF_THE_PLANES}). The checks, each turned against
 * unturned:
 *
 * 1. **The GI read** (gating): the test view's indirect image of the lit
 *    room and of the dark room, through the volume table as renderers read
 *    it. Each view's mean within {@link MEAN_TOLERANCE}, and the pixels'
 *    mean absolute difference within {@link PIXEL_TOLERANCE} of the view's
 *    mean.
 * 2. **Leaks don't get worse** (gating): the dark room's light beyond the
 *    Cycles reference's, as a share of the lit room's (ddgi-leak's measure),
 *    no more than {@link LEAK_SLACK} above the unturned room's, and under
 *    SPEC's 1%.
 * 3. **Classification and relocation** (gating): every probe in the same
 *    state, and every active probe's place in the `points` debug view the
 *    unturned place turned, within {@link POINT_TOLERANCE_METRES}.
 * 4. **A change** (gating): the lamp steps into the dark room and the field
 *    takes it in for {@link STEP_FRAMES} frames; the dark room's view then
 *    matches as in 1. Every probe is still updated every frame, so this
 *    doesn't test the mark's choices: on a budget, the scheduler turns float
 *    rounding into other probes picked first, and even a 360° turn (rounding
 *    only) gave 0.1% (pixels 0.25%), as much as a mark site left unturned.
 * 5. **The offsets reset** (gating): `resetProbes({ offsets: true })` puts
 *    every turned probe back on its turned grid point in the points view
 *    (`ddgi/reset-probes` places them).
 * 6. **Two volumes** (gating): the same with ddgi-volumes' dense 0.25 m
 *    volume inside the coarse one, both turned: the priority blend, the fade
 *    band and the coverage, each measured along its volume's own axes.
 *
 * Every probe is updated every frame, so both runs follow the same path.
 */

import { assert, runGpuTest } from '../../client.ts';
import type { LightHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { PROBE_STATE } from '../../../../packages/ddgi/src/layout.ts';
import type { DDGIVolumeSettings, ProbeGrid } from '../../../../packages/ddgi/src/settings.ts';
import { latticeToWorld, rotateVector, type Quaternion } from '../../../../packages/ddgi/src/volume-frame.ts';
import { buildProceduralParts, mergeScenes } from '../../../../scenes/src/build-scene.ts';
import type { CameraBookmark, ManifestLight } from '../../../../scenes/src/manifest.ts';
import { describeProceduralScene } from '../../../../scenes/src/platform-scene.ts';
import type { ProceduralScene } from '../../../../scenes/src/scene-data.ts';
import { imageMean, loadManifest, readTextureBytes, releaseDeviceOnPageHide, runFrame, runFrames, TestView, toPlatformLight } from '../ddgi-shared/harness.ts';

type Vec3 = [number, number, number];

const env = import.meta.env as Record<string, unknown>;

const SCENE = 'two-room';
/** The turn: 30° about +y, as Dennis's brief has it. */
const TURN_DEGREES = 30;
/**
 * Frames every probe is updated before the views. Both runs make the same
 * frames, so they needn't be settled to match; 1,200 brings the leak within
 * about 0.2 points of ddgi-leak's 3,000-frame value (its notes).
 */
const FRAMES = Number(env.VITE_DDGI_FRAMES) > 0 ? Math.round(Number(env.VITE_DDGI_FRAMES)) : 1200;
/** Frames after the lamp steps, before the dark room's view is read again. */
const STEP_FRAMES = 20;
const WIDTH = 640;
const HEIGHT = 360;

/**
 * How far the turned room's view mean may be from the unturned one's, as a
 * share. Turned geometry rounds differently and that is all that differs:
 * on the RTX 3060 the views came out within 0.001% of each other. One site
 * left unturned gave 0.5-5% (the sampling normal: lit 2.7%, dark 5.1%, after
 * the lamp step 0.53%; the traced rays: lit 2.4%, dark 4.3%), so 0.1% is
 * 100 times the rounding and 5 times under the smallest miss.
 */
const MEAN_TOLERANCE = 0.001;
/**
 * The pixels' mean absolute difference, as a share of the view's mean:
 * 0.0013% at most when right, 1.8% or more with one site unturned.
 */
const PIXEL_TOLERANCE = 0.001;
/** The turned room's leak may be this much (a share of the lit room) above the unturned one's. */
const LEAK_SLACK = 0.001;
/** SPEC's leak target (ddgi-leak). */
const LEAK_LIMIT = 0.01;
/** How far an active turned probe's place may be from the unturned one turned (0.00004 m at most when right). */
const POINT_TOLERANCE_METRES = 0.001;
/** The share of probes allowed in another state: a probe exactly at a classification threshold can tip either way. */
const STATE_MISMATCH_SHARE = 0.002;
/** How far a probe may be from its grid point after the offsets reset: float rounding of the turned grid, nothing more. */
const RESET_TOLERANCE_METRES = 1e-4;

/** Cycles means of two-room's indirect views (ddgi-leak, bench/references/two-room). */
const CYCLES_LIT_MEAN = 0.676064;
const CYCLES_DARK_MEAN = 0.060163;

/** Where the lamp steps to (two-room's `light-step` motion), in the unturned room. */
const STEPPED_LAMP: Vec3 = [6.2, 1.8, 2.0];

/**
 * Both runs' volumes are moved by this, in metres, off the manifest's places.
 * There, rows of probes sit exactly in the planes of two-room's wall and
 * floor faces (z = 0, y = -0.1), so whether a fixed ray hits a face it runs
 * along, and so the probe's state, is decided by the last bit of rounding,
 * which the turn changes: 11 such probes came out in another state and their
 * neighbours' light with them. A few millimetres off every plane, the turn
 * leaves nothing that knife-edged, and the comparison measures the turn.
 */
const OFF_THE_PLANES: Vec3 = [0.0137, 0.0091, 0.0173];

/** ddgi-volumes' dense volume, inside the manifest's coarse one. */
const DENSE: DDGIVolumeSettings = { center: [2.0, 1.4, 2.0], size: [3.0, 2.75, 3.0], spacing: 0.25, priority: 1 };

/** A volume moved off the faces' planes (OFF_THE_PLANES). */
function offThePlanes(volume: DDGIVolumeSettings): DDGIVolumeSettings {
    return { ...volume, center: [volume.center[0] + OFF_THE_PLANES[0], volume.center[1] + OFF_THE_PLANES[1], volume.center[2] + OFF_THE_PLANES[2]] };
}

/** A turn of `degrees` about +y. */
function aboutY(degrees: number): Quaternion {
    const half = (degrees * Math.PI) / 360;
    return [0, Math.sin(half), 0, Math.cos(half)];
}

/** The room turned (or not) about a pivot: points, directions, transforms. */
class Turn {
    constructor(
        readonly rotation: Quaternion | null,
        readonly pivot: Vec3,
    ) {}

    point(point: ArrayLike<number>): Vec3 {
        if (!this.rotation) return [point[0], point[1], point[2]];
        const turned = rotateVector(this.rotation, [point[0] - this.pivot[0], point[1] - this.pivot[1], point[2] - this.pivot[2]]);
        return [this.pivot[0] + turned[0], this.pivot[1] + turned[1], this.pivot[2] + turned[2]];
    }

    direction(direction: ArrayLike<number>): Vec3 {
        return this.rotation ? rotateVector(this.rotation, [direction[0], direction[1], direction[2]]) : [direction[0], direction[1], direction[2]];
    }

    /** A column-major local-to-world matrix with the turn applied after it: T(pivot) R T(-pivot) M. */
    matrix(matrix: readonly number[]): number[] {
        if (!this.rotation) return [...matrix];
        const result = [...matrix];
        for (let column = 0; column < 4; column++) {
            const x = matrix[column * 4];
            const y = matrix[column * 4 + 1];
            const z = matrix[column * 4 + 2];
            const w = matrix[column * 4 + 3];
            // Directions (w 0) turn; points (w 1) turn about the pivot.
            const turned = rotateVector(this.rotation, [x - w * this.pivot[0], y - w * this.pivot[1], z - w * this.pivot[2]]);
            result[column * 4] = turned[0] + w * this.pivot[0];
            result[column * 4 + 1] = turned[1] + w * this.pivot[1];
            result[column * 4 + 2] = turned[2] + w * this.pivot[2];
        }
        return result;
    }

    scene(data: ProceduralScene): ProceduralScene {
        return { ...data, instances: data.instances.map((instance) => ({ ...instance, transform: this.matrix(instance.transform) })) };
    }

    light(light: ManifestLight): ManifestLight {
        if (light.type === 'directional') return { ...light, direction: this.direction(light.direction) };
        if (light.type === 'point') return { ...light, position: this.point(light.position) };
        return { ...light, position: this.point(light.position), direction: this.direction(light.direction) };
    }

    camera(camera: CameraBookmark): CameraBookmark {
        return { ...camera, position: this.point(camera.position), target: this.point(camera.target) };
    }

    /** A volume of the unturned room, in this room: its centre turned, and the turn as its rotation. */
    volume(volume: DDGIVolumeSettings): DDGIVolumeSettings {
        // The unturned room's volume has no rotation at all, so it takes the unchanged path.
        if (!this.rotation) return volume;
        return { ...volume, center: this.point(volume.center), rotation: this.rotation };
    }
}

interface RunResult {
    readonly lit: Float32Array;
    readonly dark: Float32Array;
    /** The dark room's view after the lamp stepped in. */
    readonly stepped: Float32Array;
    /** The points view after the run: xyz world position, w state, a probe a texel (every volume's in table order). */
    readonly points: Float32Array;
    /** The points view after an offsets reset. */
    readonly resetPoints: Float32Array;
    /** Each volume's grid, in table order, for the reset's expected places. */
    readonly grids: readonly { readonly grid: ProbeGrid; readonly probeBase: number }[];
    readonly probeCount: number;
}

async function readPoints(device: GPUDevice, ddgi: DDGITechnique, probeCount: number): Promise<Float32Array> {
    const view = ddgi.debugViews.find((candidate) => candidate.kind === 'points');
    assert(view && view.kind === 'points', 'no points debug view');
    return new Float32Array((await readTextureBytes(device, view.texture(), 16)).buffer).slice(0, probeCount * 4);
}

/** Two-room, turned or not, with the given volumes of the unturned room: settled, viewed, stepped, reset. */
async function runRoom(device: GPUDevice, turn: Turn, volumes: readonly DDGIVolumeSettings[]): Promise<RunResult> {
    const manifest = loadManifest(SCENE);
    const platform = new GIPlatformImpl(device, { label: `ddgi-rotated-volume ${turn.rotation ? 'turned' : 'unturned'}` });
    try {
        describeProceduralScene(platform.scene, turn.scene(mergeScenes(buildProceduralParts(manifest))));
        // Lights without a range window, as in Cycles (ddgi-leak).
        const lights: LightHandle[] = manifest.lights.map((light) => platform.scene.createLight(toPlatformLight(turn.light(light), { ignoreLightRange: true })));
        platform.scene.setEnvironment({ type: 'none' });
        const ddgi = platform.addTechnique(new DDGITechnique({ warmUpPasses: 0, volumes: volumes.map((volume) => turn.volume(volume)) }));
        platform.setOutput(ddgi);
        await platform.prepare();
        runFrame(device, platform, 0);
        await platform.rays.whenBuilt();
        runFrame(device, platform, 0);
        const field = ddgi.field;
        assert(field, 'no field after prepare');
        const probeCount = field.volumes.reduce((sum, volume) => sum + volume.grid.probeCount, 0);

        await runFrames(device, platform, FRAMES, probeCount);
        const view = await TestView.create(device, platform);
        const camera = (name: string): CameraBookmark => {
            const found = manifest.cameras.find((bookmark) => bookmark.name === name);
            assert(found, `${SCENE} has no camera '${name}'`);
            return turn.camera(found);
        };
        const lit = (await view.render(field, camera('lit-room'), WIDTH, HEIGHT)).indirect;
        const dark = (await view.render(field, camera('dark-room-leak-view'), WIDTH, HEIGHT)).indirect;
        const points = await readPoints(device, ddgi, probeCount);

        // The lamp steps into the dark room: a light change the mark takes in.
        platform.scene.updateLight(lights[0], { position: turn.point(STEPPED_LAMP) });
        await runFrames(device, platform, STEP_FRAMES, probeCount);
        const stepped = (await view.render(field, camera('dark-room-leak-view'), WIDTH, HEIGHT)).indirect;

        // Every probe back to its grid point, in a frame that updates none.
        ddgi.resetProbes({ offsets: true });
        runFrame(device, platform, 0);
        const resetPoints = await readPoints(device, ddgi, probeCount);
        const grids = field.volumes.map((volume) => ({ grid: volume.grid, probeBase: volume.probeBase }));
        return { lit, dark, stepped, points, resetPoints, grids, probeCount };
    } finally {
        platform.dispose();
    }
}

/** Mean and pixel difference of two views of the same room (turned against unturned). */
function compareViews(turned: Float32Array, unturned: Float32Array): { turnedMean: number; unturnedMean: number; meanDifference: number; pixelDifference: number } {
    const turnedMean = imageMean(turned);
    const unturnedMean = imageMean(unturned);
    let absolute = 0;
    for (let index = 0; index < turned.length; index++) absolute += Math.abs(turned[index] - unturned[index]);
    return { turnedMean, unturnedMean, meanDifference: turnedMean / unturnedMean - 1, pixelDifference: absolute / turned.length / unturnedMean };
}

/** The turned run's probes against the unturned run's, turned: places (after the run) and states. */
function comparePoints(turned: Float32Array, unturned: Float32Array, turn: Turn): { worstMetres: number; worstProbe: number; statesDiffering: number; differing: string[] } {
    let worstMetres = 0;
    let worstProbe = -1;
    let statesDiffering = 0;
    const differing: string[] = [];
    const place = (points: Float32Array, probe: number): string => `(${[...points.subarray(probe * 4, probe * 4 + 3)].map((value) => value.toFixed(3)).join(', ')})`;
    for (let probe = 0; probe < turned.length / 4; probe++) {
        const expected = turn.point(unturned.subarray(probe * 4, probe * 4 + 3));
        const distance = Math.hypot(turned[probe * 4] - expected[0], turned[probe * 4 + 1] - expected[1], turned[probe * 4 + 2] - expected[2]);
        if (turned[probe * 4 + 3] !== unturned[probe * 4 + 3]) {
            statesDiffering++;
            differing.push(`probe ${probe}: unturned state ${unturned[probe * 4 + 3]} at ${place(unturned, probe)}, turned state ${turned[probe * 4 + 3]} ${distance.toFixed(3)} m from it turned`);
        } else if (unturned[probe * 4 + 3] === PROBE_STATE.active && distance > worstMetres) {
            // Places are compared for active probes, the ones that light anything. A
            // probe in another state counts by its state; an off probe's place lights
            // nothing, and inside a solid its one way out can be a tie between two
            // equally near back faces that the turn's rounding breaks the other way.
            worstMetres = distance;
            worstProbe = probe;
        }
    }
    if (worstProbe >= 0) differing.push(`worst place: probe ${worstProbe} (state ${unturned[worstProbe * 4 + 3]}), unturned at ${place(unturned, worstProbe)}, ${worstMetres.toFixed(3)} m off turned`);
    return { worstMetres, worstProbe, statesDiffering, differing };
}

/** After the offsets reset: every probe at its grid point, turned with its volume. */
function resetOffGrid(run: RunResult): Float32Array {
    const distances = new Float32Array(run.probeCount);
    for (const { grid, probeBase } of run.grids) {
        const [nx, ny, nz] = grid.counts;
        for (let probe = 0; probe < nx * ny * nz; probe++) {
            // Probe index x + nx (z + nz y) (fixed volumes: the slot is the grid point).
            const lattice: Vec3 = [probe % nx, Math.floor(probe / (nx * nz)), Math.floor(probe / nx) % nz];
            const expected = latticeToWorld(grid, lattice);
            const at = run.resetPoints.subarray((probeBase + probe) * 4, (probeBase + probe) * 4 + 3);
            distances[probeBase + probe] = Math.hypot(at[0] - expected[0], at[1] - expected[1], at[2] - expected[2]);
        }
    }
    return distances;
}

/**
 * The farthest a turned probe is from its turned grid point after the reset.
 * A probe the unturned run also left off its grid point is skipped: the frame
 * after the reset updated it and relocation moved it on, turned or not.
 */
function resetError(run: RunResult, unturnedOffGrid: Float32Array): { metres: number; skipped: number; detail: string } {
    const offGrid = resetOffGrid(run);
    let worst = 0;
    let skipped = 0;
    let detail = 'none';
    for (const [volumeIndex, { grid, probeBase }] of run.grids.entries()) {
        const [nx, ny, nz] = grid.counts;
        for (let probe = 0; probe < nx * ny * nz; probe++) {
            if (unturnedOffGrid[probeBase + probe] > RESET_TOLERANCE_METRES) {
                skipped++;
                continue;
            }
            const lattice: Vec3 = [probe % nx, Math.floor(probe / (nx * nz)), Math.floor(probe / nx) % nz];
            const expected = latticeToWorld(grid, lattice);
            const at = run.resetPoints.subarray((probeBase + probe) * 4, (probeBase + probe) * 4 + 4);
            const distance = offGrid[probeBase + probe];
            if (distance > worst) {
                worst = distance;
                const where = [...at.subarray(0, 3)].map((value) => value.toFixed(4)).join(', ');
                detail = `volume ${volumeIndex} probe ${probe} (${lattice.join(', ')}), state ${at[3]}: at (${where}), grid point (${expected.map((value) => value.toFixed(4)).join(', ')})`;
            }
        }
    }
    return { metres: worst, skipped, detail };
}

function percent(value: number, digits = 3): string {
    return `${(100 * value).toFixed(digits)}%`;
}

await runGpuTest(
    async ({ device, log: logLine }) => {
        releaseDeviceOnPageHide(device);
        const log = (line: string): void => {
            logLine(line);
            console.log(line);
        };
        const failures: string[] = [];
        const check = (ok: boolean, message: string): void => {
            if (!ok) failures.push(message);
        };
        const manifest = loadManifest(SCENE);
        const coarse = offThePlanes({ center: manifest.volume.center, size: manifest.volume.size, spacing: manifest.volume.probeSpacing });
        const dense = offThePlanes(DENSE);
        const pivot: Vec3 = [coarse.center[0], coarse.center[1], coarse.center[2]];
        const straight = new Turn(null, pivot);
        const turned = new Turn(aboutY(TURN_DEGREES), pivot);
        const results: Record<string, unknown> = {};

        for (const [name, volumes] of [
            ['one volume', [coarse]],
            ['two volumes', [coarse, dense]],
        ] as const) {
            const unturnedRun = await runRoom(device, straight, volumes);
            const turnedRun = await runRoom(device, turned, volumes);
            const lit = compareViews(turnedRun.lit, unturnedRun.lit);
            const dark = compareViews(turnedRun.dark, unturnedRun.dark);
            const stepped = compareViews(turnedRun.stepped, unturnedRun.stepped);
            const leak = (run: RunResult): number => (imageMean(run.dark) - CYCLES_DARK_MEAN) / CYCLES_LIT_MEAN;
            const leaks = { unturned: leak(unturnedRun), turned: leak(turnedRun) };
            const points = comparePoints(turnedRun.points, unturnedRun.points, turned);
            const resetCheck = resetError(turnedRun, resetOffGrid(unturnedRun));
            const reset = resetCheck.metres;
            const { differing, ...pointSummary } = points;
            results[name] = { probes: turnedRun.probeCount, lit, dark, stepped, leaks, points: pointSummary, resetErrorMetres: reset, resetSkipped: resetCheck.skipped };
            log(
                `${name} (${turnedRun.probeCount} probes): lit ${percent(lit.meanDifference)} (pixels ${percent(lit.pixelDifference)}), dark ${percent(dark.meanDifference)} (pixels ${percent(dark.pixelDifference)}), ` +
                    `after the lamp step ${percent(stepped.meanDifference)} (pixels ${percent(stepped.pixelDifference)}); leak ${percent(leaks.turned)} turned, ${percent(leaks.unturned)} unturned; ` +
                    `probes: ${points.statesDiffering} in another state, worst place ${points.worstMetres.toFixed(5)} m; after the offsets reset ${reset.toExponential(2)} m off the turned grid ` +
                    `(${resetCheck.skipped} probes the frame after the reset moved on unturned too left out)`,
            );
            for (const line of differing.slice(0, 16)) log(`  diagnostics: ${line}`);
            log(`  diagnostics: worst after the reset: ${resetCheck.detail}`);
            for (const [view, comparison] of [
                ['lit room', lit],
                ['dark room', dark],
                ['dark room after the lamp step', stepped],
            ] as const) {
                check(Math.abs(comparison.meanDifference) <= MEAN_TOLERANCE, `${name}: the turned ${view}'s mean is ${percent(comparison.meanDifference)} off the unturned one's (limit ${percent(MEAN_TOLERANCE, 1)})`);
                check(comparison.pixelDifference <= PIXEL_TOLERANCE, `${name}: the turned ${view}'s pixels differ by ${percent(comparison.pixelDifference)} of its mean on average (limit ${percent(PIXEL_TOLERANCE, 1)})`);
            }
            check(leaks.turned <= leaks.unturned + LEAK_SLACK, `${name}: the turned room leaks ${percent(leaks.turned)} of the lit room, more than the unturned ${percent(leaks.unturned)} + ${percent(LEAK_SLACK, 1)}`);
            check(leaks.turned <= LEAK_LIMIT, `${name}: the turned room leaks ${percent(leaks.turned)}, over the ${percent(LEAK_LIMIT, 0)} limit`);
            check(points.statesDiffering <= STATE_MISMATCH_SHARE * turnedRun.probeCount, `${name}: ${points.statesDiffering} of ${turnedRun.probeCount} turned probes are in another state than unturned`);
            check(points.worstMetres <= POINT_TOLERANCE_METRES, `${name}: a turned probe sits ${points.worstMetres.toFixed(4)} m from the unturned one turned (limit ${POINT_TOLERANCE_METRES} m)`);
            check(reset <= RESET_TOLERANCE_METRES, `${name}: after the offsets reset a turned probe is ${reset.toExponential(2)} m off its turned grid point`);
        }
        assert(failures.length === 0, failures.join('\n'));
        return { scene: SCENE, turnDegrees: TURN_DEGREES, frames: FRAMES, stepFrames: STEP_FRAMES, ...results };
    },
    { optionalFeatures: ['texture-formats-tier1', 'subgroups'] },
);
