/**
 * Issue #25 (T3.18; DECISIONS 2026-12-06): `light.userData.giRange` changes
 * how far a light reaches in GI and nothing else. three's own direct light
 * keeps `distance`.
 *
 * The scene: a closed corridor 2 m wide, 2 m high and 10 m long, dark grey
 * Lambert walls facing in, and one point light 1 m from the near end with
 * three's `distance = 3`. That is the viewer's candles in miniature
 * (DECISIONS 2026-11-08): a short `distance` so three's clustered lighting
 * can cull the light. The camera stands at the near end and looks down the
 * corridor. The middle of the picture sees only the far end wall, 9 m from
 * the light, far beyond its 3 m `distance`: three lights none of what it
 * sees, so whatever GI gives there is GI's reach.
 *
 * Four steps, in this order, on one ThreeGI. Each changes only
 * `light.userData` between `update` calls. Nothing calls `markChanged`, so
 * the change must reach GI through the scene sync.
 *
 * 1. **unset:** GI follows `distance` (3 m).
 * 2. **`Infinity`:** GI's light reaches the whole corridor.
 * 3. **2 m:** GI's light reaches less far than three's.
 * 4. **unset again:** back to step 1.
 *
 * Per step, the sync must send the light in the very next update. DDGI's
 * history is then reset (so each step converges from the same start), DDGI
 * runs `FRAMES` frames with every probe updated each frame, and three renders
 * two pictures:
 * - **GI only:** the point light hidden for the render (GI was computed with
 *   it on), as `three-neutrality` does;
 * - **direct only:** the GI light at intensity 0, which is three's own
 *   lighting.
 *
 * Then three dips and recoveries with DDGI's history kept (no reset between
 * the change and the readings), each from a field settled as a step is:
 * - **range:** the GI range from 3 m to 1 m for DIP_FRAMES, then back;
 * - **intensity:** the same light's intensity to 0 for DIP_FRAMES, then back;
 * - **no range, for comparison:** with `giRange: Infinity`, the intensity to
 *   0 and back.
 * The far mean is read after the dip and at each of RECOVERY_CHECKPOINTS.
 *
 * Why (issues #25 and #218): the far wall is beyond the light's 3 m range,
 * so it sees the light only as bounce. Until #218, DDGI's change marking
 * (`ddgi/mark`) judged a ranged light's change only within its range, so no
 * change to it marked the far wall's probes, and their history (up to 200
 * samples at every-frame updates) took seconds to follow the bounce
 * (docs/notes/2026-12-06-ddgi-bounce-beyond-range-recovers-slowly.md: 39%
 * left after the dip, 74% back 200 frames after restoring). Since #218 a
 * ranged light's change marks every probe, as a light with no range's does
 * (T2.4b), so all three rows must follow in frames. The range dip is the
 * same light change as the intensity dip (the same report and the same
 * marking), and the light with no range shows what T2.4b's rule gives.
 * The recovery part's first frames are the noisy start of a cut history
 * (a few frames at 90-115%), so the bars read from RECOVERY_BAR_FRAMES on.
 *
 * Pass:
 * - GI's far mean (the middle of the GI-only picture) is at least
 *   `REACH_GAIN` times step 1's with `Infinity`, and at most `SHORT_SHARE`
 *   of it with 2 m;
 * - step 4 is back within `RETURN_TOLERANCE` of step 1;
 * - the direct-only picture is the same in every step (max pixel difference
 *   within `DIRECT_TOLERANCE` of its mean), and not black;
 * - in each dip and recovery, the far mean is at most `DIPPED_CEILING` of
 *   settled after the dip, and within `1 - RECOVERED_SHARE` of settled at
 *   every checkpoint from `RECOVERY_BAR_FRAMES` on (issue #218).
 */

import { Color, MeshLambertMaterial, Mesh, PerspectiveCamera, PlaneGeometry, PointLight, RenderTarget, Scene } from 'three/webgpu';
import { FloatType } from 'three';
import { assert } from '../../client.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { ThreeGI } from '../../../../packages/three/src/three-gi.ts';
import { imageMean } from '../ddgi-shared/harness.ts';
import { runSteps, runThreePage, type ThreePageContext } from '../three-shared/harness.ts';

const SIZE = 256;
/** Frames of DDGI per step, every probe each frame: enough for the field to settle after a change. */
const FRAMES = 200;

const CORRIDOR_WIDTH = 2;
const CORRIDOR_HEIGHT = 2;
const CORRIDOR_LENGTH = 10;
/** The light hangs at mid-height, this far into the corridor from its near end (z = 0). */
const LIGHT_DEPTH = 1;
/** three's `distance` for the light: a reach short enough for clustered lighting to cull it. */
const THREE_DISTANCE = 3;
/** The light's intensity (candela, three's physical units). */
const LIGHT_INTENSITY = 20;
/** The shorter GI range of step 3, in metres: past the nearest walls (1 m), short of three's 3 m. */
const SHORT_GI_RANGE = 2;
/** The walls' albedo (linear grey). */
const WALL_ALBEDO = 0.3;

/** The middle square of the picture, as a share of its width: only the far end wall. */
const FAR_REGION_SHARE = 0.2;
/**
 * With `Infinity`, GI's far mean must be at least this many times what it is
 * at 3 m. Measured 1.52 on the RTX 3060 (issue #25's PROGRESS entry); with
 * giRange ignored it is 1 within DDGI's noise (step 4 against step 1: 1.5%).
 * Not 2 or more because most of the far wall's GI is light bounced down the
 * corridor from the brightly lit near end in both steps.
 */
const REACH_GAIN = 1.25;
/** With 2 m, GI's far mean must be at most this share of what it is at 3 m (measured 0.73). */
const SHORT_SHARE = 0.9;
/** Step 4 (unset again) must be back within this share of step 1 (DDGI is stochastic). */
const RETURN_TOLERANCE = 0.05;
/** The direct-only pictures may differ by this share of their mean at any pixel: three's light doesn't change at all. */
const DIRECT_TOLERANCE = 1e-5;

/** The recovery part: frames the light stays dimmed, with DDGI's history kept. */
const DIP_FRAMES = 200;
/** The recovery part's dimmed GI range, in metres: the near walls' distance, so GI is nearly black on the far wall. */
const DIP_GI_RANGE = 1;
/** Frames after restoring the light at which the far mean is read. */
const RECOVERY_CHECKPOINTS = [5, 10, 15, 30, 60, 120, 200];
/** "Recovered": the far mean back to this share of settled (SPEC's "within 5% of settled"). */
const RECOVERED_SHARE = 0.95;
/**
 * Issue #218: in every dip, ranged or not, the far mean is within
 * 1 - RECOVERED_SHARE of settled at every checkpoint from this many frames
 * after restoring the light. The light with no range, which T2.4b marks at
 * every probe, measured 98-99.5% at 15 frames and within 1% from 30 on
 * (RTX 3060 and Intel UHD); 30 leaves twice that for DDGI's noise. Before
 * #218's fix the ranged light's far wall was at 46% at 30 frames and 74% at
 * 200.
 */
const RECOVERY_BAR_FRAMES = 30;
/**
 * Issue #218: after DIP_FRAMES dimmed, the far mean is at most this share of
 * settled. The intensity dip's settled value is 0 and the range dip's (GI's
 * range at the near walls' distance) nearly 0; before #218's fix both were
 * still at 39%.
 */
const DIPPED_CEILING = 0.1;

/** One dip and recovery of the far wall's GI, with DDGI's history kept. */
interface Recovery {
    readonly label: string;
    /** The far mean before the dip. */
    readonly settled: number;
    /** The far mean at the end of the dip, as a share of `settled`. */
    readonly dipped: number;
    /** The far mean at each of RECOVERY_CHECKPOINTS after restoring, as a share of `settled`. */
    readonly shares: readonly number[];
    /** The first checkpoint at which the share is RECOVERED_SHARE or more; null when none is. */
    readonly recoveredAt: number | null;
}

interface Corridor {
    readonly scene: Scene;
    readonly light: PointLight;
    readonly camera: PerspectiveCamera;
}

/**
 * The corridor's six walls as planes facing in (front-sided for three). GI
 * treats every material as double-sided anyway (docs/api/three.md), but
 * three draws only the side that faces the camera.
 */
function buildCorridor(): Corridor {
    const scene = new Scene();
    const material = new MeshLambertMaterial({ color: new Color().setRGB(WALL_ALBEDO, WALL_ALBEDO, WALL_ALBEDO) });
    const middleZ = -CORRIDOR_LENGTH / 2;
    const middleY = CORRIDOR_HEIGHT / 2;
    // A PlaneGeometry faces +z; each wall is turned so it faces the corridor's inside.
    const walls: { width: number; height: number; position: [number, number, number]; rotation: [number, number, number] }[] = [
        { width: CORRIDOR_WIDTH, height: CORRIDOR_LENGTH, position: [0, 0, middleZ], rotation: [-Math.PI / 2, 0, 0] }, // floor, facing +y
        { width: CORRIDOR_WIDTH, height: CORRIDOR_LENGTH, position: [0, CORRIDOR_HEIGHT, middleZ], rotation: [Math.PI / 2, 0, 0] }, // ceiling, facing -y
        { width: CORRIDOR_LENGTH, height: CORRIDOR_HEIGHT, position: [-CORRIDOR_WIDTH / 2, middleY, middleZ], rotation: [0, Math.PI / 2, 0] }, // left, facing +x
        { width: CORRIDOR_LENGTH, height: CORRIDOR_HEIGHT, position: [CORRIDOR_WIDTH / 2, middleY, middleZ], rotation: [0, -Math.PI / 2, 0] }, // right, facing -x
        { width: CORRIDOR_WIDTH, height: CORRIDOR_HEIGHT, position: [0, middleY, 0], rotation: [0, Math.PI, 0] }, // near end, facing -z
        { width: CORRIDOR_WIDTH, height: CORRIDOR_HEIGHT, position: [0, middleY, -CORRIDOR_LENGTH], rotation: [0, 0, 0] }, // far end, facing +z
    ];
    for (const wall of walls) {
        const mesh = new Mesh(new PlaneGeometry(wall.width, wall.height), material);
        mesh.position.set(...wall.position);
        mesh.rotation.set(...wall.rotation);
        scene.add(mesh);
    }
    const light = new PointLight(0xffffff, LIGHT_INTENSITY, THREE_DISTANCE, 2);
    light.name = 'short-reach lamp';
    light.position.set(0, middleY, -LIGHT_DEPTH);
    scene.add(light);

    const camera = new PerspectiveCamera(60, 1, 0.05, 50);
    camera.position.set(0, middleY, -0.3);
    camera.lookAt(0, middleY, -CORRIDOR_LENGTH);
    scene.updateMatrixWorld(true);
    return { scene, light, camera };
}

async function render(context: ThreePageContext, corridor: Corridor): Promise<Float32Array> {
    const { renderer } = context;
    const target = new RenderTarget(SIZE, SIZE, { type: FloatType, depthBuffer: true });
    // Pipelines compile in the background and objects are skipped until theirs is ready (NOTES): compile first.
    await renderer.compileAsync(corridor.scene, corridor.camera);
    renderer.setRenderTarget(target);
    renderer.render(corridor.scene, corridor.camera);
    renderer.setRenderTarget(null);
    const rgba = (await renderer.readRenderTargetPixelsAsync(target, 0, 0, SIZE, SIZE)) as Float32Array;
    target.dispose();
    const rgb = new Float32Array(SIZE * SIZE * 3);
    for (let pixel = 0; pixel < SIZE * SIZE; pixel++) rgb.set(rgba.subarray(pixel * 4, pixel * 4 + 3), pixel * 3);
    return rgb;
}

/** GI only: the lamp hidden for this render alone (no update in between, so GI still has it). */
async function renderGIOnly(context: ThreePageContext, corridor: Corridor): Promise<Float32Array> {
    corridor.light.visible = false;
    const giOnly = await render(context, corridor);
    corridor.light.visible = true;
    return giOnly;
}

/** Mean of the middle square of an rgb picture (`FAR_REGION_SHARE` of its width). */
function farMean(rgb: Float32Array): number {
    const half = Math.round((SIZE * FAR_REGION_SHARE) / 2);
    const first = SIZE / 2 - half;
    const last = SIZE / 2 + half;
    let sum = 0;
    let count = 0;
    for (let y = first; y < last; y++) {
        for (let x = first; x < last; x++) {
            const pixel = (y * SIZE + x) * 3;
            sum += rgb[pixel] + rgb[pixel + 1] + rgb[pixel + 2];
            count += 3;
        }
    }
    return sum / count;
}

/** Largest per-value difference between two pictures. */
function largestDifference(a: Float32Array, b: Float32Array): number {
    let largest = 0;
    for (let index = 0; index < a.length; index++) largest = Math.max(largest, Math.abs(a[index] - b[index]));
    return largest;
}

interface StepResult {
    readonly giRange: string;
    /** Lights the sync sent in the first update after the change. */
    readonly lightsSentNextUpdate: number;
    readonly giFarMean: number;
    readonly giMean: number;
    readonly directFarMean: number;
    readonly directMean: number;
    readonly direct: Float32Array;
}

await runThreePage(async (context) => {
    const { device, data, log } = context;
    const corridor = buildCorridor();
    const { scene, light, camera } = corridor;

    const platform = new GIPlatformImpl(device, { label: 'three giRange corridor' });
    // A little larger than the corridor, so the outer probes sit just outside its walls, as on the Cornell scenes.
    const ddgi = platform.addTechnique(
        new DDGITechnique({ volume: { center: [0, CORRIDOR_HEIGHT / 2, -CORRIDOR_LENGTH / 2], size: [CORRIDOR_WIDTH + 0.4, CORRIDOR_HEIGHT + 0.4, CORRIDOR_LENGTH + 0.4], spacing: 0.5 }, warmUpPasses: 0 }),
    );
    platform.setOutput(ddgi);
    await platform.prepare();
    const warnings: string[] = [];
    const threeGI = new ThreeGI(platform, scene, { budget: { units: 0 }, warn: (message) => warnings.push(message) });
    // As three-neutrality: a frame with no probe updates places the scene, then the mesh trees arrive.
    threeGI.update(camera, 1 / 60);
    await platform.rays.whenBuilt();
    threeGI.update(camera, 1 / 60);
    threeGI.budget = { units: ddgi.field!.grid.probeCount };

    const runStep = async (giRange: number | undefined): Promise<StepResult> => {
        if (giRange === undefined) delete light.userData.giRange;
        else light.userData.giRange = giRange;
        threeGI.update(camera, 1 / 60);
        const lightsSentNextUpdate = threeGI.report.lights;
        // Each step's field starts over, so every step converges the same way from the same start and
        // the steps compare GI's reach, not how fast DDGI's history follows a change (other pages' work).
        ddgi.resetHistory();
        await runSteps(device, FRAMES, () => threeGI.update(camera, 1 / 60));

        const giOnly = await renderGIOnly(context, corridor);
        // Direct only: three's own lighting, the GI light off.
        threeGI.light.intensity = 0;
        const direct = await render(context, corridor);
        threeGI.light.intensity = 1;

        const result: StepResult = {
            giRange: giRange === undefined ? 'unset' : String(giRange),
            lightsSentNextUpdate,
            giFarMean: farMean(giOnly),
            giMean: imageMean(giOnly),
            directFarMean: farMean(direct),
            directMean: imageMean(direct),
            direct,
        };
        log(
            `giRange ${result.giRange}: light sent in the next update ${lightsSentNextUpdate}; GI far mean ${result.giFarMean.toExponential(4)}, whole ${result.giMean.toExponential(4)}; ` +
                `direct far mean ${result.directFarMean.toExponential(4)}, whole ${result.directMean.toExponential(4)}`,
        );
        return result;
    };

    const unset = await runStep(undefined);
    const unlimited = await runStep(Infinity);
    const short = await runStep(SHORT_GI_RANGE);
    const unsetAgain = await runStep(undefined);
    const steps = [unset, unlimited, short, unsetAgain];

    /**
     * A dip and recovery with DDGI's history kept. The field first settles
     * from a reset at GI range `baseRange` (as a step does), so every dip
     * starts from the same kind of field; then `dim` for DIP_FRAMES, then
     * `restore`, and the far mean is read at each of RECOVERY_CHECKPOINTS as
     * a share of what it was before the dip. No reset after the dip: this is
     * how fast DDGI's history follows the change.
     */
    const recoveryAfter = async (label: string, baseRange: number | undefined, dim: () => void, restore: () => void): Promise<Recovery> => {
        if (baseRange === undefined) delete light.userData.giRange;
        else light.userData.giRange = baseRange;
        threeGI.update(camera, 1 / 60);
        ddgi.resetHistory();
        await runSteps(device, FRAMES, () => threeGI.update(camera, 1 / 60));
        const settled = farMean(await renderGIOnly(context, corridor));
        dim();
        await runSteps(device, DIP_FRAMES, () => threeGI.update(camera, 1 / 60));
        const dipped = farMean(await renderGIOnly(context, corridor)) / settled;
        restore();
        const shares: number[] = [];
        let framesRun = 0;
        for (const checkpoint of RECOVERY_CHECKPOINTS) {
            await runSteps(device, checkpoint - framesRun, () => threeGI.update(camera, 1 / 60));
            framesRun = checkpoint;
            shares.push(farMean(await renderGIOnly(context, corridor)) / settled);
        }
        const recoveredAt = RECOVERY_CHECKPOINTS.find((_, index) => shares[index] >= RECOVERED_SHARE) ?? null;
        log(
            `${label}: far mean ${(dipped * 100).toFixed(1)}% of settled after ${DIP_FRAMES} frames dimmed; after restoring, ` +
                RECOVERY_CHECKPOINTS.map((frames, index) => `${frames} frames ${(shares[index] * 100).toFixed(1)}%`).join(', ') +
                `; ${RECOVERED_SHARE * 100}% reached by ${recoveredAt === null ? `none of the checkpoints (over ${RECOVERY_CHECKPOINTS[RECOVERY_CHECKPOINTS.length - 1]} frames)` : `${recoveredAt} frames`}`,
        );
        return { label, settled, dipped, shares, recoveredAt };
    };
    // The light with three's 3 m: its range shrunk, then its intensity to 0, the same dip by two routes.
    const rangeRecovery = await recoveryAfter(
        `range 3 m to ${DIP_GI_RANGE} m and back`,
        undefined,
        () => (light.userData.giRange = DIP_GI_RANGE),
        () => delete light.userData.giRange,
    );
    const intensityRecovery = await recoveryAfter(
        'range 3 m, intensity to 0 and back',
        undefined,
        () => (light.intensity = 0),
        () => (light.intensity = LIGHT_INTENSITY),
    );
    // For comparison: the same intensity dip on the light with no GI range.
    const unrangedRecovery = await recoveryAfter(
        'no range, intensity to 0 and back',
        Infinity,
        () => (light.intensity = 0),
        () => (light.intensity = LIGHT_INTENSITY),
    );
    delete light.userData.giRange;

    const directDifferences = steps.map((step) => largestDifference(step.direct, unset.direct) / unset.directMean);
    const reachGain = unlimited.giFarMean / unset.giFarMean;
    const returned = unsetAgain.giFarMean / unset.giFarMean - 1;
    data.steps = steps.map(({ direct: _direct, ...numbers }) => numbers);
    data.recoveryCheckpoints = RECOVERY_CHECKPOINTS;
    data.rangeRecovery = rangeRecovery;
    data.intensityRecovery = intensityRecovery;
    data.unrangedRecovery = unrangedRecovery;
    data.reachGain = reachGain;
    data.shortAgainstUnset = short.giFarMean / unset.giFarMean;
    data.returnedAgainstFirst = returned;
    data.directLargestDifference = directDifferences;
    data.threeDistance = light.distance;
    data.warnings = warnings;
    log(`GI far mean: Infinity / unset ${reachGain.toFixed(3)} (bar ${REACH_GAIN}); ${SHORT_GI_RANGE} m / unset ${(short.giFarMean / unset.giFarMean).toFixed(3)} (bar ${SHORT_SHARE}); unset again ${(returned * 100).toFixed(2)}% from the first`);
    log(`direct only: largest pixel difference from step 1, as a share of its mean: ${directDifferences.map((value) => value.toExponential(2)).join(', ')}`);

    threeGI.dispose();
    platform.dispose();

    assert(unset.giFarMean > 0, 'the GI-only picture is black on the far wall with giRange unset: the test sees nothing');
    assert(unset.directMean > 0, "three's direct-only picture is black: the test sees nothing");
    assert(reachGain >= REACH_GAIN, `GI's far mean with giRange Infinity is ${reachGain.toFixed(3)} times the unset one, below ${REACH_GAIN}: GI's reach didn't follow giRange`);
    assert(short.giFarMean <= SHORT_SHARE * unset.giFarMean, `with giRange ${SHORT_GI_RANGE} m GI's far mean is ${(short.giFarMean / unset.giFarMean).toFixed(3)} of the unset one, above ${SHORT_SHARE}: GI's reach didn't follow giRange`);
    // After the reach, so a failure names what a host would see first.
    for (const step of steps.slice(1)) {
        assert(step.lightsSentNextUpdate === 1, `giRange ${step.giRange}: the sync sent ${step.lightsSentNextUpdate} lights in the next update, not the changed one`);
    }
    assert(Math.abs(returned) <= RETURN_TOLERANCE, `with giRange unset again GI's far mean is ${(returned * 100).toFixed(2)}% from the first step's (tolerance ${RETURN_TOLERANCE * 100}%)`);
    for (const [index, difference] of directDifferences.entries()) {
        assert(difference <= DIRECT_TOLERANCE, `three's direct light changed with giRange ${steps[index].giRange}: a pixel differs by ${difference.toExponential(2)} of the mean`);
    }
    // Issue #218: the bounce beyond a ranged light's range follows a change in frames, as a light with no range does.
    for (const recovery of [rangeRecovery, intensityRecovery, unrangedRecovery]) {
        assert(
            recovery.dipped <= DIPPED_CEILING,
            `${recovery.label}: the far wall still had ${(recovery.dipped * 100).toFixed(1)}% of its settled GI after ${DIP_FRAMES} frames dimmed (ceiling ${DIPPED_CEILING * 100}%): the probes beyond the light's range kept the old bounce`,
        );
        for (const [index, frames] of RECOVERY_CHECKPOINTS.entries()) {
            if (frames < RECOVERY_BAR_FRAMES) continue;
            assert(
                Math.abs(recovery.shares[index] - 1) <= 1 - RECOVERED_SHARE,
                `${recovery.label}: ${frames} frames after restoring the light the far wall had ${(recovery.shares[index] * 100).toFixed(1)}% of its settled GI (within ${(1 - RECOVERED_SHARE) * 100}% from ${RECOVERY_BAR_FRAMES} frames on): the probes beyond the light's range follow the change slowly`,
            );
        }
    }
    assert(light.distance === THREE_DISTANCE, `three's distance changed to ${light.distance}`);
    assert(warnings.length === 0, `warnings: ${warnings.join(' | ')}`);
}, SIZE);
