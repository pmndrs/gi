/**
 * DV-02 (issue #16), resting probes keep the picture: with `probeResting` on,
 * the light after a change must match a run with it off, within the page's
 * own noise, at the times #212 found it apart (7.7 s and 33 s after the
 * change; 60 s is reported too).
 *
 * Two-room at 64 probes a frame, after the technique's warm-up and
 * STILL_FRAMES still frames (so the field rests when the change comes),
 * DDGI's clock at 1/60 s a frame. The changes:
 * - `lamp-halved`: the lamp's brightness halved (a light change, reported);
 * - `crate-glow`: the blue crate in the dark room starts to glow (a material
 *   change, reported; `ddgi/mark` doesn't mark materials, so the probes take
 *   it in through their updates and the feedback rule);
 * - `crate-glow-hidden`: the same, with the technique's scene changes hidden
 *   (a host that reports nothing; information, it may stay worse);
 * - `crate-moved`: the red crate in the lit room slides 1 m over one second
 *   (geometry, reported every frame of the move).
 *
 * Each change runs three times on a fresh platform: resting off, resting off
 * with the change NOISE_SHIFT_FRAMES later (DDGI's ray directions turn with
 * the frame, so this is the same run with other ray noise: the page's
 * noise), and resting on. At each sample time the test view renders the
 * field's indirect light from two cameras (the dark room and the lit room),
 * and each image is compared with the resting-off run's: the image mean, and
 * the mean of its 8 × 8-pixel blocks' differences relative to the image mean
 * (the block error). #212's measure is reported too: the stored light of the
 * probes nearest the crate, the mean of their relative differences.
 *
 * Judged (scenarios with reported changes, at 7.7 s and 33 s; both cameras):
 * resting on's block error must be at most NOISE_MULTIPLE times the noise
 * run's plus TOLERANCE, and so must its image mean's difference. Each sample
 * also says whether it is within the noise itself (NOISE_FLOOR instead of
 * TOLERANCE): resting leaves a slow drift of bounce light below the settle
 * test's reach, a few tenths of a percent, which the noise run doesn't have
 * (docs/decisions/2026-12-15-ddgi-resting-settle-test.md). The hidden change,
 * the still scene, and the 0 s and 60 s samples are reported only.
 *
 * VITE_RESTING_PICTURE_SCENARIOS picks scenarios (comma-separated; default all).
 * `pnpm test:gpu --filter ddgi-resting-picture --gpu nvidia` (or intel).
 */

import { assert, runGpuTest } from '../../client.ts';
import type { SceneChanges } from '../../../../packages/core/src/platform/contract/scene-copy.ts';
import type { TechniqueFrame } from '../../../../packages/core/src/platform/contract/technique.ts';
import { RESTING_STILL_SECONDS } from '../../../../packages/ddgi/src/settings.ts';
import { createDdgiScene, readProbeData, releaseDeviceOnPageHide, runFrames, TestView, type DdgiScene } from '../ddgi-shared/harness.ts';
import { probeCoordinates, readHistory } from '../ddgi-shared/response.ts';

const env = import.meta.env as Record<string, unknown>;

const SCENE = 'two-room';
const UNITS = 64;
const FRAMES_PER_SECOND = 60;
/** Still frames before the change: the still time, then 10 s, so the field rests at the change. */
const STILL_FRAMES = (RESTING_STILL_SECONDS + 10) * FRAMES_PER_SECOND;
/**
 * Frames after the change's first frame: 0 (just before the change: what resting left of the still
 * scene), #212's 7.7 s (ddgi-resting's watch) and 33 s, and 60 s. Only 7.7 s and 33 s are judged.
 */
const SAMPLE_FRAMES = [0, 460, 1960, 3600] as const;
const JUDGED_SAMPLE_FRAMES: readonly number[] = [460, 1960];
/** The probes listed a frame are averaged over this many frames before each sample (the saving). */
const LISTED_WINDOW_FRAMES = 120;
/** The noise run's change comes this many frames later: other ray directions, the same scene. */
const NOISE_SHIFT_FRAMES = 7;
/** Within the noise: at most this many times the noise run's difference, plus the floor (the image's share). */
const NOISE_MULTIPLE = 2;
const NOISE_FLOOR = 0.002;
/** The page's bar: what resting may add to the noise run's difference (#212 measured 5-8% before the settle test). */
const TOLERANCE = 0.01;
const WIDTH = 160;
const HEIGHT = 96;
const BLOCK = 8;
const CAMERAS = ['dark-room-leak-view', 'lit-room'] as const;

/** The crates (scenes/src/procedural/two-rooms.ts). */
const GLOW_MATERIAL = 'crate-blue';
const CRATE_CENTRE: readonly [number, number, number] = [6.4, 0.4, 2.6];
const CRATE_HALF_EXTENT = 0.55;
const GLOW: readonly [number, number, number] = [3, 3, 3];
const MOVED_INSTANCE = 'crate-red';
/** The red crate slides this far along x and z over MOVE_FRAMES frames. */
const MOVE: readonly [number, number] = [-0.6, -0.8];
const MOVE_FRAMES = 60;

type ScenarioName = 'lamp-halved' | 'crate-glow' | 'crate-glow-hidden' | 'crate-moved' | 'still';
const ALL_SCENARIOS: readonly ScenarioName[] = ['lamp-halved', 'crate-glow', 'crate-glow-hidden', 'crate-moved', 'still'];
const SCENARIOS = env.VITE_RESTING_PICTURE_SCENARIOS ? (String(env.VITE_RESTING_PICTURE_SCENARIOS).split(',') as ScenarioName[]) : ALL_SCENARIOS;
const JUDGED: ReadonlySet<ScenarioName> = new Set(['lamp-halved', 'crate-glow', 'crate-moved']);

type Mode = 'off' | 'noise' | 'on';

const NO_CHANGES: SceneChanges = { regions: [], global: [], receivers: [], lights: [], lightsOverflowed: false };

async function warmUp(scene: DdgiScene): Promise<void> {
    let steps = 0;
    while (scene.ddgi.warmingUp) {
        await runFrames(scene.platform.device, scene.platform, 1, 0);
        steps++;
        assert(steps < 10_000, 'the warm-up did not end');
    }
}

/** Hides the scene's changes from the technique while `hidden.on` (a host that reports nothing). */
function hideChanges(scene: DdgiScene): { on: boolean } {
    const hidden = { on: false };
    const technique = scene.ddgi;
    const encode = technique.encode.bind(technique);
    technique.encode = (encoder: GPUCommandEncoder, frame: TechniqueFrame) => encode(encoder, hidden.on ? { ...frame, changes: NO_CHANGES } : frame);
    return hidden;
}

/** What one run saw at one sample time. */
interface Sample {
    readonly frame: number;
    /** Per camera: the indirect image (rgb). */
    readonly images: Float32Array[];
    /** The stored mean (average of r, g, b) of the probes nearest the crate. */
    readonly nearest: number[];
    /** Probes listed a frame over the LISTED_WINDOW_FRAMES before the sample, and resting at it. */
    readonly listed: number;
    readonly resting: number;
}

interface Run {
    readonly samples: Sample[];
    /** Mean probes listed a frame over the watch, and resting at its end. */
    readonly listedMean: number;
    readonly restingAtEnd: number;
    readonly restingAtChange: number;
}

async function run(device: GPUDevice, scenario: ScenarioName, mode: Mode): Promise<Run> {
    const scene = await createDdgiScene(device, SCENE, { warmUpPasses: 16, probeResting: mode === 'on' }, { gpuTiming: true });
    const hidden = hideChanges(scene);
    const field = scene.ddgi.field;
    assert(field, 'no field');
    await warmUp(scene);
    await runFrames(device, scene.platform, STILL_FRAMES + (mode === 'noise' ? NOISE_SHIFT_FRAMES : 0), UNITS);
    const restingAtChange = scene.ddgi.counters['probes resting'] ?? 0;
    const grid = field.grid;
    const probeData = await readProbeData(device, field);
    const nearest: number[] = [];
    for (let probe = 0; probe < grid.probeCount; probe++) {
        const position = probeCoordinates(probe, grid.counts).map((value, axis) => grid.origin[axis] + value * grid.spacing[axis]);
        const outside = position.map((value, axis) => Math.max(0, Math.abs(value - CRATE_CENTRE[axis]) - CRATE_HALF_EXTENT));
        if (Math.hypot(...outside) <= Math.min(...grid.spacing) && probeData[probe].state === 0) nearest.push(probe);
    }
    const view = await TestView.create(device, scene.platform);
    const cameras = CAMERAS.map((name) => {
        const camera = scene.manifest.cameras.find((entry) => entry.name === name);
        assert(camera, `${SCENE} has no camera ${name}`);
        return camera;
    });

    // The change, in its first frame (a move goes on for MOVE_FRAMES frames, one transform a frame).
    hidden.on = scenario === 'crate-glow-hidden';
    let moveFrame: ((frame: number) => void) | null = null;
    if (scenario === 'still') {
        // Nothing changes: the samples show what resting does to a still scene, and what it saves.
    } else if (scenario === 'lamp-halved') {
        scene.platform.scene.updateLight(scene.lights[0], { intensity: scene.manifest.lights[0].intensity * 0.5 });
    } else if (scenario === 'crate-glow' || scenario === 'crate-glow-hidden') {
        const material = scene.materials[scene.data.materials.findIndex((entry) => entry.name === GLOW_MATERIAL)];
        assert(material, `${SCENE} has no material ${GLOW_MATERIAL}`);
        scene.platform.scene.updateMaterial(material, { emissive: [...GLOW] });
    } else {
        const handle = scene.instances.get(MOVED_INSTANCE);
        assert(handle !== undefined, `${SCENE} has no instance ${MOVED_INSTANCE}`);
        const start = scene.data.instances.find((instance) => instance.name === MOVED_INSTANCE)!.transform;
        moveFrame = (frame: number) => {
            const share = Math.min(1, frame / MOVE_FRAMES);
            const matrix = Float32Array.from(start);
            matrix[12] += MOVE[0] * share;
            matrix[14] += MOVE[1] * share;
            scene.platform.scene.setTransforms(Uint32Array.of(handle), matrix);
        };
        moveFrame(1);
    }

    const samples: Sample[] = [];
    const listedByFrame: number[] = [];
    let listedSum = 0;
    let frame = 0;
    for (const sampleFrame of SAMPLE_FRAMES) {
        while (frame < sampleFrame) {
            if (moveFrame && frame > 0 && frame < MOVE_FRAMES) moveFrame(frame + 1);
            await runFrames(device, scene.platform, 1, UNITS);
            const listed = scene.ddgi.counters['probes listed'] ?? 0;
            listedByFrame.push(listed);
            listedSum += listed;
            frame++;
        }
        const images: Float32Array[] = [];
        for (const camera of cameras) images.push((await view.render(field, camera, WIDTH, HEIGHT)).indirect);
        const history = await readHistory(device, field);
        samples.push({
            frame: sampleFrame,
            images,
            nearest: nearest.map((probe) => (history[probe].mean[0] + history[probe].mean[1] + history[probe].mean[2]) / 3),
            listed: mean(listedByFrame.slice(-LISTED_WINDOW_FRAMES)),
            resting: scene.ddgi.counters['probes resting'] ?? 0,
        });
    }
    const restingAtEnd = scene.ddgi.counters['probes resting'] ?? 0;
    scene.platform.dispose();
    return { samples, listedMean: listedSum / frame, restingAtEnd, restingAtChange };
}

function mean(values: ArrayLike<number>): number {
    let sum = 0;
    for (let index = 0; index < values.length; index++) sum += values[index];
    return values.length > 0 ? sum / values.length : 0;
}

/** Block means of an rgb image (the plain average of the block's values). */
function blockMeans(image: Float32Array): number[] {
    const blocks: number[] = [];
    for (let blockY = 0; blockY < HEIGHT / BLOCK; blockY++) {
        for (let blockX = 0; blockX < WIDTH / BLOCK; blockX++) {
            let sum = 0;
            for (let y = 0; y < BLOCK; y++) {
                for (let x = 0; x < BLOCK; x++) {
                    const pixel = (blockY * BLOCK + y) * WIDTH + blockX * BLOCK + x;
                    sum += image[pixel * 3] + image[pixel * 3 + 1] + image[pixel * 3 + 2];
                }
            }
            blocks.push(sum / (BLOCK * BLOCK * 3));
        }
    }
    return blocks;
}

/** How far `test` is from `reference`: the image mean's relative difference (signed) and the block error. */
function compareImages(test: Float32Array, reference: Float32Array): { meanDifference: number; blockError: number } {
    const referenceMean = mean(reference);
    const testBlocks = blockMeans(test);
    const referenceBlocks = blockMeans(reference);
    const blockError = mean(testBlocks.map((value, index) => Math.abs(value - referenceBlocks[index]))) / Math.max(referenceMean, 1e-9);
    return { meanDifference: mean(test) / Math.max(referenceMean, 1e-9) - 1, blockError };
}

/** #212's measure: the mean of the nearest probes' relative differences (signed). */
function nearestDifference(test: readonly number[], reference: readonly number[]): number {
    return mean(test.map((value, index) => value / Math.max(reference[index], 1e-6) - 1));
}

const percent = (value: number, digits = 2) => `${(value * 100).toFixed(digits)}%`;

/**
 * A development trace (VITE_RESTING_PICTURE_TRACE=1, resting off, the scenarios picked): every
 * TRACE_STEP frames from TRACE_BEFORE before the change to the last sample, each room-B probe's
 * stored brightness, noise word and history length. Returned as the page's data, nothing judged.
 */
const TRACE = env.VITE_RESTING_PICTURE_TRACE === '1';
const TRACE_STEP = 30;
const TRACE_BEFORE = 1800;

async function trace(device: GPUDevice, scenario: ScenarioName): Promise<Record<string, unknown>> {
    const scene = await createDdgiScene(device, SCENE, { warmUpPasses: 16, probeResting: false }, { gpuTiming: true });
    const hidden = hideChanges(scene);
    const field = scene.ddgi.field;
    assert(field, 'no field');
    await warmUp(scene);
    await runFrames(device, scene.platform, STILL_FRAMES - TRACE_BEFORE, UNITS);
    const grid = field.grid;
    const probeData = await readProbeData(device, field);
    const probes: number[] = [];
    for (let probe = 0; probe < grid.probeCount; probe++) {
        const x = grid.origin[0] + probeCoordinates(probe, grid.counts)[0] * grid.spacing[0];
        if (x > 4.3 && probeData[probe].state === 0) probes.push(probe);
    }
    const brightness: number[][] = probes.map(() => []);
    const noise: number[][] = probes.map(() => []);
    const samples: number[][] = probes.map(() => []);
    const record = async () => {
        const history = await readHistory(device, field);
        probes.forEach((probe, index) => {
            brightness[index].push(Number(((history[probe].mean[0] + history[probe].mean[1] + history[probe].mean[2]) / 3).toPrecision(5)));
            noise[index].push(Number(history[probe].noise.toPrecision(3)));
            samples[index].push(Number(history[probe].samples.toPrecision(3)));
        });
    };
    for (let frame = -TRACE_BEFORE; frame < 0; frame += TRACE_STEP) {
        await record();
        await runFrames(device, scene.platform, TRACE_STEP, UNITS);
    }
    hidden.on = scenario === 'crate-glow-hidden';
    if (scenario === 'lamp-halved') scene.platform.scene.updateLight(scene.lights[0], { intensity: scene.manifest.lights[0].intensity * 0.5 });
    else {
        const material = scene.materials[scene.data.materials.findIndex((entry) => entry.name === GLOW_MATERIAL)];
        scene.platform.scene.updateMaterial(material, { emissive: [...GLOW] });
    }
    for (let frame = 0; frame <= SAMPLE_FRAMES[SAMPLE_FRAMES.length - 1]; frame += TRACE_STEP) {
        await record();
        await runFrames(device, scene.platform, TRACE_STEP, UNITS);
    }
    scene.platform.dispose();
    return { probes, step: TRACE_STEP, before: TRACE_BEFORE, brightness, noise, samples };
}

await runGpuTest(
    async ({ device, log: logLine }) => {
        releaseDeviceOnPageHide(device);
        if (TRACE) {
            const traces: Record<string, unknown> = {};
            for (const scenario of SCENARIOS) traces[scenario] = await trace(device, scenario);
            return traces;
        }
        const log = (line: string): void => {
            logLine(line);
            console.log(line);
        };
        const failures: string[] = [];
        const results: Record<string, unknown> = { scene: SCENE, units: UNITS, sampleFrames: SAMPLE_FRAMES, noiseMultiple: NOISE_MULTIPLE, noiseFloor: NOISE_FLOOR, tolerance: TOLERANCE };
        for (const scenario of SCENARIOS) {
            const off = await run(device, scenario, 'off');
            const noise = await run(device, scenario, 'noise');
            const on = await run(device, scenario, 'on');
            const rows: Record<string, unknown>[] = [];
            log(
                `${scenario}: probes listed a frame over the watch off ${off.listedMean.toFixed(1)}, on ${on.listedMean.toFixed(1)}; ` +
                    `resting at the change ${on.restingAtChange}, at the end ${on.restingAtEnd}`,
            );
            for (const [sampleIndex, sampleFrame] of SAMPLE_FRAMES.entries()) {
                const judged = JUDGED.has(scenario) && JUDGED_SAMPLE_FRAMES.includes(sampleFrame);
                const onSample = on.samples[sampleIndex];
                if (sampleFrame > 0) log(`  ${(sampleFrame / FRAMES_PER_SECOND).toFixed(1)} s: resting on lists ${onSample.listed.toFixed(1)} probes a frame (batch ${UNITS}), ${onSample.resting} resting`);
                const nearestOn = nearestDifference(on.samples[sampleIndex].nearest, off.samples[sampleIndex].nearest);
                const nearestNoise = nearestDifference(noise.samples[sampleIndex].nearest, off.samples[sampleIndex].nearest);
                for (const [cameraIndex, cameraName] of CAMERAS.entries()) {
                    const reference = off.samples[sampleIndex].images[cameraIndex];
                    const restingOn = compareImages(on.samples[sampleIndex].images[cameraIndex], reference);
                    const noiseRun = compareImages(noise.samples[sampleIndex].images[cameraIndex], reference);
                    const withinBars = (floor: number) =>
                        restingOn.blockError <= NOISE_MULTIPLE * noiseRun.blockError + floor && Math.abs(restingOn.meanDifference) <= NOISE_MULTIPLE * Math.abs(noiseRun.meanDifference) + floor;
                    const within = withinBars(NOISE_FLOOR);
                    const passes = withinBars(TOLERANCE);
                    const blockBar = NOISE_MULTIPLE * noiseRun.blockError + TOLERANCE;
                    const meanBar = NOISE_MULTIPLE * Math.abs(noiseRun.meanDifference) + TOLERANCE;
                    rows.push({ frame: sampleFrame, camera: cameraName, judged, within, passes, on: restingOn, noise: noiseRun, blockBar, meanBar, nearestOn, nearestNoise });
                    log(
                        `  ${(sampleFrame / FRAMES_PER_SECOND).toFixed(1)} s, ${cameraName}: resting on mean ${percent(restingOn.meanDifference)}, blocks ${percent(restingOn.blockError)}; ` +
                            `noise mean ${percent(noiseRun.meanDifference)}, blocks ${percent(noiseRun.blockError)}; ` +
                            `nearest probes on ${percent(nearestOn)}, noise ${percent(nearestNoise)}; ${within ? 'within the noise' : 'outside the noise'}${judged ? (passes ? ', passes' : ', FAILS the page') : ''}`,
                    );
                    if (judged && !passes) {
                        failures.push(
                            `${scenario} at ${(sampleFrame / FRAMES_PER_SECOND).toFixed(1)} s (${cameraName}): resting on is ${percent(restingOn.meanDifference)} in mean and ${percent(restingOn.blockError)} in blocks from resting off ` +
                                `(bars ${percent(meanBar)} and ${percent(blockBar)})`,
                        );
                    }
                }
            }
            const listedAtSamples = on.samples.map((sample) => ({ frame: sample.frame, listed: sample.listed, resting: sample.resting }));
            results[scenario] = { listedOff: off.listedMean, listedOn: on.listedMean, restingAtChange: on.restingAtChange, restingAtEnd: on.restingAtEnd, listedAtSamples, rows };
        }
        assert(failures.length === 0, failures.join('; '));
        return results;
    },
    { optionalFeatures: ['texture-formats-tier1', 'subgroups', 'timestamp-query'] },
);
