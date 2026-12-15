/**
 * Issue #15: the saved bake's start-up win on a big scene. On two-room the
 * `08-saved-bake` example started from its bake in 0.5-2.2 s against
 * 0.6-2.6 s warming up (M5 Pro, PROGRESS 2026-11-10): two-room warms up in
 * a moment, so there was nothing to win. Sponza's warm-up is about 2 s on
 * the RTX (16 passes over 19,425 probes), which a bake skips.
 *
 * The scene is the viewer's (`loadScene`, as `ddgi-batch-cost` loads it),
 * loaded once and drawn once without GI. Then three starts on it, each a
 * fresh `DDGIVolume` over the manifest's probe box started as the example
 * starts it (`volume.start(renderer, scene, { bake })`), with one change:
 * no budget calibration inside `start` (`warmUp: { calibrate: false }`).
 * The calibration runs after the warm-up or the bake's first frame and is
 * the same work either way (about 2 s on Sponza, `ddgi-batch-cost`), it
 * doesn't change the field, and three of them would put about 6 s more of
 * full GPU load in the run, which this laptop doesn't hold without
 * throttling. `VITE_BAKE_CALIBRATE=1` puts it back (then `calibration_ms`
 * is its time, and `start_resolved_ms` includes it):
 *
 * 1. **warm-up, cold compile**: the first start in the browser, so every
 *    kernel compiles cold (a fresh browser profile each run; the driver's
 *    own shader cache may be warm, see the file's issue #15 entry). Then
 *    `saveBake()`.
 * 2. **bake**: from the bake saved in 1. Its kernels compile warm (the
 *    browser has them since 1).
 * 3. **warm-up, warm compile**: as 1, with the kernels warm like 2's, so
 *    2 against 3 is the bake's win with everything else equal.
 *
 * Per start, from `start` being called (the hand-off, where SPEC's start-up
 * clock starts; DECISIONS 2026-11-05): `prepare` done (kernels compiled,
 * the scene copied in alongside them), the trees built, **GI ready** (the
 * warm-up's last pass, or the frame that places the trees under the loaded
 * bake, finished on the GPU: from here the field is converged), `start`
 * resolved, and the **first frame drawn with GI** (three's materials
 * compiled for the GI light, then a frame drawn and finished). From the load: the file load plus those (the files are
 * loaded once; a page opening from its bake would load them too).
 * Kernel compiles are timed by label, as `ddgi-batch-cost` does.
 *
 * Checks: the bake loads as fresh (not stale), no warm-up pass runs after
 * it, and its GI is ready sooner than start 3's. Reported, not judged: the
 * 2 s start-up target (SPEC "Startup", to the first frame drawn with GI;
 * Sponza's start-up is a known miss, DECISIONS 2026-11-06), the probes'
 * mean irradiance at the save and after the bake's start, and an estimate
 * of a bake start with a cold compile (start 2 plus start 1's extra compile
 * time over start 3's).
 *
 * `VITE_BAKE_SCENE=two-room` (any manifest id) picks another scene.
 *
 * Manual, under the bench lock (`--cpu-timed`: the stages are wall time):
 *   node tools/reference/bench-lock.ts run --cpu-timed --cool-below 60 --what "saved bake start-up" -- node tools/gpu/run.ts --gpu nvidia --filter ddgi-saved-bake-startup --json <file>
 * and turn the JSON into rows with tools/gpu/flatten-to-csv.ts
 * (`--page ddgi-saved-bake-startup --prefix issue15/bake_startup --scene sponza`).
 */

import { PerspectiveCamera, type Lighting, type Scene } from 'three/webgpu';
import { exportIrradianceSH, PROBE_STATE, type DDGITechnique } from '@pmndrs/gi/ddgi';
import { DDGIVolume } from '@pmndrs/gi/three';
import type { EnvironmentDescriptor } from '../../../../packages/core/src/platform/contract/scene.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { loadScene } from '../../../../apps/viewer/src/scene/load-scene.ts';
import { sceneLighting } from '../../../../apps/viewer/src/render/scene-lighting.ts';
import type { SceneManifest } from '../../../../scenes/src/manifest.ts';
import { platformSkyEnvironment } from '../../../../scenes/src/sky/sky-image.ts';
import { assert } from '../../client.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';

const env = import.meta.env as Record<string, string | undefined>;
const SCENE = env.VITE_BAKE_SCENE ?? 'sponza';
/** Whether `start` runs its budget calibration (file comment). */
const CALIBRATE = env.VITE_BAKE_CALIBRATE === '1';
/** SPEC's start-up target: from the hand-off to the first frame drawn with GI, cold compile. */
const STARTUP_TARGET_MS = 2000;
const WIDTH = 1280;
const HEIGHT = 720;

/** GI rays read the manifest's environment, as `ddgi-batch-cost` gives it. */
function environmentFor(manifest: SceneManifest): EnvironmentDescriptor {
    const environment = manifest.environment;
    switch (environment.type) {
        case 'none':
            return { type: 'none' };
        case 'color':
            return { type: 'color', color: environment.color, intensity: environment.intensity };
        case 'procedural':
            return platformSkyEnvironment(manifest);
    }
}

/**
 * How long each compute pipeline took to compile, by label (the platform's
 * label starts it, so each start's are told apart): from the
 * `createComputePipelineAsync` call until it settled. Pipelines made
 * together compile side by side, so these overlap; the longest bounds a
 * `prepare`.
 */
const pipelineCompileMs = new Map<string, number>();

function timePipelineCompiles(device: GPUDevice): void {
    const original = device.createComputePipelineAsync.bind(device);
    device.createComputePipelineAsync = async (descriptor: GPUComputePipelineDescriptor) => {
        const startedAt = performance.now();
        try {
            return await original(descriptor);
        } finally {
            const label = descriptor.label ?? '(no label)';
            pipelineCompileMs.set(label, Math.max(pipelineCompileMs.get(label) ?? 0, performance.now() - startedAt));
        }
    };
}

/** Rec. 709 luminance. */
function luminance(red: number, green: number, blue: number): number {
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
}

/** The active probes' mean irradiance (luminance of the SH constant term, as the examples' stats line reads it). */
async function meanIrradiance(technique: DDGITechnique): Promise<number> {
    const exported = await exportIrradianceSH(technique, { fillInactiveProbes: false });
    const floatsPerProbe = exported.coefficients.length / exported.probeStates.length;
    let sum = 0;
    let active = 0;
    for (let probe = 0; probe < exported.probeStates.length; probe++) {
        if (exported.probeStates[probe] !== PROBE_STATE.active) continue;
        const first = probe * floatsPerProbe;
        // π × Y₀₀: the mean over directions of the irradiance from L2 SH, per unit of the constant term.
        sum += luminance(exported.coefficients[first], exported.coefficients[first + 1], exported.coefficients[first + 2]) * Math.PI * 0.282095;
        active++;
    }
    return active > 0 ? sum / active : 0;
}

const round = (value: number, digits = 1) => Number(value.toFixed(digits));

interface StartTimes {
    /** From `start` being called, wall ms. */
    readonly prepare_ms: number;
    readonly trees_ms: number;
    readonly gi_ready_ms: number;
    readonly start_resolved_ms: number;
    readonly first_gi_shown_ms: number;
    /** Parts: the calibration inside `start` (about 0 without it), three's compile for the GI light, the draw. */
    readonly calibration_ms: number;
    readonly three_gi_compile_ms: number;
    readonly first_gi_draw_ms: number;
    /** The longest compute pipeline compile of this start, and how many it made. */
    readonly longest_kernel_compile_ms: number;
    readonly kernels_compiled: number;
    readonly warm_up_passes: number;
    readonly loaded_bake: boolean;
    readonly bake_stale: boolean;
}

await runThreePage(
    async ({ device, renderer, data, log: logLine }) => {
        const log = (line: string): void => {
            logLine(line);
            console.log(line);
        };
        assert(device.features.has('timestamp-query'), 'the start-up calibration needs the timestamp-query feature');
        timePipelineCompiles(device);
        data.userAgent = navigator.userAgent;
        data.browserVersion = await fullBrowserVersion();
        data.scene = SCENE;
        data.calibrated_in_start = CALIBRATE;
        const manifest = loadAllManifests().find((candidate) => candidate.id === SCENE);
        assert(manifest, `no manifest '${SCENE}'`);

        // The scene, loaded once and drawn without GI, as the viewer shows it while GI starts.
        const loadStartedAt = performance.now();
        const loaded = await loadScene(manifest, () => {});
        const bookmark = manifest.cameras[0];
        const camera = new PerspectiveCamera(bookmark.fovYDeg, WIDTH / HEIGHT, 0.05, loaded.diagonal * 2);
        camera.position.set(...bookmark.position);
        camera.lookAt(...bookmark.target);
        camera.updateMatrixWorld();
        const defaultLighting: Lighting = renderer.lighting;
        renderer.lighting = sceneLighting(loaded.directLights, defaultLighting);
        const scene: Scene = loaded.scene;
        await renderer.compileAsync(scene, camera);
        renderer.render(scene, camera);
        await device.queue.onSubmittedWorkDone();
        const filesMs = performance.now() - loadStartedAt;
        data.files_ms = round(filesMs);
        log(`${SCENE}: files loaded and drawn without GI in ${round(filesMs)} ms`);

        const volumeSettings = { center: manifest.volume.center, size: manifest.volume.size, spacing: manifest.volume.probeSpacing };
        const environment = environmentFor(manifest);

        /** One `volume.start` on the loaded scene, timed by stage (file comment). The volume is left running. */
        const startOnce = async (label: string, bake: Uint8Array | undefined): Promise<{ volume: DDGIVolume; technique: DDGITechnique; times: StartTimes }> => {
            const volume = DDGIVolume.fromSettings(volumeSettings);
            scene.add(volume);
            const platformLabel = `bake startup ${label}`;
            // Filled from `start`'s callbacks while it runs.
            const stamps: { technique: DDGITechnique | null; preparedAt: number; treesAt: number; giReadyAt: number; giReadyPending: boolean } = {
                technique: null,
                preparedAt: NaN,
                treesAt: NaN,
                giReadyAt: NaN,
                giReadyPending: false,
            };
            const startedAt = performance.now();
            await volume.start(renderer, scene, {
                bake,
                warmUp: { calibrate: CALIBRATE },
                environment,
                camera,
                label: platformLabel,
                warn: () => {},
                onCreated: (started) => {
                    stamps.preparedAt = performance.now();
                    stamps.technique = started.technique;
                    void started.platform.whenTreesBuilt().then(() => {
                        stamps.treesAt = performance.now();
                    });
                    // GI is ready at the first frame after which the technique isn't warming up (its last
                    // warm-up pass, or the frame that places the trees under a loaded bake), once the GPU has
                    // finished it. `start` owns the frames, so its update is watched, not changed.
                    const threeGI = started.threeGI;
                    const update = threeGI.update.bind(threeGI);
                    threeGI.update = (...args: Parameters<typeof threeGI.update>) => {
                        update(...args);
                        if (!stamps.giReadyPending && !started.technique.warmingUp) {
                            stamps.giReadyPending = true;
                            void device.queue.onSubmittedWorkDone().then(() => {
                                stamps.giReadyAt = performance.now();
                            });
                        }
                    };
                },
            });
            const resolvedAt = performance.now();
            const ddgi = stamps.technique;
            assert(ddgi, `${label}: onCreated never ran`);
            const { preparedAt, treesAt, giReadyAt } = stamps;
            // The first frame drawn with GI: three's materials compiled for the GI light, then a frame.
            await renderer.compileAsync(scene, camera);
            const compiledAt = performance.now();
            renderer.render(scene, camera);
            await device.queue.onSubmittedWorkDone();
            const shownAt = performance.now();
            const compiles = [...pipelineCompileMs].filter(([name]) => name.startsWith(platformLabel));
            const loadedBake = volume.loadedBake;
            const times: StartTimes = {
                prepare_ms: round(preparedAt - startedAt),
                trees_ms: round(treesAt - startedAt),
                gi_ready_ms: round(giReadyAt - startedAt),
                start_resolved_ms: round(resolvedAt - startedAt),
                first_gi_shown_ms: round(shownAt - startedAt),
                calibration_ms: round(resolvedAt - giReadyAt),
                three_gi_compile_ms: round(compiledAt - resolvedAt),
                first_gi_draw_ms: round(shownAt - compiledAt),
                longest_kernel_compile_ms: round(Math.max(0, ...compiles.map(([, ms]) => ms))),
                kernels_compiled: compiles.length,
                warm_up_passes: ddgi.counters['warm-up passes'] ?? NaN,
                loaded_bake: loadedBake !== null,
                bake_stale: loadedBake?.stale ?? false,
            };
            log(
                `${label}: prepare ${times.prepare_ms} ms (longest kernel compile ${times.longest_kernel_compile_ms} of ${times.kernels_compiled}), trees ${times.trees_ms}, GI ready ${times.gi_ready_ms}, ` +
                    `start resolved ${times.start_resolved_ms} (calibration ${times.calibration_ms}), first frame with GI ${times.first_gi_shown_ms} (three's GI compile ${times.three_gi_compile_ms}, draw ${times.first_gi_draw_ms}); ` +
                    `warm-up passes ${times.warm_up_passes}${times.loaded_bake ? `, bake stale ${times.bake_stale}` : ''}`,
            );
            return { volume, technique: ddgi, times };
        };

        const stop = async (volume: DDGIVolume): Promise<void> => {
            volume.dispose();
            scene.remove(volume);
            await device.queue.onSubmittedWorkDone();
        };

        /** A start's times with the file load added: what a page opening on this scene would see. */
        const withLoad = (times: StartTimes) => ({
            ...times,
            gi_ready_from_load_ms: round(filesMs + times.gi_ready_ms),
            first_gi_shown_from_load_ms: round(filesMs + times.first_gi_shown_ms),
            meets_startup_target: times.first_gi_shown_ms <= STARTUP_TARGET_MS,
        });

        // 1. Warm-up, cold compile; then the bake.
        const cold = await startOnce('warm-up cold', undefined);
        // Read while the field exists: `dispose` below frees it.
        const probes = cold.technique.field?.grid.probeCount ?? 0;
        const meanAtSave = await meanIrradiance(cold.technique);
        const saveStartedAt = performance.now();
        const bytes = await cold.volume.saveBake();
        const saveMs = performance.now() - saveStartedAt;
        await stop(cold.volume);
        log(`saved the bake: ${(bytes.byteLength / 2 ** 20).toFixed(1)} MiB in ${round(saveMs)} ms; mean irradiance ${meanAtSave.toPrecision(5)}`);

        // 2. From the bake.
        const baked = await startOnce('bake', bytes);
        const meanAfterBake = await meanIrradiance(baked.technique);
        await stop(baked.volume);

        // 3. Warm-up, warm compile.
        const warm = await startOnce('warm-up warm', undefined);
        await stop(warm.volume);

        // A bake start with a cold compile, estimated: the bake's start plus what the cold compile added to start 1 over start 3.
        const coldExtraMs = cold.times.prepare_ms - warm.times.prepare_ms + (cold.times.three_gi_compile_ms - warm.times.three_gi_compile_ms);
        const bakeColdEstimate = {
            gi_ready_ms: round(baked.times.gi_ready_ms + coldExtraMs),
            first_gi_shown_ms: round(baked.times.first_gi_shown_ms + coldExtraMs),
        };
        const win = {
            gi_ready_saved_ms: round(warm.times.gi_ready_ms - baked.times.gi_ready_ms),
            first_gi_shown_saved_ms: round(warm.times.first_gi_shown_ms - baked.times.first_gi_shown_ms),
            gi_ready_ratio: round(baked.times.gi_ready_ms / warm.times.gi_ready_ms, 3),
        };
        Object.assign(data, {
            probes,
            bake_mib: round(bytes.byteLength / 2 ** 20, 2),
            save_ms: round(saveMs),
            startup_target_ms: STARTUP_TARGET_MS,
            warm_up_cold: withLoad(cold.times),
            bake: withLoad(baked.times),
            warm_up_warm: withLoad(warm.times),
            bake_cold_estimate: { ...bakeColdEstimate, meets_startup_target: bakeColdEstimate.first_gi_shown_ms <= STARTUP_TARGET_MS },
            bake_win: win,
            mean_irradiance_at_save: meanAtSave,
            mean_irradiance_after_bake_start: meanAfterBake,
            mean_irradiance_change: round(meanAfterBake / meanAtSave - 1, 4),
        });
        log(
            `${SCENE}, ${probes} probes: GI ready from the bake ${baked.times.gi_ready_ms} ms against ${warm.times.gi_ready_ms} warming up (same warm compile; ${win.gi_ready_saved_ms} ms saved), ` +
                `first frame with GI ${baked.times.first_gi_shown_ms} against ${warm.times.first_gi_shown_ms}; cold compile: warm-up ${cold.times.first_gi_shown_ms}, bake about ${bakeColdEstimate.first_gi_shown_ms} (estimate) ` +
                `against the ${STARTUP_TARGET_MS} ms target; mean irradiance after the bake's start ${((meanAfterBake / meanAtSave - 1) * 100).toFixed(2)}% from the save`,
        );

        const failures: string[] = [];
        if (!baked.times.loaded_bake) failures.push('the bake start loaded no bake');
        if (baked.times.bake_stale) failures.push('the same scene loaded its own bake as stale');
        if (baked.times.warm_up_passes !== 0) failures.push(`a warm-up ran after the bake (${baked.times.warm_up_passes} passes)`);
        if (!(baked.times.gi_ready_ms < warm.times.gi_ready_ms)) failures.push(`GI from the bake was ready at ${baked.times.gi_ready_ms} ms, not sooner than warming up (${warm.times.gi_ready_ms} ms)`);
        assert(failures.length === 0, failures.join('; '));
    },
    { width: WIDTH, height: HEIGHT },
);
