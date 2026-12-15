/**
 * Issue #192's owed timing: X3's frame on its web copy of Sponza, so builds
 * of the copy (draw counts, triangle counts, attribute formats) can be
 * compared. X3 itself can't be timed: it is paced by the display and its
 * stats line times only GI's passes.
 *
 * The page rebuilds X3's frame from X3's own code: its renderer settings
 * (1280 × 720, the most pixels X3 draws; no multisampling; shadows; ACES), its
 * Sponza and lighting (`loadSponza` in place.ts, so the copy, sun, sky,
 * exposure and the two views are X3's), and its default technique, a
 * `DDGIVolume` over the manifest's probe box with GI per fragment, updated
 * inside three's render. Two things differ from X3, both to make copies
 * comparable: no balls (they're random), and a fixed probe budget
 * (BUDGET_UNITS a frame, the figure X3's cache variants use) instead of the
 * calibrated 2 ms, so GI does the same work whatever the copy. GI starts
 * without its warm-up: the budget is fixed, and a warm-up is seconds of full
 * GPU load that would heat the card before the timed frames.
 *
 * Which copy: `VITE_X3_SPONZA_COPY`, a folder holding `sponza-main.glb` and
 * `sponza-curtains.glb` (an absolute path, served through vite's `/@fs/`),
 * or unset for the repo's own (examples/public/assets/sponza). Run one copy
 * per page run, so each gets a fresh browser and GPU, and interleave the
 * copies in a hold.
 *
 * Per view (X3's two), WARM_FRAMES frames and then TIMED_FRAMES timed ones,
 * through three's animation loop as X3 draws (so shadow maps and frame-type
 * nodes advance as they do there). A frame is drawn only once the GPU has
 * finished the one before, so frames never queue behind each other:
 * - `cpu_ms`: the main thread inside `renderer.render` (three's encoding of
 *   the draws, GI's update and the submits);
 * - `three_gpu_ms`: three's own render passes (the scene and its shadow
 *   map), by three's timestamp queries: where draw counts and triangles show;
 * - `frame_gpu_ms`: submit to `onSubmittedWorkDone`, wall ms: the whole
 *   frame's GPU work, GI's passes included.
 * Medians and 95th percentiles. Also the draw calls and triangles three
 * counted in the last frame, and the copy's bytes and load time.
 *
 * Manual (needs a built copy; the repo's is in git). Run it under the bench
 * lock, VALID holds only (bench/results/README.md, `x3frame/...`):
 *   node tools/reference/bench-lock.ts run --what "x3 frame time" -- pnpm test:gpu --gpu nvidia --filter x3-frame-time --json <file>
 */

import * as THREE from 'three/webgpu';
import { DDGIVolume } from '@pmndrs/gi/three';
import { loadSponza } from '../../../../examples/together/x3-courtyard-balls/place.ts';
import { median, percentile } from '../../../../apps/viewer/src/bench/measurement.ts';
import { assert } from '../../client.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';

const env = import.meta.env as Record<string, string | undefined>;
/** X3's pixel cap (main.ts, MAX_PIXELS): the canvas it draws at most. */
const WIDTH = 1280;
const HEIGHT = 720;
/** Probes updated a frame: fixed, so GI's work doesn't depend on the copy (X3's cache variants use the same). */
const BUDGET_UNITS = 256;
const WARM_FRAMES = 30;
const TIMED_FRAMES = 150;
const PARTS = ['sponza-main.glb', 'sponza-curtains.glb'];

/** The copy's two files: the folder `VITE_X3_SPONZA_COPY` names, or the repo's. */
function copyFiles(): { label: string; urls: string[] } {
    const folder = env.VITE_X3_SPONZA_COPY;
    if (folder) return { label: folder, urls: PARTS.map((part) => `/@fs/${folder.replace(/\\/g, '/').replace(/\/$/, '')}/${part}`) };
    return {
        label: 'examples/public/assets/sponza',
        urls: [new URL('../../../../examples/public/assets/sponza/sponza-main.glb', import.meta.url).href, new URL('../../../../examples/public/assets/sponza/sponza-curtains.glb', import.meta.url).href],
    };
}

interface FrameSample {
    readonly cpuMs: number;
    readonly threeGpuMs: number;
    readonly frameGpuMs: number;
    /** What three counted in this frame (its counters reset at every loop tick, so they are read right after the render). */
    readonly drawCalls: number;
    readonly triangles: number;
}

/** three's per-frame counters (`renderer.info`, r187). */
interface RenderInfo {
    info: { render: { drawCalls: number; triangles: number } };
}

/** Draws `count` frames through three's animation loop, each after the GPU finished the last; returns each frame's times. */
function drawFrames(renderer: THREE.WebGPURenderer, device: GPUDevice, scene: THREE.Scene, camera: THREE.Camera, count: number): Promise<FrameSample[]> {
    return new Promise((resolve, reject) => {
        const samples: FrameSample[] = [];
        let busy = false;
        renderer.setAnimationLoop(() => {
            // A loop tick while the last frame is still on the GPU draws nothing: frames never queue.
            if (busy) return;
            busy = true;
            const start = performance.now();
            renderer.render(scene, camera);
            const submitted = performance.now();
            const { drawCalls, triangles } = (renderer as unknown as RenderInfo).info.render;
            Promise.all([device.queue.onSubmittedWorkDone().then(() => performance.now()), renderer.resolveTimestampsAsync('render')])
                .then(([done, threeGpuMs]) => {
                    samples.push({ cpuMs: submitted - start, threeGpuMs: Number(threeGpuMs ?? Number.NaN), frameGpuMs: done - submitted, drawCalls, triangles });
                    busy = false;
                    if (samples.length === count) {
                        renderer.setAnimationLoop(null);
                        resolve(samples);
                    }
                })
                .catch((error: unknown) => {
                    renderer.setAnimationLoop(null);
                    reject(error instanceof Error ? error : new Error(String(error)));
                });
        });
    });
}

const round = (value: number, digits = 3): number => Number(value.toFixed(digits));

await runThreePage(
    async ({ device, renderer, data, log }) => {
        assert(device.features.has('timestamp-query'), 'this page needs timestamp-query for three\'s pass times');
        // X3's renderer settings (examples/shared/renderer.ts, x3 main.ts): shadows and ACES; antialias off is the harness's.
        renderer.shadowMap.enabled = true;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        data.browser = await fullBrowserVersion();
        data.canvas = `${WIDTH}x${HEIGHT}`;

        const { label, urls } = copyFiles();
        data.copy = label;
        let bytes = 0;
        for (const url of urls) {
            const response = await fetch(url, { method: 'HEAD' });
            assert(response.ok, `${url}: ${response.status}`);
            bytes += Number(response.headers.get('content-length') ?? Number.NaN);
        }
        data.copy_mb = round(bytes / 1e6, 2);
        const loadStart = performance.now();
        const place = await loadSponza(renderer, () => {}, urls);
        data.load_s = round((performance.now() - loadStart) / 1000, 2);
        const { scene, camera } = place;
        camera.aspect = WIDTH / HEIGHT;
        camera.updateProjectionMatrix();
        place.controls.enabled = false;
        log(`loaded ${label} (${data.copy_mb} MB) in ${data.load_s} s`);

        // X3's default technique, with the fixed budget and no warm-up (file comment).
        const volume = DDGIVolume.fromSettings(place.probes);
        scene.add(volume);
        const startBegin = performance.now();
        await volume.start(renderer, scene, { camera, budget: { units: BUDGET_UNITS }, warmUp: false });
        data.gi_start_s = round((performance.now() - startBegin) / 1000, 2);

        for (const view of place.views) {
            camera.position.set(...view.position);
            camera.lookAt(...view.target);
            camera.updateMatrixWorld();
            await drawFrames(renderer, device, scene, camera, WARM_FRAMES);
            const samples = await drawFrames(renderer, device, scene, camera, TIMED_FRAMES);
            const key = view.label.startsWith('from the upper gallery') ? 'gallery' : 'floor';
            for (const metric of ['cpuMs', 'threeGpuMs', 'frameGpuMs'] as const) {
                const values = samples.map((sample) => sample[metric]).filter(Number.isFinite);
                const name = { cpuMs: 'cpu_ms', threeGpuMs: 'three_gpu_ms', frameGpuMs: 'frame_gpu_ms' }[metric];
                data[`${key}/${name}`] = round(median(values));
                data[`${key}/${name}_p95`] = round(percentile(values, 0.95));
            }
            const last = samples[samples.length - 1];
            data[`${key}/draw_calls`] = last.drawCalls;
            data[`${key}/triangles`] = last.triangles;
            data[`${key}/timed_frames`] = samples.length;
            log(`${key}: frame GPU ${data[`${key}/frame_gpu_ms`]} ms, three ${data[`${key}/three_gpu_ms`]} ms, CPU ${data[`${key}/cpu_ms`]} ms, ${last.drawCalls} draws`);
        }
        volume.dispose();
    },
    { width: WIDTH, height: HEIGHT },
    { trackTimestamp: true },
);
