/**
 * T1.9 memory per scene: what the library owns on the GPU, per scene at the
 * manifest's own volume. Each scene is started as the viewer starts it (files
 * loaded, scene copied, mesh trees built, a few frames run), then
 * `gi.stats.memory` is read: scene copy, acceleration (trees), each
 * technique's own (DDGI: probe textures, the ray buffer, update lists), and
 * the total.
 *
 * `memory.total` leaves out one thing the core owns, the shading module's
 * sky (radiance map, and the procedural sky's source texture); this page
 * reads it separately (`platform.shade.memoryBytes`) and reports
 * "everything" = total + that. SPEC's target (64 MB for a single
 * furnished-room volume, everything the core owns) is checked against it.
 * The buffers that grow by doubling (the scene copy's vertex buffer, the
 * tracer's nodes and triangles) are also listed beside what they hold (#21).
 * These are byte counts of the resources the core created, not driver
 * numbers; they do not depend on the GPU, so one run per GPU is plenty.
 *
 *   VITE_DDGI_SCENES=furnished-room,sponza   (default: the six T1.9 scenes)
 *   VITE_DDGI_MEMORY_ADD_BALL=1              (also: add one ball after the load, as X3 does)
 *
 * With the ball, each scene also reports the doubling buffers once the ball
 * is in (`ball_*`: a mesh added after a load grows them) and again once the
 * scene has settled and the trims have run (`settled_*`, buffer-trim.ts).
 *
 * Run under the bench lock (the GPU is busy while Sponza loads), then turn
 * the JSON into rows with to-csv.ts.
 */

import { assert } from '../../client.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { startViewerScene } from '../ddgi-shared/viewer-scene.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';
import { BUFFER_TRIM } from '../../../../packages/core/src/platform/scene/buffer-trim.ts';
import type { ViewerScene } from '../ddgi-shared/viewer-scene.ts';

const env = import.meta.env as Record<string, unknown>;
const DEFAULT_SCENES = ['cornell-box', 'two-room', 'furnished-room', 'sponza', 'bistro-interior', 'bistro-exterior'];
const SCENES = typeof env.VITE_DDGI_SCENES === 'string' && env.VITE_DDGI_SCENES.trim() !== '' ? env.VITE_DDGI_SCENES.split(',').map((item) => item.trim()) : DEFAULT_SCENES;
const ADD_BALL = env.VITE_DDGI_MEMORY_ADD_BALL === '1';

/** SPEC: 64 MB for everything the core owns, for a single furnished-room volume. */
const FURNISHED_ROOM_LIMIT_BYTES = 64 * 1_000_000;
/** A few frames so lazily made resources exist before they are counted. */
const FRAMES = 4;

function megabytes(bytes: number): number {
    return Number((bytes / 1_000_000).toFixed(3));
}

/** A UV sphere of radius `radius` with three's default `SphereGeometry` segments (32 by 16): 960 triangles, X3's balls. */
function ball(radius: number): { positions: Float32Array; indices: Uint32Array } {
    const widthSegments = 32;
    const heightSegments = 16;
    const positions: number[] = [];
    for (let row = 0; row <= heightSegments; row++) {
        const polar = (row / heightSegments) * Math.PI;
        for (let column = 0; column <= widthSegments; column++) {
            const azimuth = (column / widthSegments) * 2 * Math.PI;
            positions.push(-radius * Math.cos(azimuth) * Math.sin(polar), radius * Math.cos(polar), radius * Math.sin(azimuth) * Math.sin(polar));
        }
    }
    const indices: number[] = [];
    const vertex = (row: number, column: number) => row * (widthSegments + 1) + column;
    for (let row = 0; row < heightSegments; row++) {
        for (let column = 0; column < widthSegments; column++) {
            // The pole rows' quads collapse to one triangle each, as three's do.
            if (row !== 0) indices.push(vertex(row, column + 1), vertex(row, column), vertex(row + 1, column + 1));
            if (row !== heightSegments - 1) indices.push(vertex(row, column), vertex(row + 1, column), vertex(row + 1, column + 1));
        }
    }
    return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
}

/** The buffers that grow by doubling, in MB, under `prefix`. */
function doublingBuffers(scene: ViewerScene, prefix: string): Record<string, number> {
    const sceneMemory = scene.platform.sceneCopy.memory;
    const treeMemory = scene.platform.rays.memory;
    return {
        [`${prefix}vertex_buffer_mb`]: megabytes(sceneMemory.vertexBuffer),
        [`${prefix}vertex_in_use_mb`]: megabytes(sceneMemory.vertexBytesUsed),
        [`${prefix}nodes_mb`]: megabytes(treeMemory.nodes),
        [`${prefix}nodes_in_use_mb`]: megabytes(treeMemory.nodesInUse),
        [`${prefix}tree_triangles_mb`]: megabytes(treeMemory.triangles),
        [`${prefix}tree_triangles_in_use_mb`]: megabytes(treeMemory.trianglesInUse),
        [`${prefix}acceleration_mb`]: megabytes(scene.platform.stats.memory.acceleration),
        [`${prefix}total_mb`]: megabytes(scene.platform.stats.memory.total),
    };
}

/**
 * Adds one ball after the load (out of every probe's reach, under the scene),
 * reads the doubling buffers once its tree is in, then runs frames until the
 * scene has settled and the trims have run, and reads them again.
 */
async function addBallAndSettle(scene: ViewerScene, device: GPUDevice): Promise<Record<string, number>> {
    const platform = scene.platform;
    const material = platform.scene.createMaterial({ albedo: [0.8, 0.2, 0.2], label: 'memory ball' });
    const mesh = platform.scene.createMesh({ ...ball(0.2), label: 'memory ball' });
    platform.scene.createInstance({ mesh, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1000, 0, 1] });
    const frame = async () => {
        scene.frame({ units: Math.min(scene.probeCount, 256) });
        await device.queue.onSubmittedWorkDone();
    };
    await frame();
    await platform.rays.whenBuilt();
    await frame();
    const grown = doublingBuffers(scene, 'ball_');
    const trimsBefore = platform.rays.nodeTrims + platform.rays.triangleTrims + platform.sceneCopy.vertexTrims;
    let frames = 0;
    for (; frames < BUFFER_TRIM.settledFrames + 10; frames++) await frame();
    return {
        ...grown,
        ...doublingBuffers(scene, 'settled_'),
        settled_frames: frames,
        settled_trims: platform.rays.nodeTrims + platform.rays.triangleTrims + platform.sceneCopy.vertexTrims - trimsBefore,
    };
}

await runThreePage(async ({ device, data, log }) => {
    data.userAgent = navigator.userAgent;
    data.browserVersion = await fullBrowserVersion();
    const manifests = loadAllManifests();
    const scenes: Record<string, unknown> = {};
    data.scenes = scenes;
    const failures: string[] = [];
    for (const id of SCENES) {
        const manifest = manifests.find((candidate) => candidate.id === id);
        assert(manifest, `no manifest '${id}'`);
        const scene = await startViewerScene(device, manifest, { gpuTiming: true, label: `memory ${id}` });
        try {
            for (let index = 0; index < FRAMES; index++) {
                scene.frame({ units: Math.min(scene.probeCount, 256) });
                await device.queue.onSubmittedWorkDone();
            }
            const { memory } = scene.platform.stats;
            const ddgiBytes = Object.values(memory.techniques).reduce((sum, bytes) => sum + bytes, 0);
            const shadeBytes = scene.platform.shade.memoryBytes;
            const everything = memory.total + shadeBytes;
            const sceneMemory = scene.platform.sceneCopy.memory;
            const treeMemory = scene.platform.rays.memory;
            const field = scene.ddgi.field;
            const result = {
                probes: scene.probeCount,
                probe_counts: field ? field.grid.counts.join('x') : '',
                spacing_m: manifest.volume.probeSpacing,
                rays_per_probe: scene.ddgi.settings.raysPerProbe,
                scene_copy_bytes: memory.sceneCopy,
                acceleration_bytes: memory.acceleration,
                ddgi_bytes: ddgiBytes,
                total_bytes: memory.total,
                shading_sky_bytes: shadeBytes,
                everything_bytes: everything,
                scene_copy_mb: megabytes(memory.sceneCopy),
                acceleration_mb: megabytes(memory.acceleration),
                ddgi_mb: megabytes(ddgiBytes),
                total_mb: megabytes(memory.total),
                shading_sky_mb: megabytes(shadeBytes),
                everything_mb: megabytes(everything),
                triangles: scene.loaded.stats.triangles,
                // The buffers that grow by doubling, each against what it holds (#21: room a doubling left).
                vertex_buffer_mb: megabytes(sceneMemory.vertexBuffer),
                vertex_in_use_mb: megabytes(sceneMemory.vertexBytesUsed),
                nodes_mb: megabytes(treeMemory.nodes),
                nodes_in_use_mb: megabytes(treeMemory.nodesInUse),
                tree_triangles_mb: megabytes(treeMemory.triangles),
                tree_triangles_in_use_mb: megabytes(treeMemory.trianglesInUse),
            };
            const afterBall = ADD_BALL ? await addBallAndSettle(scene, device) : {};
            scenes[id] = { ...result, ...afterBall };
            if (ADD_BALL) {
                log(
                    `${id} after one ball: tree triangles ${afterBall.ball_tree_triangles_mb} (${afterBall.ball_tree_triangles_in_use_mb}) -> settled ${afterBall.settled_tree_triangles_mb}; ` +
                        `nodes ${afterBall.ball_nodes_mb} -> ${afterBall.settled_nodes_mb}; vertex buffer ${afterBall.ball_vertex_buffer_mb} -> ${afterBall.settled_vertex_buffer_mb}; ` +
                        `acceleration ${afterBall.ball_acceleration_mb} -> ${afterBall.settled_acceleration_mb} MB, total ${afterBall.ball_total_mb} -> ${afterBall.settled_total_mb} MB`,
                );
            }
            log(
                `${id}: ${result.probes} probes (${result.probe_counts} at ${result.spacing_m} m); scene ${result.scene_copy_mb} MB, acceleration ${result.acceleration_mb} MB, ` +
                    `DDGI ${result.ddgi_mb} MB, total ${result.total_mb} MB, sky not in the total ${result.shading_sky_mb} MB, everything ${result.everything_mb} MB; ` +
                    `vertex buffer ${result.vertex_buffer_mb} MB (${result.vertex_in_use_mb} in use), nodes ${result.nodes_mb} (${result.nodes_in_use_mb}), ` +
                    `tree triangles ${result.tree_triangles_mb} (${result.tree_triangles_in_use_mb})`,
            );
            if (id === 'furnished-room' && everything > FURNISHED_ROOM_LIMIT_BYTES) {
                failures.push(`furnished-room: everything the core owns is ${megabytes(everything)} MB, over the 64 MB target (total without the sky ${megabytes(memory.total)} MB)`);
            }
        } finally {
            scene.dispose();
            await device.queue.onSubmittedWorkDone();
        }
    }
    // After the numbers are in the report, so a failed run can still be read.
    assert(failures.length === 0, failures.join('; '));
});
