/**
 * `rc-split-technique`'s checks of light on the platform, each against an
 * answer worked out here:
 *
 * 1. **The platform transport ray by ray** (`SplitRcPlatformTransport`):
 *    hand-made rays in a small scene, the 32-byte results read back and
 *    compared field by field; then the occluder moved away, so the point it
 *    shaded is lit. On the platform's default trees, on tinybvh's, and (from
 *    `main.ts`) on a device without subgroups, where the default is
 *    tinybvh's: the answers do not depend on the tree. These took over
 *    `rc-transport`'s checks when the stand-alone transport was removed
 *    (pmndrs/gi#129).
 * 2. **The second bounce through the platform:** `rc-split-bounce`'s closed
 *    box whose faces glow and reflect half the light, with `secondBounce` on
 *    and off, at that page's frame count and limits.
 * 3. **Direct light end to end:** a floor under a black sky with a point
 *    light reads no irradiance (the solver adds only what other surfaces
 *    send, and nothing does); with a white panel above, lit by the light, it
 *    reads the panel's light, against the integral over the panel.
 */

import type { InstanceHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import type { SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { binDirection, decodeDirection, type DirectionFrame } from '../../../../packages/radiance-cascades/src/directions.ts';
import { polarResolution } from '../../../../packages/radiance-cascades/src/settings.ts';
import { LANE_BYTES, packAlbedo, RESULT_BYTES, RESULT_FLOAT, unpackAlbedo } from '../../../../packages/radiance-cascades/src/transport.ts';
import { RAY_BYTES, RAY_UNBOUNDED } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { assert } from '../../client.ts';
import { readLanes } from '../rc-split-shared/lanes.ts';
import { readTexture } from '../radiance-cache-probes/readback.ts';
import { IDENTITY, readIrradiance, rectangle, soupMesh, startRun } from './run.ts';
import { lookPageView, pixelPoint, UNORM_NORMAL_LEAN, type DownView, type PageView, type ScreenStorage, type Vector } from './screen.ts';

const SIDE = 48;

// ---------------------------------------------------------------------------
// 1. The platform transport, ray by ray
// ---------------------------------------------------------------------------

/** The floor's albedo and emission: an albedo per channel, so the packed albedo is checked channel by channel. */
const FLOOR_ALBEDO: Vector = [0.5, 0.25, 0.75];
const FLOOR_EMISSION: Vector = [0.01, 0.02, 0.03];
/** The double-sided emitter (A) and the single-sided one (B). */
const EMITTER_A: Vector = [0.3, 0.6, 0.9];
const EMITTER_B: Vector = [0.7, 0.1, 0.2];
const SKY: Vector = [0.2, 0.4, 0.8];
/** The point light: white, radiant intensity 4, no range window (range 0, three's distance 0). */
const LIGHT: Vector = [0, 1, 0];
const LIGHT_INTENSITY = 4;

/**
 * The scene of the ray-by-ray checks:
 * - a floor 4 m square at y = 0, front face up, double-sided;
 * - a black occluder 0.5 x 0.4 m at y = 0.5 over x 0.5..1, z -0.2..0.2, in
 *   the way between the floor point (1.5, 0, 0) and the light: that segment
 *   is at (0.75, 0.5, 0) when it crosses y = 0.5;
 * - emitter A: x -1..1, y 2..3 in the plane z = 5, its front facing -z,
 *   double-sided; emitter B: x 3..5, y 2..3 in z = -5, front facing +z,
 *   single-sided;
 * - the point light at (0, 1, 0) and a sky of one colour.
 */
function describeRayScene(scene: SceneApi): InstanceHandle {
    const floor = soupMesh(scene, rectangle([-2, 0, -2], [0, 0, 4], [4, 0, 0]), 'floor');
    const occluder = soupMesh(scene, rectangle([0.5, 0.5, -0.2], [0, 0, 0.4], [0.5, 0, 0]), 'occluder');
    const emitterA = soupMesh(scene, rectangle([-1, 2, 5], [0, 1, 0], [2, 0, 0]), 'emitter A');
    const emitterB = soupMesh(scene, rectangle([3, 2, -5], [2, 0, 0], [0, 1, 0]), 'emitter B');
    const material = (label: string, albedo: Vector, emissive: Vector, doubleSided: boolean) => scene.createMaterial({ albedo, emissive, emissiveIntensity: 1, doubleSided, label });
    scene.createInstance({ mesh: floor, materials: [material('floor', FLOOR_ALBEDO, FLOOR_EMISSION, true)], transform: IDENTITY, label: 'floor' });
    const occluderInstance = scene.createInstance({ mesh: occluder, materials: [material('occluder', [0, 0, 0], [0, 0, 0], true)], transform: IDENTITY, label: 'occluder' });
    scene.createInstance({ mesh: emitterA, materials: [material('emitter A', [0, 0, 0], EMITTER_A, true)], transform: IDENTITY, label: 'emitter A' });
    scene.createInstance({ mesh: emitterB, materials: [material('emitter B', [0, 0, 0], EMITTER_B, false)], transform: IDENTITY, label: 'emitter B' });
    scene.createLight({ type: 'point', position: LIGHT, color: [1, 1, 1], intensity: LIGHT_INTENSITY, range: 0, label: 'lamp' });
    scene.setEnvironment({ type: 'color', color: SKY, intensity: 1 });
    return occluderInstance;
}

/** Meshes in the ray scene: the floor, the occluder and the two emitters. */
const RAY_SCENE_MESHES = 4;

/** A ray's expected result: radiance, distance, normal, albedo. */
interface Expected {
    readonly what: string;
    readonly origin: Vector;
    readonly direction: Vector;
    /** 0 for a ray with no reach. */
    readonly tMax: number;
    /** Null: the result must be left as it was. */
    readonly result: { radiance: Vector; distance: number; normal: Vector; albedo: Vector } | null;
}

/** What fills the results buffer before the trace, so an untouched result can be told apart. */
const UNTOUCHED_WORD = 0xdeadbeef;

/**
 * How close a radiance must be, relative: emission and the direct light are
 * exact float sums; the shading point is moved up to 64 rounding steps into
 * its triangle (`giSurfaceAt`), which moves the light's distance by about
 * 1e-5 relative here.
 */
const RADIANCE_TOLERANCE = 1e-4;
/** The sky comes from the platform's radiance map, stored as half floats: a step is 2^-11 of the value. */
const SKY_TOLERANCE = 1e-3;
const DISTANCE_TOLERANCE = 1e-5;
/** Half of a 10-bit albedo step (`packAlbedo`), and a little for the float. */
const ALBEDO_TOLERANCE = 0.5 / 1023 + 1e-6;

/** The trees the platform builds for the ray-by-ray checks (`transportChecks`). */
export type RayTrees = 'default' | 'tinybvh';

/**
 * @param trees `default`: the platform's own choice, the GPU's H-PLOC where
 * the device has subgroups and tinybvh's where it has not; `tinybvh`:
 * tinybvh's trees whatever the device (the platform's `meshTrees` option for
 * tools).
 */
export async function transportChecks(device: GPUDevice, storage: ScreenStorage, trees: RayTrees = 'default') {
    // The lit floor point P1 = (-0.6, 0, 0.8): the light is (0.6, 1, -0.8) away, d^2 = 2, and the
    // cosine on the floor's normal (0, 1, 0) is 1 / sqrt(2). The platform's falloff is three's,
    // 1 / max(d^2, 0.01) with no window at range 0 (light-falloff.ts): at d^2 = 2 the clamp does
    // not bite. Irradiance E = 4 x (1 / sqrt 2) / 2 = sqrt 2; the floor sends back
    // emission + albedo / pi x E.
    const litIrradiance = (LIGHT_INTENSITY * (1 / Math.SQRT2)) / 2;
    const lit = FLOOR_EMISSION.map((emission, channel) => emission + (FLOOR_ALBEDO[channel] / Math.PI) * litIrradiance) as Vector;
    // P2 = (1.5, 0, 0) once the occluder has moved away: the light is (-1.5, 1, 0) away, d^2 = 3.25,
    // and the cosine on the floor's normal is 1 / sqrt(3.25).
    const uncoveredIrradiance = (LIGHT_INTENSITY * (1 / Math.sqrt(3.25))) / 3.25;
    const uncovered = FLOOR_EMISSION.map((emission, channel) => emission + (FLOOR_ALBEDO[channel] / Math.PI) * uncoveredIrradiance) as Vector;
    const none: Vector = [0, 0, 0];
    const rays: Expected[] = [
        // From 2 m above P1, straight down: distance 2, the floor's normal up, facing the ray.
        { what: 'a lit floor point', origin: [-0.6, 2, 0.8], direction: [0, -1, 0], tMax: RAY_UNBOUNDED, result: { radiance: lit, distance: 2, normal: [0, 1, 0], albedo: FLOOR_ALBEDO } },
        // P2 = (1.5, 0, 0) behind the occluder: the floor's emission alone.
        { what: 'a shadowed floor point', origin: [1.5, 2, 0], direction: [0, -1, 0], tMax: RAY_UNBOUNDED, result: { radiance: FLOOR_EMISSION, distance: 2, normal: [0, 1, 0], albedo: FLOOR_ALBEDO } },
        // Emitter A's front, 5 m away along +z: its emission (albedo 0, so no direct light), the normal -z.
        { what: "emitter A's front", origin: [0, 2.5, 0], direction: [0, 0, 1], tMax: RAY_UNBOUNDED, result: { radiance: EMITTER_A, distance: 5, normal: [0, 0, -1], albedo: none } },
        // Emitter A's back, from z = 10 along -z. The platform's giSurfaceAt reads a material's
        // emission on either side (it is not gated by frontFace) and turns the normal to the ray's
        // side, and a double-sided material stops the ray: the same emission, the normal +z.
        { what: "double-sided emitter A's back", origin: [0, 2.5, 10], direction: [0, 0, -1], tMax: RAY_UNBOUNDED, result: { radiance: EMITTER_A, distance: 5, normal: [0, 0, 1], albedo: none } },
        { what: "emitter B's front", origin: [4, 2.5, 0], direction: [0, 0, -1], tMax: RAY_UNBOUNDED, result: { radiance: EMITTER_B, distance: 5, normal: [0, 0, 1], albedo: none } },
        // Emitter B's back, from z = -10 along +z. The platform's tracer passes the back face of a
        // single-sided material (doubleSided: false; queries.ts, perTriangleMaterials), so the ray
        // goes on through it, finds nothing beyond (emitter A is at x -1..1), and sees the sky.
        { what: "single-sided emitter B's back", origin: [4, 2.5, -10], direction: [0, 0, 1], tMax: RAY_UNBOUNDED, result: { radiance: SKY, distance: -1, normal: none, albedo: none } },
        // Straight up from above everything: the sky, distance -1, no normal, no albedo.
        { what: 'a miss', origin: [0, 2.5, 0], direction: [0, 1, 0], tMax: RAY_UNBOUNDED, result: { radiance: SKY, distance: -1, normal: none, albedo: none } },
        // A lane without a ray (the solver writes tMax 0): its result is left as it was.
        { what: 'a ray with no reach', origin: [-0.6, 2, 0.8], direction: [0, -1, 0], tMax: 0, result: null },
    ];
    // The ray to P2 again after the occluder has moved 6 m along x, out of the light's way, as a rigid
    // object moves: the top level changes and the occluder's own tree does not.
    const afterTheMove: Expected[] = [
        { what: 'the floor point the occluder no longer shades', origin: [1.5, 2, 0], direction: [0, -1, 0], tMax: RAY_UNBOUNDED, result: { radiance: uncovered, distance: 2, normal: [0, 1, 0], albedo: FLOOR_ALBEDO } },
    ];

    // The transport is the separate passes' trace kernel: the fused path has none. Its function,
    // splitRcTraceAndShade, is the fused kernel's too, and the two paths are compared ray by ray
    // in path-checks.ts.
    let occluder: InstanceHandle | null = null;
    const meshTrees = trees === 'tinybvh' ? { gpuFirst: false } : undefined;
    const settings: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 1024, fusedTrace: false };
    const run = await startRun(device, storage, settings, 8, (scene) => (occluder = describeRayScene(scene)), meshTrees);
    const rayBuffer = device.createBuffer({ label: 'rc-split-technique hand-made rays', size: rays.length * RAY_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const results = device.createBuffer({ label: 'rc-split-technique lanes', size: rays.length * LANE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const treesName = `${trees} trees${device.features.has('subgroups' as GPUFeatureName) ? '' : ', no subgroups'}`;
    try {
        const view: DownView = { centre: [0, 0, 0], height: 1, pitch: 0.1, side: 8 };
        await run.settle(view);
        const transport = run.technique.transport;
        assert(transport, 'the technique should have its transport after prepare');

        // Which builder made the trees: the platform's own choice, or tinybvh's when asked for.
        const counts = run.platform.rays.meshTreeCounts;
        const onGpu = trees === 'default' && device.features.has('subgroups' as GPUFeatureName);
        const expected = onGpu ? { gpu: RAY_SCENE_MESHES, tinybvh: 0 } : { gpu: 0, tinybvh: RAY_SCENE_MESHES };
        assert(
            counts.onGpuTrees === expected.gpu && counts.onTinybvhTrees === expected.tinybvh,
            `${treesName}: ${counts.onGpuTrees} meshes are on GPU trees and ${counts.onTinybvhTrees} on tinybvh's, expected ${expected.gpu} and ${expected.tinybvh}`,
        );

        /** Traces the hand-made rays with the platform transport and checks each result against its answer. */
        const traceAndCheck = async (answers: readonly Expected[]): Promise<Record<string, unknown>> => {
            device.queue.writeBuffer(rayBuffer, 0, Float32Array.from(answers.flatMap(({ origin, direction, tMax }) => [...origin, 0, ...direction, tMax])));
            device.queue.writeBuffer(results, 0, new Uint32Array((answers.length * LANE_BYTES) / 4).fill(UNTOUCHED_WORD));
            const encoder = device.createCommandEncoder({ label: 'rc-split-technique hand-made rays' });
            transport.encode(encoder, { rays: rayBuffer, results, count: answers.length });
            device.queue.submit([encoder.finish()]);
            const { results: floats, resultWords: words } = await readLanes(device, results, 'own-buffer');

            const found: Record<string, unknown> = {};
            answers.forEach(({ what: ray, direction, result }, index) => {
                const what = `${treesName}, ${ray}`;
                const first = (index * RESULT_BYTES) / 4;
                if (!result) {
                    for (let word = 0; word < RESULT_BYTES / 4; word++) assert(words[first + word] === UNTOUCHED_WORD, `${what}: its result was written (word ${word} is ${words[first + word].toString(16)})`);
                    found[ray] = 'untouched';
                    return;
                }
                const radiance = [0, 1, 2].map((channel) => floats[first + RESULT_FLOAT.radiance + channel]);
                const distance = floats[first + RESULT_FLOAT.distance];
                const normal = [0, 1, 2].map((axis) => floats[first + RESULT_FLOAT.normal + axis]);
                const albedo = unpackAlbedo(words[first + RESULT_FLOAT.albedo]);
                found[ray] = { radiance, distance, normal, albedo };
                const tolerance = result.distance < 0 ? SKY_TOLERANCE : RADIANCE_TOLERANCE;
                radiance.forEach((value, channel) => {
                    const answer = result.radiance[channel];
                    assert(Math.abs(value - answer) <= tolerance * Math.max(answer, 1e-3), `${what}: radiance channel ${channel} is ${value}, expected ${answer}`);
                });
                assert(Math.abs(distance - result.distance) < DISTANCE_TOLERANCE, `${what}: distance ${distance}, expected ${result.distance}`);
                normal.forEach((value, axis) => assert(Math.abs(value - result.normal[axis]) < 1e-6, `${what}: normal [${normal}], expected [${result.normal}]`));
                if (result.distance >= 0) {
                    // The normal faces the ray: it points back along the ray's direction.
                    const facing = normal[0] * direction[0] + normal[1] * direction[1] + normal[2] * direction[2];
                    assert(facing < 0, `${what}: the normal [${normal}] does not face the ray`);
                }
                albedo.forEach((value, channel) => assert(Math.abs(value - result.albedo[channel]) <= ALBEDO_TOLERANCE, `${what}: albedo channel ${channel} unpacks to ${value}, the material's is ${result.albedo[channel]}`));
            });
            return found;
        };

        const found = await traceAndCheck(rays);
        assert(occluder, 'the ray scene should have an occluder');
        const moved = [...IDENTITY];
        moved[12] = 6;
        run.platform.scene.setTransform(occluder, moved);
        await run.settle(view);
        const afterTheOccluderMoved = await traceAndCheck(afterTheMove);
        return {
            trees: treesName,
            treeCounts: { onGpuTrees: counts.onGpuTrees, onTinybvhTrees: counts.onTinybvhTrees },
            litIrradiance,
            litRadiance: lit,
            uncoveredRadiance: uncovered,
            results: found,
            afterTheOccluderMoved,
        };
    } finally {
        rayBuffer.destroy();
        results.destroy();
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// 2. The second bounce through the platform
// ---------------------------------------------------------------------------

/** rc-split-bounce's box: 3 m x 2 m x 3 m, every face glowing and reflecting half the light. */
const BOX_GLOW: Vector = [0.4, 0.2, 0.1];
const BOX_ALBEDO = 0.5;
const BOX_LOW: Vector = [-1.5, 0, -1.5];
const BOX_SIZE: Vector = [3, 2, 3];
/** rc-split-bounce's frames and limits (FRAMES, BOUNCE_TOLERANCE, FLAT_TOLERANCE there). */
const BOUNCE_FRAMES = 480;
/**
 * Pixels compared: those at least this far from every other face of the box,
 * as rc-split-bounce's patches lie in the middle of each face (0.76 m and
 * more from an edge). Near an edge a cell holds light of two faces' probes,
 * and there the pixels read up to 0.5% low (measured, reported as
 * `leastNearTheEdges`).
 */
const BOX_EDGE_MARGIN = 0.5;
const BOUNCE_TOLERANCE = 0.005;
const FLAT_TOLERANCE = 2e-3;

/**
 * The box's settled light over the glow. Light bounces without end, each
 * bounce an albedo dimmer: glow / (1 - albedo). The albedo the bounce uses is
 * the one the transport packs into its result: `giBounceAlbedo` (the albedo
 * capped at `bounceAlbedoCap`, 1 by default, which leaves 0.5 alone) in 10
 * bits, 0.5 x 1023 = 511.5 rounding to 512, so 512 / 1023 = 0.50049. The
 * exact answer is then 1 / (1 - 0.50049) = 2.00196, not 2, and
 * rc-split-bounce's limit holds either.
 */
function settledBoxLight(secondBounce: boolean): number {
    const packed = unpackAlbedo(packAlbedo([BOX_ALBEDO, BOX_ALBEDO, BOX_ALBEDO]))[0];
    return secondBounce ? 1 / (1 - packed) : 1;
}

/** rc-split-bounce's closed box, every face glowing and reflecting half the light, under a black sky. */
export function describeReflectingBox(scene: SceneApi): void {
    const [x, y, z] = BOX_SIZE;
    const positions = [
        ...rectangle(BOX_LOW, [x, 0, 0], [0, 0, z]),
        ...rectangle([BOX_LOW[0], y, BOX_LOW[2]], [x, 0, 0], [0, 0, z]),
        ...rectangle(BOX_LOW, [x, 0, 0], [0, y, 0]),
        ...rectangle([BOX_LOW[0], 0, BOX_LOW[2] + z], [x, 0, 0], [0, y, 0]),
        ...rectangle(BOX_LOW, [0, 0, z], [0, y, 0]),
        ...rectangle([BOX_LOW[0] + x, 0, BOX_LOW[2]], [0, 0, z], [0, y, 0]),
    ];
    const material = scene.createMaterial({ albedo: [BOX_ALBEDO, BOX_ALBEDO, BOX_ALBEDO], emissive: BOX_GLOW, emissiveIntensity: 1, doubleSided: true, label: 'box' });
    scene.createInstance({ mesh: soupMesh(scene, positions, 'box'), materials: [material], transform: IDENTITY, label: 'box' });
    scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
}

/** The reflecting box's settings: rc-split-bounce's limits, and its decay. */
export const BOX_SETTINGS: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 8192, decay: 0.7 };

/**
 * rc-split-bounce's camera position, looking at a lower corner, so the screen
 * shows the floor and two walls. Why not straight down at the floor, as the
 * page's other scenes: the solver puts a bounce probe only where last
 * frame's pixel rays hit, and rays from the floor never hit the floor, so the
 * hit rays that land there find no probe and bring no bounce; the series is
 * cut short and settles low (1.85 times the glow, measured).
 * rc-split-bounce's screen shows all six faces for the same reason. From two
 * walls and the floor, pixel rays hit every face. The far plane past the
 * box's farthest corner, 2.4 m from the camera: a depth buffer would clamp
 * what lies beyond it to the far value, a pixel with no surface.
 */
export const BOX_VIEW = lookPageView({ position: [0.02, 1.03, 0.04], target: [-1.5, 0, -1.5], fovYDeg: 90, side: SIDE, far: 4 });

/**
 * The same box from the middle of its ceiling, straight down: the screen
 * shows the floor alone, so no pixel's ray lands on the floor and it gets no
 * second-bounce probe (see `BOX_VIEW`). The screen is 2 × 1.9 × tan 37° =
 * 2.86 m of the floor's 3 m wide: nearly all of it, because the part of the
 * floor that is off screen has no probe of any kind.
 */
export const BOX_VIEW_FROM_ABOVE = lookPageView({ position: [0, 1.9, 0], target: [0, 0, 0], fovYDeg: 74, side: SIDE, far: 4 });

/**
 * From above as the paper has it: the floor's rays find second-bounce probes
 * on the walls and the ceiling, but the rays from those hits that land on the
 * floor find none, so every bounce after the second is cut there. Measured
 * 1.850 to 1.859 times the glow where 2.002 is exact (M5 Pro, 2026-12-14).
 */
export const BOX_FROM_ABOVE_AS_THE_PAPER = { least: 1.8, most: 1.9 };
/** From above with `bounceFromScreenProbes`: the settled light within rc-split-bounce's limit, as from the corner. Measured 2.0003. */
export const BOX_FROM_ABOVE_SETTLED = { least: settledBoxLight(true) * (1 - BOUNCE_TOLERANCE), most: settledBoxLight(true) * (1 + BOUNCE_TOLERANCE) };

/** Another view of the box, with the range its middle pixels must lie in, as multiples of the glow. */
export interface BoxLook {
    name: string;
    view: PageView;
    least: number;
    most: number;
}

/**
 * @param extra Settings on top of the box's, such as forcing a path (`fusedTrace`).
 * @param look Another view than `BOX_VIEW`, with its own range in place of the settled light's tolerance.
 */
export async function bounceChecks(device: GPUDevice, storage: ScreenStorage, secondBounce: boolean, extra: SplitRcOptions = {}, look?: BoxLook) {
    const what = `${storage.name}: the glowing, reflecting box ${look ? `${look.name} ` : ''}${secondBounce ? 'with' : 'without'} the second bounce`;
    const settings = { ...BOX_SETTINGS, secondBounce, ...extra };
    const run = await startRun(device, storage, settings, SIDE, describeReflectingBox);
    try {
        const view = look?.view ?? BOX_VIEW;
        await run.settle(view);
        run.technique.resetHistory();
        await run.frames(view, BOUNCE_FRAMES);
        const shaded = await readIrradiance(device, run, SIDE);
        const settled = settledBoxLight(secondBounce);
        const tolerance = secondBounce ? BOUNCE_TOLERANCE : FLAT_TOLERANCE;
        // Which pixels lie in the middle of a face (see BOX_EDGE_MARGIN), from the world positions.
        const positionTexture = run.technique.worldPositions;
        assert(positionTexture, `${what}: no world positions`);
        const positionBytes = await readTexture(device, positionTexture, 16, SIDE, SIDE);
        const positions = new Float32Array(positionBytes.buffer, positionBytes.byteOffset, positionBytes.byteLength / 4);
        const distanceToAnotherFace = (pixel: number): number => {
            const planes: number[] = [];
            for (let axis = 0; axis < 3; axis++) {
                const coordinate = positions[pixel * 4 + axis];
                planes.push(coordinate - BOX_LOW[axis], BOX_LOW[axis] + BOX_SIZE[axis] - coordinate);
            }
            // The smallest is the pixel's own face; the next smallest is the nearest other face.
            return planes.sort((a, b) => a - b)[1];
        };
        let least = Infinity;
        let most = 0;
        let leastNearTheEdges = Infinity;
        let sum = 0;
        let compared = 0;
        for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
            assert(shaded[pixel * 4 + 3] === 1, `${what}: pixel ${pixel} has no known irradiance`);
            const inTheMiddle = distanceToAnotherFace(pixel) >= BOX_EDGE_MARGIN;
            if (inTheMiddle) compared += 1;
            for (let channel = 0; channel < 3; channel++) {
                const ratio = shaded[pixel * 4 + channel] / Math.PI / BOX_GLOW[channel];
                if (inTheMiddle) {
                    least = Math.min(least, ratio);
                    most = Math.max(most, ratio);
                    sum += ratio;
                } else {
                    leastNearTheEdges = Math.min(leastNearTheEdges, ratio);
                }
            }
        }
        assert(compared > (SIDE * SIDE) / 4, `${what}: only ${compared} pixels lie in the middle of a face`);
        const mean = sum / (compared * 3);
        if (look) {
            assert(least >= look.least && most <= look.most, `${what}: pixels are ${least.toFixed(4)} to ${most.toFixed(4)} times the glow, expected ${look.least} to ${look.most}`);
        } else {
            assert(Math.abs(least / settled - 1) < tolerance && Math.abs(most / settled - 1) < tolerance, `${what}: pixels are ${least.toFixed(4)} to ${most.toFixed(4)} times the glow, expected ${settled.toFixed(4)}`);
        }

        // The technique's memory as the sum of what it holds: the solver's buffers (checked part by
        // part in rc-split-solver), the world positions (16 bytes a pixel) with their 80-byte camera
        // constants, the irradiance (8 bytes a pixel) and, on the fused path with the bounce, the
        // lane kind's uniform: the hits' 16-byte value one uniform alignment after the pixels'
        // (platform-fused-trace.ts). The other checks of memory run without the bounce, where the
        // fused kernel has no uniform.
        const solver = run.technique.solver;
        assert(solver, `${what}: the technique should have a solver`);
        const laneKindBytes = run.technique.tracePath === 'fused' && secondBounce ? device.limits.minUniformBufferOffsetAlignment + 16 : 0;
        const expectedMemory = solver.memory.total + SIDE * SIDE * (16 + 8) + 80 + laneKindBytes;
        assert(run.technique.memoryBytes === expectedMemory, `${what}: the technique reports ${run.technique.memoryBytes} bytes, its parts hold ${expectedMemory}`);
        return { tracePath: run.technique.tracePath, settledAt: settled, least, most, mean, comparedPixels: compared, leastNearTheEdges, frames: BOUNCE_FRAMES };
    } finally {
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// 3. Direct light end to end
// ---------------------------------------------------------------------------

/** The point light just above the floor, white, radiant intensity 10, no range window. */
const LAMP: Vector = [0.03, 0.2, 0.02];
const LAMP_INTENSITY = 10;
/** The lamp-lit floor's albedo, a grey. */
const LAMP_FLOOR_ALBEDO = 0.5;
/** A white panel 12 m square, 3 m up, front face down, centred over the lamp. */
const PANEL_HEIGHT = 3;
const PANEL_HALF = 6;
const PANEL_ALBEDO = 1;
/** Frames of the half-covered sky (rc-split-solver). */
const LIT_FRAMES = 60;
/**
 * How far a pixel may be from the method's answer (`panelIrradianceOfTheMethod`),
 * as a share of it: the worst pixel and the mean. rc-split-bounce's limits
 * for its reflecting floor, for the same reasons: the answer leaves out the
 * 6 x 6 map and the probes' spacing. As there, the worst pixel is taken
 * away from the screen's rim (`PANEL_RIM`) and the mean over every pixel: a
 * pixel at the edge of what the screen shows has coarser probes on one side
 * only, so its light leans towards the middle's (NOTES, step 1.7; measured
 * here: the middle within 1%, the corner up to 9% above the method's answer,
 * towards the brighter middle).
 */
const PANEL_TOLERANCE = 0.08;
const PANEL_MEAN_TOLERANCE = 0.04;
/** rc-split-bounce's CEILING_RIM: pixels from the screen's edge left out of the worst pixel. */
const PANEL_RIM = 12;
/**
 * Images averaged before the comparison, and the frames between them. One
 * frame's worst pixel is mostly noise here (5.8 to 11.1% off over nine runs,
 * at no steady place): a pixel a first-cascade cell gives each probe about
 * one ray a frame, and the panel's light changes inside a direction's patch,
 * so a direction's history is a noisy average of it. The method's answer is
 * what the solver gives on average; frames 33 apart, the history's
 * 1 / (1 - decay) at the default decay of 0.97, hold mostly rays of their own.
 */
const AVERAGED_FRAMES = 8;
const FRAMES_APART = 33;

/**
 * The panel's radiance towards the floor at a point q of it: albedo / pi x
 * E(q), with E(q) = I x cos / d^2 = I x h / d^3, h the lamp's depth below the
 * panel and d the distance to the lamp (three's falloff, 1 / max(d^2, 0.01):
 * d is at least 2.8 m, so the clamp does not bite; no window at range 0).
 * Nothing shades the panel from the lamp.
 */
function panelRadiance(qx: number, qz: number): number {
    const h = PANEL_HEIGHT - LAMP[1];
    const d = Math.hypot(qx - LAMP[0], h, qz - LAMP[2]);
    return (PANEL_ALBEDO / Math.PI) * LAMP_INTENSITY * (h / d ** 3);
}

/**
 * Irradiance at a floor point from the panel alone, as an integral over the
 * panel: E(p) = sum of L(q) cos(at p) cos(at q) / r^2 dA, and both cosines
 * are H / r for a floor and a panel parallel to it, H apart: L(q) H^2 / r^4.
 * Midpoints 5 cm apart: the integrand changes over a metre or more at r of
 * 3 m and more, so the sum is far closer than the solver's limits.
 */
function panelIrradiance(point: Vector): number {
    const step = 0.05;
    const H = PANEL_HEIGHT - point[1];
    let sum = 0;
    for (let qx = -PANEL_HALF + step / 2; qx < PANEL_HALF; qx += step) {
        for (let qz = -PANEL_HALF + step / 2; qz < PANEL_HALF; qz += step) {
            const r2 = (qx - point[0]) ** 2 + H * H + (qz - point[2]) ** 2;
            sum += (panelRadiance(qx, qz) * H * H) / (r2 * r2);
        }
    }
    return sum * step * step;
}

/** Steps along each side of a direction's patch of the sphere in the method's sums. */
const PATCH_STEPS = 10;

/**
 * The panel's light at a floor point as the method makes it (rc-split-bounce's
 * `averageOverDirections`): each of the first cascade's 32 directions holds
 * the average light over its patch of the sphere, and the patches above the
 * floor are averaged with the cosine of their middles (section 6); the
 * irradiance is pi times that average. Light from near straight up, as the
 * panel's is under the lamp, reads low this way: the top patches' middles
 * lean away from the normal, so their cosines are smaller than the light's
 * own (SPEC, "Known limits").
 */
function panelIrradianceOfTheMethod(point: Vector, theta: number, frame: DirectionFrame): number {
    const H = PANEL_HEIGHT - point[1];
    const lightFrom = (direction: readonly number[]): number => {
        if (direction[1] <= 0) return 0;
        const x = point[0] + (direction[0] * H) / direction[1];
        const z = point[2] + (direction[2] * H) / direction[1];
        return Math.abs(x) <= PANEL_HALF && Math.abs(z) <= PANEL_HALF ? panelRadiance(x, z) : 0;
    };
    let sum = 0;
    let cosines = 0;
    for (let bin = 0; bin < 2 * theta * theta; bin++) {
        const cosine = binDirection(bin, theta, frame)[1];
        if (cosine <= 0) continue;
        const column = bin % (2 * theta);
        const row = Math.floor(bin / (2 * theta));
        let light = 0;
        for (let i = 0; i < PATCH_STEPS; i++) {
            for (let j = 0; j < PATCH_STEPS; j++) light += lightFrom(decodeDirection([(column + (i + 0.5) / PATCH_STEPS) / (2 * theta), (row + (j + 0.5) / PATCH_STEPS) / theta], frame));
        }
        sum += (cosine * light) / (PATCH_STEPS * PATCH_STEPS);
        cosines += cosine;
    }
    return (Math.PI * sum) / cosines;
}

/**
 * The floor under a black sky with the lamp: rays from the floor go up and
 * leave the scene into black, so every pixel must read exactly no
 * irradiance, though the lamp lights the floor (that light is the host's to
 * draw, not GI's). Then with the panel, by hand whatever the method: a
 * pixel's irradiance is above 0 and at most pi times the brightest radiance
 * it can see (the panel's straight above the lamp); and each pixel against
 * the method's own sums over its 32 directions of the panel's exact
 * radiance. The exact integral is reported beside it: the method reads it
 * low where the light comes from near straight up.
 */
export async function directLightChecks(device: GPUDevice, storage: ScreenStorage, extra: SplitRcOptions = {}) {
    let scene: SceneApi | null = null;
    const run = await startRun(device, storage, { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 4096, ...extra }, SIDE, (described) => {
        scene = described;
        const floor = described.createMaterial({ albedo: [LAMP_FLOOR_ALBEDO, LAMP_FLOOR_ALBEDO, LAMP_FLOOR_ALBEDO], doubleSided: true, label: 'floor' });
        described.createInstance({ mesh: soupMesh(described, rectangle([-200, 0, -200], [0, 0, 400], [400, 0, 0]), 'floor'), materials: [floor], transform: IDENTITY, label: 'floor' });
        described.createLight({ type: 'point', position: LAMP, color: [1, 1, 1], intensity: LAMP_INTENSITY, range: 0, label: 'lamp' });
        described.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
    });
    try {
        // rc-split-solver's patch: 3 m across, a pixel a first-cascade cell, the camera 0.4 m up.
        const view: DownView = { centre: [0.03, 0, 0.02], height: 0.4, pitch: 0.0625, side: SIDE };
        await run.settle(view);
        run.technique.resetHistory();
        await run.frames(view, LIT_FRAMES);
        const dark = await readIrradiance(device, run, SIDE);
        // Exactly none, except where 0..1 normals lean and the layout is turned (UNORM_NORMAL_LEAN): rays that
        // far below the floor's plane see the floor, at most the floor's brightest light (straight under the
        // lamp). The limit takes the lean as their share of the read: a scale, not an exact bound, far above
        // what is measured (2.7e-5 against 0.69, Apple M5 Pro). Here the floor is what the check is about,
        // so it can't be given the sky's light as the sky checks' floor is.
        const leans = storage.normalEncoding === 'unorm' && run.technique.solver?.settings.directionFrame === 'diagonal';
        const brightestFloor = (LAMP_FLOOR_ALBEDO / Math.PI) * (LAMP_INTENSITY / (LAMP[1] * LAMP[1]));
        const darkest = leans ? UNORM_NORMAL_LEAN * Math.PI * brightestFloor : 0;
        for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
            assert(dark[pixel * 4 + 3] === 1, `${storage.name}: the lamp-lit floor: pixel ${pixel} has no known irradiance`);
            for (let channel = 0; channel < 3; channel++) assert(dark[pixel * 4 + channel] <= darkest, `${storage.name}: the lamp-lit floor under a black sky: pixel ${pixel} reads ${dark[pixel * 4 + channel]}, not ${darkest === 0 ? '0' : `at most ${darkest}`}`);
        }

        assert(scene, 'the scene should be described');
        const described: SceneApi = scene;
        const white = described.createMaterial({ albedo: [PANEL_ALBEDO, PANEL_ALBEDO, PANEL_ALBEDO], doubleSided: true, label: 'panel' });
        const panelMesh = soupMesh(described, rectangle([-PANEL_HALF, PANEL_HEIGHT, -PANEL_HALF], [2 * PANEL_HALF, 0, 0], [0, 0, 2 * PANEL_HALF]), 'panel');
        described.createInstance({ mesh: panelMesh, materials: [white], transform: IDENTITY, label: 'panel' });
        await run.settle(view);
        run.technique.resetHistory();
        await run.frames(view, LIT_FRAMES);
        const brightest = panelRadiance(LAMP[0], LAMP[2]);
        const what = `${storage.name}: a white panel lit by the lamp`;
        // The mean of AVERAGED_FRAMES images, a history's length apart (see AVERAGED_FRAMES), each
        // held to the bounds by hand on its own.
        const lit = new Float32Array(SIDE * SIDE * 4);
        for (let image = 0; image < AVERAGED_FRAMES; image++) {
            if (image > 0) await run.frames(view, FRAMES_APART);
            const frame = await readIrradiance(device, run, SIDE);
            for (let pixel = 0; pixel < SIDE * SIDE; pixel++) {
                for (let channel = 0; channel < 3; channel++) {
                    const irradiance = frame[pixel * 4 + channel];
                    assert(irradiance > 0 && irradiance <= Math.PI * brightest * (1 + 1e-3), `${what}: pixel ${pixel} reads ${irradiance}, outside (0, pi x ${brightest}]`);
                }
            }
            frame.forEach((value, index) => (lit[index] += value / AVERAGED_FRAMES));
        }
        const solver = run.technique.solver;
        assert(solver, 'the technique should have a solver');
        const theta = polarResolution(solver.settings, 0);
        const frame = solver.settings.directionFrame;
        let largest = 0;
        let largestAtTheRim = 0;
        let worst = { x: -1, y: -1, signed: 0 };
        let sum = 0;
        for (let y = 0; y < SIDE; y++) {
            for (let x = 0; x < SIDE; x++) {
                const pixel = y * SIDE + x;
                const answer = panelIrradianceOfTheMethod(pixelPoint(view, x, y), theta, frame);
                const inTheMiddle = Math.min(x, y, SIDE - 1 - x, SIDE - 1 - y) >= PANEL_RIM;
                for (let channel = 0; channel < 3; channel++) {
                    const error = Math.abs(lit[pixel * 4 + channel] - answer) / answer;
                    if (inTheMiddle && error > largest) worst = { x, y, signed: lit[pixel * 4 + channel] / answer - 1 };
                    if (inTheMiddle) largest = Math.max(largest, error);
                    else largestAtTheRim = Math.max(largestAtTheRim, error);
                    sum += error;
                }
            }
        }
        const mean = sum / (SIDE * SIDE * 3);
        // The answer is not flat: a check that passed on a uniform guess would prove little.
        const middleAnswer = panelIrradianceOfTheMethod(pixelPoint(view, SIDE / 2, SIDE / 2), theta, frame);
        assert(panelIrradianceOfTheMethod(pixelPoint(view, 0, 0), theta, frame) < middleAnswer * 0.9, `${what}: the method's answer should fall off towards the corner`);
        assert(largest < PANEL_TOLERANCE, `${what}: a pixel is ${(largest * 100).toFixed(1)}% off the method's answer`);
        assert(mean < PANEL_MEAN_TOLERANCE, `${what}: the pixels are ${(mean * 100).toFixed(2)}% off the method's answer on average`);
        // Beside it, for the record: the exact integral, which the method reads low under the lamp.
        const sample = (x: number, y: number) => ({ solver: lit[(y * SIDE + x) * 4], method: panelIrradianceOfTheMethod(pixelPoint(view, x, y), theta, frame), integral: panelIrradiance(pixelPoint(view, x, y)) });
        return { tracePath: run.technique.tracePath, largest, worst, largestAtTheRim, mean, brightestRadiance: brightest, middle: sample(SIDE / 2, SIDE / 2), edge: sample(0, SIDE / 2), corner: sample(0, 0) };
    } finally {
        run.dispose();
    }
}
