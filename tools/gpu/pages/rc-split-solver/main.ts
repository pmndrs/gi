/**
 * SRC.4 step 1.7: the whole Split RC solver with the real ray tracer
 * (`packages/radiance-cascades/src/solver.ts`), on scenes whose irradiance
 * is known exactly.
 *
 * The earlier `rc-split-*` pages check each stage against its CPU version
 * with a stand-in for the tracer. This page has no CPU version: it builds
 * real triangles, lets the tracer find the hits, and compares the shaded
 * pixels with the answer worked out by hand.
 *
 * The tracer is the GI platform's, through a `SplitRcTechnique` on a
 * platform of the page's own (`rc-split-shared/platform.ts`), in whichever
 * of its two paths the device allows; the page writes the screen and runs
 * the solver's frames itself. Until pmndrs/gi#129 it traced with the
 * stand-alone transport, which is gone.
 *
 * 1. **A closed box that glows the same everywhere.** Whatever a ray hits,
 *    and in whichever cascade's interval, it brings the same light, so every
 *    pixel's irradiance is π times it. Three boxes of different heights put
 *    the hits in each of the four cascades in turn, and the page counts them.
 * 2. **A floor under an open sky.** Every ray leaves the scene and brings
 *    the sky.
 * 3. **A glowing ceiling over half the sky.** From a point on the floor a
 *    very long ceiling that starts at one edge covers
 *    `(1 - sin θ) / 2` of the cosine-weighted sky, with θ the angle from
 *    straight up to the edge. Each pixel must get that share of the
 *    ceiling's light and the rest of the sky's.
 * 4. The screen changes size, the solver is reset, and the memory it
 *    reports is what its buffers hold.
 *
 * Correctness only, nothing timed.
 * `pnpm test:gpu --filter rc-split-solver`
 */

import type { InstanceHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { cascadeOfDistance } from '../../../../packages/radiance-cascades/src/cells.ts';
import type { Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';
import type { SplitRcOptions } from '../../../../packages/radiance-cascades/src/solver.ts';
import { RESULT_BYTES, RESULT_FLOAT } from '../../../../packages/radiance-cascades/src/transport.ts';
import { NO_RAY } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { assert, runGpuTest } from '../../client.ts';
import { pageSettingsSummary } from '../rc-split-shared/page-settings.ts';
import { IDENTITY, PlatformSolver, rectangle, soupMesh } from '../rc-split-shared/platform.ts';
import { asFloats, type Pixel } from '../rc-split-shared/probes.ts';
import { ShadedScreen } from '../rc-split-shared/shaded.ts';
import { readLanes } from '../rc-split-shared/lanes.ts';

/** A colour as the platform takes it: linear RGB. */
type RGB = [number, number, number];

/** One instance of a triangle soup with a material of its own; double-sided, as the scenes' answers assume. */
function addSurface(scene: SceneApi, positions: number[], material: { albedo: RGB; emissive?: RGB }, label: string): InstanceHandle {
    const handle = scene.createMaterial({ albedo: material.albedo, emissive: material.emissive ?? [0, 0, 0], emissiveIntensity: 1, doubleSided: true, label });
    return scene.createInstance({ mesh: soupMesh(scene, positions, label), materials: [handle], transform: IDENTITY, label });
}

/** Frames of rays before the answers are checked, so every direction of every cascade has light. */
const FRAMES = 10;

/** How far a pixel may be from an answer that is the same light from every direction: only rounding is in the way. */
const FLAT_TOLERANCE = 2e-3;

/**
 * How far a pixel may be from the half-covered sky's answer, as a share of
 * the ceiling's light. 32 directions stand in for the hemisphere, four
 * texels of a 6 x 6 map for the normal, and probes half a metre apart for
 * light a metre away.
 *
 * The worst pixel is the tail of 60 frames of random rays: over 21 runs on an
 * Apple M5 Pro it was 3.9 to 6.3% off, so a limit of 6% failed one run in 21.
 * The mean over the patch is steady, 0.85 to 0.96%, and is held tighter.
 */
const CEILING_TOLERANCE = 0.08;
const CEILING_MEAN_TOLERANCE = 0.015;

/**
 * Frames before the wide floor of scenes 2 and 3 is checked. It has one
 * pixel a first-cascade cell, so a probe of the last cascade gets 64 rays a
 * frame for its 1,024 upward directions.
 */
const CEILING_FRAMES = 60;

/** A square patch of floor seen from above its middle: `side` pixels a side, `pitch` apart. */
function floorPixels(side: number, pitch: number, centre: Vec3): Pixel[] {
    const pixels: Pixel[] = [];
    for (let y = 0; y < side; y++) {
        for (let x = 0; x < side; x++) {
            pixels.push({ position: asFloats([centre[0] + (x - side / 2 + 0.5) * pitch, centre[1], centre[2] + (y - side / 2 + 0.5) * pitch]), normal: [0, 1, 0] });
        }
    }
    return pixels;
}

async function runFrames(device: GPUDevice, rig: PlatformSolver, screen: ShadedScreen, pixels: readonly Pixel[], camera: Vec3, frames: number): Promise<Float32Array> {
    screen.inputs.write(pixels);
    for (let frame = 0; frame < frames; frame++) {
        const encoder = device.createCommandEncoder();
        rig.encode(encoder, { screen: screen.inputs.screen, camera, shaded: screen.view });
        device.queue.submit([encoder.finish()]);
    }
    return screen.read();
}

/** The largest difference of any pixel from its answer (irradiance over π), as a share of `scale`, and the mean. */
function errors(what: string, shaded: Float32Array, pixels: readonly Pixel[], answerAt: (pixel: NonNullable<Pixel>) => readonly number[], scale: number) {
    let largest = 0;
    let sum = 0;
    let count = 0;
    pixels.forEach((surface, index) => {
        if (!surface) return;
        assert(shaded[index * 4 + 3] === 1, `${what}: pixel ${index} has no known irradiance`);
        const answer = answerAt(surface);
        for (let channel = 0; channel < 3; channel++) {
            const error = Math.abs(shaded[index * 4 + channel] / Math.PI - answer[channel]) / scale;
            assert(Number.isFinite(error), `${what}: pixel ${index} is not a finite number`);
            largest = Math.max(largest, error);
            sum += error;
            count += 1;
        }
    });
    return { largest, mean: sum / count };
}

const SETTINGS: SplitRcOptions = { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 1024 };

// ---------------------------------------------------------------------------
// 1. A closed box that glows the same everywhere
// ---------------------------------------------------------------------------

async function furnaceChecks(device: GPUDevice) {
    const glow: RGB = [0.4, 0.2, 0.1];
    const low: Vec3 = [-1.5, 0, -1.5];
    // Three boxes 3 m wide, of different heights, so that hits land in every cascade. The first
    // cascade's interval ends 0.1 m from a ray's start, the next two at 0.4 m and 1.6 m. Under a
    // ceiling 5 cm up most hits are in the first; under one 25 cm up, in the second; in a room
    // 2 m high, in the third and the last.
    const results: Record<string, { tracePath: string; largestError: number; hitsPerCascade: number[]; probes: number[] }> = {};
    for (const [height, expectedCascades] of [[0.05, [0]], [0.25, [1]], [2, [2, 3]]] as const) {
        const size: Vec3 = [3, height, 3];
        const positions = [
            ...rectangle(low, [size[0], 0, 0], [0, 0, size[2]]),
            ...rectangle([low[0], size[1], low[2]], [size[0], 0, 0], [0, 0, size[2]]),
            ...rectangle(low, [size[0], 0, 0], [0, size[1], 0]),
            ...rectangle([low[0], 0, low[2] + size[2]], [size[0], 0, 0], [0, size[1], 0]),
            ...rectangle(low, [0, 0, size[2]], [0, size[1], 0]),
            ...rectangle([low[0] + size[0], 0, low[2]], [0, 0, size[2]], [0, size[1], 0]),
        ];
        // A closed box under a black sky: no ray leaves it.
        const rig = await PlatformSolver.create(device, SETTINGS, (scene) => {
            addSurface(scene, positions, { albedo: [0, 0, 0], emissive: glow }, `box ${height} m`);
            scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
        });
        const solver = rig.solver;
        const screen = new ShadedScreen(device, 48, 48);
        try {
            const what = `a glowing box ${height} m high`;
            const pixels = floorPixels(48, 0.0156, [0.03, 0, 0.02]);
            const shaded = await runFrames(device, rig, screen, pixels, asFloats([0.03, 0.4, 0.02]), FRAMES);
            const result = errors(what, shaded, pixels, () => glow, Math.max(...glow));
            assert(result.largest < FLAT_TOLERANCE, `${what}: a pixel is ${(result.largest * 100).toFixed(2)}% off the box's light`);

            // Where the last frame's hits landed, from what the tracer wrote: every ray must hit
            // the box, and the cascades this height is here for must get hits.
            assert(solver.rays.buffers, 'the solver should have traced rays');
            const { results: traced, sources } = await readLanes(device, solver.rays.buffers.lanes, solver.rays.placement);
            const hitsPerCascade = new Array<number>(solver.settings.cascades).fill(0);
            sources.forEach((source, lane) => {
                if (source === NO_RAY) return;
                const distance = traced[lane * (RESULT_BYTES / 4) + RESULT_FLOAT.distance];
                assert(distance > 0, `${what}: a ray left the closed box (distance ${distance})`);
                // The floor is in the first level of detail alone.
                hitsPerCascade[cascadeOfDistance(solver.settings, 0, distance)] += 1;
            });
            for (const cascade of expectedCascades) {
                assert(hitsPerCascade[cascade] > pixels.length * 0.1, `${what}: only ${hitsPerCascade[cascade]} hits landed in cascade ${cascade} (${hitsPerCascade})`);
            }
            const stats = await solver.readStats();
            assert(stats.cascades.every(({ probes }) => probes > 0), `every cascade should have probes: ${stats.cascades.map(({ probes }) => probes)}`);
            results[`${height} m high`] = { tracePath: rig.tracePath, largestError: result.largest, hitsPerCascade, probes: stats.cascades.map(({ probes }) => probes) };
        } finally {
            screen.destroy();
            rig.dispose();
        }
    }
    return results;
}

// ---------------------------------------------------------------------------
// 2 and 3. A floor under the sky, open and half covered
// ---------------------------------------------------------------------------

async function skyChecks(device: GPUDevice) {
    const sky: RGB = [0.1, 0.3, 0.6];
    const ceiling: RGB = [0.9, 0.5, 0.2];
    const height = 1;
    // The floor, and a ceiling 400 m long and wide that starts at x = 0 and covers x > 0. The
    // ceiling is its own mesh, so the open sky needs only its instance moved away.
    const floor = rectangle([-200, 0, -200], [400, 0, 0], [0, 0, 400]);
    const cover = rectangle([0, height, -200], [400, 0, 0], [0, 0, 400]);
    let ceilingInstance: InstanceHandle | null = null;
    const rig = await PlatformSolver.create(device, { ...SETTINGS, maxProbes: 4096 }, (scene) => {
        addSurface(scene, floor, { albedo: [0.5, 0.5, 0.5] }, 'floor');
        ceilingInstance = addSurface(scene, cover, { albedo: [0, 0, 0], emissive: ceiling }, 'ceiling');
        scene.setEnvironment({ type: 'color', color: sky, intensity: 1 });
    });
    const solver = rig.solver;
    const screen = new ShadedScreen(device, 48, 48);
    try {
        // A patch of floor 3 m wide across the ceiling's edge, a pixel a first-cascade cell. It is
        // that wide so the probes of the last cascade, half a metre apart, surround the pixels: on
        // a patch of 0.75 m the pixels at the sides had no coarser probe beyond them, and the
        // light across the patch came out half as steep as it is.
        const pixels = floorPixels(48, 0.0625, [0.03, 0, 0.02]);
        const camera = asFloats([0.03, 0.4, 0.02]);

        const covered = await runFrames(device, rig, screen, pixels, camera, CEILING_FRAMES);
        const shareOfCeiling = (x: number) => (1 - -x / Math.hypot(x, height)) / 2;
        const halfCovered = errors(
            'a half-covered sky',
            covered,
            pixels,
            ({ position }) => {
                // The edge is at x = 0: from a pixel at x it lies at an angle whose sine is -x / distance.
                const share = shareOfCeiling(position[0]);
                return [0, 1, 2].map((channel) => share * ceiling[channel] + (1 - share) * sky[channel]);
            },
            Math.max(...ceiling),
        );
        assert(halfCovered.largest < CEILING_TOLERANCE, `a half-covered sky: a pixel is ${(halfCovered.largest * 100).toFixed(1)}% of the ceiling's light off`);
        assert(halfCovered.mean < CEILING_MEAN_TOLERANCE, `a half-covered sky: the pixels are ${(halfCovered.mean * 100).toFixed(2)}% of the ceiling's light off on average`);
        // Across the patch the ceiling's share goes from 9% to 91%: the pixels must follow it, not sit at a half.
        const red = (index: number) => covered[index * 4] / Math.PI;
        const farLeft = red(24 * 48);
        const farRight = red(24 * 48 + 47);
        assert(farRight - farLeft > 0.5, `the ceiling's light should grow across the patch: ${farLeft} at one side, ${farRight} at the other`);

        // The ceiling moved 1 km away: an open sky. The probes are reset, as they hold the ceiling's light.
        const away = [...IDENTITY];
        away[12] = 1000;
        assert(ceilingInstance, 'the scene should have a ceiling');
        rig.scene.setTransform(ceilingInstance, away);
        await rig.settle();
        solver.reset();
        // After one frame most directions still lack light, so pixels are darker than the sky. But
        // what light there is must be this frame's: the sky's colour, with none of the ceiling's
        // orange left over from before the reset in a probe's slot.
        const first = await runFrames(device, rig, screen, pixels, camera, 1);
        let lit = 0;
        for (let pixel = 0; pixel < pixels.length; pixel++) {
            if (first[pixel * 4 + 3] === 0) continue;
            const share = first[pixel * 4 + 2] / Math.PI / sky[2];
            if (share > 0) lit += 1;
            for (let channel = 0; channel < 3; channel++) {
                const value = first[pixel * 4 + channel] / Math.PI;
                assert(share <= 1.003 && Math.abs(value - share * sky[channel]) < 2e-3, `the first frame after a reset: pixel ${pixel} shows [${[0, 1, 2].map((c) => first[pixel * 4 + c] / Math.PI)}], not a share of the sky`);
            }
        }
        assert(lit > pixels.length / 2, `the first frame after a reset lit only ${lit} pixels`);
        const open = await runFrames(device, rig, screen, pixels, camera, CEILING_FRAMES - 1);
        const openSky = errors('an open sky', open, pixels, () => sky, Math.max(...sky));
        assert(openSky.largest < FLAT_TOLERANCE, `an open sky: a pixel is ${(openSky.largest * 100).toFixed(2)}% off the sky`);
        return {
            tracePath: rig.tracePath,
            halfCovered: { ...halfCovered, shareOfCeilingAtTheSides: [shareOfCeiling(-1.44), shareOfCeiling(1.5)], redAtTheSides: [farLeft, farRight], frames: CEILING_FRAMES },
            openSky,
        };
    } finally {
        screen.destroy();
        rig.dispose();
    }
}

// ---------------------------------------------------------------------------
// 4. Resize, reset and the memory report
// ---------------------------------------------------------------------------

async function lifeChecks(device: GPUDevice) {
    const sky: RGB = [0.25, 0.5, 0.125];
    const rig = await PlatformSolver.create(device, { ...SETTINGS, rayStride: 2, decay: 0.94 }, (scene) => {
        addSurface(scene, rectangle([-50, 0, -50], [100, 0, 0], [0, 0, 100]), { albedo: [0.5, 0.5, 0.5] }, 'floor');
        scene.setEnvironment({ type: 'color', color: sky, intensity: 1 });
    });
    const solver = rig.solver;
    try {
        assert(solver.history.decay === 0.94 && solver.history.heldRays === 2, `the history settings are ${JSON.stringify(solver.history)}`);
        assert(solver.settings.spacing === SETTINGS.spacing && solver.settings.cascades === 4, `the settings are ${JSON.stringify(solver.settings)}`);
        assert(solver.frame === 0, 'no frame should have run yet');
        const camera = asFloats([0.03, 0.4, 0.02]);
        const memory: number[] = [];
        // Three sizes, one of them no multiple of the ray stride, with one ray per 2 x 2 pixels.
        for (const side of [32, 45, 24]) {
            const screen = new ShadedScreen(device, side, side);
            try {
                const pixels = floorPixels(side, 0.75 / side, [0.03, 0, 0.02]);
                const shaded = await runFrames(device, rig, screen, pixels, camera, FRAMES);
                const result = errors(`a ${side} x ${side} screen`, shaded, pixels, () => sky, Math.max(...sky));
                assert(result.largest < FLAT_TOLERANCE, `a ${side} x ${side} screen: a pixel is ${(result.largest * 100).toFixed(2)}% off the sky`);
                const lanes = Math.ceil(side / 2) ** 2;
                const { rays, total, ...parts } = solver.memory;
                assert(solver.rays.grid?.stride === 2 && solver.rays.grid.lanes === lanes, `${side} x ${side}: the ray grid is ${JSON.stringify(solver.rays.grid)}, expected ${lanes} lanes`);
                // 32 bytes a ray, and its lane's record: 4 for its pixel and 32 for its result; then 12 bytes of ray counts a probe slot, the run cursor and the grid constants.
                // The same on either path: the fused kernel's lanes hold their ray in the record (68 bytes) where the separate passes keep it in a buffer of its own.
                const expectedRays = lanes * (32 + 4 + RESULT_BYTES) + solver.probes.layout.slots * 12 + 4 + 16;
                assert(rays === expectedRays, `${side} x ${side}: the rays hold ${rays} bytes for ${lanes} lanes, expected ${expectedRays}`);
                assert(total === rays + Object.values(parts).reduce((sum, bytes) => sum + bytes, 0), 'the memory total is not the sum of its parts');
                memory.push(total);
            } finally {
                screen.destroy();
            }
        }
        const framesBefore = solver.frame;
        solver.reset();
        assert(framesBefore === 3 * FRAMES && solver.frame === 0, `the solver counted ${framesBefore} frames, and ${solver.frame} after a reset`);
        return { tracePath: rig.tracePath, megabytes: memory.map((bytes) => bytes / 2 ** 20), memory: solver.memory };
    } finally {
        rig.dispose();
    }
}

await runGpuTest(
    async ({ device }) => {
        const furnace = await furnaceChecks(device);
        const sky = await skyChecks(device);
        const life = await lifeChecks(device);
        return { ranUnder: pageSettingsSummary(), furnace, sky, life, frames: FRAMES, tolerances: { flat: FLAT_TOLERANCE, ceiling: CEILING_TOLERANCE, ceilingMean: CEILING_MEAN_TOLERANCE } };
    },
    // Subgroups when the adapter has them, so the platform builds its trees on the GPU as a host's does.
    { optionalFeatures: ['subgroups' as GPUFeatureName] },
);
