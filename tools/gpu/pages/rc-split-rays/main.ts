/**
 * SRC.4 step 1.3: ray generation of Split RC on the GPU, the paper's
 * Algorithm 3 (`packages/radiance-cascades/src/rays.ts`).
 *
 * After a frame the page reads back every probe's ray count and run of the
 * R2 sequence, and every ray, and checks them against the CPU functions:
 *
 * - **Lanes.** Each ray lane traces from the pixel the CPU picks for it, and
 *   has a ray exactly when that pixel has a probe.
 * - **Counts** (lines 4-9). A first-cascade probe's count is the number of
 *   rays that start in its cell. A probe above counts the rays of the probes
 *   inside it.
 * - **Runs** (lines 10-20). The probes inside a probe split its run without
 *   gaps or overlaps, in every cascade. The runs of probes with no probe
 *   around them tile the sequence from 0 to the number of rays.
 * - **Rays** (lines 21-28). A probe's rays are exactly the places of its run,
 *   each once: every direction is its place's point of R2, moved by the
 *   frame's jitter, mapped to a line, and flipped to the surface's side.
 *   Rays start just in front of their surface and have no far end.
 *
 * Scenes:
 * 1. A room on four levels of detail, one ray a pixel, three frames with a
 *    camera move.
 * 2. The same with one ray per 3 x 3 pixels, where blocks hang over the
 *    screen's edge and the traced pixel changes every frame.
 * 3. Pools too small: for the cascades above the first, so some probes have
 *    no probe around them and take runs of their own; and for the first
 *    cascade, so some pixels have no probe and trace no ray.
 * 4. A wall exactly on the edge between two levels of detail, where the
 *    finer level has no weight and so no probe: every pixel still traces.
 * 5. One ray generator through four screen sizes.
 * 6. **The step's check: the share of last-cascade directions one frame
 *    fills.** A dense floor, and walls facing two other ways, at the default
 *    settings, where a probe of the last cascade gets about as many rays as
 *    it has directions on the surface's side. Random directions would fill
 *    about 61% of them. The runs must fill clearly more.
 *
 * Every scene runs in the directions' frame `VITE_SPLIT_RC_DIRECTION_FRAME`
 * asks for (`rc-split-shared/page-settings.ts`); the CPU follows the store's.
 *
 * Correctness only, nothing timed.
 * `pnpm test:gpu --filter rc-split-rays`
 */

import { keyOf, levelsOf, parentCell, rayLevel, surfaceCell } from '../../../../packages/radiance-cascades/src/cells.ts';
import { binOf, decodeDirection, faceForward, projectLine, type DirectionFrame, type Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';
import { SplitRcProbes } from '../../../../packages/radiance-cascades/src/probes.ts';
import { pageSettingsSummary, withPageSettings } from '../rc-split-shared/page-settings.ts';
import { tracedPixel, type RayGrid } from '../../../../packages/radiance-cascades/src/ray-grid.ts';
import { SplitRcRays } from '../../../../packages/radiance-cascades/src/rays.ts';
import { frameJitter, rayPoint } from '../../../../packages/radiance-cascades/src/sequence.ts';
import { polarResolution, probeSpacing } from '../../../../packages/radiance-cascades/src/settings.ts';
import {
    NO_RAY,
    PROBE_RAYS_BYTES,
    PROBE_RAYS_WORD,
    RAY_BYTES,
    RAY_FLOAT,
    RAY_ORIGIN_OFFSET,
    RAY_UNBOUNDED,
} from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { assert, runGpuTest } from '../../client.ts';
import {
    asFloats,
    floorCells,
    readState,
    roomSurfaces,
    seenFrom,
    slotsByKey,
    TestScreen,
    type Pixel,
    type StoreState,
} from '../rc-split-shared/probes.ts';
import { readLanes } from '../rc-split-shared/lanes.ts';
import { Mismatches, readBuffer } from '../rc-split-shared/util.ts';

/** The rays of a frame, read back from the GPU. */
interface RayState {
    /** `SplitRcProbeRays` of every probe slot, as words. */
    probeRays: Uint32Array;
    /** Places of the R2 sequence handed out. */
    cursor: number;
    /** `SplitRcRay` of every lane, as floats. */
    rays: Float32Array;
    /** The source pixel of every lane, or `NO_RAY`. */
    sources: Uint32Array;
}

/** A frame's probes and rays, read back from the GPU. */
interface FrameState {
    probes: StoreState;
    rays: RayState;
}

/** A frame: rebuilds the probes for a screen, generates its rays, and reads both back. */
async function frame(
    device: GPUDevice,
    store: SplitRcProbes,
    rays: SplitRcRays,
    screen: TestScreen,
    pixels: readonly Pixel[],
    camera: Vec3,
): Promise<FrameState> {
    screen.write(pixels);
    const encoder = device.createCommandEncoder();
    store.rebuild(encoder, screen.screen, camera);
    rays.generate(encoder, screen.screen);
    device.queue.submit([encoder.finish()]);
    const buffers = rays.buffers;
    assert(buffers && buffers.rays, 'generate() should have made the ray buffers');
    const rayBuffer = buffers.rays;
    const [[probeRays, cursor, rayFloats], lanes] = await Promise.all([
        Promise.all([rays.probeRays, rays.runCursor, rayBuffer].map((buffer) => readBuffer(device, buffer))),
        readLanes(device, buffers.lanes, rays.placement),
    ]);
    return {
        probes: await readState(device, store),
        rays: {
            probeRays: new Uint32Array(probeRays),
            cursor: new Uint32Array(cursor)[0],
            rays: new Float32Array(rayFloats),
            sources: lanes.sources,
        },
    };
}

/** A ray the checks have matched to its pixel. */
interface CheckedRay {
    surface: NonNullable<Pixel>;
    level: number;
    direction: Vec3;
}

interface CheckedFrame {
    rays: CheckedRay[];
    /** Probes without a probe around them, per cascade: all of the last cascade, and orphans below. */
    roots: number[];
}

const probeRayWords = PROBE_RAYS_BYTES / 4;
const rayFloats = RAY_BYTES / 4;

function dot(a: Vec3, b: Vec3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function largestDifference(a: Vec3, b: Vec3): number {
    return Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[2] - b[2]));
}

/** Checks a frame's counts, runs and rays against the CPU functions (see the top of the file). */
function checkFrame(
    what: string,
    store: SplitRcProbes,
    grid: RayGrid,
    screen: TestScreen,
    pixels: readonly Pixel[],
    camera: Vec3,
    state: FrameState,
): CheckedFrame {
    const { settings, layout } = store;
    const { probes, rays } = state;
    const frameNumber = probes.frame;
    const wrong = new Mismatches();
    const slots = probes.cascades.map(slotsByKey);
    const record = (cascade: number, slot: number, word: number) => rays.probeRays[(layout.cascades[cascade].slotOffset + slot) * probeRayWords + word];
    const countOf = (cascade: number, slot: number) => record(cascade, slot, PROBE_RAYS_WORD.count);
    const offsetOf = (cascade: number, slot: number) => record(cascade, slot, PROBE_RAYS_WORD.offset);

    // ---- lanes: which pixel, and whether it has a ray ----
    assert(rays.sources.length === grid.lanes, `${what}: ${rays.sources.length} lanes on the GPU, ${grid.lanes} on the CPU`);
    const raysOfSlot = new Map<number, { lane: number; ray: CheckedRay }[]>();
    const checked: CheckedRay[] = [];
    for (let lane = 0; lane < grid.lanes; lane++) {
        const [x, y] = tracedPixel(grid, lane, frameNumber);
        const onScreen = x < screen.width && y < screen.height;
        const surface = onScreen ? (pixels[y * screen.width + x] ?? null) : null;
        const level = surface ? rayLevel(levelsOf(settings, surface.position, camera)) : -1;
        const key = surface && level >= 0 ? keyOf(surfaceCell(settings, surface.position, surface.normal, level, 0), level) : undefined;
        const slot = key === undefined ? undefined : slots[0].get(key);
        const base = lane * rayFloats;
        if (!surface || slot === undefined) {
            wrong.expect(rays.sources[lane] === NO_RAY, () => `lane ${lane} has a ray from pixel ${rays.sources[lane]}, but pixel (${x}, ${y}) has no probe`);
            wrong.expect(rays.rays[base + RAY_FLOAT.tMax] === 0, () => `lane ${lane} without a ray reaches ${rays.rays[base + RAY_FLOAT.tMax]}`);
            continue;
        }
        wrong.expect(rays.sources[lane] === y * screen.width + x, () => `lane ${lane} traces from pixel ${rays.sources[lane]}, expected (${x}, ${y}) = ${y * screen.width + x}`);
        const origin: Vec3 = [rays.rays[base], rays.rays[base + 1], rays.rays[base + 2]];
        const direction: Vec3 = [rays.rays[base + RAY_FLOAT.direction], rays.rays[base + RAY_FLOAT.direction + 1], rays.rays[base + RAY_FLOAT.direction + 2]];
        // The ray starts just in front of its surface and has no far end.
        const lift = probeSpacing(settings, level, 0) * RAY_ORIGIN_OFFSET;
        const expectedOrigin: Vec3 = [surface.position[0] + surface.normal[0] * lift, surface.position[1] + surface.normal[1] * lift, surface.position[2] + surface.normal[2] * lift];
        const scale = Math.max(1, ...expectedOrigin.map(Math.abs));
        wrong.expect(largestDifference(origin, expectedOrigin) / scale < 1e-6, () => `lane ${lane} starts at [${origin}], expected [${expectedOrigin}]`);
        wrong.expect(rays.rays[base + RAY_FLOAT.tMin] === 0 && rays.rays[base + RAY_FLOAT.tMax] === Math.fround(RAY_UNBOUNDED), () => `lane ${lane} runs from ${rays.rays[base + RAY_FLOAT.tMin]} to ${rays.rays[base + RAY_FLOAT.tMax]}`);
        // 5e-5: Intel's D3D12 shaders give lengths up to 2.6e-5 from 1 (DECISIONS 2026-12-01, #138).
        wrong.expect(Math.abs(Math.hypot(...direction) - 1) < 5e-5, () => `lane ${lane}'s direction has length ${Math.hypot(...direction)}`);
        wrong.expect(dot(direction, surface.normal) > -1e-6, () => `lane ${lane}'s ray points into its surface`);
        const ray = { surface, level, direction };
        checked.push(ray);
        raysOfSlot.set(slot, [...(raysOfSlot.get(slot) ?? []), { lane, ray }]);
    }
    wrong.assertNone(`${what}: lanes`);

    // ---- counts: rays per first-cascade probe, then summed into the probes around them ----
    for (let slot = 0; slot < layout.cascades[0].capacity; slot++) {
        const expected = raysOfSlot.get(slot)?.length ?? 0;
        wrong.expect(countOf(0, slot) === expected, () => `first-cascade slot ${slot} counts ${countOf(0, slot)} rays, ${expected} start in its cell`);
        wrong.expect(record(0, slot, PROBE_RAYS_WORD.next) === expected, () => `first-cascade slot ${slot} handed out ${record(0, slot, PROBE_RAYS_WORD.next)} places for ${expected} rays`);
    }
    // For every probe: the slot of the probe around it, or undefined.
    const parentSlot = (cascade: number, slot: number): number | undefined => {
        if (cascade === layout.cascades.length - 1) return undefined;
        const { cell, level } = probes.cascades[cascade].record(slot);
        return slots[cascade + 1].get(keyOf(parentCell(cell), level));
    };
    const roots: number[] = [];
    let rootRays = 0;
    const rootRuns: [number, number][] = [];
    for (let cascade = layout.cascades.length - 1; cascade >= 0; cascade--) {
        const inside = new Map<number, number[]>();
        let rootCount = 0;
        for (const slot of slots[cascade].values()) {
            const parent = parentSlot(cascade, slot);
            if (parent === undefined) {
                rootCount += 1;
                rootRays += countOf(cascade, slot);
                rootRuns.push([offsetOf(cascade, slot), countOf(cascade, slot)]);
            } else {
                inside.set(parent, [...(inside.get(parent) ?? []), slot]);
            }
        }
        roots.unshift(rootCount);
        if (cascade === layout.cascades.length - 1) continue;
        // ---- runs: the probes inside a probe split its run, one after another ----
        for (const parent of slots[cascade + 1].values()) {
            const children = (inside.get(parent) ?? []).sort((a, b) => offsetOf(cascade, a) - offsetOf(cascade, b) || countOf(cascade, a) - countOf(cascade, b));
            const total = children.reduce((sum, slot) => sum + countOf(cascade, slot), 0);
            wrong.expect(countOf(cascade + 1, parent) === total, () => `cascade ${cascade + 1} slot ${parent} counts ${countOf(cascade + 1, parent)} rays, the probes inside it ${total}`);
            let next = offsetOf(cascade + 1, parent);
            for (const child of children) {
                wrong.expect(offsetOf(cascade, child) === next, () => `cascade ${cascade} slot ${child} starts its run at ${offsetOf(cascade, child)}, expected ${next} (inside cascade ${cascade + 1} slot ${parent})`);
                next = offsetOf(cascade, child) + countOf(cascade, child);
            }
        }
    }
    // The runs of probes with no probe around them tile the sequence from 0.
    rootRuns.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let next = 0;
    for (const [offset, count] of rootRuns) {
        wrong.expect(offset === next, () => `a run starts at ${offset}, the one before it ends at ${next}`);
        next = offset + count;
    }
    wrong.expect(rays.cursor === rootRays && rays.cursor === checked.length, () => `${rays.cursor} places handed out, ${rootRays} rays counted in the top probes, ${checked.length} rays traced`);
    wrong.assertNone(`${what}: counts and runs`);

    // ---- rays: a probe's rays are the places of its run, each once ----
    const jitter = frameJitter(frameNumber);
    for (const [slot, slotRays] of raysOfSlot) {
        const offset = offsetOf(0, slot);
        const lines = slotRays.map((_, place) => projectLine(rayPoint(offset + place, jitter), settings.directionFrame));
        const taken = new Set<number>();
        for (const { lane, ray } of slotRays) {
            const normal = ray.surface.normal;
            const place = lines.findIndex((line, index) => {
                if (taken.has(index)) return false;
                // A line at a right angle to the normal may be flipped either way.
                const flips = Math.abs(dot(line, normal)) < 1e-4 ? [line, [-line[0], -line[1], -line[2]] as Vec3] : [faceForward(line, normal)];
                // 5e-5, as rc-split-math's limit on a direction's component (DECISIONS 2026-12-01, #138).
                return flips.some((expected) => largestDifference(ray.direction, expected) < 5e-5);
            });
            wrong.expect(place >= 0, () => `lane ${lane}'s direction [${ray.direction}] is not a free place of its probe's run (slot ${slot}, from ${offset}, ${slotRays.length} rays)`);
            taken.add(place);
        }
    }
    wrong.assertNone(`${what}: ray directions`);
    return { rays: checked, roots };
}

// ---------------------------------------------------------------------------
// Scenes 1 and 2: a room, one ray a pixel and one ray per 3 x 3 pixels
// ---------------------------------------------------------------------------

async function roomChecks(device: GPUDevice, rayStride: number) {
    const store = await SplitRcProbes.create(device, withPageSettings({ spacing: 0.125, levelDistance: 1, levels: 5, blendingRadius: 1.25, maxProbes: 4096 }));
    const rays = await SplitRcRays.create(device, store, { rayStride });
    const screen = new TestScreen(device, 96, 64);
    try {
        const anchor: Vec3 = [400.3, 0, -212.9];
        const surfaces = roomSurfaces(anchor, screen.width, screen.height);
        const cameras = [asFloats([anchor[0], 0.9, anchor[2]]), asFloats([anchor[0], 0.9, anchor[2]]), asFloats([anchor[0] + 0.6, 0.9, anchor[2] + 0.35])];
        const traced: number[] = [];
        const tracedPixels = new Set<number>();
        let levels = new Set<number>();
        for (const [index, camera] of cameras.entries()) {
            const pixels = seenFrom(store.settings, surfaces, camera);
            const state = await frame(device, store, rays, screen, pixels, camera);
            const grid = rays.grid;
            assert(grid && grid.stride === rayStride && grid.columns === Math.ceil(screen.width / rayStride), `the ray grid is ${JSON.stringify(grid)}`);
            const result = checkFrame(`stride ${rayStride}, frame ${index + 1}`, store, grid, screen, pixels, camera, state);
            traced.push(result.rays.length);
            levels = new Set([...levels, ...result.rays.map(({ level }) => level)]);
            state.rays.sources.forEach((source) => source !== NO_RAY && tracedPixels.add(source));
            // Without a full pool only the last cascade's probes have no probe around them.
            assert(result.roots.slice(0, -1).every((count) => count === 0), `stride ${rayStride}: probes below the last cascade lack a probe around them: ${result.roots}`);
        }
        assert(levels.size >= 4, `the rays should come from four levels of detail, they come from ${levels.size}`);
        const lanes = rays.grid!.lanes;
        assert(traced.every((count) => count > lanes * 0.6), `too few lanes have rays: ${traced} of ${lanes}`);
        // A block's pixel changes from frame to frame, so three frames reach more pixels than one frame has lanes.
        if (rayStride > 1) assert(tracedPixels.size > lanes * 1.5, `three frames traced from ${tracedPixels.size} pixels with ${lanes} lanes`);
        return { lanes, raysPerFrame: traced, megabytes: rays.bytes / 2 ** 20 };
    } finally {
        screen.destroy();
        rays.dispose();
        store.dispose();
    }
}

// ---------------------------------------------------------------------------
// Scene 3: probes with no probe around them
// ---------------------------------------------------------------------------

async function orphanChecks(device: GPUDevice) {
    // 600 cells far apart need 600 probes in every cascade, and only the first has room (see rc-split-probes, section 6).
    const store = await SplitRcProbes.create(device, withPageSettings({ spacing: 0.25, levelDistance: 63, levels: 2, maxProbes: 1024 }));
    const rays = await SplitRcRays.create(device, store);
    const screen = new TestScreen(device, 60, 60);
    const { settings } = store;
    try {
        const camera = asFloats([1.3, 1.1, 0.7]);
        // Six pixels in each cell, so every first-cascade probe has a run of several rays.
        const pixels: Pixel[] = [];
        for (let index = 0; index < 600 * 6; index++) {
            const cell = Math.floor(index / 6);
            const within = 0.1 + 0.12 * (index % 6);
            pixels.push({
                position: asFloats([((cell % 30) - 15) * 8 * settings.spacing + within * settings.spacing, 0.025, (Math.floor(cell / 30) - 10) * 8 * settings.spacing + 0.1]),
                normal: [0, 1, 0],
            });
        }
        const state = await frame(device, store, rays, screen, pixels, camera);
        const result = checkFrame('probes without a probe around them', store, rays.grid!, screen, pixels, camera, state);
        const capacities = store.layout.cascades.map(({ capacity }) => capacity);
        // Each cascade holds what it can, so the rest of the cascade below has no probe around it.
        const expectedRoots = capacities.map((capacity, cascade) => (cascade === capacities.length - 1 ? capacity : Math.min(600, capacity) - capacities[cascade + 1]));
        assert(result.roots.every((count, cascade) => count === expectedRoots[cascade]), `expected ${expectedRoots} probes without a probe around them, got ${result.roots}`);
        assert(result.rays.length === 3600, `${result.rays.length} of 3,600 pixels traced a ray`);
        return { probesWithoutAParent: result.roots, rays: result.rays.length };
    } finally {
        screen.destroy();
        rays.dispose();
        store.dispose();
    }
}

/** Scene 3, second half: a first cascade with 64 slots asked for 150 cells. Pixels without a probe trace no ray. */
async function fullFirstCascadeChecks(device: GPUDevice) {
    const store = await SplitRcProbes.create(device, withPageSettings({ spacing: 0.25, levelDistance: 32, levels: 2, maxProbes: 64 }));
    const rays = await SplitRcRays.create(device, store);
    const screen = new TestScreen(device, 32, 24);
    try {
        const camera = asFloats([1.3, 1.1, 0.7]);
        const pixels = floorCells(store.settings, [-3, 0, -2], 15, 10);
        const state = await frame(device, store, rays, screen, pixels, camera);
        const result = checkFrame('a full first cascade', store, rays.grid!, screen, pixels, camera, state);
        const capacity = store.layout.cascades[0].capacity;
        // A pixel a cell: as many rays as cells that got a probe.
        assert(result.rays.length === capacity, `${result.rays.length} rays for ${capacity} probes`);
        return { pixels: pixels.length, rays: result.rays.length };
    } finally {
        screen.destroy();
        rays.dispose();
        store.dispose();
    }
}

// ---------------------------------------------------------------------------
// Scene 4: a wall exactly on a level's edge
// ---------------------------------------------------------------------------

async function levelEdgeChecks(device: GPUDevice) {
    const store = await SplitRcProbes.create(device, withPageSettings({ spacing: 0.125, levelDistance: 1, levels: 5, blendingRadius: 1.25, maxProbes: 4096 }));
    const rays = await SplitRcRays.create(device, store);
    const screen = new TestScreen(device, 16, 16);
    try {
        const traced: number[] = [];
        // A wall facing a camera at the origin, at exactly 2 and 4 times the first level's distance:
        // the edges between levels 1 and 2, and 2 and 3. Whichever side of the edge the GPU's log2
        // puts a pixel on, it has a probe in one of the two levels and must trace.
        for (const distance of [2, 4]) {
            const pixels: Pixel[] = [];
            for (let y = 0; y < screen.height; y++) {
                for (let x = 0; x < screen.width; x++) {
                    pixels.push({ position: asFloats([(x - 7.5) * 0.11, (y - 7.5) * 0.11, distance * store.settings.levelDistance]), normal: [0, 0, -1] });
                }
            }
            const state = await frame(device, store, rays, screen, pixels, [0, 0, 0]);
            const count = state.rays.sources.filter((source) => source !== NO_RAY).length;
            assert(count === pixels.length && state.rays.cursor === pixels.length, `a wall on the edge at ${distance} m traced ${count} of ${pixels.length} rays`);
            traced.push(count);
        }
        return { raysOnEachEdge: traced };
    } finally {
        screen.destroy();
        rays.dispose();
        store.dispose();
    }
}

// ---------------------------------------------------------------------------
// Scene 5: one ray generator through four screen sizes
// ---------------------------------------------------------------------------

async function resizeChecks(device: GPUDevice) {
    const store = await SplitRcProbes.create(device, withPageSettings({ spacing: 0.125, levelDistance: 1, levels: 5, blendingRadius: 1.25, maxProbes: 4096 }));
    const rays = await SplitRcRays.create(device, store, { rayStride: 2 });
    const anchor: Vec3 = [400.3, 0, -212.9];
    const camera = asFloats([anchor[0], 0.9, anchor[2]]);
    try {
        const lanes: number[] = [];
        // Smaller, back, and larger, with sizes that are no multiple of the stride.
        for (const [width, height] of [[96, 64], [61, 37], [96, 64], [130, 70]]) {
            const screen = new TestScreen(device, width, height);
            try {
                const pixels = seenFrom(store.settings, roomSurfaces(anchor, width, height), camera);
                const state = await frame(device, store, rays, screen, pixels, camera);
                const grid = rays.grid!;
                assert(grid.columns === Math.ceil(width / 2) && grid.rows === Math.ceil(height / 2), `the ray grid for ${width} x ${height} is ${JSON.stringify(grid)}`);
                const result = checkFrame(`resized to ${width} x ${height}`, store, grid, screen, pixels, camera, state);
                assert(result.rays.length > grid.lanes * 0.5, `${width} x ${height}: only ${result.rays.length} of ${grid.lanes} lanes have rays`);
                lanes.push(grid.lanes);
            } finally {
                screen.destroy();
            }
        }
        return { lanes };
    } finally {
        rays.dispose();
        store.dispose();
    }
}

// ---------------------------------------------------------------------------
// Scene 6: the share of last-cascade directions one frame fills
// ---------------------------------------------------------------------------

/**
 * The least share of a last-cascade probe's directions that one frame's rays
 * must fill, over what random directions would fill. Measured on the Apple
 * M5 Pro with about 970 rays a probe for 1,024 directions: Algorithm 3's
 * runs fill 76.9% against 61.0% for random, 1.26 times as many. With the
 * shader changed to draw random directions the page measured 60.8%, and with
 * each first-cascade probe drawing a run of its own that doesn't follow its
 * neighbours' (no nesting), 61.2%: both 1.00. The limit sits between.
 */
const LEAST_FILL_OVER_RANDOM = 1.15;

/** Points along each side of a bin when its share of a surface's side is measured. */
const SHARE_SAMPLES = 24;

/**
 * Each bin's share of the half sphere on a surface's side: the part of its
 * patch in front of the surface over the half sphere's area, from a grid of
 * points on the patch. The bins have equal areas, so each whole one is
 * 1 / (Θ²) of the half sphere.
 */
function sideShares(normal: Vec3, theta: number, frame: DirectionFrame): number[] {
    const columns = 2 * theta;
    return Array.from({ length: columns * theta }, (_, bin) => {
        const column = bin % columns;
        const row = Math.floor(bin / columns);
        let inFront = 0;
        for (let i = 0; i < SHARE_SAMPLES; i++) {
            for (let j = 0; j < SHARE_SAMPLES; j++) {
                const direction = decodeDirection([(column + (i + 0.5) / SHARE_SAMPLES) / columns, (row + (j + 0.5) / SHARE_SAMPLES) / theta], frame);
                if (direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2] > 0) inFront += 1;
            }
        }
        return inFront / (SHARE_SAMPLES * SHARE_SAMPLES) / (theta * theta);
    });
}

async function fillChecks(device: GPUDevice, normalAxis: 0 | 1 | 2) {
    const store = await SplitRcProbes.create(device, withPageSettings({}));
    const rays = await SplitRcRays.create(device, store);
    const screen = new TestScreen(device, 256, 192);
    const { settings } = store;
    try {
        // A plane 1.6 m in front of the camera, facing it along `normalAxis`, a pixel every 1.5 cm:
        // a last-cascade cell (0.5 m) holds about 1,100 pixels.
        const [across, along] = [0, 1, 2].filter((axis) => axis !== normalAxis);
        const cameraPlace = [0, 0, 0];
        cameraPlace[normalAxis] = 1.6;
        cameraPlace[across] = 12.3;
        cameraPlace[along] = -4.1;
        const camera = asFloats(cameraPlace);
        const normal = [0, 0, 0];
        normal[normalAxis] = 1;
        const surfaces: Pixel[] = [];
        for (let y = 0; y < screen.height; y++) {
            for (let x = 0; x < screen.width; x++) {
                const position = [0, 0, 0];
                position[normalAxis] = 0.004;
                position[across] = camera[across] + (x - screen.width / 2 + 0.5) * 0.015;
                position[along] = camera[along] + (y - screen.height / 2 + 0.5) * 0.015;
                surfaces.push({ position: asFloats(position), normal: normal as unknown as Vec3 });
            }
        }
        const pixels = seenFrom(settings, surfaces, camera);
        const state = await frame(device, store, rays, screen, pixels, camera);
        const result = checkFrame(`a dense plane facing axis ${normalAxis} at the default settings`, store, rays.grid!, screen, pixels, camera, state);

        // The directions each last-cascade probe got, by bin.
        const last = settings.cascades - 1;
        const theta = polarResolution(settings, last);
        const binsOfProbe = new Map<number, { rays: number; bins: Set<number> }>();
        for (const { surface, level, direction } of result.rays) {
            const key = keyOf(surfaceCell(settings, surface.position, surface.normal, level, last), level);
            const probe = binsOfProbe.get(key) ?? { rays: 0, bins: new Set<number>() };
            probe.rays += 1;
            probe.bins.add(binOf(direction, theta, settings.directionFrame));
            binsOfProbe.set(key, probe);
        }
        // Rays point to the plane's side. In the world frame a plane facing an axis has exactly half the
        // columns (x, y) or half the rows (z) of the direction map on its side: half the bins. Turned, a
        // plane cuts some bins in two; each bin's share of the side is then its share of the half sphere.
        const shares = sideShares(normal as unknown as Vec3, theta, settings.directionFrame);
        const reachable = shares.filter((share) => share > 0).length;
        let filled = 0;
        let randomWouldFill = 0;
        let probes = 0;
        let rayTotal = 0;
        for (const { rays: count, bins } of binsOfProbe.values()) {
            // Probes at the plane's edge get few rays, which fill few bins however they are spread.
            if (count < theta * theta / 2) continue;
            probes += 1;
            rayTotal += count;
            filled += bins.size / reachable;
            // Each random ray misses a bin with chance 1 minus the bin's share of the side.
            randomWouldFill += shares.reduce((sum, share) => sum + 1 - (1 - share) ** count, 0) / reachable;
        }
        assert(probes >= 12, `only ${probes} last-cascade probes have enough rays to measure`);
        const share = filled / probes;
        const randomShare = randomWouldFill / probes;
        assert(
            share > randomShare * LEAST_FILL_OVER_RANDOM,
            `plane facing axis ${normalAxis}: one frame fills ${(share * 100).toFixed(1)}% of a last-cascade probe's directions; random directions would fill ${(randomShare * 100).toFixed(1)}%`,
        );
        return {
            lastCascadeProbes: probes,
            directionsReachable: reachable,
            raysPerProbe: rayTotal / probes,
            filledShare: share,
            randomWouldFill: randomShare,
            megabytes: rays.bytes / 2 ** 20,
        };
    } finally {
        screen.destroy();
        rays.dispose();
        store.dispose();
    }
}

await runGpuTest(async ({ device }) => {
    const room = await roomChecks(device, 1);
    const roomEveryThirdPixel = await roomChecks(device, 3);
    const orphans = await orphanChecks(device);
    const fullFirstCascade = await fullFirstCascadeChecks(device);
    const levelEdge = await levelEdgeChecks(device);
    const resize = await resizeChecks(device);
    const fill = { floor: await fillChecks(device, 1), wallFacingX: await fillChecks(device, 0), wallFacingZ: await fillChecks(device, 2) };
    return { ranUnder: pageSettingsSummary(), room, roomEveryThirdPixel, orphans, fullFirstCascade, levelEdge, resize, fill };
});
