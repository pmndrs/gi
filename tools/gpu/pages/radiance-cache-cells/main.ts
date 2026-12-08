/**
 * EX.1: the radiance cache's world-cache cells debug view
 * (`RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells`, an `image` entry of
 * `technique.debugViews`) on a known scene, for both world caches: the
 * GI-1.2 hash grid (`worldCache: 'gi1-hash-grid'`) and SHaRC
 * (`worldCache: 'sharc'`).
 *
 * The scene is `cornell-box` from its manifest, at its first bookmark and
 * 1280 × 720, with the page's engine-free screen (primary rays through the
 * platform's tracer, radiance-cache-probes/screen.ts). For each cache the
 * page empties the cache (`resetHistory`), runs one frame and draws the view
 * ("young"), then runs `SETTLE_FRAMES` more and draws it again ("settled"),
 * through the debug view entry's own `encode`, and reads both images back.
 * At the defaults a Cornell box fills its cells in a frame or two, so the
 * page raises what counts as full (the hash grid's
 * `hashGridCacheMaxSampleCount`, SHaRC's `minSamples`, both real settings)
 * until the fill takes many frames to grow.
 *
 * The view's colours are exact by design (world-cache-cells-view.ts): black
 * where the screen has no surface, `WORLD_CACHE_CELLS_COLOURS.edge` on a
 * cell edge, a grey (equal channels) where the cache has no cell, and a
 * colour with unequal channels for a cell, on the heat ramp from blue (few
 * samples) to red (full) times a shade, so a cell's fill can be read back
 * from its hue. The checks, on each cache:
 *
 * 1. **Sky and surface:** every pixel the screen's depth says is sky is
 *    black, and no surface pixel is.
 * 2. **The cells sit where the cache puts them:** the edge pixels match the
 *    CPU's own edges, made from the same depth and normals through the CPU
 *    ports of the caches' cell-size rules (`hashGridCacheGetCellSize`,
 *    `sharcLevel` / `sharcCellSize`): a pixel is an edge when its right or
 *    lower neighbour, a surface too, lies in another cell of the pixel's own
 *    size along the surface (the axes other than the normal's dominant one).
 *    At least `EDGE_AGREEMENT` of the CPU's edges are drawn (recall), and of
 *    the drawn edges at least that share are the CPU's (precision). A view
 *    drawing cells of the wrong size or in the wrong place fails it.
 * 3. **The colours follow the cache's samples:** settled, at least
 *    `SETTLED_COVERAGE` of the surface (edges aside) shows a cell; the mean
 *    fill read back from the hues is at most `YOUNG_FILL_MAX` one frame
 *    after emptying, and at least `FILL_GROWTH` times that once settled. A
 *    view that ignored the cells' samples, or found no cells, fails it.
 *
 * The thresholds come from the first runs on the RTX 3060
 * (docs/decisions/2026-12-06-radiance-cache-cells-page-limits.md), with a
 * wide margin. The view's GPU time is reported, not gated (wall time
 * around one submit; correctness pages don't time).
 *
 * Run through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait --what "ex.1 cells" -- pnpm test:gpu --filter radiance-cache-cells --gpu nvidia`.
 */

import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { cameraRelativeInverseViewProjection } from '../../../../packages/cache/src/camera.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import { DEFAULT_RADIANCE_CACHE_SETTINGS } from '../../../../packages/cache/src/settings.ts';
import { RADIANCE_CACHE_DEBUG_VIEW } from '../../../../packages/cache/src/wgsl/debug.ts';
import { WORLD_CACHE_CELLS_COLOURS, WORLD_CACHE_CELLS_HEAT_STOPS } from '../../../../packages/cache/src/world-cache-cells-view.ts';
import { hashGridCacheCellSizeConstant, hashGridCacheGetCellSize, verticalFieldOfView } from '../../../../packages/cache/src/world-cache/hash-grid-cpu.ts';
import { sharcCellSize, sharcCellSizePerMetre, sharcLevel } from '../../../../packages/cache/src/world-cache/sharc/sharc-cpu.ts';
import { DEFAULT_SHARC_SETTINGS } from '../../../../packages/cache/src/world-cache/sharc/sharc-settings.ts';
import type { SceneManifest } from '../../../../scenes/src/manifest.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { describeScene, loadManifest } from '../ddgi-shared/harness.ts';
import { halves, readTexture } from '../radiance-cache-probes/readback.ts';
import { PageScreen, frameCamera, type PageCamera } from '../radiance-cache-probes/screen.ts';

const WIDTH = 1280;
const HEIGHT = 720;
/** Frames between the young and the settled view. */
const SETTLE_FRAMES = 60;
/** Check 2: the share of edges the CPU and the view must agree on, each way. */
const EDGE_AGREEMENT = 0.9;
/** Check 3: the least share of the surface (edges aside) showing a cell once settled. */
const SETTLED_COVERAGE = 0.5;
/** Check 3: the most mean fill one frame after the cache was emptied. */
const YOUNG_FILL_MAX = 0.5;
/** Check 3: the settled mean fill over the young one, at least. */
const FILL_GROWTH = 3;
/** What counts as a full cell on this page (file comment): the hash grid's sample cap, SHaRC's `minSamples`. */
const PAGE_FULL_CELL = { hashGridSamples: 1024, sharcMinSamples: 2048 } as const;
/** Check 3 reads the fill of one pixel in this many, in each direction. */
const FILL_SAMPLE_STRIDE = 3;

type Vec3 = [number, number, number];
type WorldCacheName = 'gi1-hash-grid' | 'sharc';

interface Run {
    readonly technique: RadianceCacheTechnique;
    readonly platform: GIPlatformImpl;
    readonly screen: PageScreen;
    frame(): void;
    dispose(): void;
}

function frameInput(camera: PageCamera): FrameInput {
    return { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(camera, WIDTH, HEIGHT) };
}

async function startRun(device: GPUDevice, worldCache: WorldCacheName, manifest: SceneManifest, camera: PageCamera): Promise<Run> {
    const platform = new GIPlatformImpl(device, { label: `radiance-cache-cells ${worldCache}` });
    const technique = platform.addTechnique(
        new RadianceCacheTechnique({ worldCache, hashGridCacheMaxSampleCount: PAGE_FULL_CELL.hashGridSamples, sharc: { minSamples: PAGE_FULL_CELL.sharcMinSamples } }),
    );
    platform.setOutput(technique);
    await platform.prepare();
    describeScene(platform, manifest);
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: `radiance-cache-cells ${worldCache}` });
        platform.encode(encoder, frameInput(camera));
        screen.encode(encoder, camera);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    // A frame places the scene; then the mesh trees, and a frame with them.
    frame();
    await platform.rays.whenBuilt();
    frame();
    await device.queue.onSubmittedWorkDone();
    if (platform.rays.building) throw new Error(`${worldCache}: the platform still reports trees building`);
    return {
        technique,
        platform,
        screen,
        frame,
        dispose() {
            screen.dispose();
            platform.dispose();
        },
    };
}

/** The view through the technique's own `debugViews` entry, read back as RGBA bytes, and the wall time of its submit. */
async function drawCellsView(device: GPUDevice, technique: RadianceCacheTechnique): Promise<{ pixels: Uint8Array; milliseconds: number }> {
    const entry = technique.debugViews.find((view) => view.id === RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells);
    if (!entry || entry.kind !== 'image') throw new Error(`the technique lists no image debug view with id ${RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells}`);
    const target = device.createTexture({ label: 'radiance-cache-cells view', size: [WIDTH, HEIGHT], format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    await device.queue.onSubmittedWorkDone();
    const started = performance.now();
    const encoder = device.createCommandEncoder({ label: 'radiance-cache-cells view' });
    entry.encode(encoder, target);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    const milliseconds = performance.now() - started;
    const pixels = await readTexture(device, target, 4, WIDTH, HEIGHT);
    target.destroy();
    return { pixels, milliseconds };
}

/** Each pixel's surface point from the screen's depth, as the kernel rebuilds it (camera-relative inverse, then the eye); null for the sky. */
function surfacePoints(depth: Float32Array, camera: PageCamera): (Vec3 | null)[] {
    const frame = frameCamera(camera, WIDTH, HEIGHT);
    const inverse = cameraRelativeInverseViewProjection(frame);
    const points: (Vec3 | null)[] = new Array(WIDTH * HEIGHT).fill(null);
    for (let y = 0; y < HEIGHT; y++) {
        for (let x = 0; x < WIDTH; x++) {
            const z = depth[y * WIDTH + x];
            if (z === 1) continue;
            const ndc = [(2 * (x + 0.5)) / WIDTH - 1, 2 * (1 - (y + 0.5) / HEIGHT) - 1, z, 1];
            const h = [0, 0, 0, 0];
            for (let row = 0; row < 4; row++) for (let column = 0; column < 4; column++) h[row] += inverse[column * 4 + row] * ndc[column];
            points[y * WIDTH + x] = [camera.position[0] + h[0] / h[3], camera.position[1] + h[1] / h[3], camera.position[2] + h[2] / h[3]];
        }
    }
    return points;
}

/** The CPU's cell size at a point, by the running cache's own rule at the page's settings. */
function cellSizeRule(worldCache: WorldCacheName, camera: PageCamera): (point: Vec3) => number {
    const projection = frameCamera(camera, WIDTH, HEIGHT).projection;
    const fovY = verticalFieldOfView(projection);
    const eye = camera.position;
    if (worldCache === 'gi1-hash-grid') {
        const constants = {
            cellSize: hashGridCacheCellSizeConstant(fovY, WIDTH, HEIGHT, DEFAULT_RADIANCE_CACHE_SETTINGS.hashGridCacheCellSize),
            minCellSize: DEFAULT_RADIANCE_CACHE_SETTINGS.hashGridCacheMinCellSize,
        };
        return (point) => hashGridCacheGetCellSize(point, eye, constants);
    }
    const constants = { eye, cellSizePerMetre: sharcCellSizePerMetre(fovY, HEIGHT, DEFAULT_SHARC_SETTINGS.cellPixels), minCell: DEFAULT_SHARC_SETTINGS.minCell };
    return (point) => sharcCellSize(sharcLevel(point, constants), DEFAULT_SHARC_SETTINGS.minCell);
}

/** The axis of a normal's largest component (ties to x, then y), as the kernel's `rcCellsTangentAxes` leaves it out. */
function dominantAxis(normal: Vec3): number {
    const [x, y, z] = normal.map(Math.abs);
    if (x >= y && x >= z) return 0;
    return y >= z ? 1 : 2;
}

/** The CPU's edge pixels: the right or lower neighbour, a surface, in another cell of the pixel's own size along the surface. */
function expectedEdges(points: (Vec3 | null)[], normals: Float32Array, cellSize: (point: Vec3) => number): Uint8Array {
    const edges = new Uint8Array(WIDTH * HEIGHT);
    for (let y = 0; y < HEIGHT; y++) {
        for (let x = 0; x < WIDTH; x++) {
            const point = points[y * WIDTH + x];
            if (!point) continue;
            const size = cellSize(point);
            const base = (y * WIDTH + x) * 4;
            const skipped = dominantAxis([normals[base], normals[base + 1], normals[base + 2]]);
            const cellOf = (at: Vec3): string => at.map((value, axis) => (axis === skipped ? 0 : Math.floor(value / size))).join(',');
            const own = cellOf(point);
            const right = x + 1 < WIDTH ? points[y * WIDTH + x + 1] : null;
            const below = y + 1 < HEIGHT ? points[(y + 1) * WIDTH + x] : null;
            if ((right && cellOf(right) !== own) || (below && cellOf(below) !== own)) edges[y * WIDTH + x] = 1;
        }
    }
    return edges;
}

interface ViewStats {
    readonly skyNotBlack: number;
    readonly surfaceBlack: number;
    readonly edgeRecall: number;
    readonly edgePrecision: number;
    /** Surface pixels off the edges that show a cell, over all surface pixels off the edges. */
    readonly coverage: number;
    /** The mean fill of the cells, read back from their hues (`fillOfColour`), over a sample of pixels. */
    readonly meanFill: number;
    readonly milliseconds: number;
}

/** The heat ramp (WORLD_CACHE_CELLS_HEAT_STOPS) at `FILL_STEPS + 1` fills, each colour over its largest channel. */
const FILL_STEPS = 256;
const RAMP: readonly Vec3[] = Array.from({ length: FILL_STEPS + 1 }, (_, step) => {
    const stops = WORLD_CACHE_CELLS_HEAT_STOPS;
    const scaled = (step / FILL_STEPS) * (stops.length - 1);
    const lower = Math.min(Math.floor(scaled), stops.length - 2);
    const blend = scaled - lower;
    const colour = stops[lower].map((value, channel) => value + (stops[lower + 1][channel] - value) * blend) as Vec3;
    const largest = Math.max(...colour);
    return colour.map((value) => value / largest) as Vec3;
});

/**
 * A cell pixel's fill, 0 to 1: the ramp's fill nearest its hue. The facing
 * shade scales every channel alike, so the colour over its largest channel
 * depends on the fill alone.
 */
function fillOfColour(r: number, g: number, b: number): number {
    const largest = Math.max(r, g, b);
    let best = 0;
    let bestDistance = Infinity;
    RAMP.forEach((ramp, step) => {
        const distance = (r / largest - ramp[0]) ** 2 + (g / largest - ramp[1]) ** 2 + (b / largest - ramp[2]) ** 2;
        if (distance < bestDistance) {
            bestDistance = distance;
            best = step;
        }
    });
    return best / FILL_STEPS;
}

function viewStats(pixels: Uint8Array, points: (Vec3 | null)[], edges: Uint8Array, milliseconds: number): ViewStats {
    const [edgeR, edgeG, edgeB] = WORLD_CACHE_CELLS_COLOURS.edge;
    let skyNotBlack = 0;
    let surfaceBlack = 0;
    let drawnEdges = 0;
    let cpuEdges = 0;
    let bothEdges = 0;
    let cells = 0;
    let empty = 0;
    let fillSum = 0;
    let fillCount = 0;
    for (let index = 0; index < WIDTH * HEIGHT; index++) {
        const r = pixels[index * 4];
        const g = pixels[index * 4 + 1];
        const b = pixels[index * 4 + 2];
        const black = r === 0 && g === 0 && b === 0;
        if (!points[index]) {
            if (!black) skyNotBlack++;
            continue;
        }
        if (black) surfaceBlack++;
        const drawnEdge = r === edgeR && g === edgeG && b === edgeB;
        if (drawnEdge) drawnEdges++;
        if (edges[index]) cpuEdges++;
        if (drawnEdge && edges[index]) bothEdges++;
        if (drawnEdge || black) continue;
        if (r === g && g === b) empty++;
        else {
            cells++;
            const x = index % WIDTH;
            const y = Math.floor(index / WIDTH);
            if (x % FILL_SAMPLE_STRIDE === 0 && y % FILL_SAMPLE_STRIDE === 0) {
                fillSum += fillOfColour(r, g, b);
                fillCount++;
            }
        }
    }
    return {
        skyNotBlack,
        surfaceBlack,
        edgeRecall: cpuEdges > 0 ? bothEdges / cpuEdges : 0,
        edgePrecision: drawnEdges > 0 ? bothEdges / drawnEdges : 0,
        coverage: cells + empty > 0 ? cells / (cells + empty) : 0,
        meanFill: fillCount > 0 ? Number((fillSum / fillCount).toFixed(4)) : 0,
        milliseconds: Number(milliseconds.toFixed(2)),
    };
}

/** The image on the page, for the runner's screenshot. */
function showImage(pixels: Uint8Array, caption: string, column: HTMLElement): void {
    const canvas = document.createElement('canvas');
    canvas.width = WIDTH;
    canvas.height = HEIGHT;
    canvas.style.width = '300px';
    canvas.style.display = 'block';
    canvas.getContext('2d')?.putImageData(new ImageData(Uint8ClampedArray.from(pixels), WIDTH, HEIGHT), 0, 0);
    const label = document.createElement('div');
    label.textContent = caption;
    label.style.font = '11px sans-serif';
    label.style.color = '#ddd';
    column.append(label, canvas);
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    // As a host would ask (requestGIDevice): the adapter's storage limits, and subgroups and timestamps when it has them.
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    window.addEventListener('pagehide', () => device.destroy(), { once: true });
    deviceErrors = watchDevice(device);
    const gallery = document.createElement('div');
    gallery.style.display = 'flex';
    gallery.style.gap = '8px';
    document.body.style.background = '#222';
    document.body.style.margin = '0';
    document.body.append(gallery);

    const manifest = loadManifest('cornell-box');
    const bookmark = manifest.cameras[0];
    const camera: PageCamera = { position: [...bookmark.position], target: [...bookmark.target], fovYDeg: bookmark.fovYDeg, near: 0.05, far: 100 };

    const results: Record<string, unknown> = {};
    const failures: string[] = [];
    for (const worldCache of ['gi1-hash-grid', 'sharc'] as const) {
        const run = await startRun(device, worldCache, manifest, camera);
        const fail = (message: string): void => void failures.push(`${worldCache}: ${message}`);
        try {
            if (run.technique.worldCacheInUse !== worldCache) fail(`the technique runs ${run.technique.worldCacheInUse}`);
            const depth = new Float32Array((await readTexture(device, run.screen.screen.depth, 4, WIDTH, HEIGHT)).buffer);
            const points = surfacePoints(depth, camera);
            const normals = halves(await readTexture(device, run.screen.screen.normal, 8, WIDTH, HEIGHT));
            const edges = expectedEdges(points, normals, cellSizeRule(worldCache, camera));

            run.technique.resetHistory();
            run.frame();
            const young = await drawCellsView(device, run.technique);
            for (let frame = 0; frame < SETTLE_FRAMES; frame++) run.frame();
            const settled = await drawCellsView(device, run.technique);

            const column = document.createElement('div');
            gallery.append(column);
            showImage(young.pixels, `${worldCache}: one frame after emptying`, column);
            showImage(settled.pixels, `${worldCache}: ${SETTLE_FRAMES} frames later`, column);

            const youngStats = viewStats(young.pixels, points, edges, young.milliseconds);
            const settledStats = viewStats(settled.pixels, points, edges, settled.milliseconds);
            results[worldCache] = { young: youngStats, settled: settledStats };

            for (const [name, stats] of [
                ['young', youngStats],
                ['settled', settledStats],
            ] as const) {
                // 1. Sky and surface.
                if (stats.skyNotBlack > 0) fail(`${name}: ${stats.skyNotBlack} sky pixels are not black`);
                if (stats.surfaceBlack > 0) fail(`${name}: ${stats.surfaceBlack} surface pixels are black`);
                // 2. The cells' edges where the CPU puts them.
                if (stats.edgeRecall < EDGE_AGREEMENT) fail(`${name}: only ${(stats.edgeRecall * 100).toFixed(1)}% of the CPU's cell edges are drawn (at least ${EDGE_AGREEMENT * 100}%)`);
                if (stats.edgePrecision < EDGE_AGREEMENT) fail(`${name}: only ${(stats.edgePrecision * 100).toFixed(1)}% of the drawn edges are the CPU's (at least ${EDGE_AGREEMENT * 100}%)`);
            }
            // 3. The colours follow the samples.
            if (settledStats.coverage < SETTLED_COVERAGE) fail(`settled: a cell on ${(settledStats.coverage * 100).toFixed(1)}% of the surface (at least ${SETTLED_COVERAGE * 100}%)`);
            if (youngStats.meanFill > YOUNG_FILL_MAX) fail(`young: mean fill ${youngStats.meanFill} one frame after emptying (at most ${YOUNG_FILL_MAX})`);
            if (settledStats.meanFill < FILL_GROWTH * youngStats.meanFill) fail(`settled: mean fill ${settledStats.meanFill}, under ${FILL_GROWTH} × the young ${youngStats.meanFill}`);
        } finally {
            run.dispose();
            await device.queue.onSubmittedWorkDone();
        }
    }
    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data: { width: WIDTH, height: HEIGHT, settleFrames: SETTLE_FRAMES, caches: results },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
