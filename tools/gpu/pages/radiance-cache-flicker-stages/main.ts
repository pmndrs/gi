/**
 * Issue #109: where the radiance cache's denoised flicker comes from. A
 * measurement (a manual page; nothing here is a gate):
 *
 *   node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --gpu nvidia --filter radiance-cache-flicker-stages
 *
 * `radiance-cache-stability` gives one number per scene: the mean per-pixel
 * change of the denoised irradiance from frame to frame (Sponza still 0.59%,
 * DDGI's bar 0.1%). This page takes that number apart, on the same view (the
 * scene's first bookmark, 1280 × 720, the `FrameScreen` drawn by primary
 * rays), camera still, after the same warm-up.
 *
 * **1. A time series per pixel.** Every second pixel each way, the raw
 * interpolated irradiance E and the denoised one, over `SERIES_FRAMES`
 * frames. From it, for each:
 * - *change*: mean |E_t - E_t-1| / max(E_t-1, 5% of the frame's mean), the
 *   stability page's number;
 * - *deviation*: the pixel's standard deviation over time / max(its mean,
 *   the same floor), averaged: how far a frame is from the pixel's own mean;
 * - *autocorrelation* of a pixel's E at lags of 1 to 32 frames (summed
 *   covariance over summed variance): 0 for noise that is new each frame,
 *   near 1 for a value that wanders slowly;
 * - *tiles*: the same change for the mean of each 16 × 16-pixel probe tile.
 *   Noise that is the same for a whole tile (a probe's) survives the mean;
 *   per-pixel noise (the interpolation's jitter) averages out by about 16;
 * - *concentration*: the share of the summed change the worst 5% of pixels hold.
 *
 * **2. One stage changed at a time** (`VARIANTS`): each a setting that
 * steadies or removes one source, with everything else at the defaults. A
 * stage matters by how much its variant moves the raw deviation and the
 * denoised change. With each: the share of pixels whose sample the
 * interpolation hints as not to keep, and how far each pixel's mean over the
 * series moves from the defaults'.
 *
 * **3. Cornell's outliers, camera moving** (the stability page's slide and
 * turn): the denoised change per pixel and frame, its largest values, and
 * how many of them sit within `EDGE_RADIUS` pixels of a pixel the
 * reprojection left out (a disocclusion) or of the screen's edge. Issue #194
 * adds what each outlier has about it (`OUTLIER_FLAGS`: its previous pixel on
 * a surface facing another way, a cut denoiser history, a raw jump too, ...)
 * against each flag's base rate, the change over the pixels whose previous
 * pixel is the same surface (`sameSurface`), and a picture of where the
 * outliers are. It found them all on the page's own correspondence: on a
 * crease, or between two facets of a faceted mesh (this screen's normals are
 * the triangles'), the nearest previous pixel is often the other face.
 *
 * **4. The worst pixels** (the defaults only): the 5% of pixels with the
 * largest denoised change against the rest, by what could set them apart:
 * how dark they are (the change is relative, with a floor at 5% of the
 * frame's mean), their raw deviation, whether the screen itself changes
 * under them from frame to frame with the camera still (depth), and whether
 * their samples are hinted as not to keep.
 *
 * **5. A screen that holds still.** This page's screen is drawn by primary
 * rays, and a ray passes a blended surface at random, a new pick each frame
 * (NOTES, T4.5): on Sponza the depth under 8% of the pixels changes from
 * frame to frame with the camera still, which three's own drawing never
 * does. So Sponza again with every blended material made a cutout (the
 * cache's rays then see cutouts too), still and moving.
 *
 * `VITE_RC_FLICKER_VARIANTS=defaults` runs the defaults alone; `stable`,
 * every variant on part 5's Sponza and nothing else; `moving`, part 3 alone
 * on Cornell and on part 5's Sponza; any other text, the defaults and the
 * variants whose name holds it. `VITE_RC_FLICKER_ONLY` (or `?only=`) picks one
 * scene: `sponza`, `two-room` or `cornell`.
 *
 * The screenshot shows Sponza's denoised change per pixel at the defaults
 * (black 0, white 2% a frame).
 */

import type { FrameInput } from '../../../../packages/core/src/platform/contract/frame.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { cameraRelativeInverseViewProjection } from '../../../../packages/cache/src/camera.ts';
import { halfBitsToFloat } from '../../../../packages/cache/src/capsaicin-math.ts';
import { DEFAULT_RADIANCE_CACHE_SETTINGS, type RadianceCacheSettings } from '../../../../packages/cache/src/settings.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import { SceneSync } from '../../../../packages/three/src/scene-sync.ts';
import { loadScene } from '../../../../apps/viewer/src/scene/load-scene.ts';
import { platformSkyEnvironment } from '../../../../scenes/src/sky/sky-image.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { describeScene, loadManifest, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { readTexture } from '../radiance-cache-probes/readback.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

const WIDTH = 1280;
const HEIGHT = 720;
/** The stability page's frames: before the world cache is measured on, then to settle the denoiser. */
const WARM_FRAMES = 60;
const CONVERGE_FRAMES = 90;
const SERIES_FRAMES = 96;
/** Every `STEP`th pixel each way goes into the time series. */
const STEP = 2;
const SERIES_WIDTH = WIDTH / STEP;
const SERIES_HEIGHT = HEIGHT / STEP;
const SERIES_PIXELS = SERIES_WIDTH * SERIES_HEIGHT;
/** The screen probes' tile, pixels (Capsaicin's probe size). */
const TILE = 16;
const LAGS = [1, 2, 4, 8, 16, 32] as const;
const DARK_FLOOR = 0.05;
/** Part 3: the moving camera of the stability page, and what counts as near an edge. */
const SLIDE_PER_FRAME = 0.25 / 60;
const TURN_PER_FRAME = 3 / 60;
const MOVING_FRAMES = 40;
const OUTLIER_CHANGE = 0.5;
const EDGE_RADIUS = 2;

type Vector = [number, number, number];

/** Part 2: one stage steadied or removed at a time, over the defaults. */
const VARIANTS: readonly (readonly [string, Partial<RadianceCacheSettings>])[] = [
    ['defaults', {}],
    ['interpolation jitter off', { interpolationJitter: false }],
    ['probe cells average 32 frames (8)', { historySampleCap: 32 }],
    ['probe filter off', { probeFilter: false }],
    ["probe filter with history (Capsaicin's)", { probeFilterHistory: true }],
    ['uniform probe rays (no guiding)', { rayGuidingUniformShare: 1 }],
    ['world cache cells average 64 samples (16)', { hashGridCacheMaxSampleCount: 64, hashGridCacheMaxMultibounceSampleCount: 64 }],
    ['no multibounce in the world cache', { useMultibounce: false }],
    ['sky light off', { environmentLightEnable: false }],
    ['denoiser without the history clamp', { denoiserHistoryClamp: 'none' }],
    ['denoiser change reset off', { denoiserChangeReset: false }],
    ['every change reset off (denoiser, probes, cells)', { denoiserChangeReset: false, probeChangeReset: false, cellChangeReset: false }],
];

const HALF_TABLE = Float32Array.from({ length: 65536 }, (_, bits) => halfBitsToFloat(bits));

/** The mean of rgb of an rgba16float read-back, per pixel. */
function meanRgb(bytes: Uint8Array): Float32Array {
    const words = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const out = new Float32Array(words.length / 4);
    for (let pixel = 0; pixel < out.length; pixel++) out[pixel] = (HALF_TABLE[words[pixel * 4]] + HALF_TABLE[words[pixel * 4 + 1]] + HALF_TABLE[words[pixel * 4 + 2]]) / 3;
    return out;
}

interface SeriesStatistics {
    /** Mean per-pixel relative change from the frame before (the stability page's number). */
    readonly change: number;
    /** Mean over pixels of (standard deviation over time) / max(mean over time, floor). */
    readonly deviation: number;
    /** Summed covariance at each lag over summed variance. */
    readonly autocorrelation: Record<string, number>;
    /** `change` of each 16 × 16 tile's mean E. */
    readonly tileChange: number;
    /** The share of the summed change the worst 5% of pixels hold. */
    readonly worstFivePercentShare: number;
}

/**
 * The statistics of a time series: `frames[t][i]` is subsampled pixel i's E
 * in frame t; `surface[i]` is 1 where the pixel shows a surface. Returns the
 * per-pixel mean change too, for the picture.
 */
function seriesStatistics(frames: readonly Float32Array[], surface: Uint8Array): { statistics: SeriesStatistics; changePerPixel: Float32Array } {
    const count = frames.length;
    let surfacePixels = 0;
    let total = 0;
    for (let pixel = 0; pixel < SERIES_PIXELS; pixel++) {
        if (!surface[pixel]) continue;
        surfacePixels++;
        for (let frame = 0; frame < count; frame++) total += frames[frame][pixel];
    }
    const floor = (DARK_FLOOR * total) / Math.max(surfacePixels * count, 1);
    const changePerPixel = new Float32Array(SERIES_PIXELS);
    let changeSum = 0;
    let deviationSum = 0;
    let varianceSum = 0;
    const covarianceSums = LAGS.map(() => 0);
    for (let pixel = 0; pixel < SERIES_PIXELS; pixel++) {
        if (!surface[pixel]) continue;
        let sum = 0;
        let change = 0;
        for (let frame = 0; frame < count; frame++) {
            const value = frames[frame][pixel];
            sum += value;
            if (frame > 0) change += Math.abs(value - frames[frame - 1][pixel]) / Math.max(frames[frame - 1][pixel], floor);
        }
        const mean = sum / count;
        let variance = 0;
        for (let frame = 0; frame < count; frame++) variance += (frames[frame][pixel] - mean) ** 2;
        variance /= count;
        LAGS.forEach((lag, index) => {
            let covariance = 0;
            for (let frame = lag; frame < count; frame++) covariance += (frames[frame][pixel] - mean) * (frames[frame - lag][pixel] - mean);
            covarianceSums[index] += covariance / (count - lag);
        });
        changePerPixel[pixel] = change / (count - 1);
        changeSum += changePerPixel[pixel];
        deviationSum += Math.sqrt(variance) / Math.max(mean, floor);
        varianceSum += variance;
    }
    // The same change for each probe tile's mean (tiles wholly on surfaces).
    const tilesX = Math.floor(WIDTH / TILE);
    const tilesY = Math.floor(HEIGHT / TILE);
    const perTile = TILE / STEP;
    let tileChangeSum = 0;
    let tiles = 0;
    const tileMean = (frame: Float32Array, tileX: number, tileY: number): number => {
        let sum = 0;
        for (let y = 0; y < perTile; y++) for (let x = 0; x < perTile; x++) sum += frame[(tileY * perTile + y) * SERIES_WIDTH + tileX * perTile + x];
        return sum / (perTile * perTile);
    };
    for (let tileY = 0; tileY < tilesY; tileY++) {
        for (let tileX = 0; tileX < tilesX; tileX++) {
            let whole = true;
            for (let y = 0; y < perTile && whole; y++) for (let x = 0; x < perTile; x++) if (!surface[(tileY * perTile + y) * SERIES_WIDTH + tileX * perTile + x]) whole = false;
            if (!whole) continue;
            let previous = tileMean(frames[0], tileX, tileY);
            let change = 0;
            for (let frame = 1; frame < count; frame++) {
                const current = tileMean(frames[frame], tileX, tileY);
                change += Math.abs(current - previous) / Math.max(previous, floor);
                previous = current;
            }
            tileChangeSum += change / (count - 1);
            tiles++;
        }
    }
    const sorted = Float32Array.from(changePerPixel).sort();
    let worst = 0;
    // Pixels off a surface hold 0 and sort first, so the top 5% of surface pixels are the array's last ones.
    for (let index = sorted.length - Math.ceil(surfacePixels * 0.05); index < sorted.length; index++) worst += sorted[index];
    const autocorrelation: Record<string, number> = {};
    LAGS.forEach((lag, index) => (autocorrelation[`lag ${lag}`] = Number((covarianceSums[index] / Math.max(varianceSum, 1e-30)).toFixed(3))));
    return {
        statistics: {
            change: Number((changeSum / surfacePixels).toFixed(5)),
            deviation: Number((deviationSum / surfacePixels).toFixed(5)),
            autocorrelation,
            tileChange: Number((tileChangeSum / Math.max(tiles, 1)).toFixed(5)),
            worstFivePercentShare: Number((worst / Math.max(changeSum, 1e-30)).toFixed(3)),
        },
        changePerPixel,
    };
}

/**
 * The cache's defaults as this page measured them (pmndrs/gi#109): on the GI-1.2 hash grid. No DDGI
 * volume is stacked here, so since `worldCache: 'auto'` became the default (P6.7) the defaults alone
 * would run SHaRC, and the page's stages (the grid's cells, its change resets) would describe another cache.
 */
const PAGE_DEFAULTS: RadianceCacheSettings = { ...DEFAULT_RADIANCE_CACHE_SETTINGS, worldCache: 'gi1-hash-grid' };

/** A scene on a platform with the radiance cache at the page's defaults, the page's screen, and a frame function. */
async function openScene(device: GPUDevice, id: string, loader: 'manifest' | 'viewer', blendedAsCutouts = false) {
    const manifest = loadManifest(id);
    const bookmark = manifest.cameras[0];
    const base: PageCamera = { position: [...bookmark.position], target: [...bookmark.target], fovYDeg: bookmark.fovYDeg, near: 0.05, far: 1000 };
    const platform = new GIPlatformImpl(device, { label: `radiance-cache-flicker-stages ${id}` });
    const technique = platform.addTechnique(new RadianceCacheTechnique({ worldCache: PAGE_DEFAULTS.worldCache }));
    platform.setOutput(technique);
    await platform.prepare();
    let beforeFrame = (): void => {};
    if (loader === 'viewer') {
        // Sponza through the viewer's loader, copied in by the three adapter's scene sync (the stability page's way).
        const loaded = await loadScene(manifest, () => {});
        const content = new Set<object>();
        loaded.content.traverse((object) => content.add(object));
        loaded.scene.traverse((object) => {
            if ((object as { isMesh?: boolean }).isMesh && !content.has(object)) object.userData.giContributes = false;
        });
        if (blendedAsCutouts) {
            // Part 5: every blended material (three's `transparent` without `alphaTest`, which rays pass
            // at random) becomes a cutout, which every ray passes or hits the same way each frame.
            const changed = new Set<string>();
            loaded.scene.traverse((object) => {
                const mesh = object as { isMesh?: boolean; material?: unknown };
                if (!mesh.isMesh) return;
                for (const material of (Array.isArray(mesh.material) ? mesh.material : [mesh.material]) as { transparent: boolean; alphaTest: number; depthWrite: boolean; needsUpdate: boolean; name: string }[]) {
                    if (!material.transparent || material.alphaTest > 0) continue;
                    material.transparent = false;
                    material.depthWrite = true;
                    material.alphaTest = 0.5;
                    material.needsUpdate = true;
                    changed.add(material.name);
                }
            });
            cutoutMaterials.push(...changed);
        }
        loaded.scene.updateMatrixWorld();
        const sync = new SceneSync(platform.scene, { device, warn: () => {} });
        sync.environment = platformSkyEnvironment(manifest);
        beforeFrame = () => sync.update(loaded.scene);
    } else {
        describeScene(platform, manifest);
    }
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    const state = { camera: base };
    const frame = (): void => {
        beforeFrame();
        const encoder = device.createCommandEncoder({ label: `radiance-cache-flicker-stages ${id}` });
        const input: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(state.camera, WIDTH, HEIGHT) };
        platform.encode(encoder, input);
        screen.encode(encoder, state.camera);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    const frames = async (count: number): Promise<void> => {
        for (let index = 0; index < count; index++) {
            frame();
            if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
        }
        await device.queue.onSubmittedWorkDone();
    };
    const readE = async (denoised: boolean): Promise<Float32Array> => {
        const probes = technique.probes;
        if (!probes) throw new Error('no probes after encodeScreen');
        const source = denoised ? probes.denoisedIrradiance : probes.irradiance;
        if (!source) throw new Error('no denoised irradiance with the denoiser on');
        return meanRgb(await readTexture(device, source, 8, WIDTH, HEIGHT));
    };
    /** The raw image's alpha: the interpolation's hint to the denoiser. */
    const readHint = async (): Promise<Float32Array> => {
        const probes = technique.probes;
        if (!probes) throw new Error('no probes after encodeScreen');
        const bytes = await readTexture(device, probes.irradiance, 8, WIDTH, HEIGHT);
        const words = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
        const out = new Float32Array(words.length / 4);
        for (let pixel = 0; pixel < out.length; pixel++) out[pixel] = HALF_TABLE[words[pixel * 4 + 3]];
        return out;
    };
    const readDepth = async (): Promise<Float32Array> => new Float32Array((await readTexture(device, screen.screen.depth, 4, WIDTH, HEIGHT)).buffer);
    const dispose = async (): Promise<void> => {
        screen.dispose();
        platform.dispose();
        await device.queue.onSubmittedWorkDone();
    };
    return { base, state, platform, technique, screen, frame, frames, readE, readHint, readDepth, dispose };
}

/** Part 5: the names of the blended materials made cutouts, for the report. */
const cutoutMaterials: string[] = [];

/** Every `STEP`th pixel each way. */
function subsample(image: Float32Array): Float32Array {
    const out = new Float32Array(SERIES_PIXELS);
    for (let y = 0; y < SERIES_HEIGHT; y++) for (let x = 0; x < SERIES_WIDTH; x++) out[y * SERIES_WIDTH + x] = image[y * STEP * WIDTH + x * STEP];
    return out;
}

/** Part 4: one group of pixels (the worst 5% by denoised change, or the rest). */
interface PixelGroup {
    readonly pixels: number;
    /** Mean denoised and raw change, and raw deviation, as `SeriesStatistics`. */
    readonly denoisedChange: number;
    readonly rawChange: number;
    readonly rawDeviation: number;
    /** The group's mean E over the scene's mean E, and the share of it under the 5% floor. */
    readonly brightness: number;
    readonly underFloorShare: number;
    /** The share whose depth differs between two frames at least once in the series (the camera is still). */
    readonly depthChangesShare: number;
    /** The share hinted as not to keep in the last frame. */
    readonly hintedShare: number;
    /**
     * From the denoiser's own state in the last frame (its debug delta mask): the share whose
     * history holds under 8 samples (it was dropped lately: the reprojection refused it), and the
     * mean |smoothed delta| / E, which shortens the history as it grows (1: down to 4 samples).
     */
    readonly youngHistoryShare: number;
    readonly deltaOverE: number;
}

interface VariantResult {
    /** Part 4, the defaults only. */
    readonly worst?: {
        readonly worstFivePercent: PixelGroup;
        readonly rest: PixelGroup;
        /** The pixels whose depth changes at least once in the series though the camera is still, and those whose depth never does. */
        readonly depthChanges: PixelGroup;
        readonly depthStill: PixelGroup;
    };
    readonly raw: SeriesStatistics;
    readonly denoised: SeriesStatistics;
    readonly meanE: number;
    /** The share of surface pixels whose sample was hinted as not to keep, in the last frame. */
    readonly hintedShare: number;
    /** Mean over pixels of |this variant's mean denoised E over the series - the defaults'| / max(the defaults', floor). */
    readonly meanAgainstDefaults: number;
}

/** Each pixel's mean over a series. */
function temporalMean(frames: readonly Float32Array[]): Float32Array {
    const mean = new Float32Array(SERIES_PIXELS);
    for (const frame of frames) for (let pixel = 0; pixel < SERIES_PIXELS; pixel++) mean[pixel] += frame[pixel] / frames.length;
    return mean;
}

/** Parts 1 and 2 on one scene. Returns each variant's statistics and the defaults' denoised change per pixel. */
async function stillVariants(
    device: GPUDevice,
    id: string,
    loader: 'manifest' | 'viewer',
    variants: typeof VARIANTS,
    blendedAsCutouts = false,
): Promise<{ results: Record<string, VariantResult>; picture: Float32Array; surface: Uint8Array }> {
    const scene = await openScene(device, id, loader, blendedAsCutouts);
    try {
        scene.frame();
        await scene.platform.rays.whenBuilt();
        const results: Record<string, VariantResult> = {};
        let picture: Float32Array | null = null;
        let surface: Uint8Array | null = null;
        let defaultsMean: Float32Array | null = null;
        for (const [name, settings] of variants) {
            Object.assign(scene.technique.settings, PAGE_DEFAULTS, settings);
            scene.technique.resetHistory();
            await scene.frames(WARM_FRAMES + CONVERGE_FRAMES);
            const depth = await scene.readDepth();
            const mask = new Uint8Array(SERIES_PIXELS);
            for (let y = 0; y < SERIES_HEIGHT; y++) for (let x = 0; x < SERIES_WIDTH; x++) mask[y * SERIES_WIDTH + x] = depth[y * STEP * WIDTH + x * STEP] === 1 ? 0 : 1;
            const raw: Float32Array[] = [];
            const denoised: Float32Array[] = [];
            let sum = 0;
            // Part 4 (the first variant, the defaults): whether the screen's depth changes under a pixel.
            const watchDepth = name === variants[0][0];
            const depthChanged = new Uint8Array(SERIES_PIXELS);
            let previousDepth: Float32Array | null = null;
            for (let index = 0; index < SERIES_FRAMES; index++) {
                scene.frame();
                await device.queue.onSubmittedWorkDone();
                raw.push(subsample(await scene.readE(false)));
                denoised.push(subsample(await scene.readE(true)));
                if (watchDepth) {
                    const frameDepth = subsample(await scene.readDepth());
                    if (previousDepth) for (let pixel = 0; pixel < SERIES_PIXELS; pixel++) if (frameDepth[pixel] !== previousDepth[pixel]) depthChanged[pixel] = 1;
                    previousDepth = frameDepth;
                }
            }
            let surfacePixels = 0;
            for (let pixel = 0; pixel < SERIES_PIXELS; pixel++) {
                if (!mask[pixel]) continue;
                surfacePixels++;
                sum += denoised[SERIES_FRAMES - 1][pixel];
            }
            const rawStatistics = seriesStatistics(raw, mask);
            const denoisedStatistics = seriesStatistics(denoised, mask);
            // The hint is the raw image's alpha (0: not to keep).
            const hint = await scene.readHint();
            let hinted = 0;
            for (let y = 0; y < SERIES_HEIGHT; y++) for (let x = 0; x < SERIES_WIDTH; x++) if (mask[y * SERIES_WIDTH + x] && hint[y * STEP * WIDTH + x * STEP] <= 0) hinted++;
            const mean = temporalMean(denoised);
            defaultsMean ??= mean;
            let defaultsSum = 0;
            for (let pixel = 0; pixel < SERIES_PIXELS; pixel++) if (mask[pixel]) defaultsSum += defaultsMean[pixel];
            const floor = (DARK_FLOOR * defaultsSum) / Math.max(surfacePixels, 1);
            let againstDefaults = 0;
            for (let pixel = 0; pixel < SERIES_PIXELS; pixel++) if (mask[pixel]) againstDefaults += Math.abs(mean[pixel] - defaultsMean[pixel]) / Math.max(defaultsMean[pixel], floor);
            let worst: VariantResult['worst'];
            if (watchDepth) {
                // The denoiser's delta mask (r32uint: two halves, the smoothed delta and (8 - samples) / 8 as snorm8).
                const deltaMaskTexture = (scene.technique as unknown as { denoiser: { denoiser: { debugDeltaMask?: GPUTexture } } | null }).denoiser?.denoiser.debugDeltaMask;
                if (!deltaMaskTexture) throw new Error('the denoiser has no debug delta mask');
                const deltaMaskBytes = await readTexture(device, deltaMaskTexture, 4, WIDTH, HEIGHT);
                const deltaMask = new Uint16Array(deltaMaskBytes.buffer, deltaMaskBytes.byteOffset, deltaMaskBytes.byteLength / 2);
                const order = Array.from({ length: SERIES_PIXELS }, (_, pixel) => pixel)
                    .filter((pixel) => mask[pixel] === 1)
                    .sort((a, b) => denoisedStatistics.changePerPixel[b] - denoisedStatistics.changePerPixel[a]);
                const cut = Math.ceil(order.length * 0.05);
                const sceneMean = defaultsSum / Math.max(surfacePixels, 1);
                const group = (pixels: readonly number[]): PixelGroup => {
                    let denoisedChange = 0;
                    let rawChange = 0;
                    let rawDeviation = 0;
                    let brightness = 0;
                    let underFloor = 0;
                    let depthChanges = 0;
                    let hintedPixels = 0;
                    let young = 0;
                    let deltaOverE = 0;
                    for (const pixel of pixels) {
                        denoisedChange += denoisedStatistics.changePerPixel[pixel];
                        rawChange += rawStatistics.changePerPixel[pixel];
                        let rawSum = 0;
                        for (const frame of raw) rawSum += frame[pixel];
                        const rawMean = rawSum / raw.length;
                        let variance = 0;
                        for (const frame of raw) variance += (frame[pixel] - rawMean) ** 2;
                        rawDeviation += Math.sqrt(variance / raw.length) / Math.max(rawMean, floor);
                        brightness += mean[pixel];
                        if (mean[pixel] < floor) underFloor++;
                        depthChanges += depthChanged[pixel];
                        const y = Math.floor(pixel / SERIES_WIDTH);
                        const x = pixel % SERIES_WIDTH;
                        if (hint[y * STEP * WIDTH + x * STEP] <= 0) hintedPixels++;
                        const full = y * STEP * WIDTH + x * STEP;
                        if (HALF_TABLE[deltaMask[full * 2 + 1]] > 0) young++;
                        deltaOverE += Math.abs(HALF_TABLE[deltaMask[full * 2]]) / Math.max(mean[pixel], floor);
                    }
                    const count = Math.max(pixels.length, 1);
                    return {
                        pixels: pixels.length,
                        denoisedChange: Number((denoisedChange / count).toFixed(5)),
                        rawChange: Number((rawChange / count).toFixed(5)),
                        rawDeviation: Number((rawDeviation / count).toFixed(5)),
                        brightness: Number((brightness / count / Math.max(sceneMean, 1e-30)).toFixed(4)),
                        underFloorShare: Number((underFloor / count).toFixed(4)),
                        depthChangesShare: Number((depthChanges / count).toFixed(4)),
                        hintedShare: Number((hintedPixels / count).toFixed(4)),
                        youngHistoryShare: Number((young / count).toFixed(4)),
                        deltaOverE: Number((deltaOverE / count).toFixed(4)),
                    };
                };
                worst = {
                    worstFivePercent: group(order.slice(0, cut)),
                    rest: group(order.slice(cut)),
                    depthChanges: group(order.filter((pixel) => depthChanged[pixel] === 1)),
                    depthStill: group(order.filter((pixel) => depthChanged[pixel] === 0)),
                };
            }
            results[name] = {
                worst,
                raw: rawStatistics.statistics,
                denoised: denoisedStatistics.statistics,
                meanE: Number((sum / Math.max(surfacePixels, 1)).toPrecision(5)),
                hintedShare: Number((hinted / Math.max(surfacePixels, 1)).toFixed(4)),
                meanAgainstDefaults: Number((againstDefaults / Math.max(surfacePixels, 1)).toFixed(5)),
            };
            if (!picture) {
                picture = denoisedStatistics.changePerPixel;
                surface = mask;
            }
        }
        Object.assign(scene.technique.settings, PAGE_DEFAULTS);
        return { results, picture: picture!, surface: surface! };
    } finally {
        await scene.dispose();
    }
}

/** The bookmark camera after `step` frames of the slow move (the stability page's). */
function movingCamera(base: PageCamera, step: number): PageCamera {
    const forward = [base.target[0] - base.position[0], base.target[1] - base.position[1], base.target[2] - base.position[2]];
    const flat = Math.hypot(forward[0], forward[2]) || 1;
    const right = [-forward[2] / flat, 0, forward[0] / flat];
    const position: Vector = [base.position[0] + right[0] * SLIDE_PER_FRAME * step, base.position[1], base.position[2] + right[2] * SLIDE_PER_FRAME * step];
    const angle = (TURN_PER_FRAME * step * Math.PI) / 180;
    const target: Vector = [position[0] + forward[0] * Math.cos(angle) + forward[2] * Math.sin(angle), position[1] + forward[1], position[2] - forward[0] * Math.sin(angle) + forward[2] * Math.cos(angle)];
    return { ...base, position, target };
}

/** World position of a pixel from a depth read-back and its camera (the stability page's). */
function worldOf(depth: Float32Array, camera: PageCamera): (x: number, y: number) => Vector {
    const frame = frameCamera(camera, WIDTH, HEIGHT);
    const inverse = cameraRelativeInverseViewProjection(frame);
    const eye = frame.position;
    return (x, y) => {
        const ndc = [(2 * (x + 0.5)) / WIDTH - 1, 2 * (1 - (y + 0.5) / HEIGHT) - 1, depth[y * WIDTH + x], 1];
        const h = [0, 1, 2, 3].map((row) => inverse[row] * ndc[0] + inverse[4 + row] * ndc[1] + inverse[8 + row] * ndc[2] + inverse[12 + row] * ndc[3]);
        return [eye[0] + h[0] / h[3], eye[1] + h[1] / h[3], eye[2] + h[2] / h[3]];
    };
}

/**
 * Issue #194: what each moving-camera outlier pixel-frame has about it. Each is a flag on its
 * own (an outlier may have several); `outlierFlags` counts each over the outliers and
 * `baseFlags` over every measured pixel-frame, so a flag that sets the outliers apart shows as
 * a share far above its base rate.
 */
const OUTLIER_FLAGS = {
    /**
     * The page's correspondence (nearest previous pixel, positions within 3 pixel sizes) lands
     * on a surface facing another way (normals' dot under 0.95, the denoiser's own test): the
     * change measured is between two surfaces, not one surface's change over time.
     */
    otherSurface: 1,
    /** Within `EDGE_RADIUS` pixels of a pixel the page's correspondence left out (a disocclusion). */
    nearDisocclusion: 2,
    /** Within `EDGE_RADIUS` pixels of the screen's edge. */
    nearScreenEdge: 4,
    /** The denoiser's reprojected history held under 8 samples this frame (its blur mask is on): it was cut. */
    youngHistory: 8,
    /** The interpolation hinted this frame's raw sample as not to keep (alpha 0). */
    hinted: 16,
    /** The raw (undenoised) E changed by over `OUTLIER_CHANGE` too, on the same correspondence. */
    rawJump: 32,
    /** The previous frame's denoised E is under the 5% floor (the floor sets the scale). */
    dark: 64,
    /** Within `EDGE_RADIUS` pixels of a depth edge in this frame (a neighbour over 10% nearer or farther). */
    nearDepthEdge: 128,
} as const;
type OutlierFlag = keyof typeof OUTLIER_FLAGS;

interface MovingReport {
    readonly meanChange: number;
    readonly p95Change: number;
    readonly pixels: number;
    /** Pixel-frames whose change is above `OUTLIER_CHANGE`. */
    readonly outliers: number;
    /** The share of the summed change they hold. */
    readonly outlierShareOfChange: number;
    /** The mean change without them. */
    readonly meanChangeWithoutOutliers: number;
    /** Of the outliers: within `EDGE_RADIUS` pixels of a left-out pixel (a disocclusion), of the screen's edge, neither. */
    readonly nearDisocclusion: number;
    readonly nearScreenEdge: number;
    readonly elsewhere: number;
    /** Of those elsewhere: the previous frame's E under 5% of the frame's mean (a dark pixel, where the floor sets the scale). */
    readonly elsewhereDark: number;
    readonly largest: number;
    /** Issue #194: each flag's share of the outliers, and of the summed outlier change. */
    readonly outlierFlags: Record<OutlierFlag, { readonly share: number; readonly changeShare: number }>;
    /** Each flag's share of every measured pixel-frame (the base rate). */
    readonly baseFlags: Record<OutlierFlag, number>;
    /** The mean and p95 change, and the outliers' share of it, over the pixel-frames whose correspondence stays on one surface (normals agree). */
    readonly sameSurface: { readonly meanChange: number; readonly p95Change: number; readonly outliers: number; readonly outlierShareOfChange: number };
    /** The raw (undenoised) mean change on the same correspondence, over every measured pixel-frame. */
    readonly rawMeanChange: number;
}

/** Linear view depth from the page camera's 0..1 depth (its projection: d = far (L - near) / ((far - near) L)). */
function linearDepth(depth: number, camera: PageCamera): number {
    return (camera.far * camera.near) / (camera.far - depth * (camera.far - camera.near));
}

/** The outlier picture's colours by the first flag that holds, in this order; white for none. */
const PICTURE_COLOURS: readonly (readonly [OutlierFlag, readonly [number, number, number]])[] = [
    ['otherSurface', [255, 40, 40]],
    ['nearDisocclusion', [255, 200, 0]],
    ['nearDepthEdge', [255, 120, 0]],
    ['youngHistory', [255, 0, 255]],
    ['dark', [0, 160, 255]],
];

/**
 * Part 3: the denoised change with the camera moving, and what its largest values are. Issue
 * #194 adds, per outlier pixel-frame, the flags of `OUTLIER_FLAGS`, the change over the
 * pixel-frames whose correspondence stays on one surface, and a picture of where the outliers are.
 */
async function movingOutliers(device: GPUDevice, id: string, loader: 'manifest' | 'viewer', blendedAsCutouts = false): Promise<MovingReport> {
    const scene = await openScene(device, id, loader, blendedAsCutouts);
    try {
        scene.frame();
        await scene.platform.rays.whenBuilt();
        scene.technique.resetHistory();
        // As the stability page: warm, then the denoiser's frames still at the bookmark but for the last 30, moving.
        await scene.frames(WARM_FRAMES + CONVERGE_FRAMES - 30);
        let step = 0;
        const advance = (): void => {
            scene.state.camera = movingCamera(scene.base, step++);
            scene.frame();
        };
        for (let index = 0; index < 30; index++) advance();
        await device.queue.onSubmittedWorkDone();
        const deltaMaskTexture = (): GPUTexture => {
            const texture = (scene.technique as unknown as { denoiser: { denoiser: { debugDeltaMask?: GPUTexture } } | null }).denoiser?.denoiser.debugDeltaMask;
            if (!texture) throw new Error('the denoiser has no debug delta mask');
            return texture;
        };
        const read = async () => {
            const velocityTexture = scene.screen.screen.velocity;
            if (!velocityTexture) throw new Error('the page screen has no velocity');
            const words = await readTexture(device, velocityTexture, 8, WIDTH, HEIGHT);
            const halves = new Uint16Array(words.buffer, words.byteOffset, words.byteLength / 2);
            const velocity = new Float32Array(WIDTH * HEIGHT * 2);
            for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) {
                velocity[pixel * 2] = HALF_TABLE[halves[pixel * 4]];
                velocity[pixel * 2 + 1] = HALF_TABLE[halves[pixel * 4 + 1]];
            }
            const normalBytes = await readTexture(device, scene.screen.screen.normal, 8, WIDTH, HEIGHT);
            const normalHalves = new Uint16Array(normalBytes.buffer, normalBytes.byteOffset, normalBytes.byteLength / 2);
            const normal = new Float32Array(WIDTH * HEIGHT * 3);
            for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) for (let axis = 0; axis < 3; axis++) normal[pixel * 3 + axis] = HALF_TABLE[normalHalves[pixel * 4 + axis]];
            // The denoiser's delta mask: the blur mask (high half) is (8 - reprojected samples) / 8, above 0 when the history was cut.
            const maskBytes = await readTexture(device, deltaMaskTexture(), 4, WIDTH, HEIGHT);
            const maskHalves = new Uint16Array(maskBytes.buffer, maskBytes.byteOffset, maskBytes.byteLength / 2);
            const youngHistory = new Uint8Array(WIDTH * HEIGHT);
            for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) youngHistory[pixel] = HALF_TABLE[maskHalves[pixel * 2 + 1]] > 0 ? 1 : 0;
            return {
                e: await scene.readE(true),
                raw: await scene.readE(false),
                hint: await scene.readHint(),
                depth: await scene.readDepth(),
                velocity,
                normal,
                youngHistory,
                camera: scene.state.camera,
            };
        };
        let previous = await read();
        let measured = 0;
        let changeSum = 0;
        let rawChangeSum = 0;
        let outlierSum = 0;
        let outliers = 0;
        let nearDisocclusion = 0;
        let nearScreenEdge = 0;
        let elsewhere = 0;
        let elsewhereDark = 0;
        let largest = 0;
        let sameSurfaceMeasured = 0;
        let sameSurfaceSum = 0;
        let sameSurfaceOutliers = 0;
        let sameSurfaceOutlierSum = 0;
        const flagNames = Object.keys(OUTLIER_FLAGS) as OutlierFlag[];
        const outlierFlagCount = Object.fromEntries(flagNames.map((name) => [name, 0])) as Record<OutlierFlag, number>;
        const outlierFlagChange = Object.fromEntries(flagNames.map((name) => [name, 0])) as Record<OutlierFlag, number>;
        const baseFlagCount = Object.fromEntries(flagNames.map((name) => [name, 0])) as Record<OutlierFlag, number>;
        const histogram = new Uint32Array(10001);
        const sameSurfaceHistogram = new Uint32Array(10001);
        /** Per pixel of the screen, the flags of the last outlier found there (0: none), for the picture. */
        const outlierPicture = new Uint8Array(WIDTH * HEIGHT);
        const outlierFound = new Uint8Array(WIDTH * HEIGHT);
        const nearAny = (mark: (x: number, y: number) => boolean, x: number, y: number): boolean => {
            for (let dy = -EDGE_RADIUS; dy <= EDGE_RADIUS; dy++) {
                for (let dx = -EDGE_RADIUS; dx <= EDGE_RADIUS; dx++) {
                    const nx = x + dx;
                    const ny = y + dy;
                    if (nx >= 0 && ny >= 0 && nx < WIDTH && ny < HEIGHT && mark(nx, ny)) return true;
                }
            }
            return false;
        };
        for (let index = 0; index < MOVING_FRAMES; index++) {
            advance();
            await device.queue.onSubmittedWorkDone();
            const current = await read();
            let previousSum = 0;
            let previousRawSum = 0;
            let previousCount = 0;
            for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) {
                if (previous.depth[pixel] === 1) continue;
                previousSum += previous.e[pixel];
                previousRawSum += previous.raw[pixel];
                previousCount++;
            }
            const floor = DARK_FLOOR * (previousSum / Math.max(previousCount, 1));
            const rawFloor = DARK_FLOOR * (previousRawSum / Math.max(previousCount, 1));
            const worldNow = worldOf(current.depth, current.camera);
            const worldBefore = worldOf(previous.depth, previous.camera);
            const pixelSize = (2 * Math.tan((current.camera.fovYDeg * Math.PI) / 360)) / HEIGHT;
            const viewDepth = new Float32Array(WIDTH * HEIGHT);
            for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) viewDepth[pixel] = current.depth[pixel] === 1 ? Infinity : linearDepth(current.depth[pixel], current.camera);
            // 1 where the reprojection finds no matching surface (the stability page's rule), then each pixel's change.
            const leftOut = new Uint8Array(WIDTH * HEIGHT);
            const change = new Float32Array(WIDTH * HEIGHT).fill(-1);
            const rawChange = new Float32Array(WIDTH * HEIGHT);
            const dark = new Uint8Array(WIDTH * HEIGHT);
            const otherSurface = new Uint8Array(WIDTH * HEIGHT);
            for (let y = 0; y < HEIGHT; y++) {
                for (let x = 0; x < WIDTH; x++) {
                    const pixel = y * WIDTH + x;
                    if (current.depth[pixel] === 1) continue;
                    const px = Math.trunc(((x + 0.5) / WIDTH - 0.5 * current.velocity[pixel * 2]) * WIDTH);
                    const py = Math.trunc(((y + 0.5) / HEIGHT + 0.5 * current.velocity[pixel * 2 + 1]) * HEIGHT);
                    if (px < 0 || py < 0 || px >= WIDTH || py >= HEIGHT || previous.depth[py * WIDTH + px] === 1) {
                        leftOut[pixel] = 1;
                        continue;
                    }
                    const now = worldNow(x, y);
                    const before = worldBefore(px, py);
                    const distance = Math.hypot(now[0] - current.camera.position[0], now[1] - current.camera.position[1], now[2] - current.camera.position[2]);
                    if (Math.hypot(now[0] - before[0], now[1] - before[1], now[2] - before[2]) > 3 * pixelSize * distance) {
                        leftOut[pixel] = 1;
                        continue;
                    }
                    const source = py * WIDTH + px;
                    const beforeE = previous.e[source];
                    change[pixel] = Math.abs(current.e[pixel] - beforeE) / Math.max(beforeE, floor);
                    rawChange[pixel] = Math.abs(current.raw[pixel] - previous.raw[source]) / Math.max(previous.raw[source], rawFloor);
                    if (beforeE < floor) dark[pixel] = 1;
                    let normalDot = 0;
                    for (let axis = 0; axis < 3; axis++) normalDot += current.normal[pixel * 3 + axis] * previous.normal[source * 3 + axis];
                    if (normalDot < 0.95) otherSurface[pixel] = 1;
                }
            }
            for (let y = 0; y < HEIGHT; y++) {
                for (let x = 0; x < WIDTH; x++) {
                    const pixel = y * WIDTH + x;
                    const value = change[pixel];
                    if (value < 0) continue;
                    changeSum += value;
                    rawChangeSum += rawChange[pixel];
                    measured++;
                    histogram[Math.min(Math.floor(value / 0.0005), histogram.length - 1)]++;
                    const depthEdge = (nx: number, ny: number): boolean => Math.abs(viewDepth[ny * WIDTH + nx] / viewDepth[pixel] - 1) > 0.1;
                    let flags = 0;
                    if (otherSurface[pixel]) flags |= OUTLIER_FLAGS.otherSurface;
                    const disocclusion = nearAny((nx, ny) => leftOut[ny * WIDTH + nx] === 1, x, y);
                    if (disocclusion) flags |= OUTLIER_FLAGS.nearDisocclusion;
                    const screenEdge = x < EDGE_RADIUS || y < EDGE_RADIUS || x >= WIDTH - EDGE_RADIUS || y >= HEIGHT - EDGE_RADIUS;
                    if (screenEdge) flags |= OUTLIER_FLAGS.nearScreenEdge;
                    if (current.youngHistory[pixel]) flags |= OUTLIER_FLAGS.youngHistory;
                    if (current.hint[pixel] <= 0) flags |= OUTLIER_FLAGS.hinted;
                    if (rawChange[pixel] > OUTLIER_CHANGE) flags |= OUTLIER_FLAGS.rawJump;
                    if (dark[pixel]) flags |= OUTLIER_FLAGS.dark;
                    if (nearAny(depthEdge, x, y)) flags |= OUTLIER_FLAGS.nearDepthEdge;
                    for (const name of flagNames) if (flags & OUTLIER_FLAGS[name]) baseFlagCount[name]++;
                    if (!otherSurface[pixel]) {
                        sameSurfaceMeasured++;
                        sameSurfaceSum += value;
                        sameSurfaceHistogram[Math.min(Math.floor(value / 0.0005), sameSurfaceHistogram.length - 1)]++;
                        if (value > OUTLIER_CHANGE) {
                            sameSurfaceOutliers++;
                            sameSurfaceOutlierSum += value;
                        }
                    }
                    if (value <= OUTLIER_CHANGE) continue;
                    outliers++;
                    outlierSum += value;
                    largest = Math.max(largest, value);
                    for (const name of flagNames) {
                        if (!(flags & OUTLIER_FLAGS[name])) continue;
                        outlierFlagCount[name]++;
                        outlierFlagChange[name] += value;
                    }
                    outlierPicture[pixel] = flags;
                    outlierFound[pixel] = 1;
                    if (disocclusion) nearDisocclusion++;
                    else if (screenEdge) nearScreenEdge++;
                    else {
                        elsewhere++;
                        if (dark[pixel]) elsewhereDark++;
                    }
                }
            }
            previous = current;
        }
        showOutlierPicture(`${id}${blendedAsCutouts ? ', blended as cutouts' : ''}, camera moving`, previous.e, previous.depth, outlierPicture, outlierFound);
        const p95Of = (bins: Uint32Array, count: number): number => {
            let running = 0;
            for (let bin = 0; bin < bins.length; bin++) {
                running += bins[bin];
                if (running >= 0.95 * count) return (bin + 1) * 0.0005;
            }
            return Infinity;
        };
        const pixels = measured;
        const share = (part: number, whole: number, digits = 4): number => Number((part / Math.max(whole, 1e-30)).toFixed(digits));
        return {
            meanChange: Number((changeSum / Math.max(pixels, 1)).toFixed(5)),
            p95Change: Number(p95Of(histogram, pixels).toFixed(4)),
            pixels,
            outliers,
            outlierShareOfChange: share(outlierSum, changeSum, 3),
            meanChangeWithoutOutliers: Number(((changeSum - outlierSum) / Math.max(pixels - outliers, 1)).toFixed(5)),
            nearDisocclusion,
            nearScreenEdge,
            elsewhere,
            elsewhereDark,
            largest: Number(largest.toFixed(2)),
            outlierFlags: Object.fromEntries(
                flagNames.map((name) => [name, { share: share(outlierFlagCount[name], outliers), changeShare: share(outlierFlagChange[name], outlierSum) }]),
            ) as MovingReport['outlierFlags'],
            baseFlags: Object.fromEntries(flagNames.map((name) => [name, share(baseFlagCount[name], pixels)])) as MovingReport['baseFlags'],
            sameSurface: {
                meanChange: Number((sameSurfaceSum / Math.max(sameSurfaceMeasured, 1)).toFixed(5)),
                p95Change: Number(p95Of(sameSurfaceHistogram, sameSurfaceMeasured).toFixed(4)),
                outliers: sameSurfaceOutliers,
                outlierShareOfChange: share(sameSurfaceOutlierSum, sameSurfaceSum, 3),
            },
            rawMeanChange: Number((rawChangeSum / Math.max(pixels, 1)).toFixed(5)),
        };
    } finally {
        await scene.dispose();
    }
}

/**
 * Issue #194: where the moving-camera outliers are. The last frame's denoised E in grey
 * (E / (E + the frame's mean)), and each pixel that held an outlier in any measured frame in the
 * colour of its first flag in `PICTURE_COLOURS` (white for none). The camera moves slowly (0.17 m
 * and 2° over the series), so the marks sit close to where they were found.
 */
function showOutlierPicture(title: string, e: Float32Array, depth: Float32Array, flags: Uint8Array, found: Uint8Array): void {
    let sum = 0;
    let count = 0;
    for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) {
        if (depth[pixel] === 1) continue;
        sum += e[pixel];
        count++;
    }
    const mean = sum / Math.max(count, 1);
    const canvas = document.createElement('canvas');
    canvas.width = WIDTH;
    canvas.height = HEIGHT;
    canvas.style.width = `${WIDTH / 2}px`;
    canvas.title = title;
    const context = canvas.getContext('2d')!;
    const image = context.createImageData(WIDTH, HEIGHT);
    for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) {
        let colour: readonly [number, number, number] = depth[pixel] === 1 ? [0, 0, 40] : [0, 0, 0].map(() => Math.round((e[pixel] / (e[pixel] + mean)) * 160)) as [number, number, number];
        if (found[pixel]) colour = PICTURE_COLOURS.find(([name]) => flags[pixel] & OUTLIER_FLAGS[name])?.[1] ?? [255, 255, 255];
        image.data.set([colour[0], colour[1], colour[2], 255], pixel * 4);
    }
    context.putImageData(image, 0, 0);
    const label = document.createElement('div');
    label.textContent = `${title}: outliers red on another surface, yellow near a disocclusion, orange near a depth edge, magenta a cut denoiser history, blue dark, white none of these`;
    document.body.append(label, canvas);
}

/** The denoised change per pixel as a grey picture: black 0, white 2% a frame. */
function showPicture(changePerPixel: Float32Array, surface: Uint8Array): void {
    const canvas = document.createElement('canvas');
    canvas.width = SERIES_WIDTH;
    canvas.height = SERIES_HEIGHT;
    const context = canvas.getContext('2d')!;
    const image = context.createImageData(SERIES_WIDTH, SERIES_HEIGHT);
    for (let pixel = 0; pixel < SERIES_PIXELS; pixel++) {
        const grey = Math.min(255, Math.round((changePerPixel[pixel] / 0.02) * 255));
        image.data[pixel * 4] = surface[pixel] ? grey : 0;
        image.data[pixel * 4 + 1] = surface[pixel] ? grey : 0;
        image.data[pixel * 4 + 2] = surface[pixel] ? grey : 40;
        image.data[pixel * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
    document.body.append(canvas);
}

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const environment = import.meta.env as Record<string, unknown>;
    // The runner opens pages without a query of its own, so the scene can be picked by the environment too.
    const only = new URLSearchParams(location.search).get('only') ?? (typeof environment.VITE_RC_FLICKER_ONLY === 'string' && environment.VITE_RC_FLICKER_ONLY !== '' ? environment.VITE_RC_FLICKER_ONLY : null);
    const wanted = environment.VITE_RC_FLICKER_VARIANTS;
    // 'defaults': the defaults alone; any other text: the defaults and the variants whose name holds it.
    const variants = typeof wanted !== 'string' || wanted === '' ? VARIANTS : VARIANTS.filter(([name], index) => index === 0 || (wanted !== 'defaults' && name.includes(wanted)));
    const data: Record<string, unknown> = { width: WIDTH, height: HEIGHT, seriesFrames: SERIES_FRAMES, step: STEP };
    if (wanted === 'moving') {
        // Issue #194: part 3 alone, on Cornell and on Sponza with the screen that holds still.
        if (!only || only === 'cornell') data['cornell-box moving'] = await movingOutliers(device, 'cornell-box', 'manifest');
        if (!only || only === 'sponza') data['sponza moving, blended materials as cutouts'] = await movingOutliers(device, 'sponza', 'viewer', true);
    } else if (wanted === 'stable') {
        // Part 2 again on the screen that holds still (part 5), where the stages show.
        data['sponza, blended materials as cutouts'] = (await stillVariants(device, 'sponza', 'viewer', VARIANTS, true)).results;
    } else if (!only || only === 'sponza') {
        const sponza = await stillVariants(device, 'sponza', 'viewer', variants);
        data.sponza = sponza.results;
        showPicture(sponza.picture, sponza.surface);
        // Part 5: the same view with a screen that holds still, and both with the camera moving.
        data['sponza, blended materials as cutouts'] = (await stillVariants(device, 'sponza', 'viewer', VARIANTS.slice(0, 1), true)).results;
        data.cutoutMaterials = [...new Set(cutoutMaterials)];
        data['sponza moving'] = await movingOutliers(device, 'sponza', 'viewer');
        data['sponza moving, blended materials as cutouts'] = await movingOutliers(device, 'sponza', 'viewer', true);
    }
    // two-room is under the bar: the defaults there say what a steady scene's series looks like.
    if (wanted !== 'stable' && wanted !== 'moving' && (!only || only === 'two-room')) data['two-room'] = (await stillVariants(device, 'two-room', 'manifest', VARIANTS.slice(0, 1))).results;
    if (wanted !== 'stable' && wanted !== 'moving' && (!only || only === 'cornell')) {
        data['cornell-box'] = (await stillVariants(device, 'cornell-box', 'manifest', VARIANTS.slice(0, 1))).results;
        data['cornell-box moving'] = await movingOutliers(device, 'cornell-box', 'manifest');
    }
    await drainDevice(device);
    reportGpuTest({ status: deviceErrors.length === 0 ? 'pass' : 'fail', data, adapter: summarizeAdapterInfo(device.adapterInfo, device.features), deviceErrors, startTime });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
