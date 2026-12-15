/**
 * P6.3, experiment E10: the world cache's second bounce read from a DDGI
 * volume stacked under the radiance cache (`secondBounce: 'fallback'`, what
 * the default `'auto'` picks when a world-space fallback is stacked;
 * `gi.setFallback(radianceCache, ddgi)`), against GI-1.2's second-bounce rays
 * (`'gi1-rays'`, the faithful baseline). Correctness checks with expected values
 * written before the run, and the lag after a light change as a measurement.
 *
 * **The furnace** (radiance-cache-world-cache's sections 8-13): a floor
 * (y = 0, facing up) and a ceiling (y = 3, facing down), 400 m wide, albedo
 * ρ = 0.5, a black sky, a sun straight down (E = 4) that casts no shadow, so it
 * lights the floor and never the ceiling's underside. The camera at (0, 2, 0)
 * looks down at (0, 0, -2): every probe is on the floor, and its rays that hit,
 * hit the ceiling. A ceiling cell has no direct light, so a ceiling probe ray
 * reads its cell's indirect value (or, shorter than its cell, its own sample:
 * register D38). The rays judged are those whose hit is within 8 m of the
 * camera (tiles under 2 m there, so no tile spans floor and ceiling). DDGI's
 * volume: 24 × 2 × 24 m at 1 m spacing around them (probes at y = 0.5, 1.5,
 * 2.5), every probe updated every frame.
 *
 * Expected, before the run (L_f1 = ρ E / π = 0.6366, the floor's direct light):
 *
 * 1. **gi1-rays:** the second bounce ρ L_f1 = ρ² E / π = 0.3183 (RC3.5).
 * 2. **fallback, DDGI with no bounce of its own** (`bounceEnergy` 0): DDGI's
 *    field is then the floor's direct light only, E = π L_f1 under the ceiling,
 *    so albedo / π × E is the same second bounce, 0.3183: the lookup itself is
 *    right (position, normal side, albedo / π).
 * 3. **fallback, DDGI as it ships** (`bounceEnergy` 1): DDGI's field holds
 *    every bounce, so the floor's light is L_f = L_f1 / (1 − ρ²) = 0.8488 and
 *    a ceiling cell's indirect value is every later bounce, ρ L_f = 0.4244 (the
 *    analytic every-bounce value). GI-1.2's estimate stops at the second.
 *
 * Sections 1-3 run DDGI at a fixed hysteresis of 0.97 for 600 frames (DDGI's
 * own convergence is its business; its furnace page shows the adaptive rule
 * needs 1,800), and require the near ceiling rays' mean within 2% (1) or 3%
 * (2, 3) of the expected value.
 *
 * 4-6. **Strips** (the furnace's floor as strips 5 cm wide every 10 cm, so
 *    half the rays from the ceiling miss into the black below): gi1-rays and
 *    fallback without DDGI's bounce read the second bounce ρ L_f1 × 1/2 =
 *    0.1592; with DDGI's bounce, every bounce: the strips' light is
 *    L_f1 / (1 − ρ² / 2) = 0.7276 and the ceiling's ρ / 2 × that = 0.1819.
 *    Same tolerances, but for 4 (gi1-rays), whose near rays' mean is
 *    recorded, not gated: since register D63 a far strip-floor cell that
 *    shares a hash column with the ceiling counts the ceiling's unlit hits,
 *    so it reads the strips' light × its floor share and GI-1.2's rays
 *    landing there bring less (0.974 × ρ L_f1 / 2).
 *
 * 1 and 4 (gi1-rays) also take the world-cache page's analytic gate (RC3.4,
 *    `second-bounce-landings.ts`): the second bounces from near ceiling cells
 *    landing on the floor (or a strip) in tiles under 2 m, which hold the
 *    floor alone, read ρ L_f1 = 0.3183 within 1%.
 *
 * 6b. **Every ray bypasses** (cells of 900 pixels, wider than the gap, as
 *    radiance-cache-world-cache's section 14): a probe ray shorter than its
 *    cell reads no cell, so with DDGI's bounce off it reads 0.3183 only through
 *    the bypass routing (the value added to its own probe ray). Within 3%.
 *
 * 6c. **Hits outside the field** (DDGI bounce off, its volume covering only
 *    x < 0): rays whose hit is at x < −2 m read the second bounce (within
 *    3%), rays whose hit is at x > +2 m, past the volume's fade, read under 2%
 *    of it: the fallback's coverage weighs its value, which outside every
 *    volume is the nearest volume's edge value, not 0.
 *
 * 6d. **The sky counted once** (RC3.4): an open floor under a constant sky L,
 *    with `environmentLightEnable` on: gi1-rays and the fallback both read ρ L
 *    (see `runSkyOnce`); again with the cells lit on a budget (P6.2, lever E8),
 *    whose `ShadeCells` draws from the same light mask.
 *
 * 7. **What runs:** with 'fallback' the frame has no second-bounce entry
 *    and no second-bounce shadow ray, and the cache reports 'fallback' in
 *    use, and 'auto' picks it; with nothing stacked, 'auto' traces rays
 *    without a warning, 'fallback' with multibounce off says nothing, and
 *    asked for 'fallback' with nothing stacked under it, the cache
 *    warns and traces GI-1.2's rays.
 *
 * 8. **Lag after a light change** (a measurement; DDGI at its defaults: the
 *    adaptive hysteresis and its change response, warm-up on): after 300
 *    frames, the light is doubled, and each frame after it the page reads the
 *    near-ceiling rays' mean (the furnace, sun doubled) or the mean of every
 *    probe ray that hits (two-room, its lamp doubled), and the mean indirect
 *    value of the live finest cells. Everything is linear in the one light, so
 *    the settled value after the change is twice the one before (the mean of
 *    the last 10 frames before it); the count is the first frame within 5% of
 *    that. Each scene with gi1-rays, with the fallback at an indirect cap of
 *    16 (Capsaicin's) and of 4 (`fallbackIndirectSampleCount`, the mode's
 *    default: DDGI's value carries no ray noise), and that with DDGI updating
 *    256 probes a frame instead of every probe.
 *
 * `VITE_E10_SECTIONS=accuracy` runs sections 1-7 only and `lag` section 8
 * only (for mutation runs); unset, all of them.
 *
 * 9. **Sponza's sun doubled** (a measurement; through the viewer's loader,
 *    the bookmark camera, DDGI on the manifest's volume, 19k probes, updating
 *    256 a frame): the mean of every probe ray that hits, each frame after
 *    the change, against its settled value (the mean of frames 280-300 after
 *    it; the sky and the point light don't double, so twice the old value is
 *    not the target): frames until within 5% of the settled value, and until
 *    95% of the step; GI-1.2's rays against the fallback (cap 4).
 *
 * **Quick and full forms** (2026-12-12, `tools/gpu/page-form.ts`): the full form above took 8
 * minutes on the RTX 3060 Laptop, most of it in sections 8 and 9, which are measurements (they fail
 * only on NaN, infinite or negative rays) and read the cache back every frame. By default the page
 * runs a quick form: sections 1-7 as they are, every gate with its tolerance and its 600 frames
 * (`ACCURACY_FRAMES` says why not fewer), then section 8 on one case, the furnace's sun
 * doubled with the fallback at its default cap, so a light change through DDGI's field is still
 * checked for bad values. `VITE_RC_DDGI_BOUNCE_FULL=1` (or `VITE_GPU_FULL=1`) runs the full form,
 * with `--timeout 3600000`.
 *
 * Since 2026-12-15 (issue 169) the quick form runs every section but cases 1 and 4 on a 640 × 360
 * screen (`QUICK_SCREEN`, a quarter of the pixels), with every cell size scaled with the height
 * (`cellPixels`: 16 pixels for GI-1.2's 32, 450 for 6b's 900), so cells, the tiles under 2 m and
 * 6b's bypassing rays are the same in metres. Those sections read DDGI's field, and their answers
 * matched the full screen's to 0.001 (RTX 3060, 2026-12-12; 6c's outside rays 1,448 and 6d's
 * gi1-rays near rays 1,163, still over the 1,000 the gates need). Cases 1 and 4 (gi1-rays, GI-1.2's
 * own second bounce) keep 1280 × 720: with a quarter of the probe rays per cell, far floor cells
 * read coarser levels more often (more of the column's unlit ceiling, register D63), so case 1's near
 * rays read 0.975 of ρ² E / π against 0.991 and a 2% gate, and case 4's landings in tiles under 2 m
 * fell to 789, under the 1,000 its gate needs. Section 8's lag (a measurement) also moved on the
 * small screen: its cells' indirect value took 101 frames to come within 5%, 27 at 1280 × 720.
 *
 * Correctness only, no timing (radiance-cache-ddgi-bounce-cost times it).
 * Through the lock:
 * `node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --filter radiance-cache-ddgi-bounce --gpu nvidia`.
 */

import type { LightHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { LightDescriptor } from '../../../../packages/core/src/platform/contract/scene.ts';
import type { Vec3 } from '../../../../packages/core/src/platform/contract/math.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import type { DDGISettings } from '../../../../packages/ddgi/src/settings.ts';
import { halfBitsToFloat, unpackHalf3 } from '../../../../packages/cache/src/capsaicin-math.ts';
import { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import type { RadianceCacheSettings } from '../../../../packages/cache/src/settings.ts';
import { HASH_GRID_COUNTER } from '../../../../packages/cache/src/world-cache/capacity.ts';
import type { HashGridCache } from '../../../../packages/cache/src/world-cache/hash-grid-cache.ts';
import { WORLD_CACHE_PROBE_RAY_BYTES, WORLD_CACHE_PROBE_RAYS_HEADER_BYTES } from '../../../../packages/cache/src/world-cache/world-cache.ts';
import { SceneSync } from '../../../../packages/three/src/scene-sync.ts';
import { loadScene } from '../../../../apps/viewer/src/scene/load-scene.ts';
import { platformSkyEnvironment } from '../../../../scenes/src/sky/sky-image.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { pageForm } from '../../page-form.ts';
import { describeScene, loadManifest, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';
import { readSecondBounceLandings } from '../radiance-cache-world-cache/second-bounce-landings.ts';

/** Quick or full (see the file's comment). */
const FORM = pageForm('VITE_RC_DDGI_BOUNCE_FULL');

/** A screen size, and the world cache's cell size on it in projected pixels (`hashGridCacheCellSize`). */
interface ScreenSize {
    readonly width: number;
    readonly height: number;
}
/** The full form's screen, and the quick form's for GI-1.2's own second bounce (cases 1 and 4). */
const FULL_SCREEN: ScreenSize = { width: 1280, height: 720 };
/** The quick form's screen for every other section: a quarter of the pixels (see the file's comment). */
const QUICK_SCREEN: ScreenSize = { width: 640, height: 360 };
/** The screen of every scenario in the full form, and of the ones in the quick form that don't keep the full screen. */
const PAGE_SCREEN = FORM === 'full' ? FULL_SCREEN : QUICK_SCREEN;
/**
 * A cell size given in pixels of the full screen, on `screen`: scaled with the height, so a cell
 * spans the same angle, and so the same metres at any distance (`hashGridCacheCellSizeConstant`
 * is tan(fovY × pixels / height)). The near rays (tiles under 2 m within NEAR_HIT_METRES) and the
 * bypassing rays of 6b are then the same as at 1280 × 720; a cell gets a quarter of the probe rays.
 */
function cellPixels(screen: ScreenSize, fullScreenPixels: number): number {
    return (fullScreenPixels * screen.height) / FULL_SCREEN.height;
}
/** GI-1.2's default cell, 32 pixels at 720 lines (gi1.h:58). */
const DEFAULT_CELL_PIXELS = 32;

const FURNACE = {
    camera: { position: [0, 2, 0], target: [0, 0, -2], fovYDeg: 60, near: 0.05, far: 1000 } as PageCamera,
    halfWidth: 200,
    ceilingY: 3,
    albedo: 0.5,
    sunIntensity: 4,
} as const;
/** The furnace's DDGI volume: probes at y = 0.5, 1.5 and 2.5, 1 m apart, around the near rays' hits. */
const FURNACE_VOLUME = { center: [0, 1.5, -4] as Vec3, size: [24, 2, 24] as Vec3, spacing: 1 };
/** The analytic gate on GI-1.2's second bounces landing on the floor in tiles under 2 m (the world-cache page's). */
const LANDING_TOLERANCE = 0.01;
/** Rays judged: their hit within this distance of the camera (tiles under 2 m). */
const NEAR_HIT_METRES = 8;
const STRIPS = { width: 0.05, period: 0.1, halfLength: 100, fill: 0.5 } as const;

/** The floor's direct light, ρ E / π. */
const FLOOR_DIRECT = (FURNACE.albedo * FURNACE.sunIntensity) / Math.PI;
const EXPECTED = {
    /** ρ L_f1 = ρ² E / π. */
    secondBounce: FURNACE.albedo * FLOOR_DIRECT,
    /** ρ L_f1 / (1 − ρ²): every bounce after the first. */
    everyBounce: (FURNACE.albedo * FLOOR_DIRECT) / (1 - FURNACE.albedo ** 2),
    /** ρ f L_f1. */
    stripsSecondBounce: FURNACE.albedo * STRIPS.fill * FLOOR_DIRECT,
    /** ρ f L_f1 / (1 − ρ² f). */
    stripsEveryBounce: (FURNACE.albedo * STRIPS.fill * FLOOR_DIRECT) / (1 - FURNACE.albedo ** 2 * STRIPS.fill),
} as const;

/**
 * DDGI for the accuracy sections: a fixed hysteresis so the field settles in 600 frames, every
 * probe each frame. The quick form keeps the 600: at 400 frames (2026-12-12, RTX) the strips read
 * 1.0069 and 1.0138 of their answer (cases 5 and 6) where 600 read 0.9949 and 0.9994 (one run
 * each, so not settled yet or a spread that large): either way fewer frames don't keep the margins
 * the tolerances were set on.
 */
const ACCURACY_FRAMES = 600;
const DDGI_ACCURACY: Partial<Omit<DDGISettings, 'volume' | 'volumes'>> = { adaptiveHysteresis: false, hysteresis: 0.97, warmUpPasses: 0 };
/** Probes updated a frame: every probe of the furnace's volume (1,875) and two-room's (1,134). */
const DDGI_UNITS = 2048;

const LAG_SETTLE_FRAMES = 300;
const LAG_MAX_FRAMES = 240;
const LAG_TOLERANCE = 0.05;
/** Which sections run: `accuracy` (1-7), `lag` (8) or all. */
const SECTIONS = String((import.meta.env as Record<string, unknown>).VITE_E10_SECTIONS ?? 'all');

const FURNACE_SUN: LightDescriptor = { type: 'directional', direction: [0, -1, 0], color: [1, 1, 1], intensity: FURNACE.sunIntensity, castsShadows: false, label: 'furnace sun' };

type Mode = 'gi1-rays' | 'fallback';

/** Section 6c's volume: the furnace's, cut at x = 0. */
const HALF_VOLUME = { center: [-6, 1.5, -4] as Vec3, size: [12, 2, 24] as Vec3, spacing: 1 };

interface Scenario {
    readonly platform: GIPlatformImpl;
    readonly technique: RadianceCacheTechnique;
    readonly ddgi: DDGITechnique | null;
    readonly cache: HashGridCache;
    readonly lights: readonly LightHandle[];
    readonly camera: PageCamera;
    readonly screen: ScreenSize;
    frame(): void;
    dispose(): void;
}

interface ScenarioOptions {
    readonly scene: { readonly kind: 'furnace'; readonly strips: boolean } | { readonly kind: 'manifest'; readonly id: string } | { readonly kind: 'openFloorSky' };
    readonly settings: Partial<RadianceCacheSettings>;
    /** DDGI stacked under the radiance cache, with these settings; null for none. */
    readonly ddgi: Partial<Omit<DDGISettings, 'volume' | 'volumes'>> | null;
    /** DDGI's probes a frame (default `DDGI_UNITS`). */
    readonly ddgiUnits?: number;
    /** The furnace's DDGI volume, when not `FURNACE_VOLUME`. */
    readonly volume?: { readonly center: Vec3; readonly size: Vec3; readonly spacing: number };
    /** The screen (default `PAGE_SCREEN`). */
    readonly screen?: ScreenSize;
    /** The cell size in pixels of the full screen (default GI-1.2's 32), scaled to `screen` by `cellPixels`. */
    readonly cellPixelsAtFullScreen?: number;
}

// ---- The scenes ---------------------------------------------------------------------------------

function quad(platform: GIPlatformImpl, label: string, corners: readonly Vec3[], normal: Vec3, albedo: number): void {
    const scene = platform.scene;
    const mesh = scene.createMesh({
        positions: new Float32Array(corners.flat()),
        normals: new Float32Array([...normal, ...normal, ...normal, ...normal]),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        label,
    });
    const material = scene.createMaterial({ albedo: [albedo, albedo, albedo], label });
    scene.createInstance({ mesh, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], label });
}

function stripFloor(platform: GIPlatformImpl): void {
    const { width, period, halfLength } = STRIPS;
    const count = Math.round((2 * halfLength) / period);
    const positions: number[] = [];
    const normals: number[] = [];
    const indices: number[] = [];
    for (let strip = 0; strip < count; strip++) {
        const z0 = -halfLength + strip * period;
        const z1 = z0 + width;
        const base = strip * 4;
        positions.push(-halfLength, 0, z1, halfLength, 0, z1, halfLength, 0, z0, -halfLength, 0, z0);
        normals.push(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0);
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    const scene = platform.scene;
    const mesh = scene.createMesh({ positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices), label: 'strip floor' });
    const material = scene.createMaterial({ albedo: [FURNACE.albedo, FURNACE.albedo, FURNACE.albedo], label: 'strip floor' });
    scene.createInstance({ mesh, materials: [material], transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], label: 'strip floor' });
}

function describeFurnace(platform: GIPlatformImpl, strips: boolean): LightHandle[] {
    const half = FURNACE.halfWidth;
    const y = FURNACE.ceilingY;
    if (strips) stripFloor(platform);
    else quad(platform, 'floor', [[-half, 0, half], [half, 0, half], [half, 0, -half], [-half, 0, -half]], [0, 1, 0], FURNACE.albedo);
    quad(platform, 'ceiling', [[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]], [0, -1, 0], FURNACE.albedo);
    const handles = [platform.scene.createLight(FURNACE_SUN)];
    platform.scene.setEnvironment({ type: 'color', color: [0, 0, 0], intensity: 1 });
    return handles;
}

// Section 6d's scene: radiance-cache-world-cache's open floor (section 15), a 400 m floor under a
// constant sky with nothing over it but a 4 m probe patch 50 m up, the camera under the patch.
const SKY_RADIANCE = 1.5;
const OPEN_FLOOR_CAMERA: PageCamera = { position: [0, 49, 0], target: [0, 50, 0], fovYDeg: 60, near: 0.05, far: 1000 };
const OPEN_FLOOR_VOLUME = { center: [0, 1.5, 0] as Vec3, size: [24, 2, 24] as Vec3, spacing: 1 };

function describeOpenFloorSky(platform: GIPlatformImpl): void {
    const half = FURNACE.halfWidth;
    quad(platform, 'floor', [[-half, 0, half], [half, 0, half], [half, 0, -half], [-half, 0, -half]], [0, 1, 0], FURNACE.albedo);
    quad(platform, 'probe patch', [[-2, 50, -2], [2, 50, -2], [2, 50, 2], [-2, 50, 2]], [0, -1, 0], FURNACE.albedo);
    platform.scene.setEnvironment({ type: 'color', color: [1, 1, 1], intensity: SKY_RADIANCE });
}

async function startScenario(device: GPUDevice, name: string, options: ScenarioOptions): Promise<Scenario> {
    const platform = new GIPlatformImpl(device, { label: `radiance-cache-ddgi-bounce ${name}` });
    const screenSize = options.screen ?? PAGE_SCREEN;
    const { width, height } = screenSize;
    const hashGridCacheCellSize = cellPixels(screenSize, options.cellPixelsAtFullScreen ?? DEFAULT_CELL_PIXELS);
    const technique = platform.addTechnique(new RadianceCacheTechnique({ worldCache: 'gi1-hash-grid', ...options.settings, hashGridCacheCellSize }));
    platform.setOutput(technique);
    const openFloor = options.scene.kind === 'openFloorSky';
    let camera: PageCamera = openFloor ? OPEN_FLOOR_CAMERA : FURNACE.camera;
    let volume = options.volume ?? (openFloor ? OPEN_FLOOR_VOLUME : { center: FURNACE_VOLUME.center, size: FURNACE_VOLUME.size, spacing: FURNACE_VOLUME.spacing });
    const manifest = options.scene.kind === 'manifest' ? loadManifest(options.scene.id) : null;
    if (manifest) {
        const bookmark = manifest.cameras[0];
        camera = { position: [...bookmark.position], target: [...bookmark.target], fovYDeg: bookmark.fovYDeg, near: 0.05, far: 1000 };
        volume = { center: manifest.volume.center, size: manifest.volume.size, spacing: manifest.volume.probeSpacing };
    }
    // The host-level arrangement E10 needs: DDGI attached beside the radiance cache and stacked
    // under it, so the platform encodes it first and hands its shading module to the cache.
    const ddgi = options.ddgi ? platform.addTechnique(new DDGITechnique({ ...options.ddgi, volume })) : null;
    if (ddgi) platform.setFallback(technique, ddgi);
    await platform.prepare();
    const lights: LightHandle[] = [];
    if (manifest) describeScene(platform, manifest, {}, lights);
    else if (openFloor) describeOpenFloorSky(platform);
    else lights.push(...describeFurnace(platform, options.scene.kind === 'furnace' && options.scene.strips));
    const screen = await PageScreen.create(platform, device, width, height);
    const frame = (): void => {
        const encoder = device.createCommandEncoder({ label: `radiance-cache-ddgi-bounce ${name}` });
        platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: options.ddgiUnits ?? DDGI_UNITS }, camera: frameCamera(camera, width, height) });
        screen.encode(encoder, camera);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    frame();
    await platform.rays.whenBuilt();
    frame();
    await device.queue.onSubmittedWorkDone();
    technique.resetHistory();
    const cache = technique.worldCache;
    if (!cache) throw new Error(`${name}: no world cache after prepare`);
    return {
        platform,
        technique,
        ddgi,
        cache,
        lights,
        camera,
        screen: screenSize,
        frame,
        dispose() {
            screen.dispose();
            platform.dispose();
        },
    };
}

async function runFrames(device: GPUDevice, scenario: Scenario, frames: number): Promise<void> {
    for (let index = 0; index < frames; index++) {
        scenario.frame();
        if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
    }
    await device.queue.onSubmittedWorkDone();
}

// ---- Reading back -------------------------------------------------------------------------------

async function readRange(device: GPUDevice, source: GPUBuffer, offset: number, byteLength: number): Promise<ArrayBuffer> {
    const size = Math.max(4, Math.ceil(byteLength / 4) * 4);
    const readback = device.createBuffer({ label: 'ddgi-bounce readback', size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder({ label: 'ddgi-bounce readback' });
    encoder.copyBufferToBuffer(source, offset, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const copy = readback.getMappedRange().slice(0, byteLength);
    readback.unmap();
    readback.destroy();
    return copy;
}

const HALF_TABLE = Float32Array.from({ length: 65536 }, (_, bits) => halfBitsToFloat(bits));

interface RayReading {
    /** Mean radiance (channel mean) of the rays that hit within NEAR_HIT_METRES of the camera, on the ceiling (furnace) or anywhere (manifest scenes). */
    readonly nearMean: number;
    readonly nearRays: number;
    /** Mean over every ray that hits. */
    readonly hitMean: number;
    readonly hitRays: number;
    /** Rays whose radiance is NaN, infinite or negative. */
    readonly bad: number;
}

async function readRays(device: GPUDevice, scenario: Scenario, furnace: boolean, keepHit: (hit: Vec3) => boolean = () => true): Promise<RayReading> {
    const probes = scenario.technique.probes;
    if (!probes) throw new Error('no probes after encodeScreen');
    const rayCount = new Uint32Array(await readRange(device, probes.probeRays, 0, 4))[0];
    const rayWords = new Uint32Array(await readRange(device, probes.probeRays, 0, WORLD_CACHE_PROBE_RAYS_HEADER_BYTES + rayCount * WORLD_CACHE_PROBE_RAY_BYTES));
    const rayFloats = new Float32Array(rayWords.buffer);
    const results = probes.rayScratch.rayResults;
    const radianceWords = new Uint32Array(await readRange(device, results.buffer, results.offset ?? 0, rayCount * 8));
    const eye = scenario.camera.position;
    let nearSum = 0;
    let nearRays = 0;
    let hitSum = 0;
    let hitRays = 0;
    let bad = 0;
    for (let ray = 0; ray < rayCount; ray++) {
        const base = (WORLD_CACHE_PROBE_RAYS_HEADER_BYTES + ray * WORLD_CACHE_PROBE_RAY_BYTES) / 4;
        const hitT = rayFloats[base + 6];
        if (!(hitT >= 0)) continue;
        const direction = unpackHalf3([rayWords[base + 4], rayWords[base + 5]]);
        const hit: Vec3 = [rayFloats[base] + hitT * direction[0], rayFloats[base + 1] + hitT * direction[1], rayFloats[base + 2] + hitT * direction[2]];
        const r = HALF_TABLE[radianceWords[ray * 2] & 0xffff];
        const g = HALF_TABLE[radianceWords[ray * 2] >>> 16];
        const b = HALF_TABLE[radianceWords[ray * 2 + 1] & 0xffff];
        const value = (r + g + b) / 3;
        if (!(Number.isFinite(value) && value >= 0)) {
            bad++;
            continue;
        }
        hitSum += value;
        hitRays++;
        const onCeiling = Math.abs(hit[1] - FURNACE.ceilingY) < 1e-3;
        if (furnace && !onCeiling) continue;
        if (Math.hypot(hit[0] - eye[0], hit[2] - eye[2]) > NEAR_HIT_METRES) continue;
        if (!keepHit(hit)) continue;
        nearSum += value;
        nearRays++;
    }
    return { nearMean: nearSum / Math.max(nearRays, 1), nearRays, hitMean: hitSum / Math.max(hitRays, 1), hitRays, bad };
}

/** The mean indirect value (channel mean of rgb / count) of the live tiles' finest cells that have one. */
async function meanIndirect(device: GPUDevice, cache: HashGridCache): Promise<{ mean: number; cells: number }> {
    const packed = cache.packedTiles;
    const count = new Uint32Array(await readRange(device, packed.count.buffer, packed.count.offset, 4))[0];
    if (count === 0) return { mean: 0, cells: 0 };
    const tiles = new Uint32Array(await readRange(device, cache.buffers.tileWords, packed.firstWord * 4, count * 4));
    const capacity = cache.capacity;
    const tileBytes = capacity.numCellsPerTile * 8;
    const staging = device.createBuffer({ label: 'ddgi-bounce tiles', size: count * tileBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const encoder = device.createCommandEncoder({ label: 'ddgi-bounce tiles' });
    const indirect = cache.layout.cellValues.valueIndirectBuffer;
    if (indirect === null) throw new Error('the world cache was prepared without multibounce: it has no indirect values (register D67)');
    const base = indirect * 8;
    tiles.forEach((tile, index) => encoder.copyBufferToBuffer(cache.buffers.cellValues, base + tile * tileBytes, staging, index * tileBytes, tileBytes));
    device.queue.submit([encoder.finish()]);
    const words = new Uint32Array(await readRange(device, staging, 0, count * tileBytes));
    staging.destroy();
    const finest = capacity.numCellsPerTileMip[0];
    let sum = 0;
    let cells = 0;
    for (let tile = 0; tile < count; tile++) {
        for (let cell = 0; cell < finest; cell++) {
            const word = (tile * capacity.numCellsPerTile + cell) * 2;
            const w = HALF_TABLE[words[word + 1] >>> 16];
            if (!(w > 0)) continue;
            const rgb = HALF_TABLE[words[word] & 0xffff] + HALF_TABLE[words[word] >>> 16] + HALF_TABLE[words[word + 1] & 0xffff];
            sum += rgb / 3 / w;
            cells++;
        }
    }
    return { mean: sum / Math.max(cells, 1), cells };
}

async function readCounters(device: GPUDevice, cache: HashGridCache): Promise<Uint32Array> {
    return new Uint32Array(await readRange(device, cache.buffers.tileWords, 0, 64 * 4));
}

const round = (value: number, digits = 4): number => Number(value.toFixed(digits));

// ---- Sections 1-6: the furnace and the strips ---------------------------------------------------

interface AccuracyCase {
    readonly name: string;
    readonly strips: boolean;
    readonly mode: Mode;
    /** DDGI's bounceEnergy (fallback only). */
    readonly ddgiBounce: number;
    readonly expected: number;
    /** The near ceiling rays' mean within this of `expected`; null: recorded, not gated (case 4). */
    readonly tolerance: number | null;
    /** The analytic gate on GI-1.2's landings in near floor tiles (gi1-rays only: the fallback traces no second bounce). */
    readonly landings?: boolean;
    /** More radiance-cache settings for the case. */
    readonly extra?: Partial<RadianceCacheSettings>;
    /** The cell size in pixels of the full screen, when not GI-1.2's 32 (scaled to the case's screen). */
    readonly cellPixelsAtFullScreen?: number;
    /**
     * Runs at 1280 × 720 in the quick form too: GI-1.2's own second bounce (gi1-rays), whose near
     * rays' mean and landings depend on how many probe rays reach each cell (see the file's comment).
     */
    readonly fullScreen?: true;
}

const ACCURACY_CASES: readonly AccuracyCase[] = [
    { name: '1 furnace, gi1-rays (second bounce)', strips: false, mode: 'gi1-rays', ddgiBounce: 1, expected: EXPECTED.secondBounce, tolerance: 0.02, landings: true, fullScreen: true },
    { name: '2 furnace, fallback, DDGI bounce off (second bounce)', strips: false, mode: 'fallback', ddgiBounce: 0, expected: EXPECTED.secondBounce, tolerance: 0.03 },
    { name: '3 furnace, fallback, DDGI bounce on (every bounce)', strips: false, mode: 'fallback', ddgiBounce: 1, expected: EXPECTED.everyBounce, tolerance: 0.03 },
    // The near rays' mean is recorded, not gated (the lead, 2026-11-23): since register D63 the
    // ceiling's unlit hits count, so a far strip-floor cell that shares a hash column with the ceiling
    // reads the strips' light times its floor share, and GI-1.2's rays landing there bring less
    // (measured 0.973-0.974 here and in radiance-cache-world-cache's strips). The gate is on the
    // landings in near floor tiles, which hold the strips alone (`landings`).
    { name: '4 strips, gi1-rays (second bounce)', strips: true, mode: 'gi1-rays', ddgiBounce: 1, expected: EXPECTED.stripsSecondBounce, tolerance: null, landings: true, fullScreen: true },
    { name: '5 strips, fallback, DDGI bounce off (second bounce)', strips: true, mode: 'fallback', ddgiBounce: 0, expected: EXPECTED.stripsSecondBounce, tolerance: 0.03 },
    { name: '6 strips, fallback, DDGI bounce on (every bounce)', strips: true, mode: 'fallback', ddgiBounce: 1, expected: EXPECTED.stripsEveryBounce, tolerance: 0.03 },
    // Cells of 900 pixels at 720 lines (3.7 m a metre away, wider than the 3 m gap): nearly every probe ray is
    // shorter than its cell, reads no cell, and gets its indirect light only through the bypass
    // routing (register D38), so a ray reading 0 there would pull the mean down.
    {
        name: '6b furnace, every ray bypasses, fallback, DDGI bounce off (second bounce)',
        strips: false,
        mode: 'fallback',
        ddgiBounce: 0,
        expected: EXPECTED.secondBounce,
        tolerance: 0.03,
        cellPixelsAtFullScreen: 900,
    },
];

/** Section 6c: the second bounce inside the half volume (x < −2 m), nothing past its fade (x > +2 m). */
async function runCoverage(device: GPUDevice, failures: string[]): Promise<Record<string, unknown>> {
    const name = '6c furnace, half the field, fallback, DDGI bounce off';
    const scenario = await startScenario(device, name, {
        scene: { kind: 'furnace', strips: false },
        settings: { secondBounce: 'fallback' },
        ddgi: { ...DDGI_ACCURACY, bounceEnergy: 0 },
        volume: HALF_VOLUME,
    });
    try {
        await runFrames(device, scenario, ACCURACY_FRAMES);
        const inside = await readRays(device, scenario, true, (hit) => hit[0] < -2);
        const outside = await readRays(device, scenario, true, (hit) => hit[0] > 2);
        const insideRatio = inside.nearMean / EXPECTED.secondBounce;
        const outsideRatio = outside.nearMean / EXPECTED.secondBounce;
        if (inside.nearRays < 1000 || outside.nearRays < 1000) failures.push(`${name}: too few rays (${inside.nearRays} inside, ${outside.nearRays} outside)`);
        if (Math.abs(insideRatio - 1) > 0.03) failures.push(`${name}: inside the field the rays read ${insideRatio.toFixed(4)} of the second bounce`);
        if (outsideRatio > 0.02) failures.push(`${name}: outside the field the rays read ${outsideRatio.toFixed(4)} of the second bounce, not about 0 (coverage not applied)`);
        if (scenario.cache.secondBounceInUse !== 'fallback') failures.push(`${name}: the cache ran ${scenario.cache.secondBounceInUse}`);
        return { insideRatio: round(insideRatio), insideRays: inside.nearRays, outsideRatio: round(outsideRatio), outsideRays: outside.nearRays };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

async function runAccuracy(device: GPUDevice, testCase: AccuracyCase, failures: string[]): Promise<Record<string, unknown>> {
    const scenario = await startScenario(device, testCase.name, {
        scene: { kind: 'furnace', strips: testCase.strips },
        settings: { secondBounce: testCase.mode, ...testCase.extra },
        screen: testCase.fullScreen ? FULL_SCREEN : PAGE_SCREEN,
        cellPixelsAtFullScreen: testCase.cellPixelsAtFullScreen,
        // gi1-rays runs DDGI too (stacked but not read), so both sides carry the same scene and passes.
        ddgi: { ...DDGI_ACCURACY, bounceEnergy: testCase.ddgiBounce },
    });
    try {
        await runFrames(device, scenario, ACCURACY_FRAMES);
        const rays = await readRays(device, scenario, true);
        const indirect = await meanIndirect(device, scenario.cache);
        const counters = await readCounters(device, scenario.cache);
        const landings = testCase.landings
            ? await readSecondBounceLandings(device, scenario.technique, scenario.cache, { camera: FURNACE.camera, width: scenario.screen.width, height: scenario.screen.height, ceilingY: FURNACE.ceilingY })
            : null;
        const ratio = rays.nearMean / testCase.expected;
        if (rays.nearRays < 1000) failures.push(`${testCase.name}: only ${rays.nearRays} near ceiling rays`);
        if (testCase.tolerance !== null && Math.abs(ratio - 1) > testCase.tolerance) {
            failures.push(`${testCase.name}: near ceiling rays read ${rays.nearMean.toFixed(4)}, expected ${testCase.expected.toFixed(4)} within ${testCase.tolerance * 100}% (ratio ${ratio.toFixed(4)})`);
        }
        if (rays.bad > 0) failures.push(`${testCase.name}: ${rays.bad} rays NaN, infinite or negative`);
        // The analytic gate: each landing in a near floor tile is ρ L_f1 (a strip is lit floor; the gaps are misses, left out).
        const landingRatio = landings ? landings.nearFloorLandings.mean / EXPECTED.secondBounce : null;
        if (landings) {
            const near = landings.nearFloorLandings;
            if (near.entries < 1000) failures.push(`${testCase.name}: only ${near.entries} second bounces land on the floor in tiles under 2 m`);
            else if (Math.abs(near.mean / EXPECTED.secondBounce - 1) > LANDING_TOLERANCE) {
                failures.push(`${testCase.name}: the second bounces landing on the floor in tiles under 2 m read ${near.mean.toFixed(4)}, rho L_f1 = ${EXPECTED.secondBounce.toFixed(4)} within ${LANDING_TOLERANCE * 100}%`);
            }
        }
        if (scenario.cache.secondBounceInUse !== testCase.mode) failures.push(`${testCase.name}: the cache ran ${scenario.cache.secondBounceInUse}, not ${testCase.mode}`);
        const secondBounceEntries = counters[HASH_GRID_COUNTER.visibilityCount1];
        if (testCase.mode === 'fallback' && secondBounceEntries !== 0) failures.push(`${testCase.name}: ${secondBounceEntries} second-bounce entries; 'fallback' traces none`);
        if (testCase.mode === 'gi1-rays' && secondBounceEntries === 0) failures.push(`${testCase.name}: no second-bounce entries with 'gi1-rays'`);
        return {
            screen: `${scenario.screen.width}x${scenario.screen.height}`,
            expected: round(testCase.expected),
            nearCeilingMean: round(rays.nearMean),
            ratio: round(ratio),
            meanGated: testCase.tolerance !== null,
            nearRays: rays.nearRays,
            ...(landings ? { nearFloorLandingsOverRhoLf: round(landingRatio ?? 0), nearFloorLandings: landings.nearFloorLandings.entries } : {}),
            cellIndirectMean: round(indirect.mean),
            cellsWithIndirect: indirect.cells,
            firstBounceEntries: counters[HASH_GRID_COUNTER.visibilityCount0],
            secondBounceEntries,
            shadowRays: counters[HASH_GRID_COUNTER.visibilityRayCount],
        };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

// ---- Section 6d: the sky counted once ------------------------------------------------------------

/**
 * 6d. **The sky, counted once** (RC3.4's sky light with E10): the open floor under a constant
 * sky L, no other light, `environmentLightEnable` on (its default). With GI-1.2's rays the sky
 * reaches a floor hit through the hit's own light sample (register D62) and the second bounce's
 * misses add nothing; with the fallback the cache's light choice leaves the sky out
 * (`hashGridCacheSamplesSky`) and DDGI's field, which holds the sky (E = πL on the open floor),
 * brings it as the hit's indirect light. Either way a floor probe ray reads ρ L (the patch hides
 * at most 0.2% of the sky), within 2% (gi1-rays) or 3% (fallback, DDGI's field); counting the
 * sky twice reads 2 ρ L. DDGI bounce off, so its field is the sky alone.
 *
 * P6.2 (lever E8, `cellShading: 'budgeted'` at 20,000 cells): `ShadeCells` lights the cells from
 * `HashGridCache_LightMask()` as `GenerateReservoirs` lights hits, so with GI-1.2's rays the
 * budgeted floor cells draw the sky (without it they'd read 0), and with the fallback they leave it
 * out (a floor hit then has no light to draw: a sample of 0, register D63), and DDGI's field brings
 * it once; the same tolerances.
 */
async function runSkyOnce(device: GPUDevice, mode: Mode, failures: string[], cellShading: 'per-hit' | 'budgeted' = 'per-hit'): Promise<Record<string, unknown>> {
    const name = `6d open floor under a sky, ${mode}${cellShading === 'budgeted' ? ', budgeted' : ''}`;
    const expected = FURNACE.albedo * SKY_RADIANCE;
    const settings: Partial<RadianceCacheSettings> = cellShading === 'budgeted' ? { secondBounce: mode, cellShading, cellShadingBudget: 20000 } : { secondBounce: mode };
    const scenario = await startScenario(device, name, { scene: { kind: 'openFloorSky' }, settings, ddgi: { ...DDGI_ACCURACY, bounceEnergy: 0 } });
    try {
        await runFrames(device, scenario, ACCURACY_FRAMES);
        const rays = await readRays(device, scenario, false);
        const ratio = rays.nearMean / expected;
        const tolerance = mode === 'fallback' ? 0.03 : 0.02;
        if (rays.nearRays < 1000) failures.push(`${name}: only ${rays.nearRays} near floor rays`);
        if (Math.abs(ratio - 1) > tolerance) failures.push(`${name}: near floor rays read ${rays.nearMean.toFixed(4)}, rho L = ${expected.toFixed(4)} within ${tolerance * 100}% (ratio ${ratio.toFixed(4)}; the sky twice reads 2)`);
        if (rays.bad > 0) failures.push(`${name}: ${rays.bad} rays NaN, infinite or negative`);
        if (scenario.cache.secondBounceInUse !== mode) failures.push(`${name}: the cache ran ${scenario.cache.secondBounceInUse}, not ${mode}`);
        return { expected: round(expected), nearFloorMean: round(rays.nearMean), ratio: round(ratio), nearRays: rays.nearRays };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

// ---- Section 7: nothing stacked ------------------------------------------------------------------

async function runNoFallback(device: GPUDevice, failures: string[]): Promise<Record<string, unknown>> {
    const warnings: string[] = [];
    const consoleWarn = console.warn;
    console.warn = (...args: unknown[]) => {
        warnings.push(args.map(String).join(' '));
        consoleWarn(...args);
    };
    const results: Record<string, unknown> = {};
    // Each case: what it asks, what is stacked, what must run, and whether a warning is due.
    const cases = [
        { name: "'fallback', nothing stacked", settings: { secondBounce: 'fallback' }, ddgi: null, runs: 'gi1-rays', warns: true },
        { name: "'auto', nothing stacked", settings: { secondBounce: 'auto' }, ddgi: null, runs: 'gi1-rays', warns: false },
        { name: "'auto', DDGI stacked", settings: { secondBounce: 'auto' }, ddgi: {}, runs: 'fallback', warns: false },
        { name: "'fallback', multibounce off", settings: { secondBounce: 'fallback', useMultibounce: false }, ddgi: null, runs: null, warns: false },
    ] as const;
    try {
        for (const testCase of cases) {
            warnings.length = 0;
            const scenario = await startScenario(device, `7 ${testCase.name}`, { scene: { kind: 'furnace', strips: false }, settings: testCase.settings, ddgi: testCase.ddgi });
            try {
                await runFrames(device, scenario, 4);
                const counters = await readCounters(device, scenario.cache);
                const warned = warnings.some((message) => message.includes('secondBounce'));
                const inUse = scenario.cache.secondBounceInUse;
                if (inUse !== testCase.runs) failures.push(`7 ${testCase.name}: the cache ran ${inUse}, not ${testCase.runs}`);
                if (warned !== testCase.warns) failures.push(`7 ${testCase.name}: ${warned ? 'a warning, none due' : 'no warning that the fallback is missing'}`);
                if (testCase.runs === 'gi1-rays' && counters[HASH_GRID_COUNTER.visibilityCount1] === 0) failures.push(`7 ${testCase.name}: no second-bounce ray was traced`);
                if (testCase.runs !== 'gi1-rays' && counters[HASH_GRID_COUNTER.visibilityCount1] !== 0) failures.push(`7 ${testCase.name}: second-bounce rays traced`);
                results[testCase.name] = { inUse, secondBounceEntries: counters[HASH_GRID_COUNTER.visibilityCount1], warned, listBytes: scenario.cache.rayLists?.buffer.size ?? 0 };
            } finally {
                scenario.dispose();
                await device.queue.onSubmittedWorkDone();
            }
        }
    } finally {
        console.warn = consoleWarn;
    }
    return results;
}

// ---- Section 8: lag after a light change ---------------------------------------------------------

interface LagCase {
    readonly name: string;
    readonly scene: ScenarioOptions['scene'];
    readonly settings: Partial<RadianceCacheSettings>;
    readonly ddgiUnits?: number;
}

const LAG_SCENES: readonly { readonly label: string; readonly scene: ScenarioOptions['scene'] }[] = [
    { label: 'furnace, sun doubled', scene: { kind: 'furnace', strips: false } },
    { label: 'two-room, lamp doubled', scene: { kind: 'manifest', id: 'two-room' } },
];
const LAG_SETTINGS: readonly { readonly label: string; readonly settings: Partial<RadianceCacheSettings>; readonly ddgiUnits?: number }[] = [
    { label: 'gi1-rays', settings: { secondBounce: 'gi1-rays' } },
    { label: 'fallback, indirect cap 16', settings: { secondBounce: 'fallback', fallbackIndirectSampleCount: 16 } },
    { label: 'fallback (indirect cap 4)', settings: { secondBounce: 'fallback' } },
    { label: 'fallback (indirect cap 4), DDGI 256 probes a frame', settings: { secondBounce: 'fallback' }, ddgiUnits: 256 },
];

function framesToSettle(series: readonly number[], target: number): number | null {
    const index = series.findIndex((value) => Math.abs(value / target - 1) <= LAG_TOLERANCE);
    return index < 0 ? null : index + 1;
}

async function runLag(device: GPUDevice, lagCase: LagCase, failures: string[]): Promise<Record<string, unknown>> {
    const furnace = lagCase.scene.kind === 'furnace';
    // DDGI at its defaults (the adaptive hysteresis, the change response, the warm-up).
    const scenario = await startScenario(device, lagCase.name, { scene: lagCase.scene, settings: lagCase.settings, ddgi: {}, ddgiUnits: lagCase.ddgiUnits });
    try {
        await runFrames(device, scenario, LAG_SETTLE_FRAMES - 10);
        const before: { rays: number; cells: number }[] = [];
        for (let index = 0; index < 10; index++) {
            scenario.frame();
            await device.queue.onSubmittedWorkDone();
            const rays = await readRays(device, scenario, furnace);
            before.push({ rays: furnace ? rays.nearMean : rays.hitMean, cells: (await meanIndirect(device, scenario.cache)).mean });
        }
        const baseRays = before.reduce((sum, value) => sum + value.rays, 0) / before.length;
        const baseCells = before.reduce((sum, value) => sum + value.cells, 0) / before.length;
        const light = scenario.lights[0];
        const intensity = furnace ? FURNACE.sunIntensity : loadManifest('two-room').lights[0].intensity;
        scenario.platform.scene.updateLight(light, { intensity: 2 * intensity });
        const raySeries: number[] = [];
        const cellSeries: number[] = [];
        let bad = 0;
        for (let index = 0; index < LAG_MAX_FRAMES; index++) {
            scenario.frame();
            await device.queue.onSubmittedWorkDone();
            const rays = await readRays(device, scenario, furnace);
            bad += rays.bad;
            raySeries.push(furnace ? rays.nearMean : rays.hitMean);
            cellSeries.push((await meanIndirect(device, scenario.cache)).mean);
        }
        if (bad > 0) failures.push(`${lagCase.name}: ${bad} rays NaN, infinite or negative after the change`);
        const pick = (series: readonly number[]) => [1, 2, 5, 10, 20, 40, 80, 160, 240].map((frame) => `${frame}: ${round(series[frame - 1] / (2 * (series === raySeries ? baseRays : baseCells)), 3)}`).join(', ');
        return {
            baseRays: round(baseRays),
            baseCellIndirect: round(baseCells),
            raysFramesToWithin5: framesToSettle(raySeries, 2 * baseRays),
            cellIndirectFramesToWithin5: framesToSettle(cellSeries, 2 * baseCells),
            raysOverTarget: pick(raySeries),
            cellIndirectOverTarget: pick(cellSeries),
        };
    } finally {
        scenario.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

// ---- Section 9: Sponza's sun doubled ---------------------------------------------------------------

const SPONZA_SETTLED_FRAMES = 300;
const SPONZA_DDGI_UNITS = 256;

async function runSponzaLag(device: GPUDevice, label: string, settings: Partial<RadianceCacheSettings>, failures: string[]): Promise<Record<string, unknown>> {
    const manifest = loadManifest('sponza');
    const bookmark = manifest.cameras[0];
    const camera: PageCamera = { position: [...bookmark.position], target: [...bookmark.target], fovYDeg: bookmark.fovYDeg, near: 0.05, far: 1000 };
    const platform = new GIPlatformImpl(device, { label: `radiance-cache-ddgi-bounce sponza ${label}` });
    const technique = platform.addTechnique(new RadianceCacheTechnique({ worldCache: 'gi1-hash-grid', ...settings, hashGridCacheCellSize: cellPixels(PAGE_SCREEN, DEFAULT_CELL_PIXELS) }));
    platform.setOutput(technique);
    const ddgi = platform.addTechnique(new DDGITechnique({ volume: { center: manifest.volume.center, size: manifest.volume.size, spacing: manifest.volume.probeSpacing } }));
    platform.setFallback(technique, ddgi);
    await platform.prepare();
    const loaded = await loadScene(manifest, () => {});
    const content = new Set<object>();
    loaded.content.traverse((object) => content.add(object));
    loaded.scene.traverse((object) => {
        if ((object as { isMesh?: boolean }).isMesh && !content.has(object)) object.userData.giContributes = false;
    });
    loaded.scene.updateMatrixWorld();
    const sync = new SceneSync(platform.scene, { device, warn: () => {} });
    sync.environment = platformSkyEnvironment(manifest);
    const suns: { intensity: number }[] = [];
    loaded.scene.traverse((object) => {
        if ((object as { isDirectionalLight?: boolean }).isDirectionalLight) suns.push(object as unknown as { intensity: number });
    });
    const screen = await PageScreen.create(platform, device, PAGE_SCREEN.width, PAGE_SCREEN.height);
    const frame = (): void => {
        sync.update(loaded.scene);
        const encoder = device.createCommandEncoder({ label: `radiance-cache-ddgi-bounce sponza ${label}` });
        platform.encode(encoder, { deltaTime: 1 / 60, budget: { units: SPONZA_DDGI_UNITS }, camera: frameCamera(camera, PAGE_SCREEN.width, PAGE_SCREEN.height) });
        screen.encode(encoder, camera);
        platform.encodeScreen(encoder, screen.screen);
        device.queue.submit([encoder.finish()]);
    };
    const scenario = { technique, camera } as unknown as Scenario;
    try {
        if (suns.length !== 1) throw new Error(`sponza: expected one sun, found ${suns.length}`);
        frame();
        await platform.rays.whenBuilt();
        technique.resetHistory();
        for (let index = 0; index < LAG_SETTLE_FRAMES; index++) {
            frame();
            if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
        }
        const before: number[] = [];
        for (let index = 0; index < 10; index++) {
            frame();
            await device.queue.onSubmittedWorkDone();
            before.push((await readRays(device, scenario, false)).hitMean);
        }
        const base = before.reduce((sum, value) => sum + value, 0) / before.length;
        suns[0].intensity *= 2;
        const series: number[] = [];
        let bad = 0;
        for (let index = 0; index < SPONZA_SETTLED_FRAMES; index++) {
            frame();
            await device.queue.onSubmittedWorkDone();
            const rays = await readRays(device, scenario, false);
            bad += rays.bad;
            series.push(rays.hitMean);
        }
        if (bad > 0) failures.push(`9 sponza ${label}: ${bad} rays NaN, infinite or negative`);
        const settled = series.slice(-20).reduce((sum, value) => sum + value, 0) / 20;
        const step = settled - base;
        const within = series.findIndex((value) => Math.abs(value / settled - 1) <= LAG_TOLERANCE);
        const stepDone = series.findIndex((value) => (value - base) / step >= 0.95);
        if (scenario.technique.worldCache?.secondBounceInUse !== (settings.secondBounce === 'gi1-rays' ? 'gi1-rays' : 'fallback')) failures.push(`9 sponza ${label}: the cache ran ${technique.worldCache?.secondBounceInUse}`);
        return {
            base: round(base),
            settled: round(settled),
            settledOverBase: round(settled / base, 3),
            framesToWithin5OfSettled: within < 0 ? null : within + 1,
            framesTo95OfStep: stepDone < 0 ? null : stepDone + 1,
            overSettled: [1, 2, 5, 10, 20, 40, 80, 160].map((frameNumber) => `${frameNumber}: ${round(series[frameNumber - 1] / settled, 3)}`).join(', '),
        };
    } finally {
        screen.dispose();
        platform.dispose();
        await device.queue.onSubmittedWorkDone();
    }
}

// ---- The run ------------------------------------------------------------------------------------

const startTime = performance.now();
/** Wall-clock seconds each part of the page took, to see where its time goes. */
const seconds: Record<string, number> = {};
let partStart = startTime;
/** Ends the part that started at the last call (or the page's start) as `name`. */
function partDone(name: string): void {
    const now = performance.now();
    seconds[name] = Number(((now - partStart) / 1000).toFixed(1));
    partStart = now;
}
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const failures: string[] = [];
    const accuracy: Record<string, unknown> = {};
    let noFallback: Record<string, unknown> = {};
    if (SECTIONS !== 'lag') {
        for (const testCase of ACCURACY_CASES) accuracy[testCase.name] = await runAccuracy(device, testCase, failures);
        partDone('furnace and strips');
        accuracy['6c coverage'] = await runCoverage(device, failures);
        partDone('coverage');
        for (const mode of ['gi1-rays', 'fallback'] as const) accuracy[`6d sky once, ${mode}`] = await runSkyOnce(device, mode, failures);
        for (const mode of ['gi1-rays', 'fallback'] as const) accuracy[`6d sky once, ${mode}, budgeted`] = await runSkyOnce(device, mode, failures, 'budgeted');
        partDone('sky once');
        noFallback = await runNoFallback(device, failures);
        partDone('nothing stacked');
    }
    const lag: Record<string, unknown> = {};
    // The quick form's one lag case: the furnace, the fallback at its default cap (see the file's comment).
    const lagScenes = FORM === 'full' ? LAG_SCENES : LAG_SCENES.slice(0, 1);
    const lagSettings = FORM === 'full' ? LAG_SETTINGS : LAG_SETTINGS.filter(({ label }) => label === 'fallback (indirect cap 4)');
    for (const { label, scene } of SECTIONS === 'accuracy' ? [] : lagScenes) {
        for (const { label: settingsLabel, settings, ddgiUnits } of lagSettings) {
            const name = `8 ${label}, ${settingsLabel}`;
            lag[name] = await runLag(device, { name, scene, settings, ddgiUnits }, failures);
        }
    }
    partDone('lag');
    if (SECTIONS !== 'accuracy' && FORM === 'full') {
        lag['9 sponza, sun doubled, gi1-rays'] = await runSponzaLag(device, 'gi1-rays', { secondBounce: 'gi1-rays' }, failures);
        lag['9 sponza, sun doubled, fallback (cap 4), DDGI 256 probes a frame'] = await runSponzaLag(device, 'fallback', { secondBounce: 'fallback' }, failures);
    }
    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 && deviceErrors.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data: { form: FORM, width: PAGE_SCREEN.width, height: PAGE_SCREEN.height, seconds, expected: Object.fromEntries(Object.entries(EXPECTED).map(([key, value]) => [key, round(value)])), accuracy, noFallback, lag },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
