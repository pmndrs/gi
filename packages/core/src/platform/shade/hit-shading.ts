/**
 * The platform's hit shading (contract/shade.ts): a WGSL module that
 * techniques include in their tracing kernels, plus the sky it reads and the
 * light grid it draws many lights from.
 *
 * Per frame (`encode`), it writes its live settings when they changed,
 * re-bakes the sky when the environment changed, and rebuilds the light grid
 * when the scene has more point and spot lights than `exactLightLimit`. The
 * module's resources are allocated once, except the light grid's picks
 * texture, which is made when a scene first needs the grid and grows with
 * its cells; the module's `version` follows it, so kernels rebuild their
 * bind group only then. The texture store's array and sampler are bound by
 * the store's sampling module (textures/texture-sampling-wgsl.ts), which
 * this module depends on and which follows the array's growth itself. The sky-change module
 * (`sky-change.ts`) never changes.
 */

import type { Aabb } from '../contract/math.ts';
import type { EnvironmentDescriptor } from '../contract/scene.ts';
import type { HitShading, HitShadingSettings, SunShadowMap } from '../contract/shade.ts';
import type { GpuTimerScope } from '../contract/timing.ts';
import type { BindingSlot, KernelBuilder, WgslModule } from '../contract/wgsl.ts';
import type { TextureLayerStore } from '../textures/texture-store.ts';
import { PlatformSky, type PlatformSkyOptions } from '../sky/platform-sky.ts';
import { PlatformDeferredDirect } from './direct.ts';
import { LIGHT_FALLOFF_MODULE } from './light-falloff.ts';
import { INACTIVE_LIGHT_GRID, LIGHT_GRID_MAX_CELLS, PlatformLightGrid, type LightGridLookup, type LightGridReduction } from './light-grid.ts';
import { SKY_CHANGE_MODULE_ENTRIES, SKY_RADIANCE_SH_BYTES, skyChangeModuleWgsl } from './sky-change.ts';
import { SHADE_MODULE_ENTRIES, SHADE_MODULE_ENTRIES_WITH_SUN_SHADOW_MAP, SHADE_UNIFORM_LAYOUT, shadeModuleWgsl, SUN_SHADOW_TRACE_EDGES, SUN_SHADOW_UNIFORM_LAYOUT } from './wgsl.ts';

/** Defaults of the live settings. */
export const DEFAULT_HIT_SHADING_SETTINGS: Readonly<HitShadingSettings> = {
    maxShadowedLightsPerHit: 4,
    bounceAlbedoCap: 1,
    exactLightLimit: 8,
    lightGridMaxCells: 2048,
    lightGridShadowedLightsPerHit: 1,
    sampleTextures: true,
};

/** What hit shading needs to know of the scene's lights each frame, for the light grid. */
export interface HitShadingLights {
    /** The platform's frame number (the grid's picks are new every frame). */
    readonly frame: number;
    /** Point and spot lights in the scene. */
    readonly localLights: number;
    /** The scene's bounds: where the grid's cells go. */
    readonly bounds: Aabb;
}

/** `GPUBufferUsage` bits; the globals don't exist in Node, where tests import this file. */
const BUFFER_USAGE = { copySrc: 0x4, copyDst: 0x8, uniform: 0x40, storage: 0x80 } as const;

/** `GPUTextureUsage.TEXTURE_BINDING`. */
const TEXTURE_BINDING_USAGE = 0x4;

/** Bytes of the light grid's lookup in the uniforms (`SHADE_UNIFORM_LAYOUT.lightGrid`). */
const LIGHT_GRID_LOOKUP_BYTES = 40;

export interface PlatformHitShadingOptions {
    readonly label?: string;
    readonly warn?: (message: string) => void;
    /** The sky's SH reduction (see {@link PlatformSkyOptions.reduction}); for tests. */
    readonly skyReduction?: PlatformSkyOptions['reduction'];
    /** The light grid's scan: `subgroups` when the device has them (the default), or the declared fallback. */
    readonly lightGridReduction?: LightGridReduction;
    /** Compile the sun's shadow map into the module (`GIPlatformOptions.sunShadowMap`). */
    readonly sunShadowMap?: boolean;
}

export class PlatformHitShading implements HitShading {
    readonly module: WgslModule;
    readonly lightFalloff: WgslModule = LIGHT_FALLOFF_MODULE;
    readonly skyChange: WgslModule;
    /** Live: change the fields at any time; the next `encode` uploads them. */
    readonly settings: HitShadingSettings = { ...DEFAULT_HIT_SHADING_SETTINGS };
    readonly sky: PlatformSky;
    /** Deferred direct light (`gi/direct`, direct.ts); its kernels compile on a technique's first `prepare`. */
    readonly direct: PlatformDeferredDirect;
    /** Many-light sampling (`gi/light-grid`, light-grid.ts), built in frames with more than `exactLightLimit` point and spot lights. */
    readonly lightGrid: PlatformLightGrid;

    private readonly device: GPUDevice;
    /** `GiShadeUniforms`: the sky's harmonics (written by the bake), then the settings and the light grid's lookup. */
    private readonly uniforms: GPUBuffer;
    /** The sky's radiance SH when the techniques last saw an environment change (sky-change.ts). */
    private readonly skyRadianceBefore: GPUBuffer;
    private readonly radianceMapView: GPUTextureView;
    private readonly skySampler: GPUSampler;
    private uploadedSettings = '';
    private uploadedLightGrid = '';
    private readonly lightGridWords = new ArrayBuffer(LIGHT_GRID_LOOKUP_BYTES);
    private disposed = false;
    /** Whether the module was compiled with the sun's shadow map. */
    private readonly hasSunShadowMap: boolean;
    /** With {@link hasSunShadowMap}: the 1 x 1 depth texture the module binds until the host hands a map over. */
    private readonly noSunShadowMap: GPUTexture | null = null;
    /** The view the module binds for the sun's shadow map: the host's, or {@link noSunShadowMap}'s. */
    private sunShadowView: GPUTextureView | null = null;
    private sunShadowTexture: GPUTexture | null = null;
    /** Goes up when {@link sunShadowView} is another texture's, so kernels make their bind groups again. */
    private sunShadowVersion = 0;
    private uploadedSunShadow = '';

    /**
     * `textures` is the texture store hit shading samples at hits (the
     * platform's, which the scene copy fills): the module depends on its
     * sampling module, the same object the walk's alpha test lists.
     */
    constructor(
        device: GPUDevice,
        kernels: KernelBuilder,
        sceneModule: WgslModule,
        raysModule: WgslModule,
        textures: Pick<TextureLayerStore, 'samplingModule'>,
        options: PlatformHitShadingOptions = {},
    ) {
        const label = options.label ?? 'gi';
        this.device = device;
        this.sky = new PlatformSky(device, { label, warn: options.warn, reduction: options.skyReduction });
        // STORAGE because the sky bake writes the harmonics' range of it; tracing kernels bind it as a
        // uniform. COPY_SRC for the sky-change module's copy of the radiance SH.
        this.hasSunShadowMap = options.sunShadowMap === true;
        this.uniforms = device.createBuffer({
            label: `${label} hit shading uniforms`,
            size: this.hasSunShadowMap ? SUN_SHADOW_UNIFORM_LAYOUT.byteLength : SHADE_UNIFORM_LAYOUT.byteLength,
            usage: BUFFER_USAGE.uniform | BUFFER_USAGE.storage | BUFFER_USAGE.copyDst | BUFFER_USAGE.copySrc,
        });
        this.skyRadianceBefore = device.createBuffer({
            label: `${label} sky radiance SH last seen`,
            size: SKY_RADIANCE_SH_BYTES,
            usage: BUFFER_USAGE.uniform | BUFFER_USAGE.copyDst,
        });
        this.radianceMapView = this.sky.radianceMap.createView({ label: `${label} sky radiance map` });
        this.skySampler = device.createSampler({
            label: `${label} sky radiance map`,
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'repeat',
            addressModeV: 'clamp-to-edge',
        });

        this.lightGrid = new PlatformLightGrid(device, kernels, sceneModule, LIGHT_FALLOFF_MODULE, { label, reduction: options.lightGridReduction });
        const lightGrid = this.lightGrid;
        const fixedResources: readonly GPUBindingResource[] = [{ buffer: this.uniforms }, this.radianceMapView, this.skySampler];
        const hasSunShadowMap = this.hasSunShadowMap;
        if (hasSunShadowMap) {
            // A new buffer starts as zeros, so the uniforms say "no map" until one is handed over.
            this.noSunShadowMap = device.createTexture({ label: `${label} no sun shadow map`, size: [1, 1], format: 'depth32float', usage: TEXTURE_BINDING_USAGE });
            this.sunShadowView = this.noSunShadowMap.createView();
        }
        // eslint-disable-next-line @typescript-eslint/no-this-alias -- the module's getters read the live view and version
        const shading = this;
        this.module = {
            name: 'gi-shade',
            dependencies: [sceneModule, raysModule, textures.samplingModule(sceneModule), LIGHT_FALLOFF_MODULE],
            code: (slot: BindingSlot) => shadeModuleWgsl(slot, { sunShadowMap: hasSunShadowMap }),
            entries: hasSunShadowMap ? SHADE_MODULE_ENTRIES_WITH_SUN_SHADOW_MAP : SHADE_MODULE_ENTRIES,
            resources: () => (hasSunShadowMap ? [...fixedResources, lightGrid.view, shading.sunShadowView!] : [...fixedResources, lightGrid.view]),
            // The light grid's texture is reallocated when a scene first needs it or its cells grow,
            // and the sun's shadow map is whichever texture the host last handed over; the texture
            // store's array is the sampling module's.
            get version() {
                return lightGrid.version + shading.sunShadowVersion;
            },
            storageBufferCount: 0,
        };
        this.direct = new PlatformDeferredDirect(device, kernels, this.module, label);

        const skyChangeResources: readonly GPUBindingResource[] = [
            { buffer: this.uniforms, offset: SHADE_UNIFORM_LAYOUT.skyRadiance, size: SKY_RADIANCE_SH_BYTES },
            { buffer: this.skyRadianceBefore },
        ];
        this.skyChange = {
            name: 'gi-sky-change',
            dependencies: [],
            code: (slot: BindingSlot) => skyChangeModuleWgsl(slot),
            entries: SKY_CHANGE_MODULE_ENTRIES,
            resources: () => skyChangeResources,
            version: 0,
            storageBufferCount: 0,
        };
    }

    /**
     * Takes the host's shadow map of the sun, or `null` for none
     * (`GIPlatform.setSunShadowMap`). The uniforms are written here, when
     * they changed: a queue write lands before the host's next submit, so the
     * next frame's kernels read the map with its own matrix.
     *
     * @throws Error when the module was made without the map, or the map's numbers are not usable.
     */
    setSunShadowMap(map: SunShadowMap | null): void {
        if (this.disposed) throw new Error('@pmndrs/gi: hit shading was disposed');
        if (!this.hasSunShadowMap) throw new Error("@pmndrs/gi: setSunShadowMap needs a platform made with `sunShadowMap: true`");
        const texture = map?.texture ?? null;
        if (texture !== this.sunShadowTexture) {
            this.sunShadowTexture = texture;
            this.sunShadowView = (texture ?? this.noSunShadowMap!).createView({ aspect: 'depth-only' });
            this.sunShadowVersion++;
        }
        const data = new ArrayBuffer(SUN_SHADOW_UNIFORM_LAYOUT.byteLength - SUN_SHADOW_UNIFORM_LAYOUT.worldToMap);
        if (map) {
            const floats = new Float32Array(data);
            if (map.worldToMap.length !== 16) throw new RangeError('@pmndrs/gi: a sun shadow map needs a worldToMap of 16 numbers');
            const direction = map.direction;
            const length = Math.hypot(direction[0], direction[1], direction[2]);
            const numbers = [...Array.from(map.worldToMap), ...direction, map.normalOffset];
            if (!numbers.every(Number.isFinite) || !(length > 0) || !(map.normalOffset >= 0)) {
                throw new RangeError('@pmndrs/gi: a sun shadow map needs finite numbers, a direction with a length and a normalOffset of 0 or more');
            }
            // GiShadeUniforms from sunShadowWorldToMap on (SUN_SHADOW_UNIFORM_LAYOUT).
            floats.set(Array.from(map.worldToMap), 0);
            floats.set([direction[0] / length, direction[1] / length, direction[2] / length], 16);
            new Uint32Array(data)[19] = map.edges === 'trace' ? SUN_SHADOW_TRACE_EDGES : 1;
            floats.set([texture!.width, texture!.height, map.normalOffset, map.reversedDepth === true ? -1 : 1], 20);
        }
        const key = Array.from(new Uint32Array(data)).join(',');
        if (key === this.uploadedSunShadow) return;
        this.device.queue.writeBuffer(this.uniforms, SUN_SHADOW_UNIFORM_LAYOUT.worldToMap, data);
        this.uploadedSunShadow = key;
    }

    /** GPU bytes held: the uniform buffers, the sky, gi/direct's dispatch arguments and the light grid (techniques hold their ray scratch). */
    get memoryBytes(): number {
        return SHADE_UNIFORM_LAYOUT.byteLength + SKY_RADIANCE_SH_BYTES + this.sky.memoryBytes + this.direct.memoryBytes + this.lightGrid.memoryBytes;
    }

    /** Compiles the sky bake and the light grid's build. Called by the platform's `prepare`. */
    async prepare(): Promise<void> {
        await Promise.all([this.sky.prepare(), this.lightGrid.prepare()]);
    }

    /**
     * Uploads changed settings, re-bakes the environment when
     * `environmentVersion` changed (every `setEnvironment` call bumps it) and
     * the change needs a bake (`PlatformSky`), and, given the scene's
     * `lights`, rebuilds the light grid when there are more point and spot
     * lights than `exactLightLimit`, all into the host's encoder. Called by
     * the platform's `encode` after the scene copy's uploads and before any
     * technique. Without `lights` the grid is off.
     */
    encode(encoder: GPUCommandEncoder, environment: EnvironmentDescriptor, environmentVersion: number, timer?: GpuTimerScope, lights?: HitShadingLights): void {
        if (this.disposed) throw new Error('@pmndrs/gi: hit shading was disposed');
        this.uploadSettings();
        this.sky.encode(encoder, environment, environmentVersion, { buffer: this.uniforms, offset: SHADE_UNIFORM_LAYOUT.skyHarmonics }, timer);
        const lookup = lights
            ? this.lightGrid.encode(
                  encoder,
                  {
                      frame: lights.frame,
                      bounds: lights.bounds,
                      localLights: lights.localLights,
                      exactLightLimit: settingAtLeast(this.settings.exactLightLimit, DEFAULT_HIT_SHADING_SETTINGS.exactLightLimit, 0),
                      maxCells: Math.min(LIGHT_GRID_MAX_CELLS, settingAtLeast(this.settings.lightGridMaxCells, DEFAULT_HIT_SHADING_SETTINGS.lightGridMaxCells, 1)),
                  },
                  timer,
              )
            : INACTIVE_LIGHT_GRID;
        this.uploadLightGrid(lookup);
    }

    /**
     * Records that the techniques have now seen the sky as it is: copies the
     * radiance SH into the sky-change module's "before". Called by the
     * platform after the techniques of a frame whose changes included the
     * environment, so the copy lands after every kernel of that frame read it.
     */
    recordSkySeen(encoder: GPUCommandEncoder): void {
        encoder.copyBufferToBuffer(this.uniforms, SHADE_UNIFORM_LAYOUT.skyRadiance, this.skyRadianceBefore, 0, SKY_RADIANCE_SH_BYTES);
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.sky.dispose();
        this.direct.dispose();
        this.lightGrid.dispose();
        this.uniforms.destroy();
        this.skyRadianceBefore.destroy();
        this.noSunShadowMap?.destroy();
    }

    private uploadSettings(): void {
        // At least one shadowed local light per hit, or the stochastic choice would have nothing to pick.
        const maxShadowedLights = Math.max(1, Math.floor(finiteOr(this.settings.maxShadowedLightsPerHit, DEFAULT_HIT_SHADING_SETTINGS.maxShadowedLightsPerHit)));
        const albedoCap = Math.max(0, finiteOr(this.settings.bounceAlbedoCap, DEFAULT_HIT_SHADING_SETTINGS.bounceAlbedoCap));
        const sampleTextures = this.settings.sampleTextures !== false;
        const key = `${maxShadowedLights}/${albedoCap}/${sampleTextures}`;
        if (key === this.uploadedSettings) return;
        const data = new ArrayBuffer(8);
        new Uint32Array(data, 0, 1)[0] = maxShadowedLights;
        new Float32Array(data, 4, 1)[0] = albedoCap;
        this.device.queue.writeBuffer(this.uniforms, SHADE_UNIFORM_LAYOUT.maxShadowedLightsPerHit, data);
        this.device.queue.writeBuffer(this.uniforms, SHADE_UNIFORM_LAYOUT.sampleTextures, new Uint32Array([sampleTextures ? 1 : 0]));
        this.uploadedSettings = key;
    }

    /**
     * Writes the light grid's lookup into the uniforms when it changed. A
     * queue write lands before the host submits this frame's encoder, so
     * every kernel of the frame reads the grid `gi/light-grid` just built.
     */
    private uploadLightGrid(lookup: LightGridLookup): void {
        const layout = lookup.layout;
        const shadowedLights = Math.max(1, Math.floor(finiteOr(this.settings.lightGridShadowedLightsPerHit, DEFAULT_HIT_SHADING_SETTINGS.lightGridShadowedLightsPerHit)));
        const key = lookup.active ? `${layout.origin.join(',')}/${layout.cellSize}/${layout.cells.join(',')}/${shadowedLights}` : 'off';
        if (key === this.uploadedLightGrid) return;
        const words = new Uint32Array(this.lightGridWords);
        const floats = new Float32Array(this.lightGridWords);
        // GiShadeUniforms from lightGridActive on: active, shadowed lights per hit, origin, 1 / cell size, cells, the outside cell.
        words[0] = lookup.active ? 1 : 0;
        words[1] = shadowedLights;
        floats.set(layout.origin, 2);
        floats[5] = 1 / layout.cellSize;
        words.set(layout.cells, 6);
        // The outside cell's index is the cell count.
        words[9] = layout.cellCount;
        this.device.queue.writeBuffer(this.uniforms, SHADE_UNIFORM_LAYOUT.lightGrid, this.lightGridWords);
        this.uploadedLightGrid = key;
    }
}

function finiteOr(value: number, fallback: number): number {
    return Number.isFinite(value) ? value : fallback;
}

/** A whole-number setting, at least `minimum`; Infinity stays Infinity (no limit). */
function settingAtLeast(value: number, fallback: number, minimum: number): number {
    if (value === Infinity) return Infinity;
    return Math.max(minimum, Math.floor(finiteOr(value, fallback)));
}
