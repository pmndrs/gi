/**
 * `ThreeGI`: the GI platform driven from a three.js scene. It owns the
 * scene sync (scene-sync.ts) and the GI light (gi-light.ts), and runs one GI
 * frame per call to `update`.
 *
 * ```ts
 * const { renderer, device } = await createGIRenderer();
 * const gi = createGI(device);
 * gi.setOutput(gi.addTechnique(new DDGITechnique({ volume: { center, size, spacing } })));
 * await gi.prepare();
 * const threeGI = new ThreeGI(gi, scene);
 * renderer.setAnimationLoop((time) => {
 *     threeGI.update(camera, deltaSeconds);
 *     renderer.render(scene, camera);
 * });
 * ```
 *
 * **Copying the scene while kernels compile** (T2.14). `ThreeGI` may also be
 * made while the platform is still preparing, if it is given `prepare`'s
 * promise (`preparing`). Until that resolves, `update` only copies the scene
 * into the platform (the scene sync's CPU work), and the GI light waits
 * outside the scene, so a render meanwhile draws without GI. When it
 * resolves the light joins the scene, so a host that only renders
 * (`updateOnRender`) gets GI too; if it rejects, the next `update` throws
 * its error. Without `preparing` the platform must already be ready, so a
 * host that forgot `prepare` hears so at once. `DDGIVolume.start` does it
 * this way:
 *
 * ```ts
 * const preparing = gi.prepare();
 * // Chrome sends the compile requests when this JavaScript task ends.
 * await new Promise((resolve) => setTimeout(resolve, 0));
 * const threeGI = new ThreeGI(gi, scene, { preparing });
 * threeGI.update(camera, 0); // the scene copy, while the kernels compile
 * await preparing;
 * ```
 *
 * **Command order in r187.** three makes and submits its own command
 * encoders, one or more per `render()` (WebGPUBackend `beginRender` /
 * `finishRender`), and offers no hook to record into them. So `update`
 * records the GI frame into an encoder of its own and submits it right away.
 * Queue submissions run in order, so the GI work of frame N always completes
 * before anything three submits afterwards, including frame N's
 * `renderer.render`, which samples the result. `queue.writeBuffer` calls the
 * platform makes inside `encode` land before that submit (NOTES, WebGPU
 * ordering). That is one extra submit per frame, the same kind three makes
 * for every render pass and compute call.
 *
 * With `updateOnRender` (what `DDGIVolume.start` uses), there is no per-frame
 * call: the GI light's node runs `update` from inside three's render, once
 * per frame, with that render's camera (gi-light.ts, "The render-time
 * update", lists what that means). Otherwise call `update` before
 * `renderer.render`, once per frame. It reads the
 * world matrices three computed in the last `render`, so a moved object
 * reaches GI one frame later, which DDGI's blending over many frames hides.
 * Updating them here as well would make three do it twice per frame: 1 ms on
 * Bistro interior (2,062 meshes) on this laptop. `updateMatrixWorld: true`
 * does it anyway, for hosts that want no lag. The first `update` always
 * updates them, so GI never starts from matrices three hasn't computed yet.
 */

import { Color, type Camera, type ColorRepresentation, type Object3D, type OrthographicCamera, type PerspectiveCamera, type Scene } from 'three';
import type { EnvironmentDescriptor, FrameBudget, FrameCamera, GIPlatform, ShadingModule } from '@pmndrs/gi-core';
import type { PmndrsSkyLike } from './environment.ts';
import { GILight, type GILightOptions } from './gi-light.ts';
import { SceneSync, type SyncFrameReport } from './scene-sync.ts';
import { sunShadowMapOf } from './sun-shadow-map.ts';
import type { WebGPURenderer } from 'three/webgpu';

/**
 * What ThreeGI reads from a volume each frame: DDGI's `DDGIVolume`
 * (packages/ddgi-three) is one. Declared here by shape, so the shared three.js
 * layer imports no technique package.
 */
interface ThreeGIVolume {
    readonly intensity: number;
    readonly priority: number;
}

export interface ThreeGIOptions {
    /** GPU work allowed per frame for GI updates. Default `{ gpuMs: 2 }`. A live object: change it any time. */
    readonly budget?: FrameBudget;
    /** Settings for the GI light added to the scene. */
    readonly light?: GILightOptions;
    /** A LightProbeGrid-shaped volume (DDGIVolume) whose `intensity` and `priority` the GI light follows each frame. */
    readonly volume?: ThreeGIVolume | null;
    /** An environment for GI rays instead of the scene's (environment.ts). */
    readonly environment?: EnvironmentDescriptor | null;
    /** A pmndrs/sky `Sky` to take GI's sky from (environment.ts). */
    readonly sky?: PmndrsSkyLike | null;
    /** Where warnings go (each distinct message once). Default `console.warn`. */
    readonly warn?: (message: string) => void;
    /** Update the scene's world matrices in every `update` (see the file comment). Default false. */
    readonly updateMatrixWorld?: boolean;
    /** Objects the scene sync's walk looks at per frame (scene-sync.ts, `DEFAULT_OBJECTS_PER_FRAME`). */
    readonly objectsPerFrame?: number;
    /** Geometries, and separately materials, checked for edits per frame (scene-sync.ts, `DEFAULT_EDIT_CHECKS_PER_FRAME`). */
    readonly editChecksPerFrame?: number;
    /** Lights past the first 64 checked per frame, round robin (scene-sync.ts, `DEFAULT_LIGHTS_PER_FRAME`). */
    readonly lightsPerFrame?: number;
    /** Run `update` from the GI light's render-time update instead of a call per frame (see the file comment). Default false. */
    readonly updateOnRender?: boolean;
    /**
     * The promise of the platform's `prepare()` still running: `ThreeGI` may
     * then be made before it resolves, and copies the scene in meanwhile
     * (file comment, T2.14). Without it the platform must be ready.
     */
    readonly preparing?: Promise<void>;
    /**
     * The renderer that draws the scene (on the platform's device). Given,
     * skinned meshes that contribute to GI (`userData.giContributes`) are
     * posed on the GPU by three's own skinning, and no position reaches the
     * CPU (gpu-skinning.ts). Without it they are posed on the CPU.
     */
    readonly renderer?: WebGPURenderer;
    /**
     * Read the sun's light at a GI ray's hit from three's own shadow map
     * where the map covers the hit, and trace a shadow ray only elsewhere
     * (sun-shadow-map.ts). Default false: every hit traces, which is exact.
     * On, it is faster and a little less exact: the map's shadows are as
     * coarse as its texels, reach only as far as its camera, and a soft sun
     * gets a hard edge in the bounce light. Needs `renderer`, and a platform
     * made with `sunShadowMap: true` (`createGI(device, { sunShadowMap: true })`).
     * Live: see {@link ThreeGI.sunShadowMap}.
     */
    readonly sunShadowMap?: boolean;
    /**
     * With `sunShadowMap`: what decides within about a texel and a half of a
     * shadow's edge, the map's texels blended (`'blend'`, the default, the
     * fastest) or a shadow ray (`'trace'`, as good as tracing everywhere
     * while the map's texels are 5 cm or less, keeping half to three
     * quarters of the time saved). Live: {@link ThreeGI.sunShadowMapEdges}.
     */
    readonly sunShadowMapEdges?: 'blend' | 'trace';
    /** This frame's projection jitter, for screen-space techniques (see {@link ThreeGI.jitter}). */
    readonly jitter?: ThreeGIJitter | null;
}

/**
 * Where a host that draws its screen buffers with a jittered camera (a
 * temporal upscaler, TAA) tells GI about the jitter, read in every `update`.
 * While the frame draws, `camera.projectionMatrix` holds the jittered
 * projection, and the platform wants the unjittered one plus the jitter
 * (`FrameCamera.projection` and `.jitter`), so the source gives both.
 */
export interface ThreeGIJitter {
    /**
     * This frame's jitter as an NDC offset (x right, y up): how far the
     * jittered projection moves every projected point; null for none.
     */
    ndc(): readonly [number, number] | null;
    /** The camera's projection without the jitter, column-major (a three `Matrix4`'s `elements`). */
    unjitteredProjection(): ArrayLike<number>;
}

/**
 * An NDC jitter from one in render pixels with y down, the convention of
 * `@pmndrs/upscaler`'s `Upscaler.jitter`: `(−2x / width, +2y / height)`. The
 * upscaler's render texel `(i, j)` samples the unjittered image at
 * `(i + 0.5 + x, j + 0.5 + y)`, through three's `setViewOffset(…, x, y, …)`,
 * so a point on screen moves by `−x` pixels right and `−y` pixels down
 * (three-gi.test.ts checks this against three's own `setViewOffset`).
 */
export function jitterPixelsToNdc(jitter: { readonly x: number; readonly y: number }, width: number, height: number): [number, number] {
    return [(-2 * jitter.x) / width, (2 * jitter.y) / height];
}

/** What {@link upscalerJitter} reads from `@pmndrs/upscaler`'s `Upscaler` (structural, so no dependency on it). */
export interface UpscalerJitterLike {
    /** This frame's jitter in render pixels, x right, y down. */
    readonly jitter: { readonly x: number; readonly y: number };
    /** The camera's projection as `beginFrame` found it, before the jitter. */
    readonly unjitteredProjectionMatrix: { readonly elements: ArrayLike<number> };
}

/**
 * The jitter source for `@pmndrs/upscaler`'s `Upscaler` at a render size:
 * its jitter in NDC and its unjittered projection. Call `ThreeGI.update`
 * after `upscaler.beginFrame(camera)` each frame.
 */
export function upscalerJitter(upscaler: UpscalerJitterLike, renderWidth: number, renderHeight: number): ThreeGIJitter {
    return {
        ndc: () => jitterPixelsToNdc(upscaler.jitter, renderWidth, renderHeight),
        unjitteredProjection: () => upscaler.unjitteredProjectionMatrix.elements,
    };
}

/** CPU time of the last `update`, milliseconds (`performance.now()`, so steps of up to 0.1 ms in some browsers). */
export interface ThreeGITimings {
    /** Updating world matrices (three's own work, done again by `render`): only with `updateMatrixWorld`, and on the first update. */
    matrixWorldMs: number;
    /** The scene sync: walking the scene and sending changes. This is the adapter's own cost. */
    syncMs: number;
    /** `gi.encode` and the submit: the platform's CPU work. */
    encodeMs: number;
}

const DEFAULT_BUDGET: FrameBudget = { gpuMs: 2 };

export class ThreeGI {
    readonly gi: GIPlatform;
    /**
     * Whether GI rays read the sun from three's shadow map
     * (`ThreeGIOptions.sunShadowMap`). Live, for comparing the two: set it
     * at any time, and the next `update` hands the map over or takes it
     * away. Only on a `ThreeGI` made with the option, or with `renderer` and
     * a platform made with `sunShadowMap: true`.
     */
    sunShadowMap: boolean;
    /** How the shadow map's edges are read (`ThreeGIOptions.sunShadowMapEdges`). Live: the next `update` passes it on. */
    sunShadowMapEdges: 'blend' | 'trace';
    private readonly renderer: WebGPURenderer | undefined;
    private sunShadowMapHandedOver = false;
    readonly scene: Scene;
    /**
     * The light that brings GI into three's materials. Toggle GI with
     * `light.intensity`. A new light replaces it when the platform's shading
     * module changes shape (see `followShadingModule`), so read it from here
     * rather than keeping it.
     */
    get light(): GILight {
        return this.currentLight;
    }
    readonly sync: SceneSync;
    budget: FrameBudget;
    /** The volume the GI light follows, if any (see the option). */
    volume: ThreeGIVolume | null;
    /**
     * This frame's projection jitter, read in each `update` and handed to
     * the platform as `FrameCamera.jitter`, so screen-space techniques (the
     * radiance cache) rebuild positions where the jittered depth was drawn.
     * Set it when the scene pass draws with a jittered camera (a temporal
     * upscaler or TAA), and call `update` after the jitter for the frame is
     * chosen: with `@pmndrs/upscaler`'s `Upscaler`, after `beginFrame`,
     * `upscalerJitter(upscaler, renderWidth, renderHeight)`. With a source,
     * the platform gets the source's unjittered projection, not the camera's
     * (which holds the jitter then). Null (the default): no jitter, and the
     * camera's own projection. World-space techniques (DDGI) ignore it.
     */
    jitter: ThreeGIJitter | null;
    /** GI frames encoded so far (`update` calls that ran `gi.encode`): the screen stage checks one ran before it (screen-inputs.ts). */
    get encodedFrames(): number {
        return this.encodes;
    }
    readonly timings: ThreeGITimings = { matrixWorldMs: 0, syncMs: 0, encodeMs: 0 };
    /** What the last update sent. */
    get report(): SyncFrameReport {
        return this.sync.report;
    }

    private currentLight: GILight;
    /**
     * The module the current light was made for, and the module's textures
     * as the light first bound them (null until the first `update` after
     * the platform is ready, when they are first read: before `prepare`
     * they may not exist).
     */
    private shadingSeen: { module: ShadingModule; version: number; textures: GPUTexture[] | null };
    private previousTime = -1;
    private readonly alwaysUpdateMatrixWorld: boolean;
    private renderTimeUpdate: boolean;
    private readonly warnOnce: (message: string) => void;
    private updates = 0;
    private encodes = 0;
    private disposed = false;
    /**
     * The GI light is in the scene. False while the platform is still preparing:
     * the light wraps the technique's textures, which exist only after `prepare`.
     */
    private lightInScene = false;
    /** `prepare` failed (the `preparing` option): the next `update` throws this. */
    private prepareFailure: { readonly error: unknown } | null = null;

    /**
     * The platform needs its output technique (`gi.setOutput`). It must be
     * prepared, or still preparing with its promise passed as `preparing`:
     * `update` then copies the scene in, and the GI light joins the scene when
     * `prepare` resolves (file comment).
     */
    constructor(gi: GIPlatform, scene: Scene, options: ThreeGIOptions = {}) {
        if (!gi.isReady && !options.preparing) {
            throw new Error('@pmndrs/gi/three: prepare the platform first (await gi.prepare()), or pass its promise (`preparing: gi.prepare()`) to copy the scene in while it compiles.');
        }
        this.gi = gi;
        this.scene = scene;
        this.budget = options.budget ?? DEFAULT_BUDGET;
        this.volume = options.volume ?? null;
        this.jitter = options.jitter ?? null;
        this.renderer = options.renderer;
        if (options.sunShadowMap === true && !options.renderer) throw new Error('@pmndrs/gi/three: ThreeGI\'s sunShadowMap needs the `renderer` option');
        this.sunShadowMap = options.sunShadowMap === true;
        this.sunShadowMapEdges = options.sunShadowMapEdges ?? 'blend';
        this.alwaysUpdateMatrixWorld = options.updateMatrixWorld ?? false;
        this.renderTimeUpdate = options.updateOnRender ?? false;
        this.warnOnce = options.warn ?? ((message) => console.warn(`@pmndrs/gi/three: ${message}`));
        this.sync = new SceneSync(gi.scene, { device: gi.device, renderer: options.renderer, warn: options.warn, objectsPerFrame: options.objectsPerFrame, editChecksPerFrame: options.editChecksPerFrame, lightsPerFrame: options.lightsPerFrame });
        this.sync.environment = options.environment ?? null;
        this.sync.sky = options.sky ?? null;
        const shading = gi.shading;
        this.shadingSeen = { module: shading, version: shading.version, textures: null };
        this.currentLight = new GILight(shading, options.light);
        this.currentLight.name = 'GI';
        this.connectRenderTimeUpdate(this.currentLight);
        // three only lights with lights on the camera's layers; GI is for every camera.
        this.currentLight.layers.enableAll();
        if (gi.isReady) {
            this.addLightToScene();
        } else if (options.preparing) {
            // The light joins as soon as the platform is ready, not at the next `update`: a host
            // that only renders (`updateOnRender`) never calls `update`, and the light's own
            // render-time update can't run while the light is outside the scene.
            options.preparing.then(
                () => {
                    if (this.gi.isReady && !this.disposed) this.addLightToScene();
                },
                (error: unknown) => {
                    this.prepareFailure = { error };
                    this.warnOnce(`the platform's prepare failed, so GI won't start: ${error instanceof Error ? error.message : String(error)}`);
                },
            );
        }
    }

    /** Puts the GI light into the scene, once (the platform is ready, so its textures exist). */
    private addLightToScene(): void {
        if (this.lightInScene) return;
        this.scene.add(this.currentLight);
        this.lightInScene = true;
    }

    /** An environment for GI rays instead of the scene's, or null to read the scene's. */
    set environment(environment: EnvironmentDescriptor | null) {
        this.sync.environment = environment;
    }

    get environment(): EnvironmentDescriptor | null {
        return this.sync.environment;
    }

    /** A pmndrs/sky `Sky` to take GI's sky from, or null. */
    set sky(sky: PmndrsSkyLike | null) {
        this.sync.sky = sky;
    }

    get sky(): PmndrsSkyLike | null {
        return this.sync.sky;
    }

    /**
     * Hands the platform three's shadow map of the sun while `sunShadowMap`
     * is on, as three last drew it (this runs before the frame's render, so
     * the map is the last frame's; a moving sun's bounce shadows follow one
     * frame late). Takes it away once when the switch goes off.
     */
    private handOverSunShadowMap(): void {
        const on = this.sunShadowMap && this.renderer !== undefined;
        const map = on ? sunShadowMapOf(this.sync.sunLight, this.renderer!) : null;
        // Also with no map yet, so a platform made without the option says so in the first frame.
        if (on || this.sunShadowMapHandedOver) this.gi.setSunShadowMap(map && { ...map, edges: this.sunShadowMapEdges });
        this.sunShadowMapHandedOver = map !== null;
    }

    /**
     * Whether the last `update` handed the platform a shadow map of the sun.
     * False with `sunShadowMap` off, and also while three has no map the
     * platform can read (before its first render, a sun that casts no
     * shadow, a cascaded map): GI rays then trace to the sun.
     */
    get sunShadowMapInUse(): boolean {
        return this.sunShadowMapHandedOver;
    }

    /**
     * One GI frame: world matrices, the scene sync, then the platform's
     * `encode`, submitted before three renders (see the file comment).
     * `deltaTime` in seconds; omitted, it's measured between calls.
     */
    update(camera: Camera, deltaTime?: number): void {
        const start = performance.now();
        if ((this.alwaysUpdateMatrixWorld || this.updates === 0) && this.scene.matrixWorldAutoUpdate) this.scene.updateMatrixWorld();
        // The camera alone is cheap, and GI's update order follows it.
        if (camera.parent === null && camera.matrixWorldAutoUpdate) camera.updateMatrixWorld();
        this.updates++;
        const afterMatrices = performance.now();

        if (this.prepareFailure) throw this.prepareFailure.error;
        if (!this.lightInScene && !this.gi.isReady) {
            // The platform is still preparing (file comment): copy the scene in while its
            // kernels compile, and nothing else. There is no GI frame to encode yet.
            this.sync.update(this.scene, camera.layers);
            const afterCopy = performance.now();
            this.timings.matrixWorldMs = afterMatrices - start;
            this.timings.syncMs = afterCopy - afterMatrices;
            this.timings.encodeMs = 0;
            return;
        }
        // Usually done when `preparing` resolved; here too in case this update runs first.
        this.addLightToScene();
        this.followShadingModule();
        if (this.volume) {
            this.light.intensity = this.volume.intensity;
            this.light.priority = this.volume.priority;
        }
        this.sync.update(this.scene, camera.layers);
        this.handOverSunShadowMap();
        // Coverage is worth its cost only for the environment-diffuse workaround or to share the probe slot.
        // Without it coverage reads 1 everywhere, and the workaround would remove environment diffuse outside the volume too.
        // three lights from a material's own `envMap` or `envNode`, else `scene.environmentNode`, else
        // `scene.environment` (r187 `NodeMaterial.setupEnvironment`, `NodeManager.getEnvironmentNode`). A
        // host that lights through a node leaves `scene.environment` null (`@pmndrs/reflections`'
        // `reflectionProbes()`, issue #94).
        const environmentLit = this.scene.environment !== null || sceneEnvironmentNode(this.scene) !== null || this.sync.materialsWithEnvironment > 0;
        this.light.computeCoverage = (this.light.replaceEnvironmentDiffuse && environmentLit) || this.sync.otherProbeLights > 0;
        const afterSync = performance.now();

        const seconds = deltaTime ?? (this.previousTime < 0 ? 0 : (start - this.previousTime) / 1000);
        this.previousTime = start;
        const device = this.gi.device;
        const encoder = device.createCommandEncoder({ label: 'ddgi-three frame' });
        this.gi.encode(encoder, { deltaTime: seconds, budget: this.budget, camera: frameCamera(camera, this.jitter) });
        device.queue.submit([encoder.finish()]);
        this.encodes++;
        const end = performance.now();

        this.timings.matrixWorldMs = afterMatrices - start;
        this.timings.syncMs = afterSync - afterMatrices;
        this.timings.encodeMs = end - afterSync;
    }

    /**
     * Says that `object` (and everything under it) was added, moved, edited
     * or removed, so the next `update` picks it up at once. Without it,
     * changes are found by the scene sync's walk within a few frames
     * (scene-sync.ts states how many).
     */
    markChanged(object: Object3D): void {
        this.sync.markChanged(object);
    }

    /**
     * Light groups (T2.5; docs/api/three.md, "Light groups"): dims or
     * recolours every light of group `group` (`userData.giLightGroup`, 0..3)
     * in GI at once, with no update lag and nothing traced again. `color` is
     * any three colour (a `Color`, `'#ffcc88'`, `0xffcc88`), read in three's
     * linear working colour space, and `intensity` scales it, as a three
     * light's colour and intensity do: `setGroupWeight(1, 'white', 0.25)` is
     * group 1 at a quarter. It multiplies the lights' own colour and intensity
     * (1, white, is the lights as they are), so it changes GI only: dim
     * three's own lights the same way for the direct light. The output
     * technique must have light groups on (DDGI: `settings.lightGroups`).
     */
    setGroupWeight(group: number, color: Color | ColorRepresentation, intensity = 1): void {
        const technique = this.gi.outputTechnique;
        if (!technique?.setGroupWeight) throw new Error(`@pmndrs/gi/three: the GI technique '${technique?.id ?? 'none'}' has no light group weights`);
        technique.setGroupWeight(group, linearWeight(color, intensity));
    }

    /** The same for the sky and emissive surfaces: GI's environment layer. */
    setEnvironmentWeight(color: Color | ColorRepresentation, intensity = 1): void {
        const technique = this.gi.outputTechnique;
        if (!technique?.setEnvironmentWeight) throw new Error(`@pmndrs/gi/three: the GI technique '${technique?.id ?? 'none'}' has no light group weights`);
        technique.setEnvironmentWeight(linearWeight(color, intensity));
    }

    /** Removes the light and everything the sync created. The platform itself is the host's to dispose. */
    dispose(): void {
        this.disposed = true;
        this.light.removeFromParent();
        this.light.dispose();
        this.sync.dispose();
    }

    /** Run `update` from the GI light's render-time update (see the file comment). Can be switched at any time. */
    get updateOnRender(): boolean {
        return this.renderTimeUpdate;
    }

    set updateOnRender(enabled: boolean) {
        this.renderTimeUpdate = enabled;
        this.connectRenderTimeUpdate(this.currentLight);
    }

    /** With `updateOnRender`, the light runs `update` from its render-time update (see the file comment). */
    private connectRenderTimeUpdate(light: GILight): void {
        if (!this.renderTimeUpdate) {
            light.onRender = null;
            return;
        }
        light.renderUpdateFailed = false;
        light.onRender = (camera) => this.update(camera);
        light.onRenderError = (error) => this.warnOnce(`the GI frame failed during a render, so GI stopped updating: ${error instanceof Error ? error.message : String(error)}`);
    }

    /**
     * A new light (a new id, the same settings) when the light's materials
     * must be built again, which rebuilds every lit material once:
     *
     * - **the platform's output module changed shape** (a new `version`, or
     *   another technique): the light's shader code changes. three caches
     *   compiled shaders by material properties and light ids, so
     *   `material.needsUpdate` alone would reuse the old shader;
     * - **the technique replaced one of the module's textures** (a screen
     *   technique's first screen, or a resize). three r187 rebinds a texture
     *   a light node reads only for objects whose materials it refreshes in
     *   full, and for an unchanged plain material it doesn't: its render
     *   objects keep the bind group made with the old texture, which the
     *   technique has destroyed (NOTES, "A light's replaced texture"). A
     *   light's texture object changing is a new cache key in three's own
     *   lights (`LightsNode.customCacheKey` hashes a spot light's `map.id`),
     *   so the GI light does the same with its id.
     *
     * The composite (composite.ts) needs no new build: its quad's material is
     * made of nodes, which three refreshes in full every render, so its
     * texture nodes' new values are bound at once.
     */
    private followShadingModule(): void {
        const shading = this.gi.shading;
        const seen = this.shadingSeen;
        if (shading === seen.module && shading.version === seen.version) {
            if (seen.textures === null) {
                seen.textures = moduleTextures(shading);
                return;
            }
            if (!texturesReplaced(shading, seen.textures)) return;
        }
        this.shadingSeen = { module: shading, version: shading.version, textures: moduleTextures(shading) };
        const old = this.currentLight;
        const next = new GILight(shading, { intensity: old.intensity, priority: old.priority, replaceEnvironmentDiffuse: old.replaceEnvironmentDiffuse });
        next.name = old.name;
        next.layers.mask = old.layers.mask;
        this.connectRenderTimeUpdate(next);
        (old.parent ?? this.scene).add(next);
        old.removeFromParent();
        old.dispose();
        this.currentLight = next;
    }
}

/** The module's textures, in parameter order. */
function moduleTextures(shading: ShadingModule): GPUTexture[] {
    const textures: GPUTexture[] = [];
    for (const parameter of shading.parameters) if (parameter.kind === 'texture') textures.push(parameter.texture());
    return textures;
}

/** Whether any of the module's textures is another object than `textures` holds (same order as {@link moduleTextures}); allocates nothing. */
function texturesReplaced(shading: ShadingModule, textures: readonly GPUTexture[]): boolean {
    let index = 0;
    for (const parameter of shading.parameters) {
        if (parameter.kind !== 'texture') continue;
        if (parameter.texture() !== textures[index]) return true;
        index++;
    }
    return false;
}

/** One scratch colour for the conversion, so a weight change allocates nothing. */
const weightColor = new Color();

/** `scene.environmentNode` when it is a node, as three checks it (r187 `NodeManager.getEnvironmentNode`); null otherwise. */
function sceneEnvironmentNode(scene: Scene): object | null {
    const node = (scene as Scene & { environmentNode?: { isNode?: boolean } | null }).environmentNode;
    return node && node.isNode === true ? node : null;
}

/** A three colour times an intensity, as the platform's linear RGB (three keeps `Color` in its linear working space). */
function linearWeight(color: Color | ColorRepresentation, intensity: number): [number, number, number] {
    weightColor.set(color);
    return [weightColor.r * intensity, weightColor.g * intensity, weightColor.b * intensity];
}

/**
 * The platform's plain camera from a three camera (matrices current). With a
 * jitter source, its unjittered projection and this frame's jitter (the
 * camera's own projection then holds the jitter: `FrameCamera.projection`
 * is the unjittered one).
 */
export function frameCamera(camera: Camera, jitterSource: ThreeGIJitter | null = null): FrameCamera {
    const e = camera.matrixWorld.elements;
    const jitter = jitterSource?.ndc() ?? null;
    const withPlanes = camera as PerspectiveCamera | OrthographicCamera;
    return {
        position: [e[12], e[13], e[14]],
        view: camera.matrixWorldInverse.elements,
        projection: jitterSource ? jitterSource.unjitteredProjection() : camera.projectionMatrix.elements,
        near: typeof withPlanes.near === 'number' ? withPlanes.near : 0.1,
        far: typeof withPlanes.far === 'number' ? withPlanes.far : 1000,
        ...(jitter ? { jitter: [jitter[0], jitter[1]] as const } : {}),
    };
}
