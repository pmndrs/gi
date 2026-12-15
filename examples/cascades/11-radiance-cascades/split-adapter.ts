import * as THREE from 'three/webgpu';
import { diffuseColor, mrt, normalWorld, output, screenUV, select, texture, uniform, vec4, velocity } from 'three/tsl';
import { createGI, GpuTimer, type GIPlatform, type TechniqueContext } from '@pmndrs/gi/core';
import { SplitRcTechnique, type SplitRcProbeStats, type SplitRcTechniqueSettings } from '@pmndrs/gi/radiance-cascades';
import { ThreeGI, wrapGpuTexture } from '@pmndrs/gi/three';
import { GIPlatformImpl } from '../../../packages/core/src/platform/gi-platform.ts';

/** What the adapter needs of three's WebGPU backend: the device, and the GPU texture behind a three texture. */
export interface RawBackend {
    device: GPUDevice;
    get(texture: THREE.Texture): { texture: GPUTexture };
}

/** How the platform builds the scene's ray tracing trees: its own choice, or tinybvh's for a measurement. */
export interface SplitTreeOptions {
    /**
     * Measuring only: `'tinybvh'` builds every mesh's tree with tinybvh, the
     * platform's fallback, in place of the GPU's H-PLOC (the platform's
     * `meshTrees` option for tools, which `createGI` does not offer).
     */
    meshTrees?: 'tinybvh';
    /**
     * Measuring only: every mesh that is not in the moving list is marked as
     * never moving (`userData.giStatic`) and the platform's merged-statics
     * trace lever is turned on, so those meshes share one tree, as the
     * Three.js port's whole scene does. Off by default on the platform
     * (pmndrs/gi#244: a merged object's first move rebuilds the whole tree).
     */
    mergeStatics?: boolean;
    /** Measuring only: the platform's quantized-nodes trace lever, 32-byte tree nodes in place of 64-byte ones. */
    quantizedNodes?: boolean;
    /**
     * A ray's hit reads the sun from three's shadow map where the map covers
     * it, and traces a shadow ray only elsewhere (the platform's
     * `sunShadowMap` option and `ThreeGI`'s). Off, every hit traces.
     */
    sunShadowMap?: boolean;
    /** With `sunShadowMap`: a shadow ray decides at the edges of the map's shadows (`ThreeGI`'s `sunShadowMapEdges`). */
    traceShadowMapEdges?: boolean;
}

/**
 * The layer the GI light that `ThreeGI` adds is kept on. The gallery
 * composites GI itself, as the Three.js port does (its own `diffuseColor`
 * weight, so the two arms compare like for like), so the light must not
 * light the G-buffer's materials as well: three lights a render only with
 * the lights on its camera's layers, and the gallery's cameras see layer 0.
 */
const GI_LIGHT_LAYER = 31;

/**
 * Materials checked for edits each frame. The gallery's lamps go on and off
 * by their materials' emission, and every material should be read every
 * frame, as the gallery's scenes have a handful (the scene sync's default
 * reads 8 a frame, round robin).
 */
const MATERIAL_CHECKS_PER_FRAME = 64;

/** How long the adapter waits for the scene's first trees before giving up. */
const TREE_WAIT_MS = 60_000;

/**
 * The technique with the gallery's own GPU timer in its context. Used only
 * when the gallery times its passes: the platform's own timer (`gpuTiming`)
 * reports only the newest timed frame (`stats.passes`), and the measuring
 * pages need every frame's passes with none missing, which the gallery's
 * timer gives (it waits for a free slot and reads every frame back). The
 * passes keep the names the technique gives them, `split-rc/<pass>`.
 */
class TimedSplitRcTechnique extends SplitRcTechnique {
    constructor(
        settings: Partial<SplitRcTechniqueSettings>,
        private readonly passTimer: GpuTimer,
    ) {
        super(settings);
    }

    override attach(context: TechniqueContext): void {
        super.attach({ ...context, timer: this.passTimer });
    }
}

/**
 * Runs Split RC on the gallery's Three.js scene as a technique on the GI
 * platform (`SplitRcTechnique`), with the three.js adapter's `ThreeGI`
 * copying the scene in: renders the G-buffer, hands the platform its depth
 * and normals (`encodeScreen`), where the technique rebuilds world positions
 * and runs the solver with the platform's tracer, and offers the result as
 * nodes to composite.
 *
 * The technique's settings are the gallery's (`options`), with the response
 * to scene changes off: the gallery is compared with the Three.js port,
 * which has none, so both arms keep their history the same way when a lamp
 * switches.
 *
 * @param timePasses Whether every compute pass of the frame is timed on the
 * GPU, for `takePassTimings`. Needs the device's `timestamp-query` feature.
 * @param trees How the scene's ray tracing trees are built (`SplitTreeOptions`).
 */
export async function createSplitAdapter(
    renderer: THREE.WebGPURenderer, scene: THREE.Scene, movingMeshes: THREE.Mesh[], options: Partial<SplitRcTechniqueSettings>, timePasses = false,
    trees: SplitTreeOptions = {},
) {
    const backend = renderer.backend as unknown as RawBackend;
    const { device } = backend;
    const passTimer = timePasses && device.features.has('timestamp-query') ? new GpuTimer(device) : null;
    await passTimer?.ready;
    if (trees.mergeStatics) {
        scene.traverse((object) => {
            if ((object as THREE.Mesh).isMesh && !movingMeshes.includes(object as THREE.Mesh)) object.userData.giStatic = true;
        });
    }
    const sunShadowMap = trees.sunShadowMap === true;
    const gi: GIPlatform = trees.meshTrees === 'tinybvh' || trees.mergeStatics || trees.quantizedNodes
        ? new GIPlatformImpl(device, {
            ...(trees.meshTrees === 'tinybvh' ? { meshTrees: { gpuFirst: false } } : {}),
            traceLevers: { mergedStatics: trees.mergeStatics === true, quantizedNodes: trees.quantizedNodes === true },
            sunShadowMap,
        })
        : createGI(device, { sunShadowMap });
    const settings: Partial<SplitRcTechniqueSettings> = { ...options, changeKeptRays: null };
    const technique = gi.addTechnique(passTimer ? new TimedSplitRcTechnique(settings, passTimer) : new SplitRcTechnique(settings));
    gi.setOutput(technique);
    const preparing = gi.prepare();
    // The renderer is given only with the shadow map, which is read from it; nothing else here needs it.
    const threeGI = new ThreeGI(gi, scene, { preparing, editChecksPerFrame: MATERIAL_CHECKS_PER_FRAME, ...(sunShadowMap ? { renderer, sunShadowMap: true, sunShadowMapEdges: trees.traceShadowMapEdges ? 'trace' as const : 'blend' as const } : {}) });
    threeGI.light.layers.set(GI_LIGHT_LAYER);
    await preparing;
    await waitForTrees(gi, threeGI);

    // The moving meshes are marked when they move, so their transform reaches the platform in the
    // same frame rather than when the scene sync's walk next comes round to them.
    const moving = movingMeshes.map((mesh) => ({ mesh, last: mesh.matrixWorld.clone() }));
    function markMoved() {
        for (const entry of moving) {
            entry.mesh.updateWorldMatrix(true, false);
            if (entry.last.equals(entry.mesh.matrixWorld)) continue;
            entry.last.copy(entry.mesh.matrixWorld);
            threeGI.markChanged(entry.mesh);
        }
    }

    // The G-buffer: lit colour, world normal, albedo and motion.
    const target = new THREE.RenderTarget(1, 1, { count: 4, type: THREE.HalfFloatType });
    for (const [index, name] of ['output', 'normal', 'albedo', 'velocity'].entries()) target.textures[index].name = name;
    target.textures[2].type = THREE.UnsignedByteType;
    target.textures[3].format = THREE.RGFormat;
    const depth = new THREE.DepthTexture(1, 1, THREE.FloatType);
    target.depthTexture = depth;
    const attachments = mrt({ output, normal: vec4(normalWorld, 1), albedo: vec4(diffuseColor.rgb, 1), velocity });
    const motion = texture(target.textures[3]);
    const depthNode = texture(depth);

    // The technique writes irradiance; a surface sends on albedo / pi of it. Its texture is the
    // technique's own (a 1 x 1 texture until the first screen, then the screen's size, replaced when
    // the size changes), read through a wrapper that is replaced with it.
    const irradiance = texture(wrapIrradiance(technique.irradiance), screenUV);
    const mode = uniform(0);
    const intensity = uniform(1);
    const albedo = texture(target.textures[2], screenUV);
    const beauty = texture(target.texture, screenUV);
    const diffuse = irradiance.rgb.mul(albedo.rgb, intensity, 1 / Math.PI);
    // The bounce light alone (mode 1) keeps the sky where no surface was drawn, as the Three.js port's
    // composite does, so the two pictures differ only by their bounce light. The G-buffer is cleared
    // to the far depth, which is 0 on a reversed depth buffer.
    const isSky = renderer.reversedDepthBuffer === true ? depthNode.r.lessThanEqual(0) : depthNode.r.greaterThanEqual(1);
    const composite: THREE.Node = vec4(select(mode.equal(1).and(isSky.not()), diffuse, beauty.rgb.add(diffuse)), 1);

    /** Points the composite at the technique's irradiance texture, if the technique has replaced it. */
    function followIrradiance() {
        const current = technique.irradiance;
        const wrapped = irradiance.value as unknown as { sourceTexture?: GPUTexture };
        if (current && wrapped.sourceTexture !== current) irradiance.value = wrapIrradiance(current);
    }

    const size = new THREE.Vector2();
    let prepared = false;
    return {
        velocity: false,
        renderSize: null as { x: number; y: number } | null,
        mode,
        intensity,
        /** How many of the scene's ray tracing trees each builder made, from the platform's counters. */
        get treesBuiltBy(): Record<string, number> {
            const counters = gi.stats.counters['platform mesh trees'] ?? {};
            const built: Record<string, number> = {};
            if (counters['meshes on GPU trees']) built['gpu-hploc'] = counters['meshes on GPU trees'];
            if (counters['meshes on tinybvh trees']) built.tinybvh = counters['meshes on tinybvh trees'];
            return built;
        },
        /** Which of the technique's two paths traces the rays: one fused kernel, or the separate passes. */
        /** With the merged-statics lever: how many meshes share a tree, from the platform's tracer. */
        get mergedStatics() {
            return (gi as GIPlatformImpl).rays?.mergedStaticCounts ?? null;
        },
        /** Whether the last frame's rays read the sun from three's shadow map (false while every hit traces). */
        get sunShadowMapInUse() {
            return threeGI.sunShadowMapInUse;
        },
        get tracePath() {
            return technique.tracePath;
        },
        /** The solver's GPU memory: its probes, rays, history, merged light and irradiance maps. */
        get memory() {
            return technique.solver?.memory.total ?? 0;
        },
        /**
         * Bytes a tracer holds for the rays' hits. None on the platform: its tracer keeps nothing per
         * ray, and the rays with their results are the solver's ({@link rayBytes}).
         */
        hitScratchBytes: 0,
        /** The solver's bytes for the rays of the current screen: the lanes' records, their rays and their counts. */
        get rayBytes() {
            return technique.solver?.memory.rays ?? 0;
        },
        /** How full each cascade's probe pool was in the last frame. */
        readStats: (): Promise<SplitRcProbeStats> => technique.readStats(),
        /** Whether the frames' passes are timed. */
        timesPasses: passTimer?.enabled ?? false,
        /** Resolves when the next frame can be timed: the timer reads a few frames back at a time. */
        waitForPassTimer: async (): Promise<void> => passTimer?.waitForFreeSlot(),
        /**
         * The GPU time of every pass of each frame drawn since the last call, in
         * milliseconds by pass name, oldest frame first. Waits for the frames
         * still on the GPU. Empty when passes are not timed.
         */
        async takePassTimings(): Promise<Record<string, number>[]> {
            if (!passTimer) return [];
            await passTimer.drain();
            return passTimer.takeSamples().map((sample) => {
                const byName: Record<string, number> = {};
                for (const pass of sample.passes) byName[pass.name] = (byName[pass.name] ?? 0) + pass.gpuMs;
                return byName;
            });
        },
        /** Frames that went untimed because the timer had no room for them. */
        get untimedFrames() {
            return passTimer?.counters.framesWithoutSlot ?? 0;
        },
        getCompositeNode: () => composite,
        getTextureNode: (name: 'depth' | 'velocity') => (name === 'depth' ? depthNode : motion),
        update(r: THREE.WebGPURenderer, input: THREE.Scene, camera: THREE.PerspectiveCamera) {
            const { x: width, y: height } = this.renderSize ?? r.getDrawingBufferSize(size);
            if (!prepared || target.width !== width || target.height !== height) {
                target.setSize(width, height);
                prepared = true;
            }
            const previousTarget = r.getRenderTarget();
            const previousMRT = r.getMRT();
            try {
                r.setRenderTarget(target);
                r.setMRT(attachments);
                r.render(input, camera);
            } finally {
                r.setMRT(previousMRT);
                r.setRenderTarget(previousTarget);
            }
            // The GI frame: the scene sync and the platform's encode (submitted by ThreeGI). three's
            // projection carries the view offset a temporal upscaler jitters with, so the platform
            // rebuilds positions with the projection the depth was drawn with, and no jitter is added.
            markMoved();
            threeGI.update(camera);
            // The screen stage, where Split RC runs its whole frame. three replaces its targets'
            // textures when they are resized, so they are fetched every frame.
            const encoder = device.createCommandEncoder({ label: 'Split RC gallery screen stage' });
            passTimer?.beginFrame();
            gi.encodeScreen(encoder, {
                width,
                height,
                depth: backend.get(depth).texture,
                normal: backend.get(target.textures[1]).texture,
                normalEncoding: 'snorm-float',
            });
            passTimer?.resolve(encoder);
            device.queue.submit([encoder.finish()]);
            passTimer?.readback();
            followIrradiance();
        },
        dispose() {
            threeGI.dispose();
            gi.dispose();
            passTimer?.dispose();
            target.dispose();
        },
    };
}

/** The technique's irradiance texture for three: filterable half floats, read a texel a pixel. */
function wrapIrradiance(gpuTexture: GPUTexture | null): THREE.Texture {
    if (!gpuTexture) throw new Error('Split RC has no irradiance texture before prepare');
    return wrapGpuTexture(gpuTexture, { dimension: '2d', sampleType: 'float' });
}

/**
 * Frames of the platform alone until every mesh of the scene has its first
 * ray tracing tree. The technique traces nothing before (a ray would miss a
 * mesh without a tree), so without this wait the gallery's first frames
 * would have no light. The trees are built on the GPU or in a worker, so
 * each round gives the browser a turn.
 */
async function waitForTrees(gi: GIPlatform, threeGI: ThreeGI): Promise<void> {
    // Only the scene sync and the platform's frame run here, and neither needs a real view.
    const camera = new THREE.PerspectiveCamera();
    const deadline = performance.now() + TREE_WAIT_MS;
    for (;;) {
        threeGI.update(camera);
        await gi.device.queue.onSubmittedWorkDone();
        const trees = gi.stats.counters['platform mesh trees'] ?? {};
        if (trees['meshes waiting for a first tree'] === 0 && (trees['meshes on GPU trees'] ?? 0) + (trees['meshes on tinybvh trees'] ?? 0) > 0) return;
        if (performance.now() > deadline) throw new Error(`Split RC: the scene's ray tracing trees were not built within ${TREE_WAIT_MS / 1000} s`);
        await new Promise((resolve) => setTimeout(resolve, 0));
    }
}
