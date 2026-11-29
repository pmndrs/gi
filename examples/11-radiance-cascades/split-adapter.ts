import * as THREE from 'three/webgpu';
import { diffuseColor, mrt, normalWorld, output, screenUV, select, texture, uniform, vec4, velocity } from 'three/tsl';
import { SHADED_FORMAT, SplitRadianceCascades, SplitRcPositions, type SplitRcOptions, type SplitRcProbeStats } from '@pmndrs/gi/radiance-cascades';
import { GpuTimer } from '../../packages/ddgi-core/src/platform/timing/gpu-timer.ts';
import { createIntervalScene, type IntervalSceneOptions } from './interval-scene.ts';

/** What the adapter needs of three's WebGPU backend: the device, and the GPU texture behind a three texture. */
export interface RawBackend {
    device: GPUDevice;
    get(texture: THREE.Texture): { texture: GPUTexture };
}

/**
 * Runs Split RC (`SplitRadianceCascades`) on the gallery's Three.js scene:
 * renders the G-buffer, rebuilds world positions, runs the solver with the
 * scene's ray tracer, and offers the result as nodes to composite.
 *
 * @param timePasses Whether every compute pass of the frame is timed on the
 * GPU, for `takePassTimings`. Needs the device's `timestamp-query` feature.
 * @param trees How the scene's ray tracing trees are built (`IntervalSceneOptions`).
 */
export async function createSplitAdapter(
    renderer: THREE.WebGPURenderer, scene: THREE.Scene, movingMeshes: THREE.Mesh[], options: SplitRcOptions, timePasses = false,
    trees: Pick<IntervalSceneOptions, 'meshTrees' | 'separateObjects'> = {},
) {
    const backend = renderer.backend as unknown as RawBackend;
    const { device } = backend;
    const solver = await SplitRadianceCascades.create(device, options);
    const passTimer = timePasses && device.features.has('timestamp-query') ? new GpuTimer(device) : null;
    await passTimer?.ready;
    const geometry = await createIntervalScene(device, scene, { movingMeshes, ...trees });
    // World positions rebuilt from the raster depth buffer: the solver's own pass, which the GI
    // platform's technique uses too (32-bit floats; see positions.ts).
    const positions = await SplitRcPositions.create(device);
    const eye = new THREE.Vector3();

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

    // The solver writes irradiance; a surface sends on albedo / pi of it. The texture is three's
    // half-float storage texture, which is the format the solver writes.
    if (SHADED_FORMAT !== 'rgba16float') throw new Error(`The gallery's irradiance texture is rgba16float, the solver writes ${SHADED_FORMAT}`);
    const irradiance = new THREE.StorageTexture();
    irradiance.type = THREE.HalfFloatType;
    irradiance.generateMipmaps = false;
    const mode = uniform(0);
    const intensity = uniform(1);
    const albedo = texture(target.textures[2], screenUV);
    const beauty = texture(target.texture, screenUV);
    const diffuse = texture(irradiance, screenUV).rgb.mul(albedo.rgb, intensity, 1 / Math.PI);
    const composite: THREE.Node = vec4(select(mode.equal(1), diffuse, beauty.rgb.add(diffuse)), 1);

    const size = new THREE.Vector2();
    let prepared = false;
    let worldNormal: GPUTextureView;
    let shadedView: GPUTextureView;
    return {
        velocity: false,
        renderSize: null as { x: number; y: number } | null,
        mode,
        intensity,
        /** How many ray tracing trees each builder made (`createIntervalScene`). */
        treesBuiltBy: geometry.treesBuiltBy,
        get memory() {
            return solver.memory.total;
        },
        get hitScratchBytes() {
            return geometry.transport.scratchBytes;
        },
        /** How full each cascade's probe pool was in the last frame. */
        readStats: (): Promise<SplitRcProbeStats> => solver.readStats(),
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
            const resized = !prepared || target.width !== width || target.height !== height;
            if (resized) {
                target.setSize(width, height);
                irradiance.setSize(width, height, 1);
                r.initTexture(irradiance);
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
            if (resized) {
                worldNormal = backend.get(target.textures[1]).texture.createView();
                shadedView = backend.get(irradiance).texture.createView({ baseMipLevel: 0, mipLevelCount: 1 });
                prepared = true;
            }
            camera.getWorldPosition(eye);
            const encoder = device.createCommandEncoder({ label: 'Split RC gallery frame' });
            passTimer?.beginFrame();
            // three's projection carries the view offset a temporal upscaler jitters with, so no jitter is added.
            const worldPosition = positions.encode(encoder, {
                depth: backend.get(depth).texture,
                camera: { position: [eye.x, eye.y, eye.z], view: camera.matrixWorldInverse.elements, projection: camera.projectionMatrix.elements },
                width,
                height,
                timestampWrites: passTimer?.computePass('gallery/world-position'),
            });
            geometry.sync();
            const screen = { worldPosition, worldNormal, width, height };
            solver.encode(encoder, { screen, camera: [eye.x, eye.y, eye.z], transport: geometry.transport, shaded: shadedView, timer: passTimer ?? undefined });
            passTimer?.resolve(encoder);
            device.queue.submit([encoder.finish()]);
            passTimer?.readback();
        },
        dispose() {
            solver.dispose();
            passTimer?.dispose();
            geometry.dispose();
            positions.dispose();
            irradiance.dispose();
            target.dispose();
        },
    };
}
