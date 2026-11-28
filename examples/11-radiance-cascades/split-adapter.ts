import * as THREE from 'three/webgpu';
import { diffuseColor, mrt, normalWorld, output, screenUV, select, texture, uniform, vec4, velocity } from 'three/tsl';
import { SHADED_FORMAT, SplitRadianceCascades, type SplitRcOptions, type SplitRcProbeStats } from '@pmndrs/gi/radiance-cascades';
import { GpuTimer } from '../../packages/ddgi-core/src/platform/timing/gpu-timer.ts';
import { createIntervalScene } from './interval-scene.ts';

/** What the adapter needs of three's WebGPU backend: the device, and the GPU texture behind a three texture. */
export interface RawBackend {
    device: GPUDevice;
    get(texture: THREE.Texture): { texture: GPUTexture };
}

/**
 * The world position of every pixel, rebuilt from the raster depth buffer.
 * Written as 32-bit floats: 16-bit floats step by 7.8 mm between 8 and 16 m
 * from the origin, which moves a surface across the solver's cell faces and
 * puts ray starts behind the surface they left.
 */
const reconstruct = /* wgsl */ `
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var position: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> worldFromClip: mat4x4f;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(depth);
    if (any(id.xy >= size)) {
        return;
    }
    let pixel = vec2i(id.xy);
    let z = textureLoad(depth, pixel, 0);
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let world = worldFromClip * vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), z, 1.0);
    // Alpha says whether the pixel has a surface: the far plane is background.
    textureStore(position, pixel, select(vec4f(0.0), vec4f(world.xyz / world.w, 1.0), z < 1.0));
}`;

/**
 * Runs Split RC (`SplitRadianceCascades`) on the gallery's Three.js scene:
 * renders the G-buffer, rebuilds world positions, runs the solver with the
 * scene's ray tracer, and offers the result as nodes to composite.
 *
 * @param timePasses Whether every compute pass of the frame is timed on the
 * GPU, for `takePassTimings`. Needs the device's `timestamp-query` feature.
 */
export async function createSplitAdapter(renderer: THREE.WebGPURenderer, scene: THREE.Scene, movingMeshes: THREE.Mesh[], options: SplitRcOptions, timePasses = false) {
    const backend = renderer.backend as unknown as RawBackend;
    const { device } = backend;
    const solver = await SplitRadianceCascades.create(device, options);
    const passTimer = timePasses && device.features.has('timestamp-query') ? new GpuTimer(device) : null;
    await passTimer?.ready;
    const geometry = await createIntervalScene(device, scene, { movingMeshes });
    const positionPass = await device.createComputePipelineAsync({
        label: 'Split RC gallery world position',
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: reconstruct }) },
    });
    const matrix = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const clipInverse = new THREE.Matrix4();
    const packedMatrix = new Float32Array(16);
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
    let positions: GPUTexture | undefined;
    let positionBindings: GPUBindGroup;
    let screen: { worldPosition: GPUTextureView; worldNormal: GPUTextureView; width: number; height: number };
    let shadedView: GPUTextureView;
    return {
        velocity: false,
        renderSize: null as { x: number; y: number } | null,
        mode,
        intensity,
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
            const resized = !positions || target.width !== width || target.height !== height;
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
                positions?.destroy();
                positions = device.createTexture({
                    label: 'Split RC visible positions',
                    size: [width, height],
                    format: 'rgba32float',
                    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
                });
                const positionView = positions.createView();
                screen = { worldPosition: positionView, worldNormal: backend.get(target.textures[1]).texture.createView(), width, height };
                shadedView = backend.get(irradiance).texture.createView({ baseMipLevel: 0, mipLevelCount: 1 });
                positionBindings = device.createBindGroup({
                    layout: positionPass.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: backend.get(depth).texture.createView() },
                        { binding: 1, resource: positionView },
                        { binding: 2, resource: { buffer: matrix } },
                    ],
                });
            }
            clipInverse.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse).toArray(packedMatrix);
            device.queue.writeBuffer(matrix, 0, packedMatrix);
            const encoder = device.createCommandEncoder({ label: 'Split RC gallery frame' });
            passTimer?.beginFrame();
            const pass = encoder.beginComputePass({ label: 'Split RC gallery world position', timestampWrites: passTimer?.computePass('gallery/world-position') });
            pass.setPipeline(positionPass);
            pass.setBindGroup(0, positionBindings);
            pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
            pass.end();
            geometry.sync();
            camera.getWorldPosition(eye);
            solver.encode(encoder, { screen, camera: [eye.x, eye.y, eye.z], transport: geometry.transport, shaded: shadedView, timer: passTimer ?? undefined });
            passTimer?.resolve(encoder);
            device.queue.submit([encoder.finish()]);
            passTimer?.readback();
        },
        dispose() {
            solver.dispose();
            passTimer?.dispose();
            geometry.dispose();
            positions?.destroy();
            matrix.destroy();
            irradiance.dispose();
            target.dispose();
        },
    };
}
