/**
 * World positions from depth: the screen's `worldPosition` texture that the
 * solver reads (`SplitRcScreen`), rebuilt from the host's depth buffer.
 *
 * The GI platform hands a screen technique depth, not positions, and the
 * gallery's three.js adapter has only a depth buffer too, so both use this
 * one pass. It writes `rgba32float`: 16-bit floats step by 7.8 mm between 8
 * and 16 m from the origin, which moves a surface across the solver's cell
 * faces and puts ray starts behind the surface they left. Alpha is 1 on a
 * surface and 0 where nothing was drawn (the far plane).
 *
 * The matrix (`camera.ts`, as the radiance cache's): the
 * inverse of the jittered projection × view × translate(eye), worked out in
 * f64, with the eye added after the divide. In f32 a plain inverse
 * view-projection loses a far point's position to the matrix's translation
 * when the camera is far from the origin.
 *
 * The texture is kept for now. Reading depth in each of the solver's passes
 * that need a position would remove it; that belongs with the memory work
 * (PLAN, "Browser and device limits").
 */

import type { FrameCamera } from '@pmndrs/gi-core/platform/contract/frame';
import { eyeRelativeClipInverse } from './camera.ts';
import { GPU_BUFFER_USAGE, GPU_SHADER_STAGE, GPU_TEXTURE_USAGE } from './gpu-constants.ts';

/** The format of the positions: 32-bit floats, see above. */
export const POSITION_FORMAT: GPUTextureFormat = 'rgba32float';

/** Bytes of a texel of {@link POSITION_FORMAT}. */
const POSITION_TEXEL_BYTES = 16;

/** Threads along each side of a workgroup: one thread a pixel. */
const WORKGROUP_SIDE = 8;

/** Bytes of `SplitRcPositionFrame`, and the byte offsets of its fields. */
const FRAME_BYTES = 80;
const FRAME_OFFSET = { clipToEyeRelative: 0, eye: 64, reversedDepth: 76 } as const;

/** The pass's bindings, all in group 0. */
const BINDING = { frame: 0, depth: 1, positions: 2 } as const;

const POSITIONS_WGSL = /* wgsl */ `
struct SplitRcPositionFrame {
    // inverse(projection x view x translate(eye)), with the frame's jitter in the projection:
    // a point in clip space to the same point relative to the eye.
    clipToEyeRelative: mat4x4f,
    // The camera's world position, added after the divide.
    eye: vec3f,
    // 1 when depth 1 is near (reversed-Z), so that nothing drawn is depth 0.
    reversedDepth: u32,
}

@group(0) @binding(${BINDING.frame}) var<uniform> frame: SplitRcPositionFrame;
// A depth format read through its depth aspect, or a one-channel float colour format.
@group(0) @binding(${BINDING.depth}) var depth: texture_2d<f32>;
@group(0) @binding(${BINDING.positions}) var positions: texture_storage_2d<${POSITION_FORMAT}, write>;

@compute @workgroup_size(${WORKGROUP_SIDE}, ${WORKGROUP_SIDE})
fn writePositions(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(positions);
    if (any(id.xy >= size)) {
        return;
    }
    let z = textureLoad(depth, id.xy, 0).x;
    // A pixel at the far plane drew nothing: alpha 0 tells the solver it has no surface.
    let farDepth = select(1.0, 0.0, frame.reversedDepth != 0u);
    if (z == farDepth) {
        textureStore(positions, id.xy, vec4f(0.0));
        return;
    }
    // The pixel's centre in normalised device coordinates: x right, y up, row 0 at the top.
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let clip = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    let eyeRelative = frame.clipToEyeRelative * clip;
    textureStore(positions, id.xy, vec4f(frame.eye + eyeRelative.xyz / eyeRelative.w, 1.0));
}
`;

/** The camera the depth was drawn with: `FrameCamera`'s fields, its `projection` and `jitter` as the platform defines them. */
export type SplitRcPositionCamera = Pick<FrameCamera, 'position' | 'view' | 'projection' | 'jitter'>;

/** What one frame's positions are made from. */
export interface SplitRcPositionInput {
    /**
     * The host's depth: a depth format (`depth24plus`, `depth32float`) or a
     * one-channel float colour format (`r32float`), with the
     * `TEXTURE_BINDING` usage. 0 is near unless `reversedDepth`.
     */
    readonly depth: GPUTexture;
    readonly reversedDepth?: boolean;
    /** The camera the depth was drawn with. */
    readonly camera: SplitRcPositionCamera;
    /** The screen's size: the positions' size. The depth texture must be at least as large. */
    readonly width: number;
    readonly height: number;
    /** Times the pass, when the host measures its frame. */
    readonly timestampWrites?: GPUComputePassTimestampWrites;
}

export class SplitRcPositions {
    private target: { texture: GPUTexture; view: GPUTextureView } | null = null;
    private depthBinding: { depth: GPUTexture; view: GPUTextureView; group: GPUBindGroup } | null = null;
    private readonly frameWords = new ArrayBuffer(FRAME_BYTES);

    private constructor(
        private readonly device: GPUDevice,
        private readonly pipeline: GPUComputePipeline,
        private readonly groupLayout: GPUBindGroupLayout,
        private readonly frame: GPUBuffer,
    ) {}

    /** Compiles the pass. */
    static async create(device: GPUDevice): Promise<SplitRcPositions> {
        const compute = GPU_SHADER_STAGE.COMPUTE;
        // Not 'auto': a depth format and r32float both bind as 'unfilterable-float', which 'auto' would not ask for.
        const groupLayout = device.createBindGroupLayout({
            label: 'Split RC world positions',
            entries: [
                { binding: BINDING.frame, visibility: compute, buffer: { type: 'uniform' } },
                { binding: BINDING.depth, visibility: compute, texture: { sampleType: 'unfilterable-float' } },
                { binding: BINDING.positions, visibility: compute, storageTexture: { access: 'write-only', format: POSITION_FORMAT } },
            ],
        });
        const pipeline = await device.createComputePipelineAsync({
            label: 'Split RC world positions',
            layout: device.createPipelineLayout({ label: 'Split RC world positions', bindGroupLayouts: [groupLayout] }),
            compute: { module: device.createShaderModule({ label: 'Split RC world positions', code: POSITIONS_WGSL }), entryPoint: 'writePositions' },
        });
        const frame = device.createBuffer({ label: 'Split RC world position camera', size: FRAME_BYTES, usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST });
        return new SplitRcPositions(device, pipeline, groupLayout, frame);
    }

    /** The positions of the latest {@link encode}, or null before the first. Has `COPY_SRC`, for tests. */
    get texture(): GPUTexture | null {
        return this.target?.texture ?? null;
    }

    /** Bytes of GPU memory held: the positions and the camera's constants. */
    get bytes(): number {
        const texture = this.target?.texture;
        return this.frame.size + (texture ? texture.width * texture.height * POSITION_TEXEL_BYTES : 0);
    }

    /**
     * Encodes the pass that rebuilds the positions, and returns a view of
     * them for the solver's `SplitRcScreen.worldPosition`. The camera's
     * constants are written to the queue here: submit the encoder before the
     * next call.
     */
    encode(encoder: GPUCommandEncoder, input: SplitRcPositionInput): GPUTextureView {
        const { width, height } = input;
        if (input.depth.width < width || input.depth.height < height) {
            throw new RangeError(`Split RC: the depth texture is ${input.depth.width} x ${input.depth.height}, smaller than the ${width} x ${height} screen`);
        }
        const target = this.targetFor(width, height);
        const group = this.groupFor(input.depth, target.view);

        const floats = new Float32Array(this.frameWords);
        floats.set(eyeRelativeClipInverse(input.camera), FRAME_OFFSET.clipToEyeRelative / 4);
        floats.set(input.camera.position, FRAME_OFFSET.eye / 4);
        new Uint32Array(this.frameWords)[FRAME_OFFSET.reversedDepth / 4] = input.reversedDepth === true ? 1 : 0;
        this.device.queue.writeBuffer(this.frame, 0, this.frameWords);

        const pass = encoder.beginComputePass({ label: 'Split RC world positions', timestampWrites: input.timestampWrites });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(width / WORKGROUP_SIDE), Math.ceil(height / WORKGROUP_SIDE));
        pass.end();
        return target.view;
    }

    dispose(): void {
        this.target?.texture.destroy();
        this.target = null;
        this.depthBinding = null;
        this.frame.destroy();
    }

    /** The positions texture for a screen size, made again only when the size changes. */
    private targetFor(width: number, height: number): { texture: GPUTexture; view: GPUTextureView } {
        const current = this.target;
        if (current && current.texture.width === width && current.texture.height === height) return current;
        current?.texture.destroy();
        const texture = this.device.createTexture({
            label: 'Split RC world positions',
            size: [width, height],
            format: POSITION_FORMAT,
            usage: GPU_TEXTURE_USAGE.STORAGE_BINDING | GPU_TEXTURE_USAGE.TEXTURE_BINDING | GPU_TEXTURE_USAGE.COPY_SRC,
        });
        this.target = { texture, view: texture.createView() };
        this.depthBinding = null;
        return this.target;
    }

    /** The bind group over the host's depth and the positions, made again only when either changes. */
    private groupFor(depth: GPUTexture, positions: GPUTextureView): GPUBindGroup {
        const current = this.depthBinding;
        if (current && current.depth === depth) return current.group;
        if ((depth.usage & GPU_TEXTURE_USAGE.TEXTURE_BINDING) === 0) {
            throw new Error('Split RC reads the depth texture in a compute pass, so it needs the TEXTURE_BINDING usage');
        }
        // A depth format is read through its depth aspect alone (depth24plus-stencil8 has two).
        const isDepthFormat = depth.format.startsWith('depth');
        const view = depth.createView({ aspect: isDepthFormat ? 'depth-only' : 'all', baseMipLevel: 0, mipLevelCount: 1 });
        const group = this.device.createBindGroup({
            label: 'Split RC world positions',
            layout: this.groupLayout,
            entries: [
                { binding: BINDING.frame, resource: { buffer: this.frame } },
                { binding: BINDING.depth, resource: view },
                { binding: BINDING.positions, resource: positions },
            ],
        });
        this.depthBinding = { depth, view, group };
        return group;
    }
}
