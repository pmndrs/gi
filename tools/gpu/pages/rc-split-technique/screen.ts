/**
 * An engine-free `FrameScreen` for `rc-split-technique`: an orthographic
 * camera looking straight down, a primary ray a pixel through the
 * platform's tracer, as `radiance-cache-probes/screen.ts` draws its screen.
 *
 * The camera looks down so that each pixel lands on a known point of the
 * floor, a fixed pitch apart, like the synthetic screens of `rc-split-solver`:
 * the answers there hold here too, and the world positions the technique
 * rebuilds from depth can be checked against those points.
 *
 * Each pixel's depth is its hit projected with the camera's own matrices,
 * the far plane where nothing was hit; its normal is the hit's shading
 * normal (facing the camera). The two ways each can be stored:
 *
 * - normals as signed floats (`rgba16float`, 'snorm-float') or as
 *   `n × 0.5 + 0.5` in `rgba8unorm` ('unorm');
 * - depth in an `r32float` texture or in a `depth32float` depth buffer
 *   (copied there from the float texture by a draw that writes
 *   `frag_depth`), and in either 0 near or reversed (1 near).
 *
 * With `FrameCamera.jitter` the screen is drawn as a host drawing with the
 * jittered projection `translate(jitter) × projection` would draw it: that
 * projection puts a point at its unjittered NDC plus the jitter, so the pixel
 * whose centre is at NDC `p` shows what the unjittered camera sees at
 * `p − jitter`, and that is where the pixel's primary ray goes. The depth is
 * projected with the jittered matrix (the translation leaves z and w alone).
 *
 * A test tool only.
 */

import type { FrameCamera, FrameScreen } from '../../../../packages/core/src/platform/contract/frame.ts';
import type { ComputeKernel } from '../../../../packages/core/src/platform/contract/wgsl.ts';
import type { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';

export type Vector = [number, number, number];

/**
 * How far a floor's normal stored as 0..1 bytes leans from the floor's own, in radians: (0, 1, 0)
 * stores its zeros as 128 / 255, which reads back as 1 / 255 on x and on z. Rays the technique
 * turns to the stored normal's side then reach that far below the floor's plane, and hit it.
 * With the directions' layout turned (`directionFrame: 'diagonal'`) the floor's plane cuts some
 * directions, whose centres stand above it, so those rays count; in the world frame no direction
 * straddles the plane and they fall in directions below it. The share of the half sphere within
 * that lean of the plane is about the lean itself, which bounds what the floor can add.
 */
export const UNORM_NORMAL_LEAN = Math.atan(Math.hypot(1 / 255, 1 / 255));

/**
 * What a check of light the same from every direction over a floor allows on top of its own
 * tolerance, as a share: {@link UNORM_NORMAL_LEAN} with 0..1 normals in the diagonal frame, else 0.
 * Measured 0.32 to 0.48% (Apple M5 Pro).
 */
export function unormLeanAllowance(storage: ScreenStorage, frame: string | undefined): number {
    return storage.normalEncoding === 'unorm' && frame === 'diagonal' ? UNORM_NORMAL_LEAN : 0;
}

/** How the page stores its screen: the ways `FrameScreen` allows for normals and depth. */
export interface ScreenStorage {
    readonly name: string;
    readonly normalEncoding: 'snorm-float' | 'unorm';
    /** `r32float`: a float colour texture. `depth32float`: a depth buffer. */
    readonly depth: 'r32float' | 'depth32float';
    /** Reversed-Z: 1 near, 0 where nothing was drawn. */
    readonly reversedDepth: boolean;
}

/** An orthographic view straight down onto the floor: `side` × `side` pixels `pitch` apart around `centre`. */
export interface DownView {
    /** The floor point under the middle of the screen; the camera is `height` above it. */
    readonly centre: Vector;
    readonly height: number;
    readonly pitch: number;
    readonly side: number;
}

/** The camera's near and far planes, metres from it. */
const NEAR = 0.001;
const FAR = 2;

/** Straight down: forward -y, right +x, so the screen's up is -z and row 0 lies at the lowest z. */
const FORWARD: Vector = [0, -1, 0];
const RIGHT: Vector = [1, 0, 0];
const UP: Vector = [0, 0, -1];

const dot = (a: Vector, b: Vector): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The camera's position: above the view's centre. */
export function cameraPosition(view: DownView): Vector {
    return [view.centre[0], view.centre[1] + view.height, view.centre[2]];
}

/** The floor point pixel (x, y) shows. */
export function pixelPoint(view: DownView, x: number, y: number): Vector {
    const { centre, pitch, side } = view;
    return [centre[0] + (x + 0.5 - side / 2) * pitch, centre[1], centre[2] + (y + 0.5 - side / 2) * pitch];
}

/** `FrameCamera` for the view: look-down view matrix and a WebGPU orthographic projection, reversed or not. */
export function downCamera(view: DownView, reversedDepth: boolean): FrameCamera {
    const eye = cameraPosition(view);
    const viewMatrix = [RIGHT[0], UP[0], -FORWARD[0], 0, RIGHT[1], UP[1], -FORWARD[1], 0, RIGHT[2], UP[2], -FORWARD[2], 0, -dot(RIGHT, eye), -dot(UP, eye), dot(FORWARD, eye), 1];
    const halfSize = (view.side * view.pitch) / 2;
    // Depth (distance - near) / (far - near), or 1 minus that when reversed; view-space z is minus the distance.
    const depthScale = reversedDepth ? 1 / (FAR - NEAR) : -1 / (FAR - NEAR);
    const depthOffset = reversedDepth ? FAR / (FAR - NEAR) : -NEAR / (FAR - NEAR);
    const projection = [1 / halfSize, 0, 0, 0, 0, 1 / halfSize, 0, 0, 0, 0, depthScale, 0, 0, 0, depthOffset, 1];
    return { position: eye, view: viewMatrix, projection, near: NEAR, far: FAR };
}

/** Column-major 4 × 4 product `a × b`, in f64. */
export function multiply(a: ArrayLike<number>, b: ArrayLike<number>): number[] {
    const out = new Array<number>(16).fill(0);
    for (let column = 0; column < 4; column++) {
        for (let row = 0; row < 4; row++) {
            for (let k = 0; k < 4; k++) out[column * 4 + row] += a[k * 4 + row] * b[column * 4 + k];
        }
    }
    return out;
}

/**
 * How the page's kernel makes each pixel's primary ray: from the camera's
 * basis, either an orthographic view (parallel rays from a plane) or a
 * perspective one (rays from the camera's position).
 */
export interface PrimaryRays {
    readonly position: Vector;
    readonly forward: Vector;
    readonly right: Vector;
    readonly up: Vector;
    /** Orthographic: half the view's width and height in metres. Perspective: tan of half the field of view (square). */
    readonly halfWidth: number;
    readonly halfHeight: number;
    readonly perspective: boolean;
}

/** A camera the page can draw its screen with: the `FrameCamera` it hands the platform, and its primary rays. */
export interface PageView {
    readonly side: number;
    frameCamera(reversedDepth: boolean): FrameCamera;
    readonly rays: PrimaryRays;
}

/** The look-down orthographic view as a `PageView`. */
export function downPageView(view: DownView): PageView {
    const halfSize = (view.side * view.pitch) / 2;
    return {
        side: view.side,
        frameCamera: (reversedDepth) => downCamera(view, reversedDepth),
        rays: { position: cameraPosition(view), forward: FORWARD, right: RIGHT, up: UP, halfWidth: halfSize, halfHeight: halfSize, perspective: false },
    };
}

/** A perspective camera at `position` looking at `target`, square, `fovYDeg` wide. */
export interface LookView {
    readonly position: Vector;
    readonly target: Vector;
    readonly fovYDeg: number;
    readonly side: number;
    /** The near and far planes, metres; 1 mm and 2 m when not given. A depth buffer clamps what lies beyond the far plane to it, so it must hold the scene. */
    readonly near?: number;
    readonly far?: number;
    /** `FrameCamera.jitter`: an offset in NDC, x right, y up. */
    readonly jitter?: readonly [number, number];
}

/** The jittered projection as `FrameCamera.jitter` defines it: `translate(jitter.x, jitter.y, 0) × projection`. */
export function jitteredProjection(camera: Pick<FrameCamera, 'projection' | 'jitter'>): number[] {
    const [x, y] = camera.jitter ?? [0, 0];
    const translate = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, 0, 1];
    return multiply(translate, camera.projection);
}

const cross = (a: Vector, b: Vector): Vector => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a: Vector): Vector => {
    const length = Math.hypot(a[0], a[1], a[2]);
    return [a[0] / length, a[1] / length, a[2] / length];
};

/** A perspective `PageView`: a look-at view and WebGPU's 0..1-depth perspective, reversed (1 near) when asked. */
export function lookPageView(look: LookView): PageView {
    const eye = look.position;
    const near = look.near ?? NEAR;
    const far = look.far ?? FAR;
    const forward = normalize([look.target[0] - eye[0], look.target[1] - eye[1], look.target[2] - eye[2]]);
    // Looking straight up or down, y can't be the up hint.
    const hint: Vector = Math.abs(forward[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
    const right = normalize(cross(forward, hint));
    const up = cross(right, forward);
    const tanHalf = Math.tan((look.fovYDeg * Math.PI) / 360);
    return {
        side: look.side,
        frameCamera(reversedDepth) {
            const view = [right[0], up[0], -forward[0], 0, right[1], up[1], -forward[1], 0, right[2], up[2], -forward[2], 0, -dot(right, eye), -dot(up, eye), dot(forward, eye), 1];
            const f = 1 / tanHalf;
            const projection = [f, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, (near * far) / (near - far), 0];
            // Reversed-Z: depth' = 1 - depth, which in clip space is z' = w - z.
            const reverse = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 1, 1];
            const camera: FrameCamera = { position: eye, view, projection: reversedDepth ? multiply(reverse, projection) : projection, near, far };
            return look.jitter ? { ...camera, jitter: look.jitter } : camera;
        },
        rays: { position: eye, forward, right, up, halfWidth: tanHalf, halfHeight: tanHalf, perspective: true },
    };
}

function screenWgsl(normalFormat: GPUTextureFormat, unorm: boolean): string {
    return /* wgsl */ `
struct PageCamera {
    viewProjection: mat4x4f,
    position: vec4f,
    right: vec4f,     // xyz: unit right; w: half the view's width
    up: vec4f,        // xyz: unit up; w: half its height
    forward: vec4f,   // xyz: unit forward; w: the depth where nothing was hit
    // xy: the screen's size; z: 1 for perspective rays from the position, 0 for parallel ones.
    size: vec4u,
    // xy: FrameCamera.jitter, in NDC (x right, y up).
    jitter: vec4f,
}
@group(1) @binding(0) var<uniform> pageCamera: PageCamera;
@group(1) @binding(1) var pageDepth: texture_storage_2d<r32float, write>;
@group(1) @binding(2) var pageNormal: texture_storage_2d<${normalFormat}, write>;

const PAGE_UNORM_NORMALS: bool = ${unorm};

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = pageCamera.size.xy;
    if (any(id.xy >= size)) {
        return;
    }
    // Pixel centre in [-1, 1], y up; row 0 is the top. The jittered projection draws there what the
    // unjittered camera sees at the centre minus the jitter, so that is where the ray goes.
    let pixelCentre = vec2f((f32(id.x) + 0.5) / f32(size.x) * 2.0 - 1.0, 1.0 - (f32(id.y) + 0.5) / f32(size.y) * 2.0);
    let ndc = pixelCentre - pageCamera.jitter.xy;
    let across = pageCamera.right.xyz * ndc.x * pageCamera.right.w + pageCamera.up.xyz * ndc.y * pageCamera.up.w;
    let perspective = pageCamera.size.z != 0u;
    let origin = select(pageCamera.position.xyz + across, pageCamera.position.xyz, perspective);
    let direction = select(pageCamera.forward.xyz, normalize(pageCamera.forward.xyz + across), perspective);
    let ray = GiRay(origin, 0.0, direction, 1.0e27);
    let hit = giTraceClosest(ray);
    var depth = pageCamera.forward.w;
    var normal = vec3f(0.0);
    if (hit.t >= 0.0) {
        let clip = pageCamera.viewProjection * vec4f(origin + ray.direction * hit.t, 1.0);
        depth = clip.z / clip.w;
        normal = giSurfaceAt(ray, hit).normal;
    }
    textureStore(pageDepth, id.xy, vec4f(depth, 0.0, 0.0, 0.0));
    textureStore(pageNormal, id.xy, vec4f(select(normal, normal * 0.5 + 0.5, PAGE_UNORM_NORMALS), 1.0));
}
`;
}

/** Copies the float depth into the depth buffer: a triangle over the screen that writes each pixel's depth. */
const DEPTH_COPY_WGSL = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fragmentMain(@builtin(position) position: vec4f) -> @builtin(frag_depth) f32 {
    return textureLoad(source, vec2u(position.xy), 0).x;
}
`;

const STAGE_COMPUTE = 0x4;
const UNIFORM_BYTES = 160;

/** Draws the page's screen for a view, on the platform's tracer. */
export class PageScreen {
    readonly screen: FrameScreen;
    private readonly uniforms: GPUBuffer;
    private readonly group: GPUBindGroup;
    private readonly depthColor: GPUTexture;
    private readonly depthCopy: { pipeline: GPURenderPipeline; group: GPUBindGroup; target: GPUTexture } | null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly kernel: ComputeKernel,
        storage: ScreenStorage,
        side: number,
    ) {
        const normalFormat: GPUTextureFormat = storage.normalEncoding === 'unorm' ? 'rgba8unorm' : 'rgba16float';
        const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
        this.depthColor = device.createTexture({ label: 'page depth (float)', size: [side, side], format: 'r32float', usage });
        const normal = device.createTexture({ label: 'page normal', size: [side, side], format: normalFormat, usage });
        this.uniforms = device.createBuffer({ label: 'page camera', size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.group = device.createBindGroup({
            layout: kernel.ownLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: this.uniforms } },
                { binding: 1, resource: this.depthColor.createView() },
                { binding: 2, resource: normal.createView() },
            ],
        });
        this.depthCopy = storage.depth === 'depth32float' ? createDepthCopy(device, this.depthColor, side) : null;
        const depth = this.depthCopy?.target ?? this.depthColor;
        this.screen = { width: side, height: side, depth, normal, normalEncoding: storage.normalEncoding, reversedDepth: storage.reversedDepth };
    }

    static async create(platform: GIPlatformImpl, device: GPUDevice, storage: ScreenStorage, side: number): Promise<PageScreen> {
        const normalFormat: GPUTextureFormat = storage.normalEncoding === 'unorm' ? 'rgba8unorm' : 'rgba16float';
        const kernel = await platform.kernels.computeKernel({
            label: `rc-split-technique screen (${storage.name})`,
            modules: [platform.shade.module],
            code: screenWgsl(normalFormat, storage.normalEncoding === 'unorm'),
            entryPoint: 'main',
            ownGroups: [
                {
                    label: 'rc-split-technique screen group 1',
                    entries: [
                        { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
                        { binding: 1, visibility: STAGE_COMPUTE, storageTexture: { access: 'write-only', format: 'r32float' } },
                        { binding: 2, visibility: STAGE_COMPUTE, storageTexture: { access: 'write-only', format: normalFormat } },
                    ],
                },
            ],
        });
        return new PageScreen(device, kernel, storage, side);
    }

    /** Records the primary rays for the camera (whose `FrameCamera` the page gives `encode`), then the depth buffer's copy. */
    encode(encoder: GPUCommandEncoder, camera: FrameCamera, rays: PrimaryRays): void {
        const { width, height } = this.screen;
        const farDepth = this.screen.reversedDepth ? 0 : 1;
        const words = new ArrayBuffer(UNIFORM_BYTES);
        const floats = new Float32Array(words);
        floats.set(multiply(jitteredProjection(camera), camera.view), 0);
        floats.set([...rays.position, 0, ...rays.right, rays.halfWidth, ...rays.up, rays.halfHeight, ...rays.forward, farDepth], 16);
        new Uint32Array(words, 128, 4).set([width, height, rays.perspective ? 1 : 0, 0]);
        floats.set([...(camera.jitter ?? [0, 0]), 0, 0], 36);
        this.device.queue.writeBuffer(this.uniforms, 0, words);
        const pass = encoder.beginComputePass({ label: 'rc-split-technique screen' });
        this.kernel.bind(pass);
        pass.setBindGroup(1, this.group);
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
        pass.end();
        const copy = this.depthCopy;
        if (copy) {
            const draw = encoder.beginRenderPass({
                label: 'rc-split-technique depth buffer',
                colorAttachments: [],
                depthStencilAttachment: { view: copy.target.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
            });
            draw.setPipeline(copy.pipeline);
            draw.setBindGroup(0, copy.group);
            draw.draw(3);
            draw.end();
        }
    }

    dispose(): void {
        this.depthColor.destroy();
        this.depthCopy?.target.destroy();
        this.screen.normal.destroy();
        this.uniforms.destroy();
    }
}

function createDepthCopy(device: GPUDevice, source: GPUTexture, side: number): { pipeline: GPURenderPipeline; group: GPUBindGroup; target: GPUTexture } {
    const layout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } }] });
    const module = device.createShaderModule({ label: 'rc-split-technique depth copy', code: DEPTH_COPY_WGSL });
    const pipeline = device.createRenderPipeline({
        label: 'rc-split-technique depth copy',
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        vertex: { module, entryPoint: 'vertexMain' },
        fragment: { module, entryPoint: 'fragmentMain', targets: [] },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
        primitive: { topology: 'triangle-list' },
    });
    const target = device.createTexture({
        label: 'page depth buffer',
        size: [side, side],
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: source.createView() }] });
    return { pipeline, group, target };
}
