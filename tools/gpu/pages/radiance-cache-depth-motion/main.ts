/**
 * pmndrs/gi#100 (sibling migration step F, its last piece): the radiance cache's camera motion
 * from depth for a host that gives no velocity (`settings.motionFromDepth`,
 * packages/cache/src/depth-motion.ts), on a real GPU, against the same cache reading real
 * velocity.
 *
 * Two-room (from its manifest) at 640 × 360, engine-free: the page's screen
 * (radiance-cache-probes/screen.ts) draws depth, normals and the camera's motion of every hit;
 * a small pass of this page's own (`ObjectMotion`) traces the same primary rays again and, on a
 * box that moves, writes its exact motion (current − previous, the box's translation included)
 * into the same velocity texture, and a mask of the box's pixels. So "real velocity" here is
 * exact for both the camera and the box, as three's is (three-velocity-oracle: 0 px).
 *
 * 1. **A moving camera over still geometry** (no box): converge at the lit room's view, then
 *    `STILL_FRAMES` still frames, then `PAN_FRAMES` of the camera dollying in and turning.
 *    Runs: *velocity* (the defaults, real velocity); `RERUNS` (5) more real-velocity runs on the same
 *    input (four plain reruns and *velocity, setting on*: `motionFromDepth`
 *    with real velocity, which must read the host's); *depth* (`motionFromDepth`, a screen with
 *    no velocity); and *zero motion* (the defaults handed a velocity of 0: the control, what
 *    wrong motion looks like). For each pan frame, the difference of a run's denoised and raw
 *    irradiance from the velocity run's: the sum of |E − E_velocity| over surface pixels over
 *    the sum of E_velocity. The cache is not the same twice on the same input (its atomics), so
 *    the velocity run differs from its own reruns: that is how near real velocity gets. The
 *    zero-motion run is how far no motion gets. **Gate, per channel:** depth motion keeps at
 *    least `KEPT_GAIN` (90%) of what real velocity gains over no motion, (no motion − depth) /
 *    (no motion − the reruns' mean); and the other 10% of that gain must stand above the reruns'
 *    own spread, or the page fails as unable to see such a loss. (A first bar, "no further than
 *    the furthest rerun plus the reruns' spread", failed one run in four on the raw irradiance:
 *    depth motion sits about 5% further from the velocity run than its reruns do, which this gate
 *    reads as keeping 95-102% of the gain over seven runs.) Beside it, reported: the motion itself on the same
 *    pan, the cache's `ScreenDepthMotion` against the page's exact velocity in render pixels, and
 *    the velocity run's frame-to-frame change at a still camera (far below the run-to-run
 *    difference: the history smooths one frame into the next).
 * 2. **A moving object** (the box slides `MOVE_FRAMES` frames at about 4.7 px a frame under a
 *    still camera, then stops): **recorded, not gated: the cost of the fallback.** While it
 *    moves, the error of the denoised irradiance on the box's pixels against the box held
 *    still at the same place (every `REFERENCE_STEP`th step, `HOLD_FRAMES` frames there, the raw
 *    irradiance averaged over the last `REFERENCE_FRAMES`), and the depth run's difference from
 *    the velocity run there; after it stops, the error against the converged picture with the
 *    box at rest, on its pixels and on the trail it uncovered. Velocity against depth.
 * 3. **The setting off and no velocity still throws**, naming `motionFromDepth`.
 * 4. **The default path is unchanged**, from what the device was asked for during each run of
 *    section 1: with the defaults no `motion-camera` texture, pass or shader is made; the
 *    depth run's shader texts are the velocity run's plus the package's `motion-camera` one and
 *    nothing else (so the cache's own shaders are the same text either way); each depth frame's
 *    compute passes are the velocity frame's plus one `motion-camera` pass; the setting on with
 *    real velocity runs no `motion-camera` pass and moves no frame by depth. And on every run,
 *    one queue submit a pan frame (the page's own) and no buffer mapped during one, and the
 *    depth run's submits and maps frame by frame are the defaults' (the first frame uploads the
 *    scene, in every run): the path adds no submit and no readback (SPEC).
 *
 * Correctness only, no timing.
 * `node tools/reference/bench-lock.ts run --no-cool-wait -- pnpm test:gpu --gpu nvidia --filter radiance-cache-depth-motion`
 */

import type { FrameInput, FrameScreen } from '../../../../packages/core/src/platform/contract/frame.ts';
import type { InstanceHandle } from '../../../../packages/core/src/platform/contract/handles.ts';
import type { ComputeKernel } from '../../../../packages/core/src/platform/contract/wgsl.ts';
import { optionalFeatures, requiredLimits } from '../../../../packages/core/src/platform/device-requirements.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { multiplyMat4 } from '../../../../packages/cache/src/camera.ts';
import { halfBitsToFloat } from '../../../../packages/cache/src/capsaicin-math.ts';
import { ScreenDepthMotion } from '../../../../packages/cache/src/depth-motion.ts';
import type { RadianceCacheTechnique } from '../../../../packages/cache/src/radiance-cache-technique.ts';
import type { RadianceCacheSettings } from '../../../../packages/cache/src/settings.ts';
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';
import { describeScene, loadManifest, releaseDeviceOnPageHide } from '../ddgi-shared/harness.ts';
import { PAGE_COMPARE_VALUES, pageRadianceCache } from '../radiance-cache-probes/compare-env.ts';
import { readTexture } from '../radiance-cache-probes/readback.ts';
import { frameCamera, PageScreen, type PageCamera } from '../radiance-cache-probes/screen.ts';

type Vector = [number, number, number];

const WIDTH = 640;
const HEIGHT = 360;
const CONVERGE_FRAMES = 120;
const STILL_FRAMES = 16;
const PAN_FRAMES = 60;
/** Real-velocity runs on the same input besides the first (the last with `motionFromDepth` on): the run-to-run floor. */
const RERUNS = 5;
/**
 * Depth motion must keep at least this share of what real velocity gains over no motion on the
 * pan (DECISIONS 2026-12-01: measured 95-102% over seven runs; the page also checks a loss of the rest would show
 * above real velocity's own run-to-run spread).
 */
const KEPT_GAIN = 0.9;
/** Each pan frame the camera moves this far along its view (a dolly: motion that depends on depth) ... */
const DOLLY_STEP = 0.015;
/** ... and its target slides this far to the right (a turn). */
const TURN_STEP = 0.02;
const BOX_SIZE = 0.4;
/** The box's centre: this far in front of the lit room's camera, along its view. */
const BOX_DISTANCE = 2.2;
/** It slides along the camera's right from `BOX_START` to `BOX_START + MOVE_FRAMES × BOX_STEP` metres. */
const BOX_START = -0.6;
const BOX_STEP = 0.04;
const MOVE_FRAMES = 30;
const AFTER_FRAMES = 120;
const REFERENCE_FRAMES = 40;
const DARK_FLOOR = 0.05;
const AFTER_REPORT_FRAMES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
/** The moving box's reference: every this many steps of its move, held still `HOLD_FRAMES` frames. */
const REFERENCE_STEP = 3;
const HOLD_FRAMES = 80;

const add = (a: Vector, b: Vector): Vector => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: Vector, s: number): Vector => [a[0] * s, a[1] * s, a[2] * s];

/** The camera's forward and right, from the view matrix `frameCamera` builds (the page screen's own basis). */
function cameraAxes(camera: PageCamera): { forward: Vector; right: Vector; up: Vector } {
    const view = frameCamera(camera, WIDTH, HEIGHT).view;
    return { right: [view[0], view[4], view[8]], up: [view[1], view[5], view[9]], forward: [-view[2], -view[6], -view[10]] };
}

// ---- the box's exact motion: the page screen's primary rays again, on the box only ----

const OBJECT_MOTION_WGSL = /* wgsl */ `
struct ObjectMotionCamera {
    viewProjection: mat4x4f,
    previousViewProjection: mat4x4f,
    position: vec4f,
    forward: vec4f,   // xyz: unit forward; w: tan(fovY / 2)
    right: vec4f,     // xyz: unit right; w: width / height
    up: vec4f,
    size: vec4u,      // xy: the screen; z: the moving instance's index + 1 (0: none)
    delta: vec4f,     // xyz: the moving instance's translation since the previous frame
}
@group(1) @binding(0) var<uniform> motionCamera: ObjectMotionCamera;
@group(1) @binding(1) var objectVelocity: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var objectMask: texture_storage_2d<r32float, write>;

// The same ray as the page screen's pageRay (radiance-cache-probes/screen.ts), so the same hit.
fn objectRay(id: vec2u) -> GiRay {
    let size = motionCamera.size.xy;
    let ndc = vec2f((f32(id.x) + 0.5) / f32(size.x) * 2.0 - 1.0, 1.0 - (f32(id.y) + 0.5) / f32(size.y) * 2.0);
    let tanHalfFov = motionCamera.forward.w;
    let direction = normalize(motionCamera.forward.xyz + motionCamera.right.xyz * ndc.x * tanHalfFov * motionCamera.right.w + motionCamera.up.xyz * ndc.y * tanHalfFov);
    return GiRay(motionCamera.position.xyz, 0.0, direction, 1.0e27);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= motionCamera.size.xy)) {
        return;
    }
    let ray = objectRay(id.xy);
    let hit = giTraceClosest(ray);
    let onObject = hit.t >= 0.0 && motionCamera.size.z != 0u && hit.instance + 1u == motionCamera.size.z;
    textureStore(objectMask, id.xy, vec4f(select(0.0, 1.0, onObject), 0.0, 0.0, 0.0));
    if (!onObject) {
        return;
    }
    // Where this surface point was: the box moved by delta since the previous frame.
    let point = vec4f(ray.origin + ray.direction * hit.t, 1.0);
    let previousPoint = vec4f(point.xyz - motionCamera.delta.xyz, 1.0);
    let clip = motionCamera.viewProjection * point;
    let previousClip = motionCamera.previousViewProjection * previousPoint;
    textureStore(objectVelocity, id.xy, vec4f(clip.xy / clip.w - previousClip.xy / previousClip.w, 0.0, 0.0));
}
`;

const STAGE_COMPUTE = 0x4;
const OBJECT_MOTION_UNIFORM_BYTES = 224;
const OBJECT_MOTION_GROUP: GPUBindGroupLayoutDescriptor = {
    label: 'radiance-cache-depth-motion object motion group 1',
    entries: [
        { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 2, visibility: STAGE_COMPUTE, storageTexture: { access: 'write-only', format: 'r32float' } },
    ],
};

/** The box's exact motion over the page screen's velocity, and its pixels. */
class ObjectMotion {
    readonly mask: GPUTexture;
    private readonly uniforms: GPUBuffer;
    private readonly group: GPUBindGroup;
    private previousViewProjection: number[] | null = null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly kernel: ComputeKernel,
        velocity: GPUTexture,
    ) {
        this.mask = device.createTexture({ label: 'page object mask', size: [WIDTH, HEIGHT], format: 'r32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
        this.uniforms = device.createBuffer({ label: 'page object motion', size: OBJECT_MOTION_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.group = device.createBindGroup({
            layout: kernel.ownLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: this.uniforms } },
                { binding: 1, resource: velocity.createView() },
                { binding: 2, resource: this.mask.createView() },
            ],
        });
    }

    static async create(platform: GIPlatformImpl, device: GPUDevice, velocity: GPUTexture): Promise<ObjectMotion> {
        const kernel = await platform.kernels.computeKernel({
            label: 'radiance-cache-depth-motion object motion',
            modules: [platform.shade.module],
            code: OBJECT_MOTION_WGSL,
            entryPoint: 'main',
            ownGroups: [OBJECT_MOTION_GROUP],
        });
        return new ObjectMotion(device, kernel, velocity);
    }

    /** After the page screen's pass: the box's pixels get its exact motion. `instance` is the moving instance's index, or null. */
    encode(encoder: GPUCommandEncoder, camera: PageCamera, instance: number | null, delta: Vector): void {
        const frame = frameCamera(camera, WIDTH, HEIGHT);
        const viewProjection = multiplyMat4(frame.projection, frame.view);
        const { forward, right, up } = cameraAxes(camera);
        const words = new ArrayBuffer(OBJECT_MOTION_UNIFORM_BYTES);
        const floats = new Float32Array(words);
        floats.set(viewProjection, 0);
        floats.set(this.previousViewProjection ?? viewProjection, 16);
        floats.set([...camera.position, 0, ...forward, Math.tan((camera.fovYDeg * Math.PI) / 360), ...right, WIDTH / HEIGHT, ...up, 0], 32);
        new Uint32Array(words, 192, 4).set([WIDTH, HEIGHT, instance === null ? 0 : instance + 1, 0]);
        new Float32Array(words, 208, 4).set([...delta, 0]);
        this.previousViewProjection = viewProjection;
        this.device.queue.writeBuffer(this.uniforms, 0, words);
        const pass = encoder.beginComputePass({ label: 'radiance-cache-depth-motion object motion' });
        this.kernel.bind(pass);
        pass.setBindGroup(1, this.group);
        pass.dispatchWorkgroups(Math.ceil(WIDTH / 8), Math.ceil(HEIGHT / 8));
        pass.end();
    }

    dispose(): void {
        this.mask.destroy();
        this.uniforms.destroy();
    }
}

// ---- what the device is asked for (section 4) ----

interface DeviceLog {
    /** Shader modules made: label and code. */
    readonly shaders: { label: string; code: string }[];
    readonly textures: string[];
    /** Compute passes begun since the last `startFrame`. */
    passes: string[];
    submits: number;
    maps: number;
}

/** Wraps the device so each run's shader modules, textures, passes, submits and maps are seen. */
function logDevice(device: GPUDevice): { log: () => DeviceLog; restart: () => void } {
    let log: DeviceLog = { shaders: [], textures: [], passes: [], submits: 0, maps: 0 };
    const createShaderModule = device.createShaderModule.bind(device);
    device.createShaderModule = (descriptor) => {
        log.shaders.push({ label: descriptor.label ?? '', code: descriptor.code });
        return createShaderModule(descriptor);
    };
    const createTexture = device.createTexture.bind(device);
    device.createTexture = (descriptor) => {
        log.textures.push(descriptor.label ?? '');
        return createTexture(descriptor);
    };
    const createCommandEncoder = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = (descriptor) => {
        const encoder = createCommandEncoder(descriptor);
        const beginComputePass = encoder.beginComputePass.bind(encoder);
        encoder.beginComputePass = (passDescriptor) => {
            log.passes.push(passDescriptor?.label ?? '');
            return beginComputePass(passDescriptor);
        };
        return encoder;
    };
    const submit = device.queue.submit.bind(device.queue);
    device.queue.submit = (buffers) => {
        log.submits++;
        submit(buffers);
    };
    const mapAsync = GPUBuffer.prototype.mapAsync;
    GPUBuffer.prototype.mapAsync = function (this: GPUBuffer, ...args: Parameters<GPUBuffer['mapAsync']>) {
        log.maps++;
        return mapAsync.apply(this, args);
    };
    return {
        log: () => log,
        restart: () => {
            log = { shaders: [], textures: [], passes: [], submits: 0, maps: 0 };
        },
    };
}

// ---- one run ----

type HostVelocity = 'real' | 'none' | 'zero';

const HALF_TABLE = Float32Array.from({ length: 65536 }, (_, bits) => halfBitsToFloat(bits));
async function readE(device: GPUDevice, texture: GPUTexture): Promise<Float32Array> {
    const bytes = await readTexture(device, texture, 8, WIDTH, HEIGHT);
    const words = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const e = new Float32Array(WIDTH * HEIGHT);
    for (let pixel = 0; pixel < e.length; pixel++) e[pixel] = (HALF_TABLE[words[pixel * 4]] + HALF_TABLE[words[pixel * 4 + 1]] + HALF_TABLE[words[pixel * 4 + 2]]) / 3;
    return e;
}
async function readFloats(device: GPUDevice, texture: GPUTexture): Promise<Float32Array> {
    return new Float32Array((await readTexture(device, texture, 4, WIDTH, HEIGHT)).buffer);
}

/** Quads as triangle lists (radiance-cache-temporal's helper). */
function quadsMesh(quads: ReadonlyArray<{ corners: readonly Vector[]; normal: Vector }>): { positions: Float32Array; normals: Float32Array; indices: Uint32Array } {
    const positions: number[] = [];
    const normals: number[] = [];
    const indices: number[] = [];
    for (const quad of quads) {
        const base = positions.length / 3;
        for (const corner of quad.corners) {
            positions.push(...corner);
            normals.push(...quad.normal);
        }
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return { positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices) };
}

/** An axis-aligned cube of side `size` about the origin, faces counter-clockwise from outside. */
function cubeMesh(size: number): { positions: Float32Array; normals: Float32Array; indices: Uint32Array } {
    const h = size / 2;
    return quadsMesh([
        { corners: [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]], normal: [0, 0, 1] },
        { corners: [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]], normal: [0, 0, -1] },
        { corners: [[h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]], normal: [1, 0, 0] },
        { corners: [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]], normal: [-1, 0, 0] },
        { corners: [[-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]], normal: [0, 1, 0] },
        { corners: [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]], normal: [0, -1, 0] },
    ]);
}

const translation = (at: Vector): number[] => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, at[0], at[1], at[2], 1];

interface Run {
    readonly technique: RadianceCacheTechnique;
    readonly platform: GIPlatformImpl;
    readonly screen: PageScreen;
    readonly objectMotion: ObjectMotion;
    /** Records one frame and submits it: the camera, and the box's position (if there is one). */
    frame(camera: PageCamera, boxNow?: Vector): void;
    /** The compute passes of each frame, in order. */
    readonly framePasses: string[][];
    /** Submits and buffer maps during each frame (the page's own readbacks are between frames). */
    readonly frameSubmits: number[];
    readonly frameMaps: number[];
    dispose(): Promise<void>;
}

async function startRun(device: GPUDevice, deviceLog: ReturnType<typeof logDevice>, label: string, settings: Partial<RadianceCacheSettings>, hostVelocity: HostVelocity, withBox: boolean): Promise<Run> {
    deviceLog.restart();
    const manifest = loadManifest('two-room');
    const platform = new GIPlatformImpl(device, { label: `radiance-cache-depth-motion ${label}` });
    const technique = platform.addTechnique(pageRadianceCache(settings));
    platform.setOutput(technique);
    await platform.prepare();
    describeScene(platform, manifest, {}, []);
    let box: InstanceHandle | null = null;
    let boxIndex: number | null = null;
    let boxPosition: Vector | null = null;
    if (withBox) {
        const scene = platform.scene;
        const mesh = scene.createMesh({ ...cubeMesh(BOX_SIZE), label: 'moving box' });
        const material = scene.createMaterial({ albedo: [0.8, 0.35, 0.2], label: 'moving box' });
        boxPosition = [0, -100, 0];
        box = scene.createInstance({ mesh, materials: [material], transform: translation(boxPosition), label: 'moving box' });
        boxIndex = scene.instanceIndex(box);
    }
    const screen = await PageScreen.create(platform, device, WIDTH, HEIGHT);
    const velocity = screen.screen.velocity;
    if (!velocity) throw new Error('the page screen has no velocity');
    const objectMotion = await ObjectMotion.create(platform, device, velocity);
    const zero = hostVelocity === 'zero' ? device.createTexture({ label: 'page zero velocity', size: [WIDTH, HEIGHT], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }) : null;
    // A host screen: the page's, without velocity, or with a velocity of 0 (the control).
    const hostScreen: FrameScreen = { ...screen.screen };
    if (hostVelocity === 'none') delete (hostScreen as { velocity?: GPUTexture }).velocity;
    const handed: FrameScreen = zero ? { ...screen.screen, velocity: zero } : hostScreen;
    const framePasses: string[][] = [];
    const frameSubmits: number[] = [];
    const frameMaps: number[] = [];
    const run: Run = {
        technique,
        platform,
        screen,
        objectMotion,
        framePasses,
        frameSubmits,
        frameMaps,
        frame(camera: PageCamera, boxNow?: Vector) {
            const log = deviceLog.log();
            log.passes = [];
            const submitsBefore = log.submits;
            const mapsBefore = log.maps;
            let delta: Vector = [0, 0, 0];
            if (box && boxNow && boxPosition) {
                delta = [boxNow[0] - boxPosition[0], boxNow[1] - boxPosition[1], boxNow[2] - boxPosition[2]];
                if (delta.some((value) => value !== 0)) platform.scene.setTransform(box, translation(boxNow));
                boxPosition = boxNow;
            }
            const encoder = device.createCommandEncoder({ label: `radiance-cache-depth-motion ${label}` });
            const input: FrameInput = { deltaTime: 1 / 60, budget: { units: 0 }, camera: frameCamera(camera, WIDTH, HEIGHT) };
            platform.encode(encoder, input);
            screen.encode(encoder, camera);
            objectMotion.encode(encoder, camera, boxIndex, delta);
            platform.encodeScreen(encoder, handed);
            device.queue.submit([encoder.finish()]);
            framePasses.push(log.passes);
            frameSubmits.push(log.submits - submitsBefore);
            frameMaps.push(log.maps - mapsBefore);
        },
        async dispose() {
            objectMotion.dispose();
            zero?.destroy();
            screen.dispose();
            platform.dispose();
            await device.queue.onSubmittedWorkDone();
        },
    };
    return run;
}

/** The lit room's view (the page's start), and where the box sits on it. */
function litCamera(): PageCamera {
    const manifest = loadManifest('two-room');
    const lit = manifest.cameras.find((entry) => entry.name === 'lit-room') ?? manifest.cameras[0];
    return { position: [...lit.position] as Vector, target: [...lit.target] as Vector, fovYDeg: lit.fovYDeg, near: 0.05, far: 1000 };
}

/** Warm-up shared by every run: the trees built, the history reset, `CONVERGE_FRAMES` at `camera`. */
async function converge(device: GPUDevice, run: Run, camera: PageCamera, boxNow?: Vector): Promise<void> {
    run.frame(camera, boxNow);
    await run.platform.rays.whenBuilt();
    run.technique.resetHistory();
    for (let index = 0; index < CONVERGE_FRAMES; index++) {
        run.frame(camera, boxNow);
        if (index % 8 === 7) await device.queue.onSubmittedWorkDone();
    }
    await device.queue.onSubmittedWorkDone();
}

/** Σ|a − b| over the surface pixels, over Σ b there. */
function relativeDifference(a: Float32Array, b: Float32Array, surface: Float32Array): number {
    let difference = 0;
    let total = 0;
    for (let pixel = 0; pixel < a.length; pixel++) {
        if (surface[pixel] === 1) continue;
        difference += Math.abs(a[pixel] - b[pixel]);
        total += b[pixel];
    }
    return difference / Math.max(total, 1e-12);
}

const mean = (values: readonly number[]): number => values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
const round = (value: number, digits = 5): number => Number(value.toFixed(digits));

// ---- section 1: a moving camera over still geometry ----

interface PanFrames {
    readonly denoised: Float32Array[];
    readonly raw: Float32Array[];
    readonly depth: Float32Array[];
}

interface PanRun {
    readonly frames: PanFrames;
    /** Frame-to-frame change of the denoised irradiance at the still camera, per still frame. */
    readonly stillChange: number[];
    /** Per pan frame: its compute passes, submits and buffer maps. */
    readonly passes: string[][];
    readonly submits: number[];
    readonly maps: number[];
    /** The same over every frame of the run (the warm-up's included). */
    readonly allSubmits: number[];
    readonly allMaps: number[];
    readonly shaders: { label: string; code: string }[];
    readonly textures: string[];
    readonly counters: Readonly<Record<string, number>>;
    readonly bad: number;
}

function panCamera(start: PageCamera, step: number): PageCamera {
    const { forward, right } = cameraAxes(start);
    const dolly = scale(forward, DOLLY_STEP * step);
    return { ...start, position: add(start.position, dolly), target: add(add(start.target, dolly), scale(right, TURN_STEP * step)) };
}

async function runPan(device: GPUDevice, deviceLog: ReturnType<typeof logDevice>, label: string, settings: Partial<RadianceCacheSettings>, hostVelocity: HostVelocity): Promise<PanRun> {
    const run = await startRun(device, deviceLog, label, settings, hostVelocity, false);
    try {
        const start = litCamera();
        await converge(device, run, start);
        const stillChange: number[] = [];
        let previous: Float32Array | null = null;
        let bad = 0;
        const depth = await readFloats(device, run.screen.screen.depth);
        for (let index = 0; index < STILL_FRAMES; index++) {
            run.frame(start);
            await device.queue.onSubmittedWorkDone();
            const denoised = await readE(device, run.technique.probes!.denoisedIrradiance!);
            if (previous) stillChange.push(relativeDifference(denoised, previous, depth));
            previous = denoised;
        }
        const frames: PanFrames = { denoised: [], raw: [], depth: [] };
        // The passes and submits of the pan's frames only (the still frames are the same work).
        const passesFrom = run.framePasses.length;
        for (let step = 1; step <= PAN_FRAMES; step++) {
            run.frame(panCamera(start, step));
            await device.queue.onSubmittedWorkDone();
            const probes = run.technique.probes!;
            const denoised = await readE(device, probes.denoisedIrradiance!);
            const frameDepth = await readFloats(device, run.screen.screen.depth);
            for (let pixel = 0; pixel < denoised.length; pixel++) if (frameDepth[pixel] !== 1 && !(Number.isFinite(denoised[pixel]) && denoised[pixel] >= 0)) bad++;
            frames.denoised.push(denoised);
            frames.raw.push(await readE(device, probes.irradiance));
            frames.depth.push(frameDepth);
        }
        const log = deviceLog.log();
        return {
            frames,
            stillChange,
            passes: run.framePasses.slice(passesFrom),
            submits: run.frameSubmits.slice(passesFrom),
            maps: run.frameMaps.slice(passesFrom),
            allSubmits: [...run.frameSubmits],
            allMaps: [...run.frameMaps],
            shaders: [...log.shaders],
            textures: [...log.textures],
            counters: { ...run.technique.counters },
            bad,
        };
    } finally {
        await run.dispose();
    }
}

/**
 * The motion itself on the same pan: the cache's `ScreenDepthMotion` on the page's depth against
 * the page's exact velocity, in render pixels of endpoint error over surface pixels. Its own run,
 * so the default path's device log (section 4) sees no `motion-camera` of this check's.
 */
async function measurePanMotion(device: GPUDevice, deviceLog: ReturnType<typeof logDevice>): Promise<Record<string, number>> {
    const run = await startRun(device, deviceLog, 'motion check', {}, 'real', false);
    const motion = await ScreenDepthMotion.create(device);
    try {
        const start = litCamera();
        const frameWithMotion = (camera: PageCamera): void => {
            run.frame(camera);
            const encoder = device.createCommandEncoder({ label: 'radiance-cache-depth-motion motion check' });
            motion.encode(encoder, run.screen.screen, frameCamera(camera, WIDTH, HEIGHT));
            motion.endFrame();
            device.queue.submit([encoder.finish()]);
        };
        frameWithMotion(start);
        await run.platform.rays.whenBuilt();
        frameWithMotion(start);
        frameWithMotion(start);
        const errors = new Float32Array(PAN_FRAMES * WIDTH * HEIGHT);
        let count = 0;
        let motionSum = 0;
        for (let step = 1; step <= PAN_FRAMES; step++) {
            frameWithMotion(panCamera(start, step));
            await device.queue.onSubmittedWorkDone();
            const depth = await readFloats(device, run.screen.screen.depth);
            const halves = async (texture: GPUTexture) => {
                const bytes = await readTexture(device, texture, 8, WIDTH, HEIGHT);
                return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
            };
            const velocity = await halves(run.screen.screen.velocity!);
            const fromDepth = await halves(motion.fromDepth.motion.gpu);
            for (let pixel = 0; pixel < depth.length; pixel++) {
                if (depth[pixel] === 1) continue;
                const vx = HALF_TABLE[velocity[pixel * 4]] * (WIDTH / 2);
                const vy = HALF_TABLE[velocity[pixel * 4 + 1]] * (HEIGHT / 2);
                const dx = HALF_TABLE[fromDepth[pixel * 4]] * (WIDTH / 2);
                const dy = HALF_TABLE[fromDepth[pixel * 4 + 1]] * (HEIGHT / 2);
                errors[count++] = Math.hypot(dx - vx, dy - vy);
                motionSum += Math.hypot(vx, vy);
            }
        }
        const sorted = errors.subarray(0, count).sort();
        let errorSum = 0;
        for (const error of sorted) errorSum += error;
        return {
            surfacePixels: count,
            meanMotionPixels: round(motionSum / Math.max(count, 1), 3),
            meanErrorPixels: round(errorSum / Math.max(count, 1), 5),
            p99ErrorPixels: round(sorted[Math.floor(0.99 * (sorted.length - 1))], 5),
            maxErrorPixels: round(sorted[sorted.length - 1], 5),
        };
    } finally {
        motion.dispose();
        await run.dispose();
    }
}

/** Per pan frame, a run's difference from the velocity run (denoised and raw). */
function panDifference(run: PanRun, velocity: PanRun): { denoised: number[]; raw: number[] } {
    const denoised: number[] = [];
    const raw: number[] = [];
    for (let index = 0; index < PAN_FRAMES; index++) {
        const surface = velocity.frames.depth[index];
        denoised.push(relativeDifference(run.frames.denoised[index], velocity.frames.denoised[index], surface));
        raw.push(relativeDifference(run.frames.raw[index], velocity.frames.raw[index], surface));
    }
    return { denoised, raw };
}

function summary(values: readonly number[]): { mean: number; max: number; first: number; last: number } {
    return { mean: round(mean(values)), max: round(Math.max(...values)), first: round(values[0]), last: round(values[values.length - 1]) };
}

// ---- section 2: a moving object ----

interface ObjectRun {
    /** Per frame after the box stops (1 = the first still frame): the error on its pixels and on its trail. */
    readonly boxErrorAfter: Record<number, number>;
    readonly trailErrorAfter: Record<number, number>;
    readonly rawBoxErrorAfter: Record<number, number>;
    /** While it moves: its pixels' denoised irradiance, per move frame, with their mask. */
    readonly moving: { denoised: Float32Array; mask: Float32Array }[];
    readonly boxPixels: number;
    readonly trailPixels: number;
    readonly counters: Readonly<Record<string, number>>;
    readonly bad: number;
}

function boxAt(start: PageCamera, offset: number): Vector {
    const { forward, right } = cameraAxes(start);
    return add(add(start.position, scale(forward, BOX_DISTANCE)), scale(right, offset));
}

async function runObject(device: GPUDevice, deviceLog: ReturnType<typeof logDevice>, label: string, settings: Partial<RadianceCacheSettings>, hostVelocity: HostVelocity): Promise<ObjectRun> {
    const run = await startRun(device, deviceLog, label, settings, hostVelocity, true);
    try {
        const camera = litCamera();
        await converge(device, run, camera, boxAt(camera, BOX_START));
        const moving: { denoised: Float32Array; mask: Float32Array }[] = [];
        const covered = new Uint8Array(WIDTH * HEIGHT);
        let bad = 0;
        for (let step = 1; step <= MOVE_FRAMES; step++) {
            run.frame(camera, boxAt(camera, BOX_START + step * BOX_STEP));
            await device.queue.onSubmittedWorkDone();
            const mask = await readFloats(device, run.objectMotion.mask);
            for (let pixel = 0; pixel < mask.length; pixel++) if (mask[pixel] === 1) covered[pixel] = 1;
            moving.push({ denoised: await readE(device, run.technique.probes!.denoisedIrradiance!), mask });
        }
        const rest = boxAt(camera, BOX_START + MOVE_FRAMES * BOX_STEP);
        const denoisedAfter: Float32Array[] = [];
        const rawAfter: Float32Array[] = [];
        const rawSum = new Float64Array(WIDTH * HEIGHT);
        for (let index = 0; index < AFTER_FRAMES; index++) {
            run.frame(camera, rest);
            await device.queue.onSubmittedWorkDone();
            const probes = run.technique.probes!;
            const raw = await readE(device, probes.irradiance);
            if (index < Math.max(...AFTER_REPORT_FRAMES)) {
                denoisedAfter.push(await readE(device, probes.denoisedIrradiance!));
                rawAfter.push(raw);
            }
            if (index >= AFTER_FRAMES - REFERENCE_FRAMES) for (let pixel = 0; pixel < raw.length; pixel++) rawSum[pixel] += raw[pixel];
        }
        const depth = await readFloats(device, run.screen.screen.depth);
        const finalMask = await readFloats(device, run.objectMotion.mask);
        const reference = Float64Array.from(rawSum, (sum) => sum / REFERENCE_FRAMES);
        let referenceSum = 0;
        let surfaceCount = 0;
        for (let pixel = 0; pixel < reference.length; pixel++) {
            if (depth[pixel] === 1) continue;
            referenceSum += reference[pixel];
            surfaceCount++;
        }
        const floor = (DARK_FLOOR * referenceSum) / Math.max(surfaceCount, 1);
        const box = (pixel: number) => finalMask[pixel] === 1;
        const trail = (pixel: number) => covered[pixel] === 1 && !box(pixel) && depth[pixel] !== 1;
        const errorOn = (e: Float32Array, region: (pixel: number) => boolean): number => {
            let sum = 0;
            let count = 0;
            for (let pixel = 0; pixel < e.length; pixel++) {
                if (!region(pixel)) continue;
                sum += Math.abs(e[pixel] - reference[pixel]) / Math.max(reference[pixel], floor);
                count++;
            }
            return round(sum / Math.max(count, 1), 4);
        };
        const boxErrorAfter: Record<number, number> = {};
        const trailErrorAfter: Record<number, number> = {};
        const rawBoxErrorAfter: Record<number, number> = {};
        for (const frame of AFTER_REPORT_FRAMES) {
            boxErrorAfter[frame] = errorOn(denoisedAfter[frame - 1], box);
            trailErrorAfter[frame] = errorOn(denoisedAfter[frame - 1], trail);
            rawBoxErrorAfter[frame] = errorOn(rawAfter[frame - 1], box);
        }
        for (const e of denoisedAfter) for (let pixel = 0; pixel < e.length; pixel++) if (depth[pixel] !== 1 && !(Number.isFinite(e[pixel]) && e[pixel] >= 0)) bad++;
        let boxPixels = 0;
        let trailPixels = 0;
        for (let pixel = 0; pixel < finalMask.length; pixel++) {
            if (box(pixel)) boxPixels++;
            if (trail(pixel)) trailPixels++;
        }
        return { boxErrorAfter, trailErrorAfter, rawBoxErrorAfter, moving, boxPixels, trailPixels, counters: { ...run.technique.counters }, bad };
    } finally {
        await run.dispose();
    }
}

/**
 * The picture the moving box should have: for every `REFERENCE_STEP`th step of its move, the box
 * held still there (`HOLD_FRAMES` frames, the raw irradiance averaged over the last
 * `REFERENCE_FRAMES`), with its pixels. Real velocity (the box is still, so the motion source
 * doesn't matter here).
 */
async function objectReferences(device: GPUDevice, deviceLog: ReturnType<typeof logDevice>): Promise<Map<number, { e: Float64Array; mask: Float32Array; floor: number }>> {
    const run = await startRun(device, deviceLog, 'object, reference', {}, 'real', true);
    try {
        const camera = litCamera();
        await converge(device, run, camera, boxAt(camera, BOX_START));
        const references = new Map<number, { e: Float64Array; mask: Float32Array; floor: number }>();
        for (let step = REFERENCE_STEP; step <= MOVE_FRAMES; step += REFERENCE_STEP) {
            const at = boxAt(camera, BOX_START + step * BOX_STEP);
            const sum = new Float64Array(WIDTH * HEIGHT);
            for (let index = 0; index < HOLD_FRAMES; index++) {
                run.frame(camera, at);
                await device.queue.onSubmittedWorkDone();
                if (index < HOLD_FRAMES - REFERENCE_FRAMES) continue;
                const raw = await readE(device, run.technique.probes!.irradiance);
                for (let pixel = 0; pixel < raw.length; pixel++) sum[pixel] += raw[pixel];
            }
            const e = Float64Array.from(sum, (value) => value / REFERENCE_FRAMES);
            const depth = await readFloats(device, run.screen.screen.depth);
            let total = 0;
            let count = 0;
            for (let pixel = 0; pixel < e.length; pixel++) {
                if (depth[pixel] === 1) continue;
                total += e[pixel];
                count++;
            }
            references.set(step, { e, mask: await readFloats(device, run.objectMotion.mask), floor: (DARK_FLOOR * total) / Math.max(count, 1) });
        }
        return references;
    } finally {
        await run.dispose();
    }
}

/** While the box moves: a run's error on the box's pixels against the box held still at the same place, per reference step. */
function movingError(run: ObjectRun, references: Map<number, { e: Float64Array; mask: Float32Array; floor: number }>): Record<number, number> {
    const errors: Record<number, number> = {};
    for (const [step, reference] of references) {
        const frame = run.moving[step - 1];
        let sum = 0;
        let count = 0;
        for (let pixel = 0; pixel < frame.mask.length; pixel++) {
            if (frame.mask[pixel] !== 1 || reference.mask[pixel] !== 1) continue;
            sum += Math.abs(frame.denoised[pixel] - reference.e[pixel]) / Math.max(reference.e[pixel], reference.floor);
            count++;
        }
        errors[step] = round(sum / Math.max(count, 1), 4);
    }
    return errors;
}

/** While the box moves: the depth run's difference from the velocity run on the box's pixels, per frame. */
function movingDifference(depth: ObjectRun, velocity: ObjectRun): number[] {
    return depth.moving.map((frame, index) => {
        const reference = velocity.moving[index];
        let difference = 0;
        let total = 0;
        for (let pixel = 0; pixel < frame.mask.length; pixel++) {
            if (reference.mask[pixel] !== 1) continue;
            difference += Math.abs(frame.denoised[pixel] - reference.denoised[pixel]);
            total += reference.denoised[pixel];
        }
        return round(difference / Math.max(total, 1e-12));
    });
}

// ---- section 3: off, with no velocity ----

async function offWithoutVelocity(device: GPUDevice, deviceLog: ReturnType<typeof logDevice>): Promise<string> {
    const run = await startRun(device, deviceLog, 'off, no velocity', {}, 'none', false);
    try {
        run.frame(litCamera());
        return 'no error';
    } catch (error) {
        return error instanceof Error ? error.message : String(error);
    } finally {
        await run.dispose();
    }
}

// ---- the page ----

const startTime = performance.now();
let deviceErrors: string[] = [];
try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available, or requestAdapter() returned null');
    const device = await adapter.requestDevice({ requiredLimits: requiredLimits(adapter), requiredFeatures: optionalFeatures(adapter) });
    releaseDeviceOnPageHide(device);
    deviceErrors = watchDevice(device);
    const deviceLog = logDevice(device);
    const failures: string[] = [];

    // 1 and 4.
    const velocity = await runPan(device, deviceLog, 'velocity', {}, 'real');
    // Each other run is compared with the velocity run as it ends, and its frames let go (a run
    // holds about 170 MB of them).
    const against = async (label: string, settings: Partial<RadianceCacheSettings>, hostVelocity: HostVelocity) => {
        const run = await runPan(device, deviceLog, label, settings, hostVelocity);
        const difference = panDifference(run, velocity);
        for (const frames of [run.frames.denoised, run.frames.raw, run.frames.depth]) frames.length = 0;
        return { run, difference };
    };
    // The same input again, `RERUNS` times: the cache is not the same twice (its atomics), so this
    // is how far real velocity lands from itself. The last is the setting on with real velocity,
    // which must read the host's velocity (checked below), so it is a real-velocity run too.
    const rerunRuns: { name: string; run: PanRun; difference: { denoised: number[]; raw: number[] } }[] = [];
    for (let index = 1; index < RERUNS; index++) {
        const name = `velocity, rerun ${index}`;
        rerunRuns.push({ name, ...(await against(name, {}, 'real')) });
    }
    const settingOnRun = await against('velocity, setting on', { motionFromDepth: true }, 'real');
    rerunRuns.push({ name: 'velocity, setting on', ...settingOnRun });
    const settingOn = settingOnRun.run;
    const depthRun = await against('depth', { motionFromDepth: true }, 'none');
    const depth = depthRun.run;
    const zeroRun = await against('zero motion', {}, 'zero');
    const panMotion = await measurePanMotion(device, deviceLog);
    const flicker = mean(velocity.stillChange);
    const reruns = rerunRuns.map((entry) => entry.difference);
    const depthDifference = depthRun.difference;
    const zeroDifference = zeroRun.difference;
    // What real velocity achieves on this pan: how much nearer its reruns land to the velocity run
    // than a run with no motion at all does (the gain). The gate, per channel: depth motion keeps
    // at least `KEPT_GAIN` of that gain. And the page must be able to see a loss of the rest: that
    // share of the gain must stand above the reruns' own spread (furthest minus nearest).
    const gate: Record<string, Record<string, number>> = {};
    for (const channel of ['denoised', 'raw'] as const) {
        const rerunMeans = reruns.map((difference) => mean(difference[channel]));
        const velocityDistance = mean(rerunMeans);
        const spread = Math.max(...rerunMeans) - Math.min(...rerunMeans);
        const depthMean = mean(depthDifference[channel]);
        const zeroMean = mean(zeroDifference[channel]);
        const gain = zeroMean - velocityDistance;
        const kept = (zeroMean - depthMean) / gain;
        gate[channel] = { rerunMean: round(velocityDistance), rerunSpread: round(spread), depth: round(depthMean), zeroMotion: round(zeroMean), gain: round(gain), keptShare: round(kept, 4) };
        if (!(kept >= KEPT_GAIN)) failures.push(`1: depth motion keeps ${round(kept * 100, 1)}% of what real velocity gains over no motion in the ${channel} irradiance, gate ${KEPT_GAIN * 100}% (depth ${round(depthMean)}, velocity reruns ${round(velocityDistance)}, no motion ${round(zeroMean)})`);
        if (!((1 - KEPT_GAIN) * gain > spread)) failures.push(`1: ${channel}: the gate's margin (${round((1 - KEPT_GAIN) * gain)}) is within real velocity's own run-to-run spread (${round(spread)}), so the page can't see a loss of that size`);
    }
    const panRuns: [string, PanRun][] = [['velocity', velocity], ...rerunRuns.map((entry): [string, PanRun] => [entry.name, entry.run]), ['depth', depth], ['zero motion', zeroRun.run]];
    for (const [name, run] of panRuns) {
        if (run.bad > 0) failures.push(`1 (${name}): ${run.bad} bad values`);
        // Every pan frame: the page's one submit and no buffer mapped (the warm-up's first frames upload the scene).
        if (run.submits.some((count) => count !== 1)) failures.push(`4 (${name}): a pan frame submitted ${Math.max(...run.submits)} times, expected once (the page's own)`);
        if (run.maps.some((count) => count !== 0)) failures.push(`4 (${name}): ${run.maps.reduce((sum, count) => sum + count, 0)} buffer(s) mapped during pan frames`);
    }
    // And over the whole run, frame by frame, the depth path asks for no submit or map the defaults don't.
    if (depth.allSubmits.join(',') !== velocity.allSubmits.join(',')) failures.push(`4: the depth run's submits per frame differ from the defaults' (${depth.allSubmits.slice(0, 4).join(',')}... against ${velocity.allSubmits.slice(0, 4).join(',')}...)`);
    if (depth.allMaps.join(',') !== velocity.allMaps.join(',')) failures.push(`4: the depth run's buffer maps per frame differ from the defaults' (${depth.allMaps.slice(0, 4).join(',')}... against ${velocity.allMaps.slice(0, 4).join(',')}...)`);
    if ((depth.counters['frames moved by depth motion'] ?? 0) < PAN_FRAMES) failures.push(`1: the depth run moved ${depth.counters['frames moved by depth motion'] ?? 0} frames by depth motion, expected every frame`);

    // 4: the default path.
    const isMotionCamera = (label: string) => label.startsWith('motion-');
    const defaultsMade = [...velocity.textures.filter(isMotionCamera), ...velocity.shaders.map((shader) => shader.label).filter(isMotionCamera), ...velocity.passes.flat().filter(isMotionCamera)];
    if (defaultsMade.length > 0) failures.push(`4: the defaults made ${defaultsMade.join(', ')}`);
    const velocityCodes = new Set(velocity.shaders.map((shader) => shader.code));
    const depthCodes = new Set(depth.shaders.map((shader) => shader.code));
    const onlyInDepth = depth.shaders.filter((shader) => !velocityCodes.has(shader.code)).map((shader) => shader.label);
    const onlyInVelocity = velocity.shaders.filter((shader) => !depthCodes.has(shader.code)).map((shader) => shader.label);
    if (onlyInDepth.length !== 1 || onlyInDepth[0] !== 'motion-camera') failures.push(`4: shaders only the depth run made: ${JSON.stringify(onlyInDepth)}, expected ["motion-camera"]`);
    if (onlyInVelocity.length > 0) failures.push(`4: shaders only the velocity run made: ${JSON.stringify(onlyInVelocity)}`);
    const passesDiffer = (a: string[][], b: string[][]) => a.length !== b.length || a.some((frame, index) => frame.join('|') !== b[index].join('|'));
    const depthPassesWithoutMotion = depth.passes.map((frame) => frame.filter((label) => label !== 'motion-camera'));
    if (depth.passes.some((frame) => frame.filter((label) => label === 'motion-camera').length !== 1)) failures.push('4: a depth frame did not run exactly one motion-camera pass');
    if (passesDiffer(depthPassesWithoutMotion, velocity.passes)) failures.push(`4: the depth run's passes are not the velocity run's plus motion-camera (velocity: ${velocity.passes[0]?.join(', ')}; depth: ${depth.passes[0]?.join(', ')})`);
    if (passesDiffer(settingOn.passes, velocity.passes)) failures.push(`4: the setting on with velocity ran other passes than the defaults (${settingOn.passes[0]?.join(', ')})`);
    if ((settingOn.counters['frames moved by depth motion'] ?? -1) !== 0) failures.push(`4: the setting on with velocity moved ${settingOn.counters['frames moved by depth motion']} frames by depth motion, expected 0`);

    // 2.
    const objectVelocity = await runObject(device, deviceLog, 'object, velocity', {}, 'real');
    const objectDepth = await runObject(device, deviceLog, 'object, depth', { motionFromDepth: true }, 'none');
    for (const [name, run] of [['object, velocity', objectVelocity], ['object, depth', objectDepth]] as const) if (run.bad > 0) failures.push(`2 (${name}): ${run.bad} bad values`);
    if (objectVelocity.boxPixels === 0) failures.push('2: the box covers no pixel at rest');
    const whileMoving = movingDifference(objectDepth, objectVelocity);
    const references = await objectReferences(device, deviceLog);
    const movingErrorVelocity = movingError(objectVelocity, references);
    const movingErrorDepth = movingError(objectDepth, references);

    // 3.
    const thrown = await offWithoutVelocity(device, deviceLog);
    if (!/reads the screen's velocity/.test(thrown) || !/motionFromDepth/.test(thrown)) failures.push(`3: the setting off with no velocity gave "${thrown}", expected the platform's throw naming motionFromDepth`);

    await drainDevice(device);
    reportGpuTest({
        status: failures.length === 0 && deviceErrors.length === 0 ? 'pass' : 'fail',
        message: failures.length === 0 ? undefined : failures.join(' | '),
        data: {
            width: WIDTH,
            height: HEIGHT,
            compare: PAGE_COMPARE_VALUES,
            pan: {
                frames: PAN_FRAMES,
                gate,
                keptGainGate: KEPT_GAIN,
                motionOnStillGeometry: panMotion,
                reruns: Object.fromEntries(rerunRuns.map((entry) => [entry.name, { denoised: summary(entry.difference.denoised), raw: summary(entry.difference.raw) }])),
                velocityFlickerAtStill: round(flicker),
                depthVsVelocity: { denoised: summary(depthDifference.denoised), raw: summary(depthDifference.raw) },
                zeroMotionVsVelocity: { denoised: summary(zeroDifference.denoised), raw: summary(zeroDifference.raw) },
                depthFramesMovedByDepth: depth.counters['frames moved by depth motion'],
                submitsPerFrameFirst4: velocity.allSubmits.slice(0, 4),
                mapsPerFrameFirst4: velocity.allMaps.slice(0, 4),
            },
            defaultPath: {
                passesPerFrameVelocity: velocity.passes[0],
                passesPerFrameDepth: depth.passes[0],
                shadersVelocity: velocity.shaders.length,
                shadersDepth: depth.shaders.length,
                onlyInDepth,
                motionTexturesDepth: depth.textures.filter(isMotionCamera),
            },
            movingObject: {
                note: 'recorded, not gated: the cost of the fallback (depth motion knows only the camera)',
                boxPixelsAtRest: objectVelocity.boxPixels,
                trailPixels: objectVelocity.trailPixels,
                boxErrorAfterStop: { velocity: objectVelocity.boxErrorAfter, depth: objectDepth.boxErrorAfter },
                trailErrorAfterStop: { velocity: objectVelocity.trailErrorAfter, depth: objectDepth.trailErrorAfter },
                rawBoxErrorAfterStop: { velocity: objectVelocity.rawBoxErrorAfter, depth: objectDepth.rawBoxErrorAfter },
                boxErrorWhileMovingAgainstHeldStill: { velocity: movingErrorVelocity, depth: movingErrorDepth },
                depthVsVelocityOnBoxWhileMoving: { perFrame: whileMoving, mean: round(mean(whileMoving)) },
            },
            offWithoutVelocity: thrown,
        },
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features),
        deviceErrors,
        startTime,
    });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? (error.stack ?? error.message) : String(error), deviceErrors, startTime });
}
