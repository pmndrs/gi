/**
 * `rc-split-technique`'s checks of what the technique makes from the host's
 * screen, each against an answer worked out here:
 *
 * 1. **World positions** (`positions.ts`, `camera.ts`) against the point each
 *    pixel's centre ray meets: the floor under the look-down camera, and a
 *    tilted rectangle under a perspective camera, unjittered and with
 *    several `FrameCamera.jitter`s. Pixels that show nothing must have no
 *    position. The limit is worked out per pixel from 32-bit float rounding
 *    (`positionTolerance`).
 * 2. **The shading module** (`technique-shading.ts`) through its own WGSL:
 *    on the technique's irradiance it returns the texture's light where
 *    alpha is 1 and 0 where it is 0 (the pixels that show the sky, which
 *    have no surface), and on a texture filled by hand, whose texels with
 *    alpha 0 hold light, it still returns 0 there.
 */

import type { FrameCamera } from '../../../../packages/ddgi-core/src/platform/contract/frame.ts';
import type { ShadingModule } from '../../../../packages/ddgi-core/src/platform/contract/shading-module.ts';
import { SPLIT_RC_SHADING_PARAMETER } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/technique-shading.ts';
import { assert } from '../../client.ts';
import { readTexture } from '../radiance-cache-probes/readback.ts';
import { readBuffer } from '../rc-split-shared/util.ts';
import { IDENTITY, readIrradiance, rectangle, soupMesh, startRun, type Run } from './run.ts';
import { downPageView, jitteredProjection, lookPageView, multiply, pixelPoint, type DownView, type LookView, type ScreenStorage, type Vector } from './screen.ts';

// ---------------------------------------------------------------------------
// How far a rebuilt position may be from the point its pixel shows
// ---------------------------------------------------------------------------

/** The unit roundoff of a 32-bit float: one rounding moves a value by at most this share of it. */
const F32_ROUNDING = 2 ** -24;
/**
 * Roundings, each of at most `F32_ROUNDING` of the numbers summed to make
 * the depth, between the point and its depth and back: the page projects the
 * hit with an f32 matrix (one rounding an entry) in a four-term dot product
 * (up to four more) and a divide; the technique turns the depth back with
 * its own f32 matrix and dot products (as many again). About ten; sixteen
 * leaves room for the order the GPU sums in.
 */
const DEPTH_ROUNDINGS = 16;
/**
 * Roundings, each of at most `F32_ROUNDING` of the largest coordinate, in the
 * rest of the way: the page's ray (pixel centre, direction, normalise), the
 * tracer's hit distance and point, and the technique's pixel centre, matrix
 * product, divide and the eye added back. About a dozen; sixteen as above.
 */
const COORDINATE_ROUNDINGS = 16;

const subtract = (a: ArrayLike<number>, b: ArrayLike<number>): Vector => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const length = (a: ArrayLike<number>): number => Math.hypot(a[0], a[1], a[2]);
const along = (origin: Vector, direction: Vector, t: number): Vector => [origin[0] + direction[0] * t, origin[1] + direction[1] * t, origin[2] + direction[2] * t];

/** A world point's depth under the camera's jittered projection, in f64: what an exact host would store. */
function depthOf(worldToClip: readonly number[], point: Vector): number {
    const p = [...point, 1];
    let z = 0;
    let w = 0;
    for (let k = 0; k < 4; k++) {
        z += worldToClip[k * 4 + 2] * p[k];
        w += worldToClip[k * 4 + 3] * p[k];
    }
    return z / w;
}

/**
 * How far, in metres, 32-bit float arithmetic can move the position rebuilt
 * for a pixel that shows `point` along a ray from `origin`, `cosIncidence`
 * the cosine between the ray and the surface's normal.
 *
 * Two parts. **Depth:** rounding moves the depth by up to `DEPTH_ROUNDINGS`
 * × `F32_ROUNDING` × the size of the terms summed to make it (the clip-space
 * z row against the point, over w), and the rebuilt point moves along the
 * ray by that over the depth's slope along the ray (worked out here in f64
 * from the camera's own matrices). This is what makes 0-near depth under a
 * perspective camera far less exact than reversed depth. **Coordinates:**
 * every other rounding moves the point by up to `COORDINATE_ROUNDINGS` ×
 * `F32_ROUNDING` × the largest coordinate or distance involved, and the
 * tracer's error in its hit distance, off the surface across it, moves the
 * point along the ray by that over the cosine.
 */
export function positionTolerance(camera: FrameCamera, origin: Vector, point: Vector, cosIncidence: number): number {
    const worldToClip = multiply(jitteredProjection(camera), camera.view);
    const p = [...point, 1];
    let terms = 0;
    let w = 0;
    for (let k = 0; k < 4; k++) {
        terms += Math.abs(worldToClip[k * 4 + 2] * p[k]);
        w += worldToClip[k * 4 + 3] * p[k];
    }
    const ray = subtract(point, origin);
    const direction = ray.map((value) => value / length(ray)) as Vector;
    const step = 1e-3;
    const slope = Math.abs(depthOf(worldToClip, along(point, direction, step)) - depthOf(worldToClip, along(point, direction, -step))) / (2 * step);
    const depthPart = (DEPTH_ROUNDINGS * F32_ROUNDING * (terms / Math.abs(w))) / slope;
    const largest = Math.max(...camera.position.map(Math.abs), ...point.map(Math.abs), length(ray));
    const coordinatePart = (COORDINATE_ROUNDINGS * F32_ROUNDING * largest) / cosIncidence;
    return depthPart + coordinatePart;
}

/** What a pixel must show: a surface point (seen from `origin`), nothing, or too near an edge to say. */
type PixelExpectation = { readonly kind: 'surface'; readonly point: Vector; readonly origin: Vector; readonly cosIncidence: number } | { readonly kind: 'nothing' } | { readonly kind: 'unsure' };

export interface PositionResult {
    /** The largest distance of a rebuilt position from its point, metres. */
    readonly largestMetres: number;
    /** The largest of those distances as a share of the pixel's own limit. */
    readonly largestShareOfLimit: number;
    /** The smallest and largest per-pixel limit, metres. */
    readonly limitMetres: readonly [number, number];
    readonly surfacePixels: number;
    readonly emptyPixels: number;
}

/** The technique's world positions against the expectation at every pixel. */
async function comparePositions(device: GPUDevice, run: Run, camera: FrameCamera, side: number, expect: (x: number, y: number) => PixelExpectation, what: string): Promise<PositionResult> {
    const texture = run.technique.worldPositions;
    assert(texture && texture.width === side && texture.height === side, `${what}: the world positions should be ${side} x ${side}`);
    const bytes = await readTexture(device, texture, 16, side, side);
    const positions = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    let largestMetres = 0;
    let largestShareOfLimit = 0;
    let smallestLimit = Infinity;
    let largestLimit = 0;
    let surfacePixels = 0;
    let emptyPixels = 0;
    for (let y = 0; y < side; y++) {
        for (let x = 0; x < side; x++) {
            const index = (y * side + x) * 4;
            const expected = expect(x, y);
            if (expected.kind === 'unsure') continue;
            if (expected.kind === 'nothing') {
                // The depth buffer's far value: no surface, and alpha 0 tells the solver so.
                for (let channel = 0; channel < 4; channel++) assert(positions[index + channel] === 0, `${what}: pixel (${x}, ${y}) shows nothing but has the position [${positions.subarray(index, index + 4)}]`);
                emptyPixels += 1;
                continue;
            }
            assert(positions[index + 3] === 1, `${what}: pixel (${x}, ${y}) has no surface in the world positions`);
            const distance = length(subtract(positions.subarray(index, index + 3), expected.point));
            const limit = positionTolerance(camera, expected.origin, expected.point, expected.cosIncidence);
            assert(distance <= limit, `${what}: pixel (${x}, ${y}) is rebuilt ${(distance * 1000).toFixed(4)} mm from the point it shows, more than its limit of ${(limit * 1000).toFixed(4)} mm`);
            largestMetres = Math.max(largestMetres, distance);
            largestShareOfLimit = Math.max(largestShareOfLimit, distance / limit);
            smallestLimit = Math.min(smallestLimit, limit);
            largestLimit = Math.max(largestLimit, limit);
            surfacePixels += 1;
        }
    }
    return { largestMetres, largestShareOfLimit, limitMetres: [smallestLimit, largestLimit], surfacePixels, emptyPixels };
}

/** The world positions under the look-down camera against the floor points its pixels show. */
export function checkDownPositions(device: GPUDevice, run: Run, view: DownView, storage: ScreenStorage, what: string): Promise<PositionResult> {
    const camera = downPageView(view).frameCamera(storage.reversedDepth);
    return comparePositions(
        device,
        run,
        camera,
        view.side,
        (x, y) => {
            const point = pixelPoint(view, x, y);
            // Parallel rays straight down: each from the camera's plane above its point.
            return { kind: 'surface', point, origin: [point[0], point[1] + view.height, point[2]], cosIncidence: 1 };
        },
        what,
    );
}

// ---------------------------------------------------------------------------
// A tilted rectangle under a perspective camera, with and without jitter
// ---------------------------------------------------------------------------

const SIDE = 48;
/**
 * The rectangle: a corner and two edges at right angles, 1 m each, the
 * second rising 0.6 m over 0.8 m, so its normal is (0, -0.8, 0.6) and it is
 * tilted 37 degrees from the floor. Double-sided, so it shows from above.
 */
const PLANE_CORNER: Vector = [-0.5, 0.1, -0.4];
const PLANE_EDGE_A: Vector = [1, 0, 0];
const PLANE_EDGE_B: Vector = [0, 0.6, 0.8];
const PLANE_NORMAL: Vector = [0, -0.8, 0.6];
/** The sky the rays that miss see: the rectangle's only light. */
const PLANE_SKY: Vector = [0.2, 0.4, 0.8];
/**
 * The camera: 1.2 m from the rectangle's middle (0, 0.4, 0), 35 degrees off
 * its normal towards +x, looking a little off the middle, 70 degrees wide,
 * so the rectangle fills about half the screen and the sky the rest. The
 * near plane is three's default, 0.1 m; the far plane is the page's, 2 m.
 */
const LOOK: LookView = { position: [0.69, 1.19, -0.59], target: [0.03, 0.38, 0.02], fovYDeg: 70, side: SIDE, near: 0.1 };
/** A pixel is left out when its ray meets the rectangle's plane this close to an edge, as a share of the edge: the tracer may go either way there. */
const EDGE_MARGIN = 1e-4;
/** Frames before the irradiance is read: enough for every surface pixel to have light from the sky. */
const PLANE_FRAMES = 10;

/**
 * The jitters, in pixels (x right, y up), turned into NDC as `FrameCamera.jitter`
 * defines it: a pixel is 2 / side of NDC. Sub-pixel, one in x alone, one in y
 * alone, one negative in x and positive in y, one in both.
 */
const JITTER_PIXELS: readonly (readonly [number, number])[] = [
    [0.25, 0],
    [0, -0.375],
    [-0.4, 0.3],
    [0.45, 0.45],
];

/**
 * What pixel (x, y) shows of the rectangle, by hand from the jitter's
 * definition: the jittered projection puts every point at its unjittered NDC
 * plus the jitter, so the pixel whose centre is at NDC c shows the point the
 * unjittered camera sees at c − jitter. Its ray leaves the eye along
 * forward + right × u.x × tan(fov / 2) + up × u.y × tan(fov / 2), u = c − jitter.
 */
function rectangleExpectation(look: LookView, jitter: readonly [number, number], x: number, y: number): PixelExpectation {
    const eye = look.position;
    const forward = normalize(subtract(look.target, eye));
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    const tanHalf = Math.tan((look.fovYDeg * Math.PI) / 360);
    const centre = [((x + 0.5) / look.side) * 2 - 1, 1 - ((y + 0.5) / look.side) * 2];
    const u = [centre[0] - jitter[0], centre[1] - jitter[1]];
    const direction = normalize([0, 1, 2].map((axis) => forward[axis] + right[axis] * u[0] * tanHalf + up[axis] * u[1] * tanHalf) as Vector);
    const facing = dot(direction, PLANE_NORMAL);
    const t = dot(subtract(PLANE_CORNER, eye), PLANE_NORMAL) / facing;
    if (!(t > 0)) return { kind: 'nothing' };
    const point = along(eye, direction, t);
    const offset = subtract(point, PLANE_CORNER);
    const a = dot(offset, PLANE_EDGE_A) / dot(PLANE_EDGE_A, PLANE_EDGE_A);
    const b = dot(offset, PLANE_EDGE_B) / dot(PLANE_EDGE_B, PLANE_EDGE_B);
    const inside = Math.min(a, b, 1 - a, 1 - b);
    if (inside > EDGE_MARGIN) return { kind: 'surface', point, origin: eye, cosIncidence: Math.abs(facing) };
    return inside < -EDGE_MARGIN ? { kind: 'nothing' } : { kind: 'unsure' };
}

function cross(a: Vector, b: Vector): Vector {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize(a: Vector): Vector {
    const size = length(a);
    return [a[0] / size, a[1] / size, a[2] / size];
}

/** How far in front of the camera a point is: minus its view-space z (row 2 of the column-major view matrix). */
function viewDistance(camera: FrameCamera, point: Vector): number {
    const view = camera.view;
    return -(view[2] * point[0] + view[6] * point[1] + view[10] * point[2] + view[14]);
}

/** The NDC jitter of a jitter in pixels. */
function jitterInNdc([x, y]: readonly [number, number]): [number, number] {
    return [(2 * x) / SIDE, (2 * y) / SIDE];
}

/**
 * The smallest distance between two expectations' surface points, as a
 * share of the first's limit, over the pixels where both see the rectangle:
 * how far a technique that read the jitter wrongly would land, at least.
 */
function separation(camera: FrameCamera, look: LookView, right: readonly [number, number], wrong: readonly [number, number]): number {
    let smallestShare = Infinity;
    for (let y = 0; y < SIDE; y++) {
        for (let x = 0; x < SIDE; x++) {
            const expected = rectangleExpectation(look, right, x, y);
            const other = rectangleExpectation(look, wrong, x, y);
            if (expected.kind !== 'surface' || other.kind !== 'surface') continue;
            const limit = positionTolerance(camera, expected.origin, expected.point, expected.cosIncidence);
            smallestShare = Math.min(smallestShare, length(subtract(expected.point, other.point)) / limit);
        }
    }
    return smallestShare;
}

/**
 * The tilted rectangle in the given storage: its positions unjittered and
 * with every jitter, and the shading module on the frame, where the sky's
 * pixels have no light.
 */
export async function perspectiveChecks(device: GPUDevice, storage: ScreenStorage) {
    const run = await startRun(device, storage, { spacing: 0.0625, levelDistance: 4, levels: 4, maxProbes: 4096 }, SIDE, (scene) => {
        const material = scene.createMaterial({ albedo: [0.5, 0.5, 0.5], doubleSided: true, label: 'tilted rectangle' });
        scene.createInstance({ mesh: soupMesh(scene, rectangle(PLANE_CORNER, PLANE_EDGE_A, PLANE_EDGE_B), 'tilted rectangle'), materials: [material], transform: IDENTITY, label: 'tilted rectangle' });
        scene.setEnvironment({ type: 'color', color: PLANE_SKY, intensity: 1 });
    });
    try {
        const results: Record<string, unknown> = {};
        const cases: { name: string; jitterPixels: readonly [number, number] }[] = [{ name: 'unjittered', jitterPixels: [0, 0] }, ...JITTER_PIXELS.map((jitterPixels) => ({ name: `jitter (${jitterPixels.join(', ')}) px`, jitterPixels }))];
        for (const { name, jitterPixels } of cases) {
            const jitter = jitterInNdc(jitterPixels);
            const look: LookView = jitterPixels[0] === 0 && jitterPixels[1] === 0 ? LOOK : { ...LOOK, jitter };
            const view = lookPageView(look);
            const camera = view.frameCamera(storage.reversedDepth);
            const what = `${storage.name}: a tilted rectangle, ${name}`;
            // Every point the camera sees must be inside the far plane, or its depth would be clipped.
            let farthest = 0;
            for (let y = 0; y < SIDE; y++) {
                for (let x = 0; x < SIDE; x++) {
                    const expected = rectangleExpectation(look, jitter, x, y);
                    if (expected.kind === 'surface') farthest = Math.max(farthest, viewDistance(camera, expected.point));
                }
            }
            assert(farthest < camera.far * 0.95, `${what}: the rectangle reaches ${farthest} m from the camera, too near the far plane`);

            await run.settle(view);
            await run.frames(view, 1);
            const positions = await comparePositions(device, run, camera, SIDE, (x, y) => rectangleExpectation(look, jitter, x, y), what);
            assert(positions.surfacePixels > (SIDE * SIDE) / 4 && positions.emptyPixels > (SIDE * SIDE) / 4, `${what}: ${positions.surfacePixels} pixels show the rectangle and ${positions.emptyPixels} the sky; both should be many`);

            // Each part of the jitter matters: with its sign the other way, or with no jitter, the
            // expected points move by more than the limit at every pixel, so a technique that read
            // the jitter wrongly could not pass.
            const wrongs: Record<string, number> = {};
            if (jitterPixels[0] !== 0) wrongs['x the other way'] = separation(camera, look, jitter, [-jitter[0], jitter[1]]);
            if (jitterPixels[1] !== 0) wrongs['y the other way'] = separation(camera, look, jitter, [jitter[0], -jitter[1]]);
            if (jitterPixels[0] !== 0 || jitterPixels[1] !== 0) wrongs['no jitter'] = separation(camera, look, jitter, [0, 0]);
            for (const [wrong, share] of Object.entries(wrongs)) {
                assert(share > 1, `${what}: with ${wrong} the expected points move by only ${share.toFixed(2)} of the limit at some pixel; the check could not tell`);
            }
            results[name] = { ...positions, jitterNdc: jitter, farthestMetres: farthest, wrongJitterMovesByTimesTheLimit: wrongs };
        }

        // The shading module on a frame with sky pixels: they have no surface, so no light.
        const view = lookPageView(LOOK);
        run.technique.resetHistory();
        await run.frames(view, 1);
        const afterReset = await checkShadingModule(device, run, SIDE, `${storage.name}: a tilted rectangle, the first frame after a reset`);
        await run.frames(view, PLANE_FRAMES - 1);
        const what = `${storage.name}: a tilted rectangle after ${PLANE_FRAMES} frames`;
        const settled = await checkShadingModule(device, run, SIDE, what);
        const irradiance = await readIrradiance(device, run, SIDE);
        let skyPixels = 0;
        for (let y = 0; y < SIDE; y++) {
            for (let x = 0; x < SIDE; x++) {
                const pixel = y * SIDE + x;
                const expected = rectangleExpectation(LOOK, [0, 0], x, y);
                const known = irradiance[pixel * 4 + 3];
                if (expected.kind === 'nothing') {
                    skyPixels += 1;
                    assert(known === 0, `${what}: pixel (${x}, ${y}) shows the sky but has light known`);
                } else if (expected.kind === 'surface') {
                    assert(known === 1, `${what}: pixel (${x}, ${y}) shows the rectangle but has no light known after ${PLANE_FRAMES} frames`);
                }
            }
        }
        assert(settled.unknown >= skyPixels && skyPixels > 0, `${what}: ${settled.unknown} pixels without light, ${skyPixels} sky pixels`);
        results.shadingModule = { firstFrameAfterReset: afterReset, afterFrames: settled, skyPixels };
        return results;
    } finally {
        run.dispose();
    }
}

// ---------------------------------------------------------------------------
// The shading module through its own WGSL
// ---------------------------------------------------------------------------

/**
 * `giIrradianceAt` and `giCoverageAt` at every texel's centre `screenUV`,
 * through the module's `globalsCode`, on the given texture: four floats a
 * texel, the irradiance in rgb and the coverage in a.
 */
async function runShadingModule(device: GPUDevice, module: ShadingModule, texture: GPUTexture, sampleType: GPUTextureSampleType): Promise<Float32Array> {
    const code = /* wgsl */ `
${module.globalsCode(0)}
@group(1) @binding(0) var<storage, read_write> pageOut: array<vec4f>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(${SPLIT_RC_SHADING_PARAMETER});
    if (any(id.xy >= size)) {
        return;
    }
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let up = vec3f(0.0, 1.0, 0.0);
    pageOut[id.y * size.x + id.x] = vec4f(giIrradianceAt(vec3f(0.0), up, -up, uv), giCoverageAt(vec3f(0.0), up));
}
`;
    const textureLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType } }] });
    const outputLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
    const pipeline = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [textureLayout, outputLayout] }),
        compute: { module: device.createShaderModule({ label: 'rc-split-technique shading module', code }), entryPoint: 'main' },
    });
    const output = device.createBuffer({ size: texture.width * texture.height * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    try {
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: textureLayout, entries: [{ binding: 0, resource: texture.createView() }] }));
        pass.setBindGroup(1, device.createBindGroup({ layout: outputLayout, entries: [{ binding: 0, resource: { buffer: output } }] }));
        pass.dispatchWorkgroups(Math.ceil(texture.width / 8), Math.ceil(texture.height / 8));
        pass.end();
        device.queue.submit([encoder.finish()]);
        return new Float32Array(await readBuffer(device, output));
    } finally {
        output.destroy();
    }
}

/**
 * The shading module on the technique's irradiance: the texture's rgb where
 * alpha is 1 and 0 where it is 0, and coverage 1 everywhere. Returns how many
 * pixels had no light known, and the largest light the texture itself held
 * at one of them.
 */
export async function checkShadingModule(device: GPUDevice, run: Run, side: number, what: string): Promise<{ unknown: number; largestStoredWhereUnknown: number }> {
    const module = run.technique.shading;
    const texture = module.parameters[0].kind === 'texture' ? module.parameters[0].texture() : null;
    assert(texture && texture === run.technique.irradiance, `${what}: the shading module should read the irradiance texture`);
    const read = await runShadingModule(device, module, texture, 'float');
    const stored = await readIrradiance(device, run, side);
    let unknown = 0;
    let largestStoredWhereUnknown = 0;
    for (let pixel = 0; pixel < side * side; pixel++) {
        const alpha = stored[pixel * 4 + 3];
        assert(alpha === 0 || alpha === 1, `${what}: pixel ${pixel} has alpha ${alpha}; the solver writes 0 or 1`);
        const known = alpha === 1;
        if (!known) unknown += 1;
        for (let channel = 0; channel < 3; channel++) {
            if (!known) largestStoredWhereUnknown = Math.max(largestStoredWhereUnknown, Math.abs(stored[pixel * 4 + channel]));
            const expected = known ? stored[pixel * 4 + channel] : 0;
            assert(read[pixel * 4 + channel] === expected, `${what}: giIrradiance gives ${read[pixel * 4 + channel]} at pixel ${pixel}, channel ${channel}; expected ${expected} (alpha ${alpha})`);
        }
        assert(read[pixel * 4 + 3] === 1, `${what}: giCoverage gives ${read[pixel * 4 + 3]} at pixel ${pixel}`);
    }
    return { unknown, largestStoredWhereUnknown };
}

/**
 * The module's WGSL on a texture filled by hand, 8 × 8: texels with alpha 0
 * hold light (which the solver never writes), so a `giIrradiance` that
 * returned the rgb without looking at alpha would fail here where it would
 * pass on the solver's own texture. Every texel is its own colour; alpha is
 * 0 on a checkerboard.
 */
export async function shadingModuleByHand(device: GPUDevice, module: ShadingModule) {
    const side = 8;
    const texels = new Float32Array(side * side * 4);
    for (let texel = 0; texel < side * side; texel++) {
        texels.set([1 + texel, 0.5 + texel / 64, 2 * texel + 0.25, (texel + Math.floor(texel / side)) % 2], texel * 4);
    }
    // rgba32float holds the values exactly; it binds as unfilterable-float, which textureLoad reads as texture_2d<f32>.
    const texture = device.createTexture({ label: 'rc-split-technique shading by hand', size: [side, side], format: 'rgba32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    try {
        device.queue.writeTexture({ texture }, texels, { bytesPerRow: side * 16 }, [side, side]);
        const read = await runShadingModule(device, module, texture, 'unfilterable-float');
        let zeroed = 0;
        for (let texel = 0; texel < side * side; texel++) {
            const known = texels[texel * 4 + 3] === 1;
            if (!known) zeroed += 1;
            for (let channel = 0; channel < 3; channel++) {
                const expected = known ? texels[texel * 4 + channel] : 0;
                assert(read[texel * 4 + channel] === expected, `the shading module on a texture filled by hand: texel ${texel}, channel ${channel} gives ${read[texel * 4 + channel]}, expected ${expected}`);
            }
        }
        assert(zeroed === (side * side) / 2, `the shading module by hand: ${zeroed} texels with alpha 0`);
        return { texels: side * side, withAlphaZero: zeroed };
    } finally {
        texture.destroy();
    }
}
