/**
 * The network bounce's WGSL (bounce source `'network'`, pmndrs/gi#152): the
 * hooks `@pathtracer/mlp`'s kernels call to read each question and write each
 * answer. The engine runs its own passes; these functions are compiled into
 * them, with Split RC's buffers and textures in the engine's group 1. No
 * question or answer buffer: the questions are read straight from the rays'
 * records and the screen's textures, and the answers are added straight into
 * the rays' records.
 *
 * **What the network learns.** The indirect irradiance field: at a surface
 * point and normal, the irradiance arriving from other surfaces and the sky
 * (not from the lamps, which the transport adds at a hit by itself). Its
 * inputs are only the position and the normal. The pathtracer's encoding
 * (`nnEncodeNrc`, VkNRC's 64 inputs) also takes an outgoing direction, a
 * roughness and two colours; those get fixed values, the same in training
 * and in inference (`SPLIT_RC_NETWORK_FIXED_INPUTS`):
 * - the outgoing direction is the normal's own angles: irradiance does not
 *   depend on where it is seen from, and a training pixel is seen from the
 *   camera while a hit is seen from every direction, so a real direction
 *   would be an input the network could only be misled by;
 * - roughness 1 (fully diffuse, as the radiance cache's tail encodes its
 *   surfaces);
 * - diffuse and specular colours 0: the colour is applied outside the
 *   network, below, so the network never sees it.
 *
 * **Training** (`nnTrainLoad`): a step's record r is a random pixel of the
 * screen (a hash of r and the engine's Adam step, so every step of a frame
 * draws its own pixels): its world position and normal as the solver read
 * them this frame, and as the target the irradiance the solver just shaded
 * there (the `shaded` texture's rgb, only where its alpha says a probe had
 * light). These are on screen; the network is then asked about the rays'
 * hits, which are mostly off screen. That is the bet the experiment tests.
 *
 * **Inference** (`nnInferLoad` / `nnInferStore`): record r is ray lane r.
 * A lane whose ray hit a surface that reflects light asks about the hit's
 * position and normal (`hitAt` in `bounce.ts`), and gets
 * `albedo / π × irradiance` added to its result's radiance: the light that
 * Lambertian surface sends back along the ray, on top of its emission and
 * the lamps' light the transport put there. The albedo is the one packed in
 * the ray's result, as the cascades' own bounce reads it.
 *
 * A lane with no ray, a ray that left the scene or a surface that reflects
 * nothing still goes through the network: the engine runs a dense range of
 * records from a count on the GPU, and only a list of the hit lanes (another
 * buffer) would leave them out. Its input is all zeros, which this network
 * (ReLU, no biases) maps to exactly zero, and its answer is dropped. Rays
 * that leave a closed room are few; in an open scene they are the sky's
 * share of the rays.
 *
 * A training record with no usable pixel (four tries all on the background
 * or where no probe has light yet) is the same all-zero input with a zero
 * target: zero loss and zero gradient, so it only thins the batch's mean.
 *
 * Every name starts with `splitRcNetwork` or is the engine's hook name, and
 * none is `nn…` or `T`, which are the engine's own.
 */

import { SPLIT_RC_RESULT_WGSL } from '../transport.ts';
import { SPLIT_RC_HIT_WGSL } from './bounce.ts';
import { SCREEN_GROUP_BINDING, SPLIT_RC_FRAME_WGSL, splitRcScreenWgsl } from './probes.ts';
import { splitRcLaneBindingsWgsl, SPLIT_RC_RAY_WGSL } from './rays.ts';
import { wgslFloat } from './math.ts';

/** The engine's group for the caller's hooks (`MlpEngine.trainLayout`, `inferLayout`). */
export const NETWORK_HOOK_GROUP = 1;

/** Bindings of the inference hooks: the frame's rays and their lanes' records (the separate passes' placement). */
export const NETWORK_INFER_BINDING = { rays: 0, lanes: 1 } as const;

/**
 * Bindings of the training hooks: the screen's world positions and normals
 * where every Split RC pass has them (`SCREEN_GROUP_BINDING`), the frame
 * constants (for how the normals are stored) and the irradiance the solver
 * shaded.
 */
export const NETWORK_TRAIN_BINDING = { worldPosition: SCREEN_GROUP_BINDING.worldPosition, worldNormal: SCREEN_GROUP_BINDING.worldNormal, frame: 2, shaded: 3 } as const;

/** Random pixels a training record tries before it gives up and becomes an all-zero record. */
export const NETWORK_TRAIN_PIXEL_TRIES = 4;

/** The encoding's inputs that get fixed values (see the file's comment). */
export const SPLIT_RC_NETWORK_FIXED_INPUTS = { roughness: 1, diffuse: [0, 0, 0], specular: [0, 0, 0], direction: 'the normal' } as const;

/** The box the network's position input spans, [-1, 1] on each axis inside it. */
export interface NetworkBox {
    readonly min: readonly [number, number, number];
    readonly max: readonly [number, number, number];
}

/** WGSL `vec3f(...)` of three numbers. */
function vec3Wgsl(values: readonly number[]): string {
    return `vec3f(${values.map(wgslFloat).join(', ')})`;
}

/**
 * The network's inputs from a surface point and normal, shared by both
 * hooks. `encoding` is the package's `nrcEncodingWgsl(positionBands)`
 * (`nnEncodeNrc`); the box is compiled in, fixed for the engine's life.
 */
function inputsWgsl(encoding: string, box: NetworkBox): string {
    const scale = box.max.map((high, axis) => 2 / (high - box.min[axis]));
    const { roughness, diffuse, specular } = SPLIT_RC_NETWORK_FIXED_INPUTS;
    return /* wgsl */ `
${encoding}

const SPLIT_RC_NETWORK_PI = 3.141592653589793;
// The box the position input spans: world = min + (input + 1) / scale.
const SPLIT_RC_NETWORK_BOX_MIN = ${vec3Wgsl(box.min)};
const SPLIT_RC_NETWORK_BOX_SCALE = ${vec3Wgsl(scale)};

// A unit direction as (θ / π from +y, atan2(z, x) / 2π + 1/2), each in [0, 1]: the angles the
// encoding's one-blob bins take (the radiance cache's tail measures them the same way).
fn splitRcNetworkAngles(direction: vec3f) -> vec2f {
    let unit = normalize(direction);
    return vec2f(acos(clamp(unit.y, -1.0, 1.0)) / SPLIT_RC_NETWORK_PI, atan2(unit.z, unit.x) / (2.0 * SPLIT_RC_NETWORK_PI) + 0.5);
}

// The network's 64 inputs for a surface point: its position in the box (clamped to it) and its
// normal. The direction, roughness and colours are fixed (SPLIT_RC_NETWORK_FIXED_INPUTS).
fn splitRcNetworkInputs(position: vec3f, normal: vec3f) -> array<f32, NN_IN> {
    let inBox = clamp((position - SPLIT_RC_NETWORK_BOX_MIN) * SPLIT_RC_NETWORK_BOX_SCALE - 1.0, vec3f(-1.0), vec3f(1.0));
    let angles = splitRcNetworkAngles(normal);
    return nnEncodeNrc(inBox, angles, angles, ${wgslFloat(roughness)}, ${vec3Wgsl(diffuse)}, ${vec3Wgsl(specular)});
}

// Whether all three floats are finite numbers (tested on the bits, as splitRcAreFinite does).
fn splitRcNetworkIsFinite(value: vec3f) -> bool {
    return all((bitcast<vec3u>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}
`;
}

/** The hooks' inputs: what both builders take. */
export interface NetworkHookOptions {
    /** `nrcEncodingWgsl(positionBands)` from the package, which is loaded at run time, so it comes as text. */
    encoding: string;
    /** The box the position input spans. */
    box: NetworkBox;
}

/**
 * `@pathtracer/mlp`'s training hooks (group 1): `nnTrainLoad(r, &x)` fills a
 * random screen pixel's inputs and returns the irradiance the solver shaded
 * there (see the file's comment). Reads the engine's `nnState.step`, which
 * every kernel the hooks are compiled into declares.
 */
export function splitRcNetworkTrainHooksWgsl(options: NetworkHookOptions): string {
    const group = NETWORK_HOOK_GROUP;
    return /* wgsl */ `
${SPLIT_RC_FRAME_WGSL}
// The frame constants: only how the screen's normals are stored is read here.
@group(${group}) @binding(${NETWORK_TRAIN_BINDING.frame}) var<uniform> splitRcFrame: SplitRcFrame;
${splitRcScreenWgsl(group)}
// The irradiance the solver shaded this frame: rgb, and alpha 1 where a probe around the pixel had light.
@group(${group}) @binding(${NETWORK_TRAIN_BINDING.shaded}) var splitRcNetworkShaded: texture_2d<f32>;
${inputsWgsl(options.encoding, options.box)}

// A 32-bit hash (PCG's output function), for picking a pixel.
fn splitRcNetworkHash(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn nnTrainLoad(r: u32, x: ptr<function, array<f32, NN_IN>>) -> vec3f {
    let size = textureDimensions(splitRcNetworkShaded);
    // The step changes every training step, so every step draws its own pixels.
    let seed = splitRcNetworkHash(nnState.step * 0x9e3779b9u + 17u);
    for (var attempt = 0u; attempt < ${NETWORK_TRAIN_PIXEL_TRIES}u; attempt++) {
        let pick = splitRcNetworkHash(r * ${NETWORK_TRAIN_PIXEL_TRIES}u + attempt + seed);
        let pixel = vec2u(pick % size.x, splitRcNetworkHash(pick) % size.y);
        let surface = splitRcPixelSurface(pixel);
        let shaded = textureLoad(splitRcNetworkShaded, pixel, 0);
        if (surface.valid && shaded.a > 0.0 && splitRcNetworkIsFinite(shaded.rgb) && splitRcNetworkIsFinite(surface.position)) {
            *x = splitRcNetworkInputs(surface.position, surface.normal);
            return max(shaded.rgb, vec3f(0.0));
        }
    }
    // No usable pixel: all-zero inputs and target, which teach nothing (the file's comment).
    *x = array<f32, NN_IN>();
    return vec3f(0.0);
}
`;
}

/**
 * `@pathtracer/mlp`'s inference hooks (group 1): record r is ray lane r;
 * `nnInferLoad` asks about its hit, `nnInferStore` adds the hit's albedo / π
 * times the answer to the lane's radiance (see the file's comment).
 */
export function splitRcNetworkInferHooksWgsl(options: NetworkHookOptions): string {
    return /* wgsl */ `
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}
// The frame's rays from the pixels and each lane's record: its source and its ray's result.
${splitRcLaneBindingsWgsl('own-buffer', { group: NETWORK_HOOK_GROUP, rays: NETWORK_INFER_BINDING.rays, lanes: NETWORK_INFER_BINDING.lanes, access: 'read_write' })}
${SPLIT_RC_HIT_WGSL}
${inputsWgsl(options.encoding, options.box)}

// The surface lane r's ray hit, valid only where it reflects some light: the lanes the network
// answers. Read again by the store, so the load and the store agree without a buffer between them.
fn splitRcNetworkHitOf(r: u32) -> Hit {
    var hit: Hit;
    hit.valid = false;
    if (r >= arrayLength(&lanes) || lanes[r].source == SPLIT_RC_NO_RAY) {
        return hit;
    }
    hit = hitAt(splitRcLaneRay(r), splitRcResultOf(lanes[r].result));
    hit.valid = hit.valid && any(hit.albedo > vec3f(0.0));
    return hit;
}

fn nnInferLoad(r: u32) -> array<f32, NN_IN> {
    let hit = splitRcNetworkHitOf(r);
    if (!hit.valid) {
        // All zeros: this network answers exactly zero, and the store drops it anyway.
        return array<f32, NN_IN>();
    }
    return splitRcNetworkInputs(hit.position, hit.normal);
}

fn nnInferStore(r: u32, y: vec3f) {
    let hit = splitRcNetworkHitOf(r);
    if (!hit.valid || !splitRcNetworkIsFinite(y)) {
        return;
    }
    // The network answers irradiance; a Lambertian surface sends albedo / π of it back along the ray.
    let irradiance = max(y, vec3f(0.0));
    let radiance = splitRcVectorOf(lanes[r].result.radiance) + hit.albedo / SPLIT_RC_NETWORK_PI * irradiance;
    lanes[r].result.radiance = splitRcStoredVector(radiance);
}
`;
}
