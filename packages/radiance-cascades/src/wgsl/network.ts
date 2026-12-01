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
 * **Training on the rays' own hits** (`hitSamples`, `wgsl/hit-samples.ts`):
 * the last records of a step are then training rays, one each, from the tail
 * of the ray lanes behind the screen's: the ray's origin and the normal
 * packed in its lane's source word in, `π ×` the light it brought back as
 * the target (`hitSampleIrradiance`). The rest are screen pixels as above
 * (`networkTrainingBatch`). Those rays were answered by the inference like
 * the screen's, so their light holds the network's bounce at their own hits.
 * A tail lane without a ray (no hit found to start from) is an all-zero
 * record. Only then do the training hooks bind the rays' buffers; without
 * training rays the hooks are as they were.
 *
 * Every name starts with `splitRcNetwork` or is the engine's hook name, and
 * none is `nn…` or `T`, which are the engine's own.
 */

import { SPLIT_RC_RESULT_WGSL } from '../transport.ts';
import { SPLIT_RC_HIT_WGSL } from './bounce.ts';
import type { SplitRcSettings } from '../settings.ts';
import { SPLIT_RC_HIT_NORMAL_WGSL, SPLIT_RC_HIT_SAMPLE_LIFT_WGSL } from './hit-samples.ts';
import { SCREEN_GROUP_BINDING, SPLIT_RC_FRAME_WGSL, splitRcScreenWgsl } from './probes.ts';
import { splitRcLaneBindingsWgsl, SPLIT_RC_RAY_WGSL } from './rays.ts';
import { splitRcMathWgsl, wgslFloat } from './math.ts';

/** The engine's group for the caller's hooks (`MlpEngine.trainLayout`, `inferLayout`). */
export const NETWORK_HOOK_GROUP = 1;

/** Bindings of the inference hooks: the frame's rays and their lanes' records (the separate passes' placement). */
export const NETWORK_INFER_BINDING = { rays: 0, lanes: 1 } as const;

/**
 * Bindings of the training hooks: the screen's world positions and normals
 * where every Split RC pass has them (`SCREEN_GROUP_BINDING`), the frame
 * constants (for how the normals are stored) and the irradiance the solver
 * shaded; with training rays from hits, also the frame's rays and their
 * lanes' records, read only (the buffers the inference binds: no buffer of
 * their own).
 */
export const NETWORK_TRAIN_BINDING = { worldPosition: SCREEN_GROUP_BINDING.worldPosition, worldNormal: SCREEN_GROUP_BINDING.worldNormal, frame: 2, shaded: 3, rays: 4, lanes: 5 } as const;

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
    /**
     * The training rays from hits a frame (`hitSamples`): the tail of
     * the lanes a step's last records read. 0 or left out for none, and then
     * the training hooks are as they were before training rays existed.
     */
    hitSamples?: number;
    /**
     * The solver's settings, needed with training rays: the training takes a
     * ray's lift back off its origin, and the lift follows the levels of
     * detail (`splitRcHitSampleSurface`).
     */
    splitRc?: SplitRcSettings;
}

/**
 * `@pathtracer/mlp`'s training hooks (group 1): `nnTrainLoad(r, &x)` fills a
 * random screen pixel's inputs and returns the irradiance the solver shaded
 * there (see the file's comment). Reads the engine's `nnState.step`, which
 * every kernel the hooks are compiled into declares.
 */
export function splitRcNetworkTrainHooksWgsl(options: NetworkHookOptions): string {
    const group = NETWORK_HOOK_GROUP;
    const hitSamples = options.hitSamples ?? 0;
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

${hitSamples > 0 ? hitSampleTrainingWgsl(hitSamples, options.splitRc) : ''}
fn nnTrainLoad(r: u32, x: ptr<function, array<f32, NN_IN>>) -> vec3f {${
        hitSamples > 0
            ? `
    // The step's last records are the training rays (networkTrainingBatch() in wgsl/hit-samples.ts):
    // all of them when the step has fewer records than there are rays.
    let hitRecords = min(SPLIT_RC_NETWORK_HIT_SAMPLES, nnState.count);
    let firstHitRecord = nnState.count - hitRecords;
    if (r >= firstHitRecord) {
        return splitRcNetworkHitSample(r - firstHitRecord, x);
    }`
            : ''
    }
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
 * The training rays' records, for the training hooks: the rays and lanes
 * bound read only, and `splitRcNetworkHitSample(sample, &x)`, which fills the
 * inputs of the tail's ray `sample` and returns its target (see the file's
 * comment). Needs the inputs (`splitRcNetworkInputs`) before it.
 */
function hitSampleTrainingWgsl(hitSamples: number, splitRc: SplitRcSettings | undefined): string {
    if (!splitRc) throw new Error("Split RC: the network's training hooks need the solver's settings with training rays from hits (splitRc)");
    return /* wgsl */ `
// The settings and the math, for the levels of detail the rays' lift follows.
${splitRcMathWgsl(splitRc)}
${SPLIT_RC_HIT_SAMPLE_LIFT_WGSL}
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_HIT_NORMAL_WGSL}
// The frame's rays and their lanes' records, the training rays' tail at their end (wgsl/hit-samples.ts).
${splitRcLaneBindingsWgsl('own-buffer', { group: NETWORK_HOOK_GROUP, rays: NETWORK_TRAIN_BINDING.rays, lanes: NETWORK_TRAIN_BINDING.lanes, access: 'read' })}
const SPLIT_RC_NETWORK_HIT_SAMPLES = ${hitSamples}u;

// Training ray "sample" of the tail: its start and normal in, the irradiance its one ray estimates
// there as the target. A cosine-distributed ray estimates it as pi times the light it brought back
// (hitSampleIrradiance() in wgsl/hit-samples.ts). Its light already holds the network's bounce at
// its own hit, as every lane's does after the inference.
fn splitRcNetworkHitSample(sample: u32, x: ptr<function, array<f32, NN_IN>>) -> vec3f {
    // The tail is the buffer's last SPLIT_RC_NETWORK_HIT_SAMPLES lanes, behind the screen's.
    let lane = arrayLength(&lanes) - SPLIT_RC_NETWORK_HIT_SAMPLES + sample;
    // The source word holds the start's normal, or SPLIT_RC_NO_RAY where no hit was found.
    let packedNormal = lanes[lane].source;
    let ray = splitRcLaneRay(lane);
    let radiance = splitRcVectorOf(lanes[lane].result.radiance);
    if (packedNormal == SPLIT_RC_NO_RAY || !splitRcNetworkIsFinite(radiance) || !splitRcNetworkIsFinite(ray.origin)) {
        // All-zero inputs and target, which teach nothing (the file's comment).
        *x = array<f32, NN_IN>();
        return vec3f(0.0);
    }
    // The ray starts lifted off its surface: the input is the surface point, the lift taken back off,
    // where the inference asks.
    let normal = splitRcUnpackHitNormal(packedNormal);
    *x = splitRcNetworkInputs(splitRcHitSampleSurface(ray.origin, normal), normal);
    return SPLIT_RC_NETWORK_PI * max(radiance, vec3f(0.0));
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
