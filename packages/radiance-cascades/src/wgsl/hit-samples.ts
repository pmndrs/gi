/**
 * Training rays from the rays' own hits (`hitSamples`), for the network
 * bounce (bounce source `'network'`, pmndrs/gi#152) and the hit grid (bounce
 * source `'hit-grid'`, `hit-grid-rule.ts`): what follows says "the network",
 * and the hit grid takes the same rays and the same target, `π ×` a ray's
 * light, as a sample of its start's cell.
 *
 * **Why.** Trained only on screen pixels, the network never sees a surface
 * the camera does not see, yet the rays hit such surfaces and ask it about
 * them: there its answers are 9 to 25% low (NOTES, 2026-12-01). These rays
 * give it samples there.
 *
 * **What.** Each frame, `hitSamples` lanes of last frame's rays that
 * hit a surface are picked (a hash of the sample's number and the frame, a
 * few tries, as the training's pixel picks are). From each hit point X, with
 * normal n, one ray goes out in a cosine-distributed direction about n. The
 * rays live in a tail of the solver's own ray and lane buffers, behind the
 * screen's lanes: no buffer of their own. The transport traces them with the
 * screen's rays, and the network's inference answers their hits too, so the
 * light a tail ray brings back holds the network's bounce at its own hit:
 * that feedback is what carries the light past two bounces. The deposit, the
 * merge and every count of the screen's lanes stop before the tail.
 *
 * **Last frame's hits, not this frame's.** Between frames the lanes still
 * hold last frame's rays and results, so the tail's rays can be made before
 * this frame's screen rays overwrite them, in the ray pass the frame runs
 * anyway, and then one trace and one inference cover the screen's rays and
 * the tail together. From this frame's hits the tail would need a second
 * trace and a second inference after the first, each over a range starting
 * past the screen's lanes. A hit a frame old is where a surface was last
 * frame: on still geometry still a point of a surface, but on geometry that
 * moved it may now be off its surface or inside another, and its sample is a
 * frame stale (one frame of the many a cell or the network learns from). On
 * the solver's first frame after a reset (frame 1) the lanes may hold hits
 * of what the scene was before, so no training ray is made then.
 *
 * **What the training reads** (`wgsl/network.ts`, `wgsl/hit-grid.ts`): the
 * input is X, the surface point the ray started from, and n; the target is
 * `π ×` the light the ray brought back (`hitSampleIrradiance`). The ray
 * starts lifted off X along n, by a share of the probe spacing there that
 * grows with the distance from the camera (3 mm near it at the default
 * spacing, centimetres far off): the training takes the lift back off
 * (`hitSampleSurface`), so a sample sits where the look-ups ask, at the
 * surface. n has nowhere to go in the ray or the result, so
 * it is packed into the tail lane's `source` word, which is free there: a
 * screen lane's source names its pixel for the deposit, and a tail lane is
 * never deposited. The packing never gives `NO_RAY`, which still marks a
 * tail lane without a ray.
 */

import { LINEAR_WORKGROUP_SIZE, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../dispatch.ts';
import { levelOf } from '../cells.ts';
import type { Vec3 } from '../directions.ts';
import { probeSpacing, type SplitRcSettings } from '../settings.ts';
import { SPLIT_RC_RESULT_WGSL } from '../transport.ts';
import { SPLIT_RC_HIT_WGSL } from './bounce.ts';
import { wgslFloat } from './math.ts';
import { RAY_GROUP, RAY_GROUP_BINDING, RAY_ORIGIN_OFFSET, RAY_UNBOUNDED, SPLIT_RC_RAY_GRID_WGSL, SPLIT_RC_RAY_WGSL, splitRcLaneBindingsWgsl } from './rays.ts';

/** Lanes of last frame a training ray tries before it gives up and has no ray: as the training's pixel picks (`NETWORK_TRAIN_PIXEL_TRIES`). */
export const HIT_SAMPLE_PICK_TRIES = 4;

/** A third word for the hash that picks a training ray's lane and direction, so it shares nothing with the other rays' hashes. */
export const HIT_SAMPLE_SALT = 211;

/** The level of detail a point's training ray is lifted by: Split RC's level of it, or the last one beyond the last. */
function liftLevel(settings: SplitRcSettings, position: Vec3, camera: Vec3): number {
    const level = levelOf(settings, position, camera);
    return level < 0 ? settings.levels - 1 : level;
}

/**
 * How far a training ray starts off its hit, along the normal: the share
 * `RAY_ORIGIN_OFFSET` of the first cascade's probe spacing at the hit's
 * level of detail, as a screen ray there would be lifted
 * (`splitRcHitSampleLift` in WGSL).
 */
export function hitSampleLift(settings: SplitRcSettings, position: Vec3, camera: Vec3): number {
    return probeSpacing(settings, liftLevel(settings, position, camera), 0) * RAY_ORIGIN_OFFSET;
}

/**
 * The surface point a training ray started from, from its origin and its
 * hit's normal: the origin with the lift taken back off. The lift depends on
 * the level of detail of the point it was made at, so it is worked out at the
 * origin first and then again at the point that gives, which is the hit's
 * level everywhere but within the lift of a level's edge
 * (`splitRcHitSampleSurface` in WGSL).
 */
export function hitSampleSurface(settings: SplitRcSettings, origin: Vec3, normal: Vec3, camera: Vec3): [number, number, number] {
    const back = (lift: number): [number, number, number] => [origin[0] - normal[0] * lift, origin[1] - normal[1] * lift, origin[2] - normal[2] * lift];
    return back(hitSampleLift(settings, back(hitSampleLift(settings, origin, camera)), camera));
}

/**
 * The lift and its inverse in WGSL (`hitSampleLift`, `hitSampleSurface`).
 * Needs the math (`splitRcLevelOf`, `splitRcProbeSpacing`) and the frame
 * constants (`splitRcFrame.camera`) before it.
 */
export const SPLIT_RC_HIT_SAMPLE_LIFT_WGSL = /* wgsl */ `
// How far a training ray starts off its hit along the normal (hitSampleLift() in wgsl/hit-samples.ts):
// the share a screen ray is lifted by, of the probe spacing at the point's level; beyond the last
// level, the last level's.
fn splitRcHitSampleLift(position: vec3f) -> f32 {
    let level = splitRcLevelOf(position, splitRcFrame.camera, 0.0);
    return splitRcProbeSpacing(select(level, SPLIT_RC_LEVELS - 1, level < 0), 0u) * ${wgslFloat(RAY_ORIGIN_OFFSET)};
}

// The surface point a training ray started from: its origin with the lift taken back off, worked out
// at the origin and then at the point that gives (hitSampleSurface() in wgsl/hit-samples.ts).
fn splitRcHitSampleSurface(origin: vec3f, normal: vec3f) -> vec3f {
    let firstGuess = origin - normal * splitRcHitSampleLift(origin);
    return origin - normal * splitRcHitSampleLift(firstGuess);
}
`;

/**
 * Steps of each octahedral coordinate of a packed normal, over [-1, 1]:
 * 16 bits each, the top value left out, so a packed word is at most
 * 0xfffefffe and never `NO_RAY` (0xffffffff). About 3e-5 radians apart.
 */
export const NORMAL_STEPS = 65534;

/**
 * Throws unless a count of training rays is a whole number, 0 or more: the
 * one check of `hitSamples`, made before anything is compiled for it.
 */
export function checkHitSamples(hitSamples: number): void {
    if (!Number.isInteger(hitSamples) || hitSamples < 0) throw new RangeError(`Split RC hitSamples must be a whole number of rays, 0 or more, got ${hitSamples}`);
}

/** The sign of a number, with +1 for 0: the octahedral fold needs one side for the axes. */
function signNotZero(value: number): number {
    return value >= 0 ? 1 : -1;
}

/**
 * A unit normal as one word: its octahedral coordinates, 16 bits each, the
 * first lowest. What a training ray's lane holds in its `source` word.
 */
export function packHitNormal([x, y, z]: Vec3): number {
    const length = Math.abs(x) + Math.abs(y) + Math.abs(z);
    let u = x / length;
    let v = y / length;
    // The lower half folds onto the corners of the square.
    if (z < 0) [u, v] = [(1 - Math.abs(v)) * signNotZero(u), (1 - Math.abs(u)) * signNotZero(v)];
    const step = (coordinate: number) => Math.floor((Math.min(Math.max(coordinate, -1), 1) * 0.5 + 0.5) * NORMAL_STEPS + 0.5);
    return (step(u) | (step(v) << 16)) >>> 0;
}

/** A packed normal as a unit vector (the inverse of {@link packHitNormal}, to its steps). */
export function unpackHitNormal(word: number): [number, number, number] {
    let u = ((word & 0xffff) / NORMAL_STEPS) * 2 - 1;
    let v = ((word >>> 16) / NORMAL_STEPS) * 2 - 1;
    const z = 1 - Math.abs(u) - Math.abs(v);
    if (z < 0) [u, v] = [(1 - Math.abs(v)) * signNotZero(u), (1 - Math.abs(u)) * signNotZero(v)];
    const length = Math.hypot(u, v, z);
    return [u / length, v / length, z / length];
}

/**
 * A direction about a unit normal with probability density cos θ / π, from
 * two numbers in [0, 1): `cosineDirection` in WGSL. The tangent frame is
 * Duff et al.'s ("Building an Orthonormal Basis, Revisited", 2017).
 */
export function cosineDirection(normal: Vec3, random: readonly [number, number]): [number, number, number] {
    const [nx, ny, nz] = normal;
    const sign = nz >= 0 ? 1 : -1;
    const a = -1 / (sign + nz);
    const b = nx * ny * a;
    const tangent = [1 + sign * nx * nx * a, sign * b, -sign * nx];
    const bitangent = [b, sign + ny * ny * a, -ny];
    // Points spread evenly over the unit disc, lifted onto the half sphere: Malley's method.
    const radius = Math.sqrt(random[0]);
    const phi = 2 * Math.PI * random[1];
    const local = [radius * Math.cos(phi), radius * Math.sin(phi), Math.sqrt(Math.max(0, 1 - random[0]))];
    const direction = [0, 1, 2].map((axis) => tangent[axis] * local[0] + bitangent[axis] * local[1] + normal[axis] * local[2]);
    const length = Math.hypot(direction[0], direction[1], direction[2]);
    return [direction[0] / length, direction[1] / length, direction[2] / length];
}

/**
 * The irradiance one training ray estimates at its start: `π ×` the light it
 * brought back.
 *
 * The irradiance at X with normal n is E = ∫ L(ω) cos θ dω over the half
 * sphere. A direction drawn with density p(ω) = cos θ / π gives the
 * one-sample estimate L(ω) cos θ / p(ω) = π L(ω). This is the quantity the
 * screen's targets hold too: Split RC shades a pixel's irradiance as π times
 * the cosine-weighted mean of its light (`wgsl/shading.ts`). At a hit the
 * network's answer is applied as `albedo / π × answer`, so in a box where
 * every direction brings L = 1 the target is π, the answer π and the hit
 * gets `albedo × 1`, what the cascades' own bounce adds there
 * (`albedo × secondaryLight`, the cosine-weighted mean).
 */
export function hitSampleIrradiance(radiance: Vec3): [number, number, number] {
    return [Math.PI * Math.max(radiance[0], 0), Math.PI * Math.max(radiance[1], 0), Math.PI * Math.max(radiance[2], 0)];
}

/** How a training step's records split between the screen's pixels and the training rays. */
export interface NetworkTrainingBatch {
    /** Records a step takes: the traced lanes (the screen's and the tail's), at most the batch. */
    records: number;
    /** The first records: random screen pixels, as without the training rays. */
    pixelRecords: number;
    /** The last records: one training ray each, the tail's in order. All of them when the batch is smaller than the tail. */
    hitRecords: number;
}

/**
 * The split of a training step: the engine takes `min(lanes + hitSamples,
 * batch)` records (its record count is the traced lanes, capped at its
 * capacity), the last `min(hitSamples, records)` of them the training rays
 * and the rest the screen's pixels. With no training rays it is today's
 * count, all pixels. What `nnTrainLoad` works out on the GPU from the
 * engine's count (`wgsl/network.ts`).
 */
export function networkTrainingBatch(lanes: number, hitSamples: number, batch: number): NetworkTrainingBatch {
    const records = Math.min(lanes + hitSamples, batch);
    const hitRecords = Math.min(hitSamples, records);
    return { records, pixelRecords: records - hitRecords, hitRecords };
}

/** The packed normal in WGSL: `splitRcPackHitNormal` and `splitRcUnpackHitNormal`, as {@link packHitNormal} and {@link unpackHitNormal}. */
export const SPLIT_RC_HIT_NORMAL_WGSL = /* wgsl */ `
const SPLIT_RC_NORMAL_STEPS = ${NORMAL_STEPS}.0;

// The sign of each coordinate, +1 for 0 (signNotZero() in wgsl/hit-samples.ts).
fn splitRcSignNotZero(value: vec2f) -> vec2f {
    return select(vec2f(-1.0), vec2f(1.0), value >= vec2f(0.0));
}

// A unit normal as one word, octahedral, 16 bits a coordinate (packHitNormal()). Never SPLIT_RC_NO_RAY.
fn splitRcPackHitNormal(normal: vec3f) -> u32 {
    var square = normal.xy / (abs(normal.x) + abs(normal.y) + abs(normal.z));
    if (normal.z < 0.0) {
        square = (1.0 - abs(square.yx)) * splitRcSignNotZero(square);
    }
    // floor(x + 0.5), not round(): WGSL's round() takes halves to even, and the CPU's packing rounds them up.
    let steps = vec2u(floor((clamp(square, vec2f(-1.0), vec2f(1.0)) * 0.5 + 0.5) * SPLIT_RC_NORMAL_STEPS + 0.5));
    return steps.x | (steps.y << 16u);
}

fn splitRcUnpackHitNormal(word: u32) -> vec3f {
    var square = vec2f(f32(word & 0xffffu), f32(word >> 16u)) / SPLIT_RC_NORMAL_STEPS * 2.0 - 1.0;
    let z = 1.0 - abs(square.x) - abs(square.y);
    if (z < 0.0) {
        square = (1.0 - abs(square.yx)) * splitRcSignNotZero(square);
    }
    return normalize(vec3f(square, z));
}
`;

/** The cosine-distributed direction in WGSL: `splitRcCosineDirection`, as {@link cosineDirection}. Needs `SPLIT_RC_TWO_PI` (the math). */
export const SPLIT_RC_COSINE_DIRECTION_WGSL = /* wgsl */ `
// A direction about a unit normal with density cos(theta) / pi (cosineDirection() in wgsl/hit-samples.ts).
fn splitRcCosineDirection(normal: vec3f, random: vec2f) -> vec3f {
    // A tangent frame without a branch on the normal (Duff et al. 2017).
    let sign = select(-1.0, 1.0, normal.z >= 0.0);
    let a = -1.0 / (sign + normal.z);
    let b = normal.x * normal.y * a;
    let tangent = vec3f(1.0 + sign * normal.x * normal.x * a, sign * b, -sign * normal.x);
    let bitangent = vec3f(b, sign + normal.y * normal.y * a, -normal.y);
    // Evenly over the unit disc, lifted onto the half sphere (Malley's method).
    let radius = sqrt(random.x);
    let phi = SPLIT_RC_TWO_PI * random.y;
    let lifted = sqrt(max(0.0, 1.0 - random.x));
    return normalize(tangent * (radius * cos(phi)) + bitangent * (radius * sin(phi)) + normal * lifted);
}
`;

/**
 * The pass that makes the training rays: one thread a tail lane, run in the
 * ray passes' compute pass before the screen's rays are made (`rays.ts`).
 * Needs the store's shader head (math, layout, frame constants in group 0)
 * before it; binds the ray passes' group (`RAY_GROUP.rays`). Only on the
 * separate passes, where the rays are a buffer of their own.
 */
export function splitRcHitSampleRaysWgsl(): string {
    return /* wgsl */ `
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${SPLIT_RC_RAY_GRID_WGSL}
${SPLIT_RC_HIT_WGSL}
${SPLIT_RC_HIT_NORMAL_WGSL}
${SPLIT_RC_COSINE_DIRECTION_WGSL}
${SPLIT_RC_HIT_SAMPLE_LIFT_WGSL}

const RAY_UNBOUNDED = ${wgslFloat(RAY_UNBOUNDED)};
const HIT_SAMPLE_PICK_TRIES = ${HIT_SAMPLE_PICK_TRIES}u;

@group(${RAY_GROUP.rays}) @binding(${RAY_GROUP_BINDING.grid}) var<uniform> rayGrid: SplitRcRayGrid;
// Every traced lane, the tail's too: the screen's lanes still hold last frame's rays and results here.
${splitRcLaneBindingsWgsl('own-buffer', { group: RAY_GROUP.rays, rays: RAY_GROUP_BINDING.rays, lanes: RAY_GROUP_BINDING.lanes, access: 'read_write' })}

// The surface last frame's ray of a screen lane hit, valid only where it reflects some light: the
// hits the bounce's source is asked about, so the ones worth learning.
fn lastFrameHitOf(lane: u32) -> Hit {
    var hit: Hit;
    hit.valid = false;
    if (lanes[lane].source == SPLIT_RC_NO_RAY) {
        return hit;
    }
    hit = hitAt(splitRcLaneRay(lane), splitRcResultOf(lanes[lane].result));
    hit.valid = hit.valid && any(hit.albedo > vec3f(0.0));
    return hit;
}

// One training ray a tail lane: from a hit of last frame's screen rays, cosine-distributed about its
// normal, the normal packed into the lane's source. A lane that finds no hit in its tries (a new
// screen size, a view of the sky) gets no ray and SPLIT_RC_NO_RAY, and so does every lane on the
// solver's first frame, after a reset too: the lanes may then hold hits of the scene as it was.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn generateHitSampleRays(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let sample = splitRcThreadNumber(id, workgroups);
    let lane = rayGrid.lanes + sample;
    if (lane >= rayGrid.tracedLanes) {
        return;
    }
    // No screen lanes (a screen of no pixels) leaves nothing to pick from, and a first frame nothing of this scene.
    let hasLastFrame = rayGrid.lanes > 0u && splitRcFrame.frame > 1u;
    for (var attempt = 0u; attempt < HIT_SAMPLE_PICK_TRIES && hasLastFrame; attempt++) {
        let random = splitRcPcg3d(vec3u(sample * HIT_SAMPLE_PICK_TRIES + attempt, splitRcFrame.frame, ${HIT_SAMPLE_SALT}u));
        let hit = lastFrameHitOf(random.x % rayGrid.lanes);
        if (!hit.valid) {
            continue;
        }
        let normal = normalize(hit.normal);
        let direction = splitRcCosineDirection(normal, splitRcUnitFraction(random.yz));
        // Lifted off the surface as a screen ray there would be (generateHitRays() in wgsl/bounce.ts
        // does the same); the training takes the lift back off (splitRcHitSampleSurface).
        splitRcSetLaneRay(lane, SplitRcRay(hit.position + normal * splitRcHitSampleLift(hit.position), 0.0, direction, RAY_UNBOUNDED));
        lanes[lane].source = splitRcPackHitNormal(normal);
        return;
    }
    // No reach: the transport skips the lane, and the training reads it as a record that teaches nothing.
    splitRcSetLaneRay(lane, SplitRcRay(vec3f(0.0), 0.0, vec3f(0.0, 1.0, 0.0), 0.0));
    lanes[lane].source = SPLIT_RC_NO_RAY;
}
`;
}
