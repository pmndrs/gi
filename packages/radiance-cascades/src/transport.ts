/**
 * What Split RC's solver asks of the code that traces its rays, inside the
 * package: the technique hands its solver one of the two below, both on the
 * GI platform. Split RC runs only as a technique (pmndrs/gi#129), so these
 * are not part of the published API.
 *
 * The solver makes the rays and stores what they bring back. Tracing them
 * and shading what they hit is a transport's: it writes one result a ray.
 * `SplitRcPlatformTransport` (`platform-transport.ts`) is the one the
 * technique's separate passes use, where the device cannot bind the fused
 * kernel; the GPU pages have a stand-in of their own.
 *
 * On that path the rays are a buffer of their own, packed 32 bytes apart.
 * That is the layout the stand-alone transport needed until pmndrs/gi#129
 * (`@pmndrs/raytracer`'s interval tracer read only such a buffer); the
 * platform transport reads them the same way. Everything else a ray lane
 * holds is one record, `SplitRcLane`: the ray's result, which the transport
 * writes, and the lane's source, which is the solver's.
 *
 * The fused path skips the transport: one kernel traces a lane's ray, shades
 * its hit, adds the bounce's light and adds the ray to its probes' history
 * (`SplitRcFusedTrace`, `platform-fused-trace.ts`). Nothing there reads
 * packed rays, so a solver made for it keeps each lane's ray inside the
 * lane's record and has no ray buffer (`SplitRcRayPlacement`, 'in-lanes'). A
 * transport never sees that layout.
 */

import type { SplitRcScreen } from './probes.ts';
import type { GpuTimerScope } from './timing.ts';

/** Bytes of a ray's result as a lane record holds it (`SplitRcStoredResult`). */
export const RESULT_BYTES = 32;

/**
 * Offsets of a result's fields, in 4-byte words from the result's start:
 * three floats of radiance, the distance, three floats of normal, and the
 * albedo packed into a word.
 */
export const RESULT_FLOAT = { radiance: 0, distance: 3, normal: 4, albedo: 7 } as const;

/** Bytes of a ray lane's record (`SplitRcLane`): the result's 32, then the source's 4. */
export const LANE_BYTES = 36;

/**
 * Offsets of a lane record's parts, in 4-byte words from the record's start:
 * the result (its fields at `RESULT_FLOAT` from here), then the source.
 */
export const LANE_WORD = { result: 0, source: 8 } as const;

/**
 * Where a solver keeps each lane's ray:
 * - `'own-buffer'`: in a buffer of their own, packed 32 bytes apart beside
 *   the lanes' records (`SplitRcLane`, `LANE_BYTES`). What a transport
 *   traces: the separate passes' layout.
 * - `'in-lanes'`: inside each lane's record, after its source
 *   (`SplitRcLaneWithRay`, `LANE_WITH_RAY_BYTES`), and no ray buffer. Only
 *   the fused trace-and-deposit kernel reads rays so, on the platform path.
 */
export type SplitRcRayPlacement = 'own-buffer' | 'in-lanes';

/**
 * Bytes of a ray as a lane's record holds it on the 'in-lanes' placement
 * (`SplitRcStoredRay`): `SplitRcRay`'s eight 4-byte fields in the same
 * order, so the same as a packed ray (`RAY_BYTES`, `RAY_FLOAT` in
 * `wgsl/rays.ts`), with the vectors as three floats each.
 */
export const STORED_RAY_BYTES = 32;

/** Bytes of a ray lane's record on the 'in-lanes' placement (`SplitRcLaneWithRay`): the result's 32, the source's 4, the ray's 32. */
export const LANE_WITH_RAY_BYTES = LANE_BYTES + STORED_RAY_BYTES;

/**
 * Offsets of the parts of an 'in-lanes' record, in 4-byte words from the
 * record's start: the result and the source where `LANE_WORD` has them,
 * then the ray (its fields at `RAY_FLOAT` from here).
 */
export const LANE_WITH_RAY_WORD = { ...LANE_WORD, ray: LANE_BYTES / 4 } as const;

/** Bytes of a ray lane's record on a placement. */
export function laneBytes(placement: SplitRcRayPlacement): number {
    return placement === 'in-lanes' ? LANE_WITH_RAY_BYTES : LANE_BYTES;
}

/** The steps a colour channel of the packed albedo takes between 0 and 1: 10 bits. */
const ALBEDO_STEPS = 1023;

/** A surface's albedo as the word a result holds: 10 bits a channel, red lowest. */
export function packAlbedo(albedo: readonly [number, number, number]): number {
    const channel = (value: number) => Math.round(Math.min(Math.max(value, 0), 1) * ALBEDO_STEPS);
    return (channel(albedo[0]) | (channel(albedo[1]) << 10) | (channel(albedo[2]) << 20)) >>> 0;
}

export function unpackAlbedo(word: number): [number, number, number] {
    return [(word & ALBEDO_STEPS) / ALBEDO_STEPS, ((word >>> 10) & ALBEDO_STEPS) / ALBEDO_STEPS, ((word >>> 20) & ALBEDO_STEPS) / ALBEDO_STEPS];
}

/**
 * A result and a lane record in WGSL, for the solver's passes and for a
 * transport's shader.
 *
 * The radiance is what the solver deposits. The normal and the albedo are
 * for the second bounce (section 6, "Multibounce"): the solver adds, to the
 * radiance, the albedo times the light its probes hold at the hit, and puts
 * a probe there for the next frame. A transport that leaves both at zero
 * gets no second bounce.
 *
 * A shader works on a result as a `SplitRcResult` and stores it in its
 * lane's record as a `SplitRcStoredResult`, through `splitRcStoredResult`
 * and `splitRcResultOf`.
 */
export const SPLIT_RC_RESULT_WGSL = /* wgsl */ `
struct SplitRcResult {
    // Scene-linear radiance leaving the hit towards the ray's origin, finite and not negative: what
    // the surface emits plus the direct light it reflects. For a ray that leaves the scene, the sky's.
    radiance: vec3f,
    // The hit distance, or -1 for a ray that leaves the scene.
    distance: f32,
    // Unit normal of the hit surface, on the side the ray came from. Zero for a miss.
    normal: vec3f,
    // The hit surface's diffuse albedo, packed by splitRcPackAlbedo. Zero for a miss, and for a
    // surface that reflects no diffuse light.
    albedo: u32,
}

// An albedo as 10 bits a channel, red lowest (packAlbedo() in transport.ts).
fn splitRcPackAlbedo(albedo: vec3f) -> u32 {
    let steps = vec3u(clamp(albedo, vec3f(0.0), vec3f(1.0)) * ${ALBEDO_STEPS}.0 + 0.5);
    return steps.x | (steps.y << 10u) | (steps.z << 20u);
}

// Whether every one of four floats is a finite number. Tested on the bits: a shader compiler may
// assume floats are finite and drop a test like x == x.
fn splitRcAreFinite(values: vec4f) -> bool {
    let exponent = vec4u(0x7f800000u);
    return all((bitcast<vec4u>(values) & exponent) != exponent);
}

fn splitRcUnpackAlbedo(word: u32) -> vec3f {
    return vec3f(vec3u(word, word >> 10u, word >> 20u) & vec3u(${ALBEDO_STEPS}u)) / ${ALBEDO_STEPS}.0;
}

// A result as a lane record holds it (RESULT_BYTES, RESULT_FLOAT in transport.ts): the
// fields of SplitRcResult in the same order and places, each vector as three floats. A vec3f
// would align the record to 16 bytes and pad it from 36 bytes to 48.
struct SplitRcStoredResult {
    radiance: array<f32, 3>,
    distance: f32,
    normal: array<f32, 3>,
    albedo: u32,
}

// One ray lane's record (LANE_BYTES, LANE_WORD in transport.ts). The lane's ray is in the
// rays' own buffer, at the same index. (A solver made for the fused kernel keeps the ray inside a
// longer record instead, SplitRcLaneWithRay in wgsl/rays.ts; a transport never sees that one.)
struct SplitRcLane {
    // What the transport found for the lane's ray. A transport writes this and nothing else of the record.
    result: SplitRcStoredResult,
    // The solver's, written by its ray passes and left alone by a transport: the pixel a ray from the
    // screen starts at (y x screen width + x), the key of the probe at the hit a ray from a hit
    // starts at, or SPLIT_RC_NO_RAY for a lane without a ray.
    source: u32,
}

fn splitRcStoredVector(vector: vec3f) -> array<f32, 3> {
    return array<f32, 3>(vector.x, vector.y, vector.z);
}

fn splitRcVectorOf(stored: array<f32, 3>) -> vec3f {
    return vec3f(stored[0], stored[1], stored[2]);
}

fn splitRcStoredResult(result: SplitRcResult) -> SplitRcStoredResult {
    return SplitRcStoredResult(splitRcStoredVector(result.radiance), result.distance, splitRcStoredVector(result.normal), result.albedo);
}

fn splitRcResultOf(stored: SplitRcStoredResult) -> SplitRcResult {
    return SplitRcResult(splitRcVectorOf(stored.radiance), stored.distance, splitRcVectorOf(stored.normal), stored.albedo);
}
`;

export interface SplitRcRayJob {
    /**
     * `SplitRcRay` a ray (`wgsl/rays.ts`), packed 32 bytes apart: origin and
     * nearest distance, unit direction and farthest distance. A farthest
     * distance of 0 means no ray. The transport only reads it.
     */
    rays: GPUBuffer;
    /**
     * A `SplitRcLane` record a ray, at the ray's index. The transport writes
     * the `result` of each lane whose ray it traces and leaves the rest of
     * the record as it is: the `source` is the solver's. A result with a
     * radiance or distance that is not a finite number is dropped: the ray
     * deposits nothing.
     */
    results: GPUBuffer;
    /** Rays in the buffers. */
    count: number;
    /**
     * Times the transport's passes when the host measures the frame. A
     * transport gets its `timestampWrites` from it, one call a pass, and may
     * ignore it.
     */
    timer?: GpuTimerScope;
}

export interface SplitRcTransport {
    /** Called by whoever owns the frame, once, before the frame's first {@link encode}. */
    beginFrame(): void;
    /** Encodes the passes that trace the job's rays and write their results. May be called more than once a frame. */
    encode(encoder: GPUCommandEncoder, job: SplitRcRayJob): void;
}

/** What one run of a fused trace works on. The lanes themselves are the solver's, which the kernel was made for. */
export interface SplitRcFusedTraceJob {
    /**
     * Which rays the lanes hold: false for the frame's rays from the pixels,
     * which are added to the probes of their pixel's surface; true for the
     * second bounce's rays from last frame's hits, which are added to the
     * probe their lane's source names.
     */
    fromHits: boolean;
    /** The frame's screen: the pixels' surfaces the deposit finds the probes from. */
    screen: SplitRcScreen;
    /** Times the kernel's pass, as `trace-deposit`, when the host measures the frame. */
    timer?: GpuTimerScope;
}

/**
 * Does a transport's work and the solver's next two passes in one kernel,
 * for a solver made with `fusedTrace` (its lanes hold their rays): for each
 * lane, trace the ray, shade the hit, add the bounce's light, store the
 * result in the lane's record and add the ray to its probes' history.
 * `SplitRcPlatformFusedTrace` is the one on the GI platform.
 */
export interface SplitRcFusedTrace {
    /** Called by whoever owns the frame, once, before the frame's first {@link encode}. */
    beginFrame(): void;
    /** Encodes the kernel over the solver's current lanes. Called once for each kind of lane a frame. */
    encode(encoder: GPUCommandEncoder, job: SplitRcFusedTraceJob): void;
}

/** What one run of a surface light pass works on. The lanes are the solver's, which the pass was made for. */
export interface SplitRcSurfaceLightJob {
    /** Times the pass, as `bounce-light` like the cascades' own, when the host measures the frame. */
    timer?: GpuTimerScope;
}

/**
 * Adds another technique's light to the frame's rays, for a solver made
 * with `bounceSource: 'world-cache'` (pmndrs/gi#151): after the trace, each
 * ray that hit a surface gets the light that surface reflects as the other
 * technique knows it, in place of the light of the solver's second-bounce
 * probes. `SplitRcPlatformSurfaceLight` (`platform-surface-light.ts`) is the
 * one on the GI platform, which reads the platform contract's surface light
 * lookup; the WGSL is `splitRcSurfaceLightPassWgsl` (`wgsl/bounce.ts`).
 */
export interface SplitRcSurfaceLight {
    /** Encodes the pass over the solver's current lanes, after their trace and before their deposit. */
    encode(encoder: GPUCommandEncoder, job: SplitRcSurfaceLightJob): void;
}
