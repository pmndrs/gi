/**
 * What Split RC asks of the code that traces its rays.
 *
 * The solver makes the rays and stores what they bring back. Tracing them
 * and shading what they hit is the host's: a transport walks its own scene
 * and writes one result a ray. `../transport.ts` is one.
 */

/** Bytes of a ray's result (`SplitRcResult`). */
import type { GpuTimerScope } from './timing.ts';

export const RESULT_BYTES = 32;

/**
 * Offsets of a result's fields, in 4-byte words: three floats of radiance,
 * the distance, three floats of normal, and the albedo packed into a word.
 */
export const RESULT_FLOAT = { radiance: 0, distance: 3, normal: 4, albedo: 7 } as const;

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
 * A result in WGSL, for the solver's passes and for a transport's shader.
 *
 * The radiance is what the solver deposits. The normal and the albedo are
 * for the second bounce (section 6, "Multibounce"): the solver adds, to the
 * radiance, the albedo times the light its probes hold at the hit, and puts
 * a probe there for the next frame. A transport that leaves both at zero
 * gets no second bounce.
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
`;

export interface SplitRcRayJob {
    /** `SplitRcRay` a ray (`wgsl/rays.ts`): origin and nearest distance, unit direction and farthest distance. A farthest distance of 0 means no ray. */
    rays: GPUBuffer;
    /**
     * A `SplitRcResult` a ray, for the transport to write. A result with a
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
