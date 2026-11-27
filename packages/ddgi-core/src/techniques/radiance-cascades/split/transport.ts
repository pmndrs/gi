/**
 * What Split RC asks of the code that traces its rays.
 *
 * The solver makes the rays and stores what they bring back. Tracing them
 * and shading what they hit is the host's: a transport walks its own scene
 * and writes one result a ray. The same contract as the dense prototype's
 * `NativeRcTransport` (`../native.ts`), so one transport serves both.
 */

/** Bytes of a ray's result: a `vec4f`. */
export const RESULT_BYTES = 16;

/** Float offsets of a result's fields. */
export const RESULT_FLOAT = { radiance: 0, distance: 3 } as const;

export interface SplitRcRayJob {
    /** `SplitRcRay` a ray (`wgsl/rays.ts`): origin and nearest distance, unit direction and farthest distance. A farthest distance of 0 means no ray. */
    rays: GPUBuffer;
    /**
     * A `vec4f` a ray, for the transport to write: the scene-linear radiance
     * leaving the hit towards the ray's origin in rgb, finite and not
     * negative, and the hit distance in w. A ray that leaves the scene gets
     * the sky's radiance and a distance of -1. A result with a component
     * that is not a finite number is dropped: the ray deposits nothing.
     */
    results: GPUBuffer;
    /** Rays in the buffers. */
    count: number;
}

export interface SplitRcTransport {
    /** Called by whoever owns the frame, once, before the frame's first {@link encode}. */
    beginFrame(): void;
    /** Encodes the passes that trace the job's rays and write their results. */
    encode(encoder: GPUCommandEncoder, job: SplitRcRayJob): void;
}
