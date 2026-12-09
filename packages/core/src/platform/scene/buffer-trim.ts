/**
 * When a buffer grown by doubling gives its spare room back (#21).
 *
 * The scene's vertex buffer and the tracer's node buffer double when they
 * fill, which keeps reallocations rare while a scene loads. A whole scene
 * handed over in one frame lands in buffers of its exact size, but anything
 * added afterwards doubles them: one small mesh added to Bistro exterior
 * after it loaded left 88 MB of the vertex buffer and 86 MB of the node
 * buffer empty. That room is given back once the scene has settled.
 *
 * Two rules keep a trim from being undone straight away:
 * - **Settled:** no mesh placed or removed for `settledFrames` frames, so
 *   a scene that is still taking meshes in isn't trimmed between two of
 *   them.
 * - **A band, not a line:** a buffer is trimmed only when its data fills
 *   less than `trimBelowShare` of it, and keeps `headroom` past the data.
 *   After a trim the data fills 1 / (1 + headroom) of the buffer (89%),
 *   well above the 75% that asks for a trim, and a growth needs 12.5% more
 *   data first. A doubling leaves a buffer about half full, so it is trimmed
 *   once the scene settles again.
 *
 * A trim replaces the buffer as a growth does: kernels make their bind
 * groups again and compile nothing.
 *
 * The node and triangle buffers are trimmed by @pmndrs/bvh's
 * `SceneTrees.trim` and `SceneTrees.trimTriangles`, which pack the trees
 * into buffers of their exact size: they keep no headroom, so the next tree
 * added after a trim grows them (by doubling, and a trim follows once the
 * scene settles again).
 *
 * **One trim a frame.** What a trim costs its frame is mostly the new
 * buffer, not the copy into it: on the RTX 3060 Laptop (D3D12, Chrome 158)
 * creating a buffer costs about 35-45 ms per GB before the frame's commands can
 * run, while the copy runs at about 165 GB/s (Sponza with one ball: 276 MB
 * of triangle records, about 10 ms to create and 1.7 ms to copy; #21, PR
 * #225's trace-trim-split page). All three buffers settle on the same frame,
 * so the tracer trims its two only on frames where the scene made no new
 * buffer, and the triangle buffer only once the node buffer has nothing to
 * give back: the vertex, node and triangle trims land on three frames in a
 * row (ray-queries.ts, `askForNodeTrim`).
 */

export interface BufferTrimPolicy {
    /** Frames with no mesh placed or removed before a buffer may be trimmed. */
    readonly settledFrames: number;
    /** Trim only when the data fills less than this share of the buffer. */
    readonly trimBelowShare: number;
    /** Room a trim keeps past the data, as a share of the data, so a few small additions fit without a growth. */
    readonly headroom: number;
}

/** About two seconds at 60 frames a second; a load that adds meshes over several frames is done well within it. */
export const BUFFER_TRIM: BufferTrimPolicy = {
    settledFrames: 120,
    trimBelowShare: 0.75,
    headroom: 0.125,
};

/**
 * The capacity a buffer of `capacity` units holding data up to `inUse`
 * units should be trimmed to, or null to leave it. Never below `floor` (the
 * buffer's starting size: trimming under it would only grow again).
 */
export function trimmedCapacity(capacity: number, inUse: number, floor: number, policy: BufferTrimPolicy = BUFFER_TRIM): number | null {
    if (inUse >= capacity * policy.trimBelowShare) return null;
    const target = Math.max(floor, Math.ceil(inUse * (1 + policy.headroom)));
    return target < capacity ? target : null;
}

/** Counts frames since the last mesh was placed or removed. */
export class SettleCounter {
    private quietFrames = 0;
    private readonly policy: BufferTrimPolicy;

    constructor(policy: BufferTrimPolicy = BUFFER_TRIM) {
        this.policy = policy;
    }

    /** One frame: `changed` when a mesh was placed or removed in it. */
    frame(changed: boolean): void {
        this.quietFrames = changed ? 0 : this.quietFrames + 1;
    }

    get settled(): boolean {
        return this.quietFrames >= this.policy.settledFrames;
    }
}
