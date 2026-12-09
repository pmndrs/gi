/**
 * A count the GPU keeps (one `u32` word), read back on the CPU a few frames
 * late without ever waiting on the GPU (EX.2, pmndrs/gi#107): the world
 * caches' cells in use, for `cache.counters` and the readouts built on it.
 *
 * How it never stalls: a small pool of mappable buffers. At the end of a
 * frame's encoding the cache copies the word into a free one (`claim`); at the
 * start of the next frame, when the host has submitted the last one (a world
 * cache's `encodeFrame` is one call per submit), every copied buffer is mapped
 * (`poll`). The map resolves once the GPU has run that frame, usually one to
 * three frames later, and the buffer is free again. While every buffer is in
 * flight the frame takes no copy, so the cost is at most one 4-byte copy and
 * one map a frame, and nothing waits.
 *
 * Only on request: a cache claims a buffer only on frames that ask for the
 * count (`WorldCacheFrame.countCellsInUse`, the radiance cache's
 * `countCellsInUse`, off by default), and `poll` maps only buffers that hold a
 * copy, so a frame that doesn't ask reads nothing back. SPEC's "no CPU
 * readback, frame after frame" allows this as an opt-in, not a default
 * (DECISIONS 2026-11-30; pmndrs/gi#169 caught it on by default).
 *
 * Mapped results can land out of order (two maps in flight); the newest frame
 * read so far is kept. GPU-free (a structural buffer type), so the unit tests
 * drive it.
 */

/** The parts of `GPUBuffer` the readback uses. */
export interface LateCountBuffer {
    mapAsync(mode: number): Promise<void>;
    getMappedRange(): ArrayBuffer;
    unmap(): void;
    destroy(): void;
}

/** A count as the GPU had it at the end of one frame's work. */
export interface LateCount {
    readonly value: number;
    /** The `WorldCacheFrame.frame` whose work it counts. */
    readonly frame: number;
}

/**
 * Buffers in the pool: one is mapping while the next frame copies into the
 * other, so a count lands about every frame with two of them. More would only
 * keep more copies in flight; the count is a readout, not an input.
 */
export const LATE_COUNT_POOL_SIZE = 2;

/** Bytes of one buffer: the one word. */
export const LATE_COUNT_BYTES = 4;

/** `GPUMapMode.READ` (the global doesn't exist in Node, where the tests run). */
const MAP_MODE_READ = 0x1;

/** One buffer of the pool and what it holds. */
interface Slot<Buffer extends LateCountBuffer> {
    readonly buffer: Buffer;
    /** `copied` once a copy is encoded, `mapping` once its map is asked for, `lost` when a map failed (destroyed or device lost). */
    state: 'free' | 'copied' | 'mapping' | 'lost';
    /** The frame the copy in it came from, and the order it was claimed in (frames may wrap or restart; this doesn't). */
    frame: number;
    sequence: number;
}

export class LateCountReadback<Buffer extends LateCountBuffer = LateCountBuffer> {
    /** The newest count read back, or null before the first lands. */
    latest: LateCount | null = null;
    private readonly slots: Slot<Buffer>[];
    private nextSequence = 0;
    /** The claim order of `latest`, so an older copy that lands after a newer one is ignored. */
    private latestSequence = -1;
    private disposed = false;

    constructor(buffers: readonly Buffer[]) {
        this.slots = buffers.map((buffer) => ({ buffer, state: 'free', frame: 0, sequence: 0 }));
    }

    /** Bytes of the pool's buffers. */
    get memoryBytes(): number {
        return this.slots.length * LATE_COUNT_BYTES;
    }

    /**
     * A free buffer to copy frame `frame`'s count into, now marked as holding
     * it; null when every buffer is in flight (this frame takes no copy). The
     * caller encodes the copy into the returned buffer before submitting.
     */
    claim(frame: number): Buffer | null {
        if (this.disposed) return null;
        const slot = this.slots.find((candidate) => candidate.state === 'free');
        if (!slot) return null;
        slot.state = 'copied';
        slot.frame = frame;
        slot.sequence = this.nextSequence++;
        return slot.buffer;
    }

    /**
     * At the start of a frame's encoding, once the frame that claimed a buffer
     * has been submitted: asks to map every copied buffer. Never waits.
     */
    poll(): void {
        if (this.disposed) return;
        for (const slot of this.slots) {
            if (slot.state !== 'copied') continue;
            slot.state = 'mapping';
            const { buffer, frame, sequence } = slot;
            buffer.mapAsync(MAP_MODE_READ).then(
                () => {
                    if (this.disposed) return;
                    const value = new Uint32Array(buffer.getMappedRange(), 0, 1)[0] ?? 0;
                    buffer.unmap();
                    slot.state = 'free';
                    if (sequence > this.latestSequence) {
                        this.latestSequence = sequence;
                        this.latest = { value, frame };
                    }
                },
                () => {
                    // Destroyed or the device lost: nothing to read, and the buffer takes no more copies.
                    slot.state = 'lost';
                },
            );
        }
    }

    /** Destroys the buffers; maps still pending reject and are ignored. */
    dispose(): void {
        this.disposed = true;
        for (const slot of this.slots) slot.buffer.destroy();
    }
}

/** `GPUBufferUsage.MAP_READ | COPY_DST` (the globals don't exist in Node). */
const READBACK_USAGE = 0x1 | 0x8;

/** A readback over a new pool of {@link LATE_COUNT_POOL_SIZE} buffers on `device`. */
export function createLateCountReadback(device: Pick<GPUDevice, 'createBuffer'>, label: string): LateCountReadback<GPUBuffer> {
    const buffers = Array.from({ length: LATE_COUNT_POOL_SIZE }, (_, index) => device.createBuffer({ label: `${label} ${index}`, size: LATE_COUNT_BYTES, usage: READBACK_USAGE }));
    return new LateCountReadback(buffers);
}
