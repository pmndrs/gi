import { describe, expect, it } from 'vitest';
import { LATE_COUNT_POOL_SIZE, LateCountReadback, type LateCountBuffer } from './late-count-readback.ts';

/** A readback buffer whose map resolves (or fails) when the test says, holding the GPU's count at the copy. */
interface FakeBuffer extends LateCountBuffer {
    value: number;
    maps: number;
    destroyed: boolean;
    resolve(): Promise<void>;
    reject(): Promise<void>;
}

/** Lets the map's `then` callbacks run. */
async function settle(): Promise<void> {
    await Promise.resolve();
    await Promise.resolve();
}

function fakeBuffer(): FakeBuffer {
    let pending: { resolve: () => void; reject: (error: Error) => void } | null = null;
    const buffer: FakeBuffer = {
        value: 0,
        maps: 0,
        destroyed: false,
        mapAsync: () => {
            buffer.maps++;
            return new Promise<void>((resolve, reject) => {
                pending = { resolve, reject };
            });
        },
        getMappedRange: () => new Uint32Array([buffer.value]).buffer,
        unmap: () => {},
        destroy: () => {
            buffer.destroyed = true;
        },
        resolve: async () => {
            pending?.resolve();
            pending = null;
            await settle();
        },
        reject: async () => {
            pending?.reject(new Error('destroyed'));
            pending = null;
            await settle();
        },
    };
    return buffer;
}

describe("a world cache's late count readback (EX.2)", () => {
    it('reads the count of the frame that copied it, once the next frame has mapped it', async () => {
        const [a, b] = [fakeBuffer(), fakeBuffer()];
        const readback = new LateCountReadback([a, b]);
        expect(readback.latest).toBeNull();
        expect(readback.claim(7)).toBe(a);
        a.value = 1234;
        // Not mapped until the next frame's poll: the frame that copied may not be submitted yet.
        expect(a.maps).toBe(0);
        readback.poll();
        readback.poll(); // mapping already: no second map
        expect(a.maps).toBe(1);
        expect(readback.latest).toBeNull();
        await a.resolve();
        expect(readback.latest).toEqual({ value: 1234, frame: 7 });
    });

    it('maps nothing on frames that took no copy (the count not asked for: no readback)', () => {
        const buffers = Array.from({ length: LATE_COUNT_POOL_SIZE }, fakeBuffer);
        const readback = new LateCountReadback(buffers);
        for (let frame = 0; frame < 8; frame++) readback.poll();
        expect(buffers.map((buffer) => buffer.maps)).toEqual(buffers.map(() => 0));
        expect(readback.latest).toBeNull();
    });

    it('takes no copy while every buffer is in flight, and never waits for one', () => {
        const buffers = Array.from({ length: LATE_COUNT_POOL_SIZE }, fakeBuffer);
        const readback = new LateCountReadback(buffers);
        for (let frame = 0; frame < LATE_COUNT_POOL_SIZE; frame++) {
            readback.poll();
            expect(readback.claim(frame)).toBe(buffers[frame]);
        }
        readback.poll();
        expect(readback.claim(LATE_COUNT_POOL_SIZE)).toBeNull();
    });

    it('frees a buffer when its map lands, for a later frame to copy into', async () => {
        const a = fakeBuffer();
        const readback = new LateCountReadback([a]);
        readback.claim(1);
        readback.poll();
        expect(readback.claim(2)).toBeNull();
        await a.resolve();
        expect(readback.claim(3)).toBe(a);
    });

    it('keeps the newest frame when an older map lands after a newer one', async () => {
        const [a, b] = [fakeBuffer(), fakeBuffer()];
        const readback = new LateCountReadback([a, b]);
        readback.claim(10);
        a.value = 100;
        readback.poll();
        readback.claim(11);
        b.value = 110;
        readback.poll();
        await b.resolve();
        expect(readback.latest).toEqual({ value: 110, frame: 11 });
        await a.resolve();
        expect(readback.latest).toEqual({ value: 110, frame: 11 });
    });

    it('drops a buffer whose map fails, and reads nothing after dispose', async () => {
        const [a, b] = [fakeBuffer(), fakeBuffer()];
        const readback = new LateCountReadback([a, b]);
        readback.claim(1);
        readback.poll();
        await a.reject();
        // The failed buffer takes no more copies; the other still does.
        expect(readback.claim(2)).toBe(b);
        readback.poll();
        readback.dispose();
        expect(a.destroyed && b.destroyed).toBe(true);
        b.value = 5;
        await b.resolve();
        expect(readback.latest).toBeNull();
        expect(readback.claim(3)).toBeNull();
    });
});
