/**
 * The trim policy for buffers grown by doubling (#21), and the range
 * allocator's shrink that the vertex buffer's trim uses.
 */

import { describe, expect, it } from 'vitest';
import { BUFFER_TRIM, SettleCounter, trimmedCapacity } from './buffer-trim.ts';
import { RangeAllocator } from './range-allocator.ts';

describe('trimmedCapacity: when a buffer gives its room back, and how much it keeps', () => {
    it('trims a buffer a doubling left about half full, keeping 1/8 of the data as headroom', () => {
        // 1,000 units of data in a buffer doubled to 2,000.
        expect(trimmedCapacity(2000, 1000, 0)).toBe(1125);
    });

    it('leaves a buffer the data fills to 3/4 or more', () => {
        expect(trimmedCapacity(1000, 750, 0)).toBeNull();
        expect(trimmedCapacity(1000, 1000, 0)).toBeNull();
        expect(trimmedCapacity(1000, 749, 0)).toBe(Math.ceil(749 * 1.125));
    });

    it('never trims under the starting size', () => {
        expect(trimmedCapacity(4096, 100, 1024)).toBe(1024);
        // Already at the floor: nothing to give.
        expect(trimmedCapacity(1024, 100, 1024)).toBeNull();
    });

    it('has a band: a trimmed buffer is not trimmed again, and only grows after 1/8 more data', () => {
        for (const data of [7, 1000, 123_457, 22_000_000]) {
            const doubled = data * 2;
            const trimmed = trimmedCapacity(doubled, data, 0);
            expect(trimmed).not.toBeNull();
            // Straight after a trim the same data asks for no second trim...
            expect(trimmedCapacity(trimmed!, data, 0)).toBeNull();
            // ...and the room it kept holds 1/8 more data (rounded down) before a growth.
            expect(trimmed! - data).toBeGreaterThanOrEqual(Math.floor(data * BUFFER_TRIM.headroom));
        }
    });
});

describe('SettleCounter', () => {
    it('settles after settledFrames quiet frames, and a change starts the count again', () => {
        const counter = new SettleCounter();
        counter.frame(true);
        for (let frame = 1; frame < BUFFER_TRIM.settledFrames; frame++) counter.frame(false);
        expect(counter.settled).toBe(false);
        counter.frame(false);
        expect(counter.settled).toBe(true);
        counter.frame(true);
        expect(counter.settled).toBe(false);
    });
});

describe('RangeAllocator.shrink', () => {
    it('gives back free space at the end without moving any range', () => {
        const allocator = new RangeAllocator(100);
        expect(allocator.allocate(30)).toBe(0);
        expect(allocator.allocate(20)).toBe(30);
        allocator.release(0, 30);
        expect(allocator.highWaterMark).toBe(50);
        allocator.shrink(60);
        expect(allocator.capacity).toBe(60);
        expect(allocator.used).toBe(20);
        // The hole at the front and the 10 units left at the end are still free; nothing past 60 is.
        expect(allocator.allocate(30)).toBe(0);
        expect(allocator.allocate(10)).toBe(50);
        expect(allocator.allocate(1)).toBeNull();
    });

    it('can shrink to exactly the high-water mark, and grow again afterwards', () => {
        const allocator = new RangeAllocator(64);
        allocator.allocate(40);
        allocator.shrink(40);
        expect(allocator.capacity).toBe(40);
        expect(allocator.allocate(1)).toBeNull();
        allocator.grow(48);
        expect(allocator.allocate(8)).toBe(40);
    });

    it('refuses to cut a range in use, or to grow', () => {
        const allocator = new RangeAllocator(100);
        allocator.allocate(10);
        allocator.allocate(10);
        allocator.release(0, 10);
        expect(() => allocator.shrink(19)).toThrow(RangeError);
        expect(() => allocator.shrink(101)).toThrow(RangeError);
        expect(allocator.capacity).toBe(100);
    });
});
