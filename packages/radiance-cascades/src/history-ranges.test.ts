/**
 * How the history's one buffer is bound on a device (pmndrs/gi#62), checked
 * without a GPU: whole where a binding holds it, as two ranges where it does
 * not, and refused with the limit's name where even half is too much. The GPU
 * checks, on real devices made with default limits, are `rc-split-deposit`,
 * `rc-split-merge` and `rc-split-technique`; the bindings every pass makes are
 * counted in `packages/gi/test/storage-buffers.test.ts`.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import { describe, expect, it } from 'vitest';
import { binSumsBytes, binSumsRanges, binSumsSmallestBindingBytes } from './deposits.ts';
import { splitRcLayout } from './layout.ts';
import { resolveSplitRcSettings } from './settings.ts';
import { BIN_SUMS_BYTES } from './wgsl/deposits.ts';

/** What a WebGPU device made with default limits binds of a storage buffer at once. */
const DEFAULT_BINDING_BYTES = 128 * 1024 * 1024;
/** What every device we know asks a binding's offset to be a multiple of (`minStorageBufferOffsetAlignment`). */
const OFFSET_ALIGNMENT = 256;

/** The paper's default settings: 32,768 first-cascade probes, a history of 157 MiB. */
const paperLayout = splitRcLayout(resolveSplitRcSettings());
const paperBytes = binSumsBytes(paperLayout);

/** Runs `call` and returns the `GILimitError` it throws; fails if it throws anything else or nothing. */
function limitErrorOf(call: () => unknown): GILimitError {
    let thrown: unknown = null;
    try {
        call();
    } catch (error) {
        thrown = error;
    }
    expect(thrown).toBeInstanceOf(GILimitError);
    return thrown as GILimitError;
}

describe('how the history is bound (binSumsRanges)', () => {
    it('is one binding where the device binds the whole buffer', () => {
        expect(binSumsRanges(paperLayout, paperBytes)).toEqual({ cutBin: null, largestBindingBytes: paperBytes });
        expect(binSumsRanges(paperLayout, paperBytes * 2)).toEqual({ cutBin: null, largestBindingBytes: paperBytes });
    });

    it('is two ranges on a device with default limits, cut where a binding may start', () => {
        expect(paperBytes).toBeGreaterThan(DEFAULT_BINDING_BYTES);
        const { cutBin, largestBindingBytes } = binSumsRanges(paperLayout, DEFAULT_BINDING_BYTES);
        expect(cutBin).not.toBeNull();
        const cutByte = cutBin! * BIN_SUMS_BYTES;
        // The second range's offset must be one a device accepts.
        expect(cutByte % OFFSET_ALIGNMENT).toBe(0);
        // The two ranges cover the buffer, and each is under the limit.
        const ranges = [cutByte, paperBytes - cutByte];
        expect(ranges[0]).toBeGreaterThan(0);
        expect(ranges[1]).toBeGreaterThan(0);
        expect(Math.max(...ranges)).toBeLessThanOrEqual(DEFAULT_BINDING_BYTES);
        expect(largestBindingBytes).toBe(Math.max(...ranges));
        // What the technique declares as the binding it needs is the larger range.
        expect(binSumsSmallestBindingBytes(paperLayout)).toBe(largestBindingBytes);
    });

    it('runs on a binding of exactly the larger range, and refuses one byte less by the limit\'s name', () => {
        const smallest = binSumsSmallestBindingBytes(paperLayout);
        expect(binSumsRanges(paperLayout, smallest).largestBindingBytes).toBe(smallest);
        const error = limitErrorOf(() => binSumsRanges(paperLayout, smallest - 1));
        expect(error.limit).toBe('maxStorageBufferBindingSize');
        expect(error.needed).toBe(smallest);
        expect(error.available).toBe(smallest - 1);
    });

    it('cuts at an offset a device accepts for every size of history, from the smallest settings to the paper\'s', () => {
        // 64 probes is the fewest the settings take; one cascade of them is the smallest history there is.
        for (const maxProbes of [64, 1000, 4096, 32768]) {
            for (const cascades of [1, 2, 3, 4]) {
                const layout = splitRcLayout(resolveSplitRcSettings({ maxProbes, cascades }));
                const bytes = binSumsBytes(layout);
                // A device that binds only the smallest binding the technique declares: the history must be cut.
                const { cutBin, largestBindingBytes } = binSumsRanges(layout, binSumsSmallestBindingBytes(layout));
                const what = `${maxProbes} probes, ${cascades} cascades`;
                expect(cutBin, what).not.toBeNull();
                const cutByte = cutBin! * BIN_SUMS_BYTES;
                expect(cutByte % OFFSET_ALIGNMENT, what).toBe(0);
                expect(cutByte, what).toBeGreaterThan(0);
                expect(cutByte, what).toBeLessThan(bytes);
                expect(largestBindingBytes, what).toBe(Math.max(cutByte, bytes - cutByte));
            }
        }
    });
});
