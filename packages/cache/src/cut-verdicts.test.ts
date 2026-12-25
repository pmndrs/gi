import { afterEach, describe, expect, it, vi } from 'vitest';
import { ScreenCutDetection } from './cut-detection.ts';

// Keep the real queue and takeCut/reset methods. Control when the GPU promise settles.
function queue() {
    vi.stubGlobal('GPUMapMode', { READ: 1 });
    const page = () => {
        let resolve!: () => void;
        let reject!: () => void;
        const mapped = new Promise<void>((yes, no) => {
            resolve = yes;
            reject = no;
        });
        const words = new Uint16Array(4);
        return {
            mapAsync: () => mapped,
            getMappedRange: () => words.buffer,
            unmap: vi.fn(),
            resolve,
            reject,
            words,
        };
    };
    const first = page();
    const next = page();
    const third = page();
    const last = page();
    const free = [last, third, next];
    const state = { current: first, free, frames: 1, count: 1, latestFrame: 0, cutPending: false, epoch: 0, cuts: 0, verdicts: 0, disposed: false };
    const detector: ScreenCutDetection = Object.assign(Object.create(ScreenCutDetection.prototype), state);
    const submit = () => Object.assign(detector, { count: 1, frames: 2 });
    return { first, next, third, last, free, detector, submit };
}

afterEach(() => vi.unstubAllGlobals());

describe('queued camera verdicts', () => {
    it('invalidates once on lost verdicts without inventing a measured cut', async () => {
        const { first, detector, free } = queue();
        expect(detector.takeCut()).toBe(false);
        first.reject();
        await Promise.resolve();
        expect(free).toContain(first);
        expect(detector.takeCut()).toBe(true);
        expect(detector.takeCut()).toBe(false);
        expect(detector.counts.cuts).toBe(0);
    });

    it('ignores a failed page from before a reset', async () => {
        const { first, detector, free } = queue();
        detector.takeCut();
        detector.reset();
        first.reject();
        await Promise.resolve();
        expect(detector.takeCut()).toBe(false);
        expect(free).toContain(first);
    });

    it('retains a late cut without overwriting newer diagnostics', async () => {
        const { first, next, detector, submit } = queue();
        detector.takeCut();
        submit();
        detector.takeCut();
        next.words.set([0, 0x3800, 0, 1]);
        next.resolve();
        await Promise.resolve();
        expect(detector.takeCut()).toBe(false);
        first.words.set([1, 0x3c00, 0, 1]);
        first.resolve();
        await Promise.resolve();
        expect(detector.takeCut()).toBe(true);
        expect(detector.counts).toMatchObject({ cuts: 1, verdicts: 2, lastInconsistentShare: 0.5 });
    });

    it('bounds writes and requests only one reset when 35 submissions outrun the maps', async () => {
        const { first, next, third, last, detector } = queue();
        const writes: number[] = [];
        Object.assign(detector, { detector: { encode: vi.fn(), flag: { gpu: {} } } });
        const encoder = {
            copyTextureToBuffer(_src: unknown, dest: { offset: number }) {
                writes.push(dest.offset);
            },
        } as unknown as GPUCommandEncoder;
        const motion = {} as Parameters<ScreenCutDetection['encode']>[1];
        // The queue already holds frame one. Three pages can be mapped at a
        // time, then the fourth can hold 32 copies before we must invalidate.
        for (let i = 1; i < 35; i++) {
            expect(detector.takeCut()).toBe(false);
            detector.encode(encoder, motion, {});
        }
        expect(writes).toEqual([0, 0, ...Array.from({ length: 32 }, (_, i) => 8 * i)]);
        expect(detector.takeCut()).toBe(true);
        detector.reset();
        first.words.set([1, 0x3c00, 0, 1]);
        third.reject();
        next.resolve();
        first.resolve();
        await Promise.resolve();
        expect(detector.takeCut()).toBe(false);
        expect(detector.counts).toMatchObject({ cuts: 0, verdicts: 0 });
        detector.encode(encoder, motion, {});
        expect(writes.at(-1)).toBe(0);
        expect(detector.takeCut()).toBe(false);
        last.words.set([1, 0x3c00, 0, 1]);
        last.resolve();
        await Promise.resolve();
        expect(detector.takeCut()).toBe(true);
        expect(detector.counts).toMatchObject({ cuts: 1, verdicts: 1 });
        expect(detector.takeCut()).toBe(false);
    });
});
