import { setFlagsFromString } from 'node:v8';
import { runInNewContext } from 'node:vm';
import { describe, expect, it } from 'vitest';
import { onDeviceLost } from './device-loss.ts';

/** A device stand-in with only what `onDeviceLost` reads: `lost`, and a way to lose it. */
function fakeDevice(): { device: GPUDevice; lose(): Promise<void>; reactions(): number } {
    let resolveLost: (info: GPUDeviceLostInfo) => void = () => {};
    const promise = new Promise<GPUDeviceLostInfo>((resolve) => {
        resolveLost = resolve;
    });
    // Counts the reactions added to `lost`, to see that platforms share one.
    let reactions = 0;
    const lost = {
        then<Result>(onLost: (info: GPUDeviceLostInfo) => Result) {
            reactions++;
            return promise.then(onLost);
        },
    };
    return {
        device: { lost } as unknown as GPUDevice,
        lose: async () => {
            resolveLost({ reason: 'unknown', message: 'test' } as GPUDeviceLostInfo);
            await promise;
            // The reactions run in the microtasks after it.
            await new Promise((resolve) => setTimeout(resolve, 0));
        },
        reactions: () => reactions,
    };
}

/** A full collection: V8's `gc`, switched on at runtime for this test file. */
function exposedGc(): () => void {
    setFlagsFromString('--expose-gc');
    return runInNewContext('gc') as () => void;
}

describe('onDeviceLost (pmndrs/gi#252)', () => {
    it('calls each listener once when the device is lost, with one reaction on the device for all of them', async () => {
        const { device, lose, reactions } = fakeDevice();
        const calls: string[] = [];
        onDeviceLost(device, () => calls.push('first'));
        onDeviceLost(device, () => calls.push('second'));
        expect(reactions()).toBe(1);
        expect(calls).toEqual([]);
        await lose();
        expect(calls).toEqual(['first', 'second']);
    });

    it('does not call a listener removed before the loss', async () => {
        const { device, lose } = fakeDevice();
        const calls: string[] = [];
        const stop = onDeviceLost(device, () => calls.push('removed'));
        onDeviceLost(device, () => calls.push('kept'));
        stop();
        await lose();
        expect(calls).toEqual(['kept']);
    });

    it('still calls a listener added after the loss, and not if it is removed first', async () => {
        const { device, lose } = fakeDevice();
        onDeviceLost(device, () => {});
        await lose();
        const calls: string[] = [];
        onDeviceLost(device, () => calls.push('late'));
        const stop = onDeviceLost(device, () => calls.push('late, removed'));
        stop();
        await new Promise((resolve) => setTimeout(resolve, 0));
        expect(calls).toEqual(['late']);
    });

    it('lets a removed listener, and what it captures, be collected while the device lives', async () => {
        const gc = exposedGc();
        const { device } = fakeDevice();
        // The first listener matters most: an earlier version made the device's reaction in the
        // same function, whose shared closure context kept the first listener after its removal.
        const held = ((): WeakRef<object> => {
            const owner = { arrays: new Float32Array(1024) };
            const stop = onDeviceLost(device, () => owner.arrays.fill(0));
            stop();
            return new WeakRef(owner);
        })();
        await new Promise((resolve) => setTimeout(resolve, 0));
        gc();
        expect(held.deref()).toBeUndefined();
        // The device itself is still here: the release did not come from losing it.
        expect(device.lost).toBeDefined();
    });
});
