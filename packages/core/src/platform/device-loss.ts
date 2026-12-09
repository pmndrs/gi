/**
 * Listening for a device's loss without the device keeping the listener alive
 * (pmndrs/gi#252).
 *
 * `device.lost` is a promise, and a promise can't drop a reaction: whatever a
 * `device.lost.then(callback)` callback captures stays reachable from the
 * device until the device is lost. The platform's own callback captured the
 * platform, so a host that disposed a platform and made the next one on the
 * same device (a scene switch) kept every old platform, with its scene copy's
 * arrays and its trees, for as long as the device lived. A heap snapshot
 * showed that path: GPUDevice, its `lost` promise, the reaction, the
 * closure's context, the platform.
 *
 * So each device gets one reaction of its own, made the first time anyone
 * listens, and that reaction calls whichever listeners are registered when the
 * loss comes. A listener can be removed (the platform's `dispose`), and then
 * nothing the device holds leads to it. What stays per device is one closure
 * and an empty set, however many platforms come and go.
 */

interface DeviceLossWatch {
    /** The device's `lost` promise has resolved: a listener added from now on is called at once (in a microtask). */
    lost: boolean;
    readonly listeners: Set<() => void>;
}

/** Keyed by the device, so the watch goes when the device does. */
const watches = new WeakMap<GPUDevice, DeviceLossWatch>();

/**
 * The device's one reaction. A function of its own, and not a block inside
 * `onDeviceLost`: V8 keeps all of a function's captured variables in one
 * context, which every closure made in that function points to. Made there,
 * this reaction's context led to the first `listener` (captured by the
 * already-lost branch's closure), and the device kept the first platform
 * alive again. Here it can reach only the watch.
 */
function watchDevice(device: GPUDevice): DeviceLossWatch {
    const watch: DeviceLossWatch = { lost: false, listeners: new Set() };
    void device.lost.then(() => {
        watch.lost = true;
        // A copy: a listener may remove itself or another while they run.
        const listeners = [...watch.listeners];
        // Cleared first, so the watch holds nothing once the loss has been told.
        watch.listeners.clear();
        for (const each of listeners) each();
    });
    watches.set(device, watch);
    return watch;
}

/**
 * Calls `listener` once when `device` is lost, unless the returned function
 * was called first. The listener runs in a microtask after `device.lost`
 * resolves, as a `device.lost.then(listener)` would; on a device already lost
 * it still runs, in a microtask.
 */
export function onDeviceLost(device: GPUDevice, listener: () => void): () => void {
    const watch = watches.get(device) ?? watchDevice(device);
    if (watch.lost) {
        // Too late for the shared reaction: resolved promises run a new reaction at once and keep nothing.
        let removed = false;
        void device.lost.then(() => {
            if (!removed) listener();
        });
        return () => {
            removed = true;
        };
    }
    const listeners = watch.listeners;
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}
