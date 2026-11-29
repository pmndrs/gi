/**
 * Timing Split RC's passes on the GPU.
 *
 * Every pass of the solver can be timed by the platform's timer (its
 * `GpuTimerScope`): the host gives one to `encode`, each stage begins its
 * passes through {@link beginPass}, and the timer reports the time between
 * each pass's start and end under the pass's name. Without a timer the passes
 * are the same passes, untimed.
 */

import type { GpuTimerScope } from '@pmndrs/gi-core/platform/contract/timing';

export type { GpuTimerScope };

/** What every one of the solver's pass names starts with, as the platform names a technique's passes. */
export const SPLIT_RC_TIMER_PREFIX = 'split-rc/';

/** Begins a compute pass that the timer, if there is one, times under `name`. */
export function beginPass(encoder: GPUCommandEncoder, label: string, timer: GpuTimerScope | undefined, name: string): GPUComputePassEncoder {
    return encoder.beginComputePass({ label, timestampWrites: timer?.computePass(name) });
}

/** A timer that puts `prefix` before every name it is given, so one stage's passes can be told from another's. */
export function prefixedTimer(timer: GpuTimerScope | undefined, prefix: string): GpuTimerScope | undefined {
    if (!timer) return undefined;
    return { computePass: (name) => timer.computePass(prefix + name) };
}
