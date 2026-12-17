/**
 * Named sets of Split RC settings a host spreads into the technique's
 * settings, over the defaults:
 *
 * ```ts
 * const splitRc = gi.addTechnique(new SplitRcTechnique({ ...SPLIT_RC_LOW_MEMORY }));
 * ```
 *
 * A preset changes only the settings it names; every other setting keeps its
 * default, and a host can still override any field after the spread. The
 * defaults themselves are unchanged by a preset (DECISIONS 2026-12-09).
 */

import type { SplitRcProbeStats } from './probes.ts';
import type { SplitRcTechniqueSettings } from './technique.ts';

/** The settings the low-memory preset sets. */
export type SplitRcLowMemoryPreset = Readonly<Required<Pick<SplitRcTechniqueSettings, 'spacing' | 'maxProbes' | 'lightStorage' | 'rayStride'>>>;

/**
 * Split RC for a device with little memory to spare (pmndrs/gi#148, Dennis's
 * yes on 2026-12-09): 52 MiB for a 1280 × 720 picture, where the defaults
 * hold 228 MiB at the same one ray per 4 × 4 pixels (284 MiB at the
 * technique's default of a ray a pixel).
 *
 * Why these four, from #148's measurements on the M5 Pro
 * (`bench/results/split-rc-low-end.csv`, rows `148/coarser/` and `148/memory/`):
 * - `maxProbes: 8192`, a quarter of the default 32,768. Everything but the
 *   rays scales with it: the history, the largest part, goes from 157 to
 *   39 MiB, so it is one binding even on a device with WebGPU's default
 *   limits (128 MiB a binding).
 * - `spacing: 0.125`, twice the default 6.25 cm. A quarter of the probes at
 *   the default spacing runs out: 8,192 probes at 6.25 cm left 9% of Sponza's
 *   and Bistro's pixels black. At 12.5 cm the first views of both are lit
 *   as with the defaults (99.99% and 99.27% of pixels). What it costs is
 *   detail: the 64-frame mean picture is 6.7% (Sponza) and 7.5% (Bistro's
 *   dining room) apart from the defaults' a pixel on average, softer in
 *   corners and small shadows, while its overall mean stays within +0.4% and
 *   +1.2%. On Sponza the first cascade is full at that view (8,190 of 8,192
 *   probes, 371 cells without one), so a busier view can lose pixels.
 *   Measured again on 2026-12-09 (rows `148/low-memory-preset/`): Bistro's
 *   street needs more than the preset holds (8,192 probes alive, about 1,100
 *   cells without one; the defaults are full there too) and reads 7% darker
 *   than the defaults. Against the path tracer the preset's bias is within
 *   1.5 points of the defaults' on 8 of 15 views, 2 to 3.5 points off on
 *   four, and 6 to 7 points off on Bistro's two street views (darker) and
 *   Cornell's panel-lit front (closer to the answer); its worst 8 × 8 blocks
 *   are worse (p95 block error up by up to 0.46 of the light). Split RC's
 *   GPU time falls by 13 to 22% (Sponza 8.9 to 7.7 ms): the history, merge
 *   and shading passes shrink with the probes; the trace does not.
 * - `lightStorage: 'float16'`: the merged light and the irradiance maps in
 *   16-bit floats, 15 to 8 MiB at this probe count. As accurate as 32 bits on
 *   nine views (DECISIONS 2026-12-08); light above 65,504 clamps there, which
 *   only a scene in physical light units reaches.
 * - `rayStride: 4`, one ray per 4 × 4 pixels: what the viewer runs by
 *   default (DECISIONS 2026-11-30) and what the measurements above used. The
 *   technique's own default is 1, a ray a pixel, whose rays alone would take
 *   60 MiB at 1280 × 720 (3.9 MiB at 4 × 4), more than the rest of this
 *   preset.
 *
 * The second bounce stays on and the history keeps its defaults.
 */
export const SPLIT_RC_LOW_MEMORY: SplitRcLowMemoryPreset = Object.freeze({
    spacing: 0.125,
    maxProbes: 8192,
    lightStorage: 'float16',
    rayStride: 4,
});

/** Budgeted two-bounce settings. The GPU adjusts the level bias as the pool fills. */
export const SPLIT_RC_REALTIME = Object.freeze({
    spacing: 0.125,
    maxProbes: 16384,
    adaptiveLevels: true,
    lightStorage: 'float16',
    maxRayLanes: 140000,
    changeKeptRays: 0.25,
    motionKeptRays: 4,
} as const satisfies SplitRcTechniqueSettings);

/** Plan the next allocation from a representative camera path before prepare().
 * Preserve capacity when the GPU already had to coarsen its sampling. */
export function splitRcProbeBudget(samples: readonly SplitRcProbeStats[], ceiling = 32768) {
    if (!Number.isInteger(ceiling) || ceiling < 64 || ceiling > 2 ** 22) throw new RangeError('Invalid Split RC probe ceiling');
    if (!samples.length) return Math.min(ceiling, SPLIT_RC_REALTIME.maxProbes);
    let demand = 64;
    for (const { cascades, levelBias } of samples) {
        if (levelBias > 0) demand = Math.max(demand, cascades[0].capacity);
        cascades.forEach(({ probes, unassigned, refusedRequests }, i) => {
            const need = (probes + unassigned + refusedRequests) * 1.25;
            if (need > 64) demand = Math.max(demand, i === 0 ? need : (need * 3 ** i) / 1.25);
        });
    }
    return Math.min(ceiling, 2 ** Math.ceil(Math.log2(demand)));
}
