/**
 * The low-memory preset (pmndrs/gi#148): that it is a valid set of settings,
 * that the technique takes it, and what memory the solver holds with it,
 * counted on a fake device in Node from the buffers it makes. Whether it
 * runs on a device with WebGPU's default limits is checked with the other
 * limits in `packages/gi/test/storage-buffers.test.ts`.
 */

import { createInventoryGpu } from '@pmndrs/gi-core/platform/testing/storage-inventory';
import { describe, expect, it } from 'vitest';
import { SPLIT_RC_LOW_MEMORY as FROM_INDEX } from './index.ts';
import { splitRcProbeBudget, SPLIT_RC_LOW_MEMORY } from './presets.ts';
import { rayGrid } from './ray-grid.ts';
import { DEFAULT_SPLIT_RC_SETTINGS } from './settings.ts';
import { SplitRadianceCascades, splitRcLargestBufferBytes, splitRcSettingsOf, type SplitRcOptions } from './solver.ts';
import { SplitRcTechnique } from './technique.ts';
import { laneBytes } from './transport.ts';
import { RAY_BYTES } from './wgsl/rays.ts';

const MIB = 2 ** 20;

/** The screen #148 measured the preset at: the viewer's 1280 × 720. */
const WIDTH = 1280;
const HEIGHT = 720;

/** The preset's memory at 1280 × 720 as #148 measured it on the M5 Pro (`148/coarser/.../memory/total_mib`, Sponza). */
const MEASURED_TOTAL_MIB = 52.214;
/** The count here matches the measured figure to its three decimals; 0.1 MiB leaves room for a few small buffers to change. */
const MEASURED_TOLERANCE_MIB = 0.1;
/**
 * What the preset promises to stay under at 1280 × 720, rays included: a
 * quarter of the defaults' 228 MiB, with room for a few more rays (the
 * measured 52 MiB holds 3.9 MiB of them).
 */
const BUDGET_MIB = 64;

/**
 * The solver's bytes at `WIDTH` × `HEIGHT`, as `SplitRadianceCascades.memory`
 * counts them after a frame: every buffer made at `create` (from the fake
 * device), plus the rays' two buffers that follow the screen, worked out as
 * `SplitRcRays` sizes them, since the fake device runs no frame.
 */
async function memoryAtScreen(options: SplitRcOptions): Promise<{ total: number; history: number; merged: number; irradiance: number }> {
    const { device } = createInventoryGpu();
    const solver = await SplitRadianceCascades.create(device, options);
    try {
        const memory = solver.memory;
        const lanes = rayGrid(WIDTH, HEIGHT, options.rayStride ?? 1).lanes;
        // The fused kernel keeps each ray in its lane's record; the separate passes have a ray buffer beside the lanes.
        const perLane = options.fusedTrace ? laneBytes('in-lanes') : laneBytes('own-buffer') + RAY_BYTES;
        return { total: memory.total + lanes * perLane, history: memory.history, merged: memory.merged, irradiance: memory.irradiance };
    } finally {
        solver.dispose();
    }
}

describe('SPLIT_RC_LOW_MEMORY', () => {
    it("is #148's measured candidate: 12.5 cm, 8,192 probes, 16-bit light, one ray per 4 × 4 pixels", () => {
        expect(SPLIT_RC_LOW_MEMORY).toEqual({ spacing: 0.125, maxProbes: 8192, lightStorage: 'float16', rayStride: 4 });
        expect(Object.isFrozen(SPLIT_RC_LOW_MEMORY)).toBe(true);
        // Exported through the package's entry, which `@pmndrs/gi/radiance-cascades` re-exports whole.
        expect(FROM_INDEX).toBe(SPLIT_RC_LOW_MEMORY);
    });

    it('resolves: the solver accepts it, and every setting it leaves out keeps its default', () => {
        const settings = splitRcSettingsOf({ ...SPLIT_RC_LOW_MEMORY });
        expect(settings).toEqual({ ...DEFAULT_SPLIT_RC_SETTINGS, spacing: 0.125, maxProbes: 8192 });
        // The technique keeps its own defaults beside it: the second bounce and the response to changes.
        const technique = new SplitRcTechnique({ ...SPLIT_RC_LOW_MEMORY });
        expect(technique.settings).toMatchObject({ ...SPLIT_RC_LOW_MEMORY, secondBounce: true, changeKeptRays: 1 });
        // A host can still override a field after the spread.
        expect(new SplitRcTechnique({ ...SPLIT_RC_LOW_MEMORY, maxProbes: 16384 }).settings.maxProbes).toBe(16384);
    });

    it(`holds ${MEASURED_TOTAL_MIB} MiB at ${WIDTH} × ${HEIGHT} as measured, under ${BUDGET_MIB} MiB, on either trace path`, async () => {
        for (const fusedTrace of [true, false]) {
            const preset = await memoryAtScreen({ ...SPLIT_RC_LOW_MEMORY, secondBounce: true, fusedTrace });
            const what = fusedTrace ? 'fused' : 'separate passes';
            expect(preset.total / MIB, what).toBeLessThan(BUDGET_MIB);
            // The two paths hold the same bytes: the fused lane record is the separate passes' lane and ray together.
            expect(Math.abs(preset.total / MIB - MEASURED_TOTAL_MIB), what).toBeLessThan(MEASURED_TOLERANCE_MIB);
            // The history at a quarter of the probes, the light buffers at an eighth (a quarter, then half again for 16 bits).
            expect(preset.history / MIB).toBeCloseTo(39.29, 2);
            expect((preset.merged + preset.irradiance) / MIB).toBeCloseTo(7.68, 2);
        }
    });

    it("is under a quarter of the defaults at the viewer's stride, and its rays would be most of it at the technique's default stride", async () => {
        const preset = await memoryAtScreen({ ...SPLIT_RC_LOW_MEMORY, secondBounce: true, fusedTrace: true });
        // The defaults as #148 measured them beside it: the viewer's stride of 4, 228 MiB.
        const defaults = await memoryAtScreen({ rayStride: SPLIT_RC_LOW_MEMORY.rayStride, secondBounce: true, fusedTrace: true });
        expect(defaults.total / MIB).toBeCloseTo(228.27, 1);
        expect(preset.total).toBeLessThan(defaults.total / 4);
        // Why the preset sets the stride: at one ray a pixel the screen's rays are 60 MiB where they are 3.9 at 4 × 4,
        // and the total doubles to 108 MiB.
        const strideOne = await memoryAtScreen({ ...SPLIT_RC_LOW_MEMORY, rayStride: 1, secondBounce: true, fusedTrace: true });
        expect(strideOne.total / MIB).toBeCloseTo(108.24, 1);
    });

    it('needs no buffer over 64 MiB: every one fits a single binding on a device with default limits', () => {
        expect(splitRcLargestBufferBytes({ ...SPLIT_RC_LOW_MEMORY }) / MIB).toBeLessThan(64);
    });
});

describe('screen lane limit', () => {
    it('honors the stride floor and a hard lane ceiling at odd sizes', () => {
        expect(rayGrid(1280, 720, 1, 140000).stride).toBe(3);
        expect(rayGrid(1920, 1080, 1, 140000).stride).toBe(4);
        expect(rayGrid(1920, 1080, 6, 140000).stride).toBe(6);
        for (const [w, h] of [
            [1921, 1081],
            [1, 8192],
            [4, 3],
        ]) {
            for (const limit of [1, 63, 1019, 140000]) {
                const { stride, lanes } = rayGrid(w, h, 1, limit);
                expect(lanes).toBeLessThanOrEqual(limit);
                if (stride > 1) expect(rayGrid(w, h, stride - 1).lanes).toBeGreaterThan(limit);
            }
        }
        expect(() => rayGrid(100, 100, 1, -1)).toThrow();
        expect(() => rayGrid(100, 100, 1, 12.5)).toThrow();
    });
    it('coarsens immediately but waits for headroom before reversing a small resize', () => {
        expect(rayGrid(101, 100, 1, 10000, 1).stride).toBe(2);
        expect(rayGrid(100, 100, 1, 10000, 2).stride).toBe(2);
        expect(rayGrid(95, 100, 1, 10000, 2).stride).toBe(1);
    });
});

it('uses the busiest sampled view, limits allocations and keeps room for missing cells', () => {
    const sample = (probes: number, unassigned = 0) => ({
        frame: 1,
        levelBias: 0,
        surfaceLight: null,
        cascades: [{ probes, unassigned, capacity: 8192, refusedRequests: 0, born: 0 }],
    });
    expect(splitRcProbeBudget([sample(3000), sample(6000, 1000)])).toBe(16384);
    expect(splitRcProbeBudget([sample(8192, 12000)], 16384)).toBe(16384);
    expect(splitRcProbeBudget([{ ...sample(256), levelBias: 1 }])).toBe(8192);
});
