import { describe, expect, it } from 'vitest';
import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import {
    checkFieldLimits,
    decodeIrradiance10Bit,
    distanceFormatFor,
    encodeIrradiance10Bit,
    fieldBytes,
    fieldLayout,
    IRRADIANCE_10BIT_RANGE,
    IRRADIANCE_10BIT_STEPS,
    IRRADIANCE_ENCODING_GAMMA,
    irradianceFormatFor,
    irradianceRangeOf,
    PRIORITY_BUCKET_OFFSET,
    PRIORITY_BUCKETS,
    PROBE_HISTORY_BYTES,
    PROBE_HISTORY_WORD,
    PROBE_HISTORY_WORDS,
    scratchLayout,
    UNIFORM_BYTES,
    UNIFORM_WORD,
} from './layout.ts';
import { borderSource, octDecode, octEncode, texelDirection } from './octahedral.ts';
import { frameRayRotation, quaternionToMatrix, seededRandom, uniformRandomQuaternion } from './ray-rotation.ts';
import { blendedRaysPerProbe, blendSettings, CHANGE_RULE_OFF, clockStep, DEFAULT_DDGI_SETTINGS, FIXED_RAYS, MAX_CLOCK_STEP_SECONDS, distanceClamp, effectiveMaxRayDistance, effectiveRaysPerProbe, probeGrid, resolveBias, RTXGI_BACK_FACE_RAY_THRESHOLD, setAsideRays, UNBOUNDED_RAY_DISTANCE, withDefaults } from './settings.ts';
import { cameraWeight, frustumPlanes } from './camera.ts';
import { priorityBucket, priorityCount, scheduleOnCpu, scrambleStride } from './schedule.ts';
import { scheduleKernelWgsl } from './wgsl/schedule.ts';
import { markKernelWgsl } from './wgsl/mark.ts';
import { DDGI_SAMPLE_WGSL } from './wgsl/sample.ts';
import { blendKernelWgsl, KEY_INDEX_BITS } from './wgsl/blend.ts';
import { censusKernelWgsl } from './wgsl/census.ts';
import { ddgiCommonWgsl } from './wgsl/common.ts';
import { traceKernelWgsl } from './wgsl/trace.ts';
import { writeKernelWgsl } from './wgsl/write.ts';
import { composeKernelWgsl } from './wgsl/compose.ts';
import { atlasPackingSetting, irradianceStorageSetting } from './ddgi-technique.ts';

const DEFAULT_LIMITS = { maxTextureDimension2D: 8192, maxTextureArrayLayers: 256 };

describe('the probe grid', () => {
    it('has floor(size / spacing) + 1 probes per axis, centred in the box', () => {
        // The furnace room's manifest volume.
        const grid = probeGrid({ center: [2.5, 1.4, 2.0], size: [5.2, 3.0, 4.2], spacing: 0.5 });
        expect(grid.counts).toEqual([11, 7, 9]);
        expect(grid.probeCount).toBe(693);
        expect(grid.origin[0]).toBeCloseTo(0, 12);
        expect(grid.origin[1]).toBeCloseTo(-0.1, 12);
        expect(grid.origin[2]).toBeCloseTo(0, 12);
    });

    it('does not lose a probe to rounding when the size is a whole number of spacings', () => {
        expect(probeGrid({ center: [0, 0, 0], size: [3, 0.3, 0.7], spacing: [0.1, 0.1, 0.1] }).counts).toEqual([31, 4, 8]);
    });

    it('takes a spacing per axis', () => {
        const grid = probeGrid({ center: [0, 0, 0], size: [4, 2, 1], spacing: [1, 0.5, 2] });
        expect(grid.counts).toEqual([5, 5, 1]);
        expect(grid.origin).toEqual([-2, -1, 0]);
    });

    it('refuses a spacing that is not positive', () => {
        expect(() => probeGrid({ center: [0, 0, 0], size: [1, 1, 1], spacing: 0 })).toThrow(/spacing/);
    });
});

describe('settings', () => {
    it('fills defaults from the design', () => {
        const settings = withDefaults({ volume: { center: [0, 0, 0], size: [1, 1, 1], spacing: 1 } });
        expect(settings.raysPerProbe).toBe(256);
        expect(settings.adaptiveHysteresis).toBe(true);
        expect(settings.hysteresis).toBe(0.97);
        expect(settings.hysteresisMaxSamples).toBe(200);
        expect(settings.bounceEnergy).toBe(1);
        expect(settings.maxProbesPerFrame).toBe(4096);
    });

    it('leaves the big-change rule off by default, and on when a threshold is set', () => {
        const settings = withDefaults({ volume: { center: [0, 0, 0], size: [1, 1, 1], spacing: 1 } });
        expect(blendSettings(settings).irradianceChangeThreshold).toBe(CHANGE_RULE_OFF);
        expect(blendSettings({ ...settings, irradianceChangeThreshold: 0.25 }).irradianceChangeThreshold).toBe(0.25);
        expect(blendSettings({ ...settings, irradianceChangeThreshold: Number.NaN }).irradianceChangeThreshold).toBe(CHANGE_RULE_OFF);
    });

    it("gives the kernel RTXGI's back-face threshold as a share, or a negative value for the old black-sample rule", () => {
        const settings = withDefaults({ volume: { center: [0, 0, 0], size: [1, 1, 1], spacing: 1 } });
        expect(blendSettings({ ...settings, backFaceRayThreshold: null }).backFaceRayThreshold).toBeLessThan(0);
        expect(blendSettings({ ...settings, backFaceRayThreshold: RTXGI_BACK_FACE_RAY_THRESHOLD }).backFaceRayThreshold).toBe(0.1);
        expect(blendSettings({ ...settings, backFaceRayThreshold: 0.25 }).backFaceRayThreshold).toBe(0.25);
        // A share: kept to 0..1, and nonsense falls back to RTXGI's default rather than switching the rule off.
        expect(blendSettings({ ...settings, backFaceRayThreshold: 3 }).backFaceRayThreshold).toBe(1);
        expect(blendSettings({ ...settings, backFaceRayThreshold: -0.5 }).backFaceRayThreshold).toBe(0);
        expect(blendSettings({ ...settings, backFaceRayThreshold: Number.NaN }).backFaceRayThreshold).toBe(RTXGI_BACK_FACE_RAY_THRESHOLD);
    });

    it('gives the kernel 1 / tau for the memory time, 0 for never forgetting, and the default for nonsense', () => {
        const settings = withDefaults({ volume: { center: [0, 0, 0], size: [1, 1, 1], spacing: 1 } });
        expect(blendSettings({ ...settings, hysteresisMemorySeconds: 4 }).inverseMemorySeconds).toBe(0.25);
        expect(blendSettings({ ...settings, hysteresisMemorySeconds: Infinity }).inverseMemorySeconds).toBe(0);
        const fallback = 1 / settings.hysteresisMemorySeconds;
        expect(blendSettings({ ...settings, hysteresisMemorySeconds: 0 }).inverseMemorySeconds).toBe(fallback);
        expect(blendSettings({ ...settings, hysteresisMemorySeconds: Number.NaN }).inverseMemorySeconds).toBe(fallback);
        expect(blendSettings({ ...settings, hysteresisMaxSamples: -3 }).maxSamples).toBe(0);
        expect(blendSettings({ ...settings, adaptiveHysteresis: false }).adaptiveHysteresis).toBe(false);
        expect(blendSettings(settings).updatesPerSample).toBe(settings.hysteresisUpdatesPerSample);
        expect(blendSettings({ ...settings, hysteresisUpdatesPerSample: 0 }).updatesPerSample).toBe(1);
        expect(blendSettings({ ...settings, hysteresisUpdatesPerSample: Number.NaN }).updatesPerSample).toBe(settings.hysteresisUpdatesPerSample);
        expect(blendSettings({ ...settings, hysteresisRampUpdates: 16 }).rampUpdates).toBe(16);
        // An endless ramp reaches the kernel as a large finite number.
        const endless = blendSettings({ ...settings, hysteresisRampUpdates: Infinity }).rampUpdates;
        expect(Number.isFinite(endless) && endless >= 1e9).toBe(true);
        // Nonsense falls back to the default, like every other setting.
        expect(blendSettings({ ...settings, hysteresisRampUpdates: Number.NaN }).rampUpdates).toBe(settings.hysteresisRampUpdates);
        expect(blendSettings({ ...settings, hysteresisRampUpdates: -1 }).rampUpdates).toBe(settings.hysteresisRampUpdates);
    });

    it('advances the clock by deltaTime, at most MAX_CLOCK_STEP_SECONDS a frame, never backwards', () => {
        expect(clockStep(1 / 60)).toBeCloseTo(1 / 60, 12);
        expect(clockStep(30)).toBe(MAX_CLOCK_STEP_SECONDS);
        expect(clockStep(0)).toBe(0);
        expect(clockStep(-1)).toBe(0);
        expect(clockStep(Number.NaN)).toBe(0);
    });

    it('keeps raysPerProbe a multiple of 32 between 64 and 512', () => {
        expect(effectiveRaysPerProbe(256)).toBe(256);
        expect(effectiveRaysPerProbe(100)).toBe(96);
        expect(effectiveRaysPerProbe(10)).toBe(64);
        expect(effectiveRaysPerProbe(4000)).toBe(512);
        expect(effectiveRaysPerProbe(Number.NaN)).toBe(256);
    });

    it('sets the 32 fixed rays aside only while relocation or classification is on (DV-07)', () => {
        const defaults = withDefaults({ volume: { center: [0, 0, 0], size: [2, 2, 2], spacing: 1 } });
        expect(setAsideRays(defaults)).toBe(FIXED_RAYS);
        expect(blendedRaysPerProbe(256, defaults)).toBe(256 - FIXED_RAYS);
        expect(setAsideRays({ relocation: true, classification: false })).toBe(FIXED_RAYS);
        expect(setAsideRays({ relocation: false, classification: true })).toBe(FIXED_RAYS);
        expect(setAsideRays({ relocation: false, classification: false })).toBe(0);
        expect(blendedRaysPerProbe(256, { relocation: false, classification: false })).toBe(256);
        expect(blendedRaysPerProbe(64, { relocation: true, classification: true })).toBe(32);
    });

    it('resolves auto biases to 0.1 of the smallest spacing', () => {
        const grid = probeGrid({ center: [0, 0, 0], size: [4, 4, 4], spacing: [1, 0.5, 2] });
        expect(resolveBias('auto', grid, 0.1)).toBeCloseTo(0.05, 12);
        expect(resolveBias(0.3, grid, 0.1)).toBe(0.3);
        expect(resolveBias(-1, grid, 0.1)).toBe(0);
    });

    it('clamps distances at 1.5 cell diagonals and treats Infinity as unbounded rays', () => {
        const grid = probeGrid({ center: [0, 0, 0], size: [1, 1, 1], spacing: 1 });
        expect(distanceClamp(grid)).toBeCloseTo(1.5 * Math.sqrt(3), 12);
        expect(effectiveMaxRayDistance(Infinity)).toBe(UNBOUNDED_RAY_DISTANCE);
        expect(effectiveMaxRayDistance(12)).toBe(12);
        expect(effectiveMaxRayDistance(0)).toBe(UNBOUNDED_RAY_DISTANCE);
    });
});

describe('the atlases', () => {
    const grid = probeGrid({ center: [0, 0, 0], size: [5.5, 5.5, 5.5], spacing: 0.5 });

    it('put one probe row per layer and a bordered tile per probe', () => {
        const layout = fieldLayout(grid, 6, 14, 'rg16float');
        expect(layout.irradiance).toEqual({ width: 96, height: 96, layers: 12, tile: 8 });
        expect(layout.distance).toEqual({ width: 192, height: 192, layers: 12, tile: 16 });
        expect(layout.probeData).toEqual({ width: 12, height: 12, layers: 12, tile: 1 });
    });

    it('use rg16float for distances only with texture-formats-tier1', () => {
        expect(distanceFormatFor(new Set(['texture-formats-tier1']))).toBe('rg16float');
        expect(distanceFormatFor(new Set(['subgroups']))).toBe('rgba16float');
    });

    it('cost twice the distance memory in the fallback format', () => {
        const compact = fieldBytes(fieldLayout(grid, 6, 14, 'rg16float'));
        const fallback = fieldBytes(fieldLayout(grid, 6, 14, 'rgba16float'));
        expect(fallback - compact).toBe(192 * 192 * 12 * 4);
    });

    it('store irradiance in 10 bits (DV-05) only when asked and with texture-formats-tier1, at half the memory', () => {
        expect(irradianceFormatFor('rgba16float', new Set(['texture-formats-tier1']))).toEqual({ format: 'rgba16float', fellBack: false });
        expect(irradianceFormatFor('rgb10a2unorm', new Set(['texture-formats-tier1']))).toEqual({ format: 'rgb10a2unorm', fellBack: false });
        expect(irradianceFormatFor('rgb10a2unorm', new Set(['subgroups']))).toEqual({ format: 'rgba16float', fellBack: true });
        const half = fieldLayout(grid, 6, 14, 'rg16float');
        const tenBit = fieldLayout(grid, 6, 14, 'rg16float', 1, 'rgb10a2unorm');
        expect(half.irradianceFormat).toBe('rgba16float');
        expect(fieldBytes(half) - fieldBytes(tenBit)).toBe(96 * 96 * 12 * 4);
        // With light groups the layers and the composed atlas both halve.
        const groupsHalf = fieldBytes(fieldLayout(grid, 6, 14, 'rg16float', 3));
        const groupsTenBit = fieldBytes(fieldLayout(grid, 6, 14, 'rg16float', 3, 'rgb10a2unorm'));
        expect(groupsHalf - groupsTenBit).toBe((3 + 1) * 96 * 96 * 12 * 4);
        expect(irradianceRangeOf('rgba16float')).toBe(0);
        expect(irradianceRangeOf('rgb10a2unorm')).toBe(IRRADIANCE_10BIT_RANGE);
    });

    it('encode 10-bit irradiance as (E / range)^(1 / 5): 0 at 0, 1 at the range and above, and back', () => {
        expect(encodeIrradiance10Bit(0)).toBe(0);
        expect(encodeIrradiance10Bit(-1)).toBe(0);
        expect(encodeIrradiance10Bit(IRRADIANCE_10BIT_RANGE)).toBe(1);
        expect(encodeIrradiance10Bit(10 * IRRADIANCE_10BIT_RANGE)).toBe(1);
        for (const value of [1e-4, 0.01, 0.5, 1, 7.3, 63]) expect(decodeIrradiance10Bit(encodeIrradiance10Bit(value))).toBeCloseTo(value, 10);
        // One step's size relative to E, at the top of the range and a thousandth of the way down (the layout.ts comment).
        const relativeStep = (value: number): number => decodeIrradiance10Bit(encodeIrradiance10Bit(value) + 1 / IRRADIANCE_10BIT_STEPS) / value - 1;
        expect(relativeStep(IRRADIANCE_10BIT_RANGE * (1 - 1e-9))).toBeLessThan(0.0055);
        expect(relativeStep(IRRADIANCE_10BIT_RANGE / 1000)).toBeLessThan(0.022);
    });

    it('take irradianceStorage as one of its two formats', () => {
        expect(irradianceStorageSetting(undefined)).toBe('rgba16float');
        expect(irradianceStorageSetting('rgb10a2unorm')).toBe('rgb10a2unorm');
        expect(() => irradianceStorageSetting('rgba8unorm')).toThrow(/irradianceStorage must be 'rgba16float' or 'rgb10a2unorm', got "rgba8unorm"/);
    });

    it('take atlasPacking as one of its two packings, a layer per row by default', () => {
        expect(DEFAULT_DDGI_SETTINGS.atlasPacking).toBe('layer-per-row');
        expect(atlasPackingSetting(undefined)).toBe('layer-per-row');
        expect(atlasPackingSetting('tile-pool')).toBe('tile-pool');
        expect(() => atlasPackingSetting('pool')).toThrow(/atlasPacking must be 'layer-per-row' or 'tile-pool', got "pool"/);
    });

    it('throw GILimitError past the default texture limits, naming the limit', () => {
        // 513 probes along x need a 513 x 16 = 8208 texel wide distance atlas.
        const wide = fieldLayout(probeGrid({ center: [0, 0, 0], size: [512, 1, 1], spacing: 1 }), 6, 14, 'rg16float');
        expect(() => checkFieldLimits(wide, DEFAULT_LIMITS)).toThrow(GILimitError);
        try {
            checkFieldLimits(wide, DEFAULT_LIMITS);
        } catch (error) {
            expect((error as GILimitError).limit).toBe('maxTextureDimension2D');
            expect((error as GILimitError).needed).toBe(8208);
        }
        const tall = fieldLayout(probeGrid({ center: [0, 0, 0], size: [1, 256, 1], spacing: 1 }), 6, 14, 'rg16float');
        expect(() => checkFieldLimits(tall, DEFAULT_LIMITS)).toThrow(/maxTextureArrayLayers = 257/);
        const fits = fieldLayout(probeGrid({ center: [0, 0, 0], size: [511, 255, 511], spacing: 1 }), 6, 14, 'rg16float');
        expect(() => checkFieldLimits(fits, DEFAULT_LIMITS)).not.toThrow();
    });

    it('size the scratch slot as the design says (36 x 8 + 196 x 4 + 12 bytes: offset and state, and the tiles-written word since T2.M1)', () => {
        const scratch = scratchLayout(6, 14);
        expect(scratch.strideWords * 4).toBe(36 * 8 + 196 * 4 + 12);
        expect(scratch.distanceOffset).toBe(72);
        expect(scratch.probeDataOffset).toBe(72 + 196);
    });

    it('keep the uniform buffer a whole number of vec4s', () => {
        expect(UNIFORM_BYTES % 16).toBe(0);
    });
});

describe('the octahedral map', () => {
    it('round-trips directions', () => {
        const random = seededRandom(7);
        for (let index = 0; index < 1000; index++) {
            const z = random() * 2 - 1;
            const angle = random() * 2 * Math.PI;
            const radius = Math.sqrt(1 - z * z);
            const direction: [number, number, number] = [radius * Math.cos(angle), radius * Math.sin(angle), z];
            const back = octDecode(octEncode(direction));
            for (let axis = 0; axis < 3; axis++) expect(back[axis]).toBeCloseTo(direction[axis], 9);
        }
    });

    /**
     * A border texel must hold the sphere's neighbour across the seam: the
     * texel it copies and the interior texel next to it must lie at the same
     * angle from the seam point between them (mirror images across the seam),
     * and close to each other. Checked on the sphere, not on the map, so it
     * tests the rule rather than restating it.
     */
    it('fills borders with the octahedral neighbour across the seam', () => {
        const angle = (a: readonly number[], b: readonly number[]): number => Math.acos(Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
        for (const interior of [6, 14]) {
            const square = (tile: number): number => ((tile - 1 + 0.5) / interior) * 2 - 1;
            for (let row = 0; row < interior + 2; row++) {
                for (let column = 0; column < interior + 2; column++) {
                    const isBorder = row === 0 || column === 0 || row === interior + 1 || column === interior + 1;
                    if (!isBorder) continue;
                    const u = square(column);
                    const v = square(row);
                    const seamPoint = octDecode([Math.max(-1, Math.min(1, u)), Math.max(-1, Math.min(1, v))]);
                    const adjacentColumn = Math.min(interior - 1, Math.max(0, column - 1));
                    const adjacentRow = Math.min(interior - 1, Math.max(0, row - 1));
                    const adjacent = texelDirection(adjacentColumn, adjacentRow, interior);
                    const [sourceColumn, sourceRow] = borderSource(column, row, interior);
                    const copied = texelDirection(sourceColumn, sourceRow, interior);
                    expect(angle(seamPoint, copied)).toBeCloseTo(angle(seamPoint, adjacent), 9);
                    // Not the adjacent texel itself (with an even texel count no texel sits on an edge's middle)...
                    expect(sourceColumn !== adjacentColumn || sourceRow !== adjacentRow).toBe(true);
                    // ...but its neighbour on the sphere, not some far texel.
                    expect(angle(copied, adjacent)).toBeLessThan((2.5 * Math.PI) / interior);
                }
            }
        }
    });

    it('copies interior texels unchanged', () => {
        expect(borderSource(3, 4, 6)).toEqual([2, 3]);
    });
});

describe('the update order (the scheduler, schedule.ts)', () => {
    const still = (count: number) => Array.from({ length: count }, () => ({ owed: 0, priority: 0 }));

    it('visits every probe once per pass of the round robin, for many probe counts', () => {
        for (const count of [1, 2, 3, 7, 64, 693, 1728, 1000, 4096]) {
            const schedule = scheduleOnCpu(still(count), count, 0.75, 0, scrambleStride(count));
            expect(schedule.priority).toEqual([]);
            expect(new Set(schedule.roundRobin).size).toBe(count);
        }
    });

    it('uses a coprime stride near 0.618 N', () => {
        const stride = scrambleStride(1728);
        expect(Math.abs(stride / 1728 - 0.618)).toBeLessThan(0.01);
        let a = stride;
        let b = 1728;
        while (b) [a, b] = [b, a % b];
        expect(a).toBe(1);
    });

    it('spreads one frame of updates across the volume, not one slab', () => {
        // 12 x 12 x 12 probes, 144 per frame: a slab order would give one probe row.
        const schedule = scheduleOnCpu(still(1728), 144, 0.75, 0, scrambleStride(1728));
        const rows = new Set(schedule.roundRobin.map((probe) => Math.floor(probe / 144)));
        expect(rows.size).toBe(12);
    });

    it("with nothing owed, walks M1's cursor order and carries on across frames", () => {
        const stride = scrambleStride(10);
        const first = scheduleOnCpu(still(10), 4, 0.75, 0, stride);
        expect(first.roundRobin).toEqual([0, 1, 2, 3].map((index) => (index * stride) % 10));
        const second = scheduleOnCpu(still(10), 4, 0.75, first.cursorProbe, stride);
        expect(second.roundRobin.some((probe) => first.roundRobin.includes(probe))).toBe(false);
        expect(second.cursorProbe).toBe((8 * stride) % 10);
    });

    it('gives owed probes at most the priority share, most urgent first, and fills the rest from the round robin', () => {
        const probes = Array.from({ length: 100 }, (_, index) => ({ owed: index < 40 ? 8 : 0, priority: index < 40 ? 2 ** -(index % 4) : 0 }));
        const schedule = scheduleOnCpu(probes, 20, 0.75, 0, scrambleStride(100));
        expect(schedule.priority.length).toBe(15);
        // The most urgent bucket (priority 1: indices 0, 4, 8, ...) goes first, all 10 of it.
        expect(schedule.priority.slice(0, 10).every((probe) => probe % 4 === 0)).toBe(true);
        expect(schedule.roundRobin.length).toBe(5);
        const listed = [...schedule.priority, ...schedule.roundRobin];
        expect(new Set(listed).size).toBe(20);
        expect(schedule.histogram.reduce((sum, count) => sum + count, 0)).toBe(40);
    });

    it('never lists a probe twice, and the round robin passes the probes the priority share took', () => {
        const count = 50;
        const stride = scrambleStride(count);
        // Every probe owed: the priority share takes 3 of 4, the round robin the rest, none twice.
        const probes = Array.from({ length: count }, () => ({ owed: 1, priority: 1 }));
        const schedule = scheduleOnCpu(probes, count, 0.75, 0, stride);
        expect(new Set([...schedule.priority, ...schedule.roundRobin]).size).toBe(count);
    });

    it('lists no probe waiting for its keys, unless the round robin has nothing else left (T2.4d)', () => {
        const count = 40;
        const stride = scrambleStride(count);
        // Probes 0-29 owe updates and wait for their keys; 30-39 owe nothing.
        const probes = Array.from({ length: count }, (_, index) => ({ owed: index < 30 ? 1 : 0, priority: 1, waiting: index < 30 }));
        const short = scheduleOnCpu(probes, 8, 0.75, 0, stride);
        expect(short.priority).toEqual([]);
        expect(short.roundRobin.every((probe) => probe >= 30)).toBe(true);
        expect(short.roundRobin.length).toBe(8);
        // A list longer than the probes not waiting: those first, then waiting ones, none twice.
        const long = scheduleOnCpu(probes, 16, 0.75, 0, stride);
        expect(long.roundRobin.length).toBe(16);
        expect(new Set(long.roundRobin).size).toBe(16);
        expect(long.roundRobin.slice(0, 10).every((probe) => probe >= 30)).toBe(true);
        expect(long.roundRobin.slice(10).every((probe) => probe < 30)).toBe(true);
    });

    it('passes resting probes over: they take their place in the window but are not listed (DV-02)', () => {
        const count = 100;
        const stride = scrambleStride(count);
        // Every other probe rests; 20 a frame.
        const probes = Array.from({ length: count }, (_, index) => ({ owed: 0, priority: 0, resting: index % 2 === 0 }));
        const schedule = scheduleOnCpu(probes, 20, 0.75, 0, stride);
        expect(schedule.roundRobin.length + schedule.restingPassed.length).toBe(20);
        expect(schedule.roundRobin.every((probe) => probe % 2 === 1)).toBe(true);
        expect(schedule.restingPassed.every((probe) => probe % 2 === 0)).toBe(true);
        // The cursor moves as far as with nothing resting, so a sweep takes as long as before.
        expect(schedule.cursorProbe).toBe(scheduleOnCpu(still(count), 20, 0.75, 0, stride).cursorProbe);
        // A fully resting volume lists nothing, and still sweeps.
        const asleep = scheduleOnCpu(Array.from({ length: count }, () => ({ owed: 0, priority: 0, resting: true })), 20, 0.75, 0, stride);
        expect(asleep.roundRobin).toEqual([]);
        expect(asleep.cursorProbe).toBe(schedule.cursorProbe);
    });

    it('sorts priorities into buckets twice as urgent as the one below', () => {
        expect(priorityBucket(1)).toBe(PRIORITY_BUCKET_OFFSET);
        expect(priorityBucket(2)).toBe(PRIORITY_BUCKET_OFFSET + 1);
        expect(priorityBucket(0.5)).toBe(PRIORITY_BUCKET_OFFSET - 1);
        expect(priorityBucket(1e-30)).toBe(0);
        expect(priorityBucket(0)).toBe(0);
        expect(priorityBucket(1e30)).toBe(PRIORITY_BUCKETS - 1);
    });

    it('keeps the priority share inside the list', () => {
        expect(priorityCount(290, 0.75)).toBe(217);
        expect(priorityCount(1, 0.75)).toBe(0);
        expect(priorityCount(10, 2)).toBe(10);
    });
});

describe('the camera weight (camera.ts)', () => {
    const grid = probeGrid({ center: [0, 0, 0], size: [20, 20, 20], spacing: 1 });
    // Looking down -z from the origin, 90 degrees, near 0.1, far 100 (WebGPU depth 0..1).
    const near = 0.1;
    const far = 100;
    const projection = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, far / (near - far), -1, 0, 0, (near * far) / (near - far), 0];
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const camera = { position: [0, 0, 0] as [number, number, number], view: identity, projection };
    const planes = frustumPlanes(camera);

    it('is 1 at the camera and falls off over 4 spacings', () => {
        expect(cameraWeight([0, 0, -0.001], camera, planes, grid)).toBeCloseTo(1, 5);
        expect(cameraWeight([0, 0, -4], camera, planes, grid)).toBeCloseTo(0.5, 5);
        expect(cameraWeight([0, 0, -12], camera, planes, grid)).toBeCloseTo(0.1, 5);
    });

    it('counts a quarter outside the view, and up to a cell diagonal outside still counts as in view', () => {
        // Behind the camera, 4 m away: 0.5 x 0.25.
        expect(cameraWeight([0, 0, 4], camera, planes, grid)).toBeCloseTo(0.125, 5);
        // Just past the left plane at z = -4 (x = -4 is on it): within the margin.
        expect(cameraWeight([-4.5, 0, -4], camera, planes, grid)).toBeGreaterThan(0.3);
        expect(cameraWeight([-8, 0, -4], camera, planes, grid)).toBeLessThan(0.1);
    });

    it('takes every point as in view for a degenerate camera', () => {
        const flat = frustumPlanes({ view: new Array(16).fill(0), projection: new Array(16).fill(0) });
        expect(flat.every((plane) => plane[3] === 1 && plane[0] === 0)).toBe(true);
    });
});

describe('the ray rotation', () => {
    it('is a proper rotation (orthonormal, determinant 1)', () => {
        for (let frame = 0; frame < 50; frame++) {
            const m = frameRayRotation(frame);
            const column = (index: number): number[] => m.slice(index * 3, index * 3 + 3);
            const dot = (a: number[], b: number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            for (let a = 0; a < 3; a++) {
                for (let b = 0; b < 3; b++) expect(dot(column(a), column(b))).toBeCloseTo(a === b ? 1 : 0, 9);
            }
            const [x, y, z] = [column(0), column(1), column(2)];
            const determinant = dot(x, [y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0]]);
            expect(determinant).toBeCloseTo(1, 9);
        }
    });

    it('differs from frame to frame and repeats for the same frame', () => {
        expect(frameRayRotation(1)).not.toEqual(frameRayRotation(2));
        expect(frameRayRotation(5)).toEqual(frameRayRotation(5));
    });

    it('spreads rotated directions evenly (no preferred axis)', () => {
        // The mean of R * e_z over many uniform rotations tends to 0.
        const random = seededRandom(123);
        const mean = [0, 0, 0];
        const samples = 20000;
        for (let index = 0; index < samples; index++) {
            const m = quaternionToMatrix(uniformRandomQuaternion(random));
            for (let axis = 0; axis < 3; axis++) mean[axis] += m[6 + axis] / samples;
        }
        for (const value of mean) expect(Math.abs(value)).toBeLessThan(0.02);
    });
});

describe('the WGSL', () => {
    const scratch = scratchLayout(6, 14);

    it('keeps the sampling function free of bindings, so engines can wrap it', () => {
        expect(DDGI_SAMPLE_WGSL).not.toMatch(/@group|@binding/);
        expect(DDGI_SAMPLE_WGSL).toMatch(/fn ddgiSampleIrradiance\(/);
        // textureSample (implicit derivatives) is fragment-only; the function must also run in compute.
        expect(DDGI_SAMPLE_WGSL).not.toMatch(/textureSample\(/);
    });

    it('writes the distance format it was built for', () => {
        expect(writeKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, distanceFormat: 'rg16float' })).toMatch(/texture_storage_2d_array<rg16float, write>/);
        expect(writeKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, distanceFormat: 'rgba16float' })).toMatch(/texture_storage_2d_array<rgba16float, write>/);
    });

    it('writes the irradiance format it was built for (DV-05): half floats as they are, 10 bits encoded and rounded stochastically', () => {
        const halfFloats = writeKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, distanceFormat: 'rg16float' });
        expect(writeKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, distanceFormat: 'rg16float', irradianceFormat: 'rgba16float' })).toBe(halfFloats);
        expect(halfFloats).toMatch(/ddgiIrradianceOut: texture_storage_2d_array<rgba16float, write>/);
        expect(halfFloats).toMatch(/vec4f\(rg, blueAndChange\)\);/);
        const tenBit = writeKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, distanceFormat: 'rg16float', irradianceFormat: 'rgb10a2unorm' });
        expect(tenBit).toMatch(/ddgiIrradianceOut: texture_storage_2d_array<rgb10a2unorm, write>/);
        expect(tenBit).toMatch(/ddgiStochasticTenBit\(ddgiEncodeIrradiance\(/);
        const composeHalf = composeKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', irradianceLayers: 2 });
        expect(composeHalf).toMatch(/ddgiComposedOut: texture_storage_2d_array<rgba16float, write>/);
        expect(composeKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', irradianceLayers: 2, irradianceFormat: 'rgb10a2unorm' })).toMatch(/texture_storage_2d_array<rgb10a2unorm, write>[\s\S]*ddgiNearestTenBit\(ddgiEncodeIrradiance\(/);
    });

    it('decodes the 10-bit irradiance by multiplication, which is written for gamma 5', () => {
        // ddgiDecodeIrradiance computes stored^5 as squared * squared * stored.
        expect(IRRADIANCE_ENCODING_GAMMA).toBe(5);
        expect(DDGI_SAMPLE_WGSL).toMatch(/let squared = stored \* stored;\s*return irradianceRange \* squared \* squared \* stored;/);
    });

    it('uses only technique groups (1) for its own bindings', () => {
        const kernels = [
            traceKernelWgsl('layer-per-row'),
            censusKernelWgsl('layer-per-row'),
            blendKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, reduction: 'subgroups' }),
            writeKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, distanceFormat: 'rg16float' }),
        ];
        for (const code of kernels) expect(code.match(/@group\((\d)\)/g)?.every((match: string) => match === '@group(1)')).toBe(true);
    });

    it('blends from the first ray after the set-aside ones, and turns the rays the same way (DV-07)', () => {
        const blend = blendKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, reduction: 'subgroups' });
        // The set-aside count follows relocation and classification, as RTXGI's DDGIGetProbeRayDirection.
        expect(ddgiCommonWgsl('layer-per-row')).toMatch(/fn ddgiSetAsideRays\(\) -> u32 \{\s*return select\(0u, DDGI_FIXED_RAYS, ddgi\.relocation != 0u \|\| ddgi\.classification != 0u\);/);
        expect(ddgiCommonWgsl('layer-per-row')).toContain('ddgiSphericalFibonacci(index - setAside, ddgi.raysPerProbe - setAside)');
        expect(blend).toContain('let blendedRays = ddgi.raysPerProbe - setAsideRays;');
        // No blended-ray loop starts at the constant.
        expect(blend).not.toMatch(/DDGI_FIXED_RAYS \+ blended/);
        expect(traceKernelWgsl('layer-per-row')).toContain('let isFixed = rayIndex < ddgiSetAsideRays();');
    });

    it('builds phase B subgroups first, with the declared fallback free of subgroup calls', () => {
        const subgroups = blendKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, reduction: 'subgroups' });
        const fallback = blendKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch, reduction: 'workgroup' });
        // The enable directive must come before everything else in the module.
        expect(subgroups.trimStart().startsWith('enable subgroups;')).toBe(true);
        expect(subgroups).toMatch(/subgroupMin\(/);
        expect(fallback).not.toMatch(/subgroup[A-Z]|enable subgroups/);
    });

    it('builds the scheduler and the mark subgroups first, with the declared fallbacks free of subgroup calls', () => {
        for (const build of [scheduleKernelWgsl, markKernelWgsl]) {
            const subgroups = build('subgroups', 'layer-per-row');
            const fallback = build('workgroup', 'layer-per-row');
            expect(subgroups.trimStart().startsWith('enable subgroups;')).toBe(true);
            expect(subgroups).toMatch(/subgroupAdd\(/);
            expect(fallback).not.toMatch(/subgroup[A-Z_]|enable subgroups/);
            expect(subgroups.match(/@group\((\d)\)/g)?.every((match: string) => match === '@group(1)')).toBe(true);
        }
    });
});

describe('the uniform block', () => {
    /** Size and alignment of the WGSL types DdgiUniforms uses (WGSL spec, "Alignment and Size"). */
    const TYPES: Record<string, { size: number; align: number }> = {
        f32: { size: 4, align: 4 },
        u32: { size: 4, align: 4 },
        vec4f: { size: 16, align: 16 },
        vec4u: { size: 16, align: 16 },
        mat3x3f: { size: 48, align: 16 },
    };

    it('has every field where UNIFORM_WORD says, under WGSL layout rules', () => {
        const body = /struct DdgiUniforms \{([\s\S]*?)\n\}/.exec(ddgiCommonWgsl('layer-per-row'))?.[1];
        expect(body).toBeDefined();
        const members = [...(body ?? '').matchAll(/^\s*(\w+): (\w+),/gm)].map((match) => ({ name: match[1], type: match[2] }));
        let offset = 0;
        let structAlign = 0;
        const words: Record<string, number> = {};
        for (const member of members) {
            const type = TYPES[member.type];
            expect(type, `unknown type ${member.type}`).toBeDefined();
            offset = Math.ceil(offset / type.align) * type.align;
            words[member.name] = offset / 4;
            offset += type.size;
            structAlign = Math.max(structAlign, type.align);
        }
        expect(words).toEqual(UNIFORM_WORD);
        expect(Math.ceil(offset / structAlign) * structAlign).toBe(UNIFORM_BYTES);
    });
});

describe('the probe history', () => {
    it('has the members PROBE_HISTORY_WORD says, one 32-bit word each, in that order', () => {
        // Debug tools read the history buffer by these offsets (DDGIField.probeHistory), so they must match the kernel's struct.
        const wgsl = blendKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch: scratchLayout(6, 14), reduction: 'workgroup' });
        const body = /struct DdgiProbeHistory \{([\s\S]*?)\n\}/.exec(wgsl)?.[1];
        expect(body).toBeDefined();
        const members = [...(body ?? '').matchAll(/^\s*(\w+): (\w+),/gm)].map((match) => ({ name: match[1], type: match[2] }));
        expect(members.map((member) => member.type).every((type) => type === 'f32' || type === 'u32')).toBe(true);
        // Spare words pad the record to whole 16-byte rows; every other member is named in PROBE_HISTORY_WORD at its index.
        const named = members.map((member, index) => [member.name, index] as const).filter(([name]) => !name.startsWith('spare'));
        expect(Object.fromEntries(named)).toEqual(PROBE_HISTORY_WORD);
        expect(members.length).toBe(PROBE_HISTORY_WORDS);
        expect(PROBE_HISTORY_BYTES).toBe(PROBE_HISTORY_WORDS * 4);
    });
});

describe("phase B's reduction keys", () => {
    it('reserve enough low bits for every fixed ray index, and few enough to keep distances precise', () => {
        expect(2 ** KEY_INDEX_BITS).toBeGreaterThanOrEqual(FIXED_RAYS);
        expect(KEY_INDEX_BITS).toBeLessThanOrEqual(8);
        expect(blendKernelWgsl({ irradianceTexels: 6, atlasPacking: 'layer-per-row', distanceTexels: 14, scratch: scratchLayout(6, 14), reduction: 'workgroup' })).toContain(`const DDGI_KEY_INDEX_MASK: u32 = ${2 ** KEY_INDEX_BITS - 1}u;`);
    });
});
