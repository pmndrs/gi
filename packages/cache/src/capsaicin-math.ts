/*
 * Ported from AMD Capsaicin v1.3 (914b915): src/core/src/render_techniques/gi1/gi1.hlsl,
 * screen_probes.hlsl and gi1.comp, and src/core/src/math/sampling.hlsl and pack.hlsl.
 *
 * Copyright © 2023 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files(the “Software”), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions :
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

/**
 * CPU ports of the Capsaicin functions the screen probes use, written to give
 * the same numbers as the WGSL in `wgsl/capsaicin.ts` (f32 arithmetic through
 * `Math.fround` where it decides a result, such as the Halton jitter that
 * picks a pixel). The unit tests check them, and the GPU test page
 * (`tools/gpu/pages/radiance-cache-probes`) compares the GPU's spawn, its
 * compaction and its ray directions with them.
 */

import { PROBE_SIZE, PROBE_SPAWN_TILE_SIZE } from './settings.ts';

/** `kGI1_InvalidId` (gi1.hlsl:30): no probe in a probe-mask texel. */
export const INVALID_ID = 0xffffffff;

const f32 = Math.fround;

/** `CalculateHaltonNumber` (gi1.hlsl:44-57): the radical inverse of `index` in `base`, in f32 steps as the GPU takes them. */
export function calculateHaltonNumber(index: number, base: number): number {
    let f = 1;
    let result = 0;
    for (let i = index >>> 0; i > 0; ) {
        f = f32(f / base);
        result = f32(result + f32(f * (i % base)));
        // `i = uint(i / float(base))`: a float division, truncated.
        i = Math.trunc(f32(i / base)) >>> 0;
    }
    return result;
}

/** `CalculateHaltonSequence` (gi1.hlsl:59-63): bases 2 and 3, repeating every 256 frames. */
export function calculateHaltonSequence(index: number): [number, number] {
    const wrapped = ((index >>> 0) & 0xff) + 1;
    return [calculateHaltonNumber(wrapped, 2), calculateHaltonNumber(wrapped, 3)];
}

/** `ScreenProbes_PackSeed` (screen_probes.hlsl:93-96): the seed pixel as x << 16 | y. */
export function packSeed(x: number, y: number): number {
    return ((x << 16) | y) >>> 0;
}

/** `ScreenProbes_UnpackSeed` (screen_probes.hlsl:99-102). */
export function unpackSeed(packed: number): [number, number] {
    return [packed >>> 16, packed & 0xffff];
}

/**
 * The jitter of this frame's spawn tiles, in pixels (`SpawnScreenProbes`,
 * gi1.comp:567): the Halton point scaled to the tile and kept inside it.
 */
export function spawnJitter(frameIndex: number): [number, number] {
    const [hx, hy] = calculateHaltonSequence(frameIndex);
    const limit = PROBE_SPAWN_TILE_SIZE - 1;
    return [Math.trunc(Math.min(f32(hx * PROBE_SPAWN_TILE_SIZE), limit)), Math.trunc(Math.min(f32(hy * PROBE_SPAWN_TILE_SIZE), limit))];
}

/** Spawn tiles across and down a `width` × `height` screen (`SpawnScreenProbes`, gi1.comp:558-559). */
export function spawnTileCounts(width: number, height: number): [number, number] {
    return [Math.ceil(width / PROBE_SPAWN_TILE_SIZE), Math.ceil(height / PROBE_SPAWN_TILE_SIZE)];
}

/** What `SpawnScreenProbes` decides for one spawn tile. */
export interface SpawnedTile {
    /** The jittered pixel, clamped to the screen. */
    readonly seed: readonly [number, number];
    /** False on a sky pixel: the tile spawns no probe (its scan flag is 0). */
    readonly spawned: boolean;
}

/**
 * The spawn rule on the CPU (`SpawnScreenProbes`, gi1.comp:555-579): one
 * candidate per 16 × 16 tile at the frame's Halton jitter, kept unless the
 * pixel is sky. Tiles in row order, as the kernel's thread index.
 */
export function spawnScreenProbes(width: number, height: number, frameIndex: number, isSkyPixel: (x: number, y: number) => boolean): SpawnedTile[] {
    const [tilesX, tilesY] = spawnTileCounts(width, height);
    const [jitterX, jitterY] = spawnJitter(frameIndex);
    const tiles: SpawnedTile[] = [];
    for (let tile = 0; tile < tilesX * tilesY; tile++) {
        const x = Math.min((tile % tilesX) * PROBE_SPAWN_TILE_SIZE + jitterX, width - 1);
        const y = Math.min(Math.floor(tile / tilesX) * PROBE_SPAWN_TILE_SIZE + jitterY, height - 1);
        tiles.push({ seed: [x, y], spawned: !isSkyPixel(x, y) });
    }
    return tiles;
}

/** A unit 3-vector. */
export type Direction = readonly [number, number, number];

/**
 * `mapToHemiOctahedron` (sampling.hlsl:61-83): a point of the unit square to a
 * direction on the +z hemisphere, area-preserving (Clarberg's equal-area map,
 * rotated so the hemisphere fills the square).
 */
export function mapToHemiOctahedron(u: number, v: number): [number, number, number] {
    // From [0, 1] to [-1, 1], then the square turned 45° onto the diamond of the +z hemisphere.
    const sx = 2 * u - 1;
    const sy = 2 * v - 1;
    const stX = (sx + sy) * 0.5;
    const stY = (sx - sy) * 0.5;
    const absX = Math.abs(stX);
    const absY = Math.abs(stY);
    const distance = 1 - (absX + absY);
    const radius = 1 - Math.abs(distance);
    const phi = radius === 0 ? 0 : (Math.PI / 4) * ((absY - absX) / radius + 1);
    const radiusSquared = radius * radius;
    const sinTheta = radius * Math.sqrt(2 - radiusSquared);
    return [sinTheta * Math.sign(stX) * Math.cos(phi), sinTheta * Math.sign(stY) * Math.sin(phi), Math.sign(distance) * (1 - radiusSquared)];
}

/** `mapToHemiOctahedronInverse` (sampling.hlsl:90-116): a +z-hemisphere direction back to the unit square. */
export function mapToHemiOctahedronInverse(direction: Direction): [number, number] {
    const absX = Math.abs(direction[0]);
    const absY = Math.abs(direction[1]);
    const absZ = Math.abs(direction[2]);
    // Clamped as the WGSL is (register D45): z a little over 1, from a direction stored as halves, is the pole.
    const radius = Math.sqrt(Math.max(1 - absZ, 0));
    const a = Math.max(absX, absY);
    const b = a === 0 ? 0 : Math.min(absX, absY) / a;
    let phi = Math.atan(b) * (2 / Math.PI);
    phi = absX >= absY ? phi : 1 - phi;
    const t = phi * radius;
    const s = radius - t;
    const stX = s * Math.sign(direction[0]);
    const stY = t * Math.sign(direction[1]);
    // The diamond back onto the square, then [-1, 1] to [0, 1].
    return [0.5 * (stX + stY) + 0.5, 0.5 * (stX - stY) + 0.5];
}

/** `GetOrthoVectors` (sampling.hlsl:118-126): two tangents completing `n` to an orthonormal basis. */
export function getOrthoVectors(n: Direction): { b1: [number, number, number]; b2: [number, number, number] } {
    const selected = Math.abs(n[2]) > 0;
    const p2z = selected ? n[2] : n[0];
    const k = 1 / Math.sqrt(p2z * p2z + n[1] * n[1]);
    let b1: [number, number, number] = [0, -p2z * k, n[1] * k];
    if (!selected) b1 = [b1[2], b1[1], b1[0]];
    const b2: [number, number, number] = [n[1] * b1[2] - n[2] * b1[1], n[2] * b1[0] - n[0] * b1[2], n[0] * b1[1] - n[1] * b1[0]];
    return { b1, b2 };
}

/** A world direction in the probe's frame (`mul(direction, CreateTBN(normal))`, sampling.hlsl:364-375): (·b1, ·b2, ·n). */
export function toProbeFrame(direction: Direction, normal: Direction): [number, number, number] {
    const { b1, b2 } = getOrthoVectors(normal);
    const dot = (a: Direction, b: Direction): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return [dot(direction, b1), dot(direction, b2), dot(direction, normal)];
}

/** The probe cell (0..63, x + y × 8) a world direction falls in (`BlendScreenProbes`, gi1.comp:1201-1202). */
export function probeCellOf(direction: Direction, normal: Direction): number {
    const [u, v] = mapToHemiOctahedronInverse(toProbeFrame(direction, normal));
    const x = Math.min(Math.trunc(u * PROBE_SIZE), PROBE_SIZE - 1);
    const y = Math.min(Math.trunc(v * PROBE_SIZE), PROBE_SIZE - 1);
    return x + y * PROBE_SIZE;
}

const conversionFloats = new Float32Array(1);
const conversionWords = new Uint32Array(conversionFloats.buffer);

/** A number to IEEE half bits through f32, rounding to nearest even (what `f32tof16` and `pack2x16float` do in range). */
export function floatToHalfBits(value: number): number {
    conversionFloats[0] = value;
    const bits = conversionWords[0];
    const sign = (bits >>> 16) & 0x8000;
    const exponent = (bits >>> 23) & 0xff;
    let mantissa = bits & 0x7fffff;
    if (exponent === 0xff) return sign | 0x7c00 | (mantissa === 0 ? 0 : 0x200);
    const halfExponent = exponent - 127 + 15;
    if (halfExponent >= 0x1f) return sign | 0x7c00;
    if (halfExponent <= 0) {
        // A half subnormal (or zero): the implicit bit joins the mantissa, shifted into place.
        if (halfExponent < -10) return sign;
        mantissa |= 0x800000;
        const shift = 14 - halfExponent;
        let half = mantissa >>> shift;
        const remainder = mantissa & ((1 << shift) - 1);
        const halfway = 1 << (shift - 1);
        if (remainder > halfway || (remainder === halfway && (half & 1) === 1)) half++;
        return sign | half;
    }
    let half = (halfExponent << 10) | (mantissa >>> 13);
    const remainder = mantissa & 0x1fff;
    // A carry out of the mantissa steps the exponent up, which is the right rounding (to infinity at the top).
    if (remainder > 0x1000 || (remainder === 0x1000 && (half & 1) === 1)) half++;
    return sign | half;
}

/** IEEE half bits to a number. */
export function halfBitsToFloat(bits: number): number {
    const sign = bits & 0x8000 ? -1 : 1;
    const exponent = (bits >>> 10) & 0x1f;
    const mantissa = bits & 0x3ff;
    if (exponent === 0) return sign * mantissa * 2 ** -24;
    if (exponent === 0x1f) return mantissa === 0 ? sign * Infinity : NaN;
    return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
}

/** `packHalf3` (pack.hlsl:411-416): x and y in the first word, z in the low half of the second. */
export function packHalf3(value: Direction): [number, number] {
    return [(floatToHalfBits(value[0]) | (floatToHalfBits(value[1]) << 16)) >>> 0, floatToHalfBits(value[2])];
}

/** `unpackHalf3` (pack.hlsl:445-449). */
export function unpackHalf3(packed: readonly [number, number]): [number, number, number] {
    return [halfBitsToFloat(packed[0] & 0xffff), halfBitsToFloat(packed[0] >>> 16), halfBitsToFloat(packed[1] & 0xffff)];
}

/** `ScreenProbes_QuantizeRadiance` (screen_probes.hlsl:231-234): radiance × 10⁴ rounded, for atomic sums in workgroup memory. */
export function quantizeRadiance(value: number): number {
    return roundHalfToEven(1e4 * value);
}

function roundHalfToEven(value: number): number {
    const floor = Math.floor(value);
    const fraction = value - floor;
    if (fraction > 0.5) return floor + 1;
    if (fraction < 0.5) return floor;
    return floor % 2 === 0 ? floor : floor + 1;
}

/** `SH_GetCoefficients` (spherical_harmonics.hlsl:28-48): the nine real SH basis values at a unit direction, Capsaicin's order and signs. */
export function shGetCoefficients(direction: Direction): number[] {
    const [x, y, z] = direction;
    // fC1 = x·x − y·y and fS1 = x·y + y·x, as the HLSL builds them.
    return [
        0.2820947917738781,
        -0.48860251190292 * y,
        0.4886025119029199 * z,
        -0.48860251190292 * x,
        0.5462742152960395 * (x * y + y * x),
        -1.092548430592079 * z * y,
        0.9461746957575601 * z * z - 0.3153915652525201,
        -1.092548430592079 * z * x,
        0.5462742152960395 * (x * x - y * y),
    ];
}

/**
 * `SH_GetCoefficients_ClampedCosine_Cone` (spherical_harmonics.hlsl:78-104):
 * the clamped cosine lobe about `direction`, cut to a cone of half-angle
 * `coneThetaMax`, as convolved SH (its sum with a radiance's coefficients is
 * the irradiance).
 */
export function shGetCoefficientsClampedCosineCone(direction: Direction, coneThetaMax: number): number[] {
    const [x, y, z] = direction;
    const sinThetaMax = Math.sin(coneThetaMax);
    const cosThetaMax = Math.cos(coneThetaMax);
    const band1 = 1.023326707946489 * (1 - cosThetaMax ** 3);
    const band2 = (4 - 3 * sinThetaMax ** 3) * sinThetaMax ** 2;
    return [
        0.886226925452758 * sinThetaMax ** 2,
        -band1 * y,
        band1 * z,
        -band1 * x,
        0.8580855308097834 * band2 * x * y,
        -0.8580855308097834 * band2 * y * z,
        0.2477079561003757 * band2 * (3 * z * z - 1),
        -0.8580855308097834 * band2 * x * z,
        0.4290427654048917 * band2 * (x * x - y * y),
    ];
}

/** The solid angle of one probe cell: 2π over 64 equal-area cells (`ProjectScreenProbes`' weight here, register D25). */
export const SH_CELL_SOLID_ANGLE = (2 * Math.PI) / (PROBE_SIZE * PROBE_SIZE);
/** Capsaicin's weight per cell in `ProjectScreenProbes`: `1 / probe_size` (gi1.comp:1468), 4/π times the solid angle. */
export const CAPSAICIN_SH_CELL_WEIGHT = 1 / PROBE_SIZE;

/** The world direction of a probe cell's centre about `normal` (`ProjectScreenProbes`, gi1.comp:1466-1474). */
export function probeCellDirection(cell: number, normal: Direction): Direction {
    const { b1, b2 } = getOrthoVectors(normal);
    const [x, y, z] = mapToHemiOctahedron(((cell % PROBE_SIZE) + 0.5) / PROBE_SIZE, (Math.floor(cell / PROBE_SIZE) + 0.5) / PROBE_SIZE);
    return [x * b1[0] + y * b2[0] + z * normal[0], x * b1[1] + y * b2[1] + z * normal[1], x * b1[2] + y * b2[2] + z * normal[2]];
}

/** Points across a cell, each way, that `ProjectScreenProbes` averages the SH basis over (register D34). */
export const SH_CELL_SUBSAMPLES = 4;

/**
 * A probe cell's mean SH basis about `normal`: the basis averaged over
 * `subsamples²` points spread evenly over the cell in the hemi-octahedral
 * square (equal-area, so evenly over its solid angle too). With 1 it is the
 * basis at the cell centre, as Capsaicin takes it (gi1.comp:1466-1474).
 */
export function probeCellSH(cell: number, normal: Direction, subsamples = SH_CELL_SUBSAMPLES): number[] {
    const { b1, b2 } = getOrthoVectors(normal);
    const sum = new Array<number>(9).fill(0);
    for (let row = 0; row < subsamples; row++) {
        for (let column = 0; column < subsamples; column++) {
            const u = ((cell % PROBE_SIZE) + (column + 0.5) / subsamples) / PROBE_SIZE;
            const v = (Math.floor(cell / PROBE_SIZE) + (row + 0.5) / subsamples) / PROBE_SIZE;
            const [x, y, z] = mapToHemiOctahedron(u, v);
            const direction: Direction = [x * b1[0] + y * b2[0] + z * normal[0], x * b1[1] + y * b2[1] + z * normal[1], x * b1[2] + y * b2[2] + z * normal[2]];
            shGetCoefficients(direction).forEach((value, index) => (sum[index] += value));
        }
    }
    return sum.map((value) => value / (subsamples * subsamples));
}

/**
 * `ProjectScreenProbes` (gi1.comp:1462-1511) on the CPU, as the WGSL runs it:
 * each cell's radiance times `weight` and the cell's mean SH basis
 * ({@link probeCellSH}), summed over the 64 cells (cells `x + y × 8`).
 * `cellRadiance` gets the cell centre's direction. Capsaicin's own projection
 * is `weight` {@link CAPSAICIN_SH_CELL_WEIGHT} with `subsamples` 1.
 */
export function projectProbe(
    cellRadiance: (cell: number, direction: Direction) => number,
    normal: Direction,
    weight = SH_CELL_SOLID_ANGLE,
    subsamples = SH_CELL_SUBSAMPLES,
): number[] {
    const sum = new Array<number>(9).fill(0);
    for (let cell = 0; cell < PROBE_SIZE * PROBE_SIZE; cell++) {
        const radiance = cellRadiance(cell, probeCellDirection(cell, normal)) * weight;
        probeCellSH(cell, normal, subsamples).forEach((value, index) => (sum[index] += value * radiance));
    }
    return sum;
}

/** `ScreenProbes_CalculateSHIrradiance_BentCone` (screen_probes.hlsl:200-216) on the CPU: irradiance along `normal` from nine coefficients, never negative. */
export function shIrradiance(coefficients: readonly number[], normal: Direction, ao = 1): number {
    const lobe = shGetCoefficientsClampedCosineCone(normal, Math.acos(Math.sqrt(Math.min(Math.max(1 - ao, 0), 1))));
    let irradiance = 0;
    lobe.forEach((value, index) => (irradiance += value * coefficients[index]));
    return Math.max(irradiance, 0);
}

/**
 * The SH projection of a radiance over the hemisphere about `normal`
 * (zero below), integrated finely: `steps²` equal-area points (the
 * hemi-octahedral map is equal-area, so each weighs 2π / steps²). The
 * reference the GPU's 64-cell projection is compared against.
 */
export function integrateHemisphereSH(radiance: (direction: Direction) => number, normal: Direction, steps = 256): number[] {
    const { b1, b2 } = getOrthoVectors(normal);
    const sum = new Array<number>(9).fill(0);
    const weight = (2 * Math.PI) / (steps * steps);
    for (let i = 0; i < steps; i++) {
        for (let j = 0; j < steps; j++) {
            const [x, y, z] = mapToHemiOctahedron((i + 0.5) / steps, (j + 0.5) / steps);
            const direction: Direction = [x * b1[0] + y * b2[0] + z * normal[0], x * b1[1] + y * b2[1] + z * normal[1], x * b1[2] + y * b2[2] + z * normal[2]];
            const value = radiance(direction) * weight;
            shGetCoefficients(direction).forEach((basis, index) => (sum[index] += basis * value));
        }
    }
    return sum;
}

// ---- InterpolateScreenProbes on the CPU (RC2.2 review) ------------------------------------------

/** `pcgHash` (math/hash.hlsl:33-39), as `rcPcgHash` (wgsl/capsaicin.ts), in u32 arithmetic. */
export function pcgHash(value: number): number {
    const state = (Math.imul(value >>> 0, 747796405) + 2891336453) >>> 0;
    const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
    return ((word >>> 22) ^ word) >>> 0;
}

/** Capsaicin's `Random` (random_number_generator.hlsl:30-86) as `RcRandom`, started as `rcMakeRandom` does (register D18). */
export class CpuRandom {
    private state: number;

    constructor(seed: number, index: number) {
        const increment = ((index << 1) | 1) >>> 0;
        this.state = (Math.imul((pcgHash(seed) + increment) >>> 0, 747796405) + increment) >>> 0;
    }

    randInt(): number {
        const state = this.state;
        this.state = (Math.imul(state, 747796405) + 2891336453) >>> 0;
        const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
        return ((word >>> 22) ^ word) >>> 0;
    }

    rand(): number {
        return (this.randInt() >>> 8) / 16777216;
    }

    rand2(): [number, number] {
        const first = this.rand();
        return [first, this.rand()];
    }
}

/** What {@link interpolateScreenProbes} reads: the frame, the host's screen buffers and the probes, as accessors. */
export interface InterpolationInputs {
    readonly width: number;
    readonly height: number;
    /** `RcFrame.frameIndex`: the interpolation's jitter is drawn from it. */
    readonly frameIndex: number;
    /** Capsaicin's `cell_size` per unit distance (screen-irradiance.ts, `screenProbeCellSize`). */
    readonly cellSize: number;
    readonly eye: Direction;
    /** The camera's forward axis: linear depth is the distance along it. */
    readonly viewForward: Direction;
    readonly probeMaskMipCount: number;
    isSky(x: number, y: number): boolean;
    /** The position the host's depth gives at a pixel. */
    worldPosition(x: number, y: number): Direction;
    /** The pixel's unit normal. */
    normal(x: number, y: number): Direction;
    /** The probe mask's `level` at a texel (a packed seed, or {@link INVALID_ID}). */
    probeMask(level: number, x: number, y: number): number;
    /** The irradiance probe tile `(tileX, tileY)`'s SH gives along `normal` through the cone `ao` leaves open, never negative ({@link shIrradiance}). */
    probeIrradiance(tileX: number, tileY: number, normal: Direction, ao: number): number;
    /**
     * SSGI's output at a pixel (RC4.2: the `HAS_OCCLUSION` branch), or
     * absent to run the `#ifndef HAS_OCCLUSION` branch: the visibility, the
     * bent normal and the near-field irradiance (one channel).
     */
    occlusion?(x: number, y: number): { ao: number; bentNormal: Direction; nearField: number };
}

const dot3 = (a: Direction, b: Direction): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub3 = (a: Direction, b: Direction): Direction => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

/**
 * `InterpolateScreenProbes` (gi1.comp:1514-1633; with `inputs.occlusion` the
 * `HAS_OCCLUSION` branch, else the `#ifndef` one) for one pixel, as `wgsl/screen-irradiance.ts` runs it: the jitter
 * from the PCG (register D27), `FindClosestProbe` up the mask's mips, the
 * three neighbours by offset, the plane, depth and normal weights to the 8th
 * power, the backup when all are 0. Returns E (one channel) and the
 * denoiser hint (0 on the backup), or null for a sky pixel.
 */
export function interpolateScreenProbes(inputs: InterpolationInputs, x: number, y: number): { irradiance: number; hint: number; probes: number[]; weights: number[] } | null {
    if (inputs.isSky(x, y)) return null;
    const normal = inputs.normal(x, y);
    const worldPos = inputs.worldPosition(x, y);
    const cellSize = Math.hypot(...sub3(worldPos, inputs.eye)) * inputs.cellSize;

    const random = new CpuRandom(x + y * inputs.width, inputs.frameIndex);
    const s = random.rand2();
    const jitter = s.map((value) => Math.trunc((2 * value - 1) * PROBE_SPAWN_TILE_SIZE));
    const newPos = [Math.min(Math.max(x + jitter[0], 0), inputs.width - 1), Math.min(Math.max(y + jitter[1], 0), inputs.height - 1)];
    const newWorldPos = inputs.worldPosition(newPos[0], newPos[1]);
    const pos = Math.abs(dot3(sub3(newWorldPos, worldPos), normal)) < 0.5 * cellSize ? newPos : [x, y];

    const maskSize = [Math.ceil(inputs.width / PROBE_SIZE), Math.ceil(inputs.height / PROBE_SIZE)];
    const findClosest = (offset: readonly [number, number] | null): number => {
        let dims = [...maskSize];
        let tile = [Math.min(Math.floor(pos[0] / PROBE_SIZE), dims[0] - 1), Math.min(Math.floor(pos[1] / PROBE_SIZE), dims[1] - 1)];
        for (let level = 0; level < inputs.probeMaskMipCount; level++) {
            let loc = tile;
            if (offset) {
                loc = [tile[0] + offset[0], tile[1] + offset[1]];
                if (loc[0] < 0 || loc[1] < 0 || loc[0] >= dims[0] || loc[1] >= dims[1]) break;
            }
            const probe = inputs.probeMask(level, loc[0], loc[1]);
            if (probe !== INVALID_ID) return probe;
            dims = [Math.max(dims[0] >> 1, 1), Math.max(dims[1] >> 1, 1)];
            tile = [Math.min(tile[0] >> 1, dims[0] - 1), Math.min(tile[1] >> 1, dims[1] - 1)];
        }
        return INVALID_ID;
    };

    const probes = [findClosest(null), INVALID_ID, INVALID_ID, INVALID_ID];
    if (probes[0] === INVALID_ID) return { irradiance: 0, hint: 1, probes, weights: [0, 0, 0, 0] };
    const seed = unpackSeed(probes[0]);
    const offset: [number, number] = [pos[0] < seed[0] ? -1 : 1, pos[1] < seed[1] ? -1 : 1];
    probes[1] = findClosest([offset[0], 0]);
    probes[2] = findClosest([0, offset[1]]);
    probes[3] = findClosest(offset);
    if (probes[1] === probes[0]) probes[1] = INVALID_ID;
    if (probes[2] === probes[1] || probes[2] === probes[0]) probes[2] = INVALID_ID;
    if (probes[3] === probes[2] || probes[3] === probes[1] || probes[3] === probes[0]) probes[3] = INVALID_ID;

    const linearDepth = dot3(sub3(worldPos, inputs.eye), inputs.viewForward);
    let weights = probes.map((probe) => {
        if (probe === INVALID_ID) return 0;
        const [px, py] = unpackSeed(probe);
        const probePos = inputs.worldPosition(px, py);
        if (Math.abs(dot3(sub3(probePos, worldPos), normal)) > cellSize) return 0;
        let w = Math.min(Math.max(1 - Math.abs(dot3(sub3(probePos, inputs.eye), inputs.viewForward) - linearDepth) / linearDepth, 0), 1);
        w *= Math.max(dot3(normal, inputs.normal(px, py)), 0);
        return w ** 8;
    });
    let hint = 1;
    if (weights.every((w) => w === 0)) {
        weights = probes.map((probe, index) => (index === 0 || probe !== INVALID_ID ? 1 : 0));
        hint = 0;
    }
    const total = weights.reduce((sum, w) => sum + w, 0);
    weights = weights.map((w) => w / total);
    // gi1.comp:1617-1627: without SSGI ao 1, no near-field light and the pixel's normal; with it,
    // SSGI's visibility and bent normal for the cone, and its near-field light to start from.
    let ao = 1;
    let lookupNormal = normal;
    let irradiance = 0;
    const occlusion = inputs.occlusion?.(x, y);
    if (occlusion) {
        ao = occlusion.ao;
        const length = Math.hypot(...occlusion.bentNormal);
        lookupNormal = [occlusion.bentNormal[0] / length, occlusion.bentNormal[1] / length, occlusion.bentNormal[2] / length];
        irradiance = occlusion.nearField;
    }
    probes.forEach((probe, index) => {
        if (!(weights[index] > 0)) return;
        const [px, py] = unpackSeed(probe);
        irradiance += weights[index] * inputs.probeIrradiance(Math.floor(px / PROBE_SIZE), Math.floor(py / PROBE_SIZE), lookupNormal, ao);
    });
    return { irradiance, hint, probes, weights };
}

/** One level of the probe mask: row-major texels (packed seeds or {@link INVALID_ID}). */
export interface ProbeMaskLevel {
    readonly width: number;
    readonly height: number;
    readonly texels: Uint32Array;
}

/**
 * `FilterProbeMask` (gi1.comp:248-284) on the CPU: the mask's mip chain from
 * its level 0, `mipCount` levels in all. Each texel of a level holds the first
 * of its 2 × 2 children (`2x`, `2x + 1`; row order: top left, top right, bottom
 * left, bottom right) that has a probe, or {@link INVALID_ID}; a child outside
 * the level above counts as none. Levels are ⌊n / 2⌋ (at least 1), so an odd
 * size's last row or column reaches no parent. The twin of the kernel
 * (`FILTER_PROBE_MASK_WGSL`) and of the downsampler chain that replaced it
 * (probe-mask-mips.ts, pmndrs/gi#101).
 */
export function probeMaskMipChain(level0: ArrayLike<number>, width: number, height: number, mipCount: number): ProbeMaskLevel[] {
    if (level0.length !== width * height) throw new Error(`probeMaskMipChain: ${level0.length} texels for a ${width} × ${height} level`);
    const levels: ProbeMaskLevel[] = [{ width, height, texels: Uint32Array.from(level0) }];
    for (let level = 1; level < mipCount; level++) {
        const above = levels[level - 1];
        const next = { width: Math.max(above.width >> 1, 1), height: Math.max(above.height >> 1, 1) };
        const texels = new Uint32Array(next.width * next.height).fill(INVALID_ID);
        for (let y = 0; y < next.height; y++) {
            for (let x = 0; x < next.width; x++) {
                for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
                    const cx = 2 * x + dx;
                    const cy = 2 * y + dy;
                    if (cx >= above.width || cy >= above.height) continue;
                    const probe = above.texels[cy * above.width + cx];
                    if (probe !== INVALID_ID) {
                        texels[y * next.width + x] = probe;
                        break;
                    }
                }
            }
        }
        levels.push({ ...next, texels });
    }
    return levels;
}

/**
 * `ScreenProbes_FindClosestProbe(pos, offset)` (screen_probes.hlsl:110-166) on
 * the CPU: the probe of `pos`'s tile (with `offset` tiles added at every
 * level), else the first one found going up the mask's mips, or
 * {@link INVALID_ID}. With no offset, the plain search.
 */
export function findClosestProbe(
    inputs: Pick<InterpolationInputs, 'width' | 'height' | 'probeMaskMipCount' | 'probeMask'>,
    pos: readonly [number, number],
    offset: readonly [number, number] | null,
): number {
    let dims = [Math.ceil(inputs.width / PROBE_SIZE), Math.ceil(inputs.height / PROBE_SIZE)];
    let tile = [Math.min(Math.floor(pos[0] / PROBE_SIZE), dims[0] - 1), Math.min(Math.floor(pos[1] / PROBE_SIZE), dims[1] - 1)];
    for (let level = 0; level < inputs.probeMaskMipCount; level++) {
        let loc = tile;
        if (offset) {
            loc = [tile[0] + offset[0], tile[1] + offset[1]];
            if (loc[0] < 0 || loc[1] < 0 || loc[0] >= dims[0] || loc[1] >= dims[1]) break;
        }
        const probe = inputs.probeMask(level, loc[0], loc[1]);
        if (probe !== INVALID_ID) return probe;
        dims = [Math.max(dims[0] >> 1, 1), Math.max(dims[1] >> 1, 1)];
        tile = [Math.min(tile[0] >> 1, dims[0] - 1), Math.min(tile[1] >> 1, dims[1] - 1)];
    }
    return INVALID_ID;
}

/** What {@link filterScreenProbesCell} reads: the interpolation's screen accessors and the pass's input atlas. */
export interface ProbeFilterInputs extends Pick<InterpolationInputs, 'width' | 'height' | 'cellSize' | 'eye' | 'viewForward' | 'probeMaskMipCount' | 'worldPosition' | 'normal' | 'probeMask'> {
    /** The pass's input atlas at a texel: radiance and hit distance (negative for a backup fill, D47). */
    atlas(x: number, y: number): readonly [number, number, number, number];
}

/** `kGI1_AngleThreshold` (screen_probes.hlsl:30). */
export const PROBE_FILTER_ANGLE_THRESHOLD = Math.cos(2e-2 * Math.PI);

/**
 * One cell of one pass of `FilterScreenProbes` (gi1.comp:1356-1442) as
 * `wgsl/screen-irradiance.ts` runs it: up to six neighbour probes along
 * `blurDirection` (nearest first, alternating sides), each kept if its plane
 * is within a cell, its hemisphere holds the cell's direction, its hit seen
 * from this probe is within 3.6° of that direction, and is no backup fill
 * (D50); weighted by linear depth to the 8th power. Non-finite and negative
 * neighbour radiance reads 0 (D49). Returns the filtered texel and how many
 * neighbours each test refused.
 */
export function filterScreenProbesCell(
    inputs: ProbeFilterInputs,
    seed: readonly [number, number],
    cell: number,
    blurDirection: readonly [number, number],
): { value: [number, number, number, number]; taps: number; planeRefused: number; angleRefused: number } {
    const dot = (a: Direction, b: Direction): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const sub = (a: Direction, b: Direction): Direction => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const linearDepth = (p: Direction): number => dot(sub(p, inputs.eye), inputs.viewForward);
    const pos: [number, number] = [Math.floor(seed[0] / PROBE_SIZE) * PROBE_SIZE + (cell % PROBE_SIZE), Math.floor(seed[1] / PROBE_SIZE) * PROBE_SIZE + Math.floor(cell / PROBE_SIZE)];
    const normal = inputs.normal(seed[0], seed[1]);
    const world = inputs.worldPosition(seed[0], seed[1]);
    const depth = linearDepth(world);
    const cellSize = Math.hypot(...sub(world, inputs.eye)) * inputs.cellSize;
    const centre = inputs.atlas(pos[0], pos[1]);
    const isFill = centre[3] < 0;
    let hitDistance = isFill ? 65504 : centre[3];
    const radiance = [centre[0], centre[1], centre[2], hitDistance];
    let totalWeight = 1;
    let taps = 0;
    let planeRefused = 0;
    let angleRefused = 0;
    const direction = probeCellDirection(cell, normal);
    for (let i = 0; i < 6; i++) {
        const step = ((i & 1) * 2 - 1) * ((i >> 1) + 1);
        const probe = findClosestProbe(inputs, seed, [step * blurDirection[0], step * blurDirection[1]]);
        if (probe === INVALID_ID) continue;
        const probeSeed = unpackSeed(probe);
        const probeNormal = inputs.normal(probeSeed[0], probeSeed[1]);
        const probeWorld = inputs.worldPosition(probeSeed[0], probeSeed[1]);
        if (Math.abs(dot(sub(probeWorld, world), normal)) > cellSize) {
            planeRefused++;
            continue;
        }
        if (dot(direction, probeNormal) < 0) continue;
        const probeCell = probeCellOf(direction, probeNormal);
        const probePos = [Math.floor(probeSeed[0] / PROBE_SIZE) * PROBE_SIZE + (probeCell % PROBE_SIZE), Math.floor(probeSeed[1] / PROBE_SIZE) * PROBE_SIZE + Math.floor(probeCell / PROBE_SIZE)];
        const neighbour = inputs.atlas(probePos[0], probePos[1]);
        if (neighbour[3] < 0) continue;
        const probeDirection = probeCellDirection(probeCell, probeNormal);
        const probeHitDistance = Math.min(neighbour[3], hitDistance);
        const toHit = sub([probeWorld[0] + probeDirection[0] * probeHitDistance, probeWorld[1] + probeDirection[1] * probeHitDistance, probeWorld[2] + probeDirection[2] * probeHitDistance], world);
        const length = Math.hypot(...toHit);
        if (dot(direction, [toHit[0] / length, toHit[1] / length, toHit[2] / length]) < PROBE_FILTER_ANGLE_THRESHOLD) {
            angleRefused++;
            continue;
        }
        const weight = Math.min(Math.max(1 - Math.abs(linearDepth(probeWorld) - depth) / depth, 0), 1) ** 8;
        for (let channel = 0; channel < 3; channel++) {
            const value = neighbour[channel];
            radiance[channel] += weight * (Number.isFinite(value) && value > 0 ? value : 0);
        }
        radiance[3] += weight * probeHitDistance;
        totalWeight += weight;
        taps++;
        if (!isFill) hitDistance = radiance[3] / totalWeight;
    }
    const value: [number, number, number, number] = [radiance[0] / totalWeight, radiance[1] / totalWeight, radiance[2] / totalWeight, isFill ? -1 : radiance[3] / totalWeight];
    return { value, taps, planeRefused, angleRefused };
}
