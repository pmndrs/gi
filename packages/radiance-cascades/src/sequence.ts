/**
 * The R2 low-discrepancy sequence the rays draw their directions from
 * (section 5.1, Algorithm 3), on the CPU. `wgsl/math.ts` does the same on the
 * GPU, and the GPU page `rc-split-math` checks the two against each other.
 *
 * R2 (Roberts 2018) steps through the unit square by a fixed increment per
 * axis, 1/g and 1/g² for the plastic number g ≈ 1.3247. Any contiguous run of
 * the sequence covers the square evenly. Algorithm 3 hands each probe a
 * contiguous run, arranged so that the probes inside one coarser probe hold
 * neighbouring runs: the coarser probe's rays are then a contiguous run too,
 * and every cascade's directions fill evenly. Random directions leave the
 * higher cascades' many directions unfilled (Fig. 9).
 */

/** The R2 increments as 32-bit fixed point, round(2³² / g) and round(2³² / g²): the values the Three.js port carries from Chandra. */
export const R2_INCREMENT: readonly [number, number] = [3242174889, 2447445413];

/**
 * A 32-bit fraction as a number in [0, 1), from its top 24 bits.
 *
 * A 32-bit float holds 24 bits exactly. Converting all 32 would round the
 * largest fractions up to 1, outside the range, and the GPU and the CPU would
 * disagree in the last bit. With 24 both get the same number.
 */
export function unitFraction(bits: number): number {
    return (bits >>> 8) / 2 ** 24;
}

/** Point `index` of the R2 sequence in [0, 1)². The 32-bit multiply wraps, which is the sequence's modulo 1. */
export function r2Point(index: number): [number, number] {
    return [unitFraction(Math.imul(index, R2_INCREMENT[0])), unitFraction(Math.imul(index, R2_INCREMENT[1]))];
}

/** The PCG3D hash of three 32-bit integers (Jarzynski and Olano 2020), as Chandra's `pcg3d`. */
export function pcg3d(x: number, y: number, z: number): [number, number, number] {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    y = (Math.imul(y, 1664525) + 1013904223) >>> 0;
    z = (Math.imul(z, 1664525) + 1013904223) >>> 0;
    x = (x + Math.imul(y, z)) >>> 0;
    y = (y + Math.imul(z, x)) >>> 0;
    z = (z + Math.imul(x, y)) >>> 0;
    x = (x ^ (x >>> 16)) >>> 0;
    y = (y ^ (y >>> 16)) >>> 0;
    z = (z ^ (z >>> 16)) >>> 0;
    x = (x + Math.imul(y, z)) >>> 0;
    y = (y + Math.imul(z, x)) >>> 0;
    z = (z + Math.imul(x, y)) >>> 0;
    return [x, y, z];
}

/**
 * The offset every ray's sequence point is shifted by in a frame, so that
 * the directions change from frame to frame and errors average out over time
 * (Algorithm 3's `jitter`). `pcg3df(tick, 29, 968).xy` in Chandra (`trace.rs:178`).
 */
export function frameJitter(frame: number): [number, number] {
    const [x, y] = pcg3d(frame, 29, 968);
    return [unitFraction(x), unitFraction(y)];
}

/** The point a ray draws its direction from: its place in its probe's run of R2, shifted by the frame's jitter, modulo 1. */
export function rayPoint(sequenceIndex: number, jitter: readonly [number, number]): [number, number] {
    const [u, v] = r2Point(sequenceIndex);
    const wrap = (value: number) => value - Math.floor(value);
    return [wrap(u + jitter[0]), wrap(v + jitter[1])];
}
