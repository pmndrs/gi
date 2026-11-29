/**
 * The paper's direction layout (Algorithm 2, "Equal-Area Spherical Mapping"),
 * on the CPU. `wgsl/math.ts` does the same on the GPU, and the GPU page
 * `rc-split-math` checks the two against each other.
 *
 * A direction maps to the unit square by its angle around z (u) and its
 * height along z (v). Height is uniform over a sphere's area (Archimedes),
 * so every cell of a regular grid on the square covers the same solid angle.
 * A cascade with polar resolution Θ splits the square into 2Θ columns (around
 * z) and Θ rows (along z): 2Θ² bins of 4π / 2Θ² steradians each.
 *
 * The next cascade doubles both, so each bin splits into exactly four, and
 * the parent of bin (column, row) is (column >> 1, row >> 1) (section 4).
 *
 * The paper's footnote 2: octahedral and Clarberg layouts are more uniform in
 * shape but gave worse results for the cascades' bins. Octahedral maps are
 * used only for the per-probe irradiance (section 6, `shading-rule.ts`).
 */

export type Vec2 = readonly [number, number];
export type Vec3 = readonly [number, number, number];

const TWO_PI = 2 * Math.PI;

function fract(value: number): number {
    return value - Math.floor(value);
}

/** Unit direction → point in [0, 1)² (`EncodeDir`, Algorithm 2). */
export function encodeDirection([x, y, z]: Vec3): [number, number] {
    return [fract(Math.atan2(y, x) / TWO_PI), (z + 1) / 2];
}

/** Point in [0, 1]² → unit direction (`DecodeDir`, Algorithm 2). */
export function decodeDirection([u, v]: Vec2): [number, number, number] {
    const phi = u * TWO_PI;
    const z = 2 * v - 1;
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    return [r * Math.cos(phi), r * Math.sin(phi), z];
}

/** Bin of a direction in a cascade with polar resolution `theta`: row × 2Θ + column. */
export function binOf(direction: Vec3, theta: number): number {
    const [u, v] = encodeDirection(direction);
    const column = Math.min(Math.floor(u * 2 * theta), 2 * theta - 1);
    const row = Math.min(Math.floor(v * theta), theta - 1);
    return row * 2 * theta + column;
}

/** Direction at the centre of a bin. */
export function binDirection(bin: number, theta: number): [number, number, number] {
    const column = bin % (2 * theta);
    const row = Math.floor(bin / (2 * theta));
    return decodeDirection([(column + 0.5) / (2 * theta), (row + 0.5) / theta]);
}

/** The bin of the next coarser-angled (lower) cascade that holds a bin of a cascade with polar resolution `theta` (mₙ, section 4). */
export function parentBin(bin: number, theta: number): number {
    const column = bin % (2 * theta);
    const row = Math.floor(bin / (2 * theta));
    return (row >> 1) * theta + (column >> 1);
}

/** The four bins of the next cascade (polar resolution 2Θ) inside a bin of a cascade with polar resolution `theta` (mₙ⁻¹, Eq. 7). */
export function childBins(bin: number, theta: number): [number, number, number, number] {
    const column = (bin % (2 * theta)) * 2;
    const row = Math.floor(bin / (2 * theta)) * 2;
    const childColumns = 4 * theta;
    return [
        row * childColumns + column,
        row * childColumns + column + 1,
        (row + 1) * childColumns + column,
        (row + 1) * childColumns + column + 1,
    ];
}

/**
 * A point of [0, 1)² as a line through the origin, returned as its direction
 * in the half of the sphere with y ≥ 0 (`project_line()` in Chandra).
 *
 * Rays are flipped to the surface's side after they are drawn (Algorithm 3,
 * line 27), so a direction and its opposite are the same ray. Drawing from
 * half the sphere keeps two points of the sequence from landing on the same
 * line, which drawing from the whole sphere and flipping would allow.
 */
export function projectLine([u, v]: Vec2): [number, number, number] {
    const phi = u * Math.PI;
    const z = 2 * v - 1;
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    return [r * Math.cos(phi), r * Math.sin(phi), z];
}

/** Flips a direction to the side of a surface normal (Algorithm 3, line 27). */
export function faceForward(direction: Vec3, normal: Vec3): [number, number, number] {
    const facing = direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2];
    const sign = facing < 0 ? -1 : 1;
    return [direction[0] * sign, direction[1] * sign, direction[2] * sign];
}
