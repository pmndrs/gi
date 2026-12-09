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
 *
 * The layout can sit in the world two ways (`DirectionFrame`, the solver's
 * `directionFrame` setting). Every function here that turns a direction
 * into a point of the square or back takes the frame, so the rays, their
 * bins, the bins' centres and every gather agree on it.
 */

export type Vec2 = readonly [number, number];
export type Vec3 = readonly [number, number, number];

const TWO_PI = 2 * Math.PI;

function fract(value: number): number {
    return value - Math.floor(value);
}

/**
 * How the direction layout sits in the world.
 *
 * - `'world'`: Algorithm 2 as the paper writes it, around world z. Box rooms
 *   then have every wall, floor and ceiling normal on a corner of four bins
 *   (±x, ±y) or on a pole (±z), where the 32 first-cascade directions read
 *   light near the normal for less than it is worth (`gather-response.test.ts`).
 * - `'diagonal'`: the same layout turned so its pole is on world (1, 1, 1)
 *   ({@link DIAGONAL_FRAME_AXES}). All six axis normals are then 54.7° from
 *   the pole and inside bins, and read alike.
 *
 * Only the bins move: the probes, their cells, the irradiance maps and the
 * shading stay in world axes.
 */
export type DirectionFrame = 'world' | 'diagonal';

export const DIRECTION_FRAMES: readonly DirectionFrame[] = ['world', 'diagonal'];

/**
 * The turn about the pole of the `'diagonal'` frame, in degrees: how far its
 * layout x axis is from world (1, −1, 0)/√2.
 *
 * With the pole on (1, 1, 1) the three positive axes are 120° apart about
 * it and the negative ones 180° from those, so modulo a first-cascade
 * column (45°) they sit at this angle plus 0°, 15° and 30°, and modulo a
 * second-cascade column (22.5°) at plus 0°, 7.5° and 15°. A quarter of 15°
 * keeps every axis 3.75° of turn (3.1° of arc) from the nearest column edge
 * in both; at 0° world z would lie on one in every cascade. The readings
 * barely depend on it (within half a percent on the CPU): it keeps
 * axis-aligned normals from sitting on a bin's edge.
 */
export const DIAGONAL_FRAME_TURN_DEGREES = 3.75;

/**
 * The `'diagonal'` frame's layout axes in world coordinates, x, y, z: the
 * rows of the turn from world into the layout. The layout's z, its pole, is
 * world (1, 1, 1)/√3.
 *
 * Why (1, 1, 1): it is the pole as far from all three world axes as can be
 * (54.7°), so floors and both kinds of wall read alike. Searched on the CPU
 * against every pole and turn (`progress/2026-12-08-src-6-turned-layout-and-bounce-level.md`):
 * poles within about 10° of a cube diagonal read axis normals best, and of
 * those (1, 1, 1) itself is the most even across the six axes. The price:
 * the diagonal (1, 1, 1) itself sits on the pole, and the six face
 * diagonals at right angles to it, such as (1, −1, 0), on the equator, a
 * row edge. For a y-up scene (1, 0, −1), a wall at 45° in plan, is one.
 * On the CPU (`gather-response.test.ts`, a 12° light head-on, through the
 * irradiance map / from the 32 directions): axis normals go from 0.82 / 0.82
 * of the exact light to 0.94 / 0.98, and walls at 45° in plan from 0.93 /
 * 1.00 to 0.91 / 0.96.
 */
export const DIAGONAL_FRAME_AXES: readonly [Vec3, Vec3, Vec3] = diagonalFrameAxes();

function diagonalFrameAxes(): [Vec3, Vec3, Vec3] {
    const pole: Vec3 = [1 / Math.sqrt(3), 1 / Math.sqrt(3), 1 / Math.sqrt(3)];
    // Two unit directions at right angles to the pole and to each other, with across × side = pole.
    const across: Vec3 = [Math.SQRT1_2, -Math.SQRT1_2, 0];
    const side: Vec3 = [1 / Math.sqrt(6), 1 / Math.sqrt(6), -2 / Math.sqrt(6)];
    const turn = (DIAGONAL_FRAME_TURN_DEGREES * Math.PI) / 180;
    const x = [0, 1, 2].map((axis) => across[axis] * Math.cos(turn) + side[axis] * Math.sin(turn));
    // y = pole × x, so the layout's axes are right-handed as the world's are.
    const y: Vec3 = [pole[1] * x[2] - pole[2] * x[1], pole[2] * x[0] - pole[0] * x[2], pole[0] * x[1] - pole[1] * x[0]];
    return [[x[0], x[1], x[2]], y, pole];
}

/** A world direction in the layout's coordinates: its dot product with each of the layout's axes. */
export function toLayout(direction: Vec3, frame: DirectionFrame): [number, number, number] {
    if (frame === 'world') return [direction[0], direction[1], direction[2]];
    const along = (axis: Vec3) => axis[0] * direction[0] + axis[1] * direction[1] + axis[2] * direction[2];
    return [along(DIAGONAL_FRAME_AXES[0]), along(DIAGONAL_FRAME_AXES[1]), along(DIAGONAL_FRAME_AXES[2])];
}

/** A direction in the layout's coordinates back in world coordinates: the layout's axes weighted by it. */
export function fromLayout(direction: Vec3, frame: DirectionFrame): [number, number, number] {
    if (frame === 'world') return [direction[0], direction[1], direction[2]];
    const [x, y, z] = DIAGONAL_FRAME_AXES;
    const world = (axis: number) => x[axis] * direction[0] + y[axis] * direction[1] + z[axis] * direction[2];
    return [world(0), world(1), world(2)];
}

/** Unit direction → point in [0, 1)² (`EncodeDir`, Algorithm 2, in the layout's frame). */
export function encodeDirection(direction: Vec3, frame: DirectionFrame): [number, number] {
    const [x, y, z] = toLayout(direction, frame);
    return [fract(Math.atan2(y, x) / TWO_PI), (z + 1) / 2];
}

/** Point in [0, 1]² → unit direction (`DecodeDir`, Algorithm 2, in the layout's frame). */
export function decodeDirection([u, v]: Vec2, frame: DirectionFrame): [number, number, number] {
    const phi = u * TWO_PI;
    const z = 2 * v - 1;
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    return fromLayout([r * Math.cos(phi), r * Math.sin(phi), z], frame);
}

/** Bin of a direction in a cascade with polar resolution `theta`: row × 2Θ + column. */
export function binOf(direction: Vec3, theta: number, frame: DirectionFrame): number {
    const [u, v] = encodeDirection(direction, frame);
    const column = Math.min(Math.floor(u * 2 * theta), 2 * theta - 1);
    // A unit direction's height can round a step past ±1 (turned, (-1, -1, -1) / √3 has -1 - 2e-16), so v a
    // step below 0. WGSL's u32() of a negative float is 0, so the GPU's row is 0 there; so is this one.
    const row = Math.min(Math.max(Math.floor(v * theta), 0), theta - 1);
    return row * 2 * theta + column;
}

/** Direction at the centre of a bin. */
export function binDirection(bin: number, theta: number, frame: DirectionFrame): [number, number, number] {
    const column = bin % (2 * theta);
    const row = Math.floor(bin / (2 * theta));
    return decodeDirection([(column + 0.5) / (2 * theta), (row + 0.5) / theta], frame);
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
 *
 * The lines turn with the bins (y ≥ 0 in the layout's frame): the half
 * sphere then maps onto half the bins' square cell for cell, and a flip
 * lands a line's cell on the opposite bin, so a run of R2 spreads a probe's
 * rays over its bins evenly. Lines in world axes would be cut by the turned
 * bins along other lines, and spread less evenly.
 */
export function projectLine([u, v]: Vec2, frame: DirectionFrame): [number, number, number] {
    const phi = u * Math.PI;
    const z = 2 * v - 1;
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    return fromLayout([r * Math.cos(phi), r * Math.sin(phi), z], frame);
}

/** Flips a direction to the side of a surface normal (Algorithm 3, line 27). */
export function faceForward(direction: Vec3, normal: Vec3): [number, number, number] {
    const facing = direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2];
    const sign = facing < 0 ? -1 : 1;
    return [direction[0] * sign, direction[1] * sign, direction[2] * sign];
}
