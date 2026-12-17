// Shared between the Three.js replay and the CPU reference. Pure functions
// keep the fixture loadable by Node with native TypeScript stripping.
type Point = [number, number, number];
type Triangle = [Point, Point, Point];

export interface MultiLight {
    kind: 'sphere' | 'rectangle' | 'mesh';
    position: Point;
    /** Scalar white radiance in linear scene units. */
    radiance: number;
    /** Positive only for the analytic sphere. */
    radius: number;
    /** Local-space triangles, front faces toward the back wall at z = 0. */
    triangles: Triangle[];
}

export const MULTI_PERIOD = 80;
const rectangle: Triangle[] = [
    [[-0.30, -0.21, 0], [-0.30, 0.21, 0], [0.30, 0.21, 0]],
    [[-0.30, -0.21, 0], [0.30, 0.21, 0], [0.30, -0.21, 0]],
];
// A shallow faceted shade with an asymmetric rim. Every facet faces the
// receiver throughout its motion, with no self-occlusion or shared area.
const rim: Point[] = [
    [-0.27, -0.08, 0], [-0.18, 0.16, 0], [0.08, 0.20, 0],
    [0.29, 0.04, 0], [0.14, -0.18, 0], [-0.12, -0.19, 0],
];
const mesh: Triangle[] = rim.map((point, i) => [[0.025, 0.01, -0.055], point, rim[(i + 1) % rim.length]]);

/** Three independently moving sources with nonoverlapping angular extents
 * from the central back-wall receiver. All poses repeat every 80 frames. */
export function multiFixture(frame: number): MultiLight[] {
    const t = 2 * Math.PI * (frame % MULTI_PERIOD) / MULTI_PERIOD;
    return [
        { kind: 'sphere', position: [-1.31 + 0.42 * Math.cos(t), 1.5 + 0.09 * Math.sin(t), 1.12], radiance: 10, radius: 0.24, triangles: [] },
        { kind: 'rectangle', position: [1.24 + 0.38 * Math.sin(2 * t), 1.5 - 0.10 * Math.cos(2 * t), 1.12], radiance: 9, radius: 0, triangles: rectangle },
        { kind: 'mesh', position: [0.36 * Math.sin(t), 2.42 + 0.16 * Math.cos(3 * t), 1.02], radiance: 8, radius: 0, triangles: mesh },
    ];
}
