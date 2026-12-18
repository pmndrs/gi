// C04d. Linear irradiance in the shadow of the divider. Same room and albedo
// convention as room-reference.mjs. Sample the finite sphere's solid angle at
// every diffuse vertex. Ignore the small reflectance of the lamp itself.
const lamp = [1.15, 1.5, 1],
    radius = 0.36,
    radiance = 12,
    albedo = ((188 / 255 + 0.055) / 1.055) ** 2.4;
const lo = [-3.45, 0, 0],
    hi = [3.45, 3, 4.95],
    scale = (4 * Math.tan((24 * Math.PI) / 180)) / 540;
let seed = 7421;
function rand() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
}
function divider(p, dir) {
    // Full height, so y is bounded by the room. Test both slabs.
    const x0 = (-0.03 - p[0]) / dir[0],
        x1 = (0.03 - p[0]) / dir[0],
        z0 = -p[2] / dir[2],
        z1 = (1.95 - p[2]) / dir[2];
    const enter = Math.max(Math.min(x0, x1), Math.min(z0, z1));
    if (enter < 1e-8 || enter > Math.min(Math.max(x0, x1), Math.max(z0, z1))) return Infinity;
    return enter;
}
function trace(sum) {
    const p = [(320 + 3 * Math.floor(rand() * 134) + 0.5 - 960) * scale, 1.5 - (420 + 3 * Math.floor(rand() * 80) + 0.5 - 540) * scale, 0];
    const d = [0, 0, 0],
        light = [0, 0, 0];
    let axis = 2,
        sign = 1,
        weight = 1,
        total = 0;
    for (let bounce = 0; bounce < 16; bounce++) {
        const x = lamp[0] - p[0],
            y = lamp[1] - p[1],
            z = lamp[2] - p[2],
            r2 = x * x + y * y + z * z,
            r = Math.sqrt(r2);
        const width = 1 - Math.sqrt(1 - (radius * radius) / r2),
            ct = 1 - rand() * width;
        const phi = 2 * Math.PI * rand(),
            st = Math.sqrt(1 - ct * ct);
        // Tangent (z,0,-x) and bitangent perpendicular to the center direction.
        const t = (st * Math.cos(phi)) / Math.sqrt(x * x + z * z),
            b = (st * Math.sin(phi)) / Math.sqrt(x * x + z * z) / r;
        light[0] = (ct * x) / r + t * z - b * x * y;
        light[1] = (ct * y) / r + b * (x * x + z * z);
        light[2] = (ct * z) / r - t * x - b * y * z;
        const cos = sign * light[axis],
            lampT = ct * r - Math.sqrt(Math.max(0, radius * radius - r2 * (1 - ct * ct)));
        if (cos > 0 && divider(p, light) > lampT) {
            const energy = weight * 2 * Math.PI * width * radiance * cos;
            total += energy;
            sum[bounce] += energy;
        }
        const a = 2 * Math.PI * rand(),
            u = rand();
        d[axis] = sign * Math.sqrt(1 - u);
        d[(axis + 1) % 3] = Math.sqrt(u) * Math.cos(a);
        d[(axis + 2) % 3] = Math.sqrt(u) * Math.sin(a);
        let hit = Infinity;
        for (let j = 0; j < 3; j++) {
            const s = ((d[j] > 0 ? hi[j] : lo[j]) - p[j]) / d[j];
            if (s < hit) {
                hit = s;
                axis = j;
            }
        }
        const div = divider(p, d);
        if (div < hit) {
            hit = div;
            axis = Math.abs(Math.abs(p[0] + hit * d[0]) - 0.03) < 1e-7 ? 0 : 2;
        }
        const proj = x * d[0] + y * d[1] + z * d[2],
            discriminant = radius * radius - r2 + proj * proj;
        if (proj > 0 && discriminant > 0 && proj - Math.sqrt(discriminant) < hit) break;
        if (hit < 0 || !Number.isFinite(hit)) throw Error('Invalid intersection');
        sign = d[axis] > 0 ? -1 : 1;
        for (let j = 0; j < 3; j++) p[j] += hit * d[j];
        weight *= albedo;
    }
    return total;
}
const paths = 250000,
    sum = Array(16).fill(0);
let s = 0,
    sq = 0;
for (let i = 0; i < paths; i++) {
    const x = trace(sum);
    s += x;
    sq += x * x;
}
if (sum[0] !== 0) throw Error('Receiver sees the lamp');
console.log(
    JSON.stringify(
        { paths, mean: s / paths, se: Math.sqrt((sq / paths - (s / paths) ** 2) / paths), byReflection: sum.map((x) => x / paths) },
        null,
        2,
    ),
);
