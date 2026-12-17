// Independent diffuse reference for the center of the receiver in scenes.ts.
// At each wall we can integrate the sphere exactly. Its silhouette lies wholly
// above that wall's horizon. Sample the remaining incident light with one
// cosine-weighted ray. Stop on the sphere so its emission is counted once.
const radius = 0.36,
    emission = 10;
const min = [-3.45, 0, 0],
    max = [3.45, 3, 4.95],
    center = [1.15, 1.5, 1];
const albedo = ((188 / 255 + 0.055) / 1.055) ** 2.4;
const halfHeight = 4 * Math.tan((24 * Math.PI) / 180);
let seed = 7421;
function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
}
function path() {
    const p = [((random() - 0.5) * 2 * halfHeight * 16) / 90, 1.5 + ((random() - 0.5) * halfHeight) / 3, 0];
    const ray = [0, 0, 0];
    let axis = 2,
        sign = 1,
        weight = 1,
        total = 0;
    for (let b = 0; b < 16; b++) {
        const distance2 = (center[0] - p[0]) ** 2 + (center[1] - p[1]) ** 2 + (center[2] - p[2]) ** 2;
        const projected = sign * (center[axis] - p[axis]);
        total += (weight * Math.PI * emission * radius ** 2 * projected) / distance2 ** 1.5;
        const u = random(),
            theta = 2 * Math.PI * random();
        ray[axis] = sign * Math.sqrt(1 - u);
        ray[(axis + 1) % 3] = Math.sqrt(u) * Math.cos(theta);
        ray[(axis + 2) % 3] = Math.sqrt(u) * Math.sin(theta);
        let t = Infinity,
            toward = 0;
        for (let i = 0; i < 3; i++) {
            toward += ray[i] * (center[i] - p[i]);
            const wall = ((ray[i] > 0 ? max[i] : min[i]) - p[i]) / ray[i];
            if (wall < t) {
                axis = i;
                t = wall;
            }
        }
        if (toward > 0 && distance2 - toward * toward < radius ** 2) break;
        sign = ray[axis] > 0 ? -1 : 1;
        for (let i = 0; i < 3; i++) p[i] += t * ray[i];
        weight *= albedo;
    }
    return total;
}
const paths = 250000;
let sum = 0,
    sum2 = 0;
for (let i = 0; i < paths; i++) {
    const value = path();
    sum += value;
    sum2 += value * value;
}
console.log({ paths, mean: sum / paths, standardError: Math.sqrt((sum2 / paths - (sum / paths) ** 2) / paths) });
