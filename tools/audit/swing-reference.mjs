// CPU-only diffuse reference for the 1080p room lamp in examples/audit.
// Coordinates match scenes.ts, main.ts and quality.ts. Adapted from room-reference.mjs.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const period = 80;
const min = [-3.45, 0, 0], max = [3.45, 3, 4.95];
const radius = 0.36, radiance = 10;
const albedo = ((188 / 255 + 0.055) / 1.055) ** 2.4;
const metersPerPixel = 8 * Math.tan(24 * Math.PI / 180) / 1080;
const average = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;

// Pixel centers, including the half-pixel bias of sampling every other pixel.
export function receiverGrid() {
    const points = [];
    for (let j = 0; j < 180; j += 2) {
        for (let i = 0; i < 192; i += 2) {
            points.push({ x: (i + 0.5 - 96) * metersPerPixel, y: 1.5 - (j + 0.5 - 90) * metersPerPixel, third: Math.floor(i / 64) });
        }
    }
    return points;
}

// At a wall point the sphere's entire silhouette is above the local horizon.
// Its projected solid angle is pi * (radius / distance)^2 * cos(theta).
export function sphereIrradiance(distanceSquared, normalDistance) {
    return (Math.PI * radiance * radius ** 2 * normalDistance) / (distanceSquared * Math.sqrt(distanceSquared));
}

function path(point, center, seed) {
    // Each path has its own xorshift32 stream. Reuse the draws across lamp
    // positions, even when a path terminates early at some positions.
    const p = [point.x, point.y, 0], ray = [0, 0, 0];
    let axis = 2, sign = 1, weight = 1, total = 0;
    function random() {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        return ((seed >>> 0) + 0.5) / 4294967296;
    }
    for (let bounce = 0; bounce < 20; bounce++) {
        const d2 = (center[0] - p[0]) ** 2 + (center[1] - p[1]) ** 2 + (center[2] - p[2]) ** 2;
        total += weight * sphereIrradiance(d2, sign * (center[axis] - p[axis]));
        if (bounce === 19) break;
        const u = random(), angle = 2 * Math.PI * random();
        ray[axis] = sign * Math.sqrt(1 - u);
        ray[(axis + 1) % 3] = Math.sqrt(u) * Math.cos(angle);
        ray[(axis + 2) % 3] = Math.sqrt(u) * Math.sin(angle);
        let t = Infinity, projection = 0;
        for (let k = 0; k < 3; k++) {
            projection += ray[k] * (center[k] - p[k]);
            if (ray[k] === 0) continue;
            const distance = ((ray[k] > 0 ? max[k] : min[k]) - p[k]) / ray[k];
            if (distance < t) {
                axis = k;
                t = distance;
            }
        }
        // A cosine-weighted ray continues only for wall bounces. Count each
        // emitter hit once via the analytic integral above.
        if (projection > 0 && d2 - projection ** 2 <= radius ** 2) break;
        sign = ray[axis] > 0 ? -1 : 1;
        for (let k = 0; k < 3; k++) p[k] += ray[k] * t;
        p[axis] = sign > 0 ? min[axis] : max[axis];
        weight *= albedo;
    }
    return total;
}

export function harmonic(values) {
    let re = 0, im = 0;
    for (let i = 0; i < values.length; i++) {
        const angle = (2 * Math.PI * i) / period;
        re += values[i] * Math.cos(angle);
        im += values[i] * Math.sin(angle);
    }
    return { mean: average(values), amplitude: (2 * Math.hypot(re, im)) / values.length, delayFrames: (Math.atan2(im, re) * period) / (2 * Math.PI) };
}

function estimate(values) {
    const mean = average(values);
    const standardError = Math.sqrt(average(values.map((v) => (v - mean) ** 2)) / (values.length - 1));
    return { mean, standardError };
}

function traceAt(points, x, batches) {
    const center = [x, 1.5, 1];
    const thirds = [0, 0, 0];
    const samples = [];
    let seed = 7421, direct = 0;
    for (let b = 0; b < batches; b++) {
        let sum = 0;
        for (const point of points) {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            const v = path(point, center, seed || 1);
            if (b === 0) direct += sphereIrradiance((x - point.x) ** 2 + (1.5 - point.y) ** 2 + 1, 1);
            thirds[point.third] += v;
            sum += v;
        }
        samples.push(sum / points.length);
    }
    return { x, ...estimate(samples), direct: direct / points.length, thirds: thirds.map((v) => 3 * v / points.length / batches), samples };
}

export function reference(batches = 16) {
    if (!Number.isSafeInteger(batches) || batches < 2) throw new Error('Need at least two batches');
    const points = receiverGrid();
    const unique = Array.from({ length: 41 }, (_, i) => traceAt(points, 1.25 - 0.55 * Math.cos(2 * Math.PI * i / period), batches));
    // Symmetric positions use identical paths. The true delay in this
    // time-independent lighting model is zero by construction.
    const cycle = unique.concat(unique.slice(1, -1).reverse());
    const series = cycle.map((v) => v.mean);
    const harmonics = Array.from({ length: batches }, (_, b) => harmonic(cycle.map((v) => v.samples[b])));
    const compact = ({ samples: _samples, ...row }) => row;
    return {
        width: 1920, height: 1080, samplesPerPosition: points.length * batches, batches, period,
        step: compact(traceAt(points, 1.15, batches)),
        swing: {
            ...harmonic(series),
            meanStandardError: estimate(harmonics.map((h) => h.mean)).standardError,
            amplitudeStandardError: estimate(harmonics.map((h) => h.amplitude)).standardError,
            thirds: [0, 1, 2].map((i) => harmonic(cycle.map((v) => v.thirds[i]))),
            series,
            uniquePositions: unique.map(compact),
        },
    };
}

export function compare(run, ref) {
    const p = new URLSearchParams(run.query);
    const series = run.quality?.series;
    if (run.width !== ref.width || run.height !== ref.height || p.get('scene') !== 'room' || !p.has('swing') || p.has('static') ||
        !Array.isArray(series) || series.length !== 240 || !series.every(Number.isFinite)) throw new Error('Expected a 1080p moving-room run with 240 finite samples');
    const values = series.slice(period);
    const response = harmonic(values);
    return {
        query: run.query, ...response,
        gain: response.amplitude / ref.swing.amplitude,
        meanBias: response.mean / ref.swing.mean - 1,
        relativeRmse: Math.sqrt(average(values.map((v, i) => (v - ref.swing.series[i % period]) ** 2))) / ref.swing.mean,
    };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const result = reference();
    const comparisons = process.argv.slice(2).map((file) => ({ file, ...compare(JSON.parse(readFileSync(file, 'utf8')), result) }));
    console.log(JSON.stringify({ ...result, comparisons }, (key, value) => typeof value === 'number' ? +value.toFixed(8) : value, 2));
}
