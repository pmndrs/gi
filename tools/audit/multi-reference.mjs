// First-segment irradiance at the center back wall. No indirect light, BRDF,
// sky or display transform. Validate against the dedicated direct texture.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { MULTI_PERIOD, multiFixture } from '../../examples/audit/multi-fixture.ts';
import { receiverGrid } from './swing-reference.mjs';

const average = values => values.reduce((sum, value) => sum + value, 0) / values.length;

// Each directed great-circle edge contributes angle * unit axis to twice
// the vector area. Only its projection on the receiver normal (+Z) matters.
// Scaling the vertex vectors to unit length cancels in atan2 and the axis.
function edge(ax, ay, az, bx, by, bz) {
    const x = ay * bz - az * by;
    const y = az * bx - ax * bz;
    const z = ax * by - ay * bx;
    const length = Math.sqrt(x * x + y * y + z * z);
    if (!length) return 0;
    return z * Math.atan2(length, ax * bx + ay * by + az * bz) / length;
}

// All vertices lie above the receiver horizon. The emitting side winds
// clockwise as viewed along +Z. Reject back faces for one-sided emission.
export function projectedArea([a, b, c], x, y, z) {
    const ax = a[0] + x, ay = a[1] + y, az = a[2] + z;
    const bx = b[0] + x, by = b[1] + y, bz = b[2] + z;
    const cx = c[0] + x, cy = c[1] + y, cz = c[2] + z;
    if (Math.min(az, bz, cz) <= 0) throw new Error('Reference triangle crosses the receiver horizon');
    return Math.max(0, -0.5 * (
        edge(ax, ay, az, bx, by, bz) +
        edge(bx, by, bz, cx, cy, cz) +
        edge(cx, cy, cz, ax, ay, az)
    ));
}

export function irradiance(point, light) {
    const x = light.position[0] - point.x;
    const y = light.position[1] - point.y;
    const z = light.position[2];
    if (light.kind === 'sphere') {
        if (z <= light.radius) throw new Error('Reference sphere crosses the receiver horizon');
        const d2 = x * x + y * y + z * z;
        return Math.PI * light.radiance * light.radius ** 2 * z / (d2 * Math.sqrt(d2));
    }
    let area = 0;
    for (const tri of light.triangles) area += projectedArea(tri, x, y, z);
    return light.radiance * area;
}

export function reference() {
    const pixels = receiverGrid();
    const series = { all: [], sphere: [], rectangle: [], mesh: [] };
    for (let frame = 0; frame < MULTI_PERIOD; frame++) {
        let total = 0;
        for (const light of multiFixture(frame)) {
            let sum = 0;
            for (const p of pixels) sum += irradiance(p, light);
            const mean = sum / pixels.length;
            series[light.kind].push(mean);
            total += mean;
        }
        series.all.push(total);
    }
    return { width: 1920, height: 1080, samplesPerFrame: pixels.length, period: MULTI_PERIOD, series };
}

// Report signed bias alongside unsigned error, as offsets in opposing
// directions can cancel when averaging over several independent emitters.
// Error fractions share the mean reference irradiance as denominator.
export function compare(run, ref) {
    const p = new URLSearchParams(run.query);
    const key = p.get('only') ?? 'all';
    const samples = run.quality?.series;
    if (run.width !== ref.width || run.height !== ref.height || p.get('scene') !== 'room' ||
        !['multi', 'fixture', 'swing', 'directSeries'].every(k => p.has(k)) || p.has('static') ||
        !Object.hasOwn(ref.series, key) || !Array.isArray(samples) || samples.length !== 3 * ref.period || !samples.every(Number.isFinite)) {
        throw new Error('Expected a 1080p multi-emitter room fixture with 240 finite direct-only samples');
    }
    const series = ref.series[key];
    const values = samples.slice(ref.period);
    const errors = values.map((v, i) => v - series[i % ref.period]);
    const referenceMean = average(series);
    const meanAbsoluteError = average(errors.map(Math.abs));
    return {
        query: run.query, only: key, frames: values.length,
        referenceMean, measuredMean: average(values),
        meanBias: average(errors) / referenceMean,
        meanAbsoluteError,
        relativeMae: meanAbsoluteError / referenceMean,
        relativeRmse: Math.sqrt(average(errors.map(v => v * v))) / referenceMean,
        relativePeak: Math.max(...errors.map(Math.abs)) / referenceMean,
    };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const ref = reference();
    const files = process.argv.slice(2);
    const result = files.length
        ? files.map(file => ({ file, ...compare(JSON.parse(readFileSync(file, 'utf8')), ref) }))
        : ref;
    console.log(JSON.stringify(result, (_key, value) => typeof value === 'number' ? +value.toFixed(9) : value, 2));
}
