import assert from 'node:assert/strict';
import { MULTI_PERIOD, multiFixture } from '../../examples/audit/multi-fixture.ts';
import { receiverGrid } from './swing-reference.mjs';
import { compare, irradiance, projectedArea, reference } from './multi-reference.mjs';

const close = (a, b, tol = 1e-10) => assert.ok(Math.abs(a - b) < tol, `${a} differs from ${b}`);

// Known axial integrals. Reversed winding must not add energy.
const tri = [[-1, -1, 0], [-1, 1, 0], [1, 1, 0]];
close(2 * projectedArea(tri, 0, 0, 1), 4 * Math.atan(Math.SQRT1_2) * Math.SQRT1_2);
close(projectedArea([...tri].reverse(), 0, 0, 1), 0);
assert.throws(() => projectedArea(tri, 0, 0, 0));
close(irradiance({ x: 0, y: 0 }, { kind: 'sphere', position: [0, 0, 2], radiance: 8, radius: 0.5 }), Math.PI / 2);

// Independent midpoint quadrature of cos(receiver) * cos(source) / r² dA.
// The nested directions parametrize the unit triangle with Jacobian 1 - u.
function integrateTriangle([a, b, c], origin) {
    const ab = b.map((v, i) => v - a[i]), ac = c.map((v, i) => v - a[i]);
    const n = [0, 1, 2].map(i => ab[(i + 1) % 3] * ac[(i + 2) % 3] - ab[(i + 2) % 3] * ac[(i + 1) % 3]);
    const offset = a.map((v, i) => v + origin[i]);
    const facing = -offset.reduce((s, v, i) => s + n[i] * v, 0);
    const steps = 192;
    let sum = 0;
    for (let i = 0; i < steps; i++) {
        const u = (i + 0.5) / steps;
        for (let j = 0; j < steps; j++) {
            const v = (1 - u) * (j + 0.5) / steps;
            const x = offset[0] + u * ab[0] + v * ac[0];
            const y = offset[1] + u * ab[1] + v * ac[1];
            const z = offset[2] + u * ab[2] + v * ac[2];
            sum += z * facing * (1 - u) / (x * x + y * y + z * z) ** 2;
        }
    }
    return sum / (steps * steps);
}
for (const light of multiFixture(13)) {
    const offset = [light.position[0] + 0.15, light.position[1] - 1.36, light.position[2]];
    for (const triangle of light.triangles) {
        const numeric = integrateTriangle(triangle, offset);
        close(projectedArea(triangle, ...offset) / numeric, 1, 1e-5);
    }
}

// Check the entire patch via conservative angular intervals. Extremes of
// each slope over a box with positive depth occur at its corners.
function angularBounds(light, [x, y, z]) {
    const vertices = light.kind === 'sphere'
        ? [-1, 1].flatMap(i => [-1, 1].flatMap(j => [-1, 1].map(k => [i, j, k].map(v => v * light.radius))))
        : light.triangles.flat();
    return [0, 1].map(axis => {
        const slopes = vertices.map(v => (v[axis] + light.position[axis] - [x, y][axis]) / Math.abs(v[2] + light.position[2] - z));
        return [Math.min(...slopes), Math.max(...slopes)];
    });
}
const grid = receiverGrid();
assert.equal(grid.length, 8640);
const corners = [grid[0], grid[95], grid.at(-96), grid.at(-1)];
for (let i = 0; i < MULTI_PERIOD; i++) {
    const lights = multiFixture(i);
    assert.deepEqual(lights, multiFixture(i + MULTI_PERIOD));
    const [sphere, rectangle, mesh] = lights;
    assert.equal(mesh.triangles.length, 6);
    for (const light of lights) {
        // The camera at (0,1.5,4) must see the wall without an intervening emitter.
        const frustum = angularBounds(light, [0, 1.5, 4]);
        const bounds = corners.map(({ x, y }) => [x / 4, (y - 1.5) / 4]);
        assert.ok(frustum.some(([lo, hi], axis) =>
            bounds.every(p => p[axis] < lo) || bounds.every(p => p[axis] > hi)));
    }
    for (const { x, y } of corners) {
        const [a, b, c] = [sphere, rectangle, mesh].map(light => angularBounds(light, [x, y, 0]));
        assert.ok(a[0][1] < b[0][0] && Math.max(a[1][1], b[1][1]) < c[1][0], 'Sources overlap from the receiver');
        for (const light of [rectangle, mesh]) {
            const [cx, cy, cz] = light.position;
            for (const triangle of light.triangles) assert.ok(projectedArea(triangle, cx - x, cy - y, cz) > 0);
        }
    }
}

const ref = reference();
for (const [key, series] of Object.entries(ref.series)) {
    const query = 'scene=room&multi&fixture&swing&h=1080&method=realtime&directSeries' + (key === 'all' ? '' : '&only=' + key);
    const run = { query, width: 1920, height: 1080, quality: { series: [...Array(80).fill(999), ...series, ...series] } };
    const result = compare(run, ref);
    assert.equal(result.frames, 160);
    assert.equal(result.relativeMae, 0);
    assert.equal(result.relativeRmse, 0);
    const scaled = compare({ ...run, quality: { series: run.quality.series.map(v => v * 1.1) } }, ref);
    close(scaled.meanBias, 0.1);
    close(scaled.relativeMae, 0.1);
    assert.throws(() => compare({ ...run, height: 720 }, ref));
    assert.throws(() => compare({ ...run, query: query.replace('&directSeries', '') }, ref));
    assert.throws(() => compare({ ...run, quality: { series: [NaN] } }, ref));
}
for (let i = 0; i < MULTI_PERIOD; i++) {
    close(ref.series.all[i], ref.series.sphere[i] + ref.series.rectangle[i] + ref.series.mesh[i]);
}
console.log('Multi-emitter direct reference checks passed.');
